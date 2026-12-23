# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Round 13 shared Hadamard, sibling alias, buffer/cycle, LM bias, and guard regressions for transpile_recipe."""

from __future__ import annotations

import types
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
    run_lean_guided_transpile_v80,
    self_speculative_generate_v80,
)


def test_round13_shared_hadamard_sibling_alias_autocast_and_guard_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 13 regressions: shared V/O/K Stage 1, sibling alias, buffers/cycles, LM bias, & scoped autocast."""
    from chord_v80.transpile_recipe.spec_decode_ops import _infer_backbone_weight_bytes_v80

    cfg_m = MiniQwen2ConfigV80(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    )
    prompt = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.int64)
    cal = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]], dtype=torch.int64)
    h_r4 = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.float32)
    scfg = SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=9)

    # 1. P0 Stage 1 Hadamard: reject shared V, O, K-V, whole-module K/V & Q/O, multi-path, frombuffer, & non-target
    modes_s1 = ("v_cross", "o_cross", "kv_intra", "v_mod", "kv_mod", "qo_mod", "extra_mod", "v_param", "v_buf", "fb")
    for mode in modes_s1:
        m_sh = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
        orig_v0 = m_sh.model.layers[0].self_attn.v_proj.weight.detach().clone()
        orig_o0 = m_sh.model.layers[0].self_attn.o_proj.weight.detach().clone()
        if mode == "v_cross":
            m_sh.model.layers[1].self_attn.v_proj.weight = m_sh.model.layers[0].self_attn.v_proj.weight
        elif mode == "o_cross":
            m_sh.model.layers[1].self_attn.o_proj.weight = m_sh.model.layers[0].self_attn.o_proj.weight
        elif mode == "kv_intra":
            m_sh.model.layers[0].self_attn.k_proj.weight = m_sh.model.layers[0].self_attn.v_proj.weight
        elif mode == "v_mod":
            m_sh.model.layers[1].self_attn.v_proj = m_sh.model.layers[0].self_attn.v_proj
        elif mode == "kv_mod":
            m_sh.model.layers[0].self_attn.k_proj = m_sh.model.layers[0].self_attn.v_proj
        elif mode == "qo_mod":
            m_sh.model.layers[0].self_attn.q_proj = m_sh.model.layers[0].self_attn.o_proj
        elif mode == "extra_mod":
            m_sh.model.layers[0].extra_v = m_sh.model.layers[0].self_attn.v_proj
        elif mode == "v_param":
            m_sh.model.layers[0].register_parameter("alias_v", m_sh.model.layers[0].self_attn.v_proj.weight)
        elif mode == "fb":
            raw = bytearray(16 * 32 * 4 + 16)
            t0 = torch.frombuffer(raw, dtype=torch.float32, count=16 * 32, offset=0).view(16, 32)
            t1 = torch.frombuffer(raw, dtype=torch.float32, count=16 * 32, offset=4).view(16, 32)
            m_sh.model.layers[0].self_attn.v_proj.weight = nn.Parameter(t0)
            m_sh.model.layers[1].self_attn.v_proj.weight = nn.Parameter(t1)
            orig_v0 = t0.detach().clone()
        else:
            m_sh.model.layers[0].register_buffer("buf_v", m_sh.model.layers[0].self_attn.v_proj.weight.detach())
        with pytest.raises(ValueError, match="Shared|shares storage|aliased to non-target|multiple .*paths"):
            apply_offline_value_hadamard_v80(m_sh)
        assert torch.equal(m_sh.model.layers[0].self_attn.v_proj.weight, orig_v0)
        assert torch.equal(m_sh.model.layers[0].self_attn.o_proj.weight, orig_o0)

    # 2. P0-E.3: Sibling alias gate_proj = up_proj matches equal-valued clone (static, generator, AND recipe!)
    m_sib = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    m_cln = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    with torch.no_grad():
        m_cln.model.layers[0].mlp.gate_proj.weight.copy_(m_cln.model.layers[0].mlp.up_proj.weight)
    m_sib.model.layers[0].mlp.gate_proj = m_sib.model.layers[0].mlp.up_proj
    assert _infer_backbone_weight_bytes_v80(m_sib, 1) == _infer_backbone_weight_bytes_v80(m_cln, 1) == 74880
    d_sib = self_speculative_generate_v80(m_sib, h_r4, prompt, config=scfg)
    d_cln = self_speculative_generate_v80(m_cln, h_r4, prompt, config=scfg)
    assert d_sib.runtime_ledger.verify_backbone == d_cln.runtime_ledger.verify_backbone == 74880
    assert d_sib.executed_totals.total_traffic == d_cln.executed_totals.total_traffic
    mc4_13 = MTPConfigV80(gamma=4, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=1)
    bc13 = BridgeDecodeConfigV80(
        max_seq_len=64, page_size=4, local_window=4, min_cross_level=4, kv_dtype=torch.float32, use_cuda_graph=False,
    )
    rcfg_s = TranspileRecipeConfigV80(
        context_len=32, apply_hadamard=False, mtp_config=mc4_13, decode_config=scfg,
        restore_model_after_run=False, bridge_config=bc13,
    )
    art_sib = run_lean_guided_transpile_v80(m_sib, cal, prompt, config=rcfg_s)
    art_cln = run_lean_guided_transpile_v80(m_cln, cal, prompt, config=rcfg_s)
    assert art_sib.stage3_result.runtime_ledger.verify_backbone == 74880
    assert art_sib.stage3_result.executed_totals.total_traffic == art_cln.stage3_result.executed_totals.total_traffic
    m_dup = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    m_dup.model.norm.register_parameter("weight_dup", m_dup.model.norm.weight)
    assert _infer_backbone_weight_bytes_v80(m_dup, 1) == 74880 + 128

    class _BufLinear(nn.Module):
        def __init__(self, lin: nn.Linear) -> None:
            super().__init__()
            self.register_buffer("w_buf", lin.weight.detach().clone())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.linear(x, self.w_buf)

    m_buf = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    m_buf.model.layers[0].mlp.up_proj = _BufLinear(m_buf.model.layers[0].mlp.up_proj)
    assert _infer_backbone_weight_bytes_v80(m_buf, 1) == 74880
    assert self_speculative_generate_v80(m_buf, h_r4, prompt, config=scfg).runtime_ledger.verify_backbone == 74880
    m_un = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    m_un.model.layers[0].unused_lin = nn.Linear(32, 32, bias=False)
    assert self_speculative_generate_v80(m_un, h_r4, prompt, config=scfg).runtime_ledger.verify_backbone == 74880
    m_bf_hom = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.bfloat16)
    m_bf_n32 = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.bfloat16)
    m_bf_n32.model.norm = m_bf_n32.model.norm.to(dtype=torch.float32)
    h_bf = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.bfloat16)
    d_bf_hom = self_speculative_generate_v80(m_bf_hom, h_bf, prompt, config=scfg)
    d_bf_n32 = self_speculative_generate_v80(m_bf_n32, h_bf, prompt, config=scfg)
    assert d_bf_n32.runtime_ledger.verify_backbone == 37440 + 64
    assert d_bf_n32.executed_totals.activation_traffic > d_bf_hom.executed_totals.activation_traffic
    # 3. P1: Cyclic module graph & non-nn.Module layer rejection
    m_cyc = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    m_cyc.model.layers[0]._modules["self_cycle"] = m_cyc.model.layers[0]
    with pytest.raises(ValueError, match="Cyclic nn.Module graph"):
        self_speculative_generate_v80(m_cyc, h_r4, prompt, config=scfg)
    m_nm = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    wrapped_layers = [lambda *a, _l=lyr, **kw: _l(*a, **kw) for lyr in m_nm.model.layers]
    del m_nm.model._modules["layers"]
    m_nm.model.layers = wrapped_layers  # type: ignore[assignment]
    with pytest.raises(ValueError, match="must be an nn.Module instance"):
        self_speculative_generate_v80(m_nm, h_r4, prompt, config=scfg)
    # 4. P1: Optional lm_head.bias exact accounting (zero bias -> identical tokens, exact bias delta!)
    m_nob = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    m_bias = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    lin_b = nn.Linear(32, 32, bias=True, dtype=torch.float32)
    with torch.no_grad():
        lin_b.weight.copy_(m_bias.lm_head.weight)
        lin_b.bias.zero_()
    m_bias.lm_head = lin_b
    d_nob = self_speculative_generate_v80(m_nob, h_r4, prompt, config=scfg)
    d_bias = self_speculative_generate_v80(m_bias, h_r4, prompt, config=scfg)
    assert torch.equal(d_bias.output_ids, d_nob.output_ids)
    assert d_bias.executed_totals.draft_output - d_nob.executed_totals.draft_output == d_bias.total_drafted * (4 * 8)
    assert d_bias.executed_totals.verify_output - d_nob.executed_totals.verify_output == d_bias.verify_cycles * (4 * 32)
    assert d_bias.executed_totals.activation_traffic - d_nob.executed_totals.activation_traffic == (
        d_bias.total_drafted * (2 * 4 * 8) + sum(d_bias.verify_input_lengths) * (4 * 32)
    )
    # 5. P1: Early recipe outer autocast rejection BEFORE checkpoint save + device mismatch guard!
    ckpt_p = tmp_path / "must_not_be_saved.pt"
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False), pytest.raises(ValueError, match="Active"):
        run_lean_guided_transpile_v80(
            m_nob, cal, prompt, config=TranspileRecipeConfigV80(decode_config=scfg, mtp_checkpoint_path=str(ckpt_p))
        )
    assert not ckpt_p.exists()
    with pytest.raises(ValueError, match="Device mismatch"):
        self_speculative_generate_v80(m_nob, h_r4, prompt.to("meta"), config=scfg)

    # 6. P0-E.4a/b: Scoped MLP autocast, verification-only autocast + FP32 cast-back, dynamic LM cast, & explicit upcast
    class _ScopedMLP(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            with torch.autocast(x.device.type, dtype=torch.bfloat16, cache_enabled=False):
                return self.inner(x)

    m_sc_mlp = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    m_sc_mlp.model.layers[0].mlp = _ScopedMLP(m_sc_mlp.model.layers[0].mlp)
    with pytest.raises(ValueError, match="Scoped torch.autocast"):
        self_speculative_generate_v80(m_sc_mlp, h_r4, prompt, config=scfg)
    m_vcb = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    lm_vcb = m_vcb.lm_head

    def _vcb_fwd(x: torch.Tensor) -> torch.Tensor:
        if int(x.shape[1]) == 1:
            return torch.nn.functional.linear(x, lm_vcb.weight, lm_vcb.bias)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, cache_enabled=False):
            return torch.nn.functional.linear(x, lm_vcb.weight, lm_vcb.bias).float()

    lm_vcb.forward = _vcb_fwd  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="Scoped torch.autocast"):
        self_speculative_generate_v80(m_vcb, h_r4, prompt, config=scfg)
    m_mwc = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    lm_mwc = m_mwc.lm_head

    def _mwc_fwd(x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x.to(torch.bfloat16), lm_mwc.weight.to(torch.bfloat16)).float()

    lm_mwc.forward = _mwc_fwd  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype cast"):
        self_speculative_generate_v80(m_mwc, h_r4, prompt, config=scfg)
    for v_only in (False, True):
        m_up = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
        lm_u, orig_uf = m_up.lm_head, m_up.lm_head.forward

        def _up_fwd(x: torch.Tensor, _vo: bool = v_only, _f: Any = orig_uf) -> torch.Tensor:
            return _f(x).to(torch.float64) if ((not _vo) or int(x.shape[1]) > 1) else _f(x)

        lm_u.forward = _up_fwd  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="explicit output-dtype mismatch"):
            self_speculative_generate_v80(m_up, h_r4, prompt, config=scfg)
    # 7. R14 killers: Mutant-b late corruption + R13-11 bias removal, R13-02/03/05/06/07/08!
    import chord_v80.transpile_recipe.offline_hadamard_and_bridge as ohb_mod

    orig_rot = ohb_mod._rotate_and_measure_layer_vo_v80
    for late_mode in ("corrupt_w", "drop_bias"):
        m_lc = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
        v0 = m_lc.model.layers[0].self_attn.v_proj
        orig_w0 = v0.weight.detach().clone()
        orig_b0 = v0.bias.detach().clone() if v0.bias is not None else None
        seen_c = [0]

        def _late_corrupt(ref: Any, hd: torch.Tensor, _m: str = late_mode, _v: Any = v0, _c: list[int] = seen_c) -> Any:
            res = orig_rot(ref, hd)
            _c[0] += 1
            if _c[0] == 2:
                _v.weight.add_(0.25) if _m == "corrupt_w" else _v.register_parameter("bias", None)
            return res

        with monkeypatch.context() as mp:
            mp.setattr(ohb_mod, "_rotate_and_measure_layer_vo_v80", _late_corrupt)
            with pytest.raises(RuntimeError):
                apply_offline_value_hadamard_v80(m_lc)
        assert torch.equal(v0.weight, orig_w0)
        assert orig_b0 is not None and v0.bias is not None and torch.equal(v0.bias, orig_b0)
    # R13-02: inner-model adapter, int64 index_select buffer, RMW buffer, 2x LM, & unused LM alias
    m_ext = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    m_ext.model.adapter = nn.Linear(32, 32, bias=False)
    m_ext.model.register_buffer("idx_buf", torch.arange(16, dtype=torch.int64))
    m_ext.model.register_buffer("rmw_buf", torch.zeros(32, dtype=torch.float32))
    m_ext.model.layers[0].register_buffer("lm_alias", m_ext.lm_head.weight.detach())
    orig_nf, orig_lf = m_ext.model.norm.forward, m_ext.lm_head.forward

    def _adapter_norm(x: torch.Tensor) -> torch.Tensor:
        y = orig_nf(x)
        _ = torch.index_select(y, -1, m_ext.model.idx_buf)
        m_ext.model.rmw_buf.add_(0.0)
        return m_ext.model.adapter(y)

    m_ext.model.norm.forward = _adapter_norm  # type: ignore[method-assign]
    m_ext.lm_head.forward = lambda x: (orig_lf(x), orig_lf(x))[1]  # type: ignore[method-assign]
    d_ext = self_speculative_generate_v80(m_ext, h_r4, prompt, config=scfg)
    assert d_ext.runtime_ledger.verify_backbone >= 74880 + 4096 + 128 + 128
    assert d_ext.runtime_ledger.verify_output == 2 * 4096
    # R13-03: cloned, copy_, same-dtype copy_+to+cast, and backbone-aliased LM weight casts all rejected!
    for cast_kind in ("clone", "copy", "copy_same", "alias"):
        m_c3 = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
        if cast_kind == "alias":
            m_c3.model.layers[0].register_buffer("lm_b", m_c3.lm_head.weight.detach())
        lm_ref = m_c3.lm_head

        def _bad_lm(x: torch.Tensor, _k: str = cast_kind, _lm: nn.Linear = lm_ref) -> torch.Tensor:
            if _k == "clone":
                w_c = _lm.weight.clone().bfloat16()
            elif _k == "copy":
                w_c = torch.empty_like(_lm.weight, dtype=torch.bfloat16).copy_(_lm.weight)
            elif _k == "copy_same":
                tmp = torch.empty_like(_lm.weight).copy_(_lm.weight)
                w_c = tmp.to(dtype=_lm.weight.dtype, copy=True).bfloat16()
            else:
                w_c = _lm.weight.to(torch.bfloat16)
            return torch.nn.functional.linear(x.to(torch.bfloat16), w_c).float()

        m_c3.lm_head.forward = _bad_lm  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            self_speculative_generate_v80(m_c3, h_r4, prompt, config=scfg)
    # R13-05 unused linear baseline, R13-06 root/inner/embed cycles, R13-07 Stage 0/2 autocast, R13-08 T=1e-310
    m_u0 = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    m_u1 = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    m_u1.model.layers[0].unused_huge = nn.Linear(32, 4096, bias=False)
    sc_u = SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=5, target_speedup=1.1)
    rc_u = TranspileRecipeConfigV80(
        context_len=32, apply_hadamard=False, require_crossover_pass=True, mtp_config=mc4_13,
        decode_config=sc_u, bridge_config=bc13,
    )
    a_u0 = run_lean_guided_transpile_v80(m_u0, cal, prompt, config=rc_u)
    a_u1 = run_lean_guided_transpile_v80(m_u1, cal, prompt, config=rc_u)
    sp0 = a_u0.stage3_result.crossover_gate["realized_speedup"]
    assert a_u1.stage3_result.crossover_gate["realized_speedup"] == sp0 and (a_u0.ok is False) and (a_u1.ok is False)
    for cyc_target in ("root", "inner", "embed"):
        m_rc = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
        node = m_rc if cyc_target == "root" else (m_rc.model if cyc_target == "inner" else m_rc.model.embed_tokens)
        node._modules["self_cyc"] = node
        with pytest.raises(ValueError, match="Cyclic nn.Module graph"):
            self_speculative_generate_v80(m_rc, h_r4, prompt, config=scfg)
    for st_mode in ("stage0", "stage2"):
        m_sa = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
        orig_mf = m_sa.model.layers[0].mlp.forward

        def _sc_mf(x: torch.Tensor, _f: Any = orig_mf) -> torch.Tensor:
            with torch.autocast(x.device.type, dtype=torch.bfloat16, cache_enabled=False):
                return _f(x)

        m_sa.model.layers[0].mlp.forward = _sc_mf  # type: ignore[method-assign]
        ck_sa = tmp_path / f"no_{st_mode}.pt"
        with pytest.raises(ValueError, match="Scoped torch.autocast"):
            run_lean_guided_transpile_v80(
                m_sa, cal, prompt,
                config=TranspileRecipeConfigV80(
                    apply_hadamard=False, verify_greedy_parity=(st_mode == "stage0"),
                    decode_config=scfg, mtp_checkpoint_path=str(ck_sa),
                ),
            )
        assert not ck_sa.exists()
    d_tiny_t = self_speculative_generate_v80(
        m_nob, h_r4, prompt,
        config=SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=5, temperature=1e-310),
    )
    assert d_tiny_t.generated_tokens == 5 and d_tiny_t.traffic_accounting_scope == "decode_cycles_and_support_init"
    # 8. R15 killers: R14-01 shared ancestors, R14-02/09 del v_proj.bias + M16 added bias, R14-03/04/05/06/08, M09, M12!
    for anc in ("attn", "layer", "inner"):
        m_a = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float64)
        m_a.alias_anc = (
            m_a.model.layers[0].self_attn if anc == "attn" else (m_a.model.layers[0] if anc == "layer" else m_a.model)
        )
        with pytest.raises(ValueError, match="multiple registration paths"):
            apply_offline_value_hadamard_v80(m_a)
    for bmode in ("del_bias", "add_bias", "no_slot_bias", "swap_wo"):
        m_b = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
        m_b.model.layers[0].mlp.gate_proj = m_b.model.layers[0].mlp.up_proj  # non-target shared module OK!
        v0, o0 = m_b.model.layers[0].self_attn.v_proj, m_b.model.layers[0].self_attn.o_proj
        orig_vp, orig_op = v0.weight, o0.weight
        if bmode == "del_bias":
            v0.bias.requires_grad_(False)
            orig_bp, orig_bv = v0.bias, v0.bias.detach().clone()
        elif bmode == "add_bias":
            v0.register_parameter("bias", None)
            orig_bp, orig_bv = None, None
        elif bmode == "no_slot_bias":
            v0._parameters.pop("bias", None)
            orig_bp, orig_bv = None, None
        else:
            orig_bp, orig_bv = v0.bias, v0.bias.detach().clone()
        orig_w1 = m_b.model.layers[1].self_attn.v_proj.weight.detach().clone()
        cnt = [0]

        def _mut_b(
            ref: Any, hd: torch.Tensor, _bm: str = bmode, _v: Any = v0, _o: Any = o0, _c: list[int] = cnt
        ) -> Any:
            r = orig_rot(ref, hd)
            _c[0] += 1
            if _c[0] == 2:
                if _bm == "del_bias":
                    del _v.bias
                elif _bm == "swap_wo":
                    _v.register_parameter("weight", nn.Parameter(_v.weight.detach().clone() + 1.0))
                    _o.register_parameter("weight", nn.Parameter(_o.weight.detach().clone() + 1.0))
                else:
                    _v.register_parameter("bias", nn.Parameter(torch.ones(16)))
            return r

        with monkeypatch.context() as mp:
            mp.setattr(ohb_mod, "_rotate_and_measure_layer_vo_v80", _mut_b)
            with pytest.raises(RuntimeError):
                apply_offline_value_hadamard_v80(m_b)
        assert torch.equal(m_b.model.layers[1].self_attn.v_proj.weight, orig_w1)
        assert v0.weight is orig_vp and o0.weight is orig_op
        if bmode in ("del_bias", "swap_wo"):
            assert v0.bias is orig_bp and orig_bv is not None and torch.equal(v0.bias, orig_bv)
            if bmode == "del_bias":
                assert not v0.bias.requires_grad
        elif bmode == "add_bias":
            assert v0.bias is None
        else:
            assert not hasattr(v0, "bias")
    # R14-09: Per-layer rollback isolation (if layer 0 restore fails, layer 1 STILL restores & first_err re-raises!)
    m_iso = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    orig_iso1 = m_iso.model.layers[1].self_attn.v_proj.weight.detach().clone()
    v_iso0 = m_iso.model.layers[0].self_attn.v_proj
    c_iso = [0]

    def _boom_reg(*a: Any, **kw: Any) -> None:
        del a, kw
        raise RuntimeError("iso_restore_boom")

    def _iso_mut(ref: Any, hd: torch.Tensor) -> Any:
        r = orig_rot(ref, hd)
        c_iso[0] += 1
        if c_iso[0] == 2:
            del v_iso0.bias
            v_iso0.register_parameter = _boom_reg  # type: ignore[method-assign]
        return r

    with monkeypatch.context() as mp:
        mp.setattr(ohb_mod, "_rotate_and_measure_layer_vo_v80", _iso_mut)
        with pytest.raises(RuntimeError, match="iso_restore_boom"):
            apply_offline_value_hadamard_v80(m_iso)
    assert torch.equal(m_iso.model.layers[1].self_attn.v_proj.weight, orig_iso1)
    # R14-03 (RMW/zero_/out=), M12 (BF16 index_select + int64 buf), R14-05 (lm_head adapter + 2x emb + emb alias)
    m_w = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    m_w.model.register_buffer("rmw", torch.zeros(32, dtype=torch.float32))
    m_w.model.register_buffer("zbuf", torch.zeros(32, dtype=torch.float32))
    m_w.model.register_buffer("obuf", torch.zeros(32, dtype=torch.float32))
    m_w.model.layers[0].register_buffer("emb_al", m_w.model.embed_tokens.weight.detach())
    m_w.lm_head.adapter = nn.Linear(32, 32, bias=False)
    onf, oln, oem = m_w.model.norm.forward, m_w.lm_head.forward, m_w.model.embed_tokens.forward

    def _w_norm(x: torch.Tensor) -> torch.Tensor:
        m_w.model.rmw.add_(1.0).mul_(0.5)
        m_w.model.zbuf.zero_()
        torch.add(m_w.model.rmw, m_w.model.zbuf, out=m_w.model.obuf)
        return onf(x)

    m_w.model.norm.forward = _w_norm  # type: ignore[method-assign]
    m_w.lm_head.forward = lambda x: oln(m_w.lm_head.adapter(x))  # type: ignore[method-assign]
    m_w.model.embed_tokens.forward = lambda x: 0.5 * (oem(x) + oem(x))  # type: ignore[method-assign]
    d_w = self_speculative_generate_v80(m_w, h_r4, prompt, config=scfg)
    assert d_w.runtime_ledger.verify_backbone == 74880 + 512 + 128 + 384 + 4096
    assert d_w.executed_totals.verify_input == 2 * sum(d_w.verify_input_lengths) * (4 * 32)
    m_m12 = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.bfloat16)
    m_m12.model.register_buffer("ibuf", torch.arange(32, dtype=torch.int64))
    on12 = m_m12.model.norm.forward

    def _m12_norm(x: torch.Tensor) -> torch.Tensor:
        y = on12(x)
        _ = torch.index_select(y[:, :1, :], -1, m_m12.model.ibuf)
        return y

    m_m12.model.norm.forward = _m12_norm  # type: ignore[method-assign]
    d_m12 = self_speculative_generate_v80(m_m12, h_bf, prompt, config=scfg)
    assert d_m12.runtime_ledger.verify_backbone == 37440 + 256  # kills M12 (exact +256 B int64 buf vs 64 B out!)
    for tk in ("add", "mul", "cat", "isel", "neg", "stack", "where"):
        m_t = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
        lm_t = m_t.lm_head

        def _t_fwd(x: torch.Tensor, _k: str = tk, _l: nn.Linear = lm_t) -> torch.Tensor:
            w = _l.weight
            w2 = (
                (w + 0.0) if _k == "add" else (w * 1.0) if _k == "mul"
                else torch.cat((w[:16], w[16:]), dim=0) if _k == "cat"
                else w.index_select(0, torch.arange(32)) if _k == "isel"
                else torch.neg(torch.neg(w)) if _k == "neg" else torch.stack((w,))[0] if _k == "stack"
                else torch.where(torch.ones((1, 1), dtype=torch.bool), w, w)
            )
            return torch.nn.functional.linear(x.to(torch.bfloat16), w2.bfloat16()).float()

        lm_t.forward = _t_fwd  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            self_speculative_generate_v80(m_t, h_r4, prompt, config=scfg)
    m_z0 = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    m_z0.model.forward = lambda input_ids, **kw: types.SimpleNamespace(  # type: ignore[method-assign]
        last_hidden_state=m_z0.model.embed_tokens(input_ids),
    )
    assert self_speculative_generate_v80(m_z0, h_r4, prompt, config=scfg).runtime_ledger.verify_backbone == 0
    m_c8 = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    m_c8._modules["root_cyc"] = m_c8
    ck8 = tmp_path / "no_cyc8.pt"
    rc8 = TranspileRecipeConfigV80(mtp_config=mc4_13, decode_config=scfg, mtp_checkpoint_path=str(ck8))
    with pytest.raises(ValueError, match="Cyclic nn.Module graph"):
        run_lean_guided_transpile_v80(m_c8, cal, prompt, config=rc8)
    assert not ck8.exists()
    m_m09 = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    om09, calls09 = m_m09.model.layers[0].mlp.forward, [0]

    def _s0_only(x: torch.Tensor) -> torch.Tensor:
        calls09[0] += 1
        if calls09[0] == 1:
            with torch.autocast(x.device.type, dtype=torch.bfloat16, cache_enabled=False):
                return om09(x)
        return om09(x)

    m_m09.model.layers[0].mlp.forward = _s0_only  # type: ignore[method-assign]
    ck9 = tmp_path / "no_m09.pt"
    rc9 = TranspileRecipeConfigV80(
        apply_hadamard=False, mtp_config=mc4_13, decode_config=scfg, mtp_checkpoint_path=str(ck9),
    )
    with pytest.raises(ValueError, match="Scoped torch.autocast"):
        run_lean_guided_transpile_v80(m_m09, cal, prompt, config=rc9)
    assert not ck9.exists()
