# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 4 dense-divergence, transactional rollback, and FakeCUDA self-test checks for transpile_recipe."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from chord_v80.dense_bridge_decode import BridgeDecodeConfigV80
from chord_v80.hub.json_strict import loads_strict_rfc8259
from chord_v80.reasoning_anatomy.live_loader import GPUMonitorThreadV80
from chord_v80.transpile_recipe import (
    MiniQwen2ConfigV80,
    MTPConfigV80,
    SelfSpecDecodeConfigV80,
    TranspileRecipeConfigV80,
    build_mini_qwen2_v80,
    main,
    run_lean_guided_transpile_v80,
)


def test_stage4_dense_divergence_rollback_and_self_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Astra R1 P0-6 dense-divergence witness: 36-token prompt, A7 with middle_b_open=0, anchor_b_open=0
    m_div = build_mini_qwen2_v80(MiniQwen2ConfigV80(), seed=19, dtype=torch.float32)
    with torch.no_grad():
        for lyr in m_div.model.layers:
            lyr.self_attn.q_proj.weight.mul_(4.0)
            lyr.self_attn.k_proj.weight.mul_(4.0)
            lyr.self_attn.v_proj.weight.mul_(3.0)
            lyr.self_attn.o_proj.weight.mul_(3.0)
    gen_d = torch.Generator(device="cpu")
    gen_d.manual_seed(19)
    calib_div = torch.randint(0, 64, (1, 12), generator=gen_d, dtype=torch.int64)
    prompt_div = torch.randint(0, 64, (1, 36), generator=gen_d, dtype=torch.int64)
    b_div = BridgeDecodeConfigV80(
        arm="A7",
        max_seq_len=64,
        sink_len=2,
        local_window=4,
        page_size=4,
        middle_b_open=0,
        anchor_b_open=0,
        use_cuda_graph=False,
    )
    art_div = run_lean_guided_transpile_v80(
        m_div,
        calib_div,
        prompt_div,
        config=TranspileRecipeConfigV80(
            context_len=64,
            apply_hadamard=True,
            bridge_config=b_div,
            mtp_config=MTPConfigV80(gamma=2, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=2),
            decode_config=SelfSpecDecodeConfigV80(max_new_tokens=5, gamma=2, vocab_cap=16, temperature=0.0),
            verify_greedy_parity=True,
            require_original_dense_parity=False,
            restore_model_after_run=True,
        ),
    )
    # Speculative matches installed target, while original_dense_parity_exact honestly detects dense divergence!
    assert art_div.spec_vs_installed_target_parity_exact is True
    assert art_div.original_dense_parity_exact is False
    assert art_div.to_json_dict()["original_dense_parity_exact"] is False

    # When require_original_dense_parity=True, MUST raise RuntimeError AND restore Stage 1 cleanly!
    with pytest.raises(RuntimeError, match="unmodified original dense"):
        run_lean_guided_transpile_v80(
            m_div,
            calib_div,
            prompt_div,
            config=TranspileRecipeConfigV80(
                context_len=64,
                apply_hadamard=True,
                bridge_config=b_div,
                mtp_config=MTPConfigV80(gamma=2, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=1),
                decode_config=SelfSpecDecodeConfigV80(max_new_tokens=5, gamma=2, vocab_cap=16, temperature=0.0),
                verify_greedy_parity=True,
                require_original_dense_parity=True,
                restore_model_after_run=True,
            ),
        )
    assert getattr(m_div, "_chord_bridge_wrapper", None) is None
    assert getattr(m_div, "_chord_hadamard_handle", None) is None

    # Honest ok=False when require_crossover_pass=True and crossover fails (P1-8!)
    model = build_mini_qwen2_v80(MiniQwen2ConfigV80(), seed=13)
    calib = torch.randint(0, 64, (1, 10), dtype=torch.int64)
    prompt = torch.randint(0, 64, (1, 6), dtype=torch.int64)
    b_cfg = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=64, sink_len=2, local_window=4, page_size=4, use_cuda_graph=False
    )
    mc_2 = MTPConfigV80(gamma=2, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=1)
    dc_2 = SelfSpecDecodeConfigV80(max_new_tokens=3, gamma=2, vocab_cap=16, temperature=0.0)
    art_fail_ok = run_lean_guided_transpile_v80(
        model, calib, prompt,
        config=TranspileRecipeConfigV80(
            context_len=64, apply_hadamard=False, bridge_config=b_cfg, mtp_config=mc_2, decode_config=dc_2,
            require_crossover_pass=True, restore_model_after_run=True,
        ),
    )
    assert art_fail_ok.ok is False

    # Mismatched mtp_config.gamma != decode_config.gamma MUST fail closed (P1-1!)
    mc_3 = MTPConfigV80(gamma=3, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=1)
    with pytest.raises(ValueError, match="must equal decode_config.gamma"):
        run_lean_guided_transpile_v80(
            model, calib, prompt,
            config=TranspileRecipeConfigV80(context_len=64, bridge_config=b_cfg, mtp_config=mc_3, decode_config=dc_2),
        )

    # P0-D: Strict monitor failure on stage1_bridge MUST restore Stage 1 Hadamard + bridge bit-exact!
    with torch.no_grad():
        s1_orig_v0 = model.model.layers[0].self_attn.v_proj.weight.clone()
    s1_orig_fwd = model.model.forward

    class _StrictStage1BoomMon(GPUMonitorThreadV80):
        def record_step(self, step_name: str, duration_s: float) -> None:
            if step_name == "stage1_bridge":
                raise RuntimeError("strict stop-and-fix on stage1_bridge")
            super().record_step(step_name, duration_s)

    with pytest.raises(RuntimeError, match="strict stop-and-fix"):
        run_lean_guided_transpile_v80(
            model,
            calib,
            prompt,
            config=TranspileRecipeConfigV80(
                context_len=64,
                apply_hadamard=True,
                bridge_config=b_cfg,
                mtp_config=MTPConfigV80(gamma=2, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=1),
                decode_config=SelfSpecDecodeConfigV80(max_new_tokens=2, gamma=2, vocab_cap=16, temperature=0.0),
            ),
            monitor=_StrictStage1BoomMon(interval_s=60.0, strict_stop_and_fix=True),
        )
    assert getattr(model, "_chord_bridge_wrapper", None) is None
    assert getattr(model, "_chord_hadamard_handle", None) is None
    assert model.model.forward == s1_orig_fwd
    assert float((model.model.layers[0].self_attn.v_proj.weight - s1_orig_v0).abs().amax().item()) == 0.0

    # P0-D: TranspileRecipeArtifactV80 constructor failure MUST restore Stage 1 handles & weights bit-exact!
    import chord_v80.transpile_recipe.recipe as recipe_mod

    def _boom_artifact(*a: Any, **kw: Any) -> Any:
        del a, kw
        raise RuntimeError("artifact constructor failed")

    rc_b2 = TranspileRecipeConfigV80(
        context_len=64, apply_hadamard=True, bridge_config=b_cfg, mtp_config=mc_2,
        decode_config=SelfSpecDecodeConfigV80(max_new_tokens=2, gamma=2, vocab_cap=16, temperature=0.0),
    )
    with monkeypatch.context() as mp:
        mp.setattr(recipe_mod, "TranspileRecipeArtifactV80", _boom_artifact)
        with pytest.raises(RuntimeError, match="artifact constructor failed"):
            run_lean_guided_transpile_v80(model, calib, prompt, config=rc_b2)
    assert getattr(model, "_chord_bridge_wrapper", None) is None
    assert getattr(model, "_chord_hadamard_handle", None) is None
    assert model.model.forward == s1_orig_fwd
    assert float((model.model.layers[0].self_attn.v_proj.weight - s1_orig_v0).abs().amax().item()) == 0.0

    # Provenance exception MUST roll back Stage 1 handles cleanly (P1-8!)
    def _raise_prov(*a: Any, **kw: Any) -> Any:
        del a, kw
        raise RuntimeError("prov boom")

    with monkeypatch.context() as mp:
        mp.setattr(recipe_mod, "build_run_provenance_v80", _raise_prov)
        with pytest.raises(RuntimeError, match="prov boom"):
            run_lean_guided_transpile_v80(model, calib, prompt, config=rc_b2)
    assert getattr(model, "_chord_bridge_wrapper", None) is None
    assert getattr(model, "_chord_hadamard_handle", None) is None

    # CLI --self-test (executes full 4-dtype FakeCUDA audit once!) & --smoke include synthetic_verification_only=True
    st_out = tmp_path / "self_test.json"
    assert main(["--self-test", "--output", str(st_out)]) == 0
    st_data = loads_strict_rfc8259(st_out.read_text(encoding="utf-8"))
    assert st_data["passed"] is True and st_data["synthetic_verification_only"] is True
    assert st_data["fakecuda_purity"]["passed"] is True
    assert st_data["mtp_max_grad_norm"] < 1e-11
    # Exercise stdout branch of --self-test without re-running 4-dtype FakeCUDA a second time
    import chord_v80.transpile_recipe.cli as cli_mod

    with monkeypatch.context() as mp:
        mp.setattr(cli_mod, "run_self_test_v80", lambda **kw: st_data)
        assert main(["--self-test"]) == 0

