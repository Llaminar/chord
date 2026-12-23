# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 4 CLI smoke, checkpointing, parity guard, and mocked live_hf tests for transpile_recipe."""

from __future__ import annotations

import os
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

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
    run_live_hf_v80,
)


def test_stage4_cli_smoke_checkpoint_and_live_hf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import chord_v80.transpile_recipe.recipe as recipe_mod

    model = build_mini_qwen2_v80(MiniQwen2ConfigV80(), seed=13)
    calib = torch.randint(0, 64, (1, 10), dtype=torch.int64)
    prompt = torch.randint(0, 64, (1, 6), dtype=torch.int64)
    b_cfg = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=64, sink_len=2, local_window=4, page_size=4, use_cuda_graph=False
    )
    sm_out = tmp_path / "smoke.json"
    assert main(["--smoke", "--output", str(sm_out)]) == 0
    sm_data = loads_strict_rfc8259(sm_out.read_text(encoding="utf-8"))
    assert sm_data["ok"] is True and sm_data["synthetic_verification_only"] is True
    assert sm_data["spec_vs_installed_target_parity_exact"] is True
    assert sm_data["original_dense_parity_exact"] is True
    # P0-E: Dyadic rollback replays are truthfully accounted in smoke telemetry!
    assert sm_data["stage3_self_spec_decode"]["rollback_replay_forwards"] >= 1
    assert sm_data["stage3_self_spec_decode"]["runtime_ledger"]["rollback_traffic"] > 0
    assert main(["--smoke"]) == 0

    # synthetic_qwen2 position_embeddings=None, g_rep==1, & output_hidden_states=True
    m_mha = build_mini_qwen2_v80(
        MiniQwen2ConfigV80(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
        ),
        seed=17,
    )
    with torch.no_grad():
        _ = m_mha.model.layers[0].self_attn(torch.randn((1, 4, 16)))
        out_hs = m_mha(torch.tensor([[1, 2, 3, 4]], dtype=torch.int64), output_hidden_states=True)
        assert out_hs.hidden_states is not None and len(out_hs.hidden_states) == 1

    # Checkpoint saving, monitor recording, verify_greedy_parity=False, restore_model_after_run=False
    ckpt_file = tmp_path / "recipe_mtp.pt"
    mon = GPUMonitorThreadV80(interval_s=60.0)
    art = run_lean_guided_transpile_v80(
        model,
        calib,
        prompt,
        config=TranspileRecipeConfigV80(
            context_len=64,
            apply_hadamard=False,
            bridge_config=b_cfg,
            mtp_config=MTPConfigV80(gamma=2, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=2),
            decode_config=SelfSpecDecodeConfigV80(max_new_tokens=4, gamma=2, vocab_cap=16, temperature=0.0),
            mtp_checkpoint_path=str(ckpt_file),
            restore_model_after_run=True,
        ),
        monitor=mon,
    )
    assert art.to_json_dict()["stage1_hadamard"] == {"applied": False}
    assert ckpt_file.exists() and len(mon.step_timings) == 4

    art_nr = run_lean_guided_transpile_v80(
        model,
        calib,
        prompt,
        config=TranspileRecipeConfigV80(
            context_len=64,
            apply_hadamard=False,
            bridge_config=b_cfg,
            mtp_config=MTPConfigV80(gamma=2, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=1),
            decode_config=SelfSpecDecodeConfigV80(max_new_tokens=3, gamma=2, vocab_cap=16, temperature=0.0),
            verify_greedy_parity=False,
            restore_model_after_run=False,
        ),
    )
    assert art_nr.spec_vs_installed_target_parity_exact is None and art_nr.stage1_handle.active is True
    art_nr.stage1_handle.restore()

    # Speculative-vs-installed divergence guard & rollback
    with monkeypatch.context() as mp:
        mp.setattr(
            "chord_v80.transpile_recipe.recipe.direct_greedy_generate_v80",
            lambda m, p, n, **kw: torch.zeros((int(p.shape[0]), int(p.shape[1]) + n), dtype=torch.int64),
        )
        with pytest.raises(RuntimeError, match="diverged"):
            run_lean_guided_transpile_v80(
                model,
                calib,
                prompt,
                config=TranspileRecipeConfigV80(
                    context_len=64,
                    bridge_config=b_cfg,
                    mtp_config=MTPConfigV80(gamma=2, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=1),
                    decode_config=SelfSpecDecodeConfigV80(max_new_tokens=4, gamma=2, vocab_cap=16, temperature=0.0),
                ),
            )
        assert getattr(model, "_chord_bridge_wrapper", None) is None

    # CLI --live-hf validation + mocked CUDA probe_packages & strict_stop_and_fix (P1-9!)
    assert main(["--live-hf"]) == 2
    with pytest.raises(RuntimeError, match="fail-closed on non-CUDA"):
        run_live_hf_v80("dummy/model", device="cpu")
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(RuntimeError, match="is_available"):
            run_live_hf_v80("dummy/model", device="cuda")

    live_out = tmp_path / "live_mock.json"
    mini = build_mini_qwen2_v80(MiniQwen2ConfigV80(), seed=55)
    seen_prov_kwargs: list[dict[str, Any]] = []
    seen_mon_kwargs: list[dict[str, Any]] = []
    orig_build_prov = recipe_mod.build_run_provenance_v80
    orig_mon_cls = recipe_mod.GPUMonitorThreadV80

    def _spy_prov(*a: Any, **kw: Any) -> Any:
        seen_prov_kwargs.append(dict(kw))
        return orig_build_prov(*a, **kw)

    def _spy_mon(*a: Any, **kw: Any) -> Any:
        seen_mon_kwargs.append(dict(kw))
        return orig_mon_cls(*a, **kw)

    class _FakeTok:
        @staticmethod
        def from_pretrained(mid: str) -> Any:
            del mid
            return lambda text, return_tensors="pt": {"input_ids": torch.randint(0, 64, (1, 10), dtype=torch.int64)}

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(mid: str, torch_dtype: Any = None) -> nn.Module:
            del mid, torch_dtype
            return mini

    fake_tf = types.SimpleNamespace(AutoTokenizer=_FakeTok, AutoModelForCausalLM=_FakeAutoModel)
    real_import = recipe_mod.importlib.import_module
    real_t_to = torch.Tensor.to

    def _cpu_t_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        new_args = tuple(
            torch.device("cpu") if isinstance(x, torch.device) and x.type == "cuda" else x for x in args
        )
        if isinstance(kwargs.get("device"), torch.device) and kwargs["device"].type == "cuda":
            kwargs = {**kwargs, "device": torch.device("cpu")}
        return real_t_to(self, *new_args, **kwargs)

    with monkeypatch.context() as mp:
        mp.delenv("CUBLAS_EMULATE_DOUBLE_PRECISION", raising=False)
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(
            recipe_mod.importlib,
            "import_module",
            lambda name: fake_tf if name == "transformers" else real_import(name),
        )
        mp.setattr(torch.Tensor, "to", _cpu_t_to)
        mp.setattr(nn.Module, "to", lambda self, *a, **kw: self)
        mp.setattr(recipe_mod, "build_run_provenance_v80", _spy_prov)
        mp.setattr(recipe_mod, "GPUMonitorThreadV80", _spy_mon)
        mp.setattr(
            recipe_mod,
            "TranspileRecipeConfigV80",
            lambda **kw: TranspileRecipeConfigV80(
                hub_spec_name=kw.get("hub_spec_name", "hubQwen2505B"),
                context_len=64,
                apply_hadamard=True,
                hadamard_verify_tol=1e-4,
                bridge_config=BridgeDecodeConfigV80(
                    arm="A7", max_seq_len=64, sink_len=2, local_window=4, page_size=4, use_cuda_graph=False
                ),
                mtp_config=MTPConfigV80(gamma=2, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=2),
                decode_config=SelfSpecDecodeConfigV80(max_new_tokens=4, gamma=2, vocab_cap=16, temperature=0.0),
                verify_greedy_parity=True,
                probe_packages=kw.get("probe_packages", False),
                restore_model_after_run=True,
            ),
        )
        rc = main(
            [
                "--live-hf",
                "--model-id",
                "mock/qwen2",
                "--device",
                "cuda",
                "--gamma",
                "2",
                "--max-new-tokens",
                "4",
                "--output",
                str(live_out),
            ]
        )
        assert rc == 0
        assert os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION") == "1"
        assert seen_prov_kwargs[-1].get("probe_packages") is True
        assert seen_mon_kwargs[-1].get("strict_stop_and_fix") is True
        assert loads_strict_rfc8259(live_out.read_text(encoding="utf-8"))["mode"] == "live_hf"
        res_live2 = run_live_hf_v80("mock/qwen2", device="cuda", gamma=2, max_new_tokens=4)
        assert res_live2["mode"] == "live_hf"
        # P1-9: Even if CUBLAS_EMULATE_DOUBLE_PRECISION=="1", conflicting STRATEGY MUST be overwritten!
        mp.setenv("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
        mp.setenv("CUBLAS_EMULATION_STRATEGY", "wrong_strategy")
        _ = run_live_hf_v80("mock/qwen2", device="cuda", gamma=2, max_new_tokens=4)
        assert os.environ.get("CUBLAS_EMULATION_STRATEGY") == "performant"


