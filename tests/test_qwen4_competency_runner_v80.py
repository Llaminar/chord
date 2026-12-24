# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Unit & end-to-end tests for Step 2 Qwen4 Option C competency runner (MMLU / GSM8K / HumanEval)."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

import chord_v80.qwen4_moe_transpile.competency_runner as comp_mod
from chord_v80.hub.json_strict import loads_strict_rfc8259
from chord_v80.hub.provenance import validate_run_provenance_v80
from chord_v80.qwen4_moe_transpile.competency_runner import (
    Qwen4FastCompetencyAdapterV80,
    _parse_pillars_v80,
    _resolve_pad_id_v80,
    _strip_left_pad_sequences_v80,
    build_qwen4_competency_parser_v80,
    main_qwen4_competency_v80,
    run_qwen4_competency_eval_v80,
    run_qwen4_competency_smoke_v80,
)
from chord_v80.qwen4_moe_transpile.streaming_builder import (
    build_mini_qwen4_config_v80,
    build_mini_qwen4_teacher_v80,
    build_option_c_student_streaming_v80,
)
from chord_v80.qwen4_moe_transpile.student_checkpoint import save_qwen4_student_checkpoint_v80


class _SingleCharTok:
    """Minimal 1-token-per-char tokenizer for exact single-token MMLU / GSM8K / HumanEval testing."""

    def __init__(self, vocab_size: int, eos_token_id: int, pad_token_id: int | None = None) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.all_special_ids = [eos_token_id]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        if text.startswith(" ") and len(text) == 2:
            return [ord(text[1]) % (self.vocab_size - 2) + 1]
        return [((ord(ch) % (self.vocab_size - 2)) + 1) for ch in text] or [1]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return "".join(chr(32 + (int(t) % 90)) for t in ids)


def _build_mini_student_and_pt(tmp_path: Path) -> tuple[Any, Path]:
    cfg = build_mini_qwen4_config_v80()
    teacher = build_mini_qwen4_teacher_v80(cfg, seed=202701, device="cpu", dtype=torch.bfloat16)
    gen = torch.Generator(device="cpu").manual_seed(202702)
    cal = torch.randint(0, cfg.vocab_size, (2, 12), generator=gen, dtype=torch.int64)
    built = build_option_c_student_streaming_v80(teacher, cal, quantize_w8=True, enforce_admission=True)
    student = built["student"]
    pt = tmp_path / "mini_student.pt"
    save_qwen4_student_checkpoint_v80(student, pt, metadata={"synthetic_verification_only": True})
    return student, pt


def test_qwen4_competency_adapter_pad_free_exactness_and_batching_v80(tmp_path: Path) -> None:
    """Verify pad-free single/multi-token choice scoring, B=1/B=N fast decode, EOS & validation errors."""
    student, _ = _build_mini_student_and_pt(tmp_path)
    cfg = student.cfg

    # Helper edge cases: strip_left_pad (mask=None, normal, all-zero mask), pad_id, pillar parser.
    raw_ids = torch.tensor([[0, 0, 5, 6], [0, 7, 8, 9]], dtype=torch.int64)
    assert _strip_left_pad_sequences_v80(raw_ids, None) == [[0, 0, 5, 6], [0, 7, 8, 9]]
    mask = torch.tensor([[0, 0, 1, 1], [0, 0, 0, 0]], dtype=torch.int64)
    assert _strip_left_pad_sequences_v80(raw_ids, mask) == [[5, 6], [9]]
    assert _resolve_pad_id_v80(_SingleCharTok(cfg.vocab_size, 127, pad_token_id=42), {127}) == 42
    assert _resolve_pad_id_v80(_SingleCharTok(cfg.vocab_size, 127, pad_token_id=None), {127}) == 127
    assert _resolve_pad_id_v80(_SingleCharTok(cfg.vocab_size, 127, pad_token_id=None), set()) == 0
    assert _parse_pillars_v80("mmlu, gsm8k, mmlu") == ["mmlu", "gsm8k"]
    with pytest.raises(ValueError, match="At least one pillar"):
        _parse_pillars_v80(" , ")
    with pytest.raises(ValueError, match="Unsupported pillar"):
        _parse_pillars_v80(["mmlu", "unknown"])

    # Adapter validation errors.
    with pytest.raises(TypeError, match="Qwen4OptionCModelV80"):
        Qwen4FastCompetencyAdapterV80(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="batch_size"):
        Qwen4FastCompetencyAdapterV80(student, batch_size=0)
    with pytest.raises(ValueError, match="max_ctx"):
        Qwen4FastCompetencyAdapterV80(student, max_ctx=8)

    adapter = Qwen4FastCompetencyAdapterV80(student, batch_size=2, max_ctx=64, enable_cuda_graph=False)
    assert adapter.stats_summary()["effective_decode_tok_s"] == 0.0

    # 1. Single-token choice scoring: exact match to unpadded student(seq) despite left padding!
    p_ids = torch.tensor([[0, 0, 4, 5, 6], [7, 8, 9, 10, 11]], dtype=torch.int64)
    p_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.int64)
    sc_single = adapter.score_choices(student, p_ids, [[[12], [13]], [[14], [15]]], attention_mask=p_mask)
    with torch.no_grad():
        lp0 = F.log_softmax(student(torch.tensor([[4, 5, 6]]), logits_to_keep=1)["logits"][0, -1].float(), dim=-1)
        lp1 = F.log_softmax(
            student(torch.tensor([[7, 8, 9, 10, 11]]), logits_to_keep=1)["logits"][0, -1].float(), dim=-1
        )
    assert float((sc_single[0] - lp0[torch.tensor([12, 13])]).abs().max().item()) < 1.0e-5
    assert float((sc_single[1] - lp1[torch.tensor([14, 15])]).abs().max().item()) < 1.0e-5

    # 2. Multi-token choice scoring with length_normalize=False and length_normalize=True.
    sc_raw = adapter.score_choices(
        student, p_ids[:1], [[[12, 13], [14, 15]]], attention_mask=p_mask[:1], length_normalize=False
    )
    sc_norm = adapter.score_choices(
        student, p_ids[:1], [[[12, 13], [14, 15]]], attention_mask=p_mask[:1], length_normalize=True
    )
    assert float((sc_norm - sc_raw / 2.0).abs().max().item()) < 1.0e-5

    # 3. Batched generation: same-length pair uses B=2 engine, singleton uses B=1 engine, plus EOS & max_new=0.
    g_ids = torch.tensor([[0, 4, 5, 6], [0, 7, 8, 9], [1, 2, 3, 4]], dtype=torch.int64)
    g_mask = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1]], dtype=torch.int64)
    out_gen = adapter.generate(student, g_ids, g_mask, max_new_tokens=4, eos_token_id=127, pad_token_id=0)
    assert out_gen["is_transpiled_chord"] is True
    assert tuple(out_gen["generated_ids"].shape) == (3, 4)
    assert adapter.fast_bn_calls >= 1 and adapter.fast_b1_calls >= 1
    assert adapter.stats_summary()["effective_decode_tok_s"] > 0.0

    # Force immediate EOS hit on first generated token + partial-batch (k=2 on B=3) + max_new_tokens=0.
    first_tok = int(out_gen["generated_ids"][0, 0].item())
    out_eos = adapter.generate(student, g_ids[:2], g_mask[:2], max_new_tokens=4, eos_token_id=(first_tok,))
    assert int(out_eos["gen_lengths"][0].item()) == 1
    adapter3 = Qwen4FastCompetencyAdapterV80(student, batch_size=3, max_ctx=64, enable_cuda_graph=False)
    out_pad_b = adapter3.generate(student, g_ids[:2], g_mask[:2], max_new_tokens=2, eos_token_id=None)
    assert tuple(out_pad_b["generated_ids"].shape) == (2, 2) and adapter3.fast_bn_calls == 1
    out_zero = adapter.generate(student, g_ids[:1], g_mask[:1], max_new_tokens=0, eos_token_id=None)
    assert int(out_zero["gen_lengths"][0].item()) == 0
    # Guard prompt exceeding static max_ctx (clamps cleanly without raising).
    adapter_sm = Qwen4FastCompetencyAdapterV80(student, batch_size=1, max_ctx=16, enable_cuda_graph=False)
    long_p = torch.ones((1, 20), dtype=torch.int64)
    out_long = adapter_sm.generate(student, long_p, None, max_new_tokens=4, eos_token_id=None)
    assert int(out_long["gen_lengths"][0].item()) == 0


def test_qwen4_competency_smoke_hf_loaders_and_cli_v80(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify full smoke provenance, mocked HF dataset loaders, CUDA paths, CLI & __main__ execution."""
    # 1. End-to-end synthetic smoke + strict RFC-8259 JSON + validate_run_provenance_v80.
    smoke_json = tmp_path / "comp_smoke.json"
    rep = run_qwen4_competency_smoke_v80(tmp_path, output_json=smoke_json, argv=["--smoke"])
    assert rep["ok"] is True and rep["status"] == "completed"
    assert set(rep["pillars"].keys()) == {"mmlu", "gsm8k", "humaneval"}
    parsed = loads_strict_rfc8259(smoke_json.read_text(encoding="utf-8"))
    validate_run_provenance_v80(parsed["run_provenance"])

    # 2. Mocked HF dataset loader path (cais/mmlu, openai/gsm8k, openai/openai_humaneval) + default tokenizer hook.
    student, pt_path = _build_mini_student_and_pt(tmp_path)
    tok = _SingleCharTok(student.cfg.vocab_size, eos_token_id=int(student.cfg.eos_token_id or 127))
    fake_rev = "a" * 40

    def _fake_load_dataset(ds_id: str, *_args: Any, **_kw: Any) -> list[dict[str, Any]]:
        if ds_id == "cais/mmlu":
            return [
                {"question": "1+1?", "choices": ["1", "2", "3", "4"], "answer": 1, "subject": "college_mathematics"},
                {"question": "2+2?", "choices": ["2", "3", "4", "5"], "answer": 2, "subject": "world_religions"},
            ]
        if ds_id == "openai/gsm8k":
            return [{"question": "3+4?", "answer": "3+4=7 #### 7"}]
        return [
            {
                "task_id": "HumanEval/0",
                "prompt": "def add(x, y):\n",
                "test": "def check(fn):\n    assert fn(1, 2) == 3\n",
                "entry_point": "add",
                "canonical_solution": "    return x + y\n",
            }
        ]

    hf_json = tmp_path / "comp_hf_mock.json"
    with monkeypatch.context() as mp:
        mp.setattr(comp_mod, "_load_real_tokenizer_v80", lambda _p, _m: tok)
        rep_hf = run_qwen4_competency_eval_v80(
            pt_path,
            checkpoint_dir=tmp_path,
            device="cpu",
            pillars="mmlu,gsm8k,humaneval",
            batch_size=2,
            mmlu_items=2,
            gsm8k_items=1,
            humaneval_items=1,
            max_new_tokens=3,
            max_ctx=64,
            enable_cuda_graph=False,
            output_json=hf_json,
            load_dataset_fn=_fake_load_dataset,
            dataset_revisions={
                "cais/mmlu": fake_rev,
                "openai/gsm8k": fake_rev,
                "openai/openai_humaneval": fake_rev,
            },
        )
    assert rep_hf["ok"] is True
    assert rep_hf["dataset_revisions"]["cais/mmlu"] == fake_rev
    assert rep_hf["pillars"]["mmlu"]["num_items"] == 2
    assert rep_hf["pillars"]["gsm8k"]["num_problems"] == 1
    assert rep_hf["pillars"]["humaneval"]["num_problems"] == 1

    # 3. Mocked CUDA synchronize/peak-VRAM & CUDAGraph capture branches on adapter + runner.
    sync_calls: list[Any] = []
    cap_calls: list[int] = []
    with monkeypatch.context() as mp:
        mp.setattr(comp_mod.torch.cuda, "synchronize", sync_calls.append)
        mp.setattr(comp_mod.torch.cuda, "reset_peak_memory_stats", lambda _d: None)
        mp.setattr(comp_mod.torch.cuda, "max_memory_allocated", lambda _d: 16384)
        mp.setattr(comp_mod.torch.cuda, "empty_cache", lambda: None)
        mp.setattr(comp_mod, "load_qwen4_student_checkpoint_v80", lambda p, **_k: (student, {"path": str(p)}))
        mp.setattr(
            comp_mod,
            "evaluate_multiple_choice_v80",
            lambda *_a, **_k: {
                "benchmark": "mmlu",
                "num_items": 1,
                "num_correct": 1,
                "accuracy": 1.0,
                "elapsed_sec": 0.1,
            },
        )
        rep_cu = run_qwen4_competency_eval_v80(
            pt_path,
            device="cuda",
            pillars="mmlu",
            batch_size=1,
            mmlu_items=1,
            max_ctx=64,
            enable_cuda_graph=False,
            tokenizer=tok,
            load_dataset_fn=_fake_load_dataset,
            dataset_revisions={"cais/mmlu": fake_rev},
            synthetic_verification_only=True,
        )
        assert rep_cu["peak_vram_bytes"] == 16384

        # Exercise adapter CUDA sync + capture_cuda_graph branch with a lightweight mock engine.
        ad_cu = Qwen4FastCompetencyAdapterV80(student, batch_size=1, max_ctx=64, enable_cuda_graph=False)
        ad_cu.dev = torch.device("cuda:0")
        ad_cu.enable_cuda_graph = True

        class _FakeEng:
            max_ctx = 64
            enable_cuda_graph = True
            _graph = None

            def load_from_eager_cache(self, _c: Any) -> None:
                return None

            def capture_cuda_graph(self, *, warmup_steps: int = 2) -> bool:
                cap_calls.append(warmup_steps)
                self._graph = object()
                return True

            def decode_step(self, _tok: torch.Tensor, *, use_graph: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
                _ = use_graph
                return torch.zeros((1, 1, student.cfg.vocab_size)), torch.tensor([127], dtype=torch.int64)

        ad_cu._eng_b1 = _FakeEng()  # type: ignore[assignment]
        mp.setattr(
            ad_cu, "student", lambda p, **_k: {"logits": torch.zeros((1, 1, student.cfg.vocab_size)), "cache": {}}
        )
        orig_tensor = comp_mod.torch.tensor
        mp.setattr(comp_mod.torch, "tensor", lambda data, device=None, dtype=None: orig_tensor(data, dtype=dtype))
        gens, _, _ = ad_cu._decode_uniform_group([[1, 2, 3]], eos_set={127}, max_new_tokens=2)
        assert cap_calls == [2] and len(sync_calls) >= 3 and len(gens[0]) == 2

    # 4. CLI parser, main_qwen4_competency_v80 (--smoke, --student-pt, error path) & __main__ entrypoint.
    parser = build_qwen4_competency_parser_v80()
    with pytest.raises(SystemExit):
        parser.parse_args(["--smo"])
    cli_j = tmp_path / "cli_smoke.json"
    assert main_qwen4_competency_v80(["--smoke", "--output-json", str(cli_j)]) == 0
    assert loads_strict_rfc8259(cli_j.read_text(encoding="utf-8"))["ok"] is True
    assert main_qwen4_competency_v80(["--student-pt", str(tmp_path / "missing.pt"), "--device", "cpu"]) == 1
    with monkeypatch.context() as mp:
        mp.setattr(comp_mod, "run_qwen4_competency_eval_v80", lambda *_a, **_k: {"ok": True})
        assert main_qwen4_competency_v80(["--student-pt", str(pt_path), "--device", "cpu"]) == 0
        mp.setattr(
            sys, "argv", ["competency_runner.py", "--student-pt", str(tmp_path / "missing.pt"), "--device", "cpu"]
        )
        with pytest.raises(SystemExit) as ex_m:
            runpy.run_path(str(Path(comp_mod.__file__)), run_name="__main__")
        assert ex_m.value.code == 1
