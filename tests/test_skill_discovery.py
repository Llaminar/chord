# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit, Round 2 B01-B26/N01-N08 regression, purity & coverage suite for ``chord_v80.skill_discovery``."""

from __future__ import annotations

import ast
import contextlib
import functools
import gc
import json
import math
import os
import subprocess
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

import chord_v80.skill_discovery as sd
from chord_v80.skill_discovery import cli as cli_mod
from chord_v80.skill_discovery import live_helpers as lh_mod
from chord_v80.skill_discovery import live_runner as lr_mod
from chord_v80.skill_discovery import sandbox_eval as sb_mod
from chord_v80.skill_discovery import static_graph_engine as sge
from chord_v80.skill_discovery import triton_byte_gkd as tbg
from chord_v80.skill_discovery import triton_byte_gkd_src as tbg_src

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "src" / "chord_v80" / "skill_discovery"
FACADE_PATH = REPO_ROOT / "benchmarks" / "v7_0_transport" / "skill_transfer_discovery_v80.py"


class _MockHFOutput:
    def __init__(self, hidden: torch.Tensor, cache: Any = None, *, legacy_past: bool = False) -> None:
        self.last_hidden_state = hidden
        if legacy_past:
            self.past_key_values = cache
        else:
            self.cache = cache


class _MockHFMixer(nn.Module):
    def __init__(self, d_model: int, *, is_gdn: bool) -> None:
        super().__init__()
        self.is_gdn = bool(is_gdn)
        if is_gdn:
            self.out_proj = nn.Linear(d_model, d_model, bias=False)
        else:
            self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.out_proj(h) if self.is_gdn else self.o_proj(h)


class _MockHFMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.relu(self.up(h)))


class _MockHFLayer(nn.Module):
    """Mimics HF Qwen2.5 (self_attn.o_proj) or Qwen3.5 Hybrid (linear_attn.out_proj) + mlp.down_proj."""

    def __init__(self, d_model: int, d_ff: int, *, is_gdn: bool) -> None:
        super().__init__()
        self.is_gdn = bool(is_gdn)
        if is_gdn:
            self.linear_attn = _MockHFMixer(d_model, is_gdn=True)
        else:
            self.self_attn = _MockHFMixer(d_model, is_gdn=False)
        self.mlp = _MockHFMLP(d_model, d_ff)

    def forward(self, h: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        mix_mod = self.linear_attn if self.is_gdn else self.self_attn
        h = h + mix_mod(h)
        h = h + self.mlp(h)
        return h


class _MockHFBackbone(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        d_ff: int,
        layer_is_gdn: list[bool],
        *,
        return_tuple: bool = False,
        legacy_past: bool = False,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([_MockHFLayer(d_model, d_ff, is_gdn=g) for g in layer_is_gdn])
        self.norm = nn.LayerNorm(d_model)
        self.return_tuple = bool(return_tuple)
        self.legacy_past = bool(legacy_past)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        cache: Any = None,
        cache_position: torch.Tensor | None = None,
        use_cache: bool = False,
        return_dict: bool = True,
    ) -> Any:
        h = self.embed_tokens(input_ids)
        if attention_mask is not None:
            h = h * attention_mask.to(dtype=h.dtype).unsqueeze(-1)
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        next_c = (int(cache) + 1) if isinstance(cache, int) else (1 if use_cache else None)
        if self.return_tuple:
            return (h, next_c)
        return _MockHFOutput(h, cache=next_c, legacy_past=self.legacy_past)


class _MockHFCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        d_ff: int,
        layer_is_gdn: list[bool],
        *,
        nested_language_model: bool = False,
        return_tuple: bool = False,
        legacy_past: bool = False,
        lm_bias: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        bb = _MockHFBackbone(
            vocab_size, d_model, d_ff, layer_is_gdn, return_tuple=return_tuple, legacy_past=legacy_past
        )
        if nested_language_model:
            wrapper = nn.Module()
            wrapper.language_model = bb
            self.model = wrapper
        else:
            self.model = bb
        self.lm_head = nn.Linear(d_model, vocab_size, bias=lm_bias)
        if not lm_bias:
            self.lm_head.weight = bb.embed_tokens.weight


def test_b01_b26_physical_lock_zero_skill_porting_and_ozaki_preimport(monkeypatch: pytest.MonkeyPatch) -> None:
    """B01 & B26: zero skill_porting/datasets/numpy/pragma/assert in src + pre-import Ozaki defaults."""
    py_files = sorted(PKG_DIR.glob("*.py"))
    assert len(py_files) >= 18
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        assert "# pragma: no cover" not in text, f"Forbidden pragma in {path}"
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Assert), f"Forbidden bare assert in {path}"
            if isinstance(node, ast.Call):
                assert all(kw.arg != "preexec_fn" for kw in node.keywords), f"Forbidden preexec_fn in {path}"
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "numpy" and not alias.name.startswith("numpy.")
                    assert alias.name != "datasets"
                    assert not alias.name.startswith("chord_v80.skill_porting")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "numpy" and not mod.startswith("numpy.")
                assert mod != "datasets"
                assert not mod.startswith("chord_v80.skill_porting")

    # Fresh subprocess check: importing skill_discovery loads ZERO skill_porting & sets Ozaki env vars
    env = dict(os.environ)
    env.pop("CUBLAS_EMULATE_DOUBLE_PRECISION", None)
    env.pop("CUBLAS_EMULATION_STRATEGY", None)
    proc = subprocess.run(
        [
            sys.executable, "-B", "-Werror", "-c",
            (
                "import os, sys, chord_v80.skill_discovery as sd; "
                "bad = [m for m in sys.modules if m.startswith('chord_v80.skill_porting') or m == 'datasets']; "
                "assert not bad, f'Forbidden modules loaded: {bad}'; "
                "oz = sd.verify_ozaki_fp64_env_v80(); "
                "assert oz['ok'], f'Ozaki not set before torch: {oz}'"
            ),
        ],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout

    # verify_ozaki_fp64_env_v80 fails closed when env vars are missing/wrong or torch pre-imported
    monkeypatch.setenv("CUBLAS_EMULATE_DOUBLE_PRECISION", "0")
    assert sd.verify_ozaki_fp64_env_v80(strict_import_order=False)["ok"] is False
    monkeypatch.setenv("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
    monkeypatch.setenv("CUBLAS_EMULATION_STRATEGY", "performant")
    assert sd.verify_ozaki_fp64_env_v80(strict_import_order=False)["ok"] is True


def test_config_validation_derived_checkpoints_and_priority_shedding() -> None:
    cfg = sd.DiscoveryConfigV80()
    cfg.validate()
    d = cfg.to_dict()
    assert d["rank"] == 16 and d["max_wall_sec"] == 5400.0

    # N06: derived eval checkpoints for arbitrary --n-train-steps
    assert sd.derive_eval_checkpoints_v80(48) == (0, 12, 24, 48)
    assert sd.derive_eval_checkpoints_v80(12) == (0, 3, 6, 12)
    assert sd.derive_eval_checkpoints_v80(1) == (0, 1)
    with pytest.raises(ValueError):
        sd.derive_eval_checkpoints_v80(0)

    for bad_cfg in (
        sd.DiscoveryConfigV80(rank=True),  # type: ignore[arg-type]
        sd.DiscoveryConfigV80(rank=0),
        sd.DiscoveryConfigV80(rank=9999),
        sd.DiscoveryConfigV80(obstruction_ranks=()),
        sd.DiscoveryConfigV80(eval_checkpoints=(0, 12)),
        sd.DiscoveryConfigV80(injection_alphas=()),
        sd.DiscoveryConfigV80(injection_alphas=(0.0,)),
        sd.DiscoveryConfigV80(tangent_alphas=(0.0, 0.5)),
        sd.DiscoveryConfigV80(tangent_alphas=(0.0, 1.0, 1.5)),
        sd.DiscoveryConfigV80(gkd_beta=1.5),
        sd.DiscoveryConfigV80(ridge_rho=float("nan")),
        sd.DiscoveryConfigV80(ridge_rho=False),  # type: ignore[arg-type]
        sd.DiscoveryConfigV80(max_prose_kl=-0.1),
    ):
        with pytest.raises(ValueError):
            bad_cfg.validate()

    p_full = sd.select_priority_shedding_plan_v80(
        700.0, projected_gkd_sec=100.0, projected_dense_sec=100.0, projected_exploratory_sec=100.0, max_wall_sec=1200.0
    )
    assert p_full["admitted"] and p_full["dropped_optional_stages"] == [] and p_full["run_gkd_extension"]
    p_drop1 = sd.select_priority_shedding_plan_v80(
        950.0, projected_gkd_sec=150.0, projected_dense_sec=100.0, projected_exploratory_sec=100.0, max_wall_sec=1200.0
    )
    assert p_drop1["admitted"] and p_drop1["dropped_optional_stages"] == ["extended_gkd_comparison"]
    p_drop2 = sd.select_priority_shedding_plan_v80(
        1050.0, projected_gkd_sec=150.0, projected_dense_sec=100.0, projected_exploratory_sec=100.0, max_wall_sec=1200.0
    )
    assert p_drop2["admitted"] and len(p_drop2["dropped_optional_stages"]) == 2
    p_drop3 = sd.select_priority_shedding_plan_v80(
        1150.0, projected_gkd_sec=150.0, projected_dense_sec=150.0, projected_exploratory_sec=150.0, max_wall_sec=1200.0
    )
    assert p_drop3["admitted"] and len(p_drop3["dropped_optional_stages"]) == 3
    p_defer = sd.select_priority_shedding_plan_v80(
        1400.0, projected_gkd_sec=100.0, projected_dense_sec=100.0, projected_exploratory_sec=100.0, max_wall_sec=1200.0
    )
    assert (not p_defer["admitted"]) and p_defer["action"] == "report_pilot_and_defer"


def test_b01_b02_dev_manifest_adversarial_hardening_and_parity(tmp_path: Path) -> None:
    """B01 & B02: strict allowlists, deep scanner, _strict_int, boundary, raw content hashes & disjointness."""
    from chord_v80.skill_porting.dataset_splits import compute_task_fingerprints_v80

    sample_mbpp = {
        "task_id": 42,
        "prompt": "Write a function to add two numbers.",
        "code": "async def add_two(a: int, b: int) -> int:\n    return a + b\n",
        "test_list": ["assert add_two(1, 2) == 3"],
        "test_setup_code": "X = 1",
        "test_imports": ["import math"],
    }
    fp_ref = compute_task_fingerprints_v80(sample_mbpp)
    fp_ours = sd.compute_dev_task_fingerprint_v80(sample_mbpp)
    for key in ("prompt_sha256", "code_ast_sha256", "formatted_prompt_sha256", "tests_sha256"):
        assert fp_ours[key] == fp_ref[key]

    # B02: bracket-aware signature fallback on malformed annotated code + no-def fallback
    bad_ann = {
        "task_id": "bad_ann",
        "prompt": "Annotated broken body",
        "code": "def foo(x: dict[str, int], y: list[int] = [1, 2]) -> tuple[int, int]:\n    return (x[\n",
        "test_list": ["assert True"],
        "test_imports": "import os",
    }
    _, sig_ann = sd.format_dev_task_prompt_v80(bad_ann)
    assert sig_ann == "def foo(x: dict[str, int], y: list[int] = [1, 2]) -> tuple[int, int]:"
    assert len(sd.compute_dev_task_fingerprint_v80(bad_ann)["code_ast_sha256"]) == 64
    no_def = {"prompt": "No def", "code": "x = 1", "test_list": []}
    assert sd.format_dev_task_prompt_v80(no_def)[1] == "def solve(*args):"

    # Export & round-trip load
    man = sd.build_synthetic_dev_manifest_v80(n_cal=4, n_int=4, n_donor=2, n_val=2)
    mpath = tmp_path / "dev_manifest.json"
    exp = sd.export_dev_only_manifest_v80(
        cal_train=man["splits"]["cal_train"],
        internal_val=man["splits"]["internal_val_sel"] + man["splits"]["internal_val_diag"],
        donor_screen_val=man["splits"]["donor_screen_val"],
        functional_val=man["splits"]["functional_val"],
        wt2_train=man["splits"]["wt2_train"],
        wt2_val=man["splits"]["wt2_val"],
        output_path=mpath,
        expected_dev_hashes={"cal_train": man["split_hashes"]["cal_train"]},
        source_metadata={"nested": [["ok_str"], ("ok_tup", 1)]},
    )
    loaded = sd.load_verified_dev_manifest_v80(
        mpath, expected_dev_hashes={"cal_train": exp["split_hashes"]["cal_train"]}
    )
    assert loaded["functional_test_locked"] is True and loaded["test_rows_included"] == 0

    with pytest.raises(ValueError, match="hash"):
        sd.load_verified_dev_manifest_v80(mpath, strict_archived_hashes=True)
    with pytest.raises(FileNotFoundError):
        sd.load_verified_dev_manifest_v80(tmp_path / "missing.json")

    # B01: Deep nested list [["functional_test"]] and nested dict rejected!
    with pytest.raises(ValueError, match="Forbidden test-panel"):
        sd.export_dev_only_manifest_v80(
            cal_train=man["splits"]["cal_train"],
            internal_val=man["splits"]["internal_val_sel"] + man["splits"]["internal_val_diag"],
            donor_screen_val=man["splits"]["donor_screen_val"],
            functional_val=man["splits"]["functional_val"],
            wt2_train=man["splits"]["wt2_train"],
            wt2_val=man["splits"]["wt2_val"],
            source_metadata={"deep": [["functional_test"]]},
        )
    with pytest.raises(ValueError, match="Forbidden test-panel|mapping"):
        sd.export_dev_only_manifest_v80(
            cal_train=man["splits"]["cal_train"],
            internal_val=man["splits"]["internal_val_sel"] + man["splits"]["internal_val_diag"],
            donor_screen_val=man["splits"]["donor_screen_val"],
            functional_val=man["splits"]["functional_val"],
            wt2_train=man["splits"]["wt2_train"],
            wt2_val=man["splits"]["wt2_val"],
            source_metadata={"deep": [[{"functional_test": []}]]},
        )
    with pytest.raises(ValueError, match="Forbidden test-panel"):
        sd.export_dev_only_manifest_v80(
            cal_train=man["splits"]["cal_train"],
            internal_val=man["splits"]["internal_val_sel"] + man["splits"]["internal_val_diag"],
            donor_screen_val=man["splits"]["donor_screen_val"],
            functional_val=man["splits"]["functional_val"],
            wt2_train=man["splits"]["wt2_train"],
            wt2_val=man["splits"]["wt2_val"],
            source_metadata={"deep": {"functional_test": []}},
        )

    # B01 & B02 adversarial mutations on loaded manifest: ALL must fail closed!
    def _move_sel_to_diag(d: dict[str, Any]) -> None:
        row = d["splits"]["internal_val_sel"].pop()
        d["splits"]["internal_val_diag"].insert(0, row)
        d["counts"]["internal_val_sel"] -= 1
        d["counts"]["internal_val_diag"] += 1

    def _add_code_comment(d: dict[str, Any]) -> None:
        # Preserves AST hash (split_hashes) but breaks raw content_hashes!
        d["splits"]["cal_train"][0]["code"] = "# injected comment\n" + d["splits"]["cal_train"][0]["code"]

    mutations: list[tuple[str, Any]] = [
        ("not_dict", lambda _d: ["bad"]),
        ("extra_top_key", lambda d: d.__setitem__("extra_secret", 1)),
        ("extra_split_key", lambda d: d["splits"].__setitem__("extra_split", [])),
        ("bad_schema", lambda d: d.__setitem__("schema_version", "wrong")),
        ("unlocked", lambda d: d.__setitem__("functional_test_locked", False)),
        ("float_test_rows", lambda d: d.__setitem__("test_rows_included", 0.9)),
        ("bool_test_rows", lambda d: d.__setitem__("test_rows_included", True)),
        ("bad_counts_key", lambda d: d["counts"].__setitem__("cal_train", 999)),
        ("bad_split_hashes_key", lambda d: d["split_hashes"].__setitem__("extra", "0" * 64)),
        ("bad_content_hashes_key", lambda d: d["content_hashes"].__setitem__("extra", "0" * 64)),
        ("empty_wt2_val", lambda d: d["splits"].__setitem__("wt2_val", [])),
        ("tampered_wt2", lambda d: d["splits"]["wt2_val"].__setitem__(0, "TAMPERED")),
        ("forbidden_nested_list", lambda d: d["source_metadata"].__setitem__("x", [["functional_test"]])),
        ("move_sel_to_diag", _move_sel_to_diag),
        ("code_comment_tamper", _add_code_comment),
        ("bad_sel_boundary", lambda d: d.__setitem__("selection_boundary", 1)),
        ("bad_task_type", lambda d: d["splits"]["cal_train"].__setitem__(0, "not_a_dict")),
        ("empty_prose_str", lambda d: d["splits"]["wt2_val"].__setitem__(0, "   ")),
    ]
    for name, fn in mutations:
        obj = json.loads(mpath.read_text(encoding="utf-8"))
        res = fn(obj)
        payload = res if res is not None else obj
        p_mut = tmp_path / f"mut_{name}.json"
        p_mut.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            sd.load_verified_dev_manifest_v80(p_mut)

    # B02: cross-split content/AST duplicate under DIFFERENT task_id AND wt2_train/wt2_val overlap rejected!
    t1 = {"task_id": 1, "prompt": "p1", "code": "def f1(x):\n    return x + 1\n", "test_list": ["assert f1(1)==2"]}
    t2 = {"task_id": 2, "prompt": "p2", "code": "def f2(x):\n    return x + 2\n", "test_list": ["assert f2(1)==3"]}
    t3 = {"task_id": 3, "prompt": "p3", "code": "def f3(x):\n    return x + 3\n", "test_list": ["assert f3(1)==4"]}
    t4 = {"task_id": 4, "prompt": "p4", "code": "def f4(x):\n    return x + 4\n", "test_list": ["assert f4(1)==5"]}
    t5 = {"task_id": 5, "prompt": "p5", "code": "def f5(x):\n    return x + 5\n", "test_list": ["assert f5(1)==6"]}
    # Duplicate AST under new task_id=99
    t_dup_ast = {"task_id": 99, "prompt": "p99", "code": t1["code"], "test_list": ["assert f1(2)==3"]}
    with pytest.raises(ValueError, match="collision"):
        sd.export_dev_only_manifest_v80(
            cal_train=[t1], internal_val=[t2, t3], donor_screen_val=[t4], functional_val=[t_dup_ast],
            wt2_train=["prose a"], wt2_val=["prose b"],
        )
    # Duplicate wt2_train vs wt2_val
    with pytest.raises(ValueError, match="overlap"):
        sd.export_dev_only_manifest_v80(
            cal_train=[t1], internal_val=[t2, t3], donor_screen_val=[t4], functional_val=[t5],
            wt2_train=["same prose"], wt2_val=["same prose"],
        )
    base_kw: dict[str, Any] = {
        "cal_train": [t1], "internal_val": [t2, t3], "donor_screen_val": [t4],
        "functional_val": [t5], "wt2_train": ["a"], "wt2_val": ["b"],
    }
    for patch in (
        {"cal_train": [{**t1, "task_id": "  "}]},
        {"cal_train": [{**t1, "test_list": [""]}]},
        {"internal_val": [t2]},
        {"cal_train": []},
        {"wt2_train": []},
        {"expected_dev_hashes": {"cal_train": "0" * 64}},
    ):
        with pytest.raises(ValueError):
            sd.export_dev_only_manifest_v80(**{**base_kw, **patch})


def test_b18_b21_stats_pure_and_isolated_sandbox_eval(monkeypatch: pytest.MonkeyPatch) -> None:
    """B18 & B21: exact McNemar + pp-scale GPU bootstrap CI + thread-safe isolated sandbox & EOS strip."""
    # Exact McNemar
    m_eq = sd.exact_mcnemar_test_pure_v80([True, False], [True, False])
    assert m_eq["n10"] == 0 and m_eq["n01"] == 0
    assert m_eq["exact_p_two_sided"] == 1.0 and m_eq["exact_p_greater"] == 1.0
    m_gt = sd.exact_mcnemar_test_pure_v80([True, True, True, True], [True, True, False, False])
    assert m_gt["n10"] == 2 and m_gt["n01"] == 0
    assert abs(m_gt["delta_pp"] - 50.0) < 1e-12
    assert abs(m_gt["exact_p_greater"] - 0.25) < 1e-12
    with pytest.raises(ValueError):
        sd.exact_mcnemar_test_pure_v80([], [])

    # B18: paired_bootstrap_ci_pure_v80 reports percentage points matching McNemar!
    diff_4 = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float64)
    ci_4 = sd.paired_bootstrap_ci_pure_v80(diff_4, n_bootstrap=400, seed=7)
    assert abs(ci_4["mean_pp"] - 50.0) < 1e-12
    assert ci_4["ci_lo_pp"] >= 0.0 and ci_4["ci_hi_pp"] <= 100.0
    for kw in (
        {"diff_per_task": torch.zeros((2, 2))},
        {"diff_per_task": diff_4, "n_bootstrap": 10},
        {"diff_per_task": diff_4, "chunk_size": 0},
        {"diff_per_task": diff_4, "alpha": 0.9},
    ):
        with pytest.raises(ValueError):
            sd.paired_bootstrap_ci_tensor_pure_v80(**kw)

    # B21: strip_eos_and_decode_v80 drops EOS token before decode
    tok_s = sd.SyntheticByteTokenizerV80(vocab_size=128, offset=0)
    raw_ids = [tok_s.eos_token_id] + tok_s.encode("return 1", add_special_tokens=False) + [tok_s.eos_token_id, 65]
    ids_with_eos = tok_s.encode("return 1", add_special_tokens=False) + [tok_s.eos_token_id, 65]
    assert sd.strip_eos_and_decode_v80(tok_s, ids_with_eos) == "return 1"
    assert sd.strip_eos_and_decode_v80(tok_s, raw_ids) == ""
    assert sd.strip_eos_and_decode_v80(tok_s, []) == ""
    tok_no_eos = SimpleNamespace(eos_token_id=None, decode=lambda ids: "x" * len(ids))
    assert sd.strip_eos_and_decode_v80(tok_no_eos, [1, 2]) == "xx"

    # B21: extract_python_completion_v80 handles fences, def-replacement, indented bodies & stop markers
    hdr = '"""Add 1."""\ndef add1(x):\n'
    c1 = sd.extract_python_completion_v80(hdr, "```python\ndef add1(x):\n    return x + 1\n```\nassert add1(1)==2")
    assert "return x + 1" in c1 and "assert add1" not in c1
    c2 = sd.extract_python_completion_v80(hdr, "    return x + 1\nif __name__ == '__main__':\n    pass\n")
    assert "def add1(x):" in c2 and "__main__" not in c2
    c3 = sd.extract_python_completion_v80(hdr, "return x + 1\n")
    assert "def add1(x):\nreturn x + 1" in c3

    # B21: isolated subprocess sandbox passes, fails assertion, catches syntax error, empty code, and timeout
    r_p = sd.run_python_unittest_isolated_v80(
        "def add1(x):\n    return x + 1\n", ["assert add1(2) == 3"], test_setup_code="import math\nK = 1"
    )
    assert r_p["passed"] is True and r_p["syntax_valid"] is True and r_p["error_type"] is None
    r_f = sd.run_python_unittest_isolated_v80("def add1(x):\n    return x + 2\n", ["assert add1(2) == 3"])
    assert (not r_f["passed"]) and r_f["syntax_valid"] and r_f["error_type"] == "AssertionError"
    r_s = sd.run_python_unittest_isolated_v80("def broken(:\n    pass\n", ["assert True"])
    assert (not r_s["passed"]) and (not r_s["syntax_valid"]) and r_s["error_type"] == "SyntaxError"
    r_emp = sd.run_python_unittest_isolated_v80("   ", ["assert True"])
    assert (not r_emp["passed"]) and (not r_emp["syntax_valid"]) and r_emp["error_type"] == "EmptyCode"
    for bad_sb in (
        {"candidate_code": "def f(): return 1", "test_assertions": [], "timeout_sec": 1.0},
        {"candidate_code": "def f(): return 1", "test_assertions": ["assert True"], "timeout_sec": 0.01},
        {"candidate_code": "def f(): return 1", "test_assertions": ["assert True"], "memory_mb": 4},
    ):
        with pytest.raises(ValueError):
            sd.run_python_unittest_isolated_v80(**bad_sb)
    r_t = sd.run_python_unittest_isolated_v80(
        "import time\ndef spin():\n    time.sleep(5)\n", ["spin()"], timeout_sec=0.3
    )
    assert (not r_t["passed"]) and r_t["syntax_valid"] and r_t["timed_out"] is True
    # Unreadable result file fallback
    class _CrashPopen:
        returncode = 1
        pid = 999999

        def wait(self, timeout: float | None = None) -> int:
            return 1

    monkeypatch.setattr(sb_mod.subprocess, "Popen", lambda *a, **kw: _CrashPopen())
    r_u = sd.run_python_unittest_isolated_v80("def f():\n    return 1\n", ["assert f()==1"])
    assert (not r_u["passed"]) and r_u["syntax_valid"] and r_u["error_type"] == "ProcessExit1"


def test_b05_byte_align_euro_fragment_and_fail_closed() -> None:
    """B05: lossless GPT-2 BPE / SentencePiece raw-byte recovery; € (0xE2 + 0x82AC) NOT corrupted to 0xEF!"""
    from chord_v80.skill_discovery.byte_align import _GPT2_U2B

    b2u = {b: u for u, b in _GPT2_U2B.items()}
    # Tokenizer A splits '€' (0xE2 0x82 0xAC) into token 2 = b'\xe2' and token 3 = b'\x82\xac', plus <0xE2> = token 4
    # Token 5 emits U+FFFD replacement char (must map to UNMAPPABLE 258, NOT 239!)
    vocab_a = {
        0: "<eos>",
        1: "<pad>",
        2: b2u[0xE2],
        3: b2u[0x82] + b2u[0xAC],
        4: "<0xE2>",
        5: "\ufffd",
        6: b2u[ord("a")],
    }
    tok_a = SimpleNamespace(
        vocab_size=7,
        eos_token_id=0,
        all_special_ids=[0, 1],
        convert_ids_to_tokens=lambda ids: [vocab_a[i] for i in ids],
        encode=lambda s, add_special_tokens=False: [2, 3, 6] if s == "€a" else [6],
        decode=lambda ids: "".join(vocab_a[i] for i in ids),
    )
    # Tokenizer B encodes '€' as a single atomic token 2 = '€' and 'a' as token 3
    vocab_b = {0: "<eos>", 1: "<pad>", 2: "€", 3: "a"}
    tok_b = SimpleNamespace(
        vocab_size=4,
        eos_token_id=0,
        all_special_ids=[0, 1],
        convert_ids_to_tokens=lambda ids: [vocab_b[i] for i in ids],
        encode=lambda s, add_special_tokens=False: [2, 3] if s == "€a" else [3],
        decode=lambda ids: "".join(vocab_b[i] for i in ids),
    )

    raw_a = sd.extract_token_raw_bytes_v80(tok_a, 7)
    assert raw_a[2] == b"\xe2"
    assert raw_a[3] == b"\x82\xac"
    assert raw_a[4] == b"\xe2"
    assert raw_a[5] is None  # U+FFFD rejected!
    assert raw_a[6] == b"a"

    bkt_a = sd.build_token_byte_bucket_map_v80(tok_a, 7)
    assert int(bkt_a[0].item()) == sd.BYTE_BUCKET_EOS_V80
    assert int(bkt_a[1].item()) == sd.BYTE_BUCKET_SPECIAL_V80
    assert int(bkt_a[2].item()) == 0xE2  # 226, NOT 239 (0xEF)!
    assert int(bkt_a[4].item()) == 0xE2
    assert int(bkt_a[5].item()) == sd.BYTE_BUCKET_UNMAPPABLE_V80  # 258, NOT 239!

    # Byte-boundary alignment on "€a": A prefixes are [b'\xe2', b'€', b'€a']; B prefixes are [b'€', b'€a']
    # Must align (1->0) at b'€' and (2->1) at b'€a', NEVER (0->0)!
    pairs = sd.align_byte_boundary_rows_v80(["€a"], tok_a, tok_b, raw_bytes_a=raw_a)
    assert pairs == [([1, 2], [0, 1])]

    # Unknown-byte token in middle aborts further alignment for that sequence
    tok_bad = SimpleNamespace(
        vocab_size=4, eos_token_id=0, all_special_ids=[0],
        convert_ids_to_tokens=lambda ids: ["\ufffd" if i == 2 else "a" for i in ids],
        encode=lambda s, add_special_tokens=False: [2, 3],
        decode=lambda ids: "".join("\ufffd" if i == 2 else "a" for i in ids),
    )
    assert sd.align_byte_boundary_rows_v80(["xa"], tok_bad, tok_b) == [([], [])]

    # gather_verified_byte_aligned_rows_v80 fails closed on empty or too few aligned pairs!
    h_s = torch.randn((1, 4, 3))
    h_r = torch.randn((1, 4, 2))
    with pytest.raises(RuntimeError, match="0 verified aligned"):
        sd.gather_verified_byte_aligned_rows_v80(h_s, h_r, [([], [])])
    with pytest.raises(RuntimeError, match="Insufficient byte-aligned"):
        sd.gather_verified_byte_aligned_rows_v80(h_s, h_r, [([0], [0])], min_aligned_rows=2)


def test_b04_b10_b22_specialization_censored_ranks_streamed_gram_and_dp() -> None:
    """B04, B10, B22: exact identities, censored ranks on I_8, streamed tall Gram, strict inventory & GPU DP."""
    torch.manual_seed(11)
    fb_hb = torch.randn((4, 6, 8), dtype=torch.float64)
    fc_hb = fb_hb + 0.3 * torch.randn((4, 6, 8), dtype=torch.float64)
    fc_hc = fc_hb + 0.2 * torch.randn((4, 6, 8), dtype=torch.float64)
    fb_hc = fb_hb + 0.1 * torch.randn((4, 6, 8), dtype=torch.float64)

    ld = sd.decompose_local_vs_drift_response_v80(fb_hb, fc_hb, fc_hc, f_base_on_hc=fb_hc)
    assert float(ld["identity_err"].item()) < 1e-13
    assert "ref_sensitivity_rel_sq" not in sd.decompose_local_vs_drift_response_v80(fb_hb, fc_hb, fc_hc)
    with pytest.raises(ValueError):
        sd.decompose_local_vs_drift_response_v80(fb_hb, fc_hb[:, :2, :], fc_hc)
    with pytest.raises(ValueError):
        sd.decompose_local_vs_drift_response_v80(fb_hb, fc_hb, fc_hc, f_base_on_hc=fb_hc[:, :2, :])

    # B10 counterexample: I_8 with max_gram_dim=2 MUST mark rank90/rank95 censored (-1) and honest eff_rank bounds!
    z8 = torch.zeros((8, 8), dtype=torch.float64)
    i8 = torch.eye(8, dtype=torch.float64)
    met_i8 = sd.compute_matrix_spectrum_metrics_v80(z8, i8, max_gram_dim=2)
    assert bool(met_i8["spectrum_truncated"].item()) is True
    assert bool(met_i8["rank90_censored"].item()) is True and int(met_i8["rank90"].item()) == -1
    assert bool(met_i8["rank95_censored"].item()) is True and int(met_i8["rank95"].item()) == -1
    assert float(met_i8["effective_rank_lb"].item()) < float(met_i8["effective_rank_ub"].item())
    assert abs(float(met_i8["effective_rank_ub"].item()) - 8.0) < 1e-10
    assert abs(float(met_i8["frob_norm"].item()) - math.sqrt(8.0)) < 1e-12

    # B15 streamed tall embedding Gram parity vs exact FP64 matmul
    w_tall_a = torch.randn((100, 6), dtype=torch.float32)
    w_tall_b = w_tall_a + 0.1 * torch.randn((100, 6), dtype=torch.float32)
    met_tall = sd.compute_matrix_spectrum_metrics_v80(w_tall_a, w_tall_b, max_gram_dim=16, tile_rows=17)
    met_wide = sd.compute_matrix_spectrum_metrics_v80(w_tall_a.T, w_tall_b.T, max_gram_dim=16, tile_rows=17)
    assert abs(float(met_tall["frob_norm"].item()) - float(met_wide["frob_norm"].item())) < 1e-6
    assert bool(met_tall["rank90_censored"].item()) is False and int(met_tall["rank90"].item()) >= 1
    with pytest.raises(ValueError):
        sd.compute_matrix_spectrum_metrics_v80(torch.randn(4), torch.randn(4))

    # B10 strict census: tied-vocab alias check + fail-closed on missing key or shape mismatch!
    emb = torch.randn((8, 6))
    base_st = {
        "embed_tokens.weight": emb,
        "lm_head.weight": emb,
        "layers.0.self_attn.o_proj.weight": torch.randn((6, 6)),
        "layers.0.mlp.down_proj.weight": torch.randn((6, 8)),
        "layers.0.input_layernorm.weight": torch.ones((6,)),
        "misc_scalar": torch.zeros((4,)),
    }
    emb_c = emb + 0.05
    coder_st = {
        "embed_tokens.weight": emb_c,
        "lm_head.weight": emb_c,
        "layers.0.self_attn.o_proj.weight": base_st["layers.0.self_attn.o_proj.weight"] + 0.1,
        "layers.0.mlp.down_proj.weight": base_st["layers.0.mlp.down_proj.weight"] + 0.1,
        "layers.0.input_layernorm.weight": torch.ones((6,)) * 1.1,
        "misc_scalar": torch.ones((4,)) * 0.2,
    }
    cen = sd.compute_module_displacement_census_v80(base_st, coder_st, tied_vocab=True, max_gram_dim=16)
    assert "lm_head.weight" not in cen["modules"] and cen["all_eig_ok"] is True
    assert set(cen["category_energy_frac"].keys()) == {"attn", "ffn", "embed", "norm", "other"}
    with pytest.raises(ValueError, match="mismatch"):
        sd.compute_module_displacement_census_v80({**base_st, "extra_k": torch.ones(2)}, coder_st)
    with pytest.raises(ValueError, match="shape mismatch"):
        sd.compute_module_displacement_census_v80(base_st, {**coder_st, "misc_scalar": torch.ones(5)})
    with pytest.raises(ValueError, match="alias mismatch"):
        sd.compute_module_displacement_census_v80(base_st, {**coder_st, "lm_head.weight": emb_c + 1.0}, tied_vocab=True)

    # Pathway interaction + monotone map + GPU DP (B22)
    assert abs(sd.compute_pathway_interaction_v80(10.0, 12.0, 13.0, 18.0)["pathway_interaction"] - 3.0) < 1e-12
    m_down = sd.compute_monotone_layer_map_v80(28, 24)
    assert len(m_down) == 24 and [x for g in m_down for x in g] == list(range(28))
    assert len(sd.compute_monotone_layer_map_v80(3, 6)) == 6
    with pytest.raises(ValueError):
        sd.compute_monotone_layer_map_v80(0, 4)

    sim = torch.eye(4, 6, dtype=torch.float64)
    path = sd.match_layers_monotone_dp_v80(sim, max_displacement=2)
    assert path == sorted(path) and len(path) == 4
    sim_nan = torch.full((3, 4), float("nan"), dtype=torch.float64)
    sim_nan[0, 0] = 1.0
    sim_nan[2, 3] = 1.0
    assert len(sd.match_layers_monotone_dp_v80(sim_nan, max_displacement=0)) == 3
    for bad_sim, md in ((torch.zeros((3,)), 1), (torch.zeros((0, 3)), 1), (torch.zeros((2, 2)), -1)):
        with pytest.raises(ValueError):
            sd.match_layers_monotone_dp_v80(bad_sim, max_displacement=md)

    # B04: Stage 0 distinguishes statistically_established vs exploratory_only vs unestablished
    s0_stat = sd.evaluate_source_eligibility_v80(
        base_outcomes=[False] * 6, coder_outcomes=[True] * 6,
        base_code_nll_per_byte=2.0, coder_code_nll_per_byte=1.7,
        base_prose_nll_per_byte=3.0, coder_prose_nll_per_byte=3.01,
    )
    assert s0_stat["source_specialization_established"] is True and s0_stat["status"] == "statistically_established"
    s0_exp = sd.evaluate_source_eligibility_v80(
        base_outcomes=[True, False, False, False], coder_outcomes=[True, True, True, True],
        base_code_nll_per_byte=2.0, coder_code_nll_per_byte=1.8,
        base_prose_nll_per_byte=3.0, coder_prose_nll_per_byte=3.01,
    )
    assert s0_exp["source_specialization_established"] is False and s0_exp["status"] == "exploratory_only"
    s0_none = sd.evaluate_source_eligibility_v80(
        base_outcomes=[True, False], coder_outcomes=[True, False],
        base_code_nll_per_byte=2.0, coder_code_nll_per_byte=2.1,
        base_prose_nll_per_byte=3.0, coder_prose_nll_per_byte=3.0,
    )
    assert s0_none["status"] == "source_specialization_unestablished"
    with pytest.raises(ValueError):
        sd.evaluate_source_eligibility_v80(
            base_outcomes=[], coder_outcomes=[], base_code_nll_per_byte=1.0,
            coder_code_nll_per_byte=1.0, base_prose_nll_per_byte=1.0, coder_prose_nll_per_byte=1.0,
        )
    shuf, rev = sd.make_causal_response_controls_v80(torch.randn((5, 4)), seed=3)
    assert shuf.shape == (5, 4) and rev.shape == (5, 4)
    with pytest.raises(ValueError):
        sd.make_causal_response_controls_v80(torch.randn((5,)), seed=3)


def test_b06_b07_b08_b09_b16_functional_transport_counterexamples() -> None:
    """B06-B09 & B16: reproduce EVERY Astra numerical counterexample and verify exact mathematical closure."""
    # B06 counterexample: rank-deficient cross-covariance -> exact orth_err < 1e-13 + separate q_orth & scale_ratio!
    v_b06 = torch.tensor([-0.3771425304115663, 0.439925738703459], dtype=torch.float64)
    hb_b06 = torch.stack([v_b06, 2.0 * v_b06, -0.5 * v_b06, 0.25 * v_b06], dim=0)
    hr_b06 = torch.stack([torch.tensor([1.0, 0.0, 0.0]), torch.tensor([2.0, 0.0, 0.0]),
                          torch.tensor([-0.5, 0.0, 0.0]), torch.tensor([0.25, 0.0, 0.0])], dim=0).to(torch.float64)
    al_b06 = sd.fit_uncontaminated_alignment_v80(hb_b06, hr_b06, method="procrustes", center=False)
    assert bool(al_b06["ok"].item()) is True
    assert float(al_b06["orth_err"].item()) < 1e-13
    assert "q_orth" in al_b06 and "scale_ratio" in al_b06
    q_o = al_b06["q_orth"]
    assert float((q_o @ q_o.T - torch.eye(2, dtype=torch.float64)).abs().max().item()) < 1e-13

    # Also test wide/tall Procrustes, Ridge, CCA-SVD & held-out eval
    torch.manual_seed(17)
    hb = torch.randn((24, 8), dtype=torch.float64)
    hr = torch.randn((24, 6), dtype=torch.float64)
    al_p = sd.fit_uncontaminated_alignment_v80(hb, hr, method="procrustes", center=True)
    al_p_wide = sd.fit_uncontaminated_alignment_v80(hr, hb, method="procrustes", center=False)
    al_r = sd.fit_uncontaminated_alignment_v80(hb, hr, method="ridge")
    al_c = sd.fit_uncontaminated_alignment_v80(hb, hr, method="cca_svd", cca_rank=4)
    assert float(al_p["orth_err"].item()) < 1e-12 and float(al_p_wide["orth_err"].item()) < 1e-12
    assert bool(al_r["ok"].item()) and bool(al_c["ok"].item())
    assert bool(sd.evaluate_alignment_heldout_v80(al_p, torch.randn((8, 8)), torch.randn((8, 6)))["ok"].item())
    with pytest.raises(ValueError):
        sd.fit_uncontaminated_alignment_v80(hb[:5], hr)
    with pytest.raises(ValueError):
        sd.fit_uncontaminated_alignment_v80(hb, hr, method="invalid")

    # B07 counterexample: exact G-metric rank-r optimizer hits 17.01 (beating naive 110.01)!
    x_b07 = torch.diag(torch.tensor([10.0, 1.0], dtype=torch.float64))
    y_b07 = torch.diag(torch.tensor([10.1, 4.0], dtype=torch.float64))
    xp_b07 = torch.zeros((2, 2), dtype=torch.float64)
    fit_b07 = sd.fit_rank_r_protected_projection_v80(
        x_b07, y_b07, xp_b07, rank=1, input_subspace_dim=2, lambda_prose=0.0, rho=1.0, obstruction_ranks=(1, 2)
    )
    assert bool(fit_b07["ok"].item()) is True
    assert float(fit_b07["weighted_objective"].item()) <= 17.01 + 1e-8

    # B08 counterexample: near-collinear X -> re-orthonormalized U_x keeps pythagorean_rel_err < 1e-10!
    x_b08 = torch.tensor([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0 + 1e-7]], dtype=torch.float64)
    y_b08 = torch.tensor([[1.0, 0.5], [2.0, -1.0], [3.0, 2.5]], dtype=torch.float64)
    obs_b08 = sd.decompose_fixed_feature_obstruction_v80(x_b08, y_b08, ranks=(1, 2))
    assert bool(obs_b08["ok"].item()) is True
    assert float(obs_b08["pythagorean_rel_err"].item()) < 1e-10

    # Full fixed-feature obstruction + excess fit error + history-twin lower bound
    x_feat = torch.randn((20, 6), dtype=torch.float64)
    w_true = torch.randn((6, 5), dtype=torch.float64)
    y_tgt = x_feat @ w_true + 0.5 * torch.randn((20, 5), dtype=torch.float64)
    rw = torch.linspace(0.5, 2.0, 20, dtype=torch.float64)
    obs = sd.decompose_fixed_feature_obstruction_v80(x_feat, y_tgt, ranks=(2, 4, 10), row_weights=rw, w_fitted=w_true)
    assert float(obs["pythagorean_rel_err"].item()) < 1e-12
    assert "e_fit_excess_by_rank" in obs and float(obs["e_fit"].item()) >= float(obs["e_access"].item()) - 1e-10
    for call_obs in (
        lambda: sd.decompose_fixed_feature_obstruction_v80(x_feat[:3], y_tgt),
        lambda: sd.decompose_fixed_feature_obstruction_v80(x_feat, y_tgt, row_weights=torch.ones((3,))),
        lambda: sd.decompose_fixed_feature_obstruction_v80(x_feat, y_tgt, w_fitted=torch.zeros((2, 2))),
    ):
        with pytest.raises(ValueError):
            call_obs()

    xa = torch.randn((10, 6), dtype=torch.float64)
    xb = xa + 0.05 * torch.randn((10, 6), dtype=torch.float64)
    ya = torch.randn((10, 5), dtype=torch.float64)
    yb = ya + 2.0 * torch.randn((10, 5), dtype=torch.float64)
    w_lin = torch.randn((6, 5), dtype=torch.float64) * 0.2
    _, s_w, _, _ = sd.functional_transport.jacobi_svd_f64(w_lin, rank=1)
    ht = sd.compute_history_twin_obstruction_v80(xa, xb, ya, yb, lip_bound_l=float(s_w[0].item()), w_fitted=w_lin)
    assert bool(ht["bound_certified_all"].item()) and float(ht["obstructed_pair_frac"].item()) > 0.0
    with pytest.raises(ValueError):
        sd.compute_history_twin_obstruction_v80(xa[:2], xb, ya, yb, lip_bound_l=1.0)
    with pytest.raises(ValueError):
        sd.compute_history_twin_obstruction_v80(xa, xb, ya, yb, lip_bound_l=-1.0)

    # B09 counterexample: isotropic Haar-uniform matched null at d_out=256, r=8 has tiny overlap + exact Gram & RMS!
    fa_big = torch.randn((16, 8), dtype=torch.float64) * 0.2
    fb_big = torch.randn((256, 8), dtype=torch.float64) * 0.2
    u_big = torch.eye(16, 16, dtype=torch.float64)
    x_big = torch.randn((32, 16), dtype=torch.float64)
    null_big = sd.build_matched_orthogonal_null_v80(fa_big, fb_big, u_sub=u_big, x_cal=x_big, seed=101)
    assert bool(null_big["ok"].item()) is True and bool(null_big["rms_matched"].item()) is True
    assert float(null_big["directional_overlap_cos"].item()) < 0.2
    assert float(null_big["gram_err"].item()) < 1e-10
    assert float(null_big["rel_rms_diff"].item()) < 1e-12
    assert float(null_big["bf16_rel_rms_diff"].item()) < 0.05

    # B16: donor-independent zero init
    fa0, fb0 = sd.build_donor_independent_zero_init_v80(8, 12, 4, seed=77, device=torch.device("cpu"))
    assert fa0.shape == (8, 4) and fb0.shape == (12, 4) and float(fb0.abs().max().item()) == 0.0
    assert float(fa0.norm().item()) > 0.0

    # Validation & Cross-LoRA baseline
    with pytest.raises(ValueError):
        sd.fit_rank_r_protected_projection_v80(torch.randn((4,)), y_tgt, torch.randn((4, 6)))
    with pytest.raises(ValueError):
        sd.fit_rank_r_protected_projection_v80(x_feat, y_tgt[:2], torch.randn((4, 6)))
    cl = sd.cross_lora_subspace_baseline_v80(torch.randn((6, 8)), torch.randn((6, 8)), torch.randn((5, 7)), rank=3)
    assert bool(cl["ok"].item()) and cl["delta_tgt"].shape == (5, 7)
    with pytest.raises(ValueError):
        sd.cross_lora_subspace_baseline_v80(torch.randn((6,)), torch.randn((6,)), torch.randn((5, 7)))
    with pytest.raises(ValueError):
        sd.cross_lora_subspace_baseline_v80(torch.randn((6, 8)), torch.randn((6, 7)), torch.randn((5, 7)))


def test_b17_b19_b20_n01_n03_triton_byte_gkd_chain_rule_and_margins(monkeypatch: pytest.MonkeyPatch) -> None:
    """B17, B19, B20, N01-N03: entropy=log2, NaN margin fail, extreme-logit chain rule & Triton loader."""
    tok = sd.SyntheticByteTokenizerV80(vocab_size=64, offset=0)
    bkt = sd.build_token_byte_bucket_map_v80(tok, 64)
    assert int(bkt[0].item()) == sd.BYTE_BUCKET_EOS_V80 and int(bkt[1].item()) == sd.BYTE_BUCKET_SPECIAL_V80
    with pytest.raises(ValueError):
        sd.build_token_byte_bucket_map_v80(tok, 0)

    # All 6 syntax classes
    assert sd.classify_syntax_token_class_v80("x", is_eos=True) == "eos"
    assert sd.classify_syntax_token_class_v80("\n") == "newline"
    assert sd.classify_syntax_token_class_v80("    ") == "indentation"
    assert sd.classify_syntax_token_class_v80(" return ") == "keyword_return"
    assert sd.classify_syntax_token_class_v80("):") == "delimiter"
    assert sd.classify_syntax_token_class_v80("alpha") == "identifier_other"

    # B19 counterexample 1: entropy of [0.5, 0.5] MUST equal log(2) = 0.693147..., NOT 1.0!
    p_half = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    d_half = sd.compute_byte_level_divergences_v80(p_half, p_half)
    assert abs(float(d_half["entropy_donor_mean"].item()) - math.log(2.0)) < 1e-12
    p_skew = torch.tensor([[0.9, 0.1]], dtype=torch.float64)
    d_zero = sd.compute_byte_level_divergences_v80(p_half, p_skew, row_mask=torch.zeros(1))
    assert float(d_zero["jsd_mean"].item()) == 0.0 and float(d_zero["fwd_kl_mean"].item()) == 0.0

    # B19 counterexample 2: NaN logit MUST set preserved_cert_ok=False!
    w_nan = torch.eye(3, dtype=torch.float64)
    h_ok = torch.tensor([[1.0, 2.0, 0.0]], dtype=torch.float64)
    h_nan = torch.tensor([[1.0, 2.0, float("nan")]], dtype=torch.float64)
    ms_nan = sd.compute_chunked_greedy_margin_stability_v80(
        h_ok, h_nan, w_nan, w_nan, vocab_chunk_size=2, use_triton=False
    )
    assert bool(ms_nan["preserved_cert_ok"].item()) is False and bool(ms_nan["all_finite"].item()) is False

    # B20 counterexample: extreme logits z_P=(0,-1000), z_Q=(-1000,0) -> full=1000, coarse=1000, within=0!
    z_p = torch.tensor([[0.0, -1000.0]], dtype=torch.float64)
    z_q = torch.tensor([[-1000.0, 0.0]], dtype=torch.float64)
    part_2 = {"two": (torch.tensor([0, 1], dtype=torch.int64), 2)}
    ch_ex = sd.compute_multi_partition_chain_rule_v80(z_p, z_q, part_2)
    assert abs(float(ch_ex["two"]["full_kl_mean"].item()) - 1000.0) < 1e-9
    assert abs(float(ch_ex["two"]["coarse_kl_mean"].item()) - 1000.0) < 1e-9
    assert abs(float(ch_ex["two"]["within_tail_kl_mean"].item())) < 1e-9
    assert float(ch_ex["two"]["chain_identity_err_max"].item()) < 1e-11
    # Streamed zero-[M, V] partition chain rule matches exact same extreme logits!
    w_id2 = torch.eye(2, dtype=torch.float64)
    ch_st = sd.compute_streamed_partition_chain_rule_v80(z_p, z_q, w_id2, part_2, vocab_chunk_size=1)
    assert abs(float(ch_st["two"]["full_kl_mean"].item()) - 1000.0) < 1e-9
    assert float(ch_st["two"]["chain_identity_err_max"].item()) < 1e-11

    # Standard parity + singleton V=1 + power-of-2 block_v guard + atomic Triton loader + mock Triton dispatch
    torch.manual_seed(31)
    h1 = torch.randn((6, 8), dtype=torch.float64)
    h2 = h1 + 0.05 * torch.randn((6, 8), dtype=torch.float64)
    w_lm = torch.randn((64, 8), dtype=torch.float64)
    b_lm = torch.randn((64,), dtype=torch.float64)
    probs, lse = sd.aggregate_chunked_byte_probs_v80(h1, w_lm, bkt, lm_bias=b_lm, vocab_chunk_size=16, use_triton=False)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(6, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(lse, torch.logsumexp(h1 @ w_lm.T + b_lm.unsqueeze(0), dim=-1), atol=1e-12)
    kl_w = sd.compute_tiled_hidden_kl_v80(
        h1, h2, w_lm, w_lm, lm_bias_before=b_lm, lm_bias_after=b_lm, vocab_chunk_size=16
    )
    assert bool(kl_w["all_finite"].item()) and bool(kl_w["ts_sandwich_ok"].item())

    # Singleton V=1 margin is +inf
    ms_v1 = sd.compute_chunked_greedy_margin_stability_v80(
        h1[:1], h2[:1], w_lm[:1], w_lm[:1], vocab_chunk_size=1, use_triton=False
    )
    assert bool(torch.isposinf(ms_v1["baseline_margin"]).all().item())

    # N03: atomic + SHA-256 verified loader
    tbg_src._COMPILED_TRITON_MOD = None
    tr_mod = tbg_src.get_triton_byte_gkd_mod_v80()
    assert hasattr(tr_mod, "_triton_byte_bucket_prob_tile_kernel")
    assert tbg_src.get_triton_byte_gkd_mod_v80() is tr_mod  # cached

    # Mock Triton dispatch path (positional runtime-scalar args!)
    class _FakeKernel:
        def __init__(self, fn: Any) -> None:
            self._fn = fn

        def __getitem__(self, grid: tuple[int, ...]) -> Any:
            return self._fn

    def _sim_byte(
        z_t: torch.Tensor, lse_t: torch.Tensor, b_t: torch.Tensor, out_p: torch.Tensor, *_a: Any, **_kw: Any
    ) -> None:
        out_p.scatter_add_(1, b_t.unsqueeze(0).expand(z_t.shape[0], -1), torch.exp(z_t - lse_t.unsqueeze(-1)))

    def _sim_margin(
        zb: torch.Tensor, ze: torch.Tensor, wid: torch.Tensor, wb: torch.Tensor, we: torch.Tensor,
        out_m: torch.Tensor, out_r: torch.Tensor, _n_r: int, _vt: int, col_offset: int, _str: int, **_kw: Any,
    ) -> None:
        cols = torch.arange(col_offset, col_offset + zb.shape[1], dtype=torch.int64, device=zb.device).unsqueeze(0)
        nw = cols != wid.unsqueeze(-1)
        out_m.copy_(torch.where(nw, wb.unsqueeze(-1) - zb, torch.full_like(zb, math.inf)).amin(dim=-1))
        out_r.copy_(torch.where(nw, we.unsqueeze(-1) - ze, torch.full_like(ze, math.inf)).amin(dim=-1))

    fake_mod = SimpleNamespace(
        _triton_byte_bucket_prob_tile_kernel=_FakeKernel(_sim_byte),
        _triton_syntax_margin_tile_kernel=_FakeKernel(_sim_margin),
    )
    monkeypatch.setattr(tbg, "can_use_cuda_triton", lambda _t: True)
    monkeypatch.setattr(tbg, "_get_triton_byte_gkd_mod", lambda: fake_mod)
    probs_tr, _ = sd.aggregate_chunked_byte_probs_v80(h1, w_lm, bkt, lm_bias=b_lm, vocab_chunk_size=16, use_triton=True)
    assert torch.allclose(probs_tr, probs, atol=1e-12)
    ms_tr = sd.compute_chunked_greedy_margin_stability_v80(
        h1, h2, w_lm, w_lm, lm_bias_before=b_lm, lm_bias_after=b_lm, vocab_chunk_size=16, use_triton=True
    )
    assert bool(ms_tr["preserved_cert_ok"].item())

    # Validation errors including non-power-of-2 block_v
    with pytest.raises(ValueError, match="power of two"):
        sd.aggregate_chunked_byte_probs_v80(h1, w_lm, bkt, block_v=300)
    with pytest.raises(ValueError, match="power of two"):
        sd.compute_chunked_greedy_margin_stability_v80(h1, h2, w_lm, w_lm, block_v=300)
    for call in (
        lambda: sd.aggregate_chunked_byte_probs_v80(h1, w_lm[:, :2], bkt),
        lambda: sd.aggregate_chunked_byte_probs_v80(h1, w_lm, bkt[:4]),
        lambda: sd.compute_byte_level_divergences_v80(probs[:2], probs),
        lambda: sd.compute_byte_level_divergences_v80(probs, probs, beta=2.0),
        lambda: sd.compute_tiled_hidden_kl_v80(h1[:2], h2, w_lm, w_lm),
        lambda: sd.compute_tiled_hidden_kl_v80(h1, h2, w_lm[:4], w_lm),
        lambda: sd.compute_multi_partition_chain_rule_v80(z_p, z_q[:, :1], part_2),
        lambda: sd.compute_streamed_partition_chain_rule_v80(h1[:2], h2, w_lm, part_2),
        lambda: sd.compute_chunked_greedy_margin_stability_v80(h1[:2], h2, w_lm, w_lm),
        lambda: sd.compute_chunked_greedy_margin_stability_v80(h1, h2, w_lm[:4], w_lm),
    ):
        with pytest.raises(ValueError):
            call()


def test_b13_b14_b15_b17_n05_recomputing_losses_and_static_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """B13-B15, B17, N05: recomputing autograd parity, zero-mask zero-grad, freeze & BF16 fd_eps."""
    torch.manual_seed(41)
    h_in = torch.randn((4, 6), dtype=torch.float64, requires_grad=True)
    w_lm = torch.randn((32, 6), dtype=torch.float64)
    b_lm = torch.randn((32,), dtype=torch.float64)
    tgts = torch.tensor([2, 5, 19, 31], dtype=torch.int64)
    msk = torch.tensor([1.0, 0.0, 1.0, 1.0], dtype=torch.float64)
    bkt = torch.arange(32, dtype=torch.int64) % 16

    # B15: exact gradient parity of _RecomputingChunkedCELossFn vs dense PyTorch autograd
    loss_rec = sd.chunked_completion_ce_loss_v80(h_in, tgts, msk, w_lm, lm_bias=b_lm, vocab_chunk_size=7)
    (g_rec,) = torch.autograd.grad(loss_rec, (h_in,))
    z_dense = h_in @ w_lm.T + b_lm.unsqueeze(0)
    tgt_z = z_dense.gather(1, tgts.unsqueeze(-1)).squeeze(-1)
    loss_ref = ((torch.logsumexp(z_dense, dim=-1) - tgt_z) * msk).sum() / msk.sum()
    (g_ref,) = torch.autograd.grad(loss_ref, (h_in,))
    assert torch.allclose(g_rec, g_ref, atol=1e-11)

    # B15: exact gradient parity of _RecomputingMaskedByteGKDLossFn across all 3 byte objectives
    p_don = torch.softmax(torch.randn((4, 259), dtype=torch.float64), dim=-1)
    for obj, key in (("byte_jsd", "jsd_mean"), ("byte_rev_kl", "rev_kl_mean"), ("byte_fwd_kl", "fwd_kl_mean")):
        l_gkd = sd.chunked_masked_byte_gkd_loss_v80(
            h_in, p_don, msk, w_lm, bkt, lm_bias=b_lm, beta=0.5, objective=obj, vocab_chunk_size=7
        )
        (g_gkd,) = torch.autograd.grad(l_gkd, (h_in,))
        p_diff = sd.chunked_byte_probs_differentiable_v80(h_in, w_lm, bkt, lm_bias=b_lm, vocab_chunk_size=7)
        l_ref_g = sd.compute_byte_level_divergences_v80(p_don, p_diff, beta=0.5, row_mask=msk)[key]
        (g_ref_g,) = torch.autograd.grad(l_ref_g, (h_in,))
        assert torch.allclose(g_gkd, g_ref_g, atol=1e-10)

    # B17: all-zero mask produces EXACT 0.0 gradient on BOTH CE and byte-GKD!
    z_msk = torch.zeros(4, dtype=torch.float64)
    l_ce_z = sd.chunked_completion_ce_loss_v80(h_in, tgts, z_msk, w_lm, vocab_chunk_size=7)
    (g_ce_z,) = torch.autograd.grad(l_ce_z, (h_in,))
    (g_gk_z,) = torch.autograd.grad(
        sd.chunked_masked_byte_gkd_loss_v80(h_in, p_don, z_msk, w_lm, bkt, vocab_chunk_size=7), (h_in,)
    )
    assert float(g_ce_z.abs().max().item()) == 0.0 and float(g_gk_z.abs().max().item()) == 0.0
    with pytest.raises(ValueError):
        sd.chunked_completion_ce_loss_v80(h_in.unsqueeze(0), tgts, msk, w_lm)

    # Adapter + validation + B14 backbone freeze & transactional buffer copy
    base_lin = nn.Linear(8, 6, bias=False)
    ad = sd.SkillPackSiteAdapterV80(base_lin, torch.eye(8, 5), torch.randn((5, 2)) * 0.1, torch.randn((6, 2)) * 0.1)
    x8 = torch.randn((3, 8))
    ad.alpha = 0.0
    assert torch.allclose(ad(x8), base_lin(x8))
    ad.alpha = 1.0
    assert float(ad.effective_rank_f64().item()) > 0.0
    for bad_args in (
        (base_lin, torch.randn((8,)), ad.factor_a, ad.factor_b),
        (base_lin, torch.randn((7, 5)), ad.factor_a, ad.factor_b),
        (base_lin, torch.eye(8, 5), torch.randn((4, 2)), ad.factor_b),
        (base_lin, torch.eye(8, 5), ad.factor_a, torch.randn((5, 2))),
        (base_lin, torch.eye(8, 5), ad.factor_a, torch.randn((6, 3))),
    ):
        with pytest.raises(ValueError):
            sd.SkillPackSiteAdapterV80(*bad_args)

    # B14: transactional _validate_and_copy_static_bufs_v80 leaves earlier buffer UNTOUCHED on failure!
    d1, d2 = torch.zeros(3), torch.zeros(4)
    sge._validate_and_copy_static_bufs_v80((d1, d2), (torch.ones(3), torch.ones(4)))
    assert float(d1.sum().item()) == 3.0
    with pytest.raises(ValueError, match="mismatch"):
        sge._validate_and_copy_static_bufs_v80((d1, d2), (torch.full((3,), 9.0), torch.ones(5)))
    assert float(d1.sum().item()) == 3.0  # NOT mutated to 27.0!
    with pytest.raises(ValueError, match="arity mismatch"):
        sge._validate_and_copy_static_bufs_v80((d1,), (torch.ones(3), torch.ones(3)))

    # B13: StaticCUDAGraphDecoderV80 captures EOS token itself & chunked argmax matches exact
    arg = sd.chunked_greedy_argmax_step_v80(h_in.detach(), w_lm, lm_bias=b_lm, vocab_chunk_size=8)
    assert torch.equal(arg, (h_in.detach() @ w_lm.T + b_lm).argmax(dim=-1))
    with pytest.raises(ValueError):
        sd.chunked_greedy_argmax_step_v80(h_in.detach(), w_lm[:, :2])

    w_eos = torch.zeros((16, 4))
    b_eos = torch.full((16,), -5.0)
    b_eos[0] = 5.0  # always predicts EOS=0
    dec_eos = sd.StaticCUDAGraphDecoderV80(
        lambda ids_in, _p: torch.zeros((ids_in.shape[0], 4)), w_eos, lm_bias=b_eos, vocab_chunk_size=4
    )
    gen_e = dec_eos.generate(torch.tensor([3]), torch.tensor([1]), max_new_tokens=4, eos_token_id=0)
    assert gen_e.shape == (1, 4) and (gen_e == 0).all()
    dec_eos.clear_cache()
    with pytest.raises(ValueError):
        dec_eos.generate(torch.tensor([1]), torch.tensor([1]), max_new_tokens=0)
    with pytest.raises(ValueError):
        dec_eos.decode_step(torch.tensor([1]), torch.tensor([1]), finished=torch.tensor([False]))
    with pytest.raises(ValueError):
        dec_eos.decode_step(torch.tensor([[1]]), torch.tensor([[1, 2]]), finished=torch.tensor([False]))

    # B14: backbone freeze + assert_only_adapters_trainable_v80 + mock CUDAGraph real replay
    mod = sd.SyntheticCausalModelV80(32, 6, 10, [True], seed=5)
    c_ids = torch.randint(2, 30, (2, 6))
    p_ids = torch.randint(2, 30, (2, 6))
    c_batches = [(c_ids[:, :-1], c_ids[:, 1:], torch.ones((2, 5)), torch.ones((2, 5), dtype=torch.int64))]
    p_batches = [(p_ids, mod.forward_hidden(p_ids).detach(), torch.ones((2, 6)))]
    don_probs = [torch.full((10, 259), 1.0 / 259.0, dtype=torch.float64)]

    adapters, rollback = sd.attach_site_adapters_v80(
        mod, {(0, "mixer"): (torch.eye(6, 4), torch.randn((4, 2)) * 0.05, torch.randn((6, 2)) * 0.05)}
    )
    try:
        # Unfreezing a backbone param triggers fail-closed RuntimeError!
        mod.embed_tokens.weight.requires_grad_(True)
        with pytest.raises(RuntimeError, match="Backbone gradient leakage"):
            sd.assert_only_adapters_trainable_v80(mod, adapters)
        mod.embed_tokens.weight.requires_grad_(False)
        sd.train_skillpack_static_steps_v80(
            mod.forward_hidden, adapters, mod.lm_head.weight,
            code_batches=c_batches, prose_batches=p_batches, n_steps=2, eval_checkpoints=(0, 2),
            objective="native_ce", vocab_chunk_size=8, owner_model=mod,
        )
        assert mod.embed_tokens.weight.grad is None
    finally:
        sd.detach_site_adapters_v80(rollback)
    # Rollback restored original requires_grad=True on backbone
    assert mod.embed_tokens.weight.requires_grad is True

    # Mock CUDAGraph that actually records & replays step!
    captured_fn: list[Any] = []

    class _ActiveMockCUDAGraph:
        def __init__(self) -> None:
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1
            for fn in captured_fn:
                fn()

    @contextlib.contextmanager
    def _mock_graph_ctx(_g: Any) -> Any:
        yield

    monkeypatch.setattr(sge, "_can_capture_train_graph_v80", lambda _w, _u: True)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _ActiveMockCUDAGraph)
    monkeypatch.setattr(torch.cuda, "graph", _mock_graph_ctx)
    adapters_g, rb_g = sd.attach_site_adapters_v80(
        mod, {(0, "ffn"): (torch.eye(10, 4), torch.randn((4, 2)) * 0.05, torch.randn((6, 2)) * 0.05)}
    )
    try:
        w_before = adapters_g[0].factor_b.detach().clone()
        tr_g = sd.train_skillpack_static_steps_v80(
            mod.forward_hidden, adapters_g, mod.lm_head.weight,
            code_batches=c_batches, prose_batches=p_batches, n_steps=3, eval_checkpoints=(0, 1, 3),
            objective="byte_jsd", bucket_map=bkt, donor_byte_probs_batches=don_probs,
            vocab_chunk_size=8, owner_model=mod,
        )
        assert tr_g["cuda_graph_captured"] is True and not torch.allclose(adapters_g[0].factor_b, w_before)
    finally:
        sd.detach_site_adapters_v80(rb_g)

    # N05: BF16-safe fd_eps >= 1e-2 in measure_tangent_linearity_and_barrier_v80
    ad_bf = sd.SkillPackSiteAdapterV80(
        nn.Linear(4, 4, bias=False).to(torch.bfloat16),
        torch.eye(4, 4, dtype=torch.bfloat16),
        torch.randn((4, 2), dtype=torch.bfloat16) * 0.1,
        torch.randn((4, 2), dtype=torch.bfloat16) * 0.1,
    )
    tan_bf = sd.measure_tangent_linearity_and_barrier_v80(
        lambda: (ad_bf(torch.ones((2, 4), dtype=torch.bfloat16)), torch.tensor(0.5)), [ad_bf], alphas=(0.0, 0.5, 1.0)
    )
    assert tan_bf["fd_eps_used"] >= 1e-2
    for kw_tr in (
        {"adapters": [], "code_batches": c_batches},
        {"adapters": [ad], "code_batches": []},
        {"adapters": [ad], "code_batches": c_batches, "objective": "bad"},
        {"adapters": [ad], "code_batches": c_batches, "objective": "byte_jsd"},
    ):
        with pytest.raises(ValueError):
            sd.train_skillpack_static_steps_v80(
                mod.forward_hidden, kw_tr["adapters"], mod.lm_head.weight,
                code_batches=kw_tr["code_batches"], prose_batches=p_batches,
                objective=kw_tr.get("objective", "native_ce"),
            )
    with pytest.raises(ValueError):
        sd.measure_tangent_linearity_and_barrier_v80(lambda: (x8, torch.tensor(0.0)), [])


def test_b03_b11_b12_b13_real_transformers_qwen2_and_qwen35() -> None:
    """B03, B11-B13: real Transformers 5.27.1 miniature Qwen2 + Qwen3.5 hybrid (cache=, counterfactual replay, swap)."""
    tf = pytest.importorskip("transformers")
    Qwen2Config = tf.Qwen2Config
    Qwen2ForCausalLM = tf.Qwen2ForCausalLM
    Qwen3_5ForCausalLM = tf.Qwen3_5ForCausalLM
    Qwen3_5TextConfig = tf.Qwen3_5TextConfig

    # Miniature real Qwen2ForCausalLM pair (Base + Coder)
    torch.manual_seed(1)
    cfg_q2 = Qwen2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
    )
    q2_base = Qwen2ForCausalLM(cfg_q2).eval()
    q2_coder = Qwen2ForCausalLM(cfg_q2).eval()
    q2_coder.load_state_dict(q2_base.state_dict())
    with torch.no_grad():
        for p in q2_coder.parameters():
            if p.ndim == 2:
                p.add_(0.05 * torch.randn_like(p))

    # B03: TRUE counterfactual branch replay produces NONZERO drift_norm_sq!
    ids_q = torch.tensor([[2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 0, 0]], dtype=torch.int64)
    attn_q = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]], dtype=torch.int64)
    cm_q = torch.tensor([[0.0, 0.0, 1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0, 0.0, 0.0]])
    cf = sd.capture_counterfactual_branch_replay_v80(q2_base, q2_coder, ids_q, [0, 1], attention_mask=attn_q)
    ld = sd.decompose_local_vs_drift_response_v80(
        cf["base_io"][(1, "ffn")]["y"], cf["coder_on_hb"][(1, "ffn")]["y"], cf["coder_on_hc"][(1, "ffn")]["y"]
    )
    assert float(ld["drift_norm_sq"].item()) > 1e-8 and float(ld["identity_err"].item()) < 1e-11
    # B03: REAL pathway swap produces 4 genuinely distinct measurements
    sw = sd.evaluate_pathway_swap_nll_v80(
        q2_base, q2_coder, ids_q, cm_q, attention_mask=attn_q, vocab_chunk_size=32, scored_bytes=10.0
    )
    assert abs(sw["base"] - sw["both"]) > 1e-6 and abs(sw["mixer"] - sw["ffn"]) > 1e-6

    # Miniature real Qwen3_5ForCausalLM (1 GDN + 1 Full-Attn) -> projection discovery + StaticCache decode!
    txt_cfg = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16,
        linear_conv_kernel_dim=2, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=2,
        layer_types=["linear_attention", "full_attention"],
    )
    q35 = Qwen3_5ForCausalLM(txt_cfg).eval()
    info_35 = sd.discover_decoder_projections_v80(q35)
    assert [s["mixer_kind"] for s in info_35["sites"]] == ["gdn", "full_attn"]
    tok_s = sd.SyntheticByteTokenizerV80(vocab_size=128, offset=0)
    cpu_d = torch.device("cpu")
    out_q2 = sd.greedy_decode_zero_mv_v80(
        q2_base, tok_s, "def f(x):\n", max_new_tokens=4, vocab_chunk_size=32, device=cpu_d
    )
    out_35 = sd.greedy_decode_zero_mv_v80(
        q35, tok_s, "def f(x):\n", max_new_tokens=4, vocab_chunk_size=32, device=cpu_d
    )
    assert isinstance(out_q2, str) and isinstance(out_35, str)


def test_b18_discovery_gates_contrasts_and_all_diagnosis_branches() -> None:
    """B18: NaN rejection in gates, pp units, statistical + non-synthetic Lean readiness gating."""
    cfg = sd.DiscoveryConfigV80()
    g_ok = sd.evaluate_preservation_gates_v80(
        before_passed=10, candidate_passed=13, newly_invalid_syntax=0,
        prose_kl=0.002, prose_ppl_ratio=1.005, code_ppl_ratio=1.001, kl_verified=True, cfg=cfg,
    )
    assert g_ok["accepted"] is True
    g_nan = sd.evaluate_preservation_gates_v80(
        before_passed=10, candidate_passed=13, newly_invalid_syntax=0,
        prose_kl=float("nan"), prose_ppl_ratio=float("nan"), code_ppl_ratio=float("inf"), kl_verified=True, cfg=cfg,
    )
    assert (not g_nan["accepted"]) and len(g_nan["rejection_reasons"]) == 3
    g_bad = sd.evaluate_preservation_gates_v80(
        before_passed=10, candidate_passed=10, newly_invalid_syntax=1,
        prose_kl=0.05, prose_ppl_ratio=1.1, code_ppl_ratio=1.1, kl_verified=False, cfg=cfg,
    )
    assert (not g_bad["accepted"]) and len(g_bad["rejection_reasons"]) == 6

    base_out = {a: [True, False, False, False] for a in sd.PRIMARY_DISCOVERY_ARMS_V80}
    c_no_wall = sd.compute_seven_arm_contrasts_v80(base_out, n_bootstrap=200)
    assert "equal_compute_accounting" not in c_no_wall
    with pytest.raises(ValueError):
        sd.compute_seven_arm_contrasts_v80({"R": [True]})
    with pytest.raises(ValueError):
        sd.compute_seven_arm_contrasts_v80({**base_out, "W": [True]})

    def _gates(t: bool = False, w: bool = False, c: bool = False) -> dict[str, dict[str, bool]]:
        return {"T": {"accepted": t}, "W": {"accepted": w}, "C": {"accepted": c}}

    def _cts(p_val: float = 0.01, **kw: int) -> dict[str, Any]:
        p = {a: 1 for a in sd.PRIMARY_DISCOVERY_ARMS_V80}
        p.update(kw)
        cm = {k: {"mcnemar": {"exact_p_greater": p_val}} for k in (
            "T_minus_R_zero_grad_utility", "T_minus_N_zero_grad_direction",
            "W_minus_J_transported_direction_headline", "C_minus_G_donor_behavioral_info",
        )}
        return {"pass_counts": p, "contrasts": cm}

    # Statistically significant vs underpowered (p=0.25 -> ready_for_lean=False!) vs synthetic=True (ready=False!)
    d_t_ok = sd.classify_discovery_outcome_v80(
        source_established=True, injection_helped=True, mean_e_access=0.1, mean_e_rank=0.1,
        arm_gates=_gates(t=True), contrasts=_cts(0.01, T=8, R=1, N=1),
    )
    assert d_t_ok["outcome_label"] == "direct_functional_transport_viable"
    assert d_t_ok["ready_for_lean_formalization"] is True
    d_t_syn = sd.classify_discovery_outcome_v80(
        source_established=True, injection_helped=True, mean_e_access=0.1, mean_e_rank=0.1,
        arm_gates=_gates(t=True), contrasts=_cts(0.01, T=8, R=1, N=1), synthetic_verification_only=True,
    )
    assert d_t_syn["ready_for_lean_formalization"] is False
    d_w_under = sd.classify_discovery_outcome_v80(
        source_established=True, injection_helped=True, mean_e_access=0.1, mean_e_rank=0.1,
        arm_gates=_gates(w=True), contrasts=_cts(0.25, W=5, C=2, J=2, G=2),
    )
    assert d_w_under["outcome_label"] == "exploratory_warm_prior_underpowered"
    assert d_w_under["ready_for_lean_formalization"] is False

    base_diag: dict[str, Any] = {
        "source_established": True, "injection_helped": True,
        "mean_e_access": 0.1, "mean_e_rank": 0.1, "arm_gates": _gates(), "contrasts": _cts(),
    }
    for patch, expected in (
        ({"source_established": False}, "source_specialization_unestablished"),
        (
            {"arm_gates": _gates(w=True), "contrasts": _cts(0.01, W=8, C=2, J=2, G=2)},
            "warm_transport_directional_learning_prior",
        ),
        (
            {"arm_gates": _gates(c=True), "contrasts": _cts(0.01, C=8, W=8, J=8, G=1, R=1)},
            "behavioral_distillation_only",
        ),
        ({"injection_helped": False}, "direct_residual_injection_failed"),
        ({"mean_e_access": 0.8}, "high_readout_obstruction_inaccessible_features"),
        ({"mean_e_access": 0.2, "mean_e_rank": 0.6}, "insufficient_low_rank_capacity"),
        ({"mean_e_access": 0.2, "mean_e_rank": 0.2}, "trajectory_or_overfitting_instability"),
    ):
        assert sd.classify_discovery_outcome_v80(**{**base_diag, **patch})["outcome_label"] == expected


def test_b03_b04_b08_b15_b16_b23_b25_b26_live_runner_staged_and_gkd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full live runner & helpers: staged GC unload, counterfactual drift, GKD ext, fail-closed guards & provenance."""
    tok_src = sd.SyntheticByteTokenizerV80(vocab_size=64, offset=0)
    tok_rec = sd.SyntheticByteTokenizerV80(vocab_size=72, offset=2)
    assert tok_src.encode("hi", add_special_tokens=True)[-1] == 0

    # B25: resolve_immutable_hf_revision_v80 rejects mutable 'main', accepts 40-hex
    sha40 = "a" * 40
    assert sd.resolve_immutable_hf_revision_v80("org/m", explicit_revision=sha40) == sha40
    with pytest.raises(ValueError, match="40-hex"):
        sd.resolve_immutable_hf_revision_v80("org/m", explicit_revision="main")
    # verify_source_tokenizers_equivalent_v80 error paths
    sd.verify_source_tokenizers_equivalent_v80(tok_src, tok_src)
    with pytest.raises(ValueError, match="vocab_size"):
        sd.verify_source_tokenizers_equivalent_v80(tok_src, tok_rec)
    with pytest.raises(ValueError, match="eos_token_id"):
        tok_e = SimpleNamespace(vocab_size=64, eos_token_id=9, encode=tok_src.encode)
        sd.verify_source_tokenizers_equivalent_v80(tok_src, tok_e)
    with pytest.raises(ValueError, match="pad_token_id"):
        tok_p = SimpleNamespace(vocab_size=64, eos_token_id=0, pad_token_id=9, encode=tok_src.encode)
        sd.verify_source_tokenizers_equivalent_v80(tok_src, tok_p)
    with pytest.raises(ValueError, match="differing encodings"):
        tok_d = SimpleNamespace(
            vocab_size=64,
            eos_token_id=tok_src.eos_token_id,
            pad_token_id=tok_src.pad_token_id,
            bos_token_id=getattr(tok_src, "bos_token_id", None),
            all_special_ids=list(tok_src.all_special_ids),
            encode=lambda s, **kw: [1],
        )
        sd.verify_source_tokenizers_equivalent_v80(tok_src, tok_d)

    # B04: completion-only packing & UTF-8 byte accounting
    cpu_d = torch.device("cpu")
    pk = sd.pack_completion_masked_ids_v80([("def f(x):\n", "    return x + 1\n")], tok_src, max_len=24, device=cpu_d)
    assert pk["scored_tokens"] > 0 and pk["scored_bytes"] >= len(b"    return x + 1\n")
    assert float(pk["completion_mask"][0, 0].item()) == 0.0  # prompt masked out!
    with pytest.raises(ValueError):
        sd.pack_completion_masked_ids_v80([], tok_src, max_len=8, device=cpu_d)
    # B05/B22: build_flat_alignment_indices_v80 fail-closed on empty alignment
    with pytest.raises(RuntimeError, match="verified aligned positions"):
        sd.build_flat_alignment_indices_v80([([], [])], b_src=1, t_src=4, b_rec=1, t_rec=4, device=cpu_d)

    # Projection discovery error paths + legacy past_key_values + tuple-output projection
    m_hyb = _MockHFCausalLM(
        72, 6, 10, [True, False], nested_language_model=True, return_tuple=True, lm_bias=True, seed=3
    )
    assert [s["mixer_kind"] for s in sd.discover_decoder_projections_v80(m_hyb)["sites"]] == ["gdn", "full_attn"]
    with pytest.raises(ValueError):
        sd.discover_decoder_projections_v80(nn.Linear(4, 4))
    bad_l = nn.Module()
    bad_l.layers = nn.ModuleList([nn.Linear(4, 4)])
    with pytest.raises(ValueError):
        sd.discover_decoder_projections_v80(bad_l)
    bad_ffn = nn.Module()
    lay_nf = nn.Module()
    lay_nf.o_proj = nn.Linear(4, 4)
    bad_ffn.layers = nn.ModuleList([lay_nf])
    with pytest.raises(ValueError):
        sd.discover_decoder_projections_v80(bad_ffn)
    bad_lm = nn.Module()
    lay_ok = nn.Module()
    lay_ok.o_proj = nn.Linear(4, 4)
    lay_ok.down_proj = nn.Linear(4, 4)
    bad_lm.layers = nn.ModuleList([lay_ok])
    with pytest.raises(ValueError):
        sd.discover_decoder_projections_v80(bad_lm)

    # Legacy past_key_values fallback + tuple-output residual injection + capture toggles
    m_leg = _MockHFCausalLM(64, 8, 12, [False], legacy_past=True, seed=9)
    ids_t = torch.randint(2, 60, (2, 6))
    h_o, cap_i = sd.capture_layer_site_io_v80(m_leg, ids_t, [0], capture_inputs=True, capture_outputs=False)
    assert h_o.shape == (2, 6, 8) and "x" in cap_i[(0, "mixer")] and "y" not in cap_i[(0, "mixer")]
    _, cap_o = sd.capture_layer_site_io_v80(m_leg, ids_t, [0], capture_inputs=False, capture_outputs=True)
    assert "y" in cap_o[(0, "ffn")] and "x" not in cap_o[(0, "ffn")]
    dec_leg = sd.greedy_decode_zero_mv_v80(m_leg, tok_src, "", max_new_tokens=3, vocab_chunk_size=16, device=cpu_d)
    assert isinstance(dec_leg, str)

    class _TupleLin(nn.Module):
        def __init__(self, inner: nn.Linear) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
            return (self.inner(x), 1)

    m_tup = _MockHFCausalLM(64, 8, 12, [False], seed=10)
    m_tup.model.layers[0].self_attn.o_proj = _TupleLin(m_tup.model.layers[0].self_attn.o_proj)
    m_tup.model.layers[0].forward = lambda h, **kw: h + m_tup.model.layers[0].self_attn.o_proj(h)[0]
    delta_nonconst = torch.linspace(-0.5, 0.5, 8).view(1, 1, 8).expand(2, 6, 8).contiguous()
    assert not torch.allclose(
        sd.extract_hf_backbone_hidden_v80(m_tup, ids_t),
        sd.forward_with_residual_injections_v80(m_tup, ids_t, {(0, "mixer"): delta_nonconst}),
    )

    # Monitor summary & check_monitor_and_vram_budget_v80 fail-closed
    telem_ok = sd.summarize_gpu_monitor_samples_v80([
        {"available": True, "stage": "monitor_start", "gpu_util_pct": 0.0, "vram_used_mib": 100.0},
        {"available": True, "stage": "s1", "gpu_util_pct": 5.0, "vram_used_mib": 200.0},
        {"available": True, "stage": "train", "gpu_util_pct": 85.0, "vram_used_mib": 4000.0},
        {"available": False},
    ])
    assert (not telem_ok["stop_and_fix_triggered"]) and telem_ok["peak_vram_mib"] == 4000.0
    assert sd.summarize_gpu_monitor_samples_v80(
        [{"available": True, "stage": "s", "gpu_util_pct": 5.0, "vram_used_mib": 500.0}] * 3
    )["stop_and_fix_triggered"] is True
    sample_alert = {
        "available": True, "stage": "s", "gpu_util_pct": 95.0, "vram_used_mib": 500.0, "stop_and_fix_triggered": True
    }
    assert sd.summarize_gpu_monitor_samples_v80([sample_alert])["stop_and_fix_triggered"] is True
    with pytest.raises(RuntimeError, match="Peak VRAM"):
        mon_v = SimpleNamespace(
            samples=[{"available": True, "stage": "s", "gpu_util_pct": 90.0, "vram_used_mib": 30000.0}],
            stop_and_fix_triggered=False,
        )
        sd.check_monitor_and_vram_budget_v80(
            mon_v, stage_name="s", max_vram_gib=20.0, low_gpu_util_threshold_pct=20.0, device=cpu_d,
        )

    # Export dev manifest for live runner tests
    man = sd.build_synthetic_dev_manifest_v80(n_cal=4, n_int=4, n_donor=3, n_val=3)
    mpath = tmp_path / "live_dev.json"
    out_json = tmp_path / "live_out.json"
    sd.export_dev_only_manifest_v80(
        cal_train=man["splits"]["cal_train"],
        internal_val=man["splits"]["internal_val_sel"] + man["splits"]["internal_val_diag"],
        donor_screen_val=man["splits"]["donor_screen_val"],
        functional_val=man["splits"]["functional_val"],
        wt2_train=man["splits"]["wt2_train"],
        wt2_val=man["splits"]["wt2_val"],
        output_path=mpath,
    )
    live_cfg = sd.DiscoveryConfigV80(
        rank=2, input_subspace_dim=4, obstruction_ranks=(2, 4), n_train_steps=2,
        train_batch_size=2, eval_checkpoints=(0, 2), n_donor_traj_tasks=2, max_new_tokens=4,
        vocab_chunk_size=16, gkd_steps=1, enable_gkd_extension=True, strict_dev_hash_check=False,
    )

    # B26: allow_cpu_for_unit_test=True with model_loader=None rejected; CPU without flag rejected
    with pytest.raises(RuntimeError, match="explicit synthetic model_loader"):
        sd.run_live_hf_discovery_v80(
            dev_manifest_path=mpath, base_hf="b", coder_hf="c", recipient_hf="r", cfg=live_cfg,
            allow_cpu_for_unit_test=True, model_loader=None,
        )
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA GPU"):
            sd.run_live_hf_discovery_v80(
                dev_manifest_path=mpath, base_hf="b", coder_hf="c", recipient_hf="r", cfg=live_cfg
            )

    # B15: verify weakref GC releases mod_base & mod_coder BEFORE mod_recip is loaded!
    src_refs: list[weakref.ReferenceType[Any]] = []
    source_unloaded_before_recip: list[bool] = []

    def _loader(mid: str, *, device: torch.device, dtype: torch.dtype, revision: str) -> tuple[nn.Module, Any]:
        assert len(revision) == 40
        if mid == "base":
            m = _MockHFCausalLM(64, 8, 12, [False, False, False], seed=1).to(device)
            src_refs.append(weakref.ref(m))
            return m, tok_src
        if mid == "coder":
            m = _MockHFCausalLM(64, 8, 12, [False, False, False], seed=2).to(device)
            src_refs.append(weakref.ref(m))
            return m, tok_src
        if mid == "mismatch":
            return _MockHFCausalLM(64, 8, 12, [False], seed=2).to(device), tok_src
        gc.collect()
        source_unloaded_before_recip.append(all(r() is None for r in src_refs))
        return (
            _MockHFCausalLM(72, 6, 10, [True, False], nested_language_model=True, lm_bias=True, seed=3).to(device),
            tok_rec,
        )

    with pytest.raises(ValueError, match="layer mismatch"):
        sd.run_live_hf_discovery_v80(
            dev_manifest_path=mpath, base_hf="base", coder_hf="mismatch", recipient_hf="rec",
            cfg=live_cfg, model_loader=_loader, allow_cpu_for_unit_test=True, max_seq_len=16,
        )
    src_refs.clear()
    source_unloaded_before_recip.clear()

    # B16: zero passing verified donor trajectories MUST fail closed (NO silent reference substitution!)
    with pytest.raises(RuntimeError, match="Zero verified Coder donor trajectories"):
        sd.run_live_hf_discovery_v80(
            dev_manifest_path=mpath, base_hf="base", coder_hf="coder", recipient_hf="rec",
            cfg=live_cfg, model_loader=_loader,
            sandbox_eval_fn=lambda _h, _g, _t: (False, True, "def f(x):\n    return x\n"),
            allow_cpu_for_unit_test=True, max_seq_len=16, max_census_gram_dim=16, n_selected_sites=2,
        )
    src_refs.clear()
    source_unloaded_before_recip.clear()

    # Full successful run with verified donor trajectories + GKD extension + weakref staged GC check!
    rep = sd.run_live_hf_discovery_v80(
        dev_manifest_path=mpath, base_hf="base", coder_hf="coder", recipient_hf="rec",
        cfg=live_cfg, output_json=out_json, model_loader=_loader,
        sandbox_eval_fn=lambda _h, _g, _t: (True, True, "def f(x):\n    return x\n"),
        allow_cpu_for_unit_test=True, max_seq_len=16, max_census_gram_dim=16, n_selected_sites=2,
    )
    assert source_unloaded_before_recip == [True]  # B15 staged residency proven!
    assert rep["functional_test_locked"] is True and rep["functional_test_touched"] is False
    assert rep["synthetic_verification_only"] is True
    assert rep["diagnosis"]["ready_for_lean_formalization"] is False
    assert rep["stage_a_specialization"]["local_vs_drift"]["drift_norm_sq"] > 0.0  # B03 true counterfactual!
    assert rep["stage_c_seven_arm_matrix"]["gkd_extension"]["objective"] == "byte_jsd"  # B16 live GKD ext!
    assert len(rep["provenance"]["model_revisions"]) == 3 and "main" in rep["provenance"]["seeds"]
    assert out_json.is_file()

    # B23: wall-clock inner-loop abort when max_wall_sec is exceeded!
    with pytest.raises(RuntimeError, match="Wall-clock budget|Pre-Stage-C admission rejected"):
        sd.run_live_hf_discovery_v80(
            dev_manifest_path=mpath, base_hf="base", coder_hf="coder", recipient_hf="rec",
            cfg=sd.DiscoveryConfigV80(
                rank=2, input_subspace_dim=4, obstruction_ranks=(2, 4), n_train_steps=1,
                train_batch_size=2, eval_checkpoints=(0, 1), n_donor_traj_tasks=1, max_new_tokens=2,
                vocab_chunk_size=16, strict_dev_hash_check=False, max_wall_sec=0.0001,
            ),
            model_loader=_loader, sandbox_eval_fn=lambda _h, _g, _t: (True, True, "def f(x):\n    return x\n"),
            allow_cpu_for_unit_test=True, max_seq_len=12, max_census_gram_dim=16, n_selected_sites=1,
        )

    # B08: failed alignment solver certificate fails closed!
    orig_fit = lr_mod.fit_uncontaminated_alignment_v80
    monkeypatch.setattr(
        lr_mod, "fit_uncontaminated_alignment_v80", lambda *a, **kw: {**orig_fit(*a, **kw), "ok": torch.tensor(False)}
    )
    with pytest.raises(RuntimeError, match="alignment solver failed"):
        sd.run_live_hf_discovery_v80(
            dev_manifest_path=mpath, base_hf="base", coder_hf="coder", recipient_hf="rec",
            cfg=live_cfg, model_loader=_loader,
            sandbox_eval_fn=lambda _h, _g, _t: (True, True, "def f(x):\n    return x\n"),
            allow_cpu_for_unit_test=True, max_seq_len=12, max_census_gram_dim=16, n_selected_sites=1,
        )
    monkeypatch.setattr(lr_mod, "fit_uncontaminated_alignment_v80", orig_fit)

    # Rule 3 stop-and-fix fail-closed RuntimeError
    monkeypatch.setattr(
        lh_mod, "summarize_gpu_monitor_samples_v80",
        lambda *_a, **_kw: {"stop_and_fix_triggered": True, "peak_vram_mib": 0.0},
    )
    with pytest.raises(RuntimeError, match="stop-and-fix"):
        sd.run_live_hf_discovery_v80(
            dev_manifest_path=mpath, base_hf="base", coder_hf="coder", recipient_hf="rec",
            cfg=live_cfg, model_loader=_loader,
            sandbox_eval_fn=lambda _h, _g, _t: (True, True, "def f(x):\n    return x\n"),
            allow_cpu_for_unit_test=True, max_seq_len=12, max_census_gram_dim=16, n_selected_sites=1,
        )


def test_n06_n07_cli_self_test_smoke_and_facade_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """N06, N07, B22, B26: mutually exclusive CLI modes, --n-train-steps 12, self-test, smoke & CPU RC=1."""
    # N07: mutually exclusive modes rejected by argparse!
    with pytest.raises(SystemExit) as exc_info:
        sd.main_v80(["--smoke", "--live-hf"])
    assert exc_info.value.code == 2

    # N06: --n-train-steps 12 derives valid checkpoints without ValueError!
    st_json = tmp_path / "self_test.json"
    sm_json = tmp_path / "smoke.json"
    assert sd.main_v80(["--self-test", "--n-train-steps", "12", "--output-json", str(st_json)]) == 0
    st_data = json.loads(st_json.read_text(encoding="utf-8"))
    assert st_data["passed"] is True and st_data["synthetic_verification_only"] is True
    assert st_data["fakecuda_4dtype_audit"]["passed"] is True
    assert st_data["discovery_summary"]["diagnosis"]["ready_for_lean_formalization"] is False

    assert sd.main_v80(["--smoke", "--output-json", str(sm_json)]) == 0
    sm_data = json.loads(sm_json.read_text(encoding="utf-8"))
    assert sm_data["smoke_passed"] is True and sm_data["diagnosis"]["ready_for_lean_formalization"] is False
    assert sd.run_smoke_v80(output_json=None)["smoke_passed"] is True

    assert sd.main_v80([]) == 2
    with pytest.raises(ValueError, match="--dev-manifest"):
        sd.main_v80(["--live-hf"])
    monkeypatch.setattr(
        cli_mod, "run_live_hf_discovery_v80",
        lambda **_kw: {"diagnosis": {"outcome_label": "ok"}, "total_wall_sec": 0.1},
    )
    assert sd.main_v80(["--live-hf", "--dev-manifest", str(st_json)]) == 0

    # Facade subprocess verifies pre-import Ozaki + CPU fail-closed RC=1 on --live-hf under -B -O -Werror
    man = sd.build_synthetic_dev_manifest_v80(n_cal=4, n_int=4, n_donor=2, n_val=2)
    mpath = tmp_path / "cli_dev.json"
    sd.export_dev_only_manifest_v80(
        cal_train=man["splits"]["cal_train"],
        internal_val=man["splits"]["internal_val_sel"] + man["splits"]["internal_val_diag"],
        donor_screen_val=man["splits"]["donor_screen_val"],
        functional_val=man["splits"]["functional_val"],
        wt2_train=man["splits"]["wt2_train"],
        wt2_val=man["splits"]["wt2_val"],
        output_path=mpath,
    )
    if not torch.cuda.is_available():
        proc = subprocess.run(
            [sys.executable, "-B", "-O", "-Werror", str(FACADE_PATH), "--live-hf", "--dev-manifest", str(mpath)],
            cwd=str(REPO_ROOT), capture_output=True, text=True, check=False,
        )
        assert proc.returncode != 0 and "CUDA GPU" in (proc.stderr + proc.stdout)


def test_round2_edge_branches_full_coverage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover every defensive fallback, error guard & mocked CUDA-graph branch across all 19 modules."""
    from chord_v80.skill_discovery import hf_hooks as hfh
    from chord_v80.skill_discovery import live_source_stage as lss
    from chord_v80.skill_discovery import stats_pure as sp_mod

    cpu_d = torch.device("cpu")

    # 1. stats_pure edge branches (large-m log-space binomial tail, k<0, k>=m, n01 count)
    assert sp_mod._exact_binomial_tail_half_v80(-1, 5) == 0.0
    assert sp_mod._exact_binomial_tail_half_v80(5, 5) == 1.0
    assert 0.0 <= sp_mod._exact_binomial_tail_half_v80(500, 1100) <= 1.0
    with pytest.raises(ValueError):
        sp_mod._exact_binomial_tail_half_v80(0, -1)
    m_rev = sd.exact_mcnemar_test_pure_v80([False, False, True], [True, True, False])
    assert m_rev["n01"] == 2 and m_rev["n10"] == 1

    # 2. byte_align edge branches (vocab_size=0, no convert_ids_to_tokens, raising convert, bad len, empty piece)
    with pytest.raises(ValueError):
        sd.extract_token_raw_bytes_v80(SimpleNamespace(), 0)
    tok_dec_only = SimpleNamespace(eos_token_id=0, all_special_ids=[0], decode=lambda ids: "a" if ids == [1] else "")
    assert sd.extract_token_raw_bytes_v80(tok_dec_only, 3) == [None, b"a", None]
    tok_raise = SimpleNamespace(
        eos_token_id=0, all_special_ids=[0],
        convert_ids_to_tokens=lambda _ids: (_ for _ in ()).throw(RuntimeError("bad")),
        decode=lambda ids: "z",
    )
    assert sd.extract_token_raw_bytes_v80(tok_raise, 2) == [None, b"z"]
    tok_short = SimpleNamespace(
        eos_token_id=None, all_special_ids=[], convert_ids_to_tokens=lambda _ids: ["x"], decode=lambda ids: "y"
    )
    assert sd.extract_token_raw_bytes_v80(tok_short, 2) == [b"y", b"y"]
    tok_nod = SimpleNamespace(eos_token_id=None, all_special_ids=[], convert_ids_to_tokens=lambda _ids: ["", "\ufffd"])
    assert sd.extract_token_raw_bytes_v80(tok_nod, 2) == [None, None]
    tok_unk = SimpleNamespace(
        vocab_size=2, eos_token_id=None, all_special_ids=[],
        encode=lambda s, add_special_tokens=False: [1], decode=lambda ids: "",
    )
    pairs_u = sd.align_byte_boundary_rows_v80(
        ["a"], tok_unk, tok_unk, raw_bytes_a=[None, None], raw_bytes_b=[None, None]
    )
    assert pairs_u == [([], [])]

    # 3. sandbox_eval edge branches (special ID skip, fence after text, prompt without def, second top-level def)
    tok_s = sd.SyntheticByteTokenizerV80(vocab_size=128, offset=0)
    ids_sp = [tok_s.pad_token_id] + tok_s.encode("x", add_special_tokens=False)
    assert sd.strip_eos_and_decode_v80(tok_s, ids_sp) == "x"
    assert "return 1" in sd.extract_python_completion_v80("no def here\n", "return 1\n```extra")
    c_two = sd.extract_python_completion_v80("def f():\n", "    return 1\ndef g():\n    return 2\n")
    assert "def g()" not in c_two

    # 4. synthetic_models edge branches (raw_bytes OOB, decode skip_special, non-GDN block, mixer injection, stratified)
    assert tok_s.raw_bytes_for_id(0) is None and tok_s.raw_bytes_for_id(999) is None
    assert tok_s.decode([0, 1, 65], skip_special_tokens=True) == tok_s.decode([65], skip_special_tokens=False)
    blk_attn = sd.SyntheticHybridBlockV80(6, 10, is_gdn=False)
    assert blk_attn(torch.randn((2, 4, 6))).shape == (2, 4, 6)
    mod_syn = sd.SyntheticCausalModelV80(64, 6, 10, [True, False], seed=7)
    ids_s = torch.randint(2, 60, (2, 5))
    h_base = mod_syn.forward_hidden(ids_s)
    h_mi = mod_syn.forward_hidden(ids_s, injections={(0, "mixer"): torch.randn((2, 5, 6)) * 0.5})
    assert not torch.allclose(h_base, h_mi)
    with pytest.raises(ValueError):
        sd.select_stratified_recipient_layers_v80([], 1)
    sites_3 = [
        {"layer_idx": 0, "mixer_kind": "gdn"},
        {"layer_idx": 1, "mixer_kind": "full_attn"},
        {"layer_idx": 2, "mixer_kind": "gdn"},
    ]
    assert sd.select_stratified_recipient_layers_v80(sites_3, 3) == [0, 1, 2]

    # 5. hf_hooks edge branches (synthetic greedy decode, sandbox eval, StaticCache fallback, empty cache, legacy past)
    tok_64 = sd.SyntheticByteTokenizerV80(vocab_size=64, offset=0)
    tok_32 = sd.SyntheticByteTokenizerV80(vocab_size=32, offset=0)
    g_syn = sd.greedy_decode_zero_mv_v80(
        mod_syn, tok_64, "def f():\n", max_new_tokens=3, vocab_chunk_size=16, device=cpu_d
    )
    assert isinstance(g_syn, str)
    t_sb = {"test_list": ["assert add1(1)==2"], "test_setup_code": "", "test_imports": []}
    ok_sb, syn_sb, _ = hfh._default_sandbox_eval_v80("def add1(x):\n", "    return x + 1\n", t_sb)
    assert ok_sb and syn_sb
    # Legacy backbone accepting past_key_values & returning empty cache=None -> raises RuntimeError!
    class _LegacyPastBB(nn.Module):
        def __init__(self, ret_none: bool = False) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 6)
            self.layers = nn.ModuleList([_MockHFLayer(6, 8, is_gdn=False)])
            self.ret_none = ret_none

        def forward(self, input_ids: torch.Tensor, past_key_values: Any = None, use_cache: bool = False) -> Any:
            h = self.layers[0](self.embed_tokens(input_ids))
            if self.ret_none:
                return (h,)
            return _MockHFOutput(h, cache=1 if use_cache else None, legacy_past=True)

    m_lp = nn.Module()
    m_lp.model = _LegacyPastBB(ret_none=False)
    m_lp.lm_head = nn.Linear(6, 32, bias=False)
    m_lp.config = object()  # forces StaticCache(config=...) exception -> fallback!
    g_lp = sd.greedy_decode_zero_mv_v80(m_lp, tok_32, "hi", max_new_tokens=3, vocab_chunk_size=8, device=cpu_d)
    assert isinstance(g_lp, str)
    m_nc = nn.Module()
    m_nc.model = _LegacyPastBB(ret_none=True)
    m_nc.lm_head = nn.Linear(6, 32, bias=False)
    with pytest.raises(RuntimeError, match="empty cache"):
        sd.greedy_decode_zero_mv_v80(m_nc, tok_32, "hi", max_new_tokens=2, vocab_chunk_size=8, device=cpu_d)
    # Backbone where StaticCache prefill raises -> fallback to uncached prefill! (Zero-transformers mock!)
    m_sc_fail = _MockHFCausalLM(32, 6, 8, [False], seed=1)
    m_sc_fail.config = SimpleNamespace(vocab_size=32, hidden_size=6)
    fake_sc_mod = SimpleNamespace(StaticCache=lambda **_kw: SimpleNamespace(layers=[]))
    monkeypatch.setitem(sys.modules, "transformers", fake_sc_mod)
    orig_fwd = m_sc_fail.model.forward
    rejects = [0]

    @functools.wraps(orig_fwd)
    def _fail_on_static(input_ids: torch.Tensor, **kw: Any) -> Any:
        if kw.get("cache") is not None and not isinstance(kw["cache"], int):
            rejects[0] += 1
            raise RuntimeError("mock static cache reject")
        return orig_fwd(input_ids, **kw)

    m_sc_fail.model.forward = _fail_on_static  # type: ignore[method-assign]
    g_sc = sd.greedy_decode_zero_mv_v80(m_sc_fail, tok_32, "hi", max_new_tokens=2, vocab_chunk_size=8, device=cpu_d)
    assert isinstance(g_sc, str) and rejects[0] == 1
    monkeypatch.undo()

    # 6. triton_byte_gkd_src edge branches (missing file rewrite, SHA integrity fail, spec=None fail)
    import hashlib
    import importlib.util as imp_util
    import tempfile as tf_mod

    exp_sha = hashlib.sha256(tbg_src.TRITON_BYTE_GKD_KERNEL_SRC.encode("utf-8")).hexdigest()
    tmp_k = Path(tf_mod.gettempdir()) / f"chord_v80_byte_gkd_{exp_sha[:16]}.py"
    if tmp_k.exists():
        tmp_k.unlink()
    tbg_src._COMPILED_TRITON_MOD = None
    assert hasattr(tbg_src.get_triton_byte_gkd_mod_v80(), "_triton_byte_bucket_prob_tile_kernel")
    tbg_src._COMPILED_TRITON_MOD = None
    monkeypatch.setattr(imp_util, "spec_from_file_location", lambda *_a, **_kw: None)
    with pytest.raises(RuntimeError, match="Failed to load Triton module spec"):
        tbg_src.get_triton_byte_gkd_mod_v80()
    monkeypatch.undo()
    tbg_src._COMPILED_TRITON_MOD = None
    monkeypatch.setattr(tbg_src, "atomic_write_text", lambda p, _t: p.write_text("# tampered\n", encoding="utf-8"))
    if tmp_k.exists():
        tmp_k.unlink()
    with pytest.raises(RuntimeError, match="integrity check failed"):
        tbg_src.get_triton_byte_gkd_mod_v80()
    monkeypatch.undo()
    if tmp_k.exists():
        tmp_k.unlink()
    tbg_src._COMPILED_TRITON_MOD = None

    # 7. static_graph_engine edge branches (mocked decoder CUDAGraph + 1-arg & 2-pos-arg forward_hidden + n_steps=1)
    class _MockDecGraph:
        def replay(self) -> None:
            pass

    @contextlib.contextmanager
    def _mock_g(_g: Any) -> Any:
        yield

    monkeypatch.setattr(sge, "_can_capture_train_graph_v80", lambda _w, _u: True)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _MockDecGraph)
    monkeypatch.setattr(torch.cuda, "graph", _mock_g)
    w_d = torch.randn((16, 6))
    dec_g = sd.StaticCUDAGraphDecoderV80(lambda ids_in, _p: w_d[ids_in[:, 0] % 16], w_d, vocab_chunk_size=4)
    spec_1 = {(0, "mixer"): (torch.eye(6, 4), torch.randn((4, 2)) * 0.05, torch.randn((6, 2)) * 0.05)}
    ad_1, rb_1 = sd.attach_site_adapters_v80(mod_syn, spec_1)
    cb_3 = [(ids_s[:, :-1], ids_s[:, 1:], torch.ones((2, 4)))]
    pb_2 = [(ids_s, mod_syn.forward_hidden(ids_s).detach())]
    try:
        sd.train_skillpack_static_steps_v80(
            lambda inp: mod_syn.forward_hidden(inp), ad_1, mod_syn.lm_head.weight,
            code_batches=cb_3, prose_batches=pb_2, n_steps=1, eval_checkpoints=(0, 1), vocab_chunk_size=8,
        )
        sd.train_skillpack_static_steps_v80(
            lambda inp, msk: mod_syn.forward_hidden(inp, attention_mask=msk), ad_1, mod_syn.lm_head.weight,
            code_batches=cb_3, prose_batches=pb_2, n_steps=1, eval_checkpoints=(0,),
            vocab_chunk_size=8, use_cuda_graph=False,
        )
    finally:
        sd.detach_site_adapters_v80(rb_1)
    assert dec_g.generate(torch.tensor([1]), torch.tensor([1]), max_new_tokens=2).shape == (1, 2)
    monkeypatch.undo()

    # 8. live_helpers edge branches (model_info resolution, default loader mock, pad=None, empty completion, odd batch)
    sha40 = "b" * 40
    fake_hf_hub = SimpleNamespace(model_info=lambda _mid: SimpleNamespace(sha=sha40))
    fake_tf_lib = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tok_s),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **kw: mod_syn),
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_hub)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf_lib)
    assert sd.resolve_immutable_hf_revision_v80("org/m") == sha40
    fake_hf_hub.model_info = lambda _mid: SimpleNamespace(sha="not_a_sha")
    with pytest.raises(RuntimeError, match="Failed to resolve"):
        sd.resolve_immutable_hf_revision_v80("org/m")
    m_dl, t_dl = lh_mod.default_hf_model_loader_v80("org/m", device=cpu_d, dtype=torch.float32, revision=sha40)
    assert m_dl is mod_syn and t_dl is tok_s
    tok_np = SimpleNamespace(
        pad_token_id=None, eos_token_id=None, encode=lambda s, add_special_tokens=False: [], decode=lambda ids: ""
    )
    pk_np = sd.pack_completion_masked_ids_v80([("", "")], tok_np, max_len=6, device=cpu_d)
    assert pk_np["input_ids"].shape == (1, 6)
    odd_b = sd.make_completion_training_batches_v80(
        [("a", "b"), ("c", "d"), ("e", "f")], tok_s, batch_size=2, max_len=6, device=cpu_d
    )
    assert len(odd_b) == 2
    monkeypatch.undo()

    # 9. live_source_stage & live_runner error guards (census, heldout, proj, null & explicit revisions)
    man = sd.build_synthetic_dev_manifest_v80(n_cal=4, n_int=4, n_donor=2, n_val=2)
    mpath = tmp_path / "edge_dev.json"
    sd.export_dev_only_manifest_v80(
        cal_train=man["splits"]["cal_train"],
        internal_val=man["splits"]["internal_val_sel"] + man["splits"]["internal_val_diag"],
        donor_screen_val=man["splits"]["donor_screen_val"],
        functional_val=man["splits"]["functional_val"],
        wt2_train=man["splits"]["wt2_train"],
        wt2_val=man["splits"]["wt2_val"],
        output_path=mpath,
    )
    tok_rec = sd.SyntheticByteTokenizerV80(vocab_size=72, offset=2)

    def _ld(mid: str, *, device: torch.device, dtype: torch.dtype, revision: str) -> tuple[nn.Module, Any]:
        if mid == "base":
            return _MockHFCausalLM(64, 8, 12, [False, False], seed=1).to(device), tok_64
        if mid == "coder":
            return _MockHFCausalLM(64, 8, 12, [False, False], seed=2).to(device), tok_64
        return _MockHFCausalLM(72, 6, 10, [True, False], lm_bias=True, seed=3).to(device), tok_rec

    cfg_e = sd.DiscoveryConfigV80(
        rank=2, input_subspace_dim=4, obstruction_ranks=(2, 4), n_train_steps=1, train_batch_size=2,
        eval_checkpoints=(0, 1), n_donor_traj_tasks=1, max_new_tokens=2, vocab_chunk_size=16,
        enable_gkd_extension=False, enable_dense_control=False, strict_dev_hash_check=False,
    )
    # live_source_stage census eig_ok=False fail-closed
    orig_cen = lss.compute_module_displacement_census_v80
    monkeypatch.setattr(
        lss, "compute_module_displacement_census_v80", lambda *a, **kw: {**orig_cen(*a, **kw), "all_eig_ok": False}
    )
    with pytest.raises(RuntimeError, match="eigensolver certificate"):
        sd.run_live_hf_discovery_v80(
            dev_manifest_path=mpath, base_hf="base", coder_hf="coder", recipient_hf="rec",
            cfg=cfg_e, model_loader=_ld, model_revisions={"base": sha40, "coder": sha40, "recipient": sha40},
            sandbox_eval_fn=lambda _h, _g, _t: (True, True, "def f(x):\n    return x\n"),
            allow_cpu_for_unit_test=True, max_seq_len=12, max_census_gram_dim=16, n_selected_sites=1,
        )
    monkeypatch.setattr(lss, "compute_module_displacement_census_v80", orig_cen)

    # live_runner held-out alignment fail, protected projection fail, matched null fail, plus no-GKD run
    orig_ho = lr_mod.evaluate_alignment_heldout_v80
    monkeypatch.setattr(
        lr_mod, "evaluate_alignment_heldout_v80", lambda *a, **kw: {**orig_ho(*a, **kw), "ok": torch.tensor(False)}
    )
    with pytest.raises(RuntimeError, match="held-out alignment"):
        sd.run_live_hf_discovery_v80(
            dev_manifest_path=mpath, base_hf="base", coder_hf="coder", recipient_hf="rec",
            cfg=cfg_e, model_loader=_ld, sandbox_eval_fn=lambda _h, _g, _t: (True, True, "def f(x):\n    return x\n"),
            allow_cpu_for_unit_test=True, max_seq_len=12, max_census_gram_dim=16, n_selected_sites=1,
        )
    monkeypatch.setattr(lr_mod, "evaluate_alignment_heldout_v80", orig_ho)

    orig_proj = lr_mod.fit_rank_r_protected_projection_v80
    monkeypatch.setattr(
        lr_mod, "fit_rank_r_protected_projection_v80",
        lambda *a, **kw: {**orig_proj(*a, **kw), "ok": torch.tensor(False)},
    )
    with pytest.raises(RuntimeError, match="Protected projection solver failed"):
        sd.run_live_hf_discovery_v80(
            dev_manifest_path=mpath, base_hf="base", coder_hf="coder", recipient_hf="rec",
            cfg=cfg_e, model_loader=_ld, sandbox_eval_fn=lambda _h, _g, _t: (True, True, "def f(x):\n    return x\n"),
            allow_cpu_for_unit_test=True, max_seq_len=12, max_census_gram_dim=16, n_selected_sites=1,
        )
    monkeypatch.setattr(lr_mod, "fit_rank_r_protected_projection_v80", orig_proj)

    orig_nl = lr_mod.build_matched_orthogonal_null_v80
    monkeypatch.setattr(
        lr_mod, "build_matched_orthogonal_null_v80", lambda *a, **kw: {**orig_nl(*a, **kw), "ok": torch.tensor(False)}
    )
    with pytest.raises(RuntimeError, match="Matched orthogonal null failed"):
        sd.run_live_hf_discovery_v80(
            dev_manifest_path=mpath, base_hf="base", coder_hf="coder", recipient_hf="rec",
            cfg=cfg_e, model_loader=_ld, sandbox_eval_fn=lambda _h, _g, _t: (True, True, "def f(x):\n    return x\n"),
            allow_cpu_for_unit_test=True, max_seq_len=12, max_census_gram_dim=16, n_selected_sites=1,
        )
    monkeypatch.setattr(lr_mod, "build_matched_orthogonal_null_v80", orig_nl)

    # Clean run with enable_gkd_extension=False, output_json=None, explicit model_revisions
    rep_ng = sd.run_live_hf_discovery_v80(
        dev_manifest_path=mpath, base_hf="base", coder_hf="coder", recipient_hf="rec",
        cfg=cfg_e, output_json=None, model_loader=_ld,
        model_revisions={"base": sha40, "coder": sha40, "recipient": sha40},
        sandbox_eval_fn=lambda _h, _g, _t: (True, True, "def f(x):\n    return x\n"),
        allow_cpu_for_unit_test=True, max_seq_len=12, max_census_gram_dim=16, n_selected_sites=1,
    )
    assert rep_ng["stage_c_seven_arm_matrix"]["gkd_extension"] is None

    # Exercise live_source_stage CUDA empty_cache path cleanly via explicit dev=cpu
    cleared: list[bool] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared.append(True))
    mon_stub = SimpleNamespace(record_step=lambda *_a: None, samples=[], stop_and_fix_triggered=False)
    lss.run_source_stage_v80(
        loader=_ld, base_hf="base", coder_hf="coder", revs={"base": sha40, "coder": sha40},
        splits=man["splits"], cfg=cfg_e, dev=cpu_d, load_dt=torch.float32, max_seq_len=12,
        max_census_gram_dim=16, monitor=mon_stub,
        sandbox_eval_fn=lambda _h, _g, _t: (True, True, "def f(x):\n    return x\n"),
    )
    assert cleared == [True]


def test_round3_static_graph_snapshot_branch_isolation_and_bf16(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 3 pure-PyTorch witnesses (ZERO transformers): B11, B13/B24, B03 normed branch isolation & N05 BF16."""
    import copy

    from chord_v80.skill_discovery import hf_hooks as hfh

    cpu_d = torch.device("cpu")
    tok_64 = sd.SyntheticByteTokenizerV80(vocab_size=64, offset=0)
    prompt = "def f(x):\n"

    # B11: Stratified layer selection across 24L (18 GDN + 6 Full-Attn) selects BOTH families!
    sites_24 = [{"layer_idx": i, "mixer_kind": "full_attn" if (i + 1) % 4 == 0 else "gdn"} for i in range(24)]
    sel_4 = sd.select_stratified_recipient_layers_v80(sites_24, 4)
    assert {sites_24[i]["mixer_kind"] for i in sel_4} == {"gdn", "full_attn"} and len(sel_4) == 4
    assert sd.select_stratified_recipient_layers_v80(sites_24[:2], 8) == [0, 1]
    two_attn = [{"layer_idx": 0, "mixer_kind": "full_attn"}, {"layer_idx": 1, "mixer_kind": "full_attn"}]
    assert sd.select_stratified_recipient_layers_v80(two_attn, 1) == [1]

    class _SimGraph:
        def replay(self) -> None:
            pass

    @contextlib.contextmanager
    def _sim_cap(_g: Any) -> Any:
        yield

    # B13/B24 without transformers: mock StaticCache prefill (both returning cache & returning None -> static_cache),
    # max_new_tokens=1 HF early exit, and StaticCUDAGraphDecoderV80 captured decode + decode_step paths!
    m_hf_sc = _MockHFCausalLM(64, 16, 24, [True, False], seed=2)
    m_hf_sc.config = SimpleNamespace(vocab_size=64, hidden_size=16)
    orig_bb_fwd = m_hf_sc.model.forward
    sc_hits = [0]

    @functools.wraps(orig_bb_fwd)
    def _sc_fwd(input_ids: torch.Tensor, **kw: Any) -> Any:
        out = orig_bb_fwd(input_ids, **kw)
        if kw.get("cache") is not None and not isinstance(kw["cache"], int):
            sc_hits[0] += 1
            return _MockHFOutput(out.last_hidden_state, cache=None)
        return out

    m_hf_sc.model.forward = _sc_fwd  # type: ignore[method-assign]
    fake_tf_sc = SimpleNamespace(
        StaticCache=lambda **_kw: SimpleNamespace(layers=[SimpleNamespace(keys=torch.zeros((1, 4)))])
    )
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "transformers", fake_tf_sc)
        assert isinstance(
            sd.greedy_decode_zero_mv_v80(m_hf_sc, tok_64, prompt, max_new_tokens=1, vocab_chunk_size=16, device=cpu_d),
            str,
        )
        mp.setattr(sd.StaticCUDAGraphDecoderV80, "_can_capture_decode", lambda self, _d: True)
        mp.setattr(torch.cuda, "CUDAGraph", _SimGraph)
        mp.setattr(torch.cuda, "graph", _sim_cap)
        mp.setattr(torch.cuda, "synchronize", lambda *_a: None)
        assert isinstance(
            sd.greedy_decode_zero_mv_v80(m_hf_sc, tok_64, prompt, max_new_tokens=3, vocab_chunk_size=16, device=cpu_d),
            str,
        )
        assert sc_hits[0] >= 2
        lm_w = m_hf_sc.lm_head.weight
        state = {"x": torch.zeros((1, 16))}

        def _step_fn(
            tok_in: torch.Tensor,
            pos_in: torch.Tensor,
            _st: dict[str, torch.Tensor] = state,
        ) -> torch.Tensor:
            _st["x"].add_(1.0)
            return _st["x"] + tok_in.to(torch.float32) * 0.01

        dec = sd.StaticCUDAGraphDecoderV80(
            _step_fn, lm_w, vocab_chunk_size=16,
            snapshot_state_fn=lambda _st=state: _st["x"].clone(),
            restore_state_fn=lambda snap, _st=state: _st["x"].copy_(snap),
        )
        assert dec.generate(torch.tensor([1]), torch.tensor([2]), max_new_tokens=2).shape == (1, 2)
        assert dec.generate(torch.tensor([1]), torch.tensor([2]), max_new_tokens=2, eos_token_id=0).shape == (1, 2)
        fin = torch.zeros((1,), dtype=torch.bool)
        dec.decode_step(torch.tensor([[1]]), torch.tensor([[2]]), finished=fin, eos_id_tensor=torch.tensor([0]))
        dec.decode_step(torch.tensor([[1]]), torch.tensor([[2]]), finished=fin, eos_id_tensor=torch.tensor([0]))
        dec.decode_step(torch.tensor([[1]]), torch.tensor([[2]]), finished=fin, eos_id_tensor=None)
        dec_nosnap = sd.StaticCUDAGraphDecoderV80(_step_fn, lm_w, vocab_chunk_size=16)
        assert dec_nosnap.generate(torch.tensor([1]), torch.tensor([2]), max_new_tokens=2).shape == (1, 2)
        dec_nosnap.decode_step(torch.tensor([[1]]), torch.tensor([[2]]), finished=fin, eos_id_tensor=None)

    # Direct recursive snapshot/restore coverage: dict/list/attr tensors, scalars, cyclic ref & None
    t_a, t_b, t_c = torch.tensor([1.0]), torch.tensor([2.0]), torch.tensor([3.0])
    box = SimpleNamespace(t_attr=t_c, flag=True, lst=[t_b, {"nested": t_a, "k": 7, "other": "s"}])
    box.self_ref = box
    st_rec = {"cache": box}
    sn_r, rs_r = hfh._make_cache_snapshot_restore_v80(st_rec)
    snap_box = sn_r()
    t_a.fill_(99.0)
    t_b.fill_(88.0)
    t_c.fill_(77.0)
    box.flag = False
    box.lst[1]["k"] = 999
    rs_r(snap_box)
    assert float(t_a.item()) == 1.0 and float(t_b.item()) == 2.0 and float(t_c.item()) == 3.0
    assert box.flag is True and box.lst[1]["k"] == 7
    sn_n, rs_n = hfh._make_cache_snapshot_restore_v80({"cache": None})
    assert sn_n() == (None, []) and rs_n((None, [])) is None

    # Synthetic model max_new_tokens=1 early-exit + _ffn_entry_module_v80 fallback + hook-miss fail-closed
    mod_syn_1 = sd.SyntheticCausalModelV80(64, 8, 12, [False], seed=5)
    assert isinstance(
        sd.greedy_decode_zero_mv_v80(mod_syn_1, tok_64, prompt, max_new_tokens=1, vocab_chunk_size=16, device=cpu_d),
        str,
    )
    dummy_p = nn.Linear(4, 4)
    assert hfh._ffn_entry_module_v80({"layer_module": nn.Module(), "ffn_parent": dummy_p}) is dummy_p
    bad_cf_layer = nn.Module()
    bad_cf_layer.self_attn = nn.Module()
    bad_cf_layer.self_attn.o_proj = nn.Linear(8, 8, bias=False)
    bad_cf_layer.mlp = nn.Module()
    bad_cf_layer.mlp.down_proj = nn.Linear(8, 8, bias=False)
    bad_cf_layer.forward = lambda h: bad_cf_layer.mlp.down_proj(bad_cf_layer.self_attn.o_proj(h))  # type: ignore[method-assign]
    bad_bb = nn.Module()
    bad_bb.embed_tokens = nn.Embedding(64, 8)
    bad_bb.layers = nn.ModuleList([bad_cf_layer])
    bad_bb.forward = lambda input_ids, **kw: _MockHFOutput(bad_cf_layer(bad_bb.embed_tokens(input_ids)))  # type: ignore[method-assign]
    bad_m = nn.Module()
    bad_m.model = bad_bb
    bad_m.lm_head = nn.Linear(8, 64, bias=False)
    with pytest.raises(RuntimeError, match="hooks failed to fire"):
        sd.capture_counterfactual_branch_replay_v80(bad_m, bad_m, torch.randint(2, 60, (1, 4)), [0])

    # B03 without transformers: normed HF-like model covering input_layernorm/post_attention_layernorm swap & isolation
    class _NormedMockLayer(nn.Module):
        def __init__(self, d_model: int, d_ff: int) -> None:
            super().__init__()
            self.input_layernorm = nn.LayerNorm(d_model)
            self.self_attn = _MockHFMixer(d_model, is_gdn=False)
            self.post_attention_layernorm = nn.LayerNorm(d_model)
            self.mlp = _MockHFMLP(d_model, d_ff)

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            h = h + self.self_attn(self.input_layernorm(h))
            h = h + self.mlp(self.post_attention_layernorm(h))
            return h

    torch.manual_seed(3)
    m_nrm = _MockHFCausalLM(64, 16, 24, [False, False], seed=3)
    m_nrm.model.layers = nn.ModuleList([_NormedMockLayer(16, 24), _NormedMockLayer(16, 24)])
    ids_b03 = torch.randint(2, 60, (2, 8))
    msk_b03 = torch.ones((2, 8), dtype=torch.float32)
    for mod_kind, expect_zero in (("mixer", "ffn"), ("ffn", "mixer")):
        m_mod = copy.deepcopy(m_nrm)
        with torch.no_grad():
            for layer in m_mod.model.layers:
                if mod_kind == "mixer":
                    layer.self_attn.o_proj.weight.add_(0.25 * torch.randn_like(layer.self_attn.o_proj.weight))
                else:
                    layer.mlp.up.weight.add_(0.25 * torch.randn_like(layer.mlp.up.weight))
        cf = sd.capture_counterfactual_branch_replay_v80(m_nrm, m_mod, ids_b03, [0, 1], natural_layers=[1])
        mix_d = (cf["coder_on_hb"][(1, "mixer")]["y"] - cf["base_io"][(1, "mixer")]["y"]).norm().item()
        ffn_d = (cf["coder_on_hb"][(1, "ffn")]["y"] - cf["base_io"][(1, "ffn")]["y"]).norm().item()
        sw = sd.evaluate_pathway_swap_nll_v80(m_nrm, m_mod, ids_b03, msk_b03, vocab_chunk_size=16)
        if expect_zero == "ffn":
            assert ffn_d == 0.0 and mix_d > 1e-4
            assert abs(sw["ffn"] - sw["base"]) < 1e-12 and abs(sw["mixer"] - sw["base"]) > 1e-5
        else:
            assert mix_d == 0.0 and ffn_d > 1e-4
            assert abs(sw["mixer"] - sw["base"]) < 1e-12 and abs(sw["ffn"] - sw["base"]) > 1e-5

    # N05: Adaptive BF16 step ladder recovers exact 0.0 tangent error on linear BF16 model (1 + 0.125a)
    class _BF16Ad(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.alpha = 1.0
            self.factor_a = torch.zeros((1, 1), dtype=torch.bfloat16)

    ad_bf16 = [_BF16Ad()]

    def _eval_bf16() -> tuple[torch.Tensor, torch.Tensor]:
        a = float(ad_bf16[0].alpha)
        h = torch.tensor([[1.0 + 0.125 * a, 1.0 + 0.125 * a]], dtype=torch.bfloat16)
        loss = torch.tensor(1.0 + 0.125 * a, dtype=torch.bfloat16)
        return h, loss

    tan_bf16 = sd.measure_tangent_linearity_and_barrier_v80(_eval_bf16, ad_bf16, alphas=(0.0, 0.5, 1.0))
    assert tan_bf16["max_tangent_error_fd"] < 1e-12


def test_round3_qwen2_qwen35_static_graph_and_branch_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 3 real-HF witnesses (optional transformers): Qwen2+Qwen3.5 StaticCache parity & B03 branch isolation."""
    import copy

    tf = pytest.importorskip("transformers")
    Qwen2Config = tf.Qwen2Config
    Qwen2ForCausalLM = tf.Qwen2ForCausalLM
    Qwen3_5ForCausalLM = tf.Qwen3_5ForCausalLM
    Qwen3_5TextConfig = tf.Qwen3_5TextConfig

    cpu_d = torch.device("cpu")
    tok_64 = sd.SyntheticByteTokenizerV80(vocab_size=64, offset=0)

    def _eager_ref(model: nn.Module, prompt_ids: list[int], max_new: int) -> list[int]:
        cur = torch.tensor([prompt_ids], dtype=torch.long)
        gen: list[int] = []
        with torch.no_grad():
            for _ in range(max_new):
                logits = model(input_ids=cur, use_cache=False).logits[:, -1, :]
                nxt = int(torch.argmax(logits, dim=-1).item())
                gen.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
        return gen

    class _SimGraph:
        def replay(self) -> None:
            pass

    @contextlib.contextmanager
    def _sim_cap(_g: Any) -> Any:
        yield

    # 1. B13/B24: Real tiny Qwen2 (seed 2) and Qwen3.5 (seed 1) parity across ref, eager & snapshot/restore
    torch.manual_seed(2)
    q2 = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        )
    ).eval()
    torch.manual_seed(1)
    q35 = Qwen3_5ForCausalLM(
        Qwen3_5TextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, linear_num_key_heads=2,
            linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
            linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention"],
            max_position_embeddings=64,
        )
    ).eval()

    prompt = "def f(x):\n"
    p_ids = tok_64.encode(prompt, add_special_tokens=False)
    for mdl in (q2, q35):
        ref_txt = sd.strip_eos_and_decode_v80(tok_64, _eager_ref(mdl, p_ids, 5))
        dec_eager = sd.greedy_decode_zero_mv_v80(
            mdl, tok_64, prompt, max_new_tokens=5, vocab_chunk_size=16, device=cpu_d
        )
        assert dec_eager == ref_txt, f"Eager StaticCache mismatch: {dec_eager!r} != {ref_txt!r}"
        assert isinstance(
            sd.greedy_decode_zero_mv_v80(mdl, tok_64, prompt, max_new_tokens=1, vocab_chunk_size=16, device=cpu_d), str
        )
        with monkeypatch.context() as mp:
            mp.setattr(sd.StaticCUDAGraphDecoderV80, "_can_capture_decode", lambda self, _d: True)
            mp.setattr(torch.cuda, "CUDAGraph", _SimGraph)
            mp.setattr(torch.cuda, "graph", _sim_cap)
            dec_cap = sd.greedy_decode_zero_mv_v80(
                mdl, tok_64, prompt, max_new_tokens=3, vocab_chunk_size=16, device=cpu_d
            )
            assert isinstance(dec_cap, str)

    # 2. B03: Complete mixer & FFN branch isolation on real Qwen2ForCausalLM (o_proj, v_proj, up_proj)
    ids_b03 = torch.randint(2, 60, (2, 8))
    msk_b03 = torch.ones((2, 8), dtype=torch.float32)
    for mod_name, expect_zero in (("o_proj", "ffn"), ("v_proj", "ffn"), ("up_proj", "mixer")):
        q2_mod = copy.deepcopy(q2)
        with torch.no_grad():
            for layer in q2_mod.model.layers:
                if mod_name in ("o_proj", "v_proj"):
                    getattr(layer.self_attn, mod_name).weight.add_(0.25)
                else:
                    getattr(layer.mlp, mod_name).weight.add_(0.25)
        cf = sd.capture_counterfactual_branch_replay_v80(q2, q2_mod, ids_b03, [0, 1], natural_layers=[1])
        mix_d = (cf["coder_on_hb"][(1, "mixer")]["y"] - cf["base_io"][(1, "mixer")]["y"]).norm().item()
        ffn_d = (cf["coder_on_hb"][(1, "ffn")]["y"] - cf["base_io"][(1, "ffn")]["y"]).norm().item()
        sw = sd.evaluate_pathway_swap_nll_v80(q2, q2_mod, ids_b03, msk_b03, vocab_chunk_size=16)
        if expect_zero == "ffn":
            assert ffn_d == 0.0 and mix_d > 1e-4
            assert abs(sw["ffn"] - sw["base"]) < 1e-12 and abs(sw["mixer"] - sw["base"]) > 1e-5
        else:
            assert mix_d == 0.0 and ffn_d > 1e-4
            assert abs(sw["mixer"] - sw["base"]) < 1e-12 and abs(sw["ffn"] - sw["base"]) > 1e-5


def test_round3_astra_counterexamples_and_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 3 witnesses for B01/B02/B04/B05/B08/B10/B11/B15/B16/B17/B18/B21/B23/B25/B26."""
    import hashlib
    import os

    from chord_v80.skill_discovery import live_source_stage as lss

    cpu_d = torch.device("cpu")
    tok = sd.SyntheticByteTokenizerV80()
    raw_tok = sd.extract_token_raw_bytes_v80(tok, tok.vocab_size)

    # B08: Near-collinear MGS2 vs truncated tol_rel fail-closed
    x_nc = torch.tensor([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0 + 1e-7]], dtype=torch.float64)
    y_nc = torch.tensor([[0.0], [0.0], [1.0]], dtype=torch.float64)
    w_feas = torch.tensor([[-2e7], [1e7]], dtype=torch.float64)
    d_ok = sd.decompose_fixed_feature_obstruction_v80(x_nc, y_nc, w_fitted=w_feas, ranks=(1, 2))
    assert bool(d_ok["ok"].item()) and float(d_ok["e_access"].item()) < 1e-12
    assert not bool(d_ok["numerical_rank_truncated"].item())
    d_tr = sd.decompose_fixed_feature_obstruction_v80(x_nc, y_nc, w_fitted=w_feas, ranks=(1, 2), tol_rel=1e-6)
    assert (not bool(d_tr["ok"].item())) and bool(d_tr["numerical_rank_truncated"].item())
    assert not bool(d_tr["is_unrestricted_lower_bound"].item())

    # B05: Packed prefix-byte alignment abefcd vs zabefcd -> [([], [])], multi-byte ab+c -> [([0, 1], [1, 2])]
    raw_b = {i: bytes([i]) for i in range(256)}
    p_s = [sd.compute_packed_prefix_bytes_v80([ord(c) for c in "abefcd"], raw_b)]
    p_r = [sd.compute_packed_prefix_bytes_v80([ord(c) for c in "zabefcd"], raw_b)]
    assert sd.align_packed_histories_v80(p_s, p_r) == [([], [])]
    raw_b2 = {**raw_b, 256: b"ab"}
    p_s2 = [sd.compute_packed_prefix_bytes_v80([256, ord("c")], raw_b2)]
    p_r2 = [sd.compute_packed_prefix_bytes_v80([ord("a"), ord("b"), ord("c")], raw_b2)]
    assert sd.align_packed_histories_v80(p_s2, p_r2) == [([0, 1], [1, 2])]
    # Special/None token propagates None prefix (never collides!)
    p_sp = [sd.compute_packed_prefix_bytes_v80([999, ord("a")], raw_b)]
    assert p_sp == [[None, None]]

    # B04 & B16: Truncated EUR byte counts as 1 byte (NOT 3), extract_completion_body_for_prompt_v80 no duplicate def
    pk_eur = sd.pack_completion_masked_ids_v80([("a", "€")], tok, max_len=2, device=cpu_d, raw_bytes_map=raw_tok)
    assert pk_eur["scored_tokens"] == 1 and pk_eur["scored_bytes"] == 1
    hdr = "def triple(x):\n"
    assert sd.extract_completion_body_for_prompt_v80(hdr, "def triple(x):\n    return 3 * x\n") == "    return 3 * x\n"
    assert sd.extract_completion_body_for_prompt_v80(hdr, "    return 3 * x\n") == "    return 3 * x\n"
    assert (
        sd.extract_completion_body_for_prompt_v80(hdr, "# note\ndef triple(x):\n    return 3 * x\n")
        == "    return 3 * x\n"
    )
    assert sd.extract_completion_body_for_prompt_v80("x = 1\n", "y = 2\n") == "y = 2\n"
    assert (
        sd.extract_completion_body_for_prompt_v80(hdr, "def triple(\n    x\n):\n    return 3 * x\n")
        == "    return 3 * x\n"
    )
    assert sd.extract_completion_body_for_prompt_v80(hdr, "# c\ndef triple(x):\n") == "# c\ndef triple(x):\n"
    # Gather helper wrapper & all_special_ids mismatch
    ga_s, ga_r = sd.gather_verified_byte_aligned_rows_v80(
        torch.randn((1, 4, 3)), torch.randn((1, 4, 2)), [([0, 1], [0, 1])]
    )
    assert ga_s.shape == (2, 3) and ga_r.shape == (2, 2)
    with pytest.raises(ValueError, match="all_special_ids"):
        t_sp1 = SimpleNamespace(
            vocab_size=64, eos_token_id=0, bos_token_id=None, pad_token_id=1,
            all_special_ids=[0, 1], encode=lambda s, **kw: [2],
        )
        t_sp2 = SimpleNamespace(
            vocab_size=64, eos_token_id=0, bos_token_id=None, pad_token_id=1,
            all_special_ids=[0, 2], encode=lambda s, **kw: [2],
        )
        sd.verify_source_tokenizers_equivalent_v80(t_sp1, t_sp2)

    # B17: Shifted next-token GKD completion mask on "ab" + "c" -> [[0, 1, 0, 0]]
    pk_gkd = sd.pack_completion_masked_ids_v80([("ab", "c")], tok, max_len=5, device=cpu_d, raw_bytes_map=raw_tok)
    p_don = torch.full((1, 5, 259), 1.0 / 259.0, dtype=torch.float64)
    cb_g, _pb_g = sd.build_aligned_gkd_batches_v80(pk_gkd, p_don, [([0, 1, 2, 3], [0, 1, 2, 3])], batch_size=1)
    assert cb_g[0][2].tolist() == [[0.0, 1.0, 0.0, 0.0]]

    # B21: SandboxTamper on forged & corrupted _result.json + RLIMIT_FSIZE bounded output
    forged_src = (
        'import json, os, pathlib\n'
        'pathlib.Path("_result.json").write_text(json.dumps({"passed": True}))\n'
        'os._exit(0)\n'
    )
    r_fg = sd.run_python_unittest_isolated_v80(forged_src, ["assert False"])
    assert (not r_fg["passed"]) and r_fg["error_type"] == "SandboxTamper"
    r_cr = sd.run_python_unittest_isolated_v80(
        'import os, pathlib\npathlib.Path("_result.json").write_text("{{{")\nos._exit(0)\n',
        ["assert False"],
    )
    assert (not r_cr["passed"]) and r_cr["error_type"] == "SandboxTamper"
    r_sp = sd.run_python_unittest_isolated_v80('def f():\n    print("x" * 200000)\n    return 1\n', ["assert f() == 1"])
    assert (not r_sp["passed"]) and r_sp["error_type"] == "OSError"

    # B01/B02: Raw-byte SHA-256 pre-parse verification & metadata row-collection rejection
    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{invalid json", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        sd.load_verified_dev_manifest_v80(bad_json, expected_manifest_sha256="0" * 64)
    man = sd.build_synthetic_dev_manifest_v80(n_cal=4, n_int=4, n_donor=2, n_val=2)
    mpath = tmp_path / "r3_dev.json"
    sd.export_dev_only_manifest_v80(
        cal_train=man["splits"]["cal_train"],
        internal_val=man["splits"]["internal_val_sel"] + man["splits"]["internal_val_diag"],
        donor_screen_val=man["splits"]["donor_screen_val"],
        functional_val=man["splits"]["functional_val"],
        wt2_train=man["splits"]["wt2_train"],
        wt2_val=man["splits"]["wt2_val"],
        output_path=mpath,
    )
    raw_sha = hashlib.sha256(mpath.read_bytes()).hexdigest()
    m_auth = sd.load_verified_dev_manifest_v80(mpath, strict_archived_hashes=False, expected_manifest_sha256=raw_sha)
    assert m_auth["independently_authenticated"] is True and m_auth["manifest_sha256"] == raw_sha
    doc_sm = json.loads(mpath.read_text(encoding="utf-8"))
    doc_sm["source_metadata"] = {"rows": [{"task_id": 999}]}
    smug_p = tmp_path / "smug_rows.json"
    smug_p.write_text(json.dumps(doc_sm), encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        sd.load_verified_dev_manifest_v80(smug_p, strict_archived_hashes=False)

    # B25: Tokenizer get_vocab() divergence caught
    class _VocabTok:
        def __init__(self, v: dict[str, int]) -> None:
            self._v = v
            self.bos_token_id, self.eos_token_id, self.pad_token_id = 0, 1, 2
            self.all_special_ids = [0, 1, 2]

        def get_vocab(self) -> dict[str, int]:
            return dict(self._v)

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) for c in s]

    with pytest.raises(ValueError, match="vocab"):
        sd.verify_source_tokenizers_equivalent_v80(_VocabTok({"a": 1}), _VocabTok({"a": 1, "b": 2}))

    # B18: Tied arms + high e_access obstruction MUST NOT set ready_for_lean_formalization=True
    tied_c = sd.compute_seven_arm_contrasts_v80(
        {k: [True, False, False, False] for k in sd.PRIMARY_DISCOVERY_ARMS_V80}, n_bootstrap=100, seed=7
    )
    d_obs = sd.classify_discovery_outcome_v80(
        source_established=True, injection_helped=True, mean_e_access=0.6, mean_e_rank=0.1,
        arm_gates={k: {"accepted": True} for k in sd.PRIMARY_DISCOVERY_ARMS_V80}, contrasts=tied_c,
    )
    assert d_obs["ready_for_lean_formalization"] is False

    # B26: Fresh subprocess Ozaki pre-import detection & default_hf_model_loader_v80 blocked on CPU
    clean_env = {
        k: v for k, v in os.environ.items()
        if k not in ("CUBLAS_EMULATE_DOUBLE_PRECISION", "CUBLAS_EMULATION_STRATEGY")
    }
    p_late = subprocess.run(
        [
            sys.executable, "-B", "-c",
            "import torch; import chord_v80.skill_discovery as sd; "
            "r = sd.verify_ozaki_fp64_env_v80(strict_import_order=True); "
            "assert (not r['ok']) and r['torch_imported_before_ozaki']",
        ],
        capture_output=True, text=True, env=clean_env, check=False,
    )
    assert p_late.returncode == 0, p_late.stderr
    cfg_r3 = sd.DiscoveryConfigV80(
        rank=2, input_subspace_dim=4, obstruction_ranks=(2, 4), n_train_steps=1, train_batch_size=2,
        eval_checkpoints=(0, 1), n_donor_traj_tasks=1, max_new_tokens=2, vocab_chunk_size=16,
        enable_gkd_extension=False, enable_dense_control=False, strict_dev_hash_check=False,
    )
    with pytest.raises(RuntimeError, match="default_hf_model_loader_v80"):
        sd.run_live_hf_discovery_v80(
            dev_manifest_path=mpath, base_hf="b", coder_hf="c", recipient_hf="r",
            cfg=cfg_r3, model_loader=lh_mod.default_hf_model_loader_v80, allow_cpu_for_unit_test=True,
        )

    # B08/B10/B11/B15/B18/B23: Live-runner & source-stage guards (Base==Coder, frozen no-grad, tied vocab, nulls)
    tok_64 = sd.SyntheticByteTokenizerV80(vocab_size=64, offset=0)
    tok_rec = sd.SyntheticByteTokenizerV80(vocab_size=72, offset=2)
    m_same = _MockHFCausalLM(64, 8, 12, [False, False], seed=1)
    with pytest.raises(RuntimeError, match="Degenerate zero source displacement"):
        sd.run_live_hf_discovery_v80(
            dev_manifest_path=mpath, base_hf="same", coder_hf="same", recipient_hf="rec", cfg=cfg_r3,
            model_loader=lambda mid, *, device, dtype, revision: (
                (m_same.to(device), tok_64) if mid == "same"
                else (_MockHFCausalLM(72, 6, 10, [True, False], seed=3).to(device), tok_rec)
            ),
            sandbox_eval_fn=lambda _h, _g, _t: (True, True, "def f(x):\n    return x\n"),
            allow_cpu_for_unit_test=True, max_seq_len=12, max_census_gram_dim=16, n_selected_sites=1,
        )

    # Verify tied-vocab detection, frozen source models & zero grad_fn on source stage outputs (B10/B15)
    b_tied = _MockHFCausalLM(64, 8, 12, [False, False], seed=1)
    c_tied = _MockHFCausalLM(64, 8, 12, [False, False], seed=2)
    b_tied.lm_head.weight = b_tied.model.embed_tokens.weight
    c_tied.lm_head.weight = c_tied.model.embed_tokens.weight
    mon_stub = SimpleNamespace(record_step=lambda *_a: None, samples=[], stop_and_fix_triggered=False)
    src_out = lss.run_source_stage_v80(
        loader=lambda mid, *, device, dtype, revision: ((b_tied, tok_64) if mid == "b" else (c_tied, tok_64)),
        base_hf="b", coder_hf="c", revs={"base": "0" * 40, "coder": "0" * 40}, splits=man["splits"],
        cfg=cfg_r3, dev=cpu_d, load_dt=torch.float32, max_seq_len=12, max_census_gram_dim=16,
        monitor=mon_stub, sandbox_eval_fn=lambda _h, _g, _t: (True, True, "def f(x):\n    return x\n"),
    )
    assert all(not p.requires_grad for p in b_tied.parameters())
    assert all(not p.requires_grad for p in c_tied.parameters())
    assert src_out["hb_diag_seq"].grad_fn is None and (not src_out["hb_diag_seq"].requires_grad)
    assert src_out["census"]["model_tied_vocab"] is True

    # Verify live report has 3 null seeds, mechanistic_control_scope, cross_lora_baseline_ok & admission guard
    def _ld_ok(mid: str, *, device: torch.device, dtype: torch.dtype, revision: str) -> tuple[nn.Module, Any]:
        if mid == "b":
            return _MockHFCausalLM(64, 8, 12, [False, False], seed=1).to(device), tok_64
        if mid == "c":
            return _MockHFCausalLM(64, 8, 12, [False, False], seed=2).to(device), tok_64
        return _MockHFCausalLM(72, 6, 10, [True, False], seed=3).to(device), tok_rec

    rep_r3 = sd.run_live_hf_discovery_v80(
        dev_manifest_path=mpath, base_hf="b", coder_hf="c", recipient_hf="r", cfg=cfg_r3,
        model_loader=_ld_ok, sandbox_eval_fn=lambda _h, _g, _t: (True, True, "def f(x):\n    return x\n"),
        allow_cpu_for_unit_test=True, max_seq_len=12, max_census_gram_dim=16, n_selected_sites=1,
    )
    assert len(rep_r3["stage_c_seven_arm_matrix"]["null_seed_outcomes"]["N"]) == 3
    assert len(rep_r3["stage_c_seven_arm_matrix"]["null_seed_outcomes"]["J"]) == 3
    assert rep_r3["stage_b_functional_transport"]["cross_lora_baseline_ok"] is True
    assert "executed_controls" in rep_r3["mechanistic_control_scope"]
    assert rep_r3["sandbox_trust_boundary"] == sd.SANDBOX_TRUST_BOUNDARY_V80

    # B23: Pre-Stage-C admission rejects when elapsed + projected_stage_c_sec > max_wall_sec
    cfg_tight = sd.DiscoveryConfigV80(
        rank=2, input_subspace_dim=4, obstruction_ranks=(2, 4), n_train_steps=1, train_batch_size=2,
        eval_checkpoints=(0, 1), n_donor_traj_tasks=1, max_new_tokens=2, vocab_chunk_size=16,
        enable_gkd_extension=False, enable_dense_control=False, strict_dev_hash_check=False,
        max_wall_sec=60.0,
    )
    orig_src_stage = lr_mod.run_source_stage_v80
    monkeypatch.setattr(
        lr_mod, "run_source_stage_v80",
        lambda *a, **kw: {**orig_src_stage(*a, **kw), "s0_eval_sec": 30.0},
    )
    with pytest.raises(RuntimeError, match="Pre-Stage-C admission rejected"):
        sd.run_live_hf_discovery_v80(
            dev_manifest_path=mpath, base_hf="b", coder_hf="c", recipient_hf="r", cfg=cfg_tight,
            model_loader=_ld_ok, sandbox_eval_fn=lambda _h, _g, _t: (True, True, "def f(x):\n    return x\n"),
            allow_cpu_for_unit_test=True, max_seq_len=12, max_census_gram_dim=16, n_selected_sites=1,
        )
    monkeypatch.setattr(lr_mod, "run_source_stage_v80", orig_src_stage)

    # B01/B02: Live non-test mode requires strict_dev_hash_check=True and independent manifest auth
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        with pytest.raises(ValueError, match="strict_dev_hash_check"):
            sd.run_live_hf_discovery_v80(
                dev_manifest_path=mpath, base_hf="b", coder_hf="c", recipient_hf="r", cfg=cfg_r3,
                allow_cpu_for_unit_test=False,
            )
        cfg_strict = sd.DiscoveryConfigV80(strict_dev_hash_check=True)
        with pytest.raises(ValueError, match="expected_manifest_sha256"):
            sd.run_live_hf_discovery_v80(
                dev_manifest_path=mpath, base_hf="b", coder_hf="c", recipient_hf="r", cfg=cfg_strict,
                allow_cpu_for_unit_test=False,
            )


def test_round4_surgical_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 4 executable witnesses for B01/B02, B04/B16, B08, B22 (16x128 GKD) & B24 (vocab CUDAGraph)."""
    from chord_v80.numerics.purity_spy import run_fakecuda_purity_audit_v80
    from chord_v80.skill_discovery import vocab_graph_cache as vgc

    # 1. B08: X = diag(1, 1e-16), Y = I_2 marks numerical_rank_truncated=True & is_unrestricted_lower_bound=False
    x_diag = torch.diag(torch.tensor([1.0, 1e-16], dtype=torch.float64))
    y_eye = torch.eye(2, dtype=torch.float64)
    d_diag = sd.decompose_fixed_feature_obstruction_v80(x_diag, y_eye, ranks=(1, 2))
    assert abs(float(d_diag["e_access"].item()) - 0.5) < 1e-12
    assert bool(d_diag["numerical_rank_truncated"].item()) is True
    assert bool(d_diag["is_unrestricted_lower_bound"].item()) is False
    w_exact = torch.diag(torch.tensor([1.0, 1e16], dtype=torch.float64))
    d_diag_w = sd.decompose_fixed_feature_obstruction_v80(x_diag, y_eye, w_fitted=w_exact, ranks=(1, 2))
    assert bool(d_diag_w["ok"].item()) is False and float(d_diag_w["e_fit_excess"].item()) < -0.49
    # Exact zero column is NOT numerically rank-truncated
    x_zero = torch.diag(torch.tensor([1.0, 0.0], dtype=torch.float64))
    d_zero = sd.decompose_fixed_feature_obstruction_v80(x_zero, y_eye, ranks=(1, 2))
    assert bool(d_zero["numerical_rank_truncated"].item()) is False
    assert bool(d_zero["is_unrestricted_lower_bound"].item()) is True
    # B08 R5: 2^-538 squaring-underflow witness (|v|_inf > 0.0 catches truncation without squaring!)
    x_tiny = torch.diag(torch.tensor([1.0, 2.0**-538], dtype=torch.float64))
    d_tiny = sd.decompose_fixed_feature_obstruction_v80(x_tiny, y_eye, ranks=(1, 2))
    assert bool(d_tiny["numerical_rank_truncated"].item()) is True
    assert bool(d_tiny["is_unrestricted_lower_bound"].item()) is False
    w_tiny = torch.diag(torch.tensor([1.0, 2.0**538], dtype=torch.float64))
    d_tiny_w = sd.decompose_fixed_feature_obstruction_v80(x_tiny, y_eye, w_fitted=w_tiny, ranks=(1, 2))
    assert bool(d_tiny_w["ok"].item()) is False and float(d_tiny_w["e_fit_excess"].item()) < -0.49

    # 2. B04/B16: Tokenize-based signature body extraction (one-liner, inline comment, multiline, TokenError)
    hdr = "def triple(x):\n"
    for src_code, exp_body in (
        ("def triple(x):\n    return 3 * x\n", "    return 3 * x\n"),
        ("def triple(x): return 3*x", "    return 3*x\n"),
        ("def triple(x):  # inline comment\n    return 3 * x\n", "    return 3 * x\n"),
        ("def triple(\n    x: dict[str, int],  # arg\n) -> int:  # ret\n    return 3 * x\n", "    return 3 * x\n"),
    ):
        body = sd.extract_completion_body_for_prompt_v80(hdr, src_code)
        assert body == exp_body
        ns: dict[str, Any] = {}
        exec(compile(hdr + body, "<r4>", "exec"), ns, ns)
        assert ns["triple"](4) == 12
    bad_tok_src = '# c\ndef triple(x):\n    """unterminated'
    assert sd.extract_completion_body_for_prompt_v80(hdr, bad_tok_src) == bad_tok_src

    # 3. B01/B02: Empty/partial expected_content_hashes & nested dict task rows rejected!
    man = sd.build_synthetic_dev_manifest_v80(n_cal=4, n_int=4, n_donor=2, n_val=2)
    mpath = tmp_path / "r4_dev.json"
    sd.export_dev_only_manifest_v80(
        cal_train=man["splits"]["cal_train"],
        internal_val=man["splits"]["internal_val_sel"] + man["splits"]["internal_val_diag"],
        donor_screen_val=man["splits"]["donor_screen_val"],
        functional_val=man["splits"]["functional_val"],
        wt2_train=man["splits"]["wt2_train"],
        wt2_val=man["splits"]["wt2_val"],
        output_path=mpath,
    )
    with pytest.raises(ValueError, match="non-empty"):
        sd.load_verified_dev_manifest_v80(mpath, strict_archived_hashes=False, expected_content_hashes={})
    with pytest.raises(ValueError, match="Unknown split"):
        sd.load_verified_dev_manifest_v80(
            mpath, strict_archived_hashes=False, expected_content_hashes={"bogus": "0" * 64}
        )
    m_partial = sd.load_verified_dev_manifest_v80(
        mpath, strict_archived_hashes=False, expected_content_hashes={"cal_train": man["content_hashes"]["cal_train"]}
    )
    assert m_partial["independently_authenticated"] is False
    m_complete = sd.load_verified_dev_manifest_v80(
        mpath, strict_archived_hashes=False, expected_content_hashes=man["content_hashes"]
    )
    assert m_complete["independently_authenticated"] is True
    # Nested dict containing task rows rejected
    doc_dict = json.loads(mpath.read_text(encoding="utf-8"))
    doc_dict["source_metadata"] = {"smuggled": {"0": {"task_id": 999, "code": "pass"}}}
    p_dict = tmp_path / "smug_dict.json"
    p_dict.write_text(json.dumps(doc_dict), encoding="utf-8")
    with pytest.raises(ValueError, match="Row-like"):
        sd.load_verified_dev_manifest_v80(p_dict, strict_archived_hashes=False)
    # Non-test live entrypoint rejects empty {} AND partial expected_content_hashes BEFORE model loading!
    cfg_live = sd.DiscoveryConfigV80(strict_dev_hash_check=True)
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        for bad_ch in ({}, {"cal_train": man["content_hashes"]["cal_train"]}):
            with pytest.raises(ValueError, match="COMPLETE"):
                sd.run_live_hf_discovery_v80(
                    dev_manifest_path=mpath, base_hf="b", coder_hf="c", recipient_hf="r",
                    cfg=cfg_live, expected_content_hashes=bad_ch, allow_cpu_for_unit_test=False,
                )

    # 4. B22: Production-scale 16x128 batch-8 & odd-batch GKD + 7-arm tensor contrasts: ZERO FakeCUDA traps!
    def _prod_gkd_workload(dev: torch.device, dtype: torch.dtype) -> None:
        g_ids = torch.zeros((16, 128), device=dev, dtype=torch.int64)
        g_cm = torch.ones((16, 128), device=dev, dtype=torch.float32)
        g_am = torch.ones((16, 128), device=dev, dtype=torch.int64)
        g_pd = torch.full(
            (16, 128, sd.NUM_BYTE_BUCKETS_V80), 1.0 / float(sd.NUM_BYTE_BUCKETS_V80), device=dev, dtype=dtype
        )
        g_idx = torch.arange(128, device=dev, dtype=torch.int64)
        g_pk = {"input_ids": g_ids, "completion_mask": g_cm, "attention_mask": g_am}
        sd.build_aligned_gkd_batches_v80(g_pk, g_pd, [], batch_size=8, flat_indices=(g_idx, g_idx))
        sd.build_aligned_gkd_batches_v80(g_pk, g_pd, [], batch_size=5, flat_indices=(g_idx, g_idx))
        sd.slice_completion_batches_tensor_v80(g_pk, batch_size=5)

    fc_prod = run_fakecuda_purity_audit_v80(_prod_gkd_workload, mv_elem_cap=16 * 128 * 320)
    assert fc_prod.passed is True, fc_prod

    # 5. B24: Vocab CUDAGraph cache — 1st call captures, 2nd call replays (0 extra dispatches!), LRU & guards
    sd.clear_vocab_cuda_graph_cache_v80()
    assert sd.get_vocab_cuda_graph_cache_stats_v80()["n_entries"] == 0
    with pytest.raises(ValueError, match="non-empty"):
        sd.replay_or_capture_vocab_graph_v80("e", (), (), lambda: ())
    with pytest.raises(ValueError, match="count mismatch"):
        vgc._validate_inputs_match((torch.zeros((2,)),), ())
    with pytest.raises(ValueError, match="mismatch"):
        vgc._validate_inputs_match((torch.zeros((2,)),), (torch.zeros((3,)),))

    # Nested capture guard + TRITON_INTERPRET guard on _can_capture_vocab_graph
    class _FakeCudaDev:
        type = "cuda"
        index = 0

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert vgc._can_capture_vocab_graph(_FakeCudaDev(), use_cuda_graph=True) is False  # type: ignore[arg-type]
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setenv("TRITON_INTERPRET", "1")
        assert vgc._can_capture_vocab_graph(_FakeCudaDev(), use_cuda_graph=True) is False  # type: ignore[arg-type]
        mp.delenv("TRITON_INTERPRET", raising=False)
        assert vgc._can_capture_vocab_graph(_FakeCudaDev(), use_cuda_graph=True) is True  # type: ignore[arg-type]

    replays = [0]

    class _MockVG:
        def replay(self) -> None:
            replays[0] += 1

    @contextlib.contextmanager
    def _mock_vg(_g: Any) -> Any:
        yield

    with monkeypatch.context() as mp:
        mp.setattr(vgc, "_can_capture_vocab_graph", lambda _d, *, use_cuda_graph: bool(use_cuda_graph))
        mp.setattr(torch.cuda, "current_stream", lambda _d=None: SimpleNamespace(cuda_stream=7))
        mp.setattr(torch.cuda, "CUDAGraph", _MockVG)
        mp.setattr(torch.cuda, "graph", _mock_vg)
        mp.setattr(torch.cuda, "synchronize", lambda *_a: None)

        # aggregate_chunked_byte_probs_v80 & compute_chunked_greedy_margin_stability_v80 captured replay + version bump
        h_v = torch.randn((3, 6))
        w_v = torch.randn((48, 6))
        b_v = torch.arange(48, dtype=torch.int64) % 256
        sd.aggregate_chunked_byte_probs_v80(h_v, w_v, b_v, vocab_chunk_size=16, use_triton=False, use_cuda_graph=True)
        r_before = replays[0]
        sd.aggregate_chunked_byte_probs_v80(h_v, w_v, b_v, vocab_chunk_size=16, use_triton=False, use_cuda_graph=True)
        assert replays[0] == r_before + 1 and sd.get_vocab_cuda_graph_cache_stats_v80()["n_entries"] == 1
        # Margin stability wrapper captured replay
        sd.compute_chunked_greedy_margin_stability_v80(
            h_v, h_v + 0.01, w_v, w_v, vocab_chunk_size=16, use_triton=False, use_cuda_graph=True
        )
        assert sd.get_vocab_cuda_graph_cache_stats_v80()["n_entries"] == 2
        # Byte-bounded LRU eviction & oversized entry bypass
        out_ov = sd.replay_or_capture_vocab_graph_v80(
            "oversize", (h_v,), (w_v,), lambda x: (x * 2.0,), max_cache_bytes=1
        )
        assert out_ov[0].shape == h_v.shape
        sd.clear_vocab_cuda_graph_cache_v80()
        sd.replay_or_capture_vocab_graph_v80("k1", (torch.ones((4,)),), (), lambda x: (x,), max_cache_bytes=48)
        sd.replay_or_capture_vocab_graph_v80("k2", (torch.ones((4,)),), (), lambda x: (x,), max_cache_bytes=48)
        assert sd.get_vocab_cuda_graph_cache_stats_v80()["n_entries"] == 1

        # B24 R5: Transposed weight view with IDENTICAL (data_ptr, _version, shape, dtype) MUST NOT collide!
        sd.clear_vocab_cuda_graph_cache_v80()
        torch.manual_seed(11)
        w_sq = torch.randn((4, 4))
        w_tr = w_sq.t()  # Same data_ptr, _version, shape=(4,4), different stride!
        assert w_sq.data_ptr() == w_tr.data_ptr() and w_sq.shape == w_tr.shape and w_sq.stride() != w_tr.stride()
        h_sq = torch.randn((2, 4))
        b_sq = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        p_sq_g, _ = sd.aggregate_chunked_byte_probs_v80(h_sq, w_sq, b_sq, vocab_chunk_size=2, use_triton=False)
        p_tr_g, _ = sd.aggregate_chunked_byte_probs_v80(h_sq, w_tr, b_sq, vocab_chunk_size=2, use_triton=False)
        p_tr_e, _ = sd.aggregate_chunked_byte_probs_v80(
            h_sq, w_tr, b_sq, vocab_chunk_size=2, use_triton=False, use_cuda_graph=False
        )
        assert torch.allclose(p_tr_g, p_tr_e, atol=1e-12) and not torch.allclose(p_sq_g, p_tr_g)
        m_sq_g = sd.compute_chunked_greedy_margin_stability_v80(
            h_sq, h_sq, w_sq, w_sq, vocab_chunk_size=2, use_triton=False
        )
        m_tr_g = sd.compute_chunked_greedy_margin_stability_v80(
            h_sq, h_sq, w_tr, w_tr, vocab_chunk_size=2, use_triton=False
        )
        m_tr_e = sd.compute_chunked_greedy_margin_stability_v80(
            h_sq, h_sq, w_tr, w_tr, vocab_chunk_size=2, use_triton=False, use_cuda_graph=False
        )
        assert torch.equal(m_tr_g["winner_ids"], m_tr_e["winner_ids"]) and m_sq_g["winner_ids"].shape == (2,)

        # B24 R5: Weakref finalizer auto-evicts cache on GC & stale pin_wrefs triggers clean re-capture!
        sd.clear_vocab_cuda_graph_cache_v80()
        w_ephem = torch.randn((4, 4))
        sd.replay_or_capture_vocab_graph_v80("gc_test", (h_sq,), (w_ephem,), lambda x: (x * 1.0,))
        assert sd.get_vocab_cuda_graph_cache_stats_v80()["n_entries"] == 1
        # Simulate stale identity on existing key (different tensor object with corrupted wref)
        only_key = next(iter(vgc._VOCAB_GRAPH_CACHE_V80.keys()))
        vgc._VOCAB_GRAPH_CACHE_V80[only_key]["pin_wrefs"] = (lambda: None,)  # type: ignore[assignment]
        sd.replay_or_capture_vocab_graph_v80("gc_test", (h_sq,), (w_ephem,), lambda x: (x * 1.0,))
        assert sd.get_vocab_cuda_graph_cache_stats_v80()["n_entries"] == 1
        del w_ephem
        gc.collect()
        assert sd.get_vocab_cuda_graph_cache_stats_v80()["n_entries"] == 0

        # B24 R5: run_source_stage_v80 clears vocab graph cache during source teardown!
        from chord_v80.skill_discovery import live_source_stage as lss

        tok_64 = sd.SyntheticByteTokenizerV80(vocab_size=64, offset=0)
        cfg_gc = sd.DiscoveryConfigV80(
            rank=2, input_subspace_dim=4, obstruction_ranks=(2, 4), n_train_steps=1, train_batch_size=2,
            eval_checkpoints=(0, 1), n_donor_traj_tasks=1, max_new_tokens=2, vocab_chunk_size=16,
            enable_gkd_extension=False, enable_dense_control=False, strict_dev_hash_check=False,
        )
        mon_st = SimpleNamespace(record_step=lambda *_a: None, samples=[], stop_and_fix_triggered=False)
        lss.run_source_stage_v80(
            loader=lambda mid, *, device, dtype, revision: (
                (_MockHFCausalLM(64, 8, 12, [False, False], seed=1 if mid == "b" else 2).to(device), tok_64)
            ),
            base_hf="b", coder_hf="c", revs={"base": "0" * 40, "coder": "0" * 40}, splits=man["splits"],
            cfg=cfg_gc, dev=torch.device("cpu"), load_dt=torch.float32, max_seq_len=12,
            max_census_gram_dim=16, monitor=mon_st,
            sandbox_eval_fn=lambda _h, _g, _t: (True, True, "def f(x):\n    return x\n"),
        )
        assert sd.get_vocab_cuda_graph_cache_stats_v80()["n_entries"] == 0
    sd.clear_vocab_cuda_graph_cache_v80()


def test_round6_flat_bulk_spectrum_exact_eigh_and_cli_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 6 (#1518/#1519/#1525): exact jacobi_eigh_f64 on flat-bulk spectra + 5400s / 2048 defaults & CLI."""
    # 1. Flat-bulk 72x72 displacement (lambda_1 / lambda_64 ~ 5x, matching Qwen2.5-Coder-1.5B - Qwen2.5-1.5B)
    s_flat = torch.linspace(1.0, 0.2, 72, dtype=torch.float64)
    w_zero = torch.zeros((72, 72), dtype=torch.float64)
    w_flat = torch.diag(s_flat)
    met_flat = sd.compute_matrix_spectrum_metrics_v80(w_zero, w_flat)
    assert bool(met_flat["eig_ok"].item())
    assert not bool(met_flat["spectrum_truncated"].item())
    assert not bool(met_flat["rank90_censored"].item())
    assert not bool(met_flat["rank95_censored"].item())
    s_sq = s_flat * s_flat
    cum = torch.cumsum(s_sq / s_sq.sum(), dim=0)
    exp_r90 = int(((cum < 0.90).sum() + 1).item())
    exp_r95 = int(((cum < 0.95).sum() + 1).item())
    assert int(met_flat["rank90"].item()) == exp_r90
    assert int(met_flat["rank95"].item()) == exp_r95

    # 2. fit_rank_r_protected_projection_v80: exact jacobi_eigh_f64 path (default 2048) AND top_k_eigh_f64 fallback
    torch.manual_seed(6)
    x_fb = torch.diag(torch.linspace(1.0, 0.2, 24, dtype=torch.float64))
    y_fb = x_fb[:, :8] * 0.5
    p_fb = torch.randn((24, 24), dtype=torch.float64) * 0.1
    fit_exact = sd.fit_rank_r_protected_projection_v80(
        x_fb, y_fb, p_fb, rank=4, input_subspace_dim=12, obstruction_ranks=(4, 8)
    )
    fit_topk = sd.fit_rank_r_protected_projection_v80(
        x_fb, y_fb, p_fb, rank=4, input_subspace_dim=12, exact_gram_dim_limit=2, obstruction_ranks=(4, 8)
    )
    assert bool(fit_exact["ok"].item()) and bool(fit_topk["ok"].item())
    assert float((fit_exact["w_full"] - fit_topk["w_full"]).abs().max().item()) < 1e-6

    # 3. Default 5400s wall budget + 2048 census dim + CLI flag wiring
    plan_def = sd.select_priority_shedding_plan_v80(
        2400.0, projected_gkd_sec=300.0, projected_dense_sec=300.0, projected_exploratory_sec=200.0
    )
    assert plan_def["admitted"] and plan_def["max_wall_sec"] == 5400.0
    parser = cli_mod.build_arg_parser_v80()
    a_def = parser.parse_args([])
    assert a_def.max_wall_sec == 5400.0 and a_def.max_census_gram_dim == 2048
    a_custom = parser.parse_args(["--max-wall-sec", "7200", "--max-census-gram-dim", "4096"])
    assert a_custom.max_wall_sec == 7200.0 and a_custom.max_census_gram_dim == 4096

    captured: dict[str, Any] = {}

    def _stub_live(**kw: Any) -> dict[str, Any]:
        captured.update(kw)
        return {"diagnosis": {"outcome": "stub"}, "total_wall_sec": 0.1}

    monkeypatch.setattr(cli_mod, "run_live_hf_discovery_v80", _stub_live)
    rc = cli_mod.main_v80(
        ["--live-hf", "--dev-manifest", "/tmp/m.json", "--max-wall-sec", "7200", "--max-census-gram-dim", "1536"]
    )
    assert rc == 0
    assert captured["cfg"].max_wall_sec == 7200.0 and captured["max_census_gram_dim"] == 1536


def test_round7_degenerate_projector_and_dual_gram_svd() -> None:
    """Round 7 (#1546/#1547): MGS2 orthonormal completion on degenerate projectors + exact dual-Gram SVD."""
    from chord_v80.numerics.purity_spy import run_fakecuda_purity_audit_v80
    from chord_v80.skill_discovery import functional_transport as ft

    torch.manual_seed(7)

    # 1. High-degeneracy projector completion (m=96, k=64, r_act=40 -> 56-fold lam=1 / 40-fold lam=0!)
    q_basis, q_act, _ = ft._mgs2_col_basis_f64(torch.randn((96, 64), dtype=torch.float64))
    assert bool(q_act.all().item())
    act_mask = torch.zeros((64,), dtype=torch.bool)
    act_mask[:40] = True
    u_in = q_basis.clone()
    u_in[:, 40:] = 0.0
    u_full, ok_c = ft._complete_orthonormal_columns_f64(u_in, act_mask)
    assert bool(ok_c.item())
    orth_err = float((u_full.T @ u_full - torch.eye(64, dtype=torch.float64)).norm().item())
    assert orth_err < 1e-12
    assert float((u_full[:, :40] - q_basis[:, :40]).norm().item()) < 1e-12

    # Adversarial axis-aligned + near-collinear + all-True / all-False / square m==k boundary cases
    u_ax = torch.eye(16, 12, dtype=torch.float64)
    u_ax[12, 0] = 1e-10
    act_ax = torch.tensor([True] * 8 + [False] * 4)
    u_ax_f, ok_ax = ft._complete_orthonormal_columns_f64(u_ax, act_ax)
    assert bool(ok_ax.item())
    assert float((u_ax_f.T @ u_ax_f - torch.eye(12, dtype=torch.float64)).norm().item()) < 1e-12
    u_all_t, ok_t = ft._complete_orthonormal_columns_f64(
        torch.eye(8, 8, dtype=torch.float64), torch.ones((8,), dtype=torch.bool)
    )
    assert bool(ok_t.item())
    assert float((u_all_t.T @ u_all_t - torch.eye(8, dtype=torch.float64)).norm().item()) < 1e-12
    u_all_f, ok_f = ft._complete_orthonormal_columns_f64(
        torch.zeros((8, 6), dtype=torch.float64), torch.zeros((6,), dtype=torch.bool)
    )
    assert bool(ok_f.item())
    assert float((u_all_f.T @ u_all_f - torch.eye(6, dtype=torch.float64)).norm().item()) < 1e-12
    u_sq, ok_sq = ft._complete_orthonormal_columns_f64(q_basis[:16, :16], torch.tensor([True] * 15 + [False]))
    assert bool(ok_sq.item())
    assert float((u_sq.T @ u_sq - torch.eye(16, dtype=torch.float64)).norm().item()) < 1e-12

    # End-to-end rank-deficient Procrustes (64 -> 32, rank 20 < 32 completes 12 inactive cols!)
    z_lat = torch.randn((48, 20), dtype=torch.float64)
    hb_lr = z_lat @ torch.randn((20, 64), dtype=torch.float64)
    hr_lr = z_lat @ torch.randn((20, 32), dtype=torch.float64)
    al_lr = sd.fit_uncontaminated_alignment_v80(hb_lr, hr_lr, method="procrustes")
    assert bool(al_lr["ok"].item()) and float(al_lr["orth_err"].item()) < 1e-12

    # 2. Exact Dual-Gram SVD in fit_rank_r_protected_projection_v80 (wide FFN d_in=80 > limit=48 >= n_tot=36)
    xc_w = torch.randn((20, 80), dtype=torch.float64) * torch.linspace(1.0, 0.25, 80, dtype=torch.float64)
    xp_w = torch.randn((16, 80), dtype=torch.float64) * torch.linspace(0.8, 0.2, 80, dtype=torch.float64)
    yc_w = xc_w[:, :12] @ torch.randn((12, 10), dtype=torch.float64)
    fit_primal = sd.fit_rank_r_protected_projection_v80(
        xc_w, yc_w, xp_w, rank=4, input_subspace_dim=16, exact_gram_dim_limit=128, obstruction_ranks=(4, 8)
    )
    fit_dual = sd.fit_rank_r_protected_projection_v80(
        xc_w, yc_w, xp_w, rank=4, input_subspace_dim=16, exact_gram_dim_limit=48, obstruction_ranks=(4, 8)
    )
    assert bool(fit_primal["ok"].item()) and bool(fit_dual["ok"].item())
    u_dual = fit_dual["u_sub"]
    assert float((u_dual.T @ u_dual - torch.eye(16, dtype=torch.float64)).norm().item()) < 1e-12
    assert float((fit_dual["w_full"] - fit_primal["w_full"]).abs().max().item()) < 1e-10
    assert abs(float(fit_dual["weighted_objective"].item()) - float(fit_primal["weighted_objective"].item())) < 1e-10

    # Dual-Gram edge cases: n_tot < k_sub (padded & completed!) and lambda_prose == 0.0
    fit_short = sd.fit_rank_r_protected_projection_v80(
        xc_w[:4, :48], yc_w[:4], xp_w[:4, :48], rank=4, input_subspace_dim=12,
        exact_gram_dim_limit=24, obstruction_ranks=(4, 8),
    )
    assert bool(fit_short["ok"].item())
    assert float((fit_short["u_sub"].T @ fit_short["u_sub"] - torch.eye(12, dtype=torch.float64)).norm().item()) < 1e-12
    fit_lam0_p = sd.fit_rank_r_protected_projection_v80(
        xc_w[:, :48], yc_w, xp_w[:, :48], rank=4, input_subspace_dim=12, lambda_prose=0.0,
        exact_gram_dim_limit=64, obstruction_ranks=(4, 8),
    )
    fit_lam0_d = sd.fit_rank_r_protected_projection_v80(
        xc_w[:, :48], yc_w, xp_w[:, :48], rank=4, input_subspace_dim=12, lambda_prose=0.0,
        exact_gram_dim_limit=40, obstruction_ranks=(4, 8),
    )
    assert bool(fit_lam0_p["ok"].item()) and bool(fit_lam0_d["ok"].item())
    assert float((fit_lam0_d["w_full"] - fit_lam0_p["w_full"]).abs().max().item()) < 1e-10

    # Round 8 B1 witness: 192x128 orthonormal input -> polar Newton-Schulz keeps orth_err < 1e-13!
    q_192, a_192, _ = ft._mgs2_col_basis_f64(torch.randn((192, 128), dtype=torch.float64))
    assert bool(a_192.all().item())
    act_192 = torch.arange(128) < 96
    u_192_in = q_192.clone()
    u_192_in[:, 96:] = 0.0
    u_192_f, ok_192 = ft._complete_orthonormal_columns_f64(u_192_in, act_192)
    assert bool(ok_192.item())
    assert float((u_192_f.T @ u_192_f - torch.eye(128, dtype=torch.float64)).norm().item()) < 1e-13

    # Round 8 B2 witness: 48x96 stacked input with singular values [1.0, 0.7, 9.99e-7, 1e-9] (k_sub=rank=4)
    u_b2, _a_u, _ = ft._mgs2_col_basis_f64(torch.randn((48, 4), dtype=torch.float64))
    v_b2, _a_v, _ = ft._mgs2_col_basis_f64(torch.randn((96, 4), dtype=torch.float64))
    s_b2 = torch.tensor([1.0, 0.7, 9.99e-7, 1e-9], dtype=torch.float64)
    x_b2 = (u_b2 * s_b2.unsqueeze(0)) @ v_b2.T
    xc_b2, xp_b2 = x_b2[:32], x_b2[32:]
    yc_b2 = u_b2[:32] @ torch.randn((4, 4), dtype=torch.float64)
    fit_b2_p = sd.fit_rank_r_protected_projection_v80(
        xc_b2, yc_b2, xp_b2, rank=4, input_subspace_dim=4, rho=1e-2,
        exact_gram_dim_limit=128, obstruction_ranks=(2, 4),
    )
    fit_b2_d = sd.fit_rank_r_protected_projection_v80(
        xc_b2, yc_b2, xp_b2, rank=4, input_subspace_dim=4, rho=1e-2,
        exact_gram_dim_limit=64, obstruction_ranks=(2, 4),
    )
    assert bool(fit_b2_p["ok"].item()) and bool(fit_b2_d["ok"].item())
    proj_d = fit_b2_d["u_sub"] @ fit_b2_d["u_sub"].T
    p3_true = v_b2[:, :3] @ v_b2[:, :3].T
    # Dual-Gram MGS2 recovers s_2 = 9.99e-7 cleanly (~2e-11 instead of dropping at 1e-6!)
    assert float((p3_true - proj_d @ p3_true).norm().item()) < 1e-9
    assert float((fit_b2_d["w_full"] - fit_b2_p["w_full"]).abs().max().item()) < 1e-7
    assert abs(float(fit_b2_d["weighted_objective"].item()) - float(fit_b2_p["weighted_objective"].item())) < 1e-12
    # Well-separated [1.0, 0.7, 1e-3, 1e-4]: dual and primal match to < 1e-10 on projector, w_full & objective
    x_b2w = (u_b2 * torch.tensor([1.0, 0.7, 1e-3, 1e-4], dtype=torch.float64).unsqueeze(0)) @ v_b2.T
    fit_w_p = sd.fit_rank_r_protected_projection_v80(
        x_b2w[:32], yc_b2, x_b2w[32:], rank=4, input_subspace_dim=4, rho=1e-2,
        exact_gram_dim_limit=128, obstruction_ranks=(2, 4),
    )
    fit_w_d = sd.fit_rank_r_protected_projection_v80(
        x_b2w[:32], yc_b2, x_b2w[32:], rank=4, input_subspace_dim=4, rho=1e-2,
        exact_gram_dim_limit=64, obstruction_ranks=(2, 4),
    )
    assert bool(fit_w_p["ok"].item()) and bool(fit_w_d["ok"].item())
    p4_true = v_b2 @ v_b2.T
    assert float((fit_w_d["u_sub"] @ fit_w_d["u_sub"].T - p4_true).norm().item()) < 1e-11
    assert float((fit_w_d["u_sub"] @ fit_w_d["u_sub"].T - fit_w_p["u_sub"] @ fit_w_p["u_sub"].T).norm().item()) < 1e-6
    assert float((fit_w_d["w_full"] - fit_w_p["w_full"]).abs().max().item()) < 1e-8
    assert abs(float(fit_w_d["weighted_objective"].item()) - float(fit_w_p["weighted_objective"].item())) < 1e-12

    # 3. 4-dtype FakeCUDA purity audit covering BOTH new Round 7 paths (0 traps!)
    def _r7_workload(dev: torch.device, dtype: torch.dtype) -> None:
        u_f = torch.randn((12, 6), device=dev, dtype=torch.float64)
        m_f = torch.arange(6, device=dev) < 3
        ft._complete_orthonormal_columns_f64(u_f, m_f)
        xc_f = torch.randn((4, 12), device=dev, dtype=dtype)
        yc_f = torch.randn((4, 4), device=dev, dtype=dtype)
        xp_f = torch.randn((4, 12), device=dev, dtype=dtype)
        sd.fit_rank_r_protected_projection_v80(
            xc_f, yc_f, xp_f, rank=2, input_subspace_dim=6, exact_gram_dim_limit=8, obstruction_ranks=(2, 4)
        )

    rep_r7 = run_fakecuda_purity_audit_v80(_r7_workload, mv_elem_cap=4096)
    assert rep_r7.passed, f"Round 7 FakeCUDA audit failed: {rep_r7.violations}"





