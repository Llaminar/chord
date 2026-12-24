# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit tests for ``chord_v80.hub`` (pure stdlib bridge + HF unwrapper)."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from chord_v80 import hub
from chord_v80.hub import (
    citations,
    derived_ledger,
    hf_unwrap,
    json_strict,
    lean_bridge,
    provenance,
    run_provenance,
    spec,
    specs_schema,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
LIVE_SPECS_PATH = REPO_ROOT / "benchmarks" / "v7_0_transport" / "_lean_certified_specs.json"


def test_json_strict_validators_and_atomic_write(tmp_path: Path) -> None:
    obj = {"b": 1, "a": [True, None, "ok", 2.5]}
    s = json_strict.dumps_strict_rfc8259(obj)
    assert json_strict.loads_strict_rfc8259(s) == obj
    assert json_strict.loads_strict_rfc8259(s.encode("utf-8")) == obj

    out_path = tmp_path / "sub" / "atomic.json"
    json_strict.atomic_write_text(out_path, s)
    assert out_path.read_text(encoding="utf-8") == s

    # Duplicate keys, NaN, Infinity, overflow float, wrong input type
    with pytest.raises(ValueError, match="Duplicate"):
        json_strict.loads_strict_rfc8259('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="Non-finite"):
        json_strict.loads_strict_rfc8259('{"a": NaN}')
    with pytest.raises(ValueError, match="Overflowed"):
        json_strict.loads_strict_rfc8259('{"a": 1e400}')
    with pytest.raises(TypeError):
        json_strict.loads_strict_rfc8259(123)  # type: ignore[arg-type]

    # Scalar / mapping validators
    assert json_strict.validate_int(5, "x", min_val=1, max_val=10) == 5
    with pytest.raises(ValueError):
        json_strict.validate_int(True, "x")
    with pytest.raises(ValueError):
        json_strict.validate_int(0, "x", min_val=1)
    with pytest.raises(ValueError):
        json_strict.validate_int(11, "x", max_val=10)

    assert json_strict.validate_bool(False, "b") is False
    with pytest.raises(ValueError):
        json_strict.validate_bool(0, "b")

    assert json_strict.validate_nonempty_str("ok", "s") == "ok"
    with pytest.raises(ValueError):
        json_strict.validate_nonempty_str("   ", "s")

    assert json_strict.validate_positive_timeout(2.5, "t") == 2.5
    with pytest.raises(ValueError):
        json_strict.validate_positive_timeout(True, "t")
    with pytest.raises(ValueError):
        json_strict.validate_positive_timeout(0.0, "t")

    assert json_strict.validate_int_list([1, 2], "l", min_val=0, exact_len=2) == [1, 2]
    with pytest.raises(ValueError):
        json_strict.validate_int_list("not_list", "l")
    with pytest.raises(ValueError):
        json_strict.validate_int_list([1], "l", exact_len=2)

    assert json_strict.validate_mapping({"a": 1}, "m", non_empty=True) == {"a": 1}
    with pytest.raises(ValueError):
        json_strict.validate_mapping([], "m")
    with pytest.raises(ValueError):
        json_strict.validate_mapping({}, "m", non_empty=True)

    # Strict equality
    assert json_strict.strict_equal({"a": [1, 2.0, True]}, {"a": [1, 2.0, True]})
    assert not json_strict.strict_equal(1, True)
    assert not json_strict.strict_equal(1, 1.0)
    assert not json_strict.strict_equal(float("nan"), float("nan"))


def test_specs_schema_live_and_failure_branches(tmp_path: Path) -> None:
    live = specs_schema.load_lean_certified_specs(LIVE_SPECS_PATH)
    assert live["schema_version"] == lean_bridge.SCHEMA_VERSION_V80
    assert "hub_specs" in live and "ooc_ledgers" in live and "adaptive_retrieval_specs" in live

    # Missing file
    with pytest.raises(FileNotFoundError):
        specs_schema.load_lean_certified_specs(tmp_path / "missing.json")

    # Mutate schema to exercise validation error paths
    bad_prov = copy.deepcopy(live)
    bad_prov["provenance_traces_verified"] = False
    with pytest.raises(ValueError, match="provenance_traces_verified"):
        specs_schema.validate_specs_schema(bad_prov)

    bad_hub = copy.deepcopy(live)
    bad_hub["hub_specs"] = {}
    with pytest.raises(ValueError):
        specs_schema.validate_specs_schema(bad_hub)

    bad_ooc = copy.deepcopy(live)
    bad_ooc["ooc_ledgers"]["capacities"] = {}
    with pytest.raises(ValueError):
        specs_schema.validate_specs_schema(bad_ooc)

    bad_ar = copy.deepcopy(live)
    bad_ar["adaptive_retrieval_specs"] = {}
    with pytest.raises(ValueError):
        specs_schema.validate_specs_schema(bad_ar)

    # Hub entry validation errors (bad op kind / bad tails / bad ops_length)
    first_hub_key = next(iter(live["hub_specs"]["canonical"]))
    bad_entry = copy.deepcopy(live["hub_specs"]["canonical"][first_hub_key])
    bad_entry["ops"] = [{"kind": "bogus"}]
    bad_entry["ops_length"] = 1
    with pytest.raises(ValueError, match="unknown"):
        specs_schema.validate_hub_entry_schema(bad_entry, first_hub_key)


def test_pareto_hub_spec_evaluator_all_ablations_and_errors() -> None:
    live = specs_schema.load_lean_certified_specs(LIVE_SPECS_PATH)
    first_key = next(iter(live["hub_specs"]["canonical"]))
    entry = live["hub_specs"]["canonical"][first_key]

    # Baseline matches certified Lean spec!
    base = spec.evaluate_pareto_hub_spec_v80(entry)
    assert base["ready"] is True and base["ranks_ok"] is True

    # Exercise every supported ablation branch
    for abl in (
        "none",
        "no_retrieval",
        "dense_attn",
        "rank1",
        "tied_vocab",
        "dense_ffn",
        "adamw",
    ):
        res = spec.evaluate_pareto_hub_spec_v80(entry, ablation=abl)
        assert isinstance(res["ready"], bool)

    with pytest.raises(ValueError):
        spec.evaluate_pareto_hub_spec_v80(entry, ablation="unknown_ablation")

    # Malformed op kind / table entry fails closed
    bad_op = copy.deepcopy(entry)
    bad_op["ops"] = [{"kind": "bogus"}]
    with pytest.raises(ValueError):
        spec.evaluate_pareto_hub_spec_v80(bad_op)

    bad_tbl = copy.deepcopy(entry)
    bad_tbl["tables"] = [{"bad": 1}]
    with pytest.raises(ValueError):
        spec.evaluate_pareto_hub_spec_v80(bad_tbl)


def test_citations_decorator_ast_extractor_and_verifier(tmp_path: Path) -> None:
    @citations.lean_theorem("Chord.Test.thm_a", "Chord.Test.thm_b")
    @citations.lean_theorem("Chord.Test.thm_b")
    def _dummy() -> int:
        return 1

    assert _dummy.__lean_theorems__ == ("Chord.Test.thm_b", "Chord.Test.thm_a")  # type: ignore[attr-defined]
    reg = citations.get_registered_lean_theorems()
    assert any(b.qualname.endswith("_dummy") for b in reg)

    with pytest.raises(ValueError):
        citations.lean_theorem()
    with pytest.raises(ValueError):
        citations.lean_theorem("not_qualified")
    with pytest.raises(ValueError):
        citations.lean_theorem(123)  # type: ignore[arg-type]

    # Static AST extraction: direct import, aliased module import, __lean_theorems__, and dynamic reject
    src_ok = "\n".join(
        [
            "import chord_v80.hub.citations as lb",
            "from chord_v80.hub import lean_theorem as lt",
            "@lb.lean_theorem('Chord.A.thm1')",
            "@lt('Chord.A.thm2')",
            "def f():",
            "    return 1",
            "__lean_theorems__ = ('Chord.A.thm3',)",
        ]
    )
    rows = citations.extract_static_lean_citations_from_source(src_ok, filename="demo.py")
    cited = {r["theorem"] for r in rows}
    assert cited == {"Chord.A.thm1", "Chord.A.thm2", "Chord.A.thm3"}

    p_ok = tmp_path / "demo.py"
    p_ok.write_text(src_ok, encoding="utf-8")
    assert len(citations.extract_static_lean_citations(p_ok)) == 3

    # Dynamic non-literal citation raises ValueError
    src_bad = "from chord_v80.hub import lean_theorem\nX = 'Chord.A.t'\n@lean_theorem(X)\ndef g(): pass\n"
    with pytest.raises(ValueError):
        citations.extract_static_lean_citations_from_source(src_bad, filename="bad.py")

    # Verify theorem citations against declared_theorems table
    ok_all, missing_all = citations.verify_theorem_citations(
        rows, ["Chord.A.thm1", "Chord.A.thm2", "Chord.A.thm3"]
    )
    assert ok_all is True and missing_all == []
    ok_miss, missing_some = citations.verify_theorem_citations(rows, ["Chord.A.thm1"])
    assert ok_miss is False and set(missing_some) == {"Chord.A.thm2", "Chord.A.thm3"}


def test_provenance_hashing_comments_and_validation(tmp_path: Path) -> None:
    # File hash, containment, and Lake/Lean hash helpers
    (tmp_path / "Chord").mkdir()
    f = tmp_path / "Chord" / "Alpha.lean"
    f.write_bytes(b"hello\r\nworld\n")
    assert provenance.sha256_file(f) == hashlib.sha256(b"hello\r\nworld\n").hexdigest()
    assert len(provenance.lake_hash_bytes(b"abc")) == 16
    assert provenance.lake_hash_text(b"a\r\nb\n") == provenance.lake_hash_text(b"a\nb\n")
    assert isinstance(provenance.lean_mix_hash(11, 22), int)
    assert isinstance(provenance.lean_hash_str(b"hello"), int)

    assert provenance.resolve_contained_path(tmp_path, "Chord/Alpha.lean") == f.resolve()
    with pytest.raises(ValueError):
        provenance.resolve_contained_path(tmp_path, "../escape.txt")
    with pytest.raises(ValueError):
        provenance.resolve_contained_path(tmp_path, "/etc/passwd")
    with pytest.raises(ValueError):
        provenance.resolve_contained_path(tmp_path, "other.txt")

    # Lean comment stripping + import extraction
    lean_src = (
        "/- outer /- nested import Chord.Fake -/ -/\n"
        "-- import Chord.AlsoFake\n"
        "import Chord.RealOne\n"
        "import Chord.RealTwo -- trailing\n"
    )
    lean_p = tmp_path / "Root.lean"
    lean_p.write_text(lean_src, encoding="utf-8")
    assert provenance.extract_direct_chord_imports(lean_p) == {"Chord.RealOne", "Chord.RealTwo"}

    # Trace compiler flag tamper detection (trustLevel, -t1, -Ddebug.byAsSorry=true)
    base_opts = [
        ["-DwarningAsError=true", "h1"],
        ["-Ddebug.skipKernelTC=false", "h2"],
        ["-Ddebug.proofAsSorry=false", "h3"],
    ]
    with pytest.raises(ValueError, match="byAsSorry"):
        provenance._validate_trace_compiler_flags(
            [["Module.leanArgs: #[--trust=0, -Ddebug.byAsSorry=true]", "h"], ["options", base_opts]],
            "Chord.A",
            tmp_path / "A.trace",
        )
    with pytest.raises(ValueError, match="short trust"):
        provenance._validate_trace_compiler_flags(
            [["Module.leanArgs: #[--trust=0, -t1]", "h"], ["options", base_opts]],
            "Chord.A",
            tmp_path / "A.trace",
        )
    with pytest.raises(ValueError, match="trust"):
        provenance._validate_trace_compiler_flags(
            [["Module.leanArgs: #[--trust=0, --trust=2]", "h"], ["options", base_opts]],
            "Chord.A",
            tmp_path / "A.trace",
        )
    with pytest.raises(ValueError, match="Soundness-weakening Lean option"):
        provenance._validate_trace_compiler_flags(
            [
                ["Module.leanArgs: #[--trust=0]", "h"],
                ["options", [*base_opts, ["-Ddebug.byAsSorry=true", "h4"]]],
            ],
            "Chord.A",
            tmp_path / "A.trace",
        )
    # Valid flags pass
    provenance._validate_trace_compiler_flags(
        [["Module.leanArgs: #[--trust=0]", "h"], ["options", base_opts]],
        "Chord.A",
        tmp_path / "A.trace",
    )

    # Synthetic trace rejection
    with pytest.raises(ValueError):
        provenance.require_nonsynthetic_trace({"synthetic": True}, tmp_path / "A.trace")

    # Live repo source hash verification passes against live specs!
    live_specs = specs_schema.load_lean_certified_specs(LIVE_SPECS_PATH)
    src_report = provenance.verify_lean_source_hashes(live_specs, repo_root=REPO_ROOT)
    assert src_report["mismatches"] == 0 and src_report["verified_files"] >= 40


def test_lean_bridge_oracle_mocked_and_export(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert lean_bridge.DEFAULT_SPECS_PATH.is_file()

    # Mock lake executable discovery + oracle call
    monkeypatch.setattr(lean_bridge, "find_lake_executable", lambda: "/usr/bin/fake-lake")
    monkeypatch.setattr(lean_bridge, "_is_prebuilt_bin_provenance_fresh", lambda exe, root: False)

    # Export specs bytes (returns validated live specs bytes)
    live_bytes = LIVE_SPECS_PATH.read_bytes()

    def _fake_export(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(returncode=0, stdout=live_bytes, stderr=b"")

    monkeypatch.setattr(subprocess, "run", _fake_export)
    assert lean_bridge.export_lean_specs_bytes(repo_root=REPO_ROOT) == live_bytes

    # Oracle single request success
    def _fake_oracle_ok(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        payload = {
            "schema_version": lean_bridge.ORACLE_SCHEMA_VERSION_V80,
            "ok": True,
            "op": "ping",
            "case_count": 1,
            "results": [{"val": 42}],
        }
        return SimpleNamespace(returncode=0, stdout=json.dumps(payload).encode("utf-8"), stderr=b"")

    monkeypatch.setattr(subprocess, "run", _fake_oracle_ok)
    resp = lean_bridge.call_lean_oracle("ping", [{"x": 1}], repo_root=REPO_ROOT)
    assert resp["results"][0]["val"] == 42
    resp_map = lean_bridge.call_lean_oracle("ping", {"cases": [{"x": 1}]}, repo_root=REPO_ROOT)
    assert resp_map["case_count"] == 1

    # Oracle multi request success
    def _fake_oracle_multi(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        payload = {
            "schema_version": lean_bridge.ORACLE_SCHEMA_VERSION_V80,
            "ok": True,
            "responses": [
                {"op": "a", "case_count": 1, "results": [{"i": 1}]},
                {"op": "b", "case_count": 1, "results": [{"i": 2}]},
            ],
        }
        return SimpleNamespace(returncode=0, stdout=json.dumps(payload).encode("utf-8"), stderr=b"")

    monkeypatch.setattr(subprocess, "run", _fake_oracle_multi)
    multi = lean_bridge.call_lean_oracle_multi(
        [{"op": "a", "cases": [{}]}, {"op": "b", "cases": [{}]}], repo_root=REPO_ROOT
    )
    assert [m["results"][0]["i"] for m in multi] == [1, 2]

    # Oracle non-zero returncode fails closed
    def _fake_fail(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(returncode=1, stdout=b"", stderr=b"boom")

    monkeypatch.setattr(subprocess, "run", _fake_fail)
    with pytest.raises(RuntimeError):
        lean_bridge.call_lean_oracle("ping", [{"x": 1}], repo_root=REPO_ROOT)

    # Missing lake executable fails closed
    monkeypatch.setattr(lean_bridge, "find_lake_executable", lambda: None)
    with pytest.raises(FileNotFoundError):
        lean_bridge.export_lean_specs_bytes(repo_root=REPO_ROOT)


def test_hf_unwrap_causallm_vlm_and_dtype_selection() -> None:
    class _CausalLM(nn.Module):
        def __init__(self, tied: bool = False) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=8, vocab_size=16)
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(16, 8)
            self.model.layers = nn.ModuleList([nn.Linear(8, 8)])
            self.model.norm = nn.LayerNorm(8)
            self.lm_head = nn.Linear(8, 16, bias=False)
            if tied:
                self.lm_head.weight = self.model.embed_tokens.weight

    cm = _CausalLM(tied=True)
    assert hf_unwrap.get_text_config_v80(cm) is cm.config
    uw = hf_unwrap.unwrap_text_backbone_v80(cm)
    assert uw.embed_tokens is cm.model.embed_tokens
    assert uw.lm_head is cm.lm_head
    assert uw.final_norm is cm.model.norm
    assert len(uw.decoder_layers) == 1
    assert uw.is_vlm_wrapped is False and uw.is_tied_embeddings is True

    # VLM variant 1: model.language_model.model
    class _VLM1(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=8))
            self.language_model = _CausalLM()
            self.lm_head = self.language_model.lm_head

    vlm1 = _VLM1()
    assert hf_unwrap.get_text_config_v80(vlm1.config) is vlm1.config.text_config
    uw1 = hf_unwrap.unwrap_text_backbone_v80(vlm1)
    assert uw1.is_vlm_wrapped is True and uw1.is_tied_embeddings is False

    # VLM variant 2: model.model.language_model
    class _VLM2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = _CausalLM()
            self.lm_head = self.model.language_model.lm_head

    uw2 = hf_unwrap.unwrap_text_backbone_v80(_VLM2())
    assert uw2.is_vlm_wrapped is True

    # Direct backbone with get_input_embeddings / get_output_embeddings fallback
    class _Direct(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(8, 8)])
            self.norm = nn.LayerNorm(8)
            self._emb = nn.Embedding(16, 8)
            self._head = nn.Linear(8, 16, bias=False)

        def get_input_embeddings(self) -> nn.Module:
            return self._emb

        def get_output_embeddings(self) -> nn.Module:
            return self._head

    uw_dir = hf_unwrap.unwrap_text_backbone_v80(_Direct())
    assert uw_dir.embed_tokens is uw_dir.root_model._emb

    # Missing layers / empty layers / missing norm / missing embed / missing lm_head fail closed
    with pytest.raises(ValueError):
        hf_unwrap.unwrap_text_backbone_v80(nn.Linear(4, 4))

    class _EmptyLayers(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList()

    with pytest.raises(ValueError, match="non-empty"):
        hf_unwrap.unwrap_text_backbone_v80(_EmptyLayers())

    class _NoNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 4)])

    with pytest.raises(ValueError, match="norm"):
        hf_unwrap.unwrap_text_backbone_v80(_NoNorm())

    class _NoEmbed(_NoNorm):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(4)

    with pytest.raises(ValueError, match="input embeddings"):
        hf_unwrap.unwrap_text_backbone_v80(_NoEmbed())

    class _NoHead(_NoEmbed):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(8, 4)

    with pytest.raises(ValueError, match="lm_head"):
        hf_unwrap.unwrap_text_backbone_v80(_NoHead())

    # Runtime dtype selection (CPU, explicit, Turing sm_75 T4 -> fp16, Ada sm_89 L4 -> bf16)
    assert hf_unwrap.select_runtime_dtype_v80("cpu") == torch.float32
    assert hf_unwrap.select_runtime_dtype_v80("cpu", requested="bf16") == torch.bfloat16
    assert hf_unwrap.select_runtime_dtype_v80("cpu", requested="fp16") == torch.float16
    assert hf_unwrap.select_runtime_dtype_v80("cpu", requested="fp32") == torch.float32
    assert hf_unwrap.select_runtime_dtype_v80("cpu", requested="fp64") == torch.float64
    assert hf_unwrap.select_runtime_dtype_v80("cuda:0", compute_capability=(7, 5)) == torch.float16
    assert hf_unwrap.select_runtime_dtype_v80("cuda:0", compute_capability=(8, 9)) == torch.bfloat16
    with pytest.raises(ValueError):
        hf_unwrap.select_runtime_dtype_v80("cpu", requested="int8")


def test_thin_facade_is_pure_stdlib_without_torch() -> None:
    code = (
        "import sys; "
        "from benchmarks.v7_0_transport import lean_bridge_v80; "
        "assert 'torch' not in sys.modules; "
        "assert 'numpy' not in sys.modules; "
        "specs = lean_bridge_v80.load_lean_certified_specs(); "
        "assert len(specs['hub_specs']['canonical']) >= 1; "
        "print('PURE_STDLIB_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-Werror", "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PURE_STDLIB_OK" in proc.stdout
    assert "load_lean_certified_specs" in hub.__all__


def test_citations_alias_chains_meta_and_error_branches() -> None:
    # Duplicate theorem inside single decorator rejected
    with pytest.raises(ValueError, match="Duplicate"):
        citations.lean_theorem("Chord.A.t1", "Chord.A.t1")

    # Non-string source rejected
    with pytest.raises(TypeError):
        citations.extract_static_lean_citations_from_source(123)  # type: ignore[arg-type]

    # Exercise all aliasing paths: wildcard import, module import, assigned aliases, AnnAssign, fq string refs
    src = "\n".join(
        [
            "from chord_v80.hub.citations import *",
            "import chord_v80.hub.lean_bridge as lb_mod",
            "import os",
            "m_alias = lb_mod",
            "d_alias: object = lean_theorem",
            "d_from_mod = m_alias.lean_theorem",
            "other_attr = obj.sub.attr",
            "x_call = make_fn()",
            "arr[0] = lean_theorem",
            "@plain_decorator",
            "@(get_dec())('ignored')",
            "@other_mod.other_dec('ignored')",
            "@m_alias.d_alias('Chord.X.thm_mod_alias')",
            "@d_from_mod('Chord.X.thm_direct')",
            "def fn():",
            "    s = 'See Chord.V80.MinimaxVocab.MV29 for details'",
            "    return s",
            "__lean_theorems__: tuple[str, ...] = ('Chord.X.thm_ann',)",
        ]
    )
    rows = citations.extract_static_lean_citations_from_source(src, include_fq_string_refs=True)
    theorems = {r["theorem"] for r in rows}
    assert {
        "Chord.X.thm_mod_alias",
        "Chord.X.thm_direct",
        "Chord.X.thm_ann",
        "Chord.V80.MinimaxVocab.MV29",
    }.issubset(theorems)

    # Keyword args, empty args, non-tuple __lean_theorems__, non-str element rejected
    with pytest.raises(ValueError, match="keyword"):
        citations.extract_static_lean_citations_from_source("@lean_theorem(x='Chord.A.t')\ndef f(): pass\n")
    with pytest.raises(ValueError, match=">= 1"):
        citations.extract_static_lean_citations_from_source("@lean_theorem()\ndef f(): pass\n")
    with pytest.raises(ValueError, match="static tuple/list"):
        citations.extract_static_lean_citations_from_source("__lean_theorems__ = 'Chord.A.t'\n")
    with pytest.raises(ValueError, match="static string literals"):
        citations.extract_static_lean_citations_from_source("__lean_theorems__ = (123,)\n")


def test_spec_and_specs_schema_error_branches(tmp_path: Path) -> None:
    live = specs_schema.load_lean_certified_specs(LIVE_SPECS_PATH)
    entry = copy.deepcopy(live["hub_specs"]["canonical"][next(iter(live["hub_specs"]["canonical"]))])

    # Non-monotonic tail ranks fail ranks_ok
    bad_ranks = copy.deepcopy(entry)
    bad_ranks["tails"] = [[10, 4], [10, 8]]
    assert spec.evaluate_pareto_hub_spec_v80(bad_ranks)["ranks_ok"] is False

    # Invalid tails / ablation / ops / tables types in evaluate_pareto_hub_spec_v80
    for mut in (
        {"tails": "bad"},
        {"ablation": 123},
        {"ops": "bad"},
        {"ops": [{"kind": "delta", "p": 1, "heads": 1, "dk": 1, "dv": 1}, "bad"]},
        {"tables": "bad"},
    ):
        m = copy.deepcopy(entry)
        m.update(mut)
        with pytest.raises(ValueError):
            spec.evaluate_pareto_hub_spec_v80(m)

    # Non-readKV / unknown op / bad tails / bad ops_length / bad tables in validate_hub_entry_schema
    for mut in (
        {"tails": "bad"},
        {"ops": []},
        {"tables": "bad"},
    ):
        m = copy.deepcopy(entry)
        m.update(mut)
        with pytest.raises(ValueError):
            specs_schema.validate_hub_entry_schema(m, "test_hub")

    # validate_specs_schema error branches
    for mut_fn in (
        lambda d: d["chord_modules"].append("Z.Extra"),
        lambda d: d.__setitem__("chord_modules", list(reversed(d["chord_modules"]))),
        lambda d: d["chord_file_sha256"].__setitem__("bad/file.lean", "a" * 64),
        lambda d: d["chord_file_sha256"].__setitem__("Chord.lean", "NOT_HEX"),
        lambda d: d.__setitem__("declared_theorems", []),
        lambda d: d.__setitem__("declared_theorems", ["Z.b", "A.a"]),
        lambda d: d["hub_specs"]["canonical_ops_witness"].__setitem__("canonical_tiers4", [[1, 2]]),
        lambda d: d["adaptive_retrieval_specs"]["canonical_constants"].pop("page_size", None),
        lambda d: d["adaptive_retrieval_specs"].__setitem__("quota_reference_vectors", []),
        lambda d: d["adaptive_retrieval_specs"].__setitem__("split_cap_reference_vectors", []),
        lambda d: d["adaptive_retrieval_specs"].__setitem__("layout_reference_vectors", []),
        lambda d: d["dense_to_hybrid_iter2_ledgers"]["seven_arch_bundle_dhi14"].__setitem__(
            "all_ready_verified", False
        ),
        lambda d: d["dense_to_hybrid_iter2_ledgers"]["seven_arch_bundle_dhi14"].__setitem__(
            "qwen25_bridge_verified", False
        ),
        lambda d: d["dense_to_hybrid_iter2_ledgers"]["seven_arch_bundle_dhi14"].__setitem__(
            "seven_architectures", ["hubQwen2505B"]
        ),
        lambda d: d["vocab_allocation_sparse_ledgers"]["seven_arch_bundle_vas07"].__setitem__(
            "all_ready_verified", False
        ),
        lambda d: d["vocab_allocation_sparse_ledgers"]["seven_arch_bundle_vas07"].__setitem__(
            "qwen35_bridge_verified", False
        ),
        lambda d: d["vocab_allocation_sparse_ledgers"]["seven_arch_bundle_vas07"].__setitem__(
            "seven_architectures", ["hubQwen3508B"]
        ),
        lambda d: d["derived_ledger_executable_hub_ledgers"]["dl01_seven_spec_ledgers"].pop("ablateAdamW", None),
        lambda d: d["derived_ledger_executable_hub_ledgers"]["iso_storage_reinvestment"].__setitem__(
            "reinvested_ready", False
        ),
        lambda d: d["derived_ledger_executable_hub_ledgers"]["iso_storage_reinvestment"].__setitem__(
            "reinvested_tails", [[1, 2]]
        ),
        lambda d: d["derived_ledger_executable_hub_ledgers"]["executable_hub_witnesses"].__setitem__(
            "core_theorems_verified", False
        ),
        lambda d: d["derived_ledger_executable_hub_ledgers"]["executable_hub_witnesses"].__setitem__(
            "all_59_theorems_verified", False
        ),
        lambda d: d["derived_ledger_executable_hub_ledgers"]["executable_hub_witnesses"]["tiny_spec"].__setitem__(
            "ready", False
        ),
        lambda d: d["derived_ledger_executable_hub_ledgers"]["derived_ledger_kernel_reference"][
            "probe_main_seven_arch"
        ].pop("hubQwen2505B", None),
        lambda d: d["dense_attention_bridge_ledgers"]["accounting_seven_arch_table"].pop("hubQwen2505B", None),
        lambda d: d["dense_attention_bridge_ledgers"]["family_axes_seven_arch_table"].pop("hubQwen2505B", None),
        lambda d: d["dense_attention_bridge_ledgers"]["bridge_exact_constants"].__setitem__(
            "all_81_theorems_verified", False
        ),
        lambda d: d["dense_attention_bridge_ledgers"]["bridge_exact_constants"].__setitem__(
            "seven_architectures", ["hubQwen2505B"]
        ),
        lambda d: d["bridge_tail_tightening_ledgers"]["seven_arch_tail_bytes_table"].pop("hubQwen2505B", None),
        lambda d: d["bridge_tail_tightening_ledgers"]["tail_exact_constants"].__setitem__(
            "all_54_theorems_verified", False
        ),
        lambda d: d["bridge_tail_tightening_ledgers"]["tail_exact_constants"].__setitem__(
            "seven_architectures", ["hubQwen2505B"]
        ),
        lambda d: d["decode_regime_optimization_ledgers"]["seven_arch_decode_table"].pop("hubQwen2505B", None),
        lambda d: d["decode_regime_optimization_ledgers"]["decode_exact_constants"].__setitem__(
            "all_149_theorems_verified", False
        ),
        lambda d: d["decode_regime_optimization_ledgers"]["decode_exact_constants"].__setitem__(
            "seven_architectures", ["hubQwen2505B"]
        ),
        lambda d: d["prompt_subcircuit_mtp_ledgers"]["six_tariff_thresholds_and_speeds"].pop("seven_dense", None),
        lambda d: d["prompt_subcircuit_mtp_ledgers"]["prompt_subcircuit_exact_constants"].__setitem__(
            "all_95_theorems_verified", False
        ),
        lambda d: d["native_mtp_kernel_ledgers"]["boundary_witnesses"].pop("clear_bytes_15_to_16", None),
        lambda d: d["native_mtp_kernel_ledgers"]["native_mtp_tariffs"].__setitem__("qwen25_7b_native_bytes", 0),
        lambda d: d["native_mtp_kernel_ledgers"]["native_mtp_exact_constants"].__setitem__(
            "all_75_theorems_verified", False
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["zero_shot_dense_to_moe_m65_spec"].__setitem__(
            "w8_qmax", 126
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["zero_shot_dense_to_moe_m65_spec"].pop(
            "bitplane_radix", None
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["zero_shot_dense_to_moe_m65_spec"].__setitem__(
            "master_theorem", "Chord.V80.ZeroShotDenseToMoEKLD.wrong"
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"].__setitem__("adaptive_work_ledger", []),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["wide_cell_variance_cert_m63_spec"].__setitem__(
            "k1_capacity_ledger_b4", []
        ),
        lambda d: d["declared_theorems"].remove("Chord.V80.ZeroShotDenseToMoEKLD.sevenBitPlaneCertified"),
        lambda d: d["declared_definitions"].remove("Chord.V80.ZeroShotDenseToMoEKLD.policyTuple65"),
        lambda d: d["declared_definitions"].remove("Chord.V80.RoPEEnvelopeAndTiltCert.policyTuple64"),
        lambda d: (
            d["chord_modules"].remove("Chord.ZeroShotDenseToMoEKLDV80"),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: (
            d["chord_modules"].remove("Chord.ZeroShotDenseToMoEKLDV80"),
            d["chord_file_sha256"].pop("Chord/ZeroShotDenseToMoEKLDV80.lean", None),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["horizon_parity_m66_spec"].__setitem__(
            "frontier_1m_slots", 127
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["horizon_parity_m66_spec"].pop(
            "roots_1m_bound", None
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["horizon_parity_m66_spec"].__setitem__(
            "extra_unexpected_key", 1
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["horizon_parity_m66_spec"].__setitem__(
            "master_theorem", "Chord.V80.HorizonParity.wrong"
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["rule6_optimal_head_budget_spec"].__setitem__(
            "fleet_53_to_66_master_theorems_verified", False
        ),
        lambda d: d["declared_theorems"].remove("Chord.V80.HorizonParity.clippedMinimax66"),
        lambda d: d["declared_definitions"].remove("Chord.V80.HorizonParity.policyTuple66"),
        lambda d: (
            d["chord_modules"].remove("Chord.HorizonParityAndEnvelopeCertV80"),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: (
            d["chord_modules"].remove("Chord.HorizonParityAndEnvelopeCertV80"),
            d["chord_file_sha256"].pop("Chord/HorizonParityAndEnvelopeCertV80.lean", None),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["rope_phase_invariant_m67_spec"].__setitem__(
            "pair_width_and_chord_coeff", 3
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["rope_phase_invariant_m67_spec"].pop(
            "chord_crossover_den", None
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["rope_phase_invariant_m67_spec"].__setitem__(
            "extra_unexpected_key", 1
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["rope_phase_invariant_m67_spec"].__setitem__(
            "master_theorem", "Chord.V80.RoPEPhaseInvariantRetrieval.wrong"
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["rule6_optimal_head_budget_spec"].__setitem__(
            "fleet_53_to_67_master_theorems_verified", False
        ),
        lambda d: d["declared_theorems"].remove("Chord.V80.RoPEPhaseInvariantRetrieval.U67_sound"),
        lambda d: d["declared_definitions"].remove("Chord.V80.RoPEPhaseInvariantRetrieval.policyTuple67"),
        lambda d: (
            d["chord_modules"].remove("Chord.RoPEPhaseInvariantRetrievalV80"),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: (
            d["chord_modules"].remove("Chord.RoPEPhaseInvariantRetrievalV80"),
            d["chord_file_sha256"].pop("Chord/RoPEPhaseInvariantRetrievalV80.lean", None),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["retrieval_budget_tail_m68_spec"].__setitem__(
            "sharp_b_64", 63
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["retrieval_budget_tail_m68_spec"].pop(
            "prec_hi_bits", None
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["retrieval_budget_tail_m68_spec"].__setitem__(
            "extra_unexpected_key", 1
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["retrieval_budget_tail_m68_spec"].__setitem__(
            "master_theorem", "Chord.V80.RetrievalBudgetAndTailCert.wrong"
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["rule6_optimal_head_budget_spec"].__setitem__(
            "fleet_53_to_68_master_theorems_verified", False
        ),
        lambda d: d["declared_theorems"].remove("Chord.V80.RetrievalBudgetAndTailCert.Fits.tvExact"),
        lambda d: d["declared_theorems"].remove("Chord.V80.Clos3BB.sevenClos3Bridge"),
        lambda d: d["declared_theorems"].remove("Chord.V80.HadamardQuantAndResidentMegakernel.hubLowered53"),
        lambda d: d["declared_definitions"].remove("Chord.V80.RetrievalBudgetAndTailCert.policyTuple68"),
        lambda d: (
            d["chord_modules"].remove("Chord.RetrievalBudgetAndTailCertV80"),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: (
            d["chord_modules"].remove("Chord.RetrievalBudgetAndTailCertV80"),
            d["chord_file_sha256"].pop("Chord/RetrievalBudgetAndTailCertV80.lean", None),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["universal_hub_calibration_m69_spec"].__setitem__(
            "certified_family_count", 7
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["universal_hub_calibration_m69_spec"].pop(
            "hoeffding_mgf_denom", None
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["universal_hub_calibration_m69_spec"].__setitem__(
            "extra_unexpected_key", 1
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["universal_hub_calibration_m69_spec"].__setitem__(
            "master_theorem", "Chord.V80.UniversalHubCalibration.wrong"
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["rule6_optimal_head_budget_spec"].__setitem__(
            "fleet_53_to_69_master_theorems_verified", False
        ),
        lambda d: d["declared_theorems"].remove("Chord.V80.UniversalHubCalibration.eightCalibrationBridge"),
        lambda d: d["declared_definitions"].remove("Chord.V80.UniversalHubCalibration.policyTuple69"),
        lambda d: (
            d["chord_modules"].remove("Chord.UniversalHubCalibrationV80"),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: (
            d["chord_modules"].remove("Chord.UniversalHubCalibrationV80"),
            d["chord_file_sha256"].pop("Chord/UniversalHubCalibrationV80.lean", None),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["autoregressive_termination_m70_spec"].__setitem__(
            "crit_role_inv_frac", 49
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["autoregressive_termination_m70_spec"].pop(
            "pinsker_den", None
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["autoregressive_termination_m70_spec"].__setitem__(
            "extra_unexpected_key", 1
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["autoregressive_termination_m70_spec"].__setitem__(
            "master_theorem", "Chord.V80.AutoregressiveTerminationStability.wrong"
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["rule6_optimal_head_budget_spec"].__setitem__(
            "fleet_53_to_70_master_theorems_verified", False
        ),
        lambda d: d["declared_theorems"].remove(
            "Chord.V80.AutoregressiveTerminationStability.eightTerminationStabilityBridge"
        ),
        lambda d: d["declared_definitions"].remove(
            "Chord.V80.AutoregressiveTerminationStability.policyTuple70"
        ),
        lambda d: (
            d["chord_modules"].remove("Chord.AutoregressiveTerminationStabilityV80"),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: (
            d["chord_modules"].remove("Chord.AutoregressiveTerminationStabilityV80"),
            d["chord_file_sha256"].pop("Chord/AutoregressiveTerminationStabilityV80.lean", None),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["anisotropic_outlier_envelope_m71_spec"].__setitem__(
            "ref_planes", 63
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["anisotropic_outlier_envelope_m71_spec"].pop(
            "sqrt_64_inflation", None
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["anisotropic_outlier_envelope_m71_spec"].__setitem__(
            "extra_unexpected_key", 1
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["anisotropic_outlier_envelope_m71_spec"].__setitem__(
            "master_theorem", "Chord.V80.AnisotropicOutlierEnvelope.wrong"
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["rule6_optimal_head_budget_spec"].__setitem__(
            "fleet_53_to_71_master_theorems_verified", False
        ),
        lambda d: d["declared_theorems"].remove(
            "Chord.V80.AnisotropicOutlierEnvelope.eightAnisotropicOutlierBridge"
        ),
        lambda d: d["declared_definitions"].remove(
            "Chord.V80.AnisotropicOutlierEnvelope.policyTuple71"
        ),
        lambda d: (
            d["chord_modules"].remove("Chord.AnisotropicOutlierEnvelopeV80"),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: (
            d["chord_modules"].remove("Chord.AnisotropicOutlierEnvelopeV80"),
            d["chord_file_sha256"].pop("Chord/AnisotropicOutlierEnvelopeV80.lean", None),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["layer_sensitivity_protection_m72_spec"].__setitem__(
            "w8_code_limit", 126
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["layer_sensitivity_protection_m72_spec"].pop(
            "bitplane_radix", None
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["layer_sensitivity_protection_m72_spec"].__setitem__(
            "extra_unexpected_key", 1
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["layer_sensitivity_protection_m72_spec"].__setitem__(
            "master_theorem", "Chord.V80.LayerSensitivityProtection.wrong"
        ),
        lambda d: d["attention_accuracy_scaling_law_ledgers"]["rule6_optimal_head_budget_spec"].__setitem__(
            "fleet_53_to_72_master_theorems_verified", False
        ),
        lambda d: d["declared_theorems"].remove(
            "Chord.V80.LayerSensitivityProtection.eightLayerProtectionBridge72"
        ),
        lambda d: d["declared_definitions"].remove(
            "Chord.V80.LayerSensitivityProtection.policyTuple72"
        ),
        lambda d: (
            d["chord_modules"].remove("Chord.LayerSensitivityProtectionV80"),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: (
            d["chord_modules"].remove("Chord.LayerSensitivityProtectionV80"),
            d["chord_file_sha256"].pop("Chord/LayerSensitivityProtectionV80.lean", None),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
    ):
        bad = copy.deepcopy(live)
        mut_fn(bad)
        with pytest.raises(ValueError):
            specs_schema.validate_specs_schema(bad)

    # Gate 2 extended auditor independently rejects B3 catalogue/definition tampering
    from scripts.check_lean_python_bridge_v80 import audit_v80_extended_ledgers

    def _chk_strict(label: str, exp: Any, got: Any) -> None:
        if exp != got:
            raise AssertionError(f"{label}: {exp!r} != {got!r}")

    def _check_strict(cond: bool, msg: str) -> None:
        if not cond:
            raise AssertionError(msg)

    audit_v80_extended_ledgers(live, chk=_chk_strict, check_fn=_check_strict)
    for g2_mut in (
        lambda d: (
            d["chord_modules"].remove("Chord.ZeroShotDenseToMoEKLDV80"),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: d["declared_definitions"].remove("Chord.V80.ZeroShotDenseToMoEKLD.policyTuple65"),
        lambda d: d["declared_definitions"].remove("Chord.V80.RoPEEnvelopeAndTiltCert.policyTuple64"),
        lambda d: d["chord_file_sha256"].pop("Chord/ZeroShotDenseToMoEKLDV80.lean", None),
        lambda d: d["chord_file_sha256"].__setitem__(
            "ZeroShotDenseToMoEKLDV80.lean", d["chord_file_sha256"].pop("Chord/ZeroShotDenseToMoEKLDV80.lean")
        ),
        lambda d: d["chord_file_sha256"].pop("Chord/RoPEEnvelopeAndTiltGainCertV80.lean", None),
        lambda d: d["chord_file_sha256"].pop("Chord.lean", None),
        lambda d: (
            d["chord_modules"].remove("Chord.HorizonParityAndEnvelopeCertV80"),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: d["declared_definitions"].remove("Chord.V80.HorizonParity.policyTuple66"),
        lambda d: d["chord_file_sha256"].pop("Chord/HorizonParityAndEnvelopeCertV80.lean", None),
        lambda d: d["chord_file_sha256"].__setitem__(
            "HorizonParityAndEnvelopeCertV80.lean",
            d["chord_file_sha256"].pop("Chord/HorizonParityAndEnvelopeCertV80.lean"),
        ),
        lambda d: (
            d["chord_modules"].remove("Chord.RoPEPhaseInvariantRetrievalV80"),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: d["declared_definitions"].remove("Chord.V80.RoPEPhaseInvariantRetrieval.policyTuple67"),
        lambda d: d["chord_file_sha256"].pop("Chord/RoPEPhaseInvariantRetrievalV80.lean", None),
        lambda d: d["chord_file_sha256"].__setitem__(
            "RoPEPhaseInvariantRetrievalV80.lean",
            d["chord_file_sha256"].pop("Chord/RoPEPhaseInvariantRetrievalV80.lean"),
        ),
        lambda d: (
            d["chord_modules"].remove("Chord.RetrievalBudgetAndTailCertV80"),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: d["declared_definitions"].remove("Chord.V80.RetrievalBudgetAndTailCert.policyTuple68"),
        lambda d: d["declared_theorems"].remove("Chord.V80.Clos3BB.sevenClos3Bridge"),
        lambda d: d["declared_theorems"].remove("Chord.V80.LoopedUniversalHub.sevenLoopedHubBridge"),
        lambda d: d["chord_file_sha256"].pop("Chord/RetrievalBudgetAndTailCertV80.lean", None),
        lambda d: d["chord_file_sha256"].__setitem__(
            "RetrievalBudgetAndTailCertV80.lean",
            d["chord_file_sha256"].pop("Chord/RetrievalBudgetAndTailCertV80.lean"),
        ),
        lambda d: (
            d["chord_modules"].remove("Chord.UniversalHubCalibrationV80"),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: d["declared_definitions"].remove("Chord.V80.UniversalHubCalibration.policyTuple69"),
        lambda d: d["declared_theorems"].remove("Chord.V80.UniversalHubCalibration.eightMixedWitness69"),
        lambda d: d["chord_file_sha256"].pop("Chord/UniversalHubCalibrationV80.lean", None),
        lambda d: d["chord_file_sha256"].__setitem__(
            "UniversalHubCalibrationV80.lean",
            d["chord_file_sha256"].pop("Chord/UniversalHubCalibrationV80.lean"),
        ),
        lambda d: (
            d["chord_modules"].remove("Chord.AutoregressiveTerminationStabilityV80"),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: d["declared_definitions"].remove(
            "Chord.V80.AutoregressiveTerminationStability.policyTuple70"
        ),
        lambda d: d["declared_theorems"].remove(
            "Chord.V80.AutoregressiveTerminationStability.qwen4PairTerminationBridge70"
        ),
        lambda d: d["chord_file_sha256"].pop("Chord/AutoregressiveTerminationStabilityV80.lean", None),
        lambda d: d["chord_file_sha256"].__setitem__(
            "AutoregressiveTerminationStabilityV80.lean",
            d["chord_file_sha256"].pop("Chord/AutoregressiveTerminationStabilityV80.lean"),
        ),
        lambda d: (
            d["chord_modules"].remove("Chord.AnisotropicOutlierEnvelopeV80"),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: d["declared_definitions"].remove(
            "Chord.V80.AnisotropicOutlierEnvelope.policyTuple71"
        ),
        lambda d: d["declared_theorems"].remove(
            "Chord.V80.AnisotropicOutlierEnvelope.operationalWitness71"
        ),
        lambda d: d["chord_file_sha256"].pop("Chord/AnisotropicOutlierEnvelopeV80.lean", None),
        lambda d: d["chord_file_sha256"].__setitem__(
            "AnisotropicOutlierEnvelopeV80.lean",
            d["chord_file_sha256"].pop("Chord/AnisotropicOutlierEnvelopeV80.lean"),
        ),
        lambda d: (
            d["chord_modules"].remove("Chord.LayerSensitivityProtectionV80"),
            d.__setitem__("module_count", d["module_count"] - 1),
        ),
        lambda d: d["declared_definitions"].remove(
            "Chord.V80.LayerSensitivityProtection.policyTuple72"
        ),
        lambda d: d["declared_theorems"].remove(
            "Chord.V80.LayerSensitivityProtection.realFeatureSeparation72"
        ),
        lambda d: d["chord_file_sha256"].pop("Chord/LayerSensitivityProtectionV80.lean", None),
        lambda d: d["chord_file_sha256"].__setitem__(
            "LayerSensitivityProtectionV80.lean",
            d["chord_file_sha256"].pop("Chord/LayerSensitivityProtectionV80.lean"),
        ),
    ):
        bad_g2 = copy.deepcopy(live)
        g2_mut(bad_g2)
        with pytest.raises(AssertionError):
            audit_v80_extended_ledgers(bad_g2, chk=_chk_strict, check_fn=_check_strict)

    # load_lean_certified_specs non-dict JSON & wrong schema_version & verify_hashes=False
    p_list = tmp_path / "list.json"
    p_list.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        specs_schema.load_lean_certified_specs(p_list, verify_hashes=False)
    p_ver = tmp_path / "ver.json"
    bad_ver = copy.deepcopy(live)
    bad_ver["schema_version"] = "wrong.v0"
    p_ver.write_text(json_strict.dumps_strict_rfc8259(bad_ver), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        specs_schema.load_lean_certified_specs(p_ver, verify_hashes=False)
    ok_noverify = specs_schema.load_lean_certified_specs(LIVE_SPECS_PATH, verify_hashes=False)
    assert ok_noverify["module_count"] >= 40


def test_lean_bridge_discovery_prebuilt_and_error_branches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # find_lake_executable fallback to ~/.elan/bin/lake and None
    monkeypatch.setattr("shutil.which", lambda _: "/fake/lake")
    assert lean_bridge.find_lake_executable() == "/fake/lake"
    monkeypatch.setattr("shutil.which", lambda _: None)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert lean_bridge.find_lake_executable() is None
    elan_lake = tmp_path / ".elan" / "bin" / "lake"
    elan_lake.parent.mkdir(parents=True)
    elan_lake.write_text("#!/bin/sh\n", encoding="utf-8")
    elan_lake.chmod(0o755)
    assert lean_bridge.find_lake_executable() == str(elan_lake)

    # _is_prebuilt_bin_provenance_fresh: missing exe, valid provenance, failing provenance
    assert lean_bridge._is_prebuilt_bin_provenance_fresh("chord_oracle", tmp_path) is False
    bin_path = tmp_path / ".lake" / "build" / "bin" / "chord_oracle"
    bin_path.parent.mkdir(parents=True)
    bin_path.write_text("#!/bin/sh\n", encoding="utf-8")
    bin_path.chmod(0o755)
    monkeypatch.setattr(lean_bridge, "verify_lean_build_provenance", lambda **kw: {"verified": True})
    assert lean_bridge._is_prebuilt_bin_provenance_fresh("chord_oracle", tmp_path) is True
    cmd_pre, _ = lean_bridge._build_lean_exe_cmd("chord_oracle", repo_root=tmp_path, prefer_built_bin=True)
    assert cmd_pre[-1] == str(bin_path)
    # Direct prebuilt binary without lake on PATH
    monkeypatch.setattr(lean_bridge, "find_lake_executable", lambda: None)
    cmd_direct, _ = lean_bridge._build_lean_exe_cmd("chord_oracle", repo_root=tmp_path, prefer_built_bin=True)
    assert cmd_direct == [str(bin_path)]
    monkeypatch.setattr(lean_bridge, "find_lake_executable", lambda: str(elan_lake))
    monkeypatch.setattr(
        lean_bridge, "verify_lean_build_provenance", lambda **kw: (_ for _ in ()).throw(ValueError("stale"))
    )
    assert lean_bridge._is_prebuilt_bin_provenance_fresh("chord_oracle", tmp_path) is False
    # No lake & stale prebuilt fails closed
    monkeypatch.setattr(lean_bridge, "find_lake_executable", lambda: None)
    with pytest.raises(FileNotFoundError):
        lean_bridge._build_lean_exe_cmd("chord_oracle", repo_root=tmp_path, prefer_built_bin=True)

    # Export / oracle error branches
    monkeypatch.setattr(lean_bridge, "find_lake_executable", lambda: "/fake/lake")
    monkeypatch.setattr(lean_bridge, "_is_prebuilt_bin_provenance_fresh", lambda e, r: False)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=1, stdout=b"", stderr=b"export err"),
    )
    with pytest.raises(RuntimeError, match="chord_export_specs"):
        lean_bridge.export_lean_specs_bytes(repo_root=tmp_path)

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=b"[1, 2]", stderr=b""),
    )
    with pytest.raises(ValueError, match="schema_version"):
        lean_bridge.export_lean_specs_bytes(repo_root=tmp_path)
    with pytest.raises(ValueError, match="JSON object"):
        lean_bridge.call_lean_oracle("ping", [{"x": 1}], repo_root=tmp_path)

    # Wrong schema_version / ok=False / response mismatch / payload validation
    for resp_obj, err_cls in (
        ({"schema_version": "bad", "ok": True}, ValueError),
        ({"schema_version": lean_bridge.ORACLE_SCHEMA_VERSION_V80, "ok": False, "error": "nope"}, RuntimeError),
        (
            {
                "schema_version": lean_bridge.ORACLE_SCHEMA_VERSION_V80,
                "ok": True,
                "op": "other",
                "case_count": 1,
                "results": [{}],
            },
            ValueError,
        ),
    ):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, r=resp_obj, **kw: SimpleNamespace(
                returncode=0, stdout=json.dumps(r).encode("utf-8"), stderr=b""
            ),
        )
        with pytest.raises(err_cls):
            lean_bridge.call_lean_oracle("ping", [{"x": 1}], repo_root=tmp_path)

    with pytest.raises(ValueError):
        lean_bridge.call_lean_oracle("ping", {"op": "dup", "cases": []}, repo_root=tmp_path)
    with pytest.raises(ValueError):
        lean_bridge.call_lean_oracle("ping", {"cases": "not_list"}, repo_root=tmp_path)
    with pytest.raises(ValueError):
        lean_bridge.call_lean_oracle("ping", 123, repo_root=tmp_path)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        lean_bridge.call_lean_oracle_multi([], repo_root=tmp_path)
    with pytest.raises(ValueError):
        lean_bridge.call_lean_oracle_multi(["bad"], repo_root=tmp_path)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        lean_bridge.call_lean_oracle_multi([{"op": "a", "cases": "bad"}], repo_root=tmp_path)

    for multi_resp in (
        {"schema_version": lean_bridge.ORACLE_SCHEMA_VERSION_V80, "ok": True, "responses": []},
        {"schema_version": lean_bridge.ORACLE_SCHEMA_VERSION_V80, "ok": True, "responses": ["bad"]},
        {
            "schema_version": lean_bridge.ORACLE_SCHEMA_VERSION_V80,
            "ok": True,
            "responses": [{"op": "wrong", "case_count": 1, "results": [{}]}],
        },
    ):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, r=multi_resp, **kw: SimpleNamespace(
                returncode=0, stdout=json.dumps(r).encode("utf-8"), stderr=b""
            ),
        )
        with pytest.raises(ValueError):
            lean_bridge.call_lean_oracle_multi([{"op": "a", "cases": [{}]}], repo_root=tmp_path)


def _make_synthetic_lake_repo(root: Path, *, extra_chord_mods: tuple[str, ...] = ()) -> None:
    """Build a minimal cryptographically valid synthetic Lake repo for provenance tests."""
    (root / "Chord").mkdir(parents=True)
    (root / "scripts").mkdir(parents=True)
    lake_lib = root / ".lake" / "build" / "lib" / "lean"
    lake_ir = root / ".lake" / "build" / "ir"
    lake_bin = root / ".lake" / "build" / "bin"
    (lake_lib / "Chord").mkdir(parents=True)
    lake_ir.mkdir(parents=True)
    lake_bin.mkdir(parents=True)

    (root / "lakefile.toml").write_text('name = "chord"\n', encoding="utf-8")
    chord_imports = ["Chord.Alpha", *(f"Chord.{m}" for m in extra_chord_mods)]
    (root / "Chord.lean").write_text("".join(f"import {m}\n" for m in chord_imports), encoding="utf-8")
    (root / "Chord" / "Alpha.lean").write_text(
        '/- block /- nested -/ -/\n-- line\ndef s := "a\\"b"\ndef c := \'\\\'\'\n',
        encoding="utf-8",
    )
    for m in extra_chord_mods:
        (root / "Chord" / f"{m}.lean").write_text(f"def mod_{m} : Nat := 1\n", encoding="utf-8")
    (root / "scripts" / "ExportSpecsV80Ext.lean").write_text("def extVal : Nat := 1\n", encoding="utf-8")
    (root / "scripts" / "ExportSpecs.lean").write_text(
        "import ExportSpecsV80Ext\ndef main : IO Unit := pure ()\n", encoding="utf-8"
    )
    (root / "scripts" / "Oracle.lean").write_text("def main : IO Unit := pure ()\n", encoding="utf-8")

    # Precompute .olean bytes and importAllArts hashes
    mod_defs = [
        ("Chord.Alpha", root / "Chord" / "Alpha.lean", Path("Chord") / "Alpha", []),
        *((f"Chord.{m}", root / "Chord" / f"{m}.lean", Path("Chord") / m, []) for m in extra_chord_mods),
        ("Chord", root / "Chord.lean", Path("Chord"), chord_imports),
        ("ExportSpecsV80Ext", root / "scripts" / "ExportSpecsV80Ext.lean", Path("ExportSpecsV80Ext"), []),
        ("ExportSpecs", root / "scripts" / "ExportSpecs.lean", Path("ExportSpecs"), ["ExportSpecsV80Ext"]),
        ("Oracle", root / "scripts" / "Oracle.lean", Path("Oracle"), []),
    ]
    imp_art: dict[str, str] = {}
    c_hashes: dict[str, str] = {}

    for mod_name, src_p, rel_stem, deps in mod_defs:
        ol_bytes = f"OLEAN:{mod_name}".encode()
        ol_h = provenance.lake_hash_bytes(ol_bytes)
        (lake_lib / rel_stem.with_suffix(".olean")).write_bytes(ol_bytes)
        (lake_lib / rel_stem.with_suffix(".olean.hash")).write_text(ol_h + "\n", encoding="utf-8")
        imp_art[mod_name] = f"{provenance.lean_mix_hash(provenance._LEAN_HASH_NIL, int(ol_h, 16)):016x}"

        c_out = None
        if mod_name in ("ExportSpecsV80Ext", "ExportSpecs", "Oracle"):
            c_bytes = f"/* C {mod_name} */\n".encode()
            (lake_ir / f"{mod_name}.c").write_bytes(c_bytes)
            ch = provenance.lake_hash_bytes(c_bytes)
            c_hashes[mod_name] = ch
            c_out = f"{ch}.c"

        rel_posix = src_p.relative_to(root).as_posix()
        src_h = provenance.lake_hash_text(src_p.read_bytes())
        opts = [
            ["-DwarningAsError=true", "1"],
            ["-Ddebug.skipKernelTC=false", "2"],
            ["-Ddebug.proofAsSorry=false", "3"],
        ]
        dep_entries = [[f"{d}:importAllArts", imp_art[d]] for d in deps]
        tr = {
            "synthetic": False,
            "inputs": [
                ["Module.leanArgs: #[--trust=0]", "h_args"],
                ["options", opts],
                [f"root/{rel_posix}", src_h],
                ["deps", [["imports", dep_entries]]],
            ],
            "outputs": {"o": [f"{ol_h}.olean"], **({"c": c_out} if c_out else {})},
        }
        (lake_lib / rel_stem.with_suffix(".trace")).write_text(
            json_strict.dumps_strict_rfc8259(tr), encoding="utf-8"
        )

    co_hashes: dict[str, str] = {}
    for mod_name in ("ExportSpecsV80Ext", "ExportSpecs", "Oracle"):
        co_bytes = f"OBJ:{mod_name}".encode()
        co_h = provenance.lake_hash_bytes(co_bytes)
        co_hashes[mod_name] = co_h
        (lake_ir / f"{mod_name}.c.o.export").write_bytes(co_bytes)
        co_tr = {
            "synthetic": False,
            "inputs": [[f"{mod_name}:c", [[f"ir/{mod_name}.c", c_hashes[mod_name]]]]],
            "outputs": f"{co_h}.o",
        }
        (lake_ir / f"{mod_name}.c.o.export.trace").write_text(
            json_strict.dumps_strict_rfc8259(co_tr), encoding="utf-8"
        )

    for mod_name, exe_name, link_mods in (
        ("ExportSpecs", "chord_export_specs", ("ExportSpecs", "ExportSpecsV80Ext")),
        ("Oracle", "chord_oracle", ("Oracle",)),
    ):
        exe_bytes = f"#!/bin/sh\n# {exe_name}\n".encode()
        exe_h = provenance.lake_hash_bytes(exe_bytes)
        exe_p = lake_bin / exe_name
        exe_p.write_bytes(exe_bytes)
        exe_p.chmod(0o755)
        (lake_bin / f"{exe_name}.hash").write_text(exe_h + "\n", encoding="utf-8")
        link_entries = [[f"ir/{lm}.c.o.export", co_hashes[lm]] for lm in link_mods]
        exe_tr = {
            "synthetic": False,
            "inputs": [[f"{mod_name}:linkInfo", [["Module.moreLinkObjs", link_entries]]]],
            "outputs": exe_h,
        }
        (lake_bin / f"{exe_name}.trace").write_text(
            json_strict.dumps_strict_rfc8259(exe_tr), encoding="utf-8"
        )


def test_provenance_full_chain_and_tamper_matrix(tmp_path: Path) -> None:
    # Exercise lean_hash_str across > 8 byte strings and strip_lean_comments strings/chars
    assert provenance.lean_hash_str(b"0123456789abcdef_long_string_for_u64_loop") >= 0
    assert provenance.lean_hash_str(b"short") >= 0
    cleaned = provenance.strip_lean_comments('def a := "hi\\"there"\ndef b := \'\\n\' -- cmt\n')
    assert "def a :=" in cleaned and "cmt" not in cleaned

    # Symlink rejection in resolve_contained_path
    sym_root = tmp_path / "sym"
    (sym_root / "Chord").mkdir(parents=True)
    real_f = sym_root / "Chord" / "Real.lean"
    real_f.write_text("-- ok\n", encoding="utf-8")
    link_f = sym_root / "Chord" / "Link.lean"
    link_f.symlink_to(real_f)
    with pytest.raises(ValueError, match="Symlink"):
        provenance.resolve_contained_path(sym_root, "Chord/Link.lean")

    # Source hash mismatch, missing file, and untracked file checks
    src_specs = {
        "chord_file_sha256": {
            "Chord/Real.lean": provenance.sha256_file(real_f),
            "Chord/Missing.lean": "a" * 64,
        }
    }
    with pytest.raises(ValueError, match="missing"):
        provenance.verify_lean_source_hashes(src_specs, repo_root=sym_root)
    (sym_root / "Chord" / "Missing.lean").write_text("different\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mismatches"):
        provenance.verify_lean_source_hashes(src_specs, repo_root=sym_root)
    link_f.unlink()
    (sym_root / "Chord" / "Extra.lean").write_text("-- extra\n", encoding="utf-8")
    (sym_root / "Chord.lean").write_text("import Chord.Real\n", encoding="utf-8")
    src_specs_ok = {
        "chord_file_sha256": {
            "Chord/Real.lean": provenance.sha256_file(real_f),
            "Chord/Missing.lean": provenance.sha256_file(sym_root / "Chord" / "Missing.lean"),
        }
    }
    with pytest.raises(ValueError, match="untracked"):
        provenance.verify_lean_source_hashes(src_specs_ok, repo_root=sym_root)
    res_no_untracked = provenance.verify_lean_source_hashes(
        src_specs_ok, repo_root=sym_root, require_all_chord_files=False
    )
    assert res_no_untracked["verified_files"] == 2

    # Build a full synthetic Lake repo and verify it end-to-end!
    repo = tmp_path / "lake_repo"
    _make_synthetic_lake_repo(repo)
    rep = provenance.verify_lean_build_provenance(
        repo_root=repo, verify_olean_bytes=True, verify_exe_binaries=True
    )
    assert rep["verified"] is True and rep["modules_verified"] == 5
    assert "ExportSpecsV80Ext" in rep["executables"]["chord_export_specs"]["extension_obj_hashes"]
    assert rep["executables"]["chord_oracle"]["exe_binary_bytes_verified"] is True

    # Unknown target_executables rejected
    with pytest.raises(ValueError, match="Unknown target_executables"):
        provenance.verify_lean_build_provenance(repo_root=repo, target_executables=("nonexistent",))

    # Exercise tamper rejection matrix on copies of the synthetic repo:
    # 1) Stale .lean source
    r1 = tmp_path / "t_src"
    _make_synthetic_lake_repo(r1)
    (r1 / "Chord" / "Alpha.lean").write_text("-- modified\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source hash mismatch"):
        provenance.verify_lean_build_provenance(repo_root=r1)

    # 2) Tampered .olean bytes
    r2 = tmp_path / "t_ol"
    _make_synthetic_lake_repo(r2)
    (r2 / ".lake" / "build" / "lib" / "lean" / "Chord" / "Alpha.olean").write_bytes(b"TAMPERED")
    with pytest.raises(ValueError, match="on-disk .olean hash mismatch"):
        provenance.verify_lean_build_provenance(repo_root=r2, verify_olean_bytes=True)

    # 3) Tampered .c IR file
    r3 = tmp_path / "t_c"
    _make_synthetic_lake_repo(r3)
    (r3 / ".lake" / "build" / "ir" / "Oracle.c").write_bytes(b"TAMPERED C")
    with pytest.raises(ValueError, match="Oracle.c hash mismatch"):
        provenance.verify_lean_build_provenance(repo_root=r3)

    # 4) Tampered exe binary bytes
    r4 = tmp_path / "t_exe"
    _make_synthetic_lake_repo(r4)
    (r4 / ".lake" / "build" / "bin" / "chord_oracle").write_bytes(b"TAMPERED BIN")
    with pytest.raises(ValueError, match="binary Lake hash mismatch"):
        provenance.verify_lean_build_provenance(repo_root=r4, verify_exe_binaries=True)

    # 5) Missing lakefile.toml
    r5 = tmp_path / "t_lakefile"
    _make_synthetic_lake_repo(r5)
    (r5 / "lakefile.toml").unlink()
    with pytest.raises(ValueError, match="Missing lakefile.toml"):
        provenance.verify_lean_build_provenance(repo_root=r5)

    # 6) Missing Chord.lean
    r6 = tmp_path / "t_no_chord"
    r6.mkdir()
    with pytest.raises(ValueError, match="Missing Chord.lean"):
        provenance.verify_lean_build_provenance(repo_root=r6)

    # 7) Malformed Module.leanArgs & missing required options
    with pytest.raises(ValueError, match="Malformed Module.leanArgs"):
        provenance.parse_module_lean_args("bad_prefix", "A.trace")
    with pytest.raises(ValueError, match="exactly one Module.leanArgs"):
        provenance._validate_trace_compiler_flags([], "Chord.A", tmp_path / "A.trace")
    with pytest.raises(ValueError, match="mandatory --trust=0"):
        provenance._validate_trace_compiler_flags([["Module.leanArgs: #[]", "h"]], "Chord.A", tmp_path / "A.trace")
    with pytest.raises(ValueError, match="missing options list"):
        provenance._validate_trace_compiler_flags(
            [["Module.leanArgs: #[--trust=0]", "h"]], "Chord.A", tmp_path / "A.trace"
        )
    with pytest.raises(ValueError, match="Malformed option entry"):
        provenance._validate_trace_compiler_flags(
            [["Module.leanArgs: #[--trust=0]", "h"], ["options", ["bad"]]], "Chord.A", tmp_path / "A.trace"
        )
    with pytest.raises(ValueError, match="warningAsError"):
        provenance._validate_trace_compiler_flags(
            [["Module.leanArgs: #[--trust=0]", "h"], ["options", []]], "Chord.A", tmp_path / "A.trace"
        )
    with pytest.raises(ValueError, match="skipKernelTC"):
        provenance._validate_trace_compiler_flags(
            [["Module.leanArgs: #[--trust=0]", "h"], ["options", [["-DwarningAsError=true", "1"]]]],
            "Chord.A",
            tmp_path / "A.trace",
        )


def test_provenance_tamper_error_branches(tmp_path: Path) -> None:
    # verify_lean_source_hashes validation branches (lines 248, 255, 260)
    with pytest.raises(ValueError, match="chord_file_sha256"):
        provenance.verify_lean_source_hashes({}, repo_root=tmp_path)
    with pytest.raises(ValueError, match="Invalid hash entry"):
        provenance.verify_lean_source_hashes({"chord_file_sha256": {"Chord.lean": 123}}, repo_root=tmp_path)
    with pytest.raises(ValueError, match="Invalid SHA-256"):
        provenance.verify_lean_source_hashes({"chord_file_sha256": {"Chord.lean": "xyz"}}, repo_root=tmp_path)

    # Empty Chord/ dir (line 314) and missing bridge script (line 322)
    r_empty = tmp_path / "empty_chord"
    (r_empty / "Chord").mkdir(parents=True)
    (r_empty / "Chord.lean").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="No Chord/\\*.lean"):
        provenance.verify_lean_build_provenance(repo_root=r_empty)
    (r_empty / "Chord" / "A.lean").write_text("-- a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing Lean bridge script"):
        provenance.verify_lean_build_provenance(repo_root=r_empty)

    # verify_olean_bytes=False branch (368->373) & external non-Chord dep entry (405->396)
    r_ok = tmp_path / "no_ol_check"
    _make_synthetic_lake_repo(r_ok)
    tr_alpha_p = r_ok / ".lake" / "build" / "lib" / "lean" / "Chord" / "Alpha.trace"
    tr_alpha = json.loads(tr_alpha_p.read_text(encoding="utf-8"))
    for inp in tr_alpha["inputs"]:
        if inp[0] == "deps":
            inp[1][0][1].append(["Init:importAllArts", "0" * 16])
            inp[1][0][1].append(["non_import_key", "0" * 16])
    tr_alpha_p.write_text(json.dumps(tr_alpha), encoding="utf-8")
    rep_no_ol = provenance.verify_lean_build_provenance(repo_root=r_ok, verify_olean_bytes=False)
    assert rep_no_ol["olean_bytes_verified"] == 0

    def _fresh(name: str) -> Path:
        p = tmp_path / name
        _make_synthetic_lake_repo(p)
        return p

    # Missing build artifact (337), non-dict trace (341), bad inputs/outputs (346)
    r_miss = _fresh("miss_art")
    (r_miss / ".lake" / "build" / "lib" / "lean" / "Chord" / "Alpha.olean").unlink()
    with pytest.raises(ValueError, match="Missing Lean build artifact"):
        provenance.verify_lean_build_provenance(repo_root=r_miss)

    r_nondict = _fresh("nondict_tr")
    (r_nondict / ".lake" / "build" / "lib" / "lean" / "Chord" / "Alpha.trace").write_text("[1]", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed Lake trace JSON"):
        provenance.verify_lean_build_provenance(repo_root=r_nondict)

    r_badio = _fresh("badio_tr")
    (r_badio / ".lake" / "build" / "lib" / "lean" / "Chord" / "Alpha.trace").write_text(
        json.dumps({"synthetic": False, "inputs": "bad", "outputs": {}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Malformed inputs/outputs"):
        provenance.verify_lean_build_provenance(repo_root=r_badio)

    # Missing source hash entry (353), bad outputs.o (364), .olean.hash mismatch (367)
    r_nosrc = _fresh("nosrc_tr")
    p = r_nosrc / ".lake" / "build" / "lib" / "lean" / "Chord" / "Alpha.trace"
    tr = json.loads(p.read_text(encoding="utf-8"))
    tr["inputs"] = [e for e in tr["inputs"] if not str(e[0]).endswith("Alpha.lean")]
    p.write_text(json.dumps(tr), encoding="utf-8")
    with pytest.raises(ValueError, match="unique source hash"):
        provenance.verify_lean_build_provenance(repo_root=r_nosrc)

    r_bado = _fresh("bado_tr")
    p = r_bado / ".lake" / "build" / "lib" / "lean" / "Chord" / "Alpha.trace"
    tr = json.loads(p.read_text(encoding="utf-8"))
    tr["outputs"]["o"] = []
    p.write_text(json.dumps(tr), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid outputs.o"):
        provenance.verify_lean_build_provenance(repo_root=r_bado)

    r_olh = _fresh("olh_mismatch")
    (r_olh / ".lake" / "build" / "lib" / "lean" / "Chord" / "Alpha.olean.hash").write_text("0" * 16, encoding="utf-8")
    with pytest.raises(ValueError, match=".olean.hash mismatch"):
        provenance.verify_lean_build_provenance(repo_root=r_olh)

    # Missing deps/imports (390), non-list imports (393), transitive hash mismatch (410), missing direct import (417)
    r_nodeps = _fresh("nodeps_tr")
    p = r_nodeps / ".lake" / "build" / "lib" / "lean" / "Chord.trace"
    tr = json.loads(p.read_text(encoding="utf-8"))
    tr["inputs"] = [e for e in tr["inputs"] if e[0] != "deps"]
    p.write_text(json.dumps(tr), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing deps/imports"):
        provenance.verify_lean_build_provenance(repo_root=r_nodeps)

    r_badimp = _fresh("badimp_tr")
    p = r_badimp / ".lake" / "build" / "lib" / "lean" / "Chord.trace"
    tr = json.loads(p.read_text(encoding="utf-8"))
    for e in tr["inputs"]:
        if e[0] == "deps":
            e[1][0][1] = "not_a_list"
    p.write_text(json.dumps(tr), encoding="utf-8")
    with pytest.raises(ValueError, match="trace imports is not a list"):
        provenance.verify_lean_build_provenance(repo_root=r_badimp)

    r_trans = _fresh("trans_mismatch")
    p = r_trans / ".lake" / "build" / "lib" / "lean" / "Chord.trace"
    tr = json.loads(p.read_text(encoding="utf-8"))
    for e in tr["inputs"]:
        if e[0] == "deps":
            e[1][0][1][0][1] = "f" * 16
    p.write_text(json.dumps(tr), encoding="utf-8")
    with pytest.raises(ValueError, match="Transitive import mismatch"):
        provenance.verify_lean_build_provenance(repo_root=r_trans)

    r_missimp = _fresh("miss_direct_imp")
    p = r_missimp / ".lake" / "build" / "lib" / "lean" / "Chord.trace"
    tr = json.loads(p.read_text(encoding="utf-8"))
    for e in tr["inputs"]:
        if e[0] == "deps":
            e[1][0][1] = []
    p.write_text(json.dumps(tr), encoding="utf-8")
    with pytest.raises(ValueError, match="missing importAllArts"):
        provenance.verify_lean_build_provenance(repo_root=r_missimp)

    # Missing executable artifact (442), stale .c.o.export C hash (457), .c.o.export hash mismatch (461),
    # stale linkInfo (474), exe .hash mismatch (480)
    r_mexe = _fresh("miss_exe")
    (r_mexe / ".lake" / "build" / "bin" / "chord_oracle").unlink()
    with pytest.raises(ValueError, match="Missing Lean executable artifact"):
        provenance.verify_lean_build_provenance(repo_root=r_mexe)

    r_stco = _fresh("stale_co_c")
    p = r_stco / ".lake" / "build" / "ir" / "Oracle.c.o.export.trace"
    tr = json.loads(p.read_text(encoding="utf-8"))
    tr["inputs"][0][1][0][1] = "0" * 16
    p.write_text(json.dumps(tr), encoding="utf-8")
    with pytest.raises(ValueError, match="C hash mismatch"):
        provenance.verify_lean_build_provenance(repo_root=r_stco)

    r_coh = _fresh("co_hash_mismatch")
    (r_coh / ".lake" / "build" / "ir" / "Oracle.c.o.export").write_bytes(b"TAMPER_OBJ")
    with pytest.raises(ValueError, match="hash mismatch vs trace output"):
        provenance.verify_lean_build_provenance(repo_root=r_coh)

    r_link = _fresh("stale_link")
    p = r_link / ".lake" / "build" / "bin" / "chord_oracle.trace"
    tr = json.loads(p.read_text(encoding="utf-8"))
    tr["inputs"][0][1][0][1][0][1] = "0" * 16
    p.write_text(json.dumps(tr), encoding="utf-8")
    with pytest.raises(ValueError, match="linkInfo does not match"):
        provenance.verify_lean_build_provenance(repo_root=r_link)

    r_exeh = _fresh("exe_hash_mismatch")
    (r_exeh / ".lake" / "build" / "bin" / "chord_oracle.hash").write_text("0" * 16, encoding="utf-8")
    with pytest.raises(ValueError, match=".hash mismatch"):
        provenance.verify_lean_build_provenance(repo_root=r_exeh)

    # B2: Tamper ExportSpecs -> ExportSpecsV80Ext importAllArts AND compiled C -> obj -> exe linkInfo edges
    r_ext_imp = _fresh("ext_imp_mismatch")
    p = r_ext_imp / ".lake" / "build" / "lib" / "lean" / "ExportSpecs.trace"
    tr = json.loads(p.read_text(encoding="utf-8"))
    for e in tr["inputs"]:
        if e[0] == "deps":
            e[1][0][1][0][1] = "0" * 16
    p.write_text(json.dumps(tr), encoding="utf-8")
    with pytest.raises(ValueError, match="Transitive import mismatch in ExportSpecs -> ExportSpecsV80Ext"):
        provenance.verify_lean_build_provenance(repo_root=r_ext_imp)

    r_ext_c = _fresh("ext_c_mismatch")
    (r_ext_c / ".lake" / "build" / "ir" / "ExportSpecsV80Ext.c").write_bytes(b"TAMPER_EXT_C")
    with pytest.raises(ValueError, match="ExportSpecsV80Ext.c hash mismatch"):
        provenance.verify_lean_build_provenance(repo_root=r_ext_c)

    r_ext_link = _fresh("ext_link_mismatch")
    p = r_ext_link / ".lake" / "build" / "bin" / "chord_export_specs.trace"
    tr = json.loads(p.read_text(encoding="utf-8"))
    tr["inputs"][0][1][0][1][1][1] = "0" * 16
    p.write_text(json.dumps(tr), encoding="utf-8")
    with pytest.raises(ValueError, match="linkInfo does not match"):
        provenance.verify_lean_build_provenance(repo_root=r_ext_link)

    r_nolink = _fresh("missing_link_objs")
    p = r_nolink / ".lake" / "build" / "bin" / "chord_oracle.trace"
    tr = json.loads(p.read_text(encoding="utf-8"))
    tr["inputs"] = []
    p.write_text(json.dumps(tr), encoding="utf-8")
    with pytest.raises(ValueError, match="missing Module.moreLinkObjs"):
        provenance.verify_lean_build_provenance(repo_root=r_nolink)

    # B2 R2: Deleting scripts/ExportSpecsV80Ext.lean while keeping .lake/build/ MUST fail closed!
    r_del_ext = _fresh("deleted_ext_src")
    (r_del_ext / "scripts" / "ExportSpecsV80Ext.lean").unlink()
    with pytest.raises(ValueError, match="Missing Lean bridge script"):
        provenance.verify_lean_build_provenance(repo_root=r_del_ext)

    # B2 R2: Ghost ExportSpecs* import in ExportSpecs.trace MUST fail closed!
    r_ghost_ext = _fresh("ghost_ext_trace")
    p = r_ghost_ext / ".lake" / "build" / "lib" / "lean" / "ExportSpecs.trace"
    tr = json.loads(p.read_text(encoding="utf-8"))
    for e in tr["inputs"]:
        if e[0] == "deps":
            e[1][0][1].append(["ExportSpecsGhost:importAllArts", "0" * 16])
    p.write_text(json.dumps(tr), encoding="utf-8")
    with pytest.raises(ValueError, match="Transitive import mismatch in ExportSpecs -> ExportSpecsGhost"):
        provenance.verify_lean_build_provenance(repo_root=r_ghost_ext)

    # B1: Deleting a Chord/*.lean module imported by Chord.lean while keeping .lake/build/ MUST fail closed!
    r_del_chord = tmp_path / "m_deleted_chord_src"
    _make_synthetic_lake_repo(r_del_chord, extra_chord_mods=("Beta",))
    (r_del_chord / "Chord" / "Beta.lean").unlink()
    with pytest.raises(ValueError, match="Transitive import mismatch in Chord -> Chord.Beta"):
        provenance.verify_lean_build_provenance(repo_root=r_del_chord)

    # B1: Even if Chord.Beta:importAllArts is also stripped from Chord.trace, direct-import check MUST fail closed!
    p_chord_tr = r_del_chord / ".lake" / "build" / "lib" / "lean" / "Chord.trace"
    tr = json.loads(p_chord_tr.read_text(encoding="utf-8"))
    for e in tr["inputs"]:
        if e[0] == "deps":
            e[1][0][1] = [x for x in e[1][0][1] if x[0] != "Chord.Beta:importAllArts"]
    p_chord_tr.write_text(json.dumps(tr), encoding="utf-8")
    with pytest.raises(ValueError, match=r"missing importAllArts for direct imports.*Chord\.Beta"):
        provenance.verify_lean_build_provenance(repo_root=r_del_chord)

    # B1: Ghost Chord.MissingLocalModule:importAllArts in Chord.trace MUST fail closed!
    r_ghost_chord = _fresh("ghost_chord_trace")
    p = r_ghost_chord / ".lake" / "build" / "lib" / "lean" / "Chord.trace"
    tr = json.loads(p.read_text(encoding="utf-8"))
    for e in tr["inputs"]:
        if e[0] == "deps":
            e[1][0][1].append(["Chord.MissingLocalModule:importAllArts", "0" * 16])
    p.write_text(json.dumps(tr), encoding="utf-8")
    with pytest.raises(ValueError, match="Transitive import mismatch in Chord -> Chord.MissingLocalModule"):
        provenance.verify_lean_build_provenance(repo_root=r_ghost_chord)


def test_run_provenance_git_manifest_splits_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verify re-exports across hub, provenance, and run_provenance
    assert hub.build_run_provenance_v80 is provenance.build_run_provenance_v80
    assert provenance.build_run_provenance_v80 is run_provenance.build_run_provenance_v80
    assert hub.RUN_PROVENANCE_SCHEMA_V80 == "chord.v8_0.run_provenance.v1"

    # 1. Non-git directory returns git_available=False
    non_git = tmp_path / "non_git"
    non_git.mkdir()
    ng = provenance.collect_git_provenance_v80(non_git)
    assert ng["git_available"] is False and ng["git_commit"] is None and ng["git_dirty"] is None

    # 2. Subprocess OSError path returns git_available=False
    def _raise_oserror(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("git missing")

    monkeypatch.setattr(run_provenance.subprocess, "run", _raise_oserror)
    assert provenance.collect_git_provenance_v80(non_git)["git_available"] is False
    monkeypatch.undo()

    # 3. Clean -> dirty Git repo lifecycle with diff SHA-256
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Chord Test"], cwd=str(repo), check=True, capture_output=True)
    src_sub = repo / "pkg"
    src_sub.mkdir()
    mod_a = src_sub / "a.py"
    mod_a.write_text("x = 1\n", encoding="utf-8")
    (src_sub / "notes.txt").write_text("ignored\n", encoding="utf-8")
    pyc_dir = src_sub / "__pycache__"
    pyc_dir.mkdir()
    (pyc_dir / "skip.py").write_text("skip = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "pkg/a.py"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)
    (src_sub / "notes.txt").unlink()
    (pyc_dir / "skip.py").unlink()
    pyc_dir.rmdir()

    clean_g = provenance.collect_git_provenance_v80(repo)
    assert clean_g["git_available"] is True
    assert clean_g["git_dirty"] is False
    assert clean_g["git_branch"] == "main"
    assert len(clean_g["git_commit"]) == 40
    assert clean_g["git_commit_short"] == clean_g["git_commit"][:12]
    assert clean_g["git_diff_sha256"] is None and clean_g["git_diff_bytes"] == 0

    # Dirty repo with tracked edit -> diff SHA-256 captured
    mod_a.write_text("x = 2\n", encoding="utf-8")
    dirty_g = provenance.collect_git_provenance_v80(repo, include_diff_sha256=True)
    assert dirty_g["git_dirty"] is True
    assert "pkg/a.py" in dirty_g["git_status_files"]
    assert dirty_g["git_diff_sha256"] is not None and dirty_g["git_diff_bytes"] > 0

    dirty_nodiff = provenance.collect_git_provenance_v80(repo, include_diff_sha256=False)
    assert dirty_nodiff["git_dirty"] is True and dirty_nodiff["git_diff_sha256"] is None

    # git diff non-zero exit code branch
    orig_run_git = run_provenance._run_git_cmd

    def _fail_diff(args: Any, cwd: Path, timeout_s: float = 10.0) -> tuple[int, str]:
        if list(args) == ["diff", "HEAD"]:
            return 1, ""
        return orig_run_git(args, cwd, timeout_s)

    monkeypatch.setattr(run_provenance, "_run_git_cmd", _fail_diff)
    dirty_fail_diff = provenance.collect_git_provenance_v80(repo)
    assert dirty_fail_diff["git_dirty"] is True and dirty_fail_diff["git_diff_sha256"] is None
    monkeypatch.undo()

    # 4. Source manifest (dir with skipped __pycache__/non-manifest ext + direct file + outside abs path)
    (src_sub / "notes.txt").write_text("ignored\n", encoding="utf-8")
    pyc_dir.mkdir()
    (pyc_dir / "skip.py").write_text("skip = 1\n", encoding="utf-8")
    outside = tmp_path / "outside.py"
    outside.write_text("y = 3\n", encoding="utf-8")
    manifest = provenance.build_source_manifest_v80(["pkg", outside], repo_root=repo)
    assert manifest["file_count"] == 2
    assert "pkg/a.py" in manifest["files"]
    assert outside.resolve().as_posix() in manifest["files"]
    assert manifest["files"]["pkg/a.py"]["sha256"] == hashlib.sha256(b"x = 2\n").hexdigest()
    assert len(manifest["manifest_sha256"]) == 64

    with pytest.raises(FileNotFoundError, match="Source manifest path not found"):
        provenance.build_source_manifest_v80(["missing.py"], repo_root=repo)

    # 5. Dataset split hashing (Path, bytes, bytearray, str, JSON list/dict + missing Path)
    split_f = tmp_path / "split.bin"
    split_f.write_bytes(b"hello-split")
    hashes = provenance.hash_dataset_splits_v80(
        {
            "file_split": split_f,
            "bytes_split": b"abc",
            "ba_split": bytearray(b"def"),
            "str_split": "prompt-text",
            "ids_split": [[1, 2, 3], [4, 5, 6]],
        }
    )
    assert hashes["file_split"] == hashlib.sha256(b"hello-split").hexdigest()
    assert hashes["bytes_split"] == hashlib.sha256(b"abc").hexdigest()
    assert hashes["ba_split"] == hashlib.sha256(b"def").hexdigest()
    assert hashes["str_split"] == hashlib.sha256(b"prompt-text").hexdigest()
    assert len(hashes["ids_split"]) == 64
    with pytest.raises(FileNotFoundError, match="Dataset split file"):
        provenance.hash_dataset_splits_v80({"bad": tmp_path / "nope.bin"})

    # 6. Full build_run_provenance_v80 + validate_run_provenance_v80 (clean & error branches)
    mod_a.write_text("x = 1\n", encoding="utf-8")
    (src_sub / "notes.txt").unlink()
    (pyc_dir / "skip.py").unlink()
    pyc_dir.rmdir()

    rec = provenance.build_run_provenance_v80(
        repo_root=repo,
        source_paths=["pkg/a.py"],
        model_id="Qwen/Qwen3.5-0.8B",
        model_revision="abc123def456",
        model_revisions={"teacher": "rev_t", "student": "rev_s"},
        dataset_splits={"cal": [1, 2, 3]},
        argv=["runner.py", "--live-hf"],
        entrypoint="runner.py",
        seeds={"main": 2026},
        extra={"tag": "unit"},
        probe_packages=False,
    )
    validated = provenance.validate_run_provenance_v80(rec, require_clean_git=True)
    assert validated["model_id"] == "Qwen/Qwen3.5-0.8B"
    assert validated["seeds"] == {"main": 2026}

    # Default args path on live repo
    rec_default = provenance.build_run_provenance_v80(probe_packages=False)
    assert provenance.validate_run_provenance_v80(rec_default)["schema_version"] == hub.RUN_PROVENANCE_SCHEMA_V80

    # Fail-closed validation branches
    with pytest.raises(ValueError, match="NaN|Out of range"):
        provenance.build_run_provenance_v80(repo_root=repo, extra={"bad": float("nan")}, probe_packages=False)

    bad_schema = copy.deepcopy(rec)
    bad_schema["schema_version"] = "wrong"
    with pytest.raises(ValueError, match="Unsupported run provenance schema"):
        provenance.validate_run_provenance_v80(bad_schema)

    bad_argv = copy.deepcopy(rec)
    bad_argv["argv"] = [123]
    with pytest.raises(ValueError, match="list of strings"):
        provenance.validate_run_provenance_v80(bad_argv)

    bad_dirty = copy.deepcopy(rec)
    bad_dirty["git"]["git_dirty"] = True
    with pytest.raises(ValueError, match="Clean Git working tree required"):
        provenance.validate_run_provenance_v80(bad_dirty, require_clean_git=True)

    bad_msha = copy.deepcopy(rec)
    bad_msha["source_manifest"]["manifest_sha256"] = "not_a_sha"
    with pytest.raises(ValueError, match="manifest_sha256"):
        provenance.validate_run_provenance_v80(bad_msha)

    bad_fsha = copy.deepcopy(rec)
    bad_fsha["source_manifest"]["files"]["pkg/a.py"]["sha256"] = "bad"
    with pytest.raises(ValueError, match="Invalid SHA-256"):
        provenance.validate_run_provenance_v80(bad_fsha)

    bad_ssha = copy.deepcopy(rec)
    bad_ssha["dataset_splits"]["cal"] = "short"
    with pytest.raises(ValueError, match="dataset_splits SHA-256"):
        provenance.validate_run_provenance_v80(bad_ssha)


def test_run_provenance_runtime_env_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ozaki FP64 env var capture (both unset and set)
    monkeypatch.delenv("CUBLAS_EMULATE_DOUBLE_PRECISION", raising=False)
    monkeypatch.delenv("CUBLAS_EMULATION_STRATEGY", raising=False)
    unset_env = provenance.collect_runtime_env_v80(probe_packages=False)
    assert unset_env["cublas_emulate_double_precision"] is None
    assert unset_env["cublas_emulation_strategy"] is None

    monkeypatch.setenv("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
    monkeypatch.setenv("CUBLAS_EMULATION_STRATEGY", "performant")
    # Real probe with probe_packages=True
    live_env = provenance.collect_runtime_env_v80(probe_packages=True)
    assert live_env["python_version"] and live_env["torch_version"] is not None
    assert live_env["cublas_emulate_double_precision"] == "1"
    assert live_env["cublas_emulation_strategy"] == "performant"

    # Mocked CUDA GPU available (1 GPU) + triton without __version__
    fake_props = SimpleNamespace(name="NVIDIA L4", major=8, minor=9, total_memory=24 * (1024**3))
    fake_torch_gpu = SimpleNamespace(
        __version__="2.14.1+cu130",
        version=SimpleNamespace(cuda="13.0"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_properties=lambda _idx: fake_props,
        ),
    )
    fake_triton_nover = SimpleNamespace()

    def _imp_gpu(name: str) -> Any:
        if name == "torch":
            return fake_torch_gpu
        if name == "triton":
            return fake_triton_nover
        if name == "transformers":
            return SimpleNamespace(__version__="5.0.0")
        raise ImportError(name)

    monkeypatch.setattr(run_provenance.importlib, "import_module", _imp_gpu)
    gpu_env = provenance.collect_runtime_env_v80(probe_packages=True)
    assert gpu_env["cuda_available"] is True
    assert gpu_env["gpu_count"] == 1
    assert gpu_env["gpu_name"] == "NVIDIA L4"
    assert gpu_env["gpu_compute_capability"] == "8.9"
    assert gpu_env["gpu_total_vram_bytes"] == 24 * (1024**3)
    assert gpu_env["triton_version"] == "unknown"
    assert gpu_env["transformers_version"] == "5.0.0"
    assert gpu_env["numpy_version"] is None

    # Mocked CUDA available with device_count=0
    fake_torch_zero = SimpleNamespace(
        __version__="2.14.1",
        version=SimpleNamespace(cuda=None),
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 0),
    )
    monkeypatch.setattr(
        run_provenance.importlib,
        "import_module",
        lambda name: fake_torch_zero if name == "torch" else (_ for _ in ()).throw(ImportError(name)),
    )
    zero_env = provenance.collect_runtime_env_v80(probe_packages=True)
    assert zero_env["cuda_available"] is True and zero_env["gpu_count"] == 0 and zero_env["gpu_name"] is None

    # Mocked missing torch
    monkeypatch.setattr(
        run_provenance.importlib,
        "import_module",
        lambda name: (_ for _ in ()).throw(ImportError(name)),
    )
    no_torch_env = provenance.collect_runtime_env_v80(probe_packages=True)
    assert no_torch_env["torch_version"] is None and no_torch_env["cuda_available"] is False


def test_derived_ledger_module47_r12_full_parity_and_coverage() -> None:
    """Verify Lean Module #47 R12 bit-exact kernel parity, Aligned predicate, and all derived_ledger branches."""
    dl = derived_ledger
    assert dl.dyadic_work_v80(0) == 0
    for t_len in (1, 16, 259, 260, 275, 276, 324):
        assert dl.dyadic_work_v80(t_len) == sum(dl.dyadic_cost_v80(i + 1) for i in range(t_len))
    assert dl.dyadic_sinks_v80(100) == 0 and dl.dyadic_sinks_v80(260) == 4
    assert dl.dyadic_pages_v80(276) == 1 and dl.dyadic_slots_v80(3, 8) == 14
    assert dl.dyadic_closures_v80(dl.dyadic_depth_v80(324), 323) >= 1
    assert dl.dyadic_charged_with_v80(24, 4096) < dl.dense_causal_pairs_v80(4096)
    assert dl.ceil_ns_v80(1, 100) == 10**9
    assert dl.PortV80().to_dict()["m"] == 1
    assert dl.weakest_provenance_v80("PROVED", "MEASURED_HW") == "MEASURED_HW"
    with pytest.raises(ValueError, match="at least one"):
        dl.weakest_provenance_v80()
    with pytest.raises(ValueError, match="Invalid provenance"):
        dl.weakest_provenance_v80("BAD")  # type: ignore[arg-type]

    live = specs_schema.load_lean_certified_specs(LIVE_SPECS_PATH, verify_hashes=False)
    canon_specs = live["hub_specs"]["canonical"]
    kref = live["derived_ledger_executable_hub_ledgers"]["derived_ledger_kernel_reference"]
    probe_hw = dl.HardwareProfileV80(
        name="probeHardware", vram_bytes=24_000_000_000, hbm_bytes_per_sec=300_000_000_000,
        peak_flops_per_sec=121_000_000_000_000, compute_eff_pct=100, bw_eff_pct=100, sm_count=58,
    )
    fields = tuple(kref["canonical_t324_m2_resident_draft"].keys())
    for aname, sentry in canon_specs.items():
        d_m = sentry["d"]
        for mode_k, en_draft in (("probe_main_seven_arch", False), ("probe_mtp_seven_arch", True)):
            pol = dl.DeploymentPolicyV80(
                weight_bytes=2, state_bytes_per_elem=4, kv_bytes_per_elem=2, batch_size=1, seq_len=1,
                kv_dim_per_bank=2 * d_m, dyadic_node_groups=10, group_price=4 * d_m + 4, build_charge=24,
                offload_external_tables=True, adam_master=False, enable_draft=en_draft,
                mem_budget_bytes=24_000_000_000, latency_ceiling_ns=1_000_000_000, kl_ceiling=1.0,
            )
            assert dl.is_policy_aligned_v80(sentry, pol) is True
            ld = dl.derive_resource_ledger_v80(sentry, pol, probe_hw, spec_name=aname)
            for fk in fields:
                assert getattr(ld, fk) == kref[mode_k][aname][fk]
    # Misaligned policies fail is_policy_aligned_v80 cleanly
    c_spec = canon_specs["v80ParetoHubCanonical"]
    assert not dl.is_policy_aligned_v80(c_spec, dl.DeploymentPolicyV80(kv_dim_per_bank=1024))
    assert not dl.is_policy_aligned_v80(c_spec, dl.DeploymentPolicyV80(kv_dim_per_bank=8192, group_price=100))
    assert not dl.is_policy_aligned_v80(c_spec, dl.DeploymentPolicyV80(kv_dim_per_bank=8192, build_charge=19))
    # T=324, M=2, resident tables, adamMaster, enableDraft=True matches kernel bit-for-bit!
    pol324 = dl.DeploymentPolicyV80(
        batch_size=2, seq_len=324, offload_external_tables=False, adam_master=True, enable_draft=True,
    )
    ld324 = dl.derive_resource_ledger_v80(c_spec, pol324, probe_hw, spec_name="C_324")
    for fk in fields:
        assert getattr(ld324, fk) == kref["canonical_t324_m2_resident_draft"][fk]
    assert ld324.to_dict()["spec_name"] == "C_324"

    # Dense attention, tied vocab, AdamW (non-master), and unsupported op branches
    pol_def = dl.DeploymentPolicyV80(seq_len=4096)
    ld_c = dl.derive_resource_ledger_v80(c_spec, None, dl.NVIDIA_L4_PROFILE_V80, spec_name="C")
    ld_dense = dl.derive_resource_ledger_v80(live["hub_specs"]["ablations"]["ablateDenseAttn"], pol_def)
    ld_adam = dl.derive_resource_ledger_v80(live["hub_specs"]["ablations"]["ablateAdamW"], pol_def)
    ld_tied = dl.derive_resource_ledger_v80(live["hub_specs"]["ablations"]["ablateTiedVocab"], pol_def)
    assert ld_dense.n_full_attn == 12 and ld_adam.optimizer_state_bytes == 8 * ld_adam.trainable_params
    assert ld_c.trainable_params - ld_tied.trainable_params == ld_c.lexicon_params
    # Unsupported op kind raises ValueError (bypass evaluate_pareto_hub_spec_v80 check via monkeypatch-free spec check)
    with pytest.raises(ValueError, match="Materialize"):
        dl.derive_resource_ledger_v80({"ablation": "x"})
    bad_ready = {**c_spec, "chunk": 0}
    with pytest.raises(ValueError, match="ready=False"):
        dl.derive_resource_ledger_v80(bad_ready)
    for bad_fn in (
        lambda: dl.ProvenancedValueV80(1.0, "BAD", "s"),  # type: ignore[arg-type]
        lambda: dl.ProvenancedValueV80(None, "PROVED", "s"),
        lambda: dl.ProvenancedValueV80(float("nan"), "PROVED", "s"),
        lambda: dl.DeploymentPolicyV80(kv_dim_per_bank=15),
        lambda: dl.DeploymentPolicyV80(kl_ceiling=-0.1),
        lambda: dl.HardwareProfileV80("x", 1, 1, 1, compute_eff_pct=0),
    ):
        with pytest.raises(ValueError):
            bad_fn()

    # solve_constrained_pareto_v80 full branch coverage (measured/analytical/inconsistent/mismatch/unmeasured/ceilings)
    c_a = dl.ParetoCandidateV80(
        "A", ld_c, dl.ProvenancedValueV80(0.02, "SAMPLED_EVAL", "t"),
        60_000_000, "l4", timing_attested=True, execution_identity="A",
    )
    c_z = dl.ParetoCandidateV80(
        "Z", ld_tied, dl.ProvenancedValueV80(0.01, "SAMPLED_EVAL", "t"),
        60_000_000, "l4", timing_attested=True, execution_identity="Z",
    )
    c_an = dl.ParetoCandidateV80("AN", ld_tied, dl.ProvenancedValueV80(0.01, "PROVED", "t"))
    c_bad = dl.ParetoCandidateV80("BAD", ld_tied, dl.ProvenancedValueV80(0.01, "PROVED", "t"), 1, "fake")
    c_unm = dl.ParetoCandidateV80("UNM", ld_tied, dl.ProvenancedValueV80(None, "UNAVAILABLE", "none"))
    res_m = dl.solve_constrained_pareto_v80(
        [c_a, c_z, c_an, c_bad, c_unm], policy=pol_def, enforce_hw_vram=False, require_measured_latency=True,
    )
    assert res_m["selected_name"] == "Z" and res_m["selected_weakest_provenance"] == "SAMPLED_EVAL"
    res_a = dl.solve_constrained_pareto_v80(
        [c_an], policy=None, kl_ceiling=0.5, mem_budget_bytes=10**15, latency_ceiling_ns=10**12, enforce_hw_vram=False,
    )
    assert res_a["selected_name"] == "AN" and res_a["selected_weakest_provenance"] == "ANALYTICAL_ESTIMATE"
    res_none = dl.solve_constrained_pareto_v80([c_a], policy=pol_def, mem_budget_bytes=1, enforce_hw_vram=True)
    assert res_none["selected_name"] is None
    with pytest.raises(ValueError, match="non-empty"):
        dl.solve_constrained_pareto_v80([])
    with pytest.raises(ValueError, match="5 strictly positive"):
        dl.solve_constrained_pareto_v80([c_a], prices=(1.0, 0.0, 1.0, 1.0, 1.0))
