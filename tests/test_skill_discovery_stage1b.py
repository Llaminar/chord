# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit, Astra §13 parity, 4-dtype FakeCUDA, residency & coverage suite for Stage 1B."""

from __future__ import annotations

import ast
import contextlib
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import types
import weakref
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

import chord_v80.skill_discovery.stage1b as s1b
from chord_v80.skill_discovery.byte_align import extract_token_raw_bytes_v80
from chord_v80.skill_discovery.dev_manifest import (
    build_synthetic_dev_manifest_v80,
    export_dev_only_manifest_v80,
)
from chord_v80.skill_discovery.stage1b import batched_rollout as br_mod
from chord_v80.skill_discovery.stage1b import cli as cli_mod
from chord_v80.skill_discovery.stage1b import config as cfg_mod
from chord_v80.skill_discovery.stage1b import evaluation as eval_mod
from chord_v80.skill_discovery.stage1b import full_input_adapter as fia_mod
from chord_v80.skill_discovery.stage1b import local_transport as lt_mod
from chord_v80.skill_discovery.stage1b import panels as pan_mod
from chord_v80.skill_discovery.stage1b import prose_trust_region as ptr_mod
from chord_v80.skill_discovery.stage1b import runner as run_mod
from chord_v80.skill_discovery.stage1b import syntax_anchor as syn_mod
from chord_v80.skill_discovery.stage1b import tangent_observatory as tan_mod
from chord_v80.skill_discovery.stage1b import tiled_token_kd as kd_mod
from chord_v80.skill_discovery.stage1b import train_engine as tr_mod
from chord_v80.skill_discovery.synthetic_models import (
    SyntheticByteTokenizerV80,
    SyntheticCausalModelV80,
)
from chord_v80.skill_discovery.triton_byte_gkd import build_token_byte_bucket_map_v80
from chord_v80.skill_discovery.triton_byte_gkd_src import TRITON_BYTE_GKD_KERNEL_SRC

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE1B_DIR = REPO_ROOT / "src" / "chord_v80" / "skill_discovery" / "stage1b"
FACADE_PATH = REPO_ROOT / "benchmarks" / "v7_0_transport" / "skill_transfer_stage1b_v80.py"
EXPECTED_LICENSE_HEADER = (
    "# Copyright (c) 2026 David Sanftenberg. All rights reserved.",
    "# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.",
    "# SPDX-License-Identifier: AGPL-3.0-or-later",
    "# Source: https://github.com/Llaminar/chord",
)
PINNED_TRITON_SHA256 = "c39fa38bfbaf8c5a6af87c95bf2d9ee3c2c8e35a07b860c8780e7f54fa8515ac"


def _make_manifest_file(tmp_path: Path, *, n_cal: int = 8, n_int: int = 4, n_donor: int = 4, n_val: int = 4) -> Path:
    man = build_synthetic_dev_manifest_v80(n_cal=n_cal, n_int=n_int, n_donor=n_donor, n_val=n_val)
    mp = tmp_path / "syn_stage1b_dev.json"
    export_dev_only_manifest_v80(
        cal_train=man["splits"]["cal_train"],
        internal_val=man["splits"]["internal_val_sel"] + man["splits"]["internal_val_diag"],
        donor_screen_val=man["splits"]["donor_screen_val"],
        functional_val=man["splits"]["functional_val"],
        wt2_train=man["splits"]["wt2_train"],
        wt2_val=man["splits"]["wt2_val"],
        output_path=mp,
    )
    return mp


def test_stage1b_static_hygiene_pinned_triton_digest_and_ozaki_order() -> None:
    """Verify AST hygiene, <=600L limits, AGPL headers, locked Triton SHA-256 & Ozaki pre-import order."""
    actual_sha = hashlib.sha256(TRITON_BYTE_GKD_KERNEL_SRC.encode("utf-8")).hexdigest()
    assert actual_sha == PINNED_TRITON_SHA256
    pin = cfg_mod.verify_triton_byte_gkd_digest_v80()
    assert pin["ok"] is True
    assert pin["actual_sha256"] == PINNED_TRITON_SHA256

    src_files = sorted(STAGE1B_DIR.glob("*.py"))
    assert len(src_files) == 17
    assert FACADE_PATH.is_file()
    facade_lines = FACADE_PATH.read_text(encoding="utf-8").splitlines()
    assert len(facade_lines) < 250
    hdr_start = 1 if facade_lines and facade_lines[0].startswith("#!") else 0
    assert tuple(facade_lines[hdr_start : hdr_start + 4]) == EXPECTED_LICENSE_HEADER

    forbidden_modules = {"numpy", "datasets"}
    for path in src_files:
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert len(lines) <= 600, f"{path.name} exceeded 600 lines ({len(lines)})"
        assert tuple(lines[:4]) == EXPECTED_LICENSE_HEADER, f"{path.name} missing exact AGPLv3 header"
        assert "# pragma: no cover" not in text
        assert "torch.linalg" not in text
        assert "aten.nonzero" not in text
        assert "skill_porting" not in text
        assert "preexec_fn" not in text
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Assert), f"Bare assert found in {path.name}"
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_modules
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_modules

    # Fresh subprocess confirms pre-import Ozaki FP64 env configuration before torch import
    env = dict(os.environ)
    env.pop("CUBLAS_EMULATE_DOUBLE_PRECISION", None)
    env.pop("CUBLAS_EMULATION_STRATEGY", None)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-Werror",
            "-c",
            (
                "import os, chord_v80.skill_discovery.stage1b as m; "
                "assert os.environ['CUBLAS_EMULATE_DOUBLE_PRECISION'] == '1'; "
                "assert os.environ['CUBLAS_EMULATION_STRATEGY'] == 'performant'; "
                "assert m.verify_triton_byte_gkd_digest_v80()['ok']"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_stage1b_config_validation_and_admission_plan() -> None:
    """Exercise Stage1BConfigV80 validation guards, #1563 Gram floor & 4-step admission shedding."""
    cfg = cfg_mod.Stage1BConfigV80()
    cfg.validate()
    assert cfg.exact_gram_dim_limit == 4096 and cfg.effective_gram_dim_limit() == 4096
    assert cfg_mod.Stage1BConfigV80(exact_gram_dim_limit=128, max_census_gram_dim=64).effective_gram_dim_limit() == 3072
    d = cfg.to_dict()
    assert d["regime"] == "full" and d["exact_gram_dim_limit"] == 4096
    assert cli_mod.build_stage1b_arg_parser_v80().parse_args([]).exact_gram_dim_limit == 4096

    bad_configs = [
        {"regime": "invalid"},
        {"rank": True},
        {"rank": 0},
        {"rank": 8, "tc_rank_pad": 4},
        {"source_ffn_layers": (), "recip_ffn_layers": ()},
        {"source_ffn_layers": (1, 2), "recip_ffn_layers": (1,)},
        {"n_train_steps": 4, "eval_checkpoints": (0, 2)},
        {"learning_rate": 1e-5, "min_lr": 2e-5},
        {"learning_rate": float("nan")},
        {"learning_rate": 0.0},
        {"learning_rate": True},
        {"prose_ppl_val_cap": 0.9},
        {"gkd_jsd_beta": 1.5},
        {"dose_grid": ()},
        {"tangent_alphas": (0.0, 0.5)},
    ]
    for kw in bad_configs:
        with pytest.raises(ValueError):
            cfg_mod.Stage1BConfigV80(**kw).validate()

    # 1. Full admission with ample budget
    p_ok = cfg_mod.select_stage1b_admission_plan_v80(
        t_fixed_sec=60.0,
        stage_unit_costs_sec={"eval": (4, 10.0)},
        t_sandbox_sec=10.0,
        t_report_sec=5.0,
        optional_stage_costs_sec={
            "mixer_controls": 100.0,
            "k7_byte": 100.0,
            "short_ablations": 50.0,
            "exploratory_alignments": 20.0,
        },
        measured_peak_vram_gib=12.0,
        k7_coresident_vram_gib=18.0,
        cfg=cfg,
    )
    assert p_ok["admitted"] is True
    assert p_ok["run_k7_byte"] is True and p_ok["dropped_optional_stages"] == []

    # 2. VRAM shedding of k7_byte + sequential wall shedding of remaining optional stages
    p_shed = cfg_mod.select_stage1b_admission_plan_v80(
        t_fixed_sec=2800.0,
        stage_unit_costs_sec={"eval": (1, 100.0)},
        t_sandbox_sec=10.0,
        t_report_sec=5.0,
        optional_stage_costs_sec={
            "mixer_controls": 300.0,
            "k7_byte": 300.0,
            "short_ablations": 200.0,
            "exploratory_alignments": 150.0,
        },
        measured_peak_vram_gib=15.0,
        k7_coresident_vram_gib=21.5,
        cfg=cfg,
    )
    assert p_shed["admitted"] is True
    assert p_shed["run_k7_byte"] is False
    assert "k7_byte_vram_exceeded" in p_shed["dropped_optional_stages"]
    assert "mixer_controls" in p_shed["dropped_optional_stages"]
    assert p_shed["run_mixer_controls"] is False

    # 3. Fail-closed rejection when mandatory core exceeds wall OR measured VRAM exceeds cap
    p_rej = cfg_mod.select_stage1b_admission_plan_v80(
        t_fixed_sec=3500.0,
        stage_unit_costs_sec={"eval": (1, 100.0)},
        t_sandbox_sec=5.0,
        t_report_sec=5.0,
        optional_stage_costs_sec={},
        measured_peak_vram_gib=22.0,
        cfg=cfg,
    )
    assert p_rej["admitted"] is False
    assert p_rej["action"] == "fail_closed_feasibility_report"
    assert len(p_rej["untestable_hypotheses"]) == 2


def test_stage1b_panels_subdivision_tokenizer_parity_and_complete_packing() -> None:
    """Verify leak-free subdivision, duplicate-group preservation, tokenizer parity & masked packing."""
    man = build_synthetic_dev_manifest_v80(n_cal=12, n_int=4, n_donor=4, n_val=4)
    # Inject a duplicate prompt+code pair in cal_train with distinct task_id to verify group preservation
    dup = dict(man["splits"]["cal_train"][0])
    dup["task_id"] = "syn_cal_dup_999"
    man["splits"]["cal_train"].append(dup)
    sub = pan_mod.subdivide_stage1b_dev_manifest_v80(man, seed=7, source_train_n=6, source_sel_n=2, prose_train_n=4)
    sp = sub["splits"]
    assert sub["exposure_ledger"]["functional_test_physically_absent"] is True
    # Original and duplicate MUST land in the exact same sub-split
    orig_id = str(man["splits"]["cal_train"][0]["task_id"])
    buckets_containing = [
        name
        for name in ("source_train", "source_sel", "recip_cal")
        if orig_id in {str(r["task_id"]) for r in sp[name]}
    ]
    dup_buckets = [
        name
        for name in ("source_train", "source_sel", "recip_cal")
        if "syn_cal_dup_999" in {str(r["task_id"]) for r in sp[name]}
    ]
    assert buckets_containing == dup_buckets and len(buckets_containing) == 1

    # B02 witnesses: prompt-only duplicate, code-only duplicate, exact 128/16/130 sizes & normalized prose grouping
    cal_274 = [
        {"task_id": i, "prompt": f"Solve task {i}", "code": f"def f{i}():\n    return {i}\n", "test_list": []}
        for i in range(274)
    ]
    cal_274[1]["prompt"] = cal_274[0]["prompt"]  # same prompt, different code!
    cal_274[3]["code"] = cal_274[2]["code"]  # same code, different prompt!
    wt2_256 = [f"Unique prose document number {i}." for i in range(254)] + [
        "  Duplicate   PROSE doc  ",
        "duplicate prose doc",
    ]
    man_274 = {
        "splits": {
            **man["splits"],
            "cal_train": cal_274,
            "wt2_train": wt2_256,
        }
    }
    sub_274 = pan_mod.subdivide_stage1b_dev_manifest_v80(man_274, seed=11)
    sp_274 = sub_274["splits"]
    assert (len(sp_274["source_train"]), len(sp_274["source_sel"]), len(sp_274["recip_cal"])) == (128, 16, 130)
    for pair_ids in (("0", "1"), ("2", "3")):
        s_pair = [
            nm
            for nm in ("source_train", "source_sel", "recip_cal")
            if pair_ids[0] in {str(r["task_id"]) for r in sp_274[nm]}
        ]
        s_pair2 = [
            nm
            for nm in ("source_train", "source_sel", "recip_cal")
            if pair_ids[1] in {str(r["task_id"]) for r in sp_274[nm]}
        ]
        assert s_pair == s_pair2
    # Normalized-identical prose docs MUST NOT straddle prose_train and prose_sel
    in_tr = sum(1 for d in sp_274["prose_train"] if "duplicate" in d.lower())
    in_sel = sum(1 for d in sp_274["prose_sel"] if "duplicate" in d.lower())
    assert (in_tr == 2 and in_sel == 0) or (in_tr == 0 and in_sel == 2)

    # B02 Round 3 witness: 90 triplets + 4 singletons (= 274) MUST pack exact 128/16/130 via joint 2D subset-sum DP!
    cal_triplets: list[dict[str, Any]] = []
    for gi in range(90):
        for k in range(3):
            cal_triplets.append(
                {"task_id": f"tri_{gi}_{k}", "prompt": f"def tri_{gi}(x):\n", "code": f"    return x + {gi}\n"}
            )
    for si in range(4):
        cal_triplets.append(
            {"task_id": f"sng_{si}", "prompt": f"def sng_{si}(x):\n", "code": f"    return x * {si + 1}\n"}
        )
    man_tri = {"splits": {**man["splits"], "cal_train": cal_triplets, "wt2_train": wt2_256}}
    sp_tri = pan_mod.subdivide_stage1b_dev_manifest_v80(man_tri, seed=13)["splits"]
    assert (len(sp_tri["source_train"]), len(sp_tri["source_sel"]), len(sp_tri["recip_cal"])) == (128, 16, 130)
    for gi in range(90):
        buckets = {
            nm
            for nm in ("source_train", "source_sel", "recip_cal")
            if any(str(r["task_id"]).startswith(f"tri_{gi}_") for r in sp_tri[nm])
        }
        assert len(buckets) == 1
    # Infeasible duplicate fixture (91 triplets + 1 singleton = 274 -> 128 == 2 mod 3 impossible!) MUST fail closed!
    cal_infeas: list[dict[str, Any]] = []
    for gi in range(91):
        for k in range(3):
            cal_infeas.append(
                {"task_id": f"inf_{gi}_{k}", "prompt": f"def inf_{gi}(x):\n", "code": f"    return x + {gi}\n"}
            )
    cal_infeas.append({"task_id": "inf_s0", "prompt": "def inf_s0(x):\n", "code": "    return 0\n"})
    with pytest.raises(ValueError, match="No exact atomic cal_train partition"):
        pan_mod.subdivide_stage1b_dev_manifest_v80(
            {"splits": {**man["splits"], "cal_train": cal_infeas, "wt2_train": wt2_256}}, seed=13
        )

    # Negative guards on subdivision
    with pytest.raises(ValueError, match="splits"):
        pan_mod.subdivide_stage1b_dev_manifest_v80({})
    bad_forb = {"splits": {**man["splits"], "functional_test": []}}
    with pytest.raises(ValueError, match="Forbidden"):
        pan_mod.subdivide_stage1b_dev_manifest_v80(bad_forb)
    bad_inv = {"splits": {k: v for k, v in man["splits"].items() if k != "wt2_val"}}
    with pytest.raises(ValueError, match="Unexpected split inventory"):
        pan_mod.subdivide_stage1b_dev_manifest_v80(bad_inv)
    bad_ov = {
        "splits": {
            **man["splits"],
            "functional_val": [dict(man["splits"]["cal_train"][0])],
        }
    }
    with pytest.raises(ValueError, match="overlap"):
        pan_mod.subdivide_stage1b_dev_manifest_v80(bad_ov)
    bad_tiny = {"splits": {**man["splits"], "cal_train": man["splits"]["cal_train"][:2]}}
    with pytest.raises(ValueError, match=">= 3"):
        pan_mod.subdivide_stage1b_dev_manifest_v80(bad_tiny)
    bad_wt2_tiny = {"splits": {**man["splits"], "wt2_train": ["only one doc"]}}
    with pytest.raises(ValueError, match="wt2_train must have >= 2"):
        pan_mod.subdivide_stage1b_dev_manifest_v80(bad_wt2_tiny)
    all_dup_wt2 = {"splits": {**man["splits"], "wt2_train": ["same doc", "  SAME   DOC  "]}}
    with pytest.raises(ValueError, match="No exact atomic wt2_train partition"):
        pan_mod.subdivide_stage1b_dev_manifest_v80(all_dup_wt2)
    # All identical cal_train rows -> single duplicate group cannot populate 3 nonempty splits
    all_dup = {
        "splits": {
            **man["splits"],
            "cal_train": [{**man["splits"]["cal_train"][0], "task_id": f"d{i}"} for i in range(4)],
        }
    }
    with pytest.raises(ValueError, match="No exact atomic cal_train partition"):
        pan_mod.subdivide_stage1b_dev_manifest_v80(all_dup)

    # Tokenizer parity & B08 Round 3 fail-closed serialized-tokenizer enforcement
    tok_a = SyntheticByteTokenizerV80(vocab_size=130, offset=0)
    tok_b = SyntheticByteTokenizerV80(vocab_size=130, offset=0)
    tok_c = SyntheticByteTokenizerV80(vocab_size=130, offset=3)
    # Default (live path): synthetic tokenizers WITHOUT tokenizer.json or backend_tokenizer MUST fail closed!
    with pytest.raises(ValueError, match="authentic serialized tokenizer specs"):
        pan_mod.verify_identical_tokenizers_v80(tok_a, tok_b, vocab_size_teacher=130, vocab_size_student=130)
    res_tok = pan_mod.verify_identical_tokenizers_v80(
        tok_a, tok_b, vocab_size_teacher=130, vocab_size_student=130, allow_synthetic_probe_fallback=True
    )
    assert res_tok["identical"] is True and len(res_tok["student_tokenizer_sha256"]) == 64
    res_pin = pan_mod.verify_identical_tokenizers_v80(
        tok_a, tok_b, expected_tokenizer_sha256=res_tok["student_tokenizer_sha256"], allow_synthetic_probe_fallback=True
    )
    assert res_pin["pinned_sha256_verified"] is True
    with pytest.raises(ValueError, match="pinned expected_tokenizer_sha256"):
        pan_mod.verify_identical_tokenizers_v80(
            tok_a, tok_b, expected_tokenizer_sha256="0" * 64, allow_synthetic_probe_fallback=True
        )
    with pytest.raises(ValueError, match="vocab_size"):
        pan_mod.verify_identical_tokenizers_v80(tok_a, tok_b, vocab_size_teacher=130, vocab_size_student=128)
    with pytest.raises(ValueError, match="probe"):
        pan_mod.verify_identical_tokenizers_v80(tok_a, tok_c)

    class _MockVocabTok:
        def __init__(
            self,
            vocab: dict[str, int],
            eos: int = 0,
            specials: list[int] | None = None,
            backend_json: str | None = None,
            tok_file: Path | None = None,
        ) -> None:
            self._v = vocab
            self.vocab_size = len(vocab)
            self.eos_token_id = eos
            self.bos_token_id = None
            self.pad_token_id = 1
            self.all_special_ids = [0, 1] if specials is None else specials
            if backend_json is not None:
                self.backend_tokenizer = types.SimpleNamespace(to_str=lambda: backend_json)
            if tok_file is not None:
                self.init_kwargs = {"tokenizer_file": str(tok_file)}

        def get_vocab(self) -> dict[str, int]:
            return dict(self._v)

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            return [0]

    t1 = _MockVocabTok({"a": 0, "b": 1})
    t2 = _MockVocabTok({"a": 0, "b": 1})
    t3 = _MockVocabTok({"a": 0, "c": 1})
    t4 = _MockVocabTok({"a": 0, "b": 1}, eos=1)
    t5 = _MockVocabTok({"a": 0, "b": 1}, specials=[0])
    t_b1 = _MockVocabTok({"a": 0, "b": 1}, backend_json='{"merges":["a b"]}')
    t_b1_dup = _MockVocabTok({"a": 0, "b": 1}, backend_json='{"merges":["a b"]}')
    t_b2 = _MockVocabTok({"a": 0, "b": 1}, backend_json='{"merges":["b a"]}')
    # Without backend_tokenizer/tokenizer.json -> rejected unless allow_synthetic_probe_fallback=True
    with pytest.raises(ValueError, match="authentic serialized tokenizer specs"):
        pan_mod.verify_identical_tokenizers_v80(t1, t2)
    assert pan_mod.verify_identical_tokenizers_v80(t1, t2, allow_synthetic_probe_fallback=True)["identical"] is True
    # Authentic serialized backend_tokenizer JSON passes with default allow_synthetic_probe_fallback=False!
    assert pan_mod.verify_identical_tokenizers_v80(t_b1, t_b1_dup)["identical"] is True
    with pytest.raises(ValueError, match="mapping mismatch"):
        pan_mod.verify_identical_tokenizers_v80(t1, t3)
    with pytest.raises(ValueError, match="eos_token_id"):
        pan_mod.verify_identical_tokenizers_v80(t1, t4)
    with pytest.raises(ValueError, match="all_special_ids"):
        pan_mod.verify_identical_tokenizers_v80(t1, t5)
    # B08: Same vocab & probes, DIFFERENT backend merges -> MUST reject via canonical digest!
    with pytest.raises(ValueError, match="canonical digest mismatch"):
        pan_mod.verify_identical_tokenizers_v80(t_b1, t_b2)

    # B03 witnesses: completion "xy" AND already EOS-terminated over-length completion MUST BOTH preserve EOS!
    dev = torch.device("cpu")
    pk_b03 = pan_mod.pack_complete_code_buckets_v80(
        [("p", "xy")], tok_a, device=dev, max_prompt_tokens=8, max_completion_tokens=2, append_eos=True, bucket_step=2,
    )
    assert pk_b03["truncation_events"] == 1 and pk_b03["eos_events"] == 1
    assert int(pk_b03["input_ids"][0, 2].item()) == int(tok_a.eos_token_id)

    class _PreEosTok:
        vocab_size = 16
        eos_token_id = 15
        pad_token_id = 0

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            return [1, 2, 3, 4, 15] if text == "c_eos" else [5]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "x"

    pk_pre_eos = pan_mod.pack_complete_code_buckets_v80(
        [("p", "c_eos")], _PreEosTok(), device=dev, max_prompt_tokens=8, max_completion_tokens=3,
        append_eos=True, bucket_step=2, raw_bytes_map={i: b"a" for i in range(15)},
    )
    assert pk_pre_eos["truncation_events"] == 1 and pk_pre_eos["eos_events"] == 1
    assert pk_pre_eos["input_ids"][0, :4].tolist() == [5, 1, 2, 15]
    pk_no_room = pan_mod.pack_complete_code_buckets_v80(
        [("p", "xy")], tok_a, device=dev, max_prompt_tokens=8, max_completion_tokens=0, append_eos=True, bucket_step=2,
    )
    assert pk_no_room["truncation_events"] == 1 and pk_no_room["eos_events"] == 0
    pk_no_eos = pan_mod.pack_complete_code_buckets_v80(
        [("longprompt", "longcomp")], tok_a, device=dev, max_prompt_tokens=3, max_completion_tokens=3, append_eos=False,
    )
    assert pk_no_eos["truncation_events"] == 1 and pk_no_eos["eos_events"] == 0
    with pytest.raises(ValueError, match="complete-history"):
        pan_mod.pack_complete_code_buckets_v80(
            [("longprompt", "longcomp")], tok_a, device=dev,
            max_prompt_tokens=3, max_completion_tokens=3, append_eos=False, fail_on_truncation=True,
        )
    rb_list = extract_token_raw_bytes_v80(tok_a, 130)
    rb_dict: dict[int, bytes | None] = {i: b for i, b in enumerate(rb_list)}
    rb_dict[5] = None  # force unmappable byte event
    pairs = [("def f(x):\n", "    return x + 1\n"), ("def g():\n", "    return 2\n"), ("", "")]
    pk = pan_mod.pack_complete_code_buckets_v80(
        pairs, tok_a, device=dev, max_prompt_tokens=64, max_completion_tokens=64,
        max_scored_positions=4, append_eos=True, bucket_step=16, raw_bytes_map=rb_dict,
    )
    assert pk["eos_events"] == 3 and pk["truncation_events"] == 0
    assert pk["scored_tokens"] > 0 and pk["scored_bytes"] > 0
    # HT subsampling: sum of interior weights == len(interior), final EOS weight == 1.0
    assert pk["completion_mask"][0].sum().item() == pytest.approx(float(pk["full_completion_mask"][0].sum().item()))

    # Truncation fail-closed vs counting
    with pytest.raises(ValueError, match="complete-history"):
        pan_mod.pack_complete_code_buckets_v80(
            [("def long_prompt_header(a, b, c):\n", "    return a + b + c\n")],
            tok_a, device=dev, max_prompt_tokens=4, max_completion_tokens=4, fail_on_truncation=True,
        )
    pk_tr = pan_mod.pack_complete_code_buckets_v80(
        [("def long_prompt_header(a, b, c):\n", "    return a + b + c\n")],
        tok_a, device=dev, max_prompt_tokens=4, max_completion_tokens=4, fail_on_truncation=False,
        raw_bytes_map=rb_list,
    )
    assert pk_tr["truncation_events"] == 1
    assert pan_mod._lookup_raw_bytes(None, 0) is None
    with pytest.raises(ValueError):
        pan_mod.pack_complete_code_buckets_v80([], tok_a, device=dev)
    with pytest.raises(ValueError):
        pan_mod.make_balanced_stage1b_batches_v80([], tok_a, batch_size=2, device=dev)

    # Masked padding with ZERO tail wraparound: 3 examples with batch_size=2 -> 2nd batch has 1 padded row (mask=0)
    batches, st = pan_mod.make_balanced_stage1b_batches_v80(
        pairs, tok_a, batch_size=2, device=dev, raw_bytes_map=rb_list,
    )
    assert st["n_examples"] == 3 and st["n_batches"] == 2
    assert float(batches[1][2][1].sum().item()) == 0.0
    assert int(batches[1][3][1].sum().item()) == 0


def test_full_input_lora_adapter_spectral_metrics_placement_and_rollback() -> None:
    """Verify FP32-master LoRA, TC pad masking, exact 147,456 params, O(r^2 d) SVD & rollback."""
    torch.manual_seed(0)
    # Exact Qwen3.5-0.8B 4-layer active param count check: 4 * 8 * (3584 + 1024) == 147,456
    q_lin = nn.Linear(3584, 1024, bias=False)
    q_ad = fia_mod.FullInputLoRAAdapterV80(q_lin, rank=8, tc_rank_pad=16, seed=1)
    assert 4 * q_ad.active_param_count() == 147456

    # Exact forward + zero pad-column leakage + exact O(r^2 d) spectral metrics vs dense SVD
    base = nn.Linear(12, 8, bias=True)
    init_a = torch.randn(12, 3) * 0.1
    init_b = torch.randn(8, 3) * 0.1
    ad = fia_mod.FullInputLoRAAdapterV80(base, rank=3, tc_rank_pad=8, alpha=0.75, init_a=init_a, init_b=init_b)
    x = torch.randn(5, 12)
    y0 = ad(x)
    y_ref = base(x) + 0.75 * ((x @ init_a) @ init_b.T)
    assert float((y0 - y_ref).abs().max().item()) < 1e-6

    # Perturbing TC pad columns [rank:tc_rank_pad] must cause EXACT 0.0 change and 0.0 pad grad!
    with torch.no_grad():
        ad.factor_a[:, 3:] = 999.0
        ad.factor_b[:, 3:] = -777.0
    y1 = ad(x)
    assert float((y1 - y0).abs().max().item()) == 0.0
    y1.sum().backward()
    assert ad.factor_a.grad is not None and float(ad.factor_a.grad[:, 3:].abs().max().item()) == 0.0
    assert ad.factor_b.grad is not None and float(ad.factor_b.grad[:, 3:].abs().max().item()) == 0.0

    spec = ad.spectral_metrics_f64()
    assert bool(spec["ok"].item())
    delta_w = 0.75 * (init_b.to(torch.float64) @ init_a.to(torch.float64).T)
    sv_ref = torch.linalg.svdvals(delta_w)[:3]
    sv_got = torch.sort(spec["singular_values"], descending=True).values
    assert float((sv_got - sv_ref).abs().max().item()) < 1e-11
    frob_ref = float(torch.sqrt((delta_w * delta_w).sum()).item())
    assert abs(float(spec["frob_norm"].item()) - frob_ref) < 1e-11

    # Zero-B init gives zero frob_norm and zero effective_rank
    ad_z = fia_mod.FullInputLoRAAdapterV80(base, rank=2, tc_rank_pad=4)
    spec_z = ad_z.spectral_metrics_f64()
    assert float(spec_z["frob_norm"].item()) == 0.0 and float(spec_z["effective_rank"].item()) == 0.0

    # Validation guards on FullInputLoRAAdapterV80
    with pytest.raises(ValueError):
        fia_mod.FullInputLoRAAdapterV80(nn.Identity(), rank=2)
    with pytest.raises(ValueError):
        fia_mod.FullInputLoRAAdapterV80(base, rank=99)
    with pytest.raises(ValueError):
        fia_mod.FullInputLoRAAdapterV80(base, rank=2, init_a=torch.zeros(5, 2))
    with pytest.raises(ValueError):
        fia_mod.FullInputLoRAAdapterV80(base, rank=2, init_b=torch.zeros(5, 2))

    # Placement controls across hybrid & dense models + transactional attach/detach/snapshot/restore
    mod_hyb = SyntheticCausalModelV80(64, 8, 16, [True, False, True, False], seed=1)
    mod_dns = SyntheticCausalModelV80(64, 8, 16, [False, False], seed=2)
    mod_gdn = SyntheticCausalModelV80(64, 8, 16, [True, True], seed=3)
    assert fia_mod.select_stage1b_placement_sites_v80(mod_hyb, mode="ffn_primary", requested_layers=(1, 3)) == [
        (1, "ffn"), (3, "ffn")
    ]
    assert len(fia_mod.select_stage1b_placement_sites_v80(mod_hyb, mode="ffn_primary")) >= 1
    assert fia_mod.select_stage1b_placement_sites_v80(mod_hyb, mode="gdn_mixer") == [(0, "mixer"), (2, "mixer")]
    assert fia_mod.select_stage1b_placement_sites_v80(mod_hyb, mode="full_attn_mixer") == [(1, "mixer"), (3, "mixer")]
    assert len(fia_mod.select_stage1b_placement_sites_v80(mod_hyb, mode="both_boundary")) == 6
    with pytest.raises(ValueError):
        fia_mod.select_stage1b_placement_sites_v80(mod_dns, mode="gdn_mixer")
    with pytest.raises(ValueError):
        fia_mod.select_stage1b_placement_sites_v80(mod_gdn, mode="full_attn_mixer")
    with pytest.raises(ValueError):
        fia_mod.select_stage1b_placement_sites_v80(mod_hyb, mode="unknown")

    # Transactional rollback if a later site fails
    orig_l0_down = mod_hyb.layers[0].down_proj
    with pytest.raises(ValueError):
        fia_mod.attach_full_input_lora_v80(mod_hyb, [(0, "ffn"), (1, "bad_branch")], rank=2)
    assert mod_hyb.layers[0].down_proj is orig_l0_down

    ids = torch.randint(2, 60, (2, 6))
    with torch.no_grad():
        h_before = mod_hyb.forward_hidden(ids).clone()
    ads, rb = fia_mod.attach_full_input_lora_v80(
        mod_hyb, [(0, "ffn"), (1, "mixer")], rank=2, tc_rank_pad=4,
        init_factors={(0, "ffn"): (torch.randn(16, 2) * 0.05, torch.randn(8, 2) * 0.05)},
    )
    fia_mod.assert_only_stage1b_adapters_trainable_v80(mod_hyb, ads)
    snap = fia_mod.snapshot_lora_state_v80(ads)
    with torch.no_grad():
        ads[(0, "ffn")].factor_b.fill_(5.0)
        ads[(0, "ffn")].alpha = 2.0
    fia_mod.restore_lora_state_v80(ads, snap)
    assert ads[(0, "ffn")].alpha == 1.0
    # Guard checks on assert_only_stage1b_adapters_trainable_v80
    mod_hyb.embed_tokens.weight.requires_grad_(True)
    with pytest.raises(RuntimeError, match="Non-adapter"):
        fia_mod.assert_only_stage1b_adapters_trainable_v80(mod_hyb, ads)
    mod_hyb.embed_tokens.weight.requires_grad_(False)
    ads[(0, "ffn")].factor_a.requires_grad_(False)
    with pytest.raises(RuntimeError, match="requires_grad=False"):
        fia_mod.assert_only_stage1b_adapters_trainable_v80(mod_hyb, ads)
    fia_mod.detach_full_input_lora_v80(rb)
    with torch.no_grad():
        h_after = mod_hyb.forward_hidden(ids)
    assert float((h_after - h_before).abs().max().item()) == 0.0


def test_tiled_token_kd_exact_fwd_bwd_width_mismatch_and_chain_rule() -> None:
    """Certify exact fwd+bwd parity vs dense autograd (d_T != d_S) and token-vs-byte chain identity."""
    torch.manual_seed(42)
    m_rows, v_sz, d_s, d_t = 7, 37, 8, 12
    h_s0 = torch.randn(m_rows, d_s, dtype=torch.float64)
    h_t = torch.randn(m_rows, d_t, dtype=torch.float64)
    w_s = torch.randn(v_sz, d_s, dtype=torch.float64) * 0.3
    w_t = torch.randn(v_sz, d_t, dtype=torch.float64) * 0.3
    b_s = torch.randn(v_sz, dtype=torch.float64) * 0.2
    b_t = torch.randn(v_sz, dtype=torch.float64) * 0.2
    msk = torch.tensor([1.0, 0.5, 0.0, 2.0, 1.0, 0.0, 1.5], dtype=torch.float64)

    def _dense_ref(
        hs: torch.Tensor, ws: torch.Tensor, bs: torch.Tensor | None, obj: str, beta: float, norm_jsd: bool
    ) -> torch.Tensor:
        zs = hs @ ws.T + (bs if bs is not None else 0.0)
        zt = h_t @ w_t.T + (b_t if bs is not None else 0.0)
        lq = torch.log_softmax(zs, dim=-1)
        lp = torch.log_softmax(zt, dim=-1)
        q, p = torch.exp(lq), torch.exp(lp)
        if obj == "fwd_kl":
            div = (p * (lp - lq)).sum(dim=-1)
        elif obj == "rev_kl":
            div = (q * (lq - lp)).sum(dim=-1)
        else:
            lm = torch.logaddexp(lp + math.log(beta), lq + math.log(1.0 - beta))
            div = beta * (p * (lp - lm)).sum(dim=-1) + (1.0 - beta) * (q * (lq - lm)).sum(dim=-1)
            if norm_jsd:
                div = div / (1.0 - beta)
        return (div * msk).sum() / msk.sum()

    # B01 witness: exact fwd + bwd parity for h_student, w_student, AND b_student across ALL 3 objectives!
    for obj, beta, norm_jsd, use_bias in (
        ("fwd_kl", 0.9, True, True),
        ("rev_kl", 0.9, True, False),
        ("jsd", 0.9, True, True),
        ("jsd", 0.7, False, False),
    ):
        hs_t, hs_r = h_s0.clone().requires_grad_(True), h_s0.clone().requires_grad_(True)
        ws_t, ws_r = w_s.clone().requires_grad_(True), w_s.clone().requires_grad_(True)
        bs_t = b_s.clone().requires_grad_(True) if use_bias else None
        bs_r = b_s.clone().requires_grad_(True) if use_bias else None
        loss_t = kd_mod.tiled_token_kd_loss_v80(
            hs_t, h_t, ws_t, w_t, b_student=bs_t, b_teacher=b_t if use_bias else None,
            row_mask=msk, objective=obj, beta=beta, normalize_jsd=norm_jsd, row_tile_size=3, vocab_tile_size=11,
        )
        loss_r = _dense_ref(hs_r, ws_r, bs_r, obj, beta, norm_jsd)
        loss_t.backward()
        loss_r.backward()
        assert abs(float(loss_t.item()) - float(loss_r.item())) < 1e-11
        assert hs_t.grad is not None and hs_r.grad is not None
        assert float((hs_t.grad - hs_r.grad).abs().max().item()) < 1e-11
        assert ws_t.grad is not None and ws_r.grad is not None
        assert float((ws_t.grad - ws_r.grad).abs().max().item()) < 1e-11
        if use_bias:
            assert bs_t is not None and bs_r is not None and bs_t.grad is not None and bs_r.grad is not None
            assert float((bs_t.grad - bs_r.grad).abs().max().item()) < 1e-11

    # Also test frozen h_student with trainable w_student (needs_h=False, needs_w=True)
    ws_only = w_s.clone().requires_grad_(True)
    kd_mod.tiled_token_kd_loss_v80(
        h_s0.detach(), h_t, ws_only, w_t, row_mask=msk, objective="rev_kl", row_tile_size=3, vocab_tile_size=11,
    ).backward()
    assert ws_only.grad is not None and float(ws_only.grad.abs().max().item()) > 0.0

    # Identical distributions -> exact 0 KL; all-zero mask -> 0 loss & 0 grad
    zero_kl = kd_mod.tiled_token_kd_loss_v80(
        h_s0, h_s0, w_s, w_s, objective="fwd_kl", row_tile_size=3, vocab_tile_size=11
    )
    assert abs(float(zero_kl.item())) < 1e-13
    hs_z = h_s0.clone().requires_grad_(True)
    loss_z = kd_mod.tiled_token_kd_loss_v80(
        hs_z, h_t, w_s, w_t, row_mask=torch.zeros(m_rows), objective="rev_kl", row_tile_size=3, vocab_tile_size=11,
    )
    loss_z.backward()
    assert float(loss_z.item()) == 0.0 and hs_z.grad is not None and float(hs_z.grad.abs().max().item()) == 0.0

    # Validation errors
    with pytest.raises(ValueError):
        kd_mod.tiled_token_kd_loss_v80(torch.zeros(4), h_t, w_s, w_t)
    with pytest.raises(ValueError):
        kd_mod.tiled_token_kd_loss_v80(h_s0[:2], h_t, w_s, w_t)
    with pytest.raises(ValueError):
        kd_mod.tiled_token_kd_loss_v80(h_s0, h_t, w_s[:5], w_t)
    with pytest.raises(ValueError):
        kd_mod.tiled_token_kd_loss_v80(h_s0, h_t, w_s, w_t, objective="bad")
    with pytest.raises(ValueError):
        kd_mod.tiled_token_kd_loss_v80(h_s0, h_t, w_s, w_t, objective="jsd", beta=1.0)

    # Exact token-vs-byte chain rule decomposition (rev_kl & fwd_kl + 5 syntax classes + empty edge)
    bkt = torch.arange(v_sz, dtype=torch.int64) % 4  # intentionally many tokens per byte bucket!
    cls_ids = torch.arange(m_rows, dtype=torch.int64) % 5
    for direction in ("rev_kl", "fwd_kl"):
        ch = kd_mod.compute_token_vs_byte_chain_decomp_v80(
            h_s0, h_t, w_s, w_t, bkt, b_student=b_s, b_teacher=b_t,
            row_mask=msk, syntax_class_ids=cls_ids, direction=direction, row_tile_size=3, vocab_tile_size=11,
        )
        assert bool(ch["ok"].item())
        assert float(ch["chain_identity_err_max"].item()) < 1e-12
        assert float(ch["hidden_tail_frac"].item()) > 0.0
        assert len(ch["per_class"]) == 5
    ch_empty = kd_mod.compute_token_vs_byte_chain_decomp_v80(
        h_s0[:0], h_t[:0], w_s, w_t, bkt, direction="rev_kl",
    )
    assert bool(ch_empty["ok"].item()) and float(ch_empty["full_kl_mean"].item()) == 0.0
    with pytest.raises(ValueError):
        kd_mod.compute_token_vs_byte_chain_decomp_v80(h_s0, h_t, w_s, w_t, bkt, direction="bad")


def test_prose_trust_region_and_syntax_margin_hinge_exact_grad() -> None:
    """Test primal-dual prose controller, selection safeguards, 5 syntax classes & hinge gradients."""
    ctrl = ptr_mod.ProseTrustRegionControllerV80(
        kl_target=0.004, ppl_ratio_cap=1.01, lambda_init=4.0, mu_init=2.0, dual_max=10.0, dual_step=1.0, ema_decay=0.5,
    )
    s1 = ctrl.update(0.012, 0.05)  # above target -> both duals climb
    assert s1["lambda_kl"] > 4.0 and s1["mu_nll"] > 2.0
    s2 = ctrl.update(0.0, 0.0)  # EMA decays -> duals step cleanly
    assert ctrl.state_dict()["n_updates"] == 2 and s2["ema_kl"] < s1["ema_kl"]
    # B10 witness: on-device update_tensor matches host math & ignores non-finite observations
    ctrl_t = ptr_mod.ProseTrustRegionControllerV80(
        kl_target=0.004, ppl_ratio_cap=1.01, lambda_init=4.0, mu_init=2.0, dual_max=10.0, dual_step=1.0, ema_decay=0.5,
    )
    ctrl_t.update_tensor(torch.tensor(0.012, dtype=torch.float64), torch.tensor(0.05, dtype=torch.float64))
    ctrl_t.update_tensor(torch.tensor(0.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64))
    assert ctrl_t.state_dict()["lambda_kl"] == pytest.approx(s2["lambda_kl"])
    prev_lam = ctrl_t.state_dict()["lambda_kl"]
    ctrl_t.update_tensor(torch.tensor(float("nan"), dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64))
    assert ctrl_t.state_dict()["lambda_kl"] == pytest.approx(prev_lam)
    with pytest.raises(ValueError):
        ctrl.update(float("nan"), 0.0)
    with pytest.raises(ValueError):
        ptr_mod.ProseTrustRegionControllerV80(kl_target=0.0)
    with pytest.raises(ValueError):
        ptr_mod.ProseTrustRegionControllerV80(ema_decay=1.0)

    # Exact prose trust losses (zero update -> 0 KL, nonzero update, Tensor ref_nll, MSE ablation)
    torch.manual_seed(5)
    h_ref = torch.randn(4, 6, dtype=torch.float64)
    w = torch.randn(19, 6, dtype=torch.float64) * 0.4
    tgt = torch.tensor([0, 3, 5, 7], dtype=torch.int64)
    msk = torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=torch.float64)
    z0 = ptr_mod.compute_exact_prose_trust_losses_v80(
        h_ref, h_ref, tgt, msk, w, ref_nll_scalar=torch.tensor(99.0), row_tile_size=2, vocab_tile_size=7,
    )
    assert abs(float(z0["prose_kl"].item())) < 1e-13 and float(z0["prose_nll_delta"].item()) == 0.0
    mse_ab = ptr_mod.compute_exact_prose_trust_losses_v80(
        h_ref + 0.1, h_ref, tgt, msk, w, ref_nll_scalar=1.0, use_mse_ablation=True,
    )
    assert float(mse_ab["prose_kl"].item()) == 0.0 and float(mse_ab["reg_loss"].item()) > 0.0

    # Selection safeguards pass & all 5 rejection branches
    ok_sg = ptr_mod.evaluate_selection_safeguards_v80(
        prose_kl_sel=0.002, prose_ppl_ratio_sel=1.005, newly_invalid_syntax_sel=0,
        code_ppl_ratio_sel=1.01, params_finite=True,
    )
    assert ok_sg["feasible"] is True
    bad_sg = ptr_mod.evaluate_selection_safeguards_v80(
        prose_kl_sel=0.02, prose_ppl_ratio_sel=1.05, newly_invalid_syntax_sel=1,
        code_ppl_ratio_sel=1.2, params_finite=False,
    )
    assert bad_sg["feasible"] is False and len(bad_sg["rejection_reasons"]) == 5

    # Structural syntax classes (all 5 classes + list & dict raw_bytes_map)
    rb_map = {0: None, 1: b"\n", 2: b":", 3: b"def", 4: b"foo", 5: None}
    cls_t, sm = syn_mod.classify_syntax_token_classes_v80(
        torch.tensor([[0, 1, 2, 3, 4, 5]]), rb_map, eos_token_id=0,
    )
    assert cls_t[0].tolist() == [4, 1, 2, 3, 0, 0]
    assert sm[0].tolist() == [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    rb_seq: list[bytes | None] = [None, b"  ", b"(", b"return", b"x"]
    cls_s, _ = syn_mod.classify_syntax_token_classes_v80(torch.tensor([0, 1, 2, 3, 4, 99]), rb_seq, eos_token_id=0)
    assert cls_s.tolist() == [4, 1, 2, 3, 0, 0]
    with pytest.raises(ValueError):
        syn_mod.classify_syntax_token_classes_v80(torch.tensor([0]), None)

    # B10 witness: masked -100 winner ID must NOT raise IndexError & must produce exact 0.0 grad!
    pre = syn_mod.precompute_pristine_syntax_margins_v80(
        h_ref, w, msk, margin_cap=0.5, row_tile_size=2, vocab_tile_size=6,
    )
    win_m100 = pre["winner_ids"].clone()
    win_m100[0] = -100
    h_m100 = (-h_ref).clone().requires_grad_(True)
    loss_m100 = syn_mod.chunked_syntax_margin_hinge_loss_v80(
        h_m100, win_m100, torch.full_like(pre["hinge_targets"], 2.0), pre["structural_mask"],
        w, row_tile_size=2, vocab_tile_size=6,
    )
    loss_m100.backward()
    assert h_m100.grad is not None and float(h_m100.grad[0].abs().max().item()) == 0.0
    # No perturbation -> margin == pristine_margin >= 0.5*margin >= tau -> exact 0.0 hinge loss
    loss_same = syn_mod.chunked_syntax_margin_hinge_loss_v80(
        h_ref, pre["winner_ids"], pre["hinge_targets"], pre["structural_mask"], w, row_tile_size=2, vocab_tile_size=6,
    )
    assert float(loss_same.item()) == 0.0

    # Large perturbation so hinge is active -> exact finite-difference gradient parity!
    h_pert = (-h_ref + 0.05).clone().requires_grad_(True)
    b_v = torch.randn(19, dtype=torch.float64) * 0.1
    loss_p = syn_mod.chunked_syntax_margin_hinge_loss_v80(
        h_pert, pre["winner_ids"], torch.full_like(pre["hinge_targets"], 2.0), pre["structural_mask"],
        w, lm_bias=b_v, row_tile_size=2, vocab_tile_size=6,
    )
    loss_p.backward()
    assert h_pert.grad is not None
    eps = 1e-6
    fd = torch.zeros_like(h_pert)
    with torch.no_grad():
        for i in range(h_pert.shape[0]):
            for j in range(h_pert.shape[1]):
                hp, hm = h_pert.detach().clone(), h_pert.detach().clone()
                hp[i, j] += eps
                hm[i, j] -= eps
                lp = syn_mod.chunked_syntax_margin_hinge_loss_v80(
                    hp, pre["winner_ids"], torch.full_like(pre["hinge_targets"], 2.0), pre["structural_mask"],
                    w, lm_bias=b_v, row_tile_size=2, vocab_tile_size=6,
                )
                lm = syn_mod.chunked_syntax_margin_hinge_loss_v80(
                    hm, pre["winner_ids"], torch.full_like(pre["hinge_targets"], 2.0), pre["structural_mask"],
                    w, lm_bias=b_v, row_tile_size=2, vocab_tile_size=6,
                )
                fd[i, j] = (lp - lm) / (2.0 * eps)
    assert float((h_pert.grad - fd).abs().max().item()) < 1e-6
    with pytest.raises(ValueError):
        syn_mod.precompute_pristine_syntax_margins_v80(torch.zeros(4), w, msk)
    with pytest.raises(ValueError):
        syn_mod.chunked_syntax_margin_hinge_loss_v80(
            torch.zeros(4), pre["winner_ids"], pre["hinge_targets"], pre["structural_mask"], w,
        )


def test_tangent_observatory_and_local_transport_rank8_and_nulls() -> None:
    """Verify Fisher norm exactness, tangent convergence/barrier, rank-8 tail cancellation & nulls."""
    torch.manual_seed(9)
    h0 = torch.randn(5, 6, dtype=torch.float64)
    dh = torch.randn(5, 6, dtype=torch.float64) * 0.2
    w = torch.randn(23, 6, dtype=torch.float64) * 0.3
    b = torch.randn(23, dtype=torch.float64) * 0.1
    msk = torch.tensor([1.0, 2.0, 0.0, 1.0, 0.5], dtype=torch.float64)

    fn_got = tan_mod.compute_output_fisher_norm_v80(
        h0, dh, w, lm_bias=b, row_mask=msk, row_tile_size=2, vocab_tile_size=7,
    )
    p0 = torch.softmax(h0 @ w.T + b, dim=-1)
    dz = dh @ w.T
    mean_dz = (p0 * dz).sum(dim=-1, keepdim=True)
    var_ref = (p0 * ((dz - mean_dz) ** 2)).sum(dim=-1)
    fn_ref = torch.sqrt((var_ref * msk).sum() / msk.sum())
    assert abs(float(fn_got.item()) - float(fn_ref.item())) < 1e-12
    assert float(tan_mod.compute_output_fisher_norm_v80(h0, dh, w, row_mask=torch.zeros(5)).item()) == 0.0
    with pytest.raises(ValueError):
        tan_mod.compute_output_fisher_norm_v80(h0, dh[:2], w)

    # Tangent observatory: exact linear -> 0 barrier & 0 tangent error; nonlinear -> barrier > 0; zero -> unresolved
    class _DummyAd:
        def __init__(self) -> None:
            self.alpha = 1.0

    ad = _DummyAd()
    lin_res = tan_mod.measure_fisher_tangent_and_barrier_v80(
        lambda: (h0 + ad.alpha * dh, torch.tensor(2.0 - 0.5 * ad.alpha, dtype=torch.float64)),
        [ad], w, lm_bias=b, alphas=(0.0, 0.5, 1.0), row_tile_size=2, vocab_tile_size=7,
    )
    assert lin_res["deriv_converged"] is True and lin_res["unresolved"] is False
    assert lin_res["max_tangent_error_fisher"] < 1e-9 and lin_res["interpolation_barrier"] == 0.0
    assert ad.alpha == 1.0

    nl_res = tan_mod.measure_fisher_tangent_and_barrier_v80(
        lambda: (
            h0 + ad.alpha * dh + (ad.alpha ** 2) * (0.5 * dh),
            torch.tensor(2.0 + 0.4 * ad.alpha * (1.0 - ad.alpha), dtype=torch.float64),
        ),
        [ad], w, alphas=(0.0, 0.5, 1.0), row_tile_size=2, vocab_tile_size=7,
    )
    assert nl_res["interpolation_barrier"] > 0.05 and nl_res["max_tangent_error_fisher"] > 0.1

    unres = tan_mod.measure_fisher_tangent_and_barrier_v80(
        lambda: (h0, torch.tensor(1.0, dtype=torch.float64)), [ad], w, alphas=(0.0, 1.0),
    )
    assert unres["unresolved"] is True and unres["deriv_converged"] is False
    with pytest.raises(ValueError):
        tan_mod.measure_fisher_tangent_and_barrier_v80(lambda: (h0, torch.tensor(0.0)), [], w)
    with pytest.raises(ValueError):
        tan_mod.measure_fisher_tangent_and_barrier_v80(lambda: (h0, torch.tensor(0.0)), [ad], w, h_step=0.0)

    # Signed log-prob agreement & relative branch RMS dose
    sd_v = torch.tensor([1.0, -2.0, 0.5, 0.25], dtype=torch.float64)
    ag_pos = tan_mod.measure_signed_logprob_agreement_v80(sd_v, 2.0 * sd_v)
    assert abs(float(ag_pos["weighted_cosine"].item()) - 1.0) < 1e-12
    assert abs(float(ag_pos["sign_agreement"].item()) - 1.0) < 1e-12
    ag_neg = tan_mod.measure_signed_logprob_agreement_v80(sd_v, -sd_v, weights=torch.ones(4))
    assert abs(float(ag_neg["weighted_cosine"].item()) + 1.0) < 1e-12
    assert float(ag_neg["sign_agreement"].item()) == 0.0
    with pytest.raises(ValueError):
        tan_mod.measure_signed_logprob_agreement_v80(sd_v, sd_v[:2])

    dose = tan_mod.calibrate_relative_branch_rms_dose_v80(h0, h0 * 0.2, target_dose=0.05, row_mask=msk)
    assert abs(float(dose["current_dose"].item()) - 0.2) < 1e-12
    assert abs(float(dose["scale_to_target"].item()) - 0.25) < 1e-12
    with pytest.raises(ValueError):
        tan_mod.calibrate_relative_branch_rms_dose_v80(h0, h0[:2], target_dose=0.01)
    with pytest.raises(ValueError):
        tan_mod.calibrate_relative_branch_rms_dose_v80(h0, h0, target_dose=0.0)

    # Per-site alignment (exploratory True & False), sample-count invariance, rank-r tail cancellation & nulls
    hb_c, hr_c = torch.randn(20, 8, dtype=torch.float64), torch.randn(20, 6, dtype=torch.float64)
    hb_d, hr_d = torch.randn(10, 8, dtype=torch.float64), torch.randn(10, 6, dtype=torch.float64)
    al_full = lt_mod.fit_per_site_alignments_v80(
        {0: hb_c}, {1: hr_c}, {0: hb_d}, {1: hr_d}, [(0, 1)], include_exploratory=True,
    )
    e01 = al_full[(0, 1)]
    assert e01["ok"] is True and "ridge_heldout_err" in e01 and "cca_heldout_err" in e01
    al_min = lt_mod.fit_per_site_alignments_v80(
        {0: hb_c}, {1: hr_c}, {0: hb_d}, {1: hr_d}, [(0, 1)], include_exploratory=False,
    )
    assert "ridge_heldout_err" not in al_min[(0, 1)]

    # Noiseless rank-2 map -> e_rank(2) cancels to < 1e-10 AND duplicating rows gives identical w_full!
    xc = torch.randn(24, 10, dtype=torch.float64)
    xp = torch.randn(16, 10, dtype=torch.float64)
    a_true = torch.randn(10, 2, dtype=torch.float64) * 0.3
    b_true = torch.randn(6, 2, dtype=torch.float64) * 0.3
    yc = (xc @ a_true) @ b_true.T
    f1 = lt_mod.fit_sample_normalized_transport_v80(
        xc, yc, xp, x_code_diag=xc[:8], y_code_diag=yc[:8], rank=2, lambda_prose=0.0, rho=1e-10,
        exact_gram_dim_limit=32, proj_dim_diagnostic=6,
    )
    f2 = lt_mod.fit_sample_normalized_transport_v80(
        torch.cat([xc, xc], dim=0), torch.cat([yc, yc], dim=0), xp,
        rank=2, lambda_prose=0.0, rho=1e-10, prose_row_weights=torch.ones(16), exact_gram_dim_limit=32,
    )
    assert bool(f1["ok"].item()) and float(f1["obstructions"]["cal_full"]["e_rank"].item()) < 1e-10
    assert "heldout_full" in f1["obstructions"] and "heldout_full" not in f2["obstructions"]
    assert float((f1["w_full"] - f2["w_full"]).abs().max().item()) < 1e-7
    with pytest.raises(ValueError):
        lt_mod.fit_sample_normalized_transport_v80(torch.zeros(4), yc, xp)

    idc = lt_mod.verify_source_identity_and_refit_v80(xc, xp, a_true, b_true, rank=2, exact_gram_dim_limit=32)
    assert bool(idc["identity_ok"].item()) and bool(idc["refit_ok"].item())
    assert float(idc["refit_e_rank"].item()) < 1e-10
    # B05 witness: zero/degenerate adapter MUST fail both identity/refit and dose-matched bundle ok!
    idc_zero = lt_mod.verify_source_identity_and_refit_v80(
        xc, xp, a_true, torch.zeros_like(b_true), rank=2, exact_gram_dim_limit=32,
    )
    assert (not bool(idc_zero["identity_ok"].item())) and (not bool(idc_zero["refit_ok"].item()))
    bnd_zero = lt_mod.build_dose_matched_transport_and_nulls_v80(
        {(1, "ffn"): {"factor_a": a_true, "factor_b": torch.zeros_like(b_true)}},
        {(1, "ffn"): torch.randn(24, 6, dtype=torch.float64)},
        {(1, "ffn"): xc},
        target_dose=0.01,
    )
    assert bnd_zero["ok"] is False
    with pytest.raises(ValueError):
        lt_mod.build_dose_matched_transport_and_nulls_v80({}, {}, {}, target_dose=0.01)

    bundle = lt_mod.build_dose_matched_transport_and_nulls_v80(
        {(1, "ffn"): f1}, {(1, "ffn"): torch.randn(24, 6, dtype=torch.float64)}, {(1, "ffn"): xc},
        target_dose=0.01, null_seeds=(101, 202, 303), rms_tol=0.05,
    )
    assert bundle["ok"] is True
    assert bundle["site_telemetry"]["1:ffn"]["achieved_dose"] == pytest.approx(0.01, rel=0.05)
    assert bundle["site_telemetry"]["1:ffn"]["null_max_bf16_rel_rms_diff"] <= 0.05


def test_stage1b_exact_blocked_cholesky_woodbury_parity_and_live_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Certify R1-01..R1-10: <1e-12 parity, 2-level obstruction, Gaussian subspace, BF16 gate & VRAM."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    from chord_v80.numerics import triton_eigh as te_mod
    from chord_v80.skill_discovery import vocab_graph_cache as vgc_mod
    from chord_v80.skill_discovery.functional_transport import (
        decompose_fixed_feature_obstruction_v80,
        fit_rank_r_protected_projection_v80,
    )
    from chord_v80.skill_discovery.stage1b import local_linalg as ll_mod
    from chord_v80.skill_discovery.stage1b import regime1_stage as r1_mod

    torch.manual_seed(2026)

    # 1. Multi-block FP64 Cholesky, CUDAGraph capture/replay (R1-07), invalid-input sanitization (R1-08/R1-10)
    for n_m, b_sz in ((45, 16), (45, 32)):
        raw = torch.randn(n_m, n_m, dtype=torch.float64)
        spd = raw.T @ raw + 0.25 * torch.eye(n_m, dtype=torch.float64)
        rhs = torch.randn(n_m, 7, dtype=torch.float64)
        ref_x = torch.linalg.solve(spd, rhs)
        mat_ip = spd.clone()
        invs, ok_c = lt_mod.cholesky_factor_inplace_f64(mat_ip, block_size=b_sz)
        assert bool(ok_c.item())
        # Upper-triangle NaN poisoning after factorization must yield bitwise-identical solve (R1-10)
        got_x0 = lt_mod.cholesky_solve_factored_f64(mat_ip, invs, rhs, block_size=b_sz)
        mat_poison = mat_ip.clone()
        mat_poison[torch.triu(torch.ones((n_m, n_m), dtype=torch.bool), diagonal=1)] = float("nan")
        got_x1 = lt_mod.cholesky_solve_factored_f64(mat_poison, invs, rhs, block_size=b_sz)
        assert torch.equal(got_x0, got_x1)
        assert float((got_x0 - ref_x).abs().max().item()) < 1e-12

    # R1-08 witnesses: indefinite, singular [[2,2],[2,2]], slightly indef [[2,2],[2,2-eps]], NaN, asym -> finite 0!
    for bad_m in (
        torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64),
        torch.tensor([[2.0, 2.0], [2.0, 2.0]], dtype=torch.float64),
        torch.tensor([[2.0, 2.0], [2.0, 1.9999999999999998]], dtype=torch.float64),
        torch.tensor([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64),
        torch.tensor([[1.0, float("nan")], [float("nan"), 1.0]], dtype=torch.float64),
        torch.tensor([[1.0, 100.0], [0.0, 1.0]], dtype=torch.float64),
    ):
        m_w = bad_m.clone()
        invs_b, ok_b = lt_mod.cholesky_factor_inplace_f64(m_w, block_size=16)
        sol_b = lt_mod.cholesky_solve_factored_f64(m_w, invs_b, torch.ones((m_w.shape[0], 2), dtype=torch.float64))
        assert not bool(ok_b.item())
        assert bool(torch.isfinite(m_w).all().item()) and bool(torch.isfinite(sol_b).all().item())
        assert float(sol_b.abs().max().item()) == 0.0
    invs_ok, _ = lt_mod.cholesky_factor_inplace_f64(torch.eye(4, dtype=torch.float64), block_size=16)
    sol_nr = lt_mod.cholesky_solve_factored_f64(
        torch.eye(4, dtype=torch.float64), invs_ok, torch.full((4, 1), float("nan"), dtype=torch.float64)
    )
    assert bool(torch.isfinite(sol_nr).all().item()) and float(sol_nr.abs().max().item()) == 0.0

    # R1-07 witness: simulated CUDAGraph capture + 1-launch replay + clear_chol_panel_graph_cache_v80
    cap_cnt = [0]
    rep_cnt = [0]

    class _SimGraph:
        def __init__(self) -> None:
            self._fn: Any = None

        def replay(self) -> None:
            rep_cnt[0] += 1

    @contextlib.contextmanager
    def _sim_graph_ctx(_g: _SimGraph, pool: Any = None, stream: Any = None):
        cap_cnt[0] += 1
        yield

    spd20 = torch.eye(20, dtype=torch.float64) * 2.0
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(ll_mod, "_can_capture_chol_graph", lambda _t: True)
        mp_ctx.setattr(torch.cuda, "synchronize", lambda _d=None: None)
        mp_ctx.setattr(torch.cuda, "CUDAGraph", _SimGraph)
        mp_ctx.setattr(torch.cuda, "graph", _sim_graph_ctx)
        l_g1, inv_g1, ok_g1 = lt_mod._chol_block_cached_f64(spd20)
        l_g2, inv_g2, ok_g2 = lt_mod._chol_block_cached_f64(spd20)
        assert bool(ok_g1.item()) and bool(ok_g2.item()) and cap_cnt[0] == 1 and rep_cnt[0] == 2
        assert torch.allclose(l_g1, l_g2) and torch.allclose(inv_g1, inv_g2)
        assert len(lt_mod._CHOL_PANEL_GRAPH_CACHE) == 1
        # R1-07 exact retained static tensor byte ceiling (3*m^2*8 + 9 bytes/entry) & hit-before-eviction!
        ent_20 = next(iter(lt_mod._CHOL_PANEL_GRAPH_CACHE.values()))
        assert ll_mod._chol_entry_bytes(ent_20) == 3 * 20 * 20 * 8 + 9
        # Replaying an existing cached entry at exact capacity MUST NOT evict or recapture!
        old_cap = cap_cnt[0]
        mp_ctx.setattr(ll_mod, "_MAX_CHOL_GRAPH_CACHE_BYTES", 3 * 20 * 20 * 8 + 9)
        l_g3, _, ok_g3 = lt_mod._chol_block_cached_f64(spd20)
        assert bool(ok_g3.item()) and cap_cnt[0] == old_cap and torch.allclose(l_g3, l_g1)
        mp_ctx.setattr(ll_mod, "_MAX_CHOL_GRAPH_CACHE_BYTES", 32 * 1024 * 1024)
        # Astra Round-3 24-panel sequence (235..256 + 205 + 171): MUST NEVER exceed 32 MiB actual static bytes!
        lt_mod.clear_chol_panel_graph_cache_v80()
        for pm in list(range(235, 257)) + [205, 171]:
            needed = 3 * pm * pm * 8 + 9
            ll_mod._evict_chol_graph_cache_bytes(needed)
            lt_mod._CHOL_PANEL_GRAPH_CACHE[(pm, "cpu")] = {
                "in": (torch.empty((pm, pm), dtype=torch.float64), torch.empty((), dtype=torch.float64)),
                "out": (
                    torch.empty((pm, pm), dtype=torch.float64),
                    torch.empty((pm, pm), dtype=torch.float64),
                    torch.empty((), dtype=torch.bool),
                ),
            }
            tot_b = sum(ll_mod._chol_entry_bytes(e) for e in lt_mod._CHOL_PANEL_GRAPH_CACHE.values())
            assert tot_b <= 32 * 1024 * 1024
        ll_mod._evict_chol_graph_cache_bytes(ll_mod._MAX_CHOL_GRAPH_CACHE_BYTES)
        assert len(lt_mod._CHOL_PANEL_GRAPH_CACHE) == 0
        lt_mod.clear_chol_panel_graph_cache_v80()
        assert len(lt_mod._CHOL_PANEL_GRAPH_CACHE) == 0

    # 2. Strict <1e-12 differential parity vs Stage 1A + R1-04 small-ridge rank-def & ill-cond balance witnesses
    parity_specs = [
        ("woodbury_gen", 18, 10, 40, 10, 4, 1.5, 1e-2, False),
        ("primal_gen", 28, 16, 20, 8, 4, 1.5, 1e-2, False),
        ("refit_woodbury", 20, 10, 36, 8, 4, 0.0, 1e-10, False),
        ("refit_primal", 36, 10, 20, 8, 4, 0.0, 1e-10, False),
        ("weighted_prose", 18, 12, 38, 8, 3, 2.0, 1e-2, True),
    ]
    for _lbl, n_c, n_p, d_in, d_out, r_k, lam_p, rho_v, use_w in parity_specs:
        xc = torch.randn(n_c, d_in, dtype=torch.float64)
        xp = torch.randn(n_p, d_in, dtype=torch.float64)
        if lam_p == 0.0:
            yc = (xc @ torch.randn(d_in, r_k, dtype=torch.float64)) @ torch.randn(d_out, r_k, dtype=torch.float64).T
        else:
            yc = torch.randn(n_c, d_out, dtype=torch.float64)
        p_w = torch.linspace(0.5, 2.5, n_p, dtype=torch.float64) if use_w else None
        got = lt_mod.fit_sample_normalized_transport_v80(
            xc, yc, xp, x_code_diag=xc[:8], y_code_diag=yc[:8],
            rank=r_k, lambda_prose=lam_p, rho=rho_v, prose_row_weights=p_w,
            exact_gram_dim_limit=64, proj_dim_diagnostic=min(12, d_in),
        )
        inv_sc = 1.0 / math.sqrt(float(n_c))
        xc_n, yc_n = xc * inv_sc, yc * inv_sc
        norm_pw: torch.Tensor | None = (p_w / p_w.sum().clamp_min(1.0)) if p_w is not None else None
        xp_ref = xp if p_w is not None else (xp / math.sqrt(float(n_p)))
        ref = fit_rank_r_protected_projection_v80(
            xc_n, yc_n, xp_ref, rank=r_k, input_subspace_dim=d_in,
            lambda_prose=lam_p, rho=rho_v, prose_row_weights=norm_pw,
            obstruction_ranks=(r_k,), exact_gram_dim_limit=64,
        )
        assert bool(got["ok"].item()) and bool(ref["ok"].item())
        assert float((got["w_full"] - ref["w_full"]).abs().max().item()) < 1e-12
        fa_n = float(torch.sqrt((got["factor_a"] ** 2).sum()).item())
        fb_n = float(torch.sqrt((got["factor_b"] ** 2).sum()).item())
        assert abs(fa_n - fb_n) < 1e-12
        for k_m in ("e_access", "e_fit", "e_fit_excess"):
            assert abs(
                float(got["obstructions"]["cal_full"][k_m].item()) - float(ref["obstruction_projected"][k_m].item())
            ) < 1e-11
        assert abs(
            float(got["obstructions"]["cal_full"]["e_rank"].item())
            - float(ref["obstruction_projected"]["e_rank"][r_k].item())
        ) < 1e-11

    # R1-04 exact Astra reproducers: dual rank-def, primal repeated cols, ill-cond balance & Cholesky fallback!
    xc_dr = torch.tensor([[7.0, 0.0, 0.0], [7.0, 0.0, 0.0]], dtype=torch.float64)
    yc_dr = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    s_dr = lt_mod._solve_exact_g_metric_rank_r_f64(xc_dr, yc_dr, xc_dr[:0], rank=1, lambda_prose=0.0, rho=1e-10)
    assert bool(s_dr["ok"].item()) and abs(float(s_dr["w_full"][0, 0].item()) - 7.0 / (98.0 + 1e-10)) < 1e-14
    xc_pr = torch.tensor([[7.0, 7.0], [3.0, 3.0], [1.0, 1.0]], dtype=torch.float64)
    yc_pr = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float64)
    s_pr = lt_mod._solve_exact_g_metric_rank_r_f64(xc_pr, yc_pr, xc_pr[:0], rank=1, lambda_prose=0.0, rho=1e-10)
    assert bool(s_pr["ok"].item()) and abs(float(s_pr["w_full"][0, 0].item()) - 16.0 / (118.0 + 1e-10)) < 1e-11
    # R1-04 Round-2 Astra primal nullspace 1/rho amplification witness: [[7,7,0],[3,3,1],[1,1,0]] -> equal coeffs!
    xc_pn = torch.tensor([[7.0, 7.0, 0.0], [3.0, 3.0, 1.0], [1.0, 1.0, 0.0]], dtype=torch.float64)
    s_pn = lt_mod._solve_exact_g_metric_rank_r_f64(xc_pn, yc_pr, xc_pn[:0], rank=1, lambda_prose=0.0, rho=1e-10)
    assert bool(s_pn["ok"].item())
    assert abs(float(s_pn["w_full"][0, 0].item()) - float(s_pn["w_full"][1, 0].item())) < 1e-13
    assert abs(float(s_pn["w_full"][0, 0].item()) - 0.1000000000041) < 1e-10
    # R1-04 Round-3 Astra scaled repeated-column witness: [[7,7,0],[3,3,1e-6],[1,1,0]], rho=1e-10 (primal & dual)!
    xc_sc = torch.tensor([[7.0, 7.0, 0.0], [3.0, 3.0, 1e-6], [1.0, 1.0, 0.0]], dtype=torch.float64)
    s_sc_p = lt_mod._solve_exact_g_metric_rank_r_f64(xc_sc, yc_pr, xc_sc[:0], rank=1, lambda_prose=0.0, rho=1e-10)
    assert bool(s_sc_p["ok"].item())
    assert abs(float(s_sc_p["w_full"][0, 0].item()) - float(s_sc_p["w_full"][1, 0].item())) < 1e-13
    assert abs(float(s_sc_p["w_full"][0, 0].item()) - 0.135294117646944) < 1e-11
    xc_sc_d = torch.cat([xc_sc, torch.zeros((3, 2), dtype=torch.float64)], dim=1)
    s_sc_d = lt_mod._solve_exact_g_metric_rank_r_f64(xc_sc_d, yc_pr, xc_sc_d[:0], rank=1, lambda_prose=0.0, rho=1e-10)
    assert bool(s_sc_d["ok"].item())
    assert abs(float(s_sc_d["w_full"][0, 0].item()) - float(s_sc_d["w_full"][1, 0].item())) < 1e-13
    assert abs(float(s_sc_d["w_full"][0, 0].item()) - 0.135294117646944) < 1e-11
    # R1-04 Round-3 Cholesky fallback fails closed on 1/8-scaled embedded rank-deficient primal & dual witnesses!
    for fb_dual in (False, True):
        x_fb = torch.eye(16, 17 if fb_dual else 16, dtype=torch.float64)
        x_fb[:3, :3] = xc_pn / 8.0
        y_fb = torch.zeros((16, 1), dtype=torch.float64)
        y_fb[:3] = yc_pr
        s_fb_bad = lt_mod._solve_exact_g_metric_rank_r_f64(
            x_fb, y_fb, x_fb[:0], rank=1, lambda_prose=0.0, rho=1e-10, eigh_dim_limit=1
        )
        assert not bool(s_fb_bad["ok"].item())
    # R1-04 Round-4 Astra near-collinear kappa=1.55e11 witness: posterior w_cert MUST fail closed (primal & dual)!
    xc_nc = torch.tensor(
        [[7.0, 7.0, 7.0], [3.0, 3.0, 3.0 + 2.0**-33], [2.0, 2.0, 2.0]], dtype=torch.float64
    )
    s_nc_p = lt_mod._solve_exact_g_metric_rank_r_f64(xc_nc, yc_pr, xc_nc[:0], rank=1, lambda_prose=0.0, rho=1e-10)
    assert not bool(s_nc_p["ok"].item())
    xc_nc_d = torch.cat([xc_nc, torch.zeros((3, 2), dtype=torch.float64)], dim=1)
    s_nc_d = lt_mod._solve_exact_g_metric_rank_r_f64(xc_nc_d, yc_pr, xc_nc_d[:0], rank=1, lambda_prose=0.0, rho=1e-10)
    assert not bool(s_nc_d["ok"].item())
    # R1-04 Round-4 distributed-null Cholesky fallback (primal, dual & white-box orthogonal-to-8-probes) MUST fail!
    n_dn = 36
    for fb_dual in (False, True):
        x_dn = torch.eye(n_dn, n_dn + int(fb_dual), dtype=torch.float64)
        x_dn[1:, 1:n_dn] -= 1.0 / float(n_dn - 1)
        y_dn = torch.ones((n_dn, 1), dtype=torch.float64)
        y_dn[1::2] = 2.0
        s_dn = lt_mod._solve_exact_g_metric_rank_r_f64(
            x_dn, y_dn, x_dn[:0], rank=1, lambda_prose=0.0, rho=1e-10, eigh_dim_limit=1, block_size=16
        )
        assert not bool(s_dn["ok"].item())
    # White-box adversary: distributed null vector orthogonal to ALL 8 fixed structural probes!
    idx_dn = torch.arange(n_dn, dtype=torch.float64)
    p_8 = torch.cat(
        [
            torch.ones((n_dn, 1), dtype=torch.float64),
            torch.where((torch.arange(n_dn) % 2) == 0, 1.0, -1.0).to(torch.float64).unsqueeze(1),
            torch.where(torch.arange(n_dn) == (n_dn - 1), 1.0, 0.0).to(torch.float64).unsqueeze(1),
        ]
        + [torch.cos((idx_dn + 0.5) * (float(k_c) * math.pi / n_dn)).unsqueeze(1) for k_c in range(1, 6)],
        dim=1,
    )
    q_8, _ = torch.linalg.qr(p_8)
    w_wb = torch.cos((idx_dn + 0.5) * (7.0 * math.pi / n_dn))
    w_wb = w_wb - q_8 @ (q_8.T @ w_wb)
    w_wb = w_wb / torch.linalg.norm(w_wb)
    x_wb = torch.eye(n_dn, dtype=torch.float64) - torch.outer(w_wb, w_wb)
    y_wb = torch.ones((n_dn, 1), dtype=torch.float64) + 0.1 * w_wb.unsqueeze(1)
    s_wb = lt_mod._solve_exact_g_metric_rank_r_f64(
        x_wb, y_wb, x_wb[:0], rank=1, lambda_prose=0.0, rho=1e-10, eigh_dim_limit=1, block_size=16
    )
    assert not bool(s_wb["ok"].item())
    # Clean identity Cholesky fallback passes with cond=1.0 even at rho=1e-10!
    s_fb_id = lt_mod._solve_exact_g_metric_rank_r_f64(
        torch.eye(8, dtype=torch.float64), torch.ones((8, 1), dtype=torch.float64),
        torch.empty((0, 8), dtype=torch.float64), rank=1, lambda_prose=0.0, rho=1e-10, eigh_dim_limit=1,
    )
    assert bool(s_fb_id["ok"].item())
    # R1-06 output-side d_out > 4096 guard in _solve_exact_g_metric_rank_r_f64 fails closed BEFORE allocation!
    with FakeTensorMode(), pytest.raises(ValueError, match="4096"):
        lt_mod._solve_exact_g_metric_rank_r_f64(
            torch.empty((8, 8), device="cuda:0", dtype=torch.float64),
            torch.empty((8, 4097), device="cuda:0", dtype=torch.float64),
            torch.empty((0, 8), device="cuda:0", dtype=torch.float64),
            rank=2, lambda_prose=0.0, rho=1e-2,
        )
    xc_ib = torch.diag(torch.tensor([10000.0, 1e-5], dtype=torch.float64))
    yc_ib = torch.tensor([[1.0, -0.5], [math.sqrt(2.0), math.sqrt(2.0) / 2.0]], dtype=torch.float64)
    s_ib = lt_mod._solve_exact_g_metric_rank_r_f64(xc_ib, yc_ib, xc_ib[:0], rank=2, lambda_prose=0.0, rho=1e-10)
    assert bool(s_ib["ok"].item()) and float(s_ib["factor_balance_err"].item()) < 1e-12
    assert float(s_ib["factor_recon_err"].item()) < 1e-12
    # Exercise Cholesky fallback branch (eigh_dim_limit=1) in both dual and primal modes with prose
    s_cd = lt_mod._solve_exact_g_metric_rank_r_f64(
        torch.randn(6, 12, dtype=torch.float64), torch.randn(6, 4, dtype=torch.float64),
        torch.randn(4, 12, dtype=torch.float64), rank=2, lambda_prose=1.0, rho=1e-2, eigh_dim_limit=1,
    )
    s_cp = lt_mod._solve_exact_g_metric_rank_r_f64(
        torch.randn(12, 6, dtype=torch.float64), torch.randn(12, 4, dtype=torch.float64),
        torch.randn(6, 6, dtype=torch.float64), rank=2, lambda_prose=1.0, rho=1e-2, eigh_dim_limit=1,
    )
    assert bool(s_cd["ok"].item()) and bool(s_cp["ok"].item())

    # 3. Validation guards + R1-06 config cap <= 4096
    with pytest.raises(ValueError):
        cfg_mod.Stage1BConfigV80(exact_gram_dim_limit=8960).validate()
    with pytest.raises(ValueError):
        cfg_mod.Stage1BConfigV80(max_census_gram_dim=8960).validate()
    assert cfg_mod.Stage1BConfigV80(exact_gram_dim_limit=8960).effective_gram_dim_limit() == 4096
    x_ok = torch.randn(6, 8, dtype=torch.float64)
    y_ok = torch.randn(6, 4, dtype=torch.float64)
    for bad_args, bad_kw in (
        ((x_ok[:0], y_ok[:0], x_ok), {}),
        ((x_ok, y_ok[:4], x_ok), {}),
        ((x_ok, y_ok, torch.randn(4, 7, dtype=torch.float64)), {}),
        ((x_ok, y_ok, x_ok), {"rho": 0.0}),
        ((x_ok, y_ok, x_ok), {"lambda_prose": -1.0}),
        ((x_ok, y_ok, x_ok), {"prose_row_weights": torch.ones(3)}),
        ((x_ok, y_ok, torch.empty((6, 8), device="meta")), {}),
    ):
        with pytest.raises(ValueError):
            lt_mod.fit_sample_normalized_transport_v80(*bad_args, **bad_kw)

    # 4. R1-02 witnesses: geometric & power-law spectra to 1e-12, eye(257,256)@1e-8, diag(1,1e-14), w=1e200!
    for n_m, d_m, mode, end_s, rdef in (
        (24, 40, "geom", 1e-10, False),
        (40, 24, "geom", 1e-10, False),
        (24, 40, "pow", 1e-12, False),
        (40, 24, "pow", 1e-12, False),
        (24, 40, "geom", 1e-4, True),
        (40, 24, "geom", 1e-4, True),
        (8, 12, "geom", 1e-2, False),  # n < d_out (d_out=16)
    ):
        k_m = min(n_m, d_m)
        u_q, _ = torch.linalg.qr(torch.randn(n_m, k_m, dtype=torch.float64))
        v_q, _ = torch.linalg.qr(torch.randn(d_m, k_m, dtype=torch.float64))
        if mode == "geom":
            sv = torch.logspace(0.0, math.log10(end_s), k_m, dtype=torch.float64)
        else:
            p_exp = -math.log(end_s) / math.log(k_m)
            sv = torch.arange(1, k_m + 1, dtype=torch.float64) ** (-p_exp)
        if rdef:
            sv[-6:] = 0.0
        xm = u_q @ torch.diag(sv) @ v_q.T
        if rdef and n_m <= d_m:
            xm[0], xm[1] = 0.0, xm[2]
        d_y = 16 if n_m == 8 else 10
        ym = torch.randn(n_m, d_y, dtype=torch.float64)
        wm = torch.zeros(d_m, d_y, dtype=torch.float64)
        o_got = lt_mod.decompose_obstruction_scalable_f64(xm, ym, rank=4, w_fitted=wm)
        o_ref = decompose_fixed_feature_obstruction_v80(xm, ym, ranks=(4,), w_fitted=wm)
        assert bool(o_got["ok"].item()) and bool(o_ref["ok"].item())
        assert float(o_got["pythagorean_rel_err"].item()) < 1e-10
        assert abs(float(o_got["e_access"].item()) - float(o_ref["e_access"].item())) < 1e-6
        assert abs(float(o_got["e_rank"].item()) - float(o_ref["e_rank"][4].item())) < 1e-6

    # R1-02 Round-2 Astra exact null-vector promotion witness: X^T Y == 0 -> exact e_access == 1.0!
    x_null = torch.tensor([[1.0, 1e-5, 0.0], [2.0, -1e-5, 0.0], [3.0, 0.0, 0.0]], dtype=torch.float64)
    y_null = torch.tensor([[1.0], [1.0], [-1.0]], dtype=torch.float64)
    o_null = lt_mod.decompose_obstruction_scalable_f64(
        x_null, y_null, rank=1, w_fitted=torch.zeros(3, 1, dtype=torch.float64)
    )
    assert bool(o_null["ok"].item()) and float(o_null["e_access"].item()) == pytest.approx(1.0, abs=1e-12)
    assert bool(o_null["is_unrestricted_lower_bound"].item())

    # R1-02 Round-3 Astra 8x8 extension (3x3 embedded in eye(8)): exact e_access == 1.0 + public BF16 fit ok=True!
    x_null8 = torch.eye(8, dtype=torch.float64)
    x_null8[:3, :3] = x_null
    y_null8 = torch.zeros((8, 1), dtype=torch.float64)
    y_null8[:3] = y_null / math.sqrt(3.0)
    o_null8 = lt_mod.decompose_obstruction_scalable_f64(
        x_null8, y_null8, rank=1, w_fitted=torch.zeros((8, 1), dtype=torch.float64)
    )
    assert bool(o_null8["ok"].item()) and float(o_null8["e_access"].item()) == pytest.approx(1.0, abs=1e-12)
    assert bool(o_null8["is_unrestricted_lower_bound"].item())
    f_null8 = lt_mod.fit_sample_normalized_transport_v80(
        x_null8.to(torch.bfloat16), y_null8.to(torch.bfloat16), x_null8[:0].to(torch.bfloat16),
        rank=1, lambda_prose=0.0, rho=1e-10, proj_dim_diagnostic=4,
    )
    assert bool(f_null8["ok"].item())
    assert float(f_null8["obstructions"]["cal_full"]["e_access"].item()) == pytest.approx(1.0, abs=1e-12)
    # R1-02 Round-4 Astra near-collinear kappa=1.55e11 witness: posterior ea_cert MUST fail closed (ok=False)!
    o_nc = lt_mod.decompose_obstruction_scalable_f64(
        xc_nc, yc_pr, rank=1, w_fitted=torch.zeros((3, 1), dtype=torch.float64)
    )
    assert not bool(o_nc["ok"].item())

    # R1-06 input-side AND output-side obstruction cap > 4096 fail closed immediately with ValueError (0 ops)!
    with FakeTensorMode(), pytest.raises(ValueError, match="4096"):
        lt_mod.decompose_obstruction_scalable_f64(
            torch.empty((4097, 8960), device="cuda:0", dtype=torch.bfloat16),
            torch.empty((4097, 8), device="cuda:0", dtype=torch.float64),
            rank=4, w_fitted=torch.empty((8960, 8), device="cuda:0", dtype=torch.float64),
        )
    with FakeTensorMode(), pytest.raises(ValueError, match="4096"):
        lt_mod.decompose_obstruction_scalable_f64(
            torch.empty((8960, 1), device="cuda:0", dtype=torch.bfloat16),
            torch.empty((8960, 8960), device="cuda:0", dtype=torch.float64),
            rank=4, w_fitted=torch.empty((1, 8960), device="cuda:0", dtype=torch.float64),
        )

    x_e8 = torch.eye(41, 40, dtype=torch.float64)
    x_e8[39, 39] = 1e-8
    y_e8 = torch.zeros(41, 1, dtype=torch.float64)
    y_e8[39, 0] = 1.0
    o_e8 = lt_mod.decompose_obstruction_scalable_f64(
        x_e8, y_e8, rank=1, w_fitted=torch.zeros(40, 1, dtype=torch.float64)
    )
    assert bool(o_e8["ok"].item()) and float(o_e8["e_access"].item()) < 1e-12
    x_tr = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1e-14, 0.0]], dtype=torch.float64)
    o_tr = lt_mod.decompose_obstruction_scalable_f64(
        x_tr, torch.eye(2, dtype=torch.float64), rank=1, w_fitted=torch.zeros(3, 2, dtype=torch.float64)
    )
    assert bool(o_tr["numerical_rank_truncated"].item()) and (not bool(o_tr["is_unrestricted_lower_bound"].item()))
    o_inf = lt_mod.decompose_obstruction_scalable_f64(
        torch.eye(2, dtype=torch.float64), torch.eye(2, dtype=torch.float64),
        rank=1, w_fitted=torch.full((2, 2), 1e200, dtype=torch.float64),
    )
    assert not bool(o_inf["ok"].item())
    o_zx = lt_mod.decompose_obstruction_scalable_f64(
        torch.zeros(10, 12, dtype=torch.float64), torch.randn(10, 6, dtype=torch.float64),
        rank=2, w_fitted=torch.zeros(12, 6, dtype=torch.float64),
    )
    assert bool(o_zx["ok"].item()) and float(o_zx["e_access"].item()) == pytest.approx(1.0)
    o_zy = lt_mod.decompose_obstruction_scalable_f64(
        torch.randn(10, 12, dtype=torch.float64), torch.zeros(10, 6, dtype=torch.float64),
        rank=2, w_fitted=torch.zeros(12, 6, dtype=torch.float64),
    )
    assert bool(o_zy["ok"].item()) and float(o_zy["e_access"].item()) == 0.0

    # 5. R1-03 witnesses: exact smaller-Gram dual path (n_eff <= lim < d_in) + above-cap Gaussian + Stiefel!
    d_adv = 96
    idx_d = torch.arange(d_adv, dtype=torch.float64).unsqueeze(0)
    idx_k = torch.arange(0, 25, dtype=torch.float64).unsqueeze(1)
    sc_v = torch.where(
        idx_k == 0.0,
        torch.full((), math.sqrt(1.0 / d_adv), dtype=torch.float64),
        torch.full((), math.sqrt(2.0 / d_adv), dtype=torch.float64),
    )
    dct_rows = torch.cos((idx_d + 0.5) * idx_k * (math.pi / d_adv)) * sc_v
    sv_adv = torch.cat([
        torch.full((15,), 1.5, dtype=torch.float64),
        torch.full((9,), 1.0, dtype=torch.float64),
        torch.tensor([2.5], dtype=torch.float64),
    ])
    x_adv = dct_rows * sv_adv.unsqueeze(1)
    r_dom = dct_rows[24]
    # Exact smaller-Gram routing (R1-03): when n_eff=25 < d_in=96 <= lim=4096, MUST dispatch 25x25 (NOT 96x96)!
    gram_dims_seen: list[int] = []
    orig_ll_eigh = ll_mod._eigh_f64

    def _spy_eigh(m_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gram_dims_seen.append(int(m_in.shape[0]))
        return orig_ll_eigh(m_in)

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(ll_mod, "_eigh_f64", _spy_eigh)
        u_ex, ok_ex = lt_mod._top_k_right_subspace_f64(
            x_adv, x_adv[:0], k_sub=16, lambda_prose=0.0, exact_gram_dim_limit=4096,
        )
    assert gram_dims_seen == [25]
    assert bool(ok_ex.item())
    assert float(torch.sqrt(((u_ex.T @ u_ex - torch.eye(16, dtype=torch.float64)) ** 2).sum()).item()) < 1e-10
    assert float(torch.sqrt(((r_dom - u_ex @ (u_ex.T @ r_dom)) ** 2).sum()).item()) < 1e-12
    # And when d_in=25 <= n_eff=96 <= lim=4096, MUST dispatch 25x25 primal Gram!
    gram_dims_seen.clear()
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(ll_mod, "_eigh_f64", _spy_eigh)
        u_pr_ex, ok_pr_ex = lt_mod._top_k_right_subspace_f64(
            x_adv.T, x_adv.T[:4], k_sub=16, lambda_prose=1.0, exact_gram_dim_limit=4096,
        )
    assert gram_dims_seen == [25] and bool(ok_pr_ex.item()) and u_pr_ex.shape == (25, 16)
    # Above-cap randomized Gaussian + Frobenius/Rayleigh cert (n_eff=25 > lim=8)
    u_adv, ok_adv = lt_mod._top_k_right_subspace_f64(
        x_adv, x_adv[:0], k_sub=16, lambda_prose=0.0, exact_gram_dim_limit=8,
    )
    assert bool(ok_adv.item())
    assert float(torch.sqrt(((u_adv.T @ u_adv - torch.eye(16, dtype=torch.float64)) ** 2).sum()).item()) < 1e-10
    assert float(torch.sqrt(((r_dom - u_adv @ (u_adv.T @ r_dom)) ** 2).sum()).item()) < 1e-4
    # Rank-4 & all-zero inputs MUST still produce full orthonormal Stiefel frames!
    for x_deg in (x_adv[:4], torch.zeros(8, d_adv, dtype=torch.float64)):
        u_deg, ok_deg = lt_mod._top_k_right_subspace_f64(
            x_deg, x_deg[:0], k_sub=16, lambda_prose=0.0, exact_gram_dim_limit=4,
        )
        assert bool(ok_deg.item())
        assert float(torch.sqrt(((u_deg.T @ u_deg - torch.eye(16, dtype=torch.float64)) ** 2).sum()).item()) < 1e-10

    # 6. R1-01 & R1-05 witnesses: failed fit['ok'] & BF16 zero-cancellation MUST fail closed!
    x_f1 = torch.randn(12, 8, dtype=torch.float64)
    y_f1 = torch.randn(12, 6, dtype=torch.float64)
    a_f1, b_f1 = torch.randn(8, 2, dtype=torch.float64) * 0.2, torch.randn(6, 2, dtype=torch.float64) * 0.2
    for bad_ok_val in (False, torch.tensor(False, dtype=torch.bool)):
        bnd_bad = lt_mod.build_dose_matched_transport_and_nulls_v80(
            {(1, "ffn"): {"factor_a": a_f1, "factor_b": b_f1, "ok": bad_ok_val}},
            {(1, "ffn"): y_f1}, {(1, "ffn"): x_f1}, target_dose=0.01, null_seeds=(101,),
        )
        assert bnd_bad["ok"] is False
    # Exact Astra R1-05 BF16 cancellation witness: FP64 achieved_dose==0.01, deployed BF16 output==0 -> MUST reject!
    eye8 = torch.eye(8, dtype=torch.float64)
    x_bf = torch.cat([eye8, eye8], dim=1)
    a_bf = torch.cat([eye8, -0.9999 * eye8], dim=0) / math.sqrt(1.0 + 0.9999**2)
    b_bf = torch.eye(16, 8, dtype=torch.float64)
    y_bf = torch.ones(8, 16, dtype=torch.float64)
    bnd_bf = lt_mod.build_dose_matched_transport_and_nulls_v80(
        {(1, "ffn"): {"factor_a": a_bf, "factor_b": b_bf, "ok": True}},
        {(1, "ffn"): y_bf}, {(1, "ffn"): x_bf}, target_dose=0.01, null_seeds=(101, 202, 303),
    )
    assert bnd_bf["ok"] is False and bnd_bf["site_telemetry"]["1:ffn"]["bf16_deployed_dose"] == 0.0
    # Exact Astra R1-05 Round-2 FP64 -> FP32 -> BF16 double-rounding cancellation witness!
    p_dr, q_dr = 1.01953125 + 2.0**-26, 1.01171875 + 2.0**-26
    a_dr = torch.cat([p_dr * eye8, -q_dr * eye8], dim=0)
    b_dr = torch.eye(16, 8, dtype=torch.float64) * math.hypot(p_dr, q_dr)
    y_dr = torch.full((8, 16), (p_dr - q_dr) * math.hypot(p_dr, q_dr) / 0.04, dtype=torch.float64)
    bnd_dr = lt_mod.build_dose_matched_transport_and_nulls_v80(
        {(1, "ffn"): {"factor_a": a_dr, "factor_b": b_dr, "ok": True}},
        {(1, "ffn"): y_dr}, {(1, "ffn"): x_bf}, target_dose=0.01, null_seeds=(101, 202, 303),
    )
    assert bnd_dr["ok"] is False and bnd_dr["site_telemetry"]["1:ffn"]["bf16_deployed_dose"] == 0.0

    # 7. R1-06 + Simultaneous Storage-Deduplicated Live-Width (8960 & 3584) FakeCUDA Peak Audit
    live_stor: dict[int, int] = {}
    peak_live = [0]

    def _on_free(sid: int) -> None:
        live_stor.pop(sid, None)

    class _LiveStorageSpy(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            out = func(*args, **(kwargs or {}))
            items = out if isinstance(out, (tuple, list)) else (out,)
            for t in items:
                if isinstance(t, torch.Tensor):
                    st = t.untyped_storage()
                    sid = id(st)
                    if sid not in live_stor:
                        live_stor[sid] = int(st.nbytes())
                        weakref.finalize(st, _on_free, sid)
            cur = sum(live_stor.values())
            if cur > peak_live[0]:
                peak_live[0] = cur
            return out

    with FakeTensorMode(), _LiveStorageSpy():
        dev_fk = torch.device("cuda:0")
        # Direct call with exact_gram_dim_limit=8960 MUST clamp <= 4096 (ZERO 8960x8960 = 612.5 MiB!)
        x_q25_c = torch.randn((16, 8960), device=dev_fk, dtype=torch.bfloat16)
        x_q25_d = torch.randn((12, 8960), device=dev_fk, dtype=torch.bfloat16)
        x_q25_p = torch.randn((8, 8960), device=dev_fk, dtype=torch.bfloat16)
        a_q25 = torch.randn((8960, 8), device=dev_fk, dtype=torch.float64)
        b_q25 = torch.randn((8, 8), device=dev_fk, dtype=torch.float64)
        lt_mod.verify_source_identity_and_refit_v80(
            x_q25_c, x_q25_p, a_q25, b_q25, x_src_diag=x_q25_d,
            rank=8, exact_gram_dim_limit=8960, proj_dim_diagnostic=4,
        )
        assert peak_live[0] < 64 * 1024 * 1024, f"Simultaneous peak too large: {peak_live[0] / (1024**2):.1f} MiB"

        # Recipient width d_in=3584 transport + nulls (ZERO 3584x3584 u_id!)
        peak_live[0] = 0
        x_q35_c = torch.randn((16, 3584), device=dev_fk, dtype=torch.bfloat16)
        y_q35_c = torch.randn((16, 8), device=dev_fk, dtype=torch.float64)
        x_q35_p = torch.randn((8, 3584), device=dev_fk, dtype=torch.bfloat16)
        f_q35 = lt_mod.fit_sample_normalized_transport_v80(
            x_q35_c, y_q35_c, x_q35_p, rank=8, lambda_prose=1.0, rho=1e-2,
            exact_gram_dim_limit=3072, proj_dim_diagnostic=4,
        )
        lt_mod.build_dose_matched_transport_and_nulls_v80(
            {(1, "ffn"): f_q35}, {(1, "ffn"): y_q35_c}, {(1, "ffn"): x_q35_c},
            target_dose=0.01, null_seeds=(101,), return_tensors=True,
        )
        assert peak_live[0] < 64 * 1024 * 1024

        # Multi-block 136x136 Cholesky under FakeCUDA + recipient 3584 primal Gram allocation check
        m_136 = torch.eye(136, device=dev_fk, dtype=torch.float64) * 2.0
        invs_136, _ = lt_mod.cholesky_factor_inplace_f64(m_136, block_size=128)
        lt_mod.cholesky_solve_factored_f64(m_136, invs_136, torch.ones((136, 4), device=dev_fk, dtype=torch.float64))
        # Recipient primal path (n_eff=6144 >= d_in=3584): forms 3584x3584 Gram (~98 MiB) honestly
        x_p35 = torch.randn((4096, 3584), device=dev_fk, dtype=torch.bfloat16)
        g_p35 = x_p35.to(torch.float64).transpose(0, 1) @ x_p35.to(torch.float64)
        assert g_p35.shape == (3584, 3584) and peak_live[0] < 384 * 1024 * 1024

    # 8. R1-09 witness: _flush_r1_cuda_cache_v80 MUST be a strict no-op inside FakeTensorMode!
    flushed = [0]
    te_mod._EIGH_GRAPH_CACHE[("sentinel",)] = {"k": 1}
    lt_mod._CHOL_PANEL_GRAPH_CACHE[("sentinel",)] = {"k": 1}
    vgc_mod._VOCAB_GRAPH_CACHE_V80[("sentinel",)] = {"k": 1}
    try:
        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(torch.cuda, "is_available", lambda: True)
            mp_ctx.setattr(torch.cuda, "empty_cache", lambda: flushed.__setitem__(0, flushed[0] + 1))
            with FakeTensorMode():
                r1_mod._flush_r1_cuda_cache_v80()
            assert flushed[0] == 0
            assert ("sentinel",) in te_mod._EIGH_GRAPH_CACHE
            assert ("sentinel",) in lt_mod._CHOL_PANEL_GRAPH_CACHE
            assert ("sentinel",) in vgc_mod._VOCAB_GRAPH_CACHE_V80
            r1_mod._flush_r1_cuda_cache_v80()
            assert flushed[0] == 1
            assert len(te_mod._EIGH_GRAPH_CACHE) == 0
            assert len(lt_mod._CHOL_PANEL_GRAPH_CACHE) == 0
            assert len(vgc_mod._VOCAB_GRAPH_CACHE_V80) == 0
    finally:
        te_mod._EIGH_GRAPH_CACHE.pop(("sentinel",), None)
        lt_mod._CHOL_PANEL_GRAPH_CACHE.pop(("sentinel",), None)
        vgc_mod._VOCAB_GRAPH_CACHE_V80.pop(("sentinel",), None)


def test_batched_static_rollout_parity_hf_mock_and_cudagraph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Certify batched-vs-scalar greedy parity on synthetic & mock HF (StaticCache + CUDAGraph + fallback)."""
    dev = torch.device("cpu")
    tok = SyntheticByteTokenizerV80(vocab_size=130, offset=0)
    mod = SyntheticCausalModelV80(130, 8, 16, [True, False], seed=5).eval()
    prompts = ["def a():\n", "def longer_name(x, y):\n", "def b(z):\n", ""]
    parity = br_mod.verify_batched_vs_scalar_greedy_parity_v80(
        mod, tok, prompts, max_new_tokens=5, vocab_tile_size=32, device=dev, batch_size=2,
    )
    assert parity["exact_match"] is True and parity["n_mismatches"] == 0

    # Validation guards & eos_id=None path
    dec_no_eos = br_mod.BatchedStaticRolloutDecoderV80(
        mod, types.SimpleNamespace(encode=tok.encode, decode=tok.decode, eos_token_id=None, pad_token_id=1),
        device=dev, vocab_tile_size=32, prompt_buckets=(4, 8),
    )
    assert dec_no_eos.generate_batch_rollouts(["def f():\n"], max_new_tokens=2, batch_size=1)["generated_ids"]
    with pytest.raises(ValueError):
        dec_no_eos.generate_batch_rollouts([], max_new_tokens=2)
    with pytest.raises(ValueError):
        dec_no_eos.generate_batch_rollouts(["def f():\n"], max_new_tokens=0)

    # Mock HF backbone testing StaticCache, simulated CUDAGraph capture/replay, Dynamic fallback & empty-cache error
    class _FakeStaticCache:
        def __init__(self, config: Any, max_cache_len: int) -> None:
            self.max_cache_len = max_cache_len
            self.seq_len = 0
            self.resets = 0
            self.key_cache = [torch.zeros((2, max_cache_len, 8))]
            self.value_cache = [torch.zeros((2, max_cache_len, 8))]

        def get_seq_length(self) -> int:
            return int(self.seq_len)

        def reset(self) -> None:
            self.seq_len = 0
            self.resets += 1
            for t in self.key_cache + self.value_cache:
                t.zero_()

    class _MockHFLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(8, 8, bias=False)
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(8, 8, bias=False)

    class _MockHFBackbone(nn.Module):
        def __init__(self, *, fail_static: bool = False, empty_cache: bool = False, legacy_past: bool = False) -> None:
            super().__init__()
            self.emb = nn.Embedding(130, 8)
            self.layers = nn.ModuleList([_MockHFLayer()])
            self.fail_static = fail_static
            self.empty_cache = empty_cache
            self.legacy_past = legacy_past

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            cache: Any = None,
            cache_position: torch.Tensor | None = None,
            use_cache: bool = False,
            return_dict: bool = True,
        ) -> Any:
            if self.fail_static and isinstance(cache, _FakeStaticCache):
                raise RuntimeError("static cache unsupported")
            if isinstance(cache, _FakeStaticCache):
                if cache.seq_len + int(input_ids.shape[1]) > cache.max_cache_len:
                    raise IndexError("StaticCache overflow: reset() was not called before prefill!")
                cache.seq_len += int(input_ids.shape[1])
            h = self.emb(input_ids)
            if position_ids is not None:
                h = h + 0.01 * position_ids.unsqueeze(-1).to(h.dtype)
            c_out = None if self.empty_cache else (cache if cache is not None else {"step": 1})
            if self.legacy_past:
                return types.SimpleNamespace(last_hidden_state=h, past_key_values=c_out)
            return types.SimpleNamespace(last_hidden_state=h, cache=c_out)

    class _MockHFModel(nn.Module):
        def __init__(self, **kw: Any) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(num_hidden_layers=1)
            self.model = _MockHFBackbone(**kw)
            self.lm_head = nn.Linear(8, 130, bias=False)

    fake_tf = types.ModuleType("transformers")
    fake_tf.StaticCache = _FakeStaticCache  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    # 1. B09 witnesses: default-stream + worker-stream CUDAGraph safety, graph-cache reuse & StaticCache fallbacks
    class _FakeGraph:
        def __init__(self) -> None:
            self.fn: Any = None

        def replay(self) -> None:
            if self.fn is not None:
                self.fn()

    seen_streams: list[Any] = []

    @contextlib.contextmanager
    def _fake_graph_ctx(g: _FakeGraph, pool: Any = None, stream: Any = None):
        if stream is not None and int(getattr(stream, "cuda_stream", 0)) == 0:
            raise RuntimeError("Contract violation: default stream passed explicitly to torch.cuda.graph!")
        seen_streams.append(stream)
        g.fn = lambda: None
        yield

    def_s = types.SimpleNamespace(cuda_stream=0)
    wrk_s = types.SimpleNamespace(cuda_stream=42)
    cur_stream_box = [def_s]
    m_hf = _MockHFModel()
    dec_hf = br_mod.BatchedStaticRolloutDecoderV80(
        m_hf, tok, device=dev, vocab_tile_size=32, prompt_buckets=(8, 16), use_cuda_graph=True,
    )
    monkeypatch.setattr(dec_hf, "_can_capture", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d=None: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: cur_stream_box[0])
    monkeypatch.setattr(torch.cuda, "default_stream", lambda _d=None: def_s)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: ("pool", 1))
    monkeypatch.setattr(torch.cuda, "graph", _fake_graph_ctx)
    # First call on default stream captures (stream=None); second call REUSES cached graph (0 recapture!)
    out_g1 = dec_hf.generate_batch_rollouts(["def a():\n", "def bb(x):\n"], max_new_tokens=3, batch_size=2)
    out_g2 = dec_hf.generate_batch_rollouts(["def c():\n", "def dd(y):\n"], max_new_tokens=3, batch_size=2)
    assert out_g1["graph_captures"] == 1 and out_g2["graph_captures"] == 1 and out_g2["graph_replays"] == 4
    assert seen_streams == [None]
    # Non-default worker stream captures with explicit stream=wrk_s
    cur_stream_box[0] = wrk_s
    out_g3 = dec_hf.generate_batch_rollouts(["def a():\n", "def bb(x):\n"], max_new_tokens=3, batch_size=2)
    assert out_g3["graph_captures"] == 2 and seen_streams[-1] is wrk_s
    dec_hf.clear_graph_cache()

    # B09b: Backbone returning foreign cache (prefill OR decode!), stalling seq_len on decode, or failing decode
    class _DecodeFailHFBackbone(_MockHFBackbone):
        def __init__(
            self,
            *,
            foreign_cache: bool = False,
            foreign_decode_cache: bool = False,
            stall_decode_seq: bool = False,
            fail_decode: bool = False,
        ) -> None:
            super().__init__()
            self.foreign_cache = foreign_cache
            self.foreign_decode_cache = foreign_decode_cache
            self.stall_decode_seq = stall_decode_seq
            self.fail_decode = fail_decode

        def forward(self, input_ids: torch.Tensor, **kw: Any) -> Any:
            cache = kw.get("cache")
            is_dec = int(input_ids.shape[1]) == 1
            if self.fail_decode and isinstance(cache, _FakeStaticCache) and is_dec:
                raise RuntimeError("StaticCache decode failed")
            prev_l = cache.seq_len if isinstance(cache, _FakeStaticCache) else 0
            out = super().forward(input_ids, **kw)
            if self.stall_decode_seq and isinstance(cache, _FakeStaticCache) and is_dec:
                cache.seq_len = prev_l
            if (self.foreign_cache or (self.foreign_decode_cache and is_dec)) and isinstance(cache, _FakeStaticCache):
                return types.SimpleNamespace(last_hidden_state=out.last_hidden_state, cache={"foreign": 1})
            return out

    class _DecodeFailHFModel(nn.Module):
        def __init__(self, **kw: Any) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(num_hidden_layers=1)
            self.model = _DecodeFailHFBackbone(**kw)
            self.lm_head = nn.Linear(8, 130, bias=False)

    for df_kw in (
        {"foreign_cache": True},
        {"foreign_decode_cache": True},
        {"stall_decode_seq": True},
        {"fail_decode": True},
    ):
        dec_df = br_mod.BatchedStaticRolloutDecoderV80(
            _DecodeFailHFModel(**df_kw), tok, device=dev, vocab_tile_size=32, use_cuda_graph=False,
        )
        out_df = dec_df.generate_batch_rollouts(["def a():\n"], max_new_tokens=3, batch_size=1)
        assert len(out_df["generated_ids"][0]) == 3
    # StaticCache with get_seq_length()==0 after prefill also falls back cleanly
    class _UnpopStaticCache(_FakeStaticCache):
        def get_seq_length(self) -> int:
            return 0

    monkeypatch.setattr(fake_tf, "StaticCache", _UnpopStaticCache)
    dec_unpop = br_mod.BatchedStaticRolloutDecoderV80(
        _MockHFModel(), tok, device=dev, vocab_tile_size=32, use_cuda_graph=False,
    )
    out_unp = dec_unpop.generate_batch_rollouts(["def a():\n"], max_new_tokens=2, batch_size=1)
    assert len(out_unp["generated_ids"][0]) == 2
    monkeypatch.setattr(fake_tf, "StaticCache", _FakeStaticCache)

    # 2. n_new=1 early return, StaticCache fallback to DynamicCache, and empty-cache fail-closed error
    dec_hf2 = br_mod.BatchedStaticRolloutDecoderV80(
        _MockHFModel(fail_static=True, legacy_past=True), tok, device=dev, vocab_tile_size=32, use_cuda_graph=False,
    )
    assert dec_hf2._can_capture() is False
    r_one = dec_hf2.generate_batch_rollouts(["def a():\n"], max_new_tokens=1, batch_size=1)
    assert len(r_one["generated_ids"][0]) == 1
    r_two = dec_hf2.generate_batch_rollouts(["def a():\n", "def bb():\n"], max_new_tokens=3, batch_size=2)
    assert len(r_two["decoded_texts"]) == 2
    # StaticCache n_new=1 early return
    dec_sc1 = br_mod.BatchedStaticRolloutDecoderV80(
        _MockHFModel(), tok, device=dev, vocab_tile_size=32, use_cuda_graph=False,
    )
    assert len(dec_sc1.generate_batch_rollouts(["def a():\n"], max_new_tokens=1, batch_size=1)["generated_ids"][0]) == 1
    assert len(dec_sc1.generate_batch_rollouts(["def a():\n"], max_new_tokens=3, batch_size=1)["generated_ids"][0]) == 3

    # 2b. Minimal past_key_values-only backbone (no .config, no eos_id, prompt > max bucket, tuple output)
    class _MinPastBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(130, 8)
            self.layers = nn.ModuleList([_MockHFLayer()])

        def forward(self, input_ids: torch.Tensor, past_key_values: Any = None) -> tuple[torch.Tensor, Any]:
            return self.emb(input_ids), ({"k": 1} if past_key_values is None else None)

    class _MinPastModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _MinPastBackbone()
            self.lm_head = nn.Linear(8, 130, bias=False)

    tok_no_eos = types.SimpleNamespace(encode=tok.encode, decode=tok.decode, eos_token_id=None, pad_token_id=1)
    dec_min = br_mod.BatchedStaticRolloutDecoderV80(
        _MinPastModel(), tok_no_eos, device=dev, vocab_tile_size=32, prompt_buckets=(2,), use_cuda_graph=False,
    )
    out_min = dec_min.generate_batch_rollouts(["def very_long_prompt():\n"], max_new_tokens=3, batch_size=1)
    assert len(out_min["generated_ids"][0]) == 3

    # 2c. StaticCache constructor failure falls back cleanly to non-StaticCache path
    class _BrokenStaticCache:
        def __init__(self, **_kw: Any) -> None:
            raise RuntimeError("boom")

    monkeypatch.setattr(fake_tf, "StaticCache", _BrokenStaticCache)
    dec_brk = br_mod.BatchedStaticRolloutDecoderV80(
        _MockHFModel(), tok, device=dev, vocab_tile_size=32, use_cuda_graph=False,
    )
    assert len(dec_brk.generate_batch_rollouts(["def a():\n"], max_new_tokens=2, batch_size=1)["generated_ids"][0]) == 2

    dec_empty = br_mod.BatchedStaticRolloutDecoderV80(
        _MockHFModel(fail_static=True, empty_cache=True), tok, device=dev, vocab_tile_size=32, use_cuda_graph=False,
    )
    with pytest.raises(RuntimeError, match="empty cache"):
        dec_empty.generate_batch_rollouts(["def a():\n"], max_new_tokens=2, batch_size=1)

    # 3. B10 Round 4 witnesses: zero-sync _read_static_cache_seq_len_v80 & decode_texts=False (no host sync!)
    c_int = types.SimpleNamespace(cumulative_length=7)
    assert br_mod._read_static_cache_seq_len_v80(c_int, allow_tensor_sync=False) == 7
    c_t = types.SimpleNamespace(get_seq_length=lambda: torch.tensor(5))
    assert br_mod._read_static_cache_seq_len_v80(c_t, allow_tensor_sync=False) is None
    assert br_mod._read_static_cache_seq_len_v80(c_t, allow_tensor_sync=True) == 5
    assert br_mod._read_static_cache_seq_len_v80(types.SimpleNamespace(), allow_tensor_sync=True) is None
    dec_nodec = br_mod.BatchedStaticRolloutDecoderV80(
        mod, tok, device=dev, vocab_tile_size=32, use_cuda_graph=False
    )
    out_nodec = dec_nodec.generate_batch_rollouts(["def a():\n"], max_new_tokens=3, batch_size=1, decode_texts=False)
    assert out_nodec["decoded_texts"] == [""] and out_nodec["generated_ids"] == [[]]
    assert len(out_nodec["rollout_batches"]) == 1

    # 4. Syntax anchor fallback when no rollout is syntactically valid
    man = build_synthetic_dev_manifest_v80(n_cal=4, n_int=2, n_donor=2, n_val=2)
    rb_m = extract_token_raw_bytes_v80(tok, 130)
    syn_b = tr_mod.build_syntax_anchor_batches_stage1b_v80(
        mod, tok, man["splits"]["cal_train"][:2], batch_size=2, max_new_tokens=4,
        lm_w=mod.lm_head.weight, lm_b=None, raw_bytes_map=rb_m, margin_cap=0.25,
        row_tile_size=8, vocab_tile_size=32, device=dev,
        sandbox_eval_fn=lambda hdr, _gen, _t: (False, False, hdr),
    )
    assert len(syn_b) == 1


def test_batched_vs_scalar_parity_real_hf_qwen2_and_qwen35(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact parity + 3-call _graph_cache StaticCache.reset() replay on miniature Qwen2 & Qwen3.5."""
    tf = pytest.importorskip("transformers")
    from chord_v80.skill_discovery.hf_hooks import greedy_decode_zero_mv_v80
    from chord_v80.skill_discovery.static_graph_engine import chunked_greedy_argmax_step_v80

    dev = torch.device("cpu")
    tok = SyntheticByteTokenizerV80(vocab_size=64, offset=0)
    prompt_batches = [
        ["ab", "abcdef", "xyz12345"],
        ["12", "hello", "python99"],
        ["zz", "qwer", "test1234"],
    ]

    def _verify_3call_graph_replay(mdl: nn.Module) -> None:
        dec = br_mod.BatchedStaticRolloutDecoderV80(
            mdl, tok, device=dev, vocab_tile_size=32, prompt_buckets=(16,), use_cuda_graph=True,
        )
        def_s = types.SimpleNamespace(cuda_stream=0)

        class _ReplayGraph:
            def __init__(self) -> None:
                self.key: Any = None

            def replay(self) -> None:
                ent = next(iter(dec._graph_cache.values()))
                bsz = int(ent["s_ids"].shape[0])
                n_new = int(ent["s_out"].shape[1])
                s_ones = torch.ones((bsz, 1), dtype=torch.int64, device=dev)
                ent["step_attn"].scatter_(1, ent["s_pos"].view(1, 1).expand(bsz, 1), s_ones)
                out = br_mod._call_backbone_pos_v80(
                    dec.backbone, ent["s_ids"], attention_mask=ent["step_attn"], position_ids=ent["s_pos_ids"],
                    cache_obj=ent["static_cache"], cache_position=ent["s_pos"], use_cache=True,
                )
                h_s = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                nid = chunked_greedy_argmax_step_v80(
                    h_s[:, -1, :], dec.lm_weight, lm_bias=dec.lm_bias, vocab_chunk_size=dec.vocab_tile_size
                )
                if dec.eos_id is not None:
                    eos_t = torch.full((bsz,), int(dec.eos_id), dtype=torch.int64, device=dev)
                    nid = torch.where(ent["s_fin"], eos_t, nid)
                    ent["s_fin"].copy_(ent["s_fin"] | (nid == eos_t))
                ent["s_out"].scatter_(
                    1, ent["s_slot"].view(1, 1).expand(bsz, 1).clamp(0, n_new - 1), nid.unsqueeze(1)
                )
                ent["s_ids"].copy_(nid.unsqueeze(1))
                ent["s_pos"].add_(1)
                ent["s_pos_ids"].add_(1)
                ent["s_slot"].add_(1)

        @contextlib.contextmanager
        def _cap_ctx(g: _ReplayGraph, pool: Any = None, stream: Any = None):
            yield

        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(dec, "_can_capture", lambda: True)
            mp_ctx.setattr(torch.cuda, "synchronize", lambda _d=None: None)
            mp_ctx.setattr(torch.cuda, "current_stream", lambda _d=None: def_s)
            mp_ctx.setattr(torch.cuda, "default_stream", lambda _d=None: def_s)
            mp_ctx.setattr(torch.cuda, "CUDAGraph", _ReplayGraph)
            mp_ctx.setattr(torch.cuda, "graph_pool_handle", lambda: ("pool", 1))
            mp_ctx.setattr(torch.cuda, "graph", _cap_ctx)
            for call_i, p_batch in enumerate(prompt_batches):
                out_b = dec.generate_batch_rollouts(p_batch, max_new_tokens=4, batch_size=3, preserve_order=True)
                for p_txt, got_txt in zip(p_batch, out_b["decoded_texts"], strict=True):
                    ref_txt = greedy_decode_zero_mv_v80(
                        mdl, tok, p_txt, max_new_tokens=4, vocab_chunk_size=32, device=dev
                    )
                    assert got_txt == ref_txt, f"Mismatch on call {call_i} prompt={p_txt!r}: {got_txt!r} != {ref_txt!r}"
            assert dec.graph_captures == 1 and dec.graph_replays == 3 * 3
            dec.clear_graph_cache()

    cfg2 = tf.Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    m2 = tf.Qwen2ForCausalLM(cfg2).eval()
    p2 = br_mod.verify_batched_vs_scalar_greedy_parity_v80(
        m2, tok, prompt_batches[0], max_new_tokens=4, vocab_tile_size=32, device=dev, batch_size=3,
    )
    assert p2["exact_match"] is True and p2["n_mismatches"] == 0
    _verify_3call_graph_replay(m2)

    if hasattr(tf, "Qwen3_5TextConfig") and hasattr(tf, "Qwen3_5ForCausalLM"):
        cfg35 = tf.Qwen3_5TextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
        )
        m35 = tf.Qwen3_5ForCausalLM(cfg35).eval()
        p35 = br_mod.verify_batched_vs_scalar_greedy_parity_v80(
            m35, tok, prompt_batches[0], max_new_tokens=4, vocab_tile_size=32, device=dev, batch_size=3,
        )
        assert p35["exact_match"] is True and p35["n_mismatches"] == 0
        _verify_3call_graph_replay(m35)

    # B01/B02 real HF AutoTokenizer witness (transformers 5.24.1 init_kwargs["tokenizer_file"]=None + bilateral tamper)
    import tempfile

    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers

    core = Tokenizer(
        models.BPE(vocab={"a": 0, "b": 1, "ab": 2, "<|im_end|>": 3, "<|endoftext|>": 4}, merges=[("a", "b")])
    )
    core.normalizer = normalizers.NFC()
    core.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split("(?i:a|b)", "isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    core.decoder = decoders.ByteLevel()
    with tempfile.TemporaryDirectory() as td_tok:
        raw_tj = Path(td_tok) / "src_tok.json"
        core.save(str(raw_tj))
        fast_tok = tf.PreTrainedTokenizerFast(
            tokenizer_file=str(raw_tj), eos_token="<|im_end|>", pad_token="<|endoftext|>", bos_token=None
        )
        fast_tok.save_pretrained(td_tok)
        tj_saved = Path(td_tok) / "tokenizer.json"
        tj_saved_sha = hashlib.sha256(tj_saved.read_bytes()).hexdigest()
        t_a = tf.AutoTokenizer.from_pretrained(td_tok)
        t_b = tf.AutoTokenizer.from_pretrained(td_tok)
        # Simulate Colab transformers 5.24.1 setting init_kwargs["tokenizer_file"] = None
        t_a.init_kwargs["tokenizer_file"] = None
        t_b.init_kwargs["tokenizer_file"] = None
        chk_ok = pan_mod.verify_identical_tokenizers_v80(t_a, t_b, expected_tokenizer_sha256=tj_saved_sha)
        assert chk_ok["identical"] is True and chk_ok["digest_source"] == "tokenizer_json_file"
        assert chk_ok["pinned_sha256_verified"] is True
        # Bilateral normalizer mutation on BOTH reloaded AutoTokenizers MUST fail closed (B01)!
        t_a.backend_tokenizer.normalizer = normalizers.NFD()
        t_b.backend_tokenizer.normalizer = normalizers.NFD()
        with pytest.raises(ValueError, match="normalizer"):
            pan_mod.verify_identical_tokenizers_v80(t_a, t_b, expected_tokenizer_sha256=tj_saved_sha)


def test_train_engine_all_objectives_rollback_and_preservation_ablation() -> None:
    """Exercise all 6 training objectives, automatic checkpoint rollback, stop hook & 4-arm ablation."""
    lr1 = tr_mod.cosine_warmup_lr_v80(1, total_steps=4, peak_lr=1e-4, min_lr=1e-5, warmup_steps=2)
    lr4 = tr_mod.cosine_warmup_lr_v80(4, total_steps=4, peak_lr=1e-4, min_lr=1e-5, warmup_steps=2)
    lrw = tr_mod.cosine_warmup_lr_v80(2, total_steps=2, peak_lr=1e-4, min_lr=1e-5, warmup_steps=4)
    assert lr1 == pytest.approx(5e-5) and lr4 == pytest.approx(1e-5) and lrw == pytest.approx(1e-4)

    dev = torch.device("cpu")
    tok = SyntheticByteTokenizerV80(vocab_size=130, offset=0)
    mod_s = SyntheticCausalModelV80(130, 8, 16, [True, False], seed=1)
    mod_t = SyntheticCausalModelV80(130, 12, 20, [True, False], seed=2).eval()
    bkt = build_token_byte_bucket_map_v80(tok, 130, device=dev)
    rb_m = extract_token_raw_bytes_v80(tok, 130)
    code_b, _ = pan_mod.make_balanced_stage1b_batches_v80(
        [("def f():\n", "    return 1\n"), ("def g():\n", "    return 2\n")], tok, batch_size=2, device=dev,
    )
    prose_b = tr_mod.build_prose_train_batches_stage1b_v80(
        mod_s, tok, ["alpha beta gamma delta", "epsilon zeta eta theta"],
        batch_size=1, lm_w=mod_s.lm_head.weight, lm_b=None, vocab_tile_size=32, device=dev,
    )
    man = build_synthetic_dev_manifest_v80(n_cal=4, n_int=2, n_donor=2, n_val=2)
    syn_b = tr_mod.build_syntax_anchor_batches_stage1b_v80(
        mod_s, tok, man["splits"]["cal_train"][:2], batch_size=2, max_new_tokens=4,
        lm_w=mod_s.lm_head.weight, lm_b=None, raw_bytes_map=rb_m, margin_cap=0.25,
        row_tile_size=8, vocab_tile_size=32, device=dev,
        sandbox_eval_fn=lambda hdr, _gen, _t: (True, True, f"{hdr}    return 0\n"),
    )
    ads, rb = fia_mod.attach_full_input_lora_v80(mod_s, [(0, "ffn"), (1, "ffn")], rank=2, tc_rank_pad=4)
    try:
        fwd_s = lambda x, a=None: mod_s.forward_hidden(x, attention_mask=a)  # noqa: E731
        c_ids, _, c_msk, c_att = code_b[0]
        with torch.no_grad():
            ht = mod_t.forward_hidden(c_ids, attention_mask=c_att)
            pb = torch.full((c_ids.shape[0], c_ids.shape[1], 259), 1.0 / 259.0)
        roll_d = {
            "input_ids": c_ids, "attention_mask": c_att, "completion_mask": c_msk,
            "teacher_hidden": ht, "donor_byte_probs": pb,
        }

        # Validation guards
        with pytest.raises(ValueError):
            tr_mod.train_stage1b_adapter_v80(fwd_s, {}, mod_s.lm_head.weight, prose_batches=prose_b)
        with pytest.raises(ValueError):
            tr_mod.train_stage1b_adapter_v80(fwd_s, ads, mod_s.lm_head.weight, prose_batches=[])
        with pytest.raises(ValueError):
            tr_mod.train_stage1b_adapter_v80(fwd_s, ads, mod_s.lm_head.weight, prose_batches=prose_b, objective="bad")
        with pytest.raises(ValueError):
            tr_mod.train_stage1b_adapter_v80(
                fwd_s, ads, mod_s.lm_head.weight, prose_batches=prose_b, objective="native_ce"
            )
        with pytest.raises(ValueError):
            tr_mod.train_stage1b_adapter_v80(
                fwd_s, ads, mod_s.lm_head.weight, prose_batches=prose_b, objective="token_rev_kl"
            )
        with pytest.raises(ValueError):
            tr_mod.train_stage1b_adapter_v80(
                fwd_s, ads, mod_s.lm_head.weight, prose_batches=prose_b,
                objective="token_rev_kl", rollout_step_fn=lambda _: roll_d,
            )
        with pytest.raises(ValueError):
            tr_mod.train_stage1b_adapter_v80(
                fwd_s, ads, mod_s.lm_head.weight, prose_batches=prose_b,
                objective="byte_rev_kl", rollout_step_fn=lambda _: roll_d,
            )

        # Exercise token_jsd, byte_jsd, and rollback when final checkpoint is infeasible
        for obj in ("token_jsd", "byte_jsd"):
            res = tr_mod.train_stage1b_adapter_v80(
                fwd_s, ads, mod_s.lm_head.weight, prose_batches=prose_b, n_steps=1, eval_checkpoints=(0, 1),
                objective=obj, rollout_step_fn=lambda _: roll_d, teacher_lm_weight=mod_t.lm_head.weight,
                bucket_map=bkt, row_tile_size=8, vocab_tile_size=32, owner_model=mod_s,
            )
            assert res["selected_checkpoint_step"] == 1

        # Rollback verification: step 0 feasible, step 1 infeasible -> weights MUST restore bit-for-bit to step 0!
        snap0 = fia_mod.snapshot_lora_state_v80(ads)
        polled: list[int] = []
        res_rb = tr_mod.train_stage1b_adapter_v80(
            fwd_s, ads, mod_s.lm_head.weight, prose_batches=prose_b, n_steps=2, eval_checkpoints=(0, 1, 2),
            peak_lr=1e-2, objective="native_ce", code_batches=code_b, syntax_anchor_batches=syn_b,
            row_tile_size=8, vocab_tile_size=32, owner_model=mod_s,
            selection_eval_fn=lambda st: {"feasible": st == 0, "selection_score": 1.0 if st == 0 else 99.0},
            poll_stop_fn=polled.append,
        )
        assert res_rb["rolled_back"] is True and res_rb["selected_checkpoint_step"] == 0 and polled == [1, 2]
        for k, (fa0, fb0, _) in snap0.items():
            assert torch.equal(ads[k].factor_a.detach(), fa0) and torch.equal(ads[k].factor_b.detach(), fb0)

        # _all_params_finite, pure GPU grad-norm clipping & pure on-device AdamW exact parity (B10)
        assert tr_mod._all_params_finite([]) is True
        assert tr_mod._all_params_finite([torch.nn.Parameter(torch.tensor([float("nan")]))]) is False
        assert float(tr_mod.clip_grad_norm_pure_v80([], 1.0).item()) == 0.0
        p_clip = nn.Parameter(torch.tensor([3.0, 4.0]))
        p_clip.grad = torch.tensor([3.0, 4.0])
        gn_v = float(tr_mod.clip_grad_norm_pure_v80([p_clip], max_norm=2.5).item())
        assert gn_v == pytest.approx(5.0)
        assert float(torch.sqrt((p_clip.grad ** 2).sum()).item()) == pytest.approx(2.5, rel=1e-6)

        p_pure = nn.Parameter(torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64))
        p_nograd = nn.Parameter(torch.tensor([0.25], dtype=torch.float64))
        p_ref = nn.Parameter(p_pure.detach().clone())
        opt_ref = torch.optim.AdamW([p_ref], lr=0.05, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.02)
        st_pure: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for st_i in range(1, 5):
            g_v = torch.tensor([0.3 * st_i, -0.2 * st_i, 0.1], dtype=torch.float64)
            p_pure.grad = g_v.clone()
            p_nograd.grad = None
            p_ref.grad = g_v.clone()
            tr_mod.adamw_step_pure_v80(
                [p_pure, p_nograd], st_pure, st_i, lr=0.05, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.02
            )
            opt_ref.step()
        assert float((p_pure.detach() - p_ref.detach()).abs().max().item()) < 1e-14

        # 4-arm preservation ablation restores initial snapshot cleanly
        ab = tr_mod.run_preservation_ablation_v80(
            fwd_s, ads, mod_s.lm_head.weight, code_batches=code_b,
            prose_batches_8=prose_b[:1], prose_batches_rot=prose_b, syntax_anchor_batches=syn_b,
            selection_eval_fn=lambda _st: {"feasible": True, "selection_score": 1.0},
            n_steps=1, row_tile_size=8, vocab_tile_size=32, owner_model=mod_s,
        )
        assert set(ab.keys()) == {"mse_8", "kl_8", "kl_rot", "kl_rot_syntax"}
        for k, (fa0, fb0, _) in snap0.items():
            assert torch.equal(ads[k].factor_a.detach(), fa0) and torch.equal(ads[k].factor_b.detach(), fb0)
    finally:
        fia_mod.detach_full_input_lora_v80(rb)


def test_evaluation_all_11_outcomes_gates_and_report_schema() -> None:
    """Verify paired diagnostics, >=+2 gate, teacher/source eligibility, all 10+ classifier rows & schema."""
    cfg = cfg_mod.Stage1BConfigV80()
    diag = eval_mod.compute_paired_task_diagnostics_v80(
        [True, False, False, False], [True, True, True, False],
        [True, True, True, True], [True, True, False, True],
        ["abc", "def", "gh", "ij"], ["abc", "dex", "ghx", "ij"],
        n_bootstrap=100, seed=1,
    )
    assert diag["newly_passing"] == 2 and diag["newly_invalid_syntax"] == 1
    assert diag["median_first_divergence_pos"] == 2.0
    diag_same = eval_mod.compute_paired_task_diagnostics_v80(
        [True, False], [True, False], [True, True], [True, True], ["a", "b"], ["a", "b"], n_bootstrap=100,
    )
    assert diag_same["median_first_divergence_pos"] is None
    with pytest.raises(ValueError):
        eval_mod.compute_paired_task_diagnostics_v80([True], [True, False], [True], [True], ["a"], ["a"])
    with pytest.raises(ValueError):
        eval_mod.compute_paired_task_diagnostics_v80([], [], [], [], [], [])

    # Source eligibility: all 3 statuses
    src_ok = eval_mod.evaluate_source_lora_eligibility_v80(
        max_rel_disp=0.01, max_eff_rank=4.0, source_barrier=0.002, max_tangent_err=0.05,
        deriv_rel_disagreement=0.01, deriv_unresolved=False,
        base_outcomes=[False] * 10, lora_outcomes=[True] * 8 + [False] * 2,
        base_code_nll_per_byte=1.0, lora_code_nll_per_byte=0.6, source_prose_kl_sel=0.002, cfg=cfg,
    )
    assert src_ok["eligible"] is True and src_ok["status"] == "established"
    src_nof = eval_mod.evaluate_source_lora_eligibility_v80(
        max_rel_disp=0.01, max_eff_rank=4.0, source_barrier=0.002, max_tangent_err=0.05,
        deriv_rel_disagreement=0.01, deriv_unresolved=False,
        base_outcomes=[True] * 10, lora_outcomes=[True] * 10,
        base_code_nll_per_byte=1.0, lora_code_nll_per_byte=1.1, source_prose_kl_sel=0.002, cfg=cfg,
    )
    assert src_nof["status"] == "tangent_without_established_skill"
    src_bad = eval_mod.evaluate_source_lora_eligibility_v80(
        max_rel_disp=0.5, max_eff_rank=20.0, source_barrier=0.5, max_tangent_err=0.5,
        deriv_rel_disagreement=0.5, deriv_unresolved=True,
        base_outcomes=[True] * 4, lora_outcomes=[True] * 4,
        base_code_nll_per_byte=1.0, lora_code_nll_per_byte=1.2, source_prose_kl_sel=0.1, cfg=cfg,
    )
    assert src_bad["status"] == "failed_tangent_or_preservation"
    assert len(src_bad["tangent_failures"]) >= 6 and len(src_bad["skill_failures"]) >= 3

    # Strong teacher eligibility (eligible + rejected)
    t_ok = eval_mod.evaluate_strong_teacher_eligibility_v80(
        teacher_name="D4", recip_screen_outcomes=[False] * 20, teacher_screen_outcomes=[True] * 18 + [False] * 2,
        recip_code_nll_per_byte=1.0, teacher_code_nll_per_byte=0.5,
        n_cal_attempted=10, n_cal_syntax_valid=10, n_cal_verified_pass=8,
        recip_cal_outcomes=[False, False, True], teacher_cal_outcomes=[True, False, True], cfg=cfg,
    )
    assert t_ok["eligible"] is True and t_ok["donor_novel_yield"] == pytest.approx(0.5)
    t_bad = eval_mod.evaluate_strong_teacher_eligibility_v80(
        teacher_name="D7", recip_screen_outcomes=[True] * 4, teacher_screen_outcomes=[True] * 4,
        recip_code_nll_per_byte=1.0, teacher_code_nll_per_byte=1.2,
        n_cal_attempted=10, n_cal_syntax_valid=5, n_cal_verified_pass=2, cfg=cfg,
    )
    assert t_bad["eligible"] is False and len(t_bad["rejection_reasons"]) == 4

    # Strict discovery gate: +1 gain MUST be rejected (fixes Stage 1A >=2 enforcement!)
    g_plus1 = eval_mod.evaluate_stage1b_discovery_gate_v80(
        arm_name="K4", candidate_passed=15, pristine_passed=14, g_all_passed=14, g_matched_passed=14,
        newly_invalid_syntax=0, prose_kl=0.002, prose_ppl_ratio=1.005, code_ppl_ratio=1.0, kl_verified=True, cfg=cfg,
    )
    assert g_plus1["accepted"] is False and any("gain_below_min" in r for r in g_plus1["rejection_reasons"])
    g_rej = eval_mod.evaluate_stage1b_discovery_gate_v80(
        arm_name="K4", candidate_passed=16, pristine_passed=14, g_all_passed=16, g_matched_passed=16,
        newly_invalid_syntax=1, prose_kl=0.02, prose_ppl_ratio=1.05, code_ppl_ratio=1.05, kl_verified=False, cfg=cfg,
    )
    assert g_rej["accepted"] is False and len(g_rej["rejection_reasons"]) == 6

    # All 10 branches of classify_stage1b_outcome_v80 + synthetic Lean lock
    pres_gate = {"accepted": False, "newly_invalid_syntax": 0, "prose_kl": 0.002}
    acc_gate = {"accepted": True, "newly_invalid_syntax": 0, "prose_kl": 0.002}
    unpres_gate = {"accepted": False, "newly_invalid_syntax": 1, "prose_kl": 0.05}
    cases = [
        (src_ok, False, {"R": pres_gate}, {"R": 14}, "source_identity_transport_defect", False),
        (
            src_ok, True, {"R": pres_gate, "T": acc_gate}, {"R": 14, "T": 18, "N": 14},
            "direct_tangent_weight_transport_succeeded", True,
        ),
        (
            src_ok, True, {"R": pres_gate, "W": acc_gate}, {"R": 14, "W": 18, "C_L": 15, "J": 15},
            "tangent_transport_warm_start_succeeded", True,
        ),
        (
            None, True, {"R": pres_gate, "K4": acc_gate, "C7_sft": acc_gate},
            {"R": 14, "K4": 18, "K4_frozen": 15, "K4_byte": 15, "C7_sft": 18},
            "both_on_policy_kd_and_cross_arch_sft_succeeded", True,
        ),
        (
            None, True, {"R": pres_gate, "K4": acc_gate},
            {"R": 14, "K4": 18, "K4_frozen": 15, "K4_byte": 15},
            "on_policy_token_gkd_succeeded", True,
        ),
        (
            None, True, {"R": pres_gate, "C7_sft": acc_gate}, {"R": 14, "C7_sft": 18},
            "cross_arch_verified_sft_succeeded", True,
        ),
        (
            None, True, {"R": pres_gate, "G_all": pres_gate}, {"R": 14, "G_all": 18, "K4": 17},
            "recipient_only_gold_matches_donors", False,
        ),
        (
            src_bad, True, {"R": pres_gate, "G_all": pres_gate}, {"R": 14, "G_all": 14},
            "failed_tangent_or_preservation", False,
        ),
        (
            None, True, {"R": pres_gate, "G_all": unpres_gate}, {"R": 14, "G_all": 14},
            "recipient_preservation_unresolved", False,
        ),
        (
            None, True, {"R": pres_gate, "G_all": pres_gate}, {"R": 14, "G_all": 14},
            "no_donor_arm_cleared_strict_discovery_gate", False,
        ),
    ]
    for se, id_ok, gates, passes, exp_lbl, exp_lean in cases:
        res_live = eval_mod.classify_stage1b_outcome_v80(
            source_elig=se, source_identity_ok=id_ok, arm_gates=gates, arm_passes=passes,
            synthetic_verification_only=False,
        )
        assert res_live["outcome_label"] == exp_lbl and res_live["ready_for_lean_formalization"] is exp_lean
        res_syn = eval_mod.classify_stage1b_outcome_v80(
            source_elig=se, source_identity_ok=id_ok, arm_gates=gates, arm_passes=passes,
            synthetic_verification_only=True,
        )
        assert res_syn["ready_for_lean_formalization"] is False

    # B07 witnesses: missing G_matched fails closed AND synthetic report assembly forces ready_for_lean=False!
    g_miss = eval_mod.evaluate_stage1b_discovery_gate_v80(
        arm_name="K4", candidate_passed=20, pristine_passed=14, g_all_passed=14, g_matched_passed=None,
        newly_invalid_syntax=0, prose_kl=0.001, prose_ppl_ratio=1.0, code_ppl_ratio=1.0, kl_verified=True, cfg=cfg,
    )
    assert g_miss["accepted"] is False and g_miss["delta_vs_G_matched"] is None
    assert "missing_matched_gold_control" in g_miss["rejection_reasons"]

    rep_syn_lock = eval_mod.assemble_stage1b_report_v80(
        cfg=cfg, manifest_sha256="a" * 64, exposure_ledger={}, admission_plan={},
        source_stage=None, regime1_results=None, regime2_results=None, ablation_results=None,
        arm_gates={}, arm_diagnostics={}, observable_ledger={},
        diagnosis={"outcome_label": "on_policy_token_gkd_succeeded", "ready_for_lean_formalization": True},
        gpu_telemetry={}, total_wall_sec=1.0, synthetic_verification_only=True, dataset_splits={"cal_train": []},
    )
    assert rep_syn_lock["diagnosis"]["ready_for_lean_formalization"] is False

    # Report assembly rejects forbidden functional_test split
    with pytest.raises(ValueError, match="Forbidden"):
        eval_mod.assemble_stage1b_report_v80(
            cfg=cfg, manifest_sha256="a" * 64, exposure_ledger={}, admission_plan={},
            source_stage=None, regime1_results=None, regime2_results=None, ablation_results=None,
            arm_gates={}, arm_diagnostics={}, observable_ledger={}, diagnosis={}, gpu_telemetry={},
            total_wall_sec=1.0, synthetic_verification_only=True, dataset_splits={"functional_test": []},
        )


def test_runner_staged_residency_gc_fail_closed_guards_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify staged weakref GC (D7 freed before D4 loads), fail-closed guards & CLI modes."""
    mp = _make_manifest_file(tmp_path)
    tok_shared = SyntheticByteTokenizerV80(vocab_size=130, offset=0)
    tok_d7 = SyntheticByteTokenizerV80(vocab_size=134, offset=5)
    refs: dict[str, weakref.ReferenceType[nn.Module]] = {}
    d7_dead_before_d4 = False

    def _tracked_loader(mid: str, *, device: torch.device, dtype: torch.dtype, revision: str) -> tuple[nn.Module, Any]:
        nonlocal d7_dead_before_d4
        if mid == "syn_d4":
            gc.collect()
            d7_dead_before_d4 = ("syn_d7" in refs) and (refs["syn_d7"]() is None)
        specs = {
            "syn_d4": (130, 12, 20, [True, False, True, False], 4, tok_shared),
            "syn_d7": (134, 12, 20, [False, False, False, False], 7, tok_d7),
            "syn_base": (134, 10, 16, [False, False, False, False], 1, tok_d7),
        }
        v_s, d_m, d_f, gdn, sd, tk = specs.get(mid, (130, 8, 16, [True, False, True, False], 2, tok_shared))
        m = SyntheticCausalModelV80(v_s, d_m, d_f, gdn, seed=sd).to(device=device, dtype=dtype)
        refs[mid] = weakref.ref(m)
        return m, tk

    cfg_full = cfg_mod.Stage1BConfigV80(
        regime="full", rank=2, tc_rank_pad=4, source_ffn_layers=(1, 3), recip_ffn_layers=(1, 3),
        n_train_steps=1, code_tasks_per_step=2, prose_docs_per_step=2, eval_checkpoints=(0, 1), warmup_steps=0,
        source_n_train_steps=1, source_batch_size=2, source_warmup_steps=0,
        source_train_n=4, source_sel_n=2, prose_train_n=4, rollout_horizon=3, max_new_tokens=3,
        max_prompt_tokens=32, row_tile_size=8, vocab_tile_size=32, exact_gram_dim_limit=32,
        dose_grid=(0.01,), tangent_alphas=(0.0, 1.0), strict_dev_hash_check=False, enable_short_ablations=False,
    )
    out_p = tmp_path / "full_rep.json"
    rep_full = run_mod.run_stage1b_live_discovery_v80(
        dev_manifest_path=mp, base_hf="syn_base", recipient_hf="syn_recip", d4_hf="syn_d4", d7_hf="syn_d7",
        cfg=cfg_full, output_json=out_p, model_loader=_tracked_loader,
        sandbox_eval_fn=lambda hdr, _g, _t: (False, False, hdr),  # also covers zero-verified-rec branch!
        allow_cpu_for_unit_test=True,
    )
    gc.collect()
    assert d7_dead_before_d4 is True, "D7 must be physically GC'd BEFORE D4 loads on live L4!"
    assert refs["syn_base"]() is None and refs["syn_d4"]() is None and refs["syn_recip"]() is None
    assert out_p.is_file() and out_p.with_name("full_rep.json.partial.json").is_file()
    assert json.loads(out_p.read_text(encoding="utf-8"))["schema_version"] == cfg_mod.STAGE1B_SCHEMA_V80
    assert rep_full["regime1_tangent_transport"] is not None and rep_full["regime2_behavioral_gkd"] is not None
    # B07 witness: zero verified D4 trajectories -> K4 MUST fail with missing_matched_gold_control!
    assert "missing_matched_gold_control" in rep_full["arm_gates"]["K4"]["rejection_reasons"]
    # B03/B06/B08 witnesses: Regime-1 truncation ledger, shared prompt schedule SHA & multi-batch chain-rule
    assert "regime1_train_truncation_events" in rep_full["unified_observable_ledger"]
    r2_d = rep_full["regime2_behavioral_gkd"]
    assert len(r2_d["k4_step_prompt_schedule_sha256"]) == 64
    assert r2_d["d4_token_vs_byte_chain"]["chain_certified_ok"] is True
    assert r2_d["d4_token_vs_byte_chain"]["n_batches_evaluated"] == cfg_full.n_train_steps

    # B05 witness: when ALL doses fail selection safeguards (or ok=False), T/N/W/J MUST NOT run (G_L/C_L still run)!
    import chord_v80.skill_discovery.stage1b.regime1_stage as r1_mod
    import chord_v80.skill_discovery.stage1b.regime2_stage as r2_mod

    cfg_infeas = cfg_mod.Stage1BConfigV80(
        regime="regime1", rank=2, tc_rank_pad=4, source_ffn_layers=(1, 3), recip_ffn_layers=(1, 3),
        n_train_steps=1, code_tasks_per_step=2, prose_docs_per_step=2, eval_checkpoints=(0, 1), warmup_steps=0,
        source_n_train_steps=1, source_batch_size=2, source_warmup_steps=0,
        source_train_n=4, source_sel_n=2, prose_train_n=4, rollout_horizon=3, max_new_tokens=3,
        max_prompt_tokens=32, row_tile_size=8, vocab_tile_size=32, exact_gram_dim_limit=32,
        dose_grid=(0.01, 0.02), tangent_alphas=(0.0, 1.0), prose_kl_sel_cap=1e-18,
        strict_dev_hash_check=False, enable_short_ablations=False,
    )
    orig_build_dose = r1_mod.build_dose_matched_transport_and_nulls_v80
    dose_calls = [0]

    def _dose_wrap(*a: Any, **kw: Any) -> dict[str, Any]:
        dose_calls[0] += 1
        if dose_calls[0] == 1:
            return {"ok": False}
        return orig_build_dose(*a, **kw)

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(r1_mod, "build_dose_matched_transport_and_nulls_v80", _dose_wrap)
        rep_infeas = run_mod.run_stage1b_live_discovery_v80(
            dev_manifest_path=mp, base_hf="syn_base", recipient_hf="syn_recip", d4_hf="syn_d4", d7_hf="syn_d7",
            cfg=cfg_infeas, model_loader=_tracked_loader,
            sandbox_eval_fn=lambda hdr, _g, _t: (True, True, hdr), allow_cpu_for_unit_test=True,
        )
    assert rep_infeas["regime1_tangent_transport"]["admissible_dose_found"] is False
    assert rep_infeas["regime1_tangent_transport"]["selected_dose"] is None
    assert all(k not in rep_infeas["arm_gates"] for k in ("T", "N", "W", "J"))
    assert "G_L" in rep_infeas["arm_gates"] and "C_L" in rep_infeas["arm_gates"]

    # R1-01 witnesses: Python bool ok=False, NaN obs with ok=True, & failed source refit_ok=False MUST block selection!
    orig_fit_tr = r1_mod.fit_sample_normalized_transport_v80
    orig_ver_src = r1_mod.verify_source_identity_and_refit_v80
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(
            r1_mod, "fit_sample_normalized_transport_v80",
            lambda *a, **kw: {**orig_fit_tr(*a, **kw), "ok": False},
        )
        rep_badfit = run_mod.run_stage1b_live_discovery_v80(
            dev_manifest_path=mp, base_hf="syn_base", recipient_hf="syn_recip", d4_hf="syn_d4", d7_hf="syn_d7",
            cfg=cfg_infeas, model_loader=_tracked_loader,
            sandbox_eval_fn=lambda hdr, _g, _t: (False, True, hdr), allow_cpu_for_unit_test=True,
        )
    r1_bf = rep_badfit["regime1_tangent_transport"]
    assert r1_bf["recipient_fits_ok"] is False and r1_bf["admissible_dose_found"] is False
    assert r1_bf["mean_e_rank_cal_full"] is None and r1_bf["mean_e_access_heldout_full"] is None
    assert all(k not in rep_badfit["arm_gates"] for k in ("T", "N", "W", "J"))

    def _nan_efit_fit(*a: Any, **kw: Any) -> dict[str, Any]:
        out = orig_fit_tr(*a, **kw)
        out["obstructions"]["cal_full"]["e_fit"] = torch.tensor(float("nan"), dtype=torch.float64)
        out["ok"] = torch.tensor(True, dtype=torch.bool)
        return out

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(r1_mod, "fit_sample_normalized_transport_v80", _nan_efit_fit)
        rep_nan = run_mod.run_stage1b_live_discovery_v80(
            dev_manifest_path=mp, base_hf="syn_base", recipient_hf="syn_recip", d4_hf="syn_d4", d7_hf="syn_d7",
            cfg=cfg_infeas, model_loader=_tracked_loader,
            sandbox_eval_fn=lambda hdr, _g, _t: (False, True, hdr), allow_cpu_for_unit_test=True,
        )
    assert rep_nan["regime1_tangent_transport"]["admissible_dose_found"] is False
    assert rep_nan["regime1_tangent_transport"]["mean_e_rank_cal_full"] is None
    assert rep_nan["regime1_tangent_transport"]["mean_e_access_heldout_full"] is None
    assert all(k not in rep_nan["arm_gates"] for k in ("T", "N", "W", "J"))

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(
            r1_mod, "verify_source_identity_and_refit_v80",
            lambda *a, **kw: {**orig_ver_src(*a, **kw), "refit_ok": False},
        )
        rep_badsrc = run_mod.run_stage1b_live_discovery_v80(
            dev_manifest_path=mp, base_hf="syn_base", recipient_hf="syn_recip", d4_hf="syn_d4", d7_hf="syn_d7",
            cfg=cfg_infeas, model_loader=_tracked_loader,
            sandbox_eval_fn=lambda hdr, _g, _t: (False, True, hdr), allow_cpu_for_unit_test=True,
        )
    r1_bs = rep_badsrc["regime1_tangent_transport"]
    assert r1_bs["admissible_dose_found"] is False and r1_bs["selected_dose"] is None
    assert r1_bs["mean_e_rank_cal_full"] is None and r1_bs["mean_e_access_heldout_full"] is None
    assert all(k not in rep_badsrc["arm_gates"] for k in ("T", "N", "W", "J"))

    orig_fit_al = r1_mod.fit_per_site_alignments_v80
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(
            r1_mod, "fit_per_site_alignments_v80",
            lambda *a, **kw: {k: {**v, "ok": False} for k, v in orig_fit_al(*a, **kw).items()},
        )
        rep_badal = run_mod.run_stage1b_live_discovery_v80(
            dev_manifest_path=mp, base_hf="syn_base", recipient_hf="syn_recip", d4_hf="syn_d4", d7_hf="syn_d7",
            cfg=cfg_infeas, model_loader=_tracked_loader,
            sandbox_eval_fn=lambda hdr, _g, _t: (False, True, hdr), allow_cpu_for_unit_test=True,
        )
    r1_ba = rep_badal["regime1_tangent_transport"]
    assert r1_ba["per_site_alignment_ok"] is False and r1_ba["admissible_dose_found"] is False
    assert r1_ba["mean_e_rank_cal_full"] is None and r1_ba["mean_e_access_heldout_full"] is None
    assert all(k not in rep_badal["arm_gates"] for k in ("T", "N", "W", "J"))

    # B08 witness: chain-rule certification failure in Regime 2 fails closed with RuntimeError
    orig_chain_fn = r2_mod.compute_token_vs_byte_chain_decomp_v80

    def _bad_chain(*a: Any, **kw: Any) -> dict[str, Any]:
        out = orig_chain_fn(*a, **kw)
        out["ok"] = torch.tensor(False, dtype=torch.bool)
        return out

    cfg_r2_fail = cfg_mod.Stage1BConfigV80(
        regime="regime2", rank=2, tc_rank_pad=4, source_ffn_layers=(1, 3), recip_ffn_layers=(1, 3),
        n_train_steps=1, code_tasks_per_step=2, prose_docs_per_step=2, eval_checkpoints=(0, 1), warmup_steps=0,
        source_n_train_steps=1, source_batch_size=2, source_warmup_steps=0,
        source_train_n=4, source_sel_n=2, prose_train_n=4, rollout_horizon=2, max_new_tokens=2,
        max_prompt_tokens=32, row_tile_size=8, vocab_tile_size=32, exact_gram_dim_limit=32,
        strict_dev_hash_check=False, enable_short_ablations=False,
    )
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(r2_mod, "compute_token_vs_byte_chain_decomp_v80", _bad_chain)
        with pytest.raises(RuntimeError, match="chain-rule certification failed"):
            run_mod.run_stage1b_live_discovery_v80(
                dev_manifest_path=mp, base_hf="syn_base", recipient_hf="syn_recip", d4_hf="syn_d4", d7_hf="syn_d7",
                cfg=cfg_r2_fail, model_loader=_tracked_loader,
                sandbox_eval_fn=lambda hdr, _g, _t: (False, True, hdr), allow_cpu_for_unit_test=True,
            )

    # B01/B02 & live Colab transformers 5.24.1 witnesses: file-bound tokenizer.json + bilateral tamper + missing backend
    tok_dir = tmp_path / "tok_bundle"
    tok_dir.mkdir()
    tj = tok_dir / "tokenizer.json"
    tj_obj = {
        "version": "1.0",
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "(?i:a|b)"}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
            ],
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": False},
        "post_processor": None,
        "added_tokens": [
            {
                "id": 2, "content": "<|eos|>", "single_word": False, "lstrip": False,
                "rstrip": False, "normalized": False, "special": True,
            },
        ],
        "model": {
            "type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
            "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
            "vocab": {"a": 0, "b": 1}, "merges": ["a b"],
        },
    }
    tj_str = json.dumps(tj_obj)
    tj.write_text(tj_str, encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps({
            "eos_token": {"content": "<|eos|>"},
            "pad_token": "b",
            "bos_token": None,
            "added_tokens_decoder": {
                "3": {
                    "content": "<|audio_start|>", "single_word": False, "lstrip": False,
                    "rstrip": False, "normalized": False, "special": True,
                }
            },
        }),
        encoding="utf-8",
    )
    tj_sha = hashlib.sha256(tj.read_bytes()).hexdigest()
    tok_f = types.SimpleNamespace(init_kwargs={"tokenizer_file": str(tj)})
    assert pan_mod.compute_tokenizer_digest_v80(tok_f) == (tj_sha, "tokenizer_json_file")
    # 1. init_kwargs["tokenizer_file"]=None + local directory name_or_path containing tokenizer.json
    tok_local = types.SimpleNamespace(init_kwargs={"tokenizer_file": None}, name_or_path=str(tok_dir))
    assert pan_mod.compute_tokenizer_digest_v80(tok_local) == (tj_sha, "tokenizer_json_file")
    # Oversized path component (OSError ENAMETOOLONG) falls through cleanly without crashing
    tok_long_p = types.SimpleNamespace(
        init_kwargs={"tokenizer_file": None}, name_or_path="x" * 4096,
        backend_tokenizer=types.SimpleNamespace(to_str=lambda: '{"ok":1}'),
    )
    assert pan_mod.compute_tokenizer_digest_v80(tok_long_p)[1] == "backend_tokenizer_json"

    # Mirror live Colab transformers 5.24.1 Qwen3_5Tokenizer: trim_offsets=True, list merges, added_tokens_decoder!
    bt_qwen35_live = {
        **tj_obj,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "(?i:a|b)"}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
            ],
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": True},
        "added_tokens": [
            {
                "id": 2, "content": "<|eos|>", "single_word": False, "lstrip": False,
                "rstrip": False, "normalized": False, "special": True,
            },
            {
                "id": 3, "content": "<|audio_start|>", "single_word": False, "lstrip": False,
                "rstrip": False, "normalized": False, "special": True,
            },
            {
                "id": 1, "content": "b", "single_word": False, "lstrip": False,
                "rstrip": False, "normalized": False, "special": True,
            },
        ],
        "model": {
            **tj_obj["model"],
            "continuing_subword_prefix": None,
            "merges": [["a", "b"]],
        },
    }

    def _mk_bound_tok(
        *,
        bt_payload: dict[str, Any] | None = None,
        vocab: dict[str, int] | None = None,
        eos_id: int | None = 2,
        eos_tok: str | None = "<|eos|>",
        bos_id: int | None = None,
        pad_id: int | None = 1,
        has_bt: bool = True,
        repo: str = "Qwen/Qwen3.5-4B",
    ) -> Any:
        v_map = {"a": 0, "b": 1, "<|eos|>": 2, "<|audio_start|>": 3} if vocab is None else vocab
        bt_s = json.dumps(bt_qwen35_live if bt_payload is None else bt_payload)
        ns = types.SimpleNamespace(
            vocab_size=len(v_map), eos_token_id=eos_id, eos_token=eos_tok, bos_token_id=bos_id,
            pad_token_id=pad_id, all_special_ids=[x for x in (eos_id, pad_id) if x is not None],
            init_kwargs={"tokenizer_file": None}, name_or_path=repo,
            get_vocab=lambda: dict(v_map), encode=lambda _s, add_special_tokens=False: [0],
        )
        if has_bt:
            ns.backend_tokenizer = types.SimpleNamespace(to_str=lambda: bt_s)
        return ns

    # 2. HF cache fallback via try_to_load_from_cache(repo, "tokenizer.json", revision=...) + B01/B02 witnesses
    seen_hf_calls: list[tuple[str, str, Any]] = []
    fake_hf_hub = types.ModuleType("huggingface_hub")
    sentinel_no_exist = object()
    tj_min = tmp_path / "min_tok.json"
    tj_min.write_text('{"custom": 1}', encoding="utf-8")

    def _fake_try_cache(repo: str, fname: str, *, revision: Any = None) -> Any:
        seen_hf_calls.append((repo, fname, revision))
        if repo == "Qwen/Qwen3.5-4B":
            return str(tj)
        if repo == "Qwen/MinimalMock":
            return str(tj_min)
        if repo == "Qwen/Qwen3.5-missing":
            return sentinel_no_exist
        raise RuntimeError("offline cache boom")

    fake_hf_hub.try_to_load_from_cache = _fake_try_cache  # type: ignore[attr-defined]
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setitem(sys.modules, "huggingface_hub", fake_hf_hub)
        tok_hf_t = _mk_bound_tok()
        tok_hf_s = _mk_bound_tok()
        v_hf = pan_mod.verify_identical_tokenizers_v80(
            tok_hf_t, tok_hf_s, expected_tokenizer_sha256=tj_sha,
            teacher_revision="rev_d4", student_revision="rev_r",
        )
        assert v_hf["digest_source"] == "tokenizer_json_file" and v_hf["pinned_sha256_verified"] is True
        assert ("Qwen/Qwen3.5-4B", "tokenizer.json", "rev_d4") in seen_hf_calls
        assert ("Qwen/Qwen3.5-4B", "tokenizer.json", "rev_r") in seen_hf_calls

        # Asymmetric tamper vs clean -> rejected by live backend_tokenizer JSON equality
        tok_hf_tamper = _mk_bound_tok(bt_payload={**tj_obj, "normalizer": {"type": "NFD"}})
        with pytest.raises(ValueError, match="backend_tokenizer JSON mismatch"):
            pan_mod.verify_identical_tokenizers_v80(tok_hf_t, tok_hf_tamper)

        # B01: Bilateral identical mutations on BOTH teacher & student MUST ALL fail closed against tokenizer.json!
        bad_pre = {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "(?i:c|d)"}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
            ],
        }
        bad_lstrip = [
            {**bt_qwen35_live["added_tokens"][0], "lstrip": True},
            bt_qwen35_live["added_tokens"][1],
        ]
        bad_base_lstrip = [
            bt_qwen35_live["added_tokens"][0],
            bt_qwen35_live["added_tokens"][1],
            {**bt_qwen35_live["added_tokens"][2], "lstrip": True},
        ]
        for pat, payload in (
            ("normalizer", {**bt_qwen35_live, "normalizer": {"type": "NFD"}}),
            ("model.vocab", {**bt_qwen35_live, "model": {**bt_qwen35_live["model"], "vocab": {"a": 0, "z": 1}}}),
            ("model.merges", {**bt_qwen35_live, "model": {**bt_qwen35_live["model"], "merges": [["b", "a"]]}}),
            ("model parameters", {**bt_qwen35_live, "model": {**bt_qwen35_live["model"], "dropout": 1.0}}),
            ("pre_tokenizer", {**bt_qwen35_live, "pre_tokenizer": bad_pre}),
            ("decoder", {**bt_qwen35_live, "decoder": {"type": "Metaspace"}}),
            ("added_tokens", {**bt_qwen35_live, "added_tokens": [{"id": 9, "content": "<|eos|>"}]}),
            ("added_tokens flags", {**bt_qwen35_live, "added_tokens": bad_lstrip}),
            ("added_tokens flags", {**bt_qwen35_live, "added_tokens": bad_base_lstrip}),
        ):
            t_mut = _mk_bound_tok(bt_payload=payload)
            with pytest.raises(ValueError, match=pat):
                pan_mod.verify_identical_tokenizers_v80(t_mut, _mk_bound_tok(bt_payload=payload))
        with pytest.raises(ValueError, match="get_vocab"):
            pan_mod.verify_identical_tokenizers_v80(
                _mk_bound_tok(vocab={"a": 0, "b": 1, "<|eos|>": 9}),
                _mk_bound_tok(vocab={"a": 0, "b": 1, "<|eos|>": 9}),
            )
        with pytest.raises(ValueError, match="not present"):
            pan_mod.verify_identical_tokenizers_v80(_mk_bound_tok(eos_id=99), _mk_bound_tok(eos_id=99))
        with pytest.raises(ValueError, match="eos_token"):
            pan_mod.verify_identical_tokenizers_v80(_mk_bound_tok(eos_id=1), _mk_bound_tok(eos_id=1))
        with pytest.raises(ValueError, match="in config"):
            pan_mod.verify_identical_tokenizers_v80(
                _mk_bound_tok(eos_id=1, eos_tok="b"), _mk_bound_tok(eos_id=1, eos_tok="b")
            )
        with pytest.raises(ValueError, match="!= None"):
            pan_mod.verify_identical_tokenizers_v80(_mk_bound_tok(bos_id=0), _mk_bound_tok(bos_id=0))
        # Minimal mock JSON file (without "model") rejects mismatched backend JSON & passes matching backend JSON
        t_min_ok = _mk_bound_tok(bt_payload={"custom": 1}, repo="Qwen/MinimalMock")
        assert pan_mod.verify_identical_tokenizers_v80(t_min_ok, t_min_ok)["identical"] is True
        t_min_bad = _mk_bound_tok(bt_payload={"custom": 2}, repo="Qwen/MinimalMock")
        with pytest.raises(ValueError, match="does not match"):
            pan_mod.verify_identical_tokenizers_v80(t_min_bad, t_min_bad)

        # B02: Missing/asymmetric backend_tokenizer & synthetic tokenizer referencing file fail closed!
        with pytest.raises(ValueError, match="backend_tokenizer.to_str"):
            pan_mod.verify_identical_tokenizers_v80(_mk_bound_tok(has_bt=False), _mk_bound_tok(has_bt=False))
        with pytest.raises(ValueError, match="backend_tokenizer.to_str"):
            pan_mod.verify_identical_tokenizers_v80(_mk_bound_tok(has_bt=True), _mk_bound_tok(has_bt=False))
        with pytest.raises(ValueError, match="missing callable"):
            pan_mod._verify_tokenizer_matches_file_v80(_mk_bound_tok(has_bt=False), tj, "teacher")
        syn_spoof = SyntheticByteTokenizerV80(vocab_size=130, offset=0)
        syn_spoof.name_or_path = str(tok_dir)  # type: ignore[attr-defined]
        with pytest.raises(ValueError, match="backend_tokenizer.to_str"):
            pan_mod.verify_identical_tokenizers_v80(syn_spoof, syn_spoof)

        # Non-file sentinel (_CACHED_NO_EXIST) & cache exception fall through cleanly to backend_tokenizer_json
        tok_miss = types.SimpleNamespace(
            init_kwargs={"tokenizer_file": None}, name_or_path="Qwen/Qwen3.5-missing",
            backend_tokenizer=types.SimpleNamespace(to_str=lambda: '{"b":1}'),
        )
        assert pan_mod.compute_tokenizer_digest_v80(tok_miss)[1] == "backend_tokenizer_json"
        tok_err = types.SimpleNamespace(
            init_kwargs={"tokenizer_file": None}, name_or_path="Qwen/Qwen3.5-err",
            backend_tokenizer=types.SimpleNamespace(to_str=lambda: '{"b":2}'),
        )
        assert pan_mod.compute_tokenizer_digest_v80(tok_err)[1] == "backend_tokenizer_json"

    # CUDA --smoke allow_syn_tok guard: strict_dev_hash_check=True MUST still reject synthetic tokenizers!
    cfg_r2_strict = cfg_mod.Stage1BConfigV80(
        regime="regime2", rank=2, tc_rank_pad=4, source_ffn_layers=(1, 3), recip_ffn_layers=(1, 3),
        n_train_steps=1, code_tasks_per_step=2, prose_docs_per_step=2, eval_checkpoints=(0, 1), warmup_steps=0,
        source_n_train_steps=1, source_batch_size=2, source_warmup_steps=0,
        source_train_n=4, source_sel_n=2, prose_train_n=4, rollout_horizon=2, max_new_tokens=2,
        max_prompt_tokens=32, row_tile_size=8, vocab_tile_size=32, exact_gram_dim_limit=32,
        strict_dev_hash_check=True, enable_short_ablations=False,
    )
    mp_splits = json.loads(mp.read_text(encoding="utf-8"))["splits"]
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(
            run_mod, "load_verified_dev_manifest_v80",
            lambda *_a, **_k: {
                "independently_authenticated": True, "splits": mp_splits,
                "manifest_sha256": cfg_mod.LOCKED_DEV_MANIFEST_SHA256_V80,
            },
        )
        with pytest.raises(ValueError, match="authentic serialized tokenizer specs"):
            run_mod.run_stage1b_live_discovery_v80(
                dev_manifest_path=mp, base_hf="syn_base", recipient_hf="syn_recip", d4_hf="syn_d4", d7_hf="syn_d7",
                cfg=cfg_r2_strict, model_loader=_tracked_loader,
                sandbox_eval_fn=lambda hdr, _g, _t: (False, True, hdr), allow_cpu_for_unit_test=True,
            )

    # Regime-only slices
    r1_only = run_mod.run_stage1b_synthetic_discovery_v80(regime="regime1")
    assert r1_only["regime1_tangent_transport"] is not None and r1_only["regime2_behavioral_gkd"] is None
    r2_only = run_mod.run_stage1b_synthetic_discovery_v80(regime="regime2")
    assert r2_only["regime1_tangent_transport"] is None and r2_only["regime2_behavioral_gkd"] is not None

    # Fail-closed runner guards
    with pytest.raises(RuntimeError, match="allow_cpu_for_unit_test"):
        run_mod.run_stage1b_live_discovery_v80(dev_manifest_path=mp, cfg=cfg_full, allow_cpu_for_unit_test=True)
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        run_mod.run_stage1b_live_discovery_v80(dev_manifest_path=mp, cfg=cfg_full, allow_cpu_for_unit_test=False)
    with pytest.raises(RuntimeError, match="admission rejected"):
        run_mod.run_stage1b_live_discovery_v80(
            dev_manifest_path=mp, cfg=cfg_mod.Stage1BConfigV80(
                regime="regime1", rank=2, tc_rank_pad=4, source_ffn_layers=(1, 3), recip_ffn_layers=(1, 3),
                n_train_steps=1, eval_checkpoints=(0, 1), warmup_steps=0, source_n_train_steps=1,
                source_warmup_steps=0, source_train_n=4, source_sel_n=2, prose_train_n=4,
                max_new_tokens=2, rollout_horizon=2, max_wall_sec=0.0001, strict_dev_hash_check=False,
            ),
            model_loader=_tracked_loader, sandbox_eval_fn=lambda hdr, _g, _t: (False, True, hdr),
            allow_cpu_for_unit_test=True,
        )

    # Simulated CUDA fail-closed guards (B02 pinned manifest SHA, strict hash, Ozaki env, unauth manifest)
    pin_man_sha = cfg_mod.LOCKED_DEV_MANIFEST_SHA256_V80
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(torch.cuda, "is_available", lambda: True)
        with pytest.raises(ValueError, match="LOCKED_DEV_MANIFEST_SHA256_V80"):
            run_mod.run_stage1b_live_discovery_v80(
                dev_manifest_path=mp, cfg=cfg_mod.Stage1BConfigV80(), expected_manifest_sha256="a" * 64,
            )
        with pytest.raises(ValueError, match="strict_dev_hash_check"):
            run_mod.run_stage1b_live_discovery_v80(
                dev_manifest_path=mp, cfg=cfg_mod.Stage1BConfigV80(strict_dev_hash_check=False),
            )
        with pytest.raises(ValueError, match="expected_manifest_sha256"):
            run_mod.run_stage1b_live_discovery_v80(dev_manifest_path=mp, cfg=cfg_mod.Stage1BConfigV80())
        mp_ctx.setattr(
            run_mod, "load_verified_dev_manifest_v80",
            lambda *_a, **_k: {"independently_authenticated": False, "splits": {}, "manifest_sha256": pin_man_sha},
        )
        mp_ctx.setattr(run_mod, "verify_ozaki_fp64_env_v80", lambda strict_import_order=True: {"ok": True})
        with pytest.raises(ValueError, match="independent authentication"):
            run_mod.run_stage1b_live_discovery_v80(
                dev_manifest_path=mp, cfg=cfg_mod.Stage1BConfigV80(), expected_manifest_sha256=pin_man_sha,
            )
        mp_ctx.setattr(
            run_mod, "load_verified_dev_manifest_v80",
            lambda *_a, **_k: {"independently_authenticated": True, "splits": {}, "manifest_sha256": "b" * 64},
        )
        with pytest.raises(ValueError, match="Authenticated manifest SHA-256"):
            run_mod.run_stage1b_live_discovery_v80(
                dev_manifest_path=mp, cfg=cfg_mod.Stage1BConfigV80(), expected_manifest_sha256=pin_man_sha,
            )
        mp_ctx.setattr(run_mod, "verify_ozaki_fp64_env_v80", lambda strict_import_order=True: {"ok": False})
        with pytest.raises(RuntimeError, match="Ozaki"):
            run_mod.run_stage1b_live_discovery_v80(
                dev_manifest_path=mp, cfg=cfg_mod.Stage1BConfigV80(), expected_manifest_sha256=pin_man_sha,
            )
        mp_ctx.setattr(run_mod, "verify_triton_byte_gkd_digest_v80", lambda: {"ok": False})
        with pytest.raises(RuntimeError, match="TRITON_BYTE_GKD_KERNEL_SRC"):
            run_mod.run_stage1b_live_discovery_v80(dev_manifest_path=mp, cfg=cfg_full, allow_cpu_for_unit_test=True)

    # Rule 3 stop-and-fix & wall-clock timeout inside _poll_stop
    from chord_v80 import reasoning_anatomy as ra_mod

    class _TripMonitor:
        def __init__(self, **_kw: Any) -> None:
            self.samples: list[Any] = []
            self.stop_and_fix_triggered = True

        def __enter__(self) -> _TripMonitor:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(ra_mod, "GPUMonitorThreadV80", _TripMonitor)
        with pytest.raises(RuntimeError, match="stop-and-fix"):
            run_mod.run_stage1b_live_discovery_v80(
                dev_manifest_path=mp, base_hf="syn_base", recipient_hf="syn_recip",
                d4_hf="syn_d4", d7_hf="syn_d7", cfg=cfg_full,
                model_loader=_tracked_loader, sandbox_eval_fn=lambda hdr, _g, _t: (False, True, hdr),
                allow_cpu_for_unit_test=True,
            )

    # CLI modes (--self-test, --smoke with/without output_json, --live-hf success/missing/refusal, help RC=2)
    st_json = tmp_path / "self_test.json"
    sm_json = tmp_path / "smoke.json"
    assert cli_mod.main_stage1b_v80(["--self-test", "--output-json", str(st_json)]) == 0
    st_data = json.loads(st_json.read_text(encoding="utf-8"))
    assert st_data["passed"] is True and st_data["fakecuda_4dtype_audit"]["passed"] is True
    assert all(st_data["fakecuda_4dtype_audit"]["positive_controls"].values())
    assert cli_mod.main_stage1b_v80(["--smoke", "--stage1b-regime", "regime1", "--output-json", str(sm_json)]) == 0
    assert json.loads(sm_json.read_text(encoding="utf-8"))["smoke_passed"] is True
    assert cli_mod.run_stage1b_smoke_v80(regime="regime1", output_json=None)["smoke_passed"] is True
    assert cli_mod.main_stage1b_v80([]) == 2
    with pytest.raises(ValueError, match="--dev-manifest"):
        cli_mod.main_stage1b_v80(["--live-hf"])
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        cli_mod.main_stage1b_v80(["--live-hf", "--dev-manifest", str(mp)])
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(
            cli_mod, "run_stage1b_live_discovery_v80",
            lambda **_kw: {"diagnosis": {"outcome_label": "stub"}, "total_wall_sec": 0.1},
        )
        assert cli_mod.main_stage1b_v80(["--live-hf", "--dev-manifest", str(mp)]) == 0
    assert s1b.STAGE1B_SCHEMA_V80 == cfg_mod.STAGE1B_SCHEMA_V80
