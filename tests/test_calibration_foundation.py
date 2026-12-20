# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit tests for calibration constants, catalogue, types, packing, splits, fingerprints, synthetic."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest
import torch

from chord_v80.calibration import (
    CANONICAL_HUBS_V80,
    CalibrationAxisSpec,
    CalibrationRecordV80,
    CalibrationTokenBatchV80,
    UniversalCalibrationConfigV80,
    _batch_row_fp_gpu_v80,
    _batch_row_fp_host_v80,
    _build_1d_bool_on_device,
    _build_1d_float64_on_device,
    _build_1d_int64_on_device,
    _build_synthetic_records_v80,
    _canonicalize_device_v80,
    _check_bool,
    _check_float,
    _check_int,
    _check_nonempty_str_v80,
    _check_optional_str_v80,
    _collect_batches_fp_gpu_v80,
    _collect_external_eval_texts_v80,
    _extract_feature_rows_v80,
    _extract_probe_token_rows_v80,
    _fp_sets_disjoint_gpu_v80,
    _is_fake_tensor_v80,
    _json_safe_float,
    _pack_records_to_batch_v80,
    _pack_unpadded_doc_blocks_v80,
    _strict_bool_scalar_tensor_v80,
    _tensor_rows_fp_gpu_v80,
    _TinyDeterministicTokenizerV80,
    _tokenize_text_strict_v80,
    _validate_sha256_hex_v80,
    _validate_strict_json_value_v80,
    _verify_split_manifest_integrity_v80,
    assign_component_split_v80,
    build_canonical_111_axes_v80,
    build_universal_calibration_v80,
    extract_protected_identities_v80,
    load_dataset_manifest_v80,
    partition_records_disjoint_v80,
    validate_axes_catalogue_v80,
)
from chord_v80.calibration.constants import _reject_nonstandard_json_constant


def _axes5() -> tuple[CalibrationAxisSpec, ...]:
    names = ["code", "math", "json", "multilingual", "prose"]
    return tuple(CalibrationAxisSpec(i, names[i], "f", "m", "short", 2, 64, 0.2, 2, True) for i in range(5))


def _cfg(**kw):
    d = dict(
        hub_name="test_hub",
        hidden_size=4,
        vocab_size=48,
        ops_length=0,
        device="cpu",
        vocab_chunk_size=8,
        context_chunk_size=4,
        candidate_chunk_size=8,
        min_rows_per_cell=2,
        max_selected_feature_rows=64,
        max_context_tokens=32,
        jacobi_sweeps=6,
        hedge_rounds=4,
        self_test_only=True,
    )
    d.update(kw)
    return UniversalCalibrationConfigV80(**d)


def test_constants_and_validation_helpers() -> None:
    assert CANONICAL_HUBS_V80["hubQwen3508B"].source_stages == 49
    assert CANONICAL_HUBS_V80["hubQwen3508B"].terminal_factor == 50
    assert _check_int(5, "x", min_val=0, max_val=10) == 5
    with pytest.raises(ValueError):
        _check_int(True, "x")
    with pytest.raises(ValueError):
        _check_int(-1, "x", min_val=0)
    with pytest.raises(ValueError):
        _check_int(11, "x", max_val=10)

    assert _check_float(0.5, "f", min_val=0.0, max_val=1.0, strict_min=True) == 0.5
    with pytest.raises(ValueError):
        _check_float(False, "f")
    with pytest.raises(ValueError):
        _check_float(float("nan"), "f")
    with pytest.raises(ValueError):
        _check_float(0.0, "f", min_val=0.0, strict_min=True)
    with pytest.raises(ValueError):
        _check_float(-1.0, "f", min_val=0.0, strict_min=False)
    with pytest.raises(ValueError):
        _check_float(2.0, "f", max_val=1.0)

    assert _check_bool(True, "b") is True
    with pytest.raises(ValueError):
        _check_bool(1, "b")

    assert _json_safe_float(True) is None
    assert _json_safe_float("a") is None
    assert _json_safe_float(float("inf")) is None
    assert _json_safe_float(1.5) == 1.5

    assert _canonicalize_device_v80("cpu") == torch.device("cpu")
    assert _canonicalize_device_v80("cuda") == torch.device("cuda", 0)
    assert _canonicalize_device_v80("cuda:0") == torch.device("cuda", 0)
    assert _is_fake_tensor_v80(torch.zeros(1)) is False

    v_t, ok_t = _strict_bool_scalar_tensor_v80(torch.tensor(True), torch.device("cpu"))
    assert bool(v_t.item()) and bool(ok_t.item())
    v_f, ok_f = _strict_bool_scalar_tensor_v80(torch.ones((1, 1), dtype=torch.bool), torch.device("cpu"))
    assert not bool(v_f.item()) and not bool(ok_f.item())
    v_b, ok_b = _strict_bool_scalar_tensor_v80(False, torch.device("cpu"))
    assert not bool(v_b.item()) and bool(ok_b.item())
    _, ok_bad = _strict_bool_scalar_tensor_v80("true", torch.device("cpu"))
    assert not bool(ok_bad.item())

    assert _validate_sha256_hex_v80(None, "h") is None
    h_low = hashlib.sha256(b"abc").hexdigest()
    assert _validate_sha256_hex_v80(h_low.upper(), "h") == h_low
    with pytest.raises(ValueError):
        _validate_sha256_hex_v80(123, "h")
    with pytest.raises(ValueError):
        _validate_sha256_hex_v80("zz" * 32, "h")

    assert _build_1d_int64_on_device([0, 3, 0], torch.device("cpu")).tolist() == [0, 3, 0]
    assert _build_1d_float64_on_device([0.0, 2.5], torch.device("cpu")).tolist() == [0.0, 2.5]
    assert _build_1d_bool_on_device([False, True], torch.device("cpu")).tolist() == [False, True]

    with pytest.raises(ValueError):
        _reject_nonstandard_json_constant("NaN")
    _validate_strict_json_value_v80({"a": [1, 2.0, True, None, "s"]})
    with pytest.raises(ValueError):
        _validate_strict_json_value_v80(float("nan"))
    with pytest.raises(ValueError):
        _validate_strict_json_value_v80({1: "a"})
    with pytest.raises(ValueError):
        _validate_strict_json_value_v80(object())

    assert _check_nonempty_str_v80("ok", "s") == "ok"
    with pytest.raises(ValueError):
        _check_nonempty_str_v80("   ", "s")
    assert _check_optional_str_v80(None, "s") is None
    assert _check_optional_str_v80("", "s", allow_empty=True) == ""
    with pytest.raises(ValueError):
        _check_optional_str_v80(5, "s")
    with pytest.raises(ValueError):
        _check_optional_str_v80("   ", "s")


def test_catalogue_and_manifest_validation(tmp_path: Path) -> None:
    ax111 = build_canonical_111_axes_v80()
    assert len(ax111) == 111
    assert ax111[0].canonical_domain == "code"
    assert CalibrationAxisSpec(0, "chat_tool", "f", "m", "short", 2, 10, 1.0, 2, True).canonical_domain == "prose"
    assert CalibrationAxisSpec(0, "unknown_ax", "f", "m", "short", 2, 10, 1.0, 2, True).canonical_domain == "prose"
    with pytest.raises(ValueError):
        CalibrationAxisSpec(0, "code", "f", "m", "short", 10, 5, 1.0, 2, True).validate()
    with pytest.raises(ValueError):
        validate_axes_catalogue_v80([])
    with pytest.raises(ValueError):
        validate_axes_catalogue_v80([CalibrationAxisSpec(1, "code", "f", "m", "short", 2, 10, 1.0, 2, True)])
    with pytest.raises(ValueError):
        validate_axes_catalogue_v80([CalibrationAxisSpec(0, "code", "f", "m", "short", 2, 10, 0.5, 2, True)])

    h0 = hashlib.sha256(b"hello").hexdigest()
    rec_ok = CalibrationRecordV80(
        "r0", "hello", 0, "s0", content_sha256=h0.upper(), parent_ids=("p0",), behavior_labels=("prompt", "answer")
    )
    rec_ok.validate(max_cell_id=5)
    with pytest.raises(ValueError):
        CalibrationRecordV80("r", "t", 0, "s", parent_ids="not_tuple").validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CalibrationRecordV80("r", "t", 0, "s", parent_ids=("",)).validate()
    with pytest.raises(ValueError):
        CalibrationRecordV80("r", "t", 0, "s", behavior_labels="bad").validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CalibrationRecordV80("r", "t", 0, "s", behavior_labels=("bad_state",)).validate()
    with pytest.raises(ValueError):
        CalibrationRecordV80("r", "t", 0, "s", metadata="bad").validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CalibrationRecordV80("r", "t", 0, "s", metadata={"x": float("nan")}).validate()

    # Manifest loading: JSON array, JSON {"records": ...}, JSONL, and all error paths
    with pytest.raises(FileNotFoundError):
        load_dataset_manifest_v80(tmp_path / "missing.json")
    p_empty = tmp_path / "empty.json"
    p_empty.write_text("   ", encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset_manifest_v80(p_empty)

    row_dict = {
        "record_id": "m0",
        "text": "def f(): return 1",
        "cell_id": 0,
        "source_id": "src",
        "content_sha256": h0.upper(),
        "parent_ids": ["p1"],
        "behavior_labels": ["prompt", "answer"],
        "metadata": {"k": 1},
    }
    p_arr = tmp_path / "arr.json"
    p_arr.write_text(json.dumps([row_dict]), encoding="utf-8")
    loaded_arr = load_dataset_manifest_v80(p_arr)
    assert len(loaded_arr) == 1 and loaded_arr[0].content_sha256 == h0

    p_obj = tmp_path / "obj.json"
    p_obj.write_text(json.dumps({"records": [row_dict]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset_manifest_v80(p_obj)

    p_jsonl = tmp_path / "rows.jsonl"
    p_jsonl.write_text(
        json.dumps(row_dict) + "\n\n" + json.dumps({**row_dict, "record_id": "m1"}) + "\n", encoding="utf-8"
    )
    assert len(load_dataset_manifest_v80(p_jsonl)) == 2

    for bad_name, content in [
        ("nan.json", '[{"record_id":"a","text":"b","cell_id":0,"source_id":"s","metadata":{"x":NaN}}]'),
        ("bad_root.json", '{"not_records": 1}'),
        ("empty_list.json", "[]"),
        ("bad_row.json", "[123]"),
        ("bad_parents.json", json.dumps([{**row_dict, "parent_ids": 123}])),
        ("bad_beh.json", json.dumps([{**row_dict, "behavior_labels": 123}])),
        ("bad_meta.json", json.dumps([{**row_dict, "metadata": [1, 2]}])),
        ("dup_id.json", '[{"record_id":"a","text":"b"}]'),
        ("bad_jsonl_row.jsonl", "123\n"),
    ]:
        pf = tmp_path / bad_name
        pf.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            load_dataset_manifest_v80(pf)


def test_config_and_token_batch_validation() -> None:
    # Hub exact match & non-exact
    c_exact = UniversalCalibrationConfigV80(
        hub_name="hubQwen3508B",
        hidden_size=1024,
        vocab_size=248320,
        ops_length=48,
        device="cuda:0",
        self_test_only=False,
    )
    assert c_exact.is_canonical_hub_exact() is True
    assert c_exact.resolved_device() == torch.device("cuda", 0)
    c_exact.validate()

    # Invalid configs
    for kw in [
        dict(device="cpu", self_test_only=False),
        dict(cal_cut=90, val_cut=80),
        dict(rollout_mode="bad_mode"),
        dict(vocab_multiplier_max=0.5),
        dict(behavior_multiplier_max=0.5),
        dict(spectral_multiplier_max=0.0),
        dict(spectral_additive_max=-1.0),
        dict(workspace_cap_bytes=16),
        dict(stage_ids=(0, 0)),
        dict(stage_ids=()),
        dict(ops_length=1, stage_ids=(0,), require_full_stage_audit=True),
        dict(exposure_floors=(0.6, 0.6)),
        dict(probability_floors=(0.5, 0.5), require_probability_floors=True),
        dict(require_probability_floors=True),
        dict(required_behavior_ids=(99,)),
        dict(required_transition_ids=(99,)),
        dict(hedge_eta=-1.0),
        dict(hedge_loss_bound=-1.0),
    ]:
        if kw == dict(probability_floors=(0.5, 0.5), require_probability_floors=True):
            with pytest.raises(ValueError):
                _cfg(**kw).validate(cluster_sizes=(2, 2))
        else:
            with pytest.raises(ValueError):
                _cfg(**kw).validate()

    with pytest.raises(ValueError):
        _cfg(probability_floors=(0.01,)).validate(cluster_sizes=(2, 2))

    # CalibrationTokenBatchV80 validation branches
    b = CalibrationTokenBatchV80(
        input_ids=torch.tensor([[1, 2]], dtype=torch.int64),
        doc_ids=torch.tensor([[1, 1]], dtype=torch.int64),
        attention_mask=torch.tensor([[True, True]], dtype=torch.bool),
        score_mask=torch.tensor([[True]], dtype=torch.bool),
        cell_ids=torch.tensor([[0, 0]], dtype=torch.int64),
        behavior_ids=torch.tensor([[0, 3]], dtype=torch.int64),
        record_ids=("r0",),
    )
    b.validate(vocab_size=10)
    with pytest.raises(ValueError):
        dataclasses.replace(b, input_ids=torch.tensor([1, 2], dtype=torch.int64)).validate()
    with pytest.raises(ValueError):
        dataclasses.replace(b, input_ids=torch.tensor([[1]], dtype=torch.int64)).validate()
    with pytest.raises(ValueError):
        dataclasses.replace(b, doc_ids=torch.tensor([[1]], dtype=torch.int64)).validate()
    with pytest.raises(ValueError):
        dataclasses.replace(b, input_ids=torch.tensor([[99, 2]], dtype=torch.int64)).validate(vocab_size=10)


def test_packing_splits_fingerprints_and_synthetic() -> None:
    dev = torch.device("cpu")
    tok = _TinyDeterministicTokenizerV80(48)
    assert tok.encode("   ") == []
    assert tok.decode([0, 1, 999]) != ""

    with pytest.raises(ValueError):
        _tokenize_text_strict_v80(object(), "hi", vocab_size=48, max_len=8)

    class _BadTok:
        def __init__(self, out):
            self._out = out

        def encode(self, text: str, add_special_tokens: bool = False):
            return self._out

    with pytest.raises(ValueError):
        _tokenize_text_strict_v80(_BadTok([]), "hi", vocab_size=48, max_len=8)
    with pytest.raises(ValueError):
        _tokenize_text_strict_v80(_BadTok([999]), "hi", vocab_size=48, max_len=8)
    with pytest.raises(ValueError):
        _tokenize_text_strict_v80(_BadTok([True]), "hi", vocab_size=48, max_len=8)

    # _pack_records_to_batch_v80 & _pack_unpadded_doc_blocks_v80
    with pytest.raises(ValueError):
        _pack_records_to_batch_v80([], {}, max_seq_len=8, device=dev)
    with pytest.raises(ValueError):
        _pack_unpadded_doc_blocks_v80([], {}, max_seq_len=8, device=dev)
    r0 = CalibrationRecordV80("r0", "a b", 0, "s0", behavior_labels=("prompt", "reasoning"))
    r1 = CalibrationRecordV80("r1", "c", 0, "s1")
    b = _pack_records_to_batch_v80([r0, r1], {"r0": [1, 2], "r1": [3]}, max_seq_len=4, device=dev)
    assert b.valid_token_count == 3 and b.has_padding is True
    in_u, doc_u = _pack_unpadded_doc_blocks_v80([r0, r1], {"r0": [1, 2], "r1": [3]}, max_seq_len=2, device=dev)
    assert in_u.numel() == 3 and doc_u.numel() == 3

    # _extract_feature_rows_v80 error branches & 0-row compact branch
    with pytest.raises(ValueError):
        _extract_feature_rows_v80(torch.zeros((2, 2, 4), dtype=torch.int64), b, 4, dev)
    with pytest.raises(ValueError):
        _extract_feature_rows_v80(torch.zeros((2, 3, 4), dtype=torch.float64), b, 4, dev)
    with pytest.raises(ValueError):
        _extract_feature_rows_v80(torch.zeros((2, 4), dtype=torch.float64), b, 4, dev)
    with pytest.raises(ValueError):
        _extract_feature_rows_v80(torch.zeros((9, 4), dtype=torch.float64), b, 4, dev)
    with pytest.raises(ValueError):
        _extract_feature_rows_v80(torch.zeros((4,), dtype=torch.float64), b, 4, dev)
    b_novc = dataclasses.replace(b, valid_token_count=None)
    with pytest.raises(ValueError):
        _extract_feature_rows_v80(torch.zeros((2, 4), dtype=torch.float64), b_novc, 4, dev)
    b_zero = dataclasses.replace(b, attention_mask=torch.zeros_like(b.attention_mask), valid_token_count=0)
    rows0, mask0 = _extract_feature_rows_v80(torch.zeros((0, 4), dtype=torch.float64), b_zero, 4, dev)
    assert rows0.shape == (4, 4) and not bool(mask0.any().item())

    # Splits, identities, external eval collector, probe extraction
    r_full = CalibrationRecordV80(
        "rf",
        "def f(): return 1",
        0,
        "s0",
        repo_id="repoA",
        file_id="a.py",
        task_id="t1",
        prompt="write f",
        content_sha256=hashlib.sha256(b"x").hexdigest(),
        parent_ids=("par1",),
    )
    ids_f = extract_protected_identities_v80(
        r_full,
        source_token_ids=[1, 2],
        target_token_ids=[3, 4],
        prompt_source_token_ids=[5, 6],
        prompt_target_token_ids=[7, 8],
        templated_prompt="tpl",
        post_trunc_prompt="pt",
    )
    assert "repo_id" in ids_f and "target_token_seq_digest" in ids_f and "templated_prompt_digest" in ids_f
    seen_splits = {assign_component_split_v80(f"{i:064x}", _cfg()) for i in range(64)}
    assert seen_splits == {"cal", "val", "eval"}
    with pytest.raises(ValueError):
        partition_records_disjoint_v80([], _cfg())
    with pytest.raises(ValueError):
        partition_records_disjoint_v80([r_full], _cfg(), explicit_splits={})
    with pytest.raises(ValueError):
        partition_records_disjoint_v80([r_full], _cfg(), explicit_splits={"rf": "bad"})  # type: ignore[arg-type]

    texts, tids = _collect_external_eval_texts_v80(
        functional_tasks=[{"task_id": 1, "prompt": "p", "code": "def f(): pass", "test_list": ["assert True"]}],
        niah_probes=[{"prompt_text": "needle"}],
    )
    assert tids == ["1"] and len(texts) >= 3
    h_rows, d_ts = _extract_probe_token_rows_v80(
        {"prompt_ids": torch.tensor([1, 2, 3]), "input_ids": [[4, 5]], "token_ids": [6, 7]}, max_len=8
    )
    assert len(h_rows) == 3 and len(d_ts) == 0
    h_rows2, _ = _extract_probe_token_rows_v80({"prompt_ids": torch.tensor([[8, 9], [10, 11]])}, max_len=8)
    assert len(h_rows2) == 2

    # Fingerprints host/device parity & manifest tampering branches
    fp_h = _batch_row_fp_host_v80([1, 2])
    fp_g = _batch_row_fp_gpu_v80(b)
    assert tuple(fp_g[0].tolist()) == fp_h
    assert _tensor_rows_fp_gpu_v80(torch.tensor([1, 2, 3]), max_len=2).shape == (1, 4)
    assert _tensor_rows_fp_gpu_v80(torch.zeros((1, 2, 2), dtype=torch.int64)).shape == (1, 4)
    assert _tensor_rows_fp_gpu_v80(torch.tensor([1, 2]), valid_mask=torch.tensor([True, False])).shape == (1, 4)
    rids_e, fps_e = _collect_batches_fp_gpu_v80([], dev)
    assert rids_e == [] and fps_e.shape == (0, 4)
    assert bool(_fp_sets_disjoint_gpu_v80(fps_e, fp_g).item())

    # Manifest tampering rejection branches in _verify_split_manifest_integrity_v80
    recs = _build_synthetic_records_v80(n_cells=5, per_cell=6)
    exp_sp = {r.record_id: ("cal" if i % 6 < 4 else ("val" if i % 6 == 4 else "eval")) for i, r in enumerate(recs)}

    def _feat(sid, batch):
        ar = batch.input_ids.to(dtype=torch.float64).unsqueeze(-1) + 1.0
        return torch.sin(ar * torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)) * 0.2

    bundle = build_universal_calibration_v80(
        recs, tokenizer=tok, cfg=_cfg(), feature_provider=_feat, axes=_axes5(), explicit_splits=exp_sp
    )
    ok_h, ok_g = _verify_split_manifest_integrity_v80(bundle)
    assert ok_h and bool(ok_g.item())

    for bad_b in [
        dataclasses.replace(bundle, split_manifest="bad"),  # type: ignore[arg-type]
        dataclasses.replace(bundle, split_manifest={**bundle.split_manifest, "pairwise_disjoint": False}),
        dataclasses.replace(bundle, rollout_token_disjoint=False),
        dataclasses.replace(bundle, split_manifest={**bundle.split_manifest, "overlaps": {"x": 1}}),
        dataclasses.replace(bundle, split_manifest={**bundle.split_manifest, "manifest_sha256": "short"}),
        dataclasses.replace(bundle, provenance={**bundle.provenance, "split_manifest_sha256": "0" * 64}),
        dataclasses.replace(bundle, provenance={**bundle.provenance, "bundle_content_sha256": "0" * 64}),
        dataclasses.replace(bundle, split_manifest={**bundle.split_manifest, "components": {"c": "bad"}}),
        dataclasses.replace(bundle, split_manifest={**bundle.split_manifest, "components": {"c": [123]}}),
        dataclasses.replace(bundle, split_manifest={**bundle.split_manifest, "record_content_digests": {}}),
        dataclasses.replace(
            bundle,
            split_manifest={
                **bundle.split_manifest,
                "record_split": {k: "bad" for k in bundle.split_manifest["record_split"]},
            },
        ),
        dataclasses.replace(bundle, split_manifest={**bundle.split_manifest, "manifest_sha256": "a" * 64}),
        dataclasses.replace(
            bundle,
            split_manifest={
                **bundle.split_manifest,
                "batch_row_token_digests": {"cal": {}, "val": {}, "eval": {}, "ref": {}},
            },
        ),
        dataclasses.replace(bundle, ref_batches=()),
    ]:
        bh, _ = _verify_split_manifest_integrity_v80(bad_b)
        assert bh is False


def test_foundation_remaining_branches() -> None:
    dev = torch.device("cpu")

    # catalogue.py: empty axis/family/mode/regime, tool_interaction -> json, build_canonical_111_axes_v80 target_masses,
    # validate_axes_catalogue_v80 require_canonical_111 / non-spec / duplicate cell_id
    for bad_spec in [
        CalibrationAxisSpec(0, "", "f", "m", "short", 2, 10, 1.0, 2, True),
        CalibrationAxisSpec(0, "code", "", "m", "short", 2, 10, 1.0, 2, True),
        CalibrationAxisSpec(0, "code", "f", "", "short", 2, 10, 1.0, 2, True),
        CalibrationAxisSpec(0, "code", "f", "m", "", 2, 10, 1.0, 2, True),
    ]:
        with pytest.raises(ValueError):
            bad_spec.validate()
    assert (
        CalibrationAxisSpec(0, "chat_tool", "f", "tool_interaction", "short", 2, 10, 1.0, 2, True).canonical_domain
        == "json"
    )
    with pytest.raises(ValueError):
        build_canonical_111_axes_v80(target_masses=[1.0])
    with pytest.raises(ValueError):
        build_canonical_111_axes_v80(target_masses=[0.0] * 111)
    ax111_custom = build_canonical_111_axes_v80(target_masses=[1.0 / 111.0] * 111)
    assert len(ax111_custom) == 111
    with pytest.raises(ValueError):
        validate_axes_catalogue_v80(
            [CalibrationAxisSpec(0, "code", "f", "m", "short", 2, 10, 1.0, 2, True)], require_canonical_111=True
        )
    with pytest.raises(ValueError):
        validate_axes_catalogue_v80(["not_a_spec"])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        validate_axes_catalogue_v80(
            [
                CalibrationAxisSpec(0, "code", "f", "m", "short", 2, 10, 0.5, 2, True),
                CalibrationAxisSpec(0, "code", "f", "m", "short", 2, 10, 0.5, 2, True),
            ]
        )

    # types.py: spectral_rank_cap, empty hub_name, canonical hub dim mismatch, empty split_salt, tiny ledger cap
    c_rc = _cfg(spectral_rank_cap=2)
    assert c_rc.resolved_spectral_rank_cap() == 2
    c_rc.validate()
    for bad_kw in [
        dict(hub_name=""),
        dict(
            hub_name="hubQwen3508B", hidden_size=4, vocab_size=48, ops_length=0, device="cuda:0", self_test_only=False
        ),
        dict(split_salt=""),
        dict(matrix_ledger_cap_bytes=16),
    ]:
        with pytest.raises(ValueError):
            _cfg(**bad_kw).validate()
    with pytest.raises(ValueError):
        _cfg(max_selected_feature_rows=1, require_all_cells=True).validate(axes=_axes5())
    with pytest.raises(ValueError):
        _cfg(probability_floors=(0.01, 0.01)).validate(cluster_sizes=(10, 10, 10))

    # synthetic.py: vocab_size > base_toks, convert_ids_to_tokens, decode(skip_special_tokens=True)
    tok64 = _TinyDeterministicTokenizerV80(64)
    assert tok64.convert_ids_to_tokens(60) == "tok_60"
    assert tok64.decode([0, 1, 5], skip_special_tokens=True) != ""

    # packing.py: fallback encode without add_special_tokens, <2 tokens, n_tot<=max_seq_len, flattened & compact 2D
    class _NoKwTok:
        def encode(self, text: str):
            return [1, 2]

    assert _tokenize_text_strict_v80(_NoKwTok(), "hi", vocab_size=48, max_len=8) == [1, 2]

    class _NonListTok:
        def encode(self, text: str, add_special_tokens: bool = False):
            return "not_a_list"

    with pytest.raises(ValueError):
        _tokenize_text_strict_v80(_NonListTok(), "hi", vocab_size=48, max_len=8)

    r_single = CalibrationRecordV80("rs", "a", 0, "s0")
    with pytest.raises(ValueError):
        _pack_unpadded_doc_blocks_v80([r_single], {"rs": [1]}, max_seq_len=8, device=dev)
    in_s, doc_s = _pack_unpadded_doc_blocks_v80([r_single], {"rs": [1, 2, 3]}, max_seq_len=8, device=dev)
    assert in_s.shape == (1, 3) and doc_s.shape == (1, 3)

    r0 = CalibrationRecordV80("r0", "a b", 0, "s0")
    r1 = CalibrationRecordV80("r1", "c", 0, "s1")
    b = _pack_records_to_batch_v80([r0, r1], {"r0": [1, 2], "r1": [3]}, max_seq_len=4, device=dev)
    rows_flat, m_flat = _extract_feature_rows_v80(torch.ones((4, 4), dtype=torch.float64), b, 4, dev)
    assert rows_flat.shape == (4, 4) and int(m_flat.sum().item()) == 3
    rows_cmp, m_cmp = _extract_feature_rows_v80(torch.ones((3, 4), dtype=torch.float64), b, 4, dev)
    assert rows_cmp.shape == (4, 4) and float(rows_cmp[3].abs().sum().item()) == 0.0
    b_novc = dataclasses.replace(b, valid_token_count=None)
    rows_cmp2, _ = _extract_feature_rows_v80(torch.ones((3, 4), dtype=torch.float64), b_novc, 4, dev)
    assert rows_cmp2.shape == (4, 4)

    # splits.py: duplicate record_id, union-find ra < rb / ra > rb, FakeTensor device probe, external eval solution
    r_a = CalibrationRecordV80("z_rec", "alpha beta", 0, "s0", repo_id="shared_repo")
    r_b = CalibrationRecordV80("a_rec", "gamma delta", 0, "s1", repo_id="shared_repo")
    with pytest.raises(ValueError):
        partition_records_disjoint_v80([r_a, r_a], _cfg())
    part_ab = partition_records_disjoint_v80([r_a, r_b], _cfg())
    assert part_ab["record_split"]["z_rec"] == part_ab["record_split"]["a_rec"]
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        fake_t = torch.ones((1, 4), dtype=torch.int64, device="cuda:0")
        h_fk, d_fk = _extract_probe_token_rows_v80({"prompt_ids": fake_t}, max_len=8)
        assert len(h_fk) == 0 and len(d_fk) == 1

    # fingerprints.py: remaining tamper branches (split_manifest_sha256, key mismatch, bad fp_v, bundle_content_sha256,
    # overlapping cal/val, missing ref, wrong record_split, rollout_token_disjoint_ok=None)
    recs = _build_synthetic_records_v80(n_cells=5, per_cell=6)
    exp_sp = {r.record_id: ("cal" if i % 6 < 4 else ("val" if i % 6 == 4 else "eval")) for i, r in enumerate(recs)}
    tok = _TinyDeterministicTokenizerV80(48)

    def _feat(sid, batch):
        ar = batch.input_ids.to(dtype=torch.float64).unsqueeze(-1) + 1.0
        return torch.sin(ar * torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)) * 0.2

    bundle = build_universal_calibration_v80(
        recs, tokenizer=tok, cfg=_cfg(), feature_provider=_feat, axes=_axes5(), explicit_splits=exp_sp
    )
    ok_h0, ok_g0 = _verify_split_manifest_integrity_v80(dataclasses.replace(bundle, rollout_token_disjoint_ok=None))
    assert ok_h0 and bool(ok_g0.item())

    # Build valid recomputed split_manifest_sha256 with tampered record_split/bundle_content_sha256/fps
    sm = dict(bundle.split_manifest)
    fps = {k: dict(v) for k, v in sm["batch_row_fingerprints"].items()}
    first_cal = next(iter(fps["cal"]))
    # Key mismatch between digs and fps
    fps_miss = {**fps, "cal": {k: v for k, v in fps["cal"].items() if k != first_cal}}
    bh1, _ = _verify_split_manifest_integrity_v80(
        dataclasses.replace(bundle, split_manifest={**sm, "batch_row_fingerprints": fps_miss})
    )
    assert bh1 is False
    # Malformed fp_v length != 4
    fps_bad = {**fps, "cal": {**fps["cal"], first_cal: [1, 2]}}
    bh2, _ = _verify_split_manifest_integrity_v80(
        dataclasses.replace(bundle, split_manifest={**sm, "batch_row_fingerprints": fps_bad})
    )
    assert bh2 is False
    # Tampered bundle_content_sha256
    bh3, _ = _verify_split_manifest_integrity_v80(
        dataclasses.replace(
            bundle,
            split_manifest={**sm, "bundle_content_sha256": "b" * 64},
            provenance={**bundle.provenance, "bundle_content_sha256": "b" * 64},
        )
    )
    assert bh3 is False
    # Overlapping cal & val batches
    bh4, _ = _verify_split_manifest_integrity_v80(dataclasses.replace(bundle, val_batches=bundle.cal_batches))
    assert bh4 is False
    # Missing one cal batch so cal_rids != row_fps_man["cal"]
    first_dom = next(k for k, v in bundle.cal_batches.items() if v)
    bh5, _ = _verify_split_manifest_integrity_v80(
        dataclasses.replace(bundle, cal_batches={**bundle.cal_batches, first_dom: ()})
    )
    assert bh5 is False
