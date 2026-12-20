# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Baseline pytest wrapper for the 80-test calibration self-test & smoke runner."""

from __future__ import annotations

from pathlib import Path

from tests._calibration_selftest import run_self_test

from chord_v80.calibration.synthetic import _run_smoke


def test_calibration_full_selftest(tmp_path: Path) -> None:
    out_json = tmp_path / "selftest.json"
    rep = run_self_test(device="cpu", seed=42, output_json=str(out_json))
    assert rep["status"] == "PASS"
    assert rep["tests_passed"] == 80
    assert rep["fake_cuda_purity_traps"] == 0
    assert out_json.is_file()


def test_calibration_smoke(tmp_path: Path) -> None:
    out_json = tmp_path / "smoke.json"
    rep = _run_smoke(device="cpu", seed=42, output_json=str(out_json))
    assert rep["coverage_ok"] is True
    assert rep["uncovered_obligations"] == []
    assert out_json.is_file()
