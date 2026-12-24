# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Unit tests for ``scripts/check_notebooks.py`` and the reproducible Colab notebook suite."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts import check_notebooks, run_colab_notebook

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_valid_nb(rel_posix: str, link_rel: str) -> dict[str, object]:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "L4"},
            "accelerator": "GPU",
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Demo Notebook\n",
                    f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
                    f"(https://colab.research.google.com/github/Llaminar/chord/blob/main/{rel_posix})\n",
                    f"Artifact: [data.json]({link_rel})\n",
                ],
            },
            {"cell_type": "markdown", "metadata": {}, "source": ["## 1. Hypothesis\n", "Chord matches Dense.\n"]},
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 2. Protocol & Hardware Environment\n", "Run on NVIDIA L4 24 GB (sm_89).\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": ["!nvidia-smi\n", "RUN_LIVE_GPU = False\n"],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 4. Results\n", "| Metric | Value |\n|---|---:|\n| Acc | 100% |\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": ["print('verified')\n"],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 5. Conclusion & Discussion\n", "Hypothesis confirmed.\n"],
            },
        ],
    }


def test_check_notebooks_pass_and_fail_closed_cases(tmp_path: Path) -> None:
    (tmp_path / "experiments").mkdir()
    (tmp_path / "benchmarks" / "v7_0_transport").mkdir(parents=True)
    (tmp_path / "benchmarks" / "v7_0_transport" / "data.json").write_text('{"ok": true}\n', encoding="utf-8")

    rel = "experiments/demo.ipynb"
    nb_path = tmp_path / rel
    nb_path.write_text(json.dumps(_make_valid_nb(rel, "../benchmarks/v7_0_transport/data.json")), encoding="utf-8")

    res_ok = check_notebooks.check_all_notebooks(repo_root=tmp_path)
    assert res_ok["passed"] is True
    assert res_ok["notebooks_checked"] == 1

    # Broken local link, missing Conclusion & Discussion, and syntax error all fail closed
    bad_nb = _make_valid_nb(rel, "../benchmarks/v7_0_transport/missing.json")
    bad_cells = list(bad_nb["cells"])  # type: ignore[arg-type]
    bad_cells[-1] = {"cell_type": "markdown", "metadata": {}, "source": ["## 5. Notes\n"]}
    bad_cells[3] = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": ["def broken(:\n"],
    }
    bad_nb["cells"] = bad_cells
    nb_path.write_text(json.dumps(bad_nb), encoding="utf-8")

    errs = check_notebooks.validate_notebook(nb_path, repo_root=tmp_path)
    assert any("broken local link" in e for e in errs)
    assert any("Conclusion & Discussion" in e for e in errs)
    assert any("syntax error" in e for e in errs)


def test_live_repo_skill_and_colab_notebooks_pass() -> None:
    skill_path = REPO_ROOT / ".agents" / "skills" / "reproducible-experiments" / "SKILL.md"
    assert skill_path.is_file()
    skill_text = skill_path.read_text(encoding="utf-8")
    assert "name: reproducible-experiments" in skill_text

    agents_text = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert ".agents/skills/reproducible-experiments/SKILL.md" in agents_text
    assert "scripts/run_colab_notebook.py" in agents_text

    proc = subprocess.run(
        [sys.executable, "-B", "-Werror", str(REPO_ROOT / "scripts" / "check_notebooks.py")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASSED" in proc.stdout


def test_run_colab_notebook_dogfood_runner_live_toggle_and_archived(tmp_path: Path) -> None:
    """Verify `scripts/run_colab_notebook.py` rewrites `RUN_LIVE_GPU`, handles errors, & executes notebooks."""
    out_marker = tmp_path / "marker.txt"
    nb_path = tmp_path / "dogfood_demo.ipynb"
    nb_payload = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"colab": {"gpuType": "L4"}},
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os\n",
                    "from pathlib import Path\n",
                    "RUN_LIVE_GPU = False\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    f"Path({str(out_marker)!r}).write_text(f'{{RUN_LIVE_GPU}}|{{os.environ[\"CHORD_RUN_LIVE_GPU\"]}}')\n",
                ],
            },
        ],
    }
    nb_path.write_text(json.dumps(nb_payload), encoding="utf-8")

    # --archived-only forces RUN_LIVE_GPU=False & CHORD_RUN_LIVE_GPU=0
    assert run_colab_notebook.main([str(nb_path), "--archived-only"]) == 0
    assert out_marker.read_text(encoding="utf-8") == "False|0"

    # --live-gpu forces RUN_LIVE_GPU=True & CHORD_RUN_LIVE_GPU=1
    assert run_colab_notebook.main([str(nb_path), "--live-gpu"]) == 0
    assert out_marker.read_text(encoding="utf-8") == "True|1"

    # Failing cell returns non-zero cleanly
    bad_nb = tmp_path / "boom.ipynb"
    bad_nb.write_text(
        json.dumps(
            {
                "nbformat": 4,
                "nbformat_minor": 5,
                "metadata": {},
                "cells": [{"cell_type": "code", "source": ["raise RuntimeError('cell_boom')\n"]}],
            }
        ),
        encoding="utf-8",
    )
    assert run_colab_notebook.main([str(bad_nb), "--archived-only"]) == 1

    # Dogfood-execute EVERY checked-in notebook in --archived-only mode!
    notebooks = check_notebooks.discover_notebooks(repo_root=REPO_ROOT)
    assert len(notebooks) >= 10
    for nb in notebooks:
        res = run_colab_notebook.execute_notebook(nb, live_gpu=False)
        assert res["passed"] is True and res["code_cells_executed"] >= 2
