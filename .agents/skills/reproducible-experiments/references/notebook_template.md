# Chord Reproducible Colab Notebook Template Reference

Use this exact nbformat v4 structure when authoring a notebook under
`experiments/` or `benchmarks/notebooks/`.

## Required Top-Level Notebook Metadata

```json
{
  "nbformat": 4,
  "nbformat_minor": 5,
  "metadata": {
    "colab": {
      "provenance": [],
      "gpuType": "L4",
      "machine_shape": "hm"
    },
    "accelerator": "GPU",
    "kernelspec": {
      "name": "python3",
      "display_name": "Python 3"
    },
    "language_info": {
      "name": "python",
      "version": "3.12"
    }
  },
  "cells": []
}
```

## Required Cell Sequence

1. **Cell 0 (Markdown — Title, Colab Badge & Metadata Table):**
   - `# <Clear Title>`
   - `[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Llaminar/chord/blob/main/<rel_path>.ipynb)`
   - Metadata table listing: `Category`, `Verified GPU`, `Peak VRAM`, `Wall-Clock`, `Lean Modules`, `Archived JSON`.
2. **Cell 1 (Markdown — `## 1. Hypothesis`):**
   - Falsifiable claim, pass/fail criteria, and theoretical grounding.
3. **Cell 2 (Markdown — `## 2. Protocol & Hardware Environment`):**
   - Model(s), dataset(s), baselines/controls, key hyperparameters, exact GPU
     requirement (`NVIDIA L4 24 GB, sm_89`), Colab runtime setup notes, and
     transparent scope boundary.
4. **Cell 3 (Code — `## 3. Executable Setup & Rerun` — Environment & Preflight):**
   - Sets `RUN_LIVE_GPU = False` (instant archived inspection mode on any
     machine) vs `True` (full live GPU rerun), clones `Llaminar/chord` when run
     standalone in Colab, installs editable package, exports
     `CUBLAS_EMULATE_DOUBLE_PRECISION=1` and `CUBLAS_EMULATION_STRATEGY=performant`
     **before** importing `torch`, and checks `nvidia-smi` / CUDA availability.
5. **Cell 4 (Code — Canonical Rerun Command):**
   - When `RUN_LIVE_GPU = True`, executes the exact in-tree `chord_v80` CLI
     entrypoint (`subprocess.run(..., check=True)`) writing a fresh JSON file;
     when `False`, points cleanly to the archived JSON in
     `benchmarks/v7_0_transport/`.
6. **Cell 5 (Markdown — `## 4. Results`):**
   - Concise Markdown table of the archived verified results (never conflating
     smoke tests with live checkpoint results).
7. **Cell 6 (Code — Strict RFC-8259 Verification & Metric Summary):**
   - Loads `RESULT_JSON_PATH`, asserts strict RFC-8259 parsing
     (`json.loads(..., parse_constant=...)`), prints key headline numbers and
     provenance fields, and optionally plots summary metrics.
8. **Cell 7 (Markdown — `## 5. Conclusion & Discussion`):**
   - Verdict on hypothesis, mechanistic discussion, honest failure modes /
     limitations, and next steps.

## Validation Command

```bash
python3 -B -Werror scripts/check_notebooks.py
```
