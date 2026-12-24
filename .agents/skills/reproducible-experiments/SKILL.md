---
name: reproducible-experiments
description: >-
  Standard operating procedure for making Chord experiments and benchmarks
  demonstrable, repeatable, and runnable in Google Colab. Activate whenever
  completing a live GPU experiment or benchmark, archiving empirical JSON
  artifacts, adding or updating Colab notebooks under experiments/ or
  benchmarks/notebooks/, or updating the Top 10 Latest Headline Results
  section in README.md.
---

# Reproducible Experiments & Benchmarks Process (Notebook-First Dogfooding)

**Mandatory Dogfooding Rule:** Every Chord experiment and benchmark MUST be
**driven directly by executing its Google Colab notebook** (`.ipynb`) checked
into the repository—NEVER run ad-hoc shell one-liners and write a notebook as an
afterthought. Author the notebook first, execute it on the target Colab GPU via
`scripts/run_colab_notebook.py <notebook.ipynb> --live-gpu`, archive its strict
RFC-8259 JSON output, record the observed results and conclusion in the notebook,
and re-verify offline with `--archived-only`.

Every major Chord experiment and benchmark MUST be demonstrable and repeatable
by an external user via its self-contained Google Colab notebook, paired with
its archived strict RFC-8259 JSON evidence.

## Folder Taxonomy

Place every notebook in the matching folder based on its primary purpose:

- **`experiments/`** — Hypothesis-driven scientific investigations, mechanistic
  observatories, ablations, scaling/failure-mode discoveries, and end-to-end
  transpilation studies (e.g., zero-shot KLD waterfalls, Bit-Plane SwiGLU,
  out-of-core 35B→12B transpilation, reasoning-trace observatories).
- **`benchmarks/notebooks/`** — Standardized performance, accuracy, roofline,
  and competency benchmark suites against explicit baselines (e.g., Phase 2A/2B
  long-context retrieval, 6-pillar competency suites, fast Triton CUDAGraph
  decode throughput, Dyadic Flash / O6 kernel rooflines).
- **`benchmarks/v7_0_transport/`** — Canonical strict RFC-8259 archived JSON
  artifacts (`allow_nan=False`, full `run_provenance.py` metadata) referenced by
  the notebooks.

## Mandatory 5-Section Colab Notebook Contract

Every `.ipynb` under `experiments/` or `benchmarks/notebooks/` MUST be valid
nbformat v4 JSON (strict RFC-8259, zero `NaN`/`Infinity`) and include:

1. **Header & Open-in-Colab Badge (Markdown):**
   - Direct Colab launch badge:
     `[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Llaminar/chord/blob/main/<rel_path>.ipynb)`
   - Compact metadata table: Category (`Experiment` / `Benchmark`), **Target GPU**
     (e.g., `NVIDIA L4 24 GB (sm_89)`), Expected Runtime & Peak VRAM, Related
     Lean 4 Module(s)/Theorems, and Archived JSON Artifact link(s).
2. **## 1. Hypothesis** (Markdown):
   - Falsifiable claim, concrete success criteria, and theoretical grounding
     (citing exact Lean 4 module(s) & theorem(s) when applicable).
3. **## 2. Protocol & Hardware Environment** (Markdown):
   - Exact pretrained model checkpoint(s), dataset(s), sample counts, baselines
     / controls, and key hyperparameters.
   - **Explicit GPU specification** where the archived result was measured
     (GPU model, VRAM, architecture `sm_xx`, Colab Runtime instructions:
     *Runtime → Change runtime type → L4 GPU*), plus mandatory Ozaki FP64 TC
     env vars (`CUBLAS_EMULATE_DOUBLE_PRECISION=1`,
     `CUBLAS_EMULATION_STRATEGY=performant`).
   - Honest scope boundary (explicitly distinguishing full live GPU runs from
     optional quick `--smoke` checks).
4. **## 3. Executable Setup & Rerun** (Code cells):
   - **Cell 1 (Preflight & Install):** Prints GPU info (`nvidia-smi` / `torch.cuda.get_device_name`),
     clones `https://github.com/Llaminar/chord.git` (if not already in repo),
     installs editable package & dependencies, exports Ozaki FP64 env vars
     **before** importing `torch`, and exposes a clear `RUN_LIVE_GPU` toggle
     (default `True` for real rerun, or `False` to inspect archived results
     instantly on CPU without a GPU).
   - **Cell 2 (Rerun Experiment / Benchmark):** Invokes the canonical in-tree
     `chord_v80` CLI/module entrypoint (never copy-pasting throwaway fork code
     into the notebook) and writes a fresh strict RFC-8259 JSON output.
5. **## 4. Results** (Markdown + Code cell):
   - **Archived Reference Table** (Markdown) showing the verified headline
     numbers from the archived JSON artifact(s) with exact hardware & dates.
   - **Verification & Visualization Code Cell:** Loads either the freshly
     generated JSON or the archived JSON in `benchmarks/v7_0_transport/`,
     validates strict RFC-8259 (`allow_nan=False`) and provenance fields,
     prints key metrics, and renders clean summary tables/charts.
6. **## 5. Conclusion & Discussion** (Markdown):
   - Direct verdict on the hypothesis (supported / partially supported /
     falsified), mechanistic takeaways, honest limitations / failure modes,
     and follow-up links.

See [notebook_template.md](./references/notebook_template.md) for the exact
skeleton and `metadata.colab` block.

## Mandatory Step-by-Step Dogfooding Workflow

For EVERY new live GPU experiment or benchmark:

1. **Author the Colab Notebook FIRST (Before Launching GPU Compute):** Create
   (or update) the `.ipynb` under `experiments/` or `benchmarks/notebooks/`
   following the 5-section contract above (Hypothesis, Protocol & Target GPU,
   Executable Setup & Rerun cells supporting `RUN_LIVE_GPU = False` / `True`
   and `CHORD_RUN_LIVE_GPU`, Results verification cell, and initial
   Conclusion & Discussion section). Never embed raw secrets, tokens, or
   multi-megabyte base64 blobs.
2. **Pre-Flight Validate Before GPU Launch:**
   ```bash
   python3 -B -Werror scripts/check_notebooks.py <notebook.ipynb>
   ```
3. **Dogfood-Drive the Live GPU Run Through the Notebook Itself:** On the
   target Colab GPU runtime (with Ozaki FP64 env vars exported before `torch`),
   execute the notebook directly to drive the experiment or benchmark:
   ```bash
   python3 -B scripts/run_colab_notebook.py <notebook.ipynb> --live-gpu
   ```
   If anything fails in setup, paths, flags, or verification, fix the notebook
   and re-run through the notebook—never bypass it with an ad-hoc script.
4. **Archive Strict RFC-8259 JSON & Record Final Results:** Validate the live
   JSON via strict RFC-8259 (`allow_nan=False`) and `validate_run_provenance_v80`,
   save it under `benchmarks/v7_0_transport/`, update Section 4 (Results table)
   and Section 5 (Conclusion & Discussion) in the notebook with the verified
   numbers, and confirm offline archived verification passes:
   ```bash
   python3 -B -Werror scripts/check_notebooks.py <notebook.ipynb>
   python3 -B scripts/run_colab_notebook.py <notebook.ipynb> --archived-only
   python3 -B -Werror scripts/check_readme_markdown.py README.md AGENTS.md experiments/README.md benchmarks/README.md docs/formal_proofs.md docs/historical_versions.md scripts/reproduce/README.md
   ```
5. **Update Folder Indexes & `README.md` Top 10 Latest Headline Results:**
   - Add an entry to [experiments/README.md](../../../experiments/README.md)
     or [benchmarks/README.md](../../../benchmarks/README.md) with the Open-in-Colab
     badge, GPU requirement, headline metric, and archived JSON link.
   - Keep the **Top 10 Latest Headline Results** section in [README.md](../../../README.md)
     capped at the **10 most impactful latest results**, each linking directly
     to its dogfooded Colab notebook (`experiments/` or `benchmarks/notebooks/`),
     its Open-in-Colab launch button, its target GPU, and its verified archived
     JSON artifact. Rotate older entries into `experiments/README.md` or
     `benchmarks/README.md` so the full archive stays preserved while `README.md`
     stays crisp and scannable.
