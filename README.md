# Chord

**Chord (`v8.0`)** is an empirical-first, formally verified LLM architecture and GPU compiler stack. It combines model-agnostic `0 → 1M+` sparse attention, `<= 2`-launch cooperative CUDA/Triton megakernels, zero-backpropagation checkpoint transpilation, and **72 Lean 4.34.1 proof modules** (`20,780` declarations verified at `trustLevel = 0`) mechanically bridged to Python.

[Architecture](docs/architecture.md) · [Benchmarks](benchmarks/README.md) · [Experiments](experiments/README.md) · [Formal Proofs (72 Modules)](docs/formal_proofs.md) · [Quickstart](#quickstart) · [Reproduce](scripts/reproduce/README.md) · [Standards](AGENTS.md) · [Archive](docs/historical_versions.md) · [License](LICENSE)

---

## Core Design

- **Universal `0 → 1M+` Sparse Attention & `<= 2`-Launch Megakernels:** Certified dyadic attention and cooperative `CUDAGraph` megakernels deliver flat `O(1)` decode throughput from `2K` to `128K+` with zero hardcoded model constants and zero short-context penalty ([docs/architecture.md](docs/architecture.md)).
- **Two-Path Architecture (`Clos-3` Native vs. Basis-Preserving Transpilation):** Native from-scratch Chord models use structured `Clos-3` projections for `4×–21.3×` higher parameter efficiency than dense Transformers, while pretrained weight transpilation stays strictly basis-preserving (`GDN + Dyadic Attention + MoE + Bit-Plane W8 + Tiered N-Gram + AdamW-free O6`) ([Two-Path Architecture](docs/architecture.md#two-path-architecture)).
- **Formally Verified End-to-End:** All `72` Lean 4 modules (`6,414` kernel theorems, `0` `sorry`/`admit`/`unsafe`) are verified at `trustLevel = 0` and checked mechanically against Python ledgers and `chord_oracle` in CI ([docs/formal_proofs.md](docs/formal_proofs.md)).

---

## Top 10 Latest Headline Results

Every headline result is driven by a repeatable Google Colab notebook paired with archived strict RFC-8259 JSON evidence. See [benchmarks/README.md](benchmarks/README.md) for full hardware tables and [experiments/README.md](experiments/README.md) for research observatories.

| # | Headline Result & Repeatable Notebook | Colab | Verified Outcome (`NVIDIA L4 24 GB`) |
|---:|---|---|---|
| 1 | [Phase 2B `<= 2`-Launch Megakernel (`32K → 128K`, `#66` v2)](benchmarks/notebooks/01_phase2b_megakernel_32k_128k_m66.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/01_phase2b_megakernel_32k_128k_m66.ipynb) | **`11/15` vs Exact `10/15` (`110%`)**, flat `O(1)` decode (`12.76 → 12.52 tok/s`), **`1.51×`** faster at `128K` (`21.1 GiB`) |
| 2 | [Phase 2A Universal Horizon `2K → 32K` RULER (`n = 100`, `#66`)](benchmarks/notebooks/02_phase2a_long_context_2k_32k_m66.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/02_phase2a_long_context_2k_32k_m66.ipynb) | **`42/100` (`93.3%` of Dense)**, **`NIAH 88%` vs Dense `80%`**, beats Dense at `16K` (`140%`) & `32K` (`114%`), `-2.47 GiB` VRAM |
| 3 | [Zero-Shot Bit-Plane SwiGLU (`W8 = 16·q_hi + q_lo`, `#65`)](experiments/01_zeroshot_bitplane_swiglu_7b_kld.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/experiments/01_zeroshot_bitplane_swiglu_7b_kld.ipynb) | **`KL = 0.0155` (`52.5×` lower)**, `0` calib/backprop, **`2.30×` MLP / `1.51×` E2E**, `MMLU 75.0%` & `ARC-C 53.6%` beat Dense |
| 4 | [`Qwen2.5-7B` 6-Pillar Competency Suite (`#61`/`#64`)](benchmarks/notebooks/03_qwen25_7b_short_medium_competency_m64.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/03_qwen25_7b_short_medium_competency_m64.ipynb) | **`98.82%` macro retention** across `MMLU`, `ARC-C` (`100.5%`, `1.07×` faster), `GSM8K`, `MATH-500`, `HumanEval`, `IFEval` |
| 5 | [`Qwen4-35B → 11.99B` Fast Triton CUDAGraph Decode (`#60`)](benchmarks/notebooks/04_qwen4_35b_to_12b_fast_triton_decode.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/04_qwen4_35b_to_12b_fast_triton_decode.ipynb) | **`33.7 tok/s` (`29.0×`, `B=1`)** & **`84.7 tok/s` (`19.7×`, `B=4`)**, `100%` exact match, `44.3×` HBM reduction |
| 6 | [Single-L4 Out-of-Core Streaming `Qwen4-35B → 11.99B` (`#39`/`#60`)](experiments/02_qwen4_35b_to_12b_ooc_streaming_transpile.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/experiments/02_qwen4_35b_to_12b_ooc_streaming_transpile.ipynb) | `105.8 GiB → 11.99B` in **`70m`** at `18.5 GiB` VRAM (`0` OOMs), `eval_kl = 0.43–0.45`, zero-pretrain `MMLU 48.5%` |
| 7 | [All-Layer Bit-Plane SwiGLU Reasoning Protection (`#72`, `Qwen3.5-4B`)](experiments/08_model_agnostic_reasoning_protection_m72.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/experiments/08_model_agnostic_reasoning_protection_m72.ipynb) | **`72.0%` strict (`94.7%` T, `14.4×` S)**, **`100.0%` `excl_trunc` (`0` wrong)**, **`98/100` gold**, **`0/100` loops**, `-26.9%` VRAM (`0` cal/backprop) |
| 8 | [Zero-Shot Reasoning Observatory & `-46 pp` Band Falsification (`#70`/`#72`)](experiments/07_band3_ffn_protection_reasoning_rescue.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/experiments/07_band3_ffn_protection_reasoning_rescue.ipynb) | Stage 1–3 (`Swap_FFN 4%/-72pp`) + decisive **`-46.0 pp` falsification** (`Band3 L24–30 1.0%` vs iso-param `L12–18 47.0%`, `7×` fewer loops) |
| 9 | [Phase 2B Short-Context `2K` Parity & L4 Roofline (`#53`/`#64`)](benchmarks/notebooks/05_phase2b_2k_dense_parity_and_roofline.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/05_phase2b_2k_dense_parity_and_roofline.ipynb) | Zero short-context penalty: **`1.033×`** faster than Dense at `2K` (`16.92 tok/s`) and **`1.113×`** at `32K` (`-2.49 GiB`) |
| 10 | [Fused `sm_89` Dyadic Flash `128K`, Persistent `O6` & `1M` Eval](benchmarks/notebooks/06_dyadic_flash_128k_and_persistent_o6_roofline.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/06_dyadic_flash_128k_and_persistent_o6_roofline.ipynb) | **`14.44×` `128K` forward kernel speedup** vs FA2 (`176×` compression), single-launch `O6` (`2.21×`), `1M` MC `55.9% vs 56.4%` |

- **All Benchmarks & Detailed Tables:** [benchmarks/README.md](benchmarks/README.md)
- **All Research Experiments:** [experiments/README.md](experiments/README.md)
- **Formal Proofs (`72` Modules):** [docs/formal_proofs.md](docs/formal_proofs.md)

---

## Quickstart

```bash
# 1. Install editable library + dev tools
python3 -m pip install -e ".[dev]"

# 2. Verify Lean 4 (72 modules, trust=0) & Mechanical Bridge
lake build --wfail && lake test
python3 -B -O -Werror scripts/check_lean_python_bridge.py --require-lean --verify-exe-binaries

# 3. Verify Python lint, >= 90% line & branch coverage, and Colab notebooks
ruff check src tests scripts
python3 -B -Werror scripts/check_coverage_gate.py --quiet-pytest
python3 -B -Werror scripts/check_notebooks.py

# 4. Run any Colab notebook offline (archived check) or live on GPU
python3 -B scripts/run_colab_notebook.py benchmarks/notebooks/01_phase2b_megakernel_32k_128k_m66.ipynb --archived-only
```

See [scripts/reproduce/README.md](scripts/reproduce/README.md) and [AGENTS.md](AGENTS.md) for full CI, GPU/Ozaki FP64, and notebook-dogfooding workflows.

---

## Repository Structure & License

```text
src/chord_v80/            Modular v8.0 Python/CUDA/Triton library (package map in docs/architecture.md)
Chord/ & Chord.lean       72 verified Lean 4.34.1 proof modules (index in docs/formal_proofs.md)
benchmarks/               Repeatable Colab benchmark notebooks (notebooks/) & archived JSONs (v7_0_transport/)
experiments/              Repeatable Colab research experiment notebooks
tests/                    Pytest suite (>= 90% line & branch coverage per file)
scripts/                  Lean audit/export/oracle, Mechanical Bridge, and CI/notebook validators
docs/                     Architecture overview, formal proof index, and historical archive (<= v7.2)
.agents/skills/           Workspace skills (reproducible-experiments/SKILL.md)
```

Copyright (c) 2026 David Sanftenberg. All rights reserved. Released under **GNU AGPL-3.0-or-later**. See [LICENSE](LICENSE).
