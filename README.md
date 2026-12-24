# Chord

> **Project Status: Paused.** Active development on Chord is paused after formal analysis and live GPU experiments established a fundamental obstruction in our core target: **zero-shot drop-in subquadratic attention via contiguous dyadic trees cannot guarantee dense parity on arbitrary pretrained models** without either reverting to a linear-scan token index (`O(T^2)` total) or replacing contiguous dyadic trees with non-contiguous semantic/ANN clustering. See [What Chord Achieved](#what-chord-achieved) and [Main Obstructions That Paused Progress](#main-obstructions-that-paused-progress) below.

**Chord (`v8.0`)** is an empirical-first, formally verified LLM architecture and GPU compiler research stack. It explores dyadic sparse attention, `<= 2`-launch cooperative CUDA/Triton megakernels, zero-backpropagation checkpoint transpilation, and **72 Lean 4.34.1 proof modules** (`20,780` declarations verified at `trustLevel = 0`) mechanically bridged to Python.

[Status & Obstructions](#what-chord-achieved) · [Architecture](docs/architecture.md) · [Benchmarks](benchmarks/README.md) · [Experiments](experiments/README.md) · [Formal Proofs (72 Modules)](docs/formal_proofs.md) · [Quickstart](#quickstart) · [Reproduce](scripts/reproduce/README.md) · [Standards](AGENTS.md) · [Archive](docs/historical_versions.md) · [License](LICENSE)

---

## What Chord Achieved

- **Machine-Checked Lean 4 Proof Stack (`72` Modules, `trustLevel = 0`):** `124,619` lines, `6,414` kernel theorems, and `20,780` verified declarations (`0` `sorry`/`admit`/`unsafe`), mechanically bridged to Python (`76/76` `.olean` hashes, `1,542` ledger assertions, `2,021` differential oracle cases) — proving both conditional transport bounds and sharp impossibility theorems ([docs/formal_proofs.md](docs/formal_proofs.md)).
- **`<= 2`-Launch Cooperative CUDAGraph Megakernels:** Full Transformer layer decode inside `2` CUDA launches/layer (`56`-node single-L4 `CUDAGraph`). At `b_open = 32`, achieved `1.033×` vs. Dense at `2K` and `1.51×` at `128K` on synthetic passkey sweeps (though raising `b_open = 128` for harder multi-regime retrieval slowed current sparse decode to `5.95–6.40 tok/s` vs. `14.80–15.84 tok/s` BF16 dense). Also built fast Triton CUDAGraph decode for `Qwen4-35B → 11.99B` (`33.7 tok/s` at `B=1`, `84.7 tok/s` at `B=4` — `29.0×`/`19.7×` over unfused PyTorch eager).
- **Zero-Shot FFN Compression & Reasoning Preservation (`Bit-Plane SwiGLU`, `W8 = 16·q_hi + q_lo`):** Zero-backprop, zero-calibration, zero-deleted-neuron split-INT8 FFN conversion (`0.0` reconstruction error, Triton dispatch with `0` PyTorch fallbacks): on `Qwen2.5-7B` FFN-only conversion, `KL = 0.0155` (`52.5×` lower than static pruning) matching/exceeding Dense on `MMLU`/`ARC-C` ([Exp 01](experiments/01_zeroshot_bitplane_swiglu_7b_kld.ipynb)); on `Qwen3.5-4B` (`n=100` GSM8K, `budget=2048`), converting all `32/32` FFNs delivered **`72.0%` strict (`94.7%` of Teacher, `14.4×` pruned Student), `100.0%` `excl_trunc` (`0` wrong), `98/100` exact Teacher `gold_in_trace`, and `0/100` loops at `-26.9%` resident VRAM** ([Exp 08](experiments/08_model_agnostic_reasoning_protection_m72.ipynb); FFN-only conversion keeping Teacher mixers/vocab — full composed transpilation with compressed mixers + vocab remains untested in one combined run).
- **Post-RoPE Anchor-Centered `INT8-KV`, OOC Streaming & Small-Scale Native `Clos-3`:** Exact softmax shift-invariant `k_kv_anchor` cut INT8 `k_scale` `3.15×` at `0` extra KV bytes (`13/15` vs. `12/15` BF16 at `8K` and `11/15` vs. `12/15` at `16K` on `Qwen2.5-7B-1M` constructed-prose prompts before `V`-centering); single-L4 streaming transpiled `105.8 GiB` `Qwen4-35B → 11.99B` in `70m` (`18.5 GiB` peak VRAM, `MMLU 48.5%`, `52.0%` with `#70` `1/margin²` weighting); and small-scale native from-scratch `Clos-3` beat matched dense baselines on `4/4` `lm-eval` tasks at `3.92×` fewer parameters ([docs/architecture.md](docs/architecture.md#two-path-architecture)).

## Main Obstructions That Paused Progress

1. **Contiguous-Time Dyadic Attention Cannot Guarantee Subquadratic Zero-Shot Parity on Pretrained Models (Primary Pause Reason):**
   - **Summary-Indistinguishability Obstruction:** Any contiguous page summary — mean (`bar_x`), coordinate min/max box, full second-order covariance, ball radius, or projected cross-moments — discards **joint tokenwise coordinate co-occurrence**. Using a parity sign-cube construction in the orthogonal complement of any fixed low-rank subspace, two pages can share identical summaries and dyadic merges while differing by an arbitrarily large softmax mass ratio (`exp(2a)/3 → ∞`), even with zero RoPE and exact arithmetic.
   - **Empirical Dilution & Envelope Slack Wall:** Proved in [`#71`](Chord/AnisotropicOutlierEnvelopeV80.lean) (`meanDilution71`, `barXFailureNecessity71`) and observed live on `Qwen2.5-7B-Instruct-1M` (`16K` constructed-prose multi-hop variable tracking): `1/|u|` mean dilution dropped `L27` retrieval heads to `~35%` recall while certified envelope slack grew from `17.3 nats` (`16`-tok leaves) to `40.1 nats` (`2,048`-tok cells).
   - **Subquadratic vs. Flat-Scan Impasse:** Rescuing zero-shot retrieval on pretrained models requires either (a) bypassing deep contiguous trees with a flat per-token sketch scan (asymptotically `O(T^2)` over a sequence, albeit with a small constant like DeepSeek-V3.2 DSA / ShadowKV) or (b) replacing contiguous dyadic trees with non-contiguous semantic clustering / LSH / ANN indexing (`RetroInfer` / `Multipole` / `MagicPIG`), departing from Chord's core contiguous dyadic subquadratic design.
   - **Resident `1M` Capacity Wall:** Even in INT8 (`28.9 GiB` KV alone at `1M`), full resident KV plus dyadic tree metadata (`~58.3 GiB` at `1M`) cannot fit on a single `24 GB` GPU without sharding or genuinely lossy KV compression.
2. **Zero-Shot Pretrained Transpilation Obstructions:**
   - **`Clos-3` Cross-Block Gauge Lock (`#62`):** Pretrained `RMSNorm`, `SiLU`, and tied embeddings lock the residual basis, blocking zero-shot weight porting into `Clos-3` projections (requiring from-scratch training or black-box distillation).
   - **`KL × Horizon` Reasoning Loop Cliff (`#70`, `#72`):** Static prose-calibrated pruning (`KL = 0.13–0.56`) destroys the `87.6%`-orthogonal reasoning subspace and triggers `70–98.5%` periodic loops on long free-generation / CoT tasks ([Exp 05](experiments/05_zero_shot_reasoning_attractor_observatory.ipynb), [Exp 06](experiments/06_margin_weighted_zeroshot_transpile.ipynb)); hardcoded single-band protection (`L24–L30`) was falsified by `-46.0 pp` against an iso-parameter mid-layer control (`L12–L18`, [Exp 07](experiments/07_band3_ffn_protection_reasoning_rescue.ipynb)), showing zero-shot compression must avoid permanent neuron amputation altogether.

---

## Top 10 Latest Headline Results

Every headline result is driven by a repeatable Google Colab notebook paired with archived strict RFC-8259 JSON evidence. Scope boundaries (synthetic vs. live benchmarks, FFN-only vs. full-model, ideal HBM traffic vs. wall-clock throughput) are noted inline and detailed in each notebook. See [benchmarks/README.md](benchmarks/README.md) and [experiments/README.md](experiments/README.md).

| # | Headline Result & Repeatable Notebook | Colab | Verified Outcome (`NVIDIA L4 24 GB`) |
|---:|---|---|---|
| 1 | [Phase 2B `<= 2`-Launch Megakernel Synthetic Passkey (`32K → 128K`, `#66` v2)](benchmarks/notebooks/01_phase2b_megakernel_32k_128k_m66.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/01_phase2b_megakernel_32k_128k_m66.ipynb) | **`11/15` vs. Exact `10/15`** on synthetic passkey (`b_open=32`), flat decode (`12.76 → 12.52 tok/s`), **`1.51×`** faster at `128K` (`21.1 GiB`) |
| 2 | [Phase 2A `2K → 32K` RULER Subset (`n = 100`, `#66`)](benchmarks/notebooks/02_phase2a_long_context_2k_32k_m66.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/02_phase2a_long_context_2k_32k_m66.ipynb) | **`42/100` vs. Dense `45/100` (`93.3%`)**, `NIAH 88%` vs. Dense `80%`, `-2.47 GiB` VRAM *(multi-hop `VT` degrades under wider spans)* |
| 3 | [Zero-Shot Bit-Plane SwiGLU FFN-Only (`W8 = 16·q_hi + q_lo`, `#65`)](experiments/01_zeroshot_bitplane_swiglu_7b_kld.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/experiments/01_zeroshot_bitplane_swiglu_7b_kld.ipynb) | **`KL = 0.0155` (`52.5×` lower)**, `0` calib/backprop, `2.30×` ideal MLP / `1.51×` ideal E2E HBM traffic, `MMLU 75.0%` & `ARC-C 53.6%` |
| 4 | [`Qwen2.5-7B` Short/Medium 6-Pillar Competency (`#61`/`#64`)](benchmarks/notebooks/03_qwen25_7b_short_medium_competency_m64.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/03_qwen25_7b_short_medium_competency_m64.ipynb) | **`98.82%` macro retention** across `MMLU`, `ARC-C` (`100.5%`, `1.07×`), `GSM8K`, `MATH-500`, `HumanEval`, `IFEval` |
| 5 | [`Qwen4-35B → 11.99B` Fast Triton CUDAGraph Decode (`#60`)](benchmarks/notebooks/04_qwen4_35b_to_12b_fast_triton_decode.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/04_qwen4_35b_to_12b_fast_triton_decode.ipynb) | **`33.7 tok/s` (`B=1`)** & **`84.7 tok/s` (`B=4`)** (`29.0×`/`19.7×` vs. unfused PyTorch eager), `100%` exact match, `44.3×` HBM reduction |
| 6 | [Single-L4 Out-of-Core Streaming `Qwen4-35B → 11.99B` (`#39`/`#60`/`#70`)](experiments/02_qwen4_35b_to_12b_ooc_streaming_transpile.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/experiments/02_qwen4_35b_to_12b_ooc_streaming_transpile.ipynb) | `105.8 GiB → 11.99B` in `70m` (`18.5 GiB` VRAM), `MMLU 48.5%` (`52.0%` with `#70` weighting), **free-gen collapses to `95.9%` loops** ([Exp 06](experiments/06_margin_weighted_zeroshot_transpile.ipynb)) |
| 7 | [All-Layer Bit-Plane SwiGLU Reasoning Protection (`#72`, FFN-Only `Qwen3.5-4B`)](experiments/08_model_agnostic_reasoning_protection_m72.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/experiments/08_model_agnostic_reasoning_protection_m72.ipynb) | **`72.0%` strict (`94.7%` T, `14.4×` S)**, **`100.0%` `excl_trunc` (`0` wrong)**, `98/100` gold, `0/100` loops, `-26.9%` VRAM (`32/32` FFNs; Teacher mixers/vocab) |
| 8 | [Zero-Shot Reasoning Observatory & `-46 pp` Band Falsification (`#70`/`#72`)](experiments/07_band3_ffn_protection_reasoning_rescue.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/experiments/07_band3_ffn_protection_reasoning_rescue.ipynb) | Stage 1–3 (`Swap_FFN 4%/-72pp`) + decisive **`-46.0 pp` falsification** (`Band3 L24–30 1.0%` vs. iso-param `L12–18 47.0%`, `7×` fewer loops) |
| 9 | [Phase 2B `2K`/`32K` Short-Context Decode Roofline (`b_open=32`, `#53`/`#64`)](benchmarks/notebooks/05_phase2b_2k_dense_parity_and_roofline.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/05_phase2b_2k_dense_parity_and_roofline.ipynb) | At `b_open=32`: **`1.033×`** vs. Dense at `2K` (`16.92 tok/s`) and **`1.113×`** at `32K` (`-2.49 GiB`); slower than Dense at `b_open=128` |
| 10 | [Fused `sm_89` Dyadic Flash `128K` Kernel Microbenchmark & `1M` MC Eval](benchmarks/notebooks/06_dyadic_flash_128k_and_persistent_o6_roofline.ipynb) | [Open](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/06_dyadic_flash_128k_and_persistent_o6_roofline.ipynb) | **`14.44×`** isolated `128K` forward kernel vs. FA2 (`176×` compression), single-launch `O6` (`2.21×`), `1M` single-task MC `55.9% vs. 56.4%` |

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
