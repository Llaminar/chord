# Chord Reproducible Benchmarks (`benchmarks/`)

Self-contained Google Colab notebooks under [benchmarks/notebooks/](notebooks/) for Chord's standardized performance, competency, long-context retrieval, and hardware roofline benchmarks—paired directly with archived strict RFC-8259 JSON artifacts in [benchmarks/v7_0_transport/](v7_0_transport/).

Every notebook follows the mandatory 5-section contract in [.agents/skills/reproducible-experiments/SKILL.md](../.agents/skills/reproducible-experiments/SKILL.md) (**Hypothesis**, **Protocol & Hardware Environment**, **Executable Setup & Rerun**, **Results**, and **Conclusion & Discussion**), is validated by [scripts/check_notebooks.py](../scripts/check_notebooks.py), and drives live GPU execution directly via [scripts/run_colab_notebook.py](../scripts/run_colab_notebook.py).

Set `RUN_LIVE_GPU = False` (default) to verify archived strict RFC-8259 JSON results immediately on any machine, or run `--live-gpu` on the documented Colab GPU runtime to reproduce end-to-end.

---

## Benchmark Notebooks (`benchmarks/notebooks/`)

| Benchmark | Colab | Verified GPU | Lean Modules | Headline Observed Result | Archived JSON |
|---|---|---|---|---|---|
| [01 — Phase 2B `<= 2`-Launch Megakernel (`32K → 128K`, Module `#66` v2)](notebooks/01_phase2b_megakernel_32k_128k_m66.ipynb) | [Open in Colab](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/01_phase2b_megakernel_32k_128k_m66.ipynb) | NVIDIA L4 24 GB (`sm_89`) | [`#66`](../Chord/HorizonParityAndEnvelopeCertV80.lean) | `11/15` vs Exact `10/15` (`110%`), `32K 5/5 (100%)`, `64K 4/5` (`1.141×`), `128K YaRN 4.0 2/5` (`1.512×`, `21.08 GiB`), flat `O(1)` decode (`12.76 → 12.52 tok/s`), `56` CUDAGraph nodes | [32K](v7_0_transport/l4_v80_phase2b_m66v2_sweep_32k_5depth.json), [64K](v7_0_transport/l4_v80_phase2b_m66v2_sweep_64k_5depth.json), [128K](v7_0_transport/l4_v80_phase2b_m66v2_sweep_128k_yarn4_5depth.json) |
| [02 — Phase 2A Universal Horizon `2K → 32K` RULER Suite (`n = 100`, Module `#66`)](notebooks/02_phase2a_long_context_2k_32k_m66.ipynb) | [Open in Colab](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/02_phase2a_long_context_2k_32k_m66.ipynb) | NVIDIA L4 24 GB (`sm_89`) | [`#66`](../Chord/HorizonParityAndEnvelopeCertV80.lean) | All-time record `42/100` (`93.3%` of Dense), `NIAH 22/25 (88% vs Dense 80% = 110%)`, beats Dense at `16K` (`140%`) and `32K` (`114%`), `+2.47 GiB` VRAM saved, `0` alerts | [Shard A](v7_0_transport/l4_v80_qwen25_7b_p1_m66_shardA_2k_4k_8k.json), [Shard B](v7_0_transport/l4_v80_qwen25_7b_p1_m66_shardB_16k_32k.json) |
| [03 — `Qwen2.5-7B` 6-Pillar Competency Suite (`MMLU`, `ARC-C`, `GSM8K`, `MATH-500`, `HumanEval`, `IFEval`)](notebooks/03_qwen25_7b_short_medium_competency_m64.ipynb) | [Open in Colab](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/03_qwen25_7b_short_medium_competency_m64.ipynb) | NVIDIA L4 24 GB (`sm_89`) | [`#61`](../Chord/AttentionAccuracyAndScalingLawV80.lean), [`#64`](../Chord/RoPEEnvelopeAndTiltGainCertV80.lean) | `98.82%` macro retention across all 6 benchmarks (`MMLU 99.7%`, `ARC-C 100.5%` & `1.074×` faster, `GSM8K 99.4%`, `MATH-500 98.8%`, `HumanEval 98.0%`, `IFEval 99.3%` inst), `0` regressions | [MMLU](v7_0_transport/l4_v80_qwen25_7b_p1_m64_mmlu400.json), [ARC-C](v7_0_transport/l4_v80_qwen25_7b_p1_m64_arc_challenge.json), [GSM8K](v7_0_transport/l4_v80_qwen25_7b_p1_m64_gsm8k.json), [MATH-500](v7_0_transport/l4_v80_qwen25_7b_p1_m64_math500_full.json), [HumanEval](v7_0_transport/l4_v80_qwen25_7b_p1_m64_humaneval.json), [IFEval](v7_0_transport/l4_v80_qwen25_7b_p1_m64_ifeval.json) |
| [04 — `Qwen4-35B → 11.99B` Real-Checkpoint Fast Triton CUDAGraph Decode](notebooks/04_qwen4_35b_to_12b_fast_triton_decode.ipynb) | [Open in Colab](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/04_qwen4_35b_to_12b_fast_triton_decode.ipynb) | NVIDIA L4 24 GB (`sm_89`) | [`#60`](../Chord/Qwen4MoE35BTo12BTransportV80.lean) | `B=1 33.67 tok/s` (`28.95×`) and `B=4 84.74 tok/s` (`19.65×`), `100.0%` exact token match, `KL = 0.0056 / 0.0064`, `44.27×` HBM reduction, `7/7` Triton kernels PASS | [Fast Decode JSON](v7_0_transport/l4_v80_qwen4_35b_step2_v5_fast_decode_live.json) |
| [05 — Phase 2B Short-Context `2K` Parity & Ada L4 DRAM Roofline](notebooks/05_phase2b_2k_dense_parity_and_roofline.ipynb) | [Open in Colab](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/05_phase2b_2k_dense_parity_and_roofline.ipynb) | NVIDIA L4 24 GB (`sm_89`) | [`#53`](../Chord/HadamardQuantAndResidentMegakernelV80.lean), [`#64`](../Chord/RoPEEnvelopeAndTiltGainCertV80.lean) | Zero short-context penalty: `16.92 vs 16.37 tok/s` (`1.033×`) at `2K`, `13.65 vs 12.27 tok/s` (`1.113×`, `-2.49 GiB`) at `32K`, `15.98×` moment compression | [2K JSON](v7_0_transport/l4_v80_phase2b_qwen25_7b_live_2k.json), [32K JSON](v7_0_transport/l4_v80_phase2b_m64_live_32k_int8.json) |
| [06 — Fused `sm_89` Dyadic Flash `128K`, Persistent `O6` Roofline & `1M`-Token Eval](notebooks/06_dyadic_flash_128k_and_persistent_o6_roofline.ipynb) | [Open in Colab](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/06_dyadic_flash_128k_and_persistent_o6_roofline.ipynb) | NVIDIA L4 24 GB (`sm_89`) | [`#20`](../Chord/ATGVisionAndUnifiedOptV67.lean), [`#23`](../Chord/RecallVocabAndDyadic.lean), [`#24`](../Chord/GroupedPagedOptimalityV73.lean) | `14.44×` `128K` forward kernel speedup vs FA2 (`176.2×` cache compression, `0` memcheck/spill), single-launch `O6` (`2.21×`, `0.0` loss diff), `1M`-token `55.9%` vs `56.4%` MC (`98.3%` retained) | [Dyadic Flash](v7_0_transport/l4_v73_dyadic_flash_vs_fa2_roofline.json), [O6 Roofline](v7_0_transport/l4_v73_persistent_o6_roofline_v2.json), [1M Eval](v7_0_transport/l4_v73_1m_multidomain_niah_downstream_eval.json) |
| [07 — `Qwen2.5-7B-Instruct-1M` 5-Regime Real-Prose Retrieval Observatory (`#67`/`#68`/`#69` UCB-KKT)](notebooks/07_qwen25_7b_1m_retrieval_observatory_m67_m68.ipynb) | [Open in Colab](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/notebooks/07_qwen25_7b_1m_retrieval_observatory_m67_m68.ipynb) | NVIDIA L4 24 GB (`sm_89`) | [`#67`](../Chord/RoPEPhaseInvariantRetrievalV80.lean), [`#68`](../Chord/RetrievalBudgetAndTailCertV80.lean), [`#69`](../Chord/UniversalHubCalibrationV80.lean) | Dogfood driver for `exact_bf16` vs `#66` vs `#67/#68` vs `#69` UCB-KKT vs `exact_int8_kv` across 5 real-prose regimes (`8K → 128K`) *(live L4 sweep queued; `4/4` CUDA self-test PASS)* | [Self-Test](v7_0_transport/l4_v80_phase2b_m66v2_selftest.json) |

---

## Detailed L4 Empirical Tables (`NVIDIA L4`, `sm_89`)

### 1. Phase 2B `<= 2`-Launch Cooperative Megakernel (`Qwen/Qwen2.5-7B-Instruct` BF16, Single `24 GB` L4)

Strictly `2` launches/layer for prefill and decode (`56` CUDAGraph nodes, `0` FP64 SASS, `0/0/0` spills), maintaining flat `O(1)` decode across a `4×` context increase (`32K → 128K`) where Dense attention OOMs:

| Context | Mode | Phase 2B Decode | Dense / Exact Control | Speedup | Peak VRAM (Save) | Live Recall & Artifact |
|---:|---|---:|---:|---:|---:|---|
| **`2K`** | BF16 (`t_cross=4096`) | **`16.92 tok/s`** | `16.37 tok/s` (Dense) | **`1.033×`** | `15.64 GiB` | Exact `748291` ([2K JSON](v7_0_transport/l4_v80_phase2b_qwen25_7b_live_2k.json)) |
| **`32K`** | INT8-KV (`#66` v2) | **`12.76 tok/s`** | `12.27 tok/s` (Dense) | **`1.040×`** | **`16.09 GiB` (`-4.22`)** | **`5/5` (`100%`)** vs Exact `4/5` ([32K v2](v7_0_transport/l4_v80_phase2b_m66v2_sweep_32k_5depth.json)) |
| **`64K`** | INT8-KV (`#66` v2) | **`12.63 tok/s`** | Dense OOMs (`11.07` exact INT8) | **`1.141×` vs exact** | **`17.78 GiB`** (`5.25 GiB` free) | **`4/5` (`80%`) == Exact `4/5`** ([64K v2](v7_0_transport/l4_v80_phase2b_m66v2_sweep_64k_5depth.json)) |
| **`128K`** | INT8-KV (`#66` v2 + YaRN `4.0`) | **`12.52 tok/s`** | Dense OOMs (`8.28` exact INT8) | **`1.512×` vs exact** | **`21.08 GiB`** | **`2/5` == Exact `2/5`** (`100%` parity; [128K v2](v7_0_transport/l4_v80_phase2b_m66v2_sweep_128k_yarn4_5depth.json)) |

### 2. Real-Checkpoint 6-Pillar Competency (`Qwen/Qwen2.5-7B-Instruct` BF16, `0` Alerts)

| Benchmark | Items | Dense Baseline | Chord (`#61`/`#64`) | Retention | Artifact |
|---|---:|---:|---:|---:|---|
| **`MMLU`** | `400` | `74.00%` (`296/400`) | **`73.75%`** (`295/400`) | **`99.66%`** (`p = 1.0`) | [MMLU JSON](v7_0_transport/l4_v80_qwen25_7b_p1_m64_mmlu400.json) |
| **`ARC-Challenge`** | `1,172` | `53.33%` (`81.56s`) | **`53.58%`** (`75.94s`, **`1.074×`**) | **`100.48%`** | [ARC-C JSON](v7_0_transport/l4_v80_qwen25_7b_p1_m64_arc_challenge.json) |
| **`GSM8K`** | `200` | `80.00%` (`160/200`) | **`79.50%`** (`159/200`) | **`99.38%`** (`p = 1.0`) | [GSM8K JSON](v7_0_transport/l4_v80_qwen25_7b_p1_m64_gsm8k.json) |
| **`MATH-500`** | `500` | `66.40%` (`332/500`) | **`65.60%`** (`328/500`) | **`98.80%`** | [MATH-500 JSON](v7_0_transport/l4_v80_qwen25_7b_p1_m64_math500_full.json) |
| **`HumanEval`** | `164` | `61.59%` (`101/164`) | **`60.37%`** (`99/164`) | **`98.02%`** | [HumanEval JSON](v7_0_transport/l4_v80_qwen25_7b_p1_m64_humaneval.json) |
| **`IFEval`** | `541` | `78.93%` (inst) | **`78.37%`** (inst) | **`99.29%`** | [IFEval JSON](v7_0_transport/l4_v80_qwen25_7b_p1_m64_ifeval.json) |

### 3. Phase 2A Long-Context RULER (`2K → 32K`, `n = 100`, Module `#66`)

- **Overall:** **`42/100`** vs Dense `45/100` (**`93.3%`** retention, `0` alerts, `+2.47 GiB` VRAM saved at `32K`; [Shard A](v7_0_transport/l4_v80_qwen25_7b_p1_m66_shardA_2k_4k_8k.json), [Shard B](v7_0_transport/l4_v80_qwen25_7b_p1_m66_shardB_16k_32k.json)).
- **NIAH (`25` items):** **`22/25 (88%)`** vs Dense `20/25 (80%)` (**`110%`** — matching or beating Dense at every length: `2K 80%`, `4K 100%`, `8K 100%`, `16K 80% vs 60%`, `32K 80% vs 60%`).
- **Long-Context Advantage:** Beats Dense overall at **`16K` (`35% vs 25% = 140%`)** and **`32K` (`40% vs 35% = 114%`)**.

---

## Archived JSON Artifacts & Legacy Directories

- **`benchmarks/v7_0_transport/`** — Current v7.3–v8.0 archived live GPU JSON artifacts, thin CLI facades, and `_lean_certified_specs.json`.
- **`benchmarks/v5_*`, `benchmarks/v6_*`, `benchmarks/hazy_yardstick/`, `benchmarks/train_accel_*`** — Frozen historical baselines documented in [docs/historical_versions.md](../docs/historical_versions.md).

## Adding or Re-Running a Benchmark Notebook

Follow the notebook-first dogfooding process in [.agents/skills/reproducible-experiments/SKILL.md](../.agents/skills/reproducible-experiments/SKILL.md):

```bash
python3 -B -Werror scripts/check_notebooks.py
python3 -B scripts/run_colab_notebook.py benchmarks/notebooks/<notebook>.ipynb --live-gpu
python3 -B -Werror scripts/check_readme_markdown.py README.md AGENTS.md docs/architecture.md experiments/README.md benchmarks/README.md docs/formal_proofs.md docs/historical_versions.md scripts/reproduce/README.md
```
