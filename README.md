# Chord

**Chord (`v8.0`)** is an empirical-first, formally verified research and GPU compiler stack co-designed through **Arithmetic Tensor Geometry (ATG)** around three **North Star Pillars** ([AGENTS.md](AGENTS.md)):

1. **Empirically uncover — and then rigorously define in Lean 4 (`trustLevel = 0`) — what dense softmax attention really is and does inside trained LLMs** (its exact operator decomposition, spectral/entropy/circuit structure, regime-switching and reasoning dynamics, partition-function coupling, and cross-layer composition laws).
2. **Construct a clean, certified, structure-preserving mathematical bridge (transport functor with tight upper and lower error bounds) that maps dense softmax attention cleanly onto the sub-quadratic Chord Pareto-Hub architecture.**
3. **Deliver a single universal horizon regime (`0 → 1M+`), model-agnostic generality, and strict proof-to-code faithfulness** — adapting dynamically to any architecture (`rope_theta`, YaRN/NTK/partial RoPE, NoPE, arbitrary `head_dim`/GQA/layer count, Rule 6 calibrated per-head budgets) with zero hardcoded model constants and zero short-vs-long tradeoffs.

Chord unifies a zero-backpropagation GPU model compiler, `<= 2`-launch cooperative prefill & decode CUDA/Triton megakernels (`CUDAGraph`), out-of-core RAM/SSD-to-GPU streaming transpilation, lossless tiered N-gram memory, and the AdamW-free `O6` optimizer — backed by **64 Lean 4.34.1 proof modules** (`112,662` lines, **3,381** public named theorems, **5,770** kernel theorems, **19,135** verified declarations at `trustLevel = 0`) linked to Python through a **Mechanical Lean ↔ Python Bridge**.

[Formal Proofs (64 Modules)](docs/formal_proofs.md) · [Lean Entrypoint](Chord.lean) · [North Star & GPU Standards](AGENTS.md) · [Reproduce Runners](scripts/reproduce/README.md) · [Historical Archive (`<= v7.2`)](docs/historical_versions.md) · [AGPL-3.0-or-later License](LICENSE)

---

## Two-Path Architecture: Native `Clos-3` Efficiency vs. Basis-Preserving Transpilation

Chord deliberately separates **from-scratch training** from **pretrained weight transpilation** — a structural boundary formally proved in [ClosMonarch.lean](Chord/ClosMonarch.lean) and [Clos3BlackBoxDistillationV80.lean](Chord/Clos3BlackBoxDistillationV80.lean):

- **Path 1 — Native From-Scratch Chord Training (`Clos-3` / `Hadamard-Clos` `O(d^(3/2))` Projections):** Native Chord models replace dense `O(d^2)` linear projections with structured 3-factor `Clos-3` / 2-factor `Hadamard-Clos` butterfly-tensor networks (`Chord.clos3_compression_witnesses`), achieving **far higher parameter efficiency than traditional dense Transformers** — **`4×` at `d=128`, `5.33×` at `d=256`, and `21.3×` at `d=4096`** — backed empirically by `Chord v6.7` sweeping `4/4` `lm-eval` tasks at **`3.92×` fewer parameters** and `~7.9×` smaller optimizer state than matched dense baselines, plus Zoology MQAR `99.963%` at `8.5×` faster epoch convergence ([docs/historical_versions.md](docs/historical_versions.md)).
- **Path 2 — Pretrained Weight Transpilation (`Qwen`, `DeepSeek`, Basis-Preserving):** When converting existing pretrained dense or MoE checkpoints (`Qwen2.5`, `Qwen3.5`, `Qwen4-35B-A3B`, `DeepSeek-V4.1`), Chord intentionally stays **basis-preserving** (`GDN + Dyadic Attention + Functional MoE + W8 + Lossless Tiered PLE N-Gram + Rule 6 Sensitivity-Optimal Per-Head Budgets + Selective O6`) because pretrained `RMSNorm`, `SiLU`, and tied embeddings lock the residual gauge (`clos3_cross_block_separation_sharp`). `Clos-3` is reserved for native from-scratch training, hybrid warm-start black-box distillation (`#62`), and freshly trained sidecars (MTP drafters and low-rank adapters).

---

## Core Architecture (`src/chord_v80/`)

```mermaid
flowchart TB
    SRC["Pretrained Open-Weight Checkpoint (Qwen2.5 / Qwen3.5 / Qwen4-35B / DeepSeek)"]

    subgraph COMP["1. Zero-Backprop GPU Compiler & Streaming (src/chord_v80/)"]
        CAL["Active Calibration, SwiGLU Subcircuit & Rule 6 Budgets (calibration/, swiglu_subcircuit/)"]
        OOC["Out-of-Core Streaming, Step 1 7B->5.9B & Step 2 Qwen4-35B->12B (ooc_streaming/, qwen25_7b_moe_transpile/, qwen4_moe_transpile/)"]
        D2H["Dense-to-Hybrid Bridge, Transpile Recipe & Vocab/N-Gram (dense_to_hybrid/, transpile_recipe/, minimax_vocab/)"]
        CAL --> OOC --> D2H
    end

    subgraph CORE["2. Certified <=2-Launch Cooperative Runtime (0 -> 1M+)"]
        P2A["Phase 2A Triton K1+K2 & Competency Eval Suite (dense_bridge_decode/, competency_eval/)"]
        P2B["Phase 2B <=2-Launch Cooperative Prefill+Decode Megakernel (phase2b_megakernel/, 56-Node CUDAGraph)"]
        OBS["Reasoning Anatomy, Upscaling, Black-Box & AdamW-Free O6 (reasoning_anatomy/, neural_upscaling/, blackbox_recreation/)"]
        P2A --> P2B --> OBS
    end

    OUT["Certified 0 -> 1M+ Deployment + Strict RFC-8259 Provenance"]

    SRC --> CAL
    D2H --> P2A
    OBS --> OUT

    classDef io fill:#1e293b,stroke:#64748b,color:#f8fafc,stroke-width:1.5px
    classDef comp fill:#1e3a5f,stroke:#60a5fa,color:#eff6ff,stroke-width:1.5px
    classDef core fill:#14532d,stroke:#4ade80,color:#f0fdf4,stroke-width:1.5px
    class SRC,OUT io
    class CAL,OOC,D2H comp
    class P2A,P2B,OBS core
```

- **Phase 2B `<= 2`-Launch Cooperative Prefill & Decode Megakernel (`phase2b_megakernel/`):** Completes an entire Transformer layer's prefill or decode in **strictly `2` CUDA launches/layer** (`1` single `56`-node `CUDAGraph` for all 28 layers of `Qwen/Qwen2.5-7B-Instruct`), with **`0` FP64 SASS**, CTA SMEM-tiled `WMMA` prefill, `95.89%` L4 DRAM roofline (`Launch B`), `S=48` Split-K sparse decode (`96.6%` 1-wave L4 occupancy), live zero-recapture Rule 6 `head_b_open` ABI, model-agnostic HF `rotary_emb` delegation (YaRN/NTK/partial RoPE/NoPE), and `INT8-KV` single-L4 residency up to `128K` tokens.
- **Zero-Backprop GPU Transpilers & Streaming (`qwen25_7b_moe_transpile/`, `qwen4_moe_transpile/`, `transpile_recipe/`, `ooc_streaming/`):** Streams 35B+ multi-shard safetensors checkpoints layer-by-layer onto a single `24 GB` L4 (`< 19 GiB` peak VRAM, lossless host-RAM tiered PLE N-gram tables, wide 4-rail MTP, Lagrange-dual expert merging, Rule 6 `#61` sensitivity-optimal per-head budgets, and optional rollback-safe `O6` healing).
- **Universal `0 → 1M+` Dyadic Retrieval & Competency Harness (`dense_bridge_decode/`, `adaptive_retrieval/`, `competency_eval/`, `reasoning_anatomy_resume/`):** Certified zero-slack wide-cell mass (`#63`), arbitrary-spectrum unspun slow-band protection & sharp convex tilt (`#64`), paired McNemar/bootstrap evaluation across `MMLU`, `ARC-Challenge`, `GSM8K`, `2K → 32K` long-context suites, and per-stage checkpointed reasoning-trace observatories.
- **GPU-Exclusive Roofline & Hybrid Loop Discipline ([AGENTS.md](AGENTS.md)):** All numerical compute runs exclusively on GPU with Ozaki FP64 Tensor-Core emulation (`CUBLAS_EMULATE_DOUBLE_PRECISION=1`), `>= 90%` line & branch unit coverage (`0` `# pragma: no cover`), 4-dtype `FakeTensorMode` purity, and mandatory empirical-first Lean 4 formalization (`Hybrid Loop`).

---

## Formal Verification & Mechanical Lean ↔ Python Bridge

All **64** Lean 4.34.1 modules (`112,662` lines, **3,381** public named theorems, **5,770** kernel theorems, **19,135** verified kernel declarations) compile cleanly under `lake build --wfail`, `lake lint`, `lake test`, `lake env lean --trust=0 -DwarningAsError=true Chord.lean`, and `lake env leanchecker Chord` (axioms strictly `⊆ {propext, Classical.choice, Quot.sound}`; zero `sorry`, `admit`, `unsafe`, `partial`, or `native_decide`).

[scripts/check_lean_python_bridge.py](scripts/check_lean_python_bridge.py) mechanically links Lean and Python across four CI gates: (1) cryptographic `.olean`/binary `trust=0` provenance (`68/68` `.olean`s, `206` transitive import links) and byte-exact regeneration of [benchmarks/v7_0_transport/_lean_certified_specs.json](benchmarks/v7_0_transport/_lean_certified_specs.json), (2) **1,372** exact ledger field assertions across Python modules, (3) **2,021** differential fuzz cases checked against the compiled Lean executable `chord_oracle`, and (4) AST-verified `@lean_theorem` citations.

*(Scope boundary: Lean certifies exact mathematical models, inequalities, and integer ledgers; floating-point GPU kernel parity, empirical accuracy, and hardware throughput remain empirical properties verified on live silicon.)*

| Formal Area | Modules | Principal Proven Guarantees |
|---|---:|---|
| **v8.0 Attention Scaling, Wide-Cell / RoPE Envelopes & Universal `0 → 1M+` Laws (`#61`, `#63`, `#64`)** | `3` | 2nd-order `O(w^2)` TV / `O(w^4)` KL attention scaling, stochastic `τ`/`top-k`/`top-p`/`pass@k`/`maj@N` bounds & Rule 6 sensitivity-optimal per-head budgeting (`optimalHeadBudget`); wide-cell `m_eff` breakdown, zero-slack `m_cert`, multi-subtree beam starvation & exact `1M` capacity (`WideCellMinimaxBreakdownAndVarianceCertV80.lean`); arbitrary-spectrum `S_slow(span)` unspun RoPE protection (`0 → 1M+`, partial RoPE/YaRN/NoPE) & sharp `beta_u(1/64)` convex tilt (`RoPEEnvelopeAndTiltGainCertV80.lean`) |
| **v8.0 Transpilation, Megakernels, Upscaling, Black-Box, Looped Hub, Kolmogorov & Clos-3 (`#51`–`#60`, `#62`)** | `11` | Prompt subcircuits & Fisher/ridge MTP (`#51`), native zero-replay MTP & batch invariance (`#52`), Hadamard INT8 `K ≤ 133,144` exact MMA & resident megakernel (`#53`), neural upscaling DPI/recovery bounds (`#54`), black-box recreation & Chord distillation speedup (`#55`, `#58`), looped UniversalHub (`#56`), Kolmogorov/MDL UniversalHub bridge (`#57`), N-gram MoE resident megakernel (`#59`), `Qwen4-35B → 12B` Option C + tiered PLE (`#60`), and `Clos-3` gauge separation & hybrid black-box distillation (`#62`) |
| **v8.0 Universal Hub Foundation, Streaming, Vocab, Retrieval & Dense→Hybrid (`#38`–`#50`)** | `13` | Transitive `HubSpec` inheritance across 7 frontier architectures (`UniversalParetoHubV80.lean`), 2-slot out-of-core streaming (`#39`), minimax multi-script & `E ≈ U V^T + S` vocab (`#40`, `#46`), adaptive dyadic retrieval (`#41`), failure taxonomy (`#42`), active Mahalanobis calibration (`#43`), dense-to-hybrid recipes (`#44`, `#45`), executable `HubModel` (`#47`), and dense attention anatomy + tail tightening + decode optimization (`#48`–`#50`) |
| **v7.0–v7.3 Compile, Dyadic Pyramid, Frontier Lanes, ATG Transport & Skill Porting (`#22`–`#37`)** | `16` | Group-OBS SwiGLU & Bellman DP, `O(T log T)` dyadic pyramids, tied vocab compression, 5 frontier transport lanes, `ker(B)` zero-forgetting skill porting, gauge-invariant weight transport, sharp `1/(4μ)` proximal ridge, `O6` noisy PL envelopes, and N-gram refresh |
| **v5–v6.7 Reversible Lattice Rails, `Clos-3`, Householder Delta, Paging & `O6` (`#1`–`#21`)** | `21` | `BitVec 64` `0`-bit-flip bijections, `O(d^(3/2))` `Clos-3`/`Hadamard-Clos` (`4×–21.3×`), Householder Delta `β ≤ 3/2` stability (`Z* < 3`), exact suffix backoff, certified semantic paging, and 4-geometry `O6` (`4N` bytes) |

See [docs/formal_proofs.md](docs/formal_proofs.md) for the complete 64-module theorem index.

---

## Empirical Summary (`NVIDIA L4`, `sm_89` — Verified Live Artifacts)

### 1. Phase 2B `<= 2`-Launch Cooperative Megakernel (`Qwen/Qwen2.5-7B-Instruct` BF16, Single `24 GB` L4)
Strictly `2` launches/layer for both prefill and decode (`56` CUDAGraph nodes, `0` FP64 SASS, `0/0/0` spills), maintaining flat decode throughput across a `4×` jump in context (`32K → 128K`) where Dense attention OOMs by `~20 GiB`:

| Context | Mode | Phase 2B Decode | Dense / Exact Control | Speedup | Peak VRAM (Save) | Live Recall & Artifact |
|---:|---|---:|---:|---:|---:|---|
| **`2K`** | BF16 (`t_cross=4096`) | **`16.92 tok/s`** | `16.37 tok/s` (Dense) | **`1.033×`** | `15.64 GiB` | Exact `748291` ([2K JSON](benchmarks/v7_0_transport/l4_v80_phase2b_qwen25_7b_live_2k.json)) |
| **`32K`** | INT8-KV (`M64`, `S=48`) | **`13.65–13.95 tok/s`** | `12.27 tok/s` (Dense) | **`1.113×`** | **`16.06–17.81 GiB` (`-2.49` to `-4.25`)** | **`5/5` (`100%`)** across `0.1–0.9` depths; `25/32` agree ([32K JSON](benchmarks/v7_0_transport/l4_v80_phase2b_m64_live_32k_int8.json), [5-Depth](benchmarks/v7_0_transport/l4_v80_phase2b_m64_sweep_32k_5depth.json)) |
| **`64K`** | INT8-KV (`M64`, `S=48`) | **`13.86 tok/s`** | Dense OOMs (`11.66` exact INT8) | **`1.189×` vs exact** | **`17.73 GiB`** (`5.3 GiB` free) | **`4/5` (`80%`)** vs `5/5` exact ([64K 5-Depth](benchmarks/v7_0_transport/l4_v80_phase2b_m64_sweep_64k_5depth.json)); `depth=0.5` AABB miss traced below |
| **`128K`** | INT8-KV (`M64` + dynamic HF YaRN `4.0`) | **`13.68–13.76 tok/s`** | Dense OOMs (`8.55–8.70` exact INT8) | **`1.582–1.600×` vs exact** | **`21.08 GiB`** | **`100%` sparse-vs-exact parity** (`1/5` vs `1/5`, exact `748291`; [128K Control](benchmarks/v7_0_transport/l4_v80_phase2b_m64_univ_128k_yarn4_exact_ctrl.json), [5-Depth](benchmarks/v7_0_transport/l4_v80_phase2b_m64_sweep_128k_yarn4_5depth.json)) |

### 2. Priority #1 Real-Checkpoint Competency & Long-Context (`Qwen/Qwen2.5-7B-Instruct` BF16, `0` Rule 3 Alerts)
- **`MMLU-400`** ([l4_v80_qwen25_7b_p1_m63_mmlu400.json](benchmarks/v7_0_transport/l4_v80_qwen25_7b_p1_m63_mmlu400.json)): Dense `296/400 (74.00%)` vs. Chord **`295/400 (73.75%)`** — **`99.66%` retention** (`McNemar p = 1.0000`, exact ties on Humanities, Other, and Social Sciences).
- **`ARC-Challenge` (`1,172` items)** ([l4_v80_qwen25_7b_p1_m64_arc_challenge.json](benchmarks/v7_0_transport/l4_v80_qwen25_7b_p1_m64_arc_challenge.json)): Dense `625/1,172 (53.33%, 81.56s)` vs. Chord **`628/1,172 (53.58%, 75.94s)`** — **`100.48%` retention AND `1.074×` faster than Dense**.
- **`GSM8K-200` (free-generation math reasoning)** ([l4_v80_qwen25_7b_p1_m64_gsm8k.json](benchmarks/v7_0_transport/l4_v80_qwen25_7b_p1_m64_gsm8k.json)): Dense `160/200 (80.00%)` vs. Chord **`159/200 (79.50%)`** — **`99.38%` retention** (`McNemar p = 1.0000`, `91.89%` mean GPU util, `100%` answer extraction).
- **Long-Context `8K / 16K / 32K` under Lean `#63`** ([Shard A](benchmarks/v7_0_transport/l4_v80_qwen25_7b_p1_m63_shardA_2k_4k_8k.json), [Shard B](benchmarks/v7_0_transport/l4_v80_qwen25_7b_p1_m63_shardB_16k_32k.json)): Eliminated pre-`#63` `8K+` collapse (`0%` → `100%` NIAH at `8K` & `16K`), doubling Dense overall EM at `16K` (`50.0%` vs `25.0%`, `-1.06 GiB`) and holding `85.7%` retention at `32K` (`30.0%` vs `35.0%`, `0.984×` decode speed, `-2.47 GiB` VRAM; aggregate `16K+32K`: `40.0%` vs `30.0%` = `133.3%`).

### 3. Live Single-L4 Transpilation Ladder (`7B → 5.91B` & `35B → 11.99B`) & Zero-Shot KLD Discovery
- **Step 2 (`Qwen/Qwen4-35B-A3B` `105.84 GiB` → `11.99B` Option C + Lossless Tiered PLE N-Gram + Rule 6 `#61`):** First live single-L4 35B streaming transpilation (`40/40` layers + `31/31` wide 4-rail MTP tensors, `0` OOMs, **`18.47 GiB` peak VRAM**, `46.85 GiB` host RAM, `39.1%` lower Rule 6 proxy error; [v1](benchmarks/v7_0_transport/l4_v80_qwen4_35b_step2_optionc_live.json), [v2](benchmarks/v7_0_transport/l4_v80_qwen4_35b_step2_realtext_o6_v2_live.json), [v3](benchmarks/v7_0_transport/l4_v80_qwen4_35b_step2_realtext_o6_v3_live.json)). Disjoint 3-way real-text `fp32_master` `64`-step O6 cut held-out `eval_kl` **`-50.8%`** (`1.610 → 0.7917`, `rolled_back = false`, `greedy_agree = 71.48%`), generating coherent prose and iterative Python on a single `24 GB` L4.
- **Step 1 (`Qwen/Qwen2.5-7B-Instruct` `7.62B` → `5.91B` + Lossless N-Gram + Rule 6 `#61`):** Live `RC=0` with `1.89×` BW speedup, Rule 6 `2.60×` lower proxy error, `28/28` exact background RRR, and `180`-step O6 (`val_kl: 1.383 → 0.650`, `greedy_exact_match = true`; [unhealed](benchmarks/v7_0_transport/l4_v80_qwen25_7b_step1_moe_ngram_live.json), [60-step O6](benchmarks/v7_0_transport/l4_v80_qwen25_7b_step1_moe_ngram_o6_healed_live.json), [180-step O6](benchmarks/v7_0_transport/l4_v80_qwen25_7b_step1_moe_ngram_o6_180_live.json)).
- **Zero-Shot 7B KLD Waterfall & Neuron-Oracle Breakthrough** ([Waterfall](benchmarks/v7_0_transport/l4_v80_qwen25_7b_zeroshot_kld_waterfall.json), [Pareto](benchmarks/v7_0_transport/l4_v80_qwen25_7b_zeroshot_kld_pareto.json)): Proved on live `cais/mmlu` (`4,096` cal / `512` eval) that dense SwiGLU is strongly neuron-sparse zero-shot — per-token `34%` active neurons hit **`KL = 0.04685` (`90.43%` top-1)** (`22.7×` below linear-router static clusters at `1.064`), `50%` hits **`KL = 0.01169` (`96.29%` top-1)**, and zero-drop `W8` (`8.87 GB` VRAM, `-41.8%`) hits **`KL = 0.00110` (`98.05%` top-1)**.
- **Earlier Validated Foundations (`v7.3–v8.0`):** Vocabulary vs. backbone isolation ([vocab isolation](benchmarks/v7_0_transport/l4_v73_qwen35_0p8b_vocab_backbone_isolation.json)), fused `sm_89` Dyadic Flash `14.44×` kernel speedup at `128K` ([roofline](benchmarks/v7_0_transport/l4_v73_dyadic_flash_vs_fa2_roofline.json)), single-launch persistent `O6` ([O6 roofline](benchmarks/v7_0_transport/l4_v73_persistent_o6_roofline_v2.json)), and `1M`-token `Qwen3.5-0.8B` zero-shot MC (`55.9%` vs `56.4%`, [1M eval](benchmarks/v7_0_transport/l4_v73_1m_multidomain_niah_downstream_eval.json)).

### 4. Open Scientific Frontiers (Transparent Failure & Boundary Reporting)
- **Universal `0 → 1M+` NIAH Parity (`Phase 2A` & `64K` AABB Phantom Corner):** Adding `#64`'s `beta_u(1/64)` to Phase 2A *without* Phase 2B's `Pi_{M_u}` radial clip improved `4K` (`35% → 45%`) and `8K` (`45% → 60%`) but regressed `16K` (`50% → 20%`) and `32K` (`30% → 25%`, [M64 2K–32K](benchmarks/v7_0_transport/l4_v80_qwen25_7b_p1_m64_long_context_2k_32k.json)); separately, Phase 2B's single `64K depth=0.5` miss ([trace](benchmarks/v7_0_transport/l4_v80_phase2b_64k_d05_trace.json)) isolated `+43.6` to `+57.0` logit AABB phantom-corner inflation at `lvl = 8`. Both are actively being unified into a model-agnostic `0 → 1M+` convex-enclosure + `Pi_{M_u}` formalization (`Lean #66`).
- **Zero-Shot Dense→MoE Bilinear Routing:** Replacing linear-router static clusters (`KL = 1.064` at `34%`) with zero-backprop gate-first / bilinear SwiGLU predictors targeting the `KL = 0.04685` neuron-oracle floor is actively in live L4 testing (`Lean #65`).
- **Long-CoT Free-Generation Reasoning (`budget = 2048`):** Earlier `Qwen3.5-4B` free-generation dropped from `18/24` to `9/24` ([Iter-5](benchmarks/v7_0_transport/l4_v73_qwen35_4b_oneshot_kld_iter5_proof_driven.json)); our sealed per-stage resumable observatory ([reasoning_trace_resumable_runner_v80.py](benchmarks/v7_0_transport/reasoning_trace_resumable_runner_v80.py)) is actively running `budget = 2048` (`</think>`-closing traces) to ground a dedicated 0-shot reasoning-preservation Lean theorem.

---

## Quickstart & Verification

GitHub Actions enforces `Chord CI` ([lean.yml](.github/workflows/lean.yml): all `64` Lean modules at `trust=0` + Mechanical Bridge) and `Chord Python CI` ([python.yml](.github/workflows/python.yml): docs/licenses/file-limits/`ruff`, `>= 90%` line & branch coverage gate, quickstart smoke, reproduce smoke, and module self-tests).

```bash
# 1. Install editable PEP 621 library + dev tools (pytest, coverage, ruff)
python3 -m pip install -e ".[dev]"

# 2. Verify Lean 4 (64 modules, trust=0) & Mechanical Lean <-> Python Bridge
lake build --wfail && lake build --wfail chord_export_specs chord_oracle
lake lint && lake test && lake env lean --trust=0 -DwarningAsError=true Chord.lean
python3 -B -O -Werror scripts/check_lean_python_bridge.py --require-lean --verify-exe-binaries

# 3. Verify lint (0 errors), >= 90% line & branch coverage, file limits (<= 3,000 L), headers & docs
ruff check src tests scripts
python3 -B -Werror scripts/check_coverage_gate.py --quiet-pytest
python3 -B -Werror scripts/check_file_limits.py
python3 -B -Werror scripts/check_license_headers.py
python3 -B -Werror scripts/check_readme_markdown.py README.md AGENTS.md docs/formal_proofs.md docs/historical_versions.md scripts/reproduce/README.md

# 4. Run lightweight CPU smoke checks (live GPU runs require CUDA per AGENTS.md)
python3 -B -Werror benchmarks/v7_0_transport/pilot_qwen35_0p8b_v70.py --smoke --enable-tier1
python3 -B -Werror scripts/reproduce/reproduce_v73_vocab_20pct.py --smoke
```

---

## Repository Layout & License

```text
src/chord_v80/               Modular PEP 621 v8.0 library (<= 600 L/file): hub, numerics, ooc_streaming,
                             adaptive_retrieval, dense_to_hybrid, calibration, minimax_vocab, vocab_allocation,
                             skill_porting, reasoning_anatomy, reasoning_anatomy_resume, hub_compiler,
                             skill_discovery, attention_anatomy, adaptive_compute, competency_eval,
                             dense_bridge_decode, phase2b_megakernel, swiglu_subcircuit, transpile_recipe,
                             blackbox_recreation, neural_upscaling, qwen25_7b_moe_transpile, qwen4_moe_transpile
tests/                       Decoupled pytest unit suite (>= 90% line & branch per file, 0 '# pragma: no cover')
Chord/ & Chord.lean          64 verified Lean 4.34.1 proof modules (3,381 public theorems, 19,135 decls)
benchmarks/v7_0_transport/   Thin backward-compatible CLI facades (< 250 L), macroblock_v73/, & archived L4 JSONs
scripts/                     Lean Audit/ExportSpecs/Oracle, Mechanical Bridge, coverage/limit/license/docs gates
docs/ & AGENTS.md            Formal proof index (formal_proofs.md), <= v7.2 archive, & GPU/roofline/Rule 7 policy
```

Copyright (c) 2026 David Sanftenberg. All rights reserved. Released under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**. See [LICENSE](LICENSE).
