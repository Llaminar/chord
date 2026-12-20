# Chord

**Chord (`v8.0`)** is an empirical-first, formally verified research and GPU compiler stack co-designed through **Arithmetic Tensor Geometry (ATG)** around one **North Star Goal**:

1. **Empirically uncover — and then rigorously define in Lean 4 (`trustLevel = 0`) — what dense softmax attention really is and does inside trained LLMs** (its exact operator decomposition, spectral/entropy/circuit structure, regime-switching and reasoning dynamics, partition-function coupling, and cross-layer composition laws).
2. **Construct a clean, certified, structure-preserving mathematical bridge (transport functor with tight upper and lower error bounds) that maps dense softmax attention cleanly onto the sub-quadratic Chord Pareto-Hub architecture.**

To realize that bridge on pretrained open-weight models (such as `Qwen3.5` and `Qwen2.5`), Chord unifies a zero-backpropagation GPU model compiler, sub-quadratic linear+dyadic adaptive retrieval library, out-of-core streaming transpiler, and AdamW-free `O6` optimizer — backed by **47 Lean 4.34.1 proof modules** (**2,086** public named theorems, **9,689** kernel declarations at `trustLevel = 0`) linked to Python through a **Mechanical Lean ↔ Python Bridge**.

[Formal Proofs (47 Modules)](docs/formal_proofs.md) · [Lean Entrypoint](Chord.lean) · [North Star & GPU Standards](AGENTS.md) · [Reproduce Runners](scripts/reproduce/README.md) · [Historical Archive (`<= v7.2`)](docs/historical_versions.md) · [AGPL-3.0-or-later License](LICENSE)

---

## What Is Chord?

Scaling and deploying modern sequence models hits three recurring walls:

1. **Quadratic attention & KV-cache scaling:** Dense attention scales as `O(T²)` in prefill compute and `O(L·T·d)` in KV-cache traffic, creating a steep tension between long-context cost and exact distant retrieval.
2. **Post-training & optimizer memory overhead:** Standard fine-tuning requires AdamW (`8.0 B/param`) plus full activation storage, while unverified heuristic pruning or quantization degrades out-of-domain and long-context quality without error bounds.
3. **Training from scratch:** Novel sub-quadratic architectures typically require pretraining from scratch before matching standard open-weight Transformers.

**Chord** unifies all three inside **Arithmetic Tensor Geometry (ATG)**: a formally certified zero-backprop GPU compiler (`src/chord_v80/`), sub-quadratic linear+dyadic hybrid attention, out-of-core RAM/SSD-to-GPU streaming transpilation, and the `4.0 B/param` AdamW-free `O6` optimizer — all governed by a shared Hub specification (`HubSpec`) checked in Lean 4 at `trustLevel = 0`.

### The Hybrid Loop
Development in Chord follows an **empirical-first Hybrid Loop** ([AGENTS.md](AGENTS.md)) — never guessing an abstract formal model ahead of the data: instrumented live real-checkpoint GPU experiments first uncover what a phenomenon actually *is* inside the model (internal representations, layer subspaces/spectra, causal component swaps, state-vs-compute attribution, and trajectory dynamics); ATG then builds a grounded representation and proves optimal preservation/remediation upper and lower bounds **once** in Unified Hub-space Lean 4 (`trustLevel = 0`, inherited transitively across all supported architectures); the Mechanical Lean ↔ Python Bridge locks specs and oracle parity; preregistered forecasts and L4-roofline resident megakernels clear independent audit; and honest live verification feeds any remaining residual gap back into Stage 1.

---

## Core Architecture (`src/chord_v80/`)

```mermaid
flowchart TB
    SRC["Pretrained Open-Weight Checkpoint (e.g. Qwen3.5 / Qwen2.5)"]

    subgraph COMP["1. Zero-Backprop GPU Compiler & Streaming (src/chord_v80/)"]
        CAL["Active Mahalanobis Calibration & Run Provenance (calibration/, hub/)"]
        OOC["Out-of-Core Streaming Transpiler & Minimax Vocab (ooc_streaming/, minimax_vocab/)"]
        D2H["Dense-to-Hybrid Design-D + Heterogeneous Window DP (dense_to_hybrid/)"]
        CAL --> OOC --> D2H
    end

    subgraph CORE["2. Certified Sub-Quadratic Hybrid Runtime"]
        REC["Linear Recurrent / Design-D State Layers"]
        RET["Query-Adaptive Dyadic Tree Retrieval & Fused Dyadic Flash (adaptive_retrieval/)"]
        PRT["Nullspace-Protected Skill Porting & AdamW-Free O6 (skill_porting/)"]
        REC --> RET --> PRT
    end

    OUT["Certified Sub-Quadratic Deployment + Strict RFC-8259 Provenance"]

    SRC --> CAL
    D2H --> REC
    PRT --> OUT

    classDef io fill:#1e293b,stroke:#64748b,color:#f8fafc,stroke-width:1.5px
    classDef comp fill:#1e3a5f,stroke:#60a5fa,color:#eff6ff,stroke-width:1.5px
    classDef core fill:#14532d,stroke:#4ade80,color:#f0fdf4,stroke-width:1.5px
    class SRC,OUT io
    class CAL,OOC,D2H comp
    class REC,RET,PRT core
```

- **Zero-Backprop GPU Compilation & Out-of-Core Streaming (`ooc_streaming/`, `minimax_vocab/`, `calibration/`):** Streams calibration sketches on GPU (Ozaki FP64 covariance for tiny solves), runs exact-budget Bellman DP across SwiGLU widths and tied/stratified head+tail vocabularies, saturates calibration coverage via active Mahalanobis leverage selection, and transpiles checkpoints larger than GPU VRAM via bounded 2-slot RAM/SSD-to-GPU streaming.
- **Dense-to-Hybrid Conversion & Adaptive Dyadic Retrieval (`dense_to_hybrid/`, `adaptive_retrieval/`):** Converts dense attention layers into WY-fused Design-D linear state, bounded adaptive archives, and query-adaptive dyadic tree retrieval (`O(T log T)` prefill, `O(log T)` decode, `O(T)` memory) with certified outward-rounded branch-and-bound envelopes (`ADR01`–`ADR17`) and fused `sm_89` BF16 `HMMA` Dyadic Flash kernels.
- **Cross-Architecture Skill Porting & AdamW-Free `O6` (`skill_porting/`, `optim_chord_v67.py`):** Ports targeted behaviors with `ker(B)` base-nullspace protection and zero gradient steps; optional healing/training uses geometry-aware `O6` (`4.0 B/param`, `0` AdamW groups) with single-launch persistent `sm_89` megakernels.
- **GPU-Exclusive Roofline & Megakernel Discipline ([AGENTS.md](AGENTS.md)):** All numerical compute executes exclusively on GPU via resident Triton/CUDA megakernels and `torch.cuda.CUDAGraph` replay (`1–2` launches per stage), audited against the `NVIDIA L4` roofline (`300 GB/s` HBM, `121 TFLOPS` BF16 TC, `30.3 TFLOPS` FP32) and 4-dtype (`BF16`/`FP16`/`FP32`/`FP64`) `FakeTensorMode` purity traps before live runs.

---

## Formal Verification & Mechanical Lean ↔ Python Bridge

All **47** Lean 4.34.1 modules (`80,380` lines, **2,086** public named theorems, **9,689** kernel declarations) compile with `lake build --wfail`, `lake lint`, `lake test`, and `lake env lean --trust=0 -DwarningAsError=true Chord.lean` (axioms restricted to `{propext, Classical.choice, Quot.sound}`; zero `sorry`, `admit`, `unsafe`, or `native_decide`).

[scripts/check_lean_python_bridge.py](scripts/check_lean_python_bridge.py) mechanically links Lean and Python across four CI gates: (1) cryptographic `.olean`/binary `trust=0` provenance and byte-exact regeneration of `_lean_certified_specs.json`, (2) **683** exact integer/ledger field assertions across Python modules, (3) **2,021** differential fuzz cases checked against the compiled Lean executable `chord_oracle`, and (4) AST-verified `@lean_theorem` citations.

*(Scope boundary: Lean certifies exact mathematical models, inequalities, and integer ledgers; floating-point GPU kernel parity, empirical accuracy, and hardware throughput remain empirical properties verified on live silicon.)*

| Formal Area | Modules | Principal Proven Guarantees |
|---|---:|---|
| **v8.0 Universal Hub, Streaming, Vocab, Retrieval, Calibration, Dense→Hybrid & Executable Hub** | `10` | Transitive `HubSpec` inheritance across 7 frontier architectures, 2-slot out-of-core streaming & `OOC29` KLD sandwiches, minimax multi-script & low-rank+sparse (`E ≈ U Vᵀ + S`) vocab allocation, adaptive branch-and-bound retrieval (`ADR01`–`ADR17`), active Mahalanobis coverage, dense-to-hybrid excess-KL & Iteration-2 heterogeneous-window/ridge theorems, and spec-derived ledgers + executable `HubModel` plugged non-vacuously into `masterHub` ([UniversalParetoHubV80.lean](Chord/UniversalParetoHubV80.lean), [OutOfCoreStreamingTranspilerV80.lean](Chord/OutOfCoreStreamingTranspilerV80.lean), [MinimaxVocabCoverageV80.lean](Chord/MinimaxVocabCoverageV80.lean), [AdaptiveDyadicRetrievalV80.lean](Chord/AdaptiveDyadicRetrievalV80.lean), [DenseToHybridIteration2V80.lean](Chord/DenseToHybridIteration2V80.lean), [VocabAllocationSparseV80.lean](Chord/VocabAllocationSparseV80.lean), [DerivedLedgerAndExecutableHubV80.lean](Chord/DerivedLedgerAndExecutableHubV80.lean)) |
| **v7.3 Compile, Dyadic Pyramid, Vocab, Frontier Lanes & Skill Porting** | `12` | Group-OBS SwiGLU & Bellman DP, `grouped_paged` & `O(T log T)` dyadic pyramids, tied vocab compression, all-attention-to-hybrid transport, 5 frontier architecture lanes, and `ker(B)` zero-forgetting skill porting ([SubquadraticGroupedPagedV73.lean](Chord/SubquadraticGroupedPagedV73.lean), [UnifiedRepresentationAndSkillTransportV73.lean](Chord/UnifiedRepresentationAndSkillTransportV73.lean)) |
| **v7.0–v7.2 ATG Weight Transport, Alignment, Healing & N-Grams** | `4` | Gauge-invariant weight transport, sharp `1/(4μ)` proximal ridge displacement, `O6` noisy PL envelopes, and zero-moment N-gram refresh ([ATGWeightTransportV70.lean](Chord/ATGWeightTransportV70.lean), [ZeroBackpropAlignmentV70.lean](Chord/ZeroBackpropAlignmentV70.lean)) |
| **v6.6–v6.7 Certified Paging, `O6`, `Clos-3` & `O(P)` Vision** | `6` | Joint box+ball & secant page bounds, `Top-1` & Softmax-TV certs, prefill-decode streaming parity, 4-geometry `O6` (`4N` bytes), `Clos-3`, and `O(P)` vision ([SemanticPagingV66.lean](Chord/SemanticPagingV66.lean), [ATGVisionAndUnifiedOptV67.lean](Chord/ATGVisionAndUnifiedOptV67.lean)) |
| **v5–v6.5 Reversible Lattice Rails, Householder Delta & Suffix Recall** | `15` | `BitVec 64` `0`-bit-flip `SeqSingleShear` bijections, Householder Delta `β ≤ 3/2` stability (`Z* < 3`), and exact GPU suffix backoff ([ModularLatticeRails.lean](Chord/ModularLatticeRails.lean), [HouseholderDelta.lean](Chord/HouseholderDelta.lean)) |

See [docs/formal_proofs.md](docs/formal_proofs.md) for the complete theorem index.

---

## Empirical Summary (`NVIDIA L4`, `sm_89` — Verified Live Artifacts)

### Validated Gains & Diagnostic Isolations
- **Vocabulary vs. Backbone Isolation (`Qwen3.5-0.8B`, `-20.02%`, `0` grad steps, [l4_v73_qwen35_0p8b_vocab_backbone_isolation.json](benchmarks/v7_0_transport/l4_v73_qwen35_0p8b_vocab_backbone_isolation.json)):** Across `61,440` held-out tokens (`5` domains) with `65,536` multidomain calibration tokens, backbone-only compression (`-2.68%` core) raises average PPL by **`+2.15%`**, whereas vocabulary-only compression (`-54.00%` vocab, `91%` of parameter savings) raises it by **`+11.43%`** (`+13.79%` combined; empirical interaction residual `D_interaction = -0.000334`, `0.27%` of combined KL). Switching from WikiText-only to multidomain calibration cuts multilingual combined ΔPPL from `+2,613.2%` to `+22.87%`.
- **Dense-to-Hybrid Baseline (`Qwen2.5-0.5B`, [l4_v80_dense_to_hybrid_qwen25_0p5b.json](benchmarks/v7_0_transport/l4_v80_dense_to_hybrid_qwen25_0p5b.json)):** `Split12` adaptive bounded achieves **`18.04×` cache reduction at `8K`** with `+12.30%` WikiText PPL and **`9/9`** short-context (`256–1024`) retrieval exact matches (matching exact-retained `+12.37%` at `21%` of its cache); `Bounded4 W64` hits **`32.81×` cut** with `+14.79%` PPL and `9/9` retrieval.
- **Fused `sm_89` Silicon Kernels ([l4_v73_dyadic_flash_vs_fa2_roofline.json](benchmarks/v7_0_transport/l4_v73_dyadic_flash_vs_fa2_roofline.json), [l4_v73_persistent_o6_roofline_v2.json](benchmarks/v7_0_transport/l4_v73_persistent_o6_roofline_v2.json)):** Fused `HMMA` Dyadic Flash scales at `α = 1.031` (`K=1`) vs PyTorch FlashAttention-2 `α = 2.077`, reaching **`14.44×` kernel (`13.04×` e2e) FWD speedup at `128K`**, `1.12×` `CUDAGraph` decode growth across `64×` context (`176.2×` cache cut), and `0` memcheck errors / `0/0` `ncu` spills. Single-launch persistent `O6` cuts captured 24L step time `2,383 → 1,374 ms` (`0.0` loss diff vs eager).
- **`1M`-Token Multi-Domain & Zero-Shot MC (`Qwen3.5-0.8B`, [l4_v73_1m_multidomain_niah_downstream_eval.json](benchmarks/v7_0_transport/l4_v73_1m_multidomain_niah_downstream_eval.json)):** At `0` gradient steps, `-13.48%` total params retains **`55.90%` vs `56.40%` teacher** MC accuracy (`-0.50 pp`, `98.60%` agreement across `1,000` items) and **`100%` NIAH at `8K` & `16K`**.

### Open Scientific Frontiers (Transparent Failure & Boundary Reporting)
- **Reasoning Under Free Generation (`Qwen3.5-4B`, `-20%`, [l4_v73_qwen35_4b_oneshot_kld_iter5_proof_driven.json](benchmarks/v7_0_transport/l4_v73_qwen35_4b_oneshot_kld_iter5_proof_driven.json)):** Proof-driven Iteration 5 cuts thinking-span KL by `54.4%` (`0.1522 → 0.0694`) and reaches `91.45%` teacher-forced top-1 agreement on scored GSM8K spans, yet free thinking generation still drops from **`18/24` (teacher) to `9/24` (student)** (paired McNemar `p = 0.0039`). Closing on-policy exposure bias and first consequential divergence is the top active research priority.
- **Minimax Multi-Domain Vocab Coverage ([l4_v73_qwen35_0p8b_minimax_vocab_v80.json](benchmarks/v7_0_transport/l4_v73_qwen35_0p8b_minimax_vocab_v80.json)):** Script-stratified tails (`M1`) cut unseen multilingual vocab ΔPPL `100×` vs English-only (`+729.8% → +5.87%` vocab-only / `+7.47%` full), while pooled uniform selection still shows `+20.0%` prose and `+52.9%` multilingual ΔPPL at `-54%` vocab — motivating balanced backbone-vs-vocab allocation and low-rank + sparse vocab representations.
- **Functional Coding Skill Transfer ([l4_v73_real_code_skill_porting_mbpp.json](benchmarks/v7_0_transport/l4_v73_real_code_skill_porting_mbpp.json)):** `Qwen2.5-Coder-1.5B → Qwen3.5-0.8B` improves 50-task MBPP `pass@1` from `20/50` to `22/50` (`+2` over baseline, `+1` over matched-norm random control `21/50`, `0.0` Stage-2 base KL), whereas porting from a weaker donor (`Qwen3.5-0.8B → Qwen2.5-0.5B`) lowers skill KL (`-9.0%`) while dropping `pass@1` (`21 → 19/50`). Larger multi-hundred-task evaluations with repeated controls are queued.

---

## Quickstart & Verification

GitHub Actions enforces `Chord CI` ([lean.yml](.github/workflows/lean.yml): all `47` Lean modules at `trust=0` + Mechanical Bridge) and `Chord Python CI` ([python.yml](.github/workflows/python.yml): `28` jobs covering docs/licenses/file-limits/`ruff`, `>= 90%` line & branch coverage gate, quickstart smoke, reproduce smoke, and all `24` module self-tests).

```bash
# 1. Install editable PEP 621 library + dev tools (pytest, coverage, ruff)
python3 -m pip install -e ".[dev]"

# 2. Verify Lean 4 (47 modules, trust=0) & Mechanical Lean <-> Python Bridge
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
src/chord_v80/               Modular PEP 621 v8.0 library (hub, numerics, ooc_streaming, adaptive_retrieval,
                             dense_to_hybrid, calibration, minimax_vocab, vocab_allocation, skill_porting,
                             reasoning_anatomy, hub_compiler, skill_discovery, attention_anatomy; <= 600 L/file)
tests/                       Decoupled pytest unit suite (>= 90% line & branch per file, 0 '# pragma: no cover')
Chord/ & Chord.lean          47 verified Lean 4.34.1 proof modules (2,086 public theorems, 9,689 decls)
benchmarks/v7_0_transport/   Thin backward-compatible CLI facades (< 250 L), macroblock_v73/, & archived L4 JSONs
scripts/                     Lean Audit/ExportSpecs/Oracle, Mechanical Bridge, coverage/limit/license/docs gates
docs/ & AGENTS.md            Formal proof index (formal_proofs.md), <= v7.2 archive, & GPU/roofline policy
```

Copyright (c) 2026 David Sanftenberg. All rights reserved. Released under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**. See [LICENSE](LICENSE).
