# Chord

**Chord (`v7.3`)** is a machine-verified hybrid sequence architecture, zero-backpropagation model compiler, and AdamW-free training stack co-designed through **Arithmetic Tensor Geometry (ATG)**. It compiles pretrained open-weight models (such as `Qwen3.5`) into sub-quadratic, formally certified hybrid architectures entirely on GPU, backed by **1,230 machine-checked Lean 4 theorems**.

[Formal Proofs (27 Lean 4 Modules)](docs/formal_proofs.md) · [Lean Entrypoint](Chord.lean) · [Historical Archive (`<= v7.2`)](docs/historical_versions.md) · [AGPL-3.0-or-later License](LICENSE)

---

## What Is Chord?

Scaling modern foundation models runs into three recurring walls:

1. **Quadratic attention scaling:** Dense self-attention grows as `O(N²)` in prefill compute and `O(L·N·d)` in inference KV-cache traffic, forcing sharp tradeoffs between long-context cost and approximation error.
2. **AdamW memory overhead:** Maintaining two FP32 optimizer states (`8.0 B/param`) alongside weights and activations consumes most available GPU VRAM during fine-tuning and training.
3. **Training from scratch:** Novel sub-quadratic architectures normally require pretraining billions or trillions of tokens from scratch before matching standard open-weight Transformers.

**Chord** addresses all three through **Arithmetic Tensor Geometry (ATG)** — co-designing the hybrid sequence backbone, certified paged attention, zero-backprop weight-transport compiler, and geometry-aware optimizer inside one mathematical framework verified in Lean 4 at `trustLevel = 0`. Rather than heuristic pruning or unverified attention shortcuts, every major transform carries an explicit, auditable mathematical error bound.

---

## Core Architecture

```mermaid
flowchart TB
    SRC["Pretrained Open-Weight Model (e.g. Qwen3.5-0.8B)"]

    subgraph COMP["1. Direct ATG GPU Compiler (Zero Backprop)"]
        OZ["100%-GPU Ozaki FP64 Covariance"]
        OBS["Group OBS SwiGLU Pruning + Exact-Budget DP Widths"]
        CAL["Proximal Layerwise Ridge + 1-D Forward-KL Calibration"]
        OZ --> OBS --> CAL
    end

    subgraph CORE["2. Chord v7.3 Hybrid Sequence Backbone"]
        DN["GatedDeltaNet Layers (Linear Recurrent State)"]
        GP["Certified grouped_paged Attention (Sinks + Window + Outliers + Centroids)"]
        FFN["Nonuniform SwiGLU FFN (+ Optional Low-Rank N-Gram Residual)"]
        DN --> GP --> FFN
    end

    subgraph SYS["3. AdamW-Free O6 Healing & Fused CUDA Kernels"]
        O6["O6 Geometry-Aware Optimizer (4.0 B/param, 0 AdamW)"]
        KERN["Fused sm_89 CUDA Kernels (0-Spill Online BF16->FP32 KL)"]
        O6 --- KERN
    end

    OUT["Certified Sub-Quadratic Deployment"]

    SRC --> OZ
    CAL --> DN
    FFN --> O6
    KERN --> OUT

    classDef io fill:#1e293b,stroke:#64748b,color:#f8fafc,stroke-width:1.5px
    classDef comp fill:#1e3a5f,stroke:#60a5fa,color:#eff6ff,stroke-width:1.5px
    classDef core fill:#14532d,stroke:#4ade80,color:#f0fdf4,stroke-width:1.5px
    classDef sys fill:#4c1d95,stroke:#c084fc,color:#faf5ff,stroke-width:1.5px
    class SRC,OUT io
    class OZ,OBS,CAL comp
    class DN,GP,FFN core
    class O6,KERN sys
```

### 1. Hybrid Sequence Backbone (`GatedDeltaNet` + Certified `grouped_paged` Attention)
Chord splits sequence modeling across two complementary mechanisms instead of using dense attention at every layer:

- **Linear recurrent state (`GatedDeltaNet`):** Most layers (18 of 24 in `Qwen3.5-0.8B`) track evolving context in fixed-size associative state via contractive Householder gated-delta recurrences and causal short convolutions.
- **Certified `grouped_paged` attention:** Remaining attention layers replace dense `O(N²)` scans with structured sub-quadratic paging bounded by formal Lean 4 per-query certificates (`closedPages`, `ratioCert`):

```text
Causal sequence seen by query at position t:

  [ Sinks (0..S-1) ] [ Remote Pages: Static Centered-Key Outliers + Calibrated Centroids ] [ Local Window (t-W..t) ]
     exact tokens         sub-quadratic summary (formal error cert, 0% dynamic opens)            exact tokens
```

  - **Per-document attention sinks (`S`)** keep initial anchor tokens exact so document-start softmax mass is never distorted.
  - **Exact local sliding window (`W`)** preserves local syntax and recent dependencies verbatim.
  - **Static centered-key outliers** extract the highest-deviation keys from each remote page so extreme tokens remain exact.
  - **Calibrated page centroids** summarize each remaining remote page with closed-form log-MGF and value-ridge corrections, closing **92.0%** of the dense-vs-paged KL gap at zero gradient steps.

### 2. Direct ATG Weight Transport (Compile Pretrained Models)
Instead of pretraining from scratch, Chord compiles pretrained models directly on GPU with **zero backpropagation**:

- **100%-GPU Ozaki FP64 covariance:** Streams calibration sketches entirely on GPU using `~7×` cuBLAS Ozaki FP64 emulation (`frob_rel_diff = 1.51e-15`), avoiding CPU bottlenecks.
- **Group OBS SwiGLU pruning:** Selects and compensates structured FFN neurons with Hessian-inverse updates rather than naive magnitude pruning or heuristic clustering.
- **Exact-budget dynamic programming:** Solves a Bellman DP over per-layer pruning losses to allocate nonuniform FFN widths under an exact global parameter budget.
- **Closed-form alignment & temperature calibration:** Applies proximal layerwise ridge updates and 1-D convex forward-KL logit temperature calibration (`β*`, folded cleanly into tied norms/embeddings) before any gradient step.

### 3. AdamW-Free Optimization (`O6`) & Fused CUDA Kernels
When optional lightweight healing or scratch training is run, Chord eliminates AdamW entirely:

- **Geometry-aware `O6` optimizer (`4.0 B/param`):** Halves persistent optimizer state vs AdamW (`0` AdamW groups) by matching each parameter family to its dual-norm geometry (Newton-Schulz polar steps on matrices, rowwise `ℓ₂` on embeddings/vocab, box-bounded softsign on norms/scalars) under a zero-slack alignment safeguard.
- **Fused `sm_89` CUDA kernels:** Custom fused forward/backward kernels, a single-pass online-softmax BF16→FP32 KL distillation kernel (`0` register spills on `sm_89`), and fused BF16 Tensor-Core `O6` updates eliminate host syncs and intermediate VRAM blowups.

### 4. Extensions & From-Scratch Components
Chord includes modular extensions for specialized training and deployment settings:

- **External / low-rank hashed N-gram residual memory:** Optional SSD-backed and training-time low-rank hashed N-gram tables with zero-optimizer-state refresh bounds (`Chord v7.2`).
- **Bit-exact modular-lattice reversible rails:** From-scratch `BitVec 64` `SeqSingleShear` reversible blocks with `O(1)` activation depth and checked FP16 `mod 64` shared-residue packing (`0` bit flips, zero routing tape even for Sparse MoE).
- **Sub-quadratic projections & linear `O(P)` vision stem:** `O(d^(3/2))` 3-factor `Clos-3` linear projections and a dual-resolution `O(P)` 2D bi-exponential vision stem for multimodal scratch training (documented in [docs/historical_versions.md](docs/historical_versions.md)).

---

## Formal Verification (Lean 4)

Chord's mathematical foundations are verified in **Lean 4.34.1** across **27 modules**, **1,230 public named theorems**, and **6,159 verified kernel declarations** (`54,755` lines). Every module passes `lake build --wfail`, `lake lint`, `lake test`, `lake env lean --trust=0 -DwarningAsError=true Chord.lean`, and `lake env leanchecker Chord` with axioms restricted to `{propext, Classical.choice, Quot.sound}` and **zero** `sorry`, `admit`, `unsafe`, `native_decide`, or linter suppressions.

*(Scope boundary: Lean certifies exact mathematical models, inequalities, and structural bounds; training convergence, floating-point kernel parity, and hardware speed remain empirical properties validated on live GPUs.)*

| Formal Area | Modules | Principal Proven Guarantees |
|---|---:|---|
| **Zero-Backprop Compile & `grouped_paged` (`v7.3`)** | `2` | Group OBS SwiGLU optimality, exact-budget Bellman DP width allocation, `grouped_paged` sink/outlier/centroid & `ratioCert` bounds ([CompileTimeSwiGLUOptimalityV73.lean](Chord/CompileTimeSwiGLUOptimalityV73.lean), [GroupedPagedOptimalityV73.lean](Chord/GroupedPagedOptimalityV73.lean)) |
| **ATG Transport, Alignment, Healing & N-Grams (`v7.0–v7.2`)** | `4` | Gauge-invariant weight transport & master logit certs, sharp `1/(4μ)` proximal ridge displacement, `O6` noisy PL envelopes & `T_min` step floors, zero-moment N-gram refresh ([ATGWeightTransportV70.lean](Chord/ATGWeightTransportV70.lean), [ZeroBackpropAlignmentV70.lean](Chord/ZeroBackpropAlignmentV70.lean), [DeepSeekAndHealingBoundsV71.lean](Chord/DeepSeekAndHealingBoundsV71.lean), [NGramTrainingBoundsV72.lean](Chord/NGramTrainingBoundsV72.lean)) |
| **Certified Semantic Paging & Streaming Inference** | `3` | Joint box+ball & secant (`1 − sech(Δ)`) page bounds, multi-hop composition, `Top-1` & `2·tanh(ε/2)` Softmax-TV certs, exact prefill-then-decode streaming equivalence ([SemanticPagingV66.lean](Chord/SemanticPagingV66.lean), [SemanticScalingAndCertsV67.lean](Chord/SemanticScalingAndCertsV67.lean), [InferenceComplexityV67.lean](Chord/InferenceComplexityV67.lean)) |
| **AdamW-Free `O6`, `Clos-3` & `O(P)` Vision** | `3` | 4-geometry ATG dual-norm optimality (`4N` bytes), safeguarded stationarity, box-bounded `RMSNorm` FP16/Q30 safety, `O(d^(3/2))` `Clos-3` recovery, `O(P)` 2D axial BIBO scan ([ClosMonarch.lean](Chord/ClosMonarch.lean), [ATGVisionAndUnifiedOptV67.lean](Chord/ATGVisionAndUnifiedOptV67.lean), [OptimizationAndPagingBoundsV66.lean](Chord/OptimizationAndPagingBoundsV66.lean)) |
| **Reversible Rails, Delta Recurrence & Suffix Recall** | `15` | `BitVec 64` `0`-bit-flip `SeqSingleShear` bijections & `mod 64` FP16 packing, Householder Delta `β ≤ 3/2` resonance cap (`Z* < 3`), exact 3-order GPU suffix-backoff & multimodal causality ([ModularLatticeRails.lean](Chord/ModularLatticeRails.lean), [HouseholderDelta.lean](Chord/HouseholderDelta.lean), [SuffixPointerV65.lean](Chord/SuffixPointerV65.lean), [MultimodalAndSemanticV66.lean](Chord/MultimodalAndSemanticV66.lean)) |

See [docs/formal_proofs.md](docs/formal_proofs.md) for the detailed theorem-by-theorem reference.

---

## Headline Results (`Qwen3.5-0.8B` on NVIDIA L4)

Compiling pretrained **`Qwen/Qwen3.5-0.8B`** (`752.4M` params, `24` layers: `18` GatedDeltaNet + `6` Full Attention) into a tied-vocab **`716.1M`** Chord `v7.3` student (`461.8M` core, DP nonuniform SwiGLU widths) with **0 gradient steps** and **0% dynamic remote page opens** on held-out WikiText evaluation (`div16` `8,192`-token & `std` `2,048`-token probes):

| Attention Mode (`0` Gradient Steps, `0%` Dynamic Page Opens) | `div16` KL | `div16` PPL | `div16` Top-1 | `std` KL | `std` PPL | `std` Top-1 | Paging Gap Closed |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Exact Dense (`v7.3` Compiled Student)** | `0.0776` | `28.96` | `87.2%` | `0.1315` | `23.27` | `82.6%` | Dense ceiling |
| Legacy Paged Secant (`W=4, P=4`, old `cosh` proxy) | `0.4910` | `44.06` | `65.9%` | `0.6345` | `40.68` | `65.0%` | `0.0%` (baseline) |
| `grouped_paged` Sinks + Centroids (`S=4, W=4, P=4`) | `0.2104` | `33.12` | `80.0%` | `0.2957` | `27.75` | `77.6%` | `67.9%` |
| `grouped_paged` High-Compression (`S=4, W=32, P=16 + 1 outlier + cal`) | `0.1229` | `30.34` | `84.8%` | `0.2018` | `25.30` | `80.8%` | **`89.0%`** |
| **`grouped_paged` High-Accuracy (`S=4, W=16, P=4 + 1 outlier + cal`)** | **`0.1106`** | **`29.83`** | **`85.1%`** | **`0.1701`** | **`24.25`** | **`81.3%`** | **`92.0%`** (`92.3%` `std`) |

### Systems & Scaling Highlights (NVIDIA L4 `sm_89`)
- **Sub-quadratic prefill speed & VRAM:** On a single BF16 attention layer at `seq = 4,096`, paged attention delivers up to **`6.13×` faster prefill** (`574.8 → 93.8 ms`, `5.62 GB` less VRAM at `W=4, P=4`) and saves up to **`5.90 GB` VRAM** (`13.54 → 7.65 GB`, `2.72×` faster at `W=16, P=16`) compared to exact dense attention.
- **Fast 100%-GPU compilation:** Powered by `~7×` cuBLAS Ozaki FP64 covariance (`frob_rel_diff = 1.51e-15`), uniform-width compilation runs in **`53.5s`** on L4 (`~16×–19×` faster than CPU), while full `v7.3` Group-OBS + exact-budget DP compilation finishes in **`132.8s`** (`~2.2 min`) and cuts zero-backprop `div16` KL by **`3.42×`** vs legacy uniform Ward pruning (`0.2652 → 0.0776`).
- **AdamW-free healing & active work:** Fused `sm_89` CUDA kernels and `4.0 B/param` `O6` optimization (`0` AdamW buffers, `0`-spill online-softmax BF16→FP32 KL) achieve `3.89×` faster healing steps (`18.81 → 4.84 s/step` at `4,096 tok/step`); persistent graph-captured megakernels and lightweight `O6` healing targeting `≤ 0.05` KL are actively in progress.

For archived `<= v7.2` benchmark suites — including `v6.7` Tesla T4 streaming inference (`4.03×` faster decode & `12.90×` smaller cache at `32K`), HazyResearch Zoology MQAR (`99.96%` at Epoch 2), pure-vision `Imagenette` (`+15.85 pts` over `DenseViT`, `O(P)` scaling to `1024×1024px`), and EleutherAI `lm-eval` — see [docs/historical_versions.md](docs/historical_versions.md).

---

## Quickstart & Verification

### 1. Verify All 27 Lean 4 Formal Proof Modules (`--trust=0`)
```bash
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true Chord.lean
lake env leanchecker Chord
```

### 2. Run `Chord v7.3` Self-Tests & Smoke Pipeline
```bash
# Core v7.3 macro-block, ATG compiler, zero-backprop aligner, and O6 healing self-tests
python3 -B -Werror benchmarks/v7_0_transport/chord_v70_macroblock.py --self-test
python3 -B -Werror benchmarks/v7_0_transport/atg_transport_v70.py --self-test
python3 -B -Werror benchmarks/v7_0_transport/tier1_zero_backprop_v70.py --self-test
python3 -B -Werror benchmarks/v7_0_transport/healing_engine_v70.py --self-test

# End-to-end compile & alignment smoke test (CPU; omit --smoke on CUDA GPU for Qwen3.5-0.8B)
python3 -B -Werror benchmarks/v7_0_transport/pilot_qwen35_0p8b_v70.py --smoke --chord-v73 --enable-tier1
```

### 3. Documentation & License Header Checks
```bash
python3 -B -Werror scripts/check_readme_markdown.py README.md docs/historical_versions.md
python3 -B -Werror scripts/check_license_headers.py
```

---

## Repository Layout & License

```text
Chord/                       27 Lean 4.34.1 formal proof modules (1,230 public theorems)
Chord.lean                   Top-level Lean entrypoint importing all 27 verified modules
benchmarks/v7_0_transport/   Canonical Chord v7.3 compiler, grouped_paged backbone, O6 healing & CUDA kernels
benchmarks/v5_*..v6_7_colab/ Archived scratch-training & legacy benchmark suites (<= v6.7)
docs/                        Formal proof reference (formal_proofs.md) & <= v7.2 archive (historical_versions.md)
scripts/                     Lean audit driver (Audit.lean), Markdown linter, and AGPLv3 license guard
```

*Versioning note: `Chord v7.3` is the canonical architecture. Historical `Chord v5 – v7.2` architectures, walkthroughs, and empirical benchmarks are preserved for provenance and reproducibility in [docs/historical_versions.md](docs/historical_versions.md).*

Copyright (c) 2026 David Sanftenberg. All rights reserved. Released under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**. See [LICENSE](LICENSE).
