# Chord

**Chord (`v7.3`)** is a machine-verified hybrid sequence architecture, zero-backpropagation model compiler, and AdamW-free training stack co-designed through **Arithmetic Tensor Geometry (ATG)**. It compiles pretrained open-weight models (such as `Qwen3.5`) into sub-quadratic, formally certified hybrid architectures entirely on GPU, backed by **1,357 machine-checked Lean 4 theorems**.

[Formal Proofs (30 Lean 4 Modules)](docs/formal_proofs.md) · [Lean Entrypoint](Chord.lean) · [Historical Archive (`<= v7.2`)](docs/historical_versions.md) · [AGPL-3.0-or-later License](LICENSE)

---

## What Is Chord?

Scaling modern foundation models runs into three recurring walls:

1. **Quadratic attention scaling:** Dense self-attention grows as `O(T²)` in prefill compute and `O(L·T·d)` in inference KV-cache traffic, forcing sharp tradeoffs between long-context cost and approximation error.
2. **AdamW memory overhead:** Maintaining two FP32 optimizer states (`8.0 B/param`) alongside weights and activations consumes most available GPU VRAM during fine-tuning and training.
3. **Training from scratch:** Novel sub-quadratic architectures normally require pretraining billions or trillions of tokens from scratch before matching standard open-weight Transformers.

**Chord** addresses all three through **Arithmetic Tensor Geometry (ATG)** — co-designing the hybrid sequence backbone, certified flat and dyadic paged attention, zero-backprop weight-transport compiler, and geometry-aware optimizer inside one mathematical framework verified in Lean 4 at `trustLevel = 0`. Rather than heuristic pruning or unverified attention shortcuts, every major transform carries an explicit, auditable mathematical error bound.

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
        GP["Certified grouped_paged & O(T log T) Dyadic Pyramid Attention"]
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

### 1. Hybrid Sequence Backbone (`GatedDeltaNet` + Flat & Subquadratic Dyadic `grouped_paged`)
Chord splits sequence modeling across linear recurrent state and certified paged attention:

- **Linear recurrent state (`GatedDeltaNet`):** Most layers (`18` of `24` in `Qwen3.5-0.8B`) track context in fixed-size associative state via contractive Householder gated-delta recurrences (`β ≤ 3/2`, `Z* < 3`) and causal short convolutions.
- **Flat single-level `grouped_paged` (`chord_v70_macroblock.py`, `O(T² / P)` constant-factor compression):** Keeps exact per-document sinks (`S`), an exact local sliding window (`W`), static centered-key outliers, and multiplicity-preserving calibrated remote page centroids bounded by Lean 4 per-query certificates (`closedPages`, `ratioCert`). Fixed page width `P` reduces remote comparisons by a constant factor `P` while remaining asymptotically quadratic in `T`.
- **Subquadratic Static Dyadic Attention Pyramid (`subquadratic_grouped_paged_v73.py`, `O(T log T)` compute / `O(T)` memory):** Organizes remote tokens into a binary dyadic octave pyramid (`S = 4`, `W = 256`, `P = 16`, `K = 9` hierarchically promoted directional maxima + `1` calibrated residual centroid per node), formally proven `O(T log T)` prefill, `O(log T)` decode, `O(1)` amortized build, and `O(T)` memory, with optional `beam_dyadic` query-guided retrieval (`100%` `2K` passkey accuracy).

```text
Causal sequence seen by query at position t:

  [ Sinks (0..S-1) ] [ Remote Pages: Flat O(T²/P) or Dyadic Pyramid O(T log T) ] [ Local Window (t-W..t) ]
     exact tokens       promoted outliers + calibrated centroids (0% opens)           exact tokens
```

### 2. Direct ATG Weight Transport (Compile Pretrained Models)
Instead of pretraining from scratch, Chord compiles pretrained models directly on GPU with **zero backpropagation**:

- **100%-GPU Ozaki FP64 covariance:** Streams calibration sketches entirely on GPU using `~7×` cuBLAS Ozaki FP64 emulation (`frob_rel_diff = 1.51e-15`), avoiding CPU bottlenecks.
- **Group OBS SwiGLU pruning & exact-budget DP:** Compensates structured FFN pruning with Hessian-inverse updates and solves an exact-budget Bellman DP over per-layer pruning losses to allocate nonuniform FFN widths.
- **Closed-form alignment & temperature calibration:** Applies `2×2` log-MGF attention calibration, shared-KV `W_V` ridge, proximal `W_O`/FFN ridge, and 1-D convex forward-KL logit temperature calibration (`β*`, folded into tied norms/embeddings) at `0` gradient steps.

### 3. AdamW-Free Optimization (`O6`) & Fused CUDA Kernels
When optional lightweight healing or scratch training is run, Chord eliminates AdamW entirely:

- **Geometry-aware `O6` optimizer (`4.0 B/param`):** Halves persistent optimizer state vs AdamW (`0` AdamW groups) by matching each parameter family to its dual-norm geometry (Newton-Schulz polar steps on matrices, rowwise `ℓ₂` on embeddings/vocab, box-bounded softsign on norms/scalars) under a zero-slack alignment safeguard.
- **Fused `sm_89` CUDA kernels:** Custom fused forward/backward kernels, a single-pass online-softmax BF16→FP32 KL distillation kernel (`0` register spills on `sm_89`), and fused BF16 Tensor-Core `O6` updates eliminate host syncs and intermediate VRAM blowups.

### 4. Extensions & From-Scratch Components
- **External / low-rank hashed N-gram residual memory:** Optional SSD-backed and training-time low-rank hashed N-gram tables with zero-optimizer-state refresh bounds (`Chord v7.2`).
- **Bit-exact modular-lattice reversible rails & `Clos-3` / `O(P)` vision:** From-scratch `BitVec 64` `SeqSingleShear` reversible blocks (`0` bit flips, zero MoE routing tape), `O(d^(3/2))` `Clos-3` projections, and a linear `O(P)` 2D bi-exponential vision stem (see [docs/historical_versions.md](docs/historical_versions.md)).

---

## Formal Verification (Lean 4)

Chord's mathematical foundations are verified in **Lean 4.34.1** across **30 modules**, **1,357 public named theorems**, and **6,630 verified kernel declarations** (`57,901` lines). Every module passes `lake build --wfail`, `lake lint`, `lake test`, `lake env lean --trust=0 -DwarningAsError=true Chord.lean`, and `lake env leanchecker Chord` with axioms restricted to `{propext, Classical.choice, Quot.sound}` and **zero** `sorry`, `admit`, `unsafe`, `native_decide`, or linter suppressions.

*(Scope boundary: Lean certifies exact mathematical models, inequalities, and structural bounds; training convergence, floating-point kernel parity, and hardware speed remain empirical properties validated on live GPUs.)*

| Formal Area | Modules | Principal Proven Guarantees |
|---|---:|---|
| **Compile, Subquadratic Dyadic, Vocab & Attn→Delta (`v7.3`)** | `5` | Group OBS & Bellman DP widths, `grouped_paged` certs, `O(T log T)`/`O(T)` dyadic pyramid & `hierPolicy`, tied head+tail vocab compression (`Qwen3.5-0.8B` `20.008%` witness), and all-attention-to-hybrid exponential-tilt/Delta transport ([CompileTimeSwiGLUOptimalityV73.lean](Chord/CompileTimeSwiGLUOptimalityV73.lean), [GroupedPagedOptimalityV73.lean](Chord/GroupedPagedOptimalityV73.lean), [SubquadraticGroupedPagedV73.lean](Chord/SubquadraticGroupedPagedV73.lean), [VocabCompressionOptimalityV73.lean](Chord/VocabCompressionOptimalityV73.lean), [AttnToDeltaTransportV73.lean](Chord/AttnToDeltaTransportV73.lean)) |
| **ATG Transport, Alignment, Healing & N-Grams (`v7.0–v7.2`)** | `4` | Gauge-invariant weight transport & master logit certs, sharp `1/(4μ)` proximal ridge displacement, `O6` noisy PL envelopes & `T_min` step floors, zero-moment N-gram refresh ([ATGWeightTransportV70.lean](Chord/ATGWeightTransportV70.lean), [ZeroBackpropAlignmentV70.lean](Chord/ZeroBackpropAlignmentV70.lean), [DeepSeekAndHealingBoundsV71.lean](Chord/DeepSeekAndHealingBoundsV71.lean), [NGramTrainingBoundsV72.lean](Chord/NGramTrainingBoundsV72.lean)) |
| **Certified Semantic Paging & Streaming Inference** | `3` | Joint box+ball & secant (`1 − sech(Δ)`) page bounds, multi-hop composition, `Top-1` & `2·tanh(ε/2)` Softmax-TV certs, exact prefill-then-decode streaming equivalence ([SemanticPagingV66.lean](Chord/SemanticPagingV66.lean), [SemanticScalingAndCertsV67.lean](Chord/SemanticScalingAndCertsV67.lean), [InferenceComplexityV67.lean](Chord/InferenceComplexityV67.lean)) |
| **AdamW-Free `O6`, `Clos-3` & `O(P)` Vision** | `3` | 4-geometry ATG dual-norm optimality (`4N` bytes), safeguarded stationarity, box-bounded `RMSNorm` FP16/Q30 safety, `O(d^(3/2))` `Clos-3` recovery, `O(P)` 2D axial BIBO scan ([ClosMonarch.lean](Chord/ClosMonarch.lean), [ATGVisionAndUnifiedOptV67.lean](Chord/ATGVisionAndUnifiedOptV67.lean), [OptimizationAndPagingBoundsV66.lean](Chord/OptimizationAndPagingBoundsV66.lean)) |
| **Reversible Rails, Delta Recurrence & Suffix Recall** | `15` | `BitVec 64` `0`-bit-flip `SeqSingleShear` bijections & `mod 64` FP16 packing, Householder Delta `β ≤ 3/2` resonance cap (`Z* < 3`), exact 3-order GPU suffix-backoff & multimodal causality ([ModularLatticeRails.lean](Chord/ModularLatticeRails.lean), [HouseholderDelta.lean](Chord/HouseholderDelta.lean), [SuffixPointerV65.lean](Chord/SuffixPointerV65.lean), [MultimodalAndSemanticV66.lean](Chord/MultimodalAndSemanticV66.lean)) |

See [docs/formal_proofs.md](docs/formal_proofs.md) for the complete theorem-by-theorem reference.

---

## Headline Results (`Qwen3.5-0.8B` on NVIDIA L4)

Compiling pretrained **`Qwen/Qwen3.5-0.8B`** (`752.4M` params, `24` layers: `18` GatedDeltaNet + `6` Full Attention) into a tied-vocab **`716.1M`** Chord `v7.3` student (`461.8M` core, `-4.83%` total / `-7.29%` core, DP nonuniform SwiGLU widths) with **0 gradient steps** and **0% dynamic remote page opens** on held-out WikiText probes (`div16` `8,192` tok & `std` `2,048` tok):

| Attention Mode (`0` Gradient Steps, `0%` Dynamic Page Opens) | `div16` KL | `div16` PPL | `div16` Top-1 | `std` KL | `std` PPL | `std` Top-1 | Excess KL Gap Closed\* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Exact Dense (Frozen `A8` Compiled Student)** | `0.0776` | `28.96` | `87.2%` | `0.1315` | `23.27` | `82.6%` | Dense ceiling |
| Legacy Paged Secant (`W=4, P=4`, old `cosh` proxy) | `0.4910` | `44.06` | `65.9%` | `0.6345` | `40.68` | `65.0%` | `0.0%` (baseline) |
| `grouped_paged` Sinks + Centroids (`S=4, W=4, P=4`, frozen `A8`) | `0.2104` | `33.12` | `80.0%` | `0.2957` | `27.75` | `77.6%` | `67.9%` |
| `grouped_paged` High-Compression (`S=4, W=32, P=16 + 1 outlier + cal`) | `0.1229` | `30.34` | `84.8%` | `0.2018` | `25.30` | `80.8%` | `89.0%` |
| `grouped_paged` High-Accuracy (`S=4, W=16, P=4 + 1 outlier + cal`, frozen `A8`) | `0.1106` | `29.83` | `85.1%` | `0.1701` | `24.25` | `81.3%` | **`92.0%`** (`92.3%` `std`) |
| **End-to-End `P4` (`S=4, W=16, P=4, K=1` + Track C `W_V`/log-MGF Tier-1)** | **`0.1328`** | **`30.21`** | **`81.9%`** | **`0.1427`** | **`23.68`** | **`83.1%`** | **`0/295,680` audit viols** |

*\*Note: "Excess KL Gap Closed" measures the share of excess KL removed between legacy `paged_secant` and the compiled dense student (not percentage of original teacher capability). The end-to-end `P4` row (`l4_v73_p4_grouped_paged_end2end_pilot.json`) runs the full cleared zero-backprop compile + Track C Tier-1 pipeline at `4K` calib tokens (`|ΔKL| = 3.89e-8` fast-FP32 vs certified-FP64, `0.0` atomic checkpoint reload diff) and already beats `1,500`-step healed `paged_secant` (`0.1913 std / 0.1656 div16`) by `-25.4% std / -19.8% div16` with zero backprop.*

### Systems, Scaling & Controlled Baselines (NVIDIA L4 `sm_89`)
- **3-seed DP width stability & shuffled-width control (`l4_v73_dp_stability_shuffled_ablation.json`):** Across 3 independent calibration seeds and 3 core-cut levels (`5.7%`, `9.5%`, `18.9%`), DP nonuniform allocation wins **`18/18` comparisons** against both Uniform and Shuffled-DP at identical parameter budgets, with high cross-seed width stability (pairwise Spearman `ρ = 0.946–0.975`), isolating layer-wise capacity placement as a causal driver.
- **Verified `O(T log T)` scaling vs native Flash/SDPA (`l4_v73_subquadratic_3arm_shootout.json`, `l4_v73_native_qwen_sdpa_baseline.json`):** On a single BF16 attention layer, eager `subquadratic_grouped_paged_v73.py` (`K = 9` dyadic pyramid) scales at **`α = 1.092` (`8K → 32K`)** vs PyTorch Flash/SDPA **`α = 2.055`**, running **`14.7×` faster** than flat `P = 4` `grouped_paged` at `32K` (`260.4 ms` vs `3,829.4 ms`, `0` OOMs). Against fused native PyTorch Flash/SDPA (`6.93 ms` @ `4K`, `140.0 ms` @ `32K`; native HF `Qwen3.5-0.8B` decode `21.2 tok/s` @ `32K`), eager PyTorch paging still pays dispatch overhead — motivating both the `O(T log T)` pyramid and our fused BF16 `mma.sync` persistent CUDA megakernel to beat FA2 on silicon.
- **Shared vs recurring compile wall-clock (`NVIDIA L4`, `4K` calib tok):** One-time shared `S2` Ozaki FP64 sketch = **`87.8s`**; recurring DP compile = **`109.6s`** + Track C Tier-1 alignment = **`264.4s`** (**`373.9s` / `6.2 min` recurring**, **`461.7s` / `7.7 min` total**).
- **AdamW-free `O6` healing & active tracks:** Fused `sm_89` kernels + `4.0 B/param` `O6` (`0` AdamW buffers) run live `grouped_paged` healing cleanly on L4 (`3.14 s/step`, `0` skips); persistent graph-captured megakernels and `20%` tied head+tail vocabulary compression are finalizing verification.

For archived `<= v7.2` benchmark suites (`v6.7` T4 streaming inference, Zoology MQAR, pure-vision `Imagenette`, EleutherAI `lm-eval`), see [docs/historical_versions.md](docs/historical_versions.md).

---

## Quickstart & Verification

GitHub Actions CI runs both Lean (`30` modules at `--trust=0`, [`.github/workflows/lean.yml`](.github/workflows/lean.yml)) and Python (`--smoke` quickstart + `6` self-test suites, [`.github/workflows/python.yml`](.github/workflows/python.yml)).

### 1. Verify All 30 Lean 4 Formal Proof Modules (`--trust=0`)
```bash
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true Chord.lean
lake env leanchecker Chord
```

### 2. Run `Chord v7.3` Self-Tests & Smoke Pipeline
```bash
# Core v7.3 macro-block, O(T log T) dyadic pyramid, ATG compiler, Tier-1 aligner & O6 healing self-tests
python3 -B -Werror benchmarks/v7_0_transport/chord_v70_macroblock.py --self-test
python3 -B -Werror benchmarks/v7_0_transport/subquadratic_grouped_paged_v73.py --self-test
python3 -B -Werror benchmarks/v7_0_transport/atg_transport_v70.py --self-test
python3 -B -Werror benchmarks/v7_0_transport/tier1_zero_backprop_v70.py --self-test
python3 -B -Werror benchmarks/v7_0_transport/healing_engine_v70.py --self-test

# End-to-end compile & alignment smoke test (CPU; omit --smoke on CUDA GPU for Qwen3.5-0.8B)
python3 -B -Werror benchmarks/v7_0_transport/pilot_qwen35_0p8b_v70.py --smoke --chord-v73 --enable-tier1
```

### 3. Documentation & License Header Checks
```bash
python3 -B -Werror scripts/check_readme_markdown.py README.md docs/formal_proofs.md docs/historical_versions.md
python3 -B -Werror scripts/check_license_headers.py
```

---

## Repository Layout & License

```text
Chord/                       30 Lean 4.34.1 formal proof modules (1,357 public theorems, 6,630 decls)
Chord.lean                   Top-level Lean entrypoint importing all 30 verified modules
benchmarks/v7_0_transport/   Canonical Chord v7.3 compiler, flat/dyadic grouped_paged, O6 healing & CUDA kernels
benchmarks/v5_*..v6_7_colab/ Archived scratch-training & legacy benchmark suites (<= v6.7)
docs/                        Formal proof reference (formal_proofs.md) & <= v7.2 archive (historical_versions.md)
scripts/                     Lean audit driver (Audit.lean), Markdown linter, and AGPLv3 license guard
```

*Versioning note: `Chord v7.3` is the canonical architecture. Historical `Chord v5 – v7.2` architectures, walkthroughs, and empirical benchmarks are preserved in [docs/historical_versions.md](docs/historical_versions.md).*

Copyright (c) 2026 David Sanftenberg. All rights reserved. Released under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**. See [LICENSE](LICENSE).
