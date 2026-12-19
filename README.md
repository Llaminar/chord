# Chord

**Chord (`v7.3`)** is a machine-verified hybrid sequence architecture, zero-backpropagation model compiler, and AdamW-free training stack co-designed through **Arithmetic Tensor Geometry (ATG)**. It compiles pretrained open-weight models (such as `Qwen3.5` and `Qwen2.5`) into sub-quadratic, formally certified hybrid architectures entirely on GPU, backed by **1,383 machine-checked Lean 4 theorems**.

[Formal Proofs (31 Lean 4 Modules)](docs/formal_proofs.md) · [Lean Entrypoint](Chord.lean) · [Reproduce Runners](scripts/reproduce/README.md) · [Historical Archive (`<= v7.2`)](docs/historical_versions.md) · [AGPL-3.0-or-later License](LICENSE)

---

## What Is Chord?

Scaling modern foundation models runs into three recurring walls:

1. **Quadratic attention scaling:** Dense self-attention grows as `O(T²)` in prefill compute and `O(L·T·d)` in inference KV-cache traffic, forcing sharp tradeoffs between long-context cost and approximation error.
2. **AdamW memory overhead:** Maintaining two FP32 optimizer states (`8.0 B/param`) alongside weights and activations consumes most available GPU VRAM during fine-tuning and training.
3. **Training from scratch:** Novel sub-quadratic architectures normally require pretraining billions or trillions of tokens from scratch before matching standard open-weight Transformers.

**Chord** addresses all three through **Arithmetic Tensor Geometry (ATG)** — co-designing the hybrid sequence backbone, certified flat and fused `O(T log T)` dyadic paged attention, zero-backprop weight-transport & tied-vocabulary compiler, and geometry-aware `O6` optimizer inside one mathematical framework verified in Lean 4 at `trustLevel = 0`. Rather than heuristic pruning or unverified attention shortcuts, every major transform carries an explicit, auditable mathematical error bound.

---

## Core Architecture

```mermaid
flowchart TB
    SRC["Pretrained Open-Weight Model (e.g. Qwen3.5 / Qwen2.5)"]

    subgraph COMP["1. Direct ATG GPU Compiler (Zero Backprop)"]
        OZ["100%-GPU Ozaki FP64 Covariance"]
        OBS["Group OBS SwiGLU + Joint Core/Vocab Exact-Budget DP"]
        CAL["Proximal Layerwise Ridge + Forward-KL Calibration"]
        OZ --> OBS --> CAL
    end

    subgraph CORE["2. Chord v7.3 Hybrid Sequence Backbone (macroblock_v73/)"]
        DN["GatedDeltaNet Layers (Linear Recurrent State)"]
        GP["Certified grouped_paged & Fused O(T log T) Dyadic Flash"]
        FFN["Nonuniform SwiGLU FFN + Tied Head/Tail Vocabulary"]
        DN --> GP --> FFN
    end

    subgraph SYS["3. AdamW-Free O6 Healing & Fused sm_89 CUDA Kernels"]
        O6["O6 Geometry-Aware Optimizer (4.0 B/param, 0 AdamW)"]
        KERN["Fused Dyadic Flash (HMMA) & Persistent O6 Megakernel"]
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

### 1. Hybrid Sequence Backbone (`macroblock_v73/` + Fused `O(T log T)` Dyadic Flash)
Chord splits sequence modeling across linear recurrent state and certified paged attention:

- **Linear recurrent state (`GatedDeltaNet`):** Most layers (`18` of `24` in `Qwen3.5-0.8B`) track context in fixed-size associative state via contractive Householder gated-delta recurrences (`β ≤ 3/2`, `Z* < 3`) and causal short convolutions.
- **Flat single-level `grouped_paged` (`macroblock_v73/grouped_paged.py`, `O(T² / P)` constant-factor compression):** Keeps exact per-document sinks (`S`), an exact local sliding window (`W`), static centered-key outliers, and multiplicity-preserving calibrated remote page centroids bounded by Lean 4 per-query certificates (`closedPages`, `ratioCert`).
- **Fused Subquadratic Dyadic Attention Pyramid (`subquadratic_grouped_paged_v73.py` + `cuda_v73_dyadic_flash.py`, `O(T log T)` prefill / `O(log T)` decode / `O(T)` memory):** Organizes remote tokens into a binary dyadic octave pyramid (`S = 4`, `W = 256`, `P = 16`, `K = 1` or `K = 9` promoted directional maxima + `1` calibrated residual centroid per node) compiled into fused `sm_89` BF16 `HMMA` CUDA kernels and `CUDAGraph` carry-chain decode.

```text
Causal sequence seen by query at position t:

  [ Sinks (0..S-1) ] [ Remote Pages: Flat O(T²/P) or Dyadic Pyramid O(T log T) ] [ Local Window (t-W..t) ]
     exact tokens       promoted outliers + calibrated centroids (0% opens)           exact tokens
```

### 2. Direct ATG Weight Transport & Tied-Vocab Compression (Zero Backprop)
Chord compiles pretrained models directly on GPU with **zero backpropagation**:

- **100%-GPU Ozaki FP64 covariance:** Streams calibration sketches entirely on GPU using `~7×` cuBLAS Ozaki FP64 emulation (`frob_rel_diff = 1.51e-15`), avoiding CPU bottlenecks.
- **Group OBS SwiGLU pruning, tied head+tail vocab & exact-budget Bellman DP:** Compensates structured FFN pruning with Hessian-inverse updates, compresses tied embeddings into exact head rows plus metric-weighted multi-tier low-rank tails (`vocab_compression_v73.py`, `sub5pct_compression_v73.py`), and solves an exact-budget Bellman DP across layers and families.
- **Closed-form alignment & calibration:** Applies `2×2` log-MGF attention calibration, shared-KV `W_V` ridge, proximal `W_O`/FFN ridge, and convex forward-KL logit temperature/marginal calibration at `0` gradient steps.

### 3. AdamW-Free Optimization (`O6`) & Persistent `sm_89` CUDA Kernels
When optional lightweight healing or scratch training is run, Chord eliminates AdamW entirely:

- **Geometry-aware `O6` optimizer (`4.0 B/param`):** Halves persistent optimizer state vs AdamW (`0` AdamW groups) by matching each parameter family to its dual-norm geometry (Newton-Schulz polar steps on matrices, rowwise `ℓ₂` on embeddings/vocab, box-bounded softsign on norms/scalars) under a zero-slack alignment safeguard.
- **Fused `sm_89` CUDA megakernels (`cuda_v73_persistent_megakernel.py`):** Single-launch cooperative persistent `O6` (`HMMA` + 2-slice `INT8` `IMMA` spectral certificate), online-softmax BF16→FP32 KL distillation, and CUDA-Graph step capture run with `0` memcheck errors and `0/0` live `ncu` spills.

### 4. Extensions & From-Scratch Components
- **External / low-rank hashed N-gram residual memory:** Optional SSD-backed and training-time low-rank hashed N-gram tables with zero-optimizer-state refresh bounds (`Chord v7.2`).
- **Bit-exact modular-lattice reversible rails & `Clos-3` / `O(P)` vision:** From-scratch `BitVec 64` `SeqSingleShear` reversible blocks (`0` bit flips, zero MoE routing tape), `O(d^(3/2))` `Clos-3` projections, and a linear `O(P)` 2D bi-exponential vision stem (see [docs/historical_versions.md](docs/historical_versions.md)).

---

## Formal Verification (Lean 4)

Chord's mathematical foundations are verified in **Lean 4.34.1** across **31 modules**, **1,383 public named theorems**, and **6,698 verified kernel declarations** (`59,165` lines). Every module passes `lake build --wfail`, `lake lint`, `lake test`, `lake env lean --trust=0 -DwarningAsError=true Chord.lean`, and `lake env leanchecker Chord` with axioms restricted to `{propext, Classical.choice, Quot.sound}` and **zero** `sorry`, `admit`, `unsafe`, `native_decide`, or linter suppressions.

*(Scope boundary: Lean certifies exact mathematical models, inequalities, and structural bounds; training convergence, floating-point kernel parity, and hardware speed remain empirical properties validated on live GPUs.)*

| Formal Area | Modules | Principal Proven Guarantees |
|---|---:|---|
| **Compile, Dyadic Pyramid, Vocab, Attn→Delta & Sub-5% (`v7.3`)** | `6` | Group OBS & Bellman DP widths, `grouped_paged` certs, `O(T log T)`/`O(T)` dyadic pyramid & `hierPolicy`, tied head+tail vocab compression, all-attention-to-hybrid exponential-tilt/Delta transport, and multi-family sub-5% PPL calibration/SVD/water-filling ([CompileTimeSwiGLUOptimalityV73.lean](Chord/CompileTimeSwiGLUOptimalityV73.lean), [GroupedPagedOptimalityV73.lean](Chord/GroupedPagedOptimalityV73.lean), [SubquadraticGroupedPagedV73.lean](Chord/SubquadraticGroupedPagedV73.lean), [VocabCompressionOptimalityV73.lean](Chord/VocabCompressionOptimalityV73.lean), [AttnToDeltaTransportV73.lean](Chord/AttnToDeltaTransportV73.lean), [Sub5PctCompressionOptimalityV73.lean](Chord/Sub5PctCompressionOptimalityV73.lean)) |
| **ATG Transport, Alignment, Healing & N-Grams (`v7.0–v7.2`)** | `4` | Gauge-invariant weight transport & master logit certs, sharp `1/(4μ)` proximal ridge displacement, `O6` noisy PL envelopes & `T_min` step floors, zero-moment N-gram refresh ([ATGWeightTransportV70.lean](Chord/ATGWeightTransportV70.lean), [ZeroBackpropAlignmentV70.lean](Chord/ZeroBackpropAlignmentV70.lean), [DeepSeekAndHealingBoundsV71.lean](Chord/DeepSeekAndHealingBoundsV71.lean), [NGramTrainingBoundsV72.lean](Chord/NGramTrainingBoundsV72.lean)) |
| **Certified Semantic Paging & Streaming Inference** | `3` | Joint box+ball & secant (`1 − sech(Δ)`) page bounds, multi-hop composition, `Top-1` & `2·tanh(ε/2)` Softmax-TV certs, exact prefill-then-decode streaming equivalence ([SemanticPagingV66.lean](Chord/SemanticPagingV66.lean), [SemanticScalingAndCertsV67.lean](Chord/SemanticScalingAndCertsV67.lean), [InferenceComplexityV67.lean](Chord/InferenceComplexityV67.lean)) |
| **AdamW-Free `O6`, `Clos-3` & `O(P)` Vision** | `3` | 4-geometry ATG dual-norm optimality (`4N` bytes), safeguarded stationarity, box-bounded `RMSNorm` FP16/Q30 safety, `O(d^(3/2))` `Clos-3` recovery, `O(P)` 2D axial BIBO scan ([ClosMonarch.lean](Chord/ClosMonarch.lean), [ATGVisionAndUnifiedOptV67.lean](Chord/ATGVisionAndUnifiedOptV67.lean), [OptimizationAndPagingBoundsV66.lean](Chord/OptimizationAndPagingBoundsV66.lean)) |
| **Reversible Rails, Delta Recurrence & Suffix Recall** | `15` | `BitVec 64` `0`-bit-flip `SeqSingleShear` bijections & `mod 64` FP16 packing, Householder Delta `β ≤ 3/2` resonance cap (`Z* < 3`), exact 3-order GPU suffix-backoff & multimodal causality ([ModularLatticeRails.lean](Chord/ModularLatticeRails.lean), [HouseholderDelta.lean](Chord/HouseholderDelta.lean), [SuffixPointerV65.lean](Chord/SuffixPointerV65.lean), [MultimodalAndSemanticV66.lean](Chord/MultimodalAndSemanticV66.lean)) |

See [docs/formal_proofs.md](docs/formal_proofs.md) for the complete theorem-by-theorem reference.

---

## Headline Results (`Qwen3.5-0.8B` on NVIDIA L4 `sm_89`)

### Zero-Backprop `grouped_paged` Compilation (`752.4M → 716.1M`, `0` Gradient Steps)
Compiling pretrained **`Qwen/Qwen3.5-0.8B`** (`752.4M` params, `18` GatedDeltaNet + `6` Full Attention) into a tied-vocab **`716.1M`** Chord `v7.3` student (`-4.83%` total / `-7.29%` core, DP nonuniform SwiGLU widths) with **0 gradient steps** and **0% dynamic remote page opens** on held-out WikiText probes (`div16` `8,192` tok & `std` `2,048` tok):

| Attention Mode (`0` Gradient Steps, `0%` Dynamic Page Opens) | `div16` KL | `div16` PPL | `div16` Top-1 | `std` KL | `std` PPL | `std` Top-1 | Excess KL Gap Closed\* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Exact Dense (Frozen `A8` Compiled Student)** | `0.0776` | `28.96` | `87.2%` | `0.1315` | `23.27` | `82.6%` | Dense ceiling |
| Legacy Paged Secant (`W=4, P=4`, old `cosh` proxy) | `0.4910` | `44.06` | `65.9%` | `0.6345` | `40.68` | `65.0%` | `0.0%` (baseline) |
| `grouped_paged` High-Compression (`S=4, W=32, P=16 + 1 outlier + cal`) | `0.1229` | `30.34` | `84.8%` | `0.2018` | `25.30` | `80.8%` | `89.0%` |
| `grouped_paged` High-Accuracy (`S=4, W=16, P=4 + 1 outlier + cal`, frozen `A8`) | `0.1106` | `29.83` | `85.1%` | `0.1701` | `24.25` | `81.3%` | **`92.0%`** (`92.3%` `std`) |
| **End-to-End `P4` (`S=4, W=16, P=4, K=1` + Track C `W_V`/log-MGF Tier-1)** | **`0.1328`** | **`30.21`** | **`81.9%`** | **`0.1427`** | **`23.68`** | **`83.1%`** | **`0/295,680` audit viols** |

*\*Note: "Excess KL Gap Closed" measures excess KL removed between legacy `paged_secant` and the compiled dense student. End-to-end `P4` (`l4_v73_p4_grouped_paged_end2end_pilot.json`, `4K` calib tok, `|ΔKL| = 3.89e-8` fast-FP32 vs certified-FP64, `87.8s` shared `S2` sketch + `373.9s` recurring compile/Tier-1) beats `1,500`-step healed `paged_secant` (`0.1913 std / 0.1656 div16`) with zero backprop.*

### Live Silicon Benchmarks & Controlled Scaling (NVIDIA L4 `sm_89`)
- **Fused `HMMA` Dyadic Flash beats native PyTorch FlashAttention-2 (`l4_v73_dyadic_flash_vs_fa2_roofline.json`):** At `Qwen3.5-0.8B` BF16 dims (`B=1, H_q=8, H_kv=2, D=256`, causal), `cuda_v73_dyadic_flash.py` scales at **`α = 1.031` (`K=1`) / `1.053` (`K=9`)** FWD vs native FA2 **`α = 2.077`** (`1.048 / 1.101` vs `2.033` FWD+BWD), crossing over FA2 at `16K`/`32K` FWD (`64K`/`128K` FWD+BWD) and reaching **`14.44×` kernel (`13.04×` e2e) FWD** and **`2.76×` (`1.64×` `K=9`) FWD+BWD at `128K`**. `CUDAGraph` `O(log T)` carry-chain decode grows only **`1.12×` (`K=1`, `176.2×` cache cut)** / **`1.44×` (`K=9`, `79.9×` cache cut)** across `64×` context (`1K → 64K`), with **`0` `compute-sanitizer` memcheck errors** and **`0/0` live `ncu` local-memory spills** across all 7 kernels.
- **`5%–50%` zero-backprop compression limit sweep (`l4_v73_compression_limit_5to50_sweep.json`):** With `0` gradient steps and exact joint core+vocab Bellman DP, Chord hits **`+1.72% std / +3.41% div16` relative PPL** at **`-13.48%` total params** (`650.94M`, `1.70×` `lm_head` speedup) and **`0.1052 std / 0.1198 div16` KL** at **`-20.03%` total params** (`601.72M`, `2.12×` `lm_head` speedup), outperforming matched controls by **`7.8×–81.0×` KL** across the frontier.
- **Broad `1,039,727`-token 5-domain + `2K–16K` NIAH + `1,000`-item MC evaluation (`l4_v73_1m_multidomain_niah_downstream_eval.json`):** At `0` gradient steps, `-13.48%` retains **`55.90%` vs `56.40%` Teacher** zero-shot MC accuracy (`-0.50 pp`, `98.60%` agreement across ARC-E/C, PIQA, HellaSwag, BoolQ) and **`100%` NIAH at `8K` & `16K`**, while `-20.03%` achieves **`53.80%`** (`-2.60 pp`). *(Honest diagnostic: English-only `4K`-token vocab calibration degrades multilingual tails on the 5-domain suite—unlike full-vocab healed Arm 3—directly motivating multi-domain Dirichlet calibration.)*
- **3-seed DP width stability (`l4_v73_dp_stability_shuffled_ablation.json`) & Persistent `O6` Megakernel v2 (`l4_v73_persistent_o6_roofline_v2.json`):** DP nonuniform FFN widths win **`18/18` comparisons** vs Uniform and Shuffled-DP controls (`ρ = 0.946–0.975`); Phase 2 single-launch persistent `O6` cuts standalone latency **`1,760 → 725 ms`** (`2.43×` vs Phase 1, `2.21×` vs eager, `0` restarts) and captured 24L step latency **`2,383 → 1,374 ms`** (`0.0` loss diff vs eager, `23.48 GB` DRAM, `95.9%` L2 hit rate, `0` memcheck errors, `0/0` live `ncu` spills).

For archived `<= v7.2` benchmark suites (`v6.7` T4 streaming inference, Zoology MQAR, pure-vision `Imagenette`, EleutherAI `lm-eval`), see [docs/historical_versions.md](docs/historical_versions.md).

---

## Quickstart & Verification

GitHub Actions CI runs Lean (`31` modules at `--trust=0`, [`.github/workflows/lean.yml`](.github/workflows/lean.yml)) and Python (`13` parallel self-test suites, README quickstart smoke, `reproduce-smoke`, and docs/license lint, [`.github/workflows/python.yml`](.github/workflows/python.yml)).

### 1. Verify All 31 Lean 4 Formal Proof Modules (`--trust=0`)
```bash
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true Chord.lean
lake env leanchecker Chord
```

### 2. Run `Chord v7.3` Self-Tests, Smoke Pipeline & One-Command Reproducers
```bash
# Core v7.3 macroblock_v73, dyadic pyramid/Flash, compiler, vocab & 4B/Qwen2.5 self-tests
python3 -B -Werror benchmarks/v7_0_transport/chord_v70_macroblock.py --self-test
python3 -B -Werror benchmarks/v7_0_transport/subquadratic_grouped_paged_v73.py --self-test
python3 -B -Werror benchmarks/v7_0_transport/cuda_v73_dyadic_flash.py --self-test --skip-offline-nvrtc
python3 -B -Werror benchmarks/v7_0_transport/vocab_compression_v73.py --self-test
python3 -B -Werror benchmarks/v7_0_transport/sub5pct_compression_v73.py --self-test

# Canonical v7.3 pilot smoke (v7.3 + grouped_paged are default; omit --smoke on GPU)
python3 -B -Werror benchmarks/v7_0_transport/pilot_qwen35_0p8b_v70.py --smoke --enable-tier1

# One-command experiment reproducers (see scripts/reproduce/README.md for full L4 flags)
python3 -B -Werror scripts/reproduce/reproduce_v73_vocab_20pct.py --smoke
python3 -B -Werror scripts/reproduce/reproduce_v73_eval_suite.py --smoke
```

### 3. Documentation & License Header Checks
```bash
python3 -B -Werror scripts/check_readme_markdown.py README.md docs/formal_proofs.md docs/historical_versions.md scripts/reproduce/README.md
python3 -B -Werror scripts/check_license_headers.py
```

---

## Repository Layout & License

```text
Chord/                       31 Lean 4.34.1 formal proof modules (1,383 public theorems, 6,698 decls)
Chord.lean                   Top-level Lean entrypoint importing all 31 verified modules
benchmarks/v7_0_transport/   Canonical Chord v7.3 compiler, macroblock_v73/, dyadic Flash, O6 & L4 JSONs
benchmarks/v5_*..v6_7_colab/ Archived scratch-training & legacy benchmark suites (<= v6.7)
scripts/reproduce/           One-command experiment reproduction runners & manifest (README.md)
docs/                        Formal proof reference (formal_proofs.md) & <= v7.2 archive (historical_versions.md)
scripts/                     Lean audit driver (Audit.lean), Markdown linter, and AGPLv3 license guard
```

*Versioning note: `Chord v7.3` is the canonical default architecture (`<= v7.2` paths are explicitly deprecated and preserved in [docs/historical_versions.md](docs/historical_versions.md)).*

Copyright (c) 2026 David Sanftenberg. All rights reserved. Released under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**. See [LICENSE](LICENSE).
