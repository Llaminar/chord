# Chord

**Chord** is an Arithmetic Tensor Geometry (ATG) native neural architecture, geometry-aware optimizer, reversible Sparse MoE scale-up design, and machine-verified Lean 4 lower-bound theorem suite developed under [Llaminar](https://github.com/Llaminar).

The goal of Chord is to train frontier-capable language models affordably on consumer heterogeneous hardware (e.g., `2x RTX 3090` + `4x` to `12x AMD MI50` on PEX PCIe switch cliques + dual-socket Xeon NUMA RAM / TieredOverlay) using persistent Llaminar-style megakernels.

## Core Design Principles

1. **Separated Irreducible Sequence Channels (ATG wire compression + permutation routing):**
   - Strictly `O(N)` **L1-BIBO bounded multi-timescale causal scan** with training-only 3-phase decay log-odds cycling (prevents transient settling-time distribution shift on length extrapolation).
   - **`O(1)` exact causal index/permutation router (`S = 1`)** with learned alias/homonym context disambiguation and a direct copy-logit path — zero `O(N^2)` attention matrix and zero KV cache.
2. **Factorized `O(d^(3/2))` Linear Mixing:** Monarch block-shuffled legs (`h = d/2 = a * b`) replacing dense `O(d^2)` projections.
3. **Exact `O(1)`-Depth Reversibility (`2.0t` Activation Barrier):** Two-rail symplectic shears (`u' = u + (1/L) F(v)`, `v' = v + (1/L) G(u')`) reconstruct every layer input to binary64 machine precision during backward, keeping live boundary activation storage constant in depth `L` even when `G(u')` houses Sparse Top-K MoE experts.
4. **Full-Rank Chunked Hybrid Vocabulary Bank:** Respects the ATG shared-index two-error rank floor (`rank(U * P) <= r < d`) while avoiding dense `O(B * N * V * d)` logit materialization.
5. **Geometry-Aware Path Optimizer (`Chord v5-Opt`):** Per-path shared second moments on Monarch legs (`63/128 = 49.21875%` smaller leg optimizer state at `d = 8192`), direct `[-1/beta, +1/beta]` categorical logit-box routing updates, and lazy event-clock sparse updates.

## Verified Tracks & Artifacts

| Track | Scope | Verification Status | Primary Artifacts |
|---|---|---|---|
| **Chord v5-Opt (v2)** | Pure optimizer on unmodified `Chord v2` and `v4a` | Certified (`4/4` fresh SHA-256 replay shards matched bit-for-bit) | [chord_v5_opt_benchmark.py](benchmarks/v5_opt/chord_v5_opt_benchmark.py), [freeze.json](benchmarks/v5_opt/freeze.json), [report.md](benchmarks/v5_opt/report.md) |
| **Chord v5-Arch (v3)** | Equal-depth `L = 4`, zero `lag`, L1-BIBO scan + 3-phase cycling + Hybrid Vocab + `v5-Opt` | Certified (`8/8` fresh SHA-256 replay shards + `48/48` embedded hashes matched bit-for-bit) | [chord_v5_arch_benchmark.py](benchmarks/v5_arch/chord_v5_arch_benchmark.py), [report.md](benchmarks/v5_arch/report.md) |
| **Chord v5-MoE & Rig Roofline** | Reversible `G`-branch Sparse MoE + event-clock `v5-Opt` + `4x MI50 + 2x 3090 + 2x CPU` megakernel roofline | Certified (`7/7` fresh commands + combined SHA-256 `83fe425e...` matched bit-for-bit) | [chord_v5_moe_benchmark.py](benchmarks/v5_moe/chord_v5_moe_benchmark.py), [report.md](benchmarks/v5_moe/report.md) |
| **Lean 4 Lower-Bound Suite** | `94` named theorems (`293` declarations) across `6` modules at `trustLevel = 0` | Certified (`lake build --wfail`, `lake lint`, `lake test`, `--trust=0` all PASS) | [Chord.lean](Chord.lean), [Chord/](Chord/), [docs/formal_proofs.md](docs/formal_proofs.md) |

## Key Certified Results & Honest Scope

### 1. `Chord v5-Opt v2` (Pure Optimizer)
- **`Chord v2` (held-out):** `36/36` joint hits (vs AdamW `29/36`), `100%` (`36/36`) held-out `N = 128` recall, `-40%` to `-50%` CE FLOPs, and `49.22%` smaller leg optimizer state at `d = 8192`.
- **`Chord v4a` transfer:** `60/60` (`100%`) perfect alias/homonym/conflict retrieval across both cohorts and all 3 schedules (`-25%` to `-40%` recall-hit work vs AdamW).

### 2. `Chord v5-Arch v3` (Unified Architecture + Optimizer)
- **Fixed-ID:** `60/60` validation `J` (both selected and common `v2` base rates; Dense controls `0/120`), `60/60` fresh `N = 64 J`, `60/60` fresh `N = 128 J`, and `14,400/14,400` (`100.00%`) fresh recall (including virgin seeds `15013` and `17389`).
- **Semantic routing:** `30/30` perfect `V = 24` (short CE `1.1234` vs `v4a` `1.1428`; honest caveat: `N = 128` filler CE is `0.9908` vs `v4a` `0.8679`); `4/4` perfect `V = 512` beating `v4a` at both `N = 64` (`2.079` vs `2.149`) and `N = 128` (`2.737` vs `2.809`) with `-46.4%` work and `-31.2%` peak slots.
- **Work & memory:** `60/60` CE-work, `60/60` equal-horizon work, and `60/60` peak-memory wins over both `Chord v2` AdamW and `Chord v5` AdamW.

### 3. `Chord v5-MoE` & Heterogeneous Rig Roofline (`4x MI50 + 2x 3090 + 2x CPU`)
- **Reversible Sparse MoE (`2.0t` boundary payload):** `23,604` five-point finite-difference coordinates passed with `0` skips; `192/192` trained endpoints passed exact integer-dyadic reversibility (`max delta = 4.72e-14`); `7,680/7,680` (`100%`) fixed-ID recall (`32/32` reached `J`, `31/32` final validation `J`, `32/32` fresh `J` at both lengths); `100%` (`1,728/1,728` aliases, `576/576` homonyms, `220/220` older conflicts) on `V = 24`.
- **Event-clock sparse `v5-Opt`:** Lazy catch-up matches eager event semantics to `< 2.67e-15` with zero optimizer writes on idle experts (while honestly documenting that ordinary dense momentum steps diverge under idle decay alone, matching Lean's `Chord.momentum_separation`).
- **Multi-domain mixture capacity (toy `d = 16`, `E = 8, K = 2`):** Held-out `MO` beat active-matched dense `DO` (`1.47636` vs `1.48444` on `N = 64`, `5/6` seeds; modest/inconclusive at `N = 128`: `1.19716` vs `1.19986`), beat `MA` by `-0.112` / `-0.095` nats, cut total-matched `WO` network ops by `47.64%`, and beat Transformer MoE `TA` (`0/8` hits, `6.5x` larger peak).
- **Hardware roofline (`4x MI50 + 2x 3090 + 2x CPU`):** With FP32 host masters and moments (`8.06 B/param`), `30B` (`3B` active) is the largest fitting model in the sweep (`5.4-6.6 GB/card` on 3090, `14.2 GB/card` on MI50, `243.9 GB` host RAM even at `128K` context; `2,845-4,877 tok/s` Gen4 roof / `945-1,840 tok/s` serialized at `32K-128K`). `4K`-token updates are PCIe-bound across all fitting cases (`>= 32K-64K` tokens/step required to hide PCIe), and `80B-235B` OOM host RAM strictly due to FP32 state even while fitting GPU VRAM.

### 4. Machine-Verified Lean 4 Formalization (`94` Theorems, `293` Declarations, `--trust=0`)

See [docs/formal_proofs.md](docs/formal_proofs.md) for the complete theorem-by-theorem index, scope limits, and counterexamples.

| Module | Theorems | Core Proven Bounds & Separation Witnesses |
|---|---:|---|
| [Chord/Prelude.lean](Chord/Prelude.lean) | `1` | Information-theoretic lossless slot lower bound (`n <= m`). |
| [Chord/ReversibleBarrier.lean](Chord/ReversibleBarrier.lean) | `18` | Arbitrary-depth Sparse MoE shear bijection, `2 * t <= m` boundary floor, residual collision counterexample, Cauchy-Schwarz checkpoint pebbling barrier (`L * t <= C * t` for zero replay), exact `2^(-1074)` dyadic ULP telescoping certificate. |
| [Chord/ActiveComputeAndMoE.lean](Chord/ActiveComputeAndMoE.lean) | `20` | Surjective `6 P_act N` / `8 P_act N` bilinear work floors, sharp AM-GM Monarch `4 h sqrt(h)` optimality, exact per-path `v5-Opt` state saving `(k-1)/(2k)` (`63/128` at `d = 8192`, limit `1/2`), lazy event-clock equivalence, and momentum separation witness. |
| [Chord/HeterogeneousRigBounds.lean](Chord/HeterogeneousRigBounds.lean) | `10` | Exact residency characterization, `4x MI50 + 2x 3090 + 2x CPU` capacity separation, `2 phi M K d b / B_up` PCIe uplink floor, `100%` overlap / critical expert-width threshold, same-island drift elimination, and input-drift witness. |
| [Chord/RecallVocabAndDyadic.lean](Chord/RecallVocabAndDyadic.lean) | `21` | Finite (`q^k`) & linear (`k <= m`) associative-recall floors, inductive `S = 1` causal index spec, ATG low-rank barrier (`rank(U*P) <= r < d`) vs constructive strictly positive full-rank Hybrid Bank, 21-term `2 atanh(1/3)` rational bit-deficit bound, and end-to-end `sweep_rank64` invertibility certificate. |
| [Chord/L1BIBOScanInvariance.lean](Chord/L1BIBOScanInvariance.lean) | `24` | Exact uniform L1-BIBO bound `g * abs(tanh w) * (1 - rho^N) < g` + unit-sign attainment, simultaneous L2-gain & derivative blow-up in a left neighborhood of `1`, depth-`L` length-independent state bounds, and exact doubling settling-time window (`c <= rho^m <= 1 - c`) with counterexample to one-sided persistence. |

## Verification & Reproduction

Enable the local README Markdown guard hook:

```bash
git config core.hooksPath .githooks
python3 -B -Werror scripts/check_readme_markdown.py README.md
```

Run the paranoid Lean 4 verification pipeline (`--trust=0`, `warningAsError`, zero `sorry`, axioms restricted to `{propext, Classical.choice, Quot.sound}`):

```bash
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true Chord.lean
```

Reproduce certified Python benchmarks (exact command digests in each report):

```bash
python3 -B -Werror benchmarks/v5_opt/chord_v5_opt_benchmark.py --workers 4 audit
python3 -B -Werror benchmarks/v5_arch/chord_v5_arch_benchmark.py lock --stamp ea413b3550c6697aa0c54a78dc1b8b23796ed928481040887ad6952f669976d8
python3 -B -Werror benchmarks/v5_moe/chord_v5_moe_benchmark.py lock --workers 8
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
