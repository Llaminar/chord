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
| **Lean 4 Formalization Suite (`v5` + `v6.3`)** | **`262` named theorems (`971` declarations) across `12` modules at `trustLevel = 0`** covering reversible MoE, `ClosMonarch`/`T7`, Householder Delta + resonance cap, sliding window + radix pointer, `BitVec 64` rails + `AB = 0` HC, end-to-end `Chord v6.3`, and exact FLOP/roofline/peak-VRAM lower bounds | Certified (`lake build --wfail`, `lake lint`, `lake test`, `--trust=0` all PASS; `0` sorry/admit/unsafe/custom axioms) | [Chord.lean](Chord.lean), [Chord/](Chord/), [docs/formal_proofs.md](docs/formal_proofs.md) |
| **Track C1 (Training Accelerators: Curvature / ALS / MTP)** | Block-KFAC (`BKFAC`), Block-Shampoo (`BSHAMP`), Polar (`BPOLAR`), analytical `ALS`, and `MTP` vs `v5-Opt` (`240` targets) | Verified negative (`audit` SHA-256 `2d11ca87...`, `27,388` FD coords 0 skips matched bit-for-bit) | [train_accel_opt_benchmark.py](benchmarks/train_accel_opt/train_accel_opt_benchmark.py), [report.md](benchmarks/train_accel_opt/report.md) |
| **Track C2 (Compute Reduction & 14-GPU Rig)** | Selective backward (`SEL-BWD`), reversible `REV-MoD`, algebraic growth (`GROW`), and `2x 3090 + 12x MI50 (3x PEX) + 768 GB RAM` (`rig14`) | Verified (`lock`, `audit`, `fd`, `rig14` matched bit-for-bit; `23,400` FD coords 0 skips) | [train_accel_compute_benchmark.py](benchmarks/train_accel_compute/train_accel_compute_benchmark.py), [report.md](benchmarks/train_accel_compute/report.md) |
| **Track D (`Chord v6` Option 2 Reality Check)** | Full unsimplified `Chord v6` (Sliding-Window RoPE+Null Softmax + Contractive Gated Delta + `S=1` Pointer + Repeated Depth Reads + Lattice Rails) vs `Dense`, `v5`, `Opt4`, `LSH`, `DenseQK` on `T0-T8` + real prose (`396` fits) | Verified (`7/7` fresh C++17 hashes + combined `5fd2d98f...` matched bit-for-bit; `286,636` FD coords 0 skips; GPU pilot `py_compile` clean) | [chord_v6_semantic.cpp](benchmarks/v6_semantic/chord_v6_semantic.cpp), [chord_v6_gpu_pilot.py](benchmarks/v6_semantic/chord_v6_gpu_pilot.py), [report.md](benchmarks/v6_semantic/report.md) |
| **Phase 1 Colab T4 Dense Positive Controls** | Converged `StdDense` + exact parameter-matched `RevDense` (`848,000` synth / `5,870,336` prose) on anti-shortcut `T1-T5` + TinyStories (`40.96M` tok) + `100`-pair `96`/`160`/`400`-token counterfactuals | Verified `10/10` synthetic gates on CPU (`d=128`, `CausalKeyConv` + partial RoPE + Layer-2 `T2` supervision) + TinyStories T4 PPL `6.664`/`7.123` | [colab_t4_dense_positive_control.ipynb](benchmarks/v6_1_colab/colab_t4_dense_positive_control.ipynb), [run_dense_positive_control.py](benchmarks/v6_1_colab/run_dense_positive_control.py), [models_dense.py](benchmarks/v6_1_colab/models_dense.py), [cpu_dense_evidence.json](benchmarks/v6_1_colab/cpu_dense_evidence.json) |
| **Phase 2 `Chord v6.1` (`O(d^(3/2))` Clos-Monarch) Head-to-Head** | Full `ChordV61` (`263,338` synth / `2.03M` LM params, `4.0x`/`5.33x` smaller `Q/K/V/O`) + `Mon2`, `NoPtr`, `DenseProj` ablations | **Verified on Colab Tesla T4 (`c192538`):** ALL `5` models `10/10` synthetic; `0` bit flips; `34.5x` WY Delta speedup; `6.25x` T4 VRAM cut (`7.37 GB -> 1.18 GB`); `NoPtr` confirmed zero pointer drag on BPE prose | [t4_v61_evidence.json](benchmarks/v6_1_colab/t4_v61_evidence.json), [models_chord_v61.py](benchmarks/v6_1_colab/models_chord_v61.py), [run_v61_benchmark.py](benchmarks/v6_1_colab/run_v61_benchmark.py), [README.md](benchmarks/v6_1_colab/README.md) |
| **Phase 2.3 Lean-Certified `Chord v6.3` Head-to-Head** | `ChordV63` (`alpha = 1.0`, `beta <= 1.5`, calibrated `1:1` Window/Delta RMS, factored Delta gates, exact `k`-factor WD, `BitVec 64` rails, `2.10M` / `1.05M` body) + `RevDense` `alpha = 1.0` control | **Verified on Colab Tesla T4 (`6ab6319`):** `10/10` synthetic (`T3_near 100%`, `T3_far 97.85%`, **`T5 shift 0.343`** = `7.9x` cleaner than `StdDense`); TinyStories `N=512 PPL 9.674`, **`N=1024 PPL 9.475`** (beats `StdDense` `10.722` & `RevDense alpha=1.0` `11.096`), **positive** gap-96 (`+0.269`, `9%`) & gap-160 (`+0.133`, `8%`) | [t4_v63_evidence.json](benchmarks/v6_1_colab/t4_v63_evidence.json), [models_chord_v63.py](benchmarks/v6_1_colab/models_chord_v63.py), [run_v63_benchmark.py](benchmarks/v6_1_colab/run_v63_benchmark.py) |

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

### 4. Machine-Verified Lean 4 Formalization (`262` Theorems, `971` Declarations, `12` Modules, `--trust=0`)

See [docs/formal_proofs.md](docs/formal_proofs.md) for the complete theorem-by-theorem index, scope limits, and counterexamples.

| Module | Theorems | Core Proven Bounds & Separation Witnesses |
|---|---:|---|
| [Chord/Prelude.lean](Chord/Prelude.lean) | `1` | Information-theoretic lossless slot lower bound (`n <= m`). |
| [Chord/ReversibleBarrier.lean](Chord/ReversibleBarrier.lean) | `18` | Arbitrary-depth Sparse MoE shear bijection, `2 * t <= m` boundary floor, residual collision counterexample, Cauchy-Schwarz checkpoint pebbling barrier (`L * t <= C * t` for zero replay), exact `2^(-1074)` dyadic ULP telescoping certificate. |
| [Chord/ActiveComputeAndMoE.lean](Chord/ActiveComputeAndMoE.lean) | `20` | Surjective `6 P_act N` / `8 P_act N` bilinear work floors, sharp AM-GM Monarch `4 h sqrt(h)` optimality, exact per-path `v5-Opt` state saving `(k-1)/(2k)` (`63/128` at `d = 8192`, limit `1/2`), lazy event-clock equivalence, and momentum separation witness. |
| [Chord/HeterogeneousRigBounds.lean](Chord/HeterogeneousRigBounds.lean) | `10` | Exact residency characterization, `4x MI50 + 2x 3090 + 2x CPU` capacity separation, `2 phi M K d b / B_up` PCIe uplink floor, `100%` overlap / critical expert-width threshold, same-island drift elimination, and input-drift witness. |
| [Chord/RecallVocabAndDyadic.lean](Chord/RecallVocabAndDyadic.lean) | `21` | Finite (`q^k`) & linear (`k <= m`) associative-recall floors, inductive `S = 1` causal index spec, ATG low-rank barrier (`rank(U*P) <= r < d`) vs constructive strictly positive full-rank Hybrid Bank, 21-term `2 atanh(1/3)` rational bit-deficit bound, and end-to-end `sweep_rank64` invertibility certificate. |
| [Chord/L1BIBOScanInvariance.lean](Chord/L1BIBOScanInvariance.lean) | `24` | Exact uniform L1-BIBO bound `g * abs(tanh w) * (1 - rho^N) < g` + unit-sign attainment, simultaneous L2-gain & derivative blow-up in a left neighborhood of `1`, depth-`L` length-independent state bounds, and exact doubling settling-time window (`c <= rho^m <= 1 - c`) with counterexample to one-sided persistence. |
| [Chord/ClosMonarch.lean](Chord/ClosMonarch.lean) | `20` | `O(d^(3/2))` 3-factor Clos-Monarch & 2-factor Hadamard-Clos AM-GM optimality, `T7` 2-factor `det2 = 0` & `>= 1` Frobenius obstruction vs exact arbitrary-slice recovery for both `Clos3` and `HMon2`, symmetric `g^(1/k)` leg balance, exact `k`-factor decoupled weight-decay matching, and Bernoulli bound. |
| [Chord/HouseholderDelta.lean](Chord/HouseholderDelta.lean) | `24` | Exact Pythagorean Householder contraction on `[0, 2]`, negative-eigenvalue separation, exact SOS Frobenius energy step (`beta / (2 - beta)`), uniform length-independent bound, unbounded `beta -> 2` forced-response resonance (`Z* = 4000` at `0.9995, 2`) vs unconditional `Z* < 3` at certified cap `beta <= 3/2`, direction-preserving soft-ball bound, zero-division WY chunkwise equivalence, and exact Block-Doubling Schur inverse. |
| [Chord/WindowAndPointer.lean](Chord/WindowAndPointer.lean) | `56` | Strictly positive null-key softmax denominator, `0` outside-window leak, exact `L*(W-1)` stacked horizon (`60` / `138`), truncated boundary conv locality, exact `S = 1` pointer reset attenuation `<= eps` & post-reset preservation, and exact online-to-GPU-radix-sort `last_2_successors` equivalence with `N < 2^20` key-packing injectivity. |
| [Chord/ModularLatticeRails.lean](Chord/ModularLatticeRails.lean) | `49` | Exact `BitVec 64` modular-lattice `0`-bit-flip bijection across arbitrary depth & wraparound (`INT64_MAX+1`, `UINT64_MAX+1`), `O(1)` ResFormer `V_0` anchor replay, general `AB = 0` dynamic bitwise-reversible Hyper-Connections, zero-init direct cross-rail shear breaking parity isolation, exact `L = 6` attenuation (`1/(2 sqrt 6)`, `1/12`) & Fibonacci path count (`609` vs `4096`), `RMSNorm` scale invariance, bounded `t = tanh r` `SO(2)` lifting, and formal witnesses of integer non-norm-conservation `(1,0) -> (1,1)`, `12 x 7.5 deg` shortcut cancellation, and `(e, 0)` dead Layer-0 branch. |
| [Chord/ArchitectureV63.lean](Chord/ArchitectureV63.lean) | `6` | Exact `1:1` Delta-to-Window gate calibration (`sigmoid(log(sigma/(1-sigma))) = sigma`), sub-quadratic factored Delta gate threshold, uniform `ChordV63Config` Delta certification, and end-to-end master composition theorem across `d in {128, 256, 512, 4096}`. |
| [Chord/V63ResourceBounds.lean](Chord/V63ResourceBounds.lean) | `13` | Exact `O(B*N)` `Chord v6.3` training FLOPs (`Param + Window + Delta`), dense crossover `N*` (`> 2.6x` T4 prose, `> 15x` frontier 32K), unfused (`sqrt(d)/2`) vs SRAM-fused (`3 sqrt(d)/2`) `3x` Clos-Monarch roofline AI boost, chunked CE `B*N/T_chunk` logit savings, `int32` `1/3` rail savings, and certified `< 265 MB` T4 reversible VRAM floor. |

### 5. Track C1 — Training Process Accelerators (Negative Result: Keep `v5-Opt`)
- **Result:** No curvature, ridge, or MTP accelerator passed the dev selection rule (`COMBO = v5-Opt`). Across `240` held-out confirmation targets (`100%` recall everywhere), `v5-Opt` (`230/240` hits, `8.15B` FLOPs) beat every candidate on at least `210/240` paired comparisons: `BKFAC` `+13.48%`, `BSHAMP` `+45.66%`, `BPOLAR` `+4.33%`, `ALS` `+0.42%`, `MTP` `+13.20%`, `AdamW` `+2.48%` (though `AdamW` achieved the lowest Hard-V64 endpoint CE `2.3036` vs `2.3506`).
- **Large-scale overhead:** At `d = 8192, N = 4096`, `T = 4` refresh still adds `5.39%` FLOPs for `BKFAC` and `13.33%` for `BSHAMP`.

### 6. Track C2 — Compute-Reduction & `14`-GPU Rig (`2x 3090 + 12x MI50 + 768 GB RAM`)
- **`SEL-BWD` (Selective Backward):** Packed gradients matched masked full backward bit-for-bit (`0` diff across `69,848` coefficients), but keeping `42/64` (`65%`) head rows still executed `90-93%` of `F` and `G` row VJPs on deeper layers because the transposed prefix scan and causal successor scatter propagate nonzero cotangents back onto skipped prefix tokens (`+12.88%` certified FLOPs).
- **`REV-MoD` (Reversible Mixture-of-Depths):** Disqualified for causal next-token claims — sequence-wide top-`C` routing leaked future tokens (`3,093/5,120` prefix logit rows changed, `max delta = 2.347` in `78/80` fits; all non-MoD controls were strictly `0.0`).
- **`GROW` (Reversible Depth/Expert Homotopy):** Exact `0.0` logit/CE boundary change across all `160` lifts (using a ranking-only sibling deadband), `60/60` hits, `100%` endpoint recall, and `-36.47%` FLOPs to first hit (`53/60` wins), **but** `50/60` first hits occurred before growth (`L/2`); requiring the post-lift full-depth model to hit costs `+9.36%` overall (`-15.40%` on Hetero alone, `-20.7%` fixed-horizon work).
- **Exact rational `rig14` (`1.0x` C2 multiplier, `3.06 B/p` compressed state, `4K x 32` microbatches, `35%` sustained MFU, days per `100B` tokens):** `30B / 0.8B` active: `80.1d` FP16 pipe -> `59.9d` mixed pipe -> `55.3d` INT8 pipe; `30B / 3B` active: `214.8d` FP16 ping -> `131.3d` mixed ping (`152.7d` mixed pipe) -> `110.7d` INT8 ping; `80B / 1.5B`: `133.0d` mixed pipe (`128.1d` INT8 pipe); `90B / 3B`: `201.3d` mixed ping / `205.0d` mixed pipe (`179.7d` INT8 pipe). Above `90B` (`120B` / `180B`), FP32 host state OOMs and compressed GPU gradient accumulators overflow, forcing per-microbatch PCIe streaming (`1,892d` / `2,836d`).

### 7. Track D — `Chord v6` ("Option 2") Empirical Reality Check (`T0-T8` + Real Prose)
- **Full unsimplified `Chord v6` (`d = 32, L = 4, W = 16`, `286,636` 5-point FD coords `0` skips, `max rel err = 7.32e-7`):** Combines reversible two-rail shears, RoPE + zero-null sliding-window softmax, contractive `8x16` Gated Delta matrix memory (`a_t <= 0.995`) with chunked replay, discrete `S = 1` copy pointer with repeated contextual depth reads, and Monarch `F/G/Q/K` legs — tested against parameter-matched `Dense`, `v5`, `noWin`, `noDelta`, `noPtr`, `DenseQK`, `MonoRaw`, `Opt4`, `LSH`, and `noBoost`.
- **Verdict (Reject promotion to dense-attention substitute):**
  - **Bitwise modular-lattice rails are mandatory:** Floating-point reversibility failed all `36/36` `v6` basis probes (`delta = 0.70-2.18 > 1/8`, actual Frobenius error up to `14.4%` due to unit-norm `Q/K` sensitivity near zero), whereas `2^(-40)` unsigned modular-lattice rails recovered `1,051,392 / 1,051,392` rail words with `0` bit flips, `0` increment mismatches, and `0.0` VJP drift.
  - **Operator & architecture findings:** Contractive Gated Delta crushed `v5` scan and `Fix A` on `T6` 2x2 continuous regression (`0.000012` vs `1.59` at `90` deg; `0.25-0.38` vs `1.32-1.49` at `45` deg); trained `LSH` failed oldest-key survival (`18.4% / 16.0% / 11.3%` joint admission per depth); `DenseQK` beat Monarch `v6` on real prose (`-0.0215 / -0.0221` nats/byte, and `-0.0163 / -0.0154` vs same-`G` `MonoRaw`) matching the `T7` rank-1 slice obstruction; `noPtr` achieved the best real prose CE (`2.4136 / 2.4113` vs `v6` `2.4535 / 2.4536` and `Dense` `2.4625 / 2.5495` with `64.4%` fewer forward FLOPs at `512`) while sacrificing exact retrieval (`T1 46.9%`, `T5 25%`).
  - **Structural bugs & methodological caveat:** `T2` (`100%`) exploited a layer-0 pre-read shortcut (`B` read `C` before `A` queried `B`; reversing table order dropped `v6` to `50%`); `T5` failed true erasure because the immutable ID-successor cell retained pre-reset payloads on `100%` of reset probes (`3.473` logit shift vs `0.651` Dense and `0.027` `noPtr`); and on `T1-T5` + counterfactual prose, the small CPU budget (`128` 1-bit episodes / `32 KB` technical docs) left even the `Dense` positive control at chance (`T3 50%` near/far, `T2 50%`, `counterfactual 0/48` vs `v6 1/48`). Ready for multi-GPU scaling via [chord_v6_gpu_pilot.py](benchmarks/v6_semantic/chord_v6_gpu_pilot.py).

### 8. Phase 2 Colab Tesla T4 Head-to-Head (`Chord v6.1`, `O(d^(3/2))` Clos-Monarch)
- **Preflight & hardware reality (`c192538`, Tesla T4):** `T7` slice theorem verified (`2`-factor rank `1/4` residual `1.0` -> `3`-factor rank `4/4` residual `0.0`); chunkwise WY Gated Delta achieved **`26.2x` fwd / `34.5x` fwd+bwd** speedup (`max fwd err = 2.38e-7`); `int64` modular-lattice rails had **`0` bit flips** in both FP32 and AMP FP16 across all 4 variants; and enabling `--lattice-backward` at `d=256, L=6, batch=32, N=512` cut peak T4 VRAM **`6.25x`** (`7.37 GB -> 1.18 GB`, `cs=32`) for `+35%` step time.
- **T4 Synthetic Head-to-Head (`T1-T5`, `d=128, L=4`):** ALL FIVE models (`StdDense`, `RevDense`, `ChordV61`, `ChordV61_Mon2`, `ChordV61_NoPtr`) passed **`10/10` gates** (`0` skipped updates). Every `O(d^(3/2))` Chord arm used `3.2x-3.4x` fewer total params (`4.0x-5.33x` smaller `Q/K/V/O`) and cut `T5` reset leakage `2.2x-5.6x` (`NoPtr` `0.486` vs `StdDense` `2.710`).
- **T4 TinyStories & `96/160/400`-token counterfactuals (`1,500` steps = `24.58M` tokens, `d=256, L=6`):**
  - **Pointer ablation (reversing Track D's byte-level drag):** Removing the erasable `S=1` Copy Pointer (`ChordV61_NoPtr`, `-0.15%` params) **hurt** TinyStories PPL at both lengths (`11.648 -> 12.335` at `N=512`, `11.429 -> 12.140` at `N=1024`) and halved long-range directional retention (`-0.774 -> -0.322` at gap `400`). Even with zero pointer, pure `W=24` + Gated Delta still kept **`100/100`** consistent gap-400 retention (`-0.322`, `21.2σ`, `54x` `StdDense` `+0.006`).
  - **Honest short-context & kernel gaps:** At equal width `d=256`, `ChordV61` (`2.03M` total / `0.98M` body — **`4.93x` fewer non-embedding params** than `StdDense`'s `4.82M` body) landed at `N=512 PPL = 11.648` vs `StdDense 7.899`, and ran `3.94x` slower per step in eager PyTorch (T4 CUDA profile pinned `60%` of body time — `518.8 ms` — to unfused `16x16` `ClosMonarch` tiles + HBM transposes, `10.0x` slower than Dense SwiGLU `28.2 ms`).
  - **Length extrapolation & `400`-token memory retention:** On `N=512 -> 1024`, `StdDense` degraded `+35.7%` (`7.899 -> 10.722` PPL) while both `ChordV61` (`11.648 -> 11.429`, `-1.9%`) and `ChordV61_NoPtr` (`12.335 -> 12.140`, `-1.6%`) **improved**. Neither model had crossed the `2,500`-step agent-role inversion threshold (so gap `96` showed negative recency `ΔD`), **but** `StdDense` collapsed `27x` at gap `160` (`+0.051`) and vanished at gap `400` (`+0.006`; `+0.003` at `2,500` steps), whereas `ChordV61` preserved **`100/100`** consistent directional separation at gap `160` (`-1.216`) and gap `400` (`-0.774`, `31.5σ`). See [benchmarks/v6_1_colab/README.md](benchmarks/v6_1_colab/README.md) and [t4_v61_evidence.json](benchmarks/v6_1_colab/t4_v61_evidence.json).

### 9. Phase 2.3 Lean-Certified `Chord v6.3` & Residual Scalar Control (Colab Tesla T4, `6ab6319`)
- **`RevDense` residual scalar control (`5.87M`, `1,500` steps):** Changing ONLY `alpha = 1/sqrt(6) -> 1.0` cut `RevDense` `N=512` PPL from `8.351 -> 8.104` (erasing `55%` of the gap vs `StdDense` `7.899`) and jumped gap-96 role binding to **`66.0%` `both_agent` (`ΔD = +4.239`)**, while `N=1024` PPL degraded (`9.780 -> 11.096`) as out-of-range RoPE was no longer damped.
- **Lean-certified `ChordV63` (`alpha = 1.0`, `beta <= 1.5`, exact `1:1` Window/Delta RMS `0.0641 vs 0.0649`, factored gates, exact `k`-factor WD, `2.10M` / `1.05M` body — `4.58x` smaller body than `StdDense`):**
  - **Synthetic `10/10` gates restored (`0` skipped updates):** `T1 = 100%` (incl. `N=384`), `T2_rev = 100% / 100%`, `T3_near = 100% / 100%`, `T3_far = 97.85% / 95.70%` (`+6.05%` over `v6.2`), `T4 = 100% / 99.55% / 0%`, **`T5 reset_logit_shift = 0.343`** (`7.9x` cleaner than `StdDense` `2.710`, even beating `NoPtr` `0.486` with pointer active).
  - **TinyStories (`1,500` steps, `d=256, L=6`):** `N=512 PPL = 9.674` (`-1.97` PPL better than `v6.1`), **`N=1024 PPL = 9.475`** (improved `-0.20` PPL at `2x` length *even at `alpha = 1.0`*, beating both `StdDense` `10.722` and `RevDense alpha=1.0` `11.096`!), AND flipped **positive** on both gap-96 (`9.0%` `both_agent`, `ΔD = +0.269` vs `StdDense` `0% / -1.395`) and gap-160 (`8.0%` `both_agent`, `ΔD = +0.133` vs `StdDense` `5% / +0.051`). See [t4_v63_evidence.json](benchmarks/v6_1_colab/t4_v63_evidence.json).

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

Reproduce certified Python & C++17 benchmarks (exact command digests in each report):

```bash
python3 -B -Werror benchmarks/v5_opt/chord_v5_opt_benchmark.py --workers 4 audit
python3 -B -Werror benchmarks/v5_arch/chord_v5_arch_benchmark.py lock --stamp ea413b3550c6697aa0c54a78dc1b8b23796ed928481040887ad6952f669976d8
python3 -B -Werror benchmarks/v5_moe/chord_v5_moe_benchmark.py lock --workers 8
python3 -B -Werror benchmarks/train_accel_opt/train_accel_opt_benchmark.py audit --workers 4
python3 -B -Werror benchmarks/train_accel_compute/train_accel_compute_benchmark.py lock --workers 8
g++ -O3 -std=c++17 -fno-fast-math -Wall -Wextra -Werror benchmarks/v6_semantic/chord_v6_semantic.cpp -o /tmp/chord_v6_semantic && /tmp/chord_v6_semantic audit && rm -f /tmp/chord_v6_semantic
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
