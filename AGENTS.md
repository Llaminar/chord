# Chord Agent Engineering & Compute Standards (`AGENTS.md`)

All agents and contributors working in this repository MUST follow these rules without exception.

---

## North Star Goal

Every empirical observatory, Astra 6.3 (`xhigh`) Unified Hub-space Lean 4 formalization, Mechanical Bridge check, and Nsight-verified GPU megakernel in this repository serves **ONE unified scientific and engineering objective**:

1. **Empirically uncover — and then rigorously define in Lean 4 (`trustLevel = 0`) — what dense softmax attention really is and does inside trained LLMs:** its exact operator decomposition (sinks, local bands, low-rank smooth/associative tails, sparse high-selectivity retrieval peaks), spectral/entropy/circuit structure, regime-switching and reasoning-pivot dynamics, partition-function (`log Z`) coupling, and cross-layer composition laws.
2. **Construct a clean, certified, structure-preserving mathematical bridge (transport functor with tight upper and lower error bounds) that maps dense softmax attention cleanly onto the Chord Pareto-Hub architecture** — preserving capabilities across domains, long contexts, and free-generation reasoning with zero hand-waving and zero unverified heuristics.
3. **Whole-Project Guideline — Universal Horizon (`0 → 1M+`), Model-Agnostic Universal Hub Generality & Proof-to-Code Faithfulness:** Every mathematical remediation, Lean 4 theorem (`trustLevel = 0`, Unified Hub space `HubSpec`), Mechanical Bridge specification, and CUDA/Triton/Python kernel across this project MUST:
   - **Deliver a single, uniformly robust universal horizon regime from `0` to `1M+` tokens (`T ∈ [1, 1,048,576+]`, all tree levels `lvl = 0..16+`, all `7` UniversalHub families)** — **NEVER** regressing `32K–1M+` NIAH, attention accuracy, retrieval survival, or closed-cell mass stability to save a lower context regime (nor regressing short/mid context to tune `32K–1M+`).
   - **Be generic, model-agnostic, and adapt automatically to any architecture — ZERO model-specific hardcoding anywhere:** NEVER hardcode model-specific `rope_theta`, `head_dim`, `rotary_dim` / `partial_rotary_factor`, RoPE scaling (YaRN/NTK/Linear/Llama3), `num_heads` / GQA ratios, layer indices, or EOS token IDs in proofs, kernels, or runtime code. Formalize over arbitrary Universal Hub parameters (e.g., general per-plane frequency spectra `omega : Fin m -> R`, naturally subsuming arbitrary `rope_theta`, YaRN/NTK scaling, partial RoPE `omega_j = 0`, and NoPE) and derive all kernel tables/cutoffs dynamically from the loaded model's config/buffers (`rotary_emb.inv_freq`, `generation_config`, Rule 6 calibrated per-head budgets).
   - **Be implemented faithfully to the proofs:** Every GPU kernel and runtime path MUST faithfully implement the exact formulas, positivity/zero-slack invariants, unspun RoPE band definitions, and capacity bounds proved in Lean 4 — zero unproved heuristic drift or silent regime clamps that violate proved hypotheses at long horizons (enforced jointly by `ExportSpecs.lean`, `check_lean_python_bridge.py`, and Rule 7 `0 → 1M` empirical/CUDA non-regression gates).

**Execution discipline:** Always ground investigations in live real-checkpoint GPU observations first (Section 2, Stage 1), hold premature formal definitions until live empirical anatomy lands, then punt the complete empirical dataset to **Astra 6.3 (`xhigh`)** to derive the rigorous mathematical definition and clean `Dense → Chord` transport bridge once in Unified Hub space (`HubSpec`).

---

## 1. Non-Negotiable GPU Compute, Roofline & Monitoring Policy (Zero Exceptions)

### Rule 1 — GPU-Exclusive Numerical Compute & Explicit CPU Justification
- **ALL numerical operations MUST take place exclusively on GPU.**
- **ANY CPU operation MUST be explicitly justified to the user** (including in status updates, review reports, and PR/commit summaries). CPU numerical operations are slow and waste compute time.
- Permitted CPU-only work is strictly limited to:
  1. Pure-metadata / control-plane orchestration (CLI parsing, SHA-256 provenance hashing, exact integer byte/param ledgers, strict RFC-8259 JSON serialization at stage boundaries, POSIX file/safetensors I/O orchestration).
  2. Lightweight deterministic CI/unit-test verification (`tests/`, `--self-test`, `--smoke`, Lean 4 builds/audits, `ruff`, license/file-limit gates) explicitly labeled `synthetic_verification_only: true`.
- **GPU-First Verification Policy (Never Burn 30+ Min in `TRITON_INTERPRET=1` CPU When Warm GPUs Are Idle):** Whenever an idle warm `NVIDIA L4` (or `A100`) is available, execute Triton/CUDA kernel tests, `run_kernel_self_test_v80("cuda")`, `compute-sanitizer --tool memcheck`, Nsight profiling, and heavy pytest/coverage verification natively on the live GPU (seconds instead of 30–45 min on CPU `TRITON_INTERPRET=1`). Reserve CPU `TRITON_INTERPRET=1` strictly for tiny CI-sized checks or when zero live GPUs are available.
- Real-model / live-checkpoint entrypoints (`--live-hf`, benchmark runners) MUST fail closed (`RC != 0`) if CUDA is unavailable rather than silently falling back to CPU.

### Rule 2 — Mandatory Nsight-Informed `NVIDIA L4` Hardware Roofline Pass (`>= 85%` Target) & Pre-Run Hidden-CPU-Bound Audit
- **EVERY kernel and GPU pipeline MUST receive a hardware roofline optimization pass for `NVIDIA L4` targeting `>= 85%` of its limiting hardware ceiling** (HBM bandwidth `300 GB/s`, BF16 Tensor Core `121 TFLOPS`, FP32 `30.3 TFLOPS`, or FP64 `0.473 TFLOPS`) **BEFORE running — informed by real Nsight profiling (`ncu` + `nsys`), NEVER guessed from analytical back-of-the-envelope estimates alone — no exceptions.**
- **EVERY codebase/module MUST be audited explicitly for hidden CPU-bound work and remediated BEFORE launching any GPU run — no exceptions.**
- **Reference `NVIDIA L4` (Ada AD104) Hardware Roofline:**

| Metric | NVIDIA L4 Spec | Implication for Kernels & Pipelines |
|---|---:|---|
| HBM Bandwidth | `300 GB/s` | Fuse elementwise/gather/recurrence chains in SRAM/Triton; never materialize redundant `[B, H, T, T]` or `[N, V]` buffers. |
| FP8 Tensor Core | `242 TFLOPS` | Use when quantization bounds permit with Tensor-Core-aligned `>= 16` tiles. |
| BF16 / FP16 Tensor Core | `121 TFLOPS` | Default target (`tl.dot` / cuBLAS TC, `>= 16` tiles) saturating all `58` SMs. |
| TF32 Tensor Core | `60.5 TFLOPS` | Use for high-dynamic-range FP32-input matrix contractions when BF16 precision is insufficient. |
| FP32 CUDA Core | `30.3 TFLOPS` | Use for non-matrix elementwise/accumulation ops; prefer TC `tl.dot` for matrix contractions. |
| FP64 (`1:64` Ada native / Ozaki TC) | `0.473` native / `~3–6` Ozaki TC TFLOPS | Reserve native FP64 strictly for tiny `[r, r]` / `[N_cal, N_cal]` solves or certificates (`O(1 ms)`); use Ozaki Tensor-Core FP64 GEMM for bulk FP64 matrix products. |
| Python/CUDA Launch Overhead | `~15–25 µs / launch` | Eliminate eager Python `for t`, `for cand`, `for group`, and scalar `for j` loops via fused Triton kernels or vectorized batched ops. |

- **Mandatory Pre-Run Hidden-CPU-Bound Checklist (Audit & Remediate Before Launch):**
  1. **Zero eager Python dispatch loops over tokens/candidates/columns:** Replace `for t in range(T)`, `for cand`, `for g_idx`, or scalar `for j in range(N)` loops with fused **Triton** kernels or batched GPU GEMMs/scans (keep pure-PyTorch fallback only for CPU / `FakeTensorMode` / FP64 reference tests).
  2. **Zero mid-loop host syncs or CPU tensor factories:** No `.item()`, `.tolist()`, `.cpu()`, `.numpy()`, `int(tensor)`, `bool(tensor)`, or `aten.lift_fresh` inside hot GPU paths; verify across all 4 dtypes (`BF16`, `FP16`, `FP32`, `FP64`) under `FakeTensorMode(device="cuda:0")` with `0` traps.
  3. **Zero dynamic-shape / host-blocking ops:** No `aten.nonzero` / boolean-mask compaction (`x[mask]`) inside hot GPU loops; use static-shape masked algebra (`torch.where`, masked multiplication).
  4. **Zero algorithmic waste:** No `O(L²)` redundant full-model forwards when single-pass layer-local streaming or prefix-cached suffix evaluation is mathematically equivalent; use exact SDPA fast-paths whenever capacity bounds are inactive.
  5. **Nsight-Measured `>= 85%` Roofline Gate (`ncu` + `nsys`, Not Guesses):** Profile kernels directly on the target `NVIDIA L4` with **Nsight Compute (`ncu`)** (achieved DRAM/HBM bandwidth %, SM compute throughput %, occupancy, register/local-memory spills, warp stalls) and **Nsight Systems (`nsys`)** (exact kernel launch count, launch gaps, CUDA Graph replay timeline); optimize kernels to hit **`>= 85%` of their limiting L4 hardware ceiling** (HBM `300 GB/s`, BF16 `121 TFLOPS`, FP32 `30.3 TFLOPS`, or FP64 `0.473 TFLOPS`). For any kernel that is structurally sequential or dependency-bound below `85%`, explicitly document the exact `ncu` warp-stall and occupancy bottleneck and maximize fusion/CTA parallelism before sign-off. If a sandbox/Colab container restricts `ncu` CUPTI hardware performance counters (`ERR_NVGPUCTRPERM`), report that restriction transparently, capture `nsys profile` timeline + `ptxas`/`--resource-usage` register & spill stats + CUDA-event effective GB/s & TFLOPS, and **NEVER present unmeasured analytical guesses as measured roofline compliance**.

### Rule 3 — Periodic Live GPU-Utilization Monitoring & Immediate Stop-and-Fix
- **Periodically monitor every long-running GPU job** (`nvidia-smi` SM utilization %, HBM allocated, host CPU %, and measured ms/step vs L4 roofline) to verify sustained high GPU utilization and zero CPU-bound bottlenecks.
- **Any discovered CPU-bound operation means the run STOPS IMMEDIATELY** (kill the CPU-bound worker process while keeping the warm L4 runtime alive), **and the fix is implemented, verified for numerical parity and GPU purity, and audited before restarting.** Never let a CPU-launch-bound or low-utilization job burn hours on a GPU.

### Rule 4 — Graph-Captured, Resident Megakernels (1–2 Launches Max)
- **GPU kernels MUST be graph-captured, resident megakernels that complete their logical work in 1–2 launches (or 1 CUDA Graph replay) — NEVER dozens or hundreds of fragmented launches.**
- **Persistent / Resident Execution:** Hold recurrent state, online-softmax accumulators, and tile intermediates permanently in GPU registers/SRAM across tiles and steps with zero unnecessary HBM round-trips (e.g., fused Triton megakernels collapsing sinks, local windows, branch-and-bound / WY recurrences, reductions, and certificates into a single launch).
- **CUDA Graph Capture & Replay (`torch.cuda.CUDAGraph`):** Capture repeated layer, decode, prefill, calibration, and double-buffered streaming pipelines into static-shape CUDA Graphs with static input/output buffers so host dispatch collapses to a single graph replay (preserving clean automatic fallback on CPU, `FakeTensorMode`, and FP64 reference tests).
- **Mandatory Nsight Pre-Run Verification (`>= 85%` Target):** Every L4 roofline audit MUST explicitly verify launch count (`1–2` launches / `1` graph replay per logical stage), launch gaps, register/local-memory spills, and **`ncu`-measured `%` of limiting L4 hardware ceiling (target `>= 85%`; document exact `ncu` warp-stall/occupancy limits and maximize fusion/CTA parallelism for any structurally sequential kernel below `85%`)** via **`ncu` + `nsys`** (with transparent reporting + `nsys` / `ptxas` / CUDA-event fallback only if CUPTI returns `ERR_NVGPUCTRPERM`).

### Rule 5 — Tensor-Core-First Kernel Authorship & Mandatory Ozaki FP64 Emulation
- **All GPU kernels MUST use Tensor Cores unless mathematically impossible.**
- **Mandatory cuBLAS Ozaki FP64 Tensor-Core Emulation on Ada / `NVIDIA L4` (`cc=8.9`):** Every live GPU workload, CLI launcher, and Nsight benchmark MUST export `CUBLAS_EMULATE_DOUBLE_PRECISION=1` and `CUBLAS_EMULATION_STRATEGY=performant` in the process environment **BEFORE importing `torch` or initializing CUDA/cuBLAS**, routing FP64 GEMMs/Grams/Schur complements onto Tensor Cores (`~3–6 TFLOPS`) instead of Ada's `1:64` native FP64 pipe (`0.473 TFLOPS`), and record both settings in `run_provenance.py`.
- Every matrix multiplication, attention `QK^T` / `PV`, Gram accumulation, Cholesky Schur complement, or structured linear contraction MUST target **NVIDIA L4 Tensor Cores** — via Triton `tl.dot` with Tensor-Core-aligned `>= 16` tile dimensions, cuBLAS Tensor Core GEMMs (`BF16`/`FP16` `121 TFLOPS`, `TF32` `60.5 TFLOPS`, `FP8` `242 TFLOPS`), or Ozaki Tensor-Core-emulated FP64 GEMM (`~3–6 TFLOPS`) — and verify Tensor Core pipe utilization directly via **`ncu`**.
- **Explicit Justification for Non-Tensor-Core Kernels:** Only operations where Tensor Core execution is mathematically impossible (e.g., pure elementwise reductions, strictly scalar recurrences, or non-matrix tridiagonal QR/Givens rotations) may run on non-Tensor-Core pipes, and MUST be explicitly justified in the kernel's Nsight roofline report.

### Rule 6 — Mandatory Sensitivity-Weighted Per-Head Adaptive Attention Budgeting (`Module #61` Law)
- **NO hardcoded uniform static page/split caps in production Chord attention kernels or transpiled checkpoints.** Per formally verified Module `#61` (`Chord/AttentionAccuracyAndScalingLawV80.lean`: `optimalHeadBudget`, `chordOptimalAllocationStochastic`), uniform budgeting wastes compute on flat/low-sensitivity heads while starving high-sensitivity retrieval and reasoning-pivot heads.
- **4-Layer Permanent Enforcement (Zero Silent Regressions):**
  1. **Formal Spec & Mechanical Bridge:** Export Module `#61`'s continuous/discrete optimal allocation law (`B_{ℓ,h} ∝ (J_{ℓ,h} C_{ℓ,h})^{1/(p+1)}`, exponent `p`, floor `B_min`, total budget `B_total`) via `scripts/ExportSpecs.lean` into `benchmarks/v7_0_transport/_lean_certified_specs.json` and enforce it in `scripts/check_lean_python_bridge.py`.
  2. **Transpiler Calibration & Fail-Closed Provenance:** Every Chord attention transpiler (`hub_compiler/`, `transpile_recipe/`, `dense_bridge_decode/`, `qwen4_moe_transpile/`) MUST compute and serialize a calibrated GPU-resident `head_budget_schedule: int32[L, H]` (with `(J_{ℓ,h}, C_{ℓ,h}, p)` provenance) inside its manifest/config. Any uncalibrated uniform fallback MUST explicitly stamp `budget_policy = "uniform_uncalibrated_fallback"`, which MUST fail locked long-context and production certification gates (`budget_policy == "lean_m61_sensitivity_optimal"` required).
  3. **Mandatory Resident Kernel ABI & Self-Test:** Resident attention kernels (Phase 2A/2B `K1`+`K2` and Phase 2C megakernels) MUST accept a GPU-resident `head_budgets_ptr` (`int32[L, H]`, 1 scalar register load per `(layer, head)` block; fixed-capacity `physPool`; zero extra launches, zero host syncs, 100% CUDAGraph-compatible) plus lightweight zero-sync end-of-sequence diagnostic counters (per-head competitor counts, max closed-cell width, certified residual mass).
  4. **CI & Self-Test Invariants:** `run_kernel_self_test_v80` MUST verify heterogeneous per-head budgets (e.g. `[1, 8, 2, 16]`) pass eager/CUDAGraph parity and numerical batch invariance; unit/CI tests MUST verify the `#61` allocator strictly outperforms uniform allocation on a heterogeneous-sensitivity witness.

### Rule 7 — Mandatory `0 → 1M+` Universal Horizon Regime, Model-Agnostic Adaptation & Proof-to-Code Faithfulness (Whole-Project Guideline)
- **Implements North Star Pillar 3 across every kernel, compiler pass, and benchmark:** Every attention/retrieval remediation MUST produce a **single uniformly robust universal horizon regime across `0 → 1M+`** (`T ∈ [1, 1,048,576+]`, tree levels `lvl = 0..16+`, all `7` UniversalHub `HubSpec` families), adapt automatically to **any model's config/frequency spectrum** (arbitrary `rope_theta`, YaRN/NTK/Llama3 scaling, partial RoPE `omega_j = 0`, NoPE, arbitrary `head_dim`/GQA/layer count — **ZERO hardcoded model constants anywhere**), and MUST be **implemented faithfully to the exact formulas and invariants proved in Lean 4** (zero unproved heuristic shortcuts, zero silent clamps that violate proved hypotheses at `32K–1M+`).
- **NEVER regress `32K–1M+` NIAH, retrieval survival, or closed-cell mass stability to save a lower context regime (`2K–16K`)**, and never degrade short/mid context (`2K–16K`) when tightening `32K–1M+`.
- **Zero Shortcuts / Zero Horizon-Specific Band-Aids:** NEVER accept or present a constant-bump or single-length workaround (e.g., doubling a fixed `beam_width` just to push a `64K` cliff out to `128K`, or tuning a heuristic threshold to pass one context length/depth) as a solution. Every proposed fix MUST pass a **scaling-asymptotics sanity check** across `0 → 1M+` (showing the exact geometric or information-theoretic root cause is eliminated uniformly as `T → 1M+`, not merely shifted by `2×`).
- **Formal Lean 4 Requirement:** Every attention/retrieval remediation module (`#63`, `#64`, ...) MUST prove uniform `0 → 1M+` model-agnostic guarantees in UniversalHub space: (1) zero constant positive slack on wide-cell `m_cert` up to `T = 1M+` (zero phantom mass drowning), (2) uniform `1 <= n_u <= 1,048,576+` convex-hull boundedness (`w_i >= delta > 0`, `||o_full|| <= M_u`) for any value tilt `beta_u`, (3) general frequency-spectrum unspun RoPE band validity (`S_slow(span) = {j | omega_j * span < pi/2}` over arbitrary `omega : Fin m -> R`, dynamically computed from model `inv_freq` / `rope_theta` / `partial_rotary_factor`, never hardcoding `1e6` or clamping into full-turn spun planes at `512K–1M+`), and (4) exact `1M+` tree-capacity admissibility (`L = 16`, `BLOCK_F = 128`, `0` spills, `0` `.f64`).
- **Empirical Non-Regression Gate:** No attention/retrieval fix is accepted unless verified faithfully against the Lean spec across BOTH short/mid (`2K / 4K / 8K / 16K`) AND long/ultra-long (`32K / 64K / 128K` live L4 + `256K / 512K / 1M` CUDA/unit stress across multiple `rope_theta` / partial-RoPE / `head_dim` configs) with zero `32K–1M+` regression.

---

## 2. The Closed-Loop "Hybrid Loop" Process (Mandatory Research & Optimization Protocol)

Every algorithmic, architectural, and compiler improvement — and every newly studied phenomenon, capability, or failure mode (e.g., reasoning traces, multi-script vocabularies, dense→hybrid circuits, skill transfer) — MUST follow Chord's **empirical-first Hybrid Loop**. **Never guess an abstract Lean representation first.**

1. **Stage 1 — Empirical Mechanistic Investigation FIRST (Real Checkpoints on GPU):** Never posit an abstract mathematical model ahead of the silicon evidence. Run instrumented live real-checkpoint experiments under Section 1 (Rules 1–5 + full `src/chord_v80/hub/run_provenance.py` metadata) to discover what the phenomenon actually *is* inside the model: internal representations, layer-by-layer subspaces and spectra, causal activation/component swaps, state-vs-compute attribution, and logit-margin / on-policy trajectory dynamics.
2. **Stage 2 — Grounded Representation in Unified Hub-Space Lean 4 (`trustLevel = 0`, Punted to Astra 6.3 `xhigh`):** Punt the empirically observed mechanism to **Astra 6.3 (`xhigh`)** — with **explicit license to challenge assumptions, simplify constructions, tighten bounds, or improve on any proposed idea from ATG first principles if it can do better** — to construct a mathematically faithful representation **ONCE in Unified Hub space** (`HubSpec`, `ready H = true`), inherited **transitively across all architectures** via `ParetoHub.readyLedger` (zero ad-hoc per-model proofs).
3. **Stage 3 — Prove Optimal Preservation/Remediation, Error Bounds & Sync Bridge:** Have **Astra 6.3 (`xhigh`)** derive, prove, and independently verify matching upper and lower bounds, regression obstructions, and constructive optimal preservation/remediation theorems in Lean 4 (`trustLevel = 0`), then re-export `benchmarks/v7_0_transport/_lean_certified_specs.json` via `scripts/ExportSpecs.lean` and pass all 4 gates of `scripts/check_lean_python_bridge.py --require-lean --verify-exe-binaries`.
4. **Stage 4 — Preregistered Forecasts, Modular Megakernels & Independent Audit:** Lock quantitative pass/fail forecasts *before* launching any live run; punt any hard architectural or algorithmic design decision to **Astra 6.3 (`xhigh`)** (with license to improve on proposed designs); implement the optimal remediation cleanly under `src/chord_v80/` (`<= 600` L/file, `>= 90%` line & branch coverage, `0` `# pragma: no cover`, `0` `ruff` errors, 4-dtype `FakeTensorMode` purity, L4 roofline resident megakernels + `CUDAGraph`); clear independent Astra 6.3 (`xhigh`) audit before live launch.
5. **Stage 5 — Honest Live Verification & Closed-Loop Iteration:** Evaluate on real held-out checkpoints against the preregistered forecasts and protected-capability regression gates (rolling back on any regression without silent drift). Feed any remaining optimality gap or newly uncovered failure mode directly back into **Stage 1** until the certified lower bound or target gate is achieved.

---

## 3. Formal Proofs, Real-Domain Review Scope & Mechanical Lean ↔ Python Bridge

- **Mandatory Punt to Astra 6.3 (`xhigh`) for ALL Lean & Hard Mathematical/Architectural Design:** Every Lean 4 derivation, representation, bound, and proof — as well as any hard architectural or algorithmic design decision — MUST be punted to **Astra 6.3 (`xhigh`)** with **explicit license to challenge assumptions, tighten bounds, simplify constructions, or improve on any proposed idea from ATG first principles if it can do better**, followed by independent **Astra 6.3 (`xhigh`)** verification before wiring into [Chord.lean](Chord.lean) or live code.
- **Lean 4 Hygiene (`trust=0`):** Every theorem in [Chord.lean](Chord.lean) and `Chord/*.lean` MUST compile cleanly under `lake build --wfail`, `lake lint`, `lake test`, and `lake env lean --trust=0 -DwarningAsError=true Chord.lean` with zero `sorry`, zero `admit`, zero `unsafe`, and axioms restricted to `{propext, Classical.choice, Quot.sound}`.
- **Unified / Hub-Space Transitive Proofs:** Connect architecture, compression, retrieval, calibration, and transport theorems compositionally through the shared hub/unified interfaces rather than isolated toy lemmas.
- **Mechanical Bridge Gate:** Whenever Lean specs or Python ledgers change, re-export `benchmarks/v7_0_transport/_lean_certified_specs.json` via `lake exe chord_export_specs` and verify `scripts/check_lean_python_bridge.py --require-lean --verify-exe-binaries` passes all 4 gates (spec freshness + `trust=0` provenance, exact ledger parity, differential oracle fuzzing via `chord_oracle`, and AST theorem citations).
- **Real-Domain Blocking Scope for Lean 4 & Gate 5 Astra Reviews (Mandatory — Zero Scope-Creep Treadmills):**
  - **Lean 4 / Formal Review — Strict Blocking FAIL (Zero Compromise):** Any `sorry`/`admit`/`unsafe`/`partial`/custom axiom; any failure of `--trust=0`, `-DwarningAsError=true`, `15/15` Batteries linters, `audit.lean`, `leanchecker`, or the Mechanical Bridge; any mathematically unsound or vacuous theorem (unsatisfiable hypotheses, tautologies, broken AST/operational correspondence on declared witnesses, or missing 7-architecture `HubSpec` instantiation); or any overstated empirical/hardware claim presented as formally proved.
  - **Lean 4 / Formal Review — Non-Blocking Advisory Only (Log Transparently, Do NOT Fail Review):** Speculative scope expansion beyond the module's declared mathematical contract, stylistic proof refactors, cosmetic naming preferences, or optional strengthening suggestions once every required theorem, witness, and transitive `HubSpec` instantiation is non-vacuously proved at `trustLevel = 0`.
  - **Python & Kernel Gate 5 Astra Review — Strict Blocking FAIL (Zero Compromise):** All CUDA/Triton kernel memory safety, OOB, shape/rank/device validation, `0/0/0` stack/spill bytes on `sm_80`/`sm_89`, `0` `.f64` where forbidden, `mma.sync` Tensor Core compliance, CUDAGraph/stream/workspace ownership & split-K sync ordering, causality & masking (nonfinite `V` isolation, validity holes, cross-slab consistency), Rule 6 `HEAD_BOPEN_ptr` ABI on K1 & K2, `0` 4-dtype `FakeTensorMode` traps, genuine `transformers` parity, strict RFC-8259 JSON + `run_provenance.py`, `--live-hf --device cpu RC=1`, `<= 600` L `src/` / `<= 3,000` L tests / `<= 120` chars, `>= 90%` zero-`transformers` line & branch coverage, `ruff 0`, exact AGPL headers, and numerical/scientific soundness across realistic neural ranges (`[1e-12, 1e12]`, normal logits in `[-1e4, +1e4]`, real LLM/benchmark traces, honest model byte accounting, and real-domain guard mutations).
  - **Python & Kernel Gate 5 Astra Review — Non-Blocking Advisory Only (Log Transparently, Do NOT Fail Review):** Out-of-domain synthetic exponent/subnormal torture (`< 1e-100` or `> 1e100`, e.g., `2^-600`/`2^+600`, `1e-312` lambda, `1.5e-323` subnormal KL, `2^120` Double-Double spans, `1e308` extreme logits unless causing an actual crash/OOB/NaN leak on realistic FP16/BF16/FP32/normal-FP64 paths), synthetic `2^±38`/`2^-47` 106-bit Double-Double cancellation puzzles, synthetic 1-ULP `nextafter` tie-breakers, obscure malformed nested-punctuation/regex fuzzes (e.g., `(4)/(-(0))`, `#### -**$42**`, `2048`-deep malformed strings), synthetic anti-cheat spy micro-variants (`as_strided`/`view(uint8)`/`_foreach_copy_`/subnormal-underflow spy escapes), and mutation survivors protecting only those non-core paths. **Anti-Treadmill Rule:** Once a package's real-world ML/CUDA correctness, memory safety, and coverage gates are green, do NOT iterate past 2 audit rounds chasing micro-optimizations or contrived edge cases — log advisories transparently, PASS & seal, and maintain forward velocity.

---

## 4. Modular Python Architecture & Mandatory Quality Gates

- **PEP 621 `src/` Layout:** Production Python library code lives in `src/chord_v80/` (configured in [pyproject.toml](pyproject.toml)); decoupled unit tests live in `tests/`; entrypoints under `benchmarks/v7_0_transport/` for refactored modules MUST stay thin backward-compatible facades (`< 250` lines) with `src/` path fallback and zero `pytest` dependency.
- **File Line Limits (`scripts/check_file_limits.py`):**
  - Hard cap: **`<= 3,000` lines/file** across the repository (never exempt under `src/`, `tests/`, `scripts/`, or any new file; existing legacy monoliths in `scripts/.legacy_line_limits.json` are strictly non-growing and removed permanently when refactored).
  - Modular library target: **`<= 600` lines/file** for every module under `src/chord_v80/`.
- **Python Linting (`ruff`):** `ruff check src tests scripts` plus all refactored facades MUST pass with **`0` errors** (`line-length = 120`, `select = ["E", "F", "W", "B", "I", "UP"]` per [pyproject.toml](pyproject.toml)).
- **Honest `>= 90%` Line AND `>= 90%` Branch Coverage (`scripts/check_coverage_gate.py`):**
  - EVERY module under `src/chord_v80/` AND the combined package total MUST pass **`>= 90.0%` line coverage AND `>= 90.0%` branch coverage** (`branch = true` over `tests/`).
  - **GPU-First Execution:** Whenever an idle warm GPU (`NVIDIA L4` / `A100`) is live, run Triton/CUDA kernel suites and heavy PyTorch pytest/coverage gates directly on the live GPU (seconds instead of 30–48 min of CPU `TRITON_INTERPRET=1` or single-core PyTorch loops). Only fall back to local CPU for `< 2 min` lightweight suites or when zero GPUs are available.
  - **ZERO `# pragma: no cover` (or equivalent exclusion comments)** anywhere in `src/chord_v80/`. Unit tests and `--self-test` harnesses live in `tests/`, never inline in `src/chord_v80/`.
- **Strict Pre-Commit & CI Compliance:** Always commit through the unmodified [.githooks/pre-commit](.githooks/pre-commit) hook (`git config core.hooksPath .githooks`) — **never bypass with `--no-verify`**. Confirm both `Chord CI` ([lean.yml](.github/workflows/lean.yml)) and `Chord Python CI` ([python.yml](.github/workflows/python.yml)) are 100% green after pushing.

---

## 5. Licensing, Evidence Integrity & Live GPU Hygiene

- **AGPL-3.0-or-later Headers (`scripts/check_license_headers.py`):** Every source file (`.py`, `.lean`, `.sh`, `.yml`, `.yaml`, `.toml`, `.cu`, `.cuh`, `.cpp`, `.c`, `.h`, `.hpp`, `pre-commit`) MUST carry the exact 4-line GNU `AGPL-3.0-or-later` header pointing to `https://github.com/Llaminar/chord`.
- **Strict RFC-8259 Evidence & Brutal Honesty:**
  - All archived empirical JSON artifacts MUST pass strict RFC-8259 parsing (`allow_nan=False`, zero `NaN`/`Infinity`) with exact SHA-256 and hardware provenance.
  - Never conflate `--smoke`, synthetic miniature models, or CPU tests with real pretrained checkpoint GPU results, and never present unmeasured analytical roofline guesses as Nsight-measured `ncu`/`nsys` compliance (always report `ERR_NVGPUCTRPERM` restrictions transparently if CUPTI counters are blocked). Report failures, regressions, and boundary conditions transparently.
- **Frozen Paths:** Never edit frozen legacy baselines (`benchmarks/v6_6_colab/`, `optim_chord_v67.py`, `healing_engine_v70.py`) or cleared Lean proofs unless explicitly authorized.
- **Keep Warm L4 Runtimes Alive:** When stopping a job or finishing a benchmark on a Colab `NVIDIA L4`, kill only the Python worker PID and keep the warm L4 VM alive between queued runs rather than tearing down and reprovisioning the GPU.

---

## 6. Quick Verification Commands

```bash
# License headers, <= 3,000-line file limits, and Markdown integrity
python3 -B -Werror scripts/check_license_headers.py
python3 -B -Werror scripts/check_file_limits.py
python3 -B -Werror scripts/check_readme_markdown.py README.md AGENTS.md docs/formal_proofs.md docs/historical_versions.md scripts/reproduce/README.md

# Python lint (0 errors) and >= 90% line & branch coverage gate (0 '# pragma: no cover')
# NOTE: Run Triton/CUDA and heavy PyTorch test/coverage suites on a live warm GPU (L4/A100) whenever available!
uvx ruff check src tests scripts
uv run --no-project --with pytest --with coverage --with torch --with numpy \
  python3 -B -Werror scripts/check_coverage_gate.py --quiet-pytest

# Lean 4 strict verification & Mechanical Lean <-> Python Bridge
lake build --wfail && lake build --wfail chord_export_specs chord_oracle && lake lint && lake test
lake env lean --trust=0 -DwarningAsError=true Chord.lean
uv run --no-project --with torch --with numpy \
  python3 -B -O -Werror scripts/check_lean_python_bridge.py --require-lean --verify-exe-binaries

# On target NVIDIA L4: ALWAYS export Ozaki FP64 TC emulation BEFORE CUDA/cuBLAS init
export CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=performant
ncu --set roofline --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum -- python3 <kernel_bench.py>
nsys profile --stats=true --cuda-graph-trace=node -o l4_profile python3 <kernel_bench.py>
```
