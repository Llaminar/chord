# Chord Agent Engineering & Compute Standards (`AGENTS.md`)

All agents and contributors working in this repository MUST follow these rules without exception.

---

## North Star Goal

Every empirical observatory, Astra 6.3 (`xhigh`) Unified Hub-space Lean 4 formalization, Mechanical Bridge check, and Nsight-verified GPU megakernel in this repository serves **ONE unified scientific and engineering objective**:

1. **Empirically uncover — and then rigorously define in Lean 4 (`trustLevel = 0`) — what dense softmax attention really is and does inside trained LLMs:** its exact operator decomposition (sinks, local bands, low-rank smooth/associative tails, sparse high-selectivity retrieval peaks), spectral/entropy/circuit structure, regime-switching and reasoning-pivot dynamics, partition-function (`log Z`) coupling, and cross-layer composition laws.
2. **Construct a clean, certified, structure-preserving mathematical bridge (transport functor with tight upper and lower error bounds) that maps dense softmax attention cleanly onto the Chord Pareto-Hub architecture** — preserving capabilities across domains, long contexts, and free-generation reasoning with zero hand-waving and zero unverified heuristics.

**Execution discipline:** Always ground investigations in live real-checkpoint GPU observations first (Section 2, Stage 1), hold premature formal definitions until live empirical anatomy lands, then punt the complete empirical dataset to **Astra 6.3 (`xhigh`)** to derive the rigorous mathematical definition and clean `Dense → Chord` transport bridge once in Unified Hub space (`HubSpec`).

---

## 1. Non-Negotiable GPU Compute, Roofline & Monitoring Policy (Zero Exceptions)

### Rule 1 — GPU-Exclusive Numerical Compute & Explicit CPU Justification
- **ALL numerical operations MUST take place exclusively on GPU.**
- **ANY CPU operation MUST be explicitly justified to the user** (including in status updates, review reports, and PR/commit summaries). CPU numerical operations are slow and waste compute time.
- Permitted CPU-only work is strictly limited to:
  1. Pure-metadata / control-plane orchestration (CLI parsing, SHA-256 provenance hashing, exact integer byte/param ledgers, strict RFC-8259 JSON serialization at stage boundaries, POSIX file/safetensors I/O orchestration).
  2. Lightweight deterministic CI/unit-test verification (`tests/`, `--self-test`, `--smoke`, Lean 4 builds/audits, `ruff`, license/file-limit gates) explicitly labeled `synthetic_verification_only: true`.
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

---

## 2. The Closed-Loop "Hybrid Loop" Process (Mandatory Research & Optimization Protocol)

Every algorithmic, architectural, and compiler improvement — and every newly studied phenomenon, capability, or failure mode (e.g., reasoning traces, multi-script vocabularies, dense→hybrid circuits, skill transfer) — MUST follow Chord's **empirical-first Hybrid Loop**. **Never guess an abstract Lean representation first.**

1. **Stage 1 — Empirical Mechanistic Investigation FIRST (Real Checkpoints on GPU):** Never posit an abstract mathematical model ahead of the silicon evidence. Run instrumented live real-checkpoint experiments under Section 1 (Rules 1–5 + full `src/chord_v80/hub/run_provenance.py` metadata) to discover what the phenomenon actually *is* inside the model: internal representations, layer-by-layer subspaces and spectra, causal activation/component swaps, state-vs-compute attribution, and logit-margin / on-policy trajectory dynamics.
2. **Stage 2 — Grounded Representation in Unified Hub-Space Lean 4 (`trustLevel = 0`, Punted to Astra 6.3 `xhigh`):** Punt the empirically observed mechanism to **Astra 6.3 (`xhigh`)** — with **explicit license to challenge assumptions, simplify constructions, tighten bounds, or improve on any proposed idea from ATG first principles if it can do better** — to construct a mathematically faithful representation **ONCE in Unified Hub space** (`HubSpec`, `ready H = true`), inherited **transitively across all architectures** via `ParetoHub.readyLedger` (zero ad-hoc per-model proofs).
3. **Stage 3 — Prove Optimal Preservation/Remediation, Error Bounds & Sync Bridge:** Have **Astra 6.3 (`xhigh`)** derive, prove, and independently verify matching upper and lower bounds, regression obstructions, and constructive optimal preservation/remediation theorems in Lean 4 (`trustLevel = 0`), then re-export `benchmarks/v7_0_transport/_lean_certified_specs.json` via `scripts/ExportSpecs.lean` and pass all 4 gates of `scripts/check_lean_python_bridge.py --require-lean --verify-exe-binaries`.
4. **Stage 4 — Preregistered Forecasts, Modular Megakernels & Independent Audit:** Lock quantitative pass/fail forecasts *before* launching any live run; punt any hard architectural or algorithmic design decision to **Astra 6.3 (`xhigh`)** (with license to improve on proposed designs); implement the optimal remediation cleanly under `src/chord_v80/` (`<= 600` L/file, `>= 90%` line & branch coverage, `0` `# pragma: no cover`, `0` `ruff` errors, 4-dtype `FakeTensorMode` purity, L4 roofline resident megakernels + `CUDAGraph`); clear independent Astra 6.3 (`xhigh`) audit before live launch.
5. **Stage 5 — Honest Live Verification & Closed-Loop Iteration:** Evaluate on real held-out checkpoints against the preregistered forecasts and protected-capability regression gates (rolling back on any regression without silent drift). Feed any remaining optimality gap or newly uncovered failure mode directly back into **Stage 1** until the certified lower bound or target gate is achieved.

---

## 3. Formal Proofs & Mechanical Lean ↔ Python Bridge

- **Mandatory Punt to Astra 6.3 (`xhigh`) for ALL Lean & Hard Mathematical/Architectural Design:** Every Lean 4 derivation, representation, bound, and proof — as well as any hard architectural or algorithmic design decision — MUST be punted to **Astra 6.3 (`xhigh`)** with **explicit license to challenge assumptions, tighten bounds, simplify constructions, or improve on any proposed idea from ATG first principles if it can do better**, followed by independent **Astra 6.3 (`xhigh`)** verification before wiring into [Chord.lean](Chord.lean) or live code.
- **Lean 4 Hygiene (`trust=0`):** Every theorem in [Chord.lean](Chord.lean) and `Chord/*.lean` MUST compile cleanly under `lake build --wfail`, `lake lint`, `lake test`, and `lake env lean --trust=0 -DwarningAsError=true Chord.lean` with zero `sorry`, zero `admit`, zero `unsafe`, and axioms restricted to `{propext, Classical.choice, Quot.sound}`.
- **Unified / Hub-Space Transitive Proofs:** Connect architecture, compression, retrieval, calibration, and transport theorems compositionally through the shared hub/unified interfaces rather than isolated toy lemmas.
- **Mechanical Bridge Gate:** Whenever Lean specs or Python ledgers change, re-export `benchmarks/v7_0_transport/_lean_certified_specs.json` via `lake exe chord_export_specs` and verify `scripts/check_lean_python_bridge.py --require-lean --verify-exe-binaries` passes all 4 gates (spec freshness + `trust=0` provenance, exact ledger parity, differential oracle fuzzing via `chord_oracle`, and AST theorem citations).

---

## 4. Modular Python Architecture & Mandatory Quality Gates

- **PEP 621 `src/` Layout:** Production Python library code lives in `src/chord_v80/` (configured in [pyproject.toml](pyproject.toml)); decoupled unit tests live in `tests/`; entrypoints under `benchmarks/v7_0_transport/` for refactored modules MUST stay thin backward-compatible facades (`< 250` lines) with `src/` path fallback and zero `pytest` dependency.
- **File Line Limits (`scripts/check_file_limits.py`):**
  - Hard cap: **`<= 3,000` lines/file** across the repository (never exempt under `src/`, `tests/`, `scripts/`, or any new file; existing legacy monoliths in `scripts/.legacy_line_limits.json` are strictly non-growing and removed permanently when refactored).
  - Modular library target: **`<= 600` lines/file** for every module under `src/chord_v80/`.
- **Python Linting (`ruff`):** `ruff check src tests scripts` plus all refactored facades MUST pass with **`0` errors** (`line-length = 120`, `select = ["E", "F", "W", "B", "I", "UP"]` per [pyproject.toml](pyproject.toml)).
- **Honest `>= 90%` Line AND `>= 90%` Branch Coverage (`scripts/check_coverage_gate.py`):**
  - EVERY module under `src/chord_v80/` AND the combined package total MUST pass **`>= 90.0%` line coverage AND `>= 90.0%` branch coverage** (`branch = true` over `tests/`).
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
