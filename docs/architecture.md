# Chord Architecture & Design (`v8.0`)

Chord is an empirical-first, formally verified research and GPU compiler stack co-designed through **Arithmetic Tensor Geometry (ATG)** around three **North Star Pillars** ([AGENTS.md](../AGENTS.md)):

1. **Empirically uncover — and then rigorously define in Lean 4 (`trustLevel = 0`) — what dense softmax attention really is and does inside trained LLMs** (operator decomposition, spectral/entropy/circuit structure, regime-switching and reasoning dynamics, partition-function coupling, and cross-layer composition laws).
2. **Construct a clean, certified, structure-preserving mathematical bridge (transport functor with tight upper and lower error bounds)** mapping dense softmax attention onto the sub-quadratic Chord Pareto-Hub architecture.
3. **Deliver a single universal horizon regime (`0 → 1M+`), model-agnostic generality, and strict proof-to-code faithfulness** — adapting dynamically to any architecture (`rope_theta`, YaRN/NTK/partial RoPE, NoPE, arbitrary `head_dim`/GQA/layer count, and Lean-proved calibrated per-head budgets) with zero hardcoded model constants and zero short-vs-long tradeoffs.

---

## Two-Path Architecture

Chord deliberately separates **from-scratch training** from **pretrained weight transpilation** — a structural boundary formally proved in [ClosMonarch.lean](../Chord/ClosMonarch.lean) and [Clos3BlackBoxDistillationV80.lean](../Chord/Clos3BlackBoxDistillationV80.lean):

- **Path 1 — Native From-Scratch Chord Training (`Clos-3` / `Hadamard-Clos` `O(d^(3/2))` Projections):** Native Chord models replace dense `O(d^2)` linear projections with structured 3-factor `Clos-3` / 2-factor `Hadamard-Clos` butterfly-tensor networks (`Chord.clos3_compression_witnesses`), achieving **far higher parameter efficiency than traditional dense Transformers** — **`4×` at `d=128`, `5.33×` at `d=256`, and `21.3×` at `d=4096`** — backed empirically by `Chord v6.7` sweeping `4/4` `lm-eval` tasks at **`3.92×` fewer parameters** and `~7.9×` smaller optimizer state than matched dense baselines, plus Zoology MQAR `99.963%` at `8.5×` faster epoch convergence ([docs/historical_versions.md](historical_versions.md)).
- **Path 2 — Pretrained Weight Transpilation (`Qwen`, `DeepSeek`, Basis-Preserving):** When converting existing pretrained dense or MoE checkpoints (`Qwen2.5`, `Qwen3.5`, `Qwen4-35B-A3B`, `DeepSeek-V4.1`), Chord stays **basis-preserving** (`GDN + Dyadic Attention + Functional MoE + W8 + Lossless Tiered PLE N-Gram + Sensitivity-Optimal Per-Head Budgets + Selective O6`) because pretrained `RMSNorm`, `SiLU`, and tied embeddings lock the residual gauge (`clos3_cross_block_separation_sharp`). `Clos-3` is reserved for native from-scratch training, hybrid warm-start black-box distillation (`#62`), and freshly trained sidecars (MTP drafters and low-rank adapters).

---

## System Overview (`src/chord_v80/`)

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

### Core Components

- **Phase 2B `<= 2`-Launch Cooperative Prefill & Decode Megakernel (`src/chord_v80/phase2b_megakernel/`):** Completes an entire Transformer layer's prefill or decode in **strictly `2` CUDA launches/layer** (`1` single `56`-node `CUDAGraph` for all 28 layers of `Qwen2.5-7B`), with `0` FP64 SASS, CTA SMEM-tiled `WMMA` prefill, `S=48` Split-K sparse decode, live zero-recapture per-head `head_b_open` ABI (with Lean `#69`/`#71` Empirical-Bernstein UCB-KKT + `(k_anchor, W_k)` outlier-subspace calibration in `hub_calibrator.py`), softmax-shift-invariant `k_anchor`-centered `INT8-KV` (`#71`), model-agnostic HF `rotary_emb` delegation (YaRN/NTK/partial RoPE/NoPE), and single-L4 residency up to `128K` tokens.
- **Zero-Backprop GPU Transpilers & Out-of-Core Streaming (`ooc_streaming/`, `qwen25_7b_moe_transpile/`, `qwen4_moe_transpile/`, `transpile_recipe/`):** Streams 35B+ multi-shard safetensors checkpoints layer-by-layer onto a single `24 GB` GPU (`< 19 GiB` peak VRAM), combining lossless host-RAM tiered PLE N-gram tables, wide 4-rail MTP, Lagrange-dual expert merging, Bit-Plane SwiGLU (`W8 = 16·q_hi + q_lo`), sensitivity-optimal per-head budgets, `#70` `1/margin²`-weighted Gram/KL transpilation with automated EOS/periodic-loop telemetry (`margin_weighted_transpile.py`), and rollback-safe AdamW-free `O6` healing.
- **Universal `0 → 1M+` Retrieval, Competency & Reasoning Observatories (`dense_bridge_decode/`, `adaptive_retrieval/`, `competency_eval/`, `reasoning_anatomy/`, `reasoning_anatomy_resume/`):** Certified zero-slack wide-cell mass (`#63`), arbitrary-spectrum RoPE phase-invariant envelopes (`#64`/`#66`/`#67`), certified tail-stopping & budget allocation (`#68`), Universal Hub UCB-KKT & Empirical-Bernstein outlier-envelope calibration (`#69`/`#71`), autoregressive termination-stability bounds (`#70`), model-agnostic `0..L-1` KKT layer protection & zero-amputation Bit-Plane SwiGLU invariance (`#72`), paired McNemar/bootstrap evaluation across standard competency suites, 5-regime real-prose long-context retrieval observatories, and exact Ozaki-FP64 resumable reasoning-trace observatories.
- **GPU-Exclusive Roofline & Hybrid Loop Discipline ([AGENTS.md](../AGENTS.md)):** Numerical compute runs exclusively on GPU with Ozaki FP64 Tensor-Core emulation (`CUBLAS_EMULATE_DOUBLE_PRECISION=1`), `>= 90%` line & branch unit coverage (`0` `# pragma: no cover`), 4-dtype `FakeTensorMode` purity, notebook-first Colab dogfooding ([.agents/skills/reproducible-experiments/SKILL.md](../.agents/skills/reproducible-experiments/SKILL.md)), and empirical-first Lean 4 formalization.

---

## Formal Verification & Mechanical Lean ↔ Python Bridge

All **72** Lean 4.34.1 modules (`124,619` lines, **6,414** kernel theorems, **5,520** definitions, **20,780** verified declarations at `trustLevel = 0`, `0/0/0` compiled purity & zero detached rubber-stamp conjuncts on `#68`–`#72`) compile cleanly under `lake build --wfail`, `lake lint`, `lake test`, `lake env lean --trust=0 -DwarningAsError=true Chord.lean`, and `lake env leanchecker Chord` (axioms strictly `⊆ {propext, Classical.choice, Quot.sound}`; zero `sorry`, `admit`, `unsafe`, or `native_decide`).

[scripts/check_lean_python_bridge.py](../scripts/check_lean_python_bridge.py) mechanically links Lean and Python across four CI gates:

1. **Cryptographic `trust=0` Provenance:** Verifies `.olean` hashes (`76/76`), transitive import graph (`231` links), compiled `ExportSpecsV80Ext` / `chord_oracle` binaries, and byte-exact regeneration of [benchmarks/v7_0_transport/_lean_certified_specs.json](../benchmarks/v7_0_transport/_lean_certified_specs.json).
2. **Ledger Parity (`1,542` assertions):** Checks every exported integer/rational policy ledger against Python runtime specs (`src/chord_v80/hub/`).
3. **Differential Oracle Fuzzing (`2,021` cases):** Cross-checks Python math against the compiled Lean executable `chord_oracle`.
4. **AST Theorem Citations:** Verifies `@lean_theorem` citations against exported declarations.

*(Scope boundary: Lean certifies exact mathematical models, inequalities, and integer ledgers; floating-point GPU kernel parity, empirical accuracy, and hardware throughput remain empirical properties verified on live silicon in [benchmarks/README.md](../benchmarks/README.md) and [experiments/README.md](../experiments/README.md).)*

See [docs/formal_proofs.md](formal_proofs.md) for the complete formal proof index.

---

## Package Map (`src/chord_v80/`)

| Subpackage | Responsibility |
|---|---|
| `hub/` | Universal Pareto-Hub specifications, Lean-certified policy ledgers, and Mechanical Bridge loaders |
| `phase2b_megakernel/` | `<= 2`-launch cooperative CUDA/CUDAGraph prefill + decode megakernels, `#67/#68` certs, `#69/#71` Empirical-Bernstein UCB-KKT & anchor-centered `INT8-KV` calibrator |
| `dense_bridge_decode/`, `adaptive_retrieval/` | Phase 2A Triton dyadic kernels, frontier search, and `0 → 1M+` RoPE/variance certificates |
| `qwen25_7b_moe_transpile/`, `qwen4_moe_transpile/` | Step 1 (`7B → 5.91B`) & Step 2 (`35B → 11.99B`) zero-backprop transpilers, Bit-Plane SwiGLU, `#70` `1/margin²` weighting & termination telemetry, fast Triton decode |
| `ooc_streaming/`, `transpile_recipe/`, `dense_to_hybrid/` | Out-of-core multi-shard GPU streaming, basis-preserving recipes, and dense-to-hybrid bridge |
| `calibration/`, `swiglu_subcircuit/`, `hub_compiler/` | Active Mahalanobis calibration, SwiGLU neuron subcircuits, and compiler passes |
| `minimax_vocab/`, `vocab_allocation/` | Multi-script vocabulary compression and lossless tiered N-gram tables |
| `competency_eval/`, `reasoning_anatomy/`, `reasoning_anatomy_resume/` | 6-pillar competency harness, 5-regime retrieval observatory, and resumable Ozaki-FP64 reasoning observatory |
| `skill_porting/`, `skill_discovery/`, `attention_anatomy/`, `adaptive_compute/` | Zero-forgetting `ker(B)` skill porting, attention anatomy, and adaptive compute modules |
| `blackbox_recreation/`, `neural_upscaling/`, `numerics/` | Hybrid black-box distillation, neural upscaling bounds, and Ozaki FP64 / exact numerics |
