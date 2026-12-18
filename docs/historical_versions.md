# Chord Historical Versions & Empirical Archive (`v5` – `v7.2`)

> **Deprecated / Historical Archive:** This document preserves the complete empirical benchmark tables, legacy `v6.7` architecture walkthroughs (Phases 0–6), Mermaid diagrams, module-by-module Lean 4 proof atlas (`v5`–`v7.2`), honest limitations, and legacy CLI reproduction commands from **`Chord v5` through `Chord v7.2`**.
>
> For the current canonical architecture (**`Chord v7.3`**), live headline results, and quickstart, see [README.md](https://github.com/Llaminar/chord/blob/main/README.md) and [docs/formal_proofs.md](https://github.com/Llaminar/chord/blob/main/docs/formal_proofs.md).

## Contents

- [Chord v7.0–v7.2 Empirical Results (Tesla T4 & NVIDIA L4)](#chord-v70v72-direct-atg-weight-transport-zero-backprop-alignment-l4-hardware-ceiling-o6-healing--ssd-n-grams)
- [Chord v6.7 Empirical Results (Tesla T4 — 4-Pillar Grand Slam)](#chord-v67-empirical-results-tesla-t4--4-pillar-grand-slam)
- [Chord v6.6 & v6.6 V4.1 Empirical Results (Tesla T4)](#chord-v66-empirical-results-tesla-t4)
- [Chord v6.5 Empirical Results (Tesla T4)](#chord-v65-empirical-results-tesla-t4)
- [Prior Certified Empirical Baselines (`v5` – `v6.4`)](#prior-certified-empirical-baselines-v5--v64)
- [Legacy `Chord v6.7` Architecture Walkthroughs & Diagrams (Phases 0 – 6)](#why-chord-exists-historical-v67-from-scratch-architecture)
- [Historical Lean 4 Proof Atlas (`v5` – `v7.2`, First 25 Modules)](#complete-machine-verified-lean-4-proof-atlas-v5--v72)
- [Legacy Verification & Reproduction Commands (`v5` – `v6.7`)](#legacy-verification--reproduction-commands-v5--v67)

---

## `Chord v7.0–v7.2`: Direct ATG Weight Transport, Zero-Backprop Alignment, L4 Hardware-Ceiling `O6` Healing & SSD N-Grams

`Chord v7.0–v7.2` extends Chord from scratch-trained small models to **machine-verified direct Arithmetic Tensor Geometry (ATG) compilation of pretrained open-weight hybrid Transformers (`Qwen/Qwen3.5-0.8B` live on Tesla T4 & NVIDIA L4; `Qwen3.5-4B` Thinking & DeepSeek-V4.1 formalized)** — adding **`134` new public named Lean 4 theorems** (`9,049` lines, `593` kernel declarations across `4` new modules, all `trustLevel = 0`, `0` `sorry`, `0` custom axioms, Astra 6.3 `xhigh` `PASS`) alongside a 100%-GPU ATG compiler, zero-backprop Tier-1 aligner, fused `sm_89` CUDA KL/Delta/O6 kernels, and standalone `O6` healing engine under [benchmarks/v7_0_transport/](https://github.com/Llaminar/chord/tree/main/benchmarks/v7_0_transport/).

### Key `Chord v7.0–v7.2` Formal Anchors

| Machine-Verified Lean 4 Theorem (`Chord v7.0–v7.2`) | What It Proves |
|---|---|
| [`clos3_cross_block_separation_sharp`](https://github.com/Llaminar/chord/blob/main/Chord/ATGWeightTransportV70.lean#L1417), [`delta_postRead_from_preRead`](https://github.com/Llaminar/chord/blob/main/Chord/ATGWeightTransportV70.lean#L1449), [`segConjConv4_silu_exact`](https://github.com/Llaminar/chord/blob/main/Chord/ATGWeightTransportV70.lean#L1815), [`swiglu_cluster_merge_error`](https://github.com/Llaminar/chord/blob/main/Chord/ATGWeightTransportV70.lean#L4364), [`atg_master_transport_logit_certificate`](https://github.com/Llaminar/chord/blob/main/Chord/ATGWeightTransportV70.lean#L5586) | Sharp `4×4` PCA (`1 − 1/√2`) vs ATG (`0`) Clos-3 gauge separation; exact zero-extra-state DeltaNet pre→post-read & SiLU `segConjConv4` transplants; gauge-invariant SwiGLU cluster-merge error & centroid optimality; and end-to-end master transport + secant + O6 + Q30 logit/CE/TV/Hoeffding-KL certificate. |
| [`proximal_ridge_gram_posDef_invertible`](https://github.com/Llaminar/chord/blob/main/Chord/ZeroBackpropAlignmentV70.lean#L230), [`proximal_ridge_monotone_cert`](https://github.com/Llaminar/chord/blob/main/Chord/ZeroBackpropAlignmentV70.lean#L477), [`proximal_ridge_displacement_sharp_witness`](https://github.com/Llaminar/chord/blob/main/Chord/ZeroBackpropAlignmentV70.lean#L570), [`lm_head_feature_lift_exact`](https://github.com/Llaminar/chord/blob/main/Chord/ZeroBackpropAlignmentV70.lean#L614), [`forward_kl_temp_beats_baseline_and_prior`](https://github.com/Llaminar/chord/blob/main/Chord/ZeroBackpropAlignmentV70.lean#L874), [`balanced_sigma_stage_weight`](https://github.com/Llaminar/chord/blob/main/Chord/ZeroBackpropAlignmentV70.lean#L950) | Unique closed-form `Matrix.PosDef` proximal ridge, exact reflected-point identity & **sharp `1/(4μ)` displacement bound** (attained for every `μ > 0`), exact `d_S × d_T` LM-head feature-lift forward reduction & squared Frobenius logit bound, 1-D convex forward-KL temperature `β*` dominance `F(β*) ≤ min(F(1), F(0))`, and scale-invariant `balancedSigma` preserving symmetry & `Matrix.PosSemidef`. |
| [`birkhoff_disagreement_contraction`](https://github.com/Llaminar/chord/blob/main/Chord/DeepSeekAndHealingBoundsV71.lean#L164), [`ssd_prefetch_iff`](https://github.com/Llaminar/chord/blob/main/Chord/DeepSeekAndHealingBoundsV71.lean#L495), [`pl_strict_contraction_steady_state`](https://github.com/Llaminar/chord/blob/main/Chord/DeepSeekAndHealingBoundsV71.lean#L891), [`o6_min_steps_from_displacement`](https://github.com/Llaminar/chord/blob/main/Chord/DeepSeekAndHealingBoundsV71.lean#L1039), [`rank_floor_sq`](https://github.com/Llaminar/chord/blob/main/Chord/DeepSeekAndHealingBoundsV71.lean#L1086), [`healed_ssd_paged_master_logits`](https://github.com/Llaminar/chord/blob/main/Chord/DeepSeekAndHealingBoundsV71.lean#L1213) | mHC Birkhoff consensus contraction, Layer-0 async SSD N-gram zero-stall prefetch iff, O6 noisy PL steady-state envelope, hard minimum healing step lower bound `T_min`, projected logit-rank capacity floor, and unified healed + SSD + secant-paged master logit certificate. |
| [`state_split`](https://github.com/Llaminar/chord/blob/main/Chord/NGramTrainingBoundsV72.lean#L77), [`lowrank_variance_projection`](https://github.com/Llaminar/chord/blob/main/Chord/NGramTrainingBoundsV72.lean#L378), [`protected_shrinkage_opt`](https://github.com/Llaminar/chord/blob/main/Chord/NGramTrainingBoundsV72.lean#L492), [`refresh`](https://github.com/Llaminar/chord/blob/main/Chord/NGramTrainingBoundsV72.lean#L574), [`trained`](https://github.com/Llaminar/chord/blob/main/Chord/NGramTrainingBoundsV72.lean#L785), [`master`](https://github.com/Llaminar/chord/blob/main/Chord/NGramTrainingBoundsV72.lean#L818) | Zero-moment external N-gram state split, exact `r/d` isotropic low-rank noise projection, backbone-protected optimal shrinkage, zero-optimizer-state Gauss-Seidel refresh non-increase, stale-async PL run envelope, and end-to-end master logit composition. |

### 1. Live `Qwen/Qwen3.5-0.8B → Chord v7.0` Zero-Backprop Results (`0` Gradient Steps)

Evaluated on live Tesla T4 against pretrained `Qwen/Qwen3.5-0.8B` (`24` layers: `18` GatedDeltaNet + `6` Full Attn, `d = 1024`, `d_ff = 3584`, `V = 248,320`, `498.1M` core / `254.3M` tied vocab / `752.4M` total; held-out WikiText-2 `2,048`-tok teacher baseline `PPL = 19.7446`, `NLL = 2.9829`, `BPB = 1.0682`):

#### `A_identity` & `A_structural` (`1024/3584` + Certified `paged_secant` Attention, `0` Gradient Steps — [t4_qwen35_0p8b_a_structural_paged_secant.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v7_0_transport/t4_qwen35_0p8b_a_structural_paged_secant.json), [t4_qwen35_0p8b_probeB_a_structural_tol_sweep.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v7_0_transport/t4_qwen35_0p8b_probeB_a_structural_tol_sweep.json))

| Configuration (`Qwen/Qwen3.5-0.8B`, `0` Grad Steps) | Eval Probe | `page_open_tol` | Opened Remote Pages | **Teacher→Student KL** | **`val_ppl`** | **`Top-1` Agreement** | `eps_r_max` | Cert Violations |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`A_identity`** (`anchor_exact`, tied `1024/3584`) | `2,048` toks | — | — | **`4.31e-8`** | **`19.7446`** | **`100.0%`** | — | `0` (`PASS`) |
| `A_structural` (`paged_secant`, `r = 7`) | `256` toks (`2` art) | `None` | `0 / 480` (`0.0%`) | `0.33895` | `19.45` | `77.34%` | `75.80` | `0` (`PASS`) |
| `A_structural` (`paged_secant`, `r = 7`) | `32`-tok strict audit | `None` | `0 / 480` (`0.0%`) | `0.11199` | `18.81` | `93.75%` | `75.80` | `0` (`PASS`) |
| `A_structural` (`paged_secant`, `r = 7`) | `32`-tok strict audit | `50.0` | `80 / 480` (`16.7%`) | `0.09958` | `18.40` | `87.50%` | `48.45` | `0` (`PASS`) |
| **`A_structural`** (`paged_secant`, `r = 7`) | `32`-tok strict audit | **`35.0`** | `400 / 480` (`83.3%`) | **`0.00568`** | **`16.48`** | **`100.0%`** | `27.52` | **`0` (`PASS`)** |
| **`A_structural`** (`paged_secant`, `r = 7`) | `32`-tok strict audit | **`20.0`** | `456 / 480` (`95.0%`) | **`0.00381`** | **`16.42`** | **`100.0%`** | `19.45` | **`0` (`PASS`)** |

#### 5-Point Zero-Backprop Dense Pareto Sweep (`A_identity` → `E_aggressive_dense`, `0` Gradient Steps — [t4_qwen35_0p8b_pareto_sweep_AtoE.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v7_0_transport/t4_qwen35_0p8b_pareto_sweep_AtoE.json))

| Pareto Point (`d / d_ff`, Dense, `anchor_exact`) | Core Params (`Comp.`) | Total Params | Pre-T1 KL (`PPL` · `Top-1`) | **Post-T1 `β*` KL (`PPL` · `Top-1`)** | Tier-1 KL Drop | Certs (`all_valid`) |
|---|---:|---:|---:|---:|---:|---|
| **`A_identity`** (`1024 / 3584`, tied) | `499.6M` (`1.00×`) | `753.8M` | `4.31e-8` (`19.74` · `100.0%`) | **`4.41e-8`** (`19.74` · `100.0%`) | — | **`PASS`** |
| **`B_near_lossless`** (`896 / 3072`, 100% Delta/Attn) | `404.3M` (`1.232×`) | `849.3M` *(untied)* | `1.2114` (`74.92` · `47.36%`) | **`0.6836`** (`42.55` · `63.62%`) | **`-43.6%`** | **`PASS`** |
| **`C_fidelity_sweet_spot`** (`768 / 2688`, 100% Delta/Attn) | `325.6M` (`1.530×`) | `707.0M` *(untied)* | `1.9815` (`165.18` · `36.04%`) | **`1.2787`** (`78.44` · `50.34%`) | **`-35.5%`** | **`PASS`** |
| **`D_2x_core_sweet_spot`** (`640 / 2688`, Delta `128/96`) | `253.8M` (`1.963×`) | `571.6M` *(untied)* | `2.8193` (`385.08` · `23.49%`) | **`1.7641`** (`125.86` · `42.58%`) | **`-37.4%`** | **`PASS`** |
| **`E_aggressive_dense`** (`512 / 1792`, Delta `64/96`, Attn `128`) | `139.8M` (`3.563×`) | `394.1M` *(untied)* | `4.6914` (`2,458.2` · `8.84%`) | **`2.3743`** (`224.43` · `35.50%`) | **`-49.4%`** | **`PASS`** |

### 2. Live `NVIDIA L4` (`sm_89`) Hardware-Ceiling Acceleration & `Point B` (`896/3072`) `O6` Healing

Executed live on `NVIDIA L4` (`22.03 GiB`, `sm_89`, [l4_qwen35_0p8b_pointB_step2150_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v7_0_transport/l4_qwen35_0p8b_pointB_step2150_evidence.json)) using the full hardware-ceiling stack ([cuda_v70_megakernel.py](https://github.com/Llaminar/chord/blob/main/benchmarks/v7_0_transport/cuda_v70_megakernel.py), [healing_engine_v70.py](https://github.com/Llaminar/chord/blob/main/benchmarks/v7_0_transport/healing_engine_v70.py), [atg_transport_v70.py](https://github.com/Llaminar/chord/blob/main/benchmarks/v7_0_transport/atg_transport_v70.py)):

- **Hardware-Ceiling Kernel & Compiler Stack (`sm_89`):**
  - **`3.89×` step speedup** (`18.81s → 4.84s/step` at `4,096 tok/step`) and **`3.30 s/step` (`5.70×` update cadence)** at `2,048 tok/step` (`502.8 tok/s` end-to-end including periodic multi-article validation).
  - **Fused single-pass online-softmax BF16→FP32 CUDA KL kernel** (`sm_89`: `42` registers, `0` spills), **certified BF16 Tensor-Core `O6`** (`4.0 B/param`, `0` AdamW groups, `0` FP64 GEMMs, `0` `eigvalsh`, `o6_no_host_sync = True`), **`~7×` cuBLAS Ozaki FP64 emulation** (`frob_rel_diff = 1.51e-15`), and **100%-GPU macro-block streaming ATG compiler** (`4.77 GiB` `Qwen3.5-0.8B` FP32 / `10.58 GiB` `Qwen3.5-4B` BF16).

#### `Point B` (`896/3072`) Full Cosine Healing Trajectory (`Step 0 → 2,150`, `5.73M` WikiText-103 Tokens, `0` Skips, `0` `paged_secant` Violations)

| Stage (`Point B` `896/3072`, Frozen Vocab, `0` AdamW) | Total Tokens | `std_2048` KL (`PPL` · `Top-1` · `hid_err`) | `div16_8192` KL (`PPL` · `Top-1` · `hid_err`) | Notes & Certificates |
|---|---:|---|---|---|
| **Teacher (`Qwen/Qwen3.5-0.8B`)** | — | `0.0000` (`19.74` · `100.0%` · `0.000`) | `0.0000` (`26.16` · `100.0%` · `0.000`) | Reference exact teacher |
| **Pre-Tier-1 (Raw S2 ATG)** | `0` | `1.2114` (`74.92` · `47.36%` · `0.5417`) | — | `all_certificates_valid = true` |
| **Post-Tier-1 (Zero-Backprop)** | `0` | **`0.6836`** (`42.55` · `63.62%` · `0.4020`) | — | `-43.6%` KL at `0` grad steps |
| **L4 Cosine Step `900`** | `3.17M` | `0.3573` (`28.74` · `71.68%` · `0.3995`) | `0.3274` (`35.39` · `72.05%` · `0.3789`) | Resumed into final `1,250`-step cosine |
| **L4 Cosine Step `2,150` (Final)** | **`5.73M`** | **`0.3192`** (**`27.74`** · **`73.29%`** · `0.3892`) | **`0.2915`** (**`34.40`** · **`73.85%`** · `0.3676`) | **`0` O6/scaler skips · `18,250 MB` peak · `0/480` `paged_secant` violations (`PASS`)** |

- **Capacity Diagnosis & `B_ffn_1024` 100%-GPU + Ozaki-FP64 Probe ([l4_qwen35_0p8b_b_ffn_1024_probe.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v7_0_transport/l4_qwen35_0p8b_b_ffn_1024_probe.json), [l4_qwen35_0p8b_b_ffn_3072_clos3_probe.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v7_0_transport/l4_qwen35_0p8b_b_ffn_3072_clos3_probe.json)):** Measuring the exact `896`-dim oracle linear subspace floor (`0.00297` nats) confirmed width `896` is not information-theoretically blocked, while untying the `248,320`-row vocabulary at `d_S = 896` expands total parameters (`849.3M` vs `752.4M`) and forces re-aligning the entire residual stream. Preserving exact `d_S = 1024` (`U_Q = I_1024`, `emb_diff = 0.0`, `tie_word_embeddings = True`) while compressing SwiGLU FFN width on our 100%-GPU + cuBLAS Ozaki-FP64 L4 compiler cuts the 32-article S2 sketch to **`71.01s`** (`6.1×–14.2×` speedup) and per-point compile to **`53.5–63.5s`** (`~16×–19×` speedup), with dense `B_ffn_3072` beating 2,150-step healed `Point B` at **`0` backprop steps** and strictly Pareto-dominating tied-vocab `B_ffn_3072_clos3` (even smaller `B_ffn_2048` at `640.6M` total achieves `~2×` lower KL in `12×` less compile time because tied vocab + non-constant `final_norm.weight` restricts orthogonal `Q_gauge` rotation):

| Tied-Vocab `B_ffn_1024` Point (`d = 1024`, `0` Grad Steps) | Core / Total Params (`Comp.`) | L4 GPU Compile | Pre-T1 `std` / `div16` KL | Post-T1 `β = 1` `std` / `div16` KL | **Post-T1 `β*` (Tied) `std` / `div16` KL** | Post-T1 `std` PPL · Top-1 (`hid_err`) |
|---|---|---:|---:|---:|---:|---|
| **`B_ffn_3072`** *(dense FFN, `β* = 0.9575`)* | **`461.8M` (`1.079×`) / `716.1M` (`1.051×`)** | **`53.49s`** | `0.6010` / `0.5939` | `0.3131` / `0.2898` | **`0.3045` / `0.2824`** | **`27.97` · `73.24%`** (`0.2795`) |
| **`B_ffn_2688`** *(dense FFN, `β* = 0.9321`)* | `433.5M` (`1.149×`) / `687.8M` (`1.094×`) | `58.34s` | `1.0735` / `1.0150` | `0.5905` / `0.5505` | **`0.5657` / `0.5281`** | `38.29` · `62.84%` (`0.3634`) |
| **`B_ffn_2048`** *(dense FFN, `β* = 0.8883`)* | `386.3M` (`1.289×`) / `640.6M` (`1.175×`) | `63.46s` | `1.9833` / `1.7796` | `1.0917` / `0.9633` | **`1.0214` / `0.9023`** | `62.10` · `52.83%` (`0.4666`) |
| `B_ffn_3072_clos3` *(Clos-3 `b = 16`, `β* = 0.8679`)* | `421.7M` (`1.181×`) / `676.0M` (`1.113×`) | `772.46s` | `11.0252` / `10.9449` | `2.0552` / `1.7613` | `1.9714` / `1.6644` | `156.65` · `38.13%` (`0.6184`) |
| *Ref: `Point B` (`896/3072`, untied, `2,150` steps)* | *`404.3M` (`1.232×`) / `849.3M` (`0.886×`)* | *`~1,020s` CPU* | *`1.2114` / —* | *`0.6836` / —* | *`0.3192` / `0.2915` (`5.73M` tok)* | *`27.74` · `73.29%` (`0.3892`)* |

*(All 4 `B_ffn_1024` points passed `all_certificates_valid = true`, `uq_eye_max_abs_err = 0.0`, and `tied_after_tier1 = true` with `β*` folded into `final_norm.weight`; strict `paged_secant` `r = 7, tol = 35.0` 32-tok audits passed with `0 / 4,368` violations on both `B_ffn_3072` [`eps_r_max = 34.92`, `73.90%` open, `Top-1 = 78.12%`] and `B_ffn_2048` [`eps_r_max = 34.81`, `73.53%` open, `Top-1 = 71.88%`]. Active next targets: Full Chord v7.2 healing with 100%-GPU vectorized `paged_secant` + `v7.2` `LowRankHashedNGramResidual` + `tie_word_embeddings = True` on `B_ffn_1024`, and `Qwen3.5-4B` Thinking.)*

### 3. Architecture Exercise Qualification (From-Scratch `v6.7` vs Weight-Transport `v7.0`)

To keep architectural claims strictly honest and audit-ready, every saved `Chord v7.0` evidence artifact logs its exact active component flags:

- **What `Point B` (`896/3072`) exercised ([l4_qwen35_0p8b_pointB_step2150_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v7_0_transport/l4_qwen35_0p8b_pointB_step2150_evidence.json)):** `Point B` exercised Chord's GatedDeltaNet + `segConjConv4` macro-block backbone, fused CUDA megakernel (`use_megakernel = True`), certified BF16 Tensor-Core `O6` (`4.0 B/param`, `0` AdamW), and fused online-softmax BF16→FP32 CUDA KL — while running with `attn_mode = "anchor_exact"` during healing (`paged_secant` audited post-hoc at `0/480` violations), `use_clos3 = False`, `tie_word_embeddings = False` (required by `d_S = 896 ≠ d_T = 1024`), `enable_ngram_residual = False`, `use_reversible_rails = False`, and `use_oscillatory_rope = False`.
- **Mathematical boundary — from-scratch `Chord v6.7` vs pretrained `Qwen3.5` weight transport `Chord v7.0`:**
  - `use_reversible_rails = False` and `use_oscillatory_rope = False` are **mathematically incompatible with zero-shot weight transport** from a standard single-stream residual, partial-RoPE `Qwen3.5` teacher; bit-exact `BitVec 64` `SeqSingleShear` reversible rails and `O(P)` `ChordVisionStemV67` belong to from-scratch `Chord v6.7` (verified across all 4 Tesla T4 pillars below).
  - By contrast, **native `attn_mode = "paged_secant"`** (during both healing and evaluation), **`tie_word_embeddings = True`** (at `d_S == d_T`), **`use_clos3 = True`**, fused `v7.0` CUDA megakernels, certified `O6`, and **`LowRankHashedNGramResidual` (`v7.2`)** are mathematically compatible with weight-transported `Chord v7.0`. Starting with `B_ffn_1024` (and `Qwen3.5-4B` Thinking), active `v7.0` runs exercise native `paged_secant` + `tie_word_embeddings = True` + `Clos-3` FFN / `v7.2` N-gram evaluation from Step 1.

---

## `Chord v6.7` Empirical Results (Tesla T4 — 4-Pillar Grand Slam)

All **4 empirical pillars** ran live on Tesla T4 (`sm_75`, PyTorch `2.14.1+cu130`, CUDA `13.0`, AMP FP16 + `GradScaler`, `11/11` SM 7.5 training kernels and `15/15` SM 7.5 inference kernels verified at **`0` stack, `0/0` register spills**) with strict RFC-8259 JSON evidence (`allow_nan=False`), zero fabricated datasets, and `benchmarks/v6_6_colab/` untouched.

### 4-Pillar Executive Scorecard (Live Tesla T4)

| Pillar | Benchmark & Suite | Key Live Tesla T4 Result (`Chord v6.7` vs Matched Baseline) | Strict Evidence Artifact |
|---|---|---|---|
| **Pillar 1 — Core Training Suite (`V1–V6`)** | `O(P)` Vision, 3-Tier Low-Rank Memory, Swapped-Chart T2b, Real CIFAR-10, TinyStories T3, MQAR, Part V & §VI.4 Secant | **`V3` `GAT_Guarded` (`1.36M`, `5.21 MiB` O6): `41.31%` acc / `20.02%` swap-both** beats `3.98M` `StdDenseMM_Fine` (`39.55%` / `17.09%`, `31.2 MiB` opt) & tightens radii **`2.763×`** (`-30.8%` pages); **`Guarded` `3.07×` less VRAM (`+1.68%` overhead)**; **`V5` TinyStories `1.0062 bpb`** beats `v6.6` & `3.34×`-larger Dense; **`V1` `P=4096` `1.164×` faster wall-clock (`19.13×` fewer MACs)** | [t4_v67_fast_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_7_colab/t4_v67_fast_evidence.json) |
| **Pillar 2 — Part VII Streaming Inference (`L = 256 → 32,768`)** | Parameter-matched `7.65M/6.17M` `ChordV67` vs `7.67M` `dense_sdpa_kv` (`6` variants, CUDAGraphs, FP16) | Beats Dense decode at **every** length `256..32,768` (`1.0000` greedy & AR parity): at `32K`, **`4.03×` faster (`220.1` vs `54.6 tok/s`) & `12.90×` smaller cache** (`19.86` vs `256.31 MiB`) in `backbone_o1`, **`2.77×` faster & `6.38×` smaller (`105.8 MB` less VRAM)** in `secant_r4_summary`, **`2.16×` faster** in `100%` exact Split-K | [t4_inference_fast_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_7_colab/t4_inference_fast_evidence.json) |
| **Pillar 3 — Official HazyResearch Zoology (`t4_mqar`)** | Pinned `HazyResearch/zoology` (`1ad20d19...`, `V = 8192, L = 64..512`, `32` epochs, `12,608` steps) | **`ChordV67_ATG_O6` (`1.31M`, `0` skips): `99.963%` best acc**, crossing **`99.5%` at Epoch 2 (`8.5×` faster epoch convergence than Dense MHA's Epoch 17)**, **`2.37×` smaller opt** (`5.10` vs `12.09 MB`), **`1.73×` smaller state** (`606` vs `1,049 KB`), **`548.6 MB` less VRAM** | [t4_zoology_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_7_colab/t4_zoology_evidence.json) |
| **Pillar 4a — Neutral Pure-Vision Track A (`Imagenette` + `128→1024px`)** | Official `torchvision` `Imagenette` (`9,469` tr / `3,925` val, `224×224`) + `128 → 1024px` scaling vs `DenseViT` | **`Imagenette`: `52.66%` Top-1 (`+15.85 pts` over `DenseViT` `36.82%`), `90.04%` Top-5** (`1.85×` smaller opt); **`1024×1024px (P=4,096)`: `2.045×` faster wall-clock, `11.57×` less VRAM (`53.9` vs `623.8 MB`), `5.09×` fewer MACs** (`O(P)` exp `0.9855` vs ViT `1.3644`), `cert_valid = 1.0` | [t4_vision_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_7_colab/t4_vision_evidence.json) |
| **Pillar 4b — Official EleutherAI `lm-evaluation-harness` (`0.4.13`)** | `4/4` zero-shot tasks (`wikitext`, `lambada_openai`, `piqa`, `hellaswag`), Nano `ChordV67` (`1.25M`) vs `StdDense` (`4.89M`, identical `500` WikiText-2 steps) | **`ChordV67` sweeps `4/4` tasks at `3.92×` fewer params & `~7.9×` smaller opt state:** **`wikitext` `7.36×` lower word PPL** (`2.544` vs `3.082 bpb`), **`lambada_openai` `248.7×` lower PPL** (`1.5%` vs `0.0%`), **`piqa` `51.5%` vs `51.0%`**, **`hellaswag` `35.5%` vs `26.0%` `acc_norm`** (`144.1 MB` eval VRAM) | [t4_lm_eval_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_7_colab/t4_lm_eval_evidence.json), [t4_lm_eval_dense_control.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_7_colab/t4_lm_eval_dense_control.json) |

### Pillar 1 Detailed Tables: `V1–V6` Training, `O(P)` Vision, & Certified Paging ([t4_v67_fast_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_7_colab/t4_v67_fast_evidence.json))

#### Stage V1 (`O(P)` Vision Stem Scaling: `172,032` vs `536,576` params = `-67.94%`) & Stage V2 (3-Tier Low-Rank Memory)

| Resolution (`P` patches) | `ChordVisionStemV67` MACs | `VisionStemV66` MACs | **MAC Reduction** | `v6.7` Fwd+Bwd (`ms`) | `v6.6` Fwd+Bwd (`ms`) | **Wall-Clock Speedup** | CUDA `BiExp2D` Scan Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| `32×32` (`P = 64`) | `9.54M` | `33.42M` | **`3.51×`** | `14.984` | `8.890` | `0.593×` | **`10.53×`** |
| `64×64` (`P = 256`) | `35.39M` | `157.68M` | **`4.46×`** | `21.416` | `9.911` | `0.463×` | **`17.05×`** |
| `128×128` (`P = 1,024`) | `138.81M` | `1,032.19M` | **`7.44×`** | `19.445` | `12.597` | `0.648×` | **`22.39×`** |
| **`256×256` (`P = 4,096`)** | **`552.47M`** | `10,570.04M` | **`19.13×`** | **`38.507`** | `44.809` | **`1.164×` (beats `v6.6`)** | **`16.93×`** |

*(Stage V2 Certified 3-Tier Low-Rank Memory, `d_K = d_V = 64, m = 16`, `cert_valid_rate = 1.0` across every tolerance: at `eps = 0.50`, `zero_order` opens `3.000` tiles [`cert = 0.4388`] vs `first_order_full` `0.375` [`4,096` scalars, `2.064×` raw KV], `first_order_rank8` **`0.375`** [`1,024` scalars, `0.564×` raw KV], and `first_order_rank4` **`0.375`** [`512` scalars, **`0.314×` raw KV**, **`7.9×` fewer opened pages**]; `V2c` independent cross-tier `V8 → V7` verified `mean_delta_c = 0.4510` with `cert_valid_rate = 1.0`.)*

#### Stage V3 (Swapped-Chart T2b Head-to-Head, `1,600` Steps), Stage V4 (CIFAR-10), & Stage V5 (TinyStories T3 + MQAR)

| Stage & Benchmark | Arm | Params | Opt State (`MiB`, `B/p`) | Step Time / Throughput | Peak VRAM (`MB`) | Primary Metric | Finiteness & Notes |
|---|---|---:|---:|---:|---:|---|---|
| **V3: Swapped-Chart T2b** (`64×64`, `1,600` steps) | **`ChordV67_ATG_O6_GAT_Guarded`** | **`1.36M`** | **`5.21` (`4.00`)** | `231.75 ms` | `1,203.4` | **`41.31%` acc · `1.1786` CE · `20.02%` swap-both** | **`100%` finite**; radii **`2.763×` tighter**, **`-30.8%` pages opened** |
| **V3: Swapped-Chart T2b** | **`ChordV67_ATG_O6_Guarded`** | **`1.36M`** | **`5.21` (`4.00`)** | **`205.00 ms`** | **`445.2`** | **`40.53%` acc · `1.1772` CE · `18.75%` swap-both** | **`100%` finite** (`+1.68%` guard overhead, **`3.07×` less VRAM vs Dense**) |
| **V3: Swapped-Chart T2b** | `ChordV67_ATG_O6_Unguarded` | `1.36M` | `5.21` (`4.00`) | `201.62 ms` | `444.9` | `22.17%` acc · `1.9204` CE · `0.10%` swap-both | `100%` finite (proves `+18.36 pts` Guarded O6 lift) |
| **V3: Swapped-Chart T2b** | `ChordV66_Polar` (legacy) | `1.73M` | `10.76` (`6.53`) | `100.04 ms` | `428.6` | `21.48%` acc · `1.9171` CE · `0.00%` swap-both | `100%` finite (`rail_max = 0.0937` vs `v6.7` `0.0400`) |
| **V3 Reference (`v6.6 T2b`)** | `StdDenseMM_Fine` (Flash SDPA) | `3.98M` | `31.2` (`8.00`) | — | `1,367.3` | `39.55%` acc · `1.2291` CE · `17.09%` swap-both | `2.92×` params, `6.0×` opt, `3.07×` VRAM vs `Guarded` |
| **V4: Real CIFAR-10 `2×2` Mosaic** (`1,200` steps) | **`ChordV67_ATG_O6_Unguarded`** | **`1.36M`** | **`5.21` (`4.00`)** | `201.40 ms` | **`462.7`** | **`16.09%` acc** (`Q->C 10.4%`, `C->Q 22.0%`, `1.8605` CE) | **`100%` finite (`1200/1200`)**; legacy `ChordV66_Polar` hit Q30 `FloatingPointError` (confirms Part V.4!) |
| **V5: TinyStories T3** (`N=512`, `1,500` steps) | **`ChordV67_ATG_O6_Unguarded`** | **`1.55M` act** | **`5.91` (`4.00`)** | `31,520 tok/s` | `452.3` | **`1.0062 bpb` (`2.0086 PPL`)** | **`100%` finite** — beats BOTH `ChordV66_Polar` & `StdDenseMM_Text` (`1.1070 bpb`, `39.53 MiB` opt, `845.1 MB` VRAM) |
| **V5: TinyStories T3** | `ChordV66_Polar` | `1.55M` act | `8.19` (`5.54`) | `40,618 tok/s` | `441.8` | `1.0108 bpb` (`2.0150 PPL`) | `100%` finite (`1.38×` larger opt state than `v6.7`) |
| **V5: MQAR Recall** (`N=256, 24 KV`) | **`ChordV67_ATG_O6_Unguarded`** | **`1.15M` act** | **`4.40` (`4.00`)** | `39,399 tok/s` | `440.1` | **`100.00%` val acc** | **`100%` finite** (`ChordV66_Polar`: `100.00%` at `6.38 MiB` opt) |

#### Stage V6 (Part V Width-Scaled NS & §VI.4 Secant Exponential Page Moments)
- **`V6a` Semantic Head Scaling (`d = 256 → 2,048`):** `Clos-3` cuts semantic-head parameters **`5.06× → 15.03×`** (`459,528 → 90,888` at `d = 256`; `25,696,320 → 1,710,144` at `d = 2,048`), cuts 7-step NS FLOPs **`79.18× → 669.53×`**, and achieves **`11.73×`** measured eager optimizer step speedup at `d = 2,048`.
- **`V6b` Part V T2b Ablation (`800` steps — half of V3):** `Clos3Sem_Cadence1` (`995,916` total / `90,888` sem params = **`4.0×` fewer params than `StdDenseMM_Fine`**, `3.80 MiB` O6 state) reached **`38.93%` acc (`1.1996` CE)** in half the steps (`Clos3Sem_Cadence4`: `30.34%`, `1.6611` CE); **`DenseSem_BlockPolar`** (`B = 64`, `block_polar_method = "ns"`) ran at **`198.74 ms/step`** (**`10.48×` faster** than pre-kernel `2,082.8 ms/step` FP64 SVD!).
- **`V6c` §VI.4 Secant vs Tangent Moments (`τ = 8.0`, `cert_valid_rate = 1.0`):** Secant tightens Tier-1 error certificates **`6.305×`** (`9.1540 → 1.4519`) across every tolerance and cuts opened pages by **`-34.6%`** at `eps = 0.05` (`4.333 → 2.833` tiles).

### Pillar 2 Detailed Table: Part VII Long-Context Streaming Inference (`L = 256 → 32,768`, [t4_inference_fast_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_7_colab/t4_inference_fast_evidence.json))

Parameter-matched `d = 512, L = 8, H = 8` Chord (`7.65M` dense sem / `6.17M` Clos-3 sem) vs `d = 256, L = 8, H = 4` `dense_sdpa_kv` (`7.67M`, `0.34%` param delta), AMP FP16, `B = 1`, CUDA Graphs, `1.0000` greedy and autoregressive rollout parity across all `6/6` variants:

| Variant (`L = 32,768` Focus) | Params | `L=256` Decode (`ms/tok`) | `L=4096` Decode (`ms/tok`) | **`L=32,768` Decode (`ms/tok` · `tok/s`)** | **32K Speedup vs Dense** | **32K Resident Cache (`MiB`)** | **Cache Ratio vs Dense** | 32K Peak VRAM (`MB`) | Greedy / AR Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`chord_clos3_megakernel_cg_backbone_o1`** | **`6.17M`** | **`5.862`** | **`5.007`** | **`4.543` (`220.1 tok/s`)** | **`4.03×`** | **`19.86`** (`O(1)`) | **`12.90×`** | `586.3` | **`1.00 / 1.00`** |
| **`chord_dense_megakernel_cg_secant_r4_summary`** | `7.65M` | **`7.002`** | **`5.055`** | **`6.602` (`151.5 tok/s`)** | **`2.77×`** | **`40.20`** | **`6.38×`** | **`526.0`** (`-106 MB`) | **`1.00 / 1.00`** |
| **`chord_dense_megakernel_cg_exact` (100% Exact Split-K)** | `7.65M` | **`6.251`** | **`5.312`** | **`8.485` (`117.9 tok/s`)** | **`2.16×`** | `369.36` | `0.69×` | `977.9` | **`1.00 / 1.00`** |
| `chord_clos3_megakernel_cg_exact` (100% Exact Split-K) | `6.17M` | **`5.837`** | **`6.840`** | **`11.427` (`87.5 tok/s`)** | **`1.60×`** | `369.36` | `0.69×` | `1,159.2` | **`1.00 / 1.00`** |
| `chord_dense_megakernel_cg_secant_r4` (Certified Lazy) | `7.65M` | `31.989` | `32.476` | `38.545` (`25.9 tok/s`) | `0.47×` *(100% open)* | **`104.86`** (`40.19` hot) | **`2.44×`** (`6.38×` hot) | `746.8` | **`1.00 / 1.00`** |
| `dense_sdpa_kv` (Param-Matched Baseline) | `7.67M` | `8.066` | `7.939` | `18.305` (`54.6 tok/s`) | `1.00×` | `256.31` | `1.00×` | `631.8` | `1.00 / 1.00` |

*(Split-K FP64 exact semantic decode delivered an **`8.33×` self-speedup** at `32K` over the pre-Split-K baseline `70.69 -> 8.485 ms/tok`, while batched Gram-Eigh secant compression cut `L = 256` secant prefill by **`44×–55.1×`** vs the pre-Gram-Eigh baseline; `dense_sdpa_kv` remains faster on parallel prefill — `424.1 ms` vs `15.5–17.0 s` at `32K`.)*

### Pillar 3 Detailed Table: Official HazyResearch Zoology `t4_mqar` ([t4_zoology_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_7_colab/t4_zoology_evidence.json))

Pinned upstream `HazyResearch/zoology` (`1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb`), `V = 8192`, `50K` train / `4K` test across `L ∈ {64, 128, 256, 512}`, `d = 128, L_layers = 2, H = 4`, fixed `32`-epoch (`12,608`-step) head-to-head:

| Model | Params | Opt State (`MB`) | Recurrent State @ `512` | Peak VRAM (`MB`) | **Epoch to `≥ 99.5%`** | **Best Val Acc** (`L=64 / 128 / 256 / 512`) | Committed Steps (`Skips`) |
|---|---:|---:|---:|---:|---:|---|---:|
| **`ChordV67_ATG_O6` (Guarded `O6`, `0` AdamW)** | **`1.31M`** | **`5.10`** (`2.37×` smaller) | **`606 KB`** (`1.73×` smaller) | **`7,803.6`** (`-548.6 MB`) | **`Epoch 2` (`8.5×` faster!)** | **`99.963%`** (`99.98 / 99.95 / 99.97 / 99.96%`) | `12,608 / 12,608` (`0`) |
| `Zoology_Dense_MHA` (`AdamW`) | `1.51M` | `12.09` | `1,049 KB` | `8,352.2` | `Epoch 17` | `99.992%` (`100.0 / 99.98 / 99.99 / 100.0%`) | `12,605 / 12,608` (`0`) |

### Pillar 4 Detailed Tables: Neutral Pure-Vision Track A & Official EleutherAI `lm-eval 0.4.13`

#### Track A Pure Vision: Real `Imagenette` (`224×224`) & High-Resolution `128 → 1024px` Scaling ([t4_vision_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_7_colab/t4_vision_evidence.json))

- **Real `torchvision.datasets.Imagenette` (`9,469` train / `3,925` val, `200` matched steps, `lr = 1e-3`, `0` skips):**
  - **`ChordVisionV67_ATG_O6`** (`271,114` params, `1.07 MB` O6 state = `4.0 B/p`, `0` AdamW groups, `rail_norm = 0.04`): **`52.66%` Top-1 (`+15.85 pts`)**, **`90.04%` Top-5**, **`1.4426` val CE** (`156.0 MB` VRAM).
  - **`DenseViT_AdamW`** (`246,746` params, `1.97 MB` AdamW state = `8.0 B/p` [`1.85×` larger]): `36.82%` Top-1, `84.23%` Top-5, `1.8030` val CE (`138.2 MB` VRAM).
  - Trained real-image 3-Tier audit: `cert_valid_rate = 1.0`, `tol_satisfied_rate = 1.0` across all tolerances (`eps = 0.5, 0.25, 0.1, 0.0`).

| Resolution (`P` patches, `B = 1`) | `ChordVisionV67` MACs | `DenseViT` MACs | **MAC Ratio** | `Chord` Latency (`ms` · `img/s`) | `DenseViT` Latency (`ms` · `img/s`) | **Speedup** | `Chord` VRAM (`MB`) | `DenseViT` VRAM (`MB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `128×128` (`P = 64`) | `15.44M` | `16.24M` | `1.05×` | `5.532` (`180.8`) | `1.533` (`652.3`) | `0.277×` | `18.61` | `18.37` |
| `224×224` (`P = 196`) | `45.38M` | `55.21M` | `1.22×` | `5.441` (`183.8`) | `1.500` (`666.8`) | `0.276×` | **`19.74`** | `20.45` |
| `384×384` (`P = 576`) | `131.57M` | `210.98M` | `1.60×` | `5.519` (`181.2`) | `2.235` (`447.4`) | `0.405×` | **`22.99`** | `34.09` |
| `512×512` (`P = 1,024`) | `233.18M` | `477.71M` | `2.05×` | `6.821` (`146.6`) | `2.278` (`438.9`) | `0.334×` | **`27.57`** | `61.26` |
| **`1024×1024` (`P = 4,096`)** | **`929.96M`** | `4,728.97M` | **`5.09×`** | **`8.561` (`116.8`)** | `17.511` (`57.1`) | **`2.045×`** | **`53.92`** (**`11.57×` less!**) | `623.84` |

*(Empirical MAC scaling exponent across `128 → 1024px`: **`ChordVisionV67 = 0.9855`** [exact `O(P)`] vs **`DenseViT = 1.3644`**.)*

#### Official EleutherAI `lm-evaluation-harness` (`0.4.13`, [t4_lm_eval_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_7_colab/t4_lm_eval_evidence.json) vs [t4_lm_eval_dense_control.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_7_colab/t4_lm_eval_dense_control.json))

Matched `500`-step Nano WikiText-2 `train` control (`L = 256`, zero-shot eval up to `max_len = 1024`, byte UTF-8 tokenizer `V = 258`): **Nano `ChordV67`** (`1,248,362` params, Clos-3 semantic head + Guarded O6, `≤ 4.99 MB` O6 opt state, `144.06 MB` eval VRAM, `2.66 MiB` max-len recurrent state) vs **`StdDense`** (`4,887,808` params = **`3.92×` larger**, `39.10 MB` AdamW opt state = **`~7.8×–7.9×` larger**, `1,304.15 MB` peak VRAM):

| Official `lm-eval 0.4.13` Task (0-Shot) | **`Nano ChordV67` (`1.25M`, Clos-3 + Guarded O6)** | `StdDense` Control (`4.89M`, `3.92×` params) | **Delta (`ChordV67` vs `StdDense`)** |
|---|---:|---:|---|
| **`wikitext`** (`62` test docs) | **`2.5440 bpb` · `5.83` byte PPL · `12,448.2` word PPL** | `3.0824 bpb` · `8.47` byte PPL · `91,604.4` word PPL | **`7.36×` lower word PPL (`-0.5385 bpb`)** |
| **`lambada_openai`** (`200` samples) | **`69,137.4` PPL · `1.5%` acc** | `17,194,336.6` PPL · `0.0%` acc | **`248.7×` lower PPL (`+1.5 pts` acc)** |
| **`piqa`** (`200` samples) | **`51.5%` acc** (`48.0%` acc_norm) | `51.0%` acc (`50.5%` acc_norm) | **`+0.5 pts` acc** (`-2.5 pts` acc_norm) |
| **`hellaswag`** (`200` samples) | **`29.5%` acc · `35.5%` acc_norm** | `27.5%` acc · `26.0%` acc_norm | **`+2.0 pts` acc · `+9.5 pts` acc_norm** |

---

## `Chord v6.6` Empirical Results (Tesla T4)

All **Stages A–D** ran live on Tesla T4 (`sm_75`, PyTorch `2.14.1+cu130`, AMP FP16 + `GradScaler`, matched `base_lr` across Polar and AdamW with `polar_lr_scale = 0.35`) using [run_v66_benchmark.py](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_6_colab/run_v66_benchmark.py) ([t4_v66_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_6_colab/t4_v66_evidence.json)) and [cuda_chord_v66_megakernel_v4.py](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_6_colab/cuda_chord_v66_megakernel_v4.py) ([t4_mk4_v66_results.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_6_colab/t4_mk4_v66_results.json)). Every `ChordV66` training arm completed with **`0` reversible fallbacks**, **`0` skipped GradScaler steps**, and **`[0, 0]` bit-exact packed Q30 inversion**.

### Stage A–D Overview

| Eval Stage | Suite & Configuration | Measured Tesla T4 Outcome (AMP FP16) | Status | Artifacts |
|---|---|---|---|---|
| **Stage A — Lean-to-PyTorch + Polar + Megakernel V4 Gate** | `models_chord_v66`, `optim_chord_v66`, `models_dense_mm`, & `megakernel_v4` GPU `--self-test` | `4/4` PASS: `0.0` multi-CTA FP64 log-prefix err (`N = 1..8193`), `0.0` cross-doc/future leak, `0.0` paging cert violation, `49.8046875%` exact Clos-3 leg state cut (`49,344 B` vs `98,304 B`), `2.38e-7` CUDA Polar param err, `[0, 0]` AMP FP16 invert (`0` fallbacks at `N = 2048`) | **PASS (`4/4`)** | [t4_v66_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_6_colab/t4_v66_evidence.json) |
| **Stage B — Cross-Image Long-Span Memory Retention** | `d = 256, L = 4`, `350` steps (`64` train patches), eval at `64 / 256 / 1024` fine patches | **`ChordV66_Polar` (`1.74M`, `31` backbone tok, `117.2 MB` VRAM): `100.0% / 100.0% / 100.0%`** vs `StdDenseMM_Fine` (`4.00M`, `1,039` tok, `51.5×` FLOPs, `271.8 MB`): **`17.6% / 17.2% / 7.8%`** & `StdDenseMM_Summary`: **`21.1% / 14.8% / 10.9%`** | **Complete (PASS)** | [t4_v66_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_6_colab/t4_v66_evidence.json) |
| **Stage C1a — Swapped-Chart Fine Spatial Grounding** | `64×64` (`256` fine patches), `4×4` grid (`8` classes, `12.5%` chance), `400` scratch steps | `ChordV66_Polar` `19.38%` (`25.6%` top-1 cell recall = `4×` random, `150.7 MFLOPs`, `259.2 MB`) vs `StdDenseMM_Fine` `23.44%` (`2,057.9 MFLOPs` = `13.7×`, `735.3 MB`) & `StdDenseMM_Summary` `13.13%` *(all scratch ViTs undertrained at 400 steps)* | **Complete** | [t4_v66_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_6_colab/t4_v66_evidence.json) |
| **Stage C1b — Real CIFAR-10 `2×2` Spatial Mosaic VQA** | Real `torchvision` CIFAR-10 tiled to `64×64` (`256` fine patches), `700` scratch steps | **`ChordV66_Polar` leads all arms (`16.41%`, `57.7%` top-1 quadrant recall, `136.2 MFLOPs`, `270.6 MB`, `11.0 MB` opt state)** vs `ChordV66_AdamW` (`16.09%`, `13.5 MB` opt), `StdDenseMM_Fine` (`14.69%`, `15.0×` FLOPs, `736.4 MB`, `30.5 MB` opt), & `StdDenseMM_Summary` (`14.69%`) | **Complete** | [t4_v66_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_6_colab/t4_v66_evidence.json) |
| **Stage C2a — Public HuggingFace `ScienceQA` (Image VQA)** | `derek-thomas/ScienceQA` (`4,000` train / `1,000` val, `64×64` = `256` patches, `160` byte text, `6` epochs) | **`ChordV66_Polar` (`1.79M`, `176` tok, `1,263.5 MFLOPs`, `425.6 MB` VRAM): `42.50%` val acc (`+7.0 pts` over `StdDenseMM_Fine` `35.50%` at `2.81×` fewer FLOPs & `2.56×` less VRAM; `+7.8 pts` over `StdDenseMM_Summary` `34.70%`)** | **Complete (PASS)** | [t4_v66_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_6_colab/t4_v66_evidence.json) |
| **Stage C2b — Pure-Text `MQAR` + `TinyStories` (Polar vs AdamW)** | `d = 256, L = 6`: `MQAR` (`N = 256, 24 KV, 450 steps`) & `TinyStories` bytes (`N = 512, 500 steps`) | **MQAR:** **`ChordV66_Polar 99.96%`** (`8.38 MB` opt, `416 MB` VRAM) beats `ChordV66_AdamW 99.67%` (`12.11 MB` opt) & `StdDenseMM_Text 3.92%` (`40.47 MB` opt, `870 MB` VRAM). **TinyStories (`500` steps):** `ChordV66_AdamW 1.6832 bpb` (`3.21 PPL`), `ChordV66_Polar 1.7180 bpb` (`3.29 PPL`) (`1.62M` params, `417 MB` VRAM) vs `StdDenseMM_Text 1.6244 bpb` (`3.08 PPL`, `5.18M` params, `873 MB` VRAM) | **Complete** | [t4_v66_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_6_colab/t4_v66_evidence.json) |
| **Stage D — Certified Paging Crossover & Megakernel V4 (`N = 512..4096`)** | Identical-weights `SemanticEvidenceHeadV66` (`N = 512..4096`) + full training scaling (`d = 256, L = 6`) | **D1b Paging:** `100%` certificate validity across all `N` and `k ∈ {2, 4, 8}`; `1.56%` pages opened at `N = 4096` gives `actual_l2_max = 0.1167`. **D2 MKv4:** **`7.0×–7.94×` faster than eager `ChordV66`**, **`2.66×–2.87×` less VRAM than `StdDenseMM`** (`441–494 MB` vs `1,268–1,311 MB` at `N = 4096`, `0` fallbacks), while trailing FlashAttention SDPA wall-clock (`393 ms` vs `161 ms`) | **Complete** | [t4_v66_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_6_colab/t4_v66_evidence.json), [t4_mk4_v66_results.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_6_colab/t4_mk4_v66_results.json) |

### Multimodal & Polar-vs-AdamW Detailed Table (Live Tesla T4)

| Benchmark | Arm | Active Params | Backbone Seq Len | Fwd MFLOPs | Opt State (KB) | Peak VRAM (MB) | Primary Metric |
|---|---|---:|---:|---:|---:|---:|---|
| **Stage B: Cross-Image Retention** (`64 / 256 / 1024` patches) | **`ChordV66_Polar`** | **1.74M** | **31** | **223.5** (`1024p`) | — | **117.2** | **`100.0% / 100.0% / 100.0%`** (`0` fallbacks) |
| **Stage B: Cross-Image Retention** | `ChordV66_Unprotected` | 1.74M | 31 | 223.5 (`1024p`) | — | 127.7 | `100.0% / 100.0% / 100.0%` *(lexical pointer preserved recall)* |
| **Stage B: Cross-Image Retention** | `StdDenseMM_Fine` | 4.00M | 1,039 | 11,503.3 (`1024p`) | — | 271.8 | `17.58% / 17.19% / 7.81%` |
| **Stage B: Cross-Image Retention** | `StdDenseMM_Summary` | 3.96M | 31 | 215.2 (`1024p`) | — | 166.4 | `21.09% / 14.84% / 10.94%` |
| **Stage C2a: ScienceQA Image VQA** (`4k` tr / `1k` val, `64×64`) | **`ChordV66_Polar`** | **1.79M** | **176** | **1,263.5** | — | **425.6** | **`42.50%` val acc** (`val_loss 1.2236`) |
| **Stage C2a: ScienceQA Image VQA** | `StdDenseMM_Fine` | 4.05M | 416 | 3,544.2 | — | 1,089.2 | `35.50%` val acc (`val_loss 1.1421`) |
| **Stage C2a: ScienceQA Image VQA** | `StdDenseMM_Summary` | 4.02M | 176 | 1,326.4 | — | 576.3 | `34.70%` val acc (`val_loss 1.1256`) |
| **Stage C1b: Real CIFAR-10 `2×2` Mosaic** (`64×64`, `700` steps) | **`ChordV66_Polar`** | **1.73M** | **19** | **136.2** | **11,024** | **270.6** | **`16.41%` val acc** (`57.7%` top-1 quad recall) |
| **Stage C1b: Real CIFAR-10 `2×2` Mosaic** | `ChordV66_AdamW` | 1.73M | 19 | 136.2 | 13,511 | 280.3 | `16.09%` val acc (`60.3%` top-1 quad recall) |
| **Stage C1b: Real CIFAR-10 `2×2` Mosaic** | `StdDenseMM_Fine` | 3.98M | 259 | 2,040.0 | 30,474 | 736.4 | `14.69%` val acc (`15.0×` FLOPs) |
| **Stage C2b: Pure-Text MQAR** (`N = 256, 24 KV, 450 steps`) | **`ChordV66_Polar`** | **1.62M** | **256** | — | **8,383** | **416.0** | **`99.96%` val acc** (`opt 10.48 ms`) |
| **Stage C2b: Pure-Text MQAR** | `ChordV66_AdamW` | 1.62M | 256 | — | 12,113 | 431.1 | `99.67%` val acc (`opt 8.25 ms`) |
| **Stage C2b: Pure-Text MQAR** | `StdDenseMM_Text` | 5.18M | 256 | — | 40,474 | 870.2 | `3.92%` val acc (`opt 26.97 ms`) |
| **Stage C2b: TinyStories Bytes** (`N = 512, 500 steps`) | `ChordV66_Polar` | **1.62M** | 512 | — | **8,383** | **417.3** | `1.7180 bpb` (`3.29 PPL`) |
| **Stage C2b: TinyStories Bytes** | `ChordV66_AdamW` | 1.62M | 512 | — | 12,113 | 433.4 | `1.6832 bpb` (`3.21 PPL`) |
| **Stage C2b: TinyStories Bytes** | `StdDenseMM_Text` | 5.18M | 512 | — | 40,474 | 872.6 | **`1.6244 bpb`** (`3.08 PPL`, `3.20×` params) |

### Stage D2 Detailed Table: Megakernel V4 Multi-CTA Scaling (`N = 512..4096`, `d = 256, L = 6, H = 4`, AMP FP16)

| Context (`8,192` tok/step for `N ≥ 1024`) | `ChordV66` Eager PyTorch (`1.62M`) | **`ChordV66` Megakernel V4 + Polar (`1.62M`)** | `StdDenseMM` Flash SDPA (`5.18M`) | MKv4 vs Eager | MKv4 VRAM vs `StdDenseMM` |
|---|---:|---:|---:|---|---|
| **`N = 512, B = 8`** | `898.9 ms` (`590.9 MB`) | **`125.4 ms` (`315.2 MB`)** | `35.4 ms` (`550.7 MB`) | **`7.17×` faster, `1.87×` less VRAM** | **`1.75×` less VRAM** (`0` fallbacks) |
| **`N = 1024, B = 8`** | `1,616.4 ms` (`1,084.8 MB`) | **`230.8 ms` (`464.8 MB`)** | `79.9 ms` (`1,003.6 MB`) | **`7.00×` faster, `2.33×` less VRAM** | **`2.16×` less VRAM** (`0` fallbacks) |
| **`N = 2048, B = 4`** | `2,014.1 ms` (`1,087.9 MB`) | **`277.6 ms` (`469.3 MB`)** | `107.6 ms` (`1,104.1 MB`) | **`7.25×` faster, `2.32×` less VRAM** | **`2.35×` less VRAM** (`0` fallbacks) |
| **`N = 4096, B = 2`** | `3,120.4 ms` (`1,095.8 MB`) | **`393.2 ms` (`493.7 MB`)** | `161.1 ms` (`1,310.9 MB`) | **`7.94×` faster, `2.22×` less VRAM** | **`2.66×` less VRAM** (`0` fallbacks) |

*(In the separate multimodal `MK4` benchmark [t4_mk4_v66_results.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_6_colab/t4_mk4_v66_results.json) with `32×32` images at `N = 512..4096`, `ChordV66_V4_Polar` (`2.15M` params) stayed flat at `269.0 / 419.8 / 420.7 / 441.2 MB` peak VRAM vs `StdDenseMM`'s `508.2 / 963.0 / 1,059.5 / 1,267.7 MB` — **`2.87×` less VRAM at `N = 4096`** with `0` skipped GradScaler steps. In Stage D1b certified paging across `N = 512..4096` with `k = 4` open pages, `cert_valid_frac = 1.000` at every length with `actual_l2_max = 0.2777 / 0.1999 / 0.1427 / 0.1167` opening `12.5% / 6.25% / 3.12% / 1.56%` of pages.)*

### `Chord v6.6 V4.1` Targets 1–3 Campaign (Live Tesla T4 — [t4_v66_v41_targets_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_6_colab/t4_v66_v41_targets_evidence.json))

All three follow-up engineering targets were formally anchored in [OptimizationAndPagingBoundsV66.lean](https://github.com/Llaminar/chord/blob/main/Chord/OptimizationAndPagingBoundsV66.lean) (4-round Astra 6.3 `xhigh` audit + `0` register spills across `sm_75..sm_120`) and executed live on Tesla T4 (`4/4` self-tests PASS including live GPU `C1-R3` conflicting-watermark, `H2` subnormal/cancellation, `M5` cache-metadata, `H4` negative-doc, and `H5` `k_open = 12` regressions; `flash_v41_max_fwd_err_vs_fp64 = 0.000612`, `flash_v41_max_grad_rel_err_vs_fp64 = 0.001106`, `paged_v41_max_diff_vs_eager = 0.0`).

#### Target 1: Megakernel V4.1 Multimodal Scaling (`N = 512..8192`, WMMA Flash Semantic + `fast_train=True`)

| Multimodal Context (`d = 256, L = 6, H = 4`, AMP FP16) | `MKv4.1` Strict (`2.15M`) | **`MKv4.1` `fast_train=True` (`2.15M`)** | `StdDenseMM` Flash SDPA (`5.72M`) | `fast_train` vs `StdDenseMM` Speed / VRAM |
|---|---:|---:|---:|---|
| **`N = 512, B = 8`** | `157.67 ms` (`231.6 MB`) | **`96.01 ms` (`230.8 MB`)** | `39.54 ms` (`502.3 MB`) | `0.412×` speed · **`2.18×` less VRAM** (`0` skips/fallbacks) |
| **`N = 1024, B = 8`** | `238.53 ms` (`414.5 MB`) | **`168.76 ms` (`413.2 MB`)** | `81.71 ms` (`957.3 MB`) | `0.484×` speed · **`2.32×` less VRAM** (`0` skips/fallbacks) |
| **`N = 2048, B = 4`** | `258.51 ms` (`418.1 MB`) | **`192.94 ms` (`416.7 MB`)** | `105.72 ms` (`1,056.6 MB`) | `0.548×` speed · **`2.54×` less VRAM** (`0` skips/fallbacks) |
| **`N = 4096, B = 2`** | `338.40 ms` (`428.2 MB`) | **`239.05 ms` (`426.8 MB`)** | `157.95 ms` (`1,265.7 MB`) | `0.661×` speed · **`2.97×` less VRAM** (`0` skips/fallbacks) |
| **`N = 8192, B = 1`** | `413.79 ms` (`449.9 MB`) | **`330.54 ms` (`449.5 MB`)** | `252.62 ms` (`1,698.9 MB`) | **`0.764×` speed · `3.78×` less VRAM** (`0` skips/fallbacks) |

#### Target 2: Fused GPU Certified Paged Retrieval (`Q = 1` Decode) & Zero-Bleed Spherical K-Means Tightness

| Memory Length `N` (`D = 64, K = 4, P = 32, k_open = 4`, `Q = 1`) | WMMA FlashDense (`ms`) | **Fused CUDA PagedQuery (`ms`)** | Paged Build (`ms`) | **Query Speedup** | `cert_valid` | `actual_l2` ≤ **`cert_l2`** |
|---|---:|---:|---:|---:|---:|---|
| **`N = 512`** | `0.279` | `0.419` | `0.134` | `0.67×` | `1.000` | `0.0208 ≤ 1.551` |
| **`N = 1024`** | `0.613` | **`0.561`** | `0.200` | **`1.09×`** | `1.000` | `0.0182 ≤ 1.832` |
| **`N = 2048`** | `1.220` | **`0.867`** | `0.326` | **`1.41×`** | `1.000` | `0.0326 ≤ 6.641` |
| **`N = 4096`** | `2.393` | **`0.770`** | `0.325` | **`3.11×`** | `1.000` | `0.0184 ≤ 9.172` |
| **`N = 8192`** | `2.810` | **`1.367`** | `0.607` | **`2.06×`** | `1.000` | `0.0099 ≤ 10.450` |
| **`N = 16384`** | `5.472` | **`2.711`** | `1.141` | **`2.02×`** | `1.000` | `0.0054 ≤ 11.165` |

- **Zero-Bleed Spherical K-Means Key Clustering (`N = 4096`, `16` clusters, `τ = 4`):**
  - Inside Lean `< arcsinh(1)` regime (`tight_l2_r012`): `R_ball` **`1.054 → 0.135`** (`7.8×` tighter), certified bound **`16.000 → 2.899` (`5.52×` tighter)**, `cert_valid = 1.000`.
  - At Lean `arcsinh(1)/(τ‖q‖₂) ≈ 0.2203` boundary (`boundary_l2_r020`): `R_ball` **`1.058 → 0.224`**, certified bound **`16.000 → 5.236` (`3.06×` tighter)**, `cert_valid = 1.000`.
  - High-noise isotropic (`noisy_coord_s010`): `R_ball` `1.045 → 0.683`, certified bound remains `16.000` (`> arcsinh(1)`, confirming exact regime separation).
- **Converged Scratch Vision Grounding (`T2b` & `T2c`):**
  - `T2b` Swapped-Chart (`4×4`, `256` patches, `1,600` steps, `n_summary = 8`): `ChordV66_Polar_MKv41` `21.58%` (`swap_both 0.0%`, `93.0 MFLOPs`, `430.8 MB`) vs `StdDenseMM_Fine` `39.55%` (`swap_both 17.09%`, `2,057.9 MFLOPs` = `22.1×`, `1,367.2 MB`) & `StdDenseMM_Summary` `19.82%` (`89.3 MFLOPs`).
  - `T2c` Real HF `uoft-cs/cifar10` `2×2` Spatial Mosaic (`2,400` steps + flip/shift aug): `ChordV66_Polar_MKv41` **`18.67%`** (`308.4 s`, **`136.2 MFLOPs`**, **`440.4 MB`**) essentially ties `StdDenseMM_Fine` `18.98%` (`328.4 s`, `2,040.0 MFLOPs` = `15.0×`, `1,358.6 MB`) while running faster in wall-clock time.

#### Target 3: Clos-3 Polar Calibration (`TinyStories` `1,500` Steps = `12.3M` Tok + `MQAR` + `ScienceQA`)

| Real-Horizon `TinyStories` Arm (`N = 512, B = 16, 1,500` steps) | Active Params | Opt State | Peak VRAM | **`val_bpb`** | **`val_PPL`** | `MQAR` (`500` steps) | `ScienceQA` (`6` ep) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ChordV66_Polar_s100` (`s = 1.0, floor = 0.0`)** | **1.62M** | **8.19 MB** | 440.8 MB | **`1.0462`** | **`2.07`** | **`96.94%`** | `33.60%` (`2` skips) |
| **`ChordV66_Polar_s065` (`s = 0.65, floor = 0.0`)** | **1.62M** | **8.19 MB** | **400.8 MB** | **`1.0478`** | **`2.07`** | — | — |
| **`ChordV66_Polar_Trust_s100` (`s = 1.0, floor = 5e-5`)** | **1.62M** | **8.19 MB** | **400.8 MB** | **`1.0599`** | **`2.08`** | `65.54%` | **`37.10%`** (`1` skip) |
| **`ChordV66_Polar_s035` (`s = 0.35, floor = 0.0`)** | **1.62M** | **8.19 MB** | **400.8 MB** | `1.0788` | `2.11` | **`97.25%`** | `42.50%` *(Stage C2a)* |
| `ChordV66_AdamW` | 1.62M | 11.83 MB | 404.4 MB | `1.0883` | `2.13` | `65.32%` | `39.30%` (`1` skip) |
| `StdDenseMM_Text` (Flash SDPA) | 5.18M (`3.2×`) | 39.53 MB (`4.8×`) | 845.1 MB (`2.1×`) | `1.1070` | `2.15` | `3.92%` *(Stage C2b)* | `35.50%` *(Stage C2a)* |

---

## `Chord v6.5` Empirical Results (Tesla T4)

All **Stages 0–4** ran under **one unified configuration** (`alpha = 1.0`, `window = 24`, `chunk_size = 32`, `use_lattice_reversible = True`, AMP FP16, unified AdamW, zero prose-vs-synthetic toggles, zero blanket `ptr_drop`) strictly on audited commit `5fdf677` ([t4_v65_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_5_colab/t4_v65_evidence.json), SHA-256 `ef0f9d14a738...`), alongside **Stage 5** live Tesla T4 verification of **Megakernel V3** ([t4_v65_megakernel_v3_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_5_colab/t4_v65_megakernel_v3_evidence.json)). Every single `ChordV65` training arm across all stages finished with **`0` reversible fallbacks** and **`[0, 0]` bit-exact packed Q30 inversion**.

### Stage Summary

| Eval Stage | Suite & Scale | Unified T4 Measured Outcome (`s = 4099`, AMP FP16) | Status | Artifacts |
|---|---|---|---|---|
| **Stage 0 — Lean-to-PyTorch Conformance & Audit** | [models_chord_v65.py](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_5_colab/models_chord_v65.py) CPU + CUDA `--self-test` & Astra 6.3 R1–R8 audit | `0` discrepancies vs brute-force `suffixBackoffSpec`, masked null softmax, clipped erasure, interior/saturated autograd, `[0, 0]` packed Q30 reversal, train/eval parity, and code-vs-Lean audit PASS | **PASS** | [models_chord_v65.py](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_5_colab/models_chord_v65.py), [run_v65_benchmark.py](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_5_colab/run_v65_benchmark.py) |
| **Stage 1 — Synthetic Stress Suite (`T1–T5`)** | `d = 128, L = 4`, reversible, `T1–T5` | `7/10` strict gates PASS: `T1 = 100%` (all 8 recall/extrap slices up to `N = 384`), `T2_rev / T2_fwd = 100%` accuracy (`100%` pair), `T4 = 100%` count/mean/dup (`MAE = 1.66e-4`), **`T5 = 100%` (`reset_logit_shift = 0.261 ≤ 0.35`)**; honest misses on `T3` 16-role near/far (`84.4%` / `83.8%` acc) & `T2_rev` layer-2 bridge gate; `0` fallbacks, `[0, 0]` invert | **Complete (`7/10`)** | [t4_v65_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_5_colab/t4_v65_evidence.json) |
| **Stage 2 — HazyResearch Yardstick (`Zoology MQAR` + `MAD-Lab`)** | Upstream `zoology` (`V = 8192, N = 64..1024, KV = 4..256`) + `mad-lab` 6 tasks (`d = 128, L = 2`, reversible) | **Zoology MQAR:** **`ChordV65 99.97%`** (`99.98%` @ `N=1024/256KV`) vs `StdDense 5.89%` (`0.08%` extrap) & `NoPtr 4.47%`. **MAD `fuzzy-in-context-recall`:** **`ChordV65 98.77%` (`loss 0.041`) beats `StdDense 98.59%` (`loss 0.082`) and crushes `ChordV64_Full 43.97%` (`+54.8 pts`)**! Full 6-task breakdown below | **Complete (PASS)** | [t4_v65_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_5_colab/t4_v65_evidence.json) |
| **Stage 3 — TinyStories Prose & Counterfactual Role Binding** | `d = 256, L = 6`, `1,500` steps (`24.58M` tok), `N = 512 -> 1024`, `96/160/400`-tok counterfactuals | **`ChordV65` (`1.08M` body vs `StdDense 4.82M`):** `N = 512 PPL 9.081`, **`N = 1024 PPL 8.880`** (improves `-0.201` on `2×` extrap; **beats `StdDense 11.015` by `-2.135` PPL**), **zero pointer drag** (beats `NoPtr 9.468 / 9.285` and `ChordV64_Full 9.315 / 9.127`), and **`+21.65σ / +20.09σ / +20.71σ` (`51% / 44% / 28%` both-correct)** vs `StdDense` (`1% / 0% / 0%`) | **Complete (PASS)** | [t4_v65_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_5_colab/t4_v65_evidence.json) |
| **Stage 4 — Isolated Delta Lag-1 A/B** | Matched 1-variable A/B (`--lag-pairs both`) on MAD fuzzy & TinyStories prose | **Keep `delta_lag_keys = False` (lag-0) as canonical:** with pointer, `LagDelta` tied MAD fuzzy (`98.75%` vs `98.77%`), trailed prose (`9.184 / 8.983` vs `9.081 / 8.880`), and dropped `400`-tok counterfactual (`11%` vs `28%`); without pointer, `LagDelta` improved raw prose (`9.314 / 9.116`) but collapsed MAD fuzzy (`22.12%` vs `28.10%`) and counterfactuals (`0%` vs `52% / 42% / 18%`), empirically confirming [`delta_lagged_can_hurt_same_position`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1311) | **Complete** | [t4_v65_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_5_colab/t4_v65_evidence.json) |
| **Stage 5 — Fused CUDA Megakernel V3 (Tesla T4 `sm_75`)** | Single-CU C++/CUDA extension (`WMMA 16×16` Clos-3 & SwiGLU-FFN, `float4` 8-thread sub-warp Window, `TRI36` 4×4 Delta V3, SMEM-cached post-mixer, speculative Q30 rails) | **Beats `StdDense` at BOTH `N = 512` (`228.8 ms` vs `233.0 ms`, `3.55×` less VRAM) AND `N = 1024` (`234.5 ms` vs `352.9 ms`, `1.50×` faster, `4.50×` less VRAM)** — `~5.8×` faster than eager, `100%` `--self-test` PASS (`[0, 0]` invert, `0` fallbacks), offline-audited by Astra 6.3 (`152/152` specializations, `0` spills on `sm_75` & `sm_86`) | **T4 Complete** *(multi-GPU / `N > 1024` in v6.6)* | [cuda_chord_v65_megakernel_v3.py](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_5_colab/cuda_chord_v65_megakernel_v3.py), [t4_v65_megakernel_v3_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_5_colab/t4_v65_megakernel_v3_evidence.json) |

### Stage 2 Detailed Table: HazyResearch Yardstick (`Zoology MQAR` + `MAD-Lab`, `s = 4099`)

| Benchmark (`d = 128, L = 2`, AMP FP16) | `ChordV65` | `ChordV65_NoPtr` | `ChordV64_Full` | `StdDense` |
|---|---:|---:|---:|---:|
| **Zoology MQAR** (overall / `N=1024, KV=256`) | **99.97% / 99.98%** | 4.47% / 0.06% | 99.91% / 99.73% | 5.89% / 0.08% |
| **MAD `in-context-recall`** | **100.00%** | 99.999% | 100.00% | 99.999% |
| **MAD `noisy-in-context-recall`** | **100.00%** | 99.996% | 100.00% | 100.00% |
| **MAD `fuzzy-in-context-recall`** | **98.77%** (loss `0.041`) | 28.10% | 43.97% | 98.59% (loss `0.082`) |
| **MAD `selective-copying`** | 99.92% | **100.00%** | 99.995% | **100.00%** |
| **MAD `compression`** | 32.88% | 32.16% | **36.66%** | 33.67% |
| **MAD `memorization`** | **100.00%** | **100.00%** | **100.00%** | **100.00%** |

*(On `MAD fuzzy-in-context-recall`, `ChordV65`'s masked-null abstention behaves exactly as proven in Lean: unigram collisions abstain at `mean_pi0 = 0.9891`, bigram collisions at `mean_pi0 = 0.9145`, and 3-gram matches route with `mean_copy_weight = 0.7409` at `99.89%` accuracy.)*

### Stage 3 & 4 Detailed Table: TinyStories Reversible Prose (`d = 256, L = 6`, `1,500` Steps, `s = 4099`)

| Model | Body / Total Params | `N = 512` Val PPL | `N = 1024` Val PPL | Counterfactual Both-Correct (`96 / 160 / 400` tok) | Counterfactual `paired_t` (`96 / 160 / 400`) | Eager VRAM (Fallbacks / Invert) |
|---|---:|---:|---:|---|---|---|
| **`ChordV65` (Canonical)** | **1.08M** / 2.13M | **9.081** | **8.880** (`-0.201`) | **51% / 44% / 28%** | **+21.65σ / +20.09σ / +20.71σ** | 1,828.9 MB (`0` / `[0, 0]`) |
| **`ChordV64_Full`** | 1.08M / 2.13M | 9.315 | 9.127 | 48% / 44% / 15% | +16.80σ / +16.33σ / +14.50σ | 1,828.5 MB (`0` / —) |
| **`ChordV65_NoPtr`** | 1.08M / 2.13M | 9.468 | 9.285 | 52% / 42% / 18% | +22.83σ / +21.60σ / +20.48σ | 1,729.9 MB (`0` / `[0, 0]`) |
| **`ChordV65_LagDelta`** | 1.08M / 2.13M | 9.184 | 8.983 | 56% / 41% / 11% | +15.16σ / +14.69σ / +10.11σ | 1,796.5 MB (`0` / `[0, 0]`) |
| **`ChordV65_NoPtr_LagDelta`** | 1.08M / 2.13M | 9.314 | 9.116 | 0% / 0% / 0% | -12.40σ / -14.35σ / -14.29σ | 1,698.4 MB (`0` / `[0, 0]`) |
| **`StdDense` (Baseline)** | **4.82M** / 5.87M | 7.814 | **11.015** (`+3.201`) | 1% / 0% / 0% | -9.31σ / -3.16σ / +9.40σ | 3,636.0 MB (—) |

### Stage 5 Detailed Table: Live Tesla T4 (`sm_75`) Megakernel V3 Speed & VRAM (`16,384` tok/step, AMP FP16)

| Context (`d = 256, L = 6, H = 4, D = 64, W = 24, C = 32, V = 4096`) | `StdDense` (PyTorch SDPA/cuBLAS) | `ChordV65` Eager | Megakernel V2 | **Megakernel V3** | **V3 vs `StdDense`** |
|---|---:|---:|---:|---:|---|
| **`N = 512, B = 32`** | `233.0 ms/step` (`3,639.5 MB`) | `~1,416 ms` (`1,828.9 MB`) | `264.1 ms` (`1,025.0 MB`) | **`228.8 ms/step` (`1,025.0 MB`)** | **`1.02×` faster (`-4.2 ms`), `3.55×` less VRAM** |
| **`N = 1024, B = 16`** | `352.9 ms/step` (`4,815.7 MB`) | `~1,328 ms` (`1,830 MB`) | `272.3 ms` (`1,047.6 MB`) | **`234.5 ms/step` (`1,070.2 MB`)** | **`1.50×` faster (`-118.4 ms`), `4.50×` less VRAM** |

*(Doubling context `N = 512 -> 1024` increases `StdDense` step time by **`+51.5%`** and VRAM by `+1.18 GB`, whereas **Megakernel V3 stays nearly flat (`+2.5%`, `228.8 -> 234.5 ms`)** with `0` fallbacks and `[0, 0]` bit-exact packed Q30 inversion across all tested AMP FP16 configurations.)*

---

## Prior Certified Empirical Baselines (`v5` – `v6.4`)

The `Chord v6.5` design draws directly on earlier controlled, SHA-256-audited ablations across `v5` through `v6.4`:

| Track / Generation | Scope | Verified Results & Honest Caveats | Primary Artifacts |
|---|---|---|---|
| **`Chord v5-Opt` & `v5-Arch`** | Geometry-aware optimizer (`49.22%` smaller leg state at `d=8192`) + L1-BIBO scan + Hybrid Vocab | `12/12` fresh SHA-256 shards bit-for-bit: `100%` (`14,400/14,400`) fresh recall; `60/60` wins vs AdamW on selected-rate CE work, equal-horizon work, and peak memory (joint-hit work had losses); `4/4` `V=512` semantic wins (`-46.35%` work vs `v4a`) | [v5_opt/report.md](https://github.com/Llaminar/chord/blob/main/benchmarks/v5_opt/report.md), [v5_arch/report.md](https://github.com/Llaminar/chord/blob/main/benchmarks/v5_arch/report.md) |
| **`Chord v5-MoE` & Rig Roofline** | Reversible `G`-branch Sparse MoE + event-clock `v5-Opt` + `4× MI50 + 2× 3090 + 2× CPU` roofline | `7/7` cmds, `23,604` FD coords `0` skips; `192/192` endpoints passed dyadic reversibility (`max δ = 4.72e-14` on `MO`, `1.13e-13` overall on `MA`); `30B` (`3B` active) fits `243.9 GB` RAM @ `128K` (`2,845–4,877 tok/s` Gen4 roof) | [v5_moe/report.md](https://github.com/Llaminar/chord/blob/main/benchmarks/v5_moe/report.md), [chord_v5_moe_benchmark.py](https://github.com/Llaminar/chord/blob/main/benchmarks/v5_moe/chord_v5_moe_benchmark.py) |
| **Tracks C1 & C2 (`rig14`)** | Curvature (`BKFAC`/`BSHAMP`/`BPOLAR`)/`ALS`/`MTP` + `SEL-BWD`/`REV-MoD`/`GROW` + `14`-GPU rig | Negative C1 result (`v5-Opt` beat all candidates on `≥ 210/240` pairs); `REV-MoD` disqualified for causal leak; `rig14` (`35%` MFU, `3.06 B/p` state): `55–205d` per `100B` tok on selected `30B/0.8B–90B/3B` mixed/INT8 runs (`331.5d` for `90B/6B` mixed pipe) | [train_accel_opt/report.md](https://github.com/Llaminar/chord/blob/main/benchmarks/train_accel_opt/report.md), [train_accel_compute/report.md](https://github.com/Llaminar/chord/blob/main/benchmarks/train_accel_compute/report.md) |
| **Track D (`Chord v6` Reality Check)** | Full unsimplified `v6` (`286,636` FD coords `0` skips) vs Dense / `DenseQK` / `noPtr` / `LSH` | In tested FP `v6`, `36/36` basis certificates failed (`4/36` rel Frobenius error `> 1/8`, max `14.4102%`) vs `1,051,392/1,051,392` `0`-bit-flip lattice words (`v6` + `LSH`); exposed `2`-factor Monarch `T7` prose gap and unerasable pointer leakage | [v6_semantic/report.md](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_semantic/report.md), [chord_v6_semantic.cpp](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_semantic/chord_v6_semantic.cpp) |
| **Phase 1 & 2 (`Dense` + `Chord v6.1`)** | Colab T4 `StdDense`/`RevDense` controls + `O(d^(3/2))` 3-factor `Clos-Monarch` (`c192538`) | All `5` arms `10/10` synthetic; `0` bit flips; `34.5×` WY triangular Delta speedup; **`6.25×` T4 VRAM cut** (`7.37 GB -> 1.18 GB`); removing pointer (`NoPtr`) worsened TinyStories PPL (`11.648 -> 12.335` @ `512`, `11.429 -> 12.140` @ `1024`) | [v6_1_colab/README.md](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_1_colab/README.md), [t4_v61_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_1_colab/t4_v61_evidence.json) |
| **Phase 2.3 (`Chord v6.3`, `6ab6319`)** | `α = 1.0`, `β ≤ 1.5`, calibrated Window/Delta RMS (`0.0641` vs `0.0649`), exact `k`-factor WD (`1.05M` body) | `10/10` synthetic (`T5 shift 0.343` = `7.9×` cleaner than `StdDense`); TinyStories `N=512 PPL 9.674`, **`N=1024 PPL 9.475`** (beats `StdDense 10.722` & `RevDense 11.096`) | [models_chord_v63.py](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_1_colab/models_chord_v63.py), [t4_v63_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_1_colab/t4_v63_evidence.json) |
| **HazyResearch Yardstick (`v6.3`, `3e49591`)** | Upstream `Zoology MQAR` (`V=8192`) + `MAD-Lab` 6-task suite (`d=128, L=2`, reversible) | Zoology 7-slice **`ChordV63 99.89%`** (ep 1, `99.65%` @ `1024/256KV`) vs `StdDense 86.08%`; MAD competitive on `5/6` tasks (beat `StdDense` on 3, narrowly trailed selective-copying `99.94%` vs `99.96%` & memorization `99.97%` vs `100%`), isolating `fuzzy-in-context-recall` (`54.26%` / `30.58%` vs `98.84%`) | [hazy_yardstick/README.md](https://github.com/Llaminar/chord/blob/main/benchmarks/hazy_yardstick/README.md), [t4_hazy_v63_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/hazy_yardstick/t4_hazy_v63_evidence.json) |
| **Phase 2.4 (`Chord v6.4`, `1b98839` / `cf47db7` / `4837624`)** | `SeqSingleShear` + FP16 `mod 64` packed rails + `ConjunctiveShortConv` + `O(√d)` gate cap (all arms reversible) | `0` int/logit/grad diff on FP16 packing; TinyStories **`N=512 PPL 9.283`**, **`N=1024 PPL 9.095`** (`-1.63` ahead of `StdDense`), standardized paired-effect role binding **`+8.85σ / +9.42σ / +9.15σ`** (`27% / 19% / 7%` both-correct at `96/160/400` tok); see `v6.4` MAD & `ptr_drop` breakdown below | [v6_4_colab/README.md](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_4_colab/README.md), [models_chord_v64.py](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_4_colab/models_chord_v64.py), [t4_v64_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_4_colab/t4_v64_evidence.json), [t4_v64_ptr_evidence.json](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_4_colab/t4_v64_ptr_evidence.json) |

#### `Chord v6.4` MAD & Pointer-Dropout Findings (Motivating Unified `v6.5`)
- **MAD `fuzzy-in-context-recall` ablation (up to `25` epochs — `18 / 20 / 23 / 25 / 25`, `d = 128, L = 2`, reversible):** `Control 43.60%` → `SeqShear 45.00%` → `ConjKey 54.86%` (`+11.26 pts`, also switching the value conv and enabling packed rails) → `Full 56.10%` (`+12.51 pts`) → **`Full_NoPtr 72.64%`** (`+42.07 pts` over `v6.3_NoPtr` `30.58%` across generations/schedules, observing a `16.54`-point gap between `Full` and `Full_NoPtr`; note `31/67` shared parameter tensors differed at initialization under the same seed due to pointer RNG consumption, so this arm comparison does not isolate pointer reliance as the sole causal mechanism).
- **Bit-reversible `ptr_drop = 0.50` A/B (`4837624`):** Improved MAD `fuzzy-in-context-recall` by `+4.80 pts` (`56.10% -> 60.91%`, whereas hard warmup failed at `45.3%` / `43.6%`) and achieved **`99.95%`** on 7-slice `Zoology MQAR` (`99.94%` @ `1024/256KV`), **but** hurt TinyStories (`9.500 / 9.321` PPL, `+1.2–2.2σ` role binding) — motivating the unified `v6.5` suffix-backoff + masked-null deep readout without blanket dropout.

---

## Why Chord Exists (Historical `v6.7` From-Scratch Architecture)

A standard Transformer relies on a single dense `O(N²)` softmax attention mechanism to handle three very different sequence-modeling jobs at once — and when extended to images or audio, dumps hundreds or thousands of fine media patches straight into the same quadratic attention stack:

1. **Read local grammar and syntax** over the last few dozen tokens.
2. **Track evolving semantic state** across paragraphs, documents, and interleaved media spans.
3. **Remember and retrieve exact names, facts, paraphrases, and fine visual patches** from thousands of tokens earlier.

Meanwhile, conventional stored-activation backpropagation saves every layer's intermediate activations in GPU memory (`O(L·B·N·d)` VRAM, though Transformers can trade extra recomputation for memory via gradient checkpointing). Combined with dense `O(d²)` projection weights, `2×` FP32 AdamW moment buffers, and `O(L·N·d)` inference KV caches, dense multimodal Transformers hit steep compute, parameter, and memory walls as sequence length `N`, resolution, and depth `L` scale.

**Chord v6.7** separates these responsibilities from first principles in **Arithmetic Tensor Geometry (ATG)** and formalizes every architectural, paging, optimization, stability, and streaming-inference property in Lean 4:

- **Split sequence memory into three specialized linear-in-`N` backbone channels** — a *document- & completed-event-masked local sliding window* for syntax, a *compressed associative matrix scratchpad with protected instruction heads* for evolving state across media spans, and a *typed pre-truncation suffix-backoff bookmark with frozen media erasure clock* for exact and fuzzy lexical recall.
- **Replace the quadratic vision stem with a linear `O(P)` `ChordVisionStemV67` & 3-Tier Certified Adaptive Visual Memory** — `NormalizedBiExpScan2D` (exact tridiagonal inverse + uniform BIBO stability, coalesced SM 7.5 CUDA scan) + `FusedClos3Linear` shrinks vision stem parameters by **`67.94%`** (`172,032` vs `536,576`) and scales as `O(P)` (`19.13×` fewer MACs at `256×256` and `5.09×` fewer MACs / `11.57×` less VRAM at `1024×1024` vs Dense ViT), while keeping fine visual patches (`V7`) strictly outside the reversible rails with only `8–16` summary tokens (`V8`) inside the backbone (`[-0.04, 0.04]` `rail_norm` cap for `200×` Q30 headroom).
- **Upgrade the External Semantic Head (`SemanticEvidenceHeadV67`) with Geometry-Aware Training (`L_compact`), Low-Rank & §VI.4 Secant Exponential Page Moments, Clos-3 Projections, & Multi-Hop / Top-1 Logit Certification** — compressing first-order page moments by `4×–8×` (`rank-8` / `rank-4` = `0.564×` / `0.314×` raw KV), tightening Tier-1 error bounds **`6.305×`** via the secant inequality `1 - sech(Δ) < cosh(Δ) - 1`, cutting semantic-head parameters `5.06× → 15.03×` (`d = 256..2048`) with `Clos-3` projections, and certifying exact `Top-1` preservation and sharp `2·tanh(ε/2)` Softmax-TV bounds.
- **Run every layer on two bit-exact integer rails (`O(1)` boundary storage in depth `L`)** — subtracting layer increments `f + g` in reverse recovers exact 64-bit rails with **0 bit flips**, even when `G` contains discontinuous Top-K Sparse MoE routing.
- **Eliminate AdamW completely with `ChordATGOptim` (`O6`, exact `4N` persistent state bytes, `0` AdamW groups) + Lean Part V.4 Box-Bounded `RMSNorm` (`[-4.0, +4.0]`) + SM 7.5 Batched Kernels** — unifying all 4 ATG parameter geometries (`clos3_block`, `rect_matrix` / `BlockPolar-NS`, `vocab/head/tied/pos_row`, `filter_dw`/`scalar_softsign`) with an internal zero-slack alignment safeguard (`atgGuardedGroupStep`, `guard_gamma = 0.1`), permanent `[-4.0, +4.0]` box projections on non-rail `RMSNorm` gains (proving permanent FP16 `< 65,504` / Q30 SwiGLU safety at `0` extra bytes), and `11/11` `0`-spill SM 7.5 CUDA kernels (`<= 5` launches/step, `0` host syncs).
- **Deploy Unified Part VII Fused Streaming Inference (`ChordV67InferenceEngine`)** — provably exact prefill-then-decode streaming state (`O(1)` backbone + Split-K exact / Secant R4 summary / certified lazy secant) fused into CUDAGraphs that beat parameter-matched `Dense SDPA + KV` by **`2.16×–4.03×`** in decode throughput and **`6.38×–12.90×`** in cache memory at `L = 32,768` with `1.0000` greedy and autoregressive rollout parity.

The long-term engineering goal of Chord is to make **frontier-scale multimodal and language model training affordable on consumer heterogeneous hardware** (for example the Llaminar dev box, `2× RTX 3090` + `4×` to `12× AMD MI50` on PEX PCIe switches + dual-socket Xeon NUMA RAM), using persistent [Llaminar](https://github.com/Llaminar)-style megakernels.

---

## Architecture at a Glance

### End-to-End `Chord v6.7` Multimodal, AdamW-Free, & Certified Streaming Pipeline

In plain English, an interleaved text-and-image sequence flows through Chord v6.7 along **three coordinated paths** — trained end-to-end by **100% AdamW-free `ChordATGOptim` (`O6`, `4N` bytes)** and deployed via **Part VII Fused Streaming CUDAGraphs**:

1. **Linear `O(P)` Dual-Resolution Vision Stem (`ChordVisionStemV67`) & Typed Suffix Planner (top/left):** Text tokens embed directly onto the backbone, while each image passes through an `O(P)` 2D vision stem (`NormalizedBiExpScan2D` + `FusedClos3Linear`, `67.94%` fewer parameters than `v6.6`) that emits two outputs: `8–16` box-capped (`|rail_norm| ≤ 0.04`) summary tokens (`V8`) spliced into the backbone stream, and `64–4,096+` high-resolution 2D patch features (`V7`) stored externally in `FineEvidenceMemory` with centered simplex `(y, x)` coordinates and tile IDs. A parameter-free **pre-truncation typed 3-order suffix planner** computes the top-2 causal lexical `(slot, matchLen)` matches per document, skipping arbitrary interleaved media spans.
2. **The Bit-Exact Reversible Backbone with Box-Bounded `RMSNorm` (center):** The stream (`text + visual summaries`) is quantized onto a Q30 integer lattice (`2^30` scale) and packed into shared-residue rails `(u, v)`. Each block executes a **Sequential Single Shear** (`f = Q30(F(dequant(src), meta))`, `g = Q30(G(dequant(src + f)))`) with document- & completed-event-masked Window attention, protected Delta instruction heads, frozen-clock lexical erasure, and **Lean Part V.4 `[-4.0, +4.0]` box-bounded `RMSNorm` gains** guaranteeing permanent FP16/Q30 SwiGLU safety at `0` extra bytes. During backpropagation, subtracting `f + g` in reverse recovers exact 64-bit rails with **0 bit flips** (`O(1)` boundary storage in depth `L`).
3. **External Terminal Certified 3-Tier Secant Semantic + Lexical Readout (right — strictly outside `invert()`):** Chord dequantizes the terminal rail midpoint `H_L = norm_f((u_L + v_L) / (2 · 2^30))`, queries **`SemanticEvidenceHeadV67`** (with `Clos-3` or dense projections, GAT compactness loss `L_compact`, and 3-Tier Adaptive Visual Memory using rank-4/8 §VI.4 Secant exponential page moments) over both `H_L` rail memory and external `FineEvidenceMemory`, fuses the retrieved evidence via a zero-initialized nonlinear MLP, and adds the deep lexical copy bonus on top of `W_head · H_fused` — with certified `Top-1` preservation and Part VII streaming CUDAGraph decode.

```mermaid
flowchart TB
    TXT["Text tokens (is_lex = true)"]
    IMG["Raw image(s) (64 - 4,096+ fine patches)"]

    subgraph STEM["Phase 5C-1 - O(P) ChordVisionStemV67 & Typed Planner"]
        VSTEM["NormalizedBiExpScan2D + FusedClos3Linear: 8-16 rail_norm<=0.04 V8 summaries + V7 tiles"]
        P1["Pre-truncation typed 3-order suffix planner (per-doc, skips media spans)"]
        IMG --> VSTEM
        TXT --> P1
    end

    subgraph BACKBONE["Phase 0 - Bit-Exact Reversible Backbone (O(1) depth storage, |RMSNorm| <= 4.0)"]
        EMB["Interleave text + V8 summaries -> Q30 quantize -> checkedPackInitial (9/16 B)"]
        BLK["L SeqSingleShear blocks: Event-Masked Window + Protected Delta + Frozen-Clock Pointer"]
        REV["packedInvert: subtract f + g in reverse -> 0 bit flips, zero layer cache"]
        OPT["100% AdamW-Free ChordATGOptim O6 (4N bytes, guard_gamma=0.1, SM 7.5 5-launch batched)"]
        EMB --> BLK
        BLK -. "Identical saved metadata - zero routing tape" .-> REV
        OPT -. "4-geometry dual-norm + Part V.4 box bounds" .-> BLK
    end

    subgraph READOUT["Phase 5C-2 & Part VII - Certified 3-Tier Secant Semantic + Streaming Readout"]
        UNP["Unpack & dequantize -> H_L = norm_f((u_L + v_L) / (2 * 2^30))"]
        SEM["SemanticEvidenceHeadV67 (Clos-3/Dense, GAT L_compact, 3-Tier Secant R4/R8 + Split-K)"]
        HEAD["Vocab head: W_head * H_fused (Certified Top-1 & 2*tanh(eps/2) Softmax-TV)"]
        COPY["Frozen-clock deep lexical copy bonus: B_66(H_L, plan)"]
        OUT["Final logits = W_head * H_fused + B_66(H_L, plan) (CUDAGraph Streaming Decode)"]
        UNP --> SEM --> HEAD --> OUT
        UNP --> COPY --> OUT
    end

    TXT --> EMB
    VSTEM -- "8-16 V8 summary tokens" --> EMB
    VSTEM -- "External V7 FineEvidenceMemory" --> SEM
    P1 --> BLK
    P1 --> COPY
    BLK --> UNP

    classDef io fill:#1e293b,stroke:#64748b,color:#f8fafc,stroke-width:1.5px
    classDef plan fill:#1e3a5f,stroke:#60a5fa,color:#eff6ff,stroke-width:1.5px
    classDef rail fill:#14532d,stroke:#4ade80,color:#f0fdf4,stroke-width:1.5px
    classDef read fill:#4c1d95,stroke:#c084fc,color:#faf5ff,stroke-width:1.5px
    class TXT,IMG,OUT io
    class VSTEM,P1 plan
    class EMB,BLK,REV,OPT rail
    class UNP,SEM,HEAD,COPY read
```

---

### Inside One `Chord` Mixer Block (`F`): Three Specialized Linear-in-`N` Channels

Rather than asking a quadratic attention layer to juggle local syntax, running context, and verbatim memory, each Chord mixer `F(x, plan)` projects the dequantized active rail through a shared **`O(d^(3/2))` 3-factor Clos-Monarch** `W_qkv`, distributes the work across **three complementary linear-in-`N` memory channels**, and merges them through a `Clos-Monarch` output projection `W_o`:

```mermaid
flowchart TB
    X["Dequantized active rail x (T x d)"] --> QKV["Clos-Monarch W_qkv — O(d^(3/2))"]
    PLAN["Saved 3-order suffix plan"] --> S1

    QKV --> W1["Ch 1: Sliding-Window RoPE + Null Key (W = 16 or 24)"]
    QKV --> D1["Ch 2: ConjunctiveShortConv + Householder Delta (β ≤ 1.5)"]
    X --> S1["Ch 3: Masked-Null Suffix Pointer (0/1/2 slots + Clipped Erasure)"]

    W1 --> SUM["Channel Sum (1:1 RMS init target)"]
    D1 --> SUM
    S1 --> SUM
    SUM --> WO["Clos-Monarch W_o — O(d^(3/2))"] --> DF["Mixer increment f = Q30(F(x, plan))"]

    classDef proj fill:#312e81,stroke:#818cf8,color:#eef2ff,stroke-width:1.5px
    classDef win fill:#0f4c5c,stroke:#22d3ee,color:#ecfeff,stroke-width:1.5px
    classDef delta fill:#7c2d12,stroke:#fb923c,color:#fff7ed,stroke-width:1.5px
    classDef ptr fill:#4c1d95,stroke:#c084fc,color:#faf5ff,stroke-width:1.5px
    classDef neutral fill:#1e293b,stroke:#94a3b8,color:#f8fafc,stroke-width:1.5px
    class QKV,WO proj
    class W1 win
    class D1 delta
    class S1,PLAN ptr
    class X,SUM,DF neutral
```

| Channel | Human Analogy | What It Handles | Per-Layer Work in `N` | Core Proven Property |
|---|---|---|---|---|
| **1. Null-Key Sliding Window** | Short-term working memory | Local syntax, punctuation, nearby pronouns (at most `L·(W − 1)` tokens back) | `O(N·W·d)` | Strictly positive real denominator, `0` outside-window sensitivity, `0` empty output |
| **2. Conjunctive Householder Delta** | Compressed associative scratchpad | Evolving entity roles, continuous state updates, signed contractions | `O(N·d·d_h)` | Contractive on `β ∈ [0, 2]` (unit keys), `Z* < 3` at `β ≤ 3/2`, odd-in-anchor conjunctive keys |
| **3. Suffix-Backoff Masked-Null Pointer** | Exact long-range bookmark | Verbatim copying (MQAR) AND multi-token fuzzy recall over arbitrary distance | `O(N·d)` read (after 1 planner pass: 3 integer sorts) | Global top-2 `(m, slot)` match + null/abstain gate + clipped erasure |

*(Note on total backbone vs planner complexity: projections cost `O(N·d^(3/2))` per layer, so the three-channel backbone scales linearly in `N` as `O(N·(d^(3/2) + W·d + d·d_h))`. The parameter-free suffix planner runs once per sequence via 3 integer sorts — `O(N)` work under fixed-width radix sorting on a word RAM, or `O(N log N)` under comparison sorting; Lean's `gpuSuffixPlan_eq_spec` certifies exact retrieval correctness given signed-key `argsort` semantics rather than runtime.)*

---

## Layer-by-Layer Architectural Walkthrough & Lean 4 Proofs

Every architectural phase below pairs a natural-English explanation with exact links to the machine-verified Lean 4 theorems certifying its behavior and scope boundaries.

---

### Phase 0 — Bit-Exact Reversible Backbone: Modular-Lattice Rails, `SeqSingleShear`, & Checked FP16 Packing

#### Why Floating-Point Reversibility Fails in Practice
Classic reversible Transformers compute `u' = u + F(v)` in floating point and attempt to recover `u = u' − F(v)` during backpropagation. Because floating-point addition is non-associative, rounding errors compound backward through depth. In our Track D tests on a prototype floating-point `v6`, all `36/36` basis probes failed the reversibility certificate (`4/36` exceeded `1/8` actual relative Frobenius error, peaking at `14.4102%`), whereas modular-lattice integer rails recovered `1,051,392 / 1,051,392` words across the `v6` and `LSH` probes with `0` bit flips.

#### How Chord Solves It
1. **Modular-Lattice Integer Rails (`BitVec 64`):** Chord quantizes every layer increment onto a Q30 integer lattice (`2^30` scale), dequantizes rail inputs via `dequant(z) = z / 2^30` before `F` and `G`, and adds increments modulo `2^64` in two's-complement integer arithmetic. Even across `INT64_MAX + 1` wraparound, subtraction recovers the exact initial bits with **0 bit flips** across arbitrary depth `L` — with zero invertibility assumptions on `F` or `G` (even if `G` contains discontinuous Top-K Sparse MoE routing).
2. **Sequential Single Shear (`SeqSingleShear`):** Each layer updates **one rail** using the provisional post-mixer state `t = src + f` as input to `G`:
   - Even layer `idx`: `f = Q30(F(dequant(v), plan))`, `g = Q30(G(dequant(v + f)))`, `u' = u + f + g`, `v' = v`
   - Odd layer `idx`: `f = Q30(F(dequant(u), plan))`, `g = Q30(G(dequant(u + f)))`, `v' = v + f + g`, `u' = u`
   - **Why it helps:** Because `src` is untouched during the update, `f` and `g` recompute identically in reverse to subtract `f + g`. This cuts **logical** training rail traffic in half (`120d -> 60d`), enables direct Layer-0 → Layer-1 composition at `L = 2`, and increases compositional paths at `L = 6` from `609` (in a previous leapfrog prototype) to **`2,017`** (`> 3.3×`).
3. **Checked FP16 Shared-Residue Packing (`9/16` Remaining Primal Bytes = `43.75%` Savings):** Every one of the `63,488` finite IEEE-754 binary16 encodings (`61,440` normals, `2,046` subnormals, and `2` signed zeros) multiplied by `2^30` is an **exact multiple of `64`** (`dq &&& 63 = 0`). Starting from equal initial low-6-bit residues (`r_u = r_v`), any sequence of FP16 updates leaves the shared residue `r` identically invariant (`u = 64·U + r`, `v = 64·V + r`). Chord packs `(U : int32, V : int32, r : uint8)` into **9 bytes per channel** instead of 16 (`9/16` remaining primal bytes = `43.75%` reduction; `19/60` remaining combined logical rail traffic with `SeqSingleShear` = `68.33%` reduction). At initialization (`checkedPackInitial`), Chord checks `r_u = r_v` and signed `int32` range on both initial quotients; at every update (`checkedUpdateRail`), it checks `dq &&& 63 = 0` and signed `int32` range on the updated quotient — **automatically widening losslessly to `int64`** if any check fails. *(Fused speculative packed Q30 kernels are implemented and live-verified on Tesla T4 in [cuda_chord_v65_megakernel_v3.py](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_5_colab/cuda_chord_v65_megakernel_v3.py) with `0` fallbacks and `[0, 0]` bit-exact inversion.)*

```mermaid
flowchart LR
    subgraph FWD["Forward Even Layer (idx mod 2 = 0)"]
        U0["u (int64)"] --> ADD["u' = u + (f + g) mod 2^64"]
        V0["v (fixed)"] --> F1["f = Q30(F(dequant(v), plan))"]
        V0 --> T1["t = v + f"]
        F1 --> T1
        T1 --> G1["g = Q30(G(dequant(t)))"]
        F1 --> ADD
        G1 --> ADD
        ADD --> U1["u'"]
        V0 --> V1["v' = v"]
    end

    subgraph REV["Reverse Even Layer (0 Bit Flips)"]
        U1R["u'"] --> SUB["u = u' - (f + g) mod 2^64"]
        V1R["v' = v"] --> F2["Recompute f = Q30(F(dequant(v), plan))"]
        V1R --> T2["t = v + f"]
        F2 --> T2
        T2 --> G2["Recompute g = Q30(G(dequant(t)))"]
        F2 --> SUB
        G2 --> SUB
        SUB --> U0R["Exact u (0 flips)"]
        V1R --> V0R["Exact v (0 flips)"]
    end

    U1 -.-> U1R
    V1 -.-> V1R

    classDef state fill:#14532d,stroke:#4ade80,color:#f0fdf4,stroke-width:1.5px
    classDef op fill:#1e3a5f,stroke:#60a5fa,color:#eff6ff,stroke-width:1.5px
    class U0,V0,U1,V1,U1R,V1R,U0R,V0R state
    class F1,T1,G1,ADD,F2,T2,G2,SUB op
```

```text
Checked FP16 Shared-Residue Packing (9 bytes/channel vs 16 bytes/channel -> 9/16 remaining):

  Unpacked rail u (64 bits): [ sign-extended quotient U (58 bits) | low residue r (6 bits)  ]
  Unpacked rail v (64 bits): [ sign-extended quotient V (58 bits) | SAME residue r (6 bits) ]
                                            │
         checkedPackInitial (if r_u == r_v and U, V fit in signed int32; else lossless .wide int64)
                                            ▼
  PackedRailState (9 bytes): [ U : BitVec 32 (4 B) ] [ V : BitVec 32 (4 B) ] [ r : BitVec 8 < 64 (1 B) ]
  Bitwise-OR unpack:         u = (U.signExtend 64 <<< 6) ||| r.zeroExtend 64   (exact mod 2^64)
```

| Machine-Verified Lean 4 Theorem | What It Proves |
|---|---|
| [`reverseNetwork_comp_forwardNetwork`](https://github.com/Llaminar/chord/blob/main/Chord/ReversibleBarrier.lean#L69), [`replay_cost`](https://github.com/Llaminar/chord/blob/main/Chord/ReversibleBarrier.lean#L95), [`boundary_floor`](https://github.com/Llaminar/chord/blob/main/Chord/ReversibleBarrier.lean#L107), [`checkpoint_floor`](https://github.com/Llaminar/chord/blob/main/Chord/ReversibleBarrier.lean#L140) | Arbitrary-depth Sparse MoE shear bijection (zero routing tape), `2t` lossless boundary floor (for independent buffers over a common alphabet), and Cauchy-Schwarz checkpoint pebbling lower bound. |
| [`bitvec64_lattice_exact_bijection`](https://github.com/Llaminar/chord/blob/main/Chord/ModularLatticeRails.lean#L135), [`bitvec64_wraparound_zero_bit_flips`](https://github.com/Llaminar/chord/blob/main/Chord/ModularLatticeRails.lean#L148), [`bitvec64_anchored_exact_bijection`](https://github.com/Llaminar/chord/blob/main/Chord/ModularLatticeRails.lean#L204), [`ab_zero_hc_bijective`](https://github.com/Llaminar/chord/blob/main/Chord/ModularLatticeRails.lean#L277) | Exact `0`-bit-flip `BitVec 64` bijection across wraparound, `O(1)` ResFormer `V_0` anchor replay, and general `AB = 0` dynamic Hyper-Connections. |
| [`seqShearForward_bijective`](https://github.com/Llaminar/chord/blob/main/Chord/ArchitectureV64.lean#L175), [`seqShear_L2_direct_composition`](https://github.com/Llaminar/chord/blob/main/Chord/ArchitectureV64.lean#L209), [`seqShear_halves_rail_traffic`](https://github.com/Llaminar/chord/blob/main/Chord/ArchitectureV64.lean#L229), [`path_separation_L6_exact`](https://github.com/Llaminar/chord/blob/main/Chord/ArchitectureV64.lean#L296), [`shared_residue_invariant_exact`](https://github.com/Llaminar/chord/blob/main/Chord/ArchitectureV64.lean#L408), [`fp16_packed_and_seqShear_traffic_bounds`](https://github.com/Llaminar/chord/blob/main/Chord/ArchitectureV64.lean#L440) | `SeqSingleShear` bijectivity on `BitVec 64`/`32` (even when `x + F(x) = 0`), direct `L = 2` composition, `-50%` logical rail traffic (`120d -> 60d`), `L = 6` path count `2,017` vs `609`, inductive shared-residue invariance, and exact `9/16` primal / `19/60` combined remaining byte ratios. |
| [`fp16_decode_q30_multiple64`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1363), [`checkedPackInitial_exact`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1567), [`checkedPackedUpdate_commutes_unpacked`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1604), [`packedAdvance_eq_wideAdvance`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1676), [`v65_invert_advance`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1722), [`v65_advance_invert`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1738) | Every finite binary16 encoding scales to `64·m` in Q30; checked initial packing and checked updates commute identically with 64-bit unpacked arithmetic (including automatic `.wide` fallback); two-sided unpacked `0`-bit-flip reversal under saved `suffixBackoffSpec` plans (widening tag may persist). |

---

### Phase 1 — Sub-Quadratic Linear Mixing: `O(d^(3/2))` 3-Factor Clos-Monarch

#### The Idea
Dense linear layers (`W_qkv`, `W_o`, FFN) cost `O(d²)` parameters and FLOPs. A naive 2-factor Monarch matrix cuts this to `O(d^(3/2))`, **but hits a structural rank-1 slice obstruction** (`T7`): every cross-block slice of a 2-factor Monarch matrix has rank at most `1`, forcing squared Frobenius distance `≥ 1` from a simple `2 × 2` identity slice `I_2` — an obstruction associated with the real-prose gap observed in our previous prototype's ablations.

Adding a **third factorized leg** (`Clos3`, a Clos rearrangeable structure) — or sandwiching a fixed Hadamard mix with a nonzero row between two learnable legs (`HMon2`) — **recovers any individual square `a × a` `T7` slice (`a = b`) with `0` residual** while keeping **`O(d^(3/2))`** scaling *(note: this certifies arbitrary single-slice `T7` recovery rather than arbitrary dense-matrix expressivity or simultaneous recovery of all slices)*:

- **Parameter compression vs dense `d × d`:** `4.0×` at `d = 128`, `16/3× = 5.33×` at `d = 256`, and **`64/3× = 21.33×`** at `d = 4096`.
- **SRAM-fused roofline boost:** Fusing the 3 block-diagonal legs in SRAM raises modeled arithmetic intensity from `√d / 2` (unfused) to **`3√d / 2`** (**`3×` lower modeled HBM traffic**; `24` FLOPs/byte at `d = 256`, `96` FLOPs/byte at `d = 4096`).
- **Training stability:** Balanced `g^(1/k)` leg initialization preserves exact gain `g` with equal leg sensitivity `g^(2/3)` (avoiding `1/g` imbalance), and exact `k`-factor decoupled weight decay `wd_leg = (1 − (1 − η·wd)^(1/k)) / (η·m)` removes the over-decay bias of applying dense weight decay to factorized legs.

| Machine-Verified Lean 4 Theorem | What It Proves |
|---|---|
| [`clos3_amgm`](https://github.com/Llaminar/chord/blob/main/Chord/ClosMonarch.lean#L94), [`clos3_beats_dense_iff`](https://github.com/Llaminar/chord/blob/main/Chord/ClosMonarch.lean#L106), [`clos3_compression_witnesses`](https://github.com/Llaminar/chord/blob/main/Chord/ClosMonarch.lean#L120), [`mon2_T7_obstruction`](https://github.com/Llaminar/chord/blob/main/Chord/ClosMonarch.lean#L158), [`clos3_T7_exact_recovery`](https://github.com/Llaminar/chord/blob/main/Chord/ClosMonarch.lean#L184), [`hmon2_T7_exact_recovery`](https://github.com/Llaminar/chord/blob/main/Chord/ClosMonarch.lean#L204) | `Ω(d^(3/2))` AM-GM lower bound (attained as `O(d^(3/2))` by balanced factors), dense crossover ratios (`4×`, `16/3×`, `64/3×`), 2-factor rank-1 `T7` obstruction (`dist² ≥ 1`), and `0`-residual individual square `T7` slice recovery for `Clos3` and `HMon2` (with nonzero fixed Hadamard row). |
| [`balanced_leg_product`](https://github.com/Llaminar/chord/blob/main/Chord/ClosMonarch.lean#L225), [`unbalanced_vs_balanced_sensitivity`](https://github.com/Llaminar/chord/blob/main/Chord/ClosMonarch.lean#L234), [`exact_k_factor_weight_decay`](https://github.com/Llaminar/chord/blob/main/Chord/ClosMonarch.lean#L247), [`clos3_unfused_ai`](https://github.com/Llaminar/chord/blob/main/Chord/V63ResourceBounds.lean#L137), [`clos3_fused_ai`](https://github.com/Llaminar/chord/blob/main/Chord/V63ResourceBounds.lean#L146), [`monarch_optimum`](https://github.com/Llaminar/chord/blob/main/Chord/ActiveComputeAndMoE.lean#L82) | Balanced `g^(1/k)` initialization & equal leg sensitivity, exact `k`-factor decoupled weight decay, and exact `3×` SRAM-fused vs unfused roofline arithmetic intensity boost. |

---

### Phase 2 — Local Working Memory: Null-Key Sliding-Window RoPE Attention

#### The Idea
Local grammar, punctuation, and nearby syntax are overwhelmingly local. Chord uses a fixed causal sliding window of width `W` (`W = 16` or `W = 24`) with Rotary Position Embeddings (RoPE) — **augmented with a single learned null key** in the softmax denominator.

That null key provides two concrete mathematical properties:
1. **Strictly positive real denominator** (`windowDenom_pos`) with exact `0` output when the causal window is empty (`windowAttn_empty`).
2. **Smooth local attenuation:** when local context is irrelevant, a large finite null logit attenuates the valid window contributions arbitrarily close to `0`, reducing forced local noise without a hard branch.

Across `L` stacked layers, the causal dependency horizon is **at most `L · (W − 1)` positions back** (`≤ 60` tokens at `L = 4, W = 16`; `≤ 138` tokens at `L = 6, W = 24`) with provably `0` sensitivity outside the window.

| Machine-Verified Lean 4 Theorem | What It Proves |
|---|---|
| [`windowDenom_pos`](https://github.com/Llaminar/chord/blob/main/Chord/WindowAndPointer.lean#L97), [`window_outside_zero`](https://github.com/Llaminar/chord/blob/main/Chord/WindowAndPointer.lean#L129), [`stacked_window_horizon`](https://github.com/Llaminar/chord/blob/main/Chord/WindowAndPointer.lean#L235), [`stacked_window_horizon_L4_W16`](https://github.com/Llaminar/chord/blob/main/Chord/WindowAndPointer.lean#L251), [`stacked_window_horizon_L6_W24`](https://github.com/Llaminar/chord/blob/main/Chord/WindowAndPointer.lean#L258) | Strictly positive real denominator, exact `0` outside-window sensitivity, and exact causal dependency upper bound `≤ L·(W − 1)` (`60` / `138`). |

---

### Phase 3 — Associative State Memory: Conjunctive Contractive Householder Delta (`β ≤ 1.5`)

#### The Idea
To track evolving state across hundreds or thousands of tokens in fixed per-layer state (`d · d_h` floats per layer), each head maintains a `d_h × d_h` associative matrix `S_t` updated by a **Contractive Householder Gated Delta** rule:

```text
S_{t+1} = a_t · S_t · (I - β_t · k_t · k_tᵀ) + β_t · v_t · k_tᵀ     (‖k_t‖² = 1, 0 ≤ a_t < 1)
```

In plain English: to store a new `(key k_t, value v_t)` association along unit key `k_t`, the matrix scales older memories by decay `a_t`, erases or sign-flips whatever old value sat along `k_t`, and writes `β_t · v_t` in its place. Four Lean-certified design guarantees govern this recurrence:

1. **Certified Resonance Cap (`β ≤ 3/2`):** For unit keys `‖k‖² = 1` and `0 < a < 1`, allowing `β ∈ (1, 2]` unlocks **strictly negative eigenvalues** along `k_t` (signed contractions, reaching an exact Householder reflection before decay `a` at `β = 2`; at `a = 0`, the eigenvalue is `0`). However, we proved in Lean that letting **`a → 1` and `β → 2` jointly** triggers **unbounded period-2 forced-response resonance** (`Z* = β / (1 − a(β − 1)) = 4,000` at `a = 0.9995, β = 2`, whereas fixed `a < 1` gives finite `2 / (1 − a)` as `β → 2`). Capping **`β ≤ 3/2`** keeps signed contractions active while locking resonance unconditionally to **`Z* < 3`**.
2. **Signed Degree-3 Conjunctive Keys (`ConjunctiveShortConv`):** Standard `SiLU` short convolutions bias keys into the positive orthant (`SiLU(x) + SiLU(-x) > 0` for all `x ≠ 0`), crowding unrelated n-gram keys together. Replacing `SiLU` with a degree-3 conjunctive map `a + m_2·a·tanh(b) + m_3·a·tanh(b)·tanh(c)` (odd in anchor `a`, with exact cross-sign cancellation on the pure trigram term) dropped off-diagonal `R^32` key overlap from `+0.1175` to **`-0.0012`**; in `v6.4`, the `ConjKey` ablation arm (which also replaces the value conv and enables packed rails) gained `+11.26` points over `v6.4 Control` on `MAD fuzzy-in-context-recall`.
3. **Soft-Ball Value Bounding, Zero-Division WY Chunking, & Calibrated Gates:** Passing values through `softBall(√d_h)` bounds `‖v‖² < d_h` without distorting direction; an exact zero-division WY triangular system (valid even at `a_t = 0` resets) gave a **`34.5×`** forward+backward speedup on T4 in `v6.1` (and a matmul-only Block-Doubling Schur inverse matches it algebraically while measuring `866.2 ms` vs `839.2 ms` at chunk size 32 in `v6.3`). `CalibratedDeltaGate` uses `sigmoid(log(σ / (1 − σ))) = σ` to target `1:1` Window/Delta RMS at init (measured **Window `0.064061`, Delta `0.064902`** in `v6.3`) and caps gate rank to `O(√d)` (`4×` smaller at `d = 4096`).
4. **Lag-1 Write-Key Alignment (Isolated Experimental Option):** On next-token prediction, writing `(k_{t-1}, v_t)` aligns a key at position `t − 1` directly with its successor value at position `t`. Our Python-faithful integrated Lean witness (`projConjKey4` projecting before `conjConv4Vec` + `max(norm, 10^-6)` + signed value conv + `softBall(√2)` into `HouseholderDelta.deltaRun`) proves lag-1 reduces squared recovery error from **`181/150`** (`≈ 1.2067`, reproduced on CPU as `1.2066666`) to **`0`**, while honestly proving two caveats: width-4 lag-0 `conjConv4` *can* already learn a 1-step shift, and lag-1 *can* hurt pure same-position associations — so lag-1 is slated for an isolated A/B eval in our next eval stage.

| Machine-Verified Lean 4 Theorem | What It Proves |
|---|---|
| [`householder_normSq_exact`](https://github.com/Llaminar/chord/blob/main/Chord/HouseholderDelta.lean#L72), [`householder_contraction`](https://github.com/Llaminar/chord/blob/main/Chord/HouseholderDelta.lean#L92), [`householder_eigenvalue_separation`](https://github.com/Llaminar/chord/blob/main/Chord/HouseholderDelta.lean#L112), [`householder_delta_energy_step`](https://github.com/Llaminar/chord/blob/main/Chord/HouseholderDelta.lean#L166), [`resonance_witnesses_and_safe_cap`](https://github.com/Llaminar/chord/blob/main/Chord/HouseholderDelta.lean#L265), [`resonance_unbounded`](https://github.com/Llaminar/chord/blob/main/Chord/HouseholderDelta.lean#L280) | Pythagorean contraction on `[0, 2]` (unit keys), strictly negative-eigenvalue signed contraction on `(1, 2]` for `a > 0`, SOS Frobenius energy bound, joint `(a → 1, β → 2)` unbounded resonance (`Z* = 4000` witness), and unconditional `Z* < 3` cap at `β ≤ 3/2`. |
| [`softBall_normSq_lt`](https://github.com/Llaminar/chord/blob/main/Chord/HouseholderDelta.lean#L347), [`chunkwise_state_unroll`](https://github.com/Llaminar/chord/blob/main/Chord/HouseholderDelta.lean#L408), [`wy_triangular_system_exact`](https://github.com/Llaminar/chord/blob/main/Chord/HouseholderDelta.lean#L450), [`block_doubling_schur_inverse`](https://github.com/Llaminar/chord/blob/main/Chord/HouseholderDelta.lean#L497) | Direction-preserving `‖softBall R v‖² < R²`, exact zero-division WY triangular equivalence (valid at `a_t = 0`), and two-sided Block-Doubling Schur inverse. |
| [`delta_gate_calibration`](https://github.com/Llaminar/chord/blob/main/Chord/ArchitectureV63.lean#L45), [`chordV63_delta_certified`](https://github.com/Llaminar/chord/blob/main/Chord/ArchitectureV63.lean#L122), [`conj3_trigram_sign_cancellation`](https://github.com/Llaminar/chord/blob/main/Chord/ArchitectureV64.lean#L472), [`silu_positive_orthant_bias`](https://github.com/Llaminar/chord/blob/main/Chord/ArchitectureV64.lean#L482), [`cappedGateRank_le_sqrt`](https://github.com/Llaminar/chord/blob/main/Chord/ArchitectureV64.lean#L512), [`cappedGateRank_scale_witnesses`](https://github.com/Llaminar/chord/blob/main/Chord/ArchitectureV64.lean#L529) | Sigmoid/logit calibration identity (`1:1` RMS init target), uniform state certification, trigram cross-sign cancellation vs `SiLU` crowding, and `O(√d)` gate-rank cap (`4×` cut at `d = 4096`). |
| [`conjConv4_causal`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1009), [`conjConv4_lag0_can_encode_previous`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1024), [`delta_prewrite_read_unroll`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1071), [`delta_integrated_conjConv4_separation`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1135), [`delta_lagged_recovery_error_bound`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1265), [`delta_lagged_can_hurt_same_position`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1311) | Width-4 causality, lag-0 shift capability, exact multi-step unroll, Python-faithful integrated witness (`‖r65 − v_1‖² = 0 < 181/150 = ‖r64 − v_1‖²`), coordinatewise recovery bound, and honest same-position counterexample. |

---

### Phase 4 — Long-Range Exact & Fuzzy Recall: 3-Order Suffix-Backoff Planner + Masked-Null Pointer

#### Why `v6.4` Failed Multi-Token Fuzzy Recall (Reproduced in Lean)
In `v6.4`, the pointer indexed only the **last 2 occurrences of the current 1-token ID** (`last2Spec`). On a 3-token fuzzy recall episode like `A B C 10 · D B C 11 · E B C 12 · A B C`:
1. **Unigram Eviction:** The two intervening occurrences of token `C` (`D B C` and `E B C`) completely **evict** the true match `A B C -> 10` from the 2-slot buffer (`v6.4` only sees distractors `12` and `11`, giving target `10` a bonus of identically `0`).
2. **Forced Copying & Candidate Blindness:** Even when the true slot survives (e.g., only one distractor `D B C -> 11`), `v6.4`'s 2-slot selector `σ(a_1 − a_2)` is **invariant to shifting both scores down by `-100`** and its outer read gate `g(X_t)` inspects only query state `X_t` — so it cannot cleanly abstain based on candidate mismatch, and token-determined Layer-0 embeddings score identical-predecessor slots (`B C`) identically, letting recency decay hand the win to distractor `11`.

#### How `Chord v6.5` Fixes Both in One Unified Mechanism
1. **3-Order Variable-Length Suffix-Backoff (`m ∈ {1, 2, 3}`):**
   - For each position `t`, Chord packs 14-bit token lanes (`id + 1`, reserving `0` for invalid prefixes `t < m − 1`) into **14-bit (`m = 1`), 28-bit (`m = 2`), and 42-bit (`m = 3`)** prefix-masked codes (supporting zero-indexed vocabularies `V ≤ 16,383` and sequence lengths `N < 2^20`).
   - Each order packs `(code <<< 20) ||| pos` into a **nonnegative 62-bit signed `int64` key**, runs a signed-key sort + offset-3 lookup + prefix mask to collect at most 2 causal candidates per order (`≤ 6` total), and merges them via `insertTop2` to obtain the **exact global top-2 distinct slots ranked by `(longest match m, most recent position)`**.
   - **Result:** On `A B C 10 · D B C 11 · E B C 12 · A B C`, the 3-gram match `A B C -> 10` (`m = 3`) beats every 2-gram/1-gram collision and jumps straight to **Rank-1** — while on unique-key 1-token MQAR, `m = 1` falls back seamlessly with `100%` singleton preservation.
2. **Masked-Null Contextual Softmax (`0/1/2` Slots) + Clipped Erasure:**
   - Instead of a shift-invariant 2-slot sigmoid and a candidate-blind outer gate, `v6.5` competes valid candidates directly against an explicit **null/abstain logit `0`**:
     - `c = 0` valid slots: `(π_0, π_1, π_2) = (1, 0, 0)` (pure abstain)
     - `c = 1` valid slot: `(1 − σ(a_1), σ(a_1), 0)` (rejects bad singletons `< ε` iff `a_1 < log(ε / (1 − ε))`; accepts confident MQAR singletons `> 1 − ε` iff `a_1 > log((1 − ε) / ε)`)
     - `c = 2` valid slots: `softmax(0, a_1, a_2)`
   - Each candidate score `a_{ts} = w_rᵀ H_t + B[m − 1, c − 1] + ρ_{ts}` combines query state `H_t`, a learned `3 × 2` `(match order × candidate count)` bias table `B`, and outside-suffix contextual agreement `ρ_{ts} = ⟨H_{t − m}, H_{s − 1 − m}⟩ / d` (guarded to `ρ_{ts} = 0` whenever `t < m` or `s < m + 1`), then multiplies by **implementation-faithful clipped log-prefix retention** `E_s = exp(clamp_{[-30, 0]}(∑_{s < i ≤ t} log max(k_i, 10^-6)))` **without renormalizing after erasure** — so whenever any reset step `r ∈ (s, t]` satisfies `k_r ≤ ε` (with `k_i ≤ 1`), the slot weight is bounded by `≤ max(ε, 10^-6, e^-30)`.

```mermaid
flowchart TB
    EP["Episode: A B C 10 · D B C 11 · E B C 12 · Query: A B C (t = 14)"]

    subgraph OLD["Chord v6.4 — Unigram 2-Slot Pointer (Constructed Witness)"]
        O1["Match 1-gram 'C' → slots (11, 7) = tokens (12, 11)"]
        O2["Slot 3 (token 10) evicted → bonus = 0; witness (baseLogit = 0, boost = 1) favors 12 over 10"]
        O1 --> O2
    end

    subgraph NEW["Chord v6.5 — 3-Order Suffix-Backoff + Masked-Null (Constructed Witness)"]
        N1["Merge m = 3, 2, 1 → Rank-1 (slot 3, m = 3 → 10), Rank-2 (slot 11, m = 2 → 12)"]
        N2["Same witness (baseLogit = 0, B[2,1] = 2, B[1,1] = 0, k = 0.9) → unique argmax 10"]
        N1 --> N2
    end

    EP --> O1
    EP --> N1

    classDef ep fill:#1e293b,stroke:#94a3b8,color:#f8fafc,stroke-width:1.5px
    classDef bad fill:#7f1d1d,stroke:#f87171,color:#fef2f2,stroke-width:1.5px
    classDef good fill:#14532d,stroke:#4ade80,color:#f0fdf4,stroke-width:1.5px
    class EP ep
    class O1,O2 bad
    class N1,N2 good
```

```text
Nonnegative 62-Bit Signed int64 Radix Key (m = 3 example; N < 2^20 = 1,048,576; V <= 16,383):

  Bit:  [ 63 ] [ 62 ] [  61 .. 48   ] [  47 .. 34   ] [  33 .. 20   ] [  19 .. 0  ]
        [  0 ] [  0 ] [ id(t-2) + 1 ] [ id(t-1) + 1 ] [  id(t) + 1  ] [   pos t   ]
         sign   pad    14-bit lane 3   14-bit lane 2   14-bit lane 1   20-bit pos
                                                                      (code = 0 if t < m - 1)
  Exact arithmetic equality: packSuffixKeyBV(code, pos) = code * 2^20 + pos  in [0, 2^62) < 2^63
```

| Machine-Verified Lean 4 Theorem | What It Proves |
|---|---|
| [`insertTop2_correct`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L463), [`suffixBackoffMerge_eq_spec`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L658), [`suffixBackoffSpec_causal`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L531), [`v65_general_fuzzy_dominance`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L752), [`v65_preserves_mqar_unigram`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L797) | **Universal** Rank-1 & Rank-2 equality `suffixBackoffMerge = suffixBackoffSpec` across all sequences, strict causality, latest-trigram Rank-1 dominance, and unique-key MQAR preservation. |
| [`packedSuffixKey_bitvec_exact`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L942), [`orderTop2_eq_offset3`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L1226), [`exists_sortedKeyOrder`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L1331), [`gpuSuffixPlan_eq_spec`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L1362) | Nonnegative 62-bit `BitVec 64` key packing, per-order offset-3 extraction, non-vacuity of `SortedKeyOrder` via `Tuple.sort`, and exact bounded GPU planner equivalence given signed-key `argsort` semantics (`N < 2^20, V ≤ 16,383`). |
| [`v64_unigram_evicts_after_two_collisions`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L1433), [`clippedEraseWeight_reset_bound`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L1472), [`v64_clipped_erasure_counterexample`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L1506), [`v64_readGate_candidate_substitution_invariant`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L1613), [`v64_selector_shift_invariant`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L1635) | Universal 2-collision `v6.4` eviction, clipped erasure bound (for reset `r ∈ (s, t]` with `k_r ≤ ε`) + routed `10^-8` counterexample to ideal unclipped `< ε`, candidate-blind outer gate, and shift-invariant 2-slot selector. |
| [`v65_maskedNull_cases`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L1765), [`v65_copy_mass_strictly_increases`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L1799), [`v65_singleton_accepts_rejects`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L1837), [`v65_clipped_erasure_bound`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L1907) | Exact `0/1/2`-slot masked null softmax (`B : Fin 3 → Fin 2 → ℝ`), strict copy-mass increase under positive shift, exact iff singleton acceptance/rejection thresholds, and clipped erasure attenuation. |
| [`v65_positive_base_margin_separation`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L2033), [`v65_fuzzy_episode_recovers_target`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L2056), [`v64_v65_eviction_forward_separation`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L2074), [`v64_v65_same_candidates_separation`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L2229), [`v64_v65_same_candidates_witness`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L2316), [`v65_defeated_counterexamples`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L2417), [`v65_pointer_param_delta`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L2676) | Effective-state `ImplementationDerived` (distinct `E0`-derived `keep64` & `H`-derived `keep65`, finite `k = 0.9`) eviction & controlled same-candidate argmax separation witnesses (`a_3 − a_7 > log(E_7 / E_3)`), defeat counterexamples, and exact `+272` MAD / `+548` prose parameter delta over `v6.4`. |

---

### Phase 5 — Deep Terminal Readout (Outside `invert()`) & Clipped Gradient Routing

#### The Idea
In **`Chord`**, we place the contextual vocabulary readout on **`H_L = norm_f((u_L + v_L) / (2 · 2^30))` strictly outside `packedInvert()`**:

- **Zero impact on bit-exact reversibility:** `v65RunAndRead` runs `checkedPackInitial -> packedAdvance`, returns both the preserved terminal `PackedRailState` and the observable `forward65` logits, and proves `packedInvert` recovers `(u_0, v_0)` identically with zero readout inputs.
- **Exact clipped gradient routing (routed matching singleton, interior AND saturated):** We differentiate the **actual clipped `v65DeepBonus`** directly with respect to query state `H_t` (`v65DeepBonusAtQuery`) — proving exact `HasFDerivAt` for a routed matching singleton on the strict interior (`10^-6 < k_t(h)` and `-30 < logPrefixPrev + log k_t(h)`), on **both** saturated retention branches (`k_t(h) < 10^-6` and log-sum `< -30`, where the `w_k` derivative vanishes while the read-channel term `(γ·E_sat·π_1·(1 − π_1)) • dotCLM w_r` remains), and on a concrete `V = 2` cross-entropy pullback witness proving `fderiv(ceLoss) ≠ 0` even at `W_head = 0`.
- **Honest scope (no overclaiming):** We also explicitly prove that finite-vocabulary CE residual shrinkage `(1 − p_y) / (1 + p_y(e^a − 1)) < 1 − p_y` (for a positive target-only bonus and `V > 1`) holds **symmetrically for both `v6.4` and `v6.5`**, formalize the `k_t = 10^-8` clipped-vs-smooth derivative divergence, cover all 0/1/2-slot current-query zero-gradient boundary cases, and exhibit a concrete witness where even at `w_r = w_k = 0`, a preceding contextual state `H_0` still receives nonzero derivative `1/8` via outside-suffix agreement `ρ_{3,2}`.

| Machine-Verified Lean 4 Theorem | What It Proves |
|---|---|
| [`ce_target_bonus_residual`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L137), [`v64_copyBoost_fderiv_terminal_zero`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L224) | Symmetric finite-vocab CE residual shrinkage (for positive target-only bonus, `V > 1`).|
| [`v65_deepBonus_actual_fderiv_interior`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L479), [`v65_deepBonus_actual_fderiv_keep_saturated`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L521), [`v65_deepBonus_actual_fderiv_logsum_saturated`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L560), [`v65_deepBonus_saturated_keep_diverges_from_smooth`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L606) | Exact `HasFDerivAt` of the **actual clipped `v65DeepBonusAtQuery`** for a routed matching singleton on strict interior and both saturated branches (`10^-6`, `-30`; kinks excluded), plus the `k_t = 10^-8` clipped (`0`) vs smooth (`≠ 0`) counterexample. |
| [`v65_deepBonus_actual_zero_cases`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L674), [`v65_deepBonus_preceding_context_nonzero_deriv`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L755), [`combinedCE_backbone_chain_rule`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L849), [`combinedCE_nonzero_copy_pullback_witness`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L866) | All-plan (0/1/2-slot) current-query zero-gradient cases (empty, non-match, `γ = 0`, `w_r = w_k = 0`), concrete `1/8` preceding-context derivative witness via `ρ_{3,2}`, exact CE chain rule, and concrete `V = 2` nonzero CE copy-pullback witness at `W_head = 0`. |
| [`v65_run_and_read_reversible`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1809) | End-to-end integrated theorem: `checkedPackInitial -> packedAdvance -> v65TerminalReadout` produces `ImplementationDerived` `forward65` logits while `packedInvert` recovers `(u_0, v_0)` identically with zero readout inputs. |

---

### Phase 5B — `Chord v6.6`: Decoupled Multimodal Streams, Certified Semantic Paging, & Clos-3 Polar Training

#### 1. Decoupled Dual-Resolution Multimodal Streams (No Patch Flood Inside Rails)
Dumping `256–1,024+` raw image patches directly into a recurrent or quadratic backbone causes two distinct failures: quadratic sequence blowup (`1,039` tokens for one `128×128` image) and catastrophic associative memory overwriting (ordinary text facts written before an image get decayed away across hundreds of visual tokens). `Chord v6.6` solves both cleanly in Lean and CUDA:

- **Completed-Event & Document Masking (`ValidSchedule`):** Every token carries `(doc_id, event_id, span_id, modality, is_lex)`. Text occupies singleton strictly increasing events; visual summary spans share a completed `(doc_id, event_id)` so causal window attention, short convolutions, Delta resets, and suffix routing have **provably `0.0` cross-document and future leakage**.
- **Protected Instruction Heads (`n_protected_heads ≥ 1`):** Designated Delta heads enforce exact `(a = 1, β = 0)` identity holds across non-text media spans (`deltaRun_protected_span_exact`), preventing intervening images from erasing prior text bindings while still resetting strictly at document boundaries.
- **Pre-Truncation Typed Suffix Planner + Frozen Media Erasure Clock:** The GPU suffix planner filters to eligible lexical sources *before* lookback truncation so arbitrarily many intervening media tokens (`5 7 5 [M] ... [M] 5`) never evict valid lexical slots (`typedGpuSuffixPlan_eq_spec`), and lexical erasure sets `log k_i = 0` on non-text positions (`frozen_lex_clock_over_media_span`) using a **multi-CTA FP64 segmented log-prefix scan** valid up to `N < 2^20 = 1,048,576`.

#### 2. Unified Semantic Evidence Head (`SemanticEvidenceHeadV66`): Identical-Weights Dense & Certified Paged Retrieval
Lexical suffix pointers only route on exact surface token IDs. To handle paraphrased semantic recall *and* fine-grained 2D visual grounding without adding quadratic attention layers inside the reversible stack, `Chord v6.6` mounts a single external terminal head **`SemanticEvidenceHeadV66`** strictly outside `invert()`:

- **Unified Multimodal Memory:** Indexes both normalized terminal rail states `H_L` (text/summaries) and external `FineEvidenceMemory` fine visual patches (with 2D `(y, x)` positional projections) through `K_read` independent read heads (`d_mem = 64`), unit-normalized keys, learned inverse temperature `τ = exp(log_tau)` (avoiding the Lean-proven `1/√64` concentration collapse on unit keys), positive null/abstain weight `u`, and `SoftBall`-bounded payloads (`‖v_j‖₂ ≤ √d_mem = M`).
- **Zero-Init Nonlinear Multi-Read Fusion:** Concatenates `[H_L, r_1 .. r_K]` through a 2-layer SiLU MLP whose output projection is zero-initialized (`terminalFusedLogits_zero_fusion`), guaranteeing exact `v6.5` logits at Step 0 while strictly separating multi-read nonlinear logic from linear readout (`multi_read_nonlinear_separation_witness`).
- **Certified Geometric Paging on 100% Identical Weights:** At inference, keys are grouped into pages of size `P` summarized by `(k_bar, k_lo, k_hi, r_ball, v_sum)`. For each unopened page, the joint box+ball envelope `[l_c, h_c]` bounds every key score `τ⟨q, k_j⟩ ∈ [l_c, h_c]`, the capped midpoint proxy `min((e^l_c + e^h_c)/2, 2·e^m_c)` approximates page weight, weighted Jensen provides a certified lower bound `Z_lb ≤ Z_dense`, and the Euclidean deviation from exact dense retrieval is certified per query by `‖y_paged − y_dense‖₂ ≤ min(2M, 2M · E_tail / Z_lb)` (`paged_euclidean_error_cert`).

#### 3. ATG-Native Clos-3 Polar Optimizer (`ChordClosPolarOptim`) & Multi-CTA Megakernel V4
Because every `ClosMonarchLinear` projection consists of tiny square `16×16` (general `k × k`) butterfly leg blocks, cubic Newton-Schulz polar orthogonalization (`X_{t+1} = 0.5 · X_t (3I − X_tᵀ X_t)`, 7 steps) fits entirely in a single CUDA warp's registers (`mk_clos3_polar_step_v4`). Persistent FP32 optimizer state per `16×16` leg block drops from `512` FP32 scalars (`2,048 B` in AdamW) to **`257` FP32 scalars (`1,028 B` = `49.8046875%` reduction)** while keeping standard batched AdamW on non-leg parameters (`embeddings`, `norms`, `vision stem`, `gates`, `semantic head`).

```mermaid
flowchart LR
    Q["Query H_L(t) → q_1..K"] --> DENSE["Dense Mode (Training): exact O(Q·M) memory-bounded retrieval"]
    Q --> PAGE["Paged Mode (Inference): score pages by box+ball upper bound h_c"]
    PAGE --> OPEN["Open top K_open pages: exact token softmax"]
    PAGE --> PROXY["Unopened pages: capped proxy + Jensen Z_lb → Euclidean cert ≤ 2M·E_tail/Z_lb"]
    OPEN --> FUSE["Zero-init nonlinear MLP fusion → W_head + B_66"]
    PROXY --> FUSE
    DENSE --> FUSE

    classDef q fill:#1e293b,stroke:#94a3b8,color:#f8fafc,stroke-width:1.5px
    classDef dense fill:#1e3a5f,stroke:#60a5fa,color:#eff6ff,stroke-width:1.5px
    classDef paged fill:#14532d,stroke:#4ade80,color:#f0fdf4,stroke-width:1.5px
    classDef fuse fill:#4c1d95,stroke:#c084fc,color:#faf5ff,stroke-width:1.5px
    class Q q
    class DENSE dense
    class PAGE,OPEN,PROXY paged
    class FUSE fuse
```

| Machine-Verified Lean 4 Theorem (`Chord v6.6`) | What It Proves |
|---|---|
| [`visibleDenseZ_ge_null`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticPagingV66.lean#L232), [`unit_norm_sqrt64_collapse_v66`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticPagingV66.lean#L302), [`learned_inv_temp_concentration_with_null`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticPagingV66.lean#L374) | Strictly positive null-augmented semantic denominator, `1/√64` collapse obstruction on unit keys, and sharp `≥ 9/10` concentration via learned `τ` with null gate. |
| [`page_score_in_interval`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticPagingV66.lean#L519), [`page_weighted_jensen_exp`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticPagingV66.lean#L593), [`paged_euclidean_error_cert`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticPagingV66.lean#L871), [`informative_certificate_lt`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticPagingV66.lean#L1012), [`concretePagedRetrieval_cert`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticPagingV66.lean#L1469) | Soundness of joint box+ball page score bounds, weighted Jensen `Z_lb`, universal Euclidean error certificate `‖y_paged − y_dense‖₂ ≤ min(2M, 2M · E_tail / Z_lb)`, and deterministic top-page concrete specialization. |
| [`terminalFusedLogits_zero_fusion`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticPagingV66.lean#L2055), [`multi_read_nonlinear_separation_witness`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticPagingV66.lean#L2138), [`strong_missed_grounding_separation_witness`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticPagingV66.lean#L1659) | Exact `v6.5` equivalence at Step 0 zero-init fusion, multi-read nonlinear expressivity separation, and concrete missed-grounding separation witness. |
| [`docMaskedWindow_local`](https://github.com/Llaminar/chord/blob/main/Chord/MultimodalAndSemanticV66.lean#L260), [`deltaRun_protected_span_exact`](https://github.com/Llaminar/chord/blob/main/Chord/MultimodalAndSemanticV66.lean#L469), [`unprotected_delta_decay_trajectory_witness`](https://github.com/Llaminar/chord/blob/main/Chord/MultimodalAndSemanticV66.lean#L1129), [`typedGpuSuffixPlan_eq_spec`](https://github.com/Llaminar/chord/blob/main/Chord/MultimodalAndSemanticV66.lean#L1484), [`frozen_lex_clock_over_media_span`](https://github.com/Llaminar/chord/blob/main/Chord/MultimodalAndSemanticV66.lean#L2314) | Exact completed-event & document locality, protected Delta identity holds over arbitrary media spans vs unprotected decay witness, pre-truncation typed GPU suffix planner exactness, and frozen lexical erasure clock over media spans. |
| [`v66_full_prepared_multimodal_causal_and_reversible`](https://github.com/Llaminar/chord/blob/main/Chord/MultimodalAndSemanticV66.lean#L5375), [`v66_checked_prepared_multimodal_refinement`](https://github.com/Llaminar/chord/blob/main/Chord/MultimodalAndSemanticV66.lean#L6317) | End-to-end causality and `[0, 0]` bit-exact `BitVec 64` reversibility of the full multi-head multimodal `Chord v6.6` stack + checked int64 no-wraparound refinement. |
| [`nsCubicScalar_iter_invariant`](https://github.com/Llaminar/chord/blob/main/Chord/MultimodalAndSemanticV66.lean#L6596), [`nsCubicMat_frobNorm_iter_contractive`](https://github.com/Llaminar/chord/blob/main/Chord/MultimodalAndSemanticV66.lean#L6860), [`clos3_polar_block_update_and_composition`](https://github.com/Llaminar/chord/blob/main/Chord/MultimodalAndSemanticV66.lean#L7053), [`clos3_polar_persistent_leg_savings`](https://github.com/Llaminar/chord/blob/main/Chord/MultimodalAndSemanticV66.lean#L7142) | Cubic Newton-Schulz `[0, 1]` singular-value monotonicity, Frobenius-normalized matrix contraction, 3-stage Clos-3 block update Lipschitz composition, and exact `257/512` (`49.8046875%`) persistent leg-moment byte savings. |
| [`visibleDenseRetrieval_permits_invariant`](https://github.com/Llaminar/chord/blob/main/Chord/OptimizationAndPagingBoundsV66.lean#L132), [`page_centroid_unique_minimizer`](https://github.com/Llaminar/chord/blob/main/Chord/OptimizationAndPagingBoundsV66.lean#L218), [`page_weighted_jensen_exp_approx`](https://github.com/Llaminar/chord/blob/main/Chord/OptimizationAndPagingBoundsV66.lean#L284), [`sharpTailFactor_lt_one_iff_lt_log_one_add_sqrt_two`](https://github.com/Llaminar/chord/blob/main/Chord/OptimizationAndPagingBoundsV66.lean#L350), [`paged_cert_strictly_informative_sharp`](https://github.com/Llaminar/chord/blob/main/Chord/OptimizationAndPagingBoundsV66.lean#L485), [`paged_zero_radius_exact`](https://github.com/Llaminar/chord/blob/main/Chord/OptimizationAndPagingBoundsV66.lean#L544) | Exact dense invariance under key-space page clustering, unique centroid variance minimizer, FP32 centroid-rounding-safe Jensen bound, sharp `arcsinh(1) = log(1 + √2) ≈ 0.8814` informative-certificate threshold (`+83%` wider radius), and exact zero-radius dense/paged equality. |
| [`nsCubicMat_frobSq_le_dim`](https://github.com/Llaminar/chord/blob/main/Chord/OptimizationAndPagingBoundsV66.lean#L622), [`polarQuadBound_unique_minimizer`](https://github.com/Llaminar/chord/blob/main/Chord/OptimizationAndPagingBoundsV66.lean#L680), [`polar_constant_step_quadratic_overshoot_witness`](https://github.com/Llaminar/chord/blob/main/Chord/OptimizationAndPagingBoundsV66.lean#L724), [`polarStepScale_saturated_descent`](https://github.com/Llaminar/chord/blob/main/Chord/OptimizationAndPagingBoundsV66.lean#L773), [`rmsTrustPolar_saturated_trajectory`](https://github.com/Llaminar/chord/blob/main/Chord/OptimizationAndPagingBoundsV66.lean#L840), [`clos3_rmsTrust_three_stage_bound`](https://github.com/Llaminar/chord/blob/main/Chord/OptimizationAndPagingBoundsV66.lean#L887) | Cubic NS Frobenius energy bound `≤ k`, quadratic smoothness optimal step & saturation overshoot witness, implementation-faithful RMS-trust `polarStepScale` conditional descent, exact-real exponential upper envelope, and 3-stage Clos-3 matrix operator contraction. |

---

### Phase 5C — `Chord v6.7`: `O(P)` Vision, 3-Tier Low-Rank & Secant Paging, 100% AdamW-Free ATG `O6`, Box-Bounded `RMSNorm`, & Part VII Streaming Inference

`Chord v6.7` closes every remaining architectural, optimization, stability, and inference bottleneck identified in `v6.6` across **Parts I–VII + Part V.4** (`454` new public Lean 4 theorems across `3` new modules, all verified at `trustLevel = 0` + mandatory Astra 6.3 `xhigh` audits):

#### 1. Linear `O(P)` Vision (`ChordVisionStemV67`) & 3-Tier Certified Low-Rank / §VI.4 Secant Visual Memory (Parts I, II, IV, VI.4)
- **`NormalizedBiExpScan2D` + `FusedClos3Linear`:** Replaces `v6.6`'s quadratic `O(P²)` patch self-attention stem (`536,576` params) with an exact separable bidirectional exponential 2D scan (`axial2D_inverse_exact`, `axial2D_bibo_exact`) + `Clos-3` patch-to-summary relays (`172,032` params = **`67.94%` smaller**), cutting vision MACs by `3.51× → 19.13×` (`P = 64..4,096`) and achieving `16.93×–22.39×` CUDA scan speedup with coalesced SM 7.5 kernels (`0` transposes, `0` steady-state syncs).
- **Geometry-Aware Training (`L_compact`) & Low-Rank / Secant Page Moments:** Adds an auxiliary compactness loss (`compactnessLoss_nonneg`) that tightens visual page radii (`2.763×` tighter on live T4) and factors the `d_K × d_V` first-order page covariance `C_p = U_p V_pᵀ` into rank-4 (`512` scalars = `0.314×` raw KV) or rank-8 (`1,024` scalars = `0.564×` raw KV) moments with Eckart–Young certified spectral-tail bounds (`paged_lowRankFirstOrder_retrieval_cert`). Replacing the tangent bound `cosh(Δ) − 1` with the **§VI.4 Secant chord** (`1 − sech(Δ) < min(1, cosh(Δ) − 1)`) tightens Tier-1 error certificates **`6.305×`** and pairs with certified remote-tail omission (`paged_remoteTail_omission_cert`).

#### 2. 100% AdamW-Free `ChordATGOptim` (`O6`), Part V Width-Scaled NS, & Part V.4 Box-Bounded `RMSNorm` (Parts III & V)
- **Exact `4N` Persistent State (`0` AdamW Groups):** Classifies every trainable parameter into one of 4 ATG geometries (`clos3_block`, `rect_matrix`, `vocab/head/tied/pos_row`, `filter_dw`/`scalar_softsign`) with exact dual-norm step scaling (`rect_spectral_nuclear_duality`, `tied_embedding_head_intersection`, `scalar_softSign_regularized_optimal`), cutting optimizer state by **`50.0%` vs AdamW** (`5,458,224 B` vs `10,916,448 B` on T2b `ChordV67`) and **`51.6%` vs hybrid `ChordV66_Polar`**.
- **Safeguarded Alignment (`guard_gamma = 0.1`) & SM 7.5 Fast Batched Kernels:** Executes Lean's zero-slack alignment test (`guarded_atg_optimizer_end_to_end_stationarity`) per atom inside `11/11` `0`-spill SM 7.5 CUDA kernels (`<= 5` launches/step, `0` host syncs), slashing Guarded O6 overhead from `+32%` down to **`+1.68%`** while delivering **`+18.36 pts`** accuracy on Swapped-Chart T2b!
- **Part V Width-Scaled NS (`Clos-3` Semantic Head, `BlockPolar-NS`, Cadence-`K`):** `Clos-3` semantic projections cut semantic parameters `5.06× → 15.03×` (`90,888` vs `459,528` at `d = 256`) and 7-step NS FLOPs `79.2× → 669.5×`; tiled `BlockPolar-NS` (`B = 64`) achieves **`10.48×` faster training steps** (`2,082.8 -> 198.74 ms/step`) via SM 7.5 batched Newton-Schulz; Cadence-`K` amortizes NS cost `K×` with exact Frobenius off-cadence descent (`cadence_guarded_atg_stationarity`).
- **Lean Part V.4 Box-Bounded `RMSNorm` (`norm_box_bound = 4.0`):** Live T4 diagnostics uncovered that unbounded `scalar_softsign` on `RMSNorm` gains (`wd = 0`) can march linearly outward (`γ_T ≥ γ_0 + c·T`), driving quadratic `SwiGLU` past FP16 `65,504` and triggering checked Q30 `FloatingPointError`. Formalized in Part V.4 (`unbounded_rmsNorm_swigluOut_q30_guard_violation` vs `box_rmsNorm_swiglu_fp16_q30_safe`), clamping non-rail `RMSNorm`/`PerHeadRMSNorm` gains inside `[-4.0, +4.0]` (keeping `rail_norm` at `[-0.04, +0.04]`) permanently guarantees exact-real FP16-range and Q30-guard safety for all steps `T` at **`0` extra optimizer bytes** and **`0` extra launches**.

#### 3. Sub-Quadratic Semantic Training, Multi-Hop Composition, Top-1 Logit Certs, & Part VII Streaming Inference (Parts VI & VII)
- **End-to-End Logit & Multi-Hop Certification ([SemanticScalingAndCertsV67.lean](https://github.com/Llaminar/chord/blob/main/Chord/SemanticScalingAndCertsV67.lean)):** Spherical-cone causal prefix recurrence, `H`-hop query-ball composition (`multiHop_queryBall_composition`), exact terminal fusion pullback (`pulledBack_fusion_logit_pair_cert`), certified `Top-1` preservation (`output_logit_top1_preserved`), and sharp `‖softmax(z̃) − softmax(z)‖₁ ≤ 2·tanh(ε/2)` (`softmax_l1_le_two_tanh_half`).
- **Part VII Unified Streaming Inference ([InferenceComplexityV67.lean](https://github.com/Llaminar/chord/blob/main/Chord/InferenceComplexityV67.lean) + [inference_chord_v67.py](https://github.com/Llaminar/chord/blob/main/benchmarks/v6_7_colab/inference_chord_v67.py)):** Proves exact prefill-then-decode equivalence across conv, window ring, Delta recurrence, typed suffix pointer, and streaming secant pages (`chordBackbone_prefill_then_decode_docConv_exact`, `streaming_ballSecant_unitPrior_top1_preserved`), establishes `L ≥ 256` memory & decode crossovers (`inference_ref_impl_crossover_theorem`), and ships `15/15` `0`-spill SM 7.5 CUDAGraph decode kernels (FP64-accumulated Split-K exact semantic decode, batched Gram-Eigh secant compression, and `O(1)` backbone decode).

```mermaid
flowchart LR
    subgraph TRAIN["100% AdamW-Free Training (ChordATGOptim O6, 4N B)"]
        G1["Geometry A: Clos-3 legs (batched NS)"]
        G2["Geometry B: Rect / BlockPolar-NS (B=64)"]
        G3["Geometry C: Tied/Vocab/Pos rowwise l2"]
        G4["Geometry D: DW conv + Box SoftSign (|RMSNorm|<=4, |rail|<=0.04)"]
        GUARD["Zero-slack Alignment Guard (gamma=0.1, +1.68% overhead)"]
        G1 --> GUARD
        G2 --> GUARD
        G3 --> GUARD
        G4 --> GUARD
    end

    subgraph INFER["Part VII Unified Fused Streaming Inference (CUDAGraph)"]
        BB["O(1) Backbone: Conv + Window Ring + Delta + Bounded Pointer (19.86 MiB @ 32K)"]
        EX["Exact Split-K Semantic (FP64 accum, 2.16x faster than Dense @ 32K)"]
        SEC["Secant R4 Summary / Certified Lazy (6.38x smaller cache, 2.77x faster @ 32K)"]
        CERT["Top-1 Logit & 2*tanh(eps/2) Softmax-TV Cert (1.0000 greedy/AR parity)"]
        BB --> EX --> CERT
        BB --> SEC --> CERT
    end

    GUARD -. "Identical weights -> 0 retraining" .-> BB

    classDef tr fill:#14532d,stroke:#4ade80,color:#f0fdf4,stroke-width:1.5px
    classDef inf fill:#1e3a5f,stroke:#60a5fa,color:#eff6ff,stroke-width:1.5px
    classDef cert fill:#4c1d95,stroke:#c084fc,color:#faf5ff,stroke-width:1.5px
    class G1,G2,G3,G4,GUARD tr
    class BB,EX,SEC inf
    class CERT cert
```

| Machine-Verified Lean 4 Theorem (`Chord v6.7`) | What It Proves |
|---|---|
| [`compactnessLoss_nonneg`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L390), [`page_firstOrderApprox_sharp_cosh_cert`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L943), [`lowRank_page_storage_64x64_witness`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L9797), [`paged_lowRankFirstOrder_retrieval_cert`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L10636) | Nonnegative GAT compactness loss (`L_compact`), sharp `O(Δ²)` `cosh(Δ) − 1` first-order page certificate, exact `64×64, m=16` low-rank storage witnesses (`512/1,024` vs `4,096` scalars), and certified low-rank SVD multi-page retrieval. |
| [`exact_lookup_requires_rank`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L1563), [`axial2D_inverse_exact`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L3475), [`axial2D_bibo_exact`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L3503), [`vision_work_linear_bound`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L5361), [`vision_rail_gain_initial_pack`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L5413), [`crossTierRetrieval_full_exact`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L6321) | Positive-kernel rank barrier, exact separable 2D bidirectional exponential inverse & uniform BIBO bound, `O(P)` `ChordVisionStemV67` work bound, `[-0.04, 0.04]` `rail_norm` Q30 headroom, and 3-tier `V8 → V7` exact cross-tier retrieval. |
| [`rect_spectral_nuclear_duality`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L6956), [`tied_embedding_head_intersection`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L7486), [`rectNS_cubic_iter_contractive`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L7919), [`rectNS_quintic_invariant`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L8311), [`guarded_atg_optimizer_end_to_end_stationarity`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L9204), [`v67_chart_momentum_bytes_witness`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L9737) | Unified 4-geometry ATG dual-norm optimality, rectangular cubic & monotone-quintic NS contraction, safeguarded per-atom stationarity, and exact `4N` O6 state witness (`5,458,224 B` vs `10,916,448 B` AdamW). |
| [`v67_clos3_semantic_head_scale_witness`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L11198), [`blockwise_nuclear_l2_polar_optimal`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L11753), [`cadence_guarded_atg_stationarity`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L12346), [`unbounded_rmsNorm_swigluOut_q30_guard_violation`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L13103), [`box_rmsNorm_swiglu_fp16_q30_safe`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L13278), [`v67_box_rmsNorm_nonvacuous_instantiation`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L13498) | Part V width-scaled Clos-3 semantic head (`90,888` vs `459,528` @ `d=256`), optimal `B×B` blockwise nuclear-`ℓ₂` polar, Cadence-`K` amortized stationarity, and **Part V.4** unbounded `RMSNorm` FP16/Q30 overflow proof vs permanent box-bounded `[-4, 4]` safety + `1/2`-ULP Q30 accuracy bound. |
| [`causal_prefix_cone_recurrence`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticScalingAndCertsV67.lean#L693), [`subquad_semantic_train_complexity`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticScalingAndCertsV67.lean#L945), [`multiHop_queryBall_composition`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticScalingAndCertsV67.lean#L2287), [`pulledBack_fusion_logit_pair_cert`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticScalingAndCertsV67.lean#L2513), [`output_logit_top1_preserved`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticScalingAndCertsV67.lean#L2807), [`softmax_l1_le_two_tanh_half`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticScalingAndCertsV67.lean#L2890) | Spherical-cone causal prefix recurrence, sub-quadratic training complexity, `H`-hop query-ball composition, terminal fusion logit pullback, exact `Top-1` preservation, and sharp `2·tanh(ε/2)` Softmax-TV bound. |
| [`secant_factor_lt_one_and_cosh_sub_one`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticScalingAndCertsV67.lean#L3323), [`paged_secantLowRank_retrieval_cert`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticScalingAndCertsV67.lean#L3596), [`paged_remoteTail_omission_cert`](https://github.com/Llaminar/chord/blob/main/Chord/SemanticScalingAndCertsV67.lean#L4294) | §VI.4 Secant exponential tail inequality `1 − sech(Δ) < min(1, cosh(Δ) − 1)`, certified low-rank secant retrieval, and certified remote-tail page omission. |
| [`chordBackbone_prefill_then_decode_docConv_exact`](https://github.com/Llaminar/chord/blob/main/Chord/InferenceComplexityV67.lean#L3760), [`streaming_ballSecant_unitPrior_top1_preserved`](https://github.com/Llaminar/chord/blob/main/Chord/InferenceComplexityV67.lean#L3479), [`certified_unitPrior_decode_step_cost_bridge`](https://github.com/Llaminar/chord/blob/main/Chord/InferenceComplexityV67.lean#L4594), [`inference_crossover_all_L_ge_256`](https://github.com/Llaminar/chord/blob/main/Chord/InferenceComplexityV67.lean#L4754), [`inference_ref_impl_crossover_theorem`](https://github.com/Llaminar/chord/blob/main/Chord/InferenceComplexityV67.lean#L4870) | Part VII exact streaming prefill-then-decode equivalence, box-free ball-only secant `Top-1` certification (`640` vs `768` MACs/page), execution-to-cost bridge, and universal `L ≥ 256` memory/HBM/decode crossovers. |

---

### Phase 6 — Scale-Up & Systems Co-Design: Reversible Sparse MoE, `v5-Opt`, & Consumer Rigs

Because the `G`-branch in every reversible block requires only deterministic forward evaluation (never invertibility), Chord houses **Sparse Top-K MoE experts** directly inside `G(t)` while keeping live boundary activation storage **`O(1)` in depth `L`** (`2.0t` barrier, zero per-layer expert routing tape). Paired with the **geometry-aware `v5-Opt` optimizer** (shared per-path second moments saving `63/128 = 49.22%` of Monarch leg state at `d = 8192` + lazy event-clock updates on idle experts) and **Chunked Hybrid Vocabulary Banks** (respecting the ATG low-rank barrier `rank(U·P) ≤ r < d`), Chord's compute, PCIe uplink, and host-RAM residency limits are formalized for heterogeneous consumer rigs (e.g. the Llaminar `2× RTX 3090 + 4×–12× MI50 + dual Xeon NUMA` dev box).

| Machine-Verified Lean 4 Theorem | What It Proves |
|---|---|
| [`direct_work_floor`](https://github.com/Llaminar/chord/blob/main/Chord/ActiveComputeAndMoE.lean#L30), [`saving_8192`](https://github.com/Llaminar/chord/blob/main/Chord/ActiveComputeAndMoE.lean#L155), [`lazy_prefix_clock`](https://github.com/Llaminar/chord/blob/main/Chord/ActiveComputeAndMoE.lean#L174), [`momentum_separation`](https://github.com/Llaminar/chord/blob/main/Chord/ActiveComputeAndMoE.lean#L195) | Bilinear active-compute floors (`6 P_act N` / `8 P_act N`), exact `63/128` (`49.22%`) `v5-Opt` state saving at `d = 8192`, exact lazy event-clock updates, and dense-momentum divergence witness. |
| [`residency_iff`](https://github.com/Llaminar/chord/blob/main/Chord/HeterogeneousRigBounds.lean#L54), [`uplink_floor`](https://github.com/Llaminar/chord/blob/main/Chord/HeterogeneousRigBounds.lean#L111), [`overlap_iff`](https://github.com/Llaminar/chord/blob/main/Chord/HeterogeneousRigBounds.lean#L143), [`same_island`](https://github.com/Llaminar/chord/blob/main/Chord/HeterogeneousRigBounds.lean#L174) | Exact VRAM/RAM residency, PCIe uplink floor `2·φ·M·K·d·b / B_up`, modeled compute-communication overlap threshold, and same-island drift elimination. |
| [`factor_barrier`](https://github.com/Llaminar/chord/blob/main/Chord/RecallVocabAndDyadic.lean#L117), [`filled_full_rank`](https://github.com/Llaminar/chord/blob/main/Chord/RecallVocabAndDyadic.lean#L186), [`v63_flops_linear_in_N`](https://github.com/Llaminar/chord/blob/main/Chord/V63ResourceBounds.lean#L58), [`v63_t4_prose_flop_witness`](https://github.com/Llaminar/chord/blob/main/Chord/V63ResourceBounds.lean#L94), [`v63_frontier_32k_flop_witness`](https://github.com/Llaminar/chord/blob/main/Chord/V63ResourceBounds.lean#L110), [`v63_t4_vram_floor_witness`](https://github.com/Llaminar/chord/blob/main/Chord/V63ResourceBounds.lean#L229) | ATG vocabulary low-rank barrier vs constructive full-rank Hybrid Bank; `Chord v6.3` `O(B·N)` FLOP ledger (`> 2.6×` without replay / `> 2.1×` with `8P` replay at `d=256, N=512`; `> 15×` with `8P` replay at `d=4096, N=32K, V=32,768` — noting `V=32,768` exceeds `v6.5`'s current 14-bit `V ≤ 16,383` planner bound); and conditional modeled `264.6 MB` (`< 265 MB`) T4 reversible VRAM total. |

---

## Theoretical Advantages Over Traditional Dense Transformers

| Dimension | Traditional Dense Transformer (Baseline) | Chord (Modeled & Proven Properties) | Formal & Empirical Backing |
|---|---|---|---|
| **Sequence Compute** | `O(N²·d + N·d²)` quadratic attention + dense projections | **Linear-in-`N` backbone `O(N·(d^(3/2) + W·d + d·d_h))`** + one 3-order planner invocation (3 integer sorts: `O(N)` fixed-width radix model / `O(N log N)` comparison sort) | [`v63_flops_linear_in_N`](https://github.com/Llaminar/chord/blob/main/Chord/V63ResourceBounds.lean#L58): `v6.3` FLOP ledger gives `> 2.6×` (`6P`) / `> 2.1×` (`8P` replay) fewer FLOPs at `d=256, N=512`, and `> 15×` (`8P`) at `d=4096, N=32K, V=32,768` |
| **Training Activation VRAM** | Conventional stored activations `O(L·B·N·d)` (reducible via checkpointing at `O(L)` replay tradeoff) | **`O(1)` boundary storage in depth `L`** (`2t` bit-exact modular-lattice rails + `9/16` remaining FP16 packed primal bytes = `43.75%` reduction) | [`boundary_floor`](https://github.com/Llaminar/chord/blob/main/Chord/ReversibleBarrier.lean#L107), [`checkedPackInitial_exact`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1567), [`v65_run_and_read_reversible`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1809); `6.25×` T4 VRAM cut measured on `v6.1`, `264.6 MB` modeled T4 total |
| **Decode Bandwidth & Inference State** | Streams full `O(L·N·d)` K+V cache from HBM on **every** generated token (`256.31 MiB` @ `32K`, `54.6 tok/s` on T4) | **Part VII Streaming Megakernel + CUDAGraph (`O(1)` backbone + Secant R4 / Split-K Exact)** with exact prefill-then-decode equivalence (`1.0000` greedy & AR parity) | [`chordBackbone_prefill_then_decode_docConv_exact`](https://github.com/Llaminar/chord/blob/main/Chord/InferenceComplexityV67.lean#L3760), [`inference_ref_impl_crossover_theorem`](https://github.com/Llaminar/chord/blob/main/Chord/InferenceComplexityV67.lean#L4870): **`4.03×` faster** (`220.1 tok/s`) & **`12.90×` smaller cache** (`19.86 MiB`) in `backbone_o1`, **`2.77×` faster** & **`6.38×` smaller** in `secant_r4_summary`, **`2.16×` faster** in `100%` exact Split-K @ `32K` |
| **Projection Parameters** | `O(d²)` dense `Q/K/V/O`, FFN, & semantic head matrices | **`O(d^(3/2))` 3-factor Clos-Monarch (`FusedClos3Linear`)** across backbone, vision stem, & semantic head (`5.06× → 15.03×` fewer semantic params) | [`clos3_compression_witnesses`](https://github.com/Llaminar/chord/blob/main/Chord/ClosMonarch.lean#L120), [`v67_clos3_semantic_head_scale_witness`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L11198): **`4×` / `5.33×` / `21.33×`** backbone cut & **`79.2× → 669.5×`** semantic NS FLOPs speedup |
| **Exact & Fuzzy Long-Range Recall** | Full KV attention degrades beyond RoPE horizon (`+35.7%` PPL on `512 -> 1024`) and converges slowly on Zoology (`ep 17`) | **3-order suffix-backoff (`m ∈ {1,2,3}`, `N < 2^20`, `V ≤ 16,383`)** + masked-null contextual scoring + unified semantic head | [`suffixBackoffMerge_eq_spec`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L658): **Official Zoology `t4_mqar` `99.963%` acc crossing `99.5%` at Epoch 2 (`8.5×` faster than Dense MHA's Epoch 17)**, `2.37×` smaller opt state, `1.73×` smaller state, `548.6 MB` less VRAM |
| **Multimodal Resolution & Vision Scaling** | Injects all `P` fine visual patches into quadratic `O((N+P)²)` layers (`O(P²)` ViT exponent `1.3644`) | **`O(P)` `ChordVisionStemV67` (`NormalizedBiExpScan2D` + `FusedClos3Linear`, exp `0.9855`)** + `8–16` `V8` summaries in rails + 3-Tier Certified Secant `V7` Memory | [`axial2D_inverse_exact`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L3475), [`vision_work_linear_bound`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L5361): Real **`Imagenette` `+15.85 pts` Top-1 over `DenseViT`** (`52.66%` vs `36.82%`); at **`1024×1024px`**: **`2.045×` faster wall-clock, `11.57×` less VRAM, `5.09×` fewer MACs**; T2b **`41.31%` vs Dense `39.55%`** at `3.07×` less VRAM |
| **Optimizer State & Stability** | `8N` FP32 bytes (`2×` AdamW moments per param) | **100% AdamW-Free `ChordATGOptim` (`O6`, exact `4N` bytes, `0` AdamW groups)** + `guard_gamma = 0.1` (`+1.68%` overhead) + **Part V.4 `[-4, 4]` `RMSNorm` box** | [`atg_half_adam_exact`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L9585), [`box_rmsNorm_swiglu_fp16_q30_safe`](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean#L13278): exact **`4.0 B/param` (`50%` cut vs AdamW; `6.0×–7.9×` smaller than matched Dense)**, `0` Q30 overflows across all `ChordV67` T4 runs |
| **Sparse MoE Reversibility** | Conventional backprop stores per-layer activations / routing tapes | **Zero routing tape** — deterministic `G(t)` replay reconstructs exact integer rails even with Top-K MoE | [`reverseNetwork_comp_forwardNetwork`](https://github.com/Llaminar/chord/blob/main/Chord/ReversibleBarrier.lean#L69), [`v65_invert_advance`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1722) |

### Honest Scope & Proven Limitations
Our Lean suite and live T4 benchmarks explicitly certify where the mathematical model can fail and where engineering gaps remain:

- **Part VII Streaming Prefill vs Decode & Untrained Certified Pruning (`v6.7`):** Chord v6.7 beats parameter-matched `dense_sdpa_kv` on **decode** at every tested length `L = 256..32,768` (`2.16×–4.03×` faster at `32K`) and on **cache memory** (`6.38×–12.90×` smaller at `32K`), while `dense_sdpa_kv`'s parallel cuBLAS/FlashAttention **prefill** (`8.35 ms` @ `256`, `424.1 ms` @ `32K`) remains faster than Chord's current sequential token-by-token megakernel prefill (`178–270 ms` @ `256`, `15.5–17.0 s` @ `32K`; chunked parallel prefill is planned next). Similarly, `chord_dense_megakernel_cg_secant_r4` (`certified_lazy_secant`) achieves `2.44×` smaller resident cache at `32K` (`104.86` vs `256.31 MiB`) and `1.0000` greedy parity, but under untrained high-radius random weights opens all pages (`38.55 ms/tok` worst-case), whereas GAT-trained weights shrink page radii `2.763×` and reduce opened pages by `30.8%` (`V3` audit).
- **V4 CIFAR-10 Legacy `ChordV66_Polar` Overflow & Unguarded vs Guarded O6 (`v6.7`):** On real HF `uoft-cs/cifar10` `2×2` Mosaic (`1,200` steps, matched `base_lr = 1.5e-3`), `ChordV67_ATG_O6_Unguarded` (with Lean Part V.4 `norm_box_bound = 4.0` + `0.04` `rail_norm` cap) finished `1,200/1,200` steps `100%` finite (`16.09%` acc), whereas legacy `ChordV66_Polar` (unbounded `RMSNorm` / `rail_norm`, `benchmarks/v6_6_colab/` kept strictly frozen) threw `FloatingPointError` in `_quantize_q30_checked` (`models_chord_v66.py:145`) — empirically confirming Part V.4's unbounded-gain divergence theorem. On `V3` Swapped-Chart, Guarded O6 (`rms_floor = 1e-4, guard_gamma = 0.1`, `+1.68%` step overhead) outperformed Unguarded O6 by **`+18.36 pts`** (`40.53%` vs `22.17%`), showing that the alignment guard is critical on hard fine-grounding tasks.
- **Short-Horizon / Low-Resolution Kernel Overhead & Nano `lm-eval` Scale (`v6.7`):** Fast SM 7.5 batched kernels cut `ChordV67` step times `2.32×–13.33×` (`DenseSem_BlockPolar` `2,082.8 -> 198.74 ms/step`, `Guarded` `618.3 -> 205.00 ms/step`), and `ChordVisionV67` crosses over `DenseViT` at `1024×1024px` (`2.045×` faster, `11.57×` less VRAM), while tiny single-image `128–512px` `DenseViT` still has lower kernel launch overhead (`1.53–2.28 ms` vs `5.53–6.82 ms`). In Pillar 4, official EleutherAI `lm-eval 0.4.13` evaluates scratch 500-step Nano controls (`1.25M` Chord vs `4.89M` `StdDense` on identical WikiText-2 `train` batches) as a clean parameter-/memory-efficiency baseline rather than frontier LLM scale; `eval_lm_harness_v67.py` scores loglikelihoods via full-prefix recomputation (`1,897 tok/s`), while streaming decode is benchmarked in `bench_inference_v67.py`.
- **Prior `v6.5` / `v6.6` Calibration Notes & Proven Pointer Defeat Modes ([`v65_defeated_counterexamples`](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean#L2417)):** `v6.5`/`v6.6`/`v6.7` lexical routing is not infallible — a newer conflicting 3-gram `(A, B, C) ↦ 12` wins Rank-1 and defeats `(A, B, C) ↦ 10`; aggressive retention resets (`k_4 = 1/1000`) can defeat a positive raw score margin; and any strict adverse base-logit margin `> γ_65` overrides the copy bonus.
- **Gradient, Alignment, & Model Boundaries:** Finite-vocab CE residual shrinkage applies symmetrically to `v6.4`–`v6.7` ([`ce_target_bonus_residual`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L137)); saturated retention zeroes the current-query `w_k` derivative; lag-1 Delta keys can hurt same-position recall ([`delta_lagged_can_hurt_same_position`](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean#L1311)); the 14-bit suffix planner requires `V ≤ 16,383` and `N < 2^20`; Part V.4's FP16-range (`< 65,504`) and Q30-guard theorems are proved in exact real arithmetic (`ℝ`, outside binary16 intermediate rounding); and Lean certifies mathematical models over effective states (Q30 STE backward dynamics, CUDA determinism, and training convergence remain empirical).

---

## Complete Machine-Verified Lean 4 Proof Atlas (`v5` – `v7.2`)

All **25 modules**, **1,198 public named theorems**, and **6,080 verified declarations** (`52,655` lines) are verified by [scripts/Audit.lean](https://github.com/Llaminar/chord/blob/main/scripts/Audit.lean) + `leanchecker` at `trustLevel = 0` with axioms contained in `{propext, Classical.choice, Quot.sound}` and zero `sorry`, `admit`, `unsafe`, `native_decide`, or linter overrides (plus mandatory **Astra 6.3 `xhigh`** independent audits). See [docs/formal_proofs.md](https://github.com/Llaminar/chord/blob/main/docs/formal_proofs.md) for the complete grouped overview across all 25 modules.

| Module | Theorems | Phase & Principal Proven Results |
|---|---:|---|
| [Chord/Prelude.lean](https://github.com/Llaminar/chord/blob/main/Chord/Prelude.lean) | `1` | Information-theoretic lossless slot lower bound (`n ≤ m`). |
| [Chord/ReversibleBarrier.lean](https://github.com/Llaminar/chord/blob/main/Chord/ReversibleBarrier.lean) | `18` | Phase 0/6: Arbitrary-depth Sparse MoE shear bijection, `2t` boundary floor, residual collision counterexample, Cauchy-Schwarz checkpoint pebbling barrier, `2^(-1074)` dyadic telescoping certificate. |
| [Chord/ActiveComputeAndMoE.lean](https://github.com/Llaminar/chord/blob/main/Chord/ActiveComputeAndMoE.lean) | `20` | Phase 1/6: `6 P_act N` / `8 P_act N` work floors, sharp AM-GM Monarch optimality, `v5-Opt` `63/128` (`49.22%`) state saving at `d = 8192`, lazy event-clock equivalence, dense-momentum divergence witness. |
| [Chord/HeterogeneousRigBounds.lean](https://github.com/Llaminar/chord/blob/main/Chord/HeterogeneousRigBounds.lean) | `10` | Phase 6: Residency characterization, `4× MI50 + 2× 3090 + 2× CPU` separation, PCIe uplink floor, modeled overlap threshold, same-island drift elimination. |
| [Chord/RecallVocabAndDyadic.lean](https://github.com/Llaminar/chord/blob/main/Chord/RecallVocabAndDyadic.lean) | `21` | Phase 6: Associative-recall capacity floors, inductive `S = 1` causal index, ATG vocabulary low-rank barrier vs constructive full-rank Hybrid Bank, 21-term `2·atanh(1/3)` rational bit-deficit bound, `sweep_rank64`. |
| [Chord/L1BIBOScanInvariance.lean](https://github.com/Llaminar/chord/blob/main/Chord/L1BIBOScanInvariance.lean) | `24` | Foundation (`v5`): Uniform L1-BIBO scan bound, L2-gain & derivative blow-up near `1`, depth-`L` length-independent bounds, exact doubling settling-time window. |
| [Chord/ClosMonarch.lean](https://github.com/Llaminar/chord/blob/main/Chord/ClosMonarch.lean) | `20` | Phase 1: `Ω(d^(3/2))` AM-GM lower bound (`O(d^(3/2))` balanced `Clos3` / `HMon2`) & compression witnesses (`4×`, `16/3×`, `64/3×`), 2-factor `T7` rank-1 obstruction (`dist² ≥ 1`) vs `0`-residual single-slice recovery, balanced `g^(1/k)` init, exact `k`-factor weight decay. |
| [Chord/HouseholderDelta.lean](https://github.com/Llaminar/chord/blob/main/Chord/HouseholderDelta.lean) | `24` | Phase 3: Pythagorean Householder contraction on `[0, 2]` (unit keys), strictly negative-eigenvalue signed contraction on `(1, 2]` (`a > 0`), SOS Frobenius energy step, joint `(a → 1, β → 2)` unbounded resonance (`Z* = 4000`) vs `Z* < 3` cap at `β ≤ 3/2`, `softBall`, zero-division WY triangular equivalence, Block-Doubling Schur inverse. |
| [Chord/WindowAndPointer.lean](https://github.com/Llaminar/chord/blob/main/Chord/WindowAndPointer.lean) | `56` | Phase 2/4: Strictly positive real null-key denominator, `0` outside-window sensitivity, `≤ L·(W − 1)` stacked horizon (`60` / `138`), truncated conv locality, ideal unclipped reset bound `≤ ε` (see `SuffixPointerV65.lean` for clipped floor), online-to-GPU-sort `last_2_successors` equivalence (`N < 2^20`). |
| [Chord/ModularLatticeRails.lean](https://github.com/Llaminar/chord/blob/main/Chord/ModularLatticeRails.lean) | `49` | Phase 0: `BitVec 64` `0`-bit-flip bijection across wraparound, `O(1)` ResFormer `V_0` anchor, `AB = 0` dynamic Hyper-Connections, cross-rail shear breaking parity isolation, exact `L = 6` attenuation & Fibonacci path count (`609`), `RMSNorm` scaling, `SO(2)` integer non-isometry counterexamples. |
| [Chord/ArchitectureV63.lean](https://github.com/Llaminar/chord/blob/main/Chord/ArchitectureV63.lean) | `6` | Phase 3: Sigmoid/logit Delta gate calibration, factored gate threshold, uniform `ChordV63Config` Delta certification, multi-scale master composition (`d ∈ {128, 256, 512, 4096}`). |
| [Chord/V63ResourceBounds.lean](https://github.com/Llaminar/chord/blob/main/Chord/V63ResourceBounds.lean) | `13` | Theory/Systems (`v6.3`): `O(B·N)` FLOP ledger (`> 2.6×` / `> 2.1×` T4 prose; `> 15×` frontier `32K, V=32,768`), unfused vs `3×` SRAM-fused Clos-Monarch AI, chunked CE logit savings, `int32` rail savings, conditional modeled `264.6 MB` T4 VRAM total. |
| [Chord/ArchitectureV64.lean](https://github.com/Llaminar/chord/blob/main/Chord/ArchitectureV64.lean) | `31` | Phase 0/3: `BitVec 64`/`32` `SeqSingleShear` bijection, `L = 2` direct composition, `-50%` logical rail traffic (`120d -> 60d`), `L = 6` path count `2,017` vs `609`, periodic-sync annihilation counterexample, FP16 `mod 64` shared-residue packing (`9/16` primal, `19/60` combined remaining), trigram sign cancellation vs `SiLU` crowding, `O(√d)` gate cap. |
| [Chord/SuffixPointerV65.lean](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean) | `54` | Phase 4 (`P0`): Universal Rank-1/2 `suffixBackoffMerge = suffixBackoffSpec`; bounded `BitVec 64` GPU planner given signed-key `argsort` (`N < 2^20`, `V ≤ 16,383`, nonnegative keys, `exists_sortedKeyOrder`); clipped erasure (`10^-6`/`e^-30` + routed finite-sigmoid counterexample); `v6.4` mixer pointer & outer-gate invariance; `0/1/2`-slot masked null softmax (`B : Fin 3 → Fin 2 → ℝ`, exact iff singleton thresholds); effective-state `ImplementationDerived` (`keep64` from `E0`, `keep65` from `H`, finite `k = 0.9`) eviction & controlled same-candidate separation witnesses; defeat counterexamples; `+272` / `+548` param delta. |
| [Chord/PipelineDynamicsV65.lean](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean) | `42` | Phase 0/3/5 (`P1`): Symmetric finite-vocab CE residual shrinkage; zero terminal `HasFDerivAt` for `v6.4` `copy_boost` vs actual clipped `v65DeepBonusAtQuery` `HasFDerivAt` (routed matching singleton interior & saturated branches, `k_t = 10^-8` divergence counterexample, all-plan 0/1/2-slot zero-grad cases, concrete `1/8` preceding-context witness, `V = 2` nonzero CE copy-pullback witness); abstract shared-mask `drop50` expectation; Python-faithful integrated `conjConv4` + `max(norm, 10^-6)` + `softBall(√2)` + `deltaRun` witness (`0 < 181/150`) + error bound + same-position counterexample; binary16 Q30 `mod 64` divisibility; checked initial packing (`checkedPackInitial_exact`) & packed updates; two-sided unpacked `BitVec 64` reversal; integrated observable `v65RunAndRead`. |
| [Chord/SemanticPagingV66.lean](https://github.com/Llaminar/chord/blob/main/Chord/SemanticPagingV66.lean) | `57` | Phase 5B (`v6.6`): Null-augmented visible dense retrieval; `1/√64` concentration collapse vs learned `τ` `≥ 9/10` concentration; joint box+ball page score interval `[l_c, h_c]`; weighted Jensen `Z_lb` & capped midpoint proxy; universal Euclidean error certificate `‖y_paged − y_dense‖₂ ≤ min(2M, 2M · E_tail / Z_lb)`; deterministic top-page selection (`selectTopPages`); moving-radius conservativeness; refreshed summary gradients; Step-0 zero-init terminal fusion identity (`terminalFusedLogits_zero_fusion`); multi-read nonlinear separation & missed-grounding witnesses. |
| [Chord/MultimodalAndSemanticV66.lean](https://github.com/Llaminar/chord/blob/main/Chord/MultimodalAndSemanticV66.lean) | `127` | Phase 5B (`v6.6`): `ValidSchedule` completed-event & document causality (`docMaskedWindow_local`, non-causal global MoE counterexample); protected Delta instruction heads over arbitrary media spans (`deltaRun_protected_span_exact`) vs unprotected decay witness; pre-truncation typed 3-order GPU suffix planner (`typedGpuSuffixPlan_eq_spec`); frozen lexical erasure clock over media spans (`frozen_lex_clock_over_media_span`); causal segmented tree scan; end-to-end multi-head multimodal causality, `[0, 0]` `BitVec 64` reversibility & checked int64 refinement (`v66_checked_prepared_multimodal_refinement`); cubic Newton-Schulz matrix contraction (`nsCubicMat_frobNorm_iter_contractive`), 3-stage Clos-3 Polar update composition, and exact `257/512` (`49.8046875%`) persistent leg-moment savings. |
| [Chord/OptimizationAndPagingBoundsV66.lean](https://github.com/Llaminar/chord/blob/main/Chord/OptimizationAndPagingBoundsV66.lean) | `37` | Phase 5B (`v6.6 V4.1`): Valid-masked key-clustering dense invariance (`visibleDenseRetrieval_permits_invariant`), unique centroid dispersion minimizer (`page_centroid_unique_minimizer`), `buildPageOf` diameter bound, FP32 centroid-rounding-safe Jensen (`page_weighted_jensen_exp_approx`), exact sharp `arcsinh(1) = log(1 + √2)` informative-certificate threshold (`sharpTailFactor_lt_one_iff_lt_log_one_add_sqrt_two`), zero-radius exactness, cubic NS Frobenius energy bound `≤ k`, quadratic smoothness optimum & saturation overshoot witness, implementation-faithful RMS-trust `polarStepScale` conditional descent, exact-real exponential upper envelope, and 3-stage Clos-3 matrix operator contraction (`clos3_rmsTrust_three_stage_bound`). |
| [Chord/ATGVisionAndUnifiedOptV67.lean](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean) | `314` | Phase 5C (`v6.7` Parts I–V.4, `13,540` lines): Sharp weighted centroid radius & `L_compact` GAT compactness; exact `O(Δ²)` `cosh(Δ) − 1` first-order page moments & low-rank SVD (`rank-4/8`) retrieval certificates; positive-kernel rank barrier, exact separable 2D bidirectional exponential inverse (`axial2D_inverse_exact`) & uniform BIBO bound, `O(P)` `ChordVisionStemV67`, `[-0.04, 0.04]` `rail_norm` Q30 headroom, & 3-tier `V8 → V7` adaptive visual hierarchy; 100% AdamW-free 4-geometry ATG dual-norm optimizer (`ChordATGOptim` `O6`, exact `4N` bytes = `5,458,224 B`), rectangular cubic & monotone-quintic NS, safeguarded stationarity (`guarded_atg_optimizer_end_to_end_stationarity`); Part V width-scaled Clos-3 semantic projections, `B×B` blockwise nuclear-`ℓ₂` polar, Cadence-`K` amortized NS; and **Part V.4** unbounded `RMSNorm` FP16/Q30 overflow proof vs permanent `[-4, 4]` box-bounded SwiGLU FP16-range/Q30-guard safety (`box_rmsNorm_swiglu_fp16_q30_safe`). |
| [Chord/SemanticScalingAndCertsV67.lean](https://github.com/Llaminar/chord/blob/main/Chord/SemanticScalingAndCertsV67.lean) | `70` | Phase 5C (`v6.7` Parts VI.1–VI.4, `4,728` lines): Spherical-cone causal prefix recurrence & sub-quadratic semantic training complexity (`subquad_semantic_train_complexity`); direct query-ball multi-hop retrieval & `H`-hop inductive composition (`multiHop_queryBall_composition`); terminal fusion logit pullback (`pulledBack_fusion_logit_pair_cert`), exact `Top-1` preservation (`output_logit_top1_preserved`), sharp `2·tanh(ε/2)` Softmax-TV bound (`softmax_l1_le_two_tanh_half`), and CE/TV certificates; exact base-2 Flash softmax identity, **§VI.4 Secant exponential page moments** (`1 − sech(Δ) < cosh(Δ) − 1`, `paged_secantLowRank_retrieval_cert`), and certified remote-tail page omission (`paged_remoteTail_omission_cert`). |
| [Chord/InferenceComplexityV67.lean](https://github.com/Llaminar/chord/blob/main/Chord/InferenceComplexityV67.lean) | `70` | Phase 5C (`v6.7` Part VII, `5,167` lines): Exact streaming prefill-then-decode equivalence across doc-masked short conv, sliding-window ring buffer, segmented Delta recurrence, unbounded/bounded/typed multimodal suffix pointers, and streaming secant pages (`chordBackbone_prefill_then_decode_docConv_exact`); box-free ball-only secant retrieval (`640` vs `768` MACs/page) & unit-prior self-contained reopening `Top-1` preservation (`streaming_ballSecant_unitPrior_top1_preserved`); formal execution-to-cost bridge (`certified_unitPrior_decode_step_cost_bridge`) and universal `L ≥ 256` memory/HBM/decode crossover theorems (`inference_crossover_all_L_ge_256`, `inference_ref_impl_crossover_theorem`). |
| [Chord/ATGWeightTransportV70.lean](https://github.com/Llaminar/chord/blob/main/Chord/ATGWeightTransportV70.lean) | `57` | `Chord v7.0` (Waves 1–2, `5,871` lines): Exact `RMSNorm` retained-width/branch & SwiGLU monomial gauges; Clos-3 nonsingular cross-ratio test, non-closed Jordan limit & sharp `4×4` PCA (`1 − 1/√2`) vs ATG (`0`) gauge separation (`clos3_cross_block_separation_sharp`); zero-extra-state DeltaNet pre→post-read & SiLU `segConjConv4` transplants; ordinary-softmax anchor embedding, M-RoPE/Dirichlet dispersion & mixed secant-omission pullback certs; weight-only minimax, DeltaNet, SwiGLU depth/anti-correlated `tanh(1/2)`, axial relay & logit-rank obstructions; empirical `Σ`-sketch transfer, Clos-3/SwiGLU cluster-merge optimality, oscillatory RoPE BIBO, O6 primal-dual healing lower cert & master `atg_master_transport_logit_certificate`. |
| [Chord/ZeroBackpropAlignmentV70.lean](https://github.com/Llaminar/chord/blob/main/Chord/ZeroBackpropAlignmentV70.lean) | `10` | `Chord v7.0` Tier-1 Zero-Backprop Alignment (`1,032` lines): Proximal layerwise ridge Gram `Matrix.PosDef`, explicit two-sided inverse & unique closed-form `∃! W_star` (`proximal_ridge_gram_posDef_invertible`), square-completion optimality (`proximal_ridge_normal_eq`), exact reflected-point identity & **sharp `1/(4μ)` parameter displacement bound** (`proximal_ridge_monotone_cert`, parametric witness `proximal_ridge_displacement_sharp_witness`); exact `d_S × d_T` LM-head feature-lift forward reduction & squared Frobenius logit-error bound (`lm_head_feature_lift_exact`, `lm_head_feature_lift_logit_mse_bound`); 1-D convex forward-KL logit temperature `β*` dominance (`forward_kl_temp_convex`, `forward_kl_temp_beats_baseline_and_prior`); and scale-invariant unit-trace `balancedSigma` preserving symmetry & Mathlib `Matrix.PosSemidef` (`balanced_sigma_stage_weight`). |
| [Chord/DeepSeekAndHealingBoundsV71.lean](https://github.com/Llaminar/chord/blob/main/Chord/DeepSeekAndHealingBoundsV71.lean) | `36` | `Chord v7.1` (`1,253` lines): mHC doubly-stochastic Birkhoff spectral contraction (`opNormRect H = 1`), multi-step consensus disagreement & reversible lattice lifts; DeepSeek Lightning Indexer omission mass & shared-KV MQA secant retrieval; DeepSeekMoE top-`k` / bias-recalibration margins, router-weighted SwiGLU cluster merge, Engram gauge & expert pruning/energy-tail bounds; consumer-GPU SSD-backed N-grams (async prefetch zero-stall iff, static top-`C` Zipf RAM optimality, page-read/passthrough bounds, `1/H` centered variance suppression, FFN-to-N-gram fiber projection); O6 healing upper/lower bounds (`noisy_descent`, `pl_noise_envelope`, `pl_strict_contraction_steady_state`, `pl_deterministic_warmstart_rate`, `o6_min_steps_from_displacement` `T_min`, `rank_floor_sq`) & master `healed_ssd_paged_master_logits`. |
| [Chord/NGramTrainingBoundsV72.lean](https://github.com/Llaminar/chord/blob/main/Chord/NGramTrainingBoundsV72.lean) | `31` | `Chord v7.2` (`893` lines): Training-time external / low-rank hashed N-gram tables — exact `8N` vs `4N` vs zero-moment state split (`state_split`), unique touched rows, two-way async forward/backward overlap iff, dirty write-back queue safety & sharp iso-loss sandwich; weighted fiber ridge, finite estimation risk, oracle linear shrinkage dominance & break-even, unscaled/inverted dropout, backbone-protection vs starvation obstruction & LOO scaling; hierarchical ANOVA, exact `r/d` isotropic low-rank noise projection (`lowrank_variance_projection`), risk-aware basis selection, curvature-constrained `protected_shrinkage_opt`, zero-optimizer-state Gauss-Seidel refresh (`refresh`, `deploy_le`), selective refresh & control variates; stale-async drift correction, profiled PL/non-convex run envelopes (`trained`) & end-to-end `master` logit composition. |

*(Note: `Chord v7.3` added 2 additional verified Lean 4 modules — [Chord/CompileTimeSwiGLUOptimalityV73.lean](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean) (`17` theorems) and [Chord/GroupedPagedOptimalityV73.lean](https://github.com/Llaminar/chord/blob/main/Chord/GroupedPagedOptimalityV73.lean) (`15` theorems) — bringing the repository total to **27 modules**, **1,230 public named theorems**, and **6,159 verified kernel declarations** at `trustLevel = 0`.)*

---

## Legacy Verification & Reproduction Commands (`v5` – `v6.7`)

### 4. `Chord v6.7` Self-Tests, Fast SM 7.5 Kernels, & 4-Pillar T4 Benchmarks
```bash
# Core v6.7 & Fast SM 7.5 Kernel Self-Tests
python3 -B -Werror benchmarks/v6_7_colab/vision_chord_v67.py --self-test
python3 -B -Werror benchmarks/v6_7_colab/optim_chord_v67.py --self-test
python3 -B -Werror benchmarks/v6_7_colab/models_chord_v67.py --self-test
python3 -B -Werror benchmarks/v6_7_colab/cuda_v67_fast_kernels.py --self-test
python3 -B -Werror benchmarks/v6_7_colab/cuda_chord_v67_megakernel.py --self-test
python3 -B -Werror benchmarks/v6_7_colab/semantic_paged_train_v67.py --self-test
python3 -B -Werror benchmarks/v6_7_colab/multihop_and_logit_certs_v67.py --self-test
python3 -B -Werror benchmarks/v6_7_colab/inference_chord_v67.py --self-test

# Pillar 1: Core V1-V6 Training & Scaling Suite (--smoke for fast CPU sanity)
python3 -B -Werror benchmarks/v6_7_colab/run_v67_benchmark.py --stages all --out benchmarks/v6_7_colab/t4_v67_fast_evidence.json

# Pillar 2: Part VII Streaming Inference Benchmark (L = 256..32,768)
python3 -B -Werror benchmarks/v6_7_colab/bench_inference_v67.py --self-test
python3 -B -Werror benchmarks/v6_7_colab/bench_inference_v67.py --preset t4_standard --out benchmarks/v6_7_colab/t4_inference_fast_evidence.json

# Pillar 3: Official HazyResearch Zoology Adapter & Suite
python3 -B -Werror benchmarks/v6_7_colab/eval_zoology_v67.py --self-test --zoology-repo /path/to/zoology
python3 -B -Werror benchmarks/v6_7_colab/eval_zoology_v67.py --suite t4_mqar --zoology-repo /path/to/zoology --out benchmarks/v6_7_colab/t4_zoology_evidence.json

# Pillar 4: Neutral Vision Track A (Imagenette + 128..1024px) & Official EleutherAI lm-eval
python3 -B -Werror benchmarks/v6_7_colab/eval_vision_lmms_v67.py --self-test
python3 -B -Werror benchmarks/v6_7_colab/eval_vision_lmms_v67.py --track A --dataset imagenette --out benchmarks/v6_7_colab/t4_vision_evidence.json
python3 -B -Werror benchmarks/v6_7_colab/eval_lm_harness_v67.py --self-test
```

### 5. `Chord v6.6` Self-Tests, Megakernel V4.1, & Targets 1–3 Benchmarks
```bash
python3 -B benchmarks/v6_6_colab/models_chord_v66.py --self-test
python3 -B benchmarks/v6_6_colab/optim_chord_v66.py --self-test
python3 -B benchmarks/v6_6_colab/models_dense_mm.py --self-test
python3 -B benchmarks/v6_6_colab/cuda_chord_v66_semantic_v41.py --self-test
python3 -B benchmarks/v6_6_colab/cuda_chord_v66_megakernel_v4.py --self-test --benchmark
python3 -B benchmarks/v6_6_colab/run_v66_benchmark.py --stages A,B,C1,C2,D --out benchmarks/v6_6_colab/t4_v66_evidence.json
python3 -B benchmarks/v6_6_colab/run_v66_targets_benchmark.py --stages T0,T1,T2a,T2b,T2c,T3 --out benchmarks/v6_6_colab/t4_v66_v41_targets_evidence.json
```

### 6. Prior Certified Python & C++17 Audits
```bash
python3 -B -Werror benchmarks/v5_opt/chord_v5_opt_benchmark.py --workers 4 audit
python3 -B -Werror benchmarks/v5_arch/chord_v5_arch_benchmark.py lock --stamp ea413b3550c6697aa0c54a78dc1b8b23796ed928481040887ad6952f669976d8
python3 -B -Werror benchmarks/v5_moe/chord_v5_moe_benchmark.py lock --workers 8
python3 -B -Werror benchmarks/train_accel_opt/train_accel_opt_benchmark.py audit --workers 4
python3 -B -Werror benchmarks/train_accel_compute/train_accel_compute_benchmark.py lock --workers 8
g++ -O3 -std=c++17 -fno-fast-math -Wall -Wextra -Werror benchmarks/v6_semantic/chord_v6_semantic.cpp -o /tmp/chord_v6_semantic && /tmp/chord_v6_semantic audit && rm -f /tmp/chord_v6_semantic
```
