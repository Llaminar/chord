# Chord v6.6

**A Machine-Verified, Multimodal, Certified Semantic-Paging, Bit-Reversible Sequence Architecture Co-Designed via Arithmetic Tensor Geometry (ATG)**

> **Formal Verification Status:** `18` Lean 4.34.1 modules · **`610` public named theorems** (`3,008` verified declarations at `trustLevel = 0`, `axioms ⊆ {propext, Classical.choice, Quot.sound}`, `0` `sorry`/`admit`/`unsafe`, all passing `lake build --wfail && lake lint && lake test && lake env lean --trust=0`) · [Proof Overview](docs/formal_proofs.md) · [Lean Entrypoint](Chord.lean) · [AGPL-3.0-or-later License](LICENSE)
>
> **Empirical Status:** **`Chord v6.6` Stages A–D** and **`V4.1` Targets 1–3** (WMMA Flash Semantic CUDA + `fast_train` Megakernel V4.1 `N = 512..8192`, GPU-parallel Certified Paged Retrieval `2.02×–3.11×` faster than FlashDense at `Q = 1` + zero-bleed spherical k-means `5.52×` tighter error certificates, converged Swapped-Chart & real HF `uoft-cs/cifar10` `2×2` Mosaic, and real-horizon `TinyStories` `1,500`-step Polar calibration where **`ChordV66_Polar` `1.0462 bpb` beats both `ChordV66_AdamW` `1.0883` and `StdDenseMM_Text` `1.1070`**) are complete and verified on Tesla T4 (see [`Chord v6.6` Empirical Results](#chord-v66-empirical-results-tesla-t4)), building on our unified **`Chord v6.5`** text campaign.

---

## Why Chord Exists

A standard Transformer relies on a single dense `O(N²)` softmax attention mechanism to handle three very different sequence-modeling jobs at once — and when extended to images or audio, dumps hundreds or thousands of fine media patches straight into the same quadratic attention stack:

1. **Read local grammar and syntax** over the last few dozen tokens.
2. **Track evolving semantic state** across paragraphs, documents, and interleaved media spans.
3. **Remember and retrieve exact names, facts, paraphrases, and fine visual patches** from thousands of tokens earlier.

Meanwhile, conventional stored-activation backpropagation saves every layer's intermediate activations in GPU memory (`O(L·B·N·d)` VRAM, though Transformers can trade extra recomputation for memory via gradient checkpointing). Combined with dense `O(d²)` projection weights, `2×` FP32 AdamW moment buffers, and `O(L·N·d)` inference KV caches, dense multimodal Transformers hit steep compute, parameter, and memory walls as sequence length `N`, resolution, and depth `L` scale.

**Chord v6.6** separates these responsibilities from first principles in **Arithmetic Tensor Geometry (ATG)** and formalizes the resulting mathematical models in Lean 4:

- **Split sequence memory into three specialized linear-in-`N` backbone channels** — a *document- & completed-event-masked local sliding window* for syntax, a *compressed associative matrix scratchpad with protected instruction heads* for evolving state across media spans, and a *typed pre-truncation suffix-backoff bookmark with frozen media erasure clock* for exact and fuzzy lexical recall.
- **Keep fine visual patches strictly outside the reversible rails (`FineEvidenceMemory`)** — only a fixed budget of `16` visual summary tokens traverses the `L`-layer backbone (`31` backbone tokens even at `1,024` image patches vs `1,039` in a fine-patch Transformer), while all high-resolution 2D image patches (`64–1,024+`) sit in an external memory bank queried at the terminal readout.
- **Add a Unified Certified Semantic Evidence Head (`SemanticEvidenceHeadV66`)** — strictly outside `invert()`, jointly indexing text rail states and external fine visual patches with `K_read` independent read heads, learned inverse temperature `τ` (preventing `1/√64` collapse), null/abstain gate, `SoftBall` value bounds, zero-init nonlinear terminal fusion, and **identical-weights Dense vs Certified Paged branch-and-bound retrieval** with a machine-verified Euclidean error certificate `‖y_paged − y_dense‖₂ ≤ min(2M, 2M · E_tail / Z_lb)`.
- **Run every layer on two bit-exact integer rails** so per-layer activations do not need to be saved across depth `L`: during backpropagation, Chord runs the backbone in reverse and recovers every layer's exact input with **0 bit flips** (`O(1)` boundary activation storage in depth `L`), even when `G` contains discontinuous Top-K Sparse MoE routing.
- **Replace dense `O(d²)` projections with `O(d^(3/2))` 3-factor Clos-Monarch layers trained with an ATG-native Clos-3 Polar Optimizer** — breaking the 2-factor Monarch rank-1 slice obstruction (`0`-residual individual square `T7` slice recovery), shrinking `Q/K/V/O` weights by **`4×` to `21.33×`**, and cutting persistent Clos-3 leg optimizer state by **`49.80%`** (`257/512` FP32 scalars per `16×16` block via fused CUDA cubic Newton-Schulz orthogonalization, AMP FP16 + `GradScaler` safe).

The long-term engineering goal of Chord is to make **frontier-scale multimodal and language model training affordable on consumer heterogeneous hardware** (for example the Llaminar dev box, `2× RTX 3090` + `4×` to `12× AMD MI50` on PEX PCIe switches + dual-socket Xeon NUMA RAM), using persistent [Llaminar](https://github.com/Llaminar)-style megakernels.

---

## Architecture at a Glance

### End-to-End `Chord v6.6` Multimodal & Semantic Pipeline

In plain English, an interleaved text-and-image sequence flows through Chord v6.6 along **three coordinated paths**:

1. **Dual-Resolution Multimodal Stem & Typed Suffix Planner (top/left):** Text tokens embed directly onto the backbone, while each image passes through a lightweight 2D vision stem that splits it into two outputs: `16` compact summary tokens spliced into the backbone stream, and `64–1,024+` high-resolution 2D patch features stored externally in `FineEvidenceMemory` (stamped with document, completed-event, modality, and normalized `(y, x)` coordinates). A parameter-free **pre-truncation typed 3-order suffix planner** computes the top-2 causal lexical `(slot, matchLen)` matches per document, skipping arbitrary interleaved media spans without ever evicting valid lexical matches.
2. **The Bit-Exact Reversible Backbone (center):** The stream (`text + 16 visual summaries`) is quantized onto a Q30 integer lattice (`2^30` scale) and packed into shared-residue rails `(u, v)`. Each block computes a **Sequential Single Shear** (`f = Q30(F(dequant(src), meta))`, `g = Q30(G(dequant(src + f)))`) with document- & completed-event-masked Window attention, protected Delta instruction heads (exact `(a = 1, β = 0)` identity hold over media spans), and frozen-clock lexical erasure (`log k = 0` on non-text tokens). During backpropagation, subtracting `f + g` in reverse recovers the exact initial 64-bit rails with **0 bit flips** (`O(1)` boundary storage in depth `L`).
3. **External Terminal Semantic + Lexical Readout (right — strictly outside `invert()`):** Chord dequantizes the terminal rail midpoint `H_L = norm_f((u_L + v_L) / (2 · 2^30))`, queries **`SemanticEvidenceHeadV66`** over BOTH `H_L` rail memory and external `FineEvidenceMemory` patches (in exact **Dense** mode during training or **Certified Paged** branch-and-bound mode at inference on 100% identical weights), fuses the retrieved evidence via a zero-initialized nonlinear MLP, and adds the deep lexical copy bonus on top of `W_head · H_fused`.

```mermaid
flowchart TB
    TXT["Text tokens (is_lex = true)"]
    IMG["Raw image(s) (64 - 1,024+ fine patches)"]

    subgraph STEM["Phase 5B-1 - Dual-Resolution Stem & Typed Planner"]
        VSTEM["2D Vision Stem: 16 summary tokens + FineEvidenceMemory (pos_yx, doc, event)"]
        P1["Pre-truncation typed 3-order suffix planner (per-doc, skips media spans)"]
        IMG --> VSTEM
        TXT --> P1
    end

    subgraph BACKBONE["Phase 0 - Bit-Exact Reversible Backbone (O(1) boundary storage in depth L)"]
        EMB["Interleave text + 16 visual summaries → Q30 quantize → checkedPackInitial (9/16 B)"]
        BLK["L SeqSingleShear blocks: Event-Masked Window + Protected Delta + Frozen-Clock Pointer"]
        REV["packedInvert: subtract f + g in reverse → 0 bit flips, zero layer cache"]
        EMB --> BLK
        BLK -. Identical saved metadata - zero routing tape .-> REV
    end

    subgraph READOUT["Phase 5 & 5B-2 - External Semantic + Lexical Terminal Readout (Outside invert)"]
        UNP["Unpack & dequantize → H_L = norm_f((u_L + v_L) / (2 * 2^30))"]
        SEM["SemanticEvidenceHeadV66 (Dense train / Certified Paged infer) + zero-init MLP fusion"]
        HEAD["Vocab head: W_head · H_fused"]
        COPY["Frozen-clock deep lexical copy bonus: B_66(H_L, plan)"]
        OUT["Final logits = W_head · H_fused + B_66(H_L, plan)"]
        UNP --> SEM --> HEAD --> OUT
        UNP --> COPY --> OUT
    end

    TXT --> EMB
    VSTEM -- "16 summary tokens" --> EMB
    VSTEM -- "FineEvidenceMemory (outside rails)" --> SEM
    P1 --> BLK
    P1 --> COPY
    BLK --> UNP

    classDef io fill:#1e293b,stroke:#64748b,color:#f8fafc,stroke-width:1.5px
    classDef plan fill:#1e3a5f,stroke:#60a5fa,color:#eff6ff,stroke-width:1.5px
    classDef rail fill:#14532d,stroke:#4ade80,color:#f0fdf4,stroke-width:1.5px
    classDef read fill:#4c1d95,stroke:#c084fc,color:#faf5ff,stroke-width:1.5px
    class TXT,IMG,OUT io
    class VSTEM,P1 plan
    class EMB,BLK,REV rail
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
3. **Checked FP16 Shared-Residue Packing (`9/16` Remaining Primal Bytes = `43.75%` Savings):** Every one of the `63,488` finite IEEE-754 binary16 encodings (`61,440` normals, `2,046` subnormals, and `2` signed zeros) multiplied by `2^30` is an **exact multiple of `64`** (`dq &&& 63 = 0`). Starting from equal initial low-6-bit residues (`r_u = r_v`), any sequence of FP16 updates leaves the shared residue `r` identically invariant (`u = 64·U + r`, `v = 64·V + r`). Chord packs `(U : int32, V : int32, r : uint8)` into **9 bytes per channel** instead of 16 (`9/16` remaining primal bytes = `43.75%` reduction; `19/60` remaining combined logical rail traffic with `SeqSingleShear` = `68.33%` reduction). At initialization (`checkedPackInitial`), Chord checks `r_u = r_v` and signed `int32` range on both initial quotients; at every update (`checkedUpdateRail`), it checks `dq &&& 63 = 0` and signed `int32` range on the updated quotient — **automatically widening losslessly to `int64`** if any check fails. *(Fused speculative packed Q30 kernels are implemented and live-verified on Tesla T4 in [cuda_chord_v65_megakernel_v3.py](benchmarks/v6_5_colab/cuda_chord_v65_megakernel_v3.py) with `0` fallbacks and `[0, 0]` bit-exact inversion.)*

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
| [`reverseNetwork_comp_forwardNetwork`](Chord/ReversibleBarrier.lean#L69), [`replay_cost`](Chord/ReversibleBarrier.lean#L95), [`boundary_floor`](Chord/ReversibleBarrier.lean#L107), [`checkpoint_floor`](Chord/ReversibleBarrier.lean#L140) | Arbitrary-depth Sparse MoE shear bijection (zero routing tape), `2t` lossless boundary floor (for independent buffers over a common alphabet), and Cauchy-Schwarz checkpoint pebbling lower bound. |
| [`bitvec64_lattice_exact_bijection`](Chord/ModularLatticeRails.lean#L135), [`bitvec64_wraparound_zero_bit_flips`](Chord/ModularLatticeRails.lean#L148), [`bitvec64_anchored_exact_bijection`](Chord/ModularLatticeRails.lean#L204), [`ab_zero_hc_bijective`](Chord/ModularLatticeRails.lean#L277) | Exact `0`-bit-flip `BitVec 64` bijection across wraparound, `O(1)` ResFormer `V_0` anchor replay, and general `AB = 0` dynamic Hyper-Connections. |
| [`seqShearForward_bijective`](Chord/ArchitectureV64.lean#L175), [`seqShear_L2_direct_composition`](Chord/ArchitectureV64.lean#L209), [`seqShear_halves_rail_traffic`](Chord/ArchitectureV64.lean#L229), [`path_separation_L6_exact`](Chord/ArchitectureV64.lean#L296), [`shared_residue_invariant_exact`](Chord/ArchitectureV64.lean#L408), [`fp16_packed_and_seqShear_traffic_bounds`](Chord/ArchitectureV64.lean#L440) | `SeqSingleShear` bijectivity on `BitVec 64`/`32` (even when `x + F(x) = 0`), direct `L = 2` composition, `-50%` logical rail traffic (`120d -> 60d`), `L = 6` path count `2,017` vs `609`, inductive shared-residue invariance, and exact `9/16` primal / `19/60` combined remaining byte ratios. |
| [`fp16_decode_q30_multiple64`](Chord/PipelineDynamicsV65.lean#L1363), [`checkedPackInitial_exact`](Chord/PipelineDynamicsV65.lean#L1567), [`checkedPackedUpdate_commutes_unpacked`](Chord/PipelineDynamicsV65.lean#L1604), [`packedAdvance_eq_wideAdvance`](Chord/PipelineDynamicsV65.lean#L1676), [`v65_invert_advance`](Chord/PipelineDynamicsV65.lean#L1722), [`v65_advance_invert`](Chord/PipelineDynamicsV65.lean#L1738) | Every finite binary16 encoding scales to `64·m` in Q30; checked initial packing and checked updates commute identically with 64-bit unpacked arithmetic (including automatic `.wide` fallback); two-sided unpacked `0`-bit-flip reversal under saved `suffixBackoffSpec` plans (widening tag may persist). |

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
| [`clos3_amgm`](Chord/ClosMonarch.lean#L94), [`clos3_beats_dense_iff`](Chord/ClosMonarch.lean#L106), [`clos3_compression_witnesses`](Chord/ClosMonarch.lean#L120), [`mon2_T7_obstruction`](Chord/ClosMonarch.lean#L158), [`clos3_T7_exact_recovery`](Chord/ClosMonarch.lean#L184), [`hmon2_T7_exact_recovery`](Chord/ClosMonarch.lean#L204) | `Ω(d^(3/2))` AM-GM lower bound (attained as `O(d^(3/2))` by balanced factors), dense crossover ratios (`4×`, `16/3×`, `64/3×`), 2-factor rank-1 `T7` obstruction (`dist² ≥ 1`), and `0`-residual individual square `T7` slice recovery for `Clos3` and `HMon2` (with nonzero fixed Hadamard row). |
| [`balanced_leg_product`](Chord/ClosMonarch.lean#L225), [`unbalanced_vs_balanced_sensitivity`](Chord/ClosMonarch.lean#L234), [`exact_k_factor_weight_decay`](Chord/ClosMonarch.lean#L247), [`clos3_unfused_ai`](Chord/V63ResourceBounds.lean#L137), [`clos3_fused_ai`](Chord/V63ResourceBounds.lean#L146), [`monarch_optimum`](Chord/ActiveComputeAndMoE.lean#L82) | Balanced `g^(1/k)` initialization & equal leg sensitivity, exact `k`-factor decoupled weight decay, and exact `3×` SRAM-fused vs unfused roofline arithmetic intensity boost. |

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
| [`windowDenom_pos`](Chord/WindowAndPointer.lean#L97), [`window_outside_zero`](Chord/WindowAndPointer.lean#L129), [`stacked_window_horizon`](Chord/WindowAndPointer.lean#L235), [`stacked_window_horizon_L4_W16`](Chord/WindowAndPointer.lean#L251), [`stacked_window_horizon_L6_W24`](Chord/WindowAndPointer.lean#L258) | Strictly positive real denominator, exact `0` outside-window sensitivity, and exact causal dependency upper bound `≤ L·(W − 1)` (`60` / `138`). |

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
| [`householder_normSq_exact`](Chord/HouseholderDelta.lean#L72), [`householder_contraction`](Chord/HouseholderDelta.lean#L92), [`householder_eigenvalue_separation`](Chord/HouseholderDelta.lean#L112), [`householder_delta_energy_step`](Chord/HouseholderDelta.lean#L166), [`resonance_witnesses_and_safe_cap`](Chord/HouseholderDelta.lean#L265), [`resonance_unbounded`](Chord/HouseholderDelta.lean#L280) | Pythagorean contraction on `[0, 2]` (unit keys), strictly negative-eigenvalue signed contraction on `(1, 2]` for `a > 0`, SOS Frobenius energy bound, joint `(a → 1, β → 2)` unbounded resonance (`Z* = 4000` witness), and unconditional `Z* < 3` cap at `β ≤ 3/2`. |
| [`softBall_normSq_lt`](Chord/HouseholderDelta.lean#L347), [`chunkwise_state_unroll`](Chord/HouseholderDelta.lean#L408), [`wy_triangular_system_exact`](Chord/HouseholderDelta.lean#L450), [`block_doubling_schur_inverse`](Chord/HouseholderDelta.lean#L497) | Direction-preserving `‖softBall R v‖² < R²`, exact zero-division WY triangular equivalence (valid at `a_t = 0`), and two-sided Block-Doubling Schur inverse. |
| [`delta_gate_calibration`](Chord/ArchitectureV63.lean#L45), [`chordV63_delta_certified`](Chord/ArchitectureV63.lean#L122), [`conj3_trigram_sign_cancellation`](Chord/ArchitectureV64.lean#L472), [`silu_positive_orthant_bias`](Chord/ArchitectureV64.lean#L482), [`cappedGateRank_le_sqrt`](Chord/ArchitectureV64.lean#L512), [`cappedGateRank_scale_witnesses`](Chord/ArchitectureV64.lean#L529) | Sigmoid/logit calibration identity (`1:1` RMS init target), uniform state certification, trigram cross-sign cancellation vs `SiLU` crowding, and `O(√d)` gate-rank cap (`4×` cut at `d = 4096`). |
| [`conjConv4_causal`](Chord/PipelineDynamicsV65.lean#L1009), [`conjConv4_lag0_can_encode_previous`](Chord/PipelineDynamicsV65.lean#L1024), [`delta_prewrite_read_unroll`](Chord/PipelineDynamicsV65.lean#L1071), [`delta_integrated_conjConv4_separation`](Chord/PipelineDynamicsV65.lean#L1135), [`delta_lagged_recovery_error_bound`](Chord/PipelineDynamicsV65.lean#L1265), [`delta_lagged_can_hurt_same_position`](Chord/PipelineDynamicsV65.lean#L1311) | Width-4 causality, lag-0 shift capability, exact multi-step unroll, Python-faithful integrated witness (`‖r65 − v_1‖² = 0 < 181/150 = ‖r64 − v_1‖²`), coordinatewise recovery bound, and honest same-position counterexample. |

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
| [`insertTop2_correct`](Chord/SuffixPointerV65.lean#L463), [`suffixBackoffMerge_eq_spec`](Chord/SuffixPointerV65.lean#L658), [`suffixBackoffSpec_causal`](Chord/SuffixPointerV65.lean#L531), [`v65_general_fuzzy_dominance`](Chord/SuffixPointerV65.lean#L752), [`v65_preserves_mqar_unigram`](Chord/SuffixPointerV65.lean#L797) | **Universal** Rank-1 & Rank-2 equality `suffixBackoffMerge = suffixBackoffSpec` across all sequences, strict causality, latest-trigram Rank-1 dominance, and unique-key MQAR preservation. |
| [`packedSuffixKey_bitvec_exact`](Chord/SuffixPointerV65.lean#L942), [`orderTop2_eq_offset3`](Chord/SuffixPointerV65.lean#L1226), [`exists_sortedKeyOrder`](Chord/SuffixPointerV65.lean#L1331), [`gpuSuffixPlan_eq_spec`](Chord/SuffixPointerV65.lean#L1362) | Nonnegative 62-bit `BitVec 64` key packing, per-order offset-3 extraction, non-vacuity of `SortedKeyOrder` via `Tuple.sort`, and exact bounded GPU planner equivalence given signed-key `argsort` semantics (`N < 2^20, V ≤ 16,383`). |
| [`v64_unigram_evicts_after_two_collisions`](Chord/SuffixPointerV65.lean#L1433), [`clippedEraseWeight_reset_bound`](Chord/SuffixPointerV65.lean#L1472), [`v64_clipped_erasure_counterexample`](Chord/SuffixPointerV65.lean#L1506), [`v64_readGate_candidate_substitution_invariant`](Chord/SuffixPointerV65.lean#L1613), [`v64_selector_shift_invariant`](Chord/SuffixPointerV65.lean#L1635) | Universal 2-collision `v6.4` eviction, clipped erasure bound (for reset `r ∈ (s, t]` with `k_r ≤ ε`) + routed `10^-8` counterexample to ideal unclipped `< ε`, candidate-blind outer gate, and shift-invariant 2-slot selector. |
| [`v65_maskedNull_cases`](Chord/SuffixPointerV65.lean#L1765), [`v65_copy_mass_strictly_increases`](Chord/SuffixPointerV65.lean#L1799), [`v65_singleton_accepts_rejects`](Chord/SuffixPointerV65.lean#L1837), [`v65_clipped_erasure_bound`](Chord/SuffixPointerV65.lean#L1907) | Exact `0/1/2`-slot masked null softmax (`B : Fin 3 → Fin 2 → ℝ`), strict copy-mass increase under positive shift, exact iff singleton acceptance/rejection thresholds, and clipped erasure attenuation. |
| [`v65_positive_base_margin_separation`](Chord/SuffixPointerV65.lean#L2033), [`v65_fuzzy_episode_recovers_target`](Chord/SuffixPointerV65.lean#L2056), [`v64_v65_eviction_forward_separation`](Chord/SuffixPointerV65.lean#L2074), [`v64_v65_same_candidates_separation`](Chord/SuffixPointerV65.lean#L2229), [`v64_v65_same_candidates_witness`](Chord/SuffixPointerV65.lean#L2316), [`v65_defeated_counterexamples`](Chord/SuffixPointerV65.lean#L2417), [`v65_pointer_param_delta`](Chord/SuffixPointerV65.lean#L2676) | Effective-state `ImplementationDerived` (distinct `E0`-derived `keep64` & `H`-derived `keep65`, finite `k = 0.9`) eviction & controlled same-candidate argmax separation witnesses (`a_3 − a_7 > log(E_7 / E_3)`), defeat counterexamples, and exact `+272` MAD / `+548` prose parameter delta over `v6.4`. |

---

### Phase 5 — Deep Terminal Readout (Outside `invert()`) & Clipped Gradient Routing

#### The Idea
In **`Chord`**, we place the contextual vocabulary readout on **`H_L = norm_f((u_L + v_L) / (2 · 2^30))` strictly outside `packedInvert()`**:

- **Zero impact on bit-exact reversibility:** `v65RunAndRead` runs `checkedPackInitial -> packedAdvance`, returns both the preserved terminal `PackedRailState` and the observable `forward65` logits, and proves `packedInvert` recovers `(u_0, v_0)` identically with zero readout inputs.
- **Exact clipped gradient routing (routed matching singleton, interior AND saturated):** We differentiate the **actual clipped `v65DeepBonus`** directly with respect to query state `H_t` (`v65DeepBonusAtQuery`) — proving exact `HasFDerivAt` for a routed matching singleton on the strict interior (`10^-6 < k_t(h)` and `-30 < logPrefixPrev + log k_t(h)`), on **both** saturated retention branches (`k_t(h) < 10^-6` and log-sum `< -30`, where the `w_k` derivative vanishes while the read-channel term `(γ·E_sat·π_1·(1 − π_1)) • dotCLM w_r` remains), and on a concrete `V = 2` cross-entropy pullback witness proving `fderiv(ceLoss) ≠ 0` even at `W_head = 0`.
- **Honest scope (no overclaiming):** We also explicitly prove that finite-vocabulary CE residual shrinkage `(1 − p_y) / (1 + p_y(e^a − 1)) < 1 − p_y` (for a positive target-only bonus and `V > 1`) holds **symmetrically for both `v6.4` and `v6.5`**, formalize the `k_t = 10^-8` clipped-vs-smooth derivative divergence, cover all 0/1/2-slot current-query zero-gradient boundary cases, and exhibit a concrete witness where even at `w_r = w_k = 0`, a preceding contextual state `H_0` still receives nonzero derivative `1/8` via outside-suffix agreement `ρ_{3,2}`.

| Machine-Verified Lean 4 Theorem | What It Proves |
|---|---|
| [`ce_target_bonus_residual`](Chord/PipelineDynamicsV65.lean#L137), [`v64_copyBoost_fderiv_terminal_zero`](Chord/PipelineDynamicsV65.lean#L224) | Symmetric finite-vocab CE residual shrinkage (for positive target-only bonus, `V > 1`).|
| [`v65_deepBonus_actual_fderiv_interior`](Chord/PipelineDynamicsV65.lean#L479), [`v65_deepBonus_actual_fderiv_keep_saturated`](Chord/PipelineDynamicsV65.lean#L521), [`v65_deepBonus_actual_fderiv_logsum_saturated`](Chord/PipelineDynamicsV65.lean#L560), [`v65_deepBonus_saturated_keep_diverges_from_smooth`](Chord/PipelineDynamicsV65.lean#L606) | Exact `HasFDerivAt` of the **actual clipped `v65DeepBonusAtQuery`** for a routed matching singleton on strict interior and both saturated branches (`10^-6`, `-30`; kinks excluded), plus the `k_t = 10^-8` clipped (`0`) vs smooth (`≠ 0`) counterexample. |
| [`v65_deepBonus_actual_zero_cases`](Chord/PipelineDynamicsV65.lean#L674), [`v65_deepBonus_preceding_context_nonzero_deriv`](Chord/PipelineDynamicsV65.lean#L755), [`combinedCE_backbone_chain_rule`](Chord/PipelineDynamicsV65.lean#L849), [`combinedCE_nonzero_copy_pullback_witness`](Chord/PipelineDynamicsV65.lean#L866) | All-plan (0/1/2-slot) current-query zero-gradient cases (empty, non-match, `γ = 0`, `w_r = w_k = 0`), concrete `1/8` preceding-context derivative witness via `ρ_{3,2}`, exact CE chain rule, and concrete `V = 2` nonzero CE copy-pullback witness at `W_head = 0`. |
| [`v65_run_and_read_reversible`](Chord/PipelineDynamicsV65.lean#L1809) | End-to-end integrated theorem: `checkedPackInitial -> packedAdvance -> v65TerminalReadout` produces `ImplementationDerived` `forward65` logits while `packedInvert` recovers `(u_0, v_0)` identically with zero readout inputs. |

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
| [`visibleDenseZ_ge_null`](Chord/SemanticPagingV66.lean#L225), [`unit_norm_sqrt64_collapse_v66`](Chord/SemanticPagingV66.lean#L295), [`learned_inv_temp_concentration_with_null`](Chord/SemanticPagingV66.lean#L367) | Strictly positive null-augmented semantic denominator, `1/√64` collapse obstruction on unit keys, and sharp `≥ 9/10` concentration via learned `τ` with null gate. |
| [`page_score_in_interval`](Chord/SemanticPagingV66.lean#L512), [`page_weighted_jensen_exp`](Chord/SemanticPagingV66.lean#L586), [`paged_euclidean_error_cert`](Chord/SemanticPagingV66.lean#L864), [`informative_certificate_lt`](Chord/SemanticPagingV66.lean#L1005), [`concretePagedRetrieval_cert`](Chord/SemanticPagingV66.lean#L1462) | Soundness of joint box+ball page score bounds, weighted Jensen `Z_lb`, universal Euclidean error certificate `‖y_paged − y_dense‖₂ ≤ min(2M, 2M · E_tail / Z_lb)`, and deterministic top-page concrete specialization. |
| [`terminalFusedLogits_zero_fusion`](Chord/SemanticPagingV66.lean#L2048), [`multi_read_nonlinear_separation_witness`](Chord/SemanticPagingV66.lean#L2131), [`strong_missed_grounding_separation_witness`](Chord/SemanticPagingV66.lean#L1652) | Exact `v6.5` equivalence at Step 0 zero-init fusion, multi-read nonlinear expressivity separation, and concrete missed-grounding separation witness. |
| [`docMaskedWindow_local`](Chord/MultimodalAndSemanticV66.lean#L253), [`deltaRun_protected_span_exact`](Chord/MultimodalAndSemanticV66.lean#L462), [`unprotected_delta_decay_trajectory_witness`](Chord/MultimodalAndSemanticV66.lean#L1122), [`typedGpuSuffixPlan_eq_spec`](Chord/MultimodalAndSemanticV66.lean#L1477), [`frozen_lex_clock_over_media_span`](Chord/MultimodalAndSemanticV66.lean#L2307) | Exact completed-event & document locality, protected Delta identity holds over arbitrary media spans vs unprotected decay witness, pre-truncation typed GPU suffix planner exactness, and frozen lexical erasure clock over media spans. |
| [`v66_full_prepared_multimodal_causal_and_reversible`](Chord/MultimodalAndSemanticV66.lean#L5368), [`v66_checked_prepared_multimodal_refinement`](Chord/MultimodalAndSemanticV66.lean#L6310) | End-to-end causality and `[0, 0]` bit-exact `BitVec 64` reversibility of the full multi-head multimodal `Chord v6.6` stack + checked int64 no-wraparound refinement. |
| [`nsCubicScalar_iter_invariant`](Chord/MultimodalAndSemanticV66.lean#L6589), [`nsCubicMat_frobNorm_iter_contractive`](Chord/MultimodalAndSemanticV66.lean#L6853), [`clos3_polar_block_update_and_composition`](Chord/MultimodalAndSemanticV66.lean#L7046), [`clos3_polar_persistent_leg_savings`](Chord/MultimodalAndSemanticV66.lean#L7135) | Cubic Newton-Schulz `[0, 1]` singular-value monotonicity, Frobenius-normalized matrix contraction, 3-stage Clos-3 block update Lipschitz composition, and exact `257/512` (`49.8046875%`) persistent leg-moment byte savings. |
| [`visibleDenseRetrieval_permits_invariant`](Chord/OptimizationAndPagingBoundsV66.lean#L132), [`page_centroid_unique_minimizer`](Chord/OptimizationAndPagingBoundsV66.lean#L218), [`page_weighted_jensen_exp_approx`](Chord/OptimizationAndPagingBoundsV66.lean#L284), [`sharpTailFactor_lt_one_iff_lt_log_one_add_sqrt_two`](Chord/OptimizationAndPagingBoundsV66.lean#L350), [`paged_cert_strictly_informative_sharp`](Chord/OptimizationAndPagingBoundsV66.lean#L485), [`paged_zero_radius_exact`](Chord/OptimizationAndPagingBoundsV66.lean#L544) | Exact dense invariance under key-space page clustering, unique centroid variance minimizer, FP32 centroid-rounding-safe Jensen bound, sharp `arcsinh(1) = log(1 + √2) ≈ 0.8814` informative-certificate threshold (`+83%` wider radius), and exact zero-radius dense/paged equality. |
| [`nsCubicMat_frobSq_le_dim`](Chord/OptimizationAndPagingBoundsV66.lean#L622), [`polarQuadBound_unique_minimizer`](Chord/OptimizationAndPagingBoundsV66.lean#L680), [`polar_constant_step_quadratic_overshoot_witness`](Chord/OptimizationAndPagingBoundsV66.lean#L724), [`polarStepScale_saturated_descent`](Chord/OptimizationAndPagingBoundsV66.lean#L773), [`rmsTrustPolar_saturated_trajectory`](Chord/OptimizationAndPagingBoundsV66.lean#L840), [`clos3_rmsTrust_three_stage_bound`](Chord/OptimizationAndPagingBoundsV66.lean#L887) | Cubic NS Frobenius energy bound `≤ k`, quadratic smoothness optimal step & saturation overshoot witness, implementation-faithful RMS-trust `polarStepScale` conditional descent, exact-real exponential upper envelope, and 3-stage Clos-3 matrix operator contraction. |

---

### Phase 6 — Scale-Up & Systems Co-Design: Reversible Sparse MoE, `v5-Opt`, & Consumer Rigs

Because the `G`-branch in every reversible block requires only deterministic forward evaluation (never invertibility), Chord houses **Sparse Top-K MoE experts** directly inside `G(t)` while keeping live boundary activation storage **`O(1)` in depth `L`** (`2.0t` barrier, zero per-layer expert routing tape). Paired with the **geometry-aware `v5-Opt` optimizer** (shared per-path second moments saving `63/128 = 49.22%` of Monarch leg state at `d = 8192` + lazy event-clock updates on idle experts) and **Chunked Hybrid Vocabulary Banks** (respecting the ATG low-rank barrier `rank(U·P) ≤ r < d`), Chord's compute, PCIe uplink, and host-RAM residency limits are formalized for heterogeneous consumer rigs (e.g. the Llaminar `2× RTX 3090 + 4×–12× MI50 + dual Xeon NUMA` dev box).

| Machine-Verified Lean 4 Theorem | What It Proves |
|---|---|
| [`direct_work_floor`](Chord/ActiveComputeAndMoE.lean#L30), [`saving_8192`](Chord/ActiveComputeAndMoE.lean#L155), [`lazy_prefix_clock`](Chord/ActiveComputeAndMoE.lean#L174), [`momentum_separation`](Chord/ActiveComputeAndMoE.lean#L195) | Bilinear active-compute floors (`6 P_act N` / `8 P_act N`), exact `63/128` (`49.22%`) `v5-Opt` state saving at `d = 8192`, exact lazy event-clock updates, and dense-momentum divergence witness. |
| [`residency_iff`](Chord/HeterogeneousRigBounds.lean#L54), [`uplink_floor`](Chord/HeterogeneousRigBounds.lean#L111), [`overlap_iff`](Chord/HeterogeneousRigBounds.lean#L143), [`same_island`](Chord/HeterogeneousRigBounds.lean#L174) | Exact VRAM/RAM residency, PCIe uplink floor `2·φ·M·K·d·b / B_up`, modeled compute-communication overlap threshold, and same-island drift elimination. |
| [`factor_barrier`](Chord/RecallVocabAndDyadic.lean#L117), [`filled_full_rank`](Chord/RecallVocabAndDyadic.lean#L186), [`v63_flops_linear_in_N`](Chord/V63ResourceBounds.lean#L58), [`v63_t4_prose_flop_witness`](Chord/V63ResourceBounds.lean#L94), [`v63_frontier_32k_flop_witness`](Chord/V63ResourceBounds.lean#L110), [`v63_t4_vram_floor_witness`](Chord/V63ResourceBounds.lean#L229) | ATG vocabulary low-rank barrier vs constructive full-rank Hybrid Bank; `Chord v6.3` `O(B·N)` FLOP ledger (`> 2.6×` without replay / `> 2.1×` with `8P` replay at `d=256, N=512`; `> 15×` with `8P` replay at `d=4096, N=32K, V=32,768` — noting `V=32,768` exceeds `v6.5`'s current 14-bit `V ≤ 16,383` planner bound); and conditional modeled `264.6 MB` (`< 265 MB`) T4 reversible VRAM total. |

---

## Theoretical Advantages Over Traditional Dense Transformers

| Dimension | Traditional Dense Transformer (Baseline) | Chord (Modeled & Proven Properties) | Formal & Empirical Backing |
|---|---|---|---|
| **Sequence Compute** | `O(N²·d + N·d²)` quadratic attention + dense projections | **Linear-in-`N` backbone `O(N·(d^(3/2) + W·d + d·d_h))`** + one 3-order planner invocation (3 integer sorts: `O(N)` fixed-width radix model / `O(N log N)` comparison sort) | [`v63_flops_linear_in_N`](Chord/V63ResourceBounds.lean#L58): `v6.3` FLOP ledger gives `> 2.6×` (`6P`) / `> 2.1×` (`8P` replay) fewer FLOPs at `d=256, N=512`, and `> 15×` (`8P`) at `d=4096, N=32K, V=32,768` |
| **Training Activation VRAM** | Conventional stored activations `O(L·B·N·d)` (reducible via checkpointing at `O(L)` replay tradeoff) | **`O(1)` boundary storage in depth `L`** (`2t` bit-exact modular-lattice rails + `9/16` remaining FP16 packed primal bytes = `43.75%` reduction) | [`boundary_floor`](Chord/ReversibleBarrier.lean#L107), [`checkedPackInitial_exact`](Chord/PipelineDynamicsV65.lean#L1567), [`v65_run_and_read_reversible`](Chord/PipelineDynamicsV65.lean#L1809); `6.25×` T4 VRAM cut measured on `v6.1`, `264.6 MB` modeled T4 total |
| **Decode Bandwidth & Inference State** | Streams full `O(L·N·d)` K+V cache from HBM on **every** generated token (`O(N)` bandwidth/token) | **Fixed `O(L·(d·d_h + W·d))` Window+Delta decode traffic** + `O(1)` random gather of at most 2 pointer slots (`O(1)` total state in `NoPtr`; single `X` tape + online suffix index when pointer is active — indexing cost is an engineering assumption) | [`householder_delta_energy_step`](Chord/HouseholderDelta.lean#L166), [`stacked_window_horizon`](Chord/WindowAndPointer.lean#L235), [`gpuSuffixPlan_eq_spec`](Chord/SuffixPointerV65.lean#L1362) |
| **Projection Parameters** | `O(d²)` dense `Q/K/V/O` and FFN matrices | **`O(d^(3/2))` 3-factor Clos-Monarch** (`0`-residual individual square `T7` slice recovery; `3×` higher modeled SRAM-fused AI) | [`clos3_compression_witnesses`](Chord/ClosMonarch.lean#L120), [`clos3_T7_exact_recovery`](Chord/ClosMonarch.lean#L184), [`clos3_fused_ai`](Chord/V63ResourceBounds.lean#L146): **`4×` / `5.33×` / `21.33×`** smaller at `d = 128 / 256 / 4096` |
| **Exact & Fuzzy Long-Range Recall** | Full KV attention excels inside training length, degrades beyond RoPE horizon (`+35.7%` PPL on `512 -> 1024`) | **3-order suffix-backoff (`m ∈ {1,2,3}`, `N < 2^20`, `V ≤ 16,383`)** + masked-null contextual scoring + clipped erasure | [`suffixBackoffMerge_eq_spec`](Chord/SuffixPointerV65.lean#L658), [`v64_v65_eviction_forward_separation`](Chord/SuffixPointerV65.lean#L2074), [`v64_v65_same_candidates_separation`](Chord/SuffixPointerV65.lean#L2229); `v6.4` improved `-0.19` PPL on `512 -> 1024` (`9.283 -> 9.095`) |
| **Multimodal Resolution & Recall** | Injects all `P` fine visual patches directly into `O((N+P)²)` layers (`1,039` tokens for one `128×128` image) | **Decoupled dual-resolution (`16` summary tokens in rails + external `FineEvidenceMemory`)** + protected Delta heads + frozen media clock + unified semantic head | [`v66_full_prepared_multimodal_causal_and_reversible`](Chord/MultimodalAndSemanticV66.lean#L5368), [`paged_euclidean_error_cert`](Chord/SemanticPagingV66.lean#L864): **`100%` cross-image retention up to `1,024` patches** (`51.5×` fewer FLOPs than `StdDenseMM_Fine`) & **`+7.0 pts` on HuggingFace ScienceQA** (`2.81×` fewer FLOPs) |
| **Optimizer Leg State** | `2×` FP32 moments per weight (`512` scalars per `16×16` block in AdamW) | **Clos-3 Polar (`257` FP32 scalars per `16×16` leg block = `49.80%` reduction)** via fused warp Newton-Schulz | [`clos3_polar_persistent_leg_savings`](Chord/MultimodalAndSemanticV66.lean#L7135): `49.8046875%` exact Clos-3 leg savings (`30.8%` total opt-state cut on `ChordV66` text model; `4.83×` smaller than `StdDenseMM_Text`) |
| **Sparse MoE Reversibility** | Conventional backprop stores per-layer activations / routing tapes | **Zero routing tape** — deterministic `G(t)` replay reconstructs exact integer rails even with Top-K MoE | [`reverseNetwork_comp_forwardNetwork`](Chord/ReversibleBarrier.lean#L69), [`v65_invert_advance`](Chord/PipelineDynamicsV65.lean#L1722) |

### Honest Scope & Proven Limitations
Our Lean suite and live T4 benchmarks explicitly certify where the mathematical model can fail and where engineering gaps remain:

- **Megakernel V3 (`v6.5` Text) vs Megakernel V4.1 (`v6.6` Multimodal + Semantic) Wall-Clock Speed:** On pure text (`N ≤ 1024`), `Chord v6.5` **Megakernel V3** ([cuda_chord_v65_megakernel_v3.py](benchmarks/v6_5_colab/cuda_chord_v65_megakernel_v3.py)) beats `StdDense` in wall-clock time on Tesla T4 (`228.8 ms` vs `233.0 ms` at `N = 512`, `234.5 ms` vs `352.9 ms` = **`1.50×` faster** at `N = 1024`, `3.55×–4.50×` less VRAM). In `Chord v6.6`, **Megakernel V4.1** ([cuda_chord_v66_megakernel_v4.py](benchmarks/v6_6_colab/cuda_chord_v66_megakernel_v4.py) + [cuda_chord_v66_semantic_v41.py](benchmarks/v6_6_colab/cuda_chord_v66_semantic_v41.py)) fuses `SemanticEvidenceHeadV66` into 0-spill WMMA Tensor Core Flash CUDA kernels and adds an opt-in `fast_train=True` mode that cuts multimodal step time by **`1.25×–1.64×`** over strict mode (`96.0 ms` vs `157.7 ms` at `N = 512`; `330.5 ms` / `449.5 MB` vs `StdDenseMM` `252.6 ms` / `1,698.9 MB` at `N = 8192` — reaching `0.764×` of FlashAttention SDPA throughput at **`3.78×` less VRAM**, `0` skips, `0` reversible fallbacks). Closing the remaining `~1.3×` wall-clock gap on `N = 8192` and `~2.5×` on shorter contexts requires fusing the remaining Python-side backbone glue and migrating the quadratic `O(P²)` vision stem to linear-in-`P` `ChordVision` (v6.7).
- **Certified Paged Retrieval Crossover, Key Clustering, & Vision Grounding:** Fusing `retrieve_paged` into an 8-warp 0-spill CUDA kernel ([cuda_chord_v66_semantic_v41.py](benchmarks/v6_6_colab/cuda_chord_v66_semantic_v41.py)) **crosses over WMMA FlashDense at `N = 1024` for single-query decode (`Q = 1`) and achieves `2.02×–3.11×` speedup at `N = 4096..16384`** (`100%` certificate validity across all `12` `(Q, N)` slices), while batched `Q = 16` paged retrieval still trails FlashDense (`0.23×–0.56×`). Zero-bleed cluster-aligned spherical k-means (`0.0` causal/document leakage verified on live T4) shrinks page radius `1.054 → 0.135` and **tightens the certified error bound `5.52×` (`16.000 → 2.899`)** inside the Lean `< arcsinh(1)` regime, while high-variance isotropic keys (`R_ball = 0.683`) still saturate at `2M = 16.0` — motivating Geometry-Aware Training (`L_compact`) in v6.7. On converged scratch vision grounding (`C1a` Swapped-Chart 1,600 steps), `ChordV66` (`21.58%`, `swap_both 0.0%`, `93.0 MFLOPs`) still trails `StdDenseMM_Fine` (`39.55%`, `swap_both 17.09%`, `2,057.9 MFLOPs` = `22.1×` FLOPs) while tying `StdDenseMM_Fine` on real HF `uoft-cs/cifar10` `2×2` Mosaic (`18.67%` in `308.4 s` vs `18.98%` in `328.4 s` at `15.0×` fewer FLOPs & `3.08×` less VRAM).
- **Clos-3 Polar Calibration & Static Trust Floor Trade-Off:** On real-horizon `TinyStories` (`1,500` steps = `12.3M` tok, `N = 512`), raising `polar_lr_scale` to `1.0` (`floor = 0.0`) delivers **`1.0462 bpb` (`2.07 PPL`)**, beating *both* `ChordV66_AdamW` (`1.0883 bpb`) and `3.2×`-larger `StdDenseMM_Text` (`1.1070 bpb`), and crushes `ChordV66_AdamW` on `MQAR` (`97.25%` / `96.94%` vs `65.32%`). Conversely, a static absolute RMS floor (`5e-5`) helped small-dataset `ScienceQA` at `s = 1.0` (`37.10%` vs `33.60%`, confirming the Lean saturation-overshoot theorem) but damped sparse-supervision `MQAR` (`65.54%`) — showing that trust floors should be scale-relative or per-atom guarded rather than a single global constant.
- **Proven `v6.5` Pointer Defeat Modes ([`v65_defeated_counterexamples`](Chord/SuffixPointerV65.lean#L2417)):** `v6.5`/`v6.6` lexical routing is not infallible — a newer conflicting 3-gram `(A, B, C) ↦ 12` wins Rank-1 and defeats `(A, B, C) ↦ 10`; aggressive retention resets (`k_4 = 1/1000`) can defeat a positive raw score margin; and on `controlledScoringEpisode` at `t = 10` (`0 ≤ γ_65`), any strict adverse base-logit margin `> γ_65` overrides the copy bonus.
- **Gradient, Alignment, & Model Boundaries:** Finite-vocab CE residual shrinkage applies symmetrically to `v6.4` and `v6.5`/`v6.6` ([`ce_target_bonus_residual`](Chord/PipelineDynamicsV65.lean#L137)); saturated retention zeroes the current-query `w_k` derivative; lag-1 Delta keys can hurt same-position recall ([`delta_lagged_can_hurt_same_position`](Chord/PipelineDynamicsV65.lean#L1311)); the 14-bit suffix planner requires `V ≤ 16,383` and `N < 2^20`; and Lean certifies mathematical models over effective states (Q30 STE backward dynamics, CUDA determinism, actual PCIe overlap, and training convergence remain empirical).

---

## Complete Machine-Verified Lean 4 Proof Atlas

All **18 modules**, **610 public named theorems**, and **3,008 declarations** are verified by [scripts/Audit.lean](scripts/Audit.lean) at `trustLevel = 0` with axioms restricted strictly to `{propext, Classical.choice, Quot.sound}` and zero `sorry`, `admit`, `unsafe`, `native_decide`, or linter overrides. See [docs/formal_proofs.md](docs/formal_proofs.md) for the grouped overview of principal theorems, scope limits, and counterexamples.

| Module | Theorems | Phase & Principal Proven Results |
|---|---:|---|
| [Chord/Prelude.lean](Chord/Prelude.lean) | `1` | Information-theoretic lossless slot lower bound (`n ≤ m`). |
| [Chord/ReversibleBarrier.lean](Chord/ReversibleBarrier.lean) | `18` | Phase 0/6: Arbitrary-depth Sparse MoE shear bijection, `2t` boundary floor, residual collision counterexample, Cauchy-Schwarz checkpoint pebbling barrier, `2^(-1074)` dyadic telescoping certificate. |
| [Chord/ActiveComputeAndMoE.lean](Chord/ActiveComputeAndMoE.lean) | `20` | Phase 1/6: `6 P_act N` / `8 P_act N` work floors, sharp AM-GM Monarch optimality, `v5-Opt` `63/128` (`49.22%`) state saving at `d = 8192`, lazy event-clock equivalence, dense-momentum divergence witness. |
| [Chord/HeterogeneousRigBounds.lean](Chord/HeterogeneousRigBounds.lean) | `10` | Phase 6: Residency characterization, `4× MI50 + 2× 3090 + 2× CPU` separation, PCIe uplink floor, modeled overlap threshold, same-island drift elimination. |
| [Chord/RecallVocabAndDyadic.lean](Chord/RecallVocabAndDyadic.lean) | `21` | Phase 6: Associative-recall capacity floors, inductive `S = 1` causal index, ATG vocabulary low-rank barrier vs constructive full-rank Hybrid Bank, 21-term `2·atanh(1/3)` rational bit-deficit bound, `sweep_rank64`. |
| [Chord/L1BIBOScanInvariance.lean](Chord/L1BIBOScanInvariance.lean) | `24` | Foundation (`v5`): Uniform L1-BIBO scan bound, L2-gain & derivative blow-up near `1`, depth-`L` length-independent bounds, exact doubling settling-time window. |
| [Chord/ClosMonarch.lean](Chord/ClosMonarch.lean) | `20` | Phase 1: `Ω(d^(3/2))` AM-GM lower bound (`O(d^(3/2))` balanced `Clos3` / `HMon2`) & compression witnesses (`4×`, `16/3×`, `64/3×`), 2-factor `T7` rank-1 obstruction (`dist² ≥ 1`) vs `0`-residual single-slice recovery, balanced `g^(1/k)` init, exact `k`-factor weight decay. |
| [Chord/HouseholderDelta.lean](Chord/HouseholderDelta.lean) | `24` | Phase 3: Pythagorean Householder contraction on `[0, 2]` (unit keys), strictly negative-eigenvalue signed contraction on `(1, 2]` (`a > 0`), SOS Frobenius energy step, joint `(a → 1, β → 2)` unbounded resonance (`Z* = 4000`) vs `Z* < 3` cap at `β ≤ 3/2`, `softBall`, zero-division WY triangular equivalence, Block-Doubling Schur inverse. |
| [Chord/WindowAndPointer.lean](Chord/WindowAndPointer.lean) | `56` | Phase 2/4: Strictly positive real null-key denominator, `0` outside-window sensitivity, `≤ L·(W − 1)` stacked horizon (`60` / `138`), truncated conv locality, ideal unclipped reset bound `≤ ε` (see `SuffixPointerV65.lean` for clipped floor), online-to-GPU-sort `last_2_successors` equivalence (`N < 2^20`). |
| [Chord/ModularLatticeRails.lean](Chord/ModularLatticeRails.lean) | `49` | Phase 0: `BitVec 64` `0`-bit-flip bijection across wraparound, `O(1)` ResFormer `V_0` anchor, `AB = 0` dynamic Hyper-Connections, cross-rail shear breaking parity isolation, exact `L = 6` attenuation & Fibonacci path count (`609`), `RMSNorm` scaling, `SO(2)` integer non-isometry counterexamples. |
| [Chord/ArchitectureV63.lean](Chord/ArchitectureV63.lean) | `6` | Phase 3: Sigmoid/logit Delta gate calibration, factored gate threshold, uniform `ChordV63Config` Delta certification, multi-scale master composition (`d ∈ {128, 256, 512, 4096}`). |
| [Chord/V63ResourceBounds.lean](Chord/V63ResourceBounds.lean) | `13` | Theory/Systems (`v6.3`): `O(B·N)` FLOP ledger (`> 2.6×` / `> 2.1×` T4 prose; `> 15×` frontier `32K, V=32,768`), unfused vs `3×` SRAM-fused Clos-Monarch AI, chunked CE logit savings, `int32` rail savings, conditional modeled `264.6 MB` T4 VRAM total. |
| [Chord/ArchitectureV64.lean](Chord/ArchitectureV64.lean) | `31` | Phase 0/3: `BitVec 64`/`32` `SeqSingleShear` bijection, `L = 2` direct composition, `-50%` logical rail traffic (`120d -> 60d`), `L = 6` path count `2,017` vs `609`, periodic-sync annihilation counterexample, FP16 `mod 64` shared-residue packing (`9/16` primal, `19/60` combined remaining), trigram sign cancellation vs `SiLU` crowding, `O(√d)` gate cap. |
| [Chord/SuffixPointerV65.lean](Chord/SuffixPointerV65.lean) | `54` | Phase 4 (`P0`): Universal Rank-1/2 `suffixBackoffMerge = suffixBackoffSpec`; bounded `BitVec 64` GPU planner given signed-key `argsort` (`N < 2^20`, `V ≤ 16,383`, nonnegative keys, `exists_sortedKeyOrder`); clipped erasure (`10^-6`/`e^-30` + routed finite-sigmoid counterexample); `v6.4` mixer pointer & outer-gate invariance; `0/1/2`-slot masked null softmax (`B : Fin 3 → Fin 2 → ℝ`, exact iff singleton thresholds); effective-state `ImplementationDerived` (`keep64` from `E0`, `keep65` from `H`, finite `k = 0.9`) eviction & controlled same-candidate separation witnesses; defeat counterexamples; `+272` / `+548` param delta. |
| [Chord/PipelineDynamicsV65.lean](Chord/PipelineDynamicsV65.lean) | `42` | Phase 0/3/5 (`P1`): Symmetric finite-vocab CE residual shrinkage; zero terminal `HasFDerivAt` for `v6.4` `copy_boost` vs actual clipped `v65DeepBonusAtQuery` `HasFDerivAt` (routed matching singleton interior & saturated branches, `k_t = 10^-8` divergence counterexample, all-plan 0/1/2-slot zero-grad cases, concrete `1/8` preceding-context witness, `V = 2` nonzero CE copy-pullback witness); abstract shared-mask `drop50` expectation; Python-faithful integrated `conjConv4` + `max(norm, 10^-6)` + `softBall(√2)` + `deltaRun` witness (`0 < 181/150`) + error bound + same-position counterexample; binary16 Q30 `mod 64` divisibility; checked initial packing (`checkedPackInitial_exact`) & packed updates; two-sided unpacked `BitVec 64` reversal; integrated observable `v65RunAndRead`. |
| [Chord/SemanticPagingV66.lean](Chord/SemanticPagingV66.lean) | `57` | Phase 5B (`v6.6`): Null-augmented visible dense retrieval; `1/√64` concentration collapse vs learned `τ` `≥ 9/10` concentration; joint box+ball page score interval `[l_c, h_c]`; weighted Jensen `Z_lb` & capped midpoint proxy; universal Euclidean error certificate `‖y_paged − y_dense‖₂ ≤ min(2M, 2M · E_tail / Z_lb)`; deterministic top-page selection (`selectTopPages`); moving-radius conservativeness; refreshed summary gradients; Step-0 zero-init terminal fusion identity (`terminalFusedLogits_zero_fusion`); multi-read nonlinear separation & missed-grounding witnesses. |
| [Chord/MultimodalAndSemanticV66.lean](Chord/MultimodalAndSemanticV66.lean) | `127` | Phase 5B (`v6.6`): `ValidSchedule` completed-event & document causality (`docMaskedWindow_local`, non-causal global MoE counterexample); protected Delta instruction heads over arbitrary media spans (`deltaRun_protected_span_exact`) vs unprotected decay witness; pre-truncation typed 3-order GPU suffix planner (`typedGpuSuffixPlan_eq_spec`); frozen lexical erasure clock over media spans (`frozen_lex_clock_over_media_span`); causal segmented tree scan; end-to-end multi-head multimodal causality, `[0, 0]` `BitVec 64` reversibility & checked int64 refinement (`v66_checked_prepared_multimodal_refinement`); cubic Newton-Schulz matrix contraction (`nsCubicMat_frobNorm_iter_contractive`), 3-stage Clos-3 Polar update composition, and exact `257/512` (`49.8046875%`) persistent leg-moment savings. |
| [Chord/OptimizationAndPagingBoundsV66.lean](Chord/OptimizationAndPagingBoundsV66.lean) | `37` | Phase 5B (`v6.6 V4.1`): Valid-masked key-clustering dense invariance (`visibleDenseRetrieval_permits_invariant`), unique centroid dispersion minimizer (`page_centroid_unique_minimizer`), `buildPageOf` diameter bound, FP32 centroid-rounding-safe Jensen (`page_weighted_jensen_exp_approx`), exact sharp `arcsinh(1) = log(1 + √2)` informative-certificate threshold (`sharpTailFactor_lt_one_iff_lt_log_one_add_sqrt_two`), zero-radius exactness, cubic NS Frobenius energy bound `≤ k`, quadratic smoothness optimum & saturation overshoot witness, implementation-faithful RMS-trust `polarStepScale` conditional descent, exact-real exponential upper envelope, and 3-stage Clos-3 matrix operator contraction (`clos3_rmsTrust_three_stage_bound`). |

---

## `Chord v6.6` Empirical Results (Tesla T4)

All **Stages A–D** ran live on Tesla T4 (`sm_75`, PyTorch `2.14.1+cu130`, AMP FP16 + `GradScaler`, matched `base_lr` across Polar and AdamW with `polar_lr_scale = 0.35`) using [run_v66_benchmark.py](benchmarks/v6_6_colab/run_v66_benchmark.py) ([t4_v66_evidence.json](benchmarks/v6_6_colab/t4_v66_evidence.json)) and [cuda_chord_v66_megakernel_v4.py](benchmarks/v6_6_colab/cuda_chord_v66_megakernel_v4.py) ([t4_mk4_v66_results.json](benchmarks/v6_6_colab/t4_mk4_v66_results.json)). Every `ChordV66` training arm completed with **`0` reversible fallbacks**, **`0` skipped GradScaler steps**, and **`[0, 0]` bit-exact packed Q30 inversion**.

### Stage A–D Overview

| Eval Stage | Suite & Configuration | Measured Tesla T4 Outcome (AMP FP16) | Status | Artifacts |
|---|---|---|---|---|
| **Stage A — Lean-to-PyTorch + Polar + Megakernel V4 Gate** | `models_chord_v66`, `optim_chord_v66`, `models_dense_mm`, & `megakernel_v4` GPU `--self-test` | `4/4` PASS: `0.0` multi-CTA FP64 log-prefix err (`N = 1..8193`), `0.0` cross-doc/future leak, `0.0` paging cert violation, `49.8046875%` exact Clos-3 leg state cut (`49,344 B` vs `98,304 B`), `2.38e-7` CUDA Polar param err, `[0, 0]` AMP FP16 invert (`0` fallbacks at `N = 2048`) | **PASS (`4/4`)** | [t4_v66_evidence.json](benchmarks/v6_6_colab/t4_v66_evidence.json) |
| **Stage B — Cross-Image Long-Span Memory Retention** | `d = 256, L = 4`, `350` steps (`64` train patches), eval at `64 / 256 / 1024` fine patches | **`ChordV66_Polar` (`1.74M`, `31` backbone tok, `117.2 MB` VRAM): `100.0% / 100.0% / 100.0%`** vs `StdDenseMM_Fine` (`4.00M`, `1,039` tok, `51.5×` FLOPs, `271.8 MB`): **`17.6% / 17.2% / 7.8%`** & `StdDenseMM_Summary`: **`21.1% / 14.8% / 10.9%`** | **Complete (PASS)** | [t4_v66_evidence.json](benchmarks/v6_6_colab/t4_v66_evidence.json) |
| **Stage C1a — Swapped-Chart Fine Spatial Grounding** | `64×64` (`256` fine patches), `4×4` grid (`8` classes, `12.5%` chance), `400` scratch steps | `ChordV66_Polar` `19.38%` (`25.6%` top-1 cell recall = `4×` random, `150.7 MFLOPs`, `259.2 MB`) vs `StdDenseMM_Fine` `23.44%` (`2,057.9 MFLOPs` = `13.7×`, `735.3 MB`) & `StdDenseMM_Summary` `13.13%` *(all scratch ViTs undertrained at 400 steps)* | **Complete** | [t4_v66_evidence.json](benchmarks/v6_6_colab/t4_v66_evidence.json) |
| **Stage C1b — Real CIFAR-10 `2×2` Spatial Mosaic VQA** | Real `torchvision` CIFAR-10 tiled to `64×64` (`256` fine patches), `700` scratch steps | **`ChordV66_Polar` leads all arms (`16.41%`, `57.7%` top-1 quadrant recall, `136.2 MFLOPs`, `270.6 MB`, `11.0 MB` opt state)** vs `ChordV66_AdamW` (`16.09%`, `13.5 MB` opt), `StdDenseMM_Fine` (`14.69%`, `15.0×` FLOPs, `736.4 MB`, `30.5 MB` opt), & `StdDenseMM_Summary` (`14.69%`) | **Complete** | [t4_v66_evidence.json](benchmarks/v6_6_colab/t4_v66_evidence.json) |
| **Stage C2a — Public HuggingFace `ScienceQA` (Image VQA)** | `derek-thomas/ScienceQA` (`4,000` train / `1,000` val, `64×64` = `256` patches, `160` byte text, `6` epochs) | **`ChordV66_Polar` (`1.79M`, `176` tok, `1,263.5 MFLOPs`, `425.6 MB` VRAM): `42.50%` val acc (`+7.0 pts` over `StdDenseMM_Fine` `35.50%` at `2.81×` fewer FLOPs & `2.56×` less VRAM; `+7.8 pts` over `StdDenseMM_Summary` `34.70%`)** | **Complete (PASS)** | [t4_v66_evidence.json](benchmarks/v6_6_colab/t4_v66_evidence.json) |
| **Stage C2b — Pure-Text `MQAR` + `TinyStories` (Polar vs AdamW)** | `d = 256, L = 6`: `MQAR` (`N = 256, 24 KV, 450 steps`) & `TinyStories` bytes (`N = 512, 500 steps`) | **MQAR:** **`ChordV66_Polar 99.96%`** (`8.38 MB` opt, `416 MB` VRAM) beats `ChordV66_AdamW 99.67%` (`12.11 MB` opt) & `StdDenseMM_Text 3.92%` (`40.47 MB` opt, `870 MB` VRAM). **TinyStories (`500` steps):** `ChordV66_AdamW 1.6832 bpb` (`3.21 PPL`), `ChordV66_Polar 1.7180 bpb` (`3.29 PPL`) (`1.62M` params, `417 MB` VRAM) vs `StdDenseMM_Text 1.6244 bpb` (`3.08 PPL`, `5.18M` params, `873 MB` VRAM) | **Complete** | [t4_v66_evidence.json](benchmarks/v6_6_colab/t4_v66_evidence.json) |
| **Stage D — Certified Paging Crossover & Megakernel V4 (`N = 512..4096`)** | Identical-weights `SemanticEvidenceHeadV66` (`N = 512..4096`) + full training scaling (`d = 256, L = 6`) | **D1b Paging:** `100%` certificate validity across all `N` and `k ∈ {2, 4, 8}`; `1.56%` pages opened at `N = 4096` gives `actual_l2_max = 0.1167`. **D2 MKv4:** **`7.0×–7.94×` faster than eager `ChordV66`**, **`2.66×–2.87×` less VRAM than `StdDenseMM`** (`441–494 MB` vs `1,268–1,311 MB` at `N = 4096`, `0` fallbacks), while trailing FlashAttention SDPA wall-clock (`393 ms` vs `161 ms`) | **Complete** | [t4_v66_evidence.json](benchmarks/v6_6_colab/t4_v66_evidence.json), [t4_mk4_v66_results.json](benchmarks/v6_6_colab/t4_mk4_v66_results.json) |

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

*(In the separate multimodal `MK4` benchmark [t4_mk4_v66_results.json](benchmarks/v6_6_colab/t4_mk4_v66_results.json) with `32×32` images at `N = 512..4096`, `ChordV66_V4_Polar` (`2.15M` params) stayed flat at `269.0 / 419.8 / 420.7 / 441.2 MB` peak VRAM vs `StdDenseMM`'s `508.2 / 963.0 / 1,059.5 / 1,267.7 MB` — **`2.87×` less VRAM at `N = 4096`** with `0` skipped GradScaler steps. In Stage D1b certified paging across `N = 512..4096` with `k = 4` open pages, `cert_valid_frac = 1.000` at every length with `actual_l2_max = 0.2777 / 0.1999 / 0.1427 / 0.1167` opening `12.5% / 6.25% / 3.12% / 1.56%` of pages.)*

### `Chord v6.6 V4.1` Targets 1–3 Campaign (Live Tesla T4 — [t4_v66_v41_targets_evidence.json](benchmarks/v6_6_colab/t4_v66_v41_targets_evidence.json))

All three follow-up engineering targets were formally anchored in [OptimizationAndPagingBoundsV66.lean](Chord/OptimizationAndPagingBoundsV66.lean) (4-round Astra 6.3 `xhigh` audit + `0` register spills across `sm_75..sm_120`) and executed live on Tesla T4 (`4/4` self-tests PASS including live GPU `C1-R3` conflicting-watermark, `H2` subnormal/cancellation, `M5` cache-metadata, `H4` negative-doc, and `H5` `k_open = 12` regressions; `flash_v41_max_fwd_err_vs_fp64 = 0.000612`, `flash_v41_max_grad_rel_err_vs_fp64 = 0.001106`, `paged_v41_max_diff_vs_eager = 0.0`).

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

All **Stages 0–4** ran under **one unified configuration** (`alpha = 1.0`, `window = 24`, `chunk_size = 32`, `use_lattice_reversible = True`, AMP FP16, unified AdamW, zero prose-vs-synthetic toggles, zero blanket `ptr_drop`) strictly on audited commit `5fdf677` ([t4_v65_evidence.json](benchmarks/v6_5_colab/t4_v65_evidence.json), SHA-256 `ef0f9d14a738...`), alongside **Stage 5** live Tesla T4 verification of **Megakernel V3** ([t4_v65_megakernel_v3_evidence.json](benchmarks/v6_5_colab/t4_v65_megakernel_v3_evidence.json)). Every single `ChordV65` training arm across all stages finished with **`0` reversible fallbacks** and **`[0, 0]` bit-exact packed Q30 inversion**.

### Stage Summary

| Eval Stage | Suite & Scale | Unified T4 Measured Outcome (`s = 4099`, AMP FP16) | Status | Artifacts |
|---|---|---|---|---|
| **Stage 0 — Lean-to-PyTorch Conformance & Audit** | [models_chord_v65.py](benchmarks/v6_5_colab/models_chord_v65.py) CPU + CUDA `--self-test` & Astra 6.3 R1–R8 audit | `0` discrepancies vs brute-force `suffixBackoffSpec`, masked null softmax, clipped erasure, interior/saturated autograd, `[0, 0]` packed Q30 reversal, train/eval parity, and code-vs-Lean audit PASS | **PASS** | [models_chord_v65.py](benchmarks/v6_5_colab/models_chord_v65.py), [run_v65_benchmark.py](benchmarks/v6_5_colab/run_v65_benchmark.py) |
| **Stage 1 — Synthetic Stress Suite (`T1–T5`)** | `d = 128, L = 4`, reversible, `T1–T5` | `7/10` strict gates PASS: `T1 = 100%` (all 8 recall/extrap slices up to `N = 384`), `T2_rev / T2_fwd = 100%` accuracy (`100%` pair), `T4 = 100%` count/mean/dup (`MAE = 1.66e-4`), **`T5 = 100%` (`reset_logit_shift = 0.261 ≤ 0.35`)**; honest misses on `T3` 16-role near/far (`84.4%` / `83.8%` acc) & `T2_rev` layer-2 bridge gate; `0` fallbacks, `[0, 0]` invert | **Complete (`7/10`)** | [t4_v65_evidence.json](benchmarks/v6_5_colab/t4_v65_evidence.json) |
| **Stage 2 — HazyResearch Yardstick (`Zoology MQAR` + `MAD-Lab`)** | Upstream `zoology` (`V = 8192, N = 64..1024, KV = 4..256`) + `mad-lab` 6 tasks (`d = 128, L = 2`, reversible) | **Zoology MQAR:** **`ChordV65 99.97%`** (`99.98%` @ `N=1024/256KV`) vs `StdDense 5.89%` (`0.08%` extrap) & `NoPtr 4.47%`. **MAD `fuzzy-in-context-recall`:** **`ChordV65 98.77%` (`loss 0.041`) beats `StdDense 98.59%` (`loss 0.082`) and crushes `ChordV64_Full 43.97%` (`+54.8 pts`)**! Full 6-task breakdown below | **Complete (PASS)** | [t4_v65_evidence.json](benchmarks/v6_5_colab/t4_v65_evidence.json) |
| **Stage 3 — TinyStories Prose & Counterfactual Role Binding** | `d = 256, L = 6`, `1,500` steps (`24.58M` tok), `N = 512 -> 1024`, `96/160/400`-tok counterfactuals | **`ChordV65` (`1.08M` body vs `StdDense 4.82M`):** `N = 512 PPL 9.081`, **`N = 1024 PPL 8.880`** (improves `-0.201` on `2×` extrap; **beats `StdDense 11.015` by `-2.135` PPL**), **zero pointer drag** (beats `NoPtr 9.468 / 9.285` and `ChordV64_Full 9.315 / 9.127`), and **`+21.65σ / +20.09σ / +20.71σ` (`51% / 44% / 28%` both-correct)** vs `StdDense` (`1% / 0% / 0%`) | **Complete (PASS)** | [t4_v65_evidence.json](benchmarks/v6_5_colab/t4_v65_evidence.json) |
| **Stage 4 — Isolated Delta Lag-1 A/B** | Matched 1-variable A/B (`--lag-pairs both`) on MAD fuzzy & TinyStories prose | **Keep `delta_lag_keys = False` (lag-0) as canonical:** with pointer, `LagDelta` tied MAD fuzzy (`98.75%` vs `98.77%`), trailed prose (`9.184 / 8.983` vs `9.081 / 8.880`), and dropped `400`-tok counterfactual (`11%` vs `28%`); without pointer, `LagDelta` improved raw prose (`9.314 / 9.116`) but collapsed MAD fuzzy (`22.12%` vs `28.10%`) and counterfactuals (`0%` vs `52% / 42% / 18%`), empirically confirming [`delta_lagged_can_hurt_same_position`](Chord/PipelineDynamicsV65.lean#L1311) | **Complete** | [t4_v65_evidence.json](benchmarks/v6_5_colab/t4_v65_evidence.json) |
| **Stage 5 — Fused CUDA Megakernel V3 (Tesla T4 `sm_75`)** | Single-CU C++/CUDA extension (`WMMA 16×16` Clos-3 & SwiGLU-FFN, `float4` 8-thread sub-warp Window, `TRI36` 4×4 Delta V3, SMEM-cached post-mixer, speculative Q30 rails) | **Beats `StdDense` at BOTH `N = 512` (`228.8 ms` vs `233.0 ms`, `3.55×` less VRAM) AND `N = 1024` (`234.5 ms` vs `352.9 ms`, `1.50×` faster, `4.50×` less VRAM)** — `~5.8×` faster than eager, `100%` `--self-test` PASS (`[0, 0]` invert, `0` fallbacks), offline-audited by Astra 6.3 (`152/152` specializations, `0` spills on `sm_75` & `sm_86`) | **T4 Complete** *(multi-GPU / `N > 1024` in v6.6)* | [cuda_chord_v65_megakernel_v3.py](benchmarks/v6_5_colab/cuda_chord_v65_megakernel_v3.py), [t4_v65_megakernel_v3_evidence.json](benchmarks/v6_5_colab/t4_v65_megakernel_v3_evidence.json) |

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
| **`Chord v5-Opt` & `v5-Arch`** | Geometry-aware optimizer (`49.22%` smaller leg state at `d=8192`) + L1-BIBO scan + Hybrid Vocab | `12/12` fresh SHA-256 shards bit-for-bit: `100%` (`14,400/14,400`) fresh recall; `60/60` wins vs AdamW on selected-rate CE work, equal-horizon work, and peak memory (joint-hit work had losses); `4/4` `V=512` semantic wins (`-46.35%` work vs `v4a`) | [v5_opt/report.md](benchmarks/v5_opt/report.md), [v5_arch/report.md](benchmarks/v5_arch/report.md) |
| **`Chord v5-MoE` & Rig Roofline** | Reversible `G`-branch Sparse MoE + event-clock `v5-Opt` + `4× MI50 + 2× 3090 + 2× CPU` roofline | `7/7` cmds, `23,604` FD coords `0` skips; `192/192` endpoints passed dyadic reversibility (`max δ = 4.72e-14` on `MO`, `1.13e-13` overall on `MA`); `30B` (`3B` active) fits `243.9 GB` RAM @ `128K` (`2,845–4,877 tok/s` Gen4 roof) | [v5_moe/report.md](benchmarks/v5_moe/report.md), [chord_v5_moe_benchmark.py](benchmarks/v5_moe/chord_v5_moe_benchmark.py) |
| **Tracks C1 & C2 (`rig14`)** | Curvature (`BKFAC`/`BSHAMP`/`BPOLAR`)/`ALS`/`MTP` + `SEL-BWD`/`REV-MoD`/`GROW` + `14`-GPU rig | Negative C1 result (`v5-Opt` beat all candidates on `≥ 210/240` pairs); `REV-MoD` disqualified for causal leak; `rig14` (`35%` MFU, `3.06 B/p` state): `55–205d` per `100B` tok on selected `30B/0.8B–90B/3B` mixed/INT8 runs (`331.5d` for `90B/6B` mixed pipe) | [train_accel_opt/report.md](benchmarks/train_accel_opt/report.md), [train_accel_compute/report.md](benchmarks/train_accel_compute/report.md) |
| **Track D (`Chord v6` Reality Check)** | Full unsimplified `v6` (`286,636` FD coords `0` skips) vs Dense / `DenseQK` / `noPtr` / `LSH` | In tested FP `v6`, `36/36` basis certificates failed (`4/36` rel Frobenius error `> 1/8`, max `14.4102%`) vs `1,051,392/1,051,392` `0`-bit-flip lattice words (`v6` + `LSH`); exposed `2`-factor Monarch `T7` prose gap and unerasable pointer leakage | [v6_semantic/report.md](benchmarks/v6_semantic/report.md), [chord_v6_semantic.cpp](benchmarks/v6_semantic/chord_v6_semantic.cpp) |
| **Phase 1 & 2 (`Dense` + `Chord v6.1`)** | Colab T4 `StdDense`/`RevDense` controls + `O(d^(3/2))` 3-factor `Clos-Monarch` (`c192538`) | All `5` arms `10/10` synthetic; `0` bit flips; `34.5×` WY triangular Delta speedup; **`6.25×` T4 VRAM cut** (`7.37 GB -> 1.18 GB`); removing pointer (`NoPtr`) worsened TinyStories PPL (`11.648 -> 12.335` @ `512`, `11.429 -> 12.140` @ `1024`) | [v6_1_colab/README.md](benchmarks/v6_1_colab/README.md), [t4_v61_evidence.json](benchmarks/v6_1_colab/t4_v61_evidence.json) |
| **Phase 2.3 (`Chord v6.3`, `6ab6319`)** | `α = 1.0`, `β ≤ 1.5`, calibrated Window/Delta RMS (`0.0641` vs `0.0649`), exact `k`-factor WD (`1.05M` body) | `10/10` synthetic (`T5 shift 0.343` = `7.9×` cleaner than `StdDense`); TinyStories `N=512 PPL 9.674`, **`N=1024 PPL 9.475`** (beats `StdDense 10.722` & `RevDense 11.096`) | [models_chord_v63.py](benchmarks/v6_1_colab/models_chord_v63.py), [t4_v63_evidence.json](benchmarks/v6_1_colab/t4_v63_evidence.json) |
| **HazyResearch Yardstick (`v6.3`, `3e49591`)** | Upstream `Zoology MQAR` (`V=8192`) + `MAD-Lab` 6-task suite (`d=128, L=2`, reversible) | Zoology 7-slice **`ChordV63 99.89%`** (ep 1, `99.65%` @ `1024/256KV`) vs `StdDense 86.08%`; MAD competitive on `5/6` tasks (beat `StdDense` on 3, narrowly trailed selective-copying `99.94%` vs `99.96%` & memorization `99.97%` vs `100%`), isolating `fuzzy-in-context-recall` (`54.26%` / `30.58%` vs `98.84%`) | [hazy_yardstick/README.md](benchmarks/hazy_yardstick/README.md), [t4_hazy_v63_evidence.json](benchmarks/hazy_yardstick/t4_hazy_v63_evidence.json) |
| **Phase 2.4 (`Chord v6.4`, `1b98839` / `cf47db7` / `4837624`)** | `SeqSingleShear` + FP16 `mod 64` packed rails + `ConjunctiveShortConv` + `O(√d)` gate cap (all arms reversible) | `0` int/logit/grad diff on FP16 packing; TinyStories **`N=512 PPL 9.283`**, **`N=1024 PPL 9.095`** (`-1.63` ahead of `StdDense`), standardized paired-effect role binding **`+8.85σ / +9.42σ / +9.15σ`** (`27% / 19% / 7%` both-correct at `96/160/400` tok); see `v6.4` MAD & `ptr_drop` breakdown below | [v6_4_colab/README.md](benchmarks/v6_4_colab/README.md), [models_chord_v64.py](benchmarks/v6_4_colab/models_chord_v64.py), [t4_v64_evidence.json](benchmarks/v6_4_colab/t4_v64_evidence.json), [t4_v64_ptr_evidence.json](benchmarks/v6_4_colab/t4_v64_ptr_evidence.json) |

#### `Chord v6.4` MAD & Pointer-Dropout Findings (Motivating Unified `v6.5`)
- **MAD `fuzzy-in-context-recall` ablation (up to `25` epochs — `18 / 20 / 23 / 25 / 25`, `d = 128, L = 2`, reversible):** `Control 43.60%` → `SeqShear 45.00%` → `ConjKey 54.86%` (`+11.26 pts`, also switching the value conv and enabling packed rails) → `Full 56.10%` (`+12.51 pts`) → **`Full_NoPtr 72.64%`** (`+42.07 pts` over `v6.3_NoPtr` `30.58%` across generations/schedules, observing a `16.54`-point gap between `Full` and `Full_NoPtr`; note `31/67` shared parameter tensors differed at initialization under the same seed due to pointer RNG consumption, so this arm comparison does not isolate pointer reliance as the sole causal mechanism).
- **Bit-reversible `ptr_drop = 0.50` A/B (`4837624`):** Improved MAD `fuzzy-in-context-recall` by `+4.80 pts` (`56.10% -> 60.91%`, whereas hard warmup failed at `45.3%` / `43.6%`) and achieved **`99.95%`** on 7-slice `Zoology MQAR` (`99.94%` @ `1024/256KV`), **but** hurt TinyStories (`9.500 / 9.321` PPL, `+1.2–2.2σ` role binding) — motivating the unified `v6.5` suffix-backoff + masked-null deep readout without blanket dropout.

---

## Verification & Reproduction

### 1. Paranoid Lean 4 Formal Verification (`--trust=0`, Zero `sorry`)
```bash
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true Chord.lean
```

### 2. README Markdown, Link, & AGPL-3.0 Header Integrity Guards
```bash
git config core.hooksPath .githooks
python3 -B -Werror scripts/check_readme_markdown.py README.md
python3 -B -Werror scripts/check_license_headers.py
```

### 3. `Chord v6.6` Self-Tests, Megakernel V4.1, & Targets 1–3 Benchmarks
```bash
python3 -B benchmarks/v6_6_colab/models_chord_v66.py --self-test
python3 -B benchmarks/v6_6_colab/optim_chord_v66.py --self-test
python3 -B benchmarks/v6_6_colab/models_dense_mm.py --self-test
python3 -B benchmarks/v6_6_colab/cuda_chord_v66_semantic_v41.py --self-test
python3 -B benchmarks/v6_6_colab/cuda_chord_v66_megakernel_v4.py --self-test --benchmark
python3 -B benchmarks/v6_6_colab/run_v66_benchmark.py --stages A,B,C1,C2,D --out benchmarks/v6_6_colab/t4_v66_evidence.json
python3 -B benchmarks/v6_6_colab/run_v66_targets_benchmark.py --stages T0,T1,T2a,T2b,T2c,T3 --out benchmarks/v6_6_colab/t4_v66_v41_targets_evidence.json
```

### 4. Prior Certified Python & C++17 Audits
```bash
python3 -B -Werror benchmarks/v5_opt/chord_v5_opt_benchmark.py --workers 4 audit
python3 -B -Werror benchmarks/v5_arch/chord_v5_arch_benchmark.py lock --stamp ea413b3550c6697aa0c54a78dc1b8b23796ed928481040887ad6952f669976d8
python3 -B -Werror benchmarks/v5_moe/chord_v5_moe_benchmark.py lock --workers 8
python3 -B -Werror benchmarks/train_accel_opt/train_accel_opt_benchmark.py audit --workers 4
python3 -B -Werror benchmarks/train_accel_compute/train_accel_compute_benchmark.py lock --workers 8
g++ -O3 -std=c++17 -fno-fast-math -Wall -Wextra -Werror benchmarks/v6_semantic/chord_v6_semantic.cpp -o /tmp/chord_v6_semantic && /tmp/chord_v6_semantic audit && rm -f /tmp/chord_v6_semantic
```

---

## License

Copyright (c) 2026 David Sanftenberg. All rights reserved.

Released under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**. See [LICENSE](LICENSE).
