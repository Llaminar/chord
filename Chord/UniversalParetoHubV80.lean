-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.UnifiedRepresentationAndSkillTransportV73
import Chord.InferenceComplexityV67
import Chord.ActiveComputeAndMoE
import Chord.NGramTrainingBoundsV72

/-!
# Chord v8.0 Module #38 — The Universal Pareto Hub

First-principles ATG formalization of the **Chord v8.0 Universal Pareto Hub** (`HubSpec`),
non-vacuously connecting all five frontier model lanes (`Chord.V73.OneShotQwen35`,
`Chord.V73.OneShotQwen25Dense`, `Chord.V73.NemoChonkNano`, `Chord.V73.DeepSeekV41`, and
`Chord.V73.Qwen38FlashNext`) through the unified representation & skill-porting theory
(`Chord.V73.UnifiedRep`, Module #37) to the parameterized Hub architecture, paired with
exact non-asymptotic **upper and lower** compute, memory, bandwidth, and speculative-serving
bounds plus conditional multi-objective Pareto separation and positive-scalarization optimality.

## Architecture and Theorem Overview

1. **Formal Hub Specification & Exact Five-Lane Connection (`PH01`–`PH02`, `readyLedger`, `ablationLedger`, `canonicalOpsWitness`)**:
   - `HubSpec`: Parameterizes `rails` (`k`-stream residual), model width `d`, vocabulary `vocab`,
     KV bank count `banks`, operation sequence `ops : List Op` (`delta` rank-`P` DeltaProduct,
     `readKV` retrieval, `feature` MoE/dense SwiGLU or Clamped-`ReLU²`), external N-gram `tables`,
     lexicon tying/multi-tier spec (`tied`, `head`, `tails`), speculative draft depth `draft`,
     vocab streaming tile `chunk`, and optimizer flag `o6`.
   - Six concrete frontier specializations (`hubQwen3508B`, `hubQwen354B`, `hubQwen2505B`,
     `hubNemoChonk95B`, `hubDeepSeekV41`, `hubQwen38Flash180B`) plus `v80ParetoHubCanonical` and
     six concrete ablated variants (`ablateNoRetrieval`, `ablateDenseAttn`, `ablateRank1`,
     `ablateTiedVocab`, `ablateDenseFFN`, `ablateAdamW`), all certified computationally
     well-formed (`readyLedger`, `ablationLedger`, axiom-free `decide`).
   - `shapeLedger` and `laneBridge` (axiom-free): Connect the Hub programs directly to
     `Chord.V73.UnifiedRep.fiveLaneLedger` (`UR01`) and Modules `#32`–`#36` (exact Qwen 3.5 `0.8B`
     teacher `752,393,024`, `0.8B` Candidate A `601,726,784`, `4B` Candidate 4A `3,363,952,640`,
     Qwen 2.5 `0.5B` `494,032,768` / `7B` `7,615,616,512` / `D18` live cache `2,577,984 B`,
     NemoChonk `72` ops / main-text `95,192,439,007` / active `6,759,733,471` / multimodal
     `100,162,354,911` / state `25,165,824 B`, DeepSeek nominal `552 + 196 = 748` / Engram
     `196,613,849,600` / 4-bank `880,802,304 B` / vocab `1,323,827,200`, and Qwen3.8-Flash-Next
     total `179,999,981,424` / active `6,671,300,480` / `36` GDN / `262K` cache `6,643,777,536 B`).
2. **Exact Non-Asymptotic Upper & Lower Performance Bounds (`PH03`–`PH10`, `PH14`–`PH17`)**:
   - `queryFloor`, `treeEnvelope`, `stepEnvelope`: Dyadic retained-node logarithmic lower bound
     `10 * Nat.log 2 (pages t) ≤ cost t` paired with exact two-sided prefill (`Θ(T log T)`, using
     `chargedWith k T = work T + k * slots (depth T) (T / 16)`, a conservative reserved-slot
     construction charge) and decode (`Θ(log T)`, using incremental per-closure charge
     `k * closures (depth (m + 1)) m`) envelopes.
   - `flopCut`, `denseGap`, `memoryCut`, `slotSandwich`: Exact general arithmetic crossover against
     `dense T = T (T + 1) / 2`, exact `4096 ≤ T → charged T < dense T`, exact affine hybrid-vs-dense
     memory crossover `R + s * T < (s + g) * T ↔ R / g + 1 ≤ T`, and two-sided dyadic bank storage
     enclosure `T * a + (T / 16) * b ≤ memory T a b ≤ T * a + 2 * (T / 16) * b`.
   - `trainingLedger`, `tileLedger`: Exact `O6` (`4 * N`) vs AdamW moment-only (`8 * N = 2×`) and
     master-inclusive (`12 * N = 3×`, total `8 * N` vs `16 * N`) optimizer byte identities, plus
     two-sided streamed logit-tile bounds `4 * M ≤ 4 * M * c < 4 * M * V` for `0 < M, 0 < c < V`.
   - `draftEnvelope`, `draftToken`: Two-sided deterministic survival-product emission bounds
     `emitted D b ≤ emitted D p ≤ 1 + D` and single-step overlap/TV/Pinsker bounds connecting
     Modules `#34` and `#36`.
   - `ports`, `pinEnvelope`: Exact necessary & sufficient asynchronous SSD prefetch capacity &
     minimum depth (`ssd_prefetch_iff`), and Zipf top-`C` RAM pinning optimality with two-sided
     integral tail bounds (`DeepSeekAndHealingBoundsV71.ssd_static_topC`).
3. **Non-Vacuous Primitive Embeddings & Hub-Mediated Skill Transport (`PH11`–`PH13`, `PH23`, `PH26`–`PH33`)**:
   - `twoHopZero`, `railCertificate`, `paddedWrite`, `groupedPort`, `gaugePort`, `expertGauge`:
     Lossless (`KL = 0`) embedding and gauge-invariance certificates via Module #37 (`UR03`–`UR08`,
     `UR10`) and Birkhoff / grouped-attention / identity-padded DeltaProduct identities.
   - `protectedPort`, `spectralPort`, `jointGap`, `spectralGap`, `vocabGap`, `untie`: Hub-mediated
     protected skill transfer (`UR15`, `UR16`, `UR18`, `UR25`, `UR29`), strict finite-remainder
     overlap (`UR26`) and rank (`UR27`) obstructions, tied Schur penalty (`tiedPenalty`), and strict
     untied feasible-set dominance (`untiedFeasibleDominance`).
4. **Multi-Objective Pareto Separation, Concrete Ablation Comparison & Master Certificate (`PH18`–`PH22`, `PH24`–`PH25`, `PH34`–`PH36`, `canonicalAblationPareto`, `canonicalPositivePrice`)**:
   - Five-objective `WeaklyDominates`, `ParetoDominates`, `ParetoOptimal` with coordinate separation
     (`separated`), conditional mathematical separation lemmas for pure finite-state recurrence
     (`recallGap`), rank-1-only recurrence (`rankGap`), dense-all-expert MoE arithmetic crossover
     (`routeGap`), tied-only scalar optimum (`tiedGap`), quadratic dense causal attention
     (`denseGap`), and an exact iso-budget 4-stage FFN width separation theorem (`widthGap`, proving
     under the quadratic per-stage tracking objective `widthCost` that any genuinely nonuniform
     4-stage target is globally `IsLeast`-optimal and strictly beats every feasible uniform 4-stage
     schedule by at least `1`; note that `v80ParetoHubCanonical`'s 12 macroblocks use uniform
     per-expert width `640`, while `widthGap` formalizes 4-stage dense width allocation as in
     NemoChonk/Qwen3.5).
   - `resourceEnvelope` and `masterHub`: Require structural readiness (`ready H = true`) and certify
     simultaneous two-sided prefill, decode, inference-state, training/tile-memory, prefetch
     equivalence, and draft-emission bounds (`ResourceBounds`), coupled in `masterHub` with Module
     #37's `suffixSourceGram`, `unifiedFisherCap`, and `weightedSkillCertificate` over externally
     supplied execution-linearization witnesses of length `H.ops.length` and logit dimension
     `H.vocab`.
   - `hubObjective`, `canonicalAblationPareto`, `canonicalPositivePrice`, and `positivePrice`:
     Connect `HubSpec`, `Meter`, and evaluated accuracy loss directly to `Objective := Fin 5 → ℝ`.
     Under the explicit deployment and workload regime `q.build = 24`, `4095 ≤ m` (i.e. `T ≥ 4096`),
     and `0 < q.params`:
     - `canonicalPositivePrice` proves strict Pareto dominance of `v80ParetoHubCanonical` over its
       three resource-dominated ablations (`ablateDenseAttn`, `ablateDenseFFN`, `ablateAdamW`) at
       equal accuracy `kl` (hence minimizing every strictly positive price vector via
       `positivePrice`, and proving `ParetoOptimal` on that 4-architecture family);
     - `canonicalAblationPareto` proves `ParetoOptimal` over the explicit 7-point
       canonical-vs-ablation family whenever the accuracy coordinate also reflects strict loss gaps
       for the three topology ablations (`kl0 < klNoRet`, `kl0 < klRank1`, `kl0 < klTied`).
     These theorems certify Pareto optimality over those explicit finite comparison sets under the
     stated workload/meter hypotheses (not unconditionally at short contexts such as `T = 16`, nor
     over an unconstrained universe of all neural architectures).
5. **Direct Imported-Interface Regression Bridges**: Nine named theorems explicitly instantiating
   `deltaGauge`, `gdp_wy3_step_eq_sequential`, `grIdentityMixing`, `ple_j1_prefetch_iff`,
   `pleLossless`, `four_bank_kv_byte_budget`, `collisionFiberFloor`, `V72.two_way`, and
   `OneShotQwen25Dense.cache_ledger`.

All analytic theorems are exact-real (`noncomputable` where over `ℝ`) conditional statements
verified at `trustLevel = 0` using only standard Lean axioms (`propext`, `Classical.choice`,
`Quot.sound`); `readyLedger`, `ablationLedger`, `shapeLedger`, `laneBridge`, `canonicalOpsWitness`,
and `qwen25CacheBridge` depend on zero axioms. Physical CUDA execution, runtime kernel metering,
and empirical benchmark accuracy remain external verification obligations.
-/

namespace Chord.V80.ParetoHub

open Finset Chord Chord.V67 Chord.V70
open Chord.V70.ZeroBackprop Chord.V71 Chord.V73
open Chord.V73.GroupedPaged.Subquadratic
open Chord.V73.OneShotQwen35 Chord.V73.UnifiedRep

/-! ### Section 1: Hub Specification Structures and Concrete Five-Lane + Canonical Specializations -/

/-- Native retrieval-path tag recorded in a `HubSpec` program. Resource functions evaluate the
corresponding static dyadic grouped deployment on the same operation count; native QSA/DSA/CSA2/full
execution uses its own source ledger. -/
inductive Path where
  | full | dsa | ced | qsa | dyadic

/-- Unified feature-bank specification: `experts` total routed experts (`1` collapses to dense FFN),
`live` active routed experts per token, `shared` always-active shared experts, `latent` expert input
width, `width` FFN hidden width, and `square = true` for 2-matrix squared activations (`Clamped-ReLU²`)
vs `false` for 3-matrix gated SwiGLU. -/
structure Bank where
  /-- Total number of routed experts (`1` collapses to a dense FFN). -/
  experts : ℕ
  /-- Number of active routed experts selected per token. -/
  live : ℕ
  /-- Number of always-active shared experts. -/
  shared : ℕ
  /-- Expert latent input projection width. -/
  latent : ℕ
  /-- Per-expert FFN hidden width. -/
  width : ℕ
  /-- `true` for 2-matrix squared activations (`Clamped-ReLU²`), `false` for 3-matrix SwiGLU. -/
  square : Bool

/-- Primitive layer operation in a `HubSpec` program: rank-`p` DeltaProduct (`delta`), KV retrieval
(`readKV`), or unified feature bank (`feature`). -/
inductive Op where
  | delta (p heads dk dv : ℕ)
  | readKV (kind : Path)
  | feature (b : Bank)

/-- External N-gram / PLE / Engram table specification: injection `layer`, total `rows`, row `width`,
shard count `shards`, and RAM-pinned `hot` row count. -/
structure Table where
  /-- Zero-based layer index where the external table output is injected. -/
  layer : ℕ
  /-- Total number of table rows across all shards. -/
  rows : ℕ
  /-- Scalar width of each stored row. -/
  width : ℕ
  /-- Number of storage shards partitioning the table. -/
  shards : ℕ
  /-- Number of top-popularity rows pinned in RAM. -/
  hot : ℕ

/-- Formal specification of a Chord v8.0 Universal Pareto Hub instance across all five axes:
residual `rails`, width `d`, vocabulary size `vocab`, KV `banks`, primitive program `ops`, external
N-gram `tables`, lexicon tying/head/nested-tail spec (`tied`, `head`, `tails`), speculative `draft`
depth, streamed vocab `chunk` size, and `o6` optimizer flag. -/
structure HubSpec where
  /-- Number of parallel residual streams (`1` collapses to a single-stream residual). -/
  rails : ℕ
  /-- Model hidden width. -/
  d : ℕ
  /-- Total vocabulary size. -/
  vocab : ℕ
  /-- Number of distinct KV cache banks allocated across retrieval layers. -/
  banks : ℕ
  /-- Ordered list of primitive mixer and feature-bank layer operations. -/
  ops : List Op
  /-- External N-gram / PLE / Engram table attachments. -/
  tables : List Table
  /-- `true` when input embedding and output unembedding weights are tied. -/
  tied : Bool
  /-- Number of exact full-width head vocabulary rows. -/
  head : ℕ
  /-- Nested low-rank tail tiers as `(row_count, rank)` pairs. -/
  tails : List (ℕ × ℕ)
  /-- Number of speculative multi-token-prediction draft heads. -/
  draft : ℕ
  /-- Streamed vocabulary tile width (`0 < chunk < vocab`). -/
  chunk : ℕ
  /-- `true` for AdamW-free `O6` optimizer (`4 B/param`), `false` for moment-only AdamW (`8 B/param`). -/
  o6 : Bool

/-- Total weight `∑_{x ∈ xs} w x` over a list via right fold. -/
def tally {α : Type} (w : α → ℕ) (xs : List α) : ℕ :=
  xs.foldr (fun x n => w x + n) 0

/-- Count of recurrent rank-`p` DeltaProduct operations in `h.ops`. -/
def nr (h : HubSpec) : ℕ :=
  tally (fun x : Op => match x with
    | .delta .. => 1
    | .readKV _ => 0
    | .feature _ => 0) h.ops

/-- Count of KV-retrieval operations in `h.ops`. -/
def nt (h : HubSpec) : ℕ :=
  tally (fun x : Op => match x with
    | .delta .. => 0
    | .readKV _ => 1
    | .feature _ => 0) h.ops

/-- Total FP32 recurrent-state bytes (`4 * heads * dk * dv` per DeltaProduct op) in `h.ops`. -/
def state (h : HubSpec) : ℕ :=
  tally (fun x : Op => match x with
    | .delta _ n a b => 4 * n * a * b
    | .readKV _ => 0
    | .feature _ => 0) h.ops

/-- Dense SwiGLU feature-bank operation (`experts = 1, live = 1, shared = 0, square = false`). -/
def denseFF (d f : ℕ) : Op :=
  .feature ⟨1, 1, 0, d, f, false⟩

/-- Standard `3:1` hybrid macroblock schedule repeated `m` times: three rank-1 DeltaNet + feature
pairs followed by one `kind` retrieval + feature pair. -/
def hybrid (m n : ℕ) (kind : Path) (f : Op) : List Op :=
  (List.replicate m
    ((List.replicate 3 [Op.delta 1 n 128 128, f]).flatten ++
      [.readKV kind, f])).flatten

/-- Concrete `HubSpec` witness for `Qwen3.5-0.8B` (`6` `3:1` macroblocks, `d = 1024`, tied `248,320`
vocab). -/
def hubQwen3508B : HubSpec :=
  ⟨1, 1024, 248320, 6,
    hybrid 6 16 .full (denseFF 1024 3584),
    [], true, 248320, [], 0, 4096, true⟩

/-- Concrete `HubSpec` witness for `Qwen3.5-4B` (`8` `3:1` macroblocks, `d = 2560`, tied `248,320`
vocab). -/
def hubQwen354B : HubSpec :=
  ⟨1, 2560, 248320, 8,
    hybrid 8 32 .full (denseFF 2560 9216),
    [], true, 248320, [], 0, 4096, true⟩

/-- Concrete `HubSpec` witness for `Qwen2.5-0.5B` Dense (`24` full-attention + dense SwiGLU layers,
`d = 896`, tied `151,936` vocab). -/
def hubQwen2505B : HubSpec :=
  ⟨1, 896, 151936, 24,
    (List.replicate 24 [Op.readKV .full, denseFF 896 4864]).flatten,
    [], true, 151936, [], 0, 4096, true⟩

/-- Translates NemoChonk Nano's layer kind from Module #34 into a `HubSpec` primitive `Op`. -/
def nemoOp : NemoChonkNano.LayerKind → Op
  | .gdp => .delta 3 24 128 64
  | .dsa => .readKV .dsa
  | .moe => .feature ⟨512, 10, 1, 768, 4096, true⟩
  | .dense => .feature ⟨1, 1, 0, 3072, 12288, true⟩

/-- Concrete `HubSpec` witness for `NemoChonk Nano` (`3` rails, `72` ops mapped directly from
`NemoChonkNano.pattern`, `3`-draft MTP, untied `262,144` vocab). -/
def hubNemoChonk95B : HubSpec :=
  ⟨3, 3072, 262144, 8,
    NemoChonkNano.pattern.map nemoOp,
    [], false, 262144, [], 3, 4096, true⟩

/-- Concrete `HubSpec` witness for `DeepSeek v4.1 CED` (`4` rails, `40` CED layers sharing `4` KV
banks, `384`-expert top-6+1 MoE, 2 Engram tables at layers `1` and `14`, untied `129,280` vocab). -/
def hubDeepSeekV41 : HubSpec :=
  ⟨4, 5120, 129280, 4,
    (List.replicate 40
      [Op.readKV .ced, .feature ⟨384, 6, 1, 5120, 2304, false⟩]).flatten,
    [⟨1, 384006168, 256, 1, 0⟩, ⟨14, 384016682, 256, 1, 0⟩],
    false, 129280, [], 0, 4096, true⟩

/-- `Qwen3.8-Flash-Next` 96-op (`12` `3:1` macroblocks) schedule parameterized by retrieval `kind`. -/
def flashOps (kind : Path) : List Op :=
  hybrid 12 48 kind (.feature ⟨512, 10, 1, 2560, 640, false⟩)

/-- Concrete `HubSpec` witness for `Qwen3.8-Flash-Next` (`4` rails, `36` GDN + `12` QSA, `512`-expert
top-10+1 MoE, 128-shard PLE at layer `1`, 1-draft MTP, untied `248,320` vocab). -/
def hubQwen38Flash180B : HubSpec :=
  ⟨4, 2560, 248320, 12,
    flashOps .qsa,
    [⟨1, Qwen38FlashNext.rows, 160, 128, 0⟩],
    false, 248320, [], 1, 4096, true⟩

/-- Four-tier nested tail specification `(count, rank)` for `d = 2560` (`H = 32,768`). -/
def tiers4 : List (ℕ × ℕ) :=
  [(26944, 1600), (40416, 1120), (67360, 880), (80832, 720)]

/-- Canonical Chord v8.0 Universal Pareto Hub design point: `4`-rail residual, `36` rank-`3`
DeltaProduct + `12` static dyadic retrieval layers, `512`-expert top-10+1 MoE (uniform per-expert
width `640` across all `12` macroblocks), 128-shard PLE with 1-shard pinned row capacity
(`Qwen38FlashNext.rows / 128 = 2,500,012` rows; popularity ordering and placement are modeled
separately by `pinEnvelope` and `pleLosslessZeroKL`), untied 4-tier nested vocabulary (`32,768`
head + `tiers4`), 1-draft MTP, 4096-token vocab tile, and AdamW-free `O6` optimizer. -/
def v80ParetoHubCanonical : HubSpec :=
  { hubQwen38Flash180B with
    ops := (flashOps .dyadic).map fun
      | .delta _ n a b => .delta 3 n a b
      | .readKV p => .readKV p
      | .feature f => .feature f
    head := 32768
    tails := tiers4
    tables := [⟨1, Qwen38FlashNext.rows, 160, 128, Qwen38FlashNext.rows / 128⟩] }

/-- Ablation I constructor (KV-retrieval removal, `L_ret = 0`): drops all KV-retrieval operations
from `H.ops` and zeroes `H.banks` (retaining recurrent ops, feature banks, and `H.tables`). -/
def ablateNoRetrieval (H : HubSpec) : HubSpec :=
  { H with
    banks := 0
    ops := H.ops.filter fun
      | .delta _ _ _ _ => true
      | .readKV _ => false
      | .feature _ => true }

/-- Ablation II constructor (full-attention replacement of retrieval sublayers): replaces every
KV-retrieval path tag in `H.ops` with `.full` (retaining recurrent and feature ops; in
`hubObjective`, this switches prefill retrieval work to quadratic `dense T` while keeping shared
decode and memory accounting). -/
def ablateDenseAttn (H : HubSpec) : HubSpec :=
  { H with
    ops := H.ops.map fun
      | .delta p n a b => .delta p n a b
      | .readKV _ => .readKV .full
      | .feature f => .feature f }

/-- Ablation III constructor (rank-1-only recurrence): clamps every DeltaProduct update rank in
`H.ops` to `1`. -/
def ablateRank1 (H : HubSpec) : HubSpec :=
  { H with
    ops := H.ops.map fun
      | .delta _ n a b => .delta 1 n a b
      | .readKV p => .readKV p
      | .feature f => .feature f }

/-- Ablation IV constructor (tied-only vocabulary): forces `tied := true`. -/
def ablateTiedVocab (H : HubSpec) : HubSpec :=
  { H with tied := true }

/-- Ablation VI constructor (dense all-expert FFN): replaces each multi-expert feature bank
`⟨E, K, S, lat, w, sq⟩` with a dense single-expert FFN of total capacity width `E * w`. -/
def ablateDenseFFN (H : HubSpec) : HubSpec :=
  { H with
    ops := H.ops.map fun
      | .delta p n a b => .delta p n a b
      | .readKV p => .readKV p
      | .feature f =>
        if f.experts = 1 then .feature f
        else .feature ⟨1, 1, 0, f.latent, f.experts * f.width, f.square⟩ }

/-- Optimizer ablation constructor (moment-only AdamW): forces `o6 := false` (`8 B/param` vs `O6`
`4 B/param`). -/
def ablateAdamW (H : HubSpec) : HubSpec :=
  { H with o6 := false }

/-- Total scalar parameter entries across all external N-gram/PLE/Engram tables of `h`. -/
def tableParams (h : HubSpec) : ℕ :=
  tally (fun t : Table => t.rows * t.width) h.tables

/-- Specialized `Qwen 3.5` family-ledger evaluator combining `h.d`, `h.vocab`, `nr h`, and `nt h`
with supplied GDN value head count `n` and uniform FFN width `f` on the Qwen 3.5 architecture
domain (not a generic all-`HubSpec` parameter counter). -/
def q35 (h : HubSpec) (n f : ℕ) : ℕ :=
  let d := h.d
  let u := n * 128
  let x := 2 * 16 * 128 + u
  let y := u / 4
  let L := nr h + nt h
  h.vocab * d + 3 * L * d * f + (2 * L + 1) * d +
    nr h * (d * (x + 2 * u + 2 * n) + 4 * x + 2 * n + 128) +
    nt h * (d * (3 * u + 2 * y) + 512)

/-- Decidable check that nested tail tiers have positive sizes and positive nonincreasing ranks
bounded by `r`. -/
def ranksOK : ℕ → List (ℕ × ℕ) → Bool
  | _, [] => true
  | r, (t, s) :: xs => decide (0 < t ∧ 0 < s ∧ s ≤ r) && ranksOK s xs

/-- Computational structural well-formedness check for a `HubSpec` program. -/
def ready (H : HubSpec) : Bool :=
  decide (0 < H.rails ∧ 0 < H.d ∧
    0 < nr H + nt H ∧ H.banks ≤ nt H ∧
    (nt H = 0 ∨ 0 < H.banks) ∧
    0 < H.chunk ∧ H.chunk < H.vocab ∧
    H.head + tally Prod.fst H.tails = H.vocab) &&
  ranksOK H.d H.tails &&
  H.ops.all (fun
    | .delta p n a b => decide (0 < p ∧ 0 < n ∧ 0 < a ∧ 0 < b)
    | .readKV _ => true
    | .feature f => decide (0 < f.live ∧ f.live ≤ f.experts ∧ 0 < f.latent ∧ 0 < f.width)) &&
  H.tables.all (fun t =>
    decide (t.layer < nr H + nt H ∧ 0 < t.rows ∧ 0 < t.width ∧ 0 < t.shards ∧ t.hot ≤ t.rows))

/-- Any structurally ready `HubSpec` has a valid streamed vocabulary tile `0 < H.chunk < H.vocab`. -/
theorem readyChunkBounds {H : HubSpec} (h : ready H = true) :
    0 < H.chunk ∧ H.chunk < H.vocab := by
  unfold ready at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1.2.2.2.2.2.1, h.1.1.1.2.2.2.2.2.2.1⟩

/-- Axiom-free structural readiness check certifying that all six frontier `HubSpec` witnesses and
`v80ParetoHubCanonical` pass `ready`. -/
theorem readyLedger :
    [hubQwen3508B, hubQwen354B, hubQwen2505B,
     hubNemoChonk95B, hubDeepSeekV41,
     hubQwen38Flash180B, v80ParetoHubCanonical].all ready = true := by
  decide

/-! ### Section 2: Exact Axiom-Free Five-Lane Integer Bridges (`PH01`–`PH02`) -/

/-- Compact four-entry shape summary `[nr, nt, state_bytes, table_params]` of a `HubSpec`. -/
def shape (h : HubSpec) : List ℕ :=
  [nr h, nt h, state h, tableParams h]

/-- Specialized `Qwen 3.5-4B` Candidate 4A arithmetic decomposition built by evaluating `q35` on an
internal core-isolation record (`vocab := 0`) plus `1,795` retained 128-neuron FFN groups plus
`Sub5.fourTierVocabParams`. -/
def q4A : ℕ :=
  let v := Sub5.fourTierVocabParams 32768 2560 26944 40416 67360 80832 1600 1120 880 720
  q35 { hubQwen354B with vocab := 0 } 32 0 + 1795 * (3 * 2560 * 128) + v

/-- Total (`active = false`) or active (`active = true`) routed private-expert parameters across all
multi-expert (`experts ≠ 1`) feature ops of `h`. -/
def privateFF (h : HubSpec) (active : Bool) : ℕ :=
  tally (fun x : Op => match x with
    | .delta .. => 0
    | .readKV _ => 0
    | .feature b =>
      if b.experts = 1 then 0
      else (if active then b.live else b.experts) *
        (if b.square then 2 else 3) * b.latent * b.width) h.ops

/-- Specialized NemoChonk-family ledger evaluator combining Module #34's fixed non-routed component
`NemoChonkNano.textCount 0` with `privateFF h a` (intended for the NemoChonk family domain). -/
def nemo (h : HubSpec) (a : Bool) : ℕ :=
  NemoChonkNano.textCount 0 + privateFF h a

open Qwen38FlashNext in
/-- Specialized Qwen3.8-Flash-Next family ledger evaluator combining Module #36's fixed constants
with `nr h`, `nt h`, `h.ops.length`, `h.d`, `privateFF h a`, and `tableParams h` (intended for the
Qwen3.8-Flash-Next family domain). -/
def flash (h : HubSpec) (a : Bool) : ℕ :=
  let fixed :=
    nr h * gd + nt h * qa + h.ops.length * gr + rd +
    (nr h + nt h) * (513 * h.d + e) + emb + ple
  fixed + privateFF h a + (if a then 2 * h.d else emb + tableParams h + mtp + vis)

/-- Specialized `Qwen 2.5-0.5B` Dense ledger evaluator calling Module #33's
`OneShotQwen25Dense.params` with fixed `14` query heads, `2` KV heads, and FFN width `4864`
(intended for the `14 ∣ h.d` Qwen 2.5-0.5B architecture domain). -/
def q25 (h : HubSpec) : ℕ :=
  OneShotQwen25Dense.params h.vocab h.d (nt h) 14 2 4864 1

/-- PH01 — Axiom-free exact shape ledger `[nr, nt, state_bytes, table_params]` for all six frontier
specializations plus `v80ParetoHubCanonical`. -/
theorem shapeLedger :
    [hubQwen3508B, hubQwen354B, hubQwen2505B,
     hubNemoChonk95B, hubDeepSeekV41,
     hubQwen38Flash180B, v80ParetoHubCanonical].map shape =
    [[18, 6, 18874368, 0],
     [24, 8, 50331648, 0],
     [0, 24, 0, 0],
     [32, 8, 25165824, 0],
     [0, 40, 0, 196613849600],
     [36, 12, 113246208, 51200245760],
     [36, 12, 113246208, 51200245760]] := by
  decide

open OneShotQwen25Dense NemoChonkNano DeepSeekV41 Qwen38FlashNext in
/-- PH02 — Axiom-free exact connection bridging all six `HubSpec` witnesses directly to Module #37's
`fiveLaneLedger` (`UR01`) and Modules `#32`–`#36` (`budget08`, `budget4`, `dense_ledger`,
`cache_ledger`, `schedule_exact`, `ledger_exact`, `storage_and_cache_exact`, `deepseek_v41_ledger`,
`macroblock_schedule_exact`, `ledger`). -/
theorem laneBridge :
    q35 hubQwen3508B 16 3584 = 752393024 ∧
    q35 hubQwen354B 32 9216 + 294267904 = q4A + 248320 * 2560 + 509 * (3 * 2560 * 128) ∧
    q4A = 3363952640 ∧
    233872192 + 3072 * 81664 + 116982784 = (601726784 : ℕ) ∧
    Sub5.fourTierVocabParams 32768 2560 26944 40416 67360 80832 1600 1120 880 720 = 294267904 ∧
    q25 hubQwen2505B = 494032768 ∧
    params 152064 3584 28 28 4 18944 2 = 7615616512 ∧
    liveBytes 18 = 2577984 ∧
    hubNemoChonk95B.ops.length = 72 ∧
    (nemo hubNemoChonk95B false = 95192439007 ∧
     nemo hubNemoChonk95B true = 6759733471) ∧
    textCount 512 + mtpCount 512 + visionCount = 100162354911 ∧
    state hubNemoChonk95B = 25165824 ∧
    552 + 196 = (748 : ℕ) ∧
    tableParams hubDeepSeekV41 = 196613849600 ∧
    fourBankMemory 1048576 384 = 880802304 ∧
    2 * hubDeepSeekV41.vocab * hubDeepSeekV41.d = 1323827200 ∧
    (flash hubQwen38Flash180B false = 179999981424 ∧
     flash hubQwen38Flash180B true = 6671300480) ∧
    nr hubQwen38Flash180B = 36 ∧
    cache 262144 = 6643777536 := by
  have u := fiveLaneLedger
  exact ⟨u.1.1, by decide, u.1.2,
    budget08.2.2.2.1, budget4.1, u.2.1.1,
    dense_ledger.2.2.2.1,
    cache_ledger.2.2.2.2.1,
    schedule_exact.1, u.2.2.1,
    ledger_exact.2.2.2.2.2.2.2,
    storage_and_cache_exact.2.2.2.2.2.2.1,
    u.2.2.2.1.1, u.2.2.2.1.2.1,
    u.2.2.2.1.2.2,
    deepseek_v41_ledger.2.2.2.2.2.2.2.2.2.2.1,
    u.2.2.2.2, macroblock_schedule_exact.1,
    congrArg (fun l : List ℕ => (l.drop 50).headD 0) ledger⟩

/-! ### Section 3: Two-Sided Dyadic Compute, Memory, Training & Tile Bounds (`PH03`–`PH10`) -/

private theorem nodePower (d n : ℕ) (h : n < 2 ^ d) : n < 2 ^ nodes d n := by
  induction d generalizing n with
  | zero =>
    simpa [nodes] using h
  | succ d ih =>
    rw [pow_succ] at h
    rw [nodes]
    by_cases h₂ : 2 ≤ n
    · have h₁ := ih (older n) (by unfold older; omega)
      have hk : 2 ≤ keep n := by unfold keep older; omega
      have hp := Nat.pow_le_pow_right (n := 2) (by decide)
        (Nat.add_le_add_left hk (nodes d (older n)))
      apply lt_of_lt_of_le _ hp
      rw [pow_add]
      have hx : n ≤ 2 * older n + 3 := by unfold older; omega
      omega
    · have he : keep n = n := by unfold keep older; omega
      rw [he]
      exact lt_of_lt_of_le (Nat.lt_pow_self (by decide : 1 < 2))
        (Nat.pow_le_pow_right (by decide) (Nat.le_add_left _ _))

/-- PH03 — Exact logarithmic per-query lower bound for the actual static dyadic tree: every query
at prefix length `t` touches at least `10 * Nat.log 2 (pages t)` summary groups (`cost t`). -/
theorem queryFloor (t : ℕ) : 10 * Nat.log 2 (pages t) ≤ cost t := by
  have h : pages t < 2 ^ depth t :=
    lt_of_le_of_lt (by unfold pages; omega : pages t ≤ t / 16)
      (Nat.lt_pow_succ_log_self (by decide : 1 < 2) _)
  by_cases he : pages t = 0
  · simp [he]
  have hl := (Nat.log_lt_iff_lt_pow (by decide : 1 < 2) he).2 (nodePower _ _ h)
  unfold cost
  omega

/-- PH04 — Exact two-sided non-asymptotic prefill group-work envelope (`Θ(T log T)`) for charged
static dyadic retrieval (`chargedWith k T = work T + k * slots (depth T) (T / 16)`), where `k` is
assessed conservatively per reserved dyadic tree slot (contrasted with decode's incremental
per-closure charge in `stepEnvelope`). -/
theorem treeEnvelope (k T : ℕ) :
    T / 2 * (10 * Nat.log 2 (pages (T / 2))) ≤ work T ∧
    work T ≤ chargedWith k T ∧
    chargedWith k T ≤ T * (G T + (k + 7) / 8) := by
  refine ⟨?_, Nat.le_add_right _ _, chargedWith_bound k T⟩
  have h := sum_range_add (fun i => cost (i + 1)) (T - T / 2) (T / 2)
  rw [Nat.sub_add_cancel (by omega : T / 2 ≤ T)] at h
  unfold work
  rw [h]
  apply le_trans _ (Nat.le_add_left _ _)
  have hb : ∀ i ∈ range (T / 2),
      10 * Nat.log 2 (pages (T / 2)) ≤ cost (T - T / 2 + i + 1) := by
    intro i _
    exact le_trans
      (Nat.mul_le_mul_left 10
        (Nat.log_mono_right
          (show pages (T / 2) ≤ pages (T - T / 2 + i + 1) by unfold pages; omega)))
      (queryFloor _)
  simpa using sum_le_sum hb

/-- PH05 — Exact two-sided non-asymptotic decode group-work envelope (`Θ(log T)`) at token index
`m` (prefix length `m + 1`) including incremental dyadic closure charge `k`. -/
theorem stepEnvelope (k m : ℕ) :
    10 * Nat.log 2 (pages (m + 1)) ≤ cost (m + 1) + k * closures (depth (m + 1)) m ∧
    cost (m + 1) + k * closures (depth (m + 1)) m ≤ 275 + (30 + k) * depth (m + 1) :=
  ⟨(queryFloor _).trans (Nat.le_add_right _ _), decodeWith_bound k (Nat.lt_succ_self m)⟩

/-- PH06 — Exact sufficient arithmetic crossover proving `T * (a + b * Nat.log 2 T) < c * dense T`
for all `T ≥ 2^j`, given `b ≤ a + b * j` and base separation `2 * (a + b * j) < c * 2^j`. -/
theorem flopCut (a b c j T : ℕ)
    (hs : b ≤ a + b * j) (hc : 2 * (a + b * j) < c * 2 ^ j) (ht : 2 ^ j ≤ T) :
    T * (a + b * Nat.log 2 T) < c * dense T := by
  have h : ∀ i, j ≤ i → 2 * (a + b * i) < c * 2 ^ i := by
    intro i hi
    induction i, hi using Nat.le_induction with
    | base => exact hc
    | succ i hi ih =>
      have hb := Nat.mul_le_mul_left b hi
      rw [pow_succ, ← mul_assoc, Nat.mul_succ]
      omega
  have ht0 : 0 < T := lt_of_lt_of_le (by positivity) ht
  have h₁ :=
    (h _ (Nat.le_log_of_pow_le (by decide) ht)).trans_le
      (Nat.mul_le_mul_left c (Nat.pow_log_le_self 2 ht0.ne'))
  have h₂ :=
    Nat.mul_lt_mul_of_pos_left
      (h₁.trans_le (Nat.mul_le_mul_left c (Nat.le_succ T))) ht0
  apply Nat.lt_of_mul_lt_mul_left (a := 2)
  calc
    _ = T * (2 * (a + b * Nat.log 2 T)) := by ring
    _ < T * (c * (T + 1)) := h₂
    _ = c * (2 * dense T) := by rw [dense_eq]; ring
    _ = _ := by ring

/-- PH07 — Exact necessary and sufficient affine hybrid-vs-dense memory crossover (`0 < g`):
fixed recurrent state `R` plus reduced KV rate `s * T` strictly beats `(s + g) * T` iff
`R / g + 1 ≤ T`. -/
theorem memoryCut (R s g T : ℕ) (hg : 0 < g) :
    R + s * T < (s + g) * T ↔ R / g + 1 ≤ T := by
  rw [Nat.add_mul, Nat.add_comm R, add_lt_add_iff_left, Nat.succ_le_iff,
    Nat.div_lt_iff_lt_mul hg, Nat.mul_comm T g]

/-- PH08 — Exact two-sided dyadic KV + tree-arena byte enclosure (`memory T a b` from
`SubquadraticGroupedPagedV73`): at least `T * a + (T / 16) * b` and at most
`T * a + 2 * (T / 16) * b`. -/
theorem slotSandwich (T a b : ℕ) :
    T * a + T / 16 * b ≤ memory T a b ∧
    memory T a b ≤ T * a + 2 * (T / 16) * b := by
  constructor
  · unfold memory depth
    rw [slots]
    exact Nat.add_le_add_left (Nat.mul_le_mul_right _ (Nat.le_add_right _ _)) _
  · exact Nat.add_le_add_left (Nat.mul_le_mul_right _ (slots_le _ _)) _

/-- PH09 — Exact training optimizer & model-plus-optimizer byte accounting for `N` trainable
parameters: moment-only AdamW (`8 * N = 2 * atgStateBytes N`), master-inclusive AdamW
(`12 * N = 3 * atgStateBytes N`), BF16 weights + grads + `O6` (`8 * N`), and BF16 weights + grads
+ master-inclusive AdamW (`16 * N`). -/
theorem trainingLedger (N : ℕ) :
    adamStateBytes N = 2 * atgStateBytes N ∧
    adamStateBytes N + 4 * N = 3 * atgStateBytes N ∧
    2 * N + 2 * N + atgStateBytes N = 8 * N ∧
    2 * N + 2 * N + adamStateBytes N + 4 * N = 16 * N := by
  have h := (V72.state_split N 0 0).1
  simp only [Nat.add_zero, Nat.mul_zero, atgStateBytes] at h
  unfold atgStateBytes
  omega

/-- PH10 — Exact two-sided FP32 streamed vocabulary logit-tile byte enclosure: for `0 < M`,
`0 < c`, and `c < V`, tile memory `4 * M * c` satisfies `4 * M ≤ 4 * M * c < 4 * M * V`. -/
theorem tileLedger {M c V : ℕ} (hm : 0 < M) (hc : 0 < c) (hv : c < V) :
    4 * M ≤ 4 * M * c ∧ 4 * M * c < 4 * M * V :=
  ⟨Nat.le_mul_of_pos_right _ hc, Nat.mul_lt_mul_of_pos_left hv (by positivity)⟩

/-! ### Section 4: Primitive Embeddings, Speculative Serving, Prefetch & Zipf Pinning (`PH11`–`PH17`) -/

/-- PH11 — Exact two-hop (`A → Hub → B`) zero-KL portability characterization via `UR10`
(`composeDefect`) and `UR05` (`zeroKLIffShift`): for `0 < n` and additive terminal map
`g : Y →+ RVec n`, two-hop KL vanishes iff the sum of outer and transported inner defects is a
coordinate-constant logit shift. -/
theorem twoHopZero {X Y : Type} [AddCommGroup Y] {n : ℕ} (hn : 0 < n)
    (a : X → X) (b : Y → Y) (c : RVec n → RVec n) (f : X → Y) (g : Y →+ RVec n) (x : X) :
    klSoftmax (g (f (a x))) (c (g (f x))) = 0 ↔
      ∃ t : ℝ, ∀ i, ((c (g (f x)) - g (b (f x))) + g (b (f x) - f (a x))) i = t := by
  rw [zeroKLIffShift hn, ← composeDefect a b c f g x]
  exact exists_congr fun t => forall_congr' fun i => sub_eq_iff_eq_add.symm

/-- PH12 — Multi-stream Birkhoff rail certificate (`0 < k`): every doubly stochastic rail mixer `H`
is non-expansive (`opNormRect H ≤ 1`) and preserves the consensus projection
`meanProjRect k * (H * X) = meanProjRect k * X` (`UR08`). -/
theorem railCertificate {k d : ℕ} (hk : 0 < k) {H : Rect k k}
    (hr : rowStochastic H) (hc : ∀ j, ∑ i, H i j = 1) (X : Rect k d) :
    opNormRect H ≤ 1 ∧ meanProjRect k * (H * X) = meanProjRect k * X :=
  ⟨birkhoff_op hr hc, (consensusObservation hk hr hc X).1⟩

/-- PH13 — Lossless zero-KL rank padding for DeltaProduct (`0 < l`): inserting an identity write
step (`a = 1, β = 0`) leaves recurrent state `S` and every downstream softmax distribution
identically unchanged (`klSoftmax = 0`). -/
theorem paddedWrite {m n l : ℕ} (S : Fin m → Fin n → ℝ) (k : Fin n → ℝ) (v : Fin m → ℝ)
    (read : (Fin m → Fin n → ℝ) → RVec l) (hl : 0 < l) :
    klSoftmax (read S) (read (deltaStep 1 0 k v S)) = 0 := by
  have e : deltaStep 1 0 k v S = S := by
    funext i j
    simp [deltaStep]
  rw [e, zeroKLIffShift hl]
  exact shiftEquivalence.refl _

/-- Deterministic conditional-survival speculative emission sum `1 + ∑_{j < D} ∏_{i ≤ j} p i` for
draft depth `D` and step acceptance probabilities `p`. -/
noncomputable def emitted (D : ℕ) (p : ℕ → ℝ) : ℝ :=
  1 + ∑ j ∈ range D, ∏ i ∈ range (j + 1), p i

/-- PH14 — Exact two-sided depth-`D` speculative emission envelope: for per-step acceptance
probabilities `p i` sandwiched by `0 ≤ b i ≤ p i ≤ 1` (`i < D`), proves
`emitted D b ≤ emitted D p ≤ 1 + D`. -/
theorem draftEnvelope (D : ℕ) (p b : ℕ → ℝ)
    (hb : ∀ i < D, 0 ≤ b i) (hl : ∀ i < D, b i ≤ p i) (hu : ∀ i < D, p i ≤ 1) :
    emitted D b ≤ emitted D p ∧ emitted D p ≤ 1 + D := by
  have h (j : ℕ) (hj : j ∈ range D) (i : ℕ) (hi : i ∈ range (j + 1)) : i < D := by
    simp only [mem_range] at hj hi
    omega
  unfold emitted
  constructor
  · exact add_le_add le_rfl
      (sum_le_sum fun j hj =>
        prod_le_prod₀ (fun i hi => hb i (h j hj i hi)) (fun i hi => hl i (h j hj i hi)))
  · have hh : ∀ j ∈ range D,
        (∏ i ∈ range (j + 1), p i) ≤ ∏ _i ∈ range (j + 1), (1 : ℝ) :=
      fun j hj => prod_le_prod₀
        (fun i hi => (hb i (h j hj i hi)).trans (hl i (h j hj i hi)))
        (fun i hi => hu i (h j hj i hi))
    simpa using add_le_add (le_refl (1 : ℝ)) (sum_le_sum hh)

/-- PH15 — Exact single-token speculative acceptance overlap, TV identity, Pinsker KL lower bound,
and unit upper bound connecting Modules `#34` (`mtp_prob_overlap_bounds`) and `#36`
(`mtpAcceptance`) for strictly positive normalized distributions `prob p`, `prob q`. -/
theorem draftToken {n : ℕ} (p q : RVec n) (hp : prob p) (hq : prob q) :
    let a := ∑ i, min (p i) (q i)
    a = 1 - (∑ i, |p i - q i|) / 2 ∧
    max 0 (1 - Real.sqrt (divg p q / 2)) ≤ a ∧
    a ≤ 1 := by
  have h := NemoChonkNano.mtp_prob_overlap_bounds p q
    (fun i => (hp.1 i).le) (fun i => (hq.1 i).le) hp.2 hq.2
  exact ⟨h.1, max_le h.2.1 (Qwen38FlashNext.mtpAcceptance p q hp.1 hq.1 hp.2 hq.2), h.2.2⟩

/-- PH16 — Exact necessary and sufficient zero-stall asynchronous SSD/RAM prefetch condition for any
`V72.Port`: `V72.fits s ↔ V72.cap s` and exact minimum overlap depth
`max s.m (ssdCeil (s.A + ssdCeil s.k s.Q * s.τ) s.g) ≤ s.j`. -/
theorem ports (s : V72.Port) :
    (V72.fits s ↔ V72.cap s) ∧
    (V72.fits s ↔ max s.m (ssdCeil (s.A + ssdCeil s.k s.Q * s.τ) s.g) ≤ s.j) := by
  have h := ssd_prefetch_iff s.m s.j s.A s.k s.Q s.τ s.g s.hQ s.ht s.hg
  exact ⟨and_congr_right' h.2.2, h.2.1⟩

/-- PH17 — Exact Zipf top-`C` static RAM pinning optimality (`0 ≤ α, 0 < C ≤ M`) and two-sided
integral tail-mass enclosure (`F (M + 1) - F (C + 1) ≤ T ≤ F M - F C`) connecting Module #36
(`pleTopCPinning`) and `DeepSeekAndHealingBoundsV71` (`V71.ssd_static_topC`). -/
theorem pinEnvelope {α : ℝ} (ha : 0 ≤ α) {C M : ℕ} (hc : 0 < C) (hm : C ≤ M)
    (S : Finset ℕ) (hs : S ⊆ range M) (hk : S.card ≤ C) :
    let w := fun i : ℕ => ((i : ℝ) + 1) ^ (-α)
    let T := ∑ i ∈ Ico C M, w i
    let Z := ∑ i ∈ range M, w i
    let F := zipfPrimitive α
    T / Z ≤ (∑ i ∈ range M \ S, w i) / Z ∧
    F (M + 1) - F (C + 1) ≤ T ∧
    T ≤ F M - F C :=
  ⟨(Qwen38FlashNext.pleTopCPinning ha hc hm S hs hk).2,
    (ssd_static_topC ha hc hm S hs hk).2.2⟩

/-! ### Section 5: Multi-Objective Pareto Separation & Protected Skill Transport (`PH18`–`PH33`) -/

/-- Five-component minimization objective vector `(kl, prefill_flops, decode_flops, state_bytes,
train_bytes)`. -/
abbrev Objective := Fin 5 → ℝ

/-- Componentwise weak dominance (`∀ i, x i ≤ y i`) on five-objective minimization vectors. -/
def WeaklyDominates (x y : Objective) : Prop :=
  ∀ i, x i ≤ y i

/-- Strict Pareto dominance: weakly dominates on every coordinate and strictly improves at least one
coordinate. -/
def ParetoDominates (x y : Objective) : Prop :=
  WeaklyDominates x y ∧ ∃ i, x i < y i

/-- Global Pareto optimality of `x` in feasible objective set `F`: `x ∈ F` and no `y ∈ F` strictly
Pareto-dominates `x`. -/
def ParetoOptimal (F : Set Objective) (x : Objective) : Prop :=
  x ∈ F ∧ ∀ y ∈ F, ¬ ParetoDominates y x

/-- PH18 — Strict improvement on any single coordinate `i : Fin 5` (`x i < y i`) immediately
rules out both weak dominance and strict Pareto dominance of `y` over `x`. -/
theorem separated {x y : Objective} (i : Fin 5) (h : x i < y i) :
    ¬ WeaklyDominates y x ∧ ¬ ParetoDominates y x :=
  ⟨fun w => (not_le.mpr h) (w i), fun w => (not_le.mpr h) (w.1 i)⟩

/-- PH19 — Ablation I separation (pure finite-state recurrence `L_ret = 0`): for `1 < n`, any
finite-state encoder `enc : X → S` with `card S < card X` on a family of pairwise distinct teacher
softmax distributions incurs strictly positive KL on at least one context `x`. -/
theorem recallGap {X S : Type} [Fintype X] [Fintype S] {n : ℕ} (hn : 1 < n)
    (enc : X → S) (read : S → RVec n) (z : X → RVec n)
    (sep : ∀ x y, x ≠ y → ∃ i, 0 < |softmaxVec (z x) i - softmaxVec (z y) i|)
    (small : Fintype.card S < Fintype.card X) :
    ∃ x, 0 < klSoftmax (z x) (read (enc x)) := by
  obtain ⟨x, i, hi⟩ :=
    OneShotQwen25Dense.collision enc (fun s => softmaxVec (read s))
      (fun y => softmaxVec (z y)) 0 (by simpa using sep) small
  obtain ⟨a, b, c, d, h⟩ := OneShotQwen25Dense.klSoftmax_ge_binary_event hn (z x) (read (enc x)) i
  have e := (OneShotQwen25Dense.binary_kl_event_floor a b c d).trans h
  rw [abs_sub_comm] at hi
  exact ⟨x, lt_of_lt_of_le (mul_pos (by norm_num) (sq_pos_of_ne_zero (abs_pos.mp hi))) e⟩

/-- PH20 — Ablation III operator-level separation (rank-1-only vs rank-3 DeltaProduct): for any
rank-1 update `u vᵀ` on `ℝ³`, there exists a unit vector `x` (`normSq x = 1`) with squared residual
`1 ≤ normSq (x - ⟨v, x⟩ u)`, instantiated from Module #34's `gdp_rank3_to_rank1_constructive_lower`. -/
theorem rankGap (u v : Fin 3 → ℝ) :
    ∃ x : Fin 3 → ℝ, normSq x = 1 ∧ 1 ≤ normSq (fun i => x i - dot v x * u i) := by
  obtain ⟨x, hx, _, h⟩ :=
    NemoChonkNano.gdp_rank3_to_rank1_constructive_lower (fun _ => 1) u v zero_le_one le_rfl
  exact ⟨x, hx, by simpa using h⟩

/-- PH21 — Real-valued MoE routing arithmetic crossover (supporting Ablation VI): for `0 < d` and
`E < (E - K) * w`, sparse routed MoE FLOPs `2 * d * E + 2 * K * d * w` strictly beat dense
all-expert FLOPs `2 * E * d * w` (`ActiveComputeAndMoE.routed_speedup_iff`). Concrete natural-number
separation on `v80ParetoHubCanonical` vs `ablateDenseFFN` is proved separately in
`ablationLedger` and `canonicalAblationPareto`. -/
theorem routeGap {d E K w : ℝ} (hd : 0 < d) (h : E < (E - K) * w) :
    2 * d * E + 2 * K * d * w < 2 * E * d * w :=
  (routed_speedup_iff hd E K w).mpr h

/-- PH22 — Ablation IV scalar separation (tied vs untied optimum): for distinct optima `a ≠ b`,
every shared scalar `c` incurs strictly positive penalty `0 < (a - b)^2 / 2 ≤ (c - a)^2 + (c - b)^2`. -/
theorem tiedGap (a b c : ℝ) (h : a ≠ b) :
    0 < (a - b) ^ 2 / 2 ∧ (a - b) ^ 2 / 2 ≤ (c - a) ^ 2 + (c - b) ^ 2 :=
  ⟨div_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr h)) (by norm_num),
    by nlinarith [sq_nonneg (2 * c - a - b)]⟩

/-- PH23 — Hub-mediated protected cross-architecture skill porting combining Module #37's
`protectedProjectionMinimum` (`UR18`), `baseKernelZeroKL` (`UR25`), and `losslessAffinePortIff`
(`UR29`): given `0 < n`, strictly positive weights `ws, wb`, a `ker B` projector `P` (`B * P = 0`
and `∀ x, B.mulVec x = 0 → P.mulVec x = x`), supplied exact finite skill/base Fisher identities,
and projected normal equations `(A * P)ᵀ (y - (A * P) d) = 0`, proves global `IsLeast` protected
skill optimality at `P d`, exact zero weighted base KL at `P d`, and the exact simultaneous
zero-skill / zero-base portability equivalence `↔ ∃ t, (A * P) t = y`. -/
theorem protectedPort {s b n m k p : ℕ} (hn : 0 < n)
    (A : Rect m p) (B : Rect k p) (P : Rect p p) (y : RVec m)
    (ws : RVec s) (wb : RVec b) (Z : Rect s n) (X : Rect b n)
    (u : RVec p → Rect s n) (v : RVec p → Rect b n)
    (hs : ∀ i, 0 < ws i) (hb : ∀ i, 0 < wb i)
    (h0 : B * P = 0) (hf : ∀ x, B.mulVec x = 0 → P.mulVec x = x)
    (ha : ∀ x, skillCost A y x = ∑ i, ws i * softmaxVar (Z i) (u x i))
    (hc : ∀ x, baseCost B x = ∑ i, wb i * softmaxVar (X i) (v x i))
    (d : RVec p) (hd : (A * P).transpose.mulVec (y - (A * P).mulVec d) = 0) :
    IsLeast {r : ℝ | ∃ x, B.mulVec x = 0 ∧ r = skillCost A y x}
      (skillCost A y (P.mulVec d)) ∧
    weightedKL wb X (X + v (P.mulVec d)) = 0 ∧
    ((∃ x, weightedKL ws Z (Z + u x) = 0 ∧ weightedKL wb X (X + v x) = 0) ↔
      ∃ t, (A * P).mulVec t = y) := by
  obtain ⟨h, hx, he⟩ := protectedProjectionMinimum A B P y d h0 hf hd
  exact ⟨he.symm ▸ h,
    (baseKernelZeroKL hn wb B (P.mulVec d) X (v (P.mulVec d)) hb (hc _)).mp hx,
    losslessAffinePortIff hn A B P y ws wb Z X u v hs hb h0 hf ha hc⟩

/-- Stage width `t (i + 1) - t i` extracted from a cumulative 4-stage schedule `t : Fin 5 → ℕ`. -/
def stageWidth (t : Fin 5 → ℕ) (i : Fin 4) : ℕ :=
  t i.succ - t i.castSucc

/-- Monotone feasibility predicate on a cumulative 4-stage width schedule `t : Fin 5 → ℕ`. -/
def widthFeasible (t : Fin 5 → ℕ) : Prop :=
  ∀ i : Fin 4, t i.castSucc ≤ t i.succ

/-- Uniformity predicate: all four stage widths of `t : Fin 5 → ℕ` coincide. -/
def isUniformSchedule (t : Fin 5 → ℕ) : Prop :=
  ∀ i j : Fin 4, stageWidth t i = stageWidth t j

/-- Nonuniformity predicate: at least two stages of `t : Fin 5 → ℕ` have distinct widths. -/
def isNonuniformSchedule (t : Fin 5 → ℕ) : Prop :=
  ∃ i j : Fin 4, stageWidth t i ≠ stageWidth t j

/-- Cumulative partial-sum schedule `k ↦ ∑_{j < k} target j` for a 4-stage width profile
`target : Fin 4 → ℕ`. -/
def cumSchedule (target : Fin 4 → ℕ) (k : Fin 5) : ℕ :=
  ∑ j ∈ range k.val, if h : j < 4 then target ⟨j, h⟩ else 0

/-- Per-stage quadratic tracking distortion `((b : ℝ) - (a : ℝ) - (target i : ℝ)) ^ 2` for stage
`i` transitioning between cumulative widths `a` and `b`. -/
noncomputable def widthCost (target : Fin 4 → ℕ) (i : Fin 4) (a b : ℕ) : ℝ :=
  ((b : ℝ) - (a : ℝ) - (target i : ℝ)) ^ 2

/-- PH24 — Ablation V iso-budget uniform-vs-nonuniform 4-stage FFN width separation: for any
genuinely nonuniform 4-stage target profile `target : Fin 4 → ℕ` (`∃ i j, target i ≠ target j`),
the cumulative schedule `s := cumSchedule target` is feasible, starts at `0`, ends at total budget
`∑ i, target i`, is strictly nonuniform (`isNonuniformSchedule s`), achieves the global `IsLeast`
minimum `0` over all feasible schedules sharing that exact total budget (via Module #34's
`dense_width_dp_optimal`), and strictly beats every feasible uniform schedule `q` with quantitative
gap `0 = f s < 1 ≤ f q`. -/
theorem widthGap (target : Fin 4 → ℕ) (hnon : ∃ i j : Fin 4, target i ≠ target j) :
    let s := cumSchedule target
    let f := fun t : Fin 5 → ℕ => ∑ i : Fin 4, widthCost target i (t i.castSucc) (t i.succ)
    widthFeasible s ∧
    s 0 = 0 ∧
    s (Fin.last 4) = ∑ i : Fin 4, target i ∧
    isNonuniformSchedule s ∧
    f s = 0 ∧
    IsLeast {v : ℝ | ∃ t : Fin 5 → ℕ,
      widthFeasible t ∧ t 0 = 0 ∧ t (Fin.last 4) = ∑ i : Fin 4, target i ∧ v = f t} (f s) ∧
    (∀ q : Fin 5 → ℕ, widthFeasible q → isUniformSchedule q → 1 ≤ f q ∧ f s < f q) := by
  intro s f
  have hstep : ∀ i : Fin 4, s i.succ = s i.castSucc + target i := by
    intro i
    simp [s, cumSchedule, Fin.val_succ, Fin.val_castSucc, sum_range_succ, i.isLt]
  have hsFeas : widthFeasible s := fun i => by rw [hstep i]; exact Nat.le_add_right _ _
  have hs0 : s 0 = 0 := by simp [s, cumSchedule]
  have hs4 : s (Fin.last 4) = ∑ i : Fin 4, target i := by
    simp only [s, cumSchedule, Fin.val_last, ← Fin.sum_univ_eq_sum_range]
    exact sum_congr rfl fun i _ => by simp [i.isLt]
  have hsW : ∀ i : Fin 4, stageWidth s i = target i := by
    intro i
    simp [stageWidth, hstep i]
  have hsNon : isNonuniformSchedule s := by
    obtain ⟨i, j, hij⟩ := hnon
    exact ⟨i, j, by simpa [hsW] using hij⟩
  have hcz : ∀ i : Fin 4, widthCost target i (s i.castSucc) (s i.succ) = 0 := by
    intro i
    simp [widthCost, hstep i]
  have hfs : f s = 0 := by
    simp [f, hcz]
  have hleast : IsLeast {v : ℝ | ∃ t : Fin 5 → ℕ,
      widthFeasible t ∧ t 0 = 0 ∧ t (Fin.last 4) = ∑ i : Fin 4, target i ∧ v = f t} (f s) := by
    have hdp := NemoChonkNano.dense_width_dp_optimal (widthCost target)
      (fun _ a b => a ≤ b) (fun _ _ => 0) s
      (fun i a b _ => by simp [widthCost, sq_nonneg])
      hsFeas (fun i => by simp [hcz i])
    have hs4' : s 4 = ∑ i : Fin 4, target i := hs4
    simpa [widthFeasible, hs0, hs4', f] using hdp
  refine ⟨hsFeas, hs0, hs4, hsNon, hfs, hleast, fun q hqFeas hqUnif => ?_⟩
  let u := stageWidth q 0
  have hne : ∃ k : Fin 4, u ≠ target k := by
    obtain ⟨i, j, hij⟩ := hnon
    by_cases hi : u = target i
    · exact ⟨j, fun hj => hij (hi.symm.trans hj)⟩
    · exact ⟨i, hi⟩
  obtain ⟨k, hk⟩ := hne
  have hqdiff : (q k.succ : ℝ) - (q k.castSucc : ℝ) = (u : ℝ) := by
    have hle : q k.castSucc ≤ q k.succ := hqFeas k
    have hwk : q k.succ - q k.castSucc = u := hqUnif k 0
    have hnat : q k.succ = q k.castSucc + u := by omega
    rw [hnat, Nat.cast_add]
    ring
  have hge1 : (1 : ℝ) ≤ widthCost target k (q k.castSucc) (q k.succ) := by
    unfold widthCost
    rw [hqdiff]
    rcases Nat.lt_or_gt_of_ne hk with hlt | hgt
    · have hle : (u : ℝ) + 1 ≤ (target k : ℝ) := by exact_mod_cast hlt
      nlinarith
    · have hle : (target k : ℝ) + 1 ≤ (u : ℝ) := by exact_mod_cast hgt
      nlinarith
  have hsum : (1 : ℝ) ≤ f q := by
    calc
      (1 : ℝ) ≤ widthCost target k (q k.castSucc) (q k.succ) := hge1
      _ ≤ ∑ i : Fin 4, widthCost target i (q i.castSucc) (q i.succ) :=
        single_le_sum (f := fun i : Fin 4 => widthCost target i (q i.castSucc) (q i.succ))
          (fun i _ => sq_nonneg _) (mem_univ k)
  exact ⟨hsum, by linarith⟩

/-- PH25 — Ablation II separation (pure dense causal attention): for every `T ≥ 4096`, charged
static dyadic retrieval strictly beats dense causal pair count `charged T < dense T` with exact
quadratic identity `2 * dense T = T * (T + 1)`. -/
theorem denseGap (T : ℕ) (h : 4096 ≤ T) :
    charged T < dense T ∧ 2 * dense T = T * (T + 1) :=
  ⟨(charged_crossover T h).2, dense_eq T⟩

/-- PH26 — Exact zero-KL embedding of group-constant attention (`GroupedPaged.mix` vs
`GroupedPaged.grouped`) through any readout map `read : E → RVec n` (`0 < n`). -/
theorem groupedPort {m g n : ℕ} {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (I : Fin m → Fin g) (a : RVec g) (v : Fin m → E) (read : E → RVec n) (hn : 0 < n) :
    klSoftmax (read (GroupedPaged.mix (fun i => a (I i)) v))
      (read (GroupedPaged.grouped I a v)) = 0 := by
  rw [GroupedPaged.grouped_eq, zeroKLIffShift hn]
  exact shiftEquivalence.refl _

/-- PH27 — Hub spectral skill-isolation interface combining Module #37's `whitenedRayleigh` (`UR15`)
and `kyFanIsolation` (`UR16`): bounds the generalized Rayleigh quotient `quad M x / quad H x ≤ μ j`
for every `x ≠ 0` and bounds every orthonormal `r`-frame (`r ≤ S.card`) trace on `C = Lᵀ M L` by
`∑ i ∈ S, μ i`, with exact attainment at width `S.card`. -/
theorem spectralPort {n : ℕ} (M H L Linv U : Rect n n) (μ : RVec n) (j : Fin n)
    (hL : L.transpose * H * L = 1) (hr : L * Linv = 1) (hu : U.transpose * U = 1)
    (he : (L.transpose * M * L) * U = U * Matrix.diagonal μ) (hj : ∀ i, μ i ≤ μ j)
    (S : Finset (Fin n)) (τ : ℝ) (ht : 0 ≤ τ)
    (hi : ∀ i ∈ S, τ ≤ μ i) (ho : ∀ i ∉ S, μ i ≤ τ) :
    let C := L.transpose * M * L
    (∀ x, x ≠ 0 → 0 < quad H x ∧ quad M x / quad H x ≤ μ j) ∧
    (∀ {r : ℕ} (Y : Rect n r), Y.transpose * Y = 1 → r ≤ S.card →
      Matrix.trace (Y.transpose * C * Y) ≤ ∑ i ∈ S, μ i) ∧
    (∃ Y : Rect n S.card, Y.transpose * Y = 1 ∧
      Matrix.trace (Y.transpose * C * Y) = ∑ i ∈ S, μ i) :=
  ⟨(whitenedRayleigh M H L Linv U μ j hL hr hu he hj).1,
    kyFanIsolation _ U μ S τ hu he ht hi ho⟩

/-- PH28 — Strictly positive finite-remainder joint overlap obstruction (`0 < normSq e`) via
Module #37's `jointOverlapFloor` (`UR26`), whenever the orthogonal dual lower witness strictly
exceeds the remainder radius `ρ`. -/
theorem jointGap {m n : ℕ} (D : Rect m n) (y w e r : RVec m) (x : RVec n) (ρ : ℝ)
    (hw : D.transpose.mulVec w = 0) (he : e = y - D.mulVec x + r)
    (hr : Real.sqrt (normSq r) ≤ ρ)
    (hg : ρ < Real.sqrt (max 0 (2 * dotProduct w y - normSq w))) :
    0 < normSq e :=
  lt_of_lt_of_le (pow_pos (lt_max_of_lt_right (sub_pos.mpr hg)) 2)
    (jointOverlapFloor D y w e r x ρ hw he hr)

/-- PH29 — Strictly positive rank-bounded skill-increment KL obstruction (`0 < ∑ i, klSoftmax`)
via Module #37's `incrementRankFloor` (`UR27`), whenever the discarded centered singular-energy
tail `∑_{j ∉ s} σ_j(center (T - Z))²` is strictly positive. -/
theorem spectralGap {m n : ℕ} (hn : 0 < n) (T Z S : Rect m n) (s : Finset (Fin n))
    (τ p R : ℝ) (ht : 0 ≤ τ) (hp : 0 < p)
    (hm : ∀ i j, p ≤ softmaxVec (T i) j) (hd : ∀ i, diamLe (S i - T i) R)
    (hi : ∀ j ∈ s, τ ≤ svdSingVal (center (T - Z)) j ^ 2)
    (ho : ∀ j ∉ s, svdSingVal (center (T - Z)) j ^ 2 ≤ τ)
    (hr : (center (S - Z)).rank ≤ s.card)
    (h : 0 < ∑ j ∈ sᶜ, svdSingVal (center (T - Z)) j ^ 2) :
    0 < ∑ i, klSoftmax (T i) (S i) := by
  have hφ : 0 < phi (-R) := by
    unfold phi
    apply intervalIntegral.integral_pos (by norm_num)
    · fun_prop
    · intro t ht'
      exact mul_nonneg (sub_nonneg.mpr ht'.2) (Real.exp_pos _).le
    · exact ⟨0, ⟨le_rfl, zero_le_one⟩, by simp⟩
  exact lt_of_lt_of_le (mul_pos (mul_pos hφ hp) h)
    (incrementRankFloor hn T Z S s τ p R ht hp hm hd hi ho hr)

/-- PH30 — Observable quotient gauge interface combining Module #37's `centerSpectrum` (`UR04`) and
`fisherShift` (`UR03`) (`0 < n`): invariance of centered singular values under rowwise shifts and
of Fisher variance under independent base and perturbation shifts. -/
theorem gaugePort {m n : ℕ} (hn : 0 < n) (Z : Rect m n) (c : RVec m) (a b : ℝ) (z u : RVec n) :
    let Y : Rect m n := Matrix.of fun i j => c i + Z i j
    svdSingVal (center Y) = svdSingVal (center Z) ∧
    softmaxVar (fun i => a + z i) (fun i => b + u i) = softmaxVar z u :=
  ⟨(centerSpectrum hn Z c).2, fisherShift hn z u a b⟩

/-- PH31 — Matrix two-metric tied-vocabulary Schur optimum and strict separation over untied
`(a, b)`: under `PSD P`, `PSD Q`, and `(P + Q) d = P (a - b)`, proves `IsLeast` tied optimum `g`
(`tiedPenalty`) and strict untied dominance `L a b < L c c` for every tied `c` whenever `0 < g`. -/
theorem vocabGap {n : ℕ} (P Q : Rect n n) (a b d : RVec n)
    (hp : PSD P) (hq : PSD Q) (hd : (P + Q).mulVec d = P.mulVec (a - b)) :
    let L := fun x y => quad P (x - a) + quad Q (y - b)
    let g := quad P (a - b) - dotProduct d (P.mulVec (a - b))
    IsLeast {r : ℝ | ∃ c, r = L c c} g ∧ (0 < g → ∀ c, L a b < L c c) := by
  intro L g
  have h := tiedPenalty P Q a b d hp.1 hq.1 hp.2 hq.2 hd
  refine ⟨h, fun hg c => ?_⟩
  have he : L a b = 0 := by simp [L, quad]
  rw [he]
  exact hg.trans_le (h.2 ⟨c, rfl⟩)

/-- PH32 — Strict untied feasible-set improvement (`u < g`) over any tied optimum `g` (`ht`
certifies `g` as the tied optimum on `A ∩ B` for direct regression instantiation of Module #36's
`untiedFeasibleDominance`) whenever an untied feasible pair `(x, y) ∈ A × B` beats `g`. -/
theorem untie {α : Type} (A B : Set α) (L : α → α → ℝ) (g u : ℝ)
    (ht : IsLeast {v | ∃ e ∈ A ∩ B, v = L e e} g)
    (hu : IsLeast {v | ∃ x ∈ A, ∃ y ∈ B, v = L x y} u)
    (h : ∃ x ∈ A, ∃ y ∈ B, L x y < g) :
    u < g :=
  ((Qwen38FlashNext.untiedFeasibleDominance A B L).2 g u ht hu).2 h

/-- PH33 — Joint expert-permutation and positive Clamped-`ReLU²` scale-transport invariance
(`0 < a`) combining Module #37's `expertPermutation` (`UR07`) and `clampScaleTransport` (`UR06`). -/
theorem expertGauge {ι : Type} [Fintype ι] (π : Equiv.Perm ι) (w x : ι → ℝ)
    (C a : ℝ) (ha : 0 < a) :
    let f := NemoChonkNano.clampedReLUSq
    (∑ i, (w (π i) / a ^ 2) * f (a * C) (a * x (π i))) = ∑ i, w i * f C (x i) := by
  intro f
  have h := expertPermutation π w (fun i => f C (x i))
  simp only [smul_eq_mul] at h
  rw [← h]
  apply sum_congr rfl
  intro i _
  dsimp [f]
  rw [clampScaleTransport C _ a ha]
  field_simp

/-! ### Section 6: Resource Meter, Master Hub Certificate & Positive-Price Pareto Optimality (`PH34`–`PH36`) -/

/-- Exact arithmetic-operation schedule count for one rank-`p` WY-fused DeltaProduct head of key/value
dimensions `(a, b)`. -/
def wy (p a b : ℕ) : ℕ :=
  a * b + 4 * p * a * b + 2 * p * b + Nat.choose p 2 * (2 * a + 1 + 2 * b) + 2 * a * b

/-- Per-token fixed arithmetic charge across `H`'s nested lexicon head/tails, DeltaProduct heads,
and MoE/dense feature banks. -/
def fixedOps (H : HubSpec) : ℕ :=
  let r := (H.tails.headD (0, 0)).2
  let lex := H.head * H.d + H.d * r + tally (fun z => z.1 * z.2) H.tails
  2 * lex +
    tally (fun x : Op => match x with
      | .delta p n a b => n * wy p a b
      | .readKV _ => 0
      | .feature f =>
        let m := if f.square then 2 else 3
        let router := if f.experts = 1 then 0 else H.d * f.experts
        2 * (router + m * f.width * (f.live * f.latent + f.shared * H.d))) H.ops

/-- Explicit workload/deployment resource meter: externally supplied non-negative prices (`other`,
retrieval-group price `group + 1`, dyadic node-build charge `build`, per-token KV `row` bytes,
per-node `node` bytes, auxiliary `extra` inference bytes, resident/active `weights` bytes,
trainable `params`) plus asynchronous external transfer port `io`. Note that `Meter` fields are
supplied deployment accounting inputs rather than derived from `H.tied`, `H.rails`, `H.tables`, or
`Path` tags. -/
structure Meter where
  /-- Additional per-token fixed arithmetic operations beyond `fixedOps H`. -/
  other : ℕ
  /-- Per-group retrieval price minus one (so effective group price `group + 1` is positive). -/
  group : ℕ
  /-- Charged group equivalents per dyadic tree node (applied conservatively per reserved tree slot
  in `chargedWith` for prefill, and per incremental node closure `closures` for decode). -/
  build : ℕ
  /-- Per-token exact KV row bytes stored in each bank. -/
  row : ℕ
  /-- Per-node dyadic summary bytes stored in each bank arena. -/
  node : ℕ
  /-- Auxiliary inference scratch/buffer bytes independent of bank count. -/
  extra : ℕ
  /-- Resident or active parameter weight bytes charged to inference memory. -/
  weights : ℕ
  /-- Trainable parameter count charged to optimizer and weight/gradient training memory. -/
  params : ℕ
  /-- Asynchronous SSD/RAM prefetch port parameters. -/
  io : V72.Port

/-- Two-sided affine natural-number enclosure `b + a * l ≤ b + a * x ≤ b + a * u`. -/
def spanN (b a l x u : ℕ) : Prop :=
  b + a * l ≤ b + a * x ∧ b + a * x ≤ b + a * u

private theorem scaled {l x u : ℕ} (b a : ℕ) (hl : l ≤ x) (hu : x ≤ u) :
    spanN b a l x u :=
  ⟨Nat.add_le_add_left (Nat.mul_le_mul_left a hl) b,
    Nat.add_le_add_left (Nat.mul_le_mul_left a hu) b⟩

/-- Combined six-component two-sided static-dyadic resource certificate for `HubSpec` `H` under
`Meter` `q` at prefix length `T = m + 1`, batch size `M`, and draft acceptance bounds `b, p`:
prefill ops (conservative reserved-slot `chargedWith`), decode ops (incremental `closures`),
uniform bank-scaled inference KV+recurrent+weight memory, optimizer+logit-tile training memory,
async prefetch capacity equivalence (`V72.fits q.io ↔ V72.cap q.io`), and depth-`H.draft`
speculative emission bounds. `H` enters through `fixedOps H`, `nt H`, `state H`, `H.banks`, `H.o6`,
`H.chunk`, `H.vocab`, and `H.draft`. -/
def ResourceBounds (H : HubSpec) (q : Meter) (m M : ℕ) (p b : ℕ → ℝ) : Prop :=
  let T := m + 1
  let a := nt H * (q.group + 1)
  let f := fixedOps H + q.other
  let k := q.build
  let s :=
    (if H.o6 then atgStateBytes q.params else adamStateBytes q.params) + 4 * q.params
  spanN (T * f) a
    (T / 2 * (10 * Nat.log 2 (pages (T / 2))))
    (chargedWith k T)
    (T * (G T + (k + 7) / 8)) ∧
  spanN f a
    (10 * Nat.log 2 (pages T))
    (cost T + k * closures (depth T) m)
    (275 + (30 + k) * depth T) ∧
  spanN (state H + q.extra + q.weights) H.banks
    (T * q.row + T / 16 * q.node)
    (memory T q.row q.node)
    (T * q.row + 2 * (T / 16) * q.node) ∧
  (s + 4 * M ≤ s + 4 * M * H.chunk ∧ s + 4 * M * H.chunk < s + 4 * M * H.vocab) ∧
  (V72.fits q.io ↔ V72.cap q.io) ∧
  emitted H.draft b ≤ emitted H.draft p ∧
  emitted H.draft p ≤ 1 + H.draft

/-- PH34 — Simultaneous two-sided resource certificate (`ResourceBounds H q m M p b`) for any
structurally ready specification (`ready H = true`), positive batch size `0 < M`, and draft
acceptance bounds `0 ≤ b i ≤ p i ≤ 1` (`i < H.draft`). -/
theorem resourceEnvelope (H : HubSpec) (q : Meter) (m M : ℕ) (p b : ℕ → ℝ)
    (hready : ready H = true) (hm : 0 < M)
    (hb : ∀ i < H.draft, 0 ≤ b i) (hl : ∀ i < H.draft, b i ≤ p i)
    (hu : ∀ i < H.draft, p i ≤ 1) :
    ResourceBounds H q m M p b := by
  obtain ⟨hc, hv⟩ := readyChunkBounds hready
  obtain ⟨f, g, j⟩ := treeEnvelope q.build (m + 1)
  have x := stepEnvelope q.build m
  have y := slotSandwich (m + 1) q.row q.node
  have z := tileLedger hm hc hv
  exact ⟨scaled _ _ (f.trans g) j,
    scaled _ _ x.1 x.2,
    scaled _ _ y.1 y.2,
    ⟨Nat.add_le_add_left z.1 _, Nat.add_lt_add_left z.2 _⟩,
    (ports q.io).1,
    draftEnvelope H.draft p b hb hl hu⟩

/-- Indexed `L + 1` terminal logit perturbation sources produced by backward-composed suffix
propagation `P` through additive readout `W` (`0` = initial error, `i + 1` = stage `i` defect +
remainder). -/
noncomputable def sources {E : Type} [AddCommGroup E] {n : ℕ}
    (L : ℕ) (P : ℕ → E →+ E) (e d r : ℕ → E) (W : E →+ RVec n) :
    Fin (L + 1) → RVec n :=
  Fin.cases (W (P 0 (e 0))) (fun i : Fin L => W (P (i.val + 1) (d i.val + r i.val)))

/-- PH35 — Master Chord v8.0 Hub Conditional Accuracy + Resource Certificate Schema: for any
structurally ready `HubSpec` (`ready H = true`), simultaneously proves `ResourceBounds H q t₀ M p b`,
the exact signed Fisher covariance Gram (`suffixSourceGram`, `UR11`) over externally supplied
execution-linearization witnesses `(J, P, e, d, r, W, Z)` of length `H.ops.length` and logit
dimension `H.vocab`, the weighted lower Fisher sandwich, and the minimum of the weighted
`unifiedFisherCap` (`UR09`) and `weightedSkillCertificate` (`UR24`) upper bounds across all `m + 1`
observations with arbitrary nonnegative weights `0 ≤ w i`. -/
theorem masterHub {E : Type} [AddCommGroup E] {m : ℕ}
    (H : HubSpec) (q : Meter) (t₀ M : ℕ) (p b : ℕ → ℝ)
    (hready : ready H = true) (hm : 0 < M)
    (hb : ∀ i < H.draft, 0 ≤ b i) (hl : ∀ i < H.draft, b i ≤ p i)
    (hu : ∀ i < H.draft, p i ≤ 1)
    (J P : Fin (m + 1) → ℕ → E →+ E) (e d r : Fin (m + 1) → ℕ → E)
    (W : E →+ RVec H.vocab) (Z : Rect (m + 1) H.vocab)
    (w R ρ : RVec (m + 1)) (t : Fin (m + 1) → RVec H.vocab)
    (he : ∀ i j, j < H.ops.length → e i (j + 1) = J i j (e i j) + d i j + r i j)
    (hp : ∀ i j, j < H.ops.length → ∀ x, P i j x = P i (j + 1) (J i j x))
    (hi : ∀ i x, P i H.ops.length x = x)
    (hw : ∀ i, 0 ≤ w i) (hr : ∀ i, 0 < R i)
    (hd : ∀ i, diamLe (W (e i H.ops.length) + t i) (R i))
    (ht : ∀ i, Real.sqrt (softmaxVar (Z i) (t i)) ≤ ρ i) :
    ResourceBounds H q t₀ M p b ∧
    let a := fun i => sources H.ops.length (P i) (e i) (d i) (r i) W
    let u := fun i => W (e i H.ops.length) + t i
    let K := ∑ i, w i * klSoftmax (Z i) (Z i + u i)
    (∀ i, softmaxVar (Z i) (W (e i H.ops.length)) =
      ∑ j, ∑ k, covar (Z i) (a i j) (a i k)) ∧
    (∑ i, w i * (phi (-R i) * softmaxVar (Z i) (u i))) ≤ K ∧
    K ≤ min
      (∑ i, w i *
        min (phi (R i) * softmaxVar (Z i) (u i))
          (Real.log ((Real.exp (R i) - 1) / R i) - 1 + R i / (Real.exp (R i) - 1)))
      (∑ i, w i * (phi (R i) *
        (Real.sqrt (∑ j, ∑ k, covar (Z i) (a i j) (a i k)) + ρ i) ^ 2)) := by
  obtain ⟨hc, hv⟩ := readyChunkBounds hready
  refine ⟨resourceEnvelope H q t₀ M p b hready hm hb hl hu, ?_⟩
  have hn := hc.trans hv
  intro a u K
  have hs (i : Fin (m + 1)) : W (e i H.ops.length) = ∑ j, a i j := by
    rw [terminalUnroll H.ops.length (J i) (P i) (e i) (d i) (r i) (he i) (hp i) (hi i),
      map_add, map_sum, Fin.sum_univ_succ]
    simp only [a, sources, Fin.cases_zero, Fin.cases_succ]
    congr 1
    exact (Fin.sum_univ_eq_sum_range
      (fun j => W (P i (j + 1) (d i j + r i j))) H.ops.length).symm
  have hc' (i : Fin (m + 1)) := unifiedFisherCap hn (Z i) (u i) (R i) (hr i) (hd i)
  refine ⟨fun i =>
    suffixSourceGram H.ops.length (J i) (P i) (e i) (d i) (r i) W (Z i) (he i) (hp i) (hi i),
    sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hc' i).1 (hw i),
    le_min (sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hc' i).2 (hw i)) ?_⟩
  have heq : u = fun i => (∑ j, a i j) + t i := by
    funext i
    exact congrArg (· + t i) (hs i)
  unfold K
  rw [heq]
  exact weightedSkillCertificate hn w Z a t R ρ hw (fun i => by rw [← hs]; exact hd i) ht

/-- PH36 — Strictly positive five-objective scalarization implies global `ParetoOptimal`: if
`x ∈ F` minimizes `∑ i, w i * y i` over `y ∈ F` for strictly positive weights `0 < w i`, then no
`y ∈ F` strictly Pareto-dominates `x`. -/
theorem positivePrice (F : Set Objective) (x : Objective) (hx : x ∈ F)
    (w : Objective) (hw : ∀ i, 0 < w i) (h : ∀ y ∈ F, ∑ i, w i * x i ≤ ∑ i, w i * y i) :
    ParetoOptimal F x := by
  refine ⟨hx, ?_⟩
  rintro y hy ⟨le, i, hi⟩
  exact (not_lt.mpr (h y hy))
    (sum_lt_sum (fun j _ => mul_le_mul_of_nonneg_left (le j) (hw j).le)
      ⟨i, mem_univ i, mul_lt_mul_of_pos_left hi (hw i)⟩)

/-- Per-operation prefill retrieval work: exact causal pair count `dense T` for `.full` dense
attention, and conservative reserved-slot dyadic charge `chargedWith k T` for `.dyadic` (as well as
dyadic-compiled deployments of `.dsa`/`.ced`/`.qsa`). -/
def opPrefillWork (k T : ℕ) : Op → ℕ
  | .readKV .full => dense T
  | .readKV _ => chargedWith k T
  | .delta .. => 0
  | .feature _ => 0

/-- Five-objective minimization vector `(kl, prefill_ops, decode_ops, inf_mem_bytes,
train_mem_bytes)` induced by `HubSpec` `H`, `Meter` `q`, decode index `m` (`T = m + 1`), batch
size `M`, and evaluated accuracy loss `kl : ℝ`. On non-`.full` retrieval schedules such as
`v80ParetoHubCanonical`, coordinates `1`–`4` match the exact certified quantities enclosed by
`ResourceBounds H q m M p b`. -/
def hubObjective (H : HubSpec) (q : Meter) (m M : ℕ) (kl : ℝ) : Objective :=
  let T := m + 1
  let f := fixedOps H + q.other
  let trainBase :=
    (if H.o6 then atgStateBytes q.params else adamStateBytes q.params) + 4 * q.params
  fun
    | ⟨0, _⟩ => kl
    | ⟨1, _⟩ => ((T * f + (q.group + 1) * tally (opPrefillWork q.build T) H.ops : ℕ) : ℝ)
    | ⟨2, _⟩ => ((f + nt H * (q.group + 1) * (cost T + q.build * closures (depth T) m) : ℕ) : ℝ)
    | ⟨3, _⟩ => ((state H + q.extra + q.weights + H.banks * memory T q.row q.node : ℕ) : ℝ)
    | ⟨4, _⟩ => ((trainBase + 4 * M * H.chunk : ℕ) : ℝ)

/-- Axiom-free readiness and concrete arithmetic ledger for all six ablated variants of
`v80ParetoHubCanonical`: every ablation passes `ready`, `ablateNoRetrieval` zeroes retrieval ops
and KV banks, `ablateDenseFFN` increases `fixedOps` from `6,332,608,576` to `242,608,238,656`,
`ablateRank1` has `fixedOps = 6,102,572,032`, `ablateTiedVocab` sets `tied = true`, and
`ablateAdamW` sets `o6 = false`. -/
theorem ablationLedger :
    let C0 := v80ParetoHubCanonical
    [ablateNoRetrieval C0, ablateDenseAttn C0, ablateRank1 C0,
     ablateTiedVocab C0, ablateDenseFFN C0, ablateAdamW C0].all ready = true ∧
    nt (ablateNoRetrieval C0) = 0 ∧
    (ablateNoRetrieval C0).banks = 0 ∧
    fixedOps C0 = 6332608576 ∧
    fixedOps (ablateDenseFFN C0) = 242608238656 ∧
    fixedOps C0 < fixedOps (ablateDenseFFN C0) ∧
    fixedOps (ablateRank1 C0) = 6102572032 ∧
    C0.tied = false ∧
    (ablateTiedVocab C0).tied = true ∧
    C0.o6 = true ∧
    (ablateAdamW C0).o6 = false := by
  decide

private theorem tally_nonfull (k T : ℕ) : ∀ xs : List Op,
    xs.all (fun | .readKV .full => false | _ => true) = true →
    tally (opPrefillWork k T) xs =
      tally (fun | .readKV _ => 1 | _ => 0) xs * chargedWith k T
  | [], _ => by simp [tally]
  | x :: xs, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    have ih := tally_nonfull k T xs h.2
    cases x with
    | delta _ _ _ _ => simpa [tally, opPrefillWork] using ih
    | feature _ => simpa [tally, opPrefillWork] using ih
    | readKV p =>
      cases p with
      | full => simp at h
      | dsa | ced | qsa | dyadic =>
        simp only [tally, List.foldr, opPrefillWork] at ih ⊢
        rw [ih]
        ring

private theorem tally_full_map (k T : ℕ) : ∀ xs : List Op,
    tally (opPrefillWork k T) (xs.map fun
      | .delta p n a b => .delta p n a b
      | .readKV _ => .readKV .full
      | .feature f => .feature f) =
      tally (fun | .readKV _ => 1 | _ => 0) xs * dense T
  | [] => by simp [tally]
  | x :: xs => by
    have ih := tally_full_map k T xs
    cases x with
    | delta _ _ _ _ => simpa [tally, opPrefillWork] using ih
    | feature _ => simpa [tally, opPrefillWork] using ih
    | readKV _ =>
      simp only [List.map, tally, List.foldr, opPrefillWork] at ih ⊢
      rw [ih]
      ring

private theorem tally_canonical_prefill (k T : ℕ) :
    tally (opPrefillWork k T) v80ParetoHubCanonical.ops =
      nt v80ParetoHubCanonical * chargedWith k T ∧
    tally (opPrefillWork k T) (ablateDenseAttn v80ParetoHubCanonical).ops =
      nt v80ParetoHubCanonical * dense T ∧
    tally (opPrefillWork k T) (ablateDenseFFN v80ParetoHubCanonical).ops =
      nt v80ParetoHubCanonical * chargedWith k T := by
  have h1 := tally_nonfull k T v80ParetoHubCanonical.ops (by decide)
  have h2 := tally_full_map k T v80ParetoHubCanonical.ops
  have h3 := tally_nonfull k T (ablateDenseFFN v80ParetoHubCanonical).ops (by decide)
  have hnt : nt (ablateDenseFFN v80ParetoHubCanonical) = nt v80ParetoHubCanonical := by decide
  exact ⟨h1, h2, h3.trans (by rw [← hnt]; rfl)⟩

private theorem canonical_resource_gaps (q : Meter) (m M : ℕ)
    (kl0 klDense klFFN klAdam : ℝ)
    (hb : q.build = 24) (hm : 4095 ≤ m) (hp : 0 < q.params) :
    let C0 := v80ParetoHubCanonical
    hubObjective C0 q m M kl0 1 < hubObjective (ablateDenseAttn C0) q m M klDense 1 ∧
    hubObjective C0 q m M kl0 1 < hubObjective (ablateDenseFFN C0) q m M klFFN 1 ∧
    hubObjective C0 q m M kl0 2 < hubObjective (ablateDenseFFN C0) q m M klFFN 2 ∧
    hubObjective C0 q m M kl0 4 < hubObjective (ablateAdamW C0) q m M klAdam 4 := by
  intro C0
  obtain ⟨hCan, hDen, hFFN⟩ := tally_canonical_prefill q.build (m + 1)
  have hT : 4096 ≤ m + 1 := by omega
  have hChLt : chargedWith q.build (m + 1) < dense (m + 1) := by
    rw [hb]
    exact (denseGap (m + 1) hT).1
  have hntC0 : nt C0 = 12 := by decide
  have hfixDen : fixedOps (ablateDenseAttn C0) = fixedOps C0 := by decide
  have hfixFFN : fixedOps C0 < fixedOps (ablateDenseFFN C0) := by decide
  have hntFFN : nt (ablateDenseFFN C0) = nt C0 := by decide
  refine ⟨?_, ?_, ?_, ?_⟩
  · change (((m + 1) * (fixedOps C0 + q.other) +
      (q.group + 1) * tally (opPrefillWork q.build (m + 1)) C0.ops : ℕ) : ℝ) <
      (((m + 1) * (fixedOps (ablateDenseAttn C0) + q.other) +
      (q.group + 1) * tally (opPrefillWork q.build (m + 1)) (ablateDenseAttn C0).ops : ℕ) : ℝ)
    rw [hCan, hDen, hfixDen, hntC0]
    exact_mod_cast Nat.add_lt_add_left
      (Nat.mul_lt_mul_of_pos_left
        (Nat.mul_lt_mul_of_pos_left hChLt (by decide : 0 < 12)) (Nat.succ_pos q.group)) _
  · change (((m + 1) * (fixedOps C0 + q.other) +
      (q.group + 1) * tally (opPrefillWork q.build (m + 1)) C0.ops : ℕ) : ℝ) <
      (((m + 1) * (fixedOps (ablateDenseFFN C0) + q.other) +
      (q.group + 1) * tally (opPrefillWork q.build (m + 1)) (ablateDenseFFN C0).ops : ℕ) : ℝ)
    rw [hCan, hFFN]
    exact_mod_cast Nat.add_lt_add_right
      (Nat.mul_lt_mul_of_pos_left (Nat.add_lt_add_right hfixFFN q.other) (Nat.succ_pos m)) _
  · change ((fixedOps C0 + q.other +
      nt C0 * (q.group + 1) * (cost (m + 1) + q.build * closures (depth (m + 1)) m) : ℕ) : ℝ) <
      ((fixedOps (ablateDenseFFN C0) + q.other +
      nt (ablateDenseFFN C0) * (q.group + 1) *
        (cost (m + 1) + q.build * closures (depth (m + 1)) m) : ℕ) : ℝ)
    rw [hntFFN]
    exact_mod_cast Nat.add_lt_add_right (Nat.add_lt_add_right hfixFFN q.other) _
  · have htr := (trainingLedger q.params).1
    have hO6 : C0.o6 = true := by decide
    have hAd : (ablateAdamW C0).o6 = false := by decide
    have hAtg : atgStateBytes q.params < adamStateBytes q.params := by
      unfold atgStateBytes at htr ⊢
      omega
    change ((((if C0.o6 then atgStateBytes q.params else adamStateBytes q.params) +
      4 * q.params + 4 * M * C0.chunk) : ℕ) : ℝ) <
      ((((if (ablateAdamW C0).o6 then atgStateBytes q.params else adamStateBytes q.params) +
      4 * q.params + 4 * M * (ablateAdamW C0).chunk) : ℕ) : ℝ)
    have hch : (ablateAdamW C0).chunk = C0.chunk := rfl
    rw [hO6, hAd, hch]
    simp only [↓reduceIte]
    exact_mod_cast Nat.add_lt_add_right (Nat.add_lt_add_right hAtg (4 * q.params)) (4 * M * C0.chunk)

/-- Concrete positive-price scalarization and strict Pareto dominance of `v80ParetoHubCanonical`
over its three resource-dominated ablations (`ablateDenseAttn`, `ablateDenseFFN`, `ablateAdamW`) at
identical accuracy `kl`, `q.build = 24`, `4095 ≤ m` (`T ≥ 4096`), and `0 < q.params`:
`v80ParetoHubCanonical` strictly Pareto-dominates all three ablations, minimizes `∑ i, w i * y i`
for every strictly positive price vector `w`, and is `ParetoOptimal` in that 4-architecture family
via `positivePrice` (`PH36`). -/
theorem canonicalPositivePrice (q : Meter) (m M : ℕ) (kl : ℝ)
    (hb : q.build = 24) (hm : 4095 ≤ m) (hp : 0 < q.params) :
    let C0 := v80ParetoHubCanonical
    let x0 := hubObjective C0 q m M kl
    let yDense := hubObjective (ablateDenseAttn C0) q m M kl
    let yFFN := hubObjective (ablateDenseFFN C0) q m M kl
    let yAdam := hubObjective (ablateAdamW C0) q m M kl
    let F : Set Objective := {x0, yDense, yFFN, yAdam}
    ParetoDominates x0 yDense ∧
    ParetoDominates x0 yFFN ∧
    ParetoDominates x0 yAdam ∧
    (∀ w : Objective, (∀ i, 0 < w i) → ∀ y ∈ F, ∑ i, w i * x0 i ≤ ∑ i, w i * y i) ∧
    ParetoOptimal F x0 := by
  intro C0 x0 yDense yFFN yAdam F
  obtain ⟨h1Den, h1FFN, h2FFN, h4Adam⟩ := canonical_resource_gaps q m M kl kl kl kl hb hm hp
  have hfixDen : fixedOps (ablateDenseAttn C0) = fixedOps C0 := by decide
  have hntDen : nt (ablateDenseAttn C0) = nt C0 := by decide
  have hstDen : state (ablateDenseAttn C0) = state C0 := by decide
  have hstFFN : state (ablateDenseFFN C0) = state C0 := by decide
  have hfixAdam : fixedOps (ablateAdamW C0) = fixedOps C0 := by decide
  have hntAdam : nt (ablateAdamW C0) = nt C0 := by decide
  have hstAdam : state (ablateAdamW C0) = state C0 := by decide
  have hdDen : ParetoDominates x0 yDense := by
    refine ⟨fun i => ?_, ⟨1, h1Den⟩⟩
    fin_cases i
    · exact le_rfl
    · exact h1Den.le
    · change ((fixedOps C0 + q.other +
        nt C0 * (q.group + 1) * (cost (m + 1) + q.build * closures (depth (m + 1)) m) : ℕ) : ℝ) ≤ _
      simp only [yDense, hubObjective, hfixDen, hntDen, le_refl]
    · have hbD : (ablateDenseAttn C0).banks = C0.banks := rfl
      change ((state C0 + q.extra + q.weights + C0.banks * memory (m + 1) q.row q.node : ℕ) : ℝ) ≤ _
      simp only [yDense, hubObjective, hstDen, hbD, le_refl]
    · have hoD : (ablateDenseAttn C0).o6 = C0.o6 := rfl
      have hcD : (ablateDenseAttn C0).chunk = C0.chunk := rfl
      change ((((if C0.o6 then atgStateBytes q.params else adamStateBytes q.params) +
        4 * q.params + 4 * M * C0.chunk) : ℕ) : ℝ) ≤ _
      simp only [yDense, hubObjective, hoD, hcD, le_refl]
  have hdFFN : ParetoDominates x0 yFFN := by
    refine ⟨fun i => ?_, ⟨1, h1FFN⟩⟩
    fin_cases i
    · exact le_rfl
    · exact h1FFN.le
    · exact h2FFN.le
    · have hbF : (ablateDenseFFN C0).banks = C0.banks := rfl
      change ((state C0 + q.extra + q.weights + C0.banks * memory (m + 1) q.row q.node : ℕ) : ℝ) ≤ _
      simp only [yFFN, hubObjective, hstFFN, hbF, le_refl]
    · have hoF : (ablateDenseFFN C0).o6 = C0.o6 := rfl
      have hcF : (ablateDenseFFN C0).chunk = C0.chunk := rfl
      change ((((if C0.o6 then atgStateBytes q.params else adamStateBytes q.params) +
        4 * q.params + 4 * M * C0.chunk) : ℕ) : ℝ) ≤ _
      simp only [yFFN, hubObjective, hoF, hcF, le_refl]
  have hdAdam : ParetoDominates x0 yAdam := by
    refine ⟨fun i => ?_, ⟨4, h4Adam⟩⟩
    fin_cases i
    · exact le_rfl
    · have hopA : (ablateAdamW C0).ops = C0.ops := rfl
      change (((m + 1) * (fixedOps C0 + q.other) +
        (q.group + 1) * tally (opPrefillWork q.build (m + 1)) C0.ops : ℕ) : ℝ) ≤ _
      simp only [yAdam, hubObjective, hfixAdam, hopA, le_refl]
    · change ((fixedOps C0 + q.other +
        nt C0 * (q.group + 1) * (cost (m + 1) + q.build * closures (depth (m + 1)) m) : ℕ) : ℝ) ≤ _
      simp only [yAdam, hubObjective, hfixAdam, hntAdam, le_refl]
    · have hbA : (ablateAdamW C0).banks = C0.banks := rfl
      change ((state C0 + q.extra + q.weights + C0.banks * memory (m + 1) q.row q.node : ℕ) : ℝ) ≤ _
      simp only [yAdam, hubObjective, hstAdam, hbA, le_refl]
    · exact h4Adam.le
  have hmin : ∀ w : Objective, (∀ i, 0 < w i) → ∀ y ∈ F, ∑ i, w i * x0 i ≤ ∑ i, w i * y i := by
    intro w hw y hy
    rcases hy with rfl | rfl | rfl | rfl
    · exact le_rfl
    · exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hdDen.1 i) (hw i).le
    · exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hdFFN.1 i) (hw i).le
    · exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hdAdam.1 i) (hw i).le
  have hopt : ParetoOptimal F x0 :=
    positivePrice F x0 (by simp [F]) (fun _ => 1) (fun _ => zero_lt_one)
      (hmin (fun _ => 1) (fun _ => zero_lt_one))
  exact ⟨hdDen, hdFFN, hdAdam, hmin, hopt⟩

/-- Concrete 7-architecture Pareto optimality and coordinate separation for `v80ParetoHubCanonical`
against all six concrete ablations under `hubObjective` when `q.build = 24`, `4095 ≤ m`
(`T ≥ 4096`), and `0 < q.params`:
- Coordinate `1` of `hubObjective v80ParetoHubCanonical` is proved equal to `ResourceBounds`'s
  prefill term (while coordinates `2`–`4` are definitionally equal to `ResourceBounds`'s decode,
  inference-memory, and training-memory terms).
- `ablateDenseAttn`, `ablateDenseFFN`, and `ablateAdamW` are separated via coordinates `1`, `1`,
  and `4` without accuracy assumptions (strict coordinate-`2` decode separation for `ablateDenseFFN`
  is also established in `canonicalPositivePrice`).
- `ablateNoRetrieval`, `ablateRank1`, and `ablateTiedVocab` are separated via coordinate `0`
  whenever the evaluation workload witnesses strict accuracy gaps `kl0 < klNoRet`, `kl0 < klRank1`,
  `kl0 < klTied` (whose theoretical mechanisms are proved in `recallGap`, `rankGap`, and
  `vocabGap`/`tiedGap`/`untie`).
- Combining all six `separated` certificates proves `ParetoOptimal F x0` over this explicit
  7-point comparison family `F`. -/
theorem canonicalAblationPareto (q : Meter) (m M : ℕ)
    (kl0 klNoRet klDense klRank1 klTied klFFN klAdam : ℝ)
    (hb : q.build = 24) (hm : 4095 ≤ m) (hp : 0 < q.params)
    (hNoRet : kl0 < klNoRet) (hRank1 : kl0 < klRank1) (hTied : kl0 < klTied) :
    let C0 := v80ParetoHubCanonical
    let x0 := hubObjective C0 q m M kl0
    let yNoRet := hubObjective (ablateNoRetrieval C0) q m M klNoRet
    let yDense := hubObjective (ablateDenseAttn C0) q m M klDense
    let yRank1 := hubObjective (ablateRank1 C0) q m M klRank1
    let yTied := hubObjective (ablateTiedVocab C0) q m M klTied
    let yFFN := hubObjective (ablateDenseFFN C0) q m M klFFN
    let yAdam := hubObjective (ablateAdamW C0) q m M klAdam
    let F : Set Objective := {x0, yNoRet, yDense, yRank1, yTied, yFFN, yAdam}
    x0 1 = (((m + 1) * (fixedOps C0 + q.other) +
      nt C0 * (q.group + 1) * chargedWith q.build (m + 1) : ℕ) : ℝ) ∧
    (¬ WeaklyDominates yNoRet x0 ∧ ¬ ParetoDominates yNoRet x0) ∧
    (¬ WeaklyDominates yDense x0 ∧ ¬ ParetoDominates yDense x0) ∧
    (¬ WeaklyDominates yRank1 x0 ∧ ¬ ParetoDominates yRank1 x0) ∧
    (¬ WeaklyDominates yTied x0 ∧ ¬ ParetoDominates yTied x0) ∧
    (¬ WeaklyDominates yFFN x0 ∧ ¬ ParetoDominates yFFN x0) ∧
    (¬ WeaklyDominates yAdam x0 ∧ ¬ ParetoDominates yAdam x0) ∧
    ParetoOptimal F x0 := by
  intro C0 x0 yNoRet yDense yRank1 yTied yFFN yAdam F
  obtain ⟨hCan, _, _⟩ := tally_canonical_prefill q.build (m + 1)
  obtain ⟨h1Den, h1FFN, _, h4Adam⟩ :=
    canonical_resource_gaps q m M kl0 klDense klFFN klAdam hb hm hp
  have h1Eq : x0 1 = (((m + 1) * (fixedOps C0 + q.other) +
      nt C0 * (q.group + 1) * chargedWith q.build (m + 1) : ℕ) : ℝ) := by
    change (((m + 1) * (fixedOps C0 + q.other) +
      (q.group + 1) * tally (opPrefillWork q.build (m + 1)) C0.ops : ℕ) : ℝ) = _
    rw [hCan]
    exact_mod_cast congrArg ((m + 1) * (fixedOps C0 + q.other) + ·) (by ring :
      (q.group + 1) * (nt C0 * chargedWith q.build (m + 1)) =
        nt C0 * (q.group + 1) * chargedWith q.build (m + 1))
  have hsNoRet := separated (x := x0) (y := yNoRet) 0 hNoRet
  have hsRank1 := separated (x := x0) (y := yRank1) 0 hRank1
  have hsTied := separated (x := x0) (y := yTied) 0 hTied
  have hsDense := separated (x := x0) (y := yDense) 1 h1Den
  have hsFFN := separated (x := x0) (y := yFFN) 1 h1FFN
  have hsAdam := separated (x := x0) (y := yAdam) 4 h4Adam
  have hopt : ParetoOptimal F x0 := by
    refine ⟨by simp [F], fun y hy => ?_⟩
    rcases hy with rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · rintro ⟨_, i, hi⟩
      exact lt_irrefl _ hi
    · exact hsNoRet.2
    · exact hsDense.2
    · exact hsRank1.2
    · exact hsTied.2
    · exact hsFFN.2
    · exact hsAdam.2
  exact ⟨h1Eq, hsNoRet, hsDense, hsRank1, hsTied, hsFFN, hsAdam, hopt⟩

/-! ### Section 7: Canonical Arithmetic Witness & Direct Imported-Interface Bridges -/

/-- Axiom-free arithmetic witness verifying exact per-token fixed ops of `v80ParetoHubCanonical`
(`6,332,608,576`), the exact derivation of the declared prefill and decode budget coefficients
(using `other = 13,553,245,368` from Module #36's `core`, group price `g = 24,576`, build charge
`k = 2,048`, and `nt v80ParetoHubCanonical = 12`), and the strict `Nat.pow 2 16 = 65,536`
crossover inequalities against a 48-layer dense comparator feeding `flopCut`. -/
theorem canonicalOpsWitness :
    let C0 := v80ParetoHubCanonical
    fixedOps C0 = 6332608576 ∧
    fixedOps C0 + 13553245368 + nt C0 * 24576 * (305 + (2048 + 7) / 8) = 20051299576 ∧
    nt C0 * 24576 * 30 = 8847360 ∧
    fixedOps C0 + 13553245368 + nt C0 * 24576 * (275 + (30 + 2048)) = 20579781880 ∧
    nt C0 * 24576 * (30 + 2048) = 612827136 ∧
    2 * (20051299576 + 8847360 * 16) < (48 * 24576 * Nat.pow 2 16 : ℕ) ∧
    2 * (20579781880 + 612827136 * 16) < (48 * 24576 * Nat.pow 2 16 : ℕ) := by
  decide

/-- Direct imported bridge to Module #36's orthogonal GDN state-space gauge (`deltaGauge`). -/
theorem deltaGaugeBridge {k v : ℕ} (S : Rect v k) (U : Rect v v) (V : Rect k k)
    (hV : V.transpose * V = 1) (q x : RVec k) (y : RVec v) (a b : ℝ) :
    let step := Qwen38FlashNext.gdnNext
    (step (U * S * V.transpose) (V.mulVec x) (U.mulVec y) a b).mulVec (V.mulVec q) =
      U.mulVec ((step S x y a b).mulVec q) :=
  (Qwen38FlashNext.deltaGauge S U V hV q x y a b).2

/-- Direct imported bridge to Module #34's exact rank-3 WY-fused DeltaProduct equivalence
(`gdp_wy3_step_eq_sequential`). -/
theorem gdpWY3Bridge {m d : ℕ} (S : Fin m → Fin d → ℝ) (k l r : RVec d) (u v w : RVec m)
    (a b c : ℝ) (i : Fin m) (j : Fin d) :
    let f := fun (x : RVec m × RVec d) (y : ℝ) => y * (x.1 i - matVec S x.2 i)
    let z := f (u, k) a
    let t := f (v, l) b
    let h := c * dot r l
    deltaStep 1 c r w (deltaStep 1 b l v (deltaStep 1 a k u S)) i j =
      S i j + z * k j + (t - b * dot l k * z) * l j +
        (f (w, r) c - c * dot r k * z - h * t + h * (b * dot l k) * z) * r j :=
  NemoChonkNano.gdp_wy3_step_eq_sequential S k l r u v w a b c i j

/-- Direct imported bridge to Module #36's 4-rail identity GR mixing norm (`grIdentityMixing`). -/
theorem grIdentityBridge : opNormRect (1 : Rect 4 4) = 1 :=
  Qwen38FlashNext.grIdentityMixing

/-- Direct imported bridge to Module #36's Layer-2 (`j = 1`) PLE prefetch capacity equivalence
(`ple_j1_prefetch_iff`). -/
theorem plePrefetchBridge (A k Q τ g : ℕ) (hq : 0 < Q) (ht : 0 < τ) (hg : 0 < g) :
    let s : V72.Port := ⟨1, 1, A, k, Q, τ, g, hq, ht, hg⟩
    V72.fits s ↔ V72.cap s :=
  Qwen38FlashNext.ple_j1_prefetch_iff A k Q τ g hq ht hg

/-- Direct imported zero-KL lossless embedding and cold-page count enclosure for hot/cold sharded
PLE lookup (`pleLossless` from Module #36 composed with `zeroKLIffShift` from Module #37). -/
theorem pleLosslessZeroKL {ι π E : Type} [DecidableEq ι] [DecidableEq π] {n : ℕ} (hn : 0 < n)
    (key : Fin 16 → ι) (hot : Finset ι) (page : ι → π) (p : ℕ)
    (T R : ι → E) (D : π → ι → E) (F : (Fin 16 → E) → RVec n)
    (hr : ∀ i ∈ hot, R i = T i)
    (hd : ∀ b ∈ ((univ.image key) \ hot).image page, ∀ i, page i = b → D b i = T i)
    (hp : ∀ b ∈ ((univ.image key) \ hot).image page,
      (((univ.image key) \ hot).filter fun i => page i = b).card ≤ p) :
    let S := (univ.image key) \ hot
    let get := fun i => if i ∈ hot then R i else D (page i) i
    (S.image page).card ≤ S.card ∧
    S.card ≤ p * (S.image page).card ∧
    klSoftmax (F (T ∘ key)) (F (get ∘ key)) = 0 := by
  intro S get
  have h := Qwen38FlashNext.pleLossless key hot page p T R D hr hd hp F (Q := 1) (by simp)
  refine ⟨h.1, h.2.1, ?_⟩
  rw [show F (get ∘ key) = F (T ∘ key) from h.2.2.1, zeroKLIffShift hn]
  exact shiftEquivalence.refl _

/-- Direct imported bridge to Module #35's specialized 4-bank DeepSeek KV budget
(`four_bank_kv_byte_budget`, three half-length banks + one full-length bank, distinct from the
uniform full-length `H.banks * memory T` formula in `ResourceBounds`): for every `0 < T`,
`fourBankMemory T 384 < 890 * T`. -/
theorem fourBankMemoryBridge (T : ℕ) (ht : 0 < T) :
    DeepSeekV41.fourBankMemory T 384 < 890 * T :=
  (DeepSeekV41.four_bank_kv_byte_budget 384).2.1 (by decide) T ht

/-- Direct imported bridge to Module #37's surjective fiberwise state-collision barycenter floor
(`collisionFiberFloor`, `UR28`). -/
theorem collisionFloorBridge {N K V : ℕ} (f : Fin N → Fin K)
    (p : Fin N → RVec V) (r : Fin K → RVec V) (w : RVec N)
    (hf : Function.Surjective f) (hw : ∀ i, 0 < w i)
    (hp : ∀ i, prob (p i)) (hr : ∀ j, prob (r j)) :
    let μ := fun j v => (∑ i ∈ cell f j, w i * p i v) / mass f w j
    ∑ i, w i * divg (p i) (μ (f i)) ≤ ∑ i, w i * divg (p i) (r (f i)) :=
  (collisionFiberFloor f p r w hf hw hp hr).2.2

/-- Direct imported bridge to `NGramTrainingBoundsV72`'s two-way read/write prefetch equivalence
(`V72.two_way`). -/
theorem twoWayPrefetchBridge (p : V72.Port) (dirty limit : ℕ) (q : V72.Port) :
    (V72.fits p ∧ V72.fits q ∧ dirty ≤ limit) ↔ V72.cap p ∧ V72.cap q ∧ dirty ≤ limit :=
  V72.two_way p q dirty limit

/-- Direct imported bridge to Module #33's `Qwen 2.5-0.5B` `T = 8,192` dense vs `D18` hybrid
streaming KV-cache ledger (`100,663,296 B → 2,577,984 B`, `cache_ledger`). -/
theorem qwen25CacheBridge :
    denseKVCacheBytes 24 128 2 8192 = 100663296 ∧
    OneShotQwen25Dense.liveBytes 18 = 2577984 :=
  ⟨OneShotQwen25Dense.cache_ledger.2.2.2.1, OneShotQwen25Dense.cache_ledger.2.2.2.2.1⟩

end Chord.V80.ParetoHub
