-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.UnifiedRepresentationAndSkillTransportV73
import Chord.UniversalParetoHubV80
import Chord.ZeroShotFailureTaxonomyAndIterationV80
import Chord.AttnToDeltaTransportV73
import Chord.OneShotKLDBoundsQwen25DenseV73
import Chord.NemoChonkNanoTransportV73
import Chord.AdaptiveDyadicRetrievalV80

/-!
# Chord v8.0 Module #44 — Dense-to-Hybrid Root-Cause Diagnosis & Optimal Transpile Recipe

Exact-real (`ℝ`), finite-dimensional, and axiom-free integer formalization of the Chord v8.0
**Dense-to-Hybrid conversion recipe** (`Chord.V80.DenseToHybridRecipe`), proving all general
root-cause obstructions and conditional remediation certificates **once** in Unified/Hub space
(`ParetoHub.HubSpec`, `ready H = true`, importing Modules `#30`, `#33`, `#34`, `#37`, `#38`, `#41`,
and `#42` with zero edits to any existing module) and instantiating them **transitively** onto all
seven frontier and canonical Hub architectures (`hubQwen3508B`, `hubQwen354B`, `hubQwen2505B`,
`hubNemoChonk95B`, `hubDeepSeekV41`, `hubQwen38Flash180B`, and `v80ParetoHubCanonical`) via
Module #38's `ParetoHub.readyLedger`.

## Scope & Theorem Index (`DHR01`–`DHR20`)
All analytic theorems are exact-real conditional results verified at `trustLevel = 0` using only
standard Lean axioms (`[propext, Classical.choice, Quot.sound]`); all four `Qwen2.5-0.5B` parameter,
window, and live-frontier streaming KV-cache ledgers (`parameters`, `windows`, `cache8`, `cache128`)
are axiom-free kernel `decide` witnesses. Empirical measurements, CUDA execution, finite-precision
rounding, and native context-window training limits remain external verification obligations.

1. **Streaming Storage Crossover & Intra-Layer Head/KV-Group Hybrid Splitting (`DHR01`–`DHR03`):**
   - `storage` (`DHR01`): Exact fixed-parameter `SWA(W) + Sink(S) + GDN` vs dense `O(T)` KV
     crossover (`swa b r W S < T * b ↔ r / b + W + S < T` for `0 < b`) and exact discrete
     KV-group storage conservation (`splitCost`).
   - `sum_head_split` (`DHR02`): Exact additive partition of supplied multi-head/group outputs in
     `RVec H.d` into retained (`p i = true`) and converted (`p i = false`) sub-sums (presupposing
     supplied additive outputs, without asserting equivalence between original and converted heads).
   - `strict_split` (`DHR03`): Constructive two-layer, two-group-per-layer equal-budget separation
     under `s < k`, `0 < c`, `n ≤ 2`, and coarse feasibility
     `splitCost (2 * n) (2 * (2 - n)) k s ≤ splitCost 2 2 k s`: proves `n ≤ 1`, byte equality iff
     `n = 1`, and strictly positive coarse conversion penalty `0 < ((2 - n : ℕ) : ℝ) * c` (contrasted
     against the modeled zero-penalty intra-layer split that retains the costly group in each layer).
2. **Local-Window Softmax Specialization & Three-Write WY-Fused Delta Updates (`DHR04`–`DHR07`):**
   - `local_bound` (`DHR04`): Exact specialization of `AttnToDelta.softDelta` on `RVec H.d` when
     local window `q.win` and sinks `q.sink` match dense softmax exactly, eliminating both local
     error terms to obtain `‖mix s v - q.out‖ ≤ b` (where `b` is the sum of the three remote error
     terms) and strict improvement `‖mix s v - q.out‖ < ‖mix s v - old‖` whenever `b < ‖mix s v - old‖`.
   - `diagonal` (`DHR05`): Exact realization of any 3D diagonal operator `x ↦ (b_i * x_i)` by
     three sequential orthogonal unit-axis `deltaStep` writes (`writes b`).
   - `rank_law` (`DHR06`): Unified Hub-space three-write versus outer-product separation on
     `H.vocab` combining zero-KL identity-padding write inclusion (`ParetoHub.paddedWrite`),
     constructive 3D three-write diagonal (`writes b`, under `0 < b 1` and `b 1 ≤ b 0`; note
     `b 2 = 0` yields algebraic matrix rank `2`) vs arbitrary outer-product (`u vᵀ`) squared-error
     and strictly positive `Chord.V70.klSoftmax` separation under any supplied shift-injective
     readout `F : RVec 3 → RVec H.vocab`, and the unit-sphere `1 ≤ normSq` floor
     (`ParetoHub.rankGap`).
   - `fusion` (`DHR07`): Exact coordinatewise algebraic equivalence between three sequential
     `deltaStep` writes and the three-write WY-fused update on `Fin m → Fin H.d → ℝ`
     (`NemoChonkNano.gdp_wy3_step_eq_sequential`; algebraic rank may be lower for dependent keys
     or zero weights, and runtime parallelism is external).
3. **Retrieval Obstructions, Sequential Compensation, Signed Excess-KL & Potential Certificates
   (`DHR08`–`DHR11`):**
   - `retrieval` (`DHR08`): Unified Hub-space retrieval package on `H.vocab` combining forced-hit
     overlap floor (`OneShotQwen25Dense.forced_hits`), static mean-pooling dilution
     (`AdaptiveRetrieval.dilution_mean_shift`), and the conditional finite-state pigeonhole-to-KL
     NIAH miss floor (under `K < N`, `0 < L`, `1 / 2 < a < 1`, pairwise-distinct target sequences
     `g`, teacher gold-sequence probability product `≥ a`, and greedy maximality of student `pick`,
     proves `∃ x t, pick (enc x) t ≠ g x t ∧ 2 * (a - 1 / 2)^2 ≤ klSoftmax (z x t) (y (enc x) t)`).
   - `compensate` (`DHR09`): Unified Hub-space conjunction of four independent conditional
     compensation certificates on `H.d`: strict outgoing-drift Frobenius contraction
     (`ridge_outgoing_drift_contraction`), matrix protected-subspace strict skill improvement
     (`FT34` / `UR18`), unconditional span-protected rollback & strict coupled acceptance
     (`FT36`/`FT65`), and strict lower-bounded contraction (strict descent above floor `c`) with
     asymptotic convergence `Filter.Tendsto k Filter.atTop (nhds c)` (`FT75`).
   - `signed_excess` (`DHR10`): Two-sided signed Fisher excess-KL enclosure (`l true - h false ≤
     k true - k false ≤ h true - l false`) over `Chord.V70.klSoftmax` on `RVec H.vocab` via `FT51`
     under supplied oscillation (`diamLe`) and remainder Fisher seminorm (`sd`) bounds.
   - `bellman` (`DHR11`): Exact-real approximate `H.ops.length`-step telescoping potential
     certificate over positive three-objective scalarization `a * K + b * R + c * B` (`0 < a, b, c`)
     for externally supplied edge decompositions and slack/rounding inputs `ε, δ`: proves
     `f x ≤ f y + H.ops.length * (ε + δ)`, and restricted to zero total slack (`ε + δ = 0`) proves
     both global `IsLeast (f '' ok) (f x)` optimality and three-objective Pareto nondominance.
4. **Unified Hub Bundle, Exact Readiness Equivalence & Seven-Architecture Transitive Inheritance
   (`DHR12`–`DHR16`):**
   - `HubDenseToHybridBundle`, `inheritReady` (`DHR12`), `bundle_iff` (`DHR13`), `family` (`DHR14`),
     `seven` (`DHR15`), and `qwen25_bridge` (`DHR16`): Prove `HubDenseToHybridBundle H ↔ ready H =
     true` (bundling `ready H = true`, Module #42's `HubFailureBundle H`, and all ten
     Dense-to-Hybrid laws `StorageLaw`, `Heads H`, `StrictSplit`, `LocalLaw H`, `RankLaw H`,
     `Fusion H`, `Retrieval H`, `Compensation H`, `CompareKL H`, `Bellman H`), transmit it
     transitively across all seven concrete frontier/canonical Hub architectures in
     `ParetoHub.readyLedger` with zero per-architecture re-proofs, and conjoin `hubQwen2505B`'s
     inherited bundle with its verified parameter and live-frontier `8K` cache ledgers.
5. **Axiom-Free `Qwen2.5-0.5B` Parameter, Window, & Live-Frontier `8K`/`128K` Cache Ledgers
   (`DHR17`–`DHR20`):**
   - `parameters` (`DHR17`), `windows` (`DHR18`), `cache8` (`DHR19`), and `cache128` (`DHR20`):
     Kernel `decide` arithmetic checks verifying exact trainable parameter counts (`494,032,768`,
     `411,457,408`, `394,942,336`), per-window Design-D byte footprints (`W ∈ {16, 26, 32, 64, 128,
     256}`), live-frontier `D18`/`D16`/`D12` cache totals (`2,577,984 B`, `3,018,368 B`,
     `3,899,136 B` at `8K`), the matched-byte `2,577,984 B` 12-group intra-layer split identity
     (`2,587,200 - 9,216`), exact `1,024`-position (`5`-level, `124`-slot) bounded archive
     derivation (`adaptive 1024 5 1 = 386,768 B`, `4 * 386,768 + 44 * groupD 64 = 3,068,064 B`,
     `> 30×` compression at `8K`), and extrapolated `T = 131,072` streaming cache ledgers (noting
     Qwen2.5-0.5B's native configuration is `32,768` tokens).
-/

namespace Chord.V80.DenseToHybridRecipe

open Finset Chord Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V71
open Chord.V73 Chord.V73.GroupedPaged Chord.V73.AttnToDelta
open Chord.V73.OneShotQwen25Dense Chord.V73.NemoChonkNano Chord.V73.UnifiedRep
open ParetoHub FailureTaxonomy AdaptiveRetrieval

noncomputable section

/-! ## §1. Streaming Storage Crossover & Intra-Layer Head/KV-Group Hybrid Splitting -/

/-- Fixed-parameter (`O(1)` in `T`) streaming cache bytes for a Design-D `SWA(W) + Sink(S) + GDN`
layer or KV-group: recurrent state bytes `r` plus `(W + S) * b` ring-buffer KV bytes. -/
def swa (b r W S : ℕ) : ℕ := r + (W + S) * b

/-- Total streaming cache bytes `h * k + g * s` for `h` retained retrieval groups (each costing
`k` bytes) and `g` converted recurrent groups (each costing `s` bytes). -/
def splitCost (h g k s : ℕ) : ℕ := h * k + g * s

/-- Storage crossover and discrete group-byte conservation specification. -/
def StorageLaw : Prop :=
  (∀ b r W S T : ℕ, 0 < b →
    (swa b r W S < T * b ↔ r / b + W + S < T)) ∧
  (∀ (n k s : ℕ) (p : Fin n → Bool),
    ∑ i, (if p i then k else s) =
      splitCost (univ.filter fun i => p i).card
        (univ.filter fun i => ¬p i).card k s)

/-- `DHR01`: Exact fixed-parameter `SWA(W) + Sink(S) + GDN` vs dense `O(T)` KV storage crossover
(`swa b r W S < T * b ↔ r / b + W + S < T` for `0 < b`) and exact group-wise binary storage
conservation into `splitCost`. -/
theorem storage : StorageLaw := by
  constructor
  · intro b r W S T hb
    rw [← Nat.div_lt_iff_lt_mul hb, swa, Nat.add_mul_div_right _ _ hb]
    omega
  · intro n k s p
    rw [← sum_filter_add_sum_filter_not univ (fun i => p i = true)]
    unfold splitCost
    congr 1
    · exact (sum_congr rfl fun i hi => ite_eq_left (mem_filter.mp hi).2).trans
        (by simp)
    · exact (sum_congr rfl fun i hi => ite_eq_right (mem_filter.mp hi).2).trans
        (by simp)

/-- Exact additive head/KV-group output partition property for supplied group vectors in `RVec H.d`. -/
def Heads (H : HubSpec) : Prop :=
  ∀ (n : ℕ) (p : Fin n → Bool) (y : Fin n → RVec H.d),
    ∑ i, y i = (∑ i with p i, y i) + ∑ i with ¬p i, y i

/-- `DHR02`: Exact head/KV-group additive output partition in `RVec H.d`: any supplied linear sum
of head/group outputs splits identically into retained (`p i = true`) and converted (`p i = false`)
sub-sums (without asserting output equivalence between original and converted groups). -/
theorem sum_head_split (H : HubSpec) : Heads H :=
  fun _ p y => (sum_filter_add_sum_filter_not univ (fun i => p i = true) y).symm

/-- Two-layer, two-group-per-layer equal-budget separation specification: under strict storage
savings `s < k`, positive conversion penalty `0 < c`, `n ≤ 2` retained complete layers, and
coarse storage feasibility `splitCost (2 * n) (2 * (2 - n)) k s ≤ splitCost 2 2 k s` (matched
against the budget of retaining one costly group and converting one zero-penalty smooth group per
layer), proves `n ≤ 1`, byte-budget equality iff `n = 1`, and strictly positive coarse conversion
penalty `0 < ((2 - n : ℕ) : ℝ) * c` (contrasted against the assumed zero-penalty intra-layer split
that retains both costly groups). -/
def StrictSplit : Prop :=
  ∀ (k s n : ℕ) (c : ℝ), s < k → 0 < c → n ≤ 2 →
    splitCost (2 * n) (2 * (2 - n)) k s ≤ splitCost 2 2 k s →
    n ≤ 1 ∧ (splitCost (2 * n) (2 * (2 - n)) k s = splitCost 2 2 k s ↔ n = 1) ∧
    0 < ((2 - n : ℕ) : ℝ) * c

/-- `DHR03`: Constructive equal-budget separation on the two-layer, two-group-per-layer witness
under `s < k`, `0 < c`, `n ≤ 2`, and `splitCost (2 * n) (2 * (2 - n)) k s ≤ splitCost 2 2 k s`,
establishing `n ≤ 1`, exact budget equality iff `n = 1`, and strictly positive coarse penalty
`0 < ((2 - n : ℕ) : ℝ) * c` relative to the modeled zero-penalty intra-layer split. -/
theorem strict_split : StrictSplit := by
  intro k s n c h hc hn hb
  unfold splitCost at *
  interval_cases n <;> norm_num at * <;> try omega
  exact ⟨by omega, hc⟩

/-! ## §2. Local-Window Softmax Specialization & Three-Write WY-Fused Delta Updates -/

/-- Exact-local-and-sink specialization of `AttnToDelta.softDelta` in Hub hidden space `RVec H.d`. -/
def LocalLaw (H : HubSpec) : Prop :=
  ∀ (n : ℕ) (s : Fin n → ℝ) (v : Fin n → RVec H.d)
    (p a : Fin n → Bool) (q : Parts (RVec H.d)) (u w old : RVec H.d),
    q.win = (∑ i, if p i then softmaxVec s i • v i else 0) →
    q.sink = (∑ i, if p i then 0 else if a i then softmaxVec s i • v i else 0) →
    let r := ∑ i, if p i then 0 else if a i then 0 else softmaxVec s i • v i
    let b := ‖r - u‖ + ‖u - w‖ + ‖w - q.tail‖
    ‖mix s v - q.out‖ ≤ b ∧ (b < ‖mix s v - old‖ → ‖mix s v - q.out‖ < ‖mix s v - old‖)

/-- `DHR04`: Exact `SWA(W) + Sink(S) + GDN` local-window specialization on `RVec H.d`: when the
local window `q.win` and sink `q.sink` match exact dense softmax, both local error terms vanish in
`AttnToDelta.softDelta`, bounding `‖mix s v - q.out‖` by the sum `b` of the three remote error
terms (`‖mix s v - q.out‖ ≤ b`), and yielding strict improvement `‖mix s v - q.out‖ < ‖mix s v - old‖`
whenever `b < ‖mix s v - old‖`. -/
theorem local_bound (H : HubSpec) : LocalLaw H := by
  intro n s v p a q u w old hp ha r b
  have e : ‖mix s v - q.out‖ ≤ b := by
    simpa only [hp, ha, sub_self, norm_zero, zero_add, b, r] using softDelta s v p a q u w
  exact ⟨e, fun h => e.trans_lt h⟩

/-- Standard `i`-th coordinate basis vector in `ℝ³`. -/
def axis (i : Fin 3) : Fin 3 → ℝ := fun j => if i = j then 1 else 0

/-- Concrete 3-step sequential `deltaStep` state built from orthogonal unit-axis writes with
strengths `b : Fin 3 → ℝ` starting from the zero state. -/
def writes (b : Fin 3 → ℝ) : Fin 3 → Fin 3 → ℝ :=
  deltaStep 1 (b 2) (axis 2) (axis 2)
    (deltaStep 1 (b 1) (axis 1) (axis 1) (deltaStep 1 (b 0) (axis 0) (axis 0) 0))

/-- `DHR05`: Exact diagonal realization: three sequential orthogonal unit-axis `deltaStep` writes
(`writes b`) act on every `x : Fin 3 → ℝ` as exact coordinatewise scaling `i ↦ b i * x i`. -/
theorem diagonal (b : Fin 3 → ℝ) (x : Fin 3 → ℝ) :
    matVec (writes b) x = fun i => b i * x i := by
  funext i
  fin_cases i <;> simp [writes, deltaStep, matVec, axis]

/-- Unified Hub-space three-write versus outer-product separation on `H.vocab`:
1. Zero-KL identity-padding inclusion for a single zero-strength write (`deltaStep 1 0 k v X`);
2. Constructive 3D three-write diagonal (`writes b`, under `0 < b 1` and `b 1 ≤ b 0`; note
   `b 2 = 0` gives algebraic matrix rank `2`) vs arbitrary outer-product (`u vᵀ`) squared-error
   separation and strictly positive `Chord.V70.klSoftmax` separation under any supplied
   shift-injective readout `F : RVec 3 → RVec H.vocab`;
3. Unit-sphere identity-versus-outer-product `1 ≤ normSq` floor (`ParetoHub.rankGap`). -/
def RankLaw (H : HubSpec) : Prop :=
  (∀ (m n : ℕ) (X : Fin m → Fin n → ℝ) (k : RVec n) (v : RVec m)
    (f : (Fin m → Fin n → ℝ) → RVec H.vocab),
    klSoftmax (f X) (f (deltaStep 1 0 k v X)) = 0) ∧
  (∀ b u v : RVec 3, 0 < b 1 → b 1 ≤ b 0 →
    ∃ x : RVec 3, normSq x = 1 ∧
      0 < normSq (fun i => matVec (writes b) x i - dot v x * u i) ∧
      ∀ F : RVec 3 → RVec H.vocab,
        (∀ y z, ShiftEquivalent (F y) (F z) → y = z) →
        0 < klSoftmax (F (matVec (writes b) x)) (F (fun i => dot v x * u i))) ∧
  (∀ u v : RVec 3, ∃ x : RVec 3, normSq x = 1 ∧
    1 ≤ normSq (fun i => x i - dot v x * u i))

/-- `DHR06`: Unified Hub-space three-write diagonal vs outer-product separation and zero-KL
identity-padding inclusion proved once for any structurally ready `H : HubSpec`
(`ready H = true`), under the explicit strength hypotheses `0 < b 1`, `b 1 ≤ b 0`, and supplied
shift-injective readout `F` (distinguishing three-write construction from guaranteed matrix rank `3`). -/
theorem rank_law (H : HubSpec) (hr : ready H = true) : RankLaw H := by
  refine ⟨fun _ _ X k v f => paddedWrite X k v f (readyDims hr).2.2.1, ?_, rankGap⟩
  intro b u v h g
  obtain ⟨x, hx, _, e⟩ := gdp_rank3_to_rank1_constructive_lower b u v h.le g
  have gap : 0 < normSq (fun i => matVec (writes b) x i - dot v x * u i) := by
    rw [diagonal]
    exact (sq_pos_of_pos h).trans_le e
  refine ⟨x, hx, gap, ?_⟩
  intro F hf
  have hv := (readyDims hr).2.2.1
  refine lt_of_le_of_ne (OneShotQwen25Dense.klSoftmax_nonneg hv _ _) ?_
  intro hz
  rw [hf _ _ ((zeroKLIffShift hv _ _).mp hz.symm)] at gap
  simp [normSq] at gap

/-- Exact coordinatewise algebraic equivalence between three sequential `deltaStep` writes and
the three-write WY-fused update on Hub key width `H.d`. -/
def Fusion (H : HubSpec) : Prop :=
  ∀ (m : ℕ) (X : Fin m → Fin H.d → ℝ) (k l r : RVec H.d)
    (v w y : RVec m) (a b c : ℝ) (i : Fin m) (j : Fin H.d),
    let f := a * (v i - matVec X k i)
    let g := b * (w i - matVec X l i) - b * dot l k * f
    let h := c * (y i - matVec X r i) - c * dot r k * f - c * dot r l * g
    deltaStep 1 c r y (deltaStep 1 b l w (deltaStep 1 a k v X)) i j =
      X i j + f * k j + g * l j + h * r j

/-- `DHR07`: Exact coordinatewise three-write WY-fused DeltaProduct algebraic equivalence on
`Fin m → Fin H.d → ℝ` via Module #34's `gdp_wy3_step_eq_sequential` (algebraic matrix rank may be
lower for dependent keys or zero weights, and runtime parallelism is external). -/
theorem fusion (H : HubSpec) : Fusion H := by
  intro m X k l r v w y a b c i j f g h
  rw [gdp_wy3_step_eq_sequential X k l r v w y a b c i j]
  unfold h g f
  ring

/-! ## §3. Retrieval Obstructions, Sequential Compensation, Signed Excess-KL & Potential Certificates -/

/-- Unified Hub-space retrieval obstruction package on `H.vocab`:
1. Weighted forced-hit overlap lower bound (`OneShotQwen25Dense.forced_hits`);
2. Static mean-pooling `d / u.card` dilution identity (`AdaptiveRetrieval.dilution_mean_shift`);
3. Conditional finite-state pigeonhole-to-KL NIAH miss floor: under `K < N`, `0 < L`,
   `1 / 2 < a < 1`, pairwise-distinct target sequences `g`, teacher gold-sequence probability
   product `≥ a` for every input, and greedy maximality of student `pick`, proves
   `∃ x t, pick (enc x) t ≠ g x t ∧ 2 * (a - 1 / 2)^2 ≤ Chord.V70.klSoftmax (z x t) (y (enc x) t)`. -/
def Retrieval (H : HubSpec) : Prop :=
  (∀ (n : ℕ) (D R : Finset (Fin n)) (w : RVec n) (c : ℝ), 0 ≤ c →
    (∀ i ∈ D ∩ R, c ≤ w i) →
    ((D.card + R.card - n : ℕ) : ℝ) * c ≤ ∑ i ∈ D ∩ R, w i) ∧
  (∀ (x : ℕ → ℝ) (u : Cell) (i : ℕ) (d : ℝ), i ∈ u →
    meanLogit (Function.update x i (x i + d)) u = meanLogit x u + d / u.card) ∧
  ∀ (N K L : ℕ) (enc : Fin N → Fin K) (g : Fin N → Fin L → Fin H.vocab)
    (z : Fin N → Fin L → RVec H.vocab) (y : Fin K → Fin L → RVec H.vocab)
    (pick : Fin K → Fin L → Fin H.vocab) (a : ℝ),
    K < N → 0 < L → 1 / 2 < a → a < 1 →
    (∀ x x', x ≠ x' → ∃ t, g x t ≠ g x' t) →
    (∀ x, a ≤ ∏ t, softmaxVec (z x t) (g x t)) →
    (∀ k t j, y k t j ≤ y k t (pick k t)) →
    ∃ x t, pick (enc x) t ≠ g x t ∧
      2 * (a - 1 / 2) ^ 2 ≤ klSoftmax (z x t) (y (enc x) t)

/-- `DHR08`: Unified Hub-space retrieval, dilution, and conditional finite-state NIAH miss KL floor
proved once for any structurally ready `H : HubSpec` (`ready H = true`, yielding `1 < H.vocab` via
`0 < H.chunk < H.vocab`), under the explicit confidence, distinctness, and greedy-selection
hypotheses of `Retrieval H`. -/
theorem retrieval (H : HubSpec) (hr : ready H = true) : Retrieval H := by
  refine ⟨fun _ D R w c hc hw => (forced_hits D R w c hc hw).2,
    fun x u _ d hi => dilution_mean_shift x u hi d, ?_⟩
  intro N K L enc g z y pick a hk hl ha hu sep hp hm
  let code (j : Fin H.vocab) (i : Fin H.vocab) : ℝ := if j = i then 1 else 0
  have e := collision enc
    (fun k (i : Fin L × Fin H.vocab) => code (pick k i.1) i.2)
    (fun x i => code (g x i.1) i.2) 0
  have hs : ∀ x x', x ≠ x' → ∃ i : Fin L × Fin H.vocab,
      2 * (0 : ℝ) < |code (g x i.1) i.2 - code (g x' i.1) i.2| := by
    intro x x' h
    obtain ⟨t, ht⟩ := sep x x' h
    exact ⟨(t, g x' t), by simp [code, ht]⟩
  obtain ⟨x, ⟨t, j⟩, h⟩ := e hs (by simpa using hk)
  have hn : pick (enc x) t ≠ g x t := by
    intro he
    simp [he] at h
  have hv : 1 < H.vocab := lt_of_le_of_lt (readyChunkBounds hr).1 (readyChunkBounds hr).2
  have f := niah_miss_kl_floor hv hl (z x) (y (enc x)) (g x) ha hu (hp x)
    t _ hn (hm _ _ _)
  exact ⟨x, t, hn, f.2.2.1.trans f.2.2.2.1⟩

/-- Unified Hub-space conjunction of four independent conditional compensation certificates on `H.d`
(no shared training trajectory is asserted across the four conjuncts):
1. Strict outgoing-drift Frobenius contraction (`ridge_outgoing_drift_contraction`);
2. Matrix protected-subspace strict skill improvement (`FT34` / `UR18`);
3. Unconditional span-protected rollback & strict coupled acceptance (`FT36`/`FT65`);
4. Lower-bounded contraction (`0 ≤ q < 1`, `∀ i, c ≤ k i`) with strict descent strictly above `c`
   and exact limit convergence `Filter.Tendsto k Filter.atTop (nhds c)` (`FT75`). -/
def Compensation (H : HubSpec) : Prop :=
  (∀ (N a : ℕ) (X : Rect N a) (E D : Rect N H.d) (W Z : Rect H.d a) (μ : ℝ),
    0 < μ → (X.transpose * X + μ • 1) * (Z - W).transpose =
      X.transpose * ((E + D) - X * W.transpose) → Z ≠ W →
    frobSqRect ((E + D) - X * Z.transpose) < frobSqRect ((E + D) - X * W.transpose)) ∧
  (∀ (m k : ℕ) (A : Rect m H.d) (B : Rect k H.d) (P : Rect H.d H.d)
    (y : RVec m) (d : RVec H.d), B * P = 0 →
    (∀ v, B.mulVec v = 0 → P.mulVec v = v) →
    (A * P).transpose.mulVec (y - (A * P).mulVec d) = 0 →
    0 < dotProduct d ((A * P).transpose.mulVec y) →
    B.mulVec (P.mulVec d) = 0 ∧ skillCost A y (P.mulVec d) < normSq y) ∧
  (∀ x y a b g r : ℝ,
    let t := if y < x ∧ b ≤ a then (y, b) else (x, a)
    (t.1 ≤ x ∧ t.2 ≤ a) ∧ (y = x - g + r → r < g → b ≤ a → t.1 < x)) ∧
  ∀ (k : ℕ → ℝ) (c q : ℝ), 0 ≤ q → q < 1 → (∀ i, c ≤ k i) →
    (∀ i, k (i + 1) - c ≤ q * (k i - c)) →
    (∀ i, c < k i → k (i + 1) < k i) ∧ Filter.Tendsto k Filter.atTop (nhds c)

/-- `DHR09`: Unified Hub-space conjunction of the four independent conditional compensation
certificates (ridge contraction, protected-subspace improvement, guarded rollback, and
lower-bounded convergence above floor `c`) on `H.d`. -/
theorem compensate (H : HubSpec) : Compensation H :=
  ⟨fun _ _ X E D W Z μ h e g => (ridge_outgoing_drift_contraction X E D W Z μ h e g).2,
   fun _ _ => FT34,
   fun x y a b g r => ⟨FT36 x y a b, fun e h l => (FT65 x y a b g r e h l).1⟩,
   fun k c q h u l s => (FT75 k c q h u l s).2⟩

open OneShotQwen35 MinimaxVocab

/-- Two-sided signed Fisher excess-KL comparison between two perturbation arms (`true` vs `false`)
over `Chord.V70.klSoftmax` on `RVec H.vocab` under externally supplied oscillation bounds
(`diamLe`) and remainder Fisher seminorm bounds (`sd`). -/
def CompareKL (H : HubSpec) : Prop :=
  ∀ (m : ℕ) (z : RVec H.vocab) (a : Bool → Fin m → RVec H.vocab)
    (r : Bool → RVec H.vocab) (D e : Bool → ℝ),
    let u := fun b => (∑ i, a b i) + r b
    let t := fun b => √(∑ i, ∑ j, covar z (a b i) (a b j))
    let l := fun b => phi (-(D b)) * (max 0 (t b - e b)) ^ 2
    let h := fun b => phi (D b) * (t b + e b) ^ 2
    let k := fun b => klSoftmax z (z + u b)
    (∀ b, diamLe (u b) (D b)) → (∀ b, sd z (r b) ≤ e b) →
    l true - h false ≤ k true - k false ∧ k true - k false ≤ h true - l false

/-- `DHR10`: Two-sided signed Fisher excess-KL certificate (`l true - h false ≤ k true - k false ≤
h true - l false`) over `Chord.V70.klSoftmax` on `RVec H.vocab` via `FT51`, using readiness to
discharge vocabulary positivity under the supplied `diamLe` and `sd` bounds. -/
theorem signed_excess (H : HubSpec) (hr : ready H = true) : CompareKL H := by
  intro m z a r D e u t l h k hd he
  have f (b : Bool) : l b ≤ k b ∧ k b ≤ h b :=
    FT51 (readyDims hr).2.2.1 z (r b) (a b) (D b) (e b) (hd b) (he b)
  exact ⟨sub_le_sub (f true).1 (f false).2, sub_le_sub (f true).2 (f false).1⟩

/-- Exact-real approximate `H.ops.length`-step telescoping potential certificate over positive
three-objective scalarization `a * K + b * R + c * B` (`0 < a, b, c`) for externally supplied
edge decompositions, common endpoint potential difference, and arbitrary real slack inputs `ε, δ`
(applicable to externally verified rounding/Bellman errors; both `IsLeast` optimality and
three-objective Pareto nondominance hold strictly under the zero-slack premise `ε + δ = 0`). -/
def Bellman (H : HubSpec) : Prop :=
  ∀ (X : Type) (ok : Set X) (K R B : X → ℝ) (a b c : ℝ)
    (edgeCost V : X → ℕ → ℝ) (x : X) (p ε δ : ℝ),
    let n := H.ops.length
    let f := fun y => a * K y + b * R y + c * B y
    0 < a → 0 < b → 0 < c → x ∈ ok →
    (∀ y ∈ ok, f y = ∑ i ∈ range n, edgeCost y i) →
    (∀ y ∈ ok, V y n - V y 0 = p) →
    (∀ y ∈ ok, ∀ i < n, V y (i + 1) - V y i ≤ edgeCost y i + ε) →
    (∀ i < n, edgeCost x i ≤ V x (i + 1) - V x i + δ) →
    (∀ y ∈ ok, f x ≤ f y + n * (ε + δ)) ∧
    (ε + δ = 0 → IsLeast (f '' ok) (f x) ∧
      ∀ y ∈ ok, K y ≤ K x → R y ≤ R x → B y ≤ B x →
        K y = K x ∧ R y = R x ∧ B y = B x)

/-- `DHR11`: Exact-real approximate `H.ops.length`-step telescoping potential certificate: proves
additive slack `f x ≤ f y + H.ops.length * (ε + δ)` for externally supplied edge/potential/slack
data, and restricted to zero total slack (`ε + δ = 0`) proves both global `IsLeast (f '' ok) (f x)`
optimality and three-objective Pareto nondominance across `(K, R, B)`. -/
theorem bellman (H : HubSpec) : Bellman H := by
  intro X ok K R B a b c e V x p ε δ n f ha hb hc hx he hv hl ht
  have bound (y : X) (hy : y ∈ ok) : f x ≤ f y + n * (ε + δ) := by
    have l := sum_le_sum (s := range n) fun i hi => hl y hy i (mem_range.mp hi)
    have u := sum_le_sum (s := range n) fun i hi => ht i (mem_range.mp hi)
    rw [sum_range_sub, hv y hy, sum_add_distrib, ← he y hy, sum_const,
      card_range, nsmul_eq_mul] at l
    rw [sum_add_distrib, sum_range_sub, hv x hx, ← he x hx, sum_const,
      card_range, nsmul_eq_mul] at u
    linarith
  refine ⟨bound, fun h => ?_⟩
  have opt (y : X) (hy : y ∈ ok) : f x ≤ f y := by simpa [h] using bound y hy
  refine ⟨⟨⟨x, hx, rfl⟩, ?_⟩, ?_⟩
  · rintro _ ⟨y, hy, rfl⟩
    exact opt y hy
  · intro y hy hk hr hs
    have zl := opt y hy
    unfold f at zl
    have u := mul_le_mul_of_nonneg_left hk ha.le
    have v := mul_le_mul_of_nonneg_left hr hb.le
    have w := mul_le_mul_of_nonneg_left hs hc.le
    exact ⟨mul_left_cancel₀ ha.ne' (u.antisymm (by linarith)),
      mul_left_cancel₀ hb.ne' (v.antisymm (by linarith)),
      mul_left_cancel₀ hc.ne' (w.antisymm (by linarith))⟩

/-! ## §4. Unified Hub Bundle & Seven-Architecture Transitive Inheritance -/

/-- Complete 12-component Unified Hub Dense-to-Hybrid bundle for a single architecture
specification `H : ParetoHub.HubSpec`: packages structural readiness (`ready H = true`), Module
#42's `HubFailureBundle H`, and all ten Dense-to-Hybrid laws (`StorageLaw`, `Heads H`,
`StrictSplit`, `LocalLaw H`, `RankLaw H`, `Fusion H`, `Retrieval H`, `Compensation H`,
`CompareKL H`, and `Bellman H`). -/
def HubDenseToHybridBundle (H : HubSpec) : Prop :=
  ready H = true ∧ HubFailureBundle H ∧ StorageLaw ∧ Heads H ∧ StrictSplit ∧
  LocalLaw H ∧ RankLaw H ∧ Fusion H ∧ Retrieval H ∧ Compensation H ∧ CompareKL H ∧ Bellman H

/-- `DHR12`: Single-architecture Unified Hub inheritance: any `H : HubSpec` with
`ParetoHub.ready H = true` automatically inherits the complete `HubDenseToHybridBundle H`. -/
theorem inheritReady (H : HubSpec) (h : ready H = true) : HubDenseToHybridBundle H :=
  ⟨h, FT76.1 H h, storage, sum_head_split H, strict_split, local_bound H,
   rank_law H h, fusion H, retrieval H h, compensate H, signed_excess H h, bellman H⟩

/-- `DHR13`: Exact biconditional equivalence `HubDenseToHybridBundle H ↔ ready H = true`, ruling
out any non-ready specification from satisfying the bundle (forward direction projects the explicit
readiness conjunct). -/
theorem bundle_iff (H : HubSpec) : HubDenseToHybridBundle H ↔ ready H = true :=
  ⟨fun h => h.1, inheritReady H⟩

/-- `DHR14`: List-wise transitive inheritance: any architecture family certified by
`hs.all ready = true` transmits `HubDenseToHybridBundle H` to every `H ∈ hs` with zero
per-architecture re-proofs. -/
theorem family (hs : List HubSpec) (h : hs.all ready = true) :
    ∀ H ∈ hs, HubDenseToHybridBundle H :=
  fun H hm => inheritReady H (List.all_eq_true.mp h H hm)

/-- `DHR15`: One-line transitive instantiation of `HubDenseToHybridBundle` across all seven
frontier and canonical Hub architectures in Module #38's `ParetoHub.readyLedger`
(`hubQwen3508B`, `hubQwen354B`, `hubQwen2505B`, `hubNemoChonk95B`, `hubDeepSeekV41`,
`hubQwen38Flash180B`, and `v80ParetoHubCanonical`). -/
theorem seven : ∀ H ∈ [hubQwen3508B, hubQwen354B, hubQwen2505B, hubNemoChonk95B,
    hubDeepSeekV41, hubQwen38Flash180B, v80ParetoHubCanonical], HubDenseToHybridBundle H :=
  family _ ParetoHub.readyLedger

/-! ## §5. Axiom-Free `Qwen2.5-0.5B` Parameter, Window, & Live-Frontier Streaming Cache Ledgers -/

open Chord.V73.GroupedPaged.Subquadratic

/-- Per-KV-group live-frontier streaming cache bytes for a Design-D `SWA(w) + Sink(4) + GDN` group
on `Qwen2.5-0.5B` (`head_dim = 64`, `256 B/tok` per KV group in FP16/BF16, FP32 augmented-moment
recurrent state `4 * 65 * 66 = 17,160 B`). -/
def groupD (w : ℕ) : ℕ := swa 256 (4 * 65 * 66) w 4

/-- Per-KV-group live-frontier streaming cache bytes for a static Dyadic `K = 9` (`W = 256,
S = 4, P = 16`, `276` raw positions + `nodes 16 (pages t)` active frontier nodes) group on
`Qwen2.5-0.5B` at sequence length `t`. Intended validity domain: sequence lengths whose active
dyadic hierarchy fits within `16` levels (e.g. `t = 8,192` and `t = 131,072`; `nodes 16` truncates
beyond `16` levels starting at `t = 3,145,956`). Matches the live-frontier accounting of
`OneShotQwen25Dense.liveBytes` (distinct from the conservative analytical ceiling of
`attn_to_delta_transport_v73.py`). -/
def groupY (t : ℕ) : ℕ := 276 * 256 + nodes 16 (pages t) * (9 * 256 + 512 + 9 * 9 * 8)

/-- Total 24-layer live-frontier streaming cache bytes for a coarse whole-layer `Qwen2.5-0.5B`
hybrid with `m` Design-D layers (first `min m 3` at `W = 26`, remaining `m - 3` at `W = 32`) and
`24 - m` static Dyadic layers at sequence length `t`. Intended validity domain: `m ≤ 24` and
sequence lengths `t` whose active dyadic hierarchy fits within `16` levels (natural subtraction
saturates for `m > 24`). -/
def hybridCache (t m : ℕ) : ℕ :=
  2 * (min m 3 * groupD 26 + (m - 3) * groupD 32 + (24 - m) * groupY t)

/-- Reserved binary tree slot count across `n` levels for Adaptive Dyadic storage at sequence
length `t` (`adaptiveSlots n t = Subquadratic.slots n (t / 16)`). -/
def adaptiveSlots : ℕ → ℕ → ℕ
  | 0, _ => 0
  | n + 1, t => t / 16 + adaptiveSlots n (t / 2)

/-- Adaptive Dyadic streaming byte formula for `g` retained KV groups across `n` tree levels at
capacity/sequence length `t` (`head_dim = 64`, raw KV retained for `t` stored positions). -/
def adaptive (t n g : ℕ) : ℕ := (256 * g + 9) * t + (29 + 901 * g) * adaptiveSlots n t + 88

/-- `DHR17`: Axiom-free kernel `decide` parameter ledger for `Qwen2.5-0.5B`: exact dense teacher
(`494,032,768` via `q25 hubQwen2505B`), 4-tier tied vocabulary (`73,170,944`, saving `62,963,712` =
`183` FFN groups), exact `parity_411m` (`411,457,408` at `57` removed groups), and exact
`cut_20pct_395m` (`394,942,336` at `105` removed groups, strictly `< 80%` while `104` groups
strictly exceeds `80%`). Verifies arithmetic consistency only. -/
theorem parameters :
    q25 hubQwen2505B = 494032768 ∧ tierCost = 73170944 ∧
    151936 * 896 - tierCost = 62963712 ∧ 62963712 = 183 * (3 * 896 * 128) ∧
    student 57 = 411457408 ∧ student 105 = 394942336 ∧
    5 * student 105 < 4 * 494032768 ∧ 4 * 494032768 < 5 * student 104 := by decide

/-- `DHR18`: Axiom-free kernel `decide` per-layer Design-D window byte ledger for `Qwen2.5-0.5B`
(`14 = 7 * 2` GQA, `W ∈ {16, 26, 32, 64, 128, 256}`, plus per-query-head `14`-state comparison
`258,672 B` at `W = 32`). Verifies arithmetic consistency only. -/
theorem windows :
    14 = 7 * 2 ∧ 2 * groupD 16 = 44560 ∧ 2 * groupD 26 = 49680 ∧
    2 * groupD 32 = 52752 ∧ 2 * groupD 64 = 69136 ∧ 2 * groupD 128 = 101904 ∧
    2 * groupD 256 = 167440 ∧ 14 * 4 * 65 * 66 + 36 * 512 = 258672 := by decide

/-- `DHR19`: Axiom-free kernel `decide` `T = 8,192` live-frontier streaming cache ledger for
`Qwen2.5-0.5B`: dense KV (`100,663,296 B`), `D18`/`D16`/`D12` (`2,577,984 B` / `3,018,368 B` /
`3,899,136 B`), matched-byte `2,577,984 B` 12-group intra-layer split (`12 * groupY 8192 +
6 * groupD 26 + 30 * groupD 32 = 2,577,984` and uniform-`W=32` `2,587,200 = 2,577,984 + 9,216`),
explicit `1,024`-position (`5`-level, `124`-slot) bounded archive derivation
(`adaptiveSlots 5 1024 = 124`, `adaptive 1024 5 1 = 386,768 B`, `4 * adaptive 1024 5 1 +
44 * groupD 64 = 3,068,064 B`, strictly `> 30×` compression), single-layer split costs, and
unrestricted Adaptive Dyadic byte footprints (`8` levels, `1,020` slots). Verifies arithmetic
consistency only. -/
theorem cache8 :
    24 * 8192 * 512 = 100663296 ∧ nodes 16 (pages 8192) = 19 ∧
    hybridCache 8192 18 = 2577984 ∧ hybridCache 8192 16 = 3018368 ∧ hybridCache 8192 12 = 3899136 ∧
    12 * groupY 8192 + 6 * groupD 26 + 30 * groupD 32 = 2577984 ∧
    12 * groupY 8192 + 36 * groupD 32 = 2587200 ∧
    2587200 - 2577984 = 9216 ∧
    adaptiveSlots 5 1024 = 124 ∧
    adaptive 1024 5 1 = 386768 ∧
    4 * adaptive 1024 5 1 + 44 * groupD 64 = 3068064 ∧
    30 * 3068064 < 100663296 ∧
    splitCost 1 1 (8192 * 256) (groupD 32) = 2123528 ∧
    splitCost 1 1 (groupY 8192) (groupD 32) = 162848 ∧
    adaptiveSlots 8 8192 = 1020 ∧ adaptive 8192 8 2 = 6135740 ∧
    adaptive 8192 8 1 + groupD 32 = 3145944 := by decide

/-- `DHR20`: Axiom-free kernel `decide` extrapolated `T = 131,072` live-frontier streaming cache
ledger for `Qwen2.5-0.5B` (extrapolated resource accounting beyond Qwen2.5-0.5B's native `32,768`
position configuration): dense KV (`1,610,612,736 B`), `D18`/`D16`/`D12` (`3,076,800 B` /
`3,683,456 B` / `4,896,768 B`), single-layer exact/static split costs, and unrestricted Adaptive
Dyadic byte footprints (`12` levels, `16,380` slots). Verifies arithmetic consistency only. -/
theorem cache128 :
    24 * 131072 * 512 = 1610612736 ∧ nodes 16 (pages 131072) = 31 ∧
    hybridCache 131072 18 = 3076800 ∧ hybridCache 131072 16 = 3683456 ∧
    hybridCache 131072 12 = 4896768 ∧
    splitCost 1 1 (131072 * 256) (groupD 32) = 33580808 ∧
    splitCost 1 1 (groupY 131072) (groupD 32) = 204416 ∧
    adaptiveSlots 12 131072 = 16380 ∧ adaptive 131072 12 2 = 98280380 ∧
    adaptive 131072 12 1 + groupD 32 = 49993944 := by decide

/-- `DHR16`: Exact `Qwen2.5-0.5B` Hub-to-Ledger Consistency Bridge conjoining transitive Hub
inheritance `HubDenseToHybridBundle hubQwen2505B` (`seven`) with the verified `q25 hubQwen2505B`
parameter ledgers (`494,032,768`, `411,457,408`, `394,942,336`) and `T = 8,192` live-frontier
hybrid/split streaming cache ledgers (`2,577,984 B`, `3,018,368 B`, `3,899,136 B`; conjoins
inheritance and arithmetic identities without constructing an operational converted Hub spec). -/
theorem qwen25_bridge :
    HubDenseToHybridBundle hubQwen2505B ∧
    q25 hubQwen2505B = 494032768 ∧
    student 57 = 411457408 ∧
    student 105 = 394942336 ∧
    hybridCache 8192 18 = 2577984 ∧
    12 * groupY 8192 + 6 * groupD 26 + 30 * groupD 32 = 2577984 ∧
    hybridCache 8192 16 = 3018368 ∧
    hybridCache 8192 12 = 3899136 :=
  ⟨seven hubQwen2505B (by simp),
   parameters.1, parameters.2.2.2.2.1, parameters.2.2.2.2.2.1,
   cache8.2.2.1, cache8.2.2.2.2.2.1, cache8.2.2.2.1, cache8.2.2.2.2.1⟩

end
end Chord.V80.DenseToHybridRecipe
