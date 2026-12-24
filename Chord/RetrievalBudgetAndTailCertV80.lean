/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Chord.HorizonParityAndEnvelopeCertV80

/-!
# Chord v8.0 Module `#68`: Retrieval Budget Reallocation, Certified Tail Stopping & Clipped Moment Certificates

Model-agnostic, exact-real (`ℝ`), universal-horizon formalization in Unified Hub space
(`HubSpec`, `DenseAttentionBridge.family`) built directly over Modules `#61`, `#63`, `#64`,
and `#66` (`Chord.HorizonParityAndEnvelopeCertV80`). The natural-number horizon parameters have
no artificial upper cutoff (supporting zero-step trajectories `m = 0`; ordinary `softmaxVec`
normalization requires a nonempty token domain `0 < T`, while positive stopping certificates `Stop`
additionally require a nonempty open set `O`):

1. **§1 (`Budget`) — Sensitivity-Optimal Per-Head `b_open` Reallocation:**
   Global discrete box-constrained integer KKT optimality (`integerKKT`), profitable one-slot
   exchange (`swapStrict`), real-exponent `p > 0` discrete diminishing returns (`powerDiscrete`),
   clamped continuous water-filling optimality (`clampedKKT`), arbitrary sharp-vs-smooth iso-slot
   dominance (`isoSlots`), and exact rational iso-slot witnesses (`powerGain`, `pairWitness`).
2. **§2 (`Tail`, `Chain`, `Search`) — Certified Closed-Mass Tail Stopping, Conditional Coverage & `Run66` Termination:**
   Exact closed-mass & log-partition certificates (`tailMass`, `Fits.bounds`), exact surrogate
   total-variation identity (`Fits.tvExact`, `Fits.tvBound`, `truncTV`), Euclidean value-output
   error (`Fits.output`), exact reverse KL & deficit-parameterized forward KL (`reverseKL`,
   `Fits.forwardKL`, `Fits.positiveKL`), conditional multi-needle opened-set coverage &
   fixed-budget starvation obstruction (`needles`, `singletons`, `combined`, `starvation`),
   conditional per-hop membership, prefix-conditional trajectory TV composition & strict
   word-probability margin decision preservation (`hops`, `trajectory`, `uniformTrajectory`,
   `decision`), one-step and run-wide monotone frontier ratio decrease under size-conserving
   envelope-tightening splits (`frontSound`, `runCover`, `runStop`, `refineStep`,
   `monotoneRun68`), and finite acyclic-forest `Run66` exhaustion to full token coverage and zero
   final ratio (`finish`, `termination`).
3. **§3 (`Cells`, `Keys`, `Softmax`, `Precision`) — Clipped Second-Order Bennett Moment Bounds & Selective High-Precision Key Noise Margin:**
   Exact Bennett kernel secant identity `φ(t) - φ(s) = ((t - s) / 6) * e^r` (`phi68_secant`,
   `phi68_strictMono`, `phi68_deriv_zero`), two-sided clipped second-order mass & log-mass
   sandwiches under the centered enclosure `bounds68` (`momentSandwich68`, `clippedForms68`,
   `logMomentSandwich68`), strict Jensen-gap recovery (`jensenGapRecovery68`), strict formula
   dominance of `mBen68` over `mMax68` for `0 < b` and `var68 ≤ b^2` (`strictUpperTighten68`,
   yielding a strictly tighter certified upper bound whenever `bounds68` holds), aggregation
   relative error & asymptotic rate (`aggReadoutError68`, `aggStrict68`, `aggValue68`,
   `aggRate68`), constructive clipping-necessity & Gaussian-unsoundness witnesses
   (`clipNecessaryWitness68`, `gaussianUnsoundWitness68`), Cauchy-Schwarz key-quantization
   envelope inflation & sharp factor-2 margin threshold (`quantScorePerturb68`,
   `quantEnvelopeSound68`, `keyMarginSurvive68`, `keyMarginFlipWitness68`), simultaneous sharp
   KL (`min (gap (2τ)) (min (τ^2/2) (2τ))`) and `tanh(τ/2)` TV bounds (`quantKLBound68`,
   `quantTVBound68`, `jointQuantTailTV68`), and mixed-precision iso-payload dominance
   (`selectivePrecDominance68`, `selectivePrecWitness68`).
4. **§4 (`Hub`) — Canonical `AttentionHubProfile` / `HeadIdx`, `ExecutableHub.evalLogits` Composition & Unified Transitive 7-Architecture Bridge:**
   Canonical `AttentionHubProfile H` (`nQHeads`, `nKVHeads`, `headDim`, `rotaryPairs`, `qProjDim`,
   `ω`, plus positivity/divisibility/rotary-fit proofs) and `HeadIdx H P := Fin (nt H) × Fin P.nQHeads`
   (`HeadIdx.nonempty`, `HeadIdx.card_eq`, `AttentionHubProfile.qProjDim_pos`, `familyProfileExists68`),
   `rowMoment68`, `rowTail68`, `sevenBudgetTail`, `sevenQuantTail68`, `HeadRow68.certify`,
   `decode68`, `path68` (grouping actual `EX06` propagated sources by completed retrieval count),
   `hubBudgetEvalLogits68` (`BudgetLaw68 P` composing discrete `HeadIdx H P` KKT optimality across
   all `nt H` retrieval layers directly into `ExecutableHub.evalLogits` and positive-temperature
   `Decoding`), `ContAllocLaw68 P` (continuous sensitivity-optimal power allocation specialized
   strictly to `HeadIdx H P` and coupled through `path68` into `ExecutableHub.evalLogits`), the
   strict equal-slot self-comparison (`M = T = S`) canonical-model non-vacuity witness
   `hubBudgetEvalLogitsWitness68`, the profile-bound `sevenRetrievalBudgetAndTailBridge` across all
   7 canonical `HubSpec` families in `DenseAttentionBridge.family` (zero `H`-free or unconstrained
   index piggyback conjuncts), and kernel-reducible `policyTuple68` / `policyLedger68` /
   `policyCertCoupling68`.

All results are conditional mathematical theorems in exact real arithmetic (`ℝ`) at
`trustLevel = 0`, with zero hardcoded model constants (`Rule 7`) and zero hardware or empirical
performance claims.
-/

namespace Chord.V80.RetrievalBudgetAndTailCert
noncomputable section

section Part1
open Finset Real Chord.V73.UnifiedRep Chord.V73.GroupedPaged.Subquadratic
open ParetoHub ExecutableHub AttentionAccuracyAndScalingLaw HorizonParity
open AdaptiveRetrieval (Cell)
open Chord.V67 PromptSubcircuitAndMTP DecodeRegimeOptimization NativeMTPKernel

section Budget
variable {ι : Type} [Fintype ι]

/-- One-slot discrete marginal error reduction `f n - f (n + 1)`. -/
def gain (f : ℕ → ℝ) (n : ℕ) := f n - f (n+1)

/-- Nonnegative, non-increasing discrete marginal gains on integer budgets `[l, u]`. -/
def Diminishing (l u : ℕ) (f : ℕ → ℝ) : Prop :=
  ∀ i j, l ≤ i → i ≤ j → j < u → 0 ≤ gain f j ∧ gain f j ≤ gain f i

theorem priceSum {x y a b : ι → ℝ} {c : ℝ} (hc : 0 ≤ c)
    (hs : ∑ i, y i ≤ ∑ i, x i) (h : ∀ i, a i + c*x i ≤ b i + c*y i) :
    ∑ i, a i ≤ ∑ i, b i := by
  have t := sum_le_sum (s := univ) fun i _ => h i
  rw [sum_add_distrib, sum_add_distrib, ← mul_sum, ← mul_sum] at t
  linarith [mul_le_mul_of_nonneg_left hs hc]

theorem integerKKT {l u B : ℕ} {e : ι → ℕ → ℝ} {x y : ι → ℕ} {c : ℝ}
    (hd : ∀ i, Diminishing l u (e i)) (hx : ∀ i, x i ∈ Set.Icc l u)
    (hy : ∀ i, y i ∈ Set.Icc l u) (sx : ∑ i, x i = B) (sy : ∑ i, y i ≤ B)
    (buy : ∀ i, x i < u → gain (e i) (x i) ≤ c)
    (sell : ∀ i, l < x i → c ≤ gain (e i) (x i - 1)) :
    ∑ i, e i (x i) ≤ ∑ i, e i (y i) := by
  have s : (∑ i, (y i : ℝ)) ≤ ∑ i, (x i : ℝ) := by
    rw [← Nat.cast_sum, ← Nat.cast_sum, sx]
    exact_mod_cast sy
  refine priceSum (le_max_left 0 c) s fun i => ?_
  obtain ⟨a,b⟩ := hx i
  obtain ⟨d,f⟩ := hy i
  rcases le_total (x i) (y i) with h|h
  · suffices ∀ n, x i ≤ n → n ≤ u →
        e i (x i) + max 0 c*x i ≤ e i n + max 0 c*n from this _ h f
    intro n hn
    induction n, hn using Nat.le_induction with
    | base => exact fun _ => le_rfl
    | succ n hn ih =>
      intro hu
      have g := ((hd i _ n a hn hu).2.trans (buy i (by omega))).trans (le_max_right 0 c)
      unfold gain at g
      push_cast
      linarith [ih (by omega)]
  · suffices ∀ n, n ≤ x i → l ≤ n →
        e i (x i) + max 0 c*x i ≤ e i n + max 0 c*n from this _ h d
    intro n hn
    induction hn using Nat.decreasingInduction with
    | self => exact fun _ => le_rfl
    | of_succ n hn ih =>
      intro hl
      obtain ⟨h₀,h₁⟩ := hd i n (x i - 1) hl (by omega) (by omega)
      have g := (max_le h₀ (sell i (by omega))).trans h₁
      unfold gain at g
      specialize ih (by omega)
      push_cast at ih
      linarith

theorem swapStrict {l u : ℕ} (e : ι → ℕ → ℝ) (b : ι → ℕ)
    (hb : ∀ k, b k ∈ Set.Icc l u) {i j : ι} (ne : i ≠ j)
    (hi : b i < u) (hj : l < b j) (h : gain (e j) (b j - 1) < gain (e i) (b i)) :
    ∃ a : ι → ℕ, a i = b i + 1 ∧ a j = b j - 1 ∧ (∀ k, k ≠ i → k ≠ j → a k = b k) ∧
      (∀ k, a k ∈ Set.Icc l u) ∧ (∑ k, a k) = ∑ k, b k ∧
      ∑ k, e k (a k) < ∑ k, e k (b k) := by
  classical
  let a : ι → ℕ := fun k => if k = i then b i + 1 else if k = j then b j - 1 else b k
  have hi' : a i = b i + 1 := by simp [a]
  have hj' : a j = b j - 1 := by simp [a, ne.symm]
  have rest (k) (hk : k ∈ (univ.erase i).erase j) : a k = b k := by
    simp [a, (mem_erase.mp hk).1, (mem_erase.mp (mem_erase.mp hk).2).1]
  have splitSum {M : Type} [AddCommMonoid M] (f : ι → M) :
      ∑ k, f k = (∑ k ∈ (univ.erase i).erase j, f k) + f j + f i := by
    rw [sum_erase_add _ _ (mem_erase.mpr ⟨ne.symm, mem_univ j⟩), sum_erase_add _ _ (mem_univ i)]
  refine ⟨a, hi', hj', fun k hki hkj => by simp [a, hki, hkj], fun k => ?_, ?_, ?_⟩
  · obtain ⟨ha,hb'⟩ := hb k
    simp only [a, Set.mem_Icc]
    have := hb i
    have := hb j
    simp only [Set.mem_Icc] at *
    split_ifs <;> omega
  · rw [splitSum a, splitSum b, sum_congr rfl rest, hi', hj']
    simp only [add_assoc]
    congr 1
    omega
  · unfold gain at h
    rw [Nat.sub_add_cancel (by omega : 1 ≤ b j)] at h
    rw [splitSum (fun k => e k (a k)), splitSum (fun k => e k (b k)),
      sum_congr rfl (fun k hk => congrArg (e k) (rest k hk)), hi', hj']
    linarith

theorem tangent {p x y w : ℝ} (hp : 0 < p) (hx : 0 < x) (hy : 0 < y) (hw : 0 ≤ w) :
    w/x^p + p*(w/x^(p+1))*(x-y) ≤ w/y^p := by
  have h := one_add_mul_self_le_rpow_one_add
    (show -1 ≤ x/y - 1 by linarith [div_pos hx hy]) (show 1 ≤ p+1 by linarith)
  rw [add_sub_cancel, div_rpow hx.le hy.le, rpow_add_one hy.ne' p] at h
  have a := mul_le_mul_of_nonneg_right h hy.le
  rw [← div_div, div_mul_cancel₀ _ hy.ne', add_mul, mul_assoc, sub_mul,
    div_mul_cancel₀ _ hy.ne'] at a
  have t := mul_le_mul_of_nonneg_left a (div_nonneg hw (rpow_pos_of_pos hx (p+1)).le)
  rw [← mul_div_assoc, div_mul_cancel₀ _ (rpow_pos_of_pos hx _).ne'] at t
  have id : w/x^p = w/x^(p+1)*x := by rw [rpow_add_one hx.ne', ← div_div, div_mul_cancel₀ _ hx.ne']
  rw [id]
  linarith

theorem powerDiscrete {l u : ℕ} {p w : ℝ} (hl : 0 < l) (hp : 0 < p) (hw : 0 ≤ w) :
    Diminishing l u (fun n => w/(n : ℝ)^p) := by
  intro i j hi hij _hu
  have pos (n : ℕ) (h : l ≤ n) : 0 < (n : ℝ) := by exact_mod_cast hl.trans_le h
  constructor
  · apply sub_nonneg.mpr
    exact div_le_div_of_nonneg_left hw (rpow_pos_of_pos (pos j (by omega)) _)
      (rpow_le_rpow (pos j (by omega)).le (by exact_mod_cast Nat.le_succ j) hp.le)
  clear _hu
  induction j, hij using Nat.le_induction with
  | base => exact le_rfl
  | succ n hn ih =>
    refine le_trans ?_ ih
    have a := tangent hp (pos (n+1) (by omega)) (pos n (by omega)) hw
    have b := tangent hp (pos (n+1) (by omega)) (pos (n+1+1) (by omega)) hw
    unfold gain
    push_cast at *
    linarith

/-- Box-clamped continuous water-filling allocation `max l (min u ((w / a) ^ (1 / (p + 1))))`. -/
def fill (p a l u w : ℝ) := max l (min u ((w/a)^(p+1)⁻¹))

theorem clampedKKT {p a l u B : ℝ} {w y : ι → ℝ} (hp : 0 < p) (ha : 0 < a)
    (hl : 0 < l) (hu : l ≤ u) (hw : ∀ i, 0 ≤ w i) (hy : ∀ i, y i ∈ Set.Icc l u)
    (sx : ∑ i, fill p a l u (w i) = B) (sy : ∑ i, y i ≤ B) :
    let x := fun i => fill p a l u (w i)
    (∀ i, x i ∈ Set.Icc l u) ∧ ∑ i, w i/(x i)^p ≤ ∑ i, w i/(y i)^p := by
  intro x
  have box (i) : x i ∈ Set.Icc l u := ⟨le_max_left _ _, max_le hu (min_le_left _ _)⟩
  refine ⟨box, priceSum (mul_pos hp ha).le (show ∑ i, y i ≤ ∑ i, x i from sy.trans_eq sx.symm)
    fun i => ?_⟩
  have hx := hl.trans_le (box i).1
  have t := tangent hp hx (hl.trans_le (hy i).1) (hw i)
  have q := rpow_pos_of_pos hx (p+1)
  have z := div_nonneg (hw i) ha.le
  rcases le_total (y i) (x i) with h|h
  · rcases h.eq_or_lt with e|e
    · rw [e]
    have r : x i ≤ (w i/a)^(p+1)⁻¹ := by
      have hl' := (hy i).1.trans_lt e
      unfold x fill at hl' ⊢
      grind
    have g := (le_rpow_inv_iff_of_pos hx.le z (by positivity)).mp r
    have v : a ≤ w i / (x i)^(p+1) := (le_div_iff₀ q).mpr (by rw [mul_comm]; exact (le_div_iff₀ ha).mp g)
    linarith [mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left v hp.le) (sub_nonneg.mpr h)]
  · rcases h.eq_or_lt with e|e
    · rw [e]
    have r : (w i/a)^(p+1)⁻¹ ≤ x i := by
      have hu' := e.trans_le (hy i).2
      unfold x fill at hu' ⊢
      grind
    have g := (rpow_inv_le_iff_of_pos z hx.le (by positivity)).mp r
    have v : w i / (x i)^(p+1) ≤ a := (div_le_iff₀ q).mpr (by rw [mul_comm]; exact (div_le_iff₀ ha).mp g)
    linarith [mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left v hp.le) (sub_nonneg.mpr h)]

end Budget

/-- Two-tier per-head leaf budget assigning `H` slots to `m` sharp heads and `L` to `k` smooth heads. -/
def plan (m k H L : ℕ) : Fin m ⊕ Fin k → ℕ := Sum.elim (fun _ => H) (fun _ => L)

/-- Combined sharp threshold miss penalty plus smooth-head error across `m` sharp and `k` smooth heads. -/
def layer {m k : ℕ} (r : Fin m → ℕ) (J : RVec m) (s : Fin k → ℕ → ℝ)
    (b : Fin m ⊕ Fin k → ℕ) :=
  (∑ i, if b (.inl i) < r i then J i else 0) + ∑ j, s j (b (.inr j))

theorem isoSlots {m k L H b W : ℕ} (r : Fin m → ℕ) (J : RVec m) (s : Fin k → ℕ → ℝ)
    (lo : L ≤ b) (hi : b ≤ H) (cap : H ≤ W) (bal : m*(H-b) = k*(b-L))
    (rank : ∀ i, b < r i ∧ r i ≤ H) {δ : ℝ}
    (smooth : ∀ j, s j L - s j b ≤ δ) (sharp : k*δ < ∑ i, J i) :
    let x := plan m k H L
    let y := plan m k b b
    (∀ i, x i ∈ Set.Icc L W) ∧ (∑ i, x i) = ∑ i, y i ∧
    (∀ i, y (.inl i) < r i ∧ r i ≤ x (.inl i)) ∧
    layer r J s y - layer r J s x = (∑ i, J i) - ∑ j, (s j L - s j b) ∧
    layer r J s x < layer r J s y := by
  intro x y
  have eq : layer r J s y - layer r J s x = (∑ i, J i) - ∑ j, (s j L - s j b) := by
    simp [layer, x, y, plan, fun i => (rank i).1, fun i => not_lt.mpr (rank i).2, sum_sub_distrib]
    ring
  refine ⟨?_, ?_, rank, eq, ?_⟩
  · rintro (i|j) <;> simp [x, plan, Set.mem_Icc] <;> omega
  · simp [x, y, Fintype.sum_sum_type, plan, Nat.add_mul]
    rw [Nat.mul_sub, Nat.mul_sub] at bal
    have := Nat.mul_le_mul_left m hi
    have := Nat.mul_le_mul_left k lo
    omega
  · have t := sum_le_sum (s := univ) fun j _ => smooth j
    simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at t
    linarith

/-- Two-head inverse-budget power-law (`p = 1`) error `w / H + 1 / L`. -/
def pairCost (w : ℝ) (H L : ℕ) := w/H + 1/(L : ℝ)

theorem powerGain {H L b : ℕ} (hL : 0 < L) (h : L < H) (bal : H+L = 2*b) :
    let w := ((H : ℝ)/L)^2
    pairCost w b b - pairCost w H L = ((H : ℝ)-L)^2/(2*b*L^2) ∧
    pairCost w H L < pairCost w b b := by
  intro w
  have hb : 0 < b := by omega
  have hH : 0 < H := by omega
  have e : (H : ℝ) + L = 2*b := by exact_mod_cast bal
  have d : 0 < (H : ℝ)-L := sub_pos.mpr (by exact_mod_cast h)
  suffices pairCost w b b - pairCost w H L = ((H : ℝ)-L)^2/(2*b*L^2) from
    ⟨this, sub_pos.mp (this.symm ▸ (by positivity : 0 < ((H : ℝ)-L)^2/(2*b*L^2)))⟩
  unfold pairCost w
  field_simp
  grind

theorem pairWitness :
    (64+4 = 2*34 ∧ 34 < 60 ∧ 60 ≤ 64 ∧ pairCost 256 64 4 = 17/4 ∧ pairCost 256 34 34 = 257/34 ∧
      pairCost 256 64 4 < pairCost 256 34 34) ∧
    (128+4 = 2*66 ∧ 66 < 120 ∧ 120 ≤ 128 ∧ pairCost 1024 128 4 = 33/4 ∧ pairCost 1024 66 66 = 1025/66 ∧
      pairCost 1024 128 4 < pairCost 1024 66 66) := by
  norm_num [pairCost]

section Tail
variable {T : ℕ} {s w : RVec T} {O : Finset (Fin T)} {ε : ℝ}

/-- Certified closed-tail probability ceiling `a / (1 + a)` from closed-to-open mass ratio `a`. -/
def τ (a : ℝ) := a/(1+a)
/-- Unnormalized exponential token weights `i ↦ exp (s i)`. -/
def expVec68 (s : RVec T) : RVec T := fun i => exp (s i)
/-- Total unnormalized partition sum `∑ i, w i`. -/
def Z (w : RVec T) := ∑ i, w i
/-- Normalized discrete ratio `i ↦ w i / Z w`; forms a valid `ProbVec` under `Fits.prob` (nonnegative weights with positive partition sum). -/
def law (w : RVec T) : RVec T := fun i => w i / Z w
/-- Total mass `∑ i ∈ S, p i` of vector `p` over token subset `S`. -/
def setMass68 (p : RVec T) (S : Finset (Fin T)) := ∑ i ∈ S, p i

/-- Certified closed-mass tail stopping witness (`L ≤ Z_O`, `Z_C ≤ U`, `U / L ≤ ε`). -/
structure Stop (s : RVec T) (O : Finset (Fin T)) (ε : ℝ) where
  /-- Positive lower bound on opened-token partition mass `weight s O`. -/
  L : ℝ
  /-- Upper bound on closed-token partition mass `weight s Oᶜ`. -/
  U : ℝ
  pos : 0 < L
  lower : L ≤ weight s O
  upper : weight s Oᶜ ≤ U
  ratio : U/L ≤ ε

/-- Admissibility of nonnegative surrogate weights `w` matching `exp (s i)` on `O` with closed mass `≤ c.U`. -/
structure Fits (c : Stop s O ε) (w : RVec T) : Prop where
  nn : ∀ i, 0 ≤ w i
  same : ∀ i ∈ O, w i = exp (s i)
  cap : setMass68 w Oᶜ ≤ c.U

variable (c : Stop s O ε)

theorem Stop.exactFit : Fits c (expVec68 s) :=
  ⟨fun i => (exp_pos (s i)).le, fun _ _ => rfl, c.upper⟩

theorem Stop.truncFit : Fits c (mask O (expVec68 s)) := by
  refine ⟨fun i => ?_, fun i hi => by simp [mask, expVec68, hi], ?_⟩
  · unfold mask expVec68
    split <;> positivity
  · have u := (sum_nonneg (s := Oᶜ) fun i _ => (exp_pos (s i)).le).trans c.upper
    have z : setMass68 (mask O (expVec68 s)) Oᶜ = 0 :=
      sum_eq_zero fun i hi => ite_eq_right (mem_compl.mp hi)
    exact z.trans_le u

include c in
theorem Stop.eps : 0 ≤ ε :=
  (div_nonneg ((sum_nonneg (s := Oᶜ) fun i _ => (exp_pos (s i)).le).trans c.upper) c.pos.le).trans c.ratio

theorem tauBounds (h : 0 ≤ ε) : τ ε ≤ ε ∧ (0 < ε → τ ε < ε) := by
  unfold τ
  rw [div_le_iff₀ (by positivity)]
  refine ⟨by nlinarith, fun hp => (div_lt_iff₀ (by positivity)).mpr (by nlinarith)⟩

variable {c}

theorem Fits.total (f : Fits c w) : Z w = weight s O + setMass68 w Oᶜ ∧ 0 < Z w := by
  have e : Z w = weight s O + setMass68 w Oᶜ := by
    rw [Z, ← sum_add_sum_compl O]
    exact congrArg (· + setMass68 w Oᶜ) (sum_congr rfl f.same)
  exact ⟨e, e.symm ▸ add_pos_of_pos_of_nonneg (c.pos.trans_le c.lower) (sum_nonneg fun i _ => f.nn i)⟩

theorem Fits.prob (f : Fits c w) : ProbVec T (law w) := by
  refine ⟨fun i => div_nonneg (f.nn i) f.total.2.le, ?_⟩
  unfold law
  rw [← sum_div]
  exact div_self f.total.2.ne'

theorem Fits.bounds (f : Fits c w) :
    setMass68 (law w) Oᶜ = setMass68 w Oᶜ / (weight s O + setMass68 w Oᶜ) ∧
    setMass68 (law w) Oᶜ ≤ τ ε ∧
    log (Z w) - log (weight s O) = log (1 + setMass68 w Oᶜ / weight s O) ∧
    0 ≤ log (Z w) - log (weight s O) ∧
    log (Z w) - log (weight s O) ≤ log (1+ε) ∧ log (1+ε) ≤ ε := by
  have a := c.pos.trans_le c.lower
  have b : 0 ≤ setMass68 w Oᶜ := sum_nonneg fun i _ => f.nn i
  have h := (div_le_div₀ (b.trans f.cap) f.cap c.pos c.lower).trans c.ratio
  have e := c.eps
  have eq : setMass68 (law w) Oᶜ = setMass68 w Oᶜ / (weight s O + setMass68 w Oᶜ) := by
    unfold setMass68 law
    rw [← sum_div, f.total.1]
    rfl
  refine ⟨eq, ?_, ?_⟩
  · rw [eq, τ, div_le_div_iff₀ (by positivity) (by positivity)]
    linarith [(div_le_iff₀ a).mp h]
  · rw [← log_div f.total.2.ne' a.ne', f.total.1, add_div, div_self a.ne']
    exact ⟨rfl, log_nonneg (by linarith [div_nonneg b a.le]),
      log_le_log (by positivity) (by linarith), by linarith [log_le_sub_one_of_pos (by positivity : 0 < 1+ε)]⟩

variable (c)

include c in
theorem tailMass :
    setMass68 (softmaxVec s) Oᶜ = weight s Oᶜ / (weight s O + weight s Oᶜ) ∧
    setMass68 (softmaxVec s) Oᶜ ≤ τ ε ∧ (0 < ε → setMass68 (softmaxVec s) Oᶜ < ε) := by
  have b := c.exactFit.bounds
  exact ⟨b.1, b.2.1, fun h => b.2.1.trans_lt ((tauBounds c.eps).2 h)⟩

variable {c}

theorem Fits.tvExact (f : Fits c w) :
    tv (softmaxVec s) (law w) =
      max (setMass68 (softmaxVec s) Oᶜ) (setMass68 (law w) Oᶜ) -
        ∑ i ∈ Oᶜ, min (softmaxVec s i) (law w i) := by
  have g := c.exactFit
  have comp (p : RVec T) (h : ProbVec T p) : setMass68 p Oᶜ = 1 - setMass68 p O := by
    have e := sum_compl_add_sum O p
    rw [h.2] at e
    exact eq_sub_of_add_eq e
  have aux (p q : RVec T) (h : ∀ i ∈ O, p i ≤ q i) :
      (∑ i ∈ O, min (p i) (q i)) = min (setMass68 p O) (setMass68 q O) := by
    rw [min_eq_left (show setMass68 p O ≤ setMass68 q O from sum_le_sum h)]
    exact sum_congr rfl fun i hi => min_eq_left (h i hi)
  have eq : (∑ i ∈ O, min (softmaxVec s i) (law w i)) = min (setMass68 (softmaxVec s) O) (setMass68 (law w) O) := by
    rcases le_total (Z w) (Z (expVec68 s)) with h|h
    · refine aux _ _ fun i hi => ?_
      rw [law, f.same i hi]
      exact div_le_div_of_nonneg_left (exp_pos _).le f.total.2 h
    · simp_rw [min_comm (softmaxVec s _) _, min_comm (setMass68 (softmaxVec s) O) _]
      refine aux _ _ fun i hi => ?_
      rw [law, f.same i hi]
      exact div_le_div_of_nonneg_left (exp_pos _).le g.total.2 h
  rw [tv_eq_one_sub_overlap (softmaxVec s) _ g.prob f.prob, overlap, ← sum_add_sum_compl O, eq,
    comp (softmaxVec s) g.prob, comp _ f.prob, max_sub_sub_left]
  ring

theorem Fits.tvBound (f : Fits c w) : tv (softmaxVec s) (law w) ≤ τ ε := by
  rw [f.tvExact]
  exact sub_le_self _ (sum_nonneg fun i _ => le_min (c.exactFit.prob.1 i) (f.prob.1 i)) |>.trans
    (max_le (tailMass c).2.1 f.bounds.2.1)

theorem Fits.output {d : ℕ} (f : Fits c w) (v : Fin T → E66 d) {V : ℝ}
    (hv : ∀ i, ‖v i‖ ≤ V) (hV : 0 ≤ V) :
    ‖(∑ i, softmaxVec s i • v i) - ∑ i, law w i • v i‖ ≤ 2 * τ ε * V := by
  rw [← sum_sub_distrib]
  simp_rw [← sub_smul]
  refine (norm_sum_le _ _).trans ((sum_le_sum
    (g := fun i => |softmaxVec s i - law w i| * V) fun i _ => ?_).trans ?_)
  · rw [norm_smul, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left (hv i) (abs_nonneg _)
  · rw [← sum_mul]
    have h := f.tvBound
    unfold tv at h
    exact mul_le_mul_of_nonneg_right (by linarith) hV

variable (c)

include c in
theorem truncTV :
    tv (softmaxVec s) (law (mask O (expVec68 s))) = setMass68 (softmaxVec s) Oᶜ := by
  have z (i) (hi : i ∈ Oᶜ) : law (mask O (expVec68 s)) i = 0 := by simp [law, mask, mem_compl.mp hi]
  rw [c.truncFit.tvExact, show setMass68 (law (mask O (expVec68 s))) Oᶜ = 0 from sum_eq_zero z,
    max_eq_left (show 0 ≤ setMass68 (softmaxVec s) Oᶜ from sum_nonneg fun i _ => c.exactFit.prob.1 i),
    sum_eq_zero, sub_zero]
  intro i hi
  rw [z i hi]
  exact min_eq_right (c.exactFit.prob.1 i)

include c in
theorem reverseKL :
    KL (law (mask O (expVec68 s))) (softmaxVec s) = log (1 + weight s Oᶜ / weight s O) ∧
    KL (law (mask O (expVec68 s))) (softmaxVec s) ≤ log (1+ε) ∧ log (1+ε) ≤ ε := by
  let q := mask O (expVec68 s)
  have z : Z q = weight s O := by simp [Z, q, mask, sum_ite_mem, weight, expVec68]
  have eq : KL (law q) (softmaxVec s) = log (Z (expVec68 s)) - log (weight s O) := by
    let D := log (Z (expVec68 s)) - log (weight s O)
    calc
      _ = ∑ i, law q i * D := by
        refine sum_congr rfl fun i _ => ?_
        by_cases hi : i ∈ O
        · have h : q i = exp (s i) := c.truncFit.same i hi
          congr 1
          change log ((q i / Z q) / (exp (s i) / Z (expVec68 s))) = _
          have a := c.pos.trans_le c.lower
          have b := c.exactFit.total.2
          rw [h, z, show D = log (Z (expVec68 s) / weight s O) from (log_div b.ne' a.ne').symm]
          congr 1
          field_simp
        · simp [law, q, mask, hi]
      _ = _ := by rw [← sum_mul, show ∑ i, law q i = 1 from c.truncFit.prob.2, one_mul]
  rw [eq]
  have b := c.exactFit.bounds.2.2
  exact ⟨b.1, b.2.2⟩

variable {c}

theorem Fits.forwardKL (f : Fits c w) (pos : ∀ i ∈ Oᶜ, 0 < w i)
    {γ : ℝ} (hg : 0 ≤ γ) (cap : ∀ i ∈ Oᶜ, s i - log (w i) ≤ γ) :
    KL (softmaxVec s) (law w) ≤ log (Z w) - log (Z (expVec68 s)) + setMass68 (softmaxVec s) Oᶜ * γ ∧
    KL (softmaxVec s) (law w) ≤ log (1+ε) + τ ε * γ := by
  let p := softmaxVec s
  let D := log (Z w) - log (Z (expVec68 s))
  have h : KL p (law w) ≤ D + setMass68 p Oᶜ * γ := by
    calc
      _ ≤ ∑ i, (p i * D + if i ∈ Oᶜ then p i * γ else 0) := by
        refine sum_le_sum fun i _ => ?_
        have hw : 0 < w i := by
          by_cases hi : i ∈ O
          · rw [f.same i hi]
            exact exp_pos _
          exact pos i (mem_compl.mpr hi)
        have he : log (p i / law w i) = D + (s i - log (w i)) := by
          change log ((exp (s i) / Z (expVec68 s)) / (w i / Z w)) = _
          rw [log_div (div_pos (exp_pos _) c.exactFit.total.2).ne' (div_pos hw f.total.2).ne',
            log_div (exp_pos _).ne' c.exactFit.total.2.ne', log_div hw.ne' f.total.2.ne', log_exp]
          unfold D
          ring
        rw [he, mul_add]
        refine add_le_add le_rfl ?_
        split
        · next hi => exact mul_le_mul_of_nonneg_left (cap i hi) (c.exactFit.prob.1 i)
        · next hi => simp [f.same i (by simpa using hi)]
      _ = _ := by
        rw [sum_add_distrib, ← sum_mul, show ∑ i, p i = 1 from c.exactFit.prob.2,
          one_mul, sum_ite_mem, univ_inter, ← sum_mul]
        rfl
  exact ⟨h, h.trans (add_le_add (by unfold D; linarith [f.bounds.2.2.2.2.1, c.exactFit.bounds.2.2.2.1])
    (mul_le_mul_of_nonneg_right (tailMass c).2.1 hg))⟩

theorem Fits.positiveKL (f : Fits c w) (pos : ∀ i ∈ Oᶜ, 0 < w i) :
    let A := insert (0 : ℝ) (Oᶜ.image fun i => s i - log (w i))
    KL (softmaxVec s) (law w) ≤ log (1+ε) + τ ε * A.sup' (insert_nonempty _ _) id := by
  intro A
  exact (f.forwardKL pos (le_sup' id (mem_insert_self _ _))
    fun i hi => le_sup' id (mem_insert_of_mem (mem_image_of_mem (fun j => s j - log (w j)) hi))).2

variable (c)
include c

theorem needles {K : ℕ} (N : Fin K → Finset (Fin T))
    (h : ∀ r, τ ε < setMass68 (softmaxVec s) (N r)) (r : Fin K) :
    (N r ∩ O).Nonempty ∧ 0 < setMass68 (softmaxVec s) (N r) - τ ε ∧
    setMass68 (softmaxVec s) (N r) - τ ε ≤ setMass68 (softmaxVec s) (N r ∩ O) := by
  have hs : N r \ O ⊆ Oᶜ := fun _ hi => mem_compl.mpr (mem_sdiff.mp hi).2
  have b : setMass68 (softmaxVec s) (N r \ O) ≤ τ ε :=
    (sum_le_sum_of_subset_of_nonneg hs fun i _ _ => c.exactFit.prob.1 i).trans (tailMass c).2.1
  have l : setMass68 (softmaxVec s) (N r) - τ ε ≤ setMass68 (softmaxVec s) (N r ∩ O) := by
    unfold setMass68 at *
    linarith [sum_inter_add_sum_sdiff (N r) O (softmaxVec s)]
  refine ⟨?_, sub_pos.mpr (h r), l⟩
  by_contra! hem
  have t := (sub_pos.mpr (h r)).trans_le l
  simp [hem, setMass68] at t

theorem singletons {K : ℕ} (i : Fin K → Fin T) (h : ∀ r, τ ε < softmaxVec s (i r)) (r : Fin K) :
    i r ∈ O := by
  obtain ⟨j,hj⟩ := (needles c (fun a => {i a}) (by simpa [setMass68] using h) r).1
  obtain ⟨rfl,hj'⟩ : j = i r ∧ j ∈ O := by simpa using hj
  exact hj'

theorem combined {K : ℕ} (N : Fin K → Finset (Fin T)) :
    setMass68 (softmaxVec s) ((univ.filter fun r => Disjoint (N r) O).biUnion N) ≤ τ ε := by
  refine le_trans ?_ (tailMass c).2.1
  refine sum_le_sum_of_subset_of_nonneg ?_ fun i _ _ => c.exactFit.prob.1 i
  intro i hi
  obtain ⟨r,hr,h⟩ := mem_biUnion.mp hi
  exact mem_compl.mpr (disjoint_left.mp (mem_filter.mp hr).2 h)

omit c

theorem starvation {K b : ℕ} (A : Finset (Fin K)) (ha : A.card ≤ b) (hb : b < K) :
    ∃ i ∉ A, softmaxVec (0 : RVec K) i = 1 / (K : ℝ) := by
  have h : A ≠ univ := by
    intro e
    rw [e, card_univ, Fintype.card_fin] at ha
    omega
  obtain ⟨i,hi⟩ := not_forall.mp (mt eq_univ_of_forall h)
  exact ⟨i, hi, by simp [softmaxVec]⟩

theorem hops {m : ℕ} {n : Fin m → ℕ} {z : ∀ t, RVec (n t)} {A : ∀ t, Finset (Fin (n t))}
    {e : RVec m} (stop : ∀ t, Stop (z t) (A t) (e t)) (i : ∀ t, Fin (n t))
    (h : ∀ t, τ (e t) < softmaxVec (z t) (i t)) (t : Fin m) : i t ∈ A t :=
  singletons (stop t) (fun _ : Fin 1 => i t) (fun _ => h t) 0

end Tail

section Chain
variable {v m k : ℕ} {P Q : PrefixKernel v} {u : Fin k → Fin v}

/-- Single autoregressive step admitting an `ε`-certified stopping certificate and admissible surrogate `q`. -/
def CertifiedStep (p q : RVec v) (ε : ℝ) : Prop :=
  ∃ (s w : RVec v) (O : Finset (Fin v)) (c : Stop s O ε), Fits c w ∧ p = softmaxVec s ∧ q = law w

theorem trajectory (hp : StrictKernel P) (hq : ∀ n a, ProbVec v (Q n a)) (e : ℕ → ℝ)
    (cert : ∀ t ∈ range m, ∀ w : Fin t → Fin v,
      CertifiedStep (P (k+t) (Fin.append u w)) (Q (k+t) (Fin.append u w)) (e t)) :
    trajTV P Q m k u ≤ ∑ t ∈ range m, τ (e t) ∧
    (∑ t ∈ range m, τ (e t)) ≤ ∑ t ∈ range m, e t := by
  have pp : ∀ n a, ProbVec v (P n a) := fun n a => ⟨fun i => ((hp n a).1 i).le, (hp n a).2⟩
  constructor
  · refine (trajectoryTV P Q pp hq m k u).trans (sum_le_sum fun t ht => ?_)
    have h := words P hp t k u
    conv_rhs => rw [← one_mul (τ (e t)), ← h.2, sum_mul]
    refine sum_le_sum fun w _ => mul_le_mul_of_nonneg_left ?_ (h.1 w).le
    obtain ⟨s,w',O,c,f,a,b⟩ := cert t ht w
    rw [a,b]
    exact f.tvBound
  · refine sum_le_sum fun t ht => ?_
    obtain ⟨s,w,O,c,_⟩ := cert t ht (fun _ => Classical.choice (show Nonempty (Fin v) from by
      by_contra! h
      have := (hp k u).2
      simp at this))
    exact (tauBounds c.eps).1

theorem uniformTrajectory (hp : StrictKernel P) (hq : ∀ n a, ProbVec v (Q n a)) {ε δ : ℝ}
    (cert : ∀ t ∈ range m, ∀ w : Fin t → Fin v,
      CertifiedStep (P (k+t) (Fin.append u w)) (Q (k+t) (Fin.append u w)) ε)
    (h : m*ε < δ) : trajTV P Q m k u < δ := by
  have b := trajectory hp hq (fun _ => ε) cert
  exact (b.1.trans b.2).trans_lt (by simpa using h)

theorem decision {D : ℝ} (h : trajTV P Q m k u ≤ D) (a b : Fin m → Fin v)
    (gap : wordProb P m k u b + 2*D < wordProb P m k u a) :
    wordProb Q m k u b < wordProb Q m k u a := by
  let d := fun x => wordProb P m k u x - wordProb Q m k u x
  change (∑ x, |d x|) / 2 ≤ D at h
  have hn : 0 ≤ ∑ x, |d x| := sum_nonneg fun _ _ => abs_nonneg _
  have ne : a ≠ b := by rintro rfl; linarith
  have t : ∑ x ∈ ({a,b} : Finset _), |d x| ≤ ∑ x, |d x| :=
    sum_le_univ_sum_of_nonneg fun _ => abs_nonneg _
  rw [sum_pair ne] at t
  have z := add_le_add (le_abs_self (d a)) (neg_le_abs (d b))
  unfold d at *
  linarith

end Chain

section Search
variable {T n : ℕ} {s : RVec T} {A : Finset (Fin T)}
variable {C : Cell → Cells} {U : Cell → ℝ} {R F D N : Cells}

/-- Closed-frontier mass expression `∑ x ∈ F, |x| * exp (U x)`; bounds `weight s Oᶜ` under the score-cover hypothesis of `frontSound`. -/
def front (U : Cell → ℝ) (F : Cells) := ∑ x ∈ F, (x.card : ℝ) * exp (U x)

/-- Opened token set combining always-open set `A` with popped leaf cells in `D`. -/
def opened (A : Finset (Fin T)) (C : Cell → Cells) (D : Cells) :=
  A ∪ univ.filter fun i : Fin T => ∃ x ∈ D, C x = ∅ ∧ i.val ∈ x

theorem frontSound {O : Finset (Fin T)}
    (cover : ∀ i ∈ Oᶜ, ∃ x ∈ F, i.val ∈ x ∧ s i ≤ U x) :
    weight s Oᶜ ≤ front U F := by
  let f (i : Fin T) (x : Cell) := if i.val ∈ x then exp (U x) else 0
  calc
    _ ≤ ∑ i ∈ Oᶜ, ∑ x ∈ F, f i x := by
      refine sum_le_sum fun i hi => ?_
      obtain ⟨x,hx,hi',hs⟩ := cover i hi
      have h : exp (s i) ≤ f i x := by simpa [f, hi'] using exp_le_exp.mpr hs
      exact h.trans (single_le_sum (f := f i) (fun y _ => by unfold f; split <;> positivity) hx)
    _ ≤ _ := by
      rw [sum_comm]
      refine sum_le_sum fun x _ => ?_
      have b : (Oᶜ.filter fun i => i.val ∈ x).card ≤ x.card :=
        card_le_card_of_injOn Fin.val (fun _ hi => (mem_filter.mp hi).2) Fin.val_injective.injOn
      unfold f
      rw [← sum_filter, sum_const, nsmul_eq_mul]
      exact mul_le_mul_of_nonneg_right (by exact_mod_cast b) (exp_pos _).le

theorem runCover (r : Run66 C U R n F D)
    (roots : ∀ i : Fin T, i ∉ A → ∃ x ∈ R, i.val ∈ x)
    (split : ∀ x, C x ≠ ∅ → ∀ j ∈ x, ∃ y ∈ C x, j ∈ y) :
    ∀ i ∈ (opened A C D)ᶜ, ∃ x ∈ F, i.val ∈ x := by
  induction r with
  | init =>
    intro i hi
    exact roots i fun h => mem_compl.mp hi (mem_union_left _ h)
  | @pop n F D x _ hx _ _ _ ih =>
    intro i hi
    simp only [opened, mem_compl, mem_union, mem_filter, mem_univ, true_and,
      mem_insert, not_or] at hi
    obtain ⟨y,hy,hiy⟩ := ih i (mem_compl.mpr fun h => by
      rcases mem_union.mp h with ha|ha
      · exact hi.1 ha
      obtain ⟨z,hz,h⟩ := (mem_filter.mp ha).2
      exact hi.2 ⟨z,Or.inr hz,h⟩)
    by_cases he : y = x
    · subst y
      obtain ⟨z,hz,h⟩ := split x (fun h => hi.2 ⟨x,Or.inl rfl,h,hiy⟩) _ hiy
      exact ⟨z,mem_union_right _ hz,h⟩
    exact ⟨y,mem_union_left _ (mem_erase.mpr ⟨he,hy⟩),hiy⟩

theorem runStop (r : Run66 C U R n F D)
    (roots : ∀ i : Fin T, i ∉ A → ∃ x ∈ R, i.val ∈ x)
    (split : ∀ x, C x ≠ ∅ → ∀ j ∈ x, ∃ y ∈ C x, j ∈ y)
    (sound : ∀ x ∈ F, ∀ i : Fin T, i.val ∈ x → s i ≤ U x)
    (pos : 0 < weight s (opened A C D)) {ε : ℝ} (test : front U F / weight s (opened A C D) ≤ ε) :
    Nonempty (Stop s (opened A C D) ε) := by
  refine ⟨⟨_, _, pos, le_rfl, frontSound ?_, test⟩⟩
  intro i hi
  obtain ⟨x,hx,h⟩ := runCover r roots split i hi
  exact ⟨x,hx,h,sound x hx i h⟩

theorem refineStep {x : Cell} (hx : x ∈ F) (sep : Disjoint (F.erase x) (C x))
    (size : (∑ y ∈ C x, y.card) ≤ x.card) (tight : ∀ y ∈ C x, U y ≤ U x)
    (pos : 0 < weight s (opened A C D)) :
    let G := F.erase x ∪ C x
    let L := weight s (opened A C D)
    let L' := weight s (opened A C (insert x D))
    front U G ≤ front U F ∧ L ≤ L' ∧ front U G / L' ≤ front U F / L := by
  intro G L L'
  have b : front U G ≤ front U F := by
    unfold front G
    rw [sum_union sep, ← sum_erase_add _ _ hx]
    refine add_le_add le_rfl (le_trans (sum_le_sum
      (g := fun y : Cell => (y.card : ℝ) * exp (U x)) fun y hy =>
        mul_le_mul_of_nonneg_left (exp_le_exp.mpr (tight y hy)) (by positivity)) ?_)
    rw [← sum_mul, ← Nat.cast_sum]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast size) (exp_pos _).le
  have h : L ≤ L' := by
    refine sum_le_sum_of_subset_of_nonneg ?_ fun i _ _ => (exp_pos _).le
    intro i hi
    rcases mem_union.mp hi with h|h
    · exact mem_union_left _ h
    obtain ⟨y,hy,t⟩ := (mem_filter.mp h).2
    exact mem_union_right _ (mem_filter.mpr ⟨mem_univ _, y, mem_insert_of_mem hy,t⟩)
  exact ⟨b,h,div_le_div₀ (sum_nonneg fun _ _ => by positivity) b pos h⟩

theorem monotoneRun68 (r : Run66 C U R n F D)
    (size : ∀ x ∈ D, (∑ y ∈ C x, y.card) ≤ x.card)
    (tight : ∀ x ∈ D, ∀ y ∈ C x, U y ≤ U x)
    (pos : 0 < weight s A) :
    front U F ≤ front U R ∧ weight s A ≤ weight s (opened A C D) ∧
    front U F / weight s (opened A C D) ≤ front U R / weight s A := by
  induction r with
  | init =>
    have ho : opened A C ∅ = A := by
      ext i
      simp [opened]
    rw [ho]
    exact ⟨le_rfl, le_rfl, le_rfl⟩
  | @pop k F' D' x _ hx _ sep _ ih =>
    obtain ⟨hf, hl, hr⟩ := ih
      (fun z hz => size z (mem_insert_of_mem hz))
      (fun z hz y hy => tight z (mem_insert_of_mem hz) y hy)
    obtain ⟨hf', hl', hr'⟩ := refineStep hx sep
      (size x (mem_insert_self _ _))
      (tight x (mem_insert_self _ _))
      (pos.trans_le hl)
    exact ⟨hf'.trans hf, hl.trans hl', hr'.trans hr⟩

/-- Finite acyclic tree forest on node universe `N` with roots `R`, unique parent per child,
and a strictly decreasing `ℕ`-valued rank along all child edges (forbidding all cycles). -/
structure Forest (C : Cell → Cells) (R N : Cells) : Prop where
  roots : R ⊆ N
  child : ∀ x ∈ N, ∀ y ∈ C x, y ∈ N ∧ y ∉ R ∧ y ≠ x
  unique : ∀ x ∈ N, ∀ z ∈ N, ∀ y ∈ C x, y ∈ C z → x = z
  acyclic : ∃ rank : Cell → ℕ, ∀ x ∈ N, ∀ y ∈ C x, rank y < rank x

theorem finish (tree : Forest C R N) (U : Cell → ℝ) :
    ∃ n ≤ N.card, ∃ D, Run66 C U R n ∅ D := by
  suffices ∀ fuel n, ∀ F D, Run66 C U R n F D → n + fuel = N.card → D.card = n →
      Disjoint F D → F ∪ D ⊆ N → (∀ y ∈ F ∪ D, y ∈ R ∨ ∃ z ∈ D, y ∈ C z) →
      ∃ j ≤ N.card, ∃ E, Run66 C U R j ∅ E by
    exact this N.card 0 R ∅ .init (by simp) rfl (by simp) (by simpa using tree.roots)
      (by simp)
  intro fuel
  induction fuel with
  | zero =>
    intro n F D r a b d sub _
    have t := card_le_card sub
    rw [card_union_of_disjoint d] at t
    have z := card_eq_zero.mp (show F.card = 0 by omega)
    exact ⟨n, by omega, D, z ▸ r⟩
  | succ fuel ih =>
    intro n F D r a b d sub src
    rcases F.eq_empty_or_nonempty with e|ne
    · exact ⟨n, by omega, D, e ▸ r⟩
    obtain ⟨x,hx,best⟩ := exists_max_image F U ne
    have fx := disjoint_left.mp d hx
    have nx := sub (mem_union_left _ hx)
    have fresh (y) (hy : y ∈ C x) : y ∉ F ∪ D := by
      intro t
      rcases src y t with h|⟨z,hz,m⟩
      · exact (tree.child x nx y hy).2.1 h
      exact fx ((tree.unique x nx z (sub (mem_union_right _ hz)) y hy m).symm ▸ hz)
    have sep : Disjoint (F.erase x) (C x) :=
      disjoint_left.mpr fun y h hy => fresh y hy (mem_union_left _ (mem_erase.mp h).2)
    refine ih _ _ _ (r.pop hx fx sep best) (by omega) (by rw [card_insert_of_notMem fx,b])
      (disjoint_left.mpr ?_) ?_ ?_
    · intro y hy t
      rcases mem_union.mp hy with h|h
      · exact (mem_insert.mp t).elim (mem_erase.mp h).1 (disjoint_left.mp d (mem_erase.mp h).2)
      exact (mem_insert.mp t).elim (tree.child x nx y h).2.2 fun m => fresh y h (mem_union_right _ m)
    · intro y hy
      simp only [mem_union, mem_erase, mem_insert] at hy
      rcases hy with ((⟨_,h⟩|h)|rfl|h)
      · exact sub (mem_union_left _ h)
      · exact (tree.child x nx y h).1
      · exact nx
      · exact sub (mem_union_right _ h)
    · intro y hy
      have old (t : y ∈ F ∪ D) : y ∈ R ∨ ∃ z ∈ insert x D, y ∈ C z :=
        (src y t).imp_right fun ⟨z,hz,h⟩ => ⟨z,mem_insert_of_mem hz,h⟩
      simp only [mem_union, mem_erase, mem_insert] at hy
      rcases hy with ((⟨_,h⟩|h)|e|h)
      · exact old (mem_union_left _ h)
      · exact Or.inr ⟨x,mem_insert_self _ _,h⟩
      · exact old (mem_union_left _ (e.symm ▸ hx))
      · exact old (mem_union_right _ h)

theorem termination (tree : Forest C R N) (U : Cell → ℝ)
    (roots : ∀ i : Fin T, i ∉ A → ∃ x ∈ R, i.val ∈ x)
    (split : ∀ x, C x ≠ ∅ → ∀ j ∈ x, ∃ y ∈ C x, j ∈ y)
    (pos : 0 < weight s A) {ε : ℝ} (he : 0 ≤ ε) :
    ∃ n ≤ N.card, ∃ D, Run66 C U R n ∅ D ∧ opened A C D = univ ∧
      front U ∅ / weight s (opened A C D) = 0 ∧ Nonempty (Stop s (opened A C D) ε) := by
  obtain ⟨n,hn,D,r⟩ := finish tree U
  have full : opened A C D = univ := by
    refine eq_univ_of_forall fun i => by_contra fun h => ?_
    obtain ⟨x,hx,_⟩ := runCover r roots split i (mem_compl.mpr h)
    exact notMem_empty _ hx
  have z : front U ∅ / weight s (opened A C D) = 0 := by simp [front]
  refine ⟨n,hn,D,r,full,z,runStop r roots split (by simp) (pos.trans_le ?_) (z.trans_le he)⟩
  rw [full]
  exact sum_le_univ_sum_of_nonneg fun _ => (exp_pos _).le

end Search

/-- Standalone helper combining frontier capacity and tail-certified surrogate TV / Euclidean value
error for independently supplied `Run66` and `Stop` witnesses across `DenseAttentionBridge.family`.
Use `HeadRow68.Report` / `HeadRow68.certify` (and `BudgetLaw68`) for the coupled architecture-level
interface sharing a single frontier and clipped tail certificate. -/
theorem sevenBudgetTail {T n P L W : ℕ} {s w : RVec T} {O : Finset (Fin T)} {ε : ℝ}
    {C : Cell → Cells} {U : Cell → ℝ} {R F D : Cells}
    (H : HubSpec) (hh : H ∈ DenseAttentionBridge.family)
    (r : Run66 C U R n F D) (bin : ∀ x, C x = ∅ ∨ (C x).card = 2)
    (hl : 0 < L) (hp : P ≤ 2^L) (roots : R.card = roots66 P L) (cap : L + splits66 C D ≤ W)
    {c : Stop s O ε} (f : Fits c w) (v : Fin T → E66 H.d) {V : ℝ}
    (hv : ∀ i, ‖v i‖ ≤ V) (hV : 0 ≤ V) :
    ready H = true ∧ DenseAttentionBridge.Certified H ∧ Nonempty (HubModel H) ∧
    F.card ≤ W ∧ tv (softmaxVec s) (law w) ≤ τ ε ∧
    ‖(∑ i, softmaxVec s i • v i) - ∑ i, law w i • v i‖ ≤ 2 * τ ε * V := by
  obtain ⟨hr,hc,hm,_⟩ := sevenHorizonParityBridge H hh
  exact ⟨hr,hc,hm,slots66 r bin hl hp roots cap,f.tvBound,f.output v hv hV⟩

end Part1

section Part2
open Chord Chord.V67 Chord.V70 Chord.V73 Chord.V73.UnifiedRep Chord.V73.GroupedPaged.Subquadratic
open Finset Real ParetoHub ExecutableHub AdaptiveRetrieval DenseAttentionBridge
open BridgeTailTightening AttentionAccuracyAndScalingLaw WideCellVarianceCert
open RoPEEnvelopeAndTiltCert HorizonParity

/-- Bennett exponential kernel `φ(t) = (e^t - 1 - t) / t^2` (extended by `1 / 2` at `t = 0`). -/
abbrev phi68 := Qwen38FlashNext.cPlus

theorem phi68_pos (t : ℝ) : 0 < phi68 t := by
  unfold phi68 Qwen38FlashNext.cPlus
  split
  · norm_num
  · rename_i h
    exact div_pos (by linarith [add_one_lt_exp h]) (sq_pos_of_ne_zero h)

private def F68 (t z : ℝ) :=
  if t = 0 then z - z ^ 2 / 2 else ((1 + t * (1 - z)) * exp (t * z) - 1 - t) / t ^ 2

private theorem dF68 (t z : ℝ) : HasDerivAt (F68 t) ((1 - z) * exp (t * z)) z := by
  unfold F68
  by_cases h : t = 0
  · subst t
    simp only [ite_true, zero_mul, exp_zero, mul_one]
    convert! (hasDerivAt_id' z).sub (((hasDerivAt_id' z).pow 2).div_const 2) using 1
    ring
  simp only [ite_eq_right h]
  have dz := hasDerivAt_id' z
  convert! ((((((dz.const_sub 1).const_mul t).const_add 1).mul
    (dz.const_mul t).exp).sub_const 1).sub_const t).div_const (t ^ 2) using 1
  field_simp
  ring

theorem phi68_secant {s t : ℝ} (h : s < t) :
    ∃ r ∈ Set.Icc (min s 0) (max t 0), phi68 t - phi68 s = (t - s) * exp r / 6 := by
  have D (z : ℝ) := (dF68 t z).sub (dF68 s z)
  have G (z : ℝ) : HasDerivAt (fun x : ℝ => x ^ 2 / 2 - x ^ 3 / 3) (z * (1 - z)) z := by
    convert! (((hasDerivAt_id' z).pow 2).div_const 2).sub
      (((hasDerivAt_id' z).pow 3).div_const 3) using 1
    ring
  obtain ⟨z, ⟨hz, hz'⟩, e⟩ := exists_ratio_hasDerivAt_eq_ratio_slope _ _ zero_lt_one
    (continuous_iff_continuousAt.mpr fun x => (D x).continuousAt).continuousOn (fun x _ => D x)
    _ _ (continuous_iff_continuousAt.mpr fun x => (G x).continuousAt).continuousOn (fun x _ => G x)
  have f0 (a : ℝ) : F68 a 0 = 0 := by simp [F68]
  have f1 (a : ℝ) : F68 a 1 = phi68 a := by norm_num [F68, phi68, Qwen38FlashNext.cPlus]
  simp only [Pi.sub_apply, f0, f1, sub_zero] at e
  obtain ⟨r, ⟨hr, hr'⟩, er⟩ := exists_hasDerivAt_eq_slope exp exp (mul_lt_mul_of_pos_right h hz)
    continuous_exp.continuousOn (fun x _ => hasDerivAt_exp x)
  have ez : exp (t * z) - exp (s * z) = exp r * (t * z - s * z) :=
    ((eq_div_iff (by nlinarith)).mp er).symm
  refine ⟨r, ⟨?_, ?_⟩, ?_⟩
  · rcases le_total s 0 with hs | hs
    · exact (min_le_left _ _).trans (by nlinarith)
    · exact (min_le_right _ _).trans (by nlinarith)
  · rcases le_total t 0 with ht | ht
    · exact le_trans (by nlinarith) (le_max_right _ _)
    · exact le_trans (by nlinarith) (le_max_left _ _)
  · apply mul_right_cancel₀ (mul_pos hz (sub_pos.mpr hz')).ne'
    rw [← e, ← mul_sub, ez]
    ring

theorem phi68_strictMono : StrictMono phi68 := by
  intro s t h
  obtain ⟨r, _, e⟩ := phi68_secant h
  exact sub_pos.mp (e.symm ▸ div_pos (mul_pos (sub_pos.mpr h) (exp_pos r)) (by norm_num))

theorem phi68_mono : Monotone phi68 := phi68_strictMono.monotone

theorem phi68_exact (x : ℝ) : exp x = 1 + x + phi68 x * x ^ 2 := by
  unfold phi68 Qwen38FlashNext.cPlus
  split
  · subst x
    simp
  · rename_i h
    rw [div_mul_cancel₀ _ (pow_ne_zero _ h)]
    ring

theorem exp_le_bennett68 {x b : ℝ} (h : x ≤ b) : exp x ≤ 1 + x + phi68 b * x ^ 2 := by
  rw [phi68_exact x]
  gcongr
  exact phi68_mono h

theorem bennett_le_exp68 {x a : ℝ} (h : -a ≤ x) : 1 + x + phi68 (-a) * x ^ 2 ≤ exp x := by
  rw [phi68_exact x]
  gcongr
  exact phi68_mono h

open Filter in
theorem phi68_deriv_zero : HasDerivAt phi68 (1 / 6) 0 := by
  have e : ∀ᶠ t : ℝ in nhdsWithin 0 {0}ᶜ, exp (min t 0) / 6 ≤ _root_.slope phi68 0 t ∧
      _root_.slope phi68 0 t ≤ exp (max t 0) / 6 := by
    filter_upwards [self_mem_nhdsWithin] with t ht
    have hn : t ≠ 0 := ht
    obtain ⟨r, hr, he⟩ : ∃ r ∈ Set.Icc (min t 0) (max t 0),
        phi68 t - phi68 0 = t * exp r / 6 := by
      rcases hn.lt_or_gt with h | h
      · obtain ⟨r, hr, he⟩ := phi68_secant h
        exact ⟨r, ⟨hr.1, hr.2.trans (max_le (le_max_right _ _) (le_max_right _ _))⟩, by linarith⟩
      · obtain ⟨r, hr, he⟩ := phi68_secant h
        exact ⟨r, ⟨(le_min (min_le_right _ _) (min_le_right _ _)).trans hr.1, hr.2⟩, by linarith⟩
    rw [slope_def_field, sub_zero, he, show t * exp r / 6 / t = exp r / 6 by field_simp]
    exact ⟨by gcongr; exact hr.1, by gcongr; exact hr.2⟩
  apply hasDerivAt_iff_tendsto_slope.mpr
  refine Tendsto.squeeze' ?_ ?_ (e.mono fun _ h => h.1) (e.mono fun _ h => h.2)
  · simpa using (show Continuous (fun t : ℝ => exp (min t 0) / 6) by fun_prop).continuousWithinAt
      (s := {0}ᶜ) (x := 0) |>.tendsto
  · simpa using (show Continuous (fun t : ℝ => exp (max t 0) / 6) by fun_prop).continuousWithinAt
      (s := {0}ᶜ) (x := 0) |>.tendsto

section Cells
variable {u v : Cell} {s : ℕ → ℝ} {a b : ℝ}

/-- Empirical population score variance over cell `u`. -/
def var68 (s : ℕ → ℝ) (u : Cell) := meanLogit (fun i => (s i - meanLogit s u) ^ 2) u
/-- Zeroth-order Jensen closed-cell mass `|u| * exp (meanLogit s u)`. -/
def M0 (s : ℕ → ℝ) (u : Cell) := u.card * exp (meanLogit s u)
/-- Second-order Bennett multiplier `1 + phi68 t * var68 s u`. -/
def factor68 (s : ℕ → ℝ) (u : Cell) (t : ℝ) := 1 + phi68 t * var68 s u
/-- Unclipped second-order Bennett mass formula `M0 * (1 + phi68 b * var68)`; certified `≥ mass u s` under `bounds68` (`momentSandwich68`). -/
def mBen68 (s : ℕ → ℝ) (u : Cell) (b : ℝ) := M0 s u * factor68 s u b
/-- Second-order Bennett mass formula `M0 * (1 + phi68 (-a) * var68)`; certified `≤ mass u s` under `bounds68` (`momentSandwich68`). -/
def mLo68 (s : ℕ → ℝ) (u : Cell) (a : ℝ) := mBen68 s u (-a)
/-- Max-spread mass formula `M0 * exp b = |u| * exp (μ + b)`; certified `≥ mass u s` under `bounds68` (`momentSandwich68`). -/
def mMax68 (s : ℕ → ℝ) (u : Cell) (b : ℝ) := M0 s u * exp b
/-- Clipped second-order mass formula `min mBen68 mMax68`; certified `≥ mass u s` under `bounds68` (`momentSandwich68`). -/
def mHi68 (s : ℕ → ℝ) (u : Cell) (b : ℝ) := min (mBen68 s u b) (mMax68 s u b)
/-- Second-order normalized log-mass formula `μ + log (1 + phi68 (-a) * var68)`; certified `≤ log (mass u s / |u|)` for nonempty `u` under `bounds68` (`logMomentSandwich68`). -/
def logL2nd68 (s : ℕ → ℝ) (u : Cell) (a : ℝ) := meanLogit s u + log (factor68 s u (-a))
/-- Clipped second-order normalized log-mass formula `μ + min (log (1 + phi68 b * var68)) b`; certified `≥ log (mass u s / |u|)` for nonempty `u` under `bounds68` (`logMomentSandwich68`). -/
def logU2nd68 (s : ℕ → ℝ) (u : Cell) (b : ℝ) := meanLogit s u + min (log (factor68 s u b)) b
/-- Centered score enclosure `-a ≤ s i - meanLogit s u ≤ b` across all tokens `i ∈ u`. -/
def bounds68 (s : ℕ → ℝ) (u : Cell) (a b : ℝ) :=
  ∀ i ∈ u, -a ≤ s i - meanLogit s u ∧ s i - meanLogit s u ≤ b

theorem var68_nonneg (s : ℕ → ℝ) (u : Cell) : 0 ≤ var68 s u :=
  div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _)

private theorem base68 (s : ℕ → ℝ) (hu : u.Nonempty) : 0 < M0 s u :=
  mul_pos (Nat.cast_pos.mpr hu.card_pos) (exp_pos _)

private theorem centered68 (s : ℕ → ℝ) (hu : u.Nonempty) : ∑ i ∈ u, (s i - meanLogit s u) = 0 := by
  rw [sum_sub_distrib, sum_const, nsmul_eq_mul, meanLogit,
    mul_div_cancel₀ _ (Nat.cast_pos.mpr hu.card_pos).ne', sub_self]

theorem varMerge68 (s : ℕ → ℝ) (hd : Disjoint u v) (hu : u.Nonempty) (hv : v.Nonempty) :
    var68 s (u ∪ v) = (u.card * var68 s u + v.card * var68 s v +
      (u.card * (v.card : ℝ) / (u.card + (v.card : ℝ))) * (meanLogit s u - meanLogit s v) ^ 2) /
      (u.card + (v.card : ℝ)) := by
  unfold var68
  have hn : 0 < (u.card : ℝ) := Nat.cast_pos.mpr hu.card_pos
  have hm : 0 < (v.card : ℝ) := Nat.cast_pos.mpr hv.card_pos
  simp only [meanLogit, mul_div_cancel₀ _ hn.ne', mul_div_cancel₀ _ hm.ne']
  have e := chanScalarMerge s hd hu hv
  simp only [meanLogit, card_union_of_disjoint hd, Nat.cast_add] at e ⊢
  rw [e]

private theorem sum68 (s : ℕ → ℝ) (hu : u.Nonempty) (t : ℝ) :
    mBen68 s u t = ∑ i ∈ u, exp (meanLogit s u) *
      (1 + (s i - meanLogit s u) + phi68 t * (s i - meanLogit s u) ^ 2) := by
  have hn : 0 < (u.card : ℝ) := Nat.cast_pos.mpr hu.card_pos
  rw [← mul_sum, sum_add_distrib, sum_add_distrib, centered68 s hu, sum_const, nsmul_eq_mul,
    ← mul_sum, mBen68, M0, factor68, var68]
  unfold meanLogit
  field_simp
  ring

theorem momentSandwich68 (hu : u.Nonempty) (h : bounds68 s u a b) :
    M0 s u ≤ mLo68 s u a ∧ mLo68 s u a ≤ mass u s ∧
    mass u s ≤ mHi68 s u b ∧ mHi68 s u b ≤ mMax68 s u b := by
  have eq (i : ℕ) : exp (s i) = exp (meanLogit s u) * exp (s i - meanLogit s u) := by
    rw [← exp_add, add_sub_cancel]
  refine ⟨le_mul_of_one_le_right (base68 s hu).le
    (le_add_of_nonneg_right (mul_nonneg (phi68_pos _).le (var68_nonneg s u))),
    ?_, le_min ?_ ?_, min_le_right _ _⟩
  · rw [mLo68, sum68 s hu]
    refine sum_le_sum fun i hi => ?_
    rw [eq]
    exact mul_le_mul_of_nonneg_left (bennett_le_exp68 (h i hi).1) (exp_pos _).le
  · rw [sum68 s hu]
    refine sum_le_sum fun i hi => ?_
    rw [eq]
    exact mul_le_mul_of_nonneg_left (exp_le_bennett68 (h i hi).2) (exp_pos _).le
  · rw [mMax68, M0, mul_assoc, ← exp_add, ← nsmul_eq_mul]
    exact sum_le_card_nsmul _ _ _ fun i hi => exp_le_exp.mpr (by linarith [(h i hi).2])

theorem clippedForms68 (s : ℕ → ℝ) (u : Cell) (b : ℝ) :
    mHi68 s u b = M0 s u * min (factor68 s u b) (exp b) ∧
    logU2nd68 s u b = min (meanLogit s u + log (factor68 s u b)) (meanLogit s u + b) :=
  ⟨(mul_min_of_nonneg _ _ (mul_nonneg (Nat.cast_nonneg _) (exp_pos _).le)).symm, add_min _ _ _⟩

theorem logMomentSandwich68 (hu : u.Nonempty) (h : bounds68 s u a b) :
    meanLogit s u ≤ logL2nd68 s u a ∧ logL2nd68 s u a ≤ log (mass u s / u.card) ∧
    log (mass u s / u.card) ≤ logU2nd68 s u b ∧ logU2nd68 s u b ≤ meanLogit s u + b := by
  obtain ⟨_, hl, hh, _⟩ := momentSandwich68 hu h
  have hn : 0 < (u.card : ℝ) := Nat.cast_pos.mpr hu.card_pos
  have hp : 0 < mass u s := sum_pos (fun _ _ => exp_pos _) hu
  have hf (t : ℝ) : 1 ≤ factor68 s u t :=
    le_add_of_nonneg_right (mul_nonneg (phi68_pos _).le (var68_nonneg s u))
  refine ⟨le_add_of_nonneg_right (log_nonneg (hf _)),
    (le_log_iff_exp_le (div_pos hp hn)).mpr ((le_div_iff₀' hn).mpr ?_),
    (log_le_iff_le_exp (div_pos hp hn)).mpr ((div_le_iff₀' hn).mpr ?_),
    add_le_add_right (min_le_right _ _) _⟩
  · rw [logL2nd68, exp_add, exp_log (lt_of_lt_of_le zero_lt_one (hf _)), ← mul_assoc]
    exact hl
  · rw [logU2nd68, exp_add, exp_monotone.map_min, exp_log (lt_of_lt_of_le zero_lt_one (hf _)),
      ← mul_assoc, ← M0, ← (clippedForms68 s u b).1]
    exact hh

theorem jensenGapRecovery68 (hu : u.Nonempty) (h : bounds68 s u a b) (hv : 0 < var68 s u) :
    M0 s u < mLo68 s u a ∧ mLo68 s u a < mass u s ∧ meanLogit s u < logL2nd68 s u a := by
  have hf : 1 < factor68 s u (-a) := lt_add_of_pos_right _ (mul_pos (phi68_pos _) hv)
  refine ⟨lt_mul_of_one_lt_right (base68 s hu) hf, ?_, lt_add_of_pos_right _ (log_pos hf)⟩
  have hz := centered68 s hu
  have ha : -a ≤ 0 := by
    by_contra! ha
    exact (sum_pos (fun i hi => ha.trans_le (h i hi).1) hu).ne' hz
  have hp : ∃ i ∈ u, 0 < s i - meanLogit s u := by
    by_contra! he
    have z := (sum_eq_zero_iff_of_nonpos he).mp hz
    have e : var68 s u = 0 := by
      unfold var68 meanLogit
      rw [sum_eq_zero (fun i hi => by rw [show s i - (∑ j ∈ u, s j) / u.card = 0 from z i hi]; simp),
        zero_div]
    exact hv.ne' e
  obtain ⟨i, hi, hp⟩ := hp
  have eq (j : ℕ) : exp (s j) = exp (meanLogit s u) * exp (s j - meanLogit s u) := by
    rw [← exp_add, add_sub_cancel]
  rw [mLo68, sum68 s hu]
  refine sum_lt_sum (fun j hj => ?_) ⟨i, hi, ?_⟩
  · rw [eq]
    exact mul_le_mul_of_nonneg_left (bennett_le_exp68 (h j hj).1) (exp_pos _).le
  · rw [eq, phi68_exact (s i - meanLogit s u)]
    exact mul_lt_mul_of_pos_left (add_lt_add_right
      (mul_lt_mul_of_pos_right (phi68_strictMono (ha.trans_lt hp)) (pow_pos hp 2)) _) (exp_pos _)

theorem strictUpperTighten68 (hu : u.Nonempty) (hb : 0 < b) (hv : var68 s u ≤ b ^ 2) :
    mHi68 s u b = mBen68 s u b ∧ mBen68 s u b < mMax68 s u b ∧
    logU2nd68 s u b < meanLogit s u + b := by
  have hf : factor68 s u b < exp b := by
    unfold factor68
    linarith [phi68_exact b, mul_le_mul_of_nonneg_left hv (phi68_pos b).le]
  have hm := mul_lt_mul_of_pos_left hf (base68 s hu)
  have hp : 0 < factor68 s u b :=
    add_pos_of_pos_of_nonneg zero_lt_one (mul_nonneg (phi68_pos _).le (var68_nonneg s u))
  exact ⟨min_eq_left hm.le, hm, add_lt_add_right
    ((min_le_left _ _).trans_lt ((log_lt_iff_lt_exp hp).mpr hf)) _⟩

theorem aggReadoutError68 (hu : u.Nonempty) (h : bounds68 s u a b)
    {m : ℝ} (hm : m ∈ Set.Icc (mLo68 s u a) (mHi68 s u b)) :
    |m - mass u s| / mass u s ≤ (mHi68 s u b - mLo68 s u a) / mLo68 s u a ∧
    (mHi68 s u b - mLo68 s u a) / mLo68 s u a ≤ (phi68 b - phi68 (-a)) * var68 s u := by
  obtain ⟨hl, hs, ht, _⟩ := momentSandwich68 hu h
  have hp := (base68 s hu).trans_le hl
  have e := abs_sub_le_iff.mpr (And.intro (sub_le_sub hm.2 hs) (sub_le_sub ht hm.1))
  refine ⟨div_le_div₀ ((abs_nonneg _).trans e) e hp hs, ?_⟩
  calc
    _ ≤ (mBen68 s u b - mLo68 s u a) / M0 s u :=
      div_le_div₀ (sub_nonneg.mpr ((hs.trans ht).trans (min_le_left _ _)))
        (sub_le_sub (min_le_left _ _) le_rfl) (base68 s hu) hl
    _ = _ := by
      apply (div_eq_iff (base68 s hu).ne').mpr
      unfold mLo68 mBen68 factor68
      ring

theorem aggStrict68 (hu : u.Nonempty) (h : bounds68 s u a b) (hv : 0 < var68 s u)
    {m : ℝ} (hm : m ∈ Set.Icc (mLo68 s u a) (mHi68 s u b)) :
    |m - mass u s| / mass u s < (mHi68 s u b - mLo68 s u a) / mLo68 s u a := by
  obtain ⟨hl, hs, ht, _⟩ := momentSandwich68 hu h
  have e := (jensenGapRecovery68 hu h hv).2.1
  have hp := (base68 s hu).trans_le hl
  exact (div_le_div_of_nonneg_right
    (abs_sub_le_iff.mpr ⟨sub_le_sub hm.2 hs, sub_le_sub ht hm.1⟩) (hp.trans e).le).trans_lt
      (div_lt_div_of_pos_left (sub_pos.mpr (e.trans_le ht)) hp e)

theorem aggValue68 {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (v : E)
    (hu : u.Nonempty) (h : bounds68 s u a b) {m : ℝ} (hm : m ∈ Set.Icc (mLo68 s u a) (mHi68 s u b)) :
    ‖(m / mass u s) • v - v‖ ≤ (phi68 b - phi68 (-a)) * var68 s u * ‖v‖ := by
  have hp : 0 < mass u s := sum_pos (fun _ _ => exp_pos _) hu
  have ev (t : ℝ) : t • v - v = (t - 1) • v := by rw [sub_smul, one_smul]
  rw [ev, div_sub_one hp.ne', norm_smul, Real.norm_eq_abs, abs_div, abs_of_pos hp]
  obtain ⟨h₁, h₂⟩ := aggReadoutError68 hu h hm
  exact mul_le_mul_of_nonneg_right (h₁.trans h₂) (norm_nonneg _)

theorem aggRate68 (ha : 0 ≤ a) (hb : 0 ≤ b) (s : ℕ → ℝ) (u : Cell) :
    (phi68 b - phi68 (-a)) * var68 s u ≤ (a + b) * exp b / 6 * var68 s u := by
  refine mul_le_mul_of_nonneg_right ?_ (var68_nonneg s u)
  rcases (show -a ≤ b by linarith).eq_or_lt with h | h
  · rw [h, sub_self]
    positivity
  obtain ⟨r, hr, e⟩ := phi68_secant h
  rw [e, show b - -a = a + b by ring]
  gcongr
  exact hr.2.trans (max_le le_rfl hb)

theorem clipNecessaryWitness68 :
    let u : Cell := {0, 1, 2, 3}
    let s : ℕ → ℝ := fun i => if i = 0 then -3 else 1
    bounds68 s u 3 1 ∧ meanLogit s u = 0 ∧ var68 s u = 3 ∧
    exp 1 < factor68 s u 1 ∧ mMax68 s u 1 < mBen68 s u 1 ∧ mHi68 s u 1 = mMax68 s u 1 := by
  intro u s
  have hm : meanLogit s u = 0 := by norm_num [s, u, meanLogit]
  have hv : var68 s u = 3 := by rw [var68, hm]; norm_num [s, u, meanLogit]
  have he : exp 1 < factor68 s u 1 := by
    rw [factor68, hv, phi68_exact 1]
    have hp := phi68_strictMono (show (0 : ℝ) < 1 by norm_num)
    rw [show phi68 0 = 1 / 2 by simp [phi68, Qwen38FlashNext.cPlus]] at hp
    linarith
  have hc := mul_lt_mul_of_pos_left he (base68 s (show u.Nonempty from ⟨0, by simp [u]⟩))
  refine ⟨?_, hm, hv, he, hc, min_eq_right hc.le⟩
  intro i _
  rw [hm]
  unfold s
  split <;> norm_num

theorem gaussianUnsoundWitness68 :
    let u : Cell := {0, 1, 2, 3}
    let s : ℕ → ℝ := fun i => if i = 0 then 3 else -1
    bounds68 s u 1 3 ∧ meanLogit s u = 0 ∧ var68 s u = 3 ∧
    M0 s u * exp (var68 s u / 2) < mass u s := by
  intro u s
  have hm : meanLogit s u = 0 := by norm_num [s, u, meanLogit]
  have hv : var68 s u = 3 := by rw [var68, hm]; norm_num [s, u, meanLogit]
  refine ⟨?_, hm, hv, ?_⟩
  · intro i _
    rw [hm]
    unfold s
    split <;> norm_num
  · have h : 2 < exp (3 / 4) := by
      have h₀ := bennett_le_exp68 (a := 0) (x := 3 / 4) (by norm_num)
      norm_num [phi68, Qwen38FlashNext.cPlus] at h₀
      linarith
    have h' : 4 < exp (3 / 2) := by
      rw [show (3 : ℝ) / 2 = 3 / 4 + 3 / 4 by norm_num, exp_add]
      nlinarith
    have h'' := mul_lt_mul_of_pos_right h' (exp_pos (3 / 2))
    rw [← exp_add, show (3 : ℝ) / 2 + 3 / 2 = 3 by norm_num] at h''
    rw [M0, hm, hv]
    norm_num [u, s, mass]
    linarith [exp_pos (-1)]

end Cells

section Keys
variable {d T : ℕ} {η Δ : ℝ}

theorem quantScorePerturb68 (q : E66 d) {k k' : E66 d} (h : ‖k' - k‖ ≤ η) :
    |inner ℝ q k' - inner ℝ q k| ≤ ‖q‖ * η := by
  rw [← inner_sub_right]
  exact (abs_real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_left h (norm_nonneg _))

theorem quantEnvelopeSound68 {u : Cell} (q : E66 d) {k k' : ℕ → E66 d} {U : ℝ}
    (h : ∀ i ∈ u, ‖k' i - k i‖ ≤ η) (he : ∀ i ∈ u, inner ℝ q (k' i) ≤ U) :
    ∀ i ∈ u, inner ℝ q (k i) ≤ U + ‖q‖ * η := by
  intro i hi
  linarith [(abs_le.mp (quantScorePerturb68 q (h i hi))).1, he i hi]

theorem keyMarginSurvive68 (q : E66 d) {k k' : Fin T → E66 d} (i : Fin T)
    (h : ∀ j, ‖k' j - k j‖ ≤ η)
    (hm : ∀ j, j ≠ i → 2 * ‖q‖ * η < inner ℝ q (k i) - inner ℝ q (k j)) :
    ∀ j, j ≠ i → inner ℝ q (k' j) < inner ℝ q (k' i) := by
  intro j hj
  linarith [(abs_le.mp (quantScorePerturb68 q (h i))).1,
    (abs_le.mp (quantScorePerturb68 q (h j))).2, hm j hj]

theorem keyMarginFlipWitness68 {q : E66 d} (hq : q ≠ 0) (he : 0 < η) (hm : Δ < 2 * ‖q‖ * η) :
    ∃ k₀ k₁ δ₀ δ₁ : E66 d, inner ℝ q k₀ - inner ℝ q k₁ = Δ ∧ ‖δ₀‖ ≤ η ∧ ‖δ₁‖ ≤ η ∧
      inner ℝ q (k₀ + δ₀) < inner ℝ q (k₁ + δ₁) := by
  have hn := norm_pos_iff.mpr hq
  let w := (η / ‖q‖) • q
  have hw : ‖w‖ = η := by
    unfold w
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (div_pos he hn),
      div_mul_cancel₀ _ hn.ne']
  have hi : inner ℝ q w = η * ‖q‖ := by
    unfold w
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq]
    field_simp
  let k := (Δ / ‖q‖ ^ 2) • q
  have hk : inner ℝ q k = Δ := by
    unfold k
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq, div_mul_cancel₀ _ (pow_ne_zero _ hn.ne')]
  refine ⟨k, 0, -w, w, by rw [hk, inner_zero_right, sub_zero], (norm_neg _).trans_le hw.le, hw.le, ?_⟩
  rw [zero_add, inner_add_right, inner_neg_right, hk, hi]
  linarith

end Keys

open PromptSubcircuitAndMTP (sliced slicedExact)
open PromptSubcircuitAndMTP renaming tv → TV

section Softmax
variable {T : ℕ} {x y : RVec T} {τ : ℝ}

theorem quantLogZ68 (ht : 0 < T) (h : ∀ i, |y i - x i| ≤ τ) :
    |logSumExp y - logSumExp x| ≤ τ :=
  (output_logit_ce_and_softmax_tv_cert ht x y ((abs_nonneg _).trans (h ⟨0, ht⟩)) h).1

theorem quantWeightRatio68 (ht : 0 < T) (h : ∀ i, |y i - x i| ≤ τ) (i : Fin T) :
    exp (-2 * τ) * softmaxVec x i ≤ softmaxVec y i ∧
    softmaxVec y i ≤ exp (2 * τ) * softmaxVec x i := by
  have e (z : RVec T) : softmaxVec z i = exp (z i - logSumExp z) := by
    rw [exp_sub, logSumExp, exp_log (sum_exp_pos ht z)]
    rfl
  rw [e x, e y, ← exp_add, ← exp_add, exp_le_exp, exp_le_exp]
  constructor <;> linarith [abs_le.mp (quantLogZ68 ht h), abs_le.mp (h i)]

theorem quantKLBound68 (ht : 0 < T) (h : ∀ i, |y i - x i| ≤ τ) :
    klSoftmax x y ≤ min (DenseAttentionBridge.gap (2 * τ)) (min (τ ^ 2 / 2) (2 * τ)) := by
  have hn := (abs_nonneg _).trans (h ⟨0, ht⟩)
  have hg := (envelope ht x y (fun _ => (0 : ℝ)) hn le_rfl (fun _ => by simp) h).2.1
  refine le_min hg (le_min (hg.trans ?_) ?_)
  · linarith [gapBound (show 0 ≤ 2 * τ by positivity)]
  · calc
      _ ≤ ∑ i, softmaxVec x i * (2 * τ) := by
        refine sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (softmaxVec_pos ht x i).le
        apply (log_le_iff_le_exp (div_pos (softmaxVec_pos ht x i) (softmaxVec_pos ht y i))).mpr
        rw [div_le_iff₀ (softmaxVec_pos ht y i)]
        exact (quantWeightRatio68 ht (x := y) (y := x)
          (fun j => (abs_sub_comm _ _).trans_le (h j)) i).2
      _ = _ := by rw [← sum_mul, sum_softmaxVec_eq_one ht, one_mul]

theorem quantTVBound68 (ht : 0 < T) (h : ∀ i, |y i - x i| ≤ τ) :
    TV (softmaxVec x) (softmaxVec y) ≤ min (tanh (τ / 2)) (τ / 2) := by
  have hn := (abs_nonneg _).trans (h ⟨0, ht⟩)
  refine le_min ?_ ?_
  · have e := (output_logit_ce_and_softmax_tv_cert ht x y hn h).2.2.1
    simp_rw [abs_sub_comm (softmaxVec y _)] at e
    exact (div_le_iff₀' (by norm_num : (0 : ℝ) < 2)).mpr e
  · have e := (rewardPin _ _ (fun _ => 0) (softmaxVec_pos ht x) (softmaxVec_pos ht y)
      (sum_softmaxVec_eq_one ht x) (sum_softmaxVec_eq_one ht y) (fun _ => ⟨le_rfl, zero_le_one⟩)).2
    refine e.trans (Real.sqrt_le_iff.mpr ⟨by positivity, ?_⟩)
    change klSoftmax x y / 2 ≤ _
    linarith [((quantKLBound68 ht h).trans (min_le_right _ _)).trans (min_le_left _ _)]

theorem jointQuantTailTV68 (ht : 0 < T) (h : ∀ i, |y i - x i| ≤ τ)
    {A : Finset (Fin T)} {L U ε : ℝ} (hl : 0 < L) (ho : L ≤ ∑ i ∈ A, exp (y i))
    (hc : ∑ i ∈ Aᶜ, exp (y i) ≤ U) (hs : U / L ≤ ε) :
    TV (softmaxVec x) (sliced A y) ≤ TV (softmaxVec x) (softmaxVec y) + ε / (1 + ε) ∧
    TV (softmaxVec x) (sliced A y) ≤ min (tanh (τ / 2)) (τ / 2) + ε / (1 + ε) := by
  have ha : A.Nonempty := by
    by_contra! he
    rw [he, sum_empty] at ho
    exact hl.not_ge ho
  have he := (div_nonneg ((sum_nonneg fun _ _ => (exp_pos _).le).trans hc) hl.le).trans hs
  have ht' : TV (softmaxVec y) (sliced A y) ≤ ε / (1 + ε) := by
    rw [(slicedExact ht A ha y).1]
    unfold softmaxVec
    rw [← sum_div, div_le_div_iff₀ (sum_exp_pos ht y) (by positivity),
      ← sum_add_sum_compl A (fun i => exp (y i))]
    have e := hc.trans (((div_le_iff₀ hl).mp hs).trans (mul_le_mul_of_nonneg_left ho he))
    linarith
  have e : TV (softmaxVec x) (sliced A y) ≤ TV (softmaxVec x) (softmaxVec y) +
      TV (softmaxVec y) (sliced A y) := by
    unfold TV
    rw [← add_div, ← sum_add_distrib]
    exact div_le_div_of_nonneg_right (sum_le_sum fun i _ =>
      abs_sub_le _ (softmaxVec y i) _) (by norm_num)
  exact ⟨e.trans (add_le_add le_rfl ht'), e.trans (add_le_add (quantTVBound68 ht h) ht')⟩

end Softmax

section Precision
variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Selective mixed-precision dominance predicate with nonnegative ordered score radii
`0 ≤ hi ≤ mid ≤ lo`: every head survives all admissible mixed-precision errors, one shared
error pair defeats both uniform `mid` and `lo` policies on every sharp head in `A`, and the
mixed bit-payload strictly beats uniform `h`-bit while matching uniform `m`-bit iso-payload. -/
def dominance68 (A : Finset ι) (Δ hi mid lo : ι → ℝ) (l m h : ℕ) : Prop :=
  let H := Fintype.card ι
  let r := fun i => if i ∈ A then hi i else lo i
  let bits := A.card * h + (H - A.card) * l
  A.Nonempty ∧
  (∀ i, 0 ≤ hi i ∧ hi i ≤ mid i ∧ mid i ≤ lo i) ∧
  (∀ i (e f : ℝ), |e| ≤ r i → |f| ≤ r i → 0 < Δ i + e - f) ∧
  (∃ e f : ι → ℝ, (∀ i, |e i| ≤ mid i ∧ |f i| ≤ mid i ∧ |e i| ≤ lo i ∧ |f i| ≤ lo i) ∧
    ∀ i ∈ A, Δ i + e i - f i < 0) ∧
  H * l < bits ∧ bits = H * m ∧ bits < H * h

theorem selectivePrecDominance68 {A : Finset ι} {Δ hi mid lo : ι → ℝ} {l m h : ℕ}
    (ha : A.Nonempty) (hr : ∀ i, 0 ≤ hi i ∧ hi i ≤ mid i ∧ mid i ≤ lo i)
    (hs : ∀ i ∈ A, 2 * hi i < Δ i ∧ Δ i < 2 * mid i)
    (hw : ∀ i ∉ A, 2 * lo i < Δ i) (hl : l < m) (hm : m < h)
    (iso : A.card * h + (Fintype.card ι - A.card) * l = Fintype.card ι * m) :
    dominance68 A Δ hi mid lo l m h := by
  have hn := ha.card_pos.trans_le (card_le_univ A)
  refine ⟨ha, hr, ?_, ⟨fun i => -mid i, mid, ?_, ?_⟩,
    (Nat.mul_lt_mul_of_pos_left hl hn).trans_eq iso.symm,
    iso, iso.trans_lt (Nat.mul_lt_mul_of_pos_left hm hn)⟩
  · intro i e f he hf
    have hd : 2 * (if i ∈ A then hi i else lo i) < Δ i := by
      split
      · exact (hs i ‹_›).1
      · exact hw i ‹_›
    linarith [(abs_le.mp he).1, (abs_le.mp hf).2]
  · intro i
    obtain ⟨hp, hq, ht⟩ := hr i
    rw [abs_neg, abs_of_nonneg (hp.trans hq)]
    exact ⟨le_rfl, le_rfl, ht, ht⟩
  · intro i hi'
    linarith [(hs i hi').2]

theorem selectivePrecWitness68 :
    dominance68 ({0} : Finset (Fin 3)) (fun i => if i = 0 then 3 / 4 else 3)
      (fun _ => 1 / 8) (fun _ => 1 / 2) (fun _ => 1) 4 8 16 := by
  apply selectivePrecDominance68
  · simp
  · intro i
    norm_num
  · norm_num
  · intro i hi
    simp only [mem_singleton] at hi
    norm_num [hi]
  · decide
  · decide
  · decide

end Precision

section Hub
variable {d T n : ℕ}

/-- Upper score spread `r.lo u + r.width u - meanLogit (raw r) u` of closed cell `u`. -/
def spread68 (r : Row d T) (u : Cell) :=
  r.lo u + r.width u - meanLogit (raw r) u

theorem rowMoment68 (s : Row64 d T) {u : Cell} (hu : u ∈ s.r.a.cells) :
    let r := s.r.a
    let a := aEff s u
    let b := spread68 r u
    varianceOn r u ≤ a * b ∧
    mLo68 (raw r) u a ≤ mass u (raw r) ∧ mass u (raw r) ≤ mHi68 (raw r) u b ∧
    mHi68 (raw r) u b ≤ u.card * exp (r.lo u + r.width u) := by
  intro r a b
  have hn := r.cover.live u hu
  have h : bounds68 (raw r) u a b := by
    intro i hi
    have e : meanLogit (raw r) u - raw r i ≤ a := spread64 s u hu i hi
    exact ⟨by linarith, sub_le_sub (r.sound u hu i hi).2 le_rfl⟩
  obtain ⟨_, hl, hh, hm⟩ := momentSandwich68 hn h
  refine ⟨(bhatiaDavis hn (centered68 (raw r) hn) h).1, hl, hh, hm.trans_eq ?_⟩
  rw [mMax68, M0, mul_assoc, ← exp_add]
  dsimp only [b, spread68]
  rw [add_sub_cancel]

/-- Total clipped second-order Bennett upper mass summed over closed cover `C`. -/
def closedUpper68 (r : Row d T) (C : Cells) :=
  ∑ u ∈ C, mHi68 (raw r) u (spread68 r u)

theorem rowTail68 (s : Row64 d T) {C : Cells} {A : Finset (Fin T)} (hs : C ⊆ s.r.a.cells)
    (hc : Cover C (Aᶜ.image Fin.val) n) :
    (∑ i ∈ Aᶜ, exp (denseX s.r i)) ≤ closedUpper68 s.r.a C ∧
    closedUpper68 s.r.a C ≤ ubMass C (fun u => s.r.a.lo u + s.r.a.width u) := by
  have e := sumCells hc (fun i => exp (raw s.r.a i))
  rw [sum_image Fin.val_injective.injOn] at e
  exact ⟨e.symm.trans_le (sum_le_sum fun u hu => (rowMoment68 s (hs hu)).2.2.1),
    sum_le_sum fun u hu => (rowMoment68 s (hs hu)).2.2.2⟩

/-- Canonical Euclidean embedding `Fin d → ℝ` into `E66 d = EuclideanSpace ℝ (Fin d)`. -/
def vec68 (x : RVec d) : E66 d := WithLp.toLp 2 x

/-- Attention geometry supplied separately from the erased hub program. -/
structure AttentionHubProfile (H : HubSpec) where
  /-- Query heads per read. -/
  nQHeads : ℕ
  /-- KV heads per read. -/
  nKVHeads : ℕ
  /-- Coordinates per head. -/
  headDim : ℕ
  /-- Number of rotary planes. -/
  rotaryPairs : ℕ
  /-- Query projection width. -/
  qProjDim : ℕ
  /-- Angular frequencies. -/
  ω : Fin rotaryPairs → ℝ
  /-- At least one retrieval. -/
  nt_pos : 0 < nt H
  /-- At least one query head. -/
  nQHeads_pos : 0 < nQHeads
  /-- At least one KV head. -/
  nKVHeads_pos : 0 < nKVHeads
  /-- Equal query groups. -/
  kv_dvd_q : nKVHeads ∣ nQHeads
  /-- Positive head width. -/
  headDim_pos : 0 < headDim
  /-- Rotary coordinates fit. -/
  rotary_le : 2 * rotaryPairs ≤ headDim
  /-- Exact projection width. -/
  qProj_eq : nQHeads * headDim = qProjDim
  /-- Nonempty decoding domain. -/
  vocab_pos : 0 < H.vocab

/-- Retrieval occurrence and query head. -/
abbrev HeadIdx (H : HubSpec) (P : AttentionHubProfile H) :=
  Fin (nt H) × Fin P.nQHeads

variable {H : HubSpec} {P : AttentionHubProfile H}

theorem HeadIdx.nonempty (P : AttentionHubProfile H) : Nonempty (HeadIdx H P) :=
  ⟨⟨⟨0, P.nt_pos⟩, ⟨0, P.nQHeads_pos⟩⟩⟩

theorem HeadIdx.card_eq (P : AttentionHubProfile H) :
    Fintype.card (HeadIdx H P) = nt H * P.nQHeads := by
  simp [HeadIdx]

theorem AttentionHubProfile.qProjDim_pos (P : AttentionHubProfile H) : 0 < P.qProjDim :=
  P.qProj_eq ▸ Nat.mul_pos P.nQHeads_pos P.headDim_pos

/-- A structural witness with arbitrary positive query count and no rotary planes. -/
private def profile68 (H : HubSpec) (hf : H ∈ DenseAttentionBridge.family)
    (q : ℕ) (hq : 0 < q) : AttentionHubProfile H := by
  have hd := dimensions (List.all_eq_true.mp DenseAttentionBridge.accounting.2 H hf)
  refine ⟨q, 1, H.d, 0, q * H.d, Fin.elim0, ?_, hq, Nat.zero_lt_one, one_dvd _,
    hd.2.1, by simp, rfl, Nat.zero_lt_of_lt hd.2.2.1⟩
  have hp : DenseAttentionBridge.family.all (fun G => decide (0 < nt G)) = true := by decide
  exact of_decide_eq_true (List.all_eq_true.mp hp H hf)

/-- Every family member admits a full-width single-head profile. -/
theorem familyProfileExists68 (H : HubSpec) (hf : H ∈ DenseAttentionBridge.family) :
    Nonempty (AttentionHubProfile H) :=
  ⟨profile68 H hf 1 Nat.zero_lt_one⟩

/-- Per-head zero slack, moment, aggregate, KL and joint TV conclusions. -/
def QuantReport68 (s : Row64 d T) (C : Cells) (A : Finset (Fin T))
    (k : Fin T → E66 d) (η ε : ℝ) : Prop :=
    let q := vec68 s.r.a.q
    let x := fun i => inner ℝ q (k i)
    let y := denseX s.r
    let τ := ‖q‖ * η
    (∀ u ∈ C, massScore (s.r.C u) (meanLogit (raw s.r.a) u)
      (s.r.V u) (s.r.H u) = meanLogit (raw s.r.a) u) ∧
    (∀ u ∈ C, varianceOn s.r.a u ≤ aEff s u * spread68 s.r.a u ∧
      mLo68 (raw s.r.a) u (aEff s u) ≤ mass u (raw s.r.a) ∧
      mass u (raw s.r.a) ≤ mHi68 (raw s.r.a) u (spread68 s.r.a u) ∧
      mHi68 (raw s.r.a) u (spread68 s.r.a u) ≤ u.card * exp (s.r.a.lo u + s.r.a.width u)) ∧
    ((∑ i ∈ Aᶜ, exp (denseX s.r i)) ≤ closedUpper68 s.r.a C ∧
      closedUpper68 s.r.a C ≤ ubMass C (fun u => s.r.a.lo u + s.r.a.width u)) ∧
    klSoftmax x y ≤ min (DenseAttentionBridge.gap (2 * τ)) (min (τ ^ 2 / 2) (2 * τ)) ∧
    TV (softmaxVec x) (sliced A y) ≤ min (tanh (τ / 2)) (τ / 2) + ε / (1 + ε)

private theorem quantCore68
    (s : Row64 d T) (ht : 0 < T) {C : Cells} {A : Finset (Fin T)}
    (hs : C ⊆ s.r.a.cells) (hc : Cover C (Aᶜ.image Fin.val) n)
    (hcap : ∀ u ∈ C, s.r.C u = (policyTuple66.2.2.2.2.2 : ℝ))
    (k : Fin T → E66 d) {η L ε : ℝ}
    (hk : ∀ i : Fin T, ‖vec68 (s.r.a.k i) - k i‖ ≤ η)
    (hl : 0 < L) (ho : L ≤ ∑ i ∈ A, exp (denseX s.r i)) (stop : closedUpper68 s.r.a C / L ≤ ε) :
    QuantReport68 s C A k η ε := by
  unfold QuantReport68
  intro q x y τ
  have h : ∀ i, |y i - x i| ≤ τ := by
    intro i
    simpa [y, x, denseX, raw, dot, vec68, EuclideanSpace.inner_eq_star_dotProduct, dotProduct,
      mul_comm, τ, q] using quantScorePerturb68 q (hk i)
  refine ⟨?_, fun u hu => rowMoment68 s (hs hu), rowTail68 s hs hc,
    quantKLBound68 ht h, (jointQuantTailTV68 ht h hl ho (rowTail68 s hs hc).1 stop).2⟩
  intro u hu
  obtain ⟨_, hv, he, _⟩ := s.r.cert u (hs hu)
  rw [hcap u hu, policyLedger66]
  simpa using massScoreZeroSlack (m := meanLogit (raw s.r.a) u) hv he

theorem sevenQuantTail68 (H : HubSpec) (hf : H ∈ DenseAttentionBridge.family)
    (s : Row64 H.d T) (ht : 0 < T) {C : Cells} {A : Finset (Fin T)}
    (hs : C ⊆ s.r.a.cells) (hc : Cover C (Aᶜ.image Fin.val) n)
    (hcap : ∀ u ∈ C, s.r.C u = (policyTuple66.2.2.2.2.2 : ℝ))
    (k : Fin T → E66 H.d) {η L ε : ℝ}
    (hk : ∀ i : Fin T, ‖vec68 (s.r.a.k i) - k i‖ ≤ η)
    (hl : 0 < L) (ho : L ≤ ∑ i ∈ A, exp (denseX s.r i)) (stop : closedUpper68 s.r.a C / L ≤ ε) :
    let q := vec68 s.r.a.q
    let x := fun i => inner ℝ q (k i)
    let y := denseX s.r
    let τ := ‖q‖ * η
    ready H = true ∧ Certified H ∧ Nonempty (HubModel H) ∧
    (∀ u ∈ C, massScore (s.r.C u) (meanLogit (raw s.r.a) u)
      (s.r.V u) (s.r.H u) = meanLogit (raw s.r.a) u) ∧
    (∀ u ∈ C, varianceOn s.r.a u ≤ aEff s u * spread68 s.r.a u ∧
      mLo68 (raw s.r.a) u (aEff s u) ≤ mass u (raw s.r.a) ∧
      mass u (raw s.r.a) ≤ mHi68 (raw s.r.a) u (spread68 s.r.a u) ∧
      mHi68 (raw s.r.a) u (spread68 s.r.a u) ≤ u.card * exp (s.r.a.lo u + s.r.a.width u)) ∧
    ((∑ i ∈ Aᶜ, exp (denseX s.r i)) ≤ closedUpper68 s.r.a C ∧
      closedUpper68 s.r.a C ≤ ubMass C (fun u => s.r.a.lo u + s.r.a.width u)) ∧
    klSoftmax x y ≤ min (DenseAttentionBridge.gap (2 * τ)) (min (τ ^ 2 / 2) (2 * τ)) ∧
    TV (softmaxVec x) (sliced A y) ≤ min (tanh (τ / 2)) (τ / 2) + ε / (1 + ε) := by
  intro q x y τ
  obtain ⟨hr, hd, hm, _⟩ := sevenHorizonParityBridge H hf
  exact ⟨hr, hd, hm, quantCore68 s ht hs hc hcap k hk hl ho stop⟩

/-- One row at prefix length N. The open-token budget and frontier capacity are distinct. -/
structure HeadRow68 (P : AttentionHubProfile H) (N b : ℕ) where
  /-- Certified scores. -/
  s : Row64 P.headDim N
  /-- Open tokens. -/
  A : Finset (Fin N)
  /-- Closed frontier. -/
  F : Cells
  /-- Frontier storage. -/
  W : ℕ
  /-- Open tokens consume the assigned slots. -/
  slots : A.card ≤ b
  /-- The search ends at exactly this frontier and opened set. -/
  run : ∃ (C : Cell → Cells) (R D : Cells) (B : Finset (Fin N)) (m p l : ℕ),
    Run66 C (fun u => s.r.a.lo u + s.r.a.width u) R m F D ∧ A = opened B C D ∧
    (∀ u, C u = ∅ ∨ (C u).card = 2) ∧ 0 < l ∧ p ≤ 2^l ∧
    R.card = roots66 p l ∧ l + splits66 C D ≤ W
  /-- Frontier cells occur in the row. -/
  sub : F ⊆ s.r.a.cells
  /-- Exact complement cover. -/
  cov : Cover F (Aᶜ.image Fin.val) F.card
  /-- Policy slack. -/
  slack : ∀ u ∈ F, s.r.C u = (policyTuple66.2.2.2.2.2 : ℝ)
  /-- Comparison keys. -/
  k : Fin N → E66 P.headDim
  /-- Key error radius. -/
  η : ℝ
  /-- Certified perturbations. -/
  keys : ∀ i : Fin N, ‖vec68 (s.r.a.k i) - k i‖ ≤ η
  /-- Tail ratio cap. -/
  ε : ℝ
  /-- Open mass lower bound. -/
  L : ℝ
  /-- Positive denominator. -/
  pos : 0 < L
  /-- Open mass certificate. -/
  lower : L ≤ weight (denseX s.r) A
  /-- Clipped stopping test. -/
  test : closedUpper68 s.r.a F / L ≤ ε
  /-- Surrogate weights. -/
  w : RVec N
  /-- The very same clipped mass supplies the Stop upper bound. -/
  fits : Fits (⟨L, closedUpper68 s.r.a F, pos, lower, (rowTail68 s sub cov).1, test⟩ :
    Stop (denseX s.r) A ε) w
  /-- Values in the hub residual space. -/
  v : Fin N → E66 H.d
  /-- Value radius. -/
  V : ℝ
  /-- Bounded values. -/
  vals : ∀ i, ‖v i‖ ≤ V

namespace HeadRow68
variable {N b : ℕ} (a : HeadRow68 P N b)

/-- Error of the fitted surrogate in the value space. -/
def outErr := ‖(∑ i, softmaxVec (denseX a.s.r) i • a.v i) - ∑ i, law a.w i • a.v i‖

/-- Joint quantization and truncation TV. -/
def jointErr := TV (softmaxVec (fun i => inner ℝ (vec68 a.s.r.a.q) (a.k i)))
  (sliced a.A (denseX a.s.r))

/-- Certified charge at the two nonnegative sensitivities. -/
def fee68 (α β : ℝ) :=
  let u := ‖vec68 a.s.r.a.q‖ * a.η / 2
  α * (2 * τ a.ε * a.V) + β * (min (tanh u) u + τ a.ε)

/-- All row conclusions refer to the same frontier and weights. -/
def Report : Prop :=
  a.F.card ≤ a.W ∧ TV (softmaxVec (denseX a.s.r)) (law a.w) ≤ τ a.ε ∧
  a.outErr ≤ 2 * τ a.ε * a.V ∧
  (∀ {K : ℕ} (i : Fin K → Fin N), (∀ j, τ a.ε < softmaxVec (denseX a.s.r) (i j)) →
    ∀ j, i j ∈ a.A) ∧ QuantReport68 a.s a.F a.A a.k a.η a.ε

theorem certify (hf : H ∈ DenseAttentionBridge.family) (hn : 0 < N) :
    a.Report ∧ ∀ α β : ℝ, 0 ≤ α → 0 ≤ β →
      α * a.outErr + β * a.jointErr ≤ a.fee68 α β := by
  obtain ⟨C, R, D, B, m, p, l, run, _, bin, hl, hp, roots, cap⟩ := a.run
  have hv := (norm_nonneg _).trans (a.vals ⟨0, hn⟩)
  obtain ⟨_, _, _, hw, ht, ho⟩ :=
    sevenBudgetTail H hf run bin hl hp roots cap a.fits a.v a.vals hv
  have hq := quantCore68 a.s hn a.sub a.cov a.slack a.k a.keys a.pos a.lower a.test
  have hs : Stop (denseX a.s.r) a.A a.ε :=
    ⟨_, _, a.pos, a.lower, (rowTail68 a.s a.sub a.cov).1, a.test⟩
  exact ⟨⟨hw, ht, ho, fun i hi => singletons hs i hi, hq⟩, fun _ _ ha hb =>
    add_le_add (mul_le_mul_of_nonneg_left ho ha)
      (mul_le_mul_of_nonneg_left hq.2.2.2.2 hb)⟩

end HeadRow68

/-- Telescope the actual head charges through #61. Its auxiliary scalar row has zero weight. -/
theorem decode68 (P : AttentionHubProfile H) (ok : ready H = true)
    (z : ℕ → RVec H.vocab) (e : HeadIdx H P → ℝ) (r : Fin (nt H) → ℝ)
    (h : ∀ l : Fin (nt H), ∀ i j, (z (l.val+1) j - z (l.val+1) i) - (z l.val j - z l.val i)
      ≤ (∑ q, e (l,q)) + r l) :
    let R := (∑ i, e i) + ∑ l, r l
    (∀ i j, (z (nt H) j - z 0 j) - (z (nt H) i - z 0 i) ≤ R) ∧
      ∀ θ : ℝ, 0 < θ → Decoding P.vocab_pos (z 0) (z (nt H)) R θ := by
  obtain ⟨_, _, _, _, b, _⟩ := stochasticExample H (dimensions ok).2.2.1 P.vocab_pos
  let E := fun l : ℕ => if hl : l < nt H then (∑ q, e (⟨l,hl⟩,q)) + r ⟨l,hl⟩ else 0
  have step (l : ℕ) (hl : l < nt H) (i j : Fin H.vocab) :
      (z (l + 1) j - z (l + 1) i) - (z l j - z l i) ≤ 0 * |drift b.a| + E l := by
    simpa only [zero_mul, zero_add, E, dite_eq_left hl] using h ⟨l,hl⟩ i j
  have eq : (∑ l ∈ range (nt H), E l) = (∑ i, e i) + ∑ l, r l := by
    rw [← Fin.sum_univ_eq_sum_range, Fintype.sum_prod_type, ← sum_add_distrib]
    exact sum_congr rfl fun l _ => dite_eq_left l.isLt
  simpa only [zero_mul, zero_add, eq] using
    chordStochasticStep H 1 (nt H) Nat.zero_lt_one P.vocab_pos (fun _ => b) z
      (fun _ => 0) E (by simp) step

/-- Prefix of the EX06 source sum, grouped by completed reads. Initial sources join
the first read. The terminal defect joins the last read. -/
def path68 (T S : HubModel H) (c : Context H.vocab) (t l : ℕ) :=
  evalLogits T.net c t + if l = 0 then 0 else
    (∑ j : Fin (H.ops.length + 1), if nt { H with ops := H.ops.take j.val } ≤ l
      then src T.net S.net c t j else 0) +
    if l = nt H then outputDefect T.net S.net c t else 0

private theorem pathLast68 (T S : HubModel H) (c : Context H.vocab) (t : ℕ)
    (hp : 0 < nt H) : path68 T S c t (nt H) = evalLogits S.net c t := by
  have aux (f : Op → ℕ) (xs : List Op) (j : ℕ) :
      ParetoHub.tally f (xs.take j) ≤ ParetoHub.tally f xs := by
    induction xs generalizing j with
    | nil => simp
    | cons x xs ih =>
      cases j with
      | zero => exact Nat.zero_le _
      | succ j => exact Nat.add_le_add_left (ih j) _
  have h (j : ℕ) : nt { H with ops := H.ops.take j } ≤ nt H := aux _ H.ops j
  obtain ⟨he, hs⟩ := EX06 T.net S.net c t
  simp only [path68, ite_eq_right hp.ne', ite_eq_left (h _), ite_true, ← hs, ← he]

/-- Integer price and box feasibility for a schedule of this profile. -/
def Priced68 (P : AttentionHubProfile H) (lo hi B : ℕ) (p : ℝ)
    (e : HeadIdx H P → ℕ → ℝ) (x : HeadIdx H P → ℕ) : Prop :=
  (∀ i, Diminishing lo hi (e i)) ∧ (∀ i, x i ∈ Set.Icc lo hi) ∧ (∑ i, x i) = B ∧
  (∀ i, x i < hi → gain (e i) (x i) ≤ p) ∧ (∀ i, lo < x i → p ≤ gain (e i) (x i - 1))

/-- The two local hypotheses are fee calibration and sensitivity of real source increments. -/
def Coupled68 (P : AttentionHubProfile H) (T S : HubModel H) (c : Context H.vocab) (t : ℕ)
    (e : HeadIdx H P → ℕ → ℝ) (x : HeadIdx H P → ℕ)
    (a : ∀ h, HeadRow68 P (t+1) (x h)) (α β : HeadIdx H P → ℝ) (r : Fin (nt H) → ℝ) : Prop :=
  (∀ h, 0 ≤ α h ∧ 0 ≤ β h ∧ (a h).fee68 (α h) (β h) ≤ e h (x h)) ∧
  ∀ l : Fin (nt H), ∀ i j,
    let z := path68 T S c t
    (z (l.val+1) j - z (l.val+1) i) - (z l.val j - z l.val i) ≤
      (∑ q : Fin P.nQHeads, (α (l,q) * (a (l,q)).outErr + β (l,q) * (a (l,q)).jointErr)) + r l

/-- Optimality is unconditional on the comparator's rows. Only x is executed. -/
def BudgetLaw68 (P : AttentionHubProfile H) : Prop :=
  ∀ {lo hi B : ℕ} {p : ℝ} {e : HeadIdx H P → ℕ → ℝ} {x : HeadIdx H P → ℕ},
    Priced68 P lo hi B p e x →
    (∀ y : HeadIdx H P → ℕ, (∀ i, y i ∈ Set.Icc lo hi) → (∑ i, y i) ≤ B →
      ∑ i, e i (x i) ≤ ∑ i, e i (y i)) ∧
    ∀ (T S : HubModel H) (c : Context H.vocab) (t : ℕ)
      (a : ∀ h, HeadRow68 P (t+1) (x h)),
      (∀ h, (a h).Report) ∧
      ∀ α β r, Coupled68 P T S c t e x a α β r →
        let ρ := ∑ l, r l
        let R := (∑ i, e i (x i)) + ρ
        evalLogits S.net c t = evalLogits T.net c t + total T.net S.net c t ∧
        (∀ i j, total T.net S.net c t j - total T.net S.net c t i ≤ R) ∧
        (∀ θ : ℝ, 0 < θ → Decoding P.vocab_pos (evalLogits T.net c t) (evalLogits S.net c t) R θ) ∧
        ∀ y : HeadIdx H P → ℕ, (∀ i, y i ∈ Set.Icc lo hi) → (∑ i, y i) ≤ B →
          R ≤ (∑ i, e i (y i)) + ρ

/-- Both row charges enter the telescope before integer optimality compares radii. -/
theorem hubBudgetEvalLogits68 (P : AttentionHubProfile H) (hf : H ∈ DenseAttentionBridge.family) :
    BudgetLaw68 P := by
  intro lo hi B p e x hx
  obtain ⟨hd, box, sx, buy, sell⟩ := hx
  have opt (y : HeadIdx H P → ℕ) (hy : ∀ i, y i ∈ Set.Icc lo hi) (sy : ∑ i, y i ≤ B) :=
    integerKKT hd box hy sx sy buy sell
  refine ⟨opt, ?_⟩
  intro T S c t a
  have cert (h) := (a h).certify hf (Nat.succ_pos t)
  refine ⟨fun h => (cert h).1, ?_⟩
  intro α β r hc ρ R
  obtain ⟨fees, step⟩ := hc
  have bound := decode68 P T.ok (path68 T S c t) (fun h => e h (x h)) r (by
    intro l i j
    refine (step l i j).trans (add_le_add (sum_le_sum fun q _ => ?_) le_rfl)
    obtain ⟨ha, hb, hc⟩ := fees (l,q)
    exact ((cert (l,q)).2 _ _ ha hb).trans hc)
  have h0 : path68 T S c t 0 = evalLogits T.net c t := by simp [path68]
  rw [h0, pathLast68 T S c t P.nt_pos] at bound
  have he := (EX06 T.net S.net c t).1
  refine ⟨he, ?_, bound.2, fun y hy sy => add_le_add (opt y hy sy) le_rfl⟩
  intro i j
  have h := bound.1 i j
  rw [he] at h
  simpa only [Pi.add_apply, add_sub_cancel_left] using h

/-- Two singleton cells, uniform scores, one initially open token. -/
private def demoRow68 (P : AttentionHubProfile H) (b : ℕ) (hb : b ∈ Set.Icc 1 2) :
    HeadRow68 P 2 b := by
  let a : Row P.headDim 2 :=
    ⟨2, {{0}, {1}}, by constructor <;> simp; decide, 0, 0, 0, 0, 0, by simp [Bounds, dot]⟩
  let w : WideRow P.headDim 2 :=
    ⟨a, 0, fun u => max 0 (varianceOn a u), fun u => max 0 (corrOn a u), 0, 0,
      by simp [a], le_rfl, fun _ _ => ⟨le_max_right .., le_max_right ..⟩,
      fun _ _ => ⟨le_rfl, le_max_left .., le_max_left .., le_rfl, by simp⟩⟩
  let s : Row64 P.headDim 2 := ⟨w, varianceOn a, fun _ _ => le_rfl⟩
  let A : Finset (Fin 2) := if b = 1 then {0} else univ
  let F : Cells := if b = 1 then {{1}} else ∅
  have h0 : denseX s.r = 0 := by ext; simp [denseX, raw, dot, s, w, a]
  have casesB : b = 1 ∨ b = 2 := by obtain ⟨_, _⟩ := hb; omega
  refine ⟨s, A, F, 1, ?_, ?_, ?_, ?_, ?_, fun i => vec68 (s.r.a.k i), 0,
    by simp, 2 - b, 1, zero_lt_one, ?_, ?_, _, Stop.truncFit _, 0, 1, by simp⟩
  · rcases casesB with rfl | rfl <;> norm_num [A]
  · let C := fun _ : Cell => (∅ : Cells)
    have baseRun : Run66 C (fun u => s.r.a.lo u + s.r.a.width u) {{1}} 0 {{1}} ∅ := .init
    rcases casesB with rfl | rfl
    · exact ⟨C, {{1}}, ∅, {0}, 0, 1, 1, baseRun, by decide, fun _ => Or.inl rfl,
        by decide, by decide, by decide, by decide⟩
    · have pop := baseRun.pop (mem_singleton_self _) (notMem_empty _) (by simp [C]) (by simp)
      exact ⟨C, {{1}}, {{1}}, {0}, 1, 1, 1, by simpa [C, F] using pop, by decide,
        fun _ => Or.inl rfl, by decide, by decide, by decide, by decide⟩
  · rcases casesB with rfl | rfl <;> simp [F, s, w, a]
  · rcases casesB with rfl | rfl <;> constructor <;> simp [F, A, show ({0}ᶜ : Finset (Fin 2)) = {1} by decide]
  · intro u _
    rw [policyLedger66]
    simp [s, w]
  · rw [h0]
    rcases casesB with rfl | rfl <;> norm_num [weight, A]
  · rcases casesB with rfl | rfl <;>
      norm_num [closedUpper68, mHi68, mBen68, mMax68, M0, factor68, var68, meanLogit,
        raw, dot, spread68, F, s, w, a]

private theorem selfSrc68 {v L : ℕ} (M : Net d v L) (c : Context v) (t : ℕ) (j : Fin (L+1)) :
    src M M c t j = 0 := by
  refine Fin.cases ?_ (fun k => ?_) j
  · simp [src, sources, err]
  · have h := EX04 M M c t k k.isLt
    simp only [err, sub_self, map_zero, zero_add] at h
    simp only [src, sources, Fin.cases_succ, ← h, map_zero]

/-- At equal total slots (`3 * nt H`) a strict improvement in the certified radius (`nt H < 2 * nt H`)
on the canonical executable model using self-comparison (`M = T = S`, zero model discrepancy; the
witness proves non-vacuity and strict certified-radius dominance without claiming nonzero output
perturbation). -/
theorem hubBudgetEvalLogitsWitness68 (H : HubSpec) (hf : H ∈ DenseAttentionBridge.family)
    (c : Context H.vocab) :
    let M := canonicalModel H (List.all_eq_true.mp DenseAttentionBridge.accounting.2 H hf)
    ∃ (P : AttentionHubProfile H) (e : HeadIdx H P → ℕ → ℝ) (x y : HeadIdx H P → ℕ)
      (J : HeadIdx H P → ℝ),
      Priced68 P 1 2 (3 * nt H) 1 e x ∧ (∀ i, y i ∈ Set.Icc 1 2) ∧
      (∑ i, y i) = 3 * nt H ∧ x ≠ y ∧ (∀ i, 0 < J i) ∧
      (∀ b : HeadIdx H P → ℕ, (∀ i, b i ∈ Set.Icc 1 2) →
        ∃ a : ∀ h, HeadRow68 P 2 (b h), Coupled68 P M M c 1 e b a (fun i => J i / 2) J 0 ∧
          (∀ h, (a h).Report) ∧ ∀ h, (a h).fee68 (J h / 2) (J h) = e h (b h)) ∧
      (∑ i, e i (x i)) < ∑ i, e i (y i) ∧
      ∀ θ : ℝ, 0 < θ → Decoding P.vocab_pos (evalLogits M.net c 1) (evalLogits M.net c 1)
        (∑ i, e i (x i)) θ := by
  intro M
  let P := profile68 H hf 2 (by decide)
  let I := Fin (nt H) × Fin 2
  let x := fun i : I => if i.2 = 0 then 2 else 1
  let y := fun i : I => if i.2 = 0 then 1 else 2
  let J := fun i : I => if i.2 = 0 then (2 : ℝ) else 1
  let e := fun i : I => fun n : ℕ => J i * (2 - n)
  have box : ∀ i, x i ∈ Set.Icc 1 2 := by
    rintro ⟨k,j⟩
    fin_cases j <;> norm_num [x, Set.mem_Icc]
  have jp (i : I) : 0 < J i := by unfold J; split <;> norm_num
  have price : Priced68 P 1 2 (3 * nt H) 1 e x := by
    refine ⟨?_, box, ?_, ?_, ?_⟩
    · intro i p q hp hpq hq
      rw [show p = 1 by omega, show q = 1 by omega]
      simp [gain, e, (jp i).le]
    · change ∑ i : I, x i = _
      norm_num [I, Fintype.sum_prod_type, Fin.sum_univ_two, x, Nat.mul_comm]
    · change ∀ i : I, x i < 2 → gain (e i) (x i) ≤ 1
      rintro ⟨k,j⟩
      fin_cases j <;> norm_num [x,gain,e,J]
    · change ∀ i : I, 1 < x i → 1 ≤ gain (e i) (x i - 1)
      rintro ⟨k,j⟩
      fin_cases j <;> norm_num [x,gain,e,J]
  have realize (b : I → ℕ) (hb : ∀ i, b i ∈ Set.Icc 1 2) :
      ∃ a : ∀ h : I, HeadRow68 P 2 (b h), Coupled68 P M M c 1 e b a (fun i => J i / 2) J 0 ∧
        (∀ h, (a h).Report) ∧ ∀ h, (a h).fee68 (J h / 2) (J h) = e h (b h) := by
    let a := fun i : I => demoRow68 P (b i) (hb i)
    have he (i : I) : (a i).fee68 (J i / 2) (J i) = e i (b i) := by
      change J i / 2 * (2 * τ (2 - b i) * 1) + J i *
        (min (tanh (‖vec68 (a i).s.r.a.q‖ * 0 / 2)) (‖vec68 (a i).s.r.a.q‖ * 0 / 2) +
        τ (2 - b i)) = J i * (2 - b i)
      have h : b i = 1 ∨ b i = 2 := by obtain ⟨_, _⟩ := hb i; omega
      rcases h with h | h <;> norm_num [h, τ]
      ring
    refine ⟨a, ⟨fun i => ⟨(half_pos (jp i)).le, (jp i).le, (he i).le⟩, ?_⟩,
      fun h => ((a h).certify hf (by decide)).1, he⟩
    intro l i j z
    have hp (n : ℕ) : z n = evalLogits M.net c 1 := by
      simp [z, path68, selfSrc68, outputDefect]
    rw [hp, hp, sub_self, Pi.zero_apply, add_zero]
    refine sum_nonneg fun q _ => add_nonneg
      (mul_nonneg (half_pos (jp (l,q))).le (norm_nonneg _))
      (mul_nonneg (jp (l,q)).le ?_)
    exact div_nonneg (sum_nonneg fun _ _ => abs_nonneg _) (by norm_num)
  obtain ⟨a, coupled, _, _⟩ := realize x box
  have res := ((hubBudgetEvalLogits68 P hf price).2 M M c 1 a).2
  refine ⟨P, e, x, y, J, price, ?_, ?_, ?_, jp, realize, ?_, ?_⟩
  · change ∀ i : I, y i ∈ Set.Icc 1 2
    rintro ⟨k,j⟩
    fin_cases j <;> norm_num [y,Set.mem_Icc]
  · change ∑ i : I, y i = _
    norm_num [I, Fintype.sum_prod_type, Fin.sum_univ_two, y, Nat.mul_comm]
  · intro he
    have hh := congrFun he (⟨0,P.nt_pos⟩, (0 : Fin 2))
    exact absurd (show 2 = (1 : ℕ) from hh) (by decide)
  · change (∑ i : I, e i (x i)) < ∑ i : I, e i (y i)
    norm_num [I, Fintype.sum_prod_type, Fin.sum_univ_two, x,y,e,J]
    linarith [(Nat.cast_pos (α := ℝ)).mpr P.nt_pos]
  · simpa using (res _ _ _ coupled).2.2.1

/-- Continuous sensitivity-optimal power allocation specialized strictly to `HeadIdx H P` and
coupled to an actual executable `HubModel H` pair `(T, S)` along its `EX06` propagated path
`path68 T S c pos`. -/
def ContAllocLaw68 (P : AttentionHubProfile H) : Prop :=
  ∀ (s C : HeadIdx H P → ℝ), (∀ i, 0 < s i * C i) →
    ∀ (p B : ℝ), 0 < p → 0 < B →
    let r := fun i : HeadIdx H P => (s i * C i) ^ (p + 1)⁻¹
    let t := B / ∑ i : HeadIdx H P, r i
    let a := fun i : HeadIdx H P => t * r i
    let E := fun (b : HeadIdx H P → ℝ) (ρ : ℝ) =>
      (∑ i : HeadIdx H P, s i * C i / (b i) ^ p) + ρ
    let R := fun ρ : ℝ => B / t ^ (p + 1) + ρ
    (∀ i, 0 < a i) ∧ (∑ i : HeadIdx H P, a i) = B ∧
    (∀ ρ : ℝ, E a ρ = R ρ) ∧
    (∀ (b : HeadIdx H P → ℝ) (ρ : ℝ), (∀ i, 0 < b i) → (∑ i, b i) ≤ B → b ≠ a →
      R ρ < E b ρ) ∧
    ∀ (T S : HubModel H) (c : Context H.vocab) (pos : ℕ) (res : Fin (nt H) → ℝ),
      (∀ l : Fin (nt H), ∀ i j : Fin H.vocab,
        let z := path68 T S c pos
        (z (l.val + 1) j - z (l.val + 1) i) - (z l.val j - z l.val i) ≤
          (∑ q : Fin P.nQHeads, s (l, q) * C (l, q) / (a (l, q)) ^ p) + res l) →
      let ρ := ∑ l : Fin (nt H), res l
      evalLogits S.net c pos = evalLogits T.net c pos + total T.net S.net c pos ∧
      (∀ i j : Fin H.vocab, total T.net S.net c pos j - total T.net S.net c pos i ≤ R ρ) ∧
      (∀ θ : ℝ, 0 < θ →
        Decoding P.vocab_pos (evalLogits T.net c pos) (evalLogits S.net c pos) (R ρ) θ) ∧
      (∀ m : ℝ, R ρ < m →
        (∀ j, j ≠ NativeMTPKernel.greedyArgmax P.vocab_pos (evalLogits T.net c pos) →
          evalLogits T.net c pos j + m ≤
            evalLogits T.net c pos (NativeMTPKernel.greedyArgmax P.vocab_pos (evalLogits T.net c pos))) →
        NativeMTPKernel.greedyArgmax P.vocab_pos (evalLogits T.net c pos) =
          NativeMTPKernel.greedyArgmax P.vocab_pos (evalLogits S.net c pos))

private theorem hubContAlloc68 (P : AttentionHubProfile H) : ContAllocLaw68 P := by
  intro s C hc p B hp hB r t a E R
  have : Nonempty (HeadIdx H P) := HeadIdx.nonempty P
  have base (ρ : ℝ) := chordOptimalAllocationStochastic P.vocab_pos s C hc p B ρ hp hB
  refine ⟨(base 0).1, (base 0).2.1, fun ρ => (base ρ).2.2.1,
    fun b ρ hb hsum hne => (base ρ).2.2.2.1 b hb hsum hne, ?_⟩
  intro T S c pos res step ρ
  have bound := decode68 P T.ok (path68 T S c pos) (fun h => s h * C h / (a h) ^ p) res step
  have h0 : path68 T S c pos 0 = evalLogits T.net c pos := by simp [path68]
  rw [h0, pathLast68 T S c pos P.nt_pos] at bound
  have he := (EX06 T.net S.net c pos).1
  have hdec (θ : ℝ) (hθ : 0 < θ) :=
    (base ρ).2.2.2.2 (evalLogits T.net c pos) (evalLogits S.net c pos) θ hθ bound.1
  refine ⟨he, ?_, fun θ hθ => (hdec θ hθ).1, (hdec 1 zero_lt_one).2⟩
  intro i j
  have h := bound.1 i j
  rw [he] at h
  exact (by simpa only [Pi.add_apply, add_sub_cancel_left] using h :
    total T.net S.net c pos j - total T.net S.net c pos i ≤ E a ρ).trans_eq (base ρ).2.2.1

/-- Architecture-bound seven-family master theorem for Module `#68`: readiness, certified
transport/resource/scaling guarantees, executable `HubModel H` realization, `AttentionHubProfile H`
existence, and both discrete (`BudgetLaw68`) and continuous (`ContAllocLaw68`)
allocation-to-executable-logit laws strictly over `HeadIdx H P` (zero detached `H.ops`-free
legacy conjuncts). -/
theorem sevenRetrievalBudgetAndTailBridge (H : HubSpec) (hf : H ∈ DenseAttentionBridge.family) :
    ready H = true ∧ Certified H ∧ Nonempty (HubModel H) ∧
    Nonempty (AttentionHubProfile H) ∧
    ∀ P : AttentionHubProfile H, BudgetLaw68 P ∧ ContAllocLaw68 P := by
  obtain ⟨hr, hc, hm, _⟩ := sevenHorizonParityBridge H hf
  exact ⟨hr, hc, hm, familyProfileExists68 H hf,
    fun P => ⟨hubBudgetEvalLogits68 P hf, hubContAlloc68 P⟩⟩

/-- Kernel-reducible Module `#68` 8-tuple policy ledger:
`(sharp_b_64, smooth_b_4, unif_b_34, sharp_b_128_and_1M_cap, prec_hi_bits, prec_mid_bits, prec_lo_bits, wide_slack_cap)`
= `(64, 4, 34, 128, 16, 8, 4, 0)` for Mechanical Bridge extraction. -/
def policyTuple68 : ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ :=
  (64, 4, 34, policyTuple66.1, 16, 8, 4, policyTuple66.2.2.2.2.2)

/-- Kernel-reducible verification of `policyTuple68 = (64, 4, 34, 128, 16, 8, 4, 0)`. -/
theorem policyLedger68 : policyTuple68 = (64, 4, 34, 128, 16, 8, 4, 0) := rfl

/-- Semantic coupling tying every entry of `policyTuple68 = (64, 4, 34, 128, 16, 8, 4, 0)` directly
to the iso-slot reallocation witnesses (`pairWitness`), `#66`'s `1M` frontier capacity
(`oneMillion66`), the iso-payload mixed-precision dominance witness (`selectivePrecWitness68`),
and zero wide-cell constant slack (`massScoreZeroSlack`). -/
theorem policyCertCoupling68 :
    let (hi64, lo4, unif34, cap128, pHi, pMid, pLo, slackCap) := policyTuple68
    (hi64 + lo4 = 2 * unif34 ∧ unif34 < 60 ∧ 60 ≤ hi64 ∧
      pairCost 256 hi64 lo4 < pairCost 256 unif34 unif34) ∧
    (cap128 + lo4 = 2 * 66 ∧ 66 < 120 ∧ 120 ≤ cap128 ∧
      pairCost 1024 cap128 lo4 < pairCost 1024 66 66) ∧
    (∀ {C : Cell → Cells} {U : Cell → ℝ} {R F D : Cells} {n P : ℕ},
      Run66 C U R n F D → (∀ x, C x = ∅ ∨ (C x).card = 2) →
      P * 16 ≤ 1048576 → R.card = roots66 P 16 →
      splits66 C D ≤ 112 → F.card ≤ cap128) ∧
    dominance68 ({0} : Finset (Fin 3)) (fun i => if i = 0 then 3 / 4 else 3)
      (fun _ => 1 / 8) (fun _ => 1 / 2) (fun _ => 1) pLo pMid pHi ∧
    (∀ m V H : ℝ, 0 ≤ V → 0 ≤ H → massScore (slackCap : ℝ) m V H = m) := by
  rw [policyLedger68]
  dsimp only
  refine ⟨⟨pairWitness.1.1, pairWitness.1.2.1, pairWitness.1.2.2.1, pairWitness.1.2.2.2.2.2⟩,
    ⟨pairWitness.2.1, pairWitness.2.2.1, pairWitness.2.2.2.1, pairWitness.2.2.2.2.2.2⟩,
    fun run bin hp hroots hcap => oneMillion66 run bin hp hroots hcap,
    selectivePrecWitness68,
    fun m V H hv hh => by simpa using massScoreZeroSlack (m := m) hv hh⟩

end Hub
end Part2

end
end Chord.V80.RetrievalBudgetAndTailCert
