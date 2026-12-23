-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.CalibrationCoverageV80
import Chord.PromptSubcircuitAndMTPV80
import Chord.NativeMTPKernelV80

namespace Chord.V80.BlackBoxSkillRecreation

open Finset Chord.V67 Chord.V73.UnifiedRep Chord.V73.OneShotQwen35
open ParetoHub ExecutableHub DenseAttentionBridge CalibrationCoverage
open PromptSubcircuitAndMTP

noncomputable section

/-- Splitting cells recovers exactly the mass-weighted conditional KL. -/
theorem traceGain {n m : ℕ}
    (f : Fin n → Fin m) (hf : Function.Surjective f)
    (p q : RVec n) (hp : prob p) (hq : prob q) :
    divg p q - divg (mass f p) (mass f q) =
      ∑ j, mass f p j * condCellKL f p q j ∧
    divg (mass f p) (mass f q) ≤ divg p q := by
  have h := MinimaxVocab.MV49 f hf p q hp hq
  exact ⟨sub_eq_iff_eq_add'.mpr h.1, h.2.2⟩

/-- Two successive coarsenings order any existing least upper bounds of the three KL families. -/
theorem capacities {ι : Type} {n m l : ℕ}
    (f : Fin n → Fin m) (g : Fin m → Fin l)
    (hf : Function.Surjective f)
    (hg : Function.Surjective g)
    (p q : ι → RVec n)
    (hp : ∀ i, prob (p i))
    (hq : ∀ i, prob (q i))
    (hp' : ∀ i, prob (mass f (p i)))
    (hq' : ∀ i, prob (mass f (q i)))
    {x y z : ℝ}
    (a : IsLUB (Set.range fun i =>
      divg (mass g (mass f (p i))) (mass g (mass f (q i)))) x)
    (b : IsLUB (Set.range fun i =>
      divg (mass f (p i)) (mass f (q i))) y)
    (c : IsLUB (Set.range fun i =>
      divg (p i) (q i)) z) :
    x ≤ y ∧ y ≤ z := by
  constructor
  · apply a.2
    rintro _ ⟨i,rfl⟩
    exact (traceGain g hg _ _ (hp' i) (hq' i)).2.trans
      (b.1 ⟨i,rfl⟩)
  · apply b.2
    rintro _ ⟨i,rfl⟩
    exact (traceGain f hf _ _ (hp i) (hq i)).2.trans
      (c.1 ⟨i,rfl⟩)

/-- Length-n words over an alphabet of size a. -/
abbrev Word (n a : ℕ) := Fin n → Fin a

/-- An injective description must pay for the full word in storage, retrieval and residual ambiguity. -/
theorem factCut {n a b r v : ℕ} (ha : 0 < a)
    (code : Word n a → Word b 2 × Word r 2 × Fin v)
    (inj : Function.Injective code) :
    (n : ℝ) * Real.log a ≤
      (↑b + ↑r : ℝ) * Real.log 2 + Real.log v := by
  have h := Fintype.card_le_of_injective code inj
  simp only [Word, Fintype.card_fun, Fintype.card_fin,
    Fintype.card_prod] at h
  have hv : 0 < v := by
    by_contra! hz
    rw [Nat.eq_zero_of_le_zero hz, mul_zero, mul_zero] at h
    exact (not_lt.mpr h) (pow_pos ha n)
  have h' : (a : ℝ)^n ≤ 2^b * (2^r * (v : ℝ)) := by
    exact_mod_cast h
  have l := Real.log_le_log (by positivity) h'
  rw [Real.log_mul (by positivity) (by positivity),
    Real.log_mul (by positivity) (by positivity),
    Real.log_pow, Real.log_pow, Real.log_pow] at l
  linarith

/-- Exact retrieval on a set leaves errors only on its complement. -/
theorem offload {n a : ℕ} (x : Word n a)
    (S : Finset (Fin n)) (base : Word n a) :
    (univ.filter fun i =>
      (if i ∈ S then x i else base i) ≠ x i).card ≤
        n - S.card := by
  have h : (univ.filter fun i =>
      (if i ∈ S then x i else base i) ≠ x i) ⊆ Sᶜ := by
    intro i hi
    exact mem_compl.mpr fun h =>
      (mem_filter.mp hi).2 (by simp [h])
  simpa only [Finset.card_compl, Fintype.card_fin]
    using card_le_card h

/-- A binary program generator can express at most one behavior per program. -/
theorem skillCode {n a d : ℕ}
    (run : Word d 2 → Word n a) :
    (univ.image run).card ≤ 2^d := by
  simpa [Word, Fintype.card_fun] using
    (card_image_le (s := univ) (f := run))

/-- Rank below the lookup dimension prevents an identity response. -/
theorem rankBarrier {k r : ℕ} {B : Rect k k}
    (hr : r < k) (hb : B.rank ≤ r) :
    B ≠ 1 := fun h =>
  (not_le.mpr hr) (exact_lookup_requires_rank h hb)

/-- A feasible selection forces feasibility of the ranked prefix of budget `k`. -/
theorem zipfNecessary {β h δ : ℝ}
    (hb : 0 ≤ β) (hh : 0 ≤ h)
    {k m : ℕ} (hk : 0 < k) (hm : k ≤ m)
    (S : Finset ℕ)
    (hs : S ⊆ range m) (hc : S.card ≤ k) :
    let w := fun i : ℕ => ((i : ℝ) + 1) ^ (-β)
    let Z := ∑ i ∈ range m, w i
    h * ((∑ i ∈ range m \ S, w i) / Z) ≤ δ →
    h * ((∑ i ∈ Ico k m, w i) / Z) ≤ δ := by
  intro w Z pass
  exact (mul_le_mul_of_nonneg_left
    (pinEnvelope hb hk hm S hs hc).1 hh).trans pass

/-- Inverse-square price at zero floor. Total division gives `price h 1 = 0` at the pole. -/
def price (h a : ℝ) := (h / (1-a))^2

/-- Exact price ratios and strict midpoint inequality for positive scale. -/
theorem knee (h : ℝ) (hh : 0 < h) :
    price h (1/2) < price h (4/5) ∧
    4 * price h (4/5) = 25 * price h (1/2) ∧
    price h (19/20) = 16 * price h (4/5) ∧
    price h (4/5)^2 <
      price h (1/2) * price h (19/20) := by
  unfold price
  constructor
  · ring_nf
    nlinarith [sq_pos_of_pos hh]
  refine ⟨by ring, by ring, ?_⟩
  ring_nf
  nlinarith [show 0 < h^4 by positivity]

/-- Cumulative bounds for a growing error recurrence and a uniform local cost. -/
theorem fcd (H : ℕ) (u e : ℝ)
    (a b r : ℕ → ℝ)
    (init : r 0 = 0)
    (step : ∀ i < H, r (i+1) ≤ r i + e)
    (cost : ∀ i < H, a i ≤ r (i+1))
    (onp : ∀ i < H, b i ≤ u*e) :
    (∑ i ∈ range H, a i) ≤
      H * ((H : ℝ)+1)*e/2 ∧
    (∑ i ∈ range H, b i) ≤ H*u*e := by
  have bound (i : ℕ) (hi : i ≤ H) :
      r i ≤ i*e := by
    induction i with
    | zero => simp [init]
    | succ j ih =>
      rw [Nat.cast_succ, add_mul, one_mul]
      exact (step j hi).trans
        (add_le_add_left (ih (by omega)) _)
  constructor
  · have off (i : ℕ) (hi : i < H) :
        a i ≤ ((i : ℝ)+1)*e := by
      simpa using (cost i hi).trans (bound (i+1) hi)
    refine (sum_le_sum fun i hi =>
      off i (mem_range.mp hi)).trans ?_
    clear off onp step cost bound
    apply le_of_eq
    induction H with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ, ih, Nat.cast_succ]
      ring
  · refine (sum_le_sum fun i hi =>
      onp i (mem_range.mp hi)).trans ?_
    simp [mul_assoc]

/-- A projected residual above five percent excludes every protected 95 percent fit. -/
theorem frozen95 {m n k : ℕ}
    (A : Rect m n) (B : Rect k n) (P : Rect n n)
    (y : RVec m) (d : RVec n)
    (h0 : B * P = 0)
    (fixP : ∀ v, B.mulVec v = 0 → P.mulVec v = v)
    (hd : (A * P).transpose.mulVec
      (y - (A * P).mulVec d) = 0)
    (gap : normSq y / 20 <
      normSq y -
        dotProduct d ((A * P).transpose.mulVec y)) :
    ∀ v, B.mulVec v = 0 →
      normSq y / 20 < skillCost A y v := by
  intro v hv
  exact gap.trans_le
    ((protectedProjectionMinimum A B P y d h0 fixP hd).1.2
      ⟨v,hv,rfl⟩)

/-- Lift a ready-Hub law together with execution, realization, calibration and prompt certificates. -/
theorem sevenLift {L : HubSpec → Prop}
    (law : ∀ G, ready G = true → L G) :
    ∀ G ∈ family,
      L G ∧ ExecutableCertificate G ∧
      Nonempty (HubModel G) ∧
      HubCoverageBundle G ∧ promptLaw G := by
  intro G hg
  have ok := List.all_eq_true.mp readyLedger G hg
  obtain ⟨e, _, p⟩ := sevenPromptSubcircuitBridge G hg
  exact ⟨law G ok, e, readyRealizable G ok,
    (bundleIff G).mpr ok, p⟩

/-- A smaller finite transcript alphabet must lose KL fidelity on a separated teacher family. -/
def QueryBound (G : HubSpec) : Prop :=
  ∀ {X Y : Type} [Fintype X] [Fintype Y]
    (T : X → HubModel G)
    (c : Context G.vocab) (t : ℕ)
    (f : X → Y) (read : Y → RVec G.vocab),
    (∀ x y, x ≠ y →
      ∃ j, 0 < |semantics (T x).net c t j -
        semantics (T y).net c t j|) →
    Fintype.card Y < Fintype.card X →
    ∃ x, 0 <
      Chord.V70.klSoftmax
        (evalLogits (T x).net c t) (read (f x))

/-- All seven schedules inherit the transcript obstruction and the operational certificates. -/
theorem sevenQuery :
    ∀ G ∈ family,
      QueryBound G ∧ ExecutableCertificate G ∧
      Nonempty (HubModel G) ∧
      HubCoverageBundle G ∧ promptLaw G := by
  apply sevenLift
  intro G ok X Y _ _ T c t f read
  exact recallGap (dimensions ok).2.2.1
    f read (fun x => evalLogits (T x).net c t)

/-! ### Rewards and binary tests -/

/-- Centering a unit-interval reward gives the sharp factor one in the TV bound. -/
theorem rewardTV {n : ℕ} (p q R : RVec n) (hp : prob p) (hq : prob q)
    (hr : ∀ i, R i ∈ Set.Icc (0 : ℝ) 1) :
    |∑ i, R i * (p i - q i)| ≤ tv p q := by
  have hz : ∑ i, (p i - q i) = 0 := by rw [sum_sub_distrib, hp.2, hq.2, sub_self]
  have he : ∑ i, R i * (p i - q i) = ∑ i, (R i - 1/2) * (p i - q i) := by
    simp only [sub_mul, sum_sub_distrib, ← mul_sum, hz, mul_zero, sub_zero]
  rw [he, tv, sum_div]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
  have h : |R i - 1/2| ≤ 1/2 := abs_le.mpr (by
    obtain ⟨h₁,h₂⟩ := hr i
    constructor <;> linarith)
  rw [abs_mul]
  linarith [mul_le_mul_of_nonneg_right h (abs_nonneg (p i - q i))]

/-- Equal-prior testing risk has exact minimum (1 − TV)/2 even allowing randomized tests. -/
theorem leCamExact {n : ℕ} (p q : RVec n) (hp : prob p) (hq : prob q) :
    IsLeast {e : ℝ | ∃ R : RVec n, (∀ i, R i ∈ Set.Icc (0 : ℝ) 1) ∧
      e = (∑ i, ((1 - R i) * p i + R i * q i)) / 2} ((1 - tv p q) / 2) := by
  have risk (R : RVec n) :
      ∑ i, ((1 - R i) * p i + R i * q i) = 1 - ∑ i, R i * (p i - q i) := by
    conv_rhs => lhs; rw [← hp.2]
    rw [← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by ring
  constructor
  · let R : RVec n := fun i => if q i ≤ p i then 1 else 0
    refine ⟨R, fun i => by unfold R; split <;> simp, ?_⟩
    have he (i : Fin n) : R i * (p i - q i) = (|p i - q i| + (p i - q i)) / 2 := by
      unfold R
      split
      · next h => rw [abs_of_nonneg (sub_nonneg.mpr h)]; ring
      · next h => rw [abs_of_neg (sub_neg.mpr (lt_of_not_ge h))]; ring
    rw [risk]
    simp only [he, ← sum_div, sum_add_distrib, sum_sub_distrib, hp.2, hq.2, sub_self, add_zero, tv]
  · rintro _ ⟨R, hr, rfl⟩
    rw [risk]
    linarith [(le_abs_self _).trans (rewardTV p q R hp hq hr)]

/-- Expected reward over a finite prompt law. -/
def utility {m n : ℕ} (w : RVec m) (p R : Fin m → RVec n) : ℝ :=
  ∑ x, w x * dotProduct (R x) (p x)

/-- Averaging the TV bound controls absolute error and gives relative retention. -/
theorem retention {m n : ℕ} (w : RVec m) (p q R : Fin m → RVec n)
    (hw : ∀ x, 0 ≤ w x) (hp : ∀ x, prob (p x)) (hq : ∀ x, prob (q x))
    (hr : ∀ x i, R x i ∈ Set.Icc (0 : ℝ) 1) :
    |utility w p R - utility w q R| ≤ ∑ x, w x * tv (p x) (q x) ∧
    ∀ α : ℝ, (∑ x, w x * tv (p x) (q x)) ≤ (1-α) * utility w p R →
      α * utility w p R ≤ utility w q R := by
  have h : |utility w p R - utility w q R| ≤ ∑ x, w x * tv (p x) (q x) := by
    unfold utility
    rw [← sum_sub_distrib]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun x _ => ?_)
    rw [← mul_sub, ← dotProduct_sub, abs_mul, abs_of_nonneg (hw x)]
    exact mul_le_mul_of_nonneg_left (rewardTV _ _ _ (hp x) (hq x) (hr x)) (hw x)
  exact ⟨h, fun α ha => by linarith [(le_abs_self _).trans (h.trans ha)]⟩

/-- A tight 95 percent reward example and a constant reward hiding the same TV gap. -/
theorem rewardWitness :
    let p : RVec 2 := ![4/5,1/5]
    let q : RVec 2 := ![19/25,6/25]
    let R : RVec 2 := ![1,0]
    prob p ∧ prob q ∧ tv p q = 1/25 ∧
      dotProduct R q = 19/20 * dotProduct R p ∧
      dotProduct (1 : RVec 2) p = dotProduct (1 : RVec 2) q ∧
      (1 - tv p q) / 2 = 12/25 := by
  norm_num [prob, Fin.forall_fin_two, Fin.sum_univ_two, tv, dotProduct]

/-! ### KL certificates for single responses and trajectories -/

/-- Pinsker inversion for nonnegative TV allowances. -/
theorem pinskerBudget {n : ℕ} (p q : RVec n) (hp : prob p) (hq : prob q)
    {δ : ℝ} (hd : 0 ≤ δ) (h : divg p q ≤ 2 * δ^2) : tv p q ≤ δ :=
  (eventPinsker p q hp hq ∅).2.trans (Real.sqrt_le_iff.mpr ⟨hd, by linarith⟩)

/-- The logarithmic allowance is strictly smaller whenever 0 < δ² < 1/2. -/
theorem bhSmaller {x : ℝ} (hx : 0 < x) (hs : x < 1/2) :
    -Real.log (1-x) < 2*x := by
  have hp : 0 < 1-x := by linarith
  rw [← Real.log_inv]
  refine (Real.log_le_sub_one_of_pos (inv_pos.mpr hp)).trans_lt ?_
  rw [sub_lt_iff_lt_add, inv_lt_iff_one_lt_mul₀ hp]
  nlinarith

/-- Exact sufficient KL budgets in nats and strict comparisons at all three targets. -/
theorem klTable :
    2 * (1-1/2 : ℝ)^2 = 1/2 ∧ 2 * (1-4/5 : ℝ)^2 = 2/25 ∧
    2 * (1-19/20 : ℝ)^2 = 1/200 ∧
    -Real.log (1-(1-1/2)^2) < 1/2 ∧
    -Real.log (1-(1-4/5)^2) < 2/25 ∧
    -Real.log (1-(1-19/20)^2) < 1/200 := by
  refine ⟨by norm_num, by norm_num, by norm_num, ?_, ?_, ?_⟩
  all_goals
    apply lt_of_lt_of_eq (bhSmaller (by norm_num) (by norm_num))
    norm_num

/-- A per-token KL cap for a positive horizon bounds the sequence TV certificate. -/
theorem tokenBudget {H : ℕ} (hH : 0 < H) {α ε : ℝ} (ha : α ≤ 1)
    (he : ε ≤ 2 * (1-α)^2 / H) : Real.sqrt (H * ε / 2) ≤ 1-α := by
  have h := (le_div_iff₀ (by positivity : (0 : ℝ) < H)).mp he
  exact Real.sqrt_le_iff.mpr ⟨by linarith, by linarith⟩

/-- Exact sufficient KL budgets per token in nats at horizons 128 and 1024. -/
theorem tokenTable :
    2 * (1-1/2 : ℝ)^2 / 128 = 1/256 ∧
    2 * (1-4/5 : ℝ)^2 / 128 = 1/1600 ∧
    2 * (1-19/20 : ℝ)^2 / 128 = 1/25600 ∧
    2 * (1-1/2 : ℝ)^2 / 1024 = 1/2048 ∧
    2 * (1-4/5 : ℝ)^2 / 1024 = 1/12800 ∧
    2 * (1-19/20 : ℝ)^2 / 1024 = 1/204800 := by
  norm_num

/-- A bound on the mean conditional KL suffices for every bounded terminal reward. -/
theorem trajectoryReward (H : ℕ) (size : ℕ → ℕ)
    (p q : (t : ℕ) → RVec (size t))
    (f : (t : ℕ) → Fin (size (t+1)) → Fin (size t))
    (root : p 0 = q 0)
    (hp : ∀ t ≤ H, prob (p t)) (hq : ∀ t ≤ H, prob (q t))
    (hs : ∀ t < H, Function.Surjective (f t))
    (ht : ∀ t < H, mass (f t) (p (t+1)) = p t)
    (hu : ∀ t < H, mass (f t) (q (t+1)) = q t)
    (hH : 0 < H) {α ε : ℝ} (ha : α ≤ 1) (he : ε ≤ 2 * (1-α)^2 / H)
    (avg : (∑ t ∈ range H, ∑ j, p t j * condCellKL (f t) (p (t+1)) (q (t+1)) j)
      / H ≤ ε) :
    tv (p H) (q H) ≤ 1-α ∧
    ∀ R : RVec (size H), (∀ i, R i ∈ Set.Icc (0 : ℝ) 1) →
      |∑ i, R i * (p H i - q H i)| ≤ 1-α := by
  rw [← trajectoryChain H size p q f root hp hq hs ht hu,
    div_le_iff₀ (by positivity : (0 : ℝ) < H), mul_comm ε] at avg
  have h := (eventPinsker _ _ (hp H le_rfl) (hq H le_rfl) ∅).2.trans
    ((Real.sqrt_le_sqrt (div_le_div_of_nonneg_right avg (by norm_num : (0 : ℝ) ≤ 2))).trans
      (tokenBudget hH ha he))
  exact ⟨h, fun R hr => (rewardTV _ _ R (hp H le_rfl) (hq H le_rfl) hr).trans h⟩

/-! ### When traces add information -/

/-- A shared conditional law on every fiber makes the extra KL exactly zero. -/
theorem traceNeutral {n m : ℕ} (f : Fin n → Fin m) (hf : Function.Surjective f)
    (p q : RVec n) (hp : prob p) (hq : prob q)
    (same : ∀ j, ∀ i ∈ cell f j, p i / mass f p j = q i / mass f q j) :
    (∀ j, condCellKL f p q j = 0) ∧ divg p q = divg (mass f p) (mass f q) := by
  have hz (j : Fin m) : condCellKL f p q j = 0 := by
    refine sum_eq_zero fun i hi => ?_
    rw [same j i hi]
    by_cases h : q i / mass f q j = 0
    · rw [h, zero_mul]
    · rw [div_self h, Real.log_one, mul_zero]
  exact ⟨hz, sub_eq_zero.mp (by simpa [hz] using (traceGain f hf p q hp hq).1)⟩

/-- If the coarse answer determines the entire fine observation, refinement is neutral. -/
theorem deterministicTrace {n m : ℕ} (f : Fin n → Fin m) (hf : Function.Surjective f)
    (read : Fin m → Fin n) (hr : Function.LeftInverse read f)
    (p q : RVec n) (hp : prob p) (hq : prob q) :
    divg p q = divg (mass f p) (mass f q) := by
  refine (traceNeutral f hf p q hp hq ?_).2
  intro j i hi
  have hc : cell f j = {i} := by
    ext k
    simp only [cell, mem_filter, mem_univ, true_and, mem_singleton,
      ← (mem_filter.mp hi).2, hr.injective.eq_iff]
  rw [mass, mass, hc, sum_singleton, sum_singleton, div_self (hp.1 i).ne', div_self (hq.1 i).ne']

/-- A two-leaf refinement loses positive KL on collapse, yet fits the 80 percent KL cap. -/
theorem binaryTrace :
    let p : RVec 2 := ![3/5,2/5]
    let q : RVec 2 := ![1/2,1/2]
    let f : Fin 2 → Fin 1 := fun _ => 0
    prob p ∧ prob q ∧ Function.Surjective f ∧ mass f p = 1 ∧ mass f q = 1 ∧
      divg (mass f p) (mass f q) = 0 ∧ 0 < divg p q ∧ divg p q ≤ 2/25 ∧
      divg p q = divg (mass id p) (mass id q) := by
  intro p q f
  have hp : prob p := by norm_num [prob, p, Fin.forall_fin_two, Fin.sum_univ_two]
  have hq : prob q := by norm_num [prob, q, Fin.forall_fin_two, Fin.sum_univ_two]
  have a : mass f p = 1 := by ext i; fin_cases i; norm_num [mass, cell, f, p, Fin.sum_univ_two]
  have b : mass f q = 1 := by ext i; fin_cases i; norm_num [mass, cell, f, q, Fin.sum_univ_two]
  refine ⟨hp,hq,fun j => ⟨0, Subsingleton.elim _ _⟩,a,b,by simp [a,b,divg],?_,?_,
    deterministicTrace id Function.surjective_id id (fun _ => rfl) p q hp hq⟩
  · by_contra! h
    have hh := pinskerBudget p q hp hq (δ := 0) le_rfl (by linarith)
    norm_num [tv,p,q,Fin.sum_univ_two] at hh
  · have h₁ := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 6/5)
    have h₂ := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 4/5)
    norm_num [divg,p,q,Fin.sum_univ_two]
    linarith

/-- A consistent branching tree realizes a strictly positive conditional KL budget. -/
theorem trajectoryWitness :
    ∃ (s : ℕ → ℕ) (p q : (t : ℕ) → RVec (s t))
      (f : (t : ℕ) → Fin (s (t+1)) → Fin (s t)),
      p 0 = q 0 ∧ (∀ t ≤ 1, prob (p t)) ∧ (∀ t ≤ 1, prob (q t)) ∧
      Function.Surjective (f 0) ∧ mass (f 0) (p 1) = p 0 ∧ mass (f 0) (q 1) = q 0 ∧
      0 < divg (p 1) (q 1) ∧ divg (p 1) (q 1) ≤ 2/25 ∧ tv (p 1) (q 1) ≤ 1-4/5 := by
  let s : ℕ → ℕ | 0 => 1 | _+1 => 2
  let p : (t : ℕ) → RVec (s t) | 0 => 1 | _+1 => ![3/5,2/5]
  let q : (t : ℕ) → RVec (s t) | 0 => 1 | _+1 => ![1/2,1/2]
  let f : (t : ℕ) → Fin (s (t+1)) → Fin (s t) | 0 => fun _ => 0 | _+1 => id
  obtain ⟨hp,hq,hf,a,b,_,pos,cap,_⟩ := binaryTrace
  have hr : prob (1 : RVec 1) := by simp [prob]
  have h₁ : ∀ t ≤ 1, prob (p t) := fun | 0, _ => hr | _ + 1, _ => hp
  have h₂ : ∀ t ≤ 1, prob (q t) := fun | 0, _ => hr | _ + 1, _ => hq
  have hs : ∀ t < 1, Function.Surjective (f t) := by intro t h; obtain rfl : t = 0 := (by omega); exact hf
  have ht : ∀ t < 1, mass (f t) (p (t+1)) = p t := by intro t h; obtain rfl : t = 0 := (by omega); exact a
  have hu : ∀ t < 1, mass (f t) (q (t+1)) = q t := by intro t h; obtain rfl : t = 0 := (by omega); exact b
  refine ⟨s,p,q,f,rfl,h₁,h₂,hf,a,b,pos,cap,?_⟩
  refine (trajectoryReward 1 s p q f rfl h₁ h₂ hs ht hu (by decide)
    (α := 4/5) (ε := 2/25) (by norm_num) (by norm_num) ?_).1
  rw [← trajectoryChain 1 s p q f rfl h₁ h₂ hs ht hu, Nat.cast_one, div_one]
  exact cap

/-! ### Adaptive equality queries and observable mismatches -/

/-- An adaptive equality strategy has a query budget and may return a guess early. -/
inductive EqualityTree (d : ℕ) : ℕ → Type where
  /-- Return a guess without using any remaining budget. -/
  | guess {q} (x : Word d 2) : EqualityTree d q
  /-- Spend a query and continue on the observed bit. -/
  | ask {q} (x : Word d 2) (next : Bool → EqualityTree d q) : EqualityTree d (q+1)

/-- The only observation at each query is whether the proposed word equals the target. -/
def EqualityTree.run {d q : ℕ} (θ : Word d 2) (t : EqualityTree d q) : Word d 2 :=
  EqualityTree.rec (motive := fun _ _ => Word d 2)
    (fun x => x) (fun x _ ih => ih (decide (θ = x))) t

/-- A guess returns its label. -/
theorem EqualityTree.run_guess {d q : ℕ} (θ x : Word d 2) :
    (EqualityTree.guess (q := q) x).run θ = x := rfl

/-- A query follows the observed equality bit. -/
theorem EqualityTree.run_ask {d q : ℕ} (θ x : Word d 2) (next : Bool → EqualityTree d q) :
    (EqualityTree.ask x next).run θ = (next (decide (θ = x))).run θ := rfl

/-- Targets identified exactly, including a possible final guess after all negative answers. -/
def EqualityTree.hits {d q : ℕ} (t : EqualityTree d q) : Finset (Word d 2) :=
  univ.filter fun θ => t.run θ = θ

/-- Each query adds at most one target to those identified by its negative branch. -/
theorem equalityCount {d q : ℕ} (t : EqualityTree d q) : t.hits.card ≤ q + 1 := by
  induction t with
  | @guess k x =>
    have sub : (EqualityTree.guess (q := k) x).hits ⊆ {x} := by
      intro θ h
      exact mem_singleton.mpr (by simpa [EqualityTree.run_guess] using (mem_filter.mp h).2.symm)
    exact (card_le_card sub).trans (by simp)
  | ask x next ih =>
    have sub : (EqualityTree.ask x next).hits ⊆ insert x (next false).hits := by
      intro θ h
      by_cases hx : θ = x
      · exact mem_insert.mpr (.inl hx)
      · exact mem_insert.mpr (.inr (mem_filter.mpr ⟨mem_univ _,
          by simpa [EqualityTree.run_ask, hx] using (mem_filter.mp h).2⟩))
    exact (card_le_card sub).trans ((card_insert_le _ _).trans (Nat.succ_le_succ (ih false)))

/-- For any set of q+1 targets, test q of them and reserve the remaining one as a guess. -/
theorem equalityAttains {d q : ℕ} (s : Finset (Word d 2)) (hs : s.card = q+1) :
    ∃ t : EqualityTree d q, t.hits = s := by
  induction q generalizing s with
  | zero =>
    obtain ⟨x,rfl⟩ := card_eq_one.mp hs
    exact ⟨.guess x, by
      ext θ
      rw [EqualityTree.hits, mem_filter, mem_singleton]
      simp [EqualityTree.run_guess, eq_comm]⟩
  | succ q ih =>
    obtain ⟨x,hx⟩ := card_pos.mp (show 0 < s.card by omega)
    obtain ⟨t,ht⟩ := ih (s.erase x) (by rw [card_erase_of_mem hx, hs]; omega)
    refine ⟨.ask x (fun b => if b then .guess x else t), ?_⟩
    ext θ
    by_cases h : θ = x
    · simp [EqualityTree.hits, EqualityTree.run_ask, EqualityTree.run_guess, h, hx]
    · have hm := Finset.ext_iff.mp ht θ
      simpa [EqualityTree.hits, EqualityTree.run_ask, h] using hm

/-- Uniform exact recovery probability on d-bit targets. -/
def EqualityTree.success {d q : ℕ} (t : EqualityTree d q) : ℝ :=
  (t.hits.card : ℝ) / 2^d

/-- The uniform success bound and its 95 percent query requirement. -/
theorem equalityBudget {d q : ℕ} (t : EqualityTree d q) :
    t.success ≤ ((q : ℝ) + 1) / 2^d ∧
    (19/20 ≤ t.success → 19/20 * (2 : ℝ)^d - 1 ≤ q) := by
  have h : t.success ≤ ((q : ℝ) + 1) / 2^d :=
    div_le_div_of_nonneg_right (by exact_mod_cast equalityCount t) (by positivity)
  exact ⟨h, fun hp => by linarith [(le_div_iff₀ (by positivity)).mp (hp.trans h)]⟩

/-- The trace is the first mismatch index or none on an exact match. -/
def firstMismatch {d : ℕ} (θ x : Word d 2) : Option (Fin d) :=
  let s := univ.filter fun i => x i ≠ θ i
  if h : s.Nonempty then some (s.min' h) else none

/-- The reported position disagrees and all earlier bits agree. -/
theorem firstMismatchSpec {d : ℕ} (θ x : Word d 2) (i : Fin d) :
    firstMismatch θ x = some i ↔ x i ≠ θ i ∧ ∀ j < i, x j = θ j := by
  unfold firstMismatch
  dsimp only
  split
  · rw [Option.some.injEq, min'_eq_iff]
    simp only [mem_filter, mem_univ, true_and]
    exact and_congr_right fun _ =>
      ⟨fun h j hj => by_contra fun hn => (not_le.mpr hj) (h j hn),
       fun h j hj => le_of_not_gt fun hji => hj (h j hji)⟩
  · rename_i h
    exact iff_of_false (by simp) fun hi => h ⟨i, mem_filter.mpr ⟨mem_univ _, hi.1⟩⟩

/-- Each round queries the current word once and flips just the reported bit. -/
def traceGuess {d : ℕ} (oracle : Word d 2 → Option (Fin d)) : ℕ → Word d 2 :=
  Nat.rec (motive := fun _ => Word d 2) (fun _ => 0)
    (fun _ x i => if oracle x = some i then 1 - x i else x i)

/-- The initial guess is the all-zero word. -/
theorem traceGuess_zero {d : ℕ} (oracle : Word d 2 → Option (Fin d)) :
    traceGuess oracle 0 = fun _ => 0 := rfl

/-- A successor round updates the previous guess using one mismatch observation. -/
theorem traceGuess_succ {d : ℕ} (oracle : Word d 2 → Option (Fin d)) (k : ℕ) :
    traceGuess oracle (k+1) =
      let x := traceGuess oracle k
      fun i => if oracle x = some i then 1 - x i else x i := rfl

/-- Every round extends the known correct prefix by at least one bit until recovery. -/
theorem traceExact {d : ℕ} (θ : Word d 2) : traceGuess (firstMismatch θ) d = θ := by
  have inv (k : ℕ) (i : Fin d) (hi : i.val < k) : traceGuess (firstMismatch θ) k i = θ i := by
    induction k generalizing i with
    | zero => omega
    | succ k ih =>
      rw [traceGuess_succ]
      dsimp only
      by_cases h : traceGuess (firstMismatch θ) k i = θ i
      · simp [firstMismatchSpec, h]
      · rw [ite_eq_left ((firstMismatchSpec _ _ _).mpr ⟨h, fun j hj => ih j (by omega)⟩)]
        exact (show ∀ a b : Fin 2, a ≠ b → 1 - a = b by decide) _ _ h
  exact funext fun i => inv d i i.isLt

/-- Eight bits require exactly 243 equality queries for 95 percent, and eight trace queries suffice for certainty. -/
theorem oracleSeparation :
    (∀ q : ℕ, ∀ t : EqualityTree 8 q, 19/20 ≤ t.success → 243 ≤ q) ∧
    (∃ t : EqualityTree 8 243, 19/20 ≤ t.success) ∧
    (∀ θ : Word 8 2, traceGuess (firstMismatch θ) 8 = θ) := by
  refine ⟨?_, ?_, fun θ => traceExact θ⟩
  · intro q t hp
    have h := (equalityBudget t).2 hp
    by_contra! hn
    have hq : (q : ℝ) ≤ 242 := by exact_mod_cast (show q ≤ 242 by omega)
    norm_num at h
    linarith
  · have h : 244 ≤ (univ : Finset (Word 8 2)).card := by norm_num [Word, Fintype.card_fun]
    obtain ⟨s, _, hs⟩ := exists_subset_card_eq h
    obtain ⟨t,ht⟩ := equalityAttains (q := 243) s hs
    exact ⟨t, by norm_num [EqualityTree.success, ht, hs]⟩

/-! ### Ordered top-K response alphabets -/

/-- Distinct ordered IDs with one independent b-bit label per rank. -/
abbrev TopResponse (V K b : ℕ) := (Fin K ↪ Fin V) × Word K (2^b)

/-- Exact syntactic message count, including zero when K exceeds the vocabulary. -/
theorem topCount (V K b : ℕ) :
    Fintype.card (TopResponse V K b) = V.descFactorial K * 2^(K*b) := by
  simp only [TopResponse, Word, Fintype.card_prod, Fintype.card_embedding_eq,
    Fintype.card_fun, Fintype.card_fin, ← pow_mul, Nat.mul_comm b K]

/-- The factorial quotient formula applies only when K fits. -/
theorem topFactorial {V K : ℕ} (h : K ≤ V) (b : ℕ) :
    Fintype.card (TopResponse V K b) =
      V.factorial / (V-K).factorial * 2^(K*b) := by
  rw [topCount, Nat.descFactorial_eq_div h]

/-- Base-two log cardinality with a sampled token and an extra independent tail field. -/
theorem topBits {V K : ℕ} (hv : 0 < V) (hk : K ≤ V) (b t : ℕ) :
    Real.log (Fintype.card (Fin V × TopResponse V K b × Word t 2)) / Real.log 2 ≤
      ((K : ℝ)+1) * (Real.log V / Real.log 2) + K*b + t := by
  have hd := Nat.descFactorial_pos.mpr hk
  have h : (V.descFactorial K : ℝ) ≤ (V : ℝ)^K := by
    exact_mod_cast Nat.descFactorial_le_pow V K
  have hl := Real.log_le_log (by positivity) h
  rw [Real.log_pow] at hl
  rw [Fintype.card_prod, Fintype.card_prod, topCount]
  simp only [Word, Fintype.card_fin, Fintype.card_fun, Nat.cast_mul, Nat.cast_pow,
    Nat.cast_ofNat]
  have h2 := Real.log_pos (by norm_num : (1 : ℝ) < 2)
  rw [Real.log_mul (by positivity) (by positivity),
    Real.log_mul (by positivity) (by positivity),
    Real.log_mul (by positivity) (by positivity), Real.log_pow, Real.log_pow,
    Nat.cast_mul, div_le_iff₀ h2]
  field_simp
  linarith

/-- The metadata alone takes between 664 and 665 bits in log cardinality.
A one-token vocabulary has only one possible ID even with one returned rank. -/
theorem topSanity :
    2^664 < Fintype.card (TopResponse 152064 20 16) ∧
    Fintype.card (TopResponse 152064 20 16) < 2^665 ∧
    Fintype.card (TopResponse 1 1 0) = 1 ∧ Fintype.card (TopResponse 1 2 0) = 0 := by
  simp only [topCount]
  rw [show 664 = 344 + 20*16 by rfl, show 665 = 345 + 20*16 by rfl, pow_add, pow_add]
  refine ⟨Nat.mul_lt_mul_of_pos_right ?_ (by positivity),
    Nat.mul_lt_mul_of_pos_right ?_ (by positivity), by decide, by decide⟩
  · rw [show 344 = 172 + 172 by rfl, pow_add]
    decide
  · rw [show 345 = 172 + 173 by rfl, pow_add]
    decide

/-! ### Bounded distortion for facts -/

/-- A patch lists each erroneous coordinate once, with one noncentral symbol there. -/
def factPatches (n a d : ℕ) : Finset (Σ _ : ℕ, Σ S : Finset (Fin n), ↥S → Fin (a - 1)) :=
  (range (d + 1)).sigma fun k => (univ.powersetCard k).sigma fun _ => univ

/-- Exact size of the patch alphabet, including the empty patch. -/
theorem card_factPatches (n a d : ℕ) :
    Fintype.card ↥(factPatches n a d) = ∑ k ∈ range (d + 1), n.choose k * (a - 1)^k := by
  rw [Fintype.card_coe, factPatches, card_sigma]
  apply sum_congr rfl
  intro k _
  rw [card_sigma, sum_const_nat (m := (a - 1)^k), card_powersetCard, card_univ, Fintype.card_fin]
  intro S hS
  rw [card_univ, Fintype.card_fun, Fintype.card_fin, Fintype.card_coe, (mem_powersetCard.mp hS).2]

/-- Any reconstruction within radius d can be repaired with one patch index. -/
theorem factResidual {n a d : ℕ} (guess : Word n a → Word n a)
    (ok : ∀ x, (univ.filter fun i => x i ≠ guess x i).card ≤ d) :
    ∃ patch : Word n a → Fin (∑ k ∈ range (d + 1), n.choose k * (a - 1)^k),
      Function.Injective (fun x => (guess x, patch x)) := by
  let alt (y : Fin a) : {z : Fin a // z ≠ y} ≃ Fin (a - 1) :=
    Fintype.equivFinOfCardEq (by simp [Ne, Fintype.card_subtype_compl])
  let bad (x : Word n a) := univ.filter fun i => x i ≠ guess x i
  let write (x : Word n a) : ↥(factPatches n a d) :=
    ⟨⟨(bad x).card, bad x, fun i => alt (guess x i) ⟨x i, (mem_filter.mp i.property).2⟩⟩,
      mem_sigma.mpr ⟨mem_range.mpr (Nat.lt_succ_of_le (ok x)),
        mem_sigma.mpr ⟨mem_powersetCard.mpr ⟨subset_univ _, rfl⟩, mem_univ _⟩⟩⟩
  let index := Fintype.equivFinOfCardEq (card_factPatches n a d)
  let repair (y : Word n a) (p : ↥(factPatches n a d)) (i : Fin n) : Fin a :=
    if h : i ∈ p.val.2.1 then ((alt (y i)).symm (p.val.2.2 ⟨i, h⟩)).val else y i
  refine ⟨fun x => index (write x), Function.LeftInverse.injective
    (g := fun z => repair z.1 (index.symm z.2)) ?_⟩
  intro x
  funext i
  change repair (guess x) (index.symm (index (write x))) i = x i
  rw [Equiv.symm_apply_apply]
  by_cases h : x i = guess x i <;> simp [repair, write, bad, h]

/-- Worst-case fact storage cut with an exact Hamming-ball factor. -/
theorem boundedFactCut {n a d b r : ℕ} (ha : 0 < a)
    (save : Word n a → Word b 2 × Word r 2) (read : Word b 2 × Word r 2 → Word n a)
    (ok : ∀ x, (univ.filter fun i => x i ≠ read (save x) i).card ≤ d) :
    let v := ∑ k ∈ range (d + 1), n.choose k * (a - 1)^k
    a^n ≤ 2^(b+r) * v ∧
    (n : ℝ) * Real.log a ≤ (↑b + ↑r : ℝ) * Real.log 2 + Real.log v := by
  intro v
  obtain ⟨patch, hp⟩ := factResidual (read ∘ save) ok
  let code (x : Word n a) := ((save x).1, (save x).2, patch x)
  have inj : Function.Injective code := by
    intro x y h
    apply hp
    exact congrArg (fun z => (read (z.1, z.2.1), z.2.2)) h
  refine ⟨?_, factCut ha code inj⟩
  simpa only [Word, Fintype.card_fun, Fintype.card_fin, Fintype.card_prod, pow_add, mul_assoc, v]
    using Fintype.card_le_of_injective code inj

/-- Three binary facts attain the radius-one bound by storing their majority bit. -/
theorem majorityFactCut :
    ∃ save : Word 3 2 → Word 1 2 × Word 0 2, ∃ read : Word 1 2 × Word 0 2 → Word 3 2,
      (∀ x, (univ.filter fun i => x i ≠ read (save x) i).card ≤ 1) ∧
      2^3 = 2^(1+0) * (∑ k ∈ range (1 + 1), Nat.choose 3 k * (2 - 1)^k) := by
  let save (x : Word 3 2) : Word 1 2 × Word 0 2 :=
    (fun _ => if x 0 = x 1 then x 0 else x 2, Fin.elim0)
  let read (z : Word 1 2 × Word 0 2) : Word 3 2 := fun _ => z.1 0
  have ok : ∀ x, (univ.filter fun i => x i ≠ read (save x) i).card ≤ 1 := by
    decide
  exact ⟨save, read, ok, le_antisymm (boundedFactCut (by decide) save read ok).1 (by decide)⟩

/-! ### Approximation floors and acquisition costs -/

/-- Squared price ratio for the 80 to 95 percent step, used below the cutoff.
Total division gives zero at the pole `D = 1/20`. -/
def floorRatio (D : ℝ) : ℝ := ((1/5-D)/(1/20-D))^2

/-- Ratio of prices with the available error reduced by D. -/
theorem floorPrice {D : ℝ} (hd : D < 1/20) (h : ℝ) :
    price h (19/20+D) = floorRatio D * price h (4/5+D) := by
  unfold price floorRatio
  rw [show 1-(19/20+D) = 1/20-D by ring, show 1-(4/5+D) = 1/5-D by ring]
  have ha : 0 < 1/5-D := by linarith
  rw [← mul_pow, div_mul_div_comm, mul_comm (1/5-D),
    mul_div_mul_right _ _ ha.ne']

/-- Exact multipliers under the stipulated passive square and targeted linear laws. -/
theorem acquisitionTable :
    floorRatio 0 = 16 ∧ floorRatio (3/100) = 289/4 ∧
    floorRatio (4/100) = 256 ∧ floorRatio (49/1000) = 22801 ∧
    price (1/2) (1/2) = 1 ∧ price (1/2) (4/5) = 25/4 ∧ price (1/2) (19/20) = 100 ∧
    (1/2 : ℝ)/(1-1/2) = 1 ∧ (1/2 : ℝ)/(1-4/5) = 5/2 ∧ (1/2 : ℝ)/(1-19/20) = 10 := by
  norm_num [floorRatio, price]

/-- Arbitrarily large multipliers occur strictly below the cutoff. -/
theorem floorUnbounded (M : ℝ) :
    ∃ D : ℝ, 0 ≤ D ∧ D < 1/20 ∧ M < floorRatio D := by
  let a := |M| + 1
  have ha : 0 < a := by unfold a; positivity
  let D := 1/20 - 1/(20*a)
  have hd : D < 1/20 := sub_lt_self _ (by positivity)
  have he : (1/5-D)/(1/20-D) = 1+3*a := by
    rw [div_eq_iff (sub_pos.mpr hd).ne']
    unfold D
    field_simp
    ring
  refine ⟨D, sub_nonneg.mpr ?_, hd, ?_⟩
  · rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    unfold a
    linarith [abs_nonneg M]
  · rw [floorRatio, he]
    unfold a
    nlinarith [le_abs_self M, abs_nonneg M, sq_nonneg |M|]

/-- Above the floor cutoff even attainment fails. At equality positive excess is decisive. -/
theorem floorBarrier {D e : ℝ} (h : D ≤ e) :
    (1/20 < D → ¬ e ≤ 1/20) ∧
    (1/20 ≤ D → D < e → ¬ e ≤ 1/20) :=
  ⟨fun hd => not_le.mpr (hd.trans_le h), fun hd he => not_le.mpr (hd.trans_lt he)⟩

/-- Equality is attainable with zero excess, and Lean's total division gives zero at the pole. -/
theorem cutoffWitness :
    (∃ D e : ℝ, D = 1/20 ∧ D ≤ e ∧ e ≤ 1/20) ∧ floorRatio (1/20) = 0 ∧
    ¬ (3/50 : ℝ) ≤ 1/20 ∧ ¬ (51/1000 : ℝ) ≤ 1/20 := by
  refine ⟨⟨1/20,1/20,rfl,le_rfl,le_rfl⟩, by norm_num [floorRatio],
    (floorBarrier (D := 3/50) le_rfl).1 (by norm_num),
    (floorBarrier (D := 1/20) (by norm_num)).2 le_rfl (by norm_num)⟩

/-- The inverse-square price is the exact budget threshold below the cutoff. -/
theorem priceIff {D h τ : ℝ} (hd : D < τ) (hh : 0 < h) {N : ℕ} (hn : 0 < N) :
    D + h / Real.sqrt N ≤ τ ↔ price h (1-τ+D) ≤ N := by
  have hg := sub_pos.mpr hd
  rw [price, show 1-(1-τ+D) = τ-D by ring, ← Real.le_sqrt (by positivity) (by positivity),
    add_comm, ← le_sub_iff_add_le, div_le_iff₀ (by positivity), div_le_iff₀ hg, mul_comm]

/-- Under inverse square-root decay with positive scale, some finite budget works
exactly when the floor is strictly below the target. -/
theorem finitePrice {D h τ : ℝ} (hh : 0 < h) :
    (∃ N : ℕ, 0 < N ∧ D + h / Real.sqrt N ≤ τ) ↔ D < τ := by
  constructor
  · rintro ⟨N,hN,pass⟩
    exact (lt_add_of_pos_right D (by positivity : 0 < h / Real.sqrt N)).trans_le pass
  · intro hd
    obtain ⟨N,hn⟩ := exists_nat_gt (price h (1-τ+D))
    have hN : 0 < N := by exact_mod_cast (sq_nonneg _).trans_lt hn
    exact ⟨N,hN,(priceIff hd hh hN).mpr hn.le⟩

/-- At scale one and floor 4 percent, 10000 units suffice. At 5 percent none suffice. -/
theorem finitePriceWitness :
    (4/100 : ℝ) + 1 / Real.sqrt (10000 : ℕ) = 1/20 ∧
    ¬ ∃ N : ℕ, 0 < N ∧ (1/20 : ℝ) + 1 / Real.sqrt N ≤ 1/20 := by
  rw [finitePrice (by norm_num : (0 : ℝ) < 1)]
  rw [show Real.sqrt (10000 : ℕ) = 100 from
    (Real.sqrt_eq_iff_eq_sq (by norm_num) (by norm_num)).mpr (by norm_num)]
  norm_num

/-! ### Output geometry and protected fitting -/

/-- The score second moment equals pullback energy and controls finite forward KL. -/
theorem fisherPullKL {v d : ℕ} (hv : 0 < v) (z : RVec v) (A : Rect v d) (x : RVec d) :
    let u := A.mulVec x
    let F := dotProduct x ((pull z A).mulVec x)
    F = ∑ i, softmaxVec z i * (u i - dotProduct (softmaxVec z) u)^2 ∧
    |Chord.V70.klSoftmax z (z + u) - F/2| ≤ V73.DeepSeekV41.osc hv u ^ 3 / 24 ∧
    ∀ R : ℝ, diamLe u R → phi (-R) * F ≤ Chord.V70.klSoftmax z (z + u) ∧
      Chord.V70.klSoftmax z (z + u) ≤ phi R * F := by
  dsimp only
  rw [fisherPull hv]
  exact ⟨rfl, fisherCubic hv _ _, fun _ h => fisherMultiplicative hv _ _ h⟩

/-- A common shift is invisible but an antisymmetric direction has unit Fisher energy. -/
theorem fisherWitness :
    let z : RVec 2 := 0
    let F := pull z (1 : Rect 2 2)
    dotProduct (1 : RVec 2) (F.mulVec 1) = 0 ∧
      dotProduct ![1,-1] (F.mulVec ![1,-1]) = 1 ∧ diamLe (![1,-1] : RVec 2) 2 := by
  intro z F
  unfold F
  rw [fisherPull (by decide), fisherPull (by decide), Matrix.one_mulVec, Matrix.one_mulVec]
  norm_num [Chord.V70.ZeroBackprop.softmaxVar, Chord.V70.ZeroBackprop.softmaxMean,
    z, softmaxVec, Fin.sum_univ_two, diamLe, Fin.forall_fin_two]

/-- Exact protected squared-gap crossover, without dividing by a possibly zero baseline. -/
theorem protectedCrossover {m n k : ℕ} (A : Rect m n) (B : Rect k n) (P : Rect n n)
    (y : RVec m) (d : RVec n) (h0 : B * P = 0)
    (fixP : ∀ v, B.mulVec v = 0 → P.mulVec v = v)
    (hd : (A * P).transpose.mulVec (y - (A * P).mulVec d) = 0) (α : ℝ) :
    (∃ v, B.mulVec v = 0 ∧ skillCost A y v ≤ (1-α) * normSq y) ↔
      α * normSq y ≤ dotProduct d ((A * P).transpose.mulVec y) := by
  obtain ⟨hmin,hb,he⟩ := protectedProjectionMinimum A B P y d h0 fixP hd
  constructor
  · rintro ⟨v,hv,h⟩
    linarith [hmin.2 ⟨v,hv,rfl⟩]
  · exact fun h => ⟨P.mulVec d,hb,by linarith⟩

/-- The behavioral gain exceeds the penalized gain by exactly the ridge charge. -/
theorem ridgeGains {m n : ℕ} (A : Rect m n) (y : RVec m) (u : RVec n) {μ : ℝ}
    (hp : 0 < μ) (h : A.transpose.mulVec (y - A.mulVec u) = μ • u) :
    normSq y - skillCost A y u = dotProduct u (A.transpose.mulVec y) + μ * normSq u ∧
    normSq y - (skillCost A y u + μ * normSq u) = dotProduct u (A.transpose.mulVec y) ∧
    ∀ v, skillCost A y u + μ * normSq u ≤ skillCost A y v + μ * normSq v := by
  obtain ⟨he,ho⟩ := driftRidge A y u μ hp h
  have hu := Matrix.dotProduct_transpose_mulVec A u (y - A.mulVec u)
  rw [h, dotProduct_smul, smul_eq_mul, sub_dotProduct] at hu
  have ns {r : ℕ} (v : RVec r) : dotProduct v v = normSq v := by simp only [dotProduct,normSq,sq]
  rw [ns,ns] at hu
  rw [Matrix.dotProduct_transpose_mulVec]
  unfold skillCost
  exact ⟨by linarith,by linarith,ho⟩

/-- Unit ridge on a scalar identity gives behavioral gain three and penalized gain two. -/
theorem ridgeWitness :
    let A := (1 : Rect 1 1)
    let y : RVec 1 := ![2]
    let u : RVec 1 := ![1]
    A.transpose.mulVec (y - A.mulVec u) = (1 : ℝ) • u ∧
      normSq y - skillCost A y u = 3 ∧ normSq y - (skillCost A y u + normSq u) = 2 := by
  intro A y u
  have h : A.transpose.mulVec (y - A.mulVec u) = (1 : ℝ) • u := by
    ext i
    fin_cases i
    norm_num [A,y,u]
  obtain ⟨a,b,_⟩ := ridgeGains A y u (by norm_num) h
  exact ⟨h, by rw [a]; norm_num [A,y,u,normSq,dotProduct], by simpa [A,y,u,dotProduct] using b⟩

/-! ### Witnesses and limits of the conditional bounds -/

/-- A singleton family realizes all three suprema with strict loss on the first collapse. -/
theorem capacityWitness :
    let p : RVec 2 := ![3/5,2/5]
    let q : RVec 2 := ![1/2,1/2]
    let f : Fin 2 → Fin 1 := fun _ => 0
    let g : Fin 1 → Fin 1 := id
    divg (mass g (mass f p)) (mass g (mass f q)) ≤ divg (mass f p) (mass f q) ∧
      divg (mass f p) (mass f q) < divg p q := by
  intro p q f g
  obtain ⟨hp,hq,hf,a,b,hz,pos,_,_⟩ := binaryTrace
  have hl (c : ℝ) : IsLUB (Set.range fun _ : Unit => c) c := by
    rw [Set.range_const]
    exact isLUB_singleton
  have h := capacities f g hf Function.surjective_id (fun _ : Unit => p) (fun _ => q)
    (fun _ => hp) (fun _ => hq) (fun _ => by rw [a]; simp [prob])
    (fun _ => by rw [b]; simp [prob]) (hl _) (hl _) (hl _)
  exact ⟨h.1, hz.trans_lt pos⟩

/-- A rank-zero carrier fails on two facts, while one stored index can leave one error. -/
theorem lookupWitness :
    (0 : Rect 2 2) ≠ 1 ∧
    (univ.filter fun i : Fin 2 => (if i ∈ ({0} : Finset (Fin 2)) then (1 : Fin 2) else 0) ≠ 1).card = 1 ∧
    (univ.image (id : Word 2 2 → Word 2 2)).card = 2^2 := by
  exact ⟨rankBarrier (r := 0) (by decide) (by simp), by decide, by simp [Word]⟩

/-- With two Zipf weights at exponent two, pinning the second leaves 4/5 versus 1/5. -/
theorem zipfWitness :
    let w := fun i : ℕ => ((i : ℝ) + 1) ^ (-(2 : ℝ))
    let Z := ∑ i ∈ range 2, w i
    ((∑ i ∈ range 2 \ {1}, w i) / Z) = 4/5 ∧ ((∑ i ∈ Ico 1 2, w i) / Z) = 1/5 := by
  intro w Z
  rw [show range 2 \ {1} = ({0} : Finset ℕ) by decide, show Ico 1 2 = ({1} : Finset ℕ) by decide]
  norm_num [Z,w,sum_range_succ,Real.rpow_neg,Real.rpow_ofNat]

/-- At four steps both bounds can be tight, yet the same bounds also permit reversed costs. -/
theorem fcdWitness :
    let r := fun i : ℕ => (i : ℝ)/10
    let b := fun _ : ℕ => (1 : ℝ)/10
    (∑ i ∈ range 4, r (i+1)) = 1 ∧ (∑ i ∈ range 4, b i) = 2/5 ∧
    ∃ a : ℕ → ℝ, (∀ i < 4, a i ≤ r (i+1)) ∧
      (∑ i ∈ range 4, a i) < ∑ i ∈ range 4, b i := by
  intro r b
  have h := fcd 4 1 (1/10) (fun i => r (i+1)) b r (by simp [r])
    (by intro i _; unfold r; push_cast; linarith) (fun _ _ => le_rfl) (by simp [b])
  refine ⟨le_antisymm (h.1.trans (by norm_num)) (by norm_num [r,sum_range_succ]),
    by norm_num [b], fun _ => 0, fun i _ => by unfold r; positivity, by norm_num [b]⟩

/-- A one-dimensional column recovers half of a two-coordinate target and cannot recover 95 percent. -/
theorem projectionWitness :
    let A : Rect 2 1 := !![1;0]
    let B : Rect 1 1 := 0
    let y : RVec 2 := ![1,1]
    (∃ v, B.mulVec v = 0 ∧ skillCost A y v ≤ (1-1/2) * normSq y) ∧
      ∀ v, B.mulVec v = 0 → normSq y / 20 < skillCost A y v := by
  intro A B y
  let d : RVec 1 := ![1]
  have h0 : B * 1 = 0 := by simp [B]
  have fixP : ∀ v, B.mulVec v = 0 → (1 : Rect 1 1).mulVec v = v := fun v _ => Matrix.one_mulVec v
  have hd : (A * (1 : Rect 1 1)).transpose.mulVec (y - (A * (1 : Rect 1 1)).mulVec d) = 0 := by
    ext i
    fin_cases i
    norm_num [A,y,d,Matrix.mulVec,dotProduct,Fin.sum_univ_two]
  refine ⟨(protectedCrossover A B 1 y d h0 fixP hd (1/2)).mpr ?_, frozen95 A B 1 y d h0 fixP hd ?_⟩
  all_goals norm_num [A,y,d,normSq,Matrix.mulVec,dotProduct,Fin.sum_univ_two]

/-- A nonzero protection row forces unit residual even with an identity skill map. -/
theorem projectionNonzero :
    let A : Rect 2 2 := 1
    let B : Rect 1 2 := !![1,0]
    let P : Rect 2 2 := !![0,0;0,1]
    let y : RVec 2 := ![1,1]
    B ≠ 0 ∧ P.mulVec y ≠ 0 ∧ B.mulVec (P.mulVec y) = 0 ∧
      skillCost A y (P.mulVec y) = 1 ∧ ∀ v, B.mulVec v = 0 → normSq y / 20 < skillCost A y v := by
  intro A B P y
  have h0 : B * P = 0 := by
    ext i j
    fin_cases i
    fin_cases j <;> norm_num [B,P,Matrix.mul_apply,Fin.sum_univ_two]
  have fixP (v) (h : B.mulVec v = 0) : P.mulVec v = v := by
    have hz := congrFun h 0
    norm_num [B,Matrix.mulVec,dotProduct,Fin.sum_univ_two] at hz
    ext i
    fin_cases i <;> norm_num [P,Matrix.mulVec,dotProduct,Fin.sum_univ_two,hz]
  have hd : (A * P).transpose.mulVec (y - (A * P).mulVec y) = 0 := by
    ext i
    fin_cases i <;> norm_num [A,P,y,Matrix.mulVec,dotProduct,Fin.sum_univ_two]
  obtain ⟨_,hb,he⟩ := protectedProjectionMinimum A B P y y h0 fixP hd
  refine ⟨fun h => ?_, fun h => ?_, hb, he.trans ?_, frozen95 A B P y y h0 fixP hd ?_⟩
  · have := congrFun (congrFun h 0) 0
    norm_num [B] at this
  · have := congrFun h 1
    norm_num [P,y,Matrix.mulVec,dotProduct,Fin.sum_univ_two] at this
  all_goals norm_num [A,P,y,normSq,Matrix.mulVec,dotProduct,Fin.sum_univ_two]

/-! ### Executable Hub specialization -/

/-- Changing only terminal bias realizes any desired logit vector at a fixed context and time. -/
theorem realizeLogits {G : HubSpec} (M : HubModel G) (c : Context G.vocab) (t : ℕ)
    (z : RVec G.vocab) : ∃ S : HubModel G, evalLogits S.net c t = z := by
  let b := z - lin M.net.head (evalHidden M.net c G.ops.length t)
  let N := { M.net with bias := b }
  have e (j : ℕ) : evalRails N c j = evalRails M.net c j := by
    induction j with
    | zero => rfl
    | succ j ih =>
      simp only [evalRails, ih]
      rfl
  refine ⟨⟨N,M.shape,M.ok,M.bankRouting⟩, ?_⟩
  change lin M.net.head (evalHidden N c G.ops.length t) + b = z
  unfold evalHidden
  rw [e]
  exact add_sub_cancel _ _

/-- One isolated logit boost per token gives a separated family on each ready Hub. -/
theorem separatedTeachers {G : HubSpec} (M : HubModel G) (c : Context G.vocab) (t : ℕ) :
    ∃ T : Fin G.vocab → HubModel G, ∀ x y, x ≠ y →
      ∃ j, 0 < |semantics (T x).net c t j - semantics (T y).net c t j| := by
  let z : Fin G.vocab → RVec G.vocab := fun x j => if j = x then 1 else 0
  choose T ht using fun x => realizeLogits M c t (z x)
  refine ⟨T, fun x y h => ?_⟩
  simp only [semantics, ht]
  by_contra! hn
  have he : softmaxVec (z x) = softmaxVec (z y) :=
    funext fun j => sub_eq_zero.mp (abs_nonpos_iff.mp (hn j))
  have hv := Nat.zero_lt_of_lt x.isLt
  have hz : Chord.V70.klSoftmax (z x) (z y) = 0 := by
    rw [Chord.V70.klSoftmax, he]
    refine sum_eq_zero fun i _ => ?_
    rw [div_self (softmaxVec_pos hv _ i).ne', Real.log_one, mul_zero]
  obtain ⟨a,ha⟩ := (zeroKLIffShift hv _ _).mp hz
  have hx := ha x
  have hy := ha y
  simp [z,h,Ne.symm h] at hx hy
  linarith

/-- A native plan, an inhabited transcript obstruction and a reward guarantee for all seven Hubs. -/
theorem sevenRecreation :
    ∀ G ∈ family, QueryBound G ∧ ExecutableCertificate G ∧ Nonempty (HubModel G) ∧
      HubCoverageBundle G ∧ promptLaw G ∧
      (∃ R : DecodeRegimeOptimization.OptimizedPlan G,
        DecodeRegimeOptimization.PlanCertified G R ∧ NativeMTPKernel.planLaw G R) ∧
      (∀ (c : Context G.vocab) (t : ℕ), ∃ T : Fin G.vocab → HubModel G,
        ∀ z : RVec G.vocab, ∃ x, 0 < Chord.V70.klSoftmax (evalLogits (T x).net c t) z) ∧
      (∀ (P Q : HubModel G) (c : Context G.vocab) (t : ℕ) (R : RVec G.vocab),
        (∀ i, R i ∈ Set.Icc (0 : ℝ) 1) →
        Chord.V70.klSoftmax (evalLogits P.net c t) (evalLogits Q.net c t) ≤ 1/200 →
        |∑ i, R i * (semantics P.net c t i - semantics Q.net c t i)| ≤ 1/20) := by
  intro G hg
  obtain ⟨qb,ex,realized,cov,pr⟩ := sevenQuery G hg
  obtain ⟨_,_,_,_,_,hv,plan⟩ := NativeMTPKernel.sevenNative G hg
  refine ⟨qb,ex,realized,cov,pr,plan,?_,?_⟩
  · intro c t
    obtain ⟨M⟩ := realized
    obtain ⟨T,hs⟩ := separatedTeachers M c t
    exact ⟨T, fun z => qb T c t (fun _ => ()) (fun _ => z) hs (by simp; omega)⟩
  · intro P Q c t R hr h
    have hp : prob (semantics P.net c t) := normalized _ _ _ (by omega)
    have hq : prob (semantics Q.net c t) := normalized _ _ _ (by omega)
    exact (rewardTV _ _ R hp hq hr).trans
      (pinskerBudget _ _ hp hq (by norm_num) (h.trans (by norm_num)))

/-! ### Unified Chord distillation advantage -/

section

open Chord.V73.GroupedPaged.Subquadratic NativeMTPKernel DecodeRegimeOptimization

/-- A grouped query and the physical nodes closed on commit, billed at 32 KiB per group
equivalent. This tariff does not count the flat canonical tiles or measure memory traffic. -/
def cdRow (m : ℕ) : ℕ :=
  32768 * (Chord.V73.GroupedPaged.Subquadratic.cost (m+1) + 25 * closures (depth (m+257)) (m+256))

/-- Each individual Qwen3.5-0.8B reference leaf or parent fits 25 group equivalents
of masked vector work. The aggregate prefill allowance of 24 fails for a single leaf. -/
theorem cdNodeCharge :
    qwen35GroupFlops = 8192 ∧ qwen35LeafFlops = 204512 ∧
    24 * qwen35GroupFlops < qwen35LeafFlops ∧
    qwen35LeafFlops ≤ 25 * qwen35GroupFlops ∧ qwen35ParentFlops ≤ 25 * qwen35GroupFlops :=
  ⟨rfl, rfl, by decide, qwen35_build_charge_le.1⟩

/-- The shifted closure count is exactly the number of newly completed physical nodes.
The index set used for cropping lists these same nodes in the reverse transition. -/
theorem cdPhysical (m : ℕ) :
    closures (depth (m+257)) (m+256) =
      (clearSet (depth (m+257)) (leaves 4 16 m) (leaves 4 16 (m+1))).card ∧
    ∀ l ≥ depth (m+257), countAt 4 16 (m+1) l = 0 := by
  constructor
  · rw [clearExact _ (by unfold leaves; omega), closures, built, built,
      show m+256+1 = m+1+256 by omega, (depth48 _).2, (depth48 _).2]
  intro l hl
  apply Nat.div_eq_of_lt
  refine lt_of_lt_of_le ?_ (Nat.pow_le_pow_right (by decide : 0 < 2) hl)
  exact lt_of_le_of_lt (show leaves 4 16 (m+1) ≤ (m+257)/16 by unfold leaves; omega)
    (Nat.lt_pow_succ_log_self (by decide : 1 < 2) _)

/-- The committed tree has logical length `u + 256` so its completed pages are the
physical leaves at `u`. The deferred view supplies the exact KV prefix and cropped nodes
for the grouped query, whose entry count and physical closures determine the row bill. -/
def cdGrouped : Prop :=
  ∀ (d u j : ℕ) (k y : Stream d) (q : RVec d), j < 5 →
    let t := u + j + 1
    let x := fun i => (k i, y i)
    let old := runTree k y (u+256)
    let b : Buf _ _ := ⟨u, x, old.node⟩
    let v := viewAt 4 16 256 t (pushKVOnly x b (u+5))
    let a := crop old t
    pages (u+256) = leaves 4 16 u ∧
    v = (pages t, fun i => x i.val, a.node) ∧
    queryTree a k y q = coarse (groups firstNine 0 t) q k y ∧
    cdRow (u+j) = 32768 * ((queryEntries a k y).length +
      25 * (clearSet (depth (u+j+257)) (leaves 4 16 (u+j)) (leaves 4 16 t)).card)

/-- Cropping the committed tree certifies the grouped readout on all five rows. -/
theorem cdGroupedExact : cdGrouped := by
  intro d u j k y q hj t x old b v a
  obtain ⟨hv, hlen⟩ := runTree_valid k y (u+256)
  have ha : TreeValid k y a := cropValid hv (by unfold t; rw [hlen]; omega)
  refine ⟨(depth48 u).2, ?_, queryTree_eq_coarse k y a ha q, ?_⟩
  · dsimp only [v, viewAt, pushKVOnly, b, a, crop]
    rw [causalCap (by unfold t; omega), ← (depth48 t).1]
    simp only [ite_self]
  · rw [cdRow, queryEntries_length, (cdPhysical _).1]
    rfl

/-- Grouped accounting and independent ordered flat-tile parity for the same deferred
verification scheme with four sinks, sixteen-token pages and a 256-token window. -/
def cdDeferred (α : Type) : Prop :=
  cdGrouped ∧
  ∀ {β F : Type} (f : Builder 16 α β) (x : ℕ → α) (b : Buf α β),
    okAt 4 f x b → ∀ j < 5,
    (pushKVOnly x b (b.len + 5)).node = b.node ∧
    remoteN 4 16 256 (b.len + (j+1)) - leaves 4 16 b.len = 0 ∧
    viewAt 4 16 256 (b.len + (j+1)) (pushKVOnly x b (b.len + 5)) =
      viewAt 4 16 256 (b.len + (j+1)) (serial 4 f x b (j+1)) ∧
    ∀ (s : α → F) (r : Option β → F) (l : α → F),
      causalTiles 4 16 256 s r l (b.len + j + 1) (pushKVOnly x b (b.len + 5)) =
        canonicalTiles 4 16 256 f s r l x (b.len + j + 1)

/-- Each speculative row uses the old tree, with identical ordered tiles even for nonassociative folds. -/
theorem cdDeferredExact (α : Type) : cdDeferred α := by
  refine ⟨cdGroupedExact, ?_⟩
  intro β F f x b hb j hj
  refine ⟨rfl, Nat.sub_eq_zero_of_le (oldOnly (by omega)),
    deferredRowParity f x b (by decide) hb (m := j+1) (g := 5) hj (by decide) id, ?_⟩
  intro s r l
  exact (causalTiles_deferred_eq_canonical (by decide) f s r l x x b hb hj
    (by decide : 5 ≤ 256) (fun _ _ _ => rfl)).1

/-- Concrete nonempty remote tree on which all five deferred rows see committed pages. -/
theorem cdTreeWitness :
    ∃ (f : Builder 16 ℕ ℕ) (b : Buf ℕ ℕ),
      okAt 4 f id b ∧ 0 < remoteN 4 16 256 (b.len + 5) ∧
      viewAt 4 16 256 (b.len + 5) (pushKVOnly id b (b.len + 5)) =
        viewAt 4 16 256 (b.len + 5) (serial 4 f id b 5) := by
  let f : Builder 16 ℕ ℕ := fun _ _ y => ∑ j, y j
  let b : Buf ℕ ℕ := ⟨4096, id, imageAt 4 f id 4096⟩
  have hb : okAt 4 f id b := ⟨fun _ _ => rfl, rfl⟩
  exact ⟨f, b, hb, by change 0 < remoteN 4 16 256 (4096 + 5); decide,
    ((cdDeferredExact ℕ).2 (F := ℕ) f id b hb 4 (by decide)).2.2.1⟩

/-- Charge one group per missing remote leaf at the deepest speculative prefix. -/
def cdRollback (t : ℕ) : ℕ := 32768 * (remoteN 4 16 256 (t+5) - leaves 4 16 t)

/-- The reference trace prices any remote deficit separately from recurrent checkpoints. -/
def cdTrace (t : ℕ) : CycleLedger :=
  ledgerFromTrace (cycleTrace (reprice (fourPhysLedger true 0 0 0 0 0 0) hubQwen354B.d (cdRollback t)))

/-- Validate the reference head tariff and keep the recurrent writes visible. -/
theorem cdNative (t : ℕ) :
    ValidNativeTrace (cdTrace t) hubQwen354B.d hubQwen354B.vocab hubQwen354B.d (hubQwen354B.d / 2) 4096 ∧
    draftTraffic (cdTrace t) = 60293120 ∧ (cdTrace t).rollbackTraffic = 0 ∧
    (cdTrace t).verifyStateWrite = 259522560 := by
  have hz : cdRollback t = 0 := by
    unfold cdRollback
    rw [Nat.sub_eq_zero_of_le (oldOnly (by decide : 5 ≤ 256)), mul_zero]
  unfold cdTrace
  rw [hz]
  have h := nativeTrace (fourPhysLedger true 0 0 0 0 0 0) hubQwen354B.d 0
  refine ⟨(nativeValid true 0 0 0 0 0 0).2, h.1.trans ?_, h.2.2.1, ?_⟩
  · exact congrArg (fun t : ℕ × ℕ × ℕ => t.2.2) physical.2.1
  · rw [(cycleTraceLedger _).1]
    exact (physical.2.2 true).2.2.2

/-- Cycle starts cover a contiguous rollout with one to five emissions per cycle.
The four-token pace allows a final shortfall of at most three emissions. -/
def cdPace (T N : ℕ) (s : ℕ → ℕ) : Prop :=
  s 0 = 0 ∧ s N = T ∧ 4*N ≤ T+3 ∧ ∀ i < N, s i < s (i+1) ∧ s (i+1) ≤ s i + 5

/-- Bill all five grouped verification rows, including potential closures on rejection.
Comparable verification traffic, including recurrent state writes, is shared across arms
or outside this differential attention and draft tariff. -/
def cdRoll (N : ℕ) (s : ℕ → ℕ) : ℕ :=
  ∑ i ∈ range N, (draftTraffic (cdTrace (s i)) + (cdTrace (s i)).rollbackTraffic +
    ∑ j ∈ range 5, cdRow (s i + j))

/-- The same 32 KiB tariff per causal pair for dense attention. -/
def cdDense (T : ℕ) : ℕ := 32768 * dense T

/-- Long-rollout comparison in byte units, including an arbitrary shared bill. -/
def cdLong : Prop :=
  ∀ (T N G : ℕ) (s : ℕ → ℕ), 4096 ≤ T → cdPace T N s →
    G + cdRoll N s < G + cdDense T

/-- The reference native head costs 1840 group equivalents. Comparable verification traffic,
including recurrent state writes, is shared across arms or outside this differential attention
and draft tariff. This proves a tariff comparison without a measured latency claim. -/
theorem rolloutWallClockDominance (α : Type) : cdDeferred α ∧ cdLong := by
  refine ⟨cdDeferredExact α, ?_⟩
  intro T N G s ht hs
  have last (i : ℕ) (hi : i ≤ N) : s i ≤ T := by
    induction hi using Nat.decreasingInduction with
    | self => exact hs.2.1.le
    | of_succ i hi ih => exact (hs.2.2.2 i hi).1.le.trans ih
  let L := Nat.log 2 T
  have row (i : ℕ) (hi : i < N) (j : ℕ) (hj : j < 5) :
      cdRow (s i + j) ≤ 32768 * (330 + 55 * L) := by
    have h := last i hi.le
    have hd : Nat.log 2 ((s i + j + 257) / 16) ≤ L := Nat.log_mono_right (by omega)
    apply Nat.mul_le_mul_left
    have hq := query_le (show s i + j + 1 ≤ s i + j + 257 by omega)
    have hc := (decode (depth (s i + j + 257)) (s i + j + 256)).2
    unfold Chord.V73.GroupedPaged.Subquadratic.G at hq
    unfold depth at hq hc ⊢
    omega
  have bill : cdRoll N s ≤ N * (32768 * (3490 + 275 * L)) := by
    unfold cdRoll
    refine (sum_le_sum (s := range N) (g := fun _ => 32768 * (3490 + 275 * L)) ?_).trans ?_
    · intro i hi
      have h := sum_le_sum (s := range 5) fun j hj => row i (mem_range.mp hi) j (mem_range.mp hj)
      rw [sum_const, card_range, smul_eq_mul] at h
      rw [(cdNative _).2.1, (cdNative _).2.2.1]
      omega
    · simp
  have hn : 15*N ≤ 4*T := by have := hs.2.2.1; omega
  have cut : T * (13960 + 1100 * L) < 15 * dense T :=
    flopCut 13960 1100 15 12 T (by decide) (by decide) ht
  apply Nat.add_lt_add_left
  refine bill.trans_lt ?_
  apply Nat.lt_of_mul_lt_mul_left (a := 15)
  calc
    _ = 15*N * (32768 * (3490 + 275 * L)) := by ring
    _ ≤ 4*T * (32768 * (3490 + 275 * L)) := Nat.mul_le_mul_right _ hn
    _ = 32768 * (T * (13960 + 1100 * L)) := by ring
    _ < 32768 * (15 * dense T) := Nat.mul_lt_mul_of_pos_left cut (by decide)
    _ = 15 * cdDense T := by unfold cdDense; ring

/-- A four-emission schedule at the threshold, including shared training traffic. -/
theorem cdLongWitness :
    cdPace 4096 1024 (fun i => 4*i) ∧
    4400000000000 + cdRoll 1024 (fun i => 4*i) < 4400000000000 + cdDense 4096 := by
  have h : cdPace 4096 1024 (fun i => 4*i) :=
    ⟨rfl, rfl, by decide, fun i _ => by dsimp; omega⟩
  exact ⟨h, (rolloutWallClockDominance ℕ).2 _ _ _ _ le_rfl h⟩

/-- A one-emission schedule loses at the same long horizon. The head and the
local suffix alone suffice for the reverse inequality. -/
theorem cdSlow :
    ¬ cdPace 4096 4096 id ∧ cdDense 4096 < cdRoll 4096 id := by
  refine ⟨fun h => (by decide : ¬ 4*4096 ≤ 4096+3) h.2.2.1, ?_⟩
  have row (i j : ℕ) (hi : 256 ≤ i) : 32768 * 256 ≤ cdRow (id i + j) := by
    apply Nat.mul_le_mul_left
    unfold Chord.V73.GroupedPaged.Subquadratic.cost pages sinks
    dsimp only [id]
    omega
  unfold cdRoll
  refine lt_of_lt_of_le ?_ (sum_le_sum_of_subset (s := Ico 256 4096)
    (t := range 4096) (fun _ h => mem_range.mpr (mem_Ico.mp h).2))
  refine lt_of_lt_of_le ?_ (sum_le_sum (f := fun _ => 60293120 + 5*(32768*256)) ?_)
  · rw [sum_const, Nat.card_Ico, smul_eq_mul]
    unfold cdDense
    have := dense_eq 4096
    omega
  intro i hi
  rw [(cdNative _).2.1, (cdNative _).2.2.1, add_zero]
  have h := sum_le_sum (s := range 5) fun j _ => row i j (mem_Ico.mp hi).1
  rw [sum_const, card_range, smul_eq_mul] at h
  exact Nat.add_le_add_left h _

/-- Amdahl bound for any nonnegative attention charges, including short pure SFT. -/
theorem cdAmdahl (G D C : ℝ) (hg : 0 < G) (hd : 0 ≤ D) (hc : 0 ≤ C) :
    (G + D) / (G + C) ≤ 1 + D / G := by
  calc
    _ ≤ (G + D) / G := div_le_div_of_nonneg_left (by positivity) hg (by linarith)
    _ = _ := by rw [add_div, div_self hg.ne']

/-- Common-unit charge at rate r per FLOP. Incidence already enumerates all three passes. -/
def cdGemm (P T : ℕ) (r : ℝ) : ℝ :=
  ((2 * Fintype.card (Chord.Incidence P T 0) : ℕ) : ℝ) * r

/-- The direct training ledger equals three single passes without rematerialization. -/
theorem cdGemmExact (P T : ℕ) (r : ℝ) :
    cdGemm P T r = 6 * P * T * r ∧ cdGemm P T r = 3 * (2 * (P : ℝ) * T) * r := by
  rw [cdGemm, (Chord.direct_work_exact P T).1]
  push_cast
  exact ⟨rfl, by ring⟩

/-- Pure SFT at a stipulated conversion rate, with no speculative rollout. -/
def cdSft (P : ℕ) (r : ℝ) : Prop :=
  ∀ T : ℕ, 0 < T → T ≤ 2048 →
    let G := cdGemm P T r
    G = 6 * P * T * r ∧ (G + cdDense T) / (G + 32768 * (charged T : ℝ)) ≤ 1001/1000

/-- The threshold on the shared charge per token is a tariff assumption.
At rate one the 35B active pool qualifies. Grouped work loses at 16 and ties at one. -/
def cdShortLaw : Prop :=
  (∀ (P : ℕ) (r : ℝ), 0 < r → 16384000 * 2049 ≤ 6 * P * r → cdSft P r) ∧
  cdSft 35000000000 1 ∧ dense 16 = 136 ∧ charged 16 = 160 ∧
  cdDense 16 < 32768 * charged 16 ∧ dense 1 = charged 1 ∧ cdDense 1 = 32768 * charged 1

/-- Bound the dense increment by one thousandth of the training charge. -/
theorem cdShort : cdShortLaw := by
  have bound (P : ℕ) (r : ℝ) (_hr : 0 < r) (h : 16384000 * 2049 ≤ 6 * P * r) : cdSft P r := by
    intro T ht hu G
    have eq : G = 6 * P * T * r := (cdGemmExact P T r).1
    have hg : 16384000 * 2049 * T ≤ G := by
      rw [eq]
      exact (mul_le_mul_of_nonneg_right h (Nat.cast_nonneg T)).trans_eq (by ring)
    have pos : 0 < G := lt_of_lt_of_le (by positivity) hg
    have hd : cdDense T * 1000 ≤ 16384000 * 2049 * T := by
      have hh := Nat.mul_le_mul_left T (Nat.succ_le_succ hu)
      unfold cdDense
      have := (dense_eq T).le.trans hh
      omega
    have hc : (cdDense T : ℝ) * 1000 ≤ 16384000 * 2049 * T := by exact_mod_cast hd
    refine ⟨eq, (cdAmdahl _ _ _ pos (by positivity) (by positivity)).trans ?_⟩
    have : (cdDense T : ℝ) / G ≤ 1/1000 := (div_le_iff₀ pos).mpr (by linarith)
    linarith
  exact ⟨bound, bound _ _ (by norm_num) (by norm_num), by decide, by decide, by decide, by decide, by decide⟩

/-- Minimum count under perfect byte sharding on decimal 80 GB devices. -/
def cdCards (B : ℕ) : ℕ := (B + 79999999999) / 80000000000

/-- Exact admission test, including the zero-byte and exact-multiple cases. -/
theorem cdFits (B k : ℕ) : cdCards B ≤ k ↔ B ≤ 80000000000 * k := by
  unfold cdCards
  omega

/-- Model, gradients and O6 for the entire expert pool, even when a small subset is active. -/
def cdO6 : ℕ := 2*550000000000 + 2*550000000000 + atgStateBytes 550000000000

/-- The same pool with both AdamW moments and a master copy. -/
def cdAdam : ℕ := 2*550000000000 + 2*550000000000 + adamStateBytes 550000000000 + 4*550000000000

/-- One streamed FP32 logit tile plus a 64 MiB recurrent state and 32 KiB per token. -/
def cdStream (G : HubSpec) (M T : ℕ) : ℕ :=
  cdO6 + 4*M*G.chunk + (67108864 + 32768*T)

/-- Full logits and 96 KiB of KV per token for the same vocabulary. -/
def cdFull (G : HubSpec) (M T : ℕ) : ℕ :=
  cdAdam + 4*M*G.vocab + (32768+65536)*T

/-- Equal one-billion-weight experts. The direct-work fraction excludes routing.
The separate routed comparison charges the router for a 10000 by 100000 expert. -/
def cdExperts : Prop :=
  (∃ S : Finset (Fin 550), S.card = 35 ∧
    (∑ _ ∈ S, (1000000000 : ℝ)) / (∑ _ : Fin 550, (1000000000 : ℝ)) = 7/110) ∧
  (2 * (10000 : ℝ) * 550 + 2 * 35 * 10000 * 100000 < 2 * 550 * 10000 * 100000) ∧
  ∀ T, 110 * (2 * Fintype.card (Chord.Incidence 35000000000 T 0)) =
    7 * (2 * Fintype.card (Chord.Incidence 550000000000 T 0))

/-- Joint memory and compute ledger for a reference student using the Hub vocabulary geometry. -/
def cdMemory (G : HubSpec) : Prop :=
  cdExperts ∧ cdO6 = 4400000000000 ∧ cdAdam = 8800000000000 ∧
  cdCards cdO6 = 55 ∧ cdCards cdAdam = 110 ∧
  (∀ B k, cdCards B ≤ k ↔ B ≤ 80000000000 * k) ∧
  (∀ M T : ℕ, 0 < M → 1025 ≤ T →
    4*M*G.chunk < 4*M*G.vocab ∧ 67108864 + 32768*T < (32768+65536)*T ∧
    cdStream G M T < cdFull G M T) ∧
  (G.vocab ≤ 262144 →
    cdCards (cdStream G 4096 4096) = 56 ∧ cdCards (cdFull G 4096 4096) = 111)

/-- Joint cut for the 35B-active, 550B-resident reference configuration. -/
theorem moeDistillVramCut (G : HubSpec) (ok : ready G = true) : cdMemory G := by
  obtain ⟨hc, hv⟩ := readyChunkBounds ok
  obtain ⟨_, _, h₁, h₂⟩ := trainingLedger 550000000000
  have ho : cdO6 = 4400000000000 := h₁
  have ha : cdAdam = 8800000000000 := h₂
  refine ⟨?_, ho, ha, by rw [ho]; decide, by rw [ha]; decide, cdFits, ?_, ?_⟩
  · refine ⟨?_, (Chord.routed_speedup_iff (by norm_num : (0 : ℝ) < 10000)
      550 35 100000).mpr (by norm_num), ?_⟩
    · let S := Iio (⟨35, by decide⟩ : Fin 550)
      have hs : S.card = 35 := Fin.card_Iio _
      refine ⟨S, hs, (Chord.expert_fraction (by decide : 35 < 550)
        (by norm_num : (0 : ℝ) < 1000000000) S hs).1.trans ?_⟩
      norm_num
    · intro T
      rw [(Chord.direct_work_exact _ _).1, (Chord.direct_work_exact _ _).1]
      ring
  · intro M T hm ht
    have t := (tileLedger hm hc hv).2
    have k := (memoryCut 67108864 32768 65536 T (by decide)).mpr ht
    exact ⟨t, k, Nat.add_lt_add (Nat.add_lt_add (by omega : cdO6 < cdAdam) t) k⟩
  · intro h
    unfold cdStream cdFull cdCards
    omega

/-- Exact combined totals with the 248320-way vocabulary and 4096-wide tile.
The KV crossover is sharp at 1024, and strict byte cuts alone need not save a device. -/
theorem cdMemoryWitness :
    cdMemory hubQwen354B ∧ cdStream hubQwen354B 4096 4096 = 4400268435456 ∧
    cdFull hubQwen354B 4096 4096 = 8804471128064 ∧
    cdCards (cdStream hubQwen354B 4096 4096) = 56 ∧
    cdCards (cdFull hubQwen354B 4096 4096) = 111 ∧
    67108864 + 32768*1024 = (32768+65536)*1024 ∧ cdCards 1 = cdCards 2 := by
  have h := moeDistillVramCut hubQwen354B (by decide)
  obtain ⟨x,y⟩ := h.2.2.2.2.2.2.2 (by decide)
  exact ⟨h, by decide, by decide, x, y, by decide, by decide⟩

/-- Residual factual error after lookup for positive n. Total division gives zero at n = 0. -/
def cdFloor {n v : ℕ} (x base : Word n v) (S : Finset (Fin n)) : ℝ :=
  ((univ.filter fun i => (if i ∈ S then x i else base i) ≠ x i).card : ℝ) / n

/-- Finite teacher-token feasibility in the inverse square-root planning model.
A zero budget cannot certify a positive residual coefficient. -/
def cdMeets (h d a : ℝ) (q : ℕ) : Prop :=
  0 < q ∧ d + h / Real.sqrt q ≤ 1-a

/-- Exact inversion, including the infeasible side of the floor and integer rounding. -/
theorem cdInverse {h : ℝ} (hh : 0 < h) (d a : ℝ) (q : ℕ) :
    cdMeets h d a q ↔ d < 1-a ∧ ⌈price h (a+d)⌉₊ ≤ q := by
  unfold cdMeets price
  rw [Nat.ceil_le]
  constructor
  · rintro ⟨hq, hs⟩
    have hp : 0 < Real.sqrt q := by positivity
    have hd : 0 < 1-(a+d) := by linarith [div_pos hh hp]
    refine ⟨by linarith, (Real.le_sqrt (by positivity) (by positivity)).mp ?_⟩
    rw [div_le_iff₀ hd]
    have h' : h / Real.sqrt q ≤ 1-(a+d) := by linarith
    nlinarith [(div_le_iff₀ hp).mp h']
  · rintro ⟨hd, hq⟩
    have hp : 0 < 1-(a+d) := by linarith
    have hq' : 0 < (q : ℝ) := lt_of_lt_of_le (by positivity) hq
    have hs := (Real.le_sqrt (by positivity) hq'.le).mpr hq
    have hu : h / Real.sqrt q ≤ 1-(a+d) := by
      rw [div_le_iff₀ (by positivity : 0 < Real.sqrt q), mul_comm]
      exact (div_le_iff₀ hp).mp hs
    exact ⟨by exact_mod_cast hq', by linarith⟩

/-- Below the infeasibility threshold a positive floor makes the 80 to 95 multiplier
strictly larger than sixteen, at a fixed coefficient. -/
theorem cdInflation {h d : ℝ} (hh : 0 < h) (hd : 0 < d) (hf : d < 1/20) :
    price h (19/20+d) = ((1/5-d)/(1/20-d))^2 * price h (4/5+d) ∧
    16 * price h (4/5+d) < price h (19/20+d) := by
  have x : 0 < 1/5-d := by linarith
  have y : 0 < 1/20-d := by linarith
  unfold price
  rw [show 1-(19/20+d) = 1/20-d by ring, show 1-(4/5+d) = 1/5-d by ring]
  have eq : (h/(1/20-d))^2 = ((1/5-d)/(1/20-d))^2 * (h/(1/5-d))^2 := by
    rw [← mul_pow, div_mul_div_comm, mul_comm (1/5-d), mul_div_mul_right _ _ x.ne']
  have hr : 4 < (1/5-d)/(1/20-d) := (lt_div_iff₀ y).mpr (by linarith)
  refine ⟨eq, ?_⟩
  rw [eq]
  exact mul_lt_mul_of_pos_right (by nlinarith) (by positivity)

/-- Comparison of FCD certificates. The third inequality compares caps, without
ordering the two realized sums. -/
def cdCaps : Prop :=
  ∀ (H : ℕ) (u e : ℝ) (a b r : ℕ → ℝ), 0 < H → 0 < e → u < ((H : ℝ)+1)/2 →
    r 0 = 0 → (∀ i < H, r (i+1) ≤ r i + e) → (∀ i < H, a i ≤ r (i+1)) →
    (∀ i < H, b i ≤ u*e) →
    (∑ i ∈ range H, a i) ≤ H*((H : ℝ)+1)*e/2 ∧
    (∑ i ∈ range H, b i) ≤ H*u*e ∧ H*u*e < H*((H : ℝ)+1)*e/2

/-- The gap factors as the positive horizon times the span margin times the local error. -/
theorem cdCapCut : cdCaps := by
  intro H u e a b r hH he hu init step cost onp
  obtain ⟨ha, hb⟩ := fcd H u e a b r init step cost onp
  refine ⟨ha, hb, ?_⟩
  have h := mul_lt_mul_of_pos_right (mul_lt_mul_of_pos_left hu (by positivity : 0 < (H : ℝ))) he
  linarith

/-- Strict price savings imply weak rounded savings. For targets at least one half,
half a unit of span slack suffices for strict rounded savings. -/
theorem cdPriceCut {H : ℕ} {u d α : ℝ} (hH : 0 < H) (hu : 0 < u)
    (hs : u < ((H : ℝ)+1)/2) (hd : 0 ≤ d) (hf : d < 1-α) :
    let x := price (H*u) α
    let y := price (H*((H : ℝ)+1)/2) (α+d)
    x < y ∧ ⌈x⌉₊ ≤ ⌈y⌉₊ ∧ (1/2 ≤ α → u + 1/2 ≤ ((H : ℝ)+1)/2 → ⌈x⌉₊ < ⌈y⌉₊) := by
  let p := (H : ℝ)*u / (1-α)
  let k := (H : ℝ)*(H+1)/2
  let q := k / (1-(α+d))
  have ha := hd.trans_lt hf
  have hp : 0 < p := div_pos (by positivity) ha
  have hq : k / (1-α) ≤ q :=
    div_le_div_of_nonneg_left (by unfold k; positivity) (by linarith) (by linarith)
  have ht : p < q := lt_of_lt_of_le (div_lt_div_of_pos_right (by
    unfold k
    linarith [mul_lt_mul_of_pos_left hs (by positivity : 0 < (H : ℝ))]) ha) hq
  have hxy : p^2 < q^2 := pow_lt_pow_left₀ ht hp.le (by decide)
  refine ⟨hxy, Nat.ceil_mono hxy.le, fun half gap => Nat.lt_ceil.mpr ?_⟩
  have one : (1 : ℝ) ≤ H := by exact_mod_cast hH
  have hgap : p+1 ≤ q := by
    refine le_trans ?_ hq
    rw [le_div_iff₀ ha, add_mul, show p * (1-α) = H*u from div_mul_cancel₀ _ ha.ne']
    unfold k
    linarith [mul_le_mul_of_nonneg_left gap (Nat.cast_nonneg H : (0 : ℝ) ≤ H)]
  exact (Nat.ceil_lt_add_one (sq_nonneg p)).trans_le
    (by nlinarith [pow_le_pow_left₀ (by positivity : 0 ≤ p+1) hgap 2] : p^2+1 ≤ q^2)

/-- At local error 1/√q, each successful price certificate controls its own
realized sum, including a separately specified factual floor. -/
def cdRisk (α : ℝ) : Prop :=
  ∀ (H : ℕ) (u : ℝ) (q : ℕ) (a b r : ℕ → ℝ),
    let e := 1 / Real.sqrt q
    r 0 = 0 → (∀ i < H, r (i+1) ≤ r i + e) → (∀ i < H, a i ≤ r (i+1)) →
    (∀ i < H, b i ≤ u*e) →
    (∀ d, cdMeets (H*((H : ℝ)+1)/2) d α q → d + ∑ i ∈ range H, a i ≤ 1-α) ∧
    (∀ D, cdMeets (H*u) D α q → D + ∑ i ∈ range H, b i ≤ 1-α)

/-- Transfer from the inverse-price model to the two trajectory bounds. -/
theorem cdRiskBound (α : ℝ) : cdRisk α := by
  intro H u q a b r e init step cost onp
  obtain ⟨ha, hb⟩ := fcd H u e a b r init step cost onp
  constructor
  · intro d h
    refine (add_le_add_right ha d).trans ?_
    unfold e
    convert h.2 using 1
    ring
  · intro D h
    refine (add_le_add_right hb D).trans ?_
    unfold e
    convert h.2 using 1
    ring

/-- At one target, transfer realized risks and compare exact certificate minima
and total costs. Factual rates are interpreted only for nonempty words. -/
def cdTarget (v : ℕ) (α : ℝ) : Prop :=
  cdRisk α ∧
  (∀ h d : ℝ, 0 < h → 1-α ≤ d → ∀ q, ¬ cdMeets h d α q) ∧
  ∀ {n : ℕ}, 0 < n → ∀ (x base : Word n v) (H : ℕ) (u : ℝ),
    0 < H → 0 < u → u < ((H : ℝ)+1)/2 →
    let D := cdFloor x base univ
    let p := (H : ℝ)*u
    let k := (H : ℝ)*(H+1)/2
    let c := price p (α+D)
    D = 0 ∧ (∀ q, cdMeets p D α q ↔ ⌈c⌉₊ ≤ q) ∧
    ∀ d : ℝ, 0 ≤ d → d < 1-α →
      let b := price k (α+d)
      (∀ q, cdMeets k d α q ↔ ⌈b⌉₊ ≤ q) ∧
      c < b ∧ ⌈c⌉₊ ≤ ⌈b⌉₊ ∧ (1/2 ≤ α → u + 1/2 ≤ ((H : ℝ)+1)/2 → ⌈c⌉₊ < ⌈b⌉₊) ∧
      ∀ (T N G w : ℕ) (s : ℕ → ℕ), 4096 ≤ T → cdPace T N s →
        G + cdRoll N s + w * ⌈c⌉₊ < G + cdDense T + w * ⌈b⌉₊

/-- Compare the sufficient FCD certificates with full external factual coverage. -/
theorem cdTargetCut (v : ℕ) (α : ℝ) (ha : 0 < 1-α) : cdTarget v α := by
  refine ⟨cdRiskBound α, fun h d hh hd q pass => ?_, ?_⟩
  · exact (not_lt.mpr hd) ((cdInverse hh d α q).mp pass).1
  intro n _ x base H u hH hu hs D p k c
  have zero : D = 0 := by
    have h := offload x univ base
    rw [card_univ, Fintype.card_fin, Nat.sub_self] at h
    unfold D cdFloor
    rw [Nat.eq_zero_of_le_zero h, Nat.cast_zero, zero_div]
  have hp : 0 < p := by unfold p; positivity
  have hk : 0 < k := by unfold k; positivity
  refine ⟨zero, fun q => (cdInverse hp D α q).trans (and_iff_right (zero.trans_lt ha)), ?_⟩
  intro d hd hf b
  unfold c
  rw [zero, add_zero]
  obtain ⟨hlt, hle, hstrict⟩ := cdPriceCut hH hu hs hd hf
  refine ⟨fun q => (cdInverse hk d α q).trans (and_iff_right hf), hlt, hle, hstrict, ?_⟩
  intro T N G w s ht pace
  exact Nat.add_lt_add_of_lt_of_le ((rolloutWallClockDominance (Fin v)).2 T N G s ht pace)
    (Nat.mul_le_mul_left w hle)

/-- Joint price, risk and rollout comparisons for every feasible target and all three benchmarks. -/
def cdTeacherLaw (v : ℕ) : Prop :=
  cdCaps ∧ (∀ α : ℝ, 0 < 1-α → cdTarget v α) ∧
  cdTarget v (1/2) ∧ cdTarget v (4/5) ∧ cdTarget v (19/20) ∧
  (∀ p : ℝ, 0 < p → price p (4/5) = 25/4 * price p (1/2) ∧ price p (19/20) = 16 * price p (4/5)) ∧
  ∀ h d : ℝ, 0 < h → 0 < d → d < 1/20 →
    price h (19/20+d) = ((1/5-d)/(1/20-d))^2 * price h (4/5+d) ∧
    16 * price h (4/5+d) < price h (19/20+d)

/-- A common nonnegative integer tariff per teacher token preserves strict rollout savings.
Unmatched retrieval or implementation overhead is outside the ledger. -/
theorem chordTeacherTokenCut (v : ℕ) : cdTeacherLaw v := by
  refine ⟨cdCapCut, cdTargetCut v, cdTargetCut v _ (by norm_num), cdTargetCut v _ (by norm_num),
    cdTargetCut v _ (by norm_num), ?_, fun _ _ hh hd hf => cdInflation hh hd hf⟩
  intro p hp
  obtain ⟨_, h, e, _⟩ := knee p hp
  exact ⟨by linarith, e⟩

/-- Saturating four-step costs give one versus two fifths. Zero off-policy loss
can reverse the realized ordering, and the caps tie at span 5/2. -/
theorem cdCapWitness :
    (∑ i ∈ range 4, ((i : ℝ)+1)/10) = 1 ∧
    (∑ _i ∈ range 4, (1 : ℝ)/10) = 2/5 ∧
    (∑ _i ∈ range 4, (0 : ℝ)) < (∑ _i ∈ range 4, (1 : ℝ)/10) ∧
    (4 : ℝ)*(5/2)*(1/10) = 4*(4+1)*(1/10)/2 ∧
    (∀ i < 4, ((i+1 : ℕ) : ℝ)/10 ≤ i/10 + 1/10) ∧
    (4 : ℝ)*1*(1/10) < 4*(4+1)*(1/10)/2 := by
  have h := cdCapCut 4 1 (1/10) (fun i => ((i : ℝ)+1)/10) (fun _ => 1/10)
    (fun i => i/10) (by decide) (by norm_num) (by norm_num) (by norm_num)
    (by intro i _; push_cast; linarith) (by intro i _; push_cast; exact le_rfl)
    (by intro i _; norm_num)
  refine ⟨?_, ?_, ?_, ?_, ?_, h.2.2⟩
  all_goals norm_num [sum_range_succ]
  intro i _
  linarith

/-- Four steps at span one, with one uncovered address among forty on the baseline. -/
def cdFour (α : ℝ) (c b : ℕ) : Prop :=
  (∀ q, cdMeets 4 0 α q ↔ c ≤ q) ∧ (∀ q, cdMeets 10 (1/40) α q ↔ b ≤ q) ∧
  4400000000000 + cdRoll 1024 (fun i => 4*i) + 7*c < 4400000000000 + cdDense 4096 + 7*b

/-- Exact four-step integer thresholds and total costs at all three targets.
A span just below the crossover can tie after rounding. -/
theorem cdTeacherWitness :
    cdFloor (fun _ : Fin 1 => (1 : Fin 2)) (fun _ => 0) ∅ = 1 ∧
    cdFloor (fun _ : Fin 1 => (1 : Fin 2)) (fun _ => 0) univ = 0 ∧
    (∃ (x base : Word 40 2) (S : Finset (Fin 40)), S.card = 39 ∧ cdFloor x base S = 1/40) ∧
    (∀ q, ¬ cdMeets 10 (1/20) (19/20) q) ∧
    cdFour (1/2) 64 444 ∧ cdFour (4/5) 400 3266 ∧ cdFour (19/20) 6400 160000 ∧
    price 10 (19/20+1/40) = 49 * price 10 (4/5+1/40) ∧
    price (999/1000) (19/20) < price 1 (19/20) ∧
    ⌈price (999/1000) (19/20)⌉₊ = ⌈price 1 (19/20)⌉₊ := by
  have four (α : ℝ) (c b : ℕ) (ha : (1 : ℝ)/40 < 1-α)
      (hc : ⌈price 4 α⌉₊ = c) (hb : ⌈price 10 (α+1/40)⌉₊ = b) (hle : c ≤ b) :
      cdFour α c b := by
    refine ⟨fun q => ?_, fun q => ?_, Nat.add_lt_add_of_lt_of_le cdLongWitness.2 (Nat.mul_le_mul_left 7 hle)⟩
    · rw [cdInverse (by norm_num : (0 : ℝ) < 4), add_zero, hc, and_iff_right (by linarith : 0 < 1-α)]
    · rw [cdInverse (by norm_num : (0 : ℝ) < 10), hb, and_iff_right ha]
  refine ⟨by norm_num [cdFloor], by simp [cdFloor], ?_, ?_,
    four _ _ _ (by norm_num) (by norm_num [price]) ?_ (by decide),
    four _ _ _ (by norm_num) (by norm_num [price]) ?_ (by decide),
    four _ _ _ (by norm_num) (by norm_num [price]) (by norm_num [price]) (by decide),
    by norm_num [price], by norm_num [price], ?_⟩
  · refine ⟨fun _ => 1, fun _ => 0, univ.erase 0, by simp, ?_⟩
    norm_num [cdFloor]
    decide
  · exact (chordTeacherTokenCut 2).2.2.2.2.1.2.1 10 (1/20) (by norm_num) (by norm_num)
  · exact (Nat.ceil_eq_iff (by decide : 444 ≠ 0)).mpr (by norm_num [price])
  · exact (Nat.ceil_eq_iff (by decide : 3266 ≠ 0)).mpr (by norm_num [price])
  · norm_num [price]
    exact (Nat.ceil_eq_iff (by decide : 400 ≠ 0)).mpr (by norm_num)

/-- Coordinates where both the probe and the update are live. -/
def cdOverlap {n : ℕ} (a u : RVec n) : Finset (Fin n) :=
  univ.filter fun j => a j ≠ 0 ∧ u j ≠ 0

/-- Change to every logit of a linear probe under a parameter update. -/
def cdChange {n v : ℕ} (A : Fin v → RVec n) (u : RVec n) : RVec v :=
  fun i => ∑ j, A i j * u j

/-- Product of squared Euclidean norms on the actual overlap of a row and an update. -/
def cdProduct {n : ℕ} (a u : RVec n) : ℝ :=
  (∑ j ∈ cdOverlap a u, a j ^ 2) * (∑ j ∈ cdOverlap a u, u j ^ 2)

/-- Overlap-restricted Cauchy–Schwarz for every probe row. -/
theorem cdCS {n : ℕ} (a u : RVec n) :
    (∑ j, a j * u j)^2 ≤ cdProduct a u := by
  have eq : ∑ j, a j * u j = ∑ j ∈ cdOverlap a u, a j * u j := by
    symm
    refine sum_subset (subset_univ _) ?_
    intro j hj h
    by_cases ha : a j = 0
    · rw [ha, zero_mul]
    · have hu : u j = 0 := by
        by_contra hn
        exact h (mem_filter.mpr ⟨hj, ha, hn⟩)
      rw [hu, mul_zero]
  rw [eq]
  exact sum_mul_sq_le_sq_mul_sq _ _ _

/-- Ideal divisible repair model. Each replay token removes a nonnegative amount
of KL up to the capacity, and together they must remove all of it. -/
def cdRepair (I ρ : ℝ) (k : ℕ) : Prop :=
  ∃ t : Fin k → ℝ, (∀ j, 0 ≤ t j ∧ t j ≤ ρ) ∧ ∑ j, t j = I

/-- Necessity follows by summation. Equal splitting realizes the least token count. -/
theorem cdReplayIff {I ρ : ℝ} (hi : 0 ≤ I) (hr : 0 < ρ) (k : ℕ) :
    cdRepair I ρ k ↔ ⌈I / ρ⌉₊ ≤ k := by
  rw [Nat.ceil_le, div_le_iff₀ hr]
  constructor
  · rintro ⟨t, ht, rfl⟩
    simpa using sum_le_sum (s := univ) fun j _ => (ht j).2
  intro hk
  by_cases h : k = 0
  · subst k
    simp only [Nat.cast_zero, zero_mul] at hk
    exact ⟨fun _ => 0, fun _ => ⟨le_rfl, hr.le⟩, by simp [le_antisymm hk hi]⟩
  have hp : 0 < (k : ℝ) := by positivity
  refine ⟨fun _ => I/k, fun _ => ⟨by positivity, (div_le_iff₀' hp).mpr hk⟩, ?_⟩
  simp [mul_div_cancel₀ _ hp.ne']

/-- Exact logit preservation gives zero KL and requires no divisible replay at any capacity. -/
def cdNoReplay {v : ℕ} (z w : RVec v) : Prop :=
  z = w ∧ Chord.V70.klSoftmax z w = 0 ∧ ∀ ρ, cdRepair (Chord.V70.klSoftmax z w) ρ 0

/-- The actual latent input of a routed expert, including the direct-width case. -/
def cdInput {n : ℕ} {b : Bank} (B : Experts n b) (x : RVec n) : RVec b.latent :=
  if h : b.latent = n then castVec h.symm x else lin (B.enc h) x

/-- Protection tests the transported update. Projecting onto the kernel of the composite
probe characterizes attainable protected targets. For a fixed router and decoder only the
shared and selected expert outputs at the given input need agree. -/
def cdIsolation (v n : ℕ) : Prop :=
  (∀ (M : Rect n n) (A : Rect v n) (z : RVec v) (u : RVec n),
    A.mulVec (M.mulVec u) = 0 → cdNoReplay z (z + cdChange A (M.mulVec u))) ∧
  (∀ (M P : Rect n n) (A : Rect v n) (z : RVec v) (m : ℕ) (D : Rect m n) (y : RVec m),
    (A * M) * P = 0 → (∀ u, (A * M).mulVec u = 0 → P.mulVec u = u) →
    ((∃ u, D.mulVec u = y ∧ cdNoReplay z (z + cdChange A (M.mulVec u))) ↔
      ∃ u, (D * P).mulVec u = y)) ∧
  (∀ (b : Bank) (B C : Experts n b) (x : RVec n),
    B.router = C.router → B.dec = C.dec →
    (∀ j, (B.shared j).run x = (C.shared j).run x) →
    (∀ i, (B.routed (B.route x i)).run (cdInput B x) =
      (C.routed (B.route x i)).run (cdInput C x)) →
    B.route x = C.route x ∧ B.weight x = C.weight x ∧ B.run x = C.run x ∧
    ∀ tail : RVec n → RVec v, cdNoReplay (tail (B.run x)) (tail (C.run x)))

/-- Exact protection through arbitrary linear rail transport and executable expert routing. -/
theorem cdIsolationLaw {v : ℕ} (hv : 0 < v) (n : ℕ) : cdIsolation v n := by
  have same (z w : RVec v) (h : z = w) : cdNoReplay z w := by
    subst w
    have e := (zeroKLIffShift hv z z).mpr ⟨0, fun i => by rw [zero_add]⟩
    exact ⟨rfl, e, fun _ => ⟨0, fun j => Fin.elim0 j, by simp [e]⟩⟩
  have rail (M : Rect n n) (A : Rect v n) (z : RVec v) (u : RVec n)
      (h : A.mulVec (M.mulVec u) = 0) : cdNoReplay z (z + cdChange A (M.mulVec u)) := by
    apply same
    change z = z + A.mulVec (M.mulVec u)
    rw [h, add_zero]
  refine ⟨rail, ?_, ?_⟩
  · intro M P A z m D y h0 hf
    rw [← protectedIff D (A * M) P y h0 hf]
    apply exists_congr
    intro u
    rw [← Matrix.mulVec_mulVec]
    exact and_congr_right fun _ => ⟨fun h => add_eq_left.mp h.1.symm, rail M A z u⟩
  intro b B C x hr hd hs he
  have r : B.route x = C.route x := by simp only [Experts.route, hr]
  have w : B.weight x = C.weight x := by simp only [Experts.weight, r, hr]
  have run : B.run x = C.run x := by
    unfold Experts.run
    simp only [← r, w, hs]
    by_cases h : b.latent = n
    · simp only [cdInput, h, ↓reduceDIte] at he ⊢
      simp only [he]
    · simp only [cdInput, h, ↓reduceDIte] at he ⊢
      simp only [he, hd]
  exact ⟨r, w, run, fun tail => same _ _ (congrArg tail run)⟩

/-- A doubly stochastic swap routes a disjoint update into the protected probe. -/
def cdSwapCase : Prop :=
  let M : Rect 2 2 := !![0, 1; 1, 0]
  let A : Rect 2 2 := !![1, 0; -1, 0]
  let u : RVec 2 := ![0, 1]
  rowStochastic M ∧ (∀ j, ∑ i, M i j = 1) ∧ (∀ i j, A i j = 0 ∨ u j = 0) ∧
    A.mulVec u = 0 ∧ cdChange A (M.mulVec u) = ![1, -1] ∧
    0 < Chord.V70.klSoftmax 0 (0 + cdChange A (M.mulVec u))

/-- The opposite logit changes exclude even a common shift. -/
theorem cdSwapWitness : cdSwapCase := by
  unfold cdSwapCase
  intro M A u
  have d : cdChange A (M.mulVec u) = ![1, -1] := by
    funext i
    fin_cases i <;> norm_num [M, A, u, cdChange, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  refine ⟨?_, ?_, ?_, ?_, d, ?_⟩
  · norm_num [M, rowStochastic, Fin.forall_fin_two, Fin.sum_univ_two]
  · norm_num [M, Fin.forall_fin_two, Fin.sum_univ_two]
  · norm_num [A, u, Fin.forall_fin_two]
  · funext i
    fin_cases i <;> norm_num [A, u, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  rw [d]
  have hv : 0 < 2 := by decide
  refine lt_of_le_of_ne (Chord.V73.OneShotQwen25Dense.klSoftmax_nonneg hv _ _) ?_
  intro h
  obtain ⟨c, hc⟩ := (zeroKLIffShift hv _ _).mp h.symm
  have a := hc 0
  have b := hc 1
  norm_num at a b
  linarith

/-- One shared expert, two routed experts, one selected. Replacing expert one
changes its output even on the protected input but leaves the complete bank invariant. -/
def cdTopCase : Prop :=
  let b : Bank := ⟨2, 1, 1, 2, 1, false⟩
  let B := seedBank 2 b (by decide)
  let C : Experts 2 b := { B with routed := fun _ => B.routed 0 }
  let x : RVec 2 := ![1, 0]
  B.route x 0 = 0 ∧ (B.routed 1).run x 0 < (C.routed 1).run x 0 ∧
    B.route x = C.route x ∧ B.weight x = C.weight x ∧ B.run x = C.run x ∧
    ∀ tail : RVec 2 → RVec 2, cdNoReplay (tail (B.run x)) (tail (C.run x))

/-- Strictly higher score at index zero selects the unchanged expert. -/
theorem cdTopWitness : cdTopCase := by
  unfold cdTopCase
  intro b B C x
  have r : B.route x 0 = 0 := by
    change topKEmb (k := 1) (n := 2) (by decide) (lin (seedRouter 2 2 2) x) 0 = 0
    norm_num [topKEmb, rankByScore, List.finRange_succ, insertScore, lin, seedRouter, Matrix.vecHead,
      x, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  refine ⟨r, ?_, (cdIsolationLaw (by decide : 0 < 2) 2).2.2 b B C x rfl rfl (fun _ => rfl) ?_⟩
  · change (seedRoutedExpert 2 1 false 1).run x 0 < (seedRoutedExpert 2 1 false 0).run x 0
    norm_num [seedRoutedExpert, Expert.run, lin, x, Matrix.mulVec, dotProduct,
      Fin.sum_univ_two, swigluScalar, siluAct]
    change (0 : ℝ) < 1 * (1 + Real.exp (-1))⁻¹
    positivity
  intro i
  have e : i = 0 := Subsingleton.elim (α := Fin 1) _ _
  rw [e, r]
  rfl

/-- A protected probe sees no change on disjoint coordinates. For shared coordinates
the KL and token bounds depend only on the overlap. -/
def cdLinear (v n : ℕ) : Prop :=
  ∀ (A : Fin v → RVec n) (u : RVec n) (z : RVec v) (ρ : ℝ), 0 < ρ →
    let δ := cdChange A u
    let I := Chord.V70.klSoftmax z (z + δ)
    let E := ∑ i, cdProduct (A i) u
    (∀ i, δ i ^ 2 ≤ cdProduct (A i) u) ∧
    0 ≤ I ∧ I ≤ E / 2 ∧
    (∀ k, cdRepair I ρ k ↔ ⌈I/ρ⌉₊ ≤ k) ∧
    ⌈I/ρ⌉₊ ≤ ⌈E/(2*ρ)⌉₊ ∧
    ((∀ i j, A i j = 0 ∨ u j = 0) →
      z + δ = z ∧ I = 0 ∧ ⌈I/ρ⌉₊ = 0 ∧ cdRepair I ρ 0)

/-- Linear overlap bounds, protection after rail transport and executable expert isolation. -/
def cdProtection (v n : ℕ) : Prop := cdLinear v n ∧ cdIsolation v n

/-- Certified logit, KL and ideal replay bounds for probes, mixers and routed banks. -/
theorem skillInterferenceReplayBound {v : ℕ} (hv : 0 < v) (n : ℕ) : cdProtection v n := by
  refine ⟨?_, cdIsolationLaw hv n⟩
  intro A u z ρ hr δ I E
  have hi : 0 ≤ I := Chord.V73.OneShotQwen25Dense.klSoftmax_nonneg hv _ _
  have row (i : Fin v) : δ i ^ 2 ≤ cdProduct (A i) u := cdCS _ _
  have nn (i : Fin v) : 0 ≤ cdProduct (A i) u := (sq_nonneg _).trans (row i)
  have he : 0 ≤ E := sum_nonneg fun i _ => nn i
  have hkl : I ≤ E / 2 := by
    have radius (i : Fin v) : |(z + δ) i - z i| ≤ Real.sqrt E := by
      rw [Pi.add_apply, add_sub_cancel_left]
      apply (Real.le_sqrt (abs_nonneg _) he).mpr
      rw [sq_abs]
      exact (row i).trans (single_le_sum (fun j _ => nn j) (mem_univ i))
    simpa only [Real.sq_sqrt he] using
      Chord.V73.Qwen38FlashNext.terminal hv z (z+δ) (Real.sqrt E) radius
  refine ⟨row, hi, hkl, cdReplayIff hi hr, Nat.ceil_mono ?_, ?_⟩
  · exact (div_le_div_of_nonneg_right hkl hr.le).trans_eq (by ring)
  intro dis
  have hz : z + δ = z := by
    funext i
    rw [Pi.add_apply]
    exact add_eq_left.mpr (sum_eq_zero fun j _ => mul_eq_zero.mpr (dis i j))
  have zero : I = 0 := (zeroKLIffShift hv z (z+δ)).mpr
    ⟨0, fun i => by rw [hz, zero_add]⟩
  have ht : ⌈I/ρ⌉₊ = 0 := by simp [zero]
  exact ⟨hz, zero, ht, (cdReplayIff hi hr 0).mpr ht.le⟩

/-- A nonzero update to the second rail. -/
def cdKick : RVec 2 := ![0, 1]

/-- A dense probe that reads the second coordinate with opposite signs. -/
def cdShared : Fin 2 → RVec 2 := ![![1, 1], ![1, -1]]

/-- Isolation, harmful sharing and harmless common-mode sharing for the very same update.
The harmful case needs one ideal token. A swap breaks isolation, while top-one routing preserves it. -/
theorem cdReplayWitness :
    let a := cdChange (fun _ : Fin 2 => ![(1 : ℝ), 0]) cdKick
    let b := cdChange cdShared cdKick
    let c := cdChange (fun _ : Fin 2 => ![(1 : ℝ), 1]) cdKick
    let I := Chord.V70.klSoftmax 0 (0 + b)
    a = 0 ∧ cdRepair (Chord.V70.klSoftmax 0 (0 + a)) 1 0 ∧
    b 0 = 1 ∧ b 1 = -1 ∧ 0 < I ∧ ¬ cdRepair I 1 0 ∧ cdRepair I 1 1 ∧
    c 0 = 1 ∧ Chord.V70.klSoftmax 0 (0 + c) = 0 ∧ cdSwapCase ∧ cdTopCase := by
  intro a b c I
  have law := (skillInterferenceReplayBound (by decide : 0 < 2) 2).1
  have iso := (law (fun _ => ![1, 0]) cdKick 0 1 (by norm_num)).2.2.2.2.2
    (by intro i j; fin_cases j <;> norm_num [cdKick])
  have denseLaw := law cdShared cdKick 0 1 (by norm_num)
  have h0 : b 0 = 1 := by norm_num [b, cdChange, cdShared, cdKick, Fin.sum_univ_two]
  have h1 : b 1 = -1 := by norm_num [b, cdChange, cdShared, cdKick, Fin.sum_univ_two]
  have pos : 0 < I := by
    refine lt_of_le_of_ne denseLaw.2.1 ?_
    intro h
    obtain ⟨t, ht⟩ := (zeroKLIffShift (by decide : 0 < 2) 0 (0+b)).mp h.symm
    have x := ht 0
    have y := ht 1
    simp only [zero_add, Pi.zero_apply, add_zero, h0, h1] at x y
    linarith
  have cap : I ≤ 1 := by
    refine (Chord.V73.Qwen38FlashNext.terminal (by decide : 0 < 2) 0 (0+b) 1 ?_).trans (by norm_num)
    intro i
    fin_cases i <;> norm_num [h0, h1]
  have rep : ∀ k, cdRepair I 1 k ↔ ⌈I/1⌉₊ ≤ k := denseLaw.2.2.2.1
  refine ⟨by simpa only [zero_add] using iso.1, iso.2.2.2, h0, h1, pos, ?_, ?_, ?_, ?_, cdSwapWitness, cdTopWitness⟩
  · rw [rep, Nat.ceil_le]
    simpa using pos
  · rw [rep, Nat.ceil_le]
    simpa using cap
  · norm_num [c, cdChange, cdKick, Fin.sum_univ_two]
  · apply (zeroKLIffShift (by decide : 0 < 2) _ _).mpr
    exact ⟨1, fun i => by norm_num [c, cdChange, cdKick, Fin.sum_univ_two]⟩

/-- The 550B pool and native head tariffs are common reference scenarios parameterized
by Hub geometry. Protection applies at both the hidden width and the rail count. -/
def cdDistill (G : HubSpec) : Prop :=
  cdDeferred (Fin G.vocab) ∧ cdLong ∧ cdMemory G ∧ cdTeacherLaw G.vocab ∧
  cdProtection G.vocab G.d ∧ cdProtection G.vocab G.rails ∧ cdShortLaw

/-- All seven Hubs inherit the conditional laws and have a certified plan. The 550B pool
and native head tariffs are common reference scenarios parameterized by Hub geometry. -/
theorem sevenChordDistillAdvantage :
    ∀ G ∈ family, ready G = true ∧ cdDistill G ∧ QueryBound G ∧
      cdCards (cdStream G 4096 4096) = 56 ∧ cdCards (cdFull G 4096 4096) = 111 ∧
      ExecutableCertificate G ∧ Nonempty (HubModel G) ∧ HubCoverageBundle G ∧ promptLaw G ∧
      ∃ R : OptimizedPlan G, PlanCertified G R ∧ planLaw G R := by
  have law (G : HubSpec) (ok : ready G = true) : cdDistill G := by
    have h := rolloutWallClockDominance (Fin G.vocab)
    have hv := lt_trans Nat.zero_lt_one (dimensions ok).2.2.1
    exact ⟨h.1, h.2, moeDistillVramCut G ok, chordTeacherTokenCut G.vocab,
      skillInterferenceReplayBound hv G.d, skillInterferenceReplayBound hv G.rails, cdShort⟩
  intro G hg
  obtain ⟨d, ex, model, cov, pr⟩ := sevenLift (L := cdDistill) law G hg
  obtain ⟨ok, _, _, _, _, _, plan⟩ := sevenNative G hg
  have bound : G.vocab ≤ 262144 := by
    simp only [family, List.mem_cons, List.not_mem_nil, or_false] at hg
    rcases hg with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
  obtain ⟨x, y⟩ := d.2.2.1.2.2.2.2.2.2.2 bound
  exact ⟨ok, d, (sevenQuery G hg).1, x, y, ex, model, cov, pr, plan⟩

end

end
end Chord.V80.BlackBoxSkillRecreation
