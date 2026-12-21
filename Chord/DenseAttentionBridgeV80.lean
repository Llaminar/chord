-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.DerivedLedgerAndExecutableHubV80
import Chord.AdaptiveDyadicRetrievalV80
import Chord.DenseToHybridIteration2V80
import Chord.ZeroShotFailureTaxonomyAndIterationV80

/-! # Positive affine cell summaries for causal attention -/

namespace Chord.V80.DenseAttentionBridge
noncomputable section

open Finset Chord Chord.V67 Chord.V70 Chord.V73 Chord.V73.GroupedPaged.Subquadratic
open ParetoHub ExecutableHub AdaptiveRetrieval FailureTaxonomy Real Filter Asymptotics
open Chord.V73.UnifiedRep

variable {n d : ℕ} {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Sink, recent, selected remote, remaining remote, in precedence order. -/
def band (S W : ℕ) (P : Finset (Fin n)) (i : Fin n) : Fin 4 :=
  if i.val < S then 0 else if n ≤ i.val + W then 1 else if i ∈ P then 2 else 3

/-- Conditional attention over a nonempty causal prefix or a reindexed channel. -/
def readout (x : RVec n) (v : Fin n → E) := ∑ i, softmaxVec x i • v i

/-- Exact four-way conservation, including empty components, and the convex norm bound. -/
theorem partition (hn : 0 < n) (S W : ℕ) (P : Finset (Fin n)) (x : RVec n)
    (v : Fin n → E) (M : ℝ) (h : ∀ i, ‖v i‖ ≤ M) :
    let f := band S W P
    (∑ j, ∑ i with f i = j, softmaxVec x i) = 1 ∧
    (∑ j, ∑ i with f i = j, softmaxVec x i • v i) = readout x v ∧ ‖readout x v‖ ≤ M := by
  intro f
  rw [sum_fiberwise, sum_fiberwise, sum_softmaxVec_eq_one hn]
  refine ⟨rfl, rfl, (norm_sum_le _ _).trans ?_⟩
  calc
    _ ≤ ∑ i, softmaxVec x i * M := by
      refine sum_le_sum fun i _ => ?_
      rw [norm_smul, Real.norm_of_nonneg (softmaxVec_pos hn x i).le]
      exact mul_le_mul_of_nonneg_left (h i) (softmaxVec_pos hn x i).le
    _ = M := by rw [← sum_mul, sum_softmaxVec_eq_one hn, one_mul]

/-- Mixture with the complement held fixed. -/
def mix (m : ℝ) (a b : E) := m • a + (1 - m) • b

/-- Coupled error and its aligned-vector sharp triangle bound. -/
theorem coupled (m r : ℝ) (a b c : E) :
    mix r c b - mix m a b = r • (c - a) + (r - m) • (a - b) ∧
    ‖mix r c b - mix m a b‖ ≤ |r| * ‖c - a‖ + |r - m| * ‖a - b‖ := by
  have e : mix r c b - mix m a b = r • (c - a) + (r - m) • (a - b) := by
    simp only [mix, sub_smul, smul_sub, one_smul]
    abel
  refine ⟨e, ?_⟩
  rw [e]
  simpa only [norm_smul, Real.norm_eq_abs] using norm_add_le (r • (c - a)) ((r - m) • (a - b))

/-- Binary terminal KL comparison for a reduced channel mass and gain g relative to the complement. -/
theorem reversal {Z z B g : ℝ} (hz : 0 < z) (hlt : z < Z) (hb : 0 < B) (hg : 0 < g) :
    let r := z / (B + z)
    let m := Z / (B + Z)
    let k := fun u => klSoftmax (0 : RVec 2) (noise (u * g - m))
    (k r < k m ↔ 2 * m < (r + m) * g) ∧ (k m < k r ↔ (r + m) * g < 2 * m) := by
  intro r m k
  have hr : r < m := (div_lt_div_iff₀ (by positivity) (by linarith)).mpr (by nlinarith)
  have e (u : ℝ) : k u = K |u * g - m| := by simp only [k, noise, FT01, K, cosh_abs]
  have h : r * g - m < m * g - m := by nlinarith
  rw [e, e]
  have cmp (x y : ℝ) : K |x| < K |y| ↔ |x| < |y| := by
    refine ⟨fun a => ?_, FT02 (abs_nonneg _)⟩
    by_contra! b
    rcases b.eq_or_lt with b | b
    · rw [b] at a
      exact lt_irrefl _ a
    · exact (FT02 (abs_nonneg _) b).not_ge a.le
  rw [cmp, cmp, ← sq_lt_sq, ← sq_lt_sq]
  have iden : (m * g - m)^2 - (r * g - m)^2 =
      (m * g - r * g) * ((r + m) * g - 2 * m) := by ring
  have hp : 0 < m * g - r * g := by linarith
  constructor
  · rw [← sub_pos, iden, mul_pos_iff_of_pos_left hp, sub_pos]
  · rw [← sub_neg, iden, mul_neg_iff]
    simp only [hp, hp.not_gt, true_and, false_and, or_false, sub_neg]

/-- Exact terminal sign test for any frozen normalizer intervention with logit change u. -/
theorem terminalSign (hn : 0 < n) (z s u : RVec n) :
    (klSoftmax z (s+u) < klSoftmax z s ↔
      klSoftmax s (s+u) < ∑ i, (softmaxVec z i - softmaxVec s i) * u i) ∧
    2 * ((∑ i, |softmaxVec s i - softmaxVec (s+u) i|) / 2)^2 ≤
      klSoftmax s (s+u) - klSoftmax s s := by
  have h : klSoftmax s s = 0 := by simp [klSoftmax, div_self (softmaxVec_pos hn s _).ne']
  rw [DeepSeekV41.kl_tilt_identity hn z s u, h, sub_zero]
  exact ⟨by constructor <;> intro a <;> linarith, DeepSeekV41.pinsker_softmax_lower hn _ _⟩

/-- Scalar rank-one keys and values (0,1) give a logistic conditional mean. -/
def tilt (q : ℝ) := exp q / (1 + exp q)

/-- The obstruction target is an actual two-token softmax read. -/
theorem tiltRead (q : ℝ) : readout ![0,q] ![(0:ℝ),1] = tilt q := by
  simp [readout, softmaxVec, tilt, Fin.sum_univ_two]

/-- A fixed-history affine readout has an irreducible three-query error at every write rank. -/
theorem rankFloor (a b : ℕ → ℝ) (p : ℕ) :
    ∃ j ∈ ({1, 2, 3} : Finset ℕ), 3 / 140 ≤
      |a p + b p * (j * log 3) - tilt (j * log 3)| := by
  by_contra! h
  have h₁ := h 1 (by simp)
  have h₂ := h 2 (by simp)
  have h₃ := h 3 (by simp)
  simp only [tilt, Real.exp_nat_mul, Real.exp_log (by norm_num : (0:ℝ) < 3), abs_lt] at h₁ h₂ h₃
  norm_num at h₁ h₂ h₃
  linarith

/-- A query twin has identical wake probability on both contexts. F and D include their priors. -/
theorem twins {Q : Type} (gate : Q → ℝ) (q : Q) {F D b : ℝ}
    (hf : 0 < F) (hl : 0 ≤ gate q) (hu : gate q ≤ b) (hb : b < 1) :
    min F D ≤ (1 - gate q) * F + gate q * D ∧
    0 < (1 - b) * F ∧ (1 - b) * F ≤ (1 - gate q) * F := by
  refine ⟨?_, mul_pos (by linarith) hf, by nlinarith⟩
  rcases le_total F D with h | h
  · rw [min_eq_left h]
    nlinarith
  · rw [min_eq_right h]
    nlinarith [mul_nonneg (sub_nonneg.mpr (hu.trans hb.le)) (sub_nonneg.mpr h)]

/-- Conditional firing importance converts a missed-trigger fraction into expected KL. -/
theorem firing {p k g b : ℝ} (hp : 0 < p) (hk : 0 < k) (hg : 1 < g) (hb : b < 1) :
    let f := p * (g*k)
    let d₀ := (1-p) * k
    f + d₀ = k * (1 + p*(g-1)) ∧ (1-b) * p * k < (1-b) * f := by
  refine ⟨by ring, ?_⟩
  have h := mul_lt_mul_of_pos_left hg (mul_pos (mul_pos (sub_pos.mpr hb) hp) hk)
  linarith

/-- Any top-eight mass trigger wakes an enclosing box/ball cell, even with an entropy conjunct. -/
theorem wake (q : AdaptiveRetrieval.Vec d) (k : ℕ → AdaptiveRetrieval.Vec d) (P : Cell) (hp : P.card ≤ 8)
    (b : ℕ → Box d) (a : ℕ → Ball d)
    (hc : ∀ i ∈ P, (∀ j, (b i).lo j ≤ k i j) ∧ (∀ j, k i j ≤ (b i).hi j) ∧
      ‖k i - (a i).c‖ ≤ (a i).r)
    {τ Z L : ℝ} (ht : 0 < τ) (hl : 0 < L) (hz : L ≤ Z)
    (fire : τ * Z ≤ ∑ i ∈ P, exp (inner ℝ q (k i))) :
    ∃ i ∈ P, τ * L ≤ 8 * exp (AdaptiveRetrieval.upper q (b i) (a i)) := by
  have h : τ * L ≤ ∑ i ∈ P, exp (inner ℝ q (k i)) :=
    (mul_le_mul_of_nonneg_left hz ht.le).trans fire
  have ne : P.Nonempty := by
    by_contra! he
    rw [he, sum_empty] at h
    exact (mul_pos ht hl).not_ge h
  by_contra! hn
  have e : ∑ i ∈ P, exp (inner ℝ q (k i)) < ∑ _i ∈ P, τ * L / 8 := by
    apply sum_lt_sum_of_nonempty ne
    intro i hi
    obtain ⟨u,v,w⟩ := hc i hi
    linarith [hn i hi, exp_le_exp.mpr (enclosed q (k i) (b i) (a i) u v w).2]
  rw [sum_const, nsmul_eq_mul] at e
  have h8 : (P.card : ℝ) ≤ 8 := by exact_mod_cast hp
  nlinarith [mul_le_mul_of_nonneg_right h8 (show 0 ≤ τ * L / 8 by positivity)]

/-- Equal-margin decoys, with residual background mass B and exact aggregate separation. -/
theorem decoys (D : ℕ) (hd : 0 < D) (s m B : ℝ) :
    exp s / (B + exp s + ∑ _i ∈ range D, exp (s-m)) =
      1 / (B / exp s + 1 + D * exp (-m)) ∧
    s - log (∑ _i ∈ range D, exp (s-m)) = m - log D := by
  rw [sum_const, card_range, nsmul_eq_mul]
  constructor
  · rw [sub_eq_add_neg, exp_add]
    field_simp
  · rw [log_mul (by positivity) (exp_pos _).ne', log_exp]
    ring

/-- Near ties force competition even without equal decoy scores. -/
theorem nearTies (s δ : ℝ) (x : RVec n) (h : ∀ i, |s - x i| ≤ δ) :
    n * exp (s-δ) ≤ ∑ i, exp (x i) ∧ (∑ i, exp (x i)) ≤ n * exp (s+δ) := by
  constructor
  · simpa using sum_le_sum (s := univ) (f := fun _ => exp (s-δ)) (g := fun i => exp (x i))
      (fun i _ => exp_le_exp.mpr (by linarith [(abs_le.mp (h i)).2]))
  · simpa using sum_le_sum (s := univ) (f := fun i => exp (x i)) (g := fun _ => exp (s+δ))
      (fun i _ => exp_le_exp.mpr (by linarith [(abs_le.mp (h i)).1]))

/-- Equal-norm key geometry controls the individual margin. -/
theorem cosine (q x y : AdaptiveRetrieval.Vec d) (h : ‖x‖ = ‖y‖) :
    |inner ℝ q x - inner ℝ q y| ≤ ‖q‖ * √(2 * (‖x‖ ^ 2 - inner ℝ x y)) := by
  rw [← inner_sub_right, show 2 * (‖x‖ ^ 2 - inner ℝ x y) = ‖x - y‖ ^ 2 by
    rw [norm_sub_sq_real, h]; ring, Real.sqrt_sq (norm_nonneg _)]
  exact abs_real_inner_le_norm _ _

/-- Secant slope on a shifted interval, continuous convention at zero. -/
def slope (D : ℝ) := if D = 0 then 1 else (exp D - 1) / D

/-- Maximum log excess of the secant. -/
def gap (D : ℝ) := log (slope D) - 1 + 1 / slope D

/-- Sharp range KL and affine log excess share a quadratic majorant. -/
theorem gapBound {D : ℝ} (h : 0 ≤ D) : gap D ≤ D^2 / 8 := by
  rcases h.eq_or_lt with h | h
  · simp [← h, gap, slope]
  have a := OneShotQwen25Dense.range_kl_sharp_witness h
  extract_lets c p b z u at a
  obtain ⟨_, _, _, he, hk⟩ := a
  have e := (logit_oscillation_ce_tv_kl_cert (by decide : 0 < 2) z (z + u)).2.2.2.2.2.1
  simp only [Pi.add_apply, add_sub_cancel_left] at e
  change klSoftmax z (z + u) ≤ (OneShotQwen25Dense.osc (by decide) u)^2 / 8 at e
  rw [he, hk] at e
  simpa only [gap, slope, ite_eq_right h.ne'] using e

/-- Uniform minimax log error over all positive affine weights on [0,D]. -/
theorem minimax (D : ℝ) (hd : 0 < D) :
    let s := slope D
    let e := gap D
    (∀ t : ℝ, 0 ≤ t → t ≤ D → |log (1 + s*t) - e/2 - t| ≤ e/2) ∧
    ∀ a b r : ℝ, (∀ t : ℝ, 0 ≤ t → t ≤ D → 0 < a + b*t ∧
      |log (a+b*t) - t| ≤ r) → e/2 ≤ r := by
  simp only [gap, slope, ite_eq_right hd.ne']
  set s := (exp D - 1) / D
  have hs : 1 ≤ s := (le_div_iff₀ hd).mpr (by linarith [add_one_le_exp D])
  have sp : 0 < s := zero_lt_one.trans_le hs
  have hD : s * D = exp D - 1 := div_mul_cancel₀ _ hd.ne'
  constructor
  · intro t ht h
    have hp : 0 < 1 + s*t := by positivity
    have hc := convexOn_exp.2 (Set.mem_univ (0 : ℝ)) (Set.mem_univ D)
      (sub_nonneg.mpr ((div_le_one hd).mpr h)) (div_nonneg ht hd.le) (sub_add_cancel 1 (t / D))
    simp only [smul_eq_mul, mul_zero, zero_add, div_mul_cancel₀ _ hd.ne', exp_zero] at hc
    have l : t ≤ log (1+s*t) := (le_log_iff_exp_le hp).mpr (hc.trans_eq (by unfold s; ring))
    have w := log_le_sub_one_of_pos (div_pos hp sp)
    rw [log_div hp.ne' sp.ne', add_div, mul_div_cancel_left₀ _ sp.ne'] at w
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  · intro a b r ok
    let z := 1 - 1 / s
    have hz : 0 ≤ z := sub_nonneg.mpr ((div_le_one sp).mpr hs)
    have hu : z ≤ D := by
      have w := add_one_le_exp (-D)
      rw [exp_neg, ← one_div] at w
      have ws := (le_div_iff₀ (exp_pos D)).mp w
      unfold z
      rw [sub_le_comm, le_div_iff₀ sp]
      apply le_of_mul_le_mul_right _ hd
      rw [mul_assoc, hD]
      nlinarith
    have low (t : ℝ) (ht : 0 ≤ t) (h : t ≤ D) : exp (-r)*exp t ≤ a+b*t := by
      rw [← exp_add]
      exact (le_log_iff_exp_le (ok t ht h).1).mp (by linarith [(abs_le.mp (ok t ht h).2).1])
    have c := low 0 le_rfl hd.le
    simp only [exp_zero, mul_one, mul_zero, add_zero] at c
    have d' := low D hd.le le_rfl
    have w : exp (-r)*s ≤ a+b*z := by
      apply le_of_mul_le_mul_right _ hd
      have e := add_le_add (mul_le_mul_of_nonneg_right c (sub_nonneg.mpr hu))
        (mul_le_mul_of_nonneg_right d' hz)
      have he : s * z = s - 1 := by
        unfold z
        rw [mul_sub, mul_one, mul_div_cancel₀ _ sp.ne']
      rw [mul_assoc, hD]
      rw [show exp D = s * D + 1 by linarith] at e ⊢
      linarith [congrArg (fun x : ℝ => exp (-r) * D * x) he]
    have hl := log_le_log (mul_pos (exp_pos _) sp) w
    rw [log_mul (exp_pos _).ne' sp.ne', log_exp] at hl
    have hh := (abs_le.mp (ok z hz hu).2).2
    unfold z at hh
    linarith

/-- Surrogate score for lower endpoint l and width D. -/
def fitted (l D x : ℝ) := l - gap D / 2 + log (1 + slope D * (x-l))

/-- Token certificate, exact on zero width and invariant under a common shift. -/
theorem fit {l D x : ℝ} (hl : l ≤ x) (hu : x ≤ l + D) :
    |fitted l D x - x| ≤ gap D / 2 ∧ gap D / 2 ≤ D^2 / 16 ∧
    ∀ c, fitted (l+c) D (x+c) = fitted l D x + c := by
  refine ⟨?_, by linarith [gapBound (show 0 ≤ D by linarith)], fun c => ?_⟩
  · rcases (show 0 ≤ D by linarith).eq_or_lt with h | h
    · simp [← h, show x = l by linarith, fitted, gap, slope]
    · convert (minimax D h).1 (x-l) (by linarith) (by linarith) using 2
      unfold fitted
      ring
  · unfold fitted
    rw [add_sub_add_right_eq_sub]
    ring

/-- A cell moment evaluated from sum v and the key by value outer-product sum. -/
def moment (u : Cell) (q : RVec d) (k : Stream d) (v : ℕ → ℝ) (l D : ℝ) :=
  exp (l - gap D / 2) * ((1 - slope D*l) * (∑ i ∈ u, v i) +
    slope D * dot q (fun j => ∑ i ∈ u, k i j * v i))

/-- One pass over summary coordinates suffices for both v and the unit normalizer lane. -/
theorem momentEq (u : Cell) (q : RVec d) (k : Stream d) (v : ℕ → ℝ) (l D : ℝ)
    (h : ∀ i ∈ u, l ≤ dot q (k i)) (hd : 0 ≤ D) :
    moment u q k v l D = ∑ i ∈ u, exp (fitted l D (dot q (k i))) * v i := by
  have hs : 0 < slope D := by
    rcases hd.eq_or_lt with e | e
    · simp [← e, slope]
    · simp only [slope, ite_eq_right e.ne']
      exact div_pos (by linarith [add_one_le_exp D]) e
  have e : dot q (fun j => ∑ i ∈ u, k i j * v i) = ∑ i ∈ u, dot q (k i) * v i := by
    simp only [dot, mul_sum, sum_mul, mul_assoc]
    rw [sum_comm]
  rw [moment, e, mul_sum, mul_sum, ← sum_add_distrib, mul_sum]
  refine sum_congr rfl fun i hi => ?_
  rw [fitted, exp_add, exp_log (by have := sub_nonneg.mpr (h i hi); positivity)]
  ring

/-- Routing plus carried-value drift, applicable successively at two pointer hops. -/
theorem route (hn : 0 < n) (x y : RVec n) (v w : Fin n → E) (M e : ℝ)
    (hv : ∀ i, ‖v i‖ ≤ M) (hw : ∀ i, ‖w i - v i‖ ≤ e) :
    ‖readout y w - readout x v‖ ≤ e + (∑ i, |softmaxVec y i - softmaxVec x i|) * M := by
  unfold readout
  rw [← sum_sub_distrib]
  refine (norm_sum_le _ _).trans ?_
  calc
    _ ≤ ∑ i, (softmaxVec y i * e + |softmaxVec y i - softmaxVec x i| * M) := by
      refine sum_le_sum fun i _ => ?_
      have h := (softmaxVec_pos hn y i).le
      rw [show softmaxVec y i • w i - softmaxVec x i • v i =
          softmaxVec y i • (w i - v i) + (softmaxVec y i - softmaxVec x i) • v i by
        rw [smul_sub, sub_smul]; abel]
      refine (norm_add_le _ _).trans ?_
      rw [norm_smul, norm_smul, Real.norm_of_nonneg h, Real.norm_eq_abs]
      exact add_le_add (mul_le_mul_of_nonneg_left (hw i) h)
        (mul_le_mul_of_nonneg_left (hv i) (abs_nonneg _))
    _ = _ := by rw [sum_add_distrib, ← sum_mul, ← sum_mul, sum_softmaxVec_eq_one hn, one_mul]

/-- Total variation of a two-hop pointer is at most the first TV plus mean conditional TV. -/
theorem twoHop (hn : 0 < n) (hd : 0 < d) (x y : RVec n) (a b : Fin n → RVec d) :
    let p := softmaxVec x
    let q := softmaxVec y
    let A := fun i => softmaxVec (a i)
    let B := fun i => softmaxVec (b i)
    (∑ j, |(∑ i, p i * A i j) - ∑ i, q i * B i j|) / 2 ≤
      (∑ i, |p i - q i|) / 2 + ∑ i, q i * ((∑ j, |A i j - B i j|) / 2) := by
  intro p q A B
  have f (i : Fin n) (j : Fin d) :
      |p i * A i j - q i * B i j| ≤ |p i - q i| * A i j + q i * |A i j - B i j| := by
    have e := abs_add_le ((p i - q i) * A i j) (q i * (A i j - B i j))
    rw [show (p i - q i) * A i j + q i * (A i j - B i j) = p i * A i j - q i * B i j by ring,
      abs_mul, abs_mul, abs_of_pos (softmaxVec_pos hn y i),
      abs_of_pos (softmaxVec_pos hd (a i) j)] at e
    exact e
  simp_rw [← sum_sub_distrib]
  refine (div_le_div_of_nonneg_right (sum_le_sum fun j _ =>
    (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => f i j)) (by norm_num : (0:ℝ) ≤ 2)).trans ?_
  rw [sum_comm]
  simp only [sum_add_distrib, ← mul_sum, A, sum_softmaxVec_eq_one hd, mul_one,
    add_div, sum_div, mul_div_assoc]
  exact le_rfl

/-- Joint log-partition, routing KL and value certificate for any positive feature family. -/
theorem envelope (hn : 0 < n) (x y : RVec n) (v : Fin n → E) {r M : ℝ}
    (hr : 0 ≤ r) (hm : 0 ≤ M) (hv : ∀ i, ‖v i‖ ≤ M) (h : ∀ i, |y i - x i| ≤ r) :
    |logSumExp y - logSumExp x| ≤ r ∧ klSoftmax x y ≤ gap (2*r) ∧
    ‖readout y v - readout x v‖ ≤ 2 * tanh (r/2) * M := by
  have a := output_logit_ce_and_softmax_tv_cert hn x y hr h
  refine ⟨a.1, ?_, ?_⟩
  · rcases hr.eq_or_lt with e | e
    · have eq : y = x := funext fun i => sub_eq_zero.mp (abs_nonpos_iff.mp (e ▸ h i))
      rw [eq, ← e]
      simp [klSoftmax, div_self (softmaxVec_pos hn x _).ne', gap, slope]
    have p : 0 < 2*r := by positivity
    have b := OneShotQwen35.sharpRange hn x (y-x) (2*r) p (by
      intro i j
      simp only [Pi.sub_apply]
      linarith [(abs_le.mp (h i)).2, (abs_le.mp (h j)).1])
    rw [add_sub_cancel, ← div_div_eq_mul_div] at b
    simpa [gap, slope, p.ne', div_div_eq_mul_div] using b
  · have b := route hn x y v v M 0 hv (by simp)
    rw [zero_add] at b
    exact b.trans (mul_le_mul_of_nonneg_right a.2.2.1 hm)

variable {T m : ℕ} {G : Cells}

/-- Token semantics of the compressed row. The cover proof gives a unique summand. -/
def approxScore (G : Cells) (l D : Cell → ℝ) (x : ℕ → ℝ) (i : ℕ) :=
  ∑ u ∈ G, if i ∈ u then fitted (l u) (D u) (x i) else 0

/-- Evaluate one scalar lane from the summary tree. -/
def totalLane (G : Cells) (l D : Cell → ℝ) (q : RVec d) (k : Stream d) (v : ℕ → ℝ) :=
  ∑ u ∈ G, moment u q k v (l u) (D u)

/-- Positive, jointly normalized, zero-training bridge. -/
def bridge (G : Cells) (l D : Cell → ℝ) (q : RVec d) (k : Stream d) (v : ℕ → ℝ) :=
  totalLane G l D q k v / totalLane G l D q k (fun _ => 1)

/-- Local score enclosures, e.g. the intersection of box and ball projections. -/
def Bounds (G : Cells) (l D : Cell → ℝ) (x : ℕ → ℝ) : Prop :=
  ∀ u ∈ G, ∀ i ∈ u, l u ≤ x i ∧ x i ≤ l u + D u

/-- Combined geometric enclosures supply exactly the inequalities needed by the summary. -/
theorem geometric (q : AdaptiveRetrieval.Vec d) (k : ℕ → AdaptiveRetrieval.Vec d)
    (b : Cell → Box d) (a : Cell → Ball d)
    (ok : ∀ u ∈ G, ∀ i ∈ u, (∀ j, (b u).lo j ≤ k i j) ∧
      (∀ j, k i j ≤ (b u).hi j) ∧ ‖k i - (a u).c‖ ≤ (a u).r) :
    let l := fun u => AdaptiveRetrieval.lower q (b u) (a u)
    Bounds G l (fun u => AdaptiveRetrieval.upper q (b u) (a u) - l u)
      (fun i => dot (fun j => q j) (fun j => k i j)) := by
  intro l u hu i hi
  obtain ⟨p,t,r⟩ := ok u hu i hi
  rw [add_sub_cancel]
  simpa [l, dot, EuclideanSpace.inner_eq_star_dotProduct, dotProduct, mul_comm] using
    enclosed q (k i) (b u) (a u) p t r

/-- Exact token interpretation and certified coupled errors for the actual moment read. -/
theorem certify (c : Cover G (range T) m) (ht : 0 < T) (q : RVec d) (k : Stream d)
    (l D : Cell → ℝ) (v : ℕ → ℝ) (r M : ℝ)
    (b : Bounds G l D (fun i => dot q (k i))) (hr : 0 ≤ r) (hm : 0 ≤ M)
    (h : ∀ u ∈ G, gap (D u) / 2 ≤ r) (hv : ∀ i < T, |v i| ≤ M) :
    let x := fun i : Fin T => dot q (k i)
    let y := fun i : Fin T => approxScore G l D (fun j => dot q (k j)) i
    let Z := totalLane G l D q k (fun _ => 1)
    0 < Z ∧ |log Z - logSumExp x| ≤ r ∧ klSoftmax x y ≤ gap (2*r) ∧
    bridge G l D q k v = readout y (fun i => v i) ∧
    |bridge G l D q k v - readout x (fun i => v i)| ≤ 2 * tanh (r/2) * M := by
  intro x y Z
  let f := approxScore G l D (fun j => dot q (k j))
  have eq (u) (hu : u ∈ G) (i) (hi : i ∈ u) : f i = fitted (l u) (D u) (dot q (k i)) := by
    unfold f approxScore
    rw [sum_eq_single_of_mem u hu, ite_eq_left hi]
    exact fun w hw ne => ite_eq_right fun hw' => ne (c.unique w hw u hu i hw' hi)
  have lane (w : ℕ → ℝ) : totalLane G l D q k w = ∑ i : Fin T, exp (y i) * w i := by
    change _ = ∑ i : Fin T, exp (f i) * w i
    rw [Fin.sum_univ_eq_sum_range (fun i => exp (f i) * w i), ← sumCells c]
    refine sum_congr rfl fun u hu => ?_
    obtain ⟨j,hj⟩ := c.live u hu
    obtain ⟨p,t⟩ := b u hu j hj
    rw [momentEq u q k w _ _ (fun i hi => (b u hu i hi).1) (by linarith)]
    exact sum_congr rfl fun i hi => by rw [eq u hu i hi]
  have ez : Z = ∑ i, exp (y i) := by simpa only [mul_one] using lane (fun _ => 1)
  have er : bridge G l D q k v = readout y (fun i => v i) := by
    unfold bridge readout softmaxVec
    rw [lane, lane]
    simp only [mul_one, sum_div]
    exact sum_congr rfl fun i _ => by rw [smul_eq_mul]; ring
  have a := envelope ht x y (fun i => v i) hr hm (fun i => by
    rw [Real.norm_eq_abs]; exact hv i i.isLt) (by
      intro i
      obtain ⟨u,hu,hi⟩ := c.total i (mem_range.mpr i.isLt)
      change |f i - dot q (k i)| ≤ r
      rw [eq u hu i hi]
      exact (fit (b u hu i hi).1 (b u hu i hi).2).1.trans (h u hu))
  rw [ez, er]
  exact ⟨sum_exp_pos ht y, a.1, a.2.1, rfl, a.2.2⟩

/-- Zero-width cells include any keys aligned to a common projected score per cell. -/
theorem alignedExact (c : Cover G (range T) m) (ht : 0 < T) (q : RVec d) (k : Stream d)
    (l : Cell → ℝ) (v : ℕ → ℝ) (a : ∀ u ∈ G, ∀ i ∈ u, dot q (k i) = l u) :
    bridge G l (fun _ => 0) q k v = readout (fun i : Fin T => dot q (k i)) (fun i => v i) := by
  have h := certify c ht q k l (fun _ => 0) v 0 (∑ i ∈ range T, |v i|)
    (fun u hu i hi => by simp [a u hu i hi]) le_rfl
    (sum_nonneg fun _ _ => abs_nonneg _) (by simp [gap, slope])
    (fun _ hi => single_le_sum (f := fun i => |v i|) (fun _ _ => abs_nonneg _) (mem_range.mpr hi))
  exact sub_eq_zero.mp (abs_nonpos_iff.mp (by simpa using h.2.2.2.2))

/-- A zero-query tree read computes the exact mean even when firstNine closes large cells. -/
theorem pool (t : ℕ) (k v : Stream d) :
    coarse (groups firstNine 0 (t+1)) 0 k v =
      ((t+1 : ℕ) : ℝ)⁻¹ • ∑ i ∈ range (t+1), v i := by
  let G := groups firstNine 0 (t+1)
  have c := EX01.2 (t+1)
  have z : ∑ u ∈ G, massCell 0 k u = ((t+1 : ℕ) : ℝ) := by
    simpa [G, massCell, dot] using sumCells c (fun _ => 1)
  have a (i : ℕ) : alpha (t+1) 0 k i = ((t+1 : ℕ) : ℝ)⁻¹ := by simp [alpha, dot]
  have e : coarse G 0 k v = exactRead (t+1) 0 k v := by
    apply sub_eq_zero.mp
    rw [EX02]
    refine sum_eq_zero fun u hu => sum_eq_zero fun i _ => ?_
    have p : (u.card : ℝ) ≠ 0 := (Nat.cast_pos.mpr (card_pos.mpr (c.live u hu))).ne'
    change (massCell 0 k u / (∑ w ∈ G, massCell 0 k w) / u.card - alpha (t+1) 0 k i) • v i = 0
    rw [z, a]
    simp [massCell, dot, div_right_comm (u.card : ℝ), p]
  rw [e, exactRead, smul_sum]
  exact sum_congr rfl fun i _ => by rw [a]

/-- Two lanes per summary, numerator and mass. -/
def packetSpec (n : ℕ) : HubSpec :=
  ⟨1,2,n+2,1,[.readKV .dyadic],[],false,n+2,[],0,1,true⟩

/-- Each context symbol indexes one precomputed cell packet. -/
def packetModel (n : ℕ) (v : Stream 2) : HubModel (packetSpec n) :=
  ⟨⟨Matrix.of fun i => v i, ![.readKV ⟨true,0,1,1,1⟩],
    Matrix.of fun i j => if i.val = j.val then 1 else 0, 0, 1, true⟩, rfl,
    by simp [ready, packetSpec, nr, nt, tally, ranksOK]⟩

/-- Read the two pooled lanes after removing the residual skip. -/
def lanes (n : ℕ) (v : Stream 2) : RVec 2 :=
  let c : Context (n+2) := fun i => ⟨i % (n+2), Nat.mod_lt _ (by omega)⟩
  let s := (packetModel n v).net
  evalHidden s c 1 n - evalHidden s c 0 n

/-- The executable tree really reduces the supplied packet stream. -/
theorem packetMean (n : ℕ) (v : Stream 2) :
    lanes n v = ((n+1 : ℕ) : ℝ)⁻¹ • ∑ i ∈ range (n+1), v i := by
  let s : Stream 2 := fun i => v (i % (n+2))
  change s n + readMap ⟨true,0,1,1,1⟩ s n (s n) - s n = _
  have e (i : ℕ) : (if i = n then s n else s i) = s i := by
    split <;> simp_all
  rw [add_comm, add_sub_cancel_right]
  have o (x : RVec 2) : lin (1 : Rect 2 2) x = x := Matrix.one_mulVec x
  have z (x : RVec 2) : lin (0 : Rect 2 2) x = 0 := Matrix.zero_mulVec x
  simp only [readMap, e, o, z, ite_true, pool]
  congr 1
  exact sum_congr rfl fun i hi => by simp [s, Nat.mod_eq_of_lt (show i < n+2 by
    have := mem_range.mp hi; omega)]

/-- Encode cells in any bijective order for the executable reduction. -/
def packets (e : Fin (n+1) ≃ ↥G) (l D : Cell → ℝ) (q : RVec d) (k : Stream d)
    (v : ℕ → ℝ) : Stream 2 := fun i =>
  let u := (e ⟨i % (n+1), Nat.mod_lt _ (by omega)⟩).val
  ![moment u q k v (l u) (D u), moment u q k (fun _ => 1) (l u) (D u)]

/-- The ratio of the two actual HubModel lanes implements the compressed bridge. -/
theorem execute (e : Fin (n+1) ≃ ↥G) (l D : Cell → ℝ) (q : RVec d) (k : Stream d)
    (v : ℕ → ℝ) :
    let z := lanes n (packets e l D q k v)
    z 0 / z 1 = bridge G l D q k v := by
  intro z
  have s (f : Cell → ℝ) :
      ∑ i ∈ range (n+1), f (e ⟨i % (n+1), Nat.mod_lt _ (by omega)⟩) = ∑ u ∈ G, f u := by
    rw [← Fin.sum_univ_eq_sum_range, ← sum_finset_coe f G]
    exact Fintype.sum_equiv e _ _ fun i => by simp [Nat.mod_eq_of_lt i.isLt]
  unfold z
  rw [packetMean]
  simp only [Pi.smul_apply, smul_eq_mul, Finset.sum_apply, packets, Matrix.cons_val_zero,
    Matrix.cons_val_one]
  rw [mul_div_mul_left _ _ (by positivity), s (fun u => moment u q k v (l u) (D u)),
    s (fun u => moment u q k (fun _ => 1) (l u) (D u))]
  rfl

/-- A single aligned cell, versus a genuine rank-one write with arbitrarily mis-scaled query. -/
theorem blowup (a : ℝ) (ha : a ≠ 1) :
    let z := lanes 0 (fun _ => ![1,1])
    let D := { tinyD with query := scalar a }
    let x : RVec 1 := fun _ => 1
    z 0 / z 1 = exactRead 1 x (fun _ => 0) (fun _ => x) 0 ∧
      |deltaMap D (fun _ => x) 0 x x 0 - z 0 / z 1| = |a - 1| ∧ 0 < |a - 1| := by
  have h := abs_pos.mpr (sub_ne_zero.mpr ha)
  intro z D x
  unfold z
  rw [packetMean]
  norm_num [D, x, exactRead, alpha, dot, deltaMap, prior, write, tinyD, deltaStep,
    matVec, scalar, lin, Matrix.mul_apply, Matrix.mulVec, dotProduct, Fin.sum_univ_one, List.finRange, h]

/-- For realizable students, the propagated floor above budget rules out any timing receipt. -/
theorem reject {H : HubSpec} (req : EvalRequest H.d H.vocab H.ops.length n)
    (o : HardwareOracle req) (s : HubModel H) (a : Aligned req.policy H)
    (t : LatencyEvidence req o H (.executable rfl rfl rfl s))
    (h : req.policy.klCeiling < ExecutableHub.lower req.teacher s.net (req.policy.seqLen-1) req.data) :
    ¬ Eligible req o (certifiedCandidate req o H rfl rfl rfl s a t) := by
  intro hE
  have b := (EX08 req.policy req.hardware req.teacher s req.data hE.1 a).2.2.2.1
  have u := (DL11 req o hE.1 _ hE).2.2.2.1 rfl rfl rfl s a rfl
  exact h.not_ge (b.trans u)

/-- One compressed scalar channel per injection, with a certified partition. -/
structure Row (d T : ℕ) where
  /-- Number of live cells. -/
  count : ℕ
  /-- Current frontier. -/
  cells : Cells
  /-- Exact ownership. -/
  cover : Cover cells (range T) count
  /-- Scaled query. -/
  q : RVec d
  /-- Rotated keys. -/
  k : Stream d
  /-- Value component. -/
  v : ℕ → ℝ
  /-- Lower score endpoint. -/
  lo : Cell → ℝ
  /-- Score span. -/
  width : Cell → ℝ
  /-- Enclosure proof. -/
  sound : Bounds cells lo width (fun i => dot q (k i))

/-- Initial dyadic frontier, before opening any page. -/
def start (q : RVec d) (k : Stream d) (v : ℕ → ℝ) (l D : Cell → ℝ)
    (b : Bounds (wholeGroups 0 T) l D (fun i => dot q (k i))) : Row d T :=
  ⟨wholeCost T, wholeGroups 0 T, by simpa using wholeGroups_cover 0 T, q, k, v, l, D, b⟩

/-- Refine a cell without dropping or duplicating a token. -/
def refineRow (a : Row d T) {u : Cell} (hu : u ∈ a.cells) (c : Cover G u m)
    (l D : Cell → ℝ) (b : Bounds (replaceCell a.cells u G) l D (fun i => dot a.q (a.k i))) :
    Row d T :=
  ⟨_, _, refineCover a.cover hu c, a.q, a.k, a.v, l, D, b⟩

/-- Signed local discrepancy injected before suffix propagation. -/
def drift (a : Row d T) :=
  bridge a.cells a.lo a.width a.q a.k a.v -
    readout (fun i : Fin T => dot a.q (a.k i)) (fun i => a.v i)

/-- Propagation with a separate term for history change and nonlinear remainder. -/
def pathError (J : ℕ → EndH d) (f r : Stream d) : Stream d
  | 0 => 0
  | j+1 => J j (pathError J f r j) + f j + r j

/-- Hidden-width transport with signed cross-layer covariance and matched terminal readout. -/
def Transport (H : HubSpec) : Prop :=
  ∀ (p : DeploymentPolicy) (h : HardwareProfile), Valid p h →
  ∀ (a : ℕ → Row H.d p.seqLen) (J : ℕ → EndH H.d) (dir rem : Stream H.d)
    (W : RVec H.d →+ RVec H.vocab) (z : RVec H.vocab) (ε M : ℝ),
    0 ≤ ε → 0 ≤ M → (∀ j i, i < p.seqLen → |(a j).v i| ≤ M) →
    (∀ j u, u ∈ (a j).cells → gap ((a j).width u)/2 ≤ ε) →
    let L := H.ops.length
    let f := fun j => drift (a j) • dir j
    let e := pathError J f rem
    let u := W (e L)
    let P := fun j => chain J (L-j) j
    let g := gram z (sources L P e f rem W)
    (∀ j, |drift (a j)| ≤ 2 * tanh (ε/2) * M) ∧
    ZeroBackprop.softmaxVar z u = g ∧
    OneShotQwen35.phi (-radius u) * g ≤ klSoftmax z (z+u) ∧
    klSoftmax z (z+u) ≤ OneShotQwen35.phi (radius u) * g

/-- Derive the Gram sandwich from masterHub on a singleton sample for any ready schedule. -/
theorem transport (H : HubSpec) (ok : ready H = true) : Transport H := by
  intro p h vh a J dir rem W z ε M he hm hv hw L f e u P g
  have hp (j : ℕ) (hj : j < L) (x) : P j x = P (j+1) (J j x) := by
    unfold P
    rw [show L-j = (L-(j+1))+1 by omega, chain]
    rfl
  have hi (x) : P L x = x := by simp [P, chain]
  have m₀ := masterHub (m := 0) H (deriveMeter H p h) (p.seqLen-1) p.batchSize
    (fun _ => 0) (fun _ => 0) ok vh.batch (fun _ _ => le_rfl) (fun _ _ => le_rfl)
    (fun _ _ => zero_le_one) (fun _ => J) (fun _ => P) (fun _ => e) (fun _ => f)
    (fun _ => rem) W (Matrix.of fun _ => z) (fun _ => 1) (fun _ => radius u)
    (fun _ => √(ZeroBackprop.softmaxVar z 0)) (fun _ => 0)
    (fun _ _ _ => rfl) (fun _ => hp) (fun _ => hi) (fun _ => zero_le_one)
    (fun _ => (EX07 u).1) (fun _ => by rw [add_zero]; exact (EX07 u).2) (fun _ => le_rfl)
  have eq : ZeroBackprop.softmaxVar z u = g := m₀.2.1 0
  refine ⟨fun j => ?_, eq, ?_⟩
  · exact (certify (a j).cover vh.len _ _ _ _ _ ε M (a j).sound he hm (hw j) (hv j)).2.2.2.2
  · rw [← eq]
    have lo := m₀.2.2.1
    have up := (m₀.2.2.2.trans (min_le_left _ _))
    have ev (i : Fin (0+1)) : (Matrix.of fun _ : Fin (0+1) => z) i = z := rfl
    simp [ev] at lo up
    exact ⟨lo, up.1⟩

/-- FP32 cross moment, key and value sums, box, ball and one count word. -/
def nodeBytes (d : ℕ) := 4 * (d*d + 5*d + 2)

/-- Canonical schedule order. -/
def family := [hubQwen3508B, hubQwen354B, hubQwen2505B, hubNemoChonk95B,
  hubDeepSeekV41, hubQwen38Flash180B, v80ParetoHubCanonical]

/-- Structural read counts, bank counts and native Net obstruction, by kernel reduction. -/
theorem accounting :
    family.map (fun H => (nt H, H.banks)) =
      [(6,6),(8,8),(24,24),(8,8),(40,4),(12,12),(12,12)] ∧
    family.all (fun H => decide (H.rails ≠ 1 ∨ H.tied ≠ false)) = true := by decide

/-- Incremental prefill debit under a declared per-unit arithmetic price, charging one tree write. -/
def debit (H : HubSpec) (p : DeploymentPolicy) (B b : ℕ) :=
  let t := p.seqLen
  (p.batchSize * nt H * p.groupPrice * totalUnits t B b p.buildCharge,
   p.batchSize * byteCount (depth t) (t/16) H.banks (nodeBytes H.d))

/-- Derived base ledger and incremental adaptive retrieval costs, separately charged. -/
def Certified (H : HubSpec) : Prop :=
  Transport H ∧
  (∀ p h, Valid p h → ResourceBounds H (deriveMeter H p h) (p.seqLen-1) p.batchSize
    (fun _ => 0) (fun _ => 0) ∧ Balances H p h ∧
    ∀ B b, let a := debit H p B b
           let t := floorNs h a.1 a.2
           10^11 * a.1 ≤ t * (h.peakFlopsPerSec * h.computeEffPct) ∧
           10^11 * a.2 ≤ t * (h.hbmBytesPerSec * h.bwEffPct)) ∧
  (∀ t, byteCount (depth t) (t/16) H.banks (nodeBytes H.d) ≤
    2 * (t/16) * H.banks * nodeBytes H.d) ∧
  ∀ B b k : ℕ, 1 ≤ b →
    (fun t : ℕ => (nt H : ℝ) * totalUnits t B b k) =o[atTop] (fun t => (t : ℝ) * t)

/-- Seven architecture-level transports, with the exact boundary of native execution. -/
theorem sevenBridge : ∀ H ∈ family, Certified H ∧ IsEmpty (HubModel H) := by
  intro H mem
  have ok := List.all_eq_true.mp readyLedger H mem
  refine ⟨⟨transport H ok, ?_,
    fun _ => bytesBound _ _ _ _, fun B b k hb => ?_⟩, ?_⟩
  · intro p h v
    obtain ⟨r,a⟩ := DL04 H p h v ok
    exact ⟨r, a, fun _ _ => (DL03 p h v _ _ _).mp le_rfl⟩
  · have h : (fun _t : ℕ => (B : ℝ)) =o[atTop] (fun t => (t : ℝ)) :=
      (isLittleO_const_id_atTop (B : ℝ)).natCast_atTop
    exact (eventuallyFaster (fun _ => B) b k hb h).1.const_mul_left _
  · constructor
    intro s
    have h := of_decide_eq_true (List.all_eq_true.mp accounting.2 H mem)
    exact h.elim (fun a => a (congrArg HubSpec.rails s.shape).symm)
      (fun a => a (congrArg HubSpec.tied s.shape).symm)

end
end Chord.V80.DenseAttentionBridge
