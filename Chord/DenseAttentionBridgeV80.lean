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
  intro f; rw [sum_fiberwise, sum_fiberwise, sum_softmaxVec_eq_one hn]; refine ⟨rfl, rfl, (norm_sum_le _ _).trans ?_⟩
  calc
    _ ≤ ∑ i, softmaxVec x i * M := by
      refine sum_le_sum fun i _ => ?_; rw [norm_smul, Real.norm_of_nonneg (softmaxVec_pos hn x i).le]
      exact mul_le_mul_of_nonneg_left (h i) (softmaxVec_pos hn x i).le
    _ = M := by rw [← sum_mul, sum_softmaxVec_eq_one hn, one_mul]
/-- Mixture with the complement held fixed. -/
def mix (m : ℝ) (a b : E) := m • a + (1 - m) • b
/-- Coupled error and its aligned-vector sharp triangle bound. -/
theorem coupled (m r : ℝ) (a b c : E) :
    mix r c b - mix m a b = r • (c - a) + (r - m) • (a - b) ∧
    ‖mix r c b - mix m a b‖ ≤ |r| * ‖c - a‖ + |r - m| * ‖a - b‖ := by
  have e : mix r c b - mix m a b = r • (c - a) + (r - m) • (a - b) := by
    simp only [mix, sub_smul, smul_sub, one_smul]; abel
  refine ⟨e, ?_⟩; rw [e]
  simpa only [norm_smul, Real.norm_eq_abs] using norm_add_le (r • (c - a)) ((r - m) • (a - b))
/-- Binary terminal KL comparison for a reduced channel mass and gain g relative to the complement. -/
theorem reversal {Z z B g : ℝ} (hz : 0 < z) (hlt : z < Z) (hb : 0 < B) (hg : 0 < g) :
    let r := z / (B + z)
    let m := Z / (B + Z)
    let k := fun u => klSoftmax (0 : RVec 2) (noise (u * g - m))
    (k r < k m ↔ 2 * m < (r + m) * g) ∧ (k m < k r ↔ (r + m) * g < 2 * m) := by
  intro r m k; have hr : r < m := (div_lt_div_iff₀ (by positivity) (by linarith)).mpr (by nlinarith)
  have e (u : ℝ) : k u = K |u * g - m| := by simp only [k, noise, FT01, K, cosh_abs]
  have h : r * g - m < m * g - m := (by nlinarith); rw [e, e]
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
  have h₁ := h 1 (by simp); have h₂ := h 2 (by simp); have h₃ := h 3 (by simp)
  simp only [tilt, Real.exp_nat_mul, Real.exp_log (by norm_num : (0:ℝ) < 3), abs_lt] at h₁ h₂ h₃; norm_num at h₁ h₂ h₃
  linarith
/-- A query twin has identical wake probability on both contexts. F and D include their priors. -/
theorem twins {Q : Type} (gate : Q → ℝ) (q : Q) {F D b : ℝ}
    (hf : 0 < F) (hl : 0 ≤ gate q) (hu : gate q ≤ b) (hb : b < 1) :
    min F D ≤ (1 - gate q) * F + gate q * D ∧
    0 < (1 - b) * F ∧ (1 - b) * F ≤ (1 - gate q) * F := by
  refine ⟨?_, mul_pos (by linarith) hf, by nlinarith⟩; rcases le_total F D with h | h
  · rw [min_eq_left h]
    nlinarith
  · rw [min_eq_right h]
    nlinarith [mul_nonneg (sub_nonneg.mpr (hu.trans hb.le)) (sub_nonneg.mpr h)]
/-- Conditional firing importance converts a missed-trigger fraction into expected KL. -/
theorem firing {p k g b : ℝ} (hp : 0 < p) (hk : 0 < k) (hg : 1 < g) (hb : b < 1) :
    let f := p * (g*k)
    let d₀ := (1-p) * k
    f + d₀ = k * (1 + p*(g-1)) ∧ (1-b) * p * k < (1-b) * f := by
  refine ⟨by ring, ?_⟩; have h := mul_lt_mul_of_pos_left hg (mul_pos (mul_pos (sub_pos.mpr hb) hp) hk); linarith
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
    rw [he, sum_empty] at h; exact (mul_pos ht hl).not_ge h
  by_contra! hn
  have e : ∑ i ∈ P, exp (inner ℝ q (k i)) < ∑ _i ∈ P, τ * L / 8 := by
    apply sum_lt_sum_of_nonempty ne; intro i hi; obtain ⟨u,v,w⟩ := hc i hi
    linarith [hn i hi, exp_le_exp.mpr (enclosed q (k i) (b i) (a i) u v w).2]
  rw [sum_const, nsmul_eq_mul] at e; have h8 : (P.card : ℝ) ≤ 8 := by exact_mod_cast hp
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
  obtain ⟨_, _, _, he, hk⟩ := a; have e := (logit_oscillation_ce_tv_kl_cert (by decide : 0 < 2) z (z + u)).2.2.2.2.2.1
  simp only [Pi.add_apply, add_sub_cancel_left] at e
  change klSoftmax z (z + u) ≤ (OneShotQwen25Dense.osc (by decide) u)^2 / 8 at e; rw [he, hk] at e
  simpa only [gap, slope, ite_eq_right h.ne'] using e
/-- Uniform minimax log error over all positive affine weights on [0,D]. -/
theorem minimax (D : ℝ) (hd : 0 < D) :
    let s := slope D
    let e := gap D
    (∀ t : ℝ, 0 ≤ t → t ≤ D → |log (1 + s*t) - e/2 - t| ≤ e/2) ∧
    ∀ a b r : ℝ, (∀ t : ℝ, 0 ≤ t → t ≤ D → 0 < a + b*t ∧
      |log (a+b*t) - t| ≤ r) → e/2 ≤ r := by
  simp only [gap, slope, ite_eq_right hd.ne']; set s := (exp D - 1) / D
  have hs : 1 ≤ s := (le_div_iff₀ hd).mpr (by linarith [add_one_le_exp D]); have sp : 0 < s := zero_lt_one.trans_le hs
  have hD : s * D = exp D - 1 := div_mul_cancel₀ _ hd.ne'
  constructor
  · intro t ht h
    have hp : 0 < 1 + s*t := (by positivity); have hc := convexOn_exp.2 (Set.mem_univ (0 : ℝ)) (Set.mem_univ D)
      (sub_nonneg.mpr ((div_le_one hd).mpr h)) (div_nonneg ht hd.le) (sub_add_cancel 1 (t / D))
    simp only [smul_eq_mul, mul_zero, zero_add, div_mul_cancel₀ _ hd.ne', exp_zero] at hc
    have l : t ≤ log (1+s*t) := (le_log_iff_exp_le hp).mpr (hc.trans_eq (by unfold s; ring))
    have w := log_le_sub_one_of_pos (div_pos hp sp); rw [log_div hp.ne' sp.ne', add_div, mul_div_cancel_left₀ _ sp.ne'] at w
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  · intro a b r ok
    let z := 1 - 1 / s
    have hz : 0 ≤ z := sub_nonneg.mpr ((div_le_one sp).mpr hs)
    have hu : z ≤ D := by
      have w := add_one_le_exp (-D); rw [exp_neg, ← one_div] at w; have ws := (le_div_iff₀ (exp_pos D)).mp w; unfold z
      rw [sub_le_comm, le_div_iff₀ sp]; apply le_of_mul_le_mul_right _ hd; rw [mul_assoc, hD]
      nlinarith
    have low (t : ℝ) (ht : 0 ≤ t) (h : t ≤ D) : exp (-r)*exp t ≤ a+b*t := by
      rw [← exp_add]; exact (le_log_iff_exp_le (ok t ht h).1).mp (by linarith [(abs_le.mp (ok t ht h).2).1])
    have c := low 0 le_rfl hd.le; simp only [exp_zero, mul_one, mul_zero, add_zero] at c; have d' := low D hd.le le_rfl
    have w : exp (-r)*s ≤ a+b*z := by
      apply le_of_mul_le_mul_right _ hd; have e := add_le_add (mul_le_mul_of_nonneg_right c (sub_nonneg.mpr hu))
        (mul_le_mul_of_nonneg_right d' hz)
      have he : s * z = s - 1 := by
        unfold z; rw [mul_sub, mul_one, mul_div_cancel₀ _ sp.ne']
      rw [mul_assoc, hD]
      rw [show exp D = s * D + 1 by linarith] at e ⊢
      linarith [congrArg (fun x : ℝ => exp (-r) * D * x) he]
    have hl := log_le_log (mul_pos (exp_pos _) sp) w; rw [log_mul (exp_pos _).ne' sp.ne', log_exp] at hl
    have hh := (abs_le.mp (ok z hz hu).2).2; unfold z at hh; linarith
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
      unfold fitted; ring
  · unfold fitted
    rw [add_sub_add_right_eq_sub]; ring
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
    simp only [dot, mul_sum, sum_mul, mul_assoc]; rw [sum_comm]
  rw [moment, e, mul_sum, mul_sum, ← sum_add_distrib, mul_sum]; refine sum_congr rfl fun i hi => ?_
  rw [fitted, exp_add, exp_log (by have := sub_nonneg.mpr (h i hi); positivity)]; ring
/-- Routing plus carried-value drift, applicable successively at two pointer hops. -/
theorem route (hn : 0 < n) (x y : RVec n) (v w : Fin n → E) (M e : ℝ)
    (hv : ∀ i, ‖v i‖ ≤ M) (hw : ∀ i, ‖w i - v i‖ ≤ e) :
    ‖readout y w - readout x v‖ ≤ e + (∑ i, |softmaxVec y i - softmaxVec x i|) * M := by
  unfold readout; rw [← sum_sub_distrib]; refine (norm_sum_le _ _).trans ?_
  calc
    _ ≤ ∑ i, (softmaxVec y i * e + |softmaxVec y i - softmaxVec x i| * M) := by
      refine sum_le_sum fun i _ => ?_; have h := (softmaxVec_pos hn y i).le
      rw [show softmaxVec y i • w i - softmaxVec x i • v i =
          softmaxVec y i • (w i - v i) + (softmaxVec y i - softmaxVec x i) • v i by
        rw [smul_sub, sub_smul]; abel]
      refine (norm_add_le _ _).trans ?_; rw [norm_smul, norm_smul, Real.norm_of_nonneg h, Real.norm_eq_abs]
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
  have a := output_logit_ce_and_softmax_tv_cert hn x y hr h; refine ⟨a.1, ?_, ?_⟩
  · rcases hr.eq_or_lt with e | e
    · have eq : y = x := funext fun i => sub_eq_zero.mp (abs_nonpos_iff.mp (e ▸ h i))
      rw [eq, ← e]; simp [klSoftmax, div_self (softmaxVec_pos hn x _).ne', gap, slope]
    have p : 0 < 2*r := by positivity
    have b := OneShotQwen35.sharpRange hn x (y-x) (2*r) p (by
      intro i j; simp only [Pi.sub_apply]
      linarith [(abs_le.mp (h i)).2, (abs_le.mp (h j)).1])
    rw [add_sub_cancel, ← div_div_eq_mul_div] at b
    simpa [gap, slope, p.ne', div_div_eq_mul_div] using b
  · have b := route hn x y v v M 0 hv (by simp)
    rw [zero_add] at b; exact b.trans (mul_le_mul_of_nonneg_right a.2.2.1 hm)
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
  intro l u hu i hi; obtain ⟨p,t,r⟩ := ok u hu i hi; rw [add_sub_cancel]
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
    unfold f approxScore; rw [sum_eq_single_of_mem u hu, ite_eq_left hi]
    exact fun w hw ne => ite_eq_right fun hw' => ne (c.unique w hw u hu i hw' hi)
  have lane (w : ℕ → ℝ) : totalLane G l D q k w = ∑ i : Fin T, exp (y i) * w i := by
    change _ = ∑ i : Fin T, exp (f i) * w i; rw [Fin.sum_univ_eq_sum_range (fun i => exp (f i) * w i), ← sumCells c]
    refine sum_congr rfl fun u hu => ?_; obtain ⟨j,hj⟩ := c.live u hu; obtain ⟨p,t⟩ := b u hu j hj
    rw [momentEq u q k w _ _ (fun i hi => (b u hu i hi).1) (by linarith)]
    exact sum_congr rfl fun i hi => by rw [eq u hu i hi]
  have ez : Z = ∑ i, exp (y i) := by simpa only [mul_one] using lane (fun _ => 1)
  have er : bridge G l D q k v = readout y (fun i => v i) := by
    unfold bridge readout softmaxVec; rw [lane, lane]; simp only [mul_one, sum_div]
    exact sum_congr rfl fun i _ => by rw [smul_eq_mul]; ring
  have a := envelope ht x y (fun i => v i) hr hm (fun i => by
    rw [Real.norm_eq_abs]; exact hv i i.isLt) (by
      intro i; obtain ⟨u,hu,hi⟩ := c.total i (mem_range.mpr i.isLt); change |f i - dot q (k i)| ≤ r; rw [eq u hu i hi]
      exact (fit (b u hu i hi).1 (b u hu i hi).2).1.trans (h u hu))
  rw [ez, er]; exact ⟨sum_exp_pos ht y, a.1, a.2.1, rfl, a.2.2⟩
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
    apply sub_eq_zero.mp; rw [EX02]; refine sum_eq_zero fun u hu => sum_eq_zero fun i _ => ?_
    have p : (u.card : ℝ) ≠ 0 := (Nat.cast_pos.mpr (card_pos.mpr (c.live u hu))).ne'
    change (massCell 0 k u / (∑ w ∈ G, massCell 0 k w) / u.card - alpha (t+1) 0 k i) • v i = 0; rw [z, a]
    simp [massCell, dot, div_right_comm (u.card : ℝ), p]
  rw [e, exactRead, smul_sum]; exact sum_congr rfl fun i _ => by rw [a]
/-- Two lanes per summary, numerator and mass. -/
def packetSpec (n : ℕ) : HubSpec :=
  ⟨1,2,n+2,1,[.readKV .dyadic],[],false,n+2,[],0,1,true⟩
/-- Each context symbol indexes one precomputed cell packet. -/
def packetModel (n : ℕ) (v : Stream 2) : HubModel (packetSpec n) :=
  ⟨directNet 1 (Matrix.of fun i => v i) ![.readKV 0 ⟨.dyadic,0,1⟩]
    (Matrix.of fun i j => if i.val = j.val then 1 else 0) 0 1 true, rfl,
    by simp [ready, packetSpec, nr, nt, tally, ranksOK], rfl⟩
/-- Read the two pooled lanes after removing the residual skip. -/
def lanes (n : ℕ) (v : Stream 2) : RVec 2 :=
  let c : Context (n+2) := fun i => ⟨i % (n+2), Nat.mod_lt _ (by omega)⟩
  let s := (packetModel n v).net
  evalHidden s c 1 n - evalHidden s c 0 n
/-- The executable tree really reduces the supplied packet stream. -/
theorem packetMean (n : ℕ) (v : Stream 2) :
    lanes n v = ((n+1 : ℕ) : ℝ)⁻¹ • ∑ i ∈ range (n+1), v i := by
  let s : Stream 2 := fun i => v (i % (n+2))
  let y := fun i => lin (1 : Rect 2 2) (s i)
  change s n + readMap ⟨.dyadic,0,1⟩ (y,y) n (s n) - s n = _; rw [add_comm, add_sub_cancel_right]
  have o (x : RVec 2) : lin (1 : Rect 2 2) x = x := Matrix.one_mulVec x
  have z (x : RVec 2) : lin (0 : Rect 2 2) x = 0 := Matrix.zero_mulVec x; simp only [readMap, y, o, z, pool]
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
  unfold z; rw [packetMean]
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
  have h := abs_pos.mpr (sub_ne_zero.mpr ha); intro z D x; unfold z; rw [packetMean]
  norm_num [D, x, exactRead, alpha, dot, deltaMap, prior, write, tinyD, deltaStep,
    matVec, scalar, lin, Matrix.mul_apply, Matrix.mulVec, dotProduct, Fin.sum_univ_one, List.finRange, h]
/-- For realizable students, the propagated floor above budget rules out any timing receipt. -/
theorem reject {H : HubSpec} (req : EvalRequest H.d H.vocab H.ops.length n)
    (o : HardwareOracle req) (s : HubModel H) (a : Aligned req.policy H)
    (t : LatencyEvidence req o H (.executable rfl rfl rfl s))
    (h : req.policy.klCeiling < ExecutableHub.lower req.teacher s.net (req.policy.seqLen-1) req.data) :
    ¬ Eligible req o (certifiedCandidate req o H rfl rfl rfl s a t) := by
  intro hE
  have b := (EX08 req.policy req.hardware req.teacher s req.data hE.1 a
    (fun _ => 0) (fun _ => 0) (fun _ _ => le_rfl) (fun _ _ => le_rfl)
    (fun _ _ => zero_le_one) (fun _ _ _ => rfl)).2.2.2.1
  have u := (DL11 req o hE.1 _ hE).2.2.2.1 rfl rfl rfl s a rfl; exact h.not_ge (b.trans u)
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
    unfold P; rw [show L-j = (L-(j+1))+1 by omega, chain]; rfl
  have hi (x) : P L x = x := (by simp [P, chain]); have m₀ := masterHub (m := 0) H (deriveMeter H p h) (p.seqLen-1) p.batchSize
    (fun _ => 0) (fun _ => 0) ok vh.batch (fun _ _ => le_rfl) (fun _ _ => le_rfl)
    (fun _ _ => zero_le_one) (fun _ => J) (fun _ => P) (fun _ => e) (fun _ => f)
    (fun _ => rem) W (Matrix.of fun _ => z) (fun _ => 1) (fun _ => radius u)
    (fun _ => √(ZeroBackprop.softmaxVar z 0)) (fun _ => 0)
    (fun _ _ _ => rfl) (fun _ => hp) (fun _ => hi) (fun _ => zero_le_one)
    (fun _ => (EX07 u).1) (fun _ => by rw [add_zero]; exact (EX07 u).2) (fun _ => le_rfl)
  have eq : ZeroBackprop.softmaxVar z u = g := m₀.2.1 0; refine ⟨fun j => ?_, eq, ?_⟩
  · exact (certify (a j).cover vh.len _ _ _ _ _ ε M (a j).sound he hm (hw j) (hv j)).2.2.2.2
  · rw [← eq]
    have lo := m₀.2.2.1; have up := (m₀.2.2.2.trans (min_le_left _ _))
    have ev (i : Fin (0+1)) : (Matrix.of fun _ : Fin (0+1) => z) i = z := rfl; simp [ev] at lo up; exact ⟨lo, up.1⟩
/-- FP32 cross moment, key and value sums, box, ball and one count word. -/
def nodeBytes (d : ℕ) := 4 * (d*d + 5*d + 2)
/-- Canonical schedule order. -/
def family := [hubQwen3508B, hubQwen354B, hubQwen2505B, hubNemoChonk95B,
  hubDeepSeekV41, hubQwen38Flash180B, v80ParetoHubCanonical]
/-- Structural read counts, bank counts and readiness, by kernel reduction. -/
theorem accounting :
    family.map (fun H => (nt H, H.banks)) =
      [(6,6),(8,8),(24,24),(8,8),(40,4),(12,12),(12,12)] ∧
    family.all ready = true := by decide
/-- Incremental prefill debit under a declared per-unit arithmetic price, charging one tree write. -/
def debit (H : HubSpec) (p : DeploymentPolicy) (B b : ℕ) :=
  let t := p.seqLen
  (p.batchSize * nt H * p.groupPrice * totalUnits t B b p.buildCharge,
   p.batchSize * byteCount (depth t) (t/16) H.banks (nodeBytes H.d))
/-- Derived base ledger and incremental adaptive retrieval costs, separately charged,
with mode-consistent speculative emission bounds. -/
def Certified (H : HubSpec) : Prop :=
  Transport H ∧
  (∀ p h, Valid p h →
    (∀ b acc : ℕ → ℝ, (∀ i < H.draft, 0 ≤ b i) → (∀ i < H.draft, b i ≤ acc i) →
      (∀ i < H.draft, acc i ≤ 1) → (p.enableDraft = false → ∀ i < H.draft, acc i = 0) →
      ResourceBounds H (deriveMeter H p h) (p.seqLen-1) p.batchSize acc b) ∧
    Balances H p h ∧
    ∀ B b, let a := debit H p B b
           let t := floorNs h a.1 a.2
           10^11 * a.1 ≤ t * (h.peakFlopsPerSec * h.computeEffPct) ∧
           10^11 * a.2 ≤ t * (h.hbmBytesPerSec * h.bwEffPct)) ∧
  (∀ t, byteCount (depth t) (t/16) H.banks (nodeBytes H.d) ≤
    2 * (t/16) * H.banks * nodeBytes H.d) ∧
  ∀ B b k : ℕ, 1 ≤ b →
    (fun t : ℕ => (nt H : ℝ) * totalUnits t B b k) =o[atTop] (fun t => (t : ℝ) * t)
/-- Seven architecture-level transports, each with an executable model. -/
theorem sevenBridge : ∀ H ∈ family, Certified H ∧ Nonempty (HubModel H) := by
  intro H mem; have ok := List.all_eq_true.mp readyLedger H mem
  refine ⟨⟨transport H ok, ?_,
    fun _ => bytesBound _ _ _ _, fun B b k hb => ?_⟩, readyRealizable H ok⟩
  · intro p h v
    refine ⟨fun b acc hb hl hu hm => (DL04 H p h v ok b acc hb hl hu hm).1,
      (DL04 H p h v ok (fun _ => 0) (fun _ => 0) (fun _ _ => le_rfl) (fun _ _ => le_rfl)
        (fun _ _ => zero_le_one) (fun _ _ _ => rfl)).2,
      fun _ _ => (DL03 p h v _ _ _).mp le_rfl⟩
  · have h : (fun _t : ℕ => (B : ℝ)) =o[atTop] (fun t => (t : ℝ)) :=
      (isLittleO_const_id_atTop (B : ℝ)).natCast_atTop
    exact (eventuallyFaster (fun _ => B) b k hb h).1.const_mul_left _
variable {H : HubSpec}
private def exchanged (ok : ready H = true) (hh : 1 < H.head) :
    Lexicon H.d H.vocab H.head H.tails :=
  let E := (canonicalModel H ok).net.embed
  { E with rows := Matrix.of fun i => E.rows (Equiv.swap ⟨0,Nat.zero_lt_of_lt hh⟩ ⟨1,hh⟩ i) }
/-- Exchange the first two exact rows in both directions, respecting vocabulary tying. -/
def exchangeModel (ok : ready H = true) (hh : 1 < H.head) : HubModel H :=
  let T := canonicalModel H ok
  let E := exchanged ok hh
  ⟨{ T.net with embed := E, headLex := fun _ => E }, T.shape, ok, T.bankRouting⟩
private theorem rowExchange (ok : ready H = true) (hh : 1 < H.head)
    (i j : Fin H.vocab) (a : i.val = 0) (b : j.val = 1) :
    let T := (canonicalModel H ok).net
    let S := (exchangeModel ok hh).net
    S.embed.mat i = T.embed.mat j ∧ S.embed.mat j = T.embed.mat i := by
  intro T S
  have row (E : Lexicon H.d H.vocab H.head H.tails) (k : Fin H.vocab) (hk : k.val < H.head) :
      E.mat k = E.rows ⟨k.val,hk⟩ := by
    funext l
    simp only [Lexicon.mat, Matrix.of_apply, dite_eq_left hk]
    split <;> rfl
  have ha : i.val < H.head := (by omega); have hb : j.val < H.head := by omega
  change (exchanged ok hh).mat i = _ ∧ (exchanged ok hh).mat j = _
  have e (k : Fin H.vocab) (h : k.val < H.head) :
      (exchanged ok hh).mat k =
      T.embed.rows (Equiv.swap (⟨i.val,ha⟩ : Fin H.head) ⟨j.val,hb⟩ ⟨k.val,h⟩) := by
    rw [row _ _ h,show (⟨i.val,ha⟩ : Fin H.head) = ⟨0,by omega⟩ from Fin.ext a,
      show (⟨j.val,hb⟩ : Fin H.head) = ⟨1,hh⟩ from Fin.ext b]
    rfl
  rw [e i ha,e j hb,Equiv.swap_apply_left,Equiv.swap_apply_right]; exact ⟨(row T.embed j hb).symm,(row T.embed i ha).symm⟩
private theorem exchangeTrace (ok : ready H = true) (hh : 1 < H.head)
    (i j : Fin H.vocab) (e : (exchangeModel ok hh).net.embed.mat i = (canonicalModel H ok).net.embed.mat j)
    (k : ℕ) :
    evalRails (exchangeModel ok hh).net (fun _ => i) k =
      evalRails (canonicalModel H ok).net (fun _ => j) k := by
  let S := (exchangeModel ok hh).net
  let T := (canonicalModel H ok).net
  have te (t l : ℕ) : injection S.tables l (fun _ => i) t =
      injection T.tables l (fun _ => j) t := by
    change injection (canonicalModel H ok).net.tables _ _ _ =
      injection (canonicalModel H ok).net.tables _ _ _
    rw [injectionCode,injectionCode]
  have ce (s : Stream H.d) : cache S (fun _ => i) s = cache T (fun _ => j) s := by
    funext b
    have E : S.embed.mat i = T.embed.mat j := e; have hb : bankUseCount S b = bankUseCount T b := rfl
    simp only [cache, hb, E]; rfl
  induction k with
  | zero => exact funext fun _ => funext fun _ => e
  | succ k ih =>
    by_cases h : k < H.ops.length
    · simp only [evalRails, dite_eq_left h]
      rw [ih]
      let s := evalRails T (fun _ => j) k
      change advance S _ _ s = advance T _ _ s
      funext t
      have hmix : mixStep S (fun _ => i) ⟨k, h⟩ s t = mixStep T (fun _ => j) ⟨k, h⟩ s t := by
        unfold mixStep
        by_cases hr : 1 < H.rails
        · rw [dite_eq_left (show 1 < S.rails from hr), dite_eq_left (show 1 < T.rails from hr)]
          have a : S.links hr ⟨k, h⟩ = asymMix (Nat.zero_lt_of_lt hr) := rfl
          have b : T.links hr ⟨k, h⟩ = asymMix (Nat.zero_lt_of_lt hr) := rfl; simp only [a, b, ce]; rfl
        · rw [dite_eq_right (show ¬ 1 < S.rails from hr), dite_eq_right (show ¬ 1 < T.rails from hr)]
          simp only [localStep, ce]; rfl
      have hsp : S.spec = T.spec := by rw [(exchangeModel ok hh).shape, (canonicalModel H ok).shape]
      simp only [advance, hmix, hsp, te]; rfl
    · simp only [evalRails, dite_eq_right h]
      exact ih
private theorem spread (z x : RVec n) (i j : Fin n) (h : x i < x j) :
    0 < ZeroBackprop.softmaxVar z x := by
  have hv : 0 < n := Nat.zero_lt_of_lt i.isLt
  apply sum_pos' (fun k _ => mul_nonneg (softmaxVec_pos hv z k).le (sq_nonneg _))
  by_cases a : x i = ZeroBackprop.softmaxMean z x
  · exact ⟨j,mem_univ _,mul_pos (softmaxVec_pos hv z j)
      (sq_pos_of_ne_zero (sub_ne_zero.mpr (a ▸ h : ZeroBackprop.softmaxMean z x < x j).ne'))⟩
  · exact ⟨i,mem_univ _,mul_pos (softmaxVec_pos hv z i) (sq_pos_of_ne_zero (sub_ne_zero.mpr a))⟩
/-- On the exchanged pair both prompts separate. The hidden contribution has
positive Fisher variance and the full logit shift has strictly positive KL. -/
theorem exchangePositive (ok : ready H = true) (hh : 1 < H.head)
    (i j : Fin H.vocab) (a : i.val = 0) (b : j.val = 1) :
    let T := (canonicalModel H ok).net
    let S := (exchangeModel ok hh).net
    let c : Context H.vocab := fun _ => i
    let u : Context H.vocab := fun _ => j
    let z := evalLogits T c 0
    let w := evalLogits S c 0
    z i < evalLogits T u 0 i ∧ evalLogits S u 0 j < w j ∧
    0 < ZeroBackprop.softmaxVar z (lin T.head (evalHidden S c H.ops.length 0 -
      evalHidden T c H.ops.length 0)) ∧ 0 < klSoftmax z w := by
  intro T S c u z w; have hv := Nat.zero_lt_of_lt i.isLt
  have g := canonicalModel_nontrivial ok c u (show i.val < j.val by omega); have e := rowExchange ok hh i j a b
  have x : evalHidden S c H.ops.length 0 = evalHidden T u H.ops.length 0 := by
    unfold evalHidden; rw [exchangeTrace ok hh i j e.1]; rfl
  have y : evalHidden S u H.ops.length 0 = evalHidden T c H.ops.length 0 := by
    unfold evalHidden; rw [exchangeTrace ok hh j i e.2]; rfl
  have t0 := (canonicalRow ok i).2; have t1 := (canonicalRow ok j).2
  have ee : S.head = S.embed.mat := by unfold Net.head; split <;> rfl
  have s0 : S.head i = T.head j := by rw [ee,e.1]; exact congrFun (canonicalRow ok j).1.symm j
  have s1 : S.head j = T.head i := by rw [ee,e.2]; exact congrFun (canonicalRow ok i).1.symm i
  have lt (x : RVec H.d) (hx : ∀ q, 0 < x q) : lin T.head x i < lin T.head x j := by
    change T.head i ⬝ᵥ x < T.head j ⬝ᵥ x; dsimp only [T]; rw [t0, t1]
    exact sum_lt_sum_of_nonempty ⟨⟨0, (dimensions ok).2.1⟩, mem_univ _⟩ fun q _ =>
      mul_lt_mul_of_pos_right (by dsimp only; rw [a, b]; split_ifs <;> norm_num) (hx q)
  have m := g.1 H.ops.length T.primary; have p : ∀ q, 0 < evalHidden T c H.ops.length 0 q := fun q => (m q).1
  have r : ∀ q, 0 < evalHidden T u H.ops.length 0 q := fun q => (m q).1.trans (m q).2
  have se (v : Context H.vocab) : evalLogits S v 0 j = lin T.head (evalHidden S v H.ops.length 0) i := by
    unfold evalLogits; rw [show S.bias = 0 from rfl,add_zero]
    exact congrArg (fun row => row ⬝ᵥ evalHidden S v H.ops.length 0) s1
  refine ⟨(g.2 i).2,?_,spread _ _ i j ?_,lt_of_le_of_ne (OneShotQwen25Dense.klSoftmax_nonneg hv z w) ?_⟩
  · unfold w
    rw [se,se,x,y]; have l := (g.2 i).2; change evalLogits T c 0 i < evalLogits T u 0 i at l; unfold evalLogits at l
    rwa [show T.bias = 0 from rfl,add_zero,add_zero] at l
  · rw [x]
    exact lt _ fun q => sub_pos.mpr (m q).2
  · intro eq
    obtain ⟨d,hd⟩ := (zeroKLIffShift hv z w).mp eq.symm
    have hz : z i < z j := by
      unfold z evalLogits; rw [show T.bias = 0 from rfl,add_zero]; exact lt _ p
    have hw : w j < w i := by
      unfold w; rw [se,evalLogits,show S.bias = 0 from rfl,add_zero,x]; change _ < S.head i ⬝ᵥ _; rw [s0]; exact lt _ r
    rw [hd,hd] at hw; exact (add_lt_add_right hz d).asymm hw
/-- A singleton sample with an actual constant prefix. -/
def probe {v : ℕ} (i : Fin v) : Sample v 0 :=
  ⟨fun _ _ => i,fun _ => 1,fun _ => zero_le_one,by simp⟩
/-- Trace-level bounds for an aligned deployment with mode-consistent speculative acceptance bounds.
The floor is a necessary inequality for the declared ledger, without an empirical timing claim. -/
def TraceBounds (H : HubSpec) (p : DeploymentPolicy) (h : HardwareProfile)
    (T S : HubModel H) (D : Sample H.vocab 0) : Prop :=
  let t := p.seqLen-1
  let x := deriveLedger H p h
  (∀ b acc : ℕ → ℝ, (∀ i < H.draft, 0 ≤ b i) → (∀ i < H.draft, b i ≤ acc i) →
    (∀ i < H.draft, acc i ≤ 1) → (p.enableDraft = false → ∀ i < H.draft, acc i = 0) →
    ResourceBounds H (deriveMeter H p h) t p.batchSize acc b) ∧
  Balances H p h ∧
  (∀ i, ZeroBackprop.softmaxVar (evalLogits T.net (D.ctx i) t)
    (lin T.net.head (err T.net S.net (D.ctx i) t H.ops.length)) =
      gram (evalLogits T.net (D.ctx i) t) (src T.net S.net (D.ctx i) t)) ∧
  ExecutableHub.lower T.net S.net t D ≤ ExecutableHub.loss T.net S.net t D ∧
  ExecutableHub.loss T.net S.net t D ≤ ExecutableHub.upper T.net S.net t D ∧
  x.rooflineNs = floorNs h x.decodeOps x.decodeTrafficBytes ∧
  10^11 * x.decodeOps ≤ x.rooflineNs * (h.peakFlopsPerSec * h.computeEffPct) ∧
  10^11 * x.decodeTrafficBytes ≤ x.rooflineNs * (h.hbmBytesPerSec * h.bwEffPct)
/-- Instantiate the master execution and ledger theorems at the same workload. -/
theorem traceBounds (p : DeploymentPolicy) (h : HardwareProfile) (v : Valid p h)
    (a : Aligned p H) (T S : HubModel H) (D : Sample H.vocab 0) : TraceBounds H p h T S D := by
  obtain ⟨_,b,g,l,u⟩ := EX08 p h T.net S D v a (fun _ => 0) (fun _ => 0)
    (fun _ _ => le_rfl) (fun _ _ => le_rfl) (fun _ _ => zero_le_one) (fun _ _ _ => rfl)
  exact ⟨fun b₀ acc hb hl hu hm => (EX08 p h T.net S D v a b₀ acc hb hl hu hm).1,
    b, g, l, u, rfl, (DL03 p h v _ _ _).mp le_rfl⟩
/-- A concrete one-token main-only probe (`enableDraft = false`, complete `4 * H.d + 4` query pricing). -/
def probePolicy (H : HubSpec) : DeploymentPolicy :=
  ⟨2,4,2,1,1,2*H.d,10,4*H.d+4,24,true,false,false,24000000000,1000000000,1⟩
/-- A concrete one-token MTP-enabled probe (`enableDraft = true`) charging active draft traffic and ops. -/
def mtpProbePolicy (H : HubSpec) : DeploymentPolicy :=
  { probePolicy H with enableDraft := true }
/-- Nominal analytical profile using the L4 BF16 and bandwidth ceilings. -/
def probeHardware : HardwareProfile :=
  ⟨24000000000,300000000000,121000000000000,100,100,⟨1,1,1,1,1,1,1,by decide,by decide,by decide⟩⟩
/-- Nonempty certification including strict effects at the probe, and
general execution bounds for all aligned policies on the very same pair. -/
def ExecutableCertificate (H : HubSpec) : Prop :=
  Certified H ∧ Valid (probePolicy H) probeHardware ∧ Aligned (probePolicy H) H ∧
  ∃ (T S : HubModel H) (i j : Fin H.vocab),
    let c : Context H.vocab := fun _ => i
    let u : Context H.vocab := fun _ => j
    let D := probe i
    evalLogits T.net c 0 i < evalLogits T.net u 0 i ∧
    evalLogits S.net u 0 j < evalLogits S.net c 0 j ∧
    0 < gram (evalLogits T.net c 0) (src T.net S.net c 0) ∧
    0 < ExecutableHub.loss T.net S.net 0 D ∧
    TraceBounds H (probePolicy H) probeHardware T S D ∧
    ∀ p h, Valid p h → Aligned p H → TraceBounds H p h T S D
/-- An actual teacher and row-exchanged student on every schedule. The
little-o statement in Certified concerns incremental grouped retrieval work. -/
theorem sevenExecutableBridge : ∀ H ∈ family, ExecutableCertificate H := by
  intro G mem; have ok := List.all_eq_true.mp accounting.2 G mem; have hd := (dimensions ok).2.1
  have hv := (dimensions ok).2.2.1
  have hh : 1 < G.head := of_decide_eq_true (List.all_eq_true.mp
    (show family.all (fun X => decide (1 < X.head)) = true by decide) G mem)
  have v : Valid (probePolicy G) probeHardware :=
    ⟨by simp [probePolicy],by simp [probePolicy],by simp [probePolicy],by simp [probePolicy],
      by simp [probePolicy],Nat.mul_pos (by decide) hd,
      dvd_mul_right 2 G.d,rfl,by simp [probePolicy],zero_le_one,by decide,by decide,by decide⟩
  have a : Aligned (probePolicy G) G := ⟨rfl, fun _ => le_rfl, fun _ => by simp [probePolicy]⟩
  let T := canonicalModel G ok
  let S := exchangeModel ok hh
  let i : Fin G.vocab := ⟨0,by omega⟩
  let j : Fin G.vocab := ⟨1,hv⟩
  obtain ⟨l,r,f,k⟩ := exchangePositive ok hh i j rfl rfl; have q := traceBounds _ _ v a T S (probe i)
  refine ⟨(sevenBridge G mem).1,v,a,T,S,i,j,l,r,?_,?_,q,fun p h u e => traceBounds p h u e _ _ _⟩
  · exact lt_of_lt_of_eq f (q.2.2.1 0)
  · simp only [ExecutableHub.loss,probe,Fin.sum_univ_succ,Finset.univ_eq_empty,sum_empty,add_zero,one_mul]
    exact k
/-- Direct instantiations for dense, shared-cache, and nested-vocabulary programs. -/
theorem threeExecutions : ExecutableCertificate hubQwen2505B ∧
    ExecutableCertificate hubDeepSeekV41 ∧ ExecutableCertificate v80ParetoHubCanonical :=
  ⟨sevenExecutableBridge _ (by simp [family]), sevenExecutableBridge _ (by simp [family]),
    sevenExecutableBridge _ (by simp [family])⟩
/-! ### F01–F05 Structural Faithfulness and Resource-Accounting Witnesses -/
/-- F01: Axiom-free seven-architecture structural axis ledger `[rails, nt, banks, tables, tied_flag,
head, tail_tiers, draft]` directly reflecting frozen `UniversalParetoHubV80` (`hubDeepSeekV41.draft = 0`,
while `hubNemoChonk95B`, `hubQwen38Flash180B`, and `v80ParetoHubCanonical` carry `3, 1, 1` draft heads). -/
theorem familyAxes :
    family.map (fun H => [H.rails, nt H, H.banks, H.tables.length, if H.tied then 1 else 0,
      H.head, H.tails.length, H.draft]) =
    [[1, 6, 6, 0, 1, 248320, 0, 0],
     [1, 8, 8, 0, 1, 248320, 0, 0],
     [1, 24, 24, 0, 1, 151936, 0, 0],
     [3, 8, 8, 0, 0, 262144, 0, 3],
     [4, 40, 4, 2, 0, 129280, 0, 0],
     [4, 12, 12, 1, 0, 248320, 0, 1],
     [4, 12, 12, 1, 0, 32768, 4, 1]] := by decide
/-- F01: Every canonical draft head defines a strictly positive normalized distribution whose logits
are strictly distinct from the main readout logits. -/
theorem draftDistinctAndNormalized {G : HubSpec} (ok : ready G = true)
    (c : Context G.vocab) (i : Fin G.draft) :
    let M := (canonicalModel G ok).net
    let q := softmaxVec (evalDraft M c 0 i)
    (∀ j, 0 < q j) ∧ ∑ j, q j = 1 ∧ ∀ j, evalLogits M c 0 j < evalDraft M c 0 i j := by
  intro M q; have hv : 0 < G.vocab := by have := (dimensions ok).2.2.1; omega
  have hd : (univ : Finset (Fin G.d)).Nonempty := ⟨⟨0, (dimensions ok).2.1⟩, mem_univ _⟩
  refine ⟨(draftNormalized M c 0 i hv).1, (draftNormalized M c 0 i hv).2, fun j => ?_⟩; have hrow := canonicalRow ok j
  have hpos (l : Fin G.d) : 0 < M.head j l := by rw [hrow.2]; dsimp only; split_ifs <;> positivity
  have hhd : evalLogits M c 0 j = ∑ l, M.head j l * evalHidden M c G.ops.length 0 l := by
    unfold evalLogits; rw [show M.bias = 0 from rfl, add_zero]; rfl
  have hdr : evalDraft M c 0 i j =
      ∑ l, M.head j l * (((i.val + 2 : ℝ)) * evalHidden M c G.ops.length 0 l) := by
    unfold evalDraft; rw [show M.bias = 0 from rfl, add_zero]
    have hsm : lin (M.draftHeads i) (evalHidden M c G.ops.length 0) =
        ((i.val + 2 : ℝ)) • evalHidden M c G.ops.length 0 := by
      change (((i.val + 2 : ℝ) • (1 : Rect G.d G.d)).mulVec _) = _; rw [Matrix.smul_mulVec, Matrix.one_mulVec]
    rw [hsm]; rfl
  rw [hhd, hdr]; refine sum_lt_sum_of_nonempty hd fun l _ => mul_lt_mul_of_pos_left ?_ (hpos l)
  have hp : 0 < evalHidden M c G.ops.length 0 l := canonicalPosTrace ok c G.ops.length M.primary l
  have hgt : (1 : ℝ) < (i.val + 2 : ℝ) := by linarith [Nat.cast_nonneg (α := ℝ) i.val]
  nlinarith
/-- F02: Resource-accounting completeness — `deriveLedger` strictly charges draft projections,
multi-rail mixing matrices, and enabled MTP speculative decode traffic/FLOPs. -/
theorem draftRailAccounting (G : HubSpec) (p : DeploymentPolicy) (h : HardwareProfile)
    (hd : 0 < G.d) (hw : 0 < p.weightBytes) (hm : 0 < p.batchSize) :
    (∀ k, 0 < k →
      let G' := { G with draft := G.draft + k }
      (deriveLedger G p h).backboneParams < (deriveLedger G' p h).backboneParams ∧
      (deriveLedger G p h).trainableParams < (deriveLedger G' p h).trainableParams ∧
      (deriveLedger G p h).residentWeightBytes < (deriveLedger G' p h).residentWeightBytes ∧
      (deriveLedger G p h).inferenceMemBytes < (deriveLedger G' p h).inferenceMemBytes) ∧
    (G.rails = 1 → 0 < G.ops.length → ∀ r, 1 < r →
      let G' := { G with rails := r }
      (deriveLedger G p h).backboneParams < (deriveLedger G' p h).backboneParams ∧
      (deriveLedger G p h).decodeOps < (deriveLedger G' p h).decodeOps ∧
      (deriveLedger G p h).inferenceMemBytes < (deriveLedger G' p h).inferenceMemBytes) ∧
    (0 < G.draft → p.enableDraft = false →
      let p' := { p with enableDraft := true }
      (deriveLedger G p h).residentWeightBytes = (deriveLedger G p' h).residentWeightBytes ∧
      (deriveLedger G p h).inferenceMemBytes = (deriveLedger G p' h).inferenceMemBytes ∧
      (deriveLedger G p h).activeWeightBytes < (deriveLedger G p' h).activeWeightBytes ∧
      (deriveLedger G p h).decodeTrafficBytes < (deriveLedger G p' h).decodeTrafficBytes ∧
      (deriveLedger G p h).decodeOps < (deriveLedger G p' h).decodeOps) := by
  refine ⟨fun k hk => ?_, fun hr1 hl r hr => ?_, fun hdg hpm => ?_⟩
  · intro G'
    have hdp : draftParams G < draftParams G' := by
      unfold draftParams; dsimp only [G']; rw [Nat.add_mul, Nat.add_mul]
      have hkdd : 0 < k * G.d * G.d := Nat.mul_pos (Nat.mul_pos hk hd) hd; omega
    have hbb : backboneParams G p < backboneParams G' p := by
      unfold backboneParams
      rw [show coreParams G' = coreParams G from rfl, show nt G' = nt G from rfl,
        show G'.banks = G.banks from rfl, show G'.d = G.d from rfl,
        show railParams G' = railParams G from rfl, show tableProjParams G' = tableProjParams G from rfl,
        show deltaScalarParams G' = deltaScalarParams G from rfl, show biasParams G' = biasParams G from rfl]
      omega
    have htr : trainableParams G p < trainableParams G' p := by
      unfold trainableParams; rw [show lexiconParams G' = lexiconParams G from rfl]
      change backboneParams G p + (if G.tied then 1 else 2) * lexiconParams G <
        backboneParams G' p + (if G.tied then 1 else 2) * lexiconParams G
      omega
    have hrw : (deriveLedger G p h).residentWeightBytes < (deriveLedger G' p h).residentWeightBytes := by
      simp only [deriveLedger]; rw [show tableParams G' = tableParams G from rfl]
      exact Nat.add_lt_add_right (Nat.mul_lt_mul_of_pos_right htr hw) _
    refine ⟨hbb, htr, hrw, ?_⟩
    simp only [deriveLedger] at hrw ⊢
    rw [show state G' = state G from rfl, show treeBanks G' = treeBanks G from rfl,
      show G'.banks = G.banks from rfl, show G'.chunk = G.chunk from rfl]
    exact Nat.add_lt_add_right (Nat.add_lt_add_right (Nat.add_lt_add_right hrw _) _) _
  · intro G'
    have hrp : railParams G < railParams G' := by
      simp only [railParams, G', hr1, show ¬ (1 < 1) by decide, ↓reduceIte, hr]; exact Nat.mul_pos hl (by nlinarith)
    have hro : railOps G < railOps G' := by
      simp only [railOps, G', hr1, show ¬ (1 < 1) by decide, ↓reduceIte, hr]
      exact Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (by decide) hl) hd) (by nlinarith)
    have hbb : backboneParams G p < backboneParams G' p := by
      unfold backboneParams
      rw [show coreParams G' = coreParams G from rfl, show nt G' = nt G from rfl,
        show G'.banks = G.banks from rfl, show G'.d = G.d from rfl,
        show draftParams G' = draftParams G from rfl, show tableProjParams G' = tableProjParams G from rfl,
        show deltaScalarParams G' = deltaScalarParams G from rfl, show biasParams G' = biasParams G from rfl]
      omega
    have htr : trainableParams G p < trainableParams G' p := by
      unfold trainableParams; rw [show lexiconParams G' = lexiconParams G from rfl]
      change backboneParams G p + (if G.tied then 1 else 2) * lexiconParams G <
        backboneParams G' p + (if G.tied then 1 else 2) * lexiconParams G
      omega
    have hrw : (deriveLedger G p h).residentWeightBytes < (deriveLedger G' p h).residentWeightBytes := by
      simp only [deriveLedger]; rw [show tableParams G' = tableParams G from rfl]
      exact Nat.add_lt_add_right (Nat.mul_lt_mul_of_pos_right htr hw) _
    have hbo : baseOps G p < baseOps G' p := by
      unfold baseOps; rw [show fixedOps G' = fixedOps G from rfl, show inputLexOps G' = inputLexOps G from rfl,
        show featureAuxOps G' = featureAuxOps G from rfl, show projections G' p = projections G p from rfl,
        show tableProjParams G' = tableProjParams G from rfl, show deltaScalarParams G' = deltaScalarParams G from rfl,
        show biasParams G' = biasParams G from rfl, show softmaxOps G' = softmaxOps G from rfl,
        show draftTokenOps G' p = draftTokenOps G p from rfl]; omega
    refine ⟨hbb, ?_, ?_⟩
    · simp only [deriveLedger]; rw [show fullReads G' = fullReads G from rfl, show treeReads G' = treeReads G from rfl]
      exact Nat.mul_lt_mul_of_pos_left (Nat.add_lt_add_right hbo _) hm
    · simp only [deriveLedger] at hrw ⊢
      rw [show state G' = state G from rfl, show treeBanks G' = treeBanks G from rfl,
        show G'.banks = G.banks from rfl, show G'.chunk = G.chunk from rfl]
      exact Nat.add_lt_add_right (Nat.add_lt_add_right (Nat.add_lt_add_right hrw _) _) _
  · intro p'
    have hda : draftActiveParams G p < draftActiveParams G p' := by
      simp only [draftActiveParams, hpm, Bool.false_eq_true, ↓reduceIte, p', draftParams]
      have : 0 < G.draft * G.d * G.d := Nat.mul_pos (Nat.mul_pos hdg hd) hd; omega
    have hdo : draftTokenOps G p < draftTokenOps G p' := by
      simp only [draftTokenOps, hpm, Bool.false_eq_true, ↓reduceIte, p']; have : 0 < G.d * G.d := Nat.mul_pos hd hd
      exact Nat.mul_pos hdg (by omega)
    have hact : activeParams G p < activeParams G p' := by
      unfold activeParams; dsimp only; rw [show projections G p' = projections G p from rfl,
        show untiedEmbedReadParams G p' = untiedEmbedReadParams G p from rfl,
        show residentTableReadParams G p' = residentTableReadParams G p from rfl]; exact Nat.add_lt_add_left hda _
    have hbo : baseOps G p < baseOps G p' := by unfold baseOps; rw [show projections G p' = projections G p from rfl]; omega
    refine ⟨rfl, rfl, Nat.mul_lt_mul_of_pos_right hact hw, ?_, ?_⟩
    · simp only [deriveLedger]
      have haw : activeParams G p * p.weightBytes < activeParams G p' * p.weightBytes :=
        Nat.mul_lt_mul_of_pos_right hact hw
      rw [show p'.weightBytes = p.weightBytes from rfl, show p'.batchSize = p.batchSize from rfl,
        show rowBytes p' = rowBytes p from rfl, show p'.seqLen = p.seqLen from rfl,
        show p'.dyadicNodeGroups = p.dyadicNodeGroups from rfl,
        show p'.stateBytesPerElem = p.stateBytesPerElem from rfl]
      exact Nat.add_lt_add_right haw _
    · simp only [deriveLedger]
      rw [show stepCost p' = stepCost p from rfl]; exact Nat.mul_lt_mul_of_pos_left (Nat.add_lt_add_right hbo _) hm
/-- F02: Astra's 20-draft-matrix (`d = 1`, `2 B/param`, `24 B` budget) counterexample is provably
rejected by `deriveLedger` and `Eligible` for every hardware oracle and timing receipt. -/
theorem draftCounterexampleRejected (p : DeploymentPolicy) (h : HardwareProfile)
    (hw : p.weightBytes = 2) (hmem : p.memBudgetBytes = 24) :
    let H := { twoTokSpec with draft := 20 }
    40 ≤ (deriveLedger H p h).residentWeightBytes ∧
    24 < (deriveLedger H p h).inferenceMemBytes ∧
    ∀ {d v L n : ℕ} (req : EvalRequest d v L n) (oracle : HardwareOracle req)
      (cand : Candidate req oracle),
      req.policy = p → req.hardware = h → cand.spec = H → ¬ Eligible req oracle cand := by
  intro H
  have hrw : 40 ≤ (deriveLedger H p h).residentWeightBytes := by
    simp only [deriveLedger, trainableParams, backboneParams, draftParams, H, twoTokSpec, hw]; omega
  have him : 24 < (deriveLedger H p h).inferenceMemBytes := by
    simp only [deriveLedger] at hrw ⊢; omega
  refine ⟨hrw, him, fun req oracle cand hp hh hs hel => ?_⟩
  have hle : (deriveLedger cand.spec req.policy req.hardware).inferenceMemBytes ≤
      min req.policy.memBudgetBytes req.hardware.vramBytes := hel.2.2.1.2.1
  rw [hp, hh, hs] at hle
  have hmb : (deriveLedger H p h).inferenceMemBytes ≤ 24 :=
    hle.trans (by rw [← hmem]; exact min_le_left _ _)
  omega
/-- F02: External table injection projection (`Memory.proj`) counterexample rejected in both
resident (`280 B` budget vs `≥ 408 B` ledger) and offloaded (`24 B` budget vs `≥ 144 B` ledger) modes. -/
theorem tableProjCounterexampleRejected (p : DeploymentPolicy) (h : HardwareProfile)
    (hw : p.weightBytes = 2) :
    let H := { twoTokSpec with tables := [⟨0, 2, 64, 2, 1⟩] }
    (p.offloadExternalTables = false → p.memBudgetBytes = 280 →
      408 ≤ (deriveLedger H p h).residentWeightBytes ∧
      280 < (deriveLedger H p h).inferenceMemBytes ∧
      ∀ {d v L n : ℕ} (req : EvalRequest d v L n) (oracle : HardwareOracle req)
        (cand : Candidate req oracle),
        req.policy = p → req.hardware = h → cand.spec = H → ¬ Eligible req oracle cand) ∧
    (p.offloadExternalTables = true → p.memBudgetBytes = 24 →
      152 ≤ (deriveLedger H p h).residentWeightBytes ∧
      24 < (deriveLedger H p h).inferenceMemBytes ∧
      ∀ {d v L n : ℕ} (req : EvalRequest d v L n) (oracle : HardwareOracle req)
        (cand : Candidate req oracle),
        req.policy = p → req.hardware = h → cand.spec = H → ¬ Eligible req oracle cand) := by
  intro H; have htp : tableProjParams H = 64 := (by decide); have htb : tableParams H = 128 := by decide
  have hcp : coreParams H = 4 := (by decide); have hds : deltaScalarParams H = 2 := by decide
  have hbp : biasParams H = 2 := (by decide); have hlp : lexiconParams H = 2 := (by decide); have hnt : nt H = 0 := by decide
  have hdp : draftParams H = 0 := (by decide); have hrp : railParams H = 0 := by decide
  have htr : trainableParams H p = 76 := by
    simp only [trainableParams, backboneParams, hcp, hnt, hdp, hrp, htp, hds, hbp, hlp,
      show H.banks = 0 from rfl, show H.tied = false from rfl]; norm_num
  refine ⟨fun hoff hmem => ?_, fun hoff hmem => ?_⟩
  · have hrw : 408 ≤ (deriveLedger H p h).residentWeightBytes := by
      simp only [deriveLedger, htr, htb, hw, hoff, Bool.false_eq_true, ↓reduceIte]; omega
    have him : 280 < (deriveLedger H p h).inferenceMemBytes := by
      simp only [deriveLedger] at hrw ⊢; omega
    refine ⟨hrw, him, fun req oracle cand hp hh hs hel => ?_⟩
    have hle : (deriveLedger cand.spec req.policy req.hardware).inferenceMemBytes ≤
        min req.policy.memBudgetBytes req.hardware.vramBytes := hel.2.2.1.2.1
    rw [hp, hh, hs] at hle
    have hmb : (deriveLedger H p h).inferenceMemBytes ≤ 280 :=
      hle.trans (by rw [← hmem]; exact min_le_left _ _); omega
  · have hrw : 152 ≤ (deriveLedger H p h).residentWeightBytes := by
      simp only [deriveLedger, htr, hw, hoff, ↓reduceIte]; omega
    have him : 24 < (deriveLedger H p h).inferenceMemBytes := by
      simp only [deriveLedger] at hrw ⊢; omega
    refine ⟨hrw, him, fun req oracle cand hp hh hs hel => ?_⟩
    have hle : (deriveLedger cand.spec req.policy req.hardware).inferenceMemBytes ≤
        min req.policy.memBudgetBytes req.hardware.vramBytes := hel.2.2.1.2.1
    rw [hp, hh, hs] at hle
    have hmb : (deriveLedger H p h).inferenceMemBytes ≤ 24 :=
      hle.trans (by rw [← hmem]; exact min_le_left _ _); omega
/-- F02: Single-expert (`b.experts = 1`) banks carry zero uncharged router or weight tables —
both `B.route` and `B.weight` are structurally fixed for every input vector `x`. -/
theorem expertSingleUnchargedBlocked (d : ℕ) (b : Bank) (h1 : b.experts = 1)
    (B : Experts d b) (x : RVec d) :
    B.route x = Fin.castLEEmb B.liveLe ∧ B.weight x = fun _ => 1 :=
  ⟨dite_eq_left h1, dite_eq_left h1⟩
/-- F02: `Memory.lookup` is completely determined by the charged fields `(spec, pinned, cold, proj)`
via fixed zero-parameter `causalHash`, and the striped cold table has exact total capacity `spec.rows`. -/
theorem memoryHashZeroParam {d v : ℕ} (A B : Memory d v)
    (hs : A.spec = B.spec) (hp : HEq A.pinned B.pinned)
    (hc : HEq A.cold B.cold) (hj : HEq A.proj B.proj) :
    (∀ c t, A.lookup c t = B.lookup c t) ∧
    ∑ s : Fin A.spec.shards, (A.spec.rows + A.spec.shards - 1 - s.val) / A.spec.shards = A.spec.rows := by
  have heq : A = B := by
    cases A; cases B; simp only at hs hp hc hj; subst hs; cases hp; cases hc; cases hj; rfl
  refine ⟨fun c t => by rw [heq], ?_⟩
  have hcap : ∀ r k : ℕ, 0 < k → ∑ s : Fin k, (r + k - 1 - s.val) / k = r := by
    intro r k hk; induction r with
    | zero => refine sum_eq_zero fun s _ => Nat.div_eq_of_lt (by omega)
    | succ r ih =>
      let rem : Fin k := ⟨r % k, Nat.mod_lt r hk⟩
      let q := r / k
      let m := r % k
      have hdiv : k * q + m = r := Nat.div_add_mod r k; have hm : m < k := Nat.mod_lt r hk
      have hterm (s : Fin k) :
          (r + 1 + k - 1 - s.val) / k = (r + k - 1 - s.val) / k + if s = rem then 1 else 0 := by
        have hlt := s.isLt
        by_cases hsr : s = rem
        · subst hsr; simp only [↓reduceIte]
          have h1 : r + 1 + k - 1 - rem.val = (q + 1) * k := by
            have : (q + 1) * k = k * q + k := (by ring); dsimp only [rem, m] at *; omega
          have h2 : r + k - 1 - rem.val = k * q + (k - 1) := by dsimp only [rem, m] at *; omega
          rw [h1, h2, Nat.mul_div_cancel _ hk, Nat.mul_add_div hk, Nat.div_eq_of_lt (by omega), add_zero]
        · simp only [hsr, ↓reduceIte, add_zero]
          have hne : s.val ≠ m := fun e => hsr (Fin.ext e)
          by_cases hle : s.val < m
          · have h1 : r + 1 + k - 1 - s.val = k * (q + 1) + (m - s.val) := by
              have : k * (q + 1) = k * q + k := (by ring); omega
            have h2 : r + k - 1 - s.val = k * (q + 1) + (m - 1 - s.val) := by
              have : k * (q + 1) = k * q + k := (by ring); omega
            rw [h1, h2, Nat.mul_add_div hk, Nat.mul_add_div hk,
              Nat.div_eq_of_lt (by omega), Nat.div_eq_of_lt (by omega)]
          · have h1 : r + 1 + k - 1 - s.val = k * q + (m + k - s.val) := by omega
            have h2 : r + k - 1 - s.val = k * q + (m + k - 1 - s.val) := by omega
            rw [h1, h2, Nat.mul_add_div hk, Nat.mul_add_div hk,
              Nat.div_eq_of_lt (by omega), Nat.div_eq_of_lt (by omega)]
      simp_rw [hterm]; rw [sum_add_distrib, ih, sum_ite_eq', ite_eq_left (mem_univ rem)]
  exact hcap A.spec.rows A.spec.shards A.shards
/-- F02: Batched MoE active-weight counterexample (`M = 2, d = 2, experts = 2, live = 1, w = 64,
weightBytes = 2`) charges at least `1,536 B` for both selected experts in `activeWeightBytes` and
`decodeTrafficBytes`; and the 20-head `d = 1, v = 2` draft witness charges exact `320` draft ops
(including all `20 × 2 = 40` bias additions and `20 × 8 = 160` softmax normalization ops). -/
theorem batchedMoEActiveCounterexampleRejected (p : DeploymentPolicy) (h : HardwareProfile)
    (hm : p.batchSize = 2) (hw : p.weightBytes = 2) :
    let H : HubSpec := ⟨1, 2, 2, 0, [.feature ⟨2, 1, 0, 2, 64, false⟩], [], false, 2, [], 0, 1, true⟩
    let H20 : HubSpec := { twoTokSpec with draft := 20 }
    1536 ≤ (deriveLedger H p h).activeWeightBytes ∧
    1536 ≤ (deriveLedger H p h).decodeTrafficBytes ∧
    (p.enableDraft = true → draftTokenOps H20 p = 320) := by
  intro H H20
  have haw : 1536 ≤ (deriveLedger H p h).activeWeightBytes := by
    simp only [deriveLedger, activeParams, H, hm, hw, tally, List.foldr, Bool.false_eq_true, ↓reduceIte]; omega
  refine ⟨haw, ?_, fun hed => ?_⟩
  · simp only [deriveLedger] at haw ⊢; omega
  · simp only [draftTokenOps, H20, twoTokSpec, hed, ↓reduceIte, lexiconParams, tally, List.foldr, List.headD]
/-- Execution-derived speculative acceptance overlap `∑_j min(p_j, q_j)` between the executable
main distribution `semantics M c t` and draft head `i`'s distribution `softmaxVec (evalDraft M c t i)`
(gated to `0` when `enabled = false`). -/
def draftOverlap {d v L : ℕ} (M : Net d v L) (c : Context v) (t : ℕ) (enabled : Bool) (i : ℕ) : ℝ :=
  if h : enabled = true ∧ i < M.draft then
    ∑ j : Fin v, min (semantics M c t j) (softmaxVec (evalDraft M c t ⟨i, h.2⟩) j)
  else 0
/-- Execution-derived Pinsker acceptance lower bound `max 0 (1 - √(KL(p‖q)/2))` connecting directly
to parent `UniversalParetoHubV80.draftToken` (gated to `0` when `enabled = false`). -/
def draftPinsker {d v L : ℕ} (M : Net d v L) (c : Context v) (t : ℕ) (enabled : Bool) (i : ℕ) : ℝ :=
  if h : enabled = true ∧ i < M.draft then
    max 0 (1 - Real.sqrt (OneShotQwen35.divg (semantics M c t) (softmaxVec (evalDraft M c t ⟨i, h.2⟩)) / 2))
  else 0
/-- F02: Direct bridge from executable `semantics`/`evalDraft` distributions to parent `draftToken`
(`PH15`): TV identity, Pinsker lower bound, unit upper bound, and disabled-mode zeroing. -/
theorem draftOverlapBridge {d v L : ℕ} (M : Net d v L) (c : Context v) (t : ℕ) (hv : 0 < v)
    (enabled : Bool) (i : ℕ) :
    0 ≤ draftPinsker M c t enabled i ∧
    draftPinsker M c t enabled i ≤ draftOverlap M c t enabled i ∧
    draftOverlap M c t enabled i ≤ 1 ∧
    (enabled = false → draftOverlap M c t enabled i = 0 ∧ draftPinsker M c t enabled i = 0) ∧
    (∀ h : enabled = true ∧ i < M.draft,
      draftOverlap M c t enabled i =
        1 - (∑ j : Fin v, |semantics M c t j - softmaxVec (evalDraft M c t ⟨i, h.2⟩) j|) / 2) := by
  by_cases h : enabled = true ∧ i < M.draft
  · have hd := ParetoHub.draftToken (semantics M c t) (softmaxVec (evalDraft M c t ⟨i, h.2⟩))
      (normalized M c t hv) (draftNormalized M c t ⟨i, h.2⟩ hv)
    unfold draftOverlap draftPinsker; rw [dite_eq_left h, dite_eq_left h]
    refine ⟨le_max_left _ _, hd.2.1, hd.2.2, fun hf => by rw [hf] at h; exact Bool.noConfusion h.1,
      fun _ => hd.1⟩
  · unfold draftOverlap draftPinsker; rw [dite_eq_right h, dite_eq_right h]
    exact ⟨le_rfl, le_rfl, zero_le_one, fun _ => ⟨rfl, rfl⟩, fun h' => (h h').elim⟩
/-- F02: Complete active-read and attention-contraction accounting witnesses closing all three
R4-02 attacks: (1) VRAM-resident external table row reads (`256 B` on `batchSize = 2`), (2) untied
input-embedding reads (`activeWeightBytes = residentWeightBytes` when all rows are touched), and
(3) `Aligned` full-attention contraction pricing (`≥ 1,024` ops at `d = 2, T = 128`, covering all
`512` scalar multiplications + `512` additions). -/
theorem activeTrafficAndOpAccounting (p : DeploymentPolicy) (h : HardwareProfile) :
    (p.batchSize = 2 → p.weightBytes = 2 → p.offloadExternalTables = false →
      let tab : HubSpec := { twoTokSpec with tables := [⟨0, 2, 64, 2, 0⟩] }
      256 ≤ (deriveLedger tab p h).activeWeightBytes ∧
      256 < (deriveLedger tab p h).decodeTrafficBytes) ∧
    (p.batchSize = 2 → p.weightBytes = 1 → p.offloadExternalTables = true → p.enableDraft = false →
      let H : HubSpec := ⟨1, 2, 2, 0, [.delta 1 1 1 1], [], false, 2, [], 0, 1, true⟩
      (deriveLedger H p h).activeWeightBytes = (deriveLedger H p h).residentWeightBytes) ∧
    (∀ H : HubSpec, H.d = 2 → fullReads H = 1 → 0 < nt H →
      Aligned p H → 1 ≤ p.batchSize → p.seqLen = 128 →
      1024 ≤ (deriveLedger H p h).decodeOps) := by
  refine ⟨fun hm hw hoff => ?_, fun hm hw hoff hd => ?_, fun H hd hfr hnt hal hm ht => ?_⟩
  · intro tab
    have haw : 256 ≤ (deriveLedger tab p h).activeWeightBytes := by
      simp only [deriveLedger, activeParams, residentTableReadParams, tab, twoTokSpec, hm, hw, hoff,
        Bool.false_eq_true, ↓reduceIte, tally, List.foldr]
      omega
    refine ⟨haw, ?_⟩
    simp only [deriveLedger] at haw ⊢
    have hbb : 0 < (lexiconParams tab) := by decide
    have hpos : 0 < activeParams tab p * p.weightBytes - 256 := by
      simp only [activeParams, residentTableReadParams, tab, twoTokSpec, hm, hw, hoff,
        Bool.false_eq_true, ↓reduceIte, tally, List.foldr, lexiconParams, List.headD]
      omega
    omega
  · intro H
    simp only [deriveLedger, activeParams, trainableParams, backboneParams, untiedEmbedReadParams,
      residentTableReadParams, projections, projectionBase, coreParams, lexiconParams,
      draftParams, draftActiveParams, railParams, tableProjParams, deltaScalarParams, biasParams,
      nt, H, hm, hw, hoff, hd, Bool.false_eq_true, ↓reduceIte, tally, List.foldr, List.headD,
      List.isEmpty, add_zero, zero_add, mul_zero, mul_one, zero_mul]
    decide
  · have hgp : 8 ≤ p.groupPrice := by have := hal.2.1 hnt; omega
    simp only [deriveLedger, hfr, ht, one_mul]; have h1 : 1024 ≤ p.groupPrice * 128 := by nlinarith
    have h2 : 1024 ≤ p.batchSize * (baseOps H p + p.groupPrice * (128 + treeReads H * stepCost p)) := by
      have : 1024 ≤ baseOps H p + p.groupPrice * (128 + treeReads H * stepCost p) := by
        have : p.groupPrice * 128 ≤ p.groupPrice * (128 + treeReads H * stepCost p) :=
          Nat.mul_le_mul_left _ (Nat.le_add_right _ _)
        omega
      nlinarith
    exact h2
/-- Materialized cached summary entry storing exact cell mean key, mean value, and cardinality. -/
structure CellSummary (d : ℕ) where
  /-- Cached empirical mean key vector over the cell. -/
  key : RVec d
  /-- Cached empirical mean value vector over the cell. -/
  val : RVec d
  /-- Number of token positions covered by the cell. -/
  card : ℕ
/-- Cached-summary table invariant over a dyadic cover `B`: every emitted cell `g ∈ B` stores
the exact empirical key/value means and cardinality of `(k, y)` over `g`. -/
def SummaryValid {d : ℕ} (B : Cells) (k y : Stream d) (tab : Finset ℕ → CellSummary d) : Prop :=
  ∀ g ∈ B, tab g = ⟨meanCell k g, meanCell y g, g.card⟩
/-- Cached-summary dyadic retrieval readout reading ONLY `B.card` cached `(key, val, card)`
entries (zero raw per-token stream reads during query evaluation). -/
def cachedCoarse {d : ℕ} (B : Cells) (q : RVec d) (tab : Finset ℕ → CellSummary d) : RVec d :=
  let mass := fun g => ((tab g).card : ℝ) * Real.exp (dot q (tab g).key)
  let Z := ∑ a ∈ B, mass a
  ∑ g ∈ B, (mass g / Z) • (tab g).val
/-- Exact additive merge invariant for empirical cell means over disjoint token sets `g₁, g₂`,
allowing incremental dyadic tree construction from child summaries without re-reading raw tokens. -/
theorem meanCell_union_disjoint {d : ℕ} (s : Stream d) {g₁ g₂ : Finset ℕ} (hd : Disjoint g₁ g₂) :
    ((g₁ ∪ g₂).card : ℝ) • meanCell s (g₁ ∪ g₂) =
      (g₁.card : ℝ) • meanCell s g₁ + (g₂.card : ℝ) • meanCell s g₂ := by
  have hsum : ∀ g : Finset ℕ, (g.card : ℝ) • meanCell s g = ∑ i ∈ g, s i := fun g => by
    by_cases hg : g.card = 0
    · have he : g = ∅ := Finset.card_eq_zero.mp hg
      subst he; simp [meanCell]
    · unfold meanCell; rw [smul_smul, mul_inv_cancel₀ (Nat.cast_ne_zero.mpr hg), one_smul]
  rw [hsum, hsum, hsum, Finset.sum_union hd]
/-- Exact real-valued semantic correspondence: evaluating `cachedCoarse` over a valid cached summary
table yields the exact same real vector as `coarse` while touching `B.card` entries. -/
theorem cachedCoarse_eq_coarse {d : ℕ} (B : Cells) (q : RVec d) (k y : Stream d)
    (tab : Finset ℕ → CellSummary d) (h : SummaryValid B k y tab) :
    cachedCoarse B q tab = coarse B q k y := by
  unfold cachedCoarse coarse probCell massCell; dsimp only
  have hZ : (∑ a ∈ B, ((tab a).card : ℝ) * Real.exp (dot q (tab a).key)) =
      ∑ a ∈ B, (a.card : ℝ) * Real.exp (dot q (meanCell k a)) :=
    Finset.sum_congr rfl fun a ha => by rw [h a ha]
  rw [hZ]; exact Finset.sum_congr rfl fun g hg => by rw [h g hg]
/-- Materialized 10-cell summary of a dyadic node: `9` promoted singletons plus `1` residual cell. -/
structure NodeSummary (d : ℕ) where
  /-- Promoted singleton summaries for the first `9` positions of the dyadic block. -/
  singles : Fin 9 → CellSummary d
  /-- Residual cell summary covering the remaining `w - 9` positions of the block. -/
  rem : CellSummary d
/-- Weighted merge of two cached `CellSummary` entries (zero raw stream access). -/
def mergeCell {d : ℕ} (u v : CellSummary d) : CellSummary d :=
  let c := u.card + v.card
  ⟨((c : ℝ)⁻¹) • ((u.card : ℝ) • u.key + (v.card : ℝ) • v.key),
   ((c : ℝ)⁻¹) • ((u.card : ℝ) • u.val + (v.card : ℝ) • v.val), c⟩
/-- Leaf summary builder reading ONLY the `16` raw rows of `Ico a (a + 16)` (`16` reads, `10` writes). -/
def buildLeaf {d : ℕ} (k y : Stream d) (a : ℕ) : NodeSummary d :=
  ⟨fun i => ⟨k (a + i.val), y (a + i.val), 1⟩,
   ⟨((7 : ℝ)⁻¹) • ∑ i ∈ range 7, k (a + 9 + i), ((7 : ℝ)⁻¹) • ∑ i ∈ range 7, y (a + 9 + i), 7⟩⟩
/-- Internal parent builder combining two cached child `NodeSummary` values with ZERO stream access
(`20` cached child reads, `10` parent writes). -/
def buildParent {d : ℕ} (left right : NodeSummary d) : NodeSummary d :=
  ⟨left.singles, mergeCell left.rem
    ((List.finRange 9).foldl (fun acc i => mergeCell acc (right.singles i)) right.rem)⟩
/-- Exact node-level validity of a 10-cell summary for `Ico a (a + w)`. -/
def NodeValid {d : ℕ} (k y : Stream d) (a w : ℕ) (ns : NodeSummary d) : Prop :=
  (∀ i : Fin 9, ns.singles i = ⟨k (a + i.val), y (a + i.val), 1⟩) ∧
  ns.rem = ⟨meanCell k (Ico (a + 9) (a + w)), meanCell y (Ico (a + 9) (a + w)), w - 9⟩
private theorem mergeCell_valid {d : ℕ} (k y : Stream d) {A B : Finset ℕ} (hd : Disjoint A B)
    (u v : CellSummary d) (hu : u = ⟨meanCell k A, meanCell y A, A.card⟩)
    (hv : v = ⟨meanCell k B, meanCell y B, B.card⟩) :
    mergeCell u v = ⟨meanCell k (A ∪ B), meanCell y (A ∪ B), (A ∪ B).card⟩ := by
  subst hu; subst hv; unfold mergeCell; dsimp only
  have hc : A.card + B.card = (A ∪ B).card := (card_union_of_disjoint hd).symm
  have hmk : ∀ s : Stream d, (((A.card + B.card : ℕ) : ℝ)⁻¹) •
      ((A.card : ℝ) • meanCell s A + (B.card : ℝ) • meanCell s B) = meanCell s (A ∪ B) := fun s => by
    rw [← meanCell_union_disjoint s hd, hc]
    by_cases h0 : (A ∪ B).card = 0
    · rw [card_eq_zero.mp h0]; simp [meanCell]
    · rw [smul_smul, inv_mul_cancel₀ (Nat.cast_ne_zero.mpr h0), one_smul]
  rw [hmk k, hmk y, hc]
private theorem buildLeaf_valid {d : ℕ} (k y : Stream d) (a : ℕ) : NodeValid k y a 16 (buildLeaf k y a) := by
  refine ⟨fun _ => rfl, ?_⟩
  have hs : ∀ s : Stream d, meanCell s (Ico (a + 9) (a + 16)) = ((7 : ℝ)⁻¹) • ∑ i ∈ range 7, s (a + 9 + i) := fun s => by
    unfold meanCell; rw [show (Ico (a + 9) (a + 16)).card = 7 by rw [Nat.card_Ico]; omega,
      sum_Ico_eq_sum_range, show a + 16 - (a + 9) = 7 by omega]; norm_num
  simp [buildLeaf, hs]
private theorem buildParent_valid {d : ℕ} (k y : Stream d) {a w : ℕ} (hw : 16 ≤ w)
    {L R : NodeSummary d} (hL : NodeValid k y a w L) (hR : NodeValid k y (a + w) w R) :
    NodeValid k y a (2 * w) (buildParent L R) := by
  refine ⟨hL.1, ?_⟩; have hfold : ∀ (m : ℕ) (hm : m ≤ 9), ((List.finRange 9).take m).foldl
      (fun acc i => mergeCell acc (R.singles i)) R.rem =
      ⟨meanCell k (Ico (a + w + 9) (a + 2 * w) ∪ Ico (a + w) (a + w + m)),
       meanCell y (Ico (a + w + 9) (a + 2 * w) ∪ Ico (a + w) (a + w + m)),
       (Ico (a + w + 9) (a + 2 * w) ∪ Ico (a + w) (a + w + m)).card⟩ := by
    intro m; induction m with
    | zero =>
      intro _; have he : Ico (a + w + 9) (a + 2 * w) ∪ Ico (a + w) (a + w + 0) = Ico (a + w + 9) (a + 2 * w) := by ext x; simp
      rw [List.take_zero, List.foldl_nil, he, show (Ico (a + w + 9) (a + 2 * w)).card = w - 9 by rw [Nat.card_Ico]; omega, hR.2]
      congr 2 <;> (congr 1; omega)
    | succ m ih =>
      intro hm
      rw [show (List.finRange 9).take (m + 1) = (List.finRange 9).take m ++ [⟨m, hm⟩] by
        rw [List.take_succ_eq_append_getElem (by simp; omega)]; simp,
        List.foldl_append, List.foldl_cons, List.foldl_nil, ih (by omega), hR.1 ⟨m, hm⟩]
      have hd : Disjoint (Ico (a + w + 9) (a + 2 * w) ∪ Ico (a + w) (a + w + m)) {a + w + m} := by
        rw [disjoint_singleton_right]; simp only [mem_union, mem_Ico]; omega
      rw [show (⟨k (a + w + m), y (a + w + m), 1⟩ : CellSummary d) =
          ⟨meanCell k {a + w + m}, meanCell y {a + w + m}, ({a + w + m} : Finset ℕ).card⟩ by simp [meanCell],
        mergeCell_valid k y hd _ _ rfl rfl, show (Ico (a + w + 9) (a + 2 * w) ∪ Ico (a + w) (a + w + m)) ∪
          {a + w + m} = Ico (a + w + 9) (a + 2 * w) ∪ Ico (a + w) (a + w + (m + 1)) by
            ext x; simp only [mem_union, mem_Ico, mem_singleton]; omega]
  have h9 := hfold 9 le_rfl; rw [show (List.finRange 9).take 9 = List.finRange 9 by simp,
    show Ico (a + w + 9) (a + 2 * w) ∪ Ico (a + w) (a + w + 9) = Ico (a + w) (a + 2 * w) by
      ext x; simp only [mem_union, mem_Ico]; omega] at h9
  have hLrem : L.rem = ⟨meanCell k (Ico (a + 9) (a + w)), meanCell y (Ico (a + 9) (a + w)),
      (Ico (a + 9) (a + w)).card⟩ := by rw [hL.2, Nat.card_Ico]; congr 1; omega
  have hdLR : Disjoint (Ico (a + 9) (a + w)) (Ico (a + w) (a + 2 * w)) := by
    rw [Finset.disjoint_left]; intro x hx1 hx2; simp only [mem_Ico] at hx1 hx2; omega
  dsimp only [buildParent]; rw [mergeCell_valid k y hdLR _ _ hLrem h9,
    show Ico (a + 9) (a + w) ∪ Ico (a + w) (a + 2 * w) = Ico (a + 9) (a + 2 * w) by
      ext x; simp only [mem_union, mem_Ico]; omega, show (Ico (a + 9) (a + 2 * w)).card = 2 * w - 9 by rw [Nat.card_Ico]; omega]
/-- `firstNine` selects the first `9` indices `Ico a (a + 9)` of any interval `Ico a (a + w)` (`16 ≤ w`). -/
theorem firstNine_Ico (a w : ℕ) (hw : 16 ≤ w) : firstNine (Ico a (a + w)) = Ico a (a + 9) := by
  have hsort : (Ico a (a + w)).sort (· ≤ ·) = List.range' a w := by
    apply List.Perm.eq_of_pairwise (fun _ _ _ _ h1 h2 => le_antisymm h1 h2)
      (Finset.pairwise_sort (Ico a (a + w)) (· ≤ ·))
      ((List.pairwise_lt_range' (s := a) (n := w)).imp fun h => le_of_lt h)
    rw [List.perm_ext_iff_of_nodup (sort_nodup ..) (List.nodup_range' ..)]
    intro x; simp only [mem_sort, mem_Ico, List.mem_range']
    exact ⟨fun ⟨h1, h2⟩ => ⟨x - a, by omega, by omega⟩, fun ⟨i, hi, he⟩ => by omega⟩
  have htake : (List.range' a w).take 9 = List.range' a 9 := List.ext_getElem (by simp; omega) (fun _ _ _ => by simp)
  unfold firstNine; rw [hsort, htake]; ext x; simp only [List.mem_toFinset, List.mem_range', mem_Ico]
  exact ⟨fun ⟨i, hi, he⟩ => by omega, fun ⟨h1, h2⟩ => ⟨x - a, by omega, by omega⟩⟩
/-- Persistent cached dyadic summary tree state with cumulative closure read/write counters. -/
structure DyadicState (d : ℕ) where
  /-- Current causal sequence length `T`. -/
  len : ℕ
  /-- Stored completed dyadic node summaries indexed by `(level, blockIdx)` (including dormant parents). -/
  node : ℕ → ℕ → Option (NodeSummary d)
  /-- Cumulative KV/summary row reads performed by incremental node closures up to `len`. -/
  buildReads : ℕ
  /-- Cumulative summary cells written by incremental node closures up to `len`. -/
  buildWrites : ℕ
/-- Empty initial persistent dyadic tree state at `T = 0`. -/
def initTree {d : ℕ} : DyadicState d := ⟨0, fun _ _ => none, 0, 0⟩
private def setNode {d : ℕ} (nd : ℕ → ℕ → Option (NodeSummary d)) (ℓ idx : ℕ) (ns : NodeSummary d) :
    ℕ → ℕ → Option (NodeSummary d) := fun ℓ' idx' => if ℓ' = ℓ ∧ idx' = idx then some ns else nd ℓ' idx'
private def closeParents {d : ℕ} (p0 : ℕ) : ℕ → DyadicState d → DyadicState d
  | 0, st => st
  | k + 1, st =>
    let st' := closeParents p0 k st; let ℓ := k + 1
    if p0 / 2 ^ ℓ < (p0 + 1) / 2 ^ ℓ then
      let idx := p0 / 2 ^ ℓ
      match st'.node k (2 * idx), st'.node k (2 * idx + 1) with
      | some L, some R => ⟨st'.len, setNode st'.node ℓ idx (buildParent L R), st'.buildReads + 20, st'.buildWrites + 10⟩
      | _, _ => st'
    else st'
/-- Incremental one-token dyadic tree update (`0` reads/writes when no page closes; `16` leaf + `20`
cached parent reads and `10` writes per closed node when a page closes). -/
def stepTree {d : ℕ} (k y : Stream d) (st : DyadicState d) : DyadicState d :=
  let T := st.len; let p0 := pages T
  if p0 = pages (T + 1) then { st with len := T + 1 }
  else closeParents p0 (depth (T + 1) - 1)
    ⟨T + 1, setNode st.node 0 p0 (buildLeaf k y (4 + 16 * p0)), st.buildReads + 16, st.buildWrites + 10⟩
/-- Persistent dyadic tree state obtained by running `T` incremental `stepTree` transitions from `initTree`. -/
def runTree {d : ℕ} (k y : Stream d) : ℕ → DyadicState d
  | 0 => initTree | T + 1 => stepTree k y (runTree k y T)
/-- Persistent tree-wide validity covering EVERY completed node `(ℓ, idx)` with `idx < pages st.len / 2^ℓ`
(including all dormant parents) plus exact cumulative closure read/write bounds. -/
def TreeValid {d : ℕ} (k y : Stream d) (st : DyadicState d) : Prop :=
  (∀ ℓ idx, idx < pages st.len / 2 ^ ℓ →
    ∃ ns, st.node ℓ idx = some ns ∧ NodeValid k y (4 + (16 * 2 ^ ℓ) * idx) (16 * 2 ^ ℓ) ns) ∧
  st.buildReads ≤ 20 * built (depth st.len) st.len ∧ st.buildWrites = 10 * built (depth st.len) st.len
private theorem slots_eq_sum (d n : ℕ) : slots d n = ∑ ℓ ∈ range d, n / 2 ^ ℓ := by
  induction d generalizing n with
  | zero => simp [slots]
  | succ d ih =>
    rw [slots, ih (n / 2), sum_range_succ']; simp only [pow_zero, Nat.div_one, add_comm]
    congr 1; apply sum_congr rfl; intro ℓ _; rw [Nat.div_div_eq_div_mul, pow_succ']
private theorem pages_lt_pow_depth (m : ℕ) : pages m < 2 ^ depth m :=
  lt_of_le_of_lt (by unfold pages; omega : pages m ≤ m / 16) (Nat.lt_pow_succ_log_self (by decide : 1 < 2) _)
private theorem div_pow_succ_step (p0 ℓ : ℕ) :
    (p0 + 1) / 2 ^ ℓ = p0 / 2 ^ ℓ + if p0 / 2 ^ ℓ < (p0 + 1) / 2 ^ ℓ then 1 else 0 := by
  have hle : p0 / 2 ^ ℓ ≤ (p0 + 1) / 2 ^ ℓ := Nat.div_le_div_right (Nat.le_succ p0)
  have hup : (p0 + 1) / 2 ^ ℓ ≤ p0 / 2 ^ ℓ + 1 := by
    have hpos : 0 < 2 ^ ℓ := Nat.pow_pos (by decide); rw [Nat.div_le_iff_le_mul_add_pred hpos]
    have hdm := Nat.div_add_mod p0 (2 ^ ℓ); have hml := Nat.mod_lt p0 hpos; nlinarith
  split_ifs <;> omega
private theorem closeParents_props {d : ℕ} (k y : Stream d) (p0 m : ℕ) (st0 : DyadicState d)
    (h0 : ∀ ℓ idx, (ℓ ≤ 0 → idx < (p0 + 1) / 2 ^ ℓ) → (0 < ℓ → idx < p0 / 2 ^ ℓ) →
      ∃ ns, st0.node ℓ idx = some ns ∧ NodeValid k y (4 + (16 * 2 ^ ℓ) * idx) (16 * 2 ^ ℓ) ns) :
    let st := closeParents p0 m st0
    st.len = st0.len ∧ (∀ ℓ idx, (ℓ ≤ m → idx < (p0 + 1) / 2 ^ ℓ) → (m < ℓ → idx < p0 / 2 ^ ℓ) →
      ∃ ns, st.node ℓ idx = some ns ∧ NodeValid k y (4 + (16 * 2 ^ ℓ) * idx) (16 * 2 ^ ℓ) ns) ∧
    st.buildReads = st0.buildReads + 20 * ∑ j ∈ range m, (if p0 / 2 ^ (j + 1) < (p0 + 1) / 2 ^ (j + 1) then 1 else 0) ∧
    st.buildWrites = st0.buildWrites + 10 * ∑ j ∈ range m, (if p0 / 2 ^ (j + 1) < (p0 + 1) / 2 ^ (j + 1) then 1 else 0) := by
  induction m with
  | zero => exact ⟨rfl, h0, by simp [closeParents], by simp [closeParents]⟩
  | succ m ih =>
    obtain ⟨hlen, hinv, hr, hw⟩ := ih; dsimp only [closeParents]
    by_cases hstep : p0 / 2 ^ (m + 1) < (p0 + 1) / 2 ^ (m + 1)
    · have hdiv := div_pow_succ_step p0 (m + 1); rw [ite_eq_left hstep] at hdiv
      have hidx : 2 * (p0 / 2 ^ (m + 1)) + 1 < (p0 + 1) / 2 ^ m := by
        have h1 : (p0 + 1) / 2 ^ (m + 1) = ((p0 + 1) / 2 ^ m) / 2 := (by rw [Nat.div_div_eq_div_mul, pow_succ]); omega
      obtain ⟨L, hLget, hLval⟩ := hinv m (2 * (p0 / 2 ^ (m + 1))) (fun _ => by omega) (fun hm => by omega)
      obtain ⟨R, hRget, hRval⟩ := hinv m (2 * (p0 / 2 ^ (m + 1)) + 1) (fun _ => hidx) (fun hm => by omega)
      rw [ite_eq_left hstep, hLget, hRget]; refine ⟨hlen, ?_, by rw [sum_range_succ, ite_eq_left hstep, hr]; ring,
        by rw [sum_range_succ, ite_eq_left hstep, hw]; ring⟩
      intro ℓ idx hle hgt
      by_cases heq : ℓ = m + 1 ∧ idx = p0 / 2 ^ (m + 1)
      · rcases heq with ⟨rfl, rfl⟩; refine ⟨buildParent L R, by simp [setNode], ?_⟩
        have hP := buildParent_valid k y (Nat.le_mul_of_pos_right 16 (Nat.pow_pos (by decide))) hLval
          (by rw [show 4 + 16 * 2 ^ m * (2 * (p0 / 2 ^ (m + 1))) + 16 * 2 ^ m =
            4 + 16 * 2 ^ m * (2 * (p0 / 2 ^ (m + 1)) + 1) by ring]; exact hRval)
        rw [show 2 * (16 * 2 ^ m) = 16 * 2 ^ (m + 1) by rw [pow_succ]; ring,
          show 4 + 16 * 2 ^ m * (2 * (p0 / 2 ^ (m + 1))) = 4 + 16 * 2 ^ (m + 1) * (p0 / 2 ^ (m + 1)) by rw [pow_succ]; ring] at hP
        exact hP
      · obtain ⟨ns, hget, hval⟩ := hinv ℓ idx (fun h1 => hle (by omega)) (fun h1 => by
          by_cases hlm : ℓ = m + 1
          · subst hlm; have := hle le_rfl; have : idx ≠ p0 / 2 ^ (m + 1) := fun h => heq ⟨rfl, h⟩; omega
          · exact hgt (by omega))
        exact ⟨ns, by simp [setNode, heq, hget], hval⟩
    · rw [ite_eq_right hstep]; have hdiv := div_pow_succ_step p0 (m + 1); rw [ite_eq_right hstep, add_zero] at hdiv
      refine ⟨hlen, fun ℓ idx hle hgt => hinv ℓ idx (fun h1 => hle (by omega)) (fun h1 => by
        by_cases hlm : ℓ = m + 1
        · subst hlm; rw [← hdiv]; exact hle le_rfl
        · exact hgt (by omega)), by rw [sum_range_succ, ite_eq_right hstep, hr]; ring,
        by rw [sum_range_succ, ite_eq_right hstep, hw]; ring⟩
/-- Inductive preservation and exact per-step closure read/write bounds for `stepTree`. -/
theorem stepTree_valid {d : ℕ} (k y : Stream d) (st : DyadicState d) (hv : TreeValid k y st) :
    TreeValid k y (stepTree k y st) ∧ (stepTree k y st).len = st.len + 1 ∧
    (stepTree k y st).buildReads - st.buildReads ≤ 20 * closes (st.len + 1) ∧
    (stepTree k y st).buildWrites - st.buildWrites = 10 * closes (st.len + 1) := by
  obtain ⟨hinv, hr, hw⟩ := hv; have hdepth : 0 < depth (st.len + 1) := by unfold depth; omega
  have hble : built (depth st.len) st.len = built (depth (st.len + 1)) st.len := by
    have h1 := pages_lt_pow_depth st.len
    have h2 : pages st.len < 2 ^ depth (st.len + 1) :=
      lt_of_le_of_lt (by unfold pages; omega) (pages_lt_pow_depth (st.len + 1))
    have aux : ∀ dm, pages st.len < 2 ^ dm → dm ≤ max (depth st.len) (depth (st.len + 1)) →
        built dm st.len = ∑ ℓ ∈ range (max (depth st.len) (depth (st.len + 1))), pages st.len / 2 ^ ℓ := fun dm hd hle => by
      unfold built; rw [slots_eq_sum, ← sum_subset (range_mono hle)]; intro ℓ hℓ hnot; simp only [mem_range] at hℓ hnot
      exact Nat.div_eq_of_lt (lt_of_lt_of_le hd (Nat.pow_le_pow_right (by decide) (by omega)))
    exact (aux _ h1 (le_max_left _ _)).trans (aux _ h2 (le_max_right _ _)).symm
  have hcls : closes (st.len + 1) = built (depth (st.len + 1)) (st.len + 1) - built (depth (st.len + 1)) st.len := by
    unfold closes closures; simp
  have hmon : built (depth (st.len + 1)) st.len ≤ built (depth (st.len + 1)) (st.len + 1) := (decode (depth (st.len + 1)) st.len).1
  unfold stepTree; dsimp only
  by_cases hp : pages st.len = pages (st.len + 1)
  · rw [ite_eq_left hp]; have hbeq : built (depth (st.len + 1)) (st.len + 1) = built (depth (st.len + 1)) st.len := by unfold built; rw [hp]
    refine ⟨⟨fun ℓ idx hi => by rw [← hp] at hi; exact hinv ℓ idx hi,
      by dsimp only; rw [hbeq, ← hble]; exact hr, by dsimp only; rw [hbeq, ← hble]; exact hw⟩,
      rfl, by dsimp only; omega, by dsimp only; omega⟩
  · rw [ite_eq_right hp]; have hp1 : pages (st.len + 1) = pages st.len + 1 := by unfold pages at hp ⊢; omega
    set st0 : DyadicState d := ⟨st.len + 1, setNode st.node 0 (pages st.len) (buildLeaf k y (4 + 16 * pages st.len)),
      st.buildReads + 16, st.buildWrites + 10⟩
    have h0 : ∀ ℓ idx, (ℓ ≤ 0 → idx < (pages st.len + 1) / 2 ^ ℓ) → (0 < ℓ → idx < pages st.len / 2 ^ ℓ) →
        ∃ ns, st0.node ℓ idx = some ns ∧ NodeValid k y (4 + (16 * 2 ^ ℓ) * idx) (16 * 2 ^ ℓ) ns := by
      intro ℓ idx hle hgt; by_cases heq : ℓ = 0 ∧ idx = pages st.len
      · rcases heq with ⟨rfl, rfl⟩
        exact ⟨buildLeaf k y (4 + 16 * pages st.len), by simp [st0, setNode], by simpa using buildLeaf_valid k y (4 + 16 * pages st.len)⟩
      · have hi : idx < pages st.len / 2 ^ ℓ := by
          by_cases hl0 : ℓ = 0
          · subst hl0; have := hle le_rfl; simp at this; have : idx ≠ pages st.len := fun h => heq ⟨rfl, h⟩; omega
          · exact hgt (by omega)
        obtain ⟨ns, hget, hval⟩ := hinv ℓ idx hi; exact ⟨ns, by simp [st0, setNode, heq, hget], hval⟩
    obtain ⟨hlen, hinv', hr', hw'⟩ := closeParents_props k y (pages st.len) (depth (st.len + 1) - 1) st0 h0
    have hsum_cls : 1 + ∑ j ∈ range (depth (st.len + 1) - 1),
        (if pages st.len / 2 ^ (j + 1) < (pages st.len + 1) / 2 ^ (j + 1) then 1 else 0) = closes (st.len + 1) := by
      rw [hcls]; unfold built; rw [slots_eq_sum, slots_eq_sum, hp1]
      conv_rhs => rw [show depth (st.len + 1) = (depth (st.len + 1) - 1) + 1 by omega, sum_range_succ', sum_range_succ']
      simp only [pow_zero, Nat.div_one]
      have hsub : ∀ m, (∑ j ∈ range m, (pages st.len + 1) / 2 ^ (j + 1)) - (∑ j ∈ range m, pages st.len / 2 ^ (j + 1)) =
          ∑ j ∈ range m, (if pages st.len / 2 ^ (j + 1) < (pages st.len + 1) / 2 ^ (j + 1) then 1 else 0) := fun m => by
        induction m with
        | zero => simp
        | succ m ihm =>
          rw [sum_range_succ, sum_range_succ, sum_range_succ]
          have : ∑ j ∈ range m, pages st.len / 2 ^ (j + 1) ≤ ∑ j ∈ range m, (pages st.len + 1) / 2 ^ (j + 1) :=
            sum_le_sum fun j _ => Nat.div_le_div_right (Nat.le_succ _)
          have := div_pow_succ_step (pages st.len) (m + 1); omega
      have : ∑ j ∈ range (depth (st.len + 1) - 1), pages st.len / 2 ^ (j + 1) ≤
          ∑ j ∈ range (depth (st.len + 1) - 1), (pages st.len + 1) / 2 ^ (j + 1) :=
        sum_le_sum fun j _ => Nat.div_le_div_right (Nat.le_succ _)
      have := hsub (depth (st.len + 1) - 1); omega
    have hlen' : (closeParents (pages st.len) (depth (st.len + 1) - 1) st0).len = st.len + 1 := hlen
    have hr0 : st0.buildReads = st.buildReads + 16 := rfl; have hw0 : st0.buildWrites = st.buildWrites + 10 := rfl
    refine ⟨⟨fun ℓ idx hi => by
        rw [hlen', hp1] at hi; apply hinv' ℓ idx (fun _ => hi); intro hgt
        have h0div : (pages st.len + 1) / 2 ^ ℓ = 0 :=
          Nat.div_eq_of_lt (lt_of_lt_of_le (hp1 ▸ pages_lt_pow_depth (st.len + 1)) (Nat.pow_le_pow_right (by decide) (by omega)))
        omega,
      by rw [hlen', hr', hr0]; omega, by rw [hlen', hw', hw0]; omega⟩, hlen',
      by rw [hr', hr0]; omega, by rw [hw', hw0]; omega⟩
/-- Inductive soundness of `runTree` across every sequence length `T : ℕ`. -/
theorem runTree_valid {d : ℕ} (k y : Stream d) (T : ℕ) : TreeValid k y (runTree k y T) ∧ (runTree k y T).len = T := by
  induction T with
  | zero => exact ⟨⟨fun _ _ hi => by simp [runTree, initTree, pages] at hi,
      by simp [runTree, initTree, built, slots, depth, pages], by simp [runTree, initTree, built, slots, depth, pages]⟩, rfl⟩
  | succ T ih => have h := stepTree_valid k y (runTree k y T) ih.1; exact ⟨h.1, by rw [runTree, h.2.1, ih.2]⟩
private def nodeEntries {d : ℕ} (ns : NodeSummary d) : List (CellSummary d) := (List.finRange 9).map ns.singles ++ [ns.rem]
/-- Pure cache-only collector over remote wide blocks (takes NO raw streams `(k, y)`). -/
def collectWide {d : ℕ} (nd : ℕ → ℕ → Option (NodeSummary d)) (ℓ start : ℕ) : ℕ → List (CellSummary d)
  | 0 => [] | m + 1 => collectWide nd ℓ start m ++ match nd ℓ (start + m) with
      | some ns => nodeEntries ns | none => List.replicate 10 ⟨0, 0, 0⟩
/-- Pure cache-only collector over all emitted remote dyadic nodes (takes NO raw streams `(k, y)`). -/
def collectCut {d : ℕ} (nd : ℕ → ℕ → Option (NodeSummary d)) (ℓ : ℕ) : ℕ → ℕ → List (CellSummary d)
  | 0, _ => [] | dm + 1, n => collectCut nd (ℓ + 1) dm (older n) ++ collectWide nd ℓ (2 * older n) (keep n)
/-- Complete query entry list combining raw sinks, cache-only remote summaries (`collectCut`), and raw local window. -/
def queryEntries {d : ℕ} (st : DyadicState d) (k y : Stream d) : List (CellSummary d) :=
  (List.range (sinks st.len)).map (fun i => ⟨k i, y i, 1⟩) ++ collectCut st.node 0 (depth st.len) (pages st.len) ++
  (List.range (st.len - last 0 st.len)).map (fun i => ⟨k (last 0 st.len + i), y (last 0 st.len + i), 1⟩)
/-- Single-pass cached dyadic retrieval readout over `queryEntries st k y`, computing each
`(card * exp (dot q key), val)` pair once before summing `Z` and normalizing. -/
def queryTree {d : ℕ} (st : DyadicState d) (k y : Stream d) (q : RVec d) : RVec d :=
  let weighted := (queryEntries st k y).map fun e => ((e.card : ℝ) * Real.exp (dot q e.key), e.val)
  let Z := (weighted.map Prod.fst).sum; (weighted.map fun p => (p.1 / Z) • p.2).sum
/-- Exact query read count: `queryEntries` always contains exactly `cost st.len` cells. -/
theorem queryEntries_length {d : ℕ} (st : DyadicState d) (k y : Stream d) : (queryEntries st k y).length = cost st.len := by
  have hw : ∀ (nd : ℕ → ℕ → Option (NodeSummary d)) ℓ s m, (collectWide nd ℓ s m).length = 10 * m := fun nd ℓ s m => by
    induction m with | zero => rfl | succ m ih => simp only [collectWide, List.length_append, ih]; cases nd ℓ (s + m) <;> (simp [nodeEntries]; omega)
  have hc : ∀ (nd : ℕ → ℕ → Option (NodeSummary d)) ℓ dm n, (collectCut nd ℓ dm n).length = 10 * nodes dm n := fun nd ℓ dm => by
    induction dm generalizing ℓ with | zero => intro _; rfl | succ dm ih => intro n; simp only [collectCut, List.length_append, ih, hw, nodes]; ring
  unfold queryEntries cost last; simp [hc, add_assoc]
private def Matches {d : ℕ} (k y : Stream d) (L : List (CellSummary d)) (B : Cells) : Prop :=
  ∃ cells : List (Finset ℕ), cells.Nodup ∧ cells.toFinset = B ∧ L = cells.map (fun g => ⟨meanCell k g, meanCell y g, g.card⟩)
private theorem matches_append {d : ℕ} {k y : Stream d} {L1 L2 : List (CellSummary d)} {B1 B2 : Cells}
    (h1 : Matches k y L1 B1) (h2 : Matches k y L2 B2) (hd : Disjoint B1 B2) : Matches k y (L1 ++ L2) (B1 ∪ B2) := by
  obtain ⟨c1, hn1, ht1, hm1⟩ := h1; obtain ⟨c2, hn2, ht2, hm2⟩ := h2
  refine ⟨c1 ++ c2, List.nodup_append.mpr ⟨hn1, hn2, fun g hg1 _ hg2 he => by
    subst he; exact Finset.disjoint_left.mp hd (ht1 ▸ List.mem_toFinset.mpr hg1) (ht2 ▸ List.mem_toFinset.mpr hg2)⟩,
    by simp [ht1, ht2], by simp [hm1, hm2]⟩
private theorem matches_atoms {d : ℕ} (k y : Stream d) (a m : ℕ) :
    Matches k y ((List.range m).map fun i => ⟨k (a + i), y (a + i), 1⟩) (atoms (Ico a (a + m))) := by
  refine ⟨(List.range m).map (fun i => {a + i}), List.nodup_range.map fun _ _ h => by have := singleton_injective h; omega, ?_,
    by simp [List.map_map, Function.comp_def, meanCell]⟩
  ext g; simp only [List.mem_toFinset, List.mem_map, List.mem_range, atoms, mem_image, mem_Ico]
  exact ⟨fun ⟨i, hi, he⟩ => ⟨a + i, ⟨by omega, by omega⟩, he⟩,
    fun ⟨x, ⟨h1, h2⟩, he⟩ => ⟨x - a, by omega, by simpa [show a + (x - a) = x by omega] using he⟩⟩
private theorem cells_disjoint_of_Ico {B1 B2 : Cells} {a1 b1 a2 b2 n1 n2 : ℕ}
    (h1 : Cover B1 (Ico a1 b1) n1) (h2 : Cover B2 (Ico a2 b2) n2) (hle : b1 ≤ a2) : Disjoint B1 B2 := by
  rw [Finset.disjoint_left]; intro g hg1 hg2; obtain ⟨x, hx⟩ := h1.live g hg1
  have := mem_Ico.mp (h1.inside g hg1 hx); have := mem_Ico.mp (h2.inside g hg2 hx); omega
private theorem matches_node {d : ℕ} {k y : Stream d} {a w : ℕ} (hw : 16 ≤ w) {ns : NodeSummary d}
    (hns : NodeValid k y a w ns) : Matches k y (nodeEntries ns) (piece firstNine (Ico a (a + w))) := by
  have hfn := firstNine_Ico a w hw
  have hdiff : Ico a (a + w) \ firstNine (Ico a (a + w)) = Ico (a + 9) (a + w) := by
    rw [hfn]; ext x; simp only [Finset.mem_sdiff, mem_Ico]; omega
  refine ⟨(List.finRange 9).map (fun i => {a + i.val}) ++ [Ico (a + 9) (a + w)],
    List.nodup_append.mpr ⟨(List.nodup_finRange 9).map fun i j h => Fin.ext (by have := singleton_injective h; omega),
      List.nodup_singleton _, fun g hg1 _ hg2 he => by
        subst he; obtain ⟨i, _, hi⟩ := List.mem_map.mp hg1; rw [List.mem_singleton] at hg2; rw [← hi] at hg2
        have := congrArg Finset.card hg2; rw [card_singleton, Nat.card_Ico] at this; omega⟩, ?_, ?_⟩
  · unfold piece; rw [hdiff, hfn]; ext g
    simp only [List.mem_toFinset, List.mem_append, List.mem_map, List.mem_finRange, true_and,
      List.mem_singleton, mem_union, atoms, mem_image, mem_Ico, mem_singleton]
    exact ⟨fun h => h.elim (fun ⟨i, hi⟩ => Or.inl ⟨a + i.val, ⟨by omega, by omega⟩, hi⟩) Or.inr,
      fun h => h.elim (fun ⟨x, ⟨h1, h2⟩, hx⟩ => Or.inl ⟨⟨x - a, by omega⟩, by simpa [show a + (x - a) = x by omega] using hx⟩) Or.inr⟩
  · simp only [nodeEntries, List.map_append, List.map_map, List.map_cons, List.map_nil, Function.comp_def]; congr 1
    · exact List.map_congr_left fun i _ => by rw [hns.1 i]; simp [meanCell]
    · simp only [List.cons.injEq, and_true]; rw [hns.2]; congr 1; rw [Nat.card_Ico]; omega
/-- Exact real-valued equivalence between persistent cache-only `queryTree` and direct `coarse`. -/
theorem queryTree_eq_coarse {d : ℕ} (k y : Stream d) (st : DyadicState d) (hv : TreeValid k y st) (q : RVec d) :
    queryTree st k y q = coarse (groups firstNine 0 st.len) q k y := by
  have hwide : ∀ ℓ s m, s + m ≤ pages st.len / 2 ^ ℓ → Matches k y (collectWide st.node ℓ s m)
      (wide firstNine (4 + (16 * 2 ^ ℓ) * s) (16 * 2 ^ ℓ) m) := fun ℓ s m => by
    induction m with
    | zero => intro _; exact ⟨[], List.nodup_nil, rfl, rfl⟩
    | succ m ih =>
      intro hb; have hw16 : 16 ≤ 16 * 2 ^ ℓ := Nat.le_mul_of_pos_right 16 (Nat.pow_pos (by decide))
      obtain ⟨ns, hget, hval⟩ := hv.1 ℓ (s + m) (by omega)
      have h2 : Matches k y (nodeEntries ns) (piece firstNine (Ico (4 + 16 * 2 ^ ℓ * s + 16 * 2 ^ ℓ * m)
          (4 + 16 * 2 ^ ℓ * s + 16 * 2 ^ ℓ * (m + 1)))) := by
        rw [show 4 + 16 * 2 ^ ℓ * s + 16 * 2 ^ ℓ * m = 4 + 16 * 2 ^ ℓ * (s + m) by ring,
          show 4 + 16 * 2 ^ ℓ * s + 16 * 2 ^ ℓ * (m + 1) = 4 + 16 * 2 ^ ℓ * (s + m) + 16 * 2 ^ ℓ by ring]
        exact matches_node hw16 hval
      simp only [collectWide, hget, wide]
      exact matches_append (ih (by omega)) h2 (cells_disjoint_of_Ico (wide_cover EX01.1 _ _ _ hw16)
        (piece_cover EX01.1 _ (by
          rw [Nat.card_Ico, show 4 + 16 * 2 ^ ℓ * s + 16 * 2 ^ ℓ * (m + 1) =
            (4 + 16 * 2 ^ ℓ * s + 16 * 2 ^ ℓ * m) + 16 * 2 ^ ℓ by ring, Nat.add_sub_cancel_left]; exact hw16)) le_rfl)
  have hcut_aux : ∀ dm ℓ n, n ≤ pages st.len / 2 ^ ℓ → n < 2 ^ dm →
      Matches k y (collectCut st.node ℓ dm n) (cut firstNine 4 dm (16 * 2 ^ ℓ) n) := fun dm => by
    induction dm with
    | zero => intro _ _ _ _; exact ⟨[], List.nodup_nil, rfl, rfl⟩
    | succ dm ih =>
      intro ℓ n hle hn
      have hold_le : older n ≤ pages st.len / 2 ^ (ℓ + 1) := by
        have h2 : n / 2 ≤ (pages st.len / 2 ^ ℓ) / 2 := Nat.div_le_div_right hle
        rw [Nat.div_div_eq_div_mul, ← pow_succ] at h2; unfold older; omega
      have hold_lt : older n < 2 ^ dm := by unfold older; rw [pow_succ] at hn; omega
      have h1 : Matches k y (collectCut st.node (ℓ + 1) dm (older n)) (cut firstNine 4 dm (16 * 2 ^ ℓ * 2) (older n)) := by
        rw [show 16 * 2 ^ ℓ * 2 = 16 * 2 ^ (ℓ + 1) by rw [pow_succ]; ring]; exact ih (ℓ + 1) (older n) hold_le hold_lt
      have h2 := hwide ℓ (2 * older n) (keep n) (by unfold keep older; omega)
      rw [show 4 + 16 * 2 ^ ℓ * (2 * older n) = 4 + 16 * 2 ^ ℓ * 2 * older n by ring] at h2
      have hw16 : 16 ≤ 16 * 2 ^ ℓ := Nat.le_mul_of_pos_right 16 (Nat.pow_pos (by decide))
      exact matches_append h1 h2 (cells_disjoint_of_Ico
        (cut_cover EX01.1 4 dm (16 * 2 ^ ℓ * 2) (older n) (by omega) hold_lt) (wide_cover EX01.1 _ _ _ hw16) le_rfl)
  have hcut : Matches k y (collectCut st.node 0 (depth st.len) (pages st.len))
      (cut firstNine (0 + sinks st.len) (depth st.len) 16 (pages st.len)) := by
    by_cases hp : pages st.len = 0
    · have h0 : ∀ dm ℓ, collectCut st.node ℓ dm 0 = [] := fun dm => by
        induction dm with | zero => intro _; rfl | succ dm ih => intro ℓ; simp [collectCut, older, keep, collectWide, ih]
      have hnd0 : ∀ dm, nodes dm 0 = 0 := fun dm => by
        induction dm with | zero => rfl | succ dm ih => simp [nodes, older, keep, ih]
      have hc0 : cut firstNine (0 + sinks st.len) (depth st.len) 16 0 = ∅ :=
        card_eq_zero.mp (by rw [(cut_cover EX01.1 (0 + sinks st.len) (depth st.len) 16 0 (by decide)
          (by rw [← hp]; exact pages_lt_pow_depth st.len)).size, hnd0, mul_zero])
      rw [hp, h0, hc0]; exact ⟨[], List.nodup_nil, rfl, rfl⟩
    · rw [show 0 + sinks st.len = 4 by unfold sinks; unfold pages at hp; omega]
      simpa using hcut_aux (depth st.len) 0 (pages st.len) (by simp) (pages_lt_pow_depth st.len)
  have hm : Matches k y (queryEntries st k y) (groups firstNine 0 st.len) := by
    have hsinks : Matches k y ((List.range (sinks st.len)).map fun i => ⟨k i, y i, 1⟩)
        (atoms (Ico 0 (0 + sinks st.len))) := by
      have hma := matches_atoms k y 0 (sinks st.len); simp only [zero_add] at hma ⊢; exact hma
    have hm1 := matches_append hsinks hcut
      (cells_disjoint_of_Ico (atoms_cover _) (cut_cover EX01.1 _ _ _ _ (by decide) (pages_lt_pow_depth st.len)) le_rfl)
    have hloc : Matches k y ((List.range (st.len - last 0 st.len)).map fun i => ⟨k (last 0 st.len + i), y (last 0 st.len + i), 1⟩)
        (atoms (Ico (last 0 st.len) (0 + st.len))) := by
      have he : last 0 st.len + (st.len - last 0 st.len) = 0 + st.len := by unfold last sinks pages; omega
      have hma := matches_atoms k y (last 0 st.len) (st.len - last 0 st.len); rw [he] at hma; exact hma
    exact matches_append hm1 hloc (cells_disjoint_of_Ico ((atoms_cover (Ico 0 (0 + sinks st.len))).adj
      (cut_cover EX01.1 (0 + sinks st.len) (depth st.len) 16 (pages st.len) (by decide) (pages_lt_pow_depth st.len))
      (by omega) (by omega)) (atoms_cover _) (by unfold last; omega))
  obtain ⟨cells, hnd, hto, hmap⟩ := hm; unfold queryTree; dsimp only; rw [hmap]
  simp only [List.map_map, Function.comp_def]
  rw [← List.sum_toFinset _ hnd, ← List.sum_toFinset _ hnd, ← hto]; rfl
/-- Single-pass shared-mass full-attention readout over `[0, T)`, computing each `(exp (dot q (k i)), y i)` once. -/
def exactReadFast {d : ℕ} (T : ℕ) (q : RVec d) (k y : Stream d) : RVec d :=
  let w := (List.range T).map fun i => (Real.exp (dot q (k i)), y i)
  let Z := (w.map Prod.fst).sum; (w.map fun p => (p.1 / Z) • p.2).sum
/-- Exact real-valued equivalence between single-pass shared-mass `exactReadFast` and `exactRead`. -/
theorem exactReadFast_eq_exactRead {d : ℕ} (T : ℕ) (q : RVec d) (k y : Stream d) :
    exactReadFast T q k y = exactRead T q k y := by
  unfold exactReadFast exactRead alpha; dsimp only; simp only [List.map_map, Function.comp_def]
  rw [← List.sum_toFinset _ List.nodup_range, ← List.sum_toFinset _ List.nodup_range, List.toFinset_range]
/-- Shared-score, hoisted-encoder MoE evaluator: computes router scores `sc` once for both top-`k`
selection and routing weights, hoists `lin (B.enc h) x` once outside the active-expert sum, and skips `+ 0` when `b.shared = 0`. -/
def expertsRunFast {d : ℕ} {b : Bank} (B : Experts d b) (x : RVec d) : RVec d :=
  let rw : (Fin b.live ↪ Fin b.experts) × RVec b.live :=
    if h : b.experts = 1 then (Fin.castLEEmb B.liveLe, fun _ => 1)
    else let sc := lin (B.router h) x; let r := topKEmb B.liveLe sc; (r, fun i => routeGate (sc (r i)))
  let routed := if h : b.latent = d then let z := castVec h.symm x; castVec h (∑ i, rw.2 i • (B.routed (rw.1 i)).run z)
    else let z := lin (B.enc h) x; lin (B.dec h) (∑ i, rw.2 i • (B.routed (rw.1 i)).run z)
  if b.shared = 0 then routed else routed + ∑ i, (B.shared i).run x
/-- Exact real-valued equivalence between shared-score/hoisted-encoder `expertsRunFast` and `Experts.run`. -/
theorem expertsRunFast_eq_run {d : ℕ} {b : Bank} (B : Experts d b) (x : RVec d) :
    expertsRunFast B x = B.run x := by
  unfold expertsRunFast Experts.run Experts.weight
  by_cases hs : b.shared = 0 <;> by_cases he : b.experts = 1 <;> by_cases hl : b.latent = d <;> simp [Experts.route, he, hl, hs]
/-- Filtered external-table injection summing only tables scheduled at mixer clock `j` (zero static-zero placeholders). -/
def injectionFiltered {d v : ℕ} (xs : List (Memory d v)) (j : ℕ) (c : Context v) (t : ℕ) : RVec d :=
  match (xs.filter fun A => decide (A.spec.layer = j)).map fun A => A.lookup c t with
  | [] => 0 | a :: rest => rest.foldl (· + ·) a
private theorem foldl_add_eq_sum {α : Type*} [AddCommMonoid α] (a : α) (l : List α) :
    l.foldl (· + ·) a = a + l.sum := by
  induction l generalizing a with | nil => simp | cons x xs ih => simp [List.foldl_cons, ih, add_assoc]
/-- Exact equivalence between filtered `injectionFiltered` and `injection`. -/
theorem injectionFiltered_eq {d v : ℕ} (xs : List (Memory d v)) (j : ℕ) (c : Context v) (t : ℕ) :
    injectionFiltered xs j c t = injection xs j c t := by
  have hfil : ((xs.filter fun A => decide (A.spec.layer = j)).map fun A => A.lookup c t).sum = injection xs j c t := by
    induction xs with | nil => rfl | cons A xs ih =>
      unfold injection at ih ⊢; simp only [List.filter_cons, List.map_cons, List.sum_cons]
      by_cases h : A.spec.layer = j <;> simp [h, ih]
  unfold injectionFiltered; rw [← hfil]
  cases h : (xs.filter fun A => decide (A.spec.layer = j)).map fun A => A.lookup c t with
  | nil => rfl | cons a rest => simp [foldl_add_eq_sum]
/-- Shared-embedding, shared-KV-bank execution step with filtered hoisted table injection and shared pooled rail input. -/
def advanceShared {d v L : ℕ} (M : Net d v L) (c : Context v)
    (sharedKV : Fin M.banks → Stream d × Stream d) (i : Fin L)
    (s : ℕ → RailState M.rails d) (t : ℕ) : RailState M.rails d :=
  let mkCache (u : Stream d) : Cache d M.banks := fun b =>
    if 1 < bankUseCount M b then sharedKV b
    else (fun j => lin (M.pool b).key (u j), fun j => lin (M.pool b).val (u j))
  let y := if hr : 1 < M.rails then
      let P := M.links hr i; let ut := ∑ r, P.input r • s t r
      let u := fun j => if j = t then ut else ∑ r, P.input r • s j r
      let z := branch (mkCache u) u t ut (M.stages i)
      fun r => (∑ k, P.mix r k • s t k) + P.output r • z
    else fun r => step (mkCache (fun u => s u r)) (fun u => s u r) t (s t r) (M.stages i)
  if tick (tag (M.stages i)) = 1 then
    match (M.tables.filter fun A => decide (A.spec.layer = tally tick (M.spec.ops.take i.val))).map fun A => A.lookup c t with
    | [] => y | a :: rest => let z := rest.foldl (· + ·) a; fun r => y r + z
  else y
private def evalRailsSharedGo {d v L : ℕ} (M : Net d v L) (c : Context v) (emb : Stream d)
    (sharedKV : Fin M.banks → Stream d × Stream d) : ℕ → ℕ → RailState M.rails d
  | 0 => fun t => let x := emb t; fun _ => x
  | j + 1 => let s := evalRailsSharedGo M c emb sharedKV j; if h : j < L then advanceShared M c sharedKV ⟨j, h⟩ s else s
/-- Shared-input execution trace: reconstructs each token embedding `emb t := M.embed.mat (c t)` once for
both initial rails and all shared-bank KV projections, sharing each shared bank's KV across consumers. -/
def evalRailsShared {d v L : ℕ} (M : Net d v L) (c : Context v) : ℕ → ℕ → RailState M.rails d :=
  let emb : Stream d := fun t => M.embed.mat (c t)
  let sharedKV : Fin M.banks → Stream d × Stream d := fun b =>
    (fun t => lin (M.pool b).key (emb t), fun t => lin (M.pool b).val (emb t))
  evalRailsSharedGo M c emb sharedKV
/-- Exact equivalence between shared-input `evalRailsShared` and `evalRails`. -/
theorem evalRailsShared_eq_evalRails {d v L : ℕ} (M : Net d v L) (c : Context v) (j : ℕ) :
    evalRailsShared M c j = evalRails M c j := by
  let emb : Stream d := fun t => M.embed.mat (c t)
  let sharedKV : Fin M.banks → Stream d × Stream d := fun b =>
    (fun t => lin (M.pool b).key (emb t), fun t => lin (M.pool b).val (emb t))
  have hcache (u : Stream d) : (fun b => if 1 < bankUseCount M b then sharedKV b
      else (fun j => lin (M.pool b).key (u j), fun j => lin (M.pool b).val (u j))) = cache M c u := (by funext b; unfold cache; split_ifs <;> rfl)
  have hadv (i : Fin L) (s : ℕ → RailState M.rails d) (t : ℕ) :
      advanceShared M c sharedKV i s t = advance M c i s t := by
    unfold advanceShared advance; dsimp only
    have hy : (if hr : 1 < M.rails then
          let P := M.links hr i; let ut := ∑ r, P.input r • s t r
          let u := fun j => if j = t then ut else ∑ r, P.input r • s j r
          let z := branch (fun b => if 1 < bankUseCount M b then sharedKV b else
            (fun j => lin (M.pool b).key (u j), fun j => lin (M.pool b).val (u j))) u t ut (M.stages i)
          fun r => (∑ k, P.mix r k • s t k) + P.output r • z
        else fun r => step (fun b => if 1 < bankUseCount M b then sharedKV b else
          (fun j => lin (M.pool b).key (s j r), fun j => lin (M.pool b).val (s j r)))
          (fun u => s u r) t (s t r) (M.stages i)) = mixStep M c i s t := by
      unfold mixStep localStep; split_ifs with hr
      · have hu : (fun j => if j = t then ∑ r, (M.links hr i).input r • s t r
            else ∑ r, (M.links hr i).input r • s j r) = fun j => ∑ r, (M.links hr i).input r • s j r := (by funext j; split_ifs with h <;> simp [h])
        simp only [hcache, hu]
      · simp only [hcache]
    rw [hy]; by_cases htk : tick (tag (M.stages i)) = 1
    · rw [ite_eq_left htk]; have hfeq := injectionFiltered_eq M.tables (tally tick (M.spec.ops.take i.val)) c t
      unfold injectionFiltered at hfeq
      cases hfl : (M.tables.filter fun A => decide (A.spec.layer = tally tick (M.spec.ops.take i.val))).map fun A => A.lookup c t with
      | nil =>
        rw [hfl] at hfeq; by_cases hemp : M.tables.isEmpty = false
        · rw [ite_eq_left ⟨htk, hemp⟩, ← hfeq]; funext r; simp
        · rw [ite_eq_right (fun h => hemp h.2)]
      | cons a rest =>
        rw [hfl] at hfeq; have hne : M.tables.isEmpty = false := by
          cases ht : M.tables with | nil => simp [ht] at hfl | cons _ _ => rfl
        rw [ite_eq_left ⟨htk, hne⟩, ← hfeq]
    · rw [ite_eq_right htk, ite_eq_right (fun h => htk h.1)]
  induction j with
  | zero => rfl
  | succ j ih =>
    change (let s := evalRailsShared M c j; if h : j < L then advanceShared M c sharedKV ⟨j, h⟩ s else s) =
      (let s := evalRails M c j; if h : j < L then advance M c ⟨j, h⟩ s else s)
    rw [ih]; split_ifs with h
    · funext t; exact hadv ⟨j, h⟩ _ t
    · rfl
/-- Universal R10-02/R10-03 input-preparation correspondence: one reconstructed embedding `z` feeds
initial rails and every shared KV bank's key/value projections simultaneously. -/
theorem sharedInputPrep_eq {d v L : ℕ} (M : Net d v L) (c : Context v) (s : Stream d)
    (i : Fin M.banks) (hi : 1 < bankUseCount M i) (t : ℕ) :
    (let z := M.embed.mat (c t); ((fun _ : Fin M.rails => z), lin (M.pool i).key z, lin (M.pool i).val z)) =
      (evalRails M c 0 t, (cache M c s i).1 t, (cache M c s i).2 t) := by
  simp [evalRails, cache, hi]
/-- Hoisted `O(a * b)` DeltaProduct write computing `B k` once per row before the rank-1 update. -/
def writeFast {d r a b : ℕ} (D : Delta d r a b) (S : Rect b a) (x : RVec d) : Rect b a :=
  (List.finRange r).foldl (fun B i =>
    let k := lin (D.key i) x; let v := lin (D.val i) x
    let u : RVec b := fun row => D.beta i * (v row - lin B k row)
    Matrix.of fun row col => B row col + u row * k col) (D.decay • S)
/-- Exact equivalence between hoisted `writeFast` and `write`. -/
theorem writeFast_eq_write {d r a b : ℕ} (D : Delta d r a b) (S : Rect b a) (x : RVec d) :
    writeFast D S x = write D S x := by
  unfold writeFast write; congr 1; funext B i; ext row col
  change B row col + D.beta i * (lin (D.val i) x row - ∑ j, B row j * lin (D.key i) x j) * lin (D.key i) x col =
    1 * (B row col - D.beta i * (∑ j, B row j * lin (D.key i) x j) * lin (D.key i) x col) +
      D.beta i * lin (D.val i) x row * lin (D.key i) x col
  ring
/-- Single-pass `O(V)` softmax normalizing with one shared exponential vector `e` and partition sum `Z`. -/
def softmaxVecFast {V : ℕ} (z : Fin V → ℝ) : Fin V → ℝ :=
  let e : Fin V → ℝ := fun w => Real.exp (z w); let Z : ℝ := ∑ w, e w; fun v => e v / Z
/-- Exact equivalence between hoisted `softmaxVecFast` and `softmaxVec`. -/
theorem softmaxVecFast_eq {V : ℕ} (z : Fin V → ℝ) : softmaxVecFast z = softmaxVec z := rfl
/-- Factorized tail dot-product using precomputed shared-basis projection `u = lin X.basis h`. -/
def factorRowMul {r : ℕ} (u : RVec r) : (xs : List (ℕ × ℕ)) → Factors xs → ℕ → ℝ
  | [], _, _ => 0
  | (m, k) :: xs, F, i =>
    if h : i < m then ∑ a : Fin k, F.1 ⟨i, h⟩ a * (if ha : a.val < r then u ⟨a, ha⟩ else 0)
    else factorRowMul u xs F.2 (i - m)
/-- Reassociated shared-basis vocabulary projection computing `u := lin X.basis h` once before tail tiers. -/
def lexiconMulFast {d v m : ℕ} {xs : List (ℕ × ℕ)} (X : Lexicon d v m xs) (h : RVec d) : RVec v :=
  if e : xs = [] then fun i => lin X.rows h (Fin.cast (by simpa [e, tally] using X.size.symm) i)
  else let u := lin X.basis h; let hd := lin X.rows h
    fun i => if hi : i.val < m then hd ⟨i.val, hi⟩ else factorRowMul u xs X.factors (i.val - m)
/-- Exact equivalence between reassociated `lexiconMulFast` and `lin X.mat h`. -/
theorem lexiconMulFast_eq {d v m : ℕ} {xs : List (ℕ × ℕ)} (X : Lexicon d v m xs) (h : RVec d) :
    lexiconMulFast X h = lin X.mat h := by
  have hfac : ∀ {r : ℕ} (B : Rect r d) (ys : List (ℕ × ℕ)) (F : Factors ys) (idx : ℕ),
      factorRowMul (lin B h) ys F idx = ∑ j : Fin d, factorRow B ys F idx j * h j := by
    intro r B ys; induction ys with
    | nil => intro _ _; simp [factorRowMul, factorRow]
    | cons p ys ih =>
      rcases p with ⟨m', k⟩; intro F idx; unfold factorRowMul factorRow; split_ifs with hlt
      · simp_rw [Finset.sum_mul]; rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun a _ => ?_; split_ifs with ha
        · change F.1 ⟨idx, hlt⟩ a * (∑ j : Fin d, B ⟨a, ha⟩ j * h j) = ∑ j : Fin d, F.1 ⟨idx, hlt⟩ a * B ⟨a, ha⟩ j * h j
          rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => by ring
        · simp
      · exact ih F.2 (idx - m')
  funext i; unfold lexiconMulFast; by_cases e : xs = []
  · rw [dite_eq_left e]; change ∑ j : Fin d, X.rows (Fin.cast _ i) j * h j = ∑ j : Fin d, X.mat i j * h j
    simp only [Lexicon.mat, Matrix.of_apply, dite_eq_left e]
  · rw [dite_eq_right e]; by_cases hi : i.val < m
    · rw [dite_eq_left hi]; change ∑ j : Fin d, X.rows ⟨i.val, hi⟩ j * h j = ∑ j : Fin d, X.mat i j * h j
      simp only [Lexicon.mat, Matrix.of_apply, dite_eq_right e, dite_eq_left hi]
    · rw [dite_eq_right hi]; change factorRowMul (lin X.basis h) xs X.factors (i.val - m) = ∑ j : Fin d, X.mat i j * h j
      simp only [Lexicon.mat, Matrix.of_apply, dite_eq_right e, dite_eq_right hi]
      exact hfac X.basis xs X.factors (i.val - m)
/-- Joint main-and-draft evaluator sharing one final hidden vector `x` from `evalRailsShared`
across the terminal readout and every enabled speculative draft head via `lexiconMulFast` and `softmaxVecFast`. -/
def evalMainAndDraftShared {d v L : ℕ} (M : Net d v L) (c : Context v) (t : ℕ) :
    RVec v × (Fin M.draft → RVec v) :=
  let x := evalRailsShared M c L t M.primary
  let W := if h : M.tied = false then M.headLex h else M.embed
  let read (z : RVec d) : RVec v := softmaxVecFast (lexiconMulFast W z + M.bias)
  (read x, fun i => read (lin (M.draftHeads i) x))
/-- Exact equivalence between joint `evalMainAndDraftShared` and `(semantics, fun i => softmaxVec (evalDraft ...))`. -/
theorem evalMainAndDraftShared_eq {d v L : ℕ} (M : Net d v L) (c : Context v) (t : ℕ) :
    evalMainAndDraftShared M c t = (semantics M c t, fun i => softmaxVec (evalDraft M c t i)) := by
  unfold evalMainAndDraftShared
  simp only [evalRailsShared_eq_evalRails, softmaxVecFast_eq, lexiconMulFast_eq,
    semantics, evalLogits, evalHidden, evalDraft, Net.head]; split_ifs <;> rfl
/-- Joint speculative overlap evaluator computing `(p, q)` from one shared backbone pass via `evalMainAndDraftShared`. -/
def draftOverlapShared {d v L : ℕ} (M : Net d v L) (c : Context v) (t : ℕ) (enabled : Bool) (k : ℕ) : ℝ :=
  if h : enabled = true ∧ k < M.draft then
    let pq := evalMainAndDraftShared M c t; ∑ j : Fin v, min (pq.1 j) (pq.2 ⟨k, h.2⟩ j)
  else 0
/-- Exact equivalence between shared-backbone `draftOverlapShared` and `draftOverlap`. -/
theorem draftOverlapShared_eq {d v L : ℕ} (M : Net d v L) (c : Context v) (t : ℕ) (enabled : Bool) (k : ℕ) :
    draftOverlapShared M c t enabled k = draftOverlap M c t enabled k := by
  unfold draftOverlapShared draftOverlap; split_ifs with h
  · simp only [evalMainAndDraftShared_eq]
  · rfl
/-- R10-01..R11-02 complete schedule closure: certifies shared-input/shared-KV/filtered-injection
(`evalRailsShared`, `injectionFiltered`), universal input-prep sharing (`sharedInputPrep_eq`), joint
main-and-draft readout (`evalMainAndDraftShared`, `draftOverlapShared`), hoisted `O(a*b)` Delta write
(`writeFast`), `O(V)` softmax (`softmaxVecFast`), reassociated lexicon readout (`lexiconMulFast`),
and ledger headroom on all Round 10 and Round 11 witnesses. -/
theorem sharedScheduleEquivalences :
    (∀ {d v L : ℕ} (M : Net d v L) (c : Context v) (j : ℕ), evalRailsShared M c j = evalRails M c j) ∧
    (∀ {d v L : ℕ} (M : Net d v L) (c : Context v) (s : Stream d) (i : Fin M.banks),
      1 < bankUseCount M i → ∀ t, (let z := M.embed.mat (c t);
        ((fun _ : Fin M.rails => z), lin (M.pool i).key z, lin (M.pool i).val z)) =
        (evalRails M c 0 t, (cache M c s i).1 t, (cache M c s i).2 t)) ∧
    (∀ {d r a b : ℕ} (D : Delta d r a b) (S : Rect b a) (x : RVec d), writeFast D S x = write D S x) ∧
    (∀ {V : ℕ} (z : Fin V → ℝ), softmaxVecFast z = softmaxVec z) ∧
    (∀ {d v m : ℕ} {xs : List (ℕ × ℕ)} (X : Lexicon d v m xs) (h : RVec d), lexiconMulFast X h = lin X.mat h) ∧
    (∀ {d v L : ℕ} (M : Net d v L) (c : Context v) (t : ℕ),
      evalMainAndDraftShared M c t = (semantics M c t, fun i => softmaxVec (evalDraft M c t i))) ∧
    (∀ {d v L : ℕ} (M : Net d v L) (c : Context v) (t : ℕ) (enabled : Bool) (k : ℕ),
      draftOverlapShared M c t enabled k = draftOverlap M c t enabled k) ∧
    (∀ {d v : ℕ} (xs : List (Memory d v)) (j : ℕ) (c : Context v) (t : ℕ),
      injectionFiltered xs j c t = injection xs j c t) ∧
    (let J : HubSpec := { twoTokSpec with rails := 2, tables := [⟨0, 2, 128, 2, 1⟩], ops := [.delta 1 1 1 1, .delta 1 1 1 1] }
     let E : HubSpec := { twoTokSpec with rails := 4, d := 64, vocab := 3, tails := [(1, 64)] }
     let K : HubSpec := { twoTokSpec with d := 32, head := 16, vocab := 32, tails := [(16, 16)], banks := 1, ops := [.readKV .full, .readKV .full] }
     let N : HubSpec := { twoTokSpec with d := 16, draft := 1, ops := [.delta 1 1 1 1, denseFF 16 16] }
     let D : HubSpec := { twoTokSpec with draft := 1, tables := [⟨0, 2, 128, 2, 1⟩] }
     let G : HubSpec := { twoTokSpec with ops := List.replicate 4 (.delta 1 1 1 1), tables := (List.range 64).map fun i => ⟨i % 4, 2, 1, 2, 1⟩ }
     let L (H : HubSpec) (t : ℕ) := deriveLedger H { probePolicy H with seqLen := t } probeHardware
     let LM (H : HubSpec) := deriveLedger H (mtpProbePolicy H) probeHardware
     (2 * 128 - 1) + 2 < (L J 1).decodeOps ∧ 64 * 127 < (L E 1).decodeOps ∧
     32 * 31 + 6 * 32 * 63 + 32 * 63 + 16 * 31 < (L K 1).decodeOps ∧
     2 * (32 * 31 + 6 * 32 * 63 + 32 * 63 + 16 * 31) < (L K 2).prefillOps ∧
     3 * 16 * 31 < (LM N).decodeOps ∧ 2 * 128 - 1 < (LM D).decodeOps ∧ 4 * 15 + 64 + 4 < (LM G).decodeOps) :=
  ⟨fun M c j => evalRailsShared_eq_evalRails M c j, fun M c s i hi t => sharedInputPrep_eq M c s i hi t,
   fun D S x => writeFast_eq_write D S x, fun z => softmaxVecFast_eq z, fun X h => lexiconMulFast_eq X h,
   fun M c t => evalMainAndDraftShared_eq M c t, fun M c t e k => draftOverlapShared_eq M c t e k,
   fun xs j c t => injectionFiltered_eq xs j c t, by decide⟩
/-- R6-01..R9-02: End-to-end persistent cached dyadic tree correspondence, single-pass full attention
(`exactReadFast = exactRead`), shared-score/hoisted-encoder MoE (`expertsRunFast = Experts.run`),
latent-dimension expert/activation ops (`featureAuxOps`), `4 * H.d + 4` query pricing, and `softmaxOps`. -/
theorem persistentDyadicTreeAndFeatureAuxSoundness :
    (∀ {d : ℕ} (k y : Stream d) (T : ℕ) (q : RVec d), let st := runTree k y T
      TreeValid k y st ∧ st.len = T ∧ (queryEntries st k y).length = cost T ∧
      queryTree st k y q = coarse (groups firstNine 0 T) q k y ∧
      (stepTree k y st).buildReads - st.buildReads ≤ 20 * closes (T + 1) ∧
      (stepTree k y st).buildWrites - st.buildWrites = 10 * closes (T + 1)) ∧
    (∀ {d : ℕ} (k y : Stream d), ∃ ns, (runTree k y 323).node 1 0 = some ns ∧ NodeValid k y 4 32 ns) ∧
    (∀ {d : ℕ} (T : ℕ) (q : RVec d) (k y : Stream d), exactReadFast T q k y = exactRead T q k y) ∧
    (∀ {d : ℕ} {b : Bank} (B : Experts d b) (x : RVec d), expertsRunFast B x = B.run x) ∧
    (∀ d v : ℕ, 0 < d → 0 < v → let H : HubSpec := { twoTokSpec with d := d, head := v, vocab := v }
      v * (2 * d - 1) + v + (v - 1) + v < (deriveLedger H (probePolicy H) probeHardware).decodeOps) ∧
    (let G1 : HubSpec := { twoTokSpec with d := 64, ops := [.feature ⟨128, 64, 0, 64, 16, true⟩, .delta 1 1 1 1] }
     let G2 : HubSpec := { twoTokSpec with d := 64, ops := [.feature ⟨128, 64, 0, 64, 64, true⟩, .delta 1 1 1 1] }
     let G3 : HubSpec := { twoTokSpec with d := 1, banks := 1, ops := [.feature ⟨1, 1, 0, 1, 64, false⟩, .readKV .full] }
     let G4 : HubSpec := { twoTokSpec with d := 16, vocab := 16, head := 16, banks := 1, ops := [.feature ⟨128, 64, 0, 256, 16, true⟩, .readKV .full] }
     let G5 : HubSpec := { twoTokSpec with d := 1, banks := 1, ops := [.feature ⟨1, 1, 0, 1, 64, true⟩, .readKV .full] }
     let G6 : HubSpec := { twoTokSpec with d := 2, banks := 1, ops := [.readKV .dyadic] }
     let G7 : HubSpec := { twoTokSpec with banks := 1, ops := [.readKV .dyadic] }
     let V1 : HubSpec := { twoTokSpec with head := 128, vocab := 128 }
     (deriveLedger G1 (probePolicy G1) probeHardware).decodeOps = 293141 ∧ 128 * 127 + 64 * (16 * 127 + 64 * 31) + 64 * 127 < (deriveLedger G1 (probePolicy G1) probeHardware).decodeOps ∧
     (deriveLedger G2 (probePolicy G2) probeHardware).decodeOps = 1094933 ∧ 128 * 127 + 64 * (64 * 127 + 64 + 64 * 127) + 64 * 127 < (deriveLedger G2 (probePolicy G2) probeHardware).decodeOps ∧
     447 < (deriveLedger G3 (probePolicy G3) probeHardware).decodeOps ∧ 447 < (deriveLedger G5 (probePolicy G5) probeHardware).decodeOps ∧
     128 * 31 + 256 * 31 + 16 * 511 + 64 * (16 * 511 + 256 * 31) + 256 * 127 < (deriveLedger G4 (probePolicy G4) probeHardware).decodeOps ∧
     2708 < (deriveLedger G6 { probePolicy G6 with seqLen := 277 } probeHardware).decodeOps ∧ 1985 < (deriveLedger G7 { probePolicy G7 with seqLen := 65797 } probeHardware).decodeOps ∧
     (deriveLedger V1 (probePolicy V1) probeHardware).decodeOps = 915 ∧ 511 < (deriveLedger V1 (probePolicy V1) probeHardware).decodeOps) := by
  refine ⟨fun k y T q => ?_, fun k y => ?_, fun T q k y => exactReadFast_eq_exactRead T q k y, fun B x => expertsRunFast_eq_run B x, fun d v hd hv => ?_, by decide⟩
  · obtain ⟨hv, hl⟩ := runTree_valid k y T; have hs := stepTree_valid k y (runTree k y T) hv
    exact ⟨hv, hl, by rw [queryEntries_length, hl], by rw [queryTree_eq_coarse k y _ hv q, hl], by rw [hl] at hs; exact hs.2.2.1, by rw [hl] at hs; exact hs.2.2.2⟩
  · obtain ⟨hv, hl⟩ := runTree_valid k y 323; have h0 := hv.1 1 0 (by rw [hl]; decide); simpa using h0
  · intro H; have hdec : (deriveLedger H (probePolicy H) probeHardware).decodeOps = 2 * d * v + 5 * v + 8 * d + 11 := by
      simp only [deriveLedger, probePolicy, baseOps, fixedOps, inputLexOps, featureAuxOps, projections, projectionBase,
        railOps, tableProjParams, deltaScalarParams, biasParams, softmaxOps, draftTokenOps, fullReads, treeReads, nt,
        H, twoTokSpec, tally, List.foldr, List.headD, wy, Nat.choose, Nat.lt_irrefl,
        Bool.false_eq_true, ↓reduceIte, mul_zero, zero_mul, add_zero, zero_add, one_mul, mul_one]; ring
    rw [hdec]; have : v * (2 * d - 1) ≤ 2 * d * v := (Nat.mul_le_mul_left v (Nat.sub_le (2 * d) 1)).trans_eq (Nat.mul_comm _ _); omega
/-- R5-01a/R5-01b: Cached dyadic summary, `buildCharge = 0` rejection, `T = 276` traffic, and factorized input ops. -/
theorem dyadicSummaryBuildCorrespondence :
    (∀ {d : ℕ} (T : ℕ) (q : RVec d) (k y : Stream d) (tab : Finset ℕ → CellSummary d), SummaryValid (groups firstNine 0 T) k y tab →
      cachedCoarse (groups firstNine 0 T) q tab = coarse (groups firstNine 0 T) q k y ∧ (groups firstNine 0 T).card = cost T) ∧
    (let G : HubSpec := { twoTokSpec with d := 2, banks := 1, ops := [.readKV .dyadic] }
     let q0 : DeploymentPolicy := { probePolicy G with seqLen := 276, buildCharge := 0 }; let q : DeploymentPolicy := { probePolicy G with seqLen := 276 }
     let D := deriveLedger G q probeHardware; ¬ Aligned q0 G ∧ Aligned q G ∧ closes 276 = 1 ∧ D.decodeKVReadBytes = 2320 ∧
     275 * rowBytes q < D.decodeKVReadBytes ∧ D.decodeTrafficBytes = 2456 ∧ D.activeWeightBytes + (275 + 1 + 10) * rowBytes q < D.decodeTrafficBytes) ∧
    (let H : HubSpec := { twoTokSpec with d := 32, vocab := 66, tails := [(64, 16)] }; let L := deriveLedger H (probePolicy H) probeHardware
     inputLexOps H = 1024 ∧ L.prefillOps = 4821 ∧ L.decodeOps = 4821 ∧ 32 * 31 + 18 * 63 + 64 * 31 < L.decodeOps) := by
  refine ⟨fun T q k y tab h => ⟨cachedCoarse_eq_coarse _ q k y tab h, (EX01.2 T).size⟩,
    ⟨fun hal => by have := hal.2.2 (by decide); simp [probePolicy] at this, ⟨rfl, fun _ => le_rfl, fun _ => by decide⟩,
      by decide, by decide, by decide, by decide, by decide⟩, by decide⟩
/-- F01/F04: Canonically fixed primary rail (`0`) and round-robin KV connectivity across `HubModel`. -/
theorem connectivityCanonicallyFixed {H : HubSpec} (M₁ M₂ : HubModel H) :
    M₁.net.primary.val = 0 ∧ M₂.net.primary.val = 0 ∧ readBanks M₁.net = canonicalBankSchedule M₁.net.banks (nt H) ∧
    readBanks M₂.net = canonicalBankSchedule M₂.net.banks (nt H) ∧
    ([⟨0, by decide⟩, ⟨0, by decide⟩, ⟨1, by decide⟩] : List (Fin 2)) ≠ canonicalBankSchedule 2 3 ∧
    ([⟨0, by decide⟩, ⟨1, by decide⟩, ⟨1, by decide⟩] : List (Fin 2)) ≠ canonicalBankSchedule 2 3 :=
  ⟨rfl, rfl, M₁.bankRouting, M₂.bankRouting, by decide, by decide⟩
/-- F02: Executable low-overlap witness (`p = (4/5, 1/5)`, `q = (1/5, 4/5)`) proving `draftOverlap`
faithfully evaluates to `2/5 < 1/2` rather than allowing an arbitrary unverified acceptance rate. -/
theorem lowOverlapCounterexample :
    let e : Rect 2 1 := Matrix.of fun _ _ => Real.log 2
    let M : Net 1 2 1 :=
      ⟨1, Nat.zero_lt_one, 0, Fin.elim0, ![Stage.delta 1 ⟨fun _ => 0, fun _ => 0, fun _ => 0, 0, 0, 0⟩],
       fun h => False.elim (Nat.lt_irrefl 1 h), [], false, 2, [], fullLex e,
       fun _ => fullLex (Matrix.of fun i _ => ![(1 : ℝ), -1] i), 0, 1, fun _ => scalar (-1), 1, true⟩
    let c : Context 2 := fun _ => 0
    semantics M c 0 = ![4 / 5, 1 / 5] ∧
    softmaxVec (evalDraft M c 0 ⟨0, by decide⟩) = ![1 / 5, 4 / 5] ∧
    draftOverlap M c 0 true 0 = 2 / 5 ∧
    draftOverlap M c 0 true 0 < 1 / 2 := by
  intro e M c
  have hh : evalHidden M c 1 0 0 = Real.log 2 := by
    let u : Stream 1 := fun _ _ => Real.log 2
    change u 0 0 + deltaMap ⟨fun _ => 0, fun _ => 0, fun _ => 0, 0, 0, 0⟩ u 0 (u 0) (u 0) 0 = _
    simp [u, deltaMap, prior, write, lin, List.finRange]
  have he2 : Real.exp (Real.log 2) = 2 := Real.exp_log (by norm_num)
  have he2n : Real.exp (-Real.log 2) = 1 / 2 := (by rw [Real.exp_neg, he2]; norm_num)
  have hhead : M.head = Matrix.of (fun i (_ : Fin 1) => ![(1 : ℝ), -1] i) := (by ext i j; fin_cases i <;> fin_cases j <;> rfl)
  have hl : evalLogits M c 0 = ![Real.log 2, -Real.log 2] := by
    unfold evalLogits; rw [hhead, show M.bias = 0 from rfl, add_zero]; funext i; fin_cases i <;> simp [lin, Matrix.mulVec, dotProduct, hh]
  have hd : evalDraft M c 0 ⟨0, by decide⟩ = ![-Real.log 2, Real.log 2] := by
    unfold evalDraft; rw [hhead, show M.bias = 0 from rfl, add_zero, show M.draftHeads ⟨0, by decide⟩ = scalar (-1) from rfl]
    funext i; fin_cases i <;> simp [scalar, lin, Matrix.mulVec, dotProduct, hh]
  have hp : semantics M c 0 = ![4 / 5, 1 / 5] := (by unfold semantics; rw [hl]; funext i; fin_cases i <;> simp [softmaxVec, Fin.sum_univ_two, he2, he2n] <;> norm_num)
  have hq : softmaxVec (evalDraft M c 0 ⟨0, by decide⟩) = ![1 / 5, 4 / 5] := (by rw [hd]; funext i; fin_cases i <;> simp [softmaxVec, Fin.sum_univ_two, he2, he2n] <;> norm_num)
  have hov : draftOverlap M c 0 true 0 = 2 / 5 := by
    have hcond : (true = true ∧ 0 < M.draft) := ⟨rfl, by decide⟩; unfold draftOverlap; rw [dite_eq_left hcond]
    simp only [hp, hq, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]; norm_num
  exact ⟨hp, hq, hov, by rw [hov]; norm_num⟩
/-- Extend discrete prompt context `c` after position `t` by a `k`-token accepted prefix `w`. -/
def extendCtx {v : ℕ} (c : Context v) (t k : ℕ) (w : Fin k → Fin v) : Context v :=
  fun pos => if h : t < pos ∧ pos ≤ t + k then w ⟨pos - (t + 1), by omega⟩ else c pos
/-- Exact joint acceptance probability of a `k`-token speculative draft path `w` under `M` at `(c, t)`,
verifying each step `j` against the conditional target distribution `semantics M (extendCtx c t j pre) (t + j)`. -/
def acceptedPathMass {d v L : ℕ} (M : Net d v L) (c : Context v) (t : ℕ) :
    (k : ℕ) → k ≤ M.draft → (Fin k → Fin v) → ℝ
  | 0, _, _ => 1
  | k + 1, hk, w =>
    let pre : Fin k → Fin v := fun i => w i.castSucc
    let y : Fin v := w (Fin.last k)
    acceptedPathMass M c t k (Nat.le_of_succ_le hk) pre *
      min (semantics M (extendCtx c t k pre) (t + k) y) (softmaxVec (evalDraft M c t ⟨k, hk⟩) y)
/-- Exact sequential accepted-path survival probability through depth `k`. -/
def seqSurvival {d v L : ℕ} (M : Net d v L) (c : Context v) (t k : ℕ) : ℝ :=
  if h : k ≤ M.draft then ∑ w : Fin k → Fin v, acceptedPathMass M c t k h w else 0
/-- Exact expected emitted tokens of sequential speculative decoding under `M` at `(c, t)`. -/
def seqEmitted {d v L : ℕ} (M : Net d v L) (c : Context v) (t : ℕ) (enabled : Bool) : ℝ :=
  if enabled then 1 + ∑ k ∈ range M.draft, seqSurvival M c t (k + 1) else 1
/-- Exact conditional per-step speculative acceptance rate `S_{k+1} / S_k` derived from `M`'s
sequential accepted-path survival probabilities (gated to `0` when `enabled = false`). -/
def condAcc {d v L : ℕ} (M : Net d v L) (c : Context v) (t : ℕ) (enabled : Bool) (k : ℕ) : ℝ :=
  if enabled = true ∧ k < M.draft then
    if seqSurvival M c t k = 0 then 0 else seqSurvival M c t (k + 1) / seqSurvival M c t k
  else 0
private theorem seqSurvival_zero {d v L : ℕ} (M : Net d v L) (c : Context v) (t : ℕ) :
    seqSurvival M c t 0 = 1 := by
  unfold seqSurvival; rw [dite_eq_left (Nat.zero_le _)]; rw [Fintype.sum_unique]; rfl
private theorem acceptedPathMass_nonneg {d v L : ℕ} (M : Net d v L) (c : Context v) (t : ℕ)
    (hv : 0 < v) : ∀ (k : ℕ) (hk : k ≤ M.draft) (w : Fin k → Fin v),
    0 ≤ acceptedPathMass M c t k hk w
  | 0, _, _ => zero_le_one
  | k + 1, hk, _ =>
    mul_nonneg (acceptedPathMass_nonneg M c t hv k (Nat.le_of_succ_le hk) _)
      (le_min ((normalized M _ _ hv).1 _).le ((draftNormalized M _ _ _ hv).1 _).le)
private theorem seqSurvival_step_le {d v L : ℕ} (M : Net d v L) (c : Context v) (t : ℕ)
    (hv : 0 < v) (k : ℕ) (hk : k < M.draft) :
    0 ≤ seqSurvival M c t (k + 1) ∧ seqSurvival M c t (k + 1) ≤ seqSurvival M c t k := by
  have hk1 : k + 1 ≤ M.draft := hk; have hk0 : k ≤ M.draft := Nat.le_of_succ_le hk
  unfold seqSurvival; rw [dite_eq_left hk1, dite_eq_left hk0]
  refine ⟨sum_nonneg fun w _ => acceptedPathMass_nonneg M c t hv (k + 1) hk1 w, ?_⟩
  let eqv : ((Fin k → Fin v) × Fin v) ≃ (Fin (k + 1) → Fin v) :=
    { toFun := fun p => Fin.snoc p.1 p.2
      invFun := fun w => (fun i => w i.castSucc, w (Fin.last k))
      left_inv := fun ⟨pre, y⟩ => by ext i <;> simp [Fin.snoc_castSucc, Fin.snoc_last]
      right_inv := fun w => by
        funext i; refine Fin.lastCases ?_ (fun j => ?_) i
        · simp [Fin.snoc_last]
        · simp [Fin.snoc_castSucc] }
  rw [← Fintype.sum_equiv eqv (fun p => acceptedPathMass M c t (k + 1) hk1 (eqv p))
    (fun w => acceptedPathMass M c t (k + 1) hk1 w) (fun _ => rfl), Fintype.sum_prod_type]
  refine sum_le_sum fun pre _ => ?_
  have hterm : ∀ y : Fin v, acceptedPathMass M c t (k + 1) hk1 (eqv (pre, y)) =
      acceptedPathMass M c t k hk0 pre *
        min (semantics M (extendCtx c t k pre) (t + k) y) (softmaxVec (evalDraft M c t ⟨k, hk⟩) y) := fun y => by
    simp only [acceptedPathMass, eqv, Equiv.coe_fn_mk, Fin.snoc_castSucc, Fin.snoc_last]
  simp_rw [hterm, ← mul_sum]
  calc acceptedPathMass M c t k hk0 pre *
        ∑ y : Fin v, min (semantics M (extendCtx c t k pre) (t + k) y) (softmaxVec (evalDraft M c t ⟨k, hk⟩) y)
      ≤ acceptedPathMass M c t k hk0 pre * ∑ y : Fin v, semantics M (extendCtx c t k pre) (t + k) y :=
        mul_le_mul_of_nonneg_left (sum_le_sum fun y _ => min_le_left _ _)
          (acceptedPathMass_nonneg M c t hv k hk0 pre)
    _ = acceptedPathMass M c t k hk0 pre := by rw [(normalized M _ _ hv).2, mul_one]
/-- Exact properties of conditional sequential acceptance: bounds in `[0, 1]`, disabled-mode zeroing,
exact agreement with `draftOverlap` at depth `0`, and exact emission identity `emitted = seqEmitted`. -/
theorem condAcc_props {d v L : ℕ} (M : Net d v L) (c : Context v) (t : ℕ) (hv : 0 < v)
    (enabled : Bool) :
    (∀ k, 0 ≤ condAcc M c t enabled k ∧ condAcc M c t enabled k ≤ 1) ∧
    (enabled = false → ∀ k, condAcc M c t enabled k = 0) ∧
    condAcc M c t enabled 0 = draftOverlap M c t enabled 0 ∧
    emitted M.draft (condAcc M c t enabled) = seqEmitted M c t enabled := by
  have hstep (k : ℕ) (hk : k < M.draft) : seqSurvival M c t (k + 1) = seqSurvival M c t k * condAcc M c t true k := by
    obtain ⟨hnn, hle⟩ := seqSurvival_step_le M c t hv k hk; unfold condAcc; rw [ite_eq_left ⟨rfl, hk⟩]
    split_ifs with hz
    · rw [hz, zero_mul]; linarith
    · exact (mul_div_cancel₀ _ hz).symm
  have hprod : ∀ k, k < M.draft → ∏ i ∈ range (k + 1), condAcc M c t true i = seqSurvival M c t (k + 1) := by
    intro k; induction k with
    | zero => intro hk; rw [prod_range_one, ← one_mul (condAcc M c t true 0), ← seqSurvival_zero M c t]; exact (hstep 0 hk).symm
    | succ k ih => intro hk; rw [prod_range_succ, ih (Nat.lt_of_succ_lt hk), ← hstep (k + 1) hk]
  refine ⟨fun k => ?_, fun hf k => by simp [condAcc, hf], ?_, ?_⟩
  · unfold condAcc; split_ifs with h hz
    · exact ⟨le_rfl, zero_le_one⟩
    · obtain ⟨hnn, hle⟩ := seqSurvival_step_le M c t hv k h.2
      have hpos : 0 < seqSurvival M c t k := lt_of_le_of_ne (hnn.trans hle) (Ne.symm hz)
      exact ⟨div_nonneg hnn hpos.le, (div_le_one hpos).mpr hle⟩
    · exact ⟨le_rfl, zero_le_one⟩
  · by_cases h : enabled = true ∧ 0 < M.draft
    · unfold condAcc draftOverlap; rw [ite_eq_left h, dite_eq_left h, seqSurvival_zero, ite_eq_right one_ne_zero, div_one]
      have h1le : 0 + 1 ≤ M.draft := h.2; unfold seqSurvival; rw [dite_eq_left h1le]
      let eqv0 : Fin v ≃ (Fin 1 → Fin v) := ⟨fun y _ => y, fun w => w 0, fun _ => rfl, fun w => by funext i; fin_cases i; rfl⟩
      rw [← Fintype.sum_equiv eqv0 (fun y => acceptedPathMass M c t 1 h1le (eqv0 y)) (fun w => acceptedPathMass M c t 1 h1le w) (fun _ => rfl)]
      refine sum_congr rfl fun y _ => ?_
      have hext : extendCtx c t 0 (fun _ : Fin 0 => y) = c := (by funext pos; unfold extendCtx; rw [dite_eq_right (by omega)])
      simp only [acceptedPathMass, one_mul, add_zero, eqv0, Equiv.coe_fn_mk, hext]
    · unfold condAcc draftOverlap; rw [ite_eq_right h, dite_eq_right h]
  · cases enabled
    · simp only [seqEmitted, Bool.false_eq_true, ↓reduceIte, emitted]
      have h0 : ∑ k ∈ range M.draft, ∏ i ∈ range (k + 1), condAcc M c t false i = 0 :=
        sum_eq_zero fun k _ => by rw [prod_range_succ, show condAcc M c t false k = 0 by simp [condAcc], mul_zero]
      linarith
    · simp only [seqEmitted, ↓reduceIte, emitted]; congr 1; exact sum_congr rfl fun k hk => hprod k (mem_range.mp hk)
/-- F02: Deployed-student speculative certificate — binds `EX08` directly to the deployed student's
own exact sequential conditional acceptance `condAcc student.net (data.ctx idx) (p.seqLen - 1) p.enableDraft`
at a strictly positive-weight evaluated deployment context `data.ctx idx` (`0 < data.weight idx`) and
exact policy position `p.seqLen - 1` (closing external acceptance injection, position/context
substitution, and zero-weight dummy-row selection). -/
theorem deployedSpeculativeCert {H : HubSpec} {n : ℕ} (p : DeploymentPolicy) (h : HardwareProfile)
    (teacher : Net H.d H.vocab H.ops.length) (student : HubModel H)
    (data : Sample H.vocab n) (idx : Fin (n + 1)) (_hpos : 0 < data.weight idx)
    (vld : Valid p h) (align : Aligned p H)
    (b : ℕ → ℝ)
    (hb : ∀ i < H.draft, 0 ≤ b i)
    (hl : ∀ i < H.draft, b i ≤ condAcc student.net (data.ctx idx) (p.seqLen - 1) p.enableDraft i) :
    let t₀ := p.seqLen - 1
    let c := data.ctx idx
    let acc := condAcc student.net c t₀ p.enableDraft
    ResourceBounds H (deriveMeter H p h) t₀ p.batchSize acc b ∧
    emitted H.draft acc = seqEmitted student.net c t₀ p.enableDraft ∧
    emitted H.draft b ≤ seqEmitted student.net c t₀ p.enableDraft ∧
    seqEmitted student.net c t₀ p.enableDraft ≤ 1 + H.draft ∧
    Balances H p h ∧
    ExecutableHub.lower teacher student.net t₀ data ≤ ExecutableHub.loss teacher student.net t₀ data ∧
    ExecutableHub.loss teacher student.net t₀ data ≤ ExecutableHub.upper teacher student.net t₀ data := by
  intro t₀ c acc; have hv : 0 < H.vocab := by have := (dimensions student.ok).2.2.1; omega
  have hd : student.net.draft = H.draft := congrArg HubSpec.draft student.shape
  obtain ⟨hbd, hdis, _, hem⟩ := condAcc_props student.net c t₀ hv p.enableDraft; rw [hd] at hem
  obtain ⟨rb, bal, _, lo, hi⟩ := EX08 p h teacher student data vld align b acc
    hb hl (fun i _ => (hbd i).2) (fun hf i _ => hdis hf i)
  refine ⟨rb, hem, ?_, ?_, bal, lo, hi⟩
  · rw [← hem]; exact rb.2.2.2.2.2.1
  · rw [← hem]; exact rb.2.2.2.2.2.2
private theorem canonicalGeOne {G : HubSpec} (ok : ready G = true) (c : Context G.vocab)
    (j : ℕ) (r : Fin G.rails) (q : Fin G.d) : 1 ≤ evalRails (canonicalModel G ok).net c j 0 r q := by
  let M := (canonicalModel G ok).net
  induction j generalizing r q with
  | zero =>
    have h0 := (canonicalRow ok (c 0)).2; rw [(canonicalRow ok (c 0)).1] at h0; change 1 ≤ M.embed.mat (c 0) q; rw [h0]; dsimp only
    have hcast : (1 : ℝ) ≤ ((2 * ((c 0).val + 1) : ℕ) : ℝ) := (by exact_mod_cast (show 1 ≤ 2 * ((c 0).val + 1) by omega)); split_ifs <;> linarith
  | succ j ih =>
    by_cases hj : j < G.ops.length
    · rw [show evalRails M c (j + 1) 0 r q = advance M c ⟨j, hj⟩ (evalRails M c j) 0 r q by simp only [evalRails, hj, ↓reduceDIte]]
      have hmix : 1 ≤ mixStep M c ⟨j, hj⟩ (evalRails M c j) 0 r q := by
        by_cases hr : 1 < G.rails
        · let P := asymMix (Nat.zero_lt_of_lt hr)
          have hu_nn : 0 ≤ (fun t => ∑ a, P.input a • evalRails M c j t a) 0 := fun l => by
            simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
            exact sum_nonneg fun a _ => mul_nonneg (by change 0 ≤ (G.rails : ℝ)⁻¹; positivity) (canonicalPosTrace ok c j a l).le
          have hbr0 : 0 ≤ branch (cache M c (fun t => ∑ a, P.input a • evalRails M c j t a))
              (fun t => ∑ a, P.input a • evalRails M c j t a) 0 (∑ a, P.input a • evalRails M c j 0 a) (M.stages ⟨j, hj⟩) q :=
            (canonicalStageMono ok c ⟨j, hj⟩ _ _ hu_nn le_rfl).1 q
          have hm1 : 1 ≤ (∑ k, P.mix r k • evalRails M c j 0 k) q := by
            simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
            calc (1 : ℝ) = ∑ k, P.mix r k := (P.rows r).symm
              _ = ∑ k, P.mix r k * 1 := by simp
              _ ≤ ∑ k, P.mix r k * evalRails M c j 0 k q := sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (ih k q) (P.pos r k)
          have hme : mixStep M c ⟨j, hj⟩ (evalRails M c j) 0 r q = (∑ k, P.mix r k • evalRails M c j 0 k) q +
              P.output r * branch (cache M c (fun t => ∑ a, P.input a • evalRails M c j t a))
                (fun t => ∑ a, P.input a • evalRails M c j t a) 0 (∑ a, P.input a • evalRails M c j 0 a) (M.stages ⟨j, hj⟩) q := (by unfold mixStep; rw [dite_eq_left (show 1 < M.rails from hr)]; rfl)
          rw [hme]; exact le_add_of_le_of_nonneg hm1 (mul_nonneg (by change 0 ≤ (r.val + 1 : ℝ); positivity) hbr0)
        · have hbr0 : 0 ≤ branch (cache M c (fun t => evalRails M c j t r)) (fun t => evalRails M c j t r) 0 (evalRails M c j 0 r) (M.stages ⟨j, hj⟩) q :=
            (canonicalStageMono ok c ⟨j, hj⟩ _ _ (fun l => (canonicalPosTrace ok c j r l).le) le_rfl).1 q
          have hme : mixStep M c ⟨j, hj⟩ (evalRails M c j) 0 r q = evalRails M c j 0 r q +
              branch (cache M c (fun t => evalRails M c j t r)) (fun t => evalRails M c j t r) 0 (evalRails M c j 0 r) (M.stages ⟨j, hj⟩) q := (by unfold mixStep; rw [dite_eq_right (show ¬ 1 < M.rails from hr)]; rfl)
          rw [hme]; exact le_add_of_le_of_nonneg (ih r q) hbr0
      unfold advance; split_ifs
      · change 1 ≤ mixStep M c ⟨j, hj⟩ (evalRails M c j) 0 r q + injection M.tables _ c 0 q
        rw [injectionCode]; refine le_add_of_le_of_nonneg hmix (List.sum_nonneg ?_); simp only [List.forall_mem_map]; intro a _; split_ifs <;> positivity
      · exact hmix
    · simp only [evalRails, hj, ↓reduceDIte]; exact ih r q
private theorem softmaxLast_ge_general {v : ℕ} (hv : 1 < v) (z : RVec v) (s : ℝ) (hs : (4 * v : ℝ) ≤ Real.exp s)
    (hgap : ∀ j : Fin v, j ≠ ⟨v - 1, by omega⟩ → z j ≤ z ⟨v - 1, by omega⟩ - s) : (4 / 5 : ℝ) ≤ softmaxVec z ⟨v - 1, by omega⟩ := by
  let last : Fin v := ⟨v - 1, by omega⟩; have hepos : 0 < Real.exp (z last) := Real.exp_pos _
  have hsum_pos : 0 < ∑ j : Fin v, Real.exp (z j) := sum_pos (fun j _ => Real.exp_pos _) ⟨last, mem_univ _⟩
  have hterm (j : Fin v) (hj : j ≠ last) : Real.exp (z j) ≤ Real.exp (z last) / (4 * v : ℝ) := by
    have h1 : Real.exp (z j) ≤ Real.exp (z last - s) := Real.exp_le_exp.mpr (hgap j hj); rw [Real.exp_sub] at h1
    exact h1.trans (div_le_div_of_nonneg_left hepos.le (by positivity) hs)
  have htot : ∑ j : Fin v, Real.exp (z j) ≤ (5 / 4 : ℝ) * Real.exp (z last) := by
    rw [← add_sum_erase _ _ (mem_univ last)]
    have hrest : ∑ j ∈ univ.erase last, Real.exp (z j) ≤ (1 / 4 : ℝ) * Real.exp (z last) := by
      calc ∑ j ∈ univ.erase last, Real.exp (z j)
          ≤ ∑ _j ∈ univ.erase last, Real.exp (z last) / (4 * v : ℝ) := sum_le_sum fun j hj => hterm j (mem_erase.mp hj).1
        _ = ((univ.erase last).card : ℝ) * (Real.exp (z last) / (4 * v : ℝ)) := by rw [sum_const, nsmul_eq_mul]
        _ ≤ (v : ℝ) * (Real.exp (z last) / (4 * v : ℝ)) := mul_le_mul_of_nonneg_right (by exact_mod_cast (show (univ.erase last).card ≤ v by rw [card_erase_of_mem (mem_univ last), card_univ, Fintype.card_fin]; omega)) (by positivity)
        _ = (1 / 4 : ℝ) * Real.exp (z last) := by have hv0 : (v : ℝ) ≠ 0 := (by positivity); field_simp [hv0]
    linarith
  change (4 / 5 : ℝ) ≤ Real.exp (z last) / ∑ j : Fin v, Real.exp (z j); rw [le_div_iff₀ hsum_pos]; linarith
/-- F02: Named deployed-student sequential MTP speculative emission certificate for all three MTP-bearing
architectures (`hubNemoChonk95B`, `hubQwen38Flash180B`, `v80ParetoHubCanonical`), explicitly certifying
the named pair `(T = canonicalModel G ok, S = exchangeModel ok hh)` on prompt token `0` at policy
position `p.seqLen - 1 = 0`, with strictly positive KL separation `0 < loss T S`, exact sequential
conditional survival `condAcc S.net c 0 true`, `4/5 ≤ condAcc 0`, `draftPinsker S.net ≤ condAcc 0`,
`emitted = seqEmitted S.net`, and `9/5 ≤ emitted b ≤ seqEmitted S.net ≤ 1 + G.draft` (ruling out any
uniform or `T = S` degenerate witness). -/
theorem mtpSpeculativeEmission :
    ∀ G ∈ [hubNemoChonk95B, hubQwen38Flash180B, v80ParetoHubCanonical],
      let p := mtpProbePolicy G
      ∃ (ok : ready G = true) (hh : 1 < G.head) (i0 : Fin G.vocab),
        let T := canonicalModel G ok
        let S := exchangeModel ok hh
        let c : Context G.vocab := fun _ => i0
        let acc := condAcc S.net c 0 true
        let b : ℕ → ℝ := fun k => if k = 0 ∧ 0 < G.draft then 4 / 5 else 0
        i0.val = 0 ∧
        0 < ExecutableHub.loss T.net S.net 0 (probe i0) ∧
        (4 / 5 : ℝ) ≤ acc 0 ∧ draftPinsker S.net c 0 true 0 ≤ acc 0 ∧
        (∀ k < G.draft, 0 ≤ acc k ∧ acc k ≤ 1) ∧
        ResourceBounds G (deriveMeter G p probeHardware) 0 1 acc b ∧
        Balances G p probeHardware ∧
        emitted G.draft acc = seqEmitted S.net c 0 true ∧
        (9 / 5 : ℝ) ≤ emitted G.draft b ∧
        emitted G.draft b ≤ seqEmitted S.net c 0 true ∧
        seqEmitted S.net c 0 true ≤ 1 + G.draft ∧
        ExecutableHub.lower T.net S.net 0 (probe i0) ≤ ExecutableHub.loss T.net S.net 0 (probe i0) ∧
        ExecutableHub.loss T.net S.net 0 (probe i0) ≤ ExecutableHub.upper T.net S.net 0 (probe i0) := by
  intro G mem p
  have hmem : G ∈ family := by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at mem; rcases mem with rfl | rfl | rfl <;> simp [family]
  have ok := List.all_eq_true.mp readyLedger G hmem; have hd := (dimensions ok).2.1; have hv := (dimensions ok).2.2.1
  have hh : 1 < G.head := of_decide_eq_true (List.all_eq_true.mp
    (show family.all (fun X => decide (1 < X.head)) = true by decide) G hmem)
  have hprops : 1 ≤ G.draft ∧ 20 ≤ G.d ∧ 3 ≤ G.vocab ∧ G.vocab ≤ 262144 := by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at mem; rcases mem with rfl | rfl | rfl <;> decide
  have v : Valid p probeHardware :=
    ⟨by simp [p, mtpProbePolicy, probePolicy], by simp [p, mtpProbePolicy, probePolicy],
     by simp [p, mtpProbePolicy, probePolicy], by simp [p, mtpProbePolicy, probePolicy],
     by simp [p, mtpProbePolicy, probePolicy], Nat.mul_pos (by decide) hd,
     dvd_mul_right 2 G.d, rfl, by simp [p, mtpProbePolicy, probePolicy], zero_le_one,
     by decide, by decide, by decide⟩
  let T := canonicalModel G ok; let S := exchangeModel ok hh
  let i0 : Fin G.vocab := ⟨0, by omega⟩; let i1 : Fin G.vocab := ⟨1, by omega⟩
  let c : Context G.vocab := fun _ => i0; let acc := condAcc S.net c 0 true
  let b : ℕ → ℝ := fun k => if k = 0 ∧ 0 < G.draft then 4 / 5 else 0
  have hloss_pos : 0 < ExecutableHub.loss T.net S.net 0 (probe i0) := by
    simp only [ExecutableHub.loss, probe, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty, add_zero, one_mul]
    exact (exchangePositive ok hh i0 i1 rfl rfl).2.2.2
  have htr : evalHidden S.net c G.ops.length 0 = evalHidden T.net (fun _ => i1) G.ops.length 0 := (by unfold evalHidden; rw [exchangeTrace ok hh i0 i1 (rowExchange ok hh i0 i1 rfl rfl).1]; rfl)
  let hS : RVec G.d := evalHidden S.net c G.ops.length 0
  have hhS1 (q : Fin G.d) : 1 ≤ hS q := (by dsimp only [hS]; rw [htr]; exact canonicalGeOne ok (fun _ => i1) G.ops.length T.net.primary q)
  let sH : ℝ := ∑ q : Fin G.d, hS q
  have hHge : (20 : ℝ) ≤ sH := by
    calc (20 : ℝ) ≤ (G.d : ℝ) := by exact_mod_cast hprops.2.1
      _ = ∑ _q : Fin G.d, (1 : ℝ) := by simp
      _ ≤ ∑ q : Fin G.d, hS q := sum_le_sum fun q _ => hhS1 q
  have hexp20 : (4 * G.vocab : ℝ) ≤ Real.exp 20 := by
    have h2e : (2 : ℝ) ≤ Real.exp 1 := (by linarith [Real.add_one_le_exp (1 : ℝ)])
    have hpow : (2 : ℝ) ^ 20 ≤ Real.exp 20 := by
      calc (2 : ℝ) ^ 20 ≤ (Real.exp 1) ^ 20 := pow_le_pow_left₀ (by norm_num) h2e 20
        _ = Real.exp ((20 : ℕ) * (1 : ℝ)) := (Real.exp_nat_mul 1 20).symm
        _ = Real.exp 20 := by norm_num
    exact (show (4 * G.vocab : ℝ) ≤ (2 : ℝ) ^ 20 by exact_mod_cast (show 4 * G.vocab ≤ 2 ^ 20 by omega)).trans hpow
  let last : Fin G.vocab := ⟨G.vocab - 1, by omega⟩
  have hheadS : S.net.head = S.net.embed.mat := (by unfold Net.head; split <;> rfl)
  have hrowS (k : Fin G.vocab) (hk : 2 ≤ k.val) : S.net.head k = T.net.head k := by
    rw [hheadS, (canonicalRow ok k).1]; funext q; let E : Lexicon G.d G.vocab G.head G.tails := T.net.embed
    change ({ E with rows := Matrix.of fun i => E.rows (Equiv.swap ⟨0, Nat.zero_lt_of_lt hh⟩ ⟨1, hh⟩ i) } : Lexicon G.d G.vocab G.head G.tails).mat k q = E.mat k q
    unfold Lexicon.mat; simp only [Matrix.of_apply]
    by_cases he : G.tails = []
    · rw [dite_eq_left he, dite_eq_left he, Matrix.of_apply]
      rw [Equiv.swap_apply_of_ne_of_ne (fun e => by have := congrArg Fin.val e; simp at this; omega) (fun e => by have := congrArg Fin.val e; simp at this; omega)]
    · rw [dite_eq_right he, dite_eq_right he]; by_cases hlt : k.val < G.head
      · rw [dite_eq_left hlt, dite_eq_left hlt, Matrix.of_apply]
        rw [Equiv.swap_apply_of_ne_of_ne (fun e => by have := congrArg Fin.val e; simp at this; omega) (fun e => by have := congrArg Fin.val e; simp at this; omega)]
      · rw [dite_eq_right hlt, dite_eq_right hlt]
  have hrowDiff (j : Fin G.vocab) (hj : j ≠ last) (q : Fin G.d) : S.net.head j q + 1 ≤ S.net.head last q := by
    have hlast_eq : S.net.head last q = ((2 * (last.val + 1) : ℕ) : ℝ) + if last.val < G.head ∧ q.val = last.val % G.d then 1 else 0 := (by rw [hrowS last (by dsimp only [last]; omega), (canonicalRow ok last).2])
    have hlast_ge : ((2 * (last.val + 1) : ℕ) : ℝ) ≤ S.net.head last q := (by rw [hlast_eq]; split_ifs <;> linarith)
    by_cases hj2 : 2 ≤ j.val
    · have hj_eq : S.net.head j q = ((2 * (j.val + 1) : ℕ) : ℝ) + if j.val < G.head ∧ q.val = j.val % G.d then 1 else 0 := (by rw [hrowS j hj2, (canonicalRow ok j).2])
      have hlt : j.val < last.val := (by have hne : j.val ≠ G.vocab - 1 := fun e => hj (Fin.ext e); have := j.isLt; dsimp only [last]; omega)
      have hcast : ((2 * (j.val + 1) : ℕ) : ℝ) + 2 ≤ ((2 * (last.val + 1) : ℕ) : ℝ) := (by exact_mod_cast (show 2 * (j.val + 1) + 2 ≤ 2 * (last.val + 1) by omega))
      rw [hj_eq]; split_ifs <;> linarith
    · have h01 : j = i0 ∨ j = i1 := (show j.val = 0 ∨ j.val = 1 by omega).elim (fun h0 => Or.inl (Fin.ext h0)) (fun h1 => Or.inr (Fin.ext h1))
      have hj_le5 : S.net.head j q ≤ 5 := by
        rcases h01 with rfl | rfl
        · rw [hheadS, (rowExchange ok hh i0 i1 rfl rfl).1, ← (canonicalRow ok i1).1, (canonicalRow ok i1).2]; dsimp only [i1]; split_ifs <;> norm_num
        · rw [hheadS, (rowExchange ok hh i0 i1 rfl rfl).2, ← (canonicalRow ok i0).1, (canonicalRow ok i0).2]; dsimp only [i0]; split_ifs <;> norm_num
      have h6 : (6 : ℝ) ≤ ((2 * (last.val + 1) : ℕ) : ℝ) := (by exact_mod_cast (show 6 ≤ 2 * (last.val + 1) by dsimp only [last]; omega)); linarith
  have hgap_vec (v₀ : RVec G.d) (hv0 : ∀ q, 0 ≤ v₀ q) (j : Fin G.vocab) (hj : j ≠ last) : lin S.net.head v₀ j ≤ lin S.net.head v₀ last - ∑ q, v₀ q := by
    have hdiff : ∑ q, v₀ q ≤ ∑ q, (S.net.head last q - S.net.head j q) * v₀ q := sum_le_sum fun q _ => by have := hrowDiff j hj q; nlinarith [hv0 q]
    have hlin_sub : lin S.net.head v₀ last - lin S.net.head v₀ j = ∑ q, (S.net.head last q - S.net.head j q) * v₀ q := by
      change ∑ q, S.net.head last q * v₀ q - ∑ q, S.net.head j q * v₀ q = _; rw [← sum_sub_distrib]; exact sum_congr rfl fun q _ => by ring
    linarith
  have hmain_last : (4 / 5 : ℝ) ≤ semantics S.net c 0 last := by
    unfold semantics evalLogits; rw [show S.net.bias = 0 from rfl, add_zero]
    exact softmaxLast_ge_general hv _ sH (hexp20.trans (Real.exp_le_exp.mpr hHge)) (fun j hj => hgap_vec hS (fun q => (zero_le_one.trans (hhS1 q))) j hj)
  have hdraft_last : (4 / 5 : ℝ) ≤ softmaxVec (evalDraft S.net c 0 ⟨0, hprops.1⟩) last := by
    unfold evalDraft; rw [show S.net.bias = 0 from rfl, add_zero]
    have hsm : lin (S.net.draftHeads ⟨0, hprops.1⟩) hS = (2 : ℝ) • hS := (by change (((0 : ℕ) + 2 : ℝ) • (1 : Rect G.d G.d)).mulVec hS = _; rw [Matrix.smul_mulVec, Matrix.one_mulVec]; norm_num)
    rw [show evalHidden S.net c G.ops.length 0 = hS from rfl, hsm]
    have h2sH : (20 : ℝ) ≤ ∑ q, ((2 : ℝ) • hS) q := (by have : ∑ q, ((2 : ℝ) • hS) q = 2 * sH := (by simp [sH, mul_sum]); linarith)
    exact softmaxLast_ge_general hv _ _ (hexp20.trans (Real.exp_le_exp.mpr h2sH)) (fun j hj => hgap_vec ((2 : ℝ) • hS) (fun q => by simp; linarith [hhS1 q]) j hj)
  obtain ⟨hbd, _, h0eq, _⟩ := condAcc_props S.net c 0 (by omega) true
  have hacc0 : (4 / 5 : ℝ) ≤ acc 0 := by
    dsimp only [acc]; rw [h0eq]; have hcond : (true = true ∧ 0 < S.net.draft) := ⟨rfl, hprops.1⟩
    unfold draftOverlap; rw [dite_eq_left hcond]; exact (le_min hmain_last hdraft_last).trans
      (single_le_sum (fun j _ => le_min ((normalized S.net c 0 (by omega)).1 j).le ((draftNormalized S.net c 0 ⟨0, hprops.1⟩ (by omega)).1 j).le) (mem_univ last))
  have hpin0 : draftPinsker S.net c 0 true 0 ≤ acc 0 := (by dsimp only [acc]; rw [h0eq]; exact (draftOverlapBridge S.net c 0 (by omega) true 0).2.1)
  have hcert := deployedSpeculativeCert p probeHardware T.net S (probe i0) 0 zero_lt_one v
    ⟨rfl, fun _ => le_rfl, fun _ => by simp [p, mtpProbePolicy, probePolicy]⟩ b
    (fun k _ => by dsimp only [b]; split_ifs <;> norm_num)
    (fun k hk => by dsimp only [b]; split_ifs with h0 <;> first | (rw [h0.1]; exact hacc0) | exact (hbd k).1)
  have hem : (9 / 5 : ℝ) ≤ emitted G.draft b := by
    obtain ⟨m, hm⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : G.draft ≠ 0); rw [hm]; unfold emitted; rw [sum_range_succ']
    have h0 : (∏ j ∈ range 1, b j) = 4 / 5 := (by simp [b, hm])
    have hnn : 0 ≤ ∑ k ∈ range m, ∏ j ∈ range (k + 1 + 1), b j := sum_nonneg fun k _ => prod_nonneg fun j _ => by dsimp only [b]; split_ifs <;> norm_num
    linarith
  exact ⟨ok, hh, i0, rfl, hloss_pos, hacc0, hpin0, fun k _ => hbd k, hcert.1, hcert.2.2.2.2.1, hcert.2.1,
    hem, hcert.2.2.1, hcert.2.2.2.1, hcert.2.2.2.2.2.1, hcert.2.2.2.2.2.2⟩
/-- F03: Perturbing a secondary rail `s ≠ M.primary` by `+δ` (leaving `M.primary` untouched at
`j = 0`) strictly increases every terminal primary-rail logit across arbitrary depth. -/
theorem secondaryRailInfluence {G : HubSpec} (ok : ready G = true) (hr : 1 < G.rails)
    (c : Context G.vocab) (s : Fin G.rails) (hs : s ≠ (canonicalModel G ok).net.primary)
    (δ : ℝ) (hδ : 0 < δ) :
    let M := (canonicalModel G ok).net
    let init₀ : ℕ → RailState G.rails G.d := fun t _ => M.embed.mat (c t)
    let init₁ : ℕ → RailState G.rails G.d :=
      fun t r => if r = s then M.embed.mat (c t) + fun _ => δ else M.embed.mat (c t)
    init₁ 0 M.primary = init₀ 0 M.primary ∧
    ∀ i : Fin G.vocab,
      (lin M.head (evalRailsFrom M c init₀ G.ops.length 0 M.primary) + M.bias) i <
      (lin M.head (evalRailsFrom M c init₁ G.ops.length 0 M.primary) + M.bias) i := by
  intro M init₀ init₁
  have hL : 0 < G.ops.length := by
    have h0 : 0 < nr G + nt G := by
      simp only [ready, Bool.and_eq_true, decide_eq_true_eq] at ok; exact ok.1.1.1.2.2.1
    cases hxs : G.ops with
    | nil => simp [hxs, nr, nt, tally] at h0
    | cons _ _ => simp
  have h0_le : ∀ r, init₀ 0 r ≤ init₁ 0 r := fun r q => by simp only [init₀, init₁]; split_ifs <;> simp [hδ.le]
  have h0_lt : ∀ q, init₀ 0 s q < init₁ 0 s q := fun q => by simp [init₀, init₁, hδ]
  have step_prop : ∀ j, 1 ≤ j →
      (∀ r, evalRailsFrom M c init₀ j 0 r ≤ evalRailsFrom M c init₁ j 0 r) ∧
      ∀ q, evalRailsFrom M c init₀ j 0 M.primary q < evalRailsFrom M c init₁ j 0 M.primary q := by
    intro j hj; induction j with
    | zero => omega
    | succ k ih =>
      by_cases hk : k < G.ops.length
      · have hle : ∀ r, evalRailsFrom M c init₀ k 0 r ≤ evalRailsFrom M c init₁ k 0 r := (by cases k with | zero => exact h0_le | succ m => exact (ih (Nat.succ_le_succ (Nat.zero_le _))).1)
        have hex : ∃ a : Fin G.rails, ∀ q, evalRailsFrom M c init₀ k 0 a q < evalRailsFrom M c init₁ k 0 a q := (by cases k with | zero => exact ⟨s, h0_lt⟩ | succ m => exact ⟨M.primary, (ih (Nat.succ_le_succ (Nat.zero_le _))).2⟩)
        let P := asymMix (Nat.zero_lt_of_lt hr)
        have hpmix : ∀ r a : Fin G.rails, 0 < P.mix r a := fun r a => by change 0 < (if r = a then (1/2 : ℝ) else 0) + (2 * (G.rails : ℝ))⁻¹; split_ifs <;> positivity
        have hpos0 (r : Fin G.rails) (q : Fin G.d) : 0 ≤ evalRailsFrom M c init₀ k 0 r q := (by change 0 ≤ evalRailsFrom M c (fun t _ => M.embed.mat (c t)) k 0 r q; rw [evalRailsFrom_embed]; exact (canonicalPosTrace ok c k r q).le)
        have hu_pos : 0 ≤ ∑ a, P.input a • evalRailsFrom M c init₀ k 0 a := fun q => by
          simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]; exact sum_nonneg fun a _ => mul_nonneg (by change 0 ≤ (G.rails : ℝ)⁻¹; positivity) (hpos0 a q)
        have hu_le : (∑ a, P.input a • evalRailsFrom M c init₀ k 0 a) ≤ (∑ a, P.input a • evalRailsFrom M c init₁ k 0 a) := fun q => by
          simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]; exact sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (hle a q) (by change 0 ≤ (G.rails : ℝ)⁻¹; positivity)
        have hbr := (canonicalStageMono ok c ⟨k, hk⟩ (fun t => ∑ a, P.input a • evalRailsFrom M c init₀ k t a) (fun t => ∑ a, P.input a • evalRailsFrom M c init₁ k t a) hu_pos hu_le).2
        have hmr : 1 < M.rails := hr
        have hlt_r (r : Fin G.rails) (q : Fin G.d) : evalRailsFrom M c init₀ (k+1) 0 r q < evalRailsFrom M c init₁ (k+1) 0 r q := by
          obtain ⟨a₀, ha₀⟩ := hex; have hsum_lt : (∑ a, P.mix r a • evalRailsFrom M c init₀ k 0 a) q < (∑ a, P.mix r a • evalRailsFrom M c init₁ k 0 a) q := by
            simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]; exact sum_lt_sum (fun a _ => mul_le_mul_of_nonneg_left (hle a q) (hpmix r a).le) ⟨a₀, mem_univ _, mul_lt_mul_of_pos_left (ha₀ q) (hpmix r a₀)⟩
          have ho : 0 ≤ P.output r := (by change 0 ≤ (r.val + 1 : ℝ); positivity)
          have hme (init : ℕ → RailState G.rails G.d) : mixStep M c ⟨k, hk⟩ (evalRailsFrom M c init k) 0 r q = (∑ a, P.mix r a • evalRailsFrom M c init k 0 a) q +
              P.output r * branch (cache M c (fun t => ∑ a, P.input a • evalRailsFrom M c init k t a)) (fun t => ∑ a, P.input a • evalRailsFrom M c init k t a) 0 (∑ a, P.input a • evalRailsFrom M c init k 0 a) (M.stages ⟨k, hk⟩) q := (by unfold mixStep; rw [dite_eq_left hmr]; rfl)
          have hstep : mixStep M c ⟨k, hk⟩ (evalRailsFrom M c init₀ k) 0 r q < mixStep M c ⟨k, hk⟩ (evalRailsFrom M c init₁ k) 0 r q := (by rw [hme init₀, hme init₁]; exact add_lt_add_of_lt_of_le hsum_lt (mul_le_mul_of_nonneg_left (hbr q) ho))
          simp only [evalRailsFrom, hk, ↓reduceDIte, advance]; split_ifs
          · exact add_lt_add_left hstep _
          · exact hstep
        exact ⟨fun r q => (hlt_r r q).le, hlt_r M.primary⟩
      · simp only [evalRailsFrom, hk, ↓reduceDIte]; exact ih (by omega)
  have hps : M.primary ≠ s := hs.symm
  refine ⟨by dsimp only [init₀, init₁]; split_ifs with h <;> first | exact (hps h).elim | rfl, fun i => ?_⟩
  have hrow := canonicalRow ok i; have hpos (q : Fin G.d) : 0 < M.head i q := (by rw [hrow.2]; dsimp only; split_ifs <;> positivity)
  have hpt := (step_prop G.ops.length hL).2; have hd : (univ : Finset (Fin G.d)).Nonempty := ⟨⟨0, (dimensions ok).2.1⟩, mem_univ _⟩
  simp only [Pi.add_apply, show M.bias = 0 from rfl, Pi.zero_apply, add_zero]
  change M.head i ⬝ᵥ evalRailsFrom M c init₀ G.ops.length 0 M.primary < M.head i ⬝ᵥ evalRailsFrom M c init₁ G.ops.length 0 M.primary
  exact sum_lt_sum_of_nonempty hd fun q _ => mul_lt_mul_of_pos_left (hpt q) (hpos q)
/-- F04: Whenever physical banks are fewer than read stages, at least one bank is genuinely shared. -/
theorem sharedBankWitness {G : HubSpec} (M : HubModel G) (h : G.banks < nt G) :
    ∃ b : Fin M.net.banks, 1 < bankUseCount M.net b ∧
      ∀ c s u, cache M.net c s b = cache M.net c u b := by
  obtain ⟨i, j, hij, heq⟩ := sharedBankCollision M h; let b := (readBanks M.net).get i
  have h1 : 1 < bankUseCount M.net b := by
    have hc : ∀ l : List (Fin M.net.banks), ∀ x y : Fin l.length, x ≠ y → l.get x = l.get y → 1 < l.count (l.get x) := by
      intro l; induction l with
      | nil => intro x; exact Fin.elim0 x
      | cons a xs ih =>
        intro x y hxy he; cases x using Fin.cases with
        | zero => cases y using Fin.cases with
          | zero => exact (hxy rfl).elim
          | succ y' =>
            have hpos : 0 < xs.count a := List.count_pos_iff.mpr ((show a = xs.get y' from he) ▸ List.get_mem xs y')
            change 1 < (a :: xs).count a; rw [List.count_cons_self]; omega
        | succ x' => cases y using Fin.cases with
          | zero =>
            have hpos : 0 < xs.count (xs.get x') := List.count_pos_iff.mpr (List.get_mem xs x')
            have he' : xs.get x' = a := he; change 1 < (a :: xs).count (xs.get x'); rw [he', List.count_cons_self, ← he']; omega
          | succ y' =>
            have hlt := ih x' y' (fun e => hxy (congrArg Fin.succ e)) he; change 1 < (a :: xs).count (xs.get x')
            rw [List.count_cons]; omega
    exact hc (readBanks M.net) i j hij heq
  exact ⟨b, h1, fun c s u => (sharedCache M.net c s u b).1 h1⟩
/-- F04: Explicit mixed `[0, 0, 1]` routing witness proving bank `0` is shared (independent of
consuming layer stream) while private bank `1` tracks its own consuming layer stream. -/
theorem mixedBankSemantics (c : Context 2) (s u : Stream 1) (hsu : s 0 0 ≠ u 0 0) :
    let M : Net 1 2 3 :=
      directNet 2 (Matrix.of fun _ _ => 1)
        ![.readKV 0 ⟨.full, 1, 1⟩, .readKV 0 ⟨.full, 1, 1⟩, .readKV 1 ⟨.full, 1, 1⟩]
        (Matrix.of fun _ _ => 1) 0 1 true
    let b0 : Fin M.banks := ⟨0, by decide⟩
    let b1 : Fin M.banks := ⟨1, by decide⟩
    bankUseCount M b0 = 2 ∧ bankUseCount M b1 = 1 ∧
    cache M c s b0 = cache M c u b0 ∧
    (cache M c s b1).2 0 0 ≠ (cache M c u b1).2 0 0 := by
  intro M b0 b1; have hc0 : bankUseCount M b0 = 2 := (by decide); have hc1 : bankUseCount M b1 = 1 := by decide
  refine ⟨hc0, hc1, (sharedCache M c s u b0).1 (by omega), ?_⟩; have h1s := (sharedCache M c s u b1).2 (by omega)
  have h1u := (sharedCache M c u s b1).2 (by omega); rw [h1s, h1u]
  simpa [M, directNet, lin, Matrix.mulVec, dotProduct] using hsu
/-- F04: Canonical `hubDeepSeekV41` routes its 40 CED reads uniformly across all 4 physical banks
(`10` reads per bank, every bank strictly shared). -/
theorem deepSeekBankCoverage :
    let M := (canonicalModel hubDeepSeekV41 (by decide)).net
    ∀ b : Fin M.banks, bankUseCount M b = 10 := by
  intro M b
  fin_cases b <;> decide
/-- F05: Exact activation faithfulness — identity `Expert` executes `Clamped-ReLU²` (`-1 ↦ 0`)
when `sq = true` and `SwiGLU` (`1 ↦ SiLU(1) < 1`) when `sq = false`. -/
theorem expertActivationFaithful :
    let eSq : Expert 1 1 true := ⟨1, fun h => Bool.noConfusion h, 1⟩
    let eGated : Expert 1 1 false := ⟨1, fun _ => 1, 1⟩
    eSq.run (fun _ => -1) 0 = 0 ∧
    eGated.run (fun _ => 1) 0 = V67.siluAct 1 ∧
    0 < V67.siluAct 1 ∧ V67.siluAct 1 < 1 := by
  intro eSq eGated
  have hsq : eSq.run (fun _ => -1) 0 = 0 := (by simp [eSq, Expert.run, lin, NemoChonkNano.clampedReLUSq])
  have hgt : eGated.run (fun _ => 1) 0 = V67.siluAct 1 := (by simp [eGated, Expert.run, lin, V67.swigluScalar])
  have hpos : 0 < V67.siluAct 1 := (by unfold V67.siluAct; positivity)
  have hlt : V67.siluAct 1 < 1 := (by unfold V67.siluAct; rw [div_lt_one (by positivity)]; linarith [Real.exp_pos (-1 : ℝ)])
  exact ⟨hsq, hgt, hpos, hlt⟩
/-- F05: Exact activation faithfulness — identity `Stage.feature` executes authentic `SwiGLU`
(`1 ↦ SiLU(1) < 1`, `4 ↦ 4 * SiLU(4) < 16`, closing the bilinear bypass), matching `denseFF`. -/
theorem stageFeatureSwiGLUFaithful {b : ℕ} (K : Cache 1 b) (s : Stream 1) (t : ℕ) :
    let F : Feature 1 1 := ⟨1, 1, 1⟩
    branch K s t (fun _ => 1) (.feature 1 F) 0 = V67.siluAct 1 ∧
    branch K s t (fun _ => 4) (.feature 1 F) 0 = 4 * V67.siluAct 4 ∧
    branch K s t (fun _ => 4) (.feature 1 F) 0 < 16 := by
  intro F
  have h1 : branch K s t (fun _ => 1) (.feature 1 F) 0 = V67.siluAct 1 := (by simp [branch, ExecutableHub.swigluOut, F, lin, V67.swigluScalar])
  have h4 : branch K s t (fun _ => 4) (.feature 1 F) 0 = 4 * V67.siluAct 4 := (by simp [branch, ExecutableHub.swigluOut, F, lin, V67.swigluScalar]; ring)
  have hlt : 4 * V67.siluAct 4 < 16 := by
    unfold V67.siluAct; have hden : (1 : ℝ) < 1 + Real.exp (-4) := (by linarith [Real.exp_pos (-4 : ℝ)])
    have hdiv : (4 : ℝ) / (1 + Real.exp (-4)) < 4 := (div_lt_iff₀ (by positivity)).mpr (by nlinarith); linarith
  exact ⟨h1, h4, by rw [h4]; exact hlt⟩
/-- F05: Non-degenerate diagonal rank-`p` multi-write and multi-head witness — on every `1 < p, 1 < a,
1 < z` DeltaProduct block, write `1` strictly writes diagonal entry `(1, 1) = 2 d^2 > 0`, and distinct
heads `0` and `1` produce strictly distinct readouts. -/
theorem deltaMultiWriteAndHeads (d p a z : ℕ) (hd : 0 < d) (hp : 1 < p) (ha : 1 < a) (hz : 1 < z)
    (s : Stream d) :
    let x : RVec d := fun _ => 1
    let D0 := seedDelta d p a z 0
    let D1 := seedDelta d p a z 1
    write D0 0 x ⟨1, hz⟩ ⟨1, ha⟩ = 2 * (d : ℝ) ^ 2 ∧
    0 < write D0 0 x ⟨1, hz⟩ ⟨1, ha⟩ ∧
    deltaMap D0 s 0 x x ⟨0, hd⟩ < deltaMap D1 s 0 x x ⟨0, hd⟩ := by
  intro x D0 D1; have hsum : ∑ _q : Fin d, x _q = (d : ℝ) := (by simp [x])
  have hw1 : write D0 0 x ⟨1, hz⟩ ⟨1, ha⟩ = 2 * (d : ℝ) ^ 2 := (by rw [seedDeltaWrite]; simp [hp, hsum])
  have hpos : 0 < write D0 0 x ⟨1, hz⟩ ⟨1, ha⟩ := (by rw [hw1]; positivity); refine ⟨hw1, hpos, ?_⟩
  have hq (hIdx : ℕ) (j : Fin a) : lin (seedDelta d p a z hIdx).query x j = (d : ℝ) + if j.val < d then 1 else 0 := by
    change ∑ q : Fin d, (if j.val = q.val then (2 : ℝ) else 1) * 1 = _
    have hsplit : ∀ q : Fin d, (if j.val = q.val then (2 : ℝ) else 1) * 1 = (1 : ℝ) + if j.val = q.val then 1 else 0 := fun q => by split_ifs <;> norm_num
    simp_rw [hsplit, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]; congr 1
    by_cases hjd : j.val < d
    · rw [ite_eq_left hjd, sum_eq_single_of_mem (⟨j.val, hjd⟩ : Fin d) (mem_univ _) (fun q _ hq => by simp [show j.val ≠ q.val from fun e => hq (Fin.ext e.symm)])]; simp
    · rw [ite_eq_right hjd]; exact sum_eq_zero fun q _ => by simp [show j.val ≠ q.val by omega]
  have hrow (hIdx : ℕ) (r : Fin z) :
      lin (write (seedDelta d p a z hIdx) 0 x) (lin (seedDelta d p a z hIdx).query x) r =
        if r.val < min p a then (((hIdx + 1) * (r.val + 1) : ℕ) : ℝ) * (d : ℝ) ^ 2 * ((d : ℝ) + if r.val < d then 1 else 0) else 0 := by
    change ∑ j : Fin a, write (seedDelta d p a z hIdx) 0 x r j * lin (seedDelta d p a z hIdx).query x j = _
    by_cases hr : r.val < min p a
    · have hra : r.val < a := (lt_min_iff.mp hr).2; have hrp : r.val < p := (lt_min_iff.mp hr).1
      rw [ite_eq_left hr, sum_eq_single_of_mem (⟨r.val, hra⟩ : Fin a) (mem_univ _)]
      · rw [seedDeltaWrite, hq]; simp [hrp, hsum]
      · intro j _ hj; rw [seedDeltaWrite]; simp [show r.val ≠ j.val from fun e => hj (Fin.ext e.symm)]
    · rw [ite_eq_right hr]; refine sum_eq_zero fun j _ => ?_; rw [seedDeltaWrite]; have : ¬ (r.val = j.val ∧ j.val < p) := (by omega); simp [this]
  have hev (hIdx : ℕ) : deltaMap (seedDelta d p a z hIdx) s 0 x x ⟨0, hd⟩ =
      ∑ r : Fin z, (if (0 : ℕ) = r.val then ((hIdx + 2 : ℕ) : ℝ) else 1) *
        (if r.val < min p a then (((hIdx + 1) * (r.val + 1) : ℕ) : ℝ) * (d : ℝ) ^ 2 * ((d : ℝ) + if r.val < d then 1 else 0) else 0) := by
    change ∑ r : Fin z, _ * lin (write (seedDelta d p a z hIdx) 0 x) (lin (seedDelta d p a z hIdx).query x) r = _
    exact sum_congr rfl fun r _ => by rw [hrow]; rfl
  rw [hev 0, hev 1]; refine sum_lt_sum (fun r _ => ?_) ⟨⟨0, by omega⟩, mem_univ _, ?_⟩
  · split_ifs
    · have ht : 0 ≤ ((r.val : ℝ) + 1) * (d : ℝ) ^ 2 * ((d : ℝ) + 1) := (by positivity); push_cast; linarith
    · have ht : 0 ≤ ((r.val : ℝ) + 1) * (d : ℝ) ^ 2 * (d : ℝ) := (by positivity); push_cast; linarith
    · simp
    · have ht : 0 ≤ ((r.val : ℝ) + 1) * (d : ℝ) ^ 2 * ((d : ℝ) + 1) := (by positivity); push_cast; linarith
    · have ht : 0 ≤ ((r.val : ℝ) + 1) * (d : ℝ) ^ 2 * (d : ℝ) := (by positivity); push_cast; linarith
    · simp
  · have hmin : 0 < min p a := lt_min (by omega) (by omega); simp only [hmin, ↓reduceIte, hd]; push_cast
    have hdpos : (0 : ℝ) < d := Nat.cast_pos.mpr hd; nlinarith [sq_pos_of_pos hdpos]
/-- F05: Full rank-`m` (`m = min p (min a z)`, when `m ≤ d`) non-degeneracy of `seedDelta` — proving:
(1) strictly positive `m × m` diagonal minor of the recurrent state matrix `write D 0 x`,
(2) `m`-dimensional linear independence of the linear readout `deltaMap D s 0 x`,
(3) explicit obstruction to ANY rank-`< m` factorization `(lin U).comp (lin V)`,
(4) strict multi-head non-collinearity (`1 < m`) between head `0` and head `1`, and
(5) concrete rank-`3` realization for `hubNemoChonk95B` and `v80ParetoHubCanonical`. -/
theorem deltaRankNonDegenerate (d p a z hIdx : ℕ) (hd : 0 < d) (hmd : min p (min a z) ≤ d)
    (s : Stream d) :
    let m := min p (min a z)
    let x : RVec d := fun _ => 1
    let D := seedDelta d p a z hIdx
    let S := write D 0 x
    let sub : Matrix (Fin m) (Fin m) ℝ :=
      S.submatrix (fun k => ⟨k.val, lt_of_lt_of_le k.isLt (by omega)⟩)
        (fun k => ⟨k.val, lt_of_lt_of_le k.isLt (by omega)⟩)
    Matrix.det sub = ∏ k : Fin m, (((hIdx + 1) * (k.val + 1) : ℕ) : ℝ) * (d : ℝ) ^ 2 ∧
    0 < Matrix.det sub ∧
    LinearIndependent ℝ (fun k : Fin m =>
      deltaMap D s 0 x (Pi.single (⟨k.val, lt_of_lt_of_le k.isLt hmd⟩ : Fin d) 1)) ∧
    (∀ r < m, ∀ (U : Rect d r) (V : Rect r d), deltaMap D s 0 x ≠ (lin U).comp (lin V)) ∧
    (1 < m → ¬ ∃ c : ℝ,
      deltaMap (seedDelta d p a z 1) s 0 x x = c • deltaMap (seedDelta d p a z 0) s 0 x x) ∧
    (min 3 (min 128 64) = 3 ∧ min 3 (min 128 64) ≤ 3072 ∧
     min 3 (min 128 128) = 3 ∧ min 3 (min 128 128) ≤ 2560) := by
  intro m x D S sub; have hsum : ∑ _q : Fin d, x _q = (d : ℝ) := (by simp [x]); have hmp : m ≤ p := min_le_left _ _
  have hma : m ≤ a := (min_le_right _ _).trans (min_le_left _ _); have hmz : m ≤ z := (min_le_right _ _).trans (min_le_right _ _)
  let c : Fin m → ℝ := fun k => (((hIdx + 1) * (k.val + 1) : ℕ) : ℝ) * (d : ℝ) ^ 2
  have hcpos (k : Fin m) : 0 < c k := (by dsimp only [c]; have : (0 : ℝ) < d := Nat.cast_pos.mpr hd; positivity)
  have hsub_diag : sub = Matrix.diagonal c := by
    ext i j; simp only [sub, Matrix.submatrix_apply, Matrix.diagonal_apply, S, D, seedDeltaWrite, hsum, c]
    by_cases hij : i = j
    · subst hij; simp [lt_of_lt_of_le i.isLt hmp]
    · have hne : i.val ≠ j.val := fun e => hij (Fin.ext e); simp [hij, hne]
  have hdet : Matrix.det sub = ∏ k : Fin m, c k := (by rw [hsub_diag, Matrix.det_diagonal])
  have hdet_pos : 0 < Matrix.det sub := (by rw [hdet]; exact prod_pos fun k _ => hcpos k)
  let eBasis : Fin m → RVec d := fun k => Pi.single (⟨k.val, lt_of_lt_of_le k.isLt hmd⟩ : Fin d) 1
  let u : Fin m → RVec d := fun k => deltaMap D s 0 x (eBasis k)
  have hu_eval (k q : Fin m) : u k ⟨q.val, lt_of_lt_of_le q.isLt hmd⟩ =
      (∑ r : Fin m, c r) + c k + ((hIdx + 1 : ℕ) : ℝ) * c q + if q = k then ((hIdx + 1 : ℕ) : ℝ) * c q else 0 := by
    have hqk (j : Fin a) : lin D.query (eBasis k) j = 1 + if j.val = k.val then 1 else 0 := by
      change ∑ t : Fin d, (if j.val = t.val then (2 : ℝ) else 1) * eBasis k t = _
      rw [sum_eq_single_of_mem (⟨k.val, lt_of_lt_of_le k.isLt hmd⟩ : Fin d) (mem_univ _)]
      · simp [eBasis]; split_ifs <;> norm_num
      · intro t _ ht; simp [eBasis, Pi.single_eq_of_ne ht]
    have hwk (r : Fin z) : lin S (lin D.query (eBasis k)) r = if hr : r.val < m then c ⟨r.val, hr⟩ * (1 + if r.val = k.val then 1 else 0) else 0 := by
      change ∑ j : Fin a, write D 0 x r j * lin D.query (eBasis k) j = _
      by_cases hr : r.val < m
      · rw [dite_eq_left hr, sum_eq_single_of_mem (⟨r.val, lt_of_lt_of_le hr hma⟩ : Fin a) (mem_univ _)]
        · rw [seedDeltaWrite, hqk]; simp [lt_of_lt_of_le hr hmp, hsum, c]
        · intro j _ hj; rw [seedDeltaWrite]; simp [show r.val ≠ j.val from fun e => hj (Fin.ext e.symm)]
      · rw [dite_eq_right hr]; refine sum_eq_zero fun j _ => ?_; rw [seedDeltaWrite]
        have : ¬ (r.val = j.val ∧ j.val < p) := by rintro ⟨he, hpj⟩; have h1 := r.isLt; have h2 := j.isLt; exact hr (show r.val < min p (min a z) by omega)
        simp [this]
    change ∑ r : Fin z, (if q.val = r.val then ((hIdx + 2 : ℕ) : ℝ) else 1) * lin S (lin D.query (eBasis k)) r = _
    have hsplit : ∀ r : Fin z, (if q.val = r.val then ((hIdx + 2 : ℕ) : ℝ) else 1) * lin S (lin D.query (eBasis k)) r =
        lin S (lin D.query (eBasis k)) r + if q.val = r.val then ((hIdx + 1 : ℕ) : ℝ) * lin S (lin D.query (eBasis k)) r else 0 := fun r => by split_ifs <;> push_cast <;> ring
    simp_rw [hsplit, sum_add_distrib]
    have hsum1 : ∑ r : Fin z, lin S (lin D.query (eBasis k)) r = (∑ r : Fin m, c r) + c k := by
      rw [← sum_subset (s₁ := univ.image (Fin.castLE hmz)) (subset_univ _)]
      · rw [sum_image (fun i _ j _ hij => Fin.castLE_injective hmz hij)]
        have hterm (r : Fin m) : lin S (lin D.query (eBasis k)) (Fin.castLE hmz r) = c r + if r = k then c r else 0 := by
          rw [hwk, Fin.val_castLE, dite_eq_left r.isLt]; by_cases hrk : r = k
          · subst hrk; simp; ring
          · simp [hrk, show r.val ≠ k.val from fun e => hrk (Fin.ext e)]
        simp_rw [hterm, sum_add_distrib]; congr 1; rw [sum_eq_single_of_mem k (mem_univ _) (fun b _ hb => by simp [hb])]; simp
      · intro r _ hr; rw [hwk, dite_eq_right]; intro hrm; exact hr (mem_image.mpr ⟨⟨r.val, hrm⟩, mem_univ _, Fin.ext rfl⟩)
    have hsum2 : ∑ r : Fin z, (if q.val = r.val then ((hIdx + 1 : ℕ) : ℝ) * lin S (lin D.query (eBasis k)) r else 0) =
        ((hIdx + 1 : ℕ) : ℝ) * c q + if q = k then ((hIdx + 1 : ℕ) : ℝ) * c q else 0 := by
      rw [sum_eq_single_of_mem (⟨q.val, lt_of_lt_of_le q.isLt hmz⟩ : Fin z) (mem_univ _)]
      · rw [hwk, dite_eq_left q.isLt]; by_cases hqk' : q = k
        · subst hqk'; simp; ring
        · simp [hqk', show q.val ≠ k.val from fun e => hqk' (Fin.ext e)]
      · intro r _ hr; simp [show q.val ≠ r.val from fun e => hr (Fin.ext e.symm)]
    rw [hsum1, hsum2]; ring
  have hli : LinearIndependent ℝ u := by
    rw [Fintype.linearIndependent_iff]; intro α hα
    let A : ℝ := ∑ k : Fin m, α k; let B : ℝ := ∑ k : Fin m, α k * c k; let w₀ : ℝ := ∑ r : Fin m, c r; let s₀ : ℝ := ((hIdx + 1 : ℕ) : ℝ)
    have hs₀ : 0 < s₀ := (by dsimp only [s₀]; positivity)
    have heq (q : Fin m) : (w₀ * A + B) + s₀ * c q * (A + α q) = 0 := by
      have hq0 := congrFun hα ⟨q.val, lt_of_lt_of_le q.isLt hmd⟩; simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply] at hq0
      have hrw : ∑ k : Fin m, α k * u k ⟨q.val, lt_of_lt_of_le q.isLt hmd⟩ = (w₀ * A + B) + s₀ * c q * (A + α q) := by
        simp_rw [hu_eval, mul_add, sum_add_distrib]
        have h1 : ∑ k : Fin m, α k * w₀ = w₀ * A := (by rw [← sum_mul]; ring)
        have h2 : ∑ k : Fin m, α k * (s₀ * c q) = s₀ * c q * A := (by rw [← sum_mul]; ring)
        have h3 : ∑ k : Fin m, α k * (if q = k then s₀ * c q else 0) = s₀ * c q * α q := by
          rw [sum_eq_single_of_mem q (mem_univ _) (fun k _ hk => by simp [hk.symm])]; simp; ring
        dsimp only [w₀, s₀, B] at h1 h2 h3 ⊢; linarith
      linarith
    have hAB : w₀ * A + B = 0 := by
      have hsum_q : ∑ q : Fin m, c q * (A + α q) = -(m : ℝ) * s₀⁻¹ * (w₀ * A + B) := by
        have hterm (q : Fin m) : c q * (A + α q) = -s₀⁻¹ * (w₀ * A + B) := (by have hq := heq q; have hsne : s₀ ≠ 0 := hs₀.ne'; field_simp [hsne]; linarith)
        simp_rw [hterm, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
      have hlhs : ∑ q : Fin m, c q * (A + α q) = w₀ * A + B := by
        simp_rw [mul_add, sum_add_distrib, ← sum_mul]; dsimp only [w₀, B]; congr 1; exact sum_congr rfl fun q _ => mul_comm _ _
      have hfac : (1 + (m : ℝ) * s₀⁻¹) * (w₀ * A + B) = 0 := (by linarith); have hpos : 0 < 1 + (m : ℝ) * s₀⁻¹ := (by positivity)
      exact (mul_eq_zero.mp hfac).resolve_left hpos.ne'
    have hαA (q : Fin m) : α q = -A := by
      have hq := heq q; rw [hAB, zero_add] at hq; have hne : s₀ * c q ≠ 0 := (mul_pos hs₀ (hcpos q)).ne'
      have hz := (mul_eq_zero.mp hq).resolve_left hne; linarith
    have hA0 : A = 0 := by
      have hsumA : A = ∑ q : Fin m, (-A) := (by dsimp only [A]; exact sum_congr rfl fun q _ => hαA q)
      rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at hsumA; have hfac : (1 + (m : ℝ)) * A = 0 := (by linarith)
      have hpos : (0 : ℝ) < 1 + (m : ℝ) := (by positivity); exact (mul_eq_zero.mp hfac).resolve_left hpos.ne'
    intro q; rw [hαA q, hA0, neg_zero]
  have hobstr : ∀ r < m, ∀ (U : Rect d r) (V : Rect r d), deltaMap D s 0 x ≠ (lin U).comp (lin V) := by
    intro r hr U V heq
    have hliV : LinearIndependent ℝ (fun k : Fin m => lin V (eBasis k)) := by
      rw [Fintype.linearIndependent_iff]; intro α hα
      have hαu : ∑ k : Fin m, α k • u k = 0 := by
        have hcomp (k : Fin m) : u k = lin U (lin V (eBasis k)) := (by dsimp only [u]; rw [heq]; rfl)
        simp_rw [hcomp]
        have hlin : ∑ k : Fin m, α k • lin U (lin V (eBasis k)) = lin U (∑ k : Fin m, α k • lin V (eBasis k)) := by
          change ∑ k : Fin m, α k • U.mulVecLin (lin V (eBasis k)) = U.mulVecLin (∑ k : Fin m, α k • lin V (eBasis k))
          rw [map_sum]; exact sum_congr rfl fun k _ => (U.mulVecLin.map_smul _ _).symm
        rw [hlin, hα, map_zero]
      exact (Fintype.linearIndependent_iff.mp hli) α hαu
    have hcard := hliV.fintype_card_le_finrank; simp only [Fintype.card_fin, Module.finrank_pi] at hcard; omega
  have hnoncol : 1 < m → ¬ ∃ c₀ : ℝ,
      deltaMap (seedDelta d p a z 1) s 0 x x = c₀ • deltaMap (seedDelta d p a z 0) s 0 x x := by
    intro hm1 ⟨c₀, hc₀⟩
    let T : ℝ := ∑ r : Fin m, ((r.val + 1 : ℕ) : ℝ)
    let K : ℝ := (d : ℝ) ^ 2 * ((d : ℝ) + 1)
    have hTpos : 0 < T := sum_pos (fun r _ => by positivity) ⟨⟨0, by omega⟩, mem_univ _⟩
    have hKpos : 0 < K := by
      have : (0 : ℝ) < d := Nat.cast_pos.mpr hd; dsimp only [K]; positivity
    have heval (hI : ℕ) (q : Fin m) :
        deltaMap (seedDelta d p a z hI) s 0 x x ⟨q.val, lt_of_lt_of_le q.isLt hmd⟩ =
          ((hI + 1 : ℕ) : ℝ) * K * (T + ((hI + 1 : ℕ) : ℝ) * ((q.val + 1 : ℕ) : ℝ)) := by
      have hqx (j : Fin a) (hjd : j.val < d) : lin (seedDelta d p a z hI).query x j = (d : ℝ) + 1 := by
        change ∑ t : Fin d, (if j.val = t.val then (2 : ℝ) else 1) * 1 = _
        have hsp : ∀ t : Fin d, (if j.val = t.val then (2 : ℝ) else 1) * 1 =
            (1 : ℝ) + if j.val = t.val then 1 else 0 := fun t => by split_ifs <;> norm_num
        simp_rw [hsp, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
        congr 1; rw [sum_eq_single_of_mem (⟨j.val, hjd⟩ : Fin d) (mem_univ _)]
        · simp
        · intro t _ ht; simp [show j.val ≠ t.val from fun e => ht (Fin.ext e.symm)]
      have hwx (r : Fin z) : lin (write (seedDelta d p a z hI) 0 x) (lin (seedDelta d p a z hI).query x) r =
          if hr : r.val < m then ((hI + 1 : ℕ) : ℝ) * K * ((r.val + 1 : ℕ) : ℝ) else 0 := by
        change ∑ j : Fin a, write (seedDelta d p a z hI) 0 x r j * lin (seedDelta d p a z hI).query x j = _
        by_cases hr : r.val < m
        · rw [dite_eq_left hr, sum_eq_single_of_mem (⟨r.val, lt_of_lt_of_le hr hma⟩ : Fin a) (mem_univ _)]
          · rw [seedDeltaWrite, hqx _ (lt_of_lt_of_le hr hmd)]
            simp [lt_of_lt_of_le hr hmp, hsum, K]; ring
          · intro j _ hj; rw [seedDeltaWrite]; simp [show r.val ≠ j.val from fun e => hj (Fin.ext e.symm)]
        · rw [dite_eq_right hr]; refine sum_eq_zero fun j _ => ?_
          rw [seedDeltaWrite]
          have : ¬ (r.val = j.val ∧ j.val < p) := by
            rintro ⟨he, hpj⟩; have h1 := r.isLt; have h2 := j.isLt
            have h3 : r.val < min p (min a z) := (by omega); exact hr h3
          simp [this]
      change ∑ r : Fin z, (if q.val = r.val then ((hI + 2 : ℕ) : ℝ) else 1) *
          lin (write (seedDelta d p a z hI) 0 x) (lin (seedDelta d p a z hI).query x) r = _
      have hsp (r : Fin z) : (if q.val = r.val then ((hI + 2 : ℕ) : ℝ) else 1) *
            lin (write (seedDelta d p a z hI) 0 x) (lin (seedDelta d p a z hI).query x) r =
          lin (write (seedDelta d p a z hI) 0 x) (lin (seedDelta d p a z hI).query x) r +
            if q.val = r.val then ((hI + 1 : ℕ) : ℝ) *
              lin (write (seedDelta d p a z hI) 0 x) (lin (seedDelta d p a z hI).query x) r else 0 := by
        split_ifs <;> push_cast <;> ring
      simp_rw [hsp, sum_add_distrib]
      have h1 : ∑ r : Fin z, lin (write (seedDelta d p a z hI) 0 x) (lin (seedDelta d p a z hI).query x) r =
          ((hI + 1 : ℕ) : ℝ) * K * T := by
        rw [← sum_subset (s₁ := univ.image (Fin.castLE hmz)) (subset_univ _)]
        · rw [sum_image (fun i _ j _ hij => Fin.castLE_injective hmz hij)]
          simp_rw [hwx, Fin.val_castLE, dite_eq_left (Fin.isLt _), ← mul_sum]; rfl
        · intro r _ hr; rw [hwx, dite_eq_right]; intro hrm
          exact hr (mem_image.mpr ⟨⟨r.val, hrm⟩, mem_univ _, Fin.ext rfl⟩)
      have h2 : ∑ r : Fin z, (if q.val = r.val then ((hI + 1 : ℕ) : ℝ) *
            lin (write (seedDelta d p a z hI) 0 x) (lin (seedDelta d p a z hI).query x) r else 0) =
          ((hI + 1 : ℕ) : ℝ) * (((hI + 1 : ℕ) : ℝ) * K * ((q.val + 1 : ℕ) : ℝ)) := by
        rw [sum_eq_single_of_mem (⟨q.val, lt_of_lt_of_le q.isLt hmz⟩ : Fin z) (mem_univ _)]
        · rw [hwx, dite_eq_left q.isLt]; simp
        · intro r _ hr; simp [show q.val ≠ r.val from fun e => hr (Fin.ext e.symm)]
      rw [h1, h2]; ring
    have h0 := congrFun hc₀ ⟨0, by omega⟩; have h1 := congrFun hc₀ ⟨1, by omega⟩
    simp only [Pi.smul_apply, smul_eq_mul] at h0 h1; rw [heval 1 ⟨0, by omega⟩, heval 0 ⟨0, by omega⟩] at h0
    rw [heval 1 ⟨1, by omega⟩, heval 0 ⟨1, by omega⟩] at h1; norm_num at h0 h1
    nlinarith [mul_pos hKpos hTpos]
  exact ⟨hdet, hdet_pos, hli, hobstr, hnoncol, ⟨by decide, by decide, by decide, by decide⟩⟩
private theorem write_zero_input {d r a b : ℕ} (D : Delta d r a b) (S : Rect b a) :
    write D S 0 = D.decay • S := by
  unfold write
  suffices ∀ (l : List (Fin r)) (M : Rect b a),
      l.foldl (fun B i => Matrix.of (deltaStep 1 (D.beta i) (lin (D.key i) 0) (lin (D.val i) 0) B)) M = M from
    this (List.finRange r) (D.decay • S)
  intro l; induction l with
  | nil => intro M; rfl
  | cons i tl ih =>
    intro M; rw [List.foldl_cons]
    have hstep : Matrix.of (deltaStep 1 (D.beta i) (lin (D.key i) 0) (lin (D.val i) 0) M) = M := by
      ext r₀ j₀; simp [deltaStep]
    rw [hstep, ih]
private theorem prior_impulse {d r a b : ℕ} (D : Delta d r a b) (x : RVec d) :
    let s : Stream d := fun t => if t = 0 then x else 0
    ∀ k : ℕ, prior D s (k + 1) = D.decay ^ k • write D 0 x := by
  intro s k; induction k with
  | zero => simp [prior, s]
  | succ k ih =>
    change write D (prior D s (k + 1)) (s (k + 1)) = _
    rw [ih, show s (k + 1) = 0 by simp [s], write_zero_input, smul_smul, pow_succ']
private theorem write_continuous_smul {d r a b : ℕ} (D : Delta d r a b) (S : Rect b a) (x : RVec d) :
    ∀ r₀ j₀, Continuous (fun ε : ℝ => write D S (ε • x) r₀ j₀) := by
  have hlin_smul {m : ℕ} (A : Rect m d) (ε : ℝ) (i : Fin m) :
      lin A (ε • x) i = ε * lin A x i := by
    change ∑ j : Fin d, A i j * (ε * x j) = ε * ∑ j : Fin d, A i j * x j
    rw [mul_sum]; exact sum_congr rfl fun j _ => by ring
  suffices ∀ (l : List (Fin r)) (B : ℝ → Rect b a),
      (∀ r₀ j₀, Continuous (fun ε => B ε r₀ j₀)) →
      ∀ r₀ j₀, Continuous (fun ε =>
        (l.foldl (fun M i => Matrix.of (deltaStep 1 (D.beta i) (lin (D.key i) (ε • x))
          (lin (D.val i) (ε • x)) M)) (B ε)) r₀ j₀) from
    this (List.finRange r) (fun _ => D.decay • S) (fun _ _ => continuous_const)
  intro l; induction l with
  | nil => intro B hB r₀ j₀; exact hB r₀ j₀
  | cons i tl ih =>
    intro B hB r₀ j₀
    apply ih (fun ε => Matrix.of (deltaStep 1 (D.beta i) (lin (D.key i) (ε • x)) (lin (D.val i) (ε • x)) (B ε))); intro r₁ j₁
    simp only [Matrix.of_apply, deltaStep, matVec, hlin_smul]
    exact (continuous_const.mul ((hB r₁ j₁).sub ((continuous_const.mul
      (continuous_finsetSum _ fun l _ => (hB r₁ l).mul (continuous_id.mul continuous_const))).mul
      (continuous_id.mul continuous_const)))).add
      ((continuous_const.mul (continuous_id.mul continuous_const)).mul (continuous_id.mul continuous_const))
private theorem deltaMap_impulse_limit {d r a b : ℕ} (D : Delta d r a b) (x : RVec d)
    (k : ℕ) (q : Fin d) :
    let s : Stream d := fun t => if t = 0 then x else 0
    Tendsto (fun ε : ℝ => ε⁻¹ * deltaMap D s (k + 1) (ε • x) (ε • x) q)
      (nhdsWithin 0 (Set.Ioi 0))
      (nhds (D.decay ^ (k + 1) * deltaMap D s 0 x x q)) := by
  intro s
  let G (ε : ℝ) : ℝ := lin D.out (lin (write D (prior D s (k + 1)) (ε • x)) (lin D.query x)) q
  have hcont : Continuous G := by
    dsimp only [G]
    change Continuous (fun ε => ∑ r₀ : Fin b, D.out q r₀ *
      ∑ j₀ : Fin a, write D (prior D s (k + 1)) (ε • x) r₀ j₀ * lin D.query x j₀)
    exact continuous_finsetSum _ fun r₀ _ => continuous_const.mul
      (continuous_finsetSum _ fun j₀ _ => (write_continuous_smul D _ x r₀ j₀).mul continuous_const)
  have hG0 : G 0 = D.decay ^ (k + 1) * deltaMap D s 0 x x q := by
    dsimp only [G]; rw [zero_smul, prior_impulse, write_zero_input, smul_smul, ← pow_succ']
    have hsmul (M : Rect b a) (c : ℝ) :
        lin D.out (lin (c • M) (lin D.query x)) q = c * lin D.out (lin M (lin D.query x)) q := by
      change ∑ r₀ : Fin b, D.out q r₀ * ∑ j₀ : Fin a, (c * M r₀ j₀) * lin D.query x j₀ =
        c * ∑ r₀ : Fin b, D.out q r₀ * ∑ j₀ : Fin a, M r₀ j₀ * lin D.query x j₀
      rw [mul_sum]; refine sum_congr rfl fun r₀ _ => ?_
      rw [mul_left_comm]; congr 1; rw [mul_sum]; exact sum_congr rfl fun j₀ _ => by ring
    simpa [deltaMap, prior] using hsmul (write D 0 x) (D.decay ^ (k + 1))
  have hev : (fun ε : ℝ => ε⁻¹ * deltaMap D s (k + 1) (ε • x) (ε • x) q) =ᶠ[nhdsWithin 0 (Set.Ioi 0)] G := by
    filter_upwards [self_mem_nhdsWithin] with ε hε
    have hne : ε ≠ 0 := ne_of_gt hε
    have hq : lin D.query (ε • x) = ε • lin D.query x := by
      funext j; change ∑ t : Fin d, D.query j t * (ε * x t) = ε * ∑ t : Fin d, D.query j t * x t
      rw [mul_sum]; exact sum_congr rfl fun t _ => by ring
    have hdm : deltaMap D s (k + 1) (ε • x) (ε • x) q = ε * G ε := by
      change lin D.out (lin (write D (prior D s (k + 1)) (ε • x)) (lin D.query (ε • x))) q = ε * G ε; rw [hq]; dsimp only [G]
      change ∑ r₀ : Fin b, D.out q r₀ * ∑ j₀ : Fin a, write D (prior D s (k + 1)) (ε • x) r₀ j₀ *
          (ε * lin D.query x j₀) =
        ε * ∑ r₀ : Fin b, D.out q r₀ * ∑ j₀ : Fin a, write D (prior D s (k + 1)) (ε • x) r₀ j₀ *
          lin D.query x j₀
      rw [mul_sum]; refine sum_congr rfl fun r₀ _ => ?_
      rw [mul_left_comm]; congr 1; rw [mul_sum]; exact sum_congr rfl fun j₀ _ => by ring
    rw [hdm, inv_mul_cancel_left₀ hne]
  exact ((hcont.continuousAt.tendsto.mono_left nhdsWithin_le_nhds).congr' hev.symm).trans (by rw [hG0])
/-- F05: All-time multi-head irreducibility — for every multi-head DeltaProduct block (`1 < n`,
`0 < d, p, a, z`), NO single head `D* : Delta d p' a' z'` (of ANY write rank `p'` or state dimensions
`a', z'`) can match the multi-head `branch` across all streams, steps, and inputs, proved via the
strictly positive Hankel determinant `c₁ c₃ - c₂² > 0` of distinct per-head decays `(h + 1) / (h + 2)`. -/
theorem deltaMultiHeadIrreducible {d b : ℕ} (K : Cache d b) (p n a z : ℕ)
    (hd : 0 < d) (hp : 0 < p) (hn : 1 < n) (ha : 0 < a) (hz : 0 < z)
    (p' a' z' : ℕ) (Dstar : Delta d p' a' z') :
    ¬ (∀ s t y, branch K s t y (.multi p n a z (fun h => seedDelta d p a z h.val)) =
                branch K s t y (.multi p' 1 a' z' (fun _ => Dstar))) := by
  intro hEq
  let x : RVec d := fun _ => 1
  let s : Stream d := fun t => if t = 0 then x else 0
  let q0 : Fin d := ⟨0, hd⟩
  let lam (h : Fin n) : ℝ := ((h.val + 1 : ℕ) : ℝ) / ((h.val + 2 : ℕ) : ℝ)
  let A (h : Fin n) : ℝ := deltaMap (seedDelta d p a z h.val) s 0 x x q0
  let Astar : ℝ := deltaMap Dstar s 0 x x q0
  have hmom (k : ℕ) : ∑ h : Fin n, lam h ^ (k + 1) * A h = Dstar.decay ^ (k + 1) * Astar := by
    have hL : Tendsto (fun ε : ℝ => ε⁻¹ * ∑ h : Fin n, deltaMap (seedDelta d p a z h.val) s (k + 1) (ε • x) (ε • x) q0)
        (nhdsWithin 0 (Set.Ioi 0)) (nhds (∑ h : Fin n, lam h ^ (k + 1) * A h)) := by
      have hsum := tendsto_finsetSum (univ : Finset (Fin n)) fun h _ =>
        deltaMap_impulse_limit (seedDelta d p a z h.val) x k q0
      have hdec (h : Fin n) : (seedDelta d p a z h.val).decay = lam h := rfl
      simpa only [mul_sum, hdec] using hsum
    have hR : Tendsto (fun ε : ℝ => ε⁻¹ * deltaMap Dstar s (k + 1) (ε • x) (ε • x) q0)
        (nhdsWithin 0 (Set.Ioi 0)) (nhds (Dstar.decay ^ (k + 1) * Astar)) :=
      deltaMap_impulse_limit Dstar x k q0
    have hfun : (fun ε : ℝ => ε⁻¹ * ∑ h : Fin n, deltaMap (seedDelta d p a z h.val) s (k + 1) (ε • x) (ε • x) q0) =
        (fun ε : ℝ => ε⁻¹ * deltaMap Dstar s (k + 1) (ε • x) (ε • x) q0) := by
      funext ε; congr 1
      have hpt := congrFun (hEq s (k + 1) (ε • x)) q0
      simpa [branch, Finset.sum_apply, Fin.sum_univ_one] using hpt
    rw [hfun] at hL; have : Filter.NeBot (nhdsWithin (0 : ℝ) (Set.Ioi 0)) := nhdsWithin_Ioi_neBot le_rfl
    exact tendsto_nhds_unique hL hR
  have hApos (h : Fin n) : 0 < A h := by
    let D := seedDelta d p a z h.val
    have hne : (univ : Finset (Fin d)).Nonempty := ⟨q0, mem_univ _⟩
    have hq_nn (j : Fin a) : 0 ≤ lin D.query x j := by
      change 0 ≤ ∑ t : Fin d, (if j.val = t.val then (2 : ℝ) else 1) * 1
      exact sum_nonneg fun t _ => by split_ifs <;> norm_num
    have hq0 : 0 < lin D.query x ⟨0, ha⟩ := by
      change 0 < ∑ t : Fin d, (if (0 : ℕ) = t.val then (2 : ℝ) else 1) * 1
      exact sum_pos (fun t _ => by split_ifs <;> norm_num) hne
    have hw_nn (r : Fin z) : 0 ≤ lin (write D 0 x) (lin D.query x) r := by
      change 0 ≤ ∑ j : Fin a, write D 0 x r j * lin D.query x j
      exact sum_nonneg fun j _ => mul_nonneg (by rw [seedDeltaWrite]; split_ifs <;> positivity) (hq_nn j)
    have hw0 : 0 < lin (write D 0 x) (lin D.query x) ⟨0, hz⟩ := by
      change 0 < ∑ j : Fin a, write D 0 x ⟨0, hz⟩ j * lin D.query x j
      have hsumx : 0 < ∑ t : Fin d, x t := sum_pos (fun _ _ => zero_lt_one) hne
      exact sum_pos' (fun j _ => mul_nonneg (by rw [seedDeltaWrite]; split_ifs <;> positivity) (hq_nn j))
        ⟨⟨0, ha⟩, mem_univ _, mul_pos (by rw [seedDeltaWrite]; simp [hp]; positivity) hq0⟩
    change 0 < ∑ r : Fin z, (if (0 : ℕ) = r.val then ((h.val + 2 : ℕ) : ℝ) else 1) *
      lin (write D 0 x) (lin D.query x) r
    exact sum_pos' (fun r _ => mul_nonneg (by split_ifs <;> positivity) (hw_nn r))
      ⟨⟨0, hz⟩, mem_univ _, mul_pos (by split_ifs <;> positivity) hw0⟩
  let c1 := ∑ h : Fin n, lam h ^ 1 * A h
  let c2 := ∑ h : Fin n, lam h ^ 2 * A h
  let c3 := ∑ h : Fin n, lam h ^ 3 * A h
  have hzero : c1 * c3 - c2 ^ 2 = 0 := by
    have h1 := hmom 0; have h2 := hmom 1; have h3 := hmom 2; dsimp only [c1, c2, c3]; rw [h1, h2, h3]; ring
  have hid : 2 * (c1 * c3 - c2 ^ 2) =
      ∑ i : Fin n, ∑ j : Fin n, (lam i * A i) * (lam j * A j) * (lam i - lam j) ^ 2 := by
    have hexp (i j : Fin n) : (lam i * A i) * (lam j * A j) * (lam i - lam j) ^ 2 =
        (lam i ^ 3 * A i) * (lam j ^ 1 * A j) + (lam i ^ 1 * A i) * (lam j ^ 3 * A j) -
          2 * ((lam i ^ 2 * A i) * (lam j ^ 2 * A j)) := by ring
    simp_rw [hexp, sum_sub_distrib, sum_add_distrib, ← mul_sum, ← sum_mul]
    dsimp only [c1, c2, c3]; ring
  have hpos : 0 < ∑ i : Fin n, ∑ j : Fin n, (lam i * A i) * (lam j * A j) * (lam i - lam j) ^ 2 := by
    have hlam_pos (h : Fin n) : 0 < lam h := by dsimp only [lam]; positivity
    have hterm_nn (i j : Fin n) : 0 ≤ (lam i * A i) * (lam j * A j) * (lam i - lam j) ^ 2 :=
      mul_nonneg (mul_nonneg (mul_pos (hlam_pos i) (hApos i)).le (mul_pos (hlam_pos j) (hApos j)).le) (sq_nonneg _)
    refine sum_pos' (fun i _ => sum_nonneg fun j _ => hterm_nn i j) ⟨⟨0, by omega⟩, mem_univ _, ?_⟩
    refine sum_pos' (fun j _ => hterm_nn ⟨0, by omega⟩ j) ⟨⟨1, hn⟩, mem_univ _, ?_⟩
    have hne : lam ⟨0, by omega⟩ - lam ⟨1, hn⟩ ≠ 0 := by dsimp only [lam]; norm_num
    exact mul_pos (mul_pos (mul_pos (hlam_pos _) (hApos _)) (mul_pos (hlam_pos _) (hApos _))) (sq_pos_of_ne_zero hne)
  linarith
private theorem head_rankByScore {n : ℕ} (sc : RVec n) (e₀ : Fin n)
    (hmax : ∀ e, sc e ≤ sc e₀) (hstrict : ∀ e, e.val < e₀.val → sc e < sc e₀) :
    (rankByScore sc).head? = some e₀ := by
  have hfold : ∀ (l : List (Fin n)), l.Pairwise (fun a b => a.val < b.val) →
      e₀ ∈ l → (l.foldr (insertScore sc) []).head? = some e₀ := by
    intro l; induction l with
    | nil => intro _ h; cases h
    | cons a xs ih =>
      intro hpw hmem; rw [List.pairwise_cons] at hpw; rcases List.mem_cons.mp hmem with rfl | hxs
      · rw [List.foldr_cons]
        cases hr : xs.foldr (insertScore sc) [] with
        | nil => rfl
        | cons y ys => simp [insertScore, hmax y]
      · rw [List.foldr_cons]
        have hhead := ih hpw.2 hxs
        cases hr : xs.foldr (insertScore sc) [] with
        | nil => rw [hr] at hhead; cases hhead
        | cons y ys =>
          rw [hr] at hhead; simp only [List.head?_cons, Option.some.injEq] at hhead
          have hlt : sc a < sc e₀ := hstrict a (hpw.1 e₀ hxs); rw [hhead]; simp [insertScore, not_le.mpr hlt]
  have hpw_fin : (List.finRange n).Pairwise (fun a b => a.val < b.val) := by
    rw [List.pairwise_iff_getElem]; intro i j hi hj hij; simp [List.getElem_finRange, hij]
  exact hfold (List.finRange n) hpw_fin (List.mem_finRange e₀)
/-- F05: Parametric input-dependent MoE routing selectivity — on every sparse MoE bank
(`0 < f.live < f.experts`, `1 < d`, `1 < f.latent`), `seedBank`'s charged linear router selects
distinct top-1 experts (`0` vs `1`) on `x₀` vs `x₁`, and when `f.experts ≤ min d f.latent`
(all 4 sparse architectures) selects strictly unequal complete active expert sets. -/
theorem expertRoutingSelective (d : ℕ) (hd : 1 < d) (f : Bank)
    (hlat : 1 < f.latent) (hl : 0 < f.live) (hlt : f.live < f.experts) :
    let B := seedBank d f hlt.le
    let x₀ : RVec d := fun j => if j.val = 0 then 2 else 1
    let x₁ : RVec d := fun j => if j.val = 1 then 2 else 1
    (B.route x₀ ⟨0, hl⟩).val = 0 ∧ (B.route x₁ ⟨0, hl⟩).val = 1 ∧
    B.route x₀ ⟨0, hl⟩ ≠ B.route x₁ ⟨0, hl⟩ ∧
    (f.experts ≤ min d f.latent →
      let xA : RVec d := fun j => if j.val < f.live then 2 else 1
      let xB : RVec d := fun j => if 1 ≤ j.val ∧ j.val ≤ f.live then 2 else 1
      univ.image (B.route xA) ≠ univ.image (B.route xB)) := by
  intro B x₀ x₁; have hne1 : f.experts ≠ 1 := (by omega)
  have hsc (x : RVec d) (e : Fin f.experts) : lin (seedRouter d f.latent f.experts) x e = x ⟨(e.val % f.latent) % d, Nat.mod_lt _ (by omega)⟩ := by
    change ∑ j : Fin d, (if j.val = (e.val % f.latent) % d then (1 : ℝ) else 0) * x j = _
    rw [sum_eq_single_of_mem (⟨(e.val % f.latent) % d, Nat.mod_lt _ (by omega)⟩ : Fin d) (mem_univ _)
      (fun j _ hj => by simp [show j.val ≠ (e.val % f.latent) % d from fun h => hj (Fin.ext h)])]; simp
  have htop (x : RVec d) (e₀ : Fin f.experts)
      (hmax : ∀ e, lin (seedRouter d f.latent f.experts) x e ≤ lin (seedRouter d f.latent f.experts) x e₀)
      (hstr : ∀ e, e.val < e₀.val → lin (seedRouter d f.latent f.experts) x e < lin (seedRouter d f.latent f.experts) x e₀) : B.route x ⟨0, hl⟩ = e₀ := by
    obtain ⟨ys, hrl⟩ := List.head?_eq_some_iff.mp (head_rankByScore (lin (seedRouter d f.latent f.experts) x) e₀ hmax hstr)
    simp only [B, seedBank, Experts.route, hne1, ↓reduceDIte, topKEmb, Function.Embedding.coeFn_mk, hrl, List.getElem_cons_zero]
  have hr0 : B.route x₀ ⟨0, hl⟩ = ⟨0, by omega⟩ := htop x₀ ⟨0, by omega⟩ (fun e => by rw [hsc, hsc]; dsimp only [x₀]; simp only [Nat.zero_mod, ↓reduceIte]; split_ifs <;> norm_num) (fun e he => by simp at he)
  have hr1 : B.route x₁ ⟨0, hl⟩ = ⟨1, by omega⟩ := htop x₁ ⟨1, by omega⟩
    (fun e => by rw [hsc, hsc]; dsimp only [x₁]; simp only [Nat.mod_eq_of_lt hlat, Nat.mod_eq_of_lt hd, ↓reduceIte]; split_ifs <;> norm_num)
    (fun e he => by rw [hsc, hsc]; dsimp only [x₁]; have he0 : e.val = 0 := (by simp at he; omega); simp [he0, Nat.mod_eq_of_lt hlat, Nat.mod_eq_of_lt hd])
  refine ⟨congrArg Fin.val hr0, congrArg Fin.val hr1, fun e => by have h01 := congrArg Fin.val (hr0.symm.trans (e.trans hr1)); simp at h01, fun hed => ?_⟩
  have he_d : f.experts ≤ d := hed.trans (min_le_left _ _); have he_m : f.experts ≤ f.latent := hed.trans (min_le_right _ _)
  intro xA xB heq
  have h0A : (⟨0, by omega⟩ : Fin f.experts) ∈ univ.image (B.route xA) := mem_image.mpr ⟨⟨0, hl⟩, mem_univ _,
    htop xA ⟨0, by omega⟩ (fun e => by rw [hsc, hsc]; dsimp only [xA]; simp only [Nat.zero_mod, hl, ↓reduceIte]; split_ifs <;> norm_num) (fun e he => by simp at he)⟩
  rw [heq] at h0A; obtain ⟨i0, _, hi0⟩ := mem_image.mp h0A
  have h0_sc : lin (seedRouter d f.latent f.experts) xB ⟨0, by omega⟩ = 1 := (by rw [hsc]; simp [xB])
  have hpos_sc (j : Fin f.live) : lin (seedRouter d f.latent f.experts) xB ⟨j.val + 1, by omega⟩ = 2 := by
    rw [hsc]; have hltm : j.val + 1 < f.latent := (by omega); have hltd : j.val + 1 < d := (by omega)
    simp [xB, Nat.mod_eq_of_lt hltm, Nat.mod_eq_of_lt hltd, show 1 ≤ j.val + 1 ∧ j.val + 1 ≤ f.live by omega]
  let S2 : Finset (Fin f.experts) := univ.image fun j : Fin f.live => ⟨j.val + 1, by omega⟩
  have hcardS2 : S2.card = f.live := (by rw [card_image_of_injective _ (fun a b hab => Fin.ext (Nat.succ.inj (congrArg Fin.val hab))), card_univ, Fintype.card_fin])
  have hcardB : (univ.image (B.route xB)).card = f.live := (by rw [card_image_of_injective _ (B.route xB).injective, card_univ, Fintype.card_fin])
  have h0notS2 : (⟨0, by omega⟩ : Fin f.experts) ∉ S2 := (by simp only [S2, mem_image, mem_univ, true_and, not_exists]; intro j hj; have h0j := congrArg Fin.val hj; simp at h0j)
  have hex : ∃ e ∈ S2, e ∉ univ.image (B.route xB) := by
    by_contra hall; push Not at hall; have heqS : S2 = univ.image (B.route xB) := eq_of_subset_of_card_le hall (by omega)
    rw [← heqS] at h0A; exact h0notS2 h0A
  obtain ⟨e₂, he₂S2, he₂notB⟩ := hex; obtain ⟨j₂, _, rfl⟩ := mem_image.mp he₂S2
  have he₂_val : lin (seedRouter d f.latent f.experts) xB ⟨j₂.val + 1, by omega⟩ = 2 := hpos_sc j₂
  have hpw := rankByScore_props (lin (seedRouter d f.latent f.experts) xB); obtain ⟨ia, hia, haeq⟩ := List.getElem_of_mem (hpw.2.1 ⟨j₂.val + 1, by omega⟩)
  have hlt_idx : i0.val < ia := by
    by_contra hge; refine he₂notB (mem_image.mpr ⟨⟨ia, by omega⟩, mem_univ _, ?_⟩)
    simp only [B, seedBank, Experts.route, hne1, ↓reduceDIte, topKEmb, Function.Embedding.coeFn_mk]; exact haeq
  have hle := (List.pairwise_iff_getElem.mp hpw.2.2.2) i0.val ia (by rw [hpw.1]; omega) hia hlt_idx
  have hi0' : (rankByScore (lin (seedRouter d f.latent f.experts) xB))[i0.val]'(by rw [hpw.1]; omega) = ⟨0, by omega⟩ := (by simpa [B, seedBank, Experts.route, hne1, topKEmb] using hi0)
  rw [haeq, hi0', he₂_val, h0_sc] at hle; norm_num at hle
private theorem experts_run_lt_of_routed {d : ℕ} {f : Bank} (B : Experts d f)
    (r₁ : Fin f.experts → Expert f.latent f.width f.square) (x : RVec d) (q : Fin d)
    (h : (if hl : f.latent = d then castVec hl (∑ i, B.weight x i • (r₁ (B.route x i)).run (castVec hl.symm x))
          else lin (B.dec hl) (∑ i, B.weight x i • (r₁ (B.route x i)).run (lin (B.enc hl) x))) q <
         (if hl : f.latent = d then castVec hl (∑ i, B.weight x i • (B.routed (B.route x i)).run (castVec hl.symm x))
          else lin (B.dec hl) (∑ i, B.weight x i • (B.routed (B.route x i)).run (lin (B.enc hl) x))) q) :
    ({ B with routed := r₁ } : Experts d f).run x q < B.run x q := by
  unfold Experts.run; have hrt : ({ B with routed := r₁ } : Experts d f).route x = B.route x := rfl
  have hwt : ({ B with routed := r₁ } : Experts d f).weight x = B.weight x := rfl; simp only [Pi.add_apply, hrt, hwt]
  exact add_lt_add_of_lt_of_le h le_rfl
/-- F05: Causal routed-expert identity — on every sparse MoE bank (`1 < d`, `1 < f.latent`,
`0 < f.width`, `0 < f.live < f.experts`), routed experts `0` and `1` are strictly distinct, and
collapsing all routed experts to expert `1` at identical routing weights strictly decreases
`Experts.run` (refuting identity-erasure collapse). -/
theorem expertIdentityCausal (d : ℕ) (hd : 1 < d) (f : Bank)
    (hlat : 1 < f.latent) (hw : 0 < f.width) (hl : 0 < f.live) (hlt : f.live < f.experts) :
    let B := seedBank d f hlt.le
    let B_const : Experts d f := { B with routed := fun _ => B.routed ⟨1, by omega⟩ }
    let x : RVec d := fun j => if j.val = 0 then 2 else 1
    B.routed ⟨0, by omega⟩ ≠ B.routed ⟨1, by omega⟩ ∧
    B.weight x = B_const.weight x ∧
    B_const.run x ⟨0, by omega⟩ < B.run x ⟨0, by omega⟩ := by
  intro B B_const x
  have hne_exp : B.routed ⟨0, by omega⟩ ≠ B.routed ⟨1, by omega⟩ := by
    intro heq; have hup := congrFun (congrFun (congrArg Expert.up heq) ⟨0, hw⟩) ⟨0, by omega⟩
    simp [B, seedBank, seedRoutedExpert, Nat.mod_eq_of_lt hlat] at hup
  have hwt : B.weight x = B_const.weight x := rfl; refine ⟨hne_exp, hwt, ?_⟩
  let u : RVec f.latent := if hl' : f.latent = d then castVec hl'.symm x else lin (seedEnc f.latent d) x
  have hu (k : Fin f.latent) : u k = x ⟨k.val % d, Nat.mod_lt _ (by omega)⟩ := by
    dsimp only [u]; split_ifs with hl'
    · simp only [castVec]; congr 1; exact Fin.ext (Nat.mod_eq_of_lt (by omega)).symm
    · change ∑ j : Fin d, (if j.val = k.val % d then (1 : ℝ) else 0) * x j = _
      rw [sum_eq_single_of_mem (⟨k.val % d, Nat.mod_lt _ (by omega)⟩ : Fin d) (mem_univ _)]
      · simp
      · intro j _ hj; simp [show j.val ≠ k.val % d from fun h => hj (Fin.ext h)]
  let act (v : ℝ) : ℝ := if f.square = false then V67.swigluScalar v v else NemoChonkNano.clampedReLUSq 16 v
  have hact_lt : act 1 < act 2 := by
    dsimp only [act]; by_cases hsq : f.square = false
    · simp only [hsq, ↓reduceIte, V67.swigluScalar, V67.siluAct]
      have he : Real.exp (-2 : ℝ) < Real.exp (-1 : ℝ) := Real.exp_lt_exp.mpr (by norm_num)
      have h1 : (1 : ℝ) / (1 + Real.exp (-1)) < 2 / (1 + Real.exp (-2)) := by
        rw [div_lt_div_iff₀ (by positivity) (by positivity)]; linarith [Real.exp_pos (-1 : ℝ), Real.exp_pos (-2 : ℝ)]
      have hpos : 0 < (1 : ℝ) / (1 + Real.exp (-1)) := by positivity
      nlinarith
    · simp only [hsq, NemoChonkNano.clampedReLUSq]
      have ht_alt (t : ℝ) : Real.tanh t = 1 - 2 / (Real.exp (2 * t) + 1) := by
        rw [Real.tanh_eq]; have h1 : Real.exp t + Real.exp (-t) ≠ 0 := by positivity
        have h2 : Real.exp (2 * t) + 1 ≠ 0 := (by positivity); rw [show (2 * t : ℝ) = t + t by ring, Real.exp_add]; field_simp
        have h3 : Real.exp t * Real.exp (-t) = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
        nlinarith [Real.exp_pos t, Real.exp_pos (-t)]
      have ht1 : 0 < Real.tanh (1 / 16 : ℝ) := by
        rw [ht_alt]; have h1 : (1 : ℝ) < Real.exp (2 * (1 / 16)) := Real.one_lt_exp_iff.mpr (by norm_num)
        linarith [(div_lt_one (by positivity)).mpr (show (2 : ℝ) < Real.exp (2 * (1 / 16)) + 1 by linarith)]
      have htlt : Real.tanh (1 / 16 : ℝ) < Real.tanh (2 / 16 : ℝ) := by
        rw [ht_alt, ht_alt]
        have he : Real.exp (2 * (1 / 16 : ℝ)) + 1 < Real.exp (2 * (2 / 16 : ℝ)) + 1 := by
          linarith [Real.exp_lt_exp.mpr (show (2 * (1 / 16 : ℝ)) < 2 * (2 / 16 : ℝ) by norm_num)]
        linarith [div_lt_div_of_pos_left (by norm_num : (0 : ℝ) < 2) (by positivity) he]
      norm_num; nlinarith
  have hrouted (e : Fin f.experts) (r : Fin f.latent) :
      (B.routed e).run u r = (f.width : ℝ) * act (x ⟨(e.val % f.latent) % d, Nat.mod_lt _ (by omega)⟩) := by
    have hlin (i : Fin f.width) :
        lin (Matrix.of fun (_ : Fin f.width) (j : Fin f.latent) =>
          if j.val = e.val % f.latent then (1 : ℝ) else 0) u i =
          x ⟨(e.val % f.latent) % d, Nat.mod_lt _ (by omega)⟩ := by
      change ∑ j : Fin f.latent, (if j.val = e.val % f.latent then (1 : ℝ) else 0) * u j = _
      rw [sum_eq_single_of_mem (⟨e.val % f.latent, Nat.mod_lt _ (by omega)⟩ : Fin f.latent) (mem_univ _)]
      · simp [hu]
      · intro j _ hj; simp [show j.val ≠ e.val % f.latent from fun h => hj (Fin.ext h)]
    unfold Expert.run; by_cases hsq : f.square = false
    · rw [dite_eq_left hsq]; change ∑ i : Fin f.width, (1 : ℝ) * V67.swigluScalar (lin _ u i) (lin _ u i) = _
      simp only [one_mul, B, seedBank, seedRoutedExpert, hlin, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, act, ite_eq_left hsq]
    · rw [dite_eq_right hsq]; change ∑ i : Fin f.width, (1 : ℝ) * NemoChonkNano.clampedReLUSq 16 (lin _ u i) = _
      simp only [one_mul, B, seedBank, seedRoutedExpert, hlin, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, act, ite_eq_right hsq]
  have h1val (r : Fin f.latent) : (B.routed ⟨1, by omega⟩).run u r = (f.width : ℝ) * act 1 := by
    rw [hrouted]; simp [x, Nat.mod_eq_of_lt hlat, Nat.mod_eq_of_lt hd]
  have hrt0 : (B.route x ⟨0, hl⟩).val = 0 := (expertRoutingSelective d hd f hlat hl hlt).1
  have hwpos (i : Fin f.live) : 0 < B.weight x i := by
    have hne1 : f.experts ≠ 1 := (by omega); simp only [Experts.weight, hne1, ↓reduceDIte, routeGate]; positivity
  have hsum_lt (r : Fin f.latent) :
      (∑ i : Fin f.live, B.weight x i • (B.routed ⟨1, by omega⟩).run u) r <
      (∑ i : Fin f.live, B.weight x i • (B.routed (B.route x i)).run u) r := by
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, h1val, hrouted]
    refine sum_lt_sum (fun i _ => ?_) ⟨⟨0, hl⟩, mem_univ _, ?_⟩
    · dsimp only [x]; split_ifs
      · exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hact_lt.le (Nat.cast_nonneg _)) (hwpos i).le
      · exact le_rfl
    · simp only [hrt0, Nat.zero_mod, x, ↓reduceIte]
      exact mul_lt_mul_of_pos_left (mul_lt_mul_of_pos_left hact_lt (Nat.cast_pos.mpr hw)) (hwpos _)
  apply experts_run_lt_of_routed B (fun _ => B.routed ⟨1, by omega⟩) x ⟨0, by omega⟩
  by_cases hl' : f.latent = d
  · rw [dite_eq_left hl', dite_eq_left hl']
    have hlt0 := hsum_lt ⟨0, by omega⟩; dsimp only [u] at hlt0; rw [dite_eq_left hl'] at hlt0; exact hlt0
  · rw [dite_eq_right hl', dite_eq_right hl']
    have hdec : B.dec hl' = Matrix.of fun (_ : Fin d) (_ : Fin f.latent) => (1 : ℝ) := rfl
    have henc : B.enc hl' = seedEnc f.latent d := rfl; rw [hdec, henc]
    change ∑ j : Fin f.latent, (1 : ℝ) * _ < ∑ j : Fin f.latent, (1 : ℝ) * _
    exact sum_lt_sum_of_nonempty ⟨⟨0, by omega⟩, mem_univ _⟩ fun j _ => by
      rw [one_mul, one_mul]; have hltj := hsum_lt j; dsimp only [u] at hltj; rw [dite_eq_right hl'] at hltj; exact hltj
private theorem rankByScore_sorted {n : ℕ} (sc : RVec n)
    (hmono : ∀ a b : Fin n, a.val < b.val → sc b ≤ sc a) :
    rankByScore sc = List.finRange n := by
  have hfold : ∀ (l : List (Fin n)), l.Pairwise (fun a b => sc b ≤ sc a) →
      l.foldr (insertScore sc) [] = l := by
    intro l; induction l with
    | nil => intro _; rfl
    | cons a xs ih =>
      intro hpw; rw [List.pairwise_cons] at hpw; rw [List.foldr_cons, ih hpw.2]
      cases xs with
      | nil => rfl
      | cons y ys => simp [insertScore, hpw.1 y List.mem_cons_self]
  refine hfold (List.finRange n) ?_; rw [List.pairwise_iff_getElem]; intro i j hi hj hij; simp only [List.getElem_finRange]
  exact hmono ⟨i, by simpa using hi⟩ ⟨j, by simpa using hj⟩ hij
private theorem canonicalFirstStep_readKV {G : HubSpec} (ok : ready G = true)
    (hr : 1 < G.rails) (hL : 0 < G.ops.length) (b0 : Fin G.banks) (k0 : ParetoHub.Path)
    (hst0 : (canonicalModel G ok).net.stages ⟨0, hL⟩ = Stage.readKV b0 ⟨k0, 1, 1⟩)
    (tok : Fin G.vocab)
    (hinj0 : injection (canonicalModel G ok).net.tables 0 (fun _ => tok) 0 = 0)
    (r : Fin G.rails) (q : Fin G.d) :
    let M := (canonicalModel G ok).net
    evalRails M (fun _ => tok) 1 0 r q = ((r.val + 2 : ℕ) : ℝ) * M.embed.mat tok q := by
  intro M
  let c : Context G.vocab := fun _ => tok
  have hnext : evalRails M c 1 0 r q = advance M c ⟨0, hL⟩ (evalRails M c 0) 0 r q := by
    simp only [evalRails, hL, ↓reduceDIte]
  rw [hnext]
  have hadv : advance M c ⟨0, hL⟩ (evalRails M c 0) 0 r q =
      mixStep M c ⟨0, hL⟩ (evalRails M c 0) 0 r q := by
    unfold advance; split_ifs with hc
    · have ht0 : tally tick (M.spec.ops.take 0) = 0 := rfl
      rw [ht0, hinj0]; simp
    · rfl
  rw [hadv]
  let P := asymMix (Nat.zero_lt_of_lt hr)
  have hmix_def : mixStep M c ⟨0, hL⟩ (evalRails M c 0) 0 r q =
      (∑ k : Fin G.rails, P.mix r k • M.embed.mat tok) q +
      P.output r *
        branch (cache M c (fun _ => ∑ a : Fin G.rails, P.input a • M.embed.mat tok))
          (fun _ => ∑ a : Fin G.rails, P.input a • M.embed.mat tok) 0
          (∑ a : Fin G.rails, P.input a • M.embed.mat tok) (M.stages ⟨0, hL⟩) q := by
    unfold mixStep; rw [dite_eq_left (show 1 < M.rails from hr)]; rfl
  rw [hmix_def]
  have hsum_mix : (∑ k : Fin G.rails, P.mix r k • M.embed.mat tok) q = M.embed.mat tok q := by
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, ← sum_mul, P.rows r, one_mul]
  have hu_eq : (∑ a : Fin G.rails, P.input a • M.embed.mat tok) = M.embed.mat tok := by
    funext l; simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, P, asymMix, sum_const,
      card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hne : (G.rails : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega); field_simp [hne]
  have hbr_eq : branch (cache M c (fun _ => M.embed.mat tok)) (fun _ => M.embed.mat tok) 0
      (M.embed.mat tok) (M.stages ⟨0, hL⟩) q = M.embed.mat tok q := by
    have h1 (v : RVec G.d) : lin (1 : Rect G.d G.d) v = v := Matrix.one_mulVec v; have hpool0 : (M.pool b0).val = 1 := rfl
    have hval0 : (cache M c (fun _ => M.embed.mat tok) b0).2 0 = M.embed.mat tok := by
      unfold cache; dsimp only; rw [hpool0]
      by_cases hbc : 1 < bankUseCount M b0
      · rw [ite_eq_left hbc]; exact h1 _
      · rw [ite_eq_right hbc]; exact h1 _
    rw [hst0]; simp only [branch]; have hg : groups firstNine 0 1 = {{0}} := by decide
    cases k0 <;> simp only [readMap, hg, exactRead, alpha, coarse, probCell, massCell, meanCell,
      zero_add, range_one, sum_singleton, card_singleton, Nat.cast_one, inv_one, one_smul, one_mul,
      div_self (Real.exp_pos _).ne', h1, hval0]
  rw [hu_eq, hsum_mix, hbr_eq]; change M.embed.mat tok q + (r.val + 1 : ℝ) * M.embed.mat tok q = _
  push_cast; ring
private theorem lin_seedRouter_eval {d m n : ℕ} (hd : 0 < d) (x : RVec d) (k : Fin n) :
    lin (seedRouter d m n) x k = x ⟨(k.val % m) % d, Nat.mod_lt _ hd⟩ := by
  change ∑ j : Fin d, (if j.val = (k.val % m) % d then (1 : ℝ) else 0) * x j = _
  rw [sum_eq_single_of_mem (⟨(k.val % m) % d, Nat.mod_lt _ hd⟩ : Fin d) (mem_univ _)]
  · simp
  · intro j _ hj; simp [show j.val ≠ (k.val % m) % d from fun h => hj (Fin.ext h)]
private theorem seedBank_route_get {d : ℕ} {f : Bank} (hle : f.live ≤ f.experts)
    (hne : f.experts ≠ 1) (x : RVec d) (i : Fin f.live) :
    (seedBank d f hle).route x i =
      (rankByScore (lin (seedRouter d f.latent f.experts) x))[i.val]'(by
        rw [(rankByScore_props _).1]; omega) := by
  simp only [Experts.route, dite_eq_right hne]; rfl
private theorem ds41_lt_vocab (e : Fin 384) : e.val < hubDeepSeekV41.vocab := by
  change e.val < 129280; omega
/-- F05: 100% reachable DeepSeek-V4.1 MoE selectivity — at actual reachable Stage 1
(`ops[1] = .feature ⟨384, 6, 1, 5120, 2304, false⟩`) of `canonicalModel hubDeepSeekV41`, single-token
prompt `c_e = fun _ => e` drives the pooled 4-rail hidden state `pooled e` so that `B.route` selects
top-1 expert `e` for ALL `384/384` experts, and prompts `c_0` vs `c_6` activate strictly unequal
complete expert sets (`6 ∈ active(c_6)` while `6 ∉ active(c_0)`). -/
theorem deepSeekReachableSelectivity :
    let ok : ready hubDeepSeekV41 = true := by decide
    let M := (canonicalModel hubDeepSeekV41 ok).net
    let f : Bank := ⟨384, 6, 1, 5120, 2304, false⟩
    let B := seedBank hubDeepSeekV41.d f (by decide)
    let pooled (e : Fin 384) : RVec hubDeepSeekV41.d :=
      ∑ r : Fin M.rails, ((4 : ℝ)⁻¹) • evalRails M (fun _ => ⟨e.val, ds41_lt_vocab e⟩) 1 0 r
    M.stages ⟨1, by decide⟩ = Stage.experts f B ∧
    (∀ e : Fin 384, B.route (pooled e) ⟨0, by decide⟩ = e) ∧
    univ.image (B.route (pooled ⟨0, by decide⟩)) ≠ univ.image (B.route (pooled ⟨6, by decide⟩)) := by
  intro ok M f B pooled; have hst1 : M.stages ⟨1, by decide⟩ = Stage.experts f B := rfl
  have hst0 : M.stages ⟨0, by decide⟩ = Stage.readKV ⟨0, by decide⟩ ⟨.ced, 1, 1⟩ := rfl
  have hpool_eq (e : Fin 384) (q : Fin hubDeepSeekV41.d) :
      pooled e q = (7 / 2 : ℝ) * (((2 * (e.val + 1) : ℕ) : ℝ) + if q.val = e.val then 1 else 0) := by
    let tok : Fin hubDeepSeekV41.vocab := ⟨e.val, ds41_lt_vocab e⟩
    have hinj0 : injection M.tables 0 (fun _ => tok) 0 = 0 := by
      rw [injectionCode ok 0 (fun _ => tok) 0]; funext l; simp [hubDeepSeekV41]
    have hstep0 (r : Fin M.rails) : evalRails M (fun _ => tok) 1 0 r q = ((r.val + 2 : ℕ) : ℝ) * M.embed.mat tok q :=
      canonicalFirstStep_readKV ok (by decide) (by decide) ⟨0, by decide⟩ .ced hst0 tok hinj0 r q
    have hemb : M.embed.mat tok q = ((2 * (e.val + 1) : ℕ) : ℝ) + if q.val = e.val then 1 else 0 := by
      have hcr := (canonicalRow ok tok).2; rw [(canonicalRow ok tok).1] at hcr
      have hlt_hd : tok.val < hubDeepSeekV41.head := by dsimp only [tok, hubDeepSeekV41]; omega
      have hmod : tok.val % hubDeepSeekV41.d = e.val := Nat.mod_eq_of_lt (by dsimp only [tok, hubDeepSeekV41]; omega)
      rw [hcr]; simp only [hlt_hd, hmod, true_and]; rfl
    have hsum4 : pooled e q = (7 / 2 : ℝ) * M.embed.mat tok q := by
      dsimp only [pooled]; rw [Finset.sum_apply]
      have hterm (r : Fin M.rails) :
          (((4 : ℝ)⁻¹) • evalRails M (fun _ => ⟨e.val, ds41_lt_vocab e⟩) 1 0 r) q =
            (4 : ℝ)⁻¹ * (((r.val + 2 : ℕ) : ℝ) * M.embed.mat tok q) := by
        simp only [Pi.smul_apply, smul_eq_mul]; exact congrArg ((4 : ℝ)⁻¹ * ·) (hstep0 r)
      simp_rw [hterm]
      change ∑ r : Fin 4, (4 : ℝ)⁻¹ * (((r.val + 2 : ℕ) : ℝ) * M.embed.mat tok q) = _; rw [Fin.sum_univ_four]; norm_num; ring
    rw [hsum4, hemb]
  have hsc (e k : Fin 384) : lin (seedRouter hubDeepSeekV41.d 5120 384) (pooled e) k =
      (7 / 2 : ℝ) * (((2 * (e.val + 1) : ℕ) : ℝ) + if k = e then 1 else 0) := by
    rw [lin_seedRouter_eval (by decide) (pooled e) k, hpool_eq]
    have hmod : (k.val % 5120) % hubDeepSeekV41.d = k.val := by
      change (k.val % 5120) % 5120 = k.val; rw [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
    congr 2; simp only [hmod]
    by_cases hke : k = e
    · subst hke; simp
    · simp [hke, show k.val ≠ e.val from fun h => hke (Fin.ext h)]
  have htop : ∀ e : Fin 384, B.route (pooled e) ⟨0, by decide⟩ = e := by
    intro e; have hh := head_rankByScore (lin (seedRouter hubDeepSeekV41.d 5120 384) (pooled e)) e
      (fun k => by rw [hsc, hsc]; simp only [↓reduceIte]; split_ifs <;> linarith)
      (fun k hk => by
        rw [hsc, hsc]; have hne : k ≠ e := fun h => by subst h; exact lt_irrefl _ hk
        simp only [hne, ↓reduceIte]; linarith)
    obtain ⟨ys, hrl⟩ := List.head?_eq_some_iff.mp hh; rw [seedBank_route_get (by decide) (by decide)]
    dsimp only [f]; simp only [hrl, List.getElem_cons_zero]
  refine ⟨hst1, htop, fun heq => ?_⟩
  have h6in : (⟨6, by decide⟩ : Fin 384) ∈ univ.image (B.route (pooled ⟨6, by decide⟩)) :=
    mem_image.mpr ⟨⟨0, by decide⟩, mem_univ _, htop ⟨6, by decide⟩⟩
  rw [← heq] at h6in
  obtain ⟨i6, _, hi6⟩ := mem_image.mp h6in
  have hsort0 : rankByScore (lin (seedRouter hubDeepSeekV41.d 5120 384) (pooled ⟨0, by decide⟩)) = List.finRange 384 := by
    refine rankByScore_sorted _ fun a b hab => ?_; rw [hsc, hsc]
    have hb0 : b ≠ ⟨0, by decide⟩ := fun h => by rw [h] at hab; exact Nat.not_lt_zero _ hab
    simp only [hb0, ↓reduceIte]; split_ifs <;> linarith
  have hi6_val : (B.route (pooled ⟨0, by decide⟩) i6).val = i6.val := by
    rw [seedBank_route_get (by decide) (by decide)]; dsimp only [f]; simp only [hsort0, List.getElem_finRange, Fin.val_cast]
  have h6eq : i6.val = 6 := (by rw [← hi6_val, hi6]); have hlt6 : i6.val < 6 := i6.isLt; omega
end
end Chord.V80.DenseAttentionBridge
