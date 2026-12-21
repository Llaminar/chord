-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.DenseAttentionBridgeV80

namespace Chord.V80.BridgeTailTightening
noncomputable section

open Finset Chord Chord.V70 Chord.V73 Chord.V73.GroupedPaged.Subquadratic
open ParetoHub AdaptiveRetrieval Real Filter Asymptotics DenseAttentionBridge
open Chord.V67 hiding Vec
open ExecutableHub hiding upper
open Chord.V73.UnifiedRep

open DenseAttentionBridge renaming gap → excess, slope → secant

/-- Secant excess is strictly increasing, including at zero. -/
theorem gapStrict : StrictMonoOn excess (Set.Ici 0) := by
  intro x hx y _ h
  have x0 : 0 ≤ x := hx
  have y0 := x0.trans_lt h
  have a : 1 ≤ secant x := by
    rcases x0.eq_or_lt with e | e
    · simp [← e, secant]
    rw [secant, ite_eq_right e.ne', le_div_iff₀ e]
    linarith [add_one_le_exp x]
  have b : secant x < secant y := by
    rcases x0.eq_or_lt with e | e
    · rw [← e, secant, ite_eq_left rfl, secant, ite_eq_right y0.ne', lt_div_iff₀ y0]
      linarith [add_one_lt_exp y0.ne']
    simpa [secant, e.ne', y0.ne'] using strictConvexOn_exp.secant_strict_mono
      (Set.mem_univ 0) (Set.mem_univ x) (Set.mem_univ y) e.ne' y0.ne' h
  have p := zero_lt_one.trans_le a
  have q := p.trans b
  have l := log_lt_sub_one_of_pos (div_pos p q) ((div_lt_one q).mpr b).ne
  rw [log_div p.ne' q.ne'] at l
  have r : secant x / secant y - 1 ≤ 1 / secant y - 1 / secant x := by
    field_simp
    nlinarith [mul_nonneg (sub_nonneg.mpr a) (sub_nonneg.mpr b.le)]
  unfold excess
  linarith

/-- A linear lower bound witnesses unbounded error. The upper bound charges at most the width. -/
theorem gapRange {x : ℝ} (h : 0 < x) : x/2 - 2 ≤ excess x ∧ excess x ≤ x := by
  have a : 1 ≤ secant x := by
    rw [secant, ite_eq_right h.ne', le_div_iff₀ h]
    linarith [add_one_le_exp x]
  have p := zero_lt_one.trans_le a
  have b : exp (x/2) / 2 ≤ secant x := by
    rw [secant, ite_eq_right h.ne', le_div_iff₀ h]
    have t := add_one_le_exp (x/2)
    have u := mul_le_mul_of_nonneg_right t (exp_pos (x/2)).le
    rw [← exp_add, add_halves] at u
    linarith
  have c : secant x ≤ exp x := by
    rw [secant, ite_eq_right h.ne', div_le_iff₀ h]
    have t := mul_le_mul_of_nonneg_left (add_one_le_exp (-x)) (exp_pos x).le
    rw [← exp_add, add_neg_cancel, exp_zero] at t
    linarith
  have l := log_le_log (by positivity) b
  rw [log_div (exp_pos _).ne' (by norm_num), log_exp] at l
  have u := log_le_log p c
  rw [log_exp] at u
  unfold excess
  constructor
  · linarith [log_le_sub_one_of_pos (by norm_num : (0:ℝ) < 2), one_div_pos.mpr p]
  · linarith [(div_le_one p).mpr a]

/-- Shrinking a positive uniform radius strictly improves all three bounds for M positive. -/
theorem sharper {r s M : ℝ} (a : 0 ≤ r) (b : r < s) (m : 0 < M) :
    r < s ∧ excess (2*r) < excess (2*s) ∧ 2*tanh (r/2)*M < 2*tanh (s/2)*M := by
  refine ⟨b, gapStrict (by rw [Set.mem_Ici]; positivity)
    (by rw [Set.mem_Ici]; linarith) (by linarith), ?_⟩
  apply mul_lt_mul_of_pos_right _ m
  apply mul_lt_mul_of_pos_left _ (by norm_num)
  rw [tanh_eq, tanh_eq, div_lt_div_iff₀ (by positivity) (by positivity)]
  have h := exp_lt_exp.mpr (show r/2 + -(s/2) < s/2 + -(r/2) by linarith)
  rw [exp_add, exp_add] at h
  linarith

variable {T m d : ℕ} {G : Cells} {I O u v : Cell}

/-- Softmax mass on a token cell, extended by zero outside the row. -/
def cellMass (x : RVec T) (u : Cell) : ℝ :=
  ∑ i ∈ u, if hi : i < T then softmaxVec x ⟨i, hi⟩ else 0

/-- Sum of local error radii weighted by certified cell mass caps. -/
def weighted (G : Cells) (p e : Cell → ℝ) := ∑ u ∈ G, p u * e u

private theorem meanBound (c : Cover G (range T) m) (ht : 0 < T) (x y : RVec T) (p e : Cell → ℝ)
    (h : ∀ u ∈ G, ∀ i : Fin T, i.val ∈ u → |y i - x i| ≤ e u)
    (hp : ∀ u ∈ G, cellMass x u ≤ p u) :
    ∑ i, softmaxVec x i * |y i - x i| ≤ weighted G p e := by
  let f (i : ℕ) := if hi : i < T then softmaxVec x ⟨i, hi⟩ * |y ⟨i, hi⟩ - x ⟨i, hi⟩| else 0
  have eq (i : Fin T) : softmaxVec x i * |y i - x i| = f i := by simp [f, i.isLt]
  simp_rw [eq]
  rw [Fin.sum_univ_eq_sum_range f, ← sumCells c]
  refine sum_le_sum fun u hu => ?_
  obtain ⟨j, hj⟩ := c.live u hu
  have he := (abs_nonneg _).trans (h u hu ⟨j, mem_range.mp (c.inside u hu hj)⟩ hj)
  refine le_trans ?_ (mul_le_mul_of_nonneg_right (hp u hu) he)
  unfold cellMass
  rw [sum_mul]
  refine sum_le_sum fun i hi => ?_
  have hit := mem_range.mp (c.inside u hu hi)
  simp only [f, dite_eq_left hit]
  exact mul_le_mul_of_nonneg_left (h u hu ⟨i, hit⟩ hi) (softmaxVec_pos ht x _).le

private theorem logRatio (ht : 0 < T) (x y : RVec T) (i : Fin T) :
    log (softmaxVec x i / softmaxVec y i) = x i - y i + (logSumExp y - logSumExp x) := by
  rw [log_div (softmaxVec_pos ht x i).ne' (softmaxVec_pos ht y i).ne']
  unfold softmaxVec logSumExp
  rw [log_div (exp_pos _).ne' (sum_exp_pos ht x).ne', log_div (exp_pos _).ne' (sum_exp_pos ht y).ne',
    log_exp, log_exp]
  ring

private theorem klBound (ht : 0 < T) (x y : RVec T) {w : ℝ}
    (h : ∑ i, softmaxVec x i * |y i - x i| ≤ w) :
    klSoftmax x y ≤ w + (logSumExp y - logSumExp x) := by
  unfold klSoftmax
  simp_rw [logRatio ht, mul_add]
  rw [sum_add_distrib, ← sum_mul, sum_softmaxVec_eq_one ht, one_mul]
  refine add_le_add_left ((sum_le_sum fun i _ => ?_).trans h) _
  rw [abs_sub_comm]
  exact mul_le_mul_of_nonneg_left (le_abs_self _) (softmaxVec_pos ht x i).le

private theorem tvBound (ht : 0 < T) (x y : RVec T) {w : ℝ}
    (h : ∑ i, softmaxVec x i * |y i - x i| ≤ w) (hz : logSumExp y ≤ logSumExp x) :
    (∑ i, |softmaxVec y i - softmaxVec x i|) / 2 ≤ w := by
  have pt (i : Fin T) :
      |softmaxVec y i - softmaxVec x i| ≤ softmaxVec y i - softmaxVec x i +
        2 * (softmaxVec x i * |y i - x i|) := by
    have px := softmaxVec_pos ht x i
    have a := log_le_sub_one_of_pos (div_pos (softmaxVec_pos ht y i) px)
    rw [logRatio ht] at a
    have b := mul_le_mul_of_nonneg_right
      (show -|y i - x i| ≤ softmaxVec y i / softmaxVec x i - 1 by
        linarith [neg_abs_le (y i - x i)]) px.le
    rw [sub_mul, div_mul_cancel₀ _ px.ne'] at b
    exact abs_le.mpr ⟨by linarith, by linarith [mul_nonneg px.le (abs_nonneg (y i - x i))]⟩
  have s := sum_le_sum (s := univ) fun i _ => pt i
  rw [sum_add_distrib, sum_sub_distrib, sum_softmaxVec_eq_one ht, sum_softmaxVec_eq_one ht, ← mul_sum] at s
  linarith

private theorem eventBound (ht : 0 < T) (x y : RVec T) (A : Finset (Fin T)) :
    |(∑ i ∈ A, softmaxVec y i) - ∑ i ∈ A, softmaxVec x i| ≤
      (∑ i, |softmaxVec y i - softmaxVec x i|) / 2 := by
  let δ := fun i => softmaxVec y i - softmaxVec x i
  have z : ∑ i ∈ Aᶜ, δ i = -(∑ i ∈ A, δ i) := by
    have s := sum_add_sum_compl A δ
    have t : ∑ i, δ i = 0 := by
      simp only [δ, sum_sub_distrib, sum_softmaxVec_eq_one ht, sub_self]
    linarith
  have b := abs_sum_le_sum_abs δ Aᶜ
  rw [z, abs_neg] at b
  rw [← sum_sub_distrib, ← sum_add_sum_compl A (fun i => |δ i|)]
  exact le_div_iff₀ (by norm_num : (0:ℝ) < 2) |>.mpr (by
    rw [mul_two]
    exact add_le_add (abs_sum_le_sum_abs δ A) b)

/-- Cell caps at both endpoints control log partition, forward KL, TV and every retrieval event. -/
theorem massWeighted (c : Cover G (range T) m) (ht : 0 < T) (x y : RVec T) (p e : Cell → ℝ)
    (h : ∀ u ∈ G, ∀ i : Fin T, i.val ∈ u → |y i - x i| ≤ e u)
    (hp : ∀ u ∈ G, cellMass x u ≤ p u ∧ cellMass y u ≤ p u) :
    |logSumExp y - logSumExp x| ≤ weighted G p e ∧
    klSoftmax x y ≤ 2 * weighted G p e ∧
    (∑ i, |softmaxVec y i - softmaxVec x i|) / 2 ≤ weighted G p e ∧
    ∀ A : Finset (Fin T), |(∑ i ∈ A, softmaxVec y i) - ∑ i ∈ A, softmaxVec x i| ≤ weighted G p e := by
  have a := meanBound c ht x y p e h fun u hu => (hp u hu).1
  have b := meanBound c ht y x p e
    (fun u hu i hi => by rw [abs_sub_comm]; exact h u hu i hi) fun u hu => (hp u hu).2
  have k := klBound ht x y a
  have z := (OneShotQwen25Dense.klSoftmax_nonneg ht x y).trans k
  have r := (OneShotQwen25Dense.klSoftmax_nonneg ht y x).trans (klBound ht y x b)
  have t : (∑ i, |softmaxVec y i - softmaxVec x i|) / 2 ≤ weighted G p e := by
    rcases le_total (logSumExp y) (logSumExp x) with l | l
    · exact tvBound ht x y a l
    · simp_rw [abs_sub_comm (softmaxVec y _)]
      exact tvBound ht y x b l
  exact ⟨abs_le.mpr ⟨by linarith, by linarith⟩, by linarith, t, fun A => (eventBound ht x y A).trans t⟩

/-- Peel selected tokens and retain exactly the nonempty remainders. -/
def peel (G : Cells) (O : Cell) : Cells :=
  atoms O ∪ (G.image fun u => u \ O).filter Finset.Nonempty

/-- Peeling preserves the exact cover and adds at most one cell per peeled token. -/
theorem peelCover (c : Cover G I m) (h : O ⊆ I) :
    Cover (peel G O) I (peel G O).card ∧ (peel G O).card ≤ m + O.card := by
  let R := (G.image fun u => u \ O).filter Finset.Nonempty
  have r : Cover R (I \ O) R.card := by
    refine ⟨rfl, fun _ hv => (mem_filter.mp hv).2, ?_, ?_, ?_⟩
    · intro v hv i hi
      obtain ⟨u, hu, rfl⟩ := mem_image.mp (mem_filter.mp hv).1
      exact mem_sdiff.mpr ⟨c.inside u hu (mem_sdiff.mp hi).1, (mem_sdiff.mp hi).2⟩
    · intro i hi
      obtain ⟨u, hu, hiu⟩ := c.total i (mem_sdiff.mp hi).1
      have hi' : i ∈ u \ O := mem_sdiff.mpr ⟨hiu, (mem_sdiff.mp hi).2⟩
      exact ⟨_, mem_filter.mpr ⟨mem_image_of_mem _ hu, ⟨i, hi'⟩⟩, hi'⟩
    · intro v hv w hw i hi hj
      obtain ⟨u, hu, rfl⟩ := mem_image.mp (mem_filter.mp hv).1
      obtain ⟨t, ht, rfl⟩ := mem_image.mp (mem_filter.mp hw).1
      rw [c.unique u hu t ht i (mem_sdiff.mp hi).1 (mem_sdiff.mp hj).1]
  have a := (atoms_cover O).join r disjoint_sdiff
  rw [union_sdiff_of_subset h] at a
  have b : R.card ≤ m := (card_filter_le _ _).trans (card_image_le.trans_eq c.size)
  exact ⟨a.size.symm ▸ a, a.size.trans_le (by omega)⟩

/-- Each new cell refines a previous cell. -/
theorem peelParent (c : Cover G I m) (h : O ⊆ I) (hv : v ∈ peel G O) :
    ∃ u ∈ G, v ⊆ u := by
  rcases mem_union.mp hv with a | b
  · obtain ⟨i, hi, rfl⟩ := mem_image.mp a
    obtain ⟨u, hu, hiu⟩ := c.total i (h hi)
    exact ⟨u, hu, singleton_subset_iff.mpr hiu⟩
  · obtain ⟨u, hu, rfl⟩ := mem_image.mp (mem_filter.mp b).1
    exact ⟨u, hu, sdiff_subset⟩

section
variable (q : Vec d) (k : ℕ → Vec d) (z : Vec d)

/-- Least enclosing radius about a fixed center. -/
def ballOn (u : Cell) (h : u.Nonempty) : Ball d :=
  ⟨z, u.sup' h (fun i => ‖k i - z‖)⟩

/-- Upper endpoint of the intersection of both score intervals. -/
def tightUpper (u : Cell) : ℝ :=
  if h : u.Nonempty then upper q (boxOn k u h) (ballOn k z u h) else 0

/-- Lower endpoint by reflection. -/
def tightLower (u : Cell) : ℝ := -tightUpper (-q) k z u

/-- Intersection width before evaluating the affine certificate. -/
def tightWidth (u : Cell) : ℝ := tightUpper q k z u - tightLower q k z u

/-- The actual enclosing summaries certify every cell of the cover. -/
theorem tightBounds (c : Cover G I m) (q : Vec d) (k : ℕ → Vec d) (z : Vec d) :
    Bounds G (tightLower q k z) (tightWidth q k z) (fun i => inner ℝ q (k i)) := by
  intro u hu i hi
  have h := c.live u hu
  rw [tightWidth, add_sub_cancel]
  simp only [tightLower, tightUpper, dite_eq_left h]
  exact enclosed q (k i) (boxOn k u h) (ballOn k z u h)
    (fun j => inf'_le (fun t => k t j) hi) (fun j => le_sup' (fun t => k t j) hi)
    (le_sup' (fun t => ‖k t - z‖) hi)

/-- Intersection widths are nonnegative. -/
theorem widthNonneg (hu : u.Nonempty) : 0 ≤ tightWidth q k z u := by
  obtain ⟨i, hi⟩ := id hu
  have c : Cover {u} u 1 := ⟨by simp, by simp [hu], by simp, by simp, by simp⟩
  have a := tightBounds c q k z u (mem_singleton_self _) i hi
  linarith [a.1, a.2]

/-- The least fixed-center radius contracts under restriction. -/
theorem ballOnNested (hv : v.Nonempty) (h : v ⊆ u) :
    nested (ballOn k z v hv) (ballOn k z u (hv.mono h)) := by
  simpa [ballOn, nested] using sup'_mono (fun i => ‖k i - z‖) h hv

/-- Both endpoints tighten even if the active constraint changes. -/
theorem widthMono (hv : v.Nonempty) (h : v ⊆ u) : tightWidth q k z v ≤ tightWidth q k z u := by
  have a (p : Vec d) : tightUpper p k z v ≤ tightUpper p k z u := by
    simp only [tightUpper, dite_eq_left hv, dite_eq_left (hv.mono h)]
    exact min_le_min (boxOn_mono k p hv h).2 (ballMono p (ballOnNested k z hv h))
  exact sub_le_sub (a q) (neg_le_neg (a (-q)))

/-- The intersection is no wider than either constituent interval. -/
theorem widthLeMin (hu : u.Nonempty) :
    tightWidth q k z u ≤ min (boxU q (boxOn k u hu) - boxL q (boxOn k u hu))
      (ballU q (ballOn k z u hu) - ballL q (ballOn k z u hu)) := by
  simp only [tightWidth, tightLower, tightUpper, dite_eq_left hu, upper, boxL, ballL]
  exact le_min (sub_le_sub (min_le_left _ _) (neg_le_neg (min_le_left _ _)))
    (sub_le_sub (min_le_right _ _) (neg_le_neg (min_le_right _ _)))

/-- Singleton score enclosures are exact even far from the common center. -/
theorem singletonWidth (i : ℕ) : tightWidth q k z {i} = 0 := by
  refine le_antisymm ((widthLeMin q k z (singleton_nonempty i)).trans
    ((min_le_left _ _).trans ?_)) (widthNonneg q k z (singleton_nonempty i))
  simp [boxL, boxOn, boxU, sum_neg_distrib]

end

/-- Peeling the lone outlier of size R leaves a nonsingleton cell of zero width. -/
theorem outlierPeel (R : ℝ) (hr : 0 < R) :
    let p : Vec 1 := WithLp.toLp 2 (fun _ => (1 : ℝ))
    let x : ℕ → Vec 1 := fun i => WithLp.toLp 2 (fun _ => if i = 2 then R else 0)
    let U : Cell := {2, 1, 0}
    let V := U \ {2}
    V ∈ peel {U} {2} ∧ tightWidth p x 0 V = 0 ∧ tightWidth p x 0 U = R ∧
      ∀ t ∈ peel {U} {2}, tightWidth p x 0 t = 0 := by
  intro p x U V
  have he : V = {1, 0} := by decide
  have hv : tightWidth p x 0 V = 0 := by
    norm_num [he, tightWidth, tightLower, tightUpper, upper, boxOn, boxU, ballOn, ballU,
      sup'_insert (singleton_nonempty 0), inf'_insert (singleton_nonempty 0), EuclideanSpace.norm_eq, p, x]
  refine ⟨by decide, hv, ?_, ?_⟩
  · norm_num [U, tightWidth, tightLower, tightUpper, upper, boxOn, boxU, ballOn, ballU,
      sup'_insert (show ({1, 0} : Cell).Nonempty by decide), sup'_insert (singleton_nonempty 0),
      inf'_insert (show ({1, 0} : Cell).Nonempty by decide), inf'_insert (singleton_nonempty 0),
      EuclideanSpace.norm_eq, p, x, Real.sqrt_sq hr.le, hr.le]
  · rw [show peel {U} {2} = {{2}, V} by decide]
    intro t ht
    rcases mem_insert.mp ht with rfl | h
    · exact singletonWidth _ _ _ _
    · exact (mem_singleton.mp h).symm ▸ hv

/-- For any target radius, one key suffices to exceed it and peeling makes every radius zero. -/
theorem unboundedPeel (B : ℝ) :
    ∃ (p : Vec 1) (k : ℕ → Vec 1) (U : Cell),
      B < excess (tightWidth p k 0 U)/2 ∧
      ∀ v ∈ peel {U} {2}, excess (tightWidth p k 0 v)/2 = 0 := by
  let R := 4*(|B|+2)
  have h : 0 < R := by unfold R; positivity
  refine ⟨WithLp.toLp 2 (fun _ => 1), fun i => WithLp.toLp 2 (fun _ => if i = 2 then R else 0),
    {2,1,0}, ?_, fun v hv => ?_⟩
  · rw [(outlierPeel R h).2.2.1]
    have a := (gapRange h).1
    unfold R at *
    linarith [le_abs_self B]
  · rw [(outlierPeel R h).2.2.2 v hv]
    simp [excess, secant]

/-- A firing set of at most eight tokens still raises an alarm in a surviving cell. -/
theorem peelWake (c : Cover G I m) (ho : O ⊆ I) (q z : Vec d) (k : ℕ → Vec d)
    {P : Cell} (hp : P ⊆ I) (hs : P.card ≤ 8) {τ L Z : ℝ}
    (ht : 0 < τ) (hl : 0 < L) (hz : L ≤ Z)
    (fire : τ*Z ≤ ∑ i ∈ P, exp (inner ℝ q (k i))) :
    ∃ v ∈ peel G O, ∃ i ∈ P, i ∈ v ∧ τ*L ≤ 8*exp (tightUpper q k z v) := by
  have a := (peelCover c ho).1
  have h : τ*L ≤ ∑ i ∈ P, exp (inner ℝ q (k i)) :=
    (mul_le_mul_of_nonneg_left hz ht.le).trans fire
  have ne : P.Nonempty := by
    by_contra! e
    rw [e, sum_empty] at h
    exact (mul_pos ht hl).not_ge h
  by_contra! e
  have t : ∑ i ∈ P, exp (inner ℝ q (k i)) < ∑ _i ∈ P, τ*L/8 := by
    refine sum_lt_sum_of_nonempty ne fun i hi => ?_
    obtain ⟨v,hv,hit⟩ := a.total i (hp hi)
    have b := (tightBounds a q k z v hv i hit).2
    rw [tightWidth, add_sub_cancel] at b
    linarith [exp_le_exp.mpr b, e v hv i hi hit]
  rw [sum_const, nsmul_eq_mul] at t
  have l : (P.card : ℝ) ≤ 8 := by exact_mod_cast hs
  nlinarith [mul_le_mul_of_nonneg_right l (mul_pos ht hl).le]

/-- The peeled geometry is directly executable as a bridge row. -/
def peeledRow (c : Cover G (range T) m) (ho : O ⊆ range T)
    (q z : Vec d) (k : ℕ → Vec d) (w : ℕ → ℝ) : Row d T :=
  ⟨_, _, (peelCover c ho).1, q.ofLp, fun i => (k i).ofLp, w, tightLower q k z,
    tightWidth q k z, by
      simpa [dot, EuclideanSpace.inner_eq_star_dotProduct, dotProduct, mul_comm]
        using tightBounds (peelCover c ho).1 q k z⟩

/-- A raw per-row budget transfers to the peeled row. -/
theorem inheritRadius (c : Cover G (range T) m) (ho : O ⊆ range T)
    (q z : Vec d) (k : ℕ → Vec d) (w : ℕ → ℝ) {r : ℝ}
    (h : ∀ u ∈ G, excess (tightWidth q k z u)/2 ≤ r) :
    let a := peeledRow c ho q z k w
    ∀ v ∈ a.cells, excess (a.width v)/2 ≤ r := by
  intro a v hv
  obtain ⟨u,hu,s⟩ := peelParent c ho hv
  have hv' := a.cover.live v hv
  exact (div_le_div_of_nonneg_right (gapStrict.monotoneOn
    (Set.mem_Ici.mpr (widthNonneg q k z hv'))
    (Set.mem_Ici.mpr (widthNonneg q k z (c.live u hu))) (widthMono q k z hv' s))
    (by norm_num : (0:ℝ) ≤ 2)).trans (h u hu)

/-- Joint uniform and mass-weighted bounds on one actual moment read. -/
def RowLaw (a : Row d T) : Prop :=
  let f := fun i => dot a.q (a.k i)
  let x := fun i : Fin T => f i
  let y := fun i : Fin T => approxScore a.cells a.lo a.width f i
  let e := fun u => excess (a.width u)/2
  ∀ (p : Cell → ℝ) (r M : ℝ), 0 ≤ r → 0 ≤ M → (∀ i < T, |a.v i| ≤ M) →
    (∀ u ∈ a.cells, e u ≤ r) →
    (∀ u ∈ a.cells, cellMass x u ≤ p u ∧ cellMass y u ≤ p u) →
    let W := weighted a.cells p e
    |log (totalLane a.cells a.lo a.width a.q a.k (fun _ => 1)) - logSumExp x| ≤ min r W ∧
    klSoftmax x y ≤ min (excess (2*r)) (2*W) ∧
    (∑ i, |softmaxVec y i - softmaxVec x i|)/2 ≤ W ∧
    |drift a| ≤ min (2*tanh (r/2)*M) (2*W*M)

/-- Use the same fitted scores in both certificates and in the actual denominator. -/
theorem rowLaw (ht : 0 < T) (a : Row d T) : RowLaw a := by
  unfold RowLaw
  intro f x y e p r M hr hm hv he hp W
  have h := certify a.cover ht _ _ _ _ _ r M a.sound hr hm he hv
  have eq (u) (hu : u ∈ a.cells) (i) (hi : i ∈ u) :
      approxScore a.cells a.lo a.width f i = fitted (a.lo u) (a.width u) (f i) := by
    unfold approxScore
    rw [sum_eq_single_of_mem u hu, ite_eq_left hi]
    exact fun v hv' ne => ite_eq_right fun hj => ne (a.cover.unique v hv' u hu i hj hi)
  have b := massWeighted a.cover ht x y p e (by
    intro u hu i hi
    unfold y x
    rw [eq u hu i hi]
    exact (fit (a.sound u hu i hi).1 (a.sound u hu i hi).2).1) hp
  have z : totalLane a.cells a.lo a.width a.q a.k (fun _ => 1) = ∑ i, exp (y i) := by
    unfold totalLane y
    rw [Fin.sum_univ_eq_sum_range (fun i => exp (approxScore a.cells a.lo a.width f i)), ← sumCells a.cover]
    refine sum_congr rfl fun u hu => ?_
    obtain ⟨i,hi⟩ := a.cover.live u hu
    obtain ⟨l,t⟩ := a.sound u hu i hi
    rw [momentEq _ _ _ _ _ _ (fun j hj => (a.sound u hu j hj).1) (by linarith)]
    exact sum_congr rfl fun j hj => by rw [eq u hu j hj, mul_one]
  refine ⟨le_min h.2.1 (by rw [z]; exact b.1), le_min h.2.2.1 b.2.1, b.2.2.1,
    le_min h.2.2.2.2 ?_⟩
  have l := route ht x y (fun i => a.v i) (fun i => a.v i) M 0
    (fun i => by rw [Real.norm_eq_abs]; exact hv i i.isLt) (by simp)
  rw [zero_add, Real.norm_eq_abs] at l
  rw [drift, h.2.2.2.1]
  exact l.trans (mul_le_mul_of_nonneg_right (by linarith [b.2.2.1]) hm)

/-- A top budget for fixed charges minimizes the remaining sum among equal budgets.
For a partial split use the guaranteed reduction as the charge. -/
theorem topOptimal (w : Cell → ℝ) {A B : Cells} (ha : A ⊆ G) (hb : B ⊆ G)
    (hc : A.card = B.card) (h : ∀ a ∈ A, ∀ b ∈ G \ A, w b ≤ w a) :
    ∑ u ∈ G \ A, w u ≤ ∑ u ∈ G \ B, w u := by
  let f := equivOfCardEq (card_sdiff_comm hc.symm)
  have i : ∑ u ∈ B \ A, w u ≤ ∑ u ∈ A \ B, w u := by
    rw [← sum_coe_sort, ← sum_coe_sort (A \ B), ← Equiv.sum_comp f]
    exact sum_le_sum fun b _ => h _ (mem_sdiff.mp (f b).property).1 _
      (mem_sdiff.mpr ⟨hb (mem_sdiff.mp b.property).1, (mem_sdiff.mp b.property).2⟩)
  rw [← sdiff_inter_self_right B A, ← sdiff_inter_self_left A B,
    sum_sdiff_eq_sub inter_subset_right, sum_sdiff_eq_sub inter_subset_left] at i
  rw [sum_sdiff_eq_sub ha, sum_sdiff_eq_sub hb]
  linarith

/-- A cell with fewer than budget many weak competitors must be opened. -/
theorem selected (w : Cell → ℝ) {A : Cells} (ha : A ⊆ G)
    (h : ∀ a ∈ A, ∀ b ∈ G \ A, w b ≤ w a) (hu : u ∈ G)
    (few : ((G.erase u).filter fun v => w u ≤ w v).card < A.card) : u ∈ A := by
  by_contra e
  apply few.not_ge
  apply card_le_card
  intro v hv
  exact mem_filter.mpr ⟨mem_erase.mpr ⟨fun eq => e (eq ▸ hv), ha hv⟩,
    h v hv u (mem_sdiff.mpr ⟨hu,e⟩)⟩

/-- Exact numerator retention depends on the remaining partition error. -/
theorem retention (ht : 0 < T) (x y : RVec T) (i : Fin T) (hi : y i = x i)
    {η : ℝ} (hz : logSumExp y - logSumExp x ≤ η) :
    (1-η)*softmaxVec x i ≤ exp (-η)*softmaxVec x i ∧
    exp (-η)*softmaxVec x i ≤ softmaxVec y i := by
  have p := softmaxVec_pos ht x i
  refine ⟨mul_le_mul_of_nonneg_right (by linarith [add_one_le_exp (-η)]) p.le, ?_⟩
  rw [← le_div_iff₀ p, ← le_log_iff_exp_le (div_pos (softmaxVec_pos ht y i) p),
    logRatio ht, hi]
  linarith

/-- A computable mass cap from a cell score ceiling and a positive partition floor. -/
theorem massCap (x : RVec T) {L U : ℝ} (hl : 0 < L)
    (hz : L ≤ ∑ i, exp (x i)) (hu : ∀ i : Fin T, i.val ∈ u → x i ≤ U) :
    cellMass x u ≤ u.card * (exp U / L) := by
  rw [← nsmul_eq_mul, ← sum_const]
  refine sum_le_sum fun i hi => ?_
  split
  · exact div_le_div₀ (exp_pos U).le (exp_le_exp.mpr (hu ⟨i, by assumption⟩ hi)) hl hz
  · positivity

/-- A single closed width-1260 cell with mass cap one part per billion. -/
theorem rare : 313 ≤ excess 1260 / 2 ∧ (1/10^9)*(excess 1260/2) ≤ 630/10^9 := by
  obtain ⟨h,k⟩ := gapRange (show (0:ℝ) < 1260 by norm_num)
  constructor <;> linarith

/-- For simultaneous exact openings only closed cells need informative caps.
The rank test supplies the exact numerator and the residual sum controls normalization. -/
theorem needleBudget (c : Cover G (range T) m) (ht : 0 < T) (x y : RVec T)
    (p e : Cell → ℝ) {A : Cells} (ha : A ⊆ G)
    (rank : ∀ a ∈ A, ∀ b ∈ G \ A, p b * e b ≤ p a * e a)
    (hu : u ∈ G) (few : ((G.erase u).filter fun v => p u * e u ≤ p v * e v).card < A.card)
    (i : Fin T) (hi : i.val ∈ u)
    (opened : ∀ v ∈ A, ∀ j : Fin T, j.val ∈ v → y j = x j)
    (closed : ∀ v ∈ G \ A, ∀ j : Fin T, j.val ∈ v → |y j - x j| ≤ e v)
    (caps : ∀ v ∈ G \ A, cellMass x v ≤ p v ∧ cellMass y v ≤ p v) :
    let W := weighted (G \ A) p e
    (1-W) * softmaxVec x i ≤ softmaxVec y i ∧ klSoftmax x y ≤ 2*W := by
  intro W
  let p' := fun v => if v ∈ A then max (cellMass x v) (cellMass y v) else p v
  let e' := fun v => if v ∈ A then 0 else e v
  have b := massWeighted c ht x y p' e' (by
    intro v hv j hj
    by_cases h : v ∈ A
    · simp [e', h, opened v h j hj]
    · simpa [e', h] using closed v (mem_sdiff.mpr ⟨hv,h⟩) j hj) (by
    intro v hv
    by_cases h : v ∈ A
    · simp [p', h]
    · simpa [p', h] using caps v (mem_sdiff.mpr ⟨hv,h⟩))
  have eq : weighted G p' e' = W := by
    unfold weighted
    rw [← sum_sdiff ha, sum_eq_zero (s := A) (fun v hv => by simp [e',hv]), add_zero]
    exact sum_congr rfl fun v hv => by simp [p',e',(mem_sdiff.mp hv).2]
  rw [eq] at b
  have hu' := selected (fun v => p v * e v) ha rank hu few
  have r := retention ht x y i (opened u hu' i hi) (abs_le.mp b.1).2
  exact ⟨r.1.trans r.2, b.2.1⟩

/-- One exact opening. Entries represent two equal-size groups at the left endpoints
of their certified intervals. The first group contains the needle. -/
theorem budgetOne (D : ℝ) (hD : 100 ≤ D) :
    let t := excess D / 4
    let a := excess (2*D) / 2
    let p := 1 / (exp t + 1)
    let x : RVec 2 := ![t, 0]
    let bad : RVec 2 := ![fitted t D t, 0]
    let good : RVec 2 := ![t, fitted 0 (2*D) 0]
    D/8 - 1 ≤ t ∧ 2*t < a ∧ p*a < 1*(2*t) ∧ p*a ≤ 18/t ∧
    softmaxVec x 1 = p ∧ softmaxVec ![bad 0, good 1] 1 ≤ p ∧ softmaxVec good 1 ≤ p ∧
    softmaxVec x 0 - softmaxVec bad 0 = 1 - 2*p ∧
    softmaxVec bad 0 = exp (-t) * softmaxVec x 0 ∧
    1 - 2*p ≤ (∑ i, |softmaxVec bad i - softmaxVec x i|)/2 ∧
    t/2 ≤ klSoftmax x bad ∧ softmaxVec x 0 ≤ softmaxVec good 0 ∧
    klSoftmax x good ≤ p*a ∧ (∑ i, |softmaxVec good i - softmaxVec x i|)/2 ≤ p*a := by
  intro t a p x bad good
  have t0 : D/8 - 1 ≤ t := by unfold t; linarith [(gapRange (show 0 < D by linarith)).1]
  have ht : 10 ≤ t := by linarith
  have tp : 0 < t := by linarith
  have ha : 2*t < a := by
    have h := gapStrict (Set.mem_Ici.mpr (show 0 ≤ D by linarith))
      (Set.mem_Ici.mpr (show 0 ≤ 2*D by linarith)) (by linarith)
    unfold a t
    linarith
  have ap : 0 < a := by linarith
  have au : a ≤ 9*t := by unfold a; linarith [(gapRange (show 0 < 2*D by linarith)).2]
  have pu : p ≤ 1/4 := by
    unfold p
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    linarith [add_one_le_exp t]
  have small : p*a ≤ 18/t := by
    unfold p
    rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) tp]
    nlinarith [quadratic_le_exp_of_nonneg tp.le]
  have e : bad = ![-t, 0] := by
    have f : fitted t D t = -t := by simp [fitted]; unfold t; ring
    simp [bad, f]
  have g : good = ![t, -a] := by simp [good, fitted, a]
  have px : softmaxVec x 1 = p := by simp [x, softmaxVec, Fin.sum_univ_two, p]
  have nx : softmaxVec x 0 = 1 - p := by
    have h := sum_softmaxVec_eq_one (by decide : 0 < 2) x
    rw [Fin.sum_univ_two, px] at h
    linarith
  have nb : softmaxVec bad 0 = p := by
    simp [e, softmaxVec, Fin.sum_univ_two, exp_neg, p]
    field_simp
    ring
  have cb (r : ℝ) (hr : t-a ≤ r) : softmaxVec ![r, -a] 1 ≤ p := by
    simp [softmaxVec, Fin.sum_univ_two, p]
    rw [← one_div, div_le_div_iff₀ (by positivity) (by positivity), mul_add, ← exp_add]
    linarith [exp_le_exp.mpr (show -a+t ≤ r by linarith)]
  have zg : logSumExp good ≤ logSumExp x := by
    apply log_le_log (sum_exp_pos (by decide : 0 < 2) good)
    simp [g, x, Fin.sum_univ_two, ap.le]
  have eg : ∑ i, softmaxVec x i * |good i - x i| ≤ p*a := by
    rw [Fin.sum_univ_two, px]
    simp [g, x, abs_of_pos ap]
  refine ⟨t0, ha, ?_, small, px, ?_, by rw [g]; exact cb t (by linarith), ?_, ?_, ?_, ?_, ?_,
    (klBound (by decide) x good eg).trans (by linarith), tvBound (by decide) x good eg zg⟩
  · exact small.trans_lt ((div_lt_iff₀ tp).mpr (by nlinarith))
  · rw [e, g]
    exact cb (-t) (by linarith)
  · rw [nx, nb]; ring
  · rw [nb, nx, exp_neg]
    unfold p
    field_simp
    ring
  · have s := eventBound (by decide) x bad {0}
    rw [sum_singleton, sum_singleton, nb, nx] at s
    exact le_trans (by linarith [neg_le_abs (p - (1-p))]) s
  · have z : logSumExp bad = logSumExp x - t := by
      conv_rhs => rhs; rw [← log_exp t]
      simp only [logSumExp, Fin.sum_univ_two, e, x, Matrix.cons_val_zero, Matrix.cons_val_one,
        exp_zero, exp_neg]
      rw [← log_div (by positivity) (exp_pos _).ne']
      congr 1
      field_simp
      ring
    unfold klSoftmax
    simp_rw [logRatio (by decide : 0 < 2) x bad, z]
    rw [Fin.sum_univ_two, px, nx]
    simp [e, x]
    nlinarith
  · have s := sum_softmaxVec_eq_one (by decide : 0 < 2) good
    rw [Fin.sum_univ_two, g] at s
    rw [nx, g]
    linarith [cb t (by linarith)]

open Matrix
variable {n : ℕ} {U : Matrix (Fin d) (Fin d) ℝ}

/-- An orthogonal basis change preserves Chord's dot product. -/
theorem orthogonalDot (h : Uᵀ * U = 1) (q k : RVec d) :
    dot (U *ᵥ q) (U *ᵥ k) = dot q k := by
  change (U *ᵥ q) ⬝ᵥ (U *ᵥ k) = q ⬝ᵥ k
  rw [dotProduct_mulVec, ← mulVec_transpose, mulVec_mulVec, h, one_mulVec]

/-- Post-position rotations preserve every score, hence every score spread and readout. -/
theorem rotateScores {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (h : Uᵀ * U = 1) (q : RVec d) (k : Fin n → RVec d) (s : ℝ) (b : RVec n) (v : Fin n → E) :
    let score := fun i => s * dot q (k i) + b i
    let rot := fun i => s * dot (U *ᵥ q) (U *ᵥ k i) + b i
    rot = score ∧ softmaxVec rot = softmaxVec score ∧ readout rot v = readout score v := by
  simp [orthogonalDot h]

/-- Exact Euclidean ball support in the rotated frame, including enclosure distances. -/
theorem rotateBall (h : Uᵀ * U = 1) (q k : Vec d) (b : Ball d) :
    let R := U.toEuclideanLin
    let a : Ball d := ⟨R b.c, b.r⟩
    ‖R k - a.c‖ = ‖k - b.c‖ ∧ ballU (R q) a = ballU q b ∧ ballL (R q) a = ballL q b := by
  intro R a
  have hi (x y : Vec d) : inner ℝ (R x) (R y) = inner ℝ x y := by
    simp only [EuclideanSpace.inner_eq_star_dotProduct, star_trivial]
    exact orthogonalDot h y.ofLp x.ofLp
  have hn (x : Vec d) : ‖R x‖ = ‖x‖ := by
    simpa only [real_inner_self_eq_norm_sq, Real.sqrt_sq (norm_nonneg _)] using congrArg Real.sqrt (hi x x)
  simp only [a, ballL, ballU, ← map_sub, inner_neg_left, norm_neg, hi, hn, and_self]

/-- Width of the actual axis-aligned support interval. -/
theorem boxWidth (q : Vec d) (b : Box d) (hb : ∀ j, b.lo j ≤ b.hi j) :
    boxU q b - boxL q b = ∑ j, |q j| * (b.hi j - b.lo j) := by
  rw [boxL, sub_neg_eq_add, boxU_eq_center_radius q b hb, boxU_eq_center_radius (-q) b hb]
  simp only [← sum_add_distrib, PiLp.neg_apply, abs_neg]
  exact sum_congr rfl fun i _ => by ring

/-- For keys in a column subspace, coordinates outside it vanish in the principal frame. -/
theorem alignedWidth (h : Uᵀ * U = 1) (S : Finset (Fin d)) (q : RVec d)
    (k : ℕ → RVec d) (hu : u.Nonempty) (hq : ∀ j ∈ S, dot (U.col j) q = 0)
    (hk : ∀ i ∈ u, ∃ a : RVec d, k i = U *ᵥ a ∧ ∀ j ∉ S, a j = 0) :
    let p : Vec d := WithLp.toLp 2 (Uᵀ *ᵥ q)
    let x : ℕ → Vec d := fun i => WithLp.toLp 2 (Uᵀ *ᵥ k i)
    boxU p (boxOn x u hu) - boxL p (boxOn x u hu) = 0 := by
  intro p x
  obtain ⟨i,hi⟩ := id hu
  rw [boxWidth _ _ (fun j => (inf'_le (fun t => x t j) hi).trans (le_sup' (fun t => x t j) hi))]
  refine sum_eq_zero fun j _ => ?_
  by_cases hj : j ∈ S
  · rw [show p j = 0 from hq j hj, abs_zero, zero_mul]
  have e (t) (ht : t ∈ u) : x t j = 0 := by
    obtain ⟨a,r,g⟩ := hk t ht
    change (Uᵀ *ᵥ k t) j = 0
    rw [r, mulVec_mulVec, h, one_mulVec, g j hj]
  obtain ⟨l,hl,el⟩ := exists_mem_eq_inf' hu (fun t => x t j)
  obtain ⟨r,hr,er⟩ := exists_mem_eq_sup' hu (fun t => x t j)
  simp [boxOn, el, er, e l hl, e r hr]

/-- Coordinate hull of the segment from the origin to Δk. -/
def segmentBox (k : RVec d) (Δ : ℝ) : Box d :=
  ⟨fun j => min 0 (Δ * k j), fun j => max 0 (Δ * k j)⟩

/-- Rank-one width is a sum of absolute coordinate products. -/
theorem rankOneWidth (q k : RVec d) {Δ : ℝ} (hΔ : 0 ≤ Δ) :
    let b := segmentBox k Δ
    let x : Vec d := WithLp.toLp 2 q
    boxU x b - boxL x b = Δ * ∑ j, |q j| * |k j| := by
  intro b x
  rw [boxWidth x b fun j => (min_le_left _ _).trans (le_max_left _ _), mul_sum]
  refine sum_congr rfl fun i _ => ?_
  simp only [x, b, segmentBox, max_sub_min_eq_abs, sub_zero, abs_mul, abs_of_nonneg hΔ]
  ring

/-- Orthogonal columns with identical absolute entries give true score zero and width Δ. -/
theorem flatWidth (h : Uᵀ * U = 1) (i j : Fin d) (hne : i ≠ j)
    (hf : ∀ a, |U a i| = |U a j|) {Δ : ℝ} (hΔ : 0 ≤ Δ) :
    let b := segmentBox (U.col j) Δ
    let x : Vec d := WithLp.toLp 2 (U.col i)
    (∀ t : ℝ, dot (U.col i) (t • U.col j) = 0) ∧ boxU x b - boxL x b = Δ := by
  intro b x
  have hd (a : Fin d) : dot (U.col i) (U.col a) = if i = a then 1 else 0 := by
    simpa only [dot, col_apply, Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply]
      using congrArg (fun M => M i a) h
  constructor
  · intro t
    change U.col i ⬝ᵥ (t • U.col j) = 0
    rw [dotProduct_smul]
    change t • dot (U.col i) (U.col j) = 0
    simp [hd, hne]
  · rw [rankOneWidth _ _ hΔ]
    have e : ∑ a, |U.col i a| * |U.col j a| = dot (U.col i) (U.col i) := by
      refine sum_congr rfl fun a _ => ?_
      rw [col_apply, col_apply, ← hf, ← abs_mul, abs_of_nonneg (mul_self_nonneg _)]
    rw [e, hd, ite_eq_left rfl, mul_one]

/-- For unit directions the rank-one width cannot exceed Δ in any basis. -/
theorem unitWidth (q k : RVec d) (hq : dot q q = 1) (hk : dot k k = 1) {Δ : ℝ} (hΔ : 0 ≤ Δ) :
    let b := segmentBox k Δ
    let x : Vec d := WithLp.toLp 2 q
    boxU x b - boxL x b ≤ Δ := by
  intro b x
  rw [rankOneWidth _ _ hΔ]
  apply mul_le_of_le_one_right hΔ
  unfold dot at hq hk
  simpa only [pow_two, abs_mul_abs_self, hq, hk, Real.sqrt_one, one_mul] using
    Real.sum_mul_le_sqrt_mul_sqrt univ (fun j => |q j|) (fun j => |k j|)

/-- A normalized four-coordinate Walsh transform. -/
def H4 : Matrix (Fin 4) (Fin 4) ℝ :=
  !![1/2, 1/2, 1/2, 1/2; 1/2, -1/2, 1/2, -1/2; 1/2, 1/2, -1/2, -1/2; 1/2, -1/2, -1/2, 1/2]

/-- Two consecutive rotary planes. -/
def rotary4 (a b : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  !![cos a, -sin a, 0, 0; sin a, cos a, 0, 0; 0, 0, cos b, -sin b; 0, 0, sin b, cos b]

/-- The normalized transform has orthonormal columns. -/
theorem H4_orthogonal : H4ᵀ * H4 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> norm_num [H4, Matrix.mul_apply, Fin.sum_univ_succ, Matrix.one_apply]

/-- The two-plane rotary matrix is orthogonal for every pair of angles. -/
theorem rotary4_orthogonal (a b : ℝ) : (rotary4 a b)ᵀ * rotary4 a b = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [rotary4, Matrix.mul_apply, Fin.sum_univ_succ, Matrix.one_apply] <;>
    nlinarith [sin_sq_add_cos_sq a, sin_sq_add_cos_sq b]

/-- This transform cannot commute through two distinct rotary actions. -/
theorem hadamardRoPE {a b : ℝ} (h : cos a ≠ cos b ∨ sin a ≠ sin b) :
    H4 * rotary4 a b ≠ rotary4 a b * H4 := by
  intro e
  have e₀ := congrArg (fun M => M 0 0) e
  have e₁ := congrArg (fun M => M 0 2) e
  have e₂ := congrArg (fun M => M 1 2) e
  norm_num [Matrix.mul_apply, H4, rotary4, Fin.sum_univ_succ] at e₀ e₁ e₂
  rcases h with h | h <;> apply h <;> linarith

/-- A concrete quarter-turn and identity rotation. -/
theorem quarterRoPE : H4 * rotary4 (π/2) 0 ≠ rotary4 (π/2) 0 * H4 :=
  hadamardRoPE (Or.inl (by simp))

/-- Explicit four-dimensional separation. -/
theorem H4Width {Δ : ℝ} (hΔ : 0 ≤ Δ) :
    let w := fun (q k : RVec 4) => boxU (WithLp.toLp 2 q) (segmentBox k Δ) -
      boxL (WithLp.toLp 2 q) (segmentBox k Δ)
    w (H4.col 1) (H4.col 0) = Δ ∧ w (Pi.single 1 1) (Pi.single 0 1) = 0 := by
  intro w
  refine ⟨(flatWidth H4_orthogonal 1 0 (by decide) ?_ hΔ).2, ?_⟩
  · intro i
    fin_cases i <;> norm_num [H4]
  · rw [show w _ _ = _ from rankOneWidth _ _ hΔ]
    norm_num [Fin.sum_univ_succ, Pi.single_apply]

/-- Each rotated coordinate has the same magnitude for a single value spike. -/
theorem spikePeak (hf : ∀ i j, |U i j| = 1 / √d) (j i : Fin d) (a : ℝ) :
    |(U *ᵥ (a • Pi.single j 1)) i| = |a| / √d := by
  rw [mulVec_smul, mulVec_single_one, Pi.smul_apply, smul_eq_mul, col_apply, abs_mul, hf, mul_one_div]

/-- Exact threshold at head dimension 128 under the single-spike hypothesis. -/
theorem spike128 : 46375 / √128 < (4100 : ℝ) := by
  rw [div_lt_iff₀ (by positivity), mul_comm, ← div_lt_iff₀ (by positivity), Real.lt_sqrt (by positivity)]
  norm_num

/-- Complete FP16 headroom certificate at head dimension 128 under the single-spike hypothesis. -/
theorem spike128Full : 46375 / √128 < (4100 : ℝ) ∧ (4100 : ℝ) < 65504 :=
  ⟨spike128, by norm_num⟩

/-- Exact `1/√d` entrywise suppression for a centered cross-moment row restricted to a shared spike axis `j`. -/
theorem crossPeak (hf : ∀ i j, |U i j| = 1 / √d) (j i : Fin d)
    (u : Cell) (k a : ℕ → ℝ) (μ : ℝ) :
    |∑ t ∈ u, (k t - μ) * (U *ᵥ (a t • Pi.single j 1)) i| =
      |∑ t ∈ u, (k t - μ) * a t| / √d := by
  simp only [mulVec_smul, mulVec_single_one, Pi.smul_apply, smul_eq_mul, col_apply, ← mul_assoc]
  rw [← sum_mul, abs_mul, hf, mul_one_div]

/-- General entrywise upper bound on any rotated cross-moment matrix under a flat orthogonal transform. -/
theorem crossBound (hf : ∀ i j, |U i j| = 1 / √d) (C : Matrix (Fin m) (Fin d) ℝ)
    (r : Fin m) (i : Fin d) :
    |(C * Uᵀ) r i| ≤ (∑ j : Fin d, |C r j|) / √d := by
  rw [Matrix.mul_apply, div_eq_mul_inv, sum_mul]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_)
  rw [Matrix.transpose_apply, abs_mul, hf i j, one_div]

/-- Counterexample showing non-shared one-sparse spikes can double the peak under `H4` instead of shrinking it. -/
theorem crossCounterexample :
    let k : Fin 4 → ℝ := ![1, -1, 1, -1]
    let C : RVec 4 := fun j => ∑ t : Fin 4, (k t - 0) * (k t • (Pi.single t 1 : RVec 4)) j
    (∀ j, |C j| = 1) ∧ |(H4 *ᵥ C) 0| = 2 := by
  intro k C
  have hC (j : Fin 4) : C j = 1 := by
    fin_cases j <;> norm_num [C, k, Fin.sum_univ_succ, Pi.single_apply]
  refine ⟨fun j => by rw [hC j]; norm_num, ?_⟩
  simp only [Matrix.mulVec, dotProduct, hC, mul_one]
  norm_num [H4, Fin.sum_univ_succ]

/-- Fold the inverse value transform into the output matrix for every score vector. -/
theorem offlineReadout (h : Uᵀ * U = 1) (W : Matrix (Fin m) (Fin d) ℝ)
    (x : RVec n) (v : Fin n → RVec d) :
    (W * Uᵀ) *ᵥ readout x (fun i => U *ᵥ v i) = W *ᵥ readout x v := by
  simp only [readout, mulVec_sum, mulVec_smul, mulVec_mulVec, Matrix.mul_assoc, h, Matrix.mul_one]

/-- Mixing one moving plane with a fixed axis fails for any matrix with this cross block. -/
theorem crossRoPE (A : Matrix (Fin 4) (Fin 4) ℝ) {a : ℝ} (ha : sin a ≠ 0)
    (h : A 0 2 ≠ 0 ∨ A 1 2 ≠ 0) : A * rotary4 a 0 ≠ rotary4 a 0 * A := by
  intro e
  have r := congrArg (fun M => M 0 2) e
  have s := congrArg (fun M => M 1 2) e
  norm_num [Matrix.mul_apply, rotary4, Fin.sum_univ_succ] at r s
  have t : sin a * (A 0 2 ^ 2 + A 1 2 ^ 2) = 0 := by
    linear_combination A 1 2 * r - A 0 2 * s
  have u := (mul_eq_zero.mp t).resolve_left ha
  rcases h with h | h <;> nlinarith [sq_pos_of_ne_zero h]

private def rot2 (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![cos θ, -sin θ; sin θ, cos θ]

private theorem rot2_sq (θ : ℝ) : rot2 θ * rot2 θ = (2 * cos θ) • rot2 θ - 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [rot2, Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply] <;>
    nlinarith [sin_sq_add_cos_sq θ]

private theorem rot2_mul_transpose (θ : ℝ) : rot2 θ * (rot2 θ)ᵀ = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [rot2, Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply] <;>
    nlinarith [sin_sq_add_cos_sq θ]

private theorem rot2_intertwine_zero {a b : ℝ} (hc : cos a ≠ cos b) (B : Matrix (Fin 2) (Fin 2) ℝ)
    (h : rot2 a * B = B * rot2 b) : B = 0 := by
  have h2 : rot2 a * (rot2 a * B) = B * (rot2 b * rot2 b) := by
    rw [h, ← Matrix.mul_assoc, h, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc, rot2_sq a, rot2_sq b, sub_mul, mul_sub, Matrix.one_mul, Matrix.mul_one,
    Matrix.smul_mul, Matrix.mul_smul, h] at h2
  have h3 : (2 * (cos a - cos b)) • (B * rot2 b) = 0 := by
    rw [show 2 * (cos a - cos b) = 2 * cos a - 2 * cos b by ring, sub_smul]
    exact sub_eq_zero.mpr (sub_left_inj.mp h2)
  have hne : (2 * (cos a - cos b) : ℝ) ≠ 0 := mul_ne_zero (by norm_num) (sub_ne_zero.mpr hc)
  have hbr : B * rot2 b = 0 := (smul_eq_zero.mp h3).resolve_left hne
  calc
    B = B * 1 := (Matrix.mul_one B).symm
    _ = B * (rot2 b * (rot2 b)ᵀ) := by rw [rot2_mul_transpose]
    _ = (B * rot2 b) * (rot2 b)ᵀ := (Matrix.mul_assoc _ _ _).symm
    _ = 0 := by rw [hbr, Matrix.zero_mul]

/-- General cross-block RoPE obstruction: whenever two rotary planes are nonresonant (`cos a ≠ cos b`),
any matrix with a nonzero cross-block entry fails to commute with `rotary4 a b`. -/
theorem crossRoPEGeneral (A : Matrix (Fin 4) (Fin 4) ℝ) {a b : ℝ} (hc : cos a ≠ cos b)
    (h : A 0 2 ≠ 0 ∨ A 0 3 ≠ 0 ∨ A 1 2 ≠ 0 ∨ A 1 3 ≠ 0 ∨
      A 2 0 ≠ 0 ∨ A 2 1 ≠ 0 ∨ A 3 0 ≠ 0 ∨ A 3 1 ≠ 0) :
    A * rotary4 a b ≠ rotary4 a b * A := by
  intro e
  let B : Matrix (Fin 2) (Fin 2) ℝ := !![A 0 2, A 0 3; A 1 2, A 1 3]
  let C : Matrix (Fin 2) (Fin 2) ℝ := !![A 2 0, A 2 1; A 3 0, A 3 1]
  have hB : rot2 a * B = B * rot2 b := by
    ext i j
    fin_cases i <;> fin_cases j
    · simpa [rot2, B, Matrix.mul_apply, rotary4, Fin.sum_univ_succ] using (congrArg (fun M => M 0 2) e).symm
    · simpa [rot2, B, Matrix.mul_apply, rotary4, Fin.sum_univ_succ] using (congrArg (fun M => M 0 3) e).symm
    · simpa [rot2, B, Matrix.mul_apply, rotary4, Fin.sum_univ_succ] using (congrArg (fun M => M 1 2) e).symm
    · simpa [rot2, B, Matrix.mul_apply, rotary4, Fin.sum_univ_succ] using (congrArg (fun M => M 1 3) e).symm
  have hC : rot2 b * C = C * rot2 a := by
    ext i j
    fin_cases i <;> fin_cases j
    · simpa [rot2, C, Matrix.mul_apply, rotary4, Fin.sum_univ_succ] using (congrArg (fun M => M 2 0) e).symm
    · simpa [rot2, C, Matrix.mul_apply, rotary4, Fin.sum_univ_succ] using (congrArg (fun M => M 2 1) e).symm
    · simpa [rot2, C, Matrix.mul_apply, rotary4, Fin.sum_univ_succ] using (congrArg (fun M => M 3 0) e).symm
    · simpa [rot2, C, Matrix.mul_apply, rotary4, Fin.sum_univ_succ] using (congrArg (fun M => M 3 1) e).symm
  have hB0 : B = 0 := rot2_intertwine_zero hc B hB
  have hC0 : C = 0 := rot2_intertwine_zero hc.symm C hC
  rcases h with h | h | h | h | h | h | h | h
  · exact h (by simpa [B] using congrArg (fun M => M 0 0) hB0)
  · exact h (by simpa [B] using congrArg (fun M => M 0 1) hB0)
  · exact h (by simpa [B] using congrArg (fun M => M 1 0) hB0)
  · exact h (by simpa [B] using congrArg (fun M => M 1 1) hB0)
  · exact h (by simpa [C] using congrArg (fun M => M 0 0) hC0)
  · exact h (by simpa [C] using congrArg (fun M => M 0 1) hC0)
  · exact h (by simpa [C] using congrArg (fun M => M 1 0) hC0)
  · exact h (by simpa [C] using congrArg (fun M => M 1 1) hC0)

/-- Raw and transformed peak absolute values, attained over the coordinate set. -/
theorem spikeMax (hf : ∀ i j, |U i j| = 1 / √d) (j : Fin d) (a : ℝ) :
    let s : Finset (Fin d) := univ
    let h : s.Nonempty := ⟨j, mem_univ _⟩
    let v : RVec d := a • Pi.single j 1
    s.sup' h (fun i => |v i|) = |a| ∧ s.sup' h (fun i => |(U *ᵥ v) i|) = |a| / √d := by
  intro s h v
  constructor
  · apply le_antisymm
    · refine sup'_le h _ fun i _ => ?_
      by_cases e : i = j <;> simp [v, e]
    · exact le_trans (by simp [v]) (le_sup' (fun i => |v i|) (show j ∈ s from mem_univ _))
  · obtain ⟨i,_,e⟩ := exists_mem_eq_sup' h (fun i => |(U *ᵥ v) i|)
    exact e.trans (spikePeak hf j i a)

/-- Compact tree with levels below L removed. Only complete pages enter this tree. -/
def crossSlots (T P L : ℕ) := slots (Nat.log 2 (T/P) + 1 - L) (T/P/2^L)

/-- Per-bank FP32 summaries, retained cross moments, and M additional FP32 key/value pairs. -/
def tailStateBytes (T P L M d crossBytes : ℕ) :=
  crossSlots T P 0 * (4 * (5*d + 2)) + crossSlots T P L * (d*d) * crossBytes + 8*M*d

/-- Dense FP32 agrees exactly with the original node ledger. -/
theorem baseState (T d : ℕ) :
    tailStateBytes T 16 0 0 d 4 = slots (depth T) (T/16) * nodeBytes d := by
  simp [tailStateBytes, crossSlots, depth, nodeBytes]
  ring

/-- Halving entry size saves exactly the remaining cross payload. -/
theorem halfState (T P L M d : ℕ) :
    tailStateBytes T P L M d 4 = tailStateBytes T P L M d 2 + crossSlots T P L * (d*d) * 2 := by
  unfold tailStateBytes
  ring

/-- Thresholding saves at least a power of two in cross slots, including ragged trees. -/
theorem threshold (T P L : ℕ) : 2^L * crossSlots T P L ≤ crossSlots T P 0 := by
  have aux (l n k : ℕ) : 2^k * slots (l-k) (n/2^k) ≤ slots l n := by
    induction k generalizing l n with
    | zero => simp
    | succ k ih =>
      cases l with
      | zero => simp [slots]
      | succ l =>
        have a := ih l (n/2)
        rw [Nat.succ_sub_succ_eq_sub, pow_succ', ← Nat.div_div_eq_div_mul, mul_assoc, slots]
        have b := slots_le l (n/2)
        omega
  simpa [crossSlots] using aux (Nat.log 2 (T/P) + 1) (T/P) L

/-- On a perfect tree the exact power-of-two law counts one extra slot on each side. -/
theorem perfect (L n : ℕ) :
    2^L * (crossSlots (2^(L+n)) 1 L + 1) = crossSlots (2^(L+n)) 1 0 + 1 := by
  have aux (k : ℕ) : slots (k+1) (2^k) + 1 = 2^(k+1) := by
    induction k with
    | zero => decide
    | succ k ih =>
      rw [slots, pow_succ (2:ℕ) k, Nat.mul_div_cancel _ (by decide : 0 < 2), pow_succ]
      rw [pow_succ] at ih
      omega
  simp only [crossSlots, Nat.div_one, Nat.log_pow (by decide : 1 < 2), pow_zero, Nat.sub_zero]
  rw [show L+n+1-L = n+1 by omega, show 2^(L+n)/2^L = 2^n by
    rw [pow_add, Nat.mul_div_cancel_left _ (by positivity)], aux, aux, ← pow_add, add_assoc]

/-- Fixed per-query register scan added to the inherited prefill work. -/
theorem tailWork {H : HubSpec} (c : Certified H) (B b k : ℕ) (hb : 1 ≤ b) (M : ℕ → ℕ)
    (hm : (fun t => (M t : ℝ)) =o[atTop] (fun t => (t : ℝ))) :
    (fun t => (nt H : ℝ) * (totalUnits t B b k + (M t : ℝ) * t)) =o[atTop]
      (fun t => (t : ℝ)^2) := by
  simp only [mul_add, sq]
  exact (c.2.2.2 B b k hb).add
    ((hm.mul_isBigO (isBigO_refl (fun t : ℕ => (t : ℝ)) atTop)).const_mul_left _)

/-- Replacement charge per batch, preserving the inherited arithmetic and adding one
unit per outlier per query per read. The byte component counts resident tree and register state. -/
def tailDebit (H : HubSpec) (p : DeploymentPolicy) (B b L M c : ℕ) :=
  ((debit H p B b).1 + p.batchSize * nt H * p.groupPrice * (M*p.seqLen),
   p.batchSize * H.banks * tailStateBytes p.seqLen 16 L M H.d c)

/-- Architecture-indexed transport, row certificates, change of basis, work, and storage. -/
def TailTightened (H : HubSpec) : Prop :=
  Transport H ∧
  (∀ {t l : ℕ} {C : Cells} {A : Cell}, 0 < t → ∀ (c : Cover C (range t) l) (h : A ⊆ range t)
    (q z : Vec H.d) (k : ℕ → Vec H.d) (w : ℕ → ℝ), RowLaw (peeledRow c h q z k w)) ∧
  (∀ V : Matrix (Fin H.d) (Fin H.d) ℝ, Vᵀ * V = 1 →
    (∀ q k : RVec H.d, dot (V *ᵥ q) (V *ᵥ k) = dot q k) ∧
    ∀ t (W : Matrix (Fin H.vocab) (Fin H.d) ℝ) (x : RVec t) (v : Fin t → RVec H.d),
      (W * Vᵀ) *ᵥ readout x (fun i => V *ᵥ v i) = W *ᵥ readout x v) ∧
  (∀ B b k : ℕ, 1 ≤ b → ∀ M : ℕ → ℕ,
    (fun t => (M t : ℝ)) =o[atTop] (fun t => (t : ℝ)) →
    (fun t => (nt H : ℝ) * (totalUnits t B b k + (M t : ℝ) * t)) =o[atTop]
      (fun t => (t : ℝ)^2)) ∧
  (∀ p B b L M, (tailDebit H p B b L M 4).2 = (tailDebit H p B b L M 2).2 +
    p.batchSize * H.banks * (crossSlots p.seqLen 16 L * (H.d*H.d) * 2)) ∧
  ∀ p B b, tailDebit H p B b 0 0 4 = debit H p B b

/-- Inherit the executable witness and all original bridge obligations for every family member. -/
theorem sevenTailBridge : ∀ H ∈ family, Certified H ∧ Nonempty (HubModel H) ∧ TailTightened H := by
  intro H h
  obtain ⟨c,a⟩ := sevenBridge H h
  refine ⟨c,a,c.1,fun ht _ _ _ _ _ _ => rowLaw ht _,
    fun V hv => ⟨orthogonalDot hv, fun _ => offlineReadout hv⟩,tailWork c,?_,?_⟩
  · intro p B b L M
    simp only [tailDebit, halfState, mul_add]
  · intro p B b
    simp [tailDebit, baseState, debit, byteCount]
    ring

/-- One sequence of length 4096, P=16, L=2, 16 FP32 pairs, FP16 cross payload,
using the original hidden-width convention across all banks. -/
theorem sevenBytes :
    family.map (fun H => H.banks * tailStateBytes 4096 16 2 16 H.d 2) =
      [1661632464,13528874944,5116587840,19430703040,26845773792,20293312416,20293312416] := by
  decide

end
end Chord.V80.BridgeTailTightening
