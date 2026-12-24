-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.UniversalHubCalibrationV80

/-!
# Module 71 — Anisotropic outliers and the calibration decision

#444 scope. Exact real arithmetic. Mean rank decides a specified beam with its tie rule.
The residual test is sufficient. An inversion does not prove that fitting is the only repair.
Plane inflation concerns the independent radius branch of U67. No claim about frequency
prevalence follows. Bernstein uses a population variance cap and finite iid draws.
Anchor rates require second moments, subspace rates require perturbation evidence.
Row fees need certified tail ratios and source increments. Canonical examples are synthetic.
No checkpoint fidelity, floating point, kernel performance or sample adequacy is presumed.
-/

namespace Chord.V80.AnisotropicOutlierEnvelope
noncomputable section

open Finset Real ParetoHub ExecutableHub AdaptiveRetrieval DenseAttentionBridge
open AttentionAccuracyAndScalingLaw
open WideCellVarianceCert RoPEEnvelopeAndTiltCert HorizonParity
open RoPEPhaseInvariantRetrieval RetrievalBudgetAndTailCert UniversalHubCalibration
open Chord.V73.UnifiedRep Chord.V73.GroupedPaged.Subquadratic

variable {d r p n : ℕ} {u v : Cell} {H : HubSpec}

/-! ## 1. Exact projected support and independent maxima -/

section Geometry
variable {A : E66 d → E66 r} {B : E66 d → E66 d}

theorem anchorElim71 (q c k : E66 d) :
    inner ℝ q k = inner ℝ q c + inner ℝ q (k - c) := by
  rw [inner_sub_right]
  ring

private theorem splitSq (h : split66 A B) (x : E66 d) :
    ‖x‖ ^ 2 = ‖A x‖ ^ 2 + ‖B x‖ ^ 2 := by
  simpa only [real_inner_self_eq_norm_sq] using h x x

private theorem contract (h : split66 A B) (x y : E66 d) :
    ‖B x - B y‖ ≤ ‖x - y‖ := by
  apply le_of_sq_le_sq _ (norm_nonneg _)
  rw [norm_sub_sq_real, norm_sub_sq_real, splitSq h x, splitSq h y, h x y]
  linarith [norm_sub_sq_real (A x) (A y), sq_nonneg ‖A x - A y‖]

theorem unanchoredInflation71 (h : split66 A B) (k c : E66 d) :
    ‖B k‖ ≤ ‖B (k - c)‖ + ‖B c‖ := by
  have e : B k - B (k - c) = B c := by
    apply sub_eq_zero.mp
    apply norm_eq_zero.mp
    apply sq_eq_zero_iff.mp
    have w := sq_nonneg ‖A k - A (k - c) - A c‖
    have z := sq_nonneg ‖B k - B (k - c) - B c‖
    have t := norm_sub_sq_real (k - (k - c)) c
    rw [show k - (k - c) - c = 0 by abel, norm_zero, norm_sub_sq_real,
      inner_sub_left, splitSq h k, splitSq h (k - c), splitSq h c,
      h k (k - c), h k c, h (k - c) c] at t
    rw [norm_sub_sq_real, norm_sub_sq_real, inner_sub_left] at w z ⊢
    linarith
  rw [← e, add_comm]
  exact norm_le_norm_sub_add _ _

theorem alignedCollapse71 (h : split66 A B) (x o : E66 d) (ho : B o = 0)
    {R : ℝ} (hr : ‖x - o‖ ≤ R) : ‖B x‖ ≤ R := by
  simpa [ho] using (contract h x o).trans hr

theorem tailSpectralBound71 (h : split66 A B) (x : E66 d) (s : Finset (Fin d))
    (ha : ‖A x‖ ^ 2 = ∑ j ∈ s, x j ^ 2) :
    ‖B x‖ ^ 2 = ∑ j ∈ sᶜ, x j ^ 2 := by
  have e := splitSq h x
  rw [ha, EuclideanSpace.norm_sq_eq] at e
  simp only [Real.norm_eq_abs, sq_abs] at e
  exact add_left_cancel (e.symm.trans (sum_add_sum_compl s _).symm)

theorem cellTail71 (h : split66 A B) (x : ℕ → E66 d) (s : Finset (Fin d))
    (σ : Fin d → ℝ) (ha : ∀ i ∈ u, ‖A (x i)‖ ^ 2 = ∑ j ∈ s, x i j ^ 2)
    (hv : ∀ j ∈ sᶜ, meanLogit (fun i => x i j ^ 2) u ≤ σ j ^ 2) :
    meanLogit (fun i => ‖B (x i)‖ ^ 2) u ≤ ∑ j ∈ sᶜ, σ j ^ 2 := by
  unfold meanLogit
  rw [sum_congr rfl (fun i hi => tailSpectralBound71 h _ s (ha i hi)), sum_comm, sum_div]
  exact sum_le_sum hv

/-- Exact projected maximum with one common perpendicular ball. -/
def env71 (A : E66 d → E66 r) (B : E66 d → E66 d) (q c : E66 d)
    (k : ℕ → E66 d) (hu : u.Nonempty) :=
  u.sup' hu (fun i => inner ℝ q c + inner ℝ (A q) (A (k i - c))) +
    ‖B q‖ * rad66 (fun i => B (k i - c)) hu

/-- On a constant cell the entire uncentered ball charge disappears.
The actual excess also accounts for the signed residual score. -/
theorem constantAnchor71 (h : split66 A B) (q c : E66 d) (hu : u.Nonempty) :
    let U := fun z => env71 A B q z (fun _ => c) hu
    U c = inner ℝ q c ∧
    U 0 - U c = ‖B q‖ * ‖B c‖ - inner ℝ (B q) (B c) := by
  have hz := splitSq h 0
  rw [norm_zero] at hz
  have ha : A 0 = 0 := norm_eq_zero.mp (by nlinarith [sq_nonneg ‖B 0‖])
  have hb : B 0 = 0 := norm_eq_zero.mp (by nlinarith [sq_nonneg ‖A 0‖])
  simp [env71, rad66, sup'_const, ha, hb]
  linarith [h q c]

theorem unalignedBlowup71 (h : split66 A B) (q o : E66 d) (ho : B o = o)
    (orth : inner ℝ q o = 0) {R : ℝ} (hn : 0 ≤ R) (hr : R < ‖o‖)
    (hq : 0 < ‖B q‖) (hu : u.Nonempty) :
    let U := fun c => env71 A B q c (fun _ => o) hu
    U o + ‖B q‖ * R < U 0 ∧ U 0 - (U o + ‖B q‖ * R) = ‖B q‖ * (‖o‖ - R) := by
  intro U
  have a := splitSq h o
  rw [ho] at a
  have az : A o = 0 := norm_eq_zero.mp (sq_eq_zero_iff.mp (by linarith))
  have b := h q o
  rw [az, inner_zero_right, zero_add, orth] at b
  have e := (constantAnchor71 h q o hu).2
  rw [← b, ho, sub_zero] at e
  have strict := mul_lt_mul_of_pos_left hr hq
  change U 0 - U o = _ at e
  have lower : U o ≤ U o + ‖B q‖ * R := le_add_of_nonneg_right (mul_nonneg hq.le hn)
  constructor <;> linarith [lower]

end Geometry

/-- Rank-one projection along a unit vector. -/
def along71 (q x : E66 d) := inner ℝ q x • q

private theorem alongSplit {q : E66 d} (hq : ‖q‖ = 1) :
    split66 (along71 q) (fun x => x - along71 q x) := by
  intro x y
  rw [inner_sub_left, inner_sub_right, inner_sub_right]
  simp only [along71, real_inner_smul_left, real_inner_smul_right,
    real_inner_self_eq_norm_sq, hq, real_inner_comm x q]
  ring

private theorem axes71 (hd : 2 ≤ d) :
    ∃ f : E66 d, ‖f‖ = 1 ∧ inner ℝ (PiLp.single 2 (⟨0,by omega⟩ : Fin d) (1 : ℝ)) f = 0 := by
  refine ⟨PiLp.single 2 ⟨1,by omega⟩ (1 : ℝ), by simp, ?_⟩
  simp [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, PiLp.single_apply, Fin.ext_iff]
  apply sum_eq_zero
  intro i _
  split <;> simp_all [Fin.ext_iff]

/-- The comparison uses a unit axis e and a perpendicular unit vector.
Both candidate scores use the same shift and the same lifted query. -/
def InversionAt71 (e : E66 d) (hu : u.Nonempty) (hv : v.Nonempty) : Prop :=
    ∃ (A B : E66 d → E66 d) (q k z μ : E66 d),
      split66 A B ∧
      (∀ w ∈ ({q,k,z} : Set (E66 d)), 0 < ‖A w‖ ∧ 0 < ‖B w‖) ∧
      inner ℝ q z < inner ℝ q k ∧
      env71 A B q 0 (fun _ => k) hu < env71 A B q 0 (fun _ => z) hv ∧
      env71 A B q μ (fun _ => z) hv < env71 A B q μ (fun _ => k) hu ∧
      ∃ f : E66 d, ‖e‖ = 1 ∧ ‖f‖ = 1 ∧ inner ℝ e f = 0 ∧
        q = e + f ∧ A = along71 e ∧ B = (fun y => y - A y) ∧ A q = e ∧ B q = f ∧
        k = q ∧ z = e + μ ∧ μ = (-2 : ℝ) • f ∧ inner ℝ q k = 2 ∧ inner ℝ q z = -1

/-- The same residual shift is used on both cells. -/
theorem anchorInversionWitness71 (hd : 2 ≤ d) (hu : u.Nonempty) (hv : v.Nonempty) :
    InversionAt71 (PiLp.single 2 ⟨0,by omega⟩ (1 : ℝ) : E66 d) hu hv := by
  let e : E66 d := PiLp.single 2 ⟨0,by omega⟩ (1 : ℝ)
  have he : ‖e‖ = 1 := by simp [e]
  obtain ⟨f,hf,h⟩ := axes71 hd
  change inner ℝ e f = 0 at h
  let A := along71 e
  let B := fun y => y - A y
  let w := fun t : ℝ => e + t • f
  have aw (t) : A (w t) = e := by simp [A, along71, w, inner_add_right, real_inner_smul_right, h, he]
  have bw (t) : B (w t) = t • f := by simp [B, aw, w]
  have score (t) : inner ℝ (w 1) (w t) = 1 + t := by
    simp [w, inner_add_right, inner_add_left, real_inner_smul_right, h,
      show inner ℝ f e = 0 by rw [real_inner_comm, h], he, hf]
  let μ := (-2 : ℝ) • f
  have tr (t) : w t - μ = w (t - -2) := by simp only [μ,w, sub_smul]; abel
  refine ⟨A,B,w 1,w 1,w (-2),μ,alongSplit he,?_,by rw [score, score]; norm_num,?_,?_,?_⟩
  · simp only [Set.mem_insert_iff, Set.mem_singleton_iff]
    rintro y (rfl | rfl | rfl) <;> norm_num [aw,bw,norm_smul,he,hf]
  · norm_num [env71, rad66, sup'_const, aw,bw,norm_smul,hf]
  · norm_num [env71, rad66, sup'_const, tr,aw,bw,norm_smul,hf]
  · exact ⟨f,he,hf,h,by simp [w,e],rfl,rfl,aw 1,by rw [bw, one_smul],
      rfl,rfl,rfl,by rw [score]; norm_num,by rw [score]; norm_num⟩

theorem planeInflation71 (a ρ : Fin p → ℝ) {R : ℝ} (hr : 0 ≤ R)
    (h : ∀ j, ρ j ∈ Set.Icc 0 R) :
    (∑ j, a j * ρ j) ≤ √(∑ j, a j ^ 2) * √(∑ j, ρ j ^ 2) ∧
    √(∑ j, ρ j ^ 2) ≤ √(p : ℝ) * R := by
  refine ⟨Real.sum_mul_le_sqrt_mul_sqrt _ _ _, ?_⟩
  have b := sum_le_sum (s := univ) fun j _ => pow_le_pow_left₀ (h j).1 (h j).2 2
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at b
  simpa only [Real.sqrt_mul (Nat.cast_nonneg p), Real.sqrt_sq hr] using sqrt_le_sqrt b

theorem planeL171 (a : Fin p → ℝ) :
    √(∑ j, a j ^ 2) ≤ ∑ j, |a j| ∧ (∑ j, |a j|) ≤ √(p : ℝ) * √(∑ j, a j ^ 2) := by
  constructor
  · refine sqrt_le_iff.mpr ⟨by positivity, ?_⟩
    simpa using sum_sq_le_sq_sum_of_nonneg (s := univ) (fun j _ => abs_nonneg (a j))
  · simpa using Real.sum_mul_le_sqrt_mul_sqrt univ (fun _ => 1) (fun j => |a j|)

theorem planeInflationSharp71 (p : ℕ) (c R : ℝ) (hc : 0 ≤ c) :
    (∑ _ : Fin p, c * R) = √(p : ℝ) * √(∑ _ : Fin p, c ^ 2) * R := by
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul,
    Real.sqrt_mul (Nat.cast_nonneg p), Real.sqrt_sq hc, ← mul_assoc, Real.mul_self_sqrt (Nat.cast_nonneg p)]

theorem plane64Witness71 : √(64 : ℝ) = 8 ∧
    (∑ _ : Fin 64, (1 : ℝ)) = 8 * √(∑ _ : Fin 64, (1 : ℝ) ^ 2) := by
  have e : √(64 : ℝ) = 8 := by rw [Real.sqrt_eq_iff_mul_self_eq_of_pos] <;> norm_num
  norm_num [e]

theorem planeWin71 {R r : ℝ} (h : r < R) :
    let a : Fin 2 → ℝ := ![0,1]
    let ρ : Fin 2 → ℝ := ![R,r]
    (∑ j, a j * ρ j) = r ∧ r < √(∑ j, a j ^ 2) * R := by
  simp [Fin.sum_univ_two, h]

private theorem planeSq (q : E66 (p+p)) : ∑ j, n2 (plane q j) ^ 2 = ‖q‖ ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_add, ← sum_add_distrib]
  simp only [n2_sq, plane, Real.norm_eq_abs, sq_abs]

theorem planeCell71 (k : ℕ → E66 (p+p)) (hu : u.Nonempty) (q : E66 (p+p)) :
    let ρ := pairNormOn k u hu
    rad66 k hu ≤ √(∑ j, ρ j ^ 2) ∧
    (∑ j, ρ j * n2 (plane q j)) ≤ ‖q‖ * (√(p : ℝ) * rad66 k hu) := by
  intro ρ
  have hj (i) (hi : i ∈ u) (j : Fin p) : n2 (plane (k i) j) ≤ ρ j :=
    le_sup' (fun t => n2 (plane (k t) j)) hi
  constructor
  · apply sup'_le
    intro i hi
    rw [← Real.sqrt_sq (norm_nonneg (k i)), ← planeSq]
    exact sqrt_le_sqrt (sum_le_sum fun j _ => pow_le_pow_left₀ (n2_nonneg _) (hj i hi j) 2)
  · obtain ⟨i, hi⟩ := (show u.Nonempty from hu)
    have hr := (norm_nonneg _).trans (le_sup' (fun t => ‖k t‖) hi)
    have b (j : Fin p) : ρ j ∈ Set.Icc 0 (rad66 k hu) := by
      refine ⟨pairNormOn_nonneg .., sup'_le hu _ fun t ht => ?_⟩
      refine le_trans ?_ (le_sup' (fun l => ‖k l‖) ht)
      apply le_of_sq_le_sq _ (norm_nonneg _)
      rw [← planeSq]
      exact single_le_sum (f := fun l => n2 (plane (k t) l) ^ 2) (fun _ _ => sq_nonneg _) (mem_univ j)
    simp_rw [mul_comm (ρ _)]
    exact (pairedCS67 q ρ).trans (mul_le_mul_of_nonneg_left
      (planeInflation71 (fun _ => 0) ρ hr b).2 (norm_nonneg _))

theorem planeAxes71 (hp : 0 < p) {R : ℝ} (hr : 0 < R) :
    ∃ (k : ℕ → E66 (p+p)) (q : E66 (p+p)) (hu : (range p).Nonempty),
      (∀ i ∈ range p, ‖k i‖ = R ∧ inner ℝ q (k i) = R) ∧
      (∀ j, pairNormOn k (range p) hu j = R) ∧ ‖q‖ = √(p : ℝ) ∧
      (∑ j, pairNormOn k (range p) hu j * n2 (plane q j)) = √(p : ℝ) * ‖q‖ * R := by
  let k (i : ℕ) : E66 (p+p) := if h : i < p then PiLp.single 2 (Fin.castAdd p ⟨i,h⟩) R else 0
  let q : E66 (p+p) := WithLp.toLp 2 (fun i => if i.val < p then 1 else 0)
  have hu := nonempty_range_iff.mpr hp.ne'
  have hq (j : Fin p) : n2 (plane q j) = 1 := by simp [plane, n2, q]
  have e (i) (hi : i < p) (j : Fin p) :
      n2 (plane (k i) j) = if j.val = i then R else 0 := by
    have ne : j.val + p ≠ i := by omega
    by_cases he : j.val = i <;>
      simp [k, hi, plane, n2, PiLp.single_apply, Fin.ext_iff, ne, he, hp.ne', Real.sqrt_sq hr.le]
  have mx (j : Fin p) : pairNormOn k (range p) hu j = R := by
    change (range p).sup' hu (fun i => n2 (plane (k i) j)) = R
    apply le_antisymm
    · apply sup'_le
      intro i hi
      rw [e i (mem_range.mp hi)]
      split <;> linarith
    · exact (show R ≤ n2 (plane (k j.val) j) by simp [e _ j.isLt]).trans
        (le_sup' (fun t => n2 (plane (k t) j)) (mem_range.mpr j.isLt))
  refine ⟨k, q, hu, ?_, mx, ?_, ?_⟩
  · intro i hi
    have ht := mem_range.mp hi
    simp [k, ht, hr.le, q, EuclideanSpace.inner_eq_star_dotProduct, dotProduct, PiLp.single_apply]
    rw [sum_eq_single (Fin.castAdd p (⟨i,ht⟩ : Fin p))]
    · simp [ht]
    · intro j _ hj
      simp
      exact fun _ e => (hj e).elim
    · simp
  · rw [← Real.sqrt_sq (norm_nonneg q), ← planeSq]
    simp [hq]
  · rw [← Real.sqrt_sq (norm_nonneg q), ← planeSq]
    simp [mx, hq]

theorem zeroCenter71 (s : Cuts67) (ω : Fin p → ℝ) (pos : ℕ → ℝ)
    (k : ℕ → E66 (p+p)) (t : ℝ) (q : E66 (p+p)) (hu : u.Nonempty) :
    U67 s ω pos k t 0 q hu = ∑ j, pairNormOn k u hu j * n2 (plane q j) := by
  refine sum_congr rfl fun j _ => ?_
  have e : plane (0 : E66 (p+p)) j = (0,0) := rfl
  have z : n2 (0,0) = 0 := by simp [n2]
  simp [localBound, e, z, dot2, min_eq_right (pairNormOn_nonneg k u hu j)]

theorem sharpU67Cell71 (s : Cuts67) (ω : Fin p → ℝ) (hp : 0 < p)
    {R : ℝ} (hr : 0 < R) :
    ∃ (k : ℕ → E66 (p+p)) (q : E66 (p+p)) (hu : (range p).Nonempty),
      rad66 k hu = R ∧ (∀ i ∈ range p, inner ℝ q (k i) = R) ∧
      U67 s ω 0 k 0 0 q hu = √(p : ℝ) * ‖q‖ * R ∧
      U67 s ω 0 k 0 0 q hu = p * R := by
  obtain ⟨k,q,hu,h,hρ,hq,e⟩ := planeAxes71 hp hr
  refine ⟨k,q,hu,?_,fun i hi => (h i hi).2,?_,?_⟩
  · rw [rad66, show (range p).sup' hu (fun i => ‖k i‖) = R from by
        obtain ⟨i,hi,he⟩ := exists_mem_eq_sup' hu (fun t => ‖k t‖)
        exact he.trans (h i hi).1]
  · rw [zeroCenter71, e]
  · rw [zeroCenter71, e, hq, Real.mul_self_sqrt (by positivity)]

/-! ## 2. Beam rank, dilution and rescue -/

theorem meanKey71 (q : E66 d) (k : ℕ → E66 d) (u : Cell) :
    meanLogit (fun i => inner ℝ q (k i)) u =
      inner ℝ q ((u.card : ℝ)⁻¹ • ∑ i ∈ u, k i) := by
  rw [real_inner_smul_right, inner_sum, meanLogit, div_eq_inv_mul]

theorem meanDilution71 (x : ℕ → ℝ) {i : ℕ} (hi : i ∈ u) {b : ℝ}
    (bg : ∑ j ∈ u.erase i, x j = (u.card - (1 : ℝ)) * b) :
    meanLogit x u - b = (x i - b) / u.card := by
  have hn : 0 < (u.card : ℝ) := by exact_mod_cast card_pos.mpr ⟨i,hi⟩
  rw [meanLogit, ← sum_erase_add _ _ hi, bg]
  field_simp
  ring

theorem barXFailureNecessity71 (x : ℕ → ℝ) {i : ℕ} (hi : i ∈ u) {b : ℝ}
    (bg : ∑ j ∈ u.erase i, x j = (u.card - (1 : ℝ)) * b)
    (idn : Cell → ℕ) (s : Stage) (top : Top (meanLogit x) idn s)
    {D : Cells} (sub : D ⊆ s.frontier) (cap : s.cap ≤ D.card)
    (drift : ∀ y ∈ D, b + (x i - b) / u.card < meanLogit x y) : u ∉ s.selected := by
  apply beam66 idn top sub cap
  intro y hy
  linarith [meanDilution71 x hi bg, drift y hy]

section Rescue
variable {A : E66 d → E66 r} {B : E66 d → E66 d}

theorem projectedError71 (h : split66 A B) (q c : E66 d) (k : ℕ → E66 d)
    (hu : u.Nonempty) {i : ℕ} (hi : i ∈ u) :
    |inner ℝ q (k i) - (inner ℝ q c + inner ℝ (A q) (A (k i - c)))| ≤
      ‖B q‖ * rad66 (fun t => B (k t - c)) hu := by
  rw [anchorElim71 q c (k i), h q (k i - c), add_sub_add_left_eq_sub, add_sub_cancel_left]
  exact (abs_real_inner_le_norm ..).trans (mul_le_mul_of_nonneg_left
    (le_sup' (fun t => ‖B (k t - c)‖) hi) (norm_nonneg _))

theorem envSound71 (h : split66 A B) (q c : E66 d) (k : ℕ → E66 d)
    (hu : u.Nonempty) {i : ℕ} (hi : i ∈ u) : inner ℝ q (k i) ≤ env71 A B q c k hu := by
  unfold env71
  have a := (abs_le.mp (projectedError71 h q c k hu hi)).2
  have b := le_sup' (fun j => inner ℝ q c + inner ℝ (A q) (A (k j - c))) hi
  linarith

/-- Only the distractor needs the factor-two test. The needle uses soundness alone. -/
theorem calibratedRescueThreshold71 (h : split66 A B) (q c : E66 d) (k : ℕ → E66 d)
    (hu : u.Nonempty) (hv : v.Nonempty) {i : ℕ} (hi : i ∈ u) {m : ℝ}
    (cap : ∀ j ∈ v, inner ℝ q (k j) ≤ m)
    (gap : ‖B q‖ * rad66 (fun t => B (k t - c)) hv < (inner ℝ q (k i) - m) / 2) :
    env71 A B q c k hv < inner ℝ q (k i) ∧ inner ℝ q (k i) ≤ env71 A B q c k hu := by
  refine ⟨?_, envSound71 h q c k hu hi⟩
  unfold env71
  obtain ⟨j,hj,e⟩ := exists_mem_eq_sup' hv (fun t => inner ℝ q c + inner ℝ (A q) (A (k t - c)))
  rw [e]
  linarith [(abs_le.mp (projectedError71 h q c k hv hj)).1, cap j hj]

end Rescue

/-! ## 3. Separation and finite-law concentration -/

/-- Union log factor for a family of size N. -/
def logCount71 (N : ℕ) (δ : ℝ) := log (2 * N / δ)

/-- Two-sided Hoeffding radius for sensitivities in the unit interval. -/
def radius71 (N n : ℕ) (δ : ℝ) := √(logCount71 N δ / (2 * n))

theorem ucbSampleIff71 (N : ℕ) {δ g : ℝ} (hn : 0 < n) (hg : 0 < g) :
    2 * radius71 N n δ < g ↔ 2 * logCount71 N δ / g ^ 2 < n := by
  have h : 0 < (n : ℝ) := by exact_mod_cast hn
  rw [radius71, ← lt_div_iff₀' (by norm_num : (0 : ℝ) < 2), Real.sqrt_lt' (by positivity),
    div_lt_iff₀ (by positivity), div_lt_iff₀ (by positivity)]
  constructor <;> intro he <;> linarith

theorem ucbFlatnessWitness71 {x y r : ℝ} (hr : 0 ≤ r) :
    y - x ≤ 2 * r ↔ ∃ a b : ℝ, |a - x| ≤ r ∧ |b - y| ≤ r ∧ b + r ≤ a + r := by
  constructor
  · intro h
    exact ⟨x+r,y-r,by rw [abs_le]; constructor <;> linarith,
      by rw [abs_le]; constructor <;> linarith, by linarith⟩
  · rintro ⟨a,b,h,k,e⟩
    linarith [abs_le.mp h, abs_le.mp k]

/-- Real-valued sample threshold at half-gap. -/
def bernCount71 (L g v : ℝ) := 2 * (v + g/6) * L / (g/2)^2

theorem bernsteinSampleRatio71 {L g v : ℝ} (hl : 0 < L) (hg : 0 < g) (hv : v + g/6 < 1/4) :
    bernCount71 L g v = 4 * (v + g/6) * (2*L/g^2) ∧ bernCount71 L g v < 2*L/g^2 := by
  have e : bernCount71 L g v = 4 * (v + g/6) * (2*L/g^2) := by
    unfold bernCount71
    field_simp
    ring
  rw [e]
  exact ⟨rfl, mul_lt_of_lt_one_left (by positivity) (by linarith)⟩

theorem bernsteinSpeedup71 {L g v : ℝ} (hl : 0 < L) (hg : 0 < g) :
    bernCount71 L g v < 2*L/g^2 ↔ v + g/6 < 1/4 := by
  unfold bernCount71
  field_simp
  constructor <;> intro h <;> linarith

theorem phi68_zero : phi68 0 = 1/2 := by
  change (if (0 : ℝ) = 0 then 1/2 else _) = _
  rw [ite_eq_left rfl]

private theorem phiBound {t : ℝ} (ht : 0 < t) : phi68 t * (1 - t/3) ≤ 1/2 := by
  let f (x : ℝ) := (6 + 4*x + x^2) * exp (-x) - (6 - 2*x)
  let g (x : ℝ) := 2 - (2 + 2*x + x^2) * exp (-x)
  have df (x : ℝ) : HasDerivAt f (g x) x := by
    have z := hasDerivAt_id' x
    convert ((((z.const_mul 4).const_add 6).fun_add (z.pow 2)).fun_mul
      z.neg.exp).fun_sub ((z.const_mul 2).const_sub 6) using 1
    dsimp [g]
    ring
  obtain ⟨x,hx,he⟩ := exists_hasDerivAt_eq_slope f g ht
    (fun y _ => (df y).continuousAt.continuousWithinAt) fun y _ => df y
  have b := mul_le_mul_of_nonneg_right (phi68_mono hx.1.le) (sq_nonneg x)
  rw [phi68_zero] at b
  have h : 0 ≤ g x := by
    rw [show g x = 2 - (2 + 2*x + x^2) * exp (-x) from rfl, sub_nonneg, exp_neg,
      ← div_eq_mul_inv, div_le_iff₀ (exp_pos _)]
    linarith [phi68_exact x]
  rw [he, sub_zero, le_div_iff₀ ht] at h
  have e : (6 - 2*t) * exp t ≤ 6 + 4*t + t^2 := by
    simp [f, exp_neg, ← div_eq_mul_inv] at h
    apply (le_div_iff₀ (exp_pos t)).mp
    linarith
  rw [phi68_exact t] at e
  apply le_of_mul_le_mul_right _ (sq_pos_of_pos ht)
  linarith

section Probability
variable {Ω : Type} [Fintype Ω]

theorem bernsteinMGF71 (p x : Ω → ℝ) (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1)
    (hx : ∀ i, x i ∈ Set.Icc 0 1) {v t s : ℝ}
    (hv : ∑ i, p i * (x i - ∑ j, p j * x j)^2 ≤ v) (ht : 0 < t) (he : |s| = t) :
    (∑ i, p i * exp (s * (x i - ∑ j, p j * x j))) ≤ exp (phi68 t * t^2 * v) := by
  let μ := ∑ j, p j * x j
  have lo : 0 ≤ μ := sum_nonneg fun i _ => mul_nonneg (hp i) (hx i).1
  have hi : μ ≤ 1 := (sum_le_sum fun i _ => mul_le_of_le_one_right (hp i) (hx i).2).trans_eq hs
  have h (i) : s * (x i - μ) ≤ t := by
    apply (le_abs_self _).trans
    rw [abs_mul, he]
    exact mul_le_of_le_one_right ht.le (abs_le.mpr (by constructor <;> linarith [(hx i).1, (hx i).2]))
  have e : ∑ i, p i * (x i - μ) = 0 := by
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, hs, one_mul, μ, sub_self]
  calc
    _ ≤ ∑ i, (p i + s * (p i * (x i - μ)) + phi68 t * t^2 * (p i * (x i - μ)^2)) := by
      refine sum_le_sum fun i _ => (mul_le_mul_of_nonneg_left (exp_le_bennett68 (h i)) (hp i)).trans_eq ?_
      rw [mul_pow, show s^2 = t^2 by rw [← he, sq_abs]]
      ring
    _ ≤ _ := by
      rw [sum_add_distrib, sum_add_distrib, ← mul_sum, ← mul_sum, hs, e, mul_zero, add_zero, add_comm]
      exact (add_le_add_left (mul_le_mul_of_nonneg_left hv
        (mul_nonneg (phi68_pos _).le (sq_nonneg _))) _).trans (add_one_le_exp _)

theorem bernsteinTail71 (N : ℕ) (p x : Ω → ℝ) (hN : 0 < N) (hp : ∀ i, 0 ≤ p i)
    (hs : ∑ i, p i = 1) (hx : ∀ i, x i ∈ Set.Icc 0 1) {δ v : ℝ}
    (hv : ∑ i, p i * (x i - ∑ j, p j * x j)^2 ≤ v) (hd : 0 < δ) :
    (∑ σ : Fin N → Ω, if δ ≤ |empSens (x ∘ σ) - ∑ i, p i * x i| then ∏ k, p (σ k) else 0) ≤
      2 * exp (-(N : ℝ) * δ^2 / (2 * (v + δ/3))) := by
  let w (σ : Fin N → Ω) := ∏ k, p (σ k)
  let μ := ∑ i, p i * x i
  let d (σ : Fin N → Ω) := empSens (x ∘ σ) - μ
  have hn : 0 < (N : ℝ) := by exact_mod_cast hN
  have hw (σ) : 0 ≤ w σ := prod_nonneg fun _ _ => hp _
  have vn := (sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)).trans hv
  let b := v + δ/3
  have hb : 0 < b := by unfold b; positivity
  let t := δ/b
  have ht : 0 < t := by unfold t; positivity
  have hm (s : ℝ) (es : |s| = t) : (∑ σ, w σ * exp (s * N * d σ)) ≤ exp (N * (phi68 t * t^2 * v)) := by
    have he (σ : Fin N → Ω) : s * N * d σ = ∑ k, s * (x (σ k) - μ) := by
      rw [← mul_sum, sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
      dsimp [d, empSens]
      field_simp
    simp_rw [he, exp_sum, w, ← prod_mul_distrib]
    rw [← Fintype.prod_sum (fun (_ : Fin N) (i : Ω) => p i * exp (s * (x i - μ))),
      prod_const, card_univ, Fintype.card_fin, exp_nat_mul]
    exact pow_le_pow_left₀ (sum_nonneg fun i _ => mul_nonneg (hp i) (exp_pos _).le)
      (bernsteinMGF71 p x hp hs hx hv ht es) N
  have h := add_le_add (hm t (abs_of_pos ht)) (hm (-t) (by rw [abs_neg, abs_of_pos ht]))
  rw [← two_mul, ← sum_add_distrib] at h
  have e : v = (1 - t/3)*b := by
    unfold t
    field_simp
    unfold b
    ring
  have k : phi68 t * t^2 * v ≤ δ^2 / (2*b) := by
    calc
      _ = phi68 t * (1 - t/3) * (t^2*b) := by rw [e]; ring
      _ ≤ 1/2 * (t^2*b) := mul_le_mul_of_nonneg_right (phiBound ht) (by positivity)
      _ = _ := by unfold t; field_simp
  rw [← mul_le_mul_iff_left₀ (exp_pos (t * N * δ)), sum_mul, mul_assoc (2 : ℝ), ← exp_add,
    show -(N : ℝ) * δ^2 / (2*b) + t * N * δ = N * (δ^2 / (2*b)) by
      unfold t; field_simp; ring]
  refine le_trans ?_ (h.trans (by gcongr))
  refine sum_le_sum fun σ _ => ?_
  have hnw (s : ℝ) := mul_nonneg (hw σ) (exp_pos s).le
  split
  · next hσ =>
      rcases le_abs.mp hσ with hu | hl
      · exact le_add_of_le_of_nonneg (mul_le_mul_of_nonneg_left
          (exp_le_exp.mpr (mul_le_mul_of_nonneg_left hu (by positivity))) (hw σ)) (hnw _)
      · refine le_add_of_nonneg_of_le (hnw _) (mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (hw σ))
        rw [neg_mul, neg_mul, ← mul_neg]
        exact mul_le_mul_of_nonneg_left hl (by positivity)
  · rw [zero_mul]
    exact add_nonneg (hnw _) (hnw _)
theorem multiHeadBernstein71 (P : AttentionHubProfile H) (N : ℕ) (p : Ω → ℝ) (x : (HeadIdx H P) → Ω → ℝ)
    (hN : 0 < N) (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1)
    (hx : ∀ j i, x j i ∈ Set.Icc 0 1) {δ v : ℝ}
    (hv : ∀ j, ∑ i, p i * (x j i - ∑ k, p k * x j k)^2 ≤ v) (hd : 0 < δ) :
    (∑ σ : Fin N → Ω, if ∃ j, δ ≤ |empSens (x j ∘ σ) - ∑ i, p i * x j i|
      then ∏ k, p (σ k) else 0) ≤ 2 * Fintype.card (HeadIdx H P) *
        exp (-(N : ℝ) * δ^2 / (2 * (v + δ/3))) := by
  have h := sum_le_sum (s := univ) fun j _ =>
    bernsteinTail71 N p (x j) hN hp hs (hx j) (hv j) hd
  rw [sum_const, card_univ, nsmul_eq_mul, mul_left_comm, ← mul_assoc, sum_comm] at h
  refine le_trans (sum_le_sum fun σ _ => ?_) h
  have hw : 0 ≤ ∏ k, p (σ k) := prod_nonneg fun _ _ => hp _
  split
  · next he =>
      obtain ⟨j, hj⟩ := he
      refine le_trans ?_ (single_le_sum ?_ (mem_univ j))
      · simp [hj]
      · intro i _
        split <;> first | exact hw | exact le_rfl
  · exact sum_nonneg fun _ _ => by split <;> first | exact hw | exact le_rfl


end Probability

/-- Mean-square error of one vector average. Cross moments vanish for independent
centered errors. Uncorrelated draws suffice. -/
theorem anchorVarianceBound71 {Ω : Type} [Fintype Ω] (w : Ω → ℝ) (x : Ω → Fin n → E66 d)
    (hw : ∀ a, 0 ≤ w a) (mass : ∑ a, w a = 1) (hn : 0 < n) {V : ℝ} (diag : ∀ i, ∑ a, w a * ‖x a i‖ ^ 2 ≤ V)
    (off : ∀ i j, j ≠ i → ∑ a, w a * inner ℝ (x a i) (x a j) = 0) :
    (∑ a, w a * ‖(n : ℝ)⁻¹ • ∑ i, x a i‖ ^ 2) ∈ Set.Icc 0 (V / n) := by
  refine ⟨sum_nonneg fun a _ => mul_nonneg (hw a) (sq_nonneg _), ?_⟩
  have h : 0 < (n : ℝ) := by exact_mod_cast hn
  have e (a) : w a * ‖(n : ℝ)⁻¹ • ∑ i, x a i‖ ^ 2 =
      (∑ i, ∑ j, w a * inner ℝ (x a i) (x a j)) / (n : ℝ)^2 := by
    rw [norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, ← real_inner_self_eq_norm_sq, sum_inner]
    simp_rw [inner_sum, ← mul_sum]
    ring
  simp_rw [e]
  rw [← sum_div, sum_comm]
  have k : (∑ i, ∑ a, ∑ j, w a * inner ℝ (x a i) (x a j)) ≤ (n : ℝ) * V := by
    refine le_trans (sum_le_sum (g := fun _ => ∑ a, w a * V) fun i _ => ?_) (by simp [← sum_mul,mass])
    rw [← sum_mul,mass,one_mul,sum_comm, sum_eq_single i]
    · simpa only [real_inner_self_eq_norm_sq] using diag i
    · exact fun j _ hji => off i j hji
    · simp
  exact (div_le_div_of_nonneg_right k (sq_nonneg _)).trans_eq (by field_simp)

theorem anchorRms71 {M V : ℝ} (hn : 0 < n) (h : M ≤ V / n) :
    √M ≤ √V / √(n : ℝ) := by
  have hp : (0 : ℝ) < n := by exact_mod_cast hn
  simpa only [Real.sqrt_div' _ hp.le] using Real.sqrt_le_sqrt h

theorem sharedAnchorLog71 (P : AttentionHubProfile H) {δ : ℝ} (hd : 0 < δ) :
    logCount71 (nt H * P.nKVHeads) δ ≤ logCount71 (Fintype.card (HeadIdx H P)) δ := by
  rw [HeadIdx.card_eq]
  have h := Nat.mul_pos P.nt_pos P.nKVHeads_pos
  apply Real.log_le_log (by positivity)
  gcongr
  exact Nat.le_of_dvd P.nQHeads_pos P.kv_dvd_q

/-- True top Rayleigh value a and retrieval ceiling b. The block inequality
only needs to be checked on the estimated maximizer. -/
theorem spectralGapBound71 (G S B : E66 d → E66 d) (x y : E66 d) {a b ε : ℝ}
    (gap : b < a) (top : inner ℝ y (G y) = a)
    (block : inner ℝ x (G x) ≤ a * (1 - ‖B x‖^2) + b * ‖B x‖^2)
    (best : inner ℝ y (S y) ≤ inner ℝ x (S x))
    (ex : |inner ℝ x (S x - G x)| ≤ ε) (ey : |inner ℝ y (S y - G y)| ≤ ε) :
    (a-b)*‖B x‖^2 ≤ 2*ε ∧ ‖B x‖ ≤ √(2*ε/(a-b)) := by
  rw [inner_sub_right] at ex ey
  have h : (a-b)*‖B x‖^2 ≤ 2*ε := by linarith [abs_le.mp ex, abs_le.mp ey]
  exact ⟨h, Real.le_sqrt_of_sq_le ((le_div_iff₀' (sub_pos.mpr gap)).mpr h)⟩

theorem residualGap71 (G B : E66 d → E66 d) (x : E66 d) {a b l ε : ℝ}
    (gap : ε < a-b) (eig : a-ε ≤ l) (proj : inner ℝ (B x) x = ‖B x‖^2)
    (block : inner ℝ (B x) (G x) ≤ b * ‖B x‖^2) (res : ‖G x - l • x‖ ≤ ε) :
    ‖B x‖ ≤ ε / (a-b-ε) := by
  have hn := (norm_nonneg _).trans res
  apply (le_div_iff₀ (sub_pos.mpr gap)).mpr
  rcases (norm_nonneg (B x)).eq_or_lt with h | h
  · rwa [← h, zero_mul]
  have e := (abs_le.mp ((abs_real_inner_le_norm (B x) (G x - l • x)).trans
    (mul_le_mul_of_nonneg_left res h.le))).1
  rw [inner_sub_right, real_inner_smul_right, proj] at e
  apply le_of_mul_le_mul_left _ h
  linarith [mul_le_mul_of_nonneg_right eig (sq_nonneg ‖B x‖)]

theorem calibrationRegimeSplit71 (N : ℕ) {δ g ε D τ : ℝ} (hn : 0 < n) (hg : 0 < g)
    (gap : ε < D) (cheap : ε ≤ τ * (D - ε))
    (few : (n : ℝ) ≤ 2 * logCount71 N δ / g^2) :
    ε / (D - ε) ≤ τ ∧ g ≤ 2 * radius71 N n δ :=
  ⟨(div_le_iff₀ (sub_pos.mpr gap)).mpr cheap,
    le_of_not_gt fun h => few.not_gt ((ucbSampleIff71 N hn hg).mp h)⟩

/-! ## 4. Profile, frontier and executable laws -/

variable {P : AttentionHubProfile H} {b : ℕ}

/-- Query of the scored row, before any comparison-key perturbation. -/
def query71 (a : HeadRow68 P n b) := vec68 a.s.r.a.q

/-- Scored keys in the same Euclidean representation. -/
def keys71 (a : HeadRow68 P n b) (i : ℕ) := vec68 (a.s.r.a.k i)

private theorem rawEq (a : HeadRow68 P n b) (i : ℕ) :
    raw a.s.r.a i = inner ℝ (query71 a) (keys71 a i) := by
  simp [query71, keys71, raw, vec68, EuclideanSpace.inner_eq_star_dotProduct, dotProduct,
    dot, mul_comm]

/-- Intersect the projected support with the previous row bound. -/
def bound71 (a : HeadRow68 P n b) (c : E66 P.headDim) (A : E66 P.headDim → E66 r)
    (B : E66 P.headDim → E66 P.headDim) (u : Cell) :=
  if hu : u.Nonempty then min (a.s.r.a.lo u + a.s.r.a.width u)
    (env71 A B (query71 a) c (keys71 a) hu) else 0

theorem closedMeet71 (a : HeadRow68 P n b) (c : E66 P.headDim)
    {A : E66 P.headDim → E66 r} {B : E66 P.headDim → E66 P.headDim} (h : split66 A B) :
    weight (denseX a.s.r) a.Aᶜ ≤ min (closedUpper68 a.s.r.a a.F) (front (bound71 a c A B) a.F) := by
  refine le_min (rowTail68 a.s a.sub a.cov).1 (frontSound ?_)
  intro i hi
  obtain ⟨u, hu, hit⟩ := a.cov.total _ (mem_image_of_mem Fin.val hi)
  refine ⟨u,hu,hit,?_⟩
  rw [bound71, dite_eq_left (a.cov.live u hu)]
  refine le_min (a.s.r.a.sound u (a.sub hu) i hit).2 ?_
  rw [denseX, rawEq]
  exact envSound71 h _ _ _ _ hit

/-- A unit query and an orthogonal perturbation. The estimated projector
has a positive residual and nonzero leakage in both directions. -/
def Leak71 (a : HeadRow68 P n b) (x : E66 P.headDim) : Prop :=
  let e := query71 a
  ∃ (f : E66 P.headDim) (ε : ℝ),
  let A := along71 e
  let B := fun y => y - A y
  let S := along71 x
  x = (12/13 : ℝ) • e + (5/13 : ℝ) • f ∧
  ‖e‖ = 1 ∧ ‖f‖ = 1 ∧ inner ℝ e f = 0 ∧ split66 A B ∧ ‖x‖ = 1 ∧
  ‖e - S e‖ = ε ∧ 0 < ε ∧ 0 < ‖B x‖ ∧ ‖B x‖ = ε ∧ ‖A x - (1 : ℝ) • x‖ = ε ∧
  ‖B x‖ ≤ ε / (1-0-ε) ∧ ε / (1-0-ε) < 1 ∧
  inner ℝ e (S e) ≤ inner ℝ x (S x) ∧
  |inner ℝ x (S x - A x)| ≤ ε ∧ |inner ℝ e (S e - A e)| ≤ ε ∧
  (1-0)*‖B x‖^2 ≤ 2*ε ∧ ‖B x‖ ≤ √(2*ε/(1-0))

theorem perturbation71 (hd : 2 ≤ d) :
    ∃ x : E66 d, let e : E66 d := PiLp.single 2 ⟨0,by omega⟩ (1 : ℝ)
      (∃ (f : E66 d) (ε : ℝ),
        let A := along71 e
        let B := fun y => y - A y
        let S := along71 x
        x = (12/13 : ℝ) • e + (5/13 : ℝ) • f ∧ ε = 5/13 ∧
        ‖e‖ = 1 ∧ ‖f‖ = 1 ∧ inner ℝ e f = 0 ∧ split66 A B ∧ ‖x‖ = 1 ∧
        ‖e - S e‖ = ε ∧ 0 < ε ∧ 0 < ‖B x‖ ∧ ‖B x‖ = ε ∧ ‖A x - (1 : ℝ) • x‖ = ε ∧
        ‖B x‖ ≤ ε / (1-0-ε) ∧ ε / (1-0-ε) = 5/8 ∧ ε / (1-0-ε) < 1 ∧
        inner ℝ e (S e) ≤ inner ℝ x (S x) ∧
        |inner ℝ x (S x - A x)| ≤ ε ∧ |inner ℝ e (S e - A e)| ≤ ε ∧
        (1-0)*‖B x‖^2 ≤ 2*ε ∧ ‖B x‖ ≤ √(2*ε/(1-0))) ∧
      split66 (along71 x) (fun y => y - along71 x y) ∧ 0 < ‖e - along71 x e‖ := by
  let e : E66 d := PiLp.single 2 ⟨0,by omega⟩ (1 : ℝ)
  obtain ⟨f,hf,h⟩ := axes71 hd
  change inner ℝ e f = 0 at h
  have he : ‖e‖ = 1 := by simp [e]
  have fe : inner ℝ f e = 0 := by rw [real_inner_comm,h]
  let A := along71 e
  let B := fun y => y - A y
  let x := (12/13 : ℝ) • e + (5/13 : ℝ) • f
  let S := along71 x
  let ε : ℝ := 5/13
  have ax : A x = (12/13 : ℝ) • e := by
    norm_num [A,along71,x,inner_add_right,real_inner_smul_right,he,h]
  have bx : B x = (5/13 : ℝ) • f := by rw [show B x = x - A x from rfl, ax]; simp [x]
  have nb : ‖B x‖ = ε := by rw [bx]; norm_num [norm_smul,hf,ε]
  have hx : ‖x‖ = 1 := by
    have t := splitSq (alongSplit he) x
    change ‖x‖ ^ 2 = ‖A x‖ ^ 2 + ‖B x‖ ^ 2 at t
    rw [ax, nb, norm_smul, he] at t
    norm_num [ε] at t
    rcases t with t|t <;> linarith [norm_nonneg x]
  have pe : 0 < ε := by norm_num [ε]
  have res : ‖A x - (1 : ℝ) • x‖ = ε := by rw [one_smul, norm_sub_rev]; exact nb
  have proj : inner ℝ (B x) x = ‖B x‖^2 := by
    rw [nb,bx]
    norm_num [x,inner_add_right,real_inner_smul_left,real_inner_smul_right,norm_smul,hf,fe,ε]
  have orth : inner ℝ (B x) (A x) ≤ 0 * ‖B x‖^2 := by
    rw [bx,ax]
    simp [real_inner_smul_left,real_inner_smul_right,fe]
  have xe : inner ℝ x e = 12/13 := by
    norm_num [x,inner_add_left,real_inner_smul_left,he,fe]
  have ex : inner ℝ e x = 12/13 := by rw [real_inner_comm,xe]
  have top : inner ℝ e (A e) = 1 := by simp [A,along71,he]
  have block : inner ℝ x (A x) ≤ 1 * (1 - ‖B x‖^2) + 0 * ‖B x‖^2 := by
    rw [ax,nb,real_inner_smul_right,xe]
    norm_num [ε]
  have best : inner ℝ e (S e) ≤ inner ℝ x (S x) := by
    norm_num [S,along71,real_inner_smul_right,xe,ex,hx]
  have dx : |inner ℝ x (S x - A x)| ≤ ε := by
    rw [inner_sub_right,ax]
    norm_num [S,along71,real_inner_smul_right,hx,xe,ε]
  have dy : |inner ℝ e (S e - A e)| ≤ ε := by
    rw [inner_sub_right,top]
    norm_num [S,along71,real_inner_smul_right,ex,xe,ε]
  have eq : ‖e - along71 x e‖ = ε := by
    have t := splitSq (alongSplit hx) e
    rw [he, along71, xe, norm_smul, hx] at t
    rw [along71, xe]
    norm_num [ε] at t ⊢
    nlinarith [norm_nonneg (e - (12/13 : ℝ) • x)]
  refine ⟨x, ?_,alongSplit hx,eq.symm ▸ pe⟩
  exact ⟨f,ε,rfl,rfl,he,hf,h,alongSplit he,hx,eq,pe,nb.symm ▸ pe,nb,res,
    residualGap71 A B x (by norm_num [ε]) (by norm_num [ε]) proj orth res.le,
    by norm_num [ε], by norm_num [ε], best,dx,dy,
    spectralGapBound71 A S B x e zero_lt_one top block best dx dy⟩

/-- The pre-rotation planes supply the disk branch for the realized head.
The comparison with the full meet uses a zero center only where specified. -/
def RotaryCell71 (a : HeadRow68 P n b) (u : Cell) (hu : u ∈ a.F)
    (X : Head67 P.rotaryPairs P.headDim) (old : Cell → ℝ) : Prop :=
  let live := a.cov.live u hu
  let ρ := pairNormOn X.k u live
  let y := rotateHalf (fun j => X.ω j * (X.pq - X.τ u)) X.q
  let D := ∑ m, ρ m * n2 (plane X.q m)
  let R := ‖X.q‖ * (√(P.rotaryPairs : ℝ) * rad66 X.k live)
  rad66 X.k live ≤ √(∑ m, ρ m ^ 2) ∧ D ≤ R ∧
    U67 X.cuts X.ω X.pos X.k (X.τ u) 0 y live = D ∧
    (∀ i ∈ u, raw a.s.r.a i ≤ X.meet old u) ∧ X.meet old u ≤ old u ∧
    (X.c u = 0 → X.meet old u ≤ R + ‖X.y‖ * rad66 X.w live)

private theorem rotaryCell (a : HeadRow68 P n b) (u : Cell) (hu : u ∈ a.F)
    (X : Head67 P.rotaryPairs P.headDim) (old : Cell → ℝ)
    (hq : X.Q = query71 a) (hk : ∀ i ∈ u, X.K i = keys71 a i)
    (ho : ∀ i ∈ u, raw a.s.r.a i ≤ old u) : RotaryCell71 a u hu X old := by
  unfold RotaryCell71
  intro live ρ y D R
  obtain ⟨lower,upper⟩ := planeCell71 X.k live X.q
  have disk : U67 X.cuts X.ω X.pos X.k (X.τ u) 0 y live = D := by
    rw [zeroCenter71]
    exact sum_congr rfl fun m _ => by rw [show plane y m = _ from plane_rot _ _ _, n2_rot]
  refine ⟨lower,upper,disk,?_,X.meet_le old u,?_⟩
  · intro i hi
    have eq := (rawEq a i).trans (by rw [hq,hk i hi] : _ = inner ℝ X.Q (X.K i))
    rw [eq]
    exact X.meet_sound hi (eq ▸ ho i hi)
  intro hz
  rw [Head67.meet, dite_eq_left live, hz]
  exact (min_le_right ..).trans (add_le_add_left (disk.trans_le upper) _)

/-- A head-specific decomposition and optional rotary realization on the same closed token. -/
def AnchorRow71 (a : HeadRow68 P n b) (c : E66 P.headDim) (A : E66 P.headDim → E66 r)
    (B : E66 P.headDim → E66 P.headDim) : Prop :=
    (∀ o : E66 P.headDim,
    let q := query71 a
    let k := keys71 a
    ∀ u, ∀ hu : u ∈ a.F, ∀ i ∈ u,
      raw a.s.r.a i = inner ℝ q c + inner ℝ q (k i - c) ∧
      ‖B (k i)‖ ≤ ‖B (k i - c)‖ + ‖B c‖ ∧
      (B o = 0 → ‖B (k i - c)‖ ≤ ‖k i - c - o‖) ∧
      raw a.s.r.a i ≤ env71 A B q c k (a.cov.live u hu) ∧
      ∀ Y : Head67 P.rotaryPairs P.headDim, let X := {Y with ω := P.ω}
        X.Q = q → X.K i = k i →
        raw a.s.r.a i ≤ X.meet (fun _ => env71 A B q c k (a.cov.live u hu)) u) ∧
    ∀ u, ∀ hu : u ∈ a.F, ∀ Y : Head67 P.rotaryPairs P.headDim,
      let X := {Y with ω := P.ω}
      X.Q = query71 a → (∀ i ∈ u, X.K i = keys71 a i) →
      RotaryCell71 a u hu X (bound71 a c A B)

private theorem anchorRow (a : HeadRow68 P n b) (c : E66 P.headDim)
    {A : E66 P.headDim → E66 r} {B : E66 P.headDim → E66 P.headDim} (h : split66 A B) :
    AnchorRow71 a c A B := by
  refine ⟨?_,?_⟩
  · intro o q k u hu i hi
    rw [rawEq]
    have e := envSound71 h q c k (a.cov.live u hu) hi
    refine ⟨anchorElim71 .., unanchoredInflation71 h _ _, fun ho =>
      alignedCollapse71 h _ _ ho le_rfl, e, ?_⟩
    intro Y X hq hk
    change inner ℝ q (k i) ≤ _
    rw [← hq, ← hk]
    apply X.meet_sound hi
    simpa only [hq, hk] using e
  intro u hu Y X hq hk
  apply rotaryCell a u hu X _ hq hk
  intro i hi
  rw [bound71, dite_eq_left (a.cov.live u hu)]
  refine le_min (a.s.r.a.sound u (a.sub hu) i hi).2 ?_
  rw [rawEq]
  exact envSound71 h _ _ _ _ hi

/-- Price all reads on a single executable path. For each actual closed cell the
same split controls unaligned shifts. Each rotary realization agrees on the entire cell. -/
def AnchorSubspaceLaw71 (P : AttentionHubProfile H) : Prop :=
  ∀ (T S : HubModel H) (ctx : Context H.vocab) (t r : ℕ) (z : HeadIdx H P → ℕ)
    (rows : ∀ j, HeadRow68 P (t+1) (z j)) (α β : HeadIdx H P → ℝ) (e : Fin (nt H) → ℝ)
    (c : HeadIdx H P → E66 P.headDim)
    (A : E66 P.headDim → E66 r) (B : E66 P.headDim → E66 P.headDim),
    let w := fun j => weight (denseX (rows j).s.r) (rows j).Aᶜ
    let m := fun j => min (closedUpper68 (rows j).s.r.a (rows j).F)
      (front (bound71 (rows j) (c j) A B) (rows j).F)
    Coupled68 P T S ctx t (fun j _ => (rows j).fee68 (α j) (β j)) z rows α β e →
    split66 A B →
    AtRadius69 P T S ctx t ((∑ j, (rows j).fee68 (α j) (β j)) + ∑ l, e l) ∧
    (∀ j, AnchorRow71 (rows j) (c j) A B ∧ w j ≤ m j ∧
      ∀ u : Cell,
        ∀ hu : u ∈ (rows j).F,
          let q := query71 (rows j)
          ∀ (o : E66 P.headDim) (R : ℝ), B o = o → inner ℝ q o = 0 →
          0 ≤ R → R < ‖o‖ → 0 < ‖B q‖ →
          let U := fun x => env71 A B q x (fun _ => o) ((rows j).cov.live u hu)
          U o + ‖B q‖ * R < U 0 ∧ U 0 - (U o + ‖B q‖ * R) = ‖B q‖ * (‖o‖ - R)) ∧
    (∑ j, w j) ≤ ∑ j, m j ∧
    ∀ L : ℝ, (∀ j, L ≤ w j) → (nt H * P.nQHeads : ℕ) * L ≤ ∑ j, m j

private theorem anchorLaw (P : AttentionHubProfile H) : AnchorSubspaceLaw71 P := by
  intro T S ctx t r z rows α β e c A B w m hc h
  have k : ∀ j, w j ≤ m j := fun j => closedMeet71 (rows j) (c j) h
  refine ⟨(coupledOsc69 hc).2.2, ?_, sum_le_sum fun j _ => k j, ?_⟩
  · intro j
    refine ⟨anchorRow _ _ h, k j, ?_⟩
    intro u hu q o R ho orth hn hr hq
    exact unalignedBlowup71 h q o ho orth hn hr hq ((rows j).cov.live u hu)
  intro L hL
  simpa only [sum_const, card_univ, HeadIdx.card_eq, nsmul_eq_mul] using
    sum_le_sum (s := univ) fun j _ => (hL j).trans (k j)

/-- Exactly the selected tokens are open. The remaining cells are the certified frontier. -/
def Partition71 (a : HeadRow68 P n b) (s : Stage) : Prop :=
  s.frontier \ s.selected = a.F ∧ Cover s.selected (a.A.image Fin.val) s.selected.card ∧
  ∀ u ∈ s.selected, (∀ v ∈ a.F, Disjoint u v) ∧ u ∈ s.frontier ∧ u ∈ a.s.r.a.cells

private theorem ownership71 (a : HeadRow68 P n b) (s : Stage) (h : Partition71 a s)
    (hu : u ∈ s.frontier) {i : ℕ} (hi : i ∈ u) :
    i < n ∧ (u ∈ s.selected ↔ i ∈ a.A.image Fin.val) := by
  have inside (D : Finset (Fin n)) (hit : i ∈ D.image Fin.val) : i < n := by
    obtain ⟨k,_,rfl⟩ := mem_image.mp hit
    exact k.isLt
  by_cases sel : u ∈ s.selected
  · have hit : i ∈ a.A.image Fin.val := h.2.1.inside u sel hi
    exact ⟨inside _ hit, iff_of_true sel hit⟩
  have closed : u ∈ a.F := h.1 ▸ mem_sdiff.mpr ⟨hu,sel⟩
  refine ⟨inside _ (a.cov.inside u closed hi), iff_of_false sel ?_⟩
  intro hit
  obtain ⟨v,hv,hiv⟩ := h.2.1.total i hit
  exact disjoint_left.mp ((h.2.2 v hv).1 u closed) hiv hi

/-- The calibrated beam reuses the population, IDs and quota of the mean beam. -/
def Outcome71 (a : HeadRow68 P n b) (s : Stage) (idn : Cell → ℕ) : Prop :=
  let x := raw a.s.r.a
  ∀ u ∈ s.frontier,
    (u ∈ s.selected ↔ rank0 s.frontier (meanLogit x) idn u < s.cap) ∧
    (∀ i ∈ u, i < n ∧ (u ∈ s.selected ↔ i ∈ a.A.image Fin.val)) ∧
    (u ∉ s.selected → u ∈ a.F ∧ ∀ i ∈ u, x i ≤ a.s.r.a.lo u + a.s.r.a.width u) ∧
    ∀ i ∈ u, ∀ m : ℝ,
      ((∑ t ∈ u.erase i, x t) = (u.card - (1 : ℝ)) * m →
        meanLogit x u - m = (x i - m) / u.card ∧
        ∀ D ⊆ s.frontier, s.cap ≤ D.card →
          (∀ v ∈ D, m + (x i - m)/u.card < meanLogit x v) → u ∉ s.selected) ∧
      ∀ (r : ℕ) (A : E66 P.headDim → E66 r) (B : E66 P.headDim → E66 P.headDim)
        (c : E66 P.headDim) (pick : Cells),
        let U := fun v : Cell => if h : v.Nonempty then env71 A B (query71 a) c (keys71 a) h else 0
        split66 A B → Top U idn {s with selected := pick} →
        (∀ v ∈ s.frontier, ∀ hv : v.Nonempty, ∀ drift : ℝ, (∀ l ∈ v, x l ≤ m + drift) →
          ‖B (query71 a)‖ * rad66 (fun l => B (keys71 a l - c)) hv < (x i - (m + drift))/2 →
          U v < x i ∧ x i ≤ U u) ∧
        pick.card ≤ s.cap ∧
        (countIf s.frontier (fun v => v ≠ u ∧ x i ≤ U v) < s.cap → u ∈ pick)

theorem decoupledBarXSufficiency71 (a : HeadRow68 P n b) (idn : Cell → ℕ) (s : Stage)
    (top : Top (meanLogit (raw a.s.r.a)) idn s) (hinj : Set.InjOn idn ↑s.frontier)
    (link : Partition71 a s) :
    s.selected.card ≤ s.cap ∧ weight (denseX a.s.r) a.Aᶜ ≤ closedUpper68 a.s.r.a a.F ∧
    Outcome71 a s idn := by
  refine ⟨(top_selected_card _ _ _ top hinj).trans_le (min_le_right ..), (rowTail68 a.s a.sub a.cov).1, ?_⟩
  unfold Outcome71
  intro x u hu
  refine ⟨(top u).trans (and_iff_right hu), fun _ hi => ownership71 a s link hu hi, ?_, ?_⟩
  · intro miss
    have mem : u ∈ a.F := link.1 ▸ mem_sdiff.mpr ⟨hu,miss⟩
    exact ⟨mem, fun i hi => (a.s.r.a.sound u (a.sub mem) i hi).2⟩
  intro i hi m
  refine ⟨fun bg => ⟨meanDilution71 x hi bg, fun _ => barXFailureNecessity71 x hi bg idn s top⟩, ?_⟩
  intro r A B c pick U h ht
  have live : u.Nonempty := ⟨i,hi⟩
  have sound : x i ≤ U u := by
    simp only [U, dite_eq_left live, x, rawEq]
    exact envSound71 h _ _ _ _ hi
  refine ⟨?_, (top_selected_card _ _ _ ht hinj).trans_le (min_le_right ..),
    fun k => (ht u).mpr ⟨hu,(rankBound s.frontier U idn u _ sound).trans_lt k⟩⟩
  intro v _ hv drift cap gap
  simp only [x,rawEq] at gap cap
  refine ⟨?_,sound⟩
  simp only [U, dite_eq_left hv]
  rw [show x i = _ from rawEq a i]
  exact (calibratedRescueThreshold71 h _ _ _ live hv hi cap gap).1

/-- Count all selected cells and all certified tails on the same charged model path. -/
def DecoupledVsCalibratedLaw71 (P : AttentionHubProfile H) : Prop :=
  ∀ (T S : HubModel H) (ctx : Context H.vocab) (t : ℕ) (z : HeadIdx H P → ℕ)
    (rows : ∀ j, HeadRow68 P (t+1) (z j)) (α β : HeadIdx H P → ℝ) (e : Fin (nt H) → ℝ)
    (s : HeadIdx H P → Stage) (idn : HeadIdx H P → Cell → ℕ),
    Coupled68 P T S ctx t (fun j _ => (rows j).fee68 (α j) (β j)) z rows α β e →
    (∀ j, Top (meanLogit (raw (rows j).s.r.a)) (idn j) (s j)) →
    (∀ j, Set.InjOn (idn j) ↑(s j).frontier) →
    (∀ j, Partition71 (rows j) (s j)) →
    AtRadius69 P T S ctx t ((∑ j, (rows j).fee68 (α j) (β j)) + ∑ l, e l) ∧
    (∀ j, Outcome71 (rows j) (s j) (idn j)) ∧
    (∑ j, (s j).selected.card) ≤ ∑ j, (s j).cap ∧
    (∑ j, weight (denseX (rows j).s.r) (rows j).Aᶜ) ≤
      (∑ j, closedUpper68 (rows j).s.r.a (rows j).F) ∧
    ∀ k, (∀ j, k ≤ min (s j).frontier.card (s j).cap) →
      nt H * P.nQHeads * k ≤ ∑ j, (s j).selected.card

private theorem navigationLaw (P : AttentionHubProfile H) : DecoupledVsCalibratedLaw71 P := by
  intro T S ctx t z rows α β e s idn hc ht hi link
  have h (j) := decoupledBarXSufficiency71 (rows j) (idn j) (s j) (ht j) (hi j) (link j)
  refine ⟨(coupledOsc69 hc).2.2, fun j => (h j).2.2, sum_le_sum fun j _ => (h j).1,
    sum_le_sum fun j _ => (h j).2.1, ?_⟩
  intro k hk
  simpa only [sum_const, card_univ, HeadIdx.card_eq, smul_eq_mul] using
    sum_le_sum (s := univ) fun j _ => (hk j).trans_eq (top_selected_card _ _ _ (ht j) (hi j)).symm

/-- A looser feasible charge on the identical scored row. -/
def relax71 (a : HeadRow68 P n b) (z : ℝ) (hz : a.ε ≤ z) : HeadRow68 P n b :=
  { a with ε := z, test := a.test.trans hz, fits := ⟨a.fits.nn,a.fits.same,a.fits.cap⟩ }

/-- Lower the certified charge without changing scores, open tokens, fit or errors. -/
def tighten71 (a : HeadRow68 P n b) (z : ℝ) (hlo : closedUpper68 a.s.r.a a.F / a.L ≤ z)
    (_hz : z ≤ a.ε) : HeadRow68 P n b :=
  { a with ε := z, test := hlo, fits := ⟨a.fits.nn,a.fits.same,a.fits.cap⟩ }

theorem feeTighten71 (a : HeadRow68 P (n+1) b) {z α β : ℝ}
    (hlo : closedUpper68 a.s.r.a a.F / a.L ≤ z) (hz : z ≤ a.ε) (ha : 0 ≤ α) (hb : 0 ≤ β) :
    (tighten71 a z hlo hz).fee68 α β ≤ a.fee68 α β ∧
    (z < a.ε → 0 < 2*α*a.V + β → (tighten71 a z hlo hz).fee68 α β < a.fee68 α β) := by
  have h := (sum_nonneg (s := a.Aᶜ) fun i _ => (exp_pos (denseX a.s.r i)).le).trans
    (rowTail68 a.s a.sub a.cov).1
  have hn := (div_nonneg h a.pos.le).trans hlo
  have he := hn.trans hz
  have hv := (norm_nonneg _).trans (a.vals 0)
  have eq : a.fee68 α β - (tighten71 a z hlo hz).fee68 α β =
      (2*α*a.V + β) * (τ a.ε - τ z) := by
    simp only [HeadRow68.fee68,tighten71]
    ring
  rw [← sub_nonneg, eq]
  constructor
  · apply mul_nonneg (by positivity)
    rw [sub_nonneg, τ, τ, div_le_div_iff₀ (by positivity) (by positivity)]
    linarith
  · intro lt pos
    rw [← sub_pos, eq]
    apply mul_pos pos
    rw [sub_pos, τ, τ, div_lt_div_iff₀ (by positivity) (by positivity)]
    linarith

theorem feeMono71 (a : HeadRow68 P (n+1) b) {z α β : ℝ} (hz : a.ε ≤ z)
    (ha : 0 ≤ α) (hb : 0 ≤ β) :
    a.fee68 α β ≤ (relax71 a z hz).fee68 α β :=
  (feeTighten71 (relax71 a z hz) a.test hz ha hb).1

/-- Aggregate a residual cap over a frontier. Each cell retains its own projected support. -/
def charge71 (a : HeadRow68 P n b) (c : E66 P.headDim) (A : E66 P.headDim → E66 r)
    (B : E66 P.headDim → E66 P.headDim) (R : Cell → ℝ) :=
  front (fun u => if hu : u.Nonempty then
    u.sup' hu (fun i => inner ℝ (query71 a) c + inner ℝ (A (query71 a)) (A (keys71 a i - c))) +
      ‖B (query71 a)‖ * R u else 0) a.F / a.L

private theorem cheaper (a : HeadRow68 P n b) (c : E66 P.headDim) (A : E66 P.headDim → E66 r)
    (B : E66 P.headDim → E66 P.headDim) {R S : Cell → ℝ} (h : ∀ u ∈ a.F, R u ≤ S u) :
    charge71 a c A B R ≤ charge71 a c A B S := by
  unfold charge71 front
  apply div_le_div_of_nonneg_right _ a.pos.le
  apply sum_le_sum
  intro u hu
  simp only [dite_eq_left (a.cov.live u hu)]
  gcongr
  exact h u hu

/-- Pointwise tightening preserves the source path because the two realized
errors, including the comparison keys and fitted weights, are unchanged. -/
def TighteningLaw71 (P : AttentionHubProfile H) : Prop :=
  ∀ (T S : HubModel H) (ctx : Context H.vocab) (t r : ℕ)
    (z : HeadIdx H P → ℕ) (rows : ∀ j, HeadRow68 P (t+1) (z j))
    (α β : HeadIdx H P → ℝ) (e : Fin (nt H) → ℝ)
    (c : HeadIdx H P → E66 P.headDim) (A : E66 P.headDim → E66 r)
    (B : E66 P.headDim → E66 P.headDim) (R R₀ : HeadIdx H P → Cell → ℝ),
    let C := fun j => charge71 (rows j) (c j) A B
    let f := fun j => (rows j).fee68 (α j) (β j)
    Coupled68 P T S ctx t (fun j _ => f j) z rows α β e →
    (∀ j, ∀ u ∈ (rows j).F, R j u ≤ R₀ j u) →
    ∀ (lo : ∀ j, closedUpper68 (rows j).s.r.a (rows j).F / (rows j).L ≤ C j (R j))
      (hi : ∀ j, C j (R j) ≤ (rows j).ε),
    let new := fun j => tighten71 (rows j) (C j (R j)) (lo j) (hi j)
    let g := fun j => (new j).fee68 (α j) (β j)
    (∀ j, C j (R j) ≤ C j (R₀ j)) ∧ (∀ j, g j ≤ f j) ∧
    (∑ j, g j) ≤ (∑ j, f j) ∧
    Coupled68 P T S ctx t (fun j _ => g j) z new α β e ∧
    AtRadius69 P T S ctx t ((∑ j, g j) + ∑ l, e l)

theorem coupledTighten71 (P : AttentionHubProfile H) : TighteningLaw71 P := by
  intro T S ctx t r z rows α β e c A B R R₀ C f hc hr lo hi new g
  have step (j) : g j ≤ f j := (feeTighten71 (rows j) (lo j) (hi j) (hc.1 j).1 (hc.1 j).2.1).1
  have upd : Coupled68 P T S ctx t (fun j _ => g j) z new α β e :=
    ⟨fun j => ⟨(hc.1 j).1,(hc.1 j).2.1,le_rfl⟩, hc.2⟩
  exact ⟨fun j => cheaper _ _ _ _ (hr j), step, sum_le_sum fun j _ => step j,
    upd, (coupledOsc69 upd).2.2⟩

/-- At half the gap, the iid event and price use the same certified variance. -/
def BernsteinResult71 (P : AttentionHubProfile H) {Ω : Type} [Fintype Ω]
    (N : ℕ) (p : Ω → ℝ) (x : HeadIdx H P → Ω → ℝ) (δ g v : ℝ) : Prop :=
  let M := Fintype.card (HeadIdx H P)
  let L := logCount71 M δ
  0 ≤ v ∧ 0 < bernCount71 L g v ∧
  (∑ σ : Fin N → Ω, if ∃ j, g/2 ≤ |empSens (x j ∘ σ) - ∑ i, p i * x j i|
    then ∏ k, p (σ k) else 0) ≤ 2 * M * exp (-(N : ℝ) * (g/2)^2 / (2 * (v + (g/2)/3))) ∧
  (v + g/6 < 1/4 ↔ bernCount71 L g v < 2*L/g^2)

/-- The population cap must hold on every actual head. -/
def BernsteinSampling71 (P : AttentionHubProfile H) : Prop :=
  ∀ (Ω : Type) [Fintype Ω] (N : ℕ) (p : Ω → ℝ) (x : HeadIdx H P → Ω → ℝ) (δ g v : ℝ),
    0 < N → (∀ i, 0 ≤ p i) → ∑ i, p i = 1 → (∀ j i, x j i ∈ Set.Icc 0 1) →
    (∀ j, ∑ i, p i * (x j i - ∑ k, p k * x j k)^2 ≤ v) →
    0 < δ → δ < 2 * (Fintype.card (HeadIdx H P) : ℝ) → 0 < g →
    BernsteinResult71 P N p x δ g v

theorem bernsteinSampling71 (P : AttentionHubProfile H) : BernsteinSampling71 P := by
  intro Ω _ N p x δ g v hn hp hs hx hv hd hδ hg
  have hv0 := (sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)).trans (hv (last69 P))
  have hl : 0 < logCount71 (Fintype.card (HeadIdx H P)) δ := log_pos ((one_lt_div hd).mpr hδ)
  exact ⟨hv0, by unfold bernCount71; positivity,
    multiHeadBernstein71 P N p x hn hp hs hx hv (half_pos hg), (bernsteinSpeedup71 hl hg).symm⟩

theorem boolBernstein71 (P : AttentionHubProfile H) (N : ℕ) (hn : 0 < N) :
    let p := fun _ : Bool => (1/2 : ℝ)
    let x := fun _ : HeadIdx H P => fun i : Bool => if i then (3/4 : ℝ) else 1/4
    (∀ j, ∑ i, p i * x j i = 1/2 ∧ ∑ i, p i * (x j i - ∑ k, p k * x j k)^2 = 1/16) ∧
    BernsteinResult71 P N p x (1/2) (1/2) (1/16) ∧
    let L := logCount71 (Fintype.card (HeadIdx H P)) (1/2)
    bernCount71 L (1/2) (1/16) < 2*L/(1/2)^2 := by
  intro p x
  have moments (j) : ∑ i, p i * x j i = 1/2 ∧ ∑ i, p i * (x j i - ∑ k, p k * x j k)^2 = 1/16 := by
    norm_num [Fintype.sum_bool,p,x]
  have h : (1 : ℝ) ≤ Fintype.card (HeadIdx H P) := by
    have := HeadIdx.nonempty P
    exact_mod_cast (Fintype.card_pos (α := HeadIdx H P))
  have cert := bernsteinSampling71 P Bool N p x (1/2) (1/2) (1/16) hn (by intro i; norm_num [p])
    (by norm_num [Fintype.sum_bool,p]) (by intro j i; cases i <;> norm_num [x])
    (fun j => (moments j).2.le) (by norm_num) (by linarith) (by norm_num)
  exact ⟨moments,cert,cert.2.2.2.mp (by norm_num)⟩

/-- UCB prices, separation and variance comparison share the same read/head population.
The charged row already passes the clipped stopping test. A stricter geometric bound
must be accepted by that test before it can be used as the row's new epsilon. -/
def SampleComplexityLaw71 (P : AttentionHubProfile H) : Prop :=
  BernsteinSampling71 P ∧ TighteningLaw71 P ∧
  (∀ δ : ℝ, 0 < δ → logCount71 (nt H * P.nKVHeads) δ ≤ logCount71 (Fintype.card (HeadIdx H P)) δ) ∧
  ∀ (T S : HubModel H) (ctx : Context H.vocab) (t n r : ℕ) (δ : ℝ)
    (s a α : HeadIdx H P → ℝ) (z : HeadIdx H P → ℕ)
    (rows : ∀ j, HeadRow68 P (t+1) (z j)) (e : Fin (nt H) → ℝ)
    (c : E66 P.headDim) (A : E66 P.headDim → E66 r) (B : E66 P.headDim → E66 P.headDim),
    let N := Fintype.card (HeadIdx H P)
    let ρ := radius71 N n δ
    let β := ucbSens a ρ
    let fee := fun j => (rows j).fee68 (α j) (β j)
    0 < n → 0 < δ → δ < 2 * (N : ℝ) → split66 A B →
    (∀ j, |a j - s j| ≤ ρ) →
    Coupled68 P T S ctx t (fun j _ => fee j) z rows α β e →
    AtRadius69 P T S ctx t ((∑ j, fee j) + ∑ l, e l) ∧
    ∀ j : HeadIdx H P,
      let w := rows j
      let x := fun i => keys71 w i - c
      w.Report ∧
      (∀ i : HeadIdx H P, let g := s i - s j
        0 < g →
        (s j + 2*ρ < s i ↔ 2*logCount71 N δ/g^2 < n) ∧
        (2*logCount71 N δ/g^2 < n → β j < β i ∧
          ∀ (p price : ℝ) (l u total : ℕ), 0 < p → 0 < l →
            KKT69 β (power69 p) z l u total price → z j ≤ z i)) ∧
      (∀ (G : E66 P.headDim → E66 P.headDim) (i : ℕ) (l m b ε : ℝ),
        ε < m-b → m-ε ≤ l → inner ℝ (B (x i)) (x i) = ‖B (x i)‖^2 →
        inner ℝ (B (x i)) (G (x i)) ≤ b * ‖B (x i)‖^2 → ‖G (x i) - l • x i‖ ≤ ε →
        ‖B (x i)‖ ≤ ε / (m-b-ε)) ∧
      (∀ (G D : E66 P.headDim → E66 P.headDim) (i : ℕ) (y : E66 P.headDim) (a b ε : ℝ),
        let z := x i
        b < a → inner ℝ y (G y) = a →
        inner ℝ z (G z) ≤ a * (1 - ‖B z‖^2) + b * ‖B z‖^2 →
        inner ℝ y (D y) ≤ inner ℝ z (D z) →
        |inner ℝ z (D z - G z)| ≤ ε → |inner ℝ y (D y - G y)| ≤ ε →
        (a-b)*‖B z‖^2 ≤ 2*ε ∧ ‖B z‖ ≤ √(2*ε/(a-b))) ∧
      weight (denseX w.s.r) w.Aᶜ ≤ min (closedUpper68 w.s.r.a w.F) (front (bound71 w c A B) w.F)

private theorem sampleLaw (P : AttentionHubProfile H) : SampleComplexityLaw71 P := by
  refine ⟨bernsteinSampling71 P, coupledTighten71 P, fun _ => sharedAnchorLog71 P, ?_⟩
  intro T S ctx t n r δ s a α z rows e c A B N ρ β fee hn _ _ h he hc
  obtain ⟨report,_,out⟩ := coupledOsc69 hc
  refine ⟨out, ?_⟩
  intro j w x
  refine ⟨report j, ?_, fun G i _ _ _ _ => residualGap71 G B (x i),
    fun G D i y _ _ _ => spectralGapBound71 G D B (x i) y, closedMeet71 w c h⟩
  · intro i g hg
    have sep : s j + 2*ρ < s i ↔ 2*logCount71 N δ/g^2 < n :=
      lt_sub_iff_add_lt'.symm.trans (ucbSampleIff71 N hn hg)
    refine ⟨sep, fun k => ?_⟩
    have lt : β j < β i :=
      (ucbSensBounds69 he j).2.trans_lt ((sep.mpr k).trans_le (ucbSensBounds69 he i).1)
    refine ⟨lt, ?_⟩
    intro p price l u total hp hl hk
    exact zeroStarvationPower69 (s := β) (δ := 0) (fun _ => by simp) hk hl hp (by simpa using lt)

private theorem biasSrc71 (T : HubModel H) (d : ℝ) (c : Context H.vocab) (t : ℕ)
    (j : Fin (H.ops.length+1)) : src T.net (spike69 T d).net c t j = 0 := by
  let S := spike69 T d
  have rails (n : ℕ) : evalRails S.net c n = evalRails T.net c n := by
    induction n with
    | zero => rfl
    | succ n ih => rw [evalRails, evalRails, ih]; rfl
  have er (n : ℕ) : err T.net S.net c t n = 0 := by
    simp [err, evalHidden, rails, show S.net.primary = T.net.primary from rfl]
  change src T.net S.net c t j = 0
  refine Fin.cases ?_ (fun k => ?_) j
  · simp [src, sources, er]
  · have h := EX04 T.net S.net c t k k.isLt
    simp only [er, map_zero, zero_add] at h
    simp only [src, sources, Fin.cases_succ, ← h, map_zero]

private theorem spikeRead71 (P : AttentionHubProfile H) (T : HubModel H)
    (c : Context H.vocab) (t : ℕ) {d : ℝ} (hd : 0 < d) (f : HeadIdx H P → ℝ)
    (hn : ∀ h, 0 ≤ f h) (hle : d ≤ f (last69 P)) :
    ReadBound69 P T (spike69 T d) c t f 0 := by
  intro l i j z
  have early (n : ℕ) (h : n < nt H) : z n = evalLogits T.net c t := by
    simp [z, path68, biasSrc71, h.ne]
  rw [early _ l.isLt, Pi.zero_apply, add_zero]
  by_cases e : l.val + 1 = nt H
  · have el : l = (last69 P).1 := Fin.ext (by simp [last69]; omega)
    have last : z (l.val+1) = evalLogits T.net c t + (fun v => if v.val = 0 then d else 0) := by
      simp [z, path68, biasSrc71, e, P.nt_pos.ne']
      simp [spike69, perturbBiasModel, outputDefect]
      exact sub_self _
    rw [last]
    refine le_trans (b := d) ?_ (hle.trans ?_)
    · simp only [Pi.add_apply]
      split_ifs <;> linarith only [hd]
    · rw [el]
      exact single_le_sum (f := fun q => f ((last69 P).1, q)) (fun _ _ => hn _) (mem_univ (last69 P).2)
  · rw [early _ (by omega), sub_self]
    exact sum_nonneg fun _ _ => hn _

private theorem unitQuery71 (P : AttentionHubProfile H) (hd : 0 < H.d) :
    query71 (row69 P hd 1 zero_lt_one) = PiLp.single 2 ⟨0,P.headDim_pos⟩ (1 : ℝ) := by
  ext i
  rw [PiLp.single_apply]
  rfl

private theorem fit71 (P : AttentionHubProfile H) (hd : 0 < H.d) :
    let a := row69 P hd 1 zero_lt_one
    ∃ x : E66 P.headDim, let A := along71 x
      let B := fun y => y - A y
      (2 ≤ P.headDim → Leak71 a x) ∧ split66 A B ∧ 0 < ‖B (query71 a)‖ := by
  intro a
  unfold Leak71
  rw [show query71 a = _ from unitQuery71 P hd]
  by_cases h : 2 ≤ P.headDim
  · obtain ⟨x,l,s,k⟩ := perturbation71 h
    obtain ⟨f,ε,coord,_,he,hf,ort,split,hx,res,pos,bp,be,re,bound,_,tail⟩ := l
    exact ⟨x,fun _ => ⟨f,ε,coord,he,hf,ort,split,hx,res,pos,bp,be,re,bound,tail⟩,s,k⟩
  · exact ⟨0,fun t => (h t).elim,by intro i j; simp [along71],by simp [along71]⟩

private theorem cost71 (P : AttentionHubProfile H) (hd : 0 < H.d) (x : E66 P.headDim) :
    let a := row69 P hd 1 zero_lt_one
    let A := along71 x
    let B := fun y => y - A y
    let q := ‖B (query71 a)‖
    0 < q → ∀ z : ℝ, 0 < z → charge71 a 0 A B (fun _ => log z / q) = z := by
  intro a A B q h z hz
  have hf : a.F = {{1}} := rfl
  have hl : a.L = exp 0 := rfl
  have key : keys71 a 1 = 0 := rfl
  have e : ‖B (query71 a)‖ * (log z / q) = log z := mul_div_cancel₀ _ h.ne'
  simp [charge71, front,hf,hl,key,e,A,along71,exp_log hz]

/-- A single scored row at every read, charged against a distinct bias perturbation
whose magnitude is exactly the row's joint error. -/
def Executed71 (a : HeadRow68 P (n+1) 1) (T : HubModel H) : Prop :=
  let S := spike69 T a.jointErr
  a.Report ∧ 0 < a.jointErr ∧ Distinct69 T S ∧
    ∀ c, Coupled68 P T S c n (fun _ _ => a.fee68 0 1) (fun _ => 1) (fun _ => a) 0 1 0 ∧
      AtRadius69 P T S c n (∑ _ : HeadIdx H P, a.fee68 0 1)

private theorem executeRow (a : HeadRow68 P (n+1) 1) (T : HubModel H)
    (pos : 0 < a.jointErr) : Executed71 a T := by
  have hc (c) : Coupled68 P T (spike69 T a.jointErr) c n (fun _ _ => a.fee68 0 1)
      (fun _ => 1) (fun _ => a) 0 1 0 := by
    refine ⟨fun _ => ⟨le_rfl,zero_le_one,le_rfl⟩,?_⟩
    apply spikeRead71 P T c n pos (fun _ => 0 * a.outErr + 1 * a.jointErr)
    · intro i
      simpa using pos.le
    · simp
  let ctx : Context H.vocab := fun _ => ⟨0,P.vocab_pos⟩
  refine ⟨(coupledOsc69 (hc ctx)).1 (last69 P),pos,biasWitness69 _ pos,fun c => ⟨hc c,?_⟩⟩
  simpa [AtRadius69] using (coupledOsc69 (hc c)).2.2

private theorem lastCompl (n : ℕ) :
    (({Fin.last n} : Finset (Fin (n+1)))ᶜ.image Fin.val) = range n := by
  ext i
  simp only [mem_image,mem_compl,mem_singleton,mem_range,Fin.ext_iff,Fin.val_last]
  constructor
  · rintro ⟨t,h,rfl⟩
    omega
  · intro hi
    exact ⟨⟨i,by omega⟩,hi.ne,rfl⟩

private theorem scored71 (P : AttentionHubProfile H) (T : HubModel H) (hn : 0 < n)
    (F : Cells) (cov : Cover F (range n) F.card) (size : F.card = 1 ∨ F.card = 2)
    (q : E66 P.headDim) (k : ℕ → E66 P.headDim) :
    ∃ a : HeadRow68 P (n+1) 1, a.A = {Fin.last n} ∧ a.F = F ∧
      query71 a = q ∧ keys71 a = k ∧ Executed71 a T := by
  let z := fun i => dot q.ofLp (k i).ofLp
  let lo := fun u : Cell => if h : u.Nonempty then u.inf' h z else 0
  let hi := fun u : Cell => if h : u.Nonempty then u.sup' h z else 0
  have one : Cover {{n}} {n} 1 := by constructor <;> simp
  have allCells : Cover (F ∪ {{n}}) (range (n+1)) (F.card+1) := by
    rw [range_add_one, ← singleton_union, union_comm ({n} : Cell)]
    exact cov.join one (by simp)
  let a : Row P.headDim (n+1) :=
    ⟨_,_,allCells,q.ofLp,fun i => (k i).ofLp,0,lo,fun u => hi u - lo u,by
      intro u _ i h
      have live : u.Nonempty := ⟨i,h⟩
      change lo u ≤ z i ∧ z i ≤ lo u + (hi u - lo u)
      simp only [add_sub_cancel,lo,hi,dite_eq_left live]
      exact ⟨inf'_le z h,le_sup' z h⟩⟩
  let w : WideRow P.headDim (n+1) :=
    ⟨a, 0, fun u => max 0 (varianceOn a u), fun u => max 0 (corrOn a u), 0, 0,
      by simp [a], le_rfl, fun _ _ => ⟨le_max_right .., le_max_right ..⟩,
      fun _ _ => ⟨le_rfl, le_max_left .., le_max_left .., le_rfl, by simp⟩⟩
  let s : Row64 P.headDim (n+1) := ⟨w, varianceOn a, fun _ _ => le_rfl⟩
  let A : Finset (Fin (n+1)) := {Fin.last n}
  let L := weight (denseX w) A
  have pos : 0 < L := by simp [L,weight,A,exp_pos]
  let C := fun _ : Cell => (∅ : Cells)
  have roots : ∃ p, p ≤ 2^2 ∧ F.card = roots66 p 2 := by
    rcases size with h|h
    · exact ⟨1,by decide,h.trans (by decide)⟩
    · exact ⟨3,by decide,h.trans (by decide)⟩
  obtain ⟨p,hp,hr⟩ := roots
  let row : HeadRow68 P (n+1) 1 :=
    ⟨s,A,F,2,by simp [A],
      ⟨C,F,∅,A,0,p,2,.init,by simp [opened],fun _ => Or.inl rfl,by decide,hp,hr,by simp [splits66]⟩,
      subset_union_left,by unfold A; rw [lastCompl]; exact cov,
      fun _ _ => by rw [policyLedger66]; simp [s,w],fun i => vec68 (a.k i),0,by simp [s,w],
      closedUpper68 a F / L,L,pos,le_rfl,le_rfl,_,Stop.truncFit _,0,0,by simp⟩
  refine ⟨row,rfl,rfl,rfl,rfl,executeRow row T ?_⟩
  have eq : (fun i : Fin (n+1) => inner ℝ (query71 row) (row.k i)) = denseX row.s.r :=
    funext fun i => (rawEq row i).symm
  change 0 < PromptSubcircuitAndMTP.tv
    (Chord.V67.softmaxVec (fun i => inner ℝ (query71 row) (row.k i)))
    (PromptSubcircuitAndMTP.sliced A (denseX row.s.r))
  rw [eq,(PromptSubcircuitAndMTP.slicedExact (Nat.succ_pos n) A (singleton_nonempty _) _).1]
  apply sum_pos (fun i _ => Chord.V67.softmaxVec_pos (Nat.succ_pos n) _ i)
  exact ⟨⟨0,by omega⟩,by simp [A,Fin.ext_iff,hn.ne]⟩

/-- Two distinct closed singleton cells, the executed query and scored keys,
and a single static anchor used on both cells. -/
def RowInversion71 (a : HeadRow68 P 3 1) : Prop :=
  a.A = {2} ∧ a.F = {{0},{1}} ∧
  ∃ (hu : {0} ∈ a.F) (hv : {1} ∈ a.F) (e f μ : E66 P.headDim),
    let A := along71 e
    let B := fun y => y - A y
    let q := query71 a
    let k := keys71 a
    let U := fun c => env71 A B q c k (a.cov.live {0} hu)
    let V := fun c => env71 A B q c k (a.cov.live {1} hv)
    ‖e‖ = 1 ∧ ‖f‖ = 1 ∧ inner ℝ e f = 0 ∧ split66 A B ∧
    q = e + f ∧ k 0 = q ∧ k 1 = e + μ ∧ μ = (-2 : ℝ) • f ∧
    (∀ w ∈ ({q,k 0,k 1} : Set (E66 P.headDim)), 0 < ‖A w‖ ∧ 0 < ‖B w‖) ∧
    k 0 ≠ 0 ∧ k 1 ≠ 0 ∧ raw a.s.r.a 0 = 2 ∧ raw a.s.r.a 1 = -1 ∧
    raw a.s.r.a 1 < raw a.s.r.a 0 ∧ U 0 < V 0 ∧ V μ < U μ ∧
    weight (denseX a.s.r) a.Aᶜ ≤ min (closedUpper68 a.s.r.a a.F) (front (bound71 a μ A B) a.F)

private theorem rowInversion (P : AttentionHubProfile H) (T : HubModel H) (h : 2 ≤ P.headDim) :
    ∃ a : HeadRow68 P 3 1, RowInversion71 a ∧ Executed71 a T := by
  obtain ⟨A,B,q,k,z,μ,sp,both,gt,bad,good,f,he,hf,orth,eq,rfl,rfl,_,_,hk,hz,hm,sk,sz⟩ :=
    anchorInversionWitness71 h (singleton_nonempty 0) (singleton_nonempty 1)
  let K := fun i : ℕ => if i = 0 then k else if i = 1 then z else 0
  have cov : Cover {{0},{1}} (range 2) ({{0},{1}} : Cells).card := by
    constructor <;> simp
    decide
  obtain ⟨a,ha,hs,hq,hK,run⟩ := scored71 P T (by decide : 0 < 2) _ cov (Or.inr (by decide)) q K
  have h0 : keys71 a 0 = k := by rw [hK]; rfl
  have h1 : keys71 a 1 = z := by rw [hK]; rfl
  have s0 : raw a.s.r.a 0 = 2 := by rw [rawEq,hq,h0,sk]
  have s1 : raw a.s.r.a 1 = -1 := by rw [rawEq,hq,h1,sz]
  refine ⟨a,⟨ha,hs,by simp [hs],by simp [hs],PiLp.single 2 ⟨0,by omega⟩ (1 : ℝ),f,μ,?_⟩,run⟩
  dsimp only
  refine ⟨he,hf,orth,sp,hq.trans eq,h0.trans (hk.trans hq.symm),h1.trans hz,hm,?_,?_,?_,
    s0,s1,?_,?_,?_,closedMeet71 a μ sp⟩
  · rwa [hq,h0,h1]
  · intro zero
    rw [rawEq,zero,inner_zero_right] at s0
    norm_num at s0
  · intro zero
    rw [rawEq,zero,inner_zero_right] at s1
    norm_num at s1
  · rwa [rawEq,rawEq,hq,h0,h1]
  · simpa only [env71,rad66,sup'_singleton,hq,h0,h1] using bad
  · simpa only [env71,rad66,sup'_singleton,hq,h0,h1] using good

/-- Attainment on a scored closed cell. The disk value is attained by the
zero-center branch before intersection with the row's previous bound. -/
def SharpRow71 (P : AttentionHubProfile H) (T : HubModel H) (s : Cuts67) : Prop :=
  let p := P.rotaryPairs
  let u := range p
  ∃ (a : HeadRow68 P (p+1) 1) (Y : Head67 p P.headDim) (hu : u ∈ a.F),
    let X := {Y with ω := P.ω}
    let live := a.cov.live u hu
    a.A = {Fin.last p} ∧ a.F = {u} ∧ X.cuts = s ∧ X.pos = 0 ∧ X.pq = 0 ∧
    X.τ u = 0 ∧ X.c u = 0 ∧ X.Q = query71 a ∧ (∀ i ∈ u, X.K i = keys71 a i) ∧
    rad66 X.k live = 1 ∧ (∀ i ∈ u, raw a.s.r.a i = 1) ∧
    U67 s P.ω 0 X.k 0 0 X.q live = √(p : ℝ) * ‖X.q‖ * 1 ∧
    U67 s P.ω 0 X.k 0 0 X.q live = (p : ℝ) * 1 ∧
    X.meet (fun _ => (p : ℝ)) u = (p : ℝ) ∧
    RotaryCell71 a u hu X (bound71 a 0 id 0) ∧
    weight (denseX a.s.r) a.Aᶜ ≤ min (closedUpper68 a.s.r.a a.F) (front (bound71 a 0 id 0) a.F) ∧
    Executed71 a T

private theorem sharpRow (P : AttentionHubProfile H) (T : HubModel H)
    (hp : 0 < P.rotaryPairs) (s : Cuts67) : SharpRow71 P T s := by
  let p := P.rotaryPairs
  let u := range p
  obtain ⟨k,q,live,rad,score,attain,val⟩ := sharpU67Cell71 s P.ω hp zero_lt_one
  let X : Head67 p P.headDim := ⟨P.rotary_le,s,P.ω,0,0,0,0,q,k,0,0⟩
  have cov : Cover {u} (range p) ({u} : Cells).card := by
    constructor <;> simp [u,p,hp.ne']
  obtain ⟨a,ha,hf,hq,hk,run⟩ := scored71 P T hp {u} cov (Or.inl (card_singleton _)) X.Q X.K
  have hu : u ∈ a.F := hf.symm ▸ mem_singleton_self _
  have sp : split66 (id : E66 P.headDim → E66 P.headDim) 0 := by intro x y; simp
  have cell := (anchorRow a 0 sp).2 u hu X hq.symm (fun i _ => congrFun hk.symm i)
  refine ⟨a,X,hu,ha,hf,rfl,rfl,rfl,rfl,rfl,hq.symm,fun i _ => congrFun hk.symm i,
    rad,?_,attain,val,?_,cell,closedMeet71 a 0 sp,run⟩
  · intro i hi
    rw [rawEq,hq,hk,Head67.Q,Head67.K,join_inner67]
    simpa [X,rotKey,rot_zero] using score i hi
  · rw [Head67.meet,dite_eq_left live]
    simp [X,rot_zero,val]

/-- The fitted direction controls the very same residual multiplier used to reprice
all heads. Both radii refer to the same fixed executable pair at every context.
The tightened fee at the last head equals the observed bias gap. This gap sets the
Bernstein threshold and the exact first separating integer sample count. -/
def Operational71 (P : AttentionHubProfile H) (ok : ready H = true) : Prop :=
  let T := canonicalModel H ok
  let j := last69 P
  ∃ (rows : HeadIdx H P → HeadRow68 P 2 1) (x : E66 P.headDim)
    (R R₀ : HeadIdx H P → Cell → ℝ),
    let A := along71 x
    let B := fun y => y - A y
    let C := fun i => charge71 (rows i) 0 A B
    let S := spike69 T (rows j).jointErr
    let f := fun i => (rows i).fee68 0 1
    ∃ (lo : ∀ i, closedUpper68 (rows i).s.r.a (rows i).F / (rows i).L ≤ C i (R i))
      (hi : ∀ i, C i (R i) ≤ (rows i).ε),
      let new := fun i => tighten71 (rows i) (C i (R i)) (lo i) (hi i)
      let g := fun i => (new i).fee68 0 1
      Distinct69 T S ∧ split66 A B ∧ (2 ≤ P.headDim → Leak71 (rows j) x) ∧
      (∀ i, 0 < ‖B (query71 (rows i))‖ ∧ C i (R₀ i) = (rows i).ε ∧
        ∀ u ∈ (rows i).F, ∀ t ∈ u, ‖B (keys71 (rows i) t)‖ ≤ R i u ∧ R i u < R₀ i u) ∧
      (1 < Fintype.card (HeadIdx H P) → ∃ k, j ≠ k ∧ (rows j).ε < (rows k).ε ∧
        f j < f k ∧ (new j).ε < (new k).ε ∧ g j < g k) ∧
      (rows j).ε = 2 ∧ (new j).ε = 1 ∧ f j = 2/3 ∧ g j = 1/2 ∧
      (∑ i, g i) < (∑ i, f i) ∧
      (2 ≤ P.headDim → ∃ a : HeadRow68 P 3 1, RowInversion71 a ∧ Executed71 a T) ∧
      (0 < P.rotaryPairs → ∀ s : Cuts67, SharpRow71 P T s) ∧
      ∀ c, Coupled68 P T S c 1 (fun i _ => f i) (fun _ => 1) rows 0 1 0 ∧
        Coupled68 P T S c 1 (fun i _ => g i) (fun _ => 1) new 0 1 0 ∧
        AtRadius69 P T S c 1 (∑ i, f i) ∧ AtRadius69 P T S c 1 (∑ i, g i) ∧
        let v : Fin H.vocab := ⟨0,P.vocab_pos⟩
        let d := evalLogits S.net c 1 v - evalLogits T.net c 1 v
        let N := Fintype.card (HeadIdx H P)
        let L := logCount71 N (1/2)
        0 < d ∧ d = g j ∧ ∀ n : ℕ, 0 < n →
          BernsteinResult71 P n (fun _ : Bool => 1/2)
            (fun _ i => if i then 3/4 else 1/4) (1/2) d (1/16) ∧
          bernCount71 L d (1/16) < 2*L/d^2 ∧
          (2 * radius71 N n (1/2) < d ↔ ⌊2*L/d^2⌋₊ + 1 ≤ n)

theorem operationalWitness71 (P : AttentionHubProfile H) (ok : ready H = true) :
    Operational71 P ok := by
  unfold Operational71
  intro T j
  let hd := (dimensions ok).2.1
  let a := row69 P hd 1 zero_lt_one
  obtain ⟨x,leak,sp,hq⟩ := fit71 P hd
  let A := along71 x
  let B := fun y => y - A y
  let q := ‖B (query71 a)‖
  change 0 < q at hq
  let y := fun i : HeadIdx H P => if i = j then (1 : ℝ) else 2
  have hy (i) : 1 ≤ y i := by unfold y; split <;> norm_num
  have hp (i) : 0 < y i := zero_lt_one.trans_le (hy i)
  have ha : a.ε = 1 := by change 1 / exp 0 = (1 : ℝ); simp
  have hz (i) : a.ε ≤ y i + 1 := by rw [ha]; linarith [hy i]
  let rows := fun i => relax71 a (y i + 1) (hz i)
  let R := fun i (_ : Cell) => log (y i) / q
  let R₀ := fun i (_ : Cell) => log (y i + 1) / q
  have less (i u) : R i u < R₀ i u :=
    div_lt_div_of_pos_right (Real.log_lt_log (hp i) (lt_add_one _)) hq
  refine ⟨rows,x,R,R₀,?_⟩
  dsimp only
  let C := fun i => charge71 (rows i) 0 A B
  have ce (i) : C i (R i) = y i := cost71 P hd x hq _ (hp i)
  have co (i) : C i (R₀ i) = (rows i).ε := cost71 P hd x hq _ (add_pos (hp i) zero_lt_one)
  have lo (i) : closedUpper68 (rows i).s.r.a (rows i).F / (rows i).L ≤ C i (R i) :=
    a.test.trans ((ha.trans_le (hy i)).trans_eq (ce i).symm)
  have hi (i) : C i (R i) ≤ (rows i).ε := (ce i).trans_le (lt_add_one _).le
  refine ⟨lo,hi,?_⟩
  let new := fun i => tighten71 (rows i) (C i (R i)) (lo i) (hi i)
  let f := fun i => (rows i).fee68 0 1
  let g := fun i => (new i).fee68 0 1
  let S := spike69 T (rows j).jointErr
  have tv (i) : (rows i).jointErr = 1/2 := (rowFacts69 P hd 1 zero_lt_one 0 1).2.1
  have pos (i) : 0 < (rows i).jointErr := by rw [tv]; norm_num
  have ff (i) : f i = τ (y i + 1) := by
    change 0 * _ + 1 * (min (tanh (‖query71 a‖ * 0 / 2)) (‖query71 a‖ * 0 / 2) + τ (y i + 1)) = _
    simp
  have gg (i) : g i = τ (y i) := by
    change 0 * _ + 1 * (min (tanh (‖query71 a‖ * 0 / 2)) (‖query71 a‖ * 0 / 2) + τ (C i (R i))) = _
    simp [ce]
  have drop (i) : g i < f i :=
    (feeTighten71 (rows i) (lo i) (hi i) (α := 0) (β := 1) le_rfl zero_le_one).2
      ((ce i).trans_lt (lt_add_one _)) (by simp)
  have ne : (univ : Finset (HeadIdx H P)).Nonempty := ⟨j,mem_univ _⟩
  refine ⟨biasWitness69 _ (pos j),sp,leak,?_,?_,?_,?_,?_,?_,
    sum_lt_sum_of_nonempty ne (fun i _ => drop i),rowInversion P T,sharpRow P T,?_⟩
  · intro i
    refine ⟨hq,co i,?_⟩
    intro u hu t ht
    have eu : u = {1} := mem_singleton.mp (show u ∈ ({{1}} : Cells) from hu)
    rw [eu] at ht
    obtain rfl := mem_singleton.mp ht
    refine ⟨?_,less i u⟩
    have hk : keys71 (rows i) 1 = 0 := rfl
    simp only [hk,along71,inner_zero_right,zero_smul,sub_zero,norm_zero]
    exact div_nonneg (log_nonneg (hy i)) hq.le
  · intro big
    obtain ⟨k,hk⟩ := Fintype.exists_ne_of_one_lt_card big j
    refine ⟨k,hk.symm,?_⟩
    change y j + 1 < y k + 1 ∧ f j < f k ∧ C j (R j) < C k (R k) ∧ g j < g k
    norm_num [ce,ff,gg,y,hk,τ]
  · change y j + 1 = 2
    norm_num [y]
  · exact (ce j).trans (by simp [y])
  · change f j = _
    norm_num [ff,y,τ]
  · change g j = _
    norm_num [gg,y,τ]
  intro c
  have hc : Coupled68 P T S c 1 (fun i _ => f i) (fun _ => 1) rows 0 1 0 := by
    refine ⟨fun _ => ⟨le_rfl,zero_le_one,le_rfl⟩,?_⟩
    apply spikeRead71 P T c 1 (pos j) (fun i => 0 * (rows i).outErr + 1 * (rows i).jointErr)
    · intro i
      simpa using (pos i).le
    · simp [j]
  have up := coupledTighten71 P T S c 1 P.headDim (fun _ => 1) rows 0 1 0
    (fun _ => 0) A B R R₀ hc (fun i u _ => (less i u).le) lo hi
  refine ⟨hc,up.2.2.2.1,?_,?_,?_⟩
  · simpa [AtRadius69] using (coupledOsc69 hc).2.2
  · simpa using up.2.2.2.2
  let v : Fin H.vocab := ⟨0,P.vocab_pos⟩
  let d := evalLogits S.net c 1 v - evalLogits T.net c 1 v
  let N := Fintype.card (HeadIdx H P)
  let L := logCount71 N (1/2)
  have ed : d = 1/2 := by
    simp [d,v,S,spike69,perturbBiasLogits,tv]
  have pd : 0 < d := by rw [ed]; norm_num
  refine ⟨pd,?_,?_⟩
  · change d = g j
    norm_num [ed,gg,y,τ]
  intro n hn
  have sample := (boolBernstein71 P n hn).2
  have cert : BernsteinResult71 P n (fun _ : Bool => 1/2)
      (fun _ i => if i then 3/4 else 1/4) (1/2) d (1/16) ∧
      bernCount71 L d (1/16) < 2*L/d^2 := by rw [ed]; exact sample
  exact ⟨cert.1,cert.2,(ucbSampleIff71 N hn pd).trans (Nat.floor_lt' hn.ne').symm⟩

/-- Each new universal clause ranges over the profile's actual read/head pairs. -/
def Bridge71 (P : AttentionHubProfile H) : Prop :=
  Bridge69 P ∧ AnchorSubspaceLaw71 P ∧ DecoupledVsCalibratedLaw71 P ∧
    SampleComplexityLaw71 P ∧ ∃ ok, Operational71 P ok

theorem universalAnisotropicBridge71 (H : HubSpec) (ok : ready H = true) (P : AttentionHubProfile H) :
    Bridge71 P :=
  ⟨universalCalibrationBridge69 H ok P, anchorLaw P, navigationLaw P, sampleLaw P,
    ok, operationalWitness71 P ok⟩

theorem eightAnisotropicOutlierBridge (H : HubSpec) (hf : H ∈ family8) :
    Bridge71 (profile8 H hf) :=
  universalAnisotropicBridge71 H (family8_ready H hf) _

/-- Family size, reference planes, exact inflation, rescue divisor, UCB factor,
Bernstein ratio scale, linear denominator and inherited wide-cell slack. -/
def policyTuple71 : ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ :=
  (family8.length,64,8,2,2,4,3,policyTuple66.2.2.2.2.2)

theorem policyLedger71 : policyTuple71 = (8,64,8,2,2,4,3,0) := rfl

theorem policyCertCoupling71 :
    family8.length = policyTuple71.1 ∧
    (∀ H, ∀ hf : H ∈ family8, Bridge71 (profile8 H hf)) ∧
    √(policyTuple71.2.1 : ℝ) = policyTuple71.2.2.1 ∧
    (∀ (s : Cuts67) (ω : Fin policyTuple71.2.1 → ℝ) (R : ℝ), 0 < R →
      let p := policyTuple71.2.1
      ∃ (k : ℕ → E66 (p+p)) (q : E66 (p+p)) (hu : (range p).Nonempty),
        rad66 k hu = R ∧ (∀ i ∈ range p, inner ℝ q (k i) = R) ∧
        U67 s ω 0 k 0 0 q hu = (policyTuple71.2.2.1 : ℝ) * ‖q‖ * R) ∧
    (∀ {d r : ℕ} {A : E66 d → E66 r} {B : E66 d → E66 d}, split66 A B →
      ∀ (q c : E66 d) (k : ℕ → E66 d) {u v : Cell} (hu : u.Nonempty) (hv : v.Nonempty)
        {i : ℕ}, i ∈ u → ∀ m : ℝ, (∀ j ∈ v, inner ℝ q (k j) ≤ m) →
        ‖B q‖ * rad66 (fun j => B (k j - c)) hv <
          (inner ℝ q (k i) - m) / policyTuple71.2.2.2.1 →
        env71 A B q c k hv < inner ℝ q (k i) ∧ inner ℝ q (k i) ≤ env71 A B q c k hu) ∧
    (∀ (N n : ℕ) (δ g : ℝ), 0 < n → 0 < g →
      (2 * radius71 N n δ < g ↔ (policyTuple71.2.2.2.2.1 : ℝ) * logCount71 N δ / g^2 < n)) ∧
    (∀ L g v : ℝ, 0 < L → 0 < g → 0 ≤ v → v + g/6 < 1/4 →
      bernCount71 L g v = (policyTuple71.2.2.2.2.2.1 : ℝ) *
        (v + (g/2)/policyTuple71.2.2.2.2.2.2.1) * (2*L/g^2)) ∧
    ∀ {H : HubSpec} {P : AttentionHubProfile H} {n b : ℕ} (a : HeadRow68 P n b),
      ∀ u ∈ a.F, a.s.r.C u = (policyTuple71.2.2.2.2.2.2.2 : ℝ) := by
  rw [policyLedger71]
  norm_num only [Nat.cast_ofNat, Nat.cast_zero]
  refine ⟨rfl, eightAnisotropicOutlierBridge, plane64Witness71.1, ?_, ?_, ?_, ?_, ?_⟩
  · intro s ω R hr
    obtain ⟨k,q,hu,hk,hs,he,_⟩ := sharpU67Cell71 s ω (by decide) hr
    norm_num only [Nat.cast_ofNat, plane64Witness71.1] at he
    exact ⟨k,q,hu,hk,hs,he⟩
  · intro d r A B h q c k u v hu hv i hi m cap gap
    exact calibratedRescueThreshold71 h q c k hu hv hi cap gap
  · exact fun N _ _ _ hn hg => ucbSampleIff71 N hn hg
  · intro L g v hl hg _ hv
    rw [(bernsteinSampleRatio71 hl hg hv).1]
    ring
  · intro H P n b a u hu
    simpa [policyLedger66] using a.slack u hu

end
end Chord.V80.AnisotropicOutlierEnvelope
