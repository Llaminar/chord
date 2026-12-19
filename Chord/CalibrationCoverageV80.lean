/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/
-- Chord v8.0 Module #43. Necessary and sufficient finite calibration and evaluation coverage.
import Mathlib.Analysis.Matrix.PosDef
import Chord.UnifiedRepresentationAndSkillTransportV73
import Chord.UniversalParetoHubV80
import Chord.MinimaxVocabCoverageV80
import Chord.ZeroShotFailureTaxonomyAndIterationV80

/-!
The certificate quantifies over independent nonnegative costs and quadratic probes.
The terminal KL bound additionally checks local source envelopes for a given execution.
Structural readiness gives access to the theorem. Measured coverage is run-specific.
-/

namespace Chord.V80.CalibrationCoverage
noncomputable section
open Finset Real Chord Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V73
open Vocab OneShotQwen35 UnifiedRep Sub5
open Chord.V80.ParetoHub Chord.V80.MinimaxVocab Chord.V80.FailureTaxonomy
open scoped ComplexOrder
variable {n d m : ℕ}

/- Coverage as an exact comparison of three independent test families. -/
/-- Loewner / quadratic-form dominance: `xᵀ Q x ≤ k (xᵀ P x) + e ‖x‖₂²` for all `x`. -/
def Dom (P Q : Rect d d) (k e : ℝ) : Prop :=
  ∀ x, quad Q x ≤ k * quad P x + e * normSq x

theorem traceRows (G : Rect d d) (D : Rect m d) :
    (D * G * D.transpose).trace = ∑ i, quad G (D i) := by
  rw [Matrix.mul_assoc]
  refine sum_congr rfl fun i _ => ?_
  simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply, quad,
    Matrix.mulVec, dotProduct]

theorem traceTransfer (P Q : Rect d d) (k e : ℝ) (h : Dom P Q k e) (D : Rect m d) :
    (D * Q * D.transpose).trace ≤
    k * (D * P * D.transpose).trace + e * frobSqRect D := by
  rw [traceRows, traceRows, frobSqRect, frobInner, mul_sum, mul_sum, ← sum_add_distrib]
  exact sum_le_sum fun i _ => by simpa only [normSq, sq] using h (D i)

theorem traceIff (P Q : Rect d d) (k e : ℝ) :
    Dom P Q k e ↔ ∀ (r : ℕ) (D : Rect r d), (D * Q * D.transpose).trace ≤
      k * (D * P * D.transpose).trace + e * frobSqRect D := by
  refine ⟨fun h _ => traceTransfer P Q k e h, fun h x => ?_⟩
  simpa [show (Matrix.of fun _ : Fin 1 => x) 0 = x from rfl, traceRows, frobSqRect, frobInner, normSq, sq] using
    h 1 (Matrix.of fun _ => x)

theorem rayleighLeast (Q M L Li U : Rect d d) (a : RVec d) (j : Fin d)
    (hl : L.transpose * M * L = 1) (hr : L * Li = 1)
    (hu : U.transpose * U = 1)
    (he : (L.transpose * Q * L) * U = U * Matrix.diagonal a)
    (hm : ∀ i, a i ≤ a j) :
    IsGreatest {r | ∃ x, x ≠ 0 ∧ quad Q x / quad M x = r} (a j) ∧
    IsLeast {k | Dom M Q k 0} (a j) := by
  obtain ⟨h, hx, hv⟩ := whitenedRayleigh Q M L Li U a j hl hr hu he hm
  refine ⟨⟨⟨_, hx, hv⟩, ?_⟩, ⟨?_, ?_⟩⟩
  · rintro _ ⟨x, hne, rfl⟩
    exact (h x hne).2
  · intro x
    by_cases hn : x = 0
    · simp [hn, quad]
    simpa using (div_le_iff₀ (h x hn).1).mp (h x hn).2
  · intro k hk
    rw [← hv]
    exact (div_le_iff₀ (h _ hx).1).mpr (by simpa using hk _)

theorem massIff (p q : RVec n) (k : ℝ) :
    (∀ i, q i ≤ k * p i) ↔ ∀ c : RVec n, (∀ i, 0 ≤ c i) → pay q c ≤ k * pay p c := by
  constructor
  · intro h c hc
    rw [pay, pay, mul_sum]
    exact sum_le_sum fun i _ => by
      simpa only [mul_assoc] using mul_le_mul_of_nonneg_right (h i) (hc i)
  · intro h i
    simpa [pay] using h (fun j => if j = i then 1 else 0)
      (fun j => by split <;> norm_num)

variable {b c l : ℕ}

/-- Relative coverage of vocabulary cells, feature directions, and prefix states. -/
def ThreeFactors (v w : RVec c) (P Q : Fin l → Rect d d)
    (p q : RVec b) (a r : ℝ) (k e : RVec l) : Prop :=
  (∀ i, w i ≤ a * v i) ∧ (∀ j, Dom (P j) (Q j) (k j) (e j)) ∧ ∀ i, q i ≤ r * p i

/-- Joint transfer for nonnegative vocabulary and prefix costs and arbitrary real feature probes. -/
def AllTests (v w : RVec c) (P Q : Fin l → Rect d d)
    (p q : RVec b) (a r : ℝ) (k e : RVec l) : Prop :=
  ∀ (f : RVec c) (g : RVec b) (x : Fin l → RVec d),
    (∀ i, 0 ≤ f i) → (∀ i, 0 ≤ g i) →
    pay w f + (∑ j, quad (Q j) (x j)) + pay q g ≤
    a * pay v f + (∑ j, (k j * quad (P j) (x j) + e j * normSq (x j))) + r * pay p g

theorem coverageIff (v w : RVec c) (P Q : Fin l → Rect d d)
    (p q : RVec b) (a r : ℝ) (k e : RVec l) :
    ThreeFactors v w P Q p q a r k e ↔ AllTests v w P Q p q a r k e := by
  constructor
  · rintro ⟨hv, hd, hb⟩ f g x hf hg
    exact add_le_add (add_le_add ((massIff v w a).mp hv f hf)
      (sum_le_sum fun j _ => hd j (x j))) ((massIff p q r).mp hb g hg)
  intro h
  refine ⟨(massIff _ _ _).mpr ?_, ?_, (massIff _ _ _).mpr ?_⟩
  · intro f hf
    simpa [quad, normSq, pay] using h f 0 0 hf (by simp)
  · intro j x
    have ht := h 0 0 (fun i => if i = j then x else 0) (by simp) (by simp)
    rw [sum_eq_single j, sum_eq_single j] at ht
    · simpa [pay] using ht
    · intro i _ hij
      simp [hij, quad, normSq]
    · simp
    · intro i _ hij
      simp [hij, quad]
    · simp
  · intro g hg
    simpa [quad, normSq, pay] using h 0 g 0 (by simp) hg

/- Rank-one innovation. -/
open Matrix in
theorem ridgeSPD (G : Rect d d) (h : PSD G) {μ : ℝ} (hμ : 0 < μ) :
    (G + μ • (1 : Rect d d)).PosDef := by
  rw [add_comm]
  apply (PosDef.one.smul hμ).add_posSemidef
  rw [posSemidef_iff_dotProduct_mulVec]
  exact ⟨by rw [IsHermitian, conjTranspose_eq_transpose_of_trivial]; exact h.1,
    fun x => by simpa [quad] using h.2 x⟩

/-- Mahalanobis leverage score `xᵀ M⁻¹ x` of vector `x` relative to information matrix `M`. -/
def lev (M : Rect d d) (x : RVec d) := quad M⁻¹ x

theorem leverageNN {M : Rect d d} (hm : M.PosDef) (x : RVec d) :
    0 ≤ lev M x := by
  simpa [lev, quad] using hm.inv.posSemidef.dotProduct_mulVec_nonneg x

open Matrix in
theorem rankOneDet {M : Rect d d} (hm : M.PosDef) (x : RVec d) :
    (M + vecMulVec x x).det = M.det * (1 + lev M x) := by
  let y := M⁻¹.mulVec x
  have hy : M.mulVec y = x := by
    dsimp [y]
    rw [mulVec_mulVec, mul_nonsing_inv M (isUnit_iff_ne_zero.mpr
      hm.det_pos.ne'), one_mulVec]
  have hd : (1 + vecMulVec y x).det = 1 + lev M x := by
    rw [vecMulVec_eq Unit, det_one_add_mul_comm, det_unique, Matrix.add_apply, one_apply_eq]
    rfl
  rw [← hd, ← det_mul, Matrix.mul_add, Matrix.mul_one, mul_vecMulVec, hy]

open Matrix in
theorem innovation {M : Rect d d} (hm : M.PosDef) (x : RVec d) :
    log (M + vecMulVec x x).det - log M.det = log (1 + lev M x) := by
  have := leverageNN hm x
  rw [rankOneDet hm, log_mul hm.det_pos.ne' (by positivity)]
  ring

open Matrix in
theorem shermanMorrison {M : Rect d d} (hm : M.PosDef) (x : RVec d) :
    let y := M⁻¹.mulVec x
    (M + vecMulVec x x)⁻¹ = M⁻¹ - (1 + lev M x)⁻¹ • vecMulVec y y := by
  intro y
  have hi := mul_nonsing_inv M (isUnit_iff_ne_zero.mpr hm.det_pos.ne')
  have hy : M.mulVec y = x := by dsimp [y]; rw [mulVec_mulVec, hi, one_mulVec]
  have hz : vecMul x M⁻¹ = y := by
    rw [← mulVec_transpose, hm.inv.isHermitian.isSymm.eq]
  have hn := leverageNN hm x
  have hp : 1 + lev M x ≠ 0 := by positivity
  apply inv_eq_right_inv
  rw [Matrix.mul_sub, Matrix.mul_smul, Matrix.add_mul, hi, vecMulVec_mul, hz,
    Matrix.add_mul, mul_vecMulVec, hy, vecMulVec_mul_vecMulVec, vecMulVec_smul]
  change 1 + vecMulVec x y - (1 + lev M x)⁻¹ •
    (vecMulVec x y + lev M x • vecMulVec x y) = 1
  rw [show vecMulVec x y + lev M x • vecMulVec x y =
    (1 + lev M x) • vecMulVec x y by rw [add_smul, one_smul],
    inv_smul_smul₀ hp, add_sub_cancel_right]

open Matrix in
theorem inverseOrder {A B : Rect d d} (ha : A.PosDef) (hb : B.PosDef)
    (h : ∀ v, quad A v ≤ quad B v) (x : RVec d) : lev B x ≤ lev A x := by
  let y := A⁻¹.mulVec x
  let z := B⁻¹.mulVec x
  have hy : A.mulVec y = x := by
    dsimp [y]
    rw [mulVec_mulVec, mul_nonsing_inv _ (isUnit_iff_ne_zero.mpr ha.det_pos.ne'), one_mulVec]
  have hz : B.mulVec z = x := by
    dsimp [z]
    rw [mulVec_mulVec, mul_nonsing_inv _ (isUnit_iff_ne_zero.mpr hb.det_pos.ne'), one_mulVec]
  have hn := ha.posSemidef.dotProduct_mulVec_nonneg (y - z)
  have he : y ⬝ᵥ A.mulVec z = x ⬝ᵥ z := by
    rw [dotProduct_mulVec, ← mulVec_transpose, ha.isHermitian.isSymm.eq, hy]
  have hh := h z
  unfold quad at hh
  rw [hz, dotProduct_comm z x] at hh
  rw [star_trivial, mulVec_sub, hy, sub_dotProduct, dotProduct_sub, dotProduct_sub,
    he, dotProduct_comm z x, dotProduct_comm y x] at hn
  change x ⬝ᵥ z ≤ x ⬝ᵥ y
  linarith

theorem diminishing {A B : Rect d d} (ha : A.PosDef) (hb : B.PosDef)
    (h : ∀ v, quad A v ≤ quad B v) (x : RVec d) :
    log (B + Matrix.vecMulVec x x).det - log B.det ≤
      log (A + Matrix.vecMulVec x x).det - log A.det := by
  have := leverageNN hb x
  rw [innovation ha, innovation hb]
  exact log_le_log (by positivity) (by linarith [inverseOrder ha hb h x])

/- Construct the whitening witnesses used in UR15. -/
open Matrix in
theorem realBasis {A : Rect d d} (h : A.IsHermitian) :
    ∃ U : Rect d d, U.transpose * U = 1 ∧ A * U = U * diagonal h.eigenvalues := by
  let U : Rect d d := h.eigenvectorUnitary
  have hu : U.transpose * U = 1 := by
    simpa only [Matrix.star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial]
      using Unitary.coe_star_mul_self h.eigenvectorUnitary
  refine ⟨U, hu, ?_⟩
  have he : A = U * diagonal h.eigenvalues * U.transpose := by
    simpa [Unitary.conjStarAlgAut_apply, U, Matrix.star_eq_conjTranspose,
      conjTranspose_eq_transpose_of_trivial, Function.comp_def] using h.spectral_theorem
  calc
    _ = U * diagonal h.eigenvalues * U.transpose * U := congrArg (· * U) he
    _ = _ := by rw [Matrix.mul_assoc, hu, Matrix.mul_one]

open Matrix in
theorem whitening {M : Rect d d} (hm : M.PosDef) :
    ∃ L Li : Rect d d, L.transpose * M * L = 1 ∧ L * Li = 1 := by
  let a := hm.isHermitian.eigenvalues
  obtain ⟨U, hu, he⟩ := realBasis hm.isHermitian
  have hu' := mul_eq_one_comm.mp hu
  let s : RVec d := fun i => √(a i)
  let t : RVec d := fun i => (s i)⁻¹
  have hs (i) : 0 < s i := sqrt_pos.mpr (hm.eigenvalues_pos i)
  have ht : (fun i => t i * s i) = (fun _ => (1 : ℝ)) :=
    funext fun i => inv_mul_cancel₀ (hs i).ne'
  have ha : (fun i => t i * (a i * t i)) = (fun _ => (1 : ℝ)) := by
    funext i
    change (s i)⁻¹ * (a i * (s i)⁻¹) = 1
    have hsq : s i ^ 2 = a i := sq_sqrt (hm.eigenvalues_pos i).le
    rw [← hsq]
    field_simp [(hs i).ne']
  refine ⟨U * diagonal t, diagonal s * U.transpose, ?_, ?_⟩
  · have hd : (diagonal t).transpose = diagonal t := by simp
    rw [transpose_mul, hd, Matrix.mul_assoc, ← Matrix.mul_assoc M, he,
      Matrix.mul_assoc U, ← Matrix.mul_assoc, Matrix.mul_assoc _ U.transpose U,
      hu, Matrix.mul_one, diagonal_mul_diagonal, diagonal_mul_diagonal, ha, diagonal_one]
  · rw [← Matrix.mul_assoc, Matrix.mul_assoc U, diagonal_mul_diagonal, ht,
      diagonal_one, Matrix.mul_one, hu']

open Matrix in
theorem generalizedMaximum (hd : 0 < d) {P Q : Rect d d} (hp : PSD P) (hq : PSD Q)
    {μ : ℝ} (hμ : 0 < μ) :
    let M := P + μ • (1 : Rect d d)
    ∃ L : Rect d d, ∃ h : (L.transpose * Q * L).IsHermitian, ∃ j,
      L.transpose * M * L = 1 ∧ (∀ i, h.eigenvalues i ≤ h.eigenvalues j) ∧
      IsGreatest {r | ∃ x, x ≠ 0 ∧ quad Q x / quad M x = r} (h.eigenvalues j) ∧
      IsLeast {k | Dom M Q k 0} (h.eigenvalues j) := by
  intro M
  obtain ⟨L, Li, hl, hr⟩ := whitening (ridgeSPD P hp hμ)
  have h : (L.transpose * Q * L).IsHermitian := by
    rw [isHermitian_iff_isSymm, IsSymm, transpose_mul, transpose_mul,
      transpose_transpose, hq.1.eq, Matrix.mul_assoc]
  obtain ⟨U, hu, he⟩ := realBasis h
  obtain ⟨j, _, hj⟩ := exists_max_image univ h.eigenvalues ⟨⟨0,hd⟩, mem_univ _⟩
  have hm := fun i => hj i (mem_univ _)
  exact ⟨L, h, j, hl, hm, rayleighLeast Q M L Li U h.eigenvalues j hl hr hu he hm⟩

theorem logDetUpper {M : Rect d d} (hm : M.PosDef)
    {s : ℝ} (hs : 0 < s) (ht : M.trace ≤ d * s) : log M.det ≤ d * log s := by
  let a := hm.isHermitian.eigenvalues
  have ha : ∀ i, 0 < a i := hm.eigenvalues_pos
  have htr : ∑ i, a i ≤ d * s := by
    simpa [a, hm.isHermitian.trace_eq_sum_eigenvalues] using ht
  have hd : M.det = ∏ i, a i := by simpa [a] using hm.isHermitian.det_eq_prod_eigenvalues
  have h := sum_le_sum (s := univ) fun i _ =>
    log_le_sub_one_of_pos (div_pos (ha i) hs)
  simp_rw [log_div (ha _).ne' hs.ne'] at h
  rw [sum_sub_distrib, sum_sub_distrib, ← sum_div] at h
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at h
  rw [hd, log_prod (fun i _ => (ha i).ne')]
  linarith [(div_le_iff₀ hs).mpr htr]

open Matrix in
theorem potential (hd : 0 < d) {μ B : ℝ} (hμ : 0 < μ) (T : ℕ)
    (M : ℕ → Rect d d) (h : ℕ → RVec d)
    (h0 : M 0 = μ • (1 : Rect d d))
    (hu : ∀ t < T, M (t+1) = M t + vecMulVec (h t) (h t))
    (hn : ∀ t < T, normSq (h t) ≤ B ^ 2) :
    (∑ t ∈ range T, log (1 + lev (M t) (h t))) = log (M T).det - d * log μ ∧
    log (M T).det - d * log μ ≤ d * log (1 + T * B ^ 2 / (d * μ)) := by
  have hh (t : ℕ) (ht : t ≤ T) :
      (M t).PosDef ∧ (M t).trace ≤ d * μ + t * B ^ 2 := by
    induction t with
    | zero =>
      rw [h0]
      exact ⟨PosDef.one.smul hμ, by simp [mul_comm]⟩
    | succ t ih =>
      obtain ⟨hp, htr⟩ := ih (by omega)
      rw [hu t ht]
      refine ⟨hp.add_posSemidef (by simpa using posSemidef_vecMulVec_self_star (h t)), ?_⟩
      rw [trace_add, trace_vecMulVec, Nat.cast_succ]
      have hz : h t ⬝ᵥ h t ≤ B ^ 2 := by simpa [dotProduct, normSq, sq] using hn t ht
      linarith
  constructor
  · have g := sum_range_sub (fun t => log (M t).det) T
    rw [h0, det_smul, det_one, mul_one, Fintype.card_fin, log_pow] at g
    rw [← g]
    refine sum_congr rfl fun t ht => ?_
    rw [hu t (mem_range.mp ht), innovation (hh t (mem_range.mp ht).le).1]
  · let s := 1 + T * B ^ 2 / (d * μ)
    have hs : 0 < s := by unfold s; positivity
    have hd' : (d : ℝ) ≠ 0 := by positivity
    have ht : (M T).trace ≤ d * (μ * s) := by
      rw [show (d : ℝ) * (μ * s) = d * μ + T * B ^ 2 by
        unfold s
        field_simp]
      exact (hh T le_rfl).2
    have hl := logDetUpper (hh T le_rfl).1 (mul_pos hμ hs) ht
    rw [log_mul hμ.ne' hs.ne'] at hl
    change _ ≤ d * log s
    linarith

theorem highCount (T : ℕ) (x : ℕ → ℝ) (hx : ∀ t < T, 0 ≤ x t)
    {δ U : ℝ} (hδ : 0 < δ) (hu : ∑ t ∈ range T, log (1 + x t) ≤ U) :
    ((range T).filter fun t => δ ≤ x t).card ≤ U / log (1 + δ) := by
  rw [le_div_iff₀ (log_pos (by linarith : 1 < 1 + δ))]
  let S := (range T).filter fun t => δ ≤ x t
  calc
    _ = ∑ _t ∈ S, log (1 + δ) := by simp [S]
    _ ≤ ∑ t ∈ S, log (1 + x t) := sum_le_sum fun t ht =>
      log_le_log (by positivity) (add_le_add_right (mem_filter.mp ht).2 _)
    _ ≤ _ := le_trans (sum_le_sum_of_subset_of_nonneg (filter_subset _ _)
      (fun t ht _ => log_nonneg (by linarith [hx t (mem_range.mp ht)]))) hu

/- A normalized convex mixture and an explicit PSD tail. -/
theorem tailBound {A : Rect d d} (ha : PSD A) (x : RVec d) :
    quad A x ≤ A.trace * normSq x := by
  let F := normSq x • (1 : Rect d d) - Matrix.vecMulVec x x
  have hF : F.transpose = F := by
    simp [F, Matrix.transpose_vecMulVec]
  have hh : F * F = normSq x • F := by
    have he : x ⬝ᵥ x = normSq x := by simp [dotProduct, normSq, sq]
    dsimp [F]
    rw [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.smul_mul,
      Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_one, Matrix.one_mul,
      Matrix.mul_smul, Matrix.mul_one, Matrix.vecMulVec_mul_vecMulVec, he, Matrix.vecMulVec_smul,
      sub_self, sub_zero, smul_sub]
  have ht : 0 ≤ (F * A * F.transpose).trace := by
    rw [traceRows]
    exact sum_nonneg fun i _ => ha.2 _
  rw [hF, Matrix.trace_mul_cycle, hh, Matrix.smul_mul, Matrix.trace_smul,
    smul_eq_mul] at ht
  have ht' : (F * A).trace = normSq x * A.trace - quad A x := by
    dsimp [F]
    rw [Matrix.sub_mul, Matrix.smul_mul, Matrix.one_mul, Matrix.trace_sub,
      Matrix.trace_smul, smul_eq_mul, Matrix.vecMulVec_mul, Matrix.trace_vecMulVec,
      quad, Matrix.dotProduct_mulVec, dotProduct_comm]
  rw [ht'] at ht
  by_cases hx : normSq x = 0
  · have hz : x = 0 := by
      funext i
      have hle := single_le_sum (s := univ) (f := fun j => x j ^ 2)
        (fun j _ => sq_nonneg _) (mem_univ i)
      change x i ^ 2 ≤ normSq x at hle
      change x i = 0
      nlinarith
    simp [hz, quad, normSq]
  have hp : 0 < normSq x := lt_of_le_of_ne (sum_nonneg fun i _ => sq_nonneg _) (Ne.symm hx)
  rw [mul_comm A.trace]
  exact sub_nonneg.mp (nonneg_of_mul_nonneg_right ht hp)

theorem coneTransfer (M Q A : Rect d d) (C : Fin n → Rect d d)
    (w : RVec n) (hw : simplex w) {δ τ : ℝ}
    (hc : ∀ j, Dom M (C j) δ 0)
    (ha : PSD A) (ht : A.trace ≤ τ)
    (hq : ∀ x, quad Q x ≤ quad M x + (∑ j, w j * quad (C j) x) + quad A x) :
    Dom M Q (1 + δ) τ := by
  intro x
  have h : (∑ j, w j * quad (C j) x) ≤ δ * quad M x := by
    calc
      _ ≤ ∑ j, w j * (δ * quad M x) := sum_le_sum fun j _ =>
        mul_le_mul_of_nonneg_left (by simpa using hc j x) (hw.1 j)
      _ = _ := by rw [← sum_mul, hw.2, one_mul]
  have he := (tailBound ha x).trans (mul_le_mul_of_nonneg_right ht
    (show 0 ≤ normSq x from sum_nonneg fun _ _ => sq_nonneg _))
  linarith [hq x]

/- Cardinality greedy recurrence. -/
theorem greedyRate (k : ℕ) (hk : 0 < k) (F : ℕ → ℝ) (opt : ℝ)
    (ho : 0 ≤ opt) (hz : F 0 = 0)
    (step : ∀ t < k, opt - F t ≤ k * (F (t + 1) - F t)) :
    (1 - exp (-1)) * opt ≤ F k := by
  have hp : (0 : ℝ) < k := by positivity
  let q : ℝ := 1 - 1 / k
  have hq : 0 ≤ q := sub_nonneg.mpr ((div_le_iff₀ hp).mpr (by
    rw [one_mul]
    exact_mod_cast hk))
  have h (n : ℕ) (hn : n ≤ k) : opt - F n ≤ q ^ n * opt := by
    induction n with
    | zero => simp [hz]
    | succ t ih =>
      rw [pow_succ', mul_assoc]
      refine le_trans ?_ (mul_le_mul_of_nonneg_left (ih (by omega)) hq)
      have hh := (div_le_iff₀ hp).mpr (by linarith [step t hn] :
        opt - F t ≤ (F (t+1) - F t) * k)
      unfold q
      rw [sub_mul, one_mul, div_mul_eq_mul_div, one_mul]
      linarith
  have he : q ^ k ≤ exp (-1) := by
    have hb : q ≤ exp (-(1 / k : ℝ)) := by
      unfold q
      linarith [add_one_le_exp (-(1 / k : ℝ))]
    have ht := pow_le_pow_left₀ hq hb k
    rw [← exp_nat_mul, show (k : ℝ) * -(1 / k : ℝ) = -1 by field_simp] at ht
    exact ht
  linarith [h k le_rfl, mul_le_mul_of_nonneg_right he ho]

/- D-optimal selection over a finite, labelled catalogue. -/
variable {ι : Type} [DecidableEq ι]

/-- Information matrix `B + ∑_{i ∈ S} x_i x_iᵀ` accumulated over selected catalogue subset `S`. -/
def info (B : Rect d d) (x : ι → RVec d) (S : Finset ι) :=
  B + ∑ i ∈ S, Matrix.vecMulVec (x i) (x i)

/-- D-optimal log-determinant information gain `log det(info B x S) - log det(B)`. -/
def gain (B : Rect d d) (x : ι → RVec d) (S : Finset ι) :=
  log (info B x S).det - log B.det

theorem infoInsert (B : Rect d d) (x : ι → RVec d) (S : Finset ι) (i : ι) (h : i ∉ S) :
    info B x (insert i S) = info B x S + Matrix.vecMulVec (x i) (x i) := by
  unfold info
  rw [sum_insert h, add_comm (Matrix.vecMulVec _ _), add_assoc]

omit [DecidableEq ι] in
theorem infoPD {B : Rect d d} (hb : B.PosDef) (x : ι → RVec d) (S : Finset ι) :
    (info B x S).PosDef := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa [info] using hb
  | @insert i S hi ih =>
    rw [infoInsert B x S i hi]
    exact ih.add_posSemidef (by simpa using Matrix.posSemidef_vecMulVec_self_star (x i))

omit [DecidableEq ι] in
theorem infoOrder (B : Rect d d) (x : ι → RVec d) (S T : Finset ι) (hst : S ⊆ T)
    (v : RVec d) : quad (info B x S) v ≤ quad (info B x T) v := by
  classical
  have hh : ∀ U : Finset ι, quad (info B x U) v =
      quad B v + ∑ i ∈ U, quad (Matrix.vecMulVec (x i) (x i)) v := by
    intro U
    induction U using Finset.induction_on with
    | empty => simp [info]
    | @insert i s hi ih =>
      rw [infoInsert _ _ _ _ hi, sum_insert hi, add_comm (quad _ v) (∑ j ∈ s, _),
        ← add_assoc, ← ih]
      simp only [quad, Matrix.add_mulVec, dotProduct_add]
  rw [hh, hh]
  apply add_le_add le_rfl
  apply sum_le_sum_of_subset_of_nonneg hst
  intro i _ _
  simpa [quad] using (Matrix.posSemidef_vecMulVec_self_star (x i)).dotProduct_mulVec_nonneg v

theorem submodular {B : Rect d d} (hb : B.PosDef) (x : ι → RVec d)
    (S T : Finset ι) (hst : S ⊆ T) (i : ι) (hi : i ∉ T) :
    0 ≤ gain B x (insert i T) - gain B x T ∧
    gain B x (insert i T) - gain B x T ≤ gain B x (insert i S) - gain B x S := by
  have hu : i ∉ S := fun h => hi (hst h)
  unfold gain
  rw [infoInsert _ _ _ _ hi, infoInsert _ _ _ _ hu, sub_sub_sub_cancel_right,
    sub_sub_sub_cancel_right]
  refine ⟨?_, diminishing (infoPD hb x S) (infoPD hb x T) (infoOrder B x S T hst) (x i)⟩
  rw [innovation (infoPD hb x T)]
  exact log_nonneg (le_add_of_nonneg_right (leverageNN (infoPD hb x T) _))

omit [DecidableEq ι] in
theorem monotoneGain {B : Rect d d} (hb : B.PosDef) (x : ι → RVec d) :
    Monotone (gain B x) := by
  classical
  intro S T hst
  have hh (U : Finset ι) : gain B x S ≤ gain B x (U ∪ S) := by
    induction U using Finset.induction_on with
    | empty => simp
    | @insert i U hi ih =>
      rw [insert_union]
      by_cases hu : i ∈ U ∪ S
      · rwa [insert_eq_of_mem hu]
      exact ih.trans (sub_nonneg.mp (submodular hb x _ _ (Subset.refl _) i hu).1)
  simpa [union_eq_left.mpr hst] using hh T

/-- Nemhauser–Wolsey `(1 - e⁻¹)` greedy approximation guarantee for D-optimal log-det selection
(establishes the classical `(1 - exp (-1))` constant-factor approximation ratio against any
cardinality-`k` reference subset `O`, not exact combinatorial optimality). -/
theorem greedyOptimal {B : Rect d d} (hb : B.PosDef) (x : ι → RVec d)
    (k : ℕ) (hk : 0 < k) (S : ℕ → Finset ι) (O : Finset ι) (ho : O.card ≤ k)
    (hz : S 0 = ∅) (hg : ∀ t < k, ∃ i ∉ S t, S (t+1) = insert i (S t) ∧
      ∀ j ∉ S t, gain B x (insert j (S t)) ≤ gain B x (S (t+1))) :
    (1 - exp (-1)) * gain B x O ≤ gain B x (S k) := by
  have he : gain B x ∅ = 0 := by simp [gain, info]
  have hm := monotoneGain hb x
  apply greedyRate k hk (fun t => gain B x (S t)) _
    (he ▸ hm (empty_subset O)) (by rw [hz, he])
  intro t ht
  obtain ⟨i, hi, hstep, hbest⟩ := hg t ht
  let a := gain B x (S (t+1)) - gain B x (S t)
  have ha : 0 ≤ a := by
    unfold a
    rw [hstep]
    exact (submodular hb x _ _ (Subset.refl _) i hi).1
  have hh (U : Finset ι) : gain B x (U ∪ S t) - gain B x (S t) ≤ U.card * a := by
    induction U using Finset.induction_on with
    | empty => simp
    | @insert j U hj ih =>
      rw [insert_union, card_insert_of_notMem hj, Nat.cast_add, Nat.cast_one]
      by_cases hu : j ∈ U ∪ S t
      · rw [insert_eq_of_mem hu]
        linarith
      have h₁ := (submodular hb x (S t) (U ∪ S t) subset_union_right j hu).2
      have h₂ := hbest j (fun h => hu (mem_union_right U h))
      unfold a at *
      linarith
  exact le_trans (sub_le_sub (hm (show O ⊆ O ∪ S t from subset_union_left)) le_rfl)
    ((hh O).trans (mul_le_mul_of_nonneg_right (by exact_mod_cast ho) ha))

/- Positive finite probability laws. -/
theorem eventPinsker (p q : RVec n) (hp : prob p) (hq : prob q) (S : Finset (Fin n)) :
    |(∑ i ∈ S, p i) - ∑ i ∈ S, q i| ≤ (∑ i, |p i - q i|) / 2 ∧
    (∑ i, |p i - q i|) / 2 ≤ √(divg p q / 2) := by
  have hs := abs_sum_le_sum_abs (fun i => p i - q i) S
  have ht := abs_sum_le_sum_abs (fun i => p i - q i) Sᶜ
  have hz : ∑ i ∈ Sᶜ, (p i - q i) = -(∑ i ∈ S, (p i - q i)) := by
    apply eq_neg_of_add_eq_zero_left
    rw [add_comm, sum_add_sum_compl, sum_sub_distrib, hp.2, hq.2, sub_self]
  rw [hz, abs_neg] at ht
  have hu := sum_add_sum_compl S (fun i => |p i - q i|)
  have hv := draftToken p q hp hq
  rw [← sum_sub_distrib]
  exact ⟨by linarith, by linarith [hv.1, (le_max_right _ _).trans hv.2.1]⟩

/-- Each level of the tree may have a different number of nodes. -/
theorem trajectoryChain (N : ℕ) (size : ℕ → ℕ)
    (p q : (t : ℕ) → RVec (size t))
    (f : (t : ℕ) → Fin (size (t+1)) → Fin (size t))
    (root : p 0 = q 0)
    (hp : ∀ t ≤ N, prob (p t)) (hq : ∀ t ≤ N, prob (q t))
    (hs : ∀ t < N, Function.Surjective (f t))
    (ht : ∀ t < N, mass (f t) (p (t+1)) = p t)
    (hu : ∀ t < N, mass (f t) (q (t+1)) = q t) :
    divg (p N) (q N) =
      ∑ t ∈ range N, ∑ j, p t j * condCellKL (f t) (p (t+1)) (q (t+1)) j := by
  have hz : divg (p 0) (q 0) = 0 := by
    rw [root, divg]
    refine sum_eq_zero fun i _ => ?_
    rw [div_self ((hq 0 (Nat.zero_le _)).1 i).ne', log_one, mul_zero]
  have hh := sum_range_sub (fun t => divg (p t) (q t)) N
  rw [hz, sub_zero] at hh
  rw [← hh]
  refine sum_congr rfl fun t h => ?_
  have h' := mem_range.mp h
  have h1 := (MV49 (f t) (hs t h') _ _ (hp (t+1) h') (hq (t+1) h')).1
  rw [ht t h', hu t h'] at h1
  exact sub_eq_iff_eq_add'.mpr h1

theorem greedyWinner (z u : RVec n) (i : Fin n) {R m : ℝ}
    (h : diamLe u R) (hm : R < m) (ht : ∀ j, j ≠ i → m ≤ z i - z j) :
    ∀ j, j ≠ i → (z + u) j < (z + u) i := by
  intro j hj
  simp only [Pi.add_apply]
  linarith [ht j hj, h j i]

theorem leakage (ρ cal overlap unseen : ℝ) (hp : 0 ≤ ρ) (h : overlap ≤ cal) :
    ρ * (unseen - cal) ≤ unseen - (ρ * overlap + (1 - ρ) * unseen) := by
  nlinarith [mul_le_mul_of_nonneg_left h hp]

theorem suppressed (hn : 0 < n) (z : RVec n) (S : Finset (Fin n)) (B : ℝ)
    (m : ℝ) (hm : m = ∑ i ∈ S, softmaxVec z i) (hp : 0 < m) (hl : m < 1) :
    ∃ a : ℝ, 0 < a ∧ B < klSoftmax z (z + fun i => if i ∈ S then -a else 0) := by
  let a := max 0 ((B - log (1-m)) / m) + 1
  have ha : (B - log (1-m)) / m < a := by
    unfold a
    linarith [le_max_right (0 : ℝ) ((B - log (1-m)) / m)]
  refine ⟨a, by unfold a; positivity, ?_⟩
  rw [MV47 hn z S a, ← hm]
  have he := log_le_log (show 0 < 1 - m by linarith)
    (show 1 - m ≤ 1 - m + m * exp (-a) by
      exact le_add_of_nonneg_right (by positivity))
  linarith [(div_lt_iff₀ hp).mp ha]

theorem missedDirection (a : ℝ) (ha : 0 < a) :
    let P : Rect 2 2 := !![1,0;0,0]
    let Q : Rect 2 2 := !![0,0;0,1]
    let x : RVec 2 := ![0,a]
    quad P x = 0 ∧ quad Q x = a ^ 2 ∧
      0 < klSoftmax (0 : RVec 2) ![a,-a] := by
  intro P Q x
  refine ⟨?_, ?_, ?_⟩
  · simp [P, x, quad, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  · simp [Q, x, quad, Matrix.mulVec, dotProduct, Fin.sum_univ_two, sq]
  · rw [FT01]
    simpa using FT02 (x := 0) le_rfl ha

theorem transitionGap (Δ x r s : ℝ) (hr : r ≤ s) :
    let p := softmaxVec ![Δ,0] 0
    (s-r) * (p*x + p*log p + (1-p)*log (1-p)) ≤
      s * klSoftmax ![Δ,0] ![-x,0] - r * klSoftmax ![Δ,0] ![-x,0] := by
  intro p
  rw [(FT68 Δ x).1, ← sub_mul]
  exact mul_le_mul_of_nonneg_left (sub_nonneg.mp (FT27 p x).1) (sub_nonneg.mpr hr)

/- From signed suffix covariance to an additive, calibration-measurable bound. -/
theorem sdSum (hn : 0 < n) (z : RVec n) (a : Fin m → RVec n) (s : Finset (Fin m)) :
    sd z (∑ j ∈ s, a j) ≤ ∑ j ∈ s, sd z (a j) := by
  induction s using Finset.induction_on with
  | empty => simp [sd, softmaxVar, softmaxMean]
  | @insert j s hj ih =>
    rw [sum_insert hj, sum_insert hj]
    exact (MV13 hn _ _ _).trans (add_le_add le_rfl ih)

theorem sdEnergy (hn : 0 < n) (z t : RVec n) (a : Fin m → RVec n) :
    (√(∑ j, ∑ k, covar z (a j) (a k)) + sd z t) ^ 2 ≤
      (↑m + 1 : ℝ) * ((∑ j, (sd z (a j)) ^ 2) + (sd z t) ^ 2) := by
  rw [← sourceGram]
  let f : Fin (m+1) → ℝ := Fin.cases (sd z t) (fun j => sd z (a j))
  have hh := sum_mul_sq_le_sq_mul_sq univ (fun _ : Fin (m+1) => (1 : ℝ)) f
  simp only [one_mul, one_pow, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
    Nat.cast_add, Nat.cast_one] at hh
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ] at hh
  simp only [f, Fin.cases_zero, Fin.cases_succ] at hh
  rw [add_comm (sd z t), add_comm ((sd z t)^2)] at hh
  exact (pow_le_pow_left₀ (by unfold sd; positivity)
    (add_le_add (sdSum hn z a univ) (le_refl (sd z t))) 2).trans hh

/-- Weighted quadratic feature reconstruction energy `tr(D G Dᵀ)`. -/
def energy (G : Rect d d) (D : Rect n d) := (D * G * D.transpose).trace

/-- The stage index includes the transported initial error. -/
abbrev Stage (H : HubSpec) := Fin (H.ops.length + 1)

/-- Concrete multi-prefix additive error-transport execution on a `HubSpec` architecture. -/
structure Run (H : HubSpec) (E : Type) [AddCommGroup E] (m : ℕ) where
  /-- Additive state transport maps for each prefix and stage. -/
  J : Fin (m+1) → ℕ → E →+ E
  /-- Additive suffix maps composing the stage maps up to the terminal state. -/
  S : Fin (m+1) → ℕ → E →+ E
  /-- Per-prefix state-error trajectory across stages `0..H.ops.length`. -/
  e : Fin (m+1) → ℕ → E
  /-- Per-prefix primary stage perturbation injected at each operator. -/
  d : Fin (m+1) → ℕ → E
  /-- Per-prefix residual/nonlinearity term injected at each operator. -/
  r : Fin (m+1) → ℕ → E
  /-- Additive readout from the terminal state to vocabulary logits. -/
  W : E →+ RVec H.vocab
  /-- Teacher reference logit matrix across the `m + 1` prefixes. -/
  Z : Rect (m+1) H.vocab
  /-- Terminal vocabulary/head logit perturbation per prefix. -/
  t : Fin (m+1) → RVec H.vocab
  /-- Prefix probability weights on the simplex. -/
  w : RVec (m+1)
  /-- Uniform logit-diameter envelope `R > 0`. -/
  R : ℝ
  he : ∀ i j, j < H.ops.length → e i (j+1) = J i j (e i j) + d i j + r i j
  hs : ∀ i j, j < H.ops.length → ∀ x, S i j x = S i (j+1) (J i j x)
  hi : ∀ i x, S i H.ops.length x = x
  hw : simplex w
  hr : 0 < R
  hd : ∀ i, diamLe (W (e i H.ops.length) + t i) R

variable {H : HubSpec} {E : Type} [AddCommGroup E]

/-- Transported per-stage logit error contributions for prefix `i` of execution `X`. -/
def Run.src (X : Run H E m) (i : Fin (m+1)) :=
  sources H.ops.length (X.S i) (X.e i) (X.d i) (X.r i) X.W

/-- Prefix-weighted terminal softmax KL divergence of execution `X`. -/
def Run.loss (X : Run H E m) :=
  ∑ i, X.w i * klSoftmax (X.Z i) (X.Z i + (X.W (X.e i H.ops.length) + X.t i))

/-- Calibration-versus-target coverage design comparing vocabulary cells, per-stage feature Grams,
and behavioral prefix states on a `HubSpec` architecture. -/
structure Design (H : HubSpec) (c b n : ℕ) where
  /-- Calibration vocabulary-cell mass distribution on the simplex. -/
  v : RVec c
  /-- Target vocabulary-cell mass distribution on the simplex. -/
  w : RVec c
  /-- Calibration behavioral/prefix-state mass distribution on the simplex. -/
  p : RVec b
  /-- Target behavioral/prefix-state mass distribution on the simplex. -/
  q : RVec b
  /-- Nonnegative per-vocabulary-cell error envelope. -/
  f : RVec c
  /-- Nonnegative per-prefix-state error envelope. -/
  g : RVec b
  /-- Calibration per-stage feature Gram matrices (PSD). -/
  P : Stage H → Rect H.d H.d
  /-- Target per-stage feature Gram matrices (PSD). -/
  Q : Stage H → Rect H.d H.d
  /-- Per-stage operator-error readout matrices mapping `H.d` features to `n` coordinates. -/
  D : Stage H → Rect n H.d
  /-- Nonnegative per-stage residual approximation slack beyond the quadratic Gram model. -/
  rem : Stage H → ℝ
  /-- Per-stage multiplicative spectral leverage cap `κ_j`. -/
  k : Stage H → ℝ
  /-- Per-stage isotropic tail allowance `ε_j`. -/
  e : Stage H → ℝ
  /-- Vocabulary-cell relative density ratio cap. -/
  a : ℝ
  /-- Behavioral/prefix-state relative density ratio cap. -/
  r : ℝ
  hf : ∀ j, 0 ≤ f j
  hg : ∀ j, 0 ≤ g j
  hrem : ∀ j, 0 ≤ rem j
  hP : ∀ j, PSD (P j)
  hQ : ∀ j, PSD (Q j)
  hv : simplex v
  hw : simplex w
  hp : simplex p
  hq : simplex q
  nn : 0 ≤ a ∧ 0 ≤ r ∧ ∀ j, 0 ≤ k j ∧ 0 ≤ e j

/-- Predicate asserting that design `Y` satisfies all three relative coverage conditions. -/
def Design.covered (Y : Design H c b n) :=
  ThreeFactors Y.v Y.w Y.P Y.Q Y.p Y.q Y.a Y.r Y.k Y.e

/-- Calibration-measurable upper budget transferring to target KL under `Design.covered` and `Local`. -/
def Design.budget (Y : Design H c b n) :=
  (∑ j, (Y.k j * energy (Y.P j) (Y.D j) + Y.e j * frobSqRect (Y.D j) + Y.rem j)) +
    (Y.a * pay Y.v Y.f + Y.r * pay Y.p Y.g)

/-- Local source validation is separate from structural readiness. -/
def Local (X : Run H E m) (Y : Design H c b n) : Prop :=
  (∀ j, (∑ i, X.w i * (sd (X.Z i) (X.src i j)) ^ 2) ≤
    energy (Y.Q j) (Y.D j) + Y.rem j) ∧
  (∑ i, X.w i * (sd (X.Z i) (X.t i)) ^ 2) ≤ pay Y.w Y.f + pay Y.q Y.g

theorem sourceBudget (X : Run H E m) (Y : Design H c b n) (hc : Y.covered)
    (hl : Local X Y) :
    (∑ i, X.w i * ((∑ j, (sd (X.Z i) (X.src i j)) ^ 2) + (sd (X.Z i) (X.t i)) ^ 2))
      ≤ Y.budget := by
  simp_rw [mul_add, mul_sum]
  rw [sum_add_distrib, sum_comm]
  refine add_le_add (sum_le_sum fun j _ => (hl.1 j).trans ?_) (hl.2.trans ?_)
  · exact add_le_add (traceTransfer _ _ _ _ (hc.2.1 j) _) le_rfl
  · exact add_le_add ((massIff _ _ _).mp hc.1 _ Y.hf) ((massIff _ _ _).mp hc.2.2 _ Y.hg)

/-- Unified-space end-to-end resource and terminal KL coverage transfer guarantee for `HubSpec` `H`. -/
def Transfer (H : HubSpec) : Prop :=
  ∀ (E : Type) [AddCommGroup E] (m c b n : ℕ) (X : Run H E m) (Y : Design H c b n),
    Y.covered → Local X Y →
    ∀ (u : Meter) (t M : ℕ) (p q : ℕ → ℝ), 0 < M →
    (∀ i < H.draft, 0 ≤ q i) → (∀ i < H.draft, q i ≤ p i) → (∀ i < H.draft, p i ≤ 1) →
    ResourceBounds H u t M p q ∧
    X.loss ≤ (phi X.R * (↑(H.ops.length + 1) + 1)) * Y.budget

theorem hubTransfer (h : ready H = true) : Transfer H := by
  intro E inst m c b n X Y hc hl u t M p q hm hb hp hq
  have hn := (readyDims h).2.2.1
  have hh := masterHub H u t M p q h hm hb hp hq X.J X.S X.e X.d X.r X.W X.Z
    X.w (fun _ => X.R) (fun i => sd (X.Z i) (X.t i)) X.t X.he X.hs X.hi
    X.hw.1 (fun _ => X.hr) X.hd (fun _ => le_rfl)
  refine ⟨hh.1, (hh.2.2.2.trans (min_le_right _ _)).trans ?_⟩
  have hphi := (MV03 X.R).le
  refine le_trans ?_ (mul_le_mul_of_nonneg_left (sourceBudget X Y hc hl) (by positivity))
  rw [mul_sum]
  refine sum_le_sum fun i _ => ?_
  have he := sdEnergy hn (X.Z i) (X.t i) (X.src i)
  have hle := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left he hphi) (X.hw.1 i)
  exact hle.trans_eq (by ring)


/- An observable feature Gram and a token partition interface. -/
/-- Weighted empirical feature Gram matrix `∑_t w_t x_t x_tᵀ`. -/
def gram (w : RVec m) (x : Fin m → RVec d) : Rect d d :=
  Matrix.of fun i j => ∑ t, w t * (x t i * x t j)

theorem gramQuad (w : RVec m) (x : Fin m → RVec d) (u : RVec d) :
    quad (gram w x) u = ∑ t, w t * (u ⬝ᵥ x t) ^ 2 := by
  simp only [quad, gram, Matrix.mulVec, dotProduct, Matrix.of_apply, sq, sum_mul, mul_sum]
  rw [sum_comm (s := univ) (t := univ) (f := fun t i =>
    ∑ j, w t * (u j * x t j * (u i * x t i)))]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun t _ => sum_congr rfl fun j _ => by ring

theorem gramPSD (w : RVec m) (hw : ∀ t, 0 ≤ w t) (x : Fin m → RVec d) :
    PSD (gram w x) := by
  constructor
  · ext i j
    simp [gram, mul_comm (x _ i) (x _ j)]
  · intro u
    rw [gramQuad]
    exact sum_nonneg fun t _ => mul_nonneg (hw t) (sq_nonneg _)

theorem gramEnergy (w : RVec m) (x : Fin m → RVec d) (D : Rect n d) :
    energy (gram w x) D = ∑ t, w t * normSq (D.mulVec (x t)) := by
  rw [energy, traceRows]
  simp_rw [gramQuad, normSq, mul_sum]
  rw [sum_comm]
  rfl

theorem clusterBound (hn : 0 < n) (f : Fin n → Fin c) (w : RVec m)
    (Z S : Rect m n) (u : RVec c)
    (h : ∀ j, (∑ t, w t * ∑ i with f i = j,
      tokenBregman (softmaxVec (Z t)) (softmaxVec (S t)) i) ≤ u j) :
    weightedKL w Z S ≤ ∑ j, u j := by
  have he (t : Fin m) : klSoftmax (Z t) (S t) = ∑ j, ∑ i with f i = j,
      tokenBregman (softmaxVec (Z t)) (softmaxVec (S t)) i :=
    (MV16 f _ _ ⟨softmaxVec_pos hn _, sum_softmaxVec_eq_one hn _⟩
      ⟨softmaxVec_pos hn _, sum_softmaxVec_eq_one hn _⟩).1
  simp_rw [weightedKL, he, mul_sum]
  rw [sum_comm]
  exact sum_le_sum fun j _ => by simpa only [mul_sum] using h j

theorem hedgeTransfer {D : ℕ} [NeZero D] {X : Type} [Nonempty X]
    (L K : X → RVec D) (a : ℕ → X)
    (η M ε : ℝ) (hη : 0 < η) (T : ℕ) (hT : 0 < T)
    (hl : ∀ t < T, ∀ i, 0 ≤ L (a t) i ∧ L (a t) i ≤ M)
    (ho : ∀ t < T, ∀ x, bill (L ∘ a) η t ≤ pay (hedge (L ∘ a) η t) (L x) + ε)
    (hk : ∀ t < T, ∀ i, K (a t) i ≤ L (a t) i) :
    worst (mix T (K ∘ a)) ≤
      (⨅ x, worst (L x)) + ε + log D / (η * T) + η * M ^ 2 / 8 ∧
    ∃ j < T, worst (K (a j)) - (⨅ x, worst (L x)) ≤
      worst (L (a j)) - avg T (bill (L ∘ a) η) + ε := by
  constructor
  · refine le_trans ?_ (MV29 L a η M ε hη T hT hl ho)
    apply (sup'_le_iff _ _).mpr
    intro i _
    refine le_trans ?_ (MV01 _ i)
    exact div_le_div_of_nonneg_right (sum_le_sum fun t ht =>
      hk t (mem_range.mp ht) i) (Nat.cast_nonneg T)
  · obtain ⟨j, hj, _, hg⟩ := MV42 L a η ε T hT ho
    refine ⟨j, hj, le_trans (sub_le_sub ?_ le_rfl) hg⟩
    exact (sup'_le_iff _ _).mpr fun i _ => (hk j hj i).trans (MV01 _ i)

/- Exact arithmetic for an illustrative equal-energy audit and memory budget. -/
/-- Canonical list of all seven Chord v8.0 architectures inheriting the universal coverage bundle. -/
def seven : List HubSpec := [hubQwen3508B, hubQwen354B, hubQwen2505B, hubNemoChonk95B,
  hubDeepSeekV41, hubQwen38Flash180B, v80ParetoHubCanonical]

/-- Stratified orthogonal calibration cell count (`5×5×3` Code + Math + JSON + Multilingual + Chat = `111`). -/
def cells : ℕ := 5*5*3 + 2*3 + 2*3 + 6*3 + 2*3

/-- Exact integer ceiling `⌈0.95 · H.d⌉` of the 95% equal-energy ambient rank for architecture `H`. -/
def rank95 (H : HubSpec) : ℕ := (19 * H.d + 19) / 20

/-- Decidable check verifying 95%-rank arithmetic, cell-budget capacity, and `≤ 1 GiB` fp64 Gram memory. -/
def fits95 (H : HubSpec) : Bool :=
  decide (19 * H.d ≤ 20 * rank95 H ∧ 20 * (rank95 H - 1) < 19 * H.d ∧
    rank95 H ≤ cells * 64 ∧ cells * 64 ≤ 8192 ∧ 4 * 8 * H.d * H.d ≤ 1073741824 ∧
    H.chunk = 4096 ∧ H.chunk < H.vocab ∧ H.ops.length ≤ 96)

theorem ledger95 : cells = 111 ∧ 20 * 105 < 19 * cells ∧ 19 * cells ≤ 20 * 106 ∧
    seven.map rank95 = [973,2432,852,2919,4864,2432,2432] ∧
    seven.map (fun H => H.ops.length) = [48,64,48,72,80,96,96] ∧
    seven.all fits95 = true := by decide

/-- Exact arithmetic threshold (`19^59 * 20 < 20^59` and `20^58 ≤ 19^58 * 20`) giving the minimum
sample size (`59`) for a prespecified one-sided 95% Clopper–Pearson retention lower bound exceeding
`0.95` under independent Bernoulli trials with zero observed regressions (`0.95^59 < 0.05 ≤ 0.95^58`). -/
theorem clopperPearson95 : 19 ^ 59 * 20 < 20 ^ 59 ∧ 20 ^ 58 ≤ 19 ^ 58 * 20 := by decide

/-- Covering 95% of spectral trace alone does not rule out zero coverage and positive KL on an
orthogonal 5% task direction. -/
theorem spectral95NotFunctional (a : ℝ) (ha : 0 < a) :
    let P : Rect 2 2 := !![19,0;0,0]
    let Q : Rect 2 2 := !![19,0;0,1]
    let x : RVec 2 := ![0,a]
    19 * Q.trace ≤ 20 * P.trace ∧ quad P x = 0 ∧ quad Q x = a ^ 2 ∧
      0 < klSoftmax (0 : RVec 2) ![a,-a] := by
  intro P Q x
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp [P, Q, Matrix.trace, Matrix.diag, Fin.sum_univ_two]
    norm_num
  · simp [P, x, quad, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  · simp [Q, x, quad, Matrix.mulVec, dotProduct, Fin.sum_univ_two, sq]
  · rw [FT01]
    simpa using FT02 (x := 0) le_rfl ha

theorem deployedBudget : q4A = 3363952640 := laneBridge.2.2.1

/- Support floors, a transition-frequency witness with identical one-position marginals,
a genuinely order-sensitive fixed-multiset witness, and the exact tie case. -/
theorem floorBregman (p q : RVec n) (hp : prob p) (i : Fin n)
    {β : ℝ} (hb : 0 < β) (hf : β ≤ q i) :
    tokenBregman p q i ≤ (p i - q i) ^ 2 / β := by
  have hq := hb.trans_le hf
  have h := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos (hp.1 i) hq))
    (hp.1 i).le
  calc
    _ ≤ p i * (p i / q i - 1) - p i + q i := by unfold tokenBregman; linarith
    _ = (p i - q i) ^ 2 / q i := by field_simp; ring
    _ ≤ _ := div_le_div_of_nonneg_left (sq_nonneg _) hb hf

theorem floorKL (p q : RVec n) (hp : prob p) (hq : prob q)
    (f : Fin n → Fin c) (β u : RVec c)
    (hb : ∀ j, 0 < β j) (hf : ∀ i, β (f i) ≤ q i)
    (hu : ∀ j, ∑ i with f i = j, (p i - q i) ^ 2 ≤ u j) :
    divg p q ≤ ∑ j, u j / β j := by
  rw [(MV16 f p q hp hq).1]
  refine sum_le_sum fun j _ => ?_
  refine le_trans ?_ (div_le_div_of_nonneg_right (hu j) (hb j).le)
  rw [sum_div]
  refine sum_le_sum fun i hi => floorBregman p q hp i (hb j) ?_
  rw [← (mem_filter.mp hi).2]
  exact hf i

/-- Weighted sum over Boolean pairs. For `0 ≤ r ≤ 1` it is expectation under a law with
transition probability `r` and uniform singleton marginals. -/
def pairs (r : ℝ) (f : Bool → Bool → ℝ) :=
  (1-r)/2 * (f false false + f true true) + r/2 * (f false true + f true false)

theorem equalMarginals (r : ℝ) (f : Bool → ℝ) :
    pairs r (fun i _ => f i) = (f false + f true)/2 ∧
    pairs r (fun _ i => f i) = (f false + f true)/2 := by
  unfold pairs
  constructor <;> ring

/-- Transition-dependent softmax KL loss that vanishes on matching tokens and equals
`klSoftmax ![Δ, 0] ![-x, 0]` on disagreeing transitions. -/
def pairLoss (Δ x : ℝ) (i j : Bool) :=
  klSoftmax ![Δ,0] (if i = j then ![Δ,0] else ![-x,0])

theorem pairRisk (r Δ x : ℝ) :
    pairs r (pairLoss Δ x) = r * klSoftmax ![Δ,0] ![-x,0] := by
  have hz := FT04 (n := 2) (by decide) ![Δ,0] ![Δ,0] ⟨0, fun _ => by simp⟩
  simp [pairs, pairLoss, hz]
  ring

theorem prefixGap (r s Δ x : ℝ) (hr : r ≤ s) :
    let p := softmaxVec ![Δ,0] 0
    (s-r) * (p*x + p*log p + (1-p)*log (1-p)) ≤
      pairs s (pairLoss Δ x) - pairs r (pairLoss Δ x) := by
  intro p
  rw [pairRisk, pairRisk]
  exact transitionGap Δ x r s hr

/-- Genuinely order-sensitive fixed-multiset four-token witness: comparing uniform laws over
`{0011, 1100}` vs `{0101, 1010}`, every individual word has the exact same token multiset
(`2` false, `2` true) and every position `0..3` has identical `1/2` singleton marginal under both
laws, yet the terminal adjacent-pair KL risk is `0` on the first law and strictly positive on the
second (`Δ = 0, x = 1`). -/
theorem orderSensitiveWordGap :
    let wA1 : Fin 4 → Bool := ![false, false, true, true]
    let wA2 : Fin 4 → Bool := ![true, true, false, false]
    let wB1 : Fin 4 → Bool := ![false, true, false, true]
    let wB2 : Fin 4 → Bool := ![true, false, true, false]
    let riskA := (pairLoss 0 1 (wA1 2) (wA1 3) + pairLoss 0 1 (wA2 2) (wA2 3)) / 2
    let riskB := (pairLoss 0 1 (wB1 2) (wB1 3) + pairLoss 0 1 (wB2 2) (wB2 3)) / 2
    (∀ w ∈ ([wA1, wA2, wB1, wB2] : List (Fin 4 → Bool)),
      (univ.filter fun k => w k = true).card = 2) ∧
    (∀ k : Fin 4, ∀ f : Bool → ℝ,
      (f (wA1 k) + f (wA2 k)) / 2 = (f (wB1 k) + f (wB2 k)) / 2) ∧
    riskA = 0 ∧ 0 < riskB := by
  intro wA1 wA2 wB1 wB2 riskA riskB
  have hz := FT04 (n := 2) (by decide) (![0, 0] : RVec 2) ![0, 0] ⟨0, fun _ => by simp⟩
  have hpos : 0 < klSoftmax (![0, 0] : RVec 2) ![-1, 0] := by
    have hvar : 0 < softmaxVar (![0, 0] : RVec 2) ![-1, 0] := by
      have h0 : 0 < softmaxVec (![0, 0] : RVec 2) 0 := softmaxVec_pos (by decide) _ 0
      have h1 : 0 < softmaxVec (![0, 0] : RVec 2) 1 := softmaxVec_pos (by decide) _ 1
      have hmu : softmaxMean (![0, 0] : RVec 2) ![-1, 0] ≠ -1 ∨
          softmaxMean (![0, 0] : RVec 2) ![-1, 0] ≠ 0 := by
        by_contra h
        push Not at h
        linarith [h.1, h.2]
      unfold softmaxVar
      rw [Fin.sum_univ_two]
      rcases hmu with hne | hne
      · have hp : 0 < softmaxVec (![0, 0] : RVec 2) 0 * (-1 - softmaxMean (![0, 0] : RVec 2) ![-1, 0]) ^ 2 :=
          mul_pos h0 (sq_pos_of_ne_zero (sub_ne_zero.mpr hne.symm))
        have hnn : 0 ≤ softmaxVec (![0, 0] : RVec 2) 1 * (0 - softmaxMean (![0, 0] : RVec 2) ![-1, 0]) ^ 2 :=
          mul_nonneg h1.le (sq_nonneg _)
        simpa using add_pos_of_pos_of_nonneg hp hnn
      · have hnn : 0 ≤ softmaxVec (![0, 0] : RVec 2) 0 * (-1 - softmaxMean (![0, 0] : RVec 2) ![-1, 0]) ^ 2 :=
          mul_nonneg h0.le (sq_nonneg _)
        have hp : 0 < softmaxVec (![0, 0] : RVec 2) 1 * (0 - softmaxMean (![0, 0] : RVec 2) ![-1, 0]) ^ 2 :=
          mul_pos h1 (sq_pos_of_ne_zero (sub_ne_zero.mpr hne.symm))
        simpa using add_pos_of_nonneg_of_pos hnn hp
    have hd : diamLe (![-1, 0] : RVec 2) 1 := by
      intro i j; fin_cases i <;> fin_cases j <;> norm_num
    have hss := (sharpSandwich (by decide : 0 < 2) (![0, 0] : RVec 2) ![-1, 0] 1 hd).1
    have hadd : (![0, 0] : RVec 2) + ![-1, 0] = ![-1, 0] := by
      ext i; fin_cases i <;> norm_num
    rw [hadd] at hss
    exact lt_of_lt_of_le (mul_pos (MV03 (-1)) hvar) hss
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro w hw
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hw
    rcases hw with rfl | rfl | rfl | rfl <;> decide
  · intro k f
    fin_cases k <;> simp [wA1, wA2, wB1, wB2] <;> ring
  · simp [riskA, pairLoss, wA1, wA2, hz]
  · simp [riskB, pairLoss, wB1, wB2]
    linarith

theorem flipBoundary (m R : ℝ) (hm : 0 < m) (hr : m ≤ R) :
    let z : RVec 2 := ![m,0]
    let u : RVec 2 := ![-R,0]
    diamLe u R ∧ z 1 < z 0 ∧
      ((z+u) 0 = (z+u) 1 ↔ R = m) ∧ ((z+u) 0 < (z+u) 1 ↔ m < R) := by
  intro z u
  refine ⟨?_, hm, ?_, ?_⟩
  · intro i j
    fin_cases i <;> fin_cases j <;> simp [u] <;> linarith
  · change m + -R = (0 : ℝ) + 0 ↔ _
    constructor <;> intro <;> linarith
  · change m + -R < (0 : ℝ) + 0 ↔ _
    constructor <;> intro <;> linarith

/- Check local source envelopes directly against weighted features. -/
theorem localOfFeatures (X : Run H E m) (Y : Design H c b n)
    (x : Stage H → Fin (m+1) → RVec H.d)
    (u : Stage H → RVec (m+1))
    (hQ : ∀ j, Y.Q j = gram X.w (x j))
    (ha : ∀ j i, (sd (X.Z i) (X.src i j)) ^ 2 ≤
      normSq ((Y.D j).mulVec (x j i)) + u j i)
    (hu : ∀ j, pay X.w (u j) ≤ Y.rem j)
    (hf : Fin (m+1) → Fin c) (hg : Fin (m+1) → Fin b)
    (hw : ∀ j, Y.w j = ∑ i with hf i = j, X.w i)
    (hq : ∀ j, Y.q j = ∑ i with hg i = j, X.w i)
    (ht : ∀ i, (sd (X.Z i) (X.t i)) ^ 2 ≤ Y.f (hf i) + Y.g (hg i)) :
    Local X Y := by
  have regroup {a : ℕ} (k : Fin (m+1) → Fin a) (f w : RVec a)
      (h : ∀ j, w j = ∑ i with k i = j, X.w i) :
      (∑ i, X.w i * f (k i)) = pay w f := by
    rw [← sum_fiberwise (univ : Finset (Fin (m+1))) k]
    unfold pay
    apply sum_congr rfl
    intro j _
    rw [h, sum_mul]
    exact sum_congr rfl fun i hi => by rw [(mem_filter.mp hi).2]
  constructor
  · intro j
    rw [hQ, gramEnergy]
    refine le_trans (sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (ha j i) (X.hw.1 i)) ?_
    simp_rw [mul_add, sum_add_distrib]
    exact add_le_add le_rfl (hu j)
  · refine le_trans (sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (ht i) (X.hw.1 i)) ?_
    simp_rw [mul_add, sum_add_distrib]
    rw [regroup hf Y.f Y.w hw, regroup hg Y.g Y.q hq]

theorem ridgeTail (P Q A T : Rect d d) (k μ τ : ℝ)
    (he : Q = A + T) (ht : PSD T) (hτ : T.trace ≤ τ)
    (hc : Dom (P + μ • (1 : Rect d d)) A k 0) :
    Dom P Q k (k * μ + τ) := by
  intro x
  have hp : quad (P + μ • (1 : Rect d d)) x = quad P x + μ * normSq x := by
    simp only [quad, Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec,
      dotProduct_add, dotProduct_smul]
    simp only [dotProduct, normSq, sq, smul_eq_mul]
  have hh : quad Q x = quad A x + quad T x := by
    rw [he, quad, Matrix.add_mulVec, dotProduct_add]
    rfl
  have h := hc x
  rw [hp] at h
  have hn : 0 ≤ normSq x := sum_nonneg fun _ _ => sq_nonneg _
  linarith [mul_le_mul_of_nonneg_right hτ hn, tailBound ht x]

theorem spectral95 (P Q A T U : Rect d d) (a : RVec d) (s : Finset (Fin d)) (k μ τ : ℝ)
    (hu : U.transpose * U = 1) (heig : Q * U = U * Matrix.diagonal a)
    (htau : 0 ≤ τ) (hi : ∀ i ∈ s, τ ≤ a i) (ho : ∀ i ∉ s, a i ≤ τ)
    (he : Q = A + T) (ht : PSD T) (htr : A.trace = ∑ i ∈ s, a i)
    (h95 : 19 * Q.trace ≤ 20 * ∑ i ∈ s, a i)
    (hc : Dom (P + μ • (1 : Rect d d)) A k 0) :
    Dom P Q k (k * μ + Q.trace / 20) ∧
    (∀ {r : ℕ} (Y : Rect d r), Y.transpose * Y = 1 → r ≤ s.card →
      (Y.transpose * Q * Y).trace ≤ A.trace) ∧
    ∃ Y : Rect d s.card, Y.transpose * Y = 1 ∧ (Y.transpose * Q * Y).trace = A.trace := by
  have h := kyFanIsolation Q U a s τ hu heig htau hi ho
  rw [← htr] at h
  have hh : Q.trace = A.trace + T.trace := by rw [he, Matrix.trace_add]
  exact ⟨ridgeTail P Q A T k μ _ he ht (by linarith) hc, h⟩

theorem splitDisjoint {α : Type} (S : Finset α) (bucket : α → ℕ) (i j : ℕ) (h : i ≠ j) :
    Disjoint (S.filter fun x => bucket x = i) (S.filter fun x => bucket x = j) := by
  exact disjoint_left.mpr fun _ hi hj => h ((mem_filter.mp hi).2.symm.trans (mem_filter.mp hj).2)

theorem evalUnbiased (w : RVec m) (p f : RVec n) (draw : Fin m → RVec n)
    (h : ∀ j, (∑ i, w i * draw i j) = p j) :
    (∑ i, w i * pay (draw i) f) = pay p f := by
  simp_rw [pay, mul_sum, ← mul_assoc]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => by rw [← sum_mul, h j]

theorem passBound (N : ℕ) (size : ℕ → ℕ)
    (p q : (t : ℕ) → RVec (size t))
    (f : (t : ℕ) → Fin (size (t+1)) → Fin (size t))
    (root : p 0 = q 0)
    (hp : ∀ t ≤ N, prob (p t)) (hq : ∀ t ≤ N, prob (q t))
    (hs : ∀ t < N, Function.Surjective (f t))
    (ht : ∀ t < N, mass (f t) (p (t+1)) = p t)
    (hu : ∀ t < N, mass (f t) (q (t+1)) = q t)
    (S : Finset (Fin (size N))) :
    |(∑ i ∈ S, p N i) - ∑ i ∈ S, q N i| ≤
      √((∑ t ∈ range N, ∑ j, p t j * condCellKL (f t) (p (t+1)) (q (t+1)) j) / 2) := by
  rw [← trajectoryChain N size p q f root hp hq hs ht hu]
  have h := eventPinsker _ _ (hp N le_rfl) (hq N le_rfl) S
  exact h.1.trans h.2

theorem greedyPath {α : Type} (T S : ℕ → α) (N : ℕ) (same : S 0 = T 0)
    (z u : ℕ → RVec n) (i j : ℕ → Fin n) (R m : ℕ → ℝ)
    (hd : ∀ t < N, diamLe (u t) (R t)) (hr : ∀ t < N, R t < m t)
    (hm : ∀ t < N, ∀ v, v ≠ i t → m t ≤ z t (i t) - z t v)
    (hs : ∀ t < N, S t = T t → (z t + u t) (i t) ≤ (z t + u t) (j t))
    (step : ∀ t < N, S t = T t → j t = i t → S (t+1) = T (t+1)) :
    S N = T N := by
  suffices h : ∀ t ≤ N, S t = T t from h N le_rfl
  intro t ht
  induction t with
  | zero => exact same
  | succ t ih =>
    have h := ih (by omega)
    exact step t ht h (by
      by_contra hj
      exact (greedyWinner _ _ _ (hd t ht) (hr t ht) (hm t ht) _ hj).not_ge (hs t ht h))

/-- Every ready architecture admits an actual covered, positive-loss execution.
This is a formal additive execution with one observed prefix. -/
theorem inhabitedBridge (h : ready H = true) :
    ∃ (X : Run H ℝ 0) (Y : Design H 1 1 1),
      Y.covered ∧ Local X Y ∧ X.loss ≠ 0 := by
  obtain ⟨_, _, hv, hc, hcv⟩ := readyDims h
  let u : RVec H.vocab := fun i => if i.val = 0 then 1 else 0
  have hns : klSoftmax 0 u ≠ 0 := by
    intro he
    obtain ⟨a, ha⟩ := (zeroKLIffShift hv 0 u).mp he
    have h1 := ha ⟨0,hv⟩
    have h0 := ha ⟨H.chunk,hcv⟩
    simp [u, hc.ne'] at h1 h0
    linarith
  let w : RVec 1 := fun _ => 1
  have hw : simplex w := ⟨fun _ => zero_le_one, by simp [w]⟩
  let X : Run H ℝ 0 := {
    J := fun _ _ => AddMonoidHom.id ℝ
    S := fun _ _ => AddMonoidHom.id ℝ
    e := 0
    d := 0
    r := 0
    W := 0
    Z := 0
    t := fun _ => u
    w := w
    R := 1
    he := by simp
    hs := by intros; rfl
    hi := by intros; rfl
    hw := hw
    hr := zero_lt_one
    hd := by
      intro i j k
      simp only [AddMonoidHom.zero_apply, zero_add, u]
      split <;> split <;> norm_num }
  have hI : PSD (1 : Rect H.d H.d) := by
    refine ⟨by simp [Matrix.IsSymm], fun x => ?_⟩
    simp only [quad, Matrix.one_mulVec, dotProduct]
    exact sum_nonneg fun _ _ => mul_self_nonneg _
  let Y : Design H 1 1 1 := {
    v := w
    w := w
    p := w
    q := w
    f := fun _ => (sd 0 u)^2
    g := 0
    P := fun _ => 1
    Q := fun _ => 1
    D := 0
    rem := 0
    k := fun _ => 1
    e := 0
    a := 1
    r := 1
    hf := fun _ => sq_nonneg _
    hg := by simp
    hrem := by simp
    hP := fun _ => hI
    hQ := fun _ => hI
    hv := hw
    hw := hw
    hp := hw
    hq := hw
    nn := by simp }
  refine ⟨X, Y, ?_, ⟨?_, ?_⟩, ?_⟩
  · simp [Design.covered, ThreeFactors, Dom, Y]
  · intro j
    have hs : X.src 0 j = 0 := by
      cases j using Fin.cases <;> simp [Run.src, X, sources]
    simp [hs, sd, softmaxVar, softmaxMean, Y, energy]
  · simp [Y, X, pay, w, show (0 : Rect 1 H.vocab) 0 = (0 : RVec H.vocab) by rfl]
  · simpa [Run.loss, X, w, show (0 : Rect 1 H.vocab) 0 = (0 : RVec H.vocab) by rfl] using hns

/-- Stronger feature-based non-vacuity witness for every ready architecture: constructs a covered
execution and design via `localOfFeatures` with strictly positive transported feature energy
`0 < energy (Y.Q 0) (Y.D 0)`, strictly positive vocabulary and prefix costs `0 < Y.f 0 ∧ 0 < Y.g 0`,
zero approximation slack (`Y.rem = 0`), and strictly positive terminal KL (`0 < X.loss`). -/
theorem inhabitedFeatureBridge (h : ready H = true) :
    ∃ (X : Run H (RVec H.d) 0) (Y : Design H 1 1 1),
      Y.covered ∧ Local X Y ∧ 0 < energy (Y.Q 0) (Y.D 0) ∧
      0 < Y.f 0 ∧ 0 < Y.g 0 ∧ Y.rem = 0 ∧ 0 < X.loss := by
  obtain ⟨_, hdPos, hv, hc, hcv⟩ := readyDims h
  let u : RVec H.vocab := fun i => if i.val = 0 then 1 else 0
  have hvarPos (v : RVec H.vocab) (hdiff : v ⟨0, hv⟩ ≠ v ⟨H.chunk, hcv⟩) :
      0 < softmaxVar (0 : RVec H.vocab) v := by
    have hne : v ⟨0, hv⟩ ≠ softmaxMean (0 : RVec H.vocab) v ∨
        v ⟨H.chunk, hcv⟩ ≠ softmaxMean (0 : RVec H.vocab) v := by
      by_contra h
      push Not at h
      exact hdiff (h.1.trans h.2.symm)
    have hterm : ∀ i : Fin H.vocab,
        0 ≤ softmaxVec (0 : RVec H.vocab) i * (v i - softmaxMean (0 : RVec H.vocab) v) ^ 2 :=
      fun i => mul_nonneg (softmaxVec_pos hv 0 i).le (sq_nonneg _)
    rcases hne with h0 | h1
    · exact lt_of_lt_of_le
        (mul_pos (softmaxVec_pos hv 0 ⟨0, hv⟩) (sq_pos_of_ne_zero (sub_ne_zero.mpr h0)))
        (single_le_sum (fun i _ => hterm i) (mem_univ (⟨0, hv⟩ : Fin H.vocab)))
    · exact lt_of_lt_of_le
        (mul_pos (softmaxVec_pos hv 0 ⟨H.chunk, hcv⟩) (sq_pos_of_ne_zero (sub_ne_zero.mpr h1)))
        (single_le_sum (fun i _ => hterm i) (mem_univ (⟨H.chunk, hcv⟩ : Fin H.vocab)))
  have hsdPos : 0 < sd (0 : RVec H.vocab) u := by
    refine sqrt_pos.mpr (hvarPos u ?_)
    simp [u, hc.ne']
  have hklPos : 0 < klSoftmax (0 : RVec H.vocab) (0 + (u + u)) := by
    have hvar2 : 0 < softmaxVar (0 : RVec H.vocab) (u + u) := by
      refine hvarPos (u + u) ?_
      simp [u, hc.ne']
    have hd2 : diamLe (u + u) 2 := by
      intro i j; simp only [Pi.add_apply, u]; split <;> split <;> norm_num
    exact lt_of_lt_of_le (mul_pos (MV03 (-2)) hvar2) (sharpSandwich hv 0 (u + u) 2 hd2).1
  let e0 : RVec H.d := fun i => if i.val = 0 then 1 else 0
  let Wmap : RVec H.d →+ RVec H.vocab :=
    { toFun := fun v j => v ⟨0, hdPos⟩ * u j
      map_zero' := by ext j; simp
      map_add' := fun x y => by ext j; simp [add_mul] }
  have hWe0 : Wmap e0 = u := by
    ext j
    simp [Wmap, e0]
  let w : RVec 1 := fun _ => 1
  have hw : simplex w := ⟨fun _ => zero_le_one, by simp [w]⟩
  let X : Run H (RVec H.d) 0 := {
    J := fun _ _ => AddMonoidHom.id (RVec H.d)
    S := fun _ _ => AddMonoidHom.id (RVec H.d)
    e := fun _ _ => e0
    d := 0
    r := 0
    W := Wmap
    Z := fun _ => 0
    t := fun _ => u
    w := w
    R := 2
    he := by simp
    hs := by intros; rfl
    hi := by intros; rfl
    hw := hw
    hr := by norm_num
    hd := by
      intro i j k
      rw [hWe0]
      simp only [Pi.add_apply, u]
      split <;> split <;> norm_num }
  let xFeat : Stage H → Fin 1 → RVec H.d := fun _ _ => e0
  let G0 : Rect H.d H.d := gram w (fun _ => e0)
  have hG0 : PSD G0 := gramPSD w hw.1 (fun _ => e0)
  let D0 : Rect 1 H.d := Matrix.of fun _ j => if j.val = 0 then sd (0 : RVec H.vocab) u else 0
  let Y : Design H 1 1 1 := {
    v := w
    w := w
    p := w
    q := w
    f := fun _ => (sd (0 : RVec H.vocab) u) ^ 2 / 2
    g := fun _ => (sd (0 : RVec H.vocab) u) ^ 2 / 2
    P := fun _ => G0
    Q := fun _ => G0
    D := fun j => if j = 0 then D0 else 0
    rem := 0
    k := fun _ => 1
    e := 0
    a := 1
    r := 1
    hf := fun _ => by positivity
    hg := fun _ => by positivity
    hrem := by simp
    hP := fun _ => hG0
    hQ := fun _ => hG0
    hv := hw
    hw := hw
    hp := hw
    hq := hw
    nn := by simp }
  have hDe0 : normSq (D0.mulVec e0) = (sd (0 : RVec H.vocab) u) ^ 2 := by
    have hmul : (D0.mulVec e0) 0 = sd (0 : RVec H.vocab) u := by
      simp only [Matrix.mulVec, dotProduct, D0, e0, Matrix.of_apply]
      rw [sum_eq_single ⟨0, hdPos⟩]
      · simp
      · intro k _ hk
        have hk0 : k.val ≠ 0 := fun h0 => hk (Fin.ext h0)
        simp [hk0]
      · simp
    simp [normSq, hmul]
  have hLoc : Local X Y := by
    refine localOfFeatures X Y xFeat 0 (fun _ => rfl) ?_ (fun _ => by simp [pay, Y])
      (fun _ => 0) (fun _ => 0) (fun j => by fin_cases j; simp [Y, X, w])
      (fun j => by fin_cases j; simp [Y, X, w]) ?_
    · intro j i
      fin_cases i
      cases j using Fin.cases with
      | zero =>
        have hs0 : X.src 0 0 = u := by
          simp [Run.src, X, sources, hWe0]
        change (sd (0 : RVec H.vocab) (X.src 0 0)) ^ 2 ≤ normSq (D0.mulVec e0) + 0
        rw [hs0, hDe0, add_zero]
      | succ j' =>
        have hss : X.src 0 j'.succ = 0 := by
          simp [Run.src, X, sources]
        have h0 : (sd (0 : RVec H.vocab) (X.src 0 j'.succ)) ^ 2 = 0 := by
          simp [hss, sd, softmaxVar, softmaxMean]
        change (sd (0 : RVec H.vocab) (X.src 0 j'.succ)) ^ 2 ≤ normSq ((Y.D j'.succ).mulVec e0) + 0
        rw [h0, add_zero]
        exact sum_nonneg fun _ _ => sq_nonneg _
    · intro i
      fin_cases i
      change (sd (0 : RVec H.vocab) u) ^ 2 ≤ (sd (0 : RVec H.vocab) u) ^ 2 / 2 + (sd (0 : RVec H.vocab) u) ^ 2 / 2
      linarith
  have hEn : energy (Y.Q 0) (Y.D 0) = (sd (0 : RVec H.vocab) u) ^ 2 := by
    simp only [Y, G0, ite_true, gramEnergy, w, one_mul, Fin.sum_univ_one]
    exact hDe0
  refine ⟨X, Y, ?_, hLoc, ?_, ?_, ?_, rfl, ?_⟩
  · simp [Design.covered, ThreeFactors, Dom, Y]
  · rw [hEn]; positivity
  · dsimp [Y]; positivity
  · dsimp [Y]; positivity
  · simp only [Run.loss, X, w, hWe0, one_mul, sum_const, card_univ, Fintype.card_fin, zero_add, one_smul]
    simpa using hklPos

/- Universal schema and seven-architecture specialization. -/
/-- Unified-space calibration & evaluation coverage certificate bundle (`#43`). -/
def HubCoverageBundle (H : HubSpec) : Prop :=
  HubFailureBundle H ∧ Transfer H ∧
  (∃ (X : Run H ℝ 0) (Y : Design H 1 1 1), Y.covered ∧ Local X Y ∧ X.loss ≠ 0) ∧
  ∀ (c b n : ℕ) (Y : Design H c b n),
    Y.covered ↔ AllTests Y.v Y.w Y.P Y.Q Y.p Y.q Y.a Y.r Y.k Y.e

/-- Alias matching the unified-space `HubCalibrationBundle` interface name. -/
abbrev HubCalibrationBundle (H : HubSpec) : Prop := HubCoverageBundle H

theorem bundleIff (H : HubSpec) : HubCoverageBundle H ↔ ready H = true := by
  exact ⟨fun h => h.1.1, fun h => ⟨FT76.1 H h, hubTransfer h, inhabitedBridge h,
    fun _ _ _ _ => coverageIff _ _ _ _ _ _ _ _ _ _⟩⟩

theorem universalCoverage :
    (∀ H, ready H = true → HubCoverageBundle H) ∧
    (∀ hs : List HubSpec, hs.all ready = true → ∀ H ∈ hs, HubCoverageBundle H) :=
  ⟨fun H => (bundleIff H).mpr, fun _ h H hH => (bundleIff H).mpr (List.all_eq_true.mp h H hH)⟩

theorem sevenCoverage : ∀ H ∈ seven, HubCoverageBundle H :=
  universalCoverage.2 seven readyLedger

end
end Chord.V80.CalibrationCoverage
