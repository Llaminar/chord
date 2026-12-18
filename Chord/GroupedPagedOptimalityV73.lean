-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.CompileTimeSwiGLUOptimalityV73

/-!
# Chord v7.3 — Unified Grouped-Paged Attention Optimality & Sound Retrieval Certificates

This module formalizes the exact-real and computable-rational theorems underlying Chord v7.3's
unified `grouped_paged` attention estimator (separating the multiplicity-preserving deployed
estimator from the sound certification bounds, `trustLevel = 0`, zero unproved placeholders,
standard logical foundations only):

1. **§1 Sound Unified Grouped-Paged Error Certificate & Executable Rational Budget:**
   - `mix`: exact softmax-weighted value mixture `∑ i, softmaxVec s i • v i`.
   - `atomCert`: sharp softmax `ℓ₁` / TV stability certificate `‖y - mix s v‖ ≤ f + 2 * tanh (δ / 2) * M`.
   - `budget`: **computable rational** upper bound `f + 2 * ((1 - l) / (1 + l)) * M` where
     `l = (max 0 (1 - d / (n + 1))) ^ (n + 1)`, with exact kernel-evaluated rational witness
     `budget 1 (1 / 4) 0 3 = 29822 / 116161` and nonnegativity (`budget_witness_and_nonneg`).
   - `budgetCert`: sound real-vs-rational certificate `‖y - mix s v‖ ≤ (budget M d f n : ℝ)`.
   - `grouped` & `grouped_eq`: exact identity between multiplicity-preserving grouped softmax
     and token-level softmax with repeated group logits (`grouped I a v = mix (fun i => a (I i)) v`).
   - `closedPages` & `closedPages_singleton_and_calibrated`: general sound grouped-page error
     certificate covering arbitrary disjoint partitions (protected sinks + local recency window +
     static outliers + calibrated page centroids), proving zero local score discrepancy for
     singletons and exact `|(β - 1) ⟨q, c_g⟩ + b| + ‖q‖ r_g` discrepancy for calibrated centroids.
2. **§2 Tighter Per-Page Ratio Certificate & Concrete Page-Envelope Instantiation:**
   - `ratioCert`: abstract per-page residual composition certificate
     `‖(∑ i ∈ C, z i)⁻¹ • (∑ i ∈ C, N i) - y‖ ≤ (‖∑ i ∈ C, A i‖ + ∑ i ∈ C, e i) / ∑ i ∈ C, L i`.
   - `page_centroid_envelopes`: concrete per-page Jensen lower bound `n e^m ≤ Z`, secant upper
     bound `Z ≤ n e^m cosh D`, exact midpoint-centered numerator identity, and sharp centered
     numerator bound `‖N - Z • vbar‖ ≤ n e^m sinh D * Rv`.
   - `ratioCert_grouped_page`: concrete instantiation of `ratioCert` across arbitrary collections
     of grouped pages with approximate masses `Zhat g` (vanishing identically on exact singletons).
3. **§3 Exact Centered-Key Outlier Dispersion Reduction & Key Geometry:**
   - `outlier_dispersion_reduction`: exact residual centroid shift and exact dispersion reduction
     `J_{-i} = J - (n / (n - 1)) * ‖k i - kbar‖²` for every `i ∈ P` (`2 ≤ P.card`), establishing
     that `j⋆ ∈ argmax ‖k j - kbar‖²` attains the `IsLeast` global minimum of residual dispersion.
   - `centered_score_linf_le_sqrt_sub_one_sigma`: exact `P * x_i² ≤ (P - 1) * ∑ x_j²` directional
     radius bound for zero-mean logits.
   - `rope_common_derotation_invariance`: any linear isometry (such as a common page-center RoPE
     rotation `R(-c)`) preserves centered Euclidean key radii `‖U (k j) - kbar'‖ = ‖k j - kbar‖`.
4. **§4 Structural Failure Theorems of Isotropic `paged_secant`:**
   - `secantCondWeight` & `secant_selectivity_ceiling`: exact-covariance secant conditional token
     weights normalize to `1`, lie in `[(1 - tanh D) / P, (1 + tanh D) / P]`, and obey the strict
     structural selectivity ceiling `< 2 / P` for every radius `D ≥ 0`.
   - `secant_sink_separation_p4`: concrete `P = 4` sink-logit witness `s = ![6, 0, 0, 0]` proving
     exact softmax sink weight `> 99 / 100` while every exact-covariance secant with `D ≥ 9 / 2`
     assigns `< 1 / 2` (error `> 49 / 100`), whereas singleton extraction incurs zero error.
   - `isotropic_cosh_mass_inflation`: general nonnegative log-mass bias
     `0 ≤ log (cosh D) - log ((1 / P) ∑ exp x_j)`, exact orthogonal-residual zero-variation
     mass-inflation separation (`Z_sec / Z_exact = cosh D > 1`, strict remote-probability inflation
     `ρ < ρ_hat`, concrete `Real.cosh D > 600000` for `D ≥ 14`), contrasted with exact zero-error
     mass and conditional-value recovery by the multiplicity-preserving grouped centroid estimator.
-/

namespace Chord.V73.GroupedPaged

open Chord.V67 Finset

/-! ## 0. Elementary Hyperbolic & Exponential Helpers -/

private theorem exp_le_secant_centered {D x : ℝ} (hD : 0 ≤ D) (hx : |x| ≤ D) :
    Real.exp x ≤ Real.cosh D + (if D = 0 then 0 else Real.sinh D / D) * x := by
  rcases eq_or_lt_of_le hD with rfl | hDpos
  · have hx0 : x = 0 := abs_nonpos_iff.mp hx
    subst hx0
    simp
  · have hDne : D ≠ 0 := hDpos.ne'
    simp only [hDne, ↓reduceIte]
    have hx_bounds := abs_le.mp hx
    have ht1 : 0 ≤ (D - x) / (2 * D) := div_nonneg (by linarith) (by positivity)
    have ht2 : 0 ≤ (D + x) / (2 * D) := div_nonneg (by linarith) (by positivity)
    have htsum : (D - x) / (2 * D) + (D + x) / (2 * D) = 1 := by
      field_simp [hDne]
      ring
    have hcomb : ((D - x) / (2 * D)) • (-D) + ((D + x) / (2 * D)) • D = x := by
      simp only [smul_eq_mul]
      field_simp [hDne]
      ring
    have hconv := convexOn_exp.2 (Set.mem_univ (-D)) (Set.mem_univ D) ht1 ht2 htsum
    rw [hcomb] at hconv
    simp only [smul_eq_mul] at hconv
    have hrhs : (D - x) / (2 * D) * Real.exp (-D) + (D + x) / (2 * D) * Real.exp D =
        Real.cosh D + Real.sinh D / D * x := by
      rw [Real.cosh_eq, Real.sinh_eq]
      field_simp [hDne]
      ring
    linarith

private theorem abs_exp_sub_cosh_le_sinh {D x : ℝ} (hx : |x| ≤ D) :
    |Real.exp x - Real.cosh D| ≤ Real.sinh D := by
  have hx_bounds := abs_le.mp hx
  have hlo : Real.exp (-D) ≤ Real.exp x := Real.exp_le_exp.mpr hx_bounds.1
  have hhi : Real.exp x ≤ Real.exp D := Real.exp_le_exp.mpr hx_bounds.2
  have hsub : Real.cosh D - Real.sinh D = Real.exp (-D) := by
    rw [Real.cosh_eq, Real.sinh_eq]; ring
  have hadd : Real.cosh D + Real.sinh D = Real.exp D := by
    rw [Real.cosh_eq, Real.sinh_eq]; ring
  exact abs_le.mpr ⟨by linarith, by linarith⟩

private theorem sinh_nonneg_of_nonneg {D : ℝ} (hD : 0 ≤ D) : 0 ≤ Real.sinh D := by
  rw [Real.sinh_eq]
  have h : Real.exp (-D) ≤ Real.exp D := Real.exp_le_exp.mpr (by linarith)
  linarith

private theorem tanh_nonneg_of_nonneg {D : ℝ} (hD : 0 ≤ D) : 0 ≤ Real.tanh D := by
  rw [Real.tanh_eq_sinh_div_cosh]
  exact div_nonneg (sinh_nonneg_of_nonneg hD) (Real.cosh_pos D).le

private theorem tanh_lt_one (D : ℝ) : Real.tanh D < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, div_lt_one (Real.cosh_pos D), Real.sinh_eq, Real.cosh_eq]
  linarith [Real.exp_pos (-D)]

private theorem exp_one_ge_rational : (1957 / 720 : ℝ) ≤ Real.exp 1 := by
  have h := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 1) 7
  have hsum : (∑ i ∈ Finset.range 7, (1 : ℝ) ^ i / (i.factorial : ℝ)) = 1957 / 720 := by
    norm_num [Finset.sum_range_succ, Nat.factorial]
  linarith

/-! ## 1. Sound Unified Grouped-Paged Error Certificate & Executable Rational Budget -/

/-- Exact softmax-weighted value mixture `∑ i, softmaxVec s i • v i` over a finite index set. -/
noncomputable def mix {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {n : ℕ}
    (s : Fin n → ℝ) (v : Fin n → E) : E :=
  ∑ i, softmaxVec s i • v i

/-- **Atomic Uniform Softmax Retrieval Stability Certificate (`atomCert`):**
If `‖v i‖ ≤ M` for all `i`, surrogate logits satisfy `|a i - s i| ≤ δ` (`0 ≤ M`, `0 ≤ δ`),
and returned output `y` satisfies `‖y - mix a v‖ ≤ f`, then
`‖y - mix s v‖ ≤ f + 2 * Real.tanh (δ / 2) * M`. -/
theorem atomCert {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {n : ℕ} (hn : 0 < n)
    (s a : Fin n → ℝ) (v : Fin n → E)
    (y : E) {M δ f : ℝ}
    (hM : 0 ≤ M) (hd : 0 ≤ δ)
    (hv : ∀ i, ‖v i‖ ≤ M)
    (ha : ∀ i, |a i - s i| ≤ δ)
    (hf : ‖y - mix a v‖ ≤ f) :
    ‖y - mix s v‖ ≤ f + 2 * Real.tanh (δ / 2) * M := by
  refine (norm_sub_le_norm_sub_add_norm_sub y (mix a v) (mix s v)).trans (add_le_add hf ?_)
  unfold mix
  rw [← sum_sub_distrib]
  refine (norm_sum_le _ _).trans ?_
  apply le_trans _ (mul_le_mul_of_nonneg_right (softmax_l1_le_two_tanh_half hn s a hd ha) hM)
  rw [sum_mul]
  apply sum_le_sum
  intro i _
  rw [← sub_smul, norm_smul, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_left (hv i) (abs_nonneg _)

/-- **Executable Rational Certificate Budget (`budget`):**
Computable rational upper bound `f + 2 * ((1 - l) / (1 + l)) * M`, where
`l = (max 0 (1 - d / (n + 1))) ^ (n + 1) ≤ exp (-d)` for every rational `d ≥ 0` and `n : ℕ`. -/
def budget (M d f : ℚ) (n : ℕ) : ℚ :=
  let l := (max 0 (1 - d / (n + 1 : ℚ))) ^ (n + 1)
  f + 2 * ((1 - l) / (1 + l)) * M

/-- **Executable Rational Budget Witness & Nonnegativity (`budget_witness_and_nonneg`):**
1. Exact computable witness matching §11.3: `budget 1 (1 / 4) 0 3 = 29822 / 116161`.
2. Nonnegativity: `0 ≤ M → 0 ≤ d → 0 ≤ f → 0 ≤ budget M d f n`. -/
theorem budget_witness_and_nonneg :
    budget 1 (1 / 4) 0 3 = 29822 / 116161 ∧
    (∀ {M d f : ℚ} (n : ℕ), 0 ≤ M → 0 ≤ d → 0 ≤ f → 0 ≤ budget M d f n) := by
  refine ⟨by norm_num [budget], ?_⟩
  intro M d f n hM hd hf
  unfold budget
  dsimp only
  set x : ℚ := max 0 (1 - d / (n + 1 : ℚ))
  have hx0 : 0 ≤ x := le_max_left _ _
  have hden : (0 : ℚ) < (n + 1 : ℚ) := by positivity
  have hx1 : x ≤ 1 := max_le (by norm_num) (by
    have hdiv : 0 ≤ d / (n + 1 : ℚ) := div_nonneg hd hden.le
    linarith)
  have hl0 : 0 ≤ x ^ (n + 1) := pow_nonneg hx0 _
  have hl1 : x ^ (n + 1) ≤ 1 := pow_le_one₀ hx0 hx1
  have hfrac : 0 ≤ (1 - x ^ (n + 1)) / (1 + x ^ (n + 1)) :=
    div_nonneg (by linarith) (by linarith)
  have hterm : 0 ≤ 2 * ((1 - x ^ (n + 1)) / (1 + x ^ (n + 1))) * M :=
    mul_nonneg (mul_nonneg (by norm_num) hfrac) hM
  linarith

/-- **Sound Computable-Rational Softmax Retrieval Certificate (`budgetCert`):**
Refines `atomCert` to the purely rational executable upper bound `(budget M d f n : ℝ)`. -/
theorem budgetCert {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {m : ℕ} (hm : 0 < m)
    (s a : Fin m → ℝ) (v : Fin m → E)
    (y : E) (M d f : ℚ) (n : ℕ)
    (hM : 0 ≤ M) (hd : 0 ≤ d)
    (hv : ∀ i, ‖v i‖ ≤ (M : ℝ))
    (ha : ∀ i, |a i - s i| ≤ (d : ℝ))
    (hf : ‖y - mix a v‖ ≤ (f : ℝ)) :
    ‖y - mix s v‖ ≤ (budget M d f n : ℝ) := by
  have hp : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  have hMr : (0 : ℝ) ≤ M := by exact_mod_cast hM
  have hdr : (0 : ℝ) ≤ d := by exact_mod_cast hd
  refine (atomCert hm s a v y hMr hdr hv ha hf).trans ?_
  unfold budget
  push_cast
  apply add_le_add le_rfl
  apply mul_le_mul_of_nonneg_right _ hMr
  apply mul_le_mul_of_nonneg_left _ (by norm_num : (0 : ℝ) ≤ 2)
  let x := max (0 : ℝ) (1 - (d : ℝ) / ((n : ℝ) + 1))
  have hx : 0 ≤ x := le_max_left _ _
  have he : x ≤ Real.exp (-((d : ℝ) / ((n : ℝ) + 1))) := by
    refine max_le (Real.exp_pos _).le ?_
    linarith [Real.add_one_le_exp (-((d : ℝ) / ((n : ℝ) + 1)))]
  have hb := pow_le_pow_left₀ hx he (n + 1)
  rw [← Real.exp_nat_mul, Nat.cast_add, Nat.cast_one,
      show ((n : ℝ) + 1) * -((d : ℝ) / ((n : ℝ) + 1)) = -(d : ℝ) by field_simp [hp.ne'],
      Real.exp_neg] at hb
  have he' := Real.exp_pos (d : ℝ)
  rw [← one_div] at hb
  have hprod := (le_div_iff₀ he').mp hb
  rw [tanh_half_eq_exp_sub_one_div]
  change _ ≤ (1 - x ^ (n + 1)) / (1 + x ^ (n + 1))
  apply (div_le_div_iff₀ (by positivity) (by positivity)).mpr
  nlinarith

/-- Multiplicity-preserving grouped softmax attention output over an arbitrary assignment
`I : Fin m → Fin g`, group scores `a : Fin g → ℝ`, and token values `v : Fin m → E`:
each group `j` receives multiplicity weight `|(I ⁻¹ {j})| * exp (a j)` and aggregates `∑_{i ∈ C j} v i`. -/
noncomputable def grouped {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {m g : ℕ}
    (I : Fin m → Fin g) (a : Fin g → ℝ) (v : Fin m → E) : E :=
  let C := fun j => univ.filter (fun i => I i = j)
  let z := ∑ j, ((C j).card : ℝ) * Real.exp (a j)
  ∑ j, (Real.exp (a j) / z) • (∑ i ∈ C j, v i)

/-- **Exact Multiplicity-Preserving Grouped Softmax Equivalence (`grouped_eq`):**
`grouped I a v` equals the exact token-level softmax mixture `mix (fun i => a (I i)) v`
with repeated group logits (zero `cosh(D)` inflation, zero double counting). -/
theorem grouped_eq {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {m g : ℕ}
    (I : Fin m → Fin g) (a : Fin g → ℝ) (v : Fin m → E) :
    grouped I a v = mix (fun i => a (I i)) v := by
  unfold grouped mix softmaxVec
  dsimp only
  have hz :
      (∑ j, ((univ.filter (fun i => I i = j)).card : ℝ) * Real.exp (a j)) =
      ∑ i, Real.exp (a (I i)) := by
    rw [← sum_fiberwise univ I (fun i => Real.exp (a (I i)))]
    refine sum_congr rfl fun j _ => ?_
    rw [← nsmul_eq_mul, ← sum_const]
    exact sum_congr rfl fun i hi => by rw [(mem_filter.mp hi).2]
  rw [hz, ← sum_fiberwise univ I (fun i =>
    (Real.exp (a (I i)) / ∑ w, Real.exp (a (I w))) • v i)]
  refine sum_congr rfl fun j _ => ?_
  rw [smul_sum]
  exact sum_congr rfl fun i hi => by rw [(mem_filter.mp hi).2]

/-- **Sound Unified Grouped-Paged Retrieval Certificate (`closedPages`):**
Covers arbitrary disjoint groupings `I : Fin m → Fin g` (including protected sink singletons,
local recency singletons, static outlier singletons, and calibrated compressed page centroids):
if every token key lies within radius `r (I i)` of its group center `c (I i)`, every group
score `a j` satisfies `|a j - ⟪q, c j⟫| + ‖q‖ * r j ≤ d`, value norms obey `‖v i‖ ≤ M`, and
returned output `y` lies within `f` of `grouped I a v`, then
`‖y - mix (fun i => ⟪q, k i⟫) v‖ ≤ (budget M d f n : ℝ)`. -/
theorem closedPages {E K : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup K] [InnerProductSpace ℝ K] {m g : ℕ} (hm : 0 < m)
    (I : Fin m → Fin g)
    (q : K) (k : Fin m → K)
    (c : Fin g → K) (a r : Fin g → ℝ)
    (v : Fin m → E) (y : E)
    (M d f : ℚ) (n : ℕ)
    (hM : 0 ≤ M) (hd : 0 ≤ d)
    (hv : ∀ i, ‖v i‖ ≤ (M : ℝ))
    (hk : ∀ i, ‖c (I i) - k i‖ ≤ r (I i))
    (ha : ∀ j, |a j - inner ℝ q (c j)| + ‖q‖ * r j ≤ (d : ℝ))
    (hf : ‖y - grouped I a v‖ ≤ (f : ℝ)) :
    ‖y - mix (fun i => inner ℝ q (k i)) v‖ ≤ (budget M d f n : ℝ) := by
  rw [grouped_eq] at hf
  refine budgetCert hm _ _ _ _ M d f n hM hd hv ?_ hf
  intro i
  refine (abs_sub_le (a (I i)) (inner ℝ q (c (I i))) (inner ℝ q (k i))).trans ?_
  refine le_trans (add_le_add le_rfl ?_) (ha (I i))
  rw [← inner_sub_right]
  exact (abs_real_inner_le_norm _ _).trans
    (mul_le_mul_of_nonneg_left (hk i) (norm_nonneg _))

/-- **Upgrade 1–3 Per-Group Discrepancy Specializations (`closedPages_singleton_and_calibrated`):**
1. Any exact singleton group (protected sink, local recency token, or static outlier) with
   `c_g = k_i`, `r_g = 0`, `a_g = ⟪q, k_i⟫` contributes **zero** to the score-discrepancy budget.
2. Any calibrated centroid group with `a_g = β * ⟪q, c_g⟫ + b` has exact per-group score
   discrepancy `|(β - 1) * ⟪q, c_g⟫ + b| + ‖q‖ * r_g`. -/
theorem closedPages_singleton_and_calibrated {K : Type*} [NormedAddCommGroup K] [InnerProductSpace ℝ K]
    (q c_g k_i : K) (β b r_g : ℝ) :
    (|inner ℝ q k_i - inner ℝ q k_i| + ‖q‖ * (0 : ℝ) = 0) ∧
    (|(β * inner ℝ q c_g + b) - inner ℝ q c_g| + ‖q‖ * r_g =
      |(β - 1) * inner ℝ q c_g + b| + ‖q‖ * r_g) := by
  constructor
  · simp
  · have h : (β * inner ℝ q c_g + b) - inner ℝ q c_g = (β - 1) * inner ℝ q c_g + b := by ring
    rw [h]

/-! ## 2. Tighter Per-Page Ratio Certificate & Concrete Page-Envelope Instantiation -/

/-- **Abstract Per-Page Ratio Residual Composition Certificate (`ratioCert`):**
Given finite page set `C`, exact page masses `z i` lower-bounded by `L i` (`0 < ∑_{i ∈ C} L i`),
exact page numerators `N i`, approximate centered page residuals `A i`, and per-page residual
error bounds `‖(N i - z i • y) - A i‖ ≤ e i`, the exact dense output `(∑ z i)⁻¹ • ∑ N i` obeys
`‖(∑ z i)⁻¹ • (∑ N i) - y‖ ≤ (‖∑ A i‖ + ∑ e i) / ∑ L i`. -/
theorem ratioCert {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {ι : Type*} (C : Finset ι)
    (z : ι → ℝ) (N A : ι → E)
    (y : E) (L e : ι → ℝ)
    (hp : 0 < ∑ i ∈ C, L i)
    (hl : ∀ i ∈ C, L i ≤ z i)
    (he : ∀ i ∈ C, ‖(N i - z i • y) - A i‖ ≤ e i) :
    ‖(∑ i ∈ C, z i)⁻¹ • (∑ i ∈ C, N i) - y‖ ≤
      (‖∑ i ∈ C, A i‖ + ∑ i ∈ C, e i) / ∑ i ∈ C, L i := by
  have hZ := sum_le_sum hl
  have hZp := hp.trans_le hZ
  apply (le_div_iff₀ hp).mpr
  apply le_trans (mul_le_mul_of_nonneg_left hZ (norm_nonneg _))
  rw [mul_comm, ← Real.norm_of_nonneg hZp.le,
      ← norm_smul, smul_sub,
      Real.norm_of_nonneg hZp.le,
      smul_inv_smul₀ hZp.ne',
      sum_smul, ← sum_sub_distrib]
  let R := ∑ i ∈ C, (N i - z i • y)
  have h := norm_add_le (∑ i ∈ C, A i) (R - ∑ i ∈ C, A i)
  rw [add_sub_cancel] at h
  refine h.trans (add_le_add le_rfl ?_)
  unfold R
  rw [← sum_sub_distrib]
  exact (norm_sum_le _ _).trans (sum_le_sum he)

/-- **Concrete Per-Page Mass & Centered-Value Envelopes (`page_centroid_envelopes`):**
For any nonempty page `P : Finset ι` with centered logits `x : ι → ℝ` (`∑_{j ∈ P} x j = 0`,
`∀ j ∈ P, |x j| ≤ D` with `0 ≤ D`), base score `m`, values `v : ι → E`, value centroid
`vbar = (P.card : ℝ)⁻¹ • ∑_{j ∈ P} v j`, and value radius `Rv` (`∀ j ∈ P, ‖v j - vbar‖ ≤ Rv`):
1. Jensen lower bound on exact page mass: `P.card * exp m ≤ Z`.
2. Secant upper bound on exact page mass: `Z ≤ P.card * exp m * cosh D`.
3. Exact midpoint-shifted centered numerator identity:
   `N - Z • vbar = ∑_{j ∈ P} (exp (m + x j) - exp m * cosh D) • (v j - vbar)`.
4. Sharp centered numerator bound: `‖N - Z • vbar‖ ≤ P.card * exp m * sinh D * Rv`. -/
theorem page_centroid_envelopes {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {ι : Type*}
    (P : Finset ι) (hP : P.Nonempty) (m D Rv : ℝ) (x : ι → ℝ) (v : ι → E)
    (hD : 0 ≤ D) (hsumx : ∑ j ∈ P, x j = 0) (hx : ∀ j ∈ P, |x j| ≤ D)
    (hv : ∀ j ∈ P, ‖v j - (P.card : ℝ)⁻¹ • ∑ i ∈ P, v i‖ ≤ Rv) :
    let vbar : E := (P.card : ℝ)⁻¹ • ∑ i ∈ P, v i
    let Z : ℝ := ∑ j ∈ P, Real.exp (m + x j)
    let N : E := ∑ j ∈ P, Real.exp (m + x j) • v j
    (P.card : ℝ) * Real.exp m ≤ Z ∧
    Z ≤ (P.card : ℝ) * Real.exp m * Real.cosh D ∧
    N - Z • vbar = ∑ j ∈ P, (Real.exp (m + x j) - Real.exp m * Real.cosh D) • (v j - vbar) ∧
    ‖N - Z • vbar‖ ≤ (P.card : ℝ) * Real.exp m * Real.sinh D * Rv := by
  intro vbar Z N
  have hcard_pos : (0 : ℝ) < (P.card : ℝ) := Nat.cast_pos.mpr hP.card_pos
  have hcard_ne : (P.card : ℝ) ≠ 0 := hcard_pos.ne'
  have hexp_split : ∀ j : ι, Real.exp (m + x j) = Real.exp m * Real.exp (x j) :=
    fun j => Real.exp_add m (x j)
  have hZ_fac : Z = Real.exp m * ∑ j ∈ P, Real.exp (x j) := by
    dsimp only [Z]
    simp_rw [hexp_split]
    rw [← mul_sum]
  have hlow_sum : (P.card : ℝ) ≤ ∑ j ∈ P, Real.exp (x j) := by
    have h1 : ∀ j ∈ P, 1 + x j ≤ Real.exp (x j) := fun j _ => by
      linarith [Real.add_one_le_exp (x j)]
    calc
      (P.card : ℝ) = ∑ _j ∈ P, (1 : ℝ) + ∑ j ∈ P, x j := by
        rw [hsumx, add_zero, sum_const, nsmul_eq_mul, mul_one]
      _ = ∑ j ∈ P, (1 + x j) := (sum_add_distrib).symm
      _ ≤ ∑ j ∈ P, Real.exp (x j) := sum_le_sum h1
  have hlow : (P.card : ℝ) * Real.exp m ≤ Z := by
    rw [hZ_fac, mul_comm]
    exact mul_le_mul_of_nonneg_left hlow_sum (Real.exp_pos m).le
  have hhigh_sum : ∑ j ∈ P, Real.exp (x j) ≤ (P.card : ℝ) * Real.cosh D := by
    let α : ℝ := if D = 0 then 0 else Real.sinh D / D
    have h1 : ∀ j ∈ P, Real.exp (x j) ≤ Real.cosh D + α * x j := fun j hj =>
      exp_le_secant_centered hD (hx j hj)
    calc
      ∑ j ∈ P, Real.exp (x j)
          ≤ ∑ j ∈ P, (Real.cosh D + α * x j) := sum_le_sum h1
      _ = ∑ _j ∈ P, Real.cosh D + α * ∑ j ∈ P, x j := by
            rw [sum_add_distrib, ← mul_sum]
      _ = (P.card : ℝ) * Real.cosh D := by
            rw [hsumx, mul_zero, add_zero, sum_const, nsmul_eq_mul]
  have hhigh : Z ≤ (P.card : ℝ) * Real.exp m * Real.cosh D := by
    rw [hZ_fac]
    have h := mul_le_mul_of_nonneg_left hhigh_sum (Real.exp_pos m).le
    linarith
  have hsum_vdev : ∑ j ∈ P, (v j - vbar) = 0 := by
    rw [sum_sub_distrib, sum_const, ← Nat.cast_smul_eq_nsmul ℝ]
    dsimp only [vbar]
    rw [smul_smul, mul_inv_cancel₀ hcard_ne, one_smul, sub_self]
  have hmid : N - Z • vbar =
      ∑ j ∈ P, (Real.exp (m + x j) - Real.exp m * Real.cosh D) • (v j - vbar) := by
    have h1 : N - Z • vbar = ∑ j ∈ P, Real.exp (m + x j) • (v j - vbar) := by
      dsimp only [N, Z]
      rw [sum_smul, ← sum_sub_distrib]
      refine sum_congr rfl fun j _ => ?_
      rw [smul_sub]
    have h2 : ∑ j ∈ P, (Real.exp m * Real.cosh D) • (v j - vbar) = 0 := by
      rw [← smul_sum, hsum_vdev, smul_zero]
    rw [h1]
    have h3 :
        ∑ j ∈ P, (Real.exp (m + x j) - Real.exp m * Real.cosh D) • (v j - vbar) =
        ∑ j ∈ P, Real.exp (m + x j) • (v j - vbar) -
        ∑ j ∈ P, (Real.exp m * Real.cosh D) • (v j - vbar) := by
      rw [← sum_sub_distrib]
      exact sum_congr rfl fun j _ => sub_smul _ _ _
    rw [h3, h2, sub_zero]
  have hnum_bd : ‖N - Z • vbar‖ ≤ (P.card : ℝ) * Real.exp m * Real.sinh D * Rv := by
    rw [hmid]
    refine (norm_sum_le _ _).trans ?_
    calc
      ∑ j ∈ P, ‖(Real.exp (m + x j) - Real.exp m * Real.cosh D) • (v j - vbar)‖
          ≤ ∑ _j ∈ P, (Real.exp m * Real.sinh D * Rv) := by
            refine sum_le_sum fun j hj => ?_
            rw [norm_smul, Real.norm_eq_abs, hexp_split j, ← mul_sub, abs_mul,
              abs_of_pos (Real.exp_pos m)]
            have habs : |Real.exp (x j) - Real.cosh D| ≤ Real.sinh D :=
              abs_exp_sub_cosh_le_sinh (hx j hj)
            have hsinh_nn : 0 ≤ Real.sinh D := sinh_nonneg_of_nonneg hD
            have hterm1 : Real.exp m * |Real.exp (x j) - Real.cosh D| ≤
                Real.exp m * Real.sinh D :=
              mul_le_mul_of_nonneg_left habs (Real.exp_pos m).le
            have h1 := mul_le_mul hterm1 (hv j hj) (norm_nonneg _)
              (mul_nonneg (Real.exp_pos m).le hsinh_nn)
            exact h1
      _ = (P.card : ℝ) * Real.exp m * Real.sinh D * Rv := by
            rw [sum_const, nsmul_eq_mul]; ring
  exact ⟨hlow, hhigh, hmid, hnum_bd⟩

/-- **Concrete Page-Sensitive Grouped-Attention Ratio Certificate (`ratioCert_grouped_page`):**
Instantiates `ratioCert` with `page_centroid_envelopes` across any finite nonempty collection of
nonempty pages `G : Finset κ` with arbitrary approximate masses `Zhat g` (covering calibrated
centroids, damped secants, and exact singletons). Also certifies that any exact singleton page
(`D g = 0`, `Rv g = 0`, `Zhat g = L g`) contributes `0` to the error numerator. -/
theorem ratioCert_grouped_page {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {ι κ : Type*} (G : Finset κ) (hG : G.Nonempty)
    (P : κ → Finset ι) (hP : ∀ g ∈ G, (P g).Nonempty)
    (m D Rv Zhat : κ → ℝ) (x : κ → ι → ℝ) (v : κ → ι → E) (y : E)
    (hD : ∀ g ∈ G, 0 ≤ D g)
    (hsumx : ∀ g ∈ G, ∑ j ∈ P g, x g j = 0)
    (hx : ∀ g ∈ G, ∀ j ∈ P g, |x g j| ≤ D g)
    (hv : ∀ g ∈ G, ∀ j ∈ P g, ‖v g j - ((P g).card : ℝ)⁻¹ • ∑ i ∈ P g, v g i‖ ≤ Rv g) :
    let vbar : κ → E := fun g => ((P g).card : ℝ)⁻¹ • ∑ i ∈ P g, v g i
    let Z : κ → ℝ := fun g => ∑ j ∈ P g, Real.exp (m g + x g j)
    let N : κ → E := fun g => ∑ j ∈ P g, Real.exp (m g + x g j) • v g j
    let L : κ → ℝ := fun g => ((P g).card : ℝ) * Real.exp (m g)
    let U : κ → ℝ := fun g => L g * Real.cosh (D g)
    let eZ : κ → ℝ := fun g => max |L g - Zhat g| |U g - Zhat g|
    let e : κ → ℝ := fun g => eZ g * ‖vbar g - y‖ + L g * Real.sinh (D g) * Rv g
    ‖(∑ g ∈ G, Z g)⁻¹ • (∑ g ∈ G, N g) - y‖ ≤
      (‖∑ g ∈ G, Zhat g • (vbar g - y)‖ + ∑ g ∈ G, e g) / ∑ g ∈ G, L g ∧
    (∀ g ∈ G, D g = 0 → Rv g = 0 → Zhat g = L g → e g = 0) := by
  intro vbar Z N L U eZ e
  have hL_pos : ∀ g ∈ G, 0 < L g := fun g hg =>
    mul_pos (Nat.cast_pos.mpr (hP g hg).card_pos) (Real.exp_pos (m g))
  have hsumL_pos : 0 < ∑ g ∈ G, L g :=
    Finset.sum_pos hL_pos hG
  have hlow : ∀ g ∈ G, L g ≤ Z g := fun g hg =>
    (page_centroid_envelopes (P g) (hP g hg) (m g) (D g) (Rv g) (x g) (v g)
      (hD g hg) (hsumx g hg) (hx g hg) (hv g hg)).1
  have hres : ∀ g ∈ G, ‖(N g - Z g • y) - Zhat g • (vbar g - y)‖ ≤ e g := by
    intro g hg
    have henv := page_centroid_envelopes (P g) (hP g hg) (m g) (D g) (Rv g) (x g) (v g)
      (hD g hg) (hsumx g hg) (hx g hg) (hv g hg)
    have hZ_lo : L g ≤ Z g := henv.1
    have hZ_hi : Z g ≤ U g := henv.2.1
    have hZ_diff : |Z g - Zhat g| ≤ eZ g := by
      apply abs_le.mpr
      constructor
      · have h1 : L g - Zhat g ≤ Z g - Zhat g := by linarith
        have h2 : -|L g - Zhat g| ≤ L g - Zhat g := neg_abs_le _
        have h3 : |L g - Zhat g| ≤ eZ g := le_max_left _ _
        linarith
      · have h1 : Z g - Zhat g ≤ U g - Zhat g := by linarith
        have h2 : U g - Zhat g ≤ |U g - Zhat g| := le_abs_self _
        have h3 : |U g - Zhat g| ≤ eZ g := le_max_right _ _
        linarith
    have hsplit : (N g - Z g • y) - Zhat g • (vbar g - y) =
        (Z g - Zhat g) • (vbar g - y) + (N g - Z g • vbar g) := by
      rw [sub_smul, smul_sub, smul_sub]
      abel
    rw [hsplit]
    refine (norm_add_le _ _).trans ?_
    have hterm1 : ‖(Z g - Zhat g) • (vbar g - y)‖ ≤ eZ g * ‖vbar g - y‖ := by
      rw [norm_smul, Real.norm_eq_abs]
      exact mul_le_mul_of_nonneg_right hZ_diff (norm_nonneg _)
    exact add_le_add hterm1 henv.2.2.2
  have hmain := ratioCert G Z N (fun g => Zhat g • (vbar g - y)) y L e hsumL_pos hlow hres
  refine ⟨hmain, ?_⟩
  intro g _ hDg hRvg hZhat
  dsimp only [e, eZ, U]
  rw [hDg, hRvg, hZhat, Real.cosh_zero, Real.sinh_zero]
  simp

/-! ## 3. Exact Centered-Key Outlier Dispersion Reduction & Key Geometry -/

/-- **Exact Centered-Key Outlier Dispersion Reduction & Global Optimality (`outlier_dispersion_reduction`):**
For any finite page `P : Finset ι` with `2 ≤ P.card` and keys `k : ι → K` in a real inner product
space, let `n = (P.card : ℝ)`, `kbar = n⁻¹ • ∑_{j ∈ P} k j`, and total squared key dispersion
`J = ∑_{j ∈ P} ‖k j - kbar‖²`. Removing any candidate `i ∈ P` leaves residual centroid
`kbar_minus i = (n - 1)⁻¹ • ∑_{j ∈ P.erase i} k j` and residual dispersion
`J_minus i = ∑_{j ∈ P.erase i} ‖k j - kbar_minus i‖²`. Then:
1. Exact centroid shift: `kbar_minus i - kbar = -((n - 1)⁻¹) • (k i - kbar)`.
2. Exact residual dispersion identity: `J_minus i = J - (n / (n - 1)) * ‖k i - kbar‖²`.
3. Exact `IsLeast` global optimality: any `i_star ∈ P` maximizing `‖k j - kbar‖²` over `j ∈ P`
   achieves `J_minus i_star ≤ J_minus j` for all `j ∈ P` and is the `IsLeast` minimum of
   `{r : ℝ | ∃ j ∈ P, r = J_minus j}`. -/
theorem outlier_dispersion_reduction {K : Type*} [NormedAddCommGroup K] [InnerProductSpace ℝ K]
    {ι : Type*} (P : Finset ι) (hP : 2 ≤ P.card) (k : ι → K) :
    open scoped Classical in
    let n : ℝ := (P.card : ℝ)
    let kbar : K := n⁻¹ • ∑ j ∈ P, k j
    let J : ℝ := ∑ j ∈ P, ‖k j - kbar‖ ^ 2
    let kbar_minus : ι → K := fun i => (n - 1)⁻¹ • ∑ j ∈ P.erase i, k j
    let J_minus : ι → ℝ := fun i => ∑ j ∈ P.erase i, ‖k j - kbar_minus i‖ ^ 2
    (∀ i ∈ P, kbar_minus i - kbar = -((n - 1)⁻¹) • (k i - kbar)) ∧
    (∀ i ∈ P, J_minus i = J - (n / (n - 1)) * ‖k i - kbar‖ ^ 2) ∧
    (∀ i_star ∈ P, (∀ j ∈ P, ‖k j - kbar‖ ^ 2 ≤ ‖k i_star - kbar‖ ^ 2) →
      (∀ j ∈ P, J_minus i_star ≤ J_minus j) ∧
      IsLeast {r : ℝ | ∃ j ∈ P, r = J_minus j} (J_minus i_star)) := by
  classical
  intro n kbar J kbar_minus J_minus
  have hn_ge2 : (2 : ℝ) ≤ n := by dsimp only [n]; exact_mod_cast hP
  have hn_pos : 0 < n := by linarith
  have hn_ne : n ≠ 0 := hn_pos.ne'
  have hnm1_pos : 0 < n - 1 := by linarith
  have hnm1_ne : n - 1 ≠ 0 := hnm1_pos.ne'
  have hsum_k : ∑ j ∈ P, k j = n • kbar := by
    dsimp only [kbar]
    rw [smul_smul, mul_inv_cancel₀ hn_ne, one_smul]
  have hsum_dev : ∑ j ∈ P, (k j - kbar) = 0 := by
    rw [sum_sub_distrib, sum_const, ← Nat.cast_smul_eq_nsmul ℝ, hsum_k, sub_self]
  have hshift : ∀ i ∈ P, kbar_minus i - kbar = -((n - 1)⁻¹) • (k i - kbar) := by
    intro i hi
    have herase_k : ∑ j ∈ P.erase i, k j = n • kbar - k i := by
      have h := Finset.add_sum_erase P k hi
      rw [hsum_k] at h
      exact eq_sub_of_add_eq' h
    have hnum : ∑ j ∈ P.erase i, k j - (n - 1) • kbar = -(k i - kbar) := by
      rw [herase_k, sub_smul, one_smul]
      abel
    have hmul : (n - 1) • (kbar_minus i - kbar) = -(k i - kbar) := by
      dsimp only [kbar_minus]
      rw [smul_sub, smul_smul, mul_inv_cancel₀ hnm1_ne, one_smul, hnum]
    calc
      kbar_minus i - kbar
          = ((n - 1)⁻¹ * (n - 1)) • (kbar_minus i - kbar) := by
            rw [inv_mul_cancel₀ hnm1_ne, one_smul]
      _ = (n - 1)⁻¹ • ((n - 1) • (kbar_minus i - kbar)) := by rw [mul_smul]
      _ = (n - 1)⁻¹ • (-(k i - kbar)) := by rw [hmul]
      _ = -((n - 1)⁻¹) • (k i - kbar) := by rw [smul_neg, neg_smul]
  have hred : ∀ i ∈ P, J_minus i = J - (n / (n - 1)) * ‖k i - kbar‖ ^ 2 := by
    intro i hi
    let c : ℝ := (n - 1)⁻¹
    have hcard_erase : ((P.erase i).card : ℝ) = n - 1 := by
      rw [Finset.card_erase_of_mem hi, Nat.cast_sub (by omega : 1 ≤ P.card), Nat.cast_one]
    have hsum_erase_dev : ∑ j ∈ P.erase i, (k j - kbar) = -(k i - kbar) := by
      have h := Finset.add_sum_erase P (fun j => k j - kbar) hi
      rw [hsum_dev] at h
      exact eq_neg_of_add_eq_zero_right h
    have hsum_erase_sq : ∑ j ∈ P.erase i, ‖k j - kbar‖ ^ 2 = J - ‖k i - kbar‖ ^ 2 := by
      have h := Finset.add_sum_erase P (fun j => ‖k j - kbar‖ ^ 2) hi
      exact eq_sub_of_add_eq' h
    have hterm : ∀ j ∈ P.erase i,
        ‖k j - kbar_minus i‖ ^ 2 =
          ‖k j - kbar‖ ^ 2 + 2 * inner ℝ (k j - kbar) (c • (k i - kbar)) +
            ‖c • (k i - kbar)‖ ^ 2 := by
      intro j _
      have hrew : k j - kbar_minus i = (k j - kbar) + c • (k i - kbar) := by
        have hs := hshift i hi
        dsimp only [c]
        rw [neg_smul] at hs
        have hkb : kbar_minus i = kbar - (n - 1)⁻¹ • (k i - kbar) := eq_add_of_sub_eq hs |> fun h => by
          rw [add_comm] at h; simpa [sub_eq_add_neg] using h
        rw [hkb]
        abel
      rw [hrew, norm_add_sq_real]
    have hcross : ∑ j ∈ P.erase i, (2 * inner ℝ (k j - kbar) (c • (k i - kbar))) =
        -(2 * c) * ‖k i - kbar‖ ^ 2 := by
      rw [← mul_sum, ← sum_inner, hsum_erase_dev, inner_neg_left, inner_smul_right,
        real_inner_self_eq_norm_sq]
      ring
    have hconst : ∑ _j ∈ P.erase i, ‖c • (k i - kbar)‖ ^ 2 = c * ‖k i - kbar‖ ^ 2 := by
      rw [sum_const, nsmul_eq_mul, hcard_erase, norm_smul, Real.norm_eq_abs,
        abs_of_pos (inv_pos.mpr hnm1_pos), mul_pow]
      dsimp only [c]
      field_simp [hnm1_ne]
    calc
      J_minus i
          = ∑ j ∈ P.erase i, (‖k j - kbar‖ ^ 2 +
              2 * inner ℝ (k j - kbar) (c • (k i - kbar)) + ‖c • (k i - kbar)‖ ^ 2) :=
            sum_congr rfl hterm
      _ = (∑ j ∈ P.erase i, ‖k j - kbar‖ ^ 2) +
            (∑ j ∈ P.erase i, 2 * inner ℝ (k j - kbar) (c • (k i - kbar))) +
            (∑ _j ∈ P.erase i, ‖c • (k i - kbar)‖ ^ 2) := by
            rw [sum_add_distrib, sum_add_distrib]
      _ = (J - ‖k i - kbar‖ ^ 2) + (-(2 * c) * ‖k i - kbar‖ ^ 2) + (c * ‖k i - kbar‖ ^ 2) := by
            rw [hsum_erase_sq, hcross, hconst]
      _ = J - (n / (n - 1)) * ‖k i - kbar‖ ^ 2 := by
            dsimp only [c]
            field_simp [hnm1_ne]
            ring
  refine ⟨hshift, hred, ?_⟩
  intro i_star hi_star hmax
  have hfac_pos : 0 < n / (n - 1) := div_pos hn_pos hnm1_pos
  have hdom : ∀ j ∈ P, J_minus i_star ≤ J_minus j := by
    intro j hj
    rw [hred i_star hi_star, hred j hj]
    have hmul := mul_le_mul_of_nonneg_left (hmax j hj) hfac_pos.le
    linarith
  refine ⟨hdom, ⟨⟨i_star, hi_star, rfl⟩, ?_⟩⟩
  rintro r ⟨j, hj, rfl⟩
  exact hdom j hj

/-- **Sharp Directional-to-RMS Score Bound for Zero-Mean Pages (`centered_score_linf_le_sqrt_sub_one_sigma`):**
For any nonempty finite page `P : Finset ι` and zero-mean scores `x : ι → ℝ` (`∑_{j ∈ P} x j = 0`),
every `i ∈ P` satisfies:
1. `(P.card : ℝ) * x i ^ 2 ≤ ((P.card : ℝ) - 1) * ∑_{j ∈ P} x j ^ 2`, and
2. `|x i| ≤ Real.sqrt ((P.card : ℝ) - 1) * Real.sqrt ((∑_{j ∈ P} x j ^ 2) / P.card)`. -/
theorem centered_score_linf_le_sqrt_sub_one_sigma {ι : Type*}
    (P : Finset ι) (hP : P.Nonempty) (x : ι → ℝ) (hsum : ∑ j ∈ P, x j = 0) :
    ∀ i ∈ P,
      (P.card : ℝ) * x i ^ 2 ≤ ((P.card : ℝ) - 1) * ∑ j ∈ P, x j ^ 2 ∧
      |x i| ≤ Real.sqrt ((P.card : ℝ) - 1) * Real.sqrt ((∑ j ∈ P, x j ^ 2) / (P.card : ℝ)) := by
  classical
  intro i hi
  have hcard_pos : (0 : ℝ) < (P.card : ℝ) := Nat.cast_pos.mpr hP.card_pos
  have hcard_ge1 : (1 : ℝ) ≤ (P.card : ℝ) := by exact_mod_cast hP.card_pos
  have hcard_erase : ((P.erase i).card : ℝ) = (P.card : ℝ) - 1 := by
    rw [Finset.card_erase_of_mem hi, Nat.cast_sub hP.card_pos, Nat.cast_one]
  have hsum_erase : ∑ j ∈ P.erase i, x j = -x i := by
    have h := Finset.add_sum_erase P x hi
    rw [hsum] at h
    exact eq_neg_of_add_eq_zero_right h
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (P.erase i) (fun _ => (1 : ℝ)) x
  simp only [one_mul, one_pow, sum_const, nsmul_eq_mul, mul_one, hcard_erase, hsum_erase,
    neg_sq] at hcs
  have hsum_sq_split : x i ^ 2 + ∑ j ∈ P.erase i, x j ^ 2 = ∑ j ∈ P, x j ^ 2 :=
    Finset.add_sum_erase P (fun j => x j ^ 2) hi
  have hquad : (P.card : ℝ) * x i ^ 2 ≤ ((P.card : ℝ) - 1) * ∑ j ∈ P, x j ^ 2 := by
    nlinarith
  refine ⟨hquad, ?_⟩
  have hdiv : x i ^ 2 ≤ ((P.card : ℝ) - 1) * ((∑ j ∈ P, x j ^ 2) / (P.card : ℝ)) := by
    rw [mul_div_assoc', le_div_iff₀ hcard_pos]
    linarith
  have hsqrt := Real.sqrt_le_sqrt hdiv
  rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul (by linarith)] at hsqrt
  exact hsqrt

/-- **Common Page-Center RoPE De-Rotation Invariance (`rope_common_derotation_invariance`):**
Applying any common linear isometry `U : K →ₗᵢ[ℝ] K` (such as a page-center RoPE rotation
`R(-c)`) to every key in a page leaves all centered Euclidean key distances identically unchanged:
`‖U (k j) - (P.card : ℝ)⁻¹ • ∑ i ∈ P, U (k i)‖ = ‖k j - (P.card : ℝ)⁻¹ • ∑ i ∈ P, k i‖`. -/
theorem rope_common_derotation_invariance {K : Type*} [NormedAddCommGroup K] [InnerProductSpace ℝ K]
    {ι : Type*} (P : Finset ι) (U : K →ₗᵢ[ℝ] K) (k : ι → K) (j : ι) :
    ‖U (k j) - (P.card : ℝ)⁻¹ • ∑ i ∈ P, U (k i)‖ =
      ‖k j - (P.card : ℝ)⁻¹ • ∑ i ∈ P, k i‖ := by
  have hlin : U (k j - (P.card : ℝ)⁻¹ • ∑ i ∈ P, k i) =
      U (k j) - (P.card : ℝ)⁻¹ • ∑ i ∈ P, U (k i) := by
    rw [map_sub, map_smul, map_sum]
  rw [← hlin, U.norm_map]

/-! ## 4. Structural Failure Theorems of Isotropic `paged_secant` -/

/-- Exact-covariance secant conditional token weight on a page of size `P` with radius `D`
and centered token logits `x`: `(1 / P) * (1 + x j * tanh D / D)` (with continuous limit
`1 / P` at `D = 0`). -/
noncomputable def secantCondWeight (P : ℕ) (D : ℝ) (x : Fin P → ℝ) (j : Fin P) : ℝ :=
  (1 / (P : ℝ)) * (1 + if D = 0 then 0 else x j * (Real.tanh D / D))

/-- **Absolute `2 / P` Selectivity Ceiling & Exact-Covariance Mixture Identity of `paged_secant`
(`secant_selectivity_ceiling`):**
For any page size `P > 0`, radius `D ≥ 0`, and zero-mean centered logits `x : Fin P → ℝ` with
`∀ j, |x j| ≤ D`:
1. Exact normalization: `∑ j, secantCondWeight P D x j = 1`.
2. Two-sided probability envelope:
   `(1 - tanh D) / P ≤ secantCondWeight P D x j ≤ (1 + tanh D) / P`.
3. Strict positivity and absolute selectivity ceiling:
   `0 < secantCondWeight P D x j` and `secantCondWeight P D x j < 2 / P` (hence `≤ 2 / P`).
4. Exact-covariance `paged_secant` mixture identity: for any base score `m : ℝ` and values
   `v : Fin P → E` with centroid `vbar = (P : ℝ)⁻¹ • ∑ j, v j`, the deployed secant ratio
   `Z_hat⁻¹ • N_hat` with `Z_hat = P * exp m * cosh D` and
   `N_hat = exp m • ((P * cosh D) • vbar + (if D = 0 then 0 else sinh D / D) • ∑ j, x j • (v j - vbar))`
   equals `∑ j, secantCondWeight P D x j • v j` identically. -/
theorem secant_selectivity_ceiling {P : ℕ} (hP : 0 < P) (D : ℝ) (hD : 0 ≤ D)
    (x : Fin P → ℝ) (hsum : ∑ j : Fin P, x j = 0) (hx : ∀ j : Fin P, |x j| ≤ D) :
    (∑ j : Fin P, secantCondWeight P D x j = 1) ∧
    (∀ j : Fin P,
      (1 - Real.tanh D) / (P : ℝ) ≤ secantCondWeight P D x j ∧
      secantCondWeight P D x j ≤ (1 + Real.tanh D) / (P : ℝ)) ∧
    (∀ j : Fin P, 0 < secantCondWeight P D x j ∧ secantCondWeight P D x j < 2 / (P : ℝ)) ∧
    (∀ {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (m : ℝ) (v : Fin P → E),
      let vbar : E := ((P : ℝ)⁻¹) • ∑ j : Fin P, v j
      let Z_hat : ℝ := (P : ℝ) * Real.exp m * Real.cosh D
      let N_hat : E := Real.exp m • (((P : ℝ) * Real.cosh D) • vbar +
        (if D = 0 then 0 else Real.sinh D / D) • ∑ j : Fin P, x j • (v j - vbar))
      Z_hat⁻¹ • N_hat = ∑ j : Fin P, secantCondWeight P D x j • v j) := by
  have hPpos : (0 : ℝ) < (P : ℝ) := Nat.cast_pos.mpr hP
  have hPne : (P : ℝ) ≠ 0 := hPpos.ne'
  have htanh_lt : Real.tanh D < 1 := tanh_lt_one D
  have hnorm : ∑ j : Fin P, secantCondWeight P D x j = 1 := by
    unfold secantCondWeight
    rw [← mul_sum, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    by_cases hD0 : D = 0
    · simp only [hD0, ↓reduceIte, sum_const_zero, add_zero]
      field_simp [hPne]
    · simp only [hD0, ↓reduceIte]
      rw [← sum_mul, hsum, zero_mul, add_zero]
      field_simp [hPne]
  have hbounds : ∀ j : Fin P,
      (1 - Real.tanh D) / (P : ℝ) ≤ secantCondWeight P D x j ∧
      secantCondWeight P D x j ≤ (1 + Real.tanh D) / (P : ℝ) := by
    intro j
    unfold secantCondWeight
    rcases eq_or_lt_of_le hD with rfl | hDpos
    · simp [Real.tanh_zero, one_div]
    · have hDne : D ≠ 0 := hDpos.ne'
      simp only [hDne, ↓reduceIte]
      have hxb := abs_le.mp (hx j)
      have hslope_nn : 0 ≤ Real.tanh D / D :=
        div_nonneg (tanh_nonneg_of_nonneg hD) hDpos.le
      have hlo : -Real.tanh D ≤ x j * (Real.tanh D / D) := by
        have h := mul_le_mul_of_nonneg_right hxb.1 hslope_nn
        have heq : (-D) * (Real.tanh D / D) = -Real.tanh D := by field_simp [hDne]
        linarith
      have hhi : x j * (Real.tanh D / D) ≤ Real.tanh D := by
        have h := mul_le_mul_of_nonneg_right hxb.2 hslope_nn
        have heq : D * (Real.tanh D / D) = Real.tanh D := by field_simp [hDne]
        linarith
      constructor
      · rw [div_le_iff₀ hPpos, one_div]
        have hmul : (P : ℝ)⁻¹ * (1 + x j * (Real.tanh D / D)) * (P : ℝ) =
            1 + x j * (Real.tanh D / D) := by field_simp [hPne]
        linarith
      · rw [le_div_iff₀ hPpos, one_div]
        have hmul : (P : ℝ)⁻¹ * (1 + x j * (Real.tanh D / D)) * (P : ℝ) =
            1 + x j * (Real.tanh D / D) := by field_simp [hPne]
        linarith
  refine ⟨hnorm, hbounds, ?_, ?_⟩
  · intro j
    have hb := hbounds j
    have hpos : 0 < (1 - Real.tanh D) / (P : ℝ) := div_pos (by linarith) hPpos
    have hlt : (1 + Real.tanh D) / (P : ℝ) < 2 / (P : ℝ) :=
      div_lt_div_of_pos_right (by linarith) hPpos
    exact ⟨lt_of_lt_of_le hpos hb.1, lt_of_le_of_lt hb.2 hlt⟩
  · intro E _ _ m v vbar Z_hat N_hat
    have hEm_ne : Real.exp m ≠ 0 := (Real.exp_pos m).ne'
    have hcosh_ne : Real.cosh D ≠ 0 := (Real.cosh_pos D).ne'
    have hcov_center : ∑ j : Fin P, x j • (v j - vbar) = ∑ j : Fin P, x j • v j := by
      have hsub : ∑ j : Fin P, x j • (v j - vbar) =
          (∑ j : Fin P, x j • v j) - (∑ j : Fin P, x j) • vbar := by
        rw [sum_smul, ← sum_sub_distrib]
        exact sum_congr rfl fun j _ => smul_sub _ _ _
      rw [hsub, hsum, zero_smul, sub_zero]
    dsimp only [Z_hat, N_hat, vbar]
    rw [hcov_center, smul_smul, smul_add, smul_smul, smul_smul, smul_smul, smul_sum, smul_sum,
      ← sum_add_distrib]
    refine sum_congr rfl fun j _ => ?_
    rw [smul_smul, ← add_smul]
    congr 1
    unfold secantCondWeight
    by_cases hD0 : D = 0
    · simp only [hD0, ↓reduceIte, Real.cosh_zero, mul_one, mul_zero, zero_mul, add_zero]
      field_simp [hPne, hEm_ne]
    · simp only [hD0, ↓reduceIte]
      rw [Real.tanh_eq_sinh_div_cosh]
      field_simp [hPne, hEm_ne, hcosh_ne, hD0]

/-- **Concrete `P = 4` Attention-Sink Failure Witness (`secant_sink_separation_p4`):**
On a `P = 4` page with scores `s = ![6, 0, 0, 0]` (centered `x = ![9/2, -3/2, -3/2, -3/2]`):
1. The true softmax sink probability satisfies `99 / 100 < softmaxVec s 0`.
2. For EVERY radius `D ≥ 9 / 2` (including the exact directional maximum `D = 9 / 2` and any
   isotropic radius `D = 14`), the exact-covariance secant assigns `secantCondWeight 4 D x 0 < 1 / 2`.
3. Consequently, the sink probability error strictly exceeds `49 / 100` regardless of radius.
4. By contrast, extracting position `0` as an exact singleton group (`I = ![0, 1, 1, 1]`,
   `a = ![6, 0]`) recovers `grouped I a v = mix s v` identically (zero error) for every value
   assignment `v : Fin 4 → E`. -/
theorem secant_sink_separation_p4 :
    let s : Fin 4 → ℝ := ![6, 0, 0, 0]
    let x : Fin 4 → ℝ := ![9 / 2, -3 / 2, -3 / 2, -3 / 2]
    let I_sink : Fin 4 → Fin 2 := ![0, 1, 1, 1]
    let a_sink : Fin 2 → ℝ := ![6, 0]
    (99 / 100 : ℝ) < softmaxVec s 0 ∧
    (∀ D : ℝ, (9 / 2 : ℝ) ≤ D →
      secantCondWeight 4 D x 0 < 1 / 2 ∧
      (49 / 100 : ℝ) < softmaxVec s 0 - secantCondWeight 4 D x 0) ∧
    (∀ {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (v : Fin 4 → E),
      grouped I_sink a_sink v = mix s v) := by
  intro s x I_sink a_sink
  have he6 : (400 : ℝ) < Real.exp 6 := by
    have h1 := exp_one_ge_rational
    have h6 := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 1957 / 720) h1 6
    rw [← Real.exp_nat_mul] at h6
    norm_num at h6 ⊢
    linarith
  have hsum_s : ∑ w : Fin 4, Real.exp (s w) = Real.exp 6 + 3 := by
    rw [Fin.sum_univ_four]
    simp [s]
    ring
  have hsm0 : (99 / 100 : ℝ) < softmaxVec s 0 := by
    unfold softmaxVec
    rw [hsum_s]
    simp only [s, Matrix.cons_val_zero]
    rw [lt_div_iff₀ (by linarith)]
    linarith
  refine ⟨hsm0, ?_, ?_⟩
  · intro D hD
    have hsumx : ∑ j : Fin 4, x j = 0 := by
      rw [Fin.sum_univ_four]
      simp [x]
      ring
    have hx : ∀ j : Fin 4, |x j| ≤ D := by
      intro j
      fin_cases j <;> simp [x] <;> rw [abs_le] <;> constructor <;> linarith
    have hceil := (secant_selectivity_ceiling.{0} (by norm_num : 0 < 4) D (by linarith) x hsumx hx).2.2.1 0
    have hlt_half : secantCondWeight 4 D x 0 < 1 / 2 := by
      have h24 : (2 / (4 : ℝ)) = 1 / 2 := by norm_num
      linarith [hceil.2]
    exact ⟨hlt_half, by linarith⟩
  · intro E _ _ v
    rw [grouped_eq]
    congr 1
    funext i
    fin_cases i <;> rfl

/-- **Isotropic `cosh(D)` Exponential Mass-Inflation Separation (`isotropic_cosh_mass_inflation`):**
1. **Nonnegative log-mass bias:** For any `P > 0`, `D ≥ 0`, and zero-mean scores `x : Fin P → ℝ`
   with `|x j| ≤ D`, `1 ≤ (∑ exp (x j)) / P ≤ cosh D` and
   `0 ≤ Real.log (Real.cosh D) - Real.log ((∑ j, Real.exp (x j)) / P)`.
2. **Exact orthogonal-residual zero-variation separation:** For any `P > 0`, query `q`, keys
   `k : Fin P → K` with centroid `kbar = (P : ℝ)⁻¹ • ∑ k j` whose residuals `k j - kbar` are all
   orthogonal to `q` (`∀ j, inner ℝ q (k j - kbar) = 0`), and any isotropic radius `D > 0`:
   - Exact page mass equals `Z_exact = P * exp (inner ℝ q kbar)`, identical to the multiplicity-
     preserving grouped centroid mass (zero mass error) and yielding exact conditional value `vbar`.
   - Yet the isotropic secant estimates `Z_sec = P * exp (inner ℝ q kbar) * cosh D > Z_exact`,
     with exact multiplicative inflation factor `Z_sec / Z_exact = Real.cosh D > 1`.
   - Combined with any exact local mass `Z_loc > 0`, letting `ρ = Z_exact / (Z_loc + Z_exact)` and
     `ρ_hat = Z_sec / (Z_loc + Z_sec)`, we have strict remote-mass dominance `ρ < ρ_hat` and
     exact distortion identity `ρ_hat = (Real.cosh D * ρ) / (1 - ρ + Real.cosh D * ρ)`.
3. **High-dimensional `d_h = 256` magnitude witness:** For every `D ≥ 14`, `600000 < Real.cosh D`. -/
theorem isotropic_cosh_mass_inflation :
    (∀ {P : ℕ} (_hP : 0 < P) (D : ℝ), 0 ≤ D →
      ∀ (x : Fin P → ℝ), (∑ j : Fin P, x j = 0) → (∀ j : Fin P, |x j| ≤ D) →
        1 ≤ (∑ j : Fin P, Real.exp (x j)) / (P : ℝ) ∧
        (∑ j : Fin P, Real.exp (x j)) / (P : ℝ) ≤ Real.cosh D ∧
        0 ≤ Real.log (Real.cosh D) - Real.log ((∑ j : Fin P, Real.exp (x j)) / (P : ℝ))) ∧
    (∀ {K E : Type*} [NormedAddCommGroup K] [InnerProductSpace ℝ K]
      [NormedAddCommGroup E] [NormedSpace ℝ E] {P : ℕ} (_hP : 0 < P)
      (q : K) (k : Fin P → K) (v : Fin P → E) (D Z_loc : ℝ),
      0 < D → 0 < Z_loc →
      let kbar : K := ((P : ℝ)⁻¹) • ∑ j : Fin P, k j
      let vbar : E := ((P : ℝ)⁻¹) • ∑ j : Fin P, v j
      (∀ j : Fin P, inner ℝ q (k j - kbar) = 0) →
      let Z_exact : ℝ := ∑ j : Fin P, Real.exp (inner ℝ q (k j))
      let Z_cent : ℝ := (P : ℝ) * Real.exp (inner ℝ q kbar)
      let Z_sec : ℝ := (P : ℝ) * Real.exp (inner ℝ q kbar) * Real.cosh D
      let ρ : ℝ := Z_exact / (Z_loc + Z_exact)
      let ρ_hat : ℝ := Z_sec / (Z_loc + Z_sec)
      Z_exact = Z_cent ∧
      (Z_exact⁻¹ • ∑ j : Fin P, Real.exp (inner ℝ q (k j)) • v j) = vbar ∧
      Z_exact < Z_sec ∧
      Z_sec / Z_exact = Real.cosh D ∧
      1 < Real.cosh D ∧
      ρ < ρ_hat ∧
      ρ_hat = (Real.cosh D * ρ) / (1 - ρ + Real.cosh D * ρ)) ∧
    (∀ D : ℝ, (14 : ℝ) ≤ D → (600000 : ℝ) < Real.cosh D) := by
  have hcosh_gt_one : ∀ {D : ℝ}, 0 < D → 1 < Real.cosh D := by
    intro D hD
    rw [Real.cosh_eq]
    have hgt : 1 < Real.exp D := Real.one_lt_exp_iff.mpr hD
    have hprod : Real.exp D * Real.exp (-D) = 1 := by rw [← Real.exp_add]; simp
    have hpos : 0 < Real.exp D := Real.exp_pos D
    have hsq : 0 < (Real.exp D - 1) ^ 2 := sq_pos_of_pos (by linarith)
    nlinarith
  refine ⟨?_, ?_, ?_⟩
  · intro P hP D hD x hsum hx
    have hPpos : (0 : ℝ) < (P : ℝ) := Nat.cast_pos.mpr hP
    have hne : (Finset.univ : Finset (Fin P)).Nonempty :=
      ⟨⟨0, hP⟩, Finset.mem_univ _⟩
    have henv := page_centroid_envelopes (Finset.univ : Finset (Fin P)) hne 0 D 0 x
      (fun _ => (0 : ℝ)) hD hsum (fun j _ => hx j) (fun _ _ => by simp)
    simp only [card_univ, Fintype.card_fin, Real.exp_zero, mul_one, zero_add] at henv
    have h1 : 1 ≤ (∑ j : Fin P, Real.exp (x j)) / (P : ℝ) :=
      (one_le_div hPpos).mpr henv.1
    have h2 : (∑ j : Fin P, Real.exp (x j)) / (P : ℝ) ≤ Real.cosh D :=
      (div_le_iff₀ hPpos).mpr (by linarith [henv.2.1])
    have hpos : 0 < (∑ j : Fin P, Real.exp (x j)) / (P : ℝ) := by linarith
    have hlog : Real.log ((∑ j : Fin P, Real.exp (x j)) / (P : ℝ)) ≤ Real.log (Real.cosh D) :=
      Real.log_le_log hpos h2
    exact ⟨h1, h2, by linarith⟩
  · intro K E _ _ _ _ P hP q k v D Z_loc hD hZloc kbar vbar horth Z_exact Z_cent Z_sec ρ ρ_hat
    have hPpos : (0 : ℝ) < (P : ℝ) := Nat.cast_pos.mpr hP
    have hPne : (P : ℝ) ≠ 0 := hPpos.ne'
    have hscore : ∀ j : Fin P, inner ℝ q (k j) = inner ℝ q kbar := by
      intro j
      have h := horth j
      rw [inner_sub_right] at h
      linarith
    have hZeq : Z_exact = Z_cent := by
      dsimp only [Z_exact, Z_cent]
      simp_rw [hscore]
      rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hval : (Z_exact⁻¹ • ∑ j : Fin P, Real.exp (inner ℝ q (k j)) • v j) = vbar := by
      rw [hZeq]
      dsimp only [Z_cent, vbar]
      simp_rw [hscore]
      rw [← smul_sum, smul_smul]
      have he_ne : Real.exp (inner ℝ q kbar) ≠ 0 := (Real.exp_pos _).ne'
      have hcoef : ((P : ℝ) * Real.exp (inner ℝ q kbar))⁻¹ * Real.exp (inner ℝ q kbar) =
          (P : ℝ)⁻¹ := by
        field_simp [hPne, he_ne]
      rw [hcoef]
    have hZpos : 0 < Z_exact := by
      rw [hZeq]
      exact mul_pos hPpos (Real.exp_pos _)
    have hcosh : 1 < Real.cosh D := hcosh_gt_one hD
    have hZsec_eq : Z_sec = Z_exact * Real.cosh D := by
      dsimp only [Z_sec]
      rw [hZeq]
    have hZlt : Z_exact < Z_sec := by
      rw [hZsec_eq]
      nlinarith
    have hratio : Z_sec / Z_exact = Real.cosh D := by
      rw [hZsec_eq, mul_div_cancel_left₀ _ hZpos.ne']
    have hden1 : 0 < Z_loc + Z_exact := by linarith
    have hden2 : 0 < Z_loc + Z_sec := by linarith
    have hρ_lt : ρ < ρ_hat := by
      dsimp only [ρ, ρ_hat]
      rw [div_lt_div_iff₀ hden1 hden2]
      nlinarith
    have hρ_id : ρ_hat = (Real.cosh D * ρ) / (1 - ρ + Real.cosh D * ρ) := by
      dsimp only [ρ, ρ_hat]
      rw [hZsec_eq]
      have h1m : 1 - Z_exact / (Z_loc + Z_exact) +
          Real.cosh D * (Z_exact / (Z_loc + Z_exact)) =
          (Z_loc + Z_exact * Real.cosh D) / (Z_loc + Z_exact) := by
        field_simp [hden1.ne']
        ring
      calc
        (Z_exact * Real.cosh D) / (Z_loc + Z_exact * Real.cosh D)
            = ((Real.cosh D * Z_exact) / (Z_loc + Z_exact)) /
                ((Z_loc + Z_exact * Real.cosh D) / (Z_loc + Z_exact)) := by
              rw [div_div_div_cancel_right₀ hden1.ne', mul_comm]
        _ = (Real.cosh D * (Z_exact / (Z_loc + Z_exact))) /
              (1 - Z_exact / (Z_loc + Z_exact) + Real.cosh D * (Z_exact / (Z_loc + Z_exact))) := by
              rw [h1m, mul_div_assoc]
    exact ⟨hZeq, hval, hZlt, hratio, hcosh, hρ_lt, hρ_id⟩
  · intro D hD
    have h1 := exp_one_ge_rational
    have h14 := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 1957 / 720) h1 14
    rw [← Real.exp_nat_mul] at h14
    have hmono : Real.exp 14 ≤ Real.exp D := Real.exp_le_exp.mpr hD
    rw [Real.cosh_eq]
    have hpos_neg : 0 < Real.exp (-D) := Real.exp_pos (-D)
    norm_num at h14 ⊢
    linarith

end Chord.V73.GroupedPaged
