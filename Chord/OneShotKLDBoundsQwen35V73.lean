-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.Sub5PctCompressionOptimalityV73
import Chord.AttnToDeltaTransportV73

/-!
# Chord v7.3 — One-Shot / Zero-Backprop KLD Lower Bounds & Certified Upper Bounds (`Qwen 3.5`)

This module formalizes exact-real lower bounds, exact-real analytic end-to-end KLD upper
certificates, multi-stage Bellman optimality, and axiom-free integer witnesses for
zero-backpropagation compilation and compression of hybrid `GatedDeltaNet` + attention models
(`Qwen 3.5` `0.8B` & `4B`, `trustLevel = 0`, zero `sorry`, standard Lean axioms
`⊆ {propext, Classical.choice, Quot.sound}`; `budget08`, `budget4`, and `factorialWitness` are
axiom-free via kernel `decide`):

1. **§1 Finite-Perturbation Fisher Sandwich, Spectral Rank & Tied-Vocab Lower Bounds
   (`phi`, `diamLe`, `sharpSandwich`, `center`, `centeredRankFloor`, `quad`, `jointProjection`,
   `tiedPenalty`, `tiedCoherence`):**
   Proves (`0 < V`) the path-integral Fisher KL sandwich
   `phi (-R) * softmaxVar z u ≤ klSoftmax z (z + u) ≤ phi R * softmaxVar z u` under pairwise
   oscillation `diamLe u R`; the spectral rank-`r` KL floor `centeredRankFloor` (`0 < n`, uniform
   positive probability floor `0 < p ≤ softmaxVec (Z i) j`, per-row oscillation `diamLe (S i - Z i) R`,
   threshold-separated `0 ≤ τ` top squared singular values `σ_j(center Z)²` indexed by `s`, and
   `(center S).rank ≤ s.card`); exact least-squares projection `jointProjection` under normal
   equations `Mᵀ (y - M d) = 0`; the exact two-metric tied-embedding Schur-complement penalty
   `tiedPenalty` for symmetric PSD `P, Q` and `(P + Q) d = P (a - b)`; and the coherence lower
   bound `(1 - ρ)(‖a‖² + ‖b‖²) ≤ ‖a + b‖²` under `0 ≤ ρ` and `|⟨a, b⟩| ≤ ρ ‖a‖ ‖b‖`.
2. **§2 Structured SwiGLU OBS, Drift-Absorbing Ridge & Paged / Finite-Sample Lower Bounds
   (`obsMinimum`, `driftRidge`, `divg`, `prob`, `cell`, `mass`, `remotePartition`, `queryVariance`,
   `stateCollision`, `binaryKL`, `postMean`, `postVar`, `binaryPriorRisk`, `allocation`):**
   Proves the exact constrained Group-OBS quadratic floor `obsMinimum` (`H` symmetric PSD,
   `H * K = 1`, `C * K * Cᵀ * B = 1`), the exact drift-absorbing ridge residual drop and global
   optimality (`0 < μ`, `Mᵀ (y - M u) = μ • u`), exact coarse-partition attention-weight KL
   decomposition and within-cell floor `remotePartition` (`Function.Surjective f`, `prob p`,
   `prob q`), uniform-baseline query-score variance floor `queryVariance` (`0 < n`, `diamLe s R`),
   exact barycenter Pythagorean identity and floor for colliding states `stateCollision`
   (`prob p, q, r`, `0 < a, b`), finite-sample Beta(1, 1) binary Bayes-KL risk floor
   `1 / (3 (n + 2))` (`binaryPriorRisk` for normalized moment-matched weights on `t c i ∈ (0, 1)`
   and interior estimators `∀ c ≤ n, q c ∈ (0, 1)`), and Cauchy-Schwarz inverse-budget allocation
   lower bound `allocation` (`∀ i, 0 < b i`).
3. **§3 Exact-Real End-to-End KLD Certificates & Residual-Layer Propagation
   (`nonlinearTransfer`, `sharpRange`, `covar`, `sourceGram`, `terminalUnroll`, `rmsCoord`,
   `rmsCurvature`, `statePerturb`, `routedOutput`, `terminalCertificate`):**
   Proves two-sided squared-norm transfer in any `[NormedAddCommGroup E]` under bounded nonlinear
   remainder (`nonlinearTransfer`), the global oscillation-only KL upper bound
   `log((exp R - 1)/R) - 1 + R/(exp R - 1)` (`sharpRange`, `0 < n`, `0 < R`, `diamLe u R`), the
   exact multi-source Fisher Gram identity `sourceGram`, exact additive residual unroll across `N`
   layers via backward composition of additive suffix maps `P i = P (i + 1) ∘ J i`
   (`terminalUnroll`), exact second directional derivative of `RMSNorm` (`rmsCurvature`, `0 < ε`),
   perturbed unit-ball Householder DeltaNet energy bound (`statePerturb`, `normSq k ≤ 1`,
   `0 ≤ β ≤ 2`), routed `GroupedPaged.ratioCert` output lift (`routedOutput`, `0 < ∑ L_i`,
   `L_i ≤ z_i`, per-group numerator bounds `∀ i, ‖N i - z i • y - A i‖ ≤ ε i`, and global anchored
   Lipschitz bound `∀ x, ‖O x - O y‖ ≤ g * ‖x - y‖` with `0 ≤ g`), and the exact-real analytic
   multi-source Fisher KLD upper certificate `terminalCertificate` (`0 < n`,
   `diamLe ((∑_j a_j) + r) R`, `√(softmaxVar z r) ≤ ε`).
4. **§4 Coupled Multi-Stage Bellman DP, Gap/Ratio Certificates & Exact Qwen 3.5 Witnesses
   (`coupledBellman`, `gapInterval`, `ratioCertificate`, `budget08`, `budget4`,
   `factorialWitness`):**
   Proves coupled multi-stage Bellman DP `IsLeast` optimality (`coupledBellman` under transition
   and terminal potential bounds plus path tightness), two-sided avoidable-gap enclosure
   `gapInterval` (`l ≤ opt ≤ u ≤ k`), exact optimality-ratio certificate `1 ≤ k / opt ≤ U / l`
   (`ratioCertificate`, `0 < l ≤ opt ≤ k ≤ U`), and axiom-free `decide` integer witnesses for
   `Qwen/Qwen3.5-0.8B` (`budget08`), `Qwen/Qwen3.5-4B` (`budget4`), and three contrasts across five
   cells (`× 10^18`) of the archived `CandA_WT2_64K` 8-way factorial experiment (`factorialWitness`)
   — certifying exact integer accounting without claiming empirical perplexity or live 4B KL
   measurements.
-/

namespace Chord.V73.OneShotQwen35

open Finset Chord.V67 Chord.V70 Chord.V70.ZeroBackprop

noncomputable section

/-- Real vector in `ℝ^n` represented as `Fin n → ℝ`. -/
abbrev Vec (n : ℕ) := Fin n → ℝ

/-- Exact finite-perturbation Fisher path-integral multiplier `∫ t in 0..1, (1 - t) exp(t x)`
(equals `1/2` at `x = 0` and `(exp x - 1 - x) / x²` for `x ≠ 0`). -/
def phi (x : ℝ) : ℝ :=
  ∫ t in (0 : ℝ)..1, (1 - t) * Real.exp (t * x)

/-- Pairwise oscillation (diameter) upper bound `∀ i j, u i - u j ≤ R` (implies `0 ≤ R`
whenever `0 < n`, by setting `i = j`). -/
def diamLe {n : ℕ} (u : Vec n) (R : ℝ) : Prop :=
  ∀ i j, u i - u j ≤ R

private theorem softmaxVar_le_centered {V : ℕ} (hV : 0 < V) (z u : Fin V → ℝ) (c : ℝ) :
    softmaxVar z u ≤ ∑ v : Fin V, softmaxVec z v * (u v - c) ^ 2 := by
  let μ := softmaxMean z u
  have hsum1 : ∑ v : Fin V, softmaxVec z v = 1 := sum_softmaxVec_eq_one hV z
  have hcent : ∑ v : Fin V, softmaxVec z v * (u v - μ) = 0 := by
    have hs : ∀ v, softmaxVec z v * (u v - μ) = softmaxVec z v * u v - softmaxVec z v * μ :=
      fun v => by ring
    simp_rw [hs, Finset.sum_sub_distrib, ← Finset.sum_mul, hsum1, one_mul]
    dsimp only [μ, softmaxMean]; ring
  have hexp :
      (∑ v : Fin V, softmaxVec z v * (u v - c) ^ 2) =
        softmaxVar z u + (μ - c) ^ 2 := by
    have hpt : ∀ v, softmaxVec z v * (u v - c) ^ 2 =
        softmaxVec z v * (u v - μ) ^ 2 + 2 * (μ - c) * (softmaxVec z v * (u v - μ)) +
          softmaxVec z v * (μ - c) ^ 2 := fun v => by ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, hsum1, one_mul,
      hcent]
    unfold softmaxVar
    dsimp only [μ]
    ring
  linarith [sq_nonneg (μ - c)]

private theorem tiltBounds {V : ℕ} (hV : 0 < V) (z u : Vec V) (R : ℝ)
    (hr : diamLe u R) :
    (∀ t ∈ Set.Icc (0 : ℝ) 1,
      Real.exp (t * (-R)) * softmaxVar z u ≤ softmaxVar (z + t • u) u ∧
      softmaxVar (z + t • u) u ≤ Real.exp (t * R) * softmaxVar z u) ∧
    Continuous (fun t : ℝ => softmaxVar (z + t • u) u) := by
  have hne : (univ : Finset (Fin V)).Nonempty := ⟨⟨0, hV⟩, mem_univ _⟩
  have hratio : ∀ t ∈ Set.Icc (0 : ℝ) 1, ∀ v : Fin V,
      Real.exp (t * (-R)) * softmaxVec z v ≤ softmaxVec (z + t • u) v ∧
      softmaxVec (z + t • u) v ≤ Real.exp (t * R) * softmaxVec z v := by
    intro t ht v
    have hz (x : Vec V) : 0 < ∑ w, Real.exp (x w) :=
      sum_pos (fun _ _ => Real.exp_pos _) hne
    unfold softmaxVec
    constructor
    · rw [← mul_div_assoc, div_le_div_iff₀ (hz z) (hz (z + t • u)),
        Finset.mul_sum, Finset.mul_sum]
      apply sum_le_sum
      intro j _
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, ← Real.exp_add]
      apply Real.exp_le_exp.mpr
      linarith [mul_le_mul_of_nonneg_left (hr j v) ht.1]
    · rw [← mul_div_assoc, div_le_div_iff₀ (hz (z + t • u)) (hz z),
        Finset.mul_sum, Finset.mul_sum]
      apply sum_le_sum
      intro j _
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, ← Real.exp_add]
      apply Real.exp_le_exp.mpr
      linarith [mul_le_mul_of_nonneg_left (hr v j) ht.1]
  have hvar_bounds : ∀ t ∈ Set.Icc (0 : ℝ) 1,
      Real.exp (t * (-R)) * softmaxVar z u ≤ softmaxVar (z + t • u) u ∧
      softmaxVar (z + t • u) u ≤ Real.exp (t * R) * softmaxVar z u := by
    intro t ht
    constructor
    · calc Real.exp (t * (-R)) * softmaxVar z u
          ≤ Real.exp (t * (-R)) * ∑ v, softmaxVec z v * (u v - softmaxMean (z + t • u) u) ^ 2 :=
            mul_le_mul_of_nonneg_left (softmaxVar_le_centered hV z u _) (Real.exp_pos _).le
        _ = ∑ v, (Real.exp (t * (-R)) * softmaxVec z v) * (u v - softmaxMean (z + t • u) u) ^ 2 := by
            rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun v _ => by ring
        _ ≤ ∑ v, softmaxVec (z + t • u) v * (u v - softmaxMean (z + t • u) u) ^ 2 :=
            Finset.sum_le_sum fun v _ =>
              mul_le_mul_of_nonneg_right (hratio t ht v).1 (sq_nonneg _)
        _ = softmaxVar (z + t • u) u := rfl
    · calc softmaxVar (z + t • u) u
          ≤ ∑ v, softmaxVec (z + t • u) v * (u v - softmaxMean z u) ^ 2 :=
            softmaxVar_le_centered hV (z + t • u) u _
        _ ≤ ∑ v, (Real.exp (t * R) * softmaxVec z v) * (u v - softmaxMean z u) ^ 2 :=
            Finset.sum_le_sum fun v _ =>
              mul_le_mul_of_nonneg_right (hratio t ht v).2 (sq_nonneg _)
        _ = Real.exp (t * R) * softmaxVar z u := by
            unfold softmaxVar; rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun v _ => by ring
  have hcont_soft : ∀ v : Fin V, Continuous (fun t : ℝ => softmaxVec (z + t • u) v) := by
    intro v
    unfold softmaxVec
    have hnum : Continuous (fun t : ℝ => Real.exp ((z + t • u) v)) := by
      have h0 : Continuous (fun t : ℝ => Real.exp (z v + t * u v)) :=
        Real.continuous_exp.comp (continuous_const.add (continuous_id.mul continuous_const))
      simpa [Pi.add_apply, Pi.smul_apply, smul_eq_mul] using h0
    have hden : Continuous (fun t : ℝ => ∑ w : Fin V, Real.exp ((z + t • u) w)) := by
      refine continuous_finsetSum _ fun w _ => ?_
      have h0 : Continuous (fun t : ℝ => Real.exp (z w + t * u w)) :=
        Real.continuous_exp.comp (continuous_const.add (continuous_id.mul continuous_const))
      simpa [Pi.add_apply, Pi.smul_apply, smul_eq_mul] using h0
    exact hnum.div hden fun t => (Finset.sum_pos (fun w _ => Real.exp_pos _) hne).ne'
  have hcont_mean : Continuous (fun t : ℝ => softmaxMean (z + t • u) u) :=
    continuous_finsetSum _ fun v _ => (hcont_soft v).mul continuous_const
  have hcont_var : Continuous (fun t : ℝ => softmaxVar (z + t • u) u) :=
    continuous_finsetSum _ fun v _ =>
      (hcont_soft v).mul ((continuous_const.sub hcont_mean).pow 2)
  exact ⟨hvar_bounds, hcont_var⟩

/-! ## §1. Finite-Perturbation Fisher Sandwich, Spectral Rank & Tied-Vocab Lower Bounds -/

/-- Finite-perturbation Fisher KL sandwich (`0 < V`): for any logits `z`, perturbation `u`, and
pairwise oscillation bound `diamLe u R`, proves
`phi (-R) * softmaxVar z u ≤ klSoftmax z (z + u) ≤ phi R * softmaxVar z u`. -/
theorem sharpSandwich {V : ℕ} (hV : 0 < V) (z u : Vec V) (R : ℝ)
    (hr : diamLe u R) :
    phi (-R) * softmaxVar z u ≤ klSoftmax z (z + u) ∧
    klSoftmax z (z + u) ≤ phi R * softmaxVar z u := by
  obtain ⟨hvar_bounds, hcont_var⟩ := tiltBounds hV z u R hr
  have hcont_f : Continuous (fun t : ℝ => (1 - t) * softmaxVar (z + t • u) u) :=
    (continuous_const.sub continuous_id).mul hcont_var
  have hint_f : IntervalIntegrable (fun t : ℝ => (1 - t) * softmaxVar (z + t • u) u)
      MeasureTheory.volume 0 1 := hcont_f.intervalIntegrable 0 1
  have hi (c : ℝ) : IntervalIntegrable
      (fun t : ℝ => (1 - t) * Real.exp (t * c) * softmaxVar z u)
      MeasureTheory.volume 0 1 := by
    apply Continuous.intervalIntegrable
    fun_prop
  rw [Vocab.pathIntegral hV z u]
  unfold phi
  rw [← intervalIntegral.integral_mul_const, ← intervalIntegral.integral_mul_const]
  constructor
  · refine intervalIntegral.integral_mono_on zero_le_one (hi (-R)) hint_f ?_
    intro t ht
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (hvar_bounds t ht).1 (sub_nonneg.mpr ht.2)
  · refine intervalIntegral.integral_mono_on zero_le_one hint_f (hi R) ?_
    intro t ht
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (hvar_bounds t ht).2 (sub_nonneg.mpr ht.2)

/-- Row-mean-centered matrix `(center X) i j = X i j - (∑ k, X i k) / n` (for `0 < n`). -/
def center {m n : ℕ} (X : Rect m n) : Rect m n :=
  Matrix.of fun i j => X i j - (∑ k, X i k) / (n : ℝ)

-- 02
private theorem phiNonneg (r : ℝ) : 0 ≤ phi r :=
  intervalIntegral.integral_nonneg zero_le_one fun _ ht =>
    mul_nonneg (sub_nonneg.mpr ht.2) (Real.exp_pos _).le

private theorem avgLeast {n : ℕ} (hn : 0 < n) (u : Vec n) (c : ℝ) :
    ∑ i, (u i - (∑ k, u k) / (n : ℝ)) ^ 2 ≤ ∑ i, (u i - c) ^ 2 := by
  let a := (∑ k, u k) / (n : ℝ)
  have h : (∑ k, u k) = (n : ℝ) * a :=
    (mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr hn.ne')).symm
  have hsum : ∑ i, (u i - a) = 0 := by
    rw [sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, h, sub_self]
  have eq (i : Fin n) : (u i - c)^2 =
      (u i - a)^2 + 2 * (a - c) * (u i - a) + (a - c)^2 := by ring
  simp_rw [eq, sum_add_distrib, ← Finset.mul_sum, hsum, mul_zero, add_zero]
  exact le_add_of_nonneg_right (sum_nonneg fun _ _ => sq_nonneg _)

/-- Spectral rank-`r` KL lower bound (`0 < n`): given uniform positive teacher probability floor
`0 < p ≤ softmaxVec (Z i) j`, per-row logit-difference oscillation `diamLe (S i - Z i) R`,
a threshold-separated (`0 ≤ τ`) top set `s` of squared singular values `σ_j(center Z)²` (allowing
ties), and rank bound `(center S).rank ≤ s.card`, proves
`phi (-R) * p * ∑_{j ∉ s} σ_j(center Z)² ≤ ∑_i klSoftmax (Z i) (S i)`. -/
theorem centeredRankFloor {m n : ℕ} (hn : 0 < n)
    (Z S : Rect m n) (s : Finset (Fin n)) (τ p R : ℝ)
    (ht : 0 ≤ τ) (hp : 0 < p) (hm : ∀ i j, p ≤ softmaxVec (Z i) j)
    (hd : ∀ i, diamLe (S i - Z i) R)
    (hi : ∀ j ∈ s, τ ≤ svdSingVal (center Z) j ^ 2)
    (ho : ∀ j ∉ s, svdSingVal (center Z) j ^ 2 ≤ τ)
    (hr : (center S).rank ≤ s.card) :
    phi (-R) * p * (∑ j ∈ sᶜ, svdSingVal (center Z) j ^ 2) ≤
      ∑ i, klSoftmax (Z i) (S i) := by
  refine (mul_le_mul_of_nonneg_left (Vocab.frobLower (center Z) (center S)
    s τ ht hi ho hr) (mul_nonneg (phiNonneg _) hp.le)).trans ?_
  unfold frobSqRect frobInner
  rw [Finset.mul_sum]
  apply sum_le_sum
  intro i _
  let u := S i - Z i
  have hk := (sharpSandwich hn (Z i) u R (hd i)).1
  rw [show Z i + u = S i by unfold u; abel] at hk
  refine le_trans ?_ hk
  rw [mul_assoc]
  apply mul_le_mul_of_nonneg_left _ (phiNonneg _)
  have he (j : Fin n) : (center Z - center S) i j * (center Z - center S) i j =
      (u j - (∑ k, u k) / (n : ℝ)) ^ 2 := by
    simp only [center, Matrix.sub_apply, Matrix.of_apply, u, Pi.sub_apply, sum_sub_distrib]
    ring
  simp_rw [he]
  refine (mul_le_mul_of_nonneg_left (avgLeast hn u (softmaxMean (Z i) u)) hp.le).trans ?_
  rw [Finset.mul_sum]
  exact sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (hm i j) (sq_nonneg _)

/-- Quadratic form `xᵀ H x` associated with square matrix `H` (a nonnegative squared seminorm
when `H` is symmetric positive semidefinite). -/
def quad {n : ℕ} (H : Rect n n) (x : Vec n) : ℝ :=
  dotProduct x (H.mulVec x)

private theorem nsDot {n : ℕ} (x : Vec n) : dotProduct x x = normSq x := by
  simp only [dotProduct, normSq, sq]

private theorem nsSub {n : ℕ} (x y : Vec n) :
    normSq (x - y) = normSq x + normSq y - 2 * dotProduct x y := by
  rw [← nsDot, sub_dotProduct, dotProduct_sub, dotProduct_sub, nsDot, nsDot,
    dotProduct_comm y x]
  ring

/-- Exact orthogonal least-squares projection minimum: for any `M : Rect m n`, `y : Vec m`, and
stationary point `d : Vec n` satisfying the normal equations `Mᵀ (y - M d) = 0`, proves `IsLeast`
of `normSq (y - M v)` over all `v : Vec n`, attained at `v = d` with value `‖y‖² - ⟨d, Mᵀ y⟩`. -/
theorem jointProjection {m n : ℕ} (M : Rect m n) (y : Vec m) (d : Vec n)
    (h : M.transpose.mulVec (y - M.mulVec d) = 0) :
    IsLeast {q : ℝ | ∃ v, q = normSq (y - M.mulVec v)}
      (normSq y - dotProduct d (M.transpose.mulVec y)) := by
  have ort (x : Vec n) : dotProduct (y - M.mulVec d) (M.mulVec x) = 0 := by
    rw [← Matrix.dotProduct_transpose_mulVec, h, dotProduct_zero]
  have hd := ort d
  rw [sub_dotProduct, nsDot] at hd
  have eq : normSq y - dotProduct d (M.transpose.mulVec y) =
      normSq (y - M.mulVec d) := by
    rw [nsSub, Matrix.dotProduct_transpose_mulVec]
    linarith
  rw [eq]
  refine ⟨⟨d, rfl⟩, ?_⟩
  rintro _ ⟨v, rfl⟩
  rw [show y - M.mulVec v = (y - M.mulVec d) - M.mulVec (v - d) by
    rw [Matrix.mulVec_sub]
    abel, nsSub (y - M.mulVec d), ort]
  linarith [normSq_nonneg (M.mulVec (v - d))]

private theorem quadSub {n : ℕ} (H : Rect n n) (hs : H.IsSymm) (x y : Vec n) :
    quad H (x - y) = quad H x + quad H y - 2 * dotProduct x (H.mulVec y) := by
  have h := Matrix.dotProduct_transpose_mulVec H x y
  rw [hs.eq] at h
  unfold quad
  rw [Matrix.mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub, h]
  ring

/-- Exact two-metric tied-embedding Schur-complement penalty: for symmetric positive-semidefinite
`P, Q` (`∀ v, 0 ≤ quad P v`, `∀ v, 0 ≤ quad Q v`) and any `d` satisfying `(P + Q) d = P (a - b)`,
proves `IsLeast` of `quad P (c - a) + quad Q (c - b)` over all shared vectors `c`, attained at
`c = d + b` with exact minimum `quad P (a - b) - ⟨d, P (a - b)⟩`. -/
theorem tiedPenalty {n : ℕ} (P Q : Rect n n) (a b d : Vec n)
    (hp : P.IsSymm) (hq : Q.IsSymm) (hP : ∀ v, 0 ≤ quad P v)
    (hQ : ∀ v, 0 ≤ quad Q v) (hd : (P + Q).mulVec d = P.mulVec (a - b)) :
    IsLeast {q : ℝ | ∃ c, q = quad P (c - a) + quad Q (c - b)}
      (quad P (a - b) - dotProduct d (P.mulVec (a - b))) := by
  have h (x : Vec n) : dotProduct x (P.mulVec d) + dotProduct x (Q.mulVec d) =
      dotProduct x (P.mulVec (a - b)) := by
    rw [← dotProduct_add, ← Matrix.add_mulVec, hd]
  have hd' : quad P d + quad Q d = dotProduct d (P.mulVec (a - b)) := h d
  have eq (c : Vec n) :
      quad P (c - a) + quad Q (c - b) =
      quad P (a - b) - dotProduct d (P.mulVec (a - b)) +
      quad P (c - b - d) + quad Q (c - b - d) := by
    rw [show c - a = c - b - (a - b) by abel, quadSub P hp (c - b) (a - b),
      quadSub P hp (c - b) d, quadSub Q hq (c - b) d]
    linarith [h (c - b)]
  constructor
  · refine ⟨d + b, ?_⟩
    rw [eq, add_sub_cancel_right, sub_self]
    simp [quad]
  · rintro _ ⟨c, rfl⟩
    rw [eq]
    linarith [hP (c - b - d), hQ (c - b - d)]

/-- Coherence-controlled energy lower bound: for any `a, b : Vec n` and `0 ≤ ρ` satisfying
`|⟨a, b⟩| ≤ ρ ‖a‖ ‖b‖`, proves `(1 - ρ) (‖a‖² + ‖b‖²) ≤ ‖a + b‖²` (informative when `ρ < 1`). -/
theorem tiedCoherence {n : ℕ} (a b : Vec n) (ρ : ℝ) (hp : 0 ≤ ρ)
    (hc : |dotProduct a b| ≤ ρ * Real.sqrt (normSq a) * Real.sqrt (normSq b)) :
    (1 - ρ) * (normSq a + normSq b) ≤ normSq (a + b) := by
  have eq : normSq (a + b) = normSq a + normSq b + 2 * dotProduct a b := by
    unfold normSq dotProduct
    simp only [Pi.add_apply, Finset.mul_sum, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have h := mul_nonneg hp (sq_nonneg (Real.sqrt (normSq a) - Real.sqrt (normSq b)))
  rw [sub_sq, Real.sq_sqrt (normSq_nonneg a), Real.sq_sqrt (normSq_nonneg b)] at h
  rw [eq]
  nlinarith [(abs_le.mp hc).1]

/-! ## §2. Structured SwiGLU OBS, Drift-Absorbing Ridge & Paged / Finite-Sample Lower Bounds -/

/-- Exact constrained Group-OBS quadratic floor: for symmetric positive-semidefinite `H`
(`∀ v, 0 ≤ quad H v`) with right inverse `H * K = 1` and constraint Schur inverse
`C * K * Cᵀ * B = 1`, proves `IsLeast` of `quad H v` over `{v | C v = b}`, attained at `quad B b`. -/
theorem obsMinimum {m p : ℕ} (H K : Rect m m) (C : Rect p m)
    (B : Rect p p) (b : Vec p) (hs : H.IsSymm) (hk : H * K = 1)
    (hb : C * K * C.transpose * B = 1) (hn : ∀ v, 0 ≤ quad H v) :
    IsLeast {q : ℝ | ∃ v, C.mulVec v = b ∧ q = quad H v} (quad B b) := by
  obtain ⟨hf, he, hl, _⟩ := obs_group_gap H K C B b hs hk hb
  constructor
  · refine ⟨_, hf, ?_⟩
    simpa [quad] using (he _ hf).symm
  · rintro _ ⟨v, hv, rfl⟩
    exact hl hn v hv

/-- Exact closed-form drift-absorbing ridge identity and optimality: for any `0 < μ` and
stationary vector `u` solving `Mᵀ (y - M u) = μ • u`, proves exact residual drop
`‖y - M u‖² = ‖y‖² - ‖M u‖² - 2 μ ‖u‖²` and global optimality of `‖y - M d‖² + μ ‖d‖²` at `d = u`. -/
theorem driftRidge {m n : ℕ} (M : Rect m n) (y : Vec m) (u : Vec n)
    (μ : ℝ) (hp : 0 < μ) (h : M.transpose.mulVec (y - M.mulVec u) = μ • u) :
    normSq (y - M.mulVec u) =
      normSq y - normSq (M.mulVec u) - 2 * μ * normSq u ∧
    ∀ d : Vec n, normSq (y - M.mulVec u) + μ * normSq u ≤
      normSq (y - M.mulVec d) + μ * normSq d := by
  have ort (x : Vec n) :
      dotProduct (y - M.mulVec u) (M.mulVec x) = μ * dotProduct x u := by
    rw [← Matrix.dotProduct_transpose_mulVec, h, dotProduct_smul, smul_eq_mul]
  constructor
  · have hu := ort u
    rw [sub_dotProduct, nsDot, nsDot] at hu
    rw [nsSub]
    linarith
  · intro d
    rw [show y - M.mulVec d = (y - M.mulVec u) - M.mulVec (d - u) by
      rw [Matrix.mulVec_sub]
      abel, nsSub (y - M.mulVec u), ort, sub_dotProduct, nsDot]
    have hk := mul_nonneg hp.le (normSq_nonneg (d - u))
    rw [nsSub] at hk
    linarith [normSq_nonneg (M.mulVec (d - u))]

/-- Discrete KL expression `∑ i, p i * log(p i / q i)` (equals KL divergence when `prob p` and `prob q`). -/
def divg {n : ℕ} (p q : Vec n) : ℝ :=
  ∑ i, p i * Real.log (p i / q i)

/-- Strictly positive normalized probability distribution on `Fin n` (`∀ i, 0 < p i` and `∑ p = 1`). -/
def prob {n : ℕ} (p : Vec n) : Prop :=
  (∀ i, 0 < p i) ∧ ∑ i, p i = 1

/-- Fiber `{i : Fin n | f i = j}` of coarse cell `j` under partition map `f`. -/
def cell {n m : ℕ} (f : Fin n → Fin m) (j : Fin m) : Finset (Fin n) :=
  univ.filter fun i => f i = j

/-- Coarse-cell total mass `j ↦ ∑_{i ∈ cell f j} p i` induced by partition map `f`. -/
def mass {n m : ℕ} (f : Fin n → Fin m) (p : Vec n) : Vec m :=
  fun j => ∑ i ∈ cell f j, p i

private theorem divgNonneg {n : ℕ} {p q : Vec n} (hp : prob p) (hq : prob q) :
    0 ≤ divg p q := by
  obtain ⟨_, h, h', e⟩ := Sub5.kl_class_partition_nonneg p q hp.1 hq.1 hp.2 hq.2 univ
  exact (add_nonneg h h').trans_eq e

/-- Exact coarse-partition KL decomposition and within-cell attention-weight floor: for any
surjective partition map `f : Fin n → Fin m` and positive normalized distributions `prob p`,
`prob q`, lifting `q` uniformly inside each fiber `cell f j` gives `divg p lift = divg a q + lost`
and `lost ≤ divg p lift` (bounding attention-weight KL; terminal logit KL depends further on value projection). -/
theorem remotePartition {n m : ℕ} (f : Fin n → Fin m) (p : Vec n) (q : Vec m)
    (hf : Function.Surjective f) (hp : prob p) (hq : prob q) :
    let a := mass f p
    let lift := fun i => q (f i) / ((cell f (f i)).card : ℝ)
    let lost := ∑ i, p i * Real.log
      (p i * ((cell f (f i)).card : ℝ) / a (f i))
    divg p lift = divg a q + lost ∧ lost ≤ divg p lift := by
  intro a lift lost
  have hc (j : Fin m) : (cell f j).Nonempty := by
    obtain ⟨i, rfl⟩ := hf j
    exact ⟨i, mem_filter.mpr ⟨mem_univ _, rfl⟩⟩
  have ha : prob a := by
    refine ⟨fun j => sum_pos (fun i _ => hp.1 i) (hc j), ?_⟩
    exact (Finset.sum_fiberwise univ f p).trans hp.2
  have hg : divg a q = ∑ i, p i * Real.log (a (f i) / q (f i)) := by
    unfold divg
    rw [← Finset.sum_fiberwise univ f (fun i => p i * Real.log (a (f i) / q (f i)))]
    apply sum_congr rfl
    intro j _
    change (∑ i ∈ cell f j, p i) * _ = _
    rw [Finset.sum_mul]
    apply sum_congr rfl
    intro i hi
    rw [(mem_filter.mp hi).2]
  have eq : divg p lift = divg a q + lost := by
    rw [hg]
    unfold divg lost
    rw [← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    have hd : 0 < ((cell f (f i)).card : ℝ) := Nat.cast_pos.mpr (card_pos.mpr (hc _))
    have h1 := hp.1 i
    have h2 := hq.1 (f i)
    have h3 := ha.1 (f i)
    unfold lift
    rw [Real.log_div h1.ne' (div_pos h2 hd).ne', Real.log_div h2.ne' hd.ne',
      Real.log_div h3.ne' h2.ne', Real.log_div (mul_pos h1 hd).ne' h3.ne',
      Real.log_mul h1.ne' hd.ne']
    ring
  exact ⟨eq, eq.symm ▸ le_add_of_nonneg_left (divgNonneg ha hq)⟩

/-- Uniform-baseline query-score variance floor (`0 < n`): for any score vector `s` with
pairwise oscillation bound `diamLe s R`, proves
`(∫ t in 0..1, t * exp(-t R)) * softmaxVar 0 s ≤ klSoftmax s 0`. -/
theorem queryVariance {n : ℕ} (hn : 0 < n) (s : Vec n) (R : ℝ)
    (hd : diamLe s R) :
    (∫ t in (0 : ℝ)..1, t * Real.exp (-t * R)) * softmaxVar 0 s ≤
      klSoftmax s 0 := by
  obtain ⟨hvar, hcont⟩ := tiltBounds hn 0 s R hd
  have hv (x : Vec n) : softmaxVar x (-s) = softmaxVar x s := by
    have hmean : softmaxMean x (-s) = - softmaxMean x s := by
      simp only [softmaxMean, Pi.neg_apply, mul_neg, sum_neg_distrib]
    unfold softmaxVar
    rw [hmean]
    apply sum_congr rfl
    intro i _
    rw [Pi.neg_apply]
    ring
  have eq := Vocab.pathIntegral hn s (-s)
  rw [add_neg_cancel] at eq
  have hc := intervalIntegral.integral_comp_sub_left (a := (0 : ℝ)) (b := 1)
    (fun t : ℝ => (1 - t) * softmaxVar (s + t • -s) (-s)) 1
  rw [sub_self, sub_zero] at hc
  have hx (t : ℝ) : s + (1 - t) • -s = 0 + t • s := by
    funext i
    simp only [Pi.add_apply, Pi.zero_apply, Pi.smul_apply, Pi.neg_apply, smul_eq_mul]
    ring
  rw [eq, ← hc, ← intervalIntegral.integral_mul_const]
  simp_rw [sub_sub_cancel, hx, hv]
  apply intervalIntegral.integral_mono_on zero_le_one
  · apply Continuous.intervalIntegrable
    fun_prop
  · exact (continuous_id.mul hcont).intervalIntegrable _ _
  · intro t ht
    rw [mul_assoc, neg_mul, ← mul_neg]
    exact mul_le_mul_of_nonneg_left (hvar t ht).1 ht.1

/-- Exact state-collision KL Pythagorean decomposition and floor: for positive normalized
distributions `prob p`, `prob q`, `prob r` and positive weights `0 < a`, `0 < b`, any shared
prediction `r` satisfies `loss r = loss u + (a + b) * divg u r` and `loss u ≤ loss r` at the
weighted barycenter `u = (a p + b q) / (a + b)`. -/
theorem stateCollision {n : ℕ} (p q r : Vec n) (a b : ℝ)
    (hp : prob p) (hq : prob q) (hr : prob r) (ha : 0 < a) (hb : 0 < b) :
    let u := fun i => (a * p i + b * q i) / (a + b)
    let loss := fun v => a * divg p v + b * divg q v
    loss r = loss u + (a + b) * divg u r ∧ loss u ≤ loss r := by
  intro u loss
  have h := add_pos ha hb
  have hu : prob u := by
    refine ⟨fun i => div_pos (add_pos (mul_pos ha (hp.1 i)) (mul_pos hb (hq.1 i))) h, ?_⟩
    unfold u
    rw [← Finset.sum_div, sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
      hp.2, hq.2, mul_one, mul_one, div_self h.ne']
  have eq : loss r = loss u + (a + b) * divg u r := by
    unfold loss divg
    simp only [Finset.mul_sum, ← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    rw [Real.log_div (hp.1 i).ne' (hr.1 i).ne', Real.log_div (hq.1 i).ne' (hr.1 i).ne',
      Real.log_div (hp.1 i).ne' (hu.1 i).ne', Real.log_div (hq.1 i).ne' (hu.1 i).ne',
      Real.log_div (hu.1 i).ne' (hr.1 i).ne', ← mul_assoc (a + b)]
    rw [show (a + b) * u i = a * p i + b * q i from mul_div_cancel₀ _ h.ne']
    ring
  refine ⟨eq, ?_⟩
  rw [eq]
  exact le_add_of_nonneg_right (mul_nonneg h.le (divgNonneg hu hr))

/-- Binary KL expression `p (log p - log q) + (1 - p) (log(1 - p) - log(1 - q))` (Bernoulli KL
when `p, q ∈ (0, 1)`). -/
def binaryKL (p q : ℝ) : ℝ :=
  p * (Real.log p - Real.log q) + (1-p) * (Real.log (1-p) - Real.log (1-q))

private theorem binaryLower (p q : ℝ) (hp : 0 < p ∧ p < 1) (hq : 0 < q ∧ q < 1) :
    2 * (p-q)^2 ≤ binaryKL p q := by
  let f := fun x => binaryKL p x - 2 * (p-x)^2
  let g := fun x => (x-p) * (2*x-1)^2 / (x * (1-x))
  have hd (x : ℝ) (hx : 0 < x) (hy : x < 1) : HasDerivAt f (g x) x := by
    have hz : 0 < 1 - x := sub_pos.mpr hy
    have h := hasDerivAt_id' x
    have h₁ := (((h.log hx.ne').const_sub (Real.log p)).const_mul p)
    have h₂ := ((((h.const_sub 1).log hz.ne').const_sub (Real.log (1-p))).const_mul (1-p))
    have h₃ := (((h.const_sub p).pow 2).const_mul 2)
    convert (h₁.add h₂).sub h₃ using 1
    · funext t
      simp only [f, binaryKL, Pi.sub_apply, Pi.add_apply, Pi.pow_apply]
    · unfold g
      field_simp
      ring
  have h0 : f p = 0 := by simp [f, binaryKL]
  suffices 0 ≤ f q from sub_nonneg.mp this
  rcases lt_trichotomy p q with h|h|h
  · obtain ⟨c, hc, he⟩ := exists_hasDerivAt_eq_slope f g h
      (fun x hx => (hd x (hp.1.trans_le hx.1) (hx.2.trans_lt hq.2)).continuousAt.continuousWithinAt)
      (fun x hx => hd x (hp.1.trans hx.1) (hx.2.trans hq.2))
    have hn : 0 ≤ g c := div_nonneg (mul_nonneg (sub_nonneg.mpr hc.1.le) (sq_nonneg _))
      (mul_nonneg (hp.1.trans hc.1).le (sub_nonneg.mpr (hc.2.trans hq.2).le))
    rw [he, h0, sub_zero] at hn
    exact (le_div_iff₀ (sub_pos.mpr h)).mp hn |>.trans' (by simp)
  · rw [← h, h0]
  · obtain ⟨c, hc, he⟩ := exists_hasDerivAt_eq_slope f g h
      (fun x hx => (hd x (hq.1.trans_le hx.1) (hx.2.trans_lt hp.2)).continuousAt.continuousWithinAt)
      (fun x hx => hd x (hq.1.trans hx.1) (hx.2.trans hp.2))
    have hn : g c ≤ 0 := div_nonpos_of_nonpos_of_nonneg
      (mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hc.2.le) (sq_nonneg _))
      (mul_nonneg (hq.1.trans hc.1).le (sub_nonneg.mpr (hc.2.trans hp.2).le))
    rw [he, h0] at hn
    linarith [(div_le_iff₀ (sub_pos.mpr h)).mp hn]

private theorem countSum (n : ℕ) :
    ∑ i ∈ range (n + 1), ((i : ℝ)+1) * ((n : ℝ)+1-i) =
      ((n : ℝ)+1) * (n+2) * (n+3) / 6 := by
  have aux (k : ℕ) : ∑ i ∈ range (k + 1), ((i : ℝ)+1) =
      ((k : ℝ)+1) * (k+2) / 2 := by
    induction k with
    | zero => norm_num
    | succ k ih =>
      rw [sum_range_succ, ih]
      push_cast
      ring
  induction n with
  | zero => norm_num
  | succ n ih =>
    rw [sum_range_succ]
    push_cast
    have e (i : ℕ) : ((i : ℝ)+1) * (n+1+1-i) = (i+1) * (n+1-i) + (i+1) := by ring
    simp_rw [e]
    rw [sum_add_distrib, ih, aux]
    ring

/-- Uniform Beta(1, 1) Laplace posterior mean `(c + 1) / (n + 2)` after `c` successes in `n` trials. -/
def postMean (n c : ℕ) : ℝ := ((c : ℝ)+1)/(n+2)
/-- Uniform Beta(1, 1) posterior variance `(c + 1) (n + 1 - c) / ((n + 2)² (n + 3))` (cast in `ℝ`,
nonnegative for `c ≤ n`). -/
def postVar (n c : ℕ) : ℝ :=
  ((c : ℝ)+1)*((n : ℝ)+1-c)/(((n : ℝ)+2)^2*(n+3))

/-- Finite-sample binary Bayes-KL risk lower bound: across `c ∈ {0, ..., n}`, if nonnegative
normalized weights `w c` over `t c i ∈ (0, 1)` match the Beta(1, 1) posterior moments `postMean n c`
and `postVar n c`, then any estimator `q c ∈ (0, 1)` incurs average binary KL risk at least
`1 / (3 * (n + 2))`. -/
theorem binaryPriorRisk {m : ℕ} (n : ℕ) (w t : ℕ → Vec m) (q : ℕ → ℝ)
    (hw : ∀ c ≤ n, ∀ i, 0 ≤ w c i) (ht : ∀ c ≤ n, ∀ i, 0 < t c i ∧ t c i < 1)
    (hq : ∀ c ≤ n, 0 < q c ∧ q c < 1)
    (hn : ∀ c ≤ n, ∑ i, w c i = 1)
    (hm : ∀ c ≤ n, ∑ i, w c i * t c i = postMean n c)
    (hv : ∀ c ≤ n, ∑ i, w c i * (t c i - postMean n c)^2 = postVar n c) :
    1 / (3 * ((n : ℝ) + 2)) ≤
      (∑ c ∈ range (n+1), ∑ i, w c i * binaryKL (t c i) (q c)) / (n+1) := by
  have hsum : (∑ c ∈ range (n+1), 2 * postVar n c) / ((n : ℝ)+1) =
      1 / (3 * ((n : ℝ)+2)) := by
    unfold postVar
    rw [← Finset.mul_sum, ← Finset.sum_div, countSum]
    field_simp
    ring
  rw [← hsum]
  apply div_le_div_of_nonneg_right _ (by positivity)
  apply sum_le_sum
  intro c hc
  have h := Nat.le_of_lt_succ (mem_range.mp hc)
  have he := Sub5.energy (w c) (t c) (postMean n c) (by rw [hn c h, one_mul, hm c h])
  rw [hv c h, hn c h, one_mul] at he
  have hdiff : (∑ i, w c i * (t c i - q c)^2) =
      postVar n c + (postMean n c - q c)^2 := by
    have e (i : Fin m) : w c i * (t c i - q c)^2 =
        w c i * (t c i)^2 - 2 * q c * (w c i * t c i) + w c i * (q c)^2 := by ring
    simp_rw [e, sum_add_distrib, sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul,
      he, hn c h, hm c h]
    ring
  calc
    _ ≤ 2 * ∑ i, w c i * (t c i - q c)^2 := by
      rw [hdiff]
      linarith [sq_nonneg (postMean n c - q c)]
    _ ≤ _ := by
      rw [Finset.mul_sum]
      apply sum_le_sum
      intro i _
      rw [mul_left_comm]
      exact mul_le_mul_of_nonneg_left (binaryLower _ _ (ht c h i) (hq c h)) (hw c h i)

/-- Cauchy-Schwarz / Titu inverse-budget allocation lower bound: for any real weights `a` and
strictly positive allocations `∀ i, 0 < b i`, proves `(∑ a_i)² ≤ (∑ a_i² / b_i) * (∑ b_i)`. -/
theorem allocation {n : ℕ} (a b : Vec n) (hb : ∀ i, 0 < b i) :
    (∑ i, a i) ^ 2 ≤ (∑ i, a i ^ 2 / b i) * ∑ i, b i := by
  have h := sum_mul_sq_le_sq_mul_sq univ
    (fun i => a i / Real.sqrt (b i)) (fun i => Real.sqrt (b i))
  simpa only [div_mul_cancel₀ _ (Real.sqrt_pos.2 (hb _)).ne', div_pow,
    Real.sq_sqrt (hb _).le] using h


/-! ## §3. Exact-Real End-to-End KLD Certificates & Residual-Layer Propagation -/

/-- Two-sided squared-norm transfer through a bounded nonlinear perturbation: in any normed
additive commutative group `E` (`[NormedAddCommGroup E]`), if `m ≤ ‖y‖` and `‖r‖ ≤ ε`, then
`(max 0 (m - ε))² ≤ ‖y + r‖² ≤ (‖y‖ + ε)²`. -/
theorem nonlinearTransfer {E : Type} [NormedAddCommGroup E]
    (y r : E) (m ε : ℝ) (hm : m ≤ ‖y‖) (he : ‖r‖ ≤ ε) :
    (max 0 (m - ε)) ^ 2 ≤ ‖y + r‖ ^ 2 ∧
    ‖y + r‖ ^ 2 ≤ (‖y‖ + ε) ^ 2 := by
  have h := norm_sub_norm_le y (-r)
  rw [norm_neg, sub_neg_eq_add] at h
  constructor
  · exact pow_le_pow_left₀ (le_max_left _ _)
      (max_le (norm_nonneg _) (by linarith)) _
  · exact pow_le_pow_left₀ (norm_nonneg _)
      ((norm_add_le y r).trans (add_le_add le_rfl he)) _

private theorem klSoftmax_add_sub {V : ℕ} (hV : 0 < V) (z s u : Fin V → ℝ) :
    klSoftmax z (s + u) - klSoftmax z s =
      Real.log (∑ v : Fin V, softmaxVec s v * Real.exp (u v)) -
        ∑ v : Fin V, softmaxVec z v * u v := by
  have hne : (Finset.univ : Finset (Fin V)).Nonempty := ⟨⟨0, hV⟩, Finset.mem_univ _⟩
  have hZs : 0 < ∑ v : Fin V, Real.exp (s v) := Finset.sum_pos (fun v _ => Real.exp_pos _) hne
  have hZsu : 0 < ∑ v : Fin V, Real.exp ((s + u) v) :=
    Finset.sum_pos (fun v _ => Real.exp_pos _) hne
  have hratio : (∑ v : Fin V, softmaxVec s v * Real.exp (u v)) =
      (∑ v : Fin V, Real.exp ((s + u) v)) / (∑ v : Fin V, Real.exp (s v)) := by
    unfold softmaxVec
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun v _ => ?_
    simp only [Pi.add_apply, Real.exp_add]
    ring
  rw [hratio, Real.log_div hZsu.ne' hZs.ne']
  unfold klSoftmax
  have hterm : ∀ v : Fin V,
      softmaxVec z v * Real.log (softmaxVec z v / softmaxVec (s + u) v) -
        softmaxVec z v * Real.log (softmaxVec z v / softmaxVec s v) =
        softmaxVec z v * (Real.log (∑ w, Real.exp ((s + u) w)) -
          Real.log (∑ w, Real.exp (s w))) -
        softmaxVec z v * u v := by
    intro v
    have hp := softmaxVec_pos hV z v
    have hq := softmaxVec_pos hV s v
    have hqu := softmaxVec_pos hV (s + u) v
    rw [Real.log_div hp.ne' hqu.ne', Real.log_div hp.ne' hq.ne']
    have hlogs : Real.log (softmaxVec s v) = s v - Real.log (∑ w, Real.exp (s w)) := by
      unfold softmaxVec
      rw [Real.log_div (Real.exp_pos _).ne' hZs.ne', Real.log_exp]
    have hlogsu : Real.log (softmaxVec (s + u) v) =
        (s + u) v - Real.log (∑ w, Real.exp ((s + u) w)) := by
      unfold softmaxVec
      rw [Real.log_div (Real.exp_pos _).ne' hZsu.ne', Real.log_exp]
    rw [hlogs, hlogsu, Pi.add_apply]
    ring
  rw [← Finset.sum_sub_distrib]
  simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.sum_mul, sum_softmaxVec_eq_one hV z, one_mul]

/-- Global oscillation-only KL upper bound (`0 < n`, `0 < R`): for any logits `z` and perturbation
`u` with `diamLe u R`, proves
`klSoftmax z (z + u) ≤ log((exp R - 1) / R) - 1 + R / (exp R - 1)`. -/
theorem sharpRange {n : ℕ} (hn : 0 < n) (z u : Vec n) (R : ℝ)
    (hr : 0 < R) (hd : diamLe u R) :
    klSoftmax z (z + u) ≤
      Real.log ((Real.exp R - 1) / R) - 1 + R / (Real.exp R - 1) := by
  have hne : (univ : Finset (Fin n)).Nonempty := ⟨⟨0, hn⟩, mem_univ _⟩
  obtain ⟨j, _, hj⟩ := Finset.exists_min_image univ u hne
  let v := fun i => u i - u j
  let k := (Real.exp R - 1) / R
  have hk : 0 < k := div_pos (by linarith [Real.add_one_le_exp R]) hr
  have he (i : Fin n) : Real.exp (v i) ≤ 1 + k * v i := by
    have lo : 0 ≤ v i := sub_nonneg.mpr (hj i (mem_univ _))
    have hi : v i / R ≤ 1 := (div_le_one hr).mpr (hd i j)
    have hc := convexOn_exp.2 (Set.mem_univ (0 : ℝ)) (Set.mem_univ R)
      (sub_nonneg.mpr hi) (div_nonneg lo hr.le) (sub_add_cancel 1 (v i / R))
    simp only [smul_eq_mul, mul_zero, zero_add, div_mul_cancel₀ _ hr.ne', Real.exp_zero] at hc
    refine hc.trans_eq ?_
    unfold k
    ring
  have hg : klSoftmax z (z + u) = klSoftmax z (z + v) := by
    rw [← Sub5.gaugeKL z (z + u) 0 (-u j)]
    congr 1
    · funext i
      exact zero_add _
    · funext i
      simp only [Pi.add_apply, v]
      ring
  have hzero : klSoftmax z z = 0 := by
    unfold klSoftmax
    simp [div_self (softmaxVec_pos hn z _).ne']
  have heq := klSoftmax_add_sub hn z z v
  rw [hzero, sub_zero] at heq
  rw [hg, heq]
  let X := ∑ i, softmaxVec z i * Real.exp (v i)
  have hx : 0 < X := sum_pos (fun i _ => mul_pos (softmaxVec_pos hn _ i) (Real.exp_pos _)) hne
  have hu : X ≤ 1 + k * ∑ i, softmaxVec z i * v i := by
    calc
      _ ≤ ∑ i, softmaxVec z i * (1 + k * v i) :=
        sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (he i) (softmaxVec_pos hn z i).le
      _ = _ := by
        simp only [mul_add, mul_one, sum_add_distrib, sum_softmaxVec_eq_one hn z, Finset.mul_sum]
        congr 1
        apply sum_congr rfl
        intro i _
        ring
  have ht := Real.log_le_sub_one_of_pos (div_pos hx hk)
  rw [Real.log_div hx.ne' hk.ne'] at ht
  have hb : X / k ≤ 1 / k + ∑ i, softmaxVec z i * v i := by
    apply (div_le_iff₀ hk).2
    rw [add_mul, div_mul_cancel₀ _ hk.ne', mul_comm _ k]
    exact hu
  have hinv : 1 / k = R / (Real.exp R - 1) := by
    rw [one_div]
    exact inv_div _ _
  rw [hinv] at hb
  change Real.log X - _ ≤ Real.log k - 1 + _
  linarith

/-- Softmax-weighted centered covariance `∑_i softmaxVec z i * (x i - μ_x) * (y i - μ_y)`. -/
def covar {n : ℕ} (z x y : Vec n) : ℝ :=
  ∑ i, softmaxVec z i * (x i - softmaxMean z x) * (y i - softmaxMean z y)

/-- Exact multi-source Fisher Gram identity: for any logits `z` and perturbation sources `a_j`,
`softmaxVar z (∑ j, a j) = ∑ j, ∑ k, covar z (a j) (a k)` (capturing diagonal single-source
variances plus signed pairwise interaction cross-terms). -/
theorem sourceGram {n m : ℕ} (z : Vec n) (a : Fin m → Vec n) :
    softmaxVar z (∑ j, a j) = ∑ j, ∑ k, covar z (a j) (a k) := by
  have h : softmaxMean z (∑ j, a j) = ∑ j, softmaxMean z (a j) := by
    unfold softmaxMean
    simp only [Finset.sum_apply, Finset.mul_sum]
    exact sum_comm
  unfold softmaxVar covar
  rw [h]
  conv_rhs =>
    arg 2
    ext j
    rw [sum_comm]
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [Finset.sum_apply, ← sum_sub_distrib, sq, sum_mul_sum, Finset.mul_sum]
  simp only [Finset.mul_sum, mul_assoc]

/-- Exact additive residual unroll across `N` layers via backward composition of additive suffix
maps: given additive maps `J_i, P_i : E →+ E` on an `[AddCommGroup E]`, forward recurrence
`e (i + 1) = J_i (e i) + d i + r i`, backward composition `P_i = P_{i+1} ∘ J_i`, and terminal
identity `P_N = id`, proves `e N = P 0 (e 0) + ∑_{i < N} P (i + 1) (d i + r i)`. -/
theorem terminalUnroll {E : Type} [AddCommGroup E]
    (N : ℕ) (J P : ℕ → E →+ E) (e d r : ℕ → E)
    (he : ∀ i < N, e (i + 1) = J i (e i) + d i + r i)
    (hp : ∀ i < N, ∀ x, P i x = P (i + 1) (J i x))
    (hi : ∀ x, P N x = x) :
    e N = P 0 (e 0) + ∑ i ∈ range N, P (i + 1) (d i + r i) := by
  have h : ∑ i ∈ range N, P (i + 1) (d i + r i) =
      ∑ i ∈ range N, (P (i + 1) (e (i + 1)) - P i (e i)) := by
    apply sum_congr rfl
    intro i h
    have hlt := mem_range.mp h
    rw [he i hlt, hp i hlt, map_add, map_add, map_add]
    abel
  rw [h, sum_range_sub (fun i => P i (e i)), hi]
  abel

/-- Coordinate `i` of `RMSNorm` with variance floor `ε` evaluated along the ray `t ↦ x + t • v`. -/
def rmsCoord {n : ℕ} (x v : Vec n) (ε : ℝ) (i : Fin n) (t : ℝ) : ℝ :=
  (x i + t * v i) / Real.sqrt (ε + normSq (x + t • v) / (n : ℝ))

/-- Exact second directional derivative (curvature) of `RMSNorm` coordinate `i` at `t = 0` for
any `0 < ε`: equals `-2 v_i a / s³ - x_i b / s³ + 3 x_i a² / s⁵` where `s = √(ε + ‖x‖² / n)`,
`a = ⟨x, v⟩ / n`, and `b = ‖v‖² / n`. -/
theorem rmsCurvature {n : ℕ} (x v : Vec n) (ε : ℝ) (i : Fin n) (he : 0 < ε) :
    let s := Real.sqrt (ε + normSq x / (n : ℝ))
    let a := dotProduct x v / (n : ℝ)
    let b := normSq v / (n : ℝ)
    HasDerivAt (deriv (rmsCoord x v ε i))
      (-2 * v i * a / s^3 - x i * b / s^3 + 3 * x i * a^2 / s^5) 0 := by
  intro s a b
  let g (t : ℝ) := ε + normSq (x + t • v) / (n : ℝ)
  let w (t : ℝ) := Real.sqrt (g t)
  let f (t : ℝ) := x i + t * v i
  let d (t : ℝ) := a + t * b
  have hg (t : ℝ) : 0 < g t :=
    add_pos_of_pos_of_nonneg he (div_nonneg (normSq_nonneg _) (by positivity))
  have hw (t : ℝ) : 0 < w t := Real.sqrt_pos.mpr (hg t)
  have dg (t : ℝ) : HasDerivAt g (2 * d t) t := by
    have hpoly : g = fun r => ε + normSq x / (n : ℝ) + 2 * r * a + r^2 * b := by
      funext r
      have h : normSq (x + r • v) = normSq x + 2 * r * dotProduct x v + r^2 * normSq v := by
        unfold normSq dotProduct
        simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.mul_sum,
          ← sum_add_distrib]
        apply sum_congr rfl
        intro j _
        ring
      unfold g a b
      rw [h]
      ring
    rw [hpoly]
    have h := ((((hasDerivAt_id' t).const_mul 2).mul_const a).const_add
      (ε + normSq x / (n : ℝ))).add ((hasDerivAt_pow 2 t).mul_const b)
    convert h using 1
    unfold d
    ring
  have dw (t : ℝ) : HasDerivAt w (d t / w t) t := by
    have h := (dg t).sqrt (hg t).ne'
    rw [mul_div_mul_left _ _ (by norm_num : (2 : ℝ) ≠ 0)] at h
    exact h
  have df (t : ℝ) : HasDerivAt f (v i) t := by
    simpa only [one_mul] using ((hasDerivAt_id' t).mul_const (v i)).const_add (x i)
  have dd (t : ℝ) : HasDerivAt d b t := by
    simpa only [one_mul] using ((hasDerivAt_id' t).mul_const b).const_add a
  have hfirst : deriv (rmsCoord x v ε i) =
      fun t => v i / w t - f t * d t / (w t)^3 := by
    funext t
    change deriv (f / w) t = _
    rw [((df t).div (dw t) (hw t).ne').deriv]
    have h := (hw t).ne'
    field_simp
  rw [hfirst]
  have hd := ((hasDerivAt_const (0 : ℝ) (v i)).div (dw 0) (hw 0).ne').sub
    (((df 0).mul (dd 0)).div ((dw 0).pow 3) (pow_ne_zero _ (hw 0).ne'))
  have hw0 : w 0 = s := by simp [w, g, s]
  have hf0 : f 0 = x i := by simp [f]
  have hd0 : d 0 = a := by simp [d]
  have hs : 0 < s := hw0 ▸ hw 0
  convert hd using 1
  simp only [Pi.pow_apply, Pi.mul_apply, hw0, hf0, hd0]
  field_simp
  ring

/-- One-step perturbed Householder DeltaNet energy bound: on the closed unit key ball
`normSq k ≤ 1` with `0 ≤ β ≤ 2`, proves `normSq (householderMap a β k x + e) ≤ 2 (a² normSq x + normSq e)`. -/
theorem statePerturb {n : ℕ} (a β : ℝ) (k x e : Vec n)
    (hk : normSq k ≤ 1) (hb : 0 ≤ β) (ht : β ≤ 2) :
    normSq (householderMap a β k x + e) ≤
      2 * (a ^ 2 * normSq x + normSq e) := by
  have h (u : Vec n) : normSq (u + e) ≤ 2 * (normSq u + normSq e) := by
    unfold normSq
    rw [← sum_add_distrib, Finset.mul_sum]
    apply sum_le_sum
    intro i _
    simp only [Pi.add_apply]
    nlinarith [sq_nonneg (u i - e i)]
  exact (h _).trans (by
    have hc := AttnToDelta.householder_ball_contraction (a := a) (x := x) hk hb ht
    linarith)

/-- Routed output certificate lifting `GroupedPaged.ratioCert`: given `0 < ∑ L_i`, `L_i ≤ z_i`,
per-group numerator bounds `∀ i, ‖N_i - z_i • y - A_i‖ ≤ ε_i`, and a map `O` satisfying the global
anchored Lipschitz bound `∀ x, ‖O x - O y‖ ≤ g * ‖x - y‖` (`0 ≤ g`), proves
`‖O ((∑ z_i)⁻¹ • ∑ N_i) - O y‖ ≤ g ((‖∑ A_i‖ + ∑ ε_i) / ∑ L_i)`. -/
theorem routedOutput {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {m : ℕ} (z L ε : Vec m) (N A : Fin m → E) (y : E)
    (hp : 0 < ∑ i, L i) (hl : ∀ i, L i ≤ z i)
    (he : ∀ i, ‖N i - z i • y - A i‖ ≤ ε i)
    (O : E → E) (g : ℝ) (hg : 0 ≤ g)
    (ho : ∀ x, ‖O x - O y‖ ≤ g * ‖x - y‖) :
    ‖O ((∑ i, z i)⁻¹ • ∑ i, N i) - O y‖ ≤
      g * ((‖∑ i, A i‖ + ∑ i, ε i) / ∑ i, L i) :=
  (ho _).trans (mul_le_mul_of_nonneg_left
    (GroupedPaged.ratioCert univ z N A y L ε hp
      (fun i _ => hl i) (fun i _ => he i)) hg)

/-- Exact-real analytic multi-source Fisher KLD upper certificate (`0 < n`, in `noncomputable`
exact real arithmetic): for perturbation `(∑_j a_j) + r` with oscillation bound
`diamLe ((∑_j a_j) + r) R` and remainder standard-deviation bound `√(softmaxVar z r) ≤ ε`, proves
`klSoftmax z (z + ((∑_j a_j) + r)) ≤ phi R * (√(∑_j ∑_k covar z (a_j) (a_k)) + ε)²`. -/
theorem terminalCertificate {n m : ℕ} (hn : 0 < n) (z r : Vec n)
    (a : Fin m → Vec n) (R ε : ℝ) (hd : diamLe ((∑ j, a j) + r) R)
    (he : Real.sqrt (softmaxVar z r) ≤ ε) :
    klSoftmax z (z + ((∑ j, a j) + r)) ≤
      phi R * (Real.sqrt (∑ j, ∑ k, covar z (a j) (a k)) + ε) ^ 2 := by
  rw [← sourceGram]
  refine (sharpSandwich hn z _ R hd).2.trans ?_
  apply mul_le_mul_of_nonneg_left _ (phiNonneg _)
  let x := ∑ j, a j
  let f := fun (y : Vec n) (i : Fin n) =>
    Real.sqrt (softmaxVec z i) * (y i - softmaxMean z y)
  have hs (y : Vec n) : softmaxVar z y = ∑ i, f y i ^ 2 := by
    unfold softmaxVar
    apply sum_congr rfl
    intro i _
    simp only [f, mul_pow, Real.sq_sqrt (softmaxVec_pos hn z i).le]
  have ha (i : Fin n) : f (x + r) i = f x i + f r i := by
    simp only [f, Pi.add_apply, softmaxMean, mul_add, sum_add_distrib]
    ring
  have hcs := Real.sum_mul_le_sqrt_mul_sqrt univ (f x) (f r)
  rw [← hs, ← hs] at hcs
  have eq : softmaxVar z (x + r) = softmaxVar z x + softmaxVar z r +
      2 * ∑ i, f x i * f r i := by
    rw [hs, hs, hs, Finset.mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    rw [ha]
    ring
  have hn' (y : Vec n) : 0 ≤ softmaxVar z y := by
    rw [hs]
    exact sum_nonneg fun _ _ => sq_nonneg _
  refine le_trans (b := (Real.sqrt (softmaxVar z x) + Real.sqrt (softmaxVar z r)) ^ 2) ?_ ?_
  · rw [add_sq, Real.sq_sqrt (hn' x), Real.sq_sqrt (hn' r)]
    linarith
  · exact pow_le_pow_left₀ (by positivity) (add_le_add le_rfl he) _

/-! ## §4. Coupled Multi-Stage Bellman DP, Gap/Ratio Certificates & Exact Qwen 3.5 Witnesses -/

/-- Exact coupled multi-stage Bellman DP `IsLeast` optimality: given transition relation `edge`,
stage costs `cost`, terminal cost `term`, feasible terminal predicate `ok`, Bellman lower-bound
inequalities `hstep` and `hend`, and a valid `N`-step trajectory `s` from `start` to `ok (s N)`
attaining potential tightness `ht` and `he`, proves `s` globally minimizes total path+terminal cost. -/
theorem coupledBellman {X : Type} (N : ℕ) (start : X)
    (edge : ℕ → X → X → Prop) (cost : ℕ → X → X → ℝ)
    (P : ℕ → X → ℝ) (term : X → ℝ) (ok : X → Prop)
    (hstep : ∀ i < N, ∀ x y, edge i x y →
      P i x ≤ cost i x y + P (i + 1) y)
    (hend : ∀ x, ok x → P N x ≤ term x)
    (s : ℕ → X) (hs : s 0 = start) (hf : ok (s N))
    (ha : ∀ i < N, edge i (s i) (s (i + 1)))
    (ht : ∀ i < N, P i (s i) = cost i (s i) (s (i + 1)) + P (i + 1) (s (i + 1)))
    (he : P N (s N) = term (s N)) :
    let value := fun x : ℕ → X =>
      (∑ i ∈ range N, cost i (x i) (x (i + 1))) + term (x N)
    IsLeast {q : ℝ | ∃ x : ℕ → X, x 0 = start ∧ ok (x N) ∧
      (∀ i < N, edge i (x i) (x (i + 1))) ∧ q = value x} (value s) := by
  intro value
  have tel (x : ℕ → X) :
      (∑ i ∈ range N, (P i (x i) - P (i + 1) (x (i + 1)))) =
      P 0 (x 0) - P N (x N) := by
    rw [Finset.sum_sub_distrib]
    have h := sum_range_sub (fun i => P i (x i)) N
    rw [Finset.sum_sub_distrib] at h
    linarith
  refine ⟨⟨s, hs, hf, ha, rfl⟩, ?_⟩
  rintro _ ⟨x, hx, hy, hz, rfl⟩
  have h := tel s
  have j := tel x
  rw [hs, he] at h
  rw [hx] at j
  have h₁ : (∑ i ∈ range N, cost i (s i) (s (i + 1))) =
      P 0 start - term (s N) := by
    refine Eq.trans ?_ h
    apply sum_congr rfl
    intro i hi
    linarith [ht i (mem_range.mp hi)]
  have h₂ : P 0 start - P N (x N) ≤ ∑ i ∈ range N, cost i (x i) (x (i + 1)) := by
    rw [← j]
    apply sum_le_sum
    intro i hi
    have hlt := mem_range.mp hi
    linarith [hstep i hlt _ _ (hz i hlt)]
  change value s ≤ value x
  unfold value
  linarith [hend _ hy]

/-- Two-sided avoidable-compiler-gap enclosure: whenever `l ≤ opt ≤ u ≤ k`, proves
`0 ≤ k - u ≤ k - opt ≤ k - l`. -/
theorem gapInterval (k u l opt : ℝ)
    (hl : l ≤ opt) (ho : opt ≤ u) (hu : u ≤ k) :
    0 ≤ k - u ∧ k - u ≤ k - opt ∧ k - opt ≤ k - l := by
  constructor
  · exact sub_nonneg.mpr hu
  · exact ⟨sub_le_sub_left ho _, sub_le_sub_left hl _⟩

/-- Exact optimality-ratio certificate: whenever `0 < l ≤ opt ≤ k ≤ U`, proves
`1 ≤ k / opt ≤ U / l`. -/
theorem ratioCertificate (k U l opt : ℝ)
    (hp : 0 < l) (hl : l ≤ opt) (ho : opt ≤ k) (hu : k ≤ U) :
    1 ≤ k / opt ∧ k / opt ≤ U / l := by
  have h := hp.trans_le hl
  refine ⟨(one_le_div h).2 ho, (div_le_div_iff₀ h hp).2 ?_⟩
  exact (mul_le_mul_of_nonneg_right hu hp.le).trans
    (mul_le_mul_of_nonneg_left hl ((h.le.trans ho).trans hu))

/-- Axiom-free (`decide`) exact integer parameter accounting for `Qwen/Qwen3.5-0.8B`:
verifies teacher total (`752,393,024`), 20% 2-tier sweep (`601,721,664`), earlier flagship
(`600,935,232`), 4-tier Candidate A (`601,726,784`), exact integer 80% cap `601,914,419`, and
`187,635` slack (certifies integer parameter accounting only, not empirical KL or perplexity). -/
theorem budget08 :
    let p := Sub5.fourTierVocabParams 32768 1024 26944 40416 67360 80832 640 448 352 288
    let cap := 752393024 * 4 / 5
    233872192 + 3072 * 86016 + 248320 * 1024 = 752393024 ∧
    235309888 + 3072 * 81280 + 116719616 = 601721664 ∧
    235309888 + 3072 * 81024 + 116719616 = 600935232 ∧
    233872192 + 3072 * 81664 + p = 601726784 ∧
    cap = 601914419 ∧ cap - 601726784 = 187635 ∧ 601726784 ≤ cap := by
  decide

/-- Axiom-free (`decide`) exact integer parameter accounting for `Qwen/Qwen3.5-4B`:
verifies 4-tier vocab (`294,267,904`), matched Candidates `4A = 4B = 3,363,952,640`, exact
integer 80% cap `3,364,601,036`, and `648,396` slack (certifies integer parameter accounting
only; live 4B KL/perplexity measurements are outside this certificate). -/
theorem budget4 :
    let v := Sub5.fourTierVocabParams 32768 2560 26944 40416 67360 80832 1600 1120 880 720
    let a := 4205751296 - 248320 * 2560 - 509 * (3 * 2560 * 128) + v
    let b := 4205751296 - 248320 * 2560 - 417 * (3 * 2560 * 128)
      - 70778880 - 19660800 + v
    let cap := 4205751296 * 4 / 5
    v = 294267904 ∧ a = 3363952640 ∧ a = b ∧
    cap = 3364601036 ∧ cap - a = 648396 ∧ a ≤ cap := by
  decide

/-- Axiom-free (`decide`) exact scaled-integer (`× 10^18`) arithmetic check of three contrasts
across five cells (`i, o, c, io, all`) of the archived `CandA_WT2_64K` 8-way factorial KL
experiment (`l4_v73_sub5pct_20pct_shootout.json`): verifies `i + o + c = all + 3,874,303,364,610,225`
(`-5.2056%` rounded net sub-additive interaction relative to `i + o + c`),
`io + c = all + 2,174,258,238,151,415`, and `i + o = io + 1,700,045,126,458,810` (certifies exact
integer arithmetic of those five recorded measurements, not all eight cells or empirical causality). -/
theorem factorialWitness :
    let i := 21132782849241000
    let o := 21153477680654485
    let c := 32139299684020720
    let io := 40586215403436675
    let all := 70551256849305980
    i + o + c = all + 3874303364610225 ∧
    io + c = all + 2174258238151415 ∧
    i + o = io + 1700045126458810 := by
  decide

end
end Chord.V73.OneShotQwen35
