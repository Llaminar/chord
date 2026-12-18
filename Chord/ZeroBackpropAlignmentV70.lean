-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.ATGWeightTransportV70
import Mathlib.LinearAlgebra.Matrix.PosDef

/-!
# Chord v7.0 — Tier-1 Zero-Backprop ATG Alignment Foundations

This module formalizes the exact-real mathematical contracts underlying Tier-1
zero-backpropagation ATG alignment (`trustLevel = 0`, zero unproved placeholders,
standard logical foundations only):

1. **§1 Proximal Layerwise Output Ridge (`μ > 0`):**
   - Symmetry, Mathlib positive definiteness `M.PosDef`, exact quadratic-form identity
     `vᵀ M v = ‖X v‖₂² + μ ‖v‖₂² ≥ μ ‖v‖₂²`, injectivity, determinant invertibility
     `IsUnit M.det`, explicit two-sided matrix inverse `Minv`, and unique closed-form
     existence (`∃! W_star`) of the proximal ridge normal-equation solution
     (`proximal_ridge_gram_posDef_invertible`).
   - Exact quadratic square-completion identity, global-minimality ↔ normal-equations
     biconditional, and strict uniqueness (`proxRidgeObj`, `proximal_ridge_normal_eq`).
   - Exact proximal objective drop identity, monotone squared Frobenius residual
     improvement (strict whenever `W_star ≠ W_atg`), exact reflected-point identity
     `‖X W_atgᵀ - Y‖_F² = ‖X (W_star + (W_star - W_atg))ᵀ - Y‖_F² + 4 μ ‖W_star - W_atg‖_F²`,
     sharp parameter displacement bound `‖W_star - W_atg‖_F² ≤ ‖X W_atgᵀ - Y‖_F² / (4 μ)`,
     and weaker corollaries `≤ ‖X W_atgᵀ - Y‖_F² / (2 μ)` and `≤ ‖X W_atgᵀ - Y‖_F² / μ`
     (`proximal_ridge_monotone_cert`), plus a parametric sharpness witness attaining exact
     equality at `1 / (4 μ)` for every `μ > 0` (`proximal_ridge_displacement_sharp_witness`).
2. **§2 Exact `d_S × d_T` LM-Head Feature-Lift Ridge:**
   - Exact algebraic collapse `X (W_H^T Bᵀ)ᵀ = (X B) (W_H^T)ᵀ` and exact one-way forward
     reduction: any solution `B` of the `d_S × d_T` feature-lift proximal normal equations
     induces `W_H^S = W_H^T Bᵀ` solving the full `V × d_S` vocabulary proximal-ridge normal
     equations (and globally minimizing the full-vocabulary proximal objective when `μ > 0`;
     the reverse implication does not hold in general when `W_H^T` is rank-deficient)
     (`lm_head_feature_lift_exact`).
   - Exact full-vocabulary squared Frobenius logit-error bound
     `‖X (W_H^S)ᵀ - H_T (W_H^T)ᵀ‖_F² ≤ ‖W_H^T‖_op² · ‖X B - H_T‖_F²` plus monotone
     upper-bound improvement over the prior lift `B0` when `B` solves the `d_S × d_T`
     proximal feature-lift ridge with `μ > 0` (`lm_head_feature_lift_logit_mse_bound`;
     dividing by `N > 0` yields per-sample mean squared Euclidean error, whereas per-entry
     MSE across `V` logits versus `d_T` features carries a `d_T / V` width factor).
3. **§3 Convex 1-D Forward-KL Logit Temperature Calibration (`0 < V`):**
   - Exact uniform baseline identity `klSoftmax zT 0 = log V + ∑ p_T log p_T`
     (`klSoftmax_uniform_eq`).
   - Exact first derivative `E_{q_β}[z] - E_{p_T}[z]`, second derivative
     `Var_{q_β}(z) ≥ 0`, monotonicity of the derivative, global convexity on `ℝ`,
     tangent lower bound, and stationarity ↔ global-minimality equivalence for
     `β ↦ klSoftmax zT (β z + b)` (`scaledLogits`, `softmaxMean`, `softmaxVar`,
     `forward_kl_temp_convex`).
   - For any finite batch `S` with nonnegative weights `∀ t ∈ S, 0 ≤ w t`: global
     convexity of the weighted calibration objective `F`, exact batch stationarity ↔
     global optimality, and for any stationary / optimal `β_star`, guaranteed dominance
     `F β_star ≤ min (F 1) (F 0)` over both the uncalibrated student `softmax(z + b)`
     (`β = 1`) and the pure prior `softmax(b)` (`β = 0`, specializing to the uniform
     distribution when `b = 0`) on the evaluated calibration batch
     (`forward_kl_temp_beats_baseline_and_prior`).
4. **§4 Trace-Equalized Layer Covariance (`0 < M`, `∀ m, 0 < Matrix.trace (S m)`, `∀ m, 0 < c m`):**
   - Exact invariance of `balancedSigma` to arbitrary positive per-stage scaling
     `c m > 0`, exact unit total trace, uniform `1 / M` per-stage trace contribution for
     every stage `m : Fin M` (including Block 0), and preservation of symmetry, nonnegative
     quadratic forms, and standard Mathlib positive semidefiniteness `Matrix.PosSemidef`
     (`balancedSigma`, `balanced_sigma_stage_weight`).
-/

namespace Chord.V70.ZeroBackprop

open Finset Chord.V67 Chord.V70

noncomputable section

/-! ## 0. Elementary Frobenius & 1-D Convexity Helpers -/

private theorem frobSqRect_transpose {m n : ℕ} (A : Rect m n) :
    frobSqRect A.transpose = frobSqRect A :=
  frobInner_transpose A A

private theorem frobInner_mul_left {m k n : ℕ} (A : Rect m k) (B : Rect k n) (C : Rect m n) :
    frobInner (A * B) C = frobInner B (A.transpose * C) := by
  unfold frobInner
  simp only [Matrix.mul_apply, Matrix.transpose_apply, sum_mul, mul_sum]
  calc
    ∑ i : Fin m, ∑ j : Fin n, ∑ l : Fin k, A i l * B l j * C i j
        = ∑ j : Fin n, ∑ i : Fin m, ∑ l : Fin k, A i l * B l j * C i j := sum_comm
    _ = ∑ j : Fin n, ∑ l : Fin k, ∑ i : Fin m, A i l * B l j * C i j :=
          sum_congr rfl fun j _ => sum_comm
    _ = ∑ l : Fin k, ∑ j : Fin n, ∑ i : Fin m, A i l * B l j * C i j := sum_comm
    _ = ∑ l : Fin k, ∑ j : Fin n, ∑ i : Fin m, B l j * (A i l * C i j) :=
          sum_congr rfl fun l _ => sum_congr rfl fun j _ =>
            sum_congr rfl fun i _ => by ring

private theorem frobInner_add_right {m n : ℕ} (A B C : Rect m n) :
    frobInner A (B + C) = frobInner A B + frobInner A C := by
  rw [frobInner_symm, frobInner_add_left, frobInner_symm B A, frobInner_symm C A]

private theorem frobInner_sub_left {m n : ℕ} (A B C : Rect m n) :
    frobInner (A - B) C = frobInner A C - frobInner B C := by
  have h : A - B = A + (-1 : ℝ) • B := by
    ext i j
    simp [sub_eq_add_neg]
  rw [h, frobInner_add_left, frobInner_smul_left]
  ring

private theorem frobInner_sub_right {m n : ℕ} (A B C : Rect m n) :
    frobInner A (B - C) = frobInner A B - frobInner A C := by
  rw [frobInner_symm, frobInner_sub_left, frobInner_symm B A, frobInner_symm C A]

private theorem frobInner_smul_right {m n : ℕ} (c : ℝ) (A B : Rect m n) :
    frobInner A (c • B) = c * frobInner A B := by
  rw [frobInner_symm, frobInner_smul_left, frobInner_symm]

private theorem frobSqRect_add {m n : ℕ} (A B : Rect m n) :
    frobSqRect (A + B) = frobSqRect A + 2 * frobInner A B + frobSqRect B := by
  unfold frobSqRect
  rw [frobInner_add_left, frobInner_add_right, frobInner_add_right, frobInner_symm B A]
  ring

private theorem frobSqRect_smul {m n : ℕ} (c : ℝ) (A : Rect m n) :
    frobSqRect (c • A) = c ^ 2 * frobSqRect A := by
  unfold frobSqRect
  rw [frobInner_smul_left, frobInner_smul_right]
  ring

private theorem frobSqRect_eq_zero_iff {m n : ℕ} (A : Rect m n) :
    frobSqRect A = 0 ↔ A = 0 := by
  constructor
  · intro h
    unfold frobSqRect frobInner at h
    have hrow : ∀ i ∈ (univ : Finset (Fin m)), ∑ j : Fin n, A i j * A i j = 0 :=
      (sum_eq_zero_iff_of_nonneg fun i _ => sum_nonneg fun j _ => mul_self_nonneg _).mp h
    ext i j
    have hentry : A i j * A i j = 0 :=
      (sum_eq_zero_iff_of_nonneg fun k _ => mul_self_nonneg _).mp (hrow i (mem_univ i))
        j (mem_univ j)
    exact mul_self_eq_zero.mp hentry
  · intro h
    subst h
    simp [frobSqRect, frobInner]

private theorem normSq_mulVec_le_opNorm_sq {m n : ℕ} (A : Rect m n) (x : Fin n → ℝ) :
    normSq (A.mulVec x) ≤ opNormRect A ^ 2 * normSq x := by
  let xv : Vec n := WithLp.toLp 2 x
  have h := opNormRect_mulVec_le A xv
  have hsq := (sq_le_sq₀ (norm_nonneg _)
    (mul_nonneg (opNormRect_nonneg A) (norm_nonneg xv))).mpr h
  rw [mul_pow, vec_norm_sq_eq_normSq, vec_norm_sq_eq_normSq] at hsq
  have he : (A.toEuclideanLin xv).ofLp = A.mulVec x := funext (toEuclideanLin_ofLp A xv)
  rwa [he] at hsq

private theorem frobSqRect_mul_le_opNorm_sq {m k n : ℕ} (A : Rect m k) (B : Rect k n) :
    frobSqRect (A * B) ≤ opNormRect A ^ 2 * frobSqRect B := by
  unfold frobSqRect frobInner
  simp only [← sq]
  rw [sum_comm, sum_comm (f := fun i j => B i j ^ 2), mul_sum]
  refine sum_le_sum fun j _ => ?_
  simpa [normSq, Matrix.mul_apply, Matrix.mulVec, dotProduct] using
    normSq_mulVec_le_opNorm_sq A (fun i => B i j)

private theorem monotone_of_hasDerivAt_nonneg {f f' : ℝ → ℝ}
    (hd : ∀ x, HasDerivAt f (f' x) x) (hnn : ∀ x, 0 ≤ f' x) : Monotone f := by
  intro x y hxy
  rcases eq_or_lt_of_le hxy with rfl | hlt
  · exact le_rfl
  · obtain ⟨c, _, hc⟩ := exists_hasDerivAt_eq_slope f f' hlt
      (fun t _ => (hd t).continuousAt.continuousWithinAt)
      (fun t _ => hd t)
    have hnonneg : 0 ≤ (f y - f x) / (y - x) := by rw [← hc]; exact hnn c
    have hsub : 0 ≤ f y - f x := (div_nonneg_iff.mp hnonneg).elim
      (fun h => h.1) (fun h => by linarith)
    linarith

private theorem tangent_le_of_monotone_hasDerivAt {f f' : ℝ → ℝ}
    (hd : ∀ x, HasDerivAt f (f' x) x) (hmono : Monotone f') (x y : ℝ) :
    f x + f' x * (y - x) ≤ f y := by
  rcases lt_trichotomy x y with hlt | rfl | hgt
  · obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope f f' hlt
      (fun t _ => (hd t).continuousAt.continuousWithinAt)
      (fun t _ => hd t)
    have hle : f' x ≤ (f y - f x) / (y - x) := by
      rw [← hslope]
      exact hmono hc.1.le
    have hmul := (le_div_iff₀ (sub_pos.mpr hlt)).mp hle
    linarith
  · linarith
  · obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope f f' hgt
      (fun t _ => (hd t).continuousAt.continuousWithinAt)
      (fun t _ => hd t)
    have hle : (f x - f y) / (x - y) ≤ f' x := by
      rw [← hslope]
      exact hmono hc.2.le
    have hmul := (div_le_iff₀ (sub_pos.mpr hgt)).mp hle
    linarith

private theorem convexOn_univ_of_monotone_hasDerivAt {f f' : ℝ → ℝ}
    (hd : ∀ x, HasDerivAt f (f' x) x) (hmono : Monotone f') :
    ConvexOn ℝ Set.univ f := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  let m : ℝ := a * x + b * y
  have h1 := tangent_le_of_monotone_hasDerivAt hd hmono m x
  have h2 := tangent_le_of_monotone_hasDerivAt hd hmono m y
  have hm1 := mul_le_mul_of_nonneg_left h1 ha
  have hm2 := mul_le_mul_of_nonneg_left h2 hb
  have hid : a * (f m + f' m * (x - m)) + b * (f m + f' m * (y - m)) = f m := by
    have hcomb : a * (x - m) + b * (y - m) = 0 := by
      unfold m
      calc
        a * (x - (a * x + b * y)) + b * (y - (a * x + b * y))
            = (1 - (a + b)) * (a * x + b * y) := by ring
        _ = 0 := by rw [hab]; ring
    calc
      a * (f m + f' m * (x - m)) + b * (f m + f' m * (y - m))
          = (a + b) * f m + f' m * (a * (x - m) + b * (y - m)) := by ring
      _ = 1 * f m + f' m * 0 := by rw [hab, hcomb]
      _ = f m := by ring
  simpa [smul_eq_mul, m] using by linarith

/-! ## 1. Proximal Layerwise Output Ridge -/

/-- Proximal ridge objective `‖X Wᵀ - Y‖_F² + μ ‖W - W_atg‖_F²` anchoring layerwise
output alignment to the transported ATG weight matrix `W_atg`. -/
def proxRidgeObj {N dIn dOut : ℕ} (X : Rect N dIn) (Y : Rect N dOut)
    (W_atg : Rect dOut dIn) (μ : ℝ) (W : Rect dOut dIn) : ℝ :=
  frobSqRect (X * W.transpose - Y) + μ * frobSqRect (W - W_atg)

/-- Symmetry, Mathlib positive definiteness `M.PosDef`, exact quadratic-form identity and
lower bound, injectivity, determinant invertibility, explicit two-sided matrix inverse
`Minv`, and unique closed-form existence (`∃! W_star`) of the proximal ridge normal-equation
solution for `M = Xᵀ X + μ I` (`μ > 0`). -/
theorem proximal_ridge_gram_posDef_invertible {N dIn dOut : ℕ}
    (X : Rect N dIn) (Y : Rect N dOut) (W_atg : Rect dOut dIn)
    {μ : ℝ} (hμ : 0 < μ) :
    let M : Rect dIn dIn := X.transpose * X + μ • (1 : Rect dIn dIn)
    M.IsSymm ∧
    M.PosDef ∧
    (∀ v : Fin dIn → ℝ, dotProduct v (M.mulVec v) = normSq (X.mulVec v) + μ * normSq v) ∧
    (∀ v : Fin dIn → ℝ, μ * normSq v ≤ dotProduct v (M.mulVec v)) ∧
    Function.Injective M.mulVec ∧
    IsUnit M.det ∧
    (∃ Minv : Rect dIn dIn,
      M * Minv = 1 ∧ Minv * M = 1 ∧
      let W_star : Rect dOut dIn :=
        W_atg + (Minv * (X.transpose * (Y - X * W_atg.transpose))).transpose
      M * (W_star - W_atg).transpose = X.transpose * (Y - X * W_atg.transpose) ∧
      ∀ W : Rect dOut dIn,
        M * (W - W_atg).transpose = X.transpose * (Y - X * W_atg.transpose) → W = W_star) ∧
    ∃! W_star : Rect dOut dIn,
      M * (W_star - W_atg).transpose = X.transpose * (Y - X * W_atg.transpose) := by
  intro M
  have hsymm : M.IsSymm := by
    unfold Matrix.IsSymm M
    rw [Matrix.transpose_add, Matrix.transpose_mul, Matrix.transpose_transpose,
      Matrix.transpose_smul, Matrix.transpose_one]
  have hquad (v : Fin dIn → ℝ) :
      dotProduct v (M.mulVec v) = normSq (X.mulVec v) + μ * normSq v := by
    have hmul : M.mulVec v = X.transpose.mulVec (X.mulVec v) + μ • v := by
      unfold M
      rw [Matrix.add_mulVec, Matrix.mulVec_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec]
    rw [hmul, dotProduct_add, dotProduct_smul, Matrix.dotProduct_mulVec,
      Matrix.vecMul_transpose]
    unfold normSq dotProduct
    simp only [smul_eq_mul, sq]
  have hlb (v : Fin dIn → ℝ) : μ * normSq v ≤ dotProduct v (M.mulVec v) := by
    rw [hquad v]
    have hnn : 0 ≤ normSq (X.mulVec v) := sum_nonneg fun i _ => sq_nonneg _
    linarith
  have hposDef : M.PosDef := by
    rw [Matrix.posDef_iff_dotProduct_mulVec]
    refine ⟨by rwa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial], ?_⟩
    intro v hv
    have hns_pos : 0 < normSq v := by
      by_contra hle
      have hnn : 0 ≤ normSq v := sum_nonneg fun i _ => sq_nonneg _
      have hns0 : normSq v = 0 := le_antisymm (not_lt.mp hle) hnn
      apply hv
      funext i
      have hsq0 : v i ^ 2 = 0 :=
        (sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (v j)).mp hns0 i (mem_univ i)
      exact sq_eq_zero_iff.mp hsq0
    have hmul : 0 < μ * normSq v := mul_pos hμ hns_pos
    simpa [star_trivial] using lt_of_lt_of_le hmul (hlb v)
  have hinj_zero : ∀ v : Fin dIn → ℝ, M.mulVec v = 0 → v = 0 := by
    intro v hv
    have h0 : μ * normSq v ≤ 0 := by
      have h := hlb v
      rw [hv, dotProduct_zero] at h
      exact h
    have hnn : 0 ≤ normSq v := sum_nonneg fun i _ => sq_nonneg _
    have hns0 : normSq v = 0 := by nlinarith
    funext i
    have hsq0 : v i ^ 2 = 0 :=
      (sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (v j)).mp hns0 i (mem_univ i)
    exact sq_eq_zero_iff.mp hsq0
  have hinj : Function.Injective M.mulVec := by
    intro u v huv
    have hsub : M.mulVec (u - v) = 0 := by rw [Matrix.mulVec_sub, huv, sub_self]
    exact sub_eq_zero.mp (hinj_zero (u - v) hsub)
  have hsurj : Function.Surjective M.mulVecLin :=
    LinearMap.injective_iff_surjective.mp hinj
  choose col hcol using fun j : Fin dIn => hsurj (Pi.single j (1 : ℝ))
  let Minv : Rect dIn dIn := Matrix.of fun i j => col j i
  have hMN : M * Minv = 1 := by
    ext i j
    have hcolj : M.mulVec (col j) = Pi.single j 1 := hcol j
    have hij := congrFun hcolj i
    simpa [Matrix.mul_apply, Matrix.mulVec, dotProduct, Minv, Matrix.one_apply,
      Pi.single_apply, eq_comm] using hij
  have hNM : Minv * M = 1 := by
    have hM_eq : M * (Minv * M) = M * 1 := by
      rw [← Matrix.mul_assoc, hMN, Matrix.one_mul, Matrix.mul_one]
    ext i j
    have hcol_eq : M.mulVec (fun k => (Minv * M) k j) =
        M.mulVec (fun k => (1 : Rect dIn dIn) k j) := by
      funext r
      have hr := congrFun (congrFun hM_eq r) j
      simpa [Matrix.mul_apply, Matrix.mulVec, dotProduct] using hr
    exact congrFun (hinj hcol_eq) i
  have hdet_unit : IsUnit M.det := by
    refine isUnit_iff_exists_inv.mpr ⟨Minv.det, ?_⟩
    rw [← Matrix.det_mul, hMN, Matrix.det_one]
  let W_star : Rect dOut dIn :=
    W_atg + (Minv * (X.transpose * (Y - X * W_atg.transpose))).transpose
  have hsol : M * (W_star - W_atg).transpose = X.transpose * (Y - X * W_atg.transpose) := by
    have hdiff : (W_star - W_atg).transpose =
        Minv * (X.transpose * (Y - X * W_atg.transpose)) := by
      unfold W_star
      rw [add_sub_cancel_left, Matrix.transpose_transpose]
    rw [hdiff, ← Matrix.mul_assoc, hMN, Matrix.one_mul]
  have huniq : ∀ W : Rect dOut dIn,
      M * (W - W_atg).transpose = X.transpose * (Y - X * W_atg.transpose) → W = W_star := by
    intro W hW
    have h1 : (W - W_atg).transpose = Minv * (X.transpose * (Y - X * W_atg.transpose)) := by
      calc
        (W - W_atg).transpose = 1 * (W - W_atg).transpose := (Matrix.one_mul _).symm
        _ = (Minv * M) * (W - W_atg).transpose := by rw [hNM]
        _ = Minv * (M * (W - W_atg).transpose) := Matrix.mul_assoc _ _ _
        _ = Minv * (X.transpose * (Y - X * W_atg.transpose)) := by rw [hW]
    have h2 : W - W_atg = (Minv * (X.transpose * (Y - X * W_atg.transpose))).transpose := by
      rw [← Matrix.transpose_transpose (W - W_atg), h1]
    calc
      W = W_atg + (W - W_atg) := by abel
      _ = W_star := by rw [h2]
  exact ⟨hsymm, hposDef, hquad, hlb, hinj, hdet_unit,
    ⟨Minv, hMN, hNM, hsol, huniq⟩, ⟨W_star, hsol, huniq⟩⟩

/-- Exact proximal layerwise output ridge optimality theorem (`μ > 0`):
1. Under the normal equations `(Xᵀ X + μ I)(W_star - W_atg)ᵀ = Xᵀ (Y - X W_atgᵀ)`,
   the objective satisfies the exact square-completion identity
   `proxRidgeObj W = proxRidgeObj W_star + ‖X (W - W_star)ᵀ‖_F² + μ ‖W - W_star‖_F²`.
2. Global minimality of `W_star` is equivalent to the normal equations.
3. The global minimizer is strictly unique (`proxRidgeObj W = proxRidgeObj W_star → W = W_star`). -/
theorem proximal_ridge_normal_eq {N dIn dOut : ℕ}
    (X : Rect N dIn) (Y : Rect N dOut) (W_atg W_star : Rect dOut dIn)
    {μ : ℝ} (hμ : 0 < μ) :
    let M : Rect dIn dIn := X.transpose * X + μ • (1 : Rect dIn dIn)
    let rhs : Rect dIn dOut := X.transpose * (Y - X * W_atg.transpose)
    (M * (W_star - W_atg).transpose = rhs →
      ∀ W : Rect dOut dIn,
        proxRidgeObj X Y W_atg μ W =
          proxRidgeObj X Y W_atg μ W_star +
            frobSqRect (X * (W - W_star).transpose) +
            μ * frobSqRect (W - W_star)) ∧
    ((∀ W : Rect dOut dIn,
        proxRidgeObj X Y W_atg μ W_star ≤ proxRidgeObj X Y W_atg μ W) ↔
      M * (W_star - W_atg).transpose = rhs) ∧
    (M * (W_star - W_atg).transpose = rhs →
      ∀ W : Rect dOut dIn,
        proxRidgeObj X Y W_atg μ W = proxRidgeObj X Y W_atg μ W_star → W = W_star) := by
  intro M rhs
  let R : Rect N dOut := X * W_star.transpose - Y
  let D : Rect dOut dIn := W_star - W_atg
  let E : Rect dIn dOut := M * D.transpose - rhs
  have hE_eq : E = X.transpose * R + μ • D.transpose := by
    unfold E M rhs R D
    rw [Matrix.add_mul, Matrix.mul_assoc, Matrix.smul_mul, Matrix.one_mul,
      Matrix.mul_sub, Matrix.mul_sub, Matrix.transpose_sub, Matrix.mul_sub, Matrix.mul_sub]
    abel
  have hexpand (W : Rect dOut dIn) :
      proxRidgeObj X Y W_atg μ W =
        proxRidgeObj X Y W_atg μ W_star +
          frobSqRect (X * (W - W_star).transpose) +
          μ * frobSqRect (W - W_star) +
          2 * frobInner (W - W_star).transpose E := by
    let Δ : Rect dOut dIn := W - W_star
    have h1 : X * W.transpose - Y = R + X * Δ.transpose := by
      have hW : W = W_star + Δ := by unfold Δ; abel
      rw [hW, Matrix.transpose_add, Matrix.mul_add]
      unfold R
      abel
    have h2 : W - W_atg = D + Δ := by unfold D Δ; abel
    have hcross : frobInner R (X * Δ.transpose) + μ * frobInner D Δ =
        frobInner Δ.transpose E := by
      rw [hE_eq, frobInner_add_right, frobInner_smul_right,
        frobInner_symm R (X * Δ.transpose), frobInner_mul_left X Δ.transpose R,
        ← frobInner_transpose D Δ, frobInner_symm D.transpose Δ.transpose]
    unfold proxRidgeObj
    rw [h1, h2, frobSqRect_add R (X * Δ.transpose), frobSqRect_add D Δ]
    dsimp only [R, D, Δ] at hcross ⊢
    linarith
  have hsq : M * (W_star - W_atg).transpose = rhs →
      ∀ W : Rect dOut dIn,
        proxRidgeObj X Y W_atg μ W =
          proxRidgeObj X Y W_atg μ W_star +
            frobSqRect (X * (W - W_star).transpose) +
            μ * frobSqRect (W - W_star) := by
    intro hne W
    have hE0 : E = 0 := sub_eq_zero.mpr hne
    rw [hexpand W, hE0]
    have hf0 : frobInner (W - W_star).transpose (0 : Rect dIn dOut) = 0 := by
      simp [frobInner]
    rw [hf0]
    ring
  have hiff : (∀ W : Rect dOut dIn,
      proxRidgeObj X Y W_atg μ W_star ≤ proxRidgeObj X Y W_atg μ W) ↔
      M * (W_star - W_atg).transpose = rhs := by
    constructor
    · intro hmin
      by_contra hne
      have hE_ne : E ≠ 0 := fun h0 => hne (sub_eq_zero.mp h0)
      have hB_pos : 0 < frobSqRect E :=
        lt_of_le_of_ne (frobSqRect_nonneg E) (Ne.symm fun h0 =>
          hE_ne ((frobSqRect_eq_zero_iff E).mp h0))
      let A : ℝ := frobSqRect (X * E) + μ * frobSqRect E.transpose
      have hA_nn : 0 ≤ A := add_nonneg (frobSqRect_nonneg _)
        (mul_nonneg hμ.le (frobSqRect_nonneg _))
      let t : ℝ := -(frobSqRect E) / (A + 1)
      let W : Rect dOut dIn := W_star + t • E.transpose
      have hW_diff : W - W_star = t • E.transpose := by unfold W; abel
      have hWt_diff : (W - W_star).transpose = t • E := by
        rw [hW_diff, Matrix.transpose_smul, Matrix.transpose_transpose]
      have hval := hexpand W
      rw [hWt_diff, hW_diff, Matrix.mul_smul, frobSqRect_smul, frobSqRect_smul,
        frobInner_smul_left] at hval
      have hle : proxRidgeObj X Y W_atg μ W_star ≤ proxRidgeObj X Y W_atg μ W := hmin W
      have hquad_nn : 0 ≤ t ^ 2 * A + 2 * t * frobSqRect E := by
        unfold A
        change 0 ≤ t ^ 2 * (frobSqRect (X * E) + μ * frobSqRect E.transpose) +
          2 * t * frobInner E E
        linarith
      have hden_pos : 0 < A + 1 := by linarith
      have hcalc : t ^ 2 * A + 2 * t * frobSqRect E =
          -(frobSqRect E) ^ 2 * (A + 2) / (A + 1) ^ 2 := by
        unfold t
        field_simp
        ring
      have hneg : -(frobSqRect E) ^ 2 * (A + 2) / (A + 1) ^ 2 < 0 := by
        apply div_neg_of_neg_of_pos _ (sq_pos_of_pos hden_pos)
        nlinarith [sq_pos_of_pos hB_pos]
      linarith
    · intro hne W
      rw [hsq hne W]
      have h1 : 0 ≤ frobSqRect (X * (W - W_star).transpose) := frobSqRect_nonneg _
      have h2 : 0 ≤ μ * frobSqRect (W - W_star) := mul_nonneg hμ.le (frobSqRect_nonneg _)
      linarith
  have huniq : M * (W_star - W_atg).transpose = rhs →
      ∀ W : Rect dOut dIn,
        proxRidgeObj X Y W_atg μ W = proxRidgeObj X Y W_atg μ W_star → W = W_star := by
    intro hne W heq
    have hs := hsq hne W
    have h1 : 0 ≤ frobSqRect (X * (W - W_star).transpose) := frobSqRect_nonneg _
    have h2 : 0 ≤ frobSqRect (W - W_star) := frobSqRect_nonneg _
    have hμ0 : μ * frobSqRect (W - W_star) = 0 := by nlinarith
    have hf0 : frobSqRect (W - W_star) = 0 := by nlinarith
    exact sub_eq_zero.mp ((frobSqRect_eq_zero_iff (W - W_star)).mp hf0)
  exact ⟨hsq, hiff, huniq⟩

/-- Monotonicity and displacement certificate for proximal layerwise output ridge (`μ > 0`):
any normal-equation solution `W_star` satisfies:
1. Exact objective drop identity `‖X W_atgᵀ - Y‖_F² = ‖X W_starᵀ - Y‖_F² + ‖X(W_star - W_atg)ᵀ‖_F² + 2 μ ‖W_star - W_atg‖_F²`.
2. Proximal objective decrease `‖X W_starᵀ - Y‖_F² + μ ‖W_star - W_atg‖_F² ≤ ‖X W_atgᵀ - Y‖_F²`.
3. Monotone squared Frobenius residual decrease `‖X W_starᵀ - Y‖_F² ≤ ‖X W_atgᵀ - Y‖_F²`, strict whenever `W_star ≠ W_atg`.
4. Exact reflected-point identity `‖X W_atgᵀ - Y‖_F² = ‖X (W_star + (W_star - W_atg))ᵀ - Y‖_F² + 4 μ ‖W_star - W_atg‖_F²`
   and sharp parameter displacement bound `‖W_star - W_atg‖_F² ≤ ‖X W_atgᵀ - Y‖_F² / (4 μ)`
   (tightness witnessed for every `μ > 0` by `proximal_ridge_displacement_sharp_witness`),
   together with the weaker corollaries `≤ ‖X W_atgᵀ - Y‖_F² / (2 μ)` and
   `≤ ‖X W_atgᵀ - Y‖_F² / μ`. -/
theorem proximal_ridge_monotone_cert {N dIn dOut : ℕ}
    (X : Rect N dIn) (Y : Rect N dOut) (W_atg W_star : Rect dOut dIn)
    {μ : ℝ} (hμ : 0 < μ)
    (hne : (X.transpose * X + μ • (1 : Rect dIn dIn)) * (W_star - W_atg).transpose =
      X.transpose * (Y - X * W_atg.transpose)) :
    frobSqRect (X * W_atg.transpose - Y) =
      frobSqRect (X * W_star.transpose - Y) +
        frobSqRect (X * (W_star - W_atg).transpose) +
        2 * μ * frobSqRect (W_star - W_atg) ∧
    frobSqRect (X * W_star.transpose - Y) + μ * frobSqRect (W_star - W_atg) ≤
      frobSqRect (X * W_atg.transpose - Y) ∧
    frobSqRect (X * W_star.transpose - Y) ≤ frobSqRect (X * W_atg.transpose - Y) ∧
    (W_star ≠ W_atg →
      frobSqRect (X * W_star.transpose - Y) < frobSqRect (X * W_atg.transpose - Y)) ∧
    frobSqRect (X * W_atg.transpose - Y) =
      frobSqRect (X * (W_star + (W_star - W_atg)).transpose - Y) +
        4 * μ * frobSqRect (W_star - W_atg) ∧
    frobSqRect (W_star - W_atg) ≤ frobSqRect (X * W_atg.transpose - Y) / (4 * μ) ∧
    frobSqRect (W_star - W_atg) ≤ frobSqRect (X * W_atg.transpose - Y) / (2 * μ) ∧
    frobSqRect (W_star - W_atg) ≤ frobSqRect (X * W_atg.transpose - Y) / μ := by
  have hsq := (proximal_ridge_normal_eq X Y W_atg W_star hμ).1 hne W_atg
  have h0 : frobSqRect (W_atg - W_atg) = 0 := by rw [sub_self]; exact (frobSqRect_eq_zero_iff 0).mpr rfl
  have hsym1 : frobSqRect (W_atg - W_star) = frobSqRect (W_star - W_atg) := by
    have : W_atg - W_star = (-1 : ℝ) • (W_star - W_atg) := by ext i j; simp
    rw [this, frobSqRect_smul]
    norm_num
  have hsym2 : frobSqRect (X * (W_atg - W_star).transpose) =
      frobSqRect (X * (W_star - W_atg).transpose) := by
    have : X * (W_atg - W_star).transpose = (-1 : ℝ) • (X * (W_star - W_atg).transpose) := by
      rw [← Matrix.mul_smul, ← Matrix.transpose_smul]
      congr 2
      ext i j
      simp
    rw [this, frobSqRect_smul]
    norm_num
  unfold proxRidgeObj at hsq
  rw [h0, mul_zero, add_zero, hsym1, hsym2] at hsq
  have hid : frobSqRect (X * W_atg.transpose - Y) =
      frobSqRect (X * W_star.transpose - Y) +
        frobSqRect (X * (W_star - W_atg).transpose) +
        2 * μ * frobSqRect (W_star - W_atg) := by linarith
  have hres_nn : 0 ≤ frobSqRect (X * W_star.transpose - Y) := frobSqRect_nonneg _
  have hstep_nn : 0 ≤ frobSqRect (X * (W_star - W_atg).transpose) := frobSqRect_nonneg _
  have hdisp_nn : 0 ≤ frobSqRect (W_star - W_atg) := frobSqRect_nonneg _
  have hprox_le : frobSqRect (X * W_star.transpose - Y) + μ * frobSqRect (W_star - W_atg) ≤
      frobSqRect (X * W_atg.transpose - Y) := by nlinarith
  have hmse_le : frobSqRect (X * W_star.transpose - Y) ≤
      frobSqRect (X * W_atg.transpose - Y) := by nlinarith
  have hstrict : W_star ≠ W_atg →
      frobSqRect (X * W_star.transpose - Y) < frobSqRect (X * W_atg.transpose - Y) := by
    intro hne_w
    have hpos : 0 < frobSqRect (W_star - W_atg) :=
      lt_of_le_of_ne hdisp_nn (Ne.symm fun h =>
        hne_w (sub_eq_zero.mp ((frobSqRect_eq_zero_iff _).mp h)))
    nlinarith
  let W_refl : Rect dOut dIn := W_star + (W_star - W_atg)
  have hrefl_sq := (proximal_ridge_normal_eq X Y W_atg W_star hμ).1 hne W_refl
  have hrefl_diff1 : W_refl - W_atg = (2 : ℝ) • (W_star - W_atg) := by
    ext i j
    simp only [W_refl, Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
    ring
  have hrefl_diff2 : W_refl - W_star = W_star - W_atg := by
    unfold W_refl
    abel
  unfold proxRidgeObj at hrefl_sq
  rw [hrefl_diff1, hrefl_diff2, frobSqRect_smul] at hrefl_sq
  have hrefl_id : frobSqRect (X * W_atg.transpose - Y) =
      frobSqRect (X * (W_star + (W_star - W_atg)).transpose - Y) +
        4 * μ * frobSqRect (W_star - W_atg) := by
    change frobSqRect (X * W_atg.transpose - Y) =
      frobSqRect (X * W_refl.transpose - Y) + 4 * μ * frobSqRect (W_star - W_atg)
    linarith
  have hdisp4 : frobSqRect (W_star - W_atg) ≤
      frobSqRect (X * W_atg.transpose - Y) / (4 * μ) := by
    have hrefl_nn : 0 ≤ frobSqRect (X * (W_star + (W_star - W_atg)).transpose - Y) :=
      frobSqRect_nonneg _
    rw [le_div_iff₀ (by linarith)]
    nlinarith
  have hdisp2 : frobSqRect (W_star - W_atg) ≤
      frobSqRect (X * W_atg.transpose - Y) / (2 * μ) := by
    rw [le_div_iff₀ (by linarith)]
    nlinarith
  have hdisp1 : frobSqRect (W_star - W_atg) ≤
      frobSqRect (X * W_atg.transpose - Y) / μ := by
    rw [le_div_iff₀ hμ]
    nlinarith
  exact ⟨hid, hprox_le, hmse_le, hstrict, hrefl_id, hdisp4, hdisp2, hdisp1⟩

/-- Exact sharpness witness for the `1 / (4 * μ)` parameter displacement bound in
`proximal_ridge_monotone_cert`: for every `μ > 0`, the `1 × 1` instance `X = [√μ]`,
`Y = [2 √μ]`, `W_atg = 0`, `W_star = 1` satisfies the proximal ridge normal equations,
has strictly positive initial residual `‖X W_atgᵀ - Y‖_F² = 4 μ > 0`, and attains exact
equality `‖W_star - W_atg‖_F² = ‖X W_atgᵀ - Y‖_F² / (4 μ) = 1`. -/
theorem proximal_ridge_displacement_sharp_witness {μ : ℝ} (hμ : 0 < μ) :
    let X : Rect 1 1 := Matrix.of fun _ _ => Real.sqrt μ
    let Y : Rect 1 1 := Matrix.of fun _ _ => 2 * Real.sqrt μ
    let W_atg : Rect 1 1 := 0
    let W_star : Rect 1 1 := 1
    (X.transpose * X + μ • (1 : Rect 1 1)) * (W_star - W_atg).transpose =
      X.transpose * (Y - X * W_atg.transpose) ∧
    0 < frobSqRect (X * W_atg.transpose - Y) ∧
    frobSqRect (W_star - W_atg) = frobSqRect (X * W_atg.transpose - Y) / (4 * μ) := by
  intro X Y W_atg W_star
  have hsq : Real.sqrt μ * Real.sqrt μ = μ := Real.mul_self_sqrt hμ.le
  have hne : (X.transpose * X + μ • (1 : Rect 1 1)) * (W_star - W_atg).transpose =
      X.transpose * (Y - X * W_atg.transpose) := by
    ext i j
    fin_cases i; fin_cases j
    simp [X, Y, W_atg, W_star, Matrix.mul_apply]
    nlinarith [hsq]
  have hres : frobSqRect (X * W_atg.transpose - Y) = 4 * μ := by
    unfold frobSqRect frobInner
    simp only [X, Y, W_atg, Matrix.mul_apply, Matrix.sub_apply, Matrix.transpose_apply,
      Matrix.of_apply, Matrix.zero_apply, Finset.univ_unique, Fin.default_eq_zero,
      Finset.sum_singleton, mul_zero, zero_sub]
    nlinarith [hsq]
  have hdisp : frobSqRect (W_star - W_atg) = 1 := by
    unfold frobSqRect frobInner
    simp [W_star, W_atg]
  refine ⟨hne, by rw [hres]; linarith, ?_⟩
  rw [hres, hdisp]
  have h4μ : (4 * μ : ℝ) ≠ 0 := by linarith
  field_simp

/-! ## 2. Exact `d_S × d_T` LM-Head Feature-Lift Ridge -/

/-- Exact algebraic collapse of `V × d_S` LM-head feature-lift ridge into `d_S × d_T`:
1. Lifting via `W_H_S = W_H_T * Bᵀ` (`B : Rect dS dT`) satisfies
   `X (W_H_S)ᵀ = (X B) (W_H_T)ᵀ` identically (and the column-lift transpose form
   `X (W_H_T * B_col)ᵀ = (X B_colᵀ) (W_H_T)ᵀ` for `B_col : Rect dT dS`).
2. One-way forward reduction: any solution `B : Rect dS dT` to the `d_S × d_T` proximal
   feature-lift normal equations `(Xᵀ X + μ I)(B - B0) = Xᵀ (H_T - X B0)` induces
   `W_H_S = W_H_T * Bᵀ` satisfying the full `V × d_S` vocabulary proximal logit-ridge
   normal equations relative to `W_H_0 = W_H_T * B0ᵀ` and teacher logits
   `Z_T = H_T * (W_H_T)ᵀ` (hence globally minimizing the full `V`-vocabulary logit proximal
   ridge objective when `μ > 0`; the converse does not hold in general when `W_H_T` is
   rank-deficient). -/
theorem lm_head_feature_lift_exact {N V dS dT : ℕ}
    (X : Rect N dS) (H_T : Rect N dT) (W_H_T : Rect V dT)
    (B B0 : Rect dS dT) (B_col : Rect dT dS) (μ : ℝ) :
    let W_H_S : Rect V dS := W_H_T * B.transpose
    let W_H_0 : Rect V dS := W_H_T * B0.transpose
    let Z_T : Rect N V := H_T * W_H_T.transpose
    X * W_H_S.transpose = (X * B) * W_H_T.transpose ∧
    X * (W_H_T * B_col).transpose = (X * B_col.transpose) * W_H_T.transpose ∧
    ((X.transpose * X + μ • (1 : Rect dS dS)) * (B - B0) = X.transpose * (H_T - X * B0) →
      (X.transpose * X + μ • (1 : Rect dS dS)) * (W_H_S - W_H_0).transpose =
        X.transpose * (Z_T - X * W_H_0.transpose) ∧
      (0 < μ → ∀ W : Rect V dS,
        proxRidgeObj X Z_T W_H_0 μ W_H_S ≤ proxRidgeObj X Z_T W_H_0 μ W)) := by
  intro W_H_S W_H_0 Z_T
  have h1 : X * W_H_S.transpose = (X * B) * W_H_T.transpose := by
    unfold W_H_S
    rw [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
  have h2 : X * (W_H_T * B_col).transpose = (X * B_col.transpose) * W_H_T.transpose := by
    rw [Matrix.transpose_mul, Matrix.mul_assoc]
  refine ⟨h1, h2, fun hne => ?_⟩
  have hW_diff : (W_H_S - W_H_0).transpose = (B - B0) * W_H_T.transpose := by
    unfold W_H_S W_H_0
    rw [← Matrix.mul_sub, Matrix.transpose_mul, Matrix.transpose_sub,
      Matrix.transpose_transpose, Matrix.transpose_transpose]
  have hZ_diff : Z_T - X * W_H_0.transpose = (H_T - X * B0) * W_H_T.transpose := by
    unfold Z_T W_H_0
    rw [Matrix.transpose_mul, Matrix.transpose_transpose, ← Matrix.mul_assoc, ← Matrix.sub_mul]
  have hfull : (X.transpose * X + μ • (1 : Rect dS dS)) * (W_H_S - W_H_0).transpose =
      X.transpose * (Z_T - X * W_H_0.transpose) := by
    rw [hW_diff, hZ_diff, ← Matrix.mul_assoc, hne, Matrix.mul_assoc]
  exact ⟨hfull, fun hμ => (proximal_ridge_normal_eq X Z_T W_H_0 W_H_S hμ).2.1.mpr hfull⟩

/-- Exact full-vocabulary squared Frobenius logit-error bound from `d_S × d_T` LM-head
feature lifting:
1. For any lift `B : Rect dS dT`, the full-vocabulary squared Frobenius logit error
   satisfies `‖X (W_H_T Bᵀ)ᵀ - H_T (W_H_T)ᵀ‖_F² ≤ ‖W_H_T‖_op² · ‖X B - H_T‖_F²`.
2. When `B` solves the `d_S × d_T` proximal feature-lift ridge with prior `B0` (`μ > 0`),
   the upper bound improves monotonically over the prior lift `B0`:
   `‖X (W_H_T Bᵀ)ᵀ - H_T (W_H_T)ᵀ‖_F² ≤ ‖W_H_T‖_op² · ‖X B0 - H_T‖_F²`.
Note: `frobSqRect` is the unnormalized sum of squared entries; dividing both sides by
`N > 0` yields per-sample mean squared Euclidean error, whereas per-entry MSE across `V`
logits versus `d_T` features carries an additional `d_T / V` dimension ratio when
`V ≠ d_T`. -/
theorem lm_head_feature_lift_logit_mse_bound {N V dS dT : ℕ}
    (X : Rect N dS) (H_T : Rect N dT) (W_H_T : Rect V dT) (B B0 : Rect dS dT) :
    let W_H_S : Rect V dS := W_H_T * B.transpose
    frobSqRect (X * W_H_S.transpose - H_T * W_H_T.transpose) ≤
      opNormRect W_H_T ^ 2 * frobSqRect (X * B - H_T) ∧
    ∀ {μ : ℝ}, 0 < μ →
      (X.transpose * X + μ • (1 : Rect dS dS)) * (B - B0) = X.transpose * (H_T - X * B0) →
      frobSqRect (X * W_H_S.transpose - H_T * W_H_T.transpose) ≤
        opNormRect W_H_T ^ 2 * frobSqRect (X * B0 - H_T) := by
  intro W_H_S
  have hmain : frobSqRect (X * W_H_S.transpose - H_T * W_H_T.transpose) ≤
      opNormRect W_H_T ^ 2 * frobSqRect (X * B - H_T) := by
    have hdiff : X * W_H_S.transpose - H_T * W_H_T.transpose =
        (X * B - H_T) * W_H_T.transpose := by
      unfold W_H_S
      rw [Matrix.transpose_mul, Matrix.transpose_transpose, ← Matrix.mul_assoc, ← Matrix.sub_mul]
    rw [hdiff, ← frobSqRect_transpose ((X * B - H_T) * W_H_T.transpose),
      Matrix.transpose_mul, Matrix.transpose_transpose]
    exact (frobSqRect_mul_le_opNorm_sq W_H_T (X * B - H_T).transpose).trans_eq
      (by rw [frobSqRect_transpose])
  refine ⟨hmain, fun {μ} hμ hne => ?_⟩
  have hne_t : (X.transpose * X + μ • (1 : Rect dS dS)) * (B.transpose - B0.transpose).transpose =
      X.transpose * (H_T - X * B0.transpose.transpose) := by
    simpa [Matrix.transpose_sub, Matrix.transpose_transpose] using hne
  have hmono := (proximal_ridge_monotone_cert X H_T B0.transpose B.transpose hμ hne_t).2.2.1
  simp only [Matrix.transpose_transpose] at hmono
  exact hmain.trans (mul_le_mul_of_nonneg_left hmono (sq_nonneg _))

/-! ## 3. Convex 1-D Forward-KL Logit Temperature Calibration -/

/-- Temperature-scaled and bias-shifted logits `v ↦ β * z v + b v`. -/
def scaledLogits {V : ℕ} (z b : Fin V → ℝ) (β : ℝ) : Fin V → ℝ :=
  fun v => β * z v + b v

/-- Softmax expectation `E_{softmax(z)}[x] = ∑ v, softmaxVec z v * x v`. -/
def softmaxMean {V : ℕ} (z x : Fin V → ℝ) : ℝ :=
  ∑ v : Fin V, softmaxVec z v * x v

/-- Softmax variance `Var_{softmax(z)}(x) = ∑ v, softmaxVec z v * (x v - E[x])²`. -/
def softmaxVar {V : ℕ} (z x : Fin V → ℝ) : ℝ :=
  ∑ v : Fin V, softmaxVec z v * (x v - softmaxMean z x) ^ 2

private theorem klSoftmax_eq_lse_sub_linear {V : ℕ} (hV : 0 < V) (zT zS : Fin V → ℝ) :
    klSoftmax zT zS =
      Real.log (∑ v : Fin V, Real.exp (zS v)) - (∑ v : Fin V, softmaxVec zT v * zS v) +
        (∑ v : Fin V, softmaxVec zT v * Real.log (softmaxVec zT v)) := by
  have hZS : 0 < ∑ v : Fin V, Real.exp (zS v) := sum_exp_pos hV zS
  have hsum_p : ∑ v : Fin V, softmaxVec zT v = 1 := sum_softmaxVec_eq_one hV zT
  have hterm (v : Fin V) :
      softmaxVec zT v * Real.log (softmaxVec zT v / softmaxVec zS v) =
        softmaxVec zT v * Real.log (softmaxVec zT v) +
          softmaxVec zT v * Real.log (∑ u : Fin V, Real.exp (zS u)) -
          softmaxVec zT v * zS v := by
    have hp : 0 < softmaxVec zT v := softmaxVec_pos hV zT v
    have hq : 0 < softmaxVec zS v := softmaxVec_pos hV zS v
    rw [Real.log_div hp.ne' hq.ne']
    have hlogq : Real.log (softmaxVec zS v) =
        zS v - Real.log (∑ u : Fin V, Real.exp (zS u)) := by
      unfold softmaxVec
      rw [Real.log_div (Real.exp_pos _).ne' hZS.ne', Real.log_exp]
    rw [hlogq]
    ring
  unfold klSoftmax
  simp_rw [hterm, sum_sub_distrib, sum_add_distrib, ← sum_mul, hsum_p, one_mul]
  ring

/-- Exact uniform-prediction forward KL identity (`0 < V`): evaluating `klSoftmax zT 0`
yields `log V + ∑ p_T log p_T = log V - H(softmax zT)`. -/
theorem klSoftmax_uniform_eq {V : ℕ} (hV : 0 < V) (zT : Fin V → ℝ) :
    klSoftmax zT (fun _ => 0) =
      Real.log (V : ℝ) + ∑ v : Fin V, softmaxVec zT v * Real.log (softmaxVec zT v) := by
  rw [klSoftmax_eq_lse_sub_linear hV zT (fun _ => 0)]
  simp

/-- Exact 1-D convexity and stationarity of forward KL logit temperature calibration (`0 < V`):
for `f β = klSoftmax zT (β z + b)`, proves:
1. First derivative `f' β = E_{q_β}[z] - E_{p_T}[z]`.
2. Second derivative `f'' β = Var_{q_β}(z) ≥ 0`.
3. Monotonicity of `f'` and global convexity `ConvexOn ℝ Set.univ f`.
4. Exact tangent lower bound `f β0 + f' β0 * (β - β0) ≤ f β`.
5. Exact equivalence between stationarity `E_{q_{β*}}[z] = E_{p_T}[z]` and global minimality
   `∀ β, f β* ≤ f β`. -/
theorem forward_kl_temp_convex {V : ℕ} (hV : 0 < V) (zT z b : Fin V → ℝ) :
    let f : ℝ → ℝ := fun β => klSoftmax zT (scaledLogits z b β)
    let f' : ℝ → ℝ := fun β => softmaxMean (scaledLogits z b β) z - softmaxMean zT z
    let f'' : ℝ → ℝ := fun β => softmaxVar (scaledLogits z b β) z
    (∀ β, HasDerivAt f (f' β) β) ∧
    (∀ β, HasDerivAt f' (f'' β) β) ∧
    (∀ β, 0 ≤ f'' β) ∧
    Monotone f' ∧
    ConvexOn ℝ Set.univ f ∧
    (∀ β0 β, f β0 + f' β0 * (β - β0) ≤ f β) ∧
    (∀ β_star, softmaxMean (scaledLogits z b β_star) z = softmaxMean zT z ↔
      ∀ β, f β_star ≤ f β) := by
  intro f f' f''
  let Z : ℝ → ℝ := fun β => ∑ v : Fin V, Real.exp (β * z v + b v)
  let N1 : ℝ → ℝ := fun β => ∑ v : Fin V, z v * Real.exp (β * z v + b v)
  let N2 : ℝ → ℝ := fun β => ∑ v : Fin V, z v ^ 2 * Real.exp (β * z v + b v)
  have hZ_pos (β : ℝ) : 0 < Z β := sum_exp_pos hV (scaledLogits z b β)
  have hZ_deriv (β : ℝ) : HasDerivAt Z (N1 β) β := by
    have hterm : ∀ v ∈ (univ : Finset (Fin V)),
        HasDerivAt (fun s : ℝ => Real.exp (s * z v + b v))
          (z v * Real.exp (β * z v + b v)) β := by
      intro v _
      have hlin : HasDerivAt (fun s : ℝ => s * z v + b v) (1 * z v) β :=
        ((hasDerivAt_id β).mul_const (z v)).add_const (b v)
      have hexp := hlin.exp
      have heq : Real.exp (β * z v + b v) * (1 * z v) = z v * Real.exp (β * z v + b v) := by
        ring
      rwa [heq] at hexp
    exact HasDerivAt.fun_sum hterm
  have hN1_deriv (β : ℝ) : HasDerivAt N1 (N2 β) β := by
    have hterm : ∀ v ∈ (univ : Finset (Fin V)),
        HasDerivAt (fun s : ℝ => z v * Real.exp (s * z v + b v))
          (z v ^ 2 * Real.exp (β * z v + b v)) β := by
      intro v _
      have hlin : HasDerivAt (fun s : ℝ => s * z v + b v) (1 * z v) β :=
        ((hasDerivAt_id β).mul_const (z v)).add_const (b v)
      have hexp := hlin.exp.const_mul (z v)
      have heq : z v * (Real.exp (β * z v + b v) * (1 * z v)) =
          z v ^ 2 * Real.exp (β * z v + b v) := by ring
      rwa [heq] at hexp
    exact HasDerivAt.fun_sum hterm
  have hmean_eq (β : ℝ) : softmaxMean (scaledLogits z b β) z = N1 β / Z β := by
    unfold softmaxMean softmaxVec scaledLogits N1 Z
    rw [sum_div]
    refine sum_congr rfl fun v _ => ?_
    ring
  have hf_eq (β : ℝ) :
      f β = Real.log (Z β) - β * softmaxMean zT z - softmaxMean zT b +
        (∑ v : Fin V, softmaxVec zT v * Real.log (softmaxVec zT v)) := by
    unfold f
    rw [klSoftmax_eq_lse_sub_linear hV zT (scaledLogits z b β)]
    have hlin : ∑ v : Fin V, softmaxVec zT v * scaledLogits z b β v =
        β * softmaxMean zT z + softmaxMean zT b := by
      unfold scaledLogits softmaxMean
      have h1 : ∀ v : Fin V, softmaxVec zT v * (β * z v + b v) =
          β * (softmaxVec zT v * z v) + softmaxVec zT v * b v := fun v => by ring
      simp_rw [h1, sum_add_distrib, ← mul_sum]
    rw [hlin]
    unfold Z scaledLogits
    ring
  have hf_deriv (β : ℝ) : HasDerivAt f (f' β) β := by
    have hlog := (Real.hasDerivAt_log (hZ_pos β).ne').comp β (hZ_deriv β)
    have hlin := (hasDerivAt_id β).mul_const (softmaxMean zT z)
    have hcomb := ((hlog.sub hlin).sub_const (softmaxMean zT b)).add_const
      (∑ v : Fin V, softmaxVec zT v * Real.log (softmaxVec zT v))
    have hval : (Z β)⁻¹ * N1 β - 1 * softmaxMean zT z = f' β := by
      unfold f'
      rw [hmean_eq β]
      ring
    rw [hval] at hcomb
    exact hcomb.congr_of_eventuallyEq (Filter.Eventually.of_forall fun s => by
      dsimp only [Function.comp_apply, Pi.sub_apply, id_eq]
      exact hf_eq s)
  have hvar_eq (β : ℝ) :
      f'' β = (N2 β * Z β - N1 β * N1 β) / Z β ^ 2 := by
    have hZ0 : Z β ≠ 0 := (hZ_pos β).ne'
    have hsum1 : ∑ v : Fin V, softmaxVec (scaledLogits z b β) v = 1 :=
      sum_softmaxVec_eq_one hV _
    let μ := softmaxMean (scaledLogits z b β) z
    have hμ : μ = N1 β / Z β := hmean_eq β
    have hexp : ∀ v : Fin V, softmaxVec (scaledLogits z b β) v * (z v - μ) ^ 2 =
        softmaxVec (scaledLogits z b β) v * z v ^ 2 -
          2 * μ * (softmaxVec (scaledLogits z b β) v * z v) +
          μ ^ 2 * softmaxVec (scaledLogits z b β) v := fun v => by ring
    have h2 : ∑ v : Fin V, softmaxVec (scaledLogits z b β) v * z v ^ 2 = N2 β / Z β := by
      unfold softmaxVec scaledLogits N2 Z
      rw [sum_div]
      refine sum_congr rfl fun v _ => ?_
      ring
    unfold f'' softmaxVar
    change (∑ v : Fin V, softmaxVec (scaledLogits z b β) v * (z v - μ) ^ 2) = _
    simp_rw [hexp, sum_add_distrib, sum_sub_distrib, ← mul_sum]
    rw [hsum1, h2]
    change N2 β / Z β - 2 * μ * μ + μ ^ 2 * 1 = _
    rw [hμ]
    field_simp
    ring
  have hf'_deriv (β : ℝ) : HasDerivAt f' (f'' β) β := by
    have hdiv := (hN1_deriv β).div (hZ_deriv β) (hZ_pos β).ne'
    have hsub := hdiv.sub_const (softmaxMean zT z)
    rw [← hvar_eq β] at hsub
    exact hsub.congr_of_eventuallyEq (Filter.Eventually.of_forall fun s => by
      dsimp only [Pi.div_apply, f']
      rw [hmean_eq s])
  have hf''_nn (β : ℝ) : 0 ≤ f'' β := by
    unfold f'' softmaxVar
    exact sum_nonneg fun v _ => mul_nonneg (softmaxVec_pos hV _ v).le (sq_nonneg _)
  have hmono : Monotone f' := monotone_of_hasDerivAt_nonneg hf'_deriv hf''_nn
  have hconv : ConvexOn ℝ Set.univ f := convexOn_univ_of_monotone_hasDerivAt hf_deriv hmono
  have htan : ∀ β0 β, f β0 + f' β0 * (β - β0) ≤ f β :=
    tangent_le_of_monotone_hasDerivAt hf_deriv hmono
  have hstat (β_star : ℝ) :
      softmaxMean (scaledLogits z b β_star) z = softmaxMean zT z ↔ ∀ β, f β_star ≤ f β := by
    constructor
    · intro hEq β
      have h0 : f' β_star = 0 := sub_eq_zero.mpr hEq
      have ht := htan β_star β
      rw [h0, zero_mul, add_zero] at ht
      exact ht
    · intro hmin
      have hloc : IsLocalMin f β_star :=
        Filter.Eventually.of_forall hmin
      have h0 : f' β_star = 0 := hloc.hasDerivAt_eq_zero (hf_deriv β_star)
      exact sub_eq_zero.mp h0
  exact ⟨hf_deriv, hf'_deriv, hf''_nn, hmono, hconv, htan, hstat⟩

/-- Batch 1-D forward-KL temperature calibration convexity and baseline/prior dominance
(`0 < V`, nonnegative batch weights `w t ≥ 0`): on the evaluated calibration batch `S`,
letting `F β = ∑ t ∈ S, w t * klSoftmax (zT t) (β * z t + b t)`:
1. `F` is convex on `ℝ` (`ConvexOn ℝ Set.univ F`).
2. Batch stationarity `∑ t ∈ S, w t * E_{q_{t,β*}}[z t] = ∑ t ∈ S, w t * E_{p_t}[z t]` is
   equivalent to global optimality `∀ β, F β* ≤ F β`.
3. Any stationary / optimal `β*` satisfies `F β* ≤ min (F 1) (F 0)` — never worse on
   calibration KL than either the uncalibrated student `softmax(z + b)` (`β = 1`) or the
   pure prior `softmax(b)` (`β = 0`; uniform `log V - H(p_T)` when `b = 0`). -/
theorem forward_kl_temp_beats_baseline_and_prior {ι : Type*} {V : ℕ} (hV : 0 < V)
    (S : Finset ι) (w : ι → ℝ) (hw : ∀ t ∈ S, 0 ≤ w t)
    (zT z b : ι → Fin V → ℝ) :
    let F : ℝ → ℝ := fun β => ∑ t ∈ S, w t * klSoftmax (zT t) (scaledLogits (z t) (b t) β)
    let F' : ℝ → ℝ := fun β =>
      ∑ t ∈ S, w t * (softmaxMean (scaledLogits (z t) (b t) β) (z t) - softmaxMean (zT t) (z t))
    (∀ β, HasDerivAt F (F' β) β) ∧
    ConvexOn ℝ Set.univ F ∧
    (∀ β_star,
      ((∑ t ∈ S, w t * softmaxMean (scaledLogits (z t) (b t) β_star) (z t)) =
        ∑ t ∈ S, w t * softmaxMean (zT t) (z t)) ↔
      ∀ β, F β_star ≤ F β) ∧
    (∀ β_star,
      ((∑ t ∈ S, w t * softmaxMean (scaledLogits (z t) (b t) β_star) (z t)) =
        ∑ t ∈ S, w t * softmaxMean (zT t) (z t)) →
      F β_star ≤ min (F 1) (F 0) ∧ F β_star ≤ F 1 ∧ F β_star ≤ F 0) := by
  intro F F'
  have hF_deriv (β : ℝ) : HasDerivAt F (F' β) β := by
    refine HasDerivAt.fun_sum fun t _ => ?_
    exact ((forward_kl_temp_convex hV (zT t) (z t) (b t)).1 β).const_mul (w t)
  have hF'_mono : Monotone F' := by
    intro β1 β2 hle
    refine sum_le_sum fun t ht => ?_
    exact mul_le_mul_of_nonneg_left
      ((forward_kl_temp_convex hV (zT t) (z t) (b t)).2.2.2.1 hle) (hw t ht)
  have hconv : ConvexOn ℝ Set.univ F :=
    convexOn_univ_of_monotone_hasDerivAt hF_deriv hF'_mono
  have htan := tangent_le_of_monotone_hasDerivAt hF_deriv hF'_mono
  have hF'_eq (β : ℝ) :
      F' β = (∑ t ∈ S, w t * softmaxMean (scaledLogits (z t) (b t) β) (z t)) -
        ∑ t ∈ S, w t * softmaxMean (zT t) (z t) := by
    unfold F'
    simp_rw [mul_sub, sum_sub_distrib]
  have hstat (β_star : ℝ) :
      ((∑ t ∈ S, w t * softmaxMean (scaledLogits (z t) (b t) β_star) (z t)) =
        ∑ t ∈ S, w t * softmaxMean (zT t) (z t)) ↔
      ∀ β, F β_star ≤ F β := by
    constructor
    · intro hEq β
      have h0 : F' β_star = 0 := by rw [hF'_eq, hEq, sub_self]
      have ht := htan β_star β
      rw [h0, zero_mul, add_zero] at ht
      exact ht
    · intro hmin
      have hloc : IsLocalMin F β_star := Filter.Eventually.of_forall hmin
      have h0 : F' β_star = 0 := hloc.hasDerivAt_eq_zero (hF_deriv β_star)
      rw [hF'_eq] at h0
      exact sub_eq_zero.mp h0
  refine ⟨hF_deriv, hconv, hstat, fun β_star hEq => ?_⟩
  have hmin := (hstat β_star).mp hEq
  exact ⟨le_min (hmin 1) (hmin 0), hmin 1, hmin 0⟩

/-! ## 4. Trace-Equalized Layer Covariance -/

/-- Trace-equalized multi-stage covariance `(1 / M) ∑_m (tr S_m)⁻¹ S_m`: normalizes each
stage matrix by its trace before uniform averaging so that positive per-stage scalar
rescalings leave the aggregate unchanged and every stage with positive trace contributes
equal trace `1 / M` (trace equalization removes raw norm imbalance across stages, though
it does not by itself guarantee nonzero variance retention for every individual stage in a
truncated global eigenspace). -/
def balancedSigma {M d : ℕ} (S : Fin M → Rect d d) : Rect d d :=
  (M : ℝ)⁻¹ • ∑ m : Fin M, (Matrix.trace (S m))⁻¹ • S m

/-- Exact trace-equalization, scale-invariance, and PSD preservation theorem (`0 < M`,
positive stage traces `0 < Matrix.trace (S m)`, arbitrary positive per-stage scale factors
`0 < c m`):
1. `balancedSigma (fun m => c m • S m) = balancedSigma S` (exact invariance to positive
   per-stage scalar rescalings).
2. `Matrix.trace (balancedSigma (fun m => c m • S m)) = 1`.
3. Every stage `m : Fin M` (including Block 0) contributes exact trace weight `1 / M`
   regardless of `c m > 0`.
4. Preserves symmetry: if every `S m` is symmetric, then `balancedSigma S'` is symmetric.
5. Preserves nonnegative quadratic forms: if `0 ≤ vᵀ S_m v` for every `m` and `v`, then
   `0 ≤ vᵀ (balancedSigma S') v` for every `v`.
6. Preserves standard Mathlib positive semidefiniteness `Matrix.PosSemidef`: if every
   `S m` is `Matrix.PosSemidef`, then `balancedSigma S'` is `Matrix.PosSemidef`. -/
theorem balanced_sigma_stage_weight {M d : ℕ} (hM : 0 < M)
    (S : Fin M → Rect d d) (hTr : ∀ m : Fin M, 0 < Matrix.trace (S m))
    (c : Fin M → ℝ) (hc : ∀ m : Fin M, 0 < c m) :
    let S' : Fin M → Rect d d := fun m => c m • S m
    balancedSigma S' = balancedSigma S ∧
    Matrix.trace (balancedSigma S') = 1 ∧
    (∀ m : Fin M,
      Matrix.trace ((M : ℝ)⁻¹ • (Matrix.trace (S' m))⁻¹ • S' m) = (M : ℝ)⁻¹) ∧
    ((∀ m : Fin M, (S m).IsSymm) → (balancedSigma S').IsSymm) ∧
    ((∀ m : Fin M, ∀ v : Fin d → ℝ, 0 ≤ dotProduct v ((S m).mulVec v)) →
      ∀ v : Fin d → ℝ, 0 ≤ dotProduct v ((balancedSigma S').mulVec v)) ∧
    ((∀ m : Fin M, (S m).PosSemidef) → (balancedSigma S').PosSemidef) := by
  intro S'
  have hM0 : (M : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hM.ne'
  have hstage_eq (m : Fin M) :
      (Matrix.trace (S' m))⁻¹ • S' m = (Matrix.trace (S m))⁻¹ • S m := by
    unfold S'
    rw [Matrix.trace_smul, smul_eq_mul, mul_inv, smul_smul]
    have hc0 : c m ≠ 0 := (hc m).ne'
    have hmul : (c m)⁻¹ * (Matrix.trace (S m))⁻¹ * c m = (Matrix.trace (S m))⁻¹ := by
      field_simp
    rw [hmul]
  have hinv : balancedSigma S' = balancedSigma S := by
    unfold balancedSigma
    congr 1
    exact sum_congr rfl fun m _ => hstage_eq m
  have hstage_tr (m : Fin M) :
      Matrix.trace ((M : ℝ)⁻¹ • (Matrix.trace (S' m))⁻¹ • S' m) = (M : ℝ)⁻¹ := by
    rw [hstage_eq m, Matrix.trace_smul, Matrix.trace_smul, smul_eq_mul, smul_eq_mul,
      inv_mul_cancel₀ (hTr m).ne', mul_one]
  have htot_tr : Matrix.trace (balancedSigma S') = 1 := by
    rw [hinv]
    unfold balancedSigma
    rw [Matrix.trace_smul, smul_eq_mul]
    have htr_sum : Matrix.trace (∑ m : Fin M, (Matrix.trace (S m))⁻¹ • S m) =
        ∑ m : Fin M, Matrix.trace ((Matrix.trace (S m))⁻¹ • S m) := by
      simp only [Matrix.trace, Matrix.diag, Matrix.sum_apply]
      exact sum_comm
    have heach (m : Fin M) : Matrix.trace ((Matrix.trace (S m))⁻¹ • S m) = 1 := by
      rw [Matrix.trace_smul, smul_eq_mul, inv_mul_cancel₀ (hTr m).ne']
    rw [htr_sum]
    simp [heach, inv_mul_cancel₀ hM0]
  have hsymm : (∀ m : Fin M, (S m).IsSymm) → (balancedSigma S').IsSymm := by
    intro hs
    rw [hinv]
    unfold Matrix.IsSymm balancedSigma
    rw [Matrix.transpose_smul, Matrix.transpose_sum]
    congr 1
    refine sum_congr rfl fun m _ => ?_
    rw [Matrix.transpose_smul, hs m]
  have hpsd : (∀ m : Fin M, ∀ v : Fin d → ℝ, 0 ≤ dotProduct v ((S m).mulVec v)) →
      ∀ v : Fin d → ℝ, 0 ≤ dotProduct v ((balancedSigma S').mulVec v) := by
    intro hpos v
    rw [hinv]
    unfold balancedSigma
    rw [Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
    refine mul_nonneg (inv_nonneg.mpr (Nat.cast_nonneg M)) ?_
    have hmul_sum : (∑ m : Fin M, (Matrix.trace (S m))⁻¹ • S m).mulVec v =
        ∑ m : Fin M, (Matrix.trace (S m))⁻¹ • (S m).mulVec v := by
      ext i
      simp only [Matrix.mulVec, dotProduct, Matrix.sum_apply, Matrix.smul_apply,
        smul_eq_mul, sum_mul, Finset.sum_apply, Pi.smul_apply, mul_sum, mul_assoc]
      exact sum_comm
    rw [hmul_sum, dotProduct_sum]
    refine sum_nonneg fun m _ => ?_
    rw [dotProduct_smul, smul_eq_mul]
    exact mul_nonneg (inv_nonneg.mpr (hTr m).le) (hpos m v)
  have hposSemidef : (∀ m : Fin M, (S m).PosSemidef) → (balancedSigma S').PosSemidef := by
    intro hS
    rw [Matrix.posSemidef_iff_dotProduct_mulVec]
    have hS_symm : ∀ m : Fin M, (S m).IsSymm := fun m => (hS m).isHermitian.isSymm
    have hS_qf : ∀ m : Fin M, ∀ v : Fin d → ℝ, 0 ≤ dotProduct v ((S m).mulVec v) := by
      intro m v
      have h := (Matrix.posSemidef_iff_dotProduct_mulVec.mp (hS m)).2 v
      simpa [star_trivial] using h
    refine ⟨?_, fun v => by simpa [star_trivial] using hpsd hS_qf v⟩
    rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
    exact hsymm hS_symm
  exact ⟨hinv, htot_tr, hstage_tr, hsymm, hpsd, hposSemidef⟩

end

end Chord.V70.ZeroBackprop
