-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.DecodeRegimeOptimizationV80
import Chord.ZeroBackpropAlignmentV70

namespace Chord.V80.PromptSubcircuitAndMTP

noncomputable section

open Finset Matrix Chord Chord.V70 Chord.V70.ZeroBackprop
open Chord.V67 hiding Vec
open Chord.V73 Chord.V73.UnifiedRep Chord.V73.GroupedPaged.Subquadratic
open Chord.V80.ParetoHub Chord.V80.ExecutableHub
open Chord.V80.DenseAttentionBridge
open Chord.V80.DecodeRegimeOptimization

variable {n d v w L K N r : ℕ}

/-! ## Section 1 — Foundation, Euclidean/TV Utilities & Shared-Basis MTP Prediction -/

/-- Euclidean `ℓ₂` norm of a coordinate vector `x : RVec d`. -/
def eu (x : RVec d) : ℝ := ‖(WithLp.toLp 2 x : V67.Vec d)‖

/-- Total variation distance `∑ |p_i - q_i| / 2` between two discrete vectors. -/
def tv (p q : RVec v) : ℝ := (∑ i, |p i - q i|) / 2

/-- Coordinate restriction retaining entries in `S` and zeroing entries outside `S`. -/
def mask (S : Finset (Fin w)) (x : RVec w) : RVec w := fun i => if i ∈ S then x i else 0

/-- Column restriction of matrix `A : Rect d w` to column indices in `S`. -/
def columns (A : Rect d w) (S : Finset (Fin w)) : Rect d w :=
  Matrix.of fun i j => if j ∈ S then A i j else 0

/-- Sum of an indexed family restricted to active support `S`. -/
def retainedSum {E : Type} [AddCommMonoid E] (S : Finset (Fin n)) (f : Fin n → E) : E :=
  ∑ i ∈ S, f i

/-- Omitted-component norm bound for any masked finite sum (FFN columns, attention/recurrent heads, experts). -/
theorem omittedSum {E : Type} [NormedAddCommGroup E] (S : Finset (Fin n)) (f : Fin n → E) :
    ‖(∑ i, f i) - retainedSum S f‖ ≤ ∑ i ∈ Sᶜ, ‖f i‖ := by
  have hs : (∑ i, f i) - retainedSum S f = ∑ i ∈ Sᶜ, f i := by
    unfold retainedSum; rw [← Finset.sum_add_sum_compl S f, add_sub_cancel_left]
  rw [hs]; exact norm_sum_le Sᶜ f

/-- Shared-basis multi-token hidden prediction `h + U (B x)` with frozen basis `U : Rect d r`. -/
def predictHidden (U : Rect d r) (B : Rect r n) (x : RVec n) (h : RVec d) : RVec d := h + lin U (lin B x)

/-- Shared-basis multi-token logit prediction `W (h + U (B x)) + b` into frozen LM head `(W, b)`. -/
def predictLogits (W : Rect v d) (b : RVec v) (U : Rect d r) (B : Rect r n)
    (x : RVec n) (h : RVec d) : RVec v := lin W (predictHidden U B x h) + b

/-- Exact frozen-head factorization `W (h + U B x) + b = (W h + b) + (W U) (B x)`. -/
theorem predictFactor (W : Rect v d) (b : RVec v) (U : Rect d r) (B : Rect r n)
    (x : RVec n) (h : RVec d) :
    predictLogits W b U B x h = (lin W h + b) + lin (W * U) (lin B x) := by
  unfold predictLogits predictHidden; rw [map_add]
  have hwu : lin W (lin U (lin B x)) = lin (W * U) (lin B x) := by
    funext i; change (W *ᵥ (U *ᵥ (B *ᵥ x))) i = ((W * U) *ᵥ (B *ᵥ x)) i; rw [Matrix.mulVec_mulVec]
  rw [hwu]; abel

/-- Reshape a flat parameter vector `θ : RVec (r * n)` into an `r × n` MTP mixing matrix `B`. -/
def unvecMat {r n : ℕ} (θ : RVec (r * n)) : Rect r n := Matrix.of fun i j => θ (finProdFinEquiv (i, j))

/-- Flatten an `r × n` MTP mixing matrix `B` into a single-row parameter matrix `Rect 1 (r * n)`. -/
def vecMat {r n : ℕ} (B : Rect r n) : Rect 1 (r * n) :=
  Matrix.of fun _ c => let p := finProdFinEquiv.symm c; B p.1 p.2

/-- Exact linearized logit-space design matrix `A_MTP(W, U, feat)` for shared-basis MTP head `B`. -/
def mtpDesign {r n : ℕ} (W : Rect v d) (U : Rect d r) (feat : RVec n) : Rect v (r * n) :=
  Matrix.of fun k c => let p := finProdFinEquiv.symm c; (W * U) k p.1 * feat p.2

/-- Exact equivalence between shared-basis `predictLogits W b U B feat h` and affine design regression
`(W h + b) + mtpDesign W U feat · vec(B)`. -/
theorem mtpPredictIdentity {r n : ℕ} (W : Rect v d) (b : RVec v) (U : Rect d r)
    (B : Rect r n) (feat : RVec n) (h : RVec d) :
    predictLogits W b U B feat h = (lin W h + b) + (mtpDesign W U feat).mulVec ((vecMat B) 0) := by
  rw [predictFactor]; congr 1; funext k
  change ((W * U) *ᵥ (B *ᵥ feat)) k = (mtpDesign W U feat *ᵥ (vecMat B) 0) k
  simp only [Matrix.mulVec, dotProduct, mtpDesign, vecMat, Matrix.of_apply]
  rw [← Equiv.sum_comp finProdFinEquiv, Fintype.sum_prod_type]
  refine sum_congr rfl fun i _ => ?_; rw [mul_sum]
  exact sum_congr rfl fun j _ => by simp only [Equiv.symm_apply_apply]; ring

/-- Shared-basis MTP BF16 byte accounting: storing one shared basis `U : Rect d r` plus `K` horizon
projectors `B_k : Rect r n` occupies `2 * (d * r + K * r * n)` BF16 bytes (`≤ 2 * (4 * d * d)` whenever
`d * r + K * r * n ≤ 4 * d * d`, e.g., `r = d`, `K = 4`, `n = d / 2`). -/
theorem mtpParamAccounting (d r K n : ℕ) (hfit : d * r + K * r * n ≤ 4 * d * d) :
    2 * (d * r + K * r * n) ≤ 2 * (4 * d * d) := Nat.mul_le_mul_left 2 hfit

private theorem euNonneg (x : RVec d) : 0 ≤ eu x := norm_nonneg _

private theorem euSq (x : RVec d) : eu x ^ 2 = ∑ i, x i ^ 2 := by
  unfold eu; rw [EuclideanSpace.norm_sq_eq]
  exact sum_congr rfl fun i _ => by simp [Real.norm_eq_abs, sq_abs]

private theorem dotAbsLeEu (a b : RVec d) : |dotProduct a b| ≤ eu a * eu b := by
  have hcs := abs_real_inner_le_norm (WithLp.toLp 2 a : V67.Vec d) (WithLp.toLp 2 b : V67.Vec d)
  have hinner : inner ℝ (WithLp.toLp 2 a : V67.Vec d) (WithLp.toLp 2 b : V67.Vec d) = dotProduct a b := by
    rw [EuclideanSpace.inner_eq_star_dotProduct]; simp [dotProduct, mul_comm]
  rw [hinner] at hcs; exact hcs

private theorem euTri (a b : RVec d) : eu (a + b) ≤ eu a + eu b :=
  norm_add_le (WithLp.toLp 2 a : V67.Vec d) (WithLp.toLp 2 b : V67.Vec d)

private theorem euSmul (c : ℝ) (a : RVec d) : eu (c • a) = |c| * eu a := by
  unfold eu; have : (WithLp.toLp 2 (c • a) : V67.Vec d) = c • (WithLp.toLp 2 a : V67.Vec d) := rfl
  rw [this, norm_smul, Real.norm_eq_abs]

private theorem euSum {α : Type*} (s : Finset α) (f : α → RVec d) :
    eu (∑ i ∈ s, f i) ≤ ∑ i ∈ s, eu (f i) := by
  classical
  induction s using Finset.induction with
  | empty => simp [eu]
  | insert a s ha ih =>
    rw [sum_insert ha, sum_insert ha]; exact (euTri (f a) (∑ i ∈ s, f i)).trans (add_le_add le_rfl ih)

/-! ## Section 2 — Softmax Fisher Geometry, Sharp Smoothness & Cubic Local Remainder -/

/-- Exact softmax Fisher information / covariance matrix `Σ_p = diag(p) - p pᵀ`. -/
def sigma (p : RVec v) : Rect v v := diagonal p - vecMulVec p p

/-- Hidden-space Fisher pullback `F_h(z, W) = Wᵀ Σ_{softmax(z)} W` through frozen LM head `W`. -/
def pull (z : RVec v) (W : Rect v d) : Rect d d := Wᵀ * sigma (softmaxVec z) * W

/-- Quadratic form identity `uᵀ Σ_{softmax(z)} u = Var_p(u)`. -/
theorem sigmaForm (hv : 0 < v) (z u : RVec v) :
    dotProduct u ((sigma (softmaxVec z)).mulVec u) = softmaxVar z u := by
  let p := softmaxVec z
  have hp1 : ∑ i, p i = 1 := sum_softmaxVec_eq_one hv z
  have hmul (i : Fin v) : (sigma p *ᵥ u) i = p i * u i - p i * softmaxMean z u := by
    unfold sigma; rw [Matrix.sub_mulVec, Pi.sub_apply, Matrix.mulVec_diagonal]; congr 1
    simp only [Matrix.mulVec, dotProduct, Matrix.vecMulVec_apply, softmaxMean, p, mul_assoc, ← mul_sum]
  have hlhs : dotProduct u (sigma p *ᵥ u) = (∑ i, p i * u i ^ 2) - (softmaxMean z u) ^ 2 := by
    simp only [dotProduct, hmul, mul_sub, sum_sub_distrib]; congr 1
    · exact sum_congr rfl fun i _ => by ring
    · rw [sq, softmaxMean, sum_mul]; exact sum_congr rfl fun i _ => by ring
  have hrhs : softmaxVar z u = (∑ i, p i * u i ^ 2) - (softmaxMean z u) ^ 2 := by
    unfold softmaxVar
    have hexp (i : Fin v) : p i * (u i - softmaxMean z u) ^ 2 =
        p i * u i ^ 2 - 2 * softmaxMean z u * (p i * u i) + p i * (softmaxMean z u) ^ 2 := by ring
    have hsum1 : ∑ i, p i * (u i - softmaxMean z u) ^ 2 =
        (∑ i, p i * u i ^ 2) - 2 * softmaxMean z u * (∑ i, p i * u i) + (∑ i, p i) * (softmaxMean z u) ^ 2 := by
      simp_rw [hexp, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_mul]
    rw [hsum1, hp1, one_mul]
    change (∑ i, p i * u i ^ 2) - 2 * softmaxMean z u * softmaxMean z u + (softmaxMean z u) ^ 2 = _; ring
  rw [hlhs, hrhs]

/-- Exact hidden-space pullback identity `xᵀ (Wᵀ Σ_p W) x = Var_p(W x)`. -/
theorem fisherPull (hv : 0 < v) (z : RVec v) (W : Rect v d) (x : RVec d) :
    dotProduct x ((pull z W).mulVec x) = softmaxVar z (W.mulVec x) := by
  rw [pull, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_transpose_mulVec, dotProduct_comm]
  exact sigmaForm hv z (W.mulVec x)

/-- Global centered `ℓ₂` smoothness of forward softmax KL:
`D_KL(p_z ‖ p_{z+u}) ≤ (1/4) ∑ (u_k - c)²` for every centering scalar `c : ℝ`
(specializing to `D_KL(p_z ‖ p_{z+u}) ≤ (1/4) ‖u‖₂²` at `c = 0`). -/
theorem centeredSmooth (hv : 0 < v) (z u : RVec v) (c : ℝ) :
    klSoftmax z (z + u) ≤ (∑ k, (u k - c) ^ 2) / 4 := by
  refine ((DeepSeekV41.fisher_hoeffding_sandwich hv z u).2.trans (min_le_right _ _)).trans ?_
  let ne : (univ : Finset (Fin v)).Nonempty := ⟨⟨0, hv⟩, mem_univ _⟩
  obtain ⟨i, _, hi⟩ := exists_mem_eq_sup' ne u; obtain ⟨j, _, hj⟩ := exists_mem_eq_inf' ne u
  unfold DeepSeekV41.osc; dsimp only; rw [hi, hj]
  by_cases hij : i = j
  · rw [hij, sub_self]; have hnn : 0 ≤ ∑ k, (u k - c) ^ 2 := sum_nonneg fun _ _ => sq_nonneg _; linarith
  · have hp := sum_le_univ_sum_of_nonneg (s := {i, j}) (fun k => sq_nonneg (u k - c))
    rw [sum_pair hij] at hp; nlinarith [sq_nonneg ((u i - c) + (u j - c))]

/-- Global `ℓ_∞` smoothness corollary: if `|u_k| ≤ M` for all `k`, then `D_KL(p_z ‖ p_{z+u}) ≤ M² / 2`. -/
theorem supNormSmooth (hv : 0 < v) (z u : RVec v) {M : ℝ} (hM : ∀ i, |u i| ≤ M) :
    klSoftmax z (z + u) ≤ M ^ 2 / 2 := by
  refine ((DeepSeekV41.fisher_hoeffding_sandwich hv z u).2.trans (min_le_right _ _)).trans ?_
  let ne : (univ : Finset (Fin v)).Nonempty := ⟨⟨0, hv⟩, mem_univ _⟩
  obtain ⟨i, _, hi⟩ := exists_mem_eq_sup' ne u; obtain ⟨j, _, hj⟩ := exists_mem_eq_inf' ne u
  unfold DeepSeekV41.osc; dsimp only; rw [hi, hj]
  have h1 := abs_le.mp (hM i); have h2 := abs_le.mp (hM j)
  have hnn : 0 ≤ u i - u j := by
    have : u j ≤ u i := by rw [← hi, ← hj]; exact le_trans (inf'_le _ (mem_univ j)) (le_sup' _ (mem_univ j))
    linarith
  nlinarith

private theorem varShiftMin (hv : 0 < v) (z u : RVec v) (c : ℝ) :
    softmaxVar z u + (softmaxMean z u - c) ^ 2 = ∑ i, softmaxVec z i * (u i - c) ^ 2 := by
  have hp1 : ∑ i, softmaxVec z i = 1 := sum_softmaxVec_eq_one hv z
  have hexp (i : Fin v) : softmaxVec z i * (u i - c) ^ 2 =
      softmaxVec z i * (u i - softmaxMean z u) ^ 2 +
      2 * (softmaxMean z u - c) * (softmaxVec z i * (u i - softmaxMean z u)) +
      softmaxVec z i * (softmaxMean z u - c) ^ 2 := by ring
  have hcent : ∑ i, softmaxVec z i * (u i - softmaxMean z u) = 0 := by
    simp_rw [mul_sub, sum_sub_distrib, ← sum_mul, hp1, one_mul]; exact sub_self _
  simp_rw [hexp, sum_add_distrib, ← mul_sum, hcent, mul_zero, add_zero, ← sum_mul, hp1, one_mul]
  rfl

/-- Variance perturbation bound under total variation: `|Var_{p_z}(u) - Var_{p_s}(u)| ≤ D² · TV(p_z, p_s)`
for any `u` of oscillation at most `D`. -/
theorem varianceDrift (hv : 0 < v) (z s u : RVec v) {D : ℝ}
    (hD : ∀ i j, u i - u j ≤ D) :
    |softmaxVar z u - softmaxVar s u| ≤ D ^ 2 * tv (softmaxVec z) (softmaxVec s) := by
  have hDnn : 0 ≤ D := by have := hD ⟨0, hv⟩ ⟨0, hv⟩; linarith
  have hdir (a b : RVec v) :
      softmaxVar a u - softmaxVar b u ≤ D ^ 2 * tv (softmaxVec a) (softmaxVec b) := by
    have hmin : softmaxVar a u ≤ ∑ i, softmaxVec a i * (u i - softmaxMean b u) ^ 2 := by
      have := varShiftMin hv a u (softmaxMean b u); nlinarith [sq_nonneg (softmaxMean a u - softmaxMean b u)]
    have hmeanBound (i : Fin v) : |u i - softmaxMean b u| ≤ D := by
      have hp1 : ∑ j, softmaxVec b j = 1 := sum_softmaxVec_eq_one hv b
      have heq : u i - softmaxMean b u = ∑ j, softmaxVec b j * (u i - u j) := by
        simp_rw [mul_sub, sum_sub_distrib, ← sum_mul, hp1, one_mul]; rfl
      rw [heq, abs_le]
      constructor
      · calc -D = ∑ j, softmaxVec b j * (-D) := by rw [← sum_mul, hp1, one_mul]
          _ ≤ ∑ j, softmaxVec b j * (u i - u j) := sum_le_sum fun j _ =>
            mul_le_mul_of_nonneg_left (by have := hD j i; linarith) (softmaxVec_pos hv b j).le
      · calc ∑ j, softmaxVec b j * (u i - u j) ≤ ∑ j, softmaxVec b j * D :=
            sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hD i j) (softmaxVec_pos hv b j).le
          _ = D := by rw [← sum_mul, hp1, one_mul]
    have hsqBound (i : Fin v) : (u i - softmaxMean b u) ^ 2 ≤ D ^ 2 := by
      rw [← sq_abs (u i - softmaxMean b u)]
      exact pow_le_pow_left₀ (abs_nonneg _) (hmeanBound i) 2
    have hdiff : softmaxVar a u - softmaxVar b u ≤
        ∑ i, (softmaxVec a i - softmaxVec b i) * ((u i - softmaxMean b u) ^ 2 - D ^ 2 / 2) := by
      have hconst : ∑ i, (softmaxVec a i - softmaxVec b i) * (D ^ 2 / 2) = 0 := by
        rw [← sum_mul, sum_sub_distrib, sum_softmaxVec_eq_one hv a, sum_softmaxVec_eq_one hv b, sub_self, zero_mul]
      calc softmaxVar a u - softmaxVar b u
          ≤ (∑ i, softmaxVec a i * (u i - softmaxMean b u) ^ 2) -
            (∑ i, softmaxVec b i * (u i - softmaxMean b u) ^ 2) := sub_le_sub_right hmin _
        _ = ∑ i, (softmaxVec a i - softmaxVec b i) * (u i - softmaxMean b u) ^ 2 := by
            rw [← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring
        _ = ∑ i, (softmaxVec a i - softmaxVec b i) * ((u i - softmaxMean b u) ^ 2 - D ^ 2 / 2) := by
            rw [← sub_zero (∑ i, _), ← hconst, ← sum_sub_distrib]
            exact sum_congr rfl fun i _ => by ring
    refine hdiff.trans ?_
    calc ∑ i, (softmaxVec a i - softmaxVec b i) * ((u i - softmaxMean b u) ^ 2 - D ^ 2 / 2)
        ≤ ∑ i, |softmaxVec a i - softmaxVec b i| * (D ^ 2 / 2) := by
          refine sum_le_sum fun i _ => ?_
          have h1 : |(u i - softmaxMean b u) ^ 2 - D ^ 2 / 2| ≤ D ^ 2 / 2 := by
            rw [abs_le]; constructor <;> linarith [sq_nonneg (u i - softmaxMean b u), hsqBound i]
          calc (softmaxVec a i - softmaxVec b i) * ((u i - softmaxMean b u) ^ 2 - D ^ 2 / 2)
              ≤ |(softmaxVec a i - softmaxVec b i) * ((u i - softmaxMean b u) ^ 2 - D ^ 2 / 2)| := le_abs_self _
            _ = |softmaxVec a i - softmaxVec b i| * |(u i - softmaxMean b u) ^ 2 - D ^ 2 / 2| := abs_mul _ _
            _ ≤ |softmaxVec a i - softmaxVec b i| * (D ^ 2 / 2) := mul_le_mul_of_nonneg_left h1 (abs_nonneg _)
      _ = D ^ 2 * tv (softmaxVec a) (softmaxVec b) := by rw [← sum_mul, tv]; ring
  rw [abs_le]
  have hsym : tv (softmaxVec s) (softmaxVec z) = tv (softmaxVec z) (softmaxVec s) := by
    unfold tv; congr 1; exact sum_congr rfl fun i _ => abs_sub_comm _ _
  constructor
  · have := hdir s z; rw [hsym] at this; linarith
  · exact hdir z s

/-- Exact global local-Fisher expansion with explicit cubic oscillation remainder:
`|D_KL(p_z ‖ p_{z+u}) - Var_{p_z}(u) / 2| ≤ osc(u)³ / 24`. -/
theorem fisherCubic (hv : 0 < v) (z u : RVec v) :
    |klSoftmax z (z + u) - softmaxVar z u / 2| ≤ DeepSeekV41.osc hv u ^ 3 / 24 := by
  let D := DeepSeekV41.osc hv u
  have hD (i j : Fin v) : u i - u j ≤ D := by
    unfold D DeepSeekV41.osc; dsimp only
    linarith [le_sup' u (mem_univ i), inf'_le u (mem_univ j)]
  have hDnn : 0 ≤ D := by have := hD ⟨0, hv⟩ ⟨0, hv⟩; linarith
  have hhalf : softmaxVar z u / 2 = ∫ t in (0 : ℝ)..1, (1 - t) * softmaxVar z u := by
    rw [intervalIntegral.integral_mul_const]
    have h1 : (∫ t in (0 : ℝ)..1, (1 - t : ℝ)) = 1 / 2 := by
      have hd : ∀ t ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt (fun x : ℝ => x - x ^ 2 / 2) (1 - t) t := fun t _ => by
        have hsq : HasDerivAt (fun x : ℝ => x ^ 2 / 2) t t := by
          simpa [Nat.cast_ofNat] using (hasDerivAt_pow 2 t).div_const (2 : ℝ)
        exact (hasDerivAt_id t).sub hsq
      rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd ((continuous_const.sub continuous_id).intervalIntegrable 0 1)]
      norm_num
    rw [h1]; ring
  have hcont_var : Continuous (fun t : ℝ => softmaxVar (z + t • u) u) := by
    unfold softmaxVar softmaxMean softmaxVec
    refine continuous_finsetSum _ fun i _ => ?_
    have hsm (j : Fin v) : Continuous (fun t : ℝ => Real.exp ((z + t • u) j)) :=
      Real.continuous_exp.comp (continuous_const.add (continuous_id.mul continuous_const))
    have hden : Continuous (fun t : ℝ => ∑ j : Fin v, Real.exp ((z + t • u) j)) :=
      continuous_finsetSum _ fun j _ => hsm j
    have hp (j : Fin v) : Continuous (fun t : ℝ => Real.exp ((z + t • u) j) / ∑ k, Real.exp ((z + t • u) k)) :=
      (hsm j).div hden fun t => (sum_exp_pos hv (z + t • u)).ne'
    exact (hp i).mul ((continuous_const.sub (continuous_finsetSum _ fun j _ => (hp j).mul continuous_const)).pow 2)
  have hdiff : klSoftmax z (z + u) - softmaxVar z u / 2 =
      ∫ t in (0 : ℝ)..1, (1 - t) * (softmaxVar (z + t • u) u - softmaxVar z u) := by
    have hc1 : Continuous fun t : ℝ => (1 - t) * softmaxVar (z + t • u) u :=
      (continuous_const.sub continuous_id).mul hcont_var
    have hc2 : Continuous fun t : ℝ => (1 - t) * softmaxVar z u :=
      (continuous_const.sub continuous_id).mul continuous_const
    rw [Vocab.pathIntegral hv z u, hhalf, ← intervalIntegral.integral_sub
      (hc1.intervalIntegrable 0 1) (hc2.intervalIntegrable 0 1)]
    refine intervalIntegral.integral_congr fun t _ => by ring
  have hpt (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) :
      |(1 - t) * (softmaxVar (z + t • u) u - softmaxVar z u)| ≤ (1 - t) * t * D ^ 3 / 4 := by
    have ht0 : 0 ≤ t := ht.1; have ht1 : 0 ≤ 1 - t := by linarith [ht.2]
    have htv_sq : 2 * tv (softmaxVec z) (softmaxVec (z + t • u)) ^ 2 ≤ klSoftmax z (z + t • u) :=
      DeepSeekV41.pinsker_softmax_lower hv z (z + t • u)
    have hosc_t : DeepSeekV41.osc hv (t • u) = t * D := by
      let ne : (univ : Finset (Fin v)).Nonempty := ⟨⟨0, hv⟩, mem_univ _⟩
      obtain ⟨i, _, hi⟩ := exists_mem_eq_sup' ne u
      obtain ⟨j, _, hj⟩ := exists_mem_eq_inf' ne u
      have hsup : univ.sup' ne (t • u) = t * u i := le_antisymm
        (sup'_le _ _ fun k _ => mul_le_mul_of_nonneg_left (hi ▸ le_sup' u (mem_univ k)) ht0)
        (le_sup' (t • u) (mem_univ i))
      have hinf : univ.inf' ne (t • u) = t * u j := le_antisymm
        (inf'_le (t • u) (mem_univ j))
        (le_inf' _ _ fun k _ => mul_le_mul_of_nonneg_left (hj ▸ inf'_le u (mem_univ k)) ht0)
      change univ.sup' ne (t • u) - univ.inf' ne (t • u) = t * (univ.sup' ne u - univ.inf' ne u)
      rw [hsup, hinf, hi, hj]; ring
    have hkl : klSoftmax z (z + t • u) ≤ (t * D) ^ 2 / 8 := by
      have h := (DeepSeekV41.fisher_hoeffding_sandwich hv z (t • u)).2.trans (min_le_right _ _)
      change klSoftmax z (z + t • u) ≤ DeepSeekV41.osc hv (t • u) ^ 2 / 8 at h
      rwa [hosc_t] at h
    have htv : tv (softmaxVec (z + t • u)) (softmaxVec z) ≤ t * D / 4 := by
      have hsym : tv (softmaxVec (z + t • u)) (softmaxVec z) = tv (softmaxVec z) (softmaxVec (z + t • u)) := by
        unfold tv; congr 1; exact sum_congr rfl fun i _ => abs_sub_comm _ _
      rw [hsym]
      have hnn : 0 ≤ tv (softmaxVec z) (softmaxVec (z + t • u)) := by
        unfold tv; exact div_nonneg (sum_nonneg fun _ _ => abs_nonneg _) (by norm_num)
      nlinarith [mul_nonneg ht0 hDnn]
    have hvd := varianceDrift hv (z + t • u) z u hD
    rw [abs_mul, abs_of_nonneg ht1]
    calc (1 - t) * |softmaxVar (z + t • u) u - softmaxVar z u|
        ≤ (1 - t) * (D ^ 2 * tv (softmaxVec (z + t • u)) (softmaxVec z)) := mul_le_mul_of_nonneg_left hvd ht1
      _ ≤ (1 - t) * (D ^ 2 * (t * D / 4)) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left htv (sq_nonneg D)) ht1
      _ = (1 - t) * t * D ^ 3 / 4 := by ring
  have hcubic : (∫ t in (0 : ℝ)..1, (1 - t) * t * D ^ 3 / 4) = D ^ 3 / 24 := by
    have hd : ∀ t ∈ Set.uIcc (0 : ℝ) 1,
        HasDerivAt (fun x : ℝ => (x ^ 2 / 2 - x ^ 3 / 3) * (D ^ 3 / 4)) ((1 - t) * t * D ^ 3 / 4) t := fun t _ => by
      have h2 : HasDerivAt (fun x : ℝ => x ^ 2 / 2) t t := by simpa [Nat.cast_ofNat] using (hasDerivAt_pow 2 t).div_const (2 : ℝ)
      have h3 : HasDerivAt (fun x : ℝ => x ^ 3 / 3) (t ^ 2) t := by simpa [Nat.cast_ofNat] using (hasDerivAt_pow 3 t).div_const (3 : ℝ)
      convert (h2.sub h3).mul_const (D ^ 3 / 4) using 1; ring
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd
      (((((continuous_const.sub continuous_id).mul continuous_id).mul continuous_const).div_const _).intervalIntegrable 0 1)]
    ring
  rw [hdiff, ← hcubic]
  calc |∫ t in (0 : ℝ)..1, (1 - t) * (softmaxVar (z + t • u) u - softmaxVar z u)|
      ≤ ∫ t in (0 : ℝ)..1, |(1 - t) * (softmaxVar (z + t • u) u - softmaxVar z u)| :=
        intervalIntegral.abs_integral_le_integral_abs (by norm_num)
    _ ≤ ∫ t in (0 : ℝ)..1, (1 - t) * t * D ^ 3 / 4 :=
        intervalIntegral.integral_mono_on (by norm_num)
          ((((continuous_const.sub continuous_id).mul (hcont_var.sub continuous_const)).abs).intervalIntegrable 0 1)
          (((((continuous_const.sub continuous_id).mul continuous_id).mul continuous_const).div_const _).intervalIntegrable 0 1)
          hpt

/-- Complementary multiplicative finite-perturbation Fisher sandwich inherited from `OneShotQwen35.sharpSandwich`. -/
theorem fisherMultiplicative (hv : 0 < v) (z u : RVec v) {R : ℝ}
    (hR : OneShotQwen35.diamLe u R) :
    OneShotQwen35.phi (-R) * softmaxVar z u ≤ klSoftmax z (z + u) ∧
    klSoftmax z (z + u) ≤ OneShotQwen35.phi R * softmaxVar z u := by
  have hs := OneShotQwen35.sharpSandwich hv (WithLp.toLp 2 z) (WithLp.toLp 2 u) R hR
  exact hs

/-! ## Section 3 — Innovation: Sharp Active-Logit Fisher Compression -/

/-- Total probability mass retained inside active vocabulary slice `S`. -/
def activeMass (p : RVec v) (S : Finset (Fin v)) : ℝ := ∑ i ∈ S, p i

/-- Conditional active mean `(∑_{i ∈ S} p_i x_i) / (∑_{i ∈ S} p_i)` on slice `S`. -/
def activeMean (p x : RVec v) (S : Finset (Fin v)) : ℝ := (∑ i ∈ S, p i * x i) / activeMass p S

/-- Active Fisher minorant quadratic energy `∑_{i ∈ S} p_i (x_i - μ_S)²` (retaining unnormalized `p_i`). -/
def activeEnergy (p x : RVec v) (S : Finset (Fin v)) : ℝ :=
  ∑ i ∈ S, p i * (x i - activeMean p x S) ^ 2

/-- Sharp tail-mass curvature coefficient `β(η) = min(η, 1/2) · (1 - min(η, 1/2))`. -/
def tailFactor (η : ℝ) : ℝ :=
  let b := min η (1 / 2); (1 - η) * b ^ 2 + η * (1 - b) ^ 2

/-- Variational completion-of-square identity for the active Fisher minorant on `S`. -/
theorem activeShiftMin (p x : RVec v) (S : Finset (Fin v)) (hs : activeMass p S ≠ 0) (r : ℝ) :
    activeEnergy p x S + activeMass p S * (activeMean p x S - r) ^ 2 =
      ∑ i ∈ S, p i * (x i - r) ^ 2 := by
  have hcent : ∑ i ∈ S, p i * (x i - activeMean p x S) = 0 := by
    simp_rw [mul_sub, sum_sub_distrib, ← sum_mul]
    change (∑ i ∈ S, p i * x i) - activeMass p S * ((∑ i ∈ S, p i * x i) / activeMass p S) = 0
    rw [mul_div_cancel₀ _ hs, sub_self]
  have hexp (i : Fin v) : p i * (x i - r) ^ 2 =
      p i * (x i - activeMean p x S) ^ 2 +
      2 * (activeMean p x S - r) * (p i * (x i - activeMean p x S)) +
      p i * (activeMean p x S - r) ^ 2 := by ring
  simp_rw [hexp, sum_add_distrib, ← mul_sum, hcent, mul_zero, add_zero, ← sum_mul]
  rfl

/-- Monotonicity of the active Fisher minorant under support enlargement `S ⊆ S'`. -/
theorem activeMonotone (p x : RVec v) {S S' : Finset (Fin v)} (hp : ∀ i, 0 ≤ p i)
    (hs : 0 < activeMass p S) (hsub : S ⊆ S') :
    activeEnergy p x S ≤ activeEnergy p x S' := by
  have hs' : 0 < activeMass p S' := lt_of_lt_of_le hs (sum_le_sum_of_subset_of_nonneg hsub fun i _ _ => hp i)
  have h1 := activeShiftMin p x S hs.ne' (activeMean p x S')
  have h2 : ∑ i ∈ S, p i * (x i - activeMean p x S') ^ 2 ≤ ∑ i ∈ S', p i * (x i - activeMean p x S') ^ 2 :=
    sum_le_sum_of_subset_of_nonneg hsub fun i _ _ => mul_nonneg (hp i) (sq_nonneg _)
  have hnn : 0 ≤ activeMass p S * (activeMean p x S - activeMean p x S') ^ 2 :=
    mul_nonneg hs.le (sq_nonneg _)
  change activeEnergy p x S ≤ ∑ i ∈ S', p i * (x i - activeMean p x S') ^ 2
  linarith

/-- Sharp mass-controlled active-logit Fisher truncation theorem:
`0 ≤ Var_p(x) - activeEnergy p x S ≤ tailFactor(1 - activeMass p S) · D²`. -/
theorem activeFisherSharp (p x : RVec v) (S : Finset (Fin v))
    (hp : ProbVec v p) (hs : 0 < activeMass p S)
    (c D : ℝ) (hd : ∀ i, |x i - c| ≤ D / 2) :
    let η := 1 - activeMass p S
    let full := ∑ i, p i * (x i - ∑ j, p j * x j) ^ 2
    0 ≤ full - activeEnergy p x S ∧ full - activeEnergy p x S ≤ tailFactor η * D ^ 2 := by
  intro η full
  have hv0 : 0 < v := by
    by_contra h
    have h0 : v = 0 := by omega
    subst h0; simp [ProbVec] at hp
  have hDnn : 0 ≤ D := by have h0 := hd ⟨0, hv0⟩; linarith [abs_nonneg (x ⟨0, hv0⟩ - c)]
  have hFullMin (r : ℝ) : full + ((∑ j, p j * x j) - r) ^ 2 = ∑ i, p i * (x i - r) ^ 2 := by
    have hcent : ∑ i, p i * (x i - ∑ j, p j * x j) = 0 := by
      simp_rw [mul_sub, sum_sub_distrib, ← sum_mul, hp.2, one_mul]; exact sub_self _
    have hexp (i : Fin v) : p i * (x i - r) ^ 2 =
        p i * (x i - ∑ j, p j * x j) ^ 2 +
        2 * ((∑ j, p j * x j) - r) * (p i * (x i - ∑ j, p j * x j)) +
        p i * ((∑ j, p j * x j) - r) ^ 2 := by ring
    simp_rw [hexp, sum_add_distrib, ← mul_sum, hcent, mul_zero, add_zero, ← sum_mul, hp.2, one_mul]
    rfl
  constructor
  · have h1 := activeShiftMin p x S hs.ne' (∑ j, p j * x j)
    have h2 : ∑ i ∈ S, p i * (x i - ∑ j, p j * x j) ^ 2 ≤ full :=
      sum_le_univ_sum_of_nonneg fun i => mul_nonneg (hp.1 i) (sq_nonneg _)
    nlinarith [mul_nonneg hs.le (sq_nonneg (activeMean p x S - ∑ j, p j * x j))]
  · let b := min η (1 / 2)
    let m := activeMean p x S
    let r := (1 - 2 * b) * m + 2 * b * c
    have hη_nn : 0 ≤ η := by
      have : activeMass p S ≤ 1 := by
        calc activeMass p S ≤ ∑ i, p i := sum_le_univ_sum_of_nonneg hp.1
          _ = 1 := hp.2
      linarith
    have hb0 : 0 ≤ b := le_min hη_nn (by norm_num)
    have hbHalf : b ≤ 1 / 2 := min_le_right _ _
    have hm_c : |m - c| ≤ D / 2 := by
      have hdiff : m - c = (∑ i ∈ S, p i * (x i - c)) / activeMass p S := by
        unfold m activeMean
        rw [div_sub' hs.ne']
        congr 1
        simp_rw [mul_sub, sum_sub_distrib, ← sum_mul]
        change (∑ i ∈ S, p i * x i) - activeMass p S * c = (∑ i ∈ S, p i * x i) - activeMass p S * c
        rfl
      rw [hdiff, abs_div, abs_of_pos hs, div_le_iff₀ hs]
      calc |∑ i ∈ S, p i * (x i - c)| ≤ ∑ i ∈ S, |p i * (x i - c)| := abs_sum_le_sum_abs _ _
        _ = ∑ i ∈ S, p i * |x i - c| := sum_congr rfl fun i _ => by rw [abs_mul, abs_of_nonneg (hp.1 i)]
        _ ≤ ∑ i ∈ S, p i * (D / 2) := sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hd i) (hp.1 i)
        _ = D / 2 * activeMass p S := by rw [← sum_mul, mul_comm]; rfl
    have hmr : |m - r| ≤ b * D := by
      have : m - r = 2 * b * (m - c) := by dsimp only [r]; ring
      rw [this, abs_mul, abs_of_nonneg (by linarith)]
      nlinarith
    have hxr (i : Fin v) : |x i - r| ≤ (1 - b) * D := by
      have : x i - r = (x i - c) + (1 - 2 * b) * (c - m) := by dsimp only [r]; ring
      have h12b : 0 ≤ 1 - 2 * b := by linarith
      rw [this]
      calc |(x i - c) + (1 - 2 * b) * (c - m)| ≤ |x i - c| + |(1 - 2 * b) * (c - m)| := abs_add_le _ _
        _ = |x i - c| + (1 - 2 * b) * |m - c| := by rw [abs_mul, abs_of_nonneg h12b, abs_sub_comm c m]
        _ ≤ D / 2 + (1 - 2 * b) * (D / 2) := add_le_add (hd i) (mul_le_mul_of_nonneg_left hm_c h12b)
        _ = (1 - b) * D := by ring
    have hsplit : ∑ i, p i * (x i - r) ^ 2 =
        (∑ i ∈ S, p i * (x i - r) ^ 2) + ∑ i ∈ Sᶜ, p i * (x i - r) ^ 2 :=
      (Finset.sum_add_sum_compl S _).symm
    have hfull_le : full ≤ ∑ i, p i * (x i - r) ^ 2 := by
      have := hFullMin r; nlinarith [sq_nonneg ((∑ j, p j * x j) - r)]
    have hS_eq := activeShiftMin p x S hs.ne' r
    have hcomp_mass : ∑ i ∈ Sᶜ, p i = η := by
      have := Finset.sum_add_sum_compl S p
      rw [hp.2] at this
      change ∑ i ∈ Sᶜ, p i = 1 - ∑ i ∈ S, p i
      linarith
    have hcomp_le : ∑ i ∈ Sᶜ, p i * (x i - r) ^ 2 ≤ η * ((1 - b) * D) ^ 2 := by
      calc ∑ i ∈ Sᶜ, p i * (x i - r) ^ 2
          ≤ ∑ i ∈ Sᶜ, p i * ((1 - b) * D) ^ 2 := sum_le_sum fun i _ =>
            mul_le_mul_of_nonneg_left (by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hxr i) 2) (hp.1 i)
        _ = η * ((1 - b) * D) ^ 2 := by rw [← sum_mul, hcomp_mass]
    have hact_le : activeMass p S * (m - r) ^ 2 ≤ (1 - η) * (b * D) ^ 2 := by
      have h1 : activeMass p S = 1 - η := by dsimp only [η]; ring
      have h1nn : 0 ≤ 1 - η := by linarith
      rw [h1]
      exact mul_le_mul_of_nonneg_left (by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hmr 2) h1nn
    have hfin : full - activeEnergy p x S ≤ (1 - η) * (b * D) ^ 2 + η * ((1 - b) * D) ^ 2 := by
      linarith
    calc full - activeEnergy p x S ≤ (1 - η) * (b * D) ^ 2 + η * ((1 - b) * D) ^ 2 := hfin
      _ = tailFactor η * D ^ 2 := by unfold tailFactor; dsimp only [b]; ring

/-- Kernel-checked rank cap: any Gram matrix `Bᵀ B` whose factor `B : Matrix (Fin m) (Fin d) ℝ`
satisfies `Bᵀ x = 0` for a nonzero `x` has rank strictly less than `m`. -/
theorem rankCap {m d : ℕ} (B : Matrix (Fin m) (Fin d) ℝ) (x : Fin m → ℝ)
    (hx : x ≠ 0) (hk : Bᵀ *ᵥ x = 0) : (Bᵀ * B).rank < m := by
  have hnull := Bᵀ.mulVecLin.finrank_range_add_finrank_ker
  rw [Module.finrank_pi, Fintype.card_fin] at hnull
  have hker : 1 ≤ Module.finrank ℝ (LinearMap.ker Bᵀ.mulVecLin) :=
    Submodule.one_le_finrank_iff.mpr fun he => by
      have hw : x ∈ LinearMap.ker Bᵀ.mulVecLin := hk; rw [he] at hw; exact hx hw
  exact lt_of_le_of_lt (Matrix.rank_mul_le_left _ _) (by unfold Matrix.rank; omega)

/-- Active Fisher factor matrix `B_S(i, j) = √(p_{e i}) · (W_{e i, j} - μ_{S, j})` for an `m`-element support `e`. -/
def activeFactor {m : ℕ} (p : RVec v) (W : Rect v d) (e : Fin m ↪ Fin v) : Rect m d :=
  let S := univ.image e
  Matrix.of fun i j => Real.sqrt (p (e i)) * (W (e i) j - activeMean p (fun k => W k j) S)

/-- Rank bound `rank(B_Sᵀ B_S) < m` for any active Fisher factor on an `m`-element positive-mass support. -/
theorem activeFisherRank {m : ℕ} (p : RVec v) (W : Rect v d) (e : Fin m ↪ Fin v)
    (hp : ∀ i, 0 ≤ p i) (hs : 0 < activeMass p (univ.image e)) :
    ((activeFactor p W e)ᵀ * activeFactor p W e).rank < m := by
  let x : Fin m → ℝ := fun i => Real.sqrt (p (e i))
  have hx : x ≠ 0 := by
    intro h0
    have hzero : activeMass p (univ.image e) = 0 := by
      unfold activeMass
      rw [sum_image (fun a _ b _ h => e.injective h)]
      refine sum_eq_zero fun i _ => ?_
      have hi : Real.sqrt (p (e i)) = 0 := congrFun h0 i
      have hsq : p (e i) = (Real.sqrt (p (e i))) ^ 2 := (Real.sq_sqrt (hp (e i))).symm
      rw [hsq, hi, zero_pow (by decide)]
    linarith
  have hk : (activeFactor p W e)ᵀ *ᵥ x = 0 := by
    funext j
    change ∑ i : Fin m, (Real.sqrt (p (e i)) * (W (e i) j - activeMean p (fun k => W k j) (univ.image e))) *
      Real.sqrt (p (e i)) = 0
    have hterm (i : Fin m) :
        (Real.sqrt (p (e i)) * (W (e i) j - activeMean p (fun k => W k j) (univ.image e))) *
          Real.sqrt (p (e i)) =
        p (e i) * W (e i) j - p (e i) * activeMean p (fun k => W k j) (univ.image e) := by
      rw [show Real.sqrt (p (e i)) * (W (e i) j - activeMean p (fun k => W k j) (univ.image e)) *
          Real.sqrt (p (e i)) = (Real.sqrt (p (e i)) * Real.sqrt (p (e i))) *
          (W (e i) j - activeMean p (fun k => W k j) (univ.image e)) by ring,
        Real.mul_self_sqrt (hp (e i))]
      ring
    simp_rw [hterm, sum_sub_distrib, ← sum_mul]
    have h1 : ∑ i : Fin m, p (e i) * W (e i) j = ∑ k ∈ univ.image e, p k * W k j :=
      (sum_image (f := fun k => p k * W k j) (fun a _ b _ h => e.injective h)).symm
    have h2 : ∑ i : Fin m, p (e i) = activeMass p (univ.image e) :=
      (sum_image (f := p) (fun a _ b _ h => e.injective h)).symm
    rw [h1, h2, activeMean, mul_div_cancel₀ _ hs.ne', sub_self]
  exact rankCap (activeFactor p W e) x hx hk

/-- Exact Gram/energy identity for the active Fisher factor on logit space (`W = 1`):
`∑_i (B_S u)_i² = activeEnergy p u (univ.image e)`. -/
theorem activeFactorEnergy {m : ℕ} (p : RVec v) (e : Fin m ↪ Fin v)
    (hp : ∀ i, 0 ≤ p i) (u : RVec v) :
    ∑ i : Fin m, ((activeFactor p (1 : Rect v v) e).mulVec u i) ^ 2 =
      activeEnergy p u (univ.image e) := by
  let S := univ.image e
  have hrow (i : Fin m) :
      (activeFactor p (1 : Rect v v) e).mulVec u i =
        Real.sqrt (p (e i)) * (u (e i) - activeMean p u S) := by
    change ∑ j : Fin v,
      (Real.sqrt (p (e i)) * ((1 : Rect v v) (e i) j - activeMean p (fun k => (1 : Rect v v) k j) S)) * u j =
      Real.sqrt (p (e i)) * (u (e i) - activeMean p u S)
    have h1 : ∀ j : Fin v,
        (Real.sqrt (p (e i)) * ((1 : Rect v v) (e i) j - activeMean p (fun k => (1 : Rect v v) k j) S)) * u j =
        Real.sqrt (p (e i)) * ((1 : Rect v v) (e i) j * u j - activeMean p (fun k => (1 : Rect v v) k j) S * u j) :=
      fun j => by ring
    simp_rw [h1, ← mul_sum, sum_sub_distrib]
    congr 1
    have hdelta : ∑ j : Fin v, (1 : Rect v v) (e i) j * u j = u (e i) := by
      rw [sum_eq_single_of_mem (e i) (mem_univ (e i)) (fun j _ hj => by simp [hj.symm])]
      simp
    have hmean : ∑ j : Fin v, activeMean p (fun k => (1 : Rect v v) k j) S * u j = activeMean p u S := by
      unfold activeMean
      have hdiv : ∀ j : Fin v,
          (∑ k ∈ S, p k * (1 : Rect v v) k j) / activeMass p S * u j =
          (∑ k ∈ S, p k * ((1 : Rect v v) k j * u j)) / activeMass p S := by
        intro j; rw [div_mul_eq_mul_div, sum_mul]
        congr 1; exact sum_congr rfl fun k _ => by ring
      simp_rw [hdiv, ← sum_div]
      congr 1
      rw [sum_comm]
      refine sum_congr rfl fun k _ => ?_
      have hk : ∑ j : Fin v, p k * ((1 : Rect v v) k j * u j) = p k * u k := by
        rw [← mul_sum, sum_eq_single_of_mem k (mem_univ k) (fun j _ hj => by simp [hj.symm])]
        simp
      exact hk
    rw [hdelta, hmean]
  simp_rw [hrow, mul_pow, Real.sq_sqrt (hp (e _))]
  unfold activeEnergy
  exact (sum_image (f := fun k => p k * (u k - activeMean p u S) ^ 2) (fun a _ b _ h => e.injective h)).symm

/-! ## Section 4 — Zero-Backprop Globally Optimal Multi-Step Fisher Ridge & Regret -/

/-- Exact square-root softmax Fisher factor `R_z` in logit space (`R_zᵀ R_z = Σ_{softmax(z)}`). -/
def root (z : RVec v) : Rect v v := DeepSeekV41.rootFisher z (1 : Rect v v)

/-- Exact energy identity `∑_j (R_z u)_j² = Var_{p_z}(u)` for the logit-space Fisher factor. -/
theorem rootEnergy (hv : 0 < v) (z u : RVec v) :
    ∑ i, ((root z).mulVec u i) ^ 2 = softmaxVar z u := by
  have h := DeepSeekV41.terminal_fisher_gram_eq hv z (1 : Rect v v) u
  rw [Matrix.one_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_transpose_mulVec] at h
  rw [h]; unfold dotProduct root
  refine sum_congr rfl fun i _ => by ring

/-- Stacked Fisher-whitened design matrix across `N` calibration contexts/horizons. -/
def design (z : Fin N → RVec v) (a : RVec N) (A : Fin N → Rect v d) : Rect (N * v) d :=
  Matrix.of fun b j =>
    let x := finProdFinEquiv.symm b
    Real.sqrt (a x.1) * (root (z x.1) * A x.1) x.2 j

/-- Stacked Fisher-whitened response vector across `N` calibration contexts/horizons. -/
def response (z : Fin N → RVec v) (a : RVec N) (y : Fin N → RVec v) : Rect (N * v) 1 :=
  Matrix.of fun b _ =>
    let x := finProdFinEquiv.symm b
    Real.sqrt (a x.1) * ((root (z x.1)).mulVec (y x.1)) x.2

/-- Exact multi-step Fisher-weighted proximal ridge objective in hidden/parameter space. -/
def fitCost (z : Fin N → RVec v) (a : RVec N) (A : Fin N → Rect v d)
    (y : Fin N → RVec v) (u : Rect 1 d) (μ : ℝ) (x : Rect 1 d) : ℝ :=
  (∑ i, a i * softmaxVar (z i) ((A i).mulVec (x 0) - y i)) + μ * frobSqRect (x - u)

/-- Exact whitening equivalence reducing `fitCost` to `ZeroBackprop.proxRidgeObj`. -/
theorem fitIdentity (hv : 0 < v) (z : Fin N → RVec v) (a : RVec N) (ha : ∀ i, 0 ≤ a i)
    (A : Fin N → Rect v d) (y : Fin N → RVec v) (u : Rect 1 d) (μ : ℝ) (x : Rect 1 d) :
    fitCost z a A y u μ x = proxRidgeObj (design z a A) (response z a y) u μ x := by
  unfold fitCost proxRidgeObj
  congr 1
  unfold frobSqRect frobInner
  have hsq : ∑ b : Fin (N * v), ∑ k : Fin 1, (design z a A * xᵀ - response z a y) b k *
      (design z a A * xᵀ - response z a y) b k =
      ∑ p : Fin N × Fin v, ((design z a A * xᵀ - response z a y) (finProdFinEquiv p) 0) ^ 2 := by
    simp only [Fintype.sum_unique, ← sq]
    exact (Equiv.sum_comp finProdFinEquiv _).symm
  rw [hsq, Fintype.sum_prod_type]
  refine sum_congr rfl fun i _ => ?_
  rw [← rootEnergy hv (z i) ((A i).mulVec (x 0) - y i), mul_sum]
  refine sum_congr rfl fun j _ => ?_
  have hentry : (design z a A * xᵀ - response z a y) (finProdFinEquiv (i, j)) 0 =
      Real.sqrt (a i) * ((root (z i)).mulVec ((A i).mulVec (x 0) - y i) j) := by
    rw [Matrix.sub_apply, Matrix.mul_apply]
    have hdes : ∑ k : Fin d, design z a A (finProdFinEquiv (i, j)) k * xᵀ k 0 =
        Real.sqrt (a i) * ((root (z i)).mulVec ((A i).mulVec (x 0)) j) := by
      simp only [design, Matrix.of_apply, Equiv.symm_apply_apply, Matrix.transpose_apply, mul_assoc, ← mul_sum]
      congr 1
      change ((root (z i) * A i) *ᵥ x 0) j = _
      rw [Matrix.mulVec_mulVec]
    have hres : response z a y (finProdFinEquiv (i, j)) 0 =
        Real.sqrt (a i) * ((root (z i)).mulVec (y i) j) := by
      simp only [response, Matrix.of_apply, Equiv.symm_apply_apply]
    rw [hdes, hres, ← mul_sub, Matrix.mulVec_sub, Pi.sub_apply]
  rw [hentry, mul_pow, Real.sq_sqrt (ha i)]

/-- Existence and uniqueness of the closed-form zero-backprop proximal ridge minimizer. -/
theorem exactSolve (X : Rect N d) (Y : Rect N 1) (u : Rect 1 d) {μ : ℝ} (hm : 0 < μ) :
    ∃! a : Rect 1 d, ∀ b, proxRidgeObj X Y u μ a ≤ proxRidgeObj X Y u μ b := by
  obtain ⟨a, ha, hu⟩ := (proximal_ridge_gram_posDef_invertible X Y u hm).2.2.2.2.2.2.2
  exact ⟨a, (proximal_ridge_normal_eq X Y u a hm).2.1.mpr ha,
    fun b hb => hu b ((proximal_ridge_normal_eq X Y u b hm).2.1.mp hb)⟩

/-- Zero-Backprop Fisher-Optimal Multi-Step MTP Theorem: for arbitrary positive ridge `μ > 0`,
`fitCost` has a unique global minimizer solvable in closed form without backbone backprop. -/
theorem multiFit (hv : 0 < v) (z : Fin N → RVec v) (a : RVec N) (ha : ∀ i, 0 ≤ a i)
    (A : Fin N → Rect v d) (y : Fin N → RVec v) (u : Rect 1 d) {μ : ℝ} (hm : 0 < μ) :
    ∃! x : Rect 1 d, ∀ b, fitCost z a A y u μ x ≤ fitCost z a A y u μ b := by
  simp_rw [fitIdentity hv z a ha]
  exact exactSolve _ _ _ hm

/-- Compressed active-logit Fisher proximal ridge objective using per-sample active supports `S i`. -/
def compressedCost (z : Fin N → RVec v) (a : RVec N) (A : Fin N → Rect v d)
    (y : Fin N → RVec v) (S : Fin N → Finset (Fin v)) (u : Rect 1 d) (μ : ℝ) (x : Rect 1 d) : ℝ :=
  (∑ i, a i * activeEnergy (softmaxVec (z i)) ((A i).mulVec (x 0) - y i) (S i)) +
    μ * frobSqRect (x - u)

/-- Stacked compressed active-Fisher design matrix built directly from `activeFactor` (row dimension `N * m`). -/
def compDesign {m : ℕ} (z : Fin N → RVec v) (a : RVec N) (A : Fin N → Rect v d)
    (e : Fin N → Fin m ↪ Fin v) : Rect (N * m) d :=
  Matrix.of fun b j =>
    let x := finProdFinEquiv.symm b
    Real.sqrt (a x.1) * (activeFactor (softmaxVec (z x.1)) (1 : Rect v v) (e x.1) * A x.1) x.2 j

/-- Stacked compressed active-Fisher response vector built directly from `activeFactor`. -/
def compResponse {m : ℕ} (z : Fin N → RVec v) (a : RVec N) (y : Fin N → RVec v)
    (e : Fin N → Fin m ↪ Fin v) : Rect (N * m) 1 :=
  Matrix.of fun b _ =>
    let x := finProdFinEquiv.symm b
    Real.sqrt (a x.1) * (activeFactor (softmaxVec (z x.1)) (1 : Rect v v) (e x.1)).mulVec (y x.1) x.2

/-- Exact whitening equivalence between `compressedCost` and `proxRidgeObj (compDesign ...) (compResponse ...)`. -/
theorem compFitIdentity {m : ℕ} (hv : 0 < v) (z : Fin N → RVec v) (a : RVec N) (ha : ∀ i, 0 ≤ a i)
    (A : Fin N → Rect v d) (y : Fin N → RVec v) (e : Fin N → Fin m ↪ Fin v)
    (u : Rect 1 d) (μ : ℝ) (x : Rect 1 d) :
    compressedCost z a A y (fun i => univ.image (e i)) u μ x =
      proxRidgeObj (compDesign z a A e) (compResponse z a y e) u μ x := by
  unfold compressedCost proxRidgeObj
  congr 1
  unfold frobSqRect frobInner
  have hsq : ∑ b : Fin (N * m), ∑ k : Fin 1, (compDesign z a A e * xᵀ - compResponse z a y e) b k *
      (compDesign z a A e * xᵀ - compResponse z a y e) b k =
      ∑ p : Fin N × Fin m, ((compDesign z a A e * xᵀ - compResponse z a y e) (finProdFinEquiv p) 0) ^ 2 := by
    simp only [Fintype.sum_unique, ← sq]
    exact (Equiv.sum_comp finProdFinEquiv _).symm
  rw [hsq, Fintype.sum_prod_type]
  refine sum_congr rfl fun i _ => ?_
  have hp : ∀ k, 0 ≤ softmaxVec (z i) k := fun k => (softmaxVec_pos hv (z i) k).le
  rw [← activeFactorEnergy (softmaxVec (z i)) (e i) hp ((A i).mulVec (x 0) - y i), mul_sum]
  refine sum_congr rfl fun j _ => ?_
  have hentry : (compDesign z a A e * xᵀ - compResponse z a y e) (finProdFinEquiv (i, j)) 0 =
      Real.sqrt (a i) * ((activeFactor (softmaxVec (z i)) (1 : Rect v v) (e i)).mulVec
        ((A i).mulVec (x 0) - y i) j) := by
    rw [Matrix.sub_apply, Matrix.mul_apply]
    have hdes : ∑ k : Fin d, compDesign z a A e (finProdFinEquiv (i, j)) k * xᵀ k 0 =
        Real.sqrt (a i) * ((activeFactor (softmaxVec (z i)) (1 : Rect v v) (e i)).mulVec
          ((A i).mulVec (x 0)) j) := by
      simp only [compDesign, Matrix.of_apply, Equiv.symm_apply_apply, Matrix.transpose_apply,
        mul_assoc, ← mul_sum]
      congr 1
      change ((activeFactor (softmaxVec (z i)) (1 : Rect v v) (e i) * A i) *ᵥ x 0) j = _
      rw [Matrix.mulVec_mulVec]
    have hres : compResponse z a y e (finProdFinEquiv (i, j)) 0 =
        Real.sqrt (a i) * ((activeFactor (softmaxVec (z i)) (1 : Rect v v) (e i)).mulVec (y i) j) := by
      simp only [compResponse, Matrix.of_apply, Equiv.symm_apply_apply]
    rw [hdes, hres, ← mul_sub, Matrix.mulVec_sub, Pi.sub_apply]
  rw [hentry, mul_pow, Real.sq_sqrt (ha i)]

/-- Constructive closed-form existence & uniqueness of the compressed active-Fisher proximal ridge minimizer
directly from `activeFactor` (requiring `O(m)` active rows per context instead of `O(v)`). -/
theorem compressedSolve {m : ℕ} (hv : 0 < v) (z : Fin N → RVec v) (a : RVec N) (ha : ∀ i, 0 ≤ a i)
    (A : Fin N → Rect v d) (y : Fin N → RVec v) (e : Fin N → Fin m ↪ Fin v)
    (u : Rect 1 d) {μ : ℝ} (hm : 0 < μ) :
    ∃! x : Rect 1 d, ∀ b,
      compressedCost z a A y (fun i => univ.image (e i)) u μ x ≤
      compressedCost z a A y (fun i => univ.image (e i)) u μ b := by
  simp_rw [compFitIdentity hv z a ha A y e]
  exact exactSolve _ _ _ hm

/-- End-to-end Shared-Basis MTP Zero-Backprop Fisher Ridge Theorem: directly constructs the unique
globally optimal shared-basis MTP matrix `B* : Rect r n` minimizing exact Fisher-weighted logit error
`∑_i a_i Var_{p_{z_i}}(predictLogits W b U B (feat i) (h i) - z_i) + μ ‖vec(B) - u‖_F²`. -/
theorem mtpMultiFit {r n : ℕ} (hv : 0 < v) (W : Rect v d) (b : RVec v) (U : Rect d r)
    (h : Fin N → RVec d) (feat : Fin N → RVec n) (z : Fin N → RVec v)
    (a : RVec N) (ha : ∀ i, 0 ≤ a i) (u : Rect 1 (r * n)) {μ : ℝ} (hm : 0 < μ) :
    ∃! B : Rect r n, ∀ B' : Rect r n,
      (∑ i, a i * softmaxVar (z i) (predictLogits W b U B (feat i) (h i) - z i)) +
        μ * frobSqRect (vecMat B - u) ≤
      (∑ i, a i * softmaxVar (z i) (predictLogits W b U B' (feat i) (h i) - z i)) +
        μ * frobSqRect (vecMat B' - u) := by
  let A : Fin N → Rect v (r * n) := fun i => mtpDesign W U (feat i)
  let y : Fin N → RVec v := fun i => z i - (lin W (h i) + b)
  obtain ⟨θ, hθ, huniq⟩ := multiFit hv z a ha A y u hm
  have hres (B : Rect r n) (i : Fin N) :
      predictLogits W b U B (feat i) (h i) - z i = (A i).mulVec ((vecMat B) 0) - y i := by
    rw [mtpPredictIdentity]; dsimp only [A, y]; abel
  have hinv (x : Rect 1 (r * n)) : vecMat (unvecMat (x 0)) = x := by
    ext i c
    have hi : i = 0 := Fin.eq_zero i
    subst hi
    simp only [vecMat, unvecMat, Matrix.of_apply, Prod.mk.eta, Equiv.apply_symm_apply]
  refine ⟨unvecMat (θ 0), ?_, ?_⟩
  · intro B'
    simp_rw [hres, hinv]
    exact hθ (vecMat B')
  · intro B' hB'
    have hvec : vecMat B' = θ := huniq (vecMat B') fun x => by
      have h1 := hB' (unvecMat (x 0))
      simp_rw [hres, hinv] at h1
      exact h1
    ext i j
    have hij := congrFun (congrFun hvec 0) (finProdFinEquiv (i, j))
    simp only [vecMat, unvecMat, Matrix.of_apply, Equiv.symm_apply_apply] at hij ⊢
    exact hij

/-- Compressed Shared-Basis MTP Zero-Backprop Fisher Ridge Theorem: directly constructs the unique
closed-form `B_S : Rect r n` from `activeFactor` supports `e i : Fin m ↪ Fin v`, with zero backbone backprop. -/
theorem mtpCompressedFit {r n m : ℕ} (hv : 0 < v) (W : Rect v d) (b : RVec v) (U : Rect d r)
    (h : Fin N → RVec d) (feat : Fin N → RVec n) (z : Fin N → RVec v)
    (a : RVec N) (ha : ∀ i, 0 ≤ a i) (e : Fin N → Fin m ↪ Fin v)
    (u : Rect 1 (r * n)) {μ : ℝ} (hm : 0 < μ) :
    ∃! B : Rect r n, ∀ B' : Rect r n,
      (∑ i, a i * activeEnergy (softmaxVec (z i))
          (predictLogits W b U B (feat i) (h i) - z i) (univ.image (e i))) +
        μ * frobSqRect (vecMat B - u) ≤
      (∑ i, a i * activeEnergy (softmaxVec (z i))
          (predictLogits W b U B' (feat i) (h i) - z i) (univ.image (e i))) +
        μ * frobSqRect (vecMat B' - u) := by
  let A : Fin N → Rect v (r * n) := fun i => mtpDesign W U (feat i)
  let y : Fin N → RVec v := fun i => z i - (lin W (h i) + b)
  obtain ⟨θ, hθ, huniq⟩ := compressedSolve hv z a ha A y e u hm
  have hres (B : Rect r n) (i : Fin N) :
      predictLogits W b U B (feat i) (h i) - z i = (A i).mulVec ((vecMat B) 0) - y i := by
    rw [mtpPredictIdentity]; dsimp only [A, y]; abel
  have hinv (x : Rect 1 (r * n)) : vecMat (unvecMat (x 0)) = x := by
    ext i c
    have hi : i = 0 := Fin.eq_zero i
    subst hi
    simp only [vecMat, unvecMat, Matrix.of_apply, Prod.mk.eta, Equiv.apply_symm_apply]
  refine ⟨unvecMat (θ 0), ?_, ?_⟩
  · intro B'
    simp_rw [hres, hinv]
    exact hθ (vecMat B')
  · intro B' hB'
    have hvec : vecMat B' = θ := huniq (vecMat B') fun x => by
      have h1 := hB' (unvecMat (x 0))
      simp_rw [hres, hinv] at h1
      exact h1
    ext i j
    have hij := congrFun (congrFun hvec 0) (finProdFinEquiv (i, j))
    simp only [vecMat, unvecMat, Matrix.of_apply, Equiv.symm_apply_apply] at hij ⊢
    exact hij

/-- A posteriori regret certificate for compressed active-logit Fisher regression:
`J_F(θ_S) - J_F(θ_*) ≤ ε(θ_S)` and `μ ‖θ_S - θ_*‖_F² ≤ ε(θ_S)` (small whenever `1 - activeMass p S`
is small and residual oscillations `D i` are bounded; note `D i = 0` yields `ε = 0` at any positive mass). -/
theorem compressedRegret (hv : 0 < v) (z : Fin N → RVec v) (a : RVec N) (ha : ∀ i, 0 ≤ a i)
    (A : Fin N → Rect v d) (y : Fin N → RVec v) (S : Fin N → Finset (Fin v))
    (hs : ∀ i, 0 < activeMass (softmaxVec (z i)) (S i))
    (u : Rect 1 d) {μ : ℝ} (hm : 0 < μ)
    (xOpt xSub : Rect 1 d)
    (hOpt : ∀ b, fitCost z a A y u μ xOpt ≤ fitCost z a A y u μ b)
    (hSub : ∀ b, compressedCost z a A y S u μ xSub ≤ compressedCost z a A y S u μ b)
    (c D : RVec N)
    (hd : ∀ i k, |((A i).mulVec (xSub 0) - y i) k - c i| ≤ D i / 2) :
    let eps := ∑ i, a i * tailFactor (1 - activeMass (softmaxVec (z i)) (S i)) * D i ^ 2
    fitCost z a A y u μ xSub - fitCost z a A y u μ xOpt ≤ eps ∧
    μ * frobSqRect (xSub - xOpt) ≤ eps := by
  intro eps
  have hle (x : Rect 1 d) : compressedCost z a A y S u μ x ≤ fitCost z a A y u μ x := by
    unfold compressedCost fitCost
    refine add_le_add (sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (ha i)) le_rfl
    have hsh := activeShiftMin (softmaxVec (z i)) ((A i).mulVec (x 0) - y i) (S i) (hs i).ne'
      (softmaxMean (z i) ((A i).mulVec (x 0) - y i))
    have hsub : ∑ k ∈ S i, softmaxVec (z i) k *
        (((A i).mulVec (x 0) - y i) k - softmaxMean (z i) ((A i).mulVec (x 0) - y i)) ^ 2 ≤
        softmaxVar (z i) ((A i).mulVec (x 0) - y i) :=
      sum_le_univ_sum_of_nonneg fun k => mul_nonneg (softmaxVec_pos hv (z i) k).le (sq_nonneg _)
    nlinarith [mul_nonneg (hs i).le (sq_nonneg (activeMean (softmaxVec (z i)) ((A i).mulVec (x 0) - y i) (S i) -
      softmaxMean (z i) ((A i).mulVec (x 0) - y i)))]
  have hgap : fitCost z a A y u μ xSub - compressedCost z a A y S u μ xSub ≤ eps := by
    unfold fitCost compressedCost eps
    have hsub_eq : (∑ i, a i * softmaxVar (z i) ((A i).mulVec (xSub 0) - y i)) -
        (∑ i, a i * activeEnergy (softmaxVec (z i)) ((A i).mulVec (xSub 0) - y i) (S i)) =
        ∑ i, a i * (softmaxVar (z i) ((A i).mulVec (xSub 0) - y i) -
          activeEnergy (softmaxVec (z i)) ((A i).mulVec (xSub 0) - y i) (S i)) := by
      rw [← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring
    have hsum_le : ∑ i : Fin N, a i * (softmaxVar (z i) ((A i).mulVec (xSub 0) - y i) -
        activeEnergy (softmaxVec (z i)) ((A i).mulVec (xSub 0) - y i) (S i)) ≤
        ∑ i : Fin N, a i * tailFactor (1 - activeMass (softmaxVec (z i)) (S i)) * D i ^ 2 := by
      refine sum_le_sum fun i _ => ?_
      have hp : ProbVec v (softmaxVec (z i)) := ⟨fun k => (softmaxVec_pos hv (z i) k).le, sum_softmaxVec_eq_one hv (z i)⟩
      have hsh := (activeFisherSharp (softmaxVec (z i)) ((A i).mulVec (xSub 0) - y i) (S i) hp (hs i) (c i) (D i) (hd i)).2
      rw [mul_assoc]
      exact mul_le_mul_of_nonneg_left hsh (ha i)
    linarith [hsub_eq, hsum_le]
  have hreg : fitCost z a A y u μ xSub - fitCost z a A y u μ xOpt ≤ eps := by
    have h1 := hSub xOpt
    have h2 := hle xOpt
    linarith
  refine ⟨hreg, ?_⟩
  have hpyth := (proximal_ridge_normal_eq (design z a A) (response z a y) u xOpt hm).1
    ((proximal_ridge_normal_eq (design z a A) (response z a y) u xOpt hm).2.1.mp
      (fun b => by simp_rw [← fitIdentity hv z a ha]; exact hOpt b)) xSub
  rw [← fitIdentity hv z a ha, ← fitIdentity hv z a ha] at hpyth
  have hnn : 0 ≤ frobSqRect (design z a A * (xSub - xOpt)ᵀ) := by
    unfold frobSqRect frobInner
    exact sum_nonneg fun _ _ => sum_nonneg fun _ _ => mul_self_nonneg _
  linarith

/-- True-KL regret certificate for compressed Fisher regression via the cubic Fisher remainder `osc³ / 24`. -/
theorem trueRegret (hv : 0 < v) (z : Fin N → RVec v) (a : RVec N) (ha : ∀ i, 0 ≤ a i)
    (A : Fin N → Rect v d) (y : Fin N → RVec v) (S : Fin N → Finset (Fin v))
    (hs : ∀ i, 0 < activeMass (softmaxVec (z i)) (S i))
    (u : Rect 1 d) {μ : ℝ} (hm : 0 < μ)
    (xSub xKL : Rect 1 d)
    (hSub : ∀ b, compressedCost z a A y S u μ xSub ≤ compressedCost z a A y S u μ b)
    (c D : RVec N)
    (hd : ∀ i k, |((A i).mulVec (xSub 0) - y i) k - c i| ≤ D i / 2) :
    let klObj := fun x : Rect 1 d =>
      (∑ i, a i * klSoftmax (z i) (z i + ((A i).mulVec (x 0) - y i))) + (μ / 2) * frobSqRect (x - u)
    let R := fun x : Rect 1 d =>
      (∑ i, a i * DeepSeekV41.osc hv ((A i).mulVec (x 0) - y i) ^ 3) / 24
    let eps := ∑ i, a i * tailFactor (1 - activeMass (softmaxVec (z i)) (S i)) * D i ^ 2
    klObj xSub - klObj xKL ≤ eps / 2 + R xSub + R xKL := by
  intro klObj R eps
  obtain ⟨xOpt, hOpt, _⟩ := multiFit hv z a ha A y u hm
  have hreg := (compressedRegret hv z a ha A y S hs u hm xOpt xSub hOpt hSub c D hd).1
  have hleOpt : fitCost z a A y u μ xOpt ≤ fitCost z a A y u μ xKL := hOpt xKL
  have hcub (x : Rect 1 d) : |klObj x - fitCost z a A y u μ x / 2| ≤ R x := by
    have hdiff : klObj x - fitCost z a A y u μ x / 2 =
        ∑ i, a i * (klSoftmax (z i) (z i + ((A i).mulVec (x 0) - y i)) -
          softmaxVar (z i) ((A i).mulVec (x 0) - y i) / 2) := by
      unfold klObj fitCost
      have hdiv : ((∑ i, a i * softmaxVar (z i) ((A i).mulVec (x 0) - y i)) + μ * frobSqRect (x - u)) / 2 =
          (∑ i, a i * softmaxVar (z i) ((A i).mulVec (x 0) - y i) / 2) + (μ / 2) * frobSqRect (x - u) := by
        rw [add_div, sum_div]; ring
      rw [hdiv]
      have hsub : (∑ i, a i * klSoftmax (z i) (z i + ((A i).mulVec (x 0) - y i))) -
          (∑ i, a i * softmaxVar (z i) ((A i).mulVec (x 0) - y i) / 2) =
          ∑ i, a i * (klSoftmax (z i) (z i + ((A i).mulVec (x 0) - y i)) -
            softmaxVar (z i) ((A i).mulVec (x 0) - y i) / 2) := by
        rw [← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring
      linarith
    rw [hdiff]
    calc |∑ i, a i * (klSoftmax (z i) (z i + ((A i).mulVec (x 0) - y i)) -
            softmaxVar (z i) ((A i).mulVec (x 0) - y i) / 2)|
        ≤ ∑ i, |a i * (klSoftmax (z i) (z i + ((A i).mulVec (x 0) - y i)) -
            softmaxVar (z i) ((A i).mulVec (x 0) - y i) / 2)| := abs_sum_le_sum_abs _ _
      _ = ∑ i, a i * |klSoftmax (z i) (z i + ((A i).mulVec (x 0) - y i)) -
            softmaxVar (z i) ((A i).mulVec (x 0) - y i) / 2| :=
          sum_congr rfl fun i _ => by rw [abs_mul, abs_of_nonneg (ha i)]
      _ ≤ ∑ i, a i * (DeepSeekV41.osc hv ((A i).mulVec (x 0) - y i) ^ 3 / 24) :=
          sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (fisherCubic hv (z i) _) (ha i)
      _ = R x := by unfold R; rw [sum_div]; exact sum_congr rfl fun i _ => by ring
  have h1 := (abs_le.mp (hcub xSub)).2
  have h2 := (abs_le.mp (hcub xKL)).1
  linarith

/-! ## Section 5 — Exact Forward-KL Convex Optimality & Damped Descent on Regularized KL -/

/-- Exact regularized forward-KL calibration objective over affine logits `b_i + A_i x`. -/
def klRidgeObj (z : Fin N → RVec v) (a : RVec N) (A : Fin N → Rect v d)
    (b : Fin N → RVec v) (u : RVec d) (lam : ℝ) (x : RVec d) : ℝ :=
  (∑ i, a i * klSoftmax (z i) (b i + (A i).mulVec x)) + (lam / 2) * ∑ j, (x j - u j) ^ 2

/-- Global quadratic upper bound on forward-KL step change `L(x + t δ) - L(x) ≤ -t G + t² C / 2`. -/
theorem tiltBound (hv : 0 < v) (z : Fin N → RVec v) (a : RVec N) (ha : ∀ i, 0 ≤ a i)
    (A : Fin N → Rect v d) (b : Fin N → RVec v) (u x dir : RVec d) {lam t : ℝ} (hlam : 0 ≤ lam) :
    let G := (∑ i, a i * ∑ k, (softmaxVec (z i) k - softmaxVec (b i + (A i).mulVec x) k) * (A i).mulVec dir k) -
      lam * ∑ j, (x j - u j) * dir j
    let C := lam * (∑ j, dir j ^ 2) + (∑ i, a i * DeepSeekV41.osc hv ((A i).mulVec dir) ^ 2) / 4
    klRidgeObj z a A b u lam (x + t • dir) - klRidgeObj z a A b u lam x ≤ -t * G + t ^ 2 * C / 2 := by
  intro G C
  have hstep (i : Fin N) : b i + (A i).mulVec (x + t • dir) = (b i + (A i).mulVec x) + t • (A i).mulVec dir := by
    rw [Matrix.mulVec_add, Matrix.mulVec_smul, add_assoc]
  have hosc (i : Fin N) : DeepSeekV41.osc hv (t • (A i).mulVec dir) = |t| * DeepSeekV41.osc hv ((A i).mulVec dir) := by
    let ne : (univ : Finset (Fin v)).Nonempty := ⟨⟨0, hv⟩, mem_univ _⟩
    let q := (A i).mulVec dir
    obtain ⟨j1, _, hj1⟩ := exists_mem_eq_sup' ne q
    obtain ⟨j2, _, hj2⟩ := exists_mem_eq_inf' ne q
    by_cases ht : 0 ≤ t
    · have hs : univ.sup' ne (t • q) = t * q j1 := le_antisymm
        (sup'_le _ _ fun k _ => mul_le_mul_of_nonneg_left (hj1 ▸ le_sup' q (mem_univ k)) ht) (le_sup' (t • q) (mem_univ j1))
      have hi : univ.inf' ne (t • q) = t * q j2 := le_antisymm
        (inf'_le (t • q) (mem_univ j2)) (le_inf' _ _ fun k _ => mul_le_mul_of_nonneg_left (hj2 ▸ inf'_le q (mem_univ k)) ht)
      unfold DeepSeekV41.osc; dsimp only; rw [hs, hi, hj1, hj2, abs_of_nonneg ht]; ring
    · have ht' : t ≤ 0 := le_of_not_ge ht
      have hs : univ.sup' ne (t • q) = t * q j2 := le_antisymm
        (sup'_le _ _ fun k _ => mul_le_mul_of_nonpos_left (hj2 ▸ inf'_le q (mem_univ k)) ht') (le_sup' (t • q) (mem_univ j2))
      have hi : univ.inf' ne (t • q) = t * q j1 := le_antisymm
        (inf'_le (t • q) (mem_univ j1)) (le_inf' _ _ fun k _ => mul_le_mul_of_nonpos_left (hj1 ▸ le_sup' q (mem_univ k)) ht')
      unfold DeepSeekV41.osc; dsimp only; rw [hs, hi, hj1, hj2, abs_of_nonpos ht']; ring
  have hkl (i : Fin N) :
      klSoftmax (z i) (b i + (A i).mulVec (x + t • dir)) - klSoftmax (z i) (b i + (A i).mulVec x) ≤
        -t * (∑ k, (softmaxVec (z i) k - softmaxVec (b i + (A i).mulVec x) k) * (A i).mulVec dir k) +
        t ^ 2 * DeepSeekV41.osc hv ((A i).mulVec dir) ^ 2 / 8 := by
    rw [hstep i, DeepSeekV41.kl_tilt_identity hv (z i) (b i + (A i).mulVec x) (t • (A i).mulVec dir)]
    have hcap := (DeepSeekV41.fisher_hoeffding_sandwich hv (b i + (A i).mulVec x) (t • (A i).mulVec dir)).2.trans (min_le_right _ _)
    rw [hosc i, mul_pow, sq_abs] at hcap
    have hlin : ∑ k, (softmaxVec (z i) k - softmaxVec (b i + (A i).mulVec x) k) * (t • (A i).mulVec dir) k =
        t * ∑ k, (softmaxVec (z i) k - softmaxVec (b i + (A i).mulVec x) k) * (A i).mulVec dir k := by
      rw [mul_sum]; exact sum_congr rfl fun k _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring
    linarith
  have hreg : (lam / 2) * (∑ j, ((x + t • dir) j - u j) ^ 2) - (lam / 2) * (∑ j, (x j - u j) ^ 2) =
      t * (lam * ∑ j, (x j - u j) * dir j) + t ^ 2 * (lam * ∑ j, dir j ^ 2) / 2 := by
    have hexp (j : Fin d) : ((x + t • dir) j - u j) ^ 2 - (x j - u j) ^ 2 =
        2 * t * ((x j - u j) * dir j) + t ^ 2 * dir j ^ 2 := by simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
    rw [← mul_sub, ← sum_sub_distrib]
    simp_rw [hexp, sum_add_distrib, ← mul_sum]
    ring
  have hsum := sum_le_sum fun i (_ : i ∈ univ) => mul_le_mul_of_nonneg_left (hkl i) (ha i)
  unfold klRidgeObj G C
  have hmul_sum : ∑ i, a i * (klSoftmax (z i) (b i + (A i).mulVec (x + t • dir)) - klSoftmax (z i) (b i + (A i).mulVec x)) =
      (∑ i, a i * klSoftmax (z i) (b i + (A i).mulVec (x + t • dir))) -
      (∑ i, a i * klSoftmax (z i) (b i + (A i).mulVec x)) := by
    rw [← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring
  have hrhs : ∑ i, a i * (-t * (∑ k, (softmaxVec (z i) k - softmaxVec (b i + (A i).mulVec x) k) * (A i).mulVec dir k) +
      t ^ 2 * DeepSeekV41.osc hv ((A i).mulVec dir) ^ 2 / 8) =
      -t * (∑ i, a i * ∑ k, (softmaxVec (z i) k - softmaxVec (b i + (A i).mulVec x) k) * (A i).mulVec dir k) +
      t ^ 2 * ((∑ i, a i * DeepSeekV41.osc hv ((A i).mulVec dir) ^ 2) / 4) / 2 := by
    simp_rw [mul_add, sum_add_distrib]
    congr 1
    · rw [mul_sum]; exact sum_congr rfl fun i _ => by ring
    · rw [← mul_div_assoc (t ^ 2), div_div, mul_sum, sum_div]; exact sum_congr rfl fun i _ => by ring
  have _ := hlam
  linarith

/-- Core Armijo/majorant strict descent lemma for any step `a > 0` satisfying `a · C ≤ G`. -/
theorem improveStep {G C a : ℝ} (hg : 0 < G) (ha : 0 < a) (hs : a * C ≤ G)
    (old new : ℝ) (h : new - old ≤ -a * G + a ^ 2 * C / 2) :
    new ≤ old - a * G / 2 ∧ new < old := by
  constructor <;> nlinarith [mul_le_mul_of_nonneg_left hs ha.le]

/-- Certified monotone descent of the regularized forward-KL objective `klRidgeObj` for any supplied
direction `dir` with `G > 0` and curvature `C > 0` at step `t = min 1 (G / C)` (note raw unregularized
KL may increase when `lam > 0`). -/
theorem dampedDecrease (hv : 0 < v) (z : Fin N → RVec v) (a : RVec N) (ha : ∀ i, 0 ≤ a i)
    (A : Fin N → Rect v d) (b : Fin N → RVec v) (u x dir : RVec d) {lam : ℝ} (hlam : 0 ≤ lam)
    (hG : 0 < (∑ i, a i * ∑ k, (softmaxVec (z i) k - softmaxVec (b i + (A i).mulVec x) k) * (A i).mulVec dir k) -
      lam * ∑ j, (x j - u j) * dir j)
    (hC : 0 < lam * (∑ j, dir j ^ 2) + (∑ i, a i * DeepSeekV41.osc hv ((A i).mulVec dir) ^ 2) / 4) :
    let G := (∑ i, a i * ∑ k, (softmaxVec (z i) k - softmaxVec (b i + (A i).mulVec x) k) * (A i).mulVec dir k) -
      lam * ∑ j, (x j - u j) * dir j
    let C := lam * (∑ j, dir j ^ 2) + (∑ i, a i * DeepSeekV41.osc hv ((A i).mulVec dir) ^ 2) / 4
    let step := min 1 (G / C)
    klRidgeObj z a A b u lam (x + step • dir) ≤ klRidgeObj z a A b u lam x - step * G / 2 ∧
    klRidgeObj z a A b u lam (x + step • dir) < klRidgeObj z a A b u lam x := by
  intro G C step
  have hstep_pos : 0 < step := lt_min zero_lt_one (div_pos hG hC)
  have hsc : step * C ≤ G := by
    calc step * C ≤ (G / C) * C := mul_le_mul_of_nonneg_right (min_le_right _ _) hC.le
      _ = G := div_mul_cancel₀ G hC.ne'
  exact improveStep hG hstep_pos hsc _ _ (tiltBound hv z a ha A b u x dir hlam)

/-- Global optimality and quadratic ridge-gap bound (`(lam / 2) ‖x - g‖₂²`, strictly convex for `0 < lam`)
for any stationary point of `klRidgeObj`. -/
theorem stationaryOptimal (hv : 0 < v) (z : Fin N → RVec v) (a : RVec N) (ha : ∀ i, 0 ≤ a i)
    (A : Fin N → Rect v d) (b : Fin N → RVec v) (g u : RVec d) {lam : ℝ} (hlam : 0 ≤ lam)
    (hstat : ∀ dir : RVec d,
      (∑ i, a i * softmaxMean (b i + (A i).mulVec g) ((A i).mulVec dir)) +
        lam * (∑ j, (g j - u j) * dir j) =
      ∑ i, a i * softmaxMean (z i) ((A i).mulVec dir)) :
    IsLeast {q : ℝ | ∃ x, q = klRidgeObj z a A b u lam x} (klRidgeObj z a A b u lam g) ∧
    ∀ x : RVec d, klRidgeObj z a A b u lam g + (lam / 2) * (∑ j, (x j - g j) ^ 2) ≤
      klRidgeObj z a A b u lam x :=
  Vocab.gainOptimalAffineRidge hv z a ha A b g u lam hlam hstat

/-! ## Section 6 — Prompt-Compiled FFN, Clamped-ReLU², MoE & Attention/Layer Pruning -/

/-- Pre-contraction SwiGLU hidden channel activation vector `SiLU(gate x) ⊙ up x`. -/
def acts (B : Feature d w) (x : RVec d) : RVec w :=
  fun i => swigluScalar (lin B.gate x i) (lin B.up x i)

/-- Mathematical masked SwiGLU reference restricting `acts B x` to channel indices `S ⊆ Fin w`. -/
def swigluSub (B : Feature d w) (S : Finset (Fin w)) (x : RVec d) : RVec d :=
  lin B.down (mask S (acts B x))

/-- Exact omitted-column factorization `A a - A (mask S a) = columns A Sᶜ (mask Sᶜ a)`. -/
theorem maskDiff (A : Rect d w) (S : Finset (Fin w)) (a : RVec w) :
    lin A a - lin A (mask S a) = lin (columns A Sᶜ) (mask Sᶜ a) := by
  rw [← map_sub]
  funext i
  change (A *ᵥ (a - mask S a)) i = (columns A Sᶜ *ᵥ mask Sᶜ a) i
  simp only [Matrix.mulVec, dotProduct]
  refine sum_congr rfl fun j _ => ?_
  by_cases h : j ∈ S <;> simp [mask, columns, h]

/-- Exact SwiGLU channel-pruning residual bound:
`‖swigluOut B x - swigluSub B S x‖₂ ≤ ‖W_{down,:,Sᶜ}‖_op · ‖acts_{Sᶜ}(x)‖₂`. -/
theorem swigluBound (B : Feature d w) (S : Finset (Fin w)) (x : RVec d) :
    eu (swigluOut B x - swigluSub B S x) ≤
      opNormRect (columns B.down Sᶜ) * eu (mask Sᶜ (acts B x)) := by
  have eq := maskDiff B.down S (acts B x)
  change swigluOut B x - swigluSub B S x = _ at eq
  rw [eq]
  exact opNormRect_mulVec_le (columns B.down Sᶜ) (WithLp.toLp 2 (mask Sᶜ (acts B x)))

/-- Dimension-reduced compiled SwiGLU `Feature d m` retaining only the `m` active channel indices
`e : Fin m ↪ Fin w` (`m × d`, `m × d`, `d × m` matrices; physical HBM load reduction requires a
packed/sparse runtime kernel materializing only those `m` rows and columns). -/
def compileFeature {m : ℕ} (B : Feature d w) (e : Fin m ↪ Fin w) : Feature d m where
  up := Matrix.of fun a j => B.up (e a) j
  gate := Matrix.of fun a j => B.gate (e a) j
  down := Matrix.of fun i a => B.down i (e a)

/-- Extensional output parity between dimension-reduced `compileFeature B e : Feature d m` and full-width
masked `swigluSub B (univ.image e)` (depending only on the `m` active channel slices). -/
theorem compileFeatureExact {m : ℕ} (B : Feature d w) (e : Fin m ↪ Fin w) (x : RVec d) :
    swigluOut (compileFeature B e) x = swigluSub B (univ.image e) x := by
  funext i
  change (∑ a : Fin m, (compileFeature B e).down i a *
      swigluScalar (((compileFeature B e).gate *ᵥ x) a) (((compileFeature B e).up *ᵥ x) a)) =
    ∑ k : Fin w, B.down i k * mask (univ.image e) (acts B x) k
  have hsub : ∑ k : Fin w, B.down i k * mask (univ.image e) (acts B x) k =
      ∑ k ∈ univ.image e, B.down i k * acts B x k := by
    rw [← Finset.sum_add_sum_compl (univ.image e)]
    have h0 : ∑ k ∈ (univ.image e)ᶜ, B.down i k * mask (univ.image e) (acts B x) k = 0 :=
      sum_eq_zero fun k hk => by simp [mask, mem_compl.mp hk]
    rw [h0, add_zero]
    exact sum_congr rfl fun k hk => by simp [mask, hk]
  rw [hsub, sum_image (fun a _ b _ h => e.injective h)]
  refine sum_congr rfl fun a _ => ?_
  rfl

/-- Per-stage residual error bound for dimension-reduced `compileFeature B e : Feature d m`
(bounding the single-stage SwiGLU defect that feeds the `EX04` propagation lemma `pathBudgetBound`). -/
theorem compileFeatureError {m : ℕ} (B : Feature d w) (e : Fin m ↪ Fin w) (x : RVec d) :
    eu (swigluOut B x - swigluOut (compileFeature B e) x) ≤
      opNormRect (columns B.down (univ.image e)ᶜ) * eu (mask (univ.image e)ᶜ (acts B x)) := by
  rw [compileFeatureExact]
  exact swigluBound B (univ.image e) x

/-- Parameter-count reduction of dimension-reduced `compileFeature B e`: matrix entry count `3 * d * m`
(`6 * d * m` BF16 bytes, strictly `< 6 * d * w` whenever `m < w`; physical HBM bandwidth savings require
a packed/sparse runtime kernel materializing only those `m` rows and columns). -/
theorem compileFeatureParams {d w m : ℕ} (h : m < w) (hd : 0 < d) :
    2 * (3 * d * m) < 2 * (3 * d * w) := by
  have h1 : 0 < 2 * (3 * d) := by omega
  have : 2 * (3 * d * m) = (2 * (3 * d)) * m := by ring
  have h2 : 2 * (3 * d * w) = (2 * (3 * d)) * w := by ring
  rw [this, h2]
  exact Nat.mul_lt_mul_of_pos_left h h1

/-- Construct a dimension-reduced `Stage.feature m (compileFeature B e) : Stage d b` from `B : Feature d w`
and active channel embedding `e : Fin m ↪ Fin w`. -/
def compileFeatureStage {b m : ℕ} (B : Feature d w) (e : Fin m ↪ Fin w) : Stage d b :=
  Stage.feature m (compileFeature B e)

/-- Exact stage-level output parity between `Stage.feature m (compileFeature B e)` and masked `swigluSub`. -/
theorem compileFeatureStageExact {b m : ℕ} (B : Feature d w) (e : Fin m ↪ Fin w) (x : RVec d) :
    swigluOut (compileFeature B e) x = swigluSub B (univ.image e) x ∧
    (compileFeatureStage (b := b) B e = Stage.feature m (compileFeature B e)) :=
  ⟨compileFeatureExact B e x, rfl⟩

/-- Exact zero-error FFN pruning when all omitted channels have zero gate or up projection. -/
theorem swigluZeroExact (B : Feature d w) (S : Finset (Fin w)) (x : RVec d)
    (hz : ∀ i ∈ Sᶜ, lin B.gate x i = 0 ∨ lin B.up x i = 0) :
    swigluSub B S x = swigluOut B x := by
  have h0 : mask Sᶜ (acts B x) = 0 := by
    funext i; unfold mask acts
    by_cases hi : i ∈ Sᶜ
    · rw [ite_eq_left hi]; rcases hz i hi with h | h <;> simp [h, swigluScalar, siluAct]
    · rw [ite_eq_right hi]; rfl
  have eq := maskDiff B.down S (acts B x)
  change swigluOut B x - swigluSub B S x = _ at eq
  rw [h0, map_zero] at eq; exact (sub_eq_zero.mp eq).symm

/-- Pre-contraction activation vector of an executable `Expert` (SwiGLU or Clamped-ReLU²). -/
def expertActs {sq : Bool} (F : Expert d w sq) (x : RVec d) : RVec w :=
  let y := lin F.up x
  if h : sq = false then let g := lin (F.gate h) x; fun i => swigluScalar (g i) (y i)
  else fun i => NemoChonkNano.clampedReLUSq 16 (y i)

/-- Mathematical masked `Expert` reference restricting `expertActs F x` to channels `S ⊆ Fin w`. -/
def expertSub {sq : Bool} (F : Expert d w sq) (S : Finset (Fin w)) (x : RVec d) : RVec d :=
  lin F.down (mask S (expertActs F x))

/-- Dimension-reduced compiled `Expert d m sq` retaining only the `m` active channels `e : Fin m ↪ Fin w`. -/
def compileExpert {sq : Bool} {m : ℕ} (F : Expert d w sq) (e : Fin m ↪ Fin w) : Expert d m sq where
  up := Matrix.of fun a j => F.up (e a) j
  gate := fun h => Matrix.of fun a j => F.gate h (e a) j
  down := Matrix.of fun i a => F.down i (e a)

/-- Exact execution parity between compact `compileExpert F e` and masked `expertSub F (univ.image e)`
for both SwiGLU (`sq = false`) and Clamped-ReLU² (`sq = true`, clamp `16`). -/
theorem compileExpertExact {sq : Bool} {m : ℕ} (F : Expert d w sq) (e : Fin m ↪ Fin w) (x : RVec d) :
    (compileExpert F e).run x = expertSub F (univ.image e) x := by
  funext i
  have hsub : expertSub F (univ.image e) x i = ∑ k ∈ univ.image e, F.down i k * expertActs F x k := by
    change ∑ k : Fin w, F.down i k * mask (univ.image e) (expertActs F x) k = _
    rw [← Finset.sum_add_sum_compl (univ.image e)]
    have h0 : ∑ k ∈ (univ.image e)ᶜ, F.down i k * mask (univ.image e) (expertActs F x) k = 0 :=
      sum_eq_zero fun k hk => by simp [mask, mem_compl.mp hk]
    rw [h0, add_zero]
    exact sum_congr rfl fun k hk => by simp [mask, hk]
  rw [hsub, sum_image (fun a _ b _ h => e.injective h)]
  cases sq with
  | false =>
    change ∑ a : Fin m, (compileExpert F e).down i a *
      swigluScalar (((compileExpert F e).gate rfl *ᵥ x) a) (((compileExpert F e).up *ᵥ x) a) = _
    refine sum_congr rfl fun a _ => ?_
    rfl
  | true =>
    change ∑ a : Fin m, (compileExpert F e).down i a *
      NemoChonkNano.clampedReLUSq 16 (((compileExpert F e).up *ᵥ x) a) = _
    refine sum_congr rfl fun a _ => ?_
    rfl

/-- Exact `Expert` channel-pruning residual bound covering both SwiGLU and Clamped-ReLU² (`C = 16`). -/
theorem expertBound {sq : Bool} (F : Expert d w sq) (S : Finset (Fin w)) (x : RVec d) :
    eu (F.run x - expertSub F S x) ≤
      opNormRect (columns F.down Sᶜ) * eu (mask Sᶜ (expertActs F x)) := by
  have eq := maskDiff F.down S (expertActs F x)
  change F.run x - expertSub F S x = _ at eq
  rw [eq]
  exact opNormRect_mulVec_le (columns F.down Sᶜ) (WithLp.toLp 2 (mask Sᶜ (expertActs F x)))

/-- Per-stage residual error bound for dimension-reduced `compileExpert F e : Expert d m sq`. -/
theorem compileExpertError {sq : Bool} {m : ℕ} (F : Expert d w sq) (e : Fin m ↪ Fin w) (x : RVec d) :
    eu (F.run x - (compileExpert F e).run x) ≤
      opNormRect (columns F.down (univ.image e)ᶜ) * eu (mask (univ.image e)ᶜ (expertActs F x)) := by
  rw [compileExpertExact]; exact expertBound F (univ.image e) x

/-- MoE routed-expert pruning & routing-shift decomposition (covering NemoChonk, DeepSeek, Flash, Canonical Hub). -/
theorem routedMixBound {m : ℕ} (D : Rect d r) (wFull wSub : RVec m) (fFull fSub : Fin m → RVec r) :
    eu (lin D (∑ j, wFull j • fFull j) - lin D (∑ j, wSub j • fSub j)) ≤
      opNormRect D * ((∑ j, |wFull j| * eu (fFull j - fSub j)) +
        ∑ j, |wFull j - wSub j| * eu (fSub j)) := by
  have hlin : lin D (∑ j, wFull j • fFull j) - lin D (∑ j, wSub j • fSub j) =
      lin D (∑ j, (wFull j • (fFull j - fSub j) + (wFull j - wSub j) • fSub j)) := by
    rw [← map_sub]; congr 1
    rw [← sum_sub_distrib]
    refine sum_congr rfl fun j _ => ?_
    funext k; simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
  rw [hlin]
  have hnorm : eu (lin D (∑ j, (wFull j • (fFull j - fSub j) + (wFull j - wSub j) • fSub j))) ≤
      opNormRect D * eu (∑ j, (wFull j • (fFull j - fSub j) + (wFull j - wSub j) • fSub j)) :=
    opNormRect_mulVec_le D (WithLp.toLp 2 (∑ j, (wFull j • (fFull j - fSub j) + (wFull j - wSub j) • fSub j)))
  refine hnorm.trans (mul_le_mul_of_nonneg_left ?_ (norm_nonneg _))
  have hsum : eu (∑ j, (wFull j • (fFull j - fSub j) + (wFull j - wSub j) • fSub j)) ≤
      ∑ j, eu (wFull j • (fFull j - fSub j) + (wFull j - wSub j) • fSub j) :=
    euSum univ _
  refine hsum.trans ?_
  rw [← sum_add_distrib]
  refine sum_le_sum fun j _ => (euTri _ _).trans ?_
  rw [euSmul, euSmul]

/-- Multi-head attention pruning + approximate-KV composition bound over retained head set `S`. -/
theorem headSubBound {H : ℕ} (O : Fin H → Rect d r) (yFull ySub : Fin H → RVec r) (S : Finset (Fin H)) :
    eu ((∑ h, lin (O h) (yFull h)) - ∑ h ∈ S, lin (O h) (ySub h)) ≤
      (∑ h ∈ Sᶜ, opNormRect (O h) * eu (yFull h)) +
      (∑ h ∈ S, opNormRect (O h) * eu (yFull h - ySub h)) := by
  have hsplit : (∑ h, lin (O h) (yFull h)) - ∑ h ∈ S, lin (O h) (ySub h) =
      (∑ h ∈ Sᶜ, lin (O h) (yFull h)) + ∑ h ∈ S, lin (O h) (yFull h - ySub h) := by
    rw [← Finset.sum_add_sum_compl S (fun h => lin (O h) (yFull h))]
    simp_rw [map_sub, sum_sub_distrib]; abel
  rw [hsplit]
  refine (euTri _ _).trans (add_le_add ?_ ?_)
  · exact (euSum Sᶜ (fun h => lin (O h) (yFull h))).trans
      (sum_le_sum fun h _ => opNormRect_mulVec_le (O h) (WithLp.toLp 2 (yFull h)))
  · exact (euSum S (fun h => lin (O h) (yFull h - ySub h))).trans
      (sum_le_sum fun h _ => opNormRect_mulVec_le (O h) (WithLp.toLp 2 (yFull h - ySub h)))

/-- Near-identity layer-skip residual bound: skipping a residual stage `x + Δ(x)` incurs defect `‖Δ(x)‖`. -/
theorem skipBound {x delta : RVec d} {eps : ℝ} (h : eu delta ≤ eps) :
    eu (x - (x + delta)) ≤ eps := by
  have hneg : x - (x + delta) = (-1 : ℝ) • delta := by funext i; simp
  rw [hneg, euSmul, abs_neg, abs_one, one_mul]
  exact h

/-! ## Section 7 — Prefill-to-Decode Sufficient Drift Envelopes & Path Propagation -/

/-- Witness that decode hidden state `x` lies within Euclidean distance `δ` of the prefill convex hull `conv(H)`. -/
structure DriftWitness (d P : ℕ) (H : Fin P → RVec d) (x : RVec d) (δ : ℝ) where
  /-- Nonnegative barycentric weights over prefill positions. -/
  coef : RVec P
  /-- Nonnegativity of every barycentric weight. -/
  positive : ∀ i, 0 ≤ coef i
  /-- Unit simplex normalization `∑ coef_i = 1`. -/
  mass : ∑ i, coef i = 1
  /-- Bounded Euclidean drift `‖x - ∑ coef_i H_i‖₂ ≤ δ`. -/
  close : eu (x - ∑ i, coef i • H i) ≤ δ

/-- Prefill-to-decode linear projection envelope: if `|⟨g, H_j⟩| ≤ G` across all prefill states,
then `|⟨g, x⟩| ≤ G + ‖g‖₂ · δ` for every decode state within drift `δ` of `conv(H)`. -/
theorem gateEnvelope {P : ℕ} (H : Fin P → RVec d) (x g : RVec d) (G δ : ℝ)
    (hw : DriftWitness d P H x δ) (hg : ∀ j, |dotProduct g (H j)| ≤ G) :
    |dotProduct g x| ≤ G + eu g * δ := by
  let y : RVec d := ∑ j, hw.coef j • H j
  have hsplit : dotProduct g x = dotProduct g y + dotProduct g (x - y) := by
    rw [dotProduct_sub]; ring
  have hy : |dotProduct g y| ≤ G := by
    have hlin : dotProduct g y = ∑ j, hw.coef j * dotProduct g (H j) := by
      simp only [y, dotProduct, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, mul_sum]
      rw [sum_comm]
      exact sum_congr rfl fun j _ => by exact sum_congr rfl fun k _ => by ring
    rw [hlin]
    calc |∑ j, hw.coef j * dotProduct g (H j)| ≤ ∑ j, |hw.coef j * dotProduct g (H j)| := abs_sum_le_sum_abs _ _
      _ = ∑ j, hw.coef j * |dotProduct g (H j)| := sum_congr rfl fun j _ => by rw [abs_mul, abs_of_nonneg (hw.positive j)]
      _ ≤ ∑ j, hw.coef j * G := sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hg j) (hw.positive j)
      _ = G := by rw [← sum_mul, hw.mass, one_mul]
  have he : |dotProduct g (x - y)| ≤ eu g * δ :=
    (dotAbsLeEu g (x - y)).trans (mul_le_mul_of_nonneg_left hw.close (euNonneg g))
  rw [hsplit]
  exact (abs_add_le _ _).trans (add_le_add hy he)

private theorem siluAbsLe (t : ℝ) : |siluAct t| ≤ |t| := by
  unfold siluAct
  have hden : (1 : ℝ) < 1 + Real.exp (-t) := by linarith [Real.exp_pos (-t)]
  rw [abs_div, abs_of_pos (by linarith : 0 < 1 + Real.exp (-t))]
  exact div_le_self (abs_nonneg t) hden.le

/-- Sufficient prefill-to-decode SwiGLU FFN pruning error envelope from bounded prefill gate/up envelopes and drift `δ`. -/
theorem swigluDriftEnvelope {P : ℕ} (B : Feature d w) (S : Finset (Fin w))
    (H : Fin P → RVec d) (x : RVec d) {δ : ℝ} (hw : DriftWitness d P H x δ)
    (G U : RVec w) (hG : ∀ i ∈ Sᶜ, ∀ j, |dotProduct (B.gate i) (H j)| ≤ G i)
    (hU : ∀ i ∈ Sᶜ, ∀ j, |dotProduct (B.up i) (H j)| ≤ U i) :
    eu (swigluOut B x - swigluSub B S x) ≤
      opNormRect (columns B.down Sᶜ) *
        Real.sqrt (∑ i ∈ Sᶜ, ((G i + eu (B.gate i) * δ) * (U i + eu (B.up i) * δ)) ^ 2) := by
  refine (swigluBound B S x).trans (mul_le_mul_of_nonneg_left ?_ (norm_nonneg _))
  have hsq : eu (mask Sᶜ (acts B x)) ^ 2 ≤
      ∑ i ∈ Sᶜ, ((G i + eu (B.gate i) * δ) * (U i + eu (B.up i) * δ)) ^ 2 := by
    rw [euSq]
    have hsplit : ∑ i, mask Sᶜ (acts B x) i ^ 2 = ∑ i ∈ Sᶜ, acts B x i ^ 2 := by
      rw [← Finset.sum_add_sum_compl Sᶜ]
      have h0 : ∑ i ∈ Sᶜᶜ, mask Sᶜ (acts B x) i ^ 2 = 0 :=
        sum_eq_zero fun i hi => by simp [mask, mem_compl.mp hi]
      rw [h0, add_zero]
      exact sum_congr rfl fun i hi => by simp [mask, hi]
    rw [hsplit]
    refine sum_le_sum fun i hi => ?_
    have hg := gateEnvelope H x (B.gate i) (G i) δ hw (hG i hi)
    have hu := gateEnvelope H x (B.up i) (U i) δ hw (hU i hi)
    have hact : |acts B x i| ≤ (G i + eu (B.gate i) * δ) * (U i + eu (B.up i) * δ) := by
      unfold acts swigluScalar
      rw [abs_mul]
      have h1 : |siluAct (lin B.gate x i)| ≤ G i + eu (B.gate i) * δ :=
        (siluAbsLe _).trans hg
      exact mul_le_mul h1 hu (abs_nonneg _) (le_trans (abs_nonneg _) h1)
    rw [← sq_abs (acts B x i)]
    exact pow_le_pow_left₀ (abs_nonneg _) hact 2
  calc eu (mask Sᶜ (acts B x)) = Real.sqrt (eu (mask Sᶜ (acts B x)) ^ 2) := (Real.sqrt_sq (euNonneg _)).symm
    _ ≤ Real.sqrt (∑ i ∈ Sᶜ, ((G i + eu (B.gate i) * δ) * (U i + eu (B.up i) * δ)) ^ 2) := Real.sqrt_le_sqrt hsq

/-- Exact correspondence between executable `Net` error trace `err` and `EX05` `pathError` when `err 0 = 0`. -/
theorem pathMatch (T S : Net d v L) (c : Context v) (t : ℕ)
    (he : err T S c t 0 = 0) (j : ℕ) (hj : j ≤ L) :
    err T S c t j = pathError (J T S c t) (defect T S c t) (remVec T S c t) j := by
  induction j with
  | zero => exact he
  | succ i ih => rw [EX04 T S c t i (by omega), ih (by omega), pathError]

/-- Recursive scalar error envelope `E_j` unrolling layerwise Jacobian gains `lam`, local defects `bd`, and remainders `br`. -/
def pathBudget (lam bd br : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | j + 1 => lam j * pathBudget lam bd br j + bd j + br j

/-- Inductive layerwise Euclidean propagation bound `‖err j‖₂ ≤ pathBudget lam bd br j`. -/
theorem pathBudgetBound (T S : Net d v L) (c : Context v) (t : ℕ)
    (lam bd br : ℕ → ℝ) (hlam : ∀ j < L, 0 ≤ lam j)
    (hJ : ∀ j < L, ∀ x : RVec d, eu (J T S c t j x) ≤ lam j * eu x)
    (hd : ∀ j < L, eu (defect T S c t j) ≤ bd j)
    (hr : ∀ j < L, eu (remVec T S c t j) ≤ br j)
    (he0 : err T S c t 0 = 0) (j : ℕ) (hj : j ≤ L) :
    eu (err T S c t j) ≤ pathBudget lam bd br j := by
  induction j with
  | zero => rw [he0, pathBudget]; unfold eu; simp
  | succ i ih =>
    rw [EX04 T S c t i (by omega), pathBudget]
    have h1 : eu (J T S c t i (err T S c t i) + defect T S c t i + remVec T S c t i) ≤
        eu (J T S c t i (err T S c t i)) + eu (defect T S c t i) + br i :=
      (euTri (J T S c t i (err T S c t i) + defect T S c t i) (remVec T S c t i)).trans
        (add_le_add (euTri (J T S c t i (err T S c t i)) (defect T S c t i)) (hr i (by omega)))
    have h2 := (hJ i (by omega) (err T S c t i)).trans
      (mul_le_mul_of_nonneg_left (ih (by omega)) (hlam i (by omega)))
    linarith [hd i (by omega)]

/-- End-to-end terminal logit & KL bound from layerwise `pathBudget` and output head norm. -/
theorem terminalSmoothKL (hv : 0 < v) (T S : Net d v L) (c : Context v) (t : ℕ)
    {Ehead Epath : ℝ}
    (hpath : eu (err T S c t L) ≤ Epath)
    (hhead : eu (outputDefect T S c t) ≤ Ehead) :
    eu (evalLogits S c t - evalLogits T c t) ≤ opNormRect T.head * Epath + Ehead ∧
    klSoftmax (evalLogits T c t) (evalLogits S c t) ≤ (opNormRect T.head * Epath + Ehead) ^ 2 / 4 := by
  have hdec : evalLogits S c t - evalLogits T c t = lin T.head (err T S c t L) + outputDefect T S c t := by
    unfold evalLogits err outputDefect evalHidden
    funext i; simp only [Pi.sub_apply, Pi.add_apply, map_sub, AddMonoidHom.sub_apply]; ring
  have hnorm : eu (evalLogits S c t - evalLogits T c t) ≤ opNormRect T.head * Epath + Ehead := by
    rw [hdec]
    exact (euTri (lin T.head (err T S c t L)) (outputDefect T S c t)).trans
      (add_le_add ((opNormRect_mulVec_le T.head (WithLp.toLp 2 (err T S c t L))).trans
        (mul_le_mul_of_nonneg_left hpath (norm_nonneg _))) hhead)
  refine ⟨hnorm, ?_⟩
  have hsm := centeredSmooth hv (evalLogits T c t) (evalLogits S c t - evalLogits T c t) 0
  have hadd : evalLogits T c t + (evalLogits S c t - evalLogits T c t) = evalLogits S c t := add_sub_cancel _ _
  rw [hadd] at hsm
  have hsum_eq : ∑ k, ((evalLogits S c t - evalLogits T c t) k - 0) ^ 2 =
      eu (evalLogits S c t - evalLogits T c t) ^ 2 := by
    rw [euSq]; exact sum_congr rfl fun k _ => by ring
  rw [hsum_eq] at hsm
  refine hsm.trans ?_
  have hsq : eu (evalLogits S c t - evalLogits T c t) ^ 2 ≤ (opNormRect T.head * Epath + Ehead) ^ 2 :=
    pow_le_pow_left₀ (euNonneg _) hnorm 2
  linarith

/-- Signed cross-stage Fisher terminal certificate preserving cancellation across pruning and MTP errors. -/
theorem terminalSignedFisher (hv : 0 < v) (z o : RVec v) {m : ℕ} (s : Fin m → RVec v)
    (R : ℝ) (hR : OneShotQwen35.diamLe ((∑ j, s j) + o) R) :
    klSoftmax z (z + ((∑ j, s j) + o)) ≤
      OneShotQwen35.phi R * (Real.sqrt (∑ j, ∑ k, OneShotQwen35.covar z (s j) (s k)) + Real.sqrt (softmaxVar z o)) ^ 2 :=
  OneShotQwen35.terminalCertificate hv z o s R (Real.sqrt (softmaxVar z o)) hR le_rfl

/-! ## Section 8 — Prompt-Scoped Vocabulary Slicing, OOV Bucket Chain & Escape Counterexamples -/

/-- Absolute continuity predicate: proposal `q` puts positive probability wherever target `p` does. -/
def supported (p q : RVec v) : Prop := ∀ i, 0 < p i → 0 < q i

/-- Support-aware extended forward KL in `WithTop ℝ`, assigning `⊤` whenever positive target mass is dropped. -/
def forwardCost (p q : RVec v) : WithTop ℝ :=
  letI := Classical.propDecidable
  if ∀ i, p i ≠ 0 → q i ≠ 0 then ↑(OneShotQwen35.divg p q) else ⊤

/-- Exactly renormalized softmax distribution supported on prompt vocabulary slice `S ⊆ Fin v`. -/
def sliced (S : Finset (Fin v)) (z : RVec v) : RVec v := restrictRow z S

/-- Every nonempty prompt vocabulary slice defines a valid `ProbVec`. -/
theorem slicedProb (hv : 0 < v) (S : Finset (Fin v)) (hs : S.Nonempty) (z : RVec v) :
    ProbVec v (sliced S z) := by
  have hden : 0 < ∑ j ∈ S, softmaxVec z j := sum_pos (fun j _ => softmaxVec_pos hv z j) hs
  constructor
  · intro i; unfold sliced restrictRow; split_ifs
    · exact (div_pos (softmaxVec_pos hv z i) hden).le
    · exact le_rfl
  · unfold sliced restrictRow
    rw [← Finset.sum_add_sum_compl S]
    have h0 : ∑ i ∈ Sᶜ, (if i ∈ S then softmaxVec z i / ∑ j ∈ S, softmaxVec z j else 0) = 0 :=
      sum_eq_zero fun i hi => by simp [mem_compl.mp hi]
    rw [h0, add_zero]
    have h1 : ∑ i ∈ S, (if i ∈ S then softmaxVec z i / ∑ j ∈ S, softmaxVec z j else 0) =
        ∑ i ∈ S, softmaxVec z i / ∑ j ∈ S, softmaxVec z j :=
      sum_congr rfl fun i hi => by simp [hi]
    rw [h1, ← sum_div, div_self hden.ne']

/-- Exact vocabulary slicing laws: `TV(p, q_S) = η`, `α(p, q_S) = 1 - η`, and `forwardCost p q_S = ⊤` whenever `η > 0`. -/
theorem slicedExact (hv : 0 < v) (S : Finset (Fin v)) (hs : S.Nonempty) (z : RVec v) :
    let p := softmaxVec z
    let q := sliced S z
    let η := ∑ i ∈ Sᶜ, p i
    tv p q = η ∧ overlap p q = 1 - η ∧ (0 < η → forwardCost p q = ⊤) := by
  intro p q η
  have hp1 : ∑ i, p i = 1 := sum_softmaxVec_eq_one hv z
  have hSmass : ∑ i ∈ S, p i = 1 - η := by
    have := Finset.sum_add_sum_compl S p; rw [hp1] at this; linarith
  have hqS (i : Fin v) (hi : i ∈ S) : q i = p i / (1 - η) := by
    unfold q sliced restrictRow; rw [ite_eq_left hi]; exact congrArg (p i / ·) hSmass
  have hqOut (i : Fin v) (hi : i ∈ Sᶜ) : q i = 0 := by
    unfold q sliced restrictRow; rw [ite_eq_right (mem_compl.mp hi)]
  have hSpos : 0 < 1 - η := by rw [← hSmass]; exact sum_pos (fun i _ => softmaxVec_pos hv z i) hs
  have hSle1 : 1 - η ≤ 1 := by
    have hη_nn : 0 ≤ η := sum_nonneg fun i _ => (softmaxVec_pos hv z i).le
    linarith
  have hle (i : Fin v) (hi : i ∈ S) : p i ≤ q i := by
    rw [hqS i hi, le_div_iff₀ hSpos]
    exact mul_le_of_le_one_right (softmaxVec_pos hv z i).le hSle1
  have htv : tv p q = η := by
    unfold tv
    rw [← Finset.sum_add_sum_compl S]
    have h1 : ∑ i ∈ S, |p i - q i| = ∑ i ∈ S, (q i - p i) :=
      sum_congr rfl fun i hi => by rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr (hle i hi))]
    have h2 : ∑ i ∈ Sᶜ, |p i - q i| = η :=
      sum_congr rfl fun i hi => by rw [hqOut i hi, sub_zero, abs_of_nonneg (softmaxVec_pos hv z i).le]
    have hqSum : ∑ i ∈ S, q i = 1 := by
      have htot := (slicedProb hv S hs z).2
      rw [← Finset.sum_add_sum_compl S] at htot
      have h0 : ∑ i ∈ Sᶜ, q i = 0 := sum_eq_zero fun i hi => hqOut i hi
      linarith
    rw [h1, h2, sum_sub_distrib, hqSum, hSmass]; ring
  have hov : overlap p q = 1 - η := by
    unfold overlap
    rw [← Finset.sum_add_sum_compl S]
    have h1 : ∑ i ∈ S, min (p i) (q i) = ∑ i ∈ S, p i := sum_congr rfl fun i hi => min_eq_left (hle i hi)
    have h2 : ∑ i ∈ Sᶜ, min (p i) (q i) = 0 :=
      sum_eq_zero fun i hi => by rw [hqOut i hi, min_eq_right (softmaxVec_pos hv z i).le]
    rw [h1, h2, add_zero, hSmass]
  refine ⟨htv, hov, fun hη => ?_⟩
  have hex : ∃ i ∈ Sᶜ, p i ≠ 0 := by
    by_contra hall; push Not at hall
    have : η = 0 := sum_eq_zero fun i hi => hall i hi
    linarith
  obtain ⟨i, hi, hpi⟩ := hex
  unfold forwardCost; rw [ite_eq_right]; exact fun hsupp => hsupp i hpi (hqOut i hi)

/-- Optimality of exact slicing: EVERY proposal `q` supported on `S` satisfies `α(p, q) ≤ 1 - η`. -/
theorem sliceOptimal (p q : RVec v) (S : Finset (Fin v)) (hp : ProbVec v p)
    (hsupp : ∀ i ∈ Sᶜ, q i = 0) : overlap p q ≤ 1 - ∑ i ∈ Sᶜ, p i := by
  have hSmass : ∑ i ∈ S, p i = 1 - ∑ i ∈ Sᶜ, p i := by
    have := Finset.sum_add_sum_compl S p; rw [hp.2] at this; linarith
  unfold overlap; rw [← Finset.sum_add_sum_compl S, ← hSmass]
  have h0 : ∑ i ∈ Sᶜ, min (p i) (q i) = 0 :=
    sum_eq_zero fun i hi => by rw [hsupp i hi, min_eq_right (hp.1 i)]
  rw [h0, add_zero]; exact sum_le_sum fun i _ => min_le_left _ _

/-- Combined acceptance lower bound for an approximate proposal `q` supported on prompt slice `S`:
`α(p, q) ≥ (1 - η) · (1 - TV(p_S, q))`, where `p_S` is the exact target conditioned on `S`. -/
theorem combinedSliceAccept (p q : RVec v) (S : Finset (Fin v))
    (hp : ProbVec v p) (hq : ProbVec v q) (hsupp : ∀ i ∈ Sᶜ, q i = 0)
    (hs : 0 < activeMass p S) :
    let a := activeMass p S
    let pS : RVec v := fun i => if i ∈ S then p i / a else 0
    a * (1 - tv pS q) ≤ overlap p q := by
  intro a pS
  have ha_le : a ≤ 1 := (sum_le_univ_sum_of_nonneg hp.1).trans hp.2.le
  have hpS : ProbVec v pS := by
    refine ⟨fun i => ?_, ?_⟩
    · dsimp only [pS]; split_ifs
      · exact div_nonneg (hp.1 i) hs.le
      · exact le_rfl
    rw [← Finset.sum_add_sum_compl S]
    have h0 : ∑ i ∈ Sᶜ, pS i = 0 := sum_eq_zero fun i hi => by simp [pS, mem_compl.mp hi]
    have h1 : ∑ i ∈ S, pS i = 1 := by
      have : ∑ i ∈ S, pS i = ∑ i ∈ S, p i / a := sum_congr rfl fun i hi => by simp [pS, hi]
      rw [this, ← sum_div]; exact div_self hs.ne'
    linarith
  have hov_eq : overlap pS q = 1 - tv pS q := by
    have hmin (i : Fin v) : 2 * min (pS i) (q i) = pS i + q i - |pS i - q i| := by
      rw [min_def]; split_ifs with h
      · rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr h)]; ring
      · rw [abs_of_nonneg (by linarith)]; ring
    have h2 : 2 * overlap pS q = (∑ i, pS i) + (∑ i, q i) - ∑ i, |pS i - q i| := by
      unfold overlap; rw [mul_sum]; simp_rw [hmin, sum_sub_distrib, sum_add_distrib]
    rw [hpS.2, hq.2] at h2; unfold tv; linarith
  rw [← hov_eq]
  unfold overlap; rw [mul_sum]
  refine sum_le_sum fun i _ => ?_
  by_cases hi : i ∈ S
  · have hpi : a * pS i = p i := by dsimp only [pS]; rw [ite_eq_left hi, mul_div_cancel₀ _ hs.ne']
    rw [le_min_iff]
    exact ⟨by calc a * min (pS i) (q i) ≤ a * pS i := mul_le_mul_of_nonneg_left (min_le_left _ _) hs.le
        _ = p i := hpi,
      calc a * min (pS i) (q i) ≤ a * q i := mul_le_mul_of_nonneg_left (min_le_right _ _) hs.le
        _ ≤ 1 * q i := mul_le_mul_of_nonneg_right ha_le (hq.1 i)
        _ = q i := one_mul _⟩
  · have h0 : q i = 0 := hsupp i (mem_compl.mpr hi)
    have h1 : pS i = 0 := by simp [pS, hi]
    rw [h0, h1, min_self, mul_zero, min_eq_right (hp.1 i)]

/-- Exact coarse-bucket KL chain rule via `UnifiedRep.partitionKLChain` for active-slice vs OOV partition. -/
theorem bucketKLChain (S : Finset (Fin v)) (p q : RVec v)
    (hs : S.Nonempty) (hsc : Sᶜ.Nonempty)
    (hp : OneShotQwen35.prob p) (hq : OneShotQwen35.prob q) :
    let ind : Fin v → Fin 2 := fun i => if i ∈ S then 0 else 1
    OneShotQwen35.divg p q =
      OneShotQwen35.divg (OneShotQwen35.mass ind p) (OneShotQwen35.mass ind q) +
        ∑ j, OneShotQwen35.mass ind p j * UnifiedRep.condCellKL ind p q j ∧
    OneShotQwen35.mass ind p 0 = activeMass p S ∧
    OneShotQwen35.mass ind p 1 = ∑ i ∈ Sᶜ, p i := by
  intro ind
  have hsurj : Function.Surjective ind := fun j => by
    fin_cases j
    · obtain ⟨i, hi⟩ := hs; exact ⟨i, by simp [ind, hi]⟩
    · obtain ⟨i, hi⟩ := hsc; exact ⟨i, by simp [ind, mem_compl.mp hi]⟩
  have h0 : OneShotQwen35.mass ind p 0 = activeMass p S := by
    unfold OneShotQwen35.mass OneShotQwen35.cell activeMass
    congr 1; ext i; simp [ind]
  have h1 : OneShotQwen35.mass ind p 1 = ∑ i ∈ Sᶜ, p i := by
    unfold OneShotQwen35.mass OneShotQwen35.cell
    congr 1; ext i; simp [ind]
  exact ⟨(UnifiedRep.partitionKLChain ind p q hsurj hp hq).1, h0, h1⟩

/-- Explicit Sub-Circuit Escape Counterexample A (unverified static FFN pruning on executable `Net 1 2 1`):
a single channel silent on every prefill token `j < t` is pruned via `compileFeature Bfull e0 : Feature 1 0`,
causing arbitrarily large KL divergence `> B` and TV distance `> 1 - ε` on a topic-shift token at `t`. -/
theorem ffnEscape (B ε : ℝ) (hε : 0 < ε) :
    ∃ (Bfull : Feature 1 1) (E W : Rect 2 1) (bias : RVec 2) (c : Context 2) (t : ℕ),
      let e0 : Fin 0 ↪ Fin 1 := ⟨Fin.elim0, fun a => a.elim0⟩
      let T : Net 1 2 1 := directNet 0 E ![Stage.feature 1 Bfull] W bias 1 true
      let S : Net 1 2 1 := directNet 0 E ![Stage.feature 0 (compileFeature Bfull e0)] W bias 1 true
      (∀ j < t, evalLogits T c j = evalLogits S c j) ∧ 0 < t ∧
      B < klSoftmax (evalLogits T c t) (evalLogits S c t) ∧
      1 - ε < tv (semantics T c t) (semantics S c t) := by
  let R : ℝ := max 1 (max B (1 / ε)) + 1
  have hR1 : 1 < R := by dsimp only [R]; linarith [le_max_left 1 (max B (1 / ε))]
  have hRB : B < R := by dsimp only [R]; linarith [le_trans (le_max_left B (1 / ε)) (le_max_right 1 _)]
  have hRε : 1 / ε < R := by dsimp only [R]; linarith [le_trans (le_max_right B (1 / ε)) (le_max_right 1 _)]
  have hsilu : 0 < siluAct 1 := by unfold siluAct; positivity
  let wD : ℝ := 2 / siluAct 1; let Bfull : Feature 1 1 := ⟨1, 1, Matrix.of fun _ _ => wD⟩
  let e0 : Fin 0 ↪ Fin 1 := ⟨Fin.elim0, fun a => a.elim0⟩
  let E : Rect 2 1 := Matrix.of fun i _ => if i.val = 0 then 0 else 1
  let W : Rect 2 1 := Matrix.of fun i _ => if i.val = 0 then R else -R; let bias : RVec 2 := ![-2 * R, 2 * R]
  let T : Net 1 2 1 := directNet 0 E ![Stage.feature 1 Bfull] W bias 1 true
  let S : Net 1 2 1 := directNet 0 E ![Stage.feature 0 (compileFeature Bfull e0)] W bias 1 true
  let c : Context 2 := fun j => if j = 0 then ⟨0, by decide⟩ else ⟨1, by decide⟩
  have hT0 : evalHidden T c 1 0 0 = 0 := by
    simp [T, c, directNet, evalHidden, evalRails, advance, mixStep, localStep, step, branch,
      ExecutableHub.swigluOut, Bfull, fullLex, Lexicon.mat, E, lin, Matrix.mulVec, dotProduct, swigluScalar, siluAct]
  have hS0 : evalHidden S c 1 0 0 = 0 := by
    simp [S, c, directNet, evalHidden, evalRails, advance, mixStep, localStep, step, branch,
      ExecutableHub.swigluOut, compileFeature, Bfull, fullLex, Lexicon.mat, E, lin]
  have hT1 : evalHidden T c 1 1 0 = 3 := by
    have h1 : evalHidden T c 1 1 0 = 1 + wD * swigluScalar 1 1 := by
      simp [T, c, directNet, evalHidden, evalRails, advance, mixStep, localStep, step, branch,
        ExecutableHub.swigluOut, Bfull, fullLex, Lexicon.mat, E, lin, Matrix.mulVec, dotProduct]
    rw [h1]; dsimp only [wD, swigluScalar]; field_simp [hsilu.ne']; ring
  have hS1 : evalHidden S c 1 1 0 = 1 := by
    simp [S, c, directNet, evalHidden, evalRails, advance, mixStep, localStep, step, branch,
      ExecutableHub.swigluOut, compileFeature, Bfull, fullLex, Lexicon.mat, E, lin]
  have hheqT : evalHidden T c 1 1 = fun _ => 3 := by funext a; fin_cases a; exact hT1
  have hheqS : evalHidden S c 1 1 = fun _ => 1 := by funext a; fin_cases a; exact hS1
  have hzT : evalLogits T c 1 = ![R, -R] := by
    funext k; unfold evalLogits; rw [hheqT]; fin_cases k <;>
      (simp [T, directNet, Net.head, fullLex, Lexicon.mat, W, bias, lin, Matrix.mulVec, dotProduct]; ring)
  have hzS : evalLogits S c 1 = ![-R, R] := by
    funext k; unfold evalLogits; rw [hheqS]; fin_cases k <;>
      (simp [S, directNet, Net.head, fullLex, Lexicon.mat, W, bias, lin, Matrix.mulVec, dotProduct]; ring)
  let eR := Real.exp R; let eN := Real.exp (-R)
  have heR_pos : 0 < eR := Real.exp_pos R; have heN_pos : 0 < eN := Real.exp_pos (-R)
  have hprod : eR * eN = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hsum_pos : 0 < eR + eN := add_pos heR_pos heN_pos
  have hcomm : eN + eR = eR + eN := add_comm _ _
  refine ⟨Bfull, E, W, bias, c, 1, ?_, Nat.zero_lt_one, ?_, ?_⟩
  · intro j hj
    have hj0 : j = 0 := by omega
    subst hj0
    have hEq : evalHidden T c 1 0 = evalHidden S c 1 0 := by funext a; fin_cases a; exact hT0.trans hS0.symm
    unfold evalLogits; rw [hEq]; rfl
  · rw [hzT, hzS]
    have hkl_eq : klSoftmax ![R, -R] ![-R, R] = 2 * R * ((eR - eN) / (eR + eN)) := by
      unfold klSoftmax softmaxVec; rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
      change eR / (eR + eN) * Real.log (eR / (eR + eN) / (eN / (eN + eR))) +
        eN / (eR + eN) * Real.log (eN / (eR + eN) / (eR / (eN + eR))) = _
      rw [hcomm, div_div_div_cancel_right₀ hsum_pos.ne', div_div_div_cancel_right₀ hsum_pos.ne',
        Real.log_div heR_pos.ne' heN_pos.ne', Real.log_div heN_pos.ne' heR_pos.ne',
        Real.log_exp, Real.log_exp]; ring
    rw [hkl_eq]
    have he2 : (2 : ℝ) < eR := by linarith [Real.add_one_le_exp R]
    have hrat : (1 / 2 : ℝ) < (eR - eN) / (eR + eN) := by
      rw [div_lt_div_iff₀ (by norm_num) hsum_pos]
      have : eN < 1 / 2 := by nlinarith
      linarith
    nlinarith
  · unfold semantics; rw [hzT, hzS]
    have hge : eN ≤ eR := Real.exp_le_exp.mpr (by linarith)
    have htv_eq : tv (softmaxVec ![R, -R]) (softmaxVec ![-R, R]) = (eR - eN) / (eR + eN) := by
      unfold tv softmaxVec; rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
      change (|eR / (eR + eN) - eN / (eN + eR)| + |eN / (eR + eN) - eR / (eN + eR)|) / 2 = _
      have habs2 : |eN / (eR + eN) - eR / (eR + eN)| = (eR - eN) / (eR + eN) := by
        rw [abs_sub_comm, ← sub_div, abs_of_nonneg (div_nonneg (sub_nonneg.mpr hge) hsum_pos.le)]
      rw [hcomm, habs2, ← sub_div, abs_of_nonneg (div_nonneg (sub_nonneg.mpr hge) hsum_pos.le)]; ring
    rw [htv_eq]
    have h2e : 2 * R < eR * eR := by
      have hle := Real.add_one_le_exp (2 * R)
      rw [show Real.exp (2 * R) = eR * eR by rw [two_mul, Real.exp_add]] at hle; linarith
    have hlt : 2 * eN / (eR + eN) < ε := by
      have h1 : 2 * eN < ε * (eR + eN) := by
        have hεR : 1 < R * ε := (div_lt_iff₀ hε).mp hRε
        have hmul : 2 < ε * (eR * eR) := by nlinarith
        have hdiv : 2 * eN < ε * eR := by nlinarith [mul_lt_mul_of_pos_right hmul heN_pos]
        nlinarith [mul_pos hε heN_pos]
      exact (div_lt_iff₀ hsum_pos).mpr h1
    have hident : 1 - (eR - eN) / (eR + eN) = 2 * eN / (eR + eN) := by field_simp [hsum_pos.ne']; ring
    linarith

/-- Explicit Sub-Circuit Escape Counterexample B (unverified static vocabulary slicing):
an out-of-slice target token carries probability `> 1 - ε`, forcing `TV > 1 - ε`, `α < ε`, and `forwardCost = ⊤`. -/
theorem vocabEscape {ε : ℝ} (hε : 0 < ε) :
    ∃ z : RVec 2,
      1 - ε < tv (softmaxVec z) (sliced {⟨1, by decide⟩} z) ∧
      overlap (softmaxVec z) (sliced {⟨1, by decide⟩} z) < ε ∧
      forwardCost (softmaxVec z) (sliced {⟨1, by decide⟩} z) = ⊤ := by
  obtain ⟨s, hs⟩ := needleRestrictEps ε hε
  refine ⟨![s, 0], ?_, ?_, ?_⟩
  · have hsym : tv (softmaxVec ![s, 0]) (sliced {⟨1, by decide⟩} ![s, 0]) =
        (∑ i, |restrictRow ![s, 0] {⟨1, by decide⟩} i - softmaxVec ![s, 0] i|) / 2 := by
      unfold tv sliced; congr 1; exact sum_congr rfl fun i _ => abs_sub_comm _ _
    rw [hsym]; exact hs
  · have hex := slicedExact (by decide : 0 < 2) {⟨1, by decide⟩} (by simp) ![s, 0]
    have hsym : tv (softmaxVec ![s, 0]) (sliced {⟨1, by decide⟩} ![s, 0]) =
        (∑ i, |restrictRow ![s, 0] {⟨1, by decide⟩} i - softmaxVec ![s, 0] i|) / 2 := by
      unfold tv sliced; congr 1; exact sum_congr rfl fun i _ => abs_sub_comm _ _
    linarith [hex.1, hex.2.1, hsym ▸ hs]
  · have hex := slicedExact (by decide : 0 < 2) {⟨1, by decide⟩} (by simp) ![s, 0]
    refine hex.2.2 ?_
    have h0 : (⟨0, by decide⟩ : Fin 2) ∈ ({⟨1, by decide⟩} : Finset (Fin 2))ᶜ := by decide
    exact sum_pos (fun i _ => softmaxVec_pos (by decide) ![s, 0] i) ⟨⟨0, by decide⟩, h0⟩

/-- Executable `Net 1 2 1` Vocabulary-Slicing Escape Counterexample: an actual executable network `T` whose
decode step `t = 1` concentrates probability `> 1 - ε` on out-of-slice token `0`, forcing `TV > 1 - ε`,
`overlap < ε`, and `forwardCost = ⊤` for static vocabulary slice `{1}`. -/
theorem vocabEscapeNet {ε : ℝ} (hε : 0 < ε) :
    ∃ (T : Net 1 2 1) (c : Context 2),
      1 - ε < tv (semantics T c 1) (sliced {⟨1, by decide⟩} (evalLogits T c 1)) ∧
      overlap (semantics T c 1) (sliced {⟨1, by decide⟩} (evalLogits T c 1)) < ε ∧
      forwardCost (semantics T c 1) (sliced {⟨1, by decide⟩} (evalLogits T c 1)) = ⊤ := by
  obtain ⟨s, hs⟩ := needleRestrictEps ε hε
  let B0 : Feature 1 0 := ⟨0, 0, 0⟩; let E : Rect 2 1 := Matrix.of fun i _ => if i.val = 0 then 0 else 1
  let W : Rect 2 1 := Matrix.of fun i _ => if i.val = 0 then s else 0; let bias : RVec 2 := ![0, 0]
  let T : Net 1 2 1 := directNet 0 E ![Stage.feature 0 B0] W bias 1 true
  let c : Context 2 := fun j => if j = 0 then ⟨0, by decide⟩ else ⟨1, by decide⟩
  have h1 : evalHidden T c 1 1 0 = 1 := by
    simp [T, c, directNet, evalHidden, evalRails, advance, mixStep, localStep, step, branch,
      ExecutableHub.swigluOut, B0, fullLex, Lexicon.mat, E, lin]
  have hheq : evalHidden T c 1 1 = fun _ => 1 := by funext a; fin_cases a; exact h1
  have hz : evalLogits T c 1 = ![s, 0] := by
    funext k; unfold evalLogits; rw [hheq]; fin_cases k <;>
      simp [T, directNet, Net.head, fullLex, Lexicon.mat, W, bias, lin, Matrix.mulVec, dotProduct]
  have hsem : semantics T c 1 = softmaxVec ![s, 0] := by unfold semantics; rw [hz]
  have hsym : tv (softmaxVec ![s, 0]) (sliced {⟨1, by decide⟩} ![s, 0]) =
      (∑ i, |restrictRow ![s, 0] {⟨1, by decide⟩} i - softmaxVec ![s, 0] i|) / 2 := by
    unfold tv sliced; congr 1; exact sum_congr rfl fun i _ => abs_sub_comm _ _
  have hex := slicedExact (by decide : 0 < 2) {⟨1, by decide⟩} (by simp) ![s, 0]
  refine ⟨T, c, by rw [hsem, hz, hsym]; exact hs, by rw [hsem, hz]; linarith [hex.1, hex.2.1, hsym ▸ hs], ?_⟩
  rw [hsem, hz]; refine hex.2.2 (sum_pos (fun i _ => softmaxVec_pos (by decide) ![s, 0] i) ⟨⟨0, by decide⟩, by decide⟩)

/-! ## Section 9 — Escape-Safe Self-Verifying Proposals & Adaptive Stateful Losslessness -/

/-- Unified residual-inclusive prompt-compiled + shared-basis MTP proposal kernel using exact
`predictLogits M.head M.bias U (B k) (f k u) (h k u)` and active vocabulary slice `S k u`. -/
def projectedQ (M : Net d v L) (U : Rect d r) (B : ℕ → Rect r n)
    (h : (k : ℕ) → (Fin k → Fin v) → RVec d)
    (f : (k : ℕ) → (Fin k → Fin v) → RVec n)
    (S : (k : ℕ) → (Fin k → Fin v) → Finset (Fin v)) : PrefixKernel v :=
  fun k u => sliced (S k u) (predictLogits M.head M.bias U (B k) (f k u) (h k u))

/-- Exact finite-horizon target distribution preservation for `projectedQ` even with zero-probability slices. -/
theorem projectedLaw (M : Net d v L) (U : Rect d r) (B : ℕ → Rect r n)
    (h : (k : ℕ) → (Fin k → Fin v) → RVec d)
    (f : (k : ℕ) → (Fin k → Fin v) → RVec n)
    (S : (k : ℕ) → (Fin k → Fin v) → Finset (Fin v))
    (hv : 0 < v) (hs : ∀ k u, (S k u).Nonempty)
    (P : PrefixKernel v) (hp : ∀ k u, ProbVec v (P k u))
    (K : ℕ) (w : Fin K → Fin v) :
    specJointLaw P (projectedQ M U B h f S) K w = targetJointLaw P K w :=
  jointLaw P _ hp (fun k u => slicedProb hv _ (hs k u) _) K w

/-- Adaptive stateful speculative tail probability allowing private drafter support `s : σ` to update on
accept (`yes`), bonus (`bonus`), and rejection+refresh (`no s rejected emitted`). -/
def stateTail {σ : Type} (P : PrefixKernel v) (Q : σ → PrefixKernel v)
    (yes bonus : σ → Fin v → σ) (no : σ → Fin v → Fin v → σ) (K : ℕ) :
    ℕ → σ → (k : ℕ) → (Fin k → Fin v) → List (Fin v) → ℝ
  | _, _, _, _, [] => 1
  | 0, s, k, u, i :: w => P k u i * stateTail P Q yes bonus no K K (bonus s i) (k + 1) (Fin.snoc u i) w
  | r + 1, s, k, u, i :: w =>
    let p := P k u
    let q := Q s k u
    q i * acceptProb p q i * stateTail P Q yes bonus no K r (yes s i) (k + 1) (Fin.snoc u i) w +
      (∑ j, (q j - q j * acceptProb p q j) *
        stateTail P Q yes bonus no K K (no s j i) (k + 1) (Fin.snoc u i) w) * residDist p q i

/-- Exact adaptive stateful losslessness: even when the prompt-compiled drafter mutates its support on every
rejection/escape event, EVERY finite-horizon emitted continuation matches the target distribution identically. -/
theorem stateExact {σ : Type} (P : PrefixKernel v) (Q : σ → PrefixKernel v)
    (yes bonus : σ → Fin v → σ) (no : σ → Fin v → Fin v → σ)
    (hp : ∀ k u, ProbVec v (P k u)) (hq : ∀ s k u, ProbVec v (Q s k u))
    (K r : ℕ) (s : σ) (k : ℕ) (u : Fin k → Fin v) (w : List (Fin v)) :
    stateTail P Q yes bonus no K r s k u w = targetTail P k u w := by
  induction w generalizing r s k with
  | nil => rfl
  | cons i w ih =>
    cases r with
    | zero => rw [stateTail, targetTail, ih]
    | succ r =>
      simp only [stateTail, targetTail, ih, ← sum_mul, sum_sub_distrib, (hq s k u).2,
        (recovery (hp k u) (hq s k u)).2.1]
      rw [mul_right_comm (1 - overlap _ _) _ _, ← add_mul]
      exact congrArg (· * _) (congrFun (lossless (hp k u) (hq s k u)) i)

/-! ## Section 10 — Generalized Sequential Acceptance & Emission Law -/

/-- Exact joint accepted-path mass of a `k`-token speculative prefix under arbitrary normalized kernels `(P, Q)`. -/
def pathMass (P Q : PrefixKernel v) : (k : ℕ) → (Fin k → Fin v) → ℝ
  | 0, _ => 1
  | k + 1, u =>
    let pre : Fin k → Fin v := fun i => u i.castSucc
    let y : Fin v := u (Fin.last k)
    pathMass P Q k pre * min (P k pre y) (Q k pre y)

/-- Total survival probability `S_k = ∑_u pathMass P Q k u` through speculative depth `k`. -/
def surv (P Q : PrefixKernel v) (k : ℕ) : ℝ := ∑ u : Fin k → Fin v, pathMass P Q k u

/-- Conditional step-`k` sequential acceptance ratio `S_{k+1} / S_k`. -/
def ratio (P Q : PrefixKernel v) (k : ℕ) : ℝ :=
  if surv P Q k = 0 then 0 else surv P Q (k + 1) / surv P Q k

/-- Expected emitted tokens per verification cycle `1 + ∑_{k < K} S_{k+1}` (incl. correction/bonus). -/
def yieldCount (P Q : PrefixKernel v) (K : ℕ) : ℝ := 1 + ∑ k ∈ range K, surv P Q (k + 1)

private theorem pathMassNonneg (P Q : PrefixKernel v)
    (hp : ∀ k u, ProbVec v (P k u)) (hq : ∀ k u, ProbVec v (Q k u)) :
    ∀ k u, 0 ≤ pathMass P Q k u
  | 0, _ => zero_le_one
  | k + 1, _u => mul_nonneg (pathMassNonneg P Q hp hq k _) (le_min ((hp k _).1 _) ((hq k _).1 _))

/-- Exact one-step survival recurrence `S_{k+1} = ∑_u A_k(u) · overlap(P_k(u), Q_k(u))`. -/
theorem survStep (P Q : PrefixKernel v) (k : ℕ) :
    surv P Q (k + 1) = ∑ u : Fin k → Fin v, pathMass P Q k u * overlap (P k u) (Q k u) := by
  let eqv : ((Fin k → Fin v) × Fin v) ≃ (Fin (k + 1) → Fin v) :=
    ⟨fun p => Fin.snoc p.1 p.2, fun w => (fun i => w i.castSucc, w (Fin.last k)),
     fun ⟨_, _⟩ => by ext i <;> simp [Fin.snoc_castSucc, Fin.snoc_last],
     fun w => by funext i; exact Fin.lastCases (by simp [Fin.snoc_last]) (fun j => by simp [Fin.snoc_castSucc]) i⟩
  unfold surv
  rw [← Fintype.sum_equiv eqv (fun p => pathMass P Q (k + 1) (eqv p)) (fun w => pathMass P Q (k + 1) w) (fun _ => rfl),
    Fintype.sum_prod_type]
  refine sum_congr rfl fun pre _ => ?_
  unfold overlap; rw [mul_sum]
  exact sum_congr rfl fun y _ => by simp only [pathMass, eqv, Equiv.coe_fn_mk, Fin.snoc_castSucc, Fin.snoc_last]

/-- Generalized sequential acceptance & geometric emission law for arbitrary normalized kernels (incl. hard vocab slices). -/
theorem emissionLaw (P Q : PrefixKernel v)
    (hp : ∀ k u, ProbVec v (P k u)) (hq : ∀ k u, ProbVec v (Q k u))
    (K : ℕ) {a : ℝ} (ha : 0 < a) (hb : a < 1)
    (hl : ∀ k < K, ∀ u, a ≤ overlap (P k u) (Q k u)) :
    (∀ k < K, a ≤ ratio P Q k ∧ ratio P Q k ≤ 1) ∧
    emitted K (ratio P Q) = yieldCount P Q K ∧
    (1 - a ^ (K + 1)) / (1 - a) ≤ yieldCount P Q K := by
  have hS0 : surv P Q 0 = 1 := by unfold surv; rw [Fintype.sum_unique]; rfl
  have hSpos : ∀ k ≤ K, a ^ k ≤ surv P Q k := by
    intro k; induction k with
    | zero => intro _; rw [pow_zero, hS0]
    | succ k ih =>
      intro hk
      rw [survStep, pow_succ]
      calc a ^ k * a ≤ surv P Q k * a := mul_le_mul_of_nonneg_right (ih (by omega)) ha.le
        _ = ∑ u : Fin k → Fin v, pathMass P Q k u * a := by unfold surv; rw [sum_mul]
        _ ≤ ∑ u : Fin k → Fin v, pathMass P Q k u * overlap (P k u) (Q k u) :=
          sum_le_sum fun u _ => mul_le_mul_of_nonneg_left (hl k (by omega) u) (pathMassNonneg P Q hp hq k u)
  have hSstep (k : ℕ) : surv P Q (k + 1) ≤ surv P Q k := by
    rw [survStep]; unfold surv
    refine sum_le_sum fun u _ => ?_
    have hov1 : overlap (P k u) (Q k u) ≤ 1 := by
      unfold overlap
      calc ∑ i, min (P k u i) (Q k u i) ≤ ∑ i, P k u i := sum_le_sum fun i _ => min_le_left _ _
        _ = 1 := (hp k u).2
    exact mul_le_of_le_one_right (pathMassNonneg P Q hp hq k u) hov1
  have hrat (k : ℕ) (hk : k < K) : a ≤ ratio P Q k ∧ ratio P Q k ≤ 1 := by
    have hpos : 0 < surv P Q k := lt_of_lt_of_le (pow_pos ha k) (hSpos k (by omega))
    unfold ratio; rw [ite_eq_right hpos.ne']
    refine ⟨(le_div_iff₀ hpos).mpr ?_, (div_le_one hpos).mpr (hSstep k)⟩
    rw [survStep]
    calc a * surv P Q k = ∑ u : Fin k → Fin v, pathMass P Q k u * a := by unfold surv; rw [mul_sum]; exact sum_congr rfl fun _ _ => mul_comm _ _
      _ ≤ ∑ u : Fin k → Fin v, pathMass P Q k u * overlap (P k u) (Q k u) :=
        sum_le_sum fun u _ => mul_le_mul_of_nonneg_left (hl k hk u) (pathMassNonneg P Q hp hq k u)
  have hprod : ∀ k < K, ∏ i ∈ range (k + 1), ratio P Q i = surv P Q (k + 1) := by
    intro k; induction k with
    | zero =>
      intro hk; rw [prod_range_one]; unfold ratio; rw [hS0, ite_eq_right one_ne_zero, div_one]
    | succ k ih =>
      intro hk
      rw [prod_range_succ, ih (by omega)]
      have hpos : 0 < surv P Q (k + 1) := lt_of_lt_of_le (pow_pos ha (k + 1)) (hSpos (k + 1) (by omega))
      unfold ratio; rw [ite_eq_right hpos.ne', mul_div_cancel₀ _ hpos.ne']
  have hem : emitted K (ratio P Q) = yieldCount P Q K := by
    unfold emitted yieldCount; congr 1
    exact sum_congr rfl fun k hk => hprod k (mem_range.mp hk)
  refine ⟨hrat, hem, ?_⟩
  rw [← hem]
  exact geometricFloor (ratio P Q) ha.le hb (fun k hk => (hrat k hk).1)

/-- Pinsker-to-emission bridge: any softmax proposal kernel with prefix KL `≤ κ` achieves
`yieldCount ≥ (1 - a^(K+1)) / (1 - a)` at `a = 1 - √(κ / 2)` whenever `0 < a < 1`. -/
theorem pinskerEmissionLaw (hv : 0 < v) (zP zQ : (k : ℕ) → (Fin k → Fin v) → RVec v)
    (K : ℕ) {κ : ℝ} (hκ : 0 < κ) (hκ2 : κ < 2)
    (hkl : ∀ k < K, ∀ u, klSoftmax (zP k u) (zQ k u) ≤ κ) :
    let P : PrefixKernel v := fun k u => softmaxVec (zP k u)
    let Q : PrefixKernel v := fun k u => softmaxVec (zQ k u)
    let a := 1 - Real.sqrt (κ / 2)
    (1 - a ^ (K + 1)) / (1 - a) ≤ yieldCount P Q K := by
  intro P Q a
  have hsq : Real.sqrt (κ / 2) < 1 := by
    rw [Real.sqrt_lt' zero_lt_one]; linarith
  have ha0 : 0 < a := by dsimp only [a]; linarith
  have ha1 : a < 1 := by
    have : 0 < Real.sqrt (κ / 2) := Real.sqrt_pos.mpr (by linarith)
    dsimp only [a]; linarith
  have hp : ∀ k u, ProbVec v (P k u) := fun k u => ⟨fun i => (softmaxVec_pos hv _ i).le, sum_softmaxVec_eq_one hv _⟩
  have hq : ∀ k u, ProbVec v (Q k u) := fun k u => ⟨fun i => (softmaxVec_pos hv _ i).le, sum_softmaxVec_eq_one hv _⟩
  have hov (k : ℕ) (hk : k < K) (u : Fin k → Fin v) : a ≤ overlap (P k u) (Q k u) := by
    have hpin := DeepSeekV41.pinsker_softmax_lower hv (zP k u) (zQ k u)
    have htv_sq : tv (P k u) (Q k u) ^ 2 ≤ κ / 2 := by
      have := hkl k hk u; unfold tv P Q at *; linarith
    have htv_le : tv (P k u) (Q k u) ≤ Real.sqrt (κ / 2) :=
      Real.le_sqrt_of_sq_le htv_sq
    have hov_eq : overlap (P k u) (Q k u) = 1 - tv (P k u) (Q k u) := by
      have hmin (i : Fin v) : 2 * min (P k u i) (Q k u i) = P k u i + Q k u i - |P k u i - Q k u i| := by
        rw [min_def]; split_ifs with h
        · rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr h)]; ring
        · rw [abs_of_nonneg (by linarith)]; ring
      have h2 : 2 * overlap (P k u) (Q k u) = (∑ i, P k u i) + (∑ i, Q k u i) - ∑ i, |P k u i - Q k u i| := by
        unfold overlap; rw [mul_sum]; simp_rw [hmin, sum_sub_distrib, sum_add_distrib]
      rw [(hp k u).2, (hq k u).2] at h2; unfold tv; linarith
    rw [hov_eq]; dsimp only [a]; linarith
  exact (emissionLaw P Q hp hq K ha0 ha1 hov).2.2

/-! ## Section 11 — Escape Detection, Zero-Extra-Weight-Read Refresh & Finite Mistake/Regime Bounds -/

/-- Online support refresh rule triggered upon rejection: `S_{n+1} = S_n ∪ A_n` on rejection, else `S_n`. -/
def refresh (S A : Finset (Fin w)) (rejected : Bool) : Finset (Fin w) :=
  if rejected then S ∪ A else S

/-- Support monotonicity under online refresh: `S ⊆ refresh S A rejected`. -/
theorem refreshMono (S A : Finset (Fin w)) (rejected : Bool) : S ⊆ refresh S A rejected := by
  cases rejected <;> simp [refresh]

/-- Capacity-respecting online refresh: promotes evidence `A` on rejection whenever `|S ∪ A| ≤ cap`,
otherwise retains `S`, permitting genuine support growth whenever `|S| < cap` while never exceeding `cap`. -/
def boundedRefresh (cap : ℕ) (S A : Finset (Fin w)) (rejected : Bool) : Finset (Fin w) :=
  if rejected ∧ (S ∪ A).card ≤ cap then S ∪ A else S

/-- Support monotonicity under capacity-respecting refresh: `S ⊆ boundedRefresh cap S A rejected`. -/
theorem boundedRefreshMono (cap : ℕ) (S A : Finset (Fin w)) (rejected : Bool) :
    S ⊆ boundedRefresh cap S A rejected := by
  unfold boundedRefresh
  split_ifs
  · exact subset_union_left
  · exact Subset.rfl

/-- Persistent capacity invariance under `boundedRefresh`: `|S| ≤ cap → |boundedRefresh cap S A rejected| ≤ cap`. -/
theorem boundedRefreshCard (cap : ℕ) (S A : Finset (Fin w)) (rejected : Bool) (hS : S.card ≤ cap) :
    (boundedRefresh cap S A rejected).card ≤ cap := by
  unfold boundedRefresh
  split_ifs with h
  · exact h.2
  · exact hS

/-- Total byte cost of a finite set of distinct physical read events `s`. -/
def readBytes {α : Type} (price : α → ℕ) (s : Finset α) : ℕ := ∑ i ∈ s, price i

/-- Incremental full-model weight-read bytes incurred by acquiring refresh evidence `A` alongside mandatory verify reads `V`. -/
def refreshExtraWeightBytes {α : Type} [DecidableEq α] (price : α → ℕ) (V A : Finset α) : ℕ :=
  readBytes price (V ∪ A) - readBytes price V

/-- Zero-Extra-Weight-Read Online Refresh Law: whenever refresh evidence `A` is a subset of the mandatory
full-model verification read events `V`, acquiring `A` incurs exactly `0` additional full-model weight-read bytes
(any auxiliary support-mask/index traffic is tracked separately in `CycleLedger.supportTraffic`). -/
theorem refreshFree {α : Type} [DecidableEq α] (price : α → ℕ) (V A : Finset α) (h : A ⊆ V) :
    refreshExtraWeightBytes price V A = 0 := by
  simp [refreshExtraWeightBytes, Finset.union_eq_left.mpr h]

/-- Concrete adaptive-refresh exactness: running `projectedQ` with a live nonempty active vocabulary support
`s : {S : Finset (Fin v) // S.Nonempty}` that grows monotonically via `refresh` on every rejection preserves
the target distribution `P` identically across every finite continuation. -/
theorem refreshStateExact (M : Net d v L) (U : Rect d r) (B : ℕ → Rect r n)
    (h : (k : ℕ) → (Fin k → Fin v) → RVec d)
    (f : (k : ℕ) → (Fin k → Fin v) → RVec n)
    (ev : Fin v → Fin v → Finset (Fin v))
    (hv : 0 < v) (P : PrefixKernel v) (hp : ∀ k u, ProbVec v (P k u))
    (K r0 : ℕ) (s0 : {S : Finset (Fin v) // S.Nonempty}) (k : ℕ)
    (u : Fin k → Fin v) (w : List (Fin v)) :
    let Q : {S : Finset (Fin v) // S.Nonempty} → PrefixKernel v :=
      fun s => projectedQ M U B h f (fun _ _ => s.1)
    let no : {S : Finset (Fin v) // S.Nonempty} → Fin v → Fin v → {S : Finset (Fin v) // S.Nonempty} :=
      fun s j i => ⟨refresh s.1 (ev j i) true, s.2.mono (refreshMono s.1 (ev j i) true)⟩
    stateTail P Q (fun s _ => s) (fun s _ => s) no K r0 s0 k u w = targetTail P k u w := by
  intro Q no
  exact stateExact P Q (fun s _ => s) (fun s _ => s) no hp
    (fun s k' u' => slicedProb hv _ s.2 _) K r0 s0 k u w

/-- Conditional-hazard escape survival decay: for ANY survival probability sequence `S : ℕ → ℝ`
with `S 0 = 1` and conditional first-detection hazard recurrence `S (k + 1) = S k * (1 - r k)`
(where `r k = P(detect_k | survive_{<k}) ∈ [γ, 1]`, requiring NO independence across steps),
survival through `n` opportunities satisfies `S n = ∏_{k < n} (1 - r k) ≤ (1 - γ)ⁿ`. -/
theorem detectionFailureDecay {γ : ℝ} (_hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1) (n : ℕ) (S r : ℕ → ℝ) (hS0 : S 0 = 1)
    (hrec : ∀ k < n, S (k + 1) = S k * (1 - r k)) (hr : ∀ k < n, γ ≤ r k ∧ r k ≤ 1) :
    S n = ∏ k ∈ range n, (1 - r k) ∧ S n ≤ (1 - γ) ^ n := by
  have heq : S n = ∏ k ∈ range n, (1 - r k) := by
    induction n with
    | zero => simpa using hS0
    | succ k ih => rw [hrec k (Nat.lt_succ_self k), prod_range_succ, ih (fun j hj => hrec j (Nat.lt_succ_of_lt hj)) (fun j hj => hr j (Nat.lt_succ_of_lt hj))]
  have hprod : ∏ k ∈ range n, (1 - r k) ≤ (1 - γ) ^ n := by
    clear heq hrec hS0 S
    induction n with
    | zero => simp
    | succ k ih =>
      have hk := hr k (Nat.lt_succ_self k)
      rw [prod_range_succ, pow_succ]
      exact mul_le_mul (ih (fun j hj => hr j (Nat.lt_succ_of_lt hj))) (by linarith) (by linarith) (pow_nonneg (by linarith) k)
  exact ⟨heq, heq ▸ hprod⟩

/-- Conditional Finite-Step Support-Expansion Mistake Bound: across any horizon `T`, if every counted
support-expanding escape step promotes at least `m > 0` novel channels inside `Fin n`, then
`m · (# escapes) + |X 0| ≤ |X T| ≤ n` and `# escapes ≤ (n - |X 0|) / m`. -/
theorem mistakes (X : ℕ → Finset (Fin n)) (mono : Monotone X) {m : ℕ} (hm : 0 < m)
    (e : ℕ → Prop) [DecidablePred e] (T : ℕ) (grow : ∀ j < T, e j → m ≤ (X (j + 1) \ X j).card) :
    m * ((range T).filter e).card + (X 0).card ≤ (X T).card ∧ (X T).card ≤ n ∧
    ((range T).filter e).card ≤ (n - (X 0).card) / m := by
  have h1 : m * ((range T).filter e).card + (X 0).card ≤ (X T).card := by
    induction T with
    | zero => simp
    | succ k ih =>
      have hsub := mono (Nat.le_succ k)
      have hcard : (X (k + 1) \ X k).card + (X k).card = (X (k + 1)).card := by
        rw [card_sdiff_of_subset hsub]; exact Nat.sub_add_cancel (card_le_card hsub)
      have hprev := ih fun j hj => grow j (Nat.lt_succ_of_lt hj)
      rw [range_add_one, filter_insert]
      by_cases hk : e k
      · rw [ite_eq_left hk, card_insert_of_notMem (by simp)]
        have hgk := grow k (Nat.lt_succ_self k) hk
        have : m * (((range k).filter e).card + 1) = m * ((range k).filter e).card + m := by ring
        omega
      · rw [ite_eq_right hk]; omega
  have h2 : (X T).card ≤ n := (card_le_univ _).trans (by rw [Fintype.card_fin])
  have h3 : ((range T).filter e).card ≤ (n - (X 0).card) / m := by
    rw [Nat.le_div_iff_mul_le hm]; have := Nat.mul_comm ((range T).filter e).card m; omega
  exact ⟨h1, h2, h3⟩

/-- Amortized one-time repair overhead vanishes as `O(1 / T)` over decode length `T > 0`. -/
theorem amortizedRepair {n m T cR : ℕ} (hm : 0 < m) (hT : 0 < T)
    (X : ℕ → Finset (Fin n)) (mono : Monotone X) (e : ℕ → Prop) [DecidablePred e]
    (grow : ∀ j < T, e j → m ≤ (X (j + 1) \ X j).card) :
    (((range T).filter e).card * cR : ℝ) / (T : ℝ) ≤
      ((cR : ℝ) * ((n - (X 0).card : ℕ) : ℝ)) / ((m : ℝ) * (T : ℝ)) := by
  obtain ⟨h1, h2, _⟩ := mistakes X mono hm e T grow
  have hreal : (m : ℝ) * (((range T).filter e).card : ℝ) ≤ ((n - (X 0).card : ℕ) : ℝ) := by exact_mod_cast (by omega : m * ((range T).filter e).card ≤ n - (X 0).card)
  have hm_pos : (0 : ℝ) < m := Nat.cast_pos.mpr hm; have hT_pos : (0 : ℝ) < T := Nat.cast_pos.mpr hT
  rw [div_le_div_iff₀ hT_pos (mul_pos hm_pos hT_pos)]
  linarith [mul_le_mul_of_nonneg_right hreal (mul_nonneg (Nat.cast_nonneg cR) hT_pos.le)]

/-- Piecewise-stationary multi-regime stability: if each escape exposes and completely repairs its regime's
support `U (reg j)`, then `reg` is injective on escape steps (at most `1` escape per distinct regime!). -/
theorem regimeOnce {R : Type} (X : ℕ → Finset (Fin n)) (mono : Monotone X)
    (reg : ℕ → R) (U : R → Finset (Fin n)) (e : ℕ → Prop)
    (miss : ∀ j, e j → ¬ U (reg j) ⊆ X j) (repair : ∀ j, e j → U (reg j) ⊆ X (j + 1)) :
    Set.InjOn reg {j | e j} := fun i hi j hj hreg => by
  rcases lt_trichotomy i j with hlt | heq | hgt
  · exact False.elim (miss j hj (hreg ▸ (repair i hi).trans (mono (Nat.succ_le_of_lt hlt))))
  · exact heq
  · exact False.elim (miss i hi (hreg.symm ▸ (repair j hj).trans (mono (Nat.succ_le_of_lt hgt))))

/-- Recursive capacity-respecting adaptive support trajectory driven by `boundedRefresh cap`. -/
def refreshTraj (cap : ℕ) (S0 : Finset (Fin w)) (ev : ℕ → Finset (Fin w)) (rej : ℕ → Bool) :
    ℕ → Finset (Fin w)
  | 0 => S0
  | k + 1 => boundedRefresh cap (refreshTraj cap S0 ev rej k) (ev k) (rej k)

/-- Monotonicity of `refreshTraj` follows unconditionally from `boundedRefreshMono`. -/
theorem refreshTrajMono (cap : ℕ) (S0 : Finset (Fin w)) (ev : ℕ → Finset (Fin w)) (rej : ℕ → Bool) :
    Monotone (refreshTraj cap S0 ev rej) :=
  monotone_nat_of_le_succ fun k => boundedRefreshMono cap (refreshTraj cap S0 ev rej k) (ev k) (rej k)

/-- Persistent capacity invariance along `refreshTraj`: `|S0| ≤ cap → ∀ t, |refreshTraj cap S0 ev rej t| ≤ cap`. -/
theorem refreshTrajCard (cap : ℕ) (S0 : Finset (Fin w)) (ev : ℕ → Finset (Fin w)) (rej : ℕ → Bool)
    (h0 : S0.card ≤ cap) : ∀ t, (refreshTraj cap S0 ev rej t).card ≤ cap
  | 0 => h0
  | t + 1 => boundedRefreshCard cap _ _ _ (refreshTrajCard cap S0 ev rej h0 t)

/-- Exact prefix after emitting `emit 0, …, emit (t - 1)` from `(k0, u0)` via `Fin.snoc` (matches `stateTail`). -/
def execPrefix {k0 : ℕ} (u0 : Fin k0 → Fin v) (emit : ℕ → Fin v) : (t : ℕ) → Fin (k0 + t) → Fin v
  | 0 => u0
  | t + 1 => Fin.snoc (execPrefix u0 emit t) (emit t)

/-- Exact remaining-draft counter matching `stateTail` (`0 ↦ K`, `r + 1` accept `↦ r`, `r + 1` reject `↦ K`). -/
def execRem (K r0 : ℕ) (rej : ℕ → Bool) : ℕ → ℕ
  | 0 => r0
  | t + 1 => match execRem K r0 rej t with | 0 => K | r + 1 => if rej t then K else r

/-- Exact `stateTail`-branch realizability at step `t`: bonus (`rem = 0`, no refresh, `0 < p(emit t)`),
accept (`rem > 0`, `rej = false`, `0 < q(emit t) * acceptProb`), or reject+refresh (`rem > 0`, `rej = true`,
strictly positive rejection mass on `rejTok t` AND strictly positive residual probability on `emit t`). -/
def execStepValid (P : PrefixKernel v) (Q : Finset (Fin v) → PrefixKernel v)
    (X : ℕ → Finset (Fin v)) (K r0 k0 : ℕ) (u0 : Fin k0 → Fin v)
    (rejTok emit : ℕ → Fin v) (rej : ℕ → Bool) (t : ℕ) : Prop :=
  let u := execPrefix u0 emit t; let p := P (k0 + t) u; let q := Q (X t) (k0 + t) u
  match execRem K r0 rej t with
  | 0 => rej t = false ∧ 0 < p (emit t)
  | _ + 1 =>
    if rej t then 0 < q (rejTok t) - q (rejTok t) * acceptProb p q (rejTok t) ∧ 0 < residDist p q (emit t)
    else 0 < q (emit t) * acceptProb p q (emit t)

/-- Single-Trajectory Realizable Refresh Execution Law: ONE shared evidence map `ev : Fin v → Fin v → Finset (Fin v)`
and capacity-respecting `boundedRefresh cap` simultaneously drive (1) zero-extra-weight-read verification acquisition
(`(ev j i).image tagOf ⊆ V`), (2) exact adaptive-refresh `stateTail` preservation, (3) persistent `|X t| ≤ cap`,
(4) prefix-consistent (`Fin.snoc` `execPrefix`) & remaining-draft-consistent (`execRem`) positive-probability
rejection and residual emission on EVERY counted escape step `e j` (`j < T`) under `projectedQ` at `X j`,
and (5) `amortizedRepair` (`m > 0`) and `regimeOnce` on the ACTUAL `refreshTraj cap` trajectory `X`. -/
theorem refreshExecutionLaw {α R : Type} [DecidableEq α] (price : α → ℕ) (V : Finset α) (tagOf : Fin v → α)
    (M : Net d v L) (U : Rect d r) (B : ℕ → Rect r n)
    (h : (k : ℕ) → (Fin k → Fin v) → RVec d) (f : (k : ℕ) → (Fin k → Fin v) → RVec n)
    (cap : ℕ) (ev : Fin v → Fin v → Finset (Fin v)) (hev : ∀ j i, (ev j i).image tagOf ⊆ V) (hv : 0 < v)
    (P : PrefixKernel v) (hp : ∀ k u, ProbVec v (P k u))
    (s0 : {S : Finset (Fin v) // S.Nonempty ∧ S.card ≤ cap})
    (K r0 k0 : ℕ) (u0 : Fin k0 → Fin v) (rejTok emitTok : ℕ → Fin v) (rej : ℕ → Bool)
    {m T cR : ℕ} (hm : 0 < m) (hT : 0 < T) (e : ℕ → Prop) [DecidablePred e]
    (hvalid : ∀ t < T, execStepValid P (fun S => projectedQ M U B h f (fun _ _ => S))
      (refreshTraj cap s0.1 (fun t => ev (rejTok t) (emitTok t)) rej) K r0 k0 u0 rejTok emitTok rej t)
    (grow : ∀ j < T, e j →
      m ≤ (refreshTraj cap s0.1 (fun k => ev (rejTok k) (emitTok k)) rej (j + 1) \
           refreshTraj cap s0.1 (fun k => ev (rejTok k) (emitTok k)) rej j).card)
    (reg : ℕ → R) (Ureg : R → Finset (Fin v))
    (miss : ∀ j, e j → ¬ Ureg (reg j) ⊆ refreshTraj cap s0.1 (fun k => ev (rejTok k) (emitTok k)) rej j)
    (repair : ∀ j, e j → Ureg (reg j) ⊆ refreshTraj cap s0.1 (fun k => ev (rejTok k) (emitTok k)) rej (j + 1)) :
    let X := refreshTraj cap s0.1 (fun k => ev (rejTok k) (emitTok k)) rej
    (∀ j i, refreshExtraWeightBytes price V ((ev j i).image tagOf) = 0) ∧
    (∀ K' r0' k u w, stateTail P (fun s => projectedQ M U B h f (fun _ _ => s.1)) (fun s _ => s) (fun s _ => s)
      (fun s j i => ⟨boundedRefresh cap s.1 (ev j i) true,
        s.2.1.mono (boundedRefreshMono cap s.1 (ev j i) true),
        boundedRefreshCard cap s.1 (ev j i) true s.2.2⟩)
      K' r0' s0 k u w = targetTail P k u w) ∧
    (∀ t, (X t).card ≤ cap) ∧
    (∀ j < T, e j →
      let u := execPrefix u0 emitTok j; let p := P (k0 + j) u
      let q := projectedQ M U B h f (fun _ _ => X j) (k0 + j) u
      0 < execRem K r0 rej j ∧ rej j = true ∧
      0 < q (rejTok j) - q (rejTok j) * acceptProb p q (rejTok j) ∧ 0 < residDist p q (emitTok j)) ∧
    (((range T).filter e).card * cR : ℝ) / (T : ℝ) ≤
      ((cR : ℝ) * ((v - (X 0).card : ℕ) : ℝ)) / ((m : ℝ) * (T : ℝ)) ∧
    Set.InjOn reg {j | e j} := by
  refine ⟨fun j i => refreshFree price V ((ev j i).image tagOf) (hev j i),
    fun K' r0' k u w => stateExact P _ _ _ _ hp (fun s _ _ => slicedProb hv _ s.2.1 _) K' r0' s0 k u w,
    refreshTrajCard cap s0.1 _ rej s0.2.2, ?_,
    amortizedRepair hm hT _ (refreshTrajMono cap _ _ _) e grow,
    regimeOnce _ (refreshTrajMono cap _ _ _) reg Ureg e miss repair⟩
  intro j hj hej
  have hrej : rej j = true := by
    cases hr : rej j with
    | true => rfl
    | false =>
      have hg := grow j hj hej
      have hsame : refreshTraj cap s0.1 (fun k => ev (rejTok k) (emitTok k)) rej (j + 1) =
          refreshTraj cap s0.1 (fun k => ev (rejTok k) (emitTok k)) rej j := by
        simp [refreshTraj, boundedRefresh, hr]
      rw [hsame, Finset.sdiff_self, card_empty] at hg; omega
  have hvj := hvalid j hj
  cases hrem : execRem K r0 rej j with
  | zero => simp [execStepValid, hrem, hrej] at hvj
  | succ r => simp [execStepValid, hrem, hrej] at hvj; exact ⟨Nat.succ_pos r, hrej, sub_pos.mpr hvj.1, hvj.2⟩

/-! ## Section 12 — Complete Zero-Omission Physical HBM-Cycle Ledger & Exact Thresholds -/

/-- Complete zero-omission per-cycle HBM traffic ledger covering every draft, verify, and auxiliary byte category. -/
structure CycleLedger where
  /-- Active sub-network backbone weights read across all `K` draft steps. -/
  draftBackbone : ℕ
  /-- MTP head weights read across all `K` draft steps. -/
  draftMtp : ℕ
  /-- Input embedding row reads across draft steps. -/
  draftInput : ℕ
  /-- Prompt-scoped active vocabulary head reads across draft steps. -/
  draftOutput : ℕ
  /-- KV cache / summary reads across draft steps. -/
  draftKVRead : ℕ
  /-- Tentative KV cache writes across draft steps. -/
  draftKVWrite : ℕ
  /-- Active recurrent state reads across draft steps (for hybrid models). -/
  draftStateRead : ℕ
  /-- Active recurrent state writes across draft steps (for hybrid models). -/
  draftStateWrite : ℕ
  /-- Full-model backbone weights read during batched verification. -/
  verifyBackbone : ℕ
  /-- Input embedding row reads during batched verification (tied or untied). -/
  verifyInput : ℕ
  /-- Full LM head weights read during batched verification. -/
  verifyOutput : ℕ
  /-- Pooled KV / remote summary reads during batched verification. -/
  verifyKVRead : ℕ
  /-- Speculative KV writes for all `K + 1` verification positions. -/
  verifyKVWrite : ℕ
  /-- Recurrent state reads during batched verification. -/
  verifyStateRead : ℕ
  /-- Recurrent checkpoint state writes during batched verification (rollback-safe). -/
  verifyStateWrite : ℕ
  /-- Dyadic tree maintenance & closure traffic. -/
  treeMaintenance : ℕ
  /-- Online support mask / index refresh traffic. -/
  supportTraffic : ℕ
  /-- Intermediate activation read/write traffic. -/
  activationTraffic : ℕ
  /-- Residual sampling & verification distribution traffic. -/
  samplingTraffic : ℕ
  /-- Cache commit & recurrent rollback traffic. -/
  rollbackTraffic : ℕ
  /-- Graph buffers, dispatch metadata, and all other device transactions. -/
  otherTraffic : ℕ

/-- Total primary draft-phase HBM bytes in `L`. -/
def draftTraffic (L : CycleLedger) : ℕ :=
  L.draftBackbone + L.draftMtp + L.draftInput + L.draftOutput +
    L.draftKVRead + L.draftKVWrite + L.draftStateRead + L.draftStateWrite

/-- Total primary verification-phase HBM bytes in `L`. -/
def verifyTraffic (L : CycleLedger) : ℕ :=
  L.verifyBackbone + L.verifyInput + L.verifyOutput +
    L.verifyKVRead + L.verifyKVWrite + L.verifyStateRead + L.verifyStateWrite

/-- Total auxiliary HBM bytes in `L`. -/
def auxTraffic (L : CycleLedger) : ℕ :=
  L.treeMaintenance + L.supportTraffic + L.activationTraffic +
    L.samplingTraffic + L.rollbackTraffic + L.otherTraffic

/-- Complete HBM bytes of a verification cycle `draftTraffic + verifyTraffic + auxTraffic`. -/
def totalTraffic (L : CycleLedger) : ℕ :=
  draftTraffic L + verifyTraffic L + auxTraffic L

/-- Exhaustive tag classifying every physical device-memory transaction in an execution trace. -/
inductive TxTag where
  | draftBackbone | draftMtp | draftInput | draftOutput | draftKVRead | draftKVWrite | draftStateRead | draftStateWrite
  | verifyBackbone | verifyInput | verifyOutput | verifyKVRead | verifyKVWrite | verifyStateRead | verifyStateWrite
  | treeMaintenance | supportTraffic | activationTraffic | samplingTraffic | rollbackTraffic | otherTraffic
  deriving DecidableEq

/-- A single tagged physical HBM transaction event `(tag, bytes)`. -/
structure TxEvent where
  /-- Exact ledger category of this memory transaction. -/
  tag : TxTag
  /-- Physical byte count transferred across HBM. -/
  bytes : ℕ

private def sumTag (t : TxTag) (tr : List TxEvent) : ℕ :=
  (tr.map fun e => if e.tag = t then e.bytes else 0).sum

/-- Construct a `CycleLedger` deterministically by partitioning an exhaustive physical transaction trace `tr`. -/
def ledgerFromTrace (tr : List TxEvent) : CycleLedger :=
  ⟨sumTag .draftBackbone tr, sumTag .draftMtp tr, sumTag .draftInput tr, sumTag .draftOutput tr,
   sumTag .draftKVRead tr, sumTag .draftKVWrite tr, sumTag .draftStateRead tr, sumTag .draftStateWrite tr,
   sumTag .verifyBackbone tr, sumTag .verifyInput tr, sumTag .verifyOutput tr,
   sumTag .verifyKVRead tr, sumTag .verifyKVWrite tr, sumTag .verifyStateRead tr, sumTag .verifyStateWrite tr,
   sumTag .treeMaintenance tr, sumTag .supportTraffic tr, sumTag .activationTraffic tr,
   sumTag .samplingTraffic tr, sumTag .rollbackTraffic tr, sumTag .otherTraffic tr⟩

/-- Exact byte conservation: the sum of all ledger categories equals the total bytes of every transaction in `tr`. -/
theorem traceConservation (tr : List TxEvent) :
    totalTraffic (ledgerFromTrace tr) = (tr.map TxEvent.bytes).sum := by
  induction tr with
  | nil => rfl
  | cons e xs ih =>
    have hstep (t : TxTag) : sumTag t (e :: xs) = (if e.tag = t then e.bytes else 0) + sumTag t xs := rfl
    simp only [totalTraffic, draftTraffic, verifyTraffic, auxTraffic, ledgerFromTrace, hstep,
      List.map_cons, List.sum_cons] at ih ⊢
    cases e.tag <;> simp <;> omega

/-- Pool-charge multi-bank KV bound via Module #50 `physPool` when each frontier fits in `G_b ∪ E_{b,j}`. -/
theorem poolCharge {B m : ℕ} (F E : Fin B → Fin m → Cells) (G : Fin B → Cells)
    (price : Fin B → ℕ) (hcov : ∀ b j, F b j ⊆ G b ∪ E b j) :
    ∑ b : Fin B, price b * (physPool (F b)).card ≤
      ∑ b : Fin B, price b * ((G b).card + ∑ j : Fin m, (E b j).card) := by
  refine sum_le_sum fun b _ => Nat.mul_le_mul_left (price b) ?_
  have hsub : physPool (F b) ⊆ G b ∪ physPool (E b) := fun x hx => by
    obtain ⟨j, _, hj⟩ := mem_biUnion.mp hx
    rcases mem_union.mp (hcov b j hj) with hG | hE
    · exact mem_union_left _ hG
    · exact mem_union_right _ (mem_biUnion.mpr ⟨j, mem_univ j, hE⟩)
  calc (physPool (F b)).card ≤ (G b ∪ physPool (E b)).card := card_le_card hsub
    _ ≤ (G b).card + (physPool (E b)).card := card_union_le _ _
    _ ≤ (G b).card + ∑ j : Fin m, (E b j).card := Nat.add_le_add_left card_biUnion_le _

/-- Exact algebraic speedup threshold equivalence `τ < E · B / C ↔ τ · C < E · B`. -/
theorem threshold {B C E τ : ℝ} (hc : 0 < C) : τ < E * B / C ↔ τ * C < E * B := lt_div_iff₀ hc

/-- Exact matched-target crossover equivalence `F / B < E / A ↔ F · A < E · B`. -/
theorem crossoverIff {A B E F : ℝ} (ha : 0 < A) (hb : 0 < B) : F / B < E / A ↔ F * A < E * B := div_lt_div_iff₀ hb ha

/-- Exact active-weight fraction threshold for clearing speedup `τ` at cycle `K · ρ · W + Cfixed`. -/
theorem activeFractionThreshold {K : ℕ} {ρ W B Cfixed E τ : ℝ}
    (hK : 0 < (K : ℝ)) (hW : 0 < W) (hτ : 0 < τ) (hC : 0 < (K : ℝ) * ρ * W + Cfixed) :
    τ < E * B / ((K : ℝ) * ρ * W + Cfixed) ↔ ρ < (E * B / τ - Cfixed) / ((K : ℝ) * W) := by
  rw [threshold hC, lt_div_iff₀ (mul_pos hK hW)]
  constructor <;> intro h
  · have h1 : (K : ℝ) * ρ * W + Cfixed < E * B / τ := (lt_div_iff₀ hτ).mpr (by linarith)
    linarith
  · have h2 := (lt_div_iff₀ hτ).mp (by linarith : (K : ℝ) * ρ * W + Cfixed < E * B / τ)
    linarith

/-- Strict tokens-per-HBM-byte dominance over ANY comparator capped at `K + 1` emissions (even at 100% acceptance!). -/
theorem strictDominanceOfPerfectAlt {Esub Csub Ealt Calt : ℝ} (K : ℕ)
    (hCsub : 0 < Csub) (hCalt : 0 < Calt) (hAltCap : Ealt ≤ (K + 1 : ℝ))
    (hdom : (K + 1 : ℝ) * Csub < Esub * Calt) : Ealt / Calt < Esub / Csub := by
  rw [crossoverIff hCsub hCalt]; linarith [mul_le_mul_of_nonneg_right hAltCap hCsub.le]

/-- Canonical exhaustive 21-category physical transaction trace constructed from a `CycleLedger`. -/
def cycleTrace (L : CycleLedger) : List TxEvent :=
  [⟨.draftBackbone, L.draftBackbone⟩, ⟨.draftMtp, L.draftMtp⟩, ⟨.draftInput, L.draftInput⟩,
   ⟨.draftOutput, L.draftOutput⟩, ⟨.draftKVRead, L.draftKVRead⟩, ⟨.draftKVWrite, L.draftKVWrite⟩,
   ⟨.draftStateRead, L.draftStateRead⟩, ⟨.draftStateWrite, L.draftStateWrite⟩,
   ⟨.verifyBackbone, L.verifyBackbone⟩, ⟨.verifyInput, L.verifyInput⟩, ⟨.verifyOutput, L.verifyOutput⟩,
   ⟨.verifyKVRead, L.verifyKVRead⟩, ⟨.verifyKVWrite, L.verifyKVWrite⟩,
   ⟨.verifyStateRead, L.verifyStateRead⟩, ⟨.verifyStateWrite, L.verifyStateWrite⟩,
   ⟨.treeMaintenance, L.treeMaintenance⟩, ⟨.supportTraffic, L.supportTraffic⟩,
   ⟨.activationTraffic, L.activationTraffic⟩, ⟨.samplingTraffic, L.samplingTraffic⟩,
   ⟨.rollbackTraffic, L.rollbackTraffic⟩, ⟨.otherTraffic, L.otherTraffic⟩]

/-- Exact round-trip fidelity: `ledgerFromTrace (cycleTrace L) = L` and its byte sum equals `totalTraffic L`. -/
theorem cycleTraceLedger (L : CycleLedger) :
    ledgerFromTrace (cycleTrace L) = L ∧ ((cycleTrace L).map TxEvent.bytes).sum = totalTraffic L := by
  cases L
  refine ⟨?_, ?_⟩
  · simp [ledgerFromTrace, cycleTrace, sumTag]
  · rw [← traceConservation]
    simp [ledgerFromTrace, cycleTrace, sumTag]

/-! ## Section 13 — Concrete Physical Witnesses: Qwen2.5-7B & Qwen3.5-4B (Physical `q35` + Generic Hub) -/

/-- BF16 per-proposal active parameter byte count (active FFN + attn + rec + misc + 4096-slice+input + `d × 4d` MTP head). -/
def stepDraft (ff att rec misc d : ℕ) : ℕ :=
  2 * (ff + att + rec + misc + (4096 + 1) * d + 4 * d * d)

/-- Complete 4-proposal draft-phase HBM bytes (4× step weights + growing local KV reads + 4 KV writes + 8× draft state). -/
def draftBlock (w u s : ℕ) : ℕ := 4 * w + (4 * 272 + 6) * u + 4 * u + 8 * s

/-- Matched single-token serial baseline HBM bytes (weights + KV read + 1 KV write + 2× recurrent state). -/
def serialCost (w pool u s : ℕ) : ℕ := w + pool + u + 2 * s

/-- Complete 5-position batched verification HBM bytes (weights + 4 extra untied/tied input rows + pooled KV + 5 writes + 6× rollback-safe state). -/
def verifyCost (w d pool u s : ℕ) : ℕ := w + 8 * d + pool + 5 * u + 6 * s

/-- Feasibility-checked maximum integer auxiliary byte budget preserving strict speedup `> a / b` at
`E ≥ 40951 / 10000`; returns `none` whenever `a = 0` or `C` alone already violates `> a / b`. -/
def capExtraOpt (B C a b : ℕ) : Option ℕ :=
  let num := b * 40951 * B
  let den := 10000 * a
  if den = 0 ∨ num ≤ den * C then none
  else some ((num - 1) / den - C)

/-- Exact characterization of `capExtraOpt`: `some x` certifies `x` is the exact tight integer ceiling
satisfying `10000 * a * (C + x) < b * 40951 * B ≤ 10000 * a * (C + x + 1)`. -/
theorem capExtraOptSpec {B C a b x : ℕ} (ha : 0 < a) (h : capExtraOpt B C a b = some x) :
    10000 * a * (C + x) < b * 40951 * B ∧ b * 40951 * B ≤ 10000 * a * (C + x + 1) := by
  unfold capExtraOpt at h
  dsimp only at h
  split_ifs at h with hbad
  have hden : 0 < 10000 * a := by omega
  have hlt : 10000 * a * C < b * 40951 * B := by omega
  have hnum_pos : 1 ≤ b * 40951 * B := by omega
  have hx : x = (b * 40951 * B - 1) / (10000 * a) - C := Option.some.inj h.symm
  have hq_ge : C ≤ (b * 40951 * B - 1) / (10000 * a) := by
    rw [Nat.le_div_iff_mul_le hden]
    have : C * (10000 * a) = 10000 * a * C := Nat.mul_comm _ _
    omega
  have hCx : C + x = (b * 40951 * B - 1) / (10000 * a) := by omega
  have hdiv1 : 10000 * a * ((b * 40951 * B - 1) / (10000 * a)) ≤ b * 40951 * B - 1 :=
    Nat.mul_div_le (b * 40951 * B - 1) (10000 * a)
  have hdiv2 : b * 40951 * B - 1 < 10000 * a * ((b * 40951 * B - 1) / (10000 * a) + 1) := by
    have hm := Nat.div_add_mod (b * 40951 * B - 1) (10000 * a)
    have hmod := Nat.mod_lt (b * 40951 * B - 1) hden
    have : 10000 * a * ((b * 40951 * B - 1) / (10000 * a) + 1) =
        10000 * a * ((b * 40951 * B - 1) / (10000 * a)) + 10000 * a := by ring
    omega
  rw [hCx]; omega

/-- Concrete Qwen2.5-7B active 4-layer prompt-compiled + MTP draft-phase primary bytes (`1,470,578,688` B). -/
def draftSeven : ℕ :=
  let d := qwen257b.hiddenDim
  let w := stepDraft (4 * 3 * d * 2048) (4 * (2 * d * (7 + 1) * 128 + (7 + 2) * 128)) 0 (9 * d) d
  draftBlock w (4 * 512) 0

/-- Official physical Qwen3.5-4B (`ParetoHub.q35`) active 1-macroblock draft-phase primary bytes
(`1,109,384,576` B), charging exact gated-attention, quarter-width GDN + conv1d + head-norm weights,
9 RMSNorms, 4×1024-ch SwiGLU, tied input + 4096 output slice, `4d²` MTP, `4,096` B/tok KV, and combined
FP32 matrix + BF16 conv1d recurrent state. -/
def draftFourPhys : ℕ :=
  let d := hubQwen354B.d
  let uFull := 32 * 128
  let yFull := uFull / 4; let uAct := 8 * 128; let xAct := 2 * 4 * 128 + uAct
  let att1 := d * (3 * uFull + 2 * yFull) + 512; let gdn1 := d * (xAct + 2 * uAct + 2 * 8) + 4 * xAct + 2 * 8 + 128
  let w := stepDraft (4 * 3 * d * 1024) att1 (3 * gdn1) (9 * d) d
  draftBlock w (4 * yFull) (3 * (8 * 128 * 128 * 4 + xAct * 4 * 2))

/-- Generic aligned-Hub (`hubQwen354B`, Module #47/#50) active 1-macroblock draft-phase primary bytes
(`1,030,513,024` B). Distinct from checkpoint-specific `draftFourPhys`. -/
def draftFour : ℕ :=
  let d := hubQwen354B.d
  draftBlock (stepDraft (4 * 3 * d * 1024) (4 * d * d) (3 * 8 * (d * 512 + 2)) 4096 d) (4 * d) (3 * 8 * 128 * 128 * 4)

/-- Paired `(baseline, primaryCycle)` HBM bytes for Qwen2.5-7B (`mixed = false` dense target; `true` Module #50 split target). -/
def sevenTariff (mixed : Bool) : ℕ × ℕ :=
  let d := qwen257b.hiddenDim; let u := qwen257b.layers * qwen257b.kvHeads * 2 * qwen257b.headDim * 2
  let w := activeWeightBytes qwen257b
  let readAt (m : ℕ) := if mixed then 28 * qwenLayer m else (32768 + m) * u
  (serialCost w (readAt 0) u 0, draftSeven + verifyCost w d (readAt 4) u 0)

/-- Official checkpoint-specific physical Qwen3.5-4B (`ParetoHub.q35 hubQwen354B 32 9216`) `(baseline, primaryCycle)`
HBM bytes, explicitly charging all `8,411,502,592` BF16 text-backbone weight bytes + consistent `2 * d` tied-input
reread, exact `32,768` B/tok physical GQA KV (`8` attn layers × `4` KV heads × `256` head_dim, width `1024`),
width-matched `nodeRecordBytes (layout 1024 1 1) = 21,520` B rank-1 records in the mixed target (compatible with
Module #50 `MixedValid`), and complete `51,904,512` B combined FP32 matrix (`50,331,648` B) + BF16 conv1d
(`1,572,864` B) recurrent state! -/
def fourPhysTariff (mixed : Bool) : ℕ × ℕ :=
  let H := hubQwen354B; let d := H.d; let u := 8 * 4 * 2 * 256 * 2
  let w := 2 * ParetoHub.q35 H 32 9216 + 2 * d; let s := 24 * (32 * 128 * 128 * 4 + 8192 * 4 * 2)
  let readAt (m : ℕ) := if mixed then H.banks * 25 * nodeRecordBytes (layout 1024 1 1) + (272 + m) * u else (32768 + m) * u
  (serialCost w (readAt 0) u s, draftFourPhys + verifyCost w d (readAt 4) u s)

/-- Module #47/#50 Generic Aligned-Hub Qwen3.5-4B (`hubQwen354B`) `(baseline, primaryCycle)` HBM bytes.
Explicitly separated from checkpoint-specific `fourPhysTariff`. -/
def fourTariff (mixed : Bool) : ℕ × ℕ :=
  let H := hubQwen354B; let u := H.banks * rowBytes (l4AlignedPolicy H)
  let w := (ledger H).activeWeightBytes + 2 * H.d; let s := (ledger H).recurrentStateBytes
  let readAt (m : ℕ) := if mixed then H.banks * 25 * nodeRecordBytes (layout H.d 1 1) + (272 + m) * u else (32768 + m) * u
  (serialCost w (readAt 0) u s, draftFour + verifyCost w H.d (readAt 4) u s)

/-- Concrete 21-category `CycleLedger` witnessing `sevenTariff mixed` with exact per-category classification:
`verifyBackbone = 13,051,243,520` B, `verifyInput = 35,840` B (5 rows), `verifyOutput = 1,089,994,752` B (LM head). -/
def sevenLedger (mixed : Bool) (tTree tSup tAct tSamp tRoll tOther : ℕ) : CycleLedger :=
  let d := qwen257b.hiddenDim; let u := qwen257b.layers * qwen257b.kvHeads * 2 * qwen257b.headDim * 2
  let vOut := 2 * qwen257b.vocab * d; let vIn := 10 * d; let vBack := activeWeightBytes qwen257b - vOut - 2 * d
  let read4 := if mixed then 28 * qwenLayer 4 else (32768 + 4) * u; let uD := 4 * 512
  let wBack := 4 * (2 * (4 * 3 * d * 2048 + 4 * (2 * d * (7 + 1) * 128 + (7 + 2) * 128) + 9 * d))
  ⟨wBack, 4 * (2 * (4 * d * d)), 4 * (2 * d), 4 * (2 * (4096 * d)), (4 * 272 + 6) * uD, 4 * uD, 0, 0,
   vBack, vIn, vOut, read4, 5 * u, 0, 0, tTree, tSup, tAct, tSamp, tRoll, tOther⟩

/-- Concrete 21-category `CycleLedger` witnessing official physical `fourPhysTariff mixed` with exact per-category
classification: `verifyBackbone = 7,140,104,192` B, `verifyInput = 25,600` B (5 rows), `verifyOutput = 1,271,398,400` B. -/
def fourPhysLedger (mixed : Bool) (tTree tSup tAct tSamp tRoll tOther : ℕ) : CycleLedger :=
  let H := hubQwen354B; let d := H.d; let u := 8 * 4 * 2 * 256 * 2
  let vOut := 2 * H.vocab * d; let vIn := 10 * d; let vBack := 2 * ParetoHub.q35 H 32 9216 - vOut
  let s := 24 * (32 * 128 * 128 * 4 + 8192 * 4 * 2)
  let read4 := if mixed then H.banks * 25 * nodeRecordBytes (layout 1024 1 1) + (272 + 4) * u else (32768 + 4) * u
  let uFull := 32 * 128; let yFull := uFull / 4; let uAct := 8 * 128; let xAct := 2 * 4 * 128 + uAct
  let att1 := d * (3 * uFull + 2 * yFull) + 512; let gdn1 := d * (xAct + 2 * uAct + 2 * 8) + 4 * xAct + 2 * 8 + 128
  let sDraft := 3 * (8 * 128 * 128 * 4 + xAct * 4 * 2); let uD := 4 * yFull
  let wBack := 4 * (2 * (4 * 3 * d * 1024 + att1 + 3 * gdn1 + 9 * d))
  ⟨wBack, 4 * (2 * (4 * d * d)), 4 * (2 * d), 4 * (2 * (4096 * d)), (4 * 272 + 6) * uD, 4 * uD, 4 * sDraft, 4 * sDraft,
   vBack, vIn, vOut, read4, 5 * u, s, 5 * s, tTree, tSup, tAct, tSamp, tRoll, tOther⟩

/-- Exact trace-to-tariff identity: executing `cycleTrace (sevenLedger ...)` and `cycleTrace (fourPhysLedger ...)`
recovers the exact `sevenTariff` and `fourPhysTariff` primary cycles separately from the exact 6-category
auxiliary total `aux`, with exact non-zero verification backbone/input/output separation. -/
theorem tariffTraceBridge (mixed : Bool) (tTree tSup tAct tSamp tRoll tOther : ℕ) :
    let aux := tTree + tSup + tAct + tSamp + tRoll + tOther
    let L7 := sevenLedger mixed tTree tSup tAct tSamp tRoll tOther
    let L4 := fourPhysLedger mixed tTree tSup tAct tSamp tRoll tOther
    draftTraffic L7 + verifyTraffic L7 = (sevenTariff mixed).2 ∧
    auxTraffic L7 = aux ∧
    ((cycleTrace L7).map TxEvent.bytes).sum = (sevenTariff mixed).2 + aux ∧
    draftTraffic L4 + verifyTraffic L4 = (fourPhysTariff mixed).2 ∧
    auxTraffic L4 = aux ∧
    ((cycleTrace L4).map TxEvent.bytes).sum = (fourPhysTariff mixed).2 + aux := by
  intro aux L7 L4
  have h7w : 2 * qwen257b.vocab * qwen257b.hiddenDim + 2 * qwen257b.hiddenDim ≤ activeWeightBytes qwen257b := by decide
  have h4w : 2 * hubQwen354B.vocab * hubQwen354B.d ≤ 2 * ParetoHub.q35 hubQwen354B 32 9216 := by decide
  have h7prim : draftTraffic L7 + verifyTraffic L7 = (sevenTariff mixed).2 := by
    dsimp only [L7, draftTraffic, verifyTraffic, sevenLedger, sevenTariff, draftSeven, stepDraft,
      draftBlock, verifyCost]
    generalize activeWeightBytes qwen257b = W at h7w ⊢
    cases mixed <;> omega
  have h4prim : draftTraffic L4 + verifyTraffic L4 = (fourPhysTariff mixed).2 := by
    dsimp only [L4, draftTraffic, verifyTraffic, fourPhysLedger, fourPhysTariff, draftFourPhys,
      stepDraft, draftBlock, verifyCost]
    generalize ParetoHub.q35 hubQwen354B 32 9216 = Q35 at h4w ⊢
    generalize nodeRecordBytes (layout 1024 1 1) = R1024
    cases mixed <;> omega
  have h7aux : auxTraffic L7 = aux := rfl
  have h4aux : auxTraffic L4 = aux := rfl
  refine ⟨h7prim, h7aux, ?_, h4prim, h4aux, ?_⟩
  · rw [(cycleTraceLedger L7).2]; unfold totalTraffic; omega
  · rw [(cycleTraceLedger L4).2]; unfold totalTraffic; omega

/-- Kernel-checked exact arithmetic verification (standard axioms `⊆ {propext, Classical.choice, Quot.sound}`)
of Qwen2.5-7B, official physical Qwen3.5-4B (`ParetoHub.q35` + width-`1024` `MixedValid` records + BF16 conv1d),
generic Hub Qwen3.5-4B primary byte tariffs, AND exact verification backbone/input/output category splits. -/
theorem qwenCounts :
    draftSeven = 1470578688 ∧ draftFourPhys = 1109384576 ∧ draftFour = 1030513024 ∧
    sevenTariff false = (16020350976, 17491417088) ∧ sevenTariff true = (14160759200, 15631825312) ∧
    fourPhysTariff false = (9589091328, 10906376576) ∧ fourPhysTariff true = (8528566400, 9845851648) ∧
    fourTariff false = (11019547648, 12252063104) ∧ fourTariff true = (8368230528, 9600745984) ∧
    (let L7 := sevenLedger false 0 0 0 0 0 0; let L4 := fourPhysLedger false 0 0 0 0 0 0
     L7.verifyBackbone = 13051243520 ∧ L7.verifyInput = 35840 ∧ L7.verifyOutput = 1089994752 ∧
     L4.verifyBackbone = 7140104192 ∧ L4.verifyInput = 25600 ∧ L4.verifyOutput = 1271398400) := by decide

/-- Kernel-checked exact arithmetic verification of feasibility-checked `> 3.4×` and `> 2.7×` auxiliary ceilings
(`capExtraOpt`) across all 6 tariffs (Qwen2.5-7B, physical Qwen3.5-4B `q35`, and generic Hub Qwen3.5-4B). -/
theorem qwenThresholds :
    let T := [sevenTariff false, sevenTariff true, fourPhysTariff false, fourPhysTariff true, fourTariff false, fourTariff true]
    T.map (fun x => capExtraOpt x.1 x.2 34 10) =
      [some 1804153289, some 1423976158, some 643119864, some 426304900, some 1020333829, some 478295438] ∧
    T.map (fun x => capExtraOpt x.1 x.2 27 10) =
      [some 6806708571, some 5845850613, some 3637433756, some 3089456598, some 4461325626, some 3091380251] := by decide

/-- Kernel-checked exact arithmetic verification of rational bandwidth speed floors at `512 MiB` aux & `90%`
conditional acceptance (`3.6389×` Qwen2.5 dense, `3.5865×` Qwen2.5 split, `3.4315×` physical Qwen3.5-4B dense,
`3.3637×` physical Qwen3.5-4B split, `3.5285×` Hub Qwen3.5 dense, `3.3803×` Hub Qwen3.5 split), plus sufficient
`0.1%`-grid `> 3.4×` acceptance thresholds at `512 MiB` aux (`90.6%` physical Qwen3.5-4B split; `90.3%` Hub split). -/
theorem qwenSpeedBudgets :
    let T := [sevenTariff false, sevenTariff true, fourPhysTariff false, fourPhysTariff true, fourTariff false, fourTariff true]
    T.map (fun x => 40951 * x.1 * 100 / (x.2 + 512 * 1024 ^ 2)) =
      [3638999, 3586543, 3431568, 3363793, 3528530, 3380354] ∧
    T.map (fun x => capExtraOpt x.1 x.2 1 1) =
      [some 48113522193, some 42357899687, some 28361911321, some 25079480616, some 32874086469, some 24667994851] ∧
    (let u := fourPhysTariff true
     17 * (u.2 + 512 * 1024 ^ 2) * 1000 ^ 4 <
       5 * u.1 * (1000 ^ 4 + 906 * 1000 ^ 3 + 906 ^ 2 * 1000 ^ 2 + 906 ^ 3 * 1000 + 906 ^ 4)) ∧
    (let u := fourTariff true
     17 * (u.2 + 512 * 1024 ^ 2) * 1000 ^ 4 <
       5 * u.1 * (1000 ^ 4 + 903 * 1000 ^ 3 + 903 ^ 2 * 1000 ^ 2 + 903 ^ 3 * 1000 + 903 ^ 4)) := by decide

/-- Kernel-checked exact arithmetic verification of strict tokens-per-HBM-byte crossover dominance over BOTH
prefix-only self-drafting AND single-scan full-weight MTP (even assuming 100% comparator acceptance and zero
comparator KV/state/aux!) across Qwen2.5-7B, official physical Qwen3.5-4B (`ParetoHub.q35`), and Hub Qwen3.5-4B. -/
theorem matchedCrossovers :
    let aux := 512 * 1024 ^ 2; let f25 := (qwen257b.vocab + 2) * qwen257b.hiddenDim * 2
    let p25 := 7 * ((activeWeightBytes qwen257b - f25) / 28) + f25; let d4 := hubQwen354B.d
    let p4phys := 2 * (3 * (d4 * (8192 + 2 * 4096 + 64) + 4 * 8192 + 64 + 128) +
      (d4 * (3 * 4096 + 2 * 1024) + 512) + 4 * 3 * d4 * 9216 + 9 * d4 + 248320 * d4 + d4)
    let w4phys := 2 * ParetoHub.q35 hubQwen354B 32 9216 + 2 * d4
    let p35 := prefixActiveBytes hubQwen354B (l4AlignedPolicy hubQwen354B) 7 + 2 * d4
    let v7d := (sevenTariff false).2 - draftSeven; let v7s := (sevenTariff true).2 - draftSeven
    let v4pd := (fourPhysTariff false).2 - draftFourPhys; let v4ps := (fourPhysTariff true).2 - draftFourPhys
    let v4d := (fourTariff false).2 - draftFour; let v4s := (fourTariff true).2 - draftFour
    p25 = 4352818176 ∧ p4phys = 2163921024 ∧
    50000 * ((sevenTariff false).2 + aux) < 40951 * (v7d + 4 * p25) ∧
    50000 * ((sevenTariff true).2 + aux) < 40951 * (v7s + 4 * p25) ∧
    50000 * ((fourPhysTariff false).2 + aux) < 40951 * (v4pd + 4 * p4phys) ∧
    50000 * ((fourPhysTariff true).2 + aux) < 40951 * (v4ps + 4 * p4phys) ∧
    50000 * ((fourTariff false).2 + aux) < 40951 * (v4d + 4 * p35) ∧
    50000 * ((fourTariff true).2 + aux) < 40951 * (v4s + 4 * p35) ∧
    50000 * ((sevenTariff false).2 + aux) < 40951 * (v7d + activeWeightBytes qwen257b) ∧
    50000 * ((sevenTariff true).2 + aux) < 40951 * (v7s + activeWeightBytes qwen257b) ∧
    50000 * ((fourPhysTariff false).2 + aux) < 40951 * (v4pd + w4phys) ∧
    50000 * ((fourPhysTariff true).2 + aux) < 40951 * (v4ps + w4phys) ∧
    50000 * ((fourTariff false).2 + aux) < 40951 * (v4d + (ledger hubQwen354B).activeWeightBytes + 2 * d4) ∧
    50000 * ((fourTariff true).2 + aux) < 40951 * (v4s + (ledger hubQwen354B).activeWeightBytes + 2 * d4) := by decide

/-! ## Section 14 — Non-Vacuous Transitive Inheritance Across All 7 Real Architectures in `UnifiedHub` -/

/-- One-hot singleton proposal distribution concentrated at vocabulary index `i`. -/
def singletonVec (i : Fin v) : RVec v := fun j => if j = i then 1 else 0

/-- Every singleton proposal is a valid `ProbVec` with overlap equal to `p i`. -/
theorem singletonOverlap (p : RVec v) (hp : ProbVec v p) (i : Fin v) :
    ProbVec v (singletonVec i) ∧ overlap p (singletonVec i) = p i := by
  have hle : p i ≤ 1 := by
    calc p i ≤ ∑ j, p j := single_le_sum (fun j _ => hp.1 j) (mem_univ i)
      _ = 1 := hp.2
  refine ⟨⟨fun j => by unfold singletonVec; split_ifs <;> norm_num, by unfold singletonVec; simp⟩, ?_⟩
  unfold overlap singletonVec
  rw [sum_eq_single_of_mem i (mem_univ i) (fun j _ hj => by simp [hj, min_eq_right (hp.1 j)])]
  simp [min_eq_left hle]

/-- Non-vacuous adaptive-speculative safety certificate for a target `PrefixKernel`:
(1) EVERY conditional target slice `P k u` is a genuine normalized probability vector (`ProbVec v (P k u)`),
(2) exact adaptive stateful preservation under every normalized proposal & support-refresh transition, and
(3) strict imperfection witnesses (every singleton proposal has overlap strictly in `(0, 1)`). -/
def safeKernel (P : PrefixKernel v) : Prop :=
  (∀ k u, ProbVec v (P k u)) ∧
  (∀ (σ : Type) (Q : σ → PrefixKernel v) (yes bonus : σ → Fin v → σ) (no : σ → Fin v → Fin v → σ),
    (∀ s k u, ProbVec v (Q s k u)) →
    ∀ K r s k u w, stateTail P Q yes bonus no K r s k u w = targetTail P k u w) ∧
  (∀ k u (i : Fin v), 0 < overlap (P k u) (singletonVec i) ∧ overlap (P k u) (singletonVec i) < 1)

/-- Every strictly positive normalized target kernel on vocabulary `1 < v` satisfies `safeKernel`. -/
theorem kernelCert (hv : 1 < v) (P : PrefixKernel v)
    (hpos : ∀ k u, (∀ i, 0 < P k u i) ∧ ∑ i, P k u i = 1) :
    safeKernel P := by
  have hp (k : ℕ) (u : Fin k → Fin v) : ProbVec v (P k u) := ⟨fun i => (hpos k u).1 i |>.le, (hpos k u).2⟩
  refine ⟨hp, fun σ Q yes bonus no hq K r s k u w => stateExact P Q yes bonus no hp hq K r s k u w, fun k u i => ?_⟩
  rw [(singletonOverlap (P k u) (hp k u) i).2]
  refine ⟨(hpos k u).1 i, ?_⟩
  have hex : ∃ j : Fin v, j ≠ i := by
    by_cases hi : i.val = 0
    · exact ⟨⟨1, hv⟩, fun h => by have hv0 : (1 : ℕ) = i.val := congrArg Fin.val h; omega⟩
    · exact ⟨⟨0, by omega⟩, fun h => by have hv0 : (0 : ℕ) = i.val := congrArg Fin.val h; omega⟩
  obtain ⟨j, hji⟩ := hex
  have hsum : P k u i + P k u j ≤ ∑ l, P k u l := by
    have := sum_le_univ_sum_of_nonneg (s := {i, j}) (fun l => (hpos k u).1 l |>.le)
    rwa [sum_pair hji.symm] at this
  linarith [(hpos k u).1 j, (hpos k u).2]

/-- Minimum per-category execution pricing invariant for a 4-proposal speculative cycle ledger:
excludes degenerate/under-charged traces (e.g., zero verification or zero MTP/head traffic) by enforcing
non-zero draft & verify backbones, 4× shared-basis MTP head weights, 4 draft input rows, 4 draft active-vocab
output slices of size `cap`, 5 verification input rows, and full `v × d` BF16 LM-head verification scan. -/
def ValidCycleTrace (L : CycleLedger) (d v r n cap : ℕ) : Prop :=
  0 < L.draftBackbone ∧ 4 * (2 * (d * r + 4 * r * n)) ≤ L.draftMtp ∧
  4 * (2 * d) ≤ L.draftInput ∧ 4 * (2 * cap * d) ≤ L.draftOutput ∧
  0 < L.verifyBackbone ∧ 10 * d ≤ L.verifyInput ∧ 2 * v * d ≤ L.verifyOutput

/-- Both concrete physical ledgers (`sevenLedger` and `fourPhysLedger`) satisfy `ValidCycleTrace` at
`r = d`, `n = d / 2`, `cap = 4096` for any dense/mixed flag and any auxiliary breakdown. -/
theorem qwenValidTraces (mixed : Bool) (tTree tSup tAct tSamp tRoll tOther : ℕ) :
    ValidCycleTrace (ledgerFromTrace (cycleTrace (sevenLedger mixed tTree tSup tAct tSamp tRoll tOther)))
      qwen257b.hiddenDim qwen257b.vocab qwen257b.hiddenDim (qwen257b.hiddenDim / 2) 4096 ∧
    ValidCycleTrace (ledgerFromTrace (cycleTrace (fourPhysLedger mixed tTree tSup tAct tSamp tRoll tOther)))
      hubQwen354B.d hubQwen354B.vocab hubQwen354B.d (hubQwen354B.d / 2) 4096 := by
  rw [(cycleTraceLedger _).1, (cycleTraceLedger _).1]
  cases mixed <;> exact ⟨by unfold ValidCycleTrace sevenLedger; dsimp only; decide,
    by unfold ValidCycleTrace fourPhysLedger; dsimp only; decide⟩

/-- Unified End-to-End Conditional Decode Performance Witness (Single-Proposal, Bounded Refresh, Validated Split Ledger):
binds ONE initial nonempty support `s0` (`s0.1.card ≤ cap`) to BOTH `yieldCount P (Q s0) 4` AND adaptive
`stateTail` under capacity-respecting `boundedRefresh cap` (permitting genuine expansion whenever `|s| < cap`
while persistently preserving `2 * s.1.card * d ≤ 2 * cap * d` for EVERY `ev` and EVERY `0 < cap < v`), enforces
`ValidCycleTrace` on `ledgerFromTrace tr`, AND separately constrains `draftTraffic + verifyTraffic = C` and `auxTraffic ≤ auxCap`. -/
theorem endToEndDecodeWitness (M : Net d v L) (U : Rect d r) (B : ℕ → Rect r n)
    (h : (k : ℕ) → (Fin k → Fin v) → RVec d) (f : (k : ℕ) → (Fin k → Fin v) → RVec n)
    (cap : ℕ) (s0 : {S0 : Finset (Fin v) // S0.Nonempty ∧ S0.card ≤ cap})
    (hmtp : d * r + 4 * r * n ≤ 4 * d * d) (hv : 0 < v) (P : PrefixKernel v) (hsafe : safeKernel P)
    (hacc : ∀ k < 4, ∀ u, (9 / 10 : ℝ) ≤ overlap (P k u) (projectedQ M U B h f (fun _ _ => s0.1) k u))
    (tr : List TxEvent) (Bbase C auxCap Calt : ℕ) {τ Ealt : ℝ}
    (hval : ValidCycleTrace (ledgerFromTrace tr) d v r n cap)
    (hprim : draftTraffic (ledgerFromTrace tr) + verifyTraffic (ledgerFromTrace tr) = C)
    (haux : auxTraffic (ledgerFromTrace tr) ≤ auxCap) (hCalt : 0 < (Calt : ℝ)) (hAltCap : Ealt ≤ 5)
    (hτ : τ * ((C + auxCap : ℕ) : ℝ) < (40951 / 10000 : ℝ) * (Bbase : ℝ)) (hτ0 : 0 ≤ τ)
    (hdom : 5 * ((C + auxCap : ℕ) : ℝ) < (40951 / 10000 : ℝ) * (Calt : ℝ)) :
    let σ := {S0 : Finset (Fin v) // S0.Nonempty ∧ S0.card ≤ cap}
    let Q : σ → PrefixKernel v := fun s => projectedQ M U B h f (fun _ _ => s.1)
    let E := yieldCount P (Q s0) 4; let Ctot : ℝ := (totalTraffic (ledgerFromTrace tr) : ℝ)
    2 * (d * r + 4 * r * n) ≤ 2 * (4 * d * d) ∧ (∀ s : σ, 2 * (s.1.card * d) ≤ 2 * (cap * d)) ∧
    (∀ (ev : Fin v → Fin v → Finset (Fin v)) (r0 k : ℕ) (u : Fin k → Fin v) (w : List (Fin v)),
      stateTail P Q (fun s _ => s) (fun s _ => s)
        (fun s j i => ⟨boundedRefresh cap s.1 (ev j i) true,
          s.2.1.mono (boundedRefreshMono cap s.1 (ev j i) true),
          boundedRefreshCard cap s.1 (ev j i) true s.2.2⟩)
        4 r0 s0 k u w = targetTail P k u w) ∧
    (40951 / 10000 : ℝ) ≤ E ∧ totalTraffic (ledgerFromTrace tr) = (tr.map TxEvent.bytes).sum ∧
    totalTraffic (ledgerFromTrace tr) ≤ C + auxCap ∧ τ < E * (Bbase : ℝ) / Ctot ∧ Ealt / (Calt : ℝ) < E / Ctot := by
  intro σ Q E Ctot
  have hE : (40951 / 10000 : ℝ) ≤ E := by
    have hq : ∀ k u, ProbVec v (Q s0 k u) := fun k u => slicedProb hv _ s0.2.1 _
    have hlow := (emissionLaw P (Q s0) hsafe.1 hq 4 (a := (9 / 10 : ℝ)) (by norm_num) (by norm_num) hacc).2.2
    have hval9 : (1 - (9 / 10 : ℝ) ^ (4 + 1)) / (1 - 9 / 10) = 40951 / 10000 := by norm_num
    linarith
  have hcons : totalTraffic (ledgerFromTrace tr) = (tr.map TxEvent.bytes).sum := traceConservation tr
  have hCpos : 0 < C := by have h1 := hval.1; unfold draftTraffic at hprim; omega
  have htot_eq : totalTraffic (ledgerFromTrace tr) = C + auxTraffic (ledgerFromTrace tr) := by unfold totalTraffic; omega
  have htot_le : totalTraffic (ledgerFromTrace tr) ≤ C + auxCap := by omega
  have hCtot_pos : 0 < Ctot := by dsimp only [Ctot]; exact Nat.cast_pos.mpr (by omega)
  have hCtot_le : Ctot ≤ ((C + auxCap : ℕ) : ℝ) := by dsimp only [Ctot]; exact_mod_cast htot_le
  refine ⟨mtpParamAccounting d r 4 n hmtp, fun s => Nat.mul_le_mul_left 2 (Nat.mul_le_mul_right d s.2.2),
    fun ev r0 k u w => stateExact P Q (fun s _ => s) (fun s _ => s) _ hsafe.1
      (fun s k' u' => slicedProb hv _ s.2.1 _) 4 r0 s0 k u w, hE, hcons, htot_le, ?_, ?_⟩
  · rw [threshold hCtot_pos]
    have h1 := mul_le_mul_of_nonneg_left hCtot_le hτ0; have h2 := mul_le_mul_of_nonneg_right hE (Nat.cast_nonneg Bbase)
    linarith
  · refine strictDominanceOfPerfectAlt 4 hCtot_pos hCalt (by norm_num; linarith) ?_
    have h1 : (5 : ℝ) * Ctot ≤ 5 * ((C + auxCap : ℕ) : ℝ) := by linarith
    have h2 := mul_le_mul_of_nonneg_right hE hCalt.le; norm_num at h1 ⊢; linarith

/-- Concrete Shared-Basis MTP Dimension Witness: `r = d`, `K = 4`, `n = d / 2` fits inside `4 * d * d`. -/
theorem mtpHalfFit (d : ℕ) : d * d + 4 * d * (d / 2) ≤ 4 * d * d := by
  have h : 2 * (d / 2) ≤ d := Nat.mul_div_le d 2
  have h4 : 4 * d * (d / 2) = 2 * d * (2 * (d / 2)) := by ring
  nlinarith [Nat.mul_le_mul_left (2 * d) h]

/-- Non-Vacuity Feasibility Witness for `endToEndDecodeWitness`, `boundedRefresh`, AND realizable `refreshExecutionLaw`:
constructs a concrete `Net 2 3 0` (`v = 3`, strict sub-vocabulary cap `cap = 2 < 3`, initial support `s0 = {0}`)
simultaneously instantiating BOTH `endToEndDecodeWitness` AND `refreshExecutionLaw` on the SAME trajectory:
(1) EVERY premise & conclusion of `endToEndDecodeWitness`, (2) genuine bounded support expansion `{0} → {0, 1}`
(`|{0,1} \ {0}| = 1`, `|{0,1}| = 2 ≤ cap < v`) under `refreshTraj 2` (`boundedRefresh 2`), AND (3) prefix-consistent
(`execPrefix`/`execRem`) positive rejection (`1/10 > 0`) & residual emission (`1/2 > 0`), `amortizedRepair`, and `regimeOnce`. -/
theorem feasibleDecodeWitness :
    ∃ (M : Net 2 3 0) (U : Rect 2 2) (B : ℕ → Rect 2 1)
      (h : (k : ℕ) → (Fin k → Fin 3) → RVec 2) (f : (k : ℕ) → (Fin k → Fin 3) → RVec 1)
      (s0 : {S0 : Finset (Fin 3) // S0.Nonempty ∧ S0.card ≤ 2}) (P : PrefixKernel 3)
      (ev : Fin 3 → Fin 3 → Finset (Fin 3)) (tr : List TxEvent) (Bbase C auxCap Calt : ℕ),
      let Q0 := projectedQ M U B h f (fun _ _ => s0.1)
      let X := refreshTraj 2 s0.1 (fun _ => ev ⟨0, by decide⟩ ⟨1, by decide⟩) (fun _ => true)
      safeKernel P ∧ (∀ k < 4, ∀ u, (9 / 10 : ℝ) ≤ overlap (P k u) (Q0 k u)) ∧
      ValidCycleTrace (ledgerFromTrace tr) 2 3 2 1 2 ∧
      draftTraffic (ledgerFromTrace tr) + verifyTraffic (ledgerFromTrace tr) = C ∧
      auxTraffic (ledgerFromTrace tr) ≤ auxCap ∧
      (∀ t, (X t).card ≤ 2) ∧ (1 ≤ (X 1 \ X 0).card ∧ (X 1).card ≤ 2) ∧
      (0 < execRem 4 4 (fun _ => true) 0 ∧
       0 < Q0 0 Fin.elim0 ⟨0, by decide⟩ - Q0 0 Fin.elim0 ⟨0, by decide⟩ *
         acceptProb (P 0 Fin.elim0) (Q0 0 Fin.elim0) ⟨0, by decide⟩ ∧
       0 < residDist (P 0 Fin.elim0) (Q0 0 Fin.elim0) ⟨1, by decide⟩) ∧
      (((range 1).filter (· = 0)).card * (1 : ℕ) : ℝ) / (1 : ℝ) ≤
        ((1 : ℝ) * ((3 - (X 0).card : ℕ) : ℝ)) / ((1 : ℝ) * (1 : ℝ)) ∧
      Set.InjOn (id : ℕ → ℕ) {j | j = 0} ∧
      (4 : ℝ) < yieldCount P Q0 4 * (Bbase : ℝ) / (totalTraffic (ledgerFromTrace tr) : ℝ) ∧
      (5 : ℝ) / (Calt : ℝ) < yieldCount P Q0 4 / (totalTraffic (ledgerFromTrace tr) : ℝ) := by
  let M : Net 2 3 0 := directNet 0 0 Fin.elim0 0 0 1 true
  let P : PrefixKernel 3 := fun _ _ i => if i.val = 0 then (9 / 10 : ℝ) else 1 / 20
  have hpos : ∀ k u, (∀ i, 0 < P k u i) ∧ ∑ i, P k u i = 1 := fun _ _ =>
    ⟨fun i => by fin_cases i <;> norm_num [P], by rw [Fin.sum_univ_three]; norm_num [P]⟩
  have hsafe : safeKernel P := kernelCert (by decide) P hpos
  let s0 : {S0 : Finset (Fin 3) // S0.Nonempty ∧ S0.card ≤ 2} :=
    ⟨{⟨0, by decide⟩}, ⟨⟨0, by decide⟩, by simp⟩, by simp⟩
  let U0 : Rect 2 2 := 1; let B0 : ℕ → Rect 2 1 := fun _ => 0
  let h0 : (k : ℕ) → (Fin k → Fin 3) → RVec 2 := fun _ _ => 0
  let f0 : (k : ℕ) → (Fin k → Fin 3) → RVec 1 := fun _ _ => 0
  let ev0 : Fin 3 → Fin 3 → Finset (Fin 3) := fun _ i => {i}
  have hq0 (k : ℕ) (u : Fin k → Fin 3) :
      projectedQ M U0 B0 h0 f0 (fun _ _ => s0.1) k u = singletonVec ⟨0, by decide⟩ := by
    funext i; unfold projectedQ sliced restrictRow singletonVec
    fin_cases i
    · simp [s0]; exact (softmaxVec_pos (by decide : 0 < 3) _ _).ne'
    · simp [s0]
    · simp [s0]
  have hacc : ∀ k < 4, ∀ u, (9 / 10 : ℝ) ≤ overlap (P k u) (projectedQ M U0 B0 h0 f0 (fun _ _ => s0.1) k u) := by
    intro k _ u; rw [hq0, (singletonOverlap (P k u) (hsafe.1 k u) ⟨0, by decide⟩).2]; norm_num [P]
  have hreal : 0 < projectedQ M U0 B0 h0 f0 (fun _ _ => s0.1) 0 Fin.elim0 ⟨0, by decide⟩ -
      projectedQ M U0 B0 h0 f0 (fun _ _ => s0.1) 0 Fin.elim0 ⟨0, by decide⟩ *
        acceptProb (P 0 Fin.elim0) (projectedQ M U0 B0 h0 f0 (fun _ _ => s0.1) 0 Fin.elim0) ⟨0, by decide⟩ ∧
      0 < residDist (P 0 Fin.elim0) (projectedQ M U0 B0 h0 f0 (fun _ _ => s0.1) 0 Fin.elim0) ⟨1, by decide⟩ := by
    rw [hq0]; have hov := (singletonOverlap (P 0 Fin.elim0) (hsafe.1 0 Fin.elim0) ⟨0, by decide⟩).2
    constructor
    · unfold acceptProb singletonVec; simp [P]; norm_num
    · unfold residDist; rw [hov]; simp [singletonVec, P]; norm_num
  have hexp : 1 ≤ (boundedRefresh 2 s0.1 (ev0 ⟨0, by decide⟩ ⟨1, by decide⟩) true \ s0.1).card ∧
      (boundedRefresh 2 s0.1 (ev0 ⟨0, by decide⟩ ⟨1, by decide⟩) true).card ≤ 2 := by
    unfold boundedRefresh s0 ev0; decide
  have hrun := refreshExecutionLaw (fun _ : Fin 3 => 1) Finset.univ id M U0 B0 h0 f0 2 ev0
    (fun _ _ => Finset.subset_univ _) (by decide) P hsafe.1 s0 4 4 0 Fin.elim0
    (fun _ => ⟨0, by decide⟩) (fun _ => ⟨1, by decide⟩) (fun _ => true)
    (m := 1) (T := 1) (cR := 1) (by decide) (by decide) (· = 0)
    (fun t ht => by
      have ht0 : t = 0 := by omega
      subst ht0; simpa [execStepValid, execRem, execPrefix, refreshTraj] using hreal)
    (fun j _ hj => by subst hj; exact hexp.1)
    (id : ℕ → ℕ) (fun _ : ℕ => ev0 ⟨0, by decide⟩ ⟨1, by decide⟩)
    (fun j hj => by subst hj; unfold refreshTraj s0 ev0; decide)
    (fun j hj => by subst hj; unfold refreshTraj boundedRefresh s0 ev0; decide)
  have hr0 := hrun.2.2.2.1 0 (by decide) rfl
  let L0 : CycleLedger := ⟨16, 96, 16, 32, 0, 0, 0, 0, 16, 20, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩
  have hval : ValidCycleTrace (ledgerFromTrace (cycleTrace L0)) 2 3 2 1 2 := by
    rw [(cycleTraceLedger L0).1]; unfold ValidCycleTrace L0; decide
  have hprim : draftTraffic (ledgerFromTrace (cycleTrace L0)) + verifyTraffic (ledgerFromTrace (cycleTrace L0)) = 208 := by
    rw [(cycleTraceLedger L0).1]; decide
  have haux : auxTraffic (ledgerFromTrace (cycleTrace L0)) ≤ 0 := by rw [(cycleTraceLedger L0).1]; decide
  have hw := endToEndDecodeWitness M U0 B0 h0 f0 2 s0 (by decide) (by decide) P hsafe hacc
    (cycleTrace L0) 208 208 0 416 (τ := 4) (Ealt := 5) hval hprim haux (by norm_num) le_rfl
    (by norm_num) (by norm_num) (by norm_num)
  exact ⟨M, U0, B0, h0, f0, s0, P, ev0, cycleTrace L0, 208, 208, 0, 416,
    hsafe, hacc, hval, hprim, haux, hrun.2.2.1, hexp, ⟨hr0.1, hr0.2.2.1, hr0.2.2.2⟩,
    (by simpa using hrun.2.2.2.2.1), hrun.2.2.2.2.2, hw.2.2.2.2.2.2.1, hw.2.2.2.2.2.2.2⟩

/-- Dimension-derived minimum-category witness ledger for `ValidCycleTrace` satisfiability at `(H.d, H.vocab)`
(minimal `1`-byte backbone floors and `0` KV/state; explicitly distinct from Section 13 execution-derived tariffs). -/
def planLedger (H : HubSpec) (cap : ℕ) : CycleLedger :=
  ⟨1, 4 * (2 * (4 * H.d * H.d)), 4 * (2 * H.d), 4 * (2 * cap * H.d), 0, 0, 0, 0,
   1, 10 * H.d, 2 * H.vocab * H.d, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩

private def isFeatExp : Op → Bool
  | .feature f => decide (0 < f.experts)
  | _ => false

private theorem familyHasFeature :
    ∀ H ∈ family, ∃ idx : Fin H.ops.length, ∃ f : Bank, H.ops[idx] = Op.feature f ∧ 0 < f.experts := by
  have hall : ∀ H ∈ family, H.ops.findIdx isFeatExp < H.ops.length := by decide
  intro H h; have hlt := hall H h
  have htrue : isFeatExp (H.ops[H.ops.findIdx isFeatExp]'hlt) = true := List.findIdx_getElem
  cases ho : H.ops[H.ops.findIdx isFeatExp]'hlt with
  | feature f =>
    rw [ho] at htrue; simp [isFeatExp] at htrue
    exact ⟨⟨H.ops.findIdx isFeatExp, hlt⟩, f, ho, htrue⟩
  | delta _ _ _ _ => rw [ho] at htrue; simp [isFeatExp] at htrue
  | readKV _ => rw [ho] at htrue; simp [isFeatExp] at htrue

/-- Single Coupled Architecture-Level Certificate (`promptLaw H`): places ALL components inside ONE common
`OptimizedPlan H` witness — unconditional non-vacuous components across all 7 architectures in `family`:
(1) `#50` `PlanCertified H P` & `safeKernel` for `frozenVerifierOf`,
(2) concrete `r = H.d, n = H.d / 2, K = 4` shared-basis MTP budget `≤ 4 * H.d²`,
(3) closed-form `mtpMultiFit` `B*` on `P.model.net.head`/`P.model.net.bias` driving `projectedQ` with
exact adaptive-refresh preservation (`refreshStateExact`),
(4) NON-VACUOUS stage compilation witness (`∃ idx`) on an ACTUAL feature or routed-expert stage of
`P.model.net.stages` (`Stage.feature` or `Stage.experts` with `0 < f.experts`),
(5) dimension-derived minimum-category `ValidCycleTrace` & `cycleTraceLedger` conservation on `planLedger H`
(distinct from Section 13's full execution-derived physical tariffs `sevenLedger`/`fourPhysLedger`);
plus the conditional `endToEndDecodeWitness` performance clause (conditioned on a non-uniform checkpoint
satisfying `≥ 9/10` overlap on `s0` — joint feasibility with bounded expansion `0 < cap < v` is independently
proved by `feasibleDecodeWitness`; note Module `#50` also admits uniform zero-readout-weight and zero-bias plans
whose `4,096`-entry slice overlap is `≤ 4096 / H.vocab < 0.032`, whereas full-vocabulary slices allow overlap `1`). -/
def promptLaw (H : HubSpec) : Prop :=
  (∀ (M : HubModel H) c t, safeKernel (verifyAt M.net c t)) ∧
  Nonempty {P : OptimizedPlan H //
    PlanCertified H P ∧
    (∀ c t, safeKernel (frozenVerifierOf P.model.net P.encoder c t)) ∧
    2 * (H.d * H.d + 4 * H.d * (H.d / 2)) ≤ 2 * (4 * H.d * H.d) ∧
    (∀ {N : ℕ} (U : Rect H.d H.d) (h : Fin N → RVec H.d) (feat : Fin N → RVec (H.d / 2))
      (z : Fin N → RVec H.vocab) (a : RVec N), (∀ i, 0 ≤ a i) →
      ∀ (u : Rect 1 (H.d * (H.d / 2))) (μ : ℝ), 0 < μ →
      ∃! B : Rect H.d (H.d / 2),
        (∀ B' : Rect H.d (H.d / 2),
          (∑ i, a i * softmaxVar (z i) (predictLogits P.model.net.head P.model.net.bias U B (feat i) (h i) - z i)) +
            μ * frobSqRect (vecMat B - u) ≤
          (∑ i, a i * softmaxVar (z i) (predictLogits P.model.net.head P.model.net.bias U B' (feat i) (h i) - z i)) +
            μ * frobSqRect (vecMat B' - u)) ∧
        (∀ c t (hc : (k : ℕ) → (Fin k → Fin H.vocab) → RVec H.d)
          (fc : (k : ℕ) → (Fin k → Fin H.vocab) → RVec (H.d / 2))
          (ev : Fin H.vocab → Fin H.vocab → Finset (Fin H.vocab)) (K r0 : ℕ)
          (s0 : {S0 : Finset (Fin H.vocab) // S0.Nonempty}) (k : ℕ) (u0 : Fin k → Fin H.vocab) (w : List (Fin H.vocab)),
          stateTail (frozenVerifierOf P.model.net P.encoder c t)
            (fun s => projectedQ P.model.net U (fun _ => B) hc fc (fun _ _ => s.1)) (fun s _ => s) (fun s _ => s)
            (fun s j i => ⟨refresh s.1 (ev j i) true, s.2.mono (refreshMono s.1 (ev j i) true)⟩)
            K r0 s0 k u0 w = targetTail (frozenVerifierOf P.model.net P.encoder c t) k u0 w) ∧
        (∀ c t (hc : (k : ℕ) → (Fin k → Fin H.vocab) → RVec H.d)
          (fc : (k : ℕ) → (Fin k → Fin H.vocab) → RVec (H.d / 2))
          (cap : ℕ) (s0 : {S0 : Finset (Fin H.vocab) // S0.Nonempty ∧ S0.card ≤ cap}),
          (∀ k < 4, ∀ u0, (9 / 10 : ℝ) ≤ overlap (frozenVerifierOf P.model.net P.encoder c t k u0)
            (projectedQ P.model.net U (fun _ => B) hc fc (fun _ _ => s0.1) k u0)) →
          ∀ (tr : List TxEvent) (Bbase C auxCap Calt : ℕ) (τ Ealt : ℝ),
            ValidCycleTrace (ledgerFromTrace tr) H.d H.vocab H.d (H.d / 2) cap →
            draftTraffic (ledgerFromTrace tr) + verifyTraffic (ledgerFromTrace tr) = C →
            auxTraffic (ledgerFromTrace tr) ≤ auxCap → 0 < (Calt : ℝ) → Ealt ≤ 5 →
            τ * ((C + auxCap : ℕ) : ℝ) < (40951 / 10000 : ℝ) * (Bbase : ℝ) → 0 ≤ τ →
            5 * ((C + auxCap : ℕ) : ℝ) < (40951 / 10000 : ℝ) * (Calt : ℝ) →
            let Q := fun s : {S0 : Finset (Fin H.vocab) // S0.Nonempty ∧ S0.card ≤ cap} =>
              projectedQ P.model.net U (fun _ => B) hc fc (fun _ _ => s.1)
            let E := yieldCount (frozenVerifierOf P.model.net P.encoder c t) (Q s0) 4
            let Ctot : ℝ := (totalTraffic (ledgerFromTrace tr) : ℝ)
            (40951 / 10000 : ℝ) ≤ E ∧ totalTraffic (ledgerFromTrace tr) = (tr.map TxEvent.bytes).sum ∧
            totalTraffic (ledgerFromTrace tr) ≤ C + auxCap ∧ τ < E * (Bbase : ℝ) / Ctot ∧ Ealt / (Calt : ℝ) < E / Ctot)) ∧
    (∃ idx : Fin H.ops.length,
      (∃ (w : ℕ) (B : Feature H.d w), P.model.net.stages idx = Stage.feature w B ∧
        ∀ {m : ℕ} (e : Fin m ↪ Fin w) (x : RVec H.d),
          swigluOut (compileFeature B e) x = swigluSub B (univ.image e) x ∧
          eu (swigluOut B x - swigluOut (compileFeature B e) x) ≤
            opNormRect (columns B.down (univ.image e)ᶜ) * eu (mask (univ.image e)ᶜ (acts B x))) ∨
      (∃ (f : Bank) (E : Experts H.d f), P.model.net.stages idx = Stage.experts f E ∧ 0 < f.experts ∧
        ∀ (ex : Fin f.experts) {m : ℕ} (e : Fin m ↪ Fin f.width) (x : RVec f.latent),
          (compileExpert (E.routed ex) e).run x = expertSub (E.routed ex) (univ.image e) x ∧
          eu ((E.routed ex).run x - (compileExpert (E.routed ex) e).run x) ≤
            opNormRect (columns (E.routed ex).down (univ.image e)ᶜ) *
              eu (mask (univ.image e)ᶜ (expertActs (E.routed ex) x)))) ∧
    (∀ cap, ValidCycleTrace (ledgerFromTrace (cycleTrace (planLedger H cap))) H.d H.vocab H.d (H.d / 2) cap ∧
      ((cycleTrace (planLedger H cap)).map TxEvent.bytes).sum = totalTraffic (planLedger H cap))}

/-- Pillar 4 Master Bridge: transitive inheritance across ALL 7 real Hub architectures in `family`
(`hubQwen3508B`, `hubQwen354B`, `hubQwen2505B`, `hubNemoChonk95B`, `hubDeepSeekV41`, `hubQwen38Flash180B`,
`v80ParetoHubCanonical`), unifying Modules #47–#51 (with `Qwen2.5-7B`'s physical tariff, 21-category ledger,
and conditional arithmetic witnesses certified separately in Sections 13–14 via `sevenTariff`, `sevenLedger`,
`tariffTraceBridge`, `qwenValidTraces`, `qwenCounts`, `qwenThresholds`, `qwenSpeedBudgets`, `matchedCrossovers`). -/
theorem sevenPromptSubcircuitBridge :
    ∀ H ∈ family,
      ExecutableCertificate H ∧ DecodeRegimeOptimized H ∧ promptLaw H := by
  intro H h
  have hdec := (sevenDecodeBridge H h).2.2.2
  obtain ⟨P, hcert⟩ := hdec.1
  have hv : 1 < H.vocab := (dimensions P.model.ok).2.2.1; have hv0 : 0 < H.vocab := by omega
  have hsafeP (c : Context H.vocab) (t : ℕ) : safeKernel (frozenVerifierOf P.model.net P.encoder c t) :=
    kernelCert hv _ (frozenProb P.model.net P.encoder c t hv0)
  refine ⟨sevenExecutableBridge H h, hdec, fun M c t => ?_,
    ⟨P, hcert, hsafeP, mtpParamAccounting H.d H.d 4 (H.d / 2) (mtpHalfFit H.d), ?_, ?_, fun cap => ?_⟩⟩
  · exact kernelCert hv _ (fun k u => normalized M.net (extendCtx c t k u) (t + k) hv0)
  · intro N U hh feat z a ha u μ hm
    obtain ⟨B, hB, huniq⟩ := mtpMultiFit hv0 P.model.net.head P.model.net.bias U hh feat z a ha u hm
    refine ⟨B, ⟨hB, fun c t hc fc ev K r0 s0 k u0 w =>
        refreshStateExact P.model.net U (fun _ => B) hc fc ev hv0 _ (hsafeP c t).1 K r0 s0 k u0 w,
      fun c t hc fc cap s0 hacc tr Bbase C auxCap Calt τ Ealt hval hprim haux hCalt hAltCap hτ hτ0 hdom => ?_⟩,
      fun B' hB' => huniq B' hB'.1⟩
    exact (endToEndDecodeWitness P.model.net U (fun _ => B) hc fc cap s0 (mtpHalfFit H.d) hv0
      (frozenVerifierOf P.model.net P.encoder c t) (hsafeP c t) hacc tr Bbase C auxCap Calt
      hval hprim haux hCalt hAltCap hτ hτ0 hdom).2.2.2
  · obtain ⟨idx, f, hf, hexp⟩ := familyHasFeature H h
    have hops : List.ofFn (fun i => tag (P.model.net.stages i)) = H.ops := congrArg HubSpec.ops P.model.shape
    have htag : tag (P.model.net.stages idx) = Op.feature f := by
      have hget := congrArg (fun l : List Op => l[idx.val]?) hops
      simp only [List.getElem?_ofFn, idx.isLt, ↓reduceDIte] at hget
      have h2 : H.ops[idx.val]? = some (Op.feature f) := by rw [List.getElem?_eq_getElem idx.isLt]; exact congrArg some hf
      exact Option.some.inj (hget.trans h2)
    refine ⟨idx, ?_⟩
    cases hst : P.model.net.stages idx with
    | delta _ _ => rw [hst] at htag; simp [tag] at htag
    | multi _ _ _ _ _ => rw [hst] at htag; simp [tag] at htag
    | readKV _ _ => rw [hst] at htag; simp [tag] at htag
    | feature w B => exact Or.inl ⟨w, B, rfl, fun e x => ⟨compileFeatureExact B e x, compileFeatureError B e x⟩⟩
    | experts f' E =>
      rw [hst] at htag; simp only [tag, Op.feature.injEq] at htag; subst htag
      exact Or.inr ⟨f', E, rfl, hexp, fun ex _ e x => ⟨compileExpertExact (E.routed ex) e x, compileExpertError (E.routed ex) e x⟩⟩
  · rw [(cycleTraceLedger (planLedger H cap)).1, (cycleTraceLedger (planLedger H cap)).2]
    refine ⟨⟨Nat.zero_lt_one, ?_, le_rfl, le_rfl, Nat.zero_lt_one, le_rfl, le_rfl⟩, rfl⟩
    exact Nat.mul_le_mul_left 4 (mtpParamAccounting H.d H.d 4 (H.d / 2) (mtpHalfFit H.d))

end

end Chord.V80.PromptSubcircuitAndMTP
