/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Chord.PipelineDynamicsV65

/-!
# Chord v6.6 — Visible Positive Dense Semantic Retrieval & Certified Geometric Paging

This module formalizes Section 4 of the Chord v6.6 specification (`trustLevel = 0`,
zero `sorry`), establishing the exact mathematical contracts required by the unified
multimodal + semantic evidence head:

1. **Conventions & Visible Positive Dense Retrieval**:
   Inverse temperature `τ ≥ 0` multiplies key-query inner products (`s_j = τ ⟨q, k_j⟩`).
   Over any visible record set `R : Finset ι` with positive null weight `u > 0` and positive
   source priors `ω_j > 0`, the dense evidence readout `visibleDenseRetrieval` has strictly
   positive denominator `Z_dense ≥ u`, returns `0` on empty visible memory, satisfies the
   dimension-free Euclidean convex-hull bound `‖y_dense‖₂² ≤ M²`, and is invariant under
   arbitrary perturbations outside `R`.
2. **Null-Aware Concentration & General Softmax Collapse**:
   Generalizes the `1/√64` unit-norm softmax collapse from extremal scores to arbitrary
   bounded inner products in `[-1, 1]`, proves the exact null-aware concentration criterion
   `9/10 ≤ a / (u + a + rest) ↔ 9 * (u + rest) ≤ a`, and derives an explicit sufficient
   inverse-temperature concentration theorem with positive null and positive source priors.
3. **Actual Geometric Page Partition, Causal Visible Builder, Deterministic Selection,
   Box+Ball Envelope, Capped Midpoint Proxy, Weighted Jensen `Z_lb`, Euclidean Error
   Certificate, Moving-Radius Update, & Refreshed-Summary Gradients**:
   Formalizes the disjoint page partition of visible records, concrete prefix-local
   page construction `buildVisiblePages`, deterministic tie-broken `selectTopPages`,
   weighted centroids/values, combined box+ball interval `[l_c, h_c]`, strictly positive
   capped midpoint proxy `pagedProxy lo hi m = min ((exp lo + exp hi) / 2) (2 * exp m)`,
   exact per-record error `|exp s_j - a_c| ≤ exp h_c - a_c`, weighted Jensen lower
   denominator `Z_lb ≤ Z_dense`, positive-tail convex-hull bound `‖y_paged‖₂² ≤ M²`,
   computable Euclidean error certificate `‖y_paged - y_dense‖₂² ≤ min (4 M²) ((2 M E_tail / Z_lb)²)`,
   informative-certificate regime `E_tail < Z_lb`, conservative online moving-radius
   update, and exact fixed-route derivatives differentiating through refreshed
   unopened-page payload summaries `V_c(v) = ∑_{j ∈ c} ω_j v_j`.
4. **Complete 2D Geometric Grounding Separation Witness & Deterministic Latest Lookup**:
   Constructs Astra's exact 2D geometric 99.685792%-mass missed-grounding witness via
   actual `buildVisiblePages`, `PagePartition`, `pageScoreHi`, `selectTopPages`,
   `pagedTailUncertainty`, `pagedRetrieval`, `visibleDenseRetrieval`, and deterministic
   `latestOpenedHit` (`q = (8, 8)`, 4 distractor pages of 128 alternating `(1,-1)/(-1,1)`
   keys with `h_c = 16`, 1 singleton target `k★ = (3/4, 3/4)` with `h_c = 12`), together
   with the positive address-coverage theorem showing deterministic latest-eligible
   opened lookup equals dense eligible lookup whenever all unopened `h_c < θ`.
5. **Concrete Multi-Read Nonlinear Terminal Fusion & Lipschitz Logit Margin**:
   Defines `terminalFusedLogits`, proves zero-fusion lexical baseline recovery, visibility
   congruence, Lipschitz error propagation preserving argmax token prediction, and a
   concrete mean-blind separation witness for multi-read nonlinear fusion.
-/

namespace Chord

open scoped BigOperators

section VectorHelpers

/-- Inner product of two real vectors on `Fin d`. -/
def vecDot {d : ℕ} (x y : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, x i * y i

/-- Pointwise vector subtraction on `Fin d`. -/
def vecSub {d : ℕ} (x y : Fin d → ℝ) : Fin d → ℝ :=
  fun i => x i - y i

/-- Pointwise vector addition on `Fin d`. -/
def vecAdd {d : ℕ} (x y : Fin d → ℝ) : Fin d → ℝ :=
  fun i => x i + y i

/-- Squared Euclidean norm `‖x‖₂² = ∑ i, (x i)²` is nonnegative. -/
theorem normSq_nonneg_v66 {d : ℕ} (x : Fin d → ℝ) : 0 ≤ normSq x :=
  Finset.sum_nonneg (fun _ _ => sq_nonneg _)

/-- Cauchy–Schwarz inequality in squared form on `Fin d → ℝ`. -/
theorem vecDot_sq_le_normSq_mul {d : ℕ} (x y : Fin d → ℝ) :
    (vecDot x y) ^ 2 ≤ normSq x * normSq y := by
  unfold vecDot normSq
  exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ x y

/-- Linear Cauchy–Schwarz inequality `|⟨x, y⟩| ≤ √(‖x‖₂²) · √(‖y‖₂²)`. -/
theorem abs_vecDot_le_sqrt_normSq {d : ℕ} (x y : Fin d → ℝ) :
    |vecDot x y| ≤ Real.sqrt (normSq x) * Real.sqrt (normSq y) := by
  have hsq : (vecDot x y) ^ 2 ≤ (Real.sqrt (normSq x) * Real.sqrt (normSq y)) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (normSq_nonneg_v66 x), Real.sq_sqrt (normSq_nonneg_v66 y)]
    exact vecDot_sq_le_normSq_mul x y
  have hnn : 0 ≤ Real.sqrt (normSq x) * Real.sqrt (normSq y) :=
    mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  have habs := sq_le_sq.mp hsq
  rwa [abs_of_nonneg hnn] at habs

/-- Euclidean triangle inequality for `√(normSq ·)` on `Fin d → ℝ`. -/
theorem sqrt_normSq_add_le {d : ℕ} (x y : Fin d → ℝ) :
    Real.sqrt (normSq (vecAdd x y)) ≤ Real.sqrt (normSq x) + Real.sqrt (normSq y) := by
  have hnn : 0 ≤ Real.sqrt (normSq x) + Real.sqrt (normSq y) :=
    add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  rw [Real.sqrt_le_iff]
  refine ⟨hnn, ?_⟩
  have hexp : normSq (vecAdd x y) = normSq x + 2 * vecDot x y + normSq y := by
    unfold normSq vecAdd vecDot
    have h1 : ∀ i : Fin d, (x i + y i) ^ 2 = x i ^ 2 + 2 * (x i * y i) + y i ^ 2 := fun i => by ring
    simp_rw [h1, Finset.sum_add_distrib, ← Finset.mul_sum]
  have hcs : vecDot x y ≤ Real.sqrt (normSq x) * Real.sqrt (normSq y) :=
    (le_abs_self _).trans (abs_vecDot_le_sqrt_normSq x y)
  have hsq : (Real.sqrt (normSq x) + Real.sqrt (normSq y)) ^ 2 =
      normSq x + 2 * (Real.sqrt (normSq x) * Real.sqrt (normSq y)) + normSq y := by
    ring_nf
    rw [Real.sq_sqrt (normSq_nonneg_v66 x), Real.sq_sqrt (normSq_nonneg_v66 y)]
  linarith

/-- Euclidean triangle inequality for subtraction `‖x - z‖₂ ≤ ‖x - y‖₂ + ‖y - z‖₂`. -/
theorem sqrt_normSq_sub_triangle {d : ℕ} (x y z : Fin d → ℝ) :
    Real.sqrt (normSq (vecSub x z)) ≤
      Real.sqrt (normSq (vecSub x y)) + Real.sqrt (normSq (vecSub y z)) := by
  have heq : vecSub x z = vecAdd (vecSub x y) (vecSub y z) := by
    funext i; simp [vecSub, vecAdd]
  rw [heq]
  exact sqrt_normSq_add_le (vecSub x y) (vecSub y z)

/-- Squared Euclidean triangle inequality for `vecSub`: if `‖x‖₂² ≤ M²` and `‖y‖₂² ≤ M²`,
then `‖x - y‖₂² ≤ 4 * M²`. -/
theorem normSq_vecSub_le_four_sq {d : ℕ} {x y : Fin d → ℝ} {M : ℝ}
    (hM : 0 ≤ M) (hx : normSq x ≤ M ^ 2) (hy : normSq y ≤ M ^ 2) :
    normSq (vecSub x y) ≤ (2 * M) ^ 2 := by
  have hneg : normSq (fun i => -y i) = normSq y := by
    unfold normSq; exact Finset.sum_congr rfl (fun i _ => by ring)
  have hsub : vecSub x y = vecAdd x (fun i => -y i) := by
    funext i; simp [vecSub, vecAdd, sub_eq_add_neg]
  have hsx : Real.sqrt (normSq x) ≤ M := Real.sqrt_le_iff.mpr ⟨hM, hx⟩
  have hsy : Real.sqrt (normSq y) ≤ M := Real.sqrt_le_iff.mpr ⟨hM, hy⟩
  have htri : Real.sqrt (normSq (vecSub x y)) ≤ 2 * M := by
    rw [hsub]
    calc Real.sqrt (normSq (vecAdd x (fun i => -y i)))
        ≤ Real.sqrt (normSq x) + Real.sqrt (normSq (fun i => -y i)) := sqrt_normSq_add_le _ _
      _ = Real.sqrt (normSq x) + Real.sqrt (normSq y) := by rw [hneg]
      _ ≤ M + M := add_le_add hsx hsy
      _ = 2 * M := by ring
  have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg _) htri 2
  rwa [Real.sq_sqrt (normSq_nonneg_v66 _)] at hsq

/-- Weighted finite-sum Euclidean bound: if `∀ j ∈ S, 0 ≤ w j` and `‖v j‖₂² ≤ M²`,
then `‖∑ j ∈ S, w j • v j‖₂² ≤ (∑ j ∈ S, w j)² · M²` (dimension-free). -/
theorem weighted_sum_normSq_le {ι : Type*} {d : ℕ} (S : Finset ι)
    (w : ι → ℝ) (v : ι → Fin d → ℝ) (M : ℝ)
    (hw : ∀ j ∈ S, 0 ≤ w j)
    (hv : ∀ j ∈ S, normSq (v j) ≤ M ^ 2) :
    normSq (fun r => ∑ j ∈ S, w j * v j r) ≤ (∑ j ∈ S, w j) ^ 2 * M ^ 2 := by
  unfold normSq
  have hcoord : ∀ r : Fin d,
      (∑ j ∈ S, w j * v j r) ^ 2 ≤ (∑ j ∈ S, w j) * (∑ j ∈ S, w j * (v j r) ^ 2) := by
    intro r
    have hsplit : ∑ j ∈ S, w j * v j r =
        ∑ j ∈ S, Real.sqrt (w j) * (Real.sqrt (w j) * v j r) := by
      refine Finset.sum_congr rfl (fun j hj => ?_)
      rw [← mul_assoc, Real.mul_self_sqrt (hw j hj)]
    rw [hsplit]
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq S
      (fun j => Real.sqrt (w j)) (fun j => Real.sqrt (w j) * v j r)
    have h1 : ∑ j ∈ S, (Real.sqrt (w j)) ^ 2 = ∑ j ∈ S, w j :=
      Finset.sum_congr rfl (fun j hj => Real.sq_sqrt (hw j hj))
    have h2 : ∑ j ∈ S, (Real.sqrt (w j) * v j r) ^ 2 = ∑ j ∈ S, w j * (v j r) ^ 2 := by
      refine Finset.sum_congr rfl (fun j hj => ?_)
      rw [mul_pow, Real.sq_sqrt (hw j hj)]
    rwa [h1, h2] at hcs
  calc
    ∑ r : Fin d, (∑ j ∈ S, w j * v j r) ^ 2
        ≤ ∑ r : Fin d, (∑ j ∈ S, w j) * (∑ j ∈ S, w j * (v j r) ^ 2) :=
          Finset.sum_le_sum (fun r _ => hcoord r)
    _ = (∑ j ∈ S, w j) * ∑ r : Fin d, ∑ j ∈ S, w j * (v j r) ^ 2 := by
          rw [← Finset.mul_sum]
    _ = (∑ j ∈ S, w j) * ∑ j ∈ S, w j * normSq (v j) := by
          congr 1
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl (fun j _ => ?_)
          unfold normSq
          rw [← Finset.mul_sum]
    _ ≤ (∑ j ∈ S, w j) * ∑ j ∈ S, w j * M ^ 2 := by
          have hW : 0 ≤ ∑ j ∈ S, w j := Finset.sum_nonneg hw
          exact mul_le_mul_of_nonneg_left
            (Finset.sum_le_sum (fun j hj => mul_le_mul_of_nonneg_left (hv j hj) (hw j hj))) hW
    _ = (∑ j ∈ S, w j) ^ 2 * M ^ 2 := by
          rw [← Finset.sum_mul]; ring

/-- Signed weighted-sum Euclidean bound: `‖∑ j ∈ S, c j • v j‖₂² ≤ (∑ j ∈ S, |c j|)² · M²`
whenever `∀ j ∈ S, ‖v j‖₂² ≤ M²`. -/
theorem signed_weighted_sum_normSq_le {ι : Type*} {d : ℕ} (S : Finset ι)
    (c : ι → ℝ) (v : ι → Fin d → ℝ) (M : ℝ)
    (hv : ∀ j ∈ S, normSq (v j) ≤ M ^ 2) :
    normSq (fun r => ∑ j ∈ S, c j * v j r) ≤ (∑ j ∈ S, |c j|) ^ 2 * M ^ 2 := by
  have habs_le : ∀ r : Fin d,
      (∑ j ∈ S, c j * v j r) ^ 2 ≤ (∑ j ∈ S, |c j| * |v j r|) ^ 2 := by
    intro r
    have h1 : |∑ j ∈ S, c j * v j r| ≤ ∑ j ∈ S, |c j| * |v j r| := by
      calc |∑ j ∈ S, c j * v j r|
          ≤ ∑ j ∈ S, |c j * v j r| := Finset.abs_sum_le_sum_abs _ _
        _ = ∑ j ∈ S, |c j| * |v j r| := Finset.sum_congr rfl (fun j _ => abs_mul _ _)
    rw [← sq_abs (∑ j ∈ S, c j * v j r)]
    exact pow_le_pow_left₀ (abs_nonneg _) h1 2
  have hstep1 : normSq (fun r => ∑ j ∈ S, c j * v j r) ≤
      normSq (fun r => ∑ j ∈ S, |c j| * |v j r|) :=
    Finset.sum_le_sum (fun r _ => habs_le r)
  have hvabs : ∀ j ∈ S, normSq (fun r => |v j r|) ≤ M ^ 2 := by
    intro j hj
    have heq : normSq (fun r => |v j r|) = normSq (v j) := by
      unfold normSq; exact Finset.sum_congr rfl (fun r _ => sq_abs _)
    rw [heq]; exact hv j hj
  exact hstep1.trans (weighted_sum_normSq_le S (fun j => |c j|) (fun j r => |v j r|) M
    (fun j _ => abs_nonneg _) hvabs)

end VectorHelpers

/-!
## 1. Visible Positive Dense Semantic Retrieval & Null-Aware Concentration
-/
section DenseSemanticRetrieval

/-- Dense positive semantic normalizer `Z_dense = u + ∑ j ∈ R, ω j * exp (s j)`. -/
noncomputable def visibleDenseZ {ι : Type*} (R : Finset ι) (u : ℝ)
    (ω s : ι → ℝ) : ℝ :=
  u + ∑ j ∈ R, ω j * Real.exp (s j)

/-- Dense positive semantic retrieval output on visible record set `R` with positive null weight
`u > 0`, positive source priors `ω`, logit scores `s`, and payloads `v : ι → Fin d → ℝ`. -/
noncomputable def visibleDenseRetrieval {ι : Type*} {d : ℕ} (R : Finset ι) (u : ℝ)
    (ω s : ι → ℝ) (v : ι → Fin d → ℝ) : Fin d → ℝ :=
  fun r => (∑ j ∈ R, ω j * Real.exp (s j) * v j r) / visibleDenseZ R u ω s

/-- Dense normalizer is at least the null weight `u`. -/
theorem visibleDenseZ_ge_null {ι : Type*} (R : Finset ι) {u : ℝ} {ω s : ι → ℝ}
    (hω : ∀ j ∈ R, 0 ≤ ω j) :
    u ≤ visibleDenseZ R u ω s := by
  unfold visibleDenseZ
  have hsum : 0 ≤ ∑ j ∈ R, ω j * Real.exp (s j) :=
    Finset.sum_nonneg (fun j hj => mul_nonneg (hω j hj) (le_of_lt (Real.exp_pos _)))
  linarith

/-- Strict positivity of the dense semantic normalizer when `u > 0` and priors are nonnegative. -/
theorem visibleDenseZ_pos {ι : Type*} (R : Finset ι) {u : ℝ} {ω s : ι → ℝ}
    (hu : 0 < u) (hω : ∀ j ∈ R, 0 ≤ ω j) :
    0 < visibleDenseZ R u ω s :=
  lt_of_lt_of_le hu (visibleDenseZ_ge_null R hω)

/-- Abstention on empty visible evidence: when no visible record exists, dense retrieval returns `0`. -/
theorem visibleDenseRetrieval_empty {ι : Type*} {d : ℕ} (u : ℝ)
    (ω s : ι → ℝ) (v : ι → Fin d → ℝ) :
    visibleDenseRetrieval (∅ : Finset ι) u ω s v = 0 := by
  funext r
  simp [visibleDenseRetrieval]

/-- Visibility congruence for dense semantic retrieval: perturbing scores, priors, or payloads
outside `R` leaves `visibleDenseRetrieval` unchanged. -/
theorem visibleDenseRetrieval_congr {ι : Type*} {d : ℕ} (R : Finset ι) (u : ℝ)
    {ω₁ ω₂ s₁ s₂ : ι → ℝ} {v₁ v₂ : ι → Fin d → ℝ}
    (hω : ∀ j ∈ R, ω₁ j = ω₂ j)
    (hs : ∀ j ∈ R, s₁ j = s₂ j)
    (hv : ∀ j ∈ R, v₁ j = v₂ j) :
    visibleDenseRetrieval R u ω₁ s₁ v₁ = visibleDenseRetrieval R u ω₂ s₂ v₂ := by
  funext r
  unfold visibleDenseRetrieval visibleDenseZ
  have hz : ∑ j ∈ R, ω₁ j * Real.exp (s₁ j) = ∑ j ∈ R, ω₂ j * Real.exp (s₂ j) :=
    Finset.sum_congr rfl (fun j hj => by rw [hω j hj, hs j hj])
  have hnum : ∑ j ∈ R, ω₁ j * Real.exp (s₁ j) * v₁ j r =
      ∑ j ∈ R, ω₂ j * Real.exp (s₂ j) * v₂ j r :=
    Finset.sum_congr rfl (fun j hj => by rw [hω j hj, hs j hj, hv j hj])
  rw [hz, hnum]

/-- Dimension-free Euclidean convex-hull bound for visible positive dense retrieval:
if `u > 0`, `ω j ≥ 0`, and `‖v j‖₂² ≤ M²` on `R`, then `‖y_dense‖₂² ≤ M²`. -/
theorem visibleDenseRetrieval_normSq_le {ι : Type*} {d : ℕ} (R : Finset ι)
    {u M : ℝ} {ω s : ι → ℝ} {v : ι → Fin d → ℝ}
    (hu : 0 < u)
    (hω : ∀ j ∈ R, 0 ≤ ω j) (hv : ∀ j ∈ R, normSq (v j) ≤ M ^ 2) :
    normSq (visibleDenseRetrieval R u ω s v) ≤ M ^ 2 := by
  set Z := visibleDenseZ R u ω s
  have hZpos : 0 < Z := visibleDenseZ_pos R hu hω
  set w : ι → ℝ := fun j => ω j * Real.exp (s j)
  have hw : ∀ j ∈ R, 0 ≤ w j := fun j hj => mul_nonneg (hω j hj) (le_of_lt (Real.exp_pos _))
  have hWleZ : ∑ j ∈ R, w j ≤ Z := by
    dsimp only [Z, w, visibleDenseZ]; linarith
  have hWnn : 0 ≤ ∑ j ∈ R, w j := Finset.sum_nonneg hw
  have hnum := weighted_sum_normSq_le R w v M hw hv
  have heq : normSq (visibleDenseRetrieval R u ω s v) =
      normSq (fun r => ∑ j ∈ R, w j * v j r) / Z ^ 2 := by
    unfold normSq visibleDenseRetrieval
    simp_rw [div_pow, div_eq_mul_inv, ← Finset.sum_mul]
    rfl
  rw [heq, div_le_iff₀ (sq_pos_of_pos hZpos)]
  calc
    normSq (fun r => ∑ j ∈ R, w j * v j r)
        ≤ (∑ j ∈ R, w j) ^ 2 * M ^ 2 := hnum
    _ ≤ Z ^ 2 * M ^ 2 :=
          mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hWnn hWleZ 2) (sq_nonneg M)
    _ = M ^ 2 * Z ^ 2 := by ring

/-- **General `1/√64` Unit-Norm Softmax Collapse Theorem (P1-7):**
For ANY bounded inner products `rawDot j ∈ [-1, 1]` divided by `√64 = 8`, with at least `1024`
visible records (`1023` distractors) and any nonnegative null weight `u ≥ 0`, the target mass
is strictly less than `1 / 700` (`< 0.143%`). -/
theorem unit_norm_sqrt64_collapse_v66 {ι : Type*} (R : Finset ι) (jStar : ι)
    (hjStar : jStar ∈ R) (hcard : 1024 ≤ R.card)
    (u : ℝ) (hu : 0 ≤ u) (rawDot : ι → ℝ)
    (hbound : ∀ j ∈ R, -1 ≤ rawDot j ∧ rawDot j ≤ 1) :
    Real.exp (rawDot jStar / 8) / (u + ∑ j ∈ R, Real.exp (rawDot j / 8)) < 1 / 700 := by
  classical
  have hstar_le : Real.exp (rawDot jStar / 8) ≤ Real.exp (1 / 8) :=
    Real.exp_le_exp.mpr (by linarith [(hbound jStar hjStar).2])
  have hrest_ge : ∀ j ∈ R.erase jStar, Real.exp (-1 / 8) ≤ Real.exp (rawDot j / 8) := by
    intro j hj
    exact Real.exp_le_exp.mpr (by linarith [(hbound j (Finset.mem_of_mem_erase hj)).1])
  have hcard_erase : (1023 : ℝ) ≤ ((R.erase jStar).card : ℝ) := by
    have h1 : (R.erase jStar).card = R.card - 1 := Finset.card_erase_of_mem hjStar
    have h2 : 1023 ≤ (R.erase jStar).card := by omega
    exact_mod_cast h2
  have hsum_split : ∑ j ∈ R, Real.exp (rawDot j / 8) =
      Real.exp (rawDot jStar / 8) + ∑ j ∈ R.erase jStar, Real.exp (rawDot j / 8) := by
    rw [← Finset.add_sum_erase _ _ hjStar]
  have hsum_erase_ge : (1023 : ℝ) * Real.exp (-1 / 8) ≤
      ∑ j ∈ R.erase jStar, Real.exp (rawDot j / 8) := by
    calc (1023 : ℝ) * Real.exp (-1 / 8)
        ≤ ((R.erase jStar).card : ℝ) * Real.exp (-1 / 8) :=
          mul_le_mul_of_nonneg_right hcard_erase (le_of_lt (Real.exp_pos _))
      _ = ∑ _j ∈ R.erase jStar, Real.exp (-1 / 8) := by
          rw [Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ j ∈ R.erase jStar, Real.exp (rawDot j / 8) :=
          Finset.sum_le_sum hrest_ge
  have hexp_le : Real.exp (1 / 4 : ℝ) ≤ 4 / 3 := by
    have h1 : (3 / 4 : ℝ) ≤ Real.exp (-(1 / 4 : ℝ)) := by
      have := Real.add_one_le_exp (-(1 / 4 : ℝ))
      linarith
    rw [Real.exp_neg] at h1
    have hpos : (0 : ℝ) < 3 / 4 := by norm_num
    have h2 := inv_anti₀ hpos h1
    rw [inv_inv] at h2
    linarith
  have hratio : Real.exp (1 / 8 : ℝ) ≤ (4 / 3 : ℝ) * Real.exp (-1 / 8 : ℝ) := by
    have heq : Real.exp (1 / 8 : ℝ) = Real.exp (1 / 4 : ℝ) * Real.exp (-1 / 8 : ℝ) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [heq]
    exact mul_le_mul_of_nonneg_right hexp_le (le_of_lt (Real.exp_pos _))
  have hden_pos : 0 < u + ∑ j ∈ R, Real.exp (rawDot j / 8) := by
    have hs : 0 < ∑ j ∈ R, Real.exp (rawDot j / 8) := by
      rw [hsum_split]
      have h1 := Real.exp_pos (rawDot jStar / 8)
      have h2 := Finset.sum_nonneg
        (fun j (_ : j ∈ R.erase jStar) => le_of_lt (Real.exp_pos (rawDot j / 8)))
      linarith
    linarith
  rw [div_lt_div_iff₀ hden_pos (by norm_num : (0 : ℝ) < 700), one_mul]
  rw [hsum_split]
  have hpos_m : 0 < Real.exp (-1 / 8 : ℝ) := Real.exp_pos _
  have h699 : 699 * Real.exp (rawDot jStar / 8) ≤ 932 * Real.exp (-1 / 8 : ℝ) := by
    calc 699 * Real.exp (rawDot jStar / 8)
        ≤ 699 * Real.exp (1 / 8 : ℝ) := by linarith
      _ ≤ 699 * ((4 / 3 : ℝ) * Real.exp (-1 / 8 : ℝ)) := by linarith
      _ = 932 * Real.exp (-1 / 8 : ℝ) := by ring
  linarith

/-- Exact null-aware 90% concentration criterion (P1-7):
`9/10 ≤ a / (u + a + rest) ↔ 9 * (u + rest) ≤ a` whenever `0 < u + a + rest`. -/
theorem null_aware_mass_ge_nine_tenths_iff {a u rest : ℝ} (hden : 0 < u + a + rest) :
    (9 : ℝ) / 10 ≤ a / (u + a + rest) ↔ 9 * (u + rest) ≤ a := by
  rw [div_le_div_iff₀ (by norm_num : (0 : ℝ) < 10) hden]
  constructor <;> intro h <;> linarith

/-- **Null-Aware Learned Inverse-Temperature Concentration Theorem (P1-7):**
Here `τ ≥ 0` is the **inverse temperature** multiplying raw scores (`score j = τ * s j`).
With positive null `u > 0`, positive source priors `ω`, score separation `s j ≤ s jStar - Δ`,
if `τ` clears BOTH the null weight (`18 * u ≤ ω jStar * exp (τ * s jStar)`) AND the total
distractor prior mass (`18 * ∑_{j≠★} ω j ≤ ω jStar * exp (τ * Δ)`), then the target captures
at least `9/10` unconditional retrieval mass. -/
theorem learned_inv_temp_concentration_with_null {ι : Type*} [DecidableEq ι]
    (R : Finset ι) (jStar : ι) (hjStar : jStar ∈ R) {u τ Δ : ℝ} {ω s : ι → ℝ}
    (hu : 0 < u) (hτ : 0 ≤ τ)
    (hω_pos : ∀ j ∈ R, 0 < ω j)
    (hgap : ∀ j ∈ R.erase jStar, s j ≤ s jStar - Δ)
    (hnull_clear : 18 * u ≤ ω jStar * Real.exp (τ * s jStar))
    (hdist_clear : 18 * (∑ j ∈ R.erase jStar, ω j) ≤ ω jStar * Real.exp (τ * Δ)) :
    (9 : ℝ) / 10 ≤
      (ω jStar * Real.exp (τ * s jStar)) / visibleDenseZ R u ω (fun j => τ * s j) := by
  have hω_nn : ∀ j ∈ R, 0 ≤ ω j := fun j hj => le_of_lt (hω_pos j hj)
  have hZpos : 0 < visibleDenseZ R u ω (fun j => τ * s j) :=
    visibleDenseZ_pos R hu hω_nn
  set a := ω jStar * Real.exp (τ * s jStar)
  set rest := ∑ j ∈ R.erase jStar, ω j * Real.exp (τ * s j)
  have hZeq : visibleDenseZ R u ω (fun j => τ * s j) = u + a + rest := by
    unfold visibleDenseZ
    rw [← Finset.add_sum_erase _ _ hjStar]
    ring
  rw [hZeq] at hZpos ⊢
  rw [null_aware_mass_ge_nine_tenths_iff hZpos]
  have hrest_le : rest ≤ (∑ j ∈ R.erase jStar, ω j) * Real.exp (τ * (s jStar - Δ)) := by
    calc rest
        ≤ ∑ j ∈ R.erase jStar, ω j * Real.exp (τ * (s jStar - Δ)) := by
          refine Finset.sum_le_sum (fun j hj => ?_)
          have hωj : 0 ≤ ω j := hω_nn j (Finset.mem_of_mem_erase hj)
          exact mul_le_mul_of_nonneg_left
            (Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (hgap j hj) hτ)) hωj
      _ = (∑ j ∈ R.erase jStar, ω j) * Real.exp (τ * (s jStar - Δ)) := by
          rw [← Finset.sum_mul]
  have hexp_split : Real.exp (τ * (s jStar - Δ)) * Real.exp (τ * Δ) = Real.exp (τ * s jStar) := by
    rw [← Real.exp_add]; congr 1; ring
  have h18_rest : 18 * rest ≤ a := by
    have hpos_d : 0 < Real.exp (τ * Δ) := Real.exp_pos _
    have h1 : 18 * rest * Real.exp (τ * Δ) ≤ a * Real.exp (τ * Δ) := by
      calc 18 * rest * Real.exp (τ * Δ)
          ≤ 18 * ((∑ j ∈ R.erase jStar, ω j) * Real.exp (τ * (s jStar - Δ))) * Real.exp (τ * Δ) := by
            have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hrest_le (by norm_num : (0 : ℝ) ≤ 18)) (le_of_lt hpos_d)
            exact this
        _ = (18 * ∑ j ∈ R.erase jStar, ω j) * (Real.exp (τ * (s jStar - Δ)) * Real.exp (τ * Δ)) := by ring
        _ = (18 * ∑ j ∈ R.erase jStar, ω j) * Real.exp (τ * s jStar) := by rw [hexp_split]
        _ ≤ (ω jStar * Real.exp (τ * Δ)) * Real.exp (τ * s jStar) :=
            mul_le_mul_of_nonneg_right hdist_clear (le_of_lt (Real.exp_pos _))
        _ = a * Real.exp (τ * Δ) := by dsimp only [a]; ring
    exact le_of_mul_le_mul_right h1 hpos_d
  linarith

end DenseSemanticRetrieval

/-!
## 2. Actual Geometric Page Partition, Box+Ball Envelope, Capped Midpoint Proxy,
      Weighted Jensen `Z_lb`, Euclidean Error Certificate, Moving-Radius, & Gradients
-/
section CertifiedGeometricPaging

/-- A semantic evidence page partitioning a finite subset of visible records (`P0-7`, `P0-8`),
storing exact page prior weight `W_c`, weighted key centroid `kBar`, weighted value sum `vSum`,
Euclidean ball radius `ballRadius`, and coordinatewise bounding box `[kLo, kHi]`. -/
structure SemanticPage (ι : Type*) (dK dV : ℕ) where
  /-- Visible record indices belonging to this page. -/
  members : Finset ι
  /-- Positive sum of source priors `W_c = ∑ j ∈ members, ω j`. -/
  W : ℝ
  /-- Weighted key centroid `kBar = (∑ j ∈ members, ω j • k j) / W`. -/
  kBar : Fin dK → ℝ
  /-- Weighted payload sum `vSum = ∑ j ∈ members, ω j • v j`. -/
  vSum : Fin dV → ℝ
  /-- Euclidean ball radius around `kBar` covering all page keys. -/
  ballRadius : ℝ
  /-- Coordinatewise lower corner of the page key bounding box. -/
  kLo : Fin dK → ℝ
  /-- Coordinatewise upper corner of the page key bounding box. -/
  kHi : Fin dK → ℝ

/-- Geometric soundness predicate tying a `SemanticPage` to the underlying visible keys `k`,
values `v`, and positive priors `ω`. -/
structure PageValid {ι : Type*} {dK dV : ℕ} (p : SemanticPage ι dK dV)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) : Prop where
  /-- Every member carries a strictly positive prior weight. -/
  prior_pos : ∀ j ∈ p.members, 0 < ω j
  /-- Page weight sum equals `∑ j ∈ members, ω j`. -/
  W_eq : p.W = ∑ j ∈ p.members, ω j
  /-- Page weight sum is strictly positive (nonempty page). -/
  W_pos : 0 < p.W
  /-- Exact weighted key centroid identity `W • kBar = ∑ j ∈ members, ω j • k j`. -/
  kBar_eq : ∀ r : Fin dK, p.W * p.kBar r = ∑ j ∈ p.members, ω j * k j r
  /-- Exact weighted payload sum identity `vSum = ∑ j ∈ members, ω j • v j`. -/
  vSum_eq : ∀ r : Fin dV, p.vSum r = ∑ j ∈ p.members, ω j * v j r
  /-- Ball radius is nonnegative. -/
  R_nonneg : 0 ≤ p.ballRadius
  /-- Every page key lies inside the Euclidean ball `‖k j - kBar‖₂² ≤ ballRadius²`. -/
  ball_cover : ∀ j ∈ p.members, normSq (vecSub (k j) p.kBar) ≤ p.ballRadius ^ 2
  /-- Every page key lies inside the coordinatewise box `[kLo, kHi]`. -/
  box_cover : ∀ j ∈ p.members, ∀ r : Fin dK, p.kLo r ≤ k j r ∧ k j r ≤ p.kHi r

/-- Disjoint page partition of the visible record set `R : Finset ι`. -/
structure PagePartition {ι P : Type*} [DecidableEq ι] {dK dV : ℕ}
    (R : Finset ι) (pages : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) : Prop where
  /-- Every page is geometrically valid. -/
  valid : ∀ c ∈ pages, PageValid (pageOf c) ω k v
  /-- Distinct pages have disjoint member sets. -/
  disjoint : (pages : Set P).PairwiseDisjoint (fun c => (pageOf c).members)
  /-- The union of all page member sets equals the visible record set `R`. -/
  cover : pages.biUnion (fun c => (pageOf c).members) = R

/-- Weighted centroid score `m_c = τ ⟨q, kBar_c⟩`. -/
def pageCentroidScore {ι : Type*} {dK dV : ℕ} (τ : ℝ) (q : Fin dK → ℝ)
    (p : SemanticPage ι dK dV) : ℝ :=
  τ * vecDot q p.kBar

/-- Coordinatewise bounding-box lower score `l_box = τ ∑_r (if 0 ≤ q_r then q_r kLo_r else q_r kHi_r)`. -/
noncomputable def pageBoxLo {ι : Type*} {dK dV : ℕ} (τ : ℝ) (q : Fin dK → ℝ)
    (p : SemanticPage ι dK dV) : ℝ :=
  τ * ∑ r : Fin dK, if 0 ≤ q r then q r * p.kLo r else q r * p.kHi r

/-- Coordinatewise bounding-box upper score `h_box = τ ∑_r (if 0 ≤ q_r then q_r kHi_r else q_r kLo_r)`. -/
noncomputable def pageBoxHi {ι : Type*} {dK dV : ℕ} (τ : ℝ) (q : Fin dK → ℝ)
    (p : SemanticPage ι dK dV) : ℝ :=
  τ * ∑ r : Fin dK, if 0 ≤ q r then q r * p.kHi r else q r * p.kLo r

/-- Combined box+ball lower score bound `l_c = max (l_box, m_c - τ ‖q‖₂ R_c)`. -/
noncomputable def pageScoreLo {ι : Type*} {dK dV : ℕ} (τ : ℝ) (q : Fin dK → ℝ)
    (p : SemanticPage ι dK dV) : ℝ :=
  max (pageBoxLo τ q p) (pageCentroidScore τ q p - τ * Real.sqrt (normSq q) * p.ballRadius)

/-- Combined box+ball upper score bound `h_c = min (h_box, m_c + τ ‖q‖₂ R_c)`. -/
noncomputable def pageScoreHi {ι : Type*} {dK dV : ℕ} (τ : ℝ) (q : Fin dK → ℝ)
    (p : SemanticPage ι dK dV) : ℝ :=
  min (pageBoxHi τ q p) (pageCentroidScore τ q p + τ * Real.sqrt (normSq q) * p.ballRadius)

/-- **Squared Cauchy–Schwarz Page Envelope (valid for any real `τ`, `P2-4`):**
`(τ ⟨q, k - kBar⟩)² ≤ τ² ‖q‖₂² R²`. -/
theorem page_score_envelope_sq {dK : ℕ} (τ : ℝ) (q k kBar : Fin dK → ℝ) {R : ℝ}
    (hball : normSq (vecSub k kBar) ≤ R ^ 2) :
    (τ * vecDot q (vecSub k kBar)) ^ 2 ≤ τ ^ 2 * normSq q * R ^ 2 := by
  rw [mul_pow]
  have hcs := vecDot_sq_le_normSq_mul q (vecSub k kBar)
  have h1 : (vecDot q (vecSub k kBar)) ^ 2 ≤ normSq q * R ^ 2 :=
    hcs.trans (mul_le_mul_of_nonneg_left hball (normSq_nonneg_v66 q))
  have h2 := mul_le_mul_of_nonneg_left h1 (sq_nonneg τ)
  linarith

/-- **Linear Box+Ball Score Envelope Theorem (P0-7, P2-4):**
For any nonnegative inverse temperature `τ ≥ 0`, every record `j ∈ p.members` has its exact
logit score `s_j = τ ⟨q, k_j⟩` trapped in `[pageScoreLo τ q p, pageScoreHi τ q p]`. -/
theorem page_score_in_interval {ι : Type*} {dK dV : ℕ} {p : SemanticPage ι dK dV}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) {τ : ℝ} (hτ : 0 ≤ τ) (q : Fin dK → ℝ)
    {j : ι} (hj : j ∈ p.members) :
    pageScoreLo τ q p ≤ τ * vecDot q (k j) ∧ τ * vecDot q (k j) ≤ pageScoreHi τ q p := by
  -- 1. Box bounds
  have hbox_lo : pageBoxLo τ q p ≤ τ * vecDot q (k j) := by
    unfold pageBoxLo vecDot
    refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum (fun r _ => ?_)) hτ
    have hbr := hp.box_cover j hj r
    by_cases hq : 0 ≤ q r
    · simp only [hq, ↓reduceIte]
      exact mul_le_mul_of_nonneg_left hbr.1 hq
    · simp only [hq, ↓reduceIte]
      have hqneg : q r ≤ 0 := le_of_not_ge hq
      exact mul_le_mul_of_nonpos_left hbr.2 hqneg
  have hbox_hi : τ * vecDot q (k j) ≤ pageBoxHi τ q p := by
    unfold pageBoxHi vecDot
    refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum (fun r _ => ?_)) hτ
    have hbr := hp.box_cover j hj r
    by_cases hq : 0 ≤ q r
    · simp only [hq, ↓reduceIte]
      exact mul_le_mul_of_nonneg_left hbr.2 hq
    · simp only [hq, ↓reduceIte]
      have hqneg : q r ≤ 0 := le_of_not_ge hq
      exact mul_le_mul_of_nonpos_left hbr.1 hqneg
  -- 2. Ball bounds via linear Cauchy–Schwarz
  have hdiff : vecDot q (k j) - vecDot q p.kBar = vecDot q (vecSub (k j) p.kBar) := by
    unfold vecDot vecSub
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun r _ => by ring)
  have hrad : Real.sqrt (normSq (vecSub (k j) p.kBar)) ≤ p.ballRadius :=
    Real.sqrt_le_iff.mpr ⟨hp.R_nonneg, hp.ball_cover j hj⟩
  have habs_dot : |vecDot q (vecSub (k j) p.kBar)| ≤ Real.sqrt (normSq q) * p.ballRadius :=
    (abs_vecDot_le_sqrt_normSq q _).trans
      (mul_le_mul_of_nonneg_left hrad (Real.sqrt_nonneg _))
  have hball_abs : |τ * vecDot q (k j) - pageCentroidScore τ q p| ≤
      τ * Real.sqrt (normSq q) * p.ballRadius := by
    unfold pageCentroidScore
    have hfac : τ * vecDot q (k j) - τ * vecDot q p.kBar = τ * vecDot q (vecSub (k j) p.kBar) := by
      rw [← mul_sub, hdiff]
    rw [hfac, abs_mul, abs_of_nonneg hτ, mul_assoc]
    exact mul_le_mul_of_nonneg_left habs_dot hτ
  have hball_both := abs_le.mp hball_abs
  constructor
  · exact max_le hbox_lo (by linarith)
  · exact le_min hbox_hi (by linarith)

/-- Weighted centroid score equals the weighted average of member scores:
`p.W * pageCentroidScore τ q p = ∑ j ∈ p.members, ω j * (τ * vecDot q (k j))`. -/
theorem pageCentroidScore_weighted_avg {ι : Type*} {dK dV : ℕ} {p : SemanticPage ι dK dV}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) (τ : ℝ) (q : Fin dK → ℝ) :
    p.W * pageCentroidScore τ q p = ∑ j ∈ p.members, ω j * (τ * vecDot q (k j)) := by
  unfold pageCentroidScore vecDot
  calc p.W * (τ * ∑ r : Fin dK, q r * p.kBar r)
      = τ * ∑ r : Fin dK, q r * (p.W * p.kBar r) := by
        rw [← mul_assoc, mul_comm p.W τ, mul_assoc, Finset.mul_sum]
        congr 1; refine Finset.sum_congr rfl (fun r _ => by ring)
    _ = τ * ∑ r : Fin dK, q r * (∑ j ∈ p.members, ω j * k j r) := by
        congr 1; refine Finset.sum_congr rfl (fun r _ => by rw [hp.kBar_eq r])
    _ = τ * ∑ j ∈ p.members, ∑ r : Fin dK, ω j * (q r * k j r) := by
        congr 1
        simp_rw [Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl (fun j _ => Finset.sum_congr rfl (fun r _ => by ring))
    _ = ∑ j ∈ p.members, ω j * (τ * ∑ r : Fin dK, q r * k j r) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        rw [← Finset.mul_sum]; ring

/-- **Weighted Jensen Exponential Lower Bound (P0-7):**
Using only `Real.add_one_le_exp` and the weighted-centroid identity,
`p.W * exp (m_c) ≤ ∑ j ∈ p.members, ω j * exp (s_j)`. -/
theorem page_weighted_jensen_exp {ι : Type*} {dK dV : ℕ} {p : SemanticPage ι dK dV}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) (τ : ℝ) (q : Fin dK → ℝ) :
    p.W * Real.exp (pageCentroidScore τ q p) ≤
      ∑ j ∈ p.members, ω j * Real.exp (τ * vecDot q (k j)) := by
  set m := pageCentroidScore τ q p
  have hpoint : ∀ j ∈ p.members,
      ω j * Real.exp m * (1 + (τ * vecDot q (k j) - m)) ≤
        ω j * Real.exp (τ * vecDot q (k j)) := by
    intro j hj
    have h1 : 1 + (τ * vecDot q (k j) - m) ≤ Real.exp (τ * vecDot q (k j) - m) := by
      linarith [Real.add_one_le_exp (τ * vecDot q (k j) - m)]
    have hnn : 0 ≤ ω j * Real.exp m := mul_nonneg (le_of_lt (hp.prior_pos j hj)) (le_of_lt (Real.exp_pos m))
    calc ω j * Real.exp m * (1 + (τ * vecDot q (k j) - m))
        ≤ ω j * Real.exp m * Real.exp (τ * vecDot q (k j) - m) :=
          mul_le_mul_of_nonneg_left h1 hnn
      _ = ω j * (Real.exp m * Real.exp (τ * vecDot q (k j) - m)) := by ring
      _ = ω j * Real.exp (τ * vecDot q (k j)) := by
          rw [← Real.exp_add]; congr 2; ring
  have hsum := Finset.sum_le_sum hpoint
  have hlhs : ∑ j ∈ p.members, ω j * Real.exp m * (1 + (τ * vecDot q (k j) - m)) =
      p.W * Real.exp m := by
    have hsplit : ∑ j ∈ p.members, ω j * Real.exp m * (1 + (τ * vecDot q (k j) - m)) =
        Real.exp m * ((∑ j ∈ p.members, ω j) +
          (∑ j ∈ p.members, ω j * (τ * vecDot q (k j))) - (∑ j ∈ p.members, ω j) * m) := by
      rw [mul_sub, mul_add, Finset.mul_sum, Finset.mul_sum, Finset.sum_mul, Finset.mul_sum,
        ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun j _ => by ring)
    rw [hsplit, ← hp.W_eq, ← pageCentroidScore_weighted_avg hp τ q]
    ring
  linarith

/-- Capped midpoint positive kernel proxy (Astra semantic design §3.2, `P0-7`):
`a_c = min ((exp lo + exp hi) / 2, 2 * exp m)`. -/
noncomputable def pagedProxy (lo hi m : ℝ) : ℝ :=
  min ((Real.exp lo + Real.exp hi) / 2) (2 * Real.exp m)

/-- The capped midpoint proxy is strictly positive everywhere (`P0-8`). -/
theorem pagedProxy_pos (lo hi m : ℝ) : 0 < pagedProxy lo hi m := by
  unfold pagedProxy
  exact lt_min (by linarith [Real.exp_pos lo, Real.exp_pos hi]) (by linarith [Real.exp_pos m])

/-- Exact per-record kernel proxy error bound (`P0-7`):
whenever `lo ≤ s ≤ hi`, `|exp s - pagedProxy lo hi m| ≤ exp hi - pagedProxy lo hi m`! -/
theorem abs_exp_sub_pagedProxy_le {lo hi m s : ℝ} (hlo : lo ≤ s) (hhi : s ≤ hi) :
    |Real.exp s - pagedProxy lo hi m| ≤ Real.exp hi - pagedProxy lo hi m := by
  have helo : Real.exp lo ≤ Real.exp s := Real.exp_le_exp.mpr hlo
  have hehi : Real.exp s ≤ Real.exp hi := Real.exp_le_exp.mpr hhi
  have hmid : pagedProxy lo hi m ≤ (Real.exp lo + Real.exp hi) / 2 := min_le_left _ _
  rw [abs_le]
  constructor <;> linarith

/-- Paged positive-tail normalizer `Z_paged` over opened pages `opened ⊆ pages` and unrefined
pages `pages \ opened`. -/
noncomputable def pagedZ {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (u τ : ℝ) (q : Fin dK → ℝ) (ω : ι → ℝ) (k : ι → Fin dK → ℝ) : ℝ :=
  u + (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)))
    + (∑ c ∈ pages \ opened,
        (pageOf c).W * pagedProxy (pageScoreLo τ q (pageOf c))
          (pageScoreHi τ q (pageOf c)) (pageCentroidScore τ q (pageOf c)))

/-- Paged positive-tail retrieval output `y_paged` using exact scores on `opened` pages and
the strictly positive capped midpoint proxy `a_c` on all unrefined pages `pages \ opened`. -/
noncomputable def pagedRetrieval {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (u τ : ℝ) (q : Fin dK → ℝ) (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) :
    Fin dV → ℝ :=
  fun r =>
    ((∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) * v j r)
      + (∑ c ∈ pages \ opened,
          pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
            (pageCentroidScore τ q (pageOf c)) * (pageOf c).vSum r))
    / pagedZ pages opened pageOf u τ q ω k

/-- Computable lower denominator `Z_lb` using exact opened pages plus weighted Jensen lower
bounds on unrefined pages (`P0-7`). -/
noncomputable def pagedZLowerBound {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (u τ : ℝ) (q : Fin dK → ℝ) (ω : ι → ℝ) (k : ι → Fin dK → ℝ) : ℝ :=
  u + (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)))
    + (∑ c ∈ pages \ opened, (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c)))

/-- Computable aggregate tail uncertainty `E_tail = ∑_{c ∉ opened} W_c (exp h_c - a_c)` (`P0-7`). -/
noncomputable def pagedTailUncertainty {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (τ : ℝ) (q : Fin dK → ℝ) : ℝ :=
  ∑ c ∈ pages \ opened,
    (pageOf c).W * (Real.exp (pageScoreHi τ q (pageOf c))
      - pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
          (pageCentroidScore τ q (pageOf c)))

/-- Paged normalizer is at least `u` and strictly positive whenever `u > 0` (`P0-8`). -/
theorem pagedZ_ge_null {ι P : Type*} [DecidableEq ι] [DecidableEq P] {dK dV : ℕ}
    {R : Finset ι} {pages opened : Finset P} {pageOf : P → SemanticPage ι dK dV}
    {u τ : ℝ} {q : Fin dK → ℝ} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition R pages pageOf ω k v) (hsub : opened ⊆ pages) :
    u ≤ pagedZ pages opened pageOf u τ q ω k := by
  unfold pagedZ
  have h1 : 0 ≤ ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) :=
    Finset.sum_nonneg (fun c hc => Finset.sum_nonneg (fun j hj =>
      mul_nonneg (le_of_lt ((hpart.valid c (hsub hc)).prior_pos j hj)) (le_of_lt (Real.exp_pos _))))
  have h2 : 0 ≤ ∑ c ∈ pages \ opened,
      (pageOf c).W * pagedProxy (pageScoreLo τ q (pageOf c))
        (pageScoreHi τ q (pageOf c)) (pageCentroidScore τ q (pageOf c)) :=
    Finset.sum_nonneg (fun c hc =>
      mul_nonneg (le_of_lt (hpart.valid c (Finset.sdiff_subset hc)).W_pos)
        (le_of_lt (pagedProxy_pos _ _ _)))
  linarith

/-- Computable lower denominator satisfies `u ≤ Z_lb ≤ Z_dense` (`P0-7`). -/
theorem pagedZLowerBound_bounds {ι P : Type*} [DecidableEq ι] [DecidableEq P] {dK dV : ℕ}
    {R : Finset ι} {pages opened : Finset P} {pageOf : P → SemanticPage ι dK dV}
    {u τ : ℝ} {q : Fin dK → ℝ} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition R pages pageOf ω k v) (hsub : opened ⊆ pages) :
    u ≤ pagedZLowerBound pages opened pageOf u τ q ω k ∧
      pagedZLowerBound pages opened pageOf u τ q ω k ≤
        visibleDenseZ R u ω (fun j => τ * vecDot q (k j)) := by
  constructor
  · unfold pagedZLowerBound
    have h1 : 0 ≤ ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) :=
      Finset.sum_nonneg (fun c hc => Finset.sum_nonneg (fun j hj =>
        mul_nonneg (le_of_lt ((hpart.valid c (hsub hc)).prior_pos j hj)) (le_of_lt (Real.exp_pos _))))
    have h2 : 0 ≤ ∑ c ∈ pages \ opened,
        (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c)) :=
      Finset.sum_nonneg (fun c hc =>
        mul_nonneg (le_of_lt (hpart.valid c (Finset.sdiff_subset hc)).W_pos)
          (le_of_lt (Real.exp_pos _)))
    linarith
  · unfold pagedZLowerBound visibleDenseZ
    have hbi : ∑ j ∈ R, ω j * Real.exp (τ * vecDot q (k j)) =
        ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) := by
      rw [← hpart.cover, Finset.sum_biUnion hpart.disjoint]
    have hsplit : ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) =
        (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j))) +
        (∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j))) := by
      rw [← Finset.sum_sdiff hsub, add_comm]
    have hjensen : ∑ c ∈ pages \ opened, (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c)) ≤
        ∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) :=
      Finset.sum_le_sum (fun c hc => page_weighted_jensen_exp (hpart.valid c (Finset.sdiff_subset hc)) τ q)
    linarith

/-- Abstention on empty page set: when `pages = ∅`, `pagedRetrieval` returns `0` (`P0-8`). -/
theorem pagedRetrieval_empty {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pageOf : P → SemanticPage ι dK dV) (u τ : ℝ) (q : Fin dK → ℝ)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) :
    pagedRetrieval (∅ : Finset P) (∅ : Finset P) pageOf u τ q ω k v = 0 := by
  funext r
  simp [pagedRetrieval]

/-- Visibility congruence for paged retrieval: altering records outside the visible partition
cannot change `pagedRetrieval` (`P0-8`). -/
theorem pagedRetrieval_congr {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (u τ : ℝ) (q : Fin dK → ℝ)
    {ω₁ ω₂ : ι → ℝ} {k₁ k₂ : ι → Fin dK → ℝ} {v₁ v₂ : ι → Fin dV → ℝ}
    (hsub : opened ⊆ pages)
    (hω : ∀ c ∈ pages, ∀ j ∈ (pageOf c).members, ω₁ j = ω₂ j)
    (hk : ∀ c ∈ pages, ∀ j ∈ (pageOf c).members, k₁ j = k₂ j)
    (hv : ∀ c ∈ pages, ∀ j ∈ (pageOf c).members, v₁ j = v₂ j) :
    pagedRetrieval pages opened pageOf u τ q ω₁ k₁ v₁ =
      pagedRetrieval pages opened pageOf u τ q ω₂ k₂ v₂ := by
  funext r
  unfold pagedRetrieval pagedZ
  have hz : ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω₁ j * Real.exp (τ * vecDot q (k₁ j)) =
      ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω₂ j * Real.exp (τ * vecDot q (k₂ j)) :=
    Finset.sum_congr rfl (fun c hc => Finset.sum_congr rfl (fun j hj => by
      rw [hω c (hsub hc) j hj, hk c (hsub hc) j hj]))
  have hnum : ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω₁ j * Real.exp (τ * vecDot q (k₁ j)) * v₁ j r =
      ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω₂ j * Real.exp (τ * vecDot q (k₂ j)) * v₂ j r :=
    Finset.sum_congr rfl (fun c hc => Finset.sum_congr rfl (fun j hj => by
      rw [hω c (hsub hc) j hj, hk c (hsub hc) j hj, hv c (hsub hc) j hj]))
  rw [hz, hnum]

/-- **Positive-Tail Euclidean Convex-Hull Bound (P0-8):**
Because every opened weight `ω_j exp(s_j)` and every unrefined proxy weight `ω_j a_c` is
strictly positive and `u > 0`, `‖y_paged‖₂² ≤ M²` whenever `∀ j ∈ R, ‖v_j‖₂² ≤ M²`. -/
theorem pagedRetrieval_normSq_le {ι P : Type*} [DecidableEq ι] [DecidableEq P] {dK dV : ℕ}
    {R : Finset ι} {pages opened : Finset P} {pageOf : P → SemanticPage ι dK dV}
    {u τ M : ℝ} {q : Fin dK → ℝ} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition R pages pageOf ω k v) (hsub : opened ⊆ pages)
    (hu : 0 < u)
    (hv : ∀ j ∈ R, normSq (v j) ≤ M ^ 2) :
    normSq (pagedRetrieval pages opened pageOf u τ q ω k v) ≤ M ^ 2 := by
  classical
  -- Express numerator and denominator via a single positive record-level weight over `pages`!
  let wPage : P → ι → ℝ := fun c j =>
    if c ∈ opened then ω j * Real.exp (τ * vecDot q (k j))
    else ω j * pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
      (pageCentroidScore τ q (pageOf c))
  set Z := pagedZ pages opened pageOf u τ q ω k
  have hZpos : 0 < Z := lt_of_lt_of_le hu (pagedZ_ge_null hpart hsub)
  -- Express `pagedZ` as `u + ∑ c ∈ pages, ∑ j ∈ members c, wPage c j`
  have hZ_eq : Z = u + ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, wPage c j := by
    dsimp only [Z, pagedZ]
    have hsplit : ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, wPage c j =
        (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, wPage c j) +
        (∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, wPage c j) := by
      rw [← Finset.sum_sdiff hsub, add_comm]
    rw [hsplit]
    have h1 : ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, wPage c j =
        ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) :=
      Finset.sum_congr rfl (fun c hc => Finset.sum_congr rfl (fun j _ => by simp [wPage, hc]))
    have h2 : ∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, wPage c j =
        ∑ c ∈ pages \ opened, (pageOf c).W *
          pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
            (pageCentroidScore τ q (pageOf c)) := by
      refine Finset.sum_congr rfl (fun c hc => ?_)
      have hnot : c ∉ opened := (Finset.mem_sdiff.mp hc).2
      have hval := hpart.valid c (Finset.sdiff_subset hc)
      simp only [wPage, hnot, ↓reduceIte]
      rw [← Finset.sum_mul, ← hval.W_eq]
    rw [h1, h2]; ring
  -- Express numerator similarly
  have hnum_eq : ∀ r : Fin dV,
      (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) * v j r) +
      (∑ c ∈ pages \ opened, pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
        (pageCentroidScore τ q (pageOf c)) * (pageOf c).vSum r) =
      ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, wPage c j * v j r := by
    intro r
    have hsplit : ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, wPage c j * v j r =
        (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, wPage c j * v j r) +
        (∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, wPage c j * v j r) := by
      rw [← Finset.sum_sdiff hsub, add_comm]
    rw [hsplit]
    congr 1
    · refine Finset.sum_congr rfl (fun c hc => Finset.sum_congr rfl (fun j _ => by simp [wPage, hc]))
    · refine Finset.sum_congr rfl (fun c hc => ?_)
      have hnot : c ∉ opened := (Finset.mem_sdiff.mp hc).2
      have hval := hpart.valid c (Finset.sdiff_subset hc)
      rw [hval.vSum_eq r, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => by simp [wPage, hnot]; ring)
  -- Flatten `Σ c ∈ pages, members c` via `Finset.sigma`!
  set S : Finset (Σ _ : P, ι) := pages.sigma (fun c => (pageOf c).members)
  let wFlat : (Σ _ : P, ι) → ℝ := fun x => wPage x.1 x.2
  let vFlat : (Σ _ : P, ι) → Fin dV → ℝ := fun x => v x.2
  have hwFlat : ∀ x ∈ S, 0 ≤ wFlat x := by
    intro x hx
    rcases Finset.mem_sigma.mp hx with ⟨hc, hj⟩
    have hωpos := (hpart.valid x.1 hc).prior_pos x.2 hj
    dsimp only [wFlat, wPage]
    split_ifs
    · exact mul_nonneg (le_of_lt hωpos) (le_of_lt (Real.exp_pos _))
    · exact mul_nonneg (le_of_lt hωpos) (le_of_lt (pagedProxy_pos _ _ _))
  have hvFlat : ∀ x ∈ S, normSq (vFlat x) ≤ M ^ 2 := by
    intro x hx
    rcases Finset.mem_sigma.mp hx with ⟨hc, hj⟩
    have hjR : x.2 ∈ R := by
      rw [← hpart.cover]
      exact Finset.mem_biUnion.mpr ⟨x.1, hc, hj⟩
    exact hv x.2 hjR
  have hsumW : ∑ x ∈ S, wFlat x = ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, wPage c j :=
    Finset.sum_sigma pages (fun c => (pageOf c).members) (fun x => wPage x.1 x.2)
  have hWleZ : ∑ x ∈ S, wFlat x ≤ Z := by rw [hZ_eq, hsumW]; linarith
  have hWnn : 0 ≤ ∑ x ∈ S, wFlat x := Finset.sum_nonneg hwFlat
  have hbound := weighted_sum_normSq_le S wFlat vFlat M hwFlat hvFlat
  have hnorm_eq : normSq (pagedRetrieval pages opened pageOf u τ q ω k v) =
      normSq (fun r => ∑ x ∈ S, wFlat x * vFlat x r) / Z ^ 2 := by
    unfold normSq pagedRetrieval
    simp_rw [div_pow, div_eq_mul_inv, ← Finset.sum_mul]
    congr 1
    refine Finset.sum_congr rfl (fun r _ => ?_)
    rw [hnum_eq r, ← Finset.sum_sigma pages (fun c => (pageOf c).members)
      (fun x => wPage x.1 x.2 * v x.2 r)]
  rw [hnorm_eq, div_le_iff₀ (sq_pos_of_pos hZpos)]
  calc
    normSq (fun r => ∑ x ∈ S, wFlat x * vFlat x r)
        ≤ (∑ x ∈ S, wFlat x) ^ 2 * M ^ 2 := hbound
    _ ≤ Z ^ 2 * M ^ 2 :=
          mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hWnn hWleZ 2) (sq_nonneg M)
    _ = M ^ 2 * Z ^ 2 := by ring

/-- **Computable Certified Geometric Paging Euclidean Error Theorem (P0-7, P0-8):**
For ANY disjoint visible page partition with positive null `u > 0`, nonnegative inverse
temperature `τ ≥ 0`, and bounded payloads `‖v_j‖₂² ≤ M²` (`0 ≤ M`), the Euclidean gap
between the paged positive-tail output and the exact dense retrieval output is certified by:
`‖y_paged - y_dense‖₂² ≤ min (4 M²) ((2 M · E_tail / Z_lb)²)`,
where BOTH `E_tail` and `Z_lb` are computable strictly from page summaries and opened pages! -/
theorem paged_euclidean_error_cert {ι P : Type*} [DecidableEq ι] [DecidableEq P] {dK dV : ℕ}
    {R : Finset ι} {pages opened : Finset P} {pageOf : P → SemanticPage ι dK dV}
    {u τ M : ℝ} {q : Fin dK → ℝ} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition R pages pageOf ω k v) (hsub : opened ⊆ pages)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hM : 0 ≤ M)
    (hv : ∀ j ∈ R, normSq (v j) ≤ M ^ 2) :
    normSq (vecSub (pagedRetrieval pages opened pageOf u τ q ω k v)
        (visibleDenseRetrieval R u ω (fun j => τ * vecDot q (k j)) v)) ≤
      min (4 * M ^ 2)
        ((2 * M * pagedTailUncertainty pages opened pageOf τ q /
          pagedZLowerBound pages opened pageOf u τ q ω k) ^ 2) := by
  set yP := pagedRetrieval pages opened pageOf u τ q ω k v
  set yD := visibleDenseRetrieval R u ω (fun j => τ * vecDot q (k j)) v
  set ZP := pagedZ pages opened pageOf u τ q ω k
  set ZD := visibleDenseZ R u ω (fun j => τ * vecDot q (k j))
  set Zlb := pagedZLowerBound pages opened pageOf u τ q ω k
  set Etail := pagedTailUncertainty pages opened pageOf τ q
  have hω_nn : ∀ j ∈ R, 0 ≤ ω j := by
    intro j hj
    rw [← hpart.cover] at hj
    rcases Finset.mem_biUnion.mp hj with ⟨c, hc, hjc⟩
    exact le_of_lt ((hpart.valid c hc).prior_pos j hjc)
  have hZP_pos : 0 < ZP := lt_of_lt_of_le hu (pagedZ_ge_null (u := u) (τ := τ) (q := q) hpart hsub)
  have hZlb_bounds := pagedZLowerBound_bounds (u := u) (τ := τ) (q := q) hpart hsub
  have hZlb_pos : 0 < Zlb := lt_of_lt_of_le hu hZlb_bounds.1
  have hZlb_le_ZD : Zlb ≤ ZD := hZlb_bounds.2
  have hZD_pos : 0 < ZD := lt_of_lt_of_le hZlb_pos hZlb_le_ZD
  have hyP_norm : normSq yP ≤ M ^ 2 := pagedRetrieval_normSq_le hpart hsub hu hv
  have hyD_norm : normSq yD ≤ M ^ 2 := visibleDenseRetrieval_normSq_le R hu hω_nn hv
  refine le_min ?_ ?_
  · -- First bound: `‖yP - yD‖₂² ≤ 4 M²`
    have htri := normSq_vecSub_le_four_sq hM hyP_norm hyD_norm
    linarith
  · -- Second bound: exact algebraic identity
    -- `ZD * (yP - yD) = ∑ c ∈ pages \ opened, ∑ j ∈ members c, ω_j (a_c - K_j) (v_j - yP)`
    set U : Finset (Σ _ : P, ι) := (pages \ opened).sigma (fun c => (pageOf c).members)
    let coeff : (Σ _ : P, ι) → ℝ := fun x =>
      ω x.2 * (pagedProxy (pageScoreLo τ q (pageOf x.1)) (pageScoreHi τ q (pageOf x.1))
        (pageCentroidScore τ q (pageOf x.1)) - Real.exp (τ * vecDot q (k x.2)))
    let diffV : (Σ _ : P, ι) → Fin dV → ℝ := fun x => vecSub (v x.2) yP
    have hZ_diff : ZP - ZD = ∑ x ∈ U, coeff x := by
      have hbi : ∑ j ∈ R, ω j * Real.exp (τ * vecDot q (k j)) =
          (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j))) +
          (∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j))) := by
        rw [← hpart.cover, Finset.sum_biUnion hpart.disjoint, ← Finset.sum_sdiff hsub, add_comm]
      have hsumU : ∑ x ∈ U, coeff x =
          (∑ c ∈ pages \ opened, (pageOf c).W *
            pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
              (pageCentroidScore τ q (pageOf c))) -
          (∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j))) := by
        dsimp only [U, coeff]
        rw [Finset.sum_sigma, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun c hc => ?_)
        have hval := hpart.valid c (Finset.sdiff_subset hc)
        rw [hval.W_eq, Finset.sum_mul, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun j _ => by ring)
      dsimp only [ZP, ZD, pagedZ, visibleDenseZ]
      rw [hbi, hsumU]
      ring
    have hnum_diff : ∀ r : Fin dV,
        ZP * yP r - ZD * yD r = ∑ x ∈ U, coeff x * v x.2 r := by
      intro r
      have hZP_yP : ZP * yP r =
          (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) * v j r) +
          (∑ c ∈ pages \ opened, pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
            (pageCentroidScore τ q (pageOf c)) * (pageOf c).vSum r) := by
        dsimp only [yP, pagedRetrieval]
        exact mul_div_cancel₀ _ (ne_of_gt hZP_pos)
      have hZD_yD : ZD * yD r =
          ∑ j ∈ R, ω j * Real.exp (τ * vecDot q (k j)) * v j r := by
        dsimp only [yD, visibleDenseRetrieval]
        exact mul_div_cancel₀ _ (ne_of_gt hZD_pos)
      have hbi : ∑ j ∈ R, ω j * Real.exp (τ * vecDot q (k j)) * v j r =
          (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) * v j r) +
          (∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) * v j r) := by
        rw [← hpart.cover, Finset.sum_biUnion hpart.disjoint, ← Finset.sum_sdiff hsub, add_comm]
      have hsumU : ∑ x ∈ U, coeff x * v x.2 r =
          (∑ c ∈ pages \ opened, pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
            (pageCentroidScore τ q (pageOf c)) * (pageOf c).vSum r) -
          (∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) * v j r) := by
        dsimp only [U, coeff]
        rw [Finset.sum_sigma, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun c hc => ?_)
        have hval := hpart.valid c (Finset.sdiff_subset hc)
        rw [hval.vSum_eq r, Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun j _ => by ring)
      rw [hZP_yP, hZD_yD, hbi, hsumU]
      ring
    have hident : ∀ r : Fin dV,
        ZD * (yP r - yD r) = ∑ x ∈ U, coeff x * diffV x r := by
      intro r
      have h1 : ZD * (yP r - yD r) = (ZP * yP r - ZD * yD r) - (ZP - ZD) * yP r := by ring
      rw [h1, hnum_diff r, hZ_diff, Finset.sum_mul, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun x _ => by simp [diffV, vecSub]; ring)
    have hdiffV_norm : ∀ x ∈ U, normSq (diffV x) ≤ (2 * M) ^ 2 := by
      intro x hx
      rcases Finset.mem_sigma.mp hx with ⟨hc, hj⟩
      have hjR : x.2 ∈ R := by
        rw [← hpart.cover]
        exact Finset.mem_biUnion.mpr ⟨x.1, Finset.sdiff_subset hc, hj⟩
      exact normSq_vecSub_le_four_sq hM (hv x.2 hjR) hyP_norm
    have hsum_abs_le : ∑ x ∈ U, |coeff x| ≤ Etail := by
      dsimp only [U, coeff, Etail, pagedTailUncertainty]
      rw [Finset.sum_sigma]
      refine Finset.sum_le_sum (fun c hc => ?_)
      have hval := hpart.valid c (Finset.sdiff_subset hc)
      rw [hval.W_eq, Finset.sum_mul]
      refine Finset.sum_le_sum (fun j hj => ?_)
      have hωpos : 0 ≤ ω j := le_of_lt (hval.prior_pos j hj)
      have hint := page_score_in_interval hval hτ q hj
      have herr := abs_exp_sub_pagedProxy_le (m := pageCentroidScore τ q (pageOf c)) hint.1 hint.2
      rw [abs_mul, abs_of_nonneg hωpos, abs_sub_comm]
      exact mul_le_mul_of_nonneg_left herr hωpos
    have hEtail_nn : 0 ≤ Etail :=
      le_trans (Finset.sum_nonneg (fun _ _ => abs_nonneg _)) hsum_abs_le
    have hsum_bound := signed_weighted_sum_normSq_le U coeff diffV (2 * M) hdiffV_norm
    have hZD_sq_norm : ZD ^ 2 * normSq (vecSub yP yD) =
        normSq (fun r => ∑ x ∈ U, coeff x * diffV x r) := by
      unfold normSq vecSub
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun r _ => ?_)
      rw [← mul_pow, hident r]
    have h_step1 : ZD ^ 2 * normSq (vecSub yP yD) ≤ (2 * M * Etail) ^ 2 := by
      calc ZD ^ 2 * normSq (vecSub yP yD)
          = normSq (fun r => ∑ x ∈ U, coeff x * diffV x r) := hZD_sq_norm
        _ ≤ (∑ x ∈ U, |coeff x|) ^ 2 * (2 * M) ^ 2 := hsum_bound
        _ ≤ Etail ^ 2 * (2 * M) ^ 2 :=
            mul_le_mul_of_nonneg_right
              (pow_le_pow_left₀ (Finset.sum_nonneg (fun _ _ => abs_nonneg _)) hsum_abs_le 2)
              (sq_nonneg _)
        _ = (2 * M * Etail) ^ 2 := by ring
    have h_div_ZD : normSq (vecSub yP yD) ≤ (2 * M * Etail / ZD) ^ 2 := by
      rw [div_pow, le_div_iff₀ (sq_pos_of_pos hZD_pos)]
      linarith
    have h_ZD_to_Zlb : 2 * M * Etail / ZD ≤ 2 * M * Etail / Zlb :=
      div_le_div_of_nonneg_left (by positivity) hZlb_pos hZlb_le_ZD
    exact h_div_ZD.trans (pow_le_pow_left₀ (by positivity) h_ZD_to_Zlb 2)

/-- **Informative Certificate Criterion (P1-9):**
Whenever `0 < M`, `0 < Z_lb`, and `E_tail < Z_lb`, the computable paging error certificate
is strictly tighter than the trivial diameter bound `4 M²`. -/
theorem informative_certificate_lt {M E_tail Z_lb : ℝ}
    (hM : 0 < M) (hZ : 0 < Z_lb) (hE_nn : 0 ≤ E_tail) (hE : E_tail < Z_lb) :
    (2 * M * E_tail / Z_lb) ^ 2 < 4 * M ^ 2 := by
  have hlt : 2 * M * E_tail / Z_lb < 2 * M := by
    rw [div_lt_iff₀ hZ]
    have : 2 * M * E_tail < 2 * M * Z_lb := mul_lt_mul_of_pos_left hE (by linarith)
    linarith
  have hsq : (2 * M * E_tail / Z_lb) ^ 2 < (2 * M) ^ 2 := by
    exact pow_lt_pow_left₀ hlt (by positivity) (by norm_num)
  linarith

/-- **Conservative Online Moving-Radius Update (P0-8):**
When a page centroid shifts from `kBar` to `kBar'` upon adding `kNew`, the updated radius
`R' = max (R + ‖kBar' - kBar‖₂, ‖kNew - kBar'‖₂)` conservatively bounds every previously
covered key AND the newly inserted key. -/
theorem moving_radius_conservative {dK : ℕ} (kBar kBar' kNew : Fin dK → ℝ) {R : ℝ}
    (hR : 0 ≤ R) :
    let R' := max (R + Real.sqrt (normSq (vecSub kBar' kBar)))
                  (Real.sqrt (normSq (vecSub kNew kBar')))
    0 ≤ R' ∧
    normSq (vecSub kNew kBar') ≤ R' ^ 2 ∧
    (∀ k : Fin dK → ℝ, normSq (vecSub k kBar) ≤ R ^ 2 →
      normSq (vecSub k kBar') ≤ R' ^ 2) := by
  dsimp only
  set R' := max (R + Real.sqrt (normSq (vecSub kBar' kBar)))
                (Real.sqrt (normSq (vecSub kNew kBar')))
  have hR'_nn : 0 ≤ R' := le_trans (Real.sqrt_nonneg _) (le_max_right _ _)
  refine ⟨hR'_nn, ?_, ?_⟩
  · have hle : Real.sqrt (normSq (vecSub kNew kBar')) ≤ R' := le_max_right _ _
    have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg _) hle 2
    rwa [Real.sq_sqrt (normSq_nonneg_v66 _)] at hsq
  · intro k hk
    have hk_sqrt : Real.sqrt (normSq (vecSub k kBar)) ≤ R :=
      Real.sqrt_le_iff.mpr ⟨hR, hk⟩
    have hsym : normSq (vecSub kBar kBar') = normSq (vecSub kBar' kBar) := by
      unfold normSq vecSub
      exact Finset.sum_congr rfl (fun r _ => by ring)
    have htri : Real.sqrt (normSq (vecSub k kBar')) ≤
        R + Real.sqrt (normSq (vecSub kBar' kBar)) := by
      calc Real.sqrt (normSq (vecSub k kBar'))
          ≤ Real.sqrt (normSq (vecSub k kBar)) + Real.sqrt (normSq (vecSub kBar kBar')) :=
            sqrt_normSq_sub_triangle k kBar kBar'
        _ = Real.sqrt (normSq (vecSub k kBar)) + Real.sqrt (normSq (vecSub kBar' kBar)) := by
            rw [hsym]
        _ ≤ R + Real.sqrt (normSq (vecSub kBar' kBar)) := add_le_add hk_sqrt le_rfl
    have hle : Real.sqrt (normSq (vecSub k kBar')) ≤ R' := htri.trans (le_max_left _ _)
    have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg _) hle 2
    rwa [Real.sq_sqrt (normSq_nonneg_v66 _)] at hsq

/-- **Exact Fixed-Route Value Derivative (P1-9):**
With fixed routing and normalizer `Z`, `∂/∂v_j [(w_j * v_j + rest) / Z] = w_j / Z`. -/
theorem fixed_route_deriv_value (w rest Z v0 : ℝ) :
    HasDerivAt (fun v => (w * v + rest) / Z) (w / Z) v0 := by
  have h1 : HasDerivAt (fun v => w * v + rest) w v0 := by
    have hmul : HasDerivAt (fun v => w * v) (w * 1) v0 :=
      (hasDerivAt_id v0).const_mul w
    simpa using hmul.add_const rest
  exact h1.div_const Z

/-- **Exact Fixed-Route Positive-Tail Proxy Derivative (P1-9):**
With fixed routing and `Z(a) = Z_other + W_c * a > 0`,
`∂/∂a [(N_other + a * V_c) / (Z_other + W_c * a)] = (V_c - W_c * y(a)) / Z(a)`,
giving an explicit smooth positive-tail training gradient whenever `V_c ≠ W_c * y`. -/
theorem fixed_route_deriv_proxy {N_other V_c Z_other W_c a0 : ℝ}
    (hZ : Z_other + W_c * a0 ≠ 0) :
    HasDerivAt (fun a => (N_other + a * V_c) / (Z_other + W_c * a))
      ((V_c - W_c * ((N_other + a0 * V_c) / (Z_other + W_c * a0))) / (Z_other + W_c * a0)) a0 := by
  have hnum : HasDerivAt (fun a => N_other + a * V_c) V_c a0 := by
    have h1 : HasDerivAt (fun a => a * V_c) (1 * V_c) a0 := (hasDerivAt_id a0).mul_const V_c
    simpa using h1.const_add N_other
  have hden : HasDerivAt (fun a => Z_other + W_c * a) W_c a0 := by
    have h1 : HasDerivAt (fun a => W_c * a) (W_c * 1) a0 := (hasDerivAt_id a0).const_mul W_c
    simpa using h1.const_add Z_other
  have hdiv := hnum.div hden hZ
  have hval : (V_c * (Z_other + W_c * a0) - (N_other + a0 * V_c) * W_c) / (Z_other + W_c * a0) ^ 2 =
      (V_c - W_c * ((N_other + a0 * V_c) / (Z_other + W_c * a0))) / (Z_other + W_c * a0) := by
    field_simp [hZ]
  rwa [hval] at hdiv

/-- **Concrete Visible-Member Page Builder (`P0-8`):**
Builds a `SemanticPage` strictly from visible member set `S` and record features `(ω, k, v)` on `S`:
exact prior weight sum `W`, weighted centroid `kBar`, weighted payload sum `vSum`, tight coordinatewise
box `[kLo, kHi]`, and tight Euclidean radius `ballRadius` around `kBar`. No future or invisible
record can affect any page statistic. -/
noncomputable def buildPageOf {ι : Type*} {dK dV : ℕ} (S : Finset ι)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) : SemanticPage ι dK dV :=
  let W := ∑ j ∈ S, ω j
  let kBar : Fin dK → ℝ := fun r => (∑ j ∈ S, ω j * k j r) / W
  let vSum : Fin dV → ℝ := fun r => ∑ j ∈ S, ω j * v j r
  let kLo : Fin dK → ℝ := fun r => if h : S.Nonempty then S.inf' h (fun j => k j r) else 0
  let kHi : Fin dK → ℝ := fun r => if h : S.Nonempty then S.sup' h (fun j => k j r) else 0
  let ballRadius : ℝ :=
    if h : S.Nonempty then Real.sqrt (S.sup' h (fun j => normSq (vecSub (k j) kBar))) else 0
  ⟨S, W, kBar, vSum, ballRadius, kLo, kHi⟩

/-- Every nonempty `buildPageOf S ω k v` with strictly positive priors is geometrically valid (`P0-8`). -/
theorem buildPageOf_valid {ι : Type*} {dK dV : ℕ} {S : Finset ι}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hS : S.Nonempty) (hω : ∀ j ∈ S, 0 < ω j) :
    PageValid (buildPageOf S ω k v) ω k v := by
  have hWpos : 0 < ∑ j ∈ S, ω j := Finset.sum_pos hω hS
  have hWne : (∑ j ∈ S, ω j) ≠ 0 := ne_of_gt hWpos
  refine
    { prior_pos := hω
      W_eq := rfl
      W_pos := hWpos
      kBar_eq := fun r => by
        dsimp only [buildPageOf]
        exact mul_div_cancel₀ _ hWne
      vSum_eq := fun _ => rfl
      R_nonneg := by
        dsimp only [buildPageOf]
        simp only [hS, ↓reduceDIte]
        exact Real.sqrt_nonneg _
      ball_cover := fun j hj => by
        dsimp only [buildPageOf]
        simp only [hS, ↓reduceDIte]
        have hsup_nn : 0 ≤ S.sup' hS (fun i => normSq (vecSub (k i) (fun r => (∑ m ∈ S, ω m * k m r) / ∑ m ∈ S, ω m))) :=
          le_trans (normSq_nonneg_v66 _) (Finset.le_sup' (f := fun i => normSq (vecSub (k i) _)) hj)
        rw [Real.sq_sqrt hsup_nn]
        exact Finset.le_sup' (f := fun i => normSq (vecSub (k i) _)) hj
      box_cover := fun j hj r => by
        dsimp only [buildPageOf]
        simp only [hS, ↓reduceDIte]
        exact ⟨Finset.inf'_le (f := fun i => k i r) hj, Finset.le_sup' (f := fun i => k i r) hj⟩ }

/-- `buildPageOf S` depends ONLY on `(ω, k, v)` restricted to `S` (`P0-8`). -/
theorem buildPageOf_congr {ι : Type*} {dK dV : ℕ} (S : Finset ι)
    {ω₁ ω₂ : ι → ℝ} {k₁ k₂ : ι → Fin dK → ℝ} {v₁ v₂ : ι → Fin dV → ℝ}
    (hω : ∀ j ∈ S, ω₁ j = ω₂ j)
    (hk : ∀ j ∈ S, k₁ j = k₂ j)
    (hv : ∀ j ∈ S, v₁ j = v₂ j) :
    buildPageOf S ω₁ k₁ v₁ = buildPageOf S ω₂ k₂ v₂ := by
  have hW : ∑ j ∈ S, ω₁ j = ∑ j ∈ S, ω₂ j := Finset.sum_congr rfl hω
  have hkBar : (fun r => (∑ j ∈ S, ω₁ j * k₁ j r) / ∑ j ∈ S, ω₁ j) =
      (fun r => (∑ j ∈ S, ω₂ j * k₂ j r) / ∑ j ∈ S, ω₂ j) := by
    funext r
    rw [hW]
    congr 1
    exact Finset.sum_congr rfl (fun j hj => by rw [hω j hj, hk j hj])
  have hvSum : (fun r => ∑ j ∈ S, ω₁ j * v₁ j r) = (fun r => ∑ j ∈ S, ω₂ j * v₂ j r) := by
    funext r
    exact Finset.sum_congr rfl (fun j hj => by rw [hω j hj, hv j hj])
  have hkLo : (fun r => if h : S.Nonempty then S.inf' h (fun j => k₁ j r) else 0) =
      (fun r => if h : S.Nonempty then S.inf' h (fun j => k₂ j r) else 0) := by
    funext r
    split_ifs with h
    · exact le_antisymm
        (Finset.le_inf' h _ (fun j hj => by rw [← hk j hj]; exact Finset.inf'_le (f := fun i => k₁ i r) hj))
        (Finset.le_inf' h _ (fun j hj => by rw [hk j hj]; exact Finset.inf'_le (f := fun i => k₂ i r) hj))
    · rfl
  have hkHi : (fun r => if h : S.Nonempty then S.sup' h (fun j => k₁ j r) else 0) =
      (fun r => if h : S.Nonempty then S.sup' h (fun j => k₂ j r) else 0) := by
    funext r
    split_ifs with h
    · exact le_antisymm
        (Finset.sup'_le h _ (fun j hj => by rw [hk j hj]; exact Finset.le_sup' (f := fun i => k₂ i r) hj))
        (Finset.sup'_le h _ (fun j hj => by rw [← hk j hj]; exact Finset.le_sup' (f := fun i => k₁ i r) hj))
    · rfl
  have hrad : (if h : S.Nonempty then Real.sqrt (S.sup' h (fun j => normSq (vecSub (k₁ j)
        (fun r => (∑ m ∈ S, ω₁ m * k₁ m r) / ∑ m ∈ S, ω₁ m)))) else 0) =
      (if h : S.Nonempty then Real.sqrt (S.sup' h (fun j => normSq (vecSub (k₂ j)
        (fun r => (∑ m ∈ S, ω₂ m * k₂ m r) / ∑ m ∈ S, ω₂ m)))) else 0) := by
    split_ifs with h
    · congr 1
      refine le_antisymm
        (Finset.sup'_le h _ (fun j hj => ?_))
        (Finset.sup'_le h _ (fun j hj => ?_))
      · rw [hk j hj, hkBar]; exact Finset.le_sup' (f := fun i => normSq (vecSub (k₂ i) _)) hj
      · rw [← hk j hj, ← hkBar]; exact Finset.le_sup' (f := fun i => normSq (vecSub (k₁ i) _)) hj
    · rfl
  unfold buildPageOf
  dsimp only
  congr 1

/-- Active visible page IDs induced by visible record set `R` and bucket map `bucket : ι → P` (`P0-8`). -/
def visiblePageIds {ι P : Type*} [DecidableEq P] (R : Finset ι) (bucket : ι → P) : Finset P :=
  R.image bucket

/-- Concrete visible page builder mapping each page ID `c` to the `SemanticPage` constructed
strictly from its visible members `R.filter (fun j => bucket j = c)` (`P0-8`). -/
noncomputable def buildVisiblePageOf {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (R : Finset ι) (bucket : ι → P)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) (c : P) : SemanticPage ι dK dV :=
  buildPageOf (R.filter (fun j => bucket j = c)) ω k v

/-- **Concrete Visible Page Partition Theorem (`P0-8`):**
`visiblePageIds R bucket` and `buildVisiblePageOf R bucket ω k v` unconditionally form a valid
disjoint `PagePartition` of `R` whenever every visible record carries positive prior weight! -/
theorem buildVisiblePages_partition {ι P : Type*} [DecidableEq ι] [DecidableEq P] {dK dV : ℕ}
    (R : Finset ι) (bucket : ι → P)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ)
    (hω : ∀ j ∈ R, 0 < ω j) :
    PagePartition R (visiblePageIds R bucket) (buildVisiblePageOf R bucket ω k v) ω k v := by
  refine
    { valid := fun c hc => ?_
      disjoint := ?_
      cover := ?_ }
  · rcases Finset.mem_image.mp hc with ⟨j, hj, rfl⟩
    have hne : (R.filter (fun i => bucket i = bucket j)).Nonempty :=
      ⟨j, Finset.mem_filter.mpr ⟨hj, rfl⟩⟩
    exact buildPageOf_valid hne (fun i hi => hω i (Finset.mem_filter.mp hi).1)
  · intro c₁ _ c₂ _ hne
    rw [Function.onFun, Finset.disjoint_left]
    intro j hj₁ hj₂
    have h1 : bucket j = c₁ := (Finset.mem_filter.mp hj₁).2
    have h2 : bucket j = c₂ := (Finset.mem_filter.mp hj₂).2
    exact hne (h1.symm.trans h2)
  · ext j
    simp only [Finset.mem_biUnion, visiblePageIds, buildVisiblePageOf, buildPageOf,
      Finset.mem_image, Finset.mem_filter]
    constructor
    · rintro ⟨_, _, hjR, _⟩; exact hjR
    · intro hjR; exact ⟨bucket j, ⟨j, hjR, rfl⟩, hjR, rfl⟩

/-- `visiblePageIds` and `buildVisiblePageOf` depend ONLY on `(bucket, ω, k, v)` on `R` (`P0-8`). -/
theorem buildVisiblePages_congr {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (R : Finset ι) {bucket₁ bucket₂ : ι → P}
    {ω₁ ω₂ : ι → ℝ} {k₁ k₂ : ι → Fin dK → ℝ} {v₁ v₂ : ι → Fin dV → ℝ}
    (hb : ∀ j ∈ R, bucket₁ j = bucket₂ j)
    (hω : ∀ j ∈ R, ω₁ j = ω₂ j)
    (hk : ∀ j ∈ R, k₁ j = k₂ j)
    (hv : ∀ j ∈ R, v₁ j = v₂ j) :
    visiblePageIds R bucket₁ = visiblePageIds R bucket₂ ∧
    ∀ c : P, buildVisiblePageOf R bucket₁ ω₁ k₁ v₁ c = buildVisiblePageOf R bucket₂ ω₂ k₂ v₂ c := by
  constructor
  · exact Finset.image_congr hb
  · intro c
    have hfilt : R.filter (fun j => bucket₁ j = c) = R.filter (fun j => bucket₂ j = c) :=
      Finset.filter_congr (fun j hj => by rw [hb j hj])
    unfold buildVisiblePageOf
    rw [hfilt]
    exact buildPageOf_congr _
      (fun j hj => hω j (Finset.mem_filter.mp hj).1)
      (fun j hj => hk j (Finset.mem_filter.mp hj).1)
      (fun j hj => hv j (Finset.mem_filter.mp hj).1)

/-- Deterministic tie-broken argmax over a list sorted ascending in `P` (`P0-8`):
picks the maximum score, breaking ties deterministically in favor of the earliest (smallest) `P`. -/
noncomputable def pickBestPage {P : Type*} (score : P → ℝ) : List P → Option P
  | [] => none
  | c :: rest =>
    match pickBestPage score rest with
    | none => some c
    | some b => if score b ≤ score c then some c else some b

theorem pickBestPage_mem {P : Type*} (score : P → ℝ) {l : List P} {c : P}
    (h : pickBestPage score l = some c) : c ∈ l := by
  induction l generalizing c with
  | nil => simp [pickBestPage] at h
  | cons a rest ih =>
    simp only [pickBestPage] at h
    cases hb : pickBestPage score rest with
    | none =>
      simp only [hb] at h; cases h; exact List.mem_cons_self ..
    | some b =>
      simp only [hb] at h
      split_ifs at h
      · cases h; exact List.mem_cons_self ..
      · cases h; exact List.mem_cons_of_mem _ (ih hb)

theorem pickBestPage_eq_none_iff {P : Type*} (score : P → ℝ) (l : List P) :
    pickBestPage score l = none ↔ l = [] := by
  cases l with
  | nil => simp [pickBestPage]
  | cons a rest =>
    simp only [pickBestPage, List.cons_ne_nil, iff_false]
    cases pickBestPage score rest with
    | none => simp
    | some b => dsimp only; split_ifs <;> simp

theorem pickBestPage_max {P : Type*} (score : P → ℝ) {l : List P} {c : P}
    (h : pickBestPage score l = some c) : ∀ x ∈ l, score x ≤ score c := by
  induction l generalizing c with
  | nil => simp [pickBestPage] at h
  | cons a rest ih =>
    simp only [pickBestPage] at h
    cases hb : pickBestPage score rest with
    | none =>
      simp only [hb] at h; cases h
      have hnil : rest = [] := (pickBestPage_eq_none_iff score rest).mp hb
      subst hnil
      intro x hx
      have hxa : x = a := List.mem_singleton.mp hx
      rw [hxa]
    | some b =>
      simp only [hb] at h
      have hbmax := ih hb
      split_ifs at h with hle
      · cases h
        intro x hx
        rcases List.mem_cons.mp hx with rfl | hrest
        · exact le_rfl
        · exact le_trans (hbmax x hrest) hle
      · cases h
        intro x hx
        rcases List.mem_cons.mp hx with rfl | hrest
        · exact le_of_lt (lt_of_not_ge hle)
        · exact hbmax x hrest

theorem pickBestPage_congr {P : Type*} {score₁ score₂ : P → ℝ} {l : List P}
    (heq : ∀ x ∈ l, score₁ x = score₂ x) :
    pickBestPage score₁ l = pickBestPage score₂ l := by
  induction l with
  | nil => rfl
  | cons a rest ih =>
    simp only [pickBestPage]
    rw [ih (fun x hx => heq x (List.mem_cons_of_mem _ hx))]
    cases hb : pickBestPage score₂ rest with
    | none => rfl
    | some b =>
      have hbm : b ∈ rest := pickBestPage_mem score₂ hb
      dsimp only
      rw [heq a (List.mem_cons_self ..), heq b (List.mem_cons_of_mem _ hbm)]

/-- Deterministic top-`kBudget` page selector with canonical ascending-ID tie-breaking (`P0-8`). -/
noncomputable def selectTopPages {P : Type*} [LinearOrder P] [DecidableEq P]
    (score : P → ℝ) : ℕ → Finset P → Finset P
  | 0, _ => ∅
  | k + 1, rem =>
    match pickBestPage score (rem.sort (· ≤ ·)) with
    | none => ∅
    | some best => insert best (selectTopPages score k (rem.erase best))

theorem selectTopPages_subset {P : Type*} [LinearOrder P] [DecidableEq P]
    (score : P → ℝ) (k : ℕ) (rem : Finset P) :
    selectTopPages score k rem ⊆ rem := by
  induction k generalizing rem with
  | zero => simp [selectTopPages]
  | succ n ih =>
    simp only [selectTopPages]
    cases hb : pickBestPage score (rem.sort (· ≤ ·)) with
    | none => exact Finset.empty_subset _
    | some best =>
      have hmem : best ∈ rem := (Finset.mem_sort (· ≤ ·)).mp (pickBestPage_mem score hb)
      exact Finset.insert_subset hmem (Finset.Subset.trans (ih _) (Finset.erase_subset best rem))

theorem selectTopPages_card_le {P : Type*} [LinearOrder P] [DecidableEq P]
    (score : P → ℝ) (k : ℕ) (rem : Finset P) :
    (selectTopPages score k rem).card ≤ k := by
  induction k generalizing rem with
  | zero => simp [selectTopPages]
  | succ n ih =>
    simp only [selectTopPages]
    cases pickBestPage score (rem.sort (· ≤ ·)) with
    | none => simp
    | some best =>
      exact le_trans (Finset.card_insert_le _ _) (Nat.succ_le_succ (ih _))

theorem selectTopPages_card_eq_min {P : Type*} [LinearOrder P] [DecidableEq P]
    (score : P → ℝ) (k : ℕ) (rem : Finset P) :
    (selectTopPages score k rem).card = min k rem.card := by
  induction k generalizing rem with
  | zero => simp [selectTopPages]
  | succ n ih =>
    simp only [selectTopPages]
    cases hb : pickBestPage score (rem.sort (· ≤ ·)) with
    | none =>
      have hnil : rem.sort (· ≤ ·) = [] := (pickBestPage_eq_none_iff score _).mp hb
      have hempty : rem = ∅ := by
        ext x; simp only [Finset.notMem_empty, iff_false]
        intro hx
        have := (Finset.mem_sort (· ≤ ·)).mpr hx
        rw [hnil] at this; cases this
      subst hempty; simp
    | some best =>
      have hmem : best ∈ rem := (Finset.mem_sort (· ≤ ·)).mp (pickBestPage_mem score hb)
      have hnot : best ∉ selectTopPages score n (rem.erase best) := fun h =>
        (Finset.mem_erase.mp (selectTopPages_subset score n (rem.erase best) h)).1 rfl
      dsimp only
      rw [Finset.card_insert_of_notMem hnot, ih (rem.erase best), Finset.card_erase_of_mem hmem]
      have hpos : 1 ≤ rem.card := Finset.card_pos.mpr ⟨best, hmem⟩
      omega

theorem selectTopPages_congr {P : Type*} [LinearOrder P] [DecidableEq P]
    {score₁ score₂ : P → ℝ} (k : ℕ) (rem : Finset P)
    (heq : ∀ c ∈ rem, score₁ c = score₂ c) :
    selectTopPages score₁ k rem = selectTopPages score₂ k rem := by
  induction k generalizing rem with
  | zero => rfl
  | succ n ih =>
    simp only [selectTopPages]
    have hp : pickBestPage score₁ (rem.sort (· ≤ ·)) = pickBestPage score₂ (rem.sort (· ≤ ·)) :=
      pickBestPage_congr (fun x hx => heq x ((Finset.mem_sort (· ≤ ·)).mp hx))
    rw [hp]
    cases pickBestPage score₂ (rem.sort (· ≤ ·)) with
    | none => rfl
    | some best =>
      dsimp only
      congr 1
      exact ih (rem.erase best) (fun c hc => heq c (Finset.mem_of_mem_erase hc))

/-- Every page opened by `selectTopPages` has score at least as large as every unopened page (`P0-8`). -/
theorem selectTopPages_dominates {P : Type*} [LinearOrder P] [DecidableEq P]
    (score : P → ℝ) (k : ℕ) (rem : Finset P) :
    ∀ a ∈ selectTopPages score k rem, ∀ b ∈ rem \ selectTopPages score k rem,
      score b ≤ score a := by
  induction k generalizing rem with
  | zero => intro a ha; simp [selectTopPages] at ha
  | succ n ih =>
    intro a ha b hb
    simp only [selectTopPages] at ha hb
    cases hpick : pickBestPage score (rem.sort (· ≤ ·)) with
    | none => rw [hpick] at ha; simp at ha
    | some best =>
      rw [hpick] at ha hb
      have hb_rem : b ∈ rem := (Finset.mem_sdiff.mp hb).1
      have hb_not : b ∉ insert best (selectTopPages score n (rem.erase best)) :=
        (Finset.mem_sdiff.mp hb).2
      have hb_ne_best : b ≠ best := fun h => hb_not (Finset.mem_insert.mpr (Or.inl h))
      have hb_not_sub : b ∉ selectTopPages score n (rem.erase best) :=
        fun h => hb_not (Finset.mem_insert.mpr (Or.inr h))
      rcases Finset.mem_insert.mp ha with rfl | ha_sub
      · exact pickBestPage_max score hpick b ((Finset.mem_sort (· ≤ ·)).mpr hb_rem)
      · exact ih (rem.erase best) a ha_sub b
          (Finset.mem_sdiff.mpr ⟨Finset.mem_erase.mpr ⟨hb_ne_best, hb_rem⟩, hb_not_sub⟩)

/-- **End-to-End Concrete Certified Paged Retrieval (`P0-8`):**
Builds all visible pages strictly from visible records `R`, selects up to `kBudget` pages
deterministically by `pageScoreHi`, and evaluates `pagedRetrieval` on the resulting partition! -/
noncomputable def concretePagedRetrieval {ι P : Type*} [LinearOrder P] [DecidableEq P]
    {dK dV : ℕ} (R : Finset ι) (bucket : ι → P) (kBudget : ℕ)
    (u τ : ℝ) (q : Fin dK → ℝ) (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) :
    Fin dV → ℝ :=
  let pages := visiblePageIds R bucket
  let pageOf := buildVisiblePageOf R bucket ω k v
  let opened := selectTopPages (fun c => pageScoreHi τ q (pageOf c)) kBudget pages
  pagedRetrieval pages opened pageOf u τ q ω k v

/-- **Concrete Visible Paging Noninterference Theorem (`P0-8`, closes R2 §4.3):**
Perturbing bucket assignments, priors, keys, or payloads of ANY record outside the visible set `R`
leaves the page construction, page selection, and output of `concretePagedRetrieval` IDENTICAL! -/
theorem concretePagedRetrieval_congr {ι P : Type*} [LinearOrder P] [DecidableEq P]
    {dK dV : ℕ} (R : Finset ι) (kBudget : ℕ) (u τ : ℝ) (q : Fin dK → ℝ)
    {bucket₁ bucket₂ : ι → P} {ω₁ ω₂ : ι → ℝ} {k₁ k₂ : ι → Fin dK → ℝ} {v₁ v₂ : ι → Fin dV → ℝ}
    (hb : ∀ j ∈ R, bucket₁ j = bucket₂ j)
    (hω : ∀ j ∈ R, ω₁ j = ω₂ j)
    (hk : ∀ j ∈ R, k₁ j = k₂ j)
    (hv : ∀ j ∈ R, v₁ j = v₂ j) :
    concretePagedRetrieval R bucket₁ kBudget u τ q ω₁ k₁ v₁ =
      concretePagedRetrieval R bucket₂ kBudget u τ q ω₂ k₂ v₂ := by
  unfold concretePagedRetrieval
  have hbp := buildVisiblePages_congr R hb hω hk hv
  have hpage_eq : buildVisiblePageOf R bucket₁ ω₁ k₁ v₁ = buildVisiblePageOf R bucket₂ ω₂ k₂ v₂ :=
    funext hbp.2
  rw [hbp.1, hpage_eq]
  refine pagedRetrieval_congr _ _ _ u τ q (selectTopPages_subset _ _ _) ?_ ?_ ?_
  · intro c _ j hj
    exact hω j (Finset.mem_filter.mp hj).1
  · intro c _ j hj
    exact hk j (Finset.mem_filter.mp hj).1
  · intro c _ j hj
    exact hv j (Finset.mem_filter.mp hj).1

/-- **Concrete Certified Paged Retrieval Error Bound (`P0-7`, `P0-8`):**
Every evaluation of `concretePagedRetrieval` automatically satisfies the computable Euclidean
error certificate against `visibleDenseRetrieval` on `R`! -/
theorem concretePagedRetrieval_cert {ι P : Type*} [LinearOrder P] [DecidableEq P]
    {dK dV : ℕ} (R : Finset ι) (bucket : ι → P) (kBudget : ℕ)
    {u τ M : ℝ} (q : Fin dK → ℝ) (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hM : 0 ≤ M)
    (hω : ∀ j ∈ R, 0 < ω j) (hv : ∀ j ∈ R, normSq (v j) ≤ M ^ 2) :
    let pages := visiblePageIds R bucket
    let pageOf := buildVisiblePageOf R bucket ω k v
    let opened := selectTopPages (fun c => pageScoreHi τ q (pageOf c)) kBudget pages
    normSq (vecSub (concretePagedRetrieval R bucket kBudget u τ q ω k v)
        (visibleDenseRetrieval R u ω (fun j => τ * vecDot q (k j)) v)) ≤
      min (4 * M ^ 2)
        ((2 * M * pagedTailUncertainty pages opened pageOf τ q /
          pagedZLowerBound pages opened pageOf u τ q ω k) ^ 2) := by
  classical
  exact paged_euclidean_error_cert (buildVisiblePages_partition R bucket ω k v hω)
    (selectTopPages_subset _ _ _) hu hτ hM hv

/-- Paged retrieval with **refreshed unopened payload summaries** `V_c(v) = ∑_{j ∈ c} ω_j v_j`
(fixed routing, page membership, keys, and proxies, while retaining computational dependence of
unopened `vSum` on the live payload tensor `v`, closing R2 §5.3 / `P1-9`). -/
noncomputable def pagedRetrievalRefreshed {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (u τ : ℝ) (q : Fin dK → ℝ) (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) :
    Fin dV → ℝ :=
  fun r =>
    ((∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) * v j r)
      + (∑ c ∈ pages \ opened,
          pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
            (pageCentroidScore τ q (pageOf c)) *
          (∑ j ∈ (pageOf c).members, ω j * v j r)))
    / pagedZ pages opened pageOf u τ q ω k

/-- On any valid partition, `pagedRetrievalRefreshed` agrees identically with `pagedRetrieval` (`P1-9`). -/
theorem pagedRetrievalRefreshed_eq_pagedRetrieval {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV : ℕ} {R : Finset ι} {pages opened : Finset P} {pageOf : P → SemanticPage ι dK dV}
    {u τ : ℝ} {q : Fin dK → ℝ} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition R pages pageOf ω k v) :
    pagedRetrievalRefreshed pages opened pageOf u τ q ω k v =
      pagedRetrieval pages opened pageOf u τ q ω k v := by
  funext r
  unfold pagedRetrievalRefreshed pagedRetrieval
  congr 2
  refine Finset.sum_congr rfl (fun c hc => ?_)
  rw [(hpart.valid c (Finset.sdiff_subset hc)).vSum_eq r]

/-- **Exact Training Gradient Through Refreshed Unopened Page Summaries (`P1-9`, closes R2 §5.3):**
Holding page membership, routing `opened`, keys `k`, and proxies `a_c` fixed while refreshing
`V_c(v) = ∑_{j ∈ c} ω_j v_j`, differentiating `pagedRetrievalRefreshed` with respect to ANY
unopened record's payload coordinate `v j0 r` yields the exact strictly positive gradient
`ω j0 * a_{c0} / Z_paged > 0`! -/
theorem refreshed_summary_deriv_value {ι P : Type*} [DecidableEq ι] [DecidableEq P] {dK dV : ℕ}
    {R : Finset ι} {pages opened : Finset P} {pageOf : P → SemanticPage ι dK dV}
    {u τ : ℝ} {q : Fin dK → ℝ} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition R pages pageOf ω k v) (hsub : opened ⊆ pages) (hu : 0 < u)
    {c0 : P} (hc0 : c0 ∈ pages \ opened) {j0 : ι} (hj0 : j0 ∈ (pageOf c0).members) (r : Fin dV) :
    let a0 := pagedProxy (pageScoreLo τ q (pageOf c0)) (pageScoreHi τ q (pageOf c0))
      (pageCentroidScore τ q (pageOf c0))
    let Z := pagedZ pages opened pageOf u τ q ω k
    HasDerivAt
      (fun x : ℝ =>
        pagedRetrievalRefreshed pages opened pageOf u τ q ω k
          (Function.update v j0 (Function.update (v j0) r x)) r)
      (ω j0 * a0 / Z) (v j0 r) ∧
    0 < ω j0 * a0 / Z := by
  dsimp only
  set aOf : P → ℝ := fun c =>
    pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
      (pageCentroidScore τ q (pageOf c))
  set Z := pagedZ pages opened pageOf u τ q ω k
  have hZpos : 0 < Z := lt_of_lt_of_le hu (pagedZ_ge_null (u := u) (τ := τ) (q := q) hpart hsub)
  have hc0_pages : c0 ∈ pages := Finset.sdiff_subset hc0
  have hωpos : 0 < ω j0 := (hpart.valid c0 hc0_pages).prior_pos j0 hj0
  have ha0pos : 0 < aOf c0 := pagedProxy_pos _ _ _
  -- Disjointness implies `j0` appears ONLY in page `c0`, NEVER in any other page `c ≠ c0`!
  have hj0_unique : ∀ c ∈ pages, c ≠ c0 → j0 ∉ (pageOf c).members := by
    intro c hc hne hmem
    have hdisj := hpart.disjoint hc hc0_pages hne
    exact Finset.disjoint_left.mp hdisj hmem hj0
  set rest : ℝ :=
    (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) * v j r) +
    (∑ c ∈ (pages \ opened).erase c0, aOf c * ∑ j ∈ (pageOf c).members, ω j * v j r) +
    aOf c0 * ∑ j ∈ (pageOf c0).members.erase j0, ω j * v j r
  have hfun_eq : ∀ x : ℝ,
      pagedRetrievalRefreshed pages opened pageOf u τ q ω k
        (Function.update v j0 (Function.update (v j0) r x)) r =
      ((ω j0 * aOf c0) * x + rest) / Z := by
    intro x
    unfold pagedRetrievalRefreshed
    dsimp only [Z, aOf]
    congr 1
    have hopen :
        ∑ c ∈ opened, ∑ j ∈ (pageOf c).members,
          ω j * Real.exp (τ * vecDot q (k j)) *
            Function.update v j0 (Function.update (v j0) r x) j r =
        ∑ c ∈ opened, ∑ j ∈ (pageOf c).members,
          ω j * Real.exp (τ * vecDot q (k j)) * v j r := by
      refine Finset.sum_congr rfl (fun c hc => Finset.sum_congr rfl (fun j hj => ?_))
      have hne_c : c ≠ c0 := fun heq => (Finset.mem_sdiff.mp hc0).2 (heq ▸ hc)
      have hne_j : j ≠ j0 := fun heq => hj0_unique c (hsub hc) hne_c (heq ▸ hj)
      simp [Function.update_of_ne hne_j]
    have hother :
        ∑ c ∈ (pages \ opened).erase c0,
          aOf c * ∑ j ∈ (pageOf c).members,
            ω j * Function.update v j0 (Function.update (v j0) r x) j r =
        ∑ c ∈ (pages \ opened).erase c0,
          aOf c * ∑ j ∈ (pageOf c).members, ω j * v j r := by
      refine Finset.sum_congr rfl (fun c hc => ?_)
      congr 1
      refine Finset.sum_congr rfl (fun j hj => ?_)
      have hne_c : c ≠ c0 := (Finset.mem_erase.mp hc).1
      have hc_p : c ∈ pages := Finset.sdiff_subset (Finset.mem_erase.mp hc).2
      have hne_j : j ≠ j0 := fun heq => hj0_unique c hc_p hne_c (heq ▸ hj)
      simp [Function.update_of_ne hne_j]
    have hc0_split :
        ∑ j ∈ (pageOf c0).members,
          ω j * Function.update v j0 (Function.update (v j0) r x) j r =
        ω j0 * x + ∑ j ∈ (pageOf c0).members.erase j0, ω j * v j r := by
      rw [← Finset.add_sum_erase _ _ hj0]
      congr 1
      · simp
      · refine Finset.sum_congr rfl (fun j hj => ?_)
        simp [Function.update_of_ne (Finset.mem_erase.mp hj).1]
    rw [hopen, ← Finset.add_sum_erase _ _ hc0, hother, hc0_split]
    dsimp only [rest]
    ring
  refine ⟨?_, by positivity⟩
  have hderiv := fixed_route_deriv_value (ω j0 * aOf c0) rest Z (v j0 r)
  simpa only [← hfun_eq] using hderiv

end CertifiedGeometricPaging

/-!
## 3. Strong Grounding Separation Witness & Positive Address-Coverage Theorem (P1-6)
-/
section GroundingCoverage

/-- Exact opened-page lookup returning `some j` when a record `j` in an opened page reaches
threshold `θ`, or `none` if no opened record reaches `θ`. -/
noncomputable def exactOpenedLookup {ι P : Type*} [DecidableEq ι] {dK dV : ℕ}
    (opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (score : ι → ℝ) (θ : ℝ) : Option ι :=
  let hits := (opened.biUnion (fun c => (pageOf c).members)).filter (fun j => θ ≤ score j)
  if h : hits.Nonempty then some h.choose else none

/-- **Deterministic Latest Eligible Hit (`P1-6`):**
Returns the maximum (latest) index `j ∈ S` satisfying both `elig j` (e.g., successor eligibility
`j + 2 ≤ t` and document/lexical constraints) and `θ ≤ score j`, or `none` if none exists. -/
noncomputable def latestEligibleHit (S : Finset ℕ) (elig : ℕ → Prop) [DecidablePred elig]
    (score : ℕ → ℝ) (θ : ℝ) : Option ℕ :=
  let hits := S.filter (fun j => elig j ∧ θ ≤ score j)
  if h : hits.Nonempty then some (hits.max' h) else none

/-- Deterministic latest eligible lookup restricted to the union of `opened` pages (`P1-6`). -/
noncomputable def latestOpenedHit {P : Type*} {dK dV : ℕ}
    (opened : Finset P) (pageOf : P → SemanticPage ℕ dK dV)
    (elig : ℕ → Prop) [DecidablePred elig] (score : ℕ → ℝ) (θ : ℝ) : Option ℕ :=
  latestEligibleHit (opened.biUnion (fun c => (pageOf c).members)) elig score θ

/-- Arithmetic lower bound `exp(12) > 51000` via `(6/5)^60 ≤ exp(12)`. -/
theorem exp_twelve_gt_51000 : (51000 : ℝ) < Real.exp 12 := by
  have hstep : (6 / 5 : ℝ) ≤ Real.exp (1 / 5 : ℝ) := by
    have := Real.add_one_le_exp (1 / 5 : ℝ); linarith
  have h60 : ((6 / 5 : ℝ) ^ 60) ≤ (Real.exp (1 / 5 : ℝ)) ^ 60 :=
    pow_le_pow_left₀ (by norm_num) hstep 60
  have hpow : (Real.exp (1 / 5 : ℝ)) ^ 60 = Real.exp 12 := by
    rw [← Real.exp_nat_mul]; congr 1; norm_num
  rw [hpow] at h60
  have hnum : (51000 : ℝ) < (6 / 5 : ℝ) ^ 60 := by norm_num
  linarith

/-- **Complete 2D Geometric Missed-Grounding Separation Witness (`P1-6`, closes R2 §5.2):**
Reproduces Astra's exact 2D geometric 99.685792%-mass counterexample through the ACTUAL
`buildVisiblePageOf`, `PagePartition`, `pageScoreHi`, `selectTopPages`, `pagedTailUncertainty`,
`pagedRetrieval`, `visibleDenseRetrieval`, and deterministic `latestOpenedHit`:
- `q = (8, 8)`, `τ = 1`, `u = 1`, `ω = 1`, `R = Finset.range 513`.
- 4 distractor pages `c ∈ {0, 1, 2, 3}` of 128 records each with alternating keys
  `(1, -1)` (even `j`) and `(-1, 1)` (odd `j`), giving exact score `0`, centroid `(0, 0)`,
  radius `√2`, box `[-1, 1]²`, and `pageScoreHi = min(16, 16) = 16`.
- 1 singleton target page `c = 4` (`members = {512}`) with key `k★ = (3/4, 3/4)`, payload `v = 1`,
  centroid `(3/4, 3/4)`, radius `0`, and `pageScoreLo = pageScoreHi = pageCentroidScore = 12`.
- Actual deterministic top-4 selection `selectTopPages (pageScoreHi 1 q ∘ pageOf) 4 pages` opens
  EXACTLY `{0, 1, 2, 3}` (`targetPage = 4 ∉ opened`)!
Then simultaneously:
  1. `PagePartition R pages pageOf ω k v` holds,
  2. `opened = {0, 1, 2, 3}` (derived from actual `selectTopPages` on `pageScoreHi`),
  3. `pagedTailUncertainty pages opened pageOf 1 q = 0`,
  4. `pagedRetrieval pages opened pageOf 1 1 q ω k v = visibleDenseRetrieval R 1 ω score v`,
  5. `99 / 100 < targetMass` (`exp 12 / (513 + exp 12) ≈ 99.685792%`),
  6. `targetPage ∉ opened`, AND
  7. `latestOpenedHit opened pageOf (fun _ => True) score 12 = none`! -/
theorem strong_missed_grounding_separation_witness :
    let R : Finset ℕ := Finset.range 513
    let bucket : ℕ → Fin 5 := fun j =>
      if h : j < 512 then ⟨j / 128, by omega⟩ else ⟨4, by decide⟩
    let q : Fin 2 → ℝ := fun _ => 8
    let ω : ℕ → ℝ := fun _ => 1
    let k : ℕ → Fin 2 → ℝ := fun j r =>
      if j = 512 then (3 / 4 : ℝ)
      else if j % 2 = 0 then (if r.val = 0 then (1 : ℝ) else (-1 : ℝ))
      else (if r.val = 0 then (-1 : ℝ) else (1 : ℝ))
    let v : ℕ → Fin 1 → ℝ := fun j _ => if j = 512 then (1 : ℝ) else 0
    let pages : Finset (Fin 5) := visiblePageIds R bucket
    let pageOf : Fin 5 → SemanticPage ℕ 2 1 := buildVisiblePageOf R bucket ω k v
    let opened : Finset (Fin 5) :=
      selectTopPages (fun c => pageScoreHi 1 q (pageOf c)) 4 pages
    let targetPage : Fin 5 := ⟨4, by decide⟩
    let score : ℕ → ℝ := fun j => 1 * vecDot q (k j)
    let targetMass : ℝ :=
      (ω 512 * Real.exp (score 512)) / visibleDenseZ R 1 ω score
    PagePartition R pages pageOf ω k v ∧
    opened = {⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩} ∧
    pagedTailUncertainty pages opened pageOf 1 q = 0 ∧
    pagedRetrieval pages opened pageOf 1 1 q ω k v = visibleDenseRetrieval R 1 ω score v ∧
    (99 : ℝ) / 100 < targetMass ∧
    targetPage ∉ opened ∧
    latestOpenedHit opened pageOf (fun _ => True) score 12 = none := by
  dsimp only
  set R : Finset ℕ := Finset.range 513
  set bucket : ℕ → Fin 5 := fun j =>
    if h : j < 512 then ⟨j / 128, by omega⟩ else ⟨4, by decide⟩
  set q : Fin 2 → ℝ := fun _ => 8
  set ω : ℕ → ℝ := fun _ => 1
  set k : ℕ → Fin 2 → ℝ := fun j r =>
    if j = 512 then (3 / 4 : ℝ)
    else if j % 2 = 0 then (if r.val = 0 then (1 : ℝ) else (-1 : ℝ))
    else (if r.val = 0 then (-1 : ℝ) else (1 : ℝ))
  set v : ℕ → Fin 1 → ℝ := fun j _ => if j = 512 then (1 : ℝ) else 0
  set pages : Finset (Fin 5) := visiblePageIds R bucket
  set pageOf : Fin 5 → SemanticPage ℕ 2 1 := buildVisiblePageOf R bucket ω k v
  set opened : Finset (Fin 5) :=
    selectTopPages (fun c => pageScoreHi 1 q (pageOf c)) 4 pages
  set targetPage : Fin 5 := ⟨4, by decide⟩
  set score : ℕ → ℝ := fun j => 1 * vecDot q (k j)
  -- 1. Partition holds unconditionally from `buildVisiblePages_partition`.
  have hpart : PagePartition R pages pageOf ω k v :=
    buildVisiblePages_partition R bucket ω k v (fun _ _ => by norm_num)
  -- 2. Characterize `pages` and the member sets of each page `c : Fin 5`.
  have hpages_univ : pages = Finset.univ := by
    ext c
    simp only [Finset.mem_univ, iff_true, pages, visiblePageIds, Finset.mem_image, R, Finset.mem_range]
    refine ⟨128 * c.val, by omega, ?_⟩
    dsimp only [bucket]
    by_cases hlt : 128 * c.val < 512
    · simp only [hlt, ↓reduceDIte]
      exact Fin.ext (by dsimp only; omega)
    · simp only [hlt, ↓reduceDIte]
      exact Fin.ext (by dsimp only; omega)
  have hmem_dist : ∀ c : Fin 5, c.val < 4 →
      R.filter (fun j => bucket j = c) = Finset.Ico (128 * c.val) (128 * (c.val + 1)) := by
    intro c hc
    ext j
    simp only [Finset.mem_filter, R, Finset.mem_range, Finset.mem_Ico, bucket]
    constructor
    · rintro ⟨hj, hbc⟩
      by_cases hlt : j < 512
      · simp only [hlt, ↓reduceDIte, Fin.ext_iff] at hbc
        omega
      · simp only [hlt, ↓reduceDIte, Fin.ext_iff] at hbc
        omega
    · rintro ⟨h1, h2⟩
      have hlt : j < 512 := by omega
      refine ⟨by omega, ?_⟩
      simp only [hlt, ↓reduceDIte, Fin.ext_iff]
      omega
  have hmem_target : R.filter (fun j => bucket j = targetPage) = {512} := by
    ext j
    simp only [Finset.mem_filter, R, Finset.mem_range, Finset.mem_singleton, bucket, targetPage]
    constructor
    · rintro ⟨hj, hbc⟩
      by_cases hlt : j < 512
      · simp only [hlt, ↓reduceDIte, Fin.ext_iff] at hbc
        omega
      · omega
    · rintro rfl
      simp
  -- 3. Exact scores: `score 512 = 12` and `score j = 0` for `j ≠ 512`.
  have hscore_512 : score 512 = 12 := by
    simp [score, vecDot, q, k, Fin.sum_univ_two]
    norm_num
  have hscore_other : ∀ j, j ≠ 512 → score j = 0 := by
    intro j hj
    simp only [score, vecDot, q, k, hj, ↓reduceIte, Fin.sum_univ_two, Fin.val_zero, Fin.val_one]
    by_cases hev : j % 2 = 0 <;> simp [hev]
  -- 4. Exact geometry of target page `c = 4` (`{512}`): `lo = hi = m = 12`.
  have htarget_geom :
      pageScoreLo 1 q (pageOf targetPage) = 12 ∧
      pageScoreHi 1 q (pageOf targetPage) = 12 ∧
      pageCentroidScore 1 q (pageOf targetPage) = 12 := by
    have hp4 : pageOf targetPage = buildPageOf {512} ω k v := by
      unfold pageOf buildVisiblePageOf; rw [hmem_target]
    rw [hp4]
    have hkBar : (buildPageOf {512} ω k v).kBar = fun _ => (3 / 4 : ℝ) := by
      funext r; simp [buildPageOf, ω, k]
    have hkLo : (buildPageOf {512} ω k v).kLo = fun _ => (3 / 4 : ℝ) := by
      funext r; simp [buildPageOf, k]
    have hkHi : (buildPageOf {512} ω k v).kHi = fun _ => (3 / 4 : ℝ) := by
      funext r; simp [buildPageOf, k]
    have hrad : (buildPageOf {512} ω k v).ballRadius = 0 := by
      simp [buildPageOf, ω, k, vecSub, normSq]
    have hm : pageCentroidScore 1 q (buildPageOf {512} ω k v) = 12 := by
      unfold pageCentroidScore vecDot
      rw [hkBar]; simp [q]; norm_num
    have hboxL : pageBoxLo 1 q (buildPageOf {512} ω k v) = 12 := by
      unfold pageBoxLo
      rw [hkLo]; simp [q]; norm_num
    have hboxH : pageBoxHi 1 q (buildPageOf {512} ω k v) = 12 := by
      unfold pageBoxHi
      rw [hkHi]; simp [q]; norm_num
    refine ⟨?_, ?_, hm⟩
    · unfold pageScoreLo; rw [hboxL, hm, hrad]; simp
    · unfold pageScoreHi; rw [hboxH, hm, hrad]; simp
  -- 5. Exact geometry of every distractor page `c.val < 4`: `pageScoreHi 1 q (pageOf c) = 16`.
  have hdist_hi : ∀ c : Fin 5, c.val < 4 → pageScoreHi 1 q (pageOf c) = 16 := by
    intro c hc
    have hpc : pageOf c = buildPageOf (Finset.Ico (128 * c.val) (128 * (c.val + 1))) ω k v := by
      unfold pageOf buildVisiblePageOf; rw [hmem_dist c hc]
    rw [hpc]
    set S := Finset.Ico (128 * c.val) (128 * (c.val + 1))
    have hne : S.Nonempty := ⟨128 * c.val, Finset.mem_Ico.mpr ⟨le_rfl, by omega⟩⟩
    have hmem0 : 128 * c.val ∈ S := Finset.mem_Ico.mpr ⟨le_rfl, by omega⟩
    have hmem1 : 128 * c.val + 1 ∈ S := Finset.mem_Ico.mpr ⟨by omega, by omega⟩
    have hnot512 : ∀ j ∈ S, j ≠ 512 := by
      intro j hj; have := (Finset.mem_Ico.mp hj).2; omega
    -- Weighted centroid is `(0, 0)` because consecutive pairs `(2n, 2n+1)` cancel identically!
    have hsum_zero : ∀ r : Fin 2, ∑ j ∈ S, ω j * k j r = 0 := by
      intro r
      have hpair64 : ∀ m : ℕ, m ≤ 64 →
          ∑ j ∈ Finset.Ico (128 * c.val) (128 * c.val + 2 * m), ω j * k j r = 0 := by
        intro m hm
        induction m with
        | zero => simp
        | succ t ih =>
          have h1 : 128 * c.val + 2 * (t + 1) = (128 * c.val + 2 * t) + 2 := by omega
          rw [h1]
          have hle1 : 128 * c.val ≤ 128 * c.val + 2 * t := by omega
          have hle2 : 128 * c.val + 2 * t ≤ 128 * c.val + 2 * t + 1 := by omega
          have hle3 : 128 * c.val + 2 * t + 1 ≤ 128 * c.val + 2 * t + 2 := by omega
          rw [← Finset.sum_Ico_consecutive _ hle1 (le_trans hle2 hle3), ih (by omega), zero_add]
          rw [← Finset.sum_Ico_consecutive _ hle2 hle3]
          simp only [Nat.Ico_succ_singleton, Finset.sum_singleton]
          have hneA : 128 * c.val + 2 * t ≠ 512 := by omega
          have hneB : 128 * c.val + 2 * t + 1 ≠ 512 := by omega
          have hev : (128 * c.val + 2 * t) % 2 = 0 := by omega
          have hod : (128 * c.val + 2 * t + 1) % 2 ≠ 0 := by omega
          simp only [ω, k, hneA, hneB, hev, hod, ↓reduceIte]
          fin_cases r <;> simp
      have hS_eq : S = Finset.Ico (128 * c.val) (128 * c.val + 2 * 64) := by
        dsimp only [S]; congr 1
      rw [hS_eq]
      exact hpair64 64 le_rfl
    have hkBar : (buildPageOf S ω k v).kBar = 0 := by
      funext r; simp [buildPageOf, hsum_zero r]
    have hkHi : (buildPageOf S ω k v).kHi = fun _ => 1 := by
      funext r
      simp only [buildPageOf, hne, ↓reduceDIte]
      apply le_antisymm
      · refine Finset.sup'_le hne _ (fun j hj => ?_)
        have hne5 : j ≠ 512 := hnot512 j hj
        simp only [k, hne5, ↓reduceIte]
        split_ifs <;> norm_num
      · fin_cases r
        · have hne5 : 128 * c.val ≠ 512 := hnot512 _ hmem0
          have hev : (128 * c.val) % 2 = 0 := by omega
          have hval : (1 : ℝ) = k (128 * c.val) ⟨0, by decide⟩ := by simp [k, hne5, hev]
          rw [hval]
          exact Finset.le_sup' (f := fun j => k j ⟨0, by decide⟩) hmem0
        · have hne5 : 128 * c.val + 1 ≠ 512 := hnot512 _ hmem1
          have hod : (128 * c.val + 1) % 2 ≠ 0 := by omega
          have hval : (1 : ℝ) = k (128 * c.val + 1) ⟨1, by decide⟩ := by simp [k, hne5, hod]
          rw [hval]
          exact Finset.le_sup' (f := fun j => k j ⟨1, by decide⟩) hmem1
    have hrad : (buildPageOf S ω k v).ballRadius = Real.sqrt 2 := by
      simp only [buildPageOf, hne, ↓reduceDIte]
      congr 1
      have hconst : ∀ j ∈ S, normSq (vecSub (k j)
          (fun r => (∑ i ∈ S, ω i * k i r) / ∑ i ∈ S, ω i)) = 2 := by
        intro j hj
        have hne5 : j ≠ 512 := hnot512 j hj
        have hbar : (fun r => (∑ i ∈ S, ω i * k i r) / ∑ i ∈ S, ω i) = 0 := by
          funext r; simp [hsum_zero r]
        rw [hbar]
        simp only [normSq, vecSub, Pi.zero_apply, sub_zero, k, hne5, ↓reduceIte,
          Fin.sum_univ_two, Fin.val_zero, Fin.val_one]
        by_cases hev : j % 2 = 0 <;> simp [hev] <;> norm_num
      apply le_antisymm
      · exact Finset.sup'_le hne _ (fun j hj => le_of_eq (hconst j hj))
      · rw [← hconst _ hmem0]
        exact Finset.le_sup' (f := fun j => normSq (vecSub (k j) _)) hmem0
    have hboxH : pageBoxHi 1 q (buildPageOf S ω k v) = 16 := by
      unfold pageBoxHi
      rw [hkHi]; simp [q]; norm_num
    have hm : pageCentroidScore 1 q (buildPageOf S ω k v) = 0 := by
      unfold pageCentroidScore vecDot
      rw [hkBar]; simp [q]
    have hballH : pageCentroidScore 1 q (buildPageOf S ω k v) +
        1 * Real.sqrt (normSq q) * (buildPageOf S ω k v).ballRadius = 16 := by
      rw [hm, hrad]
      have hqnorm : normSq q = 128 := by simp [normSq, q]; norm_num
      rw [hqnorm, zero_add, one_mul, ← Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 128)]
      have h256 : (128 : ℝ) * 2 = 16 ^ 2 := by norm_num
      rw [h256, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 16)]
    unfold pageScoreHi
    rw [hboxH, hballH, min_self]
  -- 6. Prove `opened = {0, 1, 2, 3}` directly from `selectTopPages_dominates` + `selectTopPages_card_eq_min`!
  have hopened_eq : opened = {⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩} := by
    have hcard : opened.card = 4 := by
      dsimp only [opened]
      rw [hpages_univ, selectTopPages_card_eq_min, Finset.card_univ, Fintype.card_fin]
      decide
    have hnot_t : targetPage ∉ opened := by
      intro ht
      have hsd_card : (pages \ opened).card = 1 := by
        rw [Finset.card_sdiff_of_subset (selectTopPages_subset _ _ _), hcard, hpages_univ,
          Finset.card_univ, Fintype.card_fin]
      obtain ⟨b, hb⟩ := Finset.card_pos.mp (by omega : 0 < (pages \ opened).card)
      have hb_ne : b ≠ targetPage := fun heq => (Finset.mem_sdiff.mp hb).2 (heq ▸ ht)
      have hb_lt : b.val < 4 := by
        have hlt5 : b.val < 5 := b.isLt
        have hne4 : b.val ≠ 4 := fun h => hb_ne (Fin.ext h)
        omega
      have hdom := selectTopPages_dominates (fun c => pageScoreHi 1 q (pageOf c)) 4 pages targetPage ht b hb
      rw [hdist_hi b hb_lt, htarget_geom.2.1] at hdom
      linarith
    have hsub_erase : opened ⊆ ({⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩} : Finset (Fin 5)) := by
      intro c hc
      have hne4 : c.val ≠ 4 := fun h => hnot_t (by
        have heq : c = targetPage := Fin.ext h
        exact heq ▸ hc)
      have hlt5 : c.val < 5 := c.isLt
      fin_cases c <;> simp_all
    exact Finset.eq_of_subset_of_card_le hsub_erase (by rw [hcard]; decide)
  -- 7. Remaining properties follow cleanly from exact `pageScoreLo/Hi/CentroidScore = 12` on `c = 4`.
  have hsdiff : pages \ opened = {targetPage} := by
    rw [hpages_univ, hopened_eq]; decide
  have hproxy12 : pagedProxy 12 12 12 = Real.exp 12 := by
    unfold pagedProxy
    have h1 : (Real.exp 12 + Real.exp 12) / 2 = Real.exp 12 := by ring
    rw [h1]
    exact min_eq_left (by linarith [Real.exp_pos 12])
  have hEtail : pagedTailUncertainty pages opened pageOf 1 q = 0 := by
    unfold pagedTailUncertainty
    rw [hsdiff, Finset.sum_singleton, htarget_geom.1, htarget_geom.2.1, htarget_geom.2.2, hproxy12]
    ring
  have hsub_open : opened ⊆ pages :=
    selectTopPages_subset (fun c => pageScoreHi 1 q (pageOf c)) 4 pages
  have hret_eq : pagedRetrieval pages opened pageOf 1 1 q ω k v =
      visibleDenseRetrieval R 1 ω score v := by
    have hv_bound : ∀ j ∈ R, normSq (v j) ≤ (1 : ℝ) ^ 2 := by
      intro j _
      simp only [normSq, v, Fin.sum_univ_one]
      split_ifs <;> norm_num
    have hcert := paged_euclidean_error_cert (q := q) hpart hsub_open
      (by norm_num : (0 : ℝ) < 1) (by norm_num : (0 : ℝ) ≤ 1) (by norm_num : (0 : ℝ) ≤ 1) hv_bound
    rw [hEtail] at hcert
    have hzero : normSq (vecSub (pagedRetrieval pages opened pageOf 1 1 q ω k v)
        (visibleDenseRetrieval R 1 ω score v)) ≤ 0 := by
      have hmin := le_trans hcert (min_le_right _ _)
      rw [mul_zero, zero_div, zero_pow (by norm_num : 2 ≠ 0)] at hmin
      exact hmin
    have hnn := normSq_nonneg_v66 (vecSub (pagedRetrieval pages opened pageOf 1 1 q ω k v)
      (visibleDenseRetrieval R 1 ω score v))
    have heq0 : normSq (vecSub (pagedRetrieval pages opened pageOf 1 1 q ω k v)
        (visibleDenseRetrieval R 1 ω score v)) = 0 := le_antisymm hzero hnn
    funext r
    fin_cases r
    simp only [normSq, vecSub, Fin.sum_univ_one, sq_eq_zero_iff, sub_eq_zero] at heq0
    exact heq0
  have hZdense_val : visibleDenseZ R 1 ω score = 513 + Real.exp 12 := by
    unfold visibleDenseZ
    have h512 : 512 ∈ R := Finset.mem_range.mpr (by omega)
    rw [← Finset.add_sum_erase _ _ h512]
    have hrest : ∑ j ∈ R.erase 512, ω j * Real.exp (score j) = 512 := by
      have hcongr : ∑ j ∈ R.erase 512, ω j * Real.exp (score j) = ∑ _j ∈ R.erase 512, (1 : ℝ) :=
        Finset.sum_congr rfl (fun j hj => by
          have hne : j ≠ 512 := (Finset.mem_erase.mp hj).1
          simp [ω, hscore_other j hne])
      rw [hcongr, Finset.sum_const, Finset.card_erase_of_mem h512]
      have hcard : R.card = 513 := Finset.card_range 513
      rw [hcard]; norm_num
    rw [hrest, hscore_512]
    simp only [ω, one_mul]
    ring
  have hmass : (99 : ℝ) / 100 < (ω 512 * Real.exp (score 512)) / visibleDenseZ R 1 ω score := by
    rw [hZdense_val, hscore_512]
    simp only [ω, one_mul]
    have hexp12 : (51000 : ℝ) < Real.exp 12 := exp_twelve_gt_51000
    have hden_pos : 0 < 513 + Real.exp 12 := by linarith [Real.exp_pos 12]
    rw [div_lt_div_iff₀ (by norm_num : (0 : ℝ) < 100) hden_pos]
    linarith
  have hnot_open : targetPage ∉ opened := by rw [hopened_eq]; decide
  have hlookup_none : latestOpenedHit opened pageOf (fun _ => True) score 12 = none := by
    unfold latestOpenedHit latestEligibleHit
    suffices hempty :
        ((opened.biUnion (fun c => (pageOf c).members)).filter
          (fun j => True ∧ (12 : ℝ) ≤ score j)) = ∅ by
      rw [hempty]; simp
    rw [Finset.filter_eq_empty_iff]
    intro j hj
    rcases Finset.mem_biUnion.mp hj with ⟨c, hc, hjc⟩
    have hc4 : c.val < 4 := by
      rw [hopened_eq] at hc
      simp only [Finset.mem_insert, Finset.mem_singleton] at hc
      rcases hc with rfl | rfl | rfl | rfl <;> decide
    have hj_ico : j ∈ Finset.Ico (128 * c.val) (128 * (c.val + 1)) := by
      simpa only [pageOf, buildVisiblePageOf, buildPageOf, hmem_dist c hc4] using hjc
    have hne512 : j ≠ 512 := by have := (Finset.mem_Ico.mp hj_ico).2; omega
    rw [hscore_other j hne512]
    norm_num
  exact ⟨hpart, hopened_eq, hEtail, hret_eq, hmass, hnot_open, hlookup_none⟩

/-- **Complementary Positive Address-Coverage Theorem (P1-6):**
Whenever every unopened page `c ∈ pages \ opened` has geometric upper score `h_c < θ`,
EVERY visible record `j ∈ R` achieving `s_j ≥ θ` belongs to some opened page `c ∈ opened`,
so the filtered hit set over `opened` is IDENTICAL to the full dense visible hit set `R`! -/
theorem opened_hits_eq_dense_hits {ι P : Type*} [DecidableEq ι] [DecidableEq P] {dK dV : ℕ}
    {R : Finset ι} {pages opened : Finset P} {pageOf : P → SemanticPage ι dK dV}
    {τ θ : ℝ} {q : Fin dK → ℝ} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition R pages pageOf ω k v) (hsub : opened ⊆ pages) (hτ : 0 ≤ τ)
    (hunopened : ∀ c ∈ pages \ opened, pageScoreHi τ q (pageOf c) < θ) :
    (opened.biUnion (fun c => (pageOf c).members)).filter (fun j => θ ≤ τ * vecDot q (k j)) =
      R.filter (fun j => θ ≤ τ * vecDot q (k j)) := by
  ext j
  simp only [Finset.mem_filter, Finset.mem_biUnion]
  constructor
  · rintro ⟨⟨c, hc, hjc⟩, hge⟩
    refine ⟨?_, hge⟩
    rw [← hpart.cover]
    exact Finset.mem_biUnion.mpr ⟨c, hsub hc, hjc⟩
  · rintro ⟨hjR, hge⟩
    refine ⟨?_, hge⟩
    rw [← hpart.cover] at hjR
    rcases Finset.mem_biUnion.mp hjR with ⟨c, hc, hjc⟩
    by_cases hopen : c ∈ opened
    · exact ⟨c, hopen, hjc⟩
    · exfalso
      have hcsdiff : c ∈ pages \ opened := Finset.mem_sdiff.mpr ⟨hc, hopen⟩
      have hhi := (page_score_in_interval (hpart.valid c hc) hτ q hjc).2
      have hlt := hunopened c hcsdiff
      linarith

/-- **Deterministic Latest-Eligible Opened Lookup Equivalence (`P1-6`):**
Under any eligibility predicate `elig : ℕ → Prop` (including successor eligibility `j + 2 ≤ t`
and same-document/lexical constraints), whenever every unopened page satisfies `pageScoreHi < θ`,
the deterministic latest eligible hit in `opened` equals the deterministic latest eligible hit
in the full dense visible set `R`! -/
theorem latestOpenedHit_eq_dense {P : Type*} [DecidableEq P] {dK dV : ℕ}
    {R : Finset ℕ} {pages opened : Finset P} {pageOf : P → SemanticPage ℕ dK dV}
    (elig : ℕ → Prop) [DecidablePred elig]
    {τ θ : ℝ} {q : Fin dK → ℝ} {ω : ℕ → ℝ} {k : ℕ → Fin dK → ℝ} {v : ℕ → Fin dV → ℝ}
    (hpart : PagePartition R pages pageOf ω k v) (hsub : opened ⊆ pages) (hτ : 0 ≤ τ)
    (hunopened : ∀ c ∈ pages \ opened, pageScoreHi τ q (pageOf c) < θ) :
    latestOpenedHit opened pageOf elig (fun j => τ * vecDot q (k j)) θ =
      latestEligibleHit R elig (fun j => τ * vecDot q (k j)) θ := by
  unfold latestOpenedHit latestEligibleHit
  have heq : (opened.biUnion (fun c => (pageOf c).members)).filter
        (fun j => elig j ∧ θ ≤ τ * vecDot q (k j)) =
      R.filter (fun j => elig j ∧ θ ≤ τ * vecDot q (k j)) := by
    have hbase := opened_hits_eq_dense_hits hpart hsub hτ hunopened
    ext j
    have hmem := Finset.ext_iff.mp hbase j
    simp only [Finset.mem_filter] at hmem ⊢
    constructor
    · rintro ⟨h1, he, h2⟩
      exact ⟨(hmem.mp ⟨h1, h2⟩).1, he, h2⟩
    · rintro ⟨h1, he, h2⟩
      exact ⟨(hmem.mpr ⟨h1, h2⟩).1, he, h2⟩
  simp only [heq]

end GroundingCoverage

/-!
## 4. Concrete Multi-Read Nonlinear Terminal Fusion & Lipschitz Logit Margin (P1-8)
-/
section MultiReadNonlinearFusion

/-- Concrete multi-read nonlinear terminal logit head (`P1-8`):
`ℓ_t(y) = ⟨W_head y, H_t + fusion H_t reads⟩ + lexicalBonus_t(y)`. -/
def terminalFusedLogits {V d K dMem : ℕ}
    (W_head : Fin V → Fin d → ℝ)
    (H : Fin d → ℝ)
    (reads : Fin K → Fin dMem → ℝ)
    (fusion : (Fin d → ℝ) → (Fin K → Fin dMem → ℝ) → Fin d → ℝ)
    (lexicalBonus : Fin V → ℝ) : Fin V → ℝ :=
  fun y => vecDot (W_head y) (vecAdd H (fusion H reads)) + lexicalBonus y

/-- Zero fusion recovers the exact v6.5 linear-head + lexical-pointer baseline (`P1-8`). -/
theorem terminalFusedLogits_zero_fusion {V d K dMem : ℕ}
    (W_head : Fin V → Fin d → ℝ) (H : Fin d → ℝ)
    (reads : Fin K → Fin dMem → ℝ) (lexicalBonus : Fin V → ℝ) :
    terminalFusedLogits W_head H reads (fun _ _ => 0) lexicalBonus =
      fun y => vecDot (W_head y) H + lexicalBonus y := by
  funext y
  unfold terminalFusedLogits vecAdd
  congr 1
  unfold vecDot
  exact Finset.sum_congr rfl (fun i _ => by simp)

/-- Visibility / agreement congruence for `terminalFusedLogits` (`P1-8`). -/
theorem terminalFusedLogits_congr {V d K dMem : ℕ}
    (W_head : Fin V → Fin d → ℝ)
    (fusion : (Fin d → ℝ) → (Fin K → Fin dMem → ℝ) → Fin d → ℝ)
    {H₁ H₂ : Fin d → ℝ} {reads₁ reads₂ : Fin K → Fin dMem → ℝ}
    {lex₁ lex₂ : Fin V → ℝ}
    (hH : H₁ = H₂) (hr : ∀ k : Fin K, reads₁ k = reads₂ k) (hl : lex₁ = lex₂) :
    terminalFusedLogits W_head H₁ reads₁ fusion lex₁ =
      terminalFusedLogits W_head H₂ reads₂ fusion lex₂ := by
  have hrf : reads₁ = reads₂ := funext hr
  rw [hH, hrf, hl]

/-- **Lipschitz Retrieval-to-Logit Margin Preservation Theorem (P1-8):**
If each head row satisfies `‖W_head y‖₂ ≤ L_W`, `fusion` is `L_f`-Lipschitz in its `K` semantic
reads (`‖fusion H r̂ - fusion H r‖₂ ≤ L_f * ∑ k, ‖r̂ k - r k‖₂`), each read error satisfies
`‖r̂ k - r k‖₂ ≤ ε k`, and the dense logit margin satisfies
`ℓ_dense(y★) - ℓ_dense(y) > 2 * L_W * L_f * ∑ k, ε k` for all `y ≠ y★`,
then the approximate/paged logits strictly preserve the exact top-1 prediction `y★`! -/
theorem terminalFusedLogits_margin_preserved {V d K dMem : ℕ}
    (W_head : Fin V → Fin d → ℝ) (H : Fin d → ℝ)
    (readsDense readsApprox : Fin K → Fin dMem → ℝ)
    (fusion : (Fin d → ℝ) → (Fin K → Fin dMem → ℝ) → Fin d → ℝ)
    (lexicalBonus : Fin V → ℝ)
    {L_W L_f : ℝ} {ε : Fin K → ℝ}
    (hLW_nn : 0 ≤ L_W) (hLf_nn : 0 ≤ L_f)
    (hW : ∀ y : Fin V, Real.sqrt (normSq (W_head y)) ≤ L_W)
    (hlip : Real.sqrt (normSq (vecSub (fusion H readsApprox) (fusion H readsDense))) ≤
      L_f * ∑ k : Fin K, Real.sqrt (normSq (vecSub (readsApprox k) (readsDense k))))
    (herr : ∀ k : Fin K, Real.sqrt (normSq (vecSub (readsApprox k) (readsDense k))) ≤ ε k)
    (yStar : Fin V)
    (hmargin : ∀ y : Fin V, y ≠ yStar →
      2 * L_W * L_f * (∑ k : Fin K, ε k) <
        terminalFusedLogits W_head H readsDense fusion lexicalBonus yStar -
        terminalFusedLogits W_head H readsDense fusion lexicalBonus y) :
    ∀ y : Fin V, y ≠ yStar →
      terminalFusedLogits W_head H readsApprox fusion lexicalBonus y <
      terminalFusedLogits W_head H readsApprox fusion lexicalBonus yStar := by
  have hfus_le : Real.sqrt (normSq (vecSub (fusion H readsApprox) (fusion H readsDense))) ≤
      L_f * ∑ k : Fin K, ε k :=
    hlip.trans (mul_le_mul_of_nonneg_left (Finset.sum_le_sum (fun k _ => herr k)) hLf_nn)
  have hlogit_err : ∀ y : Fin V,
      |terminalFusedLogits W_head H readsApprox fusion lexicalBonus y -
        terminalFusedLogits W_head H readsDense fusion lexicalBonus y| ≤
      L_W * (L_f * ∑ k : Fin K, ε k) := by
    intro y
    have hdiff : terminalFusedLogits W_head H readsApprox fusion lexicalBonus y -
        terminalFusedLogits W_head H readsDense fusion lexicalBonus y =
        vecDot (W_head y) (vecSub (fusion H readsApprox) (fusion H readsDense)) := by
      unfold terminalFusedLogits vecDot vecAdd vecSub
      have h1 : (∑ i : Fin d, W_head y i * (H i + fusion H readsApprox i)) + lexicalBonus y -
          ((∑ i : Fin d, W_head y i * (H i + fusion H readsDense i)) + lexicalBonus y) =
          (∑ i : Fin d, W_head y i * (H i + fusion H readsApprox i)) -
          (∑ i : Fin d, W_head y i * (H i + fusion H readsDense i)) := by ring
      rw [h1, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [hdiff]
    calc |vecDot (W_head y) (vecSub (fusion H readsApprox) (fusion H readsDense))|
        ≤ Real.sqrt (normSq (W_head y)) *
            Real.sqrt (normSq (vecSub (fusion H readsApprox) (fusion H readsDense))) :=
          abs_vecDot_le_sqrt_normSq _ _
      _ ≤ L_W * (L_f * ∑ k : Fin K, ε k) :=
          mul_le_mul (hW y) hfus_le (Real.sqrt_nonneg _) hLW_nn
  intro y hne
  have he1 := (abs_le.mp (hlogit_err yStar)).1
  have he2 := (abs_le.mp (hlogit_err y)).2
  have hm := hmargin y hne
  linarith

/-- **Multi-Read Nonlinear Fusion Separation Witness (P1-8):**
Two two-item evidence pairs `((1, 0), (-1, 0))` and `((0, 0), (0, 0))` have IDENTICAL single-read
uniform mean `(0, 0)` (so any single-read mean readout gives identical output), whereas a
two-read nonlinear comparison head `(r₀, r₁) ↦ ‖r₀ - r₁‖₂²` cleanly separates them (`4 ≠ 0`). -/
theorem multi_read_nonlinear_separation_witness :
    let pairA : Fin 2 → Fin 2 → ℝ := fun k i =>
      if i.val = 0 then (if k.val = 0 then 1 else -1) else 0
    let pairB : Fin 2 → Fin 2 → ℝ := fun _ _ => 0
    let meanOf : (Fin 2 → Fin 2 → ℝ) → Fin 2 → ℝ := fun p i => (p 0 i + p 1 i) / 2
    let nlCompare : (Fin 2 → Fin 2 → ℝ) → ℝ := fun p => normSq (vecSub (p 0) (p 1))
    meanOf pairA = meanOf pairB ∧ nlCompare pairA ≠ nlCompare pairB := by
  constructor
  · funext i
    fin_cases i <;> norm_num
  · unfold normSq vecSub
    norm_num [Fin.sum_univ_two]

end MultiReadNonlinearFusion

end Chord
