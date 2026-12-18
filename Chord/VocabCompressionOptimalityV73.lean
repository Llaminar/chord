-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Chord.CompileTimeSwiGLUOptimalityV73

/-!
# Chord v7.3 — Tied-Vocabulary Head–Tail Compression & Joint Multi-Component Budget DP

This module formalizes the exact-real and combinatorial optimality guarantees underlying Chord
v7.3's strictly tied Head–Tail vocabulary compression (`E_head` exact full-rank `[V_head, d]` +
`E_tail = U_tail B_tailᵀ` shared low-rank `[V_tail, r]` + `[d, r]`) and heterogeneous joint
multi-component compression DP (`trustLevel = 0`, zero `sorry`, standard axioms only):

1. **Exact Tied-Vocab KL Path Integral, Affine+Ridge Gain Optimality & Backbone Drift
   (`pathIntegral`, `tiedPath`, `gainFold`, `gainOptimalAffineRidge`, `gainOptimal`, `driftKL`):**
   Proves the exact Fisher path integral `klSoftmax z (z + u) = ∫_0^1 (1 - t) Var_{z+tu}(u) dt`,
   its tied input+output perturbation split, exact terminal gain folding into `offset + w` norms,
   global `IsLeast` (plus quadratic strong-convexity) optimality of `d`-dimensional terminal gains
   for affine logits `b i + A i g` with nonnegative ridge `(ρ / 2) ‖g - g₀‖₂²`, and end-to-end KL
   control under propagated input-embedding drift (`transportBudget_unroll_and_ATG_drift` +
   `logit_oscillation_ce_tv_kl_cert`).
2. **Weighted Eckart–Young & Optimal Head–Tail Selection (`cutoff`, `fixedHead`, `frobLower`,
   `truncEnergy`, `weightedEY`, `separation`, `jointHead`):**
   Proves the fractional-knapsack threshold certificate, exact `IsLeast` optimality of threshold
   head selection for a fixed tail basis, two-sided whitened weighted Eckart–Young global
   optimality (`L * (E - X) * R`), a concrete rank-1 separation beating Euclidean SVD, and
   conditional global head-tail optimality across refitted tails (noting greedy residual sorting
   + single tail refit improves monotonically over the fixed basis without certifying `hbest`).
3. **Heterogeneous Joint Bellman DP & Exact Compute/Traffic Accounting (`jointBellman`,
   `jointBellmanApprox`, `frontier`, `price`, `counts`, `flagship`):**
   Proves exact `IsLeast` and quantitative slack-tolerant (`N * (ε_bell + ε_tight) + ε_end`)
   Bellman DP optimality across heterogeneous component families (vocab, FFN, DeltaNet, Attention),
   monotone Pareto frontiers, monotone Lagrange-price budgets, exact Head–Tail storage / FLOP /
   bias-excluded BF16 weight-read crossover inequalities, and the exact real `Qwen/Qwen3.5-0.8B`
   `20.008%` flagship compression witness (`601,856,832` total = `485,137,216` core +
   `116,719,616` vocab params, `233,439,232 < 250,000,000` BF16 decode weight-read bytes, and
   `150,536,192` total parameters removed).
-/

namespace Chord.V73.Vocab

open Finset Chord.V67 Chord.V70 Chord.V70.ZeroBackprop
noncomputable section

/-- Exact Fisher path-integral representation of forward softmax KL divergence. -/
theorem pathIntegral {V : ℕ} (hv : 0 < V) (z u : Fin V → ℝ) :
    klSoftmax z (z + u) =
      ∫ t in (0 : ℝ)..1, (1 - t) * softmaxVar (z + t • u) u := by
  let g (t : ℝ) := klSoftmax z (z + t • u)
  let a (t : ℝ) := softmaxMean (z + t • u) u - softmaxMean z u
  let b (t : ℝ) := softmaxVar (z + t • u) u
  obtain ⟨h0, hg, _, ha, _, _, _, _⟩ := fisher_path hv z u
  have hd (t : ℝ) : HasDerivAt (fun x => g x + (1 - x) * a x) ((1 - t) * b t) t := by
    have h1 : HasDerivAt g (a t) t := hg t
    have h2 : HasDerivAt a (b t) t := ha t
    convert h1.add (((hasDerivAt_id' t).const_sub 1).mul h2) using 1
    ring
  have hc : Continuous b := by
    have hp (i : Fin V) : Continuous (fun t : ℝ => softmaxVec (z + t • u) i) := by
      unfold softmaxVec
      apply Continuous.div
      · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
        fun_prop
      · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
        fun_prop
      · exact fun t => (sum_exp_pos hv (z + t • u)).ne'
    unfold b softmaxVar softmaxMean
    exact continuous_finsetSum _ fun i _ => (hp i).mul
      ((continuous_const.sub (continuous_finsetSum _ fun j _ =>
        (hp j).mul continuous_const)).pow 2)
  have hi := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (a := (0 : ℝ)) (b := 1) (fun t _ => hd t)
    (((continuous_const.sub continuous_id).mul hc).intervalIntegrable 0 1)
  have hz : g 0 = 0 := h0
  have ha0 : a 0 = 0 := by simp [a]
  rw [hz, ha0] at hi
  simpa [g, b] using hi.symm

/-- Exact weighted KL path integral decomposing tied-vocabulary logit shift into output-head
compression `(F - E) h` plus propagated hidden-state drift `F (k - h)`. -/
theorem tiedPath {V d N : ℕ} (hv : 0 < V) (E F : Rect V d)
    (h k : Fin N → Fin d → ℝ) (w : Fin N → ℝ) :
    let z := fun i => E.mulVec (h i)
    let u := fun i => (F - E).mulVec (h i) + F.mulVec (k i - h i)
    (∑ i, w i * klSoftmax (z i) (F.mulVec (k i))) =
      ∑ i, w i * (∫ t in (0 : ℝ)..1, (1 - t) * softmaxVar (z i + t • u i) (u i)) := by
  intro z u
  refine sum_congr rfl fun i _ => ?_
  have he : z i + u i = F.mulVec (k i) := by
    dsimp only [z, u]
    rw [Matrix.sub_mulVec, Matrix.mulVec_sub]
    abel
  rw [← pathIntegral hv, he]

/-- Exact folding of scalar logit temperature `β` into an `offset + w` terminal RMSNorm weight
while keeping the tied vocabulary matrix `E` unchanged. -/
theorem gainFold {V d : ℕ} (E : Rect V d) (y w : Fin d → ℝ) (offset β : ℝ) :
    E.mulVec (fun i => y i * (offset + (β * (offset + w i) - offset))) =
      β • E.mulVec (fun i => y i * (offset + w i)) := by
  ext v
  simp only [Matrix.mulVec, dotProduct, Pi.smul_apply, smul_eq_mul, mul_sum]
  exact sum_congr rfl fun i _ => by ring

/-- Global `IsLeast` optimality (with explicit quadratic strong-convexity gap) for a
`d`-dimensional terminal gain `g` under affine logits `b i + (A i).mulVec x` and nonnegative
quadratic regularization `(ρ / 2) * ∑ j, (x j - g0 j)^2` (`0 ≤ ρ`). Covers both unregularized
linear logits (`ρ = 0, b = 0`, see `gainOptimal`) and regularized deployed calibration
`(1 / N) ∑ KL(z_i, A_i g + b_i) + (ρ / 2) ‖g - g₀‖₂²`. -/
theorem gainOptimalAffineRidge {V N d : ℕ} (hv : 0 < V)
    (z : Fin N → Fin V → ℝ) (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i)
    (A : Fin N → Rect V d) (b : Fin N → Fin V → ℝ)
    (g g0 : Fin d → ℝ) (ρ : ℝ) (hρ : 0 ≤ ρ)
    (hs : ∀ u : Fin d → ℝ,
      (∑ i, w i * softmaxMean (b i + (A i).mulVec g) ((A i).mulVec u)) +
        ρ * (∑ j, (g j - g0 j) * u j) =
      ∑ i, w i * softmaxMean (z i) ((A i).mulVec u)) :
    let obj := fun x : Fin d → ℝ =>
      (∑ i, w i * klSoftmax (z i) (b i + (A i).mulVec x)) +
        (ρ / 2) * (∑ j, (x j - g0 j) ^ 2)
    IsLeast {q : ℝ | ∃ x, q = obj x} (obj g) ∧
      ∀ x : Fin d → ℝ, obj g + (ρ / 2) * (∑ j, (x j - g j) ^ 2) ≤ obj x := by
  intro obj
  have hstrong : ∀ x : Fin d → ℝ, obj g + (ρ / 2) * (∑ j, (x j - g j) ^ 2) ≤ obj x := by
    intro x
    let u : Fin d → ℝ := x - g
    have hkl : ∀ i : Fin N,
        w i * (klSoftmax (z i) (b i + (A i).mulVec g) +
          (softmaxMean (b i + (A i).mulVec g) ((A i).mulVec u) -
            softmaxMean (z i) ((A i).mulVec u))) ≤
        w i * klSoftmax (z i) (b i + (A i).mulVec x) := by
      intro i
      refine mul_le_mul_of_nonneg_left ?_ (hw i)
      have hconv := (forward_kl_temp_convex hv (z i) ((A i).mulVec u) (b i + (A i).mulVec g)).2.2.2.2.2.1 0 1
      have h0 : scaledLogits ((A i).mulVec u) (b i + (A i).mulVec g) 0 = b i + (A i).mulVec g := by
        ext v; simp [scaledLogits]
      have h1 : scaledLogits ((A i).mulVec u) (b i + (A i).mulVec g) 1 = b i + (A i).mulVec x := by
        ext v; simp [scaledLogits, u, Matrix.mulVec_sub]; ring
      dsimp only at hconv
      rw [h0, h1, sub_zero, mul_one] at hconv
      exact hconv
    have hsum := sum_le_sum fun i (_ : i ∈ univ) => hkl i
    simp only [mul_add, mul_sub, sum_add_distrib, sum_sub_distrib] at hsum
    have hquad : (ρ / 2) * (∑ j, (x j - g0 j) ^ 2) =
        (ρ / 2) * (∑ j, (g j - g0 j) ^ 2) + ρ * (∑ j, (g j - g0 j) * u j) +
        (ρ / 2) * (∑ j, (x j - g j) ^ 2) := by
      have hpt (j : Fin d) : (x j - g0 j) ^ 2 =
          (g j - g0 j) ^ 2 + 2 * ((g j - g0 j) * u j) + (x j - g j) ^ 2 := by
        dsimp only [u, Pi.sub_apply]
        ring
      simp_rw [hpt, sum_add_distrib, ← mul_sum]
      ring
    have hstat := hs u
    dsimp only [obj]
    linarith
  refine ⟨⟨⟨g, rfl⟩, ?_⟩, hstrong⟩
  rintro _ ⟨x, rfl⟩
  have hnn : 0 ≤ (ρ / 2) * (∑ j, (x j - g j) ^ 2) :=
    mul_nonneg (div_nonneg hρ (by norm_num)) (sum_nonneg fun _ _ => sq_nonneg _)
  linarith [hstrong x]

/-- A certificate for an unconstrained `d`-dimensional terminal gain (`ρ = 0, b = 0` corollary
of `gainOptimalAffineRidge`). Only the logits of the calibration rows need to be linear in the
gain. -/
theorem gainOptimal {V N d : ℕ} (hv : 0 < V)
    (z : Fin N → Fin V → ℝ) (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i)
    (A : Fin N → Rect V d) (g : Fin d → ℝ)
    (hs : ∀ u : Fin d → ℝ,
      (∑ i, w i * softmaxMean ((A i).mulVec g) ((A i).mulVec u)) =
        ∑ i, w i * softmaxMean (z i) ((A i).mulVec u)) :
    IsLeast {q : ℝ | ∃ x, q = ∑ i, w i * klSoftmax (z i) ((A i).mulVec x)}
      (∑ i, w i * klSoftmax (z i) ((A i).mulVec g)) := by
  have h := (gainOptimalAffineRidge hv z w hw A (fun _ => 0) g 0 0 le_rfl (fun u => by
    simpa using hs u)).1
  simpa using h

/-- End-to-end tied-vocabulary KL upper bound propagating input-embedding row perturbation through
an `n`-layer Lipschitz transport recursion and combining with output-head operator norm error. -/
theorem driftKL {V d : ℕ} (hv : 0 < V) (E F : Rect V d) (x : Fin V)
    (h k : Vec d) (e L b : ℕ → ℝ) (n : ℕ)
    (h0 : e 0 ≤ ‖(EuclideanSpace.equiv (Fin d) ℝ).symm (F x - E x)‖)
    (hl : ∀ i, 0 ≤ L i)
    (hs : ∀ i, e (i + 1) ≤ L i * e i + b i)
    (hk : ‖k - h‖ ≤ e n) :
    let r := transportBudget L b ‖(EuclideanSpace.equiv (Fin d) ℝ).symm (F x - E x)‖ n
    klSoftmax (E.mulVec h.ofLp) (F.mulVec k.ofLp) ≤
      (opNormRect (F - E) * ‖h‖ + opNormRect F * r)^2 / 2 := by
  intro r
  have hb : ‖k - h‖ ≤ r := hk.trans
    (transportBudget_unroll_and_ATG_drift.1 e L b _ hl h0 hs n)
  have he : F.toEuclideanLin k - E.toEuclideanLin h =
      (F - E).toEuclideanLin h + F.toEuclideanLin (k - h) := by
    rw [map_sub, LinearMap.sub_apply, map_sub]
    abel
  have hle := (norm_add_le _ _).trans (add_le_add
    (opNormRect_mulVec_le (F - E) h) ((opNormRect_mulVec_le F (k - h)).trans
      (mul_le_mul_of_nonneg_left hb (opNormRect_nonneg F))))
  rw [← he] at hle
  have hcoord (i : Fin V) : |F.mulVec k.ofLp i - E.mulVec h.ofLp i| ≤
      opNormRect (F - E) * ‖h‖ + opNormRect F * r := by
    have h1 := (PiLp.norm_apply_le (F.toEuclideanLin k - E.toEuclideanLin h) i).trans hle
    simpa only [PiLp.sub_apply, toEuclideanLin_ofLp, Real.norm_eq_abs] using h1
  have hh := logit_oscillation_ce_tv_kl_cert hv (E.mulVec h.ofLp) (F.mulVec k.ofLp)
  refine hh.2.2.2.2.2.1.trans ?_
  have h2 := pow_le_pow_left₀ hh.1 (hh.2.1 hcoord) 2
  linarith

/-- A threshold certificate for fractional knapsack with unit prices. -/
theorem cutoff {n : ℕ} (p a : Fin n → ℝ) (S : Finset (Fin n)) (τ : ℝ)
    (ht : 0 ≤ τ) (hi : ∀ i ∈ S, τ ≤ p i) (ho : ∀ i ∉ S, p i ≤ τ)
    (ha : ∀ i, 0 ≤ a i ∧ a i ≤ 1) (hm : ∑ i, a i ≤ (S.card : ℝ)) :
    ∑ i, p i * a i ≤ ∑ i ∈ S, p i := by
  have h : ∑ i, (p i - τ) * a i ≤ ∑ i ∈ S, (p i - τ) := by
    rw [← sum_add_sum_compl S]
    refine add_le_of_le_of_nonpos (sum_le_sum fun i h =>
      mul_le_of_le_one_right (sub_nonneg.mpr (hi i h)) (ha i).2) ?_
    exact sum_nonpos fun i h => mul_nonpos_of_nonpos_of_nonneg
      (sub_nonpos.mpr (ho i (mem_compl.mp h))) (ha i).1
  simp only [sub_mul, sum_sub_distrib, ← mul_sum, sum_const, nsmul_eq_mul] at h
  linarith [mul_le_mul_of_nonneg_left hm ht]

/-- Global `IsLeast` optimality of threshold-sorted exact head selection `S` minimizing residual
tail error `∑ i ∈ Tᶜ, p i` for a fixed tail basis. -/
theorem fixedHead {n : ℕ} (p : Fin n → ℝ) (S : Finset (Fin n)) (τ : ℝ)
    (ht : 0 ≤ τ) (hi : ∀ i ∈ S, τ ≤ p i) (ho : ∀ i ∉ S, p i ≤ τ) :
    IsLeast {q : ℝ | ∃ T : Finset (Fin n), T.card ≤ S.card ∧ q = ∑ i ∈ Tᶜ, p i}
      (∑ i ∈ Sᶜ, p i) := by
  refine ⟨⟨S, le_rfl, rfl⟩, ?_⟩
  rintro q ⟨T, hT, rfl⟩
  have hm : (∑ i, if i ∈ T then (1 : ℝ) else 0) ≤ (S.card : ℝ) := by
    simpa using (Nat.cast_le (α := ℝ)).mpr hT
  have hc := cutoff p _ S τ ht hi ho (fun i => by split <;> norm_num) hm
  simp only [mul_ite, mul_one, mul_zero, ← sum_filter, filter_mem_eq_inter,
    univ_inter] at hc
  linarith [sum_compl_add_sum T p, sum_compl_add_sum S p]

-- Adapted from the norm expansion in Chord.V67.eckart_young_spectral_lower.
private theorem expandEnergy {m n : ℕ} (A : Rect m n) (x : Vec n) :
    ‖A.toEuclideanLin x‖ ^ 2 = ∑ i : Fin n, svdSingVal A i ^ 2 * inner ℝ (svdRightBasis A i) x ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, (rect_singular_system_exists A).2.2.2.1 x, sum_inner]
  calc ∑ i : Fin n, inner ℝ ((svdSingVal A i * inner ℝ (svdRightBasis A i) x) • svdLeftVec A i)
          (∑ j : Fin n, (svdSingVal A j * inner ℝ (svdRightBasis A j) x) • svdLeftVec A j)
      = ∑ i : Fin n, ∑ j : Fin n,
          (svdSingVal A i * inner ℝ (svdRightBasis A i) x) *
          (svdSingVal A j * inner ℝ (svdRightBasis A j) x) *
          inner ℝ (svdLeftVec A i) (svdLeftVec A j) := by
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [inner_sum]
        exact Finset.sum_congr rfl (fun j _ => by
          rw [inner_smul_left, inner_smul_right, conj_trivial]; ring)
    _ = ∑ i : Fin n, (svdSingVal A i * inner ℝ (svdRightBasis A i) x) ^ 2 *
          inner ℝ (svdLeftVec A i) (svdLeftVec A i) := by
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [Finset.sum_eq_single i]
        · ring
        · intro j _ hji; rw [svdLeftVec_inner A i j]; simp [Ne.symm hji]
        · intro h; exact absurd (Finset.mem_univ _) h
    _ = ∑ i : Fin n, svdSingVal A i ^ 2 * inner ℝ (svdRightBasis A i) x ^ 2 := by
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [svdLeftVec_inner A i i]
        by_cases hs : 0 < svdSingVal A i
        · simp [hs]; ring
        · have h0 : svdSingVal A i = 0 := le_antisymm (not_lt.mp hs) (svdSingVal_nonneg A i)
          simp [h0]

/-- Eckart–Young Frobenius lower bound over arbitrary thresholded top singular-value sets `S`. -/
theorem frobLower {m n : ℕ} (A C : Rect m n) (S : Finset (Fin n))
    (τ : ℝ) (ht : 0 ≤ τ) (hi : ∀ i ∈ S, τ ≤ svdSingVal A i ^ 2)
    (ho : ∀ i ∉ S, svdSingVal A i ^ 2 ≤ τ) (hr : C.rank ≤ S.card) :
    ∑ i ∈ Sᶜ, svdSingVal A i ^ 2 ≤ frobSqRect (A - C) := by
  let T := univ.filter (fun j => 0 < svdSingVal C j)
  let b := svdRightBasis C
  let v := svdRightBasis A
  let p := fun i => svdSingVal A i ^ 2
  let a := fun i => ∑ j ∈ T, inner ℝ (v i) (b j) ^ 2
  have ha (i : Fin n) : 0 ≤ a i ∧ a i ≤ 1 := by
    refine ⟨sum_nonneg fun _ _ => sq_nonneg _, ?_⟩
    apply (sum_le_univ_sum_of_nonneg (s := T)
      (fun j => sq_nonneg (inner ℝ (v i) (b j)))).trans
    exact le_of_eq (by simpa [Real.norm_eq_abs, sq_abs, v.orthonormal.1 i]
      using b.sum_sq_norm_inner_left (v i))
  have hm : ∑ i, a i ≤ (S.card : ℝ) := by
    unfold a
    rw [sum_comm]
    have hT : T.card = C.rank := (rect_singular_system_exists C).2.2.2.2.2.2
    have e (j : Fin n) : ∑ i, inner ℝ (v i) (b j) ^ 2 = 1 := by
      simpa [Real.norm_eq_abs, sq_abs, b.orthonormal.1 j] using v.sum_sq_norm_inner_right (b j)
    simp only [e, sum_const, nsmul_eq_mul, mul_one, hT]
    exact_mod_cast hr
  let f := fun j => ‖A.toEuclideanLin (b j)‖ ^ 2
  have hc : ∑ j ∈ T, f j ≤ ∑ i ∈ S, p i := by
    have e : ∑ j ∈ T, f j = ∑ i, p i * a i := by
      simp only [f, expandEnergy, a, mul_sum, v, p]
      rw [sum_comm]
    rw [e]
    exact cutoff p a S τ ht hi ho ha hm
  have he : ∑ j, f j = ∑ i, p i :=
    (sum_norm_sq_orthonormalBasis_eq_frobSqRect A b).trans (sum_svdSingVal_sq_eq_frobSqRect A).symm
  have hres : ∑ j ∈ Tᶜ, f j ≤ frobSqRect (A - C) := by
    rw [← sum_norm_sq_orthonormalBasis_eq_frobSqRect (A - C) b]
    refine le_trans ?_ (sum_le_univ_sum_of_nonneg (s := Tᶜ) (fun j =>
      sq_nonneg ‖(A - C).toEuclideanLin (b j)‖))
    apply le_of_eq
    refine sum_congr rfl fun j hj => ?_
    have hz : svdSingVal C j = 0 := by
      have h := mem_compl.mp hj
      simp [T] at h
      exact le_antisymm h (svdSingVal_nonneg C j)
    simp [f, b, map_sub, svd_apply_basis C, hz]
  change ∑ i ∈ Sᶜ, p i ≤ _
  linarith [sum_compl_add_sum T f, sum_compl_add_sum S p]

/-- Exact squared Frobenius residual of retaining singular components `S` via `svdTruncateSet`. -/
theorem truncEnergy {m n : ℕ} (A : Rect m n) (S : Finset (Fin n)) :
    frobSqRect (A - svdTruncateSet A S) = ∑ i ∈ Sᶜ, svdSingVal A i ^ 2 := by
  rw [← sum_norm_sq_orthonormalBasis_eq_frobSqRect _ (svdRightBasis A)]
  rw [← sum_add_sum_compl S]
  have e (i : Fin n) : (A - svdTruncateSet A S).toEuclideanLin (svdRightBasis A i) =
      if i ∈ Sᶜ then A.toEuclideanLin (svdRightBasis A i) else 0 := by
    rw [svdTruncateSet_residual_action]
    by_cases h : i ∈ Sᶜ
    · rw [ite_eq_left h, sum_eq_single_of_mem i h, real_inner_self_eq_norm_sq,
        (svdRightBasis A).orthonormal.1 i, one_pow, mul_one, svd_apply_basis]
      intro j _ hji
      simp [(svdRightBasis A).orthonormal.2 hji]
    · rw [ite_eq_right h]
      exact sum_eq_zero fun j hj => by
        have hji : j ≠ i := fun he => h (he ▸ hj)
        simp [(svdRightBasis A).orthonormal.2 hji]
  rw [sum_eq_zero (s := S) (fun i hi => by rw [e]; simp [hi]), zero_add]
  exact sum_congr rfl fun i hi => by rw [e, ite_eq_left hi, svdSingVal_sq]

/-- Two-sided weighted Eckart–Young optimality.
The left whitener `L` can be diagonal with entries `√(w i)`, and the right whitener `R`
satisfies `R * Rᵀ = H`. -/
theorem weightedEY {m n : ℕ} (E : Rect m n) (L Li : Rect m m) (R Ri : Rect n n)
    (hl : L * Li = 1) (hr : Ri * R = 1) (S : Finset (Fin n)) (τ : ℝ) (ht : 0 ≤ τ)
    (hi : ∀ i ∈ S, τ ≤ svdSingVal (L * E * R) i ^ 2)
    (ho : ∀ i ∉ S, svdSingVal (L * E * R) i ^ 2 ≤ τ) :
    let A := L * E * R
    let X := Li * svdTruncateSet A S * Ri
    X.rank ≤ S.card ∧
      frobSqRect (L * (E - X) * R) = ∑ i ∈ Sᶜ, svdSingVal A i ^ 2 ∧
      IsLeast {q : ℝ | ∃ Y : Rect m n, Y.rank ≤ S.card ∧
        q = frobSqRect (L * (E - Y) * R)} (frobSqRect (L * (E - X) * R)) := by
  intro A X
  have hx : X.rank ≤ S.card := (Matrix.rank_mul_le_left _ _).trans
    ((Matrix.rank_mul_le_right _ _).trans (svdTruncateSet_rank_le A S))
  have he : L * (E - X) * R = A - svdTruncateSet A S := by
    unfold X
    rw [Matrix.mul_sub, Matrix.sub_mul, ← Matrix.mul_assoc L, ← Matrix.mul_assoc L,
      hl, Matrix.one_mul, Matrix.mul_assoc _ Ri R, hr, Matrix.mul_one]
  have heq := congrArg frobSqRect he |>.trans (truncEnergy A S)
  refine ⟨hx, heq, ⟨⟨X, hx, rfl⟩, ?_⟩⟩
  rintro _ ⟨Y, hy, rfl⟩
  rw [heq, Matrix.mul_sub, Matrix.sub_mul]
  exact frobLower A (L * Y * R) S τ ht hi ho ((Matrix.rank_mul_le_left _ _).trans
    ((Matrix.rank_mul_le_right _ _).trans hy))

/-- An explicit rank-one separation where left row-scaling `L = diag(1, 3)` (corresponding to
squared row weights `(1, 9)` in `frobSqRect (L * (E - ·))`) reverses the unweighted Euclidean
SVD ranking, with explicit rank-1 witnesses `X.rank = 1 ∧ Y.rank = 1`. -/
theorem separation :
    let E : Rect 2 2 := !![2,0;0,1]
    let X : Rect 2 2 := !![2,0;0,0]
    let Y : Rect 2 2 := !![0,0;0,1]
    let L : Rect 2 2 := !![1,0;0,3]
    X = (!![2;0] : Rect 2 1) * (!![1,0] : Rect 1 2) ∧
    Y = (!![0;1] : Rect 2 1) * (!![0,1] : Rect 1 2) ∧
    X.rank = 1 ∧ Y.rank = 1 ∧
    frobSqRect (E - X) < frobSqRect (E - Y) ∧
    frobSqRect (L * (E - Y)) < frobSqRect (L * (E - X)) := by
  intro E X Y L
  have hX : X = (!![2;0] : Rect 2 1) * (!![1,0] : Rect 1 2) := by
    ext i j
    fin_cases i <;> fin_cases j <;> norm_num [X, Matrix.mul_apply]
  have hY : Y = (!![0;1] : Rect 2 1) * (!![0,1] : Rect 1 2) := by
    ext i j
    fin_cases i <;> fin_cases j <;> norm_num [Y, Matrix.mul_apply]
  have hX_le : X.rank ≤ 1 := by
    rw [hX]
    exact (Matrix.rank_mul_le_left _ _).trans (by
      simpa using (Matrix.rank_le_width (!![2;0] : Rect 2 1)))
  have hY_le : Y.rank ≤ 1 := by
    rw [hY]
    exact (Matrix.rank_mul_le_left _ _).trans (by
      simpa using (Matrix.rank_le_width (!![0;1] : Rect 2 1)))
  have hX_pos : 0 < X.rank := by
    by_contra h0
    have hr0 : X.rank = 0 := by omega
    rw [Matrix.rank, Submodule.finrank_eq_zero] at hr0
    have hm : X.mulVecLin ![1, 0] ∈ LinearMap.range X.mulVecLin := ⟨![1, 0], rfl⟩
    rw [hr0, Submodule.mem_bot] at hm
    have := congrFun hm 0
    norm_num [X, Matrix.mulVec, dotProduct, Fin.sum_univ_two] at this
  have hY_pos : 0 < Y.rank := by
    by_contra h0
    have hr0 : Y.rank = 0 := by omega
    rw [Matrix.rank, Submodule.finrank_eq_zero] at hr0
    have hm : Y.mulVecLin ![0, 1] ∈ LinearMap.range Y.mulVecLin := ⟨![0, 1], rfl⟩
    rw [hr0, Submodule.mem_bot] at hm
    have := congrFun hm 1
    norm_num [Y, Matrix.mulVec, dotProduct, Fin.sum_univ_two] at this
  refine ⟨hX, hY, by omega, by omega, ?_, ?_⟩
  · norm_num [frobSqRect, frobInner, Fin.sum_univ_two, E, X, Y]
  · norm_num [frobSqRect, frobInner, Fin.sum_univ_two, E, X, Y, L, Matrix.mul_apply]

section Allocation
variable {C : ℕ → Type} (m : (i : ℕ) → C i → ℕ) (D : (i : ℕ) → C i → ℝ)

/-- Total discrete parameter budget spent across the first `k` heterogeneous component choices. -/
def spend (a : (i : ℕ) → C i) (k : ℕ) := ∑ i ∈ range k, m i (a i)

/-- Total additive compression distortion across the first `k` heterogeneous component choices. -/
def loss (a : (i : ℕ) → C i) (k : ℕ) := ∑ i ∈ range k, D i (a i)

/-- Set of distortions attainable by `N` heterogeneous component choices within total budget `B`. -/
def attainable (N B : ℕ) : Set ℝ :=
  {z | ∃ a : (i : ℕ) → C i, spend m a N ≤ B ∧ z = loss D a N}

/-- Potential certificate on all feasible prefixes. Unreachable states may use any potential
satisfying the inequalities. Pad `C i` with `Unit` after `N`. -/
theorem jointBellman (N B : ℕ) (P : ℕ → ℕ → ℝ) (a : (i : ℕ) → C i)
    (ha : spend m a N ≤ B)
    (hbell : ∀ i < N, ∀ b (j : C i), b + m i j ≤ B →
      P (i + 1) (b + m i j) ≤ P i b + D i j)
    (htight : ∀ i < N, P (i + 1) (spend m a (i + 1)) =
      P i (spend m a i) + D i (a i))
    (hend : ∀ b ≤ B, P N (spend m a N) ≤ P N b) :
    IsLeast (attainable m D N B) (loss D a N) := by
  refine ⟨⟨a, ha, rfl⟩, ?_⟩
  rintro _ ⟨x, hx, rfl⟩
  have h1 : loss D a N = P N (spend m a N) - P 0 0 := by
    have h := sum_range_sub (fun i => P i (spend m a i)) N
    have hz : spend m a 0 = 0 := by simp [spend]
    rw [hz] at h
    refine Eq.trans ?_ h
    exact sum_congr rfl fun i hi => by rw [htight i (mem_range.mp hi)]; ring
  have h2 : P N (spend m x N) - P 0 0 ≤ loss D x N := by
    have h := sum_range_sub (fun i => P i (spend m x i)) N
    have hz : spend m x 0 = 0 := by simp [spend]
    rw [hz] at h
    rw [← h]
    refine sum_le_sum fun i hi => ?_
    have hil := mem_range.mp hi
    have hi' : spend m x (i + 1) ≤ B :=
      le_trans (sum_le_sum_of_subset (range_mono (Nat.succ_le_of_lt hil))) hx
    rw [show spend m x (i + 1) = spend m x i + m i (x i) from
      sum_range_succ (fun j => m j (x j)) i] at hi' ⊢
    exact sub_le_iff_le_add'.mpr (hbell i hil _ _ hi')
  rw [h1]
  exact (sub_le_sub (hend _ hx) le_rfl).trans h2

/-- Quantitative tolerance-aware sibling of `jointBellman` for finite-precision (e.g. Float64)
Bellman verification: if transition inequalities hold up to slack `ε_bell`, selected-path
tightness holds up to slack `ε_tight`, and terminal selection holds up to slack `ε_end`, then
every feasible policy `x` satisfies `loss D a N ≤ loss D x N + N * (ε_bell + ε_tight) + ε_end`. -/
theorem jointBellmanApprox (N B : ℕ) (P : ℕ → ℕ → ℝ) (a : (i : ℕ) → C i)
    (ε_bell ε_tight ε_end : ℝ)
    (ha : spend m a N ≤ B)
    (hbell : ∀ i < N, ∀ b (j : C i), b + m i j ≤ B →
      P (i + 1) (b + m i j) ≤ P i b + D i j + ε_bell)
    (htight : ∀ i < N, P i (spend m a i) + D i (a i) - ε_tight ≤
      P (i + 1) (spend m a (i + 1)))
    (hend : ∀ b ≤ B, P N (spend m a N) ≤ P N b + ε_end) :
    spend m a N ≤ B ∧
      ∀ x : (i : ℕ) → C i, spend m x N ≤ B →
        loss D a N ≤ loss D x N + (N : ℝ) * (ε_bell + ε_tight) + ε_end := by
  refine ⟨ha, fun x hx => ?_⟩
  have h1 : loss D a N ≤ P N (spend m a N) - P 0 0 + (N : ℝ) * ε_tight := by
    have h := sum_range_sub (fun i => P i (spend m a i)) N
    have hz : spend m a 0 = 0 := by simp [spend]
    rw [hz] at h
    have hs : loss D a N ≤ ∑ i ∈ range N, (P (i + 1) (spend m a (i + 1)) - P i (spend m a i) + ε_tight) :=
      sum_le_sum fun i hi => by linarith [htight i (mem_range.mp hi)]
    rw [sum_add_distrib, h, sum_const, card_range, nsmul_eq_mul] at hs
    exact hs
  have h2 : P N (spend m x N) - P 0 0 ≤ loss D x N + (N : ℝ) * ε_bell := by
    have h := sum_range_sub (fun i => P i (spend m x i)) N
    have hz : spend m x 0 = 0 := by simp [spend]
    rw [hz] at h
    rw [← h]
    have hs : ∑ i ∈ range N, (P (i + 1) (spend m x (i + 1)) - P i (spend m x i)) ≤
        ∑ i ∈ range N, (D i (x i) + ε_bell) := by
      refine sum_le_sum fun i hi => ?_
      have hil := mem_range.mp hi
      have hi' : spend m x (i + 1) ≤ B :=
        le_trans (sum_le_sum_of_subset (range_mono (Nat.succ_le_of_lt hil))) hx
      rw [show spend m x (i + 1) = spend m x i + m i (x i) from
        sum_range_succ (fun j => m j (x j)) i] at hi' ⊢
      linarith [hbell i hil _ _ hi']
    rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul] at hs
    exact hs
  have h3 := hend (spend m x N) hx
  linarith

/-- Monotonicity of the optimal Pareto frontier: relaxing budget `B ≤ B'` cannot increase optimal
distortion. -/
theorem frontier {N B B' : ℕ} {x y : ℝ} (h : B ≤ B')
    (hx : IsLeast (attainable m D N B) x)
    (hy : IsLeast (attainable m D N B') y) : y ≤ x := by
  obtain ⟨a, ha, he⟩ := hx.1
  exact hy.2 ⟨a, ha.trans h, he⟩

/-- Monotonicity of Lagrangian minimizers: a strictly higher parameter price `p < q` selects a
weakly smaller parameter spend. -/
theorem price {N : ℕ} {p q : ℝ} (hpq : p < q) (a b : (i : ℕ) → C i)
    (hp : loss D a N + p * spend m a N ≤ loss D b N + p * spend m b N)
    (hq : loss D b N + q * spend m b N ≤ loss D a N + q * spend m a N) :
    spend m b N ≤ spend m a N := by
  by_contra! h
  have h' : (spend m a N : ℝ) < spend m b N := by exact_mod_cast h
  nlinarith [mul_pos (sub_pos.mpr hpq) (sub_pos.mpr h')]
end Allocation

/-- Total parameters of a tied Head–Tail vocabulary with hidden width `d`, `h` exact head rows,
`t` tail rows, and shared tail rank `r`: `h * d + t * r + d * r` (under the normalized convention
`t = 0 → r = 0` so an empty tail incurs zero factor-basis storage `d * 0 = 0`). -/
def storage (d h t r : ℕ) := h * d + t * r + d * r

/-- Exact Head–Tail parameter crossover iff `(t + d) * r < t * d`, together with exact forward
FLOPs (`2np`), forward+backward FLOPs (`6np`), and bias-excluded single-pass BF16 weight-read byte
accounting (`2p`, not a full runtime HBM traffic ledger including activations, caches, or biases). -/
theorem counts (d h t r n : ℕ) :
    let p := storage d h t r
    let q := (h + t) * d
    (p < q ↔ (t + d) * r < t * d) ∧
    2 * n * p = 2*n*h*d + 2*n*t*r + 2*n*d*r ∧
    6 * n * p = 6*n*h*d + 6*n*t*r + 6*n*d*r ∧
    2 * p = 2*h*d + 2*t*r + 2*d*r ∧
    (p < q → 0 < n → 2*n*p < 2*n*q ∧ 6*n*p < 6*n*q ∧ 2*p < 2*q) := by
  intro p q
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [p, q, storage, add_mul, add_assoc, Nat.add_lt_add_iff_left]
  · unfold p storage
    ring
  · unfold p storage
    ring
  · unfold p storage
    ring
  · intro hlt hn
    exact ⟨Nat.mul_lt_mul_of_pos_left hlt (by positivity),
      Nat.mul_lt_mul_of_pos_left hlt (by positivity),
      Nat.mul_lt_mul_of_pos_left hlt (by decide)⟩

/-- Global head choice, conditional on a certificate (`hbest`) comparing refitted tails.
For each head `T`, `weightedEY` supplies the tail optimum at the chosen rank. Note that greedy
residual sorting (`fixedHead`) followed by a single tail refit improves monotonically over the
fixed basis, but does not by itself certify `hbest` globally across all refitted heads. -/
theorem jointHead {n : ℕ} {Y : Type} (S : Finset (Fin n))
    (D : Finset (Fin n) → Y → ℝ) (valid : Finset (Fin n) → Y → Prop)
    (f : Finset (Fin n) → ℝ)
    (htail : ∀ T : Finset (Fin n), T.card = S.card → IsLeast {z : ℝ | ∃ y, valid T y ∧ z = D T y} (f T))
    (hbest : ∀ T : Finset (Fin n), T.card = S.card → f S ≤ f T) :
    IsLeast {z : ℝ | ∃ T : Finset (Fin n), T.card = S.card ∧
      ∃ y, valid T y ∧ z = D T y} (f S) := by
  refine ⟨⟨S, rfl, (htail S rfl).1⟩, ?_⟩
  rintro z ⟨T, hT, hz⟩
  exact (hbest T hT).trans ((htail T hT).2 hz)

/-- Exact kernel-checked `Qwen/Qwen3.5-0.8B` real-catalog flagship `20.008%` total compression
witness (`V = 248,320, d = 1,024`, full mixers + norms `189,778,752 + 44,043,264 + 50,176 =
233,872,192`, `9 × 3,328 + 15 × 3,456` FFN widths -> `core = 485,137,216`, tied Head–Tail
`V_head = 32,768, r = 384` -> `p = 116,719,616`, total `601,856,832`, removed `150,536,192`,
bias-excluded BF16 weight reads `2 * p = 233,439,232 < 250,000,000`). -/
theorem flagship :
    let orig := 248320 * 1024 + 24 * 3 * 1024 * 3584 + 189778752 + 44043264 + 50176
    let core := (189778752 + 44043264 + 50176) + 3 * 1024 * (9 * 3328 + 15 * 3456)
    let p := storage 1024 32768 (248320 - 32768) 384
    orig = 752393024 ∧ p = 116719616 ∧ 2 * p = 233439232 ∧ 2 * p < 250000000 ∧
    core = 485137216 ∧ core + p = 601856832 ∧ orig - (core + p) = 150536192 ∧
    5 * (core + p) ≤ 4 * orig ∧
    200075 * orig ≤ 1000000 * (orig - (core + p)) ∧
    1000000 * (orig - (core + p)) < 200085 * orig := by
  decide

end
end Chord.V73.Vocab
