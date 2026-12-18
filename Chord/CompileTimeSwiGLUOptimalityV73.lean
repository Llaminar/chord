-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.ZeroBackpropAlignmentV70

/-!
# Chord v7.3 — Compile-Time SwiGLU Optimality, Adaptive Drift Feedback & Fisher Geometry

This module formalizes the exact-real mathematical contracts underlying Chord v7.3's
zero-backpropagation compile-time SwiGLU optimality upgrades (`trustLevel = 0`, zero
unproved placeholders, standard logical foundations only):

1. **§1 Upgrade 1 — Group OBS, Unified Hybrid SwiGLU Cert & Nonuniform Width Allocation:**
   - Exact group Optimal Brain Surgeon (OBS) feasibility `C u = b`, quadratic gap identity
     `vᵀ H v = bᵀ B b + (v - u)ᵀ H (v - u)` for every feasible `C v = b`, global optimality
     under nonnegative quadratic form `H` (which for invertible symmetric `H` already forces
     `H.PosDef`), and strict uniqueness under `H.PosDef` (`obs_group_gap`).
   - Unified hybrid SwiGLU neuron-partition error certificate composing arbitrary finite
     mixtures of neuron merges, zero-amplitude deletions, and retained-singleton refits over
     `‖x‖₂ ≤ R`, with explicit deletion and retained-singleton corollaries where the gate
     mismatch term vanishes identically (`hybrid_cert`).
   - Exact Lagrangian width-allocation optimality across equal-budget allocations
     (`width_price`) and exact finite-stage discrete Bellman dynamic programming `IsLeast`
     global optimality over feasible paths for arbitrary (including nonconvex) discrete
     width-distortion tables (`width_bellman`).
2. **§2 Upgrade 2 — Ridge Feedback Drop, Adaptive Drift Decomposition & Fisher Geometry:**
   - Exact proximal ridge residual-energy drop identity
     `‖R‖_F² - ‖R - X Dᵀ‖_F² = ‖X Dᵀ‖_F² + 2 μ ‖D‖_F²`, monotone (and strict for `D ≠ 0`)
     decrease, and sharp `1 / (4 μ)` displacement bound for both FFN and `paged_secant`
     feedback solves (`feedback_drop`).
   - Exact adaptive drift splitting `E + R - X Dᵀ = (1 - η) E + (R + η E - X Dᵀ)`, single-layer
     bounded-splitting / ridge-reduction inequality
     `‖E + R - X Dᵀ‖_F ≤ |1 - η| ‖E‖_F + √(‖R + η E‖_F² - δ)`, AND direct multi-layer
     composition into `Chord.V70.transportBudget_unroll_and_ATG_drift` allowing nonuniform
     per-layer widths `dIn : ℕ → ℕ` (`drift_decomp`).
   - Complete Fisher weighting characterization (`weightedProxRidgeObj`):
     - `fisher_matched`: exact weighted square-completion identity and global optimality of
       the unweighted proximal ridge solution `W_star` under any matched output-weighted
       objective `‖(X Wᵀ - Y) Bᵀ‖_F² + μ ‖B (W - W0)‖_F²` (`μ > 0`).
     - `fisher_argmin_iff`: exact minimizer characterization
       `weightedProxRidgeObj ... W = weightedProxRidgeObj ... W_star ↔ B W = B W_star`,
       specializing to strict uniqueness `W = W_star` when `B.mulVec` is injective.
     - `fisher_mismatch`: explicit concrete scalar separation (`2 / 3` vs `1 / 2`) when
       output loss is weighted while proximal regularization stays Euclidean.
     - `fisher_token_witness`: explicit concrete token-weighting separation (`3 / 4` vs
       `1 / 2`) under identical features with distinct scalar token weights `(1, 3)`.
     - `fisher_path`: along the teacher-to-student logit segment `t ↦ klSoftmax zT (zT + t • δ)`
       (`0 < V`), vanishing first derivative and value at `t = 0`, exact second derivative
       equal to softmax variance `Var_{p(zT + t δ)}(δ) ≥ 0` (the teacher Fisher quadratic
       form at `t = 0`), global convexity on `ℝ`, and nonnegativity.
3. **§3 Upgrade 3 — Gate Taylor Remainder (Abstract + Exact Global `SiLU`) & Damped LM Step:**
   - Abstract scalar gate-up linearization remainder bound
     `|φ(g + δg)(u + δu) - φ(g) u - φ(g) δu - φ' u δg| ≤ M δg² |u| + L |δg| |δu|`
     (`gate_remainder`).
   - Exact global second derivative of `siluAct`: `siluSecondDeriv`, proof of
     `HasDerivAt siluDeriv (siluSecondDeriv x) x` and sharp global bound
     `|siluSecondDeriv x| ≤ 1 / 2` attained at `x = 0` (`siluSecondDeriv_abs_le_half`),
     global quadratic Taylor remainder `≤ (1 / 4) δg²` (`silu_taylor_quad_bound`), exact
     per-neuron SwiGLU gate-up remainder `≤ (1 / 4) |u| δg² + (11 / 10) |δg| |δu|`
     (`silu_gate_remainder`), and finite neuron-sum lifting (`silu_gate_remainder_sum`).
   - Damped Levenberg–Marquardt strict actual nonlinear descent certificate (`damped_step`):
     for a linearized proximal solution `D` with `δ = ‖J Dᵀ‖_F² + 2 μ ‖D‖_F² > 0` (`μ > 0`),
     any nonlinear candidate with `L_actual ≤ L_lin + ρ δ` (`ρ < 1`) satisfies
     `L_actual ≤ L_old - (1 - ρ) δ < L_old`.
-/

namespace Chord.V73

open Finset Chord.V67 Chord.V70 Chord.V70.ZeroBackprop

noncomputable section

/-! ## 0. Elementary Matrix, Frobenius & Calculus Helpers -/

private theorem frobSqRect_neg {m n : ℕ} (A : Rect m n) :
    frobSqRect (-A) = frobSqRect A := by
  unfold frobSqRect frobInner
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  simp

private theorem frobSqRect_add_le_sqrt {m n : ℕ} (A B : Rect m n) :
    Real.sqrt (frobSqRect (A + B)) ≤ Real.sqrt (frobSqRect A) + Real.sqrt (frobSqRect B) := by
  have hA : 0 ≤ frobSqRect A := frobSqRect_nonneg A
  have hB : 0 ≤ frobSqRect B := frobSqRect_nonneg B
  have hcs : frobInner A B ≤ Real.sqrt (frobSqRect A) * Real.sqrt (frobSqRect B) := by
    have hsq : frobInner A B ^ 2 ≤ frobSqRect A * frobSqRect B := by
      simp only [frobSqRect, frobInner]
      have hflatA : ∑ i : Fin m, ∑ j : Fin n, A i j * A i j =
          ∑ p : Fin m × Fin n, A p.1 p.2 ^ 2 := by
        rw [Fintype.sum_prod_type]
        exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
      have hflatB : ∑ i : Fin m, ∑ j : Fin n, B i j * B i j =
          ∑ p : Fin m × Fin n, B p.1 p.2 ^ 2 := by
        rw [Fintype.sum_prod_type]
        exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
      have hflatAB : ∑ i : Fin m, ∑ j : Fin n, A i j * B i j =
          ∑ p : Fin m × Fin n, A p.1 p.2 * B p.1 p.2 := by
        rw [Fintype.sum_prod_type]
      rw [hflatA, hflatB, hflatAB]
      exact Finset.sum_mul_sq_le_sq_mul_sq univ (fun p : Fin m × Fin n => A p.1 p.2)
        (fun p : Fin m × Fin n => B p.1 p.2)
    have hrhs : (Real.sqrt (frobSqRect A) * Real.sqrt (frobSqRect B)) ^ 2 =
        frobSqRect A * frobSqRect B := by
      rw [mul_pow, Real.sq_sqrt hA, Real.sq_sqrt hB]
    have hnn_rhs : 0 ≤ Real.sqrt (frobSqRect A) * Real.sqrt (frobSqRect B) :=
      mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    nlinarith [sq_nonneg (frobInner A B - Real.sqrt (frobSqRect A) * Real.sqrt (frobSqRect B))]
  have hexp : frobSqRect (A + B) = frobSqRect A + 2 * frobInner A B + frobSqRect B := by
    unfold frobSqRect
    rw [frobInner_add_left, frobInner_symm A (A + B), frobInner_add_left,
      frobInner_symm B (A + B), frobInner_add_left, frobInner_symm B A]
    ring
  have hsq_le : frobSqRect (A + B) ≤ (Real.sqrt (frobSqRect A) + Real.sqrt (frobSqRect B)) ^ 2 := by
    have h1 : (Real.sqrt (frobSqRect A) + Real.sqrt (frobSqRect B)) ^ 2 =
        frobSqRect A + 2 * (Real.sqrt (frobSqRect A) * Real.sqrt (frobSqRect B)) + frobSqRect B := by
      rw [add_sq, Real.sq_sqrt hA, Real.sq_sqrt hB]
      ring
    linarith
  exact (Real.sqrt_le_iff).mpr ⟨add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _), hsq_le⟩

private theorem frobSqRect_eq_zero_iff_v73 {m n : ℕ} (A : Rect m n) :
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

private theorem dotProduct_transpose_mulVec {m p : ℕ} (C : Rect p m)
    (y : Fin p → ℝ) (x : Fin m → ℝ) :
    dotProduct (C.transpose.mulVec y) x = dotProduct y (C.mulVec x) := by
  simp only [dotProduct, Matrix.mulVec, Matrix.transpose_apply, sum_mul, mul_sum]
  rw [Finset.sum_comm]
  exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring

private theorem dotProduct_mulVec_symm {n : ℕ} {A : Rect n n} (hA : A.IsSymm)
    (u v : Fin n → ℝ) :
    dotProduct u (A.mulVec v) = dotProduct (A.mulVec u) v := by
  simp only [dotProduct, Matrix.mulVec, mul_sum, sum_mul]
  rw [Finset.sum_comm]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  have hij : A j i = A i j := by
    have h := congrFun (congrFun hA i) j
    simpa [Matrix.transpose_apply] using h
  rw [hij]
  ring

private theorem quad_taylor_upper_nonneg {f f' f'' : ℝ → ℝ} {M : ℝ}
    (hf : ∀ t, HasDerivAt f (f' t) t) (hf' : ∀ t, HasDerivAt f' (f'' t) t)
    (hM : ∀ t, f'' t ≤ M) (g : ℝ) {h : ℝ} (hh : 0 ≤ h) :
    f (g + h) - f g - f' g * h ≤ (M / 2) * h ^ 2 := by
  have hfirst : ∀ t : ℝ, 0 ≤ t → f' (g + t) - f' g - M * t ≤ 0 := by
    intro t ht
    rcases eq_or_lt_of_le ht with rfl | hpos
    · simp
    · let p : ℝ → ℝ := fun s => f' (g + s) - f' g - M * s
      have hp : ∀ s, HasDerivAt p (f'' (g + s) - M) s := by
        intro s
        have hadd : HasDerivAt (fun x : ℝ => g + x) 1 s :=
          (hasDerivAt_id s).const_add g
        have hcomp : HasDerivAt (fun x : ℝ => f' (g + x)) (f'' (g + s) * 1) s :=
          (hf' (g + s)).comp s hadd
        have hlin : HasDerivAt (fun x : ℝ => M * x) (M * 1) s :=
          (hasDerivAt_id s).const_mul M
        have hcomb := (hcomp.sub_const (f' g)).sub hlin
        have hval : f'' (g + s) * 1 - M * 1 = f'' (g + s) - M := by ring
        rwa [hval] at hcomb
      obtain ⟨c, _, hc⟩ := exists_hasDerivAt_eq_slope p (fun s => f'' (g + s) - M) hpos
        (fun s _ => (hp s).continuousAt.continuousWithinAt) (fun s _ => hp s)
      have hp0 : p 0 = 0 := by simp [p]
      have hle : (p t - p 0) / (t - 0) ≤ 0 := by
        rw [← hc]
        linarith [hM (g + c)]
      rw [hp0, sub_zero, sub_zero] at hle
      have hdiv := (div_le_iff₀ hpos).mp hle
      simpa [p] using hdiv
  rcases eq_or_lt_of_le hh with rfl | hpos
  · simp
  · let q : ℝ → ℝ := fun s => f (g + s) - f g - f' g * s - (M / 2) * s ^ 2
    have hq : ∀ s, HasDerivAt q (f' (g + s) - f' g - M * s) s := by
      intro s
      have hadd : HasDerivAt (fun x : ℝ => g + x) 1 s :=
        (hasDerivAt_id s).const_add g
      have hcomp : HasDerivAt (fun x : ℝ => f (g + x)) (f' (g + s) * 1) s :=
        (hf (g + s)).comp s hadd
      have hlin : HasDerivAt (fun x : ℝ => f' g * x) (f' g * 1) s :=
        (hasDerivAt_id s).const_mul (f' g)
      have hsq : HasDerivAt (fun x : ℝ => (M / 2) * x ^ 2) ((M / 2) * (2 * s ^ 1)) s := by
        simpa using ((hasDerivAt_pow 2 s).const_mul (M / 2))
      have hcomb := ((hcomp.sub_const (f g)).sub hlin).sub hsq
      have hval : f' (g + s) * 1 - f' g * 1 - M / 2 * (2 * s ^ 1) =
          f' (g + s) - f' g - M * s := by ring
      rwa [hval] at hcomb
    obtain ⟨c, hcI, hc⟩ := exists_hasDerivAt_eq_slope q (fun s => f' (g + s) - f' g - M * s) hpos
      (fun s _ => (hq s).continuousAt.continuousWithinAt) (fun s _ => hq s)
    have hq0 : q 0 = 0 := by simp [q]
    have hle : (q h - q 0) / (h - 0) ≤ 0 := by
      rw [← hc]
      exact hfirst c hcI.1.le
    rw [hq0, sub_zero, sub_zero] at hle
    have hdiv := (div_le_iff₀ hpos).mp hle
    dsimp only [q] at hdiv
    linarith

private theorem quad_taylor_abs {f f' f'' : ℝ → ℝ} {M : ℝ}
    (hf : ∀ t, HasDerivAt f (f' t) t) (hf' : ∀ t, HasDerivAt f' (f'' t) t)
    (hM : ∀ t, |f'' t| ≤ M) (g h : ℝ) :
    |f (g + h) - f g - f' g * h| ≤ (M / 2) * h ^ 2 := by
  have hup_pos : ∀ t, f'' t ≤ M := fun t => (abs_le.mp (hM t)).2
  have hlo_pos : ∀ t, -f'' t ≤ M := fun t => by linarith [(abs_le.mp (hM t)).1]
  have hf_neg : ∀ t, HasDerivAt (fun x => -f x) (-f' t) t := fun t => (hf t).neg
  have hf'_neg : ∀ t, HasDerivAt (fun x => -f' x) (-f'' t) t := fun t => (hf' t).neg
  rcases le_or_gt 0 h with hh | hneg
  · have h1 := quad_taylor_upper_nonneg hf hf' hup_pos g hh
    have h2 := quad_taylor_upper_nonneg hf_neg hf'_neg hlo_pos g hh
    exact abs_le.mpr ⟨by linarith, h1⟩
  · let r : ℝ → ℝ := fun x => f (-x)
    let r' : ℝ → ℝ := fun x => -f' (-x)
    let r'' : ℝ → ℝ := fun x => f'' (-x)
    have hr : ∀ t, HasDerivAt r (r' t) t := fun t => by
      have hc := (hf (-t)).comp t (hasDerivAt_id t).neg
      have hv : f' (-t) * (-1) = r' t := by dsimp only [r']; ring
      rwa [hv] at hc
    have hr' : ∀ t, HasDerivAt r' (r'' t) t := fun t => by
      have hc := ((hf' (-t)).comp t (hasDerivAt_id t).neg).neg
      have hv : -(f'' (-t) * (-1)) = r'' t := by dsimp only [r'']; ring
      rwa [hv] at hc
    have hr_neg : ∀ t, HasDerivAt (fun x => -r x) (-r' t) t := fun t => (hr t).neg
    have hr'_neg : ∀ t, HasDerivAt (fun x => -r' x) (-r'' t) t := fun t => (hr' t).neg
    have hh' : 0 ≤ -h := by linarith
    have h1 := quad_taylor_upper_nonneg hr hr' (fun t => hup_pos (-t)) (-g) hh'
    have h2 := quad_taylor_upper_nonneg hr_neg hr'_neg (fun t => hlo_pos (-t)) (-g) hh'
    have heq1 : -g + -h = -(g + h) := by ring
    dsimp only [r, r'] at h1 h2
    rw [heq1, neg_neg, neg_neg] at h1 h2
    exact abs_le.mpr ⟨by linarith, by linarith⟩

/-! ## 1. Upgrade 1 — Group OBS, Unified Hybrid SwiGLU Cert & Nonuniform Width Allocation -/

/-- **Exact Group OBS Quadratic Gap & Optimality (`obs_group_gap`):**
For a symmetric matrix `H : Rect m m` with inverse `K` (`H * K = 1`, which over finite
square matrices is automatically a two-sided inverse), constraint matrix `C : Rect p m`,
and inverse Schur complement `B : Rect p p` (`(C * K * Cᵀ) * B = 1`), let
`u = (K * Cᵀ * B).mulVec b`. Then:
1. Feasibility: `C.mulVec u = b`.
2. Exact quadratic gap identity for every feasible `v` (`C.mulVec v = b`):
   `vᵀ H v = bᵀ B b + (v - u)ᵀ H (v - u)`.
3. Global optimality when `H` has nonnegative quadratic form (note that because `H` is
   symmetric and invertible via `H * K = 1`, nonnegative quadratic form already forces `H` to
   be positive-definite — singular PSD matrices are excluded, matching §12):
   `bᵀ B b ≤ vᵀ H v` for every feasible `v`.
4. Strict uniqueness when `H.PosDef`: `vᵀ H v = bᵀ B b → v = u` for every feasible `v`. -/
theorem obs_group_gap {m p : ℕ}
    (H K : Rect m m) (C : Rect p m) (B : Rect p p) (b : Fin p → ℝ)
    (hHsym : H.IsSymm) (hHK : H * K = 1)
    (hB_right : (C * K * C.transpose) * B = 1) :
    let u : Fin m → ℝ := (K * C.transpose * B).mulVec b
    C.mulVec u = b ∧
    (∀ v : Fin m → ℝ, C.mulVec v = b →
      dotProduct v (H.mulVec v) =
        dotProduct b (B.mulVec b) + dotProduct (v - u) (H.mulVec (v - u))) ∧
    ((∀ w : Fin m → ℝ, 0 ≤ dotProduct w (H.mulVec w)) →
      ∀ v : Fin m → ℝ, C.mulVec v = b →
        dotProduct b (B.mulVec b) ≤ dotProduct v (H.mulVec v)) ∧
    (H.PosDef →
      ∀ v : Fin m → ℝ, C.mulVec v = b →
        dotProduct v (H.mulVec v) = dotProduct b (B.mulVec b) → v = u) := by
  intro u
  have hfeas : C.mulVec u = b := by
    unfold u
    rw [Matrix.mulVec_mulVec, ← Matrix.mul_assoc, ← Matrix.mul_assoc, hB_right, Matrix.one_mulVec]
  have hHu : H.mulVec u = (C.transpose * B).mulVec b := by
    unfold u
    rw [Matrix.mulVec_mulVec, ← Matrix.mul_assoc, ← Matrix.mul_assoc, hHK, Matrix.one_mul]
  have huHu : dotProduct u (H.mulVec u) = dotProduct b (B.mulVec b) := by
    rw [dotProduct_mulVec_symm hHsym, hHu, ← Matrix.mulVec_mulVec,
      dotProduct_transpose_mulVec, hfeas, dotProduct_comm]
  have hgap : ∀ v : Fin m → ℝ, C.mulVec v = b →
      dotProduct v (H.mulVec v) =
        dotProduct b (B.mulVec b) + dotProduct (v - u) (H.mulVec (v - u)) := by
    intro v hv
    let d : Fin m → ℝ := v - u
    have hv_eq : v = u + d := by unfold d; ext i; simp
    have hCd : C.mulVec d = 0 := by
      unfold d
      rw [Matrix.mulVec_sub, hv, hfeas, sub_self]
    have hcross : dotProduct (H.mulVec u) d = 0 := by
      rw [hHu, ← Matrix.mulVec_mulVec, dotProduct_transpose_mulVec, hCd, dotProduct_zero]
    have hcross2 : dotProduct d (H.mulVec u) = 0 := by
      rw [dotProduct_comm, hcross]
    have hcross3 : dotProduct u (H.mulVec d) = 0 := by
      rw [dotProduct_mulVec_symm hHsym, hcross]
    calc
      dotProduct v (H.mulVec v)
          = dotProduct (u + d) (H.mulVec (u + d)) := by rw [hv_eq]
      _ = dotProduct u (H.mulVec u) + dotProduct u (H.mulVec d) +
            dotProduct d (H.mulVec u) + dotProduct d (H.mulVec d) := by
            rw [Matrix.mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add]
            ring
      _ = dotProduct b (B.mulVec b) + dotProduct d (H.mulVec d) := by
            rw [huHu, hcross2, hcross3]
            ring
  have hopt : (∀ w : Fin m → ℝ, 0 ≤ dotProduct w (H.mulVec w)) →
      ∀ v : Fin m → ℝ, C.mulVec v = b →
        dotProduct b (B.mulVec b) ≤ dotProduct v (H.mulVec v) := by
    intro hnn v hv
    rw [hgap v hv]
    linarith [hnn (v - u)]
  have huniq : H.PosDef →
      ∀ v : Fin m → ℝ, C.mulVec v = b →
        dotProduct v (H.mulVec v) = dotProduct b (B.mulVec b) → v = u := by
    intro hpd v hv heq
    have h0 : dotProduct (v - u) (H.mulVec (v - u)) = 0 := by
      have hg := hgap v hv
      linarith
    by_contra hne
    have hsub_ne : v - u ≠ 0 := sub_ne_zero.mpr hne
    have hpos := (Matrix.posDef_iff_dotProduct_mulVec.mp hpd).2 hsub_ne
    simp only [star_trivial] at hpos
    linarith
  exact ⟨hfeas, hgap, hopt, huniq⟩

/-- **Unified Hybrid SwiGLU Partition Error Certificate (`hybrid_cert`):**
Composes `Chord.V70.swiglu_cluster_merge_error` over any finite collection (in particular,
any partition) `J` of neuron clusters `C j` with original amplitudes `A i`, gates `g i`,
and deployed replacements `(gbar j, Ahat j)` under `‖x‖₂ ≤ R` (`0 ≤ R`):
1. General hybrid bound covering arbitrary mixtures of merges, zero-amplitude deletions,
   and retained-singleton refits:
   `‖∑_{j ∈ J} e_j(x)‖₂ ≤ R² ∑_{j ∈ J} ((11/10) ∑_{i ∈ C j} ‖A_i‖_op ‖g_i - gbar_j‖₂ + ‖(∑_{i ∈ C j} A_i) - Ahat_j‖_op ‖gbar_j‖₂)`.
2. Exact deletion specialization (`C = {i}`, `gbar = g i`, `Ahat = 0`): the gate-mismatch
   term vanishes identically, leaving `R² ‖A_i‖_op ‖g_i‖₂`.
3. Exact retained-singleton refit specialization (`C = {i}`, `gbar = g i`, `Ahat = A_new`):
   the gate-mismatch term vanishes identically, leaving `R² ‖A_i - A_new‖_op ‖g_i‖₂`. -/
theorem hybrid_cert {ι κ : Type*} {d : ℕ}
    (J : Finset κ) (C : κ → Finset ι)
    (A : ι → Rect d d) (g : ι → Fin d → ℝ)
    (gbar : κ → Fin d → ℝ) (Ahat : κ → Rect d d)
    (x : Fin d → ℝ) {R : ℝ} (hR : 0 ≤ R) (hx : Real.sqrt (normSq x) ≤ R) :
    let e : κ → Fin d → ℝ := fun j =>
      vecSub (fun r => ∑ i ∈ C j, siluAct (vecDot (g i) x) * (A i).mulVec x r)
        (fun r => siluAct (vecDot (gbar j) x) * (Ahat j).mulVec x r)
    Real.sqrt (normSq (fun r => ∑ j ∈ J, e j r)) ≤
      R ^ 2 * ∑ j ∈ J,
        ((11 / 10 : ℝ) * (∑ i ∈ C j, opNormRect (A i) * Real.sqrt (normSq (vecSub (g i) (gbar j)))) +
          opNormRect ((∑ i ∈ C j, A i) - Ahat j) * Real.sqrt (normSq (gbar j))) ∧
    (∀ i : ι,
      Real.sqrt (normSq (fun r => siluAct (vecDot (g i) x) * (A i).mulVec x r)) ≤
        R ^ 2 * (opNormRect (A i) * Real.sqrt (normSq (g i)))) ∧
    (∀ (i : ι) (A_new : Rect d d),
      Real.sqrt (normSq (vecSub (fun r => siluAct (vecDot (g i) x) * (A i).mulVec x r)
        (fun r => siluAct (vecDot (g i) x) * A_new.mulVec x r))) ≤
        R ^ 2 * (opNormRect (A i - A_new) * Real.sqrt (normSq (g i)))) := by
  intro e
  have htri_sum : ∀ (S : Finset κ) (u : κ → Fin d → ℝ),
      Real.sqrt (normSq (fun r => ∑ j ∈ S, u j r)) ≤ ∑ j ∈ S, Real.sqrt (normSq (u j)) := by
    intro S u
    classical
    induction S using Finset.induction_on with
    | empty =>
      simp only [Finset.sum_empty]
      have h0 : normSq (fun _ : Fin d => (0 : ℝ)) = 0 := by unfold normSq; simp
      rw [h0, Real.sqrt_zero]
    | insert a s ha ih =>
      have hfun : (fun r => ∑ j ∈ insert a s, u j r) =
          vecSub (u a) (fun r => -(∑ j ∈ s, u j r)) := by
        funext r
        simp only [vecSub, Finset.sum_insert ha, sub_neg_eq_add]
      rw [hfun]
      have htri := sqrt_normSq_sub_triangle (u a) 0 (fun r => -(∑ j ∈ s, u j r))
      have h1 : vecSub (u a) 0 = u a := by funext r; simp [vecSub]
      have h2 : normSq (vecSub 0 (fun r => -(∑ j ∈ s, u j r))) =
          normSq (fun r => ∑ j ∈ s, u j r) := by
        unfold normSq vecSub
        exact sum_congr rfl fun r _ => by simp only [Pi.zero_apply]; ring
      rw [h1, h2] at htri
      rw [Finset.sum_insert ha]
      linarith
  have hmain : Real.sqrt (normSq (fun r => ∑ j ∈ J, e j r)) ≤
      R ^ 2 * ∑ j ∈ J,
        ((11 / 10 : ℝ) * (∑ i ∈ C j, opNormRect (A i) * Real.sqrt (normSq (vecSub (g i) (gbar j)))) +
          opNormRect ((∑ i ∈ C j, A i) - Ahat j) * Real.sqrt (normSq (gbar j))) := by
    calc
      Real.sqrt (normSq (fun r => ∑ j ∈ J, e j r))
          ≤ ∑ j ∈ J, Real.sqrt (normSq (e j)) := htri_sum J e
      _ ≤ ∑ j ∈ J, R ^ 2 *
            ((11 / 10 : ℝ) * (∑ i ∈ C j, opNormRect (A i) * Real.sqrt (normSq (vecSub (g i) (gbar j)))) +
              opNormRect ((∑ i ∈ C j, A i) - Ahat j) * Real.sqrt (normSq (gbar j))) :=
          sum_le_sum fun j _ =>
            (swiglu_cluster_merge_error (m := 0) (C j) A g (gbar j) (Ahat j) x hR hx).2.1
      _ = R ^ 2 * ∑ j ∈ J,
            ((11 / 10 : ℝ) * (∑ i ∈ C j, opNormRect (A i) * Real.sqrt (normSq (vecSub (g i) (gbar j)))) +
              opNormRect ((∑ i ∈ C j, A i) - Ahat j) * Real.sqrt (normSq (gbar j))) := by
          rw [mul_sum]
  have hsing_refit : ∀ (i : ι) (A_new : Rect d d),
      Real.sqrt (normSq (vecSub (fun r => siluAct (vecDot (g i) x) * (A i).mulVec x r)
        (fun r => siluAct (vecDot (g i) x) * A_new.mulVec x r))) ≤
        R ^ 2 * (opNormRect (A i - A_new) * Real.sqrt (normSq (g i))) := by
    intro i A_new
    have h := (swiglu_cluster_merge_error (m := 0) ({i} : Finset ι) A g (g i) A_new x hR hx).2.1
    have hzero : normSq (vecSub (g i) (g i)) = 0 := by unfold normSq vecSub; simp
    simpa [hzero] using h
  have hdel : ∀ i : ι,
      Real.sqrt (normSq (fun r => siluAct (vecDot (g i) x) * (A i).mulVec x r)) ≤
        R ^ 2 * (opNormRect (A i) * Real.sqrt (normSq (g i))) := by
    intro i
    have h := hsing_refit i (0 : Rect d d)
    have hvec : vecSub (fun r => siluAct (vecDot (g i) x) * (A i).mulVec x r)
        (fun r => siluAct (vecDot (g i) x) * (0 : Rect d d).mulVec x r) =
        (fun r => siluAct (vecDot (g i) x) * (A i).mulVec x r) := by
      funext r
      simp [vecSub]
    rwa [hvec, sub_zero] at h
  exact ⟨hmain, hdel, hsing_refit⟩

/-- **Lagrangian Width-Allocation Optimality (`width_price`):**
If at each layer `i : Fin l` the selected discrete width `a i : Fin k` minimizes the
price-penalized distortion `D i j + p * w j` over all choices `j : Fin k`, then `a` achieves
total distortion `≤` every alternative allocation `b` with identical total width
`∑ i, w (a i) = ∑ i, w (b i)`. -/
theorem width_price {l k : ℕ}
    (D : Fin l → Fin k → ℝ) (w : Fin k → ℝ) (p : ℝ)
    (a b : Fin l → Fin k)
    (hb : (∑ i, w (a i)) = ∑ i, w (b i))
    (ha : ∀ i j, D i (a i) + p * w (a i) ≤ D i j + p * w j) :
    (∑ i, D i (a i)) ≤ ∑ i, D i (b i) := by
  have h := Finset.sum_le_sum (s := Finset.univ) fun i _ => ha i (b i)
  rw [sum_add_distrib, sum_add_distrib, ← mul_sum, ← mul_sum, hb] at h
  exact le_of_add_le_add_right h

/-- **Exact Finite-Stage Discrete Bellman DP Optimality (`width_bellman`):**
For any `L`-layer discrete budget graph (including nonconvex width-distortion tables where
no single Lagrange multiplier supports the optimum), if the Bellman table `V` satisfies the
lower inequality `V (t+1) v ≤ V t u + cost t u v` on every feasible transition `valid t u v`,
and `s_opt` is a feasible path (`∀ t, valid t (s_opt t.castSucc) (s_opt t.succ)`) attaining
Bellman equality at every stage, then:
1. Feasibility of `s_opt` is preserved across all stages `t : Fin L`.
2. Total cost of `s_opt` equals the exact endpoint potential difference
   `V (Fin.last L) (s_opt (Fin.last L)) - V 0 (s_opt 0)`.
3. Every feasible path `s_alt` with matching initial and terminal budgets
   (`s_alt 0 = s_opt 0`, `s_alt (Fin.last L) = s_opt (Fin.last L)`) has total cost at least
   that of `s_opt`.
4. Total cost of `s_opt` is the `IsLeast` global minimum over the set of all feasible paths
   matching `(s_opt 0, s_opt (Fin.last L))`. -/
theorem width_bellman {L : ℕ} {State : Type*}
    (cost : Fin L → State → State → ℝ)
    (valid : Fin L → State → State → Prop)
    (V : Fin (L + 1) → State → ℝ)
    (s_opt : Fin (L + 1) → State)
    (hbell : ∀ (t : Fin L) (u v : State), valid t u v → V t.succ v ≤ V t.castSucc u + cost t u v)
    (hopt_valid : ∀ t : Fin L, valid t (s_opt t.castSucc) (s_opt t.succ))
    (hopt : ∀ t : Fin L,
      V t.succ (s_opt t.succ) = V t.castSucc (s_opt t.castSucc) + cost t (s_opt t.castSucc) (s_opt t.succ)) :
    (∀ t : Fin L, valid t (s_opt t.castSucc) (s_opt t.succ)) ∧
    (∑ t : Fin L, cost t (s_opt t.castSucc) (s_opt t.succ)) =
      V (Fin.last L) (s_opt (Fin.last L)) - V 0 (s_opt 0) ∧
    (∀ s_alt : Fin (L + 1) → State,
      (∀ t : Fin L, valid t (s_alt t.castSucc) (s_alt t.succ)) →
      s_alt 0 = s_opt 0 →
      s_alt (Fin.last L) = s_opt (Fin.last L) →
      (∑ t : Fin L, cost t (s_opt t.castSucc) (s_opt t.succ)) ≤
        ∑ t : Fin L, cost t (s_alt t.castSucc) (s_alt t.succ)) ∧
    IsLeast
      {c : ℝ | ∃ s : Fin (L + 1) → State,
        (∀ t : Fin L, valid t (s t.castSucc) (s t.succ)) ∧
        s 0 = s_opt 0 ∧
        s (Fin.last L) = s_opt (Fin.last L) ∧
        c = ∑ t : Fin L, cost t (s t.castSucc) (s t.succ)}
      (∑ t : Fin L, cost t (s_opt t.castSucc) (s_opt t.succ)) := by
  have htelescope_eq : ∀ (n : ℕ) (f : Fin (n + 1) → ℝ),
      (∑ t : Fin n, (f t.succ - f t.castSucc)) = f (Fin.last n) - f 0 := by
    intro n
    induction n with
    | zero =>
      intro f
      simp
    | succ n ih =>
      intro f
      rw [Fin.sum_univ_castSucc]
      have hsub := ih (fun i => f i.castSucc)
      have hsucc_cast : ∀ t : Fin n, t.castSucc.succ = t.succ.castSucc := fun t => by
        ext; simp
      have hsum_eq :
          ∑ t : Fin n, (f t.castSucc.succ - f t.castSucc.castSucc) =
          ∑ t : Fin n, (f t.succ.castSucc - f t.castSucc.castSucc) :=
        sum_congr rfl fun t _ => by rw [hsucc_cast t]
      rw [hsum_eq, hsub]
      have hlast_succ : (Fin.last n).succ = Fin.last (n + 1) := by ext; simp
      have hzero_cast : (0 : Fin (n + 1)).castSucc = (0 : Fin (n + 2)) := by ext; simp
      rw [hlast_succ, hzero_cast]
      ring
  have hopt_sum :
      (∑ t : Fin L, cost t (s_opt t.castSucc) (s_opt t.succ)) =
        V (Fin.last L) (s_opt (Fin.last L)) - V 0 (s_opt 0) := by
    have hstep : ∀ t : Fin L,
        cost t (s_opt t.castSucc) (s_opt t.succ) =
          V t.succ (s_opt t.succ) - V t.castSucc (s_opt t.castSucc) :=
      fun t => by linarith [hopt t]
    simp_rw [hstep]
    exact htelescope_eq L (fun i => V i (s_opt i))
  have hdom : ∀ s_alt : Fin (L + 1) → State,
      (∀ t : Fin L, valid t (s_alt t.castSucc) (s_alt t.succ)) →
      s_alt 0 = s_opt 0 →
      s_alt (Fin.last L) = s_opt (Fin.last L) →
      (∑ t : Fin L, cost t (s_opt t.castSucc) (s_opt t.succ)) ≤
        ∑ t : Fin L, cost t (s_alt t.castSucc) (s_alt t.succ) := by
    intro s_alt halt h0 hL
    have halt_sum :
        V (Fin.last L) (s_alt (Fin.last L)) - V 0 (s_alt 0) ≤
          ∑ t : Fin L, cost t (s_alt t.castSucc) (s_alt t.succ) := by
      have hstep : ∀ t : Fin L,
          V t.succ (s_alt t.succ) - V t.castSucc (s_alt t.castSucc) ≤
            cost t (s_alt t.castSucc) (s_alt t.succ) :=
        fun t => by linarith [hbell t (s_alt t.castSucc) (s_alt t.succ) (halt t)]
      calc
        V (Fin.last L) (s_alt (Fin.last L)) - V 0 (s_alt 0)
            = ∑ t : Fin L, (V t.succ (s_alt t.succ) - V t.castSucc (s_alt t.castSucc)) :=
              (htelescope_eq L (fun i => V i (s_alt i))).symm
        _ ≤ ∑ t : Fin L, cost t (s_alt t.castSucc) (s_alt t.succ) :=
              sum_le_sum fun t _ => hstep t
    rw [h0, hL] at halt_sum
    linarith
  have hleast : IsLeast
      {c : ℝ | ∃ s : Fin (L + 1) → State,
        (∀ t : Fin L, valid t (s t.castSucc) (s t.succ)) ∧
        s 0 = s_opt 0 ∧
        s (Fin.last L) = s_opt (Fin.last L) ∧
        c = ∑ t : Fin L, cost t (s t.castSucc) (s t.succ)}
      (∑ t : Fin L, cost t (s_opt t.castSucc) (s_opt t.succ)) := by
    refine ⟨⟨s_opt, hopt_valid, rfl, rfl, rfl⟩, ?_⟩
    rintro c ⟨s, hs_valid, hs0, hsL, rfl⟩
    exact hdom s hs_valid hs0 hsL
  exact ⟨hopt_valid, hopt_sum, hdom, hleast⟩

/-! ## 2. Upgrade 2 — Ridge Feedback Drop, Adaptive Drift Decomposition & Fisher Geometry -/

/-- **Exact Proximal Ridge Feedback Drop (`feedback_drop`):**
Direct corollary of `Chord.V70.ZeroBackprop.proximal_ridge_monotone_cert` at `W_atg = 0`:
for any residual `R` (FFN or `paged_secant` attention) and normal-equation solution `D` to
`(Xᵀ X + μ I) Dᵀ = Xᵀ R` (`μ > 0`):
1. Exact residual-energy reduction `‖R‖_F² - ‖R - X Dᵀ‖_F² = ‖X Dᵀ‖_F² + 2 μ ‖D‖_F²`.
2. Monotone residual decrease `‖R - X Dᵀ‖_F² ≤ ‖R‖_F²`, strict whenever `D ≠ 0`.
3. Sharp parameter displacement bound `‖D‖_F² ≤ ‖R‖_F² / (4 μ)`. -/
theorem feedback_drop {N dIn dOut : ℕ}
    (X : Rect N dIn) (R : Rect N dOut) (D : Rect dOut dIn)
    {μ : ℝ} (hμ : 0 < μ)
    (hne : (X.transpose * X + μ • (1 : Rect dIn dIn)) * D.transpose = X.transpose * R) :
    frobSqRect R - frobSqRect (R - X * D.transpose) =
      frobSqRect (X * D.transpose) + 2 * μ * frobSqRect D ∧
    frobSqRect (R - X * D.transpose) ≤ frobSqRect R ∧
    (D ≠ 0 → frobSqRect (R - X * D.transpose) < frobSqRect R) ∧
    frobSqRect D ≤ frobSqRect R / (4 * μ) := by
  have hne0 : (X.transpose * X + μ • (1 : Rect dIn dIn)) * (D - 0).transpose =
      X.transpose * (R - X * (0 : Rect dOut dIn).transpose) := by
    simpa using hne
  have hcert := proximal_ridge_monotone_cert X R 0 D hμ hne0
  have hR_neg : frobSqRect (X * (0 : Rect dOut dIn).transpose - R) = frobSqRect R := by
    have h1 : X * (0 : Rect dOut dIn).transpose - R = -R := by simp
    rw [h1, frobSqRect_neg]
  have hRD_neg : frobSqRect (X * D.transpose - R) = frobSqRect (R - X * D.transpose) := by
    have h1 : X * D.transpose - R = -(R - X * D.transpose) := by abel
    rw [h1, frobSqRect_neg]
  have hD0 : D - 0 = D := sub_zero D
  rw [hR_neg, hRD_neg, hD0] at hcert
  exact ⟨by linarith [hcert.1], hcert.2.2.1, hcert.2.2.2.1, hcert.2.2.2.2.2.1⟩

/-- **Adaptive Drift Decomposition & Multi-Layer `transportBudget` Composition (`drift_decomp`):**
1. Exact algebraic splitting for any drift gain `η : ℝ`:
   `E + R - X Dᵀ = (1 - η) E + (R + η E - X Dᵀ)`.
2. When `D` solves the proximal drift-feedback normal equations
   `(Xᵀ X + μ I) Dᵀ = Xᵀ (R + η E)` (`μ > 0`), letting `δ = ‖X Dᵀ‖_F² + 2 μ ‖D‖_F²`:
   - exact ridge-reduced target energy `‖R + η E - X Dᵀ‖_F² = ‖R + η E‖_F² - δ ≥ 0`, and
   - bounded-splitting / ridge-reduction inequality
     `‖E + R - X Dᵀ‖_F ≤ |1 - η| ‖E‖_F + √(‖R + η E‖_F² - δ)` (bounding the post-step
     norm via the `|1 - η|` drift factor plus the ridge-reduced forcing norm, rather than
     claiming unconditional drift norm contraction when `R` is large).
3. Direct multi-layer unrolling via `Chord.V70.transportBudget_unroll_and_ATG_drift` (allowing
   nonuniform per-layer feature widths `dIn : ℕ → ℕ`): if every layer `k` solves the adaptive
   drift-feedback ridge with gain `η k` and arbitrary scalar nonlinear/replay remainder `rem k`,
   then for every depth `n : ℕ`,
   `‖E n‖_F ≤ transportBudget (fun k => |1 - η k|) b_drift ‖E 0‖_F n`, equal to the exact
   product-sum closed form. -/
theorem drift_decomp :
    (∀ {N dIn dOut : ℕ} (X : Rect N dIn) (E R : Rect N dOut) (D : Rect dOut dIn) (η : ℝ),
      E + R - X * D.transpose = (1 - η) • E + (R + η • E - X * D.transpose)) ∧
    (∀ {N dIn dOut : ℕ} (X : Rect N dIn) (E R : Rect N dOut) (D : Rect dOut dIn)
      {μ : ℝ} (η : ℝ), 0 < μ →
      (X.transpose * X + μ • (1 : Rect dIn dIn)) * D.transpose = X.transpose * (R + η • E) →
      let δ : ℝ := frobSqRect (X * D.transpose) + 2 * μ * frobSqRect D
      0 ≤ frobSqRect (R + η • E) - δ ∧
      frobSqRect (R + η • E - X * D.transpose) = frobSqRect (R + η • E) - δ ∧
      Real.sqrt (frobSqRect (E + R - X * D.transpose)) ≤
        |1 - η| * Real.sqrt (frobSqRect E) + Real.sqrt (frobSqRect (R + η • E) - δ)) ∧
    (∀ {N dOut : ℕ} (dIn : ℕ → ℕ) (X : ∀ k, Rect N (dIn k)) (E R : ℕ → Rect N dOut)
      (D : ∀ k, Rect dOut (dIn k)) (η μ rem : ℕ → ℝ),
      (∀ k, 0 < μ k) →
      (∀ k, ((X k).transpose * X k + μ k • (1 : Rect (dIn k) (dIn k))) * (D k).transpose =
        (X k).transpose * (R k + η k • E k)) →
      (∀ k, Real.sqrt (frobSqRect (E (k + 1))) ≤
        Real.sqrt (frobSqRect (E k + R k - X k * (D k).transpose)) + rem k) →
      let b : ℕ → ℝ := fun k =>
        Real.sqrt (frobSqRect (R k + η k • E k) -
          (frobSqRect (X k * (D k).transpose) + 2 * μ k * frobSqRect (D k))) + rem k
      ∀ n : ℕ,
        Real.sqrt (frobSqRect (E n)) ≤
          transportBudget (fun k => |1 - η k|) b (Real.sqrt (frobSqRect (E 0))) n ∧
        transportBudget (fun k => |1 - η k|) b (Real.sqrt (frobSqRect (E 0))) n =
          (∏ k ∈ Finset.range n, |1 - η k|) * Real.sqrt (frobSqRect (E 0)) +
          ∑ j ∈ Finset.range n, (∏ k ∈ Finset.Ico (j + 1) n, |1 - η k|) * b j) := by
  have hsplit : ∀ {N dIn dOut : ℕ} (X : Rect N dIn) (E R : Rect N dOut) (D : Rect dOut dIn) (η : ℝ),
      E + R - X * D.transpose = (1 - η) • E + (R + η • E - X * D.transpose) := by
    intro N dIn dOut X E R D η
    ext i j
    simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
    ring
  have hstep : ∀ {N dIn dOut : ℕ} (X : Rect N dIn) (E R : Rect N dOut) (D : Rect dOut dIn)
      {μ : ℝ} (η : ℝ), 0 < μ →
      (X.transpose * X + μ • (1 : Rect dIn dIn)) * D.transpose = X.transpose * (R + η • E) →
      let δ : ℝ := frobSqRect (X * D.transpose) + 2 * μ * frobSqRect D
      0 ≤ frobSqRect (R + η • E) - δ ∧
      frobSqRect (R + η • E - X * D.transpose) = frobSqRect (R + η • E) - δ ∧
      Real.sqrt (frobSqRect (E + R - X * D.transpose)) ≤
        |1 - η| * Real.sqrt (frobSqRect E) + Real.sqrt (frobSqRect (R + η • E) - δ) := by
    intro N dIn dOut X E R D μ η hμ hne δ
    have hfb := (feedback_drop X (R + η • E) D hμ hne).1
    have hrem_eq : frobSqRect (R + η • E - X * D.transpose) = frobSqRect (R + η • E) - δ := by
      dsimp only [δ]
      linarith
    have hrem_nn : 0 ≤ frobSqRect (R + η • E) - δ := by
      rw [← hrem_eq]
      exact frobSqRect_nonneg _
    have hsmul : frobSqRect ((1 - η) • E) = (1 - η) ^ 2 * frobSqRect E := by
      unfold frobSqRect
      rw [frobInner_smul_left, frobInner_symm, frobInner_smul_left, frobInner_symm]
      ring
    have hsqrt_smul : Real.sqrt (frobSqRect ((1 - η) • E)) = |1 - η| * Real.sqrt (frobSqRect E) := by
      rw [hsmul, Real.sqrt_mul (sq_nonneg (1 - η)), Real.sqrt_sq_eq_abs]
    have htri : Real.sqrt (frobSqRect (E + R - X * D.transpose)) ≤
        |1 - η| * Real.sqrt (frobSqRect E) + Real.sqrt (frobSqRect (R + η • E) - δ) := by
      rw [hsplit X E R D η]
      calc
        Real.sqrt (frobSqRect ((1 - η) • E + (R + η • E - X * D.transpose)))
            ≤ Real.sqrt (frobSqRect ((1 - η) • E)) +
                Real.sqrt (frobSqRect (R + η • E - X * D.transpose)) :=
              frobSqRect_add_le_sqrt _ _
        _ = |1 - η| * Real.sqrt (frobSqRect E) + Real.sqrt (frobSqRect (R + η • E) - δ) := by
              rw [hsqrt_smul, hrem_eq]
    exact ⟨hrem_nn, hrem_eq, htri⟩
  refine ⟨hsplit, hstep, ?_⟩
  intro N dOut dIn X E R D η μ rem hμ hne hrec b n
  have hstep_rec : ∀ k,
      Real.sqrt (frobSqRect (E (k + 1))) ≤
        |1 - η k| * Real.sqrt (frobSqRect (E k)) + b k := by
    intro k
    have hs := (hstep (X k) (E k) (R k) (D k) (η k) (hμ k) (hne k)).2.2
    have hr := hrec k
    dsimp only [b]
    linarith
  have hunroll := transportBudget_unroll_and_ATG_drift.1
    (fun k => Real.sqrt (frobSqRect (E k))) (fun k => |1 - η k|) b
    (Real.sqrt (frobSqRect (E 0))) (fun k => abs_nonneg _) le_rfl hstep_rec n
  have hclosed := transportBudget_unroll_and_ATG_drift.2.1
    (fun k => |1 - η k|) b (Real.sqrt (frobSqRect (E 0))) n
  exact ⟨hunroll, hclosed⟩

/-- Output-weighted proximal ridge objective `‖(X Wᵀ - Y) Bᵀ‖_F² + μ ‖B (W - W0)‖_F²`
corresponding to output-side positive semidefinite metric `G = Bᵀ B`. -/
def weightedProxRidgeObj {N dIn dOut dM : ℕ} (X : Rect N dIn) (Y : Rect N dOut)
    (W0 : Rect dOut dIn) (B : Rect dM dOut) (μ : ℝ) (W : Rect dOut dIn) : ℝ :=
  frobSqRect ((X * W.transpose - Y) * B.transpose) + μ * frobSqRect (B * (W - W0))

/-- **Matched Output-Weighted Fisher Invariance (`fisher_matched`):**
If `W_star` solves the **unweighted** proximal ridge normal equations
`(Xᵀ X + μ I)(W_star - W0)ᵀ = Xᵀ (Y - X W0ᵀ)` (`μ > 0`), then for EVERY output metric
factor `B : Rect dM dOut` (representing `G = Bᵀ B ⪰ 0`, even singular) and EVERY `W`:
1. Exact weighted square-completion identity:
   `weightedProxRidgeObj X Y W0 B μ W = weightedProxRidgeObj X Y W0 B μ W_star + ‖X (W - W_star)ᵀ Bᵀ‖_F² + μ ‖B (W - W_star)‖_F²`.
2. Global optimality of the unweighted solution `W_star` under `weightedProxRidgeObj`:
   `weightedProxRidgeObj X Y W0 B μ W_star ≤ weightedProxRidgeObj X Y W0 B μ W`. -/
theorem fisher_matched {N dIn dOut dM : ℕ}
    (X : Rect N dIn) (Y : Rect N dOut) (W0 W_star : Rect dOut dIn) (B : Rect dM dOut)
    {μ : ℝ} (hμ : 0 < μ)
    (hne : (X.transpose * X + μ • (1 : Rect dIn dIn)) * (W_star - W0).transpose =
      X.transpose * (Y - X * W0.transpose)) :
    (∀ W : Rect dOut dIn,
      weightedProxRidgeObj X Y W0 B μ W =
        weightedProxRidgeObj X Y W0 B μ W_star +
          frobSqRect (X * (W - W_star).transpose * B.transpose) +
          μ * frobSqRect (B * (W - W_star))) ∧
    (∀ W : Rect dOut dIn,
      weightedProxRidgeObj X Y W0 B μ W_star ≤ weightedProxRidgeObj X Y W0 B μ W) := by
  have hne_B : (X.transpose * X + μ • (1 : Rect dIn dIn)) * (B * W_star - B * W0).transpose =
      X.transpose * (Y * B.transpose - X * (B * W0).transpose) := by
    have hL : (B * W_star - B * W0).transpose = (W_star - W0).transpose * B.transpose := by
      rw [← Matrix.mul_sub, Matrix.transpose_mul]
    have hR : Y * B.transpose - X * (B * W0).transpose = (Y - X * W0.transpose) * B.transpose := by
      rw [Matrix.transpose_mul, ← Matrix.mul_assoc, ← Matrix.sub_mul]
    rw [hL, hR, ← Matrix.mul_assoc, hne, Matrix.mul_assoc]
  have hobj_eq (W : Rect dOut dIn) :
      weightedProxRidgeObj X Y W0 B μ W =
        proxRidgeObj X (Y * B.transpose) (B * W0) μ (B * W) := by
    unfold weightedProxRidgeObj proxRidgeObj
    rw [Matrix.transpose_mul, ← Matrix.mul_assoc, ← Matrix.sub_mul, ← Matrix.mul_sub]
  have hsq : ∀ W : Rect dOut dIn,
      weightedProxRidgeObj X Y W0 B μ W =
        weightedProxRidgeObj X Y W0 B μ W_star +
          frobSqRect (X * (W - W_star).transpose * B.transpose) +
          μ * frobSqRect (B * (W - W_star)) := by
    intro W
    have h := (proximal_ridge_normal_eq X (Y * B.transpose) (B * W0) (B * W_star) hμ).1 hne_B (B * W)
    rw [← hobj_eq W, ← hobj_eq W_star] at h
    have h1 : X * (B * W - B * W_star).transpose = X * (W - W_star).transpose * B.transpose := by
      rw [← Matrix.mul_sub, Matrix.transpose_mul, ← Matrix.mul_assoc]
    have h2 : B * W - B * W_star = B * (W - W_star) := (Matrix.mul_sub B W W_star).symm
    rwa [h1, h2] at h
  refine ⟨hsq, fun W => ?_⟩
  rw [hsq W]
  have h1 : 0 ≤ frobSqRect (X * (W - W_star).transpose * B.transpose) := frobSqRect_nonneg _
  have h2 : 0 ≤ μ * frobSqRect (B * (W - W_star)) := mul_nonneg hμ.le (frobSqRect_nonneg _)
  linarith

/-- **Matched Fisher Minimizer Characterization (`fisher_argmin_iff`):**
Under the unweighted proximal normal equations (`μ > 0`), for any output metric factor
`B : Rect dM dOut` and candidate `W : Rect dOut dIn`:
1. `weightedProxRidgeObj X Y W0 B μ W = weightedProxRidgeObj X Y W0 B μ W_star ↔ B * W = B * W_star`.
2. Whenever `B.mulVec` is injective (equivalently `G = Bᵀ B` is positive definite), equality
   holds if and only if `W = W_star`. -/
theorem fisher_argmin_iff {N dIn dOut dM : ℕ}
    (X : Rect N dIn) (Y : Rect N dOut) (W0 W_star : Rect dOut dIn) (B : Rect dM dOut)
    {μ : ℝ} (hμ : 0 < μ)
    (hne : (X.transpose * X + μ • (1 : Rect dIn dIn)) * (W_star - W0).transpose =
      X.transpose * (Y - X * W0.transpose))
    (W : Rect dOut dIn) :
    (weightedProxRidgeObj X Y W0 B μ W = weightedProxRidgeObj X Y W0 B μ W_star ↔
      B * W = B * W_star) ∧
    (Function.Injective B.mulVec →
      (weightedProxRidgeObj X Y W0 B μ W = weightedProxRidgeObj X Y W0 B μ W_star ↔
        W = W_star)) := by
  have hiff : weightedProxRidgeObj X Y W0 B μ W = weightedProxRidgeObj X Y W0 B μ W_star ↔
      B * W = B * W_star := by
    have hsq := (fisher_matched X Y W0 W_star B hμ hne).1 W
    constructor
    · intro heq
      have h1 : 0 ≤ frobSqRect (X * (W - W_star).transpose * B.transpose) := frobSqRect_nonneg _
      have h2 : 0 ≤ frobSqRect (B * (W - W_star)) := frobSqRect_nonneg _
      have hμ0 : μ * frobSqRect (B * (W - W_star)) = 0 := by nlinarith
      have hf0 : frobSqRect (B * (W - W_star)) = 0 := by nlinarith
      have hB0 : B * (W - W_star) = 0 := (frobSqRect_eq_zero_iff_v73 _).mp hf0
      rw [Matrix.mul_sub] at hB0
      exact sub_eq_zero.mp hB0
    · intro hBW
      have hsub : B * (W - W_star) = 0 := by rw [Matrix.mul_sub, hBW, sub_self]
      have hX : X * (W - W_star).transpose * B.transpose = 0 := by
        have ht : (W - W_star).transpose * B.transpose = (B * (W - W_star)).transpose := by
          rw [Matrix.transpose_mul]
        rw [Matrix.mul_assoc, ht, hsub, Matrix.transpose_zero, Matrix.mul_zero]
      rw [hsq, hX, hsub, (frobSqRect_eq_zero_iff_v73 _).mpr rfl,
        (frobSqRect_eq_zero_iff_v73 _).mpr rfl]
      ring
  refine ⟨hiff, fun hinj => hiff.trans ?_⟩
  constructor
  · intro hBW
    ext i j
    have hcol : B.mulVec (fun k => W k j) = B.mulVec (fun k => W_star k j) := by
      funext r
      have hr := congrFun (congrFun hBW r) j
      simpa [Matrix.mul_apply, Matrix.mulVec, dotProduct] using hr
    exact congrFun (hinj hcol) i
  · intro hW
    rw [hW]

/-- **Euclidean-Regularization Fisher Mismatch Witness (`fisher_mismatch`):**
When the data loss is output-weighted (`G = 2`) while the proximal penalty remains Euclidean
(`μ = 1`), the weighted objective `f_G(w) = 2 (w - 1)² + w²` has unique minimizer `w = 2 / 3`,
strictly separated from the unweighted proximal ridge minimizer `w = 1 / 2` of
`f_unw(w) = (w - 1)² + w²` (with `f_G(2 / 3) = 2 / 3 < 3 / 4 = f_G(1 / 2)`). -/
theorem fisher_mismatch :
    let f_unw : ℝ → ℝ := fun w => (w - 1) ^ 2 + w ^ 2
    let f_G : ℝ → ℝ := fun w => 2 * (w - 1) ^ 2 + w ^ 2
    (∀ w : ℝ, f_unw (1 / 2) ≤ f_unw w) ∧
    (∀ w : ℝ, f_unw w = f_unw (1 / 2) ↔ w = 1 / 2) ∧
    (∀ w : ℝ, f_G (2 / 3) ≤ f_G w) ∧
    (∀ w : ℝ, f_G w = f_G (2 / 3) ↔ w = 2 / 3) ∧
    f_G (2 / 3) < f_G (1 / 2) ∧
    ((2 / 3 : ℝ) ≠ 1 / 2) := by
  intro f_unw f_G
  have h1 (w : ℝ) : f_unw w = f_unw (1 / 2) + 2 * (w - 1 / 2) ^ 2 := by
    dsimp only [f_unw]; ring
  have h2 (w : ℝ) : f_G w = f_G (2 / 3) + 3 * (w - 2 / 3) ^ 2 := by
    dsimp only [f_G]; ring
  refine ⟨fun w => by linarith [h1 w, sq_nonneg (w - 1 / 2)], ?_,
    fun w => by linarith [h2 w, sq_nonneg (w - 2 / 3)], ?_, ?_, by norm_num⟩
  · intro w
    constructor
    · intro heq
      have hsq : (w - 1 / 2) ^ 2 = 0 := by linarith [h1 w]
      linarith [sq_eq_zero_iff.mp hsq]
    · intro hw; rw [hw]
  · intro w
    constructor
    · intro heq
      have hsq : (w - 2 / 3) ^ 2 = 0 := by linarith [h2 w]
      linarith [sq_eq_zero_iff.mp hsq]
    · intro hw; rw [hw]
  · dsimp only [f_G]; norm_num

/-- **Token-Varying Scalar Weight Separation Witness (`fisher_token_witness`):**
Even with identical scalar features (`x = 1`) and unregularized least squares on targets
`(0, 1)`, changing equal weights `(1, 1)` to token-varying weights `(1, 3)` moves the unique
minimizer from `1 / 2` to `3 / 4` (with `f_tok(3 / 4) = 3 / 4 < 1 = f_tok(1 / 2)`). -/
theorem fisher_token_witness :
    let f_eq : ℝ → ℝ := fun w => (w - 0) ^ 2 + (w - 1) ^ 2
    let f_tok : ℝ → ℝ := fun w => 1 * (w - 0) ^ 2 + 3 * (w - 1) ^ 2
    (∀ w : ℝ, f_eq (1 / 2) ≤ f_eq w) ∧
    (∀ w : ℝ, f_eq w = f_eq (1 / 2) ↔ w = 1 / 2) ∧
    (∀ w : ℝ, f_tok (3 / 4) ≤ f_tok w) ∧
    (∀ w : ℝ, f_tok w = f_tok (3 / 4) ↔ w = 3 / 4) ∧
    f_tok (3 / 4) < f_tok (1 / 2) ∧
    ((3 / 4 : ℝ) ≠ 1 / 2) := by
  intro f_eq f_tok
  have h1 (w : ℝ) : f_eq w = f_eq (1 / 2) + 2 * (w - 1 / 2) ^ 2 := by
    dsimp only [f_eq]; ring
  have h2 (w : ℝ) : f_tok w = f_tok (3 / 4) + 4 * (w - 3 / 4) ^ 2 := by
    dsimp only [f_tok]; ring
  refine ⟨fun w => by linarith [h1 w, sq_nonneg (w - 1 / 2)], ?_,
    fun w => by linarith [h2 w, sq_nonneg (w - 3 / 4)], ?_, ?_, by norm_num⟩
  · intro w
    constructor
    · intro heq
      have hsq : (w - 1 / 2) ^ 2 = 0 := by linarith [h1 w]
      linarith [sq_eq_zero_iff.mp hsq]
    · intro hw; rw [hw]
  · intro w
    constructor
    · intro heq
      have hsq : (w - 3 / 4) ^ 2 = 0 := by linarith [h2 w]
      linarith [sq_eq_zero_iff.mp hsq]
    · intro hw; rw [hw]
  · dsimp only [f_tok]; norm_num

/-- **Logit-Segment Fisher Curvature Along Teacher–Student Path (`fisher_path`):**
For `0 < V`, teacher logits `zT : Fin V → ℝ`, and logit perturbation `δ : Fin V → ℝ`, let
`g t = klSoftmax zT (zT + t • δ)` along the line segment `t ∈ ℝ`. Then:
1. `g 0 = 0`.
2. First derivative `g' t = E_{p(zT + t δ)}[δ] - E_{p(zT)}[δ]`, vanishing at `t = 0`
   (`HasDerivAt g 0 0`).
3. Second derivative `g'' t = Var_{p(zT + t δ)}(δ) ≥ 0` (at `t = 0`, equal to the exact
   teacher Fisher quadratic form `softmaxVar zT δ`).
4. Global convexity `ConvexOn ℝ Set.univ g` and nonnegativity `∀ t, 0 ≤ g t`. -/
theorem fisher_path {V : ℕ} (hV : 0 < V) (zT δ : Fin V → ℝ) :
    let g : ℝ → ℝ := fun t => klSoftmax zT (fun v => zT v + t * δ v)
    let g' : ℝ → ℝ := fun t => softmaxMean (fun v => zT v + t * δ v) δ - softmaxMean zT δ
    let g'' : ℝ → ℝ := fun t => softmaxVar (fun v => zT v + t * δ v) δ
    g 0 = 0 ∧
    (∀ t, HasDerivAt g (g' t) t) ∧
    HasDerivAt g 0 0 ∧
    (∀ t, HasDerivAt g' (g'' t) t) ∧
    HasDerivAt g' (softmaxVar zT δ) 0 ∧
    (∀ t, 0 ≤ g'' t) ∧
    ConvexOn ℝ Set.univ g ∧
    (∀ t, 0 ≤ g t) := by
  intro g g' g''
  have hconv := forward_kl_temp_convex hV zT δ zT
  have hseg : ∀ t : ℝ, (fun v => zT v + t * δ v) = scaledLogits δ zT t := by
    intro t
    funext v
    unfold scaledLogits
    ring
  have hg_eq : g = fun t => klSoftmax zT (scaledLogits δ zT t) := by
    funext t; dsimp only [g]; rw [hseg t]
  have hg'_eq : g' = fun t => softmaxMean (scaledLogits δ zT t) δ - softmaxMean zT δ := by
    funext t; dsimp only [g']; rw [hseg t]
  have hg''_eq : g'' = fun t => softmaxVar (scaledLogits δ zT t) δ := by
    funext t; dsimp only [g'']; rw [hseg t]
  have hg0 : g 0 = 0 := by
    dsimp only [g, klSoftmax]
    refine Finset.sum_eq_zero fun v _ => ?_
    have harg : (fun u => zT u + 0 * δ u) = zT := by funext u; ring
    rw [harg, div_self (softmaxVec_pos hV zT v).ne', Real.log_one, mul_zero]
  have hd1 : ∀ t, HasDerivAt g (g' t) t := by
    rw [hg_eq, hg'_eq]; exact hconv.1
  have hg'0 : g' 0 = 0 := by
    dsimp only [g']
    have harg : (fun u => zT u + 0 * δ u) = zT := by funext u; ring
    rw [harg, sub_self]
  have hd1_0 : HasDerivAt g 0 0 := by
    simpa [hg'0] using hd1 0
  have hd2 : ∀ t, HasDerivAt g' (g'' t) t := by
    rw [hg'_eq, hg''_eq]; exact hconv.2.1
  have hg''0 : g'' 0 = softmaxVar zT δ := by
    dsimp only [g'']
    have harg : (fun u => zT u + 0 * δ u) = zT := by funext u; ring
    rw [harg]
  have hd2_0 : HasDerivAt g' (softmaxVar zT δ) 0 := by
    simpa [hg''0] using hd2 0
  have hnn2 : ∀ t, 0 ≤ g'' t := by
    rw [hg''_eq]; exact hconv.2.2.1
  have hcvx : ConvexOn ℝ Set.univ g := by
    rw [hg_eq]; exact hconv.2.2.2.2.1
  have hnn : ∀ t, 0 ≤ g t := by
    intro t
    have htan := hconv.2.2.2.2.2.1 0 t
    rw [← hg_eq, ← hg'_eq, hg0, hg'0, zero_mul, add_zero] at htan
    exact htan
  exact ⟨hg0, hd1, hd1_0, hd2, hd2_0, hnn2, hcvx, hnn⟩

/-! ## 3. Upgrade 3 — Gate Taylor Remainder (Abstract + Exact Global `SiLU`) & Damped LM Step -/

/-- **Abstract Scalar Gate-Up Linearization Remainder Bound (`gate_remainder`):**
If `φ` satisfies a local quadratic Taylor remainder bound `|φ(g + δg) - φ(g) - φ' δg| ≤ M δg²`
and a Lipschitz increment bound `|φ(g + δg) - φ(g)| ≤ L |δg|`, then the bilinear gate-up
linearization remainder satisfies
`|φ(g + δg)(u + δu) - φ(g) u - φ(g) δu - φ' u δg| ≤ M δg² |u| + L |δg| |δu|`. -/
theorem gate_remainder (φ : ℝ → ℝ) (φ' g δg u δu M L : ℝ)
    (htay : |φ (g + δg) - φ g - φ' * δg| ≤ M * δg ^ 2)
    (hlip : |φ (g + δg) - φ g| ≤ L * |δg|) :
    |φ (g + δg) * (u + δu) - φ g * u - φ g * δu - φ' * u * δg| ≤
      M * δg ^ 2 * |u| + L * |δg| * |δu| := by
  have hid :
      φ (g + δg) * (u + δu) - φ g * u - φ g * δu - φ' * u * δg =
        (φ (g + δg) - φ g - φ' * δg) * u + (φ (g + δg) - φ g) * δu := by ring
  rw [hid]
  calc
    |(φ (g + δg) - φ g - φ' * δg) * u + (φ (g + δg) - φ g) * δu|
        ≤ |(φ (g + δg) - φ g - φ' * δg) * u| + |(φ (g + δg) - φ g) * δu| := abs_add_le _ _
    _ = |φ (g + δg) - φ g - φ' * δg| * |u| + |φ (g + δg) - φ g| * |δu| := by
        rw [abs_mul, abs_mul]
    _ ≤ (M * δg ^ 2) * |u| + (L * |δg|) * |δu| :=
        add_le_add (mul_le_mul_of_nonneg_right htay (abs_nonneg u))
          (mul_le_mul_of_nonneg_right hlip (abs_nonneg δu))

/-- Exact second derivative of `siluAct`:
`e^{-x} (2 (1 + e^{-x}) - x (1 - e^{-x})) / (1 + e^{-x})³`. -/
def siluSecondDeriv (x : ℝ) : ℝ :=
  Real.exp (-x) * (2 * (1 + Real.exp (-x)) - x * (1 - Real.exp (-x))) /
    (1 + Real.exp (-x)) ^ 3

/-- **Exact Global Second-Derivative Bound for `siluAct` (`siluSecondDeriv_abs_le_half`):**
For every `x : ℝ`, `siluDeriv` has derivative `siluSecondDeriv x` satisfying
`|siluSecondDeriv x| ≤ 1 / 2`, with sharp attainment `siluSecondDeriv 0 = 1 / 2`. -/
theorem siluSecondDeriv_abs_le_half :
    (∀ x : ℝ, HasDerivAt siluDeriv (siluSecondDeriv x) x) ∧
    (∀ x : ℝ, |siluSecondDeriv x| ≤ 1 / 2) ∧
    siluSecondDeriv 0 = 1 / 2 := by
  have hderiv : ∀ x : ℝ, HasDerivAt siluDeriv (siluSecondDeriv x) x := by
    intro x
    have hden_pos : 0 < 1 + Real.exp (-x) := by linarith [Real.exp_pos (-x)]
    have hden2_ne : (1 + Real.exp (-x)) ^ 2 ≠ 0 := (sq_pos_of_pos hden_pos).ne'
    have hneg : HasDerivAt (fun t : ℝ => -t) (-1) x := (hasDerivAt_id x).neg
    have hexp : HasDerivAt (fun t : ℝ => Real.exp (-t)) (Real.exp (-x) * (-1)) x :=
      (Real.hasDerivAt_exp (-x)).comp x hneg
    have hmul : HasDerivAt (fun t : ℝ => t * Real.exp (-t))
        (1 * Real.exp (-x) + x * (Real.exp (-x) * (-1))) x :=
      (hasDerivAt_id x).mul hexp
    have hnum : HasDerivAt (fun t : ℝ => 1 + Real.exp (-t) + t * Real.exp (-t))
        ((0 + Real.exp (-x) * (-1)) + (1 * Real.exp (-x) + x * (Real.exp (-x) * (-1)))) x :=
      ((hasDerivAt_const x (1 : ℝ)).add hexp).add hmul
    have hbase : HasDerivAt (fun t : ℝ => 1 + Real.exp (-t)) (0 + Real.exp (-x) * (-1)) x :=
      (hasDerivAt_const x (1 : ℝ)).add hexp
    have hden : HasDerivAt (fun t : ℝ => (1 + Real.exp (-t)) ^ 2)
        (2 * (1 + Real.exp (-x)) ^ 1 * (0 + Real.exp (-x) * (-1))) x :=
      hbase.pow 2
    have hdiv : HasDerivAt siluDeriv
        ((((0 + Real.exp (-x) * (-1)) + (1 * Real.exp (-x) + x * (Real.exp (-x) * (-1)))) *
            (1 + Real.exp (-x)) ^ 2 -
          (1 + Real.exp (-x) + x * Real.exp (-x)) *
            (2 * (1 + Real.exp (-x)) ^ 1 * (0 + Real.exp (-x) * (-1)))) /
          ((1 + Real.exp (-x)) ^ 2) ^ 2) x :=
      hnum.div hden hden2_ne
    have hval :
        (((0 + Real.exp (-x) * (-1)) + (1 * Real.exp (-x) + x * (Real.exp (-x) * (-1)))) *
            (1 + Real.exp (-x)) ^ 2 -
          (1 + Real.exp (-x) + x * Real.exp (-x)) *
            (2 * (1 + Real.exp (-x)) ^ 1 * (0 + Real.exp (-x) * (-1)))) /
          ((1 + Real.exp (-x)) ^ 2) ^ 2 = siluSecondDeriv x := by
      unfold siluSecondDeriv
      have hne : (1 + Real.exp (-x)) ≠ 0 := hden_pos.ne'
      field_simp [hne]
      ring
    rwa [hval] at hdiv
  have heven : ∀ x : ℝ, siluSecondDeriv (-x) = siluSecondDeriv x := by
    intro x
    unfold siluSecondDeriv
    have hE : 0 < Real.exp x := Real.exp_pos x
    have h1 : 0 < 1 + Real.exp (-x) := by linarith [Real.exp_pos (-x)]
    have h2 : 0 < 1 + Real.exp x := by linarith
    rw [neg_neg, Real.exp_neg]
    field_simp [hE.ne', h1.ne', h2.ne']
    ring
  have hnonneg : ∀ y : ℝ, 0 ≤ y → |siluSecondDeriv y| ≤ 1 / 2 := by
    intro y hy
    have ha_pos : 0 < Real.exp (y / 2) := Real.exp_pos (y / 2)
    set a : ℝ := Real.exp (y / 2)
    have hEy : Real.exp y = a ^ 2 := by
      dsimp only [a]
      rw [← Real.exp_nat_mul]
      congr 1
      ring
    have hEmy : Real.exp (-y) = (a ^ 2)⁻¹ := by rw [Real.exp_neg, hEy]
    have ha_ge : 1 + y / 2 ≤ a := by
      simpa [add_comm] using Real.add_one_le_exp (y / 2)
    have ha_ge1 : 1 ≤ a := by linarith
    have hy_le : y ≤ 2 * (a - 1) := by linarith
    have hrew : siluSecondDeriv y =
        a ^ 2 * (2 * (1 + a ^ 2) + y * (1 - a ^ 2)) / (1 + a ^ 2) ^ 3 := by
      unfold siluSecondDeriv
      rw [hEmy]
      have ha2 : a ^ 2 ≠ 0 := (sq_pos_of_pos ha_pos).ne'
      have h1a2 : 1 + a ^ 2 ≠ 0 := by positivity
      field_simp [ha2, h1a2]
      ring
    rw [hrew, abs_le]
    have hcub : 0 < (1 + a ^ 2) ^ 3 := by positivity
    constructor
    · rw [le_div_iff₀ hcub]
      have hmul : y * (a ^ 2 - 1) ≤ 2 * (a - 1) * (a ^ 2 - 1) :=
        mul_le_mul_of_nonneg_right hy_le (by nlinarith)
      have hpoly : 0 ≤ a ^ 4 * (a - 2) ^ 2 + 7 * a ^ 4 + 4 * a ^ 3 + 3 * a ^ 2 + 1 := by
        positivity
      nlinarith [sq_nonneg a]
    · rw [div_le_iff₀ hcub]
      have ha2 : 1 ≤ a ^ 2 := by nlinarith
      have hterm : y * (1 - a ^ 2) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hy (by linarith)
      have hdiff : 0 ≤ (1 + a ^ 2) * (1 - a ^ 2) ^ 2 := by positivity
      nlinarith [sq_nonneg a]
  have habs : ∀ x : ℝ, |siluSecondDeriv x| ≤ 1 / 2 := by
    intro x
    rcases le_or_gt 0 x with hx | hx
    · exact hnonneg x hx
    · rw [← heven x]
      exact hnonneg (-x) (by linarith)
  have hzero : siluSecondDeriv 0 = 1 / 2 := by
    unfold siluSecondDeriv
    norm_num
  exact ⟨hderiv, habs, hzero⟩

/-- **Global Quadratic Taylor Remainder for `siluAct` (`silu_taylor_quad_bound`):**
For EVERY `g δg : ℝ`, `|siluAct (g + δg) - siluAct g - siluDeriv g * δg| ≤ (1 / 4) * δg²`. -/
theorem silu_taylor_quad_bound (g δg : ℝ) :
    |siluAct (g + δg) - siluAct g - siluDeriv g * δg| ≤ (1 / 4 : ℝ) * δg ^ 2 := by
  have hsilu : ∀ t : ℝ, HasDerivAt siluAct (siluDeriv t) t := by
    intro t
    have hden_pos : 0 < 1 + Real.exp (-t) := by linarith [Real.exp_pos (-t)]
    have hexp : HasDerivAt (fun s : ℝ => Real.exp (-s)) (Real.exp (-t) * (-1)) t :=
      (Real.hasDerivAt_exp (-t)).comp t (hasDerivAt_id t).neg
    have hden : HasDerivAt (fun s : ℝ => 1 + Real.exp (-s)) (0 + Real.exp (-t) * (-1)) t :=
      (hasDerivAt_const t (1 : ℝ)).add hexp
    have hdiv : HasDerivAt siluAct
        ((1 * (1 + Real.exp (-t)) - t * (0 + Real.exp (-t) * (-1))) /
          (1 + Real.exp (-t)) ^ 2) t :=
      (hasDerivAt_id t).div hden hden_pos.ne'
    have hval : (1 * (1 + Real.exp (-t)) - t * (0 + Real.exp (-t) * (-1))) /
        (1 + Real.exp (-t)) ^ 2 = siluDeriv t := by
      unfold siluDeriv; ring
    rwa [hval] at hdiv
  have h := quad_taylor_abs hsilu siluSecondDeriv_abs_le_half.1 siluSecondDeriv_abs_le_half.2.1 g δg
  norm_num at h ⊢
  exact h

/-- **Concrete Global SwiGLU Gate-Up Linearization Remainder (`silu_gate_remainder`):**
Specializing `gate_remainder` with `silu_taylor_quad_bound` (`M = 1 / 4`) and
`Chord.V70.siluAct_lipschitz_eleven_tenths` (`L = 11 / 10`), for EVERY `g δg u δu : ℝ`:
`|siluAct (g + δg) * (u + δu) - siluAct g * u - siluAct g * δu - siluDeriv g * u * δg| ≤ (1 / 4) * |u| * δg² + (11 / 10) * |δg| * |δu|`. -/
theorem silu_gate_remainder (g δg u δu : ℝ) :
    |siluAct (g + δg) * (u + δu) - siluAct g * u - siluAct g * δu - siluDeriv g * u * δg| ≤
      (1 / 4 : ℝ) * |u| * δg ^ 2 + (11 / 10 : ℝ) * |δg| * |δu| := by
  have hlip : |siluAct (g + δg) - siluAct g| ≤ (11 / 10 : ℝ) * |δg| := by
    simpa [add_sub_cancel_left] using siluAct_lipschitz_eleven_tenths (g + δg) g
  have h := gate_remainder siluAct (siluDeriv g) g δg u δu (1 / 4) (11 / 10)
    (silu_taylor_quad_bound g δg) hlip
  linarith

/-- **Finite Neuron-Sum Lifting of the SwiGLU Gate-Up Linearization Remainder
(`silu_gate_remainder_sum`):**
Summing `silu_gate_remainder` with arbitrary down-projection scalar weights `d_i` across any
finite neuron set `S : Finset ι`. -/
theorem silu_gate_remainder_sum {ι : Type*} (S : Finset ι)
    (d g δg u δu : ι → ℝ) :
    |∑ i ∈ S, d i * (siluAct (g i + δg i) * (u i + δu i) - siluAct (g i) * u i -
        siluAct (g i) * δu i - siluDeriv (g i) * u i * δg i)| ≤
      ∑ i ∈ S, |d i| * ((1 / 4 : ℝ) * |u i| * δg i ^ 2 + (11 / 10 : ℝ) * |δg i| * |δu i|) := by
  calc
    |∑ i ∈ S, d i * (siluAct (g i + δg i) * (u i + δu i) - siluAct (g i) * u i -
        siluAct (g i) * δu i - siluDeriv (g i) * u i * δg i)|
        ≤ ∑ i ∈ S, |d i * (siluAct (g i + δg i) * (u i + δu i) - siluAct (g i) * u i -
            siluAct (g i) * δu i - siluDeriv (g i) * u i * δg i)| := abs_sum_le_sum_abs _ _
    _ = ∑ i ∈ S, |d i| * |siluAct (g i + δg i) * (u i + δu i) - siluAct (g i) * u i -
            siluAct (g i) * δu i - siluDeriv (g i) * u i * δg i| :=
        sum_congr rfl fun i _ => abs_mul _ _
    _ ≤ ∑ i ∈ S, |d i| * ((1 / 4 : ℝ) * |u i| * δg i ^ 2 + (11 / 10 : ℝ) * |δg i| * |δu i|) :=
        sum_le_sum fun i _ =>
          mul_le_mul_of_nonneg_left (silu_gate_remainder (g i) (δg i) (u i) (δu i)) (abs_nonneg _)

/-- **Damped Levenberg–Marquardt Strict Descent Certificate (`damped_step`):**
For a damped linearized least-squares step `D : Rect dOut dIn` solving
`(Jᵀ J + μ I) Dᵀ = Jᵀ R` (`μ > 0`), let `L_old = ‖R‖_F²`, `L_lin = ‖R - J Dᵀ‖_F²`, and
`δ = ‖J Dᵀ‖_F² + 2 μ ‖D‖_F²`. Then:
1. `L_old - L_lin = δ`, with `0 ≤ δ` and `D ≠ 0 → 0 < δ`.
2. For any actual nonlinear candidate loss `L_actual` satisfying `L_actual ≤ L_lin + ρ * δ`
   with `ρ < 1` and `0 < δ`, both `L_actual ≤ L_old - (1 - ρ) * δ` and strict nonlinear
   decrease `L_actual < L_old` hold. -/
theorem damped_step {N dIn dOut : ℕ}
    (J : Rect N dIn) (R : Rect N dOut) (D : Rect dOut dIn)
    {μ : ℝ} (hμ : 0 < μ)
    (hne : (J.transpose * J + μ • (1 : Rect dIn dIn)) * D.transpose = J.transpose * R) :
    let L_old : ℝ := frobSqRect R
    let L_lin : ℝ := frobSqRect (R - J * D.transpose)
    let δ : ℝ := frobSqRect (J * D.transpose) + 2 * μ * frobSqRect D
    L_old - L_lin = δ ∧
    0 ≤ δ ∧
    (D ≠ 0 → 0 < δ) ∧
    (∀ {L_actual ρ : ℝ}, 0 < δ → ρ < 1 → L_actual ≤ L_lin + ρ * δ →
      L_actual ≤ L_old - (1 - ρ) * δ ∧ L_actual < L_old) := by
  intro L_old L_lin δ
  have hfb := feedback_drop J R D hμ hne
  have hdrop : L_old - L_lin = δ := hfb.1
  have hnn : 0 ≤ δ := add_nonneg (frobSqRect_nonneg _)
    (mul_nonneg (by linarith) (frobSqRect_nonneg _))
  have hpos : D ≠ 0 → 0 < δ := by
    intro hD
    have hDpos : 0 < frobSqRect D :=
      lt_of_le_of_ne (frobSqRect_nonneg D) (Ne.symm fun h0 =>
        hD ((frobSqRect_eq_zero_iff_v73 D).mp h0))
    have hJnn : 0 ≤ frobSqRect (J * D.transpose) := frobSqRect_nonneg _
    dsimp only [δ]
    nlinarith
  refine ⟨hdrop, hnn, hpos, fun {L_actual ρ} hδ hρ hact => ?_⟩
  have hlin_eq : L_lin = L_old - δ := by linarith
  have hbound : L_actual ≤ L_old - (1 - ρ) * δ := by
    rw [hlin_eq] at hact
    linarith
  have hstrict : L_actual < L_old := by
    have hprod : 0 < (1 - ρ) * δ := mul_pos (sub_pos.mpr hρ) hδ
    linarith
  exact ⟨hbound, hstrict⟩

end

end Chord.V73
