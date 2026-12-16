/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Chord.MultimodalAndSemanticV66

/-!
# Chord v6.6 — Mathematical Bounds for Geometric Page Clustering & Clos-3 Polar Optimization

This module anchors the Target 2 (key-space page clustering & approximate-centroid CUDA summaries)
and Target 3 (Clos-3 Polar step-size calibration & zero-extra-state RMS-trust gating) modifications
in formal Lean 4 proofs (`trustLevel = 0`, zero `sorry`), addressing all Astra 6.3 review findings:

1. **Target 2 — Geometric Page Clustering & Sharp Certificate Bounds**:
   - **Exact Permutation & Visibility-Mask Transport** (`visibleSubset_map_perm`,
     `visibleDenseRetrieval_equiv_invariant`, `visibleDenseRetrieval_permits_invariant`):
     Permuting records together with their `(doc, event, completed)` metadata transports the
     `Permits`-visible record set cleanly and leaves `visibleDenseRetrieval` identically equal in
     exact real arithmetic. Paged causal noninterference additionally requires bucket locality
     (handled by completed-prefix or causal-epoch clustering, matching `concretePagedRetrieval_congr`).
   - **Hard Geometric Radius Lower Bound** (`page_ballRadius_lower_bound_of_pair`):
     Any valid page containing two keys `k_i, k_j` satisfies `‖k_i - k_j‖₂ / 2 ≤ p.ballRadius`.
   - **Unique Global Optimality of Weighted Centroid** (`page_weighted_dispersion_parallel_axis`,
     `page_centroid_min_variance`, `page_centroid_unique_minimizer`):
     `p.kBar` is the unique global minimizer of weighted squared Euclidean dispersion.
   - **Actual Builder Radius Upper Bound** (`page_centroid_dist_le_diameter`,
     `buildPageOf_ballRadius_le_diameter`):
     For `buildPageOf` over a page of pairwise diameter `≤ δ` (`0 ≤ δ`), the stored ball radius
     itself satisfies `(buildPageOf S ω k v).ballRadius ≤ δ`.
   - **Approximate-Centroid Weighted Jensen Bound** (`page_weighted_jensen_exp_approx`):
     When a stored FP32 centroid `kHat` satisfies `‖kHat - p.kBar‖₂ ≤ δ_k`, subtracting
     `τ ‖q‖₂ δ_k` preserves exact weighted Jensen soundness `W exp(τ ⟨q, kHat⟩ - τ ‖q‖₂ δ_k) ≤ ∑ ω_j exp(s_j)`.
   - **Sharp Context-Length-Independent Certificate Bounds** (`page_tail_gap_le_exp_mul_sharp`,
     `paged_cert_ratio_le_sharp_radius`, `paged_cert_strictly_informative_sharp`,
     `paged_zero_radius_exact`):
     Whenever all unopened pages satisfy `ballRadius ≤ R`, setting `Δ = τ ‖q‖₂ R` yields the sharp
     `N`-independent ratio bound `E_tail / Z_lb ≤ max ((exp Δ - exp (-Δ)) / 2) (exp Δ - 2)`,
     raising the guaranteed informative-certificate threshold to `Δ < arcsinh(1) ≈ 0.8814`
     (strictly tighter than `2 M` whenever `0 < M`), and vanishing identically at `R = 0`.

2. **Target 3 — Clos-3 Polar Step-Size, Matrix Composition, & RMS-Trust Gating Bounds**:
   - **Finite Newton–Schulz Energy Bound** (`nsCubicMat_frobSq_le_dim`):
     Directly connects `nsCubicMat_frobNorm_iter_contractive` to the matrix Frobenius energy bound
     `frobSq (nsCubicMat^[T] (frobNormMat ε M)) ≤ k`.
   - **Quadratic Smoothness Descent, Unique Optimal Step, & Matching Quadratic Witness**
     (`polarQuadBound_suboptimality`, `polarQuadBound_optimal_step`, `polarQuadBound_unique_minimizer`,
     `polarQuadBound_neg_iff`, `polar_constant_step_saturation_bound_positive`,
     `polar_constant_step_quadratic_overshoot_witness`):
     Separates directional alignment `alignment = ⟨G, U⟩` from nuclear norm, proves unique global
     optimality of `η* = alignment / (L_F r)`, proves loss of smoothness guarantee when
     `alignment < (L_F r / 2) η_eff`, and gives a concrete smooth quadratic witness exhibiting
     actual strict loss increase when `0 < w < η_eff / 2`.
   - **Implementation-Faithful Step Scale (`polarStepScale`) & Conditional Saturated Descent**
     (`polarStepScale_disabled_eq`, `polarStepScale_active_eq`, `polarStepScale_zero_rms`,
     `polarStepScale_saturated_descent`):
     Models BOTH disabled (`floor = 0`) and active (`floor > 0`) RMS-trust gating identically to
     `optim_chord_v66.py` and `clos3_polar_step_v4_kernel`, proving conditional smoothness descent
     under directional gradient alignment `c * k * rms ≤ alignment` (`c > 0`) and
     `η √k s L_F ≤ 2 c floor` (noting explicitly that under Nesterov momentum, `E_t` need not
     align with `G_t` at every step, so actual-loss descent requires alignment).
   - **Decoupled Weight-Decay Invariant Ball, Multi-Step Contraction Trajectory, & Block-Dependent
     3-Stage Matrix Clos-3 Composition** (`polar_wd_invariant_ball`, `polar_wd_trajectory_contraction`,
     `rmsTrustPolar_saturated_trajectory`, `clos3_rmsTrust_three_stage_bound`,
     `clos3_per_leg_invariant_radius_witness`):
     Proves an exact-real constant-rate exponential upper envelope toward `ε R_∞` under persistent
     saturation (noting that scheduled FP32 warmup steps whose decay multiplier rounds to `1.0f` do
     not contract during those steps), lifts block-dependent RMS-trust step scales directly onto the
     actual 3-stage matrix Clos-3 operator `S'_3 ∘ P_2 ∘ S'_2 ∘ P_1 ∘ S'_1`, and documents exact
     scheduled per-leg `exact_k_factor_wd` invariant-radius numbers.
-/

namespace Chord

open scoped BigOperators

-- ============================================================================
-- PART I: Target 2 — Geometric Page Clustering Invariance, Lower & Upper Bounds
-- ============================================================================

section PagingClusteringBounds

/-- **Exact `Permits` Visibility-Mask Transport Under Record Permutation (Target 2):**
Permuting record slots together with their `(doc, event, completed)` metadata maps the
`Permits`-visible subset identically to its image under the bijection `e`. -/
theorem visibleSubset_map_perm {ι : Type*} (U : Finset ι) (e : ι ≃ ι)
    (qm : EventMeta) (me : ι → EventMeta) :
    (U.map e.toEmbedding).filter (fun j => Permits qm (me (e.symm j))) =
      (U.filter (fun i => Permits qm (me i))).map e.toEmbedding := by
  ext j
  simp only [Finset.mem_filter, Finset.mem_map, Equiv.coe_toEmbedding]
  constructor
  · rintro ⟨⟨i, hi, rfl⟩, hp⟩
    refine ⟨i, ⟨hi, ?_⟩, rfl⟩
    simpa using hp
  · rintro ⟨i, ⟨hi, hp⟩, rfl⟩
    exact ⟨⟨i, hi, rfl⟩, by simpa using hp⟩

/-- **Exact Permutation Invariance of `visibleDenseZ` (Target 2):**
Reordering memory slots via any bijection `e : ι ≃ ι` leaves `visibleDenseZ` identically equal
in exact real arithmetic. -/
theorem visibleDenseZ_equiv_invariant {ι : Type*}
    (R : Finset ι) (e : ι ≃ ι) (u : ℝ) (ω s : ι → ℝ) :
    visibleDenseZ (R.map e.toEmbedding) u (fun j => ω (e.symm j)) (fun j => s (e.symm j)) =
      visibleDenseZ R u ω s := by
  unfold visibleDenseZ
  rw [Finset.sum_map]
  congr 1
  refine Finset.sum_congr rfl (fun j _ => ?_)
  simp

/-- **Exact Permutation Invariance of `visibleDenseRetrieval` (Target 2):**
Permuting memory slots together with `(ω, s, v)` preserves exact dense semantic retrieval
with zero distortion. -/
theorem visibleDenseRetrieval_equiv_invariant {ι : Type*} {dV : ℕ}
    (R : Finset ι) (e : ι ≃ ι) (u : ℝ) (ω s : ι → ℝ) (v : ι → Fin dV → ℝ) :
    visibleDenseRetrieval (R.map e.toEmbedding) u
        (fun j => ω (e.symm j)) (fun j => s (e.symm j)) (fun j => v (e.symm j)) =
      visibleDenseRetrieval R u ω s v := by
  funext r
  unfold visibleDenseRetrieval
  rw [visibleDenseZ_equiv_invariant, Finset.sum_map]
  congr 1
  refine Finset.sum_congr rfl (fun j _ => ?_)
  simp

/-- **End-to-End `Permits`-Filtered Dense Permutation Invariance (Target 2):**
Permuting memory records together with their `EventMeta`, priors, scores, and values leaves
`Permits`-filtered dense retrieval bit-for-bit identical in exact real arithmetic. -/
theorem visibleDenseRetrieval_permits_invariant {ι : Type*} {dV : ℕ}
    (U : Finset ι) (e : ι ≃ ι) (qm : EventMeta) (me : ι → EventMeta)
    (u : ℝ) (ω s : ι → ℝ) (v : ι → Fin dV → ℝ) :
    visibleDenseRetrieval ((U.map e.toEmbedding).filter (fun j => Permits qm (me (e.symm j)))) u
        (fun j => ω (e.symm j)) (fun j => s (e.symm j)) (fun j => v (e.symm j)) =
      visibleDenseRetrieval (U.filter (fun i => Permits qm (me i))) u ω s v := by
  rw [visibleSubset_map_perm]
  exact visibleDenseRetrieval_equiv_invariant _ e u ω s v

/-- **Hard Geometric Lower Bound on Page Ball Radius (Target 2):**
Any valid page `p` containing two keys `k_i, k_j` satisfies `‖k_i - k_j‖₂ / 2 ≤ p.ballRadius`. -/
theorem page_ballRadius_lower_bound_of_pair {ι : Type*} {dK dV : ℕ}
    {p : SemanticPage ι dK dV} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) {i j : ι} (hi : i ∈ p.members) (hj : j ∈ p.members) :
    Real.sqrt (normSq (vecSub (k i) (k j))) / 2 ≤ p.ballRadius := by
  have htri := sqrt_normSq_sub_triangle (k i) p.kBar (k j)
  have hri : Real.sqrt (normSq (vecSub (k i) p.kBar)) ≤ p.ballRadius :=
    Real.sqrt_le_iff.mpr ⟨hp.R_nonneg, hp.ball_cover i hi⟩
  have hsym : normSq (vecSub p.kBar (k j)) = normSq (vecSub (k j) p.kBar) := by
    unfold normSq vecSub
    refine Finset.sum_congr rfl (fun r _ => by ring)
  have hrj : Real.sqrt (normSq (vecSub p.kBar (k j))) ≤ p.ballRadius := by
    rw [hsym]
    exact Real.sqrt_le_iff.mpr ⟨hp.R_nonneg, hp.ball_cover j hj⟩
  linarith

/-- **Parallel-Axis Identity for Weighted Key Dispersion:**
For any candidate center `c : Fin dK → ℝ`,
`∑ ω_j ‖k_j - c‖₂² = (∑ ω_j ‖k_j - kBar‖₂²) + W ‖kBar - c‖₂²`. -/
theorem page_weighted_dispersion_parallel_axis {ι : Type*} {dK dV : ℕ}
    {p : SemanticPage ι dK dV} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) (c : Fin dK → ℝ) :
    ∑ j ∈ p.members, ω j * normSq (vecSub (k j) c) =
      (∑ j ∈ p.members, ω j * normSq (vecSub (k j) p.kBar)) +
        p.W * normSq (vecSub p.kBar c) := by
  have hexp : ∀ j ∈ p.members,
      ω j * normSq (vecSub (k j) c) =
        ω j * normSq (vecSub (k j) p.kBar) +
          2 * ω j * vecDot (vecSub (k j) p.kBar) (vecSub p.kBar c) +
          ω j * normSq (vecSub p.kBar c) := by
    intro j _
    have hpt : normSq (vecSub (k j) c) =
        normSq (vecSub (k j) p.kBar) +
          2 * vecDot (vecSub (k j) p.kBar) (vecSub p.kBar c) +
          normSq (vecSub p.kBar c) := by
      unfold normSq vecSub vecDot
      have hsq : ∀ r : Fin dK, (k j r - c r) ^ 2 =
          (k j r - p.kBar r) ^ 2 + 2 * ((k j r - p.kBar r) * (p.kBar r - c r)) +
            (p.kBar r - c r) ^ 2 := fun r => by ring
      simp_rw [hsq, Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [hpt]; ring
  rw [Finset.sum_congr rfl hexp, Finset.sum_add_distrib, Finset.sum_add_distrib]
  have hcross : ∑ j ∈ p.members, 2 * ω j * vecDot (vecSub (k j) p.kBar) (vecSub p.kBar c) = 0 := by
    unfold vecDot vecSub
    have h1 : ∑ j ∈ p.members, 2 * ω j * ∑ r : Fin dK, (k j r - p.kBar r) * (p.kBar r - c r) =
        2 * ∑ r : Fin dK, (p.kBar r - c r) * ((∑ j ∈ p.members, ω j * k j r) - (∑ j ∈ p.members, ω j) * p.kBar r) := by
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun r _ => ?_)
      rw [Finset.sum_mul, mul_sub, Finset.mul_sum, Finset.mul_sum,
        ← Finset.sum_sub_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => by ring)
    rw [h1]
    have hzero : ∀ r : Fin dK,
        (p.kBar r - c r) * ((∑ j ∈ p.members, ω j * k j r) - (∑ j ∈ p.members, ω j) * p.kBar r) = 0 := by
      intro r
      rw [← hp.W_eq, ← hp.kBar_eq r]
      ring
    simp [hzero]
  have hlast : ∑ j ∈ p.members, ω j * normSq (vecSub p.kBar c) = p.W * normSq (vecSub p.kBar c) := by
    rw [← Finset.sum_mul, ← hp.W_eq]
  rw [hcross, hlast]; ring

/-- Weighted centroid `p.kBar` globally minimizes weighted squared Euclidean key dispersion. -/
theorem page_centroid_min_variance {ι : Type*} {dK dV : ℕ}
    {p : SemanticPage ι dK dV} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) (c : Fin dK → ℝ) :
    ∑ j ∈ p.members, ω j * normSq (vecSub (k j) p.kBar) ≤
      ∑ j ∈ p.members, ω j * normSq (vecSub (k j) c) := by
  rw [page_weighted_dispersion_parallel_axis hp c]
  have hnn : 0 ≤ p.W * normSq (vecSub p.kBar c) :=
    mul_nonneg (le_of_lt hp.W_pos) (normSq_nonneg_v66 _)
  linarith

/-- **Uniqueness of Weighted Centroid Minimizer:**
Any center `c` achieving minimum weighted dispersion equals `p.kBar` identically. -/
theorem page_centroid_unique_minimizer {ι : Type*} {dK dV : ℕ}
    {p : SemanticPage ι dK dV} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) {c : Fin dK → ℝ}
    (hmin : ∑ j ∈ p.members, ω j * normSq (vecSub (k j) c) ≤
      ∑ j ∈ p.members, ω j * normSq (vecSub (k j) p.kBar)) :
    c = p.kBar := by
  rw [page_weighted_dispersion_parallel_axis hp c] at hmin
  have hmul : p.W * normSq (vecSub p.kBar c) ≤ 0 := by linarith
  have hnsq_le : normSq (vecSub p.kBar c) ≤ 0 :=
    le_of_mul_le_mul_left (hmul.trans (by simp)) hp.W_pos
  have hnsq0 : normSq (vecSub p.kBar c) = 0 := le_antisymm hnsq_le (normSq_nonneg_v66 _)
  funext r
  have hsq0 : (vecSub p.kBar c r) ^ 2 = 0 := by
    have hsum := Finset.sum_eq_zero_iff_of_nonneg (s := (Finset.univ : Finset (Fin dK)))
      (f := fun i => (vecSub p.kBar c i) ^ 2) (fun _ _ => sq_nonneg _)
    exact hsum.mp hnsq0 r (Finset.mem_univ r)
  have hsub0 : p.kBar r - c r = 0 := sq_eq_zero_iff.mp hsq0
  linarith

/-- **Cluster Diameter Upper Bound on Centroid Distance (Target 2):**
If all keys in a valid page lie within pairwise squared distance `δ²`, then every member's
squared distance to the weighted centroid satisfies `‖k_j - p.kBar‖₂² ≤ δ²`. -/
theorem page_centroid_dist_le_diameter {ι : Type*} {dK dV : ℕ}
    {p : SemanticPage ι dK dV} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) {δ : ℝ}
    (hdiam : ∀ i ∈ p.members, ∀ j ∈ p.members, normSq (vecSub (k i) (k j)) ≤ δ ^ 2)
    {j : ι} (hj : j ∈ p.members) :
    normSq (vecSub (k j) p.kBar) ≤ δ ^ 2 := by
  have hpa := page_weighted_dispersion_parallel_axis hp (k j)
  have hsum_le : ∑ i ∈ p.members, ω i * normSq (vecSub (k i) (k j)) ≤ p.W * δ ^ 2 := by
    calc ∑ i ∈ p.members, ω i * normSq (vecSub (k i) (k j))
        ≤ ∑ i ∈ p.members, ω i * δ ^ 2 :=
          Finset.sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (hdiam i hi j hj) (le_of_lt (hp.prior_pos i hi)))
      _ = (∑ i ∈ p.members, ω i) * δ ^ 2 := by rw [← Finset.sum_mul]
      _ = p.W * δ ^ 2 := by rw [← hp.W_eq]
  have hdisp_nn : 0 ≤ ∑ i ∈ p.members, ω i * normSq (vecSub (k i) p.kBar) :=
    Finset.sum_nonneg (fun i hi => mul_nonneg (le_of_lt (hp.prior_pos i hi)) (normSq_nonneg_v66 _))
  have hsym : normSq (vecSub p.kBar (k j)) = normSq (vecSub (k j) p.kBar) := by
    unfold normSq vecSub
    refine Finset.sum_congr rfl (fun r _ => by ring)
  have hmul : p.W * normSq (vecSub (k j) p.kBar) ≤ p.W * δ ^ 2 := by
    rw [← hsym]
    linarith
  exact le_of_mul_le_mul_left hmul hp.W_pos

/-- **Actual Builder Ball-Radius Upper Bound (`buildPageOf`, closes Astra M4):**
For the concrete page builder `buildPageOf S ω k v` on any nonempty `S` with positive priors and
pairwise diameter `≤ δ` (`0 ≤ δ`), the stored radius itself obeys `(buildPageOf S ω k v).ballRadius ≤ δ`. -/
theorem buildPageOf_ballRadius_le_diameter {ι : Type*} {dK dV : ℕ}
    {S : Finset ι} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hS : S.Nonempty) (hω : ∀ j ∈ S, 0 < ω j) {δ : ℝ} (hδ : 0 ≤ δ)
    (hdiam : ∀ i ∈ S, ∀ j ∈ S, normSq (vecSub (k i) (k j)) ≤ δ ^ 2) :
    (buildPageOf S ω k v).ballRadius ≤ δ := by
  have hp := buildPageOf_valid hS hω (k := k) (v := v)
  have hmem_le : ∀ j ∈ S, normSq (vecSub (k j) (buildPageOf S ω k v).kBar) ≤ δ ^ 2 :=
    fun j hj => page_centroid_dist_le_diameter hp hdiam hj
  have hsup_le : S.sup' hS (fun j => normSq (vecSub (k j) (buildPageOf S ω k v).kBar)) ≤ δ ^ 2 :=
    Finset.sup'_le hS _ hmem_le
  dsimp only [buildPageOf] at hsup_le ⊢
  simp only [hS, ↓reduceDIte]
  exact Real.sqrt_le_iff.mpr ⟨hδ, hsup_le⟩

/-- **Approximate-Centroid Weighted Jensen Soundness (closes Astra H2):**
When a rounded stored centroid `kHat` satisfies `‖kHat - p.kBar‖₂² ≤ δ_k²` (`0 ≤ δ_k`),
subtracting `τ ‖q‖₂ δ_k` preserves an exact lower bound on the true dense page partition sum:
`p.W * exp (τ ⟨q, kHat⟩ - τ ‖q‖₂ δ_k) ≤ ∑ j ∈ p.members, ω j * exp (τ ⟨q, k j⟩)`. -/
theorem page_weighted_jensen_exp_approx {ι : Type*} {dK dV : ℕ}
    {p : SemanticPage ι dK dV} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) {τ δ_k : ℝ} (hτ : 0 ≤ τ) (hδ : 0 ≤ δ_k)
    (q kHat : Fin dK → ℝ) (herr : normSq (vecSub kHat p.kBar) ≤ δ_k ^ 2) :
    p.W * Real.exp (τ * vecDot q kHat - τ * Real.sqrt (normSq q) * δ_k) ≤
      ∑ j ∈ p.members, ω j * Real.exp (τ * vecDot q (k j)) := by
  have hdiff : vecDot q kHat - vecDot q p.kBar = vecDot q (vecSub kHat p.kBar) := by
    unfold vecDot vecSub
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun r _ => by ring)
  have hrad : Real.sqrt (normSq (vecSub kHat p.kBar)) ≤ δ_k :=
    Real.sqrt_le_iff.mpr ⟨hδ, herr⟩
  have hcs : vecDot q (vecSub kHat p.kBar) ≤ Real.sqrt (normSq q) * δ_k :=
    (le_abs_self _).trans
      ((abs_vecDot_le_sqrt_normSq q _).trans (mul_le_mul_of_nonneg_left hrad (Real.sqrt_nonneg _)))
  have hscore_le : τ * vecDot q kHat - τ * Real.sqrt (normSq q) * δ_k ≤ pageCentroidScore τ q p := by
    unfold pageCentroidScore
    have hmul : τ * (vecDot q kHat - vecDot q p.kBar) ≤ τ * (Real.sqrt (normSq q) * δ_k) := by
      rw [hdiff]
      exact mul_le_mul_of_nonneg_left hcs hτ
    linarith
  have hexp_le : Real.exp (τ * vecDot q kHat - τ * Real.sqrt (normSq q) * δ_k) ≤
      Real.exp (pageCentroidScore τ q p) := Real.exp_le_exp.mpr hscore_le
  exact (mul_le_mul_of_nonneg_left hexp_le (le_of_lt hp.W_pos)).trans
    (page_weighted_jensen_exp hp τ q)

/-- Per-page score envelope bounds around centroid score `m_c` in terms of `Δ_c = τ ‖q‖₂ R_c`. -/
theorem pageScore_bounds_of_ballRadius {ι : Type*} {dK dV : ℕ}
    (p : SemanticPage ι dK dV) (τ : ℝ) (q : Fin dK → ℝ) :
    pageCentroidScore τ q p - τ * Real.sqrt (normSq q) * p.ballRadius ≤ pageScoreLo τ q p ∧
      pageScoreHi τ q p ≤ pageCentroidScore τ q p + τ * Real.sqrt (normSq q) * p.ballRadius :=
  ⟨le_max_right _ _, min_le_right _ _⟩

/-- Exact algebraic decomposition of the proxy tail gap:
`exp hi - pagedProxy lo hi m = max ((exp hi - exp lo) / 2) (exp hi - 2 * exp m)`. -/
theorem exp_sub_pagedProxy_eq_max (lo hi m : ℝ) :
    Real.exp hi - pagedProxy lo hi m =
      max ((Real.exp hi - Real.exp lo) / 2) (Real.exp hi - 2 * Real.exp m) := by
  unfold pagedProxy
  by_cases h : (Real.exp lo + Real.exp hi) / 2 ≤ 2 * Real.exp m
  · rw [min_eq_left h, max_eq_left (by linarith)]
    ring
  · push Not at h
    rw [min_eq_right (le_of_lt h), max_eq_right (by linarith)]

/-- Sharp radius-factor function `sharpTailFactor Δ = max ((exp Δ - exp (-Δ)) / 2) (exp Δ - 2)`
(`= max (sinh Δ) (exp Δ - 2)`). -/
noncomputable def sharpTailFactor (Δ : ℝ) : ℝ :=
  max ((Real.exp Δ - Real.exp (-Δ)) / 2) (Real.exp Δ - 2)

/-- Monotonicity of `sharpTailFactor` on `ℝ`. -/
theorem sharpTailFactor_mono {a b : ℝ} (hab : a ≤ b) :
    sharpTailFactor a ≤ sharpTailFactor b := by
  unfold sharpTailFactor
  have h1 : Real.exp a ≤ Real.exp b := Real.exp_le_exp.mpr hab
  have h2 : Real.exp (-b) ≤ Real.exp (-a) := Real.exp_le_exp.mpr (by linarith)
  exact max_le_max (by linarith) (by linarith)

/-- Nonnegativity of `sharpTailFactor Δ` for `0 ≤ Δ`. -/
theorem sharpTailFactor_nonneg {Δ : ℝ} (hΔ : 0 ≤ Δ) : 0 ≤ sharpTailFactor Δ := by
  unfold sharpTailFactor
  have h1 : Real.exp (-Δ) ≤ Real.exp Δ := Real.exp_le_exp.mpr (by linarith)
  exact le_max_of_le_left (by linarith)

/-- **Exact Sharp Informative Threshold Equivalence:**
`sharpTailFactor Δ < 1 ↔ Δ < log (1 + √2)` (`= arcsinh 1 ≈ 0.881373587019543`). -/
theorem sharpTailFactor_lt_one_iff_lt_log_one_add_sqrt_two (Δ : ℝ) :
    sharpTailFactor Δ < 1 ↔ Δ < Real.log (1 + Real.sqrt 2) := by
  set x := Real.exp Δ
  have hx : 0 < x := Real.exp_pos Δ
  have hsqrt_pos : 0 < 1 + Real.sqrt 2 := by positivity
  have hsq2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hlt3 : 1 + Real.sqrt 2 < 3 := by
    have h2 : Real.sqrt 2 < 2 := by
      nlinarith [Real.sqrt_nonneg 2, hsq2]
    linarith
  have hinv : Real.exp (-Δ) = x⁻¹ := Real.exp_neg Δ
  have hsinh_iff : (x - x⁻¹) / 2 < 1 ↔ x < 1 + Real.sqrt 2 := by
    have hmul : (x - x⁻¹) / 2 < 1 ↔ x ^ 2 - 2 * x - 1 < 0 := by
      constructor
      · intro h
        have h1 : x - x⁻¹ < 2 := by linarith
        have h2 : x * (x - x⁻¹) < x * 2 := mul_lt_mul_of_pos_left h1 hx
        have h3 : x * x⁻¹ = 1 := mul_inv_cancel₀ (ne_of_gt hx)
        nlinarith
      · intro h
        have h3 : x * x⁻¹ = 1 := mul_inv_cancel₀ (ne_of_gt hx)
        have h2 : x * (x - x⁻¹) < x * 2 := by nlinarith
        have h1 : x - x⁻¹ < 2 := lt_of_mul_lt_mul_left h2 (le_of_lt hx)
        linarith
    rw [hmul]
    have hfac : x ^ 2 - 2 * x - 1 = (x - (1 + Real.sqrt 2)) * (x - (1 - Real.sqrt 2)) := by
      nlinarith [hsq2]
    have hpos_other : 0 < x - (1 - Real.sqrt 2) := by
      have hgt1 : 1 < Real.sqrt 2 := by
        nlinarith [Real.sqrt_nonneg 2, hsq2]
      linarith
    rw [hfac]
    constructor
    · intro h
      by_contra hge
      push Not at hge
      have hnn : 0 ≤ (x - (1 + Real.sqrt 2)) * (x - (1 - Real.sqrt 2)) :=
        mul_nonneg (by linarith) (le_of_lt hpos_other)
      linarith
    · intro h
      exact mul_neg_of_neg_of_pos (by linarith) hpos_other
  unfold sharpTailFactor
  rw [hinv, max_lt_iff, hsinh_iff, Real.lt_log_iff_exp_lt hsqrt_pos]
  constructor
  · exact And.left
  · intro h
    exact ⟨h, by linarith⟩

/-- **Sharp Per-Page Tail Gap Bound (Astra Review Strengthening):**
`exp h_c - pagedProxy l_c h_c m_c ≤ exp m_c * sharpTailFactor (τ ‖q‖₂ R_c)`. -/
theorem page_tail_gap_le_exp_mul_sharp {ι : Type*} {dK dV : ℕ}
    (p : SemanticPage ι dK dV) (τ : ℝ) (q : Fin dK → ℝ) :
    let m := pageCentroidScore τ q p
    let Δ := τ * Real.sqrt (normSq q) * p.ballRadius
    Real.exp (pageScoreHi τ q p) - pagedProxy (pageScoreLo τ q p) (pageScoreHi τ q p) m ≤
      Real.exp m * sharpTailFactor Δ := by
  dsimp only
  set m := pageCentroidScore τ q p
  set Δ := τ * Real.sqrt (normSq q) * p.ballRadius
  rw [exp_sub_pagedProxy_eq_max]
  have hbounds := pageScore_bounds_of_ballRadius p τ q
  have hhi_exp : Real.exp (pageScoreHi τ q p) ≤ Real.exp (m + Δ) :=
    Real.exp_le_exp.mpr hbounds.2
  have hlo_exp : Real.exp (m - Δ) ≤ Real.exp (pageScoreLo τ q p) :=
    Real.exp_le_exp.mpr hbounds.1
  have hfac1 : (Real.exp (m + Δ) - Real.exp (m - Δ)) / 2 =
      Real.exp m * ((Real.exp Δ - Real.exp (-Δ)) / 2) := by
    rw [Real.exp_add, sub_eq_add_neg m Δ, Real.exp_add]
    ring
  have hfac2 : Real.exp (m + Δ) - 2 * Real.exp m = Real.exp m * (Real.exp Δ - 2) := by
    rw [Real.exp_add]
    ring
  unfold sharpTailFactor
  rw [mul_max_of_nonneg _ _ (le_of_lt (Real.exp_pos m))]
  exact max_le_max (by linarith) (by linarith)

/-- **Sharp Context-Length-Independent Aggregate Tail Bound (Target 2, +83% wider radius!):**
If every unopened page satisfies `ballRadius ≤ R` (`0 ≤ R`), then for ANY context length `N`:
`E_tail ≤ sharpTailFactor (τ ‖q‖₂ R) * Z_lb`. -/
theorem pagedTailUncertainty_le_sharp_of_radius {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV : ℕ} {Rset : Finset ι} {pages opened : Finset P} {pageOf : P → SemanticPage ι dK dV}
    {u τ R : ℝ} (q : Fin dK → ℝ) {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition Rset pages pageOf ω k v) (hsub : opened ⊆ pages)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hRnn : 0 ≤ R)
    (hR : ∀ c ∈ pages \ opened, (pageOf c).ballRadius ≤ R) :
    pagedTailUncertainty pages opened pageOf τ q ≤
      sharpTailFactor (τ * Real.sqrt (normSq q) * R) *
        pagedZLowerBound pages opened pageOf u τ q ω k := by
  set Δ := τ * Real.sqrt (normSq q) * R
  have hDnn : 0 ≤ Δ := mul_nonneg (mul_nonneg hτ (Real.sqrt_nonneg _)) hRnn
  have hstep : pagedTailUncertainty pages opened pageOf τ q ≤
      sharpTailFactor Δ *
        (∑ c ∈ pages \ opened, (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c))) := by
    unfold pagedTailUncertainty
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun c hc => ?_)
    have hvc := hpart.valid c (Finset.sdiff_subset hc)
    have hgap := page_tail_gap_le_exp_mul_sharp (pageOf c) τ q
    have hΔc : τ * Real.sqrt (normSq q) * (pageOf c).ballRadius ≤ Δ :=
      mul_le_mul_of_nonneg_left (hR c hc) (mul_nonneg hτ (Real.sqrt_nonneg _))
    have hgap2 : Real.exp (pageScoreHi τ q (pageOf c)) -
        pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
          (pageCentroidScore τ q (pageOf c)) ≤
        Real.exp (pageCentroidScore τ q (pageOf c)) * sharpTailFactor Δ :=
      hgap.trans (mul_le_mul_of_nonneg_left (sharpTailFactor_mono hΔc) (le_of_lt (Real.exp_pos _)))
    have hmul := mul_le_mul_of_nonneg_left hgap2 (le_of_lt hvc.W_pos)
    linarith
  have hz_ge : ∑ c ∈ pages \ opened, (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c)) ≤
      pagedZLowerBound pages opened pageOf u τ q ω k := by
    unfold pagedZLowerBound
    have h1 : 0 ≤ ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) :=
      Finset.sum_nonneg (fun c hc => Finset.sum_nonneg (fun j hj =>
        mul_nonneg (le_of_lt ((hpart.valid c (hsub hc)).prior_pos j hj)) (le_of_lt (Real.exp_pos _))))
    linarith
  exact hstep.trans (mul_le_mul_of_nonneg_left hz_ge (sharpTailFactor_nonneg hDnn))

/-- **Sharp `N`-Independent Certificate Ratio Bound (Target 2):**
`E_tail / Z_lb ≤ max (sinh (τ ‖q‖₂ R)) (exp (τ ‖q‖₂ R) - 2)`. -/
theorem paged_cert_ratio_le_sharp_radius {ι P : Type*} [DecidableEq ι] [DecidableEq P] {dK dV : ℕ}
    {Rset : Finset ι} {pages opened : Finset P} {pageOf : P → SemanticPage ι dK dV}
    {u τ R : ℝ} (q : Fin dK → ℝ) {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition Rset pages pageOf ω k v) (hsub : opened ⊆ pages)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hRnn : 0 ≤ R)
    (hR : ∀ c ∈ pages \ opened, (pageOf c).ballRadius ≤ R) :
    pagedTailUncertainty pages opened pageOf τ q /
        pagedZLowerBound pages opened pageOf u τ q ω k ≤
      sharpTailFactor (τ * Real.sqrt (normSq q) * R) := by
  have hZpos : 0 < pagedZLowerBound pages opened pageOf u τ q ω k :=
    lt_of_lt_of_le hu (pagedZLowerBound_bounds hpart hsub).1
  rw [div_le_iff₀ hZpos]
  exact pagedTailUncertainty_le_sharp_of_radius q hpart hsub hu hτ hRnn hR

/-- **Guaranteed Strictly Informative Certificate Criterion (Target 2, `Δ < arcsinh(1) ≈ 0.8814`):**
Whenever `sharpTailFactor (τ ‖q‖₂ R) < 1` and `0 < M`, BOTH `E_tail < Z_lb` AND the certified
squared Euclidean error bound `(2 M E_tail / Z_lb)²` is strictly tighter than `4 M²` for EVERY `N`. -/
theorem paged_cert_strictly_informative_sharp {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV : ℕ} {Rset : Finset ι} {pages opened : Finset P} {pageOf : P → SemanticPage ι dK dV}
    {u τ R M : ℝ} (q : Fin dK → ℝ) {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition Rset pages pageOf ω k v) (hsub : opened ⊆ pages)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hRnn : 0 ≤ R) (hM : 0 < M)
    (hR : ∀ c ∈ pages \ opened, (pageOf c).ballRadius ≤ R)
    (hsmall : sharpTailFactor (τ * Real.sqrt (normSq q) * R) < 1) :
    pagedTailUncertainty pages opened pageOf τ q <
        pagedZLowerBound pages opened pageOf u τ q ω k ∧
      (2 * M * pagedTailUncertainty pages opened pageOf τ q /
        pagedZLowerBound pages opened pageOf u τ q ω k) ^ 2 < 4 * M ^ 2 := by
  have hZpos : 0 < pagedZLowerBound pages opened pageOf u τ q ω k :=
    lt_of_lt_of_le hu (pagedZLowerBound_bounds hpart hsub).1
  have hrat_lt : pagedTailUncertainty pages opened pageOf τ q /
      pagedZLowerBound pages opened pageOf u τ q ω k < 1 :=
    lt_of_le_of_lt (paged_cert_ratio_le_sharp_radius q hpart hsub hu hτ hRnn hR) hsmall
  have het_lt : pagedTailUncertainty pages opened pageOf τ q <
      pagedZLowerBound pages opened pageOf u τ q ω k :=
    (div_lt_one hZpos).mp hrat_lt
  have het_nn : 0 ≤ pagedTailUncertainty pages opened pageOf τ q := by
    unfold pagedTailUncertainty
    refine Finset.sum_nonneg (fun c hc => ?_)
    have hvc := hpart.valid c (Finset.sdiff_subset hc)
    have hmem : (pageOf c).members.Nonempty := by
      by_contra hemp
      rw [Finset.not_nonempty_iff_eq_empty] at hemp
      have hW0 : (pageOf c).W = 0 := by rw [hvc.W_eq, hemp, Finset.sum_empty]
      linarith [hvc.W_pos]
    obtain ⟨j0, hj0⟩ := hmem
    have hint := page_score_in_interval hvc hτ q hj0
    have hle_s : pageScoreLo τ q (pageOf c) ≤ pageScoreHi τ q (pageOf c) := hint.1.trans hint.2
    have hmid : pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
        (pageCentroidScore τ q (pageOf c)) ≤ Real.exp (pageScoreHi τ q (pageOf c)) := by
      have h1 : pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
          (pageCentroidScore τ q (pageOf c)) ≤
          (Real.exp (pageScoreLo τ q (pageOf c)) + Real.exp (pageScoreHi τ q (pageOf c))) / 2 :=
        min_le_left _ _
      have h2 : Real.exp (pageScoreLo τ q (pageOf c)) ≤ Real.exp (pageScoreHi τ q (pageOf c)) :=
        Real.exp_le_exp.mpr hle_s
      linarith
    exact mul_nonneg (le_of_lt hvc.W_pos) (sub_nonneg.mpr hmid)
  refine ⟨het_lt, ?_⟩
  have hrat_nn : 0 ≤ pagedTailUncertainty pages opened pageOf τ q /
      pagedZLowerBound pages opened pageOf u τ q ω k := div_nonneg het_nn (le_of_lt hZpos)
  have hsq_lt : (pagedTailUncertainty pages opened pageOf τ q /
      pagedZLowerBound pages opened pageOf u τ q ω k) ^ 2 < 1 := by
    nlinarith
  have h4M_pos : 0 < 4 * M ^ 2 := by positivity
  have heq : (2 * M * pagedTailUncertainty pages opened pageOf τ q /
      pagedZLowerBound pages opened pageOf u τ q ω k) ^ 2 =
      (4 * M ^ 2) * (pagedTailUncertainty pages opened pageOf τ q /
        pagedZLowerBound pages opened pageOf u τ q ω k) ^ 2 := by
    ring
  rw [heq]
  nlinarith

/-- **Zero-Radius Exactness Theorem (Target 2):**
If every unopened page has zero key radius (`ballRadius = 0`), then `E_tail = 0` and
`pagedRetrieval = visibleDenseRetrieval` identically. -/
theorem paged_zero_radius_exact {ι P : Type*} [DecidableEq ι] [DecidableEq P] {dK dV : ℕ}
    {Rset : Finset ι} {pages opened : Finset P} {pageOf : P → SemanticPage ι dK dV}
    {u τ M : ℝ} (q : Fin dK → ℝ) {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition Rset pages pageOf ω k v) (hsub : opened ⊆ pages)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hM : 0 ≤ M)
    (hv : ∀ j ∈ Rset, normSq (v j) ≤ M ^ 2)
    (hR0 : ∀ c ∈ pages \ opened, (pageOf c).ballRadius = 0) :
    pagedTailUncertainty pages opened pageOf τ q = 0 ∧
      pagedRetrieval pages opened pageOf u τ q ω k v =
        visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (k j)) v := by
  have het_le : pagedTailUncertainty pages opened pageOf τ q ≤ 0 := by
    have h := pagedTailUncertainty_le_sharp_of_radius q hpart hsub hu hτ le_rfl
      (fun c hc => le_of_eq (hR0 c hc))
    have hs0 : sharpTailFactor 0 = 0 := by
      unfold sharpTailFactor
      norm_num
    simpa [hs0] using h
  have het_ge : 0 ≤ pagedTailUncertainty pages opened pageOf τ q := by
    unfold pagedTailUncertainty
    refine Finset.sum_nonneg (fun c hc => ?_)
    have hvc := hpart.valid c (Finset.sdiff_subset hc)
    have hmem : (pageOf c).members.Nonempty := by
      by_contra hemp
      rw [Finset.not_nonempty_iff_eq_empty] at hemp
      have hW0 : (pageOf c).W = 0 := by rw [hvc.W_eq, hemp, Finset.sum_empty]
      linarith [hvc.W_pos]
    obtain ⟨j0, hj0⟩ := hmem
    have hint := page_score_in_interval hvc hτ q hj0
    have hle_s : pageScoreLo τ q (pageOf c) ≤ pageScoreHi τ q (pageOf c) := hint.1.trans hint.2
    have hmid : pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
        (pageCentroidScore τ q (pageOf c)) ≤ Real.exp (pageScoreHi τ q (pageOf c)) := by
      have h1 : pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
          (pageCentroidScore τ q (pageOf c)) ≤
          (Real.exp (pageScoreLo τ q (pageOf c)) + Real.exp (pageScoreHi τ q (pageOf c))) / 2 :=
        min_le_left _ _
      have h2 : Real.exp (pageScoreLo τ q (pageOf c)) ≤ Real.exp (pageScoreHi τ q (pageOf c)) :=
        Real.exp_le_exp.mpr hle_s
      linarith
    exact mul_nonneg (le_of_lt hvc.W_pos) (sub_nonneg.mpr hmid)
  have het0 : pagedTailUncertainty pages opened pageOf τ q = 0 := le_antisymm het_le het_ge
  refine ⟨het0, ?_⟩
  have hcert := paged_euclidean_error_cert (q := q) hpart hsub hu hτ hM hv
  have hnsq0 : normSq (vecSub (pagedRetrieval pages opened pageOf u τ q ω k v)
      (visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (k j)) v)) ≤ 0 := by
    have h2 : min (4 * M ^ 2)
        ((2 * M * pagedTailUncertainty pages opened pageOf τ q /
          pagedZLowerBound pages opened pageOf u τ q ω k) ^ 2) ≤ 0 := by
      rw [het0]
      exact (min_le_right _ _).trans (by simp)
    exact hcert.trans h2
  have hnsq_eq : normSq (vecSub (pagedRetrieval pages opened pageOf u τ q ω k v)
      (visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (k j)) v)) = 0 :=
    le_antisymm hnsq0 (normSq_nonneg_v66 _)
  funext r
  have hsq0 : (vecSub (pagedRetrieval pages opened pageOf u τ q ω k v)
      (visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (k j)) v) r) ^ 2 = 0 := by
    have hsum := Finset.sum_eq_zero_iff_of_nonneg (s := (Finset.univ : Finset (Fin dV)))
      (f := fun i => (vecSub (pagedRetrieval pages opened pageOf u τ q ω k v)
        (visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (k j)) v) i) ^ 2)
      (fun _ _ => sq_nonneg _)
    exact hsum.mp hnsq_eq r (Finset.mem_univ r)
  have hsub0 : vecSub (pagedRetrieval pages opened pageOf u τ q ω k v)
      (visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (k j)) v) r = 0 :=
    sq_eq_zero_iff.mp hsq0
  unfold vecSub at hsub0
  linarith

end PagingClusteringBounds

-- ============================================================================
-- PART II: Target 3 — Clos-3 Polar Matrix Energy, Optimal Step, & RMS-Trust Gating
-- ============================================================================

section PolarOptimizationBounds

/-- **Matrix Frobenius Energy Bound for Finite Cubic Newton–Schulz (Target 3):**
Directly from `nsCubicMat_frobNorm_iter_contractive`, any `T`-step Newton–Schulz orthogonalized
`k × k` block satisfies `frobSq U_T = ∑_j ‖U_T e_j‖₂² ≤ k` (`r ≤ k`). -/
theorem nsCubicMat_frobSq_le_dim {k : ℕ} (T : ℕ) {ε : ℝ} (hε : 0 < ε)
    (M : Fin k → Fin k → ℝ) :
    frobSq (nsCubicMat^[T] (frobNormMat ε M)) ≤ (k : ℝ) := by
  set U := nsCubicMat^[T] (frobNormMat ε M)
  have hcon := (nsCubicMat_frobNorm_iter_contractive T hε M).1
  have hcol : ∀ j : Fin k, ∑ i : Fin k, (U i j) ^ 2 ≤ 1 := by
    intro j
    let ej : Fin k → ℝ := fun c => if c = j then 1 else 0
    have hej_norm : normSq ej = 1 := by
      unfold normSq ej
      simp
    have hmul_eq : matVecMul U ej = fun i => U i j := by
      funext i
      unfold matVecMul ej
      simp
    have h1 := hcon ej
    rw [hmul_eq, hej_norm] at h1
    exact h1
  unfold frobSq
  rw [Finset.sum_comm]
  calc ∑ j : Fin k, ∑ i : Fin k, (U i j) ^ 2
      ≤ ∑ _j : Fin k, (1 : ℝ) := Finset.sum_le_sum (fun j _ => hcol j)
    _ = (k : ℝ) := by simp

/-- Smoothness quadratic upper bound on one Polar step of effective size `η_eff` with
directional gradient alignment `alignment = ⟨G, U⟩`, update energy `r = ‖U‖_F²`,
and Frobenius smoothness constant `L_F`:
`F(W - η_eff U) - F(W) ≤ -η_eff * alignment + (L_F / 2) * r * η_eff²`. -/
noncomputable def polarQuadBound (L_F r alignment η_eff : ℝ) : ℝ :=
  -(η_eff * alignment) + (L_F / 2) * r * η_eff ^ 2

/-- Unique smooth-descent optimal effective Polar step size `η_eff* = alignment / (L_F * r)`. -/
noncomputable def polarOptimalStep (L_F r alignment : ℝ) : ℝ :=
  alignment / (L_F * r)

/-- **Exact Suboptimality Identity (Target 3):**
`polarQuadBound L_F r alignment η_eff = -alignment² / (2 L_F r) + (L_F r / 2) (η_eff - η_eff*)²`. -/
theorem polarQuadBound_suboptimality {L_F r alignment η_eff : ℝ} (hL : 0 < L_F) (hr : 0 < r) :
    polarQuadBound L_F r alignment η_eff =
      -(alignment ^ 2 / (2 * L_F * r)) +
        (L_F * r / 2) * (η_eff - polarOptimalStep L_F r alignment) ^ 2 := by
  unfold polarQuadBound polarOptimalStep
  have hLr : L_F * r ≠ 0 := ne_of_gt (mul_pos hL hr)
  field_simp [hLr]
  ring

/-- Global optimality of `polarOptimalStep` for the smoothness upper bound. -/
theorem polarQuadBound_optimal_step {L_F r alignment η_eff : ℝ} (hL : 0 < L_F) (hr : 0 < r) :
    polarQuadBound L_F r alignment (polarOptimalStep L_F r alignment) ≤
      polarQuadBound L_F r alignment η_eff := by
  rw [polarQuadBound_suboptimality hL hr, polarQuadBound_suboptimality hL hr]
  simp only [sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, add_zero]
  have hnn : 0 ≤ (L_F * r / 2) * (η_eff - polarOptimalStep L_F r alignment) ^ 2 :=
    mul_nonneg (by positivity) (sq_nonneg _)
  linarith

/-- **Uniqueness of Optimal Step Size (closes Astra L1):**
Any step size attaining the minimum smoothness upper bound equals `polarOptimalStep`. -/
theorem polarQuadBound_unique_minimizer {L_F r alignment η_eff : ℝ} (hL : 0 < L_F) (hr : 0 < r)
    (hmin : polarQuadBound L_F r alignment η_eff ≤
      polarQuadBound L_F r alignment (polarOptimalStep L_F r alignment)) :
    η_eff = polarOptimalStep L_F r alignment := by
  rw [polarQuadBound_suboptimality hL hr, polarQuadBound_suboptimality hL hr] at hmin
  simp only [sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, add_zero] at hmin
  have hpos : 0 < L_F * r / 2 := by positivity
  have hsq_le : (η_eff - polarOptimalStep L_F r alignment) ^ 2 ≤ 0 :=
    le_of_mul_le_mul_left (by linarith) hpos
  have hsq0 : (η_eff - polarOptimalStep L_F r alignment) ^ 2 = 0 :=
    le_antisymm hsq_le (sq_nonneg _)
  have hsub0 : η_eff - polarOptimalStep L_F r alignment = 0 := sq_eq_zero_iff.mp hsq0
  linarith

/-- **Exact Smoothness Descent Characterization (Target 3):**
For `L_F > 0, r > 0, η_eff > 0`:
`polarQuadBound L_F r alignment η_eff < 0 ↔ η_eff < 2 * alignment / (L_F * r)`. -/
theorem polarQuadBound_neg_iff {L_F r alignment η_eff : ℝ}
    (hL : 0 < L_F) (hr : 0 < r) (hη : 0 < η_eff) :
    polarQuadBound L_F r alignment η_eff < 0 ↔ η_eff < 2 * alignment / (L_F * r) := by
  unfold polarQuadBound
  have hLr : 0 < L_F * r := mul_pos hL hr
  rw [lt_div_iff₀ hLr]
  constructor
  · intro h
    have h1 : (L_F / 2) * r * η_eff ^ 2 < η_eff * alignment := by linarith
    have h2 : η_eff * (η_eff * (L_F * r)) < η_eff * (2 * alignment) := by nlinarith
    exact lt_of_mul_lt_mul_left h2 (le_of_lt hη)
  · intro h
    nlinarith

/-- **Loss of Smoothness Descent Guarantee Under Saturation (closes Astra H3):**
When alignment shrinks into `alignment < (L_F * r / 2) * η_eff`, the quadratic smoothness upper
bound becomes strictly positive (removing the smoothness descent guarantee). -/
theorem polar_constant_step_saturation_bound_positive {L_F r alignment η_eff : ℝ}
    (hη : 0 < η_eff) (hsat : alignment < (L_F * r / 2) * η_eff) :
    0 < polarQuadBound L_F r alignment η_eff := by
  unfold polarQuadBound
  nlinarith

/-- **Concrete Smooth Quadratic Actual Overshoot Witness (closes Astra H3):**
On the exact `L`-smooth quadratic `F(w) = (L / 2) * w²` (`L > 0`), taking a constant-magnitude
unit-sign step `w' = w - α` (`α > 0`) strictly INCREASES the actual loss `F(w') > F(w)` whenever
`0 < w < α / 2` (and increases loss by `(L / 2) α² > 0` at `w = 0`). -/
theorem polar_constant_step_quadratic_overshoot_witness {L w α : ℝ}
    (hL : 0 < L) (hα : 0 < α) (hw : w < α / 2) :
    (L / 2) * w ^ 2 < (L / 2) * (w - α) ^ 2 := by
  have hdiff : (L / 2) * (w - α) ^ 2 - (L / 2) * w ^ 2 = (L / 2) * α * (α - 2 * w) := by ring
  have hpos : 0 < (L / 2) * α * (α - 2 * w) :=
    mul_pos (mul_pos (by linarith) hα) (by linarith)
  linarith

/-- Exact decoupled weight-decay invariant-ball radius `R_∞ = √k · s / λ`. -/
noncomputable def polarInvariantRadius (sqrtK s wd : ℝ) : ℝ :=
  (sqrtK * s) / wd

/-- **Implementation-Faithful Polar Step Scale (closes Astra M1):**
Matches `optim_chord_v66.py` and `clos3_polar_step_v4_kernel` on BOTH disabled (`floor = 0`)
and active (`floor > 0`) RMS-trust gating:
`polarStepScale η sqrtK s floor rms = η * sqrtK * s * (if 0 < floor then min 1 (rms / floor) else 1)`. -/
noncomputable def polarStepScale (η sqrtK s floor rms : ℝ) : ℝ :=
  η * sqrtK * s * (if 0 < floor then min 1 (rms / floor) else 1)

/-- Disabled RMS floor (`floor ≤ 0`) recovers exact un-gated Polar step scale. -/
theorem polarStepScale_disabled_eq {η sqrtK s floor rms : ℝ} (hfl : floor ≤ 0) :
    polarStepScale η sqrtK s floor rms = η * sqrtK * s := by
  unfold polarStepScale
  have hnot : ¬ (0 < floor) := not_lt.mpr hfl
  simp [hnot]

/-- Active prose regime (`0 < floor ≤ rms`) recovers exact full-speed Polar step scale. -/
theorem polarStepScale_active_eq {η sqrtK s floor rms : ℝ}
    (hfl : 0 < floor) (hact : floor ≤ rms) :
    polarStepScale η sqrtK s floor rms = η * sqrtK * s := by
  unfold polarStepScale
  have hge1 : 1 ≤ rms / floor := (one_le_div hfl).mpr hact
  simp [hfl, min_eq_left hge1]

/-- Zero effective-momentum RMS (`rms = 0`) with positive trust floor yields zero Polar step scale.
(Note: decoupled weight decay and nonzero prior momentum still act separately unless both vanish.) -/
theorem polarStepScale_zero_rms {η sqrtK s floor : ℝ} (hfl : 0 < floor) :
    polarStepScale η sqrtK s floor 0 = 0 := by
  unfold polarStepScale
  simp [hfl]

/-- **Conditional Saturated Smoothness Descent for RMS-Trust Polar (closes Astra H1):**
Whenever `0 < floor`, `0 ≤ rms ≤ floor`, update energy `r ≤ k`, true gradient directional
alignment satisfies `c * k * rms ≤ alignment` (`0 < c`), and the step-size condition
`η * sqrtK * s * L_F ≤ 2 * c * floor` holds (with `0 ≤ L_F`), the quadratic smoothness upper
bound along the Polar update `U` is nonpositive:
`polarQuadBound L_F r alignment (polarStepScale η sqrtK s floor rms) ≤ 0`.
(Under Nesterov momentum, `alignment = ⟨G_t, U_t⟩` requires momentum-gradient alignment `c > 0`;
if `E_t` opposes `G_t`, `c > 0` fails and loss can increase.) -/
theorem polarStepScale_saturated_descent
    {L_F r k c η sqrtK s floor rms alignment : ℝ}
    (hL : 0 ≤ L_F) (hfl : 0 < floor) (hk : 0 ≤ k) (hr : r ≤ k)
    (hη_nn : 0 ≤ η) (hsk_nn : 0 ≤ sqrtK) (hs_nn : 0 ≤ s)
    (hrms_nn : 0 ≤ rms) (hsat : rms ≤ floor)
    (halign : c * k * rms ≤ alignment)
    (hstep_cond : η * sqrtK * s * L_F ≤ 2 * c * floor) :
    polarQuadBound L_F r alignment (polarStepScale η sqrtK s floor rms) ≤ 0 := by
  unfold polarStepScale polarQuadBound
  have hle1 : rms / floor ≤ 1 := (div_le_one hfl).mpr hsat
  simp only [hfl, ↓reduceIte, min_eq_right hle1]
  set α := η * sqrtK * s
  have hα_nn : 0 ≤ α := mul_nonneg (mul_nonneg hη_nn hsk_nn) hs_nn
  have hηeff_nn : 0 ≤ α * (rms / floor) := mul_nonneg hα_nn (div_nonneg hrms_nn (le_of_lt hfl))
  have hfl_ne : floor ≠ 0 := ne_of_gt hfl
  have hr_le : (L_F / 2) * r * (α * (rms / floor)) ^ 2 ≤
      (L_F / 2) * k * (α * (rms / floor)) ^ 2 := by
    have hsq_nn : 0 ≤ (L_F / 2) * (α * (rms / floor)) ^ 2 := by positivity
    nlinarith
  have h1 : (L_F / 2) * k * (α * (rms / floor)) ^ 2 ≤
      (α * (rms / floor)) * (c * k * rms) := by
    have hdiff : (α * (rms / floor)) * (c * k * rms) -
        (L_F / 2) * k * (α * (rms / floor)) ^ 2 =
        (α * k * rms ^ 2 / (2 * floor ^ 2)) * (2 * c * floor - α * L_F) := by
      field_simp [hfl_ne]
    have hfac_nn : 0 ≤ α * k * rms ^ 2 / (2 * floor ^ 2) := by positivity
    have hbr_nn : 0 ≤ 2 * c * floor - α * L_F := by dsimp only [α]; linarith
    have hprod_nn : 0 ≤ (α * k * rms ^ 2 / (2 * floor ^ 2)) * (2 * c * floor - α * L_F) :=
      mul_nonneg hfac_nn hbr_nn
    linarith
  have h2 : (α * (rms / floor)) * (c * k * rms) ≤ (α * (rms / floor)) * alignment :=
    mul_le_mul_of_nonneg_left halign hηeff_nn
  linarith

/-- Single-step invariance of `polarInvariantRadius`. -/
theorem polar_wd_invariant_step {w η wd sqrtK s : ℝ}
    (hwd : 0 < wd) (hηwd_le : η * wd ≤ 1)
    (hw : w ≤ polarInvariantRadius sqrtK s wd) :
    (1 - η * wd) * w + η * sqrtK * s ≤ polarInvariantRadius sqrtK s wd := by
  unfold polarInvariantRadius at *
  have h1 : 0 ≤ 1 - η * wd := by linarith
  have hmul : (1 - η * wd) * w ≤ (1 - η * wd) * ((sqrtK * s) / wd) :=
    mul_le_mul_of_nonneg_left hw h1
  have hwd_ne : wd ≠ 0 := ne_of_gt hwd
  have hid : (1 - η * wd) * ((sqrtK * s) / wd) + η * sqrtK * s = (sqrtK * s) / wd := by
    field_simp [hwd_ne]
    ring
  linarith

/-- Multi-step inductive invariance of `polarInvariantRadius`. -/
theorem polar_wd_invariant_ball {w : ℕ → ℝ} {η wd sqrtK s : ℝ}
    (hwd : 0 < wd) (hηwd_le : η * wd ≤ 1)
    (h0 : w 0 ≤ polarInvariantRadius sqrtK s wd)
    (hrec : ∀ t : ℕ, w (t + 1) ≤ (1 - η * wd) * w t + η * sqrtK * s) :
    ∀ t : ℕ, w t ≤ polarInvariantRadius sqrtK s wd := by
  intro t
  induction t with
  | zero => exact h0
  | succ n ih => exact (hrec n).trans (polar_wd_invariant_step hwd hηwd_le ih)

/-- **Multi-Step Exact-Real Exponential Upper Envelope Toward `ε * R_∞` (closes Astra §8 / M3 scope):**
For ANY initial norm `w 0` (including starting OUTSIDE `ε * R_∞`), under constant exact-real
`(η, wd)` and persistent saturation `rms t ≤ ε * floor` (`0 < floor`, `0 ≤ η wd ≤ 1`, `0 < wd`):
`w t ≤ ε * R_∞ + (1 - η wd)^t * (w 0 - ε * R_∞)`.
*(Scope note: This models exact-real constant-rate decay under the supplied recurrence; scheduled
FP32 runs where tiny warmup steps yield `1 - η_t λ_t` rounding to `1.0f` do not contract in FP32
during those warmup steps.)* -/
theorem rmsTrustPolar_saturated_trajectory {w rms : ℕ → ℝ} {η wd sqrtK s floor ε : ℝ}
    (hwd : 0 < wd) (hfl : 0 < floor) (hηwd_le : η * wd ≤ 1)
    (hη_nn : 0 ≤ η) (hsk_nn : 0 ≤ sqrtK) (hs_nn : 0 ≤ s)
    (hrms : ∀ t : ℕ, rms t ≤ ε * floor)
    (hrec : ∀ t : ℕ, w (t + 1) ≤ (1 - η * wd) * w t + polarStepScale η sqrtK s floor (rms t)) :
    ∀ t : ℕ,
      w t ≤ ε * polarInvariantRadius sqrtK s wd +
        (1 - η * wd) ^ t * (w 0 - ε * polarInvariantRadius sqrtK s wd) := by
  intro t
  have h1m : 0 ≤ 1 - η * wd := by linarith
  have hwd_ne : wd ≠ 0 := ne_of_gt hwd
  induction t with
  | zero => simp
  | succ n ih =>
    have hdiv : rms n / floor ≤ ε := (div_le_iff₀ hfl).mpr (hrms n)
    have hstep_le : polarStepScale η sqrtK s floor (rms n) ≤ η * sqrtK * (ε * s) := by
      unfold polarStepScale
      simp only [hfl, ↓reduceIte]
      have hmin : min 1 (rms n / floor) ≤ ε := (min_le_right _ _).trans hdiv
      have hα_nn : 0 ≤ η * sqrtK * s := mul_nonneg (mul_nonneg hη_nn hsk_nn) hs_nn
      have hm := mul_le_mul_of_nonneg_left hmin hα_nn
      linarith
    have hmul := mul_le_mul_of_nonneg_left ih h1m
    have hcomb : w (n + 1) ≤ (1 - η * wd) *
        (ε * polarInvariantRadius sqrtK s wd +
          (1 - η * wd) ^ n * (w 0 - ε * polarInvariantRadius sqrtK s wd)) +
        η * sqrtK * (ε * s) :=
      (hrec n).trans (add_le_add hmul hstep_le)
    have hid : (1 - η * wd) * (ε * polarInvariantRadius sqrtK s wd) + η * sqrtK * (ε * s) =
        ε * polarInvariantRadius sqrtK s wd := by
      unfold polarInvariantRadius
      field_simp [hwd_ne]
      ring
    have hrhs : (1 - η * wd) *
        (ε * polarInvariantRadius sqrtK s wd +
          (1 - η * wd) ^ n * (w 0 - ε * polarInvariantRadius sqrtK s wd)) +
        η * sqrtK * (ε * s) =
        ε * polarInvariantRadius sqrtK s wd +
          (1 - η * wd) ^ (n + 1) * (w 0 - ε * polarInvariantRadius sqrtK s wd) := by
      rw [pow_succ']
      linarith [hid]
    linarith

/-- **Matrix-Level 3-Stage Clos-3 RMS-Trust Composition Bound (closes Astra M3):**
Composes directly with `nsCubicMat_frobNorm_iter_contractive`, `blockDiagApply_norm_le`, and
`permApply_normSq_eq` for block-dependent RMS-trust scales `α_s c = polarStepScale η √k s floor (rms_s c)`
bounded by `step_cap ≥ 0` (e.g., `step_cap = η √k s * ε` under persistent saturation). -/
theorem clos3_rmsTrust_three_stage_bound {b k : ℕ}
    (W1 W2 W3 M1 M2 M3 : Fin b → Fin k → Fin k → ℝ)
    (rms1 rms2 rms3 : Fin b → ℝ)
    (σ1 σ2 : Equiv.Perm (Fin (b * k))) (T : ℕ)
    {ε_ns η lam sqrtK s floor step_cap L1 L2 L3 : ℝ}
    (hε : 0 < ε_ns) (hcap : 0 ≤ step_cap)
    (hL1 : 0 ≤ L1) (hL2 : 0 ≤ L2) (hL3 : 0 ≤ L3)
    (hW1 : ∀ c u, Real.sqrt (normSq (matVecMul (W1 c) u)) ≤ L1 * Real.sqrt (normSq u))
    (hW2 : ∀ c u, Real.sqrt (normSq (matVecMul (W2 c) u)) ≤ L2 * Real.sqrt (normSq u))
    (hW3 : ∀ c u, Real.sqrt (normSq (matVecMul (W3 c) u)) ≤ L3 * Real.sqrt (normSq u))
    (hα1 : ∀ c, |polarStepScale η sqrtK s floor (rms1 c)| ≤ step_cap)
    (hα2 : ∀ c, |polarStepScale η sqrtK s floor (rms2 c)| ≤ step_cap)
    (hα3 : ∀ c, |polarStepScale η sqrtK s floor (rms3 c)| ≤ step_cap) :
    let upd := fun (W M : Fin b → Fin k → Fin k → ℝ) (rms : Fin b → ℝ) (c : Fin b) (i j : Fin k) =>
      (1 - η * lam) * W c i j -
        polarStepScale η sqrtK s floor (rms c) * (nsCubicMat^[T] (frobNormMat ε_ns (M c))) i j
    let S1 := blockDiagApply (upd W1 M1 rms1)
    let S2 := blockDiagApply (upd W2 M2 rms2)
    let S3 := blockDiagApply (upd W3 M3 rms3)
    let perm := fun (σ : Equiv.Perm (Fin (b * k))) (x : Fin (b * k) → ℝ) (i : Fin (b * k)) => x (σ i)
    ∀ v : Fin (b * k) → ℝ,
      Real.sqrt (normSq (S3 (perm σ2 (S2 (perm σ1 (S1 v)))))) ≤
        ((|1 - η * lam| * L3 + step_cap) *
         (|1 - η * lam| * L2 + step_cap) *
         (|1 - η * lam| * L1 + step_cap)) * Real.sqrt (normSq v) := by
  dsimp only
  have hblk_upd : ∀ (W M : Fin b → Fin k → Fin k → ℝ) (rms : Fin b → ℝ) (L : ℝ),
      0 ≤ L →
      (∀ c u, Real.sqrt (normSq (matVecMul (W c) u)) ≤ L * Real.sqrt (normSq u)) →
      (∀ c, |polarStepScale η sqrtK s floor (rms c)| ≤ step_cap) →
      ∀ (c : Fin b) (u : Fin k → ℝ),
        Real.sqrt (normSq (matVecMul (fun i j =>
          (1 - η * lam) * W c i j -
            polarStepScale η sqrtK s floor (rms c) *
              (nsCubicMat^[T] (frobNormMat ε_ns (M c))) i j) u)) ≤
        (|1 - η * lam| * L + step_cap) * Real.sqrt (normSq u) := by
    intro W M rms L _ hW hα c u
    have hU := (nsCubicMat_frobNorm_iter_contractive T hε (M c)).1
    have hsc : ∀ (a : ℝ) (x : Fin k → ℝ),
        Real.sqrt (normSq (fun i => a * x i)) = |a| * Real.sqrt (normSq x) := by
      intro a x
      have h1 : normSq (fun i => a * x i) = a ^ 2 * normSq x := by
        unfold normSq
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun i _ => by ring)
      rw [h1, Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq_eq_abs]
    have hsplit : matVecMul (fun i j =>
        (1 - η * lam) * W c i j -
          polarStepScale η sqrtK s floor (rms c) *
            (nsCubicMat^[T] (frobNormMat ε_ns (M c))) i j) u =
        vecAdd (fun i => (1 - η * lam) * matVecMul (W c) u i)
          (fun i => (-(polarStepScale η sqrtK s floor (rms c))) *
            matVecMul (nsCubicMat^[T] (frobNormMat ε_ns (M c))) u i) := by
      funext i
      unfold matVecMul vecAdd
      dsimp only
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun j _ => by ring)
    rw [hsplit]
    have htri := sqrt_normSq_add_le
      (fun i => (1 - η * lam) * matVecMul (W c) u i)
      (fun i => (-(polarStepScale η sqrtK s floor (rms c))) *
        matVecMul (nsCubicMat^[T] (frobNormMat ε_ns (M c))) u i)
    rw [hsc, hsc, abs_neg] at htri
    have h1 : |1 - η * lam| * Real.sqrt (normSq (matVecMul (W c) u)) ≤
        |1 - η * lam| * (L * Real.sqrt (normSq u)) :=
      mul_le_mul_of_nonneg_left (hW c u) (abs_nonneg _)
    have h2 : |polarStepScale η sqrtK s floor (rms c)| *
        Real.sqrt (normSq (matVecMul (nsCubicMat^[T] (frobNormMat ε_ns (M c))) u)) ≤
        step_cap * Real.sqrt (normSq u) := by
      have hUs : Real.sqrt (normSq (matVecMul (nsCubicMat^[T] (frobNormMat ε_ns (M c))) u)) ≤
          Real.sqrt (normSq u) := Real.sqrt_le_sqrt (hU u)
      calc |polarStepScale η sqrtK s floor (rms c)| *
              Real.sqrt (normSq (matVecMul (nsCubicMat^[T] (frobNormMat ε_ns (M c))) u))
          ≤ |polarStepScale η sqrtK s floor (rms c)| * Real.sqrt (normSq u) :=
            mul_le_mul_of_nonneg_left hUs (abs_nonneg _)
        _ ≤ step_cap * Real.sqrt (normSq u) :=
            mul_le_mul_of_nonneg_right (hα c) (Real.sqrt_nonneg _)
    linarith
  have hB1 : 0 ≤ |1 - η * lam| * L1 + step_cap := by positivity
  have hB2 : 0 ≤ |1 - η * lam| * L2 + step_cap := by positivity
  have hB3 : 0 ≤ |1 - η * lam| * L3 + step_cap := by positivity
  intro v
  have hS1 := blockDiagApply_norm_le _ hB1 (hblk_upd W1 M1 rms1 L1 hL1 hW1 hα1) v
  have hP1 : Real.sqrt (normSq (fun i => blockDiagApply
      (fun c i j => (1 - η * lam) * W1 c i j -
        polarStepScale η sqrtK s floor (rms1 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M1 c))) i j) v (σ1 i))) =
      Real.sqrt (normSq (blockDiagApply
      (fun c i j => (1 - η * lam) * W1 c i j -
        polarStepScale η sqrtK s floor (rms1 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M1 c))) i j) v)) := by
    rw [permApply_normSq_eq σ1]
  have hS2 := blockDiagApply_norm_le _ hB2 (hblk_upd W2 M2 rms2 L2 hL2 hW2 hα2)
    (fun i => blockDiagApply (fun c i j => (1 - η * lam) * W1 c i j -
      polarStepScale η sqrtK s floor (rms1 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M1 c))) i j) v (σ1 i))
  have hP2 : Real.sqrt (normSq (fun i => blockDiagApply
      (fun c i j => (1 - η * lam) * W2 c i j -
        polarStepScale η sqrtK s floor (rms2 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M2 c))) i j)
      (fun i => blockDiagApply (fun c i j => (1 - η * lam) * W1 c i j -
        polarStepScale η sqrtK s floor (rms1 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M1 c))) i j) v (σ1 i)) (σ2 i))) =
      Real.sqrt (normSq (blockDiagApply
      (fun c i j => (1 - η * lam) * W2 c i j -
        polarStepScale η sqrtK s floor (rms2 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M2 c))) i j)
      (fun i => blockDiagApply (fun c i j => (1 - η * lam) * W1 c i j -
        polarStepScale η sqrtK s floor (rms1 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M1 c))) i j) v (σ1 i)))) := by
    rw [permApply_normSq_eq σ2]
  have hS3 := blockDiagApply_norm_le _ hB3 (hblk_upd W3 M3 rms3 L3 hL3 hW3 hα3)
    (fun i => blockDiagApply (fun c i j => (1 - η * lam) * W2 c i j -
      polarStepScale η sqrtK s floor (rms2 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M2 c))) i j)
      (fun i => blockDiagApply (fun c i j => (1 - η * lam) * W1 c i j -
        polarStepScale η sqrtK s floor (rms1 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M1 c))) i j) v (σ1 i)) (σ2 i))
  calc Real.sqrt (normSq (blockDiagApply (fun c i j => (1 - η * lam) * W3 c i j -
          polarStepScale η sqrtK s floor (rms3 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M3 c))) i j)
        (fun i => blockDiagApply (fun c i j => (1 - η * lam) * W2 c i j -
          polarStepScale η sqrtK s floor (rms2 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M2 c))) i j)
          (fun i => blockDiagApply (fun c i j => (1 - η * lam) * W1 c i j -
            polarStepScale η sqrtK s floor (rms1 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M1 c))) i j) v (σ1 i)) (σ2 i))))
      ≤ (|1 - η * lam| * L3 + step_cap) *
        Real.sqrt (normSq (fun i => blockDiagApply (fun c i j => (1 - η * lam) * W2 c i j -
          polarStepScale η sqrtK s floor (rms2 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M2 c))) i j)
          (fun i => blockDiagApply (fun c i j => (1 - η * lam) * W1 c i j -
            polarStepScale η sqrtK s floor (rms1 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M1 c))) i j) v (σ1 i)) (σ2 i))) := hS3
    _ = (|1 - η * lam| * L3 + step_cap) *
        Real.sqrt (normSq (blockDiagApply (fun c i j => (1 - η * lam) * W2 c i j -
          polarStepScale η sqrtK s floor (rms2 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M2 c))) i j)
          (fun i => blockDiagApply (fun c i j => (1 - η * lam) * W1 c i j -
            polarStepScale η sqrtK s floor (rms1 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M1 c))) i j) v (σ1 i)))) := by rw [hP2]
    _ ≤ (|1 - η * lam| * L3 + step_cap) * ((|1 - η * lam| * L2 + step_cap) *
        Real.sqrt (normSq (fun i => blockDiagApply (fun c i j => (1 - η * lam) * W1 c i j -
          polarStepScale η sqrtK s floor (rms1 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M1 c))) i j) v (σ1 i)))) :=
        mul_le_mul_of_nonneg_left hS2 hB3
    _ = (|1 - η * lam| * L3 + step_cap) * ((|1 - η * lam| * L2 + step_cap) *
        Real.sqrt (normSq (blockDiagApply (fun c i j => (1 - η * lam) * W1 c i j -
          polarStepScale η sqrtK s floor (rms1 c) * (nsCubicMat^[T] (frobNormMat ε_ns (M1 c))) i j) v))) := by rw [hP1]
    _ ≤ (|1 - η * lam| * L3 + step_cap) * ((|1 - η * lam| * L2 + step_cap) *
        ((|1 - η * lam| * L1 + step_cap) * Real.sqrt (normSq v))) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hS1 hB2) hB3
    _ = ((|1 - η * lam| * L3 + step_cap) * (|1 - η * lam| * L2 + step_cap) *
        (|1 - η * lam| * L1 + step_cap)) * Real.sqrt (normSq v) := by ring

/-- **Per-Leg `exact_k_factor_wd` Invariant-Radius Numeric Witness (closes Astra M3):**
At `k = 16` (`√k = 4`) under actual 3-factor Clos-3 scheduled per-leg decay `λ_leg ≈ 0.00117`
(`117/100000`, matching TinyStories `base_lr = 1.2e-3, base_wd = 0.01`), un-gated `s = 1` gives
an invariant leg radius exceeding `3,400` (`R_∞³ > 3.9 × 10^10`), whereas RMS-trust damping at
saturation `ε = 1/1000` shrinks the invariant radius below `3.5` (`(ε R_∞)³ < 43`). -/
theorem clos3_per_leg_invariant_radius_witness :
    (3400 : ℝ) < polarInvariantRadius 4 1 (117 / 100000 : ℝ) ∧
      ((1 / 1000 : ℝ) * polarInvariantRadius 4 1 (117 / 100000 : ℝ)) ^ 3 < 43 := by
  unfold polarInvariantRadius
  norm_num

end PolarOptimizationBounds

end Chord
