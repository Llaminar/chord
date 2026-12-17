/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/
import Chord.OptimizationAndPagingBoundsV66
import Chord.L1BIBOScanInvariance
import Chord.ClosMonarch
import Chord.ActiveComputeAndMoE
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.Analysis.InnerProductSpace.Spectrum

/-!
# Chord v6.7 — ATG Semantic Geometry, Strictly Linear Vision (`ChordVision`), & Unified Dual-Norm Optimizer (`ChordATGOptim`)

This module formalizes the mathematical foundations for Chord v6.7 at `trustLevel = 0`
(axioms `⊆ {propext, Classical.choice, Quot.sound}`, zero `sorry`/`admit`/`unsafe`),
integrating three mutually reinforcing Arithmetic Tensor Geometry (ATG) workstreams:

1. **Part I — Workstream A (Retrieval-Aware Semantic Geometry, Hierarchical Paging, & First-Order Page Moments):**
   - Sharp weighted centroid-radius interval `D / 2 ≤ R_ball ≤ (1 - α_min) D` (`≤ 15 D / 16` on
     16-record uniform pages), with explicit `buildPageOf.ballRadius` lower and upper sharpness witnesses.
   - Geometry-Aware Training compactness loss `L_compact`, dispersion-to-radius upper control,
     trivial collapse counterexample, sharp `1 / m` radial-projection Lipschitz coherence, and
     standalone payload-bounded Euclidean retrieval error certificate `fine_key_coherence_cert`.
   - Stored first-order covariance matrix `C_p = ∑_i ω_i v_i (k_i - c_p)ᵀ` (`pageFirstMomentApply_eq_cov_mul`)
     and `A_p^{(1)}(q) = e^{m_c}(V_p + τ C_p q)` with both all-`Δ` Taylor bound (`e^Δ - 1 - Δ`),
     page-level sharp `cosh Δ - 1` certificate (`page_firstOrderApprox_sharp_cosh_cert`), and
     `≤ (3/4) Δ²` factor comparison vs `sharpTailFactor` on `(0, 1]`.
   - Hierarchical semantic tree partition conservation and monotone Jensen lower-bound refinement.

2. **Part II — Workstream B (`ChordVision` v6.7 `V7`/`V8` + Unified 3-Tier Adaptive Visual Hierarchy):**
   - Exact rank obstruction (`rank(A) ≤ r`), sharp Frobenius/spectral lower bounds (`K - r ≤ ‖I - B‖_F²`,
     `1 ≤ ‖I - B‖₂`), and exact worst-address concentration `max min_i (U V)_{ii} = 1 / ⌈K / r⌉`
     for positive-kernel linear attention.
   - Exact 2D lattice hop (`H + W - 2`), radius-`r` depth (`⌈max(H-1, W-1)/r⌉`), 2-stage axial,
     and binary-fanin depth (`P ≤ 2^t`) lower bounds.
   - Normalized bidirectional separable exponential 2D scan `A_H(ρ_y) ⊗ A_W(ρ_x)`: associative-fold
     recurrence equivalence, exact finite normalization, exact unit BIBO gain on nonempty grids,
     exact tridiagonal inverse `T_n⁻¹`, full spatial rank `H · W = P`, strictly positive global
     receptive field, real eigenvalue inclusion in `(0, 1]` with `λ = 1` attainment for 1D `normBiLine`,
     rank-vs-uniform-mass impossibility, and flagship theorem `axial_linear_communication_optimal`
     (`C_min = 2H(W-1) + 2W(H-1)` attained exactly).
   - `ChordVision` `V7` block component bounds, `V8` centered-simplex spatial addressing, exact
     prior-weighted normalized attention-weight ratio (`page_resolution_tradeoff`), cross-tier
     `V8 → V7` key-discrepancy certificate (`cross_tier_v8_to_v7_discrepancy_cert`), and flagship
     3-tier adaptive controller theorem `visual_hierarchy_adaptive_refinement` composing independent
     `V8` coarse keys `kV8` & discrepancy radii `δ` across Global Summaries (`Tier 0`) → `V8` Coarse
     Spatial Pages (`Tier 1`) → `V7` Fine Contextual Patches (`Tier 2`) with finite termination
     (`≤ tiles.card`) and uniform certified error against a single exact `V7` target.

3. **Part III — AdamW-Free Unified Dual-Norm Optimizer (`ChordATGOptim` `O6`/`O7`/`O8`):**
   - Thin rectangular SVD constructed directly from self-adjoint spectral decomposition of `Aᵀ A`,
     canonical eigenbasis-independent partial Polar factor (`partialPolar_basis_independent`),
     exact spectral-nuclear & RMS-to-RMS operator duality, exact rowwise embedding / LM-head /
     tied-intersection (`tied_embedding_head_intersection`) / depthwise-filter / diagonal-`ℓ_∞` duality,
     and composite product-norm max-sum duality (`max_g n_g(Δ_g)/b_g ↔ ∑_g b_g n_g^*(E_g)`).
   - Rectangular cubic Newton-Schulz (`rectNS_cubic_singular_action`, conditioning bound
     `1/√(1+(r-1)κ²)`, finite-iteration alignment sandwich `‖E‖_F ≤ ⟨E, X_T⟩ ≤ ‖E‖_*`, exact
     `4 T m n min(m, n)` vs Clos-3 `42.67×–85.33×` FLOP ratio) and scalar quintic NS contraction.
   - Balanced 3-leg optimal budget `(g + B)^{1/3} - g^{1/3}`, unique capped soft-sign optimality &
     local contraction, projected temperature multiplicative step bound, momentum ascent witness,
     repaired `guarded_product_alignment` (`0 ≤ hEff g ≤ H`), **end-to-end composed optimizer theorem**
     `guarded_atg_optimizer_end_to_end_stationarity` (deriving `hstep` from actual `L_P`-smoothness,
     accept-or-restart updates, and unclipped Frobenius gradient bounds), universal decoupled WD
     invariant balls & scheduled trajectories, AMP unscale/skip abstractions, lossless storage lower
     bound (`lossless_slots`), and **explicitly separated** v6.6 implemented T2b baseline vs v6.7
     proposed replacement parameter, state-byte, and NS-FLOP witnesses.

4. **Part IV — Certified Low-Rank Page Moments (Workstream A4):**
   - Exact page storage economics (`lowRank_storage_crossover_iff`) and concrete `64×64, m=16`
     witnesses (`2,048` raw K/V vs `4,096` dense `C_p` vs `512`/`643` rank-4 and `1,024`/`1,155`
     rank-8, where `643`/`1,155` count all numerical summary metadata `(kBar, vSum, W_p, R_p, η_r)`
     required for unopened-page low-rank retrieval and certificate evaluation).
   - Zero-mean centroid algebraic rank cap `rank(C_p) ≤ min(dV, dK, m - 1)` with exact lossless
     `r ≥ m - 1` covariance factorization, plus page Frobenius norm bound `‖C_p‖_F ≤ W_p M_v R_p`.
   - Factored SVD truncation (`svdTruncateSet`, padded rectangular factors `B, Af`), universal
     threshold-selected `‖A‖_F / √(r + 1)` spectral-tail decay (`topR_svd_tail_le_frob_div_sqrt`),
     and Eckart–Young spectral optimality lower bound (`eckart_young_spectral_lower`).
   - Certified low-rank first-order page error (`page_lowRankFirstOrder_cert`), exact full-open
     recovery (`lowRankPagedRetrieval_full_exact`), flagship normalized multi-page retrieval
     certificate `paged_lowRankFirstOrder_retrieval_cert` (`(2 M_v E_cosh + τ ‖q‖₂ E_η) / Z^{(1)}`),
     and `2×2` matrix sharpness witness (`lowRank_truncation_term_sharp_witness`).

5. **Part V — Width-Scaling Optimizer Economics (Structured Semantic Head, Blockwise Polar, & Cadence-`K` Orthogonalisation):**
   - **§V.1 Structured Clos-3 Semantic-Head Projections:** Exact parameter count (`clos3SemanticHeadParams`),
     forward linear-projection MACs (`clos3SemanticHeadProjMACs` vs `denseSemanticHeadProjMACs`),
     reference cubic NS FLOPs (`clos3SemanticHeadNSFlops`, `v67ChartClos3SemTotalNSFlops`), exact
     asymptotic balanced Clos-3 work ratio `d / 3` (`4 T d³` vs `12 T d²` for both `d = s²` and
     `d = 2 s²`, strict speedup for `d > 3`), and concrete witnesses at `d = 256` (T2b actual
     `(Lq=1, Lr=13, Lf=256)` workload: `3,053.5M → 38.6M` semantic NS FLOPs, `> 8.5×` total NS cut,
     `459,528 → 90,888` semantic params, `18,874,368 → 4,694,016` proj MACs), `d = 1024` (`1024/3 > 341×`),
     and `d = 2048` (`2048/3 > 682×`).
   - **§V.2 Blockwise Polar Updates:** Exact `P × Q` block partition of `Rect (P * B) (Q * B)` via
     `finProdFinEquiv`, uniform spectral coupling `opNormRect Δ ≤ √(P Q) · max_blk_opNorm` with
     sharp equality witness (`blockwise_opNorm_coupling_sharp`), tighter block-`ℓ₂`-of-spectral
     global bound `opNormRect Δ ≤ √(∑_{p,q} ‖Δ_{p,q}‖₂²)` (`blockwise_opNorm_le_l2_spectral`),
     **ATG-optimal nuclear-weighted `ℓ₂`-of-spectral blockwise polar dual** (`α*_{p,q} = ‖E_{p,q}‖_* / √(∑ ‖E‖_*²)`,
     `blockwise_nuclear_l2_polar_optimal`, `blockwise_nuclear_l2_dominates_uniform`, attaining
     `√(∑ ‖E_{p,q}‖_*²) ≥ ‖E‖_F` over the unit block-`ℓ₂`-of-spectral ball and dominating uniform
     `1/√(PQ)` scaling by up to exact `√(PQ)×` on anisotropic block gradients via
     `blockwise_nuclear_l2_anisotropic_witness`), direct contrast with **Clos-3 block-diagonal legs**
     (`blockDiag_opNorm_eq_max`: exact `1×` coupling with ZERO cross-block inflation;
     `blockDiag_partialPolar_globally_optimal`: unrestricted optimality over ALL dense `opNormRect Δ ≤ 1`),
     and exact `min P Q` cubic NS FLOP ratio (`blockwise_ns_flops_speedup`, cutting `O(d³)` to `O(d² B)`
     for `min P Q > 1`).
   - **§V.3 Reduced-Frequency / Cadence-`K` Orthogonalisation:** Zero-NS off-cadence Frobenius fallback
     (`frobInner_rectFrobNormalize_self`, `frob_fallback_guard_feasible`), concrete cadence-`K`
     guarded trajectory (`cadenceGuardedGroupStep`, `cadenceProductTrajectory`), flagship end-to-end
     **genuine-gradient** every-step safeguarded descent and best-iterate `O(T^{-1/2})` stationarity
     theorem under two-sided smoothness (`cadence_guarded_atg_stationarity`), analytical cadence
     schedule bounds (`cadence_on_steps_card_exact`, `cadence_amortized_ns_work`), and **execution-linked**
     per-step/total NS FLOP sandwich tied directly to `cadenceProductTrajectory` guard outcomes
     (`cadenceExecStepNSFlops`, `cadence_exec_amortized_ns_work`: `⌈T/K⌉ · N_step ≤ ∑ W_t ≤ 2 ⌈T/K⌉ · N_step`
     with exact `0` NS FLOPs on every off-cadence step).
-/

namespace Chord
namespace V67

open scoped BigOperators

-- ============================================================================
-- PART I: Workstream A — Semantic Geometry, Hierarchical Paging, & First-Order Moments
-- ============================================================================

/-! ### I.1 Sharp Weighted Centroid Radius Interval (`D / 2 ≤ R_ball ≤ (1 - α_min) D`) -/

/-- Exact vector difference from a key `k_i` to the weighted page centroid `kBar` written as a
weighted sum over all other members `j ≠ i`. -/
theorem key_sub_centroid_eq_weighted_diffs {ι : Type*} [DecidableEq ι] {dK : ℕ}
    {S : Finset ι} {ω : ι → ℝ} {k : ι → Fin dK → ℝ}
    (hW : 0 < ∑ j ∈ S, ω j) (i : ι) (hi : i ∈ S) (c : Fin dK) :
    k i c - (∑ j ∈ S, ω j * k j c) / (∑ j ∈ S, ω j) =
      ∑ j ∈ S.erase i, (ω j / (∑ m ∈ S, ω m)) * (k i c - k j c) := by
  set W := ∑ m ∈ S, ω m
  have hWne : W ≠ 0 := ne_of_gt hW
  have hsplit : ∑ j ∈ S, ω j * (k i c - k j c) =
      W * k i c - ∑ j ∈ S, ω j * k j c := by
    calc ∑ j ∈ S, ω j * (k i c - k j c)
        = ∑ j ∈ S, (ω j * k i c - ω j * k j c) :=
          Finset.sum_congr rfl (fun j _ => by ring)
      _ = (∑ j ∈ S, ω j * k i c) - ∑ j ∈ S, ω j * k j c := by
          rw [Finset.sum_sub_distrib]
      _ = W * k i c - ∑ j ∈ S, ω j * k j c := by rw [← Finset.sum_mul]
  have herase : ∑ j ∈ S, ω j * (k i c - k j c) =
      ∑ j ∈ S.erase i, ω j * (k i c - k j c) := by
    rw [← Finset.add_sum_erase S (fun j => ω j * (k i c - k j c)) hi]
    simp
  have hdiv : ∑ j ∈ S.erase i, (ω j / W) * (k i c - k j c) =
      (∑ j ∈ S.erase i, ω j * (k i c - k j c)) / W := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl (fun j _ => by ring)
  rw [hdiv, ← herase, hsplit, sub_div, mul_div_cancel_left₀ _ hWne]

/-- **Sharp Centroid Radius Upper Bound (`R_ball ≤ (1 - α_min) D`):**
For any nonempty page with positive priors `ω_j > 0`, pairwise key diameter `D ≥ 0`, and
minimum normalized weight `α_min ≤ ω_i / W` for all `i ∈ S`, every member lies within Euclidean
distance `(1 - α_min) D` of the weighted centroid. For uniform 16-record pages this sharpens
`R_ball ≤ D` to `R_ball ≤ 15 D / 16`. -/
theorem centroid_dist_le_one_sub_minWeight_mul_diam {ι : Type*} {dK : ℕ}
    {S : Finset ι} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {D α_min : ℝ}
    (hω : ∀ j ∈ S, 0 < ω j) (hD : 0 ≤ D)
    (hdiam : ∀ i ∈ S, ∀ j ∈ S, Real.sqrt (normSq (vecSub (k i) (k j))) ≤ D)
    (hα : ∀ i ∈ S, α_min ≤ ω i / (∑ m ∈ S, ω m))
    (i : ι) (hi : i ∈ S) :
    let W := ∑ m ∈ S, ω m
    let kbar : Fin dK → ℝ := fun c => (∑ j ∈ S, ω j * k j c) / W
    Real.sqrt (normSq (vecSub (k i) kbar)) ≤ (1 - α_min) * D := by
  classical
  dsimp only
  set W := ∑ m ∈ S, ω m
  have hW : 0 < W := Finset.sum_pos hω ⟨i, hi⟩
  set kbar : Fin dK → ℝ := fun c => (∑ j ∈ S, ω j * k j c) / W
  have hvec : vecSub (k i) kbar =
      fun c => ∑ j ∈ S.erase i, (ω j / W) * vecSub (k i) (k j) c := by
    funext c
    unfold vecSub
    exact key_sub_centroid_eq_weighted_diffs hW i hi c
  rw [hvec]
  have htri : ∀ (T : Finset ι),
      (∀ j ∈ T, 0 ≤ ω j / W) →
      Real.sqrt (normSq (fun c => ∑ j ∈ T, (ω j / W) * vecSub (k i) (k j) c)) ≤
        ∑ j ∈ T, (ω j / W) * Real.sqrt (normSq (vecSub (k i) (k j))) := by
    intro T
    induction T using Finset.induction_on with
    | empty =>
      intro _
      simp [normSq]
    | @insert a T ha ih =>
      intro hnn
      have hsplit : (fun c => ∑ j ∈ insert a T, (ω j / W) * vecSub (k i) (k j) c) =
          vecAdd (fun c => (ω a / W) * vecSub (k i) (k a) c)
            (fun c => ∑ j ∈ T, (ω j / W) * vecSub (k i) (k j) c) := by
        funext c
        simp [vecAdd, Finset.sum_insert ha]
      rw [hsplit, Finset.sum_insert ha]
      have h1 := sqrt_normSq_add_le
        (fun c => (ω a / W) * vecSub (k i) (k a) c)
        (fun c => ∑ j ∈ T, (ω j / W) * vecSub (k i) (k j) c)
      have ha_nn : 0 ≤ ω a / W := hnn a (Finset.mem_insert_self a T)
      have hsc : Real.sqrt (normSq (fun c => (ω a / W) * vecSub (k i) (k a) c)) =
          (ω a / W) * Real.sqrt (normSq (vecSub (k i) (k a))) := by
        have hsq : normSq (fun c => (ω a / W) * vecSub (k i) (k a) c) =
            (ω a / W) ^ 2 * normSq (vecSub (k i) (k a)) := by
          unfold normSq
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun c _ => by ring)
        rw [hsq, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq ha_nn]
      rw [hsc] at h1
      have hT := ih (fun j hj => hnn j (Finset.mem_insert_of_mem hj))
      linarith
  have hnn_erase : ∀ j ∈ S.erase i, 0 ≤ ω j / W :=
    fun j hj => div_nonneg (le_of_lt (hω j (Finset.mem_of_mem_erase hj))) (le_of_lt hW)
  have hstep1 := htri (S.erase i) hnn_erase
  have hstep2 : ∑ j ∈ S.erase i, (ω j / W) * Real.sqrt (normSq (vecSub (k i) (k j))) ≤
      ∑ j ∈ S.erase i, (ω j / W) * D := by
    refine Finset.sum_le_sum (fun j hj => ?_)
    exact mul_le_mul_of_nonneg_left (hdiam i hi j (Finset.mem_of_mem_erase hj)) (hnn_erase j hj)
  have hsum_w : ∑ j ∈ S.erase i, (ω j / W) = 1 - ω i / W := by
    have htot : ∑ j ∈ S, (ω j / W) = 1 := by
      rw [← Finset.sum_div, div_self (ne_of_gt hW)]
    rw [← Finset.add_sum_erase S (fun j => ω j / W) hi] at htot
    linarith
  have hstep3 : ∑ j ∈ S.erase i, (ω j / W) * D = (1 - ω i / W) * D := by
    rw [← Finset.sum_mul, hsum_w]
  have hstep4 : (1 - ω i / W) * D ≤ (1 - α_min) * D := by
    have hαi := hα i hi
    exact mul_le_mul_of_nonneg_right (by linarith) hD
  exact hstep1.trans (hstep2.trans (by linarith))

/-- **Sharp Centroid-Radius Interval for Actual `buildPageOf` (`D / 2 ≤ R_ball ≤ (1 - α_min) D`):**
Simultaneously certifies both the lower bound `D / 2` (from any pair at distance `D`) and the
tightened upper bound `(1 - α_min) D` for `buildPageOf`. -/
theorem centroid_radius_sharp_interval {ι : Type*} {dK dV : ℕ}
    {S : Finset ι} (hS : S.Nonempty) {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {D α_min : ℝ} (hω : ∀ i ∈ S, 0 < ω i) (hD : 0 ≤ D)
    (hdiam : ∀ i ∈ S, ∀ j ∈ S, Real.sqrt (normSq (vecSub (k i) (k j))) ≤ D)
    (hα : ∀ i ∈ S, α_min ≤ ω i / (∑ m ∈ S, ω m))
    (i₀ j₀ : ι) (hi₀ : i₀ ∈ S) (hj₀ : j₀ ∈ S)
    (hpair : D ≤ Real.sqrt (normSq (vecSub (k i₀) (k j₀)))) :
    let p := buildPageOf S ω k v
    D / 2 ≤ p.ballRadius ∧ p.ballRadius ≤ (1 - α_min) * D := by
  dsimp only
  set p := buildPageOf S ω k v
  have hpv : PageValid p ω k v := buildPageOf_valid hS hω
  constructor
  · have hlow := page_ballRadius_lower_bound_of_pair hpv hi₀ hj₀
    linarith
  · have hR_eq : p.ballRadius =
        Real.sqrt (S.sup' hS (fun i => normSq (vecSub (k i) p.kBar))) := by
      simp [p, buildPageOf, hS]
    rw [hR_eq]
    have h1m_nn : 0 ≤ (1 - α_min) * D := by
      have hα_le1 : α_min ≤ 1 := by
        have ⟨i1, hi1⟩ := hS
        have hW : 0 < ∑ m ∈ S, ω m := Finset.sum_pos hω hS
        have hle : ω i1 ≤ ∑ m ∈ S, ω m :=
          Finset.single_le_sum (fun j hj => le_of_lt (hω j hj)) hi1
        exact (hα i1 hi1).trans ((div_le_one hW).mpr hle)
      exact mul_nonneg (by linarith) hD
    rw [Real.sqrt_le_left h1m_nn]
    refine Finset.sup'_le hS _ (fun i hi => ?_)
    have hdist : Real.sqrt (normSq (vecSub (k i) p.kBar)) ≤ (1 - α_min) * D :=
      centroid_dist_le_one_sub_minWeight_mul_diam hω hD hdiam hα i hi
    have hsq := mul_self_le_mul_self (Real.sqrt_nonneg _) hdist
    rw [Real.mul_self_sqrt (normSq_nonneg _), ← sq] at hsq
    exact hsq

/-- **Sharpness Witness for `R_ball = (1 - α_min) D` (Upper Endpoint of Interval):**
On `n + 1` uniformly weighted keys (`ω = 1`) where index `0` is at `D ≥ 0` and the other `n` keys
coincide at `0`, the centroid is `D / (n + 1)` and BOTH `‖k 0 - kbar‖₂` and the constructed page's
`ballRadius` attain `(1 - 1 / (n + 1)) D` identically (e.g., `15 D / 16` for `n = 15`, with actual
diameter `D` whenever `0 < n`). -/
theorem centroid_radius_upper_sharp_witness (n : ℕ) {D : ℝ} (hD : 0 ≤ D)
    {dV : ℕ} (v : Fin (n + 1) → Fin dV → ℝ) :
    let k : Fin (n + 1) → Fin 1 → ℝ := fun i _ => if i = 0 then D else 0
    let W : ℝ := ∑ _j : Fin (n + 1), (1 : ℝ)
    let kbar : Fin 1 → ℝ := fun c => (∑ j : Fin (n + 1), (1 : ℝ) * k j c) / W
    Real.sqrt (normSq (vecSub (k 0) kbar)) = (1 - 1 / ((n : ℝ) + 1)) * D ∧
    (buildPageOf (Finset.univ : Finset (Fin (n + 1))) (fun _ => (1 : ℝ)) k v).ballRadius =
      (1 - 1 / ((n : ℝ) + 1)) * D := by
  dsimp only
  have hW : (∑ _j : Fin (n + 1), (1 : ℝ)) = (n : ℝ) + 1 := by
    simp [Nat.cast_add, Nat.cast_one]
  have hpos : 0 < (n : ℝ) + 1 := by positivity
  have hdiff : D - D / ((n : ℝ) + 1) = (1 - 1 / ((n : ℝ) + 1)) * D := by ring
  have hnn : 0 ≤ (1 - 1 / ((n : ℝ) + 1)) * D := by
    have hle1 : 1 / ((n : ℝ) + 1) ≤ 1 := by
      rw [div_le_one hpos]
      linarith [Nat.cast_nonneg (α := ℝ) n]
    exact mul_nonneg (by linarith) hD
  have hdist0 : Real.sqrt (normSq (vecSub (fun _ : Fin 1 => D)
      (fun c => (∑ j : Fin (n + 1), (1 : ℝ) * (if j = 0 then D else 0)) /
        ∑ _j : Fin (n + 1), (1 : ℝ)))) = (1 - 1 / ((n : ℝ) + 1)) * D := by
    unfold normSq vecSub
    simp only [Fin.sum_univ_one, one_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    rw [hW, hdiff, Real.sqrt_sq hnn]
  refine ⟨by simpa using hdist0, ?_⟩
  let k : Fin (n + 1) → Fin 1 → ℝ := fun i _ => if i = 0 then D else 0
  let p := buildPageOf (Finset.univ : Finset (Fin (n + 1))) (fun _ => (1 : ℝ)) k v
  have hne : (Finset.univ : Finset (Fin (n + 1))).Nonempty := ⟨0, Finset.mem_univ 0⟩
  have hR_eq : p.ballRadius = Real.sqrt (Finset.univ.sup' hne (fun i => normSq (vecSub (k i) p.kBar))) := by
    simp [p, buildPageOf, hne]
  have hkbar : p.kBar = fun _ => D / ((n : ℝ) + 1) := by
    funext c
    unfold p buildPageOf k
    simp only [one_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte, hW]
  have hsup : Finset.univ.sup' hne (fun i => normSq (vecSub (k i) p.kBar)) =
      ((1 - 1 / ((n : ℝ) + 1)) * D) ^ 2 := by
    apply le_antisymm
    · refine Finset.sup'_le hne _ (fun i _ => ?_)
      rw [hkbar]
      unfold normSq vecSub k
      simp only [Fin.sum_univ_one]
      by_cases hi : i = 0
      · simp only [hi, ↓reduceIte, hdiff]; exact le_rfl
      · simp only [hi, ↓reduceIte, zero_sub, neg_sq]
        have hsmall : D / ((n : ℝ) + 1) ≤ (1 - 1 / ((n : ℝ) + 1)) * D ∨ n = 0 := by
          rcases Nat.eq_zero_or_pos n with rfl | hn
          · exact Or.inr rfl
          · left
            have hn1 : (1 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
            have hle : 1 / ((n : ℝ) + 1) ≤ 1 - 1 / ((n : ℝ) + 1) := by
              rw [le_sub_iff_add_le, show 1 / ((n : ℝ) + 1) + 1 / ((n : ℝ) + 1) = 2 / ((n : ℝ) + 1) by ring,
                  div_le_one hpos]
              linarith
            have hmul := mul_le_mul_of_nonneg_right hle hD
            linarith [show (1 / ((n : ℝ) + 1)) * D = D / ((n : ℝ) + 1) by ring]
        rcases hsmall with hle | rfl
        · exact pow_le_pow_left₀ (div_nonneg hD (le_of_lt hpos)) hle 2
        · exfalso; exact hi (Fin.ext (by omega))
    · have h0 := Finset.le_sup' (f := fun i => normSq (vecSub (k i) p.kBar)) (Finset.mem_univ (0 : Fin (n + 1)))
      calc ((1 - 1 / ((n : ℝ) + 1)) * D) ^ 2
          = normSq (vecSub (k 0) p.kBar) := by
            rw [hkbar]; simp [normSq, vecSub, k, hdiff]
        _ ≤ Finset.univ.sup' hne (fun i => normSq (vecSub (k i) p.kBar)) := h0
  rw [hR_eq, hsup, Real.sqrt_sq hnn]

/-- **Sharpness Witness for `R_ball = D / 2` (Lower Endpoint of Interval):**
On 2 uniformly weighted endpoints at `0` and `D ≥ 0`, the constructed page attains `ballRadius = D / 2`. -/
theorem centroid_radius_lower_sharp_witness {D : ℝ} (hD : 0 ≤ D)
    {dV : ℕ} (v : Fin 2 → Fin dV → ℝ) :
    let k : Fin 2 → Fin 1 → ℝ := fun i _ => if i = 0 then 0 else D
    (buildPageOf (Finset.univ : Finset (Fin 2)) (fun _ => (1 : ℝ)) k v).ballRadius = D / 2 := by
  dsimp only
  let k : Fin 2 → Fin 1 → ℝ := fun i _ => if i = 0 then 0 else D
  let p := buildPageOf (Finset.univ : Finset (Fin 2)) (fun _ => (1 : ℝ)) k v
  have hne : (Finset.univ : Finset (Fin 2)).Nonempty := ⟨0, Finset.mem_univ 0⟩
  have hR_eq : p.ballRadius = Real.sqrt (Finset.univ.sup' hne (fun i => normSq (vecSub (k i) p.kBar))) := by
    simp [p, buildPageOf, hne]
  have hkbar : p.kBar = fun _ => D / 2 := by
    funext c
    unfold p buildPageOf k
    simp only [Fin.sum_univ_two, Fin.isValue, ↓reduceIte, Fin.one_eq_zero_iff, OfNat.ofNat_ne_one,
      one_mul, zero_add]
    ring
  have hsup : Finset.univ.sup' hne (fun i => normSq (vecSub (k i) p.kBar)) = (D / 2) ^ 2 := by
    apply le_antisymm
    · refine Finset.sup'_le hne _ (fun i _ => ?_)
      rw [hkbar]
      fin_cases i
      · simp [normSq, vecSub, k]
      · simp [normSq, vecSub, k]; ring_nf; exact le_rfl
    · have h0 := Finset.le_sup' (f := fun i => normSq (vecSub (k i) p.kBar)) (Finset.mem_univ (0 : Fin 2))
      calc (D / 2) ^ 2
          = normSq (vecSub (k 0) p.kBar) := by
            rw [hkbar]; simp [normSq, vecSub, k]
        _ ≤ Finset.univ.sup' hne (fun i => normSq (vecSub (k i) p.kBar)) := h0
  rw [hR_eq, hsup, Real.sqrt_sq (by linarith)]

/-! ### I.2 Geometry-Aware Compactness Loss (`L_compact`), Collapse Obstruction, & Sharp `1/m` Coherence Bridge -/

/-- Weighted intra-page dispersion `D_p(c) = ∑_{i ∈ p} ω_i ‖k_i - c‖₂²`. -/
def pageWeightedDisp {ι : Type*} {dK dV : ℕ}
    (p : SemanticPage ι dK dV) (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (c : Fin dK → ℝ) : ℝ :=
  ∑ i ∈ p.members, ω i * normSq (vecSub (k i) c)

/-- Weighted intra-page compactness loss `L_compact = (∑_p pageWeightedDisp p) / W_tot`
(Workstream A1). -/
noncomputable def compactnessLoss {ι P : Type*} {dK dV : ℕ}
    (pages : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) : ℝ :=
  (∑ c ∈ pages, pageWeightedDisp (pageOf c) ω k (pageOf c).kBar) /
    (∑ c ∈ pages, (pageOf c).W)

/-- Nonnegativity of `compactnessLoss`. -/
theorem compactnessLoss_nonneg {ι P : Type*} {dK dV : ℕ}
    {pages : Finset P} {pageOf : P → SemanticPage ι dK dV}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hvalid : ∀ c ∈ pages, PageValid (pageOf c) ω k v) :
    0 ≤ compactnessLoss pages pageOf ω k := by
  unfold compactnessLoss
  apply div_nonneg
  · refine Finset.sum_nonneg (fun c hc => ?_)
    unfold pageWeightedDisp
    refine Finset.sum_nonneg (fun i hi => ?_)
    exact mul_nonneg (le_of_lt ((hvalid c hc).prior_pos i hi)) (normSq_nonneg _)
  · refine Finset.sum_nonneg (fun c hc => le_of_lt (hvalid c hc).W_pos)

/-- **Dispersion Controls Page Ball Radius (`R_p² ≤ D_p / w_min`):**
On any page where every member carries prior weight `ω_i ≥ w_min > 0`, driving the compactness
dispersion `D_p` down directly certifies the squared ball radius `R_p² ≤ D_p / w_min` for
`buildPageOf`. -/
theorem buildPageOf_ballRadius_sq_le_dispersion_div {ι : Type*} {dK dV : ℕ}
    {S : Finset ι} (hS : S.Nonempty) {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {w_min : ℝ} (hw : 0 < w_min) (hω_lb : ∀ i ∈ S, w_min ≤ ω i) :
    let p := buildPageOf S ω k v
    p.ballRadius ^ 2 ≤ pageWeightedDisp p ω k p.kBar / w_min := by
  dsimp only
  set p := buildPageOf S ω k v
  rw [le_div_iff₀ hw]
  obtain ⟨iStar, hiStar, hmax⟩ := Finset.exists_mem_eq_sup' hS
    (fun i => normSq (vecSub (k i) p.kBar))
  have hsq : p.ballRadius ^ 2 = normSq (vecSub (k iStar) p.kBar) := by
    have hR : p.ballRadius = Real.sqrt (S.sup' hS (fun i => normSq (vecSub (k i) p.kBar))) := by
      simp [p, buildPageOf, hS]
    rw [hR, Real.sq_sqrt ((normSq_nonneg _).trans (Finset.le_sup' (f := fun i => normSq (vecSub (k i) p.kBar)) hiStar)),
        ← hmax]
  rw [hsq]
  have hsingle : normSq (vecSub (k iStar) p.kBar) * w_min ≤
      ω iStar * normSq (vecSub (k iStar) p.kBar) := by
    have := mul_le_mul_of_nonneg_left (hω_lb iStar hiStar) (normSq_nonneg (vecSub (k iStar) p.kBar))
    linarith
  have hterm : ω iStar * normSq (vecSub (k iStar) p.kBar) ≤
      pageWeightedDisp p ω k p.kBar := by
    unfold pageWeightedDisp
    change ω iStar * normSq (vecSub (k iStar) p.kBar) ≤
      ∑ i ∈ S, ω i * normSq (vecSub (k i) p.kBar)
    exact Finset.single_le_sum (f := fun i => ω i * normSq (vecSub (k i) p.kBar))
      (fun i hi => mul_nonneg (le_trans (le_of_lt hw) (hω_lb i hi)) (normSq_nonneg _)) hiStar
  exact hsingle.trans hterm

/-- **Trivial Collapse Obstruction for Unregularized `L_compact` (Workstream A1):**
Setting every key equal to a single constant vector `k₀` achieves `compactnessLoss = 0` identically
while making every pair of keys indistinguishable (`k i = k j`). This formalizes why `L_compact`
cannot be minimized in isolation without a balance/contrastive objective. -/
theorem compactnessLoss_trivial_collapse_witness {ι P : Type*} {dK dV : ℕ}
    (pages : Finset P) (S_of : P → Finset ι) (hS : ∀ c ∈ pages, (S_of c).Nonempty)
    (ω : ι → ℝ) (hω : ∀ c ∈ pages, ∀ i ∈ S_of c, 0 < ω i)
    (k₀ : Fin dK → ℝ) (v : ι → Fin dV → ℝ) :
    let k : ι → Fin dK → ℝ := fun _ => k₀
    let pageOf : P → SemanticPage ι dK dV := fun c => buildPageOf (S_of c) ω k v
    compactnessLoss pages pageOf ω k = 0 ∧ (∀ i j : ι, k i = k j) := by
  dsimp only
  refine ⟨?_, fun _ _ => rfl⟩
  unfold compactnessLoss
  have hnum : ∑ c ∈ pages, pageWeightedDisp (buildPageOf (S_of c) ω (fun _ => k₀) v) ω
      (fun _ => k₀) (buildPageOf (S_of c) ω (fun _ => k₀) v).kBar = 0 := by
    refine Finset.sum_eq_zero (fun c hc => ?_)
    unfold pageWeightedDisp buildPageOf
    refine Finset.sum_eq_zero (fun i _ => ?_)
    have hWpos : 0 < ∑ j ∈ S_of c, ω j := Finset.sum_pos (hω c hc) (hS c hc)
    have hcent : ∀ r : Fin dK, (∑ j ∈ S_of c, ω j * k₀ r) / ∑ j ∈ S_of c, ω j = k₀ r := by
      intro r
      rw [← Finset.sum_mul, mul_div_cancel_left₀ _ (ne_of_gt hWpos)]
    simp [vecSub, normSq, hcent]
  rw [hnum, zero_div]

/-- **Sharp `1/m` Radial-Projection Lipschitz Theorem (`normDiv_lipschitz_away_zero`):**
On `{x : ‖x‖₂ ≥ m}` (`m > 0`), radial L2 normalization `x ↦ x / ‖x‖₂` is `1/m`-Lipschitz in
Euclidean norm:
`‖x / ‖x‖₂ − y / ‖y‖₂‖₂ ≤ ‖x − y‖₂ / m`.
(Sharp constant `1/m`, attained by antipodal vectors `±m · e₀`.) -/
theorem normDiv_lipschitz_away_zero {d : ℕ} {x y : Fin d → ℝ} {m : ℝ}
    (hm : 0 < m) (hx : m ≤ Real.sqrt (normSq x)) (hy : m ≤ Real.sqrt (normSq y)) :
    let nx := Real.sqrt (normSq x)
    let ny := Real.sqrt (normSq y)
    let xhat : Fin d → ℝ := fun c => x c / nx
    let yhat : Fin d → ℝ := fun c => y c / ny
    Real.sqrt (normSq (vecSub xhat yhat)) ≤ Real.sqrt (normSq (vecSub x y)) / m := by
  dsimp only
  set nx := Real.sqrt (normSq x)
  set ny := Real.sqrt (normSq y)
  have hnx : 0 < nx := lt_of_lt_of_le hm hx
  have hny : 0 < ny := lt_of_lt_of_le hm hy
  have hsqx : nx ^ 2 = normSq x := Real.sq_sqrt (normSq_nonneg x)
  have hsqy : ny ^ 2 = normSq y := Real.sq_sqrt (normSq_nonneg y)
  have hid : normSq (vecSub (fun c => x c / nx) (fun c => y c / ny)) =
      (normSq (vecSub x y) - (nx - ny) ^ 2) / (nx * ny) := by
    have hnorm_sub : normSq (vecSub x y) = normSq x - 2 * vecDot x y + normSq y := by
      unfold normSq vecSub vecDot
      calc ∑ c : Fin d, (x c - y c) ^ 2
          = ∑ c : Fin d, (x c ^ 2 - 2 * (x c * y c) + y c ^ 2) :=
            Finset.sum_congr rfl (fun c _ => by ring)
        _ = (∑ c : Fin d, x c ^ 2) - 2 * (∑ c : Fin d, x c * y c) + ∑ c : Fin d, y c ^ 2 := by
            rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum]
    have hnorm_hat : normSq (vecSub (fun c => x c / nx) (fun c => y c / ny)) =
        2 - 2 * vecDot x y / (nx * ny) := by
      unfold normSq vecSub vecDot
      calc ∑ c : Fin d, (x c / nx - y c / ny) ^ 2
          = ∑ c : Fin d, (x c ^ 2 / nx ^ 2 - 2 * (x c * y c) / (nx * ny) + y c ^ 2 / ny ^ 2) :=
            Finset.sum_congr rfl (fun c _ => by field_simp; ring)
        _ = (∑ c : Fin d, x c ^ 2) / nx ^ 2 - 2 * (∑ c : Fin d, x c * y c) / (nx * ny) +
              (∑ c : Fin d, y c ^ 2) / ny ^ 2 := by
            rw [Finset.sum_add_distrib, Finset.sum_sub_distrib,
                ← Finset.sum_div, ← Finset.sum_div, ← Finset.sum_div, ← Finset.mul_sum]
        _ = 2 - 2 * (∑ c : Fin d, x c * y c) / (nx * ny) := by
            have h1 : (∑ c : Fin d, x c ^ 2) / nx ^ 2 = 1 := by
              change normSq x / nx ^ 2 = 1
              rw [← hsqx, div_self (ne_of_gt (sq_pos_of_pos hnx))]
            have h2 : (∑ c : Fin d, y c ^ 2) / ny ^ 2 = 1 := by
              change normSq y / ny ^ 2 = 1
              rw [← hsqy, div_self (ne_of_gt (sq_pos_of_pos hny))]
            linarith
    rw [hnorm_hat, hnorm_sub, ← hsqx, ← hsqy]
    field_simp
    ring
  have hsq_le : normSq (vecSub (fun c => x c / nx) (fun c => y c / ny)) ≤
      (Real.sqrt (normSq (vecSub x y)) / m) ^ 2 := by
    rw [hid, div_pow, Real.sq_sqrt (normSq_nonneg _)]
    have hnum_le : normSq (vecSub x y) - (nx - ny) ^ 2 ≤ normSq (vecSub x y) := by
      linarith [sq_nonneg (nx - ny)]
    have hprod_ge : m ^ 2 ≤ nx * ny := by nlinarith
    have hdiv1 : (normSq (vecSub x y) - (nx - ny) ^ 2) / (nx * ny) ≤
        normSq (vecSub x y) / (nx * ny) :=
      div_le_div_of_nonneg_right hnum_le (le_of_lt (mul_pos hnx hny))
    have hdiv2 : normSq (vecSub x y) / (nx * ny) ≤ normSq (vecSub x y) / m ^ 2 :=
      div_le_div_of_nonneg_left (normSq_nonneg _) (by positivity) hprod_ge
    exact hdiv1.trans hdiv2
  have hrhs_nn : 0 ≤ Real.sqrt (normSq (vecSub x y)) / m :=
    div_nonneg (Real.sqrt_nonneg _) (le_of_lt hm)
  calc Real.sqrt (normSq (vecSub (fun c => x c / nx) (fun c => y c / ny)))
      ≤ Real.sqrt ((Real.sqrt (normSq (vecSub x y)) / m) ^ 2) := Real.sqrt_le_sqrt hsq_le
    _ = Real.sqrt (normSq (vecSub x y)) / m := Real.sqrt_sq hrhs_nn

/-- **Feature-Coherence to Page-Radius Bridge (`fine_key_coherence_radius`):**
If pre-normalized fine keys `a_i` inside a page `S` satisfy pairwise coherence `‖a_i - a_j‖₂ ≤ D_a`
and norm floor `‖a_i‖₂ ≥ m > 0`, then normalized keys `k_i = a_i / ‖a_i‖₂` have page radius
`R_ball ≤ (1 - α_min) * (D_a / m)`. -/
theorem fine_key_coherence_radius {ι : Type*} {dK dV : ℕ}
    {S : Finset ι} (hS : S.Nonempty) {ω : ι → ℝ} {a : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {m D_a α_min : ℝ} (hm : 0 < m) (hDa : 0 ≤ D_a)
    (hω : ∀ i ∈ S, 0 < ω i)
    (hnorm : ∀ i ∈ S, m ≤ Real.sqrt (normSq (a i)))
    (hcoh : ∀ i ∈ S, ∀ j ∈ S, Real.sqrt (normSq (vecSub (a i) (a j))) ≤ D_a)
    (hα : ∀ i ∈ S, α_min ≤ ω i / (∑ r ∈ S, ω r)) :
    let k : ι → Fin dK → ℝ := fun i c => a i c / Real.sqrt (normSq (a i))
    (buildPageOf S ω k v).ballRadius ≤ (1 - α_min) * (D_a / m) := by
  dsimp only
  set k : ι → Fin dK → ℝ := fun i c => a i c / Real.sqrt (normSq (a i))
  set p := buildPageOf S ω k v
  have hR_eq : p.ballRadius =
      Real.sqrt (S.sup' hS (fun i => normSq (vecSub (k i) p.kBar))) := by
    simp [p, buildPageOf, hS]
  rw [hR_eq]
  have h1m_nn : 0 ≤ (1 - α_min) * (D_a / m) := by
    have ⟨i1, hi1⟩ := hS
    have hW : 0 < ∑ r ∈ S, ω r := Finset.sum_pos hω hS
    have hle : ω i1 ≤ ∑ r ∈ S, ω r :=
      Finset.single_le_sum (fun j hj => le_of_lt (hω j hj)) hi1
    have hα_le1 : α_min ≤ 1 := (hα i1 hi1).trans ((div_le_one hW).mpr hle)
    exact mul_nonneg (by linarith) (div_nonneg hDa (le_of_lt hm))
  rw [Real.sqrt_le_left h1m_nn]
  refine Finset.sup'_le hS _ (fun i hi => ?_)
  have hdist : Real.sqrt (normSq (vecSub (k i) p.kBar)) ≤ (1 - α_min) * (D_a / m) := by
    refine centroid_dist_le_one_sub_minWeight_mul_diam hω (div_nonneg hDa (le_of_lt hm)) ?_ hα i hi
    intro u hu w hw
    exact (normDiv_lipschitz_away_zero hm (hnorm u hu) (hnorm w hw)).trans
      (div_le_div_of_nonneg_right (hcoh u hu w hw) (le_of_lt hm))
  have hsq := mul_self_le_mul_self (Real.sqrt_nonneg _) hdist
  rw [Real.mul_self_sqrt (normSq_nonneg _), ← sq] at hsq
  exact hsq

/-- **Coherence-to-Tail-Ratio Bound (`fine_key_coherence_ratio_bound`):**
Geometric ratio lemma showing that when unopened pages built from radial-L2-normalized keys
`k_i = a_i / ‖a_i‖₂` satisfy `‖a_i - a_j‖₂ ≤ D_a`, `‖a_i‖₂ ≥ m > 0`, and
`τ ‖q‖₂ (1 - α_min) (D_a / m) < log (1 + √2)`, the tail ratio satisfies `E_tail < Z_lb` and
`(2 M E_tail / Z_lb)² < 4 M²` for any `M > 0`. -/
theorem fine_key_coherence_ratio_bound {ι P : Type*} [DecidableEq ι] [DecidableEq P] {dK dV : ℕ}
    {Rset : Finset ι} {pages opened : Finset P} {S_of : P → Finset ι}
    {ω : ι → ℝ} {a : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {u τ m D_a α_min M : ℝ} (q : Fin dK → ℝ)
    (hS : ∀ c ∈ pages, (S_of c).Nonempty)
    (hω : ∀ c ∈ pages, ∀ i ∈ S_of c, 0 < ω i)
    (hpart : PagePartition Rset pages
      (fun c => buildPageOf (S_of c) ω (fun i r => a i r / Real.sqrt (normSq (a i))) v)
      ω (fun i r => a i r / Real.sqrt (normSq (a i))) v)
    (hsub : opened ⊆ pages)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hm : 0 < m) (hDa : 0 ≤ D_a) (hM : 0 < M)
    (hα_le : α_min ≤ 1)
    (hnorm : ∀ c ∈ pages \ opened, ∀ i ∈ S_of c, m ≤ Real.sqrt (normSq (a i)))
    (hcoh : ∀ c ∈ pages \ opened, ∀ i ∈ S_of c, ∀ j ∈ S_of c,
      Real.sqrt (normSq (vecSub (a i) (a j))) ≤ D_a)
    (hα : ∀ c ∈ pages \ opened, ∀ i ∈ S_of c, α_min ≤ ω i / (∑ r ∈ S_of c, ω r))
    (hsmall : τ * Real.sqrt (normSq q) * ((1 - α_min) * (D_a / m)) < Real.log (1 + Real.sqrt 2)) :
    let k : ι → Fin dK → ℝ := fun i r => a i r / Real.sqrt (normSq (a i))
    let pageOf : P → SemanticPage ι dK dV := fun c => buildPageOf (S_of c) ω k v
    pagedTailUncertainty pages opened pageOf τ q <
        pagedZLowerBound pages opened pageOf u τ q ω k ∧
      (2 * M * pagedTailUncertainty pages opened pageOf τ q /
        pagedZLowerBound pages opened pageOf u τ q ω k) ^ 2 < 4 * M ^ 2 := by
  dsimp only
  set k : ι → Fin dK → ℝ := fun i r => a i r / Real.sqrt (normSq (a i))
  set pageOf : P → SemanticPage ι dK dV := fun c => buildPageOf (S_of c) ω k v
  have hRnn : 0 ≤ (1 - α_min) * (D_a / m) :=
    mul_nonneg (by linarith) (div_nonneg hDa (le_of_lt hm))
  have hR : ∀ c ∈ pages \ opened, (pageOf c).ballRadius ≤ (1 - α_min) * (D_a / m) := by
    intro c hc
    have hcp : c ∈ pages := (Finset.mem_sdiff.mp hc).1
    exact fine_key_coherence_radius (hS c hcp) hm hDa (hω c hcp)
      (hnorm c hc) (hcoh c hc) (hα c hc)
  have hsharp : sharpTailFactor (τ * Real.sqrt (normSq q) * ((1 - α_min) * (D_a / m))) < 1 :=
    (sharpTailFactor_lt_one_iff_lt_log_one_add_sqrt_two _).mpr hsmall
  exact paged_cert_strictly_informative_sharp q hpart hsub hu hτ hRnn hM hR hsharp

/-- **Standalone Coherence-to-Retrieval-Error Certificate (`fine_key_coherence_cert`):**
Combining `fine_key_coherence_ratio_bound` with payload norm bounds `‖v_j‖₂ ≤ M` on `Rset` and
`paged_euclidean_error_cert` yields a genuine end-to-end strictly-informative retrieval error bound:
`‖y_paged − y_dense‖₂² ≤ (2 M E_tail / Z_lb)² < 4 M²`! -/
theorem fine_key_coherence_cert {ι P : Type*} [DecidableEq ι] [DecidableEq P] {dK dV : ℕ}
    {Rset : Finset ι} {pages opened : Finset P} {S_of : P → Finset ι}
    {ω : ι → ℝ} {a : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {u τ m D_a α_min M : ℝ} (q : Fin dK → ℝ)
    (hS : ∀ c ∈ pages, (S_of c).Nonempty)
    (hω : ∀ c ∈ pages, ∀ i ∈ S_of c, 0 < ω i)
    (hpart : PagePartition Rset pages
      (fun c => buildPageOf (S_of c) ω (fun i r => a i r / Real.sqrt (normSq (a i))) v)
      ω (fun i r => a i r / Real.sqrt (normSq (a i))) v)
    (hsub : opened ⊆ pages)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hm : 0 < m) (hDa : 0 ≤ D_a) (hM : 0 < M)
    (hα_le : α_min ≤ 1)
    (hv : ∀ j ∈ Rset, normSq (v j) ≤ M ^ 2)
    (hnorm : ∀ c ∈ pages \ opened, ∀ i ∈ S_of c, m ≤ Real.sqrt (normSq (a i)))
    (hcoh : ∀ c ∈ pages \ opened, ∀ i ∈ S_of c, ∀ j ∈ S_of c,
      Real.sqrt (normSq (vecSub (a i) (a j))) ≤ D_a)
    (hα : ∀ c ∈ pages \ opened, ∀ i ∈ S_of c, α_min ≤ ω i / (∑ r ∈ S_of c, ω r))
    (hsmall : τ * Real.sqrt (normSq q) * ((1 - α_min) * (D_a / m)) < Real.log (1 + Real.sqrt 2)) :
    let k : ι → Fin dK → ℝ := fun i r => a i r / Real.sqrt (normSq (a i))
    let pageOf : P → SemanticPage ι dK dV := fun c => buildPageOf (S_of c) ω k v
    pagedTailUncertainty pages opened pageOf τ q <
        pagedZLowerBound pages opened pageOf u τ q ω k ∧
      normSq (vecSub
        (pagedRetrieval pages opened pageOf u τ q ω k v)
        (visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (k j)) v)) ≤
        (2 * M * pagedTailUncertainty pages opened pageOf τ q /
          pagedZLowerBound pages opened pageOf u τ q ω k) ^ 2 ∧
      (2 * M * pagedTailUncertainty pages opened pageOf τ q /
        pagedZLowerBound pages opened pageOf u τ q ω k) ^ 2 < 4 * M ^ 2 := by
  dsimp only
  set k : ι → Fin dK → ℝ := fun i r => a i r / Real.sqrt (normSq (a i))
  set pageOf : P → SemanticPage ι dK dV := fun c => buildPageOf (S_of c) ω k v
  have hrat := fine_key_coherence_ratio_bound q hS hω hpart hsub hu hτ hm hDa hM hα_le
    hnorm hcoh hα hsmall
  have herr := (paged_euclidean_error_cert (q := q) hpart hsub hu hτ (le_of_lt hM) hv).trans
    (min_le_right _ _)
  exact ⟨hrat.1, herr, hrat.2⟩

/-! ### I.3 First-Order Page Moment Approximation (`Workstream A3`: `V_p + τ C_p q`, Exact `O(Δ²)` Error) -/

/-- Exact unnormalized weighted value contribution `A_p(q) = ∑_{i ∈ p} ω_i exp(τ ⟨q, k_i⟩) v_i`
of page `p`. -/
noncomputable def pageExactValueContrib {ι : Type*} {dK dV : ℕ}
    (p : SemanticPage ι dK dV) (τ : ℝ) (q : Fin dK → ℝ)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) : Fin dV → ℝ :=
  fun j => ∑ i ∈ p.members, ω i * Real.exp (τ * vecDot q (k i)) * v i j

/-- Stored first-order key-value covariance matrix `C_p ∈ ℝ^{dV × dK}`:
`(C_p)_{j, c} = ∑_{i ∈ p} ω_i v_{i, j} (k_{i, c} - kBar_c)`. -/
def pageFirstMomentCov {ι : Type*} {dK dV : ℕ}
    (p : SemanticPage ι dK dV) (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) :
    Fin dV → Fin dK → ℝ :=
  fun j c => ∑ i ∈ p.members, ω i * v i j * (k i c - p.kBar c)

/-- First-order key-value covariance moment `C_p = ∑_{i ∈ p} ω_i v_i (k_i - c_p)ᵀ` applied to `q`:
`(C_p q)_j = ∑_{i ∈ p} ω_i ⟨q, k_i - c_p⟩ v_i_j`. -/
def pageFirstMomentApply {ι : Type*} {dK dV : ℕ}
    (p : SemanticPage ι dK dV) (q : Fin dK → ℝ)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) : Fin dV → ℝ :=
  fun j => ∑ i ∈ p.members, ω i * vecDot q (vecSub (k i) p.kBar) * v i j

/-- Equivalence between recordwise `pageFirstMomentApply` and multiplying the stored summary
covariance matrix `C_p` by `q` (so evaluation uses `O(dV · dK)` work independent of page size!). -/
theorem pageFirstMomentApply_eq_cov_mul {ι : Type*} {dK dV : ℕ}
    (p : SemanticPage ι dK dV) (q : Fin dK → ℝ)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) (j : Fin dV) :
    pageFirstMomentApply p q ω k v j = vecDot (pageFirstMomentCov p ω k v j) q := by
  unfold pageFirstMomentApply pageFirstMomentCov vecDot vecSub
  calc ∑ i ∈ p.members, ω i * (∑ c : Fin dK, q c * (k i c - p.kBar c)) * v i j
      = ∑ i ∈ p.members, ∑ c : Fin dK, ω i * v i j * (k i c - p.kBar c) * q c := by
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [Finset.mul_sum, Finset.sum_mul]
        refine Finset.sum_congr rfl (fun c _ => by ring)
    _ = ∑ c : Fin dK, ∑ i ∈ p.members, ω i * v i j * (k i c - p.kBar c) * q c := Finset.sum_comm
    _ = ∑ c : Fin dK, (∑ i ∈ p.members, ω i * v i j * (k i c - p.kBar c)) * q c := by
        refine Finset.sum_congr rfl (fun c _ => (Finset.sum_mul _ _ _).symm)

/-- First-order Taylor page summary approximation (Workstream A3):
`A_p^{(1)}(q) = exp(m_c) · (V_p + τ · C_p q)`. -/
noncomputable def pageFirstOrderApprox {ι : Type*} {dK dV : ℕ}
    (p : SemanticPage ι dK dV) (τ : ℝ) (q : Fin dK → ℝ)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) : Fin dV → ℝ :=
  fun j => Real.exp (pageCentroidScore τ q p) *
    (p.vSum j + τ * pageFirstMomentApply p q ω k v j)

/-- First-order exponential remainder `firstOrderRem Δ = exp Δ - 1 - Δ`. -/
noncomputable def firstOrderRem (Δ : ℝ) : ℝ := Real.exp Δ - 1 - Δ

/-- Elementary exact inequality: `∀ t ≥ 0, 2 t ≤ exp t - exp (-t)` (i.e., `t ≤ sinh t`). -/
theorem two_mul_le_exp_sub_exp_neg {t : ℝ} (ht : 0 ≤ t) :
    2 * t ≤ Real.exp t - Real.exp (-t) := by
  have hderiv : ∀ x ∈ Set.Icc (0 : ℝ) t,
      HasDerivAt (fun s => Real.exp s - Real.exp (-s) - 2 * s)
        (Real.exp x + Real.exp (-x) - 2) x := by
    intro x _
    have hd1 := Real.hasDerivAt_exp x
    have hd2 : HasDerivAt (fun s => Real.exp (-s)) (-(Real.exp (-x))) x := by
      have h := (Real.hasDerivAt_exp (-x)).comp x (hasDerivAt_neg x)
      simpa [Function.comp_def] using h
    have hd3 : HasDerivAt (fun s : ℝ => 2 * s) 2 x := by
      simpa using (hasDerivAt_id x).const_mul (2 : ℝ)
    convert (hd1.sub hd2).sub hd3 using 1
    ring
  have hnonneg_d : ∀ x ∈ Set.Icc (0 : ℝ) t, 0 ≤ Real.exp x + Real.exp (-x) - 2 := by
    intro x _
    have hprod : Real.exp x * Real.exp (-x) = 1 := by
      rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    have hpos : 0 < Real.exp x := Real.exp_pos x
    have hsq : 0 ≤ (Real.exp x - 1) ^ 2 := sq_nonneg _
    have hmul : 0 ≤ Real.exp x * (Real.exp x + Real.exp (-x) - 2) := by
      have : Real.exp x * (Real.exp x + Real.exp (-x) - 2) = (Real.exp x - 1) ^ 2 := by
        calc Real.exp x * (Real.exp x + Real.exp (-x) - 2)
            = Real.exp x ^ 2 + Real.exp x * Real.exp (-x) - 2 * Real.exp x := by ring
          _ = Real.exp x ^ 2 + 1 - 2 * Real.exp x := by rw [hprod]
          _ = (Real.exp x - 1) ^ 2 := by ring
      linarith
    exact nonneg_of_mul_nonneg_right hmul hpos
  have hmono : (Real.exp 0 - Real.exp (-0) - 2 * 0) ≤ Real.exp t - Real.exp (-t) - 2 * t := by
    rcases eq_or_lt_of_le ht with rfl | hlt
    · simp
    · have hcont : ContinuousOn (fun s => Real.exp s - Real.exp (-s) - 2 * s) (Set.Icc 0 t) :=
        fun x hx => (hderiv x hx).continuousAt.continuousWithinAt
      have hdiff : ∀ x ∈ Set.Ioo (0 : ℝ) t,
          HasDerivAt (fun s => Real.exp s - Real.exp (-s) - 2 * s)
            (Real.exp x + Real.exp (-x) - 2) x :=
        fun x hx => hderiv x (Set.Ioo_subset_Icc_self hx)
      obtain ⟨c, hc, hmv⟩ := exists_hasDerivAt_eq_slope
        (fun s => Real.exp s - Real.exp (-s) - 2 * s)
        (fun s => Real.exp s + Real.exp (-s) - 2) hlt hcont hdiff
      have hcn := hnonneg_d c (Set.Ioo_subset_Icc_self hc)
      rw [hmv] at hcn
      have hsub_nn : 0 ≤ (Real.exp t - Real.exp (-t) - 2 * t) - (Real.exp 0 - Real.exp (-0) - 2 * 0) := by
        have hmul := mul_nonneg hcn (le_of_lt (sub_pos.mpr hlt))
        rw [div_mul_cancel₀ _ (ne_of_gt (sub_pos.mpr hlt))] at hmul
        exact hmul
      linarith
  simp only [neg_zero, Real.exp_zero, mul_zero, sub_self] at hmono
  linarith

/-- **Universal All-`Δ` First-Order Exponential Remainder Bound:**
For ANY `Δ ≥ 0` and ANY `t` with `|t| ≤ Δ`:
`0 ≤ exp t - (1 + t) ≤ exp Δ - 1 - Δ`.
(No `|t| ≤ 1` restriction — holds for all real `t` and all `Δ ≥ 0`!) -/
theorem exp_firstOrder_remainder_bounds {t Δ : ℝ} (ht : |t| ≤ Δ) :
    0 ≤ Real.exp t - (1 + t) ∧ Real.exp t - (1 + t) ≤ firstOrderRem Δ := by
  unfold firstOrderRem
  constructor
  · linarith [Real.add_one_le_exp t]
  · have ht_le : t ≤ Δ := (le_abs_self t).trans ht
    have hnt_le : -t ≤ Δ := (neg_le_abs t).trans ht
    by_cases hsign : 0 ≤ t
    · rcases eq_or_lt_of_le ht_le with rfl | hlt
      · linarith
      · have hderiv : ∀ x ∈ Set.Icc t Δ,
            HasDerivAt (fun s => Real.exp s - 1 - s) (Real.exp x - 1) x := by
          intro x _
          have h := ((Real.hasDerivAt_exp x).sub_const (1 : ℝ)).sub (hasDerivAt_id x)
          exact h
        have hcont : ContinuousOn (fun s => Real.exp s - 1 - s) (Set.Icc t Δ) :=
          fun x hx => (hderiv x hx).continuousAt.continuousWithinAt
        obtain ⟨c, hc, hmv⟩ := exists_hasDerivAt_eq_slope
          (fun s => Real.exp s - 1 - s) (fun s => Real.exp s - 1) hlt hcont
          (fun x hx => hderiv x (Set.Ioo_subset_Icc_self hx))
        have hc_nn : 0 ≤ c := le_trans hsign (le_of_lt hc.1)
        have hd_nn : 0 ≤ Real.exp c - 1 := by linarith [Real.add_one_le_exp c]
        rw [hmv] at hd_nn
        have hmul := mul_nonneg hd_nn (le_of_lt (sub_pos.mpr hlt))
        rw [div_mul_cancel₀ _ (ne_of_gt (sub_pos.mpr hlt))] at hmul
        linarith
    · push Not at hsign
      have hnt_pos : 0 ≤ -t := by linarith
      have hsym : Real.exp t - 1 - t ≤ Real.exp (-t) - 1 - (-t) := by
        have h2 := two_mul_le_exp_sub_exp_neg hnt_pos
        rw [neg_neg] at h2
        linarith
      have hpos_step : Real.exp (-t) - 1 - (-t) ≤ Real.exp Δ - 1 - Δ := by
        rcases eq_or_lt_of_le hnt_le with heq | hlt
        · rw [heq]
        · have hderiv : ∀ x ∈ Set.Icc (-t) Δ,
              HasDerivAt (fun s => Real.exp s - 1 - s) (Real.exp x - 1) x := by
            intro x _
            have h := ((Real.hasDerivAt_exp x).sub_const (1 : ℝ)).sub (hasDerivAt_id x)
            exact h
          have hcont : ContinuousOn (fun s => Real.exp s - 1 - s) (Set.Icc (-t) Δ) :=
            fun x hx => (hderiv x hx).continuousAt.continuousWithinAt
          obtain ⟨c, hc, hmv⟩ := exists_hasDerivAt_eq_slope
            (fun s => Real.exp s - 1 - s) (fun s => Real.exp s - 1) hlt hcont
            (fun x hx => hderiv x (Set.Ioo_subset_Icc_self hx))
          have hc_nn : 0 ≤ c := le_trans hnt_pos (le_of_lt hc.1)
          have hd_nn : 0 ≤ Real.exp c - 1 := by linarith [Real.add_one_le_exp c]
          rw [hmv] at hd_nn
          have hmul := mul_nonneg hd_nn (le_of_lt (sub_pos.mpr hlt))
          rw [div_mul_cancel₀ _ (ne_of_gt (sub_pos.mpr hlt))] at hmul
          linarith
      linarith

/-- **Exact First-Order Moment Approximation Error Certificate (Workstream A3):**
For any valid page `p` with payload norms `‖v_i‖₂ ≤ M_v` and score radius
`Δ = τ ‖q‖₂ R_p`:
`‖A_p_exact(q) − exp(m_c) (V_p + τ C_p q)‖₂ ≤ W_p · M_v · exp(m_c) · (exp Δ − 1 − Δ)`.
Notice this decays quadratically as `O(Δ²)` rather than linearly `O(Δ)`! -/
theorem page_firstOrderApprox_error_cert {ι : Type*} {dK dV : ℕ}
    {p : SemanticPage ι dK dV} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) {τ M_v : ℝ} (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v)
    (hv : ∀ i ∈ p.members, Real.sqrt (normSq (v i)) ≤ M_v)
    (q : Fin dK → ℝ) :
    let m_c := pageCentroidScore τ q p
    let Δ := τ * Real.sqrt (normSq q) * p.ballRadius
    Real.sqrt (normSq (vecSub
      (pageExactValueContrib p τ q ω k v)
      (pageFirstOrderApprox p τ q ω k v))) ≤
      p.W * M_v * Real.exp m_c * firstOrderRem Δ := by
  classical
  dsimp only
  set m_c := pageCentroidScore τ q p
  set Δ := τ * Real.sqrt (normSq q) * p.ballRadius
  let r : ι → ℝ := fun i =>
    ω i * Real.exp m_c *
      (Real.exp (τ * vecDot q (vecSub (k i) p.kBar)) -
        (1 + τ * vecDot q (vecSub (k i) p.kBar)))
  have hdiff_eq : vecSub (pageExactValueContrib p τ q ω k v)
      (pageFirstOrderApprox p τ q ω k v) =
      fun j => ∑ i ∈ p.members, r i * v i j := by
    funext j
    unfold vecSub pageExactValueContrib pageFirstOrderApprox pageFirstMomentApply
    rw [hp.vSum_eq j]
    have hscore : ∀ i ∈ p.members,
        τ * vecDot q (k i) = m_c + τ * vecDot q (vecSub (k i) p.kBar) := by
      intro i _
      have hd : vecDot q (vecSub (k i) p.kBar) =
          vecDot q (k i) - vecDot q p.kBar := by
        unfold vecDot vecSub
        calc ∑ c : Fin dK, q c * (k i c - p.kBar c)
            = ∑ c : Fin dK, (q c * k i c - q c * p.kBar c) :=
              Finset.sum_congr rfl (fun c _ => by ring)
          _ = (∑ c : Fin dK, q c * k i c) - ∑ c : Fin dK, q c * p.kBar c := by
              rw [Finset.sum_sub_distrib]
      unfold m_c pageCentroidScore
      rw [hd]
      ring
    calc (∑ i ∈ p.members, ω i * Real.exp (τ * vecDot q (k i)) * v i j) -
            Real.exp m_c * ((∑ i ∈ p.members, ω i * v i j) +
              τ * ∑ i ∈ p.members, ω i * vecDot q (vecSub (k i) p.kBar) * v i j)
        = ∑ i ∈ p.members, (ω i * Real.exp (τ * vecDot q (k i)) * v i j -
            Real.exp m_c * (ω i * v i j + τ * (ω i * vecDot q (vecSub (k i) p.kBar) * v i j))) := by
            rw [Finset.mul_sum, ← Finset.sum_add_distrib, Finset.mul_sum, ← Finset.sum_sub_distrib]
      _ = ∑ i ∈ p.members, r i * v i j := by
            refine Finset.sum_congr rfl (fun i hi => ?_)
            dsimp only [r]
            rw [hscore i hi, Real.exp_add]
            ring
  rw [hdiff_eq]
  have hr_bounds : ∀ i ∈ p.members, 0 ≤ r i ∧ r i ≤ ω i * Real.exp m_c * firstOrderRem Δ := by
    intro i hi
    have hcs : |vecDot q (vecSub (k i) p.kBar)| ≤
        Real.sqrt (normSq q) * Real.sqrt (normSq (vecSub (k i) p.kBar)) := by
      have hsq := vecDot_sq_le_normSq_mul q (vecSub (k i) p.kBar)
      calc |vecDot q (vecSub (k i) p.kBar)|
          = Real.sqrt (vecDot q (vecSub (k i) p.kBar) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
        _ ≤ Real.sqrt (normSq q * normSq (vecSub (k i) p.kBar)) := Real.sqrt_le_sqrt hsq
        _ = Real.sqrt (normSq q) * Real.sqrt (normSq (vecSub (k i) p.kBar)) :=
            Real.sqrt_mul (normSq_nonneg _) _
    have hrad : Real.sqrt (normSq (vecSub (k i) p.kBar)) ≤ p.ballRadius := by
      calc Real.sqrt (normSq (vecSub (k i) p.kBar))
          ≤ Real.sqrt (p.ballRadius ^ 2) := Real.sqrt_le_sqrt (hp.ball_cover i hi)
        _ = p.ballRadius := Real.sqrt_sq hp.R_nonneg
    have hdt : |τ * vecDot q (vecSub (k i) p.kBar)| ≤ Δ := by
      rw [abs_mul, abs_of_nonneg hτ]
      calc τ * |vecDot q (vecSub (k i) p.kBar)|
          ≤ τ * (Real.sqrt (normSq q) * Real.sqrt (normSq (vecSub (k i) p.kBar))) :=
            mul_le_mul_of_nonneg_left hcs hτ
        _ ≤ τ * (Real.sqrt (normSq q) * p.ballRadius) :=
            mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hrad (Real.sqrt_nonneg _)) hτ
        _ = Δ := by ring
    have hrem := exp_firstOrder_remainder_bounds hdt
    have hw_pos : 0 ≤ ω i * Real.exp m_c :=
      mul_nonneg (le_of_lt (hp.prior_pos i hi)) (le_of_lt (Real.exp_pos m_c))
    exact ⟨mul_nonneg hw_pos hrem.1, mul_le_mul_of_nonneg_left hrem.2 hw_pos⟩
  have htri : ∀ (T : Finset ι), (∀ i ∈ T, 0 ≤ r i) →
      Real.sqrt (normSq (fun j => ∑ i ∈ T, r i * v i j)) ≤
        ∑ i ∈ T, r i * Real.sqrt (normSq (v i)) := by
    intro T
    induction T using Finset.induction_on with
    | empty =>
      intro _
      simp [normSq]
    | @insert a T ha ih =>
      intro hnn
      have hsp : (fun j => ∑ i ∈ insert a T, r i * v i j) =
          vecAdd (fun j => r a * v a j) (fun j => ∑ i ∈ T, r i * v i j) := by
        funext j
        simp [vecAdd, Finset.sum_insert ha]
      rw [hsp, Finset.sum_insert ha]
      have h1 := sqrt_normSq_add_le (fun j => r a * v a j) (fun j => ∑ i ∈ T, r i * v i j)
      have ha_nn : 0 ≤ r a := hnn a (Finset.mem_insert_self a T)
      have hsc : Real.sqrt (normSq (fun j => r a * v a j)) = r a * Real.sqrt (normSq (v a)) := by
        have hsq : normSq (fun j => r a * v a j) = r a ^ 2 * normSq (v a) := by
          unfold normSq
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun j _ => by ring)
        rw [hsq, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq ha_nn]
      rw [hsc] at h1
      have hT := ih (fun i hi => hnn i (Finset.mem_insert_of_mem hi))
      linarith
  have hstep1 := htri p.members (fun i hi => (hr_bounds i hi).1)
  have hstep2 : ∑ i ∈ p.members, r i * Real.sqrt (normSq (v i)) ≤
      ∑ i ∈ p.members, (ω i * Real.exp m_c * firstOrderRem Δ) * M_v := by
    refine Finset.sum_le_sum (fun i hi => ?_)
    have hrb := hr_bounds i hi
    calc r i * Real.sqrt (normSq (v i))
        ≤ r i * M_v := mul_le_mul_of_nonneg_left (hv i hi) hrb.1
      _ ≤ (ω i * Real.exp m_c * firstOrderRem Δ) * M_v :=
          mul_le_mul_of_nonneg_right hrb.2 hMv
  have hstep3 : ∑ i ∈ p.members, (ω i * Real.exp m_c * firstOrderRem Δ) * M_v =
      p.W * M_v * Real.exp m_c * firstOrderRem Δ := by
    calc ∑ i ∈ p.members, (ω i * Real.exp m_c * firstOrderRem Δ) * M_v
        = ∑ i ∈ p.members, ω i * (M_v * Real.exp m_c * firstOrderRem Δ) :=
          Finset.sum_congr rfl (fun i _ => by ring)
      _ = (∑ i ∈ p.members, ω i) * (M_v * Real.exp m_c * firstOrderRem Δ) := by
          rw [← Finset.sum_mul]
      _ = p.W * M_v * Real.exp m_c * firstOrderRem Δ := by
          rw [← hp.W_eq]
          ring
  exact hstep1.trans (hstep2.trans (le_of_eq hstep3))

/-- **Page-Level Sharp `cosh Δ - 1` First-Order Error Certificate (`page_firstOrderApprox_sharp_cosh_cert`):**
Exploiting the zero-mean centroid identity `∑_{i ∈ p} ω_i ⟨q, k_i - k̄_p⟩ = 0` and convexity of
`exp`, the exact first-order page error tightens strictly from `exp Δ - 1 - Δ` to the page-level
sharp constant `cosh Δ - 1 = (exp Δ + exp (-Δ)) / 2 - 1` (which is strictly smaller than
`firstOrderRem Δ` for every `Δ > 0`)! -/
theorem page_firstOrderApprox_sharp_cosh_cert {ι : Type*} {dK dV : ℕ}
    {p : SemanticPage ι dK dV} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) {τ M_v : ℝ} (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v)
    (hv : ∀ i ∈ p.members, Real.sqrt (normSq (v i)) ≤ M_v)
    (q : Fin dK → ℝ) :
    let m_c := pageCentroidScore τ q p
    let Δ := τ * Real.sqrt (normSq q) * p.ballRadius
    Real.sqrt (normSq (vecSub
      (pageExactValueContrib p τ q ω k v)
      (pageFirstOrderApprox p τ q ω k v))) ≤
      p.W * M_v * Real.exp m_c * ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1) ∧
    (0 < Δ → (Real.exp Δ + Real.exp (-Δ)) / 2 - 1 < firstOrderRem Δ) := by
  classical
  dsimp only
  set m_c := pageCentroidScore τ q p
  set Δ := τ * Real.sqrt (normSq q) * p.ballRadius
  let t : ι → ℝ := fun i => τ * vecDot q (vecSub (k i) p.kBar)
  let r : ι → ℝ := fun i => ω i * Real.exp m_c * (Real.exp (t i) - (1 + t i))
  have hdiff_eq : vecSub (pageExactValueContrib p τ q ω k v)
      (pageFirstOrderApprox p τ q ω k v) = fun j => ∑ i ∈ p.members, r i * v i j := by
    funext j
    unfold vecSub pageExactValueContrib pageFirstOrderApprox pageFirstMomentApply
    rw [hp.vSum_eq j]
    have hscore : ∀ i ∈ p.members, τ * vecDot q (k i) = m_c + t i := by
      intro i _
      have hd : vecDot q (vecSub (k i) p.kBar) = vecDot q (k i) - vecDot q p.kBar := by
        unfold vecDot vecSub
        calc ∑ c : Fin dK, q c * (k i c - p.kBar c)
            = ∑ c : Fin dK, (q c * k i c - q c * p.kBar c) :=
              Finset.sum_congr rfl (fun c _ => by ring)
          _ = (∑ c : Fin dK, q c * k i c) - ∑ c : Fin dK, q c * p.kBar c := by
              rw [Finset.sum_sub_distrib]
      unfold m_c pageCentroidScore t; rw [hd]; ring
    calc (∑ i ∈ p.members, ω i * Real.exp (τ * vecDot q (k i)) * v i j) -
            Real.exp m_c * ((∑ i ∈ p.members, ω i * v i j) +
              τ * ∑ i ∈ p.members, ω i * vecDot q (vecSub (k i) p.kBar) * v i j)
        = ∑ i ∈ p.members, (ω i * Real.exp (τ * vecDot q (k i)) * v i j -
            Real.exp m_c * (ω i * v i j + τ * (ω i * vecDot q (vecSub (k i) p.kBar) * v i j))) := by
            rw [Finset.mul_sum, ← Finset.sum_add_distrib, Finset.mul_sum, ← Finset.sum_sub_distrib]
      _ = ∑ i ∈ p.members, r i * v i j := by
            refine Finset.sum_congr rfl (fun i hi => ?_)
            dsimp only [r, t]
            rw [hscore i hi, Real.exp_add]; dsimp only [t]; ring
  have htabs : ∀ i ∈ p.members, |t i| ≤ Δ := by
    intro i hi
    dsimp only [t]
    rw [abs_mul, abs_of_nonneg hτ]
    have hcs : |vecDot q (vecSub (k i) p.kBar)| ≤
        Real.sqrt (normSq q) * Real.sqrt (normSq (vecSub (k i) p.kBar)) := by
      have hsq := vecDot_sq_le_normSq_mul q (vecSub (k i) p.kBar)
      calc |vecDot q (vecSub (k i) p.kBar)|
          = Real.sqrt (vecDot q (vecSub (k i) p.kBar) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
        _ ≤ Real.sqrt (normSq q * normSq (vecSub (k i) p.kBar)) := Real.sqrt_le_sqrt hsq
        _ = Real.sqrt (normSq q) * Real.sqrt (normSq (vecSub (k i) p.kBar)) :=
            Real.sqrt_mul (normSq_nonneg _) _
    have hrad : Real.sqrt (normSq (vecSub (k i) p.kBar)) ≤ p.ballRadius := by
      calc Real.sqrt (normSq (vecSub (k i) p.kBar))
          ≤ Real.sqrt (p.ballRadius ^ 2) := Real.sqrt_le_sqrt (hp.ball_cover i hi)
        _ = p.ballRadius := Real.sqrt_sq hp.R_nonneg
    calc τ * |vecDot q (vecSub (k i) p.kBar)|
        ≤ τ * (Real.sqrt (normSq q) * Real.sqrt (normSq (vecSub (k i) p.kBar))) :=
          mul_le_mul_of_nonneg_left hcs hτ
      _ ≤ τ * (Real.sqrt (normSq q) * p.ballRadius) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hrad (Real.sqrt_nonneg _)) hτ
      _ = Δ := by ring
  have hr_nn : ∀ i ∈ p.members, 0 ≤ r i := fun i hi =>
    mul_nonneg (mul_nonneg (le_of_lt (hp.prior_pos i hi)) (le_of_lt (Real.exp_pos m_c)))
      (exp_firstOrder_remainder_bounds (htabs i hi)).1
  have htri : ∀ (T : Finset ι), (∀ i ∈ T, 0 ≤ r i) →
      Real.sqrt (normSq (fun j => ∑ i ∈ T, r i * v i j)) ≤
        ∑ i ∈ T, r i * Real.sqrt (normSq (v i)) := by
    intro T
    induction T using Finset.induction_on with
    | empty => intro _; simp [normSq]
    | @insert a T ha ih =>
      intro hnn
      have hsplit : (fun j => ∑ i ∈ insert a T, r i * v i j) =
          vecAdd (fun j => r a * v a j) (fun j => ∑ i ∈ T, r i * v i j) := by
        funext j; simp [vecAdd, Finset.sum_insert ha]
      rw [hsplit, Finset.sum_insert ha]
      have h1 := sqrt_normSq_add_le (fun j => r a * v a j) (fun j => ∑ i ∈ T, r i * v i j)
      have ha_nn : 0 ≤ r a := hnn a (Finset.mem_insert_self a T)
      have hsc : Real.sqrt (normSq (fun j => r a * v a j)) = r a * Real.sqrt (normSq (v a)) := by
        have hsq : normSq (fun j => r a * v a j) = (r a) ^ 2 * normSq (v a) := by
          unfold normSq; rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun j _ => by ring)
        rw [hsq, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq ha_nn]
      rw [hsc] at h1
      linarith [ih (fun i hi => hnn i (Finset.mem_insert_of_mem hi))]
  have hmean0 : ∑ i ∈ p.members, ω i * t i = 0 := by
    have hcoord : ∀ c : Fin dK, ∑ i ∈ p.members, ω i * (k i c - p.kBar c) = 0 := by
      intro c
      have hmul : ∑ i ∈ p.members, ω i * (k i c - p.kBar c) =
          (∑ i ∈ p.members, ω i * k i c) - p.W * p.kBar c := by
        rw [hp.W_eq, Finset.sum_mul, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun i _ => by ring)
      rw [hmul, hp.kBar_eq c, sub_self]
    calc ∑ i ∈ p.members, ω i * t i
        = ∑ i ∈ p.members, ∑ c : Fin dK, τ * q c * (ω i * (k i c - p.kBar c)) := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          unfold t vecDot vecSub
          rw [Finset.mul_sum, Finset.mul_sum]
          refine Finset.sum_congr rfl (fun c _ => by ring)
      _ = ∑ c : Fin dK, ∑ i ∈ p.members, τ * q c * (ω i * (k i c - p.kBar c)) := Finset.sum_comm
      _ = ∑ c : Fin dK, τ * q c * (∑ i ∈ p.members, ω i * (k i c - p.kBar c)) := by
          refine Finset.sum_congr rfl (fun c _ => (Finset.mul_sum _ _ _).symm)
      _ = 0 := Finset.sum_eq_zero (fun c _ => by rw [hcoord c, mul_zero])
  have hsum_rem : ∑ i ∈ p.members, ω i * (Real.exp (t i) - (1 + t i)) ≤
      p.W * ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1) := by
    by_cases hΔ0 : Δ = 0
    · have hzero : ∀ i ∈ p.members, Real.exp (t i) - (1 + t i) = 0 := by
        intro i hi
        have hti : t i = 0 := abs_eq_zero.mp (le_antisymm (hΔ0 ▸ htabs i hi) (abs_nonneg _))
        rw [hti]; norm_num
      have hlhs : ∑ i ∈ p.members, ω i * (Real.exp (t i) - (1 + t i)) = 0 :=
        Finset.sum_eq_zero (fun i hi => by rw [hzero i hi, mul_zero])
      rw [hlhs, hΔ0]; norm_num
    · have hΔ_nn : 0 ≤ Δ := mul_nonneg (mul_nonneg hτ (Real.sqrt_nonneg _)) hp.R_nonneg
      have hΔ_pos : 0 < Δ := lt_of_le_of_ne hΔ_nn (Ne.symm hΔ0)
      have hchord : ∀ i ∈ p.members,
          Real.exp (t i) - (1 + t i) ≤
            ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1) +
            ((Real.exp Δ - Real.exp (-Δ)) / (2 * Δ) - 1) * t i := by
        intro i hi
        have hab := abs_le.mp (htabs i hi)
        set α := (Δ + t i) / (2 * Δ)
        set β := (Δ - t i) / (2 * Δ)
        have hα0 : 0 ≤ α := div_nonneg (by linarith) (by positivity)
        have hβ0 : 0 ≤ β := div_nonneg (by linarith) (by positivity)
        have hαβ : α + β = 1 := by dsimp only [α, β]; field_simp [ne_of_gt hΔ_pos]; ring
        have hcomb : α * Δ + β * (-Δ) = t i := by dsimp only [α, β]; field_simp [ne_of_gt hΔ_pos]; ring
        have hconv := convexOn_exp.2 (Set.mem_univ Δ) (Set.mem_univ (-Δ)) hα0 hβ0 hαβ
        simp only [smul_eq_mul] at hconv
        rw [hcomb] at hconv
        have hrhs : α * Real.exp Δ + β * Real.exp (-Δ) - (1 + t i) =
            ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1) +
            ((Real.exp Δ - Real.exp (-Δ)) / (2 * Δ) - 1) * t i := by
          dsimp only [α, β]; field_simp [ne_of_gt hΔ_pos]; ring
        linarith
      calc ∑ i ∈ p.members, ω i * (Real.exp (t i) - (1 + t i))
          ≤ ∑ i ∈ p.members, ω i * (((Real.exp Δ + Real.exp (-Δ)) / 2 - 1) +
              ((Real.exp Δ - Real.exp (-Δ)) / (2 * Δ) - 1) * t i) :=
            Finset.sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (hchord i hi)
              (le_of_lt (hp.prior_pos i hi)))
        _ = (∑ i ∈ p.members, ω i) * ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1) +
            ((Real.exp Δ - Real.exp (-Δ)) / (2 * Δ) - 1) * (∑ i ∈ p.members, ω i * t i) := by
            rw [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl (fun i _ => by ring)
        _ = p.W * ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1) := by
            rw [← hp.W_eq, hmean0, mul_zero, add_zero]
  constructor
  · rw [hdiff_eq]
    calc Real.sqrt (normSq (fun j => ∑ i ∈ p.members, r i * v i j))
        ≤ ∑ i ∈ p.members, r i * Real.sqrt (normSq (v i)) := htri p.members hr_nn
      _ ≤ ∑ i ∈ p.members, r i * M_v :=
          Finset.sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (hv i hi) (hr_nn i hi))
      _ = M_v * Real.exp m_c * (∑ i ∈ p.members, ω i * (Real.exp (t i) - (1 + t i))) := by
          rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun i _ => by dsimp only [r]; ring)
      _ ≤ M_v * Real.exp m_c * (p.W * ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1)) :=
          mul_le_mul_of_nonneg_left hsum_rem (mul_nonneg hMv (le_of_lt (Real.exp_pos m_c)))
      _ = p.W * M_v * Real.exp m_c * ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1) := by ring
  · intro hΔpos
    -- Show 2 * Δ < exp Δ - exp (-Δ) strictly on Δ > 0 using strict convexity / positive derivative
    have hderiv : ∀ x ∈ Set.Icc (0 : ℝ) Δ,
        HasDerivAt (fun s => Real.exp s - Real.exp (-s) - 2 * s)
          (Real.exp x + Real.exp (-x) - 2) x := by
      intro x _
      have hd1 := Real.hasDerivAt_exp x
      have hd2 : HasDerivAt (fun s => Real.exp (-s)) (-(Real.exp (-x))) x := by
        have h := (Real.hasDerivAt_exp (-x)).comp x (hasDerivAt_neg x)
        simpa [Function.comp_def] using h
      have hd3 : HasDerivAt (fun s : ℝ => 2 * s) 2 x := by
        simpa using (hasDerivAt_id x).const_mul (2 : ℝ)
      convert (hd1.sub hd2).sub hd3 using 1
      ring
    have hstrict_mono : StrictMonoOn (fun s => Real.exp s - Real.exp (-s) - 2 * s) (Set.Icc 0 Δ) := by
      refine strictMonoOn_of_deriv_pos (convex_Icc 0 Δ) ?_ ?_
      · exact (fun x hx => (hderiv x hx).continuousAt.continuousWithinAt)
      · intro x hx
        rw [interior_Icc] at hx
        rw [(hderiv x (Set.Ioo_subset_Icc_self hx)).deriv]
        have hgt : 1 < Real.exp x := Real.one_lt_exp_iff.mpr hx.1
        have hpos : 0 < Real.exp x := Real.exp_pos x
        have hprod : Real.exp x * Real.exp (-x) = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
        have hsq : 0 < (Real.exp x - 1) ^ 2 := sq_pos_of_pos (by linarith)
        have hid : Real.exp x * (Real.exp x + Real.exp (-x) - 2) = (Real.exp x - 1) ^ 2 := by
          calc Real.exp x * (Real.exp x + Real.exp (-x) - 2)
              = Real.exp x ^ 2 + Real.exp x * Real.exp (-x) - 2 * Real.exp x := by ring
            _ = Real.exp x ^ 2 + 1 - 2 * Real.exp x := by rw [hprod]
            _ = (Real.exp x - 1) ^ 2 := by ring
        nlinarith
    have hgt0 := hstrict_mono (Set.left_mem_Icc.mpr (le_of_lt hΔpos))
      (Set.right_mem_Icc.mpr (le_of_lt hΔpos)) hΔpos
    simp only [neg_zero, Real.exp_zero, sub_self, mul_zero] at hgt0
    unfold firstOrderRem
    linarith

/-- **Sharpness Attainment Witness for `cosh Δ - 1` (`page_firstOrderApprox_sharp_cosh_attains`):**
On 2 equal-weight records (`ω = 1`) with opposite unit keys `k = ±1`, identical unit payloads
`v = 1`, `q = 1`, and `τ = Δ ≥ 0`, the exact first-order page error attains
`W_p · M_v · exp(m_c) · ((exp Δ + exp (-Δ)) / 2 - 1)` identically! -/
theorem page_firstOrderApprox_sharp_cosh_attains (Δ : ℝ) :
    let ω : Fin 2 → ℝ := fun _ => 1
    let k : Fin 2 → Fin 1 → ℝ := fun i _ => if i = 0 then 1 else -1
    let v : Fin 2 → Fin 1 → ℝ := fun _ _ => 1
    let p := buildPageOf (Finset.univ : Finset (Fin 2)) ω k v
    let q : Fin 1 → ℝ := fun _ => 1
    Real.sqrt (normSq (vecSub
      (pageExactValueContrib p Δ q ω k v)
      (pageFirstOrderApprox p Δ q ω k v))) =
      p.W * 1 * Real.exp (pageCentroidScore Δ q p) * ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1) := by
  dsimp only
  let ω : Fin 2 → ℝ := fun _ => 1
  let k : Fin 2 → Fin 1 → ℝ := fun i _ => if i = 0 then 1 else -1
  let v : Fin 2 → Fin 1 → ℝ := fun _ _ => 1
  let p := buildPageOf (Finset.univ : Finset (Fin 2)) ω k v
  let q : Fin 1 → ℝ := fun _ => 1
  have hW : p.W = 2 := by
    unfold p buildPageOf ω; simp
  have hkBar : p.kBar = fun _ => 0 := by
    funext c; unfold p buildPageOf ω k
    simp [Fin.sum_univ_two]
  have hmc : pageCentroidScore Δ q p = 0 := by
    unfold pageCentroidScore vecDot; rw [hkBar]; simp
  have hvSum : p.vSum = fun _ => 2 := by
    funext j; unfold p buildPageOf ω v; simp
  have hfm : pageFirstMomentApply p q ω k v 0 = 0 := by
    unfold pageFirstMomentApply vecDot vecSub
    change ∑ i : Fin 2, ω i * (∑ c : Fin 1, q c * (k i c - p.kBar c)) * v i 0 = 0
    rw [hkBar]; simp [Fin.sum_univ_two, ω, k, v, q]
  have hex : pageExactValueContrib p Δ q ω k v 0 = Real.exp Δ + Real.exp (-Δ) := by
    unfold pageExactValueContrib vecDot
    change ∑ i : Fin 2, ω i * Real.exp (Δ * ∑ c : Fin 1, q c * k i c) * v i 0 = _
    simp [Fin.sum_univ_two, ω, k, v, q]
  have hap : pageFirstOrderApprox p Δ q ω k v 0 = 2 := by
    unfold pageFirstOrderApprox; rw [hmc, hvSum, hfm]; norm_num
  have hnn : 0 ≤ Real.exp Δ + Real.exp (-Δ) - 2 := by
    have hprod : Real.exp Δ * Real.exp (-Δ) = 1 := by
      rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    have hpos : 0 < Real.exp Δ := Real.exp_pos Δ
    have hid : Real.exp Δ * (Real.exp Δ + Real.exp (-Δ) - 2) = (Real.exp Δ - 1) ^ 2 := by
      calc Real.exp Δ * (Real.exp Δ + Real.exp (-Δ) - 2)
          = Real.exp Δ ^ 2 + Real.exp Δ * Real.exp (-Δ) - 2 * Real.exp Δ := by ring
        _ = Real.exp Δ ^ 2 + 1 - 2 * Real.exp Δ := by rw [hprod]
        _ = (Real.exp Δ - 1) ^ 2 := by ring
    nlinarith [sq_nonneg (Real.exp Δ - 1)]
  have hdiff : normSq (vecSub (pageExactValueContrib p Δ q ω k v) (pageFirstOrderApprox p Δ q ω k v)) =
      (Real.exp Δ + Real.exp (-Δ) - 2) ^ 2 := by
    unfold normSq vecSub; simp only [Fin.sum_univ_one, hex, hap]
  rw [hdiff, Real.sqrt_sq hnn, hW, hmc, Real.exp_zero]
  ring

/-- **First-Order Error Factor Strictly Beats Zero-Order `sharpTailFactor` & Is `≤ (3/4) Δ²` on `(0, 1]`:**
For every `0 < Δ ≤ 1`, the remainder factor satisfies BOTH `firstOrderRem Δ ≤ (3/4) Δ²` (`O(Δ²)`)
and `firstOrderRem Δ < sharpTailFactor Δ` (a worst-case error-factor comparison; sample-by-sample
actual approximation error depends on payload and score cancellation). -/
theorem firstOrderRem_lt_sharpTailFactor_on_unit {Δ : ℝ} (hΔ : 0 < Δ) (hΔ1 : Δ ≤ 1) :
    firstOrderRem Δ < sharpTailFactor Δ ∧ firstOrderRem Δ ≤ (3 / 4 : ℝ) * Δ ^ 2 := by
  have h1 : |Δ| ≤ 1 := by rwa [abs_of_pos hΔ]
  have h2 : |-Δ| ≤ 1 := by rwa [abs_neg]
  have hb1 := Real.exp_bound h1 (n := 4) (by norm_num)
  have hb2 := Real.exp_bound h2 (n := 4) (by norm_num)
  have hsum1 : ∑ m ∈ Finset.range 4, Δ ^ m / (m.factorial : ℝ) =
      1 + Δ + Δ ^ 2 / 2 + Δ ^ 3 / 6 := by
    simp [Finset.sum_range_succ, Nat.factorial]
  have hsum2 : ∑ m ∈ Finset.range 4, (-Δ) ^ m / (m.factorial : ℝ) =
      1 - Δ + Δ ^ 2 / 2 - Δ ^ 3 / 6 := by
    simp [Finset.sum_range_succ, Nat.factorial]
    ring
  rw [hsum1, abs_of_pos hΔ] at hb1
  rw [hsum2, abs_neg, abs_of_pos hΔ] at hb2
  have hu1 : Real.exp Δ ≤ 1 + Δ + Δ ^ 2 / 2 + Δ ^ 3 / 6 + Δ ^ 4 * (5 / 96) := by
    have hle := (abs_le.mp hb1).2
    norm_num [Nat.factorial] at hle
    linarith
  have hu2 : Real.exp (-Δ) ≤ 1 - Δ + Δ ^ 2 / 2 - Δ ^ 3 / 6 + Δ ^ 4 * (5 / 96) := by
    have hle := (abs_le.mp hb2).2
    norm_num [Nat.factorial] at hle
    linarith
  have hpow2 : Δ ^ 2 ≤ Δ := by nlinarith
  have hpow3 : Δ ^ 3 ≤ Δ ^ 2 := by nlinarith
  have hpow4 : Δ ^ 4 ≤ Δ ^ 2 := by nlinarith
  have hstrict : Real.exp Δ + Real.exp (-Δ) < 2 + 2 * Δ := by
    have hcomb : Real.exp Δ + Real.exp (-Δ) ≤ 2 + Δ ^ 2 + (5 / 48) * Δ ^ 4 := by linarith
    have hlt_lin : Δ ^ 2 + (5 / 48) * Δ ^ 4 < 2 * Δ := by nlinarith
    linarith
  unfold firstOrderRem sharpTailFactor
  refine ⟨lt_of_lt_of_le (by linarith) (le_max_left _ _), ?_⟩
  nlinarith

/-! ### I.4 Hierarchical Semantic Tree Partition Refinement (`Workstream A2`) -/

/-- Exact hierarchical conservation: replacing a parent page `P` by a disjoint partition of child
pages `children` preserves total prior mass, value sum, and exact unnormalized attention contribution
identically. -/
theorem hierarchical_partition_conservation {ι C : Type*} [DecidableEq ι] {dK dV : ℕ}
    {parent : SemanticPage ι dK dV} {children : Finset C} {childOf : C → SemanticPage ι dK dV}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition parent.members children childOf ω k v)
    (hp : PageValid parent ω k v) (τ : ℝ) (q : Fin dK → ℝ) :
    parent.W = ∑ c ∈ children, (childOf c).W ∧
      (∀ j : Fin dV, parent.vSum j = ∑ c ∈ children, (childOf c).vSum j) ∧
      pageExactValueContrib parent τ q ω k v =
        fun j => ∑ c ∈ children, pageExactValueContrib (childOf c) τ q ω k v j := by
  have hmem : parent.members = children.biUnion (fun c => (childOf c).members) := hpart.cover.symm
  refine ⟨?_, ?_, ?_⟩
  · rw [hp.W_eq, hmem, Finset.sum_biUnion hpart.disjoint]
    exact Finset.sum_congr rfl (fun c hc => (hpart.valid c hc).W_eq.symm)
  · intro j
    rw [hp.vSum_eq j, hmem, Finset.sum_biUnion hpart.disjoint]
    exact Finset.sum_congr rfl (fun c hc => ((hpart.valid c hc).vSum_eq j).symm)
  · funext j
    unfold pageExactValueContrib
    rw [hmem, Finset.sum_biUnion hpart.disjoint]

/-- **Monotone Jensen Lower-Bound Tightening Under Hierarchical Refinement (`Workstream A2`):**
Splitting a parent page `P` into any disjoint valid partition `children` weakly INCREASES the
weighted Jensen lower bound `Z_lb`:
`W_P exp(m_P) ≤ ∑_c W_c exp(m_c)`. -/
theorem hierarchical_refinement_jensen_monotone {ι C : Type*} [DecidableEq ι]
    {dK dV : ℕ} {parent : SemanticPage ι dK dV} {children : Finset C}
    {childOf : C → SemanticPage ι dK dV}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition parent.members children childOf ω k v)
    (hp : PageValid parent ω k v) (τ : ℝ) (q : Fin dK → ℝ) :
    parent.W * Real.exp (pageCentroidScore τ q parent) ≤
      ∑ c ∈ children, (childOf c).W * Real.exp (pageCentroidScore τ q (childOf c)) := by
  have hWsum : ∑ c ∈ children, (childOf c).W = parent.W :=
    (hierarchical_partition_conservation hpart hp τ q).1.symm
  have hscore_avg : ∑ c ∈ children, (childOf c).W * pageCentroidScore τ q (childOf c) =
      parent.W * pageCentroidScore τ q parent := by
    have hchild : ∀ c ∈ children,
        (childOf c).W * pageCentroidScore τ q (childOf c) =
          ∑ i ∈ (childOf c).members, ω i * (τ * vecDot q (k i)) := by
      intro c hc
      have hvc := hpart.valid c hc
      unfold pageCentroidScore vecDot
      calc (childOf c).W * (τ * ∑ d : Fin dK, q d * (childOf c).kBar d)
          = τ * ∑ d : Fin dK, q d * ((childOf c).W * (childOf c).kBar d) := by
            rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
            refine Finset.sum_congr rfl (fun d _ => by ring)
        _ = τ * ∑ d : Fin dK, q d * (∑ i ∈ (childOf c).members, ω i * k i d) := by
            congr 1
            refine Finset.sum_congr rfl (fun d _ => ?_)
            rw [hvc.kBar_eq d]
        _ = ∑ i ∈ (childOf c).members, ω i * (τ * ∑ d : Fin dK, q d * k i d) := by
            calc τ * ∑ d : Fin dK, q d * ∑ i ∈ (childOf c).members, ω i * k i d
                = ∑ d : Fin dK, ∑ i ∈ (childOf c).members, τ * q d * (ω i * k i d) := by
                  rw [Finset.mul_sum]
                  refine Finset.sum_congr rfl (fun d _ => ?_)
                  rw [Finset.mul_sum, Finset.mul_sum]
                  refine Finset.sum_congr rfl (fun i _ => by ring)
              _ = ∑ i ∈ (childOf c).members, ∑ d : Fin dK, τ * q d * (ω i * k i d) :=
                  Finset.sum_comm
              _ = ∑ i ∈ (childOf c).members, ω i * (τ * ∑ d : Fin dK, q d * k i d) := by
                  refine Finset.sum_congr rfl (fun i _ => ?_)
                  rw [Finset.mul_sum, Finset.mul_sum]
                  refine Finset.sum_congr rfl (fun d _ => by ring)
    have hpar : parent.W * pageCentroidScore τ q parent =
        ∑ i ∈ parent.members, ω i * (τ * vecDot q (k i)) := by
      unfold pageCentroidScore vecDot
      calc parent.W * (τ * ∑ d : Fin dK, q d * parent.kBar d)
          = τ * ∑ d : Fin dK, q d * (parent.W * parent.kBar d) := by
            rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
            refine Finset.sum_congr rfl (fun d _ => by ring)
        _ = τ * ∑ d : Fin dK, q d * (∑ i ∈ parent.members, ω i * k i d) := by
            congr 1
            refine Finset.sum_congr rfl (fun d _ => ?_)
            rw [hp.kBar_eq d]
        _ = ∑ i ∈ parent.members, ω i * (τ * ∑ d : Fin dK, q d * k i d) := by
            calc τ * ∑ d : Fin dK, q d * ∑ i ∈ parent.members, ω i * k i d
                = ∑ d : Fin dK, ∑ i ∈ parent.members, τ * q d * (ω i * k i d) := by
                  rw [Finset.mul_sum]
                  refine Finset.sum_congr rfl (fun d _ => ?_)
                  rw [Finset.mul_sum, Finset.mul_sum]
                  refine Finset.sum_congr rfl (fun i _ => by ring)
              _ = ∑ i ∈ parent.members, ∑ d : Fin dK, τ * q d * (ω i * k i d) :=
                  Finset.sum_comm
              _ = ∑ i ∈ parent.members, ω i * (τ * ∑ d : Fin dK, q d * k i d) := by
                  refine Finset.sum_congr rfl (fun i _ => ?_)
                  rw [Finset.mul_sum, Finset.mul_sum]
                  refine Finset.sum_congr rfl (fun d _ => by ring)
    rw [Finset.sum_congr rfl hchild, ← Finset.sum_biUnion hpart.disjoint, hpart.cover, ← hpar]
  have hj := ConvexOn.map_sum_le convexOn_exp
    (t := children)
    (w := fun c => (childOf c).W / parent.W)
    (p := fun c => pageCentroidScore τ q (childOf c))
    (fun c hc => div_nonneg (le_of_lt (hpart.valid c hc).W_pos) (le_of_lt hp.W_pos))
    (by rw [← Finset.sum_div, hWsum, div_self (ne_of_gt hp.W_pos)])
    (fun _ _ => Set.mem_univ _)
  have harg : ∑ c ∈ children, ((childOf c).W / parent.W) • pageCentroidScore τ q (childOf c) =
      pageCentroidScore τ q parent := by
    simp only [smul_eq_mul]
    calc ∑ c ∈ children, (childOf c).W / parent.W * pageCentroidScore τ q (childOf c)
        = (∑ c ∈ children, (childOf c).W * pageCentroidScore τ q (childOf c)) / parent.W := by
          rw [Finset.sum_div]
          refine Finset.sum_congr rfl (fun c _ => by ring)
      _ = parent.W * pageCentroidScore τ q parent / parent.W := by rw [hscore_avg]
      _ = pageCentroidScore τ q parent := mul_div_cancel_left₀ _ (ne_of_gt hp.W_pos)
  rw [harg] at hj
  simp only [smul_eq_mul] at hj
  have hmul := mul_le_mul_of_nonneg_left hj (le_of_lt hp.W_pos)
  calc parent.W * Real.exp (pageCentroidScore τ q parent)
      ≤ parent.W * ∑ c ∈ children, (childOf c).W / parent.W * Real.exp (pageCentroidScore τ q (childOf c)) := hmul
    _ = ∑ c ∈ children, (childOf c).W * Real.exp (pageCentroidScore τ q (childOf c)) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun c _ => ?_)
        field_simp [ne_of_gt hp.W_pos]

/-! ============================================================================================
# PART II — Workstream B: `ChordVision` v6.7 (`V7`/`V8` Strictly `O(P)` Bidirectional Vision)
============================================================================================ -/

/-! ### Shared Euclidean, Grid, and Matrix Geometry Primitives -/

/-- Non-periodic 2D patch grid `Fin H × Fin W`. -/
abbrev Grid (H W : ℕ) := Fin H × Fin W

/-- Euclidean `n`-space (`ℓ₂` norm, distinct from Mathlib's sup-norm on `Fin n → ℝ`). -/
abbrev Vec (n : ℕ) := EuclideanSpace ℝ (Fin n)

/-- Real `m × n` rectangular matrix. -/
abbrev Rect (m n : ℕ) := Matrix (Fin m) (Fin n) ℝ

/-- Exact natural-number absolute difference `|a - b| = (a - b) + (b - a)`. -/
def natDist (a b : ℕ) : ℕ := (a - b) + (b - a)

theorem natDist_self (a : ℕ) : natDist a a = 0 := by unfold natDist; omega
theorem natDist_comm (a b : ℕ) : natDist a b = natDist b a := by unfold natDist; omega
theorem natDist_triangle (a b c : ℕ) : natDist a c ≤ natDist a b + natDist b c := by
  unfold natDist; omega
theorem natDist_eq_zero_iff (a b : ℕ) : natDist a b = 0 ↔ a = b := by unfold natDist; omega

/-- Manhattan (`L₁`) distance on a 2D patch grid. -/
def gridL1 {H W : ℕ} (p q : Grid H W) : ℕ :=
  natDist p.1.val q.1.val + natDist p.2.val q.2.val

/-- Chebyshev (`L_∞`) distance on a 2D patch grid. -/
def gridLinf {H W : ℕ} (p q : Grid H W) : ℕ :=
  max (natDist p.1.val q.1.val) (natDist p.2.val q.2.val)

/-- Row-stochastic predicate on a real matrix (nonnegative entries, every row sums to `1`). -/
def rowStochastic {m n : ℕ} (A : Rect m n) : Prop :=
  (∀ i j, 0 ≤ A i j) ∧ (∀ i, ∑ j : Fin n, A i j = 1)

/-- Normalized positive-kernel attention matrix `D⁻¹ (U Vᵀ)` where `D_ii = ∑_j (U Vᵀ)_{ij}`. -/
noncomputable def posKernelRoute {P r : ℕ} (U V : Rect P r) : Rect P P :=
  let M := U * V.transpose
  Matrix.diagonal (fun i => (∑ j : Fin P, M i j)⁻¹) * M

/-- Entrywise Frobenius inner product `⟨A, B⟩_F = ∑_{i, j} A_{ij} B_{ij}`. -/
def frobInner {m n : ℕ} (A B : Rect m n) : ℝ :=
  ∑ i : Fin m, ∑ j : Fin n, A i j * B i j

/-- Squared Frobenius norm `‖A‖_F² = ⟨A, A⟩_F`. -/
def frobSqRect {m n : ℕ} (A : Rect m n) : ℝ := frobInner A A

/-- Induced Euclidean operator (spectral) norm `‖A‖_{2→2}` via `EuclideanSpace ℝ`. -/
noncomputable def opNormRect {m n : ℕ} (A : Rect m n) : ℝ :=
  ‖A.toEuclideanLin.toContinuousLinearMap‖

theorem vec_norm_sq_eq_normSq {n : ℕ} (x : Vec n) :
    ‖x‖ ^ 2 = normSq x.ofLp := by
  rw [EuclideanSpace.norm_sq_eq]
  unfold normSq
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [Real.norm_eq_abs, sq_abs]

theorem frobSqRect_nonneg {m n : ℕ} (A : Rect m n) : 0 ≤ frobSqRect A := by
  unfold frobSqRect frobInner
  refine Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => mul_self_nonneg _))

theorem frobInner_symm {m n : ℕ} (A B : Rect m n) : frobInner A B = frobInner B A := by
  unfold frobInner
  refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => mul_comm _ _))

theorem frobInner_add_left {m n : ℕ} (A B C : Rect m n) :
    frobInner (A + B) C = frobInner A C + frobInner B C := by
  unfold frobInner
  simp_rw [Matrix.add_apply, add_mul, Finset.sum_add_distrib]

theorem frobInner_smul_left {m n : ℕ} (c : ℝ) (A B : Rect m n) :
    frobInner (c • A) B = c * frobInner A B := by
  unfold frobInner
  simp_rw [Matrix.smul_apply, smul_eq_mul, mul_assoc, ← Finset.mul_sum]

theorem frobInner_transpose {m n : ℕ} (A B : Rect m n) :
    frobInner A.transpose B.transpose = frobInner A B := by
  unfold frobInner
  rw [Finset.sum_comm]
  rfl

theorem toEuclideanLin_ofLp {m n : ℕ} (A : Rect m n) (x : Vec n) (i : Fin m) :
    (A.toEuclideanLin x).ofLp i = (A.mulVec x.ofLp) i := by
  simp [Matrix.toEuclideanLin]

theorem toEuclideanLin_adjoint {m n : ℕ} (A : Rect m n) (x : Vec n) (y : Vec m) :
    inner ℝ (A.toEuclideanLin x) y = inner ℝ x (A.transpose.toEuclideanLin y) := by
  rw [EuclideanSpace.inner_eq_star_dotProduct, EuclideanSpace.inner_eq_star_dotProduct]
  simp [Matrix.toEuclideanLin, Matrix.dotProduct_mulVec, Matrix.mulVec_transpose]

theorem toEuclideanLin_mul {m k n : ℕ} (A : Rect m k) (B : Rect k n) (x : Vec n) :
    (A * B).toEuclideanLin x = A.toEuclideanLin (B.toEuclideanLin x) := by
  ext i
  simp [Matrix.toEuclideanLin, Matrix.mulVec_mulVec]

theorem toEuclideanLin_one {n : ℕ} (x : Vec n) :
    ((1 : Rect n n).toEuclideanLin x) = x := by
  ext i
  simp [Matrix.toEuclideanLin]

theorem opNormRect_nonneg {m n : ℕ} (A : Rect m n) : 0 ≤ opNormRect A :=
  norm_nonneg _

theorem opNormRect_mulVec_le {m n : ℕ} (A : Rect m n) (x : Vec n) :
    ‖A.toEuclideanLin x‖ ≤ opNormRect A * ‖x‖ :=
  A.toEuclideanLin.toContinuousLinearMap.le_opNorm x

theorem opNormRect_le_iff {m n : ℕ} {A : Rect m n} {M : ℝ} (hM : 0 ≤ M) :
    opNormRect A ≤ M ↔ ∀ x : Vec n, ‖A.toEuclideanLin x‖ ≤ M * ‖x‖ := by
  constructor
  · intro h x
    exact (opNormRect_mulVec_le A x).trans (mul_le_mul_of_nonneg_right h (norm_nonneg x))
  · intro h
    exact ContinuousLinearMap.opNorm_le_bound _ hM h

theorem finrank_range_toEuclideanLin_eq_rank {m n : ℕ} (A : Rect m n) :
    Module.finrank ℝ (LinearMap.range A.toEuclideanLin) = A.rank := by
  let eM : (Fin m → ℝ) ≃ₗ[ℝ] Vec m := (EuclideanSpace.equiv (Fin m) ℝ).symm.toLinearEquiv
  let eN : Vec n ≃ₗ[ℝ] (Fin n → ℝ) := (EuclideanSpace.equiv (Fin n) ℝ).toLinearEquiv
  have heq : A.toEuclideanLin = eM.toLinearMap.comp (A.mulVecLin.comp eN.toLinearMap) := by
    ext x i; rfl
  rw [heq, LinearMap.range_comp, LinearMap.range_comp,
      LinearMap.range_eq_top.mpr eN.surjective, Submodule.map_top]
  exact LinearEquiv.finrank_map_eq eM (LinearMap.range A.mulVecLin)

/-- **Bessel Frobenius Lower Bound for Any Orthonormal Family:**
For any orthonormal family `u : ι → Vec n` on a finite index type `ι`,
`∑ t, ‖A u_t‖₂² ≤ ‖A‖_F²`. -/
theorem sum_norm_sq_orthonormal_le_frobSqRect {m n : ℕ} {ι : Type*} [Fintype ι]
    (A : Rect m n) {u : ι → Vec n} (hu : Orthonormal ℝ u) :
    ∑ t : ι, ‖A.toEuclideanLin (u t)‖ ^ 2 ≤ frobSqRect A := by
  let row : Fin m → Vec n := fun i => (EuclideanSpace.equiv (Fin n) ℝ).symm (A i)
  have hterm : ∀ t : ι, ‖A.toEuclideanLin (u t)‖ ^ 2 =
      ∑ i : Fin m, ‖inner ℝ (u t) (row i)‖ ^ 2 := by
    intro t
    rw [EuclideanSpace.norm_sq_eq]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    have hcoord : (A.toEuclideanLin (u t)).ofLp i = inner ℝ (u t) (row i) := by
      rw [toEuclideanLin_ofLp, EuclideanSpace.inner_eq_star_dotProduct]
      simp [row, Matrix.mulVec, dotProduct]
    rw [hcoord]
  calc ∑ t : ι, ‖A.toEuclideanLin (u t)‖ ^ 2
      = ∑ t : ι, ∑ i : Fin m, ‖inner ℝ (u t) (row i)‖ ^ 2 :=
        Finset.sum_congr rfl (fun t _ => hterm t)
    _ = ∑ i : Fin m, ∑ t : ι, ‖inner ℝ (u t) (row i)‖ ^ 2 := Finset.sum_comm
    _ ≤ ∑ i : Fin m, ‖row i‖ ^ 2 :=
        Finset.sum_le_sum (fun i _ => hu.sum_inner_products_le (row i))
    _ = frobSqRect A := by
        unfold frobSqRect frobInner
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [EuclideanSpace.norm_sq_eq]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        simp [row, Real.norm_eq_abs, sq]

/-- Exact Parseval identity: for any `OrthonormalBasis ι ℝ (Vec n)`,
`∑ t, ‖A b_t‖₂² = ‖A‖_F²`. -/
theorem sum_norm_sq_orthonormalBasis_eq_frobSqRect {m n : ℕ} {ι : Type*} [Fintype ι]
    (A : Rect m n) (b : OrthonormalBasis ι ℝ (Vec n)) :
    ∑ t : ι, ‖A.toEuclideanLin (b t)‖ ^ 2 = frobSqRect A := by
  let row : Fin m → Vec n := fun i => (EuclideanSpace.equiv (Fin n) ℝ).symm (A i)
  have hterm : ∀ t : ι, ‖A.toEuclideanLin (b t)‖ ^ 2 =
      ∑ i : Fin m, ‖inner ℝ (b t) (row i)‖ ^ 2 := by
    intro t
    rw [EuclideanSpace.norm_sq_eq]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    have hcoord : (A.toEuclideanLin (b t)).ofLp i = inner ℝ (b t) (row i) := by
      rw [toEuclideanLin_ofLp, EuclideanSpace.inner_eq_star_dotProduct]
      simp [row, Matrix.mulVec, dotProduct]
    rw [hcoord]
  calc ∑ t : ι, ‖A.toEuclideanLin (b t)‖ ^ 2
      = ∑ t : ι, ∑ i : Fin m, ‖inner ℝ (b t) (row i)‖ ^ 2 :=
        Finset.sum_congr rfl (fun t _ => hterm t)
    _ = ∑ i : Fin m, ∑ t : ι, ‖inner ℝ (b t) (row i)‖ ^ 2 := Finset.sum_comm
    _ = ∑ i : Fin m, ‖row i‖ ^ 2 :=
        Finset.sum_congr rfl (fun i _ => b.sum_sq_norm_inner_right (row i))
    _ = frobSqRect A := by
        unfold frobSqRect frobInner
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [EuclideanSpace.norm_sq_eq]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        simp [row, Real.norm_eq_abs, sq]

/-! ### II.1 Positive-Kernel Rank Obstruction & Optimal Address Concentration (`Section A`) -/

/-- **Positive-Kernel Rank Obstruction (`positive_kernel_rank_le`):**
Any row-normalized positive-kernel attention matrix `A = D⁻¹ (U Vᵀ)` with `U, V ∈ ℝ^{P × r}` has
`rank(A) ≤ min P r` (and in particular `rank(A) ≤ r`). -/
theorem positive_kernel_rank_le {P r : ℕ} (U V : Rect P r) :
    (posKernelRoute U V).rank ≤ min P r := by
  unfold posKernelRoute
  refine le_min (Matrix.rank_le_height _) ?_
  calc (Matrix.diagonal (fun i => (∑ j : Fin P, (U * V.transpose) i j)⁻¹) * (U * V.transpose)).rank
      ≤ (U * V.transpose).rank := Matrix.rank_mul_le_right _ _
    _ ≤ U.rank := Matrix.rank_mul_le_left _ _
    _ ≤ r := Matrix.rank_le_width U

/-- **Cell-Routing Rank Obstruction (`cell_route_rank_le`):**
Composing any rank-`≤ r` attention matrix `A` with arbitrary query-selection `L` and
cell-expansion `R` preserves `rank(L A R) ≤ r`. -/
theorem cell_route_rank_le {K P r : ℕ} (L : Rect K P) (A : Rect P P) (R : Rect P K)
    (hA : A.rank ≤ r) :
    (L * A * R).rank ≤ r := by
  calc (L * A * R).rank
      ≤ (L * A).rank := Matrix.rank_mul_le_left _ _
    _ ≤ A.rank := Matrix.rank_mul_le_right _ _
    _ ≤ r := hA

/-- **Exact Lookup Requires Rank `r ≥ K` (`exact_lookup_requires_rank`):**
If `B ∈ ℝ^{K × K}` implements exact independent address lookup (`B = I_K`) and has `rank(B) ≤ r`,
then `K ≤ r`. -/
theorem exact_lookup_requires_rank {K r : ℕ} {B : Rect K K}
    (hI : B = 1) (hB : B.rank ≤ r) : K ≤ r := by
  rw [hI, Matrix.rank_one, Fintype.card_fin] at hB
  exact hB

/-- **Strictly Positive Kernel Cannot Implement Exact Identity Lookup (`strict_positive_lookup_impossible`):**
For `K > 1`, `r > 0`, and strictly positive feature matrices `U, V ∈ ℝ_{>0}^{K × r}`, every entry
of `posKernelRoute U V` is strictly positive, so `posKernelRoute U V ≠ 1`. -/
theorem strict_positive_lookup_impossible {K r : ℕ} (hK : 1 < K) (hr : 0 < r)
    {U V : Rect K r} (hU : ∀ i a, 0 < U i a) (hV : ∀ j a, 0 < V j a) :
    posKernelRoute U V ≠ 1 := by
  intro heq
  let i0 : Fin K := ⟨0, by omega⟩
  let j1 : Fin K := ⟨1, hK⟩
  have hne : i0 ≠ j1 := by simp [i0, j1]
  have hentry := congr_fun (congr_fun heq i0) j1
  have h1 : (1 : Rect K K) i0 j1 = 0 := Matrix.one_apply_ne hne
  have hMpos : ∀ u v : Fin K, 0 < (U * V.transpose) u v := by
    intro u v
    rw [Matrix.mul_apply]
    exact Finset.sum_pos
      (fun a _ => mul_pos (hU u a) (hV v a))
      ⟨⟨0, hr⟩, Finset.mem_univ _⟩
  have hZpos : 0 < ∑ v : Fin K, (U * V.transpose) i0 v :=
    Finset.sum_pos (fun v _ => hMpos i0 v) ⟨i0, Finset.mem_univ _⟩
  have hpos : 0 < posKernelRoute U V i0 j1 := by
    unfold posKernelRoute
    simp only [Matrix.diagonal_mul]
    exact mul_pos (inv_pos.mpr hZpos) (hMpos i0 j1)
  linarith

/-- **Rank-Deficient Identity Spectral Lower Bound (`rank_deficient_identity_op_lower`):**
Every `B ∈ ℝ^{K × K}` with `rank(B) < K` satisfies `1 ≤ ‖I_K - B‖_{2→2}`. -/
theorem rank_deficient_identity_op_lower {K : ℕ} {B : Rect K K} (hB : B.rank < K) :
    1 ≤ opNormRect (1 - B) := by
  have hrn := LinearMap.finrank_range_add_finrank_ker B.toEuclideanLin
  rw [finrank_range_toEuclideanLin_eq_rank, finrank_euclideanSpace_fin] at hrn
  have hker_pos : 0 < Module.finrank ℝ (LinearMap.ker B.toEuclideanLin) := by omega
  have hker_nt : Nontrivial (LinearMap.ker B.toEuclideanLin) :=
    Module.nontrivial_of_finrank_pos hker_pos
  obtain ⟨⟨v, hv⟩, hv0⟩ := exists_ne (0 : LinearMap.ker B.toEuclideanLin)
  have hv_ne : v ≠ 0 := fun h => hv0 (Subtype.ext h)
  have hv_norm : 0 < ‖v‖ := norm_pos_iff.mpr hv_ne
  have hBv : B.toEuclideanLin v = 0 := LinearMap.mem_ker.mp hv
  have hdiff : (1 - B).toEuclideanLin v = v := by
    rw [map_sub, LinearMap.sub_apply, toEuclideanLin_one, hBv, sub_zero]
  have hle := opNormRect_mulVec_le (1 - B) v
  rw [hdiff] at hle
  nlinarith

/-- **Sharp Arbitrary-Rank Frobenius Lower Bound (`rank_identity_frob_lower`):**
Every `B ∈ ℝ^{K × K}` with `rank(B) ≤ r ≤ K` satisfies `K - r ≤ ‖I_K - B‖_F²`.
(Proved directly via an orthonormal basis of `ker B` and Bessel's inequality, avoiding full
Eckart–Young.) -/
theorem rank_identity_frob_lower {K r : ℕ} {B : Rect K K}
    (hB : B.rank ≤ r) (hrK : r ≤ K) :
    (K - r : ℝ) ≤ frobSqRect (1 - B) := by
  have hrn := LinearMap.finrank_range_add_finrank_ker B.toEuclideanLin
  rw [finrank_range_toEuclideanLin_eq_rank, finrank_euclideanSpace_fin] at hrn
  set d := Module.finrank ℝ (LinearMap.ker B.toEuclideanLin)
  let b := stdOrthonormalBasis ℝ (LinearMap.ker B.toEuclideanLin)
  let u : Fin d → Vec K := fun t => (b t : Vec K)
  have hu_orth : Orthonormal ℝ u := by
    refine ⟨fun t => ?_, fun s t hst => ?_⟩
    · exact b.orthonormal.1 t
    · exact b.orthonormal.2 hst
  have hu_norm : ∀ t : Fin d, ‖(1 - B).toEuclideanLin (u t)‖ ^ 2 = 1 := by
    intro t
    have hBt : B.toEuclideanLin (u t) = 0 := LinearMap.mem_ker.mp (b t).property
    have h1 : (1 - B).toEuclideanLin (u t) = u t := by
      rw [map_sub, LinearMap.sub_apply, toEuclideanLin_one, hBt, sub_zero]
    rw [h1, hu_orth.1 t, one_pow]
  have hbessel := sum_norm_sq_orthonormal_le_frobSqRect (1 - B) hu_orth
  have hsum : ∑ t : Fin d, ‖(1 - B).toEuclideanLin (u t)‖ ^ 2 = (d : ℝ) := by
    simp_rw [hu_norm]
    simp
  rw [hsum] at hbessel
  have hd_ge : K - r ≤ d := by omega
  have hcast : (K - r : ℝ) ≤ (d : ℝ) := by
    have h1 : ((K - r : ℕ) : ℝ) ≤ (d : ℝ) := Nat.cast_le.mpr hd_ge
    rwa [Nat.cast_sub hrK] at h1
  exact hcast.trans hbessel

/-- **Attainment of Frobenius Lower Bound by Row-Stochastic Partition Projection (`partition_projection_attains_lower`):**
For every `1 ≤ r ≤ K`, there exist row-stochastic `U ∈ ℝ^{K × r}` and `V ∈ ℝ^{r × K}` such that
`B = U * V` is row-stochastic, `B.rank ≤ r`, and `‖I_K - B‖_F² = K - r`. -/
theorem partition_projection_attains_lower {K r : ℕ} (hr1 : 1 ≤ r) (hrK : r ≤ K) :
    ∃ (U : Rect K r) (V : Rect r K),
      rowStochastic U ∧ rowStochastic V ∧ rowStochastic (U * V) ∧
      (U * V).rank ≤ r ∧ frobSqRect (1 - U * V) = (K - r : ℝ) := by
  let grp : Fin K → Fin r := fun i => ⟨i.val % r, Nat.mod_lt _ (by omega)⟩
  let cls : Fin r → Finset (Fin K) := fun a => Finset.univ.filter (fun i => grp i = a)
  have hcls_ne : ∀ a : Fin r, (cls a).Nonempty := by
    intro a
    refine ⟨⟨a.val, lt_of_lt_of_le a.isLt hrK⟩, ?_⟩
    simp [cls, grp, Nat.mod_eq_of_lt a.isLt]
  have hcls_pos : ∀ a : Fin r, (0 : ℝ) < ((cls a).card : ℝ) :=
    fun a => Nat.cast_pos.mpr (Finset.card_pos.mpr (hcls_ne a))
  let U : Rect K r := fun i a => if grp i = a then 1 else 0
  let V : Rect r K := fun a j => if grp j = a then 1 / ((cls a).card : ℝ) else 0
  have hU_st : rowStochastic U := by
    refine ⟨fun i a => by dsimp only [U]; split_ifs <;> norm_num, fun i => ?_⟩
    simp [U]
  have hV_st : rowStochastic V := by
    refine ⟨fun a j => by
      dsimp only [V]
      split_ifs
      · exact div_nonneg zero_le_one (le_of_lt (hcls_pos a))
      · exact le_rfl,
      fun a => ?_⟩
    dsimp only [V]
    rw [← Finset.sum_filter]
    change ∑ _j ∈ cls a, (1 : ℝ) / ((cls a).card : ℝ) = 1
    rw [Finset.sum_const, nsmul_eq_mul, mul_one_div_cancel (ne_of_gt (hcls_pos a))]
  have hUV_entry : ∀ i j : Fin K,
      (U * V) i j = if grp i = grp j then 1 / ((cls (grp i)).card : ℝ) else 0 := by
    intro i j
    rw [Matrix.mul_apply]
    dsimp only [U, V]
    have hsimp : ∑ a : Fin r, (if grp i = a then (1 : ℝ) else 0) *
        (if grp j = a then 1 / ((cls a).card : ℝ) else 0) =
        (if grp j = grp i then 1 / ((cls (grp i)).card : ℝ) else 0) := by
      rw [Finset.sum_eq_single (grp i)]
      · simp
      · intro a _ ha
        simp [Ne.symm ha]
      · intro h; exact absurd (Finset.mem_univ _) h
    rw [hsimp]
    by_cases h : grp i = grp j
    · simp [h]
    · simp [h, Ne.symm h]
  have hUV_st : rowStochastic (U * V) := by
    refine ⟨fun i j => ?_, fun i => ?_⟩
    · rw [hUV_entry]
      split_ifs
      · exact div_nonneg zero_le_one (le_of_lt (hcls_pos _))
      · exact le_rfl
    · simp_rw [hUV_entry]
      have hfilt : ∑ j : Fin K, (if grp i = grp j then 1 / ((cls (grp i)).card : ℝ) else 0) =
          ∑ _j ∈ cls (grp i), (1 : ℝ) / ((cls (grp i)).card : ℝ) := by
        rw [← Finset.sum_filter]
        refine Finset.sum_congr ?_ (fun _ _ => rfl)
        ext j; simp [cls, eq_comm]
      rw [hfilt, Finset.sum_const, nsmul_eq_mul, mul_one_div_cancel (ne_of_gt (hcls_pos _))]
  have hrank : (U * V).rank ≤ r :=
    (Matrix.rank_mul_le_left U V).trans (Matrix.rank_le_width U)
  have hfrob : frobSqRect (1 - U * V) = (K - r : ℝ) := by
    unfold frobSqRect frobInner
    have hrow : ∀ i : Fin K,
        ∑ j : Fin K, ((1 - U * V : Rect K K) i j) * ((1 - U * V : Rect K K) i j) =
          1 - 1 / ((cls (grp i)).card : ℝ) := by
      intro i
      have hterm : ∀ j : Fin K,
          ((1 - U * V : Rect K K) i j) * ((1 - U * V : Rect K K) i j) =
            (if i = j then 1 else 0) - 2 * (if i = j then (U * V) i j else 0) +
              ((U * V) i j) ^ 2 := by
        intro j
        simp only [Matrix.sub_apply, Matrix.one_apply]
        by_cases h : i = j <;> simp [h] <;> ring
      simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      have hs1 : ∑ j : Fin K, (if i = j then (1 : ℝ) else 0) = 1 := by simp
      have hs2 : ∑ j : Fin K, (if i = j then (U * V) i j else 0) =
          1 / ((cls (grp i)).card : ℝ) := by
        rw [Finset.sum_eq_single i]
        · simp [hUV_entry]
        · intro j _ hji; simp [Ne.symm hji]
        · intro h; exact absurd (Finset.mem_univ _) h
      have hs3 : ∑ j : Fin K, ((U * V) i j) ^ 2 = 1 / ((cls (grp i)).card : ℝ) := by
        simp_rw [hUV_entry]
        have hsq : ∀ j : Fin K,
            (if grp i = grp j then 1 / ((cls (grp i)).card : ℝ) else 0) ^ 2 =
              if grp i = grp j then (1 / ((cls (grp i)).card : ℝ)) ^ 2 else 0 := by
          intro j; split_ifs <;> norm_num
        simp_rw [hsq, ← Finset.sum_filter]
        have hfeq : Finset.univ.filter (fun j : Fin K => grp i = grp j) = cls (grp i) := by
          ext j; simp [cls, eq_comm]
        rw [hfeq, Finset.sum_const, nsmul_eq_mul]
        have hp := ne_of_gt (hcls_pos (grp i))
        field_simp [hp]
      rw [hs1, hs2, hs3]
      ring
    change ∑ i : Fin K, ∑ j : Fin K, ((1 - U * V : Rect K K) i j) * ((1 - U * V : Rect K K) i j) = (K - r : ℝ)
    simp_rw [hrow, Finset.sum_sub_distrib]
    have hsum1 : ∑ _i : Fin K, (1 : ℝ) = (K : ℝ) := by simp
    have hsum2 : ∑ i : Fin K, 1 / ((cls (grp i)).card : ℝ) = (r : ℝ) := by
      have hfib := Finset.sum_fiberwise_of_maps_to (s := Finset.univ) (t := Finset.univ)
        (g := grp) (f := fun i => (1 : ℝ) / ((cls (grp i)).card : ℝ)) (fun _ _ => Finset.mem_univ _)
      rw [← hfib]
      have hgroup : ∀ a : Fin r,
          ∑ i ∈ Finset.univ.filter (fun i => grp i = a), 1 / ((cls (grp i)).card : ℝ) = 1 := by
        intro a
        have hcongr : ∑ i ∈ cls a, 1 / ((cls (grp i)).card : ℝ) =
            ∑ _i ∈ cls a, (1 : ℝ) / ((cls a).card : ℝ) := by
          refine Finset.sum_congr rfl (fun i hi => ?_)
          have hgi : grp i = a := (Finset.mem_filter.mp hi).2
          rw [hgi]
        change ∑ i ∈ cls a, 1 / ((cls (grp i)).card : ℝ) = 1
        rw [hcongr, Finset.sum_const, nsmul_eq_mul, mul_one_div_cancel (ne_of_gt (hcls_pos a))]
      simp_rw [hgroup]
      simp
    rw [hsum1, hsum2]
  exact ⟨U, V, hU_st, hV_st, hUV_st, hrank, hfrob⟩

/-- **Stochastic Prototype Normalization (`nonneg_factor_stochastic_normalize`):**
Any nonnegative positive-kernel attention matrix `posKernelRoute Q K_mat` with positive row masses
and `0 < P` admits a factorization `U * V` where BOTH `U ∈ ℝ^{P × r}` and `V ∈ ℝ^{r × P}` are
row-stochastic (convex mixtures of `r` shared prototype distributions). -/
theorem nonneg_factor_stochastic_normalize {P r : ℕ} (hP : 0 < P)
    {Q K_mat : Rect P r}
    (hQ : ∀ i a, 0 ≤ Q i a) (hK : ∀ j a, 0 ≤ K_mat j a)
    (hZ : ∀ i : Fin P, 0 < ∑ j : Fin P, (Q * K_mat.transpose) i j) :
    ∃ (U : Rect P r) (V : Rect r P),
      rowStochastic U ∧ rowStochastic V ∧ posKernelRoute Q K_mat = U * V := by
  let s : Fin r → ℝ := fun a => ∑ j : Fin P, K_mat j a
  let Z : Fin P → ℝ := fun i => ∑ j : Fin P, (Q * K_mat.transpose) i j
  let U : Rect P r := fun i a => (Q i a * s a) / Z i
  let V : Rect r P := fun a j => if 0 < s a then K_mat j a / s a else 1 / (P : ℝ)
  have hs_nn : ∀ a, 0 ≤ s a := fun a => Finset.sum_nonneg (fun j _ => hK j a)
  have hZ_eq : ∀ i : Fin P, ∑ a : Fin r, Q i a * s a = Z i := by
    intro i
    dsimp only [Z, s]
    simp_rw [Matrix.mul_apply, Matrix.transpose_apply, Finset.mul_sum]
    exact Finset.sum_comm
  have hU_st : rowStochastic U := by
    refine ⟨fun i a => div_nonneg (mul_nonneg (hQ i a) (hs_nn a)) (le_of_lt (hZ i)), fun i => ?_⟩
    dsimp only [U]
    rw [← Finset.sum_div, hZ_eq i, div_self (ne_of_gt (hZ i))]
  have hV_st : rowStochastic V := by
    refine ⟨fun a j => ?_, fun a => ?_⟩
    · dsimp only [V]
      split_ifs with h
      · exact div_nonneg (hK j a) (le_of_lt h)
      · exact div_nonneg zero_le_one (Nat.cast_nonneg P)
    · dsimp only [V]
      by_cases h : 0 < s a
      · simp only [h, ↓reduceIte]
        rw [← Finset.sum_div]
        exact div_self (ne_of_gt h)
      · simp only [h, ↓reduceIte, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        exact mul_one_div_cancel (Nat.cast_ne_zero.mpr (Nat.ne_of_gt hP))
  have heq : posKernelRoute Q K_mat = U * V := by
    ext i j
    unfold posKernelRoute
    rw [Matrix.diagonal_mul, Matrix.mul_apply, Matrix.mul_apply]
    dsimp only [U, V]
    have hterm : ∀ a : Fin r,
        Q i a * s a / Z i * (if 0 < s a then K_mat j a / s a else 1 / (P : ℝ)) =
          (Z i)⁻¹ * (Q i a * K_mat j a) := by
      intro a
      by_cases h : 0 < s a
      · simp only [h, ↓reduceIte]
        have hsa : s a ≠ 0 := ne_of_gt h
        have hZi : Z i ≠ 0 := ne_of_gt (hZ i)
        field_simp [hsa, hZi]
      · simp only [h, ↓reduceIte]
        have hs0 : s a = 0 := le_antisymm (not_lt.mp h) (hs_nn a)
        have hK0 : K_mat j a = 0 := by
          have hle : K_mat j a ≤ s a :=
            Finset.single_le_sum (f := fun u => K_mat u a) (fun u _ => hK u a) (Finset.mem_univ j)
          linarith [hK j a]
        simp [hs0, hK0]
    simp_rw [hterm, ← Finset.mul_sum, Matrix.transpose_apply]
    rfl
  exact ⟨U, V, hU_st, hV_st, heq⟩

/-- **Prototype Diagonal Trace Bound (`prototype_diag_sum_le`):**
For any row-stochastic `U ∈ ℝ^{K × r}` and `V ∈ ℝ^{r × K}`, `∑_i (U V)_{ii} ≤ r`. -/
theorem prototype_diag_sum_le {K r : ℕ} {U : Rect K r} {V : Rect r K}
    (hU : rowStochastic U) (hV : rowStochastic V) :
    ∑ i : Fin K, (U * V) i i ≤ (r : ℝ) := by
  have hU_le1 : ∀ i a, U i a ≤ 1 := by
    intro i a
    have hle := Finset.single_le_sum (f := fun b => U i b) (fun b _ => hU.1 i b) (Finset.mem_univ a)
    linarith [hU.2 i]
  calc ∑ i : Fin K, (U * V) i i
      = ∑ i : Fin K, ∑ a : Fin r, U i a * V a i := by
        refine Finset.sum_congr rfl (fun i _ => Matrix.mul_apply)
    _ ≤ ∑ i : Fin K, ∑ a : Fin r, 1 * V a i :=
        Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun a _ =>
          mul_le_mul_of_nonneg_right (hU_le1 i a) (hV.1 a i)))
    _ = ∑ a : Fin r, ∑ i : Fin K, V a i := by
        simp_rw [one_mul]
        exact Finset.sum_comm
    _ = ∑ _a : Fin r, (1 : ℝ) := Finset.sum_congr rfl (fun a _ => hV.2 a)
    _ = (r : ℝ) := by simp

/-- **Sharp Worst-Address Concentration Upper Bound (`prototype_worst_address_le`):**
For `K, r > 0` and any row-stochastic `U ∈ ℝ^{K × r}` and `V ∈ ℝ^{r × K}`,
some address `i` receives self-routing probability at most `1 / ⌈K / r⌉`. -/
theorem prototype_worst_address_le {K r : ℕ} (hK : 0 < K) (hr : 0 < r)
    {U : Rect K r} {V : Rect r K}
    (hU : rowStochastic U) (hV : rowStochastic V) :
    ∃ i : Fin K, (U * V) i i ≤ 1 / (Nat.ceil ((K : ℝ) / (r : ℝ)) : ℝ) := by
  have hr_ne : (Finset.univ : Finset (Fin r)).Nonempty := ⟨⟨0, hr⟩, Finset.mem_univ _⟩
  have hbest : ∀ i : Fin K, ∃ a : Fin r, ∀ b : Fin r, V b i ≤ V a i := by
    intro i
    obtain ⟨a, _, ha⟩ := Finset.exists_max_image Finset.univ (fun b : Fin r => V b i) hr_ne
    exact ⟨a, fun b => ha b (Finset.mem_univ b)⟩
  choose argmax hargmax using hbest
  have hdiag_le : ∀ i : Fin K, (U * V) i i ≤ V (argmax i) i := by
    intro i
    rw [Matrix.mul_apply]
    calc ∑ b : Fin r, U i b * V b i
        ≤ ∑ b : Fin r, U i b * V (argmax i) i :=
          Finset.sum_le_sum (fun b _ => mul_le_mul_of_nonneg_left (hargmax i b) (hU.1 i b))
      _ = (∑ b : Fin r, U i b) * V (argmax i) i := (Finset.sum_mul _ _ _).symm
      _ = V (argmax i) i := by rw [hU.2 i, one_mul]
  let fib : Fin r → Finset (Fin K) := fun a => Finset.univ.filter (fun i => argmax i = a)
  have hcard_sum : ∑ a : Fin r, (fib a).card = K := by
    have h := Finset.card_eq_sum_card_fiberwise (f := argmax) (s := Finset.univ)
      (t := Finset.univ) (fun _ _ => Finset.mem_univ _)
    simpa [fib] using h.symm
  set c : ℕ := Nat.ceil ((K : ℝ) / (r : ℝ))
  have hc_pos : 0 < c := by
    apply Nat.ceil_pos.mpr
    exact div_pos (Nat.cast_pos.mpr hK) (Nat.cast_pos.mpr hr)
  have hheavy : ∃ a : Fin r, c ≤ (fib a).card := by
    by_contra hnone
    push Not at hnone
    have hlt_all : ∀ a : Fin r, (fib a).card ≤ c - 1 := fun a => Nat.le_sub_one_of_lt (hnone a)
    have hsum_le : K ≤ r * (c - 1) := by
      calc K = ∑ a : Fin r, (fib a).card := hcard_sum.symm
        _ ≤ ∑ _a : Fin r, (c - 1) := Finset.sum_le_sum (fun a _ => hlt_all a)
        _ = r * (c - 1) := by simp
    have hcast_le : (K : ℝ) / (r : ℝ) ≤ ((c - 1 : ℕ) : ℝ) := by
      rw [div_le_iff₀ (Nat.cast_pos.mpr hr)]
      have h := (Nat.cast_le (α := ℝ)).mpr hsum_le
      push_cast at h
      linarith
    have hceil_le : c ≤ c - 1 := Nat.ceil_le.mpr hcast_le
    omega
  obtain ⟨aStar, haStar⟩ := hheavy
  have hfib_ne : (fib aStar).Nonempty := Finset.card_pos.mp (lt_of_lt_of_le hc_pos haStar)
  obtain ⟨iMin, hiMin_mem, hiMin⟩ :=
    Finset.exists_min_image (fib aStar) (fun i => V aStar i) hfib_ne
  have hsum_fib : ((fib aStar).card : ℝ) * V aStar iMin ≤ 1 := by
    calc ((fib aStar).card : ℝ) * V aStar iMin
        = ∑ _i ∈ fib aStar, V aStar iMin := by rw [Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ i ∈ fib aStar, V aStar i := Finset.sum_le_sum (fun i hi => hiMin i hi)
      _ ≤ ∑ i : Fin K, V aStar i :=
          Finset.sum_le_univ_sum_of_nonneg (fun i => hV.1 aStar i)
      _ = 1 := hV.2 aStar
  have hiMin_arg : argmax iMin = aStar := (Finset.mem_filter.mp hiMin_mem).2
  refine ⟨iMin, ?_⟩
  have hV_le : V aStar iMin ≤ 1 / (c : ℝ) := by
    rw [le_div_iff₀ (Nat.cast_pos.mpr hc_pos)]
    have h1 : (c : ℝ) * V aStar iMin ≤ ((fib aStar).card : ℝ) * V aStar iMin :=
      mul_le_mul_of_nonneg_right (Nat.cast_le.mpr haStar) (hV.1 aStar iMin)
    linarith
  exact (hdiag_le iMin).trans (by rw [hiMin_arg]; exact hV_le)

/-- **Balanced Partition Attains `1 / ⌈K / r⌉` (`balanced_partition_address_attains`):**
For all `K, r > 0`, cyclic assignment `i ↦ i mod r` with uniform prototype mass achieves
`(U V)_{ii} ≥ 1 / ⌈K / r⌉` for EVERY address `i`, with exact equality at `i = 0`! -/
theorem balanced_partition_address_attains {K r : ℕ} (hK : 0 < K) (hr : 0 < r) :
    ∃ (U : Rect K r) (V : Rect r K),
      rowStochastic U ∧ rowStochastic V ∧
      (∀ i : Fin K, 1 / (Nat.ceil ((K : ℝ) / (r : ℝ)) : ℝ) ≤ (U * V) i i) ∧
      (∃ i : Fin K, (U * V) i i = 1 / (Nat.ceil ((K : ℝ) / (r : ℝ)) : ℝ)) := by
  set c : ℕ := Nat.ceil ((K : ℝ) / (r : ℝ))
  have hc_pos : 0 < c := Nat.ceil_pos.mpr (div_pos (Nat.cast_pos.mpr hK) (Nat.cast_pos.mpr hr))
  have hc_eq : c = (K + r - 1) / r := by
    have hle1 : (K : ℝ) / (r : ℝ) ≤ (((K + r - 1) / r : ℕ) : ℝ) := by
      rw [div_le_iff₀ (Nat.cast_pos.mpr hr)]
      have hnat : K ≤ ((K + r - 1) / r) * r := by
        have hdm := Nat.div_add_mod (K + r - 1) r
        have hmod := Nat.mod_lt (K + r - 1) hr
        rw [mul_comm]
        omega
      exact_mod_cast hnat
    have hgt : ∀ m : ℕ, m < (K + r - 1) / r → ((m : ℝ)) < (K : ℝ) / (r : ℝ) := by
      intro m hm
      rw [lt_div_iff₀ (Nat.cast_pos.mpr hr)]
      have hnat : m * r < K := by
        have h1 : (m + 1) * r ≤ K + r - 1 := by
          have : m + 1 ≤ (K + r - 1) / r := hm
          exact (Nat.mul_le_mul_right r this).trans (Nat.div_mul_le_self _ _)
        rw [Nat.add_mul, one_mul] at h1
        omega
      exact_mod_cast hnat
    have h1 : c ≤ (K + r - 1) / r := Nat.ceil_le.mpr hle1
    have h2 : (K + r - 1) / r ≤ c := by
      by_contra hlt
      push Not at hlt
      have hstrict := hgt c hlt
      have hge := Nat.le_ceil ((K : ℝ) / (r : ℝ))
      linarith
    omega
  let grp : Fin K → Fin r := fun i => ⟨i.val % r, Nat.mod_lt _ hr⟩
  let cls : Fin r → Finset (Fin K) := fun a => Finset.univ.filter (fun i => grp i = a)
  have hcls_card : ∀ a : Fin r, (cls a).card = if a.val < K then (K - 1 - a.val) / r + 1 else 0 := by
    intro a
    by_cases ha : a.val < K
    · simp only [ha, ↓reduceIte]
      set q := (K - 1 - a.val) / r + 1
      have hbij : (cls a).card = (Finset.range q).card := by
        refine Finset.card_bij (fun (i : Fin K) _ => i.val / r) ?_ ?_ ?_
        · intro i hi
          have hgi : i.val % r = a.val := by
            have := (Finset.mem_filter.mp hi).2
            exact congr_arg Fin.val this
          rw [Finset.mem_range]
          have hdiv := Nat.div_add_mod i.val r
          have h1 : r * (i.val / r) ≤ K - 1 - a.val := by omega
          have h2 : i.val / r ≤ (K - 1 - a.val) / r := by
            exact (Nat.le_div_iff_mul_le hr).mpr (by rw [mul_comm]; exact h1)
          omega
        · intro i₁ hi₁ i₂ hi₂ heq
          have h1 : i₁.val % r = a.val := congr_arg Fin.val (Finset.mem_filter.mp hi₁).2
          have h2 : i₂.val % r = a.val := congr_arg Fin.val (Finset.mem_filter.mp hi₂).2
          have d1 := Nat.div_add_mod i₁.val r
          have d2 := Nat.div_add_mod i₂.val r
          have hmul : r * (i₁.val / r) = r * (i₂.val / r) := congr_arg (r * ·) heq
          ext; omega
        · intro t ht
          rw [Finset.mem_range] at ht
          have hlt : t * r + a.val < K := by
            have ht_le : t ≤ (K - 1 - a.val) / r := by omega
            have hmul : t * r ≤ K - 1 - a.val :=
              (Nat.mul_le_mul_right r ht_le).trans (Nat.div_mul_le_self _ _)
            omega
          refine ⟨⟨t * r + a.val, hlt⟩, ?_, ?_⟩
          · simp only [cls, grp, Finset.mem_filter, Finset.mem_univ, true_and]
            ext
            simp [Nat.add_mod, Nat.mul_mod_left, Nat.mod_eq_of_lt a.isLt]
          · dsimp only
            rw [Nat.add_comm, Nat.add_mul_div_right _ _ hr, Nat.div_eq_of_lt a.isLt, zero_add]
      rw [hbij, Finset.card_range]
    · simp only [ha, ↓reduceIte]
      rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
      intro i _ hgi
      have h1 : i.val % r = a.val := congr_arg Fin.val hgi
      have h2 : i.val % r ≤ i.val := Nat.mod_le _ _
      omega
  let U : Rect K r := fun i a => if grp i = a then 1 else 0
  let V : Rect r K := fun a j =>
    if 0 < (cls a).card then (if grp j = a then 1 / ((cls a).card : ℝ) else 0)
    else 1 / (K : ℝ)
  have hU_st : rowStochastic U := by
    refine ⟨fun i a => by dsimp only [U]; split_ifs <;> norm_num, fun i => by simp [U]⟩
  have hV_st : rowStochastic V := by
    refine ⟨fun a j => ?_, fun a => ?_⟩
    · dsimp only [V]
      split_ifs
      · exact div_nonneg zero_le_one (Nat.cast_nonneg _)
      · exact le_rfl
      · exact div_nonneg zero_le_one (Nat.cast_nonneg _)
    · dsimp only [V]
      by_cases h : 0 < (cls a).card
      · simp only [h, ↓reduceIte]
        rw [← Finset.sum_filter]
        change ∑ _j ∈ cls a, (1 : ℝ) / ((cls a).card : ℝ) = 1
        rw [Finset.sum_const, nsmul_eq_mul,
            mul_one_div_cancel (Nat.cast_ne_zero.mpr (Nat.ne_of_gt h))]
      · simp only [h, ↓reduceIte, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        exact mul_one_div_cancel (Nat.cast_ne_zero.mpr (Nat.ne_of_gt hK))
  have hdiag : ∀ i : Fin K, (U * V) i i = 1 / ((cls (grp i)).card : ℝ) := by
    intro i
    have hpos : 0 < (cls (grp i)).card :=
      Finset.card_pos.mpr ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ _, rfl⟩⟩
    rw [Matrix.mul_apply]
    dsimp only [U, V]
    rw [Finset.sum_eq_single (grp i)]
    · simp [hpos]
    · intro a _ ha; simp [Ne.symm ha]
    · intro h; exact absurd (Finset.mem_univ _) h
  have hcard_le : ∀ a : Fin r, (cls a).card ≤ c := by
    intro a
    rw [hcls_card a, hc_eq]
    by_cases ha : a.val < K
    · simp only [ha, ↓reduceIte]
      have h1 : K - 1 - a.val ≤ K - 1 := by omega
      have h2 : (K - 1 - a.val) / r ≤ (K - 1) / r := Nat.div_le_div_right h1
      have h3 : (K - 1) / r + 1 = (K + r - 1) / r := by
        have : K + r - 1 = (K - 1) + 1 * r := by omega
        rw [this, Nat.add_mul_div_right _ _ hr]
      omega
    · simp [ha]
  have hcard0 : (cls ⟨0, hr⟩).card = c := by
    rw [hcls_card ⟨0, hr⟩, hc_eq]
    simp only [hK, ↓reduceIte, Nat.sub_zero]
    have : K + r - 1 = (K - 1) + 1 * r := by omega
    rw [this, Nat.add_mul_div_right _ _ hr]
  refine ⟨U, V, hU_st, hV_st, ?_, ?_⟩
  · intro i
    rw [hdiag i]
    have hpos : (0 : ℝ) < ((cls (grp i)).card : ℝ) :=
      Nat.cast_pos.mpr (Finset.card_pos.mpr ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ _, rfl⟩⟩)
    exact div_le_div_of_nonneg_left zero_le_one hpos (Nat.cast_le.mpr (hcard_le (grp i)))
  · refine ⟨⟨0, hK⟩, ?_⟩
    rw [hdiag ⟨0, hK⟩]
    have hg0 : grp ⟨0, hK⟩ = ⟨0, hr⟩ := by ext; simp [grp]
    rw [hg0, hcard0]

/-- **Concrete Positive-Kernel Chart Witnesses (`positive_kernel_chart_witnesses`):**
Exact worst-address concentration ratios `1 / ⌈K / r⌉` for Swapped-Chart `(K=16, r=8)` and
patch-scale `(K=256, r=16/32/64)`. -/
theorem positive_kernel_chart_witnesses :
    (1 : ℝ) / (Nat.ceil ((16 : ℝ) / (8 : ℝ)) : ℝ) = 1 / 2 ∧
    (1 : ℝ) / (Nat.ceil ((256 : ℝ) / (32 : ℝ)) : ℝ) = 1 / 8 ∧
    (1 : ℝ) / (Nat.ceil ((256 : ℝ) / (16 : ℝ)) : ℝ) = 1 / 16 ∧
    (1 : ℝ) / (Nat.ceil ((256 : ℝ) / (64 : ℝ)) : ℝ) = 1 / 4 := by
  have h1 : Nat.ceil ((16 : ℝ) / (8 : ℝ)) = 2 := by norm_num
  have h2 : Nat.ceil ((256 : ℝ) / (32 : ℝ)) = 8 := by norm_num
  have h3 : Nat.ceil ((256 : ℝ) / (16 : ℝ)) = 16 := by norm_num
  have h4 : Nat.ceil ((256 : ℝ) / (64 : ℝ)) = 4 := by norm_num
  rw [h1, h2, h3, h4]
  norm_num

/-! ### II.2 Exact 2D Lattice Communication Lower Bounds (`Section B`) -/

/-- Four-neighbor reachability in exactly `k` hops on `Grid H W`. -/
inductive FourNeighborReach {H W : ℕ} : ℕ → Grid H W → Grid H W → Prop
  | zero (p : Grid H W) : FourNeighborReach 0 p p
  | step {k : ℕ} {p m q : Grid H W} :
      FourNeighborReach k p m → gridL1 m q = 1 → FourNeighborReach (k + 1) p q

/-- **Nearest-Neighbor Hop Lower Bound (`grid_hop_l1_lower`):**
Every 4-neighbor path of length `k` from `p` to `q` satisfies `gridL1 p q ≤ k`. -/
theorem grid_hop_l1_lower {H W k : ℕ} {p q : Grid H W}
    (h : FourNeighborReach k p q) : gridL1 p q ≤ k := by
  induction h with
  | zero p => simp [gridL1, natDist_self]
  | @step k' p' m q' _ hstep ih =>
    unfold gridL1 at hstep ih ⊢
    have h1 := natDist_triangle p'.1.val m.1.val q'.1.val
    have h2 := natDist_triangle p'.2.val m.2.val q'.2.val
    omega

/-- **Nearest-Neighbor Hop Attainment (`grid_hop_l1_attained`):**
Every pair `p, q : Grid H W` is connected by a 4-neighbor path of length exactly `gridL1 p q`. -/
theorem grid_hop_l1_attained {H W : ℕ} (p q : Grid H W) :
    FourNeighborReach (gridL1 p q) p q := by
  have hrow : ∀ (y₁ y₂ : Fin H) (x : Fin W),
      FourNeighborReach (natDist y₁.val y₂.val) (y₁, x) (y₂, x) := by
    intro y₁ y₂ x
    suffices ∀ d (a b : Fin H), natDist a.val b.val = d → FourNeighborReach d (a, x) (b, x) from
      this (natDist y₁.val y₂.val) y₁ y₂ rfl
    intro d
    induction d with
    | zero =>
      intro a b h
      have hab : a = b := Fin.ext ((natDist_eq_zero_iff _ _).mp h)
      subst hab
      exact .zero _
    | succ d ih =>
      intro a b h
      by_cases hlt : a.val < b.val
      · let b' : Fin H := ⟨b.val - 1, by omega⟩
        have hd : natDist a.val b'.val = d := by
          unfold natDist at h ⊢; dsimp only [b']; omega
        have hst : gridL1 (b', x) (b, x) = 1 := by
          unfold gridL1 natDist; dsimp only [b']; omega
        exact .step (ih a b' hd) hst
      · let b' : Fin H := ⟨b.val + 1, by unfold natDist at h; omega⟩
        have hd : natDist a.val b'.val = d := by
          unfold natDist at h ⊢; dsimp only [b']; omega
        have hst : gridL1 (b', x) (b, x) = 1 := by
          unfold gridL1 natDist; dsimp only [b']; omega
        exact .step (ih a b' hd) hst
  have hcol : ∀ (y : Fin H) (x₁ x₂ : Fin W),
      FourNeighborReach (natDist x₁.val x₂.val) (y, x₁) (y, x₂) := by
    intro y x₁ x₂
    suffices ∀ d (a b : Fin W), natDist a.val b.val = d → FourNeighborReach d (y, a) (y, b) from
      this (natDist x₁.val x₂.val) x₁ x₂ rfl
    intro d
    induction d with
    | zero =>
      intro a b h
      have hab : a = b := Fin.ext ((natDist_eq_zero_iff _ _).mp h)
      subst hab
      exact .zero _
    | succ d ih =>
      intro a b h
      by_cases hlt : a.val < b.val
      · let b' : Fin W := ⟨b.val - 1, by omega⟩
        have hd : natDist a.val b'.val = d := by
          unfold natDist at h ⊢; dsimp only [b']; omega
        have hst : gridL1 (y, b') (y, b) = 1 := by
          unfold gridL1 natDist; dsimp only [b']; omega
        exact .step (ih a b' hd) hst
      · let b' : Fin W := ⟨b.val + 1, by unfold natDist at h; omega⟩
        have hd : natDist a.val b'.val = d := by
          unfold natDist at h ⊢; dsimp only [b']; omega
        have hst : gridL1 (y, b') (y, b) = 1 := by
          unfold gridL1 natDist; dsimp only [b']; omega
        exact .step (ih a b' hd) hst
  have htrans : ∀ {k₁ k₂ : ℕ} {a b c : Grid H W},
      FourNeighborReach k₁ a b → FourNeighborReach k₂ b c → FourNeighborReach (k₁ + k₂) a c := by
    intro k₁ k₂ a b c h1 h2
    induction h2 with
    | zero _ => simpa using h1
    | step _ hst ih => exact .step (ih h1) hst
  exact htrans (hrow p.1 q.1 p.2) (hcol q.1 p.2 q.2)

/-- **Exact 2D Grid Diameter (`grid_diameter_exact`):**
For `H, W > 0`, the exact `L₁` diameter of `Grid H W` is `(H - 1) + (W - 1)` (attained by
opposite corners `(0, 0)` and `(H - 1, W - 1)`). -/
theorem grid_diameter_exact {H W : ℕ} (hH : 0 < H) (hW : 0 < W) :
    (∀ p q : Grid H W, gridL1 p q ≤ (H - 1) + (W - 1)) ∧
    (∃ p q : Grid H W, gridL1 p q = (H - 1) + (W - 1)) := by
  constructor
  · intro p q
    unfold gridL1 natDist
    have hp1 := p.1.isLt; have hq1 := q.1.isLt
    have hp2 := p.2.isLt; have hq2 := q.2.isLt
    omega
  · refine ⟨(⟨0, hH⟩, ⟨0, hW⟩), (⟨H - 1, by omega⟩, ⟨W - 1, by omega⟩), ?_⟩
    unfold gridL1 natDist
    dsimp only
    omega

/-- Radius-`r` square-neighborhood (`(2r+1)×(2r+1)` conv) reachability in `L` layers. -/
inductive SquareRadiusReach {H W : ℕ} (r : ℕ) : ℕ → Grid H W → Grid H W → Prop
  | zero (p : Grid H W) : SquareRadiusReach r 0 p p
  | step {L : ℕ} {p m q : Grid H W} :
      SquareRadiusReach r L p m → gridLinf m q ≤ r → SquareRadiusReach r (L + 1) p q

/-- **Exact Chebyshev Receptive Field of `L` Radius-`r` Conv Layers (`square_radius_reach_iff`):** -/
theorem square_radius_reach_iff {H W r L : ℕ} (p q : Grid H W) :
    SquareRadiusReach r L p q ↔ gridLinf p q ≤ r * L := by
  constructor
  · intro h
    induction h with
    | zero p => simp [gridLinf, natDist_self]
    | @step L' p' m q' _ hstep ih =>
      unfold gridLinf at hstep ih ⊢
      have h1 := natDist_triangle p'.1.val m.1.val q'.1.val
      have h2 := natDist_triangle p'.2.val m.2.val q'.2.val
      rw [Nat.mul_succ]
      omega
  · revert q
    induction L with
    | zero =>
      intro q h
      unfold gridLinf at h
      have h1 : natDist p.1.val q.1.val = 0 := by omega
      have h2 : natDist p.2.val q.2.val = 0 := by omega
      have hpq : p = q := Prod.ext (Fin.ext ((natDist_eq_zero_iff _ _).mp h1))
        (Fin.ext ((natDist_eq_zero_iff _ _).mp h2))
      subst hpq
      exact .zero _
    | succ L ih =>
      intro q h
      unfold gridLinf at h
      rw [Nat.mul_succ] at h
      have hstep1D : ∀ {N : ℕ} (a b : Fin N), natDist a.val b.val ≤ r * L + r →
          ∃ m : Fin N, natDist a.val m.val ≤ r * L ∧ natDist m.val b.val ≤ r := by
        intro N a b hdist
        unfold natDist at hdist
        by_cases hle : a.val ≤ b.val
        · by_cases hsmall : b.val - a.val ≤ r * L
          · exact ⟨b, by unfold natDist; omega, by unfold natDist; omega⟩
          · refine ⟨⟨a.val + r * L, by omega⟩, ?_, ?_⟩
            · unfold natDist; dsimp only; omega
            · unfold natDist; dsimp only; omega
        · by_cases hsmall : a.val - b.val ≤ r * L
          · exact ⟨b, by unfold natDist; omega, by unfold natDist; omega⟩
          · refine ⟨⟨a.val - r * L, by omega⟩, ?_, ?_⟩
            · unfold natDist; dsimp only; omega
            · unfold natDist; dsimp only; omega
      obtain ⟨my, hmy1, hmy2⟩ := hstep1D p.1 q.1 (le_trans (le_max_left _ _) h)
      obtain ⟨mx, hmx1, hmx2⟩ := hstep1D p.2 q.2 (le_trans (le_max_right _ _) h)
      refine .step (ih (my, mx) ?_) ?_
      · unfold gridLinf; exact max_le hmy1 hmx1
      · unfold gridLinf; exact max_le hmy2 hmx2

/-- **Local Convolution Global Coverage Depth Characterization (`local_depth_global_iff`):** -/
theorem local_depth_global_iff {H W r L : ℕ} (hH : 0 < H) (hW : 0 < W) :
    (∀ p q : Grid H W, SquareRadiusReach r L p q) ↔ max (H - 1) (W - 1) ≤ r * L := by
  simp_rw [square_radius_reach_iff]
  constructor
  · intro hall
    have hc := hall (⟨0, hH⟩, ⟨0, hW⟩) (⟨H - 1, by omega⟩, ⟨W - 1, by omega⟩)
    unfold gridLinf natDist at hc
    dsimp only at hc
    omega
  · intro hbound p q
    unfold gridLinf natDist
    have hp1 := p.1.isLt; have hq1 := q.1.isLt
    have hp2 := p.2.isLt; have hq2 := q.2.isLt
    omega

/-- **Single Axial Stage (or Parallel Row + Column Sum) Is Insufficient (`axial_one_stage_insufficient`):**
For `H, W > 1`, diagonal corner pairs `(0, 0)` and `(1, 1)` share neither row nor column. -/
theorem axial_one_stage_insufficient {H W : ℕ} (hH : 1 < H) (hW : 1 < W) :
    ∃ p q : Grid H W, p.1 ≠ q.1 ∧ p.2 ≠ q.2 :=
  ⟨(⟨0, by omega⟩, ⟨0, by omega⟩), (⟨1, hH⟩, ⟨1, hW⟩), by simp, by simp⟩

/-- **Row-Then-Column Composition Is Globally Universal (`row_then_col_global`):** -/
theorem row_then_col_global {H W : ℕ} (p q : Grid H W) :
    ∃ m : Grid H W, p.1 = m.1 ∧ m.2 = q.2 :=
  ⟨(p.1, q.2), rfl, rfl⟩

/-- **Minimum Axial Stages Equal Two (`axial_two_stage_optimal`):** -/
theorem axial_two_stage_optimal {H W : ℕ} (hH : 1 < H) (hW : 1 < W) :
    (¬ ∀ p q : Grid H W, p.1 = q.1 ∨ p.2 = q.2) ∧
    (∀ p q : Grid H W, ∃ m : Grid H W, p.1 = m.1 ∧ m.2 = q.2) := by
  refine ⟨?_, row_then_col_global⟩
  intro hall
  obtain ⟨p, q, h1, h2⟩ := axial_one_stage_insufficient hH hW
  rcases hall p q with h | h
  · exact h1 h
  · exact h2 h

/-- Exact number of directed grid edges traversed by bidirectional row + column scans. -/
def axialDirectedEdges (H W : ℕ) : ℕ :=
  2 * H * (W - 1) + 2 * W * (H - 1)

theorem axial_directed_edges_exact (H W : ℕ) :
    axialDirectedEdges H W = 2 * H * (W - 1) + 2 * W * (H - 1) := rfl

theorem axial_directed_edges_linear {H W : ℕ} (hH : 0 < H) (hW : 0 < W) :
    axialDirectedEdges H W + 2 * H + 2 * W = 4 * (H * W) ∧
    axialDirectedEdges H W < 4 * (H * W) := by
  unfold axialDirectedEdges
  have h1 : 2 * H * (W - 1) + 2 * H = 2 * (H * W) := by
    have : W = (W - 1) + 1 := by omega
    conv_rhs => rw [this]
    ring
  have h2 : 2 * W * (H - 1) + 2 * W = 2 * (H * W) := by
    have : H = (H - 1) + 1 := by omega
    conv_rhs => rw [this]
    ring
  omega

/-- Binary-fanin dependency circuit tree over an input index type `α`. -/
inductive BinaryCircuit (α : Type*) where
  | leaf (i : α) : BinaryCircuit α
  | gate (l r : BinaryCircuit α) : BinaryCircuit α

/-- Arithmetic depth of a binary-fanin circuit. -/
def BinaryCircuit.depth {α : Type*} : BinaryCircuit α → ℕ
  | .leaf _ => 0
  | .gate l r => max l.depth r.depth + 1

/-- Set of input indices on which a binary-fanin circuit depends. -/
def BinaryCircuit.support {α : Type*} [DecidableEq α] : BinaryCircuit α → Finset α
  | .leaf i => {i}
  | .gate l r => l.support ∪ r.support

/-- **Binary-Fanin Support Bound (`binary_fanin_support_le`):** -/
theorem binary_fanin_support_le {α : Type*} [DecidableEq α] (c : BinaryCircuit α) :
    c.support.card ≤ 2 ^ c.depth := by
  induction c with
  | leaf i => simp [BinaryCircuit.support, BinaryCircuit.depth]
  | gate l r ihl ihr =>
    simp only [BinaryCircuit.support, BinaryCircuit.depth, Nat.pow_succ]
    have hl : l.support.card ≤ 2 ^ max l.depth r.depth :=
      ihl.trans (Nat.pow_le_pow_right (by norm_num) (le_max_left _ _))
    have hr : r.support.card ≤ 2 ^ max l.depth r.depth :=
      ihr.trans (Nat.pow_le_pow_right (by norm_num) (le_max_right _ _))
    calc (l.support ∪ r.support).card
        ≤ l.support.card + r.support.card := Finset.card_union_le _ _
      _ ≤ 2 ^ max l.depth r.depth + 2 ^ max l.depth r.depth := Nat.add_le_add hl hr
      _ = 2 ^ max l.depth r.depth * 2 := by ring

/-- **Global Binary-Fanin Depth Lower Bound (`global_binary_depth_lower`):**
Any binary-fanin circuit whose output depends on all `P = H * W` sites of `Grid H W` satisfies
`H * W ≤ 2 ^ depth`. -/
theorem global_binary_depth_lower {H W : ℕ} (c : BinaryCircuit (Grid H W))
    (hfull : Finset.univ ⊆ c.support) :
    H * W ≤ 2 ^ c.depth := by
  have hcard : (Finset.univ : Finset (Grid H W)).card ≤ c.support.card :=
    Finset.card_le_card hfull
  simpa [Fintype.card_prod, Fintype.card_fin] using hcard.trans (binary_fanin_support_le c)

/-! ### II.3 Normalized Bidirectional Separable Exponential 2D Scan & Communication Optimality (`Section C`) -/

/-- Chronological associative composition of affine scalar recurrences `s ↦ a s + b`. -/
def affineMerge (p q : ℝ × ℝ) : ℝ × ℝ :=
  (q.1 * p.1, q.1 * p.2 + q.2)

theorem affineMerge_assoc (p q r : ℝ × ℝ) :
    affineMerge (affineMerge p q) r = affineMerge p (affineMerge q r) := by
  ext <;> simp [affineMerge] <;> ring

theorem affineMerge_identity (p : ℝ × ℝ) :
    affineMerge (1, 0) p = p ∧ affineMerge p (1, 0) = p := by
  constructor <;> (ext <;> simp [affineMerge])

/-- Prefix fold of affine pairs under `affineMerge`. -/
def affineScanFold (xs : List (ℝ × ℝ)) : ℝ × ℝ :=
  xs.foldl affineMerge (1, 0)

/-- Serial evaluation of affine scalar recurrences starting from `s₀`. -/
def affineSerial (s₀ : ℝ) (xs : List (ℝ × ℝ)) : ℝ :=
  xs.foldl (fun s p => p.1 * s + p.2) s₀

/-- **Associative Prefix Scan Equals Serial Recurrence (`affinePrefix_eq_recurrence`):** -/
theorem affinePrefix_eq_recurrence (xs : List (ℝ × ℝ)) (s₀ : ℝ) :
    affineSerial s₀ xs = (affineScanFold xs).1 * s₀ + (affineScanFold xs).2 := by
  suffices ∀ (acc : ℝ × ℝ) (ys : List (ℝ × ℝ)) (s : ℝ),
      ys.foldl (fun st p => p.1 * st + p.2) (acc.1 * s + acc.2) =
        (ys.foldl affineMerge acc).1 * s + (ys.foldl affineMerge acc).2 by
    have h := this (1, 0) xs s₀
    simpa [affineSerial, affineScanFold] using h
  intro acc ys
  induction ys generalizing acc with
  | nil => intro s; rfl
  | cons p ys ih =>
    intro s
    simp only [List.foldl_cons]
    have hstep : p.1 * (acc.1 * s + acc.2) + p.2 =
        (affineMerge acc p).1 * s + (affineMerge acc p).2 := by
      simp [affineMerge]; ring
    rw [hstep]
    exact ih (affineMerge acc p) s

/-- Forward exponential line recurrence `f_i = x_i + ρ f_{i-1}` (with `f_{-1} = 0`), indexed by `k = i + 1`. -/
def biLineFwd (n : ℕ) (ρ : ℝ) (x : Fin n → ℝ) : ℕ → ℝ
  | 0 => 0
  | k + 1 => (if h : k < n then x ⟨k, h⟩ else 0) + ρ * biLineFwd n ρ x k

/-- Reverse exponential line recurrence `b_i = x_i + ρ b_{i+1}` (with `b_n = 0`), indexed by `d = n - i`. -/
def biLineRev (n : ℕ) (ρ : ℝ) (x : Fin n → ℝ) : ℕ → ℝ
  | 0 => 0
  | d + 1 => (if h : n - 1 - d < n then x ⟨n - 1 - d, h⟩ else 0) + ρ * biLineRev n ρ x d

/-- **Closed Form of Forward Exponential Line State (`biLine_forward_closed`):** -/
theorem biLine_forward_closed (n : ℕ) (ρ : ℝ) (x : Fin n → ℝ) (i : Fin n) :
    biLineFwd n ρ x (i.val + 1) =
      ∑ j : Fin n, if j.val ≤ i.val then ρ ^ (i.val - j.val) * x j else 0 := by
  suffices ∀ (k : ℕ) (hk : k < n),
      biLineFwd n ρ x (k + 1) =
        ∑ j : Fin n, if j.val ≤ k then ρ ^ (k - j.val) * x j else 0 from
    this i.val i.isLt
  intro k
  induction k with
  | zero =>
    intro hk
    simp only [biLineFwd, hk, ↓reduceDIte, mul_zero, add_zero]
    rw [Finset.sum_eq_single ⟨0, hk⟩]
    · simp
    · intro j _ hj
      have hne : ¬ (j.val ≤ 0) := by
        intro hle
        exact hj (Fin.ext (by dsimp only; omega))
      simp [hne]
    · intro h; exact absurd (Finset.mem_univ _) h
  | succ k ih =>
    intro hk
    have hk' : k < n := by omega
    rw [biLineFwd]
    simp only [hk, ↓reduceDIte]
    rw [ih hk', Finset.mul_sum]
    have hsplit : ∑ j : Fin n, (if j.val ≤ k + 1 then ρ ^ (k + 1 - j.val) * x j else 0) =
        x ⟨k + 1, hk⟩ + ∑ j : Fin n, ρ * (if j.val ≤ k then ρ ^ (k - j.val) * x j else 0) := by
      have hsub : ∀ j : Fin n,
          (if j.val ≤ k + 1 then ρ ^ (k + 1 - j.val) * x j else 0) =
            (if j = ⟨k + 1, hk⟩ then x j else 0) +
              ρ * (if j.val ≤ k then ρ ^ (k - j.val) * x j else 0) := by
        intro j
        by_cases hj1 : j = ⟨k + 1, hk⟩
        · subst hj1; simp
        · have hjv : j.val ≠ k + 1 := fun h => hj1 (Fin.ext h)
          by_cases hj2 : j.val ≤ k
          · have hle : j.val ≤ k + 1 := by omega
            have hexp : k + 1 - j.val = (k - j.val) + 1 := by omega
            simp only [hj1, ↓reduceIte, hle, hj2, zero_add, hexp, pow_succ]
            ring
          · have hnle : ¬ (j.val ≤ k + 1) := by omega
            simp [hj1, hj2, hnle]
      simp_rw [hsub, Finset.sum_add_distrib]
      congr 1
      simp
    exact hsplit.symm

/-- **Closed Form of Reverse Exponential Line State (`biLine_reverse_closed`):** -/
theorem biLine_reverse_closed (n : ℕ) (ρ : ℝ) (x : Fin n → ℝ) (i : Fin n) :
    biLineRev n ρ x (n - i.val) =
      ∑ j : Fin n, if i.val ≤ j.val then ρ ^ (j.val - i.val) * x j else 0 := by
  suffices ∀ (d : ℕ) (hd : d < n),
      biLineRev n ρ x (d + 1) =
        ∑ j : Fin n, if n - 1 - d ≤ j.val then ρ ^ (j.val - (n - 1 - d)) * x j else 0 by
    have hd : n - 1 - i.val < n := by omega
    have h1 : n - i.val = (n - 1 - i.val) + 1 := by omega
    have h2 : n - 1 - (n - 1 - i.val) = i.val := by omega
    rw [h1, this (n - 1 - i.val) hd, h2]
  intro d
  induction d with
  | zero =>
    intro hd
    have hlt : n - 1 - 0 < n := by omega
    simp only [biLineRev, hlt, ↓reduceDIte, mul_zero, add_zero]
    rw [Finset.sum_eq_single ⟨n - 1 - 0, hlt⟩]
    · simp
    · intro j _ hj
      have hne : ¬ (n - 1 - 0 ≤ j.val) := by
        intro hle
        exact hj (Fin.ext (by dsimp only; have := j.isLt; omega))
      simp only [hne, ↓reduceIte]
    · intro h; exact absurd (Finset.mem_univ _) h
  | succ d ih =>
    intro hd
    have hd' : d < n := by omega
    have hlt : n - 1 - (d + 1) < n := by omega
    rw [biLineRev]
    simp only [hlt, ↓reduceDIte]
    rw [ih hd', Finset.mul_sum]
    have hsplit : ∑ j : Fin n, (if n - 1 - (d + 1) ≤ j.val then ρ ^ (j.val - (n - 1 - (d + 1))) * x j else 0) =
        x ⟨n - 1 - (d + 1), hlt⟩ +
          ∑ j : Fin n, ρ * (if n - 1 - d ≤ j.val then ρ ^ (j.val - (n - 1 - d)) * x j else 0) := by
      have hsub : ∀ j : Fin n,
          (if n - 1 - (d + 1) ≤ j.val then ρ ^ (j.val - (n - 1 - (d + 1))) * x j else 0) =
            (if j = ⟨n - 1 - (d + 1), hlt⟩ then x j else 0) +
              ρ * (if n - 1 - d ≤ j.val then ρ ^ (j.val - (n - 1 - d)) * x j else 0) := by
        intro j
        by_cases hj1 : j = ⟨n - 1 - (d + 1), hlt⟩
        · subst hj1
          have hnot : ¬ (n - 1 - d ≤ n - 1 - (d + 1)) := by omega
          simp [hnot]
        · have hjv : j.val ≠ n - 1 - (d + 1) := fun h => hj1 (Fin.ext h)
          by_cases hj2 : n - 1 - d ≤ j.val
          · have hle : n - 1 - (d + 1) ≤ j.val := by omega
            have hexp : j.val - (n - 1 - (d + 1)) = (j.val - (n - 1 - d)) + 1 := by omega
            simp only [hj1, ↓reduceIte, hle, hj2, zero_add, hexp, pow_succ]
            ring
          · have hnle : ¬ (n - 1 - (d + 1) ≤ j.val) := by omega
            simp [hj1, hj2, hnle]
      simp_rw [hsub, Finset.sum_add_distrib]
      congr 1
      simp
    exact hsplit.symm

/-- Unnormalized bidirectional exponential line kernel `(T_n(ρ))_{ij} = ρ^{|i-j|}`. -/
def expLineKernel (n : ℕ) (ρ : ℝ) : Rect n n :=
  fun i j => ρ ^ (natDist i.val j.val)

/-- Exact finite row normalization mass `Z_i = ∑_j ρ^{|i-j|}`. -/
def lineMass (n : ℕ) (ρ : ℝ) (i : Fin n) : ℝ :=
  ∑ j : Fin n, expLineKernel n ρ i j

/-- Boundary-normalized bidirectional exponential line operator `A_n(ρ) = D⁻¹ T_n(ρ)`. -/
noncomputable def normBiLine (n : ℕ) (ρ : ℝ) : Rect n n :=
  fun i j => expLineKernel n ρ i j / lineMass n ρ i

/-- **Exact Bidirectional Self-Term Correction (`biLine_self_correction`):**
`f_i + b_i - x_i = (T_n(ρ) x)_i = ∑_j ρ^{|i-j|} x_j`. -/
theorem biLine_self_correction (n : ℕ) (ρ : ℝ) (x : Fin n → ℝ) (i : Fin n) :
    biLineFwd n ρ x (i.val + 1) + biLineRev n ρ x (n - i.val) - x i =
      ((expLineKernel n ρ).mulVec x) i := by
  rw [biLine_forward_closed, biLine_reverse_closed]
  have hx : x i = ∑ j : Fin n, if j = i then x j else 0 := by simp
  rw [hx, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  unfold expLineKernel Matrix.mulVec dotProduct
  refine Finset.sum_congr rfl (fun j _ => ?_)
  by_cases hlt : j.val < i.val
  · have hne : j ≠ i := fun h => by subst h; omega
    have h1 : j.val ≤ i.val := by omega
    have h2 : ¬ (i.val ≤ j.val) := by omega
    have hd : natDist i.val j.val = i.val - j.val := by unfold natDist; omega
    simp [hne, h1, h2, hd]
  · by_cases heq : j = i
    · subst heq; simp [natDist_self]
    · have hgt : i.val < j.val := by
        have hne : j.val ≠ i.val := fun h => heq (Fin.ext h)
        omega
      have h1 : ¬ (j.val ≤ i.val) := by omega
      have h2 : i.val ≤ j.val := by omega
      have hd : natDist i.val j.val = j.val - i.val := by unfold natDist; omega
      simp [heq, h1, h2, hd]

/-- **Exact Closed Form of Finite Line Normalization (`lineMass_closed`):**
`(1 - ρ) Z_i = 1 + ρ - ρ^{i+1} - ρ^{n-i}`. -/
theorem lineMass_closed (n : ℕ) (ρ : ℝ) (i : Fin n) :
    (1 - ρ) * lineMass n ρ i = 1 + ρ - ρ ^ (i.val + 1) - ρ ^ (n - i.val) := by
  have h1 : lineMass n ρ i =
      biLineFwd n ρ (fun _ => 1) (i.val + 1) + biLineRev n ρ (fun _ => 1) (n - i.val) - 1 := by
    have hs := biLine_self_correction n ρ (fun _ => 1) i
    unfold lineMass
    have hmv : ((expLineKernel n ρ).mulVec (fun _ => 1)) i = ∑ j : Fin n, expLineKernel n ρ i j := by
      simp [Matrix.mulVec, dotProduct]
    linarith
  have hfwd : ∀ k, k ≤ n → (1 - ρ) * biLineFwd n ρ (fun _ => 1) k = 1 - ρ ^ k := by
    intro k
    induction k with
    | zero => intro _; simp [biLineFwd]
    | succ k ih =>
      intro hk
      have hlt : k < n := by omega
      rw [biLineFwd]
      simp only [hlt, ↓reduceDIte]
      have hih := ih (by omega)
      calc (1 - ρ) * (1 + ρ * biLineFwd n ρ (fun _ => 1) k)
          = 1 - ρ + ρ * ((1 - ρ) * biLineFwd n ρ (fun _ => 1) k) := by ring
        _ = 1 - ρ + ρ * (1 - ρ ^ k) := by rw [hih]
        _ = 1 - ρ ^ (k + 1) := by rw [pow_succ]; ring
  have hrev : ∀ d, d ≤ n → (1 - ρ) * biLineRev n ρ (fun _ => 1) d = 1 - ρ ^ d := by
    intro d
    induction d with
    | zero => intro _; simp [biLineRev]
    | succ d ih =>
      intro hd
      have hlt : n - 1 - d < n := by omega
      rw [biLineRev]
      simp only [hlt, ↓reduceDIte]
      have hih := ih (by omega)
      calc (1 - ρ) * (1 + ρ * biLineRev n ρ (fun _ => 1) d)
          = 1 - ρ + ρ * ((1 - ρ) * biLineRev n ρ (fun _ => 1) d) := by ring
        _ = 1 - ρ + ρ * (1 - ρ ^ d) := by rw [hih]
        _ = 1 - ρ ^ (d + 1) := by rw [pow_succ]; ring
  have hf := hfwd (i.val + 1) (by omega)
  have hr := hrev (n - i.val) (by omega)
  rw [h1]
  linarith

/-- **Strict Positivity of Finite Line Mass (`lineMass_pos`):**
For `ρ ≥ 0`, every site satisfies `1 ≤ lineMass n ρ i` (hence `0 < lineMass n ρ i`). -/
theorem lineMass_pos {n : ℕ} {ρ : ℝ} (hρ : 0 ≤ ρ) (i : Fin n) :
    1 ≤ lineMass n ρ i ∧ 0 < lineMass n ρ i := by
  have hterm : ∀ j : Fin n, 0 ≤ expLineKernel n ρ i j :=
    fun j => pow_nonneg hρ _
  have hle : expLineKernel n ρ i i ≤ lineMass n ρ i :=
    Finset.single_le_sum (f := fun j => expLineKernel n ρ i j) (fun j _ => hterm j) (Finset.mem_univ i)
  have hdiag : expLineKernel n ρ i i = 1 := by simp [expLineKernel, natDist_self]
  rw [hdiag] at hle
  exact ⟨hle, by linarith⟩

/-- **Row-Stochasticity of `normBiLine` (`normBiLine_stochastic`):** -/
theorem normBiLine_stochastic {n : ℕ} {ρ : ℝ} (hρ : 0 ≤ ρ) :
    rowStochastic (normBiLine n ρ) := by
  refine ⟨fun i j => div_nonneg (pow_nonneg hρ _) (le_of_lt (lineMass_pos hρ i).2), fun i => ?_⟩
  unfold normBiLine
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (lineMass_pos hρ i).2)

/-- **Exact Unit BIBO Sup-Norm Gain (`normBiLine_bibo_exact`):**
For `0 < n` and `ρ ≥ 0`, `‖A_n(ρ) x‖_∞ ≤ ‖x‖_∞` and `A_n(ρ) 1 = 1` (with an explicit nonempty site
witness) attains unit gain `1` identically. -/
theorem normBiLine_bibo_exact {n : ℕ} (hn : 0 < n) {ρ : ℝ} (hρ : 0 ≤ ρ) :
    (∀ (x : Fin n → ℝ) (M : ℝ), (∀ j, |x j| ≤ M) →
      ∀ i : Fin n, |((normBiLine n ρ).mulVec x) i| ≤ M) ∧
    (∀ i : Fin n, ((normBiLine n ρ).mulVec (fun _ => 1)) i = 1) ∧
    (∃ i : Fin n, ((normBiLine n ρ).mulVec (fun _ => 1)) i = 1) := by
  have hst := normBiLine_stochastic (n := n) hρ
  have hones : ∀ i : Fin n, ((normBiLine n ρ).mulVec (fun _ => 1)) i = 1 := by
    intro i; simp [Matrix.mulVec, dotProduct, hst.2 i]
  refine ⟨?_, hones, ⟨⟨0, hn⟩, hones ⟨0, hn⟩⟩⟩
  intro x M hM i
  calc |((normBiLine n ρ).mulVec x) i|
      = |∑ j : Fin n, normBiLine n ρ i j * x j| := by simp [Matrix.mulVec, dotProduct]
    _ ≤ ∑ j : Fin n, |normBiLine n ρ i j * x j| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ j : Fin n, normBiLine n ρ i j * |x j| := by
        refine Finset.sum_congr rfl (fun j _ => ?_)
        rw [abs_mul, abs_of_nonneg (hst.1 i j)]
    _ ≤ ∑ j : Fin n, normBiLine n ρ i j * M :=
        Finset.sum_le_sum (fun j _ => mul_le_mul_of_nonneg_left (hM j) (hst.1 i j))
    _ = (∑ j : Fin n, normBiLine n ρ i j) * M := (Finset.sum_mul _ _ _).symm
    _ = M := by rw [hst.2 i, one_mul]

/-- Exact tridiagonal inverse `T_n(ρ)⁻¹` of the bidirectional exponential line kernel. -/
noncomputable def expLineInv (n : ℕ) (ρ : ℝ) : Rect n n :=
  if n ≤ 1 then 1
  else fun i j =>
    if i = j then
      (1 + (if 0 < i.val ∧ i.val + 1 < n then ρ ^ 2 else 0)) / (1 - ρ ^ 2)
    else if natDist i.val j.val = 1 then
      -ρ / (1 - ρ ^ 2)
    else 0

/-- Exact `O(n)` tridiagonal inverse `A_n(ρ)⁻¹ = T_n(ρ)⁻¹ D` of the normalized line scan. -/
noncomputable def normBiLineInv (n : ℕ) (ρ : ℝ) : Rect n n :=
  expLineInv n ρ * Matrix.diagonal (lineMass n ρ)

theorem expLineKernel_transpose (n : ℕ) (ρ : ℝ) :
    (expLineKernel n ρ).transpose = expLineKernel n ρ := by
  ext i j
  simp [expLineKernel, natDist_comm]

theorem expLineInv_transpose (n : ℕ) (ρ : ℝ) :
    (expLineInv n ρ).transpose = expLineInv n ρ := by
  ext i j
  rw [Matrix.transpose_apply]
  unfold expLineInv
  by_cases h1 : n ≤ 1
  · simp [h1, Matrix.one_apply, eq_comm]
  · simp only [h1, ↓reduceIte]
    by_cases hij : i = j
    · subst hij; simp
    · have hji : j ≠ i := Ne.symm hij
      simp [hij, hji, natDist_comm]

/-- **Exact Tridiagonal Inverse Identity (`expLineKernel_inverse_tridiag`):**
For `ρ² ≠ 1` (in particular all `0 ≤ ρ < 1`), `expLineInv n ρ` is the exact two-sided inverse
of `expLineKernel n ρ`. -/
theorem expLineKernel_inverse_tridiag {n : ℕ} {ρ : ℝ} (hρ : ρ ^ 2 ≠ 1) :
    expLineInv n ρ * expLineKernel n ρ = 1 ∧ expLineKernel n ρ * expLineInv n ρ = 1 := by
  have hden : 1 - ρ ^ 2 ≠ 0 := sub_ne_zero.mpr (Ne.symm hρ)
  have hleft : expLineInv n ρ * expLineKernel n ρ = 1 := by
    ext i k
    by_cases hn : n ≤ 1
    · have hik : i = k := Fin.ext (by have := i.isLt; have := k.isLt; omega)
      subst hik
      simp only [expLineInv, hn, ↓reduceIte, one_mul, Matrix.one_apply_eq, expLineKernel,
        natDist_self, pow_zero]
    · have hge2 : 2 ≤ n := by omega
      rw [Matrix.mul_apply]
      unfold expLineInv expLineKernel
      simp only [hn, ↓reduceIte]
      by_cases hi0 : i.val = 0
      · have h1lt : 1 < n := by omega
        let j1 : Fin n := ⟨1, h1lt⟩
        have hne01 : i ≠ j1 := fun h => by have := congr_arg Fin.val h; dsimp only [j1] at this; omega
        have hpair : ∑ j : Fin n,
            (if i = j then (1 + if 0 < i.val ∧ i.val + 1 < n then ρ ^ 2 else 0) / (1 - ρ ^ 2)
             else if natDist i.val j.val = 1 then -ρ / (1 - ρ ^ 2) else 0) *
              ρ ^ natDist j.val k.val =
            (1 / (1 - ρ ^ 2)) * ρ ^ natDist i.val k.val +
              (-ρ / (1 - ρ ^ 2)) * ρ ^ natDist j1.val k.val := by
          have hsupp : ∀ j : Fin n, j ∉ ({i, j1} : Finset (Fin n)) →
              (if i = j then (1 + if 0 < i.val ∧ i.val + 1 < n then ρ ^ 2 else 0) / (1 - ρ ^ 2)
               else if natDist i.val j.val = 1 then -ρ / (1 - ρ ^ 2) else 0) *
                ρ ^ natDist j.val k.val = 0 := by
            intro j hj
            simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hj
            have hne1 : i ≠ j := Ne.symm hj.1
            have hnd : natDist i.val j.val ≠ 1 := by
              unfold natDist
              intro h1
              apply hj.2
              ext; dsimp only [j1]; omega
            simp [hne1, hnd]
          rw [← Finset.sum_subset (Finset.subset_univ ({i, j1} : Finset (Fin n)))
            (fun j _ hj => hsupp j hj)]
          rw [Finset.sum_pair hne01]
          have hd01 : natDist i.val j1.val = 1 := by unfold natDist; dsimp only [j1]; omega
          rw [hd01]
          simp [hi0, hne01]
        rw [hpair]
        by_cases hik : i = k
        · subst hik
          have hd0 : natDist i.val i.val = 0 := natDist_self _
          have hd1 : natDist j1.val i.val = 1 := by unfold natDist; dsimp only [j1]; omega
          rw [hd0, hd1, Matrix.one_apply_eq]
          field_simp [hden]; ring
        · have hkpos : 1 ≤ k.val := by
            have : k.val ≠ 0 := fun h => hik (Fin.ext (by omega))
            omega
          have hd0 : natDist i.val k.val = k.val := by unfold natDist; omega
          have hd1 : natDist j1.val k.val = k.val - 1 := by unfold natDist; dsimp only [j1]; omega
          have hpow : ρ ^ k.val = ρ * ρ ^ (k.val - 1) := by
            conv_lhs => rw [show k.val = (k.val - 1) + 1 by omega, pow_succ]
            ring
          rw [hd0, hd1, hpow, Matrix.one_apply_ne hik]
          field_simp [hden]; ring
      · by_cases hin : i.val + 1 = n
        · let jm : Fin n := ⟨n - 2, by omega⟩
          have hnem : i ≠ jm := fun h => by have := congr_arg Fin.val h; dsimp only [jm] at this; omega
          have hpair : ∑ j : Fin n,
              (if i = j then (1 + if 0 < i.val ∧ i.val + 1 < n then ρ ^ 2 else 0) / (1 - ρ ^ 2)
               else if natDist i.val j.val = 1 then -ρ / (1 - ρ ^ 2) else 0) *
                ρ ^ natDist j.val k.val =
              (1 / (1 - ρ ^ 2)) * ρ ^ natDist i.val k.val +
                (-ρ / (1 - ρ ^ 2)) * ρ ^ natDist jm.val k.val := by
            have hsupp : ∀ j : Fin n, j ∉ ({i, jm} : Finset (Fin n)) →
                (if i = j then (1 + if 0 < i.val ∧ i.val + 1 < n then ρ ^ 2 else 0) / (1 - ρ ^ 2)
                 else if natDist i.val j.val = 1 then -ρ / (1 - ρ ^ 2) else 0) *
                  ρ ^ natDist j.val k.val = 0 := by
              intro j hj
              simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hj
              have hne1 : i ≠ j := Ne.symm hj.1
              have hnd : natDist i.val j.val ≠ 1 := by
                unfold natDist
                intro h1
                apply hj.2
                ext; dsimp only [jm]; have := j.isLt; omega
              simp [hne1, hnd]
            rw [← Finset.sum_subset (Finset.subset_univ ({i, jm} : Finset (Fin n)))
              (fun j _ hj => hsupp j hj)]
            rw [Finset.sum_pair hnem]
            have hdm : natDist i.val jm.val = 1 := by unfold natDist; dsimp only [jm]; omega
            have hnot : ¬ (0 < i.val ∧ i.val + 1 < n) := by omega
            simp [hnot, hnem, hdm]
          rw [hpair]
          by_cases hik : i = k
          · subst hik
            have hd0 : natDist i.val i.val = 0 := natDist_self _
            have hd1 : natDist jm.val i.val = 1 := by unfold natDist; dsimp only [jm]; omega
            rw [hd0, hd1, Matrix.one_apply_eq]
            field_simp [hden]; ring
          · have hkle : k.val ≤ n - 2 := by
              have := k.isLt
              have : k.val ≠ i.val := fun h => hik (Fin.ext h.symm)
              omega
            have hd0 : natDist i.val k.val = (n - 2 - k.val) + 1 := by unfold natDist; omega
            have hd1 : natDist jm.val k.val = n - 2 - k.val := by unfold natDist; dsimp only [jm]; omega
            rw [hd0, hd1, pow_succ, Matrix.one_apply_ne hik]
            field_simp [hden]; ring
        · have hint : 0 < i.val ∧ i.val + 1 < n := by have := i.isLt; omega
          let jm : Fin n := ⟨i.val - 1, by omega⟩
          let jp : Fin n := ⟨i.val + 1, hint.2⟩
          have hne_im : i ≠ jm := fun h => by have := congr_arg Fin.val h; dsimp only [jm] at this; omega
          have hne_ip : i ≠ jp := fun h => by have := congr_arg Fin.val h; dsimp only [jp] at this; omega
          have hne_mp : jm ≠ jp := fun h => by have := congr_arg Fin.val h; dsimp only [jm, jp] at this; omega
          have htriple : ∑ j : Fin n,
              (if i = j then (1 + if 0 < i.val ∧ i.val + 1 < n then ρ ^ 2 else 0) / (1 - ρ ^ 2)
               else if natDist i.val j.val = 1 then -ρ / (1 - ρ ^ 2) else 0) *
                ρ ^ natDist j.val k.val =
              ((1 + ρ ^ 2) / (1 - ρ ^ 2)) * ρ ^ natDist i.val k.val +
                (-ρ / (1 - ρ ^ 2)) * ρ ^ natDist jm.val k.val +
                (-ρ / (1 - ρ ^ 2)) * ρ ^ natDist jp.val k.val := by
            have hsupp : ∀ j : Fin n, j ∉ ({i, jm, jp} : Finset (Fin n)) →
                (if i = j then (1 + if 0 < i.val ∧ i.val + 1 < n then ρ ^ 2 else 0) / (1 - ρ ^ 2)
                 else if natDist i.val j.val = 1 then -ρ / (1 - ρ ^ 2) else 0) *
                  ρ ^ natDist j.val k.val = 0 := by
              intro j hj
              simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hj
              have hne1 : i ≠ j := Ne.symm hj.1
              have hnd : natDist i.val j.val ≠ 1 := by
                unfold natDist
                intro h1
                rcases lt_or_gt_of_ne (fun he => hne1 (Fin.ext he)) with hlt | hgt
                · apply hj.2.2; ext; dsimp only [jp]; omega
                · apply hj.2.1; ext; dsimp only [jm]; omega
              simp [hne1, hnd]
            rw [← Finset.sum_subset (Finset.subset_univ ({i, jm, jp} : Finset (Fin n)))
              (fun j _ hj => hsupp j hj)]
            have hni : i ∉ ({jm, jp} : Finset (Fin n)) := by simp [hne_im, hne_ip]
            rw [Finset.sum_insert hni, Finset.sum_pair hne_mp]
            have hdm : natDist i.val jm.val = 1 := by unfold natDist; dsimp only [jm]; omega
            have hdp : natDist i.val jp.val = 1 := by unfold natDist; dsimp only [jp]; omega
            simp [hint, hne_im, hne_ip, hdm, hdp]
            ring
          rw [htriple]
          by_cases hik : i = k
          · subst hik
            have hd0 : natDist i.val i.val = 0 := natDist_self _
            have hdm : natDist jm.val i.val = 1 := by unfold natDist; dsimp only [jm]; omega
            have hdp : natDist jp.val i.val = 1 := by unfold natDist; dsimp only [jp]; omega
            rw [hd0, hdm, hdp, Matrix.one_apply_eq]
            field_simp [hden]; ring
          · rw [Matrix.one_apply_ne hik]
            rcases lt_or_gt_of_ne (fun he => hik (Fin.ext he.symm)) with hklt | hkgt
            · have hdm : natDist jm.val k.val = i.val - 1 - k.val := by
                unfold natDist; dsimp only [jm]; omega
              have hd0 : natDist i.val k.val = (i.val - 1 - k.val) + 1 := by
                unfold natDist; omega
              have hdp : natDist jp.val k.val = (i.val - 1 - k.val) + 2 := by
                unfold natDist; dsimp only [jp]; omega
              rw [hd0, hdm, hdp, pow_succ, pow_add]
              field_simp [hden]; ring
            · have hdp : natDist jp.val k.val = k.val - (i.val + 1) := by
                unfold natDist; dsimp only [jp]; omega
              have hd0 : natDist i.val k.val = (k.val - (i.val + 1)) + 1 := by
                unfold natDist; omega
              have hdm : natDist jm.val k.val = (k.val - (i.val + 1)) + 2 := by
                unfold natDist; dsimp only [jm]; omega
              rw [hd0, hdm, hdp, pow_succ, pow_add]
              field_simp [hden]; ring
  have hright : expLineKernel n ρ * expLineInv n ρ = 1 := by
    have ht := congr_arg Matrix.transpose hleft
    rw [Matrix.transpose_mul, expLineKernel_transpose, expLineInv_transpose, Matrix.transpose_one] at ht
    exact ht
  exact ⟨hleft, hright⟩

/-- **Exact Two-Sided Inverse of Normalized Bidirectional Line Scan (`normBiLine_inverse_exact`):** -/
theorem normBiLine_inverse_exact {n : ℕ} {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) :
    normBiLineInv n ρ * normBiLine n ρ = 1 ∧ normBiLine n ρ * normBiLineInv n ρ = 1 := by
  have hρsq : ρ ^ 2 ≠ 1 := by nlinarith
  have hT := expLineKernel_inverse_tridiag (n := n) hρsq
  have hA_eq : normBiLine n ρ =
      Matrix.diagonal (fun i => (lineMass n ρ i)⁻¹) * expLineKernel n ρ := by
    ext i j
    simp [normBiLine, Matrix.diagonal_mul, div_eq_inv_mul]
  have hD_inv : Matrix.diagonal (lineMass n ρ) * Matrix.diagonal (fun i => (lineMass n ρ i)⁻¹) = 1 := by
    ext i j
    by_cases h : i = j
    · subst h
      simp [mul_inv_cancel₀ (ne_of_gt (lineMass_pos hρ0 i).2)]
    · simp [h]
  have hD_inv2 : Matrix.diagonal (fun i => (lineMass n ρ i)⁻¹) * Matrix.diagonal (lineMass n ρ) = 1 := by
    ext i j
    by_cases h : i = j
    · subst h
      simp [inv_mul_cancel₀ (ne_of_gt (lineMass_pos hρ0 i).2)]
    · simp [h]
  constructor
  · unfold normBiLineInv
    rw [hA_eq, Matrix.mul_assoc, ← Matrix.mul_assoc (Matrix.diagonal (lineMass n ρ)), hD_inv,
      one_mul, hT.1]
  · unfold normBiLineInv
    rw [hA_eq, Matrix.mul_assoc, ← Matrix.mul_assoc (expLineKernel n ρ), hT.2, one_mul, hD_inv2]

/-- **Full Spatial Rank of Normalized Bidirectional Line Scan (`normBiLine_full_rank`):** -/
theorem normBiLine_full_rank {n : ℕ} {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) :
    (normBiLine n ρ).rank = n := by
  have hinv := (normBiLine_inverse_exact (n := n) hρ0 hρ1).1
  apply le_antisymm (Matrix.rank_le_width (normBiLine n ρ))
  calc n = (1 : Rect n n).rank := by rw [Matrix.rank_one, Fintype.card_fin]
    _ = (normBiLineInv n ρ * normBiLine n ρ).rank := by rw [hinv]
    _ ≤ (normBiLine n ρ).rank := Matrix.rank_mul_le_right (normBiLineInv n ρ) (normBiLine n ρ)

/-- **Exact Determinant of `T_n(ρ)` (`expLineKernel_det`):**
For every `n ≥ 1`, `det (expLineKernel n ρ) = (1 - ρ²) ^ (n - 1)`. -/
theorem expLineKernel_det (n : ℕ) (hn : 1 ≤ n) (ρ : ℝ) :
    (expLineKernel n ρ).det = (1 - ρ ^ 2) ^ (n - 1) := by
  suffices ∀ m : ℕ, (expLineKernel (m + 1) ρ).det = (1 - ρ ^ 2) ^ m by
    cases n with
    | zero => omega
    | succ m => exact this m
  intro m
  induction m with
  | zero =>
    rw [pow_zero, Matrix.det_fin_one]
    simp [expLineKernel, natDist_self]
  | succ m ih =>
    let T := expLineKernel (m + 2) ρ
    let i0 : Fin (m + 2) := 0
    let i1 : Fin (m + 2) := ⟨1, by omega⟩
    have hne : i0 ≠ i1 := by simp [i0, i1]
    let T' := T.updateRow i0 (T i0 + (-ρ) • T i1)
    have hdet_eq : T'.det = T.det := Matrix.det_updateRow_add_smul_self T hne (-ρ)
    have hrow0 : ∀ j : Fin (m + 2), T' 0 j = if j = 0 then 1 - ρ ^ 2 else 0 := by
      intro j
      dsimp only [T', i0, i1, T]
      rw [Matrix.updateRow_self]
      by_cases hj : j = 0
      · subst hj
        simp [expLineKernel, natDist]; ring
      · have hjpos : 1 ≤ j.val := by
          have : j.val ≠ 0 := fun h => hj (Fin.ext h)
          omega
        simp only [hj, ↓reduceIte, Pi.add_apply, Pi.smul_apply, smul_eq_mul, expLineKernel,
          Fin.val_zero]
        have hd0 : natDist 0 j.val = (j.val - 1) + 1 := by unfold natDist; omega
        have hd1 : natDist 1 j.val = j.val - 1 := by unfold natDist; omega
        rw [hd0, hd1, pow_succ]
        ring
    have hsub : T'.submatrix Fin.succ Fin.succ = expLineKernel (m + 1) ρ := by
      ext a b
      dsimp only [T', i0, T]
      rw [Matrix.submatrix_apply, Matrix.updateRow_ne (Fin.succ_ne_zero a)]
      simp [expLineKernel, natDist]
    rw [← hdet_eq, Matrix.det_succ_row_zero]
    rw [Finset.sum_eq_single (0 : Fin (m + 2))]
    · simp only [Fin.val_zero, pow_zero, one_mul, hrow0 0, ↓reduceIte, Fin.succAbove_zero]
      change (1 - ρ ^ 2) * (T'.submatrix Fin.succ Fin.succ).det = (1 - ρ ^ 2) ^ (m + 1)
      rw [hsub, ih, pow_succ]
      ring
    · intro j _ hj
      simp [hrow0 j, hj]
    · intro h; exact absurd (Finset.mem_univ _) h

/-- **Inverse Conditioning Sup-Norm Bound (`normBiLine_inverse_bound`):**
For `0 ≤ ρ < 1`, every row sum of `|A_n(ρ)⁻¹|` is bounded by `((1 + ρ) / (1 - ρ))²`. -/
theorem normBiLine_inverse_bound {n : ℕ} {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (i : Fin n) :
    ∑ j : Fin n, |(normBiLineInv n ρ) i j| ≤ ((1 + ρ) / (1 - ρ)) ^ 2 := by
  have h1m : 0 < 1 - ρ := by linarith
  have h1p : 0 < 1 + ρ := by linarith
  have h1m2 : 0 < 1 - ρ ^ 2 := by nlinarith
  have hZ_le : ∀ j : Fin n, lineMass n ρ j ≤ (1 + ρ) / (1 - ρ) := by
    intro j
    rw [le_div_iff₀ h1m, mul_comm, lineMass_closed]
    have hp1 : 0 ≤ ρ ^ (j.val + 1) := pow_nonneg hρ0 _
    have hp2 : 0 ≤ ρ ^ (n - j.val) := pow_nonneg hρ0 _
    linarith
  have hTinv_row : ∑ j : Fin n, |(expLineInv n ρ) i j| ≤ (1 + ρ) / (1 - ρ) := by
    by_cases hn : n ≤ 1
    · have hrow1 : ∑ j : Fin n, |(expLineInv n ρ) i j| = 1 := by
        simp only [expLineInv, hn, ↓reduceIte]
        rw [Finset.sum_eq_single i]
        · simp
        · intro j _ hji; simp [Matrix.one_apply_ne (Ne.symm hji)]
        · intro h; exact absurd (Finset.mem_univ _) h
      rw [hrow1, one_le_div h1m]; linarith
    · unfold expLineInv
      simp only [hn, ↓reduceIte]
      have hterm_le : ∀ j : Fin n,
          |if i = j then (1 + if 0 < i.val ∧ i.val + 1 < n then ρ ^ 2 else 0) / (1 - ρ ^ 2)
           else if natDist i.val j.val = 1 then -ρ / (1 - ρ ^ 2) else 0| ≤
          (if i = j then (1 + ρ ^ 2) / (1 - ρ ^ 2) else 0) +
          (if j.val + 1 = i.val then ρ / (1 - ρ ^ 2) else 0) +
          (if j.val = i.val + 1 then ρ / (1 - ρ ^ 2) else 0) := by
        intro j
        by_cases hij : i = j
        · subst hij
          simp only [↓reduceIte, show ¬ (i.val + 1 = i.val) by omega, show ¬ (i.val = i.val + 1) by omega,
            add_zero]
          split_ifs
          · rw [abs_of_nonneg (div_nonneg (by positivity) (le_of_lt h1m2))]
          · rw [abs_of_nonneg (div_nonneg (by norm_num) (le_of_lt h1m2))]
            exact div_le_div_of_nonneg_right (by nlinarith) (le_of_lt h1m2)
        · by_cases hnd : natDist i.val j.val = 1
          · simp only [hij, ↓reduceIte, hnd, zero_add]
            rw [abs_div, abs_neg, abs_of_nonneg hρ0, abs_of_nonneg (le_of_lt h1m2)]
            have hor : j.val + 1 = i.val ∨ j.val = i.val + 1 := by unfold natDist at hnd; omega
            rcases hor with h1 | h2
            · have hnot : ¬ (j.val = i.val + 1) := by omega
              simp [h1, hnot]
            · rw [h2]
              have hnot' : ¬ (i.val + 1 + 1 = i.val) := by omega
              simp [hnot']
          · simp only [hij, ↓reduceIte, hnd, abs_zero]
            have h1 : 0 ≤ (if j.val + 1 = i.val then ρ / (1 - ρ ^ 2) else 0) := by
              split_ifs
              · exact div_nonneg hρ0 (le_of_lt h1m2)
              · exact le_rfl
            have h2 : 0 ≤ (if j.val = i.val + 1 then ρ / (1 - ρ ^ 2) else 0) := by
              split_ifs
              · exact div_nonneg hρ0 (le_of_lt h1m2)
              · exact le_rfl
            linarith
      have hsum_le := Finset.sum_le_sum (fun j (_ : j ∈ Finset.univ) => hterm_le j)
      simp_rw [Finset.sum_add_distrib] at hsum_le
      have hs1 : ∑ j : Fin n, (if i = j then (1 + ρ ^ 2) / (1 - ρ ^ 2) else 0) =
          (1 + ρ ^ 2) / (1 - ρ ^ 2) := by simp
      have hs2 : ∑ j : Fin n, (if j.val + 1 = i.val then ρ / (1 - ρ ^ 2) else 0) ≤
          ρ / (1 - ρ ^ 2) := by
        by_cases hi0 : 0 < i.val
        · rw [Finset.sum_eq_single ⟨i.val - 1, by omega⟩]
          · simp [show i.val - 1 + 1 = i.val by omega]
          · intro j _ hne
            have hnot : ¬ (j.val + 1 = i.val) := fun h => hne (Fin.ext (by dsimp only; omega))
            simp [hnot]
          · intro h; exact absurd (Finset.mem_univ _) h
        · have hzero : ∑ j : Fin n, (if j.val + 1 = i.val then ρ / (1 - ρ ^ 2) else 0) = 0 := by
            refine Finset.sum_eq_zero (fun j _ => ?_)
            have hnot : ¬ (j.val + 1 = i.val) := by omega
            simp [hnot]
          rw [hzero]
          exact div_nonneg hρ0 (le_of_lt h1m2)
      have hs3 : ∑ j : Fin n, (if j.val = i.val + 1 then ρ / (1 - ρ ^ 2) else 0) ≤
          ρ / (1 - ρ ^ 2) := by
        by_cases hin : i.val + 1 < n
        · rw [Finset.sum_eq_single ⟨i.val + 1, hin⟩]
          · simp
          · intro j _ hne
            have hnot : ¬ (j.val = i.val + 1) := fun h => hne (Fin.ext h)
            simp [hnot]
          · intro h; exact absurd (Finset.mem_univ _) h
        · have hzero : ∑ j : Fin n, (if j.val = i.val + 1 then ρ / (1 - ρ ^ 2) else 0) = 0 := by
            refine Finset.sum_eq_zero (fun j _ => ?_)
            have := j.isLt
            have hnot : ¬ (j.val = i.val + 1) := by omega
            simp [hnot]
          rw [hzero]
          exact div_nonneg hρ0 (le_of_lt h1m2)
      have hcomb : (1 + ρ ^ 2) / (1 - ρ ^ 2) + ρ / (1 - ρ ^ 2) + ρ / (1 - ρ ^ 2) =
          (1 + ρ) / (1 - ρ) := by
        have h1m2_ne : 1 - ρ ^ 2 ≠ 0 := ne_of_gt h1m2
        have h1m_ne : 1 - ρ ≠ 0 := ne_of_gt h1m
        field_simp [h1m2_ne, h1m_ne]
        ring
      linarith
  calc ∑ j : Fin n, |(normBiLineInv n ρ) i j|
      = ∑ j : Fin n, |(expLineInv n ρ) i j| * lineMass n ρ j := by
        refine Finset.sum_congr rfl (fun j _ => ?_)
        unfold normBiLineInv
        rw [Matrix.mul_diagonal, abs_mul, abs_of_pos (lineMass_pos hρ0 j).2]
    _ ≤ ∑ j : Fin n, |(expLineInv n ρ) i j| * ((1 + ρ) / (1 - ρ)) :=
        Finset.sum_le_sum (fun j _ => mul_le_mul_of_nonneg_left (hZ_le j) (abs_nonneg _))
    _ = (∑ j : Fin n, |(expLineInv n ρ) i j|) * ((1 + ρ) / (1 - ρ)) := (Finset.sum_mul _ _ _).symm
    _ ≤ ((1 + ρ) / (1 - ρ)) * ((1 + ρ) / (1 - ρ)) :=
        mul_le_mul_of_nonneg_right hTinv_row (div_nonneg (le_of_lt h1p) (le_of_lt h1m))
    _ = ((1 + ρ) / (1 - ρ)) ^ 2 := by ring

/-- **Strict Positive Definiteness of `T_n(ρ)⁻¹` via Exact Sum-of-Squares Identity:** -/
theorem expLineInv_posDef_quad {n : ℕ} {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (x : Fin n → ℝ) :
    0 ≤ x ⬝ᵥ (expLineInv n ρ).mulVec x ∧
    (x ⬝ᵥ (expLineInv n ρ).mulVec x = 0 → x = 0) := by
  have h1m2 : 0 < 1 - ρ ^ 2 := by nlinarith
  by_cases hn : n ≤ 1
  · have hq : x ⬝ᵥ (expLineInv n ρ).mulVec x = ∑ i : Fin n, (x i) ^ 2 := by
      simp only [expLineInv, hn, ↓reduceIte, Matrix.one_mulVec, dotProduct]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [hq]
    refine ⟨Finset.sum_nonneg (fun i _ => sq_nonneg _), fun h0 => ?_⟩
    funext i
    have hi : (x i) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (x j))).mp h0 i (Finset.mem_univ i)
    exact sq_eq_zero_iff.mp hi
  · have hge2 : 2 ≤ n := by omega
    let last : Fin n := ⟨n - 1, by omega⟩
    have hsos : (1 - ρ ^ 2) * (x ⬝ᵥ (expLineInv n ρ).mulVec x) =
        (1 - ρ ^ 2) * (x last) ^ 2 +
          ∑ k : Fin (n - 1), (x ⟨k.val, by omega⟩ - ρ * x ⟨k.val + 1, by omega⟩) ^ 2 := by
      have hterm : ∀ i : Fin n,
          (1 - ρ ^ 2) * (x i * ((expLineInv n ρ).mulVec x) i) =
            (x i) ^ 2 * (1 + if 0 < i.val ∧ i.val + 1 < n then ρ ^ 2 else 0) -
              (if h : 0 < i.val then ρ * x i * x ⟨i.val - 1, by omega⟩ else 0) -
              (if h : i.val + 1 < n then ρ * x i * x ⟨i.val + 1, h⟩ else 0) := by
        intro i
        have hmv : ((expLineInv n ρ).mulVec x) i =
            ((1 + if 0 < i.val ∧ i.val + 1 < n then ρ ^ 2 else 0) / (1 - ρ ^ 2)) * x i +
              (if h : 0 < i.val then (-ρ / (1 - ρ ^ 2)) * x ⟨i.val - 1, by omega⟩ else 0) +
              (if h : i.val + 1 < n then (-ρ / (1 - ρ ^ 2)) * x ⟨i.val + 1, h⟩ else 0) := by
          unfold Matrix.mulVec dotProduct expLineInv
          simp only [hn, ↓reduceIte]
          have hdecomp : ∀ j : Fin n,
              (if i = j then (1 + if 0 < i.val ∧ i.val + 1 < n then ρ ^ 2 else 0) / (1 - ρ ^ 2)
               else if natDist i.val j.val = 1 then -ρ / (1 - ρ ^ 2) else 0) * x j =
              (if j = i then ((1 + if 0 < i.val ∧ i.val + 1 < n then ρ ^ 2 else 0) / (1 - ρ ^ 2)) * x j else 0) +
              (if j.val + 1 = i.val then (-ρ / (1 - ρ ^ 2)) * x j else 0) +
              (if j.val = i.val + 1 then (-ρ / (1 - ρ ^ 2)) * x j else 0) := by
            intro j
            by_cases hij : j = i
            · subst hij
              simp
            · have hji : i ≠ j := Ne.symm hij
              by_cases h1 : j.val + 1 = i.val
              · have hnd : natDist i.val j.val = 1 := by unfold natDist; omega
                have h2 : ¬ (j.val = i.val + 1) := by omega
                simp only [hji, hnd, hij, h1, h2, ↓reduceIte]; ring
              · by_cases h2 : j.val = i.val + 1
                · have hnd' : natDist i.val (i.val + 1) = 1 := by unfold natDist; omega
                  have hnot' : ¬ (i.val + 1 + 1 = i.val) := by omega
                  simp only [hji, hij, h2, hnd', hnot', ↓reduceIte]; ring
                · have hnd : natDist i.val j.val ≠ 1 := by
                    unfold natDist; intro h; omega
                  simp only [hji, hnd, hij, h1, h2, ↓reduceIte]; ring
          simp_rw [hdecomp, Finset.sum_add_distrib]
          congr 1
          · congr 1
            · simp
            · by_cases hi0 : 0 < i.val
              · simp only [hi0, ↓reduceDIte]
                rw [Finset.sum_eq_single ⟨i.val - 1, by omega⟩]
                · simp [show i.val - 1 + 1 = i.val by omega]
                · intro j _ hne
                  have hnot : ¬ (j.val + 1 = i.val) := fun h => hne (Fin.ext (by dsimp only; omega))
                  simp [hnot]
                · intro h; exact absurd (Finset.mem_univ _) h
              · simp only [hi0, ↓reduceDIte]
                refine Finset.sum_eq_zero (fun j _ => ?_)
                simp [show ¬ (j.val + 1 = i.val) by omega]
          · by_cases hin : i.val + 1 < n
            · simp only [hin, ↓reduceDIte]
              rw [Finset.sum_eq_single ⟨i.val + 1, hin⟩]
              · simp
              · intro j _ hne
                have hnot : ¬ (j.val = i.val + 1) := fun h => hne (Fin.ext h)
                simp [hnot]
              · intro h; exact absurd (Finset.mem_univ _) h
            · simp only [hin, ↓reduceDIte]
              refine Finset.sum_eq_zero (fun j _ => ?_)
              have := j.isLt
              simp [show ¬ (j.val = i.val + 1) by omega]
        rw [hmv]
        have hne : 1 - ρ ^ 2 ≠ 0 := ne_of_gt h1m2
        by_cases h1 : 0 < i.val <;> by_cases h2 : i.val + 1 < n <;>
          simp only [h1, h2, and_self, and_false, false_and, ↓reduceIte, ↓reduceDIte] <;>
          (field_simp [hne]; ring)
      have hlhs : (1 - ρ ^ 2) * (x ⬝ᵥ (expLineInv n ρ).mulVec x) =
          ∑ i : Fin n, ((x i) ^ 2 * (1 + if 0 < i.val ∧ i.val + 1 < n then ρ ^ 2 else 0) -
            (if h : 0 < i.val then ρ * x i * x ⟨i.val - 1, by omega⟩ else 0) -
            (if h : i.val + 1 < n then ρ * x i * x ⟨i.val + 1, h⟩ else 0)) := by
        unfold dotProduct
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl (fun i _ => hterm i)
      rw [hlhs]
      have hrhs_expand : ∑ k : Fin (n - 1),
            (x ⟨k.val, by omega⟩ - ρ * x ⟨k.val + 1, by omega⟩) ^ 2 =
          (∑ k : Fin (n - 1), (x ⟨k.val, by omega⟩) ^ 2) +
          (∑ k : Fin (n - 1), ρ ^ 2 * (x ⟨k.val + 1, by omega⟩) ^ 2) -
          2 * (∑ k : Fin (n - 1), ρ * x ⟨k.val, by omega⟩ * x ⟨k.val + 1, by omega⟩) := by
        calc ∑ k : Fin (n - 1), (x ⟨k.val, by omega⟩ - ρ * x ⟨k.val + 1, by omega⟩) ^ 2
            = ∑ k : Fin (n - 1), ((x ⟨k.val, by omega⟩) ^ 2 +
                ρ ^ 2 * (x ⟨k.val + 1, by omega⟩) ^ 2 -
                2 * (ρ * x ⟨k.val, by omega⟩ * x ⟨k.val + 1, by omega⟩)) :=
              Finset.sum_congr rfl (fun k _ => by ring)
          _ = _ := by rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.mul_sum]
      rw [hrhs_expand]
      have hs_diag1 : ∑ i : Fin n, (x i) ^ 2 =
          (x last) ^ 2 + ∑ k : Fin (n - 1), (x ⟨k.val, by omega⟩) ^ 2 := by
        have := Fin.sum_univ_castSucc (n := n - 1) (f := fun j : Fin ((n - 1) + 1) =>
          (x ⟨j.val, by omega⟩) ^ 2)
        have heq1 : ∑ i : Fin n, (x i) ^ 2 =
            ∑ j : Fin ((n - 1) + 1), (x ⟨j.val, by omega⟩) ^ 2 := by
          refine Fintype.sum_equiv (finCongr (by omega)) _ _ (fun i => rfl)
        rw [heq1, this]
        simp only [Fin.val_castSucc, Fin.val_last]
        dsimp only [last]
        ring
      have hs_diag2 : ∑ i : Fin n, (x i) ^ 2 * (if 0 < i.val ∧ i.val + 1 < n then ρ ^ 2 else 0) +
            ρ ^ 2 * (x last) ^ 2 =
          ∑ k : Fin (n - 1), ρ ^ 2 * (x ⟨k.val + 1, by omega⟩) ^ 2 := by
        have hstep : ∑ k : Fin (n - 1), ρ ^ 2 * (x ⟨k.val + 1, by omega⟩) ^ 2 =
            ∑ i : Fin n, (if 0 < i.val then ρ ^ 2 * (x i) ^ 2 else 0) := by
          symm
          have heq1 : ∑ i : Fin n, (if 0 < i.val then ρ ^ 2 * (x i) ^ 2 else 0) =
              ∑ j : Fin ((n - 1) + 1), (if 0 < j.val then ρ ^ 2 * (x ⟨j.val, by omega⟩) ^ 2 else 0) :=
            Fintype.sum_equiv (finCongr (by omega)) _ _ (fun i => rfl)
          rw [heq1, Fin.sum_univ_succ]
          simp
        rw [hstep]
        have hsplit : ∑ i : Fin n, (if 0 < i.val then ρ ^ 2 * (x i) ^ 2 else 0) =
            (∑ i : Fin n, (x i) ^ 2 * (if 0 < i.val ∧ i.val + 1 < n then ρ ^ 2 else 0)) +
              (∑ i : Fin n, if i = last then ρ ^ 2 * (x i) ^ 2 else 0) := by
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl (fun i _ => ?_)
          by_cases hlast : i = last
          · subst hlast
            have h1 : 0 < last.val := by dsimp only [last]; omega
            have h2 : ¬ (last.val + 1 < n) := by dsimp only [last]; omega
            simp [h1, h2]
          · have hlt : i.val + 1 < n := by
              have := i.isLt
              have : i.val ≠ n - 1 := fun h => hlast (Fin.ext h)
              omega
            by_cases h0 : 0 < i.val <;> simp [hlast, hlt, h0, mul_comm]
        rw [hsplit]
        simp
      have hs_prev : ∑ i : Fin n, (if h : 0 < i.val then ρ * x i * x ⟨i.val - 1, by omega⟩ else 0) =
          ∑ k : Fin (n - 1), ρ * x ⟨k.val, by omega⟩ * x ⟨k.val + 1, by omega⟩ := by
        have heq1 : ∑ i : Fin n, (if h : 0 < i.val then ρ * x i * x ⟨i.val - 1, by omega⟩ else 0) =
            ∑ j : Fin ((n - 1) + 1),
              (if h : 0 < j.val then ρ * x ⟨j.val, by omega⟩ * x ⟨j.val - 1, by omega⟩ else 0) :=
          Fintype.sum_equiv (finCongr (by omega)) _ _ (fun i => rfl)
        rw [heq1, Fin.sum_univ_succ]
        simp only [Fin.val_zero, lt_self_iff_false, ↓reduceDIte, zero_add, Fin.val_succ,
          Nat.succ_pos, Nat.add_sub_cancel]
        refine Finset.sum_congr rfl (fun k _ => by ring)
      have hs_next : ∑ i : Fin n, (if h : i.val + 1 < n then ρ * x i * x ⟨i.val + 1, h⟩ else 0) =
          ∑ k : Fin (n - 1), ρ * x ⟨k.val, by omega⟩ * x ⟨k.val + 1, by omega⟩ := by
        have heq1 : ∑ i : Fin n, (if h : i.val + 1 < n then ρ * x i * x ⟨i.val + 1, h⟩ else 0) =
            ∑ j : Fin ((n - 1) + 1),
              (if h : j.val + 1 < n then ρ * x ⟨j.val, by omega⟩ * x ⟨j.val + 1, h⟩ else 0) :=
          Fintype.sum_equiv (finCongr (by omega)) _ _ (fun i => rfl)
        rw [heq1, Fin.sum_univ_castSucc]
        have hlast_not : ¬ ((Fin.last (n - 1)).val + 1 < n) := by simp; omega
        simp only [hlast_not, ↓reduceDIte, add_zero, Fin.val_castSucc]
        refine Finset.sum_congr rfl (fun k _ => ?_)
        have hk : k.val + 1 < n := by omega
        simp [hk]
      have hsum_split : ∑ i : Fin n, ((x i) ^ 2 * (1 + if 0 < i.val ∧ i.val + 1 < n then ρ ^ 2 else 0) -
            (if h : 0 < i.val then ρ * x i * x ⟨i.val - 1, by omega⟩ else 0) -
            (if h : i.val + 1 < n then ρ * x i * x ⟨i.val + 1, h⟩ else 0)) =
          (∑ i : Fin n, (x i) ^ 2) +
            (∑ i : Fin n, (x i) ^ 2 * (if 0 < i.val ∧ i.val + 1 < n then ρ ^ 2 else 0)) -
            (∑ i : Fin n, if h : 0 < i.val then ρ * x i * x ⟨i.val - 1, by omega⟩ else 0) -
            (∑ i : Fin n, if h : i.val + 1 < n then ρ * x i * x ⟨i.val + 1, h⟩ else 0) := by
        simp_rw [mul_add, mul_one, Finset.sum_sub_distrib, Finset.sum_add_distrib]
      rw [hsum_split, hs_prev, hs_next]
      linarith
    have hnn_rhs : 0 ≤ (1 - ρ ^ 2) * (x last) ^ 2 +
        ∑ k : Fin (n - 1), (x ⟨k.val, by omega⟩ - ρ * x ⟨k.val + 1, by omega⟩) ^ 2 :=
      add_nonneg (mul_nonneg (le_of_lt h1m2) (sq_nonneg _))
        (Finset.sum_nonneg (fun _ _ => sq_nonneg _))
    refine ⟨nonneg_of_mul_nonneg_right (by linarith) h1m2, fun h0 => ?_⟩
    rw [h0, mul_zero] at hsos
    have hterm1 : (1 - ρ ^ 2) * (x last) ^ 2 = 0 := by
      have h1 : 0 ≤ (1 - ρ ^ 2) * (x last) ^ 2 := mul_nonneg (le_of_lt h1m2) (sq_nonneg _)
      have h2 : 0 ≤ ∑ k : Fin (n - 1), (x ⟨k.val, by omega⟩ - ρ * x ⟨k.val + 1, by omega⟩) ^ 2 :=
        Finset.sum_nonneg (fun _ _ => sq_nonneg _)
      linarith
    have hsum0 : ∑ k : Fin (n - 1), (x ⟨k.val, by omega⟩ - ρ * x ⟨k.val + 1, by omega⟩) ^ 2 = 0 := by
      linarith
    have hlast0 : x last = 0 := by
      have hsq0 : (x last) ^ 2 = 0 := (mul_eq_zero.mp hterm1).resolve_left (ne_of_gt h1m2)
      exact sq_eq_zero_iff.mp hsq0
    have hstep0 : ∀ k : Fin (n - 1), x ⟨k.val, by omega⟩ = ρ * x ⟨k.val + 1, by omega⟩ := by
      intro k
      have hk := (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)).mp hsum0 k (Finset.mem_univ k)
      have hsub := sq_eq_zero_iff.mp hk
      linarith
    have hall : ∀ d : ℕ, d < n → x ⟨n - 1 - d, by omega⟩ = 0 := by
      intro d
      induction d with
      | zero => intro _; simpa [last] using hlast0
      | succ d ih =>
        intro hd
        have hk := hstep0 ⟨n - 1 - (d + 1), by omega⟩
        have hidx : (⟨(n - 1 - (d + 1)) + 1, by omega⟩ : Fin n) = ⟨n - 1 - d, by omega⟩ := by
          ext; dsimp only; omega
        rw [hidx, ih (by omega), mul_zero] at hk
        exact hk
    funext i
    have hd : n - 1 - i.val < n := by omega
    have hfin : (⟨n - 1 - (n - 1 - i.val), by omega⟩ : Fin n) = i := by
      ext; dsimp only; have := i.isLt; omega
    simpa [hfin] using hall (n - 1 - i.val) hd

/-- **Strict Positive Definiteness of `T_n(ρ)`:** -/
theorem expLineKernel_posDef_quad {n : ℕ} {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (x : Fin n → ℝ) :
    0 ≤ x ⬝ᵥ (expLineKernel n ρ).mulVec x ∧
    (x ⬝ᵥ (expLineKernel n ρ).mulVec x = 0 → x = 0) := by
  have hinv := expLineKernel_inverse_tridiag (n := n) (show ρ ^ 2 ≠ 1 by nlinarith)
  set y := (expLineKernel n ρ).mulVec x
  have hxy : x = (expLineInv n ρ).mulVec y := by
    dsimp only [y]
    rw [Matrix.mulVec_mulVec, hinv.1, Matrix.one_mulVec]
  have hq : x ⬝ᵥ y = y ⬝ᵥ (expLineInv n ρ).mulVec y := by
    conv_lhs => rw [hxy]
    rw [dotProduct_comm]
  have hpd := expLineInv_posDef_quad hρ0 hρ1 y
  refine ⟨by rw [hq]; exact hpd.1, fun h0 => ?_⟩
  rw [hq] at h0
  have hy0 : y = 0 := hpd.2 h0
  rw [hxy, hy0, Matrix.mulVec_zero]

/-- **`D`-Weighted Euclidean Contraction of `normBiLine` (`normBiLine_weighted_contraction`):**
`∑_i Z_i (A_n x)_i² ≤ ∑_i Z_i x_i²`. -/
theorem normBiLine_weighted_contraction {n : ℕ} {ρ : ℝ} (hρ0 : 0 ≤ ρ) (x : Fin n → ℝ) :
    ∑ i : Fin n, lineMass n ρ i * (((normBiLine n ρ).mulVec x) i) ^ 2 ≤
      ∑ i : Fin n, lineMass n ρ i * (x i) ^ 2 := by
  have hst := normBiLine_stochastic (n := n) hρ0
  have hrow_cs : ∀ i : Fin n,
      (((normBiLine n ρ).mulVec x) i) ^ 2 ≤ ∑ j : Fin n, normBiLine n ρ i j * (x j) ^ 2 := by
    intro i
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
      (fun j : Fin n => Real.sqrt (normBiLine n ρ i j))
      (fun j : Fin n => Real.sqrt (normBiLine n ρ i j) * x j)
    have hlhs : (∑ j : Fin n, Real.sqrt (normBiLine n ρ i j) *
        (Real.sqrt (normBiLine n ρ i j) * x j)) = ((normBiLine n ρ).mulVec x) i := by
      unfold Matrix.mulVec dotProduct
      refine Finset.sum_congr rfl (fun j _ => ?_)
      rw [← mul_assoc, Real.mul_self_sqrt (hst.1 i j)]
    have hr1 : ∑ j : Fin n, (Real.sqrt (normBiLine n ρ i j)) ^ 2 = 1 := by
      calc ∑ j : Fin n, (Real.sqrt (normBiLine n ρ i j)) ^ 2
          = ∑ j : Fin n, normBiLine n ρ i j :=
            Finset.sum_congr rfl (fun j _ => Real.sq_sqrt (hst.1 i j))
        _ = 1 := hst.2 i
    have hr2 : ∑ j : Fin n, (Real.sqrt (normBiLine n ρ i j) * x j) ^ 2 =
        ∑ j : Fin n, normBiLine n ρ i j * (x j) ^ 2 := by
      refine Finset.sum_congr rfl (fun j _ => ?_)
      rw [mul_pow, Real.sq_sqrt (hst.1 i j)]
    rw [hlhs, hr1, hr2, one_mul] at hcs
    exact hcs
  calc ∑ i : Fin n, lineMass n ρ i * (((normBiLine n ρ).mulVec x) i) ^ 2
      ≤ ∑ i : Fin n, lineMass n ρ i * ∑ j : Fin n, normBiLine n ρ i j * (x j) ^ 2 :=
        Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left (hrow_cs i) (le_of_lt (lineMass_pos hρ0 i).2))
    _ = ∑ i : Fin n, ∑ j : Fin n, expLineKernel n ρ i j * (x j) ^ 2 := by
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        unfold normBiLine
        have hpos := ne_of_gt (lineMass_pos hρ0 i).2
        field_simp [hpos]
    _ = ∑ j : Fin n, (∑ i : Fin n, expLineKernel n ρ i j) * (x j) ^ 2 := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl (fun j _ => (Finset.sum_mul _ _ _).symm)
    _ = ∑ j : Fin n, lineMass n ρ j * (x j) ^ 2 := by
        refine Finset.sum_congr rfl (fun j _ => ?_)
        congr 1
        unfold lineMass expLineKernel
        refine Finset.sum_congr rfl (fun i _ => by rw [natDist_comm])

/-- **Real Eigenvalue Inclusion and Unit Attainment of `normBiLine` (`normBiLine_spectrum`):**
Every real eigenvalue `λ` of `A_n(ρ)` (`0 ≤ ρ < 1`) lies in `(0, 1]`, and `λ = 1` is attained
by the all-ones eigenvector (for `n > 0`). -/
theorem normBiLine_spectrum {n : ℕ} (hn : 0 < n) {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) :
    (∀ (lam : ℝ) (v : Fin n → ℝ), v ≠ 0 → (normBiLine n ρ).mulVec v = lam • v →
      0 < lam ∧ lam ≤ 1) ∧
    (∃ v : Fin n → ℝ, v ≠ 0 ∧ (normBiLine n ρ).mulVec v = (1 : ℝ) • v) := by
  constructor
  · intro lam v hv heig
    have hDpos : 0 < ∑ i : Fin n, lineMass n ρ i * (v i) ^ 2 := by
      have hne : ∃ i : Fin n, v i ≠ 0 := by
        by_contra hall; push Not at hall; exact hv (funext hall)
      obtain ⟨i0, hi0⟩ := hne
      exact Finset.sum_pos' (fun i _ => mul_nonneg (le_of_lt (lineMass_pos hρ0 i).2) (sq_nonneg _))
        ⟨i0, Finset.mem_univ _, mul_pos (lineMass_pos hρ0 i0).2 (sq_pos_of_ne_zero hi0)⟩
    have hTpos : 0 < v ⬝ᵥ (expLineKernel n ρ).mulVec v := by
      have hpd := expLineKernel_posDef_quad hρ0 hρ1 v
      rcases lt_or_eq_of_le hpd.1 with hlt | heq
      · exact hlt
      · exact absurd (hpd.2 heq.symm) hv
    have hquad_eq : lam * ∑ i : Fin n, lineMass n ρ i * (v i) ^ 2 =
        v ⬝ᵥ (expLineKernel n ρ).mulVec v := by
      have h1 : ∀ i : Fin n, lineMass n ρ i * ((normBiLine n ρ).mulVec v i) =
          ((expLineKernel n ρ).mulVec v) i := by
        intro i
        unfold Matrix.mulVec dotProduct normBiLine
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        have hpos := ne_of_gt (lineMass_pos hρ0 i).2
        field_simp [hpos]
      calc lam * ∑ i : Fin n, lineMass n ρ i * (v i) ^ 2
          = ∑ i : Fin n, v i * (lineMass n ρ i * (lam * v i)) := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl (fun i _ => by ring)
        _ = ∑ i : Fin n, v i * (lineMass n ρ i * ((normBiLine n ρ).mulVec v i)) := by
            refine Finset.sum_congr rfl (fun i _ => ?_)
            have hi := congr_fun heig i
            simp only [Pi.smul_apply, smul_eq_mul] at hi
            rw [hi]
        _ = ∑ i : Fin n, v i * ((expLineKernel n ρ).mulVec v i) :=
            Finset.sum_congr rfl (fun i _ => by rw [h1 i])
        _ = v ⬝ᵥ (expLineKernel n ρ).mulVec v := rfl
    have hlam_pos : 0 < lam := by nlinarith
    have hwc := normBiLine_weighted_contraction hρ0 v
    have hsq_eq : ∑ i : Fin n, lineMass n ρ i * (((normBiLine n ρ).mulVec v) i) ^ 2 =
        lam ^ 2 * ∑ i : Fin n, lineMass n ρ i * (v i) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      have hi := congr_fun heig i
      simp only [Pi.smul_apply, smul_eq_mul] at hi
      rw [hi]; ring
    rw [hsq_eq] at hwc
    have hlam_sq : lam ^ 2 ≤ 1 := by nlinarith
    exact ⟨hlam_pos, by nlinarith⟩
  · refine ⟨fun _ => 1, ?_, ?_⟩
    · intro h
      have := congr_fun h ⟨0, hn⟩
      norm_num at this
    · funext i
      simpa using (normBiLine_bibo_exact hn hρ0).2.1 i

/-- Exact 1D endpoint-to-endpoint minimum influence `m_n(ρ) = (1 - ρ) ρ^{n-1} / (1 - ρ^n)`. -/
noncomputable def lineMinEntry (n : ℕ) (ρ : ℝ) : ℝ :=
  (1 - ρ) * ρ ^ (n - 1) / (1 - ρ ^ n)

/-- **Exact Minimum Influence Entry of `normBiLine` (`normBiLine_min_entry`):**
For `0 < n` and `0 < ρ < 1`, every entry of `A_n(ρ)` is at least `m_n(ρ)`, attained identically
at opposite endpoints `(0, n - 1)`. -/
theorem normBiLine_min_entry {n : ℕ} (hn : 0 < n) {ρ : ℝ} (hρ0 : 0 < ρ) (hρ1 : ρ < 1) :
    (∀ i j : Fin n, lineMinEntry n ρ ≤ normBiLine n ρ i j) ∧
    normBiLine n ρ ⟨0, hn⟩ ⟨n - 1, by omega⟩ = lineMinEntry n ρ := by
  have h1m : 0 < 1 - ρ := by linarith
  have h1mn : 0 < 1 - ρ ^ n := sub_pos.mpr (pow_lt_one₀ (le_of_lt hρ0) hρ1 (Nat.ne_of_gt hn))
  have hZ0 : lineMass n ρ ⟨0, hn⟩ = (1 - ρ ^ n) / (1 - ρ) := by
    have hc := lineMass_closed n ρ ⟨0, hn⟩
    simp only [zero_add, pow_one, Nat.sub_zero] at hc
    rw [eq_div_iff (ne_of_gt h1m), mul_comm]
    linarith
  constructor
  · intro i j
    unfold lineMinEntry normBiLine expLineKernel
    rw [div_le_div_iff₀ h1mn (lineMass_pos (le_of_lt hρ0) i).2]
    have hZeq : (1 - ρ) * lineMass n ρ i = 1 + ρ - ρ ^ (i.val + 1) - ρ ^ (n - i.val) :=
      lineMass_closed n ρ i
    have hgoal : (1 - ρ) * ρ ^ (n - 1) * lineMass n ρ i =
        ρ ^ (n - 1) * (1 + ρ - ρ ^ (i.val + 1) - ρ ^ (n - i.val)) := by
      calc (1 - ρ) * ρ ^ (n - 1) * lineMass n ρ i
          = ρ ^ (n - 1) * ((1 - ρ) * lineMass n ρ i) := by ring
        _ = _ := by rw [hZeq]
    rw [hgoal]
    have hbound_side : ∀ a : ℕ, a < n →
        ρ ^ (n - 1) * (1 + ρ - ρ ^ (a + 1) - ρ ^ (n - a)) ≤ ρ ^ (n - 1 - a) * (1 - ρ ^ n) := by
      intro a ha
      have hfactor : ρ ^ (n - 1 - a) * (1 - ρ ^ n) -
          ρ ^ (n - 1) * (1 + ρ - ρ ^ (a + 1) - ρ ^ (n - a)) =
          ρ ^ (n - 1 - a) * ((1 - ρ ^ a) * (1 - ρ ^ (a + 1))) := by
        have hp1 : ρ ^ (n - 1) = ρ ^ (n - 1 - a) * ρ ^ a := by
          rw [← pow_add, Nat.sub_add_cancel (by omega)]
        have hp2 : ρ ^ a * ρ ^ (n - a) = ρ ^ n := by
          rw [← pow_add, Nat.add_sub_cancel' (by omega)]
        have hp3 : ρ ^ a * ρ = ρ ^ (a + 1) := by rw [pow_succ]
        rw [hp1]
        calc ρ ^ (n - 1 - a) * (1 - ρ ^ n) -
              ρ ^ (n - 1 - a) * ρ ^ a * (1 + ρ - ρ ^ (a + 1) - ρ ^ (n - a))
            = ρ ^ (n - 1 - a) * (1 - ρ ^ n - ρ ^ a - ρ ^ a * ρ + ρ ^ a * ρ ^ (a + 1) + ρ ^ a * ρ ^ (n - a)) := by ring
          _ = ρ ^ (n - 1 - a) * (1 - ρ ^ n - ρ ^ a - ρ ^ (a + 1) + ρ ^ a * ρ ^ (a + 1) + ρ ^ n) := by
              rw [hp2, hp3]
          _ = ρ ^ (n - 1 - a) * ((1 - ρ ^ a) * (1 - ρ ^ (a + 1))) := by ring
      have hnn : 0 ≤ ρ ^ (n - 1 - a) * ((1 - ρ ^ a) * (1 - ρ ^ (a + 1))) := by
        have h1 : ρ ^ a ≤ 1 := pow_le_one₀ (le_of_lt hρ0) (le_of_lt hρ1)
        have h2 : ρ ^ (a + 1) ≤ 1 := pow_le_one₀ (le_of_lt hρ0) (le_of_lt hρ1)
        exact mul_nonneg (pow_nonneg (le_of_lt hρ0) _) (mul_nonneg (by linarith) (by linarith))
      linarith
    by_cases hle : i.val ≤ j.val
    · have hd : natDist i.val j.val ≤ n - 1 - i.val := by
        unfold natDist; have := j.isLt; omega
      have hpow : ρ ^ (n - 1 - i.val) ≤ ρ ^ natDist i.val j.val :=
        pow_le_pow_of_le_one (le_of_lt hρ0) (le_of_lt hρ1) hd
      exact (hbound_side i.val i.isLt).trans (mul_le_mul_of_nonneg_right hpow (le_of_lt h1mn))
    · let a := n - 1 - i.val
      have ha : a < n := by omega
      have hsym : 1 + ρ - ρ ^ (i.val + 1) - ρ ^ (n - i.val) =
          1 + ρ - ρ ^ (a + 1) - ρ ^ (n - a) := by
        have h1 : a + 1 = n - i.val := by omega
        have h2 : n - a = i.val + 1 := by omega
        rw [h1, h2]; ring
      rw [hsym]
      have hd : natDist i.val j.val ≤ n - 1 - a := by
        unfold natDist; omega
      have hpow : ρ ^ (n - 1 - a) ≤ ρ ^ natDist i.val j.val :=
        pow_le_pow_of_le_one (le_of_lt hρ0) (le_of_lt hρ1) hd
      exact (hbound_side a ha).trans (mul_le_mul_of_nonneg_right hpow (le_of_lt h1mn))
  · unfold lineMinEntry normBiLine expLineKernel
    rw [hZ0]
    have hd : natDist 0 (n - 1) = n - 1 := by unfold natDist; omega
    dsimp only
    rw [hd]
    field_simp [ne_of_gt h1m, ne_of_gt h1mn]

/-- Separable 2D normalized bidirectional exponential scan `A_H(ρ_y) ⊗ A_W(ρ_x)`. -/
noncomputable def axial2D (H W : ℕ) (ρy ρx : ℝ) : Matrix (Grid H W) (Grid H W) ℝ :=
  Matrix.kronecker (normBiLine H ρy) (normBiLine W ρx)

@[simp] theorem axial2D_apply (H W : ℕ) (ρy ρx : ℝ) (p q : Grid H W) :
    axial2D H W ρy ρx p q = normBiLine H ρy p.1 q.1 * normBiLine W ρx p.2 q.2 := rfl

/-- Exact 2D Kronecker inverse `A_H(ρ_y)⁻¹ ⊗ A_W(ρ_x)⁻¹`. -/
noncomputable def axial2DInv (H W : ℕ) (ρy ρx : ℝ) : Matrix (Grid H W) (Grid H W) ℝ :=
  Matrix.kronecker (normBiLineInv H ρy) (normBiLineInv W ρx)

/-- **Row-Then-Column Composition Equals Kronecker Product (`axial2D_kronecker`):** -/
theorem axial2D_kronecker {H W : ℕ} (ρy ρx : ℝ) (X : Rect H W) (p : Grid H W) :
    (normBiLine H ρy * X * (normBiLine W ρx).transpose) p.1 p.2 =
      ((axial2D H W ρy ρx).mulVec (fun q => X q.1 q.2)) p := by
  unfold Matrix.mulVec dotProduct
  rw [Matrix.mul_apply]
  simp_rw [Matrix.mul_apply, Matrix.transpose_apply, axial2D_apply, Fintype.sum_prod_type]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun u _ => ?_)
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl (fun v _ => by ring)

/-- **Strictly Positive Global 2D Receptive Field (`axial2D_global_positive`):** -/
theorem axial2D_global_positive {H W : ℕ} {ρy ρx : ℝ}
    (hρy : 0 < ρy) (hρx : 0 < ρx) (p q : Grid H W) :
    0 < axial2D H W ρy ρx p q := by
  rw [axial2D_apply]
  have hy : 0 < normBiLine H ρy p.1 q.1 :=
    div_pos (pow_pos hρy _) (lineMass_pos (le_of_lt hρy) p.1).2
  have hx : 0 < normBiLine W ρx p.2 q.2 :=
    div_pos (pow_pos hρx _) (lineMass_pos (le_of_lt hρx) p.2).2
  exact mul_pos hy hx

/-- **Exact 2D Inverse Identity (`axial2D_inverse_exact`):** -/
theorem axial2D_inverse_exact {H W : ℕ} {ρy ρx : ℝ}
    (hy0 : 0 ≤ ρy) (hy1 : ρy < 1) (hx0 : 0 ≤ ρx) (hx1 : ρx < 1) :
    axial2DInv H W ρy ρx * axial2D H W ρy ρx = 1 ∧
    axial2D H W ρy ρx * axial2DInv H W ρy ρx = 1 := by
  have hy := normBiLine_inverse_exact (n := H) hy0 hy1
  have hx := normBiLine_inverse_exact (n := W) hx0 hx1
  unfold axial2D axial2DInv Matrix.kronecker
  constructor
  · rw [← Matrix.mul_kronecker_mul, hy.1, hx.1, Matrix.one_kronecker_one]
  · rw [← Matrix.mul_kronecker_mul, hy.2, hx.2, Matrix.one_kronecker_one]

/-- **Full Spatial Rank `H * W = P` of 2D Axial Scan (`axial2D_full_rank`):** -/
theorem axial2D_full_rank {H W : ℕ} {ρy ρx : ℝ}
    (hy0 : 0 ≤ ρy) (hy1 : ρy < 1) (hx0 : 0 ≤ ρx) (hx1 : ρx < 1) :
    (axial2D H W ρy ρx).rank = H * W := by
  have hinv := (axial2D_inverse_exact (H := H) (W := W) hy0 hy1 hx0 hx1).1
  apply le_antisymm
  · calc (axial2D H W ρy ρx).rank
        ≤ Fintype.card (Grid H W) := Matrix.rank_le_card_width _
      _ = H * W := by simp [Fintype.card_prod, Fintype.card_fin]
  · have h1 : H * W = (1 : Matrix (Grid H W) (Grid H W) ℝ).rank := by
      simp [Matrix.rank_one, Fintype.card_prod, Fintype.card_fin]
    rw [h1, ← hinv]
    exact Matrix.rank_mul_le_right _ _

/-- **Exact Unit BIBO Gain of 2D Axial Scan (`axial2D_bibo_exact`):**
For nonempty grids (`0 < H`, `0 < W`) and `ρy, ρx ≥ 0`, `axial2D H W ρy ρx` is row-stochastic with
exact unit `ℓ_∞` gain attained on the all-ones grid vector. -/
theorem axial2D_bibo_exact {H W : ℕ} (hH : 0 < H) (hW : 0 < W) {ρy ρx : ℝ}
    (hy0 : 0 ≤ ρy) (hx0 : 0 ≤ ρx) :
    (∀ p q, 0 ≤ axial2D H W ρy ρx p q) ∧
    (∀ p, ∑ q : Grid H W, axial2D H W ρy ρx p q = 1) ∧
    (∀ (x : Grid H W → ℝ) (M : ℝ), (∀ q, |x q| ≤ M) →
      ∀ p, |((axial2D H W ρy ρx).mulVec x) p| ≤ M) ∧
    (∀ p, ((axial2D H W ρy ρx).mulVec (fun _ => 1)) p = 1) ∧
    (∃ p : Grid H W, ((axial2D H W ρy ρx).mulVec (fun _ => 1)) p = 1) := by
  have hy := normBiLine_stochastic (n := H) hy0
  have hx := normBiLine_stochastic (n := W) hx0
  have hnn : ∀ p q, 0 ≤ axial2D H W ρy ρx p q := fun p q =>
    mul_nonneg (hy.1 p.1 q.1) (hx.1 p.2 q.2)
  have hrow : ∀ p, ∑ q : Grid H W, axial2D H W ρy ρx p q = 1 := by
    intro p
    simp_rw [axial2D_apply, Fintype.sum_prod_type]
    calc ∑ u : Fin H, ∑ v : Fin W, normBiLine H ρy p.1 u * normBiLine W ρx p.2 v
        = ∑ u : Fin H, normBiLine H ρy p.1 u * ∑ v : Fin W, normBiLine W ρx p.2 v :=
          Finset.sum_congr rfl (fun u _ => (Finset.mul_sum _ _ _).symm)
      _ = ∑ u : Fin H, normBiLine H ρy p.1 u * 1 :=
          Finset.sum_congr rfl (fun u _ => by rw [hx.2 p.2])
      _ = 1 := by simp [hy.2 p.1]
  have hones : ∀ p, ((axial2D H W ρy ρx).mulVec (fun _ => 1)) p = 1 := by
    intro p; change ∑ q : Grid H W, axial2D H W ρy ρx p q * 1 = 1; simp only [mul_one, hrow p]
  refine ⟨hnn, hrow, ?_, hones, ⟨(⟨0, hH⟩, ⟨0, hW⟩), hones (⟨0, hH⟩, ⟨0, hW⟩)⟩⟩
  intro x M hM p
  calc |((axial2D H W ρy ρx).mulVec x) p|
      = |∑ q : Grid H W, axial2D H W ρy ρx p q * x q| := by simp [Matrix.mulVec, dotProduct]
    _ ≤ ∑ q : Grid H W, |axial2D H W ρy ρx p q * x q| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ q : Grid H W, axial2D H W ρy ρx p q * |x q| :=
        Finset.sum_congr rfl (fun q _ => by rw [abs_mul, abs_of_nonneg (hnn p q)])
    _ ≤ ∑ q : Grid H W, axial2D H W ρy ρx p q * M :=
        Finset.sum_le_sum (fun q _ => mul_le_mul_of_nonneg_left (hM q) (hnn p q))
    _ = (∑ q : Grid H W, axial2D H W ρy ρx p q) * M := (Finset.sum_mul _ _ _).symm
    _ = M := by rw [hrow p, one_mul]

/-- **Exact Minimum Influence Entry of 2D Axial Scan (`axial2D_min_entry`):** -/
theorem axial2D_min_entry {H W : ℕ} (hH : 0 < H) (hW : 0 < W)
    {ρy ρx : ℝ} (hy0 : 0 < ρy) (hy1 : ρy < 1) (hx0 : 0 < ρx) (hx1 : ρx < 1) :
    (∀ p q : Grid H W, lineMinEntry H ρy * lineMinEntry W ρx ≤ axial2D H W ρy ρx p q) ∧
    axial2D H W ρy ρx (⟨0, hH⟩, ⟨0, hW⟩) (⟨H - 1, by omega⟩, ⟨W - 1, by omega⟩) =
      lineMinEntry H ρy * lineMinEntry W ρx := by
  have hy := normBiLine_min_entry hH hy0 hy1
  have hx := normBiLine_min_entry hW hx0 hx1
  have hmy : 0 ≤ lineMinEntry H ρy := by
    unfold lineMinEntry
    exact div_nonneg (mul_nonneg (by linarith) (pow_nonneg (le_of_lt hy0) _))
      (le_of_lt (sub_pos.mpr (pow_lt_one₀ (le_of_lt hy0) hy1 (Nat.ne_of_gt hH))))
  have hmx : 0 ≤ lineMinEntry W ρx := by
    unfold lineMinEntry
    exact div_nonneg (mul_nonneg (by linarith) (pow_nonneg (le_of_lt hx0) _))
      (le_of_lt (sub_pos.mpr (pow_lt_one₀ (le_of_lt hx0) hx1 (Nat.ne_of_gt hW))))
  constructor
  · intro p q
    rw [axial2D_apply]
    exact mul_le_mul (hy.1 p.1 q.1) (hx.1 p.2 q.2) hmx (hmy.trans (hy.1 p.1 q.1))
  · rw [axial2D_apply, hy.2, hx.2]

/-- **Rank-vs-Uniform-Mass Impossibility (`stochastic_min_entry_optimal`):**
For any row-stochastic `A ∈ ℝ^{P × P}` (`P > 0`), its minimum entry is at most `1 / P`; attaining
`1 / P` forces `A` to be the constant `1 / P` matrix of rank `1` (incompatible with full rank for
`P > 1`). -/
theorem stochastic_min_entry_optimal {P : ℕ} (hP : 0 < P) {A : Rect P P}
    (hA : rowStochastic A) :
    (∀ m : ℝ, (∀ i j, m ≤ A i j) → m ≤ 1 / (P : ℝ)) ∧
    ((∀ i j, 1 / (P : ℝ) ≤ A i j) → (∀ i j, A i j = 1 / (P : ℝ)) ∧ A.rank = 1) := by
  have hPpos : (0 : ℝ) < (P : ℝ) := Nat.cast_pos.mpr hP
  constructor
  · intro m hm
    let i0 : Fin P := ⟨0, hP⟩
    have hsum : (P : ℝ) * m ≤ 1 := by
      calc (P : ℝ) * m = ∑ _j : Fin P, m := by simp
        _ ≤ ∑ j : Fin P, A i0 j := Finset.sum_le_sum (fun j _ => hm i0 j)
        _ = 1 := hA.2 i0
    rwa [le_div_iff₀' hPpos]
  · intro hge
    have hall : ∀ i j, A i j = 1 / (P : ℝ) := by
      intro i
      have hdiff0 : ∑ j : Fin P, (A i j - 1 / (P : ℝ)) = 0 := by
        rw [Finset.sum_sub_distrib, hA.2 i, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          nsmul_eq_mul, mul_one_div_cancel (ne_of_gt hPpos), sub_self]
      intro j
      have hj := (Finset.sum_eq_zero_iff_of_nonneg (fun k _ => sub_nonneg.mpr (hge i k))).mp
        hdiff0 j (Finset.mem_univ j)
      linarith
    refine ⟨hall, ?_⟩
    have hfact : A = Matrix.of (fun (_ : Fin P) (_ : Fin 1) => (1 : ℝ)) *
        Matrix.of (fun (_ : Fin 1) (_ : Fin P) => 1 / (P : ℝ)) := by
      ext i j
      rw [Matrix.mul_apply, Fin.sum_univ_one]
      simp [hall i j]
    have hle1 : A.rank ≤ 1 := by
      rw [hfact]
      exact (Matrix.rank_mul_le_left _ _).trans (Matrix.rank_le_width _)
    have hge1 : 1 ≤ A.rank := by
      by_contra h0
      have hr0 : A.rank = 0 := by omega
      have hA0 : A = 0 := by
        rw [← finrank_range_toEuclideanLin_eq_rank] at hr0
        have hbot : LinearMap.range A.toEuclideanLin = ⊥ := Submodule.finrank_eq_zero.mp hr0
        ext i j
        let e : Vec P := (EuclideanSpace.equiv (Fin P) ℝ).symm (fun k => if k = j then 1 else 0)
        have hmem : A.toEuclideanLin e ∈ (⊥ : Submodule ℝ (Vec P)) := hbot ▸ LinearMap.mem_range_self _ e
        have hz : A.toEuclideanLin e = 0 := (Submodule.mem_bot ℝ).mp hmem
        have hi := congr_arg (fun v : Vec P => v.ofLp i) hz
        simp [Matrix.toEuclideanLin, Matrix.mulVec, dotProduct, e] at hi
        exact hi
      have h10 := congr_fun (congr_fun hA0 ⟨0, hP⟩) ⟨0, hP⟩
      rw [hall ⟨0, hP⟩ ⟨0, hP⟩] at h10
      simp only [Matrix.zero_apply] at h10
      have : (0 : ℝ) < 1 / (P : ℝ) := div_pos zero_lt_one hPpos
      linarith
    omega

/-- Helper: rank of a nonzero rank-1 outer product equals `1`. -/
private theorem rank_outer_eq_one {α β : Type*} [Fintype β]
    (M : Matrix α β ℝ) (u : α → ℝ) (v : β → ℝ) (a0 : α) (b0 : β)
    (hM : ∀ a b, M a b = u a * v b) (hu : u a0 ≠ 0) (hv : v b0 ≠ 0) :
    M.rank = 1 := by
  have hfact : M = Matrix.of (fun a (_ : Fin 1) => u a) * Matrix.of (fun (_ : Fin 1) b => v b) := by
    ext a b; rw [Matrix.mul_apply, Fin.sum_univ_one]; exact hM a b
  have hle : M.rank ≤ 1 := by
    rw [hfact]
    calc (Matrix.of (fun a (_ : Fin 1) => u a) * Matrix.of (fun (_ : Fin 1) b => v b)).rank
        ≤ (Matrix.of (fun a (_ : Fin 1) => u a)).rank := Matrix.rank_mul_le_left _ _
      _ ≤ Fintype.card (Fin 1) := Matrix.rank_le_card_width _
      _ = 1 := Fintype.card_fin 1
  have hne : M ≠ 0 := by
    intro h0
    have hval := congr_fun (congr_fun h0 a0) b0
    rw [hM a0 b0] at hval
    simp only [Matrix.zero_apply] at hval
    exact mul_ne_zero hu hv hval
  have hge : 1 ≤ M.rank := by
    by_contra hlt
    have hr0 : M.rank = 0 := by omega
    have hbot : LinearMap.range M.mulVecLin = ⊥ := Submodule.finrank_eq_zero.mp hr0
    apply hne
    ext a b
    classical
    let e : β → ℝ := fun k => if k = b then 1 else 0
    have hz : M.mulVecLin e = 0 := (Submodule.mem_bot ℝ).mp (hbot ▸ LinearMap.mem_range_self _ e)
    have ha := congr_fun hz a
    simpa [Matrix.mulVecLin_apply, Matrix.mulVec, dotProduct, e] using ha
  omega

/-- Helper: reindexing a matrix by equivalences preserves its rank. -/
private theorem rank_reindex_eq {α₁ α₂ β₁ β₂ : Type*}
    [Finite α₁] [Finite α₂] [Fintype β₁] [Fintype β₂]
    (e₁ : α₁ ≃ α₂) (e₂ : β₁ ≃ β₂) (M : Matrix α₁ β₁ ℝ) :
    (Matrix.reindex e₁ e₂ M).rank = M.rank := by
  classical
  have : Fintype α₁ := Fintype.ofFinite α₁
  have : Fintype α₂ := Fintype.ofFinite α₂
  let P : Matrix α₂ α₁ ℝ := Matrix.of (fun a₂ a₁ => if e₁ a₁ = a₂ then 1 else 0)
  let Pinv : Matrix α₁ α₂ ℝ := Matrix.of (fun a₁ a₂ => if e₁ a₁ = a₂ then 1 else 0)
  let Q : Matrix β₁ β₂ ℝ := Matrix.of (fun b₁ b₂ => if e₂ b₁ = b₂ then 1 else 0)
  let Qinv : Matrix β₂ β₁ ℝ := Matrix.of (fun b₂ b₁ => if e₂ b₁ = b₂ then 1 else 0)
  have h1 : Matrix.reindex e₁ e₂ M = P * M * Q := by
    ext a₂ b₂
    rw [Matrix.reindex_apply, Matrix.submatrix_apply, Matrix.mul_apply]
    rw [Finset.sum_eq_single (e₂.symm b₂)]
    · rw [Matrix.mul_apply, Finset.sum_eq_single (e₁.symm a₂)]
      · simp [P, Q]
      · intro a₁ _ ha; simp [P, show e₁ a₁ ≠ a₂ from fun h => ha (by rw [← h, e₁.symm_apply_apply])]
      · intro h; exact absurd (Finset.mem_univ _) h
    · intro b₁ _ hb; simp [Q, show e₂ b₁ ≠ b₂ from fun h => hb (by rw [← h, e₂.symm_apply_apply])]
    · intro h; exact absurd (Finset.mem_univ _) h
  have h2 : M = Pinv * (Matrix.reindex e₁ e₂ M) * Qinv := by
    ext a₁ b₁
    rw [Matrix.mul_apply, Finset.sum_eq_single (e₂ b₁)]
    · rw [Matrix.mul_apply, Finset.sum_eq_single (e₁ a₁)]
      · simp [Pinv, Qinv]
      · intro a₂ _ ha; simp [Pinv, Ne.symm ha]
      · intro h; exact absurd (Finset.mem_univ _) h
    · intro b₂ _ hb; simp [Qinv, Ne.symm hb]
    · intro h; exact absurd (Finset.mem_univ _) h
  apply le_antisymm
  · calc (Matrix.reindex e₁ e₂ M).rank
        = (P * M * Q).rank := by rw [h1]
      _ ≤ M.rank := (Matrix.rank_mul_le_left _ _).trans (Matrix.rank_mul_le_right _ _)
  · calc M.rank
        = (Pinv * Matrix.reindex e₁ e₂ M * Qinv).rank := by rw [← h2]
      _ ≤ (Matrix.reindex e₁ e₂ M).rank :=
          (Matrix.rank_mul_le_left _ _).trans (Matrix.rank_mul_le_right _ _)

/-- **1D Cross-Cut Off-Diagonal Submatrix Has Exact Rank 1 (`axis_cross_cut_rank_one`):**
For `0 < ρ < 1` and any cut `c < n - 1`, both off-diagonal blocks (`R_c × L_c` and `L_c × R_c`)
of `normBiLine n ρ` have rank exactly `1`. -/
theorem axis_cross_cut_rank_one {n : ℕ} {ρ : ℝ} (hρ0 : 0 < ρ) (c : Fin (n - 1)) :
    let L := {x : Fin n // x.val ≤ c.val}
    let R := {x : Fin n // c.val < x.val}
    ((normBiLine n ρ).submatrix (fun r : R => r.1) (fun l : L => l.1)).rank = 1 ∧
    ((normBiLine n ρ).submatrix (fun l : L => l.1) (fun r : R => r.1)).rank = 1 := by
  dsimp only
  set L := {x : Fin n // x.val ≤ c.val}
  set R := {x : Fin n // c.val < x.val}
  have hc_lt : c.val < n := by omega
  have hc1_lt : c.val + 1 < n := by omega
  let l0 : L := ⟨⟨c.val, hc_lt⟩, le_rfl⟩
  let r0 : R := ⟨⟨c.val + 1, hc1_lt⟩, Nat.lt_succ_self _⟩
  constructor
  · refine rank_outer_eq_one _
      (fun r : R => ρ ^ r.1.val / lineMass n ρ r.1)
      (fun l : L => (ρ ^ l.1.val)⁻¹) r0 l0 ?_ ?_ ?_
    · intro r l
      rw [Matrix.submatrix_apply]
      unfold normBiLine expLineKernel
      have hd : natDist r.1.val l.1.val = r.1.val - l.1.val := by
        unfold natDist; have := r.2; have := l.2; omega
      have hpow : ρ ^ r.1.val = ρ ^ (r.1.val - l.1.val) * ρ ^ l.1.val := by
        rw [← pow_add, Nat.sub_add_cancel (by have := r.2; have := l.2; omega)]
      rw [hd]
      have hpl : ρ ^ l.1.val ≠ 0 := ne_of_gt (pow_pos hρ0 _)
      have hZ : lineMass n ρ r.1 ≠ 0 := ne_of_gt (lineMass_pos (le_of_lt hρ0) r.1).2
      rw [hpow]
      field_simp [hpl, hZ]
    · exact ne_of_gt (div_pos (pow_pos hρ0 _) (lineMass_pos (le_of_lt hρ0) r0.1).2)
    · exact inv_ne_zero (ne_of_gt (pow_pos hρ0 _))
  · refine rank_outer_eq_one _
      (fun l : L => (ρ ^ l.1.val)⁻¹ / lineMass n ρ l.1)
      (fun r : R => ρ ^ r.1.val) l0 r0 ?_ ?_ ?_
    · intro l r
      rw [Matrix.submatrix_apply]
      unfold normBiLine expLineKernel
      have hd : natDist l.1.val r.1.val = r.1.val - l.1.val := by
        unfold natDist; have := r.2; have := l.2; omega
      have hpow : ρ ^ r.1.val = ρ ^ (r.1.val - l.1.val) * ρ ^ l.1.val := by
        rw [← pow_add, Nat.sub_add_cancel (by have := r.2; have := l.2; omega)]
      rw [hd]
      have hpl : ρ ^ l.1.val ≠ 0 := ne_of_gt (pow_pos hρ0 _)
      have hZ : lineMass n ρ l.1 ≠ 0 := ne_of_gt (lineMass_pos (le_of_lt hρ0) l.1).2
      rw [hpow]
      field_simp [hpl, hZ]
    · exact ne_of_gt (div_pos (inv_pos.mpr (pow_pos hρ0 _)) (lineMass_pos (le_of_lt hρ0) l0.1).2)
    · exact ne_of_gt (pow_pos hρ0 _)

/-- Helper: rank of a Kronecker-factored cross-cut block `(A_full ⊗ (u vᵀ))` equals `rank(A_full)`. -/
private theorem kronecker_outer_rank {m : ℕ} {α β : Type*} [Finite α] [Fintype β]
    (A : Rect m m) (hA_rank : A.rank = m)
    (u : α → ℝ) (v : β → ℝ) (a0 : α) (b0 : β) (hu : u a0 ≠ 0) (hv : v b0 ≠ 0) :
    (Matrix.of (fun (p : Fin m × α) (q : Fin m × β) => A p.1 q.1 * (u p.2 * v q.2))).rank = m := by
  classical
  have : Fintype α := Fintype.ofFinite α
  let M : Matrix (Fin m × α) (Fin m × β) ℝ :=
    Matrix.of (fun p q => A p.1 q.1 * (u p.2 * v q.2))
  have hfact : M =
      Matrix.of (fun (p : Fin m × α) (k : Fin m) => A p.1 k * u p.2) *
      Matrix.of (fun (k : Fin m) (q : Fin m × β) => if k = q.1 then v q.2 else 0) := by
    ext p q
    rw [Matrix.mul_apply, Finset.sum_eq_single q.1]
    · simp [M]; ring
    · intro k _ hkq; simp [hkq]
    · intro h; exact absurd (Finset.mem_univ _) h
  have hle : M.rank ≤ m := by
    rw [hfact]
    calc (Matrix.of (fun (p : Fin m × α) (k : Fin m) => A p.1 k * u p.2) *
          Matrix.of (fun (k : Fin m) (q : Fin m × β) => if k = q.1 then v q.2 else 0)).rank
        ≤ (Matrix.of (fun (p : Fin m × α) (k : Fin m) => A p.1 k * u p.2)).rank :=
          Matrix.rank_mul_le_left _ _
      _ ≤ Fintype.card (Fin m) := Matrix.rank_le_card_width _
      _ = m := Fintype.card_fin m
  let P_sel : Matrix (Fin m) (Fin m × α) ℝ :=
    Matrix.of (fun i p => if p = (i, a0) then (u a0)⁻¹ else 0)
  let Q_sel : Matrix (Fin m × β) (Fin m) ℝ :=
    Matrix.of (fun q j => if q = (j, b0) then (v b0)⁻¹ else 0)
  have hrec : P_sel * M * Q_sel = A := by
    ext i j
    rw [Matrix.mul_apply]
    rw [Finset.sum_eq_single (j, b0)]
    · rw [Matrix.mul_apply, Finset.sum_eq_single (i, a0)]
      · simp only [P_sel, Q_sel, M, Matrix.of_apply, ↓reduceIte]
        field_simp [hu, hv]
      · intro p _ hp; simp [P_sel, hp]
      · intro h; exact absurd (Finset.mem_univ _) h
    · intro q _ hq; simp [Q_sel, hq]
    · intro h; exact absurd (Finset.mem_univ _) h
  have hge : m ≤ M.rank := by
    calc m = A.rank := hA_rank.symm
      _ = (P_sel * M * Q_sel).rank := by rw [hrec]
      _ ≤ (P_sel * M).rank := Matrix.rank_mul_le_left (P_sel * M) Q_sel
      _ ≤ M.rank := Matrix.rank_mul_le_right P_sel M
  exact le_antisymm hle hge

/-- **Exact Vertical Cut-Rank `H` of 2D Axial Scan (`axial_vertical_cut_rank`):** -/
theorem axial_vertical_cut_rank {H W : ℕ} {ρy ρx : ℝ}
    (hy0 : 0 ≤ ρy) (hy1 : ρy < 1) (hx0 : 0 < ρx) (c : Fin (W - 1)) :
    let inL : Grid H W → Bool := fun p => decide (p.2.val ≤ c.val)
    ((axial2D H W ρy ρx).submatrix
      (fun r : {p : Grid H W // inL p = false} => r.1)
      (fun l : {p : Grid H W // inL p = true} => l.1)).rank = H ∧
    ((axial2D H W ρy ρx).submatrix
      (fun l : {p : Grid H W // inL p = true} => l.1)
      (fun r : {p : Grid H W // inL p = false} => r.1)).rank = H := by
  dsimp only
  set inL : Grid H W → Bool := fun p => decide (p.2.val ≤ c.val)
  let Lx := {x : Fin W // x.val ≤ c.val}
  let Rx := {x : Fin W // c.val < x.val}
  have hc_lt : c.val < W := by omega
  have hc1_lt : c.val + 1 < W := by omega
  let l0 : Lx := ⟨⟨c.val, hc_lt⟩, le_rfl⟩
  let r0 : Rx := ⟨⟨c.val + 1, hc1_lt⟩, Nat.lt_succ_self _⟩
  let eR : {p : Grid H W // inL p = false} ≃ Fin H × Rx :=
    { toFun := fun p => (p.1.1, ⟨p.1.2, by have := p.2; simp only [inL, decide_eq_false_iff_not] at this; omega⟩)
      invFun := fun q => ⟨(q.1, q.2.1), by simp only [inL, decide_eq_false_iff_not]; have := q.2.2; omega⟩
      left_inv := fun p => by ext <;> rfl
      right_inv := fun q => by ext <;> rfl }
  let eL : {p : Grid H W // inL p = true} ≃ Fin H × Lx :=
    { toFun := fun p => (p.1.1, ⟨p.1.2, by have := p.2; simp only [inL, decide_eq_true_eq] at this; exact this⟩)
      invFun := fun q => ⟨(q.1, q.2.1), by simp only [inL, decide_eq_true_eq]; exact q.2.2⟩
      left_inv := fun p => by ext <;> rfl
      right_inv := fun q => by ext <;> rfl }
  have hHrank := normBiLine_full_rank (n := H) hy0 hy1
  constructor
  · rw [← rank_reindex_eq eR eL]
    have heq : Matrix.reindex eR eL ((axial2D H W ρy ρx).submatrix
        (fun r : {p : Grid H W // inL p = false} => r.1)
        (fun l : {p : Grid H W // inL p = true} => l.1)) =
        Matrix.of (fun (p : Fin H × Rx) (q : Fin H × Lx) =>
          normBiLine H ρy p.1 q.1 * ((ρx ^ p.2.1.val / lineMass W ρx p.2.1) * (ρx ^ q.2.1.val)⁻¹)) := by
      ext p q
      simp only [Matrix.reindex_apply, Matrix.submatrix_apply, Matrix.of_apply, axial2D_apply,
        eR, eL, Equiv.coe_fn_symm_mk]
      congr 1
      unfold normBiLine expLineKernel
      have hd : natDist p.2.1.val q.2.1.val = p.2.1.val - q.2.1.val := by
        unfold natDist; have := p.2.2; have := q.2.2; omega
      have hpow : ρx ^ p.2.1.val = ρx ^ (p.2.1.val - q.2.1.val) * ρx ^ q.2.1.val := by
        rw [← pow_add, Nat.sub_add_cancel (by have := p.2.2; have := q.2.2; omega)]
      rw [hd, hpow]
      have hpl := ne_of_gt (pow_pos hx0 q.2.1.val)
      have hZ := ne_of_gt (lineMass_pos (le_of_lt hx0) p.2.1).2
      field_simp [hpl, hZ]
    rw [heq]
    exact kronecker_outer_rank (normBiLine H ρy) hHrank
      (fun r : Rx => ρx ^ r.1.val / lineMass W ρx r.1)
      (fun l : Lx => (ρx ^ l.1.val)⁻¹) r0 l0
      (ne_of_gt (div_pos (pow_pos hx0 _) (lineMass_pos (le_of_lt hx0) r0.1).2))
      (inv_ne_zero (ne_of_gt (pow_pos hx0 _)))
  · rw [← rank_reindex_eq eL eR]
    have heq : Matrix.reindex eL eR ((axial2D H W ρy ρx).submatrix
        (fun l : {p : Grid H W // inL p = true} => l.1)
        (fun r : {p : Grid H W // inL p = false} => r.1)) =
        Matrix.of (fun (p : Fin H × Lx) (q : Fin H × Rx) =>
          normBiLine H ρy p.1 q.1 * (((ρx ^ p.2.1.val)⁻¹ / lineMass W ρx p.2.1) * ρx ^ q.2.1.val)) := by
      ext p q
      simp only [Matrix.reindex_apply, Matrix.submatrix_apply, Matrix.of_apply, axial2D_apply,
        eR, eL, Equiv.coe_fn_symm_mk]
      congr 1
      unfold normBiLine expLineKernel
      have hd : natDist p.2.1.val q.2.1.val = q.2.1.val - p.2.1.val := by
        unfold natDist; have := p.2.2; have := q.2.2; omega
      have hpow : ρx ^ q.2.1.val = ρx ^ (q.2.1.val - p.2.1.val) * ρx ^ p.2.1.val := by
        rw [← pow_add, Nat.sub_add_cancel (by have := p.2.2; have := q.2.2; omega)]
      rw [hd, hpow]
      have hpl := ne_of_gt (pow_pos hx0 p.2.1.val)
      have hZ := ne_of_gt (lineMass_pos (le_of_lt hx0) p.2.1).2
      field_simp [hpl, hZ]
    rw [heq]
    exact kronecker_outer_rank (normBiLine H ρy) hHrank
      (fun l : Lx => (ρx ^ l.1.val)⁻¹ / lineMass W ρx l.1)
      (fun r : Rx => ρx ^ r.1.val) l0 r0
      (ne_of_gt (div_pos (inv_pos.mpr (pow_pos hx0 _)) (lineMass_pos (le_of_lt hx0) l0.1).2))
      (ne_of_gt (pow_pos hx0 _))

/-- **Exact Horizontal Cut-Rank `W` of 2D Axial Scan (`axial_horizontal_cut_rank`):** -/
theorem axial_horizontal_cut_rank {H W : ℕ} {ρy ρx : ℝ}
    (hy0 : 0 < ρy) (hx0 : 0 ≤ ρx) (hx1 : ρx < 1) (r : Fin (H - 1)) :
    let inU : Grid H W → Bool := fun p => decide (p.1.val ≤ r.val)
    ((axial2D H W ρy ρx).submatrix
      (fun d : {p : Grid H W // inU p = false} => d.1)
      (fun u : {p : Grid H W // inU p = true} => u.1)).rank = W ∧
    ((axial2D H W ρy ρx).submatrix
      (fun u : {p : Grid H W // inU p = true} => u.1)
      (fun d : {p : Grid H W // inU p = false} => d.1)).rank = W := by
  dsimp only
  set inU : Grid H W → Bool := fun p => decide (p.1.val ≤ r.val)
  let Uy := {y : Fin H // y.val ≤ r.val}
  let Dy := {y : Fin H // r.val < y.val}
  have hr_lt : r.val < H := by omega
  have hr1_lt : r.val + 1 < H := by omega
  let u0 : Uy := ⟨⟨r.val, hr_lt⟩, le_rfl⟩
  let d0 : Dy := ⟨⟨r.val + 1, hr1_lt⟩, Nat.lt_succ_self _⟩
  let eD : {p : Grid H W // inU p = false} ≃ Fin W × Dy :=
    { toFun := fun p => (p.1.2, ⟨p.1.1, by have := p.2; simp only [inU, decide_eq_false_iff_not] at this; omega⟩)
      invFun := fun q => ⟨(q.2.1, q.1), by simp only [inU, decide_eq_false_iff_not]; have := q.2.2; omega⟩
      left_inv := fun p => by ext <;> rfl
      right_inv := fun q => by ext <;> rfl }
  let eU : {p : Grid H W // inU p = true} ≃ Fin W × Uy :=
    { toFun := fun p => (p.1.2, ⟨p.1.1, by have := p.2; simp only [inU, decide_eq_true_eq] at this; exact this⟩)
      invFun := fun q => ⟨(q.2.1, q.1), by simp only [inU, decide_eq_true_eq]; exact q.2.2⟩
      left_inv := fun p => by ext <;> rfl
      right_inv := fun q => by ext <;> rfl }
  have hWrank := normBiLine_full_rank (n := W) hx0 hx1
  constructor
  · rw [← rank_reindex_eq eD eU]
    have heq : Matrix.reindex eD eU ((axial2D H W ρy ρx).submatrix
        (fun d : {p : Grid H W // inU p = false} => d.1)
        (fun u : {p : Grid H W // inU p = true} => u.1)) =
        Matrix.of (fun (p : Fin W × Dy) (q : Fin W × Uy) =>
          normBiLine W ρx p.1 q.1 * ((ρy ^ p.2.1.val / lineMass H ρy p.2.1) * (ρy ^ q.2.1.val)⁻¹)) := by
      ext p q
      simp only [Matrix.reindex_apply, Matrix.submatrix_apply, Matrix.of_apply, axial2D_apply,
        eD, eU, Equiv.coe_fn_symm_mk]
      rw [mul_comm]
      congr 1
      unfold normBiLine expLineKernel
      have hd : natDist p.2.1.val q.2.1.val = p.2.1.val - q.2.1.val := by
        unfold natDist; have := p.2.2; have := q.2.2; omega
      have hpow : ρy ^ p.2.1.val = ρy ^ (p.2.1.val - q.2.1.val) * ρy ^ q.2.1.val := by
        rw [← pow_add, Nat.sub_add_cancel (by have := p.2.2; have := q.2.2; omega)]
      rw [hd, hpow]
      have hpl := ne_of_gt (pow_pos hy0 q.2.1.val)
      have hZ := ne_of_gt (lineMass_pos (le_of_lt hy0) p.2.1).2
      field_simp [hpl, hZ]
    rw [heq]
    exact kronecker_outer_rank (normBiLine W ρx) hWrank
      (fun d : Dy => ρy ^ d.1.val / lineMass H ρy d.1)
      (fun u : Uy => (ρy ^ u.1.val)⁻¹) d0 u0
      (ne_of_gt (div_pos (pow_pos hy0 _) (lineMass_pos (le_of_lt hy0) d0.1).2))
      (inv_ne_zero (ne_of_gt (pow_pos hy0 _)))
  · rw [← rank_reindex_eq eU eD]
    have heq : Matrix.reindex eU eD ((axial2D H W ρy ρx).submatrix
        (fun u : {p : Grid H W // inU p = true} => u.1)
        (fun d : {p : Grid H W // inU p = false} => d.1)) =
        Matrix.of (fun (p : Fin W × Uy) (q : Fin W × Dy) =>
          normBiLine W ρx p.1 q.1 * (((ρy ^ p.2.1.val)⁻¹ / lineMass H ρy p.2.1) * ρy ^ q.2.1.val)) := by
      ext p q
      simp only [Matrix.reindex_apply, Matrix.submatrix_apply, Matrix.of_apply, axial2D_apply,
        eD, eU, Equiv.coe_fn_symm_mk]
      rw [mul_comm]
      congr 1
      unfold normBiLine expLineKernel
      have hd : natDist p.2.1.val q.2.1.val = q.2.1.val - p.2.1.val := by
        unfold natDist; have := p.2.2; have := q.2.2; omega
      have hpow : ρy ^ q.2.1.val = ρy ^ (q.2.1.val - p.2.1.val) * ρy ^ p.2.1.val := by
        rw [← pow_add, Nat.sub_add_cancel (by have := p.2.2; have := q.2.2; omega)]
      rw [hd, hpow]
      have hpl := ne_of_gt (pow_pos hy0 p.2.1.val)
      have hZ := ne_of_gt (lineMass_pos (le_of_lt hy0) p.2.1).2
      field_simp [hpl, hZ]
    rw [heq]
    exact kronecker_outer_rank (normBiLine W ρx) hWrank
      (fun u : Uy => (ρy ^ u.1.val)⁻¹ / lineMass H ρy u.1)
      (fun d : Dy => ρy ^ d.1.val) u0 d0
      (ne_of_gt (div_pos (inv_pos.mpr (pow_pos hy0 _)) (lineMass_pos (le_of_lt hy0) u0.1).2))
      (ne_of_gt (pow_pos hy0 _))

/-- **Multi-Round Interactive Nearest-Neighbor Linear Grid Protocol (`LinearGridProtocol`):**
An arbitrary sequential DAG of `steps` directed scalar linear messages transmitted across
4-neighbor edges `(src t → dst t)` (`gridL1 = 1`) on `Grid H W`. Each message `t` is a linear
combination of the sender's local input `x (src t)` and strictly earlier messages `s < t` whose
destination was `src t`. Each site `v` computes its final output as a linear combination of `x v`
and messages received at `v`. -/
structure LinearGridProtocol (H W : ℕ) where
  /-- Total number of sequential nearest-neighbor messages sent by the protocol. -/
  steps : ℕ
  /-- Source grid site for each message step `t`. -/
  src : Fin steps → Grid H W
  /-- Destination grid site for each message step `t`. -/
  dst : Fin steps → Grid H W
  nn : ∀ t : Fin steps, gridL1 (src t) (dst t) = 1
  /-- Linear coefficient on the sender's local input `x (src t)` in message `t`. -/
  inputCoeff : Fin steps → ℝ
  /-- Linear coefficients on previously received messages `s < t` at `src t` in message `t`. -/
  msgCoeff : Fin steps → Fin steps → ℝ
  causal_local : ∀ t s : Fin steps, msgCoeff t s ≠ 0 → s.val < t.val ∧ dst s = src t
  /-- Linear coefficient on local input `x v` in site `v`'s final output. -/
  outInputCoeff : Grid H W → ℝ
  /-- Linear coefficients on messages received at `v` in site `v`'s final output. -/
  outMsgCoeff : Grid H W → Fin steps → ℝ
  out_local : ∀ (v : Grid H W) (s : Fin steps), outMsgCoeff v s ≠ 0 → dst s = v

/-- Fuel-bounded recursive evaluator of protocol messages (structurally recursive and computable). -/
def LinearGridProtocol.evalMsgFuel {H W : ℕ} (P : LinearGridProtocol H W) (x : Grid H W → ℝ) :
    ℕ → Fin P.steps → ℝ
  | 0, _ => 0
  | fuel + 1, t =>
    P.inputCoeff t * x (P.src t) +
      ∑ s : Fin P.steps, P.msgCoeff t s * P.evalMsgFuel x fuel s

/-- Evaluate the scalar transcript message transmitted at step `t`. -/
def LinearGridProtocol.evalMsg {H W : ℕ} (P : LinearGridProtocol H W) (x : Grid H W → ℝ)
    (t : Fin P.steps) : ℝ :=
  P.evalMsgFuel x P.steps t

private theorem LinearGridProtocol.evalMsgFuel_stable {H W : ℕ} (P : LinearGridProtocol H W)
    (x : Grid H W → ℝ) :
    ∀ (fuel₁ fuel₂ : ℕ) (t : Fin P.steps), t.val < fuel₁ → t.val < fuel₂ →
      P.evalMsgFuel x fuel₁ t = P.evalMsgFuel x fuel₂ t := by
  intro fuel₁
  induction fuel₁ with
  | zero => intro _ _ h; omega
  | succ f₁ ih =>
    intro fuel₂ t ht1 ht2
    cases fuel₂ with
    | zero => omega
    | succ f₂ =>
      simp only [LinearGridProtocol.evalMsgFuel]
      congr 1
      refine Finset.sum_congr rfl (fun s _ => ?_)
      by_cases hc : P.msgCoeff t s = 0
      · simp [hc]
      · have hs := (P.causal_local t s hc).1
        rw [ih f₂ s (by omega) (by omega)]

theorem LinearGridProtocol.evalMsg_eq {H W : ℕ} (P : LinearGridProtocol H W)
    (x : Grid H W → ℝ) (t : Fin P.steps) :
    P.evalMsg x t =
      P.inputCoeff t * x (P.src t) +
        ∑ s : Fin P.steps, P.msgCoeff t s * P.evalMsg x s := by
  unfold LinearGridProtocol.evalMsg
  rw [P.evalMsgFuel_stable x P.steps (t.val + 1) t t.isLt (Nat.lt_succ_self _)]
  simp only [LinearGridProtocol.evalMsgFuel]
  congr 1
  refine Finset.sum_congr rfl (fun s _ => ?_)
  by_cases hc : P.msgCoeff t s = 0
  · simp [hc]
  · have hs := (P.causal_local t s hc).1
    rw [P.evalMsgFuel_stable x t.val P.steps s hs s.isLt]

/-- Final output vector produced by `LinearGridProtocol P` on input `x`. -/
def LinearGridProtocol.evalOut {H W : ℕ} (P : LinearGridProtocol H W)
    (x : Grid H W → ℝ) (v : Grid H W) : ℝ :=
  P.outInputCoeff v * x v + ∑ s : Fin P.steps, P.outMsgCoeff v s * P.evalMsg x s

/-- Predicate stating that protocol `P` computes linear operator `M` identically on all inputs. -/
def LinearGridProtocol.computes {H W : ℕ} (P : LinearGridProtocol H W)
    (M : Matrix (Grid H W) (Grid H W) ℝ) : Prop :=
  ∀ (x : Grid H W → ℝ) (v : Grid H W), P.evalOut x v = (M.mulVec x) v

/-- Linearity of `evalMsg` in `x`. -/
theorem LinearGridProtocol.evalMsg_linear {H W : ℕ} (P : LinearGridProtocol H W) :
    ∀ t : Fin P.steps, ∃ w : Grid H W → ℝ, ∀ x : Grid H W → ℝ,
      P.evalMsg x t = ∑ u : Grid H W, w u * x u := by
  intro t
  suffices ∀ k (hk : k < P.steps), ∃ w : Grid H W → ℝ, ∀ x,
      P.evalMsg x ⟨k, hk⟩ = ∑ u : Grid H W, w u * x u from this t.val t.isLt
  intro k
  induction k using Nat.strong_induction_on with
  | h k ih =>
    intro hk
    let t0 : Fin P.steps := ⟨k, hk⟩
    have hprev : ∀ s : Fin P.steps, ∃ w : Grid H W → ℝ, ∀ x,
        P.msgCoeff t0 s * P.evalMsg x s = ∑ u : Grid H W, w u * x u := by
      intro s
      by_cases hs : s.val < k
      · obtain ⟨ws, hws⟩ := ih s.val hs s.isLt
        refine ⟨fun u => P.msgCoeff t0 s * ws u, fun x => ?_⟩
        rw [hws x, Finset.mul_sum]
        exact Finset.sum_congr rfl (fun u _ => by ring)
      · have hc0 : P.msgCoeff t0 s = 0 := by
          by_contra hc; exact hs (P.causal_local t0 s hc).1
        exact ⟨fun _ => 0, fun _ => by simp [hc0]⟩
    choose wprev hwprev using hprev
    refine ⟨fun u => (if u = P.src t0 then P.inputCoeff t0 else 0) + ∑ s : Fin P.steps, wprev s u,
      fun x => ?_⟩
    rw [P.evalMsg_eq x t0]
    simp_rw [add_mul, Finset.sum_add_distrib]
    congr 1
    · simp
    · simp_rw [hwprev, Finset.sum_mul]
      exact Finset.sum_comm

/-- **Transcript Cut-Rank Lower Bound (`linear_protocol_cut_rank_lower`):**
For ANY interactive nearest-neighbor `LinearGridProtocol P` computing `M` and ANY bipartition
`(A, B)` of `Grid H W` (`inA : Grid H W → Bool`), the cross-cut block `M|_{B × A}` factors through
the messages sent directly from `A` to `B`, so its rank is bounded by the number of `A → B`
crossing steps! -/
theorem linear_protocol_cut_rank_lower {H W : ℕ} (P : LinearGridProtocol H W)
    (M : Matrix (Grid H W) (Grid H W) ℝ) (hcomp : P.computes M) (inA : Grid H W → Bool) :
    (M.submatrix
      (fun b : {p : Grid H W // inA p = false} => b.1)
      (fun a : {p : Grid H W // inA p = true} => a.1)).rank ≤
    (Finset.univ.filter (fun t : Fin P.steps => inA (P.src t) = true ∧ inA (P.dst t) = false)).card := by
  let Cross := {t : Fin P.steps // inA (P.src t) = true ∧ inA (P.dst t) = false}
  have hB_factor : ∀ t : Fin P.steps, inA (P.src t) = false →
      ∃ c : Cross → ℝ, ∀ x : Grid H W → ℝ, (∀ u, inA u = false → x u = 0) →
        P.evalMsg x t = ∑ r : Cross, c r * P.evalMsg x r.1 := by
    intro t
    suffices ∀ k (hk : k < P.steps), inA (P.src ⟨k, hk⟩) = false →
        ∃ c : Cross → ℝ, ∀ x : Grid H W → ℝ, (∀ u, inA u = false → x u = 0) →
          P.evalMsg x ⟨k, hk⟩ = ∑ r : Cross, c r * P.evalMsg x r.1 from
      this t.val t.isLt
    intro k
    induction k using Nat.strong_induction_on with
    | h k ih =>
      intro hk hsrcB
      let t0 : Fin P.steps := ⟨k, hk⟩
      have hterm : ∀ s : Fin P.steps,
          ∃ cs : Cross → ℝ, ∀ x : Grid H W → ℝ, (∀ u, inA u = false → x u = 0) →
            P.msgCoeff t0 s * P.evalMsg x s = ∑ r : Cross, cs r * P.evalMsg x r.1 := by
        intro s
        by_cases hcz : P.msgCoeff t0 s = 0
        · exact ⟨fun _ => 0, fun _ _ => by simp [hcz]⟩
        · have hcl := P.causal_local t0 s hcz
          have hdstB : inA (P.dst s) = false := by rw [hcl.2]; exact hsrcB
          cases hsA : inA (P.src s)
          · obtain ⟨cs, hcs⟩ := ih s.val hcl.1 s.isLt hsA
            refine ⟨fun r => P.msgCoeff t0 s * cs r, fun x hx => ?_⟩
            rw [hcs x hx, Finset.mul_sum]
            exact Finset.sum_congr rfl (fun r _ => by ring)
          · let r0 : Cross := ⟨s, hsA, hdstB⟩
            refine ⟨fun r => if r = r0 then P.msgCoeff t0 s else 0, fun x _ => ?_⟩
            rw [Finset.sum_eq_single r0]
            · simp [r0]
            · intro r _ hne; simp [hne]
            · intro h; exact absurd (Finset.mem_univ _) h
      choose cs hcs using hterm
      refine ⟨fun r => ∑ s : Fin P.steps, cs s r, fun x hx => ?_⟩
      rw [P.evalMsg_eq x t0, hx (P.src t0) hsrcB, mul_zero, zero_add]
      simp_rw [hcs _ x hx, Finset.sum_mul]
      exact Finset.sum_comm
  have hout_factor : ∀ b : {p : Grid H W // inA p = false},
      ∃ d : Cross → ℝ, ∀ x : Grid H W → ℝ, (∀ u, inA u = false → x u = 0) →
        P.evalOut x b.1 = ∑ r : Cross, d r * P.evalMsg x r.1 := by
    intro b
    have hterm : ∀ s : Fin P.steps,
        ∃ ds : Cross → ℝ, ∀ x : Grid H W → ℝ, (∀ u, inA u = false → x u = 0) →
          P.outMsgCoeff b.1 s * P.evalMsg x s = ∑ r : Cross, ds r * P.evalMsg x r.1 := by
      intro s
      by_cases hcz : P.outMsgCoeff b.1 s = 0
      · exact ⟨fun _ => 0, fun _ _ => by simp [hcz]⟩
      · have hdstB : inA (P.dst s) = false := by rw [P.out_local b.1 s hcz]; exact b.2
        cases hsA : inA (P.src s)
        · obtain ⟨cs, hcs⟩ := hB_factor s hsA
          refine ⟨fun r => P.outMsgCoeff b.1 s * cs r, fun x hx => ?_⟩
          rw [hcs x hx, Finset.mul_sum]
          exact Finset.sum_congr rfl (fun r _ => by ring)
        · let r0 : Cross := ⟨s, hsA, hdstB⟩
          refine ⟨fun r => if r = r0 then P.outMsgCoeff b.1 s else 0, fun x _ => ?_⟩
          rw [Finset.sum_eq_single r0]
          · simp [r0]
          · intro r _ hne; simp [hne]
          · intro h; exact absurd (Finset.mem_univ _) h
    choose ds hds using hterm
    refine ⟨fun r => ∑ s : Fin P.steps, ds s r, fun x hx => ?_⟩
    unfold LinearGridProtocol.evalOut
    rw [hx b.1 b.2, mul_zero, zero_add]
    simp_rw [hds _ x hx, Finset.sum_mul]
    exact Finset.sum_comm
  choose D_mat hD using hout_factor
  choose W_msg hWmsg using P.evalMsg_linear
  let D : Matrix {p : Grid H W // inA p = false} Cross ℝ := fun b r => D_mat b r
  let E : Matrix Cross {p : Grid H W // inA p = true} ℝ := fun r a => W_msg r.1 a.1
  have hsub_eq : M.submatrix
      (fun b : {p : Grid H W // inA p = false} => b.1)
      (fun a : {p : Grid H W // inA p = true} => a.1) = D * E := by
    ext b a
    let ea : Grid H W → ℝ := fun u => if u = a.1 then 1 else 0
    have hea_zero : ∀ u, inA u = false → ea u = 0 := by
      intro u hu
      have hne : u ≠ a.1 := fun h => by rw [h, a.2] at hu; exact Bool.noConfusion hu
      simp [ea, hne]
    have hM_val : (M.mulVec ea) b.1 = M b.1 a.1 := by
      simp [Matrix.mulVec, dotProduct, ea]
    have hmsg_val : ∀ r : Cross, P.evalMsg ea r.1 = E r a := by
      intro r
      rw [hWmsg r.1 ea]
      simp [ea, E]
    rw [Matrix.submatrix_apply, ← hM_val, ← hcomp ea b.1, hD b ea hea_zero, Matrix.mul_apply]
    exact Finset.sum_congr rfl (fun r _ => by rw [hmsg_val r])
  rw [hsub_eq]
  calc (D * E).rank
      ≤ D.rank := Matrix.rank_mul_le_left D E
    _ ≤ Fintype.card Cross := Matrix.rank_le_card_width D
    _ = (Finset.univ.filter (fun t : Fin P.steps => inA (P.src t) = true ∧ inA (P.dst t) = false)).card := by
        rw [Fintype.card_subtype]

/-- **FLAGSHIP THEOREM — Exact Nearest-Neighbor Linear Communication Optimality (`axial_linear_communication_optimal`):**
For `H, W > 0` and `0 < ρy, ρx < 1`:
1. (**Universal Lower Bound**) EVERY multi-round interactive nearest-neighbor `LinearGridProtocol`
   computing `axial2D H W ρy ρx` must transmit at least `2 H (W - 1) + 2 W (H - 1)` scalar messages!
2. (**Exact Constructive Attainment**) There EXISTS an explicit 4-pass `LinearGridProtocol`
   computing `axial2D H W ρy ρx` identically in **exact** `2 H (W - 1) + 2 W (H - 1)` transmissions! -/
theorem axial_linear_communication_optimal {H W : ℕ} (hH : 0 < H) (hW : 0 < W)
    {ρy ρx : ℝ} (hy0 : 0 < ρy) (hy1 : ρy < 1) (hx0 : 0 < ρx) (hx1 : ρx < 1) :
    (∀ P : LinearGridProtocol H W, P.computes (axial2D H W ρy ρx) →
      axialDirectedEdges H W ≤ P.steps) ∧
    (∃ P : LinearGridProtocol H W,
      P.steps = axialDirectedEdges H W ∧ P.computes (axial2D H W ρy ρx)) := by
  constructor
  · intro P hcomp
    let S_vLR : Fin (W - 1) → Finset (Fin P.steps) := fun c =>
      Finset.univ.filter (fun t => decide ((P.src t).2.val ≤ c.val) = true ∧
        decide ((P.dst t).2.val ≤ c.val) = false)
    let S_vRL : Fin (W - 1) → Finset (Fin P.steps) := fun c =>
      Finset.univ.filter (fun t => decide ((P.src t).2.val ≤ c.val) = false ∧
        decide ((P.dst t).2.val ≤ c.val) = true)
    let S_hUD : Fin (H - 1) → Finset (Fin P.steps) := fun r =>
      Finset.univ.filter (fun t => decide ((P.src t).1.val ≤ r.val) = true ∧
        decide ((P.dst t).1.val ≤ r.val) = false)
    let S_hDU : Fin (H - 1) → Finset (Fin P.steps) := fun r =>
      Finset.univ.filter (fun t => decide ((P.src t).1.val ≤ r.val) = false ∧
        decide ((P.dst t).1.val ≤ r.val) = true)
    have hcard_vLR : ∀ c : Fin (W - 1), H ≤ (S_vLR c).card := by
      intro c
      have hcut := linear_protocol_cut_rank_lower P (axial2D H W ρy ρx) hcomp
        (fun p => decide (p.2.val ≤ c.val))
      have hr := (axial_vertical_cut_rank (H := H) (le_of_lt hy0) hy1 hx0 c).1
      rw [hr] at hcut
      exact hcut
    have hcard_vRL : ∀ c : Fin (W - 1), H ≤ (S_vRL c).card := by
      intro c
      have hcut := linear_protocol_cut_rank_lower P (axial2D H W ρy ρx) hcomp
        (fun p => !(decide (p.2.val ≤ c.val)))
      have hr := (axial_vertical_cut_rank (H := H) (le_of_lt hy0) hy1 hx0 c).2
      have hfilt : Finset.univ.filter (fun t : Fin P.steps =>
            (!decide ((P.src t).2.val ≤ c.val)) = true ∧ (!decide ((P.dst t).2.val ≤ c.val)) = false) =
          S_vRL c := by
        ext t; simp [S_vRL]
      rw [hfilt] at hcut
      have hsame_rank : ((axial2D H W ρy ρx).submatrix
          (fun b : {p : Grid H W // (!decide (p.2.val ≤ c.val)) = false} => b.1)
          (fun a : {p : Grid H W // (!decide (p.2.val ≤ c.val)) = true} => a.1)).rank = H := by
        let e1 : {p : Grid H W // (!decide (p.2.val ≤ c.val)) = false} ≃
            {p : Grid H W // decide (p.2.val ≤ c.val) = true} :=
          Equiv.subtypeEquivRight (fun _ => by simp)
        let e2 : {p : Grid H W // (!decide (p.2.val ≤ c.val)) = true} ≃
            {p : Grid H W // decide (p.2.val ≤ c.val) = false} :=
          Equiv.subtypeEquivRight (fun _ => by simp)
        have hm : Matrix.reindex e1 e2 ((axial2D H W ρy ρx).submatrix
            (fun b : {p : Grid H W // (!decide (p.2.val ≤ c.val)) = false} => b.1)
            (fun a : {p : Grid H W // (!decide (p.2.val ≤ c.val)) = true} => a.1)) =
            (axial2D H W ρy ρx).submatrix
              (fun l : {p : Grid H W // decide (p.2.val ≤ c.val) = true} => l.1)
              (fun r : {p : Grid H W // decide (p.2.val ≤ c.val) = false} => r.1) := by
          ext l r; rfl
        rw [← rank_reindex_eq e1 e2, hm, hr]
      rw [hsame_rank] at hcut
      exact hcut
    have hcard_hUD : ∀ r : Fin (H - 1), W ≤ (S_hUD r).card := by
      intro r
      have hcut := linear_protocol_cut_rank_lower P (axial2D H W ρy ρx) hcomp
        (fun p => decide (p.1.val ≤ r.val))
      have hr := (axial_horizontal_cut_rank (W := W) hy0 (le_of_lt hx0) hx1 r).1
      rw [hr] at hcut
      exact hcut
    have hcard_hDU : ∀ r : Fin (H - 1), W ≤ (S_hDU r).card := by
      intro r
      have hcut := linear_protocol_cut_rank_lower P (axial2D H W ρy ρx) hcomp
        (fun p => !(decide (p.1.val ≤ r.val)))
      have hr := (axial_horizontal_cut_rank (W := W) hy0 (le_of_lt hx0) hx1 r).2
      have hfilt : Finset.univ.filter (fun t : Fin P.steps =>
            (!decide ((P.src t).1.val ≤ r.val)) = true ∧ (!decide ((P.dst t).1.val ≤ r.val)) = false) =
          S_hDU r := by
        ext t; simp [S_hDU]
      rw [hfilt] at hcut
      have hsame_rank : ((axial2D H W ρy ρx).submatrix
          (fun b : {p : Grid H W // (!decide (p.1.val ≤ r.val)) = false} => b.1)
          (fun a : {p : Grid H W // (!decide (p.1.val ≤ r.val)) = true} => a.1)).rank = W := by
        let e1 : {p : Grid H W // (!decide (p.1.val ≤ r.val)) = false} ≃
            {p : Grid H W // decide (p.1.val ≤ r.val) = true} :=
          Equiv.subtypeEquivRight (fun _ => by simp)
        let e2 : {p : Grid H W // (!decide (p.1.val ≤ r.val)) = true} ≃
            {p : Grid H W // decide (p.1.val ≤ r.val) = false} :=
          Equiv.subtypeEquivRight (fun _ => by simp)
        have hm : Matrix.reindex e1 e2 ((axial2D H W ρy ρx).submatrix
            (fun b : {p : Grid H W // (!decide (p.1.val ≤ r.val)) = false} => b.1)
            (fun a : {p : Grid H W // (!decide (p.1.val ≤ r.val)) = true} => a.1)) =
            (axial2D H W ρy ρx).submatrix
              (fun u : {p : Grid H W // decide (p.1.val ≤ r.val) = true} => u.1)
              (fun d : {p : Grid H W // decide (p.1.val ≤ r.val) = false} => d.1) := by
          ext u d; rfl
        rw [← rank_reindex_eq e1 e2, hm, hr]
      rw [hsame_rank] at hcut
      exact hcut
    -- Every nearest-neighbor step crosses at most one directed cut!
    let cutOf : Fin P.steps → Option (Sum (Sum (Fin (W - 1)) (Fin (W - 1))) (Sum (Fin (H - 1)) (Fin (H - 1)))) :=
      fun t =>
        if h1 : (P.src t).2.val + 1 = (P.dst t).2.val then
          some (.inl (.inl ⟨(P.src t).2.val, by have := (P.dst t).2.isLt; omega⟩))
        else if h2 : (P.dst t).2.val + 1 = (P.src t).2.val then
          some (.inl (.inr ⟨(P.dst t).2.val, by have := (P.src t).2.isLt; omega⟩))
        else if h3 : (P.src t).1.val + 1 = (P.dst t).1.val then
          some (.inr (.inl ⟨(P.src t).1.val, by have := (P.dst t).1.isLt; omega⟩))
        else if h4 : (P.dst t).1.val + 1 = (P.src t).1.val then
          some (.inr (.inr ⟨(P.dst t).1.val, by have := (P.src t).1.isLt; omega⟩))
        else none
    have hmem_vLR : ∀ c t, t ∈ S_vLR c → cutOf t = some (.inl (.inl c)) := by
      intro c t ht
      simp only [S_vLR, Finset.mem_filter, Finset.mem_univ, true_and, decide_eq_true_eq,
        decide_eq_false_iff_not] at ht
      have hnn := P.nn t
      unfold gridL1 natDist at hnn
      have h1 : (P.src t).2.val + 1 = (P.dst t).2.val := by omega
      have hc : (P.src t).2.val = c.val := by omega
      simp only [cutOf, h1, ↓reduceDIte]
      congr 3; exact Fin.ext hc
    have hmem_vRL : ∀ c t, t ∈ S_vRL c → cutOf t = some (.inl (.inr c)) := by
      intro c t ht
      simp only [S_vRL, Finset.mem_filter, Finset.mem_univ, true_and, decide_eq_true_eq,
        decide_eq_false_iff_not] at ht
      have hnn := P.nn t
      unfold gridL1 natDist at hnn
      have h1 : ¬ ((P.src t).2.val + 1 = (P.dst t).2.val) := by omega
      have h2 : (P.dst t).2.val + 1 = (P.src t).2.val := by omega
      have hc : (P.dst t).2.val = c.val := by omega
      simp only [cutOf, h1, h2, ↓reduceDIte]
      congr 3; exact Fin.ext hc
    have hmem_hUD : ∀ r t, t ∈ S_hUD r → cutOf t = some (.inr (.inl r)) := by
      intro r t ht
      simp only [S_hUD, Finset.mem_filter, Finset.mem_univ, true_and, decide_eq_true_eq,
        decide_eq_false_iff_not] at ht
      have hnn := P.nn t
      unfold gridL1 natDist at hnn
      have h1 : ¬ ((P.src t).2.val + 1 = (P.dst t).2.val) := by omega
      have h2 : ¬ ((P.dst t).2.val + 1 = (P.src t).2.val) := by omega
      have h3 : (P.src t).1.val + 1 = (P.dst t).1.val := by omega
      have hr : (P.src t).1.val = r.val := by omega
      simp only [cutOf, h1, h2, h3, ↓reduceDIte]
      congr 3; exact Fin.ext hr
    have hmem_hDU : ∀ r t, t ∈ S_hDU r → cutOf t = some (.inr (.inr r)) := by
      intro r t ht
      simp only [S_hDU, Finset.mem_filter, Finset.mem_univ, true_and, decide_eq_true_eq,
        decide_eq_false_iff_not] at ht
      have hnn := P.nn t
      unfold gridL1 natDist at hnn
      have h1 : ¬ ((P.src t).2.val + 1 = (P.dst t).2.val) := by omega
      have h2 : ¬ ((P.dst t).2.val + 1 = (P.src t).2.val) := by omega
      have h3 : ¬ ((P.src t).1.val + 1 = (P.dst t).1.val) := by omega
      have h4 : (P.dst t).1.val + 1 = (P.src t).1.val := by omega
      have hr : (P.dst t).1.val = r.val := by omega
      simp only [cutOf, h1, h2, h3, h4, ↓reduceDIte]
      congr 3; exact Fin.ext hr
    let cutIdx := Sum (Sum (Fin (W - 1)) (Fin (W - 1))) (Sum (Fin (H - 1)) (Fin (H - 1)))
    let S_all : cutIdx → Finset (Fin P.steps)
      | .inl (.inl c) => S_vLR c
      | .inl (.inr c) => S_vRL c
      | .inr (.inl r) => S_hUD r
      | .inr (.inr r) => S_hDU r
    have hdisj : Set.PairwiseDisjoint (Finset.univ : Finset cutIdx) S_all := by
      intro k₁ _ k₂ _ hne
      dsimp only [Function.onFun]
      rw [Finset.disjoint_left]
      intro t ht1 ht2
      have hk1 : cutOf t = some k₁ := by
        rcases k₁ with (c | c) | (r | r)
        · exact hmem_vLR c t ht1
        · exact hmem_vRL c t ht1
        · exact hmem_hUD r t ht1
        · exact hmem_hDU r t ht1
      have hk2 : cutOf t = some k₂ := by
        rcases k₂ with (c | c) | (r | r)
        · exact hmem_vLR c t ht2
        · exact hmem_vRL c t ht2
        · exact hmem_hUD r t ht2
        · exact hmem_hDU r t ht2
      exact hne (Option.some.inj (hk1.symm.trans hk2))
    have hsum_le : ∑ k : cutIdx, (S_all k).card ≤ P.steps := by
      rw [← Finset.card_biUnion hdisj]
      calc (Finset.univ.biUnion S_all).card
          ≤ (Finset.univ : Finset (Fin P.steps)).card := Finset.card_le_card (Finset.subset_univ _)
        _ = P.steps := by simp
    have hsum_ge : axialDirectedEdges H W ≤ ∑ k : cutIdx, (S_all k).card := by
      simp only [cutIdx, Fintype.sum_sum_type, S_all]
      have h1 : (W - 1) * H ≤ ∑ c : Fin (W - 1), (S_vLR c).card := by
        calc (W - 1) * H = ∑ _c : Fin (W - 1), H := by simp
          _ ≤ ∑ c : Fin (W - 1), (S_vLR c).card := Finset.sum_le_sum (fun c _ => hcard_vLR c)
      have h2 : (W - 1) * H ≤ ∑ c : Fin (W - 1), (S_vRL c).card := by
        calc (W - 1) * H = ∑ _c : Fin (W - 1), H := by simp
          _ ≤ ∑ c : Fin (W - 1), (S_vRL c).card := Finset.sum_le_sum (fun c _ => hcard_vRL c)
      have h3 : (H - 1) * W ≤ ∑ r : Fin (H - 1), (S_hUD r).card := by
        calc (H - 1) * W = ∑ _r : Fin (H - 1), W := by simp
          _ ≤ ∑ r : Fin (H - 1), (S_hUD r).card := Finset.sum_le_sum (fun r _ => hcard_hUD r)
      have h4 : (H - 1) * W ≤ ∑ r : Fin (H - 1), (S_hDU r).card := by
        calc (H - 1) * W = ∑ _r : Fin (H - 1), W := by simp
          _ ≤ ∑ r : Fin (H - 1), (S_hDU r).card := Finset.sum_le_sum (fun r _ => hcard_hDU r)
      unfold axialDirectedEdges
      have hcomm1 : 2 * H * (W - 1) = (W - 1) * H + (W - 1) * H := by ring
      have hcomm2 : 2 * W * (H - 1) = (H - 1) * W + (H - 1) * W := by ring
      omega
    exact hsum_ge.trans hsum_le
  · -- Constructive 4-pass attaining protocol in EXACTLY `2 H (W - 1) + 2 W (H - 1)` steps!
    let N1 := H * (W - 1)
    let N2 := 2 * H * (W - 1)
    let N3 := 2 * H * (W - 1) + W * (H - 1)
    let Ntot := axialDirectedEdges H W
    have hN2_eq : N2 = N1 + N1 := by dsimp only [N1, N2]; ring
    have hN3_eq : N3 = N2 + W * (H - 1) := rfl
    have hNtot_eq : Ntot = N3 + W * (H - 1) := by dsimp only [Ntot, axialDirectedEdges, N3]; ring
    let p1Idx (y : Fin H) (x : Fin (W - 1)) : Fin Ntot :=
      ⟨y.val * (W - 1) + x.val, by
        have hy := y.isLt; have hx := x.isLt
        have hmul : y.val * (W - 1) + x.val < N1 := by
          have : (y.val + 1) * (W - 1) ≤ H * (W - 1) := Nat.mul_le_mul_right _ hy
          rw [Nat.add_mul, one_mul] at this; dsimp only [N1]; omega
        omega⟩
    let p2Idx (y : Fin H) (k : Fin (W - 1)) : Fin Ntot :=
      ⟨N1 + y.val * (W - 1) + k.val, by
        have hy := y.isLt; have hk := k.isLt
        have hmul : y.val * (W - 1) + k.val < N1 := by
          have : (y.val + 1) * (W - 1) ≤ H * (W - 1) := Nat.mul_le_mul_right _ hy
          rw [Nat.add_mul, one_mul] at this; dsimp only [N1]; omega
        omega⟩
    let p3Idx (x : Fin W) (y : Fin (H - 1)) : Fin Ntot :=
      ⟨N2 + x.val * (H - 1) + y.val, by
        have hx := x.isLt; have hy := y.isLt
        have hmul : x.val * (H - 1) + y.val < W * (H - 1) := by
          have : (x.val + 1) * (H - 1) ≤ W * (H - 1) := Nat.mul_le_mul_right _ hx
          rw [Nat.add_mul, one_mul] at this; omega
        omega⟩
    let p4Idx (x : Fin W) (k : Fin (H - 1)) : Fin Ntot :=
      ⟨N3 + x.val * (H - 1) + k.val, by
        have hx := x.isLt; have hk := k.isLt
        have hmul : x.val * (H - 1) + k.val < W * (H - 1) := by
          have : (x.val + 1) * (H - 1) ≤ W * (H - 1) := Nat.mul_le_mul_right _ hx
          rw [Nat.add_mul, one_mul] at this; omega
        omega⟩
    let srcFn : Fin Ntot → Grid H W := fun t =>
      if h1 : t.val < N1 then
        have hWm : 0 < W - 1 := by
          by_contra h0; have : W - 1 = 0 := by omega
          simp [N1, this] at h1
        (⟨t.val / (W - 1), (Nat.div_lt_iff_lt_mul hWm).mpr h1⟩,
         ⟨t.val % (W - 1), by have := Nat.mod_lt t.val hWm; omega⟩)
      else if h2 : t.val < N2 then
        have hWm : 0 < W - 1 := by
          by_contra h0; have : W - 1 = 0 := by omega
          simp [N2, this] at h2
        let u := t.val - N1
        have hu : u < H * (W - 1) := by change u < N1; dsimp only [u]; omega
        (⟨u / (W - 1), (Nat.div_lt_iff_lt_mul hWm).mpr hu⟩,
         ⟨W - 1 - u % (W - 1), by have := Nat.mod_lt u hWm; omega⟩)
      else if h3 : t.val < N3 then
        have hHm : 0 < H - 1 := by
          by_contra h0; have : H - 1 = 0 := by omega
          simp [N2, N3, this] at h2 h3; omega
        let u := t.val - N2
        have hu : u < W * (H - 1) := by dsimp only [u]; omega
        (⟨u % (H - 1), by have := Nat.mod_lt u hHm; omega⟩,
         ⟨u / (H - 1), (Nat.div_lt_iff_lt_mul hHm).mpr hu⟩)
      else
        have hHm : 0 < H - 1 := by
          by_contra h0; have : H - 1 = 0 := by omega
          have ht := t.isLt; simp [Ntot, axialDirectedEdges, N3, this] at ht h3; omega
        let u := t.val - N3
        have hu : u < W * (H - 1) := by have ht := t.isLt; dsimp only [u]; omega
        (⟨H - 1 - u % (H - 1), by have := Nat.mod_lt u hHm; omega⟩,
         ⟨u / (H - 1), (Nat.div_lt_iff_lt_mul hHm).mpr hu⟩)
    let dstFn : Fin Ntot → Grid H W := fun t =>
      if h1 : t.val < N1 then
        have hWm : 0 < W - 1 := by
          by_contra h0; have : W - 1 = 0 := by omega
          simp [N1, this] at h1
        (⟨t.val / (W - 1), (Nat.div_lt_iff_lt_mul hWm).mpr h1⟩,
         ⟨t.val % (W - 1) + 1, by have := Nat.mod_lt t.val hWm; omega⟩)
      else if h2 : t.val < N2 then
        have hWm : 0 < W - 1 := by
          by_contra h0; have : W - 1 = 0 := by omega
          simp [N2, this] at h2
        let u := t.val - N1
        have hu : u < H * (W - 1) := by change u < N1; dsimp only [u]; omega
        (⟨u / (W - 1), (Nat.div_lt_iff_lt_mul hWm).mpr hu⟩,
         ⟨W - 2 - u % (W - 1), by have := Nat.mod_lt u hWm; omega⟩)
      else if h3 : t.val < N3 then
        have hHm : 0 < H - 1 := by
          by_contra h0; have : H - 1 = 0 := by omega
          simp [N2, N3, this] at h2 h3; omega
        let u := t.val - N2
        have hu : u < W * (H - 1) := by dsimp only [u]; omega
        (⟨u % (H - 1) + 1, by have := Nat.mod_lt u hHm; omega⟩,
         ⟨u / (H - 1), (Nat.div_lt_iff_lt_mul hHm).mpr hu⟩)
      else
        have hHm : 0 < H - 1 := by
          by_contra h0; have : H - 1 = 0 := by omega
          have ht := t.isLt; simp [Ntot, axialDirectedEdges, N3, this] at ht h3; omega
        let u := t.val - N3
        have hu : u < W * (H - 1) := by have ht := t.isLt; dsimp only [u]; omega
        (⟨H - 2 - u % (H - 1), by have := Nat.mod_lt u hHm; omega⟩,
         ⟨u / (H - 1), (Nat.div_lt_iff_lt_mul hHm).mpr hu⟩)
    -- Helper: at site (y, x), normalized row scan r_{y,x} uses x_{y,x} with weight 1/Z_x,
    -- incoming Pass 1 msg (if x > 0) with weight ρx/Z_x, and incoming Pass 2 msg (if x+1 < W) with weight ρx/Z_x.
    let rowMsgWeight (v : Grid H W) (s : Fin Ntot) : ℝ :=
      (if h : 0 < v.2.val then
         if s = p1Idx v.1 ⟨v.2.val - 1, by have := v.2.isLt; omega⟩ then ρx / lineMass W ρx v.2 else 0
       else 0) +
      (if h : v.2.val + 1 < W then
         if s = p2Idx v.1 ⟨W - 2 - v.2.val, by omega⟩ then ρx / lineMass W ρx v.2 else 0
       else 0)
    let inpCoeff : Fin Ntot → ℝ := fun t =>
      if t.val < N2 then 1 else 1 / lineMass W ρx (srcFn t).2
    let msgCoeffFn : Fin Ntot → Fin Ntot → ℝ := fun t s =>
      if h1 : t.val < N1 then
        if h0 : 0 < (srcFn t).2.val then
          if s = p1Idx (srcFn t).1 ⟨(srcFn t).2.val - 1, by have := (srcFn t).2.isLt; omega⟩ then ρx else 0
        else 0
      else if h2 : t.val < N2 then
        if h0 : (srcFn t).2.val + 1 < W then
          if s = p2Idx (srcFn t).1 ⟨W - 2 - (srcFn t).2.val, by omega⟩ then ρx else 0
        else 0
      else if h3 : t.val < N3 then
        rowMsgWeight (srcFn t) s +
        (if h0 : 0 < (srcFn t).1.val then
           if s = p3Idx (srcFn t).2 ⟨(srcFn t).1.val - 1, by have := (srcFn t).1.isLt; omega⟩ then ρy else 0
         else 0)
      else
        rowMsgWeight (srcFn t) s +
        (if h0 : (srcFn t).1.val + 1 < H then
           if s = p4Idx (srcFn t).2 ⟨H - 2 - (srcFn t).1.val, by omega⟩ then ρy else 0
         else 0)
    let outInp : Grid H W → ℝ := fun v => (1 / lineMass W ρx v.2) / lineMass H ρy v.1
    let outMsg : Grid H W → Fin Ntot → ℝ := fun v s =>
      (rowMsgWeight v s +
       (if h0 : 0 < v.1.val then
          if s = p3Idx v.2 ⟨v.1.val - 1, by have := v.1.isLt; omega⟩ then ρy else 0
        else 0) +
       (if h0 : v.1.val + 1 < H then
          if s = p4Idx v.2 ⟨H - 2 - v.1.val, by omega⟩ then ρy else 0
        else 0)) / lineMass H ρy v.1
    -- Helper identities for srcFn / dstFn on p1Idx, p2Idx, p3Idx, p4Idx:
    have hp1_src : ∀ y x, srcFn (p1Idx y x) = (y, ⟨x.val, by have := x.isLt; omega⟩) := by
      intro y x
      have hWm : 0 < W - 1 := by have := x.isLt; omega
      have hlt : (p1Idx y x).val < N1 := by
        dsimp only [p1Idx, N1]
        have hy := y.isLt; have hx := x.isLt
        have : (y.val + 1) * (W - 1) ≤ H * (W - 1) := Nat.mul_le_mul_right _ hy
        rw [Nat.add_mul, one_mul] at this; omega
      simp only [srcFn, hlt, ↓reduceDIte, p1Idx]
      ext
      · dsimp only
        rw [mul_comm y.val, Nat.mul_add_div hWm, Nat.div_eq_of_lt x.isLt, add_zero]
      · dsimp only
        rw [mul_comm y.val, Nat.mul_add_mod, Nat.mod_eq_of_lt x.isLt]
    have hp1_dst : ∀ y x, dstFn (p1Idx y x) = (y, ⟨x.val + 1, by have := x.isLt; omega⟩) := by
      intro y x
      have hWm : 0 < W - 1 := by have := x.isLt; omega
      have hlt : (p1Idx y x).val < N1 := by
        dsimp only [p1Idx, N1]
        have hy := y.isLt; have hx := x.isLt
        have : (y.val + 1) * (W - 1) ≤ H * (W - 1) := Nat.mul_le_mul_right _ hy
        rw [Nat.add_mul, one_mul] at this; omega
      simp only [dstFn, hlt, ↓reduceDIte, p1Idx]
      ext
      · dsimp only
        rw [mul_comm y.val, Nat.mul_add_div hWm, Nat.div_eq_of_lt x.isLt, add_zero]
      · dsimp only
        rw [mul_comm y.val, Nat.mul_add_mod, Nat.mod_eq_of_lt x.isLt]
    have hp2_src : ∀ y k, srcFn (p2Idx y k) = (y, ⟨W - 1 - k.val, by have := k.isLt; omega⟩) := by
      intro y k
      have hWm : 0 < W - 1 := by have := k.isLt; omega
      have hge1 : ¬ ((p2Idx y k).val < N1) := by dsimp only [p2Idx]; omega
      have hlt2 : (p2Idx y k).val < N2 := by
        dsimp only [p2Idx]
        have hy := y.isLt; have hk := k.isLt
        have : (y.val + 1) * (W - 1) ≤ N1 := Nat.mul_le_mul_right _ hy
        rw [Nat.add_mul, one_mul] at this; omega
      simp only [srcFn, hge1, hlt2, ↓reduceDIte, p2Idx]
      have hsub : N1 + y.val * (W - 1) + k.val - N1 = y.val * (W - 1) + k.val := by omega
      have hdiv : (N1 + y.val * (W - 1) + k.val - N1) / (W - 1) = y.val := by
        rw [hsub, mul_comm y.val, Nat.mul_add_div hWm, Nat.div_eq_of_lt k.isLt, add_zero]
      have hmod : (N1 + y.val * (W - 1) + k.val - N1) % (W - 1) = k.val := by
        rw [hsub, mul_comm y.val, Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
      ext
      · exact hdiv
      · exact congr_arg (fun z => W - 1 - z) hmod
    have hp2_dst : ∀ y k, dstFn (p2Idx y k) = (y, ⟨W - 2 - k.val, by have := k.isLt; omega⟩) := by
      intro y k
      have hWm : 0 < W - 1 := by have := k.isLt; omega
      have hge1 : ¬ ((p2Idx y k).val < N1) := by dsimp only [p2Idx]; omega
      have hlt2 : (p2Idx y k).val < N2 := by
        dsimp only [p2Idx]
        have hy := y.isLt; have hk := k.isLt
        have : (y.val + 1) * (W - 1) ≤ N1 := Nat.mul_le_mul_right _ hy
        rw [Nat.add_mul, one_mul] at this; omega
      simp only [dstFn, hge1, hlt2, ↓reduceDIte, p2Idx]
      have hsub : N1 + y.val * (W - 1) + k.val - N1 = y.val * (W - 1) + k.val := by omega
      have hdiv : (N1 + y.val * (W - 1) + k.val - N1) / (W - 1) = y.val := by
        rw [hsub, mul_comm y.val, Nat.mul_add_div hWm, Nat.div_eq_of_lt k.isLt, add_zero]
      have hmod : (N1 + y.val * (W - 1) + k.val - N1) % (W - 1) = k.val := by
        rw [hsub, mul_comm y.val, Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
      ext
      · exact hdiv
      · exact congr_arg (fun z => W - 2 - z) hmod
    have hp3_src : ∀ x y, srcFn (p3Idx x y) = (⟨y.val, by have := y.isLt; omega⟩, x) := by
      intro x y
      have hHm : 0 < H - 1 := by have := y.isLt; omega
      have hge1 : ¬ ((p3Idx x y).val < N1) := by dsimp only [p3Idx]; omega
      have hge2 : ¬ ((p3Idx x y).val < N2) := by dsimp only [p3Idx]; omega
      have hlt3 : (p3Idx x y).val < N3 := by
        dsimp only [p3Idx]
        have hx := x.isLt; have hy := y.isLt
        have : (x.val + 1) * (H - 1) ≤ W * (H - 1) := Nat.mul_le_mul_right _ hx
        rw [Nat.add_mul, one_mul] at this; omega
      simp only [srcFn, hge1, hge2, hlt3, ↓reduceDIte, p3Idx]
      have hsub : N2 + x.val * (H - 1) + y.val - N2 = x.val * (H - 1) + y.val := by omega
      ext
      · dsimp only; rw [hsub, mul_comm x.val, Nat.mul_add_mod, Nat.mod_eq_of_lt y.isLt]
      · dsimp only; rw [hsub, mul_comm x.val, Nat.mul_add_div hHm, Nat.div_eq_of_lt y.isLt, add_zero]
    have hp3_dst : ∀ x y, dstFn (p3Idx x y) = (⟨y.val + 1, by have := y.isLt; omega⟩, x) := by
      intro x y
      have hHm : 0 < H - 1 := by have := y.isLt; omega
      have hge1 : ¬ ((p3Idx x y).val < N1) := by dsimp only [p3Idx]; omega
      have hge2 : ¬ ((p3Idx x y).val < N2) := by dsimp only [p3Idx]; omega
      have hlt3 : (p3Idx x y).val < N3 := by
        dsimp only [p3Idx]
        have hx := x.isLt; have hy := y.isLt
        have : (x.val + 1) * (H - 1) ≤ W * (H - 1) := Nat.mul_le_mul_right _ hx
        rw [Nat.add_mul, one_mul] at this; omega
      simp only [dstFn, hge1, hge2, hlt3, ↓reduceDIte, p3Idx]
      have hsub : N2 + x.val * (H - 1) + y.val - N2 = x.val * (H - 1) + y.val := by omega
      ext
      · dsimp only; rw [hsub, mul_comm x.val, Nat.mul_add_mod, Nat.mod_eq_of_lt y.isLt]
      · dsimp only; rw [hsub, mul_comm x.val, Nat.mul_add_div hHm, Nat.div_eq_of_lt y.isLt, add_zero]
    have hp4_src : ∀ x k, srcFn (p4Idx x k) = (⟨H - 1 - k.val, by have := k.isLt; omega⟩, x) := by
      intro x k
      have hHm : 0 < H - 1 := by have := k.isLt; omega
      have hge1 : ¬ ((p4Idx x k).val < N1) := by dsimp only [p4Idx]; omega
      have hge2 : ¬ ((p4Idx x k).val < N2) := by dsimp only [p4Idx]; omega
      have hge3 : ¬ ((p4Idx x k).val < N3) := by dsimp only [p4Idx]; omega
      simp only [srcFn, hge1, hge2, hge3, ↓reduceDIte, p4Idx]
      have hsub : N3 + x.val * (H - 1) + k.val - N3 = x.val * (H - 1) + k.val := by omega
      ext
      · dsimp only; rw [hsub, mul_comm x.val, Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
      · dsimp only; rw [hsub, mul_comm x.val, Nat.mul_add_div hHm, Nat.div_eq_of_lt k.isLt, add_zero]
    have hp4_dst : ∀ x k, dstFn (p4Idx x k) = (⟨H - 2 - k.val, by have := k.isLt; omega⟩, x) := by
      intro x k
      have hHm : 0 < H - 1 := by have := k.isLt; omega
      have hge1 : ¬ ((p4Idx x k).val < N1) := by dsimp only [p4Idx]; omega
      have hge2 : ¬ ((p4Idx x k).val < N2) := by dsimp only [p4Idx]; omega
      have hge3 : ¬ ((p4Idx x k).val < N3) := by dsimp only [p4Idx]; omega
      simp only [dstFn, hge1, hge2, hge3, ↓reduceDIte, p4Idx]
      have hsub : N3 + x.val * (H - 1) + k.val - N3 = x.val * (H - 1) + k.val := by omega
      ext
      · dsimp only; rw [hsub, mul_comm x.val, Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
      · dsimp only; rw [hsub, mul_comm x.val, Nat.mul_add_div hHm, Nat.div_eq_of_lt k.isLt, add_zero]
    have hrowW_loc : ∀ v s, rowMsgWeight v s ≠ 0 → s.val < N2 ∧ dstFn s = v := by
      intro v s hne
      dsimp only [rowMsgWeight] at hne
      have hor : (if h : 0 < v.2.val then
          if s = p1Idx v.1 ⟨v.2.val - 1, by have := v.2.isLt; omega⟩ then ρx / lineMass W ρx v.2 else 0
        else 0) ≠ 0 ∨
        (if h : v.2.val + 1 < W then
          if s = p2Idx v.1 ⟨W - 2 - v.2.val, by omega⟩ then ρx / lineMass W ρx v.2 else 0
        else 0) ≠ 0 := by
        by_contra hboth; push Not at hboth; exact hne (by rw [hboth.1, hboth.2, add_zero])
      rcases hor with h1 | h2
      · by_cases h0 : 0 < v.2.val
        · simp only [h0, ↓reduceDIte] at h1
          by_cases hs : s = p1Idx v.1 ⟨v.2.val - 1, by have := v.2.isLt; omega⟩
          · subst hs
            refine ⟨?_, ?_⟩
            · dsimp only [p1Idx, N2]
              have hy := v.1.isLt; have hv2 := v.2.isLt
              have hmul : (v.1.val + 1) * (W - 1) ≤ H * (W - 1) := Nat.mul_le_mul_right _ hy
              rw [Nat.add_mul, one_mul] at hmul; omega
            · rw [hp1_dst]; exact Prod.ext rfl (Fin.ext (by dsimp only; omega))
          · simp [hs] at h1
        · simp [h0] at h1
      · by_cases h0 : v.2.val + 1 < W
        · simp only [h0, ↓reduceDIte] at h2
          by_cases hs : s = p2Idx v.1 ⟨W - 2 - v.2.val, by omega⟩
          · subst hs
            refine ⟨?_, ?_⟩
            · dsimp only [p2Idx, N1, N2]
              have hy := v.1.isLt
              have hmul : (v.1.val + 1) * (W - 1) ≤ H * (W - 1) := Nat.mul_le_mul_right _ hy
              rw [Nat.add_mul, one_mul] at hmul; omega
            · rw [hp2_dst]; exact Prod.ext rfl (Fin.ext (by dsimp only; omega))
          · simp [hs] at h2
        · simp [h0] at h2
    let P : LinearGridProtocol H W :=
      { steps := Ntot
        src := srcFn
        dst := dstFn
        nn := by
          intro t
          unfold gridL1 natDist
          dsimp only [srcFn, dstFn]
          split_ifs with h1 h2 h3
          · dsimp only; omega
          · have hWm : 0 < W - 1 := by
              by_contra h0; have : W - 1 = 0 := by omega
              simp [N2, this] at h2
            have hmod := Nat.mod_lt (t.val - N1) hWm
            dsimp only; omega
          · dsimp only; omega
          · have hHm : 0 < H - 1 := by
              by_contra h0; have : H - 1 = 0 := by omega
              have ht := t.isLt; simp [Ntot, axialDirectedEdges, N3, this] at ht h3; omega
            have hmod := Nat.mod_lt (t.val - N3) hHm
            dsimp only; omega
        inputCoeff := inpCoeff
        msgCoeff := msgCoeffFn
        causal_local := by
          intro t s hne
          dsimp only [msgCoeffFn] at hne
          by_cases h1 : t.val < N1
          · simp only [h1, ↓reduceDIte] at hne
            by_cases h0 : 0 < (srcFn t).2.val
            · simp only [h0, ↓reduceDIte] at hne
              by_cases hs : s = p1Idx (srcFn t).1 ⟨(srcFn t).2.val - 1, by have := (srcFn t).2.isLt; omega⟩
              · subst hs
                have hWm : 0 < W - 1 := by
                  by_contra h00
                  have : W - 1 = 0 := by omega
                  simp [N1, this] at h1
                have hsrc_eq : (srcFn t).1.val * (W - 1) + (srcFn t).2.val = t.val := by
                  simp only [srcFn, h1, ↓reduceDIte]
                  have := Nat.div_add_mod t.val (W - 1)
                  rw [mul_comm] at this; exact this
                refine ⟨by dsimp only [p1Idx]; omega, ?_⟩
                rw [hp1_dst]; exact Prod.ext rfl (Fin.ext (by dsimp only; omega))
              · simp [hs] at hne
            · simp [h0] at hne
          · simp only [h1, ↓reduceDIte] at hne
            by_cases h2 : t.val < N2
            · simp only [h2, ↓reduceDIte] at hne
              by_cases h0 : (srcFn t).2.val + 1 < W
              · simp only [h0, ↓reduceDIte] at hne
                by_cases hs : s = p2Idx (srcFn t).1 ⟨W - 2 - (srcFn t).2.val, by omega⟩
                · subst hs
                  have hWm : 0 < W - 1 := by
                    by_contra h00
                    have : W - 1 = 0 := by omega
                    simp [N2, this] at h2
                  have hsrc_eq : N1 + (srcFn t).1.val * (W - 1) + (W - 1 - (srcFn t).2.val) = t.val := by
                    simp only [srcFn, h1, h2, ↓reduceDIte]
                    have hmod := Nat.mod_lt (t.val - N1) hWm
                    have hdm := Nat.div_add_mod (t.val - N1) (W - 1)
                    rw [mul_comm] at hdm
                    omega
                  refine ⟨by dsimp only [p2Idx]; omega, ?_⟩
                  rw [hp2_dst]; exact Prod.ext rfl (Fin.ext (by dsimp only; omega))
                · simp [hs] at hne
              · simp [h0] at hne
            · simp only [h2, ↓reduceDIte] at hne
              by_cases h3 : t.val < N3
              · simp only [h3, ↓reduceDIte] at hne
                have hor : rowMsgWeight (srcFn t) s ≠ 0 ∨
                    (if h0 : 0 < (srcFn t).1.val then
                      if s = p3Idx (srcFn t).2 ⟨(srcFn t).1.val - 1, by have := (srcFn t).1.isLt; omega⟩ then ρy else 0
                    else 0) ≠ 0 := by
                  by_contra hboth; push Not at hboth; exact hne (by rw [hboth.1, hboth.2, add_zero])
                rcases hor with hrw | h3s
                · have hl := hrowW_loc (srcFn t) s hrw
                  exact ⟨by omega, hl.2⟩
                · by_cases h0 : 0 < (srcFn t).1.val
                  · simp only [h0, ↓reduceDIte] at h3s
                    by_cases hs : s = p3Idx (srcFn t).2 ⟨(srcFn t).1.val - 1, by have := (srcFn t).1.isLt; omega⟩
                    · subst hs
                      have hHm : 0 < H - 1 := by
                        by_contra h00
                        have : H - 1 = 0 := by omega
                        simp [N3, this] at h3
                        exact h2 h3
                      have hsrc_eq : N2 + (srcFn t).2.val * (H - 1) + (srcFn t).1.val = t.val := by
                        simp only [srcFn, h1, h2, h3, ↓reduceDIte]
                        have hdm := Nat.div_add_mod (t.val - N2) (H - 1)
                        rw [mul_comm] at hdm; omega
                      refine ⟨by dsimp only [p3Idx]; omega, ?_⟩
                      rw [hp3_dst]; exact Prod.ext (Fin.ext (by dsimp only; omega)) rfl
                    · simp [hs] at h3s
                  · simp [h0] at h3s
              · simp only [h3, ↓reduceDIte] at hne
                have hor : rowMsgWeight (srcFn t) s ≠ 0 ∨
                    (if h0 : (srcFn t).1.val + 1 < H then
                      if s = p4Idx (srcFn t).2 ⟨H - 2 - (srcFn t).1.val, by omega⟩ then ρy else 0
                    else 0) ≠ 0 := by
                  by_contra hboth; push Not at hboth; exact hne (by rw [hboth.1, hboth.2, add_zero])
                rcases hor with hrw | h4s
                · have hl := hrowW_loc (srcFn t) s hrw
                  exact ⟨by omega, hl.2⟩
                · by_cases h0 : (srcFn t).1.val + 1 < H
                  · simp only [h0, ↓reduceDIte] at h4s
                    by_cases hs : s = p4Idx (srcFn t).2 ⟨H - 2 - (srcFn t).1.val, by omega⟩
                    · subst hs
                      have hHm : 0 < H - 1 := by
                        by_contra h00; have : H - 1 = 0 := by omega
                        have ht := t.isLt; simp [Ntot, axialDirectedEdges, N3, this] at ht h3; omega
                      have hsrc_eq : N3 + (srcFn t).2.val * (H - 1) + (H - 1 - (srcFn t).1.val) = t.val := by
                        simp only [srcFn, h1, h2, h3, ↓reduceDIte]
                        have hmod := Nat.mod_lt (t.val - N3) hHm
                        have hdm := Nat.div_add_mod (t.val - N3) (H - 1)
                        rw [mul_comm] at hdm; omega
                      refine ⟨by dsimp only [p4Idx]; omega, ?_⟩
                      rw [hp4_dst]; exact Prod.ext (Fin.ext (by dsimp only; omega)) rfl
                    · simp [hs] at h4s
                  · simp [h0] at h4s
        outInputCoeff := outInp
        outMsgCoeff := outMsg
        out_local := by
          intro v s hne
          dsimp only [outMsg] at hne
          have hnum : rowMsgWeight v s +
              (if h0 : 0 < v.1.val then
                if s = p3Idx v.2 ⟨v.1.val - 1, by have := v.1.isLt; omega⟩ then ρy else 0
              else 0) +
              (if h0 : v.1.val + 1 < H then
                if s = p4Idx v.2 ⟨H - 2 - v.1.val, by omega⟩ then ρy else 0
              else 0) ≠ 0 := fun h => hne (by rw [h, zero_div])
          have hor : rowMsgWeight v s ≠ 0 ∨
              (if h0 : 0 < v.1.val then
                if s = p3Idx v.2 ⟨v.1.val - 1, by have := v.1.isLt; omega⟩ then ρy else 0
              else 0) ≠ 0 ∨
              (if h0 : v.1.val + 1 < H then
                if s = p4Idx v.2 ⟨H - 2 - v.1.val, by omega⟩ then ρy else 0
              else 0) ≠ 0 := by
            by_contra hall; push Not at hall
            exact hnum (by rw [hall.1, hall.2.1, hall.2.2]; ring)
          rcases hor with hrw | h3s | h4s
          · exact (hrowW_loc v s hrw).2
          · by_cases h0 : 0 < v.1.val
            · simp only [h0, ↓reduceDIte] at h3s
              by_cases hs : s = p3Idx v.2 ⟨v.1.val - 1, by have := v.1.isLt; omega⟩
              · subst hs; rw [hp3_dst]; exact Prod.ext (Fin.ext (by dsimp only; omega)) rfl
              · simp [hs] at h3s
            · simp [h0] at h3s
          · by_cases h0 : v.1.val + 1 < H
            · simp only [h0, ↓reduceDIte] at h4s
              by_cases hs : s = p4Idx v.2 ⟨H - 2 - v.1.val, by omega⟩
              · subst hs; rw [hp4_dst]; exact Prod.ext (Fin.ext (by dsimp only; omega)) rfl
              · simp [hs] at h4s
            · simp [h0] at h4s }
    refine ⟨P, rfl, fun x => ?_⟩
    -- Prove Pass 1..4 messages match biLineFwd/biLineRev exactly!
    have hp1_val : ∀ (y : Fin H) (k : ℕ) (hk : k < W - 1),
        P.evalMsg x (p1Idx y ⟨k, hk⟩) = biLineFwd W ρx (fun j => x (y, j)) (k + 1) := by
      intro y k
      induction k with
      | zero =>
        intro hk
        rw [P.evalMsg_eq]
        have hlt1 : (p1Idx y ⟨0, hk⟩).val < N1 := by
          dsimp only [p1Idx, N1]; have hy := y.isLt
          have : (y.val + 1) * (W - 1) ≤ H * (W - 1) := Nat.mul_le_mul_right _ hy
          rw [Nat.add_mul, one_mul] at this; omega
        have hlt2 : (p1Idx y ⟨0, hk⟩).val < N2 := by dsimp only [N1, N2] at *; omega
        have hs0 := hp1_src y ⟨0, hk⟩
        have hsum0 : ∑ s : Fin Ntot, msgCoeffFn (p1Idx y ⟨0, hk⟩) s * P.evalMsg x s = 0 := by
          refine Finset.sum_eq_zero (fun s _ => ?_)
          dsimp only [msgCoeffFn]; simp [hlt1, hs0]
        change inpCoeff (p1Idx y ⟨0, hk⟩) * x (srcFn (p1Idx y ⟨0, hk⟩)) +
            ∑ s : Fin Ntot, msgCoeffFn (p1Idx y ⟨0, hk⟩) s * P.evalMsg x s =
          biLineFwd W ρx (fun j => x (y, j)) 1
        rw [hsum0, add_zero, hs0]
        simp [inpCoeff, hlt2, biLineFwd, show 0 < W by omega]
      | succ k ih =>
        intro hk
        rw [P.evalMsg_eq]
        have hlt1 : (p1Idx y ⟨k + 1, hk⟩).val < N1 := by
          dsimp only [p1Idx, N1]; have hy := y.isLt
          have : (y.val + 1) * (W - 1) ≤ H * (W - 1) := Nat.mul_le_mul_right _ hy
          rw [Nat.add_mul, one_mul] at this; omega
        have hlt2 : (p1Idx y ⟨k + 1, hk⟩).val < N2 := by dsimp only [N1, N2] at *; omega
        have hs := hp1_src y ⟨k + 1, hk⟩
        change inpCoeff (p1Idx y ⟨k + 1, hk⟩) * x (srcFn (p1Idx y ⟨k + 1, hk⟩)) +
            ∑ s : Fin Ntot, msgCoeffFn (p1Idx y ⟨k + 1, hk⟩) s * P.evalMsg x s =
          biLineFwd W ρx (fun j => x (y, j)) (k + 2)
        have hsum : ∑ s : Fin Ntot, msgCoeffFn (p1Idx y ⟨k + 1, hk⟩) s * P.evalMsg x s =
            ρx * P.evalMsg x (p1Idx y ⟨k, by omega⟩) := by
          rw [Finset.sum_eq_single (p1Idx y ⟨k, by omega⟩)]
          · dsimp only [msgCoeffFn]; simp [hlt1, hs]
          · intro s _ hne; dsimp only [msgCoeffFn]; simp [hlt1, hs, hne]
          · intro h; exact absurd (Finset.mem_univ _) h
        rw [hsum, ih (by omega), hs]
        simp [inpCoeff, hlt2, biLineFwd, show k + 1 < W by omega]
    have hp2_val : ∀ (y : Fin H) (k : ℕ) (hk : k < W - 1),
        P.evalMsg x (p2Idx y ⟨k, hk⟩) = biLineRev W ρx (fun j => x (y, j)) (k + 1) := by
      intro y k
      induction k with
      | zero =>
        intro hk
        rw [P.evalMsg_eq]
        have hge1 : ¬ ((p2Idx y ⟨0, hk⟩).val < N1) := by dsimp only [p2Idx]; omega
        have hlt2 : (p2Idx y ⟨0, hk⟩).val < N2 := by
          dsimp only [p2Idx, N1, N2]; have hy := y.isLt
          have : (y.val + 1) * (W - 1) ≤ H * (W - 1) := Nat.mul_le_mul_right _ hy
          rw [Nat.add_mul, one_mul] at this; omega
        have hs := hp2_src y ⟨0, hk⟩
        change inpCoeff (p2Idx y ⟨0, hk⟩) * x (srcFn (p2Idx y ⟨0, hk⟩)) +
            ∑ s : Fin Ntot, msgCoeffFn (p2Idx y ⟨0, hk⟩) s * P.evalMsg x s =
          biLineRev W ρx (fun j => x (y, j)) 1
        have hsum0 : ∑ s : Fin Ntot, msgCoeffFn (p2Idx y ⟨0, hk⟩) s * P.evalMsg x s = 0 := by
          refine Finset.sum_eq_zero (fun s _ => ?_)
          dsimp only [msgCoeffFn]; simp [hge1, hlt2, hs, show ¬ (W - 1 + 1 < W) by omega]
        rw [hsum0, add_zero, hs]
        simp [inpCoeff, hlt2, biLineRev, show W - 1 < W by omega]
      | succ k ih =>
        intro hk
        rw [P.evalMsg_eq]
        have hge1 : ¬ ((p2Idx y ⟨k + 1, hk⟩).val < N1) := by dsimp only [p2Idx]; omega
        have hlt2 : (p2Idx y ⟨k + 1, hk⟩).val < N2 := by
          dsimp only [p2Idx, N1, N2]; have hy := y.isLt
          have : (y.val + 1) * (W - 1) ≤ H * (W - 1) := Nat.mul_le_mul_right _ hy
          rw [Nat.add_mul, one_mul] at this; omega
        have hs := hp2_src y ⟨k + 1, hk⟩
        change inpCoeff (p2Idx y ⟨k + 1, hk⟩) * x (srcFn (p2Idx y ⟨k + 1, hk⟩)) +
            ∑ s : Fin Ntot, msgCoeffFn (p2Idx y ⟨k + 1, hk⟩) s * P.evalMsg x s =
          biLineRev W ρx (fun j => x (y, j)) (k + 2)
        have hltW : W - 1 - (k + 1) + 1 < W := by omega
        have hidx : W - 2 - (W - 1 - (k + 1)) = k := by omega
        have hsum : ∑ s : Fin Ntot, msgCoeffFn (p2Idx y ⟨k + 1, hk⟩) s * P.evalMsg x s =
            ρx * P.evalMsg x (p2Idx y ⟨k, by omega⟩) := by
          rw [Finset.sum_eq_single (p2Idx y ⟨k, by omega⟩)]
          · dsimp only [msgCoeffFn]; simp [hge1, hlt2, hs, hltW, hidx]
          · intro s _ hne; dsimp only [msgCoeffFn]; simp [hge1, hlt2, hs, hltW, hidx, hne]
          · intro h; exact absurd (Finset.mem_univ _) h
        rw [hsum, ih (by omega), hs]
        simp [inpCoeff, hlt2, biLineRev, show W - 1 - (k + 1) < W by omega]
    -- Local normalized row scan value r(y, j) = (A_W x_y)_j
    let rVal : Grid H W → ℝ := fun v => ((normBiLine W ρx).mulVec (fun j => x (v.1, j))) v.2
    have hrow_local : ∀ v : Grid H W,
        (1 / lineMass W ρx v.2) * x v + ∑ s : Fin Ntot, rowMsgWeight v s * P.evalMsg x s = rVal v := by
      intro v
      dsimp only [rowMsgWeight]
      simp_rw [add_mul, Finset.sum_add_distrib]
      have hs1 : ∑ s : Fin Ntot,
          (if h : 0 < v.2.val then
            if s = p1Idx v.1 ⟨v.2.val - 1, by have := v.2.isLt; omega⟩ then ρx / lineMass W ρx v.2 else 0
          else 0) * P.evalMsg x s =
          (ρx / lineMass W ρx v.2) * biLineFwd W ρx (fun j => x (v.1, j)) v.2.val := by
        by_cases h0 : 0 < v.2.val
        · simp only [h0, ↓reduceDIte]
          rw [Finset.sum_eq_single (p1Idx v.1 ⟨v.2.val - 1, by have := v.2.isLt; omega⟩)]
          · simp only [↓reduceIte, hp1_val, show v.2.val - 1 + 1 = v.2.val by omega]
          · intro s _ hne; simp [hne]
          · intro h; exact absurd (Finset.mem_univ _) h
        · have hv0 : v.2.val = 0 := by omega
          simp [hv0, biLineFwd]
      have hs2 : ∑ s : Fin Ntot,
          (if h : v.2.val + 1 < W then
            if s = p2Idx v.1 ⟨W - 2 - v.2.val, by omega⟩ then ρx / lineMass W ρx v.2 else 0
          else 0) * P.evalMsg x s =
          (ρx / lineMass W ρx v.2) * biLineRev W ρx (fun j => x (v.1, j)) (W - 1 - v.2.val) := by
        by_cases h0 : v.2.val + 1 < W
        · simp only [h0, ↓reduceDIte]
          rw [Finset.sum_eq_single (p2Idx v.1 ⟨W - 2 - v.2.val, by omega⟩)]
          · simp only [↓reduceIte, hp2_val, show W - 2 - v.2.val + 1 = W - 1 - v.2.val by omega]
          · intro s _ hne; simp [hne]
          · intro h; exact absurd (Finset.mem_univ _) h
        · have hvn : W - 1 - v.2.val = 0 := by have := v.2.isLt; omega
          simp [h0, hvn, biLineRev]
      rw [hs1, hs2]
      have hself := biLine_self_correction W ρx (fun j => x (v.1, j)) v.2
      have hfwd_eq : biLineFwd W ρx (fun j => x (v.1, j)) (v.2.val + 1) =
          x v + ρx * biLineFwd W ρx (fun j => x (v.1, j)) v.2.val := by
        simp [biLineFwd, v.2.isLt]
      have hrev_eq : biLineRev W ρx (fun j => x (v.1, j)) (W - v.2.val) =
          x v + ρx * biLineRev W ρx (fun j => x (v.1, j)) (W - 1 - v.2.val) := by
        have hstep : W - v.2.val = (W - 1 - v.2.val) + 1 := by have := v.2.isLt; omega
        have hidx : W - 1 - (W - 1 - v.2.val) = v.2.val := by have := v.2.isLt; omega
        rw [hstep]
        simp [biLineRev, hidx, v.2.isLt]
      have hcomb : x v + ρx * biLineFwd W ρx (fun j => x (v.1, j)) v.2.val +
          ρx * biLineRev W ρx (fun j => x (v.1, j)) (W - 1 - v.2.val) =
          ((expLineKernel W ρx).mulVec (fun j => x (v.1, j))) v.2 := by
        linarith
      have hrVal_eq : rVal v = ((expLineKernel W ρx).mulVec (fun j => x (v.1, j))) v.2 / lineMass W ρx v.2 := by
        unfold rVal Matrix.mulVec dotProduct normBiLine
        rw [Finset.sum_div]
        refine Finset.sum_congr rfl (fun j _ => by ring)
      rw [hrVal_eq, ← hcomb]
      ring
    have hp3_val : ∀ (j : Fin W) (k : ℕ) (hk : k < H - 1),
        P.evalMsg x (p3Idx j ⟨k, hk⟩) = biLineFwd H ρy (fun u => rVal (u, j)) (k + 1) := by
      intro j k
      induction k with
      | zero =>
        intro hk
        rw [P.evalMsg_eq]
        have hge1 : ¬ ((p3Idx j ⟨0, hk⟩).val < N1) := by dsimp only [p3Idx, N1, N2]; omega
        have hge2 : ¬ ((p3Idx j ⟨0, hk⟩).val < N2) := by dsimp only [p3Idx]; omega
        have hlt3 : (p3Idx j ⟨0, hk⟩).val < N3 := by
          dsimp only [p3Idx, N2, N3]; have hj := j.isLt
          have : (j.val + 1) * (H - 1) ≤ W * (H - 1) := Nat.mul_le_mul_right _ hj
          rw [Nat.add_mul, one_mul] at this; omega
        have hs := hp3_src j ⟨0, hk⟩
        change inpCoeff (p3Idx j ⟨0, hk⟩) * x (srcFn (p3Idx j ⟨0, hk⟩)) +
            ∑ s : Fin Ntot, msgCoeffFn (p3Idx j ⟨0, hk⟩) s * P.evalMsg x s =
          biLineFwd H ρy (fun u => rVal (u, j)) 1
        have hmsg_eq : ∀ s : Fin Ntot, msgCoeffFn (p3Idx j ⟨0, hk⟩) s = rowMsgWeight (⟨0, by omega⟩, j) s := by
          intro s; dsimp only [msgCoeffFn]; simp [hge1, hge2, hlt3, hs]
        simp_rw [hmsg_eq]
        have hinp : inpCoeff (p3Idx j ⟨0, hk⟩) = 1 / lineMass W ρx j := by
          dsimp only [inpCoeff]; simp [hge2, hs]
        rw [hinp, hs, hrow_local (⟨0, by omega⟩, j)]
        simp [biLineFwd, show 0 < H by omega]
      | succ k ih =>
        intro hk
        rw [P.evalMsg_eq]
        have hge1 : ¬ ((p3Idx j ⟨k + 1, hk⟩).val < N1) := by dsimp only [p3Idx, N1, N2]; omega
        have hge2 : ¬ ((p3Idx j ⟨k + 1, hk⟩).val < N2) := by dsimp only [p3Idx]; omega
        have hlt3 : (p3Idx j ⟨k + 1, hk⟩).val < N3 := by
          dsimp only [p3Idx, N2, N3]; have hj := j.isLt
          have : (j.val + 1) * (H - 1) ≤ W * (H - 1) := Nat.mul_le_mul_right _ hj
          rw [Nat.add_mul, one_mul] at this; omega
        have hs := hp3_src j ⟨k + 1, hk⟩
        change inpCoeff (p3Idx j ⟨k + 1, hk⟩) * x (srcFn (p3Idx j ⟨k + 1, hk⟩)) +
            ∑ s : Fin Ntot, msgCoeffFn (p3Idx j ⟨k + 1, hk⟩) s * P.evalMsg x s =
          biLineFwd H ρy (fun u => rVal (u, j)) (k + 2)
        have hmsg_eq : ∀ s : Fin Ntot,
            msgCoeffFn (p3Idx j ⟨k + 1, hk⟩) s * P.evalMsg x s =
              rowMsgWeight (⟨k + 1, by omega⟩, j) s * P.evalMsg x s +
                (if s = p3Idx j ⟨k, by omega⟩ then ρy else 0) * P.evalMsg x s := by
          intro s; dsimp only [msgCoeffFn]; simp [hge1, hge2, hlt3, hs, add_mul]
        simp_rw [hmsg_eq, Finset.sum_add_distrib]
        have hprev : ∑ s : Fin Ntot, (if s = p3Idx j ⟨k, by omega⟩ then ρy else 0) * P.evalMsg x s =
            ρy * P.evalMsg x (p3Idx j ⟨k, by omega⟩) := by
          rw [Finset.sum_eq_single (p3Idx j ⟨k, by omega⟩)]
          · simp
          · intro s _ hne; simp [hne]
          · intro h; exact absurd (Finset.mem_univ _) h
        have hinp : inpCoeff (p3Idx j ⟨k + 1, hk⟩) = 1 / lineMass W ρx j := by
          dsimp only [inpCoeff]; simp [hge2, hs]
        rw [hinp, hs, hprev, ← add_assoc, hrow_local (⟨k + 1, by omega⟩, j), ih (by omega)]
        simp [biLineFwd, show k + 1 < H by omega]
    have hp4_val : ∀ (j : Fin W) (k : ℕ) (hk : k < H - 1),
        P.evalMsg x (p4Idx j ⟨k, hk⟩) = biLineRev H ρy (fun u => rVal (u, j)) (k + 1) := by
      intro j k
      induction k with
      | zero =>
        intro hk
        rw [P.evalMsg_eq]
        have hge1 : ¬ ((p4Idx j ⟨0, hk⟩).val < N1) := by dsimp only [p4Idx, N1, N3]; omega
        have hge2 : ¬ ((p4Idx j ⟨0, hk⟩).val < N2) := by dsimp only [p4Idx, N2, N3]; omega
        have hge3 : ¬ ((p4Idx j ⟨0, hk⟩).val < N3) := by dsimp only [p4Idx]; omega
        have hs : srcFn (p4Idx j ⟨0, hk⟩) = (⟨H - 1, by omega⟩, j) := by
          simpa [Nat.sub_zero] using hp4_src j ⟨0, hk⟩
        change inpCoeff (p4Idx j ⟨0, hk⟩) * x (srcFn (p4Idx j ⟨0, hk⟩)) +
            ∑ s : Fin Ntot, msgCoeffFn (p4Idx j ⟨0, hk⟩) s * P.evalMsg x s =
          biLineRev H ρy (fun u => rVal (u, j)) 1
        have hmsg_eq : ∀ s : Fin Ntot, msgCoeffFn (p4Idx j ⟨0, hk⟩) s = rowMsgWeight (⟨H - 1, by omega⟩, j) s := by
          intro s; dsimp only [msgCoeffFn]; simp [hge1, hge2, hge3, hs, show ¬ (H - 1 + 1 < H) by omega]
        simp_rw [hmsg_eq]
        have hinp : inpCoeff (p4Idx j ⟨0, hk⟩) = 1 / lineMass W ρx j := by
          dsimp only [inpCoeff]; simp [hge2, hs]
        rw [hinp, hs, hrow_local (⟨H - 1, by omega⟩, j)]
        simp [biLineRev, show H - 1 < H by omega]
      | succ k ih =>
        intro hk
        rw [P.evalMsg_eq]
        have hge1 : ¬ ((p4Idx j ⟨k + 1, hk⟩).val < N1) := by dsimp only [p4Idx, N1, N3]; omega
        have hge2 : ¬ ((p4Idx j ⟨k + 1, hk⟩).val < N2) := by dsimp only [p4Idx, N2, N3]; omega
        have hge3 : ¬ ((p4Idx j ⟨k + 1, hk⟩).val < N3) := by dsimp only [p4Idx]; omega
        have hs := hp4_src j ⟨k + 1, hk⟩
        have hltH : H - 1 - (k + 1) + 1 < H := by omega
        have hidx : H - 2 - (H - 1 - (k + 1)) = k := by omega
        change inpCoeff (p4Idx j ⟨k + 1, hk⟩) * x (srcFn (p4Idx j ⟨k + 1, hk⟩)) +
            ∑ s : Fin Ntot, msgCoeffFn (p4Idx j ⟨k + 1, hk⟩) s * P.evalMsg x s =
          biLineRev H ρy (fun u => rVal (u, j)) (k + 2)
        have hmsg_eq : ∀ s : Fin Ntot,
            msgCoeffFn (p4Idx j ⟨k + 1, hk⟩) s * P.evalMsg x s =
              rowMsgWeight (⟨H - 1 - (k + 1), by omega⟩, j) s * P.evalMsg x s +
                (if s = p4Idx j ⟨k, by omega⟩ then ρy else 0) * P.evalMsg x s := by
          intro s; dsimp only [msgCoeffFn]; simp [hge1, hge2, hge3, hs, hltH, hidx, add_mul]
        simp_rw [hmsg_eq, Finset.sum_add_distrib]
        have hprev : ∑ s : Fin Ntot, (if s = p4Idx j ⟨k, by omega⟩ then ρy else 0) * P.evalMsg x s =
            ρy * P.evalMsg x (p4Idx j ⟨k, by omega⟩) := by
          rw [Finset.sum_eq_single (p4Idx j ⟨k, by omega⟩)]
          · simp
          · intro s _ hne; simp [hne]
          · intro h; exact absurd (Finset.mem_univ _) h
        have hinp : inpCoeff (p4Idx j ⟨k + 1, hk⟩) = 1 / lineMass W ρx j := by
          dsimp only [inpCoeff]; simp [hge2, hs]
        rw [hinp, hs, hprev, ← add_assoc, hrow_local (⟨H - 1 - (k + 1), by omega⟩, j), ih (by omega)]
        simp [biLineRev, show H - 1 - (k + 1) < H by omega]
    intro v
    unfold LinearGridProtocol.evalOut
    dsimp only [P, outInp, outMsg]
    have hsplit_out :
        ((1 / lineMass W ρx v.2) / lineMass H ρy v.1) * x v +
          ∑ s : Fin Ntot,
            ((rowMsgWeight v s +
              (if h0 : 0 < v.1.val then
                if s = p3Idx v.2 ⟨v.1.val - 1, by have := v.1.isLt; omega⟩ then ρy else 0
              else 0) +
              (if h0 : v.1.val + 1 < H then
                if s = p4Idx v.2 ⟨H - 2 - v.1.val, by omega⟩ then ρy else 0
              else 0)) / lineMass H ρy v.1) * P.evalMsg x s =
        (rVal v +
          ρy * biLineFwd H ρy (fun u => rVal (u, v.2)) v.1.val +
          ρy * biLineRev H ρy (fun u => rVal (u, v.2)) (H - 1 - v.1.val)) / lineMass H ρy v.1 := by
      have hfactor : ∀ s : Fin Ntot,
          ((rowMsgWeight v s +
            (if h0 : 0 < v.1.val then
              if s = p3Idx v.2 ⟨v.1.val - 1, by have := v.1.isLt; omega⟩ then ρy else 0
            else 0) +
            (if h0 : v.1.val + 1 < H then
              if s = p4Idx v.2 ⟨H - 2 - v.1.val, by omega⟩ then ρy else 0
            else 0)) / lineMass H ρy v.1) * P.evalMsg x s =
          (rowMsgWeight v s * P.evalMsg x s +
            (if h0 : 0 < v.1.val then
              if s = p3Idx v.2 ⟨v.1.val - 1, by have := v.1.isLt; omega⟩ then ρy else 0
            else 0) * P.evalMsg x s +
            (if h0 : v.1.val + 1 < H then
              if s = p4Idx v.2 ⟨H - 2 - v.1.val, by omega⟩ then ρy else 0
            else 0) * P.evalMsg x s) / lineMass H ρy v.1 := by
        intro s; ring
      simp_rw [hfactor, ← Finset.sum_div, Finset.sum_add_distrib]
      have h3sum : ∑ s : Fin Ntot,
          (if h0 : 0 < v.1.val then
            if s = p3Idx v.2 ⟨v.1.val - 1, by have := v.1.isLt; omega⟩ then ρy else 0
          else 0) * P.evalMsg x s =
          ρy * biLineFwd H ρy (fun u => rVal (u, v.2)) v.1.val := by
        by_cases h0 : 0 < v.1.val
        · simp only [h0, ↓reduceDIte]
          rw [Finset.sum_eq_single (p3Idx v.2 ⟨v.1.val - 1, by have := v.1.isLt; omega⟩)]
          · simp only [↓reduceIte, hp3_val, show v.1.val - 1 + 1 = v.1.val by omega]
          · intro s _ hne; simp [hne]
          · intro h; exact absurd (Finset.mem_univ _) h
        · have hv0 : v.1.val = 0 := by omega
          simp [hv0, biLineFwd]
      have h4sum : ∑ s : Fin Ntot,
          (if h0 : v.1.val + 1 < H then
            if s = p4Idx v.2 ⟨H - 2 - v.1.val, by omega⟩ then ρy else 0
          else 0) * P.evalMsg x s =
          ρy * biLineRev H ρy (fun u => rVal (u, v.2)) (H - 1 - v.1.val) := by
        by_cases h0 : v.1.val + 1 < H
        · simp only [h0, ↓reduceDIte]
          rw [Finset.sum_eq_single (p4Idx v.2 ⟨H - 2 - v.1.val, by omega⟩)]
          · simp only [↓reduceIte, hp4_val, show H - 2 - v.1.val + 1 = H - 1 - v.1.val by omega]
          · intro s _ hne; simp [hne]
          · intro h; exact absurd (Finset.mem_univ _) h
        · have hvn : H - 1 - v.1.val = 0 := by have := v.1.isLt; omega
          simp [h0, hvn, biLineRev]
      rw [h3sum, h4sum]
      have hrl := hrow_local v
      rw [← hrl]
      ring
    rw [hsplit_out]
    have hself_y := biLine_self_correction H ρy (fun u => rVal (u, v.2)) v.1
    have hfwd_y : biLineFwd H ρy (fun u => rVal (u, v.2)) (v.1.val + 1) =
        rVal v + ρy * biLineFwd H ρy (fun u => rVal (u, v.2)) v.1.val := by
      simp [biLineFwd, v.1.isLt]
    have hrev_y : biLineRev H ρy (fun u => rVal (u, v.2)) (H - v.1.val) =
        rVal v + ρy * biLineRev H ρy (fun u => rVal (u, v.2)) (H - 1 - v.1.val) := by
      have hstep : H - v.1.val = (H - 1 - v.1.val) + 1 := by have := v.1.isLt; omega
      have hidx : H - 1 - (H - 1 - v.1.val) = v.1.val := by have := v.1.isLt; omega
      rw [hstep]
      simp [biLineRev, hidx, v.1.isLt]
    have hnum_y : rVal v + ρy * biLineFwd H ρy (fun u => rVal (u, v.2)) v.1.val +
        ρy * biLineRev H ρy (fun u => rVal (u, v.2)) (H - 1 - v.1.val) =
        ((expLineKernel H ρy).mulVec (fun u => rVal (u, v.2))) v.1 := by
      linarith
    rw [hnum_y]
    -- Show ((T_H * rVal) / Z_y) = ((A_H ⊗ A_W) x) v!
    unfold Matrix.mulVec dotProduct
    simp_rw [axial2D_apply, Fintype.sum_prod_type]
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl (fun u _ => ?_)
    dsimp only [rVal]
    unfold Matrix.mulVec dotProduct normBiLine
    rw [Finset.mul_sum, Finset.sum_div]
    refine Finset.sum_congr rfl (fun j _ => by ring)

/-! ### II.4 Concrete `ChordVision` `V7`/`V8`, Events, Q30 Headroom, Simplex Addressing, & 3-Tier Adaptive Hierarchy (`Section D`) -/

/-- **Depthwise 2D Convolution Sup-Norm Bound (`depthwise2D_linf_le`):**
Any finite linear spatial kernel `w : ι → ℝ` satisfies `|∑_k w_k x_k| ≤ (∑_k |w_k|) M`
whenever `∀ k, |x_k| ≤ M`. -/
theorem depthwise2D_linf_le {ι : Type*} [Fintype ι] (w x : ι → ℝ) {M : ℝ}
    (hx : ∀ k, |x k| ≤ M) :
    |∑ k : ι, w k * x k| ≤ (∑ k : ι, |w k|) * M := by
  calc |∑ k : ι, w k * x k|
      ≤ ∑ k : ι, |w k * x k| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ k : ι, |w k| * |x k| := Finset.sum_congr rfl (fun k _ => abs_mul _ _)
    _ ≤ ∑ k : ι, |w k| * M :=
        Finset.sum_le_sum (fun k _ => mul_le_mul_of_nonneg_left (hx k) (abs_nonneg _))
    _ = (∑ k : ι, |w k|) * M := (Finset.sum_mul _ _ _).symm

/-- Elementary bound `|Real.tanh z| ≤ 1` for all `z : ℝ`. -/
theorem abs_tanh_le_one (z : ℝ) : |Real.tanh z| ≤ 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, abs_div, abs_of_pos (Real.cosh_pos z), div_le_one (Real.cosh_pos z)]
  rw [Real.sinh_eq, Real.cosh_eq, abs_le]
  have h1 : 0 < Real.exp z := Real.exp_pos z
  have h2 : 0 < Real.exp (-z) := Real.exp_pos (-z)
  constructor <;> linarith

/-- **Conjunctive Multiscale 2D Branch Sup-Norm Bound (`conjunctive2D_linf_le`):**
For `C_3(x) ⊙ (1 + tanh(C_5(x)))`, if `∑ |w₃| ≤ c₃` and `‖x‖_∞ ≤ M`, the gated output is bounded
by `2 c₃ M`. -/
theorem conjunctive2D_linf_le {ι₃ ι₅ : Type*} [Fintype ι₃] [Fintype ι₅]
    (w₃ x₃ : ι₃ → ℝ) (w₅ x₅ : ι₅ → ℝ) {c₃ M : ℝ}
    (hM : 0 ≤ M) (hc₃ : ∑ k : ι₃, |w₃ k| ≤ c₃) (hx₃ : ∀ k, |x₃ k| ≤ M) :
    |(∑ k : ι₃, w₃ k * x₃ k) * (1 + Real.tanh (∑ k : ι₅, w₅ k * x₅ k))| ≤ 2 * c₃ * M := by
  have h1 : |∑ k : ι₃, w₃ k * x₃ k| ≤ c₃ * M :=
    (depthwise2D_linf_le w₃ x₃ hx₃).trans (mul_le_mul_of_nonneg_right hc₃ hM)
  have h2 : |1 + Real.tanh (∑ k : ι₅, w₅ k * x₅ k)| ≤ 2 := by
    have ht := abs_tanh_le_one (∑ k : ι₅, w₅ k * x₅ k)
    rw [abs_le] at ht ⊢
    constructor <;> linarith
  rw [abs_mul]
  calc |∑ k : ι₃, w₃ k * x₃ k| * |1 + Real.tanh (∑ k : ι₅, w₅ k * x₅ k)|
      ≤ (c₃ * M) * 2 := mul_le_mul h1 h2 (abs_nonneg _) (by
        have hnn : 0 ≤ ∑ k : ι₃, |w₃ k| := Finset.sum_nonneg (fun _ _ => abs_nonneg _)
        exact mul_nonneg (hnn.trans hc₃) hM)
    _ = 2 * c₃ * M := by ring

/-- Partition-based uniform tile-averaging and broadcast operator `B` (`4×4` tile mean in `V7`). -/
noncomputable def tileMean {P : ℕ} {T : Type*} [DecidableEq T] (tile : Fin P → T) : Rect P P :=
  fun i j =>
    if tile i = tile j then 1 / ((Finset.univ.filter (fun u : Fin P => tile u = tile i)).card : ℝ)
    else 0

theorem tileMean_selfAdjoint {P : ℕ} {T : Type*} [DecidableEq T] (tile : Fin P → T) :
    (tileMean tile).transpose = tileMean tile := by
  ext i j
  rw [Matrix.transpose_apply]
  unfold tileMean
  by_cases h : tile j = tile i
  · rw [h]
  · have h' : tile i ≠ tile j := Ne.symm h
    simp [h, h']

theorem tileMean_idempotent {P : ℕ} {T : Type*} [DecidableEq T] (tile : Fin P → T) :
    tileMean tile * tileMean tile = tileMean tile := by
  ext i j
  rw [Matrix.mul_apply]
  unfold tileMean
  by_cases hij : tile i = tile j
  · have hpos : (0 : ℝ) < ((Finset.univ.filter (fun u : Fin P => tile u = tile i)).card : ℝ) :=
      Nat.cast_pos.mpr (Finset.card_pos.mpr ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ _, rfl⟩⟩)
    have hterm : ∀ k : Fin P,
        (if tile i = tile k then 1 / ((Finset.univ.filter (fun u => tile u = tile i)).card : ℝ) else 0) *
        (if tile k = tile j then 1 / ((Finset.univ.filter (fun u => tile u = tile k)).card : ℝ) else 0) =
        if tile k = tile i then (1 / ((Finset.univ.filter (fun u : Fin P => tile u = tile i)).card : ℝ)) ^ 2 else 0 := by
      intro k
      by_cases hik : tile k = tile i
      · simp only [hik, hij, ↓reduceIte]; ring
      · have hki : tile i ≠ tile k := Ne.symm hik
        simp [hik, hki]
    have hsum : ∑ k : Fin P,
        (if tile i = tile k then 1 / ((Finset.univ.filter (fun u => tile u = tile i)).card : ℝ) else 0) *
        (if tile k = tile j then 1 / ((Finset.univ.filter (fun u => tile u = tile k)).card : ℝ) else 0) =
        ∑ _k ∈ Finset.univ.filter (fun u : Fin P => tile u = tile i),
          (1 / ((Finset.univ.filter (fun u : Fin P => tile u = tile i)).card : ℝ)) ^ 2 := by
      simp_rw [hterm, Finset.sum_filter]
    rw [hsum, Finset.sum_const, nsmul_eq_mul]
    simp only [hij, ↓reduceIte]
    have hne := ne_of_gt hpos
    field_simp [hne]
  · simp only [hij, ↓reduceIte]
    refine Finset.sum_eq_zero (fun k _ => ?_)
    by_cases hik : tile i = tile k
    · have hkj : tile k ≠ tile j := fun h => hij (hik.trans h)
      simp [hik, hkj]
    · simp [hik]

theorem tileMean_global_within_cell {P : ℕ} {T : Type*} [DecidableEq T] (tile : Fin P → T)
    {i j : Fin P} (h : tile i = tile j) :
    0 < tileMean tile i j := by
  unfold tileMean
  simp only [h, ↓reduceIte]
  exact div_pos zero_lt_one
    (Nat.cast_pos.mpr (Finset.card_pos.mpr ⟨j, Finset.mem_filter.mpr ⟨Finset.mem_univ _, rfl⟩⟩))

/-- **Exact Rank of Uniform Tile-Mean Projection Equals Number of Nonempty Tiles (`tileMean_rank_exact`):** -/
theorem tileMean_rank_exact {P : ℕ} {T : Type*} [DecidableEq T] (tile : Fin P → T) :
    (tileMean tile).rank = (Finset.univ.image tile).card := by
  let Img := ↥(Finset.univ.image tile)
  let U : Matrix (Fin P) Img ℝ := fun i t => if tile i = t.1 then 1 else 0
  let V : Matrix Img (Fin P) ℝ := fun t j =>
    if tile j = t.1 then 1 / ((Finset.univ.filter (fun u : Fin P => tile u = t.1)).card : ℝ) else 0
  have hfact : tileMean tile = U * V := by
    ext i j
    rw [Matrix.mul_apply]
    let t0 : Img := ⟨tile i, Finset.mem_image.mpr ⟨i, Finset.mem_univ _, rfl⟩⟩
    rw [Finset.sum_eq_single t0]
    · dsimp only [U, V, t0, tileMean]
      by_cases hij : tile i = tile j
      · simp only [show (tile i = tile j) ↔ True from iff_true_intro hij,
          show (tile j = tile i) ↔ True from iff_true_intro hij.symm, ↓reduceIte, one_mul]
      · simp [hij, Ne.symm hij]
    · intro t _ ht
      have hne : tile i ≠ t.1 := fun h => ht (Subtype.ext h.symm)
      simp [U, hne]
    · intro h; exact absurd (Finset.mem_univ _) h
  have hle : (tileMean tile).rank ≤ (Finset.univ.image tile).card := by
    rw [hfact]
    calc (U * V).rank ≤ U.rank := Matrix.rank_mul_le_left U V
      _ ≤ Fintype.card Img := Matrix.rank_le_card_width U
      _ = (Finset.univ.image tile).card := Fintype.card_coe _
  have hrep : ∀ t : Img, ∃ i : Fin P, tile i = t.1 := by
    intro t
    obtain ⟨i, _, hi⟩ := Finset.mem_image.mp t.2
    exact ⟨i, hi⟩
  choose rep hrep using hrep
  let L : Matrix Img (Fin P) ℝ := fun t i => if i = rep t then 1 else 0
  let R : Matrix (Fin P) Img ℝ := fun j t => if tile j = t.1 then 1 else 0
  have hrec : L * tileMean tile * R = 1 := by
    ext t₁ t₂
    rw [Matrix.mul_apply]
    have hmulL : ∀ j : Fin P, (L * tileMean tile) t₁ j = tileMean tile (rep t₁) j := by
      intro j
      rw [Matrix.mul_apply, Finset.sum_eq_single (rep t₁)]
      · simp [L]
      · intro i _ hi; simp [L, hi]
      · intro h; exact absurd (Finset.mem_univ _) h
    simp_rw [hmulL]
    by_cases ht : t₁ = t₂
    · subst ht
      rw [Matrix.one_apply_eq]
      have hpos : (0 : ℝ) < ((Finset.univ.filter (fun u : Fin P => tile u = t₁.1)).card : ℝ) :=
        Nat.cast_pos.mpr (Finset.card_pos.mpr ⟨rep t₁, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hrep t₁⟩⟩)
      have hterm : ∀ j : Fin P, tileMean tile (rep t₁) j * R j t₁ =
          if tile j = t₁.1 then 1 / ((Finset.univ.filter (fun u : Fin P => tile u = t₁.1)).card : ℝ) else 0 := by
        intro j
        dsimp only [tileMean, R]
        rw [hrep t₁]
        by_cases hj : tile j = t₁.1
        · simp [hj]
        · simp [hj, Ne.symm hj]
      have hsum : ∑ j : Fin P, tileMean tile (rep t₁) j * R j t₁ =
          ∑ _j ∈ Finset.univ.filter (fun u : Fin P => tile u = t₁.1),
            1 / ((Finset.univ.filter (fun u : Fin P => tile u = t₁.1)).card : ℝ) := by
        simp_rw [hterm, Finset.sum_filter]
      rw [hsum, Finset.sum_const, nsmul_eq_mul, mul_one_div_cancel (ne_of_gt hpos)]
    · rw [Matrix.one_apply_ne ht]
      refine Finset.sum_eq_zero (fun j _ => ?_)
      dsimp only [tileMean, R]
      rw [hrep t₁]
      by_cases hj : tile j = t₂.1
      · have hne : t₁.1 ≠ tile j := fun h => ht (Subtype.ext (h.trans hj))
        simp [hne]
      · simp [hj]
  have hge : (Finset.univ.image tile).card ≤ (tileMean tile).rank := by
    calc (Finset.univ.image tile).card
        = Fintype.card Img := (Fintype.card_coe _).symm
      _ = (1 : Matrix Img Img ℝ).rank := (Matrix.rank_one).symm
      _ = (L * tileMean tile * R).rank := by rw [hrec]
      _ ≤ (L * tileMean tile).rank := Matrix.rank_mul_le_left (L * tileMean tile) R
      _ ≤ (tileMean tile).rank := Matrix.rank_mul_le_right L (tileMean tile)
  exact le_antisymm hle hge

/-- **Summary Relay Rank Bound (`summary_relay_rank_le`):**
A frozen per-head `P → S → P` relay matrix `A_PS * A_SP` factors through `S` summaries and has
spatial rank at most `S`. -/
theorem summary_relay_rank_le {P S : ℕ} (A_PS : Rect P S) (A_SP : Rect S P) :
    (A_PS * A_SP).rank ≤ S :=
  (Matrix.rank_mul_le_left A_PS A_SP).trans (Matrix.rank_le_width A_PS)

/-- **Summary Relay Direct Attention MACs (`summary_relay_mac_exact`):** -/
theorem summary_relay_mac_exact (P S d_v : ℕ) :
    (P * S * d_v + P * S * d_v) + (P * S * d_v + P * S * d_v) = 4 * P * S * d_v := by
  ring

/-- Concrete `ChordVision` v6.7 structured block parameter count (8 relay Clos-3 + 9 SwiGLU Clos-3 +
`3×3`/`5×5` depthwise kernels). -/
def visualBlockParams (C d_v : ℕ) : ℕ :=
  8 * C + 9 * C + (9 + 25) * d_v

/-- Concrete `ChordVision` v6.7 dominant block MAC count (relay projections + shared SwiGLU +
depthwise convs + `P ↔ S` relay score/value products). -/
def visualBlockMACs (P S C d_v : ℕ) : ℕ :=
  4 * (P + S) * C + 9 * (P + S) * C + (9 + 25) * P * d_v + 4 * P * S * d_v

theorem visual_structured_block_params (C d_v : ℕ) :
    visualBlockParams C d_v = 17 * C + 34 * d_v := by
  unfold visualBlockParams; ring

theorem visual_structured_block_macs (P S C d_v : ℕ) :
    visualBlockMACs P S C d_v = 13 * (P + S) * C + 34 * P * d_v + 4 * P * S * d_v := by
  unfold visualBlockMACs; ring

/-- **Strict Linearity in Patch Count `P` (`vision_work_linear_bound`):**
For fixed depth `L_v`, summaries `S`, structured cost `C`, and width `d_v`, total dominant visual
work equals `A * P + B` with `A = L_v * (13 C + 34 d_v + 4 S d_v)` and `B = L_v * 13 S C`. -/
theorem vision_work_linear_bound (L_v P S C d_v : ℕ) :
    L_v * visualBlockMACs P S C d_v =
      (L_v * (13 * C + 34 * d_v + 4 * S * d_v)) * P + (L_v * 13 * S * C) := by
  rw [visual_structured_block_macs]; ring

/-- **Output Materialization Lower Bound (`vision_output_work_lower`):**
Any execution trace `writes` that materializes every `(p, c) ∈ Fin P × Fin d_f` output coordinate
must perform at least `P * d_f` writes. -/
theorem vision_output_work_lower {P d_f : ℕ} (writes : List (Fin P × Fin d_f))
    (hcover : ∀ pc : Fin P × Fin d_f, pc ∈ writes) :
    P * d_f ≤ writes.length := by
  have hsub : (Finset.univ : Finset (Fin P × Fin d_f)) ⊆ writes.toFinset := by
    intro pc _
    exact List.mem_toFinset.mpr (hcover pc)
  calc P * d_f = (Finset.univ : Finset (Fin P × Fin d_f)).card := by
        simp [Fintype.card_prod, Fintype.card_fin]
    _ ≤ writes.toFinset.card := Finset.card_le_card hsub
    _ ≤ writes.length := List.toFinset_card_le writes

/-- **Completed-Span Locality of `ChordVision` (`vision_completed_span_local`):**
Any concrete vision encoder computing each output solely from completed raw pixels sharing
`(doc, event, span)` satisfies `LocalOp` (reusing `completedSpanEncoder_local`). -/
theorem vision_completed_span_local {I J X Y : Type*}
    {mi : I → EventMeta} {mj : J → EventMeta}
    (visEnc : (I → X) → J → Y)
    (hspan : ∀ x y j,
      (∀ i, (mi i).doc = (mj j).doc ∧ (mi i).event = (mj j).event ∧
            (mi i).span = (mj j).span ∧ (mi i).completed = true → x i = y i) →
      visEnc x j = visEnc y j) :
    LocalOp mi mj visEnc :=
  completedSpanEncoder_local visEnc hspan

/-- **Summary-Fine Event Identity Conservation (`vision_summary_fine_same_event`):**
Exporting both `S` summaries and `P` fine patches from a completed image event `e` preserves
`(doc, event, span, completed = true)` identically across both streams. -/
theorem vision_summary_fine_same_event {S P : ℕ} (e : EventMeta) (he : e.completed = true) :
    let mSum : Fin S → EventMeta := fun _ => e
    let mFine : Fin P → EventMeta := fun _ => e
    ∀ (s : Fin S) (p : Fin P),
      (mSum s).doc = (mFine p).doc ∧ (mSum s).event = (mFine p).event ∧
      (mSum s).span = (mFine p).span ∧ (mSum s).completed = true ∧ (mFine p).completed = true := by
  dsimp only
  intro s p
  exact ⟨rfl, rfl, rfl, he, he⟩

/-- **Maintained `rail_norm` Gain Cap Certifies Q30 Non-Wraparound & 9-Byte Initial Packing
(`vision_rail_gain_initial_pack`):**
Whenever `|gain j| ≤ gMax` is maintained during training with `(s * gMax)² * d ≤ 127²` (`d > 0`,
`ε > 0`), the quantized rail output `xq i = checkedRoundQ30 (s * gain i * rmsNorm ε x i)`
satisfies:
1. the `2^62` non-wraparound guard and exact `1/2`-ULP (`2^-31`) rounding, and
2. `isPackedRail (checkedPackInitial xq xq)` (9-byte packed Q30 rails)! -/
theorem vision_rail_gain_initial_pack {d : ℕ} (hd : 0 < d) {ε s gMax : ℝ}
    (hε : 0 < ε) (hcap : (s * gMax) ^ 2 * (d : ℝ) ≤ (127 : ℝ) ^ 2)
    (gain x : Fin d → ℝ) (hgain : ∀ j, |gain j| ≤ gMax) :
    let y : Fin d → ℝ := fun i => s * gain i * rmsNorm ε x i
    let xq : Fin d → BitVec 64 := fun i => checkedRoundQ30 (y i)
    (∀ i, |y i * (2 : ℝ) ^ (30 : ℕ)| < (2 : ℝ) ^ (62 : ℕ)) ∧
    (∀ i, (xq i).toInt = roundNearestEven (y i * (2 : ℝ) ^ (30 : ℕ))) ∧
    isPackedRail (checkedPackInitial xq xq) := by
  dsimp only
  set y : Fin d → ℝ := fun i => s * gain i * rmsNorm ε x i
  set xq : Fin d → BitVec 64 := fun i => checkedRoundQ30 (y i)
  have hy_abs : ∀ i : Fin d, |y i| ≤ 127 := by
    intro i
    have hsq := (scaled_rmsNorm_sq_le hd hε s gMax gain x hgain i).trans hcap
    have hsq_abs : |y i| ^ 2 ≤ (127 : ℝ) ^ 2 := by rwa [sq_abs]
    nlinarith [abs_nonneg (y i)]
  have hguard : ∀ i : Fin d, |y i * (2 : ℝ) ^ (30 : ℕ)| < (2 : ℝ) ^ (62 : ℕ) := by
    intro i
    rw [abs_mul, abs_of_pos (by positivity : (0 : ℝ) < (2 : ℝ) ^ (30 : ℕ))]
    have h1 := hy_abs i
    nlinarith [show (127 : ℝ) * (2 : ℝ) ^ (30 : ℕ) < (2 : ℝ) ^ (62 : ℕ) by norm_num]
  have hexact : ∀ i : Fin d, (xq i).toInt = roundNearestEven (y i * (2 : ℝ) ^ (30 : ℕ)) :=
    fun i => (checkedRoundQ30_exact (hguard i)).1
  refine ⟨hguard, hexact, ?_⟩
  rw [checkedPackInitial_packed_iff]
  intro i
  rw [hexact i]
  have hround := abs_roundNearestEven_sub_le (y i * (2 : ℝ) ^ (30 : ℕ))
  have hreal_bound : |y i * (2 : ℝ) ^ (30 : ℕ)| ≤ 127 * (2 : ℝ) ^ (30 : ℕ) := by
    rw [abs_mul, abs_of_pos (by positivity : (0 : ℝ) < (2 : ℝ) ^ (30 : ℕ))]
    exact mul_le_mul_of_nonneg_right (hy_abs i) (by positivity)
  have hcast_abs : |(roundNearestEven (y i * (2 : ℝ) ^ (30 : ℕ)) : ℝ)| < (2 : ℝ) ^ (37 : ℕ) := by
    have htri : |(roundNearestEven (y i * (2 : ℝ) ^ (30 : ℕ)) : ℝ)| ≤
        |(roundNearestEven (y i * (2 : ℝ) ^ (30 : ℕ)) : ℝ) - y i * (2 : ℝ) ^ (30 : ℕ)| +
        |y i * (2 : ℝ) ^ (30 : ℕ)| := by
      have := abs_add_le ((roundNearestEven (y i * (2 : ℝ) ^ (30 : ℕ)) : ℝ) - y i * (2 : ℝ) ^ (30 : ℕ))
        (y i * (2 : ℝ) ^ (30 : ℕ))
      simpa using this
    have hnum : (1 : ℝ) / 2 + 127 * (2 : ℝ) ^ (30 : ℕ) < (2 : ℝ) ^ (37 : ℕ) := by norm_num
    calc |(roundNearestEven (y i * (2 : ℝ) ^ (30 : ℕ)) : ℝ)|
        ≤ |(roundNearestEven (y i * (2 : ℝ) ^ (30 : ℕ)) : ℝ) - y i * (2 : ℝ) ^ (30 : ℕ)| +
            |y i * (2 : ℝ) ^ (30 : ℕ)| := htri
      _ ≤ 1 / 2 + 127 * (2 : ℝ) ^ (30 : ℕ) := add_le_add hround hreal_bound
      _ < (2 : ℝ) ^ (37 : ℕ) := hnum
  rw [abs_lt] at hcast_abs
  have hlo : ((-(2 ^ 37 : ℤ) : ℤ) : ℝ) < (roundNearestEven (y i * (2 : ℝ) ^ (30 : ℕ)) : ℝ) := by
    have h1 : ((-(2 ^ 37 : ℤ) : ℤ) : ℝ) = -((2 : ℝ) ^ (37 : ℕ)) := by norm_num
    linarith [hcast_abs.1]
  have hhi : (roundNearestEven (y i * (2 : ℝ) ^ (30 : ℕ)) : ℝ) < ((2 ^ 37 : ℤ) : ℝ) := by
    have h1 : ((2 ^ 37 : ℤ) : ℝ) = (2 : ℝ) ^ (37 : ℕ) := by norm_num
    linarith [hcast_abs.2]
  exact ⟨le_of_lt (Int.cast_lt.mp hlo), Int.cast_lt.mp hhi⟩

/-- **Checked Prepared Multimodal Refinement for `ChordVision` (`vision_checked_stack_refinement`):**
Directly instantiates the verified end-to-end v6.6 checked multimodal refinement theorem
(`v66_checked_prepared_multimodal_refinement`) for any completed-span `ChordVision` summary and
fine encoders: ordered text coverage, full stack-wide BitVec 64 non-wraparound, joint logit
causality, bit-exact packed Q30 reversibility, and computable Euclidean paging error certificates. -/
theorem vision_checked_stack_refinement
    {Nraw N H d_h dF V K dK dMem : ℕ} {F P : Type*} [Fintype F]
    [LinearOrder P] [DecidableEq P]
    {mi : Fin Nraw → EventMeta} {mmMeta : Fin N → EventMeta} {mFine : F → EventMeta}
    {srcOf : Fin N → Fin Nraw}
    (hrawSched : ValidSchedule mi) (halign : EventAligned mi mmMeta srcOf)
    (hsched : ValidSchedule mmMeta)
    (visSummaryEnc : (Fin Nraw → ℝ) → Fin N → Fin (H * d_h) → ℝ)
    (hsumSpan : ∀ x y j,
      (∀ i, (mi i).doc = (mmMeta j).doc ∧ (mi i).event = (mmMeta j).event ∧
            (mi i).span = (mmMeta j).span ∧ (mi i).completed = true → x i = y i) →
      visSummaryEnc x j = visSummaryEnc y j)
    (visFineEnc : (Fin Nraw → ℝ) → F → Fin dF → ℝ)
    (hfineSpan : ∀ x y f,
      (∀ i, (mi i).doc = (mFine f).doc ∧ (mi i).event = (mFine f).event ∧
            (mi i).span = (mFine f).span ∧ (mi i).completed = true → x i = y i) →
      visFineEnc x f = visFineEnc y f)
    (εAnc : ℝ) (gAnc : Fin (H * d_h) → ℝ) (Wv0 : Fin (H * d_h) → Fin (H * d_h) → ℝ)
    (hV : V ≤ 16383) (startIdx : ℕ) (cfgs : List (MultiHeadFullMixerV66Config N H d_h))
    (εNormF : ℝ) (gNormF : Fin (H * d_h) → ℝ) (W_head : Fin V → Fin (H * d_h) → ℝ)
    (bucketOf : Sum (Fin N) F → P) (kBudget : ℕ)
    (uFn τFn : Fin K → (Fin (H * d_h) → ℝ) → ℝ) (qProj : Fin K → (Fin (H * d_h) → ℝ) → Fin dK → ℝ)
    (ωRail : Fin K → (Fin (H * d_h) → ℝ) → ℝ) (ωFine : Fin K → (Fin dF → ℝ) → ℝ)
    (kRail : Fin K → (Fin (H * d_h) → ℝ) → Fin dK → ℝ) (kFine : Fin K → (Fin dF → ℝ) → Fin dK → ℝ)
    (vRail : Fin K → (Fin (H * d_h) → ℝ) → Fin dMem → ℝ) (vFine : Fin K → (Fin dF → ℝ) → Fin dMem → ℝ)
    (M : ℝ) (hM : 0 ≤ M)
    (huPos : ∀ head h, 0 < uFn head h) (hτNN : ∀ head h, 0 ≤ τFn head h)
    (hωRPos : ∀ head h, 0 < ωRail head h) (hωFPos : ∀ head f, 0 < ωFine head f)
    (hvRBound : ∀ head h, normSq (vRail head h) ≤ M ^ 2)
    (hvFBound : ∀ head f, normSq (vFine head f) ≤ M ^ 2)
    (fusion : (Fin (H * d_h) → ℝ) → (Fin K → Fin dMem → ℝ) → Fin (H * d_h) → ℝ)
    (wrTerm wkTerm : Fin (H * d_h) → ℝ) (bkTerm : ℝ) (BTerm : Fin 3 → Fin 2 → ℝ) (γTerm : ℝ)
    (rawFeat₁ rawFeat₂ : Fin Nraw → ℝ) (rawTok₁ rawTok₂ : Fin Nraw → ℕ)
    (hbound₁ : ∀ t c, |visSummaryEnc rawFeat₁ t c * (2 : ℝ) ^ (30 : ℕ)| < (2 : ℝ) ^ (62 : ℕ))
    (hbound₂ : ∀ t c, |visSummaryEnc rawFeat₂ t c * (2 : ℝ) ^ (30 : ℕ)| < (2 : ℝ) ^ (62 : ℕ))
    (hvocab₁ : ∀ j, (mmMeta j).isText = true → rawTok₁ (srcOf j) < V)
    (hvocab₂ : ∀ j, (mmMeta j).isText = true → rawTok₂ (srcOf j) < V) :
    let hstem := completedSpanEncoder_local visSummaryEnc hsumSpan
    let inp₁ := prepareMultimodalStream hrawSched halign hsched visSummaryEnc hstem εAnc gAnc Wv0 rawFeat₁ rawTok₁ hV hbound₁ hvocab₁
    let inp₂ := prepareMultimodalStream hrawSched halign hsched visSummaryEnc hstem εAnc gAnc Wv0 rawFeat₂ rawTok₂ hV hbound₂ hvocab₂
    let evalLogits := fun (inp : PreparedMultimodalInput N (H * d_h) V (quantizedPointwiseAnchor εAnc gAnc Wv0))
        (rf : Fin Nraw → ℝ) (t : Fin N) =>
      let Hnorm := checkedPreparedNormMean inp startIdx cfgs εNormF gNormF
      let sem := fun head : Fin K =>
        concreteJointSemanticRead mmMeta mFine (fun _ => Hnorm) visFineEnc bucketOf kBudget
          (uFn head) (τFn head) (qProj head) (ωRail head) (ωFine head)
          (kRail head) (kFine head) (vRail head) (vFine head) rf t
      let extH : ℕ → Fin (H * d_h) → ℝ := fun i => if hi : i < N then Hnorm ⟨i, hi⟩ else 0
      let lexB : Fin V → ℝ := v66DeepBonus wrTerm BTerm γTerm inp.lexical extH
        (fun i => sigmoid (vecDot wkTerm (extH i) + bkTerm)) t.val
      terminalFusedLogits W_head (Hnorm t) sem fusion lexB
    (∀ r : Fin Nraw, (mi r).isText = true → ∃! j : Fin N, (mmMeta j).isText = true ∧ srcOf j = r) ∧
    (CheckedStackInRange inp₁ startIdx cfgs (inp₁.x0q, inp₁.x0q) →
      (∀ t c, (checkedRoundQ30 (inp₁.x0 t c)).toInt = roundNearestEven (inp₁.x0 t c * (2 : ℝ) ^ (30 : ℕ))) ∧
      CheckedStackAllExact inp₁ startIdx cfgs (inp₁.x0q, inp₁.x0q) ∧
      (let uvEnd := seqShearForward startIdx (checkedPreparedFlatLayers inp₁ cfgs) (inp₁.x0q, inp₁.x0q)
       let zInit := (fun t c => (unflattenRail inp₁.x0q t c).toInt, fun t c => (unflattenRail inp₁.x0q t c).toInt)
       let zEnd := exactIntRailAdvance inp₁ startIdx cfgs zInit
       (∀ t c, (unflattenRail uvEnd.1 t c).toInt = zEnd.1 t c) ∧
       (∀ t c, (unflattenRail uvEnd.2 t c).toInt = zEnd.2 t c))) ∧
    (∀ t : Fin N,
      (∀ r : Fin Nraw, Permits (mmMeta t) (mi r) → rawFeat₁ r = rawFeat₂ r ∧ rawTok₁ r = rawTok₂ r) →
      evalLogits inp₁ rawFeat₁ t = evalLogits inp₂ rawFeat₂ t) ∧
    (unpackRailState (packedInvert startIdx (checkedPreparedFlatLayers inp₁ cfgs)
      (packedAdvance startIdx (checkedPreparedFlatLayers inp₁ cfgs)
        (checkedPackInitial inp₁.x0q inp₁.x0q))) = (inp₁.x0q, inp₁.x0q)) ∧
    (∀ (t : Fin N) (head : Fin K),
      let Hnorm := checkedPreparedNormMean inp₁ startIdx cfgs εNormF gNormF
      let R := visibleJointRecords mmMeta mFine t
      let ht := Hnorm t
      let ω : Sum (Fin N) F → ℝ := Sum.elim (fun i => ωRail head (Hnorm i)) (fun f => ωFine head (visFineEnc rawFeat₁ f))
      let k : Sum (Fin N) F → Fin dK → ℝ := Sum.elim (fun i => kRail head (Hnorm i)) (fun f => kFine head (visFineEnc rawFeat₁ f))
      let v : Sum (Fin N) F → Fin dMem → ℝ := Sum.elim (fun i => vRail head (Hnorm i)) (fun f => vFine head (visFineEnc rawFeat₁ f))
      let pages := visiblePageIds R bucketOf
      let pageOf := buildVisiblePageOf R bucketOf ω k v
      let opened := selectTopPages (fun c => pageScoreHi (τFn head ht) (qProj head ht) (pageOf c)) kBudget pages
      let semRead := concreteJointSemanticRead mmMeta mFine (fun _ => Hnorm) visFineEnc bucketOf kBudget
          (uFn head) (τFn head) (qProj head) (ωRail head) (ωFine head)
          (kRail head) (kFine head) (vRail head) (vFine head) rawFeat₁ t
      normSq (vecSub semRead
        (visibleDenseRetrieval R (uFn head ht) ω (fun j => τFn head ht * vecDot (qProj head ht) (k j)) v)) ≤
      min (4 * M ^ 2)
        ((2 * M * pagedTailUncertainty pages opened pageOf (τFn head ht) (qProj head ht) /
          pagedZLowerBound pages opened pageOf (uFn head ht) (τFn head ht) (qProj head ht) ω k) ^ 2)) :=
  v66_checked_prepared_multimodal_refinement hrawSched halign hsched visSummaryEnc hsumSpan
    visFineEnc hfineSpan εAnc gAnc Wv0 hV startIdx cfgs εNormF gNormF W_head bucketOf kBudget
    uFn τFn qProj ωRail ωFine kRail kFine vRail vFine M hM huPos hτNN hωRPos hωFPos
    hvRBound hvFBound fusion wrTerm wkTerm bkTerm BTerm γTerm rawFeat₁ rawFeat₂ rawTok₁ rawTok₂
    hbound₁ hbound₂ hvocab₁ hvocab₂

/-- **Tile-Permutation Dense Equivalence (`tile_permutation_dense_preserved`):**
Permuting fine records (e.g., row-major → `4×4` tile-local order) while transporting `(meta, ω, s, v)`
leaves exact visible dense retrieval completely unchanged (instantiating
`visibleDenseRetrieval_permits_invariant`). -/
theorem tile_permutation_dense_preserved {ι : Type*} {dV : ℕ}
    (U : Finset ι) (e : ι ≃ ι) (qm : EventMeta) (me : ι → EventMeta)
    (u : ℝ) (ω s : ι → ℝ) (v : ι → Fin dV → ℝ) :
    visibleDenseRetrieval ((U.map e.toEmbedding).filter (fun j => Permits qm (me (e.symm j)))) u
        (fun j => ω (e.symm j)) (fun j => s (e.symm j)) (fun j => v (e.symm j)) =
      visibleDenseRetrieval (U.filter (fun i => Permits qm (me i))) u ω s v :=
  visibleDenseRetrieval_permits_invariant U e qm me u ω s v

/-- Four centered regular-simplex vertices in `ℝ⁴`: `u_i = (e_i - 1/4 · 1) / √(3/4)`. -/
noncomputable def simplexVec4 (i : Fin 4) : Fin 4 → ℝ :=
  fun c => ((if c = i then (1 : ℝ) else 0) - 1 / 4) / Real.sqrt (3 / 4)

/-- 8-dimensional unit spatial cell address `k_{r,c} = (u_r ⊕ u_c) / √2` for `4×4` chart grids. -/
noncomputable def chartAddressKey (r c : Fin 4) : Fin 8 → ℝ :=
  fun j =>
    if h : j.val < 4 then simplexVec4 r ⟨j.val, h⟩ / Real.sqrt 2
    else simplexVec4 c ⟨j.val - 4, by have := j.isLt; omega⟩ / Real.sqrt 2

theorem simplexVec4_inner (i j : Fin 4) :
    vecDot (simplexVec4 i) (simplexVec4 j) = if i = j then 1 else -(1 / 3 : ℝ) := by
  unfold vecDot simplexVec4
  have hsq : Real.sqrt (3 / 4 : ℝ) * Real.sqrt (3 / 4 : ℝ) = 3 / 4 :=
    Real.mul_self_sqrt (by norm_num)
  have hfact : ∑ c : Fin 4,
      (((if c = i then (1 : ℝ) else 0) - 1 / 4) / Real.sqrt (3 / 4)) *
      (((if c = j then (1 : ℝ) else 0) - 1 / 4) / Real.sqrt (3 / 4)) =
      (∑ c : Fin 4, ((if c = i then (1 : ℝ) else 0) - 1 / 4) *
        ((if c = j then (1 : ℝ) else 0) - 1 / 4)) / (3 / 4) := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl (fun c _ => ?_)
    rw [div_mul_div_comm, hsq]
  rw [hfact]
  fin_cases i <;> fin_cases j <;> norm_num [Fin.sum_univ_four]

/-- **Exact Centered-Simplex 8D Spatial Similarities (`chart_simplex_inner`):**
For `k_{r,c} = (u_r ⊕ u_c) / √2 ∈ ℝ⁸`:
- Exact cell match `(r₁ = r₂ ∧ c₁ = c₂)`: similarity `= 1`,
- Same row OR same column (6 cells): similarity `= 1/3`,
- Neither row nor column (9 cells): similarity `= -1/3`. -/
theorem chart_simplex_inner (r₁ c₁ r₂ c₂ : Fin 4) :
    vecDot (chartAddressKey r₁ c₁) (chartAddressKey r₂ c₂) =
      if r₁ = r₂ ∧ c₁ = c₂ then 1
      else if r₁ = r₂ ∨ c₁ = c₂ then 1 / 3
      else -(1 / 3 : ℝ) := by
  have hsplit : vecDot (chartAddressKey r₁ c₁) (chartAddressKey r₂ c₂) =
      (vecDot (simplexVec4 r₁) (simplexVec4 r₂) + vecDot (simplexVec4 c₁) (simplexVec4 c₂)) / 2 := by
    unfold vecDot chartAddressKey
    have hsq2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
    simp only [Fin.sum_univ_eight, Fin.sum_univ_four, Fin.val_zero, Fin.val_one, Fin.val_two]
    have hdiv : ∀ a b : ℝ, (a / Real.sqrt 2) * (b / Real.sqrt 2) = (a * b) / 2 := fun a b => by
      rw [div_mul_div_comm, hsq2]
    norm_num [hdiv]
    ring
  rw [hsplit, simplexVec4_inner, simplexVec4_inner]
  by_cases hr : r₁ = r₂ <;> by_cases hc : c₁ = c₂ <;> simp [hr, hc] <;> norm_num

/-- **Exact Target-Cell Softmax Mass of 8D Centered-Simplex Addressing (`chart_simplex_mass`):**
Across all `16` tiles (`Fin 4 × Fin 4`) with `16` patches per tile (`256` patches total) and
matching query `q = chartAddressKey r₀ c₀`, the exact target-cell probability mass equals
`1 / (1 + 6 exp(-2τ/3) + 9 exp(-4τ/3))`. -/
theorem chart_simplex_mass (r₀ c₀ : Fin 4) (τ : ℝ) :
    let w : Fin 4 × Fin 4 → ℝ := fun rc =>
      16 * Real.exp (τ * vecDot (chartAddressKey r₀ c₀) (chartAddressKey rc.1 rc.2))
    w (r₀, c₀) / (∑ rc : Fin 4 × Fin 4, w rc) =
      1 / (1 + 6 * Real.exp (-(2 * τ / 3)) + 9 * Real.exp (-(4 * τ / 3))) := by
  dsimp only
  have hsum : ∑ rc : Fin 4 × Fin 4,
      16 * Real.exp (τ * vecDot (chartAddressKey r₀ c₀) (chartAddressKey rc.1 rc.2)) =
      16 * Real.exp τ * (1 + 6 * Real.exp (-(2 * τ / 3)) + 9 * Real.exp (-(4 * τ / 3))) := by
    have h1D : ∀ a : Fin 4,
        ∑ b : Fin 4, Real.exp (τ / 2 * vecDot (simplexVec4 a) (simplexVec4 b)) =
          Real.exp (τ / 2) * (1 + 3 * Real.exp (-(2 * τ / 3))) := by
      intro a
      simp_rw [simplexVec4_inner]
      have hconst : ∀ b : Fin 4,
          Real.exp (τ / 2 * (if a = b then 1 else -(1 / 3 : ℝ))) =
            if b = a then Real.exp (τ / 2) else Real.exp (τ / 2) * Real.exp (-(2 * τ / 3)) := by
        intro b
        by_cases h : b = a
        · subst h; simp
        · have h' : a ≠ b := Ne.symm h
          simp only [h, h', ↓reduceIte, ← Real.exp_add]
          congr 1; ring
      simp_rw [hconst]
      have hsplit : ∑ b : Fin 4,
          (if b = a then Real.exp (τ / 2) else Real.exp (τ / 2) * Real.exp (-(2 * τ / 3))) =
          Real.exp (τ / 2) + 3 * (Real.exp (τ / 2) * Real.exp (-(2 * τ / 3))) := by
        have hrew : ∀ b : Fin 4,
            (if b = a then Real.exp (τ / 2) else Real.exp (τ / 2) * Real.exp (-(2 * τ / 3))) =
              Real.exp (τ / 2) * Real.exp (-(2 * τ / 3)) +
              if b = a then Real.exp (τ / 2) - Real.exp (τ / 2) * Real.exp (-(2 * τ / 3)) else 0 := by
          intro b; by_cases h : b = a <;> simp [h]
        simp_rw [hrew, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
        simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte, nsmul_eq_mul, Nat.cast_ofNat]
        ring
      rw [hsplit]; ring
    have hsplit_dot : ∀ r c : Fin 4,
        vecDot (chartAddressKey r₀ c₀) (chartAddressKey r c) =
          (vecDot (simplexVec4 r₀) (simplexVec4 r) + vecDot (simplexVec4 c₀) (simplexVec4 c)) / 2 := by
      intro r c
      rw [chart_simplex_inner, simplexVec4_inner, simplexVec4_inner]
      by_cases hr : r₀ = r <;> by_cases hc : c₀ = c <;> simp [hr, hc] <;> norm_num
    rw [Fintype.sum_prod_type]
    calc ∑ r : Fin 4, ∑ c : Fin 4,
          16 * Real.exp (τ * vecDot (chartAddressKey r₀ c₀) (chartAddressKey r c))
        = 16 * ∑ r : Fin 4, Real.exp (τ / 2 * vecDot (simplexVec4 r₀) (simplexVec4 r)) *
            ∑ c : Fin 4, Real.exp (τ / 2 * vecDot (simplexVec4 c₀) (simplexVec4 c)) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun r _ => ?_)
          rw [Finset.mul_sum, Finset.mul_sum]
          refine Finset.sum_congr rfl (fun c _ => ?_)
          rw [hsplit_dot r c, ← Real.exp_add]
          congr 2; ring
      _ = 16 * (Real.exp (τ / 2) * (1 + 3 * Real.exp (-(2 * τ / 3)))) *
            (Real.exp (τ / 2) * (1 + 3 * Real.exp (-(2 * τ / 3)))) := by
          simp_rw [h1D c₀, ← Finset.sum_mul, h1D r₀]
          ring
      _ = 16 * Real.exp τ * (1 + 6 * Real.exp (-(2 * τ / 3)) + 9 * Real.exp (-(4 * τ / 3))) := by
          have he1 : Real.exp (τ / 2) * Real.exp (τ / 2) = Real.exp τ := by
            rw [← Real.exp_add]; congr 1; ring
          have he2 : Real.exp (-(2 * τ / 3)) * Real.exp (-(2 * τ / 3)) = Real.exp (-(4 * τ / 3)) := by
            rw [← Real.exp_add]; congr 1; ring
          calc 16 * (Real.exp (τ / 2) * (1 + 3 * Real.exp (-(2 * τ / 3)))) *
                (Real.exp (τ / 2) * (1 + 3 * Real.exp (-(2 * τ / 3))))
              = 16 * (Real.exp (τ / 2) * Real.exp (τ / 2)) *
                  (1 + 6 * Real.exp (-(2 * τ / 3)) + 9 * (Real.exp (-(2 * τ / 3)) * Real.exp (-(2 * τ / 3)))) := by ring
            _ = _ := by rw [he1, he2]
  have hnum : 16 * Real.exp (τ * vecDot (chartAddressKey r₀ c₀) (chartAddressKey r₀ c₀)) =
      16 * Real.exp τ := by
    rw [chart_simplex_inner]; simp
  rw [hnum, hsum]
  have hpos : 16 * Real.exp τ ≠ 0 := ne_of_gt (mul_pos (by norm_num) (Real.exp_pos τ))
  have hden : 1 + 6 * Real.exp (-(2 * τ / 3)) + 9 * Real.exp (-(4 * τ / 3)) ≠ 0 :=
    ne_of_gt (by positivity)
  field_simp [hpos, hden]

/-- **Tile-Constant Keys Have Exact Zero Ball Radius (`tile_constant_key_zero_radius`):**
Whenever all records inside a nonempty tile `S` share an identical key `k₀` (as in a `V8` coarse
spatial-address read), `buildPageOf S ω k v` has `ballRadius = 0` identically. -/
theorem tile_constant_key_zero_radius {ι : Type*} {dK dV : ℕ}
    {S : Finset ι} (hS : S.Nonempty) {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hω : ∀ i ∈ S, 0 < ω i) {k₀ : Fin dK → ℝ} (hconst : ∀ i ∈ S, k i = k₀) :
    (buildPageOf S ω k v).ballRadius = 0 := by
  have hWpos : 0 < ∑ j ∈ S, ω j := Finset.sum_pos hω hS
  have hkBar : (buildPageOf S ω k v).kBar = k₀ := by
    funext r
    unfold buildPageOf
    dsimp only
    have hsum : ∑ j ∈ S, ω j * k j r = (∑ j ∈ S, ω j) * k₀ r := by
      rw [Finset.sum_mul]
      exact Finset.sum_congr rfl (fun j hj => by rw [hconst j hj])
    rw [hsum, mul_div_cancel_left₀ _ (ne_of_gt hWpos)]
  have hR_eq : (buildPageOf S ω k v).ballRadius =
      Real.sqrt (S.sup' hS (fun i => normSq (vecSub (k i) (buildPageOf S ω k v).kBar))) := by
    simp [buildPageOf, hS]
  rw [hR_eq, hkBar]
  have hsup0 : S.sup' hS (fun i => normSq (vecSub (k i) k₀)) = 0 := by
    apply le_antisymm
    · refine Finset.sup'_le hS _ (fun i hi => ?_)
      rw [hconst i hi]; simp [vecSub, normSq]
    · obtain ⟨i0, hi0⟩ := hS
      exact (normSq_nonneg _).trans (Finset.le_sup' (f := fun i => normSq (vecSub (k i) k₀)) hi0)
  rw [hsup0, Real.sqrt_zero]

/-- **Zero-Radius Tile-Local Paged Retrieval Is Exact Over `ℝ` (`tile_zero_radius_paged_exact`):**
If every unopened page in a partition uses tile-constant keys (`V8` coarse spatial read), then
tail uncertainty is identically `0` and paged retrieval equals exact dense retrieval over `ℝ`. -/
theorem tile_zero_radius_paged_exact {ι P : Type*} [DecidableEq ι] [DecidableEq P] {dK dV : ℕ}
    {Rset : Finset ι} {pages opened : Finset P} {S_of : P → Finset ι}
    {u τ M : ℝ} (q : Fin dK → ℝ) {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hS : ∀ c ∈ pages, (S_of c).Nonempty)
    (hω : ∀ c ∈ pages, ∀ i ∈ S_of c, 0 < ω i)
    (hpart : PagePartition Rset pages (fun c => buildPageOf (S_of c) ω k v) ω k v)
    (hsub : opened ⊆ pages) (hu : 0 < u) (hτ : 0 ≤ τ) (hM : 0 ≤ M)
    (hv : ∀ j ∈ Rset, normSq (v j) ≤ M ^ 2)
    (hconst : ∀ c ∈ pages \ opened, ∃ k₀, ∀ i ∈ S_of c, k i = k₀) :
    let pageOf := fun c => buildPageOf (S_of c) ω k v
    pagedTailUncertainty pages opened pageOf τ q = 0 ∧
      pagedRetrieval pages opened pageOf u τ q ω k v =
        visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (k j)) v := by
  refine paged_zero_radius_exact q hpart hsub hu hτ hM hv (fun c hc => ?_)
  obtain ⟨k₀, hk₀⟩ := hconst c hc
  have hcp : c ∈ pages := (Finset.mem_sdiff.mp hc).1
  exact tile_constant_key_zero_radius (hS c hcp) (hω c hcp) hk₀

/-- **Intra-Page Score-Gap & Normalized Attention-Weight Ratio Trade-Off (`page_resolution_tradeoff`):**
For any valid page `p` with score radius `Δ = τ ‖q‖₂ R_p`:
1. Any two records `i, j ∈ p` have score gap `|s_i − s_j| ≤ 2 Δ`.
2. For any positive normalizer `Z > 0`, the normalized softmax attention-weight ratio satisfies
   `p_i / p_j = (ω_i / ω_j) exp(s_i − s_j) ≤ (ω_i / ω_j) exp(2 Δ)`.
3. Under equal priors `ω_i = ω_j` and the sharp informative threshold `Δ < log (1 + √2)`, the
   normalized intra-page attention-weight ratio is strictly bounded by `3 + 2 √2 ≈ 5.828`
   (i.e. tightening a single page's key radius directly limits its internal exponential selectivity). -/
theorem page_resolution_tradeoff {ι : Type*} {dK dV : ℕ}
    {p : SemanticPage ι dK dV} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) {τ : ℝ} (hτ : 0 ≤ τ) (q : Fin dK → ℝ) :
    let Δ := τ * Real.sqrt (normSq q) * p.ballRadius
    (∀ i ∈ p.members, ∀ j ∈ p.members,
      |τ * vecDot q (k i) - τ * vecDot q (k j)| ≤ 2 * Δ) ∧
    (∀ {Z : ℝ}, 0 < Z → ∀ i ∈ p.members, ∀ j ∈ p.members,
      ((ω i * Real.exp (τ * vecDot q (k i))) / Z) /
        ((ω j * Real.exp (τ * vecDot q (k j))) / Z) ≤ (ω i / ω j) * Real.exp (2 * Δ)) ∧
    (Δ < Real.log (1 + Real.sqrt 2) → ∀ {Z : ℝ}, 0 < Z → ∀ i ∈ p.members, ∀ j ∈ p.members,
      ω i = ω j →
      ((ω i * Real.exp (τ * vecDot q (k i))) / Z) /
        ((ω j * Real.exp (τ * vecDot q (k j))) / Z) < 3 + 2 * Real.sqrt 2) := by
  dsimp only
  set Δ := τ * Real.sqrt (normSq q) * p.ballRadius
  have hgap : ∀ i ∈ p.members, ∀ j ∈ p.members,
      |τ * vecDot q (k i) - τ * vecDot q (k j)| ≤ 2 * Δ := by
    intro i hi j hj
    have hdiff : τ * vecDot q (k i) - τ * vecDot q (k j) =
        τ * vecDot q (vecSub (k i) (k j)) := by
      unfold vecDot vecSub
      rw [← mul_sub, ← Finset.sum_sub_distrib]
      congr 1
      refine Finset.sum_congr rfl (fun c _ => by ring)
    rw [hdiff, abs_mul, abs_of_nonneg hτ]
    have hcs : |vecDot q (vecSub (k i) (k j))| ≤
        Real.sqrt (normSq q) * Real.sqrt (normSq (vecSub (k i) (k j))) := by
      have hsq := vecDot_sq_le_normSq_mul q (vecSub (k i) (k j))
      calc |vecDot q (vecSub (k i) (k j))|
          = Real.sqrt (vecDot q (vecSub (k i) (k j)) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
        _ ≤ Real.sqrt (normSq q * normSq (vecSub (k i) (k j))) := Real.sqrt_le_sqrt hsq
        _ = Real.sqrt (normSq q) * Real.sqrt (normSq (vecSub (k i) (k j))) :=
            Real.sqrt_mul (normSq_nonneg _) _
    have hdist : Real.sqrt (normSq (vecSub (k i) (k j))) ≤ 2 * p.ballRadius := by
      have htri := sqrt_normSq_sub_triangle (k i) p.kBar (k j)
      have h1 : Real.sqrt (normSq (vecSub (k i) p.kBar)) ≤ p.ballRadius := by
        calc Real.sqrt (normSq (vecSub (k i) p.kBar))
            ≤ Real.sqrt (p.ballRadius ^ 2) := Real.sqrt_le_sqrt (hp.ball_cover i hi)
          _ = p.ballRadius := Real.sqrt_sq hp.R_nonneg
      have h2 : Real.sqrt (normSq (vecSub p.kBar (k j))) ≤ p.ballRadius := by
        have hsym : normSq (vecSub p.kBar (k j)) = normSq (vecSub (k j) p.kBar) := by
          unfold normSq vecSub
          refine Finset.sum_congr rfl (fun c _ => by ring)
        rw [hsym]
        calc Real.sqrt (normSq (vecSub (k j) p.kBar))
            ≤ Real.sqrt (p.ballRadius ^ 2) := Real.sqrt_le_sqrt (hp.ball_cover j hj)
          _ = p.ballRadius := Real.sqrt_sq hp.R_nonneg
      linarith
    calc τ * |vecDot q (vecSub (k i) (k j))|
        ≤ τ * (Real.sqrt (normSq q) * Real.sqrt (normSq (vecSub (k i) (k j)))) :=
          mul_le_mul_of_nonneg_left hcs hτ
      _ ≤ τ * (Real.sqrt (normSq q) * (2 * p.ballRadius)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hdist (Real.sqrt_nonneg _)) hτ
      _ = 2 * Δ := by dsimp only [Δ]; ring
  have hratio : ∀ {Z : ℝ}, 0 < Z → ∀ i ∈ p.members, ∀ j ∈ p.members,
      ((ω i * Real.exp (τ * vecDot q (k i))) / Z) /
        ((ω j * Real.exp (τ * vecDot q (k j))) / Z) ≤ (ω i / ω j) * Real.exp (2 * Δ) := by
    intro Z hZ i hi j hj
    have hwi : 0 < ω i := hp.prior_pos i hi
    have hwj : 0 < ω j := hp.prior_pos j hj
    have heq : ((ω i * Real.exp (τ * vecDot q (k i))) / Z) /
        ((ω j * Real.exp (τ * vecDot q (k j))) / Z) =
        (ω i / ω j) * Real.exp (τ * vecDot q (k i) - τ * vecDot q (k j)) := by
      rw [Real.exp_sub]
      field_simp [ne_of_gt hZ, ne_of_gt hwj, ne_of_gt (Real.exp_pos (τ * vecDot q (k j)))]
    rw [heq]
    exact mul_le_mul_of_nonneg_left
      (Real.exp_le_exp.mpr ((le_abs_self _).trans (hgap i hi j hj)))
      (div_nonneg (le_of_lt hwi) (le_of_lt hwj))
  refine ⟨hgap, hratio, ?_⟩
  intro hΔ Z hZ i hi j hj heqw
  have hpos : 0 < 1 + Real.sqrt 2 := by positivity
  have hexp : Real.exp Δ < 1 + Real.sqrt 2 := by
    calc Real.exp Δ < Real.exp (Real.log (1 + Real.sqrt 2)) := Real.exp_lt_exp.mpr hΔ
      _ = 1 + Real.sqrt 2 := Real.exp_log hpos
  have hsq2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have h2Δ : Real.exp (2 * Δ) = (Real.exp Δ) ^ 2 := by
    rw [show 2 * Δ = Δ + Δ by ring, Real.exp_add, sq]
  have hlt : Real.exp (2 * Δ) < 3 + 2 * Real.sqrt 2 := by
    rw [h2Δ]
    have hlt2 : (Real.exp Δ) ^ 2 < (1 + Real.sqrt 2) ^ 2 :=
      sq_lt_sq' (by linarith [Real.exp_pos Δ]) hexp
    nlinarith
  have hr := hratio hZ i hi j hj
  have hwi_eq : ω i / ω j = 1 := by rw [heqw, div_self (ne_of_gt (hp.prior_pos j hj))]
  rw [hwi_eq, one_mul] at hr
  exact lt_of_le_of_lt hr hlt

/-- **Fixed-Key Paging Refinement Monotonicity (`fixed_key_paging_refinement_monotone`):**
Within a fixed valid page partition over a common key space `k`:
1. Expanding opened pages `opened₁ ⊆ opened₂ ⊆ pages` weakly decreases `pagedTailUncertainty`.
2. Expanding `opened₁ ⊆ opened₂ ⊆ pages` weakly increases `pagedZLowerBound`.
3. Whenever `2 M E_tail(opened₂) / Z_lb(opened₂) ≤ ε`, retrieval error is at most `ε`.
4. Opening all pages recovers exact dense retrieval with `0` error. -/
theorem fixed_key_paging_refinement_monotone {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV : ℕ} {Rset : Finset ι} {pages opened₁ opened₂ : Finset P}
    {pageOf : P → SemanticPage ι dK dV} {u τ M ε : ℝ} (q : Fin dK → ℝ)
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition Rset pages pageOf ω k v)
    (h12 : opened₁ ⊆ opened₂) (h2p : opened₂ ⊆ pages)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hM : 0 ≤ M) (hε : 0 ≤ ε)
    (hv : ∀ j ∈ Rset, normSq (v j) ≤ M ^ 2) :
    pagedTailUncertainty pages opened₂ pageOf τ q ≤
      pagedTailUncertainty pages opened₁ pageOf τ q ∧
    pagedZLowerBound pages opened₁ pageOf u τ q ω k ≤
      pagedZLowerBound pages opened₂ pageOf u τ q ω k ∧
    (2 * M * pagedTailUncertainty pages opened₂ pageOf τ q /
        pagedZLowerBound pages opened₂ pageOf u τ q ω k ≤ ε →
      Real.sqrt (normSq (vecSub
        (pagedRetrieval pages opened₂ pageOf u τ q ω k v)
        (visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (k j)) v))) ≤ ε) ∧
    pagedRetrieval pages pages pageOf u τ q ω k v =
      visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (k j)) v := by
  have hsdiff_sub : pages \ opened₂ ⊆ pages \ opened₁ :=
    Finset.sdiff_subset_sdiff (Finset.Subset.refl _) h12
  have htail_term_nn : ∀ c ∈ pages,
      0 ≤ (pageOf c).W * (Real.exp (pageScoreHi τ q (pageOf c)) -
        pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
          (pageCentroidScore τ q (pageOf c))) := by
    intro c hc
    have hvc := hpart.valid c hc
    have hmem_ne : (pageOf c).members.Nonempty := by
      by_contra hempty
      rw [Finset.not_nonempty_iff_eq_empty] at hempty
      have hW0 : (pageOf c).W = 0 := by rw [hvc.W_eq, hempty, Finset.sum_empty]
      linarith [hvc.W_pos]
    obtain ⟨j0, hj0⟩ := hmem_ne
    have hint := page_score_in_interval hvc hτ q hj0
    have hlo_hi : pageScoreLo τ q (pageOf c) ≤ pageScoreHi τ q (pageOf c) := hint.1.trans hint.2
    have hdiff_nn : 0 ≤ Real.exp (pageScoreHi τ q (pageOf c)) -
        pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
          (pageCentroidScore τ q (pageOf c)) := by
      rw [exp_sub_pagedProxy_eq_max]
      have hhalf : 0 ≤ (Real.exp (pageScoreHi τ q (pageOf c)) - Real.exp (pageScoreLo τ q (pageOf c))) / 2 := by
        linarith [Real.exp_le_exp.mpr hlo_hi]
      exact hhalf.trans (le_max_left _ _)
    exact mul_nonneg (le_of_lt hvc.W_pos) hdiff_nn
  have htail_mono : pagedTailUncertainty pages opened₂ pageOf τ q ≤
      pagedTailUncertainty pages opened₁ pageOf τ q := by
    unfold pagedTailUncertainty
    refine Finset.sum_le_sum_of_subset_of_nonneg hsdiff_sub (fun c hc _ => ?_)
    exact htail_term_nn c (Finset.mem_sdiff.mp hc).1
  have hZ_mono : pagedZLowerBound pages opened₁ pageOf u τ q ω k ≤
      pagedZLowerBound pages opened₂ pageOf u τ q ω k := by
    let diff := opened₂ \ opened₁
    have hdisj1 : Disjoint opened₁ diff := disjoint_sdiff_self_right
    have hunion1 : opened₁ ∪ diff = opened₂ := Finset.union_sdiff_of_subset h12
    have hdisj2 : Disjoint (pages \ opened₂) diff := by
      rw [Finset.disjoint_left]
      intro c hc1 hc2
      exact (Finset.mem_sdiff.mp hc1).2 (Finset.mem_sdiff.mp hc2).1
    have hunion2 : (pages \ opened₂) ∪ diff = pages \ opened₁ := by
      ext c
      simp only [diff, Finset.mem_union, Finset.mem_sdiff]
      constructor
      · rintro (⟨h1, hnot2⟩ | ⟨h2, h3⟩)
        · exact ⟨h1, fun h => hnot2 (h12 h)⟩
        · exact ⟨h2p h2, h3⟩
      · rintro ⟨h1, h2⟩
        by_cases h3 : c ∈ opened₂
        · exact Or.inr ⟨h3, h2⟩
        · exact Or.inl ⟨h1, h3⟩
    unfold pagedZLowerBound
    rw [← hunion1, ← hunion2, Finset.sum_union hdisj1, Finset.sum_union hdisj2, hunion1]
    have hjensen_diff : ∀ c ∈ diff,
        (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c)) ≤
          ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) := by
      intro c hc
      have hcp : c ∈ pages := h2p (Finset.mem_sdiff.mp hc).1
      exact page_weighted_jensen_exp (hpart.valid c hcp) τ q
    have hsum_jensen := Finset.sum_le_sum hjensen_diff
    linarith
  have hcert_stop : 2 * M * pagedTailUncertainty pages opened₂ pageOf τ q /
        pagedZLowerBound pages opened₂ pageOf u τ q ω k ≤ ε →
      Real.sqrt (normSq (vecSub
        (pagedRetrieval pages opened₂ pageOf u τ q ω k v)
        (visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (k j)) v))) ≤ ε := by
    intro htol
    have herr := paged_euclidean_error_cert (q := q) hpart h2p hu hτ hM hv
    have hbound := herr.trans (min_le_right _ _)
    calc Real.sqrt (normSq (vecSub
          (pagedRetrieval pages opened₂ pageOf u τ q ω k v)
          (visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (k j)) v)))
        ≤ Real.sqrt ((2 * M * pagedTailUncertainty pages opened₂ pageOf τ q /
            pagedZLowerBound pages opened₂ pageOf u τ q ω k) ^ 2) := Real.sqrt_le_sqrt hbound
      _ ≤ Real.sqrt (ε ^ 2) := by
          apply Real.sqrt_le_sqrt
          have hnn : 0 ≤ 2 * M * pagedTailUncertainty pages opened₂ pageOf τ q /
              pagedZLowerBound pages opened₂ pageOf u τ q ω k := by
            have hZpos : 0 < pagedZLowerBound pages opened₂ pageOf u τ q ω k :=
              lt_of_lt_of_le hu (pagedZLowerBound_bounds hpart h2p).1
            have hE_nn : 0 ≤ pagedTailUncertainty pages opened₂ pageOf τ q := by
              unfold pagedTailUncertainty
              exact Finset.sum_nonneg (fun c hc => htail_term_nn c (Finset.mem_sdiff.mp hc).1)
            exact div_nonneg (mul_nonneg (mul_nonneg (by norm_num) hM) hE_nn) (le_of_lt hZpos)
          exact pow_le_pow_left₀ hnn htol 2
      _ = ε := Real.sqrt_sq hε
  have hfull : pagedRetrieval pages pages pageOf u τ q ω k v =
      visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (k j)) v :=
    (paged_zero_radius_exact q hpart (Finset.Subset.refl pages) hu hτ hM hv
      (fun c hc => by simp at hc)).2
  exact ⟨htail_mono, hZ_mono, hcert_stop, hfull⟩

/-! #### Cross-Tier `V8 → V7` Discrepancy Certificate & True Three-Tier Adaptive Visual Hierarchy -/

/-- Cross-tier midpoint proxy weight for an unopened coarse `V8` tile with coarse key `kV8`,
cross-tier key discrepancy `δ ≥ max_{i ∈ S} ‖k_V7(i) - kV8‖₂`, and score radius `Δ = τ ‖q‖₂ δ`. -/
noncomputable def crossTierMidProxy {dK : ℕ} (τ : ℝ) (q kV8 : Fin dK → ℝ) (δ : ℝ) : ℝ :=
  let m := τ * vecDot q kV8
  let Δ := τ * Real.sqrt (normSq q) * δ
  (Real.exp (m - Δ) + Real.exp (m + Δ)) / 2

/-- Cross-tier half-width tail factor `W_c · (exp(m_V8 + Δ_c) - exp(m_V8 - Δ_c)) / 2` measuring
the maximum weight discrepancy between evaluating tile `c` at coarse key `k_V8` vs exact fine keys `k_V7`. -/
noncomputable def crossTierTail {ι P : Type*} [DecidableEq P] {dK : ℕ}
    (tiles opened : Finset P) (SOf : P → Finset ι) (ω : ι → ℝ)
    (kV8 : P → Fin dK → ℝ) (δ : P → ℝ) (τ : ℝ) (q : Fin dK → ℝ) : ℝ :=
  ∑ c ∈ tiles \ opened,
    (∑ j ∈ SOf c, ω j) *
      ((Real.exp (τ * vecDot q (kV8 c) + τ * Real.sqrt (normSq q) * δ c) -
        Real.exp (τ * vecDot q (kV8 c) - τ * Real.sqrt (normSq q) * δ c)) / 2)

/-- Conservative cross-tier denominator lower bound `Z_lb^{cross}` using `exp(m_V8 - Δ_c)` on
unopened coarse tiles (valid for ANY coarse key `k_V8`, without requiring `k_V8` to be the `V7` centroid!). -/
noncomputable def crossTierZLower {ι P : Type*} [DecidableEq P] {dK : ℕ}
    (tiles opened : Finset P) (SOf : P → Finset ι) (ω : ι → ℝ)
    (kV7 : ι → Fin dK → ℝ) (kV8 : P → Fin dK → ℝ) (δ : P → ℝ) (u τ : ℝ) (q : Fin dK → ℝ) : ℝ :=
  u + (∑ c ∈ opened, ∑ j ∈ SOf c, ω j * Real.exp (τ * vecDot q (kV7 j))) +
    ∑ c ∈ tiles \ opened,
      (∑ j ∈ SOf c, ω j) * Real.exp (τ * vecDot q (kV8 c) - τ * Real.sqrt (normSq q) * δ c)

/-- Cross-tier retrieval evaluating opened tiles with exact fine `V7` keys `k_V7` and unopened
tiles using their coarse `V8` surrogate key `k_V8` with midpoint proxy `crossTierMidProxy`. -/
noncomputable def crossTierRetrieval {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (tiles opened : Finset P) (SOf : P → Finset ι) (ω : ι → ℝ)
    (kV7 : ι → Fin dK → ℝ) (kV8 : P → Fin dK → ℝ) (δ : P → ℝ)
    (v : ι → Fin dV → ℝ) (u τ : ℝ) (q : Fin dK → ℝ) : Fin dV → ℝ :=
  let Z := u + (∑ c ∈ opened, ∑ j ∈ SOf c, ω j * Real.exp (τ * vecDot q (kV7 j))) +
    ∑ c ∈ tiles \ opened, (∑ j ∈ SOf c, ω j) * crossTierMidProxy τ q (kV8 c) (δ c)
  fun r =>
    ((∑ c ∈ opened, ∑ j ∈ SOf c, ω j * Real.exp (τ * vecDot q (kV7 j)) * v j r) +
      ∑ c ∈ tiles \ opened, crossTierMidProxy τ q (kV8 c) (δ c) * (∑ j ∈ SOf c, ω j * v j r)) / Z

/-- **Cross-Tier `V8 → V7` Discrepancy Error Certificate (`cross_tier_v8_to_v7_discrepancy_cert`):**
Even when Tier 1 (`V8`) evaluates unopened tiles using independent coarse spatial keys `k_V8 c`
(NOT equal to the `V7` keys or `V7` centroids!), bounding the cross-tier key discrepancy
`‖k_V7(i) - k_V8(c)‖₂ ≤ δ_c` certifies the exact Euclidean error against the SINGLE fine `V7`
target `y_V7 = visibleDenseRetrieval Rset u ω (τ ⟨q, k_V7 ·⟩) v`:
`‖y_cross(opened) − y_V7‖₂ ≤ 2 M E_tail^{cross}(opened) / Z_lb^{cross}(opened)`!
In particular, if `k_V7` differs from `k_V8` on any unopened tile (`δ_c > 0`, `τ ‖q‖₂ > 0`),
`E_tail^{cross} > 0`, ruling out zero-radius false early stopping. -/
theorem cross_tier_v8_to_v7_discrepancy_cert {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV : ℕ} {Rset : Finset ι} {tiles opened : Finset P} {SOf : P → Finset ι}
    {ω : ι → ℝ} {kV7 : ι → Fin dK → ℝ} {kV8 : P → Fin dK → ℝ} {δ : P → ℝ} {v : ι → Fin dV → ℝ}
    {u τ M : ℝ} (q : Fin dK → ℝ)
    (hcover : tiles.biUnion SOf = Rset)
    (hdisj : Set.PairwiseDisjoint (tiles : Set P) SOf)
    (hsub : opened ⊆ tiles)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hM : 0 ≤ M)
    (hω : ∀ j ∈ Rset, 0 < ω j)
    (hv : ∀ j ∈ Rset, normSq (v j) ≤ M ^ 2)
    (hδ_nn : ∀ c ∈ tiles \ opened, 0 ≤ δ c)
    (hδ_cov : ∀ c ∈ tiles \ opened, ∀ j ∈ SOf c, normSq (vecSub (kV7 j) (kV8 c)) ≤ (δ c) ^ 2) :
    0 < crossTierZLower tiles opened SOf ω kV7 kV8 δ u τ q ∧
    crossTierZLower tiles opened SOf ω kV7 kV8 δ u τ q ≤
      visibleDenseZ Rset u ω (fun j => τ * vecDot q (kV7 j)) ∧
    Real.sqrt (normSq (vecSub
      (crossTierRetrieval tiles opened SOf ω kV7 kV8 δ v u τ q)
      (visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (kV7 j)) v))) ≤
      2 * M * crossTierTail tiles opened SOf ω kV8 δ τ q /
        visibleDenseZ Rset u ω (fun j => τ * vecDot q (kV7 j)) ∧
    Real.sqrt (normSq (vecSub
      (crossTierRetrieval tiles opened SOf ω kV7 kV8 δ v u τ q)
      (visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (kV7 j)) v))) ≤
      2 * M * crossTierTail tiles opened SOf ω kV8 δ τ q /
        crossTierZLower tiles opened SOf ω kV7 kV8 δ u τ q := by
  have hmemR : ∀ c ∈ tiles, ∀ j ∈ SOf c, j ∈ Rset := by
    intro c hc j hj
    rw [← hcover]; exact Finset.mem_biUnion.mpr ⟨c, hc, hj⟩
  have hpart_split : ∀ (f : ι → ℝ),
      ∑ j ∈ Rset, f j = (∑ c ∈ opened, ∑ j ∈ SOf c, f j) +
        ∑ c ∈ tiles \ opened, ∑ j ∈ SOf c, f j := by
    intro f
    rw [← hcover, Finset.sum_biUnion hdisj, ← Finset.sum_union disjoint_sdiff_self_right,
        Finset.union_sdiff_of_subset hsub]
  have hscore_band : ∀ c ∈ tiles \ opened, ∀ j ∈ SOf c,
      τ * vecDot q (kV8 c) - τ * Real.sqrt (normSq q) * δ c ≤ τ * vecDot q (kV7 j) ∧
      τ * vecDot q (kV7 j) ≤ τ * vecDot q (kV8 c) + τ * Real.sqrt (normSq q) * δ c := by
    intro c hc j hj
    have hdiff : τ * vecDot q (kV7 j) - τ * vecDot q (kV8 c) =
        τ * vecDot q (vecSub (kV7 j) (kV8 c)) := by
      unfold vecDot vecSub; rw [← mul_sub, ← Finset.sum_sub_distrib]
      congr 1; refine Finset.sum_congr rfl (fun r _ => by ring)
    have hcs : |vecDot q (vecSub (kV7 j) (kV8 c))| ≤
        Real.sqrt (normSq q) * Real.sqrt (normSq (vecSub (kV7 j) (kV8 c))) := by
      have hsq := vecDot_sq_le_normSq_mul q (vecSub (kV7 j) (kV8 c))
      calc |vecDot q (vecSub (kV7 j) (kV8 c))|
          = Real.sqrt (vecDot q (vecSub (kV7 j) (kV8 c)) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
        _ ≤ Real.sqrt (normSq q * normSq (vecSub (kV7 j) (kV8 c))) := Real.sqrt_le_sqrt hsq
        _ = Real.sqrt (normSq q) * Real.sqrt (normSq (vecSub (kV7 j) (kV8 c))) :=
            Real.sqrt_mul (normSq_nonneg _) _
    have hrad : Real.sqrt (normSq (vecSub (kV7 j) (kV8 c))) ≤ δ c := by
      calc Real.sqrt (normSq (vecSub (kV7 j) (kV8 c)))
          ≤ Real.sqrt ((δ c) ^ 2) := Real.sqrt_le_sqrt (hδ_cov c hc j hj)
        _ = δ c := Real.sqrt_sq (hδ_nn c hc)
    have habs : |τ * vecDot q (kV7 j) - τ * vecDot q (kV8 c)| ≤ τ * Real.sqrt (normSq q) * δ c := by
      rw [hdiff, abs_mul, abs_of_nonneg hτ]
      calc τ * |vecDot q (vecSub (kV7 j) (kV8 c))|
          ≤ τ * (Real.sqrt (normSq q) * Real.sqrt (normSq (vecSub (kV7 j) (kV8 c)))) :=
            mul_le_mul_of_nonneg_left hcs hτ
        _ ≤ τ * (Real.sqrt (normSq q) * δ c) :=
            mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hrad (Real.sqrt_nonneg _)) hτ
        _ = τ * Real.sqrt (normSq q) * δ c := by ring
    have hlr := abs_le.mp habs
    exact ⟨by linarith, by linarith⟩
  set Zlb := crossTierZLower tiles opened SOf ω kV7 kV8 δ u τ q
  set Ec := crossTierTail tiles opened SOf ω kV8 δ τ q
  set Zex : ℝ := u + ∑ j ∈ Rset, ω j * Real.exp (τ * vecDot q (kV7 j))
  set Zcr : ℝ := u + (∑ c ∈ opened, ∑ j ∈ SOf c, ω j * Real.exp (τ * vecDot q (kV7 j))) +
    ∑ c ∈ tiles \ opened, (∑ j ∈ SOf c, ω j) * crossTierMidProxy τ q (kV8 c) (δ c)
  have hZlb_pos : 0 < Zlb := by
    have h1 : 0 ≤ ∑ c ∈ opened, ∑ j ∈ SOf c, ω j * Real.exp (τ * vecDot q (kV7 j)) :=
      Finset.sum_nonneg (fun c hc => Finset.sum_nonneg (fun j hj =>
        mul_nonneg (le_of_lt (hω j (hmemR c (hsub hc) j hj))) (le_of_lt (Real.exp_pos _))))
    have h2 : 0 ≤ ∑ c ∈ tiles \ opened, (∑ j ∈ SOf c, ω j) *
        Real.exp (τ * vecDot q (kV8 c) - τ * Real.sqrt (normSq q) * δ c) :=
      Finset.sum_nonneg (fun c hc => mul_nonneg
        (Finset.sum_nonneg (fun j hj => le_of_lt (hω j (hmemR c (Finset.mem_sdiff.mp hc).1 j hj))))
        (le_of_lt (Real.exp_pos _)))
    dsimp only [Zlb, crossTierZLower]; linarith
  have hZlb_le_Zex : Zlb ≤ Zex := by
    dsimp only [Zlb, crossTierZLower, Zex]
    rw [hpart_split (fun j => ω j * Real.exp (τ * vecDot q (kV7 j)))]
    have hle : ∑ c ∈ tiles \ opened, (∑ j ∈ SOf c, ω j) *
          Real.exp (τ * vecDot q (kV8 c) - τ * Real.sqrt (normSq q) * δ c) ≤
        ∑ c ∈ tiles \ opened, ∑ j ∈ SOf c, ω j * Real.exp (τ * vecDot q (kV7 j)) := by
      refine Finset.sum_le_sum (fun c hc => ?_)
      rw [Finset.sum_mul]
      refine Finset.sum_le_sum (fun j hj => mul_le_mul_of_nonneg_left
        (Real.exp_le_exp.mpr (hscore_band c hc j hj).1)
        (le_of_lt (hω j (hmemR c (Finset.mem_sdiff.mp hc).1 j hj))))
    linarith
  have hZex_pos : 0 < Zex := lt_of_lt_of_le hZlb_pos hZlb_le_Zex
  have hZcr_pos : 0 < Zcr := by
    have h1 : 0 ≤ ∑ c ∈ opened, ∑ j ∈ SOf c, ω j * Real.exp (τ * vecDot q (kV7 j)) :=
      Finset.sum_nonneg (fun c hc => Finset.sum_nonneg (fun j hj =>
        mul_nonneg (le_of_lt (hω j (hmemR c (hsub hc) j hj))) (le_of_lt (Real.exp_pos _))))
    have h2 : 0 ≤ ∑ c ∈ tiles \ opened, (∑ j ∈ SOf c, ω j) * crossTierMidProxy τ q (kV8 c) (δ c) :=
      Finset.sum_nonneg (fun c hc => mul_nonneg
        (Finset.sum_nonneg (fun j hj => le_of_lt (hω j (hmemR c (Finset.mem_sdiff.mp hc).1 j hj))))
        (by unfold crossTierMidProxy; dsimp only; positivity))
    dsimp only [Zcr]; linarith
  have hrec_diff : ∀ c ∈ tiles \ opened, ∀ j ∈ SOf c,
      |Real.exp (τ * vecDot q (kV7 j)) - crossTierMidProxy τ q (kV8 c) (δ c)| ≤
        (Real.exp (τ * vecDot q (kV8 c) + τ * Real.sqrt (normSq q) * δ c) -
         Real.exp (τ * vecDot q (kV8 c) - τ * Real.sqrt (normSq q) * δ c)) / 2 := by
    intro c hc j hj
    have hb := hscore_band c hc j hj
    have hlo : Real.exp (τ * vecDot q (kV8 c) - τ * Real.sqrt (normSq q) * δ c) ≤
        Real.exp (τ * vecDot q (kV7 j)) := Real.exp_le_exp.mpr hb.1
    have hhi : Real.exp (τ * vecDot q (kV7 j)) ≤
        Real.exp (τ * vecDot q (kV8 c) + τ * Real.sqrt (normSq q) * δ c) := Real.exp_le_exp.mpr hb.2
    unfold crossTierMidProxy; dsimp only
    rw [abs_le]; constructor <;> linarith
  have hZdiff : |Zex - Zcr| ≤ Ec := by
    have hrew : Zex - Zcr = ∑ c ∈ tiles \ opened,
        ∑ j ∈ SOf c, ω j * (Real.exp (τ * vecDot q (kV7 j)) - crossTierMidProxy τ q (kV8 c) (δ c)) := by
      dsimp only [Zex, Zcr]
      rw [hpart_split (fun j => ω j * Real.exp (τ * vecDot q (kV7 j)))]
      have hsub_sum : (∑ c ∈ tiles \ opened, ∑ j ∈ SOf c, ω j * Real.exp (τ * vecDot q (kV7 j))) -
          (∑ c ∈ tiles \ opened, (∑ j ∈ SOf c, ω j) * crossTierMidProxy τ q (kV8 c) (δ c)) =
          ∑ c ∈ tiles \ opened, ∑ j ∈ SOf c,
            ω j * (Real.exp (τ * vecDot q (kV7 j)) - crossTierMidProxy τ q (kV8 c) (δ c)) := by
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun c _ => ?_)
        rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun j _ => by ring)
      linarith
    rw [hrew]
    calc |∑ c ∈ tiles \ opened, ∑ j ∈ SOf c,
            ω j * (Real.exp (τ * vecDot q (kV7 j)) - crossTierMidProxy τ q (kV8 c) (δ c))|
        ≤ ∑ c ∈ tiles \ opened, |∑ j ∈ SOf c,
            ω j * (Real.exp (τ * vecDot q (kV7 j)) - crossTierMidProxy τ q (kV8 c) (δ c))| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ c ∈ tiles \ opened, ∑ j ∈ SOf c,
            |ω j * (Real.exp (τ * vecDot q (kV7 j)) - crossTierMidProxy τ q (kV8 c) (δ c))| :=
          Finset.sum_le_sum (fun c _ => Finset.abs_sum_le_sum_abs _ _)
      _ ≤ ∑ c ∈ tiles \ opened, ∑ j ∈ SOf c,
            ω j * ((Real.exp (τ * vecDot q (kV8 c) + τ * Real.sqrt (normSq q) * δ c) -
              Real.exp (τ * vecDot q (kV8 c) - τ * Real.sqrt (normSq q) * δ c)) / 2) := by
          refine Finset.sum_le_sum (fun c hc => Finset.sum_le_sum (fun j hj => ?_))
          rw [abs_mul, abs_of_pos (hω j (hmemR c (Finset.mem_sdiff.mp hc).1 j hj))]
          exact mul_le_mul_of_nonneg_left (hrec_diff c hc j hj)
            (le_of_lt (hω j (hmemR c (Finset.mem_sdiff.mp hc).1 j hj)))
      _ = Ec := by
          dsimp only [Ec, crossTierTail]
          refine Finset.sum_congr rfl (fun c _ => (Finset.sum_mul _ _ _).symm)
  have hvec_tri_P : ∀ (S : Finset P) (w : P → Fin dV → ℝ),
      Real.sqrt (normSq (fun r => ∑ x ∈ S, w x r)) ≤ ∑ x ∈ S, Real.sqrt (normSq (w x)) := by
    intro S w
    induction S using Finset.induction_on with
    | empty => simp [normSq]
    | @insert x T hx ih =>
      have hsp : (fun r => ∑ y ∈ insert x T, w y r) =
          vecAdd (w x) (fun r => ∑ y ∈ T, w y r) := by
        funext r; simp [vecAdd, Finset.sum_insert hx]
      rw [hsp, Finset.sum_insert hx]
      have h1 := sqrt_normSq_add_le (w x) (fun r => ∑ y ∈ T, w y r)
      linarith
  have hvec_tri_I : ∀ (S : Finset ι) (a : ι → ℝ) (w : ι → Fin dV → ℝ),
      Real.sqrt (normSq (fun r => ∑ x ∈ S, a x * w x r)) ≤
        ∑ x ∈ S, |a x| * Real.sqrt (normSq (w x)) := by
    intro S a w
    induction S using Finset.induction_on with
    | empty => simp [normSq]
    | @insert x T hx ih =>
      have hsp : (fun r => ∑ y ∈ insert x T, a y * w y r) =
          vecAdd (fun r => a x * w x r) (fun r => ∑ y ∈ T, a y * w y r) := by
        funext r; simp [vecAdd, Finset.sum_insert hx]
      rw [hsp, Finset.sum_insert hx]
      have h1 := sqrt_normSq_add_le (fun r => a x * w x r) (fun r => ∑ y ∈ T, a y * w y r)
      have hsc : Real.sqrt (normSq (fun r => a x * w x r)) = |a x| * Real.sqrt (normSq (w x)) := by
        have hsq : normSq (fun r => a x * w x r) = (a x) ^ 2 * normSq (w x) := by
          unfold normSq; rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun r _ => by ring)
        rw [hsq, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs]
      rw [hsc] at h1
      linarith
  set Acr : Fin dV → ℝ := fun r =>
    (∑ c ∈ opened, ∑ j ∈ SOf c, ω j * Real.exp (τ * vecDot q (kV7 j)) * v j r) +
      ∑ c ∈ tiles \ opened, crossTierMidProxy τ q (kV8 c) (δ c) * (∑ j ∈ SOf c, ω j * v j r)
  set Aex : Fin dV → ℝ := fun r =>
    ∑ j ∈ Rset, ω j * Real.exp (τ * vecDot q (kV7 j)) * v j r
  have hv_norm : ∀ j ∈ Rset, Real.sqrt (normSq (v j)) ≤ M := fun j hj => by
    calc Real.sqrt (normSq (v j)) ≤ Real.sqrt (M ^ 2) := Real.sqrt_le_sqrt (hv j hj)
      _ = M := Real.sqrt_sq hM
  have hAdiff : Real.sqrt (normSq (vecSub Acr Aex)) ≤ M * Ec := by
    let diffTile : P → Fin dV → ℝ := fun c r =>
      ∑ j ∈ SOf c, (ω j * (crossTierMidProxy τ q (kV8 c) (δ c) - Real.exp (τ * vecDot q (kV7 j)))) * v j r
    have hvec : vecSub Acr Aex = fun r => ∑ c ∈ tiles \ opened, diffTile c r := by
      funext r
      unfold vecSub; dsimp only [Acr, Aex, diffTile]
      rw [hpart_split (fun j => ω j * Real.exp (τ * vecDot q (kV7 j)) * v j r)]
      have hsub_s : (∑ c ∈ tiles \ opened, crossTierMidProxy τ q (kV8 c) (δ c) * (∑ j ∈ SOf c, ω j * v j r)) -
          (∑ c ∈ tiles \ opened, ∑ j ∈ SOf c, ω j * Real.exp (τ * vecDot q (kV7 j)) * v j r) =
          ∑ c ∈ tiles \ opened, ∑ j ∈ SOf c,
            ω j * (crossTierMidProxy τ q (kV8 c) (δ c) - Real.exp (τ * vecDot q (kV7 j))) * v j r := by
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun c _ => ?_)
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun j _ => by ring)
      linarith
    rw [hvec]
    calc Real.sqrt (normSq (fun r => ∑ c ∈ tiles \ opened, diffTile c r))
        ≤ ∑ c ∈ tiles \ opened, Real.sqrt (normSq (diffTile c)) := hvec_tri_P (tiles \ opened) diffTile
      _ ≤ ∑ c ∈ tiles \ opened, ∑ j ∈ SOf c,
            |ω j * (crossTierMidProxy τ q (kV8 c) (δ c) - Real.exp (τ * vecDot q (kV7 j)))| *
              Real.sqrt (normSq (v j)) :=
          Finset.sum_le_sum (fun c _ => hvec_tri_I (SOf c)
            (fun j => ω j * (crossTierMidProxy τ q (kV8 c) (δ c) - Real.exp (τ * vecDot q (kV7 j)))) v)
      _ ≤ ∑ c ∈ tiles \ opened, ∑ j ∈ SOf c,
            (ω j * ((Real.exp (τ * vecDot q (kV8 c) + τ * Real.sqrt (normSq q) * δ c) -
              Real.exp (τ * vecDot q (kV8 c) - τ * Real.sqrt (normSq q) * δ c)) / 2)) * M := by
          refine Finset.sum_le_sum (fun c hc => Finset.sum_le_sum (fun j hj => ?_))
          have hjR := hmemR c (Finset.mem_sdiff.mp hc).1 j hj
          rw [abs_mul, abs_of_pos (hω j hjR), abs_sub_comm]
          exact mul_le_mul
            (mul_le_mul_of_nonneg_left (hrec_diff c hc j hj) (le_of_lt (hω j hjR)))
            (hv_norm j hjR) (Real.sqrt_nonneg _)
            (mul_nonneg (le_of_lt (hω j hjR))
              (div_nonneg (sub_nonneg.mpr (Real.exp_le_exp.mpr (by
                have h1 := mul_nonneg (mul_nonneg hτ (Real.sqrt_nonneg (normSq q))) (hδ_nn c hc)
                linarith))) (by norm_num)))
      _ = M * Ec := by
          dsimp only [Ec, crossTierTail]
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun c _ => ?_)
          rw [Finset.sum_mul, Finset.mul_sum]
          refine Finset.sum_congr rfl (fun j _ => by ring)
  set ycr : Fin dV → ℝ := crossTierRetrieval tiles opened SOf ω kV7 kV8 δ v u τ q
  set yex : Fin dV → ℝ := visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (kV7 j)) v
  have hycr_norm : Real.sqrt (normSq ycr) ≤ M := by
    have hAcr_le : Real.sqrt (normSq Acr) ≤ Zcr * M := by
      let openTile : P → Fin dV → ℝ := fun c r =>
        ∑ j ∈ SOf c, (ω j * Real.exp (τ * vecDot q (kV7 j))) * v j r
      let closedTile : P → Fin dV → ℝ := fun c r =>
        ∑ j ∈ SOf c, (ω j * crossTierMidProxy τ q (kV8 c) (δ c)) * v j r
      have hsp : Acr = vecAdd (fun r => ∑ c ∈ opened, openTile c r)
          (fun r => ∑ c ∈ tiles \ opened, closedTile c r) := by
        funext r; unfold vecAdd; dsimp only [Acr, openTile, closedTile]
        congr 1; refine Finset.sum_congr rfl (fun c _ => ?_)
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun j _ => by ring)
      rw [hsp]
      have h1 := sqrt_normSq_add_le (fun r => ∑ c ∈ opened, openTile c r)
        (fun r => ∑ c ∈ tiles \ opened, closedTile c r)
      have hb1 : Real.sqrt (normSq (fun r => ∑ c ∈ opened, openTile c r)) ≤
          (∑ c ∈ opened, ∑ j ∈ SOf c, ω j * Real.exp (τ * vecDot q (kV7 j))) * M := by
        calc _ ≤ ∑ c ∈ opened, Real.sqrt (normSq (openTile c)) := hvec_tri_P opened openTile
          _ ≤ ∑ c ∈ opened, ∑ j ∈ SOf c, |ω j * Real.exp (τ * vecDot q (kV7 j))| * Real.sqrt (normSq (v j)) :=
              Finset.sum_le_sum (fun c _ => hvec_tri_I (SOf c) (fun j => ω j * Real.exp (τ * vecDot q (kV7 j))) v)
          _ ≤ ∑ c ∈ opened, ∑ j ∈ SOf c, (ω j * Real.exp (τ * vecDot q (kV7 j))) * M := by
              refine Finset.sum_le_sum (fun c hc => Finset.sum_le_sum (fun j hj => ?_))
              have hjR := hmemR c (hsub hc) j hj
              rw [abs_of_pos (mul_pos (hω j hjR) (Real.exp_pos _))]
              exact mul_le_mul_of_nonneg_left (hv_norm j hjR) (le_of_lt (mul_pos (hω j hjR) (Real.exp_pos _)))
          _ = (∑ c ∈ opened, ∑ j ∈ SOf c, ω j * Real.exp (τ * vecDot q (kV7 j))) * M := by
              rw [Finset.sum_mul]; refine Finset.sum_congr rfl (fun c _ => (Finset.sum_mul _ _ _).symm)
      have hb2 : Real.sqrt (normSq (fun r => ∑ c ∈ tiles \ opened, closedTile c r)) ≤
          (∑ c ∈ tiles \ opened, (∑ j ∈ SOf c, ω j) * crossTierMidProxy τ q (kV8 c) (δ c)) * M := by
        calc _ ≤ ∑ c ∈ tiles \ opened, Real.sqrt (normSq (closedTile c)) := hvec_tri_P (tiles \ opened) closedTile
          _ ≤ ∑ c ∈ tiles \ opened, ∑ j ∈ SOf c, |ω j * crossTierMidProxy τ q (kV8 c) (δ c)| * Real.sqrt (normSq (v j)) :=
              Finset.sum_le_sum (fun c _ => hvec_tri_I (SOf c) (fun j => ω j * crossTierMidProxy τ q (kV8 c) (δ c)) v)
          _ ≤ ∑ c ∈ tiles \ opened, ∑ j ∈ SOf c, (ω j * crossTierMidProxy τ q (kV8 c) (δ c)) * M := by
              refine Finset.sum_le_sum (fun c hc => Finset.sum_le_sum (fun j hj => ?_))
              have hjR := hmemR c (Finset.mem_sdiff.mp hc).1 j hj
              have hp_pos : 0 < crossTierMidProxy τ q (kV8 c) (δ c) := by
                unfold crossTierMidProxy; dsimp only; positivity
              rw [abs_of_pos (mul_pos (hω j hjR) hp_pos)]
              exact mul_le_mul_of_nonneg_left (hv_norm j hjR) (le_of_lt (mul_pos (hω j hjR) hp_pos))
          _ = (∑ c ∈ tiles \ opened, (∑ j ∈ SOf c, ω j) * crossTierMidProxy τ q (kV8 c) (δ c)) * M := by
              rw [Finset.sum_mul]; refine Finset.sum_congr rfl (fun c _ => by rw [Finset.sum_mul, Finset.sum_mul])
      have huM : 0 ≤ u * M := mul_nonneg (le_of_lt hu) hM
      dsimp only [Zcr]; linarith
    have hycr_sq : normSq ycr = normSq Acr / Zcr ^ 2 := by
      unfold normSq; dsimp only [ycr, crossTierRetrieval, Acr, Zcr]
      rw [Finset.sum_div]; refine Finset.sum_congr rfl (fun r _ => by rw [div_pow])
    rw [hycr_sq, Real.sqrt_div (normSq_nonneg _), Real.sqrt_sq (le_of_lt hZcr_pos), div_le_iff₀ hZcr_pos]
    linarith
  have hdiff_id : vecSub ycr yex = fun r => (vecSub Acr Aex r + (Zex - Zcr) * ycr r) / Zex := by
    funext r
    unfold vecSub
    have hycr_r : ycr r = Acr r / Zcr := rfl
    have hyex_r : yex r = Aex r / Zex := by
      unfold yex visibleDenseRetrieval visibleDenseZ; rfl
    rw [hycr_r, hyex_r]
    have hZex_ne := ne_of_gt hZex_pos
    have hZcr_ne := ne_of_gt hZcr_pos
    field_simp [hZex_ne, hZcr_ne]
    ring
  have hnum_le : Real.sqrt (normSq (fun r => vecSub Acr Aex r + (Zex - Zcr) * ycr r)) ≤ 2 * M * Ec := by
    have htri := sqrt_normSq_add_le (vecSub Acr Aex) (fun r => (Zex - Zcr) * ycr r)
    have hsc : Real.sqrt (normSq (fun r => (Zex - Zcr) * ycr r)) = |Zex - Zcr| * Real.sqrt (normSq ycr) := by
      have hsq : normSq (fun r => (Zex - Zcr) * ycr r) = (Zex - Zcr) ^ 2 * normSq ycr := by
        unfold normSq; rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun r _ => by ring)
      rw [hsq, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs]
    have h2 : |Zex - Zcr| * Real.sqrt (normSq ycr) ≤ Ec * M :=
      mul_le_mul hZdiff hycr_norm (Real.sqrt_nonneg _) (le_trans (abs_nonneg _) hZdiff)
    change Real.sqrt (normSq (vecAdd (vecSub Acr Aex) (fun r => (Zex - Zcr) * ycr r))) ≤ 2 * M * Ec
    linarith
  have hdiv_sq : normSq (vecSub ycr yex) =
      normSq (fun r => vecSub Acr Aex r + (Zex - Zcr) * ycr r) / Zex ^ 2 := by
    rw [hdiff_id]; unfold normSq; rw [Finset.sum_div]
    refine Finset.sum_congr rfl (fun r _ => by rw [div_pow])
  have herr_Zex : Real.sqrt (normSq (vecSub ycr yex)) ≤ 2 * M * Ec / Zex := by
    rw [hdiv_sq, Real.sqrt_div (normSq_nonneg _), Real.sqrt_sq (le_of_lt hZex_pos)]
    exact div_le_div_of_nonneg_right hnum_le (le_of_lt hZex_pos)
  have herr_Zlb : Real.sqrt (normSq (vecSub ycr yex)) ≤ 2 * M * Ec / Zlb := by
    have hnum_nn : 0 ≤ 2 * M * Ec :=
      mul_nonneg (mul_nonneg (by norm_num) hM) ((abs_nonneg _).trans hZdiff)
    exact herr_Zex.trans (div_le_div_of_nonneg_left hnum_nn hZlb_pos hZlb_le_Zex)
  have hZex_eq : Zex = visibleDenseZ Rset u ω (fun j => τ * vecDot q (kV7 j)) := rfl
  refine ⟨hZlb_pos, hZex_eq ▸ hZlb_le_Zex, hZex_eq ▸ herr_Zex, herr_Zlb⟩

/-- Exact zero-tail & zero-error recovery of `crossTierRetrieval` when all tiles are opened. -/
theorem crossTierRetrieval_full_exact {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV : ℕ} {Rset : Finset ι} {tiles : Finset P} {SOf : P → Finset ι}
    {ω : ι → ℝ} {kV7 : ι → Fin dK → ℝ} {kV8 : P → Fin dK → ℝ} {δ : P → ℝ} {v : ι → Fin dV → ℝ}
    (u τ : ℝ) (q : Fin dK → ℝ)
    (hcover : tiles.biUnion SOf = Rset)
    (hdisj : Set.PairwiseDisjoint (tiles : Set P) SOf) :
    crossTierTail tiles tiles SOf ω kV8 δ τ q = 0 ∧
    crossTierRetrieval tiles tiles SOf ω kV7 kV8 δ v u τ q =
      visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (kV7 j)) v := by
  constructor
  · unfold crossTierTail; simp
  · funext r
    unfold crossTierRetrieval visibleDenseRetrieval visibleDenseZ
    simp only [Finset.sdiff_self, Finset.sum_empty, add_zero]
    rw [← hcover, Finset.sum_biUnion hdisj, Finset.sum_biUnion hdisj]

/-- Resolution tier selected by the unified 3-tier adaptive visual memory controller. -/
inductive VisualTier where
  /-- Tier 0: single global image summary page (zero tiles opened). -/
  | tier0GlobalSummary
  /-- Tier 1: coarse `V8` spatial pages over certified page summaries (zero fine patches opened). -/
  | tier1CoarseV8Pages
  /-- Tier 2: selective fine `V7` contextual patch expansion over opened tiles. -/
  | tier2FineV7Patches
  deriving DecidableEq

/-- Computable adaptive tile-refinement loop for Tier 2 (`V7` fine contextual patches):
repeatedly queries `pick` for an unopened tile and opens it until `certOk` succeeds or `fuel`
is exhausted. -/
def refineVisualTiles {P : Type*} [DecidableEq P]
    (certOk : Finset P → Bool) (pick : Finset P → Option P) :
    ℕ → Finset P → Finset P
  | 0, opened => opened
  | fuel + 1, opened =>
      if certOk opened then opened
      else match pick opened with
        | none => opened
        | some c => refineVisualTiles certOk pick fuel (insert c opened)

/-- Strict refinement progress and finite termination of `refineVisualTiles`:
for any selection policy `pick` that picks an unopened tile `c ∈ tiles \ opened` whenever
`opened ≠ tiles`, and any certificate checker accepting full refinement (`certOk tiles = true`),
`refineVisualTiles` terminates within `(tiles \ opened).card` steps with `opened* ⊆ tiles`
and `certOk opened* = true`! -/
theorem refineVisualTiles_terminates {P : Type*} [DecidableEq P]
    (tiles : Finset P) (certOk : Finset P → Bool) (pick : Finset P → Option P)
    (hfull : certOk tiles = true)
    (hpick : ∀ opened ⊆ tiles, opened ≠ tiles → ∃ c ∈ tiles \ opened, pick opened = some c) :
    ∀ (fuel : ℕ) (opened : Finset P),
      opened ⊆ tiles → (tiles \ opened).card ≤ fuel →
      let openedStar := refineVisualTiles certOk pick fuel opened
      opened ⊆ openedStar ∧ openedStar ⊆ tiles ∧ certOk openedStar = true := by
  intro fuel
  induction fuel with
  | zero =>
    intro opened hsub hcard
    have hrem0 : tiles \ opened = ∅ := Finset.card_eq_zero.mp (Nat.le_zero.mp hcard)
    have heq : opened = tiles := Finset.Subset.antisymm hsub (Finset.sdiff_eq_empty_iff_subset.mp hrem0)
    subst heq
    exact ⟨Finset.Subset.refl _, Finset.Subset.refl _, hfull⟩
  | succ fuel ih =>
    intro opened hsub hcard
    dsimp only [refineVisualTiles]
    by_cases hok : certOk opened = true
    · simp only [hok, ↓reduceIte, and_true]
      exact ⟨Finset.Subset.refl _, hsub⟩
    · simp only [hok, Bool.false_eq_true, ↓reduceIte]
      have hne : opened ≠ tiles := fun h => hok (h ▸ hfull)
      obtain ⟨c, hc, hpc⟩ := hpick opened hsub hne
      rw [hpc]
      have hct : c ∈ tiles := (Finset.mem_sdiff.mp hc).1
      have hsub' : insert c opened ⊆ tiles := Finset.insert_subset hct hsub
      have hsdiff_eq : tiles \ insert c opened = (tiles \ opened).erase c := by
        ext x; simp only [Finset.mem_sdiff, Finset.mem_insert, Finset.mem_erase]
        tauto
      have hcard' : (tiles \ insert c opened).card ≤ fuel := by
        rw [hsdiff_eq, Finset.card_erase_of_mem hc]
        have hpos : 0 < (tiles \ opened).card := Finset.card_pos.mpr ⟨c, hc⟩
        omega
      have hrec := ih (insert c opened) hsub' hcard'
      exact ⟨(Finset.subset_insert c opened).trans hrec.1, hrec.2.1, hrec.2.2⟩

/-- Computable 3-tier adaptive visual memory controller dispatching seamlessly across:
- **Tier 0 (`tier0GlobalSummary`)** when the global summary certificate already meets tolerance `ε`,
- **Tier 1 (`tier1CoarseV8Pages`)** when the `V8` spatial partition with zero fine patches opened meets `ε`,
- **Tier 2 (`tier2FineV7Patches`)** running `refineVisualTiles` for at most `tiles.card` steps until `ε` is met. -/
def visual3TierController {P : Type*} [DecidableEq P]
    (tiles : Finset P) (tier0Ok : Bool) (tier1Ok : Finset P → Bool)
    (pick : Finset P → Option P) : VisualTier × Finset P :=
  if tier0Ok then (VisualTier.tier0GlobalSummary, ∅)
  else if tier1Ok ∅ then (VisualTier.tier1CoarseV8Pages, ∅)
  else (VisualTier.tier2FineV7Patches, refineVisualTiles tier1Ok pick tiles.card ∅)

/-- Output retrieval vector produced by `visual3TierController` across all three distinct resolution
tiers against the common fine key/value store `(Rset, ω, kV7, v)`:
- **Tier 0 (`tier0GlobalSummary`):** single global summary page (`rootPage`).
- **Tier 1 (`tier1CoarseV8Pages`):** independent `V8` coarse spatial surrogate keys `kV8` with
  cross-tier discrepancy radii `δ` (`crossTierRetrieval tiles ∅ ...`).
- **Tier 2 (`tier2FineV7Patches`, `opened`):** exact fine `V7` keys `kV7` on `opened` tiles and
  independent `V8` coarse surrogate keys `kV8` on remaining unopened tiles
  (`crossTierRetrieval tiles opened ...`). -/
noncomputable def visual3TierOutput {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (rootPage : SemanticPage ι dK dV) (tiles : Finset P) (SOf : P → Finset ι)
    (u τ : ℝ) (q : Fin dK → ℝ) (ω : ι → ℝ)
    (kV7 : ι → Fin dK → ℝ) (kV8 : P → Fin dK → ℝ) (δ : P → ℝ) (v : ι → Fin dV → ℝ) :
    VisualTier × Finset P → Fin dV → ℝ
  | (VisualTier.tier0GlobalSummary, _) =>
      pagedRetrieval ({()} : Finset Unit) ∅ (fun _ => rootPage) u τ q ω kV7 v
  | (VisualTier.tier1CoarseV8Pages, _) =>
      crossTierRetrieval tiles ∅ SOf ω kV7 kV8 δ v u τ q
  | (VisualTier.tier2FineV7Patches, opened) =>
      crossTierRetrieval tiles opened SOf ω kV7 kV8 δ v u τ q

/-- **FLAGSHIP — Unified 3-Tier Adaptive Visual Memory Hierarchy (`visual_hierarchy_adaptive_refinement`):**
Formally composes **Tier 0 (Global Summaries)**, **Tier 1 (independent `V8` Coarse Spatial Keys `kV8`
with cross-tier discrepancy bounds `δ`)**, and **Tier 2 (`V7` Fine Contextual Patches `kV7`)** against
ONE single exact `V7` retrieval target `y_V7 = visibleDenseRetrieval Rset u ω (τ ⟨q, kV7 ·⟩) v`:
1. **Valid Refinement State & Strict-Progress Termination (`≤ tiles.card` steps):** `res.2 ⊆ tiles`.
2. **Monotone Jensen Denominator Hierarchy on the Common Exact `V7` Target:**
   `Z_jensen(Tier 0) ≤ Z_jensen(Tier 1, ∅) ≤ Z_jensen(Tier 2, res.2) ≤ Z_exact(V7)` AND
   `Z_cross(res.2) ≤ Z_exact(V7)`.
3. **Monotone Cross-Tier Tail Reduction:** `crossTierTail tiles res.2 ≤ crossTierTail tiles ∅`.
4. **Uniform Certified Soundness of the Actual 3-Tier Output (using `kV8, δ` in Tier 1 & Tier 2!):**
   Tying `tier1Ok` to the cross-tier certificate `2 M E_tail^{cross}(opened) / max(Z_cross, Z_jensen) ≤ ε`
   guarantees `‖yOut − yV7‖₂ ≤ ε` at whichever tier stops — so any `kV8 ≠ kV7` discrepancy (`δ_c > 0`)
   strictly prevents false zero-tolerance early stopping at Tier 1!
5. **Exact Controller Output When All Tiles Open:** `crossTierRetrieval tiles tiles = yV7` and
   `res = (tier2FineV7Patches, tiles) → yOut = yV7` identically! -/
theorem visual_hierarchy_adaptive_refinement {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV : ℕ} {Rset : Finset ι} {rootPage : SemanticPage ι dK dV}
    {tiles : Finset P} {SOf : P → Finset ι} {pageOf : P → SemanticPage ι dK dV}
    {u τ M ε : ℝ} (q : Fin dK → ℝ)
    {ω : ι → ℝ} {kV7 : ι → Fin dK → ℝ} {kV8 : P → Fin dK → ℝ} {δ : P → ℝ} {v : ι → Fin dV → ℝ}
    (hroot_mem : rootPage.members = Rset)
    (hroot_valid : PageValid rootPage ω kV7 v)
    (hpart : PagePartition Rset tiles pageOf ω kV7 v)
    (hSOf_eq : ∀ c ∈ tiles, (pageOf c).members = SOf c)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hM : 0 ≤ M) (hε : 0 ≤ ε)
    (hv : ∀ j ∈ Rset, normSq (v j) ≤ M ^ 2)
    (hδ_nn : ∀ c ∈ tiles, 0 ≤ δ c)
    (hδ_cov : ∀ c ∈ tiles, ∀ j ∈ SOf c, normSq (vecSub (kV7 j) (kV8 c)) ≤ (δ c) ^ 2)
    (tier0Ok : Bool) (tier1Ok : Finset P → Bool) (pick : Finset P → Option P)
    (h0_sound : tier0Ok = true →
      2 * M * pagedTailUncertainty ({()} : Finset Unit) ∅ (fun _ => rootPage) τ q /
        pagedZLowerBound ({()} : Finset Unit) ∅ (fun _ => rootPage) u τ q ω kV7 ≤ ε)
    (h1_sound : ∀ opened ⊆ tiles, tier1Ok opened = true →
      2 * M * crossTierTail tiles opened SOf ω kV8 δ τ q /
        max (crossTierZLower tiles opened SOf ω kV7 kV8 δ u τ q)
            (pagedZLowerBound tiles opened pageOf u τ q ω kV7) ≤ ε)
    (h1_full : tier1Ok tiles = true)
    (hpick : ∀ opened ⊆ tiles, opened ≠ tiles → ∃ c ∈ tiles \ opened, pick opened = some c) :
    let res := visual3TierController tiles tier0Ok tier1Ok pick
    let yOut := visual3TierOutput rootPage tiles SOf u τ q ω kV7 kV8 δ v res
    let yV7 := visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (kV7 j)) v
    let Zex := visibleDenseZ Rset u ω (fun j => τ * vecDot q (kV7 j))
    res.2 ⊆ tiles ∧
    pagedZLowerBound ({()} : Finset Unit) ∅ (fun _ => rootPage) u τ q ω kV7 ≤
      pagedZLowerBound tiles ∅ pageOf u τ q ω kV7 ∧
    pagedZLowerBound tiles ∅ pageOf u τ q ω kV7 ≤
      pagedZLowerBound tiles res.2 pageOf u τ q ω kV7 ∧
    pagedZLowerBound tiles res.2 pageOf u τ q ω kV7 ≤ Zex ∧
    crossTierZLower tiles res.2 SOf ω kV7 kV8 δ u τ q ≤ Zex ∧
    crossTierTail tiles res.2 SOf ω kV8 δ τ q ≤ crossTierTail tiles ∅ SOf ω kV8 δ τ q ∧
    Real.sqrt (normSq (vecSub yOut yV7)) ≤ ε ∧
    crossTierRetrieval tiles tiles SOf ω kV7 kV8 δ v u τ q = yV7 ∧
    (res = (VisualTier.tier2FineV7Patches, tiles) → yOut = yV7) := by
  dsimp only
  set res := visual3TierController tiles tier0Ok tier1Ok pick
  set yOut := visual3TierOutput rootPage tiles SOf u τ q ω kV7 kV8 δ v res
  set yV7 := visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (kV7 j)) v
  set Zex := visibleDenseZ Rset u ω (fun j => τ * vecDot q (kV7 j))
  have hcover_SOf : tiles.biUnion SOf = Rset := by
    rw [← hpart.cover]
    exact Finset.biUnion_congr rfl (fun c hc => (hSOf_eq c hc).symm)
  have hdisj_SOf : Set.PairwiseDisjoint (tiles : Set P) SOf := by
    intro a ha b hb hab
    change Disjoint (SOf a) (SOf b)
    rw [← hSOf_eq a ha, ← hSOf_eq b hb]
    exact hpart.disjoint ha hb hab
  have hωR : ∀ j ∈ Rset, 0 < ω j := by
    intro j hj
    rw [← hroot_mem] at hj
    exact hroot_valid.prior_pos j hj
  have hroot_part : PagePartition Rset ({()} : Finset Unit) (fun _ => rootPage) ω kV7 v :=
    { valid := fun _ _ => hroot_valid
      disjoint := by intro a ha b hb hab; exact absurd (Subsingleton.elim a b) hab
      cover := by simp [hroot_mem] }
  have hZ01 : pagedZLowerBound ({()} : Finset Unit) ∅ (fun _ => rootPage) u τ q ω kV7 ≤
      pagedZLowerBound tiles ∅ pageOf u τ q ω kV7 := by
    have hpart_root : PagePartition rootPage.members tiles pageOf ω kV7 v := by
      rwa [hroot_mem]
    have hj := hierarchical_refinement_jensen_monotone hpart_root hroot_valid τ q
    unfold pagedZLowerBound
    simp only [Finset.sum_empty, add_zero, Finset.sdiff_empty, Finset.sum_singleton]
    linarith
  have hterm := refineVisualTiles_terminates tiles tier1Ok pick h1_full hpick tiles.card ∅
    (Finset.empty_subset tiles) (by simp)
  have hsub_res : res.2 ⊆ tiles := by
    dsimp only [res, visual3TierController]
    split_ifs
    · exact Finset.empty_subset tiles
    · exact Finset.empty_subset tiles
    · exact hterm.2.1
  have hZ12 : pagedZLowerBound tiles ∅ pageOf u τ q ω kV7 ≤
      pagedZLowerBound tiles res.2 pageOf u τ q ω kV7 :=
    (fixed_key_paging_refinement_monotone q hpart (Finset.empty_subset res.2) hsub_res
      hu hτ hM hε hv).2.1
  have hZjen_le_Zex : pagedZLowerBound tiles res.2 pageOf u τ q ω kV7 ≤ Zex :=
    (pagedZLowerBound_bounds hpart hsub_res).2
  have hcross_res := cross_tier_v8_to_v7_discrepancy_cert q hcover_SOf hdisj_SOf hsub_res
    hu hτ hM hωR hv
    (fun c hc => hδ_nn c (Finset.mem_sdiff.mp hc).1)
    (fun c hc => hδ_cov c (Finset.mem_sdiff.mp hc).1)
  have htail_mono : crossTierTail tiles res.2 SOf ω kV8 δ τ q ≤
      crossTierTail tiles ∅ SOf ω kV8 δ τ q := by
    unfold crossTierTail
    refine Finset.sum_le_sum_of_subset_of_nonneg
      (Finset.sdiff_subset_sdiff (Finset.Subset.refl tiles) (Finset.empty_subset res.2))
      (fun c hc _ => ?_)
    have hct : c ∈ tiles := (Finset.mem_sdiff.mp hc).1
    have hWnn : 0 ≤ ∑ j ∈ SOf c, ω j :=
      Finset.sum_nonneg (fun j hj => le_of_lt (hωR j (hcover_SOf ▸ Finset.mem_biUnion.mpr ⟨c, hct, hj⟩)))
    have hΔnn : 0 ≤ τ * Real.sqrt (normSq q) * δ c :=
      mul_nonneg (mul_nonneg hτ (Real.sqrt_nonneg _)) (hδ_nn c hct)
    have hdiff_nn : 0 ≤ (Real.exp (τ * vecDot q (kV8 c) + τ * Real.sqrt (normSq q) * δ c) -
        Real.exp (τ * vecDot q (kV8 c) - τ * Real.sqrt (normSq q) * δ c)) / 2 := by
      have := Real.exp_le_exp.mpr (show τ * vecDot q (kV8 c) - τ * Real.sqrt (normSq q) * δ c ≤
        τ * vecDot q (kV8 c) + τ * Real.sqrt (normSq q) * δ c by linarith)
      linarith
    exact mul_nonneg hWnn hdiff_nn
  have htier0_err : tier0Ok = true →
      Real.sqrt (normSq (vecSub
        (pagedRetrieval ({()} : Finset Unit) ∅ (fun _ => rootPage) u τ q ω kV7 v) yV7)) ≤ ε := by
    intro hok
    exact (fixed_key_paging_refinement_monotone q hroot_part (Finset.Subset.refl ∅)
      (Finset.empty_subset _) hu hτ hM hε hv).2.2.1 (h0_sound hok)
  have htier12_err : ∀ opened ⊆ tiles, tier1Ok opened = true →
      Real.sqrt (normSq (vecSub (crossTierRetrieval tiles opened SOf ω kV7 kV8 δ v u τ q) yV7)) ≤ ε := by
    intro opened hsub hok
    have hcr := cross_tier_v8_to_v7_discrepancy_cert q hcover_SOf hdisj_SOf hsub hu hτ hM hωR hv
      (fun c hc => hδ_nn c (Finset.mem_sdiff.mp hc).1)
      (fun c hc => hδ_cov c (Finset.mem_sdiff.mp hc).1)
    have hZjen_bds := pagedZLowerBound_bounds (u := u) (τ := τ) (q := q) hpart hsub
    have hZmax_pos : 0 < max (crossTierZLower tiles opened SOf ω kV7 kV8 δ u τ q)
        (pagedZLowerBound tiles opened pageOf u τ q ω kV7) :=
      lt_of_lt_of_le hcr.1 (le_max_left _ _)
    have hZmax_le : max (crossTierZLower tiles opened SOf ω kV7 kV8 δ u τ q)
        (pagedZLowerBound tiles opened pageOf u τ q ω kV7) ≤ Zex :=
      max_le hcr.2.1 hZjen_bds.2
    have hE_nn : 0 ≤ crossTierTail tiles opened SOf ω kV8 δ τ q := by
      unfold crossTierTail
      refine Finset.sum_nonneg (fun c hc => ?_)
      have hct : c ∈ tiles := (Finset.mem_sdiff.mp hc).1
      have hWnn : 0 ≤ ∑ j ∈ SOf c, ω j :=
        Finset.sum_nonneg (fun j hj => le_of_lt (hωR j (hcover_SOf ▸ Finset.mem_biUnion.mpr ⟨c, hct, hj⟩)))
      have hΔnn : 0 ≤ τ * Real.sqrt (normSq q) * δ c :=
        mul_nonneg (mul_nonneg hτ (Real.sqrt_nonneg _)) (hδ_nn c hct)
      have := Real.exp_le_exp.mpr (show τ * vecDot q (kV8 c) - τ * Real.sqrt (normSq q) * δ c ≤
        τ * vecDot q (kV8 c) + τ * Real.sqrt (normSq q) * δ c by linarith)
      exact mul_nonneg hWnn (by linarith)
    have hdiv_le : 2 * M * crossTierTail tiles opened SOf ω kV8 δ τ q / Zex ≤
        2 * M * crossTierTail tiles opened SOf ω kV8 δ τ q /
          max (crossTierZLower tiles opened SOf ω kV7 kV8 δ u τ q)
              (pagedZLowerBound tiles opened pageOf u τ q ω kV7) :=
      div_le_div_of_nonneg_left (mul_nonneg (mul_nonneg (by norm_num) hM) hE_nn) hZmax_pos hZmax_le
    exact hcr.2.2.1.trans (hdiv_le.trans (h1_sound opened hsub hok))
  have herr_out : Real.sqrt (normSq (vecSub yOut yV7)) ≤ ε := by
    dsimp only [yOut, res, visual3TierController]
    by_cases h0 : tier0Ok = true
    · simp only [h0, ↓reduceIte, visual3TierOutput]
      exact htier0_err h0
    · simp only [h0, Bool.false_eq_true, ↓reduceIte]
      by_cases h1 : tier1Ok ∅ = true
      · simp only [h1, ↓reduceIte, visual3TierOutput]
        exact htier12_err ∅ (Finset.empty_subset tiles) h1
      · simp only [h1, Bool.false_eq_true, ↓reduceIte, visual3TierOutput]
        exact htier12_err _ hterm.2.1 hterm.2.2
  have hfull_eq : crossTierRetrieval tiles tiles SOf ω kV7 kV8 δ v u τ q = yV7 :=
    (crossTierRetrieval_full_exact u τ q hcover_SOf hdisj_SOf).2
  have hres_full : res = (VisualTier.tier2FineV7Patches, tiles) → yOut = yV7 := by
    intro hres
    dsimp only [yOut]
    rw [hres]
    exact hfull_eq
  exact ⟨hsub_res, hZ01, hZ12, hZjen_le_Zex, hcross_res.2.1, htail_mono, herr_out, hfull_eq, hres_full⟩

/-! ============================================================================================
# PART III — `ChordATGOptim`: AdamW-Free Unified Product-Norm Optimizer (`O6`/`O7`/`O8`)
============================================================================================ -/

/-! ### III.1 Thin Rectangular SVD, Canonical Partial Polar, & Exact Product-Norm Duality (`Section E`) -/

/-- Extensional dual-witness predicate: `U` lies in the `n`-unit ball and maximizes `⟨E, X⟩`
over all `X` with `n X ≤ 1`. -/
def IsDualWitness {α : Type*} (ip : α → α → ℝ) (n : α → ℝ) (E U : α) : Prop :=
  n U ≤ 1 ∧ ∀ X : α, n X ≤ 1 → ip E X ≤ ip E U

/-- Self-adjointness of the Gram operator `Aᵀ A` on `Vec n = EuclideanSpace ℝ (Fin n)`. -/
theorem gram_isSymmetric {m n : ℕ} (A : Rect m n) :
    (A.transpose * A).toEuclideanLin.IsSymmetric := by
  intro x y
  rw [toEuclideanLin_mul, toEuclideanLin_mul, toEuclideanLin_adjoint, Matrix.transpose_transpose,
      toEuclideanLin_adjoint]

/-- Orthonormal right singular basis of `A ∈ ℝ^{m × n}` from the self-adjoint spectrum of `Aᵀ A`. -/
noncomputable def svdRightBasis {m n : ℕ} (A : Rect m n) : OrthonormalBasis (Fin n) ℝ (Vec n) :=
  (gram_isSymmetric A).eigenvectorBasis finrank_euclideanSpace_fin

/-- Gram eigenvalues `λ_i` of `Aᵀ A` in the `svdRightBasis`. -/
noncomputable def svdEigVal {m n : ℕ} (A : Rect m n) : Fin n → ℝ :=
  (gram_isSymmetric A).eigenvalues finrank_euclideanSpace_fin

theorem svdEigVal_eq_norm_sq {m n : ℕ} (A : Rect m n) (i : Fin n) :
    svdEigVal A i = ‖A.toEuclideanLin (svdRightBasis A i)‖ ^ 2 := by
  have heig := (gram_isSymmetric A).apply_eigenvectorBasis finrank_euclideanSpace_fin i
  have hinner : inner ℝ (svdRightBasis A i) ((A.transpose * A).toEuclideanLin (svdRightBasis A i)) =
      svdEigVal A i := by
    unfold svdRightBasis svdEigVal
    rw [heig, inner_smul_right, real_inner_self_eq_norm_sq,
        ((gram_isSymmetric A).eigenvectorBasis finrank_euclideanSpace_fin).orthonormal.1 i]
    simp
  have hnorm : inner ℝ (svdRightBasis A i) ((A.transpose * A).toEuclideanLin (svdRightBasis A i)) =
      ‖A.toEuclideanLin (svdRightBasis A i)‖ ^ 2 := by
    rw [toEuclideanLin_mul, ← toEuclideanLin_adjoint, real_inner_self_eq_norm_sq]
  linarith

theorem svdEigVal_nonneg {m n : ℕ} (A : Rect m n) (i : Fin n) : 0 ≤ svdEigVal A i := by
  rw [svdEigVal_eq_norm_sq]; exact sq_nonneg _

/-- Singular values `σ_i = √λ_i ≥ 0` of `A ∈ ℝ^{m × n}`. -/
noncomputable def svdSingVal {m n : ℕ} (A : Rect m n) (i : Fin n) : ℝ :=
  Real.sqrt (svdEigVal A i)

theorem svdSingVal_nonneg {m n : ℕ} (A : Rect m n) (i : Fin n) : 0 ≤ svdSingVal A i :=
  Real.sqrt_nonneg _

theorem svdSingVal_sq {m n : ℕ} (A : Rect m n) (i : Fin n) :
    svdSingVal A i ^ 2 = ‖A.toEuclideanLin (svdRightBasis A i)‖ ^ 2 := by
  unfold svdSingVal
  rw [Real.sq_sqrt (svdEigVal_nonneg A i), svdEigVal_eq_norm_sq]

theorem svdSingVal_eq_norm {m n : ℕ} (A : Rect m n) (i : Fin n) :
    svdSingVal A i = ‖A.toEuclideanLin (svdRightBasis A i)‖ := by
  have hsq := svdSingVal_sq A i
  have h1 := svdSingVal_nonneg A i
  have h2 := norm_nonneg (A.toEuclideanLin (svdRightBasis A i))
  nlinarith

/-- Left singular vectors `u_i = σ_i⁻¹ A v_i` (for `σ_i > 0`) and `0` (for `σ_i = 0`). -/
noncomputable def svdLeftVec {m n : ℕ} (A : Rect m n) (i : Fin n) : Vec m :=
  if 0 < svdSingVal A i then (svdSingVal A i)⁻¹ • A.toEuclideanLin (svdRightBasis A i) else 0

theorem svdLeftVec_inner {m n : ℕ} (A : Rect m n) (i j : Fin n) :
    inner ℝ (svdLeftVec A i) (svdLeftVec A j) =
      if 0 < svdSingVal A i ∧ i = j then 1 else 0 := by
  unfold svdLeftVec
  by_cases hi : 0 < svdSingVal A i
  · by_cases hj : 0 < svdSingVal A j
    · simp only [hi, hj, ↓reduceIte, true_and]
      rw [inner_smul_left, inner_smul_right, toEuclideanLin_adjoint, ← toEuclideanLin_mul]
      have heig : (A.transpose * A).toEuclideanLin (svdRightBasis A j) =
          svdEigVal A j • svdRightBasis A j :=
        (gram_isSymmetric A).apply_eigenvectorBasis finrank_euclideanSpace_fin j
      rw [heig, inner_smul_right]
      by_cases hij : i = j
      · subst hij
        rw [real_inner_self_eq_norm_sq, (svdRightBasis A).orthonormal.1 i, one_pow, mul_one]
        simp only [↓reduceIte]
        have hsq : svdEigVal A i = svdSingVal A i ^ 2 := by
          rw [svdEigVal_eq_norm_sq, svdSingVal_sq]
        rw [hsq]
        have hne : svdSingVal A i ≠ 0 := ne_of_gt hi
        simp only [starRingEnd_apply, star_trivial]
        field_simp [hne]
      · rw [(svdRightBasis A).orthonormal.2 hij, mul_zero, mul_zero, mul_zero]
        simp only [hij, ↓reduceIte]
    · simp only [hi, hj, ↓reduceIte, inner_zero_right]
      have hne : i ≠ j := fun h => hj (h ▸ hi)
      simp [hne]
  · simp [hi]

theorem svd_apply_basis {m n : ℕ} (A : Rect m n) (i : Fin n) :
    A.toEuclideanLin (svdRightBasis A i) = svdSingVal A i • svdLeftVec A i := by
  unfold svdLeftVec
  by_cases hi : 0 < svdSingVal A i
  · simp only [hi, ↓reduceIte, smul_smul, mul_inv_cancel₀ (ne_of_gt hi), one_smul]
  · simp only [hi, ↓reduceIte, smul_zero]
    have h0 : svdSingVal A i = 0 := le_antisymm (not_lt.mp hi) (svdSingVal_nonneg A i)
    rw [svdSingVal_eq_norm] at h0
    exact norm_eq_zero.mp h0

/-- **Existence of Thin Rectangular Singular System (`rect_singular_system_exists`):**
Every `A ∈ ℝ^{m × n}` admits an orthonormal right basis `{v_i}`, nonnegative singular values
`{σ_i}`, and orthonormal active left singular vectors `{u_i | σ_i > 0}` satisfying exact operator
and entrywise reconstruction, Parseval Frobenius norm `‖A‖_F² = ∑ σ_i²`, and exact rank count
`card {i | 0 < σ_i} = A.rank`. -/
theorem rect_singular_system_exists {m n : ℕ} (A : Rect m n) :
    Orthonormal ℝ (svdRightBasis A) ∧
    (∀ i, 0 ≤ svdSingVal A i) ∧
    (∀ i j, inner ℝ (svdLeftVec A i) (svdLeftVec A j) = if 0 < svdSingVal A i ∧ i = j then 1 else 0) ∧
    (∀ x : Vec n, A.toEuclideanLin x =
      ∑ i : Fin n, (svdSingVal A i * inner ℝ (svdRightBasis A i) x) • svdLeftVec A i) ∧
    (∀ r c, A r c = ∑ i : Fin n, svdSingVal A i * (svdLeftVec A i).ofLp r * (svdRightBasis A i).ofLp c) ∧
    frobSqRect A = ∑ i : Fin n, svdSingVal A i ^ 2 ∧
    (Finset.univ.filter (fun i : Fin n => 0 < svdSingVal A i)).card = A.rank := by
  have hvec : ∀ x : Vec n, A.toEuclideanLin x =
      ∑ i : Fin n, (svdSingVal A i * inner ℝ (svdRightBasis A i) x) • svdLeftVec A i := by
    intro x
    have hx : x = ∑ i : Fin n, inner ℝ (svdRightBasis A i) x • svdRightBasis A i := by
      have h := (svdRightBasis A).sum_repr' x
      exact h.symm
    conv_lhs => rw [hx]
    rw [map_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [map_smul, svd_apply_basis, smul_smul, mul_comm]
  have hentry : ∀ r c, A r c =
      ∑ i : Fin n, svdSingVal A i * (svdLeftVec A i).ofLp r * (svdRightBasis A i).ofLp c := by
    intro r c
    let ec : Vec n := (EuclideanSpace.equiv (Fin n) ℝ).symm (fun k => if k = c then 1 else 0)
    have h1 : (A.toEuclideanLin ec).ofLp r = A r c := by
      simp [Matrix.toEuclideanLin, Matrix.mulVec, dotProduct, ec]
    have h2 : ∀ i : Fin n, inner ℝ (svdRightBasis A i) ec = (svdRightBasis A i).ofLp c := by
      intro i
      rw [EuclideanSpace.inner_eq_star_dotProduct]
      simp [ec, dotProduct]
    rw [← h1, hvec ec]
    have hsum_ofLp : ∀ (f : Fin n → Vec m), (∑ i : Fin n, f i).ofLp r = ∑ i : Fin n, (f i).ofLp r := by
      intro f
      simp
    rw [hsum_ofLp]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    simp only [PiLp.smul_apply, smul_eq_mul, h2 i]
    ring
  have hfrob : frobSqRect A = ∑ i : Fin n, svdSingVal A i ^ 2 := by
    rw [← sum_norm_sq_orthonormalBasis_eq_frobSqRect A (svdRightBasis A)]
    exact Finset.sum_congr rfl (fun i _ => (svdSingVal_sq A i).symm)
  have hrank : (Finset.univ.filter (fun i : Fin n => 0 < svdSingVal A i)).card = A.rank := by
    rw [← finrank_range_toEuclideanLin_eq_rank]
    let act := Finset.univ.filter (fun i : Fin n => 0 < svdSingVal A i)
    let Uact : ↥act → Vec m := fun i => svdLeftVec A i.1
    have hUorth : Orthonormal ℝ Uact := by
      refine ⟨fun i => ?_, fun i j hij => ?_⟩
      · have hpos : 0 < svdSingVal A i.1 := (Finset.mem_filter.mp i.2).2
        have h1 : inner ℝ (Uact i) (Uact i) = 1 := by
          dsimp only [Uact]; rw [svdLeftVec_inner]; simp [hpos]
        rw [real_inner_self_eq_norm_sq] at h1
        nlinarith [norm_nonneg (Uact i)]
      · dsimp only [Uact]
        rw [svdLeftVec_inner]
        have hne : i.1 ≠ j.1 := fun h => hij (Subtype.ext h)
        simp [hne]
    have hspan : Submodule.span ℝ (Set.range Uact) = LinearMap.range A.toEuclideanLin := by
      apply le_antisymm
      · rw [Submodule.span_le]
        rintro _ ⟨i, rfl⟩
        have hpos : 0 < svdSingVal A i.1 := (Finset.mem_filter.mp i.2).2
        refine ⟨(svdSingVal A i.1)⁻¹ • svdRightBasis A i.1, ?_⟩
        rw [map_smul, svd_apply_basis, smul_smul, inv_mul_cancel₀ (ne_of_gt hpos), one_smul]
      · rintro _ ⟨x, rfl⟩
        rw [hvec x]
        refine Submodule.sum_mem _ (fun i _ => ?_)
        by_cases hi : 0 < svdSingVal A i
        · exact Submodule.smul_mem _ _ (Submodule.subset_span
            ⟨⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hi⟩⟩, rfl⟩)
        · have h0 : svdSingVal A i = 0 := le_antisymm (not_lt.mp hi) (svdSingVal_nonneg A i)
          simp [h0]
    rw [← hspan, finrank_span_eq_card hUorth.linearIndependent, Fintype.card_coe]
  exact ⟨(svdRightBasis A).orthonormal, svdSingVal_nonneg A, svdLeftVec_inner A,
    hvec, hentry, hfrob, hrank⟩

/-- Canonical partial Polar factor `Polar_0(A) = ∑_{σ_i > 0} u_i v_iᵀ` (`0` at `A = 0`). -/
noncomputable def partialPolar {m n : ℕ} (A : Rect m n) : Rect m n :=
  fun r c => ∑ i : Fin n, if 0 < svdSingVal A i then (svdLeftVec A i).ofLp r * (svdRightBasis A i).ofLp c else 0

/-- Nuclear (trace) norm `‖A‖_* = ∑_i σ_i(A)`. -/
noncomputable def nuclearNormRect {m n : ℕ} (A : Rect m n) : ℝ :=
  ∑ i : Fin n, svdSingVal A i

theorem nuclearNormRect_nonneg {m n : ℕ} (A : Rect m n) : 0 ≤ nuclearNormRect A :=
  Finset.sum_nonneg (fun i _ => svdSingVal_nonneg A i)

theorem partialPolar_toEuclideanLin {m n : ℕ} (A : Rect m n) (x : Vec n) :
    (partialPolar A).toEuclideanLin x =
      ∑ i : Fin n, (if 0 < svdSingVal A i then inner ℝ (svdRightBasis A i) x else 0) • svdLeftVec A i := by
  ext r
  rw [toEuclideanLin_ofLp]
  have hsum_ofLp : ∀ (f : Fin n → Vec m), (∑ i : Fin n, f i).ofLp r = ∑ i : Fin n, (f i).ofLp r :=
    fun f => by simp
  rw [hsum_ofLp]
  unfold Matrix.mulVec dotProduct partialPolar
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  by_cases hi : 0 < svdSingVal A i
  · simp only [hi, ↓reduceIte, PiLp.smul_apply, smul_eq_mul]
    rw [EuclideanSpace.inner_eq_star_dotProduct]
    unfold dotProduct
    simp only [star_trivial, Finset.sum_mul]
    refine Finset.sum_congr rfl (fun c _ => by ring)
  · simp [hi]

theorem rect_partialPolar_zero {m n : ℕ} :
    partialPolar (0 : Rect m n) = 0 := by
  ext r c
  unfold partialPolar
  refine Finset.sum_eq_zero (fun i _ => ?_)
  have h0 : svdSingVal (0 : Rect m n) i = 0 := by
    rw [svdSingVal_eq_norm]; simp
  simp [h0]

/-- Exact spectral-norm characterization from singular values (`opNormRect A ≤ M ↔ ∀ i, σ_i ≤ M`). -/
theorem opNormRect_le_iff_svdSingVal {m n : ℕ} (A : Rect m n) {M : ℝ} (hM : 0 ≤ M) :
    opNormRect A ≤ M ↔ ∀ i : Fin n, svdSingVal A i ≤ M := by
  rw [opNormRect_le_iff hM]
  constructor
  · intro h i
    rw [svdSingVal_eq_norm]
    have hbi := h (svdRightBasis A i)
    rwa [(svdRightBasis A).orthonormal.1 i, mul_one] at hbi
  · intro h x
    have hnorm_sq : ‖A.toEuclideanLin x‖ ^ 2 =
        ∑ i : Fin n, svdSingVal A i ^ 2 * inner ℝ (svdRightBasis A i) x ^ 2 := by
      have hvec := (rect_singular_system_exists A).2.2.2.1 x
      rw [hvec, ← real_inner_self_eq_norm_sq, sum_inner]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [inner_sum]
      rw [Finset.sum_eq_single i]
      · rw [inner_smul_left, inner_smul_right, svdLeftVec_inner]
        by_cases hi : 0 < svdSingVal A i
        · simp only [hi, and_self, ↓reduceIte, mul_one, conj_trivial]; ring
        · have h0 : svdSingVal A i = 0 := le_antisymm (not_lt.mp hi) (svdSingVal_nonneg A i)
          simp [h0]
      · intro j _ hji
        rw [inner_smul_left, inner_smul_right, svdLeftVec_inner]
        simp [Ne.symm hji]
      · intro h; exact absurd (Finset.mem_univ _) h
    have hx_sq : ∑ i : Fin n, inner ℝ (svdRightBasis A i) x ^ 2 = ‖x‖ ^ 2 := by
      have h := (svdRightBasis A).sum_sq_norm_inner_right x
      simpa [Real.norm_eq_abs, sq_abs] using h
    have hsq_le : ‖A.toEuclideanLin x‖ ^ 2 ≤ (M * ‖x‖) ^ 2 := by
      rw [hnorm_sq, mul_pow, ← hx_sq, Finset.mul_sum]
      refine Finset.sum_le_sum (fun i _ => ?_)
      have hsi : svdSingVal A i ^ 2 ≤ M ^ 2 :=
        pow_le_pow_left₀ (svdSingVal_nonneg A i) (h i) 2
      exact mul_le_mul_of_nonneg_right hsi (sq_nonneg _)
    nlinarith [norm_nonneg (A.toEuclideanLin x), mul_nonneg hM (norm_nonneg x)]

theorem rect_partialPolar_contractive {m n : ℕ} (A : Rect m n) :
    opNormRect (partialPolar A) ≤ 1 := by
  rw [opNormRect_le_iff zero_le_one]
  intro x
  rw [one_mul]
  have hnorm_sq : ‖(partialPolar A).toEuclideanLin x‖ ^ 2 =
      ∑ i : Fin n, if 0 < svdSingVal A i then inner ℝ (svdRightBasis A i) x ^ 2 else 0 := by
    rw [partialPolar_toEuclideanLin, ← real_inner_self_eq_norm_sq, sum_inner]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [inner_sum, Finset.sum_eq_single i]
    · rw [inner_smul_left, inner_smul_right, svdLeftVec_inner]
      by_cases hi : 0 < svdSingVal A i
      · simp only [hi, and_self, ↓reduceIte, mul_one, conj_trivial]; ring
      · simp [hi]
    · intro j _ hji
      rw [inner_smul_left, inner_smul_right, svdLeftVec_inner]
      simp [Ne.symm hji]
    · intro h; exact absurd (Finset.mem_univ _) h
  have hx_sq : ∑ i : Fin n, inner ℝ (svdRightBasis A i) x ^ 2 = ‖x‖ ^ 2 := by
    simpa [Real.norm_eq_abs, sq_abs] using (svdRightBasis A).sum_sq_norm_inner_right x
  have hle : ‖(partialPolar A).toEuclideanLin x‖ ^ 2 ≤ ‖x‖ ^ 2 := by
    rw [hnorm_sq, ← hx_sq]
    refine Finset.sum_le_sum (fun i _ => ?_)
    split_ifs <;> [exact le_rfl; exact sq_nonneg _]
  nlinarith [norm_nonneg ((partialPolar A).toEuclideanLin x), norm_nonneg x]

theorem rect_partialPolar_frobSq_rank {m n : ℕ} (A : Rect m n) :
    frobSqRect (partialPolar A) = (A.rank : ℝ) := by
  rw [← sum_norm_sq_orthonormalBasis_eq_frobSqRect (partialPolar A) (svdRightBasis A)]
  have hterm : ∀ i : Fin n, ‖(partialPolar A).toEuclideanLin (svdRightBasis A i)‖ ^ 2 =
      if 0 < svdSingVal A i then 1 else 0 := by
    intro i
    rw [partialPolar_toEuclideanLin]
    have hsimp : ∑ j : Fin n, (if 0 < svdSingVal A j then inner ℝ (svdRightBasis A j) (svdRightBasis A i) else 0) •
        svdLeftVec A j = (if 0 < svdSingVal A i then (1 : ℝ) else 0) • svdLeftVec A i := by
      rw [Finset.sum_eq_single i]
      · rw [real_inner_self_eq_norm_sq, (svdRightBasis A).orthonormal.1 i, one_pow]
      · intro j _ hji
        rw [(svdRightBasis A).orthonormal.2 hji]
        simp
      · intro h; exact absurd (Finset.mem_univ _) h
    rw [hsimp]
    by_cases hi : 0 < svdSingVal A i
    · simp only [hi, ↓reduceIte, one_smul, ← real_inner_self_eq_norm_sq, svdLeftVec_inner, and_self]
    · simp [hi]
  simp_rw [hterm, ← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_one]
  exact congr_arg (Nat.cast (R := ℝ)) (rect_singular_system_exists A).2.2.2.2.2.2

/-- Exact Frobenius inner product representation in the singular system of `A`. -/
theorem frobInner_eq_svd_sum {m n : ℕ} (A X : Rect m n) :
    frobInner A X =
      ∑ i : Fin n, svdSingVal A i * inner ℝ (svdLeftVec A i) (X.toEuclideanLin (svdRightBasis A i)) := by
  have hentry := (rect_singular_system_exists A).2.2.2.2.1
  unfold frobInner
  calc ∑ r : Fin m, ∑ c : Fin n, A r c * X r c
      = ∑ r : Fin m, ∑ c : Fin n,
          (∑ i : Fin n, svdSingVal A i * (svdLeftVec A i).ofLp r * (svdRightBasis A i).ofLp c) * X r c :=
        Finset.sum_congr rfl (fun r _ => Finset.sum_congr rfl (fun c _ => by rw [hentry r c]))
    _ = ∑ i : Fin n, svdSingVal A i *
          ∑ r : Fin m, (svdLeftVec A i).ofLp r * (∑ c : Fin n, X r c * (svdRightBasis A i).ofLp c) := by
        simp_rw [Finset.sum_mul]
        rw [Finset.sum_comm]
        calc ∑ c : Fin n, ∑ r : Fin m, ∑ i : Fin n,
              svdSingVal A i * (svdLeftVec A i).ofLp r * (svdRightBasis A i).ofLp c * X r c
            = ∑ r : Fin m, ∑ i : Fin n, ∑ c : Fin n,
                svdSingVal A i * (svdLeftVec A i).ofLp r * (svdRightBasis A i).ofLp c * X r c := by
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl (fun r _ => Finset.sum_comm)
          _ = ∑ i : Fin n, ∑ r : Fin m, ∑ c : Fin n,
                svdSingVal A i * (svdLeftVec A i).ofLp r * (svdRightBasis A i).ofLp c * X r c :=
              Finset.sum_comm
          _ = _ := by
              refine Finset.sum_congr rfl (fun i _ => ?_)
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl (fun r _ => ?_)
              rw [Finset.mul_sum, Finset.mul_sum]
              refine Finset.sum_congr rfl (fun c _ => by ring)
    _ = ∑ i : Fin n, svdSingVal A i * inner ℝ (svdLeftVec A i) (X.toEuclideanLin (svdRightBasis A i)) := by
        refine Finset.sum_congr rfl (fun i _ => ?_)
        congr 1
        rw [EuclideanSpace.inner_eq_star_dotProduct]
        unfold dotProduct
        refine Finset.sum_congr rfl (fun r _ => ?_)
        rw [toEuclideanLin_ofLp, star_trivial]
        unfold Matrix.mulVec dotProduct
        ring

/-- **Exact Rectangular Spectral-Nuclear Duality (`rect_spectral_nuclear_duality`):** -/
theorem rect_spectral_nuclear_duality {m n : ℕ} (E X : Rect m n) (hX : opNormRect X ≤ 1) :
    frobInner E X ≤ nuclearNormRect E := by
  rw [frobInner_eq_svd_sum]
  unfold nuclearNormRect
  refine Finset.sum_le_sum (fun i _ => ?_)
  by_cases hi : 0 < svdSingVal E i
  · have hu : ‖svdLeftVec E i‖ = 1 := by
      have h1 : inner ℝ (svdLeftVec E i) (svdLeftVec E i) = 1 := by
        rw [svdLeftVec_inner]; simp [hi]
      rw [real_inner_self_eq_norm_sq] at h1
      nlinarith [norm_nonneg (svdLeftVec E i)]
    have hcs : inner ℝ (svdLeftVec E i) (X.toEuclideanLin (svdRightBasis E i)) ≤ 1 := by
      calc inner ℝ (svdLeftVec E i) (X.toEuclideanLin (svdRightBasis E i))
          ≤ ‖svdLeftVec E i‖ * ‖X.toEuclideanLin (svdRightBasis E i)‖ := real_inner_le_norm _ _
        _ = ‖X.toEuclideanLin (svdRightBasis E i)‖ := by rw [hu, one_mul]
        _ ≤ opNormRect X * ‖svdRightBasis E i‖ := opNormRect_mulVec_le X _
        _ ≤ 1 * 1 := by
            rw [(svdRightBasis E).orthonormal.1 i]
            exact mul_le_mul_of_nonneg_right hX zero_le_one
        _ = 1 := one_mul 1
    calc svdSingVal E i * inner ℝ (svdLeftVec E i) (X.toEuclideanLin (svdRightBasis E i))
        ≤ svdSingVal E i * 1 := mul_le_mul_of_nonneg_left hcs (svdSingVal_nonneg E i)
      _ = svdSingVal E i := mul_one _
  · have h0 : svdSingVal E i = 0 := le_antisymm (not_lt.mp hi) (svdSingVal_nonneg E i)
    simp [h0]

/-- **Exact Attainment by Canonical Partial Polar (`rect_partialPolar_attains`):** -/
theorem rect_partialPolar_attains {m n : ℕ} (E : Rect m n) :
    frobInner E (partialPolar E) = nuclearNormRect E := by
  rw [frobInner_eq_svd_sum]
  unfold nuclearNormRect
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [partialPolar_toEuclideanLin]
  have hsimp : ∑ j : Fin n, (if 0 < svdSingVal E j then inner ℝ (svdRightBasis E j) (svdRightBasis E i) else 0) •
      svdLeftVec E j = (if 0 < svdSingVal E i then (1 : ℝ) else 0) • svdLeftVec E i := by
    rw [Finset.sum_eq_single i]
    · rw [real_inner_self_eq_norm_sq, (svdRightBasis E).orthonormal.1 i, one_pow]
    · intro j _ hji; rw [(svdRightBasis E).orthonormal.2 hji]; simp
    · intro h; exact absurd (Finset.mem_univ _) h
  rw [hsimp]
  by_cases hi : 0 < svdSingVal E i
  · simp only [hi, ↓reduceIte, one_smul, svdLeftVec_inner, and_self, mul_one]
  · have h0 : svdSingVal E i = 0 := le_antisymm (not_lt.mp hi) (svdSingVal_nonneg E i)
    simp [h0]

/-- **Canonical Partial Polar Is an Exact Spectral-Ball Dual Witness (`rect_partialPolar_isDualWitness`):** -/
theorem rect_partialPolar_isDualWitness {m n : ℕ} (E : Rect m n) :
    IsDualWitness frobInner opNormRect E (partialPolar E) :=
  ⟨rect_partialPolar_contractive E, fun X hX =>
    (rect_spectral_nuclear_duality E X hX).trans (le_of_eq (rect_partialPolar_attains E).symm)⟩

/-- Partial polar factor built from an arbitrary chosen orthonormal Gram eigenbasis `(b, lam)`. -/
noncomputable def partialPolarFromBasis {m n : ℕ} (A : Rect m n)
    (b : OrthonormalBasis (Fin n) ℝ (Vec n)) (lam : Fin n → ℝ) : Rect m n :=
  Matrix.of (fun r c =>
    ∑ i : Fin n,
      (if 0 < lam i then (1 / Real.sqrt (lam i)) * (A.toEuclideanLin (b i)).ofLp r * (b i).ofLp c
       else 0))

theorem partialPolarFromBasis_toEuclideanLin {m n : ℕ} (A : Rect m n)
    (b : OrthonormalBasis (Fin n) ℝ (Vec n)) (lam : Fin n → ℝ) (x : Vec n) :
    (partialPolarFromBasis A b lam).toEuclideanLin x =
      ∑ i : Fin n, (if 0 < lam i then (1 / Real.sqrt (lam i)) * inner ℝ (b i) x else 0) •
        A.toEuclideanLin (b i) := by
  ext r
  rw [toEuclideanLin_ofLp]
  have hsum_ofLp : ∀ (f : Fin n → Vec m), (∑ i : Fin n, f i).ofLp r = ∑ i : Fin n, (f i).ofLp r :=
    fun f => by simp
  rw [hsum_ofLp]
  unfold Matrix.mulVec dotProduct partialPolarFromBasis
  simp only [Matrix.of_apply]
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  by_cases hi : 0 < lam i
  · simp only [hi, ↓reduceIte, PiLp.smul_apply, smul_eq_mul]
    rw [EuclideanSpace.inner_eq_star_dotProduct]
    unfold dotProduct
    simp_rw [star_trivial]
    rw [Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl (fun c _ => by ring)
  · simp [hi]

/-- Eigenspace action of `partialPolarFromBasis`: for ANY orthonormal eigenbasis `(b, lam)` of `Aᵀ A`
and ANY eigenvector `(Aᵀ A) v = μ v`, `partialPolarFromBasis A b lam` maps `v` to `(1 / √μ) • A v`
when `0 < μ` and to `0` when `μ ≤ 0` (independent of how degenerate eigenspaces are diagonalized!). -/
theorem partialPolarFromBasis_on_eigenvector {m n : ℕ} (A : Rect m n)
    (b : OrthonormalBasis (Fin n) ℝ (Vec n)) (lam : Fin n → ℝ)
    (heig : ∀ i : Fin n, (A.transpose * A).toEuclideanLin (b i) = lam i • b i)
    {v : Vec n} {μ : ℝ} (hv : (A.transpose * A).toEuclideanLin v = μ • v) :
    (partialPolarFromBasis A b lam).toEuclideanLin v =
      if 0 < μ then (1 / Real.sqrt μ) • A.toEuclideanLin v else 0 := by
  have horth : ∀ i : Fin n, lam i ≠ μ → inner ℝ (b i) v = 0 := by
    intro i hne
    have hsym := gram_isSymmetric A (b i) v
    rw [heig i, hv, inner_smul_left, inner_smul_right, conj_trivial] at hsym
    have hdiff : (lam i - μ) * inner ℝ (b i) v = 0 := by linarith
    exact (mul_eq_zero.mp hdiff).resolve_left (sub_ne_zero.mpr hne)
  rw [partialPolarFromBasis_toEuclideanLin]
  by_cases hμ : 0 < μ
  · simp only [hμ, ↓reduceIte]
    have hv_exp : A.toEuclideanLin v = ∑ i : Fin n, inner ℝ (b i) v • A.toEuclideanLin (b i) := by
      have hx : v = ∑ i : Fin n, inner ℝ (b i) v • b i := (b.sum_repr' v).symm
      conv_lhs => rw [hx]
      rw [map_sum]
      exact Finset.sum_congr rfl (fun i _ => map_smul _ _ _)
    rw [hv_exp, Finset.smul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    by_cases hlm : lam i = μ
    · rw [hlm]
      simp only [hμ, ↓reduceIte, smul_smul]
    · rw [horth i hlm]; simp
  · simp only [hμ, ↓reduceIte]
    refine Finset.sum_eq_zero (fun i _ => ?_)
    by_cases hli : 0 < lam i
    · have hne : lam i ≠ μ := by linarith
      simp only [hli, horth i hne, ↓reduceIte, mul_zero, zero_smul]
    · simp [hli]

/-- **Eigenbasis Independence of Canonical Partial Polar (`partialPolar_basis_independent`):**
For ANY two orthonormal eigenbases `(b₁, lam₁)` and `(b₂, lam₂)` of `Aᵀ A` (even with arbitrary
rotations inside repeated/degenerate singular subspaces!), `partialPolarFromBasis A b₁ lam₁ =
partialPolarFromBasis A b₂ lam₂`, and BOTH equal the canonical `partialPolar A`! -/
theorem partialPolar_basis_independent {m n : ℕ} (A : Rect m n)
    (b₁ b₂ : OrthonormalBasis (Fin n) ℝ (Vec n)) (lam₁ lam₂ : Fin n → ℝ)
    (heig₁ : ∀ i : Fin n, (A.transpose * A).toEuclideanLin (b₁ i) = lam₁ i • b₁ i)
    (heig₂ : ∀ i : Fin n, (A.transpose * A).toEuclideanLin (b₂ i) = lam₂ i • b₂ i) :
    partialPolarFromBasis A b₁ lam₁ = partialPolarFromBasis A b₂ lam₂ ∧
    partialPolarFromBasis A b₁ lam₁ = partialPolar A := by
  have heq_any : ∀ (bA bB : OrthonormalBasis (Fin n) ℝ (Vec n)) (lA lB : Fin n → ℝ),
      (∀ i, (A.transpose * A).toEuclideanLin (bA i) = lA i • bA i) →
      (∀ i, (A.transpose * A).toEuclideanLin (bB i) = lB i • bB i) →
      partialPolarFromBasis A bA lA = partialPolarFromBasis A bB lB := by
    intro bA bB lA lB hA hB
    have hlin : ∀ x : Vec n,
        (partialPolarFromBasis A bA lA).toEuclideanLin x =
          (partialPolarFromBasis A bB lB).toEuclideanLin x := by
      intro x
      have hx : x = ∑ i : Fin n, inner ℝ (bA i) x • bA i := (bA.sum_repr' x).symm
      rw [hx, map_sum, map_sum]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [map_smul, map_smul]
      congr 1
      rw [partialPolarFromBasis_on_eigenvector A bA lA hA (hA i),
          partialPolarFromBasis_on_eigenvector A bB lB hB (hA i)]
    ext r c
    let ec : Vec n := (EuclideanSpace.equiv (Fin n) ℝ).symm (fun k => if k = c then 1 else 0)
    have hr := congr_arg (fun v : Vec m => v.ofLp r) (hlin ec)
    simpa [toEuclideanLin_ofLp, Matrix.mulVec, dotProduct, ec] using hr
  have hcanon_eq : partialPolarFromBasis A (svdRightBasis A) (svdEigVal A) = partialPolar A := by
    ext r c
    unfold partialPolarFromBasis partialPolar svdLeftVec
    simp only [Matrix.of_apply]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    have hiff : 0 < svdEigVal A i ↔ 0 < svdSingVal A i := by
      constructor
      · intro h; unfold svdSingVal; exact Real.sqrt_pos.mpr h
      · intro h
        have hsq := svdSingVal_sq A i
        rw [← svdEigVal_eq_norm_sq] at hsq
        rw [← hsq]; exact sq_pos_of_pos h
    by_cases hi : 0 < svdEigVal A i
    · have hsi : 0 < svdSingVal A i := hiff.mp hi
      simp only [hi, hsi, ↓reduceIte]
      change (1 / Real.sqrt (svdEigVal A i)) * (A.toEuclideanLin (svdRightBasis A i)).ofLp r *
          (svdRightBasis A i).ofLp c =
        ((svdSingVal A i)⁻¹ * (A.toEuclideanLin (svdRightBasis A i)).ofLp r) *
          (svdRightBasis A i).ofLp c
      unfold svdSingVal
      ring
    · have hsi : ¬ (0 < svdSingVal A i) := fun h => hi (hiff.mpr h)
      simp [hi, hsi]
  have hcanon_eig : ∀ i : Fin n,
      (A.transpose * A).toEuclideanLin (svdRightBasis A i) = svdEigVal A i • svdRightBasis A i :=
    fun i => (gram_isSymmetric A).apply_eigenvectorBasis finrank_euclideanSpace_fin i
  exact ⟨heq_any b₁ b₂ lam₁ lam₂ heig₁ heig₂,
    (heq_any b₁ (svdRightBasis A) lam₁ (svdEigVal A) heig₁ hcanon_eig).trans hcanon_eq⟩

/-- **Positive Scale Invariance of `partialPolar` (`polar_positive_scale_invariant`):**
For every `a > 0` and every `E ∈ ℝ^{m × n}`, `partialPolar (a • E) = partialPolar E`. -/
theorem polar_positive_scale_invariant {m n : ℕ} (E : Rect m n) {a : ℝ} (ha : 0 < a) :
    partialPolar (a • E) = partialPolar E := by
  have hlin : ∀ x : Vec n, (partialPolar (a • E)).toEuclideanLin x = (partialPolar E).toEuclideanLin x := by
    intro x
    have hx : x = ∑ i : Fin n, inner ℝ (svdRightBasis E i) x • svdRightBasis E i :=
      ((svdRightBasis E).sum_repr' x).symm
    rw [hx, map_sum, map_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [map_smul, map_smul]
    congr 1
    -- Show partialPolar(a•E) (v_i) = partialPolar(E) (v_i) for every right singular vector v_i of E!
    let vi := svdRightBasis E i
    have hGram_E : (E.transpose * E).toEuclideanLin vi = svdEigVal E i • vi :=
      (gram_isSymmetric E).apply_eigenvectorBasis finrank_euclideanSpace_fin i
    have hGram_aE : ((a • E).transpose * (a • E)).toEuclideanLin vi = (a ^ 2 * svdEigVal E i) • vi := by
      have hmat : (a • E).transpose * (a • E) = (a ^ 2) • (E.transpose * E) := by
        rw [Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, sq]
      rw [hmat, map_smul, LinearMap.smul_apply, hGram_E, smul_smul]
    have h_orth : ∀ j : Fin n, svdEigVal (a • E) j ≠ a ^ 2 * svdEigVal E i →
        inner ℝ (svdRightBasis (a • E) j) vi = 0 := by
      intro j hne
      have hj := (gram_isSymmetric (a • E)).apply_eigenvectorBasis finrank_euclideanSpace_fin j
      have hsym : inner ℝ (((a • E).transpose * (a • E)).toEuclideanLin (svdRightBasis (a • E) j)) vi =
          inner ℝ (svdRightBasis (a • E) j) (((a • E).transpose * (a • E)).toEuclideanLin vi) :=
        gram_isSymmetric (a • E) (svdRightBasis (a • E) j) vi
      change inner ℝ (((a • E).transpose * (a • E)).toEuclideanLin
          ((gram_isSymmetric (a • E)).eigenvectorBasis finrank_euclideanSpace_fin j)) vi = _ at hsym
      rw [hj, hGram_aE, inner_smul_left, inner_smul_right, conj_trivial] at hsym
      have hdiff : (svdEigVal (a • E) j - a ^ 2 * svdEigVal E i) * inner ℝ (svdRightBasis (a • E) j) vi = 0 := by
        change (svdEigVal (a • E) j) * inner ℝ (svdRightBasis (a • E) j) vi = _ at hsym
        linarith
      exact (mul_eq_zero.mp hdiff).resolve_left (sub_ne_zero.mpr hne)
    rw [partialPolar_toEuclideanLin (a • E) vi, partialPolar_toEuclideanLin E vi]
    have hrhs : ∑ j : Fin n, (if 0 < svdSingVal E j then inner ℝ (svdRightBasis E j) vi else 0) • svdLeftVec E j =
        (if 0 < svdSingVal E i then (1 : ℝ) else 0) • svdLeftVec E i := by
      rw [Finset.sum_eq_single i]
      · dsimp only [vi]
        rw [real_inner_self_eq_norm_sq, (svdRightBasis E).orthonormal.1 i, one_pow]
      · intro j _ hji; dsimp only [vi]; rw [(svdRightBasis E).orthonormal.2 hji]; simp
      · intro h; exact absurd (Finset.mem_univ _) h
    rw [hrhs]
    by_cases hi : 0 < svdSingVal E i
    · simp only [hi, ↓reduceIte, one_smul]
      have hlhs : ∑ j : Fin n,
          (if 0 < svdSingVal (a • E) j then inner ℝ (svdRightBasis (a • E) j) vi else 0) •
            svdLeftVec (a • E) j =
          (a * svdSingVal E i)⁻¹ • (a • E).toEuclideanLin vi := by
        have hdecomp : (a • E).toEuclideanLin vi =
            ∑ j : Fin n, (svdSingVal (a • E) j * inner ℝ (svdRightBasis (a • E) j) vi) •
              svdLeftVec (a • E) j := (rect_singular_system_exists (a • E)).2.2.2.1 vi
        rw [hdecomp, Finset.smul_sum]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases heq : svdEigVal (a • E) j = a ^ 2 * svdEigVal E i
        · have hsj : svdSingVal (a • E) j = a * svdSingVal E i := by
            unfold svdSingVal
            rw [heq, Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq (le_of_lt ha)]
          have hsj_pos : 0 < svdSingVal (a • E) j := by rw [hsj]; exact mul_pos ha hi
          simp only [hsj_pos, ↓reduceIte]
          rw [hsj, smul_smul]
          congr 1
          have hne : a * svdSingVal E i ≠ 0 := ne_of_gt (mul_pos ha hi)
          field_simp [hne]
        · rw [h_orth j heq]
          simp
      rw [hlhs, map_smul, LinearMap.smul_apply, smul_smul]
      unfold svdLeftVec
      simp only [hi, ↓reduceIte]
      congr 1
      have ha_ne : a ≠ 0 := ne_of_gt ha
      have hsi_ne : svdSingVal E i ≠ 0 := ne_of_gt hi
      field_simp [ha_ne, hsi_ne]
    · simp only [hi, ↓reduceIte, zero_smul]
      have h0 : svdEigVal E i = 0 := by
        have hs0 : svdSingVal E i = 0 := le_antisymm (not_lt.mp hi) (svdSingVal_nonneg E i)
        have := svdSingVal_sq E i
        rw [hs0, zero_pow (by norm_num), ← svdEigVal_eq_norm_sq] at this
        exact this.symm
      refine Finset.sum_eq_zero (fun j _ => ?_)
      by_cases hj : 0 < svdSingVal (a • E) j
      · have heig_pos : 0 < svdEigVal (a • E) j := by
          have := svdSingVal_sq (a • E) j
          rw [← svdEigVal_eq_norm_sq] at this
          rw [← this]; exact sq_pos_of_pos hj
        have hne : svdEigVal (a • E) j ≠ a ^ 2 * svdEigVal E i := by
          rw [h0, mul_zero]; exact ne_of_gt heig_pos
        simp only [hj, h_orth j hne, ↓reduceIte, zero_smul]
      · simp [hj]
  ext r c
  let ec : Vec n := (EuclideanSpace.equiv (Fin n) ℝ).symm (fun k => if k = c then 1 else 0)
  have hr := congr_arg (fun v : Vec m => v.ofLp r) (hlin ec)
  simpa [toEuclideanLin_ofLp, Matrix.mulVec, dotProduct, ec] using hr

/-- RMS-to-RMS operator norm `√(n/m) ‖A‖_{2→2}`. -/
noncomputable def rmsOpNorm {m n : ℕ} (A : Rect m n) : ℝ :=
  Real.sqrt ((n : ℝ) / (m : ℝ)) * opNormRect A

/-- **RMS-to-RMS Norm Equals `√(n/m)` Times Spectral Norm (`rms_operator_eq_scaled_spectral`):** -/
theorem rms_operator_eq_scaled_spectral {m n : ℕ} (hm : 0 < m) (hn : 0 < n) (A : Rect m n) :
    (∀ x : Vec n, ‖A.toEuclideanLin x‖ / Real.sqrt (m : ℝ) ≤
      rmsOpNorm A * (‖x‖ / Real.sqrt (n : ℝ))) ∧
    (∀ M : ℝ, 0 ≤ M →
      (∀ x : Vec n, ‖A.toEuclideanLin x‖ / Real.sqrt (m : ℝ) ≤ M * (‖x‖ / Real.sqrt (n : ℝ))) →
      rmsOpNorm A ≤ M) := by
  have hm_pos : 0 < Real.sqrt (m : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hm)
  have hn_pos : 0 < Real.sqrt (n : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn)
  have hsqrt_div : Real.sqrt ((n : ℝ) / (m : ℝ)) = Real.sqrt (n : ℝ) / Real.sqrt (m : ℝ) :=
    Real.sqrt_div (Nat.cast_nonneg n) (m : ℝ)
  constructor
  · intro x
    unfold rmsOpNorm
    rw [hsqrt_div]
    have hle := opNormRect_mulVec_le A x
    have h1 : ‖A.toEuclideanLin x‖ / Real.sqrt (m : ℝ) ≤
        (opNormRect A * ‖x‖) / Real.sqrt (m : ℝ) :=
      div_le_div_of_nonneg_right hle (le_of_lt hm_pos)
    calc ‖A.toEuclideanLin x‖ / Real.sqrt (m : ℝ)
        ≤ (opNormRect A * ‖x‖) / Real.sqrt (m : ℝ) := h1
      _ = Real.sqrt (n : ℝ) / Real.sqrt (m : ℝ) * opNormRect A * (‖x‖ / Real.sqrt (n : ℝ)) := by
          field_simp [ne_of_gt hm_pos, ne_of_gt hn_pos]
  · intro M hM hbound
    unfold rmsOpNorm
    rw [hsqrt_div]
    have hspec : opNormRect A ≤ M * Real.sqrt (m : ℝ) / Real.sqrt (n : ℝ) := by
      rw [opNormRect_le_iff (div_nonneg (mul_nonneg hM (le_of_lt hm_pos)) (le_of_lt hn_pos))]
      intro x
      have hx := hbound x
      rw [div_le_iff₀ hm_pos] at hx
      calc ‖A.toEuclideanLin x‖
          ≤ M * (‖x‖ / Real.sqrt (n : ℝ)) * Real.sqrt (m : ℝ) := hx
        _ = M * Real.sqrt (m : ℝ) / Real.sqrt (n : ℝ) * ‖x‖ := by ring
    calc Real.sqrt (n : ℝ) / Real.sqrt (m : ℝ) * opNormRect A
        ≤ Real.sqrt (n : ℝ) / Real.sqrt (m : ℝ) * (M * Real.sqrt (m : ℝ) / Real.sqrt (n : ℝ)) :=
          mul_le_mul_of_nonneg_left hspec (div_nonneg (le_of_lt hn_pos) (le_of_lt hm_pos))
      _ = M := by field_simp [ne_of_gt hm_pos, ne_of_gt hn_pos]

/-- **RMS-to-RMS Operator Dual Norm (`rms_operator_dual`) & Optimal Partial Polar Witness
(`rms_operator_partialPolar_optimal`):** -/
theorem rms_operator_dual {m n : ℕ} (hm : 0 < m) (hn : 0 < n) (E X : Rect m n)
    (hX : rmsOpNorm X ≤ 1) :
    frobInner E X ≤ Real.sqrt ((m : ℝ) / (n : ℝ)) * nuclearNormRect E := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have h1 : Real.sqrt ((n : ℝ) / (m : ℝ)) * Real.sqrt ((m : ℝ) / (n : ℝ)) = 1 := by
    rw [← Real.sqrt_mul (div_nonneg (le_of_lt hn_pos) (le_of_lt hm_pos))]
    have : (n : ℝ) / (m : ℝ) * ((m : ℝ) / (n : ℝ)) = 1 := by
      field_simp [ne_of_gt hm_pos, ne_of_gt hn_pos]
    rw [this, Real.sqrt_one]
  have hscale : opNormRect (Real.sqrt ((n : ℝ) / (m : ℝ)) • X) ≤ 1 := by
    rw [opNormRect_le_iff zero_le_one]
    intro x
    rw [map_smul, LinearMap.smul_apply, norm_smul,
        Real.norm_of_nonneg (Real.sqrt_nonneg _), one_mul]
    calc Real.sqrt ((n : ℝ) / (m : ℝ)) * ‖X.toEuclideanLin x‖
        ≤ Real.sqrt ((n : ℝ) / (m : ℝ)) * (opNormRect X * ‖x‖) :=
          mul_le_mul_of_nonneg_left (opNormRect_mulVec_le X x) (Real.sqrt_nonneg _)
      _ = rmsOpNorm X * ‖x‖ := by unfold rmsOpNorm; ring
      _ ≤ 1 * ‖x‖ := mul_le_mul_of_nonneg_right hX (norm_nonneg x)
      _ = ‖x‖ := one_mul _
  have hd := rect_spectral_nuclear_duality E (Real.sqrt ((n : ℝ) / (m : ℝ)) • X) hscale
  rw [frobInner_symm, frobInner_smul_left, frobInner_symm] at hd
  have hmul := mul_le_mul_of_nonneg_left hd (Real.sqrt_nonneg ((m : ℝ) / (n : ℝ)))
  have hlhs : Real.sqrt ((m : ℝ) / (n : ℝ)) * (Real.sqrt ((n : ℝ) / (m : ℝ)) * frobInner E X) =
      frobInner E X := by
    calc Real.sqrt ((m : ℝ) / (n : ℝ)) * (Real.sqrt ((n : ℝ) / (m : ℝ)) * frobInner E X)
        = (Real.sqrt ((n : ℝ) / (m : ℝ)) * Real.sqrt ((m : ℝ) / (n : ℝ))) * frobInner E X := by ring
      _ = frobInner E X := by rw [h1, one_mul]
  linarith

theorem rms_operator_partialPolar_optimal {m n : ℕ} (hm : 0 < m) (hn : 0 < n) (E : Rect m n) :
    let U := Real.sqrt ((m : ℝ) / (n : ℝ)) • partialPolar E
    frobInner E U = Real.sqrt ((m : ℝ) / (n : ℝ)) * nuclearNormRect E ∧
    IsDualWitness frobInner rmsOpNorm E U := by
  dsimp only
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have h1 : Real.sqrt ((n : ℝ) / (m : ℝ)) * Real.sqrt ((m : ℝ) / (n : ℝ)) = 1 := by
    rw [← Real.sqrt_mul (div_nonneg (le_of_lt hn_pos) (le_of_lt hm_pos))]
    have : (n : ℝ) / (m : ℝ) * ((m : ℝ) / (n : ℝ)) = 1 := by
      field_simp [ne_of_gt hm_pos, ne_of_gt hn_pos]
    rw [this, Real.sqrt_one]
  have hatt : frobInner E (Real.sqrt ((m : ℝ) / (n : ℝ)) • partialPolar E) =
      Real.sqrt ((m : ℝ) / (n : ℝ)) * nuclearNormRect E := by
    rw [frobInner_symm, frobInner_smul_left, frobInner_symm, rect_partialPolar_attains]
  have hfeas : rmsOpNorm (Real.sqrt ((m : ℝ) / (n : ℝ)) • partialPolar E) ≤ 1 := by
    unfold rmsOpNorm
    have hop : opNormRect (Real.sqrt ((m : ℝ) / (n : ℝ)) • partialPolar E) ≤
        Real.sqrt ((m : ℝ) / (n : ℝ)) := by
      rw [opNormRect_le_iff (Real.sqrt_nonneg _)]
      intro x
      rw [map_smul, LinearMap.smul_apply, norm_smul, Real.norm_of_nonneg (Real.sqrt_nonneg _)]
      have hc := (opNormRect_le_iff zero_le_one).mp (rect_partialPolar_contractive E) x
      rw [one_mul] at hc
      exact mul_le_mul_of_nonneg_left hc (Real.sqrt_nonneg _)
    calc Real.sqrt ((n : ℝ) / (m : ℝ)) * opNormRect (Real.sqrt ((m : ℝ) / (n : ℝ)) • partialPolar E)
        ≤ Real.sqrt ((n : ℝ) / (m : ℝ)) * Real.sqrt ((m : ℝ) / (n : ℝ)) :=
          mul_le_mul_of_nonneg_left hop (Real.sqrt_nonneg _)
      _ = 1 := h1
  exact ⟨hatt, hfeas, fun X hX => (rms_operator_dual hm hn E X hX).trans (le_of_eq hatt.symm)⟩

/-- **Blockwise Max-Spectral Dual (`block_max_spectral_dual`):**
For `B` independent `k × k` Clos-3 leg blocks, maximizing `∑_j ⟨E_j, X_j⟩` under
`∀ j, ‖X_j‖_{2→2} ≤ 1` attains `∑_j ‖E_j‖_*` via independent blockwise `partialPolar (E j)`. -/
theorem block_max_spectral_dual {B k : ℕ} (E : Fin B → Rect k k) :
    (∀ X : Fin B → Rect k k, (∀ j, opNormRect (X j) ≤ 1) →
      ∑ j : Fin B, frobInner (E j) (X j) ≤ ∑ j : Fin B, nuclearNormRect (E j)) ∧
    (∀ j, opNormRect (partialPolar (E j)) ≤ 1) ∧
    ∑ j : Fin B, frobInner (E j) (partialPolar (E j)) = ∑ j : Fin B, nuclearNormRect (E j) :=
  ⟨fun X hX => Finset.sum_le_sum (fun j _ => rect_spectral_nuclear_duality (E j) (X j) (hX j)),
   fun j => rect_partialPolar_contractive (E j),
   Finset.sum_congr rfl (fun j _ => rect_partialPolar_attains (E j))⟩

/-- Euclidean row vector `row_i(A) ∈ Vec d`. -/
noncomputable def matRowVec {V d : ℕ} (A : Rect V d) (i : Fin V) : Vec d :=
  (EuclideanSpace.equiv (Fin d) ℝ).symm (A i)

/-- **Embedding Row-RMS Dual Geometry (`embedding_row_rms_dual`):**
Under `∀ i, ‖X_i‖₂ / √d ≤ 1`, `⟨E, X⟩ ≤ √d ∑_i ‖E_i‖₂`, attained by `U_i = √d E_i / ‖E_i‖₂`. -/
theorem embedding_row_rms_dual {V d : ℕ} (hd : 0 < d) (E : Rect V d) :
    let U : Rect V d := fun i c =>
      if 0 < ‖matRowVec E i‖ then Real.sqrt (d : ℝ) * (E i c / ‖matRowVec E i‖) else 0
    (∀ X : Rect V d, (∀ i, ‖matRowVec X i‖ / Real.sqrt (d : ℝ) ≤ 1) →
      frobInner E X ≤ Real.sqrt (d : ℝ) * ∑ i : Fin V, ‖matRowVec E i‖) ∧
    (∀ i, ‖matRowVec U i‖ / Real.sqrt (d : ℝ) ≤ 1) ∧
    frobInner E U = Real.sqrt (d : ℝ) * ∑ i : Fin V, ‖matRowVec E i‖ := by
  dsimp only
  have hd_pos : 0 < Real.sqrt (d : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hd)
  let U : Rect V d := fun i c =>
    if 0 < ‖matRowVec E i‖ then Real.sqrt (d : ℝ) * (E i c / ‖matRowVec E i‖) else 0
  have hrow_ip : ∀ (A B : Rect V d) (i : Fin V),
      ∑ c : Fin d, A i c * B i c = inner ℝ (matRowVec A i) (matRowVec B i) := by
    intro A B i
    rw [EuclideanSpace.inner_eq_star_dotProduct]
    unfold dotProduct matRowVec
    refine Finset.sum_congr rfl (fun c _ => by simp [mul_comm])
  have hU_eq_pos : ∀ i, 0 < ‖matRowVec E i‖ →
      matRowVec U i = (Real.sqrt (d : ℝ) / ‖matRowVec E i‖) • matRowVec E i := by
    intro i hpos
    ext c
    change (if 0 < ‖matRowVec E i‖ then Real.sqrt (d : ℝ) * (E i c / ‖matRowVec E i‖) else 0) =
      (Real.sqrt (d : ℝ) / ‖matRowVec E i‖) * E i c
    simp only [hpos, ↓reduceIte]; ring
  have hU_eq_zero : ∀ i, ¬ (0 < ‖matRowVec E i‖) → matRowVec U i = 0 := by
    intro i hpos
    ext c
    change (if 0 < ‖matRowVec E i‖ then Real.sqrt (d : ℝ) * (E i c / ‖matRowVec E i‖) else 0) = 0
    simp only [hpos, ↓reduceIte]
  refine ⟨?_, ?_, ?_⟩
  · intro X hX
    unfold frobInner
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun i _ => ?_)
    rw [hrow_ip E X i]
    have hXi : ‖matRowVec X i‖ ≤ Real.sqrt (d : ℝ) := (div_le_one hd_pos).mp (hX i)
    calc inner ℝ (matRowVec E i) (matRowVec X i)
        ≤ ‖matRowVec E i‖ * ‖matRowVec X i‖ := real_inner_le_norm _ _
      _ ≤ ‖matRowVec E i‖ * Real.sqrt (d : ℝ) := mul_le_mul_of_nonneg_left hXi (norm_nonneg _)
      _ = Real.sqrt (d : ℝ) * ‖matRowVec E i‖ := mul_comm _ _
  · intro i
    rw [div_le_one hd_pos]
    by_cases hpos : 0 < ‖matRowVec E i‖
    · rw [hU_eq_pos i hpos, norm_smul, Real.norm_of_nonneg (div_nonneg (le_of_lt hd_pos) (le_of_lt hpos)),
          div_mul_cancel₀ _ (ne_of_gt hpos)]
    · rw [hU_eq_zero i hpos, norm_zero]
      exact le_of_lt hd_pos
  · unfold frobInner
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [hrow_ip E U i]
    by_cases hpos : 0 < ‖matRowVec E i‖
    · rw [hU_eq_pos i hpos, inner_smul_right, real_inner_self_eq_norm_sq]
      field_simp [ne_of_gt hpos]
    · have hE0 : ‖matRowVec E i‖ = 0 := le_antisymm (not_lt.mp hpos) (norm_nonneg _)
      rw [hU_eq_zero i hpos, inner_zero_right, hE0, mul_zero]

/-- **LM-Head Row-Logit Dual Geometry (`head_row_logit_dual`):**
Under `∀ i, √d ‖X_i‖₂ ≤ 1`, `⟨E, X⟩ ≤ (1 / √d) ∑_i ‖E_i‖₂`, attained by `U_i = (1 / √d) E_i / ‖E_i‖₂`. -/
theorem head_row_logit_dual {V d : ℕ} (hd : 0 < d) (E : Rect V d) :
    let U : Rect V d := fun i c =>
      if 0 < ‖matRowVec E i‖ then (1 / Real.sqrt (d : ℝ)) * (E i c / ‖matRowVec E i‖) else 0
    (∀ X : Rect V d, (∀ i, Real.sqrt (d : ℝ) * ‖matRowVec X i‖ ≤ 1) →
      frobInner E X ≤ (1 / Real.sqrt (d : ℝ)) * ∑ i : Fin V, ‖matRowVec E i‖) ∧
    (∀ i, Real.sqrt (d : ℝ) * ‖matRowVec U i‖ ≤ 1) ∧
    frobInner E U = (1 / Real.sqrt (d : ℝ)) * ∑ i : Fin V, ‖matRowVec E i‖ := by
  dsimp only
  have hd_pos : 0 < Real.sqrt (d : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hd)
  let U : Rect V d := fun i c =>
    if 0 < ‖matRowVec E i‖ then (1 / Real.sqrt (d : ℝ)) * (E i c / ‖matRowVec E i‖) else 0
  have hrow_ip : ∀ (A B : Rect V d) (i : Fin V),
      ∑ c : Fin d, A i c * B i c = inner ℝ (matRowVec A i) (matRowVec B i) := by
    intro A B i
    rw [EuclideanSpace.inner_eq_star_dotProduct]
    unfold dotProduct matRowVec
    refine Finset.sum_congr rfl (fun c _ => by simp [mul_comm])
  have hU_eq_pos : ∀ i, 0 < ‖matRowVec E i‖ →
      matRowVec U i = (1 / (Real.sqrt (d : ℝ) * ‖matRowVec E i‖)) • matRowVec E i := by
    intro i hpos
    ext c
    change (if 0 < ‖matRowVec E i‖ then (1 / Real.sqrt (d : ℝ)) * (E i c / ‖matRowVec E i‖) else 0) =
      (1 / (Real.sqrt (d : ℝ) * ‖matRowVec E i‖)) * E i c
    simp only [hpos, ↓reduceIte]; ring
  have hU_eq_zero : ∀ i, ¬ (0 < ‖matRowVec E i‖) → matRowVec U i = 0 := by
    intro i hpos
    ext c
    change (if 0 < ‖matRowVec E i‖ then (1 / Real.sqrt (d : ℝ)) * (E i c / ‖matRowVec E i‖) else 0) = 0
    simp only [hpos, ↓reduceIte]
  refine ⟨?_, ?_, ?_⟩
  · intro X hX
    unfold frobInner
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun i _ => ?_)
    rw [hrow_ip E X i]
    have hXi : ‖matRowVec X i‖ ≤ 1 / Real.sqrt (d : ℝ) := by
      rw [le_div_iff₀' hd_pos]; exact hX i
    calc inner ℝ (matRowVec E i) (matRowVec X i)
        ≤ ‖matRowVec E i‖ * ‖matRowVec X i‖ := real_inner_le_norm _ _
      _ ≤ ‖matRowVec E i‖ * (1 / Real.sqrt (d : ℝ)) := mul_le_mul_of_nonneg_left hXi (norm_nonneg _)
      _ = (1 / Real.sqrt (d : ℝ)) * ‖matRowVec E i‖ := mul_comm _ _
  · intro i
    by_cases hpos : 0 < ‖matRowVec E i‖
    · rw [hU_eq_pos i hpos, norm_smul, Real.norm_of_nonneg (by positivity)]
      have : Real.sqrt (d : ℝ) * (1 / (Real.sqrt (d : ℝ) * ‖matRowVec E i‖) * ‖matRowVec E i‖) = 1 := by
        field_simp [ne_of_gt hd_pos, ne_of_gt hpos]
      linarith
    · rw [hU_eq_zero i hpos, norm_zero, mul_zero]; exact zero_le_one
  · unfold frobInner
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [hrow_ip E U i]
    by_cases hpos : 0 < ‖matRowVec E i‖
    · rw [hU_eq_pos i hpos, inner_smul_right, real_inner_self_eq_norm_sq]
      field_simp [ne_of_gt hd_pos, ne_of_gt hpos]
    · have hE0 : ‖matRowVec E i‖ = 0 := le_antisymm (not_lt.mp hpos) (norm_nonneg _)
      rw [hU_eq_zero i hpos, inner_zero_right, hE0, mul_zero]

/-- **Tied Vocabulary Budget Intersection (`tied_row_budget_intersection`):**
Simultaneously enforcing input-embedding RMS budget `b_in` and LM-head logit budget `b_out`
intersects to `‖r‖₂ ≤ min (b_in √d) (b_out / √d)`. -/
theorem tied_row_budget_intersection {d : ℕ} (hd : 0 < d) (r : Vec d) (b_in b_out : ℝ) :
    (‖r‖ / Real.sqrt (d : ℝ) ≤ b_in ∧ Real.sqrt (d : ℝ) * ‖r‖ ≤ b_out) ↔
      ‖r‖ ≤ min (b_in * Real.sqrt (d : ℝ)) (b_out / Real.sqrt (d : ℝ)) := by
  have hd_pos : 0 < Real.sqrt (d : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hd)
  rw [le_min_iff, div_le_iff₀ hd_pos, le_div_iff₀' hd_pos]

/-- **Exact Tied Embedding + LM-Head Intersection Duality (`tied_embedding_head_intersection`):**
For combined tied gradient `E = E_in + E_out ∈ ℝ^{V × d}` (`d > 0`) and nonnegative budgets
`b_in, b_out ≥ 0`, let `r_* = min (b_in √d) (b_out / √d)`:
1. Every `Δ` satisfying BOTH the input-embedding row-RMS budget (`‖row_i Δ‖₂ / √d ≤ b_in`) and the
   LM-head row-logit budget (`√d ‖row_i Δ‖₂ ≤ b_out`) obeys `⟨E, Δ⟩ ≤ r_* ∑_i ‖row_i E‖₂`.
2. The explicit rowwise direction `U` (with explicit zero-row branch) satisfies BOTH budgets and
   attains exact equality `⟨E, U⟩ = r_* ∑_i ‖row_i E‖₂`! -/
theorem tied_embedding_head_intersection {V d : ℕ} (hd : 0 < d)
    (E_in E_out : Rect V d) {b_in b_out : ℝ} (hbin : 0 ≤ b_in) (hbout : 0 ≤ b_out) :
    let E : Rect V d := E_in + E_out
    let rStar : ℝ := min (b_in * Real.sqrt (d : ℝ)) (b_out / Real.sqrt (d : ℝ))
    let U : Rect V d := fun i j =>
      if 0 < ‖matRowVec E i‖ then (rStar / ‖matRowVec E i‖) * E i j else 0
    (∀ Δ : Rect V d,
      (∀ i : Fin V, ‖matRowVec Δ i‖ / Real.sqrt (d : ℝ) ≤ b_in) →
      (∀ i : Fin V, Real.sqrt (d : ℝ) * ‖matRowVec Δ i‖ ≤ b_out) →
      frobInner E Δ ≤ rStar * ∑ i : Fin V, ‖matRowVec E i‖) ∧
    ((∀ i : Fin V, ‖matRowVec U i‖ / Real.sqrt (d : ℝ) ≤ b_in) ∧
     (∀ i : Fin V, Real.sqrt (d : ℝ) * ‖matRowVec U i‖ ≤ b_out)) ∧
    frobInner E U = rStar * ∑ i : Fin V, ‖matRowVec E i‖ := by
  dsimp only
  set E : Rect V d := E_in + E_out
  set rStar : ℝ := min (b_in * Real.sqrt (d : ℝ)) (b_out / Real.sqrt (d : ℝ))
  set U : Rect V d := fun i j =>
    if 0 < ‖matRowVec E i‖ then (rStar / ‖matRowVec E i‖) * E i j else 0
  have hd_pos : 0 < Real.sqrt (d : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hd)
  have hr_nn : 0 ≤ rStar := le_min (mul_nonneg hbin (le_of_lt hd_pos))
    (div_nonneg hbout (le_of_lt hd_pos))
  have hrow_ip : ∀ (A B : Rect V d) (i : Fin V),
      ∑ j : Fin d, A i j * B i j = inner ℝ (matRowVec A i) (matRowVec B i) := by
    intro A B i
    rw [EuclideanSpace.inner_eq_star_dotProduct]
    unfold dotProduct matRowVec
    refine Finset.sum_congr rfl (fun j _ => by simp [mul_comm])
  have hU_pos : ∀ i : Fin V, 0 < ‖matRowVec E i‖ →
      matRowVec U i = (rStar / ‖matRowVec E i‖) • matRowVec E i := by
    intro i hpos
    ext j
    change (if 0 < ‖matRowVec E i‖ then (rStar / ‖matRowVec E i‖) * E i j else 0) =
      (rStar / ‖matRowVec E i‖) * E i j
    simp only [hpos, ↓reduceIte]
  have hU_zero : ∀ i : Fin V, ¬ (0 < ‖matRowVec E i‖) → matRowVec U i = 0 := by
    intro i hpos
    ext j
    change (if 0 < ‖matRowVec E i‖ then (rStar / ‖matRowVec E i‖) * E i j else 0) = 0
    simp only [hpos, ↓reduceIte]
  refine ⟨?_, ?_, ?_⟩
  · intro Δ hΔin hΔout
    unfold frobInner
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun i _ => ?_)
    rw [hrow_ip E Δ i]
    have hΔi : ‖matRowVec Δ i‖ ≤ rStar :=
      (tied_row_budget_intersection hd (matRowVec Δ i) b_in b_out).mp ⟨hΔin i, hΔout i⟩
    calc inner ℝ (matRowVec E i) (matRowVec Δ i)
        ≤ ‖matRowVec E i‖ * ‖matRowVec Δ i‖ := real_inner_le_norm _ _
      _ ≤ ‖matRowVec E i‖ * rStar := mul_le_mul_of_nonneg_left hΔi (norm_nonneg _)
      _ = rStar * ‖matRowVec E i‖ := mul_comm _ _
  · have hU_norm : ∀ i : Fin V, ‖matRowVec U i‖ ≤ rStar := by
      intro i
      by_cases hpos : 0 < ‖matRowVec E i‖
      · rw [hU_pos i hpos, norm_smul, Real.norm_of_nonneg (div_nonneg hr_nn (le_of_lt hpos)),
            div_mul_cancel₀ _ (ne_of_gt hpos)]
      · rw [hU_zero i hpos, norm_zero]; exact hr_nn
    exact ⟨fun i => ((tied_row_budget_intersection hd (matRowVec U i) b_in b_out).mpr (hU_norm i)).1,
           fun i => ((tied_row_budget_intersection hd (matRowVec U i) b_in b_out).mpr (hU_norm i)).2⟩
  · unfold frobInner
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [hrow_ip E U i]
    by_cases hpos : 0 < ‖matRowVec E i‖
    · rw [hU_pos i hpos, inner_smul_right, real_inner_self_eq_norm_sq]
      field_simp [ne_of_gt hpos]
    · have hE0 : ‖matRowVec E i‖ = 0 := le_antisymm (not_lt.mp hpos) (norm_nonneg _)
      rw [hU_zero i hpos, inner_zero_right, hE0, mul_zero]

/-- **Depthwise Convolution Filter Dual (`filter_rms_dual`):**
Under `√q ‖w‖₂ ≤ 1` (`q > 0`), `⟨e, w⟩ ≤ (1 / √q) ‖e‖₂`, attained by `(1 / √q) • (e / ‖e‖₂)`. -/
theorem filter_rms_dual {q : ℕ} (hq : 0 < q) (e : Vec q) :
    let u : Vec q := if 0 < ‖e‖ then (1 / (Real.sqrt (q : ℝ) * ‖e‖)) • e else 0
    (∀ w : Vec q, Real.sqrt (q : ℝ) * ‖w‖ ≤ 1 → inner ℝ e w ≤ (1 / Real.sqrt (q : ℝ)) * ‖e‖) ∧
    Real.sqrt (q : ℝ) * ‖u‖ ≤ 1 ∧
    inner ℝ e u = (1 / Real.sqrt (q : ℝ)) * ‖e‖ := by
  dsimp only
  have hq_pos : 0 < Real.sqrt (q : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hq)
  refine ⟨?_, ?_, ?_⟩
  · intro w hw
    have hw' : ‖w‖ ≤ 1 / Real.sqrt (q : ℝ) := (le_div_iff₀' hq_pos).mpr hw
    calc inner ℝ e w ≤ ‖e‖ * ‖w‖ := real_inner_le_norm e w
      _ ≤ ‖e‖ * (1 / Real.sqrt (q : ℝ)) := mul_le_mul_of_nonneg_left hw' (norm_nonneg e)
      _ = (1 / Real.sqrt (q : ℝ)) * ‖e‖ := mul_comm _ _
  · by_cases hpos : 0 < ‖e‖
    · simp only [hpos, ↓reduceIte, norm_smul, Real.norm_of_nonneg (by positivity : 0 ≤ 1 / (Real.sqrt (q : ℝ) * ‖e‖))]
      have : Real.sqrt (q : ℝ) * (1 / (Real.sqrt (q : ℝ) * ‖e‖) * ‖e‖) = 1 := by
        field_simp [ne_of_gt hq_pos, ne_of_gt hpos]
      linarith
    · simp [hpos]
  · by_cases hpos : 0 < ‖e‖
    · simp only [hpos, ↓reduceIte, inner_smul_right, real_inner_self_eq_norm_sq]
      field_simp [ne_of_gt hq_pos, ne_of_gt hpos]
    · have h0 : ‖e‖ = 0 := le_antisymm (not_lt.mp hpos) (norm_nonneg e)
      simp only [hpos, ↓reduceIte, inner_zero_right]
      rw [h0, mul_zero]

/-- **Diagonal Operator Norm Equals `ℓ_∞` Norm (`diagonal_operator_linf`):**
For any `w : Fin n → ℝ` and `M ≥ 0`, `opNormRect (Matrix.diagonal w) ≤ M ↔ ∀ i, |w i| ≤ M`. -/
theorem diagonal_operator_linf {n : ℕ} (w : Fin n → ℝ) {M : ℝ} (hM : 0 ≤ M) :
    opNormRect (Matrix.diagonal w) ≤ M ↔ ∀ i : Fin n, |w i| ≤ M := by
  rw [opNormRect_le_iff hM]
  constructor
  · intro h i
    let ei : Vec n := (EuclideanSpace.equiv (Fin n) ℝ).symm (fun k => if k = i then 1 else 0)
    have hnorm_e : ‖ei‖ = 1 := by
      have hsq : ‖ei‖ ^ 2 = 1 := by
        rw [EuclideanSpace.norm_sq_eq]; simp [ei]
      nlinarith [norm_nonneg ei]
    have hnorm_D : ‖(Matrix.diagonal w).toEuclideanLin ei‖ = |w i| := by
      have hsq : ‖(Matrix.diagonal w).toEuclideanLin ei‖ ^ 2 = |w i| ^ 2 := by
        rw [EuclideanSpace.norm_sq_eq]
        have hcoord : ∀ j : Fin n, ((Matrix.diagonal w).toEuclideanLin ei).ofLp j =
            if j = i then w i else 0 := by
          intro j
          rw [toEuclideanLin_ofLp, Matrix.mulVec_diagonal]
          by_cases hji : j = i <;> simp [ei, hji]
        simp_rw [hcoord, Real.norm_eq_abs]
        rw [Finset.sum_eq_single i]
        · simp
        · intro j _ hji; simp [hji]
        · intro h; exact absurd (Finset.mem_univ _) h
      nlinarith [norm_nonneg ((Matrix.diagonal w).toEuclideanLin ei), abs_nonneg (w i)]
    have hi := h ei
    rwa [hnorm_e, hnorm_D, mul_one] at hi
  · intro h x
    have hsq : ‖(Matrix.diagonal w).toEuclideanLin x‖ ^ 2 ≤ (M * ‖x‖) ^ 2 := by
      rw [mul_pow, EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq, Finset.mul_sum]
      refine Finset.sum_le_sum (fun i _ => ?_)
      have hcoord : ((Matrix.diagonal w).toEuclideanLin x).ofLp i = w i * x.ofLp i := by
        rw [toEuclideanLin_ofLp, Matrix.mulVec_diagonal]
      rw [hcoord, Real.norm_eq_abs, Real.norm_eq_abs, abs_mul, mul_pow]
      exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg _) (h i) 2) (sq_nonneg _)
    nlinarith [norm_nonneg ((Matrix.diagonal w).toEuclideanLin x), mul_nonneg hM (norm_nonneg x)]

/-- Coordinatewise sign vector (`0` at `0`). -/
noncomputable def signVec {n : ℕ} (e : Fin n → ℝ) : Fin n → ℝ :=
  fun i => if 0 < e i then 1 else if e i < 0 then -1 else 0

/-- **Sign Descent Is the Exact `ℓ_∞`-to-`ℓ_1` Dual Witness (`sign_linf_dual`):** -/
theorem sign_linf_dual {n : ℕ} (e : Fin n → ℝ) :
    (∀ x : Fin n → ℝ, (∀ i, |x i| ≤ 1) → ∑ i : Fin n, e i * x i ≤ ∑ i : Fin n, |e i|) ∧
    (∀ i, |signVec e i| ≤ 1) ∧
    ∑ i : Fin n, e i * signVec e i = ∑ i : Fin n, |e i| := by
  refine ⟨?_, ?_, ?_⟩
  · intro x hx
    refine Finset.sum_le_sum (fun i _ => ?_)
    calc e i * x i ≤ |e i * x i| := le_abs_self _
      _ = |e i| * |x i| := abs_mul _ _
      _ ≤ |e i| * 1 := mul_le_mul_of_nonneg_left (hx i) (abs_nonneg _)
      _ = |e i| := mul_one _
  · intro i
    unfold signVec; split_ifs <;> norm_num
  · refine Finset.sum_congr rfl (fun i _ => ?_)
    unfold signVec
    rcases lt_trichotomy (e i) 0 with hlt | heq | hgt
    · have hnot : ¬ (0 < e i) := by linarith
      simp [hnot, hlt, abs_of_neg hlt]
    · simp [heq]
    · simp [hgt, abs_of_pos hgt]

/-- **Composite Product-Norm Max-Sum Duality (`product_max_sum_duality` & `product_dualWitness_optimal`):**
Across any finite family of parameter groups `g : Fin G` with budgets `b g > 0`, inner products
`ip g`, and positively homogeneous norms `n g`:
- Unit product-ball feasibility `∀ g, n g (Δ g) / b g ≤ 1` yields
  `∑ g, ip g (E g) (Δ g) ≤ ∑ g, b g * d g`,
- Independently scaling each group's dual witness `U g` by `b g` jointly attains the exact
  composite optimum `∑ g, b g * d g`. -/
theorem product_max_sum_duality {G : ℕ} {α : Fin G → Type*}
    (ip : ∀ g, α g → α g → ℝ) (n : ∀ g, α g → ℝ) (smulA : ∀ g, ℝ → α g → α g)
    (b : Fin G → ℝ) (d : Fin G → ℝ) (E : ∀ g, α g)
    (hb : ∀ g, 0 < b g)
    (hip_smul : ∀ g (c : ℝ) (x y : α g), ip g x (smulA g c y) = c * ip g x y)
    (hn_smul : ∀ g (c : ℝ) (x : α g), 0 ≤ c → n g (smulA g c x) = c * n g x)
    (hdual : ∀ g (x : α g), n g x ≤ 1 → ip g (E g) x ≤ d g)
    (Δ : ∀ g, α g) (hΔ : ∀ g, n g (Δ g) / b g ≤ 1) :
    ∑ g : Fin G, ip g (E g) (Δ g) ≤ ∑ g : Fin G, b g * d g := by
  refine Finset.sum_le_sum (fun g _ => ?_)
  have hunit : n g (smulA g (b g)⁻¹ (Δ g)) ≤ 1 := by
    rw [hn_smul g (b g)⁻¹ (Δ g) (inv_nonneg.mpr (le_of_lt (hb g)))]
    have h := hΔ g
    rwa [div_eq_inv_mul] at h
  have hbound := hdual g (smulA g (b g)⁻¹ (Δ g)) hunit
  rw [hip_smul g (b g)⁻¹ (E g) (Δ g)] at hbound
  have hmul := mul_le_mul_of_nonneg_left hbound (le_of_lt (hb g))
  rwa [← mul_assoc, mul_inv_cancel₀ (ne_of_gt (hb g)), one_mul] at hmul

theorem product_dualWitness_optimal {G : ℕ} {α : Fin G → Type*}
    (ip : ∀ g, α g → α g → ℝ) (n : ∀ g, α g → ℝ) (smulA : ∀ g, ℝ → α g → α g)
    (b : Fin G → ℝ) (E U : ∀ g, α g)
    (hb : ∀ g, 0 < b g)
    (hip_smul : ∀ g (c : ℝ) (x y : α g), ip g x (smulA g c y) = c * ip g x y)
    (hn_smul : ∀ g (c : ℝ) (x : α g), 0 ≤ c → n g (smulA g c x) = c * n g x)
    (hwit : ∀ g, IsDualWitness (ip g) (n g) (E g) (U g)) :
    let Uprod : ∀ g, α g := fun g => smulA g (b g) (U g)
    (∀ g, n g (Uprod g) / b g ≤ 1) ∧
    (∀ Δ : ∀ g, α g, (∀ g, n g (Δ g) / b g ≤ 1) →
      ∑ g : Fin G, ip g (E g) (Δ g) ≤ ∑ g : Fin G, ip g (E g) (Uprod g)) := by
  dsimp only
  refine ⟨fun g => ?_, fun Δ hΔ => ?_⟩
  · rw [hn_smul g (b g) (U g) (le_of_lt (hb g)), mul_div_cancel_left₀ _ (ne_of_gt (hb g))]
    exact (hwit g).1
  · have hsum_le := product_max_sum_duality ip n smulA b (fun g => ip g (E g) (U g)) E hb
      hip_smul hn_smul (fun g => (hwit g).2) Δ hΔ
    have heq : ∑ g : Fin G, b g * ip g (E g) (U g) =
        ∑ g : Fin G, ip g (E g) (smulA g (b g) (U g)) :=
      Finset.sum_congr rfl (fun g _ => (hip_smul g (b g) (E g) (U g)).symm)
    linarith

/-! ### III.2 Rectangular Cubic & Monotone Quintic Newton-Schulz (`Section F`) -/

/-- Right-Gram cubic Newton-Schulz step `X ↦ X (3 I - Xᵀ X) / 2`. -/
noncomputable def rectNSCubicStep {m n : ℕ} (X : Rect m n) : Rect m n :=
  (1 / 2 : ℝ) • (X * ((3 : ℝ) • (1 : Rect n n) - X.transpose * X))

/-- Left-Gram cubic Newton-Schulz step `X ↦ (3 I - X Xᵀ) X / 2`. -/
noncomputable def rectNSCubicLeft {m n : ℕ} (X : Rect m n) : Rect m n :=
  (1 / 2 : ℝ) • (((3 : ℝ) • (1 : Rect m m) - X * X.transpose) * X)

/-- `T`-step cubic Newton-Schulz iteration. -/
noncomputable def rectNSCubicIter {m n : ℕ} : ℕ → Rect m n → Rect m n
  | 0, X => X
  | t + 1, X => rectNSCubicStep (rectNSCubicIter t X)

/-- Exact Frobenius normalization `E / ‖E‖_F` (with exact zero branch `0 ↦ 0`). -/
noncomputable def rectFrobNormalize {m n : ℕ} (E : Rect m n) : Rect m n :=
  if 0 < frobSqRect E then (Real.sqrt (frobSqRect E))⁻¹ • E else 0

/-- Scalar cubic NS polynomial `f(x) = x (3 - x²) / 2`. -/
noncomputable def nsCubicPoly (x : ℝ) : ℝ := x * (3 - x ^ 2) / 2

/-- Scalar monotone quintic NS polynomial `g(x) = (15 x - 10 x³ + 3 x⁵) / 8`. -/
noncomputable def nsQuinticPoly (x : ℝ) : ℝ := (15 * x - 10 * x ^ 3 + 3 * x ^ 5) / 8

/-- **Left-Gram / Right-Gram & Transpose Equivalence (`rectNS_cubic_transpose_equiv`):** -/
theorem rectNS_cubic_transpose_equiv {m n : ℕ} (X : Rect m n) :
    rectNSCubicStep X = rectNSCubicLeft X ∧
    (rectNSCubicStep X).transpose = rectNSCubicStep X.transpose := by
  constructor
  · unfold rectNSCubicStep rectNSCubicLeft
    congr 1
    rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul,
        Matrix.mul_one, Matrix.one_mul, Matrix.mul_assoc]
  · unfold rectNSCubicStep
    rw [Matrix.transpose_smul, Matrix.transpose_mul, Matrix.transpose_sub, Matrix.transpose_smul,
        Matrix.transpose_one, Matrix.transpose_mul, Matrix.transpose_transpose]
    congr 1
    rw [Matrix.sub_mul, Matrix.mul_sub, Matrix.smul_mul, Matrix.mul_smul,
        Matrix.one_mul, Matrix.mul_one, Matrix.mul_assoc]

/-- **Orientation-Aware Gram Dimension Equals `min m n` (`rectNS_orientation_gram_min`):** -/
theorem rectNS_orientation_gram_min (m n : ℕ) :
    (if n ≤ m then n else m) = min m n := by
  split_ifs <;> omega

/-- **Frobenius Normalization Is Always Contractive (`rect_frob_normalize_contractive`):** -/
theorem rect_frob_normalize_contractive {m n : ℕ} (E : Rect m n) :
    opNormRect (rectFrobNormalize E) ≤ 1 := by
  unfold rectFrobNormalize
  by_cases hpos : 0 < frobSqRect E
  · simp only [hpos, ↓reduceIte]
    rw [opNormRect_le_iff_svdSingVal _ zero_le_one]
    have hnorm : ∀ i : Fin n, svdSingVal E i ≤ Real.sqrt (frobSqRect E) := by
      intro i
      have hsq_le : svdSingVal E i ^ 2 ≤ frobSqRect E := by
        rw [(rect_singular_system_exists E).2.2.2.2.2.1]
        exact Finset.single_le_sum (f := fun j => svdSingVal E j ^ 2)
          (fun j _ => sq_nonneg _) (Finset.mem_univ i)
      calc svdSingVal E i = Real.sqrt (svdSingVal E i ^ 2) := (Real.sqrt_sq (svdSingVal_nonneg E i)).symm
        _ ≤ Real.sqrt (frobSqRect E) := Real.sqrt_le_sqrt hsq_le
    have hop_E : opNormRect E ≤ Real.sqrt (frobSqRect E) :=
      (opNormRect_le_iff_svdSingVal E (Real.sqrt_nonneg _)).mpr hnorm
    have hop_scaled : opNormRect ((Real.sqrt (frobSqRect E))⁻¹ • E) ≤ 1 := by
      rw [opNormRect_le_iff zero_le_one]
      intro x
      rw [map_smul, LinearMap.smul_apply, norm_smul,
          Real.norm_of_nonneg (inv_nonneg.mpr (Real.sqrt_nonneg _)), one_mul]
      calc (Real.sqrt (frobSqRect E))⁻¹ * ‖E.toEuclideanLin x‖
          ≤ (Real.sqrt (frobSqRect E))⁻¹ * (opNormRect E * ‖x‖) :=
            mul_le_mul_of_nonneg_left (opNormRect_mulVec_le E x) (inv_nonneg.mpr (Real.sqrt_nonneg _))
        _ ≤ (Real.sqrt (frobSqRect E))⁻¹ * (Real.sqrt (frobSqRect E) * ‖x‖) :=
            mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hop_E (norm_nonneg x))
              (inv_nonneg.mpr (Real.sqrt_nonneg _))
        _ = ‖x‖ := by
            rw [← mul_assoc, inv_mul_cancel₀ (ne_of_gt (Real.sqrt_pos.mpr hpos)), one_mul]
    exact (opNormRect_le_iff_svdSingVal _ zero_le_one).mp hop_scaled
  · simp only [hpos, ↓reduceIte]
    rw [opNormRect_le_iff zero_le_one]
    intro x; simp

/-- **Exact Cubic NS Error Recurrence (`rectNS_cubic_error_exact`):**
`1 - f(x)² = (1 - x²)² (3 + (1 - x²)) / 4`, and on `[0, 1]`:
`0 ≤ x ≤ f(x) ≤ 1`, `1 - f(x)² ≤ (1 - x²)²`, and after `T` steps `1 - (f^[T] x)² ≤ (1 - x²)^(2^T)`. -/
theorem rectNS_cubic_error_exact (x : ℝ) :
    1 - nsCubicPoly x ^ 2 = (1 - x ^ 2) ^ 2 * (3 + (1 - x ^ 2)) / 4 ∧
    (0 ≤ x → x ≤ 1 →
      0 ≤ nsCubicPoly x ∧ x ≤ nsCubicPoly x ∧ nsCubicPoly x ≤ 1 ∧
      1 - nsCubicPoly x ^ 2 ≤ (1 - x ^ 2) ^ 2) := by
  unfold nsCubicPoly
  constructor
  · ring
  · intro hx0 hx1
    have hdiff : x * (3 - x ^ 2) / 2 - x = x * (1 - x ^ 2) / 2 := by ring
    have h1sub : 1 - x * (3 - x ^ 2) / 2 = (1 - x) ^ 2 * (2 + x) / 2 := by ring
    have he_eq : 1 - (x * (3 - x ^ 2) / 2) ^ 2 = (1 - x ^ 2) ^ 2 * (3 + (1 - x ^ 2)) / 4 := by ring
    have h1mx2 : 0 ≤ 1 - x ^ 2 := by nlinarith
    have h1mx2_le : 1 - x ^ 2 ≤ 1 := by nlinarith
    refine ⟨by nlinarith, by nlinarith, by nlinarith [sq_nonneg (1 - x)], ?_⟩
    rw [he_eq]
    nlinarith [sq_nonneg (1 - x ^ 2)]

theorem nsCubicPoly_iter_bounds {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (T : ℕ) :
    x ≤ nsCubicPoly^[T] x ∧ nsCubicPoly^[T] x ≤ 1 ∧
    1 - (nsCubicPoly^[T] x) ^ 2 ≤ (1 - x ^ 2) ^ (2 ^ T) := by
  induction T with
  | zero =>
    simp only [Function.iterate_zero_apply, pow_zero, pow_one]
    exact ⟨le_rfl, hx1, le_rfl⟩
  | succ T ih =>
    rw [Function.iterate_succ_apply']
    have hstep := (rectNS_cubic_error_exact (nsCubicPoly^[T] x)).2 (hx0.trans ih.1) ih.2.1
    refine ⟨ih.1.trans hstep.2.1, hstep.2.2.1, ?_⟩
    have he_nn : 0 ≤ 1 - (nsCubicPoly^[T] x) ^ 2 := by nlinarith [hx0.trans ih.1, ih.2.1]
    calc 1 - nsCubicPoly (nsCubicPoly^[T] x) ^ 2
        ≤ (1 - (nsCubicPoly^[T] x) ^ 2) ^ 2 := hstep.2.2.2
      _ ≤ ((1 - x ^ 2) ^ (2 ^ T)) ^ 2 := pow_le_pow_left₀ he_nn ih.2.2 2
      _ = (1 - x ^ 2) ^ (2 ^ (T + 1)) := by rw [← pow_mul, ← pow_succ]

theorem nsCubicPoly_mono {x y : ℝ} (hx0 : 0 ≤ x) (hxy : x ≤ y) (hy1 : y ≤ 1) :
    nsCubicPoly x ≤ nsCubicPoly y := by
  unfold nsCubicPoly
  have hdiff : y * (3 - y ^ 2) / 2 - x * (3 - x ^ 2) / 2 =
      (y - x) * (3 - (x ^ 2 + x * y + y ^ 2)) / 2 := by ring
  have h3 : x ^ 2 + x * y + y ^ 2 ≤ 3 := by nlinarith
  nlinarith

theorem nsCubicPoly_iter_mono {x y : ℝ} (hx0 : 0 ≤ x) (hxy : x ≤ y) (hy1 : y ≤ 1) (T : ℕ) :
    nsCubicPoly^[T] x ≤ nsCubicPoly^[T] y := by
  induction T with
  | zero => simpa using hxy
  | succ T ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
    have hbx := nsCubicPoly_iter_bounds hx0 (hxy.trans hy1) T
    have hby := nsCubicPoly_iter_bounds (hx0.trans hxy) hy1 T
    exact nsCubicPoly_mono (hx0.trans hbx.1) ih hby.2.1

/-- **Exact Singular-Value Action of Rectangular Cubic Newton-Schulz (`rectNS_cubic_singular_action`):**
If `X` is diagonal in the singular basis of `E` (`X v_i = s_i u_i` for all `i`), then
`(rectNSCubicIter T X) v_i = (nsCubicPoly^[T] s_i) u_i` for every `T : ℕ` and `i : Fin n`! -/
theorem rectNS_cubic_singular_action {m n : ℕ} (E : Rect m n) :
    ∀ (T : ℕ) (s : Fin n → ℝ) (X : Rect m n),
      (∀ i : Fin n, X.toEuclideanLin (svdRightBasis E i) = s i • svdLeftVec E i) →
      (∀ i : Fin n, ¬ (0 < svdSingVal E i) → s i = 0) →
      ∀ i : Fin n, (rectNSCubicIter T X).toEuclideanLin (svdRightBasis E i) =
        (nsCubicPoly^[T] (s i)) • svdLeftVec E i := by
  intro T
  induction T with
  | zero =>
    intro s X hX _ i
    simpa [rectNSCubicIter] using hX i
  | succ T ih =>
    intro s X hX hzero i
    set Y := rectNSCubicIter T X
    have hY : ∀ j : Fin n, Y.toEuclideanLin (svdRightBasis E j) =
        (nsCubicPoly^[T] (s j)) • svdLeftVec E j := ih s X hX hzero
    have hYzero : ∀ j : Fin n, ¬ (0 < svdSingVal E j) → nsCubicPoly^[T] (s j) = 0 := by
      intro j hj
      have hs0 := hzero j hj
      rw [hs0]
      clear hs0 hj j hY Y hX hzero X s ih
      induction T with
      | zero => rfl
      | succ k ihk => rw [Function.iterate_succ_apply', ihk]; unfold nsCubicPoly; ring
    have hGramY : (Y.transpose * Y).toEuclideanLin (svdRightBasis E i) =
        (nsCubicPoly^[T] (s i)) ^ 2 • svdRightBasis E i := by
      apply ext_inner_left ℝ
      intro w
      have hw : w = ∑ j : Fin n, inner ℝ (svdRightBasis E j) w • svdRightBasis E j :=
        ((svdRightBasis E).sum_repr' w).symm
      rw [hw, sum_inner, sum_inner]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      rw [inner_smul_left, inner_smul_left]
      congr 1
      rw [toEuclideanLin_mul, ← toEuclideanLin_adjoint, hY j, hY i,
          inner_smul_left, inner_smul_right, svdLeftVec_inner, inner_smul_right]
      by_cases hji : j = i
      · subst hji
        rw [real_inner_self_eq_norm_sq, (svdRightBasis E).orthonormal.1 j, one_pow, mul_one]
        by_cases hj : 0 < svdSingVal E j
        · simp only [hj, and_self, ↓reduceIte, mul_one, conj_trivial]; ring
        · simp [hj, hYzero j hj]
      · rw [(svdRightBasis E).orthonormal.2 hji, mul_zero]
        simp [hji]
    change (rectNSCubicStep Y).toEuclideanLin (svdRightBasis E i) = _
    rw [Function.iterate_succ_apply']
    unfold rectNSCubicStep
    rw [map_smul, LinearMap.smul_apply, toEuclideanLin_mul, map_sub, LinearMap.sub_apply,
        map_smul, LinearMap.smul_apply, toEuclideanLin_one, hGramY,
        ← sub_smul, map_smul, hY i, smul_smul, smul_smul]
    congr 1
    unfold nsCubicPoly; ring

/-- Exact basis action of `rectNSCubicIter T (rectFrobNormalize E)` on `svdRightBasis E`. -/
theorem rectNS_frobNorm_singular_action {m n : ℕ} (E : Rect m n) (T : ℕ) (i : Fin n) :
    (rectNSCubicIter T (rectFrobNormalize E)).toEuclideanLin (svdRightBasis E i) =
      (if 0 < frobSqRect E then
        nsCubicPoly^[T] (svdSingVal E i / Real.sqrt (frobSqRect E)) else 0) • svdLeftVec E i := by
  by_cases hpos : 0 < frobSqRect E
  · simp only [hpos, ↓reduceIte]
    refine rectNS_cubic_singular_action E T (fun j => svdSingVal E j / Real.sqrt (frobSqRect E))
      (rectFrobNormalize E) ?_ ?_ i
    · intro j
      unfold rectFrobNormalize
      simp only [hpos, ↓reduceIte, map_smul, LinearMap.smul_apply, svd_apply_basis, smul_smul]
      congr 1; ring
    · intro j hj
      have h0 : svdSingVal E j = 0 := le_antisymm (not_lt.mp hj) (svdSingVal_nonneg E j)
      simp [h0]
  · simp only [hpos, ↓reduceIte, zero_smul]
    have h0 : rectFrobNormalize E = 0 := by unfold rectFrobNormalize; simp [hpos]
    rw [h0]
    have hiter0 : rectNSCubicIter T (0 : Rect m n) = 0 := by
      induction T with
      | zero => rfl
      | succ k ih => unfold rectNSCubicIter rectNSCubicStep; rw [ih]; simp
    rw [hiter0]; simp

theorem rectNS_cubic_zero_fixed {m n : ℕ} (T : ℕ) :
    rectNSCubicIter T (0 : Rect m n) = 0 := by
  induction T with
  | zero => rfl
  | succ k ih => unfold rectNSCubicIter rectNSCubicStep; rw [ih]; simp

theorem rectNS_cubic_iter_contractive {m n : ℕ} (E : Rect m n) (T : ℕ) :
    opNormRect (rectNSCubicIter T (rectFrobNormalize E)) ≤ 1 := by
  rw [opNormRect_le_iff zero_le_one]
  intro x
  rw [one_mul]
  let c : Fin n → ℝ := fun i =>
    if 0 < frobSqRect E then nsCubicPoly^[T] (svdSingVal E i / Real.sqrt (frobSqRect E)) else 0
  have hc_bound : ∀ i : Fin n, 0 ≤ c i ∧ c i ≤ 1 := by
    intro i
    dsimp only [c]
    by_cases hpos : 0 < frobSqRect E
    · simp only [hpos, ↓reduceIte]
      have hratio0 : 0 ≤ svdSingVal E i / Real.sqrt (frobSqRect E) :=
        div_nonneg (svdSingVal_nonneg E i) (Real.sqrt_nonneg _)
      have hratio1 : svdSingVal E i / Real.sqrt (frobSqRect E) ≤ 1 := by
        rw [div_le_one (Real.sqrt_pos.mpr hpos)]
        have hsq_le : svdSingVal E i ^ 2 ≤ frobSqRect E := by
          rw [(rect_singular_system_exists E).2.2.2.2.2.1]
          exact Finset.single_le_sum (f := fun j => svdSingVal E j ^ 2)
            (fun j _ => sq_nonneg _) (Finset.mem_univ i)
        calc svdSingVal E i = Real.sqrt (svdSingVal E i ^ 2) := (Real.sqrt_sq (svdSingVal_nonneg E i)).symm
          _ ≤ Real.sqrt (frobSqRect E) := Real.sqrt_le_sqrt hsq_le
      have hb := nsCubicPoly_iter_bounds hratio0 hratio1 T
      exact ⟨hratio0.trans hb.1, hb.2.1⟩
    · simp [hpos]
  have hx : x = ∑ i : Fin n, inner ℝ (svdRightBasis E i) x • svdRightBasis E i :=
    ((svdRightBasis E).sum_repr' x).symm
  have hact : (rectNSCubicIter T (rectFrobNormalize E)).toEuclideanLin x =
      ∑ i : Fin n, (c i * inner ℝ (svdRightBasis E i) x) • svdLeftVec E i := by
    conv_lhs => rw [hx]
    rw [map_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [map_smul, rectNS_frobNorm_singular_action, smul_smul, mul_comm]
  have hnorm_sq : ‖(rectNSCubicIter T (rectFrobNormalize E)).toEuclideanLin x‖ ^ 2 ≤ ‖x‖ ^ 2 := by
    rw [hact, ← real_inner_self_eq_norm_sq, sum_inner]
    have hexp : ∑ i : Fin n, inner ℝ ((c i * inner ℝ (svdRightBasis E i) x) • svdLeftVec E i)
          (∑ j : Fin n, (c j * inner ℝ (svdRightBasis E j) x) • svdLeftVec E j) =
        ∑ i : Fin n, (if 0 < svdSingVal E i then c i ^ 2 * inner ℝ (svdRightBasis E i) x ^ 2 else 0) := by
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [inner_sum, Finset.sum_eq_single i]
      · rw [inner_smul_left, inner_smul_right, svdLeftVec_inner]
        by_cases hi : 0 < svdSingVal E i
        · simp only [hi, and_self, ↓reduceIte, mul_one, conj_trivial]; ring
        · simp [hi]
      · intro j _ hji
        rw [inner_smul_left, inner_smul_right, svdLeftVec_inner]
        simp [Ne.symm hji]
      · intro h; exact absurd (Finset.mem_univ _) h
    rw [hexp]
    have hx_sq : ∑ i : Fin n, inner ℝ (svdRightBasis E i) x ^ 2 = ‖x‖ ^ 2 := by
      simpa [Real.norm_eq_abs, sq_abs] using (svdRightBasis E).sum_sq_norm_inner_right x
    rw [← hx_sq]
    refine Finset.sum_le_sum (fun i _ => ?_)
    by_cases hi : 0 < svdSingVal E i
    · simp only [hi, ↓reduceIte]
      have hci := hc_bound i
      have hsq1 : c i ^ 2 ≤ 1 := by nlinarith
      nlinarith [sq_nonneg (inner ℝ (svdRightBasis E i) x)]
    · simp [hi, sq_nonneg]
  nlinarith [norm_nonneg ((rectNSCubicIter T (rectFrobNormalize E)).toEuclideanLin x), norm_nonneg x]

theorem rectNS_frobSq_le_rank {m n : ℕ} (E : Rect m n) (T : ℕ) :
    frobSqRect (rectNSCubicIter T (rectFrobNormalize E)) ≤ (E.rank : ℝ) := by
  rw [← sum_norm_sq_orthonormalBasis_eq_frobSqRect _ (svdRightBasis E)]
  have hrank := (rect_singular_system_exists E).2.2.2.2.2.2
  rw [← hrank]
  have hcard : ((Finset.univ.filter (fun i : Fin n => 0 < svdSingVal E i)).card : ℝ) =
      ∑ i : Fin n, if 0 < svdSingVal E i then (1 : ℝ) else 0 := by
    rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_one]
  rw [hcard]
  refine Finset.sum_le_sum (fun i _ => ?_)
  rw [rectNS_frobNorm_singular_action]
  by_cases hi : 0 < svdSingVal E i
  · simp only [hi, ↓reduceIte]
    have hu1 : ‖svdLeftVec E i‖ = 1 := by
      have h1 : inner ℝ (svdLeftVec E i) (svdLeftVec E i) = 1 := by rw [svdLeftVec_inner]; simp [hi]
      rw [real_inner_self_eq_norm_sq] at h1; nlinarith [norm_nonneg (svdLeftVec E i)]
    by_cases hpos : 0 < frobSqRect E
    · simp only [hpos, ↓reduceIte, norm_smul, hu1, mul_one, Real.norm_eq_abs, sq_abs]
      have hr0 : 0 ≤ svdSingVal E i / Real.sqrt (frobSqRect E) :=
        div_nonneg (svdSingVal_nonneg E i) (Real.sqrt_nonneg _)
      have hr1 : svdSingVal E i / Real.sqrt (frobSqRect E) ≤ 1 := by
        rw [div_le_one (Real.sqrt_pos.mpr hpos)]
        have hsq_le : svdSingVal E i ^ 2 ≤ frobSqRect E := by
          rw [(rect_singular_system_exists E).2.2.2.2.2.1]
          exact Finset.single_le_sum (f := fun j => svdSingVal E j ^ 2)
            (fun j _ => sq_nonneg _) (Finset.mem_univ i)
        calc svdSingVal E i = Real.sqrt (svdSingVal E i ^ 2) := (Real.sqrt_sq (svdSingVal_nonneg E i)).symm
          _ ≤ Real.sqrt (frobSqRect E) := Real.sqrt_le_sqrt hsq_le
      have hb := nsCubicPoly_iter_bounds hr0 hr1 T
      nlinarith [hr0.trans hb.1, hb.2.1]
    · simp [hpos]
  · have hu0 : svdLeftVec E i = 0 := by unfold svdLeftVec; simp [hi]
    simp [hi, hu0]

theorem rectNS_cubic_rank_preserved {m n : ℕ} (E : Rect m n) (T : ℕ) :
    (rectNSCubicIter T (rectFrobNormalize E)).rank = E.rank := by
  by_cases hpos : 0 < frobSqRect E
  · rw [← finrank_range_toEuclideanLin_eq_rank, ← finrank_range_toEuclideanLin_eq_rank]
    have hsame : LinearMap.range (rectNSCubicIter T (rectFrobNormalize E)).toEuclideanLin =
        LinearMap.range E.toEuclideanLin := by
      have hcoeff_pos : ∀ i : Fin n, 0 < svdSingVal E i →
          0 < nsCubicPoly^[T] (svdSingVal E i / Real.sqrt (frobSqRect E)) := by
        intro i hi
        have hr0 : 0 < svdSingVal E i / Real.sqrt (frobSqRect E) :=
          div_pos hi (Real.sqrt_pos.mpr hpos)
        have hr1 : svdSingVal E i / Real.sqrt (frobSqRect E) ≤ 1 := by
          rw [div_le_one (Real.sqrt_pos.mpr hpos)]
          have hsq_le : svdSingVal E i ^ 2 ≤ frobSqRect E := by
            rw [(rect_singular_system_exists E).2.2.2.2.2.1]
            exact Finset.single_le_sum (f := fun j => svdSingVal E j ^ 2)
              (fun j _ => sq_nonneg _) (Finset.mem_univ i)
          calc svdSingVal E i = Real.sqrt (svdSingVal E i ^ 2) := (Real.sqrt_sq (svdSingVal_nonneg E i)).symm
            _ ≤ Real.sqrt (frobSqRect E) := Real.sqrt_le_sqrt hsq_le
        exact lt_of_lt_of_le hr0 (nsCubicPoly_iter_bounds (le_of_lt hr0) hr1 T).1
      apply le_antisymm
      · rintro _ ⟨x, rfl⟩
        have hx : x = ∑ i : Fin n, inner ℝ (svdRightBasis E i) x • svdRightBasis E i :=
          ((svdRightBasis E).sum_repr' x).symm
        rw [hx, map_sum]
        refine Submodule.sum_mem _ (fun i _ => ?_)
        rw [map_smul, rectNS_frobNorm_singular_action]
        simp only [hpos, ↓reduceIte]
        by_cases hi : 0 < svdSingVal E i
        · refine ⟨(inner ℝ (svdRightBasis E i) x *
            nsCubicPoly^[T] (svdSingVal E i / Real.sqrt (frobSqRect E)) / svdSingVal E i) • svdRightBasis E i, ?_⟩
          rw [map_smul, svd_apply_basis, smul_smul, smul_smul]
          congr 1
          have hne := ne_of_gt hi
          field_simp [hne]
        · have hu0 : svdLeftVec E i = 0 := by unfold svdLeftVec; simp [hi]
          simp [hu0]
      · rintro _ ⟨x, rfl⟩
        have hx : x = ∑ i : Fin n, inner ℝ (svdRightBasis E i) x • svdRightBasis E i :=
          ((svdRightBasis E).sum_repr' x).symm
        rw [hx, map_sum]
        refine Submodule.sum_mem _ (fun i _ => ?_)
        rw [map_smul, svd_apply_basis]
        by_cases hi : 0 < svdSingVal E i
        · have hcp := hcoeff_pos i hi
          refine ⟨(inner ℝ (svdRightBasis E i) x * svdSingVal E i /
            nsCubicPoly^[T] (svdSingVal E i / Real.sqrt (frobSqRect E))) • svdRightBasis E i, ?_⟩
          rw [map_smul, rectNS_frobNorm_singular_action]
          simp only [hpos, ↓reduceIte, smul_smul]
          congr 1
          have hne := ne_of_gt hcp
          field_simp [hne]
        · have h0 : svdSingVal E i = 0 := le_antisymm (not_lt.mp hi) (svdSingVal_nonneg E i)
          simp [h0]
    rw [hsame]
  · have hE0 : E = 0 := by
      have hf0 : frobSqRect E = 0 := le_antisymm (not_lt.mp hpos) (frobSqRect_nonneg E)
      ext r c
      unfold frobSqRect frobInner at hf0
      have hr := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ =>
        Finset.sum_nonneg (fun j _ => mul_self_nonneg (E i j)))).mp hf0 r (Finset.mem_univ r)
      have hc := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => mul_self_nonneg (E r j))).mp
        hr c (Finset.mem_univ c)
      exact mul_self_eq_zero.mp hc
    subst hE0
    have hfn : rectFrobNormalize (0 : Rect m n) = 0 := by unfold rectFrobNormalize; simp [hpos]
    rw [hfn, rectNS_cubic_zero_fixed]

/-- **Sharp Conditioning Lower Bound on Normalized Smallest Singular Value
(`rectNS_sigma_min_normalized_sharp`):**
For `r ≥ 1` positive singular values bounded in `[σ_min, σ_max]` with `κ = σ_max / σ_min`:
`1 / √(1 + (r - 1) κ²) ≤ σ_min / √(∑ σ_i²)`, attained when one value is `σ_min` and `r - 1` equal `σ_max`. -/
theorem rectNS_sigma_min_normalized_sharp {r : ℕ} (hr : 1 ≤ r) {σ : Fin r → ℝ}
    {σ_min σ_max : ℝ} (hmin : 0 < σ_min) (hle : ∀ i, σ_min ≤ σ i ∧ σ i ≤ σ_max)
    (i₀ : Fin r) (hi₀ : σ i₀ = σ_min) :
    let κ := σ_max / σ_min
    1 / Real.sqrt (1 + ((r : ℝ) - 1) * κ ^ 2) ≤
      σ_min / Real.sqrt (∑ i : Fin r, σ i ^ 2) := by
  dsimp only
  set κ := σ_max / σ_min
  have hsum_pos : 0 < ∑ i : Fin r, σ i ^ 2 :=
    Finset.sum_pos (fun i _ => sq_pos_of_pos (lt_of_lt_of_le hmin (hle i).1))
      ⟨i₀, Finset.mem_univ i₀⟩
  have hsum_le : ∑ i : Fin r, σ i ^ 2 ≤ σ_min ^ 2 * (1 + ((r : ℝ) - 1) * κ ^ 2) := by
    have hsplit : ∑ i : Fin r, σ i ^ 2 =
        σ i₀ ^ 2 + ∑ i ∈ Finset.univ.erase i₀, σ i ^ 2 :=
      (Finset.add_sum_erase Finset.univ (fun i => σ i ^ 2) (Finset.mem_univ i₀)).symm
    have herase : ∑ i ∈ Finset.univ.erase i₀, σ i ^ 2 ≤ ((r : ℝ) - 1) * σ_max ^ 2 := by
      calc ∑ i ∈ Finset.univ.erase i₀, σ i ^ 2
          ≤ ∑ _i ∈ Finset.univ.erase i₀, σ_max ^ 2 :=
            Finset.sum_le_sum (fun i _ => pow_le_pow_left₀ (le_of_lt (lt_of_lt_of_le hmin (hle i).1)) (hle i).2 2)
        _ = ((Finset.univ.erase i₀).card : ℝ) * σ_max ^ 2 := by rw [Finset.sum_const, nsmul_eq_mul]
        _ = ((r : ℝ) - 1) * σ_max ^ 2 := by
            rw [Finset.card_erase_of_mem (Finset.mem_univ i₀), Finset.card_univ, Fintype.card_fin,
                Nat.cast_sub hr, Nat.cast_one]
    have hκ : σ_min ^ 2 * κ ^ 2 = σ_max ^ 2 := by
      dsimp only [κ]; field_simp [ne_of_gt hmin]
    rw [hsplit, hi₀]
    nlinarith
  have hfac_pos : 0 < 1 + ((r : ℝ) - 1) * κ ^ 2 := by
    have hr1 : (1 : ℝ) ≤ (r : ℝ) := by exact_mod_cast hr
    have hnn : 0 ≤ ((r : ℝ) - 1) * κ ^ 2 := mul_nonneg (by linarith) (sq_nonneg _)
    linarith
  have hsqrt_le : Real.sqrt (∑ i : Fin r, σ i ^ 2) ≤
      σ_min * Real.sqrt (1 + ((r : ℝ) - 1) * κ ^ 2) := by
    calc Real.sqrt (∑ i : Fin r, σ i ^ 2)
        ≤ Real.sqrt (σ_min ^ 2 * (1 + ((r : ℝ) - 1) * κ ^ 2)) := Real.sqrt_le_sqrt hsum_le
      _ = σ_min * Real.sqrt (1 + ((r : ℝ) - 1) * κ ^ 2) := by
          rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (le_of_lt hmin)]
  rw [div_le_div_iff₀ (Real.sqrt_pos.mpr hfac_pos) (Real.sqrt_pos.mpr hsum_pos), one_mul]
  linarith

/-- **Finite-Iteration Rectangular NS Spectral Error to Exact `partialPolar` (`rectNS_partialPolar_error`):**
If every positive singular value satisfies `a ≤ σ_i / ‖E‖_F` (`0 ≤ a ≤ 1`), then
`‖rectNSCubicIter T (rectFrobNormalize E) - partialPolar E‖_{2→2} ≤ 1 - f^[T](a)`. -/
theorem rectNS_partialPolar_error {m n : ℕ} (E : Rect m n) (T : ℕ) {a : ℝ}
    (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (hpos : 0 < frobSqRect E)
    (hmin : ∀ i : Fin n, 0 < svdSingVal E i → a ≤ svdSingVal E i / Real.sqrt (frobSqRect E)) :
    opNormRect (rectNSCubicIter T (rectFrobNormalize E) - partialPolar E) ≤
      1 - nsCubicPoly^[T] a := by
  have hb_a := nsCubicPoly_iter_bounds ha0 ha1 T
  have hMnn : 0 ≤ 1 - nsCubicPoly^[T] a := by linarith [hb_a.2.1]
  rw [opNormRect_le_iff hMnn]
  intro x
  have hx : x = ∑ i : Fin n, inner ℝ (svdRightBasis E i) x • svdRightBasis E i :=
    ((svdRightBasis E).sum_repr' x).symm
  let d : Fin n → ℝ := fun i =>
    if 0 < svdSingVal E i then nsCubicPoly^[T] (svdSingVal E i / Real.sqrt (frobSqRect E)) - 1 else 0
  have hact : (rectNSCubicIter T (rectFrobNormalize E) - partialPolar E).toEuclideanLin x =
      ∑ i : Fin n, (d i * inner ℝ (svdRightBasis E i) x) • svdLeftVec E i := by
    conv_lhs => rw [hx]
    rw [map_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [map_smul, map_sub, LinearMap.sub_apply, rectNS_frobNorm_singular_action, partialPolar_toEuclideanLin]
    have hp : ∑ j : Fin n, (if 0 < svdSingVal E j then inner ℝ (svdRightBasis E j) (svdRightBasis E i) else 0) •
        svdLeftVec E j = (if 0 < svdSingVal E i then (1 : ℝ) else 0) • svdLeftVec E i := by
      rw [Finset.sum_eq_single i]
      · rw [real_inner_self_eq_norm_sq, (svdRightBasis E).orthonormal.1 i, one_pow]
      · intro j _ hji; rw [(svdRightBasis E).orthonormal.2 hji]; simp
      · intro h; exact absurd (Finset.mem_univ _) h
    rw [hp]
    simp only [hpos, ↓reduceIte, ← sub_smul, smul_smul, d]
    by_cases hi : 0 < svdSingVal E i
    · simp only [hi, ↓reduceIte]; congr 1; ring
    · have hu0 : svdLeftVec E i = 0 := by unfold svdLeftVec; simp [hi]
      simp [hi, hu0]
  have hd_le : ∀ i : Fin n, d i ^ 2 ≤ (1 - nsCubicPoly^[T] a) ^ 2 := by
    intro i
    dsimp only [d]
    by_cases hi : 0 < svdSingVal E i
    · simp only [hi, ↓reduceIte]
      have hr1 : svdSingVal E i / Real.sqrt (frobSqRect E) ≤ 1 := by
        rw [div_le_one (Real.sqrt_pos.mpr hpos)]
        have hsq_le : svdSingVal E i ^ 2 ≤ frobSqRect E := by
          rw [(rect_singular_system_exists E).2.2.2.2.2.1]
          exact Finset.single_le_sum (f := fun j => svdSingVal E j ^ 2)
            (fun j _ => sq_nonneg _) (Finset.mem_univ i)
        calc svdSingVal E i = Real.sqrt (svdSingVal E i ^ 2) := (Real.sqrt_sq (svdSingVal_nonneg E i)).symm
          _ ≤ Real.sqrt (frobSqRect E) := Real.sqrt_le_sqrt hsq_le
      have hmono := nsCubicPoly_iter_mono ha0 (hmin i hi) hr1 T
      have hbi := nsCubicPoly_iter_bounds (ha0.trans (hmin i hi)) hr1 T
      nlinarith
    · simp only [hi, ↓reduceIte]
      have : (0 : ℝ) ^ 2 = 0 := by norm_num
      rw [this]
      exact sq_nonneg _
  have hnorm_sq : ‖(rectNSCubicIter T (rectFrobNormalize E) - partialPolar E).toEuclideanLin x‖ ^ 2 ≤
      ((1 - nsCubicPoly^[T] a) * ‖x‖) ^ 2 := by
    rw [hact, ← real_inner_self_eq_norm_sq, sum_inner, mul_pow]
    have hexp : ∑ i : Fin n, inner ℝ ((d i * inner ℝ (svdRightBasis E i) x) • svdLeftVec E i)
          (∑ j : Fin n, (d j * inner ℝ (svdRightBasis E j) x) • svdLeftVec E j) =
        ∑ i : Fin n, (if 0 < svdSingVal E i then d i ^ 2 * inner ℝ (svdRightBasis E i) x ^ 2 else 0) := by
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [inner_sum, Finset.sum_eq_single i]
      · rw [inner_smul_left, inner_smul_right, svdLeftVec_inner]
        by_cases hi : 0 < svdSingVal E i
        · simp only [hi, and_self, ↓reduceIte, mul_one, conj_trivial]; ring
        · simp [hi]
      · intro j _ hji
        rw [inner_smul_left, inner_smul_right, svdLeftVec_inner]; simp [Ne.symm hji]
      · intro h; exact absurd (Finset.mem_univ _) h
    rw [hexp]
    have hx_sq : ∑ i : Fin n, inner ℝ (svdRightBasis E i) x ^ 2 = ‖x‖ ^ 2 := by
      simpa [Real.norm_eq_abs, sq_abs] using (svdRightBasis E).sum_sq_norm_inner_right x
    rw [← hx_sq, Finset.mul_sum]
    refine Finset.sum_le_sum (fun i _ => ?_)
    by_cases hi : 0 < svdSingVal E i
    · simp only [hi, ↓reduceIte]
      exact mul_le_mul_of_nonneg_right (hd_le i) (sq_nonneg _)
    · simp only [hi, ↓reduceIte]; exact mul_nonneg (sq_nonneg _) (sq_nonneg _)
  nlinarith [norm_nonneg ((rectNSCubicIter T (rectFrobNormalize E) - partialPolar E).toEuclideanLin x),
    mul_nonneg hMnn (norm_nonneg x)]

/-- **Exact Finite-Iteration Alignment Sandwich (`rectNS_alignment_lower` & `rectNS_alignment_upper`):**
For EVERY `E ∈ ℝ^{m × n}` and EVERY `T ≥ 0`:
`‖E‖_F ≤ ⟨E, X_T⟩ ≤ ‖E‖_*`! -/
theorem rectNS_alignment_lower {m n : ℕ} (E : Rect m n) (T : ℕ) :
    Real.sqrt (frobSqRect E) ≤ frobInner E (rectNSCubicIter T (rectFrobNormalize E)) := by
  by_cases hpos : 0 < frobSqRect E
  · rw [frobInner_eq_svd_sum]
    have hterm : ∀ i : Fin n,
        svdSingVal E i ^ 2 / Real.sqrt (frobSqRect E) ≤
          svdSingVal E i * inner ℝ (svdLeftVec E i)
            ((rectNSCubicIter T (rectFrobNormalize E)).toEuclideanLin (svdRightBasis E i)) := by
      intro i
      rw [rectNS_frobNorm_singular_action]
      simp only [hpos, ↓reduceIte, inner_smul_right, svdLeftVec_inner]
      by_cases hi : 0 < svdSingVal E i
      · simp only [hi, and_self, ↓reduceIte, mul_one]
        have hr0 : 0 ≤ svdSingVal E i / Real.sqrt (frobSqRect E) :=
          div_nonneg (svdSingVal_nonneg E i) (Real.sqrt_nonneg _)
        have hr1 : svdSingVal E i / Real.sqrt (frobSqRect E) ≤ 1 := by
          rw [div_le_one (Real.sqrt_pos.mpr hpos)]
          have hsq_le : svdSingVal E i ^ 2 ≤ frobSqRect E := by
            rw [(rect_singular_system_exists E).2.2.2.2.2.1]
            exact Finset.single_le_sum (f := fun j => svdSingVal E j ^ 2)
              (fun j _ => sq_nonneg _) (Finset.mem_univ i)
          calc svdSingVal E i = Real.sqrt (svdSingVal E i ^ 2) := (Real.sqrt_sq (svdSingVal_nonneg E i)).symm
            _ ≤ Real.sqrt (frobSqRect E) := Real.sqrt_le_sqrt hsq_le
        have hge := (nsCubicPoly_iter_bounds hr0 hr1 T).1
        calc svdSingVal E i ^ 2 / Real.sqrt (frobSqRect E)
            = svdSingVal E i * (svdSingVal E i / Real.sqrt (frobSqRect E)) := by ring
          _ ≤ svdSingVal E i * nsCubicPoly^[T] (svdSingVal E i / Real.sqrt (frobSqRect E)) :=
              mul_le_mul_of_nonneg_left hge (le_of_lt hi)
      · have h0 : svdSingVal E i = 0 := le_antisymm (not_lt.mp hi) (svdSingVal_nonneg E i)
        simp [h0]
    have hsum := Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => hterm i)
    have hlhs : ∑ i : Fin n, svdSingVal E i ^ 2 / Real.sqrt (frobSqRect E) = Real.sqrt (frobSqRect E) := by
      rw [← Finset.sum_div, ← (rect_singular_system_exists E).2.2.2.2.2.1]
      have hsq : Real.sqrt (frobSqRect E) ^ 2 = frobSqRect E :=
        Real.sq_sqrt (le_of_lt hpos)
      have hne := ne_of_gt (Real.sqrt_pos.mpr hpos)
      field_simp [hne]
      exact hsq.symm
    linarith
  · have hf0 : frobSqRect E = 0 := le_antisymm (not_lt.mp hpos) (frobSqRect_nonneg E)
    have hfn : rectFrobNormalize E = 0 := by unfold rectFrobNormalize; simp [hpos]
    rw [hf0, Real.sqrt_zero, hfn, rectNS_cubic_zero_fixed]
    simp [frobInner]

theorem rectNS_alignment_upper {m n : ℕ} (E : Rect m n) (T : ℕ) :
    frobInner E (rectNSCubicIter T (rectFrobNormalize E)) ≤ nuclearNormRect E :=
  rect_spectral_nuclear_duality E _ (rectNS_cubic_iter_contractive E T)

/-- **Flat-Spectrum Witness (`rectNS_flat_spectrum_witness`):**
When all `r ≥ 1` nonzero singular values of `E` equal a common `σ > 0`, `T` steps of cubic NS
scale `partialPolar E` uniformly by `nsCubicPoly^[T] (1 / √r)`. -/
theorem rectNS_flat_spectrum_witness {m n : ℕ} (E : Rect m n) (T : ℕ) {σ : ℝ} (hσ : 0 < σ)
    (hflat : ∀ i : Fin n, svdSingVal E i = 0 ∨ svdSingVal E i = σ) (hr : 0 < E.rank) :
    rectNSCubicIter T (rectFrobNormalize E) =
      (nsCubicPoly^[T] (1 / Real.sqrt (E.rank : ℝ))) • partialPolar E := by
  have hfrob_eq : frobSqRect E = (E.rank : ℝ) * σ ^ 2 := by
    rw [(rect_singular_system_exists E).2.2.2.2.2.1, ← (rect_singular_system_exists E).2.2.2.2.2.2]
    have hterm : ∀ i : Fin n, svdSingVal E i ^ 2 = if 0 < svdSingVal E i then σ ^ 2 else 0 := by
      intro i
      rcases hflat i with h0 | hs
      · simp [h0]
      · simp [hs, hσ]
    simp_rw [hterm, ← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
  have hpos : 0 < frobSqRect E := by
    rw [hfrob_eq]; exact mul_pos (Nat.cast_pos.mpr hr) (sq_pos_of_pos hσ)
  have hsqrt_frob : Real.sqrt (frobSqRect E) = Real.sqrt (E.rank : ℝ) * σ := by
    rw [hfrob_eq, Real.sqrt_mul (Nat.cast_nonneg _), Real.sqrt_sq (le_of_lt hσ)]
  have hlin : ∀ x : Vec n,
      (rectNSCubicIter T (rectFrobNormalize E)).toEuclideanLin x =
        ((nsCubicPoly^[T] (1 / Real.sqrt (E.rank : ℝ))) • partialPolar E).toEuclideanLin x := by
    intro x
    have hx : x = ∑ i : Fin n, inner ℝ (svdRightBasis E i) x • svdRightBasis E i :=
      ((svdRightBasis E).sum_repr' x).symm
    rw [hx, map_sum, map_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [map_smul, map_smul]
    congr 1
    rw [rectNS_frobNorm_singular_action, map_smul, LinearMap.smul_apply, partialPolar_toEuclideanLin]
    have hp : ∑ j : Fin n, (if 0 < svdSingVal E j then inner ℝ (svdRightBasis E j) (svdRightBasis E i) else 0) •
        svdLeftVec E j = (if 0 < svdSingVal E i then (1 : ℝ) else 0) • svdLeftVec E i := by
      rw [Finset.sum_eq_single i]
      · rw [real_inner_self_eq_norm_sq, (svdRightBasis E).orthonormal.1 i, one_pow]
      · intro j _ hji; rw [(svdRightBasis E).orthonormal.2 hji]; simp
      · intro h; exact absurd (Finset.mem_univ _) h
    rw [hp]
    simp only [hpos, ↓reduceIte]
    rcases hflat i with h0 | hs
    · have hu0 : svdLeftVec E i = 0 := by unfold svdLeftVec; simp [h0]
      simp [h0, hu0]
    · simp only [hs, hσ, ↓reduceIte, one_smul]
      rw [hsqrt_frob]
      have hdiv : σ / (Real.sqrt (E.rank : ℝ) * σ) = 1 / Real.sqrt (E.rank : ℝ) := by
        field_simp [ne_of_gt hσ, ne_of_gt (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hr))]
      rw [hdiv]
  ext r c
  let ec : Vec n := (EuclideanSpace.equiv (Fin n) ℝ).symm (fun k => if k = c then 1 else 0)
  have he := congr_arg (fun v : Vec m => v.ofLp r) (hlin ec)
  simpa [toEuclideanLin_ofLp, Matrix.mulVec, dotProduct, ec] using he

/-- **Monotone Quintic Invariant (`rectNS_quintic_invariant`) & Exact Cubic-Convergence Error
(`rectNS_quintic_error_exact`):** -/
theorem rectNS_quintic_invariant {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    x ≤ nsQuinticPoly x ∧ nsQuinticPoly x ≤ 1 := by
  unfold nsQuinticPoly
  have h1 : (15 * x - 10 * x ^ 3 + 3 * x ^ 5) / 8 - x =
      x * (1 - x ^ 2) * (7 - 3 * x ^ 2) / 8 := by ring
  have h2 : 1 - (15 * x - 10 * x ^ 3 + 3 * x ^ 5) / 8 =
      (1 - x) ^ 3 * (8 + 9 * x + 3 * x ^ 2) / 8 := by ring
  have h1mx2 : 0 ≤ 1 - x ^ 2 := by nlinarith
  have h7 : 0 ≤ 7 - 3 * x ^ 2 := by nlinarith
  have h1mx3 : 0 ≤ (1 - x) ^ 3 := pow_nonneg (by linarith) 3
  have h8 : 0 ≤ 8 + 9 * x + 3 * x ^ 2 := by nlinarith
  have hpos1 : 0 ≤ x * (1 - x ^ 2) * (7 - 3 * x ^ 2) / 8 := by positivity
  have hpos2 : 0 ≤ (1 - x) ^ 3 * (8 + 9 * x + 3 * x ^ 2) / 8 := by positivity
  constructor <;> linarith

theorem rectNS_quintic_error_exact (x : ℝ) :
    1 - nsQuinticPoly x ^ 2 =
      (1 - x ^ 2) ^ 3 * (40 + 15 * (1 - x ^ 2) + 9 * (1 - x ^ 2) ^ 2) / 64 ∧
    (0 ≤ x → x ≤ 1 → 1 - nsQuinticPoly x ^ 2 ≤ (1 - x ^ 2) ^ 3) := by
  unfold nsQuinticPoly
  constructor
  · ring
  · intro hx0 hx1
    have hid : 1 - ((15 * x - 10 * x ^ 3 + 3 * x ^ 5) / 8) ^ 2 =
        (1 - x ^ 2) ^ 3 * (40 + 15 * (1 - x ^ 2) + 9 * (1 - x ^ 2) ^ 2) / 64 := by ring
    rw [hid]
    have he0 : 0 ≤ 1 - x ^ 2 := by nlinarith
    have he1 : 1 - x ^ 2 ≤ 1 := by nlinarith
    have hpoly : 40 + 15 * (1 - x ^ 2) + 9 * (1 - x ^ 2) ^ 2 ≤ 64 := by nlinarith
    have he3 : 0 ≤ (1 - x ^ 2) ^ 3 := pow_nonneg he0 3
    nlinarith

/-- Reference cubic NS FLOPs for a `p × s` (`p ≥ s`) working orientation over `T` steps. -/
def rectNSCubicFlops (m n T : ℕ) : ℕ :=
  4 * T * m * n * min m n

/-- Reference Horner-form quintic NS FLOPs for a `p × s` (`p = max m n`, `s = min m n`) matrix. -/
def rectNSQuinticFlops (m n T : ℕ) : ℕ :=
  let p := max m n
  let s := min m n
  T * (4 * p * s ^ 2 + 2 * s ^ 3 + s ^ 2)

/-- **Exact Cubic NS Reference Schedule FLOPs (`rectNS_cubic_flops_exact`):**
`XᵀX` (`s²(2p - 1)`) + `3I - G` (`s²`) + `X(3I - G)` (`ps(2s - 1)`) + `·(1/2)` (`ps`) = `4 p s²`
= `4 m n min(m, n)` per iteration. -/
theorem rectNS_cubic_flops_exact {m n : ℕ} (hm : 1 ≤ m) (hn : 1 ≤ n) (T : ℕ) :
    let p := max m n
    let s := min m n
    T * (s ^ 2 * (2 * p - 1) + s ^ 2 + p * s * (2 * s - 1) + p * s) = rectNSCubicFlops m n T := by
  dsimp only
  unfold rectNSCubicFlops
  have hp : 1 ≤ max m n := le_trans hm (le_max_left m n)
  have hs : 1 ≤ min m n := le_min hm hn
  have h1 : (min m n) ^ 2 * (2 * max m n - 1) + (min m n) ^ 2 = 2 * max m n * (min m n) ^ 2 := by
    have : 2 * max m n - 1 + 1 = 2 * max m n := by omega
    calc (min m n) ^ 2 * (2 * max m n - 1) + (min m n) ^ 2
        = (min m n) ^ 2 * (2 * max m n - 1 + 1) := by ring
      _ = (min m n) ^ 2 * (2 * max m n) := by rw [this]
      _ = 2 * max m n * (min m n) ^ 2 := by ring
  have h2 : max m n * min m n * (2 * min m n - 1) + max m n * min m n =
      2 * max m n * (min m n) ^ 2 := by
    have : 2 * min m n - 1 + 1 = 2 * min m n := by omega
    calc max m n * min m n * (2 * min m n - 1) + max m n * min m n
        = max m n * min m n * (2 * min m n - 1 + 1) := by ring
      _ = max m n * min m n * (2 * min m n) := by rw [this]
      _ = 2 * max m n * (min m n) ^ 2 := by ring
  have hps : max m n * min m n = m * n := by
    rcases le_total m n with h | h
    · rw [max_eq_right h, min_eq_left h, mul_comm]
    · rw [max_eq_left h, min_eq_right h]
  calc T * ((min m n) ^ 2 * (2 * max m n - 1) + (min m n) ^ 2 +
        max m n * min m n * (2 * min m n - 1) + max m n * min m n)
      = T * (((min m n) ^ 2 * (2 * max m n - 1) + (min m n) ^ 2) +
          (max m n * min m n * (2 * min m n - 1) + max m n * min m n)) := by ring
    _ = T * (2 * max m n * (min m n) ^ 2 + 2 * max m n * (min m n) ^ 2) := by
          rw [h1, h2]
    _ = 4 * T * (max m n * min m n) * min m n := by ring
    _ = 4 * T * m * n * min m n := by rw [hps]; ring

theorem rectNS_quintic_flops_exact (m n T : ℕ) :
    rectNSQuinticFlops m n T = T * (4 * max m n * min m n ^ 2 + 2 * min m n ^ 3 + min m n ^ 2) :=
  rfl

/-- Exact cubic NS FLOPs for a stacked Clos-3 map (`m` copies, base width `d = a * b`):
`b1, b3` have `m * b` square `a × a` blocks each; `b2` has `m * a` square `b × b` blocks. -/
def clos3NSFlops (m a b T : ℕ) : ℕ :=
  2 * (m * b) * rectNSCubicFlops a a T + (m * a) * rectNSCubicFlops b b T

theorem clos3_ns_flops_exact (m a b T : ℕ) :
    clos3NSFlops m a b T = 4 * T * m * (a * b) * (2 * a ^ 2 + b ^ 2) := by
  unfold clos3NSFlops rectNSCubicFlops
  simp only [min_self]
  ring

/-- **AM-GM Lower Bound on Clos-3 NS Work (`clos3_ns_work_amgm`):**
For `a, b ≥ 0`, `2 √2 a b ≤ 2 a² + b²`, with equality iff `b = √2 a`. -/
theorem clos3_ns_work_amgm (a b : ℝ) :
    2 * Real.sqrt 2 * (a * b) ≤ 2 * a ^ 2 + b ^ 2 ∧
    (2 * a ^ 2 + b ^ 2 = 2 * Real.sqrt 2 * (a * b) ↔ b = Real.sqrt 2 * a) := by
  have hsq2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hdiff : 2 * a ^ 2 + b ^ 2 - 2 * Real.sqrt 2 * (a * b) = (b - Real.sqrt 2 * a) ^ 2 := by
    calc 2 * a ^ 2 + b ^ 2 - 2 * Real.sqrt 2 * (a * b)
        = (Real.sqrt 2 ^ 2) * a ^ 2 + b ^ 2 - 2 * Real.sqrt 2 * (a * b) := by rw [hsq2]
      _ = (b - Real.sqrt 2 * a) ^ 2 := by ring
  constructor
  · linarith [sq_nonneg (b - Real.sqrt 2 * a)]
  · constructor
    · intro heq
      have h0 : (b - Real.sqrt 2 * a) ^ 2 = 0 := by linarith
      linarith [sq_eq_zero_iff.mp h0]
    · intro h
      have h0 : (b - Real.sqrt 2 * a) ^ 2 = 0 := by rw [h, sub_self, zero_pow (by norm_num)]
      linarith

/-- **Exact Dense-vs-Clos-3 NS Arithmetic Ratio (`clos3_ns_dense_ratio`):**
Including concrete T2b SwiGLU witnesses (`42.67×` at `d = 128`, `85.33×` at `d = 256`). -/
theorem clos3_ns_dense_ratio {m a b T : ℕ} (hm : 0 < m) (ha : 0 < a) (hb : 0 < b) (hT : 0 < T) :
    let d := a * b
    ((rectNSCubicFlops (m * d) d T : ℝ) / (clos3NSFlops m a b T : ℝ) =
      (d : ℝ) ^ 2 / (2 * (a : ℝ) ^ 2 + (b : ℝ) ^ 2)) ∧
    3 * rectNSCubicFlops (3 * 128) 128 7 = 528482304 ∧
    3 * clos3NSFlops 3 8 16 7 = 12386304 ∧
    3 * rectNSCubicFlops (3 * 256) 256 7 = 4227858432 ∧
    3 * clos3NSFlops 3 16 16 7 = 49545216 := by
  dsimp only
  refine ⟨?_, by decide, by decide, by decide, by decide⟩
  have hmin : min (m * (a * b)) (a * b) = a * b :=
    min_eq_right (Nat.le_mul_of_pos_left _ hm)
  unfold rectNSCubicFlops
  rw [hmin, clos3_ns_flops_exact]
  push_cast
  have hT_ne : (T : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hT)
  have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)
  have ha_ne : (a : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt ha)
  have hb_ne : (b : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hb)
  have hden_ne : 2 * (a : ℝ) ^ 2 + (b : ℝ) ^ 2 ≠ 0 := by positivity
  field_simp [hT_ne, hm_ne, ha_ne, hb_ne, hden_ne]

/-! ### III.3 Unified Optimizer Dynamics, Safeguarded Stationarity, WD Balls, & AMP (`Section G`) -/

/-- Helper: submultiplicativity and triangle inequality for `opNormRect`. -/
theorem opNormRect_add_le {m n : ℕ} (A B : Rect m n) :
    opNormRect (A + B) ≤ opNormRect A + opNormRect B := by
  unfold opNormRect
  rw [map_add, map_add]
  exact norm_add_le _ _

theorem opNormRect_mul_le {m k n : ℕ} (A : Rect m k) (B : Rect k n) :
    opNormRect (A * B) ≤ opNormRect A * opNormRect B := by
  rw [opNormRect_le_iff (mul_nonneg (opNormRect_nonneg A) (opNormRect_nonneg B))]
  intro x
  rw [toEuclideanLin_mul]
  calc ‖A.toEuclideanLin (B.toEuclideanLin x)‖
      ≤ opNormRect A * ‖B.toEuclideanLin x‖ := opNormRect_mulVec_le A _
    _ ≤ opNormRect A * (opNormRect B * ‖x‖) :=
        mul_le_mul_of_nonneg_left (opNormRect_mulVec_le B x) (opNormRect_nonneg A)
    _ = opNormRect A * opNormRect B * ‖x‖ := by ring

theorem opNormRect_smul_eq {m n : ℕ} (c : ℝ) (A : Rect m n) :
    opNormRect (c • A) = |c| * opNormRect A := by
  unfold opNormRect
  rw [map_smul, map_smul, norm_smul, Real.norm_eq_abs]

theorem opNormRect_one {n : ℕ} (hn : 0 < n) : opNormRect (1 : Rect n n) = 1 := by
  apply le_antisymm
  · rw [opNormRect_le_iff zero_le_one]; intro x; rw [toEuclideanLin_one, one_mul]
  · let e0 : Vec n := (EuclideanSpace.equiv (Fin n) ℝ).symm (fun k => if k = ⟨0, hn⟩ then 1 else 0)
    have he : ‖e0‖ = 1 := by
      have hsq : ‖e0‖ ^ 2 = 1 := by rw [EuclideanSpace.norm_sq_eq]; simp [e0]
      nlinarith [norm_nonneg e0]
    have hle := opNormRect_mulVec_le (1 : Rect n n) e0
    rw [toEuclideanLin_one, he, mul_one] at hle
    exact hle

/-- **Exact Balanced Three-Leg Operator Perturbation Upper Bound (`balanced_three_leg_change_upper`):**
For `W1' = W1 + Δ1`, `W2' = W2 + Δ2`, `W3' = W3 + Δ3` with `‖W_i‖₂ ≤ s_i` and `‖Δ_i‖₂ ≤ δ_i`:
`‖W1' W2' W3' - W1 W2 W3‖₂ ≤ (s1 + δ1)(s2 + δ2)(s3 + δ3) - s1 s2 s3`. -/
theorem balanced_three_leg_change_upper {d : ℕ} (W1 W2 W3 Δ1 Δ2 Δ3 : Rect d d)
    {s1 s2 s3 δ1 δ2 δ3 : ℝ}
    (hs1 : opNormRect W1 ≤ s1) (hs2 : opNormRect W2 ≤ s2) (hs3 : opNormRect W3 ≤ s3)
    (hδ1 : opNormRect Δ1 ≤ δ1) (hδ2 : opNormRect Δ2 ≤ δ2) (hδ3 : opNormRect Δ3 ≤ δ3) :
    opNormRect ((W1 + Δ1) * (W2 + Δ2) * (W3 + Δ3) - W1 * W2 * W3) ≤
      (s1 + δ1) * (s2 + δ2) * (s3 + δ3) - s1 * s2 * s3 := by
  have h1 : 0 ≤ s1 := (opNormRect_nonneg W1).trans hs1
  have h2 : 0 ≤ s2 := (opNormRect_nonneg W2).trans hs2
  have h3 : 0 ≤ s3 := (opNormRect_nonneg W3).trans hs3
  have hd1 : 0 ≤ δ1 := (opNormRect_nonneg Δ1).trans hδ1
  have hd2 : 0 ≤ δ2 := (opNormRect_nonneg Δ2).trans hδ2
  have hd3 : 0 ≤ δ3 := (opNormRect_nonneg Δ3).trans hδ3
  have hexp : (W1 + Δ1) * (W2 + Δ2) * (W3 + Δ3) - W1 * W2 * W3 =
      Δ1 * W2 * W3 + W1 * Δ2 * W3 + W1 * W2 * Δ3 +
      Δ1 * Δ2 * W3 + Δ1 * W2 * Δ3 + W1 * Δ2 * Δ3 + Δ1 * Δ2 * Δ3 := by
    simp only [Matrix.add_mul, Matrix.mul_add]
    abel
  rw [hexp]
  have htri3 : ∀ A B C : Rect d d,
      opNormRect (A * B * C) ≤ opNormRect A * opNormRect B * opNormRect C := fun A B C =>
    (opNormRect_mul_le (A * B) C).trans
      (mul_le_mul_of_nonneg_right (opNormRect_mul_le A B) (opNormRect_nonneg C))
  have hb : ∀ (A B C : Rect d d) (a b c : ℝ),
      opNormRect A ≤ a → opNormRect B ≤ b → opNormRect C ≤ c →
      opNormRect (A * B * C) ≤ a * b * c := fun A B C a b c ha hb hc => by
    refine (htri3 A B C).trans ?_
    exact mul_le_mul (mul_le_mul ha hb (opNormRect_nonneg B) ((opNormRect_nonneg A).trans ha))
      hc (opNormRect_nonneg C) (mul_nonneg ((opNormRect_nonneg A).trans ha) ((opNormRect_nonneg B).trans hb))
  have t1 := opNormRect_add_le (Δ1 * W2 * W3 + W1 * Δ2 * W3 + W1 * W2 * Δ3 + Δ1 * Δ2 * W3 +
      Δ1 * W2 * Δ3 + W1 * Δ2 * Δ3) (Δ1 * Δ2 * Δ3)
  have t2 := opNormRect_add_le (Δ1 * W2 * W3 + W1 * Δ2 * W3 + W1 * W2 * Δ3 + Δ1 * Δ2 * W3 +
      Δ1 * W2 * Δ3) (W1 * Δ2 * Δ3)
  have t3 := opNormRect_add_le (Δ1 * W2 * W3 + W1 * Δ2 * W3 + W1 * W2 * Δ3 + Δ1 * Δ2 * W3)
      (Δ1 * W2 * Δ3)
  have t4 := opNormRect_add_le (Δ1 * W2 * W3 + W1 * Δ2 * W3 + W1 * W2 * Δ3) (Δ1 * Δ2 * W3)
  have t5 := opNormRect_add_le (Δ1 * W2 * W3 + W1 * Δ2 * W3) (W1 * W2 * Δ3)
  have t6 := opNormRect_add_le (Δ1 * W2 * W3) (W1 * Δ2 * W3)
  have m1 := hb Δ1 W2 W3 δ1 s2 s3 hδ1 hs2 hs3
  have m2 := hb W1 Δ2 W3 s1 δ2 s3 hs1 hδ2 hs3
  have m3 := hb W1 W2 Δ3 s1 s2 δ3 hs1 hs2 hδ3
  have m4 := hb Δ1 Δ2 W3 δ1 δ2 s3 hδ1 hδ2 hs3
  have m5 := hb Δ1 W2 Δ3 δ1 s2 δ3 hδ1 hs2 hδ3
  have m6 := hb W1 Δ2 Δ3 s1 δ2 δ3 hs1 hδ2 hδ3
  have m7 := hb Δ1 Δ2 Δ3 δ1 δ2 δ3 hδ1 hδ2 hδ3
  linarith

/-- **Sharpness Witness for Balanced Three-Leg Bound (`balanced_three_leg_change_attained`):** -/
theorem balanced_three_leg_change_attained {d : ℕ} (hd : 0 < d)
    {s1 s2 s3 δ1 δ2 δ3 : ℝ}
    (hs1 : 0 ≤ s1) (hs2 : 0 ≤ s2) (hs3 : 0 ≤ s3)
    (hδ1 : 0 ≤ δ1) (hδ2 : 0 ≤ δ2) (hδ3 : 0 ≤ δ3) :
    let W1 : Rect d d := s1 • (1 : Rect d d)
    let W2 : Rect d d := s2 • (1 : Rect d d)
    let W3 : Rect d d := s3 • (1 : Rect d d)
    let Δ1 : Rect d d := δ1 • (1 : Rect d d)
    let Δ2 : Rect d d := δ2 • (1 : Rect d d)
    let Δ3 : Rect d d := δ3 • (1 : Rect d d)
    opNormRect ((W1 + Δ1) * (W2 + Δ2) * (W3 + Δ3) - W1 * W2 * W3) =
      (s1 + δ1) * (s2 + δ2) * (s3 + δ3) - s1 * s2 * s3 := by
  dsimp only
  have heq : (s1 • (1 : Rect d d) + δ1 • 1) * (s2 • 1 + δ2 • 1) * (s3 • 1 + δ3 • 1) -
      (s1 • 1) * (s2 • 1) * (s3 • 1) =
      ((s1 + δ1) * (s2 + δ2) * (s3 + δ3) - s1 * s2 * s3) • (1 : Rect d d) := by
    simp only [← add_smul, Matrix.mul_smul, mul_one, smul_smul, ← sub_smul]
    congr 1; ring
  rw [heq, opNormRect_smul_eq, opNormRect_one hd, mul_one, abs_of_nonneg]
  have h1 : s1 * s2 ≤ (s1 + δ1) * (s2 + δ2) := by nlinarith
  have h2 : s1 * s2 * s3 ≤ (s1 + δ1) * (s2 + δ2) * s3 := mul_le_mul_of_nonneg_right h1 hs3
  have h3 : (s1 + δ1) * (s2 + δ2) * s3 ≤ (s1 + δ1) * (s2 + δ2) * (s3 + δ3) :=
    mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  linarith

/-- **Largest Universally Safe Equal Per-Leg Perturbation Budget (`balanced_three_leg_budget_optimal`):**
For parent gain `g ≥ 0`, balanced legs `s = g^{1/3}`, and target parent change budget `B ≥ 0`,
`δ* = (g + B)^{1/3} - g^{1/3}` is the exact largest safe common perturbation:
`∀ δ ≥ 0, (s + δ)³ - s³ ≤ B ↔ δ ≤ δ*`. -/
theorem balanced_three_leg_budget_optimal {g B : ℝ} (hg : 0 ≤ g) (hB : 0 ≤ B) :
    let s := g ^ ((1 : ℝ) / 3)
    let δStar := (g + B) ^ ((1 : ℝ) / 3) - g ^ ((1 : ℝ) / 3)
    0 ≤ δStar ∧ (s + δStar) ^ 3 - s ^ 3 = B ∧
    (∀ δ : ℝ, 0 ≤ δ → ((s + δ) ^ 3 - s ^ 3 ≤ B ↔ δ ≤ δStar)) := by
  dsimp only
  set s := g ^ ((1 : ℝ) / 3)
  set t := (g + B) ^ ((1 : ℝ) / 3)
  have hs_nn : 0 ≤ s := Real.rpow_nonneg hg _
  have ht_nn : 0 ≤ t := Real.rpow_nonneg (by linarith) _
  have hs3 : s ^ 3 = g := by
    dsimp only [s]; rw [← Real.rpow_natCast, ← Real.rpow_mul hg]; norm_num
  have ht3 : t ^ 3 = g + B := by
    dsimp only [t]; rw [← Real.rpow_natCast, ← Real.rpow_mul (by linarith : 0 ≤ g + B)]; norm_num
  have hmono_cube : ∀ a b : ℝ, 0 ≤ a → 0 ≤ b → (a ^ 3 ≤ b ^ 3 ↔ a ≤ b) := by
    intro a b ha hb
    have hdiff : b ^ 3 - a ^ 3 = (b - a) * (b ^ 2 + b * a + a ^ 2) := by ring
    constructor
    · intro h
      by_contra hlt; push Not at hlt
      have hpos : 0 < a ^ 2 + a * b + b ^ 2 := by nlinarith
      nlinarith
    · intro h
      have hnn : 0 ≤ b ^ 2 + b * a + a ^ 2 := by positivity
      nlinarith
  have hst : s ≤ t := (hmono_cube s t hs_nn ht_nn).mp (by linarith)
  refine ⟨by linarith, by rw [show s + (t - s) = t by ring, ht3, hs3]; ring, fun δ hδ => ?_⟩
  have hiff := hmono_cube (s + δ) t (by linarith) ht_nn
  rw [ht3] at hiff
  constructor <;> intro h
  · have := hiff.mp (by linarith); linarith
  · have := hiff.mpr (by linarith); linarith

/-- **Stacked Expansion (`d → m d`) and Contraction (`m d → d`) RMS-to-RMS Bounds
(`stacked_expansion_rms_bound` & `stacked_contraction_rms_bound`):** -/
theorem stacked_expansion_rms_bound {m d : ℕ} (hm : 0 < m) (hd : 0 < d)
    (Δ : Fin m → Rect d d) {B : ℝ} (hB : 0 ≤ B) (hΔ : ∀ k, opNormRect (Δ k) ≤ B) (x : Vec d) :
    Real.sqrt ((∑ k : Fin m, ‖(Δ k).toEuclideanLin x‖ ^ 2) / ((m * d : ℕ) : ℝ)) ≤
      B * (‖x‖ / Real.sqrt (d : ℝ)) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hsum : ∑ k : Fin m, ‖(Δ k).toEuclideanLin x‖ ^ 2 ≤ (m : ℝ) * (B * ‖x‖) ^ 2 := by
    calc ∑ k : Fin m, ‖(Δ k).toEuclideanLin x‖ ^ 2
        ≤ ∑ _k : Fin m, (B * ‖x‖) ^ 2 := by
          refine Finset.sum_le_sum (fun k _ => ?_)
          have hk := (opNormRect_le_iff hB).mp (hΔ k) x
          exact pow_le_pow_left₀ (norm_nonneg _) hk 2
      _ = (m : ℝ) * (B * ‖x‖) ^ 2 := by simp
  have hdiv : (∑ k : Fin m, ‖(Δ k).toEuclideanLin x‖ ^ 2) / ((m * d : ℕ) : ℝ) ≤
      (B * (‖x‖ / Real.sqrt (d : ℝ))) ^ 2 := by
    push_cast
    rw [mul_pow, div_pow, Real.sq_sqrt (le_of_lt hd_pos)]
    have h1 : (∑ k : Fin m, ‖(Δ k).toEuclideanLin x‖ ^ 2) / ((m : ℝ) * (d : ℝ)) ≤
        ((m : ℝ) * (B * ‖x‖) ^ 2) / ((m : ℝ) * (d : ℝ)) :=
      div_le_div_of_nonneg_right hsum (by positivity)
    have h2 : ((m : ℝ) * (B * ‖x‖) ^ 2) / ((m : ℝ) * (d : ℝ)) = B ^ 2 * (‖x‖ ^ 2 / (d : ℝ)) := by
      field_simp [ne_of_gt hm_pos, ne_of_gt hd_pos]
    linarith
  calc Real.sqrt ((∑ k : Fin m, ‖(Δ k).toEuclideanLin x‖ ^ 2) / ((m * d : ℕ) : ℝ))
      ≤ Real.sqrt ((B * (‖x‖ / Real.sqrt (d : ℝ))) ^ 2) := Real.sqrt_le_sqrt hdiv
    _ = B * (‖x‖ / Real.sqrt (d : ℝ)) :=
        Real.sqrt_sq (mul_nonneg hB (div_nonneg (norm_nonneg x) (Real.sqrt_nonneg _)))

theorem stacked_contraction_rms_bound {m d : ℕ} (hm : 0 < m) (hd : 0 < d)
    (Δ : Fin m → Rect d d) {B : ℝ} (hB : 0 ≤ B) (hΔ : ∀ k, opNormRect (Δ k) ≤ B)
    (x : Fin m → Vec d) :
    ‖∑ k : Fin m, (Δ k).toEuclideanLin (x k)‖ / Real.sqrt (d : ℝ) ≤
      ((m : ℝ) * B) * Real.sqrt ((∑ k : Fin m, ‖x k‖ ^ 2) / ((m * d : ℕ) : ℝ)) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hcs : (∑ k : Fin m, ‖x k‖) ^ 2 ≤ (m : ℝ) * ∑ k : Fin m, ‖x k‖ ^ 2 := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin m)) (fun _ => (1 : ℝ)) (fun k => ‖x k‖)
    simpa using h
  have hsum_x : ∑ k : Fin m, ‖x k‖ ≤ Real.sqrt (m : ℝ) * Real.sqrt (∑ k : Fin m, ‖x k‖ ^ 2) := by
    calc ∑ k : Fin m, ‖x k‖
        = Real.sqrt ((∑ k : Fin m, ‖x k‖) ^ 2) :=
          (Real.sqrt_sq (Finset.sum_nonneg (fun k _ => norm_nonneg _))).symm
      _ ≤ Real.sqrt ((m : ℝ) * ∑ k : Fin m, ‖x k‖ ^ 2) := Real.sqrt_le_sqrt hcs
      _ = Real.sqrt (m : ℝ) * Real.sqrt (∑ k : Fin m, ‖x k‖ ^ 2) := Real.sqrt_mul (le_of_lt hm_pos) _
  have htri : ‖∑ k : Fin m, (Δ k).toEuclideanLin (x k)‖ ≤ B * ∑ k : Fin m, ‖x k‖ := by
    calc ‖∑ k : Fin m, (Δ k).toEuclideanLin (x k)‖
        ≤ ∑ k : Fin m, ‖(Δ k).toEuclideanLin (x k)‖ := norm_sum_le _ _
      _ ≤ ∑ k : Fin m, B * ‖x k‖ := Finset.sum_le_sum (fun k _ => (opNormRect_le_iff hB).mp (hΔ k) (x k))
      _ = B * ∑ k : Fin m, ‖x k‖ := (Finset.mul_sum _ _ _).symm
  have h1 : ‖∑ k : Fin m, (Δ k).toEuclideanLin (x k)‖ ≤
      B * (Real.sqrt (m : ℝ) * Real.sqrt (∑ k : Fin m, ‖x k‖ ^ 2)) :=
    htri.trans (mul_le_mul_of_nonneg_left hsum_x hB)
  have hsqrt_rhs : Real.sqrt ((∑ k : Fin m, ‖x k‖ ^ 2) / ((m * d : ℕ) : ℝ)) =
      Real.sqrt (∑ k : Fin m, ‖x k‖ ^ 2) / (Real.sqrt (m : ℝ) * Real.sqrt (d : ℝ)) := by
    push_cast
    rw [Real.sqrt_div (Finset.sum_nonneg (fun _ _ => sq_nonneg _)), Real.sqrt_mul (le_of_lt hm_pos)]
  rw [hsqrt_rhs]
  have hsq_m : Real.sqrt (m : ℝ) * Real.sqrt (m : ℝ) = (m : ℝ) := Real.mul_self_sqrt (le_of_lt hm_pos)
  have hsm_pos : 0 < Real.sqrt (m : ℝ) := Real.sqrt_pos.mpr hm_pos
  have hsd_pos : 0 < Real.sqrt (d : ℝ) := Real.sqrt_pos.mpr hd_pos
  have hrew : ((m : ℝ) * B) * (Real.sqrt (∑ k : Fin m, ‖x k‖ ^ 2) / (Real.sqrt (m : ℝ) * Real.sqrt (d : ℝ))) =
      B * (Real.sqrt (m : ℝ) * Real.sqrt (∑ k : Fin m, ‖x k‖ ^ 2)) / Real.sqrt (d : ℝ) := by
    have hsm_ne := ne_of_gt hsm_pos
    have hsd_ne := ne_of_gt hsd_pos
    calc ((m : ℝ) * B) * (Real.sqrt (∑ k : Fin m, ‖x k‖ ^ 2) / (Real.sqrt (m : ℝ) * Real.sqrt (d : ℝ)))
        = (Real.sqrt (m : ℝ) * Real.sqrt (m : ℝ) * B) *
            (Real.sqrt (∑ k : Fin m, ‖x k‖ ^ 2) / (Real.sqrt (m : ℝ) * Real.sqrt (d : ℝ))) := by rw [hsq_m]
      _ = B * (Real.sqrt (m : ℝ) * Real.sqrt (∑ k : Fin m, ‖x k‖ ^ 2)) / Real.sqrt (d : ℝ) := by
          field_simp [hsm_ne, hsd_ne]
  rw [hrew]
  exact div_le_div_of_nonneg_right h1 (le_of_lt hsd_pos)

/-- **Scalar Sign Overshoot Characterization (`scalar_sign_overshoot_iff`):**
For `f(w) = (L / 2) w²` (`L > 0`) and fixed sign step `a > 0`, taking a sign step strictly
increases loss iff `0 < |w| < a / 2`! -/
theorem scalar_sign_overshoot_iff {L a w : ℝ} (hL : 0 < L) (ha : 0 < a) :
    let sgn : ℝ := if 0 < w then 1 else if w < 0 then -1 else 0
    (L / 2) * (w - a * sgn) ^ 2 > (L / 2) * w ^ 2 ↔ 0 < |w| ∧ |w| < a / 2 := by
  dsimp only
  have hLa : 0 < (L / 2) * a := by positivity
  rcases lt_trichotomy w 0 with hlt | rfl | hgt
  · have hnot : ¬ (0 < w) := by linarith
    simp only [hnot, hlt, ↓reduceIte, abs_of_neg hlt]
    have hdiff : (L / 2) * (w - a * -1) ^ 2 - (L / 2) * w ^ 2 = (L / 2) * a * (a + 2 * w) := by ring
    constructor
    · intro h; refine ⟨by linarith, by nlinarith⟩
    · intro ⟨_, h2⟩; nlinarith
  · simp
  · simp only [hgt, ↓reduceIte, abs_of_pos hgt, true_and]
    have hdiff : (L / 2) * (w - a * 1) ^ 2 - (L / 2) * w ^ 2 = (L / 2) * a * (a - 2 * w) := by ring
    constructor
    · intro h; nlinarith
    · intro h2; nlinarith

/-- Capped soft-sign direction `J_f(e) = e / max(|e|, f)`. -/
noncomputable def softSign (f e : ℝ) : ℝ := e / max |e| f

/-- **Capped Soft-Sign Is the Exact Unique Regularized `ℓ_∞`-Ball Minimizer
(`scalar_softSign_regularized_optimal`):**
For `f > 0`, `u* = -softSign f e` satisfies `|u*| ≤ 1` and uniquely minimizes
`e u + (f / 2) u²` over `|u| ≤ 1`! -/
theorem scalar_softSign_regularized_optimal {f : ℝ} (hf : 0 < f) (e : ℝ) :
    |-softSign f e| ≤ 1 ∧
    (∀ u : ℝ, |u| ≤ 1 →
      e * (-softSign f e) + (f / 2) * (-softSign f e) ^ 2 ≤ e * u + (f / 2) * u ^ 2) ∧
    (∀ u : ℝ, |u| ≤ 1 →
      e * u + (f / 2) * u ^ 2 = e * (-softSign f e) + (f / 2) * (-softSign f e) ^ 2 →
      u = -softSign f e) := by
  have hm_pos : 0 < max |e| f := lt_of_lt_of_le hf (le_max_right _ _)
  have hfeas : |-softSign f e| ≤ 1 := by
    unfold softSign
    rw [abs_neg, abs_div, abs_of_pos hm_pos, div_le_one hm_pos]
    exact le_max_left _ _
  refine ⟨hfeas, ?_, ?_⟩
  · intro u hu
    unfold softSign
    by_cases hle : |e| ≤ f
    · rw [max_eq_right hle]
      have hid : (e * u + (f / 2) * u ^ 2) - (e * -(e / f) + (f / 2) * (-(e / f)) ^ 2) =
          (f / 2) * (u + e / f) ^ 2 := by
        field_simp [ne_of_gt hf]; ring
      have hnn : 0 ≤ (f / 2) * (u + e / f) ^ 2 := mul_nonneg (by linarith) (sq_nonneg _)
      linarith
    · push Not at hle
      rw [max_eq_left (le_of_lt hle)]
      have he_ne : e ≠ 0 := fun h => by rw [h, abs_zero] at hle; linarith
      have hu_ab := abs_le.mp hu
      rcases lt_or_gt_of_ne he_ne with hneg | hpos
      · rw [abs_of_neg hneg]
        have h1 : -(e / -e) = 1 := by field_simp [he_ne]
        rw [h1]
        have hid : (e * u + (f / 2) * u ^ 2) - (e * 1 + (f / 2) * 1 ^ 2) =
            (1 - u) * (-e - (f / 2) * (1 + u)) := by ring
        have hfac1 : 0 ≤ 1 - u := by linarith [hu_ab.2]
        have hfac2 : 0 ≤ -e - (f / 2) * (1 + u) := by
          have : f < -e := by rwa [abs_of_neg hneg] at hle
          nlinarith [hu_ab.1, hu_ab.2]
        nlinarith
      · rw [abs_of_pos hpos]
        have h1 : -(e / e) = -1 := by field_simp [he_ne]
        rw [h1]
        have hid : (e * u + (f / 2) * u ^ 2) - (e * -1 + (f / 2) * (-1) ^ 2) =
            (1 + u) * (e - (f / 2) * (1 - u)) := by ring
        have hfac1 : 0 ≤ 1 + u := by linarith [hu_ab.1]
        have hfac2 : 0 ≤ e - (f / 2) * (1 - u) := by
          have : f < e := by rwa [abs_of_pos hpos] at hle
          nlinarith [hu_ab.1, hu_ab.2]
        nlinarith
  · intro u hu heq
    unfold softSign at heq ⊢
    by_cases hle : |e| ≤ f
    · rw [max_eq_right hle] at heq ⊢
      have hid : (e * u + (f / 2) * u ^ 2) - (e * -(e / f) + (f / 2) * (-(e / f)) ^ 2) =
          (f / 2) * (u + e / f) ^ 2 := by
        field_simp [ne_of_gt hf]; ring
      have h0 : (f / 2) * (u + e / f) ^ 2 = 0 := by linarith
      have hsq : (u + e / f) ^ 2 = 0 := (mul_eq_zero.mp h0).resolve_left (by linarith)
      linarith [sq_eq_zero_iff.mp hsq]
    · push Not at hle
      rw [max_eq_left (le_of_lt hle)] at heq ⊢
      have he_ne : e ≠ 0 := fun h => by rw [h, abs_zero] at hle; linarith
      have hu_ab := abs_le.mp hu
      rcases lt_or_gt_of_ne he_ne with hneg | hpos
      · rw [abs_of_neg hneg] at heq ⊢
        have h1 : -(e / -e) = 1 := by field_simp [he_ne]
        rw [h1] at heq ⊢
        have hid : (e * u + (f / 2) * u ^ 2) - (e * 1 + (f / 2) * 1 ^ 2) =
            (1 - u) * (-e - (f / 2) * (1 + u)) := by ring
        have hpos_fac : 0 < -e - (f / 2) * (1 + u) := by
          have : f < -e := by rwa [abs_of_neg hneg] at hle
          nlinarith [hu_ab.1, hu_ab.2]
        have h0 : (1 - u) * (-e - (f / 2) * (1 + u)) = 0 := by linarith
        linarith [(mul_eq_zero.mp h0).resolve_right (ne_of_gt hpos_fac)]
      · rw [abs_of_pos hpos] at heq ⊢
        have h1 : -(e / e) = -1 := by field_simp [he_ne]
        rw [h1] at heq ⊢
        have hid : (e * u + (f / 2) * u ^ 2) - (e * -1 + (f / 2) * (-1) ^ 2) =
            (1 + u) * (e - (f / 2) * (1 - u)) := by ring
        have hpos_fac : 0 < e - (f / 2) * (1 - u) := by
          have : f < e := by rwa [abs_of_pos hpos] at hle
          nlinarith [hu_ab.1, hu_ab.2]
        have h0 : (1 + u) * (e - (f / 2) * (1 - u)) = 0 := by linarith
        linarith [(mul_eq_zero.mp h0).resolve_right (ne_of_gt hpos_fac)]

/-- **Local Contraction Interval of Capped Soft-Sign (`scalar_softSign_local_contraction`):** -/
theorem scalar_softSign_local_contraction {f a L w : ℝ} (hf : 0 < f) (hunsat : |L * w| ≤ f) :
    w - a * softSign f (L * w) = (1 - a * L / f) * w ∧
    (|1 - a * L / f| < 1 ↔ 0 < a * L / f ∧ a * L / f < 2) := by
  constructor
  · unfold softSign
    rw [max_eq_right hunsat]
    field_simp [ne_of_gt hf]
  · rw [abs_lt]; constructor <;> intro h <;> constructor <;> linarith

/-- **Projected Temperature Multiplicative Step Ratio (`temperature_projected_ratio`):**
Projecting `ℓ' = max lo (min hi (ℓ - η b u))` (`|u| ≤ 1`, `ℓ ∈ [lo, hi]`) keeps `ℓ' ∈ [lo, hi]`
and bounds the multiplicative step `exp(-η b) ≤ exp(ℓ') / exp(ℓ) ≤ exp(η b)`. -/
theorem temperature_projected_ratio {lo hi ℓ η b u : ℝ}
    (hlo : lo ≤ ℓ) (hhi : ℓ ≤ hi) (hη : 0 ≤ η) (hb : 0 ≤ b) (hu : |u| ≤ 1) :
    let ℓ' := max lo (min hi (ℓ - η * b * u))
    (lo ≤ ℓ' ∧ ℓ' ≤ hi) ∧
    Real.exp (-(η * b)) ≤ Real.exp ℓ' / Real.exp ℓ ∧
    Real.exp ℓ' / Real.exp ℓ ≤ Real.exp (η * b) := by
  dsimp only
  set ℓ' := max lo (min hi (ℓ - η * b * u))
  have hstep : |ℓ - η * b * u - ℓ| ≤ η * b := by
    have h1 : ℓ - η * b * u - ℓ = -(η * b * u) := by ring
    rw [h1, abs_neg, abs_mul, abs_of_nonneg (mul_nonneg hη hb)]
    calc η * b * |u| ≤ η * b * 1 := mul_le_mul_of_nonneg_left hu (mul_nonneg hη hb)
      _ = η * b := mul_one _
  have hab := abs_le.mp hstep
  have hdiff : -(η * b) ≤ ℓ' - ℓ ∧ ℓ' - ℓ ≤ η * b := by
    constructor
    · have h1 : ℓ - η * b ≤ min hi (ℓ - η * b * u) := le_min (by linarith [mul_nonneg hη hb]) (by linarith)
      have h2 : min hi (ℓ - η * b * u) ≤ ℓ' := le_max_right _ _
      linarith
    · have h1 : ℓ' ≤ max lo (ℓ + η * b) :=
        max_le_max_left lo ((min_le_right _ _).trans (by linarith))
      have h2 : max lo (ℓ + η * b) = ℓ + η * b := max_eq_right (by linarith [mul_nonneg hη hb])
      linarith
  refine ⟨⟨le_max_left _ _, max_le (hlo.trans hhi) (min_le_left _ _)⟩, ?_, ?_⟩
  · rw [← Real.exp_sub]; exact Real.exp_le_exp.mpr hdiff.1
  · rw [← Real.exp_sub]; exact Real.exp_le_exp.mpr hdiff.2

/-- Instantaneous RMS-trust scaling factor `rmsTrust f r = min 1 (r / f)` (used strictly on
positive floors `f > 0`; a zero sentinel disabling gating is represented by an explicit branch). -/
noncomputable def rmsTrust (f r : ℝ) : ℝ := min 1 (r / f)

theorem rmsTrust_zero (f : ℝ) : rmsTrust f 0 = 0 := by
  unfold rmsTrust; rw [zero_div]; exact min_eq_right zero_le_one

theorem rmsTrust_upper {f r : ℝ} (hf : 0 < f) (hr : 0 ≤ r) :
    0 ≤ rmsTrust f r ∧ rmsTrust f r ≤ 1 :=
  ⟨le_min zero_le_one (div_nonneg hr (le_of_lt hf)), min_le_left _ _⟩

/-- **Frobenius-Floor vs Per-Entry RMS-Floor & RMS-to-RMS Budget Reconciliation
(`rms_floor_frob_reconcile`):**
For any `m, n > 0` and per-entry RMS floor `f_g > 0`:
1. The Frobenius trust factor `rmsTrust (√(m n) f_g) ‖G‖_F` equals the per-entry RMS trust factor
   `rmsTrust f_g (‖G‖_F / √(m n))`.
2. Rescaling a spectrally unit direction `U` by `√(m / n)` gives exact `rmsOpNorm (√(m / n) • U) = opNormRect U`,
   reconciling spectral budgets `c_g = b_g √(m_g / n_g)` with RMS-to-RMS budgets `b_g`! -/
theorem rms_floor_frob_reconcile {m n : ℕ} (hm : 0 < m) (hn : 0 < n) {f_g : ℝ} (hf : 0 < f_g)
    (G U : Rect m n) :
    rmsTrust (Real.sqrt ((m : ℝ) * (n : ℝ)) * f_g) (Real.sqrt (frobSqRect G)) =
      rmsTrust f_g (Real.sqrt (frobSqRect G / ((m : ℝ) * (n : ℝ)))) ∧
    rmsOpNorm (Real.sqrt ((m : ℝ) / (n : ℝ)) • U) = opNormRect U := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hmn_pos : (0 : ℝ) < (m : ℝ) * (n : ℝ) := mul_pos hm_pos hn_pos
  have hsq_mn : 0 < Real.sqrt ((m : ℝ) * (n : ℝ)) := Real.sqrt_pos.mpr hmn_pos
  constructor
  · unfold rmsTrust
    congr 1
    rw [Real.sqrt_div (frobSqRect_nonneg G)]
    field_simp [ne_of_gt hsq_mn, ne_of_gt hf]
  · unfold rmsOpNorm
    rw [opNormRect_smul_eq, abs_of_nonneg (Real.sqrt_nonneg _), ← mul_assoc,
        ← Real.sqrt_mul (div_nonneg (le_of_lt hn_pos) (le_of_lt hm_pos))]
    have h1 : (n : ℝ) / (m : ℝ) * ((m : ℝ) / (n : ℝ)) = 1 := by
      field_simp [ne_of_gt hm_pos, ne_of_gt hn_pos]
    rw [h1, Real.sqrt_one, one_mul]

/-- **Momentum Can Point Strictly Uphill (`momentum_ascent_witness`):**
Explicit witness (`β = 0.9`, `M_prev = -1`, `G = +1`) where BOTH ordinary momentum (`M = -0.8`)
and Nesterov effective gradient (`E = -0.62`) have strictly negative inner product with `G`! -/
theorem momentum_ascent_witness :
    let β : ℝ := 9 / 10
    let M_prev : ℝ := -1
    let G : ℝ := 1
    let M : ℝ := β * M_prev + (1 - β) * G
    let E_nesterov : ℝ := β * M + (1 - β) * G
    M = -(4 / 5) ∧ E_nesterov = -(31 / 50) ∧ G * M < 0 ∧ G * E_nesterov < 0 := by
  norm_num

/-- **Current-Gradient Restart Always Satisfies the Alignment Guard (`guarded_restart_feasible`):**
In exact arithmetic, restarting to `E = G` with `X_T = rectNSCubicIter T (rectFrobNormalize G)`
satisfies `h_g(G) * ⟨G, X_T⟩ ≥ γ * h_g(G) * ‖G‖_F` for EVERY `0 < γ ≤ 1` and EVERY `T ≥ 0`! -/
theorem guarded_restart_feasible {m n : ℕ} (G : Rect m n) (T : ℕ) {F_g γ : ℝ}
    (hF : 0 < F_g) (hγ : γ ≤ 1) :
    let h := rmsTrust F_g (Real.sqrt (frobSqRect G))
    γ * h * Real.sqrt (frobSqRect G) ≤
      h * frobInner G (rectNSCubicIter T (rectFrobNormalize G)) := by
  dsimp only
  have hh := (rmsTrust_upper hF (Real.sqrt_nonneg (frobSqRect G))).1
  have hal := rectNS_alignment_lower G T
  have h1 : γ * Real.sqrt (frobSqRect G) ≤ Real.sqrt (frobSqRect G) := by
    have := mul_le_mul_of_nonneg_right hγ (Real.sqrt_nonneg (frobSqRect G))
    rwa [one_mul] at this
  calc γ * rmsTrust F_g (Real.sqrt (frobSqRect G)) * Real.sqrt (frobSqRect G)
      = rmsTrust F_g (Real.sqrt (frobSqRect G)) * (γ * Real.sqrt (frobSqRect G)) := by ring
    _ ≤ rmsTrust F_g (Real.sqrt (frobSqRect G)) * Real.sqrt (frobSqRect G) :=
        mul_le_mul_of_nonneg_left h1 hh
    _ ≤ rmsTrust F_g (Real.sqrt (frobSqRect G)) * frobInner G (rectNSCubicIter T (rectFrobNormalize G)) :=
        mul_le_mul_of_nonneg_left hal hh

/-- **Guarded Product-Norm Alignment & Step-Radius Lemma (`guarded_product_alignment`):**
Across `G_cnt > 0` parameter groups with `c_g > 0`, `F_g > 0`, `C ≤ c_g F_g`, `h_g(G_g) = min(1, ‖G_g‖_F / F_g)`,
nonnegative bounded effective multipliers `0 ≤ h_eff_g ≤ h_g(G_g)`, and `H = max_g h_g(G_g)`:
1. Every group's step multiplier satisfies `0 ≤ h_eff_g` AND `|h_eff_g| ≤ H` (ruling out negative
   oversized multipliers!).
2. The aggregate guarded alignment satisfies `γ C H² ≤ ∑_g c_g h_eff_g ⟨G_g, U_g⟩`! -/
theorem guarded_product_alignment {G_cnt : ℕ} (hG : 0 < G_cnt)
    (c F gNorm hEff align : Fin G_cnt → ℝ) {γ C : ℝ}
    (hγ : 0 ≤ γ) (hc : ∀ g, 0 < c g) (hF : ∀ g, 0 < F g)
    (hgN : ∀ g, 0 ≤ gNorm g) (hC : ∀ g, C ≤ c g * F g)
    (hEff_nn : ∀ g, 0 ≤ hEff g)
    (hEff_le : ∀ g, hEff g ≤ rmsTrust (F g) (gNorm g))
    (hguard : ∀ g, γ * rmsTrust (F g) (gNorm g) * gNorm g ≤ hEff g * align g) :
    let hG_fn : Fin G_cnt → ℝ := fun g => rmsTrust (F g) (gNorm g)
    let H : ℝ := Finset.univ.sup' ⟨⟨0, hG⟩, Finset.mem_univ _⟩ hG_fn
    (∀ g, 0 ≤ hEff g ∧ |hEff g| ≤ H) ∧
    γ * C * H ^ 2 ≤ ∑ g : Fin G_cnt, c g * (hEff g * align g) := by
  dsimp only
  set hG_fn : Fin G_cnt → ℝ := fun g => rmsTrust (F g) (gNorm g)
  set H : ℝ := Finset.univ.sup' ⟨⟨0, hG⟩, Finset.mem_univ _⟩ hG_fn
  constructor
  · intro g
    refine ⟨hEff_nn g, ?_⟩
    rw [abs_of_nonneg (hEff_nn g)]
    exact (hEff_le g).trans (Finset.le_sup' (f := hG_fn) (Finset.mem_univ g))
  · obtain ⟨gStar, _, hgStar⟩ := Finset.exists_mem_eq_sup' ⟨⟨0, hG⟩, Finset.mem_univ _⟩ hG_fn
    have hterm_nn : ∀ g : Fin G_cnt, 0 ≤ c g * (hEff g * align g) := by
      intro g
      have h1 : 0 ≤ γ * hG_fn g * gNorm g :=
        mul_nonneg (mul_nonneg hγ (rmsTrust_upper (hF g) (hgN g)).1) (hgN g)
      exact mul_nonneg (le_of_lt (hc g)) (h1.trans (hguard g))
    have hsingle : c gStar * (hEff gStar * align gStar) ≤
        ∑ g : Fin G_cnt, c g * (hEff g * align g) :=
      Finset.single_le_sum (f := fun g => c g * (hEff g * align g))
        (fun g _ => hterm_nn g) (Finset.mem_univ gStar)
    have hFmul : F gStar * hG_fn gStar ≤ gNorm gStar := by
      have hle : hG_fn gStar ≤ gNorm gStar / F gStar := min_le_right _ _
      have := mul_le_mul_of_nonneg_left hle (le_of_lt (hF gStar))
      rwa [mul_div_cancel₀ _ (ne_of_gt (hF gStar))] at this
    have hH_eq : H = hG_fn gStar := hgStar
    have hstar : γ * C * H ^ 2 ≤ c gStar * (hEff gStar * align gStar) := by
      rw [hH_eq]
      have h1 : γ * (c gStar * F gStar) * hG_fn gStar ^ 2 ≤
          c gStar * (γ * hG_fn gStar * gNorm gStar) := by
        have hstep : (γ * c gStar * hG_fn gStar) * (F gStar * hG_fn gStar) ≤
            (γ * c gStar * hG_fn gStar) * gNorm gStar :=
          mul_le_mul_of_nonneg_left hFmul
            (mul_nonneg (mul_nonneg hγ (le_of_lt (hc gStar))) (rmsTrust_upper (hF gStar) (hgN gStar)).1)
        linarith
      have h2 : c gStar * (γ * hG_fn gStar * gNorm gStar) ≤ c gStar * (hEff gStar * align gStar) :=
        mul_le_mul_of_nonneg_left (hguard gStar) (le_of_lt (hc gStar))
      have h3 : γ * C * hG_fn gStar ^ 2 ≤ γ * (c gStar * F gStar) * hG_fn gStar ^ 2 :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hC gStar) hγ) (sq_nonneg _)
      exact h3.trans (h1.trans h2)
    exact hstar.trans hsingle

/-- **General Product-Norm Smooth Descent Model (`product_smooth_descent`,
`product_smooth_step_optimal`, `product_descent_interval_iff`, `product_descent_quadratic_attains`):** -/
theorem product_smooth_descent {F_cur F_next A R L_P η : ℝ}
    (hsmooth : F_next - F_cur ≤ -η * A + (L_P / 2) * (η * R) ^ 2) :
    F_next - F_cur ≤ -η * A + (L_P / 2) * η ^ 2 * R ^ 2 := by
  linarith [show (L_P / 2) * (η * R) ^ 2 = (L_P / 2) * η ^ 2 * R ^ 2 by ring]

theorem product_smooth_step_optimal {A R L_P : ℝ} (hR : 0 < R) (hL : 0 < L_P) :
    let ηStar := A / (L_P * R ^ 2)
    (-ηStar * A + (L_P / 2) * ηStar ^ 2 * R ^ 2 = -(A ^ 2 / (2 * L_P * R ^ 2))) ∧
    (∀ η : ℝ, -(A ^ 2 / (2 * L_P * R ^ 2)) ≤ -η * A + (L_P / 2) * η ^ 2 * R ^ 2) ∧
    (∀ η : ℝ, -η * A + (L_P / 2) * η ^ 2 * R ^ 2 = -(A ^ 2 / (2 * L_P * R ^ 2)) → η = ηStar) := by
  dsimp only
  set ηStar := A / (L_P * R ^ 2)
  have hden : 0 < L_P * R ^ 2 := mul_pos hL (sq_pos_of_pos hR)
  have hcomp : ∀ η : ℝ,
      (-η * A + (L_P / 2) * η ^ 2 * R ^ 2) - (-(A ^ 2 / (2 * L_P * R ^ 2))) =
      ((L_P * R ^ 2) / 2) * (η - ηStar) ^ 2 := by
    intro η
    dsimp only [ηStar]
    field_simp [ne_of_gt hL, ne_of_gt hR]
    ring
  refine ⟨?_, fun η => ?_, fun η heq => ?_⟩
  · have h := hcomp ηStar; rw [sub_self, zero_pow (by norm_num), mul_zero] at h; linarith
  · have h := hcomp η
    have hnn : 0 ≤ ((L_P * R ^ 2) / 2) * (η - ηStar) ^ 2 := mul_nonneg (by linarith) (sq_nonneg _)
    linarith
  · have h := hcomp η
    have h0 : ((L_P * R ^ 2) / 2) * (η - ηStar) ^ 2 = 0 := by linarith
    have hsq0 : (η - ηStar) ^ 2 = 0 := (mul_eq_zero.mp h0).resolve_left (by linarith)
    linarith [sq_eq_zero_iff.mp hsq0]

theorem product_descent_interval_iff {A R L_P η : ℝ} (hA : 0 < A) (hR : 0 < R) (hL : 0 < L_P) :
    -η * A + (L_P / 2) * η ^ 2 * R ^ 2 < 0 ↔ 0 < η ∧ η < 2 * A / (L_P * R ^ 2) := by
  have hden : 0 < L_P * R ^ 2 := mul_pos hL (sq_pos_of_pos hR)
  have hfac : -η * A + (L_P / 2) * η ^ 2 * R ^ 2 = η * ((L_P * R ^ 2 / 2) * η - A) := by ring
  rw [hfac]
  constructor
  · intro h
    have hη_pos : 0 < η := by
      by_contra hle; push Not at hle
      have : (L_P * R ^ 2 / 2) * η - A < 0 := by nlinarith
      nlinarith
    have h2 : (L_P * R ^ 2 / 2) * η - A < 0 := by nlinarith
    refine ⟨hη_pos, ?_⟩
    rw [lt_div_iff₀ hden]; linarith
  · intro ⟨h1, h2⟩
    rw [lt_div_iff₀ hden] at h2
    have : (L_P * R ^ 2 / 2) * η - A < 0 := by linarith
    nlinarith

theorem product_descent_quadratic_attains {L_P w η : ℝ} :
    let F := fun x : ℝ => (L_P / 2) * x ^ 2
    let g := L_P * w
    F (w - η * (1 : ℝ)) - F w = -η * (g * 1) + (L_P / 2) * η ^ 2 * 1 ^ 2 := by
  dsimp only; ring

/-- **Ideal Dual-Norm `O(T^{-1/2})` Stationarity Bound (`product_stationarity_bound`):** -/
theorem product_stationarity_bound {T : ℕ} (hT : 0 < T) (F gDual : ℕ → ℝ)
    {F_inf L_P : ℝ} (hL : 0 < L_P)
    (hlow : ∀ t, F_inf ≤ F t) (hg_nn : ∀ t, 0 ≤ gDual t)
    (hstep : ∀ t < T, F (t + 1) - F t ≤ -(gDual t ^ 2 / (2 * L_P))) :
    ∃ t < T, gDual t ≤ Real.sqrt (2 * L_P * (F 0 - F_inf) / (T : ℝ)) := by
  have htele : ∑ t ∈ Finset.range T, gDual t ^ 2 / (2 * L_P) ≤ F 0 - F T := by
    have hsum : ∑ t ∈ Finset.range T, (F (t + 1) - F t) = F T - F 0 :=
      Finset.sum_range_sub F T
    have hle : ∑ t ∈ Finset.range T, (F (t + 1) - F t) ≤
        ∑ t ∈ Finset.range T, -(gDual t ^ 2 / (2 * L_P)) :=
      Finset.sum_le_sum (fun t ht => hstep t (Finset.mem_range.mp ht))
    rw [hsum, Finset.sum_neg_distrib] at hle
    linarith
  have hne : (Finset.range T).Nonempty := ⟨0, Finset.mem_range.mpr hT⟩
  obtain ⟨tStar, htStar_mem, htStar⟩ :=
    Finset.exists_min_image (Finset.range T) (fun t => gDual t ^ 2) hne
  have htStar_lt : tStar < T := Finset.mem_range.mp htStar_mem
  have hmin_sum : (T : ℝ) * (gDual tStar ^ 2 / (2 * L_P)) ≤ F 0 - F_inf := by
    have h1 : (T : ℝ) * (gDual tStar ^ 2 / (2 * L_P)) ≤
        ∑ t ∈ Finset.range T, gDual t ^ 2 / (2 * L_P) := by
      calc (T : ℝ) * (gDual tStar ^ 2 / (2 * L_P))
          = ∑ _t ∈ Finset.range T, gDual tStar ^ 2 / (2 * L_P) := by simp
        _ ≤ ∑ t ∈ Finset.range T, gDual t ^ 2 / (2 * L_P) :=
            Finset.sum_le_sum (fun t ht => div_le_div_of_nonneg_right (htStar t ht) (by linarith))
    linarith [hlow T]
  have hsq : gDual tStar ^ 2 ≤ 2 * L_P * (F 0 - F_inf) / (T : ℝ) := by
    rw [le_div_iff₀ (Nat.cast_pos.mpr hT)]
    have := mul_le_mul_of_nonneg_left hmin_sum (show (0 : ℝ) ≤ 2 * L_P by linarith)
    have hlhs : 2 * L_P * ((T : ℝ) * (gDual tStar ^ 2 / (2 * L_P))) = gDual tStar ^ 2 * (T : ℝ) := by
      field_simp [ne_of_gt hL]
    linarith
  refine ⟨tStar, htStar_lt, ?_⟩
  calc gDual tStar = Real.sqrt (gDual tStar ^ 2) := (Real.sqrt_sq (hg_nn tStar)).symm
    _ ≤ Real.sqrt (2 * L_P * (F 0 - F_inf) / (T : ℝ)) := Real.sqrt_le_sqrt hsq

/-- **Abstract Scalar Telescoping Stationarity Lemma (`guarded_trust_stationarity_bound`):**
Given any real sequences `F, H : ℕ → ℝ` (`H t ≥ 0`, `F t ≥ F_inf`) obeying the safeguarded descent
inequality `F(t+1) - F(t) ≤ -η (γ C - L_P η / 2) H(t)²` with `0 < η ≤ γ C / L_P`:
1. Every step achieves `F(t+1) - F(t) ≤ -(η γ C / 2) H(t)²`.
2. Over `T ≥ 1` steps, `∃ t < T, H(t) ≤ √(2 (F(0) - F_inf) / (T η γ C))`.
(Derived end-to-end from actual matrix iterates, product-norm smoothness, and guarded accept/restart
updates in `guarded_atg_optimizer_end_to_end_stationarity` below!) -/
theorem guarded_trust_stationarity_bound {T : ℕ} (hT : 0 < T) (F H : ℕ → ℝ)
    {F_inf η γ C L_P : ℝ}
    (hη : 0 < η) (hγ : 0 < γ) (hC : 0 < C) (hL : 0 < L_P)
    (hη_cap : η ≤ γ * C / L_P)
    (hlow : ∀ t, F_inf ≤ F t) (hH_nn : ∀ t, 0 ≤ H t)
    (hstep : ∀ t < T, F (t + 1) - F t ≤ -η * (γ * C - L_P * η / 2) * H t ^ 2) :
    (∀ t < T, F (t + 1) - F t ≤ -(η * γ * C / 2) * H t ^ 2) ∧
    ∃ t < T, H t ≤ Real.sqrt (2 * (F 0 - F_inf) / ((T : ℝ) * η * γ * C)) := by
  have hhalf : γ * C / 2 ≤ γ * C - L_P * η / 2 := by
    have h1 : L_P * η ≤ γ * C := (le_div_iff₀' hL).mp hη_cap
    linarith
  have hdec : ∀ t < T, F (t + 1) - F t ≤ -(η * γ * C / 2) * H t ^ 2 := by
    intro t ht
    have h1 := hstep t ht
    have h2 : η * (γ * C / 2) * H t ^ 2 ≤ η * (γ * C - L_P * η / 2) * H t ^ 2 :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hhalf (le_of_lt hη)) (sq_nonneg _)
    linarith
  refine ⟨hdec, ?_⟩
  have htele : ∑ t ∈ Finset.range T, (η * γ * C / 2) * H t ^ 2 ≤ F 0 - F T := by
    have hsum : ∑ t ∈ Finset.range T, (F (t + 1) - F t) = F T - F 0 := Finset.sum_range_sub F T
    have hle : ∑ t ∈ Finset.range T, (F (t + 1) - F t) ≤
        ∑ t ∈ Finset.range T, -((η * γ * C / 2) * H t ^ 2) :=
      Finset.sum_le_sum (fun t ht => by have := hdec t (Finset.mem_range.mp ht); linarith)
    rw [hsum, Finset.sum_neg_distrib] at hle
    linarith
  have hne : (Finset.range T).Nonempty := ⟨0, Finset.mem_range.mpr hT⟩
  obtain ⟨tStar, htStar_mem, htStar⟩ :=
    Finset.exists_min_image (Finset.range T) (fun t => H t ^ 2) hne
  have htStar_lt : tStar < T := Finset.mem_range.mp htStar_mem
  have hpos_coeff : 0 < η * γ * C / 2 := by positivity
  have hmin_sum : (T : ℝ) * ((η * γ * C / 2) * H tStar ^ 2) ≤ F 0 - F_inf := by
    have h1 : (T : ℝ) * ((η * γ * C / 2) * H tStar ^ 2) ≤
        ∑ t ∈ Finset.range T, (η * γ * C / 2) * H t ^ 2 := by
      calc (T : ℝ) * ((η * γ * C / 2) * H tStar ^ 2)
          = ∑ _t ∈ Finset.range T, (η * γ * C / 2) * H tStar ^ 2 := by simp
        _ ≤ ∑ t ∈ Finset.range T, (η * γ * C / 2) * H t ^ 2 :=
            Finset.sum_le_sum (fun t ht => mul_le_mul_of_nonneg_left (htStar t ht) (le_of_lt hpos_coeff))
    linarith [hlow T]
  have hden_pos : 0 < (T : ℝ) * η * γ * C := by positivity
  have hsq : H tStar ^ 2 ≤ 2 * (F 0 - F_inf) / ((T : ℝ) * η * γ * C) := by
    rw [le_div_iff₀ hden_pos]
    linarith
  refine ⟨tStar, htStar_lt, ?_⟩
  calc H tStar = Real.sqrt (H tStar ^ 2) := (Real.sqrt_sq (hH_nn tStar)).symm
    _ ≤ Real.sqrt (2 * (F 0 - F_inf) / ((T : ℝ) * η * γ * C)) := Real.sqrt_le_sqrt hsq

/-- Guarded per-group step selector (`atgGuardedGroupStep`): accepts a candidate momentum direction
`(hCand, UCand)` ONLY IF `0 ≤ hCand` (enforcing nonnegativity internally!) AND it passes the exact
alignment guard `γ h_g(G) ‖G‖_F ≤ hCand ⟨G, UCand⟩`; otherwise restarts to exact current-gradient
cubic Newton-Schulz `(h_g(G), rectNSCubicIter T_ns (G / ‖G‖_F))`. -/
noncomputable def atgGuardedGroupStep {m n : ℕ} (T_ns : ℕ) (F_g γ : ℝ)
    (G UCand : Rect m n) (hCand : ℝ) : ℝ × Rect m n :=
  let hG := rmsTrust F_g (Real.sqrt (frobSqRect G))
  if 0 ≤ hCand ∧ γ * hG * Real.sqrt (frobSqRect G) ≤ hCand * frobInner G UCand then
    (hCand, UCand)
  else
    (hG, rectNSCubicIter T_ns (rectFrobNormalize G))

/-- Concrete product-space iterate trajectory of `ChordATGOptim` generated recursively by applying
`atgGuardedGroupStep` to every matrix parameter group `g : Fin G_cnt` at step size `η > 0`. -/
noncomputable def atgProductTrajectory {G_cnt : ℕ} {m n : Fin G_cnt → ℕ}
    (T_ns : ℕ) (c F : Fin G_cnt → ℝ) (η γ : ℝ)
    (grad : (∀ g, Rect (m g) (n g)) → (∀ g, Rect (m g) (n g)))
    (UCand : ℕ → ∀ g, Rect (m g) (n g)) (hCand : ℕ → Fin G_cnt → ℝ)
    (θ₀ : ∀ g, Rect (m g) (n g)) : ℕ → (∀ g, Rect (m g) (n g))
  | 0 => θ₀
  | t + 1 =>
      let θ := atgProductTrajectory T_ns c F η γ grad UCand hCand θ₀ t
      fun g =>
        let step := atgGuardedGroupStep T_ns (F g) γ (grad θ g) (UCand t g) (hCand t g)
        θ g - (η * c g * step.1) • step.2

/-- **Two-Sided Quadratic Smoothness Identifies `grad` as the Genuine Directional Derivative
(`smooth_symmetric_model_grad_is_directional_deriv`):**
Whenever `obj` satisfies the symmetric two-sided `L_P`-smoothness sandwich
`|obj (θ + Δ) - obj θ - ∑_g ⟨grad θ g, Δ g⟩| ≤ (L_P / 2) R²` for `max_g opNormRect(Δ g)/c_g ≤ R`,
every directional slice `s ↦ obj (θ + s • D)` is differentiable at `0` with exact derivative
`∑_g ⟨grad θ g, D g⟩` (ruling out nondifferentiable kinks allowed by a one-sided upper model alone!). -/
theorem smooth_symmetric_model_grad_is_directional_deriv {G_cnt : ℕ} {m n : Fin G_cnt → ℕ}
    (c : Fin G_cnt → ℝ) {L_P : ℝ} (hL : 0 ≤ L_P)
    (obj : (∀ g, Rect (m g) (n g)) → ℝ)
    (grad : (∀ g, Rect (m g) (n g)) → (∀ g, Rect (m g) (n g)))
    (θ D : ∀ g, Rect (m g) (n g)) {R_D : ℝ} (hRD : 0 ≤ R_D)
    (hD : ∀ g, opNormRect (D g) / c g ≤ R_D)
    (hsym : ∀ (Δ : ∀ g, Rect (m g) (n g)) (R : ℝ), 0 ≤ R →
      (∀ g, opNormRect (Δ g) / c g ≤ R) →
      |obj (fun g => θ g + Δ g) - obj θ - ∑ g : Fin G_cnt, frobInner (grad θ g) (Δ g)| ≤
        (L_P / 2) * R ^ 2) :
    HasDerivAt (fun s : ℝ => obj (fun g => θ g + s • D g))
      (∑ g : Fin G_cnt, frobInner (grad θ g) (D g)) 0 := by
  rw [hasDerivAt_iff_tendsto_slope_zero]
  rw [Metric.tendsto_nhds]
  intro ε hε
  set K : ℝ := (L_P / 2) * R_D ^ 2
  have hK : 0 ≤ K := mul_nonneg (by linarith) (sq_nonneg R_D)
  set δ : ℝ := ε / (K + 1)
  have hδ : 0 < δ := div_pos hε (by linarith)
  rw [Filter.eventually_iff_exists_mem]
  refine ⟨{s : ℝ | s ≠ 0 ∧ |s| < δ}, ?_, ?_⟩
  · rw [Metric.mem_nhdsWithin_iff]
    refine ⟨δ, hδ, fun s hs => ?_⟩
    exact ⟨hs.2, by simpa [Metric.mem_ball, Real.dist_eq, sub_zero] using hs.1⟩
  · intro s ⟨hs0, hslt⟩
    simp only [Real.dist_eq, smul_eq_mul, zero_add]
    have hΔ_bd : ∀ g : Fin G_cnt, opNormRect (s • D g) / c g ≤ |s| * R_D := by
      intro g
      rw [opNormRect_smul_eq, mul_div_assoc]
      exact mul_le_mul_of_nonneg_left (hD g) (abs_nonneg s)
    have hsm := hsym (fun g => s • D g) (|s| * R_D) (mul_nonneg (abs_nonneg s) hRD) hΔ_bd
    have hip : ∑ g : Fin G_cnt, frobInner (grad θ g) (s • D g) =
        s * ∑ g : Fin G_cnt, frobInner (grad θ g) (D g) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun g _ => ?_)
      unfold frobInner
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => by simp only [Matrix.smul_apply, smul_eq_mul]; ring)
    have hzero : (fun g : Fin G_cnt => θ g + (0 : ℝ) • D g) = θ := by
      funext g; simp
    rw [hzero]
    rw [hip] at hsm
    have hs_abs_pos : 0 < |s| := abs_pos.mpr hs0
    have hrew : s⁻¹ * (obj (fun g => θ g + s • D g) - obj θ) -
        ∑ g : Fin G_cnt, frobInner (grad θ g) (D g) =
        (obj (fun g => θ g + s • D g) - obj θ -
          s * ∑ g : Fin G_cnt, frobInner (grad θ g) (D g)) / s := by
      field_simp [hs0]
    rw [hrew, abs_div]
    calc |obj (fun g => θ g + s • D g) - obj θ - s * ∑ g : Fin G_cnt, frobInner (grad θ g) (D g)| / |s|
        ≤ ((L_P / 2) * (|s| * R_D) ^ 2) / |s| := div_le_div_of_nonneg_right hsm (le_of_lt hs_abs_pos)
      _ = K * |s| := by dsimp only [K]; field_simp [ne_of_gt hs_abs_pos]
      _ ≤ (K + 1) * |s| := mul_le_mul_of_nonneg_right (by linarith) (abs_nonneg s)
      _ < (K + 1) * δ := mul_lt_mul_of_pos_left hslt (by linarith)
      _ = ε := by dsimp only [δ]; field_simp [show K + 1 ≠ 0 by linarith]

/-- **FLAGSHIP END-TO-END THEOREM — Composed `ChordATGOptim` Descent & Unclipped Gradient
Stationarity (`guarded_atg_optimizer_end_to_end_stationarity`):**
For an arbitrary multi-group matrix objective `obj` obeying the `L_P`-smooth product-norm upper
model `obj(θ - Δ) - obj θ ≤ -⟨grad θ, Δ⟩ + (L_P/2) R²` (where `grad` is the genuine directional
derivative under two-sided smoothness via `smooth_symmetric_model_grad_is_directional_deriv`),
bounded below by `F_inf`, and updated by the concrete guarded accept-or-restart trajectory
`θ := atgProductTrajectory ...` (which internally rejects `hCand < 0` and restarts via
`rectNSCubicIter T_ns`, with ZERO assumed `hstep`!):
1. (**Step-Radius Soundness**) Every group's actual update `Δ_t g = (η c_g h_eff_g) • U_eff_g`
   satisfies `opNormRect (Δ_t g) / c_g ≤ η H_t` where `H_t = max_g rmsTrust (F_g) ‖G_t g‖_F`.
2. (**Derived Safeguarded Descent**) At every step `t`, `obj (θ (t + 1)) - obj (θ t) ≤ -(η γ C / 2) H_t²`
   for `C = min_g (c_g F_g) > 0` and `0 < η ≤ γ C / L_P`.
3. (**Finite-`T` Stationarity**) Over `T > 0` steps, `∃ t* < T` with
   `H_{t*} ≤ √(2 (obj θ₀ - F_inf) / (T η γ C))`.
4. (**Unclipped Frobenius Gradient Bound**) Whenever that bound is `< 1`, EVERY parameter group `g`
   at iterate `t*` satisfies the unclipped Frobenius gradient guarantee:
   `‖grad (θ t*) g‖_F ≤ F_g * √(2 (obj θ₀ - F_inf) / (T η γ C))`! -/
theorem guarded_atg_optimizer_end_to_end_stationarity {G_cnt T T_ns : ℕ}
    (hG : 0 < G_cnt) (hT : 0 < T) {m n : Fin G_cnt → ℕ}
    (c F : Fin G_cnt → ℝ) {η γ L_P F_inf : ℝ}
    (hc : ∀ g, 0 < c g) (hF : ∀ g, 0 < F g)
    (hγ0 : 0 < γ) (hγ1 : γ ≤ 1) (hL : 0 < L_P)
    (obj : (∀ g, Rect (m g) (n g)) → ℝ)
    (grad : (∀ g, Rect (m g) (n g)) → (∀ g, Rect (m g) (n g)))
    (hlow : ∀ θ, F_inf ≤ obj θ)
    (hsmooth : ∀ (θ Δ : ∀ g, Rect (m g) (n g)) (R : ℝ), 0 ≤ R →
      (∀ g, opNormRect (Δ g) / c g ≤ R) →
      obj (fun g => θ g - Δ g) - obj θ ≤ -(∑ g : Fin G_cnt, frobInner (grad θ g) (Δ g)) + (L_P / 2) * R ^ 2)
    (UCand : ℕ → ∀ g, Rect (m g) (n g)) (hCand : ℕ → Fin G_cnt → ℝ)
    (θ₀ : ∀ g, Rect (m g) (n g))
    (hUCand_op : ∀ t g, opNormRect (UCand t g) ≤ 1)
    (hCand_le : ∀ t g,
      hCand t g ≤ rmsTrust (F g) (Real.sqrt (frobSqRect (grad (atgProductTrajectory T_ns c F η γ grad UCand hCand θ₀ t) g))))
    (hη0 : 0 < η)
    (hη_cap : η ≤ γ * (Finset.univ.inf' ⟨⟨0, hG⟩, Finset.mem_univ _⟩ (fun g => c g * F g)) / L_P) :
    let C : ℝ := Finset.univ.inf' ⟨⟨0, hG⟩, Finset.mem_univ _⟩ (fun g => c g * F g)
    let θ := atgProductTrajectory T_ns c F η γ grad UCand hCand θ₀
    let H : ℕ → ℝ := fun t => Finset.univ.sup' ⟨⟨0, hG⟩, Finset.mem_univ _⟩
      (fun g => rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ t) g))))
    0 < C ∧
    (∀ t g, opNormRect ((η * c g * (atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1) •
      (atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).2) / c g ≤ η * H t) ∧
    (∀ t < T, obj (θ (t + 1)) - obj (θ t) ≤ -(η * γ * C / 2) * H t ^ 2) ∧
    ∃ tStar < T,
      H tStar ≤ Real.sqrt (2 * (obj θ₀ - F_inf) / ((T : ℝ) * η * γ * C)) ∧
      (Real.sqrt (2 * (obj θ₀ - F_inf) / ((T : ℝ) * η * γ * C)) < 1 →
        ∀ g : Fin G_cnt,
          Real.sqrt (frobSqRect (grad (θ tStar) g)) ≤
            F g * Real.sqrt (2 * (obj θ₀ - F_inf) / ((T : ℝ) * η * γ * C))) := by
  dsimp only
  set C : ℝ := Finset.univ.inf' ⟨⟨0, hG⟩, Finset.mem_univ _⟩ (fun g => c g * F g)
  set θ := atgProductTrajectory T_ns c F η γ grad UCand hCand θ₀
  set H : ℕ → ℝ := fun t => Finset.univ.sup' ⟨⟨0, hG⟩, Finset.mem_univ _⟩
    (fun g => rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ t) g))))
  have hC_pos : 0 < C := by
    obtain ⟨gMin, _, hgMin⟩ := Finset.exists_mem_eq_inf' ⟨⟨0, hG⟩, Finset.mem_univ _⟩ (fun g => c g * F g)
    have hC_eq : C = c gMin * F gMin := hgMin
    rw [hC_eq]; exact mul_pos (hc gMin) (hF gMin)
  have hC_le : ∀ g : Fin G_cnt, C ≤ c g * F g :=
    fun g => Finset.inf'_le (f := fun g => c g * F g) (Finset.mem_univ g)
  have hH_nn : ∀ t, 0 ≤ H t := fun t =>
    (rmsTrust_upper (hF ⟨0, hG⟩) (Real.sqrt_nonneg _)).1.trans
      (Finset.le_sup' (f := fun g => rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ t) g))))
        (Finset.mem_univ ⟨0, hG⟩))
  have hstep_props : ∀ t g,
      let st := atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)
      0 ≤ st.1 ∧
      st.1 ≤ rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ t) g))) ∧
      opNormRect st.2 ≤ 1 ∧
      γ * rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ t) g))) * Real.sqrt (frobSqRect (grad (θ t) g)) ≤
        st.1 * frobInner (grad (θ t) g) st.2 := by
    intro t g
    dsimp only [atgGuardedGroupStep]
    by_cases hacc : 0 ≤ hCand t g ∧
        γ * rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ t) g))) *
          Real.sqrt (frobSqRect (grad (θ t) g)) ≤ hCand t g * frobInner (grad (θ t) g) (UCand t g)
    · simp only [hacc]
      exact ⟨hacc.1, hCand_le t g, hUCand_op t g, hacc.2⟩
    · simp only [hacc, ↓reduceIte]
      refine ⟨(rmsTrust_upper (hF g) (Real.sqrt_nonneg _)).1, le_rfl,
        rectNS_cubic_iter_contractive (grad (θ t) g) T_ns,
        guarded_restart_feasible (grad (θ t) g) T_ns (hF g) hγ1⟩
  have hrad_step : ∀ t g,
      opNormRect ((η * c g * (atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1) •
        (atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).2) / c g ≤ η * H t := by
    intro t g
    have hp := hstep_props t g
    have hle_H : (atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1 ≤ H t :=
      hp.2.1.trans (Finset.le_sup'
        (f := fun g => rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ t) g)))) (Finset.mem_univ g))
    rw [opNormRect_smul_eq, abs_of_nonneg (mul_nonneg (mul_nonneg (le_of_lt hη0) (le_of_lt (hc g))) hp.1)]
    have hdiv : η * c g * (atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1 *
        opNormRect (atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).2 / c g =
        η * ((atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1 *
          opNormRect (atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).2) := by
      field_simp [ne_of_gt (hc g)]
    rw [hdiv]
    have h1 : (atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1 *
        opNormRect (atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).2 ≤
        (atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1 * 1 :=
      mul_le_mul_of_nonneg_left hp.2.2.1 hp.1
    rw [mul_one] at h1
    exact mul_le_mul_of_nonneg_left (h1.trans hle_H) (le_of_lt hη0)
  have hderived_step : ∀ t < T, obj (θ (t + 1)) - obj (θ t) ≤ -η * (γ * C - L_P * η / 2) * H t ^ 2 := by
    intro t _
    let Δt : ∀ g, Rect (m g) (n g) := fun g =>
      (η * c g * (atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1) •
        (atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).2
    have hnext : θ (t + 1) = fun g => θ t g - Δt g := rfl
    have hsm := hsmooth (θ t) Δt (η * H t) (mul_nonneg (le_of_lt hη0) (hH_nn t)) (hrad_step t)
    rw [← hnext] at hsm
    have halign_prod := (guarded_product_alignment hG c F
      (fun g => Real.sqrt (frobSqRect (grad (θ t) g)))
      (fun g => (atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1)
      (fun g => frobInner (grad (θ t) g)
        (atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).2)
      (le_of_lt hγ0) hc hF (fun g => Real.sqrt_nonneg _) hC_le
      (fun g => (hstep_props t g).1)
      (fun g => (hstep_props t g).2.1)
      (fun g => (hstep_props t g).2.2.2)).2
    have hsum_ip : ∑ g : Fin G_cnt, frobInner (grad (θ t) g) (Δt g) =
        η * ∑ g : Fin G_cnt, c g * ((atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1 *
          frobInner (grad (θ t) g)
            (atgGuardedGroupStep T_ns (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).2) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun g _ => ?_)
      dsimp only [Δt]
      unfold frobInner
      rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      simp only [Matrix.smul_apply, smul_eq_mul]; ring
    have hlin_dec : η * (γ * C * H t ^ 2) ≤ ∑ g : Fin G_cnt, frobInner (grad (θ t) g) (Δt g) := by
      rw [hsum_ip]; exact mul_le_mul_of_nonneg_left halign_prod (le_of_lt hη0)
    have hquad_rew : (L_P / 2) * (η * H t) ^ 2 = (L_P * η ^ 2 / 2) * H t ^ 2 := by ring
    linarith
  have hstat := guarded_trust_stationarity_bound hT (fun t => obj (θ t)) H
    hη0 hγ0 hC_pos hL hη_cap (fun t => hlow (θ t)) hH_nn hderived_step
  obtain ⟨tStar, htStar_lt, htStar_bd⟩ := hstat.2
  refine ⟨hC_pos, hrad_step, hstat.1, tStar, htStar_lt, htStar_bd, ?_⟩
  intro hlt1 g
  have hHg : rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ tStar) g))) ≤ H tStar :=
    Finset.le_sup' (f := fun g => rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ tStar) g))))
      (Finset.mem_univ g)
  have hlt1_g : rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ tStar) g))) < 1 :=
    lt_of_le_of_lt (hHg.trans htStar_bd) hlt1
  have hunclip : rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ tStar) g))) =
      Real.sqrt (frobSqRect (grad (θ tStar) g)) / F g := by
    unfold rmsTrust at hlt1_g ⊢
    by_cases h1 : 1 ≤ Real.sqrt (frobSqRect (grad (θ tStar) g)) / F g
    · rw [min_eq_left h1] at hlt1_g; exact absurd hlt1_g (lt_irrefl 1)
    · exact min_eq_right (le_of_not_ge h1)
  have hdiv_le : Real.sqrt (frobSqRect (grad (θ tStar) g)) / F g ≤
      Real.sqrt (2 * (obj θ₀ - F_inf) / ((T : ℝ) * η * γ * C)) := by
    rw [← hunclip]; exact hHg.trans htStar_bd
  have hmul := (div_le_iff₀ (hF g)).mp hdiv_le
  linarith [mul_comm (F g) (Real.sqrt (2 * (obj θ₀ - F_inf) / ((T : ℝ) * η * γ * C)))]

/-- **Universal Decoupled Weight-Decay Invariant Ball (`normed_wd_invariant_ball`):**
For any parameter trajectory satisfying `n(W_{t+1}) ≤ d n(W_t) + η c` (`0 ≤ d < 1`, `0 ≤ η`, `0 ≤ c`),
the nonnegative ball of radius `R_∞ = η c / (1 - d) ≥ 0` is universally invariant and attracts
geometrically as `n(W_t) ≤ R_∞ + d^t (n(W_0) - R_∞)`. -/
theorem normed_wd_invariant_ball {d η c : ℝ} (hd0 : 0 ≤ d) (hd1 : d < 1)
    (hη : 0 ≤ η) (hc : 0 ≤ c)
    (nW : ℕ → ℝ) (hstep : ∀ t, nW (t + 1) ≤ d * nW t + η * c) :
    let R := η * c / (1 - d)
    0 ≤ R ∧
    (∀ t, nW t ≤ R + d ^ t * (nW 0 - R)) ∧
    (nW 0 ≤ R → ∀ t, nW t ≤ R) := by
  dsimp only
  set R := η * c / (1 - d)
  have h1md : 0 < 1 - d := by linarith
  have hR_nn : 0 ≤ R := div_nonneg (mul_nonneg hη hc) (le_of_lt h1md)
  have hR_fix : d * R + η * c = R := by
    dsimp only [R]; field_simp [ne_of_gt h1md]; ring
  have htraj : ∀ t, nW t ≤ R + d ^ t * (nW 0 - R) := by
    intro t
    induction t with
    | zero => simp
    | succ t ih =>
      calc nW (t + 1) ≤ d * nW t + η * c := hstep t
        _ ≤ d * (R + d ^ t * (nW 0 - R)) + η * c := by linarith [mul_le_mul_of_nonneg_left ih hd0]
        _ = (d * R + η * c) + d ^ (t + 1) * (nW 0 - R) := by rw [pow_succ]; ring
        _ = R + d ^ (t + 1) * (nW 0 - R) := by rw [hR_fix]
  refine ⟨hR_nn, htraj, fun h0 t => ?_⟩
  have hd_nn : 0 ≤ d ^ t := pow_nonneg hd0 t
  have hneg : d ^ t * (nW 0 - R) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hd_nn (by linarith)
  linarith [htraj t]

/-- **Minimality of `R_∞ = η c / (1 - d)` (`normed_wd_radius_minimal`):**
An outward scalar step `w' = d w + η c` attains `R_∞` exactly and escapes every smaller ball `r < R_∞`. -/
theorem normed_wd_radius_minimal {d η c r : ℝ} (hd1 : d < 1) (hr : r < η * c / (1 - d)) :
    r < d * r + η * c := by
  have h1md : 0 < 1 - d := by linarith
  have hlt := (lt_div_iff₀ h1md).mp hr
  linarith

/-- **Scheduled Decoupled Weight-Decay Envelope (`normed_wd_scheduled_trajectory`):** -/
theorem normed_wd_scheduled_trajectory (d b : ℕ → ℝ) (nW : ℕ → ℝ)
    (hd : ∀ t, 0 ≤ d t) (hstep : ∀ t, nW (t + 1) ≤ d t * nW t + b t) :
    ∀ T : ℕ, nW T ≤ (∏ t ∈ Finset.range T, d t) * nW 0 +
      ∑ j ∈ Finset.range T, b j * (∏ t ∈ Finset.Ico (j + 1) T, d t) := by
  intro T
  induction T with
  | zero => simp
  | succ T ih =>
    have hprod_succ : ∀ j ∈ Finset.range T,
        d T * (b j * ∏ t ∈ Finset.Ico (j + 1) T, d t) =
          b j * ∏ t ∈ Finset.Ico (j + 1) (T + 1), d t := by
      intro j hj
      have hjT : j + 1 ≤ T := by have := Finset.mem_range.mp hj; omega
      rw [Finset.prod_Ico_succ_top hjT]; ring
    calc nW (T + 1) ≤ d T * nW T + b T := hstep T
      _ ≤ d T * ((∏ t ∈ Finset.range T, d t) * nW 0 +
            ∑ j ∈ Finset.range T, b j * ∏ t ∈ Finset.Ico (j + 1) T, d t) + b T :=
          add_le_add (mul_le_mul_of_nonneg_left ih (hd T)) le_rfl
      _ = (d T * ∏ t ∈ Finset.range T, d t) * nW 0 +
            ((∑ j ∈ Finset.range T, d T * (b j * ∏ t ∈ Finset.Ico (j + 1) T, d t)) + b T) := by
          rw [mul_add, Finset.mul_sum]; ring
      _ = (∏ t ∈ Finset.range (T + 1), d t) * nW 0 +
            ∑ j ∈ Finset.range (T + 1), b j * ∏ t ∈ Finset.Ico (j + 1) (T + 1), d t := by
          rw [Finset.prod_range_succ, mul_comm (∏ t ∈ Finset.range T, d t) (d T),
              Finset.sum_range_succ, Finset.Ico_self, Finset.prod_empty, mul_one]
          congr 2
          exact Finset.sum_congr rfl hprod_succ

/-- **Exact Factorized Root-Decay Invariant Radius (`factor_wd_invariant_radius`):**
For `k ≥ 1` multiplicative Clos legs with `d_leg^k = 1 - η λ` (`0 ≤ d_leg < 1`, `η, λ, c > 0`):
`R_leg = η c / (1 - d_leg) = (c / λ) ∑_{j < k} d_leg^j ≤ k c / λ`. -/
theorem factor_wd_invariant_radius {k : ℕ} {η lam c d_leg : ℝ}
    (hlam : 0 < lam) (hc : 0 ≤ c) (hd0 : 0 ≤ d_leg) (hd1 : d_leg < 1)
    (hroot : d_leg ^ k = 1 - η * lam) :
    η * c / (1 - d_leg) = (c / lam) * ∑ j ∈ Finset.range k, d_leg ^ j ∧
    η * c / (1 - d_leg) ≤ (k : ℝ) * c / lam := by
  have h1md : 0 < 1 - d_leg := by linarith
  have hgeom : (1 - d_leg) * ∑ j ∈ Finset.range k, d_leg ^ j = 1 - d_leg ^ k := by
    have h := geom_sum_mul d_leg k
    linarith
  have heq : η * c / (1 - d_leg) = (c / lam) * ∑ j ∈ Finset.range k, d_leg ^ j := by
    have hηlam : η * lam = (1 - d_leg) * ∑ j ∈ Finset.range k, d_leg ^ j := by linarith
    have h1md_ne := ne_of_gt h1md
    have hlam_ne := ne_of_gt hlam
    field_simp [h1md_ne, hlam_ne]
    calc η * c * lam = (η * lam) * c := by ring
      _ = ((1 - d_leg) * ∑ j ∈ Finset.range k, d_leg ^ j) * c := by rw [hηlam]
      _ = c * (1 - d_leg) * ∑ j ∈ Finset.range k, d_leg ^ j := by ring
  refine ⟨heq, ?_⟩
  rw [heq]
  have hsum_le : ∑ j ∈ Finset.range k, d_leg ^ j ≤ (k : ℝ) := by
    calc ∑ j ∈ Finset.range k, d_leg ^ j
        ≤ ∑ _j ∈ Finset.range k, (1 : ℝ) :=
          Finset.sum_le_sum (fun j _ => pow_le_one₀ hd0 (le_of_lt hd1))
      _ = (k : ℝ) := by simp
  calc (c / lam) * ∑ j ∈ Finset.range k, d_leg ^ j
      ≤ (c / lam) * (k : ℝ) := mul_le_mul_of_nonneg_left hsum_le (div_nonneg hc (le_of_lt hlam))
    _ = (k : ℝ) * c / lam := by ring

/-- **No-Decay Unbounded Drift Witness (`no_decay_unbounded_witness`):**
Without weight decay (`d = 1`), constant bounded steps `η c > 0` diverge past every bound `M`. -/
theorem no_decay_unbounded_witness {η c : ℝ} (hpos : 0 < η * c) (M : ℝ) :
    ∃ T : ℕ, M < (T : ℝ) * (η * c) := by
  obtain ⟨T, hT⟩ := exists_nat_gt (M / (η * c))
  refine ⟨T, ?_⟩
  rwa [div_lt_iff₀ hpos] at hT

/-- **Inactive Row Exact Freeze (`inactive_row_exact_freeze`):** -/
theorem inactive_row_exact_freeze {V d : ℕ} (active : Fin V → Bool)
    (W M W_upd M_upd : Rect V d) (i : Fin V) (hinact : active i = false) :
    let W_next : Rect V d := fun r c => if active r then W_upd r c else W r c
    let M_next : Rect V d := fun r c => if active r then M_upd r c else M r c
    (∀ c, W_next i c = W i c) ∧ (∀ c, M_next i c = M i c) := by
  dsimp only
  exact ⟨fun c => by simp [hinact], fun c => by simp [hinact]⟩

/-- **Tied Full-Softmax Absent-Token Nonzero Gradient Witness (`tied_softmax_absent_gradient_witness`):**
For a full-softmax LM head (`p_i > 0`), any token `i` absent from both inputs and targets (`i ≠ y`)
still receives nonzero output gradient `(p_i - 0) • h ≠ 0` whenever `h ≠ 0`, proving exact
absent-input-token freezing is incompatible with ordinary tied full-softmax training! -/
theorem tied_softmax_absent_gradient_witness {d : ℕ} {p_i : ℝ} (hp : 0 < p_i)
    {h : Vec d} (hh : h ≠ 0) :
    (p_i - (0 : ℝ)) • h ≠ 0 := by
  rw [sub_zero]
  exact smul_ne_zero (ne_of_gt hp) hh

/-- **Cold / Inactive-Parent Zero-Gradient Fixed Point (`global_zero_gradient_fixed`):** -/
theorem global_zero_gradient_fixed {m n : ℕ} (W : Rect m n) (β η c : ℝ) :
    let G : Rect m n := 0
    let M_prev : Rect m n := 0
    let M_next : Rect m n := β • M_prev + (1 - β) • G
    let W_next : Rect m n := W - (η * c) • rectNSCubicIter 7 (rectFrobNormalize M_next)
    M_next = 0 ∧ W_next = W := by
  dsimp only
  have hM : β • (0 : Rect m n) + (1 - β) • (0 : Rect m n) = 0 := by simp
  have hf : rectFrobNormalize (0 : Rect m n) = 0 := by
    unfold rectFrobNormalize
    have h0 : frobSqRect (0 : Rect m n) = 0 := by simp [frobSqRect, frobInner]
    simp [h0]
  rw [hM, hf, rectNS_cubic_zero_fixed]
  simp

/-- **Finite NS Positive Scale Invariance on Identical Active Branch (`ns_scale_invariant_same_branch`):** -/
theorem ns_scale_invariant_same_branch {m n : ℕ} (E : Rect m n) (T : ℕ) {a : ℝ} (ha : 0 < a) :
    rectNSCubicIter T (rectFrobNormalize (a • E)) = rectNSCubicIter T (rectFrobNormalize E) := by
  congr 1
  have hfrob : frobSqRect (a • E) = a ^ 2 * frobSqRect E := by
    unfold frobSqRect frobInner
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    simp only [Matrix.smul_apply, smul_eq_mul]; ring
  unfold rectFrobNormalize
  by_cases hpos : 0 < frobSqRect E
  · have hapos : 0 < frobSqRect (a • E) := by rw [hfrob]; exact mul_pos (sq_pos_of_pos ha) hpos
    simp only [hpos, hapos, ↓reduceIte]
    rw [hfrob, Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq (le_of_lt ha), smul_smul]
    congr 1
    field_simp [ne_of_gt ha, ne_of_gt (Real.sqrt_pos.mpr hpos)]
  · have h0 : frobSqRect E = 0 := le_antisymm (not_lt.mp hpos) (frobSqRect_nonneg E)
    have ha0 : ¬ (0 < frobSqRect (a • E)) := by rw [hfrob, h0, mul_zero]; exact lt_irrefl 0
    simp [hpos, ha0]

/-- **Fixed Trust Floor Breaks Raw-Gradient Scale Invariance (`trust_floor_scale_counterexample`):** -/
theorem trust_floor_scale_counterexample :
    rmsTrust (1 : ℝ) (2 * (1 / 4 : ℝ)) ≠ rmsTrust (1 : ℝ) (1 / 4 : ℝ) := by
  unfold rmsTrust; norm_num

/-- **AMP Exact Unscale Invariance (`amp_unscale_step_equiv`) & Atomic Nonfinite Skip
(`amp_nonfinite_skip_identity`):** -/
theorem amp_unscale_step_equiv {α β : Type*} (step : α → β) {scale : ℝ} (hscale : scale ≠ 0)
    (unscale : ℝ → α → α) (scaleGrad : ℝ → α → α)
    (hinv : ∀ a : ℝ, a ≠ 0 → ∀ g : α, unscale a (scaleGrad a g) = g) (g : α) :
    step (unscale scale (scaleGrad scale g)) = step g := by
  rw [hinv scale hscale g]

theorem amp_nonfinite_skip_identity {State : Type*} (isFinite : Bool)
    (update : State → State) (st : State) (hskip : isFinite = false) :
    (if isFinite then update st else st) = st := by
  simp [hskip]

/-- **Floating-Point Refinement Bounds (`approximate_direction_norm_bound` & `approximate_wd_invariant_ball`):** -/
theorem approximate_direction_norm_bound {m n : ℕ} (U Uhat : Rect m n) {δ : ℝ}
    (hU : opNormRect U ≤ 1) (herr : opNormRect (Uhat - U) ≤ δ) :
    opNormRect Uhat ≤ 1 + δ := by
  have heq : Uhat = U + (Uhat - U) := by abel
  rw [heq]
  exact (opNormRect_add_le U (Uhat - U)).trans (add_le_add hU herr)

theorem approximate_wd_invariant_ball {d η c δ ε_round : ℝ} (hd0 : 0 ≤ d) (hd1 : d < 1)
    (hstep_nn : 0 ≤ η * c * (1 + δ) + ε_round)
    (nW : ℕ → ℝ) (hstep : ∀ t, nW (t + 1) ≤ d * nW t + (η * c * (1 + δ) + ε_round)) :
    let R := (η * c * (1 + δ) + ε_round) / (1 - d)
    0 ≤ R ∧ (∀ t, nW t ≤ R + d ^ t * (nW 0 - R)) ∧ (nW 0 ≤ R → ∀ t, nW t ≤ R) := by
  have h := normed_wd_invariant_ball (d := d) (η := 1) (c := η * c * (1 + δ) + ε_round)
    hd0 hd1 zero_le_one hstep_nn nW (by simpa [one_mul] using hstep)
  simpa [one_mul] using h

/-! ### III.4 Exact `Nat` Resource, Storage Lower Bound, & v6.7 T2b Architecture Witnesses (`Section H`) -/

/-- Disjoint parameter and optional-state inventory for optimizer memory accounting. -/
structure ATGStateCounts where
  /-- Total trainable scalar parameter count `N`. -/
  nTotal : ℕ
  /-- Trainable scalar parameter count inside Clos-3 factor blocks `N_C ≤ N`. -/
  nClos : ℕ
  /-- Number of Clos-3 square blocks `B_C` (telemetry EMA count in hybrid Polar). -/
  bClos : ℕ
  /-- Number of optional `O7` rowwise/groupwise adaptive RMS scalars `R`. -/
  nRows : ℕ
  /-- Number of optional `O8` elementwise adaptive scalar parameters `N_A`. -/
  nActive : ℕ
  hNC : nClos ≤ nTotal

/-- Persistent FP32 optimizer state bytes for AdamW (`m` and `v`: 8 bytes/param). -/
def adamStateBytes (N : ℕ) : ℕ := 8 * N

/-- Persistent FP32 optimizer state bytes for existing hybrid `ChordClosPolarOptim`
(`4 N_C + 4 B_C` for Clos Polar + telemetry EMA + `8 (N - N_C)` for AdamW remainder). -/
def hybridStateBytes (N N_C B_C : ℕ) : ℕ := 4 * N_C + 4 * B_C + 8 * (N - N_C)

/-- Persistent FP32 optimizer state bytes for one-moment `ChordATGOptim` (`O6`: 4 bytes/param). -/
def atgStateBytes (N : ℕ) : ℕ := 4 * N

/-- Persistent FP32 optimizer state bytes for `ChordATGOptim` with optional `O7`/`O8` scalars. -/
def atgAdaptiveStateBytes (N R N_A : ℕ) : ℕ := 4 * (N + R + N_A)

theorem adamStateBytes_exact (N : ℕ) : adamStateBytes N = 8 * N := rfl

theorem hybridStateBytes_exact (c : ATGStateCounts) :
    hybridStateBytes c.nTotal c.nClos c.bClos = 8 * c.nTotal - 4 * c.nClos + 4 * c.bClos := by
  unfold hybridStateBytes; have := c.hNC; omega

theorem atgStateBytes_exact (N : ℕ) : atgStateBytes N = 4 * N := rfl

theorem atgAdaptiveStateBytes_exact (N R N_A : ℕ) :
    atgAdaptiveStateBytes N R N_A = 4 * (N + R + N_A) := rfl

theorem atg_half_adam_exact (N : ℕ) :
    2 * atgStateBytes N = adamStateBytes N := by
  unfold atgStateBytes adamStateBytes; ring

/-- **Exact Lossless Momentum Storage Lower Bound (`momentum_lossless_storage_lower`):**
Any lossless encoding of `N` independent FP32 momentum slots (`q = 2^32 > 1` states per slot)
into `M` FP32 storage slots requires `N ≤ M` (so at least `4 N` bytes), directly instantiating
`lossless_slots` from `Chord/Prelude.lean`! -/
theorem momentum_lossless_storage_lower {N M : ℕ}
    (encode : (Fin N → Fin (2 ^ 32)) → Fin M → Fin (2 ^ 32))
    (decode : (Fin M → Fin (2 ^ 32)) → Fin N → Fin (2 ^ 32))
    (recover : Function.LeftInverse decode encode) :
    N ≤ M ∧ atgStateBytes N ≤ 4 * M := by
  have hle := lossless_slots (q := 2 ^ 32) (by decide) encode decode recover
  exact ⟨hle, by unfold atgStateBytes; omega⟩

theorem atg_saves_vs_hybrid (c : ATGStateCounts) :
    hybridStateBytes c.nTotal c.nClos c.bClos - atgStateBytes c.nTotal =
      4 * (c.nTotal - c.nClos + c.bClos) := by
  unfold hybridStateBytes atgStateBytes; have := c.hNC; omega

/-- Explicit per-layer parameter inventory for implemented `BlockV66` (matching
`benchmarks/v6_6_colab/models_chord_v66.py` for `d = 256, H = 4, r = 16, k = 4, C = 12288`,
direct `AffineDeltaGatesV66` when `r (d_h + 2) ≥ 2 d`). -/
def v66BackboneLayerParams (d H r k C : ℕ) : ℕ :=
  -- 13 Clos-3 base maps (wqkv=3, wo=1, SwiGLU gate/up=6, down=3)
  13 * C +
  -- norm1 + norm2
  2 * d +
  -- 2 DocMaskedConjunctiveShortConv (3 * (d*k + d) + 2*d each) + 1 DocMaskedSignedShortConv (d*k + d)
  2 * (3 * (d * k + d) + 2 * d) + (d * k + d) +
  -- null_key + direct AffineDeltaGatesV66 (2*H*d + 2*H) + PerHeadRMSNorm (d)
  d + (2 * H * d + 2 * H) + d +
  -- CalibratedDeltaGate (down: d*r, up: r*d + d) + SuffixCopyPointerV66 (keep: d+1, read: d, bias_table: 6)
  (d * r + r * d + d) + ((d + 1) + d + 6)

/-- Explicit backbone + tied-vocab + terminal-pointer parameter inventory for implemented `ChordV66`. -/
def v66BackboneAndPointerParams (L V d H r k C : ℕ) : ℕ :=
  L * v66BackboneLayerParams d H r k C + V * d + d + ((d + 1) + d + 6 + 1)

/-- Explicit parameter inventory for implemented `SemanticEvidenceHeadV66`
(`4` `d×d` projections, `2` `d×d_fine` projections, `fine_pos_proj` `d×2`, `fusion_in` `d×2d` + bias `d`,
plus `K_read` temperatures and `K_read` null logits). -/
def v66SemanticHeadParams (d d_fine K_read : ℕ) : ℕ :=
  4 * (d * d) + 2 * (d * d_fine) + d * 2 + d * (2 * d) + d + 2 * K_read

/-- Explicit parameter inventory for implemented `BidirectionalVisionStemV66` (dense `O(P²)` visual
blocks + summary cross-attention compressor, matching `models_chord_v66.py:1359-1440`). -/
def v66DenseVisionStemParams (L_v maxGrid S d_v d_rail : ℕ) : ℕ :=
  -- Patch embedding Conv2d (RGB 4×4 -> d_v) + bias
  (3 * 16 * d_v + d_v) +
  -- Separable 2D learned positions: pos_y [maxGrid, d_v/2] + pos_x [maxGrid, d_v - d_v/2]
  maxGrid * d_v +
  -- Learned summary queries [S, d_v]
  S * d_v +
  -- L_v dense Transformer blocks (norm1, wqkv, wo, norm2, SwiGLUFFN(d_v, 3*d_v))
  L_v * (2 * d_v + 4 * (d_v * d_v) + 3 * d_v * (3 * d_v)) +
  -- Export & summary compressor (fine_proj, sum_q, sum_kv, sum_proj) + norm_out + rail_norm
  (d_v * d_v + d_v * d_v + 2 * (d_v * d_v) + d_v * d_rail) + d_v + d_rail

/-- Explicit `ChordVision` v6.7 proposed linear-vision stem parameter inventory
(for `0 < d_v` dividing `d_rail`, so `W_summary` uses `d_rail / d_v` stacked Clos-3 maps). -/
def v67VisionStemParams (L_v H W S C d_v d_rail : ℕ) : ℕ :=
  -- Patch embedding Conv2d (RGB 4×4 -> d_v) + bias
  (3 * 16 * d_v + d_v) +
  -- Separable 2D learned positions (H + W) * d_v + learned summaries S * d_v
  (H + W) * d_v + S * d_v +
  -- L_v structured linear visual blocks
  L_v * visualBlockParams C d_v +
  -- Export projections: W_fine (1 Clos-3) + W_summary (d_rail / d_v Clos-3) + N_out (d_v) + rail_norm (d_rail)
  C + (d_rail / d_v) * C + d_v + d_rail

/-- Explicit proposed `Chord v6.7` full cubic NS FLOP inventory (`T` cubic steps) for Swapped-Chart T2b,
encoding the actual calibrated gate orientations (`4` `16×256` down + `4` `256×16` up projections). -/
def v67ChartTotalNSFlops (T : ℕ) : ℕ :=
  -- Backbone Clos-3 (52 maps of a=16, b=16) + Proposed Vision Clos-3 (37 maps of a=8, b=16)
  (52 * clos3NSFlops 1 16 16 T + 37 * clos3NSFlops 1 8 16 T) +
  -- Semantic head dense projections: wq, wk_rail, wv_rail, fusion_out (4 × 256×256),
  -- wk_fine, wv_fine (2 × 256×128), fine_pos_proj (256×2), fusion_in (256×512)
  (4 * rectNSCubicFlops 256 256 T + 2 * rectNSCubicFlops 256 128 T +
   rectNSCubicFlops 256 2 T + rectNSCubicFlops 256 512 T) +
  -- Patch embed (128×48) + 4 layers × CalibratedDeltaGate (4 × 16×256 down + 4 × 256×16 up) +
  -- 4 layers × AffineDeltaGates (4 × 8×256) + 5 pointers × (keep, read) (10 × 1×256)
  (rectNSCubicFlops 128 48 T +
   4 * rectNSCubicFlops 16 256 T + 4 * rectNSCubicFlops 256 16 T +
   4 * rectNSCubicFlops 8 256 T + 10 * rectNSCubicFlops 1 256 T)

/-- Analytical ordinary-branch guarded optimizer step operation count (`13 N + nsFlops`:
3N momentum EMA + 2N ‖E‖² + 2N ‖G‖² + N norm/softSign + 2N guard dot + 3N decay/update;
excludes optional restart steps and runtime framework overhead). -/
def guardedOrdinaryStepOps (N nsFlops : ℕ) : ℕ :=
  13 * N + nsFlops

/-- **Concrete Swapped-Chart T2b Grid Witness (`v67_chart_grid_witness`):** -/
theorem v67_chart_grid_witness :
    16 * 16 = 256 ∧ axialDirectedEdges 16 16 = 960 ∧ (16 / 4) * (16 / 4) = 16 := by
  decide

/-- **Concrete Swapped-Chart T2b Visual Block Witness (`v67_chart_visual_block_witness`):** -/
theorem v67_chart_visual_block_witness :
    let C := 128 * (2 * 8 + 16)
    C = 4096 ∧
    visualBlockParams C 128 = 73984 ∧
    visualBlockMACs 256 8 C 128 = 16220160 := by
  decide

/-- **Implemented `Chord v6.6` T2b Baseline Witness (`v66_t2b_baseline_witness`):**
Reconciles the actual checked-in Python benchmark (`models_chord_v66.py`, `t4_v66_v41_targets_evidence.json`):
`732,996` backbone+pointers + `459,528` semantic head + `536,576` dense vision stem = **`1,729,100`**
total parameters (`52` backbone Clos copies = `638,976` Clos params / `2,496` blocks; `0` vision Clos copies;
`13,832,800` AdamW bytes; `11,286,880` implemented hybrid bytes; `6,916,400` hypothetical O6 `4N` bytes;
`286,261,248` declared reference cubic-NS schedule FLOPs `4 T m n min(m, n)` across the `52` backbone Clos
copies — note that the fused CUDA kernel uses 33 FMAs/entry = `295,206,912` FLOPs when all 2,496 blocks are
active and skips inactive blocks). -/
theorem v66_t2b_baseline_witness :
    let backboneAndPtr := v66BackboneAndPointerParams 4 20 256 4 16 4 12288
    let semHead := v66SemanticHeadParams 256 128 4
    let visV66 := v66DenseVisionStemParams 2 32 8 128 256
    let totalV66 := backboneAndPtr + semHead + visV66
    v66BackboneLayerParams 256 4 16 4 12288 = 181775 ∧
    backboneAndPtr = 732996 ∧
    semHead = 459528 ∧
    visV66 = 536576 ∧
    totalV66 = 1729100 ∧
    52 * (256 * (2 * 16 + 16)) = 638976 ∧
    52 * (2 * 16 + 16) = 2496 ∧
    adamStateBytes totalV66 = 13832800 ∧
    hybridStateBytes totalV66 638976 2496 = 11286880 ∧
    atgStateBytes totalV66 = 6916400 ∧
    52 * clos3NSFlops 1 16 16 7 = 286261248 := by
  decide

/-- **Proposed `Chord v6.7` Replacement Architecture Witness (`v67_chart_architecture_witness`):**
Replacing ONLY the dense `v6.6` vision stem (`536,576` params) with the proposed linear `ChordVision`
stem (`172,032` params, with `128 ∣ 256` exact divisibility) cuts exactly `364,544` parameters
(`1,729,100 → 1,364,556`) and expands Clos-3 coverage from `52` to `89` copies (`52` backbone + `37` vision). -/
theorem v67_chart_architecture_witness :
    let backboneAndPtr := v66BackboneAndPointerParams 4 20 256 4 16 4 12288
    let semHead := v66SemanticHeadParams 256 128 4
    let visV66 := v66DenseVisionStemParams 2 32 8 128 256
    let visV67 := v67VisionStemParams 2 16 16 8 4096 128 256
    128 ∣ 256 ∧
    visV67 = 172032 ∧
    visV66 - visV67 = 364544 ∧
    backboneAndPtr + semHead + visV67 = 1364556 ∧
    (backboneAndPtr + semHead + visV66) - (backboneAndPtr + semHead + visV67) = 364544 ∧
    -- Clos-3 scalar parameters and square blocks: 52 backbone (a=16,b=16) + 37 proposed vision (a=8,b=16)
    52 * (256 * (2 * 16 + 16)) + 37 * (128 * (2 * 8 + 16)) = 790528 ∧
    52 * (2 * 16 + 16) + 37 * (2 * 16 + 8) = 3976 := by
  decide

/-- **Proposed `Chord v6.7` Optimizer State-Byte Witness (`v67_chart_momentum_bytes_witness`):** -/
theorem v67_chart_momentum_bytes_witness :
    atgStateBytes 1364556 = 5458224 ∧
    adamStateBytes 1364556 = 10916448 ∧
    hybridStateBytes 1364556 790528 3976 = 7770240 ∧
    atgAdaptiveStateBytes 1364556 20 0 = 5458304 := by
  decide

/-- **Proposed `Chord v6.7` Full-Model Cubic NS & Analytical Guarded Step Work Witnesses
(`v67_chart_ns_work_witness` & `v67_chart_guarded_work_witness`):** -/
theorem v67_chart_ns_work_witness :
    52 * clos3NSFlops 1 16 16 7 + 37 * clos3NSFlops 1 8 16 7 = 337182720 ∧
    4 * rectNSCubicFlops 256 256 7 + 2 * rectNSCubicFlops 256 128 7 +
      rectNSCubicFlops 256 2 7 + rectNSCubicFlops 256 512 7 = 3053481984 ∧
    rectNSCubicFlops 128 48 7 + 4 * rectNSCubicFlops 16 256 7 + 4 * rectNSCubicFlops 256 16 7 +
      4 * rectNSCubicFlops 8 256 7 + 10 * rectNSCubicFlops 1 256 7 = 24844288 ∧
    v67ChartTotalNSFlops 7 = 3415508992 := by
  decide

theorem v67_chart_guarded_work_witness :
    guardedOrdinaryStepOps 1364556 (v67ChartTotalNSFlops 7) = 3433248220 := by
  decide

/-! ============================================================================
PART IV — CERTIFIED LOW-RANK PAGE MOMENTS (Workstream A4)
============================================================================ -/

/-! ### IV.1 Exact Page Storage Economics & Concrete `64×64, m=16` Witnesses -/

/-- Raw key-value scalar storage of a page with `m` records, key dim `dK`, value dim `dV`. -/
def rawPageKVScalars (m dK dV : ℕ) : ℕ := m * (dK + dV)

/-- Dense full first-order covariance matrix `C_p ∈ ℝ^{dV × dK}` scalar storage. -/
def fullCovPageScalars (dK dV : ℕ) : ℕ := dK * dV

/-- Factored rank-`r` covariance `(B_p ∈ ℝ^{dV × r}, A_p ∈ ℝ^{dK × r})` scalar storage. -/
def lowRankCovScalars (r dK dV : ℕ) : ℕ := r * (dK + dV)

/-- Numerical summary storage required for unopened-page low-rank retrieval and certificate
evaluation: `kBar (dK) + vSum (dV) + B_p (r·dV) + A_p (r·dK) + (W_p, R_p, η_r) (3 scalars)`
(excluding member indices, optional box bounds `kLo`/`kHi`, and backing records). -/
def lowRankPageTotalScalars (r dK dV : ℕ) : ℕ := (r + 1) * (dK + dV) + 3

/-- **Low-Rank Storage Crossover Characterization (`lowRank_storage_crossover_iff`):**
Factored rank-`r` covariance uses strictly fewer scalars than raw page K/V iff `r < m`, and
strictly fewer scalars than the dense covariance matrix iff `r (dK + dV) < dK dV`. -/
theorem lowRank_storage_crossover_iff {m r dK dV : ℕ} (hd : 0 < dK + dV) :
    (lowRankCovScalars r dK dV < rawPageKVScalars m dK dV ↔ r < m) ∧
    (lowRankCovScalars r dK dV < fullCovPageScalars dK dV ↔ r * (dK + dV) < dK * dV) := by
  unfold lowRankCovScalars rawPageKVScalars fullCovPageScalars
  exact ⟨Nat.mul_lt_mul_right hd, Iff.rfl⟩

/-- **Concrete `dK = 64, dV = 64, m = 16` Storage Witness (`lowRank_page_storage_64x64_witness`):**
- Original keys & values (`16 × (64 + 64)`): **`2,048`** scalars.
- Dense full covariance matrix `C_p` alone (`64 × 64`): **`4,096`** scalars (`2×` raw payload!).
- Rank-4 factorisation: **`512`** scalars (`4×` smaller than raw payload, `8×` smaller than full `C_p`),
  and **`643 < 2,048`** including all numerical summary metadata `(kBar, vSum, W_p, R_p, η_4)`
  needed for unopened-page low-rank retrieval and certificate evaluation (excluding member indices,
  optional box bounds, and backing records).
- Rank-8 factorisation: **`1,024`** scalars (`2×` smaller than raw payload, `4×` smaller than full `C_p`),
  and **`1,155 < 2,048`** including all numerical summary metadata `(kBar, vSum, W_p, R_p, η_8)`. -/
theorem lowRank_page_storage_64x64_witness :
    rawPageKVScalars 16 64 64 = 2048 ∧
    fullCovPageScalars 64 64 = 4096 ∧
    fullCovPageScalars 64 64 = 2 * rawPageKVScalars 16 64 64 ∧
    lowRankCovScalars 4 64 64 = 512 ∧
    lowRankCovScalars 8 64 64 = 1024 ∧
    lowRankPageTotalScalars 4 64 64 = 643 ∧
    lowRankPageTotalScalars 8 64 64 = 1155 ∧
    lowRankPageTotalScalars 4 64 64 < rawPageKVScalars 16 64 64 ∧
    lowRankPageTotalScalars 8 64 64 < rawPageKVScalars 16 64 64 := by
  decide

/-! ### IV.2 Exact Algebraic Rank & Frobenius Norm Bounds on `pageFirstMomentCov` -/

/-- Page first-order covariance viewed explicitly as a matrix `C_p ∈ Rect dV dK`. -/
def pageCovRect {ι : Type*} {dK dV : ℕ}
    (p : SemanticPage ι dK dV) (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) :
    Rect dV dK :=
  Matrix.of (pageFirstMomentCov p ω k v)

/-- **Zero-Mean Centroid Rank Cap (`pageFirstMomentCov_rank_le_card_sub_one`):**
Because every valid page satisfies `∑_{i ∈ p} ω_i (k_i - k̄_p) = 0`, one record's prior-weighted
centered key `ω_{i₀} (k_{i₀} - k̄_p)` is the negative sum of the other `m - 1` prior-weighted
centered keys, factoring `C_p = L · R` through `ℝ^{m - 1}`!
Hence `rank(C_p) ≤ min dV (min dK (m - 1))` (at `m = 16, dK = dV = 64`, `rank(C_p) ≤ 15`). -/
theorem pageFirstMomentCov_rank_le_card_sub_one {ι : Type*} {dK dV : ℕ}
    {p : SemanticPage ι dK dV} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) :
    (pageCovRect p ω k v).rank ≤
      min dV (min dK (p.members.card - 1)) := by
  classical
  have hne : p.members.Nonempty := by
    by_contra hempty
    rw [Finset.not_nonempty_iff_eq_empty] at hempty
    have hw := hp.W_eq
    rw [hempty, Finset.sum_empty] at hw
    linarith [hp.W_pos]
  refine le_min (Matrix.rank_le_height _) (le_min (Matrix.rank_le_width _) ?_)
  obtain ⟨i0, hi0⟩ := hne
  let T : Finset ι := p.members.erase i0
  have hT_card : T.card = p.members.card - 1 := Finset.card_erase_of_mem hi0
  have hcent_zero : ∀ c : Fin dK, ∑ i ∈ p.members, ω i * (k i c - p.kBar c) = 0 := by
    intro c
    have hsplit : ∑ i ∈ p.members, ω i * (k i c - p.kBar c) =
        (∑ i ∈ p.members, ω i * k i c) - p.W * p.kBar c := by
      calc ∑ i ∈ p.members, ω i * (k i c - p.kBar c)
          = ∑ i ∈ p.members, (ω i * k i c - ω i * p.kBar c) :=
            Finset.sum_congr rfl (fun i _ => by ring)
        _ = (∑ i ∈ p.members, ω i * k i c) - ∑ i ∈ p.members, ω i * p.kBar c := by
            rw [Finset.sum_sub_distrib]
        _ = (∑ i ∈ p.members, ω i * k i c) - (∑ i ∈ p.members, ω i) * p.kBar c := by
            rw [← Finset.sum_mul]
        _ = (∑ i ∈ p.members, ω i * k i c) - p.W * p.kBar c := by rw [← hp.W_eq]
    rw [hsplit, hp.kBar_eq c, sub_self]
  have hi0_eq : ∀ c : Fin dK, ω i0 * (k i0 c - p.kBar c) =
      -(∑ i ∈ T, ω i * (k i c - p.kBar c)) := by
    intro c
    have hadd := Finset.add_sum_erase p.members (fun i => ω i * (k i c - p.kBar c)) hi0
    have hz := hcent_zero c
    dsimp only [T]
    linarith
  let L : Matrix (Fin dV) T ℝ := Matrix.of (fun j t => ω t.1 * (v t.1 j - v i0 j))
  let R : Matrix T (Fin dK) ℝ := Matrix.of (fun t c => k t.1 c - p.kBar c)
  have hfac : pageCovRect p ω k v = L * R := by
    ext j c
    unfold pageCovRect pageFirstMomentCov
    simp only [Matrix.of_apply]
    rw [Matrix.mul_apply, ← Finset.add_sum_erase p.members _ hi0]
    have hterm0 : ω i0 * v i0 j * (k i0 c - p.kBar c) =
        -(∑ i ∈ T, ω i * v i0 j * (k i c - p.kBar c)) := by
      calc ω i0 * v i0 j * (k i0 c - p.kBar c)
          = v i0 j * (ω i0 * (k i0 c - p.kBar c)) := by ring
        _ = v i0 j * -(∑ i ∈ T, ω i * (k i c - p.kBar c)) := by rw [hi0_eq c]
        _ = -(∑ i ∈ T, v i0 j * (ω i * (k i c - p.kBar c))) := by
            rw [mul_neg, Finset.mul_sum]
        _ = -(∑ i ∈ T, ω i * v i0 j * (k i c - p.kBar c)) := by
            congr 1; exact Finset.sum_congr rfl (fun i _ => by ring)
    have hcomb : -(∑ i ∈ T, ω i * v i0 j * (k i c - p.kBar c)) +
        ∑ i ∈ T, ω i * v i j * (k i c - p.kBar c) =
        ∑ i ∈ T, ω i * (v i j - v i0 j) * (k i c - p.kBar c) := by
      rw [neg_add_eq_sub, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl (fun i _ => by ring)
    change ω i0 * v i0 j * (k i0 c - p.kBar c) +
        ∑ i ∈ T, ω i * v i j * (k i c - p.kBar c) =
      ∑ t : T, L j t * R t c
    rw [hterm0, hcomb]
    have hattach : ∑ t : T, L j t * R t c =
        ∑ i ∈ T, ω i * (v i j - v i0 j) * (k i c - p.kBar c) := by
      rw [← Finset.sum_coe_sort T (fun i => ω i * (v i j - v i0 j) * (k i c - p.kBar c))]
      exact Finset.sum_congr rfl (fun t _ => by simp [L, R])
    exact hattach.symm
  rw [hfac]
  calc (L * R).rank ≤ L.rank := Matrix.rank_mul_le_left L R
    _ ≤ Fintype.card T := Matrix.rank_le_card_width L
    _ = T.card := Fintype.card_coe T
    _ = p.members.card - 1 := hT_card

/-- **Exact Lossless Factorization When Rank Budget Reaches `m - 1` (`page_lowRank_exact_when_rank_ge_card_sub_one`):**
Whenever `p.members.card - 1 ≤ r` (e.g., `r = 15` on a `16`-record `64×64` page), there exist explicit
rectangular factors `B : Rect dV r`, `Af : Rect dK r` with `pageCovRect p ω k v = B * Afᵀ` and
zero spectral truncation error (`η_r = 0`). -/
theorem page_lowRank_exact_when_rank_ge_card_sub_one {ι : Type*} {dK dV r : ℕ}
    {p : SemanticPage ι dK dV} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) (hr : p.members.card - 1 ≤ r) :
    ∃ (B : Rect dV r) (Af : Rect dK r),
      pageCovRect p ω k v = B * Af.transpose ∧
      opNormRect (pageCovRect p ω k v - B * Af.transpose) = 0 := by
  classical
  have hne : p.members.Nonempty := by
    by_contra hempty
    rw [Finset.not_nonempty_iff_eq_empty] at hempty
    have hw := hp.W_eq
    rw [hempty, Finset.sum_empty] at hw
    linarith [hp.W_pos]
  obtain ⟨i0, hi0⟩ := hne
  let T : Finset ι := p.members.erase i0
  have hT_card : T.card = p.members.card - 1 := Finset.card_erase_of_mem hi0
  have hT_le : T.card ≤ r := hT_card ▸ hr
  let e : T ≃ Fin T.card := T.equivFin
  let B : Rect dV r := fun j t =>
    if h : t.val < T.card then ω (e.symm ⟨t.val, h⟩).1 * (v (e.symm ⟨t.val, h⟩).1 j - v i0 j)
    else 0
  let Af : Rect dK r := fun c t =>
    if h : t.val < T.card then k (e.symm ⟨t.val, h⟩).1 c - p.kBar c
    else 0
  have hcent_zero : ∀ c : Fin dK, ∑ i ∈ p.members, ω i * (k i c - p.kBar c) = 0 := by
    intro c
    have hsplit : ∑ i ∈ p.members, ω i * (k i c - p.kBar c) =
        (∑ i ∈ p.members, ω i * k i c) - p.W * p.kBar c := by
      calc ∑ i ∈ p.members, ω i * (k i c - p.kBar c)
          = ∑ i ∈ p.members, (ω i * k i c - ω i * p.kBar c) :=
            Finset.sum_congr rfl (fun i _ => by ring)
        _ = (∑ i ∈ p.members, ω i * k i c) - ∑ i ∈ p.members, ω i * p.kBar c := by
            rw [Finset.sum_sub_distrib]
        _ = (∑ i ∈ p.members, ω i * k i c) - (∑ i ∈ p.members, ω i) * p.kBar c := by
            rw [← Finset.sum_mul]
        _ = (∑ i ∈ p.members, ω i * k i c) - p.W * p.kBar c := by rw [← hp.W_eq]
    rw [hsplit, hp.kBar_eq c, sub_self]
  have hi0_eq : ∀ c : Fin dK, ω i0 * (k i0 c - p.kBar c) =
      -(∑ i ∈ T, ω i * (k i c - p.kBar c)) := by
    intro c
    have hadd := Finset.add_sum_erase p.members (fun i => ω i * (k i c - p.kBar c)) hi0
    have hz := hcent_zero c
    dsimp only [T]
    linarith
  have hfac : pageCovRect p ω k v = B * Af.transpose := by
    ext j c
    unfold pageCovRect pageFirstMomentCov
    simp only [Matrix.of_apply]
    rw [Matrix.mul_apply, ← Finset.add_sum_erase p.members _ hi0]
    have hterm0 : ω i0 * v i0 j * (k i0 c - p.kBar c) =
        -(∑ i ∈ T, ω i * v i0 j * (k i c - p.kBar c)) := by
      calc ω i0 * v i0 j * (k i0 c - p.kBar c)
          = v i0 j * (ω i0 * (k i0 c - p.kBar c)) := by ring
        _ = v i0 j * -(∑ i ∈ T, ω i * (k i c - p.kBar c)) := by rw [hi0_eq c]
        _ = -(∑ i ∈ T, v i0 j * (ω i * (k i c - p.kBar c))) := by
            rw [mul_neg, Finset.mul_sum]
        _ = -(∑ i ∈ T, ω i * v i0 j * (k i c - p.kBar c)) := by
            congr 1; exact Finset.sum_congr rfl (fun i _ => by ring)
    have hcomb : -(∑ i ∈ T, ω i * v i0 j * (k i c - p.kBar c)) +
        ∑ i ∈ T, ω i * v i j * (k i c - p.kBar c) =
        ∑ i ∈ T, ω i * (v i j - v i0 j) * (k i c - p.kBar c) := by
      rw [neg_add_eq_sub, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl (fun i _ => by ring)
    change ω i0 * v i0 j * (k i0 c - p.kBar c) +
        ∑ i ∈ T, ω i * v i j * (k i c - p.kBar c) =
      ∑ t : Fin r, B j t * Af.transpose t c
    rw [hterm0, hcomb]
    have hsplit_r : ∑ t : Fin r, B j t * Af.transpose t c =
        ∑ t ∈ Finset.univ.filter (fun t : Fin r => t.val < T.card),
          B j t * Af.transpose t c := by
      symm
      refine Finset.sum_subset (Finset.filter_subset _ _) (fun t _ ht => ?_)
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at ht
      simp [B, ht]
    rw [hsplit_r, ← Finset.sum_coe_sort T (fun i => ω i * (v i j - v i0 j) * (k i c - p.kBar c))]
    symm
    refine Finset.sum_bij (fun t ht => e.symm ⟨t.val, (Finset.mem_filter.mp ht).2⟩) ?_ ?_ ?_ ?_
    · intro _ _; exact Finset.mem_univ _
    · intro t1 _ t2 _ heq
      exact Fin.ext (Fin.mk.inj (e.symm.injective heq))
    · intro s _
      have hlt : (e s).val < r := lt_of_lt_of_le (e s).isLt hT_le
      refine ⟨⟨(e s).val, hlt⟩, ?_, ?_⟩
      · simp [(e s).isLt]
      · exact e.symm_apply_apply s
    · intro t ht
      have hlt : t.val < T.card := (Finset.mem_filter.mp ht).2
      rw [Matrix.transpose_apply]
      simp [B, Af, hlt]
  refine ⟨B, Af, hfac, ?_⟩
  rw [hfac, sub_self]
  apply le_antisymm _ (opNormRect_nonneg _)
  rw [opNormRect_le_iff le_rfl]
  intro x
  simp

/-- Frobenius triangle inequality `√‖A + B‖_F² ≤ √‖A‖_F² + √‖B‖_F²`. -/
theorem sqrt_frobSqRect_add_le {m n : ℕ} (A B : Rect m n) :
    Real.sqrt (frobSqRect (A + B)) ≤ Real.sqrt (frobSqRect A) + Real.sqrt (frobSqRect B) := by
  have hcs : frobInner A B ^ 2 ≤ frobSqRect A * frobSqRect B := by
    unfold frobSqRect frobInner
    let fA : Fin m × Fin n → ℝ := fun p => A p.1 p.2
    let fB : Fin m × Fin n → ℝ := fun p => B p.1 p.2
    have h1 : (∑ i : Fin m, ∑ j : Fin n, A i j * B i j) =
        ∑ p : Fin m × Fin n, fA p * fB p :=
      (Fintype.sum_prod_type (fun p : Fin m × Fin n => fA p * fB p)).symm
    have h2 : (∑ i : Fin m, ∑ j : Fin n, A i j * A i j) =
        ∑ p : Fin m × Fin n, fA p ^ 2 := by
      rw [Fintype.sum_prod_type]
      exact Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => by simp [fA, sq]))
    have h3 : (∑ i : Fin m, ∑ j : Fin n, B i j * B i j) =
        ∑ p : Fin m × Fin n, fB p ^ 2 := by
      rw [Fintype.sum_prod_type]
      exact Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => by simp [fB, sq]))
    rw [h1, h2, h3]
    exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ fA fB
  have hip : frobInner A B ≤ Real.sqrt (frobSqRect A) * Real.sqrt (frobSqRect B) := by
    calc frobInner A B ≤ |frobInner A B| := le_abs_self _
      _ = Real.sqrt (frobInner A B ^ 2) := (Real.sqrt_sq_eq_abs _).symm
      _ ≤ Real.sqrt (frobSqRect A * frobSqRect B) := Real.sqrt_le_sqrt hcs
      _ = Real.sqrt (frobSqRect A) * Real.sqrt (frobSqRect B) :=
          Real.sqrt_mul (frobSqRect_nonneg A) _
  have hexp : frobSqRect (A + B) = frobSqRect A + 2 * frobInner A B + frobSqRect B := by
    unfold frobSqRect frobInner
    simp only [Matrix.add_apply]
    have hinner : ∀ i : Fin m, ∑ j : Fin n, (A i j + B i j) * (A i j + B i j) =
        (∑ j : Fin n, A i j * A i j) + 2 * (∑ j : Fin n, A i j * B i j) +
        (∑ j : Fin n, B i j * B i j) := by
      intro i
      rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl (fun j _ => by ring)
    simp_rw [hinner]
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
  have hsq : frobSqRect (A + B) ≤ (Real.sqrt (frobSqRect A) + Real.sqrt (frobSqRect B)) ^ 2 := by
    rw [hexp, add_sq, Real.sq_sqrt (frobSqRect_nonneg A), Real.sq_sqrt (frobSqRect_nonneg B)]
    linarith
  calc Real.sqrt (frobSqRect (A + B))
      ≤ Real.sqrt ((Real.sqrt (frobSqRect A) + Real.sqrt (frobSqRect B)) ^ 2) :=
        Real.sqrt_le_sqrt hsq
    _ = Real.sqrt (frobSqRect A) + Real.sqrt (frobSqRect B) :=
        Real.sqrt_sq (by positivity)

/-- **Frobenius Bound on Stored Page Covariance (`pageFirstMomentCov_frob_le`):**
For any valid page `p` with payload bound `‖v_i‖₂ ≤ M_v` and ball radius `R_p`,
`‖C_p‖_F ≤ W_p · M_v · R_p`. -/
theorem pageFirstMomentCov_frob_le {ι : Type*} {dK dV : ℕ}
    {p : SemanticPage ι dK dV} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) {M_v : ℝ} (hMv : 0 ≤ M_v)
    (hv : ∀ i ∈ p.members, Real.sqrt (normSq (v i)) ≤ M_v) :
    Real.sqrt (frobSqRect (pageCovRect p ω k v)) ≤
      p.W * M_v * p.ballRadius := by
  classical
  let term : ι → Rect dV dK := fun i => Matrix.of (fun j c => ω i * v i j * (k i c - p.kBar c))
  have hsum_eq : pageCovRect p ω k v = ∑ i ∈ p.members, term i := by
    ext j c
    unfold pageCovRect pageFirstMomentCov
    simp only [Matrix.of_apply, Matrix.sum_apply, term]
  have htri : ∀ (S : Finset ι),
      Real.sqrt (frobSqRect (∑ i ∈ S, term i)) ≤ ∑ i ∈ S, Real.sqrt (frobSqRect (term i)) := by
    intro S
    induction S using Finset.induction_on with
    | empty =>
      simp only [Finset.sum_empty]
      have hz : frobSqRect (0 : Rect dV dK) = 0 := by unfold frobSqRect frobInner; simp
      rw [hz, Real.sqrt_zero]
    | @insert a S ha ih =>
      rw [Finset.sum_insert ha, Finset.sum_insert ha]
      exact (sqrt_frobSqRect_add_le (term a) (∑ i ∈ S, term i)).trans (by linarith)
  have hterm_le : ∀ i ∈ p.members, Real.sqrt (frobSqRect (term i)) ≤ ω i * M_v * p.ballRadius := by
    intro i hi
    have hfrob_eq : frobSqRect (term i) =
        (ω i) ^ 2 * normSq (v i) * normSq (vecSub (k i) p.kBar) := by
      unfold frobSqRect frobInner normSq vecSub term
      calc ∑ j : Fin dV, ∑ c : Fin dK,
            (ω i * v i j * (k i c - p.kBar c)) * (ω i * v i j * (k i c - p.kBar c))
          = ∑ j : Fin dV, ((ω i) ^ 2 * (v i j) ^ 2) * ∑ c : Fin dK, (k i c - p.kBar c) ^ 2 := by
            refine Finset.sum_congr rfl (fun j _ => ?_)
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl (fun c _ => by ring)
        _ = (∑ j : Fin dV, (ω i) ^ 2 * (v i j) ^ 2) * ∑ c : Fin dK, (k i c - p.kBar c) ^ 2 :=
            (Finset.sum_mul _ _ _).symm
        _ = (ω i) ^ 2 * (∑ j : Fin dV, (v i j) ^ 2) * ∑ c : Fin dK, (k i c - p.kBar c) ^ 2 := by
            rw [← Finset.mul_sum]
    have hω_nn : 0 ≤ ω i := le_of_lt (hp.prior_pos i hi)
    have hrad : Real.sqrt (normSq (vecSub (k i) p.kBar)) ≤ p.ballRadius := by
      calc Real.sqrt (normSq (vecSub (k i) p.kBar))
          ≤ Real.sqrt (p.ballRadius ^ 2) := Real.sqrt_le_sqrt (hp.ball_cover i hi)
        _ = p.ballRadius := Real.sqrt_sq hp.R_nonneg
    rw [hfrob_eq, Real.sqrt_mul (mul_nonneg (sq_nonneg _) (normSq_nonneg _)),
        Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hω_nn]
    calc ω i * Real.sqrt (normSq (v i)) * Real.sqrt (normSq (vecSub (k i) p.kBar))
        ≤ ω i * M_v * Real.sqrt (normSq (vecSub (k i) p.kBar)) := by
          gcongr; exact hv i hi
      _ ≤ ω i * M_v * p.ballRadius := by
          gcongr
  rw [hsum_eq]
  calc Real.sqrt (frobSqRect (∑ i ∈ p.members, term i))
      ≤ ∑ i ∈ p.members, Real.sqrt (frobSqRect (term i)) := htri p.members
    _ ≤ ∑ i ∈ p.members, ω i * M_v * p.ballRadius := Finset.sum_le_sum hterm_le
    _ = (∑ i ∈ p.members, ω i) * (M_v * p.ballRadius) := by
        rw [Finset.sum_mul]
        exact Finset.sum_congr rfl (fun i _ => by ring)
    _ = p.W * M_v * p.ballRadius := by rw [← hp.W_eq]; ring

/-! ### IV.3 Truncated SVD Factorization, Universal `1/√(r+1)` Tail Decay & Eckart–Young Optimality -/

/-- Left low-rank factor `B_S ∈ ℝ^{m × |S|}` of the SVD truncation keeping modes `S`. -/
noncomputable def svdTruncLeftFactor {m n : ℕ} (A : Rect m n) (S : Finset (Fin n)) :
    Matrix (Fin m) S ℝ :=
  fun r i => svdSingVal A i.1 * (svdLeftVec A i.1).ofLp r

/-- Right low-rank factor `A_S ∈ ℝ^{n × |S|}` of the SVD truncation keeping modes `S`. -/
noncomputable def svdTruncRightFactor {m n : ℕ} (A : Rect m n) (S : Finset (Fin n)) :
    Matrix (Fin n) S ℝ :=
  fun c i => (svdRightBasis A i.1).ofLp c

/-- Explicit factored SVD truncation `svdTruncateSet A S = B_S · A_Sᵀ ∈ ℝ^{m × n}` keeping
only singular components `i ∈ S`. -/
noncomputable def svdTruncateSet {m n : ℕ} (A : Rect m n) (S : Finset (Fin n)) : Rect m n :=
  svdTruncLeftFactor A S * (svdTruncRightFactor A S).transpose

/-- **Rank Bound of Factored SVD Truncation (`svdTruncateSet_rank_le`):** -/
theorem svdTruncateSet_rank_le {m n : ℕ} (A : Rect m n) (S : Finset (Fin n)) :
    (svdTruncateSet A S).rank ≤ S.card := by
  unfold svdTruncateSet
  have h1 : (svdTruncLeftFactor A S * (svdTruncRightFactor A S).transpose).rank ≤
      (svdTruncLeftFactor A S).rank := Matrix.rank_mul_le_left _ _
  have h2 : (svdTruncLeftFactor A S).rank ≤ Fintype.card S :=
    Matrix.rank_le_card_width (svdTruncLeftFactor A S)
  rw [Fintype.card_coe] at h2
  exact h1.trans h2

/-- Exact Euclidean action of `svdTruncateSet A S` on any vector `x : Vec n`. -/
theorem svdTruncateSet_toEuclideanLin {m n : ℕ} (A : Rect m n) (S : Finset (Fin n)) (x : Vec n) :
    (svdTruncateSet A S).toEuclideanLin x =
      ∑ i ∈ S, (svdSingVal A i * inner ℝ (svdRightBasis A i) x) • svdLeftVec A i := by
  ext r
  rw [toEuclideanLin_ofLp, Matrix.mulVec]
  unfold dotProduct
  have hsum_vec : (∑ i ∈ S, (svdSingVal A i * inner ℝ (svdRightBasis A i) x) • svdLeftVec A i).ofLp r =
      ∑ i ∈ S, svdSingVal A i * inner ℝ (svdRightBasis A i) x * (svdLeftVec A i).ofLp r := by
    have h1 : ∀ (T : Finset (Fin n)),
        (∑ i ∈ T, (svdSingVal A i * inner ℝ (svdRightBasis A i) x) • svdLeftVec A i).ofLp r =
        ∑ i ∈ T, svdSingVal A i * inner ℝ (svdRightBasis A i) x * (svdLeftVec A i).ofLp r := by
      intro T
      induction T using Finset.induction_on with
      | empty => simp
      | @insert a T ha ih =>
        rw [Finset.sum_insert ha, Finset.sum_insert ha]
        simp only [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul, ih]
    exact h1 S
  have hmul : ∀ c : Fin n,
      (svdTruncateSet A S) r c =
        ∑ i : S, svdSingVal A i.1 * (svdLeftVec A i.1).ofLp r * (svdRightBasis A i.1).ofLp c := by
    intro c
    unfold svdTruncateSet
    rw [Matrix.mul_apply]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    simp only [Matrix.transpose_apply, svdTruncLeftFactor, svdTruncRightFactor]
  rw [hsum_vec]
  calc ∑ c : Fin n, (svdTruncateSet A S) r c * x.ofLp c
      = ∑ c : Fin n, (∑ i : S, svdSingVal A i.1 * (svdLeftVec A i.1).ofLp r *
          (svdRightBasis A i.1).ofLp c) * x.ofLp c :=
        Finset.sum_congr rfl (fun c _ => by rw [hmul c])
    _ = ∑ c : Fin n, ∑ i : S, svdSingVal A i.1 * (svdLeftVec A i.1).ofLp r *
          ((svdRightBasis A i.1).ofLp c * x.ofLp c) := by
        refine Finset.sum_congr rfl (fun c _ => ?_)
        rw [Finset.sum_mul]
        exact Finset.sum_congr rfl (fun i _ => by ring)
    _ = ∑ i : S, ∑ c : Fin n, svdSingVal A i.1 * (svdLeftVec A i.1).ofLp r *
          ((svdRightBasis A i.1).ofLp c * x.ofLp c) := Finset.sum_comm
    _ = ∑ i : S, svdSingVal A i.1 * (svdLeftVec A i.1).ofLp r *
          inner ℝ (svdRightBasis A i.1) x := by
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [← Finset.mul_sum, EuclideanSpace.inner_eq_star_dotProduct]
        unfold dotProduct
        congr 1
        exact Finset.sum_congr rfl (fun c _ => by simp [mul_comm])
    _ = ∑ i ∈ S, svdSingVal A i * inner ℝ (svdRightBasis A i) x * (svdLeftVec A i).ofLp r := by
        rw [← Finset.sum_coe_sort S
          (fun i => svdSingVal A i * inner ℝ (svdRightBasis A i) x * (svdLeftVec A i).ofLp r)]
        exact Finset.sum_congr rfl (fun i _ => by ring)

/-- Exact residual operator action of `A - svdTruncateSet A S` keeps precisely the dropped modes `Sᶜ`. -/
theorem svdTruncateSet_residual_action {m n : ℕ} (A : Rect m n) (S : Finset (Fin n)) (x : Vec n) :
    (A - svdTruncateSet A S).toEuclideanLin x =
      ∑ i ∈ Sᶜ, (svdSingVal A i * inner ℝ (svdRightBasis A i) x) • svdLeftVec A i := by
  rw [map_sub, LinearMap.sub_apply, (rect_singular_system_exists A).2.2.2.1 x,
      svdTruncateSet_toEuclideanLin]
  have hsplit := (Finset.sum_add_sum_compl S
    (fun i => (svdSingVal A i * inner ℝ (svdRightBasis A i) x) • svdLeftVec A i)).symm
  rw [hsplit]
  abel

/-- **Exact Spectral Norm Bound on SVD Residual (`svdTruncateSet_residual_opNorm_le`):**
If every dropped singular value `i ∉ S` satisfies `σ_i(A) ≤ η` (`0 ≤ η`), then
`opNormRect (A - svdTruncateSet A S) ≤ η`. -/
theorem svdTruncateSet_residual_opNorm_le {m n : ℕ} (A : Rect m n) (S : Finset (Fin n))
    {η : ℝ} (hη : 0 ≤ η) (hdrop : ∀ i : Fin n, i ∉ S → svdSingVal A i ≤ η) :
    opNormRect (A - svdTruncateSet A S) ≤ η := by
  rw [opNormRect_le_iff hη]
  intro x
  rw [svdTruncateSet_residual_action]
  let coeff : Fin n → ℝ := fun i =>
    if i ∈ Sᶜ then svdSingVal A i * inner ℝ (svdRightBasis A i) x else 0
  have hsum_eq : ∑ i ∈ Sᶜ, (svdSingVal A i * inner ℝ (svdRightBasis A i) x) • svdLeftVec A i =
      ∑ i : Fin n, coeff i • svdLeftVec A i := by
    calc ∑ i ∈ Sᶜ, (svdSingVal A i * inner ℝ (svdRightBasis A i) x) • svdLeftVec A i
        = ∑ i ∈ Sᶜ, coeff i • svdLeftVec A i :=
          Finset.sum_congr rfl (fun i hi => by simp only [coeff, hi, ↓reduceIte])
      _ = ∑ i : Fin n, coeff i • svdLeftVec A i := by
          refine Finset.sum_subset (Finset.subset_univ Sᶜ) (fun i _ hi => ?_)
          simp only [coeff, hi, ↓reduceIte, zero_smul]
  have hnorm_sq : ‖∑ i : Fin n, coeff i • svdLeftVec A i‖ ^ 2 ≤
      ∑ i : Fin n, coeff i ^ 2 := by
    rw [← real_inner_self_eq_norm_sq, sum_inner]
    calc ∑ i : Fin n, inner ℝ (coeff i • svdLeftVec A i) (∑ j : Fin n, coeff j • svdLeftVec A j)
        = ∑ i : Fin n, ∑ j : Fin n,
            coeff i * coeff j * inner ℝ (svdLeftVec A i) (svdLeftVec A j) := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          rw [inner_sum]
          exact Finset.sum_congr rfl (fun j _ => by
            rw [inner_smul_left, inner_smul_right, conj_trivial]; ring)
      _ = ∑ i : Fin n, coeff i ^ 2 * inner ℝ (svdLeftVec A i) (svdLeftVec A i) := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          rw [Finset.sum_eq_single i]
          · ring
          · intro j _ hji; rw [svdLeftVec_inner A i j]; simp [Ne.symm hji]
          · intro h; exact absurd (Finset.mem_univ _) h
      _ ≤ ∑ i : Fin n, coeff i ^ 2 := by
          refine Finset.sum_le_sum (fun i _ => ?_)
          rw [svdLeftVec_inner A i i]
          split_ifs <;> nlinarith [sq_nonneg (coeff i)]
  have hcoeff_sq : ∑ i : Fin n, coeff i ^ 2 ≤ η ^ 2 * ‖x‖ ^ 2 := by
    have hparseval : ∑ i : Fin n, inner ℝ (svdRightBasis A i) x ^ 2 = ‖x‖ ^ 2 := by
      have hp := (svdRightBasis A).sum_sq_norm_inner_right x
      simpa [Real.norm_eq_abs, sq_abs] using hp
    calc ∑ i : Fin n, coeff i ^ 2
        ≤ ∑ i : Fin n, η ^ 2 * inner ℝ (svdRightBasis A i) x ^ 2 := by
          refine Finset.sum_le_sum (fun i _ => ?_)
          dsimp only [coeff]
          by_cases hc : i ∈ Sᶜ
          · simp only [hc, ↓reduceIte, mul_pow]
            have hle := hdrop i (Finset.mem_compl.mp hc)
            exact mul_le_mul_of_nonneg_right
              (pow_le_pow_left₀ (svdSingVal_nonneg A i) hle 2) (sq_nonneg _)
          · simp only [hc, ↓reduceIte, zero_pow (by norm_num : 2 ≠ 0)]
            positivity
      _ = η ^ 2 * ∑ i : Fin n, inner ℝ (svdRightBasis A i) x ^ 2 := (Finset.mul_sum _ _ _).symm
      _ = η ^ 2 * ‖x‖ ^ 2 := by rw [hparseval]
  rw [hsum_eq]
  have hle_sq : ‖∑ i : Fin n, coeff i • svdLeftVec A i‖ ^ 2 ≤ (η * ‖x‖) ^ 2 := by
    rw [mul_pow]; exact hnorm_sq.trans hcoeff_sq
  nlinarith [norm_nonneg (∑ i : Fin n, coeff i • svdLeftVec A i), mul_nonneg hη (norm_nonneg x)]

/-- Exact Parseval identity for SVD singular values: `∑_i σ_i(A)² = ‖A‖_F²`. -/
theorem sum_svdSingVal_sq_eq_frobSqRect {m n : ℕ} (A : Rect m n) :
    ∑ i : Fin n, svdSingVal A i ^ 2 = frobSqRect A := by
  rw [← sum_norm_sq_orthonormalBasis_eq_frobSqRect A (svdRightBasis A)]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [svdSingVal_eq_norm A i]

/-- **Universal Spectral-Tail Decay (`topR_svd_tail_le_frob_div_sqrt`):**
For EVERY matrix `A ∈ ℝ^{m × n}` and EVERY rank budget `r : ℕ`, threshold selection
`S = {i | σ_i(A) > ‖A‖_F / √(r + 1)}` yields a singular-mode subset of cardinality `|S| ≤ r`
(hence `(svdTruncateSet A S).rank ≤ r`) whose residual spectral norm decays at least as
`‖A‖_F / √(r + 1)` (while retaining the `r` leading singular modes attains the Eckart–Young lower bound). -/
theorem topR_svd_tail_le_frob_div_sqrt {m n : ℕ} (A : Rect m n) (r : ℕ) :
    ∃ S : Finset (Fin n), S.card ≤ r ∧
      (svdTruncateSet A S).rank ≤ r ∧
      opNormRect (A - svdTruncateSet A S) ≤
        Real.sqrt (frobSqRect A) / Real.sqrt ((r + 1 : ℕ) : ℝ) := by
  classical
  set η : ℝ := Real.sqrt (frobSqRect A) / Real.sqrt ((r + 1 : ℕ) : ℝ)
  have hη_nn : 0 ≤ η := by positivity
  let S : Finset (Fin n) := Finset.univ.filter (fun i => η < svdSingVal A i)
  have hS_card : S.card ≤ r := by
    by_contra hgt
    push Not at hgt
    have hr1 : r + 1 ≤ S.card := hgt
    have hη_sq : η ^ 2 = frobSqRect A / ((r + 1 : ℕ) : ℝ) := by
      dsimp only [η]
      rw [div_pow, Real.sq_sqrt (frobSqRect_nonneg A), Real.sq_sqrt (by positivity)]
    have hsum_gt : (S.card : ℝ) * η ^ 2 < ∑ i ∈ S, svdSingVal A i ^ 2 := by
      have hne : S.Nonempty := Finset.card_pos.mp (by omega)
      have hlt : ∑ _i ∈ S, η ^ 2 < ∑ i ∈ S, svdSingVal A i ^ 2 := by
        refine Finset.sum_lt_sum_of_nonempty hne (fun i hi => ?_)
        have hgi : η < svdSingVal A i := (Finset.mem_filter.mp hi).2
        nlinarith [svdSingVal_nonneg A i]
      simpa using hlt
    have hsum_le : ∑ i ∈ S, svdSingVal A i ^ 2 ≤ frobSqRect A := by
      rw [← sum_svdSingVal_sq_eq_frobSqRect A]
      exact Finset.sum_le_univ_sum_of_nonneg (fun i => sq_nonneg _)
    have hr1_cast : ((r + 1 : ℕ) : ℝ) ≤ (S.card : ℝ) := Nat.cast_le.mpr hr1
    have hr1_pos : (0 : ℝ) < ((r + 1 : ℕ) : ℝ) := by positivity
    have hge_frob : frobSqRect A ≤ (S.card : ℝ) * η ^ 2 := by
      rw [hη_sq]
      calc frobSqRect A = ((r + 1 : ℕ) : ℝ) * (frobSqRect A / ((r + 1 : ℕ) : ℝ)) := by
            field_simp [ne_of_gt hr1_pos]
        _ ≤ (S.card : ℝ) * (frobSqRect A / ((r + 1 : ℕ) : ℝ)) :=
            mul_le_mul_of_nonneg_right hr1_cast (div_nonneg (frobSqRect_nonneg A) (le_of_lt hr1_pos))
    linarith
  have hdrop : ∀ i : Fin n, i ∉ S → svdSingVal A i ≤ η := by
    intro i hi
    simp only [S, Finset.mem_filter, Finset.mem_univ, true_and, not_lt] at hi
    exact hi
  exact ⟨S, hS_card, (svdTruncateSet_rank_le A S).trans hS_card,
    svdTruncateSet_residual_opNorm_le A S hη_nn hdrop⟩

/-- Every SVD mode-subset truncation `svdTruncateSet A S` with `S.card ≤ r` admits explicit
zero-padded rectangular factors `B : Rect m r` and `Af : Rect n r` satisfying
`B * Afᵀ = svdTruncateSet A S`. -/
theorem svdTruncateSet_exists_rect_factors {m n r : ℕ} (A : Rect m n) (S : Finset (Fin n))
    (hcard : S.card ≤ r) :
    ∃ (B : Rect m r) (Af : Rect n r), B * Af.transpose = svdTruncateSet A S := by
  let e : S ≃ Fin S.card := S.equivFin
  let B : Rect m r := fun row t =>
    if h : t.val < S.card then
      svdTruncLeftFactor A S row (e.symm ⟨t.val, h⟩)
    else 0
  let Af : Rect n r := fun col t =>
    if h : t.val < S.card then
      svdTruncRightFactor A S col (e.symm ⟨t.val, h⟩)
    else 0
  refine ⟨B, Af, ?_⟩
  ext row col
  unfold svdTruncateSet
  rw [Matrix.mul_apply, Matrix.mul_apply]
  have hsplit : ∑ t : Fin r, B row t * Af.transpose t col =
      ∑ t ∈ Finset.univ.filter (fun t : Fin r => t.val < S.card),
        B row t * Af.transpose t col := by
    symm
    refine Finset.sum_subset (Finset.filter_subset _ _) (fun t _ ht => ?_)
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at ht
    simp [B, ht]
  rw [hsplit]
  refine Finset.sum_bij (fun t ht => e.symm ⟨t.val, (Finset.mem_filter.mp ht).2⟩) ?_ ?_ ?_ ?_
  · intro _ _; exact Finset.mem_univ _
  · intro t1 _ t2 _ heq
    exact Fin.ext (Fin.mk.inj (e.symm.injective heq))
  · intro s _
    have hlt : (e s).val < r := lt_of_lt_of_le (e s).isLt hcard
    refine ⟨⟨(e s).val, hlt⟩, ?_, ?_⟩
    · simp [(e s).isLt]
    · exact e.symm_apply_apply s
  · intro t ht
    have hlt : t.val < S.card := (Finset.mem_filter.mp ht).2
    simp only [Matrix.transpose_apply]
    simp [B, Af, hlt]

/-- **Existence of Certified Rank-`r` Page Covariance Factors (`page_lowRank_svd_factors_exist`):**
Composing `pageFirstMomentCov_frob_le`, `topR_svd_tail_le_frob_div_sqrt`, and
`svdTruncateSet_exists_rect_factors`: for EVERY valid page `p`, payload bound `M_v ≥ 0`, and rank
budget `r : ℕ`, there exist explicit rectangular factors `B : Rect dV r` and `Af : Rect dK r`
achieving spectral truncation residual `opNormRect (C_p - B A_fᵀ) ≤ W_p M_v R_p / √(r + 1)`. -/
theorem page_lowRank_svd_factors_exist {ι : Type*} {dK dV : ℕ}
    {p : SemanticPage ι dK dV} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) {M_v : ℝ} (hMv : 0 ≤ M_v)
    (hv : ∀ i ∈ p.members, Real.sqrt (normSq (v i)) ≤ M_v) (r : ℕ) :
    ∃ (B : Rect dV r) (Af : Rect dK r),
      opNormRect (pageCovRect p ω k v - B * Af.transpose) ≤
        p.W * M_v * p.ballRadius / Real.sqrt ((r + 1 : ℕ) : ℝ) := by
  obtain ⟨S, hScard, _, htail⟩ := topR_svd_tail_le_frob_div_sqrt (pageCovRect p ω k v) r
  obtain ⟨B, Af, hfac⟩ := svdTruncateSet_exists_rect_factors (pageCovRect p ω k v) S hScard
  refine ⟨B, Af, ?_⟩
  rw [hfac]
  exact htail.trans (div_le_div_of_nonneg_right (pageFirstMomentCov_frob_le hp hMv hv) (Real.sqrt_nonneg _))

/-- **Eckart–Young Spectral Optimality Lower Bound (`eckart_young_spectral_lower`):**
If `A ∈ ℝ^{m × n}` has `r + 1` singular values `≥ σ_min` (`0 ≤ σ_min`), then EVERY matrix
`Ctilde ∈ ℝ^{m × n}` of rank `≤ r` satisfies `σ_min ≤ opNormRect (A - Ctilde)`.
Thus retaining the `r` leading SVD modes is provably spectral-norm optimal among ALL rank-`≤ r`
factorizations! -/
theorem eckart_young_spectral_lower {m n r : ℕ} (A Ctilde : Rect m n)
    (T : Finset (Fin n)) (hT_card : T.card = r + 1)
    {σ_min : ℝ} (hσ_nn : 0 ≤ σ_min)
    (hT_sv : ∀ i ∈ T, σ_min ≤ svdSingVal A i)
    (hrank : Ctilde.rank ≤ r) :
    σ_min ≤ opNormRect (A - Ctilde) := by
  let W : Submodule ℝ (Vec n) := Submodule.span ℝ (Set.image (svdRightBasis A) (T : Set (Fin n)))
  let K : Submodule ℝ (Vec n) := LinearMap.ker Ctilde.toEuclideanLin
  have hK_dim : n - r ≤ Module.finrank ℝ K := by
    have hrn := LinearMap.finrank_range_add_finrank_ker Ctilde.toEuclideanLin
    rw [finrank_range_toEuclideanLin_eq_rank, finrank_euclideanSpace_fin] at hrn
    change n - r ≤ Module.finrank ℝ (LinearMap.ker Ctilde.toEuclideanLin)
    omega
  have hW_dim : Module.finrank ℝ W = r + 1 := by
    have hli : LinearIndependent ℝ (fun t : T => svdRightBasis A t.1) :=
      ((svdRightBasis A).orthonormal.linearIndependent).comp Subtype.val Subtype.val_injective
    have hrange : Set.range (fun t : T => svdRightBasis A t.1) =
        Set.image (svdRightBasis A) (T : Set (Fin n)) := by
      ext v; simp
    change Module.finrank ℝ (Submodule.span ℝ (Set.image (svdRightBasis A) (T : Set (Fin n)))) = r + 1
    rw [← hrange, finrank_span_eq_card hli, Fintype.card_coe, hT_card]
  have hsup_le : Module.finrank ℝ (W ⊔ K : Submodule ℝ (Vec n)) ≤ n := by
    calc Module.finrank ℝ (W ⊔ K : Submodule ℝ (Vec n))
        ≤ Module.finrank ℝ (Vec n) := Submodule.finrank_le _
      _ = n := finrank_euclideanSpace_fin
  have hinf_pos : 0 < Module.finrank ℝ (W ⊓ K : Submodule ℝ (Vec n)) := by
    have hmod := Submodule.finrank_sup_add_finrank_inf_eq W K
    have hr_lt_n : r + 1 ≤ n := by
      calc r + 1 = T.card := hT_card.symm
        _ ≤ Fintype.card (Fin n) := Finset.card_le_univ T
        _ = n := Fintype.card_fin n
    omega
  have hinf_nt : Nontrivial (W ⊓ K : Submodule ℝ (Vec n)) :=
    Module.nontrivial_of_finrank_pos hinf_pos
  obtain ⟨⟨x, hx⟩, hx0⟩ := exists_ne (0 : (W ⊓ K : Submodule ℝ (Vec n)))
  have hx_ne : x ≠ 0 := fun h => hx0 (Subtype.ext h)
  have hx_norm_pos : 0 < ‖x‖ := norm_pos_iff.mpr hx_ne
  have hxW : x ∈ W := hx.1
  have hxK : x ∈ K := hx.2
  have hCx : Ctilde.toEuclideanLin x = 0 := LinearMap.mem_ker.mp hxK
  -- Since x ∈ span{v_i | i ∈ T}, inner(v_j, x) = 0 for all j ∉ T
  have horth_out : ∀ j : Fin n, j ∉ T → inner ℝ (svdRightBasis A j) x = 0 := by
    intro j hj
    have hspan : ∀ y : Vec n, y ∈ Submodule.span ℝ (Set.image (svdRightBasis A) (T : Set (Fin n))) →
        inner ℝ (svdRightBasis A j) y = 0 := by
      intro y hy
      induction hy using Submodule.span_induction with
      | mem z hz =>
        obtain ⟨i, hiT, rfl⟩ := hz
        have hne : j ≠ i := fun heq => hj (heq ▸ hiT)
        exact (svdRightBasis A).orthonormal.2 hne
      | zero => simp
      | add z w _ _ ihz ihw => rw [inner_add_right, ihz, ihw, add_zero]
      | smul c z _ ihz => rw [inner_smul_right, ihz, mul_zero]
    exact hspan x hxW
  -- Exact norm² of A x = ∑_i σ_i² ⟨v_i, x⟩² directly via SVD expansion!
  have hAx_sq : ‖A.toEuclideanLin x‖ ^ 2 = ∑ i : Fin n, svdSingVal A i ^ 2 * inner ℝ (svdRightBasis A i) x ^ 2 := by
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
  have hnorm_x_sq : ‖x‖ ^ 2 = ∑ i : Fin n, inner ℝ (svdRightBasis A i) x ^ 2 := by
    have hp := (svdRightBasis A).sum_sq_norm_inner_right x
    simpa [Real.norm_eq_abs, sq_abs] using hp.symm
  have hAx_ge_sq : (σ_min * ‖x‖) ^ 2 ≤ ‖A.toEuclideanLin x‖ ^ 2 := by
    rw [mul_pow, hnorm_x_sq, Finset.mul_sum, hAx_sq]
    refine Finset.sum_le_sum (fun i _ => ?_)
    by_cases hi : i ∈ T
    · exact mul_le_mul_of_nonneg_right
        (pow_le_pow_left₀ hσ_nn (hT_sv i hi) 2) (sq_nonneg _)
    · rw [horth_out i hi]; simp
  have hAx_ge : σ_min * ‖x‖ ≤ ‖A.toEuclideanLin x‖ := by
    nlinarith [norm_nonneg (A.toEuclideanLin x), mul_nonneg hσ_nn (norm_nonneg x)]
  have hdiff : (A - Ctilde).toEuclideanLin x = A.toEuclideanLin x := by
    rw [map_sub, LinearMap.sub_apply, hCx, sub_zero]
  have hle := opNormRect_mulVec_le (A - Ctilde) x
  rw [hdiff] at hle
  nlinarith

/-! ### IV.4 Certified Low-Rank Page Moments & Normalized Multi-Page Retrieval Certificate -/

/-- Factored low-rank first-order page approximation
`A_p^{(1, r)}(q) = exp(m_c) · (V_p + τ · B_p (A_pᵀ q))` (never materializing `dV × dK`;
`O((r + 1)(dK + dV))` scalar ops overall under shared intermediate evaluation, including centroid
score and `vSum`, and `O(r (dK + dV))` for the factored covariance-vector product `B_p (A_pᵀ q)`). -/
noncomputable def pageLowRankFirstOrderApprox {ι : Type*} {dK dV r : ℕ}
    (p : SemanticPage ι dK dV) (B : Rect dV r) (Af : Rect dK r) (τ : ℝ) (q : Fin dK → ℝ) :
    Fin dV → ℝ :=
  fun j => Real.exp (pageCentroidScore τ q p) *
    (p.vSum j + τ * (B.mulVec (Af.transpose.mulVec q)) j)

/-- Exact associativity verifying that factored application `B (A_fᵀ q)` equals
dense matrix application `(B A_fᵀ) q`. -/
theorem lowRank_factor_apply_assoc {dK dV r : ℕ}
    (B : Rect dV r) (Af : Rect dK r) (q : Fin dK → ℝ) :
    B.mulVec (Af.transpose.mulVec q) = (B * Af.transpose).mulVec q :=
  Matrix.mulVec_mulVec q B Af.transpose

/-- **Certified Low-Rank First-Order Page Error (`page_lowRankFirstOrder_cert`):**
For ANY valid page `p` and ANY rank-`r` factorisation `(B, A_f)` with certified spectral residual
`opNormRect (C_p - B A_fᵀ) ≤ η_r` (`0 ≤ η_r`):
`‖A_p^{exact}(q) - A_p^{(1, r)}(q)‖₂ ≤ exp(m_c) · (W_p M_v (cosh Δ - 1) + τ ‖q‖₂ η_r)`! -/
theorem page_lowRankFirstOrder_cert {ι : Type*} {dK dV r : ℕ}
    {p : SemanticPage ι dK dV} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) {τ M_v η_r : ℝ} (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v)
    (hv : ∀ i ∈ p.members, Real.sqrt (normSq (v i)) ≤ M_v)
    (B : Rect dV r) (Af : Rect dK r)
    (hspec : opNormRect (pageCovRect p ω k v - B * Af.transpose) ≤ η_r)
    (q : Fin dK → ℝ) :
    let m_c := pageCentroidScore τ q p
    let Δ := τ * Real.sqrt (normSq q) * p.ballRadius
    Real.sqrt (normSq (vecSub
      (pageExactValueContrib p τ q ω k v)
      (pageLowRankFirstOrderApprox p B Af τ q))) ≤
      Real.exp m_c * (p.W * M_v * ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1) +
        τ * Real.sqrt (normSq q) * η_r) := by
  dsimp only
  have hη : 0 ≤ η_r := (opNormRect_nonneg _).trans hspec
  set m_c := pageCentroidScore τ q p
  set Δ := τ * Real.sqrt (normSq q) * p.ballRadius
  have h1 := (page_firstOrderApprox_sharp_cosh_cert hp hτ hMv hv q).1
  have hdecomp : vecSub (pageExactValueContrib p τ q ω k v) (pageLowRankFirstOrderApprox p B Af τ q) =
      vecAdd
        (vecSub (pageExactValueContrib p τ q ω k v) (pageFirstOrderApprox p τ q ω k v))
        (vecSub (pageFirstOrderApprox p τ q ω k v) (pageLowRankFirstOrderApprox p B Af τ q)) := by
    funext j; unfold vecSub vecAdd; ring
  have htri : Real.sqrt (normSq (vecSub (pageExactValueContrib p τ q ω k v)
        (pageLowRankFirstOrderApprox p B Af τ q))) ≤
      Real.sqrt (normSq (vecSub (pageExactValueContrib p τ q ω k v) (pageFirstOrderApprox p τ q ω k v))) +
      Real.sqrt (normSq (vecSub (pageFirstOrderApprox p τ q ω k v) (pageLowRankFirstOrderApprox p B Af τ q))) := by
    rw [hdecomp]; exact sqrt_normSq_add_le _ _
  let qVec : Vec dK := (EuclideanSpace.equiv (Fin dK) ℝ).symm q
  let resVec : Vec dV := (pageCovRect p ω k v - B * Af.transpose).toEuclideanLin qVec
  have hq_norm : ‖qVec‖ = Real.sqrt (normSq q) := by
    have hsq : ‖qVec‖ ^ 2 = normSq q := by
      rw [EuclideanSpace.norm_sq_eq]; unfold normSq
      exact Finset.sum_congr rfl (fun c _ => by simp [qVec, Real.norm_eq_abs, sq])
    rw [← hsq, Real.sqrt_sq (norm_nonneg _)]
  have hdiff_coord : ∀ j : Fin dV,
      vecSub (pageFirstOrderApprox p τ q ω k v) (pageLowRankFirstOrderApprox p B Af τ q) j =
        (Real.exp m_c * τ) * resVec.ofLp j := by
    intro j
    unfold vecSub pageFirstOrderApprox pageLowRankFirstOrderApprox
    rw [pageFirstMomentApply_eq_cov_mul, lowRank_factor_apply_assoc]
    have hrv : resVec.ofLp j =
        vecDot (pageFirstMomentCov p ω k v j) q - (B * Af.transpose).mulVec q j := by
      dsimp only [resVec]
      rw [toEuclideanLin_ofLp, Matrix.sub_mulVec]
      simp only [Pi.sub_apply, Matrix.mulVec, dotProduct, vecDot, pageCovRect, Matrix.of_apply, qVec]
      rfl
    rw [hrv]
    dsimp only [m_c]
    ring
  have hres_norm : Real.sqrt (normSq (vecSub (pageFirstOrderApprox p τ q ω k v)
      (pageLowRankFirstOrderApprox p B Af τ q))) ≤ Real.exp m_c * τ * (η_r * Real.sqrt (normSq q)) := by
    have hnsq : normSq (vecSub (pageFirstOrderApprox p τ q ω k v)
        (pageLowRankFirstOrderApprox p B Af τ q)) =
        (Real.exp m_c * τ) ^ 2 * ‖resVec‖ ^ 2 := by
      unfold normSq
      simp_rw [hdiff_coord, mul_pow]
      rw [← Finset.mul_sum, EuclideanSpace.norm_sq_eq]
      congr 1
      exact Finset.sum_congr rfl (fun j _ => by simp [Real.norm_eq_abs, sq])
    rw [hnsq, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (mul_nonneg (le_of_lt (Real.exp_pos m_c)) hτ),
        Real.sqrt_sq (norm_nonneg _)]
    have hmv : ‖resVec‖ ≤ η_r * Real.sqrt (normSq q) := by
      rw [← hq_norm]
      exact (opNormRect_le_iff hη).mp hspec qVec
    exact mul_le_mul_of_nonneg_left hmv (mul_nonneg (le_of_lt (Real.exp_pos m_c)) hτ)
  calc Real.sqrt (normSq (vecSub (pageExactValueContrib p τ q ω k v)
          (pageLowRankFirstOrderApprox p B Af τ q)))
      ≤ Real.sqrt (normSq (vecSub (pageExactValueContrib p τ q ω k v) (pageFirstOrderApprox p τ q ω k v))) +
        Real.sqrt (normSq (vecSub (pageFirstOrderApprox p τ q ω k v) (pageLowRankFirstOrderApprox p B Af τ q))) := htri
    _ ≤ p.W * M_v * Real.exp m_c * ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1) +
        Real.exp m_c * τ * (η_r * Real.sqrt (normSq q)) := add_le_add h1 hres_norm
    _ = Real.exp m_c * (p.W * M_v * ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1) +
        τ * Real.sqrt (normSq q) * η_r) := by ring

/-- Exact Jensen denominator for first-order / low-rank multi-page retrieval:
`Z^{(1)}(opened) = u + ∑_{c ∈ opened} Z_c^{exact} + ∑_{c ∉ opened} W_c exp(m_c)`.
Requires ZERO covariance storage! -/
noncomputable def lowRankPagedZ {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (u τ : ℝ) (q : Fin dK → ℝ) : ℝ :=
  u + (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j))) +
    ∑ c ∈ pages \ opened, (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c))

/-- Normalized multi-page low-rank first-order retrieval output `y^{(1, r)}(opened)`:
evaluates opened pages exactly and unopened pages via factored moments `(B c, Af c)`
(`O((r + 1)(dK + dV))` per unopened page under shared intermediate evaluation). -/
noncomputable def lowRankPagedRetrieval {ι P : Type*} [DecidableEq P] {dK dV r : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (B : P → Rect dV r) (Af : P → Rect dK r)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ)
    (u τ : ℝ) (q : Fin dK → ℝ) : Fin dV → ℝ :=
  let Z := lowRankPagedZ pages opened pageOf ω k u τ q
  fun j =>
    ((∑ c ∈ opened, pageExactValueContrib (pageOf c) τ q ω k v j) +
      ∑ c ∈ pages \ opened, pageLowRankFirstOrderApprox (pageOf c) (B c) (Af c) τ q j) / Z

/-- Computable certified second-order `cosh` remainder sum across unopened pages. -/
noncomputable def lowRankPagedCoshTail {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (τ : ℝ) (q : Fin dK → ℝ) : ℝ :=
  ∑ c ∈ pages \ opened,
    let Δ := τ * Real.sqrt (normSq q) * (pageOf c).ballRadius
    (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c)) *
      ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1)

/-- Computable certified low-rank spectral-truncation remainder sum across unopened pages. -/
noncomputable def lowRankPagedSpecTail {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (η : P → ℝ) (τ : ℝ) (q : Fin dK → ℝ) : ℝ :=
  ∑ c ∈ pages \ opened, Real.exp (pageCentroidScore τ q (pageOf c)) * η c

/-- Exact recovery when all pages are opened (`lowRankPagedRetrieval_full_exact`). -/
theorem lowRankPagedRetrieval_full_exact {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV r : ℕ} {Rset : Finset ι} {pages : Finset P} {pageOf : P → SemanticPage ι dK dV}
    (B : P → Rect dV r) (Af : P → Rect dK r)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ)
    (u τ : ℝ) (q : Fin dK → ℝ)
    (hcover : pages.biUnion (fun c => (pageOf c).members) = Rset)
    (hdisj : Set.PairwiseDisjoint (pages : Set P) (fun c => (pageOf c).members)) :
    lowRankPagedRetrieval pages pages pageOf B Af ω k v u τ q =
      visibleDenseRetrieval Rset u ω (fun j => τ * vecDot q (k j)) v := by
  funext j
  unfold lowRankPagedRetrieval lowRankPagedZ visibleDenseRetrieval visibleDenseZ pageExactValueContrib
  simp only [Finset.sdiff_self, Finset.sum_empty, add_zero]
  have hZ : ∑ c ∈ pages, ∑ i ∈ (pageOf c).members, ω i * Real.exp (τ * vecDot q (k i)) =
      ∑ i ∈ Rset, ω i * Real.exp (τ * vecDot q (k i)) := by
    rw [← hcover, Finset.sum_biUnion hdisj]
  have hA : ∑ c ∈ pages, ∑ i ∈ (pageOf c).members, ω i * Real.exp (τ * vecDot q (k i)) * v i j =
      ∑ i ∈ Rset, ω i * Real.exp (τ * vecDot q (k i)) * v i j := by
    rw [← hcover, Finset.sum_biUnion hdisj]
  rw [hZ, hA]

/-- **FLAGSHIP END-TO-END NORMALIZED LOW-RANK PAGED RETRIEVAL CERTIFICATE
(`paged_lowRankFirstOrder_retrieval_cert`):**
For ANY disjoint page partition covering `Rset`, ANY opened page subset `opened ⊆ pages`, and ANY
rank-`r` factored page covariances `(B c, Af c)` with certified spectral residuals `η c`:
1. `0 < Z^{(1)}(opened) ≤ Z^{exact}` (exact Jensen denominator bound with zero covariance cost),
2. `‖y^{(1, r)}(opened) - y^{exact}‖₂ ≤ (2 M_v E_{cosh}(opened) + τ ‖q‖₂ E_η(opened)) / Z^{(1)}(opened)`!
Notice that the low-rank spectral residual `τ ‖q‖₂ E_η` enters with coefficient **`1×`** (not `2×`),
because the denominator `Z^{(1)}` is completely invariant to covariance truncation! -/
theorem paged_lowRankFirstOrder_retrieval_cert {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV r : ℕ} {Rset : Finset ι} {pages opened : Finset P}
    {pageOf : P → SemanticPage ι dK dV}
    {B : P → Rect dV r} {Af : P → Rect dK r} {η : P → ℝ}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {u τ M_v : ℝ} (q : Fin dK → ℝ)
    (hcover : pages.biUnion (fun c => (pageOf c).members) = Rset)
    (hdisj : Set.PairwiseDisjoint (pages : Set P) (fun c => (pageOf c).members))
    (hsub : opened ⊆ pages)
    (hvalid : ∀ c ∈ pages, PageValid (pageOf c) ω k v)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v)
    (hv : ∀ i ∈ Rset, Real.sqrt (normSq (v i)) ≤ M_v)
    (hspec : ∀ c ∈ pages \ opened,
      opNormRect (pageCovRect (pageOf c) ω k v - B c * (Af c).transpose) ≤ η c) :
    0 < lowRankPagedZ pages opened pageOf ω k u τ q ∧
    lowRankPagedZ pages opened pageOf ω k u τ q ≤
      visibleDenseZ Rset u ω (fun i => τ * vecDot q (k i)) ∧
    Real.sqrt (normSq (vecSub
      (lowRankPagedRetrieval pages opened pageOf B Af ω k v u τ q)
      (visibleDenseRetrieval Rset u ω (fun i => τ * vecDot q (k i)) v))) ≤
      (2 * M_v * lowRankPagedCoshTail pages opened pageOf τ q +
        τ * Real.sqrt (normSq q) * lowRankPagedSpecTail pages opened pageOf η τ q) /
        lowRankPagedZ pages opened pageOf ω k u τ q := by
  have hmemR : ∀ c ∈ pages, ∀ i ∈ (pageOf c).members, i ∈ Rset := by
    intro c hc i hi
    rw [← hcover]; exact Finset.mem_biUnion.mpr ⟨c, hc, hi⟩
  have hpart_split : ∀ (f : ι → ℝ),
      ∑ i ∈ Rset, f i =
        (∑ c ∈ opened, ∑ i ∈ (pageOf c).members, f i) +
        (∑ c ∈ pages \ opened, ∑ i ∈ (pageOf c).members, f i) := by
    intro f
    rw [← hcover, Finset.sum_biUnion hdisj, ← Finset.sum_sdiff hsub, add_comm]
  -- Per-page denominator Jensen + sharp cosh bound:
  -- 0 ≤ Z_c^{exact} - W_c exp(m_c) ≤ W_c exp(m_c) (cosh Δ_c - 1)
  have hpage_Z : ∀ c ∈ pages \ opened,
      let p := pageOf c
      let m_c := pageCentroidScore τ q p
      let Δ := τ * Real.sqrt (normSq q) * p.ballRadius
      0 ≤ (∑ i ∈ p.members, ω i * Real.exp (τ * vecDot q (k i))) - p.W * Real.exp m_c ∧
      (∑ i ∈ p.members, ω i * Real.exp (τ * vecDot q (k i))) - p.W * Real.exp m_c ≤
        p.W * Real.exp m_c * ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1) := by
    intro c hc
    have hcp : c ∈ pages := (Finset.mem_sdiff.mp hc).1
    have hp := hvalid c hcp
    dsimp only
    set p := pageOf c
    set m_c := pageCentroidScore τ q p
    set Δ := τ * Real.sqrt (normSq q) * p.ballRadius
    -- Apply sharp cosh page bound on 1D constant payload `v1 = 1` via 1D auxiliary page `p1`!
    let v1 : ι → Fin 1 → ℝ := fun _ _ => 1
    let p1 : SemanticPage ι dK 1 :=
      { members := p.members, W := p.W, kBar := p.kBar, vSum := fun _ => p.W,
        kLo := p.kLo, kHi := p.kHi, ballRadius := p.ballRadius }
    have hp1 : PageValid p1 ω k v1 :=
      { prior_pos := hp.prior_pos
        W_eq := hp.W_eq
        W_pos := hp.W_pos
        kBar_eq := hp.kBar_eq
        vSum_eq := fun _ => by simp [p1, v1, hp.W_eq]
        box_cover := hp.box_cover
        R_nonneg := hp.R_nonneg
        ball_cover := hp.ball_cover }
    have hv1 : ∀ i ∈ p1.members, Real.sqrt (normSq (v1 i)) ≤ 1 := by
      intro i _; unfold normSq v1; simp
    have hcosh1 := (page_firstOrderApprox_sharp_cosh_cert hp1 hτ (by norm_num : (0 : ℝ) ≤ 1) hv1 q).1
    have hzero_mean : pageFirstMomentApply p1 q ω k v1 0 = 0 := by
      unfold pageFirstMomentApply vecDot vecSub v1
      have hsub_s : ∑ i ∈ p1.members, ω i * (∑ d : Fin dK, q d * (k i d - p1.kBar d)) * 1 =
          ∑ d : Fin dK, q d * ((∑ i ∈ p1.members, ω i * k i d) - p1.W * p1.kBar d) := by
        calc ∑ i ∈ p1.members, ω i * (∑ d : Fin dK, q d * (k i d - p1.kBar d)) * 1
            = ∑ i ∈ p1.members, ∑ d : Fin dK, q d * (ω i * k i d - ω i * p1.kBar d) := by
              refine Finset.sum_congr rfl (fun i _ => ?_)
              rw [mul_one, Finset.mul_sum]
              exact Finset.sum_congr rfl (fun d _ => by ring)
          _ = ∑ d : Fin dK, ∑ i ∈ p1.members, q d * (ω i * k i d - ω i * p1.kBar d) := Finset.sum_comm
          _ = ∑ d : Fin dK, q d * ((∑ i ∈ p1.members, ω i * k i d) - p1.W * p1.kBar d) := by
              refine Finset.sum_congr rfl (fun d _ => ?_)
              rw [← Finset.mul_sum, Finset.sum_sub_distrib, ← Finset.sum_mul, ← hp1.W_eq]
      rw [hsub_s]
      refine Finset.sum_eq_zero (fun d _ => ?_)
      rw [hp1.kBar_eq d, sub_self, mul_zero]
    have hex1 : pageExactValueContrib p1 τ q ω k v1 0 =
        ∑ i ∈ p.members, ω i * Real.exp (τ * vecDot q (k i)) := by
      unfold pageExactValueContrib v1; simp [p1]
    have hap1 : pageFirstOrderApprox p1 τ q ω k v1 0 = p.W * Real.exp m_c := by
      unfold pageFirstOrderApprox
      rw [hzero_mean]
      have hmc1 : pageCentroidScore τ q p1 = m_c := rfl
      rw [hmc1]
      simp only [p1, mul_zero, add_zero]; ring
    have hdiff_nn : 0 ≤ (∑ i ∈ p.members, ω i * Real.exp (τ * vecDot q (k i))) - p.W * Real.exp m_c := by
      have hterm_ge : ∀ i ∈ p.members,
          ω i * Real.exp m_c * (1 + τ * vecDot q (vecSub (k i) p.kBar)) ≤
            ω i * Real.exp (τ * vecDot q (k i)) := by
        intro i hi
        have hscore : τ * vecDot q (k i) = m_c + τ * vecDot q (vecSub (k i) p.kBar) := by
          unfold m_c pageCentroidScore vecDot vecSub
          have hs : ∑ d : Fin dK, q d * (k i d - p.kBar d) =
              (∑ d : Fin dK, q d * k i d) - ∑ d : Fin dK, q d * p.kBar d := by
            rw [← Finset.sum_sub_distrib]
            exact Finset.sum_congr rfl (fun d _ => by ring)
          rw [hs]; ring
        rw [hscore, Real.exp_add]
        have h1t := Real.add_one_le_exp (τ * vecDot q (vecSub (k i) p.kBar))
        have hw_pos : 0 ≤ ω i * Real.exp m_c :=
          mul_nonneg (le_of_lt (hp.prior_pos i hi)) (le_of_lt (Real.exp_pos m_c))
        nlinarith
      have hsum_ge := Finset.sum_le_sum hterm_ge
      have hlhs : ∑ i ∈ p.members, ω i * Real.exp m_c * (1 + τ * vecDot q (vecSub (k i) p.kBar)) =
          p.W * Real.exp m_c := by
        calc ∑ i ∈ p.members, ω i * Real.exp m_c * (1 + τ * vecDot q (vecSub (k i) p.kBar))
            = (∑ i ∈ p.members, ω i) * Real.exp m_c +
              Real.exp m_c * τ * (∑ i ∈ p1.members, ω i * vecDot q (vecSub (k i) p1.kBar) * 1) := by
              rw [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
              exact Finset.sum_congr rfl (fun i _ => by simp only [p1]; ring)
          _ = p.W * Real.exp m_c + Real.exp m_c * τ * pageFirstMomentApply p1 q ω k v1 0 := by
              rw [← hp.W_eq]; rfl
          _ = p.W * Real.exp m_c := by rw [hzero_mean]; ring
      linarith
    have hnorm1 : Real.sqrt (normSq (vecSub (pageExactValueContrib p1 τ q ω k v1)
        (pageFirstOrderApprox p1 τ q ω k v1))) =
        (∑ i ∈ p.members, ω i * Real.exp (τ * vecDot q (k i))) - p.W * Real.exp m_c := by
      unfold normSq vecSub
      simp only [Fin.sum_univ_one, hex1, hap1]
      exact Real.sqrt_sq hdiff_nn
    rw [hnorm1] at hcosh1
    change (∑ i ∈ p.members, ω i * Real.exp (τ * vecDot q (k i))) - p.W * Real.exp m_c ≤
      p.W * 1 * Real.exp m_c * ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1) at hcosh1
    exact ⟨hdiff_nn, by linarith⟩
  -- 1. Positivity & Jensen bound on Z_lr
  set Zlr := lowRankPagedZ pages opened pageOf ω k u τ q
  set Zex := visibleDenseZ Rset u ω (fun i => τ * vecDot q (k i))
  have hZlr_pos : 0 < Zlr := by
    dsimp only [Zlr]
    unfold lowRankPagedZ
    have h1 : 0 ≤ ∑ c ∈ opened, ∑ i ∈ (pageOf c).members, ω i * Real.exp (τ * vecDot q (k i)) :=
      Finset.sum_nonneg (fun c hc => Finset.sum_nonneg (fun i hi =>
        mul_nonneg (le_of_lt ((hvalid c (hsub hc)).prior_pos i hi)) (le_of_lt (Real.exp_pos _))))
    have h2 : 0 ≤ ∑ c ∈ pages \ opened, (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c)) :=
      Finset.sum_nonneg (fun c hc =>
        mul_nonneg (le_of_lt (hvalid c (Finset.mem_sdiff.mp hc).1).W_pos) (le_of_lt (Real.exp_pos _)))
    linarith
  have hZ_diff : Zex - Zlr =
      ∑ c ∈ pages \ opened,
        ((∑ i ∈ (pageOf c).members, ω i * Real.exp (τ * vecDot q (k i))) -
          (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c))) := by
    dsimp only [Zex, Zlr]
    unfold visibleDenseZ lowRankPagedZ
    rw [hpart_split (fun i => ω i * Real.exp (τ * vecDot q (k i))), Finset.sum_sub_distrib]
    ring
  have hZ_nn : 0 ≤ Zex - Zlr := by
    rw [hZ_diff]
    exact Finset.sum_nonneg (fun c hc => (hpage_Z c hc).1)
  have hZ_le_cosh : Zex - Zlr ≤ lowRankPagedCoshTail pages opened pageOf τ q := by
    rw [hZ_diff]
    unfold lowRankPagedCoshTail
    exact Finset.sum_le_sum (fun c hc => (hpage_Z c hc).2)
  have hZex_pos : 0 < Zex := by linarith
  -- 2. Exact numerator & vector error decomposition
  set ylr := lowRankPagedRetrieval pages opened pageOf B Af ω k v u τ q
  set yex := visibleDenseRetrieval Rset u ω (fun i => τ * vecDot q (k i)) v
  let Alr : Fin dV → ℝ := fun j =>
    (∑ c ∈ opened, pageExactValueContrib (pageOf c) τ q ω k v j) +
      ∑ c ∈ pages \ opened, pageLowRankFirstOrderApprox (pageOf c) (B c) (Af c) τ q j
  let Aex : Fin dV → ℝ := fun j =>
    ∑ i ∈ Rset, ω i * Real.exp (τ * vecDot q (k i)) * v i j
  -- Bound ‖yex‖₂ ≤ M_v
  have hyex_norm : Real.sqrt (normSq yex) ≤ M_v := by
    have hAex_norm : Real.sqrt (normSq Aex) ≤ M_v * Zex := by
      have htri_R : ∀ (T : Finset ι), (∀ i ∈ T, 0 ≤ ω i * Real.exp (τ * vecDot q (k i))) →
          Real.sqrt (normSq (fun j => ∑ i ∈ T, ω i * Real.exp (τ * vecDot q (k i)) * v i j)) ≤
            ∑ i ∈ T, (ω i * Real.exp (τ * vecDot q (k i))) * Real.sqrt (normSq (v i)) := by
        intro T
        induction T using Finset.induction_on with
        | empty => intro _; simp [normSq]
        | @insert a T ha ih =>
          intro hnn
          have hsp : (fun j => ∑ i ∈ insert a T, ω i * Real.exp (τ * vecDot q (k i)) * v i j) =
              vecAdd (fun j => ω a * Real.exp (τ * vecDot q (k a)) * v a j)
                (fun j => ∑ i ∈ T, ω i * Real.exp (τ * vecDot q (k i)) * v i j) := by
            funext j; simp [vecAdd, Finset.sum_insert ha]
          rw [hsp, Finset.sum_insert ha]
          have h1 := sqrt_normSq_add_le
            (fun j => ω a * Real.exp (τ * vecDot q (k a)) * v a j)
            (fun j => ∑ i ∈ T, ω i * Real.exp (τ * vecDot q (k i)) * v i j)
          have ha_nn : 0 ≤ ω a * Real.exp (τ * vecDot q (k a)) := hnn a (Finset.mem_insert_self a T)
          have hsc : Real.sqrt (normSq (fun j => ω a * Real.exp (τ * vecDot q (k a)) * v a j)) =
              (ω a * Real.exp (τ * vecDot q (k a))) * Real.sqrt (normSq (v a)) := by
            have hsq : normSq (fun j => ω a * Real.exp (τ * vecDot q (k a)) * v a j) =
                (ω a * Real.exp (τ * vecDot q (k a))) ^ 2 * normSq (v a) := by
              unfold normSq; rw [Finset.mul_sum]
              exact Finset.sum_congr rfl (fun j _ => by ring)
            rw [hsq, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq ha_nn]
          rw [hsc] at h1
          linarith [ih (fun i hi => hnn i (Finset.mem_insert_of_mem hi))]
      have hω_pos_R : ∀ i ∈ Rset, 0 ≤ ω i * Real.exp (τ * vecDot q (k i)) := by
        intro i hi
        rw [← hcover] at hi
        obtain ⟨c, hc, him⟩ := Finset.mem_biUnion.mp hi
        exact mul_nonneg (le_of_lt ((hvalid c hc).prior_pos i him)) (le_of_lt (Real.exp_pos _))
      calc Real.sqrt (normSq Aex)
          ≤ ∑ i ∈ Rset, (ω i * Real.exp (τ * vecDot q (k i))) * Real.sqrt (normSq (v i)) :=
            htri_R Rset hω_pos_R
        _ ≤ ∑ i ∈ Rset, (ω i * Real.exp (τ * vecDot q (k i))) * M_v :=
            Finset.sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (hv i hi) (hω_pos_R i hi))
        _ = M_v * (∑ i ∈ Rset, ω i * Real.exp (τ * vecDot q (k i))) := by
            rw [← Finset.sum_mul, mul_comm]
        _ ≤ M_v * Zex := by
            dsimp only [Zex]; unfold visibleDenseZ
            exact mul_le_mul_of_nonneg_left (by linarith) hMv
    have hy_sq : normSq yex = normSq Aex / Zex ^ 2 := by
      unfold normSq yex visibleDenseRetrieval
      dsimp only [Aex, Zex]
      simp_rw [div_pow]
      rw [← Finset.sum_div]
    rw [hy_sq, Real.sqrt_div (normSq_nonneg _), Real.sqrt_sq (le_of_lt hZex_pos),
        div_le_iff₀ hZex_pos]
    exact hAex_norm
  -- Bound ‖Alr - Aex‖₂ ≤ M_v * E_cosh + τ * ‖q‖₂ * E_eta
  have hA_diff_norm : Real.sqrt (normSq (vecSub Alr Aex)) ≤
      M_v * lowRankPagedCoshTail pages opened pageOf τ q +
      τ * Real.sqrt (normSq q) * lowRankPagedSpecTail pages opened pageOf η τ q := by
    let termP : P → Fin dV → ℝ := fun c =>
      vecSub (pageLowRankFirstOrderApprox (pageOf c) (B c) (Af c) τ q)
        (pageExactValueContrib (pageOf c) τ q ω k v)
    have hdiff_eq : vecSub Alr Aex = fun j => ∑ c ∈ pages \ opened, termP c j := by
      funext j
      unfold vecSub Alr Aex termP
      rw [hpart_split (fun i => ω i * Real.exp (τ * vecDot q (k i)) * v i j)]
      change (∑ c ∈ opened, pageExactValueContrib (pageOf c) τ q ω k v j) +
          (∑ c ∈ pages \ opened, pageLowRankFirstOrderApprox (pageOf c) (B c) (Af c) τ q j) -
          ((∑ c ∈ opened, pageExactValueContrib (pageOf c) τ q ω k v j) +
          (∑ c ∈ pages \ opened, pageExactValueContrib (pageOf c) τ q ω k v j)) =
        ∑ c ∈ pages \ opened,
          (pageLowRankFirstOrderApprox (pageOf c) (B c) (Af c) τ q j -
            pageExactValueContrib (pageOf c) τ q ω k v j)
      rw [Finset.sum_sub_distrib]; ring
    have htri_P : ∀ (S : Finset P),
        Real.sqrt (normSq (fun j => ∑ c ∈ S, termP c j)) ≤
          ∑ c ∈ S, Real.sqrt (normSq (termP c)) := by
      intro S
      induction S using Finset.induction_on with
      | empty => simp [normSq]
      | @insert a S ha ih =>
        have hsp : (fun j => ∑ c ∈ insert a S, termP c j) =
            vecAdd (termP a) (fun j => ∑ c ∈ S, termP c j) := by
          funext j; simp [vecAdd, Finset.sum_insert ha]
        rw [hsp, Finset.sum_insert ha]
        exact (sqrt_normSq_add_le _ _).trans (by linarith)
    rw [hdiff_eq]
    calc Real.sqrt (normSq (fun j => ∑ c ∈ pages \ opened, termP c j))
        ≤ ∑ c ∈ pages \ opened, Real.sqrt (normSq (termP c)) := htri_P (pages \ opened)
      _ ≤ ∑ c ∈ pages \ opened,
            Real.exp (pageCentroidScore τ q (pageOf c)) *
              ((pageOf c).W * M_v *
                ((Real.exp (τ * Real.sqrt (normSq q) * (pageOf c).ballRadius) +
                  Real.exp (-(τ * Real.sqrt (normSq q) * (pageOf c).ballRadius))) / 2 - 1) +
                τ * Real.sqrt (normSq q) * η c) := by
          refine Finset.sum_le_sum (fun c hc => ?_)
          have hcp : c ∈ pages := (Finset.mem_sdiff.mp hc).1
          have hsym : normSq (termP c) = normSq (vecSub
              (pageExactValueContrib (pageOf c) τ q ω k v)
              (pageLowRankFirstOrderApprox (pageOf c) (B c) (Af c) τ q)) := by
            unfold normSq termP vecSub
            exact Finset.sum_congr rfl (fun j _ => by ring)
          rw [hsym]
          exact page_lowRankFirstOrder_cert (hvalid c hcp) hτ hMv
            (fun i hi => hv i (hmemR c hcp i hi)) (B c) (Af c) (hspec c hc) q
      _ = M_v * lowRankPagedCoshTail pages opened pageOf τ q +
          τ * Real.sqrt (normSq q) * lowRankPagedSpecTail pages opened pageOf η τ q := by
          unfold lowRankPagedCoshTail lowRankPagedSpecTail
          rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
          exact Finset.sum_congr rfl (fun c _ => by ring)
  -- 3. Combine via exact fraction identity:
  --    ylr - yex = ((Alr - Aex) + (Zex - Zlr) • yex) / Zlr
  have hfrac : vecSub ylr yex = fun j => (vecSub Alr Aex j + (Zex - Zlr) * yex j) / Zlr := by
    funext j
    unfold vecSub ylr yex lowRankPagedRetrieval visibleDenseRetrieval
    dsimp only [Alr, Aex, Zlr, Zex]
    have hZlr_ne : lowRankPagedZ pages opened pageOf ω k u τ q ≠ 0 := ne_of_gt hZlr_pos
    have hZex_ne : visibleDenseZ Rset u ω (fun i => τ * vecDot q (k i)) ≠ 0 := ne_of_gt hZex_pos
    field_simp [hZlr_ne, hZex_ne]
    ring
  have hfrac_norm : Real.sqrt (normSq (vecSub ylr yex)) ≤
      (Real.sqrt (normSq (vecSub Alr Aex)) + (Zex - Zlr) * Real.sqrt (normSq yex)) / Zlr := by
    have hnum_eq : normSq (vecSub ylr yex) =
        normSq (vecAdd (vecSub Alr Aex) (fun j => (Zex - Zlr) * yex j)) / Zlr ^ 2 := by
      rw [hfrac]; unfold normSq vecAdd
      simp_rw [div_pow]
      rw [← Finset.sum_div]
    rw [hnum_eq, Real.sqrt_div (normSq_nonneg _), Real.sqrt_sq (le_of_lt hZlr_pos)]
    refine div_le_div_of_nonneg_right ?_ (le_of_lt hZlr_pos)
    have htri_f := sqrt_normSq_add_le (vecSub Alr Aex) (fun j => (Zex - Zlr) * yex j)
    have hsc : Real.sqrt (normSq (fun j => (Zex - Zlr) * yex j)) =
        (Zex - Zlr) * Real.sqrt (normSq yex) := by
      have hsq : normSq (fun j => (Zex - Zlr) * yex j) = (Zex - Zlr) ^ 2 * normSq yex := by
        unfold normSq; rw [Finset.mul_sum]
        exact Finset.sum_congr rfl (fun j _ => by ring)
      rw [hsq, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hZ_nn]
    linarith
  refine ⟨hZlr_pos, by linarith, ?_⟩
  calc Real.sqrt (normSq (vecSub ylr yex))
      ≤ (Real.sqrt (normSq (vecSub Alr Aex)) + (Zex - Zlr) * Real.sqrt (normSq yex)) / Zlr := hfrac_norm
    _ ≤ (M_v * lowRankPagedCoshTail pages opened pageOf τ q +
          τ * Real.sqrt (normSq q) * lowRankPagedSpecTail pages opened pageOf η τ q +
          lowRankPagedCoshTail pages opened pageOf τ q * M_v) / Zlr := by
        refine div_le_div_of_nonneg_right ?_ (le_of_lt hZlr_pos)
        have hmul_z : (Zex - Zlr) * Real.sqrt (normSq yex) ≤
            lowRankPagedCoshTail pages opened pageOf τ q * M_v := by
          calc (Zex - Zlr) * Real.sqrt (normSq yex)
              ≤ (Zex - Zlr) * M_v := mul_le_mul_of_nonneg_left hyex_norm hZ_nn
            _ ≤ lowRankPagedCoshTail pages opened pageOf τ q * M_v :=
                mul_le_mul_of_nonneg_right hZ_le_cosh hMv
        linarith
    _ = (2 * M_v * lowRankPagedCoshTail pages opened pageOf τ q +
          τ * Real.sqrt (normSq q) * lowRankPagedSpecTail pages opened pageOf η τ q) / Zlr := by
        ring

/-- **Sharpness Witness: Low-Rank Spectral Truncation Residual Cannot Be Dropped
(`lowRank_truncation_term_sharp_witness`):**
On a 4-record `2×2` symmetric page (`k = (±1, 0), (0, ±1)`, `v = k`, `ω = 1`), the exact covariance
is `C_p = 2 I_2` (rank `2`, both singular values `= 2`). By `eckart_young_spectral_lower`, EVERY
rank-`≤ 1` factorization `Ctilde ∈ ℝ^{2 × 2}` satisfies `2 ≤ opNormRect (C_p - Ctilde)`! -/
theorem lowRank_truncation_term_sharp_witness :
    let ω : Fin 4 → ℝ := fun _ => 1
    let k : Fin 4 → Fin 2 → ℝ := fun i =>
      match i.val with
      | 0 => ![1, 0]
      | 1 => ![-1, 0]
      | 2 => ![0, 1]
      | _ => ![0, -1]
    let p := buildPageOf (Finset.univ : Finset (Fin 4)) ω k k
    PageValid p ω k k ∧
    pageCovRect p ω k k = (2 : ℝ) • (1 : Rect 2 2) ∧
    ∀ Ctilde : Rect 2 2, Ctilde.rank ≤ 1 →
      2 ≤ opNormRect (pageCovRect p ω k k - Ctilde) := by
  dsimp only
  let ω : Fin 4 → ℝ := fun _ => 1
  let k : Fin 4 → Fin 2 → ℝ := fun i =>
    match i.val with
    | 0 => ![1, 0]
    | 1 => ![-1, 0]
    | 2 => ![0, 1]
    | _ => ![0, -1]
  let p := buildPageOf (Finset.univ : Finset (Fin 4)) ω k k
  have hp : PageValid p ω k k :=
    buildPageOf_valid Finset.univ_nonempty (fun _ _ => by norm_num)
  have hkBar : p.kBar = fun _ => 0 := by
    funext c
    unfold p buildPageOf
    fin_cases c <;> simp [Fin.sum_univ_four, ω, k]
  have hC : pageCovRect p ω k k = (2 : ℝ) • (1 : Rect 2 2) := by
    ext j c
    unfold pageCovRect pageFirstMomentCov
    simp only [Matrix.of_apply]
    rw [hkBar]
    fin_cases j <;> fin_cases c <;> simp [p, buildPageOf, Fin.sum_univ_four, ω, k] <;> norm_num
  refine ⟨hp, hC, fun Ctilde hrank => ?_⟩
  rw [hC]
  have hsv : ∀ i : Fin 2, 2 ≤ svdSingVal ((2 : ℝ) • (1 : Rect 2 2)) i := by
    intro i
    rw [svdSingVal_eq_norm]
    have hnorm : ‖((2 : ℝ) • (1 : Rect 2 2)).toEuclideanLin (svdRightBasis ((2 : ℝ) • (1 : Rect 2 2)) i)‖ = 2 := by
      rw [map_smul, LinearMap.smul_apply, toEuclideanLin_one, norm_smul,
          Real.norm_of_nonneg (by norm_num : (0 : ℝ) ≤ 2),
          (svdRightBasis _).orthonormal.1 i, mul_one]
    linarith
  exact eckart_young_spectral_lower ((2 : ℝ) • (1 : Rect 2 2)) Ctilde Finset.univ
    (by simp) (by norm_num) (fun i _ => hsv i) hrank

/-! ============================================================================
PART V — WIDTH-SCALING OPTIMIZER ECONOMICS: STRUCTURED SEMANTIC HEAD,
BLOCKWISE POLAR, & REDUCED-FREQUENCY ORTHOGONALISATION
============================================================================ -/

/-! ### V.1 Structured Clos-3 Semantic-Head Projections -/

/-- Natural-number parameter and per-token linear-projection MAC count for `m` stacked Clos-3
copies of base width `d = a * b`: `m * (b * a² + a * b² + b * a²) = m * (a * b) * (2 * a + b)`. -/
def clos3ParamsNat (m a b : ℕ) : ℕ :=
  m * (a * b) * (2 * a + b)

/-- Exact cast bridge between `clos3ParamsNat 1 a b` and `ClosMonarch.clos3Params`. -/
theorem clos3ParamsNat_eq_real (a b : ℕ) :
    (clos3ParamsNat 1 a b : ℝ) = clos3Params (a : ℝ) (b : ℝ) := by
  unfold clos3ParamsNat
  rw [clos3Params_eq]
  push_cast
  ring

/-- Parameter count for a Clos-3 structured `SemanticEvidenceHead` (under the standard
`K_read * d_mem = d` architecture specialization and width-matching invariant
`d = a * b = m_f * (a_f * b_f)`): replaces the `4` `d×d` dense projections (`wq`, `wk_rail`,
`wv_rail`, `fusion_out`) with `4` Clos-3 `(1, a, b)` maps, `fusion_in` (`d×2d`) with a stacked
Clos-3 `(2, a, b)` map, and `wk_fine`, `wv_fine` (`d×d_fine`) with `2` stacked Clos-3
`(m_f, a_f, b_f)` maps, keeping `fine_pos_proj` (`d×2`), `fusion_in` bias (`d`), and
`2 * K_read` scalar gates (`K_read` log-temperatures + `K_read` null logits) identical. -/
def clos3SemanticHeadParams (a b m_f a_f b_f K_read : ℕ) : ℕ :=
  let d := a * b
  4 * clos3ParamsNat 1 a b +
  2 * clos3ParamsNat m_f a_f b_f +
  d * 2 +
  clos3ParamsNat 2 a b +
  d + 2 * K_read

/-- Exact forward linear-projection MACs of dense `SemanticEvidenceHead` (under `K_read * d_mem = d`):
`wq`, `fusion_in`, `fusion_out` on `Lq` query tokens; `wk_rail`, `wv_rail` on `Lr` rail tokens;
`wk_fine`, `wv_fine`, `fine_pos_proj` on `Lf` fine patches (excludes attention dot products and
pointwise ops, which are identical between dense and Clos-3 semantic heads). -/
def denseSemanticHeadProjMACs (Lq Lr Lf d d_fine : ℕ) : ℕ :=
  Lq * (d * d + d * (2 * d) + d * d) +
  Lr * (2 * (d * d)) +
  Lf * (2 * (d * d_fine) + d * 2)

/-- Exact forward linear-projection MACs of Clos-3 structured `SemanticEvidenceHead`
(under `K_read * d_mem = d` and `a * b = m_f * (a_f * b_f)`, matching the exact 7 structured
projections + dense `fine_pos_proj` of `clos3SemanticHeadParams`). -/
def clos3SemanticHeadProjMACs (Lq Lr Lf a b m_f a_f b_f : ℕ) : ℕ :=
  let d := a * b
  Lq * (clos3ParamsNat 1 a b + clos3ParamsNat 2 a b + clos3ParamsNat 1 a b) +
  Lr * (2 * clos3ParamsNat 1 a b) +
  Lf * (2 * clos3ParamsNat m_f a_f b_f + d * 2)

/-- **Strict Forward Projection MAC Reduction of Clos-3 Semantic Head
(`clos3SemanticHeadProjMACs_lt_dense`):**
Whenever `d = a * b = m_f * (a_f * b_f)` satisfies the Clos-3 compression thresholds
`2 * a + b < a * b` and `2 * a_f + b_f < a_f * b_f` with `0 < m_f` and nonzero token workload
`0 < Lq + Lr + Lf`, the Clos-3 semantic head uses strictly fewer forward linear-projection MACs
than the dense semantic head. -/
theorem clos3SemanticHeadProjMACs_lt_dense {Lq Lr Lf a b m_f a_f b_f : ℕ}
    (hmatch : a * b = m_f * (a_f * b_f))
    (hab : 2 * a + b < a * b) (haf : 2 * a_f + b_f < a_f * b_f)
    (hmf : 0 < m_f) (hL : 0 < Lq + Lr + Lf) :
    clos3SemanticHeadProjMACs Lq Lr Lf a b m_f a_f b_f <
      denseSemanticHeadProjMACs Lq Lr Lf (a * b) (a_f * b_f) := by
  unfold clos3SemanticHeadProjMACs denseSemanticHeadProjMACs clos3ParamsNat
  dsimp only
  have hd_pos : 0 < a * b := Nat.lt_of_le_of_lt (Nat.zero_le _) hab
  have hdf_pos : 0 < a_f * b_f := Nat.lt_of_le_of_lt (Nat.zero_le _) haf
  have hq_lt : 1 * (a * b) * (2 * a + b) + 2 * (a * b) * (2 * a + b) + 1 * (a * b) * (2 * a + b) <
      a * b * (a * b) + a * b * (2 * (a * b)) + a * b * (a * b) := by
    have h1 : (a * b) * (2 * a + b) < (a * b) * (a * b) := Nat.mul_lt_mul_of_pos_left hab hd_pos
    have hL : 1 * (a * b) * (2 * a + b) + 2 * (a * b) * (2 * a + b) + 1 * (a * b) * (2 * a + b) =
        4 * ((a * b) * (2 * a + b)) := by ring
    have hR : a * b * (a * b) + a * b * (2 * (a * b)) + a * b * (a * b) =
        4 * ((a * b) * (a * b)) := by ring
    omega
  have hr_lt : 2 * (1 * (a * b) * (2 * a + b)) < 2 * (a * b * (a * b)) := by
    have h1 : (a * b) * (2 * a + b) < (a * b) * (a * b) := Nat.mul_lt_mul_of_pos_left hab hd_pos
    have hL : 2 * (1 * (a * b) * (2 * a + b)) = 2 * ((a * b) * (2 * a + b)) := by ring
    omega
  have hf_lt : 2 * (m_f * (a_f * b_f) * (2 * a_f + b_f)) + a * b * 2 <
      2 * (a * b * (a_f * b_f)) + a * b * 2 := by
    have h1 : m_f * (a_f * b_f) * (2 * a_f + b_f) < m_f * (a_f * b_f) * (a_f * b_f) :=
      Nat.mul_lt_mul_of_pos_left haf (Nat.mul_pos hmf hdf_pos)
    rw [← hmatch] at h1 ⊢
    omega
  have hq_le : Lq * (1 * (a * b) * (2 * a + b) + 2 * (a * b) * (2 * a + b) +
      1 * (a * b) * (2 * a + b)) ≤
      Lq * (a * b * (a * b) + a * b * (2 * (a * b)) + a * b * (a * b)) :=
    Nat.mul_le_mul_left Lq (Nat.le_of_lt hq_lt)
  have hr_le : Lr * (2 * (1 * (a * b) * (2 * a + b))) ≤ Lr * (2 * (a * b * (a * b))) :=
    Nat.mul_le_mul_left Lr (Nat.le_of_lt hr_lt)
  have hf_le : Lf * (2 * (m_f * (a_f * b_f) * (2 * a_f + b_f)) + a * b * 2) ≤
      Lf * (2 * (a * b * (a_f * b_f)) + a * b * 2) :=
    Nat.mul_le_mul_left Lf (Nat.le_of_lt hf_lt)
  by_cases hLq : 0 < Lq
  · have hstrict := Nat.mul_lt_mul_of_pos_left hq_lt hLq
    omega
  · by_cases hLr : 0 < Lr
    · have hstrict := Nat.mul_lt_mul_of_pos_left hr_lt hLr
      omega
    · have hLf : 0 < Lf := by omega
      have hstrict := Nat.mul_lt_mul_of_pos_left hf_lt hLf
      omega

/-- Dense `SemanticEvidenceHead` reference cubic NS FLOPs (`T` steps), matching the middle term of
`v67ChartTotalNSFlops`. -/
def denseSemanticHeadNSFlops (d d_fine T : ℕ) : ℕ :=
  4 * rectNSCubicFlops d d T + 2 * rectNSCubicFlops d d_fine T +
  rectNSCubicFlops d 2 T + rectNSCubicFlops d (2 * d) T

/-- Clos-3 structured `SemanticEvidenceHead` reference cubic NS FLOPs (`T` steps; under the
width-matching invariant `a * b = m_f * (a_f * b_f)` and `K_read * d_mem = d`): replaces the 7
large dense projections with Clos-3 maps while keeping `fine_pos_proj` (`d×2`) dense. -/
def clos3SemanticHeadNSFlops (a b m_f a_f b_f T : ℕ) : ℕ :=
  4 * clos3NSFlops 1 a b T + 2 * clos3NSFlops m_f a_f b_f T +
  rectNSCubicFlops (a * b) 2 T + clos3NSFlops 2 a b T

/-- Full Swapped-Chart T2b `Chord v6.7` reference cubic NS FLOPs with Clos-3 structured semantic
head (`a = b = 16` for width `256`, `m_f = 2, a_f = 8, b_f = 16` for `256×128` fine projections). -/
def v67ChartClos3SemTotalNSFlops (T : ℕ) : ℕ :=
  (52 * clos3NSFlops 1 16 16 T + 37 * clos3NSFlops 1 8 16 T) +
  clos3SemanticHeadNSFlops 16 16 2 8 16 T +
  (rectNSCubicFlops 128 48 T +
   4 * rectNSCubicFlops 16 256 T + 4 * rectNSCubicFlops 256 16 T +
   4 * rectNSCubicFlops 8 256 T + 10 * rectNSCubicFlops 1 256 T)

/-- **Asymptotic Balanced Clos-3 vs Dense Square `d × d` NS FLOP Ratio
(`balanced_clos3_ns_speedup_exact`):**
For EVERY positive integer `s` (`0 < s`) and BOTH balanced Clos-3 factorisations — square
`a = b = s` (`d = s²`, e.g., `d = 256, 1024`) AND `2:1` rectangular `a = s, b = 2 s`
(`d = 2 s²`, e.g., `d = 512, 2048`) — the dense square `d × d` cubic NS work is `4 T d³`,
the Clos-3 cubic NS work is **exact `12 T d²`** (quadratic in width `d`, eliminating the cubic
`d³` bottleneck!), and the exact dense-to-Clos-3 NS FLOP work ratio is **`d / 3`** (yielding
strict savings whenever `d > 3`)! -/
theorem balanced_clos3_ns_speedup_exact {s T : ℕ} (hs : 0 < s) (hT : 0 < T) :
    -- Branch 1: square balanced `a = b = s`, `d = s²`
    (let d := s ^ 2
     rectNSCubicFlops d d T = 4 * T * d ^ 3 ∧
     clos3NSFlops 1 s s T = 12 * T * d ^ 2 ∧
     3 * rectNSCubicFlops d d T = d * clos3NSFlops 1 s s T ∧
     (rectNSCubicFlops d d T : ℝ) / (clos3NSFlops 1 s s T : ℝ) = (d : ℝ) / 3) ∧
    -- Branch 2: `2:1` balanced `a = s, b = 2 s`, `d = 2 s²` (covers `d = 512, 2048, ...`)
    (let d := 2 * s ^ 2
     rectNSCubicFlops d d T = 4 * T * d ^ 3 ∧
     clos3NSFlops 1 s (2 * s) T = 12 * T * d ^ 2 ∧
     3 * rectNSCubicFlops d d T = d * clos3NSFlops 1 s (2 * s) T ∧
     (rectNSCubicFlops d d T : ℝ) / (clos3NSFlops 1 s (2 * s) T : ℝ) = (d : ℝ) / 3) := by
  constructor
  · dsimp only
    have hdense : rectNSCubicFlops (s ^ 2) (s ^ 2) T = 4 * T * (s ^ 2) ^ 3 := by
      unfold rectNSCubicFlops; simp only [min_self]; ring
    have hclos : clos3NSFlops 1 s s T = 12 * T * (s ^ 2) ^ 2 := by
      rw [clos3_ns_flops_exact]; ring
    have hnat : 3 * rectNSCubicFlops (s ^ 2) (s ^ 2) T = (s ^ 2) * clos3NSFlops 1 s s T := by
      rw [hdense, hclos]; ring
    refine ⟨hdense, hclos, hnat, ?_⟩
    have hpos : (0 : ℝ) < (clos3NSFlops 1 s s T : ℝ) := by
      rw [hclos]; positivity
    have hnatR : (3 : ℝ) * (rectNSCubicFlops (s ^ 2) (s ^ 2) T : ℝ) =
        ((s ^ 2 : ℕ) : ℝ) * (clos3NSFlops 1 s s T : ℝ) := by exact_mod_cast hnat
    rw [div_eq_div_iff (ne_of_gt hpos) (by norm_num : (3 : ℝ) ≠ 0)]
    linarith
  · dsimp only
    have hdense : rectNSCubicFlops (2 * s ^ 2) (2 * s ^ 2) T = 4 * T * (2 * s ^ 2) ^ 3 := by
      unfold rectNSCubicFlops; simp only [min_self]; ring
    have hclos : clos3NSFlops 1 s (2 * s) T = 12 * T * (2 * s ^ 2) ^ 2 := by
      rw [clos3_ns_flops_exact]; ring
    have hnat : 3 * rectNSCubicFlops (2 * s ^ 2) (2 * s ^ 2) T =
        (2 * s ^ 2) * clos3NSFlops 1 s (2 * s) T := by
      rw [hdense, hclos]; ring
    refine ⟨hdense, hclos, hnat, ?_⟩
    have hpos : (0 : ℝ) < (clos3NSFlops 1 s (2 * s) T : ℝ) := by
      rw [hclos]; positivity
    have hnatR : (3 : ℝ) * (rectNSCubicFlops (2 * s ^ 2) (2 * s ^ 2) T : ℝ) =
        ((2 * s ^ 2 : ℕ) : ℝ) * (clos3NSFlops 1 s (2 * s) T : ℝ) := by exact_mod_cast hnat
    rw [div_eq_div_iff (ne_of_gt hpos) (by norm_num : (3 : ℝ) ≠ 0)]
    linarith

/-- **Concrete Clos-3 Semantic Head & Width-Scaling Witnesses (`v67_clos3_semantic_head_scale_witness`):**
- **Actual Swapped-Chart T2b (`d = 256, d_fine = 128, K_read = 4, T = 7`, workload
  `Lq = 1` selected query, `Lr = 8 + 5 = 13` rail tokens [8 summaries + 5 suffix], `Lf = 256` fine patches):**
  - Dense semantic head NS FLOPs = `3,053,481,984` (`89.4%` of `3,415,508,992` total).
  - Clos-3 semantic head NS FLOPs = `38,563,840` (`> 79×` semantic-head NS cut!).
  - Full-model NS FLOPs drop from `3,415,508,992` to `400,590,848` (`> 8.5×` total NS cut;
    semantic share drops from `89.4%` to `9.6%`!).
  - Semantic head parameters drop from `459,528` to `90,888` (`368,640` fewer params, `> 5×` cut),
    and actual T2b forward projection MACs at `(Lq=1, Lr=13, Lf=256)` drop from `18,874,368` to
    `4,694,016` (`> 4×` cut!).
- **Width `d = 1024` (`a = b = 32`):** exact `1024 / 3` (`341× < speedup < 342×`).
- **Width `d = 2048` (`a = 32, b = 64`):** exact `2048 / 3` (`682× < speedup < 683×`). -/
theorem v67_clos3_semantic_head_scale_witness :
    -- Actual Swapped-Chart T2b (d = 256, d_fine = 128, Lq = 1, Lr = 13, Lf = 256, T = 7)
    denseSemanticHeadNSFlops 256 128 7 = 3053481984 ∧
    clos3SemanticHeadNSFlops 16 16 2 8 16 7 = 38563840 ∧
    79 * clos3SemanticHeadNSFlops 16 16 2 8 16 7 < denseSemanticHeadNSFlops 256 128 7 ∧
    v67ChartTotalNSFlops 7 = 3415508992 ∧
    v67ChartClos3SemTotalNSFlops 7 = 400590848 ∧
    8 * v67ChartClos3SemTotalNSFlops 7 < v67ChartTotalNSFlops 7 ∧
    894 * v67ChartTotalNSFlops 7 < 1000 * denseSemanticHeadNSFlops 256 128 7 ∧
    1000 * clos3SemanticHeadNSFlops 16 16 2 8 16 7 < 97 * v67ChartClos3SemTotalNSFlops 7 ∧
    v66SemanticHeadParams 256 128 4 = 459528 ∧
    clos3SemanticHeadParams 16 16 2 8 16 4 = 90888 ∧
    v66SemanticHeadParams 256 128 4 - clos3SemanticHeadParams 16 16 2 8 16 4 = 368640 ∧
    denseSemanticHeadProjMACs 1 13 256 256 128 = 18874368 ∧
    clos3SemanticHeadProjMACs 1 13 256 16 16 2 8 16 = 4694016 ∧
    4 * clos3SemanticHeadProjMACs 1 13 256 16 16 2 8 16 < denseSemanticHeadProjMACs 1 13 256 256 128 ∧
    -- Square projection speedups at d = 256, 1024, 2048 (T = 7)
    85 * clos3NSFlops 1 16 16 7 < rectNSCubicFlops 256 256 7 ∧
    rectNSCubicFlops 256 256 7 < 86 * clos3NSFlops 1 16 16 7 ∧
    341 * clos3NSFlops 1 32 32 7 < rectNSCubicFlops 1024 1024 7 ∧
    rectNSCubicFlops 1024 1024 7 < 342 * clos3NSFlops 1 32 32 7 ∧
    682 * clos3NSFlops 1 32 64 7 < rectNSCubicFlops 2048 2048 7 ∧
    rectNSCubicFlops 2048 2048 7 < 683 * clos3NSFlops 1 32 64 7 := by
  decide

/-! ### V.2 Blockwise Polar Updates (`P × Q` Independent `B × B` Tiles) -/

/-- Extract tile `(p, q)` of size `B × B` from a block-partitioned matrix `M : Rect (P * B) (Q * B)`
via row-major block indexing `finProdFinEquiv : Fin P × Fin B ≃ Fin (P * B)`. -/
def blockExtract {P Q B : ℕ} (M : Rect (P * B) (Q * B)) (p : Fin P) (q : Fin Q) : Rect B B :=
  fun i j => M (finProdFinEquiv (p, i)) (finProdFinEquiv (q, j))

/-- Reassemble `P × Q` tiles `T : Fin P → Fin Q → Rect B B` into a matrix `Rect (P * B) (Q * B)`. -/
def blockAssemble {P Q B : ℕ} (T : Fin P → Fin Q → Rect B B) : Rect (P * B) (Q * B) :=
  fun r c =>
    let pr := finProdFinEquiv.symm r
    let qc := finProdFinEquiv.symm c
    T pr.1 qc.1 pr.2 qc.2

/-- Independent per-block canonical partial polar factor of `E : Rect (P * B) (Q * B)`. -/
noncomputable def blockwisePartialPolar {P Q B : ℕ} (E : Rect (P * B) (Q * B)) :
    Rect (P * B) (Q * B) :=
  blockAssemble (fun p q => partialPolar (blockExtract E p q))

/-- Blockwise nuclear norm `∑_{p, q} ‖E_{p, q}‖_*` (exact dual norm of the per-block spectral
max-norm `max_{p, q} ‖Δ_{p, q}‖₂`). -/
noncomputable def blockwiseNuclearNorm {P Q B : ℕ} (E : Rect (P * B) (Q * B)) : ℝ :=
  ∑ p : Fin P, ∑ q : Fin Q, nuclearNormRect (blockExtract E p q)

/-- Extract the `q`-th `B`-dimensional contiguous slice of `x : Vec (Q * B)`. -/
noncomputable def vecSlice {Q B : ℕ} (x : Vec (Q * B)) (q : Fin Q) : Vec B :=
  (EuclideanSpace.equiv (Fin B) ℝ).symm (fun j => x.ofLp (finProdFinEquiv (q, j)))

/-- Reference cubic NS FLOPs for an `m × n` matrix partitioned into `(m / B) × (n / B)` square
`B × B` tiles (`T` cubic iterations per tile; exact when `B ∣ m` and `B ∣ n`). -/
def blockwiseNSFlops (m n B T : ℕ) : ℕ :=
  (m / B) * (n / B) * rectNSCubicFlops B B T

theorem blockExtract_blockAssemble {P Q B : ℕ} (T : Fin P → Fin Q → Rect B B)
    (p : Fin P) (q : Fin Q) :
    blockExtract (blockAssemble T) p q = T p q := by
  ext i j
  unfold blockExtract blockAssemble
  simp

theorem blockAssemble_blockExtract {P Q B : ℕ} (M : Rect (P * B) (Q * B)) :
    blockAssemble (blockExtract M) = M := by
  ext r c
  change M (finProdFinEquiv ((finProdFinEquiv.symm r).1, (finProdFinEquiv.symm r).2))
    (finProdFinEquiv ((finProdFinEquiv.symm c).1, (finProdFinEquiv.symm c).2)) = M r c
  simp only [Prod.mk.eta, Equiv.apply_symm_apply]

/-- Exact blockwise decomposition of Frobenius inner product `⟨E, Δ⟩_F = ∑_{p, q} ⟨E_{p,q}, Δ_{p,q}⟩_F`. -/
theorem frobInner_blockExtract {P Q B : ℕ} (E Δ : Rect (P * B) (Q * B)) :
    frobInner E Δ =
      ∑ p : Fin P, ∑ q : Fin Q, frobInner (blockExtract E p q) (blockExtract Δ p q) := by
  unfold frobInner blockExtract
  have hrow : ∀ f : Fin (P * B) → ℝ,
      ∑ r : Fin (P * B), f r = ∑ p : Fin P, ∑ i : Fin B, f (finProdFinEquiv (p, i)) := by
    intro f
    calc ∑ r : Fin (P * B), f r
        = ∑ x : Fin P × Fin B, f (finProdFinEquiv x) :=
          (Fintype.sum_equiv finProdFinEquiv (fun x => f (finProdFinEquiv x)) f (fun _ => rfl)).symm
      _ = ∑ p : Fin P, ∑ i : Fin B, f (finProdFinEquiv (p, i)) := Fintype.sum_prod_type _
  have hcol : ∀ g : Fin (Q * B) → ℝ,
      ∑ c : Fin (Q * B), g c = ∑ q : Fin Q, ∑ j : Fin B, g (finProdFinEquiv (q, j)) := by
    intro g
    calc ∑ c : Fin (Q * B), g c
        = ∑ x : Fin Q × Fin B, g (finProdFinEquiv x) :=
          (Fintype.sum_equiv finProdFinEquiv (fun x => g (finProdFinEquiv x)) g (fun _ => rfl)).symm
      _ = ∑ q : Fin Q, ∑ j : Fin B, g (finProdFinEquiv (q, j)) := Fintype.sum_prod_type _
  rw [hrow]
  refine Finset.sum_congr rfl (fun p _ => ?_)
  simp_rw [hcol]
  exact Finset.sum_comm

/-- Exact blockwise decomposition of squared Frobenius norm `‖E‖_F² = ∑_{p, q} ‖E_{p,q}‖_F²`. -/
theorem frobSqRect_blockExtract {P Q B : ℕ} (E : Rect (P * B) (Q * B)) :
    frobSqRect E = ∑ p : Fin P, ∑ q : Fin Q, frobSqRect (blockExtract E p q) :=
  frobInner_blockExtract E E

/-- Exact Parseval identity for sliced Euclidean vectors: `∑_q ‖vecSlice x q‖² = ‖x‖²`. -/
theorem vecSlice_norm_sq_sum {Q B : ℕ} (x : Vec (Q * B)) :
    ∑ q : Fin Q, ‖vecSlice x q‖ ^ 2 = ‖x‖ ^ 2 := by
  simp_rw [EuclideanSpace.norm_sq_eq]
  calc ∑ q : Fin Q, ∑ j : Fin B, ‖(vecSlice x q).ofLp j‖ ^ 2
      = ∑ pq : Fin Q × Fin B, ‖(vecSlice x pq.1).ofLp pq.2‖ ^ 2 :=
        (Fintype.sum_prod_type (fun pq : Fin Q × Fin B => ‖(vecSlice x pq.1).ofLp pq.2‖ ^ 2)).symm
    _ = ∑ c : Fin (Q * B), ‖x.ofLp c‖ ^ 2 :=
        Fintype.sum_equiv finProdFinEquiv
          (fun pq : Fin Q × Fin B => ‖(vecSlice x pq.1).ofLp pq.2‖ ^ 2)
          (fun c : Fin (Q * B) => ‖x.ofLp c‖ ^ 2)
          (fun _ => rfl)

/-- Exact block-matrix action on sliced vectors:
`vecSlice (M x) p = ∑_q M_{p, q} (vecSlice x q)`. -/
theorem vecSlice_toEuclideanLin {P Q B : ℕ} (M : Rect (P * B) (Q * B)) (x : Vec (Q * B))
    (p : Fin P) :
    vecSlice (M.toEuclideanLin x) p =
      ∑ q : Fin Q, (blockExtract M p q).toEuclideanLin (vecSlice x q) := by
  have hofLp_sum : ∀ (s : Finset (Fin Q)) (f : Fin Q → Vec B) (i : Fin B),
      (∑ a ∈ s, f a).ofLp i = ∑ a ∈ s, (f a).ofLp i := by
    intro s f i
    induction s using Finset.induction_on with
    | empty => simp
    | @insert a s ha ih =>
      rw [Finset.sum_insert ha, Finset.sum_insert ha]
      simp [PiLp.add_apply, ih]
  ext i
  rw [hofLp_sum Finset.univ (fun q => (blockExtract M p q).toEuclideanLin (vecSlice x q)) i]
  change (M.toEuclideanLin x).ofLp (finProdFinEquiv (p, i)) =
    ∑ q : Fin Q, ((blockExtract M p q).toEuclideanLin (vecSlice x q)).ofLp i
  rw [toEuclideanLin_ofLp, Matrix.mulVec]
  unfold dotProduct
  have hcol : ∑ c : Fin (Q * B), M (finProdFinEquiv (p, i)) c * x.ofLp c =
      ∑ q : Fin Q, ∑ j : Fin B,
        M (finProdFinEquiv (p, i)) (finProdFinEquiv (q, j)) * x.ofLp (finProdFinEquiv (q, j)) := by
    calc ∑ c : Fin (Q * B), M (finProdFinEquiv (p, i)) c * x.ofLp c
        = ∑ qj : Fin Q × Fin B,
            M (finProdFinEquiv (p, i)) (finProdFinEquiv qj) * x.ofLp (finProdFinEquiv qj) :=
          (Fintype.sum_equiv finProdFinEquiv
            (fun qj : Fin Q × Fin B =>
              M (finProdFinEquiv (p, i)) (finProdFinEquiv qj) * x.ofLp (finProdFinEquiv qj))
            (fun c : Fin (Q * B) => M (finProdFinEquiv (p, i)) c * x.ofLp c)
            (fun _ => rfl)).symm
      _ = ∑ q : Fin Q, ∑ j : Fin B,
            M (finProdFinEquiv (p, i)) (finProdFinEquiv (q, j)) * x.ofLp (finProdFinEquiv (q, j)) :=
          Fintype.sum_prod_type _
  rw [hcol]
  refine Finset.sum_congr rfl (fun q _ => ?_)
  rw [toEuclideanLin_ofLp, Matrix.mulVec]
  unfold dotProduct blockExtract vecSlice
  rfl

/-- **Exact Blockwise Spectral-Norm Coupling Bound (`blockwise_opNorm_le`):**
If every `B × B` block `Δ_{p, q}` of `Δ : Rect (P * B) (Q * B)` satisfies `opNormRect Δ_{p, q} ≤ M_blk`
(`0 ≤ M_blk`), then the full-matrix spectral norm satisfies `opNormRect Δ ≤ √(P * Q) * M_blk`! -/
theorem blockwise_opNorm_le {P Q B : ℕ} (Δ : Rect (P * B) (Q * B))
    {M_blk : ℝ} (hM : 0 ≤ M_blk)
    (hblk : ∀ (p : Fin P) (q : Fin Q), opNormRect (blockExtract Δ p q) ≤ M_blk) :
    opNormRect Δ ≤ Real.sqrt ((P * Q : ℕ) : ℝ) * M_blk := by
  have hrhs_nn : 0 ≤ Real.sqrt ((P * Q : ℕ) : ℝ) * M_blk := mul_nonneg (Real.sqrt_nonneg _) hM
  rw [opNormRect_le_iff hrhs_nn]
  intro x
  have hslice_sq : ∀ p : Fin P,
      ‖vecSlice (Δ.toEuclideanLin x) p‖ ^ 2 ≤ M_blk ^ 2 * (Q : ℝ) * ‖x‖ ^ 2 := by
    intro p
    have htri : ‖vecSlice (Δ.toEuclideanLin x) p‖ ≤
        M_blk * ∑ q : Fin Q, ‖vecSlice x q‖ := by
      rw [vecSlice_toEuclideanLin]
      calc ‖∑ q : Fin Q, (blockExtract Δ p q).toEuclideanLin (vecSlice x q)‖
          ≤ ∑ q : Fin Q, ‖(blockExtract Δ p q).toEuclideanLin (vecSlice x q)‖ :=
            norm_sum_le _ _
        _ ≤ ∑ q : Fin Q, M_blk * ‖vecSlice x q‖ := by
            refine Finset.sum_le_sum (fun q _ => ?_)
            exact (opNormRect_mulVec_le (blockExtract Δ p q) (vecSlice x q)).trans
              (mul_le_mul_of_nonneg_right (hblk p q) (norm_nonneg _))
        _ = M_blk * ∑ q : Fin Q, ‖vecSlice x q‖ := (Finset.mul_sum _ _ _).symm
    have hcs : (∑ q : Fin Q, ‖vecSlice x q‖) ^ 2 ≤ (Q : ℝ) * ‖x‖ ^ 2 := by
      have h1 := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin Q))
        (fun _ => (1 : ℝ)) (fun q => ‖vecSlice x q‖)
      simpa [vecSlice_norm_sq_sum x] using h1
    have hsum_nn : 0 ≤ ∑ q : Fin Q, ‖vecSlice x q‖ :=
      Finset.sum_nonneg (fun q _ => norm_nonneg _)
    calc ‖vecSlice (Δ.toEuclideanLin x) p‖ ^ 2
        ≤ (M_blk * ∑ q : Fin Q, ‖vecSlice x q‖) ^ 2 :=
          pow_le_pow_left₀ (norm_nonneg _) htri 2
      _ = M_blk ^ 2 * (∑ q : Fin Q, ‖vecSlice x q‖) ^ 2 := mul_pow _ _ 2
      _ ≤ M_blk ^ 2 * ((Q : ℝ) * ‖x‖ ^ 2) := mul_le_mul_of_nonneg_left hcs (sq_nonneg _)
      _ = M_blk ^ 2 * (Q : ℝ) * ‖x‖ ^ 2 := by ring
  have hnorm_sq : ‖Δ.toEuclideanLin x‖ ^ 2 ≤ (Real.sqrt ((P * Q : ℕ) : ℝ) * M_blk * ‖x‖) ^ 2 := by
    rw [← vecSlice_norm_sq_sum (Δ.toEuclideanLin x)]
    calc ∑ p : Fin P, ‖vecSlice (Δ.toEuclideanLin x) p‖ ^ 2
        ≤ ∑ _p : Fin P, (M_blk ^ 2 * (Q : ℝ) * ‖x‖ ^ 2) :=
          Finset.sum_le_sum (fun p _ => hslice_sq p)
      _ = (P : ℝ) * (M_blk ^ 2 * (Q : ℝ) * ‖x‖ ^ 2) := by simp
      _ = ((P * Q : ℕ) : ℝ) * M_blk ^ 2 * ‖x‖ ^ 2 := by push_cast; ring
      _ = (Real.sqrt ((P * Q : ℕ) : ℝ) * M_blk * ‖x‖) ^ 2 := by
          rw [mul_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
  nlinarith [norm_nonneg (Δ.toEuclideanLin x), mul_nonneg hrhs_nn (norm_nonneg x)]

/-- Explicit `max_{p, q} opNormRect Δ_{p, q}` form of the blockwise spectral-norm coupling bound
for nonempty block grids (`0 < P`, `0 < Q`). -/
theorem blockwise_opNorm_le_max {P Q B : ℕ} (hP : 0 < P) (hQ : 0 < Q)
    (Δ : Rect (P * B) (Q * B)) :
    let maxBlk := Finset.univ.sup'
      ⟨(⟨0, hP⟩, ⟨0, hQ⟩), Finset.mem_univ _⟩
      (fun pq : Fin P × Fin Q => opNormRect (blockExtract Δ pq.1 pq.2))
    opNormRect Δ ≤ Real.sqrt ((P * Q : ℕ) : ℝ) * maxBlk := by
  dsimp only
  set maxBlk := Finset.univ.sup'
    ⟨(⟨0, hP⟩, ⟨0, hQ⟩), Finset.mem_univ _⟩
    (fun pq : Fin P × Fin Q => opNormRect (blockExtract Δ pq.1 pq.2))
  have hnn : 0 ≤ maxBlk :=
    (opNormRect_nonneg _).trans
      (Finset.le_sup' (f := fun pq : Fin P × Fin Q => opNormRect (blockExtract Δ pq.1 pq.2))
        (Finset.mem_univ (⟨0, hP⟩, ⟨0, hQ⟩)))
  exact blockwise_opNorm_le Δ hnn (fun p q =>
    Finset.le_sup' (f := fun pq : Fin P × Fin Q => opNormRect (blockExtract Δ pq.1 pq.2))
      (Finset.mem_univ (p, q)))

/-- **Sharp Equality Witness for Blockwise Spectral Coupling (`blockwise_opNorm_coupling_sharp`):**
For EVERY `P : ℕ`, `0 < Q`, `0 < B`, and `c ≥ 0`, setting all `P × Q` tiles to `c • I_B` yields
per-block spectral norm `c` and full-matrix spectral norm `opNormRect Δ = √(P * Q) * c`
(giving non-degenerate strict sharpness of the `√(P * Q)` coupling factor whenever `0 < P, Q, B, c`). -/
theorem blockwise_opNorm_coupling_sharp {P Q B : ℕ} (hQ : 0 < Q) (hB : 0 < B)
    {c : ℝ} (hc : 0 ≤ c) :
    let Δ : Rect (P * B) (Q * B) := blockAssemble (fun _ _ => c • (1 : Rect B B))
    (∀ p q, opNormRect (blockExtract Δ p q) = c) ∧
    opNormRect Δ = Real.sqrt ((P * Q : ℕ) : ℝ) * c := by
  dsimp only
  let Δ : Rect (P * B) (Q * B) := blockAssemble (fun _ _ => c • (1 : Rect B B))
  have hblk_eq : ∀ p q, opNormRect (blockExtract Δ p q) = c := by
    intro p q
    rw [blockExtract_blockAssemble, opNormRect_smul_eq, abs_of_nonneg hc, opNormRect_one hB, mul_one]
  refine ⟨hblk_eq, le_antisymm (blockwise_opNorm_le Δ hc (fun p q => le_of_eq (hblk_eq p q))) ?_⟩
  let i0 : Fin B := ⟨0, hB⟩
  let x : Vec (Q * B) :=
    (EuclideanSpace.equiv (Fin (Q * B)) ℝ).symm (fun idx =>
      if (finProdFinEquiv.symm idx).2 = i0 then 1 else 0)
  have hx_slice_ofLp : ∀ (q : Fin Q) (j : Fin B),
      (vecSlice x q).ofLp j = if j = i0 then 1 else 0 := by
    intro q j
    change (if (finProdFinEquiv.symm (finProdFinEquiv (q, j))).2 = i0 then (1 : ℝ) else 0) = _
    simp
  have hx_slice_sq : ∀ q : Fin Q, ‖vecSlice x q‖ ^ 2 = 1 := by
    intro q
    rw [EuclideanSpace.norm_sq_eq]
    rw [Finset.sum_eq_single i0]
    · simp [hx_slice_ofLp q i0]
    · intro j _ hji; simp [hx_slice_ofLp q j, hji]
    · intro h; exact absurd (Finset.mem_univ _) h
  have hx_norm_sq : ‖x‖ ^ 2 = (Q : ℝ) := by
    rw [← vecSlice_norm_sq_sum x]
    simp [hx_slice_sq]
  have hx_norm_pos : 0 < ‖x‖ := by
    have hq_pos : (0 : ℝ) < (Q : ℝ) := Nat.cast_pos.mpr hQ
    have hsq_pos : 0 < ‖x‖ ^ 2 := by rw [hx_norm_sq]; exact hq_pos
    nlinarith [norm_nonneg x]
  have hy_slice_ofLp : ∀ (p : Fin P) (i : Fin B),
      (vecSlice (Δ.toEuclideanLin x) p).ofLp i = if i = i0 then (Q : ℝ) * c else 0 := by
    intro p i
    rw [vecSlice_toEuclideanLin]
    have hsum_ofLp : ∀ (s : Finset (Fin Q)) (f : Fin Q → Vec B),
        (∑ q ∈ s, f q).ofLp i = ∑ q ∈ s, (f q).ofLp i := by
      intro s f
      classical
      induction s using Finset.induction_on with
      | empty => simp
      | @insert a s ha ih =>
        rw [Finset.sum_insert ha, Finset.sum_insert ha]
        simp [PiLp.add_apply, ih]
    rw [hsum_ofLp]
    have hterm : ∀ q : Fin Q,
        ((blockExtract Δ p q).toEuclideanLin (vecSlice x q)).ofLp i =
          if i = i0 then c else 0 := by
      intro q
      rw [blockExtract_blockAssemble, map_smul, LinearMap.smul_apply, toEuclideanLin_one,
          PiLp.smul_apply, smul_eq_mul, hx_slice_ofLp q i]
      split_ifs <;> ring
    simp_rw [hterm]
    split_ifs <;> simp
  have hy_slice_sq : ∀ p : Fin P, ‖vecSlice (Δ.toEuclideanLin x) p‖ ^ 2 = ((Q : ℝ) * c) ^ 2 := by
    intro p
    rw [EuclideanSpace.norm_sq_eq]
    rw [Finset.sum_eq_single i0]
    · simp [hy_slice_ofLp p i0, Real.norm_eq_abs, abs_of_nonneg hc]
    · intro i _ hi0; simp [hy_slice_ofLp p i, hi0]
    · intro h; exact absurd (Finset.mem_univ _) h
  have hy_norm_sq : ‖Δ.toEuclideanLin x‖ ^ 2 = (Real.sqrt ((P * Q : ℕ) : ℝ) * c * ‖x‖) ^ 2 := by
    rw [← vecSlice_norm_sq_sum (Δ.toEuclideanLin x)]
    calc ∑ p : Fin P, ‖vecSlice (Δ.toEuclideanLin x) p‖ ^ 2
        = (P : ℝ) * ((Q : ℝ) * c) ^ 2 := by simp [hy_slice_sq]
      _ = ((P * Q : ℕ) : ℝ) * c ^ 2 * (Q : ℝ) := by push_cast; ring
      _ = (Real.sqrt ((P * Q : ℕ) : ℝ) * c * ‖x‖) ^ 2 := by
          rw [mul_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg _), hx_norm_sq]
  have hy_eq : ‖Δ.toEuclideanLin x‖ = Real.sqrt ((P * Q : ℕ) : ℝ) * c * ‖x‖ := by
    have hrhs_nn : 0 ≤ Real.sqrt ((P * Q : ℕ) : ℝ) * c * ‖x‖ :=
      mul_nonneg (mul_nonneg (Real.sqrt_nonneg _) hc) (norm_nonneg _)
    nlinarith [norm_nonneg (Δ.toEuclideanLin x)]
  have hle := opNormRect_mulVec_le Δ x
  rw [hy_eq] at hle
  nlinarith

/-- **Exact Blockwise Dual-Norm Optimality (`blockwise_dual_norm_optimality`):**
For ANY `P, Q, B : ℕ`, matrix `E : Rect (P * B) (Q * B)`, and per-block spectral radius `c ≥ 0`:
1. (**Upper Bound**) Every blockwise-bounded update `Δ` (`∀ p q, opNormRect Δ_{p,q} ≤ c`) satisfies
   `⟨E, Δ⟩_F ≤ c * blockwiseNuclearNorm E`.
2. (**Per-Block Feasibility & Global Spectral Cap**) Independent per-block polar
   `Δ* := c • blockwisePartialPolar E` satisfies `∀ p q, opNormRect Δ*_{p,q} ≤ c` and
   `opNormRect Δ* ≤ √(P * Q) * c`.
3. (**Exact Attainment**) `⟨E, Δ*⟩_F = c * blockwiseNuclearNorm E`.
4. (**Frobenius Alignment Lower Bound**) `c * ‖E‖_F ≤ c * blockwiseNuclearNorm E` (so independent
   blockwise partial polar strictly dominates or matches Frobenius-normalized steepest descent in
   gradient alignment!). -/
theorem blockwise_dual_norm_optimality {P Q B : ℕ} (E : Rect (P * B) (Q * B))
    {c : ℝ} (hc : 0 ≤ c) :
    let ΔStar : Rect (P * B) (Q * B) := c • blockwisePartialPolar E
    (∀ Δ : Rect (P * B) (Q * B),
      (∀ p q, opNormRect (blockExtract Δ p q) ≤ c) →
      frobInner E Δ ≤ c * blockwiseNuclearNorm E) ∧
    (∀ p q, opNormRect (blockExtract ΔStar p q) ≤ c) ∧
    opNormRect ΔStar ≤ Real.sqrt ((P * Q : ℕ) : ℝ) * c ∧
    frobInner E ΔStar = c * blockwiseNuclearNorm E ∧
    c * Real.sqrt (frobSqRect E) ≤ c * blockwiseNuclearNorm E := by
  dsimp only
  let ΔStar : Rect (P * B) (Q * B) := c • blockwisePartialPolar E
  have hzero_of_opNorm : ∀ (M : Rect B B), opNormRect M ≤ 0 → M = 0 := by
    intro M hM0
    ext i j
    have hej : ∀ x : Vec B, M.toEuclideanLin x = 0 := by
      intro x
      have h1 : ‖M.toEuclideanLin x‖ ≤ 0 := by
        have := (opNormRect_le_iff le_rfl).mp hM0 x
        linarith
      exact norm_le_zero_iff.mp h1
    let ej : Vec B := (EuclideanSpace.equiv (Fin B) ℝ).symm (fun k => if k = j then 1 else 0)
    have h0 := congrArg (fun v : Vec B => v.ofLp i) (hej ej)
    rw [toEuclideanLin_ofLp, Matrix.mulVec] at h0
    unfold dotProduct at h0
    have hsum : ∑ k : Fin B, M i k * ej.ofLp k = M i j := by
      rw [Finset.sum_eq_single j]
      · simp [ej]
      · intro k _ hkj; simp [ej, hkj]
      · intro h; exact absurd (Finset.mem_univ _) h
    simpa [hsum] using h0
  have hupper : ∀ Δ : Rect (P * B) (Q * B),
      (∀ p q, opNormRect (blockExtract Δ p q) ≤ c) →
      frobInner E Δ ≤ c * blockwiseNuclearNorm E := by
    intro Δ hΔ
    rw [frobInner_blockExtract]
    unfold blockwiseNuclearNorm
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun p _ => ?_)
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun q _ => ?_)
    by_cases hc0 : c = 0
    · subst hc0
      have hblk0 : blockExtract Δ p q = 0 := hzero_of_opNorm _ (hΔ p q)
      rw [hblk0, zero_mul]
      unfold frobInner; simp
    · have hcpos : 0 < c := lt_of_le_of_ne hc (Ne.symm hc0)
      have hscaled : opNormRect (c⁻¹ • blockExtract Δ p q) ≤ 1 := by
        rw [opNormRect_smul_eq, abs_of_nonneg (inv_nonneg.mpr hc)]
        calc c⁻¹ * opNormRect (blockExtract Δ p q)
            ≤ c⁻¹ * c := mul_le_mul_of_nonneg_left (hΔ p q) (inv_nonneg.mpr hc)
          _ = 1 := inv_mul_cancel₀ (ne_of_gt hcpos)
      have hdual := rect_spectral_nuclear_duality (blockExtract E p q) (c⁻¹ • blockExtract Δ p q) hscaled
      have hip_smul : frobInner (blockExtract E p q) (c⁻¹ • blockExtract Δ p q) =
          c⁻¹ * frobInner (blockExtract E p q) (blockExtract Δ p q) := by
        rw [frobInner_symm, frobInner_smul_left, frobInner_symm]
      rw [hip_smul] at hdual
      have hmul := mul_le_mul_of_nonneg_left hdual hc
      have hlhs : c * (c⁻¹ * frobInner (blockExtract E p q) (blockExtract Δ p q)) =
          frobInner (blockExtract E p q) (blockExtract Δ p q) := by
        rw [← mul_assoc, mul_inv_cancel₀ (ne_of_gt hcpos), one_mul]
      linarith
  have hblk_star : ∀ p q, blockExtract ΔStar p q = c • partialPolar (blockExtract E p q) := by
    intro p q
    ext i j
    change (c • blockwisePartialPolar E) (finProdFinEquiv (p, i)) (finProdFinEquiv (q, j)) = _
    simp only [Matrix.smul_apply, smul_eq_mul]
    unfold blockwisePartialPolar blockAssemble
    simp
  have hfeas : ∀ p q, opNormRect (blockExtract ΔStar p q) ≤ c := by
    intro p q
    rw [hblk_star p q, opNormRect_smul_eq, abs_of_nonneg hc]
    calc c * opNormRect (partialPolar (blockExtract E p q))
        ≤ c * 1 := mul_le_mul_of_nonneg_left (rect_partialPolar_isDualWitness _).1 hc
      _ = c := mul_one c
  have hglob : opNormRect ΔStar ≤ Real.sqrt ((P * Q : ℕ) : ℝ) * c :=
    blockwise_opNorm_le ΔStar hc hfeas
  have hatt : frobInner E ΔStar = c * blockwiseNuclearNorm E := by
    rw [frobInner_blockExtract]
    unfold blockwiseNuclearNorm
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun p _ => ?_)
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun q _ => ?_)
    rw [hblk_star p q, frobInner_symm, frobInner_smul_left, frobInner_symm,
        rect_partialPolar_attains]
  have hfrob_le_nuc : Real.sqrt (frobSqRect E) ≤ blockwiseNuclearNorm E := by
    have hsqrt_sum_le : ∀ (s : Finset (Fin P × Fin Q)) (f : Fin P × Fin Q → ℝ), (∀ a ∈ s, 0 ≤ f a) →
        Real.sqrt (∑ a ∈ s, f a ^ 2) ≤ ∑ a ∈ s, f a := by
      intro s f hf
      rw [Real.sqrt_le_iff]
      refine ⟨Finset.sum_nonneg hf, ?_⟩
      induction s using Finset.induction_on with
      | empty => simp
      | @insert a s ha ih =>
        rw [Finset.sum_insert ha, Finset.sum_insert ha, add_sq]
        have hih := ih (fun b hb => hf b (Finset.mem_insert_of_mem hb))
        have hcross : 0 ≤ 2 * f a * ∑ b ∈ s, f b :=
          mul_nonneg (mul_nonneg (by norm_num) (hf a (Finset.mem_insert_self a s)))
            (Finset.sum_nonneg (fun b hb => hf b (Finset.mem_insert_of_mem hb)))
        linarith
    have hblk_frob_le : ∀ p q,
        Real.sqrt (frobSqRect (blockExtract E p q)) ≤ nuclearNormRect (blockExtract E p q) :=
      fun p q => (rectNS_alignment_lower (blockExtract E p q) 0).trans
        (rectNS_alignment_upper (blockExtract E p q) 0)
    have hflat : frobSqRect E = ∑ pq : Fin P × Fin Q, Real.sqrt (frobSqRect (blockExtract E pq.1 pq.2)) ^ 2 := by
      rw [frobSqRect_blockExtract, Fintype.sum_prod_type]
      refine Finset.sum_congr rfl (fun p _ => Finset.sum_congr rfl (fun q _ => ?_))
      exact (Real.sq_sqrt (frobSqRect_nonneg _)).symm
    calc Real.sqrt (frobSqRect E)
        = Real.sqrt (∑ pq : Fin P × Fin Q, Real.sqrt (frobSqRect (blockExtract E pq.1 pq.2)) ^ 2) := by
          rw [hflat]
      _ ≤ ∑ pq : Fin P × Fin Q, Real.sqrt (frobSqRect (blockExtract E pq.1 pq.2)) :=
          hsqrt_sum_le Finset.univ _ (fun _ _ => Real.sqrt_nonneg _)
      _ = ∑ p : Fin P, ∑ q : Fin Q, Real.sqrt (frobSqRect (blockExtract E p q)) :=
          Fintype.sum_prod_type _
      _ ≤ ∑ p : Fin P, ∑ q : Fin Q, nuclearNormRect (blockExtract E p q) :=
          Finset.sum_le_sum (fun p _ => Finset.sum_le_sum (fun q _ => hblk_frob_le p q))
  exact ⟨hupper, hfeas, hglob, hatt, mul_le_mul_of_nonneg_left hfrob_le_nuc hc⟩

/-- Squared block-`ℓ₂`-of-spectral norm `∑_{p, q} opNormRect(Δ_{p,q})²`. -/
noncomputable def blockwiseSpectralL2Sq {P Q B : ℕ} (Δ : Rect (P * B) (Q * B)) : ℝ :=
  ∑ p : Fin P, ∑ q : Fin Q, opNormRect (blockExtract Δ p q) ^ 2

theorem blockwiseSpectralL2Sq_nonneg {P Q B : ℕ} (Δ : Rect (P * B) (Q * B)) :
    0 ≤ blockwiseSpectralL2Sq Δ :=
  Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => sq_nonneg _))

/-- **Block-`ℓ₂`-of-Spectral Global Coupling Bound (`blockwise_opNorm_le_l2_spectral`):**
For ANY `P × Q` block partition `Δ : Rect (P * B) (Q * B)`:
1. `opNormRect Δ ≤ √(∑_{p, q} opNormRect(Δ_{p,q})²)`.
2. In particular, ANY update in the unit block-`ℓ₂`-of-spectral ball (`∑_{p, q} ‖Δ_{p,q}‖₂² ≤ 1`)
   satisfies global `opNormRect Δ ≤ 1`! -/
theorem blockwise_opNorm_le_l2_spectral {P Q B : ℕ} (Δ : Rect (P * B) (Q * B)) :
    opNormRect Δ ≤ Real.sqrt (blockwiseSpectralL2Sq Δ) ∧
    (blockwiseSpectralL2Sq Δ ≤ 1 → opNormRect Δ ≤ 1) := by
  have hmain : opNormRect Δ ≤ Real.sqrt (blockwiseSpectralL2Sq Δ) := by
    rw [opNormRect_le_iff (Real.sqrt_nonneg _)]
    intro x
    have hslice_sq : ∀ p : Fin P,
        ‖vecSlice (Δ.toEuclideanLin x) p‖ ^ 2 ≤
          (∑ q : Fin Q, opNormRect (blockExtract Δ p q) ^ 2) * ‖x‖ ^ 2 := by
      intro p
      have htri : ‖vecSlice (Δ.toEuclideanLin x) p‖ ≤
          ∑ q : Fin Q, opNormRect (blockExtract Δ p q) * ‖vecSlice x q‖ := by
        rw [vecSlice_toEuclideanLin]
        calc ‖∑ q : Fin Q, (blockExtract Δ p q).toEuclideanLin (vecSlice x q)‖
            ≤ ∑ q : Fin Q, ‖(blockExtract Δ p q).toEuclideanLin (vecSlice x q)‖ :=
              norm_sum_le _ _
          _ ≤ ∑ q : Fin Q, opNormRect (blockExtract Δ p q) * ‖vecSlice x q‖ :=
              Finset.sum_le_sum (fun q _ => opNormRect_mulVec_le (blockExtract Δ p q) (vecSlice x q))
      have hcs : (∑ q : Fin Q, opNormRect (blockExtract Δ p q) * ‖vecSlice x q‖) ^ 2 ≤
          (∑ q : Fin Q, opNormRect (blockExtract Δ p q) ^ 2) * ‖x‖ ^ 2 := by
        have h1 := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin Q))
          (fun q => opNormRect (blockExtract Δ p q)) (fun q => ‖vecSlice x q‖)
        simpa [vecSlice_norm_sq_sum x] using h1
      exact (pow_le_pow_left₀ (norm_nonneg _) htri 2).trans hcs
    have hnorm_sq : ‖Δ.toEuclideanLin x‖ ^ 2 ≤
        (Real.sqrt (blockwiseSpectralL2Sq Δ) * ‖x‖) ^ 2 := by
      rw [← vecSlice_norm_sq_sum (Δ.toEuclideanLin x)]
      calc ∑ p : Fin P, ‖vecSlice (Δ.toEuclideanLin x) p‖ ^ 2
          ≤ ∑ p : Fin P, (∑ q : Fin Q, opNormRect (blockExtract Δ p q) ^ 2) * ‖x‖ ^ 2 :=
            Finset.sum_le_sum (fun p _ => hslice_sq p)
        _ = blockwiseSpectralL2Sq Δ * ‖x‖ ^ 2 := by
            unfold blockwiseSpectralL2Sq; rw [← Finset.sum_mul]
        _ = (Real.sqrt (blockwiseSpectralL2Sq Δ) * ‖x‖) ^ 2 := by
            rw [mul_pow, Real.sq_sqrt (blockwiseSpectralL2Sq_nonneg Δ)]
    nlinarith [norm_nonneg (Δ.toEuclideanLin x),
      mul_nonneg (Real.sqrt_nonneg (blockwiseSpectralL2Sq Δ)) (norm_nonneg x)]
  refine ⟨hmain, fun hle => ?_⟩
  exact hmain.trans ((Real.sqrt_le_sqrt hle).trans (by norm_num))

/-- Scaled spectral-nuclear duality: `⟨E, X⟩_F ≤ opNormRect X * nuclearNormRect E` for all `E, X`. -/
theorem frobInner_le_opNorm_mul_nuclearNorm {m n : ℕ} (E X : Rect m n) :
    frobInner E X ≤ opNormRect X * nuclearNormRect E := by
  by_cases hpos : 0 < opNormRect X
  · have hscaled : opNormRect ((opNormRect X)⁻¹ • X) ≤ 1 := by
      rw [opNormRect_smul_eq, abs_of_nonneg (inv_nonneg.mpr (le_of_lt hpos)),
          inv_mul_cancel₀ (ne_of_gt hpos)]
    have hdual := rect_spectral_nuclear_duality E ((opNormRect X)⁻¹ • X) hscaled
    have hip : frobInner E ((opNormRect X)⁻¹ • X) = (opNormRect X)⁻¹ * frobInner E X := by
      rw [frobInner_symm, frobInner_smul_left, frobInner_symm]
    rw [hip] at hdual
    have hmul := mul_le_mul_of_nonneg_left hdual (le_of_lt hpos)
    have hlhs : opNormRect X * ((opNormRect X)⁻¹ * frobInner E X) = frobInner E X := by
      rw [← mul_assoc, mul_inv_cancel₀ (ne_of_gt hpos), one_mul]
    linarith
  · have hX0_norm : opNormRect X = 0 := le_antisymm (not_lt.mp hpos) (opNormRect_nonneg X)
    have hX0 : X = 0 := by
      ext i j
      have hlin : ∀ x : Vec n, X.toEuclideanLin x = 0 := by
        intro x
        have h1 := (opNormRect_le_iff le_rfl).mp (le_of_eq hX0_norm) x
        exact norm_le_zero_iff.mp (by linarith)
      let ej : Vec n := (EuclideanSpace.equiv (Fin n) ℝ).symm (fun k => if k = j then 1 else 0)
      have h0 := congrArg (fun v : Vec m => v.ofLp i) (hlin ej)
      rw [toEuclideanLin_ofLp, Matrix.mulVec] at h0
      unfold dotProduct at h0
      have hsum : ∑ k : Fin n, X i k * ej.ofLp k = X i j := by
        rw [Finset.sum_eq_single j]
        · simp [ej]
        · intro k _ hkj; simp [ej, hkj]
        · intro h; exact absurd (Finset.mem_univ _) h
      simpa [hsum] using h0
    rw [hX0_norm, hX0, zero_mul]
    unfold frobInner; simp

/-- Squared block-`ℓ₂`-of-nuclear norm `∑_{p, q} nuclearNormRect(E_{p,q})²`. -/
noncomputable def blockwiseNuclearL2Sq {P Q B : ℕ} (E : Rect (P * B) (Q * B)) : ℝ :=
  ∑ p : Fin P, ∑ q : Fin Q, nuclearNormRect (blockExtract E p q) ^ 2

theorem blockwiseNuclearL2Sq_nonneg {P Q B : ℕ} (E : Rect (P * B) (Q * B)) :
    0 ≤ blockwiseNuclearL2Sq E :=
  Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => sq_nonneg _))

/-- ATG-optimal per-block weight `α*_{p, q} = ‖E_{p, q}‖_* / √(∑_{p', q'} ‖E_{p', q'}‖_*²)`
(with exact `0` branch when all blocks vanish). -/
noncomputable def blockwiseNuclearWeight {P Q B : ℕ} (E : Rect (P * B) (Q * B))
    (p : Fin P) (q : Fin Q) : ℝ :=
  if 0 < blockwiseNuclearL2Sq E then
    nuclearNormRect (blockExtract E p q) / Real.sqrt (blockwiseNuclearL2Sq E)
  else 0

/-- ATG-optimal nuclear-weighted `ℓ₂`-of-spectral blockwise polar update:
`Δ*_{p, q} = α*_{p, q} • partialPolar(E_{p, q})`. -/
noncomputable def blockwiseNuclearL2Polar {P Q B : ℕ} (E : Rect (P * B) (Q * B)) :
    Rect (P * B) (Q * B) :=
  blockAssemble (fun p q => blockwiseNuclearWeight E p q • partialPolar (blockExtract E p q))

/-- **FLAGSHIP ATG-OPTIMAL NUCLEAR-WEIGHTED `ℓ₂`-OF-SPECTRAL BLOCKWISE POLAR DUAL
(`blockwise_nuclear_l2_polar_optimal`):**
Maximizing `⟨E, Δ⟩_F = ∑_{p, q} ⟨E_{p, q}, Δ_{p, q}⟩_F` over the unit block-`ℓ₂`-of-spectral ball
`∑_{p, q} opNormRect(Δ_{p, q})² ≤ 1` (which guarantees global `opNormRect Δ ≤ 1`!):
1. (**Exact Dual Upper Bound**) Every `Δ` with `blockwiseSpectralL2Sq Δ ≤ 1` satisfies
   `⟨E, Δ⟩_F ≤ √(∑_{p, q} ‖E_{p, q}‖_*²)`.
2. (**Unit Block-`ℓ₂` & Global Spectral Feasibility**) `Δ* := blockwiseNuclearL2Polar E` satisfies
   `blockwiseSpectralL2Sq Δ* ≤ 1` AND global `opNormRect Δ* ≤ 1`.
3. (**Exact Attainment**) `⟨E, Δ*⟩_F = √(∑_{p, q} ‖E_{p, q}‖_*²)`.
4. (**Guaranteed Unattenuated Frobenius Alignment**) `‖E‖_F ≤ ⟨E, Δ*⟩_F` ALWAYS (eliminating the
   `1 / √(P Q)` Frobenius-alignment collapse of uniform blockwise scaling!). -/
theorem blockwise_nuclear_l2_polar_optimal {P Q B : ℕ} (E : Rect (P * B) (Q * B)) :
    let ΔStar := blockwiseNuclearL2Polar E
    (∀ Δ : Rect (P * B) (Q * B),
      blockwiseSpectralL2Sq Δ ≤ 1 →
      frobInner E Δ ≤ Real.sqrt (blockwiseNuclearL2Sq E)) ∧
    blockwiseSpectralL2Sq ΔStar ≤ 1 ∧
    opNormRect ΔStar ≤ 1 ∧
    frobInner E ΔStar = Real.sqrt (blockwiseNuclearL2Sq E) ∧
    Real.sqrt (frobSqRect E) ≤ frobInner E ΔStar := by
  dsimp only
  let ΔStar := blockwiseNuclearL2Polar E
  have hα_nn : ∀ p q, 0 ≤ blockwiseNuclearWeight E p q := by
    intro p q
    unfold blockwiseNuclearWeight
    split_ifs
    · exact div_nonneg (nuclearNormRect_nonneg _) (Real.sqrt_nonneg _)
    · exact le_rfl
  have hupper : ∀ Δ : Rect (P * B) (Q * B),
      blockwiseSpectralL2Sq Δ ≤ 1 →
      frobInner E Δ ≤ Real.sqrt (blockwiseNuclearL2Sq E) := by
    intro Δ hΔ
    have hsum_le : frobInner E Δ ≤
        ∑ pq : Fin P × Fin Q, opNormRect (blockExtract Δ pq.1 pq.2) *
          nuclearNormRect (blockExtract E pq.1 pq.2) := by
      rw [frobInner_blockExtract, Fintype.sum_prod_type]
      exact Finset.sum_le_sum (fun p _ => Finset.sum_le_sum (fun q _ =>
        frobInner_le_opNorm_mul_nuclearNorm (blockExtract E p q) (blockExtract Δ p q)))
    have hcs : (∑ pq : Fin P × Fin Q, opNormRect (blockExtract Δ pq.1 pq.2) *
          nuclearNormRect (blockExtract E pq.1 pq.2)) ^ 2 ≤
        blockwiseSpectralL2Sq Δ * blockwiseNuclearL2Sq E := by
      have h1 := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin P × Fin Q))
        (fun pq => opNormRect (blockExtract Δ pq.1 pq.2))
        (fun pq => nuclearNormRect (blockExtract E pq.1 pq.2))
      simpa only [Fintype.sum_prod_type, blockwiseSpectralL2Sq, blockwiseNuclearL2Sq] using h1
    have hcs1 : (∑ pq : Fin P × Fin Q, opNormRect (blockExtract Δ pq.1 pq.2) *
          nuclearNormRect (blockExtract E pq.1 pq.2)) ^ 2 ≤
        Real.sqrt (blockwiseNuclearL2Sq E) ^ 2 := by
      rw [Real.sq_sqrt (blockwiseNuclearL2Sq_nonneg E)]
      calc (∑ pq : Fin P × Fin Q, opNormRect (blockExtract Δ pq.1 pq.2) *
              nuclearNormRect (blockExtract E pq.1 pq.2)) ^ 2
          ≤ blockwiseSpectralL2Sq Δ * blockwiseNuclearL2Sq E := hcs
        _ ≤ 1 * blockwiseNuclearL2Sq E :=
            mul_le_mul_of_nonneg_right hΔ (blockwiseNuclearL2Sq_nonneg E)
        _ = blockwiseNuclearL2Sq E := one_mul _
    have hsum_nn : 0 ≤ ∑ pq : Fin P × Fin Q, opNormRect (blockExtract Δ pq.1 pq.2) *
        nuclearNormRect (blockExtract E pq.1 pq.2) :=
      Finset.sum_nonneg (fun pq _ => mul_nonneg (opNormRect_nonneg _) (nuclearNormRect_nonneg _))
    have hsqrt : ∑ pq : Fin P × Fin Q, opNormRect (blockExtract Δ pq.1 pq.2) *
        nuclearNormRect (blockExtract E pq.1 pq.2) ≤ Real.sqrt (blockwiseNuclearL2Sq E) := by
      nlinarith [Real.sqrt_nonneg (blockwiseNuclearL2Sq E)]
    exact hsum_le.trans hsqrt
  have hfeas_l2 : blockwiseSpectralL2Sq ΔStar ≤ 1 := by
    unfold blockwiseSpectralL2Sq
    have hblk_sq : ∀ p q,
        opNormRect (blockExtract ΔStar p q) ^ 2 ≤ blockwiseNuclearWeight E p q ^ 2 := by
      intro p q
      dsimp only [ΔStar, blockwiseNuclearL2Polar]
      rw [blockExtract_blockAssemble, opNormRect_smul_eq, abs_of_nonneg (hα_nn p q)]
      have h1 : blockwiseNuclearWeight E p q * opNormRect (partialPolar (blockExtract E p q)) ≤
          blockwiseNuclearWeight E p q * 1 :=
        mul_le_mul_of_nonneg_left (rect_partialPolar_isDualWitness _).1 (hα_nn p q)
      rw [mul_one] at h1
      exact pow_le_pow_left₀ (mul_nonneg (hα_nn p q) (opNormRect_nonneg _)) h1 2
    calc ∑ p : Fin P, ∑ q : Fin Q, opNormRect (blockExtract ΔStar p q) ^ 2
        ≤ ∑ p : Fin P, ∑ q : Fin Q, blockwiseNuclearWeight E p q ^ 2 :=
          Finset.sum_le_sum (fun p _ => Finset.sum_le_sum (fun q _ => hblk_sq p q))
      _ ≤ 1 := by
          by_cases hpos : 0 < blockwiseNuclearL2Sq E
          · have hsum_eq : ∑ p : Fin P, ∑ q : Fin Q, blockwiseNuclearWeight E p q ^ 2 = 1 := by
              have hterm : ∀ p q, blockwiseNuclearWeight E p q ^ 2 =
                  nuclearNormRect (blockExtract E p q) ^ 2 / blockwiseNuclearL2Sq E := by
                intro p q
                unfold blockwiseNuclearWeight
                simp only [hpos, ↓reduceIte, div_pow, Real.sq_sqrt (le_of_lt hpos)]
              simp_rw [hterm, ← Finset.sum_div]
              exact div_self (ne_of_gt hpos)
            linarith
          · have hterm : ∀ p q, blockwiseNuclearWeight E p q ^ 2 = 0 := by
              intro p q; unfold blockwiseNuclearWeight; simp [hpos]
            simp_rw [hterm]
            simp
  have hglob : opNormRect ΔStar ≤ 1 := (blockwise_opNorm_le_l2_spectral ΔStar).2 hfeas_l2
  have hatt : frobInner E ΔStar = Real.sqrt (blockwiseNuclearL2Sq E) := by
    rw [frobInner_blockExtract]
    have hterm : ∀ p q, frobInner (blockExtract E p q) (blockExtract ΔStar p q) =
        blockwiseNuclearWeight E p q * nuclearNormRect (blockExtract E p q) := by
      intro p q
      dsimp only [ΔStar, blockwiseNuclearL2Polar]
      rw [blockExtract_blockAssemble, frobInner_symm, frobInner_smul_left, frobInner_symm,
          rect_partialPolar_attains]
    simp_rw [hterm]
    by_cases hpos : 0 < blockwiseNuclearL2Sq E
    · have hterm2 : ∀ p q, blockwiseNuclearWeight E p q * nuclearNormRect (blockExtract E p q) =
          nuclearNormRect (blockExtract E p q) ^ 2 / Real.sqrt (blockwiseNuclearL2Sq E) := by
        intro p q
        unfold blockwiseNuclearWeight
        simp only [hpos, ↓reduceIte]
        ring
      simp_rw [hterm2, ← Finset.sum_div]
      change blockwiseNuclearL2Sq E / Real.sqrt (blockwiseNuclearL2Sq E) =
        Real.sqrt (blockwiseNuclearL2Sq E)
      have hne : Real.sqrt (blockwiseNuclearL2Sq E) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hpos)
      field_simp [hne]
      exact (Real.sq_sqrt (le_of_lt hpos)).symm
    · have h0 : blockwiseNuclearL2Sq E = 0 := le_antisymm (not_lt.mp hpos) (blockwiseNuclearL2Sq_nonneg E)
      have hterm2 : ∀ p q, blockwiseNuclearWeight E p q * nuclearNormRect (blockExtract E p q) = 0 := by
        intro p q; unfold blockwiseNuclearWeight; simp [hpos]
      simp_rw [hterm2]
      simp [h0]
  have hfrob : Real.sqrt (frobSqRect E) ≤ frobInner E ΔStar := by
    rw [hatt]
    refine Real.sqrt_le_sqrt ?_
    rw [frobSqRect_blockExtract]
    unfold blockwiseNuclearL2Sq
    refine Finset.sum_le_sum (fun p _ => Finset.sum_le_sum (fun q _ => ?_))
    have h1 : Real.sqrt (frobSqRect (blockExtract E p q)) ≤ nuclearNormRect (blockExtract E p q) :=
      (rectNS_alignment_lower (blockExtract E p q) 0).trans
        (rectNS_alignment_upper (blockExtract E p q) 0)
    have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg _) h1 2
    rwa [Real.sq_sqrt (frobSqRect_nonneg _)] at hsq
  exact ⟨hupper, hfeas_l2, hglob, hatt, hfrob⟩

/-- **Nuclear-Weighted `ℓ₂`-of-Spectral Blockwise Polar Dominates Uniform `1 / √(P Q)` Scaling
(`blockwise_nuclear_l2_dominates_uniform`):**
For EVERY nonempty block grid (`0 < P`, `0 < Q`) and EVERY gradient matrix `E`:
1. Both uniform scaled polar `Δ_unif := (√(P Q))⁻¹ • blockwisePartialPolar E` and ATG-optimal
   nuclear-weighted polar `Δ* := blockwiseNuclearL2Polar E` satisfy global `opNormRect ≤ 1`.
2. `⟨E, Δ_unif⟩_F ≤ ⟨E, Δ*⟩_F ≤ √(P Q) * ⟨E, Δ_unif⟩_F` (universal dominance, with `√(P Q)×` as
   the exact maximum possible anisotropy gain!). -/
theorem blockwise_nuclear_l2_dominates_uniform {P Q B : ℕ} (hP : 0 < P) (hQ : 0 < Q)
    (E : Rect (P * B) (Q * B)) :
    let ΔUnif := (Real.sqrt ((P * Q : ℕ) : ℝ))⁻¹ • blockwisePartialPolar E
    let ΔStar := blockwiseNuclearL2Polar E
    opNormRect ΔUnif ≤ 1 ∧
    opNormRect ΔStar ≤ 1 ∧
    frobInner E ΔUnif = blockwiseNuclearNorm E / Real.sqrt ((P * Q : ℕ) : ℝ) ∧
    frobInner E ΔUnif ≤ frobInner E ΔStar ∧
    frobInner E ΔStar ≤ Real.sqrt ((P * Q : ℕ) : ℝ) * frobInner E ΔUnif := by
  dsimp only
  let ΔUnif := (Real.sqrt ((P * Q : ℕ) : ℝ))⁻¹ • blockwisePartialPolar E
  let ΔStar := blockwiseNuclearL2Polar E
  have hPQ_pos : (0 : ℝ) < ((P * Q : ℕ) : ℝ) := Nat.cast_pos.mpr (Nat.mul_pos hP hQ)
  have hsqrtPQ_pos : 0 < Real.sqrt ((P * Q : ℕ) : ℝ) := Real.sqrt_pos.mpr hPQ_pos
  have hc_nn : 0 ≤ (Real.sqrt ((P * Q : ℕ) : ℝ))⁻¹ := inv_nonneg.mpr (le_of_lt hsqrtPQ_pos)
  have hopt_unif := blockwise_dual_norm_optimality E hc_nn
  have hopt_star := blockwise_nuclear_l2_polar_optimal E
  have hop_unif : opNormRect ΔUnif ≤ 1 := by
    have h1 := hopt_unif.2.2.1
    rw [mul_inv_cancel₀ (ne_of_gt hsqrtPQ_pos)] at h1
    exact h1
  have hip_unif : frobInner E ΔUnif = blockwiseNuclearNorm E / Real.sqrt ((P * Q : ℕ) : ℝ) := by
    rw [hopt_unif.2.2.2.1, inv_mul_eq_div]
  have hdom : frobInner E ΔUnif ≤ frobInner E ΔStar := by
    rw [hip_unif, hopt_star.2.2.2.1, div_le_iff₀ hsqrtPQ_pos]
    have hcs : blockwiseNuclearNorm E ^ 2 ≤ ((P * Q : ℕ) : ℝ) * blockwiseNuclearL2Sq E := by
      have h1 := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin P × Fin Q))
        (fun _ => (1 : ℝ)) (fun pq => nuclearNormRect (blockExtract E pq.1 pq.2))
      have hcard : (∑ _pq : Fin P × Fin Q, (1 : ℝ) ^ 2) = ((P * Q : ℕ) : ℝ) := by
        simp [Fintype.card_prod, Nat.cast_mul]
      simpa only [one_mul, hcard, Fintype.sum_prod_type, blockwiseNuclearNorm, blockwiseNuclearL2Sq] using h1
    have hsq : blockwiseNuclearNorm E ^ 2 ≤
        (Real.sqrt (blockwiseNuclearL2Sq E) * Real.sqrt ((P * Q : ℕ) : ℝ)) ^ 2 := by
      rw [mul_pow, Real.sq_sqrt (blockwiseNuclearL2Sq_nonneg E), Real.sq_sqrt (le_of_lt hPQ_pos)]
      linarith
    have hnn_nuc : 0 ≤ blockwiseNuclearNorm E :=
      Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => nuclearNormRect_nonneg _))
    nlinarith [mul_nonneg (Real.sqrt_nonneg (blockwiseNuclearL2Sq E)) (le_of_lt hsqrtPQ_pos)]
  have hcap : frobInner E ΔStar ≤ Real.sqrt ((P * Q : ℕ) : ℝ) * frobInner E ΔUnif := by
    rw [hip_unif, hopt_star.2.2.2.1, mul_div_cancel₀ _ (ne_of_gt hsqrtPQ_pos)]
    have hsum_sq_le : ∀ (s : Finset (Fin P × Fin Q)) (f : Fin P × Fin Q → ℝ), (∀ a ∈ s, 0 ≤ f a) →
        ∑ a ∈ s, f a ^ 2 ≤ (∑ a ∈ s, f a) ^ 2 := by
      intro s f hf
      induction s using Finset.induction_on with
      | empty => simp
      | @insert a s ha ih =>
        rw [Finset.sum_insert ha, Finset.sum_insert ha, add_sq]
        have hih := ih (fun b hb => hf b (Finset.mem_insert_of_mem hb))
        have hcross : 0 ≤ 2 * f a * ∑ b ∈ s, f b :=
          mul_nonneg (mul_nonneg (by norm_num) (hf a (Finset.mem_insert_self a s)))
            (Finset.sum_nonneg (fun b hb => hf b (Finset.mem_insert_of_mem hb)))
        linarith
    have hle : blockwiseNuclearL2Sq E ≤ blockwiseNuclearNorm E ^ 2 := by
      have h1 := hsum_sq_le Finset.univ (fun pq => nuclearNormRect (blockExtract E pq.1 pq.2))
        (fun _ _ => nuclearNormRect_nonneg _)
      simpa only [Fintype.sum_prod_type, blockwiseNuclearL2Sq, blockwiseNuclearNorm] using h1
    have hnn_nuc : 0 ≤ blockwiseNuclearNorm E :=
      Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => nuclearNormRect_nonneg _))
    calc Real.sqrt (blockwiseNuclearL2Sq E)
        ≤ Real.sqrt (blockwiseNuclearNorm E ^ 2) := Real.sqrt_le_sqrt hle
      _ = blockwiseNuclearNorm E := Real.sqrt_sq hnn_nuc
  exact ⟨hop_unif, hopt_star.2.2.1, hip_unif, hdom, hcap⟩

/-- **Sharp Anisotropic `√(P Q)×` Gain Witness (`blockwise_nuclear_l2_anisotropic_witness`):**
When 1 active tile `(0, 0)` out of `P · Q` holds `c • I_B` (`0 < P, Q, B, c`) and the other
`P · Q - 1` tiles vanish, ATG-optimal nuclear-weighted blockwise polar attains **exact `√(P Q)×`**
higher gradient alignment than uniform `1 / √(P Q)` scaling (both globally contractive `opNormRect ≤ 1`
by `blockwise_nuclear_l2_dominates_uniform`)! -/
theorem blockwise_nuclear_l2_anisotropic_witness {P Q B : ℕ} (hP : 0 < P) (hQ : 0 < Q) (hB : 0 < B)
    {c : ℝ} (hc : 0 < c) :
    let p0 : Fin P := ⟨0, hP⟩
    let q0 : Fin Q := ⟨0, hQ⟩
    let E : Rect (P * B) (Q * B) :=
      blockAssemble (fun p q => if p = p0 ∧ q = q0 then c • (1 : Rect B B) else 0)
    let ΔUnif := (Real.sqrt ((P * Q : ℕ) : ℝ))⁻¹ • blockwisePartialPolar E
    let ΔStar := blockwiseNuclearL2Polar E
    frobInner E ΔStar = (B : ℝ) * c ∧
    frobInner E ΔUnif = ((B : ℝ) * c) / Real.sqrt ((P * Q : ℕ) : ℝ) ∧
    frobInner E ΔStar = Real.sqrt ((P * Q : ℕ) : ℝ) * frobInner E ΔUnif ∧
    frobInner E ΔStar / frobInner E ΔUnif = Real.sqrt ((P * Q : ℕ) : ℝ) := by
  dsimp only
  let p0 : Fin P := ⟨0, hP⟩
  let q0 : Fin Q := ⟨0, hQ⟩
  let E : Rect (P * B) (Q * B) :=
    blockAssemble (fun p q => if p = p0 ∧ q = q0 then c • (1 : Rect B B) else 0)
  have hnuc_zero : nuclearNormRect (0 : Rect B B) = 0 := by
    unfold nuclearNormRect
    refine Finset.sum_eq_zero (fun i _ => ?_)
    rw [svdSingVal_eq_norm]; simp
  have hnuc_scale : nuclearNormRect (c • (1 : Rect B B)) = (B : ℝ) * c := by
    unfold nuclearNormRect
    have hterm : ∀ i : Fin B, svdSingVal (c • (1 : Rect B B)) i = c := by
      intro i
      rw [svdSingVal_eq_norm, map_smul, LinearMap.smul_apply, toEuclideanLin_one, norm_smul,
          Real.norm_of_nonneg (le_of_lt hc), (svdRightBasis _).orthonormal.1 i, mul_one]
    simp [hterm]
  have hnuc_blk : ∀ p q, nuclearNormRect (blockExtract E p q) =
      if p = p0 ∧ q = q0 then (B : ℝ) * c else 0 := by
    intro p q
    dsimp only [E]
    rw [blockExtract_blockAssemble]
    split_ifs with h
    · exact hnuc_scale
    · exact hnuc_zero
  have hsum_nuc : blockwiseNuclearNorm E = (B : ℝ) * c := by
    unfold blockwiseNuclearNorm
    simp_rw [hnuc_blk]
    rw [Finset.sum_eq_single p0]
    · rw [Finset.sum_eq_single q0]
      · simp
      · intro q _ hq; simp [hq]
      · intro h; exact absurd (Finset.mem_univ _) h
    · intro p _ hp
      refine Finset.sum_eq_zero (fun q _ => by simp [hp])
    · intro h; exact absurd (Finset.mem_univ _) h
  have hsum_l2 : blockwiseNuclearL2Sq E = ((B : ℝ) * c) ^ 2 := by
    unfold blockwiseNuclearL2Sq
    simp_rw [hnuc_blk]
    rw [Finset.sum_eq_single p0]
    · rw [Finset.sum_eq_single q0]
      · simp
      · intro q _ hq; simp [hq]
      · intro h; exact absurd (Finset.mem_univ _) h
    · intro p _ hp
      refine Finset.sum_eq_zero (fun q _ => by simp [hp])
    · intro h; exact absurd (Finset.mem_univ _) h
  have hBc_pos : 0 < (B : ℝ) * c := mul_pos (Nat.cast_pos.mpr hB) hc
  have hsqrtPQ_pos : 0 < Real.sqrt ((P * Q : ℕ) : ℝ) :=
    Real.sqrt_pos.mpr (Nat.cast_pos.mpr (Nat.mul_pos hP hQ))
  have hstar_eq : frobInner E (blockwiseNuclearL2Polar E) = (B : ℝ) * c := by
    rw [(blockwise_nuclear_l2_polar_optimal E).2.2.2.1, hsum_l2, Real.sqrt_sq (le_of_lt hBc_pos)]
  have hunif_eq : frobInner E ((Real.sqrt ((P * Q : ℕ) : ℝ))⁻¹ • blockwisePartialPolar E) =
      ((B : ℝ) * c) / Real.sqrt ((P * Q : ℕ) : ℝ) := by
    rw [(blockwise_nuclear_l2_dominates_uniform hP hQ E).2.2.1, hsum_nuc]
  refine ⟨hstar_eq, hunif_eq, ?_, ?_⟩
  · rw [hstar_eq, hunif_eq, mul_div_cancel₀ _ (ne_of_gt hsqrtPQ_pos)]
  · rw [hstar_eq, hunif_eq]
    field_simp [ne_of_gt hBc_pos, ne_of_gt hsqrtPQ_pos]

/-- Every extracted sub-block `(p, q)` has operator norm bounded by the full matrix operator norm:
`opNormRect (blockExtract Δ p q) ≤ opNormRect Δ`. -/
theorem blockExtract_opNorm_le {P Q B : ℕ} (Δ : Rect (P * B) (Q * B))
    (p : Fin P) (q : Fin Q) :
    opNormRect (blockExtract Δ p q) ≤ opNormRect Δ := by
  rw [opNormRect_le_iff (opNormRect_nonneg Δ)]
  intro v
  let x : Vec (Q * B) :=
    (EuclideanSpace.equiv (Fin (Q * B)) ℝ).symm (fun idx =>
      if (finProdFinEquiv.symm idx).1 = q then v.ofLp (finProdFinEquiv.symm idx).2 else 0)
  have hx_slice : ∀ q' : Fin Q, vecSlice x q' = if q' = q then v else 0 := by
    intro q'
    ext j
    change (if (finProdFinEquiv.symm (finProdFinEquiv (q', j))).1 = q then
        v.ofLp (finProdFinEquiv.symm (finProdFinEquiv (q', j))).2 else 0) = _
    simp only [Equiv.symm_apply_apply]
    split_ifs <;> simp
  have hx_norm : ‖x‖ = ‖v‖ := by
    have hsq : ‖x‖ ^ 2 = ‖v‖ ^ 2 := by
      rw [← vecSlice_norm_sq_sum x, Finset.sum_eq_single q]
      · simp [hx_slice q]
      · intro q' _ hq'; simp [hx_slice q', hq']
      · intro h; exact absurd (Finset.mem_univ _) h
    nlinarith [norm_nonneg x, norm_nonneg v]
  have hy_slice : vecSlice (Δ.toEuclideanLin x) p = (blockExtract Δ p q).toEuclideanLin v := by
    rw [vecSlice_toEuclideanLin, Finset.sum_eq_single q]
    · rw [hx_slice q]; simp
    · intro q' _ hq'; rw [hx_slice q']; simp [hq']
    · intro h; exact absurd (Finset.mem_univ _) h
  have hslice_le : ‖(blockExtract Δ p q).toEuclideanLin v‖ ≤ ‖Δ.toEuclideanLin x‖ := by
    have hsq : ‖(blockExtract Δ p q).toEuclideanLin v‖ ^ 2 ≤ ‖Δ.toEuclideanLin x‖ ^ 2 := by
      rw [← hy_slice, ← vecSlice_norm_sq_sum (Δ.toEuclideanLin x)]
      exact Finset.single_le_sum (f := fun p' => ‖vecSlice (Δ.toEuclideanLin x) p'‖ ^ 2)
        (fun _ _ => sq_nonneg _) (Finset.mem_univ p)
    nlinarith [norm_nonneg ((blockExtract Δ p q).toEuclideanLin v), norm_nonneg (Δ.toEuclideanLin x)]
  calc ‖(blockExtract Δ p q).toEuclideanLin v‖
      ≤ ‖Δ.toEuclideanLin x‖ := hslice_le
    _ ≤ opNormRect Δ * ‖x‖ := opNormRect_mulVec_le Δ x
    _ = opNormRect Δ * ‖v‖ := by rw [hx_norm]

/-- Block-diagonal matrix assembling `P` independent `B × B` diagonal blocks `T : Fin P → Rect B B`
(modeling each block-diagonal leg `B₁, B₂, B₃` of a Clos-3 linear map). -/
def blockDiagAssemble {P B : ℕ} (T : Fin P → Rect B B) : Rect (P * B) (P * B) :=
  blockAssemble (fun p q => if p = q then T p else 0)

/-- Upper spectral-norm bound for a block-diagonal matrix: `∀ p, opNormRect (T p) ≤ M →
opNormRect (blockDiagAssemble T) ≤ M` (exact `1×` coupling, zero cross-block inflation). -/
theorem blockDiag_opNorm_le {P B : ℕ} (T : Fin P → Rect B B) {M : ℝ} (hM : 0 ≤ M)
    (hT : ∀ p : Fin P, opNormRect (T p) ≤ M) :
    opNormRect (blockDiagAssemble T) ≤ M := by
  rw [opNormRect_le_iff hM]
  intro x
  have hslice_eq : ∀ p : Fin P,
      vecSlice ((blockDiagAssemble T).toEuclideanLin x) p = (T p).toEuclideanLin (vecSlice x p) := by
    intro p
    rw [vecSlice_toEuclideanLin]
    rw [Finset.sum_eq_single p]
    · unfold blockDiagAssemble; rw [blockExtract_blockAssemble]; simp
    · intro q _ hqp
      unfold blockDiagAssemble; rw [blockExtract_blockAssemble]
      have hne : p ≠ q := Ne.symm hqp
      simp [hne]
    · intro h; exact absurd (Finset.mem_univ _) h
  have hnorm_sq : ‖(blockDiagAssemble T).toEuclideanLin x‖ ^ 2 ≤ (M * ‖x‖) ^ 2 := by
    rw [← vecSlice_norm_sq_sum ((blockDiagAssemble T).toEuclideanLin x), mul_pow,
        ← vecSlice_norm_sq_sum x, Finset.mul_sum]
    refine Finset.sum_le_sum (fun p _ => ?_)
    rw [hslice_eq p]
    have h1 : ‖(T p).toEuclideanLin (vecSlice x p)‖ ≤ M * ‖vecSlice x p‖ :=
      (opNormRect_mulVec_le (T p) (vecSlice x p)).trans
        (mul_le_mul_of_nonneg_right (hT p) (norm_nonneg _))
    have h2 := pow_le_pow_left₀ (norm_nonneg _) h1 2
    rwa [mul_pow] at h2
  nlinarith [norm_nonneg ((blockDiagAssemble T).toEuclideanLin x), mul_nonneg hM (norm_nonneg x)]

theorem le_blockDiag_opNorm {P B : ℕ} (T : Fin P → Rect B B) (p : Fin P) :
    opNormRect (T p) ≤ opNormRect (blockDiagAssemble T) := by
  have h := blockExtract_opNorm_le (blockDiagAssemble T) p p
  simpa only [blockDiagAssemble, blockExtract_blockAssemble, ↓reduceIte] using h

/-- **Exact `1×` Spectral Coupling of Clos-3 Block-Diagonal Legs (`blockDiag_opNorm_eq_max`):**
Unlike dense `P × Q` block partitions (which incur up to `√(P Q)` cross-block spectral coupling),
a block-diagonal matrix `blockDiagAssemble T` (such as every leg of a Clos-3 map!) satisfies
`opNormRect (blockDiagAssemble T) = max_p opNormRect (T p)` for nonempty `0 < P` — ZERO cross-block
inflation (`1×` coupling)! -/
theorem blockDiag_opNorm_eq_max {P B : ℕ} (hP : 0 < P) (T : Fin P → Rect B B) :
    opNormRect (blockDiagAssemble T) =
      Finset.univ.sup' ⟨⟨0, hP⟩, Finset.mem_univ _⟩ (fun p : Fin P => opNormRect (T p)) := by
  set M := Finset.univ.sup' ⟨⟨0, hP⟩, Finset.mem_univ _⟩ (fun p : Fin P => opNormRect (T p))
  have hM_nn : 0 ≤ M :=
    (opNormRect_nonneg _).trans
      (Finset.le_sup' (f := fun p : Fin P => opNormRect (T p)) (Finset.mem_univ ⟨0, hP⟩))
  refine le_antisymm
    (blockDiag_opNorm_le T hM_nn (fun p =>
      Finset.le_sup' (f := fun p : Fin P => opNormRect (T p)) (Finset.mem_univ p))) ?_
  exact Finset.sup'_le _ _ (fun p _ => le_blockDiag_opNorm T p)

/-- **Unrestricted Global Spectral Optimality of Clos-3 Block-Diagonal Independent Polar
(`blockDiag_partialPolar_globally_optimal`):**
Because Clos-3 block-diagonal legs satisfy exact `1×` coupling (`blockDiag_opNorm_eq_max`),
independent per-block `partialPolar` achieves global `opNormRect ≤ 1` with **ZERO `1/√(PQ)` or
`α*` attenuation** AND maximizes `⟨blockDiagAssemble E_blk, Δ⟩_F` over **ALL arbitrary dense
matrices `Δ : Rect (P * B) (P * B)` with `opNormRect Δ ≤ 1`**, attaining the full unattenuated
sum `∑_p ‖E_p‖_*`! -/
theorem blockDiag_partialPolar_globally_optimal {P B : ℕ} (E_blk : Fin P → Rect B B) :
    let U_diag := blockDiagAssemble (fun p => partialPolar (E_blk p))
    opNormRect U_diag ≤ 1 ∧
    (∀ Δ : Rect (P * B) (P * B),
      opNormRect Δ ≤ 1 →
      frobInner (blockDiagAssemble E_blk) Δ ≤ ∑ p : Fin P, nuclearNormRect (E_blk p)) ∧
    frobInner (blockDiagAssemble E_blk) U_diag = ∑ p : Fin P, nuclearNormRect (E_blk p) := by
  dsimp only
  let U_diag := blockDiagAssemble (fun p => partialPolar (E_blk p))
  have hop : opNormRect U_diag ≤ 1 :=
    blockDiag_opNorm_le (fun p => partialPolar (E_blk p)) zero_le_one
      (fun p => (rect_partialPolar_isDualWitness (E_blk p)).1)
  have hfrob_any : ∀ (Δ : Rect (P * B) (P * B)),
      frobInner (blockDiagAssemble E_blk) Δ =
        ∑ p : Fin P, frobInner (E_blk p) (blockExtract Δ p p) := by
    intro Δ
    rw [frobInner_blockExtract]
    refine Finset.sum_congr rfl (fun p _ => ?_)
    rw [Finset.sum_eq_single p]
    · unfold blockDiagAssemble; rw [blockExtract_blockAssemble]; simp
    · intro q _ hqp
      unfold blockDiagAssemble; rw [blockExtract_blockAssemble]
      have hne : p ≠ q := Ne.symm hqp
      simp [hne, frobInner]
    · intro h; exact absurd (Finset.mem_univ _) h
  have hupper : ∀ Δ : Rect (P * B) (P * B),
      opNormRect Δ ≤ 1 →
      frobInner (blockDiagAssemble E_blk) Δ ≤ ∑ p : Fin P, nuclearNormRect (E_blk p) := by
    intro Δ hΔ
    rw [hfrob_any Δ]
    refine Finset.sum_le_sum (fun p _ => ?_)
    exact rect_spectral_nuclear_duality (E_blk p) (blockExtract Δ p p)
      ((blockExtract_opNorm_le Δ p p).trans hΔ)
  have hatt : frobInner (blockDiagAssemble E_blk) U_diag = ∑ p : Fin P, nuclearNormRect (E_blk p) := by
    rw [hfrob_any U_diag]
    refine Finset.sum_congr rfl (fun p _ => ?_)
    dsimp only [U_diag, blockDiagAssemble]
    rw [blockExtract_blockAssemble]
    simp only [↓reduceIte, rect_partialPolar_attains]
  exact ⟨hop, hupper, hatt⟩

/-- **Exact Blockwise Cubic NS FLOP Reduction (`blockwise_ns_flops_speedup`):**
Partitioning a `(P * B) × (Q * B)` matrix into `P × Q` tiles of size `B × B` gives reference
cubic NS FLOPs `4 T (P B) (Q B) B` (quadratic `O(d² B)`) vs dense `4 T (P B) (Q B) min(P B, Q B)`
(cubic `O(d³)`), yielding exact work ratio **`min P Q`** (strict reduction whenever `min P Q > 1`)! -/
theorem blockwise_ns_flops_speedup {P Q B T : ℕ} (hP : 0 < P) (hQ : 0 < Q)
    (hB : 0 < B) (hT : 0 < T) :
    blockwiseNSFlops (P * B) (Q * B) B T = 4 * T * (P * B) * (Q * B) * B ∧
    rectNSCubicFlops (P * B) (Q * B) T = min P Q * blockwiseNSFlops (P * B) (Q * B) B T ∧
    (rectNSCubicFlops (P * B) (Q * B) T : ℝ) / (blockwiseNSFlops (P * B) (Q * B) B T : ℝ) =
      (min P Q : ℝ) := by
  have hblk : blockwiseNSFlops (P * B) (Q * B) B T = 4 * T * (P * B) * (Q * B) * B := by
    unfold blockwiseNSFlops rectNSCubicFlops
    rw [Nat.mul_div_cancel P hB, Nat.mul_div_cancel Q hB, min_self]
    ring
  have hmin : min (P * B) (Q * B) = min P Q * B := by
    rcases le_total P Q with h | h
    · rw [min_eq_left h, min_eq_left (Nat.mul_le_mul_right B h)]
    · rw [min_eq_right h, min_eq_right (Nat.mul_le_mul_right B h)]
  have hnat : rectNSCubicFlops (P * B) (Q * B) T = min P Q * blockwiseNSFlops (P * B) (Q * B) B T := by
    rw [hblk]
    unfold rectNSCubicFlops
    rw [hmin]
    ring
  refine ⟨hblk, hnat, ?_⟩
  have hpos : (0 : ℝ) < (blockwiseNSFlops (P * B) (Q * B) B T : ℝ) := by
    rw [hblk]; positivity
  have hnatR : (rectNSCubicFlops (P * B) (Q * B) T : ℝ) =
      (min P Q : ℝ) * (blockwiseNSFlops (P * B) (Q * B) B T : ℝ) := by exact_mod_cast hnat
  rw [hnatR, mul_div_cancel_right₀ _ (ne_of_gt hpos)]

/-- **Concrete Blockwise Polar FLOP Witnesses (`blockwise_ns_flops_scale_witness`):**
- `256 × 256` with `B = 32` (`8 × 8` tiles, `T = 7`): `469,762,048 → 58,720,256` (exact `8×`).
- `1024 × 1024` with `B = 64` (`16 × 16` tiles, `T = 7`): exact `16×` cut.
- `2048 × 2048` with `B = 64` (`32 × 32` tiles, `T = 7`): exact `32×` cut (`B = 32` gives `64×`). -/
theorem blockwise_ns_flops_scale_witness :
    blockwiseNSFlops 256 256 32 7 = 58720256 ∧
    rectNSCubicFlops 256 256 7 = 8 * blockwiseNSFlops 256 256 32 7 ∧
    rectNSCubicFlops 1024 1024 7 = 16 * blockwiseNSFlops 1024 1024 64 7 ∧
    rectNSCubicFlops 2048 2048 7 = 32 * blockwiseNSFlops 2048 2048 64 7 ∧
    rectNSCubicFlops 2048 2048 7 = 64 * blockwiseNSFlops 2048 2048 32 7 := by
  decide

/-! ### V.3 Reduced-Frequency / Cadence-`K` Orthogonalisation -/

/-- Exact Frobenius self-alignment of cheap `O(m n)` zero-NS Frobenius normalization:
`⟨G, rectFrobNormalize G⟩_F = ‖G‖_F` (handling both `G ≠ 0` and exact `G = 0`). -/
theorem frobInner_rectFrobNormalize_self {m n : ℕ} (G : Rect m n) :
    frobInner G (rectFrobNormalize G) = Real.sqrt (frobSqRect G) := by
  unfold rectFrobNormalize
  by_cases hpos : 0 < frobSqRect G
  · simp only [hpos, ↓reduceIte]
    rw [frobInner_symm, frobInner_smul_left, frobInner_symm]
    change (Real.sqrt (frobSqRect G))⁻¹ * frobSqRect G = Real.sqrt (frobSqRect G)
    have hsq : Real.sqrt (frobSqRect G) ^ 2 = frobSqRect G := Real.sq_sqrt (le_of_lt hpos)
    have hne : Real.sqrt (frobSqRect G) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hpos)
    field_simp [hne]
    exact hsq.symm
  · simp only [hpos, ↓reduceIte]
    have h0 : frobSqRect G = 0 := le_antisymm (not_lt.mp hpos) (frobSqRect_nonneg G)
    rw [h0, Real.sqrt_zero]
    unfold frobInner; simp

/-- **Zero-NS Off-Cadence Fallback Guard Feasibility (`frob_fallback_guard_feasible`):**
For ANY matrix gradient `G`, trust floor `F_g > 0`, and guard ratio `γ ≤ 1`, the cheap `O(m n)`
Frobenius-normalized gradient `rectFrobNormalize G` (requiring **0 NS iterations**) satisfies
`opNormRect (rectFrobNormalize G) ≤ 1` AND passes the exact alignment guard! -/
theorem frob_fallback_guard_feasible {m n : ℕ} (G : Rect m n) {F_g γ : ℝ}
    (hF : 0 < F_g) (hγ1 : γ ≤ 1) :
    opNormRect (rectFrobNormalize G) ≤ 1 ∧
    γ * rmsTrust F_g (Real.sqrt (frobSqRect G)) * Real.sqrt (frobSqRect G) ≤
      rmsTrust F_g (Real.sqrt (frobSqRect G)) * frobInner G (rectFrobNormalize G) := by
  refine ⟨rect_frob_normalize_contractive G, ?_⟩
  rw [frobInner_rectFrobNormalize_self G]
  have hh_nn : 0 ≤ rmsTrust F_g (Real.sqrt (frobSqRect G)) :=
    (rmsTrust_upper hF (Real.sqrt_nonneg _)).1
  have hg_nn : 0 ≤ Real.sqrt (frobSqRect G) := Real.sqrt_nonneg _
  have h1 : γ * (rmsTrust F_g (Real.sqrt (frobSqRect G)) * Real.sqrt (frobSqRect G)) ≤
      1 * (rmsTrust F_g (Real.sqrt (frobSqRect G)) * Real.sqrt (frobSqRect G)) :=
    mul_le_mul_of_nonneg_right hγ1 (mul_nonneg hh_nn hg_nn)
  linarith

/-- Cadence-`K` (`K ≥ 1`) guarded per-group step selector (`cadenceGuardedGroupStep`):
- **On-cadence (`t % K = 0`):** invokes `atgGuardedGroupStep T_ns` (running polar NS on candidate
  and/or certified cubic-NS restart).
- **Off-cadence (`t % K ≠ 0`):** proposes a cached/momentum direction `(hCand, UCand)` with
  `opNormRect UCand ≤ 1` (0 NS calls) and falls back on guard failure to the cheap `O(m n)`
  Frobenius-normalized gradient `(hG, rectFrobNormalize G)` (**0 NS calls** even on fallback!). -/
noncomputable def cadenceGuardedGroupStep {m n : ℕ} (K T_ns t : ℕ) (F_g γ : ℝ)
    (G UCand : Rect m n) (hCand : ℝ) : ℝ × Rect m n :=
  if t % K = 0 then
    atgGuardedGroupStep T_ns F_g γ G UCand hCand
  else
    let hG := rmsTrust F_g (Real.sqrt (frobSqRect G))
    if 0 ≤ hCand ∧ γ * hG * Real.sqrt (frobSqRect G) ≤ hCand * frobInner G UCand then
      (hCand, UCand)
    else
      (hG, rectFrobNormalize G)

/-- Explicit characterization confirming that every off-cadence guard failure uses exact `0`-NS
`rectFrobNormalize G`. -/
theorem cadence_off_fallback_zero_ns {m n : ℕ} (K T_ns t : ℕ) (F_g γ : ℝ)
    (G UCand : Rect m n) (hCand : ℝ)
    (hoff : t % K ≠ 0)
    (hfail : ¬ (0 ≤ hCand ∧
      γ * rmsTrust F_g (Real.sqrt (frobSqRect G)) * Real.sqrt (frobSqRect G) ≤
        hCand * frobInner G UCand)) :
    cadenceGuardedGroupStep K T_ns t F_g γ G UCand hCand =
      (rmsTrust F_g (Real.sqrt (frobSqRect G)), rectFrobNormalize G) := by
  unfold cadenceGuardedGroupStep
  simp [hoff, hfail]

/-- Concrete product-space iterate trajectory under cadence-`K` guarded orthogonalisation. -/
noncomputable def cadenceProductTrajectory {G_cnt : ℕ} {m n : Fin G_cnt → ℕ}
    (K T_ns : ℕ) (c F : Fin G_cnt → ℝ) (η γ : ℝ)
    (grad : (∀ g, Rect (m g) (n g)) → (∀ g, Rect (m g) (n g)))
    (UCand : ℕ → ∀ g, Rect (m g) (n g)) (hCand : ℕ → Fin G_cnt → ℝ)
    (θ₀ : ∀ g, Rect (m g) (n g)) : ℕ → (∀ g, Rect (m g) (n g))
  | 0 => θ₀
  | t + 1 =>
      let θ := cadenceProductTrajectory K T_ns c F η γ grad UCand hCand θ₀ t
      fun g =>
        let step := cadenceGuardedGroupStep K T_ns t (F g) γ (grad θ g) (UCand t g) (hCand t g)
        θ g - (η * c g * step.1) • step.2

/-- Exact count of on-cadence steps `{t < T | t % K = 0}` equals `⌈T / K⌉ = (T + K - 1) / K`
for every `K ≥ 1` and every `T : ℕ` (including `T = 0`). -/
theorem cadence_on_steps_card_exact (T K : ℕ) (hK : 0 < K) :
    ((Finset.range T).filter (fun t => t % K = 0)).card = (T + K - 1) / K := by
  induction T with
  | zero =>
    simp only [Finset.range_zero, Finset.filter_empty, Finset.card_empty, zero_add]
    exact (Nat.div_eq_of_lt (by omega)).symm
  | succ n ih =>
    rw [Finset.range_add_one, Finset.filter_insert]
    by_cases hmod : n % K = 0
    · simp only [hmod, ↓reduceIte, Finset.card_insert_of_notMem
        (fun h => Finset.notMem_range_self (Finset.mem_filter.mp h).1), ih]
      have hdiv_eq : n = K * (n / K) := by
        have := Nat.div_add_mod n K
        omega
      have h1 : (n + K - 1) / K = n / K := by
        have hrew : n + K - 1 = (K - 1) + K * (n / K) := by omega
        rw [hrew, Nat.add_mul_div_left _ _ hK, Nat.div_eq_of_lt (by omega), zero_add]
      have h2 : (n + 1 + K - 1) / K = n / K + 1 := by
        have hrew : n + 1 + K - 1 = 0 + K * (n / K + 1) := by
          have : K * (n / K + 1) = K * (n / K) + K := by ring
          omega
        rw [hrew, Nat.add_mul_div_left _ _ hK, Nat.zero_div, zero_add]
      omega
    · simp only [hmod, ↓reduceIte, ih]
      have hdm := Nat.div_add_mod n K
      have hr_lt : n % K < K := Nat.mod_lt n hK
      have hr_pos : 0 < n % K := Nat.pos_of_ne_zero hmod
      have h1 : (n + K - 1) / K = n / K + 1 := by
        have hrew : n + K - 1 = (n % K - 1) + K * (n / K + 1) := by
          have : K * (n / K + 1) = K * (n / K) + K := by ring
          omega
        rw [hrew, Nat.add_mul_div_left _ _ hK, Nat.div_eq_of_lt (by omega), zero_add]
      have h2 : (n + 1 + K - 1) / K = n / K + 1 := by
        have hrew : n + 1 + K - 1 = (n % K) + K * (n / K + 1) := by
          have : K * (n / K + 1) = K * (n / K) + K := by ring
          omega
        rw [hrew, Nat.add_mul_div_left _ _ hK, Nat.div_eq_of_lt hr_lt, zero_add]
      omega

/-- **FLAGSHIP END-TO-END CADENCE-`K` GENUINE-GRADIENT DESCENT & STATIONARITY THEOREM
(`cadence_guarded_atg_stationarity`):**
Under two-sided `L_P`-smoothness (`hsym`, which formally identifies `grad` as the genuine
directional derivative of `obj` everywhere via `smooth_symmetric_model_grad_is_directional_deriv`!)
and cadence-`K` (`K ≥ 1`) guarded orthogonalisation — with exact `⌈T / K⌉` on-cadence steps
(`t % K = 0`) and zero-NS `rectFrobNormalize G` off-cadence fallback (`t % K ≠ 0`):
1. (**Genuine Directional Differentiability**) For every parameter point `θ'` and direction `D`,
   `s ↦ obj (θ' + s • D)` is differentiable at `0` with exact derivative `∑_g ⟨grad θ' g, D g⟩_F`.
2. (**Every-Step Radius & Safeguarded Descent**) Every step `t < T` (on-cadence AND off-cadence!)
   obeys `opNormRect (Δ_t g) / c_g ≤ η H_t` and `obj (θ (t + 1)) - obj (θ t) ≤ -(η γ C / 2) H_t²`
   (derived end-to-end with ZERO assumed `hstep`!).
3. (**Best-Iterate `O(T^{-1/2})` Genuine-Gradient Stationarity**) There exists an iterate `t* < T`
   satisfying `H_{t*} ≤ √(2 (obj θ₀ - F_inf) / (T η γ C))`, and whenever that bound is `< 1`,
   every parameter group `g` simultaneously satisfies the unclipped Frobenius gradient bound
   `‖grad (θ t*) g‖_F ≤ F_g √(2 (obj θ₀ - F_inf) / (T η γ C))`! -/
theorem cadence_guarded_atg_stationarity {G_cnt T K T_ns : ℕ}
    (hG : 0 < G_cnt) (hT : 0 < T) (hK : 0 < K) {m n : Fin G_cnt → ℕ}
    (c F : Fin G_cnt → ℝ) {η γ L_P F_inf : ℝ}
    (hc : ∀ g, 0 < c g) (hF : ∀ g, 0 < F g)
    (hγ0 : 0 < γ) (hγ1 : γ ≤ 1) (hL : 0 < L_P)
    (obj : (∀ g, Rect (m g) (n g)) → ℝ)
    (grad : (∀ g, Rect (m g) (n g)) → (∀ g, Rect (m g) (n g)))
    (hlow : ∀ θ, F_inf ≤ obj θ)
    (hsym : ∀ (θ Δ : ∀ g, Rect (m g) (n g)) (R : ℝ), 0 ≤ R →
      (∀ g, opNormRect (Δ g) / c g ≤ R) →
      |obj (fun g => θ g + Δ g) - obj θ - ∑ g : Fin G_cnt, frobInner (grad θ g) (Δ g)| ≤
        (L_P / 2) * R ^ 2)
    (UCand : ℕ → ∀ g, Rect (m g) (n g)) (hCand : ℕ → Fin G_cnt → ℝ)
    (θ₀ : ∀ g, Rect (m g) (n g))
    (hUCand_op : ∀ t g, opNormRect (UCand t g) ≤ 1)
    (hCand_le : ∀ t g,
      hCand t g ≤ rmsTrust (F g)
        (Real.sqrt (frobSqRect (grad (cadenceProductTrajectory K T_ns c F η γ grad UCand hCand θ₀ t) g))))
    (hη0 : 0 < η)
    (hη_cap : η ≤ γ * (Finset.univ.inf' ⟨⟨0, hG⟩, Finset.mem_univ _⟩ (fun g => c g * F g)) / L_P) :
    let C : ℝ := Finset.univ.inf' ⟨⟨0, hG⟩, Finset.mem_univ _⟩ (fun g => c g * F g)
    let θ := cadenceProductTrajectory K T_ns c F η γ grad UCand hCand θ₀
    let H : ℕ → ℝ := fun t => Finset.univ.sup' ⟨⟨0, hG⟩, Finset.mem_univ _⟩
      (fun g => rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ t) g))))
    (∀ (θ' D : ∀ g, Rect (m g) (n g)),
      HasDerivAt (fun s : ℝ => obj (fun g => θ' g + s • D g))
        (∑ g : Fin G_cnt, frobInner (grad θ' g) (D g)) 0) ∧
    0 < C ∧
    ((Finset.range T).filter (fun t => t % K = 0)).card = (T + K - 1) / K ∧
    (∀ t g, opNormRect ((η * c g * (cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1) •
      (cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).2) / c g ≤ η * H t) ∧
    (∀ t < T, obj (θ (t + 1)) - obj (θ t) ≤ -(η * γ * C / 2) * H t ^ 2) ∧
    ∃ tStar < T,
      H tStar ≤ Real.sqrt (2 * (obj θ₀ - F_inf) / ((T : ℝ) * η * γ * C)) ∧
      (Real.sqrt (2 * (obj θ₀ - F_inf) / ((T : ℝ) * η * γ * C)) < 1 →
        ∀ g : Fin G_cnt,
          Real.sqrt (frobSqRect (grad (θ tStar) g)) ≤
            F g * Real.sqrt (2 * (obj θ₀ - F_inf) / ((T : ℝ) * η * γ * C))) := by
  dsimp only
  have hderiv : ∀ (θ' D : ∀ g, Rect (m g) (n g)),
      HasDerivAt (fun s : ℝ => obj (fun g => θ' g + s • D g))
        (∑ g : Fin G_cnt, frobInner (grad θ' g) (D g)) 0 := by
    intro θ' D
    let R_D : ℝ := Finset.univ.sup' ⟨⟨0, hG⟩, Finset.mem_univ _⟩ (fun g => opNormRect (D g) / c g)
    have hRD : 0 ≤ R_D :=
      (div_nonneg (opNormRect_nonneg _) (le_of_lt (hc ⟨0, hG⟩))).trans
        (Finset.le_sup' (f := fun g => opNormRect (D g) / c g) (Finset.mem_univ ⟨0, hG⟩))
    have hD : ∀ g, opNormRect (D g) / c g ≤ R_D :=
      fun g => Finset.le_sup' (f := fun g => opNormRect (D g) / c g) (Finset.mem_univ g)
    exact smooth_symmetric_model_grad_is_directional_deriv c (le_of_lt hL) obj grad θ' D hRD hD
      (hsym θ')
  have hsmooth : ∀ (θ' Δ : ∀ g, Rect (m g) (n g)) (R : ℝ), 0 ≤ R →
      (∀ g, opNormRect (Δ g) / c g ≤ R) →
      obj (fun g => θ' g - Δ g) - obj θ' ≤
        -(∑ g : Fin G_cnt, frobInner (grad θ' g) (Δ g)) + (L_P / 2) * R ^ 2 := by
    intro θ' Δ R hR hΔ
    let Δneg : ∀ g, Rect (m g) (n g) := fun g => -Δ g
    have hneg_eq : ∀ g, Δneg g = (-1 : ℝ) • Δ g := by
      intro g; ext i j; simp [Δneg]
    have hΔneg : ∀ g, opNormRect (Δneg g) / c g ≤ R := by
      intro g
      rw [hneg_eq g, opNormRect_smul_eq]
      simpa using hΔ g
    have h1 := (le_abs_self _).trans (hsym θ' Δneg R hR hΔneg)
    have hsub : (fun g => θ' g + Δneg g) = (fun g => θ' g - Δ g) := by
      funext g; dsimp only [Δneg]; rw [sub_eq_add_neg]
    have hip : ∑ g : Fin G_cnt, frobInner (grad θ' g) (Δneg g) =
        -(∑ g : Fin G_cnt, frobInner (grad θ' g) (Δ g)) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl (fun g _ => ?_)
      rw [hneg_eq g, frobInner_symm, frobInner_smul_left, frobInner_symm]; ring
    rw [hsub, hip] at h1
    linarith
  set C : ℝ := Finset.univ.inf' ⟨⟨0, hG⟩, Finset.mem_univ _⟩ (fun g => c g * F g)
  set θ := cadenceProductTrajectory K T_ns c F η γ grad UCand hCand θ₀
  set H : ℕ → ℝ := fun t => Finset.univ.sup' ⟨⟨0, hG⟩, Finset.mem_univ _⟩
    (fun g => rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ t) g))))
  have hC_pos : 0 < C := by
    obtain ⟨gMin, _, hgMin⟩ := Finset.exists_mem_eq_inf' ⟨⟨0, hG⟩, Finset.mem_univ _⟩ (fun g => c g * F g)
    have hC_eq : C = c gMin * F gMin := hgMin
    rw [hC_eq]; exact mul_pos (hc gMin) (hF gMin)
  have hC_le : ∀ g : Fin G_cnt, C ≤ c g * F g :=
    fun g => Finset.inf'_le (f := fun g => c g * F g) (Finset.mem_univ g)
  have hH_nn : ∀ t, 0 ≤ H t := fun t =>
    (rmsTrust_upper (hF ⟨0, hG⟩) (Real.sqrt_nonneg _)).1.trans
      (Finset.le_sup' (f := fun g => rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ t) g))))
        (Finset.mem_univ ⟨0, hG⟩))
  have hstep_props : ∀ t g,
      let st := cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)
      0 ≤ st.1 ∧
      st.1 ≤ rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ t) g))) ∧
      opNormRect st.2 ≤ 1 ∧
      γ * rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ t) g))) * Real.sqrt (frobSqRect (grad (θ t) g)) ≤
        st.1 * frobInner (grad (θ t) g) st.2 := by
    intro t g
    dsimp only [cadenceGuardedGroupStep]
    by_cases hon : t % K = 0
    · simp only [hon, ↓reduceIte, atgGuardedGroupStep]
      by_cases hacc : 0 ≤ hCand t g ∧
          γ * rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ t) g))) *
            Real.sqrt (frobSqRect (grad (θ t) g)) ≤ hCand t g * frobInner (grad (θ t) g) (UCand t g)
      · simp only [hacc]
        exact ⟨hacc.1, hCand_le t g, hUCand_op t g, hacc.2⟩
      · simp only [hacc, ↓reduceIte]
        exact ⟨(rmsTrust_upper (hF g) (Real.sqrt_nonneg _)).1, le_rfl,
          rectNS_cubic_iter_contractive (grad (θ t) g) T_ns,
          guarded_restart_feasible (grad (θ t) g) T_ns (hF g) hγ1⟩
    · simp only [hon, ↓reduceIte]
      by_cases hacc : 0 ≤ hCand t g ∧
          γ * rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ t) g))) *
            Real.sqrt (frobSqRect (grad (θ t) g)) ≤ hCand t g * frobInner (grad (θ t) g) (UCand t g)
      · simp only [hacc]
        exact ⟨hacc.1, hCand_le t g, hUCand_op t g, hacc.2⟩
      · simp only [hacc, ↓reduceIte]
        have hfb := frob_fallback_guard_feasible (grad (θ t) g) (hF g) hγ1
        exact ⟨(rmsTrust_upper (hF g) (Real.sqrt_nonneg _)).1, le_rfl, hfb.1, hfb.2⟩
  have hrad_step : ∀ t g,
      opNormRect ((η * c g * (cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1) •
        (cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).2) / c g ≤ η * H t := by
    intro t g
    have hp := hstep_props t g
    have hle_H : (cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1 ≤ H t :=
      hp.2.1.trans (Finset.le_sup'
        (f := fun g => rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ t) g)))) (Finset.mem_univ g))
    rw [opNormRect_smul_eq, abs_of_nonneg (mul_nonneg (mul_nonneg (le_of_lt hη0) (le_of_lt (hc g))) hp.1)]
    have hdiv : η * c g * (cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1 *
        opNormRect (cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).2 / c g =
        η * ((cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1 *
          opNormRect (cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).2) := by
      field_simp [ne_of_gt (hc g)]
    rw [hdiv]
    have h1 : (cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1 *
        opNormRect (cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).2 ≤
        (cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1 * 1 :=
      mul_le_mul_of_nonneg_left hp.2.2.1 hp.1
    rw [mul_one] at h1
    exact mul_le_mul_of_nonneg_left (h1.trans hle_H) (le_of_lt hη0)
  have hderived_step : ∀ t < T, obj (θ (t + 1)) - obj (θ t) ≤ -η * (γ * C - L_P * η / 2) * H t ^ 2 := by
    intro t _
    let Δt : ∀ g, Rect (m g) (n g) := fun g =>
      (η * c g * (cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1) •
        (cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).2
    have hnext : θ (t + 1) = fun g => θ t g - Δt g := rfl
    have hsm := hsmooth (θ t) Δt (η * H t) (mul_nonneg (le_of_lt hη0) (hH_nn t)) (hrad_step t)
    rw [← hnext] at hsm
    have halign_prod := (guarded_product_alignment hG c F
      (fun g => Real.sqrt (frobSqRect (grad (θ t) g)))
      (fun g => (cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1)
      (fun g => frobInner (grad (θ t) g)
        (cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).2)
      (le_of_lt hγ0) hc hF (fun g => Real.sqrt_nonneg _) hC_le
      (fun g => (hstep_props t g).1)
      (fun g => (hstep_props t g).2.1)
      (fun g => (hstep_props t g).2.2.2)).2
    have hsum_ip : ∑ g : Fin G_cnt, frobInner (grad (θ t) g) (Δt g) =
        η * ∑ g : Fin G_cnt, c g * ((cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).1 *
          frobInner (grad (θ t) g)
            (cadenceGuardedGroupStep K T_ns t (F g) γ (grad (θ t) g) (UCand t g) (hCand t g)).2) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun g _ => ?_)
      dsimp only [Δt]
      unfold frobInner
      rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      simp only [Matrix.smul_apply, smul_eq_mul]; ring
    have hlin_dec : η * (γ * C * H t ^ 2) ≤ ∑ g : Fin G_cnt, frobInner (grad (θ t) g) (Δt g) := by
      rw [hsum_ip]; exact mul_le_mul_of_nonneg_left halign_prod (le_of_lt hη0)
    have hquad_rew : (L_P / 2) * (η * H t) ^ 2 = (L_P * η ^ 2 / 2) * H t ^ 2 := by ring
    linarith
  have hstat := guarded_trust_stationarity_bound hT (fun t => obj (θ t)) H
    hη0 hγ0 hC_pos hL hη_cap (fun t => hlow (θ t)) hH_nn hderived_step
  obtain ⟨tStar, htStar_lt, htStar_bd⟩ := hstat.2
  refine ⟨hderiv, hC_pos, cadence_on_steps_card_exact T K hK, hrad_step, hstat.1, tStar, htStar_lt, htStar_bd, ?_⟩
  intro hlt1 g
  have hHg : rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ tStar) g))) ≤ H tStar :=
    Finset.le_sup' (f := fun g => rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ tStar) g))))
      (Finset.mem_univ g)
  have hlt1_g : rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ tStar) g))) < 1 :=
    lt_of_le_of_lt (hHg.trans htStar_bd) hlt1
  have hunclip : rmsTrust (F g) (Real.sqrt (frobSqRect (grad (θ tStar) g))) =
      Real.sqrt (frobSqRect (grad (θ tStar) g)) / F g := by
    unfold rmsTrust at hlt1_g ⊢
    by_cases h1 : 1 ≤ Real.sqrt (frobSqRect (grad (θ tStar) g)) / F g
    · rw [min_eq_left h1] at hlt1_g; exact absurd hlt1_g (lt_irrefl 1)
    · exact min_eq_right (le_of_not_ge h1)
  have hdiv_le : Real.sqrt (frobSqRect (grad (θ tStar) g)) / F g ≤
      Real.sqrt (2 * (obj θ₀ - F_inf) / ((T : ℝ) * η * γ * C)) := by
    rw [← hunclip]; exact hHg.trans htStar_bd
  have hmul := (div_le_iff₀ (hF g)).mp hdiv_le
  linarith [mul_comm (F g) (Real.sqrt (2 * (obj θ₀ - F_inf) / ((T : ℝ) * η * γ * C)))]

/-- Analytical ordinary-branch per-step NS FLOP schedule at cadence `K`: `nsFlops` on-cadence
(`t % K = 0`), `0` off-cadence (`t % K ≠ 0`). -/
def cadenceStepNSFlops (K nsFlops t : ℕ) : ℕ :=
  if t % K = 0 then nsFlops else 0

/-- Analytical total ordinary-branch NS FLOPs across `T` optimization steps at cadence `K`. -/
def cadenceTotalNSFlops (T K nsFlops : ℕ) : ℕ :=
  ∑ t ∈ Finset.range T, cadenceStepNSFlops K nsFlops t

/-- Analytical worst-case per-step NS FLOP schedule counting `2 * nsFlops` on an on-cadence step
(candidate + guard restart) and `0` on every off-cadence step (zero-NS fallback). -/
def cadenceStepMaxNSFlops (K nsFlops t : ℕ) : ℕ :=
  if t % K = 0 then 2 * nsFlops else 0

/-- **Analytical Cadence-`K` NS Schedule Theorem (`cadence_amortized_ns_work`):**
Exact arithmetic characterization of the analytical cadence-`K` NS cost schedules (`cadenceTotalNSFlops`
and `cadenceStepMaxNSFlops`; coupled directly to executed trajectory guard outcomes in
`cadence_exec_amortized_ns_work` below!). -/
theorem cadence_amortized_ns_work (T K nsFlops : ℕ) (hK : 0 < K) :
    cadenceTotalNSFlops T K nsFlops = ((T + K - 1) / K) * nsFlops ∧
    cadenceTotalNSFlops T K nsFlops ≤ T * nsFlops ∧
    (∑ t ∈ Finset.range T, cadenceStepMaxNSFlops K nsFlops t) =
      2 * ((T + K - 1) / K) * nsFlops ∧
    (K ∣ T → K * cadenceTotalNSFlops T K nsFlops = T * nsFlops) ∧
    (K ∣ T → 0 < T → 0 < nsFlops →
      (cadenceTotalNSFlops T K nsFlops : ℝ) / ((T * nsFlops : ℕ) : ℝ) = 1 / (K : ℝ)) := by
  have hord : cadenceTotalNSFlops T K nsFlops = ((T + K - 1) / K) * nsFlops := by
    unfold cadenceTotalNSFlops cadenceStepNSFlops
    rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, smul_eq_mul,
        cadence_on_steps_card_exact T K hK]
  have hle : cadenceTotalNSFlops T K nsFlops ≤ T * nsFlops := by
    rw [hord]
    have hceil_le : (T + K - 1) / K ≤ T := by
      cases T with
      | zero => simp [Nat.div_eq_of_lt (show K - 1 < K by omega)]
      | succ n =>
        have h1 : n + 1 + K - 1 = n + K := by omega
        rw [h1, Nat.add_div_right n hK]
        have hdiv_le : n / K ≤ n := Nat.div_le_self n K
        omega
    exact Nat.mul_le_mul_right nsFlops hceil_le
  have hmax : (∑ t ∈ Finset.range T, cadenceStepMaxNSFlops K nsFlops t) =
      2 * ((T + K - 1) / K) * nsFlops := by
    unfold cadenceStepMaxNSFlops
    rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, smul_eq_mul,
        cadence_on_steps_card_exact T K hK]
    ring
  have hdiv : K ∣ T → K * cadenceTotalNSFlops T K nsFlops = T * nsFlops := by
    rintro ⟨q, rfl⟩
    rw [hord]
    have hq : (K * q + K - 1) / K = q := by
      have hrew : K * q + K - 1 = (K - 1) + K * q := by omega
      rw [hrew, Nat.add_mul_div_left _ _ hK, Nat.div_eq_of_lt (by omega), zero_add]
    rw [hq, mul_assoc]
  refine ⟨hord, hle, hmax, hdiv, ?_⟩
  intro hdvd hTpos hnsPos
  have hKposR : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr hK
  have hdenPosR : (0 : ℝ) < ((T * nsFlops : ℕ) : ℝ) :=
    Nat.cast_pos.mpr (Nat.mul_pos hTpos hnsPos)
  have hmulR : (K : ℝ) * (cadenceTotalNSFlops T K nsFlops : ℝ) = ((T * nsFlops : ℕ) : ℝ) := by
    exact_mod_cast hdiv hdvd
  rw [div_eq_div_iff (ne_of_gt hdenPosR) (ne_of_gt hKposR)]
  linarith

/-- Execution-linked per-step NS FLOPs of `cadenceProductTrajectory`:
charges candidate-generation NS cost `candCost t` PLUS, on on-cadence steps (`t % K = 0`) only,
per-group restart NS cost `groupNSFlops g` for each group `g` whose candidate fails the exact
alignment guard of `cadenceGuardedGroupStep` (off-cadence guard failures fall back to zero-NS
`rectFrobNormalize` and incur `0` restart NS FLOPs). -/
noncomputable def cadenceExecStepNSFlops {G_cnt : ℕ} {m n : Fin G_cnt → ℕ}
    (K T_ns : ℕ) (c F : Fin G_cnt → ℝ) (η γ : ℝ)
    (grad : (∀ g, Rect (m g) (n g)) → (∀ g, Rect (m g) (n g)))
    (UCand : ℕ → ∀ g, Rect (m g) (n g)) (hCand : ℕ → Fin G_cnt → ℝ)
    (θ₀ : ∀ g, Rect (m g) (n g))
    (candCost : ℕ → ℕ) (groupNSFlops : Fin G_cnt → ℕ) (t : ℕ) : ℕ :=
  let θt := cadenceProductTrajectory K T_ns c F η γ grad UCand hCand θ₀ t
  candCost t +
    if t % K = 0 then
      ∑ g : Fin G_cnt,
        if 0 ≤ hCand t g ∧
           γ * rmsTrust (F g) (Real.sqrt (frobSqRect (grad θt g))) *
             Real.sqrt (frobSqRect (grad θt g)) ≤
             hCand t g * frobInner (grad θt g) (UCand t g)
        then 0 else groupNSFlops g
    else 0

/-- **Execution-Linked Cadence-`K` Amortized NS Work Theorem (`cadence_exec_amortized_ns_work`):**
Couples the executed `cadenceProductTrajectory` guard decisions directly to charged NS FLOPs.
Whenever candidate generation follows the cadence-`K` contract (`candCost t = ∑_g groupNSFlops g`
on-cadence, `candCost t = 0` off-cadence via cached/momentum reuse):
1. Every off-cadence step (`t % K ≠ 0`) incurs **exact `0` NS FLOPs** (even if all groups fail
   the guard, because off-cadence fallback is zero-NS `rectFrobNormalize`).
2. Every on-cadence step (`t % K = 0`) incurs between `N_step` (zero restarts) and `2 * N_step`
   (all groups restart).
3. Across `T` executed steps, total charged NS FLOPs obeys the exact sandwich
   `⌈T / K⌉ · N_step ≤ ∑_{t < T} W_t ≤ 2 ⌈T / K⌉ · N_step`, hitting exact `⌈T / K⌉ · N_step`
   whenever all on-cadence candidates pass the guard (and `K · ∑_{t < T} W_t ≤ 2 T N_step`
   when `K ∣ T`). -/
theorem cadence_exec_amortized_ns_work {G_cnt : ℕ} {m n : Fin G_cnt → ℕ}
    (T K T_ns : ℕ) (hK : 0 < K) (c F : Fin G_cnt → ℝ) (η γ : ℝ)
    (grad : (∀ g, Rect (m g) (n g)) → (∀ g, Rect (m g) (n g)))
    (UCand : ℕ → ∀ g, Rect (m g) (n g)) (hCand : ℕ → Fin G_cnt → ℝ)
    (θ₀ : ∀ g, Rect (m g) (n g))
    (candCost : ℕ → ℕ) (groupNSFlops : Fin G_cnt → ℕ)
    (hCand_on : ∀ t, t % K = 0 → candCost t = ∑ g : Fin G_cnt, groupNSFlops g)
    (hCand_off : ∀ t, t % K ≠ 0 → candCost t = 0) :
    let N_step := ∑ g : Fin G_cnt, groupNSFlops g
    let W := cadenceExecStepNSFlops K T_ns c F η γ grad UCand hCand θ₀ candCost groupNSFlops
    (∀ t, t % K ≠ 0 → W t = 0) ∧
    (∀ t, t % K = 0 → N_step ≤ W t ∧ W t ≤ 2 * N_step) ∧
    ((T + K - 1) / K) * N_step ≤ (∑ t ∈ Finset.range T, W t) ∧
    (∑ t ∈ Finset.range T, W t) ≤ 2 * ((T + K - 1) / K) * N_step ∧
    ((∀ t < T, t % K = 0 → ∀ g : Fin G_cnt,
      let θt := cadenceProductTrajectory K T_ns c F η γ grad UCand hCand θ₀ t
      0 ≤ hCand t g ∧
        γ * rmsTrust (F g) (Real.sqrt (frobSqRect (grad θt g))) *
          Real.sqrt (frobSqRect (grad θt g)) ≤
          hCand t g * frobInner (grad θt g) (UCand t g)) →
      (∑ t ∈ Finset.range T, W t) = ((T + K - 1) / K) * N_step) ∧
    (K ∣ T → K * (∑ t ∈ Finset.range T, W t) ≤ 2 * (T * N_step)) := by
  dsimp only
  set N_step := ∑ g : Fin G_cnt, groupNSFlops g
  set W := cadenceExecStepNSFlops K T_ns c F η γ grad UCand hCand θ₀ candCost groupNSFlops
  have hoff : ∀ t, t % K ≠ 0 → W t = 0 := by
    intro t ht
    dsimp only [W, cadenceExecStepNSFlops]
    simp [ht, hCand_off t ht]
  have hon : ∀ t, t % K = 0 → N_step ≤ W t ∧ W t ≤ 2 * N_step := by
    intro t ht
    dsimp only [W, cadenceExecStepNSFlops]
    simp only [ht, ↓reduceIte, hCand_on t ht]
    have hrest_le : (∑ g : Fin G_cnt,
        if 0 ≤ hCand t g ∧
           γ * rmsTrust (F g) (Real.sqrt (frobSqRect (grad (cadenceProductTrajectory K T_ns c F η γ grad UCand hCand θ₀ t) g))) *
             Real.sqrt (frobSqRect (grad (cadenceProductTrajectory K T_ns c F η γ grad UCand hCand θ₀ t) g)) ≤
             hCand t g * frobInner (grad (cadenceProductTrajectory K T_ns c F η γ grad UCand hCand θ₀ t) g) (UCand t g)
        then 0 else groupNSFlops g) ≤ N_step := by
      refine Finset.sum_le_sum (fun g _ => ?_)
      split_ifs <;> omega
    change N_step ≤ N_step + _ ∧ N_step + _ ≤ 2 * N_step
    omega
  have hsched := cadence_amortized_ns_work T K N_step hK
  have hlb : ((T + K - 1) / K) * N_step ≤ ∑ t ∈ Finset.range T, W t := by
    rw [← hsched.1]
    unfold cadenceTotalNSFlops cadenceStepNSFlops
    refine Finset.sum_le_sum (fun t _ => ?_)
    by_cases ht : t % K = 0
    · simp only [ht, ↓reduceIte]; exact (hon t ht).1
    · simp only [ht, ↓reduceIte]; omega
  have hub : (∑ t ∈ Finset.range T, W t) ≤ 2 * ((T + K - 1) / K) * N_step := by
    rw [← hsched.2.2.1]
    unfold cadenceStepMaxNSFlops
    refine Finset.sum_le_sum (fun t _ => ?_)
    by_cases ht : t % K = 0
    · simp only [ht, ↓reduceIte]; exact (hon t ht).2
    · simp only [ht, ↓reduceIte, hoff t ht]; exact le_rfl
  have hzero_rest : (∀ t < T, t % K = 0 → ∀ g : Fin G_cnt,
      let θt := cadenceProductTrajectory K T_ns c F η γ grad UCand hCand θ₀ t
      0 ≤ hCand t g ∧
        γ * rmsTrust (F g) (Real.sqrt (frobSqRect (grad θt g))) *
          Real.sqrt (frobSqRect (grad θt g)) ≤
          hCand t g * frobInner (grad θt g) (UCand t g)) →
      (∑ t ∈ Finset.range T, W t) = ((T + K - 1) / K) * N_step := by
    intro hall
    rw [← hsched.1]
    unfold cadenceTotalNSFlops cadenceStepNSFlops
    refine Finset.sum_congr rfl (fun t ht_mem => ?_)
    have ht_lt : t < T := Finset.mem_range.mp ht_mem
    by_cases ht : t % K = 0
    · simp only [ht, ↓reduceIte]
      dsimp only [W, cadenceExecStepNSFlops]
      simp only [ht, ↓reduceIte, hCand_on t ht]
      have hz : (∑ g : Fin G_cnt,
          if 0 ≤ hCand t g ∧
             γ * rmsTrust (F g) (Real.sqrt (frobSqRect (grad (cadenceProductTrajectory K T_ns c F η γ grad UCand hCand θ₀ t) g))) *
               Real.sqrt (frobSqRect (grad (cadenceProductTrajectory K T_ns c F η γ grad UCand hCand θ₀ t) g)) ≤
               hCand t g * frobInner (grad (cadenceProductTrajectory K T_ns c F η γ grad UCand hCand θ₀ t) g) (UCand t g)
          then 0 else groupNSFlops g) = 0 := by
        refine Finset.sum_eq_zero (fun g _ => ?_)
        have hg := hall t ht_lt ht g
        simp [hg]
      rw [hz, add_zero]
    · simp only [ht, ↓reduceIte, hoff t ht]
  have hdvd : K ∣ T → K * (∑ t ∈ Finset.range T, W t) ≤ 2 * (T * N_step) := by
    intro hKT
    have h1 := Nat.mul_le_mul_left K hub
    have h2 : K * (2 * ((T + K - 1) / K) * N_step) = 2 * (K * cadenceTotalNSFlops T K N_step) := by
      rw [hsched.1]; ring
    rw [h2, hsched.2.2.2.1 hKT] at h1
    exact h1
  exact ⟨hoff, hon, hlb, hub, hzero_rest, hdvd⟩

/-- **Concrete Combined Width-Scaling Mitigation Witness (`v67_width_scaling_combined_witness`):**
Over a `1,600`-step T2b training run (`4 ∣ 1600`, `8 ∣ 1600`), comparing against the ordinary-branch
full-frequency dense baseline (`5,464,814,387,200` NS FLOPs), combining Clos-3 semantic head
(`400,590,848` NS FLOPs/on-step) with cadence `K = 4` (`400` on-steps) or `K = 8` (`200` on-steps):
- **Ordinary branch (0 on-cadence restarts):** `160,236,339,200` (`> 34×` cut at `K = 4`) and
  `80,118,169,600` (`> 68×` cut at `K = 8`).
- **Worst-case executed (100% on-cadence guard restarts, `2×` on-step NS, `0` off-step NS):**
  `320,472,678,400` (`> 17×` cut at `K = 4`) and `160,236,339,200` (`> 34×` cut at `K = 8`)! -/
theorem v67_width_scaling_combined_witness :
    4 ∣ 1600 ∧ 8 ∣ 1600 ∧
    (1600 + 4 - 1) / 4 = 400 ∧
    (1600 + 8 - 1) / 8 = 200 ∧
    1600 * v67ChartTotalNSFlops 7 = 5464814387200 ∧
    -- Ordinary branch (0 on-cadence restarts)
    400 * v67ChartClos3SemTotalNSFlops 7 = 160236339200 ∧
    200 * v67ChartClos3SemTotalNSFlops 7 = 80118169600 ∧
    34 * (400 * v67ChartClos3SemTotalNSFlops 7) < 1600 * v67ChartTotalNSFlops 7 ∧
    68 * (200 * v67ChartClos3SemTotalNSFlops 7) < 1600 * v67ChartTotalNSFlops 7 ∧
    -- Worst-case executed (100% on-cadence guard restarts, 2x on-step NS)
    2 * 400 * v67ChartClos3SemTotalNSFlops 7 = 320472678400 ∧
    2 * 200 * v67ChartClos3SemTotalNSFlops 7 = 160236339200 ∧
    17 * (2 * 400 * v67ChartClos3SemTotalNSFlops 7) < 1600 * v67ChartTotalNSFlops 7 ∧
    34 * (2 * 200 * v67ChartClos3SemTotalNSFlops 7) < 1600 * v67ChartTotalNSFlops 7 := by
  decide

/-! ### V.4 ATG Box-Bounded `RMSNorm` Stability & Exact-Real SwiGLU FP16-Range / Q30-Guard Certificates -/

/-- Exact coordinatewise hard-box projection onto `[lo, hi]`: `max lo (min hi x)`.
Stateless clamping operator incurring **0 extra per-parameter persistent FP32 optimizer payload bytes**
(`atgStateBytes N = 4 * N`, excluding host metadata/telemetry/allocator overhead). -/
def boxProject (lo hi x : ℝ) : ℝ :=
  max lo (min hi x)

/-- Hard-box projection maps every real into `[lo, hi]` whenever `lo ≤ hi`. -/
theorem boxProject_mem {lo hi : ℝ} (h : lo ≤ hi) (x : ℝ) :
    lo ≤ boxProject lo hi x ∧ boxProject lo hi x ≤ hi := by
  unfold boxProject
  refine ⟨le_max_left _ _, max_le h (min_le_left _ _)⟩

/-- Symmetric hard-box projection enforces `|boxProject (-B) B x| ≤ B` for every `x : ℝ` (`0 ≤ B`). -/
theorem abs_boxProject_symm_le {B : ℝ} (hB : 0 ≤ B) (x : ℝ) :
    |boxProject (-B) B x| ≤ B := by
  have h := boxProject_mem (show -B ≤ B by linarith) x
  exact abs_le.mpr ⟨h.1, h.2⟩

/-- Single scalar `scalar_softsign` momentum step (exact match to `ChordATGOptim` in
`optim_chord_v67.py` with `wd = 0` and optional Nesterov lookahead):
`m' = β m + (1 - β) g`, `e = β m' + (1 - β) g` (if `nesterov`) else `m'`, `γ' = γ - η * softSign f e`. -/
noncomputable def softSignMomentumStep (β η f : ℝ) (nesterov : Bool) (st : ℝ × ℝ) (g : ℝ) :
    ℝ × ℝ :=
  let m' := β * st.2 + (1 - β) * g
  let e := if nesterov then β * m' + (1 - β) * g else m'
  (st.1 - η * softSign f e, m')

/-- Unbounded `scalar_softsign` parameter+momentum trajectory `(γ_t, m_t)` (`box_bounds = None`). -/
noncomputable def unboundedSoftSignTraj (β η f : ℝ) (nesterov : Bool) (γ₀ m₀ : ℝ)
    (g : ℕ → ℝ) : ℕ → ℝ × ℝ
  | 0 => (γ₀, m₀)
  | t + 1 => softSignMomentumStep β η f nesterov (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g t) (g t)

/-- ATG box-bounded `scalar_softsign` parameter+momentum trajectory `(γ_t, m_t)` applying
`boxProject (-B) B` after each step (`box_bounds = (-B, +B)`, `0` extra state bytes). -/
noncomputable def boxSoftSignTraj (B β η f : ℝ) (nesterov : Bool) (γ₀ m₀ : ℝ)
    (g : ℕ → ℝ) : ℕ → ℝ × ℝ
  | 0 => (γ₀, m₀)
  | t + 1 =>
    let nxt := softSignMomentumStep β η f nesterov (boxSoftSignTraj B β η f nesterov γ₀ m₀ g t) (g t)
    (boxProject (-B) B nxt.1, nxt.2)

/-- **Linear Divergence of Unbounded `scalar_softsign` (`unbounded_softSign_linear_divergence`):**
For ANY `0 ≤ β < 1`, `η > 0`, `f > 0`, `g_min > 0`, and BOTH standard (`nesterov = false`) and
Nesterov (`nesterov = true`) momentum: let `c = min 1 ((1 - β) * g_min / f) > 0`.
1. Under constant negative gradient sign (`m₀ ≤ 0`, `∀ t, g t ≤ -g_min`), unbounded `scalar_softsign`
   grows at least linearly: `γ₀ + T * (η * c) ≤ γ_T` for EVERY `T : ℕ` (taking full `+η` steps
   whenever `(1 - β) * g_min ≥ f`, even for arbitrarily small `g_min = 10⁻³` at `f = 10⁻⁴`!).
2. Symmetrically, under constant positive gradient sign (`0 ≤ m₀`, `∀ t, g_min ≤ g t`),
   `γ_T ≤ γ₀ - T * (η * c)` for EVERY `T : ℕ`.
3. Consequently, for ANY finite threshold `M : ℝ`, unbounded `scalar_softsign` escapes strictly
   above `M` (resp. below `-M`) in finite steps `T : ℕ`. -/
theorem unbounded_softSign_linear_divergence {β η f g_min : ℝ}
    (hβ0 : 0 ≤ β) (hβ1 : β < 1) (hη : 0 < η) (hf : 0 < f) (hgmin : 0 < g_min)
    (nesterov : Bool) (γ₀ m₀ : ℝ) (g : ℕ → ℝ) :
    let c := min 1 ((1 - β) * g_min / f)
    0 < c ∧
    ((m₀ ≤ 0 → (∀ t, g t ≤ -g_min) →
      (∀ T : ℕ, γ₀ + (T : ℝ) * (η * c) ≤ (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).1) ∧
      (∀ M : ℝ, ∃ T : ℕ, M < (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).1))) ∧
    ((0 ≤ m₀ → (∀ t, g_min ≤ g t) →
      (∀ T : ℕ, (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).1 ≤ γ₀ - (T : ℝ) * (η * c)) ∧
      (∀ M : ℝ, ∃ T : ℕ, (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).1 < -M))) := by
  dsimp only
  set c := min 1 ((1 - β) * g_min / f)
  have h1mβ : 0 < 1 - β := by linarith
  have hc_pos : 0 < c := lt_min zero_lt_one (div_pos (mul_pos h1mβ hgmin) hf)
  have hηc_pos : 0 < η * c := mul_pos hη hc_pos
  have hss_neg : ∀ e : ℝ, e ≤ -((1 - β) * g_min) → c ≤ -softSign f e := by
    intro e he
    have he_neg : e < 0 := by nlinarith
    have habs_e : |e| = -e := abs_of_neg he_neg
    have hge_pos : (1 - β) * g_min ≤ -e := by linarith
    unfold softSign
    rw [habs_e]
    by_cases hle : -e ≤ f
    · rw [max_eq_right hle]
      have hdiv : (1 - β) * g_min / f ≤ -(e / f) := by
        rw [show -(e / f) = (-e) / f by ring]
        exact div_le_div_of_nonneg_right hge_pos (le_of_lt hf)
      exact (min_le_right _ _).trans hdiv
    · push Not at hle
      rw [max_eq_left (le_of_lt hle)]
      have hne : e ≠ 0 := ne_of_lt he_neg
      have h1 : -(e / -e) = 1 := by field_simp [hne]
      rw [h1]
      exact min_le_left _ _
  have hss_pos : ∀ e : ℝ, (1 - β) * g_min ≤ e → c ≤ softSign f e := by
    intro e he
    have he_pos : 0 < e := by nlinarith
    have habs_e : |e| = e := abs_of_pos he_pos
    unfold softSign
    rw [habs_e]
    by_cases hle : e ≤ f
    · rw [max_eq_right hle]
      have hdiv : (1 - β) * g_min / f ≤ e / f :=
        div_le_div_of_nonneg_right he (le_of_lt hf)
      exact (min_le_right _ _).trans hdiv
    · push Not at hle
      rw [max_eq_left (le_of_lt hle)]
      have hne : e ≠ 0 := ne_of_gt he_pos
      have h1 : e / e = 1 := by field_simp [hne]
      rw [h1]
      exact min_le_left _ _
  refine ⟨hc_pos, ?_, ?_⟩
  · intro hm₀ hneg
    have hinv : ∀ T : ℕ,
        γ₀ + (T : ℝ) * (η * c) ≤ (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).1 ∧
        (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).2 ≤ 0 := by
      intro T
      induction T with
      | zero => simp [unboundedSoftSignTraj, hm₀]
      | succ T ih =>
        rcases ih with ⟨hγ, hm⟩
        unfold unboundedSoftSignTraj softSignMomentumStep
        dsimp only
        have hm'_le : β * (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).2 + (1 - β) * g T ≤
            -((1 - β) * g_min) := by
          have h1 : β * (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).2 ≤ 0 :=
            mul_nonpos_of_nonneg_of_nonpos hβ0 hm
          have h2 : (1 - β) * g T ≤ (1 - β) * (-g_min) :=
            mul_le_mul_of_nonneg_left (hneg T) (le_of_lt h1mβ)
          linarith
        have hm'_nonpos : β * (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).2 + (1 - β) * g T ≤ 0 := by
          nlinarith
        set m' := β * (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).2 + (1 - β) * g T
        have he_le : (if nesterov then β * m' + (1 - β) * g T else m') ≤ -((1 - β) * g_min) := by
          cases nesterov
          · simpa using hm'_le
          · simp only [↓reduceIte]
            have h1 : β * m' ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hβ0 hm'_nonpos
            have h2 : (1 - β) * g T ≤ (1 - β) * (-g_min) :=
              mul_le_mul_of_nonneg_left (hneg T) (le_of_lt h1mβ)
            linarith
        have hstep := hss_neg _ he_le
        refine ⟨?_, hm'_nonpos⟩
        have hcast : ((T + 1 : ℕ) : ℝ) = (T : ℝ) + 1 := by push_cast; ring
        rw [hcast]
        nlinarith
    refine ⟨fun T => (hinv T).1, fun M => ?_⟩
    obtain ⟨T, hT⟩ := exists_nat_gt ((M - γ₀) / (η * c))
    refine ⟨T, ?_⟩
    have hmul : M - γ₀ < (T : ℝ) * (η * c) := (div_lt_iff₀ hηc_pos).mp hT
    linarith [(hinv T).1]
  · intro hm₀ hpos
    have hinv : ∀ T : ℕ,
        (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).1 ≤ γ₀ - (T : ℝ) * (η * c) ∧
        0 ≤ (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).2 := by
      intro T
      induction T with
      | zero => simp [unboundedSoftSignTraj, hm₀]
      | succ T ih =>
        rcases ih with ⟨hγ, hm⟩
        unfold unboundedSoftSignTraj softSignMomentumStep
        dsimp only
        have hm'_ge : (1 - β) * g_min ≤
            β * (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).2 + (1 - β) * g T := by
          have h1 : 0 ≤ β * (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).2 :=
            mul_nonneg hβ0 hm
          have h2 : (1 - β) * g_min ≤ (1 - β) * g T :=
            mul_le_mul_of_nonneg_left (hpos T) (le_of_lt h1mβ)
          linarith
        have hm'_nn : 0 ≤ β * (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).2 + (1 - β) * g T := by
          nlinarith
        set m' := β * (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).2 + (1 - β) * g T
        have he_ge : (1 - β) * g_min ≤ (if nesterov then β * m' + (1 - β) * g T else m') := by
          cases nesterov
          · simpa using hm'_ge
          · simp only [↓reduceIte]
            have h1 : 0 ≤ β * m' := mul_nonneg hβ0 hm'_nn
            have h2 : (1 - β) * g_min ≤ (1 - β) * g T :=
              mul_le_mul_of_nonneg_left (hpos T) (le_of_lt h1mβ)
            linarith
        have hstep := hss_pos _ he_ge
        refine ⟨?_, hm'_nn⟩
        have hcast : ((T + 1 : ℕ) : ℝ) = (T : ℝ) + 1 := by push_cast; ring
        rw [hcast]
        nlinarith
    refine ⟨fun T => (hinv T).1, fun M => ?_⟩
    obtain ⟨T, hT⟩ := exists_nat_gt ((γ₀ + M) / (η * c))
    refine ⟨T, ?_⟩
    have hmul : γ₀ + M < (T : ℝ) * (η * c) := (div_lt_iff₀ hηc_pos).mp hT
    linarith [(hinv T).1]

/-- Logistic SiLU activation `SiLU(x) = x / (1 + exp(-x))`. -/
noncomputable def siluAct (x : ℝ) : ℝ :=
  x / (1 + Real.exp (-x))

/-- Scalar quadratic SwiGLU gating product `SiLU(a) * b`. -/
noncomputable def swigluScalar (a b : ℝ) : ℝ :=
  siluAct a * b

/-- Coordinatewise `RMSNorm` with learnable gain vector `γ`: `(RMSNorm_γ(x))_i = γ_i * rmsNorm ε x i`. -/
noncomputable def rmsNormGain {d : ℕ} (ε : ℝ) (γ x : Fin d → ℝ) (i : Fin d) : ℝ :=
  γ i * rmsNorm ε x i

/-- Exact-real vector SwiGLU hidden product `(SiLU(W_g y) ⊙ (W_u y))_k` (modeled in exact real
arithmetic `ℝ`; finite-precision intermediate binary16 rounding is outside this exact-real model). -/
noncomputable def swigluHidden {d d_ff : ℕ} (W_g W_u : Rect d_ff d) (y : Fin d → ℝ)
    (k : Fin d_ff) : ℝ :=
  swigluScalar (W_g.mulVec y k) (W_u.mulVec y k)

/-- Exact-real bias-free SwiGLU FFN output `W_d (SiLU(W_g y) ⊙ (W_u y))`. -/
noncomputable def swigluOut {d d_ff : ℕ} (W_g W_u : Rect d_ff d) (W_d : Rect d d_ff)
    (y : Fin d → ℝ) : Fin d → ℝ :=
  W_d.mulVec (swigluHidden W_g W_u y)

/-- Global upper bound `|SiLU(x)| ≤ |x|` for every `x : ℝ`. -/
theorem abs_siluAct_le (x : ℝ) : |siluAct x| ≤ |x| := by
  unfold siluAct
  have hden : 1 < 1 + Real.exp (-x) := by linarith [Real.exp_pos (-x)]
  have hden_pos : 0 < 1 + Real.exp (-x) := by linarith
  rw [abs_div, abs_of_pos hden_pos]
  exact div_le_self (abs_nonneg x) (le_of_lt hden)

/-- Positive-half lower bound `x / 2 ≤ SiLU(x)` for every `x ≥ 0`. -/
theorem siluAct_ge_half {x : ℝ} (hx : 0 ≤ x) : x / 2 ≤ siluAct x := by
  unfold siluAct
  have hexp : Real.exp (-x) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have hden_le : 1 + Real.exp (-x) ≤ 2 := by linarith
  have hden_pos : 0 < 1 + Real.exp (-x) := by linarith [Real.exp_pos (-x)]
  rw [div_le_div_iff₀ (by norm_num : (0 : ℝ) < 2) hden_pos]
  nlinarith

/-- **Finite-Step Shared-Gain Hidden SwiGLU Threshold Crossing (`> 65,520` & `checkedRoundQ30`
Guard `≥ 2^62`) under Unbounded `scalar_softsign` (`unbounded_rmsNorm_swiglu_overflows_fp16_and_q30`):**
When a shared scalar `RMSNorm` gain `fun _ => γ_t` evolves under unbounded `scalar_softsign`
(`box_bounds = None`, `wd = 0`) with constant negative gradient sign (`g t ≤ -g_min < 0`, `m₀ ≤ 0`),
on ANY gate/up pair `(w_g, w_u)` and input `x` with positive aligned unit-gain pre-activations
`a₀ = ⟨w_g, rmsNorm ε x⟩ > 0`, `b₀ = ⟨w_u, rmsNorm ε x⟩ > 0`:
1. Whenever `0 ≤ γ_T`, the exact-real hidden product grows quadratically:
   `(a₀ * b₀ / 2) * γ_T^2 ≤ swigluScalar ⟨w_g, RMSNorm_{γ_T}(x)⟩ ⟨w_u, RMSNorm_{γ_T}(x)⟩`.
2. There exists a finite step `T_fp16 : ℕ` where the exact-real hidden product strictly exceeds
   **`65,520`** (exceeding both IEEE 754 binary16 max-finite `65,504` and the `65,520`
   round-to-nearest-even binary16 overflow boundary!).
3. There exists a finite step `T_q30 : ℕ` where the exact-real hidden product strictly exceeds `2^30`
   AND violates `checkedRoundQ30`'s conservative `2^62` scaled-magnitude rejection guard
   (`(2 : ℝ)^62 ≤ |act T_q30 * 2^30|`, a hypothetical guard violation on the hidden activation;
   see `unbounded_rmsNorm_swigluOut_q30_guard_violation` below for an explicit projected FFN
   output `swigluOut` guard violation with `W_d = I`!). -/
theorem unbounded_rmsNorm_swiglu_overflows_fp16_and_q30 {d : ℕ}
    {ε β η f g_min : ℝ}
    (hβ0 : 0 ≤ β) (hβ1 : β < 1) (hη : 0 < η) (hf : 0 < f) (hgmin : 0 < g_min)
    (nesterov : Bool) (γ₀ m₀ : ℝ) (g : ℕ → ℝ)
    (hm₀ : m₀ ≤ 0) (hneg : ∀ t, g t ≤ -g_min)
    (w_g w_u x : Fin d → ℝ)
    (ha₀ : 0 < vecDot w_g (rmsNorm ε x))
    (hb₀ : 0 < vecDot w_u (rmsNorm ε x)) :
    let γ : ℕ → ℝ := fun T => (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).1
    let a₀ := vecDot w_g (rmsNorm ε x)
    let b₀ := vecDot w_u (rmsNorm ε x)
    let act : ℕ → ℝ := fun T =>
      swigluScalar (vecDot w_g (rmsNormGain ε (fun _ => γ T) x))
                   (vecDot w_u (rmsNormGain ε (fun _ => γ T) x))
    (∀ T : ℕ, 0 ≤ γ T → (a₀ * b₀ / 2) * (γ T) ^ 2 ≤ act T) ∧
    (∃ T_fp16 : ℕ, (65520 : ℝ) < act T_fp16) ∧
    (∃ T_q30 : ℕ, (2 : ℝ) ^ (30 : ℕ) < act T_q30 ∧
      (2 : ℝ) ^ (62 : ℕ) ≤ |act T_q30 * (2 : ℝ) ^ (30 : ℕ)|) := by
  dsimp only
  set γ : ℕ → ℝ := fun T => (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).1
  set a₀ := vecDot w_g (rmsNorm ε x)
  set b₀ := vecDot w_u (rmsNorm ε x)
  have hdot : ∀ (w : Fin d → ℝ) (s : ℝ),
      vecDot w (rmsNormGain ε (fun _ => s) x) = s * vecDot w (rmsNorm ε x) := by
    intro w s
    unfold vecDot rmsNormGain
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hquad : ∀ T : ℕ, 0 ≤ γ T →
      (a₀ * b₀ / 2) * (γ T) ^ 2 ≤
        swigluScalar (vecDot w_g (rmsNormGain ε (fun _ => γ T) x))
                     (vecDot w_u (rmsNormGain ε (fun _ => γ T) x)) := by
    intro T hγ_nn
    rw [hdot w_g (γ T), hdot w_u (γ T)]
    unfold swigluScalar
    have h1 := siluAct_ge_half (mul_nonneg hγ_nn (le_of_lt ha₀))
    have h2 : 0 ≤ γ T * b₀ := mul_nonneg hγ_nn (le_of_lt hb₀)
    have h3 : (γ T * a₀ / 2) * (γ T * b₀) ≤ siluAct (γ T * a₀) * (γ T * b₀) :=
      mul_le_mul_of_nonneg_right h1 h2
    linarith [show (γ T * a₀ / 2) * (γ T * b₀) = (a₀ * b₀ / 2) * (γ T) ^ 2 by ring]
  have hdiv := (unbounded_softSign_linear_divergence hβ0 hβ1 hη hf hgmin nesterov γ₀ m₀ g).2.1 hm₀ hneg
  have hab_pos : 0 < a₀ * b₀ / 2 := by positivity
  refine ⟨hquad, ?_, ?_⟩
  · set M_fp16 := max 0 (Real.sqrt (65520 / (a₀ * b₀ / 2)))
    obtain ⟨T, hT⟩ := hdiv.2 M_fp16
    refine ⟨T, ?_⟩
    have hγ_nn : 0 ≤ γ T := le_trans (le_max_left _ _) (le_of_lt hT)
    have hγ_gt : Real.sqrt (65520 / (a₀ * b₀ / 2)) < γ T :=
      lt_of_le_of_lt (le_max_right _ _) hT
    have hsq_gt : 65520 / (a₀ * b₀ / 2) < (γ T) ^ 2 := by
      have hnonneg : 0 ≤ 65520 / (a₀ * b₀ / 2) := by positivity
      calc 65520 / (a₀ * b₀ / 2)
          = (Real.sqrt (65520 / (a₀ * b₀ / 2))) ^ 2 := (Real.sq_sqrt hnonneg).symm
        _ < (γ T) ^ 2 := by nlinarith [Real.sqrt_nonneg (65520 / (a₀ * b₀ / 2))]
    have hmul : (65520 : ℝ) < (a₀ * b₀ / 2) * (γ T) ^ 2 := by
      have h := mul_lt_mul_of_pos_left hsq_gt hab_pos
      rwa [mul_div_cancel₀ _ (ne_of_gt hab_pos)] at h
    exact lt_of_lt_of_le hmul (hquad T hγ_nn)
  · set M_q30 := max 0 (Real.sqrt ((2 : ℝ) ^ (32 : ℕ) / (a₀ * b₀ / 2)))
    obtain ⟨T, hT⟩ := hdiv.2 M_q30
    refine ⟨T, ?_, ?_⟩
    · have hγ_nn : 0 ≤ γ T := le_trans (le_max_left _ _) (le_of_lt hT)
      have hγ_gt : Real.sqrt ((2 : ℝ) ^ (32 : ℕ) / (a₀ * b₀ / 2)) < γ T :=
        lt_of_le_of_lt (le_max_right _ _) hT
      have hsq_gt : (2 : ℝ) ^ (32 : ℕ) / (a₀ * b₀ / 2) < (γ T) ^ 2 := by
        have hnonneg : 0 ≤ (2 : ℝ) ^ (32 : ℕ) / (a₀ * b₀ / 2) := by positivity
        calc (2 : ℝ) ^ (32 : ℕ) / (a₀ * b₀ / 2)
            = (Real.sqrt ((2 : ℝ) ^ (32 : ℕ) / (a₀ * b₀ / 2))) ^ 2 := (Real.sq_sqrt hnonneg).symm
          _ < (γ T) ^ 2 := by nlinarith [Real.sqrt_nonneg ((2 : ℝ) ^ (32 : ℕ) / (a₀ * b₀ / 2))]
      have hmul : (2 : ℝ) ^ (32 : ℕ) < (a₀ * b₀ / 2) * (γ T) ^ 2 := by
        have h := mul_lt_mul_of_pos_left hsq_gt hab_pos
        rwa [mul_div_cancel₀ _ (ne_of_gt hab_pos)] at h
      have hlt : (2 : ℝ) ^ (30 : ℕ) < (2 : ℝ) ^ (32 : ℕ) := by norm_num
      linarith [hquad T hγ_nn]
    · have hγ_nn : 0 ≤ γ T := le_trans (le_max_left _ _) (le_of_lt hT)
      have hγ_gt : Real.sqrt ((2 : ℝ) ^ (32 : ℕ) / (a₀ * b₀ / 2)) < γ T :=
        lt_of_le_of_lt (le_max_right _ _) hT
      have hsq_gt : (2 : ℝ) ^ (32 : ℕ) / (a₀ * b₀ / 2) < (γ T) ^ 2 := by
        have hnonneg : 0 ≤ (2 : ℝ) ^ (32 : ℕ) / (a₀ * b₀ / 2) := by positivity
        calc (2 : ℝ) ^ (32 : ℕ) / (a₀ * b₀ / 2)
            = (Real.sqrt ((2 : ℝ) ^ (32 : ℕ) / (a₀ * b₀ / 2))) ^ 2 := (Real.sq_sqrt hnonneg).symm
          _ < (γ T) ^ 2 := by nlinarith [Real.sqrt_nonneg ((2 : ℝ) ^ (32 : ℕ) / (a₀ * b₀ / 2))]
      have hmul : (2 : ℝ) ^ (32 : ℕ) < (a₀ * b₀ / 2) * (γ T) ^ 2 := by
        have h := mul_lt_mul_of_pos_left hsq_gt hab_pos
        rwa [mul_div_cancel₀ _ (ne_of_gt hab_pos)] at h
      have hact_gt : (2 : ℝ) ^ (32 : ℕ) <
          swigluScalar (vecDot w_g (rmsNormGain ε (fun _ => γ T) x))
                       (vecDot w_u (rmsNormGain ε (fun _ => γ T) x)) :=
        lt_of_lt_of_le hmul (hquad T hγ_nn)
      have hact_pos : 0 < swigluScalar (vecDot w_g (rmsNormGain ε (fun _ => γ T) x))
                                       (vecDot w_u (rmsNormGain ε (fun _ => γ T) x)) :=
        lt_trans (by positivity) hact_gt
      rw [abs_of_pos (mul_pos hact_pos (by positivity))]
      have hpow : (2 : ℝ) ^ (62 : ℕ) = (2 : ℝ) ^ (32 : ℕ) * (2 : ℝ) ^ (30 : ℕ) := by norm_num
      rw [hpow]
      exact le_of_lt (mul_lt_mul_of_pos_right hact_gt (by positivity))

/-- **Projected FFN Output (`swigluOut`) Q30 Guard Violation under Unbounded `scalar_softsign`
(`unbounded_rmsNorm_swigluOut_q30_guard_violation`, B3):**
Directly instantiates `unbounded_rmsNorm_swiglu_overflows_fp16_and_q30` on an explicit identity
SwiGLU block (`W_g = W_u = W_d = I_d`, `x = 1`, ANY `d > 0`, `ε > 0`), proving that the
**projected FFN output `swigluOut`** (matching where `_quantize_q30_checked` is applied in
`models_chord_v66.py`) strictly exceeds `65,520` at finite step `T_fp16` and violates
`checkedRoundQ30`'s `2^62` scaled-magnitude rejection guard at finite step `T_q30` on EVERY
coordinate `r : Fin d`! -/
theorem unbounded_rmsNorm_swigluOut_q30_guard_violation {d : ℕ} (hd : 0 < d)
    {ε β η f g_min : ℝ} (hε : 0 < ε)
    (hβ0 : 0 ≤ β) (hβ1 : β < 1) (hη : 0 < η) (hf : 0 < f) (hgmin : 0 < g_min)
    (nesterov : Bool) (γ₀ m₀ : ℝ) (g : ℕ → ℝ)
    (hm₀ : m₀ ≤ 0) (hneg : ∀ t, g t ≤ -g_min) :
    let γ : ℕ → ℝ := fun T => (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).1
    let x : Fin d → ℝ := fun _ => 1
    let z : ℕ → Fin d → ℝ := fun T =>
      swigluOut (1 : Rect d d) (1 : Rect d d) (1 : Rect d d) (rmsNormGain ε (fun _ => γ T) x)
    (∃ T_fp16 : ℕ, ∀ r : Fin d, (65520 : ℝ) < z T_fp16 r) ∧
    (∃ T_q30 : ℕ, ∀ r : Fin d,
      (2 : ℝ) ^ (30 : ℕ) < z T_q30 r ∧
      (2 : ℝ) ^ (62 : ℕ) ≤ |z T_q30 r * (2 : ℝ) ^ (30 : ℕ)|) := by
  dsimp only
  let i0 : Fin d := ⟨0, hd⟩
  let e0 : Fin d → ℝ := fun j => if j = i0 then 1 else 0
  let x : Fin d → ℝ := fun _ => 1
  have hden_pos : 0 < Real.sqrt ((∑ _j : Fin d, (1 : ℝ) ^ 2) / (d : ℝ) + ε) :=
    rmsNorm_denom_pos hε x
  have hrms_eq : ∀ j : Fin d,
      rmsNorm ε x j = 1 / Real.sqrt ((∑ _k : Fin d, (1 : ℝ) ^ 2) / (d : ℝ) + ε) := fun _ => rfl
  have hdot_e0 : vecDot e0 (rmsNorm ε x) =
      1 / Real.sqrt ((∑ _k : Fin d, (1 : ℝ) ^ 2) / (d : ℝ) + ε) := by
    unfold vecDot e0
    simp only [ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte, hrms_eq]
  have ha₀ : 0 < vecDot e0 (rmsNorm ε x) := by rw [hdot_e0]; positivity
  have hT6 := unbounded_rmsNorm_swiglu_overflows_fp16_and_q30
    (ε := ε) hβ0 hβ1 hη hf hgmin nesterov γ₀ m₀ g hm₀ hneg e0 e0 x ha₀ ha₀
  have hz_eq : ∀ (T : ℕ) (r : Fin d),
      swigluOut (1 : Rect d d) (1 : Rect d d) (1 : Rect d d)
          (rmsNormGain ε (fun _ => (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).1) x) r =
        swigluScalar
          (vecDot e0 (rmsNormGain ε (fun _ => (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).1) x))
          (vecDot e0 (rmsNormGain ε (fun _ => (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).1) x)) := by
    intro T r
    unfold swigluOut swigluHidden
    simp only [Matrix.one_mulVec]
    have hdot_g :
        vecDot e0 (rmsNormGain ε (fun _ => (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).1) x) =
          rmsNormGain ε (fun _ => (unboundedSoftSignTraj β η f nesterov γ₀ m₀ g T).1) x r := by
      unfold vecDot e0 rmsNormGain
      simp only [ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte, hrms_eq]
    rw [hdot_g]
  rcases hT6.2.1 with ⟨T_fp16, hfp16⟩
  rcases hT6.2.2 with ⟨T_q30, hq1, hq2⟩
  refine ⟨⟨T_fp16, fun r => ?_⟩, ⟨T_q30, fun r => ?_⟩⟩
  · rw [hz_eq T_fp16 r]; exact hfp16
  · rw [hz_eq T_q30 r]; exact ⟨hq1, hq2⟩

/-- **Permanent All-Step `‖RMSNorm_{γ_T}(x)‖₂ ≤ B_norm · √d` Bound under ATG Box-Bounded
`scalar_softsign` (`box_softSign_rmsNorm_l2_bound`):**
Applying stateless `boxProject (-B_norm) B_norm` inside `scalar_softsign` enforces for ANY
arbitrary gradient sequence `g : ℕ → Fin d → ℝ`, ANY `d > 0`, `ε > 0`, `B_norm ≥ 0`, and EVERY
step `T : ℕ` (assuming `|γ₀ i| ≤ B_norm` at `T = 0`, and unconditionally for ALL `T ≥ 1`!):
1. **Permanent Box Invariance:** `∀ i, |γ_T i| ≤ B_norm`.
2. **All-Input Euclidean Norm Cap:** `‖RMSNorm_{γ_T}(x)‖₂² ≤ B_norm² * d` and
   `‖RMSNorm_{γ_T}(x)‖₂ ≤ B_norm * √d` for EVERY `x : Fin d → ℝ` (including `x = 0` and
   arbitrarily large `‖x‖₂`).
3. **Zero Extra Persistent Optimizer State:** `atgStateBytes N = 4 * N` (identical to O6). -/
theorem box_softSign_rmsNorm_l2_bound {d : ℕ} (hd : 0 < d) {ε B_norm β η f : ℝ}
    (hε : 0 < ε) (hB : 0 ≤ B_norm) (nesterov : Bool)
    (γ₀ m₀ : Fin d → ℝ) (g : ℕ → Fin d → ℝ) :
    let γ : ℕ → Fin d → ℝ :=
      fun T i => (boxSoftSignTraj B_norm β η f nesterov (γ₀ i) (m₀ i) (fun t => g t i) T).1
    (∀ T : ℕ, 1 ≤ T → ∀ i : Fin d, |γ T i| ≤ B_norm) ∧
    ((∀ i : Fin d, |γ₀ i| ≤ B_norm) → ∀ T : ℕ, ∀ i : Fin d, |γ T i| ≤ B_norm) ∧
    (∀ (γv : Fin d → ℝ), (∀ i : Fin d, |γv i| ≤ B_norm) → ∀ x : Fin d → ℝ,
      normSq (rmsNormGain ε γv x) ≤ B_norm ^ 2 * (d : ℝ) ∧
      Real.sqrt (normSq (rmsNormGain ε γv x)) ≤ B_norm * Real.sqrt (d : ℝ)) ∧
    (∀ N : ℕ, atgStateBytes N = 4 * N) := by
  dsimp only
  have hT_ge1 : ∀ T : ℕ, 1 ≤ T → ∀ i : Fin d,
      |(boxSoftSignTraj B_norm β η f nesterov (γ₀ i) (m₀ i) (fun t => g t i) T).1| ≤ B_norm := by
    intro T hT i
    cases T with
    | zero => omega
    | succ T' =>
      unfold boxSoftSignTraj
      exact abs_boxProject_symm_le hB _
  have hT_all : (∀ i : Fin d, |γ₀ i| ≤ B_norm) → ∀ T : ℕ, ∀ i : Fin d,
      |(boxSoftSignTraj B_norm β η f nesterov (γ₀ i) (m₀ i) (fun t => g t i) T).1| ≤ B_norm := by
    intro h0 T i
    cases T with
    | zero => exact h0 i
    | succ T' => exact hT_ge1 (T' + 1) (Nat.succ_pos T') i
  have hl2 : ∀ (γv : Fin d → ℝ), (∀ i : Fin d, |γv i| ≤ B_norm) → ∀ x : Fin d → ℝ,
      normSq (rmsNormGain ε γv x) ≤ B_norm ^ 2 * (d : ℝ) ∧
      Real.sqrt (normSq (rmsNormGain ε γv x)) ≤ B_norm * Real.sqrt (d : ℝ) := by
    intro γv hγ x
    have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
    set S := ∑ j : Fin d, (x j) ^ 2
    set denomSq := S / (d : ℝ) + ε
    have hS_nn : 0 ≤ S := Finset.sum_nonneg fun j _ => sq_nonneg (x j)
    have hden_pos : 0 < denomSq := by
      have : 0 ≤ S / (d : ℝ) := div_nonneg hS_nn (le_of_lt hd_pos)
      linarith
    have hS_div_le : S / denomSq ≤ (d : ℝ) := by
      rw [div_le_iff₀ hden_pos]
      have h1 : S = (d : ℝ) * (S / (d : ℝ)) := by field_simp [ne_of_gt hd_pos]
      have h2 : (d : ℝ) * (S / (d : ℝ)) ≤ (d : ℝ) * denomSq :=
        mul_le_mul_of_nonneg_left (by dsimp only [denomSq]; linarith) (le_of_lt hd_pos)
      linarith
    have hnsq : normSq (rmsNormGain ε γv x) ≤ B_norm ^ 2 * (d : ℝ) := by
      unfold normSq rmsNormGain rmsNorm
      have hpt : ∀ i : Fin d,
          (γv i * (x i / Real.sqrt denomSq)) ^ 2 ≤ B_norm ^ 2 * ((x i) ^ 2 / denomSq) := by
        intro i
        have hγsq : (γv i) ^ 2 ≤ B_norm ^ 2 := by
          have := pow_le_pow_left₀ (abs_nonneg (γv i)) (hγ i) 2
          rwa [sq_abs] at this
        have hrew : (γv i * (x i / Real.sqrt denomSq)) ^ 2 = (γv i) ^ 2 * ((x i) ^ 2 / denomSq) := by
          rw [mul_pow, div_pow, Real.sq_sqrt (le_of_lt hden_pos)]
        rw [hrew]
        exact mul_le_mul_of_nonneg_right hγsq (div_nonneg (sq_nonneg _) (le_of_lt hden_pos))
      calc ∑ i : Fin d, (γv i * (x i / Real.sqrt denomSq)) ^ 2
          ≤ ∑ i : Fin d, B_norm ^ 2 * ((x i) ^ 2 / denomSq) := Finset.sum_le_sum fun i _ => hpt i
        _ = B_norm ^ 2 * (S / denomSq) := by
            rw [← Finset.mul_sum, ← Finset.sum_div]
        _ ≤ B_norm ^ 2 * (d : ℝ) := mul_le_mul_of_nonneg_left hS_div_le (sq_nonneg _)
    refine ⟨hnsq, ?_⟩
    calc Real.sqrt (normSq (rmsNormGain ε γv x))
        ≤ Real.sqrt (B_norm ^ 2 * (d : ℝ)) := Real.sqrt_le_sqrt hnsq
      _ = Real.sqrt (B_norm ^ 2) * Real.sqrt (d : ℝ) := Real.sqrt_mul (sq_nonneg _) _
      _ = B_norm * Real.sqrt (d : ℝ) := by rw [Real.sqrt_sq hB]
  exact ⟨hT_ge1, hT_all, hl2, fun _ => rfl⟩

private theorem sqrt_normSq_mulVec_le_opNorm {m n : ℕ} (A : Rect m n) (y : Fin n → ℝ) :
    Real.sqrt (normSq (A.mulVec y)) ≤ opNormRect A * Real.sqrt (normSq y) := by
  let yv : Vec n := (EuclideanSpace.equiv (Fin n) ℝ).symm y
  have hyv_norm : ‖yv‖ = Real.sqrt (normSq y) := by
    rw [EuclideanSpace.norm_eq]
    congr 1
    unfold normSq
    refine Finset.sum_congr rfl fun j _ => ?_
    simp [yv, Real.norm_eq_abs, sq_abs]
  have hAy_norm : ‖A.toEuclideanLin yv‖ = Real.sqrt (normSq (A.mulVec y)) := by
    rw [EuclideanSpace.norm_eq]
    congr 1
    unfold normSq
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [toEuclideanLin_ofLp]
    simp [yv, Real.norm_eq_abs, sq_abs]
  rw [← hAy_norm, ← hyv_norm]
  exact opNormRect_mulVec_le A yv

private theorem abs_mulVec_le_opNorm {m n : ℕ} (A : Rect m n) (y : Fin n → ℝ) (i : Fin m) :
    |(A.mulVec y) i| ≤ opNormRect A * Real.sqrt (normSq y) := by
  have hsq : ((A.mulVec y) i) ^ 2 ≤ normSq (A.mulVec y) :=
    Finset.single_le_sum (f := fun j : Fin m => ((A.mulVec y) j) ^ 2)
      (fun j _ => sq_nonneg _) (Finset.mem_univ i)
  have h1 : |(A.mulVec y) i| ≤ Real.sqrt (normSq (A.mulVec y)) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt hsq
  exact h1.trans (sqrt_normSq_mulVec_le_opNorm A y)

/-- **Exact-Real All-Step Quadratic SwiGLU FP16-Magnitude (`< 65,504`) & Q30-Guard (`< 2^30`,
Exact `checkedRoundQ30` Non-Wraparound & `1/2`-ULP Accuracy) Certificate
(`box_rmsNorm_swiglu_fp16_q30_safe`, B1 & A2):**
Under ATG box-bounded `RMSNorm` (`|γ_T i| ≤ B_norm`, maintained for ALL training steps `T : ℕ`
by `boxSoftSignTraj` at `0` extra per-parameter FP32 momentum bytes) and conditional operator-norm
bounds `opNormRect W_g, W_u, W_d` (note: clipping `RMSNorm` gains alone does not maintain matrix
operator norms, and intermediate rounded FP16 arithmetic is outside this exact-real `ℝ` model):
for EVERY input `x : Fin d → ℝ` and EVERY step `T : ℕ`:
1. **Exact-Real Hidden SwiGLU Magnitude Bound:**
   `∀ k, |swigluHidden W_g W_u y k| ≤ opNormRect W_g * opNormRect W_u * B_norm^2 * d`.
   Whenever this bound is `< 65,504`, EVERY exact-real hidden product stays strictly below IEEE 754
   binary16 max-finite magnitude `65,504`!
2. **Exact-Real Full FFN Output Bound (no `√d_ff` loss!):**
   `‖swigluOut W_g W_u W_d y‖₂ ≤ opNormRect W_d * opNormRect W_g * opNormRect W_u * B_norm^2 * d`,
   hence every coordinate `|z r|` obeys the same `T`-independent cap.
3. **Permanent Exact-Real Q30 Guard & `1/2`-ULP Quantization Accuracy:** Whenever
   `opNormRect W_d * opNormRect W_g * opNormRect W_u * B_norm^2 * d < 2^30`, EVERY coordinate `z r`
   satisfies `|z r| < 2^30`, `|z r * 2^30| < 2^62` (`checkedRoundQ30` non-wraparound guard), exact
   integer recovery `(checkedRoundQ30 (z r)).toInt = roundNearestEven (z r * 2^30)`, AND explicit
   `1/2`-ULP accuracy `|(checkedRoundQ30 (z r)).toInt / 2^30 - z r| ≤ 1 / (2 * 2^30)`! -/
theorem box_rmsNorm_swiglu_fp16_q30_safe {d d_ff : ℕ} (hd : 0 < d) {ε B_norm β η f : ℝ}
    (hε : 0 < ε) (hB : 0 ≤ B_norm) (nesterov : Bool)
    (γ₀ m₀ : Fin d → ℝ) (g : ℕ → Fin d → ℝ) (hγ₀ : ∀ i : Fin d, |γ₀ i| ≤ B_norm)
    (W_g W_u : Rect d_ff d) (W_d : Rect d d_ff) (T : ℕ) (x : Fin d → ℝ) :
    let γ_T : Fin d → ℝ :=
      fun i => (boxSoftSignTraj B_norm β η f nesterov (γ₀ i) (m₀ i) (fun t => g t i) T).1
    let y := rmsNormGain ε γ_T x
    let h_ff := swigluHidden W_g W_u y
    let z := swigluOut W_g W_u W_d y
    (∀ k : Fin d_ff, |h_ff k| ≤ opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ)) ∧
    Real.sqrt (normSq z) ≤
      opNormRect W_d * opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ) ∧
    (∀ r : Fin d, |z r| ≤
      opNormRect W_d * opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ)) ∧
    (opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ) < 65504 →
      ∀ k : Fin d_ff, |h_ff k| < 65504) ∧
    (opNormRect W_d * opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ) < (2 : ℝ) ^ (30 : ℕ) →
      ∀ r : Fin d,
        |z r| < (2 : ℝ) ^ (30 : ℕ) ∧
        |z r * (2 : ℝ) ^ (30 : ℕ)| < (2 : ℝ) ^ (62 : ℕ) ∧
        (checkedRoundQ30 (z r)).toInt = roundNearestEven (z r * (2 : ℝ) ^ (30 : ℕ)) ∧
        |((checkedRoundQ30 (z r)).toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ) - z r| ≤
          1 / (2 * (2 : ℝ) ^ (30 : ℕ))) := by
  dsimp only
  set γ_T : Fin d → ℝ :=
    fun i => (boxSoftSignTraj B_norm β η f nesterov (γ₀ i) (m₀ i) (fun t => g t i) T).1
  set y := rmsNormGain ε γ_T x
  set h_ff := swigluHidden W_g W_u y
  set z := swigluOut W_g W_u W_d y
  have hbox := box_softSign_rmsNorm_l2_bound hd hε hB (β := β) (η := η) (f := f) nesterov γ₀ m₀ g
  have hγ_le : ∀ i : Fin d, |γ_T i| ≤ B_norm := hbox.2.1 hγ₀ T
  have hy_bd := hbox.2.2.1 γ_T hγ_le x
  have hy_sq : normSq y ≤ B_norm ^ 2 * (d : ℝ) := hy_bd.1
  have hy_l2 : Real.sqrt (normSq y) ≤ B_norm * Real.sqrt (d : ℝ) := hy_bd.2
  have hWg_nn : 0 ≤ opNormRect W_g := opNormRect_nonneg W_g
  have hWu_nn : 0 ≤ opNormRect W_u := opNormRect_nonneg W_u
  have hWd_nn : 0 ≤ opNormRect W_d := opNormRect_nonneg W_d
  have hh_coord : ∀ k : Fin d_ff,
      |h_ff k| ≤ opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ) := by
    intro k
    unfold h_ff swigluHidden swigluScalar
    rw [abs_mul]
    have ha : |siluAct (W_g.mulVec y k)| ≤ opNormRect W_g * Real.sqrt (normSq y) :=
      (abs_siluAct_le _).trans (abs_mulVec_le_opNorm W_g y k)
    have hb : |W_u.mulVec y k| ≤ opNormRect W_u * Real.sqrt (normSq y) :=
      abs_mulVec_le_opNorm W_u y k
    calc |siluAct (W_g.mulVec y k)| * |W_u.mulVec y k|
        ≤ (opNormRect W_g * Real.sqrt (normSq y)) * (opNormRect W_u * Real.sqrt (normSq y)) :=
          mul_le_mul ha hb (abs_nonneg _) (mul_nonneg hWg_nn (Real.sqrt_nonneg _))
      _ = opNormRect W_g * opNormRect W_u * normSq y := by
          rw [show (opNormRect W_g * Real.sqrt (normSq y)) * (opNormRect W_u * Real.sqrt (normSq y)) =
            opNormRect W_g * opNormRect W_u * (Real.sqrt (normSq y)) ^ 2 by ring,
            Real.sq_sqrt (normSq_nonneg y)]
      _ ≤ opNormRect W_g * opNormRect W_u * (B_norm ^ 2 * (d : ℝ)) :=
          mul_le_mul_of_nonneg_left hy_sq (mul_nonneg hWg_nn hWu_nn)
      _ = opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ) := by ring
  have hh_l2 : Real.sqrt (normSq h_ff) ≤ opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ) := by
    have hsq : normSq h_ff ≤ (opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ)) ^ 2 := by
      have hterm : ∀ k : Fin d_ff,
          (h_ff k) ^ 2 ≤ (opNormRect W_u * Real.sqrt (normSq y)) ^ 2 * (W_g.mulVec y k) ^ 2 := by
        intro k
        unfold h_ff swigluHidden swigluScalar
        have ha : (siluAct (W_g.mulVec y k)) ^ 2 ≤ (W_g.mulVec y k) ^ 2 := by
          have := pow_le_pow_left₀ (abs_nonneg _) (abs_siluAct_le (W_g.mulVec y k)) 2
          rwa [sq_abs, sq_abs] at this
        have hb : (W_u.mulVec y k) ^ 2 ≤ (opNormRect W_u * Real.sqrt (normSq y)) ^ 2 := by
          have := pow_le_pow_left₀ (abs_nonneg _) (abs_mulVec_le_opNorm W_u y k) 2
          rwa [sq_abs] at this
        calc (siluAct (W_g.mulVec y k) * W_u.mulVec y k) ^ 2
            = (W_u.mulVec y k) ^ 2 * (siluAct (W_g.mulVec y k)) ^ 2 := by ring
          _ ≤ (opNormRect W_u * Real.sqrt (normSq y)) ^ 2 * (W_g.mulVec y k) ^ 2 :=
              mul_le_mul hb ha (sq_nonneg _) (sq_nonneg _)
      have hWg_sq : normSq (W_g.mulVec y) ≤ (opNormRect W_g * Real.sqrt (normSq y)) ^ 2 := by
        have h1 := sqrt_normSq_mulVec_le_opNorm W_g y
        have h2 := pow_le_pow_left₀ (Real.sqrt_nonneg _) h1 2
        rwa [Real.sq_sqrt (normSq_nonneg _)] at h2
      calc normSq h_ff
          = ∑ k : Fin d_ff, (h_ff k) ^ 2 := rfl
        _ ≤ ∑ k : Fin d_ff, (opNormRect W_u * Real.sqrt (normSq y)) ^ 2 * (W_g.mulVec y k) ^ 2 :=
            Finset.sum_le_sum fun k _ => hterm k
        _ = (opNormRect W_u * Real.sqrt (normSq y)) ^ 2 * normSq (W_g.mulVec y) := by
            rw [← Finset.mul_sum]; rfl
        _ ≤ (opNormRect W_u * Real.sqrt (normSq y)) ^ 2 * (opNormRect W_g * Real.sqrt (normSq y)) ^ 2 :=
            mul_le_mul_of_nonneg_left hWg_sq (sq_nonneg _)
        _ = (opNormRect W_g * opNormRect W_u * normSq y) ^ 2 := by
            have hsqy : (Real.sqrt (normSq y)) ^ 2 = normSq y := Real.sq_sqrt (normSq_nonneg y)
            calc (opNormRect W_u * Real.sqrt (normSq y)) ^ 2 * (opNormRect W_g * Real.sqrt (normSq y)) ^ 2
                = opNormRect W_g ^ 2 * opNormRect W_u ^ 2 * ((Real.sqrt (normSq y)) ^ 2) ^ 2 := by ring
              _ = opNormRect W_g ^ 2 * opNormRect W_u ^ 2 * (normSq y) ^ 2 := by rw [hsqy]
              _ = (opNormRect W_g * opNormRect W_u * normSq y) ^ 2 := by ring
        _ ≤ (opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ)) ^ 2 := by
            have hbase : opNormRect W_g * opNormRect W_u * normSq y ≤
                opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ) := by
              have h1 := mul_le_mul_of_nonneg_left hy_sq (mul_nonneg hWg_nn hWu_nn)
              linarith
            exact pow_le_pow_left₀ (mul_nonneg (mul_nonneg hWg_nn hWu_nn) (normSq_nonneg y)) hbase 2
    have hnn : 0 ≤ opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ) := by positivity
    calc Real.sqrt (normSq h_ff)
        ≤ Real.sqrt ((opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ)) ^ 2) :=
          Real.sqrt_le_sqrt hsq
      _ = opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ) := Real.sqrt_sq hnn
  have hz_l2 : Real.sqrt (normSq z) ≤
      opNormRect W_d * opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ) := by
    calc Real.sqrt (normSq (W_d.mulVec h_ff))
        ≤ opNormRect W_d * Real.sqrt (normSq h_ff) := sqrt_normSq_mulVec_le_opNorm W_d h_ff
      _ ≤ opNormRect W_d * (opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ)) :=
          mul_le_mul_of_nonneg_left hh_l2 hWd_nn
      _ = opNormRect W_d * opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ) := by ring
  have hz_coord : ∀ r : Fin d,
      |z r| ≤ opNormRect W_d * opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (d : ℝ) := by
    intro r
    have hsq : (z r) ^ 2 ≤ normSq z :=
      Finset.single_le_sum (f := fun j : Fin d => (z j) ^ 2)
        (fun j _ => sq_nonneg _) (Finset.mem_univ r)
    have h1 : |z r| ≤ Real.sqrt (normSq z) := by
      rw [← Real.sqrt_sq_eq_abs]; exact Real.sqrt_le_sqrt hsq
    exact h1.trans hz_l2
  refine ⟨hh_coord, hz_l2, hz_coord, fun hfp16 k => lt_of_le_of_lt (hh_coord k) hfp16, ?_⟩
  intro hq30 r
  have hz_lt : |z r| < (2 : ℝ) ^ (30 : ℕ) := lt_of_le_of_lt (hz_coord r) hq30
  have hguard : |z r * (2 : ℝ) ^ (30 : ℕ)| < (2 : ℝ) ^ (62 : ℕ) := by
    rw [abs_mul, abs_of_pos (by positivity : (0 : ℝ) < (2 : ℝ) ^ (30 : ℕ))]
    have h1 : |z r| * (2 : ℝ) ^ (30 : ℕ) < (2 : ℝ) ^ (30 : ℕ) * (2 : ℝ) ^ (30 : ℕ) :=
      mul_lt_mul_of_pos_right hz_lt (by positivity)
    have h2 : (2 : ℝ) ^ (30 : ℕ) * (2 : ℝ) ^ (30 : ℕ) < (2 : ℝ) ^ (62 : ℕ) := by norm_num
    linarith
  have hex := checkedRoundQ30_exact hguard
  exact ⟨hz_lt, hguard, hex.1, hex.2⟩

/-- **Synthetic Constant-LR, Constant-Gradient Gain-Drift & Conditional `B_norm = 4` Envelope Witness
(`v67_box_rmsNorm_fp16_q30_witness`, B1, B2 & A3):**
A **synthetic constant-learning-rate (`η = 1e-3`), constant-gradient (`g = -1e-3`), unclipped**
witness illustrating a possible unbounded `scalar_softsign` `RMSNorm` gain-drift mechanism over
`12,512` updates (distinct from warmup+cosine-scheduled live runs, and contrasted with ATG
`B_norm = 4`):
1. **Synthetic unbounded drift over `12,512` steps (standard & Nesterov):** `γ_12512 ≥ 13.512`,
   so at fixed unit-gain pre-activation scale `a₀ = b₀ = 27`,
   `swigluScalar (γ_12512 * 27) (γ_12512 * 27) > 65,520` (exceeding both IEEE 754 binary16
   max-finite `65,504` and the `65,520` round-to-nearest-even overflow boundary!).
2. **ATG Box-Bounded (`B_norm = 4`) exact-real contrast:** for ALL `T : ℕ` and arbitrary gradients
   `g`, `|γ_T| ≤ 4`, keeping `|swigluScalar (γ_T * 27) (γ_T * 27)| ≤ 11,664 < 65,504` (`> 5.6×`
   exact-real headroom below binary16 max-finite).
3. **Conditional exact-real spectral envelopes at `B_norm = 4`** (under explicit operator-norm
   premises `opNormRect ≤ 3` at `d = 256` and `opNormRect ≤ 2` at `d = 768`; box-clipping `RMSNorm`
   gains alone does not maintain matrix operator norms, and intermediate rounded FP16 arithmetic is
   outside this exact-real model):
   - Width `d = 256`: `3 · 3 · 4² · 256 = 36,864 < 65,504` (hidden) and `3³ · 4² · 256 = 110,592`
     (`< 2^30` with `> 9,700×` Q30 headroom).
   - Width `d = 768`: `2 · 2 · 4² · 768 = 49,152 < 65,504` (hidden) and `2³ · 4² · 768 = 98,304`
     (`< 2^30` with `> 10,900×` Q30 headroom).
4. **One-moment FP32 payload accounting:** `atgStateBytes 1364556 = 5458224` (`4N` O6 unchanged). -/
theorem v67_box_rmsNorm_fp16_q30_witness :
    (∀ nesterov : Bool,
      let γ_unb := (unboundedSoftSignTraj (9 / 10) (1 / 1000) (1 / 10000) nesterov 1 0
        (fun _ => -(1 / 1000)) 12512).1
      (13512 / 1000 : ℝ) ≤ γ_unb ∧
      (65520 : ℝ) < swigluScalar (γ_unb * 27) (γ_unb * 27)) ∧
    (∀ (nesterov : Bool) (T : ℕ) (g : ℕ → ℝ),
      let γ_box := (boxSoftSignTraj 4 (9 / 10) (1 / 1000) (1 / 10000) nesterov 1 0 g T).1
      |γ_box| ≤ 4 ∧
      |swigluScalar (γ_box * 27) (γ_box * 27)| ≤ 11664 ∧
      (11664 : ℝ) < 65504) ∧
    ((3 : ℝ) * 3 * 4 ^ 2 * 256 = 36864 ∧ (36864 : ℝ) < 65504 ∧
      (3 : ℝ) * 3 * 3 * 4 ^ 2 * 256 = 110592 ∧ (110592 : ℝ) * 9700 < (2 : ℝ) ^ (30 : ℕ) ∧
      (2 : ℝ) * 2 * 4 ^ 2 * 768 = 49152 ∧ (49152 : ℝ) < 65504 ∧
      (2 : ℝ) * 2 * 2 * 4 ^ 2 * 768 = 98304 ∧ (98304 : ℝ) * 10900 < (2 : ℝ) ^ (30 : ℕ) ∧
      atgStateBytes 1364556 = 5458224) := by
  refine ⟨?_, ?_, ?_⟩
  · intro nesterov
    dsimp only
    have hdiv := (unbounded_softSign_linear_divergence
      (β := 9 / 10) (η := 1 / 1000) (f := 1 / 10000) (g_min := 1 / 1000)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      nesterov 1 0 (fun _ => -(1 / 1000))).2.1 (by norm_num) (fun _ => le_rfl)
    have hγ : (13512 / 1000 : ℝ) ≤
        (unboundedSoftSignTraj (9 / 10) (1 / 1000) (1 / 10000) nesterov 1 0
          (fun _ => -(1 / 1000)) 12512).1 := by
      have h1 := hdiv.1 12512
      have hc : min (1 : ℝ) ((1 - 9 / 10) * (1 / 1000) / (1 / 10000)) = 1 := by norm_num
      rw [hc] at h1
      norm_num at h1 ⊢
      linarith
    refine ⟨hγ, ?_⟩
    set γ_unb := (unboundedSoftSignTraj (9 / 10) (1 / 1000) (1 / 10000) nesterov 1 0
      (fun _ => -(1 / 1000)) 12512).1
    unfold swigluScalar
    have hpos : 0 ≤ γ_unb * 27 := by linarith
    have hsilu := siluAct_ge_half hpos
    have hmul : (γ_unb * 27 / 2) * (γ_unb * 27) ≤ siluAct (γ_unb * 27) * (γ_unb * 27) :=
      mul_le_mul_of_nonneg_right hsilu hpos
    nlinarith
  · intro nesterov T g
    dsimp only
    have hbox := (box_softSign_rmsNorm_l2_bound (d := 1) (by omega)
      (ε := 1) (B_norm := 4) (β := 9 / 10) (η := 1 / 1000) (f := 1 / 10000)
      (by norm_num) (by norm_num) nesterov (fun _ => 1) (fun _ => 0) (fun t _ => g t)).2.1
      (fun _ => by norm_num) T 0
    refine ⟨hbox, ?_, by norm_num⟩
    set γ_box := (boxSoftSignTraj 4 (9 / 10) (1 / 1000) (1 / 10000) nesterov 1 0 g T).1
    unfold swigluScalar
    rw [abs_mul]
    have h1 : |siluAct (γ_box * 27)| ≤ |γ_box * 27| := abs_siluAct_le _
    have h2 : |γ_box * 27| ≤ 4 * 27 := by
      rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 27)]
      linarith
    calc |siluAct (γ_box * 27)| * |γ_box * 27|
        ≤ (4 * 27) * (4 * 27) := mul_le_mul (h1.trans h2) h2 (abs_nonneg _) (by norm_num)
      _ = 11664 := by norm_num
  · norm_num [atgStateBytes]

/-- **Explicit Non-Vacuity Instantiation of BOTH Unbounded Divergence/Guard-Violation & Box-Bounded
Exact-Real Safety (`v67_box_rmsNorm_nonvacuous_instantiation`, B3, A1 & A2):**
1. Explicitly applies `unbounded_rmsNorm_swiglu_overflows_fp16_and_q30` AND
   `unbounded_rmsNorm_swigluOut_q30_guard_violation` on concrete `w_g = w_u = x = 1` and
   `W_g = W_u = W_d = I_256` (`d = 256, ε = 1e-5`, both momentum modes), returning finite steps
   `T_fp16` (`> 65,520`) and `T_q30` (`≥ 2^62` scaled Q30 guard violation directly on `swigluOut`!).
2. Explicitly applies `box_rmsNorm_swiglu_fp16_q30_safe` on `d = d_ff = 256`, `W_g = W_u = W_d = I_256`,
   `B_norm = 4`, `ε = 1e-5`, arbitrary `T : ℕ`, arbitrary `g`, and arbitrary `x : Fin 256 → ℝ`,
   certifying exact-real `|h_ff k| < 65,504`, `|z r| < 2^30`, `|z r * 2^30| < 2^62`, exact Q30
   rounding, and explicit `1/2`-ULP error `≤ 1 / (2 * 2^30)`. -/
theorem v67_box_rmsNorm_nonvacuous_instantiation :
    (∀ (nesterov : Bool),
      let γ : ℕ → ℝ := fun T =>
        (unboundedSoftSignTraj (9 / 10) (1 / 1000) (1 / 10000) nesterov 1 0
          (fun _ => -(1 / 1000)) T).1
      let x : Fin 256 → ℝ := fun _ => 1
      let z : ℕ → Fin 256 → ℝ := fun T =>
        swigluOut (1 : Rect 256 256) (1 : Rect 256 256) (1 : Rect 256 256)
          (rmsNormGain (1 / 100000) (fun _ => γ T) x)
      (∃ T_fp16 : ℕ, ∀ r : Fin 256, (65520 : ℝ) < z T_fp16 r) ∧
      (∃ T_q30 : ℕ, ∀ r : Fin 256,
        (2 : ℝ) ^ (30 : ℕ) < z T_q30 r ∧
        (2 : ℝ) ^ (62 : ℕ) ≤ |z T_q30 r * (2 : ℝ) ^ (30 : ℕ)|)) ∧
    (∀ (nesterov : Bool) (T : ℕ) (g : ℕ → Fin 256 → ℝ) (x : Fin 256 → ℝ),
      let γ_T : Fin 256 → ℝ :=
        fun i => (boxSoftSignTraj 4 (9 / 10) (1 / 1000) (1 / 10000) nesterov 1 0 (fun t => g t i) T).1
      let y := rmsNormGain (1 / 100000) γ_T x
      let h_ff := swigluHidden (1 : Rect 256 256) (1 : Rect 256 256) y
      let z := swigluOut (1 : Rect 256 256) (1 : Rect 256 256) (1 : Rect 256 256) y
      (∀ k : Fin 256, |h_ff k| < 65504) ∧
      (∀ r : Fin 256,
        |z r| < (2 : ℝ) ^ (30 : ℕ) ∧
        |z r * (2 : ℝ) ^ (30 : ℕ)| < (2 : ℝ) ^ (62 : ℕ) ∧
        (checkedRoundQ30 (z r)).toInt = roundNearestEven (z r * (2 : ℝ) ^ (30 : ℕ)) ∧
        |((checkedRoundQ30 (z r)).toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ) - z r| ≤
          1 / (2 * (2 : ℝ) ^ (30 : ℕ)))) := by
  refine ⟨?_, ?_⟩
  · intro nesterov
    exact unbounded_rmsNorm_swigluOut_q30_guard_violation (d := 256) (by omega)
      (ε := 1 / 100000) (β := 9 / 10) (η := 1 / 1000) (f := 1 / 10000) (g_min := 1 / 1000)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      nesterov 1 0 (fun _ => -(1 / 1000)) (by norm_num) (fun _ => le_rfl)
  · intro nesterov T g x
    dsimp only
    have hsafe := box_rmsNorm_swiglu_fp16_q30_safe (d := 256) (d_ff := 256) (by omega)
      (ε := 1 / 100000) (B_norm := 4) (β := 9 / 10) (η := 1 / 1000) (f := 1 / 10000)
      (by norm_num) (by norm_num) nesterov (fun _ => 1) (fun _ => 0) g
      (fun _ => by norm_num) (1 : Rect 256 256) (1 : Rect 256 256) (1 : Rect 256 256) T x
    have h1 : opNormRect (1 : Rect 256 256) = 1 := opNormRect_one (by omega)
    refine ⟨hsafe.2.2.2.1 (by rw [h1]; norm_num), hsafe.2.2.2.2 (by rw [h1]; norm_num)⟩

end V67
end Chord
