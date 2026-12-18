-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.InferenceComplexityV67

/-!
# Chord v7.0 — Formal Arithmetic Tensor Geometry (ATG) Direct Weight & Operator Transport

This standalone module formalizes the exact mathematical contracts for direct ATG weight and
operator transport `T_ATG(W_teacher [, Σ_sketch]) → W_Chord` in exact real arithmetic
(`trustLevel = 0`, zero unproved placeholders, standard logical foundations only).

Scope note: All theorems in this file are exact-real structural identities, matching
optimality/separation bounds, impossibility obstructions, and compositional certificates
quantified over supplied valid local error witnesses. Certifying a specific pretrained
checkpoint additionally requires supplying verified finite-precision enclosures and empirical
activation witnesses for that checkpoint.

## Wave 1 Contents
1. **§1 Exact Residual Gauges & Width-Reduction RMSNorm Transport:**
   - Isometric preservation of `normSq` (`normSq_mulVec_isometry`) and `rmsNorm` orthogonal
     equivariance (`rmsNorm_orthogonal_equivariant`).
   - Exact retained-width RMSNorm transport law (`rmsNorm_retained_width_transport`) and exact
     residual-branch intertwining transport (`rmsNorm_retained_branch_transport`).
   - Exact SwiGLU monomial `(Π, D_±)` gauge invariance (`swiglu_monomial_gauge_exact`).
2. **§2 Three-Factor Clos-Monarch Representation, Sharp Separation, Non-Closedness & Cross-Ratio Test:**
   - Full `(b * a) × (b * a)` Clos-3 operator `closDense`, exact equivalence with `clos3Slice`
     (`closDense_eq_clos3Slice`), and exact diagonal embedding (`diagonal_mem_closDense`).
   - Exact nonsingular cross-ratio simultaneous diagonalizability characterization
     (`clos3_nonsingular_crossRatio_iff`).
   - Non-closedness of unconstrained `C_{2,2}` via the defective Jordan limit
     (`clos3_unbounded_nonclosed_jordan`), showing unconstrained Clos-3 approximation need not
     attain its infimum (closed bounded factor sets provide a sufficient compactness condition).
   - **Sharp `4 × 4` Clos-3 Gauge Separation Theorem (`clos3_cross_block_separation_sharp`):**
     for `W = [[Z, I], [I, X]]` and strictly ordered covariance `Σ = diag(4, 3, 2, 1)`, proves
     that in EVERY ordered orthonormal PCA eigenbasis `Q` (`Qᵀ Q = 1`, `Σ Q = Q Σ`), the exact
     Clos-3 squared spectral optimum equals `inf_{C ∈ C_{2,2}} ‖Qᵀ W Q - C‖_op² = 1 - 1 / √2`
     (attained), while an explicit orthogonal residual gauge `Q* ∈ O(4)` achieves `0` Clos-3 error.
3. **§3 Exact DeltaNet Algebraic Transplants:**
   - Exact zero-extra-state pre-read to post-read identity (`delta_postRead_from_preRead`),
     document-start witness (`delta_postRead_docStart`), and segmented incremental wrapper
     (`deltaDecodeStep_postRead_eq`).
   - Exact state-compression defect formula, spectral bound, Frobenius bound, Pythagorean splits,
     and readout defect (`delta_state_projection_defect`).
   - Exact SiLU depthwise-convolution realization inside Chord's `conj3` / `segConjConv4`
     (`siluAct_eq_conj3_exact`, `segConjConv4_silu_exact`).
4. **§4 Exact Positive-Null Anchor Embedding, RoPE Page Dispersion & Mixed Secant-Omission Cert:**
   - Exact zero-bias ordinary-softmax embedding into `visibleDenseRetrieval` AND exact
     invariance of `pageFirstMomentCov` under anchor value shift
     (`ordinarySoftmax_anchor_and_cov_invariant`).
   - Planar RoPE chord identity (`rope_chord_sq_eq`), general weighted M-RoPE phase+content
     centroid radius (`rope_page_phase_radius`), and exact consecutive-position Dirichlet
     centroid & RMS dispersion (`rope_dirichlet_centroid_and_rms`).
   - Mixed low-rank secant + remote-tail omission certificate (`paged_mixed_secant_remote_cert`),
     box-free ball-only corollary (`paged_ball_mixed_secant_remote_cert`), single-logit pullback
     (`pulledBack_fusion_single_logit_cert`), and direct composition into Part VI.3 pulled-back
     output-logit certificates (`mixed_secant_remote_pulledBack_logit_cert`).

## Wave 2 Contents
5. **§5 Hard Information-Theoretic Obstructions & Lower Bounds:**
   - Weight-only two-orthogonal-support minimax lower bound `≥ r / 2` (average risk `≥ 1 / 2`) vs.
     `0` error with `Σ`-aware projection (`weightOnly_twoSupports_minimax`).
   - Non-commuting 2-step DeltaNet transition lower bound `|a_1 a_2 β_1 β_2 c s| / 2` (attaining
     `|a_1 a_2 β_1 β_2| / 4` at `c = s = 1 / √2`) (`delta_noncommuting_singleStep_lower`) AND
     commuting orthogonal-key rank-2 / unconstrained-`a` obstruction (`delta_commuting_rank2_obstruction`).
   - SwiGLU exact quadratic even-part law and arbitrary-width 1-layer vs. 2-layer RMSNorm+SwiGLU
     depth obstruction `≥ 143847 / 7389655 > 19 / 1000` (`swiglu_depth_even_part_obstruction`).
   - Sharp anti-correlated SwiGLU gate-merge obstruction `= tanh(1 / 2)`
     (`swiglu_anticorrelated_gate_obstruction`).
   - ViT content-dependent attention variance decomposition (`vit_content_variance_decomp`),
     axial `BiExpScan2D` Kronecker dictionary + rank-`S` summary relay transport & Eckart–Young
     lower bound (`axial_scan_relay_transport_cert`), and arbitrary-depth end-to-end logit-rank
     lower bound (`logit_rank_lower_bound`).
6. **§6 Constructive Transport Optimality, Oscillatory RoPE & O6 Primal-Dual Healing:**
   - Empirical `Σ`-sketch multiplicative near-optimality `(1 + ξ)(1 + ε) / (1 - ε)` and
     Loewner covariance-sandwich transfer (`weightedErr_empirical_transfer`,
     `cov_sandwich_weightedFrob_transfer`).
   - Normal-equation least-squares optimality (`normal_eq_leastSquares_optimal`,
     `frob_subspace_normal_eq_optimal`), Clos-3 weighted middle-factor global optimality
     (`clos3_weighted_leastSquares_optimal`), and downstream doubly-weighted projection optimality
     (`downstream_doublyWeighted_opt_cert`).
   - Global `11 / 10`-Lipschitz bound for `siluAct` (`siluAct_lipschitz_eleven_tenths`) and
     gauge-invariant SwiGLU neuron-cluster merging bound + centroid optimality
     (`swiglu_cluster_merge_error`).
   - Oscillatory RoPE moment scan `r_t = ρ R(θ) r_{t-1} + b v_t` exact convolution & horizon-independent
     BIBO stability (`oscillatory_rope_scan_bibo`).
   - O6 primal-dual local healing lower certificate with nonlinear remainder `R_2` and Clos-3
     block-nuclear specialization (`o6_primal_dual_healing_lower_cert`).
7. **§7 Master Compositional Logit-Transfer & Healing Certificate:**
   - Layerwise scalar and two-rail unrolled transport budget + O6 Clos-3 three-leg healing drift
     (`transportBudget_unroll_and_ATG_drift`).
   - Shift-invariant logit oscillation CE (`≤ D`), softmax `ℓ₁` (`≤ 2 tanh(D / 4)`), and exact
     Hoeffding KL divergence (`≤ D² / 8`) certificate (`logit_oscillation_ce_tv_kl_cert`).
   - Flagship end-to-end `atg_master_transport_logit_certificate` composing unrolled layerwise
     transport + mixed secant/omission retrieval + pulled-back single & paired logits + top-1 +
     CE/TV/KL + O6 drift + Part V.4 FP16/Q30 SwiGLU safety + exact integer rail arithmetic.
-/

namespace Chord
namespace V70

open Finset
open Chord.V67

noncomputable section

/-! ## §1. Exact Residual Gauges & Width-Reduction RMSNorm Transport -/

section ExactGaugesAndRMSNorm

/-- Exact matrix-transpose dot-product identity: `⟨A x, A x⟩ = ⟨x, (Aᵀ A) x⟩`. -/
private theorem dotProduct_mulVec_self {m n : ℕ} (A : Rect m n) (x : Fin n → ℝ) :
    dotProduct (A.mulVec x) (A.mulVec x) = dotProduct x ((A.transpose * A).mulVec x) := by
  simp only [Matrix.mulVec, dotProduct, Matrix.mul_apply, Matrix.transpose_apply]
  calc ∑ i : Fin m, (∑ j : Fin n, A i j * x j) * (∑ k : Fin n, A i k * x k)
      = ∑ i : Fin m, ∑ j : Fin n, ∑ k : Fin n, x j * (A i j * A i k * x k) := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl (fun j _ => ?_)
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl (fun k _ => by ring)
    _ = ∑ j : Fin n, ∑ i : Fin m, ∑ k : Fin n, x j * (A i j * A i k * x k) := Finset.sum_comm
    _ = ∑ j : Fin n, x j * ∑ k : Fin n, (∑ i : Fin m, A i j * A i k) * x k := by
          refine Finset.sum_congr rfl (fun j _ => ?_)
          rw [Finset.sum_comm, Finset.mul_sum]
          refine Finset.sum_congr rfl (fun k _ => ?_)
          rw [Finset.sum_mul, Finset.mul_sum]

/-- Any column-isometric matrix `U : Rect m n` (`Uᵀ U = 1`) preserves squared Euclidean norm. -/
theorem normSq_mulVec_isometry {m n : ℕ} {U : Rect m n} (hU : U.transpose * U = 1)
    (x : Fin n → ℝ) :
    normSq (U.mulVec x) = normSq x := by
  have h1 := dotProduct_mulVec_self U x
  have h2 : normSq (U.mulVec x) = dotProduct (U.mulVec x) (U.mulVec x) := by
    unfold normSq dotProduct
    exact Finset.sum_congr rfl (fun i _ => sq _)
  have h3 : normSq x = dotProduct x x := by
    unfold normSq dotProduct
    exact Finset.sum_congr rfl (fun i _ => sq _)
  rw [h2, h1, hU, Matrix.one_mulVec, ← h3]

/-- For any column-isometric matrix `U` (`Uᵀ U = 1`), `opNormRect U ≤ 1` (and `opNormRect Uᵀ ≤ 1`). -/
theorem opNormRect_le_one_of_isometry {m n : ℕ} {U : Rect m n} (hU : U.transpose * U = 1) :
    opNormRect U ≤ 1 ∧ opNormRect U.transpose ≤ 1 := by
  have hU_le : opNormRect U ≤ 1 := by
    rw [opNormRect_le_iff (by norm_num)]
    intro x
    have hsq : ‖U.toEuclideanLin x‖ ^ 2 = ‖x‖ ^ 2 := by
      rw [vec_norm_sq_eq_normSq, vec_norm_sq_eq_normSq]
      have hcoord : (U.toEuclideanLin x).ofLp = U.mulVec x.ofLp := by
        funext i; exact toEuclideanLin_ofLp U x i
      rw [hcoord]
      exact normSq_mulVec_isometry hU x.ofLp
    have hle : ‖U.toEuclideanLin x‖ ≤ ‖x‖ := by
      nlinarith [norm_nonneg (U.toEuclideanLin x), norm_nonneg x]
    linarith
  exact ⟨hU_le, by rwa [opNormRect_transpose]⟩

/-- **Exact Residual Orthogonal Equivariance of RMSNorm (`rmsNorm_orthogonal_equivariant`):**
For every orthogonal residual matrix `Q : Rect d d` (`Qᵀ Q = 1`), any stabilization constant
`ε : ℝ`, and any residual vector `x : Fin d → ℝ`,
`rmsNorm ε (Q x) = Q (rmsNorm ε x)`. -/
theorem rmsNorm_orthogonal_equivariant {d : ℕ} {Q : Rect d d} (hQ : Q.transpose * Q = 1)
    (ε : ℝ) (x : Fin d → ℝ) :
    rmsNorm ε (Q.mulVec x) = Q.mulVec (rmsNorm ε x) := by
  funext i
  unfold rmsNorm
  have hns : ∑ j : Fin d, (Q.mulVec x j) ^ 2 = ∑ j : Fin d, (x j) ^ 2 :=
    normSq_mulVec_isometry hQ x
  rw [hns]
  simp only [Matrix.mulVec, dotProduct]
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  ring

/-- **Exact Retained-Width RMSNorm Transport Law (`rmsNorm_retained_width_transport`):**
Let `U : Rect dT dS` be an orthonormal basis (`Uᵀ U = 1`) for the retained `dS`-dimensional
subspace of a width-`dT` teacher. Setting `λ > 0` with `λ² · dT · εT = dS · εS`, every
retained activation `x = U y` satisfies the exact transport identity
`rmsNorm εS (λ • y) = √(dS / dT) • Uᵀ (rmsNorm εT (U y))`. -/
theorem rmsNorm_retained_width_transport {dT dS : ℕ} (hdT : 0 < dT) (hdS : 0 < dS)
    {U : Rect dT dS} (hU : U.transpose * U = 1)
    {εT εS lam : ℝ} (hεT : 0 < εT) (hlam : 0 < lam)
    (hscale : lam ^ 2 * (dT : ℝ) * εT = (dS : ℝ) * εS)
    (y : Fin dS → ℝ) :
    rmsNorm εS (fun i => lam * y i) =
      fun i => Real.sqrt ((dS : ℝ) / (dT : ℝ)) *
        (U.transpose.mulVec (rmsNorm εT (U.mulVec y))) i := by
  have hdT_pos : (0 : ℝ) < (dT : ℝ) := Nat.cast_pos.mpr hdT
  have hdS_pos : (0 : ℝ) < (dS : ℝ) := Nat.cast_pos.mpr hdS
  have hdT_ne : (dT : ℝ) ≠ 0 := ne_of_gt hdT_pos
  have hdS_ne : (dS : ℝ) ≠ 0 := ne_of_gt hdS_pos
  have hlam_ne : lam ≠ 0 := ne_of_gt hlam
  have hnsU : ∑ j : Fin dT, (U.mulVec y j) ^ 2 = ∑ j : Fin dS, (y j) ^ 2 :=
    normSq_mulVec_isometry hU y
  have hUtU : U.transpose.mulVec (U.mulVec y) = y := by
    rw [Matrix.mulVec_mulVec, hU, Matrix.one_mulVec]
  set S : ℝ := ∑ j : Fin dS, (y j) ^ 2
  have hS_nn : 0 ≤ S := Finset.sum_nonneg (fun j _ => sq_nonneg (y j))
  set radT : ℝ := S / (dT : ℝ) + εT
  have hradT_pos : 0 < radT := by
    have : 0 ≤ S / (dT : ℝ) := div_nonneg hS_nn (le_of_lt hdT_pos)
    linarith
  have hsum_lam : ∑ j : Fin dS, (lam * y j) ^ 2 = lam ^ 2 * S := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun j _ => by ring)
  have hradS : (lam ^ 2 * S) / (dS : ℝ) + εS =
      (lam ^ 2 * ((dT : ℝ) / (dS : ℝ))) * radT := by
    dsimp only [radT]
    have hεS_eq : εS = lam ^ 2 * (dT : ℝ) * εT / (dS : ℝ) := by
      field_simp [hdS_ne]
      linarith
    rw [hεS_eq]
    field_simp [hdT_ne, hdS_ne]
  have hsqrt_radS :
      Real.sqrt ((lam ^ 2 * S) / (dS : ℝ) + εS) =
        lam * Real.sqrt ((dT : ℝ) / (dS : ℝ)) * Real.sqrt radT := by
    rw [hradS, Real.sqrt_mul (mul_nonneg (sq_nonneg lam) (div_nonneg (le_of_lt hdT_pos) (le_of_lt hdS_pos))),
        Real.sqrt_mul (sq_nonneg lam), Real.sqrt_sq (le_of_lt hlam)]
  have hsqrt_inv :
      Real.sqrt ((dS : ℝ) / (dT : ℝ)) * Real.sqrt ((dT : ℝ) / (dS : ℝ)) = 1 := by
    rw [← Real.sqrt_mul (div_nonneg (le_of_lt hdS_pos) (le_of_lt hdT_pos))]
    have h1 : (dS : ℝ) / (dT : ℝ) * ((dT : ℝ) / (dS : ℝ)) = 1 := by
      field_simp [hdT_ne, hdS_ne]
    rw [h1, Real.sqrt_one]
  have hsqrt_dT_pos : 0 < Real.sqrt ((dT : ℝ) / (dS : ℝ)) :=
    Real.sqrt_pos.mpr (div_pos hdT_pos hdS_pos)
  have hsqrt_radT_pos : 0 < Real.sqrt radT := Real.sqrt_pos.mpr hradT_pos
  funext i
  have hrms_coord : ∀ j : Fin dT, rmsNorm εT (U.mulVec y) j = U.mulVec y j / Real.sqrt radT := by
    intro j; unfold rmsNorm; rw [hnsU]
  have hrhs_mv :
      U.transpose.mulVec (rmsNorm εT (U.mulVec y)) i = y i / Real.sqrt radT := by
    change ∑ j : Fin dT, U.transpose i j * rmsNorm εT (U.mulVec y) j = y i / Real.sqrt radT
    simp_rw [hrms_coord]
    have hpull :
        ∑ j : Fin dT, U.transpose i j * (U.mulVec y j / Real.sqrt radT) =
          (∑ j : Fin dT, U.transpose i j * U.mulVec y j) / Real.sqrt radT := by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl (fun j _ => by ring)
    rw [hpull]
    have hcoord : ∑ j : Fin dT, U.transpose i j * U.mulVec y j = y i :=
      congrFun hUtU i
    rw [hcoord]
  rw [hrhs_mv]
  unfold rmsNorm
  rw [hsum_lam, hsqrt_radS]
  have hne1 : Real.sqrt ((dT : ℝ) / (dS : ℝ)) ≠ 0 := ne_of_gt hsqrt_dT_pos
  have hne2 : Real.sqrt radT ≠ 0 := ne_of_gt hsqrt_radT_pos
  calc (lam * y i) / (lam * Real.sqrt ((dT : ℝ) / (dS : ℝ)) * Real.sqrt radT)
      = y i / (Real.sqrt ((dT : ℝ) / (dS : ℝ)) * Real.sqrt radT) := by
          field_simp [hlam_ne, hne1, hne2]
    _ = Real.sqrt ((dS : ℝ) / (dT : ℝ)) * (y i / Real.sqrt radT) := by
          field_simp [hne1, hne2]
          calc y i = y i * 1 := (mul_one _).symm
            _ = y i * (Real.sqrt ((dS : ℝ) / (dT : ℝ)) * Real.sqrt ((dT : ℝ) / (dS : ℝ))) := by
                  rw [hsqrt_inv]
            _ = y i * Real.sqrt ((dT : ℝ) / (dS : ℝ)) * Real.sqrt ((dS : ℝ) / (dT : ℝ)) := by ring

/-- **Exact Retained-Subspace Branch Intertwining Transport (`rmsNorm_retained_branch_transport`):**
Absorbing teacher RMSNorm diagonal gain `γ` into `A_S = √(dT / dS) · (A · diag(γ) · U · Q)` and
projecting the output projection via `B_S = λ · (Qᵀ · Uᵀ · B)` intertwines any teacher branch
`x ↦ B · f(A · rmsNormGain εT γ x)` identically on retained activations `x = U (Q y)` encoded
as `P x = λ • y`. -/
theorem rmsNorm_retained_branch_transport {dT dS dMid : ℕ} (hdT : 0 < dT) (hdS : 0 < dS)
    {U : Rect dT dS} {Q : Rect dS dS}
    (hU : U.transpose * U = 1) (hQ : Q.transpose * Q = 1)
    {εT εS lam : ℝ} (hεT : 0 < εT) (hlam : 0 < lam)
    (hscale : lam ^ 2 * (dT : ℝ) * εT = (dS : ℝ) * εS)
    (γ : Fin dT → ℝ) (A : Rect dMid dT) (B : Rect dT dMid)
    (f : (Fin dMid → ℝ) → (Fin dMid → ℝ)) (y : Fin dS → ℝ) :
    let UQ : Rect dT dS := U * Q
    let A_S : Rect dMid dS := Real.sqrt ((dT : ℝ) / (dS : ℝ)) • (A * Matrix.diagonal γ * UQ)
    let B_S : Rect dS dMid := lam • (UQ.transpose * B)
    let x_T : Fin dT → ℝ := UQ.mulVec y
    let x_S : Fin dS → ℝ := fun i => lam * y i
    B_S.mulVec (f (A_S.mulVec (rmsNorm εS x_S))) =
      (lam • UQ.transpose).mulVec (B.mulVec (f (A.mulVec (rmsNormGain εT γ x_T)))) := by
  intro UQ A_S B_S x_T x_S
  have hUQ : UQ.transpose * UQ = 1 := by
    dsimp only [UQ]
    rw [Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc U.transpose U Q,
        hU, Matrix.one_mul, hQ]
  have hdT_pos : (0 : ℝ) < (dT : ℝ) := Nat.cast_pos.mpr hdT
  have hdS_pos : (0 : ℝ) < (dS : ℝ) := Nat.cast_pos.mpr hdS
  have hsqrt_prod :
      Real.sqrt ((dT : ℝ) / (dS : ℝ)) * Real.sqrt ((dS : ℝ) / (dT : ℝ)) = 1 := by
    rw [← Real.sqrt_mul (div_nonneg (le_of_lt hdT_pos) (le_of_lt hdS_pos))]
    have h1 : (dT : ℝ) / (dS : ℝ) * ((dS : ℝ) / (dT : ℝ)) = 1 := by
      field_simp [ne_of_gt hdT_pos, ne_of_gt hdS_pos]
    rw [h1, Real.sqrt_one]
  -- Show `A_S (rmsNorm εS x_S) = A (rmsNormGain εT γ x_T)`
  have hmid : A_S.mulVec (rmsNorm εS x_S) = A.mulVec (rmsNormGain εT γ x_T) := by
    have hrms := rmsNorm_retained_width_transport hdT hdS hUQ hεT hlam hscale y
    have hrms_T_in_range :
        UQ.mulVec (UQ.transpose.mulVec (rmsNorm εT x_T)) = rmsNorm εT x_T := by
      funext i
      have hcoord : ∀ j : Fin dT,
          rmsNorm εT x_T j = x_T j / Real.sqrt ((∑ k : Fin dT, (x_T k) ^ 2) / (dT : ℝ) + εT) :=
        fun _ => rfl
      set D := Real.sqrt ((∑ k : Fin dT, (x_T k) ^ 2) / (dT : ℝ) + εT)
      have hmul_div :
          (UQ * UQ.transpose).mulVec (rmsNorm εT x_T) i =
            ((UQ * UQ.transpose).mulVec x_T i) / D := by
        simp only [Matrix.mulVec, dotProduct]
        rw [Finset.sum_div]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        rw [hcoord j]
        ring
      rw [Matrix.mulVec_mulVec, hmul_div]
      have hproj : (UQ * UQ.transpose).mulVec x_T = x_T := by
        dsimp only [x_T]
        rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, hUQ, Matrix.mul_one]
      rw [hproj, hcoord i]
    have hgain : (Matrix.diagonal γ).mulVec (rmsNorm εT x_T) = rmsNormGain εT γ x_T := by
      funext i
      simp [Matrix.mulVec_diagonal, rmsNormGain]
    dsimp only [A_S]
    rw [hrms, Matrix.smul_mulVec]
    have hsmul_pull :
        (A * Matrix.diagonal γ * UQ).mulVec
            (fun i => Real.sqrt ((dS : ℝ) / (dT : ℝ)) *
              (UQ.transpose.mulVec (rmsNorm εT x_T)) i) =
          Real.sqrt ((dS : ℝ) / (dT : ℝ)) •
            ((A * Matrix.diagonal γ * UQ).mulVec (UQ.transpose.mulVec (rmsNorm εT x_T))) := by
      funext r
      simp only [Matrix.mulVec, dotProduct, Pi.smul_apply, smul_eq_mul]
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl (fun c _ => by ring)
    rw [hsmul_pull, smul_smul, hsqrt_prod, one_smul]
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, hrms_T_in_range, hgain]
  rw [hmid]
  dsimp only [B_S]
  rw [Matrix.smul_mulVec, Matrix.smul_mulVec, ← Matrix.mulVec_mulVec]

/-- **Exact SwiGLU Monomial `(Π, D_±)` Gauge Invariance (`swiglu_monomial_gauge_exact`):**
Permuting hidden neurons by any `π : Equiv.Perm (Fin dFF)` and inversely scaling `W_u` rows
and `W_d` columns by any nonzero `c : Fin dFF → ℝ` leaves `swigluOut` identically invariant. -/
theorem swiglu_monomial_gauge_exact {d dFF : ℕ}
    (Wg Wu : Rect dFF d) (Wd : Rect d dFF)
    (π : Equiv.Perm (Fin dFF)) (c : Fin dFF → ℝ) (hc : ∀ i : Fin dFF, c i ≠ 0)
    (x : Fin d → ℝ) :
    let Wg' : Rect dFF d := fun i j => Wg (π i) j
    let Wu' : Rect dFF d := fun i j => c i * Wu (π i) j
    let Wd' : Rect d dFF := fun r i => Wd r (π i) / c i
    swigluOut Wg' Wu' Wd' x = swigluOut Wg Wu Wd x := by
  intro Wg' Wu' Wd'
  funext r
  unfold swigluOut swigluHidden swigluScalar
  simp only [Matrix.mulVec, dotProduct]
  have hterm : ∀ i : Fin dFF,
      Wd' r i * (siluAct (∑ j : Fin d, Wg' i j * x j) * (∑ j : Fin d, Wu' i j * x j)) =
        Wd r (π i) * (siluAct (∑ j : Fin d, Wg (π i) j * x j) * (∑ j : Fin d, Wu (π i) j * x j)) := by
    intro i
    dsimp only [Wg', Wu', Wd']
    have hwu : ∑ j : Fin d, c i * Wu (π i) j * x j = c i * ∑ j : Fin d, Wu (π i) j * x j := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl (fun j _ => by ring)
    rw [hwu]
    have hci : c i ≠ 0 := hc i
    field_simp [hci]
  calc ∑ i : Fin dFF,
        Wd' r i * (siluAct (∑ j : Fin d, Wg' i j * x j) * (∑ j : Fin d, Wu' i j * x j))
      = ∑ i : Fin dFF,
        Wd r (π i) * (siluAct (∑ j : Fin d, Wg (π i) j * x j) * (∑ j : Fin d, Wu (π i) j * x j)) :=
          Finset.sum_congr rfl (fun i _ => hterm i)
    _ = ∑ i : Fin dFF,
        Wd r i * (siluAct (∑ j : Fin d, Wg i j * x j) * (∑ j : Fin d, Wu i j * x j)) :=
          Equiv.sum_comp π (fun i =>
            Wd r i * (siluAct (∑ j : Fin d, Wg i j * x j) * (∑ j : Fin d, Wu i j * x j)))

end ExactGaugesAndRMSNorm

/-! ## §2. Clos-3 Representation, Cross-Ratio Test, Non-Closedness & Sharp Gauge Separation -/

section Clos3GaugeSeparation

/-- Full `(b * a) × (b * a)` dense matrix represented by a three-factor Clos-Monarch layer
`B_3 P_2 B_2 P_1 B_1`: block `(i, j)` equals `B3 i * diag(B2 · i j) * B1 j`. -/
def closDense {a b : ℕ}
    (B1 : Fin b → Rect a a)
    (B2 : Fin a → Rect b b)
    (B3 : Fin b → Rect a a) : Rect (b * a) (b * a) :=
  blockAssemble (fun i j => Matrix.of fun p q => ∑ s : Fin a, B3 i p s * B2 s i j * B1 j s q)

/-- Exact block-matrix formula for `closDense`:
`blockExtract (closDense B1 B2 B3) i j = B3 i * diag(B2 · i j) * B1 j`. -/
theorem blockExtract_closDense {a b : ℕ}
    (B1 : Fin b → Rect a a) (B2 : Fin a → Rect b b) (B3 : Fin b → Rect a a)
    (i j : Fin b) :
    blockExtract (closDense B1 B2 B3) i j =
      B3 i * Matrix.diagonal (fun s => B2 s i j) * B1 j := by
  unfold closDense
  rw [blockExtract_blockAssemble]
  ext p q
  simp only [Matrix.of_apply, Matrix.mul_apply, Matrix.diagonal_apply]
  have hinner : ∀ t : Fin a,
      (∑ s : Fin a, B3 i p s * (if s = t then B2 s i j else 0)) * B1 j t q =
        B3 i p t * B2 t i j * B1 j t q := by
    intro t
    rw [Finset.sum_eq_single t]
    · simp
    · intro s _ hst; simp [hst]
    · intro h; exact absurd (Finset.mem_univ t) h
  exact (Finset.sum_congr rfl (fun t _ => hinner t)).symm

/-- Exact agreement between `closDense` and `Chord.clos3Slice` (`ClosMonarch.lean`). -/
theorem closDense_eq_clos3Slice {a b : ℕ}
    (B1 : Fin b → Rect a a) (B2 : Fin a → Rect b b) (B3 : Fin b → Rect a a)
    (i j : Fin b) (p q : Fin a) :
    blockExtract (closDense B1 B2 B3) i j p q = clos3Slice B1 B2 B3 j p i q := by
  have h := congrFun (congrFun (blockExtract_blockAssemble
    (fun i' j' => Matrix.of fun p' q' => ∑ s : Fin a, B3 i' p' s * B2 s i' j' * B1 j' s q') i j) p) q
  exact h

/-- Every block-diagonal matrix `blockDiagAssemble A` lies in `closDense`. -/
theorem blockDiagAssemble_mem_closDense {a b : ℕ} (A : Fin b → Rect a a) :
    ∃ (B1 : Fin b → Rect a a) (B2 : Fin a → Rect b b) (B3 : Fin b → Rect a a),
      blockDiagAssemble A = closDense B1 B2 B3 := by
  refine ⟨fun _ => 1, fun _ => Matrix.of (fun i j => if i = j then 1 else 0), A, ?_⟩
  rw [← blockAssemble_blockExtract (blockDiagAssemble A), ← blockAssemble_blockExtract (closDense _ _ _)]
  congr 1
  funext i j
  rw [blockExtract_closDense]
  unfold blockDiagAssemble
  rw [blockExtract_blockAssemble]
  ext p q
  by_cases hij : i = j
  · subst hij
    simp only [↓reduceIte, Matrix.mul_one, Matrix.of_apply]
    have hdiag : Matrix.diagonal (fun _ : Fin a => (1 : ℝ)) = (1 : Rect a a) := by
      ext r c; simp [Matrix.diagonal_apply, Matrix.one_apply]
    rw [hdiag, Matrix.mul_one]
  · simp only [hij, ↓reduceIte, Matrix.mul_one, Matrix.of_apply]
    have hdiag : Matrix.diagonal (fun _ : Fin a => (0 : ℝ)) = (0 : Rect a a) := by
      ext r c; simp [Matrix.diagonal_apply]
    rw [hdiag, Matrix.mul_zero]

/-- Every diagonal matrix `Matrix.diagonal d` lies in `closDense`. -/
theorem diagonal_mem_closDense {a b : ℕ} (d : Fin (b * a) → ℝ) :
    ∃ (B1 : Fin b → Rect a a) (B2 : Fin a → Rect b b) (B3 : Fin b → Rect a a),
      Matrix.diagonal d = closDense B1 B2 B3 := by
  refine ⟨fun _ => 1,
          fun s => Matrix.of (fun i j => if i = j then d (finProdFinEquiv (i, s)) else 0),
          fun _ => 1, ?_⟩
  rw [← blockAssemble_blockExtract (Matrix.diagonal d), ← blockAssemble_blockExtract (closDense _ _ _)]
  congr 1
  funext i j
  rw [blockExtract_closDense, Matrix.one_mul, Matrix.mul_one]
  ext p q
  unfold blockExtract
  simp only [Matrix.diagonal_apply, Matrix.of_apply]
  by_cases hij : i = j
  · subst hij
    by_cases hpq : p = q
    · subst hpq; simp
    · have hne : finProdFinEquiv (i, p) ≠ finProdFinEquiv (i, q) := by
        intro h; exact hpq (congrArg Prod.snd (finProdFinEquiv.injective h))
      simp [hpq, hne]
  · have hne : finProdFinEquiv (i, p) ≠ finProdFinEquiv (j, q) := by
      intro h; exact hij (congrArg Prod.fst (finProdFinEquiv.injective h))
    simp [hij, hne]

/-- Auxiliary helper: if a three-matrix product `A * D * B` has a right inverse `M`, then `A`, `D`,
and `B` all have two-sided inverses in `Rect a a`. -/
private theorem triple_mul_inv_factors {a : ℕ} {A D B M : Rect a a}
    (h : A * D * B * M = 1) :
    (∃ A_inv, A * A_inv = 1 ∧ A_inv * A = 1) ∧
    (∃ D_inv, D * D_inv = 1 ∧ D_inv * D = 1) ∧
    (∃ B_inv, B * B_inv = 1 ∧ B_inv * B = 1) := by
  have hA_r : A * (D * B * M) = 1 := by simpa [Matrix.mul_assoc] using h
  have hA_l : (D * B * M) * A = 1 := mul_eq_one_comm.mp hA_r
  have hD_r : D * (B * M * A) = 1 := by simpa [Matrix.mul_assoc] using hA_l
  have hD_l : (B * M * A) * D = 1 := mul_eq_one_comm.mp hD_r
  have hB_r : B * (M * A * D) = 1 := by simpa [Matrix.mul_assoc] using hD_l
  have hB_l : (M * A * D) * B = 1 := mul_eq_one_comm.mp hB_r
  exact ⟨⟨D * B * M, hA_r, hA_l⟩, ⟨B * M * A, hD_r, hD_l⟩, ⟨M * A * D, hB_r, hB_l⟩⟩

/-- Auxiliary helper: if `Matrix.diagonal d` has a right inverse, every diagonal entry is nonzero. -/
private theorem diagonal_entries_ne_zero_of_inv {a : ℕ} {d : Fin a → ℝ} {M : Rect a a}
    (h : Matrix.diagonal d * M = 1) (s : Fin a) : d s ≠ 0 := by
  intro h0
  have hss := congrFun (congrFun h s) s
  simp only [Matrix.mul_apply, Matrix.diagonal_apply, Matrix.one_apply_eq] at hss
  rw [Finset.sum_eq_single s] at hss
  · simp [h0] at hss
  · intro t _ hts; simp [hts.symm]
  · intro hm; exact absurd (Finset.mem_univ s) hm

/-- **Exact Nonsingular Clos-3 Cross-Ratio Simultaneous Diagonalizability Theorem
(`clos3_nonsingular_crossRatio_iff`):**
Let `W : Rect (b * a) (b * a)` have invertible pivot blocks `W_{i,0}` (`∀ i : Fin b`) and
`W_{0,j}` (`∀ j : Fin b`) with inverses `Wi0_inv`, `W0j_inv`. Define the normalized cross-ratio
operators `K i j = W_{i,0}⁻¹ · W_{i,j} · W_{0,j}⁻¹ · W_{0,0}`. Then `W` admits an exact
three-factor Clos-Monarch representation `W = closDense B1 B2 B3` if and only if `{K i j}` are
simultaneously real-diagonalizable by a single invertible `S : Rect a a`. -/
theorem clos3_nonsingular_crossRatio_iff {a b : ℕ} (hb : 0 < b)
    (W : Rect (b * a) (b * a))
    (Wi0_inv W0j_inv : Fin b → Rect a a)
    (hWi0 : ∀ i : Fin b, blockExtract W i ⟨0, hb⟩ * Wi0_inv i = 1)
    (hW0j : ∀ j : Fin b, blockExtract W ⟨0, hb⟩ j * W0j_inv j = 1) :
    let i0 : Fin b := ⟨0, hb⟩
    let K : Fin b → Fin b → Rect a a :=
      fun i j => Wi0_inv i * blockExtract W i j * (W0j_inv j * blockExtract W i0 i0)
    (∃ (S S_inv : Rect a a) (D : Fin b → Fin b → Fin a → ℝ),
      S * S_inv = 1 ∧ ∀ i j : Fin b, K i j = S_inv * Matrix.diagonal (D i j) * S) ↔
    (∃ (B1 : Fin b → Rect a a) (B2 : Fin a → Rect b b) (B3 : Fin b → Rect a a),
      W = closDense B1 B2 B3) := by
  intro i0 K
  have hWi0_l : ∀ i : Fin b, Wi0_inv i * blockExtract W i i0 = 1 :=
    fun i => mul_eq_one_comm.mp (hWi0 i)
  have hW0j_l : ∀ j : Fin b, W0j_inv j * blockExtract W i0 j = 1 :=
    fun j => mul_eq_one_comm.mp (hW0j j)
  constructor
  · rintro ⟨S, S_inv, D, hSS, hK⟩
    refine ⟨fun j => S * (W0j_inv i0 * blockExtract W i0 j),
            fun s => Matrix.of (fun i j => D i j s),
            fun i => blockExtract W i i0 * S_inv, ?_⟩
    refine (blockAssemble_blockExtract W).symm.trans ?_
    rw [← blockAssemble_blockExtract (closDense _ _ _)]
    congr 1
    funext i j
    rw [blockExtract_closDense]
    have hKj := hK i j
    dsimp only [K] at hKj
    calc blockExtract W i j
        = (blockExtract W i i0 * Wi0_inv i) * blockExtract W i j *
            ((W0j_inv j * blockExtract W i0 i0) * (W0j_inv i0 * blockExtract W i0 j)) := by
              rw [hWi0 i, Matrix.one_mul]
              have hmid : (W0j_inv j * blockExtract W i0 i0) * (W0j_inv i0 * blockExtract W i0 j) = 1 := by
                calc (W0j_inv j * blockExtract W i0 i0) * (W0j_inv i0 * blockExtract W i0 j)
                    = W0j_inv j * (blockExtract W i0 i0 * W0j_inv i0) * blockExtract W i0 j := by
                        simp only [Matrix.mul_assoc]
                  _ = W0j_inv j * blockExtract W i0 j := by rw [hW0j i0, Matrix.mul_one]
                  _ = 1 := hW0j_l j
              rw [hmid, Matrix.mul_one]
      _ = blockExtract W i i0 *
            (Wi0_inv i * blockExtract W i j * (W0j_inv j * blockExtract W i0 i0)) *
            (W0j_inv i0 * blockExtract W i0 j) := by
              simp only [Matrix.mul_assoc]
      _ = blockExtract W i i0 * (S_inv * Matrix.diagonal (D i j) * S) *
            (W0j_inv i0 * blockExtract W i0 j) := by rw [hKj]
      _ = blockExtract W i i0 * S_inv * Matrix.diagonal (fun s => (Matrix.of fun i j => D i j s) i j) *
            (S * (W0j_inv i0 * blockExtract W i0 j)) := by simp only [Matrix.mul_assoc, Matrix.of_apply]
  · rintro ⟨B1, B2, B3, hW⟩
    -- Extract inverses of `B3 i`, `diag(B2 · i i0)`, `B1 i0` from `W_{i, i0}`
    have hfac_i0 : ∀ i : Fin b,
        (∃ L_inv, B3 i * L_inv = 1 ∧ L_inv * B3 i = 1) ∧
        (∀ s : Fin a, B2 s i i0 ≠ 0) ∧
        (∃ R0_inv, B1 i0 * R0_inv = 1 ∧ R0_inv * B1 i0 = 1) := by
      intro i
      have hblk : B3 i * Matrix.diagonal (fun s => B2 s i i0) * B1 i0 * Wi0_inv i = 1 := by
        rw [← blockExtract_closDense, ← hW]; exact hWi0 i
      obtain ⟨hL, ⟨Dinv, hDr, _⟩, hR⟩ := triple_mul_inv_factors hblk
      exact ⟨hL, diagonal_entries_ne_zero_of_inv hDr, hR⟩
    have hfac_0j : ∀ j : Fin b,
        (∀ s : Fin a, B2 s i0 j ≠ 0) ∧
        (∃ R_inv, B1 j * R_inv = 1 ∧ R_inv * B1 j = 1) := by
      intro j
      have hblk : B3 i0 * Matrix.diagonal (fun s => B2 s i0 j) * B1 j * W0j_inv j = 1 := by
        rw [← blockExtract_closDense, ← hW]; exact hW0j j
      obtain ⟨_, ⟨Dinv, hDr, _⟩, hR⟩ := triple_mul_inv_factors hblk
      exact ⟨diagonal_entries_ne_zero_of_inv hDr, hR⟩
    obtain ⟨R0_inv, hR0_r, hR0_l⟩ := (hfac_i0 i0).2.2
    refine ⟨B1 i0, R0_inv,
      fun i j s => (B2 s i i0)⁻¹ * B2 s i j * (B2 s i0 j)⁻¹ * B2 s i0 i0, hR0_r, ?_⟩
    intro i j
    obtain ⟨Li_inv, hLi_r, hLi_l⟩ := (hfac_i0 i).1
    obtain ⟨L0_inv, hL0_r, hL0_l⟩ := (hfac_i0 i0).1
    obtain ⟨Rj_inv, hRj_r, hRj_l⟩ := (hfac_0j j).2
    have hDi0_inv : Matrix.diagonal (fun s => (B2 s i i0)⁻¹) *
        Matrix.diagonal (fun s => B2 s i i0) = 1 := by
      ext p q
      simp only [Matrix.diagonal_mul_diagonal, Matrix.diagonal_apply, Matrix.one_apply]
      split_ifs with hpq
      · subst hpq; exact inv_mul_cancel₀ ((hfac_i0 i).2.1 p)
      · rfl
    have hD0j_inv : Matrix.diagonal (fun s => (B2 s i0 j)⁻¹) *
        Matrix.diagonal (fun s => B2 s i0 j) = 1 := by
      ext p q
      simp only [Matrix.diagonal_mul_diagonal, Matrix.diagonal_apply, Matrix.one_apply]
      split_ifs with hpq
      · subst hpq; exact inv_mul_cancel₀ ((hfac_0j j).1 p)
      · rfl
    -- Compute `Wi0_inv i = R0_inv * diag((B2 · i i0)⁻¹) * Li_inv`
    have hWi0_eq : Wi0_inv i =
        R0_inv * Matrix.diagonal (fun s => (B2 s i i0)⁻¹) * Li_inv := by
      have hmul : (R0_inv * Matrix.diagonal (fun s => (B2 s i i0)⁻¹) * Li_inv) *
          blockExtract W i i0 = 1 := by
        rw [hW, blockExtract_closDense]
        calc R0_inv * Matrix.diagonal (fun s => (B2 s i i0)⁻¹) * Li_inv *
              (B3 i * Matrix.diagonal (fun s => B2 s i i0) * B1 i0)
            = R0_inv * Matrix.diagonal (fun s => (B2 s i i0)⁻¹) * (Li_inv * B3 i) *
              Matrix.diagonal (fun s => B2 s i i0) * B1 i0 := by simp only [Matrix.mul_assoc]
          _ = R0_inv * (Matrix.diagonal (fun s => (B2 s i i0)⁻¹) *
              Matrix.diagonal (fun s => B2 s i i0)) * B1 i0 := by
                rw [hLi_l, Matrix.mul_one]; simp only [Matrix.mul_assoc]
          _ = R0_inv * B1 i0 := by rw [hDi0_inv, Matrix.mul_one]
          _ = 1 := hR0_l
      calc Wi0_inv i = 1 * Wi0_inv i := (Matrix.one_mul _).symm
        _ = (R0_inv * Matrix.diagonal (fun s => (B2 s i i0)⁻¹) * Li_inv) *
              (blockExtract W i i0 * Wi0_inv i) := by rw [← hmul]; simp only [Matrix.mul_assoc]
        _ = R0_inv * Matrix.diagonal (fun s => (B2 s i i0)⁻¹) * Li_inv := by
              rw [hWi0 i, Matrix.mul_one]
    -- Compute `W0j_inv j = Rj_inv * diag((B2 · i0 j)⁻¹) * L0_inv`
    have hW0j_eq : W0j_inv j =
        Rj_inv * Matrix.diagonal (fun s => (B2 s i0 j)⁻¹) * L0_inv := by
      have hmul : (Rj_inv * Matrix.diagonal (fun s => (B2 s i0 j)⁻¹) * L0_inv) *
          blockExtract W i0 j = 1 := by
        rw [hW, blockExtract_closDense]
        calc Rj_inv * Matrix.diagonal (fun s => (B2 s i0 j)⁻¹) * L0_inv *
              (B3 i0 * Matrix.diagonal (fun s => B2 s i0 j) * B1 j)
            = Rj_inv * Matrix.diagonal (fun s => (B2 s i0 j)⁻¹) * (L0_inv * B3 i0) *
              Matrix.diagonal (fun s => B2 s i0 j) * B1 j := by simp only [Matrix.mul_assoc]
          _ = Rj_inv * (Matrix.diagonal (fun s => (B2 s i0 j)⁻¹) *
              Matrix.diagonal (fun s => B2 s i0 j)) * B1 j := by
                rw [hL0_l, Matrix.mul_one]; simp only [Matrix.mul_assoc]
          _ = Rj_inv * B1 j := by rw [hD0j_inv, Matrix.mul_one]
          _ = 1 := hRj_l
      calc W0j_inv j = 1 * W0j_inv j := (Matrix.one_mul _).symm
        _ = (Rj_inv * Matrix.diagonal (fun s => (B2 s i0 j)⁻¹) * L0_inv) *
              (blockExtract W i0 j * W0j_inv j) := by rw [← hmul]; simp only [Matrix.mul_assoc]
        _ = Rj_inv * Matrix.diagonal (fun s => (B2 s i0 j)⁻¹) * L0_inv := by
              rw [hW0j j, Matrix.mul_one]
    dsimp only [K]
    rw [hWi0_eq, hW0j_eq, hW, blockExtract_closDense, blockExtract_closDense]
    calc R0_inv * Matrix.diagonal (fun s => (B2 s i i0)⁻¹) * Li_inv *
          (B3 i * Matrix.diagonal (fun s => B2 s i j) * B1 j) *
          (Rj_inv * Matrix.diagonal (fun s => (B2 s i0 j)⁻¹) * L0_inv *
            (B3 i0 * Matrix.diagonal (fun s => B2 s i0 i0) * B1 i0))
        = R0_inv * Matrix.diagonal (fun s => (B2 s i i0)⁻¹) * (Li_inv * B3 i) *
          Matrix.diagonal (fun s => B2 s i j) * (B1 j * Rj_inv) *
          Matrix.diagonal (fun s => (B2 s i0 j)⁻¹) * (L0_inv * B3 i0) *
          Matrix.diagonal (fun s => B2 s i0 i0) * B1 i0 := by simp only [Matrix.mul_assoc]
      _ = R0_inv *
          (Matrix.diagonal (fun s => (B2 s i i0)⁻¹) *
           Matrix.diagonal (fun s => B2 s i j) *
           Matrix.diagonal (fun s => (B2 s i0 j)⁻¹) *
           Matrix.diagonal (fun s => B2 s i0 i0)) * B1 i0 := by
            rw [hLi_l, hRj_r, hL0_l]
            simp only [Matrix.mul_one, Matrix.mul_assoc]
      _ = R0_inv *
          Matrix.diagonal (fun s => (B2 s i i0)⁻¹ * B2 s i j * (B2 s i0 j)⁻¹ * B2 s i0 i0) *
          B1 i0 := by
            simp only [Matrix.diagonal_mul_diagonal]

/-- Explicit `2 × 2` Jordan perturbation `J_ε = !![1, 1; 0, 1 + ε]`. -/
def jordanBlock2 (ε : ℝ) : Rect 2 2 :=
  !![(1 : ℝ), 1; 0, 1 + ε]

/-- Block matrix `[[I, I], [I, J_ε]]` in `Rect (2 * 2) (2 * 2)` witnessing non-closedness of
unconstrained three-factor Clos-Monarch matrices. -/
def closJordanTarget (ε : ℝ) : Rect (2 * 2) (2 * 2) :=
  blockAssemble (fun i j => if i = 1 ∧ j = 1 then jordanBlock2 ε else 1)

/-- **Non-Closedness of Unconstrained `C_{2,2}` (`clos3_unbounded_nonclosed_jordan`):**
1. For every `ε ≠ 0`, `closJordanTarget ε` has an exact `closDense` representation.
2. `opNormRect (closJordanTarget ε - closJordanTarget 0) ≤ |ε|`, so `closJordanTarget 0` lies in
   the closure of unconstrained `C_{2,2}` (infimal error `= 0`).
3. `closJordanTarget 0` does NOT have ANY `closDense` representation (defective Jordan block),
   showing unconstrained Clos-3 approximation need not attain its infimum; closed, bounded factor
   domains `C_{a,b}(K)` provide a sufficient compactness condition for minimizer existence. -/
theorem clos3_unbounded_nonclosed_jordan :
    (∀ ε : ℝ, ε ≠ 0 → ∃ B1 B2 B3, closJordanTarget ε = closDense B1 B2 B3) ∧
    (∀ ε : ℝ, opNormRect (closJordanTarget ε - closJordanTarget 0) ≤ |ε|) ∧
    (¬ ∃ B1 B2 B3, closJordanTarget 0 = closDense B1 B2 B3) := by
  refine ⟨?_, ?_, ?_⟩
  · intro ε hε
    let S : Rect 2 2 := !![1, 1; 0, ε]
    let S_inv : Rect 2 2 := !![1, -1 / ε; 0, 1 / ε]
    refine ⟨fun _ => S_inv,
            fun s => Matrix.of (fun i j => if i = 1 ∧ j = 1 ∧ s = 1 then 1 + ε else 1),
            fun _ => S, ?_⟩
    rw [← blockAssemble_blockExtract (closJordanTarget ε),
        ← blockAssemble_blockExtract (closDense _ _ _)]
    congr 1
    funext i j
    rw [blockExtract_closDense]
    unfold closJordanTarget
    rw [blockExtract_blockAssemble]
    ext p q
    fin_cases i <;> fin_cases j <;> fin_cases p <;> fin_cases q <;>
      simp [S, S_inv, jordanBlock2, Matrix.mul_apply, Matrix.vecMul, dotProduct, Fin.sum_univ_two] <;>
      field_simp [hε] <;> ring
  · intro ε
    rw [opNormRect_le_iff (abs_nonneg ε)]
    intro x
    have hdiff : ∀ r c : Fin (2 * 2),
        (closJordanTarget ε - closJordanTarget 0) r c =
          if r = (3 : Fin 4) ∧ c = (3 : Fin 4) then ε else 0 := by
      intro r c
      fin_cases r <;> fin_cases c <;>
        simp [closJordanTarget, blockAssemble, jordanBlock2, finProdFinEquiv,
          Fin.divNat, Fin.modNat]
    have hsq : ‖(closJordanTarget ε - closJordanTarget 0).toEuclideanLin x‖ ^ 2 ≤
        (|ε| * ‖x‖) ^ 2 := by
      rw [vec_norm_sq_eq_normSq, mul_pow, sq_abs, vec_norm_sq_eq_normSq]
      have hlhs : normSq ((closJordanTarget ε - closJordanTarget 0).toEuclideanLin x).ofLp =
          (ε * x.ofLp 3) ^ 2 := by
        unfold normSq
        rw [Fin.sum_univ_four]
        have h0 : ((closJordanTarget ε - closJordanTarget 0).toEuclideanLin x).ofLp 0 = 0 := by
          rw [toEuclideanLin_ofLp]; simp [Matrix.mulVec, dotProduct, hdiff]
        have h1 : ((closJordanTarget ε - closJordanTarget 0).toEuclideanLin x).ofLp 1 = 0 := by
          rw [toEuclideanLin_ofLp]; simp [Matrix.mulVec, dotProduct, hdiff]
        have h2 : ((closJordanTarget ε - closJordanTarget 0).toEuclideanLin x).ofLp 2 = 0 := by
          rw [toEuclideanLin_ofLp]; simp [Matrix.mulVec, dotProduct, hdiff]
        have h3 : ((closJordanTarget ε - closJordanTarget 0).toEuclideanLin x).ofLp 3 = ε * x.ofLp 3 := by
          rw [toEuclideanLin_ofLp]; simp [Matrix.mulVec, dotProduct, hdiff]
        rw [h0, h1, h2, h3]; ring
      rw [hlhs]
      have hx3 : (x.ofLp 3) ^ 2 ≤ normSq x.ofLp := by
        unfold normSq
        rw [Fin.sum_univ_four]
        nlinarith [sq_nonneg (x.ofLp 0), sq_nonneg (x.ofLp 1), sq_nonneg (x.ofLp 2)]
      nlinarith [sq_nonneg ε]
    nlinarith [norm_nonneg ((closJordanTarget ε - closJordanTarget 0).toEuclideanLin x),
               mul_nonneg (abs_nonneg ε) (norm_nonneg x)]
  · intro hex
    have hWi0 : ∀ i : Fin 2, blockExtract (closJordanTarget 0) i 0 * (1 : Rect 2 2) = 1 := by
      intro i
      fin_cases i <;>
        simp [closJordanTarget, blockExtract_blockAssemble]
    have hW0j : ∀ j : Fin 2, blockExtract (closJordanTarget 0) 0 j * (1 : Rect 2 2) = 1 := by
      intro j
      fin_cases j <;>
        simp [closJordanTarget, blockExtract_blockAssemble]
    have hiff := (clos3_nonsingular_crossRatio_iff (by decide : 0 < 2)
      (closJordanTarget 0) (fun _ => 1) (fun _ => 1) hWi0 hW0j).mpr hex
    obtain ⟨S, S_inv, D, hSS, hK⟩ := hiff
    have hJ : jordanBlock2 0 = S_inv * Matrix.diagonal (D 1 1) * S := by
      have h11 := hK 1 1
      have h00 : blockExtract (closJordanTarget 0) 0 0 = 1 := by
        simp [closJordanTarget, blockExtract_blockAssemble]
      have h11_blk : blockExtract (closJordanTarget 0) 1 1 = jordanBlock2 0 := by
        simp [closJordanTarget, blockExtract_blockAssemble]
      simpa [h00, h11_blk] using h11
    have hSJ : S * jordanBlock2 0 = Matrix.diagonal (D 1 1) * S := by
      rw [hJ, ← Matrix.mul_assoc, ← Matrix.mul_assoc, hSS, Matrix.one_mul]
    have hcol0 : ∀ r : Fin 2, S r 0 = 0 := by
      intro r
      fin_cases r
      · have he0 := congrFun (congrFun hSJ 0) 0
        have he1 := congrFun (congrFun hSJ 0) 1
        simp only [Matrix.mul_apply, Matrix.diagonal_apply, Fin.sum_univ_two, jordanBlock2,
          Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one, ↓reduceIte,
          Fin.zero_eq_one_iff, Nat.succ_ne_self, zero_mul, add_zero, mul_one, mul_zero] at he0 he1
        by_cases hr : S 0 0 = 0
        · exact hr
        · exfalso
          have hDr : D 1 1 0 = 1 := by
            have : S 0 0 * (D 1 1 0 - 1) = 0 := by linarith
            rcases mul_eq_zero.mp this with h | h
            · exact absurd h hr
            · linarith
          rw [hDr, one_mul] at he1
          exact hr (by linarith)
      · have he0 := congrFun (congrFun hSJ 1) 0
        have he1 := congrFun (congrFun hSJ 1) 1
        simp only [Matrix.mul_apply, Matrix.diagonal_apply, Fin.sum_univ_two, jordanBlock2,
          Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one, ↓reduceIte,
          Fin.one_eq_zero_iff, Nat.succ_ne_self, zero_mul, zero_add, mul_one, mul_zero] at he0 he1
        by_cases hr : S 1 0 = 0
        · exact hr
        · exfalso
          have hDr : D 1 1 1 = 1 := by
            have : S 1 0 * (D 1 1 1 - 1) = 0 := by linarith
            rcases mul_eq_zero.mp this with h | h
            · exact absurd h hr
            · linarith
          rw [hDr, one_mul] at he1
          exact hr (by linarith)
    have hSS_l : S_inv * S = 1 := mul_eq_one_comm.mp hSS
    have hinv_col0 := congrFun (congrFun hSS_l 0) 0
    simp only [Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply_eq, hcol0] at hinv_col0
    norm_num at hinv_col0

/-- Pauli `Z` `2 × 2` block `!![1, 0; 0, -1]`. -/
def pauliZ2 : Rect 2 2 := !![(1 : ℝ), 0; 0, -1]

/-- Pauli `X` `2 × 2` block `!![0, 1; 1, 0]`. -/
def pauliX2 : Rect 2 2 := !![(0 : ℝ), 1; 1, 0]

/-- Explicit `4 × 4` symmetric Clos-3 separation target `W = [[Z, I], [I, X]]`. -/
def closSepTarget : Rect (2 * 2) (2 * 2) :=
  blockAssemble (fun i j =>
    match i.val, j.val with
    | 0, 0 => pauliZ2
    | 0, 1 => 1
    | 1, 0 => 1
    | _, _ => pauliX2)

/-- Elementary `2D` unit-vector kernel witness: for any `(a, b) ∈ ℝ²`, there exists a unit vector
`x : Fin 2 → ℝ` (`x 0 ^ 2 + x 1 ^ 2 = 1`) satisfying `a * x 0 + b * x 1 = 0`. -/
private theorem exists_unit_orth_2d (a b : ℝ) :
    ∃ x : Fin 2 → ℝ, x 0 ^ 2 + x 1 ^ 2 = 1 ∧ a * x 0 + b * x 1 = 0 := by
  by_cases h0 : a ^ 2 + b ^ 2 = 0
  · have ha : a = 0 := by nlinarith [sq_nonneg a, sq_nonneg b]
    have hb : b = 0 := by nlinarith [sq_nonneg a, sq_nonneg b]
    refine ⟨![1, 0], by norm_num, by simp [ha, hb]⟩
  · have hpos : 0 < a ^ 2 + b ^ 2 := lt_of_le_of_ne (by positivity) (Ne.symm h0)
    set r : ℝ := Real.sqrt (a ^ 2 + b ^ 2)
    have hr_pos : 0 < r := Real.sqrt_pos.mpr hpos
    have hr_sq : r ^ 2 = a ^ 2 + b ^ 2 := Real.sq_sqrt (le_of_lt hpos)
    refine ⟨![b / r, -a / r], ?_, ?_⟩
    · simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
      have hr_ne : r ≠ 0 := ne_of_gt hr_pos
      field_simp [hr_ne]
      linarith
    · simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
      ring

/-- Elementary `2D` rank-one distance lower bound: for unit vectors `a, b : Fin 2 → ℝ` and
arbitrary `α, β : ℝ`, `u : Fin 2 → ℝ`, there exists a unit pair `(s1, s2)` (`s1² + s2² = 1`)
such that `‖s1 • a + s2 • b - (s1 * α + s2 * β) • u‖² ≥ 1 - |⟨a, b⟩|`. -/
private theorem rank1_unit_pair_lower_2d (a b u : Fin 2 → ℝ) (α β : ℝ)
    (ha : a 0 ^ 2 + a 1 ^ 2 = 1) (hb : b 0 ^ 2 + b 1 ^ 2 = 1) :
    ∃ s : Fin 2 → ℝ, s 0 ^ 2 + s 1 ^ 2 = 1 ∧
      1 - |a 0 * b 0 + a 1 * b 1| ≤
        (s 0 * a 0 + s 1 * b 0 - (s 0 * α + s 1 * β) * u 0) ^ 2 +
        (s 0 * a 1 + s 1 * b 1 - (s 0 * α + s 1 * β) * u 1) ^ 2 := by
  obtain ⟨s, hs_norm, hs_orth⟩ := exists_unit_orth_2d α β
  refine ⟨s, hs_norm, ?_⟩
  have hzero : s 0 * α + s 1 * β = 0 := by linarith
  rw [hzero]
  have hexp :
      (s 0 * a 0 + s 1 * b 0 - 0 * u 0) ^ 2 + (s 0 * a 1 + s 1 * b 1 - 0 * u 1) ^ 2 =
        s 0 ^ 2 * (a 0 ^ 2 + a 1 ^ 2) + s 1 ^ 2 * (b 0 ^ 2 + b 1 ^ 2) +
          2 * s 0 * s 1 * (a 0 * b 0 + a 1 * b 1) := by ring
  rw [hexp, ha, hb]
  have hamgm : |2 * s 0 * s 1| ≤ 1 := by
    rw [abs_le]
    constructor <;> nlinarith [sq_nonneg (s 0 + s 1), sq_nonneg (s 0 - s 1)]
  have hprod : -(1 * |a 0 * b 0 + a 1 * b 1|) ≤ 2 * s 0 * s 1 * (a 0 * b 0 + a 1 * b 1) := by
    have h1 := neg_abs_le (2 * s 0 * s 1 * (a 0 * b 0 + a 1 * b 1))
    rw [abs_mul] at h1
    nlinarith [abs_nonneg (a 0 * b 0 + a 1 * b 1)]
  linarith

/-- Explicit `4 × 4` flattening of `blockAssemble` on `2 × 2` blocks of size `2 × 2`. -/
private theorem blockAssemble22_eq (T : Fin 2 → Fin 2 → Rect 2 2) :
    (blockAssemble T : Rect 4 4) =
      !![T 0 0 0 0, T 0 0 0 1, T 0 1 0 0, T 0 1 0 1;
         T 0 0 1 0, T 0 0 1 1, T 0 1 1 0, T 0 1 1 1;
         T 1 0 0 0, T 1 0 0 1, T 1 1 0 0, T 1 1 0 1;
         T 1 0 1 0, T 1 0 1 1, T 1 1 1 0, T 1 1 1 1] := by
  ext r c
  fin_cases r <;> fin_cases c <;> rfl

/-- Explicit entry formula for `closSepTarget` as a `Rect 4 4`. -/
private theorem closSepTarget_eq_mat :
    (closSepTarget : Rect 4 4) =
      !![(1 : ℝ), 0, 1, 0;
         0, -1, 0, 1;
         1, 0, 0, 1;
         0, 1, 1, 0] := by
  change (blockAssemble (P := 2) (Q := 2) (B := 2) _ : Rect 4 4) = _
  rw [blockAssemble22_eq]
  ext r c
  fin_cases r <;> fin_cases c <;> simp [pauliZ2, pauliX2]

/-- Part 1 of `clos3_cross_block_separation_sharp`: universal spectral lower bound
`1 - 1 / √2 ≤ opNormRect (closSepTarget - closDense B1 B2 B3) ^ 2`. -/
private theorem clos3_sep_lower (B1 B2 B3 : Fin 2 → Rect 2 2) :
    1 - 1 / Real.sqrt 2 ≤ opNormRect (closSepTarget - closDense B1 B2 B3) ^ 2 := by
  have hr2_pos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hr2_sq : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  set α : ℝ := 1 / Real.sqrt 2
  have hα_pos : 0 < α := div_pos one_pos hr2_pos
  have hα_sq : α ^ 2 = 1 / 2 := by dsimp only [α]; rw [div_pow, one_pow, hr2_sq]
  set C : Rect 4 4 := closDense B1 B2 B3
  set E : Rect 4 4 := (closSepTarget : Rect 4 4) - C
  have hC_eq : C =
      !![∑ s : Fin 2, B3 0 0 s * B2 s 0 0 * B1 0 s 0,
         ∑ s : Fin 2, B3 0 0 s * B2 s 0 0 * B1 0 s 1,
         ∑ s : Fin 2, B3 0 0 s * B2 s 0 1 * B1 1 s 0,
         ∑ s : Fin 2, B3 0 0 s * B2 s 0 1 * B1 1 s 1;
         ∑ s : Fin 2, B3 0 1 s * B2 s 0 0 * B1 0 s 0,
         ∑ s : Fin 2, B3 0 1 s * B2 s 0 0 * B1 0 s 1,
         ∑ s : Fin 2, B3 0 1 s * B2 s 0 1 * B1 1 s 0,
         ∑ s : Fin 2, B3 0 1 s * B2 s 0 1 * B1 1 s 1;
         ∑ s : Fin 2, B3 1 0 s * B2 s 1 0 * B1 0 s 0,
         ∑ s : Fin 2, B3 1 0 s * B2 s 1 0 * B1 0 s 1,
         ∑ s : Fin 2, B3 1 0 s * B2 s 1 1 * B1 1 s 0,
         ∑ s : Fin 2, B3 1 0 s * B2 s 1 1 * B1 1 s 1;
         ∑ s : Fin 2, B3 1 1 s * B2 s 1 0 * B1 0 s 0,
         ∑ s : Fin 2, B3 1 1 s * B2 s 1 0 * B1 0 s 1,
         ∑ s : Fin 2, B3 1 1 s * B2 s 1 1 * B1 1 s 0,
         ∑ s : Fin 2, B3 1 1 s * B2 s 1 1 * B1 1 s 1] := by
    change (blockAssemble (P := 2) (Q := 2) (B := 2) _ : Rect 4 4) = _
    rw [blockAssemble22_eq]
    rfl
  obtain ⟨x, hx_norm, hx_orth⟩ := exists_unit_orth_2d (B1 0 1 0) (B1 0 1 1)
  obtain ⟨y, hy_norm, hy_orth⟩ := exists_unit_orth_2d (B1 1 1 0) (B1 1 1 1)
  have htest : ∀ sv : Fin 2 → ℝ, sv 0 ^ 2 + sv 1 ^ 2 = 1 →
      normSq (E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1]) ≤
        opNormRect E ^ 2 := by
    intro sv hsv
    let vfn : Fin 4 → ℝ := ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1]
    let v : Vec 4 := (EuclideanSpace.equiv (Fin 4) ℝ).symm vfn
    have hv_sq : ‖v‖ ^ 2 = 1 := by
      rw [vec_norm_sq_eq_normSq]
      change normSq vfn = 1
      unfold normSq
      rw [Fin.sum_univ_four]
      dsimp only [vfn]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.cons_val_three]
      calc (sv 0 * x 0) ^ 2 + (sv 0 * x 1) ^ 2 + (sv 1 * y 0) ^ 2 + (sv 1 * y 1) ^ 2
          = sv 0 ^ 2 * (x 0 ^ 2 + x 1 ^ 2) + sv 1 ^ 2 * (y 0 ^ 2 + y 1 ^ 2) := by ring
        _ = 1 := by rw [hx_norm, hy_norm]; linarith
    have hle := opNormRect_mulVec_le E v
    have hsq : ‖E.toEuclideanLin v‖ ^ 2 ≤ (opNormRect E * ‖v‖) ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) hle 2
    rw [mul_pow, hv_sq, mul_one, vec_norm_sq_eq_normSq] at hsq
    have hcoord : (E.toEuclideanLin v).ofLp = E.mulVec vfn := by
      funext r; exact toEuclideanLin_ofLp E v r
    rwa [hcoord] at hsq
  set rx0 : ℝ := B1 0 0 0 * x 0 + B1 0 0 1 * x 1
  set ry1 : ℝ := B1 1 0 0 * y 0 + B1 1 0 1 * y 1
  have hE_blk0 : ∀ sv : Fin 2 → ℝ,
      E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1] 0 =
        sv 0 * x 0 + sv 1 * y 0 - (sv 0 * (B2 0 0 0 * rx0) + sv 1 * (B2 0 0 1 * ry1)) * B3 0 0 0 ∧
      E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1] 1 =
        sv 0 * (-x 1) + sv 1 * y 1 - (sv 0 * (B2 0 0 0 * rx0) + sv 1 * (B2 0 0 1 * ry1)) * B3 0 1 0 := by
    intro sv
    constructor
    · simp [E, Matrix.mulVec, dotProduct, Fin.sum_univ_four, closSepTarget_eq_mat, hC_eq, rx0, ry1,
        Fin.sum_univ_two]
      linear_combination
        -(sv 0 * B3 0 0 1 * B2 1 0 0) * hx_orth - (sv 1 * B3 0 0 1 * B2 1 0 1) * hy_orth
    · simp [E, Matrix.mulVec, dotProduct, Fin.sum_univ_four, closSepTarget_eq_mat, hC_eq, rx0, ry1,
        Fin.sum_univ_two]
      linear_combination
        -(sv 0 * B3 0 1 1 * B2 1 0 0) * hx_orth - (sv 1 * B3 0 1 1 * B2 1 0 1) * hy_orth
  have hE_blk1 : ∀ sv : Fin 2 → ℝ,
      E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1] 2 =
        sv 0 * x 0 + sv 1 * y 1 - (sv 0 * (B2 0 1 0 * rx0) + sv 1 * (B2 0 1 1 * ry1)) * B3 1 0 0 ∧
      E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1] 3 =
        sv 0 * x 1 + sv 1 * y 0 - (sv 0 * (B2 0 1 0 * rx0) + sv 1 * (B2 0 1 1 * ry1)) * B3 1 1 0 := by
    intro sv
    constructor
    · simp [E, Matrix.mulVec, dotProduct, Fin.sum_univ_four, closSepTarget_eq_mat, hC_eq, rx0, ry1,
        Fin.sum_univ_two]
      linear_combination
        -(sv 0 * B3 1 0 1 * B2 1 1 0) * hx_orth - (sv 1 * B3 1 0 1 * B2 1 1 1) * hy_orth
    · simp [E, Matrix.mulVec, dotProduct, Fin.sum_univ_four, closSepTarget_eq_mat, hC_eq, rx0, ry1,
        Fin.sum_univ_two]
      linear_combination
        -(sv 0 * B3 1 1 1 * B2 1 1 0) * hx_orth - (sv 1 * B3 1 1 1 * B2 1 1 1) * hy_orth
  have hb0 : 1 - |x 0 * y 0 - x 1 * y 1| ≤ opNormRect E ^ 2 := by
    obtain ⟨sv, hsv, hge⟩ := rank1_unit_pair_lower_2d ![x 0, -x 1] y (fun p => B3 0 p 0)
      (B2 0 0 0 * rx0) (B2 0 0 1 * ry1) (by simpa using hx_norm) hy_norm
    have hge' : 1 - |x 0 * y 0 - x 1 * y 1| ≤
        (E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1] 0) ^ 2 +
        (E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1] 1) ^ 2 := by
      rw [(hE_blk0 sv).1, (hE_blk0 sv).2]
      simpa [sub_eq_add_neg, mul_neg] using hge
    have hle_ns :
        (E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1] 0) ^ 2 +
        (E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1] 1) ^ 2 ≤
        normSq (E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1]) := by
      unfold normSq; rw [Fin.sum_univ_four]
      linarith only [sq_nonneg (E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1] 2),
                     sq_nonneg (E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1] 3)]
    exact hge'.trans (hle_ns.trans (htest sv hsv))
  have hb1 : 1 - |x 0 * y 1 + x 1 * y 0| ≤ opNormRect E ^ 2 := by
    obtain ⟨sv, hsv, hge⟩ := rank1_unit_pair_lower_2d x ![y 1, y 0] (fun p => B3 1 p 0)
      (B2 0 1 0 * rx0) (B2 0 1 1 * ry1) hx_norm (by simp; linarith)
    have hge' : 1 - |x 0 * y 1 + x 1 * y 0| ≤
        (E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1] 2) ^ 2 +
        (E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1] 3) ^ 2 := by
      rw [(hE_blk1 sv).1, (hE_blk1 sv).2]
      simpa using hge
    have hle_ns :
        (E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1] 2) ^ 2 +
        (E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1] 3) ^ 2 ≤
        normSq (E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1]) := by
      unfold normSq; rw [Fin.sum_univ_four]
      linarith only [sq_nonneg (E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1] 0),
                     sq_nonneg (E.mulVec ![sv 0 * x 0, sv 0 * x 1, sv 1 * y 0, sv 1 * y 1] 1)]
    exact hge'.trans (hle_ns.trans (htest sv hsv))
  have hpyth : (x 0 * y 0 - x 1 * y 1) ^ 2 + (x 0 * y 1 + x 1 * y 0) ^ 2 = 1 := by
    calc (x 0 * y 0 - x 1 * y 1) ^ 2 + (x 0 * y 1 + x 1 * y 0) ^ 2
        = (x 0 ^ 2 + x 1 ^ 2) * (y 0 ^ 2 + y 1 ^ 2) := by ring
      _ = 1 := by rw [hx_norm, hy_norm, mul_one]
  have hmin_le : |x 0 * y 0 - x 1 * y 1| ≤ α ∨ |x 0 * y 1 + x 1 * y 0| ≤ α := by
    by_contra h
    push Not at h
    have h1 : α ^ 2 < |x 0 * y 0 - x 1 * y 1| ^ 2 :=
      pow_lt_pow_left₀ h.1 (le_of_lt hα_pos) (by decide)
    have h2 : α ^ 2 < |x 0 * y 1 + x 1 * y 0| ^ 2 :=
      pow_lt_pow_left₀ h.2 (le_of_lt hα_pos) (by decide)
    rw [sq_abs] at h1 h2
    linarith only [h1, h2, hpyth, hα_sq]
  rcases hmin_le with h1 | h2
  · linarith only [hb0, h1]
  · linarith only [hb1, h2]

/-- Part 2 of `clos3_cross_block_separation_sharp`: exact attaining Clos-3 witness. -/
private theorem clos3_sep_upper :
    ∃ B1 B2 B3,
      opNormRect (closSepTarget - closDense B1 B2 B3) ^ 2 = 1 - 1 / Real.sqrt 2 := by
  have hr2_pos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hr2_sq : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  set α : ℝ := 1 / Real.sqrt 2
  have hα_pos : 0 < α := div_pos one_pos hr2_pos
  have hα_sq : α ^ 2 = 1 / 2 := by dsimp only [α]; rw [div_pow, one_pow, hr2_sq]
  have hα_lt_one : α < 1 := by nlinarith
  set c : ℝ := Real.sqrt ((1 + α) / 2)
  set s : ℝ := Real.sqrt ((1 - α) / 2)
  have hc_sq : c ^ 2 = (1 + α) / 2 := Real.sq_sqrt (by linarith)
  have hs_sq : s ^ 2 = (1 - α) / 2 := Real.sq_sqrt (by linarith)
  have hc_nn : 0 ≤ c := Real.sqrt_nonneg _
  have hs_nn : 0 ≤ s := Real.sqrt_nonneg _
  have hcs_sum : c ^ 2 + s ^ 2 = 1 := by linarith
  have hcs_diff : c ^ 2 - s ^ 2 = α := by linarith
  have h2cs : 2 * c * s = α := by
    have hsq : (2 * c * s) ^ 2 = α ^ 2 := by
      calc (2 * c * s) ^ 2 = 4 * c ^ 2 * s ^ 2 := by ring
        _ = 4 * ((1 + α) / 2) * ((1 - α) / 2) := by rw [hc_sq, hs_sq]
        _ = 1 - α ^ 2 := by ring
        _ = α ^ 2 := by linarith [hα_sq]
    nlinarith [mul_nonneg hc_nn hs_nn]
  have hcs_add : (c + s) * α = c := by
    have hsq : ((c + s) * α) ^ 2 = c ^ 2 := by
      calc ((c + s) * α) ^ 2 = (c ^ 2 + s ^ 2 + 2 * c * s) * α ^ 2 := by ring
        _ = (1 + α) * (1 / 2) := by rw [hcs_sum, h2cs, hα_sq]
        _ = c ^ 2 := by linarith [hc_sq]
    nlinarith [mul_nonneg (add_nonneg hc_nn hs_nn) (le_of_lt hα_pos)]
  have hcs_sub : (c - s) * α = s := by
    have hle : s ≤ c := by nlinarith [hc_sq, hs_sq]
    have hsq : ((c - s) * α) ^ 2 = s ^ 2 := by
      calc ((c - s) * α) ^ 2 = (c ^ 2 + s ^ 2 - 2 * c * s) * α ^ 2 := by ring
        _ = (1 - α) * (1 / 2) := by rw [hcs_sum, h2cs, hα_sq]
        _ = s ^ 2 := by linarith [hs_sq]
    nlinarith [mul_nonneg (sub_nonneg.mpr hle) (le_of_lt hα_pos)]
  let B3 : Fin 2 → Rect 2 2 := fun i =>
    if i = 0 then !![c, -s; -s, -c] else !![c, s; -s, c]
  let B1 : Fin 2 → Rect 2 2 := fun j =>
    if j = 0 then 1 else !![α, -α; -α, -α]
  let B2 : Fin 2 → Rect 2 2 := fun _ =>
    !![c, c; c, -c]
  refine ⟨B1, B2, B3, ?_⟩
  set E : Rect 4 4 := (closSepTarget : Rect 4 4) - (closDense B1 B2 B3 : Rect 4 4)
  have hE_mat : E =
      !![s ^ 2, c * s, s ^ 2, c * s;
         c * s, -s ^ 2, -(c * s), s ^ 2;
         s ^ 2, -(c * s), c * s, s ^ 2;
         c * s, s ^ 2, s ^ 2, -(c * s)] := by
    have hC_mat : (closDense B1 B2 B3 : Rect 4 4) =
        !![c ^ 2, -(c * s), c ^ 2, -(c * s);
           -(c * s), -(c ^ 2), c * s, c ^ 2;
           c ^ 2, c * s, -(c * s), c ^ 2;
           -(c * s), c ^ 2, c ^ 2, c * s] := by
      change (blockAssemble (P := 2) (Q := 2) (B := 2) _ : Rect 4 4) = _
      rw [blockAssemble22_eq]
      ext r c'
      fin_cases r <;> fin_cases c' <;>
        simp [B1, B2, B3, Fin.sum_univ_two] <;>
        first
        | linear_combination c * hcs_add
        | linear_combination -c * hcs_add
        | linear_combination c * hcs_sub
        | linear_combination -c * hcs_sub
        | ring
    change (closSepTarget : Rect 4 4) - (closDense B1 B2 B3 : Rect 4 4) = _
    rw [closSepTarget_eq_mat, hC_mat]
    ext r c'
    fin_cases r <;> fin_cases c' <;>
      simp <;>
      first | linear_combination hcs_sum | linear_combination -hcs_sum
  have hGram : E.transpose * E = (1 - α) • (1 : Rect 4 4) := by
    have hdiag_val : 2 * s ^ 4 + 2 * (c * s) ^ 2 = 1 - α := by
      calc 2 * s ^ 4 + 2 * (c * s) ^ 2
          = 2 * s ^ 2 * (c ^ 2 + s ^ 2) := by ring
        _ = 2 * s ^ 2 * 1 := by rw [hcs_sum]
        _ = 1 - α := by linarith [hs_sq]
    have hoff_val : s ^ 4 - (c * s) ^ 2 + 2 * c * s ^ 3 = 0 := by
      calc s ^ 4 - (c * s) ^ 2 + 2 * c * s ^ 3
          = s ^ 2 * (2 * c * s - (c ^ 2 - s ^ 2)) := by ring
        _ = s ^ 2 * (α - α) := by rw [h2cs, hcs_diff]
        _ = 0 := by ring
    rw [hE_mat]
    ext r c'
    fin_cases r <;> fin_cases c' <;>
      simp [Matrix.mul_apply, Fin.sum_univ_four] <;>
      first
      | linear_combination hdiag_val
      | linear_combination hoff_val
      | linear_combination -hoff_val
  have hle : opNormRect E ^ 2 ≤ 1 - α := by
    have hbound : opNormRect E ≤ Real.sqrt (1 - α) := by
      rw [opNormRect_le_iff (Real.sqrt_nonneg _)]
      intro x
      have hsq : ‖E.toEuclideanLin x‖ ^ 2 = (1 - α) * ‖x‖ ^ 2 := by
        rw [vec_norm_sq_eq_normSq, vec_norm_sq_eq_normSq]
        have hcoord : (E.toEuclideanLin x).ofLp = E.mulVec x.ofLp := by
          funext i; exact toEuclideanLin_ofLp E x i
        rw [hcoord]
        have h1 : normSq (E.mulVec x.ofLp) = dotProduct (E.mulVec x.ofLp) (E.mulVec x.ofLp) := by
          unfold normSq dotProduct; exact Finset.sum_congr rfl (fun i _ => sq _)
        have h2 : normSq x.ofLp = dotProduct x.ofLp x.ofLp := by
          unfold normSq dotProduct; exact Finset.sum_congr rfl (fun i _ => sq _)
        rw [h1, dotProduct_mulVec_self E x.ofLp,
            hGram, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_smul, smul_eq_mul, ← h2]
      have hsq' : ‖E.toEuclideanLin x‖ ^ 2 = (Real.sqrt (1 - α) * ‖x‖) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt (by linarith), hsq]
      nlinarith [norm_nonneg (E.toEuclideanLin x),
                 mul_nonneg (Real.sqrt_nonneg (1 - α)) (norm_nonneg x)]
    calc opNormRect E ^ 2 ≤ Real.sqrt (1 - α) ^ 2 :=
          pow_le_pow_left₀ (opNormRect_nonneg E) hbound 2
      _ = 1 - α := Real.sq_sqrt (by linarith)
  exact le_antisymm hle (clos3_sep_lower B1 B2 B3)

/-- Part 3 of `clos3_cross_block_separation_sharp`: explicit orthogonal gauge `Q* ∈ O(4)` achieving
zero Clos-3 residual on `closSepTarget`. -/
private theorem clos3_sep_gauge :
    ∃ (Q : Rect (2 * 2) (2 * 2)), ∃ B1 B2 B3,
      Q.transpose * Q = 1 ∧ Q.transpose * closSepTarget * Q = closDense B1 B2 B3 := by
  have hr2_pos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hr2_sq : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  set α : ℝ := 1 / Real.sqrt 2
  have hα_pos : 0 < α := div_pos one_pos hr2_pos
  have hα_sq : α ^ 2 = 1 / 2 := by dsimp only [α]; rw [div_pow, one_pow, hr2_sq]
  have hα_lt_one : α < 1 := by nlinarith
  set c : ℝ := Real.sqrt ((1 + α) / 2)
  set s : ℝ := Real.sqrt ((1 - α) / 2)
  have hc_sq : c ^ 2 = (1 + α) / 2 := Real.sq_sqrt (by linarith)
  have hs_sq : s ^ 2 = (1 - α) / 2 := Real.sq_sqrt (by linarith)
  have hc_nn : 0 ≤ c := Real.sqrt_nonneg _
  have hs_nn : 0 ≤ s := Real.sqrt_nonneg _
  have hcs_sum : c ^ 2 + s ^ 2 = 1 := by linarith
  have hcs_diff : c ^ 2 - s ^ 2 = α := by linarith
  have h2cs : 2 * c * s = α := by
    have hsq : (2 * c * s) ^ 2 = α ^ 2 := by
      calc (2 * c * s) ^ 2 = 4 * c ^ 2 * s ^ 2 := by ring
        _ = 4 * ((1 + α) / 2) * ((1 - α) / 2) := by rw [hc_sq, hs_sq]
        _ = 1 - α ^ 2 := by ring
        _ = α ^ 2 := by linarith [hα_sq]
    nlinarith [mul_nonneg hc_nn hs_nn]
  let QH : Rect 4 4 :=
    !![α, 0, α, 0;
       0, α, 0, α;
       α, 0, -α, 0;
       0, α, 0, -α]
  let UP : Rect 4 4 :=
    !![c, -s, 0, 0;
       s, c, 0, 0;
       0, 0, c, -s;
       0, 0, s, c]
  let PermP : Rect 4 4 :=
    !![1, 0, 0, 0;
       0, 0, 0, 1;
       0, 0, 1, 0;
       0, 1, 0, 0]
  let Q : Rect 4 4 := QH * UP * PermP
  have hQH_orth : QH.transpose * QH = 1 := by
    ext r c'
    fin_cases r <;> fin_cases c' <;>
      simp [QH, Matrix.mul_apply, Fin.sum_univ_four] <;>
      linear_combination 2 * hα_sq
  have hUP_orth : UP.transpose * UP = 1 := by
    ext r c'
    fin_cases r <;> fin_cases c' <;>
      simp [UP, Matrix.mul_apply, Fin.sum_univ_four] <;>
      first | linear_combination hcs_sum | ring
  have hPermP_orth : PermP.transpose * PermP = 1 := by
    ext r c'
    fin_cases r <;> fin_cases c' <;>
      simp [PermP, Matrix.mul_apply, Fin.sum_univ_four]
  have hQ_orth : Q.transpose * Q = 1 := by
    dsimp only [Q]
    rw [Matrix.transpose_mul, Matrix.transpose_mul]
    calc PermP.transpose * (UP.transpose * QH.transpose) * (QH * UP * PermP)
        = PermP.transpose * UP.transpose * (QH.transpose * QH) * UP * PermP := by
            simp only [Matrix.mul_assoc]
      _ = PermP.transpose * (UP.transpose * UP) * PermP := by
            rw [hQH_orth, Matrix.mul_one]; simp only [Matrix.mul_assoc]
      _ = PermP.transpose * PermP := by rw [hUP_orth, Matrix.mul_one]
      _ = 1 := hPermP_orth
  let M1 : Rect 4 4 :=
    !![3 / 2, 1 / 2, 1 / 2, -(1 / 2);
       1 / 2, 1 / 2, -(1 / 2), -(1 / 2);
       1 / 2, -(1 / 2), -(1 / 2), 1 / 2;
       -(1 / 2), -(1 / 2), 1 / 2, -(3 / 2)]
  have hStep1 : QH.transpose * (closSepTarget : Rect 4 4) * QH = M1 := by
    rw [closSepTarget_eq_mat]
    ext r c'
    fin_cases r <;> fin_cases c' <;>
      simp [QH, M1, Matrix.mul_apply, Fin.sum_univ_four] <;>
      first
      | linear_combination 3 * hα_sq
      | linear_combination -3 * hα_sq
      | linear_combination hα_sq
      | linear_combination -hα_sq
  let M2 : Rect 4 4 :=
    !![1 + α, 0, 0, -α;
       0, 1 - α, -α, 0;
       0, -α, -1 + α, 0;
       -α, 0, 0, -1 - α]
  have hStep2 : UP.transpose * M1 * UP = M2 := by
    ext r c'
    fin_cases r <;> fin_cases c' <;>
      simp [UP, M1, M2, Matrix.mul_apply, Fin.sum_univ_four] <;>
      first
      | linear_combination hcs_sum + (1 / 2) * hcs_diff + (1 / 2) * h2cs
      | linear_combination hcs_sum - (1 / 2) * hcs_diff - (1 / 2) * h2cs
      | linear_combination -hcs_sum + (1 / 2) * hcs_diff + (1 / 2) * h2cs
      | linear_combination -hcs_sum - (1 / 2) * hcs_diff - (1 / 2) * h2cs
      | linear_combination (1 / 2) * hcs_diff - (1 / 2) * h2cs
      | linear_combination -(1 / 2) * hcs_diff + (1 / 2) * h2cs
      | linear_combination -(1 / 2) * hcs_diff - (1 / 2) * h2cs
  let A0 : Rect 2 2 := !![1 + α, -α; -α, -1 - α]
  let A1 : Rect 2 2 := !![-1 + α, -α; -α, 1 - α]
  have hStep3 : PermP.transpose * M2 * PermP =
      (blockDiagAssemble (P := 2) (B := 2) (fun i => if i = 0 then A0 else A1) : Rect 4 4) := by
    have hBD : (blockDiagAssemble (P := 2) (B := 2) (fun i => if i = 0 then A0 else A1) : Rect 4 4) =
        !![1 + α, -α, 0, 0;
           -α, -1 - α, 0, 0;
           0, 0, -1 + α, -α;
           0, 0, -α, 1 - α] := by
      change (blockAssemble (P := 2) (Q := 2) (B := 2) _ : Rect 4 4) = _
      rw [blockAssemble22_eq]
      ext r c'
      fin_cases r <;> fin_cases c' <;> simp [A0, A1]
    rw [hBD]
    ext r c'
    fin_cases r <;> fin_cases c' <;>
      simp [PermP, M2, Matrix.mul_apply, Fin.sum_univ_four]
  have hconj : Q.transpose * (closSepTarget : Rect 4 4) * Q =
      (blockDiagAssemble (P := 2) (B := 2) (fun i => if i = 0 then A0 else A1) : Rect 4 4) := by
    dsimp only [Q]
    rw [Matrix.transpose_mul, Matrix.transpose_mul]
    calc PermP.transpose * (UP.transpose * QH.transpose) * (closSepTarget : Rect 4 4) * (QH * UP * PermP)
        = PermP.transpose * (UP.transpose * (QH.transpose * (closSepTarget : Rect 4 4) * QH) * UP) * PermP := by
            simp only [Matrix.mul_assoc]
      _ = PermP.transpose * M2 * PermP := by rw [hStep1, hStep2]
      _ = (blockDiagAssemble (P := 2) (B := 2) (fun i => if i = 0 then A0 else A1) : Rect 4 4) := hStep3
  obtain ⟨B1, B2, B3, hclos⟩ := blockDiagAssemble_mem_closDense (fun i : Fin 2 => if i = 0 then A0 else A1)
  exact ⟨Q, B1, B2, B3, hQ_orth, hconj.trans hclos⟩

/-- Strictly ordered diagonal covariance `Σ = diag(4, 3, 2, 1)` for the `4 × 4` Clos-3
gauge-separation witness. -/
def closSepCov : Rect (2 * 2) (2 * 2) :=
  Matrix.diagonal ![4, 3, 2, 1]

/-- Orthogonal conjugation invariance of `opNormRect`: for any square orthogonal matrix `Q`
(`Qᵀ Q = 1`), `opNormRect (Qᵀ * A * Q) = opNormRect A`. -/
private theorem opNormRect_orth_conj {n : ℕ} {Q : Rect n n} (hQ : Q.transpose * Q = 1)
    (A : Rect n n) :
    opNormRect (Q.transpose * A * Q) = opNormRect A := by
  have hQ_r : Q * Q.transpose = 1 := mul_eq_one_comm.mp hQ
  have hQ_le := opNormRect_le_one_of_isometry hQ
  have hle1 : opNormRect (Q.transpose * A * Q) ≤ opNormRect A := by
    calc opNormRect (Q.transpose * A * Q)
        ≤ opNormRect (Q.transpose * A) * opNormRect Q := opNormRect_mul_le _ _
      _ ≤ (opNormRect Q.transpose * opNormRect A) * opNormRect Q :=
            mul_le_mul_of_nonneg_right (opNormRect_mul_le _ _) (opNormRect_nonneg Q)
      _ ≤ (1 * opNormRect A) * 1 :=
            mul_le_mul (mul_le_mul_of_nonneg_right hQ_le.2 (opNormRect_nonneg A))
              hQ_le.1 (opNormRect_nonneg Q) (by linarith [opNormRect_nonneg A])
      _ = opNormRect A := by ring
  have hback : Q * (Q.transpose * A * Q) * Q.transpose = A := by
    calc Q * (Q.transpose * A * Q) * Q.transpose
        = (Q * Q.transpose) * A * (Q * Q.transpose) := by simp only [Matrix.mul_assoc]
      _ = A := by rw [hQ_r, Matrix.one_mul, Matrix.mul_one]
  have hle2 : opNormRect A ≤ opNormRect (Q.transpose * A * Q) := by
    calc opNormRect A
        = opNormRect (Q * (Q.transpose * A * Q) * Q.transpose) := by rw [hback]
      _ ≤ opNormRect (Q * (Q.transpose * A * Q)) * opNormRect Q.transpose :=
            opNormRect_mul_le _ _
      _ ≤ (opNormRect Q * opNormRect (Q.transpose * A * Q)) * opNormRect Q.transpose :=
            mul_le_mul_of_nonneg_right (opNormRect_mul_le _ _) (opNormRect_nonneg Q.transpose)
      _ ≤ (1 * opNormRect (Q.transpose * A * Q)) * 1 :=
            mul_le_mul (mul_le_mul_of_nonneg_right hQ_le.1 (opNormRect_nonneg _))
              hQ_le.2 (opNormRect_nonneg Q.transpose)
              (by linarith [opNormRect_nonneg (Q.transpose * A * Q)])
      _ = opNormRect (Q.transpose * A * Q) := by ring
  exact le_antisymm hle1 hle2

/-- Diagonal conjugation preserves the `closDense` family by absorbing blockwise diagonal factors
into `B3` on the left and `B1` on the right. -/
private theorem clos3_diag_conj {a b : ℕ} (d : Fin (b * a) → ℝ)
    (B1 : Fin b → Rect a a) (B2 : Fin a → Rect b b) (B3 : Fin b → Rect a a) :
    ∃ (B1' : Fin b → Rect a a) (B2' : Fin a → Rect b b) (B3' : Fin b → Rect a a),
      Matrix.diagonal d * closDense B1 B2 B3 * Matrix.diagonal d = closDense B1' B2' B3' := by
  refine ⟨fun j => B1 j * Matrix.diagonal (fun q => d (finProdFinEquiv (j, q))),
          B2,
          fun i => Matrix.diagonal (fun p => d (finProdFinEquiv (i, p))) * B3 i, ?_⟩
  refine (blockAssemble_blockExtract _).symm.trans
    ((congrArg blockAssemble ?_).trans (blockAssemble_blockExtract _))
  funext i j
  rw [blockExtract_closDense]
  have hblk :
      (Matrix.diagonal (fun p => d (finProdFinEquiv (i, p))) * B3 i) *
        Matrix.diagonal (fun s => B2 s i j) *
        (B1 j * Matrix.diagonal (fun q => d (finProdFinEquiv (j, q)))) =
      Matrix.diagonal (fun p => d (finProdFinEquiv (i, p))) *
        blockExtract (closDense B1 B2 B3) i j *
        Matrix.diagonal (fun q => d (finProdFinEquiv (j, q))) := by
    rw [blockExtract_closDense]
    simp only [Matrix.mul_assoc]
  rw [hblk]
  ext p q
  rw [Matrix.mul_diagonal, Matrix.diagonal_mul]
  unfold blockExtract
  rw [Matrix.mul_diagonal, Matrix.diagonal_mul]

/-- Every ordered orthonormal eigenbasis `Q` of `closSepCov` (`Qᵀ Q = 1`, `closSepCov * Q = Q * closSepCov`)
is a diagonal sign matrix (`Q = diag(±1)`, `Qᵀ = Q`, `Q * Q = 1`). -/
private theorem clos3_sep_pca_diag {Q : Rect (2 * 2) (2 * 2)}
    (hQ : Q.transpose * Q = 1) (heig : closSepCov * Q = Q * closSepCov) :
    Q = Matrix.diagonal (fun r => Q r r) ∧
    (∀ r : Fin (2 * 2), Q r r ^ 2 = 1) ∧
    Q.transpose = Q ∧ Q * Q = 1 := by
  have hdiag : Q = Matrix.diagonal (fun r => Q r r) := by
    ext r c
    rw [Matrix.diagonal_apply]
    by_cases hrc : r = c
    · subst hrc; simp
    · simp only [hrc, ↓reduceIte]
      have hmul := congrFun (congrFun heig r) c
      dsimp only [closSepCov] at hmul
      rw [Matrix.diagonal_mul, Matrix.mul_diagonal] at hmul
      change (![(4 : ℝ), 3, 2, 1] r) * Q r c = Q r c * (![(4 : ℝ), 3, 2, 1] c) at hmul
      have hne : (![(4 : ℝ), 3, 2, 1] r) ≠ (![(4 : ℝ), 3, 2, 1] c) := by
        fin_cases r <;> fin_cases c <;> simp_all
      by_contra hq
      exact hne (mul_right_cancel₀ hq (by linarith))
  have hQt : Q.transpose = Q := by
    conv_lhs => rw [hdiag]
    rw [Matrix.diagonal_transpose, ← hdiag]
  have hQQ : Q * Q = 1 := by
    simpa [hQt] using hQ
  have hsq : ∀ r : Fin (2 * 2), Q r r ^ 2 = 1 := by
    intro r
    have hrr := congrFun (congrFun hQQ r) r
    conv_lhs at hrr => rw [hdiag]
    rw [Matrix.diagonal_mul_diagonal] at hrr
    simpa [sq] using hrr
  exact ⟨hdiag, hsq, hQt, hQQ⟩

/-- Universal ordered-PCA invariance for `closSepTarget`: EVERY ordered orthonormal eigenbasis
`Q` of `closSepCov = diag(4, 3, 2, 1)` incurs the exact same Clos-3 squared spectral approximation
optimum `1 - 1 / √2` (both lower bound and attaining upper witness). -/
private theorem clos3_sep_all_ordered_pca :
    ∀ (Q : Rect (2 * 2) (2 * 2)),
      Q.transpose * Q = 1 → closSepCov * Q = Q * closSepCov →
      (∀ B1 B2 B3,
        1 - 1 / Real.sqrt 2 ≤
          opNormRect (Q.transpose * closSepTarget * Q - closDense B1 B2 B3) ^ 2) ∧
      (∃ B1 B2 B3,
        opNormRect (Q.transpose * closSepTarget * Q - closDense B1 B2 B3) ^ 2 =
          1 - 1 / Real.sqrt 2) := by
  intro Q hQ heig
  obtain ⟨hdiag, _, hQt, hQQ⟩ := clos3_sep_pca_diag hQ heig
  let d : Fin (2 * 2) → ℝ := fun r => Q r r
  constructor
  · intro B1 B2 B3
    obtain ⟨B1', B2', B3', hC⟩ := clos3_diag_conj d B1 B2 B3
    have hdiff :
        Q.transpose * (Q.transpose * closSepTarget * Q - closDense B1 B2 B3) * Q =
          closSepTarget - closDense B1' B2' B3' := by
      rw [Matrix.mul_sub, Matrix.sub_mul, hQt]
      have hW : Q * (Q * closSepTarget * Q) * Q = closSepTarget := by
        calc Q * (Q * closSepTarget * Q) * Q
            = (Q * Q) * closSepTarget * (Q * Q) := by simp only [Matrix.mul_assoc]
          _ = closSepTarget := by rw [hQQ, Matrix.one_mul, Matrix.mul_one]
      rw [hW]
      have hQCQ : Q * closDense B1 B2 B3 * Q = closDense B1' B2' B3' := by
        conv_lhs => rw [hdiag]
        exact hC
      rw [hQCQ]
    have hnorm :
        opNormRect (Q.transpose * closSepTarget * Q - closDense B1 B2 B3) =
          opNormRect (closSepTarget - closDense B1' B2' B3') := by
      rw [← opNormRect_orth_conj hQ, hdiff]
    rw [hnorm]
    exact clos3_sep_lower B1' B2' B3'
  · obtain ⟨B1, B2, B3, hup⟩ := clos3_sep_upper
    obtain ⟨B1', B2', B3', hC⟩ := clos3_diag_conj d B1 B2 B3
    refine ⟨B1', B2', B3', ?_⟩
    have hdiff :
        Q.transpose * (closSepTarget - closDense B1 B2 B3) * Q =
          Q.transpose * closSepTarget * Q - closDense B1' B2' B3' := by
      rw [Matrix.mul_sub, Matrix.sub_mul]
      have hQCQ : Q.transpose * closDense B1 B2 B3 * Q = closDense B1' B2' B3' := by
        rw [hQt]
        conv_lhs => rw [hdiag]
        exact hC
      rw [hQCQ]
    have hnorm :
        opNormRect (Q.transpose * closSepTarget * Q - closDense B1' B2' B3') =
          opNormRect (closSepTarget - closDense B1 B2 B3) := by
      rw [← hdiff, opNormRect_orth_conj hQ]
    rw [hnorm]
    exact hup

/-- **Sharp `4 × 4` Three-Factor Clos-Monarch Gauge Separation Theorem
(`clos3_cross_block_separation_sharp`):**
For the explicit symmetric matrix `W = [[Z, I], [I, X]]` (`closSepTarget`) and strictly ordered
covariance `Σ = diag(4, 3, 2, 1)` (`closSepCov`):
1. **Universal spectral lower bound:** for EVERY three-factor Clos-Monarch approximation
   `C = closDense B1 B2 B3`, `1 - 1 / √2 ≤ opNormRect (W - C) ^ 2`
   (i.e. `√(1 - 1 / √2) ≤ opNormRect (W - C)`).
2. **Exact attaining Clos-3 witness:** there exist explicit `(B1, B2, B3)` attaining
   `opNormRect (W - closDense B1 B2 B3) ^ 2 = 1 - 1 / √2` identically.
3. **Zero-error Clos-aligned orthogonal gauge:** there exists an explicit orthogonal matrix
   `Q* ∈ O(4)` (`Q*ᵀ Q* = 1`) such that `Q*ᵀ W Q* = closDense B1' B2' B3'` (zero Clos-3 error).
4. **Universal ordered-PCA separation (including all eigenvector sign ambiguities):** `closSepCov`
   has strictly descending eigenvalues (`4 > 3 > 2 > 1`), and for EVERY ordered orthonormal
   eigenbasis `Q` (`Qᵀ Q = 1`, `closSepCov * Q = Q * closSepCov`), `Qᵀ W Q` has exact Clos-3
   squared spectral approximation optimum `1 - 1 / √2` (both lower bound and attaining upper witness),
   whereas the Clos-aligned gauge `Q*` achieves `0`. -/
theorem clos3_cross_block_separation_sharp :
    (∀ B1 B2 B3,
      1 - 1 / Real.sqrt 2 ≤ opNormRect (closSepTarget - closDense B1 B2 B3) ^ 2) ∧
    (∃ B1 B2 B3,
      opNormRect (closSepTarget - closDense B1 B2 B3) ^ 2 = 1 - 1 / Real.sqrt 2) ∧
    (∃ (Q : Rect (2 * 2) (2 * 2)), ∃ B1 B2 B3,
      Q.transpose * Q = 1 ∧
      Q.transpose * closSepTarget * Q = closDense B1 B2 B3) ∧
    ((∀ i j : Fin (2 * 2), i < j → closSepCov j j < closSepCov i i) ∧
     (∀ (Q : Rect (2 * 2) (2 * 2)),
      Q.transpose * Q = 1 → closSepCov * Q = Q * closSepCov →
      (∀ B1 B2 B3,
        1 - 1 / Real.sqrt 2 ≤
          opNormRect (Q.transpose * closSepTarget * Q - closDense B1 B2 B3) ^ 2) ∧
      (∃ B1 B2 B3,
        opNormRect (Q.transpose * closSepTarget * Q - closDense B1 B2 B3) ^ 2 =
          1 - 1 / Real.sqrt 2))) := by
  refine ⟨clos3_sep_lower, clos3_sep_upper, clos3_sep_gauge, ?_, clos3_sep_all_ordered_pca⟩
  intro i j hij
  fin_cases i <;> fin_cases j <;> simp_all [closSepCov] <;> norm_num

end Clos3GaugeSeparation

/-! ## §3. Exact DeltaNet Algebraic Transplants -/

section DeltaNetTransplants

/-- **Exact Pre-Read to Post-Read Delta Identity (`delta_postRead_from_preRead`):**
Chord reads `r_C = S q` before updating `S⁺ = a S (I - β k kᵀ) + β v kᵀ`, whereas Qwen3.8
DeltaNet reads `r_T = S⁺ q` after the update. Reusing `b = S k` (already required by the update)
gives exact post-read recovery with zero extra state:
`S⁺ q = a (S q) + β (v - a (S k)) ⟨k, q⟩`. -/
theorem delta_postRead_from_preRead {m d : ℕ} (a β : ℝ)
    (k q : Fin d → ℝ) (v : Fin m → ℝ) (S : Fin m → Fin d → ℝ) :
    deltaMatVec (deltaStep a β k v S) q =
      fun i => a * deltaMatVec S q i + β * (v i - a * deltaMatVec S k i) * dot k q := by
  funext i
  unfold deltaMatVec deltaStep matVec dot
  set b : ℝ := ∑ j : Fin d, S i j * k j
  have h1 : ∑ j : Fin d, (a * (S i j - β * b * k j) + β * v i * k j) * q j =
      a * (∑ j : Fin d, S i j * q j) + β * (v i - a * b) * (∑ j : Fin d, k j * q j) := by
    calc ∑ j : Fin d, (a * (S i j - β * b * k j) + β * v i * k j) * q j
        = ∑ j : Fin d, (a * (S i j * q j) + β * (v i - a * b) * (k j * q j)) :=
            Finset.sum_congr rfl (fun j _ => by ring)
      _ = (∑ j : Fin d, a * (S i j * q j)) + ∑ j : Fin d, β * (v i - a * b) * (k j * q j) :=
            Finset.sum_add_distrib
      _ = a * (∑ j : Fin d, S i j * q j) + β * (v i - a * b) * (∑ j : Fin d, k j * q j) := by
            rw [← Finset.mul_sum, ← Finset.mul_sum]
  exact h1

/-- **Document-Start Pre-Read vs. Post-Read Witness (`delta_postRead_docStart`):**
At `S = 0` (document boundary), pre-read is identically `0` while post-read equals
`β ⟨k, q⟩ · v`, witnessing a nonzero discrepancy on coordinate `i` precisely when
`β * v i * dot k q ≠ 0`. -/
theorem delta_postRead_docStart {m d : ℕ} (a β : ℝ)
    (k q : Fin d → ℝ) (v : Fin m → ℝ) :
    deltaMatVec (0 : Fin m → Fin d → ℝ) q = 0 ∧
    deltaMatVec (deltaStep a β k v (0 : Fin m → Fin d → ℝ)) q =
      fun i => β * v i * dot k q := by
  constructor
  · funext i; simp [deltaMatVec]
  · rw [delta_postRead_from_preRead]
    funext i
    simp [deltaMatVec]

/-- **Segmented Incremental Post-Read Wrapper (`deltaDecodeStep_postRead_eq`):**
On top of `Chord.V67.deltaDecodeStep`, the post-update state read `step.1.S · q_t` is recovered
exactly from the pre-read output `step.2` and innovation `b = pre · k_t` with zero extra state. -/
theorem deltaDecodeStep_postRead_eq {m d : ℕ} (st : DeltaDecodeState m d) (doc_t : ℕ)
    (a_t β_t : ℝ) (q_t k_t : Fin d → ℝ) (v_t : Fin m → ℝ) :
    let isStart : Bool := match st.lastDoc with
      | none => true
      | some prev => decide (prev ≠ doc_t)
    let pre := fromZero isStart st.S
    let step := deltaDecodeStep st doc_t a_t β_t q_t k_t v_t
    deltaMatVec step.1.S q_t =
      fun i => a_t * step.2 i + β_t * (v_t i - a_t * deltaMatVec pre k_t i) * dot k_t q_t := by
  intro isStart pre step
  exact delta_postRead_from_preRead a_t β_t k_t q_t v_t pre

/-- Rank-one outer-product operator norm bound: `opNormRect (u ⊗ w) ≤ ‖u‖₂ · ‖w‖₂`. -/
private theorem opNormRect_outer_le {m n : ℕ} (u : Fin m → ℝ) (w : Fin n → ℝ) :
    opNormRect (Matrix.of fun i j => u i * w j) ≤
      Real.sqrt (normSq u) * Real.sqrt (normSq w) := by
  rw [opNormRect_le_iff (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))]
  intro x
  have hsq : ‖(Matrix.of fun i j => u i * w j).toEuclideanLin x‖ ^ 2 ≤
      (Real.sqrt (normSq u) * Real.sqrt (normSq w) * ‖x‖) ^ 2 := by
    rw [vec_norm_sq_eq_normSq, mul_pow, mul_pow,
        Real.sq_sqrt (normSq_nonneg u), Real.sq_sqrt (normSq_nonneg w), vec_norm_sq_eq_normSq]
    have hlhs :
        normSq ((Matrix.of fun i j => u i * w j).toEuclideanLin x).ofLp =
          normSq u * (vecDot w x.ofLp) ^ 2 := by
      unfold normSq vecDot
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [toEuclideanLin_ofLp]
      simp only [Matrix.mulVec, dotProduct, Matrix.of_apply]
      have hfact : ∑ j : Fin n, u i * w j * x.ofLp j = u i * ∑ j : Fin n, w j * x.ofLp j := by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl (fun j _ => by ring)
      rw [hfact]; ring
    rw [hlhs]
    have hcs : (vecDot w x.ofLp) ^ 2 ≤ normSq w * normSq x.ofLp := by
      have h1 := abs_vecDot_le_sqrt_normSq w x.ofLp
      have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 2
      rwa [sq_abs, mul_pow, Real.sq_sqrt (normSq_nonneg w),
           Real.sq_sqrt (normSq_nonneg x.ofLp)] at h2
    calc normSq u * (vecDot w x.ofLp) ^ 2
        ≤ normSq u * (normSq w * normSq x.ofLp) := mul_le_mul_of_nonneg_left hcs (normSq_nonneg u)
      _ = normSq u * normSq w * normSq x.ofLp := by ring
  nlinarith [norm_nonneg ((Matrix.of fun i j => u i * w j).toEuclideanLin x),
             mul_nonneg (mul_nonneg (Real.sqrt_nonneg (normSq u)) (Real.sqrt_nonneg (normSq w)))
               (norm_nonneg x)]

/-- Exact Frobenius squared norm of a rank-one outer product:
`frobSqRect (u ⊗ w) = normSq u * normSq w`. -/
private theorem frobSqRect_outer_eq {m n : ℕ} (u : Fin m → ℝ) (w : Fin n → ℝ) :
    frobSqRect (Matrix.of fun i j => u i * w j) = normSq u * normSq w := by
  unfold frobSqRect frobInner normSq
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun j _ => by simp only [Matrix.of_apply]; ring)

/-- Exact scalar scaling of Frobenius squared norm: `frobSqRect (c • A) = c² * frobSqRect A`. -/
private theorem frobSqRect_smul {m n : ℕ} (c : ℝ) (A : Rect m n) :
    frobSqRect (c • A) = c ^ 2 * frobSqRect A := by
  unfold frobSqRect frobInner
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun j _ => by simp only [Matrix.smul_apply, smul_eq_mul]; ring)

/-- Matrix adjoint dot-product identity: `⟨A u, w⟩ = ⟨u, Aᵀ w⟩`. -/
private theorem dotProduct_mulVec_adjoint {m n : ℕ} (A : Rect m n) (u : Fin n → ℝ) (w : Fin m → ℝ) :
    dotProduct (A.mulVec u) w = dotProduct u (A.transpose.mulVec w) := by
  simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
  calc ∑ i : Fin m, (∑ j : Fin n, A i j * u j) * w i
      = ∑ i : Fin m, ∑ j : Fin n, u j * (A i j * w i) := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          rw [Finset.sum_mul]
          exact Finset.sum_congr rfl (fun j _ => by ring)
    _ = ∑ j : Fin n, ∑ i : Fin m, u j * (A i j * w i) := Finset.sum_comm
    _ = ∑ j : Fin n, u j * ∑ i : Fin m, A i j * w i := by
          refine Finset.sum_congr rfl (fun j _ => (Finset.mul_sum ..).symm)

/-- Exact Pythagorean orthogonal-projection decomposition for any column-isometric frame
`K : Rect d r` (`Kᵀ K = 1`): `‖x‖₂² = ‖Kᵀ x‖₂² + ‖(I - K Kᵀ) x‖₂²`. -/
private theorem pythag_orth_proj {d r : ℕ} {K : Rect d r} (hK : K.transpose * K = 1)
    (x : Fin d → ℝ) :
    normSq x = normSq (K.transpose.mulVec x) + normSq ((1 - K * K.transpose).mulVec x) := by
  set p : Fin d → ℝ := (K * K.transpose).mulVec x
  set e : Fin d → ℝ := (1 - K * K.transpose).mulVec x
  have hsplit : ∀ i : Fin d, x i = p i + e i := by
    intro i
    have he : e i = x i - p i := by
      dsimp only [e, p]
      rw [Matrix.sub_mulVec, Matrix.one_mulVec]
      rfl
    linarith
  have hnorm_p : normSq p = normSq (K.transpose.mulVec x) := by
    dsimp only [p]
    rw [← Matrix.mulVec_mulVec]
    exact normSq_mulVec_isometry hK (K.transpose.mulVec x)
  have hKe : K.transpose.mulVec e = 0 := by
    dsimp only [e]
    rw [Matrix.mulVec_mulVec, Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc, hK,
        Matrix.one_mul, sub_self, Matrix.zero_mulVec]
  have horth : dotProduct p e = 0 := by
    dsimp only [p]
    rw [← Matrix.mulVec_mulVec, dotProduct_mulVec_adjoint, hKe]
    simp [dotProduct]
  have hexp : normSq x = normSq p + 2 * dotProduct p e + normSq e := by
    unfold normSq dotProduct
    calc ∑ i : Fin d, x i ^ 2
        = ∑ i : Fin d, (p i ^ 2 + 2 * (p i * e i) + e i ^ 2) :=
            Finset.sum_congr rfl (fun i _ => by rw [hsplit i]; ring)
      _ = (∑ i : Fin d, p i ^ 2) + (∑ i : Fin d, 2 * (p i * e i)) + (∑ i : Fin d, e i ^ 2) := by
            simp only [Finset.sum_add_distrib]
      _ = (∑ i : Fin d, p i ^ 2) + 2 * (∑ i : Fin d, p i * e i) + (∑ i : Fin d, e i ^ 2) := by
            rw [← Finset.mul_sum]
  rw [hexp, hnorm_p, horth]
  ring

/-- **Exact Delta State-Compression Defect, Frobenius Bound, Pythagorean Decomposition & Readout
Defect (`delta_state_projection_defect`):**
For orthonormal key and value frames `K : Rect dK rK` (`Kᵀ K = 1`) and `V : Rect dV rV`
(`Vᵀ V = 1`), let `S̄ = Vᵀ S K`, `k̄ = Kᵀ k`, `q̄ = Kᵀ q`, `v̄ = Vᵀ v`, and `S⁺ = deltaStep a β k v S`.
1. Exact state-transition defect:
   `Vᵀ S⁺ K - deltaStep a β k̄ v̄ S̄ = -(a β) · ((Vᵀ S (I - K Kᵀ) k) ⊗ k̄)`.
2. Spectral defect bound:
   `opNormRect (Vᵀ S⁺ K - deltaStep a β k̄ v̄ S̄) ≤ |a β| · opNormRect S · ‖(I - K Kᵀ) k‖₂ · ‖k̄‖₂`.
3. Frobenius defect bounds (exact rank-one energy bound):
   `frobSqRect E_state ≤ (a β)² · opNormRect S² · ‖(I - K Kᵀ) k‖₂² · ‖k̄‖₂²` and
   `√(frobSqRect E_state) ≤ |a β| · opNormRect S · ‖(I - K Kᵀ) k‖₂ · ‖k̄‖₂`.
4. Exact orthonormal Pythagorean energy decompositions (from `Kᵀ K = 1`):
   `‖k‖₂² = ‖k̄‖₂² + ‖(I - K Kᵀ) k‖₂²` and `‖q‖₂² = ‖q̄‖₂² + ‖(I - K Kᵀ) q‖₂²`.
5. Exact readout defect and Euclidean bound:
   `Vᵀ (S q) - S̄ q̄ = Vᵀ S (I - K Kᵀ) q` and `‖Vᵀ (S q) - S̄ q̄‖₂ ≤ opNormRect S · ‖(I - K Kᵀ) q‖₂`. -/
theorem delta_state_projection_defect {dV dK rV rK : ℕ}
    {K : Rect dK rK} {V : Rect dV rV}
    (hK : K.transpose * K = 1) (hV : V.transpose * V = 1)
    (a β : ℝ) (k q : Fin dK → ℝ) (v : Fin dV → ℝ) (S : Rect dV dK) :
    let Sbar : Rect rV rK := V.transpose * S * K
    let kbar : Fin rK → ℝ := K.transpose.mulVec k
    let qbar : Fin rK → ℝ := K.transpose.mulVec q
    let vbar : Fin rV → ℝ := V.transpose.mulVec v
    let Snext : Rect dV dK := Matrix.of (deltaStep a β k v S)
    let E_state : Rect rV rK := V.transpose * Snext * K - Matrix.of (deltaStep a β kbar vbar Sbar)
    let defect_k : Fin dK → ℝ := (1 - K * K.transpose).mulVec k
    let defect_q : Fin dK → ℝ := (1 - K * K.transpose).mulVec q
    E_state =
      (-(a * β)) • Matrix.of (fun r c => ((V.transpose * S).mulVec defect_k) r * kbar c) ∧
    opNormRect E_state ≤
      |a * β| * opNormRect S * Real.sqrt (normSq defect_k) * Real.sqrt (normSq kbar) ∧
    frobSqRect E_state ≤
      (a * β) ^ 2 * opNormRect S ^ 2 * normSq defect_k * normSq kbar ∧
    Real.sqrt (frobSqRect E_state) ≤
      |a * β| * opNormRect S * Real.sqrt (normSq defect_k) * Real.sqrt (normSq kbar) ∧
    (normSq k = normSq kbar + normSq defect_k ∧ normSq q = normSq qbar + normSq defect_q) ∧
    vecSub (V.transpose.mulVec (S.mulVec q)) (Sbar.mulVec qbar) =
      (V.transpose * S).mulVec defect_q ∧
    Real.sqrt (normSq (vecSub (V.transpose.mulVec (S.mulVec q)) (Sbar.mulVec qbar))) ≤
      opNormRect S * Real.sqrt (normSq defect_q) := by
  intro Sbar kbar qbar vbar Snext E_state defect_k defect_q
  -- Express `Snext` in matrix form: `Snext = a • S - (a * β) • (S k ⊗ k) + β • (v ⊗ k)`
  have hSnext_mat : ∀ i j,
      Snext i j = a * S i j - a * β * (S.mulVec k i) * k j + β * v i * k j := by
    intro i j
    dsimp only [Snext, deltaStep, matVec]
    change a * (S i j - β * (S.mulVec k i) * k j) + β * v i * k j = _
    ring
  have hE_eq : E_state =
      (-(a * β)) • Matrix.of (fun r c => ((V.transpose * S).mulVec defect_k) r * kbar c) := by
    ext r c
    have hmv : (V.transpose * S).mulVec k r =
        ∑ y : Fin dV, V.transpose r y * (∑ x : Fin dK, S y x * k x) := by
      rw [← Matrix.mulVec_mulVec]
      simp only [Matrix.mulVec, dotProduct]
    have hVSK : (V.transpose * Snext * K) r c =
        a * Sbar r c - a * β * ((V.transpose * S).mulVec k r) * kbar c + β * vbar r * kbar c := by
      rw [hmv]
      simp only [Matrix.mul_apply, Sbar, kbar, vbar, Matrix.mulVec, dotProduct]
      have hLHS :
          ∑ x : Fin dK, (∑ y : Fin dV, V.transpose r y * Snext y x) * K x c =
            ∑ x : Fin dK, ∑ y : Fin dV,
              (a * (V.transpose r y * S y x * K x c) -
               a * β * (V.transpose r y * (S.mulVec k y)) * (K x c * k x) +
               β * (V.transpose r y * v y) * (K x c * k x)) := by
        refine Finset.sum_congr rfl (fun x _ => ?_)
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl (fun y _ => ?_)
        rw [hSnext_mat y x]; ring
      rw [hLHS]
      simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib]
      have ht1 :
          ∑ x : Fin dK, ∑ y : Fin dV, a * (V.transpose r y * S y x * K x c) =
            a * (∑ x : Fin dK, (∑ y : Fin dV, V.transpose r y * S y x) * K x c) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun x _ => ?_)
        rw [Finset.sum_mul, Finset.mul_sum]
      have ht2 :
          ∑ x : Fin dK, ∑ y : Fin dV, a * β * (V.transpose r y * (S.mulVec k y)) * (K x c * k x) =
            a * β * (∑ y : Fin dV, V.transpose r y * (∑ x : Fin dK, S y x * k x)) *
              (∑ x : Fin dK, K.transpose c x * k x) := by
        calc ∑ x : Fin dK, ∑ y : Fin dV, a * β * (V.transpose r y * (S.mulVec k y)) * (K x c * k x)
            = ∑ x : Fin dK, (a * β * (∑ y : Fin dV, V.transpose r y * (S.mulVec k y))) * (K x c * k x) := by
                refine Finset.sum_congr rfl (fun x _ => ?_)
                rw [Finset.mul_sum, Finset.sum_mul]
          _ = a * β * (∑ y : Fin dV, V.transpose r y * (S.mulVec k y)) * (∑ x : Fin dK, K.transpose c x * k x) := by
                rw [← Finset.mul_sum]; rfl
      have ht3 :
          ∑ x : Fin dK, ∑ y : Fin dV, β * (V.transpose r y * v y) * (K x c * k x) =
            β * (∑ y : Fin dV, V.transpose r y * v y) * (∑ x : Fin dK, K.transpose c x * k x) := by
        calc ∑ x : Fin dK, ∑ y : Fin dV, β * (V.transpose r y * v y) * (K x c * k x)
            = ∑ x : Fin dK, (β * (∑ y : Fin dV, V.transpose r y * v y)) * (K x c * k x) := by
                refine Finset.sum_congr rfl (fun x _ => ?_)
                rw [Finset.mul_sum, Finset.sum_mul]
          _ = β * (∑ y : Fin dV, V.transpose r y * v y) * (∑ x : Fin dK, K.transpose c x * k x) := by
                rw [← Finset.mul_sum]; rfl
      rw [ht1, ht2, ht3]
    have hSbar_k : Sbar.mulVec kbar r = (V.transpose * S).mulVec ((K * K.transpose).mulVec k) r := by
      dsimp only [Sbar, kbar]
      rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc]
    have hdef_split :
        (V.transpose * S).mulVec defect_k r =
          (V.transpose * S).mulVec k r - Sbar.mulVec kbar r := by
      rw [hSbar_k]
      dsimp only [defect_k]
      rw [Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.mulVec_sub]
      rfl
    have hstep_bar :
        deltaStep a β kbar vbar Sbar r c =
          a * Sbar r c - a * β * (Sbar.mulVec kbar r) * kbar c + β * vbar r * kbar c := by
      dsimp only [deltaStep, matVec]
      change a * (Sbar r c - β * (Sbar.mulVec kbar r) * kbar c) + β * vbar r * kbar c = _
      ring
    simp only [E_state, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul, Matrix.of_apply]
    rw [hVSK, hstep_bar, hdef_split]
    ring
  have hVt_op : opNormRect V.transpose ≤ 1 := (opNormRect_le_one_of_isometry hV).2
  have hVS_op : opNormRect (V.transpose * S) ≤ opNormRect S := by
    calc opNormRect (V.transpose * S)
        ≤ opNormRect V.transpose * opNormRect S := opNormRect_mul_le V.transpose S
      _ ≤ 1 * opNormRect S := mul_le_mul_of_nonneg_right hVt_op (opNormRect_nonneg S)
      _ = opNormRect S := one_mul _
  have hVS_def_k : Real.sqrt (normSq ((V.transpose * S).mulVec defect_k)) ≤
      opNormRect S * Real.sqrt (normSq defect_k) := by
    calc Real.sqrt (normSq ((V.transpose * S).mulVec defect_k))
        ≤ opNormRect (V.transpose * S) * Real.sqrt (normSq defect_k) :=
          sqrt_normSq_mulVec_le_opNorm (V.transpose * S) defect_k
      _ ≤ opNormRect S * Real.sqrt (normSq defect_k) :=
          mul_le_mul_of_nonneg_right hVS_op (Real.sqrt_nonneg _)
  have hE_op :
      opNormRect E_state ≤
        |a * β| * opNormRect S * Real.sqrt (normSq defect_k) * Real.sqrt (normSq kbar) := by
    rw [hE_eq, opNormRect_smul_eq, abs_neg]
    have h1 := opNormRect_outer_le ((V.transpose * S).mulVec defect_k) kbar
    calc |a * β| * opNormRect (Matrix.of fun r c => ((V.transpose * S).mulVec defect_k) r * kbar c)
        ≤ |a * β| * (Real.sqrt (normSq ((V.transpose * S).mulVec defect_k)) * Real.sqrt (normSq kbar)) :=
          mul_le_mul_of_nonneg_left h1 (abs_nonneg _)
      _ ≤ |a * β| * (opNormRect S * Real.sqrt (normSq defect_k) * Real.sqrt (normSq kbar)) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_right hVS_def_k (Real.sqrt_nonneg _)) (abs_nonneg _)
      _ = |a * β| * opNormRect S * Real.sqrt (normSq defect_k) * Real.sqrt (normSq kbar) := by ring
  have hVS_def_k_sq : normSq ((V.transpose * S).mulVec defect_k) ≤
      opNormRect S ^ 2 * normSq defect_k := by
    have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg _) hVS_def_k 2
    rwa [Real.sq_sqrt (normSq_nonneg _), mul_pow, Real.sq_sqrt (normSq_nonneg _)] at hsq
  have hE_frobSq :
      frobSqRect E_state ≤
        (a * β) ^ 2 * opNormRect S ^ 2 * normSq defect_k * normSq kbar := by
    rw [hE_eq, frobSqRect_smul, frobSqRect_outer_eq, neg_sq]
    calc (a * β) ^ 2 * (normSq ((V.transpose * S).mulVec defect_k) * normSq kbar)
        ≤ (a * β) ^ 2 * ((opNormRect S ^ 2 * normSq defect_k) * normSq kbar) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_right hVS_def_k_sq (normSq_nonneg kbar)) (sq_nonneg _)
      _ = (a * β) ^ 2 * opNormRect S ^ 2 * normSq defect_k * normSq kbar := by ring
  have hE_frob :
      Real.sqrt (frobSqRect E_state) ≤
        |a * β| * opNormRect S * Real.sqrt (normSq defect_k) * Real.sqrt (normSq kbar) := by
    have hrhs_nn : 0 ≤ |a * β| * opNormRect S * Real.sqrt (normSq defect_k) * Real.sqrt (normSq kbar) :=
      mul_nonneg (mul_nonneg (mul_nonneg (abs_nonneg _) (opNormRect_nonneg S))
        (Real.sqrt_nonneg _)) (Real.sqrt_nonneg _)
    refine Real.sqrt_le_iff.mpr ⟨hrhs_nn, ?_⟩
    have hrhs_sq :
        (|a * β| * opNormRect S * Real.sqrt (normSq defect_k) * Real.sqrt (normSq kbar)) ^ 2 =
          (a * β) ^ 2 * opNormRect S ^ 2 * normSq defect_k * normSq kbar := by
      rw [mul_pow, mul_pow, mul_pow, sq_abs, Real.sq_sqrt (normSq_nonneg _),
          Real.sq_sqrt (normSq_nonneg _)]
    rw [hrhs_sq]
    exact hE_frobSq
  have hpythag : normSq k = normSq kbar + normSq defect_k ∧ normSq q = normSq qbar + normSq defect_q :=
    ⟨pythag_orth_proj hK k, pythag_orth_proj hK q⟩
  have hread_eq :
      vecSub (V.transpose.mulVec (S.mulVec q)) (Sbar.mulVec qbar) =
        (V.transpose * S).mulVec defect_q := by
    funext r
    dsimp only [vecSub, Sbar, qbar, defect_q]
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.mulVec_sub,
        Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc]
    rfl
  have hread_op :
      Real.sqrt (normSq (vecSub (V.transpose.mulVec (S.mulVec q)) (Sbar.mulVec qbar))) ≤
        opNormRect S * Real.sqrt (normSq defect_q) := by
    rw [hread_eq]
    calc Real.sqrt (normSq ((V.transpose * S).mulVec defect_q))
        ≤ opNormRect (V.transpose * S) * Real.sqrt (normSq defect_q) :=
          sqrt_normSq_mulVec_le_opNorm (V.transpose * S) defect_q
      _ ≤ opNormRect S * Real.sqrt (normSq defect_q) :=
          mul_le_mul_of_nonneg_right hVS_op (Real.sqrt_nonneg _)
  exact ⟨hE_eq, hE_op, hE_frobSq, hE_frob, hpythag, hread_eq, hread_op⟩

/-- **Exact SiLU Realization inside Chord's `conj3` (`siluAct_eq_conj3_exact`):**
Using `SiLU(z) = (z / 2) * (1 + tanh (z / 2))`, Chord's conjunctive activation
`conj3 Real.tanh 1 0 (z / 2) (z / 2) 0` reproduces `siluAct z` identically for every `z : ℝ`. -/
theorem siluAct_eq_conj3_exact (z : ℝ) :
    siluAct z = conj3 Real.tanh 1 0 (z / 2) (z / 2) 0 := by
  unfold siluAct conj3
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hp1 : 0 < Real.exp (z / 2) := Real.exp_pos (z / 2)
  have hp2 : 0 < Real.exp (-(z / 2)) := Real.exp_pos (-(z / 2))
  have hp3 : 0 < Real.exp (-z) := Real.exp_pos (-z)
  have hden1 : 1 + Real.exp (-z) ≠ 0 := by linarith
  have hden2 : (Real.exp (z / 2) + Real.exp (-(z / 2))) / 2 ≠ 0 := by linarith
  have hexp_mul : Real.exp (z / 2) * Real.exp (-z) = Real.exp (-(z / 2)) := by
    rw [← Real.exp_add]
    congr 1; ring
  field_simp [hden1, hden2]
  rw [← hexp_mul]
  ring

/-- **Exact SiLU Depthwise-Conv Transplant into `segConjConv4` (`segConjConv4_silu_exact`):**
Setting `w_a = w_b = w_T / 2`, `w_c = 0`, `m_2 = 1`, `m_3 = 0` makes Chord's document-segmented
width-4 conjunctive ShortConv `segConjConv4` reproduce Qwen3.8's SiLU-activated depthwise causal
convolution identically at every token position `t`. Both sides truncate at `t0 = docStartIdx m t`
(the minimum index sharing `m t`'s document ID); interpreting `t0` as the start of a contiguous
document segment relies on `ValidSchedule m` (`doc_contiguous`). -/
theorem segConjConv4_silu_exact {N : ℕ} (m : Fin N → EventMeta)
    (wT : ℕ → ℝ) (x : Fin N → ℝ) (t : Fin N) :
    let extX : ℕ → ℝ := fun idx => if h : idx < N then x ⟨idx, h⟩ else 0
    let t0 : ℕ := docStartIdx m t
    segConjConv4 m (fun d => wT d / 2) (fun d => wT d / 2) (fun _ => 0) 1 0 x t =
      siluAct (truncCausalConv 4 t0 (t.val - t0) wT extX) := by
  intro extX t0
  unfold segConjConv4
  have hhalf :
      truncCausalConv 4 t0 (t.val - t0) (fun d => wT d / 2) extX =
        truncCausalConv 4 t0 (t.val - t0) wT extX / 2 := by
    unfold truncCausalConv
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl (fun d _ => by ring)
  have hzero : truncCausalConv 4 t0 (t.val - t0) (fun _ => 0) extX = 0 := by
    unfold truncCausalConv
    simp
  change conj3 Real.tanh 1 0
    (truncCausalConv 4 t0 (t.val - t0) (fun d => wT d / 2) extX)
    (truncCausalConv 4 t0 (t.val - t0) (fun d => wT d / 2) extX)
    (truncCausalConv 4 t0 (t.val - t0) (fun _ => 0) extX) = _
  rw [hhalf, hzero]
  exact (siluAct_eq_conj3_exact _).symm

end DeltaNetTransplants

/-! ## §4. Exact Positive-Null Anchor Embedding, RoPE Dispersion & Mixed Secant-Omission Cert -/

section AnchorRoPEAndMixedSecant

/-- Ordinary softmax normalizer `∑_{j ∈ R} ω_j exp(s_j)` without an artificial null mass. -/
noncomputable def ordinarySoftmaxZ {ι : Type*} (R : Finset ι) (ω s : ι → ℝ) : ℝ :=
  ∑ j ∈ R, ω j * Real.exp (s j)

/-- Ordinary softmax retrieval output `(∑_{j ∈ R} ω_j exp(s_j) v_j) / (∑_{j ∈ R} ω_j exp(s_j))`. -/
noncomputable def ordinarySoftmaxRetrieval {ι : Type*} {d : ℕ} (R : Finset ι)
    (ω s : ι → ℝ) (v : ι → Fin d → ℝ) : Fin d → ℝ :=
  fun r => (∑ j ∈ R, ω j * Real.exp (s j) * v j r) / ordinarySoftmaxZ R ω s

/-- **Exact Positive-Null Anchor Embedding & Covariance Shift-Invariance
(`ordinarySoftmax_anchor_and_cov_invariant`):**
1. Selecting any always-visible exact anchor `i0 ∈ R` (`0 < ω i0`) with dynamic null mass
   `u = ω i0 * exp(s i0)` and shifted payloads `v' i = v i - v i0` embeds ordinary softmax
   EXACTLY into Chord's positive-null `visibleDenseRetrieval` with ZERO null-token bias:
   `ordinarySoftmaxRetrieval R ω s v = v i0 + visibleDenseRetrieval (R.erase i0) u ω s v'`.
2. For every valid `SemanticPage p` (holding fixed membership `p.members`), shifting payloads by
   the anchor `v i0` produces a valid shifted page `p' = { p with vSum := p.vSum - p.W · v i0 }`
   (`PageValid p' ω k v'`) whose centered covariance `pageFirstMomentCov` is IDENTICALLY INVARIANT
   (`pageFirstMomentCov p' ω k v' = pageFirstMomentCov p ω k v`).
   Note: if an original page contains the erased anchor `i0`, removing `i0` from that page also
   requires updating `members`, `W`, `kBar`, and its geometric envelopes separately.
3. Under `‖v i‖₂ ≤ M_v` (`∀ i ∈ R`), shifted payloads satisfy `‖v' i‖₂ ≤ 2 M_v`. -/
theorem ordinarySoftmax_anchor_and_cov_invariant {ι : Type*} {dK dV : ℕ}
    (R : Finset ι) (i0 : ι) (hi0 : i0 ∈ R)
    (ω s : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ)
    (hω_pos0 : 0 < ω i0) (hω_nn : ∀ j ∈ R, 0 ≤ ω j) :
    let u : ℝ := ω i0 * Real.exp (s i0)
    let R' : Finset ι := open scoped Classical in R.erase i0
    let v' : ι → Fin dV → ℝ := fun i r => v i r - v i0 r
    0 < u ∧
    visibleDenseZ R' u ω s = ordinarySoftmaxZ R ω s ∧
    (∀ r : Fin dV,
      ordinarySoftmaxRetrieval R ω s v r = v i0 r + visibleDenseRetrieval R' u ω s v' r) ∧
    (∀ (p : SemanticPage ι dK dV), PageValid p ω k v →
      let p' : SemanticPage ι dK dV := { p with vSum := fun r => p.vSum r - p.W * v i0 r }
      PageValid p' ω k v' ∧
      pageFirstMomentCov p' ω k v' = pageFirstMomentCov p ω k v ∧
      ∀ r : Fin dV, ∑ i ∈ p.members, ω i * v' i r = p.vSum r - p.W * v i0 r) ∧
    (∀ M_v : ℝ, (∀ i ∈ R, Real.sqrt (normSq (v i)) ≤ M_v) →
      ∀ i ∈ R, Real.sqrt (normSq (v' i)) ≤ 2 * M_v) := by
  intro u R' v'
  classical
  have hu_pos : 0 < u := mul_pos hω_pos0 (Real.exp_pos (s i0))
  have hZ_eq : visibleDenseZ R' u ω s = ordinarySoftmaxZ R ω s := by
    unfold visibleDenseZ ordinarySoftmaxZ
    exact Finset.add_sum_erase R (fun j => ω j * Real.exp (s j)) hi0
  have hZ_pos : 0 < ordinarySoftmaxZ R ω s := by
    rw [← hZ_eq]
    exact visibleDenseZ_pos R' hu_pos (fun j hj => hω_nn j (Finset.mem_of_mem_erase hj))
  have hZ_ne : ordinarySoftmaxZ R ω s ≠ 0 := ne_of_gt hZ_pos
  have hret : ∀ r : Fin dV,
      ordinarySoftmaxRetrieval R ω s v r = v i0 r + visibleDenseRetrieval R' u ω s v' r := by
    intro r
    unfold ordinarySoftmaxRetrieval visibleDenseRetrieval
    rw [hZ_eq]
    have hnum_split :
        ∑ j ∈ R, ω j * Real.exp (s j) * v j r =
          u * v i0 r + ∑ j ∈ R', ω j * Real.exp (s j) * v j r :=
      (Finset.add_sum_erase R (fun j => ω j * Real.exp (s j) * v j r) hi0).symm
    have hshift :
        ∑ j ∈ R', ω j * Real.exp (s j) * v' j r =
          (∑ j ∈ R', ω j * Real.exp (s j) * v j r) -
            (∑ j ∈ R', ω j * Real.exp (s j)) * v i0 r := by
      dsimp only [v']
      rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl (fun j _ => by ring)
    have hZ_split : ordinarySoftmaxZ R ω s = u + ∑ j ∈ R', ω j * Real.exp (s j) := hZ_eq.symm
    rw [hnum_split, hshift]
    field_simp [hZ_ne]
    rw [hZ_split]
    ring
  have hcov : ∀ (p : SemanticPage ι dK dV), PageValid p ω k v →
      let p' : SemanticPage ι dK dV := { p with vSum := fun r => p.vSum r - p.W * v i0 r }
      PageValid p' ω k v' ∧
      pageFirstMomentCov p' ω k v' = pageFirstMomentCov p ω k v ∧
      ∀ r : Fin dV, ∑ i ∈ p.members, ω i * v' i r = p.vSum r - p.W * v i0 r := by
    intro p hval p'
    have hvsum : ∀ r : Fin dV, ∑ i ∈ p.members, ω i * v' i r = p.vSum r - p.W * v i0 r := by
      intro r
      dsimp only [v']
      have hsplit :
          ∑ i ∈ p.members, ω i * (v i r - v i0 r) =
            (∑ i ∈ p.members, ω i * v i r) - (∑ i ∈ p.members, ω i) * v i0 r := by
        rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl (fun i _ => by ring)
      rw [hsplit, ← hval.vSum_eq r, ← hval.W_eq]
    have hval' : PageValid p' ω k v' :=
      { prior_pos := hval.prior_pos
        W_eq := hval.W_eq
        W_pos := hval.W_pos
        kBar_eq := hval.kBar_eq
        vSum_eq := fun r => (hvsum r).symm
        R_nonneg := hval.R_nonneg
        ball_cover := hval.ball_cover
        box_cover := hval.box_cover }
    have hcov_eq : pageFirstMomentCov p' ω k v' = pageFirstMomentCov p ω k v := by
      funext j c
      unfold pageFirstMomentCov
      dsimp only [p', v']
      have hsplit :
          ∑ i ∈ p.members, ω i * (v i j - v i0 j) * (k i c - p.kBar c) =
            (∑ i ∈ p.members, ω i * v i j * (k i c - p.kBar c)) -
            v i0 j * ((∑ i ∈ p.members, ω i * k i c) - (∑ i ∈ p.members, ω i) * p.kBar c) := by
        rw [Finset.sum_mul, ← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl (fun i _ => by ring)
      rw [hsplit, ← hval.W_eq, ← hval.kBar_eq c]
      ring
    exact ⟨hval', hcov_eq, hvsum⟩
  have hbound : ∀ M_v : ℝ, (∀ i ∈ R, Real.sqrt (normSq (v i)) ≤ M_v) →
      ∀ i ∈ R, Real.sqrt (normSq (v' i)) ≤ 2 * M_v := by
    intro M_v hMv i hi
    have htri := sqrt_normSq_sub_triangle (v i) 0 (v i0)
    have hv0_eq : vecSub (v i) (v i0) = v' i := rfl
    have hvi0 : vecSub (v i) 0 = v i := by funext r; simp [vecSub]
    have h0vi0 : normSq (vecSub 0 (v i0)) = normSq (v i0) := by
      unfold normSq vecSub
      exact Finset.sum_congr rfl (fun r _ => by simp only [Pi.zero_apply]; ring)
    rw [hv0_eq, hvi0, h0vi0] at htri
    linarith [hMv i hi, hMv i0 hi0]
  exact ⟨hu_pos, hZ_eq, hret, hcov, hbound⟩

/-- Squared Euclidean norm on `ℝ × ℝ`. -/
def pairNormSq (p : ℝ × ℝ) : ℝ := p.1 ^ 2 + p.2 ^ 2

/-- Componentwise addition on `ℝ × ℝ`. -/
def pairAdd (p q : ℝ × ℝ) : ℝ × ℝ := (p.1 + q.1, p.2 + q.2)

/-- Componentwise subtraction on `ℝ × ℝ`. -/
def pairSub (p q : ℝ × ℝ) : ℝ × ℝ := (p.1 - q.1, p.2 - q.2)

/-- Scalar multiplication on `ℝ × ℝ`. -/
def pairSmul (c : ℝ) (p : ℝ × ℝ) : ℝ × ℝ := (c * p.1, c * p.2)

/-- Planar rotation preserves `pairNormSq`. -/
theorem pairNormSq_rotAngle (θ : ℝ) (z : ℝ × ℝ) :
    pairNormSq (rotAngle θ z) = pairNormSq z := by
  unfold pairNormSq rotAngle rot2D
  have hcs := Real.cos_sq_add_sin_sq θ
  calc (Real.cos θ * z.1 - Real.sin θ * z.2) ^ 2 + (Real.sin θ * z.1 + Real.cos θ * z.2) ^ 2
      = (Real.cos θ ^ 2 + Real.sin θ ^ 2) * (z.1 ^ 2 + z.2 ^ 2) := by ring
    _ = z.1 ^ 2 + z.2 ^ 2 := by rw [hcs, one_mul]

/-- **Exact RoPE Planar Chord Identity (`rope_chord_sq_eq`):**
For any two phase angles `θ, φ` and 2D vector `z`,
`‖R(θ) z - R(φ) z‖² = 2 (1 - cos(θ - φ)) ‖z‖²`. -/
theorem rope_chord_sq_eq (θ φ : ℝ) (z : ℝ × ℝ) :
    pairNormSq (pairSub (rotAngle θ z) (rotAngle φ z)) =
      2 * (1 - Real.cos (θ - φ)) * pairNormSq z := by
  unfold pairNormSq pairSub rotAngle rot2D
  rw [Real.cos_sub]
  have h1 := Real.cos_sq_add_sin_sq θ
  have h2 := Real.cos_sq_add_sin_sq φ
  calc ((Real.cos θ * z.1 - Real.sin θ * z.2) - (Real.cos φ * z.1 - Real.sin φ * z.2)) ^ 2 +
        ((Real.sin θ * z.1 + Real.cos θ * z.2) - (Real.sin φ * z.1 + Real.cos φ * z.2)) ^ 2
      = ((Real.cos θ ^ 2 + Real.sin θ ^ 2) + (Real.cos φ ^ 2 + Real.sin φ ^ 2) -
          2 * (Real.cos θ * Real.cos φ + Real.sin θ * Real.sin φ)) * (z.1 ^ 2 + z.2 ^ 2) := by ring
    _ = 2 * (1 - (Real.cos θ * Real.cos φ + Real.sin θ * Real.sin φ)) * (z.1 ^ 2 + z.2 ^ 2) := by
          rw [h1, h2]; ring

/-- Elementary 2D triangle inequality for `Real.sqrt (pairNormSq ·)`. -/
private theorem sqrt_pairNormSq_add_le (u v : ℝ × ℝ) :
    Real.sqrt (pairNormSq (pairAdd u v)) ≤
      Real.sqrt (pairNormSq u) + Real.sqrt (pairNormSq v) := by
  have hu : 0 ≤ pairNormSq u := by unfold pairNormSq; positivity
  have hv : 0 ≤ pairNormSq v := by unfold pairNormSq; positivity
  have hcs : (u.1 * v.1 + u.2 * v.2) ^ 2 ≤ pairNormSq u * pairNormSq v := by
    unfold pairNormSq
    nlinarith [sq_nonneg (u.1 * v.2 - u.2 * v.1)]
  have hdot : u.1 * v.1 + u.2 * v.2 ≤ Real.sqrt (pairNormSq u) * Real.sqrt (pairNormSq v) := by
    have hsq : (Real.sqrt (pairNormSq u) * Real.sqrt (pairNormSq v)) ^ 2 = pairNormSq u * pairNormSq v := by
      rw [mul_pow, Real.sq_sqrt hu, Real.sq_sqrt hv]
    nlinarith [mul_nonneg (Real.sqrt_nonneg (pairNormSq u)) (Real.sqrt_nonneg (pairNormSq v))]
  have hsq : pairNormSq (pairAdd u v) ≤
      (Real.sqrt (pairNormSq u) + Real.sqrt (pairNormSq v)) ^ 2 := by
    rw [add_sq, Real.sq_sqrt hu, Real.sq_sqrt hv]
    unfold pairNormSq at hdot
    unfold pairNormSq pairAdd
    dsimp only
    nlinarith
  exact Real.sqrt_le_iff.mpr ⟨add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _), hsq⟩

/-- **General Weighted M-RoPE Page Phase + Content Centroid Radius (`rope_page_phase_radius`):**
For ANY finite page `S` with nonnegative individual weights `ω` (`∀ i ∈ S, 0 ≤ ω i`) and strictly
positive total mass (`W = ∑_{i ∈ S} ω_i > 0`), arbitrary phase angles `φ : ι → ℝ` (including
multimodal M-RoPE), base band content `z : ℝ × ℝ`, and content perturbations `e : ι → ℝ × ℝ` with
`‖e i‖₂ ≤ δ` (`∀ i ∈ S`), every rotated key `k i = R(φ i)(z + e i)` lies within Euclidean distance
`‖R(φ i) z - R̄ z‖₂ + 2 δ` of the weighted page centroid `k̄`. -/
theorem rope_page_phase_radius {ι : Type*} (S : Finset ι)
    (ω φ : ι → ℝ) (z : ℝ × ℝ) (e : ι → ℝ × ℝ) (δ : ℝ)
    (hω_nn : ∀ i ∈ S, 0 ≤ ω i) (hW_pos : 0 < ∑ i ∈ S, ω i)
    (hδ : 0 ≤ δ) (he : ∀ i ∈ S, Real.sqrt (pairNormSq (e i)) ≤ δ) :
    let W : ℝ := ∑ i ∈ S, ω i
    let k : ι → ℝ × ℝ := fun i => rotAngle (φ i) (pairAdd z (e i))
    let kBar : ℝ × ℝ := ((∑ i ∈ S, ω i * (k i).1) / W, (∑ i ∈ S, ω i * (k i).2) / W)
    let RBar_z : ℝ × ℝ :=
      ((∑ i ∈ S, ω i * (rotAngle (φ i) z).1) / W, (∑ i ∈ S, ω i * (rotAngle (φ i) z).2) / W)
    ∀ i ∈ S,
      Real.sqrt (pairNormSq (pairSub (k i) kBar)) ≤
        Real.sqrt (pairNormSq (pairSub (rotAngle (φ i) z) RBar_z)) + 2 * δ := by
  intro W k kBar RBar_z i hi
  let eRot : ι → ℝ × ℝ := fun j => rotAngle (φ j) (e j)
  let eBar : ℝ × ℝ := ((∑ j ∈ S, ω j * (eRot j).1) / W, (∑ j ∈ S, ω j * (eRot j).2) / W)
  have hlin : ∀ j, k j = pairAdd (rotAngle (φ j) z) (eRot j) := by
    intro j
    apply Prod.ext <;> simp only [k, eRot, pairAdd, rotAngle, rot2D] <;> ring
  have hdecomp : pairSub (k i) kBar =
      pairAdd (pairSub (rotAngle (φ i) z) RBar_z) (pairSub (eRot i) eBar) := by
    apply Prod.ext <;>
    · simp only [pairSub, pairAdd, kBar, RBar_z, eBar]
      have hsum1 : ∑ j ∈ S, ω j * (k j).1 =
          (∑ j ∈ S, ω j * (rotAngle (φ j) z).1) + ∑ j ∈ S, ω j * (eRot j).1 := by
        rw [← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl (fun j _ => by rw [hlin j]; simp only [pairAdd]; ring)
      have hsum2 : ∑ j ∈ S, ω j * (k j).2 =
          (∑ j ∈ S, ω j * (rotAngle (φ j) z).2) + ∑ j ∈ S, ω j * (eRot j).2 := by
        rw [← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl (fun j _ => by rw [hlin j]; simp only [pairAdd]; ring)
      rw [hlin i]
      simp only [pairAdd, hsum1, hsum2]
      ring
  have htri1 := sqrt_pairNormSq_add_le (pairSub (rotAngle (φ i) z) RBar_z) (pairSub (eRot i) eBar)
  have hsub_add : pairSub (eRot i) eBar = pairAdd (eRot i) (-eBar.1, -eBar.2) := by
    apply Prod.ext <;> simp [pairSub, pairAdd, sub_eq_add_neg]
  have htri2 := sqrt_pairNormSq_add_le (eRot i) (-eBar.1, -eBar.2)
  have heRot_le : Real.sqrt (pairNormSq (eRot i)) ≤ δ := by
    rw [pairNormSq_rotAngle]; exact he i hi
  have hneg_eq : pairNormSq (-eBar.1, -eBar.2) = pairNormSq eBar := by
    unfold pairNormSq; ring
  -- Bound `‖eBar‖₂ ≤ δ` via `weighted_sum_normSq_le` on `Fin 2`
  have heBar_le : Real.sqrt (pairNormSq eBar) ≤ δ := by
    let v2 : ι → Fin 2 → ℝ := fun j r => if r = 0 then (eRot j).1 else (eRot j).2
    have hv2 : ∀ j ∈ S, normSq (v2 j) ≤ δ ^ 2 := by
      intro j hj
      have hns : normSq (v2 j) = pairNormSq (eRot j) := by
        unfold normSq pairNormSq; rw [Fin.sum_univ_two]; simp [v2]
      rw [hns, pairNormSq_rotAngle]
      have h1 := he j hj
      have h2 := pow_le_pow_left₀ (Real.sqrt_nonneg _) h1 2
      rwa [Real.sq_sqrt (by unfold pairNormSq; positivity)] at h2
    have hwsum := weighted_sum_normSq_le S ω v2 δ hω_nn hv2
    have hns_sum : normSq (fun r => ∑ j ∈ S, ω j * v2 j r) = W ^ 2 * pairNormSq eBar := by
      unfold normSq pairNormSq eBar
      rw [Fin.sum_univ_two]
      simp only [v2, ↓reduceIte, Fin.one_eq_zero_iff, Nat.succ_ne_self]
      have hWne : W ≠ 0 := ne_of_gt hW_pos
      field_simp [hWne]
    rw [hns_sum] at hwsum
    have hWsq : 0 < W ^ 2 := sq_pos_of_pos hW_pos
    have hpe : pairNormSq eBar ≤ δ ^ 2 := by
      have : W ^ 2 * pairNormSq eBar ≤ W ^ 2 * δ ^ 2 := by
        simpa only [W] using hwsum
      exact le_of_mul_le_mul_left this hWsq
    exact Real.sqrt_le_iff.mpr ⟨hδ, hpe⟩
  rw [hdecomp, hsub_add]
  rw [hsub_add] at htri1
  rw [hneg_eq] at htri2
  linarith

/-- Dirichlet centroid shrinkage factor `D_m(θ)` for `m` consecutive RoPE positions:
equals `sin(m θ / 2) / (m sin(θ / 2))` when `sin(θ / 2) ≠ 0`, and its exact continuous limit
`cos((m - 1) θ / 2)` as `θ → 2 k π` when `0 < m` and `sin(θ / 2) = 0`. -/
noncomputable def dirichletFactor (m : ℕ) (θ : ℝ) : ℝ :=
  if Real.sin (θ / 2) = 0 then
    Real.cos (((m : ℝ) - 1) * θ / 2)
  else
    Real.sin ((m : ℝ) * θ / 2) / ((m : ℝ) * Real.sin (θ / 2))

/-- Exact telescoping cosine & sine averages over `m` consecutive angles `0, θ, ..., (m-1)θ`. -/
private theorem dirichlet_cos_sin_avg (m : ℕ) (hm : 0 < m) (θ : ℝ) :
    (∑ j : Fin m, Real.cos ((j : ℝ) * θ)) / (m : ℝ) =
      dirichletFactor m θ * Real.cos (((m : ℝ) - 1) * θ / 2) ∧
    (∑ j : Fin m, Real.sin ((j : ℝ) * θ)) / (m : ℝ) =
      dirichletFactor m θ * Real.sin (((m : ℝ) - 1) * θ / 2) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hm_ne : (m : ℝ) ≠ 0 := ne_of_gt hm_pos
  unfold dirichletFactor
  by_cases hs0 : Real.sin (θ / 2) = 0
  · simp only [hs0, ↓reduceIte]
    have hsinθ : Real.sin θ = 0 := by
      have h2 : θ = 2 * (θ / 2) := by ring
      rw [h2, Real.sin_two_mul, hs0]; ring
    have hcosθ : Real.cos θ = 1 := by
      have h2 : θ = 2 * (θ / 2) := by ring
      rw [h2, Real.cos_two_mul, show Real.cos (θ / 2) ^ 2 = 1 by
        nlinarith [Real.cos_sq_add_sin_sq (θ / 2), hs0]]
      ring
    have hj_cs : ∀ n : ℕ, Real.cos ((n : ℝ) * θ) = 1 ∧ Real.sin ((n : ℝ) * θ) = 0 := by
      intro n
      induction n with
      | zero => simp
      | succ n ih =>
        have hstep : ((n + 1 : ℕ) : ℝ) * θ = (n : ℝ) * θ + θ := by push_cast; ring
        rw [hstep, Real.cos_add, Real.sin_add, ih.1, ih.2, hcosθ, hsinθ]
        constructor <;> ring
    have hhalf_sq : Real.cos (((m : ℝ) - 1) * θ / 2) ^ 2 = 1 ∧
        Real.sin (((m : ℝ) - 1) * θ / 2) = 0 := by
      have hmul : ∀ n : ℕ, Real.sin ((n : ℝ) * (θ / 2)) = 0 := by
        intro n
        induction n with
        | zero => simp
        | succ n ih =>
          have hstep : ((n + 1 : ℕ) : ℝ) * (θ / 2) = (n : ℝ) * (θ / 2) + θ / 2 := by
            push_cast; ring
          rw [hstep, Real.sin_add, ih, hs0]; ring
      have hm1 : ((m : ℝ) - 1) * θ / 2 = ((m - 1 : ℕ) : ℝ) * (θ / 2) := by
        rw [Nat.cast_sub (Nat.succ_le_of_lt hm)]; push_cast; ring
      rw [hm1]
      have hs := hmul (m - 1)
      exact ⟨by nlinarith [Real.cos_sq_add_sin_sq (((m - 1 : ℕ) : ℝ) * (θ / 2)), hs], hs⟩
    constructor
    · have hsum : ∑ j : Fin m, Real.cos ((j : ℝ) * θ) = (m : ℝ) := by
        calc ∑ j : Fin m, Real.cos ((j : ℝ) * θ)
            = ∑ _j : Fin m, (1 : ℝ) := Finset.sum_congr rfl (fun j _ => (hj_cs j.val).1)
          _ = (m : ℝ) := by simp
      rw [hsum, div_self hm_ne]
      nlinarith [hhalf_sq.1]
    · have hsum : ∑ j : Fin m, Real.sin ((j : ℝ) * θ) = 0 := by
        calc ∑ j : Fin m, Real.sin ((j : ℝ) * θ)
            = ∑ _j : Fin m, (0 : ℝ) := Finset.sum_congr rfl (fun j _ => (hj_cs j.val).2)
          _ = 0 := by simp
      rw [hsum, zero_div, hhalf_sq.2, mul_zero]
  · simp only [hs0, ↓reduceIte]
    -- Telescoping sums over `Finset.range m`
    have htel_cos : ∀ n : ℕ,
        2 * Real.sin (θ / 2) * (∑ j ∈ Finset.range n, Real.cos ((j : ℝ) * θ)) =
          Real.sin (((n : ℝ) - 1 / 2) * θ) - Real.sin (-(θ / 2)) := by
      intro n
      induction n with
      | zero => simp; ring_nf
      | succ n ih =>
        rw [Finset.sum_range_succ, mul_add, ih]
        have hstep :
            2 * Real.sin (θ / 2) * Real.cos ((n : ℝ) * θ) =
              Real.sin ((((n + 1 : ℕ) : ℝ) - 1 / 2) * θ) - Real.sin (((n : ℝ) - 1 / 2) * θ) := by
          have ha : (((n + 1 : ℕ) : ℝ) - 1 / 2) * θ = (n : ℝ) * θ + θ / 2 := by push_cast; ring
          have hb : ((n : ℝ) - 1 / 2) * θ = (n : ℝ) * θ - θ / 2 := by ring
          rw [ha, hb, Real.sin_add, Real.sin_sub]
          ring
        linarith
    have htel_sin : ∀ n : ℕ,
        2 * Real.sin (θ / 2) * (∑ j ∈ Finset.range n, Real.sin ((j : ℝ) * θ)) =
          Real.cos (-(θ / 2)) - Real.cos (((n : ℝ) - 1 / 2) * θ) := by
      intro n
      induction n with
      | zero => simp; ring_nf
      | succ n ih =>
        rw [Finset.sum_range_succ, mul_add, ih]
        have hstep :
            2 * Real.sin (θ / 2) * Real.sin ((n : ℝ) * θ) =
              Real.cos (((n : ℝ) - 1 / 2) * θ) - Real.cos ((((n + 1 : ℕ) : ℝ) - 1 / 2) * θ) := by
          have ha : (((n + 1 : ℕ) : ℝ) - 1 / 2) * θ = (n : ℝ) * θ + θ / 2 := by push_cast; ring
          have hb : ((n : ℝ) - 1 / 2) * θ = (n : ℝ) * θ - θ / 2 := by ring
          rw [ha, hb, Real.cos_add, Real.cos_sub]
          ring
        linarith
    have hsum_fin_cos : ∑ j : Fin m, Real.cos ((j : ℝ) * θ) =
        ∑ j ∈ Finset.range m, Real.cos ((j : ℝ) * θ) :=
      Fin.sum_univ_eq_sum_range (fun j : ℕ => Real.cos ((j : ℝ) * θ)) m
    have hsum_fin_sin : ∑ j : Fin m, Real.sin ((j : ℝ) * θ) =
        ∑ j ∈ Finset.range m, Real.sin ((j : ℝ) * θ) :=
      Fin.sum_univ_eq_sum_range (fun j : ℕ => Real.sin ((j : ℝ) * θ)) m
    have hprod_cos :
        Real.sin (((m : ℝ) - 1 / 2) * θ) - Real.sin (-(θ / 2)) =
          2 * Real.sin ((m : ℝ) * θ / 2) * Real.cos (((m : ℝ) - 1) * θ / 2) := by
      have ha : ((m : ℝ) - 1 / 2) * θ = ((m : ℝ) - 1) * θ / 2 + (m : ℝ) * θ / 2 := by ring
      have hb : -(θ / 2) = ((m : ℝ) - 1) * θ / 2 - (m : ℝ) * θ / 2 := by ring
      rw [ha, hb, Real.sin_add, Real.sin_sub]
      ring
    have hprod_sin :
        Real.cos (-(θ / 2)) - Real.cos (((m : ℝ) - 1 / 2) * θ) =
          2 * Real.sin ((m : ℝ) * θ / 2) * Real.sin (((m : ℝ) - 1) * θ / 2) := by
      have ha : ((m : ℝ) - 1 / 2) * θ = ((m : ℝ) - 1) * θ / 2 + (m : ℝ) * θ / 2 := by ring
      have hb : -(θ / 2) = ((m : ℝ) - 1) * θ / 2 - (m : ℝ) * θ / 2 := by ring
      rw [ha, hb, Real.cos_add, Real.cos_sub]
      ring
    constructor
    · rw [hsum_fin_cos]
      have h1 := (htel_cos m).trans hprod_cos
      have hmul_ne : (m : ℝ) * Real.sin (θ / 2) ≠ 0 := mul_ne_zero hm_ne hs0
      rw [div_mul_eq_mul_div, div_eq_div_iff hm_ne hmul_ne]
      linear_combination ((m : ℝ) / 2) * h1
    · rw [hsum_fin_sin]
      have h1 := (htel_sin m).trans hprod_sin
      have hmul_ne : (m : ℝ) * Real.sin (θ / 2) ≠ 0 := mul_ne_zero hm_ne hs0
      rw [div_mul_eq_mul_div, div_eq_div_iff hm_ne hmul_ne]
      linear_combination ((m : ℝ) / 2) * h1

/-- **Exact Consecutive-Position Dirichlet RoPE Centroid, Radius & RMS Dispersion
(`rope_dirichlet_centroid_and_rms`):**
For an equally weighted page of `m > 0` consecutive RoPE positions `0, θ, ..., (m - 1) θ` with
constant band content `z : ℝ × ℝ`:
1. Exact centroid: `k̄ = D_m(θ) · R(((m - 1) / 2) θ) z`.
2. Exact squared distance of record `j` from `k̄`:
   `‖R(j θ) z - k̄‖² = (1 + D_m(θ)² - 2 D_m(θ) cos((j - (m - 1) / 2) θ)) ‖z‖²`.
3. Exact page RMS phase dispersion:
   `(1 / m) ∑_{j < m} ‖R(j θ) z - k̄‖² = (1 - D_m(θ)²) ‖z‖²`. -/
theorem rope_dirichlet_centroid_and_rms (m : ℕ) (hm : 0 < m) (θ : ℝ) (z : ℝ × ℝ) :
    let k : Fin m → ℝ × ℝ := fun j => rotAngle ((j : ℝ) * θ) z
    let kBar : ℝ × ℝ := ((∑ j : Fin m, (k j).1) / (m : ℝ), (∑ j : Fin m, (k j).2) / (m : ℝ))
    let α : ℝ := ((m : ℝ) - 1) * θ / 2
    let D : ℝ := dirichletFactor m θ
    kBar = pairSmul D (rotAngle α z) ∧
    (∀ j : Fin m,
      pairNormSq (pairSub (k j) kBar) =
        (1 + D ^ 2 - 2 * D * Real.cos (((j : ℝ) - ((m : ℝ) - 1) / 2) * θ)) * pairNormSq z) ∧
    (∑ j : Fin m, pairNormSq (pairSub (k j) kBar)) / (m : ℝ) =
      (1 - D ^ 2) * pairNormSq z := by
  intro k kBar α D
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hm_ne : (m : ℝ) ≠ 0 := ne_of_gt hm_pos
  obtain ⟨hcos_avg, hsin_avg⟩ := dirichlet_cos_sin_avg m hm θ
  have hkBar : kBar = pairSmul D (rotAngle α z) := by
    apply Prod.ext
    · simp only [kBar, k, pairSmul, rotAngle, rot2D]
      have h1 : (∑ j : Fin m, (Real.cos ((j : ℝ) * θ) * z.1 - Real.sin ((j : ℝ) * θ) * z.2)) / (m : ℝ) =
          ((∑ j : Fin m, Real.cos ((j : ℝ) * θ)) / (m : ℝ)) * z.1 -
          ((∑ j : Fin m, Real.sin ((j : ℝ) * θ)) / (m : ℝ)) * z.2 := by
        rw [Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul, sub_div]
        ring
      rw [h1, hcos_avg, hsin_avg]
      dsimp only [D, α]; ring
    · simp only [kBar, k, pairSmul, rotAngle, rot2D]
      have h2 : (∑ j : Fin m, (Real.sin ((j : ℝ) * θ) * z.1 + Real.cos ((j : ℝ) * θ) * z.2)) / (m : ℝ) =
          ((∑ j : Fin m, Real.sin ((j : ℝ) * θ)) / (m : ℝ)) * z.1 +
          ((∑ j : Fin m, Real.cos ((j : ℝ) * θ)) / (m : ℝ)) * z.2 := by
        rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul, add_div]
        ring
      rw [h2, hcos_avg, hsin_avg]
      dsimp only [D, α]; ring
  have hdist : ∀ j : Fin m,
      pairNormSq (pairSub (k j) kBar) =
        (1 + D ^ 2 - 2 * D * Real.cos (((j : ℝ) - ((m : ℝ) - 1) / 2) * θ)) * pairNormSq z := by
    intro j
    rw [hkBar]
    unfold pairNormSq pairSub pairSmul
    have hdiff : ((j : ℝ) - ((m : ℝ) - 1) / 2) * θ = (j : ℝ) * θ - α := by dsimp only [α]; ring
    rw [hdiff, Real.cos_sub]
    dsimp only [k, rotAngle, rot2D]
    have hc1 := Real.cos_sq_add_sin_sq ((j : ℝ) * θ)
    have hc2 := Real.cos_sq_add_sin_sq α
    calc (Real.cos ((j : ℝ) * θ) * z.1 - Real.sin ((j : ℝ) * θ) * z.2 -
            D * (Real.cos α * z.1 - Real.sin α * z.2)) ^ 2 +
          (Real.sin ((j : ℝ) * θ) * z.1 + Real.cos ((j : ℝ) * θ) * z.2 -
            D * (Real.sin α * z.1 + Real.cos α * z.2)) ^ 2
        = ((Real.cos ((j : ℝ) * θ) ^ 2 + Real.sin ((j : ℝ) * θ) ^ 2) +
            D ^ 2 * (Real.cos α ^ 2 + Real.sin α ^ 2) -
            2 * D * (Real.cos ((j : ℝ) * θ) * Real.cos α + Real.sin ((j : ℝ) * θ) * Real.sin α)) *
            (z.1 ^ 2 + z.2 ^ 2) := by ring
      _ = (1 + D ^ 2 - 2 * D * (Real.cos ((j : ℝ) * θ) * Real.cos α +
            Real.sin ((j : ℝ) * θ) * Real.sin α)) * (z.1 ^ 2 + z.2 ^ 2) := by rw [hc1, hc2]; ring
  have hrms : (∑ j : Fin m, pairNormSq (pairSub (k j) kBar)) / (m : ℝ) =
      (1 - D ^ 2) * pairNormSq z := by
    have hvar :
        ∑ j : Fin m, pairNormSq (pairSub (k j) kBar) =
          (∑ j : Fin m, pairNormSq (k j)) - (m : ℝ) * pairNormSq kBar := by
      have hexp : ∀ j : Fin m,
          pairNormSq (pairSub (k j) kBar) =
            pairNormSq (k j) - 2 * ((k j).1 * kBar.1 + (k j).2 * kBar.2) + pairNormSq kBar := by
        intro j; unfold pairNormSq pairSub; ring
      calc ∑ j : Fin m, pairNormSq (pairSub (k j) kBar)
          = ∑ j : Fin m, (pairNormSq (k j) - 2 * ((k j).1 * kBar.1 + (k j).2 * kBar.2) + pairNormSq kBar) :=
            Finset.sum_congr rfl (fun j _ => hexp j)
        _ = (∑ j : Fin m, pairNormSq (k j)) -
            2 * ((∑ j : Fin m, (k j).1) * kBar.1 + (∑ j : Fin m, (k j).2) * kBar.2) +
            (m : ℝ) * pairNormSq kBar := by
            simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
              ← Finset.sum_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        _ = (∑ j : Fin m, pairNormSq (k j)) - (m : ℝ) * pairNormSq kBar := by
            have hs1 : ∑ j : Fin m, (k j).1 = (m : ℝ) * kBar.1 := by
              dsimp only [kBar]; field_simp [hm_ne]
            have hs2 : ∑ j : Fin m, (k j).2 = (m : ℝ) * kBar.2 := by
              dsimp only [kBar]; field_simp [hm_ne]
            rw [hs1, hs2]
            unfold pairNormSq; ring
    have hsum_k : ∑ j : Fin m, pairNormSq (k j) = (m : ℝ) * pairNormSq z := by
      calc ∑ j : Fin m, pairNormSq (k j)
          = ∑ _j : Fin m, pairNormSq z := Finset.sum_congr rfl (fun j _ => pairNormSq_rotAngle _ z)
        _ = (m : ℝ) * pairNormSq z := by simp
    have hkBar_ns : pairNormSq kBar = D ^ 2 * pairNormSq z := by
      rw [hkBar]
      have hsmul : pairNormSq (pairSmul D (rotAngle α z)) = D ^ 2 * pairNormSq (rotAngle α z) := by
        unfold pairNormSq pairSmul; ring
      rw [hsmul, pairNormSq_rotAngle]
    rw [hvar, hsum_k, hkBar_ns]
    field_simp [hm_ne]
  exact ⟨hkBar, hdist, hrms⟩

/-- Omitted-page secant upper mass `U_D = ∑_{c ∈ omitted} W_c U_c(m_c)`. -/
noncomputable def omittedSecantMass {ι P : Type*} {dK dV : ℕ}
    (omitted : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (τ : ℝ) (q : Fin dK → ℝ) : ℝ :=
  ∑ c ∈ omitted,
    pageSecantZ (pageOf c) (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q

/-- Omitted-page box-free symmetric ball-only secant upper mass
`U_{D,ball} = ∑_{c ∈ omitted} W_c exp(m_c) cosh(Δ_c)`. -/
noncomputable def omittedBallSecantMass {ι P : Type*} {dK dV : ℕ}
    (omitted : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (τ : ℝ) (q : Fin dK → ℝ) : ℝ :=
  ∑ c ∈ omitted,
    pageSecantZ (pageOf c)
      (pageCentroidScore τ q (pageOf c) - pageBallDelta τ q (pageOf c))
      (pageCentroidScore τ q (pageOf c) + pageBallDelta τ q (pageOf c)) τ q

/-- **Mixed Low-Rank Secant + Remote-Tail Omission Certificate (`paged_mixed_secant_remote_cert`):**
Partition `pages` disjointly into:
- `opened` (evaluated exactly),
- `kept = (pages \ omitted) \ opened` (evaluated via low-rank secant moments `(B c, Af c)`), and
- `omitted` (completely omitted from retrieval evaluation).
Setting `y_mixed = secantLowRankPagedRetrieval (pages \ omitted) opened ...`,
`Z_{sec,keep} = secantPagedZ (pages \ omitted) opened ...`,
`L_keep = remoteOmitZLb pages opened omitted ...`, and `U_D = omittedSecantMass omitted ...`,
proves:
1. `0 < L_keep ≤ visibleDenseZ Rkeep ≤ Z_{sec,keep}` and `0 ≤ U_D`.
2. Exact mixed retrieval certificate:
   `‖y_mixed - y_dense(Rset)‖₂ ≤ (2 M_v E_{sec,K} + τ ‖q‖₂ E_{η,K}) / Z_{sec,keep} + 2 M_v U_D / (L_keep + U_D)`. -/
theorem paged_mixed_secant_remote_cert {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV r : ℕ} {Rset : Finset ι} {pages opened omitted : Finset P}
    {pageOf : P → SemanticPage ι dK dV}
    {B : P → Rect dV r} {Af : P → Rect dK r} {η : P → ℝ}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {u τ M_v : ℝ} (q : Fin dK → ℝ)
    (hpart : PagePartition Rset pages pageOf ω k v)
    (hopen_sub : opened ⊆ pages)
    (homit_sub : omitted ⊆ pages \ opened)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v)
    (hv : ∀ i ∈ Rset, Real.sqrt (normSq (v i)) ≤ M_v)
    (hspec : ∀ c ∈ (pages \ omitted) \ opened,
      opNormRect (pageCovRect (pageOf c) ω k v - B c * (Af c).transpose) ≤ η c) :
    let keepPages : Finset P := pages \ omitted
    let Rkeep : Finset ι := keepPages.biUnion (fun c => (pageOf c).members)
    let Z_sec_keep : ℝ := secantPagedZ keepPages opened pageOf ω k u τ q
    let L_keep : ℝ := remoteOmitZLb pages opened omitted pageOf u τ q ω k
    let U_D : ℝ := omittedSecantMass omitted pageOf τ q
    0 < L_keep ∧
    L_keep ≤ visibleDenseZ Rkeep u ω (fun i => τ * vecDot q (k i)) ∧
    visibleDenseZ Rkeep u ω (fun i => τ * vecDot q (k i)) ≤ Z_sec_keep ∧
    0 ≤ U_D ∧
    Real.sqrt (normSq (vecSub
      (secantLowRankPagedRetrieval keepPages opened pageOf B Af ω k v u τ q)
      (visibleDenseRetrieval Rset u ω (fun i => τ * vecDot q (k i)) v))) ≤
      (2 * M_v * pagedSecantTail keepPages opened pageOf τ q +
        τ * Real.sqrt (normSq q) * secantLowRankSpecTail keepPages opened pageOf η τ q) /
        Z_sec_keep +
      2 * M_v * U_D / (L_keep + U_D) := by
  intro keepPages Rkeep Z_sec_keep L_keep U_D
  have homit_pages : omitted ⊆ pages := homit_sub.trans Finset.sdiff_subset
  have hopen_keep : opened ⊆ keepPages := by
    intro c hc
    refine Finset.mem_sdiff.mpr ⟨hopen_sub hc, ?_⟩
    intro hco
    exact (Finset.mem_sdiff.mp (homit_sub hco)).2 hc
  have hkeep_sdiff_open : keepPages \ opened = (pages \ opened) \ omitted := by
    ext c; simp only [keepPages, Finset.mem_sdiff]; tauto
  have hpages_sdiff_keep : pages \ keepPages = omitted := by
    ext c
    simp only [keepPages, Finset.mem_sdiff]
    constructor
    · rintro ⟨hc, hnot⟩
      by_contra hno
      exact hnot ⟨hc, hno⟩
    · intro hco
      exact ⟨homit_pages hco, fun h => h.2 hco⟩
  -- Build restricted partition on `Rkeep = keepPages.biUnion members`
  have hRkeep_sub : Rkeep ⊆ Rset := by
    intro i hi
    rw [← hpart.cover]
    obtain ⟨c, hc, hic⟩ := Finset.mem_biUnion.mp hi
    exact Finset.mem_biUnion.mpr ⟨c, Finset.sdiff_subset hc, hic⟩
  have hpart_keep : PagePartition Rkeep keepPages pageOf ω k v :=
    { valid := fun c hc => hpart.valid c (Finset.sdiff_subset hc)
      disjoint := hpart.disjoint.subset (by intro c hc; exact Finset.sdiff_subset hc)
      cover := rfl }
  -- Step 1: Secant low-rank bound on `keepPages`
  set Δ_max : ℝ := ∑ c ∈ keepPages \ opened, τ * Real.sqrt (normSq q) * (pageOf c).ballRadius
  have hΔ_nn : ∀ c ∈ keepPages \ opened, 0 ≤ τ * Real.sqrt (normSq q) * (pageOf c).ballRadius := by
    intro c hc
    exact mul_nonneg (mul_nonneg hτ (Real.sqrt_nonneg _))
      (hpart_keep.valid c (Finset.sdiff_subset hc)).R_nonneg
  have hΔmax_nn : 0 ≤ Δ_max := Finset.sum_nonneg hΔ_nn
  have hΔ_bound : ∀ c ∈ keepPages \ opened,
      τ * Real.sqrt (normSq q) * (pageOf c).ballRadius ≤ Δ_max := fun c hc =>
    Finset.single_le_sum hΔ_nn hc
  have hsec := paged_secantLowRank_retrieval_cert q hpart_keep hopen_keep hu hτ hMv hΔmax_nn
    (fun i hi => hv i (hRkeep_sub hi)) hspec hΔ_bound
  -- Step 2: Opened-only remote-tail omission comparing `Rkeep` vs `Rset`
  have hv_sq : ∀ i ∈ Rset, normSq (v i) ≤ M_v ^ 2 := by
    intro i hi
    have h1 := hv i hi
    have h2 := pow_le_pow_left₀ (Real.sqrt_nonneg _) h1 2
    rwa [Real.sq_sqrt (normSq_nonneg (v i))] at h2
  have homit := paged_remoteTail_omission_openedOnly_cert (q := q) hpart
    (Finset.sdiff_subset : keepPages ⊆ pages) hu hτ hMv hv_sq
  -- Identify `remoteOmitPagedZ` / `remoteOmitPagedRetrieval` with `visibleDenseZ` / `visibleDenseRetrieval` on `Rkeep`
  have hZkeep_eq :
      remoteOmitPagedZ pages keepPages (pages \ keepPages) pageOf u τ q ω k =
        visibleDenseZ Rkeep u ω (fun i => τ * vecDot q (k i)) := by
    unfold remoteOmitPagedZ visibleDenseZ
    rw [Finset.sdiff_self, Finset.sum_empty, add_zero]
    have hbi := Finset.sum_biUnion hpart_keep.disjoint
      (f := fun i => ω i * Real.exp (τ * vecDot q (k i)))
    rw [← hbi]
  have hykeep_eq :
      remoteOmitPagedRetrieval pages keepPages (pages \ keepPages) pageOf u τ q ω k v =
        visibleDenseRetrieval Rkeep u ω (fun i => τ * vecDot q (k i)) v := by
    funext r
    unfold remoteOmitPagedRetrieval visibleDenseRetrieval
    rw [hZkeep_eq, Finset.sdiff_self, Finset.sum_empty, add_zero]
    have hbi := Finset.sum_biUnion hpart_keep.disjoint
      (f := fun i => ω i * Real.exp (τ * vecDot q (k i)) * v i r)
    rw [← hbi]
  -- Show `0 < L_keep ≤ Z_keep ≤ Z_sec_keep`
  have hL_pos : 0 < L_keep := by
    dsimp only [L_keep, remoteOmitZLb]
    have h1 : 0 ≤ ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) :=
      Finset.sum_nonneg (fun c hc => Finset.sum_nonneg (fun j hj =>
        mul_nonneg (le_of_lt ((hpart.valid c (hopen_sub hc)).prior_pos j hj))
          (le_of_lt (Real.exp_pos _))))
    have h2 : 0 ≤ ∑ c ∈ (pages \ opened) \ omitted,
        (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c)) :=
      Finset.sum_nonneg (fun c hc =>
        mul_nonneg (le_of_lt (hpart.valid c (Finset.sdiff_subset (Finset.sdiff_subset hc))).W_pos)
          (le_of_lt (Real.exp_pos _)))
    linarith
  have hL_le_Zkeep : L_keep ≤ visibleDenseZ Rkeep u ω (fun i => τ * vecDot q (k i)) := by
    dsimp only [L_keep, remoteOmitZLb]
    rw [← hkeep_sdiff_open]
    unfold visibleDenseZ
    have hsplit :
        ∑ j ∈ Rkeep, ω j * Real.exp (τ * vecDot q (k j)) =
          (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j))) +
          (∑ c ∈ keepPages \ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j))) := by
      dsimp only [Rkeep]
      rw [Finset.sum_biUnion hpart_keep.disjoint, ← Finset.sum_sdiff hopen_keep, add_comm]
    rw [hsplit, ← add_assoc]
    refine add_le_add le_rfl (Finset.sum_le_sum (fun c hc => ?_))
    have hval := hpart_keep.valid c (Finset.sdiff_subset hc)
    have hbr : ∀ i ∈ (pageOf c).members,
        pageScoreLo τ q (pageOf c) ≤ τ * vecDot q (k i) ∧
        τ * vecDot q (k i) ≤ pageScoreHi τ q (pageOf c) :=
      fun i hi => page_score_in_interval hval hτ q hi
    have hv_c : ∀ i ∈ (pageOf c).members, Real.sqrt (normSq (v i)) ≤ M_v :=
      fun i hi => hv i (hRkeep_sub (Finset.mem_biUnion.mpr ⟨c, Finset.sdiff_subset hc, hi⟩))
    exact (page_secantApprox_cert q hval hMv hbr hv_c).2.2.1.1
  have hUD_nn : 0 ≤ U_D := by
    dsimp only [U_D, omittedSecantMass]
    refine Finset.sum_nonneg (fun c hc => ?_)
    have hval := hpart.valid c (homit_pages hc)
    have hbr : ∀ i ∈ (pageOf c).members,
        pageScoreLo τ q (pageOf c) ≤ τ * vecDot q (k i) ∧
        τ * vecDot q (k i) ≤ pageScoreHi τ q (pageOf c) :=
      fun i hi => page_score_in_interval hval hτ q hi
    have hv_c : ∀ i ∈ (pageOf c).members, Real.sqrt (normSq (v i)) ≤ M_v :=
      fun i hi => hv i (by rw [← hpart.cover]; exact Finset.mem_biUnion.mpr ⟨c, homit_pages hc, hi⟩)
    have hZ_ge := (page_secantApprox_cert q hval hMv hbr hv_c).2.2.1.1
    have hZ_le := (page_secantApprox_cert q hval hMv hbr hv_c).2.2.1.2.1
    have h0 : 0 ≤ (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c)) :=
      mul_nonneg (le_of_lt hval.W_pos) (le_of_lt (Real.exp_pos _))
    linarith
  -- Step 3: Monotonicity `U_D / (Z_keep + U_D) ≤ U_D / (L_keep + U_D)` + triangle inequality
  have homit_bound :
      Real.sqrt (normSq (vecSub
        (visibleDenseRetrieval Rkeep u ω (fun i => τ * vecDot q (k i)) v)
        (visibleDenseRetrieval Rset u ω (fun i => τ * vecDot q (k i)) v))) ≤
        2 * M_v * U_D / (L_keep + U_D) := by
    have h1 := homit.2.2.1
    rw [hykeep_eq, hZkeep_eq, hpages_sdiff_keep] at h1
    change Real.sqrt (normSq (vecSub _ _)) ≤
      2 * M_v * U_D / (visibleDenseZ Rkeep u ω (fun i => τ * vecDot q (k i)) + U_D) at h1
    have hden_le : L_keep + U_D ≤ visibleDenseZ Rkeep u ω (fun i => τ * vecDot q (k i)) + U_D :=
      add_le_add hL_le_Zkeep le_rfl
    have hmono :
        2 * M_v * U_D / (visibleDenseZ Rkeep u ω (fun i => τ * vecDot q (k i)) + U_D) ≤
          2 * M_v * U_D / (L_keep + U_D) :=
      div_le_div_of_nonneg_left (mul_nonneg (by linarith) hUD_nn) (by linarith) hden_le
    exact h1.trans hmono
  have htri := sqrt_normSq_sub_triangle
    (secantLowRankPagedRetrieval keepPages opened pageOf B Af ω k v u τ q)
    (visibleDenseRetrieval Rkeep u ω (fun i => τ * vecDot q (k i)) v)
    (visibleDenseRetrieval Rset u ω (fun i => τ * vecDot q (k i)) v)
  exact ⟨hL_pos, hL_le_Zkeep, hsec.2.1, hUD_nn, htri.trans (add_le_add hsec.2.2.2.2.1 homit_bound)⟩

/-- **Box-Free Ball-Only Mixed Secant + Remote Omission Corollary
(`paged_ball_mixed_secant_remote_cert`):**
Same disjoint `(opened, kept, omitted)` composition using ONLY Part IV's box-free symmetric
ball-only secant retrieval `ballSecantLowRankPagedRetrieval` (zero reads of `kLo, kHi`),
exporting the full denominator chain `0 < L_keep ≤ visibleDenseZ Rkeep ≤ Z_{ball,keep}`. -/
theorem paged_ball_mixed_secant_remote_cert {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV r : ℕ} {Rset : Finset ι} {pages opened omitted : Finset P}
    {pageOf : P → SemanticPage ι dK dV}
    {B : P → Rect dV r} {Af : P → Rect dK r} {η : P → ℝ}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {u τ M_v : ℝ} (q : Fin dK → ℝ)
    (hpart : PagePartition Rset pages pageOf ω k v)
    (hopen_sub : opened ⊆ pages)
    (homit_sub : omitted ⊆ pages \ opened)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v)
    (hv : ∀ i ∈ Rset, Real.sqrt (normSq (v i)) ≤ M_v)
    (hspec : ∀ c ∈ (pages \ omitted) \ opened,
      opNormRect (pageCovRect (pageOf c) ω k v - B c * (Af c).transpose) ≤ η c) :
    let keepPages : Finset P := pages \ omitted
    let Rkeep : Finset ι := keepPages.biUnion (fun c => (pageOf c).members)
    let Z_ball_keep : ℝ := ballSecantPagedZ keepPages opened pageOf ω k u τ q
    let L_keep : ℝ := remoteOmitZLb pages opened omitted pageOf u τ q ω k
    let U_D_ball : ℝ := omittedBallSecantMass omitted pageOf τ q
    0 < L_keep ∧
    L_keep ≤ visibleDenseZ Rkeep u ω (fun i => τ * vecDot q (k i)) ∧
    visibleDenseZ Rkeep u ω (fun i => τ * vecDot q (k i)) ≤ Z_ball_keep ∧
    0 ≤ U_D_ball ∧
    Real.sqrt (normSq (vecSub
      (ballSecantLowRankPagedRetrieval keepPages opened pageOf B Af ω k v u τ q)
      (visibleDenseRetrieval Rset u ω (fun i => τ * vecDot q (k i)) v))) ≤
      (2 * M_v * lowRankPagedCoshTail keepPages opened pageOf τ q +
        τ * Real.sqrt (normSq q) * ballSecantLowRankSpecTail keepPages opened pageOf η τ q) /
        Z_ball_keep +
      2 * M_v * U_D_ball / (L_keep + U_D_ball) := by
  intro keepPages Rkeep Z_ball_keep L_keep U_D_ball
  have homit_pages : omitted ⊆ pages := homit_sub.trans Finset.sdiff_subset
  have hopen_keep : opened ⊆ keepPages := by
    intro c hc
    refine Finset.mem_sdiff.mpr ⟨hopen_sub hc, ?_⟩
    intro hco
    exact (Finset.mem_sdiff.mp (homit_sub hco)).2 hc
  have hpages_sdiff_keep : pages \ keepPages = omitted := by
    ext c
    simp only [keepPages, Finset.mem_sdiff]
    constructor
    · rintro ⟨hc, hnot⟩
      by_contra hno; exact hnot ⟨hc, hno⟩
    · intro hco; exact ⟨homit_pages hco, fun h => h.2 hco⟩
  have hRkeep_sub : Rkeep ⊆ Rset := by
    intro i hi
    rw [← hpart.cover]
    obtain ⟨c, hc, hic⟩ := Finset.mem_biUnion.mp hi
    exact Finset.mem_biUnion.mpr ⟨c, Finset.sdiff_subset hc, hic⟩
  have hpart_keep : PagePartition Rkeep keepPages pageOf ω k v :=
    { valid := fun c hc => hpart.valid c (Finset.sdiff_subset hc)
      disjoint := hpart.disjoint.subset (by intro c hc; exact Finset.sdiff_subset hc)
      cover := rfl }
  set Δ_max : ℝ := ∑ c ∈ keepPages \ opened, τ * Real.sqrt (normSq q) * (pageOf c).ballRadius
  have hΔ_nn : ∀ c ∈ keepPages \ opened, 0 ≤ τ * Real.sqrt (normSq q) * (pageOf c).ballRadius :=
    fun c hc => mul_nonneg (mul_nonneg hτ (Real.sqrt_nonneg _))
      (hpart_keep.valid c (Finset.sdiff_subset hc)).R_nonneg
  have hball := paged_ballSecantLowRank_retrieval_cert q hpart_keep hopen_keep hu hτ hMv
    (Finset.sum_nonneg hΔ_nn) (fun i hi => hv i (hRkeep_sub hi)) hspec
    (fun c hc => Finset.single_le_sum hΔ_nn hc)
  -- Compare `U_D ≤ U_D_ball` by `secantChord_mono_interval`
  have hUD_le_ball : omittedSecantMass omitted pageOf τ q ≤ U_D_ball := by
    dsimp only [omittedSecantMass, U_D_ball, omittedBallSecantMass, pageSecantZ]
    refine Finset.sum_le_sum (fun c hc => ?_)
    have hval := hpart.valid c (homit_pages hc)
    set p := pageOf c
    set m_c := pageCentroidScore τ q p
    set Δ := pageBallDelta τ q p
    have hbr : ∀ i ∈ p.members,
        pageScoreLo τ q p ≤ τ * vecDot q (k i) ∧ τ * vecDot q (k i) ≤ pageScoreHi τ q p :=
      fun i hi => page_score_in_interval hval hτ q hi
    have hm_lo : pageScoreLo τ q p ≤ m_c := by
      have havg := pageCentroidScore_weighted_avg hval τ q
      have hge : p.W * pageScoreLo τ q p ≤ p.W * m_c := by
        rw [havg, hval.W_eq, Finset.sum_mul]
        exact Finset.sum_le_sum (fun i hi =>
          mul_le_mul_of_nonneg_left (hbr i hi).1 (le_of_lt (hval.prior_pos i hi)))
      exact le_of_mul_le_mul_left hge hval.W_pos
    have hm_hi : m_c ≤ pageScoreHi τ q p := by
      have havg := pageCentroidScore_weighted_avg hval τ q
      have hle : p.W * m_c ≤ p.W * pageScoreHi τ q p := by
        rw [havg, hval.W_eq, Finset.sum_mul]
        exact Finset.sum_le_sum (fun i hi =>
          mul_le_mul_of_nonneg_left (hbr i hi).2 (le_of_lt (hval.prior_pos i hi)))
      exact le_of_mul_le_mul_left hle hval.W_pos
    have hlo_ge : m_c - Δ ≤ pageScoreLo τ q p := le_max_right _ _
    have hhi_le : pageScoreHi τ q p ≤ m_c + Δ := min_le_right _ _
    have hmono := secantChord_mono_interval hlo_ge hm_lo hm_hi hhi_le
    exact mul_le_mul_of_nonneg_left hmono (le_of_lt hval.W_pos)
  -- Reuse `paged_mixed_secant_remote_cert`'s `L_keep` bounds and omission mass nonnegativity
  have hmixed := paged_mixed_secant_remote_cert q hpart hopen_sub homit_sub hu hτ hMv hv hspec
  have hL_pos : 0 < L_keep := hmixed.1
  have hL_le_Zkeep : L_keep ≤ visibleDenseZ Rkeep u ω (fun i => τ * vecDot q (k i)) := hmixed.2.1
  have hUD_nn : 0 ≤ omittedSecantMass omitted pageOf τ q := hmixed.2.2.2.1
  have hUD_ball_nn : 0 ≤ U_D_ball := hUD_nn.trans hUD_le_ball
  -- Omission error `‖y_dense(Rkeep) - y_dense(Rset)‖₂ ≤ 2 M_v U_D_ball / (L_keep + U_D_ball)`
  have hv_sq : ∀ i ∈ Rset, normSq (v i) ≤ M_v ^ 2 := by
    intro i hi
    have h1 := hv i hi
    have h2 := pow_le_pow_left₀ (Real.sqrt_nonneg _) h1 2
    rwa [Real.sq_sqrt (normSq_nonneg (v i))] at h2
  have homit := paged_remoteTail_omission_openedOnly_cert (q := q) hpart
    (Finset.sdiff_subset : keepPages ⊆ pages) hu hτ hMv hv_sq
  have hZkeep_eq :
      remoteOmitPagedZ pages keepPages (pages \ keepPages) pageOf u τ q ω k =
        visibleDenseZ Rkeep u ω (fun i => τ * vecDot q (k i)) := by
    unfold remoteOmitPagedZ visibleDenseZ
    rw [Finset.sdiff_self, Finset.sum_empty, add_zero]
    rw [← Finset.sum_biUnion hpart_keep.disjoint (f := fun i => ω i * Real.exp (τ * vecDot q (k i)))]
  have hykeep_eq :
      remoteOmitPagedRetrieval pages keepPages (pages \ keepPages) pageOf u τ q ω k v =
        visibleDenseRetrieval Rkeep u ω (fun i => τ * vecDot q (k i)) v := by
    funext r
    unfold remoteOmitPagedRetrieval visibleDenseRetrieval
    rw [hZkeep_eq, Finset.sdiff_self, Finset.sum_empty, add_zero]
    rw [← Finset.sum_biUnion hpart_keep.disjoint
      (f := fun i => ω i * Real.exp (τ * vecDot q (k i)) * v i r)]
  have homit_bound :
      Real.sqrt (normSq (vecSub
        (visibleDenseRetrieval Rkeep u ω (fun i => τ * vecDot q (k i)) v)
        (visibleDenseRetrieval Rset u ω (fun i => τ * vecDot q (k i)) v))) ≤
        2 * M_v * U_D_ball / (L_keep + U_D_ball) := by
    have h1 := homit.2.2.1
    rw [hykeep_eq, hZkeep_eq, hpages_sdiff_keep] at h1
    set U_D := omittedSecantMass omitted pageOf τ q
    change Real.sqrt (normSq (vecSub _ _)) ≤
      2 * M_v * U_D / (visibleDenseZ Rkeep u ω (fun i => τ * vecDot q (k i)) + U_D) at h1
    have hstep1 :
        2 * M_v * U_D / (visibleDenseZ Rkeep u ω (fun i => τ * vecDot q (k i)) + U_D) ≤
          2 * M_v * U_D / (L_keep + U_D) :=
      div_le_div_of_nonneg_left (mul_nonneg (by linarith) hUD_nn) (by linarith)
        (add_le_add hL_le_Zkeep le_rfl)
    have hstep2 : 2 * M_v * U_D / (L_keep + U_D) ≤ 2 * M_v * U_D_ball / (L_keep + U_D_ball) := by
      have hd1 : 0 < L_keep + U_D := by linarith
      have hd2 : 0 < L_keep + U_D_ball := by linarith
      rw [div_le_div_iff₀ hd1 hd2]
      have hML : 0 ≤ 2 * M_v * L_keep := mul_nonneg (by linarith) (le_of_lt hL_pos)
      nlinarith [hML, hUD_le_ball]
    exact h1.trans (hstep1.trans hstep2)
  have htri := sqrt_normSq_sub_triangle
    (ballSecantLowRankPagedRetrieval keepPages opened pageOf B Af ω k v u τ q)
    (visibleDenseRetrieval Rkeep u ω (fun i => τ * vecDot q (k i)) v)
    (visibleDenseRetrieval Rset u ω (fun i => τ * vecDot q (k i)) v)
  exact ⟨hL_pos, hL_le_Zkeep, hball.2.1, hUD_ball_nn, htri.trans (add_le_add hball.2.2.1 homit_bound)⟩

/-- **Pulled-Back Single-Logit Sensitivity Certificate (`pulledBack_fusion_single_logit_cert`):**
For any vocabulary token `b : Fin V`, pulling `W_head`'s row `w_b` back through `W_outᵀ` as
`u_b = W_outᵀ w_b` yields the exact single-logit perturbation identity and certified `ℓ₁`/`ℓ₂`
bounds derived solely from `‖r - r̃‖₂ ≤ ε_r` and the local activation secant bounds `hσ`:
`|z b - z̃ b| ≤ min ((∑ j, |u_b j| * L j * ‖(W_in_r)_j‖₂) * ε_r) (‖u_b ⊙ L‖₂ * opNormRect W_in_r * ε_r)`. -/
theorem pulledBack_fusion_single_logit_cert {V dH dR dF : ℕ}
    (W_in_h : Rect dF dH) (W_in_r : Rect dF dR) (b_in : Fin dF → ℝ)
    (W_out : Rect dH dF) (W_head : Rect V dH) (b_head : Fin V → ℝ)
    (σ : ℝ → ℝ) (h : Fin dH → ℝ) (r rTilde : Fin dR → ℝ)
    (b : Fin V) (ε_r : ℝ) (L : Fin dF → ℝ)
    (hε : 0 ≤ ε_r)
    (hL_nn : ∀ j : Fin dF, 0 ≤ L j)
    (hr : Real.sqrt (normSq (vecSub r rTilde)) ≤ ε_r)
    (hσ : ∀ (j : Fin dF) (x : ℝ),
      |x - fusionPreAct W_in_h W_in_r b_in h rTilde j| ≤
        Real.sqrt (normSq (fun c => W_in_r j c)) * ε_r →
      |σ x - σ (fusionPreAct W_in_h W_in_r b_in h rTilde j)| ≤
        L j * |x - fusionPreAct W_in_h W_in_r b_in h rTilde j|) :
    let pre := fusionPreAct W_in_h W_in_r b_in h r
    let preTilde := fusionPreAct W_in_h W_in_r b_in h rTilde
    let z := lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h r)
    let zTilde := lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h rTilde)
    let uRow : Fin dF → ℝ := W_out.transpose.mulVec (fun i => W_head b i)
    let boundL1 := (∑ j : Fin dF, |uRow j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r
    let boundL2 := Real.sqrt (normSq (fun j => uRow j * L j)) * opNormRect W_in_r * ε_r
    z b - zTilde b = ∑ j : Fin dF, uRow j * (σ (pre j) - σ (preTilde j)) ∧
    |z b - zTilde b| ≤ boundL1 ∧
    |z b - zTilde b| ≤ boundL2 ∧
    |z b - zTilde b| ≤ min boundL1 boundL2 := by
  intro pre preTilde z zTilde uRow boundL1 boundL2
  let W_aux : Rect 2 dH := Matrix.of ![fun i => W_head b i, fun _ => 0]
  let b_aux : Fin 2 → ℝ := ![b_head b, 0]
  let L_max : ℝ := ∑ j : Fin dF, L j
  have hL_max : 0 ≤ L_max := Finset.sum_nonneg (fun j _ => hL_nn j)
  have hL_le : ∀ j : Fin dF, L j ≤ L_max := fun j =>
    Finset.single_le_sum (fun i _ => hL_nn i) (Finset.mem_univ j)
  have hpb := pulledBack_fusion_logit_pair_cert W_in_h W_in_r b_in W_out W_aux b_aux σ h
    r rTilde (0 : Fin 2) (1 : Fin 2) ε_r L_max L hε hL_nn hL_max hL_le hr hσ
  have hwDiff : (fun i => W_aux (0 : Fin 2) i - W_aux (1 : Fin 2) i) = (fun i => W_head b i) := by
    funext i; simp [W_aux]
  have hz0 : ∀ x : Fin dH → ℝ, lmLogits W_aux b_aux x (0 : Fin 2) = lmLogits W_head b_head x b := by
    intro x; unfold lmLogits; simp [W_aux, b_aux, Matrix.mulVec, dotProduct]
  have hz1 : ∀ x : Fin dH → ℝ, lmLogits W_aux b_aux x (1 : Fin 2) = 0 := by
    intro x; unfold lmLogits; simp [W_aux, b_aux, Matrix.mulVec, dotProduct]
  have hdiff_eq :
      (lmLogits W_aux b_aux (fusionHidden W_in_h W_in_r b_in W_out σ h r) 0 -
       lmLogits W_aux b_aux (fusionHidden W_in_h W_in_r b_in W_out σ h r) 1) -
      (lmLogits W_aux b_aux (fusionHidden W_in_h W_in_r b_in W_out σ h rTilde) 0 -
       lmLogits W_aux b_aux (fusionHidden W_in_h W_in_r b_in W_out σ h rTilde) 1) =
        z b - zTilde b := by
    rw [hz0, hz1, hz0, hz1]; dsimp only [z, zTilde]; ring
  have heq : z b - zTilde b = ∑ j : Fin dF, uRow j * (σ (pre j) - σ (preTilde j)) := by
    have h1 := hpb.2.1
    rw [hdiff_eq, hwDiff] at h1
    exact h1
  have hb1 : |z b - zTilde b| ≤ boundL1 := by
    have h1 := hpb.2.2.1
    rw [hdiff_eq, hwDiff] at h1
    exact h1
  have hb2 : |z b - zTilde b| ≤ boundL2 := by
    have h1 := hpb.2.2.2.1
    rw [hdiff_eq, hwDiff] at h1
    exact h1
  exact ⟨heq, hb1, hb2, le_min hb1 hb2⟩

/-- **Direct Bridge from Mixed Secant + Omission Retrieval into Part VI.3 Pulled-Back Output Logit
Certificates (`mixed_secant_remote_pulledBack_logit_cert`):**
Feeds `paged_mixed_secant_remote_cert` directly into `pulledBack_fusion_single_logit_cert`,
`pulledBack_fusion_logit_pair_cert`, `output_logit_top1_preserved`, and
`output_logit_ce_and_softmax_tv_cert` with ZERO external output-logit assumptions: the uniform
logit budget `ε_linf = max_{b : Fin V} singleBound b` is derived internally from `ε_r`, the fusion
weights `(W_in_r, W_out, W_head)`, and the local activation secant constants `L`. -/
theorem mixed_secant_remote_pulledBack_logit_cert {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {V dH dK dV dF r : ℕ} (hV : 0 < V)
    {Rset : Finset ι} {pages opened omitted : Finset P}
    {pageOf : P → SemanticPage ι dK dV}
    {B : P → Rect dV r} {Af : P → Rect dK r} {η : P → ℝ}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {u τ M_v : ℝ} (q : Fin dK → ℝ)
    (W_in_h : Rect dF dH) (W_in_r : Rect dF dV) (b_in : Fin dF → ℝ)
    (W_out : Rect dH dF) (W_head : Rect V dH) (b_head : Fin V → ℝ)
    (σ : ℝ → ℝ) (h : Fin dH → ℝ) (vStar : Fin V)
    (L : Fin dF → ℝ)
    (hpart : PagePartition Rset pages pageOf ω k v)
    (hopen_sub : opened ⊆ pages)
    (homit_sub : omitted ⊆ pages \ opened)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v)
    (hv : ∀ i ∈ Rset, Real.sqrt (normSq (v i)) ≤ M_v)
    (hspec : ∀ c ∈ (pages \ omitted) \ opened,
      opNormRect (pageCovRect (pageOf c) ω k v - B c * (Af c).transpose) ≤ η c)
    (hL_nn : ∀ j : Fin dF, 0 ≤ L j)
    (hσ : ∀ (j : Fin dF) (x : ℝ),
      let rTilde := secantLowRankPagedRetrieval (pages \ omitted) opened pageOf B Af ω k v u τ q
      let ε_r :=
        (2 * M_v * pagedSecantTail (pages \ omitted) opened pageOf τ q +
          τ * Real.sqrt (normSq q) * secantLowRankSpecTail (pages \ omitted) opened pageOf η τ q) /
          secantPagedZ (pages \ omitted) opened pageOf ω k u τ q +
        2 * M_v * omittedSecantMass omitted pageOf τ q /
          (remoteOmitZLb pages opened omitted pageOf u τ q ω k +
            omittedSecantMass omitted pageOf τ q)
      |x - fusionPreAct W_in_h W_in_r b_in h rTilde j| ≤
        Real.sqrt (normSq (fun c => W_in_r j c)) * ε_r →
      |σ x - σ (fusionPreAct W_in_h W_in_r b_in h rTilde j)| ≤
        L j * |x - fusionPreAct W_in_h W_in_r b_in h rTilde j|)
    (hmargin : ∀ b : Fin V, b ≠ vStar →
      let rTilde := secantLowRankPagedRetrieval (pages \ omitted) opened pageOf B Af ω k v u τ q
      let zTilde := lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h rTilde)
      let wDiff : Fin dH → ℝ := fun i => W_head vStar i - W_head b i
      let uVec : Fin dF → ℝ := W_out.transpose.mulVec wDiff
      let ε_r :=
        (2 * M_v * pagedSecantTail (pages \ omitted) opened pageOf τ q +
          τ * Real.sqrt (normSq q) * secantLowRankSpecTail (pages \ omitted) opened pageOf η τ q) /
          secantPagedZ (pages \ omitted) opened pageOf ω k u τ q +
        2 * M_v * omittedSecantMass omitted pageOf τ q /
          (remoteOmitZLb pages opened omitted pageOf u τ q ω k +
            omittedSecantMass omitted pageOf τ q)
      let boundL1 := (∑ j : Fin dF, |uVec j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r
      let boundL2 := Real.sqrt (normSq (fun j => uVec j * L j)) * opNormRect W_in_r * ε_r
      min boundL1 boundL2 < zTilde vStar - zTilde b) :
    let rDense := visibleDenseRetrieval Rset u ω (fun i => τ * vecDot q (k i)) v
    let rTilde := secantLowRankPagedRetrieval (pages \ omitted) opened pageOf B Af ω k v u τ q
    let zDense := lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h rDense)
    let zTilde := lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h rTilde)
    let ε_r :=
      (2 * M_v * pagedSecantTail (pages \ omitted) opened pageOf τ q +
        τ * Real.sqrt (normSq q) * secantLowRankSpecTail (pages \ omitted) opened pageOf η τ q) /
        secantPagedZ (pages \ omitted) opened pageOf ω k u τ q +
      2 * M_v * omittedSecantMass omitted pageOf τ q /
        (remoteOmitZLb pages opened omitted pageOf u τ q ω k +
          omittedSecantMass omitted pageOf τ q)
    let singleBound : Fin V → ℝ := fun b =>
      let uRow : Fin dF → ℝ := W_out.transpose.mulVec (fun i => W_head b i)
      min ((∑ j : Fin dF, |uRow j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r)
          (Real.sqrt (normSq (fun j => uRow j * L j)) * opNormRect W_in_r * ε_r)
    let ε_linf : ℝ := Finset.univ.sup' ⟨⟨0, hV⟩, Finset.mem_univ _⟩ singleBound
    (∀ b : Fin V, |zTilde b - zDense b| ≤ singleBound b) ∧
    (∀ b : Fin V, |zTilde b - zDense b| ≤ ε_linf) ∧
    (∀ b : Fin V, b ≠ vStar → zDense b < zDense vStar) ∧
    (∀ y : Fin V, |crossEntropy zTilde y - crossEntropy zDense y| ≤ 2 * ε_linf) ∧
    (∑ b : Fin V, |softmaxVec zTilde b - softmaxVec zDense b|) ≤
      2 * Real.tanh (ε_linf / 2) := by
  intro rDense rTilde zDense zTilde ε_r singleBound ε_linf
  have hmix := paged_mixed_secant_remote_cert q hpart hopen_sub homit_sub hu hτ hMv hv hspec
  have hsym : Real.sqrt (normSq (vecSub rDense rTilde)) =
      Real.sqrt (normSq (vecSub rTilde rDense)) := by
    congr 1; unfold normSq vecSub
    exact Finset.sum_congr rfl (fun j _ => by ring)
  have hr : Real.sqrt (normSq (vecSub rDense rTilde)) ≤ ε_r := by
    rw [hsym]; exact hmix.2.2.2.2
  have hε_r_nn : 0 ≤ ε_r := (Real.sqrt_nonneg _).trans hr
  have hsingle : ∀ b : Fin V, |zTilde b - zDense b| ≤ singleBound b := by
    intro b
    have hs := pulledBack_fusion_single_logit_cert W_in_h W_in_r b_in W_out W_head b_head σ h
      rDense rTilde b ε_r L hε_r_nn hL_nn hr hσ
    rw [abs_sub_comm]
    exact hs.2.2.2
  have hlinf : ∀ b : Fin V, |zTilde b - zDense b| ≤ ε_linf := fun b =>
    (hsingle b).trans (Finset.le_sup' singleBound (Finset.mem_univ b))
  have hε_linf_nn : 0 ≤ ε_linf := (abs_nonneg _).trans (hlinf ⟨0, hV⟩)
  let L_max : ℝ := ∑ j : Fin dF, L j
  have hL_max : 0 ≤ L_max := Finset.sum_nonneg (fun j _ => hL_nn j)
  have hL_le : ∀ j : Fin dF, L j ≤ L_max := fun j =>
    Finset.single_le_sum (fun i _ => hL_nn i) (Finset.mem_univ j)
  have htop1 : ∀ b : Fin V, b ≠ vStar → zDense b < zDense vStar := by
    refine output_logit_top1_preserved zDense zTilde vStar (fun b =>
      let wDiff : Fin dH → ℝ := fun i => W_head vStar i - W_head b i
      let uVec : Fin dF → ℝ := W_out.transpose.mulVec wDiff
      min ((∑ j : Fin dF, |uVec j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r)
          (Real.sqrt (normSq (fun j => uVec j * L j)) * opNormRect W_in_r * ε_r)) ?_ hmargin
    intro b _
    have hpb := pulledBack_fusion_logit_pair_cert W_in_h W_in_r b_in W_out W_head b_head σ h
      rDense rTilde vStar b ε_r L_max L hε_r_nn hL_nn hL_max hL_le hr hσ
    exact le_min hpb.2.2.1 hpb.2.2.2.1
  have hce_tv := output_logit_ce_and_softmax_tv_cert hV zDense zTilde hε_linf_nn hlinf
  exact ⟨hsingle, hlinf, htop1, hce_tv.2.1, hce_tv.2.2.1⟩

end AnchorRoPEAndMixedSecant

/-! ## §5. Hard Information-Theoretic Obstructions & Lower Bounds -/

section HardLowerBoundsAndObstructions

/-- Standard basis vector `e_c` in `Fin n → ℝ`. -/
def stdBasisVec {n : ℕ} (c : Fin n) : Fin n → ℝ :=
  fun j => if j = c then 1 else 0

/-- Every individual matrix entry is bounded in magnitude by `opNormRect A`. -/
theorem abs_entry_le_opNormRect {m n : ℕ} (A : Rect m n) (r : Fin m) (c : Fin n) :
    |A r c| ≤ opNormRect A := by
  have he_ns : normSq (stdBasisVec c) = 1 := by
    unfold normSq stdBasisVec
    rw [Finset.sum_eq_single c]
    · simp
    · intro j _ hj; simp [hj]
    · intro h; exact absurd (Finset.mem_univ c) h
  have hmv : A.mulVec (stdBasisVec c) r = A r c := by
    simp only [Matrix.mulVec, dotProduct, stdBasisVec]
    rw [Finset.sum_eq_single c]
    · simp
    · intro j _ hj; simp [hj]
    · intro h; exact absurd (Finset.mem_univ c) h
  have hcoord : |A.mulVec (stdBasisVec c) r| ≤ Real.sqrt (normSq (A.mulVec (stdBasisVec c))) := by
    rw [← Real.sqrt_sq_eq_abs]
    refine Real.sqrt_le_sqrt ?_
    exact Finset.single_le_sum (fun i _ => sq_nonneg (A.mulVec (stdBasisVec c) i)) (Finset.mem_univ r)
  have h := sqrt_normSq_mulVec_le_opNorm A (stdBasisVec c)
  rw [he_ns, Real.sqrt_one, mul_one] at h
  rw [← hmv]
  exact hcoord.trans h

/-- **Weight-Only Two-Support Minimax Lower Bound (`weightOnly_twoSupports_minimax`):**
Partition the `2 r` basis directions of `ℝ^{2r}` into two disjoint `r`-element supports `I1, I2`.
1. For EVERY rank-`≤ r` linear operator `B : Rect (2 * r) (2 * r)` (any data-free compressor),
   the worst-case squared reconstruction error over `{I1, I2}` is at least `r / 2` (and when
   `0 < r`, the worst-case average risk is at least `1 / 2`).
2. Knowing the active support (`Σ_1` or `Σ_2`) permits explicit rank-`≤ r` coordinate projectors
   `P1, P2` achieving exact `0` error on `I1` and `I2` respectively. -/
theorem weightOnly_twoSupports_minimax (r : ℕ) :
    let I1 : Finset (Fin (2 * r)) := Finset.univ.filter (fun i => i.val < r)
    let I2 : Finset (Fin (2 * r)) := Finset.univ.filter (fun i => r ≤ i.val)
    let P1 : Rect (2 * r) (2 * r) := Matrix.diagonal (fun i => if i.val < r then (1 : ℝ) else 0)
    let P2 : Rect (2 * r) (2 * r) := Matrix.diagonal (fun i => if r ≤ i.val then (1 : ℝ) else 0)
    I1.card = r ∧ I2.card = r ∧ Disjoint I1 I2 ∧ I1 ∪ I2 = Finset.univ ∧
    (∀ B : Rect (2 * r) (2 * r), B.rank ≤ r →
      (r : ℝ) ≤ (∑ i ∈ I1, normSq (((1 : Rect (2 * r) (2 * r)) - B).mulVec (stdBasisVec i))) +
        (∑ i ∈ I2, normSq (((1 : Rect (2 * r) (2 * r)) - B).mulVec (stdBasisVec i))) ∧
      (r : ℝ) / 2 ≤
        max (∑ i ∈ I1, normSq (((1 : Rect (2 * r) (2 * r)) - B).mulVec (stdBasisVec i)))
            (∑ i ∈ I2, normSq (((1 : Rect (2 * r) (2 * r)) - B).mulVec (stdBasisVec i))) ∧
      (0 < r →
        (1 : ℝ) / 2 ≤
          max ((∑ i ∈ I1, normSq (((1 : Rect (2 * r) (2 * r)) - B).mulVec (stdBasisVec i))) / (r : ℝ))
              ((∑ i ∈ I2, normSq (((1 : Rect (2 * r) (2 * r)) - B).mulVec (stdBasisVec i))) / (r : ℝ)))) ∧
    (P1.rank ≤ r ∧
      (∑ i ∈ I1, normSq (((1 : Rect (2 * r) (2 * r)) - P1).mulVec (stdBasisVec i))) = 0) ∧
    (P2.rank ≤ r ∧
      (∑ i ∈ I2, normSq (((1 : Rect (2 * r) (2 * r)) - P2).mulVec (stdBasisVec i))) = 0) := by
  intro I1 I2 P1 P2
  have hI1_card : I1.card = r := by
    have hbij : I1.card = (Finset.univ : Finset (Fin r)).card := by
      refine Finset.card_bij (fun i hi => ⟨i.val, (Finset.mem_filter.mp hi).2⟩) ?_ ?_ ?_
      · intro _ _; exact Finset.mem_univ _
      · intro a _ b _ hab; exact Fin.ext (Fin.mk.inj hab)
      · intro j _
        refine ⟨⟨j.val, by omega⟩, ?_, by ext; rfl⟩
        simp [I1, j.isLt]
    simpa using hbij
  have hI2_card : I2.card = r := by
    have hbij : I2.card = (Finset.univ : Finset (Fin r)).card := by
      refine Finset.card_bij (fun i hi => ⟨i.val - r, by have := (Finset.mem_filter.mp hi).2; omega⟩) ?_ ?_ ?_
      · intro _ _; exact Finset.mem_univ _
      · intro a ha b hb hab
        have ha' := (Finset.mem_filter.mp ha).2
        have hb' := (Finset.mem_filter.mp hb).2
        have hval : a.val - r = b.val - r := Fin.mk.inj hab
        exact Fin.ext (by omega)
      · intro j _
        refine ⟨⟨r + j.val, by omega⟩, ?_, by ext; dsimp; omega⟩
        simp [I2]
    simpa using hbij
  have hdisj : Disjoint I1 I2 := by
    rw [Finset.disjoint_left]
    intro i hi1 hi2
    have h1 := (Finset.mem_filter.mp hi1).2
    have h2 := (Finset.mem_filter.mp hi2).2
    omega
  have hunion : I1 ∪ I2 = Finset.univ := by
    ext i
    simp only [I1, I2, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
    omega
  have hcol_frob : ∀ M : Rect (2 * r) (2 * r),
      (∑ i ∈ I1, normSq (M.mulVec (stdBasisVec i))) +
      (∑ i ∈ I2, normSq (M.mulVec (stdBasisVec i))) = frobSqRect M := by
    intro M
    rw [← Finset.sum_union hdisj, hunion]
    have hmv : ∀ (i k : Fin (2 * r)), M.mulVec (stdBasisVec i) k = M k i := by
      intro i k
      simp only [Matrix.mulVec, dotProduct, stdBasisVec]
      rw [Finset.sum_eq_single i]
      · simp
      · intro j _ hj; simp [hj]
      · intro h; exact absurd (Finset.mem_univ i) h
    unfold normSq frobSqRect frobInner
    calc ∑ i : Fin (2 * r), ∑ k : Fin (2 * r), M.mulVec (stdBasisVec i) k ^ 2
        = ∑ i : Fin (2 * r), ∑ k : Fin (2 * r), M k i * M k i :=
            Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun k _ => by rw [hmv]; ring))
      _ = ∑ k : Fin (2 * r), ∑ i : Fin (2 * r), M k i * M k i := Finset.sum_comm
  have hminimax : ∀ B : Rect (2 * r) (2 * r), B.rank ≤ r →
      (r : ℝ) ≤ (∑ i ∈ I1, normSq (((1 : Rect (2 * r) (2 * r)) - B).mulVec (stdBasisVec i))) +
        (∑ i ∈ I2, normSq (((1 : Rect (2 * r) (2 * r)) - B).mulVec (stdBasisVec i))) ∧
      (r : ℝ) / 2 ≤
        max (∑ i ∈ I1, normSq (((1 : Rect (2 * r) (2 * r)) - B).mulVec (stdBasisVec i)))
            (∑ i ∈ I2, normSq (((1 : Rect (2 * r) (2 * r)) - B).mulVec (stdBasisVec i))) ∧
      (0 < r →
        (1 : ℝ) / 2 ≤
          max ((∑ i ∈ I1, normSq (((1 : Rect (2 * r) (2 * r)) - B).mulVec (stdBasisVec i))) / (r : ℝ))
              ((∑ i ∈ I2, normSq (((1 : Rect (2 * r) (2 * r)) - B).mulVec (stdBasisVec i))) / (r : ℝ))) := by
    intro B hB
    set e1 := ∑ i ∈ I1, normSq (((1 : Rect (2 * r) (2 * r)) - B).mulVec (stdBasisVec i))
    set e2 := ∑ i ∈ I2, normSq (((1 : Rect (2 * r) (2 * r)) - B).mulVec (stdBasisVec i))
    have hsum : (r : ℝ) ≤ e1 + e2 := by
      rw [hcol_frob (1 - B)]
      have hlb := rank_identity_frob_lower hB (by omega : r ≤ 2 * r)
      have hcast : ((2 * r : ℕ) : ℝ) - (r : ℝ) = (r : ℝ) := by push_cast; ring
      linarith
    have hmax : (r : ℝ) / 2 ≤ max e1 e2 := by
      have h1 : e1 ≤ max e1 e2 := le_max_left e1 e2
      have h2 : e2 ≤ max e1 e2 := le_max_right e1 e2
      linarith
    refine ⟨hsum, hmax, ?_⟩
    intro hr_pos
    have hr_r : (0 : ℝ) < (r : ℝ) := Nat.cast_pos.mpr hr_pos
    have h1 : e1 / (r : ℝ) ≤ max (e1 / (r : ℝ)) (e2 / (r : ℝ)) := le_max_left _ _
    have h2 : e2 / (r : ℝ) ≤ max (e1 / (r : ℝ)) (e2 / (r : ℝ)) := le_max_right _ _
    have hdiv : (1 : ℝ) ≤ e1 / (r : ℝ) + e2 / (r : ℝ) := by
      rw [← add_div, one_le_div hr_r]; exact hsum
    linarith
  have hP1 : P1.rank ≤ r ∧
      (∑ i ∈ I1, normSq (((1 : Rect (2 * r) (2 * r)) - P1).mulVec (stdBasisVec i))) = 0 := by
    let U1 : Rect (2 * r) r := Matrix.of fun i j => if i.val = j.val then 1 else 0
    have hU1 : P1 = U1 * U1.transpose := by
      ext a b
      simp only [P1, U1, Matrix.diagonal_apply, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply]
      by_cases hab : a = b
      · subst hab
        by_cases ha : a.val < r
        · simp only [ha, ↓reduceIte]
          rw [Finset.sum_eq_single ⟨a.val, ha⟩]
          · simp
          · intro j _ hj
            have hne : a.val ≠ j.val := fun h => hj (Fin.ext h.symm)
            simp [hne]
          · intro h; exact absurd (Finset.mem_univ _) h
        · simp only [ha, ↓reduceIte]
          refine (Finset.sum_eq_zero (fun j _ => ?_)).symm
          have hne : a.val ≠ j.val := by omega
          simp [hne]
      · simp only [hab, ↓reduceIte]
        refine (Finset.sum_eq_zero (fun j _ => ?_)).symm
        by_cases haj : a.val = j.val
        · have hbj : b.val ≠ j.val := fun h => hab (Fin.ext (haj.trans h.symm))
          simp [hbj]
        · simp [haj]
    have hrank : P1.rank ≤ r := by rw [hU1]; exact summary_relay_rank_le U1 U1.transpose
    have herr : ∑ i ∈ I1, normSq (((1 : Rect (2 * r) (2 * r)) - P1).mulVec (stdBasisVec i)) = 0 := by
      refine Finset.sum_eq_zero (fun i hi => ?_)
      have hi' : i.val < r := (Finset.mem_filter.mp hi).2
      unfold normSq
      refine Finset.sum_eq_zero (fun k _ => ?_)
      have hzero : ((1 : Rect (2 * r) (2 * r)) - P1).mulVec (stdBasisVec i) k = 0 := by
        simp only [Matrix.mulVec, dotProduct, stdBasisVec]
        rw [Finset.sum_eq_single i]
        · simp only [↓reduceIte, mul_one, Matrix.sub_apply, Matrix.one_apply, P1,
            Matrix.diagonal_apply]
          by_cases hki : k = i
          · subst hki; simp [hi']
          · simp [hki]
        · intro j _ hj; simp [hj]
        · intro h; exact absurd (Finset.mem_univ i) h
      rw [hzero]; ring
    exact ⟨hrank, herr⟩
  have hP2 : P2.rank ≤ r ∧
      (∑ i ∈ I2, normSq (((1 : Rect (2 * r) (2 * r)) - P2).mulVec (stdBasisVec i))) = 0 := by
    let U2 : Rect (2 * r) r := Matrix.of fun i j => if i.val = r + j.val then 1 else 0
    have hU2 : P2 = U2 * U2.transpose := by
      ext a b
      simp only [P2, U2, Matrix.diagonal_apply, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply]
      by_cases hab : a = b
      · subst hab
        by_cases ha : r ≤ a.val
        · simp only [ha, ↓reduceIte]
          have hlt : a.val - r < r := by omega
          rw [Finset.sum_eq_single ⟨a.val - r, hlt⟩]
          · split_ifs with h
            · norm_num
            · dsimp only at h; omega
          · intro j _ hj
            have hne : a.val ≠ r + j.val := fun h => hj (Fin.ext (show j.val = a.val - r by omega))
            simp [hne]
          · intro h; exact absurd (Finset.mem_univ _) h
        · simp only [ha, ↓reduceIte]
          refine (Finset.sum_eq_zero (fun j _ => ?_)).symm
          have hne : a.val ≠ r + j.val := by omega
          simp [hne]
      · simp only [hab, ↓reduceIte]
        refine (Finset.sum_eq_zero (fun j _ => ?_)).symm
        by_cases haj : a.val = r + j.val
        · have hbj : b.val ≠ r + j.val := fun h => hab (Fin.ext (haj.trans h.symm))
          simp [hbj]
        · simp [haj]
    have hrank : P2.rank ≤ r := by rw [hU2]; exact summary_relay_rank_le U2 U2.transpose
    have herr : ∑ i ∈ I2, normSq (((1 : Rect (2 * r) (2 * r)) - P2).mulVec (stdBasisVec i)) = 0 := by
      refine Finset.sum_eq_zero (fun i hi => ?_)
      have hi' : r ≤ i.val := (Finset.mem_filter.mp hi).2
      unfold normSq
      refine Finset.sum_eq_zero (fun k _ => ?_)
      have hzero : ((1 : Rect (2 * r) (2 * r)) - P2).mulVec (stdBasisVec i) k = 0 := by
        simp only [Matrix.mulVec, dotProduct, stdBasisVec]
        rw [Finset.sum_eq_single i]
        · simp only [↓reduceIte, mul_one, Matrix.sub_apply, Matrix.one_apply, P2,
            Matrix.diagonal_apply]
          by_cases hki : k = i
          · subst hki; simp [hi']
          · simp [hki]
        · intro j _ hj; simp [hj]
        · intro h; exact absurd (Finset.mem_univ i) h
      rw [hzero]; ring
    exact ⟨hrank, herr⟩
  exact ⟨hI1_card, hI2_card, hdisj, hunion, hminimax, hP1, hP2⟩

/-- Single-step homogeneous DeltaNet state transition matrix `T(a, β, k) = a (I - β k kᵀ)`. -/
def deltaTransMat {d : ℕ} (a β : ℝ) (k : Fin d → ℝ) : Rect d d :=
  a • ((1 : Rect d d) - β • Matrix.of fun i j => k i * k j)

/-- Every single-step DeltaNet transition `deltaTransMat a β k` is symmetric. -/
theorem deltaTransMat_transpose {d : ℕ} (a β : ℝ) (k : Fin d → ℝ) :
    (deltaTransMat a β k).transpose = deltaTransMat a β k := by
  ext i j
  simp only [deltaTransMat, Matrix.transpose_apply, Matrix.smul_apply, Matrix.sub_apply,
    Matrix.one_apply, Matrix.of_apply, smul_eq_mul, eq_comm]
  ring

/-- **Non-Commuting 2-Step DeltaNet Single-Step Collapse Obstruction
(`delta_noncommuting_singleStep_lower`):**
1. For any 2D keys `k1 = ![1, 0]` and `k2 = ![c, s]`, the 2-step product `T2 * T1` has
   antisymmetric skew `(T2 * T1) 1 0 - (T2 * T1) 0 1 = a1 * a2 * β1 * β2 * c * s`.
2. Consequently, EVERY symmetric matrix `C : Rect 2 2` — and in particular EVERY single-step
   Delta transition `deltaTransMat a β k` — incurs operator-norm error at least
   `|a1 * a2 * β1 * β2 * c * s| / 2`.
3. At `45°` (`c = s = 1 / √2`, unit key `c² + s² = 1`), EVERY single-step Delta transition incurs
   hard spectral lower bound `|a1 * a2 * β1 * β2| / 4 ≤ opNormRect (T2 * T1 - deltaTransMat a β k)`. -/
theorem delta_noncommuting_singleStep_lower (a1 a2 β1 β2 c s : ℝ) :
    let k1 : Fin 2 → ℝ := ![1, 0]
    let k2 : Fin 2 → ℝ := ![c, s]
    let M : Rect 2 2 := deltaTransMat a2 β2 k2 * deltaTransMat a1 β1 k1
    let k45 : Fin 2 → ℝ := ![1 / Real.sqrt 2, 1 / Real.sqrt 2]
    let M45 : Rect 2 2 := deltaTransMat a2 β2 k45 * deltaTransMat a1 β1 k1
    M 1 0 - M 0 1 = a1 * a2 * β1 * β2 * c * s ∧
    (∀ C : Rect 2 2, C.transpose = C →
      |a1 * a2 * β1 * β2 * c * s| / 2 ≤ opNormRect (M - C)) ∧
    (∀ (a β : ℝ) (k : Fin 2 → ℝ),
      |a1 * a2 * β1 * β2 * c * s| / 2 ≤ opNormRect (M - deltaTransMat a β k)) ∧
    (normSq k45 = 1 ∧
      ∀ (a β : ℝ) (k : Fin 2 → ℝ),
        |a1 * a2 * β1 * β2| / 4 ≤ opNormRect (M45 - deltaTransMat a β k)) := by
  intro k1 k2 M k45 M45
  have hskew : ∀ (c' s' : ℝ),
      let M' : Rect 2 2 := deltaTransMat a2 β2 ![c', s'] * deltaTransMat a1 β1 k1
      M' 1 0 - M' 0 1 = a1 * a2 * β1 * β2 * c' * s' := by
    intro c' s' M'
    simp only [M', deltaTransMat, k1, Matrix.mul_apply, Matrix.smul_apply, Matrix.sub_apply,
      Matrix.one_apply, Matrix.of_apply, smul_eq_mul, Fin.sum_univ_two, Fin.isValue,
      Matrix.cons_val_zero, Matrix.cons_val_one]
    norm_num
    ring
  have hsym_lb : ∀ (c' s' : ℝ) (C : Rect 2 2), C.transpose = C →
      let M' : Rect 2 2 := deltaTransMat a2 β2 ![c', s'] * deltaTransMat a1 β1 k1
      |a1 * a2 * β1 * β2 * c' * s'| / 2 ≤ opNormRect (M' - C) := by
    intro c' s' C hC M'
    have hC_eq : C 1 0 = C 0 1 := congrFun (congrFun hC 0) 1
    have hdiff : (M' - C) 1 0 - (M' - C) 0 1 = a1 * a2 * β1 * β2 * c' * s' := by
      simp only [Matrix.sub_apply]
      have hs := hskew c' s'
      dsimp only at hs
      linarith
    have h1 := abs_entry_le_opNormRect (M' - C) 1 0
    have h2 := abs_entry_le_opNormRect (M' - C) 0 1
    have htri : |a1 * a2 * β1 * β2 * c' * s'| ≤ |(M' - C) 1 0| + |(M' - C) 0 1| := by
      rw [← hdiff]
      exact abs_sub _ _
    linarith
  have hk45_ns : normSq k45 = 1 := by
    unfold normSq
    rw [Fin.sum_univ_two]
    simp only [k45, Fin.isValue, Matrix.cons_val_zero, Matrix.cons_val_one,
      div_pow, one_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
    norm_num
  have h45 : ∀ (a β : ℝ) (k : Fin 2 → ℝ),
      |a1 * a2 * β1 * β2| / 4 ≤ opNormRect (M45 - deltaTransMat a β k) := by
    intro a β k
    have h := hsym_lb (1 / Real.sqrt 2) (1 / Real.sqrt 2) (deltaTransMat a β k)
      (deltaTransMat_transpose a β k)
    have hprod : a1 * a2 * β1 * β2 * (1 / Real.sqrt 2) * (1 / Real.sqrt 2) =
        a1 * a2 * β1 * β2 / 2 := by
      have hsq : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
      have hne : Real.sqrt 2 ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (by norm_num))
      field_simp [hne]
      rw [hsq]
    rw [hprod, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)] at h
    linarith
  exact ⟨hskew c s, fun C hC => hsym_lb c s C hC,
    fun a β k => hsym_lb c s (deltaTransMat a β k) (deltaTransMat_transpose a β k),
    hk45_ns, h45⟩

/-- Helper: given any `k : Fin 3 → ℝ` and distinct `p, q : Fin 3`, constructs an explicit unit
vector `v` supported on `{p, q}` orthogonal to `k` (`normSq v = 1`, `vecDot k v = 0`). -/
private theorem exists_unit_orth_in_pair {p q : Fin 3} (hpq : p ≠ q) (k : Fin 3 → ℝ) :
    ∃ v : Fin 3 → ℝ, normSq v = 1 ∧ vecDot k v = 0 ∧ ∀ i : Fin 3, i ≠ p → i ≠ q → v i = 0 := by
  by_cases hr : k p ^ 2 + k q ^ 2 = 0
  · have hkp : k p = 0 := by nlinarith [sq_nonneg (k p), sq_nonneg (k q)]
    refine ⟨stdBasisVec p, ?_, ?_, ?_⟩
    · unfold normSq stdBasisVec
      rw [Finset.sum_eq_single p]
      · simp
      · intro i _ hi; simp [hi]
      · intro h; exact absurd (Finset.mem_univ p) h
    · unfold vecDot stdBasisVec
      rw [Finset.sum_eq_single p]
      · simp [hkp]
      · intro i _ hi; simp [hi]
      · intro h; exact absurd (Finset.mem_univ p) h
    · intro i hip _; simp [stdBasisVec, hip]
  · have hr_pos : 0 < k p ^ 2 + k q ^ 2 := by
      have hnn : 0 ≤ k p ^ 2 + k q ^ 2 := by positivity
      exact lt_of_le_of_ne hnn (Ne.symm hr)
    set r : ℝ := Real.sqrt (k p ^ 2 + k q ^ 2)
    have hr_sq : r ^ 2 = k p ^ 2 + k q ^ 2 := Real.sq_sqrt (le_of_lt hr_pos)
    have hr_ne : r ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hr_pos)
    let v : Fin 3 → ℝ := fun i => if i = p then k q / r else if i = q then -(k p / r) else 0
    refine ⟨v, ?_, ?_, ?_⟩
    · unfold normSq
      have hsum : ∑ i : Fin 3, v i ^ 2 = v p ^ 2 + v q ^ 2 := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ p)]
        have hq_mem : q ∈ Finset.univ.erase p := Finset.mem_erase.mpr ⟨hpq.symm, Finset.mem_univ q⟩
        rw [← Finset.add_sum_erase _ _ hq_mem]
        have hrest : ∑ x ∈ (Finset.univ.erase p).erase q, v x ^ 2 = 0 := by
          refine Finset.sum_eq_zero (fun x hx => ?_)
          have hxq : x ≠ q := (Finset.mem_erase.mp hx).1
          have hxp : x ≠ p := (Finset.mem_erase.mp (Finset.mem_erase.mp hx).2).1
          simp [v, hxp, hxq]
        rw [hrest, add_zero]
      rw [hsum]
      simp only [v, ↓reduceIte, hpq.symm]
      field_simp [hr_ne]
      linarith [hr_sq]
    · unfold vecDot
      have hsum : ∑ i : Fin 3, k i * v i = k p * v p + k q * v q := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ p)]
        have hq_mem : q ∈ Finset.univ.erase p := Finset.mem_erase.mpr ⟨hpq.symm, Finset.mem_univ q⟩
        rw [← Finset.add_sum_erase _ _ hq_mem]
        have hrest : ∑ x ∈ (Finset.univ.erase p).erase q, k x * v x = 0 := by
          refine Finset.sum_eq_zero (fun x hx => ?_)
          have hxq : x ≠ q := (Finset.mem_erase.mp hx).1
          have hxp : x ≠ p := (Finset.mem_erase.mp (Finset.mem_erase.mp hx).2).1
          simp [v, hxp, hxq]
        rw [hrest, add_zero]
      rw [hsum]
      simp only [v, ↓reduceIte, hpq.symm]
      ring
    · intro i hip hiq; simp [v, hip, hiq]

/-- **Commuting Orthogonal-Key DeltaNet Rank-2 & Unconstrained-`a` Obstruction
(`delta_commuting_rank2_obstruction`):**
Commutativity alone does NOT allow collapsing multi-step Delta transitions into a single step:
1. For EVERY fixed `a : ℝ` and ANY `β, k`, `a • I - deltaTransMat a β k` has rank at most `1`.
   Hence if `a • I - T` has 2 singular values `≥ σ_2 ≥ 0`, EVERY single-step transition with
   scalar `a` incurs spectral error `σ_2 ≤ opNormRect (T - deltaTransMat a β k)`.
2. **Unconstrained-`a` 3D commuting witness:** Two commuting orthogonal-key transitions
   `T1 = deltaTransMat a1 β1 ![1, 0, 0]` and `T2 = deltaTransMat a2 β2 ![0, 1, 0]` satisfy
   `T2 * T1 = T1 * T2 = diag(a1 a2 (1 - β1), a1 a2 (1 - β2), a1 a2)`. For ANY sorted 3D
   diagonal target `diag(λ0, λ1, λ2)` (`λ0 ≤ λ1 ≤ λ2`) and EVERY single-step transition
   `deltaTransMat a β k` (with completely unconstrained `a, β, k`),
   `min ((λ1 - λ0) / 2) ((λ2 - λ1) / 2) ≤ opNormRect (Matrix.diagonal ![λ0, λ1, λ2] - deltaTransMat a β k)`. -/
theorem delta_commuting_rank2_obstruction :
    (∀ {d : ℕ} (T : Rect d d) (a : ℝ) (Sidx : Finset (Fin d)) {σ2 : ℝ},
      Sidx.card = 2 → 0 ≤ σ2 → (∀ i ∈ Sidx, σ2 ≤ svdSingVal (a • (1 : Rect d d) - T) i) →
      ∀ (β : ℝ) (k : Fin d → ℝ),
        (a • (1 : Rect d d) - deltaTransMat a β k).rank ≤ 1 ∧
        σ2 ≤ opNormRect (T - deltaTransMat a β k)) ∧
    (∀ a1 a2 β1 β2 : ℝ,
      let T1 : Rect 3 3 := deltaTransMat a1 β1 ![1, 0, 0]
      let T2 : Rect 3 3 := deltaTransMat a2 β2 ![0, 1, 0]
      T2 * T1 = T1 * T2 ∧
      T2 * T1 = Matrix.diagonal ![a1 * a2 * (1 - β1), a1 * a2 * (1 - β2), a1 * a2]) ∧
    (∀ (lam0 lam1 lam2 : ℝ), lam0 ≤ lam1 → lam1 ≤ lam2 →
      ∀ (a β : ℝ) (k : Fin 3 → ℝ),
        min ((lam1 - lam0) / 2) ((lam2 - lam1) / 2) ≤
          opNormRect (Matrix.diagonal ![lam0, lam1, lam2] - deltaTransMat a β k)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro d T a Sidx σ2 hcard hσ2 hsv β k
    have hdiff_eq : a • (1 : Rect d d) - deltaTransMat a β k =
        (Matrix.of fun i (_ : Fin 1) => a * β * k i) * (Matrix.of fun (_ : Fin 1) j => k j) := by
      ext i j
      simp only [deltaTransMat, Matrix.sub_apply, Matrix.smul_apply, Matrix.one_apply,
        Matrix.of_apply, Matrix.mul_apply, smul_eq_mul, Finset.univ_unique, Finset.sum_singleton]
      ring
    have hrank : (a • (1 : Rect d d) - deltaTransMat a β k).rank ≤ 1 := by
      rw [hdiff_eq]
      exact summary_relay_rank_le _ _
    have hey := eckart_young_spectral_lower (a • (1 : Rect d d) - T)
      (a • (1 : Rect d d) - deltaTransMat a β k) Sidx (by omega) hσ2 hsv hrank
    have hneg : (a • (1 : Rect d d) - T) - (a • (1 : Rect d d) - deltaTransMat a β k) =
        (-1 : ℝ) • (T - deltaTransMat a β k) := by
      ext i j; simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]; ring
    rw [hneg, opNormRect_smul_eq, abs_neg, abs_one, one_mul] at hey
    exact ⟨hrank, hey⟩
  · intro a1 a2 β1 β2 T1 T2
    constructor
    · ext r c
      fin_cases r <;> fin_cases c <;>
        simp [T1, T2, deltaTransMat, Matrix.mul_apply, Fin.sum_univ_three] <;> ring
    · ext r c
      fin_cases r <;> fin_cases c <;>
        simp [T1, T2, deltaTransMat, Matrix.mul_apply, Fin.sum_univ_three] <;> ring
  · intro lam0 lam1 lam2 h01 h12 a β k
    set D : Rect 3 3 := Matrix.diagonal ![lam0, lam1, lam2]
    set Δ : Rect 3 3 := D - deltaTransMat a β k
    have haction : ∀ (v : Fin 3 → ℝ), normSq v = 1 → vecDot k v = 0 →
        ∀ (p q : Fin 3), p ≠ q → (∀ i : Fin 3, i ≠ p → i ≠ q → v i = 0) →
        min |![lam0, lam1, lam2] p - a| |![lam0, lam1, lam2] q - a| ≤ opNormRect Δ := by
      intro v hv_ns hv_orth p q hpq hsupp
      have hT_v : (deltaTransMat a β k).mulVec v = fun i => a * v i := by
        funext i
        simp only [deltaTransMat, Matrix.mulVec, dotProduct, Matrix.smul_apply, Matrix.sub_apply,
          Matrix.one_apply, Matrix.of_apply, smul_eq_mul]
        calc ∑ j : Fin 3, a * ((if i = j then (1 : ℝ) else 0) - β * (k i * k j)) * v j
            = a * (∑ j : Fin 3, (if i = j then (1 : ℝ) else 0) * v j) -
              a * β * k i * (∑ j : Fin 3, k j * v j) := by
                rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
                exact Finset.sum_congr rfl (fun j _ => by ring)
          _ = a * v i - a * β * k i * vecDot k v := by
                have h1 : ∑ j : Fin 3, (if i = j then (1 : ℝ) else 0) * v j = v i := by
                  rw [Finset.sum_eq_single i]
                  · simp
                  · intro j _ hj; simp [hj.symm]
                  · intro h; exact absurd (Finset.mem_univ i) h
                rw [h1]; rfl
          _ = a * v i := by rw [hv_orth]; ring
      have hΔ_v : ∀ i : Fin 3, Δ.mulVec v i = (![lam0, lam1, lam2] i - a) * v i := by
        intro i
        dsimp only [Δ, D]
        rw [Matrix.sub_mulVec, Pi.sub_apply, Matrix.mulVec_diagonal, hT_v]
        ring
      have hle := sqrt_normSq_mulVec_le_opNorm Δ v
      rw [hv_ns, Real.sqrt_one, mul_one] at hle
      set m := min |![lam0, lam1, lam2] p - a| |![lam0, lam1, lam2] q - a|
      have hm_nn : 0 ≤ m := le_min (abs_nonneg _) (abs_nonneg _)
      have hns_ge : m ^ 2 ≤ normSq (Δ.mulVec v) := by
        have hsum_v : v p ^ 2 + v q ^ 2 = 1 := by
          rw [← hv_ns]; unfold normSq
          rw [← Finset.add_sum_erase _ _ (Finset.mem_univ p)]
          have hq_mem : q ∈ Finset.univ.erase p := Finset.mem_erase.mpr ⟨hpq.symm, Finset.mem_univ q⟩
          rw [← Finset.add_sum_erase _ _ hq_mem]
          have hrest : ∑ x ∈ (Finset.univ.erase p).erase q, v x ^ 2 = 0 := by
            refine Finset.sum_eq_zero (fun x hx => ?_)
            have hxq : x ≠ q := (Finset.mem_erase.mp hx).1
            have hxp : x ≠ p := (Finset.mem_erase.mp (Finset.mem_erase.mp hx).2).1
            rw [hsupp x hxp hxq]; ring
          rw [hrest, add_zero]
        have hsum_Δ : normSq (Δ.mulVec v) =
            (![lam0, lam1, lam2] p - a) ^ 2 * v p ^ 2 + (![lam0, lam1, lam2] q - a) ^ 2 * v q ^ 2 := by
          unfold normSq
          rw [← Finset.add_sum_erase _ _ (Finset.mem_univ p)]
          have hq_mem : q ∈ Finset.univ.erase p := Finset.mem_erase.mpr ⟨hpq.symm, Finset.mem_univ q⟩
          rw [← Finset.add_sum_erase _ _ hq_mem]
          have hrest : ∑ x ∈ (Finset.univ.erase p).erase q, Δ.mulVec v x ^ 2 = 0 := by
            refine Finset.sum_eq_zero (fun x hx => ?_)
            have hxq : x ≠ q := (Finset.mem_erase.mp hx).1
            have hxp : x ≠ p := (Finset.mem_erase.mp (Finset.mem_erase.mp hx).2).1
            rw [hΔ_v x, hsupp x hxp hxq]; ring
          rw [hrest, add_zero, hΔ_v p, hΔ_v q]; ring
        rw [hsum_Δ]
        have hp_sq : m ^ 2 ≤ (![lam0, lam1, lam2] p - a) ^ 2 := by
          have := pow_le_pow_left₀ hm_nn (min_le_left _ _ : m ≤ |![lam0, lam1, lam2] p - a|) 2
          rwa [sq_abs] at this
        have hq_sq : m ^ 2 ≤ (![lam0, lam1, lam2] q - a) ^ 2 := by
          have := pow_le_pow_left₀ hm_nn (min_le_right _ _ : m ≤ |![lam0, lam1, lam2] q - a|) 2
          rwa [sq_abs] at this
        calc m ^ 2 = m ^ 2 * (v p ^ 2 + v q ^ 2) := by rw [hsum_v, mul_one]
          _ = m ^ 2 * v p ^ 2 + m ^ 2 * v q ^ 2 := by ring
          _ ≤ (![lam0, lam1, lam2] p - a) ^ 2 * v p ^ 2 + (![lam0, lam1, lam2] q - a) ^ 2 * v q ^ 2 :=
                add_le_add (mul_le_mul_of_nonneg_right hp_sq (sq_nonneg _))
                  (mul_le_mul_of_nonneg_right hq_sq (sq_nonneg _))
      have hm_le : m ≤ Real.sqrt (normSq (Δ.mulVec v)) := by
        rw [← Real.sqrt_sq hm_nn]
        exact Real.sqrt_le_sqrt hns_ge
      exact hm_le.trans hle
    by_cases ha1 : a ≤ (lam0 + lam1) / 2
    · obtain ⟨v, hv1, hv2, hv3⟩ := exists_unit_orth_in_pair (by decide : (1 : Fin 3) ≠ 2) k
      have h := haction v hv1 hv2 1 2 (by decide) hv3
      simp only [Fin.isValue, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons,
        Matrix.tail_cons] at h
      have h1 : (lam1 - lam0) / 2 ≤ |lam1 - a| := by rw [abs_of_nonneg (by linarith)]; linarith
      have h2 : (lam1 - lam0) / 2 ≤ |lam2 - a| := by rw [abs_of_nonneg (by linarith)]; linarith
      exact (min_le_left _ _).trans ((le_min h1 h2).trans h)
    · by_cases ha2 : (lam1 + lam2) / 2 ≤ a
      · obtain ⟨v, hv1, hv2, hv3⟩ := exists_unit_orth_in_pair (by decide : (0 : Fin 3) ≠ 1) k
        have h := haction v hv1 hv2 0 1 (by decide) hv3
        simp only [Fin.isValue, Matrix.cons_val_zero, Matrix.cons_val_one] at h
        have h1 : (lam2 - lam1) / 2 ≤ |lam0 - a| := by rw [abs_of_nonpos (by linarith)]; linarith
        have h2 : (lam2 - lam1) / 2 ≤ |lam1 - a| := by rw [abs_of_nonpos (by linarith)]; linarith
        exact (min_le_right _ _).trans ((le_min h1 h2).trans h)
      · obtain ⟨v, hv1, hv2, hv3⟩ := exists_unit_orth_in_pair (by decide : (0 : Fin 3) ≠ 2) k
        have h := haction v hv1 hv2 0 2 (by decide) hv3
        simp only [Fin.isValue, Matrix.cons_val_zero, Matrix.cons_val_two, Matrix.head_cons,
          Matrix.tail_cons] at h
        have h1 : (lam1 - lam0) / 2 ≤ |lam0 - a| := by rw [abs_of_nonpos (by linarith)]; linarith
        have h2 : (lam2 - lam1) / 2 ≤ |lam2 - a| := by rw [abs_of_nonneg (by linarith)]; linarith
        have hmin : min ((lam1 - lam0) / 2) ((lam2 - lam1) / 2) ≤ min |lam0 - a| |lam2 - a| :=
          le_min ((min_le_left _ _).trans h1) ((min_le_right _ _).trans h2)
        exact hmin.trans h

/-- Exact SiLU odd-difference identity: `siluAct t - siluAct (-t) = t` for every `t : ℝ`. -/
theorem siluAct_sub_neg (t : ℝ) : siluAct t - siluAct (-t) = t := by
  unfold siluAct
  have h1 : 0 < 1 + Real.exp (-t) := by linarith [Real.exp_pos (-t)]
  have h2 : 0 < 1 + Real.exp t := by linarith [Real.exp_pos t]
  have hmul : Real.exp (-t) * Real.exp t = 1 := by
    rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
  rw [neg_neg]
  field_simp [ne_of_gt h1, ne_of_gt h2]
  linear_combination -t * hmul

/-- Scalar RMSNorm (`d = 1`, `ε = 1`) function `x / √(1 + x²)`. -/
noncomputable def rmsScalar (x : ℝ) : ℝ :=
  x / Real.sqrt (1 + x ^ 2)

/-- Exact identification of `rmsScalar x` with `Chord.V67.rmsNorm 1 ![x] 0`. -/
theorem rmsScalar_eq_rmsNorm (x : ℝ) :
    rmsScalar x = rmsNorm 1 ![x] 0 := by
  unfold rmsScalar rmsNorm
  simp only [Fin.sum_univ_one, Fin.isValue, Matrix.cons_val_zero, Nat.cast_one, div_one]
  congr 2; ring

/-- **SwiGLU Quadratic Even-Part Law & Arbitrary-Width 1-Layer vs. 2-Layer Depth Obstruction
(`swiglu_depth_even_part_obstruction`):**
1. **Universal even-part identity:** For ANY dimension `d`, ANY finite hidden width `dFF`, ANY
   bias-free SwiGLU `(Wg, Wu, Wd)`, and ANY `x : Fin d → ℝ`,
   `swigluOut Wg Wu Wd x r + swigluOut Wg Wu Wd (-x) r = ∑ i, Wd r i * (Wg x)_i * (Wu x)_i`
   (strictly quadratic in `x`, regardless of `dFF`).
2. **Realizable 2-neuron scalar block:** `T(x) = x + rmsScalar(x)²` is realized identically by
   an explicit 2-neuron bias-free SwiGLU after `rmsNorm 1`.
3. **Depth obstruction against arbitrary width:** For EVERY hidden width `dFF : ℕ` and EVERY
   single-layer bias-free SwiGLU `(Wg, Wu, Wd)` forming `That(x) = x + swigluOut Wg Wu Wd (rmsNorm 1 ![x]) 0`,
   the max error over `{±1, ±1/2}` against `T(T(x))` is at least `143847 / 7389655 > 19 / 1000`. -/
theorem swiglu_depth_even_part_obstruction :
    (∀ {d dFF : ℕ} (Wg Wu : Rect dFF d) (Wd : Rect d dFF) (x : Fin d → ℝ) (r : Fin d),
      swigluOut Wg Wu Wd x r + swigluOut Wg Wu Wd (-x) r =
        ∑ i : Fin dFF, Wd r i * (Wg.mulVec x i) * (Wu.mulVec x i)) ∧
    (∃ (Wg2 Wu2 : Rect 2 1) (Wd2 : Rect 1 2),
      ∀ x : ℝ, x + swigluOut Wg2 Wu2 Wd2 (rmsNorm 1 ![x]) 0 = x + rmsScalar x ^ 2) ∧
    (let T : ℝ → ℝ := fun x => x + rmsScalar x ^ 2
     ∀ (dFF : ℕ) (Wg Wu : Rect dFF 1) (Wd : Rect 1 dFF),
       let That : ℝ → ℝ := fun x => x + swigluOut Wg Wu Wd (rmsNorm 1 ![x]) 0
       (143847 / 7389655 : ℝ) ≤
         max (max |T (T 1) - That 1| |T (T (-1)) - That (-1)|)
             (max |T (T (1 / 2)) - That (1 / 2)| |T (T (-(1 / 2))) - That (-(1 / 2))|) ∧
       (19 / 1000 : ℝ) ≤
         max (max |T (T 1) - That 1| |T (T (-1)) - That (-1)|)
             (max |T (T (1 / 2)) - That (1 / 2)| |T (T (-(1 / 2))) - That (-(1 / 2))|)) := by
  have heven : ∀ {d dFF : ℕ} (Wg Wu : Rect dFF d) (Wd : Rect d dFF) (x : Fin d → ℝ) (r : Fin d),
      swigluOut Wg Wu Wd x r + swigluOut Wg Wu Wd (-x) r =
        ∑ i : Fin dFF, Wd r i * (Wg.mulVec x i) * (Wu.mulVec x i) := by
    intro d dFF Wg Wu Wd x r
    unfold swigluOut swigluHidden swigluScalar
    simp only [Matrix.mulVec, dotProduct, Pi.neg_apply]
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    have hg : ∑ j : Fin d, Wg i j * -x j = -(∑ j : Fin d, Wg i j * x j) := by
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl (fun j _ => by ring)
    have hu : ∑ j : Fin d, Wu i j * -x j = -(∑ j : Fin d, Wu i j * x j) := by
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl (fun j _ => by ring)
    rw [hg, hu]
    have hs := siluAct_sub_neg (∑ j : Fin d, Wg i j * x j)
    calc Wd r i * (siluAct (∑ j : Fin d, Wg i j * x j) * ∑ j : Fin d, Wu i j * x j) +
          Wd r i * (siluAct (-(∑ j : Fin d, Wg i j * x j)) * -(∑ j : Fin d, Wu i j * x j))
        = Wd r i * (siluAct (∑ j : Fin d, Wg i j * x j) -
            siluAct (-(∑ j : Fin d, Wg i j * x j))) * (∑ j : Fin d, Wu i j * x j) := by ring
      _ = Wd r i * (∑ j : Fin d, Wg i j * x j) * (∑ j : Fin d, Wu i j * x j) := by rw [hs]
  have hrealize : ∃ (Wg2 Wu2 : Rect 2 1) (Wd2 : Rect 1 2),
      ∀ x : ℝ, x + swigluOut Wg2 Wu2 Wd2 (rmsNorm 1 ![x]) 0 = x + rmsScalar x ^ 2 := by
    refine ⟨!![1; -1], !![1; -1], !![1, 1], fun x => ?_⟩
    unfold swigluOut swigluHidden swigluScalar
    simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two, ← rmsScalar_eq_rmsNorm]
    have hs := siluAct_sub_neg (rmsScalar x)
    linear_combination rmsScalar x * hs
  refine ⟨heven, hrealize, ?_⟩
  intro T dFF Wg Wu Wd That
  have hrms_sq : ∀ y : ℝ, rmsScalar y ^ 2 = y ^ 2 / (1 + y ^ 2) := by
    intro y
    unfold rmsScalar
    rw [div_pow, Real.sq_sqrt (by positivity)]
  have hrms_neg : ∀ x : ℝ, rmsNorm 1 ![-x] = -(rmsNorm 1 ![x]) := by
    intro x
    funext i
    fin_cases i
    change rmsNorm 1 ![-x] 0 = -(rmsNorm 1 ![x] 0)
    rw [← rmsScalar_eq_rmsNorm, ← rmsScalar_eq_rmsNorm]
    unfold rmsScalar
    have hsq : (-x) ^ 2 = x ^ 2 := by ring
    rw [hsq, neg_div]
  set c : ℝ := (∑ i : Fin dFF, Wd 0 i * Wg i 0 * Wu i 0) / 2
  have hThat_even : ∀ x : ℝ, (That x + That (-x)) / 2 = c * rmsScalar x ^ 2 := by
    intro x
    dsimp only [That]
    have hsum : x + swigluOut Wg Wu Wd (rmsNorm 1 ![x]) 0 +
        (-x + swigluOut Wg Wu Wd (rmsNorm 1 ![-x]) 0) =
        swigluOut Wg Wu Wd (rmsNorm 1 ![x]) 0 + swigluOut Wg Wu Wd (-(rmsNorm 1 ![x])) 0 := by
      rw [hrms_neg x]; ring
    rw [hsum, heven Wg Wu Wd (rmsNorm 1 ![x]) 0]
    have hmv : ∀ i : Fin dFF,
        Wg.mulVec (rmsNorm 1 ![x]) i = Wg i 0 * rmsScalar x ∧
        Wu.mulVec (rmsNorm 1 ![x]) i = Wu i 0 * rmsScalar x := by
      intro i
      exact ⟨by simp [Matrix.mulVec, dotProduct, ← rmsScalar_eq_rmsNorm],
             by simp [Matrix.mulVec, dotProduct, ← rmsScalar_eq_rmsNorm]⟩
    have hfact : ∑ i : Fin dFF,
        Wd 0 i * Wg.mulVec (rmsNorm 1 ![x]) i * Wu.mulVec (rmsNorm 1 ![x]) i =
        (∑ i : Fin dFF, Wd 0 i * Wg i 0 * Wu i 0) * rmsScalar x ^ 2 := by
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [(hmv i).1, (hmv i).2]; ring
    rw [hfact]; dsimp only [c]; ring
  have hTT1 : (T (T 1) + T (T (-1))) / 2 = 123 / 130 := by
    dsimp only [T]
    simp only [hrms_sq]
    norm_num
  have hTT_half : (T (T (1 / 2)) + T (T (-(1 / 2)))) / 2 = 32946 / 81205 := by
    dsimp only [T]
    simp only [hrms_sq]
    norm_num
  set M : ℝ :=
    max (max |T (T 1) - That 1| |T (T (-1)) - That (-1)|)
        (max |T (T (1 / 2)) - That (1 / 2)| |T (T (-(1 / 2))) - That (-(1 / 2))|)
  have h1p : |T (T 1) - That 1| ≤ M := (le_max_left _ _).trans (le_max_left _ _)
  have h1m : |T (T (-1)) - That (-1)| ≤ M := (le_max_right _ _).trans (le_max_left _ _)
  have hhp : |T (T (1 / 2)) - That (1 / 2)| ≤ M := (le_max_left _ _).trans (le_max_right _ _)
  have hhm : |T (T (-(1 / 2))) - That (-(1 / 2))| ≤ M := (le_max_right _ _).trans (le_max_right _ _)
  have hb1 : |123 / 130 - c * (1 / 2)| ≤ M := by
    have he1 : 123 / 130 - c * (1 / 2) =
        ((T (T 1) - That 1) + (T (T (-1)) - That (-1))) / 2 := by
      have ht := hThat_even 1
      rw [hrms_sq] at ht
      norm_num at ht
      linarith [hTT1, ht]
    rw [he1, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    have htri := abs_add_le (T (T 1) - That 1) (T (T (-1)) - That (-1))
    linarith
  have hbh : |32946 / 81205 - c * (1 / 5)| ≤ M := by
    have heh : 32946 / 81205 - c * (1 / 5) =
        ((T (T (1 / 2)) - That (1 / 2)) + (T (T (-(1 / 2))) - That (-(1 / 2)))) / 2 := by
      have ht := hThat_even (1 / 2)
      rw [hrms_sq] at ht
      norm_num at ht
      linarith [hTT_half, ht]
    rw [heh, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    have htri := abs_add_le (T (T (1 / 2)) - That (1 / 2)) (T (T (-(1 / 2))) - That (-(1 / 2)))
    linarith
  have hb1_l := abs_le.mp hb1
  have hbh_l := abs_le.mp hbh
  have hexact : (143847 / 7389655 : ℝ) ≤ M := by linarith [hb1_l.1, hb1_l.2, hbh_l.1, hbh_l.2]
  exact ⟨hexact, by linarith⟩

/-- Exact SiLU even-sum identity: `siluAct x + siluAct (-x) = x * Real.tanh (x / 2)`. -/
theorem siluAct_add_neg (x : ℝ) : siluAct x + siluAct (-x) = x * Real.tanh (x / 2) := by
  rw [siluAct_eq_conj3_exact x, siluAct_eq_conj3_exact (-x)]
  unfold conj3
  rw [neg_div, Real.tanh_neg]
  ring

/-- **Sharp Anti-Correlated SwiGLU Gate-Merge Obstruction
(`swiglu_anticorrelated_gate_obstruction`):**
For the 2-neuron scalar SwiGLU `F(x) = x * (siluAct x + siluAct (-x)) = x² * tanh(x / 2)`
with opposite gates `g_1 = +1, g_2 = -1`:
1. Every single bias-free scalar neuron `Fhat(x) = c * x * siluAct (a * x)` satisfies
   `Fhat 1 * Fhat (-1) ≥ 0` and therefore incurs worst-case error on `{±1}` at least
   `Real.tanh (1 / 2) ≈ 0.462117`.
2. The zero neuron (`c = 0`) attains exact equality `max |F 1 - 0| |F (-1) - 0| = Real.tanh (1 / 2)`. -/
theorem swiglu_anticorrelated_gate_obstruction :
    let F : ℝ → ℝ := fun x => x * (siluAct x + siluAct (-x))
    (∀ x : ℝ, F x = x ^ 2 * Real.tanh (x / 2)) ∧
    0 < Real.tanh (1 / 2) ∧
    (∀ a c : ℝ,
      let Fhat : ℝ → ℝ := fun x => c * x * siluAct (a * x)
      Real.tanh (1 / 2) ≤ max |F 1 - Fhat 1| |F (-1) - Fhat (-1)|) ∧
    (max |F 1 - 0| |F (-1) - 0| = Real.tanh (1 / 2)) := by
  intro F
  have hF_eq : ∀ x : ℝ, F x = x ^ 2 * Real.tanh (x / 2) := by
    intro x
    dsimp only [F]
    rw [siluAct_add_neg]
    ring
  have htanh_pos : 0 < Real.tanh (1 / 2) := by
    rw [Real.tanh_eq_sinh_div_cosh]
    refine div_pos ?_ (Real.cosh_pos _)
    rw [Real.sinh_eq]
    have hlt : Real.exp (-(1 / 2 : ℝ)) < Real.exp (1 / 2 : ℝ) := Real.exp_lt_exp.mpr (by norm_num)
    linarith
  have hF1 : F 1 = Real.tanh (1 / 2) := by rw [hF_eq]; ring
  have hFm1 : F (-1) = -Real.tanh (1 / 2) := by
    rw [hF_eq]
    have : (-1 : ℝ) / 2 = -(1 / 2) := by ring
    rw [this, Real.tanh_neg]
    ring
  have hlb : ∀ a c : ℝ,
      let Fhat : ℝ → ℝ := fun x => c * x * siluAct (a * x)
      Real.tanh (1 / 2) ≤ max |F 1 - Fhat 1| |F (-1) - Fhat (-1)| := by
    intro a c Fhat
    have hprod_nn : 0 ≤ Fhat 1 * Fhat (-1) := by
      dsimp only [Fhat, siluAct]
      have h1 : 0 < 1 + Real.exp (-(a * 1)) := by linarith [Real.exp_pos (-(a * 1))]
      have h2 : 0 < 1 + Real.exp (-(a * -1)) := by linarith [Real.exp_pos (-(a * -1))]
      have hrew :
          c * 1 * (a * 1 / (1 + Real.exp (-(a * 1)))) *
            (c * -1 * (a * -1 / (1 + Real.exp (-(a * -1))))) =
          (c * a) ^ 2 / ((1 + Real.exp (-(a * 1))) * (1 + Real.exp (-(a * -1)))) := by
        field_simp [ne_of_gt h1, ne_of_gt h2]
      rw [hrew]
      exact div_nonneg (sq_nonneg _) (mul_nonneg (le_of_lt h1) (le_of_lt h2))
    by_cases h1 : Fhat 1 ≤ 0
    · have hge : Real.tanh (1 / 2) ≤ |F 1 - Fhat 1| := by
        rw [hF1, abs_of_nonneg (by linarith)]
        linarith
      exact hge.trans (le_max_left _ _)
    · push Not at h1
      have h2 : 0 ≤ Fhat (-1) := by
        by_contra hlt
        push Not at hlt
        have : Fhat 1 * Fhat (-1) < 0 := mul_neg_of_pos_of_neg h1 hlt
        linarith
      have hge : Real.tanh (1 / 2) ≤ |F (-1) - Fhat (-1)| := by
        rw [hFm1, abs_of_nonpos (by linarith)]
        linarith
      exact hge.trans (le_max_right _ _)
  have hattain : max |F 1 - 0| |F (-1) - 0| = Real.tanh (1 / 2) := by
    rw [hF1, hFm1, sub_zero, sub_zero, abs_neg, abs_of_pos htanh_pos, max_self]
  exact ⟨hF_eq, htanh_pos, hlb, hattain⟩

/-- **ViT Content-Dependent Attention Variance Decomposition (`vit_content_variance_decomp`):**
For any finite sample `S` with nonnegative weights `w` (`W = ∑ x ∈ S, w x > 0`), input-dependent
spatial attention maps `A : α → Rect P P`, channel matrix `F : Rect P d`, and weighted mean
attention map `Abar = (1 / W) • ∑ x ∈ S, w x • A x`:
for EVERY deterministic kernel `K : Rect P P`,
`∑ x ∈ S, w x * ‖(A x - K) F‖_F² = ∑ x ∈ S, w x * ‖(A x - Abar) F‖_F² + W * ‖(Abar - K) F‖_F²`.
Thus the content-dependent variance term is an irreducible lower bound for ANY fixed scan `K`. -/
theorem vit_content_variance_decomp {α : Type*} {P d : ℕ}
    (S : Finset α) (w : α → ℝ) (A : α → Rect P P) (F : Rect P d) (K : Rect P P)
    (hW_pos : 0 < ∑ x ∈ S, w x) :
    let W : ℝ := ∑ x ∈ S, w x
    let Abar : Rect P P := Matrix.of fun i j => (∑ x ∈ S, w x * A x i j) / W
    (∑ x ∈ S, w x * frobSqRect ((A x - K) * F)) =
      (∑ x ∈ S, w x * frobSqRect ((A x - Abar) * F)) + W * frobSqRect ((Abar - K) * F) ∧
    (∑ x ∈ S, w x * frobSqRect ((A x - Abar) * F)) ≤
      (∑ x ∈ S, w x * frobSqRect ((A x - K) * F)) := by
  intro W Abar
  have hW_ne : W ≠ 0 := ne_of_gt hW_pos
  have hzero_mean : ∀ (i : Fin P) (j : Fin d),
      ∑ x ∈ S, w x * (((A x - Abar) * F) i j) = 0 := by
    intro i j
    simp only [Matrix.mul_apply, Matrix.sub_apply, Abar, Matrix.of_apply]
    calc ∑ x ∈ S, w x * ∑ k : Fin P, (A x i k - (∑ y ∈ S, w y * A y i k) / W) * F k j
        = ∑ x ∈ S, ∑ k : Fin P, w x * (A x i k - (∑ y ∈ S, w y * A y i k) / W) * F k j := by
            refine Finset.sum_congr rfl (fun x _ => ?_)
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl (fun k _ => by ring)
      _ = ∑ k : Fin P, ∑ x ∈ S, w x * (A x i k - (∑ y ∈ S, w y * A y i k) / W) * F k j :=
            Finset.sum_comm
      _ = ∑ k : Fin P, ((∑ x ∈ S, w x * A x i k) - W * ((∑ y ∈ S, w y * A y i k) / W)) * F k j := by
            refine Finset.sum_congr rfl (fun k _ => ?_)
            rw [← Finset.sum_mul]
            congr 1
            calc ∑ x ∈ S, w x * (A x i k - (∑ y ∈ S, w y * A y i k) / W)
                = (∑ x ∈ S, w x * A x i k) - (∑ x ∈ S, w x) * ((∑ y ∈ S, w y * A y i k) / W) := by
                    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
                    exact Finset.sum_congr rfl (fun x _ => by ring)
              _ = (∑ x ∈ S, w x * A x i k) - W * ((∑ y ∈ S, w y * A y i k) / W) := rfl
      _ = 0 := by
            refine Finset.sum_eq_zero (fun k _ => ?_)
            rw [mul_div_cancel₀ _ hW_ne, sub_self, zero_mul]
  have hsplit_mat : ∀ x : α, (A x - K) * F = (A x - Abar) * F + (Abar - K) * F := by
    intro x
    rw [← Matrix.add_mul]
    congr 1
    ext i j; simp only [Matrix.add_apply, Matrix.sub_apply]; ring
  have hdecomp : (∑ x ∈ S, w x * frobSqRect ((A x - K) * F)) =
      (∑ x ∈ S, w x * frobSqRect ((A x - Abar) * F)) + W * frobSqRect ((Abar - K) * F) := by
    have hstep : ∀ x : α,
        frobSqRect ((A x - K) * F) =
          frobSqRect ((A x - Abar) * F) +
          2 * frobInner ((A x - Abar) * F) ((Abar - K) * F) +
          frobSqRect ((Abar - K) * F) := by
      intro x
      rw [hsplit_mat x]
      unfold frobSqRect frobInner
      simp only [Matrix.add_apply]
      calc ∑ i : Fin P, ∑ j : Fin d,
            (((A x - Abar) * F) i j + ((Abar - K) * F) i j) *
            (((A x - Abar) * F) i j + ((Abar - K) * F) i j)
          = ∑ i : Fin P, ∑ j : Fin d,
              ((((A x - Abar) * F) i j * ((A x - Abar) * F) i j) +
               2 * (((A x - Abar) * F) i j * ((Abar - K) * F) i j) +
               (((Abar - K) * F) i j * ((Abar - K) * F) i j)) :=
              Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => by ring))
        _ = (∑ i : Fin P, ∑ j : Fin d, ((A x - Abar) * F) i j * ((A x - Abar) * F) i j) +
            2 * (∑ i : Fin P, ∑ j : Fin d, ((A x - Abar) * F) i j * ((Abar - K) * F) i j) +
            (∑ i : Fin P, ∑ j : Fin d, ((Abar - K) * F) i j * ((Abar - K) * F) i j) := by
              simp only [Finset.sum_add_distrib, ← Finset.mul_sum]
    have hcross : ∑ x ∈ S, w x * frobInner ((A x - Abar) * F) ((Abar - K) * F) = 0 := by
      unfold frobInner
      calc ∑ x ∈ S, w x * ∑ i : Fin P, ∑ j : Fin d, ((A x - Abar) * F) i j * ((Abar - K) * F) i j
          = ∑ i : Fin P, ∑ j : Fin d,
              (∑ x ∈ S, w x * ((A x - Abar) * F) i j) * ((Abar - K) * F) i j := by
              trans ∑ x ∈ S, ∑ i : Fin P, ∑ j : Fin d,
                w x * ((A x - Abar) * F) i j * ((Abar - K) * F) i j
              · refine Finset.sum_congr rfl (fun x _ => ?_)
                rw [Finset.mul_sum]
                refine Finset.sum_congr rfl (fun i _ => ?_)
                rw [Finset.mul_sum]
                exact Finset.sum_congr rfl (fun j _ => by ring)
              · rw [Finset.sum_comm]
                refine Finset.sum_congr rfl (fun i _ => ?_)
                rw [Finset.sum_comm]
                refine Finset.sum_congr rfl (fun j _ => (Finset.sum_mul ..).symm)
        _ = 0 := by
              refine Finset.sum_eq_zero (fun i _ => Finset.sum_eq_zero (fun j _ => ?_))
              rw [hzero_mean i j, zero_mul]
    calc ∑ x ∈ S, w x * frobSqRect ((A x - K) * F)
        = ∑ x ∈ S, (w x * frobSqRect ((A x - Abar) * F) +
            2 * (w x * frobInner ((A x - Abar) * F) ((Abar - K) * F)) +
            w x * frobSqRect ((Abar - K) * F)) :=
            Finset.sum_congr rfl (fun x _ => by rw [hstep x]; ring)
      _ = (∑ x ∈ S, w x * frobSqRect ((A x - Abar) * F)) +
          2 * (∑ x ∈ S, w x * frobInner ((A x - Abar) * F) ((Abar - K) * F)) +
          (∑ x ∈ S, w x) * frobSqRect ((Abar - K) * F) := by
            simp only [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul]
      _ = (∑ x ∈ S, w x * frobSqRect ((A x - Abar) * F)) + W * frobSqRect ((Abar - K) * F) := by
            rw [hcross]; dsimp only [W]; ring
  have hfrob_nn : 0 ≤ frobSqRect ((Abar - K) * F) := by
    unfold frobSqRect frobInner
    exact Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => mul_self_nonneg _))
  exact ⟨hdecomp, by nlinarith [hW_pos, hfrob_nn]⟩

/-- Flattened `(H * W) × (H * W)` matrix representation of `Chord.V67.axial2D H W ρy ρx`. -/
noncomputable def axial2DFlat {H W : ℕ} (ρy ρx : ℝ) : Rect (H * W) (H * W) :=
  Matrix.of fun i j => axial2D H W ρy ρx (finProdFinEquiv.symm i) (finProdFinEquiv.symm j)

/-- Exact equivalence between separable row-then-column `BiExpScan2D` action and `axial2DFlat`. -/
theorem axial2DFlat_mulVec_eq {H W : ℕ} (ρy ρx : ℝ) (X : Rect H W) (p : Grid H W) :
    (normBiLine H ρy * X * (normBiLine W ρx).transpose) p.1 p.2 =
      (axial2DFlat ρy ρx).mulVec
        (fun idx => X (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm idx).2)
        (finProdFinEquiv p) := by
  rw [axial2D_kronecker]
  simp only [Matrix.mulVec, dotProduct, axial2DFlat, Matrix.of_apply, Equiv.symm_apply_apply]
  exact (Equiv.sum_comp finProdFinEquiv.symm (fun q => axial2D H W ρy ρx p q * X q.1 q.2)).symm

/-- **Exact Linear-Subspace Normal-Equation Optimality in Frobenius Norm
(`frob_subspace_normal_eq_optimal`):**
For any matrix dictionary `D : Fin K → Rect m n`, target `Target : Rect m n`, and weights `cStar`
satisfying the normal equations `∀ k, frobInner (D k) ((∑ j, cStar j • D j) - Target) = 0`, EVERY
linear combination `∑ j, c j • D j` satisfies exact Pythagorean optimality:
`frobSqRect ((∑ j, c j • D j) - Target) = frobSqRect ((∑ j, cStar j • D j) - Target) + frobSqRect (∑ j, (c j - cStar j) • D j)`. -/
theorem frob_subspace_normal_eq_optimal {K m n : ℕ}
    (D : Fin K → Rect m n) (Target : Rect m n) (cStar : Fin K → ℝ)
    (hnorm : ∀ k : Fin K, frobInner (D k) ((∑ j : Fin K, cStar j • D j) - Target) = 0)
    (c : Fin K → ℝ) :
    let Rstar : Rect m n := (∑ j : Fin K, cStar j • D j) - Target
    let ΔC : Rect m n := ∑ j : Fin K, (c j - cStar j) • D j
    frobSqRect ((∑ j : Fin K, c j • D j) - Target) =
      frobSqRect Rstar + frobSqRect ΔC ∧
    frobSqRect Rstar ≤ frobSqRect ((∑ j : Fin K, c j • D j) - Target) := by
  intro Rstar ΔC
  have hsplit : (∑ j : Fin K, c j • D j) - Target = Rstar + ΔC := by
    ext r col
    simp only [Rstar, ΔC, Matrix.add_apply, Matrix.sub_apply, Matrix.sum_apply,
      Matrix.smul_apply, smul_eq_mul]
    have hsum : ∑ j : Fin K, c j * D j r col =
        (∑ j : Fin K, cStar j * D j r col) + ∑ j : Fin K, (c j - cStar j) * D j r col := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl (fun j _ => by ring)
    linarith
  have horth : frobInner ΔC Rstar = 0 := by
    unfold frobInner
    have hlin : ∑ r : Fin m, ∑ col : Fin n, ΔC r col * Rstar r col =
        ∑ j : Fin K, (c j - cStar j) * frobInner (D j) Rstar := by
      unfold frobInner
      calc ∑ r : Fin m, ∑ col : Fin n, ΔC r col * Rstar r col
          = ∑ r : Fin m, ∑ col : Fin n, ∑ j : Fin K, (c j - cStar j) * (D j r col * Rstar r col) := by
              refine Finset.sum_congr rfl (fun r _ => Finset.sum_congr rfl (fun col _ => ?_))
              simp only [ΔC, Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul, Finset.sum_mul]
              exact Finset.sum_congr rfl (fun j _ => by ring)
        _ = ∑ r : Fin m, ∑ j : Fin K, ∑ col : Fin n, (c j - cStar j) * (D j r col * Rstar r col) :=
              Finset.sum_congr rfl (fun r _ => Finset.sum_comm)
        _ = ∑ j : Fin K, ∑ r : Fin m, ∑ col : Fin n, (c j - cStar j) * (D j r col * Rstar r col) :=
              Finset.sum_comm
        _ = ∑ j : Fin K, (c j - cStar j) * ∑ r : Fin m, ∑ col : Fin n, D j r col * Rstar r col := by
              refine Finset.sum_congr rfl (fun j _ => ?_)
              rw [Finset.mul_sum]
              exact Finset.sum_congr rfl (fun r _ => (Finset.mul_sum ..).symm)
    rw [hlin]
    exact Finset.sum_eq_zero (fun j _ => by rw [hnorm j, mul_zero])
  have hpyth : frobSqRect ((∑ j : Fin K, c j • D j) - Target) = frobSqRect Rstar + frobSqRect ΔC := by
    rw [hsplit]
    unfold frobSqRect frobInner
    simp only [Matrix.add_apply]
    calc ∑ r : Fin m, ∑ col : Fin n, (Rstar r col + ΔC r col) * (Rstar r col + ΔC r col)
        = (∑ r : Fin m, ∑ col : Fin n, Rstar r col * Rstar r col) +
          2 * (∑ r : Fin m, ∑ col : Fin n, ΔC r col * Rstar r col) +
          (∑ r : Fin m, ∑ col : Fin n, ΔC r col * ΔC r col) := by
            trans ∑ r : Fin m, ∑ col : Fin n,
              (Rstar r col * Rstar r col + 2 * (ΔC r col * Rstar r col) + ΔC r col * ΔC r col)
            · exact Finset.sum_congr rfl (fun r _ => Finset.sum_congr rfl (fun col _ => by ring))
            · simp only [Finset.sum_add_distrib, ← Finset.mul_sum]
      _ = (∑ r : Fin m, ∑ col : Fin n, Rstar r col * Rstar r col) +
          (∑ r : Fin m, ∑ col : Fin n, ΔC r col * ΔC r col) := by
            have h0 : ∑ r : Fin m, ∑ col : Fin n, ΔC r col * Rstar r col = 0 := horth
            rw [h0]; ring
  have hΔ_nn : 0 ≤ frobSqRect ΔC := by
    unfold frobSqRect frobInner
    exact Finset.sum_nonneg (fun r _ => Finset.sum_nonneg (fun col _ => mul_self_nonneg _))
  exact ⟨hpyth, by linarith⟩

/-- **Axial `BiExpScan2D` Dictionary Optimality + Rank-`S` Summary Relay Transport Certificate
(`axial_scan_relay_transport_cert`):**
For a finite band dictionary `K_b = axial2DFlat (ρy b) (ρx b)` (`b : Fin B`), linear scan mixture
`K = ∑ b, cStar b • K_b`, teacher attention matrix `A`, rank-`≤ S` summary relay `A_PS * A_SP`,
and residual `E = A - (K + A_PS * A_SP)` with `opNormRect E ≤ ε`:
1. `(A_PS * A_SP).rank ≤ S` (`summary_relay_rank_le`).
2. Action bound: `‖A x - (K + A_PS * A_SP) x‖₂ ≤ ε ‖x‖₂` for all flattened grid signals `x`.
3. **Dictionary normal-equation optimality:** if `cStar` satisfies the channel-metric `F` normal
   equations against `A`, then `K` globally minimizes `frobSqRect (((∑ b, c b • K_b) - A) * F)`.
4. **Matching Eckart–Young spectral lower bound:** if `A - K` has `S + 1` singular values `≥ σ ≥ 0`,
   then EVERY rank-`≤ S` summary relay satisfies `σ ≤ opNormRect (A - K - A_PS * A_SP)`. -/
theorem axial_scan_relay_transport_cert {H W B S d : ℕ}
    (ρy ρx : Fin B → ℝ) (cStar : Fin B → ℝ)
    (A : Rect (H * W) (H * W)) (A_PS : Rect (H * W) S) (A_SP : Rect S (H * W))
    (F : Rect (H * W) d) {ε : ℝ}
    (hE : opNormRect (A - ((∑ b : Fin B, cStar b • axial2DFlat (H := H) (W := W) (ρy b) (ρx b)) +
      A_PS * A_SP)) ≤ ε) :
    let K : Rect (H * W) (H * W) :=
      ∑ b : Fin B, cStar b • axial2DFlat (H := H) (W := W) (ρy b) (ρx b)
    (A_PS * A_SP).rank ≤ S ∧
    (∀ x : Fin (H * W) → ℝ,
      Real.sqrt (normSq (vecSub (A.mulVec x) ((K + A_PS * A_SP).mulVec x))) ≤
        ε * Real.sqrt (normSq x)) ∧
    ((∀ k : Fin B,
        frobInner (axial2DFlat (H := H) (W := W) (ρy k) (ρx k) * F) ((K - A) * F) = 0) →
      ∀ c : Fin B → ℝ,
        frobSqRect ((K - A) * F) ≤
          frobSqRect (((∑ b : Fin B, c b • axial2DFlat (H := H) (W := W) (ρy b) (ρx b)) - A) * F)) ∧
    (∀ (Tidx : Finset (Fin (H * W))) {σ : ℝ},
      Tidx.card = S + 1 → 0 ≤ σ → (∀ i ∈ Tidx, σ ≤ svdSingVal (A - K) i) →
      σ ≤ opNormRect (A - K - A_PS * A_SP)) := by
  intro K
  have hrank : (A_PS * A_SP).rank ≤ S := summary_relay_rank_le A_PS A_SP
  have hact : ∀ x : Fin (H * W) → ℝ,
      Real.sqrt (normSq (vecSub (A.mulVec x) ((K + A_PS * A_SP).mulVec x))) ≤
        ε * Real.sqrt (normSq x) := by
    intro x
    have hvec : vecSub (A.mulVec x) ((K + A_PS * A_SP).mulVec x) =
        (A - (K + A_PS * A_SP)).mulVec x := by
      funext i; simp only [vecSub, Matrix.sub_mulVec, Pi.sub_apply]
    rw [hvec]
    exact (sqrt_normSq_mulVec_le_opNorm _ x).trans
      (mul_le_mul_of_nonneg_right hE (Real.sqrt_nonneg _))
  have hdict :
      (∀ k : Fin B,
        frobInner (axial2DFlat (H := H) (W := W) (ρy k) (ρx k) * F) ((K - A) * F) = 0) →
      ∀ c : Fin B → ℝ,
        frobSqRect ((K - A) * F) ≤
          frobSqRect (((∑ b : Fin B, c b • axial2DFlat (H := H) (W := W) (ρy b) (ρx b)) - A) * F) := by
    intro hnorm c
    have hmul_sum : ∀ w : Fin B → ℝ,
        ((∑ b : Fin B, w b • axial2DFlat (H := H) (W := W) (ρy b) (ρx b)) - A) * F =
        (∑ b : Fin B, w b • (axial2DFlat (H := H) (W := W) (ρy b) (ρx b) * F)) - A * F := by
      intro w
      ext r col
      simp only [Matrix.sub_apply, Matrix.mul_apply, Matrix.sum_apply, Matrix.smul_apply,
        smul_eq_mul]
      have h1 :
          ∑ k : Fin (H * W), ((∑ b : Fin B, w b * axial2DFlat (H := H) (W := W) (ρy b) (ρx b) r k) -
            A r k) * F k col =
          (∑ b : Fin B, w b * ∑ k : Fin (H * W),
              axial2DFlat (H := H) (W := W) (ρy b) (ρx b) r k * F k col) -
          ∑ k : Fin (H * W), A r k * F k col := by
        calc ∑ k : Fin (H * W), ((∑ b : Fin B, w b * axial2DFlat (H := H) (W := W) (ρy b) (ρx b) r k) -
              A r k) * F k col
            = (∑ k : Fin (H * W), (∑ b : Fin B, w b * axial2DFlat (H := H) (W := W) (ρy b) (ρx b) r k) * F k col) -
              ∑ k : Fin (H * W), A r k * F k col := by
                rw [← Finset.sum_sub_distrib]
                exact Finset.sum_congr rfl (fun k _ => by ring)
          _ = (∑ b : Fin B, w b * ∑ k : Fin (H * W),
                axial2DFlat (H := H) (W := W) (ρy b) (ρx b) r k * F k col) -
              ∑ k : Fin (H * W), A r k * F k col := by
                congr 1
                calc ∑ k : Fin (H * W), (∑ b : Fin B, w b * axial2DFlat (H := H) (W := W) (ρy b) (ρx b) r k) * F k col
                    = ∑ k : Fin (H * W), ∑ b : Fin B, w b * (axial2DFlat (H := H) (W := W) (ρy b) (ρx b) r k * F k col) := by
                        refine Finset.sum_congr rfl (fun k _ => ?_)
                        rw [Finset.sum_mul]
                        exact Finset.sum_congr rfl (fun b _ => by ring)
                  _ = ∑ b : Fin B, ∑ k : Fin (H * W), w b * (axial2DFlat (H := H) (W := W) (ρy b) (ρx b) r k * F k col) :=
                        Finset.sum_comm
                  _ = ∑ b : Fin B, w b * ∑ k : Fin (H * W), axial2DFlat (H := H) (W := W) (ρy b) (ρx b) r k * F k col :=
                        Finset.sum_congr rfl (fun b _ => (Finset.mul_sum ..).symm)
      exact h1
    rw [hmul_sum cStar, hmul_sum c]
    have hnorm' : ∀ k : Fin B,
        frobInner (axial2DFlat (H := H) (W := W) (ρy k) (ρx k) * F)
          ((∑ b : Fin B, cStar b • (axial2DFlat (H := H) (W := W) (ρy b) (ρx b) * F)) - A * F) = 0 := by
      intro k
      rw [← hmul_sum cStar]
      exact hnorm k
    exact (frob_subspace_normal_eq_optimal
      (fun b => axial2DFlat (H := H) (W := W) (ρy b) (ρx b) * F) (A * F) cStar hnorm' c).2
  have hlow : ∀ (Tidx : Finset (Fin (H * W))) {σ : ℝ},
      Tidx.card = S + 1 → 0 ≤ σ → (∀ i ∈ Tidx, σ ≤ svdSingVal (A - K) i) →
      σ ≤ opNormRect (A - K - A_PS * A_SP) := by
    intro Tidx σ hcard hσ hsv
    exact eckart_young_spectral_lower (A - K) (A_PS * A_SP) Tidx hcard hσ hsv hrank
  exact ⟨hrank, hact, hdict, hlow⟩

/-- **Arbitrary-Depth End-to-End Logit-Rank Lower Bound (`logit_rank_lower_bound`):**
For teacher logit panel `Z_T : Rect V N`, ANY student (of arbitrary nonlinear depth!) whose
linear head has width `dS` (`Z_S = W_head * H_hid + b 1ᵀ`), vocabulary projector `P_V : Rect V V`,
and sample-centering projector `P_N : Rect N N` annihilating constant rows (`P_Nᵀ 1 = 0`):
1. `(P_V * Z_S * P_N).rank ≤ dS`.
2. Whenever `P_V * Z_T * P_N` has `dS + 1` singular values `≥ σ ≥ 0`,
   `σ ≤ opNormRect (P_V * (Z_T - Z_S) * P_N)`. -/
theorem logit_rank_lower_bound {V N dS : ℕ}
    (Z_T : Rect V N) (W_head : Rect V dS) (H_hid : Rect dS N) (b : Fin V → ℝ)
    (P_V : Rect V V) (P_N : Rect N N)
    (hPN : P_N.transpose.mulVec (fun _ => (1 : ℝ)) = 0)
    (Tidx : Finset (Fin N)) {σ : ℝ}
    (hcard : Tidx.card = dS + 1) (hσ : 0 ≤ σ)
    (hsv : ∀ i ∈ Tidx, σ ≤ svdSingVal (P_V * Z_T * P_N) i) :
    let Z_S : Rect V N := W_head * H_hid + Matrix.of fun v _ => b v
    (P_V * Z_S * P_N).rank ≤ dS ∧
    σ ≤ opNormRect (P_V * (Z_T - Z_S) * P_N) := by
  intro Z_S
  have hbias_zero : (Matrix.of fun v (_ : Fin N) => b v) * P_N = 0 := by
    ext v j
    simp only [Matrix.mul_apply, Matrix.of_apply, Matrix.zero_apply]
    have hcol : ∑ k : Fin N, P_N k j = 0 := by
      have hj := congrFun hPN j
      simpa [Matrix.mulVec, dotProduct, Matrix.transpose_apply] using hj
    rw [← Finset.mul_sum, hcol, mul_zero]
  have hZS_proj : P_V * Z_S * P_N = (P_V * W_head) * (H_hid * P_N) := by
    dsimp only [Z_S]
    rw [Matrix.mul_add, Matrix.add_mul]
    have h2 : P_V * (Matrix.of fun v (_ : Fin N) => b v) * P_N = 0 := by
      rw [Matrix.mul_assoc, hbias_zero, Matrix.mul_zero]
    rw [h2, add_zero]
    simp only [Matrix.mul_assoc]
  have hrank : (P_V * Z_S * P_N).rank ≤ dS := by
    rw [hZS_proj]
    exact (Matrix.rank_mul_le_left (P_V * W_head) (H_hid * P_N)).trans
      (Matrix.rank_le_width (P_V * W_head))
  have hdiff : P_V * (Z_T - Z_S) * P_N = P_V * Z_T * P_N - P_V * Z_S * P_N := by
    rw [Matrix.mul_sub, Matrix.sub_mul]
  rw [hdiff]
  exact ⟨hrank, eckart_young_spectral_lower (P_V * Z_T * P_N) (P_V * Z_S * P_N) Tidx hcard hσ hsv hrank⟩

end HardLowerBoundsAndObstructions

/-! ## §6. Constructive Transport Optimality, Oscillatory RoPE & O6 Primal-Dual Healing -/

section ConstructiveTransportsAndHealing

/-- **Empirical `Σ`-Sketch Multiplicative Near-Optimality (`weightedErr_empirical_transfer`):**
Under multiplicative sketch equivalence `(1 - ε) J(C) ≤ Jhat(C) ≤ (1 + ε) J(C)` (`0 ≤ ε < 1`)
on an admissible family, every `(1 + ξ)`-approximate empirical minimizer `Chat` (`0 ≤ ξ`) obeys
`J(Chat) ≤ ((1 + ξ) * (1 + ε) / (1 - ε)) * J(C)` for EVERY admissible `C`. -/
theorem weightedErr_empirical_transfer {α : Type*}
    (admissible : α → Prop) (J Jhat : α → ℝ) (Chat : α) {ε ξ : ℝ}
    (hε_lt : ε < 1) (hξ_nn : 0 ≤ ξ)
    (hJ_nn : ∀ C, admissible C → 0 ≤ J C)
    (hsandwich : ∀ C, admissible C → (1 - ε) * J C ≤ Jhat C ∧ Jhat C ≤ (1 + ε) * J C)
    (hChat_adm : admissible Chat)
    (hChat_opt : ∀ C, admissible C → Jhat Chat ≤ (1 + ξ) * Jhat C) :
    ∀ C, admissible C → J Chat ≤ ((1 + ξ) * (1 + ε) / (1 - ε)) * J C := by
  intro C hC
  have h1mε : 0 < 1 - ε := by linarith
  have hlo := (hsandwich Chat hChat_adm).1
  have hhi := (hsandwich C hC).2
  have hopt := hChat_opt C hC
  have hcomb : (1 - ε) * J Chat ≤ (1 + ξ) * (1 + ε) * J C := by
    calc (1 - ε) * J Chat
        ≤ Jhat Chat := hlo
      _ ≤ (1 + ξ) * Jhat C := hopt
      _ ≤ (1 + ξ) * ((1 + ε) * J C) := mul_le_mul_of_nonneg_left hhi (by linarith)
      _ = (1 + ξ) * (1 + ε) * J C := by ring
  have hJ_nonneg := hJ_nn C hC
  have hdiv : ((1 + ξ) * (1 + ε) / (1 - ε)) * J C = ((1 + ξ) * (1 + ε) * J C) / (1 - ε) := by ring
  rw [hdiv, le_div_iff₀ h1mε]
  linarith

/-- Covariance-weighted squared Frobenius energy `tr(E Σ Eᵀ) = ∑_r ⟨E_{r,:}, Σ E_{r,:}⟩`. -/
def weightedFrobSq {m n : ℕ} (E : Rect m n) (SigmaMat : Rect n n) : ℝ :=
  ∑ r : Fin m, dotProduct (fun c => E r c) (SigmaMat.mulVec (fun c => E r c))

/-- **Loewner Covariance-Sandwich Transfer Wrapper (`cov_sandwich_weightedFrob_transfer`):**
If `(1 - ε) Σ ≼ Σ̂ ≼ (1 + ε) Σ` in quadratic forms on `ℝ^n`, then `weightedFrobSq` satisfies the
exact multiplicative sandwich for EVERY residual matrix `E : Rect m n`, directly instantiating
`weightedErr_empirical_transfer`. -/
theorem cov_sandwich_weightedFrob_transfer {m n : ℕ}
    (SigmaTrue SigmaHat : Rect n n) {ε : ℝ}
    (hPSD : ∀ v : Fin n → ℝ, 0 ≤ dotProduct v (SigmaTrue.mulVec v))
    (hsand : ∀ v : Fin n → ℝ,
      (1 - ε) * dotProduct v (SigmaTrue.mulVec v) ≤ dotProduct v (SigmaHat.mulVec v) ∧
      dotProduct v (SigmaHat.mulVec v) ≤ (1 + ε) * dotProduct v (SigmaTrue.mulVec v))
    (E : Rect m n) :
    0 ≤ weightedFrobSq E SigmaTrue ∧
    (1 - ε) * weightedFrobSq E SigmaTrue ≤ weightedFrobSq E SigmaHat ∧
    weightedFrobSq E SigmaHat ≤ (1 + ε) * weightedFrobSq E SigmaTrue := by
  unfold weightedFrobSq
  refine ⟨Finset.sum_nonneg (fun r _ => hPSD _), ?_, ?_⟩
  · rw [Finset.mul_sum]
    exact Finset.sum_le_sum (fun r _ => (hsand _).1)
  · rw [Finset.mul_sum]
    exact Finset.sum_le_sum (fun r _ => (hsand _).2)

/-- **Exact Normal-Equation Least-Squares Optimality (`normal_eq_leastSquares_optimal`):**
If `Aᵀ (A x* - b) = 0`, then for EVERY `x : Fin n → ℝ`:
`‖A x - b‖₂² = ‖A x* - b‖₂² + ‖A (x - x*)‖₂²`, hence `x*` is a global minimizer. -/
theorem normal_eq_leastSquares_optimal {m n : ℕ}
    (A : Rect m n) (b : Fin m → ℝ) (xStar : Fin n → ℝ)
    (hnorm : A.transpose.mulVec (vecSub (A.mulVec xStar) b) = 0)
    (x : Fin n → ℝ) :
    normSq (vecSub (A.mulVec x) b) =
      normSq (vecSub (A.mulVec xStar) b) + normSq (A.mulVec (vecSub x xStar)) ∧
    normSq (vecSub (A.mulVec xStar) b) ≤ normSq (vecSub (A.mulVec x) b) := by
  set rStar : Fin m → ℝ := vecSub (A.mulVec xStar) b
  set dVec : Fin m → ℝ := A.mulVec (vecSub x xStar)
  have hsplit : ∀ i : Fin m, vecSub (A.mulVec x) b i = rStar i + dVec i := by
    intro i
    dsimp only [rStar, dVec, vecSub]
    have hlin : A.mulVec (vecSub x xStar) i = A.mulVec x i - A.mulVec xStar i := by
      simp only [Matrix.mulVec, dotProduct, vecSub]
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl (fun j _ => by ring)
    rw [hlin]; ring
  have horth : dotProduct dVec rStar = 0 := by
    dsimp only [dVec]
    rw [dotProduct_mulVec_adjoint, hnorm]
    simp [dotProduct]
  have hpyth : normSq (vecSub (A.mulVec x) b) = normSq rStar + normSq dVec := by
    unfold normSq
    calc ∑ i : Fin m, vecSub (A.mulVec x) b i ^ 2
        = ∑ i : Fin m, (rStar i ^ 2 + 2 * (dVec i * rStar i) + dVec i ^ 2) :=
            Finset.sum_congr rfl (fun i _ => by rw [hsplit i]; ring)
      _ = (∑ i : Fin m, rStar i ^ 2) + 2 * dotProduct dVec rStar + (∑ i : Fin m, dVec i ^ 2) := by
            unfold dotProduct; simp only [Finset.sum_add_distrib, ← Finset.mul_sum]
      _ = (∑ i : Fin m, rStar i ^ 2) + (∑ i : Fin m, dVec i ^ 2) := by rw [horth]; ring
  exact ⟨hpyth, by linarith [normSq_nonneg dVec]⟩

/-- Basis block matrix `E_{s,i,j}` for the `(s, i, j)` middle-factor coordinate of `closDense`:
block `(i, j)` equals `B3 i * diag(e_s) * B1 j` and all other blocks are zero. -/
def closBasisMat {a b : ℕ}
    (B1 : Fin b → Rect a a) (B3 : Fin b → Rect a a)
    (s : Fin a) (i j : Fin b) : Rect (b * a) (b * a) :=
  blockAssemble fun i' j' =>
    if i' = i ∧ j' = j then Matrix.of fun p q => B3 i p s * B1 j s q else 0

/-- Exact linearity decomposition of `closDense` in the middle factor `B2`. -/
theorem closDense_eq_sum_basis {a b : ℕ}
    (B1 : Fin b → Rect a a) (B2 : Fin a → Rect b b) (B3 : Fin b → Rect a a) :
    closDense B1 B2 B3 =
      ∑ idx : Fin (a * (b * b)),
        let s : Fin a := (finProdFinEquiv.symm idx).1
        let ij : Fin b × Fin b := finProdFinEquiv.symm (finProdFinEquiv.symm idx).2
        B2 s ij.1 ij.2 • closBasisMat B1 B3 s ij.1 ij.2 := by
  refine (blockAssemble_blockExtract _).symm.trans
    ((congrArg blockAssemble ?_).trans (blockAssemble_blockExtract _))
  funext i j
  ext p q
  rw [blockExtract_closDense]
  have hsum_blk :
      blockExtract (∑ idx : Fin (a * (b * b)),
        let s : Fin a := (finProdFinEquiv.symm idx).1
        let ij : Fin b × Fin b := finProdFinEquiv.symm (finProdFinEquiv.symm idx).2
        B2 s ij.1 ij.2 • closBasisMat B1 B3 s ij.1 ij.2) i j p q =
      ∑ idx : Fin (a * (b * b)),
        let s : Fin a := (finProdFinEquiv.symm idx).1
        let ij : Fin b × Fin b := finProdFinEquiv.symm (finProdFinEquiv.symm idx).2
        B2 s ij.1 ij.2 * blockExtract (closBasisMat B1 B3 s ij.1 ij.2) i j p q := by
    unfold blockExtract
    simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]
  rw [hsum_blk]
  have hreidx :
      (∑ idx : Fin (a * (b * b)),
        let s : Fin a := (finProdFinEquiv.symm idx).1
        let ij : Fin b × Fin b := finProdFinEquiv.symm (finProdFinEquiv.symm idx).2
        B2 s ij.1 ij.2 * blockExtract (closBasisMat B1 B3 s ij.1 ij.2) i j p q) =
      ∑ s : Fin a, ∑ i' : Fin b, ∑ j' : Fin b,
        B2 s i' j' * blockExtract (closBasisMat B1 B3 s i' j') i j p q := by
    rw [Equiv.sum_comp finProdFinEquiv.symm
      (fun u : Fin a × Fin (b * b) =>
        B2 u.1 (finProdFinEquiv.symm u.2).1 (finProdFinEquiv.symm u.2).2 *
        blockExtract (closBasisMat B1 B3 u.1 (finProdFinEquiv.symm u.2).1 (finProdFinEquiv.symm u.2).2) i j p q)]
    rw [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl (fun s _ => ?_)
    rw [Equiv.sum_comp finProdFinEquiv.symm
      (fun v : Fin b × Fin b => B2 s v.1 v.2 * blockExtract (closBasisMat B1 B3 s v.1 v.2) i j p q)]
    rw [Fintype.sum_prod_type]
  rw [hreidx]
  have hrhs_s : ∀ s : Fin a,
      (∑ i' : Fin b, ∑ j' : Fin b,
        B2 s i' j' * blockExtract (closBasisMat B1 B3 s i' j') i j p q) =
      B3 i p s * B2 s i j * B1 j s q := by
    intro s
    rw [Finset.sum_eq_single i]
    · rw [Finset.sum_eq_single j]
      · unfold closBasisMat
        rw [blockExtract_blockAssemble]
        simp only [and_self, ↓reduceIte, Matrix.of_apply]
        ring
      · intro j' _ hj'
        unfold closBasisMat
        rw [blockExtract_blockAssemble]
        simp [Ne.symm hj']
      · intro h; exact absurd (Finset.mem_univ j) h
    · intro i' _ hi'
      refine Finset.sum_eq_zero (fun j' _ => ?_)
      unfold closBasisMat
      rw [blockExtract_blockAssemble]
      simp [Ne.symm hi']
    · intro h; exact absurd (Finset.mem_univ i) h
  simp_rw [hrhs_s]
  simp only [Matrix.mul_apply, Matrix.diagonal_apply]
  refine Finset.sum_congr rfl (fun s _ => ?_)
  rw [Finset.sum_eq_single s]
  · simp
  · intro t _ hts; simp [hts]
  · intro h; exact absurd (Finset.mem_univ s) h

/-- **Weighted Clos-3 Middle-Factor Global Least-Squares Optimality
(`clos3_weighted_leastSquares_optimal`):**
Fixing outer Clos factors `(B1, B3)` and ANY metric weight matrices `(G_left, S_right)`, if the
middle factor `B2Star` satisfies the block-Frobenius normal equations
`∀ s i j, frobInner (G_left * closBasisMat B1 B3 s i j * S_right) (G_left * (closDense B1 B2Star B3 - W) * S_right) = 0`,
then for EVERY middle factor `B2`:
`frobSqRect (G_left * (closDense B1 B2 B3 - W) * S_right) = frobSqRect (G_left * (closDense B1 B2Star B3 - W) * S_right) + frobSqRect (G_left * closDense B1 (B2 - B2Star) B3 * S_right)`. -/
theorem clos3_weighted_leastSquares_optimal {a b m k : ℕ}
    (B1 : Fin b → Rect a a) (B3 : Fin b → Rect a a)
    (G_left : Rect m (b * a)) (S_right : Rect (b * a) k)
    (W : Rect (b * a) (b * a)) (B2Star : Fin a → Rect b b)
    (hnorm : ∀ (s : Fin a) (i j : Fin b),
      frobInner (G_left * closBasisMat B1 B3 s i j * S_right)
        (G_left * (closDense B1 B2Star B3 - W) * S_right) = 0)
    (B2 : Fin a → Rect b b) :
    frobSqRect (G_left * (closDense B1 B2 B3 - W) * S_right) =
      frobSqRect (G_left * (closDense B1 B2Star B3 - W) * S_right) +
      frobSqRect (G_left * closDense B1 (fun s => B2 s - B2Star s) B3 * S_right) ∧
    frobSqRect (G_left * (closDense B1 B2Star B3 - W) * S_right) ≤
      frobSqRect (G_left * (closDense B1 B2 B3 - W) * S_right) := by
  let D : Fin (a * (b * b)) → Rect m k := fun idx =>
    let s := (finProdFinEquiv.symm idx).1
    let ij := finProdFinEquiv.symm (finProdFinEquiv.symm idx).2
    G_left * closBasisMat B1 B3 s ij.1 ij.2 * S_right
  let cOf : (Fin a → Rect b b) → Fin (a * (b * b)) → ℝ := fun M idx =>
    let s := (finProdFinEquiv.symm idx).1
    let ij := finProdFinEquiv.symm (finProdFinEquiv.symm idx).2
    M s ij.1 ij.2
  have hlin : ∀ M : Fin a → Rect b b,
      G_left * closDense B1 M B3 * S_right = ∑ idx : Fin (a * (b * b)), cOf M idx • D idx := by
    intro M
    rw [closDense_eq_sum_basis B1 M B3]
    ext r col
    simp only [Matrix.mul_apply, Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul, cOf, D]
    calc ∑ t : Fin (b * a), (∑ u : Fin (b * a), G_left r u *
            ∑ idx : Fin (a * (b * b)),
              M (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm (finProdFinEquiv.symm idx).2).1
                (finProdFinEquiv.symm (finProdFinEquiv.symm idx).2).2 *
              closBasisMat B1 B3 (finProdFinEquiv.symm idx).1
                (finProdFinEquiv.symm (finProdFinEquiv.symm idx).2).1
                (finProdFinEquiv.symm (finProdFinEquiv.symm idx).2).2 u t) * S_right t col
        = ∑ t : Fin (b * a), ∑ u : Fin (b * a), ∑ idx : Fin (a * (b * b)),
            M (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm (finProdFinEquiv.symm idx).2).1
              (finProdFinEquiv.symm (finProdFinEquiv.symm idx).2).2 *
            (G_left r u *
              closBasisMat B1 B3 (finProdFinEquiv.symm idx).1
                (finProdFinEquiv.symm (finProdFinEquiv.symm idx).2).1
                (finProdFinEquiv.symm (finProdFinEquiv.symm idx).2).2 u t * S_right t col) := by
            refine Finset.sum_congr rfl (fun t _ => ?_)
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl (fun u _ => ?_)
            rw [Finset.mul_sum, Finset.sum_mul]
            exact Finset.sum_congr rfl (fun idx _ => by ring)
      _ = ∑ idx : Fin (a * (b * b)),
            M (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm (finProdFinEquiv.symm idx).2).1
              (finProdFinEquiv.symm (finProdFinEquiv.symm idx).2).2 *
            ∑ t : Fin (b * a), (∑ u : Fin (b * a), G_left r u *
              closBasisMat B1 B3 (finProdFinEquiv.symm idx).1
                (finProdFinEquiv.symm (finProdFinEquiv.symm idx).2).1
                (finProdFinEquiv.symm (finProdFinEquiv.symm idx).2).2 u t) * S_right t col := by
            trans ∑ t : Fin (b * a), ∑ idx : Fin (a * (b * b)), ∑ u : Fin (b * a),
              M (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm (finProdFinEquiv.symm idx).2).1
                (finProdFinEquiv.symm (finProdFinEquiv.symm idx).2).2 *
              (G_left r u *
                closBasisMat B1 B3 (finProdFinEquiv.symm idx).1
                  (finProdFinEquiv.symm (finProdFinEquiv.symm idx).2).1
                  (finProdFinEquiv.symm (finProdFinEquiv.symm idx).2).2 u t * S_right t col)
            · exact Finset.sum_congr rfl (fun t _ => Finset.sum_comm)
            · rw [Finset.sum_comm]
              refine Finset.sum_congr rfl (fun idx _ => ?_)
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl (fun t _ => ?_)
              rw [Finset.sum_mul, Finset.mul_sum]
  have hsub_eq : ∀ M : Fin a → Rect b b,
      G_left * (closDense B1 M B3 - W) * S_right =
        (∑ idx : Fin (a * (b * b)), cOf M idx • D idx) - G_left * W * S_right := by
    intro M
    rw [Matrix.mul_sub, Matrix.sub_mul, hlin M]
  have hdiff_eq :
      G_left * closDense B1 (fun s => B2 s - B2Star s) B3 * S_right =
        ∑ idx : Fin (a * (b * b)), (cOf B2 idx - cOf B2Star idx) • D idx := by
    rw [hlin (fun s => B2 s - B2Star s)]
    refine Finset.sum_congr rfl (fun idx _ => ?_)
    rfl
  have hnorm' : ∀ idx : Fin (a * (b * b)),
      frobInner (D idx) ((∑ j : Fin (a * (b * b)), cOf B2Star j • D j) - G_left * W * S_right) = 0 := by
    intro idx
    rw [← hsub_eq B2Star]
    exact hnorm _ _ _
  have hopt := frob_subspace_normal_eq_optimal D (G_left * W * S_right) (cOf B2Star) hnorm' (cOf B2)
  rw [hsub_eq B2, hsub_eq B2Star, hdiff_eq]
  exact hopt

/-- **Downstream-Metric Doubly-Weighted Rank-`r` Optimality Certificate
(`downstream_doublyWeighted_opt_cert`):**
For any teacher residual operator `W : Rect m n`, invertible left downstream metric factor
`G_sqrt : Rect m m` (`G_sqrt * G_inv = 1`), invertible right input metric factor
`S_sqrt : Rect n n` (`S_inv * S_sqrt = 1`), and any retained SVD mode subset `S : Finset (Fin n)`
with `S.card ≤ r` and tail bound `∀ i ∉ S, svdSingVal (G_sqrt * W * S_sqrt) i ≤ η` (`0 ≤ η`):
1. `C_star := G_inv * svdTruncateSet (G_sqrt * W * S_sqrt) S * S_inv` has `C_star.rank ≤ r`.
2. **Constructive upper bound:** `opNormRect (G_sqrt * (W - C_star) * S_sqrt) ≤ η`.
3. **Matching Eckart–Young lower bound:** if `G_sqrt * W * S_sqrt` has `r + 1` singular values
   `≥ σ ≥ 0`, then EVERY `C : Rect m n` with `C.rank ≤ r` obeys
   `σ ≤ opNormRect (G_sqrt * (W - C) * S_sqrt)`. -/
theorem downstream_doublyWeighted_opt_cert {m n r : ℕ}
    (W : Rect m n) (G_sqrt G_inv : Rect m m) (S_sqrt S_inv : Rect n n)
    (hG : G_sqrt * G_inv = 1) (hS : S_inv * S_sqrt = 1)
    (S : Finset (Fin n)) (hcard : S.card ≤ r)
    {η : ℝ} (hη : 0 ≤ η)
    (hdrop : ∀ i : Fin n, i ∉ S → svdSingVal (G_sqrt * W * S_sqrt) i ≤ η) :
    let W_tilde : Rect m n := G_sqrt * W * S_sqrt
    let C_star : Rect m n := G_inv * svdTruncateSet W_tilde S * S_inv
    C_star.rank ≤ r ∧
    opNormRect (G_sqrt * (W - C_star) * S_sqrt) ≤ η ∧
    (∀ (Tidx : Finset (Fin n)) {σ : ℝ},
      Tidx.card = r + 1 → 0 ≤ σ → (∀ i ∈ Tidx, σ ≤ svdSingVal W_tilde i) →
      ∀ C : Rect m n, C.rank ≤ r →
        σ ≤ opNormRect (G_sqrt * (W - C) * S_sqrt)) := by
  intro W_tilde C_star
  obtain ⟨B, Af, hBA⟩ := svdTruncateSet_exists_rect_factors W_tilde S hcard
  have hrank_star : C_star.rank ≤ r := by
    have hfac : C_star = (G_inv * B) * (Af.transpose * S_inv) := by
      dsimp only [C_star]
      rw [← hBA]
      simp only [Matrix.mul_assoc]
    rw [hfac]
    exact (Matrix.rank_mul_le_left _ _).trans (Matrix.rank_le_width (G_inv * B))
  have hres : G_sqrt * (W - C_star) * S_sqrt = W_tilde - svdTruncateSet W_tilde S := by
    rw [Matrix.mul_sub, Matrix.sub_mul]
    congr 1
    dsimp only [C_star]
    calc G_sqrt * (G_inv * svdTruncateSet W_tilde S * S_inv) * S_sqrt
        = (G_sqrt * G_inv) * svdTruncateSet W_tilde S * (S_inv * S_sqrt) := by
            simp only [Matrix.mul_assoc]
      _ = svdTruncateSet W_tilde S := by rw [hG, hS, Matrix.one_mul, Matrix.mul_one]
  have hup : opNormRect (G_sqrt * (W - C_star) * S_sqrt) ≤ η := by
    rw [hres]
    exact svdTruncateSet_residual_opNorm_le W_tilde S hη hdrop
  have hlow : ∀ (Tidx : Finset (Fin n)) {σ : ℝ},
      Tidx.card = r + 1 → 0 ≤ σ → (∀ i ∈ Tidx, σ ≤ svdSingVal W_tilde i) →
      ∀ C : Rect m n, C.rank ≤ r →
        σ ≤ opNormRect (G_sqrt * (W - C) * S_sqrt) := by
    intro Tidx σ hTcard hσ hTsv C hCrank
    have hCr : (G_sqrt * C * S_sqrt).rank ≤ r :=
      (Matrix.rank_mul_le_left _ _).trans ((Matrix.rank_mul_le_right _ _).trans hCrank)
    have hrew : G_sqrt * (W - C) * S_sqrt = W_tilde - G_sqrt * C * S_sqrt := by
      rw [Matrix.mul_sub, Matrix.sub_mul]
    rw [hrew]
    exact eckart_young_spectral_lower W_tilde (G_sqrt * C * S_sqrt) Tidx hTcard hσ hTsv hCr
  exact ⟨hrank_star, hup, hlow⟩

/-- Exact derivative function of `siluAct`: `(1 + e^{-x} + x e^{-x}) / (1 + e^{-x})²`. -/
noncomputable def siluDeriv (x : ℝ) : ℝ :=
  (1 + Real.exp (-x) + x * Real.exp (-x)) / (1 + Real.exp (-x)) ^ 2

/-- `HasDerivAt` certificate for `siluAct` at every real `x`. -/
private theorem hasDerivAt_siluAct (x : ℝ) : HasDerivAt siluAct (siluDeriv x) x := by
  have hden_pos : 0 < 1 + Real.exp (-x) := by linarith [Real.exp_pos (-x)]
  have hneg : HasDerivAt (fun t : ℝ => -t) (-1) x := (hasDerivAt_id x).neg
  have hexp : HasDerivAt (fun t : ℝ => Real.exp (-t)) (Real.exp (-x) * (-1)) x :=
    (Real.hasDerivAt_exp (-x)).comp x hneg
  have hden : HasDerivAt (fun t : ℝ => 1 + Real.exp (-t)) (0 + Real.exp (-x) * (-1)) x :=
    (hasDerivAt_const x (1 : ℝ)).add hexp
  have hdiv : HasDerivAt (fun t : ℝ => t / (1 + Real.exp (-t)))
      ((1 * (1 + Real.exp (-x)) - x * (0 + Real.exp (-x) * (-1))) / (1 + Real.exp (-x)) ^ 2) x :=
    (hasDerivAt_id x).div hden (ne_of_gt hden_pos)
  have hfun : siluAct = fun t : ℝ => t / (1 + Real.exp (-t)) := rfl
  rw [hfun]
  have hval : (1 * (1 + Real.exp (-x)) - x * (0 + Real.exp (-x) * (-1))) / (1 + Real.exp (-x)) ^ 2 =
      siluDeriv x := by
    unfold siluDeriv; ring
  rwa [hval] at hdiv

/-- Global derivative bounds `-1 / 10 ≤ siluDeriv x ≤ 11 / 10` for EVERY `x : ℝ`. -/
private theorem siluDeriv_bounds (x : ℝ) :
    -(1 / 10 : ℝ) ≤ siluDeriv x ∧ siluDeriv x ≤ 11 / 10 := by
  have hupper : ∀ y : ℝ, siluDeriv y ≤ 11 / 10 := by
    intro y
    have hE_pos : 0 < Real.exp y := Real.exp_pos y
    have hEm_pos : 0 < Real.exp (-y) := Real.exp_pos (-y)
    have hden_pos : 0 < 1 + Real.exp (-y) := by linarith
    have h11_le : (11 : ℝ) ≤ Real.exp (12 / 5 : ℝ) := by
      have hsum := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 12 / 5) 9
      have hval : (11 : ℝ) ≤ ∑ i ∈ Finset.range 9, (12 / 5 : ℝ) ^ i / (i.factorial : ℝ) := by
        simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, Nat.factorial]
        norm_num
      exact hval.trans hsum
    have hlog11_le : Real.log 11 ≤ 12 / 5 := by
      rw [← Real.log_exp (12 / 5 : ℝ)]
      exact Real.log_le_log (by norm_num) h11_le
    set t : ℝ := y - Real.log 11
    have ht1 : 11 * (1 + t) ≤ Real.exp y := by
      have hy : y = Real.log 11 + t := by dsimp only [t]; ring
      rw [hy, Real.exp_add, Real.exp_log (by norm_num : (0 : ℝ) < 11)]
      exact mul_le_mul_of_nonneg_left (by linarith [Real.add_one_le_exp t]) (by norm_num)
    have ht2 : 1 - t ≤ 11 * Real.exp (-y) := by
      have hy : -y = -Real.log 11 + (-t) := by dsimp only [t]; ring
      rw [hy, Real.exp_add, Real.exp_neg, Real.exp_log (by norm_num : (0 : ℝ) < 11)]
      have hmul : (11 : ℝ) * ((11 : ℝ)⁻¹ * Real.exp (-t)) = Real.exp (-t) := by ring
      rw [hmul]
      linarith [Real.add_one_le_exp (-t)]
    have hkey : 10 * y ≤ Real.exp y + 12 + 11 * Real.exp (-y) := by
      have hcomb : 12 + 10 * t ≤ Real.exp y + 11 * Real.exp (-y) := by linarith
      dsimp only [t] at hcomb
      linarith
    have hexp_mul : Real.exp y * Real.exp (-y) = 1 := by
      rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    unfold siluDeriv
    rw [div_le_div_iff₀ (sq_pos_of_pos hden_pos) (by norm_num : (0 : ℝ) < 10)]
    have hmul_key : 10 * y * Real.exp (-y) ≤ 1 + 12 * Real.exp (-y) + 11 * Real.exp (-y) ^ 2 := by
      have h1 := mul_le_mul_of_nonneg_right hkey (le_of_lt hEm_pos)
      calc 10 * y * Real.exp (-y)
          ≤ (Real.exp y + 12 + 11 * Real.exp (-y)) * Real.exp (-y) := h1
        _ = Real.exp y * Real.exp (-y) + 12 * Real.exp (-y) + 11 * Real.exp (-y) ^ 2 := by ring
        _ = 1 + 12 * Real.exp (-y) + 11 * Real.exp (-y) ^ 2 := by rw [hexp_mul]
    linarith
  have hsym : siluDeriv x + siluDeriv (-x) = 1 := by
    unfold siluDeriv
    have hE : 0 < Real.exp x := Real.exp_pos x
    have h1 : 0 < 1 + Real.exp (-x) := by linarith [Real.exp_pos (-x)]
    have h2 : 0 < 1 + Real.exp x := by linarith
    rw [neg_neg, Real.exp_neg]
    field_simp [ne_of_gt hE, ne_of_gt h1, ne_of_gt h2]
    ring
  exact ⟨by linarith [hupper (-x), hsym], hupper x⟩

/-- **Global `11 / 10`-Lipschitz Certificate for `siluAct` (`siluAct_lipschitz_eleven_tenths`):**
For EVERY `x, y : ℝ`, `|siluAct x - siluAct y| ≤ (11 / 10) * |x - y|`. -/
theorem siluAct_lipschitz_eleven_tenths (x y : ℝ) :
    |siluAct x - siluAct y| ≤ (11 / 10 : ℝ) * |x - y| := by
  have hlt : ∀ a b : ℝ, a < b → |siluAct b - siluAct a| ≤ (11 / 10 : ℝ) * (b - a) := by
    intro a b hab
    have hcont : ContinuousOn siluAct (Set.Icc a b) :=
      fun t _ => (hasDerivAt_siluAct t).continuousAt.continuousWithinAt
    obtain ⟨c, _, hc⟩ := exists_hasDerivAt_eq_slope siluAct siluDeriv hab hcont
      (fun t _ => hasDerivAt_siluAct t)
    have hba : 0 < b - a := sub_pos.mpr hab
    have hslope : siluAct b - siluAct a = siluDeriv c * (b - a) := by
      rw [hc, div_mul_cancel₀ _ (ne_of_gt hba)]
    rw [hslope, abs_mul, abs_of_pos hba]
    have hbd := siluDeriv_bounds c
    have habs_c : |siluDeriv c| ≤ 11 / 10 := abs_le.mpr ⟨by linarith [hbd.1], hbd.2⟩
    exact mul_le_mul_of_nonneg_right habs_c (le_of_lt hba)
  rcases lt_trichotomy x y with hxy | rfl | hyx
  · rw [abs_sub_comm, abs_sub_comm x y, abs_of_pos (sub_pos.mpr hxy)]
    exact hlt x y hxy
  · simp
  · rw [abs_of_pos (sub_pos.mpr hyx)]
    exact hlt y x hyx

/-- **Gauge-Invariant SwiGLU Neuron-Cluster Merge Error & Centroid Optimality
(`swiglu_cluster_merge_error`):**
Representing each neuron `i ∈ C` in `(c, 1/c)`-gauge-invariant form `A_i = d_i u_iᵀ` with gate
`g_i`, let `F_C(x) = ∑_{i ∈ C} siluAct ⟨g_i, x⟩ • A_i x` and merged replacement
`Fhat_C(x) = siluAct ⟨gbar, x⟩ • Ahat x`:
1. Exact pointwise error decomposition into gate mismatch + amplitude mismatch.
2. Under `‖x‖₂ ≤ R` (`0 ≤ R`),
   `‖F_C(x) - Fhat_C(x)‖₂ ≤ R² * ((11/10) ∑_{i ∈ C} ‖A_i‖_op ‖g_i - gbar‖₂ + ‖(∑_{i ∈ C} A_i) - Ahat‖_op ‖gbar‖₂)`.
3. For any weighted gate centroid `gStar = (∑ w_i g_i) / (∑ w_i)` (`W = ∑ w_i > 0`) and metric
   `M : Rect m d`, exact quadratic centroid optimality
   `∑ w_i ‖M (g_i - g')‖₂² = ∑ w_i ‖M (g_i - gStar)‖₂² + W ‖M (gStar - g')‖₂²`. -/
theorem swiglu_cluster_merge_error {ι : Type*} {d m : ℕ}
    (C : Finset ι) (A : ι → Rect d d) (g : ι → Fin d → ℝ)
    (gbar : Fin d → ℝ) (Ahat : Rect d d) (x : Fin d → ℝ) {R : ℝ}
    (hR : 0 ≤ R) (hx : Real.sqrt (normSq x) ≤ R) :
    let FC : Fin d → ℝ := fun r => ∑ i ∈ C, siluAct (vecDot (g i) x) * (A i).mulVec x r
    let Fhat : Fin d → ℝ := fun r => siluAct (vecDot gbar x) * Ahat.mulVec x r
    let AC : Rect d d := ∑ i ∈ C, A i
    (∀ r : Fin d,
      vecSub FC Fhat r =
        (∑ i ∈ C, (siluAct (vecDot (g i) x) - siluAct (vecDot gbar x)) * (A i).mulVec x r) +
        siluAct (vecDot gbar x) * ((AC - Ahat).mulVec x r)) ∧
    Real.sqrt (normSq (vecSub FC Fhat)) ≤
      R ^ 2 * ((11 / 10 : ℝ) * (∑ i ∈ C, opNormRect (A i) * Real.sqrt (normSq (vecSub (g i) gbar))) +
        opNormRect (AC - Ahat) * Real.sqrt (normSq gbar)) ∧
    (∀ (w : ι → ℝ) (M : Rect m d) (g' : Fin d → ℝ),
      0 < ∑ i ∈ C, w i →
      let W : ℝ := ∑ i ∈ C, w i
      let gStar : Fin d → ℝ := fun c => (∑ i ∈ C, w i * g i c) / W
      ∑ i ∈ C, w i * normSq (M.mulVec (vecSub (g i) g')) =
        (∑ i ∈ C, w i * normSq (M.mulVec (vecSub (g i) gStar))) +
        W * normSq (M.mulVec (vecSub gStar g'))) := by
  intro FC Fhat AC
  have hdecomp : ∀ r : Fin d,
      vecSub FC Fhat r =
        (∑ i ∈ C, (siluAct (vecDot (g i) x) - siluAct (vecDot gbar x)) * (A i).mulVec x r) +
        siluAct (vecDot gbar x) * ((AC - Ahat).mulVec x r) := by
    intro r
    dsimp only [vecSub, FC, Fhat, AC]
    have hAC_mv : (∑ i ∈ C, A i - Ahat).mulVec x r =
        (∑ i ∈ C, (A i).mulVec x r) - Ahat.mulVec x r := by
      rw [Matrix.sub_mulVec, Pi.sub_apply]
      congr 1
      simp only [Matrix.mulVec, dotProduct, Matrix.sum_apply, Finset.sum_mul]
      exact Finset.sum_comm
    rw [hAC_mv, mul_sub, Finset.mul_sum]
    have hsum_sub :
        (∑ i ∈ C, (siluAct (vecDot (g i) x) - siluAct (vecDot gbar x)) * (A i).mulVec x r) =
        (∑ i ∈ C, siluAct (vecDot (g i) x) * (A i).mulVec x r) -
        (∑ i ∈ C, siluAct (vecDot gbar x) * (A i).mulVec x r) := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl (fun i _ => by ring)
    rw [hsum_sub]
    ring
  have htri_sum : ∀ (S : Finset ι) (u : ι → Fin d → ℝ),
      Real.sqrt (normSq (fun r => ∑ i ∈ S, u i r)) ≤ ∑ i ∈ S, Real.sqrt (normSq (u i)) := by
    intro S u
    classical
    induction S using Finset.induction_on with
    | empty =>
      simp only [Finset.sum_empty]
      have h0 : normSq (fun _ : Fin d => (0 : ℝ)) = 0 := by unfold normSq; simp
      rw [h0, Real.sqrt_zero]
    | insert a s ha ih =>
      have hfun : (fun r : Fin d => ∑ i ∈ insert a s, u i r) =
          vecSub (u a) (fun r => -(∑ i ∈ s, u i r)) := by
        funext r
        simp only [vecSub, Finset.sum_insert ha, sub_neg_eq_add]
      rw [hfun]
      have htri := sqrt_normSq_sub_triangle (u a) 0 (fun r => -(∑ i ∈ s, u i r))
      have h1 : vecSub (u a) 0 = u a := by funext r; simp [vecSub]
      have h2 : normSq (vecSub 0 (fun r => -(∑ i ∈ s, u i r))) =
          normSq (fun r => ∑ i ∈ s, u i r) := by
        unfold normSq vecSub
        exact Finset.sum_congr rfl (fun r _ => by simp only [Pi.zero_apply]; ring)
      rw [h1, h2] at htri
      rw [Finset.sum_insert ha]
      linarith
  have hsmul_norm : ∀ (c : ℝ) (u : Fin d → ℝ),
      Real.sqrt (normSq (fun r => c * u r)) = |c| * Real.sqrt (normSq u) := by
    intro c u
    have hns : normSq (fun r => c * u r) = c ^ 2 * normSq u := by
      unfold normSq
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl (fun r _ => by ring)
    rw [hns, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]
  have hbound :
      Real.sqrt (normSq (vecSub FC Fhat)) ≤
        R ^ 2 * ((11 / 10 : ℝ) * (∑ i ∈ C, opNormRect (A i) * Real.sqrt (normSq (vecSub (g i) gbar))) +
          opNormRect (AC - Ahat) * Real.sqrt (normSq gbar)) := by
    let term1 : Fin d → ℝ := fun r =>
      ∑ i ∈ C, (siluAct (vecDot (g i) x) - siluAct (vecDot gbar x)) * (A i).mulVec x r
    let term2 : Fin d → ℝ := fun r => siluAct (vecDot gbar x) * (AC - Ahat).mulVec x r
    have hsub_eq : vecSub FC Fhat = vecSub term1 (fun r => -term2 r) := by
      funext r; rw [hdecomp r]; simp [vecSub, term1, term2]
    have htri := sqrt_normSq_sub_triangle term1 0 (fun r => -term2 r)
    have h1 : vecSub term1 0 = term1 := by funext r; simp [vecSub]
    have h2 : normSq (vecSub 0 (fun r => -term2 r)) = normSq term2 := by
      unfold normSq vecSub
      exact Finset.sum_congr rfl (fun r _ => by simp only [Pi.zero_apply]; ring)
    rw [h1, h2, ← hsub_eq] at htri
    have ht1_le : Real.sqrt (normSq term1) ≤
        R ^ 2 * ((11 / 10 : ℝ) * ∑ i ∈ C, opNormRect (A i) * Real.sqrt (normSq (vecSub (g i) gbar))) := by
      have hts := htri_sum C (fun i r =>
        (siluAct (vecDot (g i) x) - siluAct (vecDot gbar x)) * (A i).mulVec x r)
      have hterm_le : ∀ i ∈ C,
          Real.sqrt (normSq (fun r =>
            (siluAct (vecDot (g i) x) - siluAct (vecDot gbar x)) * (A i).mulVec x r)) ≤
          R ^ 2 * (11 / 10 : ℝ) * (opNormRect (A i) * Real.sqrt (normSq (vecSub (g i) gbar))) := by
        intro i _
        rw [hsmul_norm]
        have hlip := siluAct_lipschitz_eleven_tenths (vecDot (g i) x) (vecDot gbar x)
        have hdot_sub : vecDot (g i) x - vecDot gbar x = vecDot (vecSub (g i) gbar) x := by
          unfold vecDot vecSub
          rw [← Finset.sum_sub_distrib]
          exact Finset.sum_congr rfl (fun j _ => by ring)
        rw [hdot_sub] at hlip
        have hcs : |vecDot (vecSub (g i) gbar) x| ≤
            Real.sqrt (normSq (vecSub (g i) gbar)) * R :=
          (abs_vecDot_le_sqrt_normSq _ _).trans (mul_le_mul_of_nonneg_left hx (Real.sqrt_nonneg _))
        have hs_le : |siluAct (vecDot (g i) x) - siluAct (vecDot gbar x)| ≤
            (11 / 10 : ℝ) * (Real.sqrt (normSq (vecSub (g i) gbar)) * R) :=
          hlip.trans (mul_le_mul_of_nonneg_left hcs (by norm_num))
        have hA_le : Real.sqrt (normSq ((A i).mulVec x)) ≤ opNormRect (A i) * R :=
          (sqrt_normSq_mulVec_le_opNorm (A i) x).trans
            (mul_le_mul_of_nonneg_left hx (opNormRect_nonneg _))
        calc |siluAct (vecDot (g i) x) - siluAct (vecDot gbar x)| * Real.sqrt (normSq ((A i).mulVec x))
            ≤ ((11 / 10 : ℝ) * (Real.sqrt (normSq (vecSub (g i) gbar)) * R)) *
              (opNormRect (A i) * R) :=
                mul_le_mul hs_le hA_le (Real.sqrt_nonneg _)
                  (mul_nonneg (by norm_num) (mul_nonneg (Real.sqrt_nonneg _) hR))
          _ = R ^ 2 * (11 / 10 : ℝ) * (opNormRect (A i) * Real.sqrt (normSq (vecSub (g i) gbar))) := by
                ring
      calc Real.sqrt (normSq term1)
          ≤ ∑ i ∈ C, Real.sqrt (normSq (fun r =>
              (siluAct (vecDot (g i) x) - siluAct (vecDot gbar x)) * (A i).mulVec x r)) := hts
        _ ≤ ∑ i ∈ C, R ^ 2 * (11 / 10 : ℝ) *
              (opNormRect (A i) * Real.sqrt (normSq (vecSub (g i) gbar))) :=
              Finset.sum_le_sum hterm_le
        _ = R ^ 2 * ((11 / 10 : ℝ) *
              ∑ i ∈ C, opNormRect (A i) * Real.sqrt (normSq (vecSub (g i) gbar))) := by
              rw [← Finset.mul_sum]; ring
    have ht2_le : Real.sqrt (normSq term2) ≤
        R ^ 2 * (opNormRect (AC - Ahat) * Real.sqrt (normSq gbar)) := by
      dsimp only [term2]
      rw [hsmul_norm]
      have hs : |siluAct (vecDot gbar x)| ≤ Real.sqrt (normSq gbar) * R :=
        (abs_siluAct_le _).trans ((abs_vecDot_le_sqrt_normSq _ _).trans
          (mul_le_mul_of_nonneg_left hx (Real.sqrt_nonneg _)))
      have hA : Real.sqrt (normSq ((AC - Ahat).mulVec x)) ≤ opNormRect (AC - Ahat) * R :=
        (sqrt_normSq_mulVec_le_opNorm _ x).trans
          (mul_le_mul_of_nonneg_left hx (opNormRect_nonneg _))
      calc |siluAct (vecDot gbar x)| * Real.sqrt (normSq ((AC - Ahat).mulVec x))
          ≤ (Real.sqrt (normSq gbar) * R) * (opNormRect (AC - Ahat) * R) :=
              mul_le_mul hs hA (Real.sqrt_nonneg _) (mul_nonneg (Real.sqrt_nonneg _) hR)
        _ = R ^ 2 * (opNormRect (AC - Ahat) * Real.sqrt (normSq gbar)) := by ring
    linarith
  have hcent : ∀ (w : ι → ℝ) (M : Rect m d) (g' : Fin d → ℝ),
      0 < ∑ i ∈ C, w i →
      let W : ℝ := ∑ i ∈ C, w i
      let gStar : Fin d → ℝ := fun c => (∑ i ∈ C, w i * g i c) / W
      ∑ i ∈ C, w i * normSq (M.mulVec (vecSub (g i) g')) =
        (∑ i ∈ C, w i * normSq (M.mulVec (vecSub (g i) gStar))) +
        W * normSq (M.mulVec (vecSub gStar g')) := by
    intro w M g' hW_pos W gStar
    have hW_ne : W ≠ 0 := ne_of_gt hW_pos
    have hsplit : ∀ (i : ι) (r : Fin m),
        M.mulVec (vecSub (g i) g') r =
          M.mulVec (vecSub (g i) gStar) r + M.mulVec (vecSub gStar g') r := by
      intro i r
      simp only [Matrix.mulVec, dotProduct, vecSub]
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl (fun c _ => by ring)
    have hzero : ∀ r : Fin m, ∑ i ∈ C, w i * M.mulVec (vecSub (g i) gStar) r = 0 := by
      intro r
      simp only [Matrix.mulVec, dotProduct, vecSub, gStar]
      calc ∑ i ∈ C, w i * ∑ c : Fin d, M r c * (g i c - (∑ j ∈ C, w j * g j c) / W)
          = ∑ c : Fin d, M r c *
              ((∑ i ∈ C, w i * g i c) - W * ((∑ j ∈ C, w j * g j c) / W)) := by
              trans ∑ i ∈ C, ∑ c : Fin d,
                M r c * (w i * (g i c - (∑ j ∈ C, w j * g j c) / W))
              · refine Finset.sum_congr rfl (fun i _ => ?_)
                rw [Finset.mul_sum]
                exact Finset.sum_congr rfl (fun c _ => by ring)
              · rw [Finset.sum_comm]
                refine Finset.sum_congr rfl (fun c _ => ?_)
                rw [← Finset.mul_sum]
                congr 1
                rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
                exact Finset.sum_congr rfl (fun i _ => by ring)
        _ = 0 := by
              refine Finset.sum_eq_zero (fun c _ => ?_)
              rw [mul_div_cancel₀ _ hW_ne, sub_self, mul_zero]
    have hcross : ∑ i ∈ C, w i * dotProduct (M.mulVec (vecSub (g i) gStar)) (M.mulVec (vecSub gStar g')) = 0 := by
      unfold dotProduct
      calc ∑ i ∈ C, w i * ∑ r : Fin m, M.mulVec (vecSub (g i) gStar) r * M.mulVec (vecSub gStar g') r
          = ∑ r : Fin m, (∑ i ∈ C, w i * M.mulVec (vecSub (g i) gStar) r) * M.mulVec (vecSub gStar g') r := by
              trans ∑ i ∈ C, ∑ r : Fin m,
                w i * M.mulVec (vecSub (g i) gStar) r * M.mulVec (vecSub gStar g') r
              · refine Finset.sum_congr rfl (fun i _ => ?_)
                rw [Finset.mul_sum]
                exact Finset.sum_congr rfl (fun r _ => by ring)
              · rw [Finset.sum_comm]
                exact Finset.sum_congr rfl (fun r _ => (Finset.sum_mul ..).symm)
        _ = 0 := Finset.sum_eq_zero (fun r _ => by rw [hzero r, zero_mul])
    calc ∑ i ∈ C, w i * normSq (M.mulVec (vecSub (g i) g'))
        = ∑ i ∈ C, (w i * normSq (M.mulVec (vecSub (g i) gStar)) +
            2 * (w i * dotProduct (M.mulVec (vecSub (g i) gStar)) (M.mulVec (vecSub gStar g'))) +
            w i * normSq (M.mulVec (vecSub gStar g'))) := by
            refine Finset.sum_congr rfl (fun i _ => ?_)
            have hns : normSq (M.mulVec (vecSub (g i) g')) =
                normSq (M.mulVec (vecSub (g i) gStar)) +
                2 * dotProduct (M.mulVec (vecSub (g i) gStar)) (M.mulVec (vecSub gStar g')) +
                normSq (M.mulVec (vecSub gStar g')) := by
              unfold normSq dotProduct
              calc ∑ r : Fin m, M.mulVec (vecSub (g i) g') r ^ 2
                  = ∑ r : Fin m, (M.mulVec (vecSub (g i) gStar) r ^ 2 +
                      2 * (M.mulVec (vecSub (g i) gStar) r * M.mulVec (vecSub gStar g') r) +
                      M.mulVec (vecSub gStar g') r ^ 2) :=
                      Finset.sum_congr rfl (fun r _ => by rw [hsplit i r]; ring)
                _ = _ := by simp only [Finset.sum_add_distrib, ← Finset.mul_sum]
            rw [hns]; ring
      _ = (∑ i ∈ C, w i * normSq (M.mulVec (vecSub (g i) gStar))) +
          2 * (∑ i ∈ C, w i * dotProduct (M.mulVec (vecSub (g i) gStar)) (M.mulVec (vecSub gStar g'))) +
          W * normSq (M.mulVec (vecSub gStar g')) := by
            simp only [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, W]
      _ = (∑ i ∈ C, w i * normSq (M.mulVec (vecSub (g i) gStar))) +
          W * normSq (M.mulVec (vecSub gStar g')) := by rw [hcross]; ring
  exact ⟨hdecomp, hbound, hcent⟩

/-- Oscillatory RoPE moment scan `r_0 = v_0 b`, `r_{t+1} = ρ R(θ) r_t + v_{t+1} b`. -/
noncomputable def oscRoPEScan (ρ θ : ℝ) (b : ℝ × ℝ) (v : ℕ → ℝ) : ℕ → ℝ × ℝ
  | 0 => pairSmul (v 0) b
  | t + 1 => pairAdd (pairSmul ρ (rotAngle θ (oscRoPEScan ρ θ b v t))) (pairSmul (v (t + 1)) b)

/-- **Oscillatory RoPE Moment Scan Exact Expansion & BIBO Stability (`oscillatory_rope_scan_bibo`):**
Hooking directly into `ModularLatticeRails.rotAngle` and `rotAngle_comp`:
1. Exact closed-form oscillatory convolution:
   `oscRoPEScan ρ θ b v t = ∑_{j=0}^{t} ρ^j v_{t - j} R(j θ) b`.
2. Exact finite-horizon and horizon-independent BIBO bounds for `0 ≤ ρ < 1` and `|v s| ≤ M`:
   `‖r_t‖₂ ≤ ((1 - ρ^{t+1}) / (1 - ρ)) ‖b‖₂ M ≤ (‖b‖₂ / (1 - ρ)) M`.
3. Gain-normalized corollary: when `‖b‖₂ ≤ g (1 - ρ)` (`0 ≤ g`), `‖r_t‖₂ ≤ g M` uniformly in `t`. -/
theorem oscillatory_rope_scan_bibo (ρ θ : ℝ) (b : ℝ × ℝ) (v : ℕ → ℝ) (t : ℕ) :
    oscRoPEScan ρ θ b v t =
      (∑ j ∈ Finset.range (t + 1), ρ ^ j * v (t - j) * (rotAngle ((j : ℝ) * θ) b).1,
       ∑ j ∈ Finset.range (t + 1), ρ ^ j * v (t - j) * (rotAngle ((j : ℝ) * θ) b).2) ∧
    (∀ {M : ℝ}, 0 ≤ ρ → ρ < 1 → 0 ≤ M → (∀ s ≤ t, |v s| ≤ M) →
      Real.sqrt (pairNormSq (oscRoPEScan ρ θ b v t)) ≤
        ((1 - ρ ^ (t + 1)) / (1 - ρ)) * Real.sqrt (pairNormSq b) * M ∧
      Real.sqrt (pairNormSq (oscRoPEScan ρ θ b v t)) ≤
        (Real.sqrt (pairNormSq b) / (1 - ρ)) * M ∧
      (∀ {g : ℝ}, 0 ≤ g → Real.sqrt (pairNormSq b) ≤ g * (1 - ρ) →
        Real.sqrt (pairNormSq (oscRoPEScan ρ θ b v t)) ≤ g * M)) := by
  have hexpand : ∀ n : ℕ, oscRoPEScan ρ θ b v n =
      (∑ j ∈ Finset.range (n + 1), ρ ^ j * v (n - j) * (rotAngle ((j : ℝ) * θ) b).1,
       ∑ j ∈ Finset.range (n + 1), ρ ^ j * v (n - j) * (rotAngle ((j : ℝ) * θ) b).2) := by
    intro n
    induction n with
    | zero =>
      simp only [oscRoPEScan, pairSmul]
      apply Prod.ext <;> simp [rotAngle, rot2D]
    | succ n ih =>
      simp only [oscRoPEScan, ih]
      have hrot_sum :
          rotAngle θ
            (∑ j ∈ Finset.range (n + 1), ρ ^ j * v (n - j) * (rotAngle ((j : ℝ) * θ) b).1,
             ∑ j ∈ Finset.range (n + 1), ρ ^ j * v (n - j) * (rotAngle ((j : ℝ) * θ) b).2) =
          (∑ j ∈ Finset.range (n + 1), ρ ^ j * v (n - j) * (rotAngle (((j + 1 : ℕ) : ℝ) * θ) b).1,
           ∑ j ∈ Finset.range (n + 1), ρ ^ j * v (n - j) * (rotAngle (((j + 1 : ℕ) : ℝ) * θ) b).2) := by
        apply Prod.ext
        · simp only [rotAngle, rot2D]
          rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl (fun j _ => ?_)
          have hc := congrArg Prod.fst (rotAngle_comp θ ((j : ℝ) * θ) b)
          have hang : θ + (j : ℝ) * θ = ((j + 1 : ℕ) : ℝ) * θ := by push_cast; ring
          rw [hang] at hc
          simp only [rotAngle, rot2D] at hc
          rw [← hc]; ring
        · simp only [rotAngle, rot2D]
          rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl (fun j _ => ?_)
          have hc := congrArg Prod.snd (rotAngle_comp θ ((j : ℝ) * θ) b)
          have hang : θ + (j : ℝ) * θ = ((j + 1 : ℕ) : ℝ) * θ := by push_cast; ring
          rw [hang] at hc
          simp only [rotAngle, rot2D] at hc
          rw [← hc]; ring
      rw [hrot_sum]
      apply Prod.ext
      · simp only [pairAdd, pairSmul]
        conv_rhs => rw [Finset.sum_range_succ']
        rw [Finset.mul_sum]
        congr 1
        · exact Finset.sum_congr rfl (fun j _ => by
            rw [Nat.succ_sub_succ_eq_sub, pow_succ']; ring)
        · simp [rotAngle, rot2D]
      · simp only [pairAdd, pairSmul]
        conv_rhs => rw [Finset.sum_range_succ']
        rw [Finset.mul_sum]
        congr 1
        · exact Finset.sum_congr rfl (fun j _ => by
            rw [Nat.succ_sub_succ_eq_sub, pow_succ']; ring)
        · simp [rotAngle, rot2D]
  have hbibo : ∀ {M : ℝ}, 0 ≤ ρ → ρ < 1 → 0 ≤ M → (∀ s ≤ t, |v s| ≤ M) →
      Real.sqrt (pairNormSq (oscRoPEScan ρ θ b v t)) ≤
        ((1 - ρ ^ (t + 1)) / (1 - ρ)) * Real.sqrt (pairNormSq b) * M ∧
      Real.sqrt (pairNormSq (oscRoPEScan ρ θ b v t)) ≤
        (Real.sqrt (pairNormSq b) / (1 - ρ)) * M ∧
      (∀ {g : ℝ}, 0 ≤ g → Real.sqrt (pairNormSq b) ≤ g * (1 - ρ) →
        Real.sqrt (pairNormSq (oscRoPEScan ρ θ b v t)) ≤ g * M) := by
    intro M hρ_nn hρ_lt hM hv
    have hstep_ind : ∀ n : ℕ, (∀ s ≤ n, |v s| ≤ M) →
        Real.sqrt (pairNormSq (oscRoPEScan ρ θ b v n)) ≤
          ((1 - ρ ^ (n + 1)) / (1 - ρ)) * Real.sqrt (pairNormSq b) * M := by
      intro n
      induction n with
      | zero =>
        intro hv0
        have h1mρ : 1 - ρ ≠ 0 := ne_of_gt (by linarith)
        have hsmul : pairNormSq (pairSmul (v 0) b) = v 0 ^ 2 * pairNormSq b := by
          unfold pairNormSq pairSmul; ring
        have hgeo0 : (1 - ρ ^ (0 + 1)) / (1 - ρ) = 1 := by
          rw [zero_add, pow_one, div_self h1mρ]
        rw [hgeo0, one_mul]
        simp only [oscRoPEScan, hsmul]
        rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs]
        have hle := hv0 0 (le_refl 0)
        calc |v 0| * Real.sqrt (pairNormSq b)
            ≤ M * Real.sqrt (pairNormSq b) := mul_le_mul_of_nonneg_right hle (Real.sqrt_nonneg _)
          _ = Real.sqrt (pairNormSq b) * M := by ring
      | succ n ih =>
        intro hv_succ
        have hih := ih (fun s hs => hv_succ s (Nat.le_succ_of_le hs))
        simp only [oscRoPEScan]
        have htri := sqrt_pairNormSq_add_le
          (pairSmul ρ (rotAngle θ (oscRoPEScan ρ θ b v n))) (pairSmul (v (n + 1)) b)
        have ht1 : Real.sqrt (pairNormSq (pairSmul ρ (rotAngle θ (oscRoPEScan ρ θ b v n)))) =
            ρ * Real.sqrt (pairNormSq (oscRoPEScan ρ θ b v n)) := by
          have hs : pairNormSq (pairSmul ρ (rotAngle θ (oscRoPEScan ρ θ b v n))) =
              ρ ^ 2 * pairNormSq (oscRoPEScan ρ θ b v n) := by
            calc pairNormSq (pairSmul ρ (rotAngle θ (oscRoPEScan ρ θ b v n)))
                = ρ ^ 2 * pairNormSq (rotAngle θ (oscRoPEScan ρ θ b v n)) := by
                    unfold pairNormSq pairSmul; ring
              _ = ρ ^ 2 * pairNormSq (oscRoPEScan ρ θ b v n) := by rw [pairNormSq_rotAngle]
          rw [hs, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hρ_nn]
        have ht2 : Real.sqrt (pairNormSq (pairSmul (v (n + 1)) b)) ≤
            Real.sqrt (pairNormSq b) * M := by
          have hs : pairNormSq (pairSmul (v (n + 1)) b) = v (n + 1) ^ 2 * pairNormSq b := by
            unfold pairNormSq pairSmul; ring
          rw [hs, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs]
          have hle := hv_succ (n + 1) (le_refl _)
          calc |v (n + 1)| * Real.sqrt (pairNormSq b)
              ≤ M * Real.sqrt (pairNormSq b) := mul_le_mul_of_nonneg_right hle (Real.sqrt_nonneg _)
            _ = Real.sqrt (pairNormSq b) * M := by ring
        have hgeo : ρ * ((1 - ρ ^ (n + 1)) / (1 - ρ)) + 1 = (1 - ρ ^ (n + 1 + 1)) / (1 - ρ) := by
          have h1mρ : 1 - ρ ≠ 0 := ne_of_gt (by linarith)
          field_simp [h1mρ]
          rw [pow_succ]; ring
        calc Real.sqrt (pairNormSq (pairAdd (pairSmul ρ (rotAngle θ (oscRoPEScan ρ θ b v n)))
              (pairSmul (v (n + 1)) b)))
            ≤ ρ * Real.sqrt (pairNormSq (oscRoPEScan ρ θ b v n)) + Real.sqrt (pairNormSq b) * M := by
              linarith [htri, ht1, ht2]
          _ ≤ ρ * (((1 - ρ ^ (n + 1)) / (1 - ρ)) * Real.sqrt (pairNormSq b) * M) +
              Real.sqrt (pairNormSq b) * M :=
              add_le_add (mul_le_mul_of_nonneg_left hih hρ_nn) le_rfl
          _ = (ρ * ((1 - ρ ^ (n + 1)) / (1 - ρ)) + 1) * Real.sqrt (pairNormSq b) * M := by ring
          _ = ((1 - ρ ^ (n + 1 + 1)) / (1 - ρ)) * Real.sqrt (pairNormSq b) * M := by rw [hgeo]
    have hfin := hstep_ind t hv
    have h1mρ : 0 < 1 - ρ := by linarith
    have hρpow_nn : 0 ≤ ρ ^ (t + 1) := pow_nonneg hρ_nn _
    have hgeo_le : (1 - ρ ^ (t + 1)) / (1 - ρ) ≤ 1 / (1 - ρ) :=
      div_le_div_of_nonneg_right (by linarith) (le_of_lt h1mρ)
    have hinf : Real.sqrt (pairNormSq (oscRoPEScan ρ θ b v t)) ≤
        (Real.sqrt (pairNormSq b) / (1 - ρ)) * M := by
      calc Real.sqrt (pairNormSq (oscRoPEScan ρ θ b v t))
          ≤ ((1 - ρ ^ (t + 1)) / (1 - ρ)) * Real.sqrt (pairNormSq b) * M := hfin
        _ ≤ (1 / (1 - ρ)) * Real.sqrt (pairNormSq b) * M :=
            mul_le_mul_of_nonneg_right
              (mul_le_mul_of_nonneg_right hgeo_le (Real.sqrt_nonneg _)) hM
        _ = (Real.sqrt (pairNormSq b) / (1 - ρ)) * M := by ring
    refine ⟨hfin, hinf, ?_⟩
    intro g _ hb
    have hdiv : Real.sqrt (pairNormSq b) / (1 - ρ) ≤ g := (div_le_iff₀ h1mρ).mpr hb
    exact hinf.trans (mul_le_mul_of_nonneg_right hdiv hM)
  exact ⟨hexpand t, hbibo⟩

/-- **O6 Primal-Dual Local Healing Lower Certificate (`o6_primal_dual_healing_lower_cert`):**
1. **General multi-group trust-region lower bound:** For residual `r : Fin m → ℝ`, finite group
   set `G`, linear group Jacobians `J g : Rect m n`, dual-paired group norms `(normG, dualNormG)`
   satisfying `|⟨u, v⟩| ≤ dualNormG g u * normG g v`, trust-region budgets `normG g (Δ g) ≤ b g`,
   and ANY test vector `y : Fin m → ℝ` with `‖y‖₂ ≤ 1`:
   - Linearized lower bound:
     `⟨y, r⟩ - ∑ g ∈ G, b g * dualNormG g (J gᵀ y) ≤ ‖r + ∑ g ∈ G, J g (Δ g)‖₂`.
   - Nonlinear trust-region lower bound with certified remainder `‖r_nl - (r + ∑ J g Δ g)‖₂ ≤ R2`:
     `⟨y, r⟩ - ∑ g ∈ G, b g * dualNormG g (J gᵀ y) - R2 ≤ ‖r_nl‖₂`.
2. **Clos-3 block-nuclear dual specialization (`blockDiag_partialPolar_globally_optimal`):**
   For any block-diagonal Clos leg perturbation `Δ_blk : Fin P → Rect B B` with
   `∀ p, opNormRect (Δ_blk p) ≤ b_leg` (`0 ≤ b_leg`) and gradient blocks `E_blk : Fin P → Rect B B`,
   `|∑ p, frobInner (E_blk p) (Δ_blk p)| ≤ b_leg * ∑ p, nuclearNormRect (E_blk p)` — matching O6's
   exact block-nuclear dual norm! -/
theorem o6_primal_dual_healing_lower_cert :
    (∀ {γ : Type*} {m n : ℕ} (G : Finset γ) (r : Fin m → ℝ)
      (J : γ → Rect m n) (Δ : γ → Fin n → ℝ) (b : γ → ℝ)
      (normG dualNormG : γ → (Fin n → ℝ) → ℝ),
      (∀ g ∈ G, ∀ u v : Fin n → ℝ, |dotProduct u v| ≤ dualNormG g u * normG g v) →
      (∀ g ∈ G, ∀ u : Fin n → ℝ, 0 ≤ dualNormG g u) →
      (∀ g ∈ G, normG g (Δ g) ≤ b g) →
      ∀ (y : Fin m → ℝ), Real.sqrt (normSq y) ≤ 1 →
      let rLin : Fin m → ℝ := fun i => r i + ∑ g ∈ G, (J g).mulVec (Δ g) i
      dotProduct y r - ∑ g ∈ G, b g * dualNormG g ((J g).transpose.mulVec y) ≤
        Real.sqrt (normSq rLin) ∧
      (∀ (rNL : Fin m → ℝ) (R2 : ℝ),
        Real.sqrt (normSq (vecSub rNL rLin)) ≤ R2 →
        dotProduct y r - ∑ g ∈ G, b g * dualNormG g ((J g).transpose.mulVec y) - R2 ≤
          Real.sqrt (normSq rNL))) ∧
    (∀ {P B : ℕ} (E_blk Δ_blk : Fin P → Rect B B) {b_leg : ℝ},
      0 ≤ b_leg → (∀ p : Fin P, opNormRect (Δ_blk p) ≤ b_leg) →
      |∑ p : Fin P, frobInner (E_blk p) (Δ_blk p)| ≤
        b_leg * ∑ p : Fin P, nuclearNormRect (E_blk p)) := by
  constructor
  · intro γ m n G r J Δ b normG dualNormG hdual hdual_nn hbud y hy rLin
    have hcs : dotProduct y rLin ≤ Real.sqrt (normSq rLin) := by
      have h1 : dotProduct y rLin ≤ |vecDot y rLin| := le_abs_self _
      have h2 := abs_vecDot_le_sqrt_normSq y rLin
      have h3 : Real.sqrt (normSq y) * Real.sqrt (normSq rLin) ≤ 1 * Real.sqrt (normSq rLin) :=
        mul_le_mul_of_nonneg_right hy (Real.sqrt_nonneg _)
      linarith
    have hsplit_dot : dotProduct y rLin =
        dotProduct y r + ∑ g ∈ G, dotProduct ((J g).transpose.mulVec y) (Δ g) := by
      unfold dotProduct
      calc ∑ i : Fin m, y i * (r i + ∑ g ∈ G, (J g).mulVec (Δ g) i)
          = (∑ i : Fin m, y i * r i) + ∑ i : Fin m, ∑ g ∈ G, y i * (J g).mulVec (Δ g) i := by
              rw [← Finset.sum_add_distrib]
              refine Finset.sum_congr rfl (fun i _ => ?_)
              rw [mul_add, Finset.mul_sum]
        _ = (∑ i : Fin m, y i * r i) + ∑ g ∈ G, dotProduct ((J g).mulVec (Δ g)) y := by
              congr 1
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl (fun g _ => ?_)
              unfold dotProduct
              exact Finset.sum_congr rfl (fun i _ => by ring)
        _ = (∑ i : Fin m, y i * r i) + ∑ g ∈ G, dotProduct ((J g).transpose.mulVec y) (Δ g) := by
              congr 1
              refine Finset.sum_congr rfl (fun g _ => ?_)
              rw [dotProduct_mulVec_adjoint, dotProduct_comm]
    have hgroup_bound :
        -(∑ g ∈ G, b g * dualNormG g ((J g).transpose.mulVec y)) ≤
          ∑ g ∈ G, dotProduct ((J g).transpose.mulVec y) (Δ g) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_le_sum (fun g hg => ?_)
      have hd := hdual g hg ((J g).transpose.mulVec y) (Δ g)
      have hb := mul_le_mul_of_nonneg_left (hbud g hg) (hdual_nn g hg ((J g).transpose.mulVec y))
      have hneg := (abs_le.mp (hd.trans hb)).1
      linarith
    have hlin : dotProduct y r - ∑ g ∈ G, b g * dualNormG g ((J g).transpose.mulVec y) ≤
        Real.sqrt (normSq rLin) := by
      linarith [hcs, hsplit_dot, hgroup_bound]
    refine ⟨hlin, ?_⟩
    intro rNL R2 hR2
    have htri := sqrt_normSq_sub_triangle rLin rNL 0
    have h1 : vecSub rLin 0 = rLin := by funext i; simp [vecSub]
    have h2 : vecSub rNL 0 = rNL := by funext i; simp [vecSub]
    have hsym : normSq (vecSub rLin rNL) = normSq (vecSub rNL rLin) := by
      unfold normSq vecSub; exact Finset.sum_congr rfl (fun i _ => by ring)
    rw [h1, h2, hsym] at htri
    linarith
  · intro P B E_blk Δ_blk b_leg hb_nn hΔ
    have hopt := blockDiag_partialPolar_globally_optimal E_blk
    have hfrob_eq : ∀ (D_blk : Fin P → Rect B B),
        frobInner (blockDiagAssemble E_blk) (blockDiagAssemble D_blk) =
          ∑ p : Fin P, frobInner (E_blk p) (D_blk p) := by
      intro D_blk
      unfold frobInner
      rw [← Equiv.sum_comp finProdFinEquiv
        (fun i : Fin (P * B) => ∑ c : Fin (P * B), blockDiagAssemble E_blk i c * blockDiagAssemble D_blk i c)]
      rw [Fintype.sum_prod_type]
      refine Finset.sum_congr rfl (fun p _ => ?_)
      have hinner :
          ∑ r : Fin B, ∑ c : Fin (P * B),
            blockDiagAssemble E_blk (finProdFinEquiv (p, r)) c *
            blockDiagAssemble D_blk (finProdFinEquiv (p, r)) c =
          ∑ r : Fin B, ∑ c : Fin B, E_blk p r c * D_blk p r c := by
        refine Finset.sum_congr rfl (fun r _ => ?_)
        rw [← Equiv.sum_comp finProdFinEquiv
          (fun c : Fin (P * B) =>
            blockDiagAssemble E_blk (finProdFinEquiv (p, r)) c *
            blockDiagAssemble D_blk (finProdFinEquiv (p, r)) c)]
        rw [Fintype.sum_prod_type]
        rw [Finset.sum_eq_single p]
        · refine Finset.sum_congr rfl (fun c _ => ?_)
          have hE : blockDiagAssemble E_blk (finProdFinEquiv (p, r)) (finProdFinEquiv (p, c)) =
              E_blk p r c := by
            have := congrFun (congrFun (blockExtract_blockAssemble
              (fun i j => if i = j then E_blk i else 0) p p) r) c
            simpa [blockDiagAssemble, blockExtract] using this
          have hD : blockDiagAssemble D_blk (finProdFinEquiv (p, r)) (finProdFinEquiv (p, c)) =
              D_blk p r c := by
            have := congrFun (congrFun (blockExtract_blockAssemble
              (fun i j => if i = j then D_blk i else 0) p p) r) c
            simpa [blockDiagAssemble, blockExtract] using this
          rw [hE, hD]
        · intro q _ hqp
          refine Finset.sum_eq_zero (fun c _ => ?_)
          have hE : blockDiagAssemble E_blk (finProdFinEquiv (p, r)) (finProdFinEquiv (q, c)) = 0 := by
            have := congrFun (congrFun (blockExtract_blockAssemble
              (fun i j => if i = j then E_blk i else 0) p q) r) c
            simpa [blockDiagAssemble, blockExtract, Ne.symm hqp] using this
          rw [hE, zero_mul]
        · intro h; exact absurd (Finset.mem_univ p) h
      simpa using hinner
    by_cases hb0 : b_leg = 0
    · subst hb0
      have hzero : ∀ p : Fin P, Δ_blk p = 0 := by
        intro p
        have hle : opNormRect (Δ_blk p) ≤ 0 := hΔ p
        have h0 : opNormRect (Δ_blk p) = 0 := le_antisymm hle (opNormRect_nonneg _)
        ext r c
        have habs := abs_entry_le_opNormRect (Δ_blk p) r c
        rw [h0] at habs
        exact abs_nonpos_iff.mp habs
      simp [hzero, frobInner]
    · have hb_pos : 0 < b_leg := lt_of_le_of_ne hb_nn (Ne.symm hb0)
      have hscale : ∀ (s : ℝ), |s| = 1 →
          s * (∑ p : Fin P, frobInner (E_blk p) (Δ_blk p)) ≤
            b_leg * ∑ p : Fin P, nuclearNormRect (E_blk p) := by
        intro s hs
        let D_blk : Fin P → Rect B B := fun p => (s / b_leg) • Δ_blk p
        have hD_op : opNormRect (blockDiagAssemble D_blk) ≤ 1 := by
          refine blockDiag_opNorm_le D_blk zero_le_one (fun p => ?_)
          dsimp only [D_blk]
          rw [opNormRect_smul_eq, abs_div, hs, abs_of_pos hb_pos]
          rw [one_div, inv_mul_le_iff₀ hb_pos, mul_one]
          exact hΔ p
        have hle := hopt.2.1 (blockDiagAssemble D_blk) hD_op
        rw [hfrob_eq D_blk] at hle
        have hpull : ∑ p : Fin P, frobInner (E_blk p) (D_blk p) =
            (s / b_leg) * ∑ p : Fin P, frobInner (E_blk p) (Δ_blk p) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun p _ => ?_)
          unfold frobInner
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun r _ => ?_)
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl (fun c _ => by
            simp only [D_blk, Matrix.smul_apply, smul_eq_mul]; ring)
        rw [hpull, div_mul_eq_mul_div, div_le_iff₀ hb_pos] at hle
        linarith
      exact abs_le.mpr ⟨by linarith [hscale (-1) (by norm_num)],
        by linarith [hscale 1 (by norm_num)]⟩

end ConstructiveTransportsAndHealing

/-! ## §7. Master Compositional Logit-Transfer & Healing Certificate -/

section MasterCompositionalCertificates

/-- Scalar layerwise unrolled transport error budget:
`e_{n+1} ≤ L_n e_n + b_n` starting from `e_0`. -/
def transportBudget (L b : ℕ → ℝ) (e0 : ℝ) : ℕ → ℝ
  | 0 => e0
  | n + 1 => L n * transportBudget L b e0 n + b n

/-- Two-rail nonnegative `2 × 2` matrix unrolled transport error budget for Chord's coupled
reversible `(u, v)` residual rails: `e_{n+1} ≤ A_n e_n + b_n`. -/
def twoRailBudget (A : ℕ → Rect 2 2) (b : ℕ → Fin 2 → ℝ) (e0 : Fin 2 → ℝ) : ℕ → Fin 2 → ℝ
  | 0 => e0
  | n + 1 => fun i => (A n).mulVec (twoRailBudget A b e0 n) i + b n i

/-- **Layerwise Transport Budget Unrolling, Two-Rail Matrix Unrolling & O6 Three-Leg ATG Drift
(`transportBudget_unroll_and_ATG_drift`):**
1. **Scalar unrolling:** `e 0 ≤ e0` and `∀ n, e (n + 1) ≤ L n * e n + b n` (`0 ≤ L n`) implies
   `∀ n, e n ≤ transportBudget L b e0 n`.
2. **Explicit product-sum closed form:**
   `transportBudget L b e0 n = (∏_{k < n} L k) * e0 + ∑_{j < n} (∏_{k ∈ [j+1, n)} L k) * b j`.
3. **O6 Clos-3 three-leg operator drift (`balanced_three_leg_change_upper`):**
   for `‖W_i‖_op ≤ s_i`, `‖Δ_i‖_op ≤ δ_i`, and `‖x‖₂ ≤ R`,
   `‖((W1 + Δ1)(W2 + Δ2)(W3 + Δ3) - W1 W2 W3)‖_op ≤ (s1 + δ1)(s2 + δ2)(s3 + δ3) - s1 s2 s3`
   and `‖ΔW x‖₂ ≤ R * ((s1 + δ1)(s2 + δ2)(s3 + δ3) - s1 s2 s3)`, with balanced step-size
   sufficiency `3 s² δ + 3 s δ² + δ³ ≤ B → ‖ΔW‖_op ≤ B`.
4. **Two-rail nonnegative `2 × 2` unrolling:** componentwise `e n i ≤ twoRailBudget A b e0 n i`. -/
theorem transportBudget_unroll_and_ATG_drift :
    (∀ (e L b : ℕ → ℝ) (e0 : ℝ),
      (∀ n, 0 ≤ L n) → e 0 ≤ e0 → (∀ n, e (n + 1) ≤ L n * e n + b n) →
      ∀ n, e n ≤ transportBudget L b e0 n) ∧
    (∀ (L b : ℕ → ℝ) (e0 : ℝ) (n : ℕ),
      transportBudget L b e0 n =
        (∏ k ∈ Finset.range n, L k) * e0 +
        ∑ j ∈ Finset.range n, (∏ k ∈ Finset.Ico (j + 1) n, L k) * b j) ∧
    (∀ {d : ℕ} (W1 W2 W3 Δ1 Δ2 Δ3 : Rect d d) {s1 s2 s3 δ1 δ2 δ3 : ℝ},
      opNormRect W1 ≤ s1 → opNormRect W2 ≤ s2 → opNormRect W3 ≤ s3 →
      opNormRect Δ1 ≤ δ1 → opNormRect Δ2 ≤ δ2 → opNormRect Δ3 ≤ δ3 →
      opNormRect ((W1 + Δ1) * (W2 + Δ2) * (W3 + Δ3) - W1 * W2 * W3) ≤
        (s1 + δ1) * (s2 + δ2) * (s3 + δ3) - s1 * s2 * s3 ∧
      (∀ (x : Fin d → ℝ) {R : ℝ}, 0 ≤ R → Real.sqrt (normSq x) ≤ R →
        Real.sqrt (normSq (((W1 + Δ1) * (W2 + Δ2) * (W3 + Δ3) - W1 * W2 * W3).mulVec x)) ≤
          R * ((s1 + δ1) * (s2 + δ2) * (s3 + δ3) - s1 * s2 * s3))) ∧
    (∀ (e b : ℕ → Fin 2 → ℝ) (A : ℕ → Rect 2 2) (e0 : Fin 2 → ℝ),
      (∀ n r c, 0 ≤ A n r c) → (∀ i, e 0 i ≤ e0 i) →
      (∀ n i, e (n + 1) i ≤ (A n).mulVec (e n) i + b n i) →
      ∀ n i, e n i ≤ twoRailBudget A b e0 n i) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro e L b e0 hL h0 hstep n
    induction n with
    | zero => exact h0
    | succ n ih =>
      simp only [transportBudget]
      exact (hstep n).trans (add_le_add (mul_le_mul_of_nonneg_left ih (hL n)) le_rfl)
  · intro L b e0 n
    induction n with
    | zero => simp [transportBudget]
    | succ n ih =>
      simp only [transportBudget, ih, Finset.prod_range_succ, Finset.sum_range_succ,
        Finset.Ico_self, Finset.prod_empty, one_mul]
      have hterm :
          L n * (∑ j ∈ Finset.range n, (∏ k ∈ Finset.Ico (j + 1) n, L k) * b j) =
            ∑ j ∈ Finset.range n, (∏ k ∈ Finset.Ico (j + 1) (n + 1), L k) * b j := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun j hj => ?_)
        have hjn : j + 1 ≤ n := Nat.succ_le_of_lt (Finset.mem_range.mp hj)
        have hico : Finset.Ico (j + 1) (n + 1) = insert n (Finset.Ico (j + 1) n) := by
          ext k
          simp only [Finset.mem_Ico, Finset.mem_insert]
          omega
        have hn_not : n ∉ Finset.Ico (j + 1) n := by simp
        rw [hico, Finset.prod_insert hn_not]
        ring
      linarith [hterm]
  · intro d W1 W2 W3 Δ1 Δ2 Δ3 s1 s2 s3 δ1 δ2 δ3 hs1 hs2 hs3 hδ1 hδ2 hδ3
    have hop := balanced_three_leg_change_upper W1 W2 W3 Δ1 Δ2 Δ3 hs1 hs2 hs3 hδ1 hδ2 hδ3
    refine ⟨hop, ?_⟩
    intro x R _ hx
    calc Real.sqrt (normSq (((W1 + Δ1) * (W2 + Δ2) * (W3 + Δ3) - W1 * W2 * W3).mulVec x))
        ≤ opNormRect ((W1 + Δ1) * (W2 + Δ2) * (W3 + Δ3) - W1 * W2 * W3) * Real.sqrt (normSq x) :=
            sqrt_normSq_mulVec_le_opNorm _ x
      _ ≤ ((s1 + δ1) * (s2 + δ2) * (s3 + δ3) - s1 * s2 * s3) * R :=
            mul_le_mul hop hx (Real.sqrt_nonneg _)
              ((opNormRect_nonneg _).trans hop)
      _ = R * ((s1 + δ1) * (s2 + δ2) * (s3 + δ3) - s1 * s2 * s3) := by ring
  · intro e b A e0 hA h0 hstep n
    induction n with
    | zero => exact h0
    | succ n ih =>
      intro i
      simp only [twoRailBudget]
      refine (hstep n i).trans (add_le_add ?_ le_rfl)
      simp only [Matrix.mulVec, dotProduct]
      exact Finset.sum_le_sum (fun j _ => mul_le_mul_of_nonneg_left (ih j) (hA n i j))

/-- Exact Kullback–Leibler divergence `D_KL(softmax(zT) ‖ softmax(zS))` between softmax
distributions over `Fin V`. -/
noncomputable def klSoftmax {V : ℕ} (zT zS : Fin V → ℝ) : ℝ :=
  ∑ v : Fin V, softmaxVec zT v * Real.log (softmaxVec zT v / softmaxVec zS v)

/-- **Hoeffding's Bounded-Range Cumulant Generating Function Lemma (`hoeffding_cgf_le`):**
For any strictly positive probability vector `p` on `Fin V` (`0 < V`, `∑ p = 1`) and bounded
random variable `X : Fin V → ℝ` with `∀ v, a ≤ X v ∧ X v ≤ b`,
`Real.log (∑ v, p v * Real.exp (X v)) - ∑ v, p v * X v ≤ (b - a) ^ 2 / 8`. -/
private theorem hoeffding_cgf_le {V : ℕ} (hV : 0 < V)
    (p X : Fin V → ℝ) (a b : ℝ)
    (hp_pos : ∀ v : Fin V, 0 < p v)
    (hp_sum : ∑ v : Fin V, p v = 1)
    (hX : ∀ v : Fin V, a ≤ X v ∧ X v ≤ b) :
    Real.log (∑ v : Fin V, p v * Real.exp (X v)) - ∑ v : Fin V, p v * X v ≤
      (b - a) ^ 2 / 8 := by
  let μ : ℝ := ∑ v : Fin V, p v * X v
  let Y : Fin V → ℝ := fun v => X v - μ
  let m : ℝ := (a + b) / 2 - μ
  let Z : ℝ → ℝ := fun t => ∑ v : Fin V, p v * Real.exp (t * Y v)
  let N1 : ℝ → ℝ := fun t => ∑ v : Fin V, p v * Y v * Real.exp (t * Y v)
  let N2 : ℝ → ℝ := fun t => ∑ v : Fin V, p v * Y v ^ 2 * Real.exp (t * Y v)
  let ψ : ℝ → ℝ := fun t => Real.log (Z t)
  let ψ' : ℝ → ℝ := fun t => N1 t / Z t
  let ψ'' : ℝ → ℝ := fun t => (N2 t * Z t - N1 t ^ 2) / Z t ^ 2
  have hZ_pos : ∀ t : ℝ, 0 < Z t := by
    intro t
    let v0 : Fin V := ⟨0, hV⟩
    exact Finset.sum_pos' (fun v _ => mul_nonneg (le_of_lt (hp_pos v)) (le_of_lt (Real.exp_pos _)))
      ⟨v0, Finset.mem_univ v0, mul_pos (hp_pos v0) (Real.exp_pos _)⟩
  have hZ_deriv : ∀ t : ℝ, HasDerivAt Z (N1 t) t := by
    intro t
    have hterm : ∀ v ∈ (Finset.univ : Finset (Fin V)),
        HasDerivAt (fun s : ℝ => p v * Real.exp (s * Y v)) (p v * Y v * Real.exp (t * Y v)) t := by
      intro v _
      have hlin : HasDerivAt (fun s : ℝ => s * Y v) (1 * Y v) t :=
        (hasDerivAt_id t).mul_const (Y v)
      have hexp : HasDerivAt (fun s : ℝ => Real.exp (s * Y v)) (Real.exp (t * Y v) * (1 * Y v)) t :=
        hlin.exp
      have hmul := hexp.const_mul (p v)
      have heq : p v * (Real.exp (t * Y v) * (1 * Y v)) = p v * Y v * Real.exp (t * Y v) := by ring
      rwa [heq] at hmul
    exact HasDerivAt.fun_sum hterm
  have hN1_deriv : ∀ t : ℝ, HasDerivAt N1 (N2 t) t := by
    intro t
    have hterm : ∀ v ∈ (Finset.univ : Finset (Fin V)),
        HasDerivAt (fun s : ℝ => p v * Y v * Real.exp (s * Y v))
          (p v * Y v ^ 2 * Real.exp (t * Y v)) t := by
      intro v _
      have hlin : HasDerivAt (fun s : ℝ => s * Y v) (1 * Y v) t :=
        (hasDerivAt_id t).mul_const (Y v)
      have hexp : HasDerivAt (fun s : ℝ => Real.exp (s * Y v)) (Real.exp (t * Y v) * (1 * Y v)) t :=
        hlin.exp
      have hmul := hexp.const_mul (p v * Y v)
      have heq : p v * Y v * (Real.exp (t * Y v) * (1 * Y v)) = p v * Y v ^ 2 * Real.exp (t * Y v) := by
        ring
      rwa [heq] at hmul
    exact HasDerivAt.fun_sum hterm
  have hψ_deriv : ∀ t : ℝ, HasDerivAt ψ (ψ' t) t := by
    intro t
    have hcomp := (Real.hasDerivAt_log (ne_of_gt (hZ_pos t))).comp t (hZ_deriv t)
    have heq : (Z t)⁻¹ * N1 t = ψ' t := by dsimp only [ψ']; ring
    rwa [heq] at hcomp
  have hψ'_deriv : ∀ t : ℝ, HasDerivAt ψ' (ψ'' t) t := by
    intro t
    have hdiv := (hN1_deriv t).div (hZ_deriv t) (ne_of_gt (hZ_pos t))
    have heq : (N2 t * Z t - N1 t * N1 t) / Z t ^ 2 = ψ'' t := by dsimp only [ψ'']; ring
    rwa [heq] at hdiv
  -- Popoviciu variance bound: `ψ'' t ≤ (b - a)² / 4`
  have hψ''_le : ∀ t : ℝ, ψ'' t ≤ (b - a) ^ 2 / 4 := by
    intro t
    have hZt : 0 < Z t := hZ_pos t
    have hZ_ne : Z t ≠ 0 := ne_of_gt hZt
    have hvar_eq :
        ψ'' t = (∑ v : Fin V, p v * Real.exp (t * Y v) * (Y v - m) ^ 2) / Z t -
          (ψ' t - m) ^ 2 := by
      have hexp_num :
          ∑ v : Fin V, p v * Real.exp (t * Y v) * (Y v - m) ^ 2 =
            N2 t - 2 * m * N1 t + m ^ 2 * Z t := by
        dsimp only [N2, N1, Z]
        calc ∑ v : Fin V, p v * Real.exp (t * Y v) * (Y v - m) ^ 2
            = ∑ v : Fin V, (p v * Y v ^ 2 * Real.exp (t * Y v) -
                2 * m * (p v * Y v * Real.exp (t * Y v)) +
                m ^ 2 * (p v * Real.exp (t * Y v))) :=
                Finset.sum_congr rfl (fun v _ => by ring)
          _ = _ := by simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      rw [hexp_num]
      dsimp only [ψ'', ψ']
      field_simp [hZ_ne]
      ring
    have hYm_sq : ∀ v : Fin V, (Y v - m) ^ 2 ≤ ((b - a) / 2) ^ 2 := by
      intro v
      have hv := hX v
      have habs : |Y v - m| ≤ (b - a) / 2 := by
        dsimp only [Y, m]
        rw [abs_le]
        constructor <;> linarith
      have hsq := pow_le_pow_left₀ (abs_nonneg _) habs 2
      rwa [sq_abs] at hsq
    have hnum_le :
        ∑ v : Fin V, p v * Real.exp (t * Y v) * (Y v - m) ^ 2 ≤
          Z t * ((b - a) / 2) ^ 2 := by
      calc ∑ v : Fin V, p v * Real.exp (t * Y v) * (Y v - m) ^ 2
          ≤ ∑ v : Fin V, p v * Real.exp (t * Y v) * ((b - a) / 2) ^ 2 :=
              Finset.sum_le_sum (fun v _ =>
                mul_le_mul_of_nonneg_left (hYm_sq v)
                  (mul_nonneg (le_of_lt (hp_pos v)) (le_of_lt (Real.exp_pos _))))
        _ = Z t * ((b - a) / 2) ^ 2 := by rw [← Finset.sum_mul]
    have hdiv_le :
        (∑ v : Fin V, p v * Real.exp (t * Y v) * (Y v - m) ^ 2) / Z t ≤ (b - a) ^ 2 / 4 := by
      rw [div_le_iff₀ hZt]
      linarith
    linarith [hvar_eq, hdiv_le, sq_nonneg (ψ' t - m)]
  -- Integrate twice via `exists_hasDerivAt_eq_slope`
  have hZ0 : Z 0 = 1 := by
    dsimp only [Z]
    simpa [zero_mul, Real.exp_zero, mul_one] using hp_sum
  have hψ0 : ψ 0 = 0 := by dsimp only [ψ]; rw [hZ0, Real.log_one]
  have hN10 : N1 0 = 0 := by
    dsimp only [N1, Y]
    calc ∑ v : Fin V, p v * (X v - μ) * Real.exp (0 * (X v - μ))
        = ∑ v : Fin V, (p v * X v - p v * μ) :=
            Finset.sum_congr rfl (fun v _ => by simp [zero_mul, Real.exp_zero]; ring)
      _ = (∑ v : Fin V, p v * X v) - (∑ v : Fin V, p v) * μ := by
            rw [Finset.sum_sub_distrib, ← Finset.sum_mul]
      _ = 0 := by rw [hp_sum, one_mul]; dsimp only [μ]; ring
  have hψ'0 : ψ' 0 = 0 := by dsimp only [ψ']; rw [hN10, zero_div]
  have hg_le : ∀ t : ℝ, 0 ≤ t → ψ' t - (b - a) ^ 2 / 4 * t ≤ 0 := by
    intro t ht
    rcases eq_or_lt_of_le ht with rfl | ht_pos
    · rw [hψ'0]; ring_nf; exact le_rfl
    · let g : ℝ → ℝ := fun s => ψ' s - (b - a) ^ 2 / 4 * s
      let g' : ℝ → ℝ := fun s => ψ'' s - (b - a) ^ 2 / 4
      have hg_deriv : ∀ s : ℝ, HasDerivAt g (g' s) s := by
        intro s
        have hlin : HasDerivAt (fun u : ℝ => (b - a) ^ 2 / 4 * u) ((b - a) ^ 2 / 4 * 1) s :=
          (hasDerivAt_id s).const_mul ((b - a) ^ 2 / 4)
        have hsub := (hψ'_deriv s).sub hlin
        have heq : ψ'' s - (b - a) ^ 2 / 4 * 1 = g' s := by dsimp only [g']; ring
        rwa [heq] at hsub
      have hcont : ContinuousOn g (Set.Icc 0 t) :=
        fun s _ => (hg_deriv s).continuousAt.continuousWithinAt
      obtain ⟨c, _, hc⟩ := exists_hasDerivAt_eq_slope g g' ht_pos hcont (fun s _ => hg_deriv s)
      have hg0 : g 0 = 0 := by dsimp only [g]; rw [hψ'0]; ring
      have hslope : g t = g' c * t := by
        rw [hg0, sub_zero, sub_zero] at hc
        rw [hc, div_mul_cancel₀ _ (ne_of_gt ht_pos)]
      have hgc_le : g' c ≤ 0 := by dsimp only [g']; linarith [hψ''_le c]
      have hprod : g' c * t ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hgc_le (le_of_lt ht_pos)
      simpa [g, hslope] using hprod
  have hψ1_le : ψ 1 ≤ (b - a) ^ 2 / 8 := by
    let h : ℝ → ℝ := fun s => ψ s - (b - a) ^ 2 / 8 * s ^ 2
    let h' : ℝ → ℝ := fun s => ψ' s - (b - a) ^ 2 / 4 * s
    have hh_deriv : ∀ s : ℝ, HasDerivAt h (h' s) s := by
      intro s
      have hsq : HasDerivAt (fun u : ℝ => u ^ 2) (2 * s ^ (2 - 1)) s := hasDerivAt_pow 2 s
      have hmul := hsq.const_mul ((b - a) ^ 2 / 8)
      have hsub := (hψ_deriv s).sub hmul
      have heq : ψ' s - (b - a) ^ 2 / 8 * (2 * s ^ (2 - 1)) = h' s := by dsimp only [h']; ring
      rwa [heq] at hsub
    have hcont : ContinuousOn h (Set.Icc 0 1) :=
      fun s _ => (hh_deriv s).continuousAt.continuousWithinAt
    obtain ⟨c, hc_mem, hc⟩ := exists_hasDerivAt_eq_slope h h' (by norm_num : (0 : ℝ) < 1) hcont
      (fun s _ => hh_deriv s)
    have hh0 : h 0 = 0 := by dsimp only [h]; rw [hψ0]; ring
    rw [hh0, sub_zero, sub_zero, div_one] at hc
    have hhc_le : h' c ≤ 0 := hg_le c (le_of_lt hc_mem.1)
    have hh1 : h 1 ≤ 0 := by linarith
    dsimp only [h] at hh1
    linarith
  have hZ1 : Z 1 = Real.exp (-μ) * ∑ v : Fin V, p v * Real.exp (X v) := by
    dsimp only [Z, Y]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun v _ => ?_)
    rw [one_mul, sub_eq_add_neg, Real.exp_add]
    ring
  have hsum_pos : 0 < ∑ v : Fin V, p v * Real.exp (X v) := by
    let v0 : Fin V := ⟨0, hV⟩
    exact Finset.sum_pos' (fun v _ => mul_nonneg (le_of_lt (hp_pos v)) (le_of_lt (Real.exp_pos _)))
      ⟨v0, Finset.mem_univ v0, mul_pos (hp_pos v0) (Real.exp_pos _)⟩
  have hψ1_eq : ψ 1 = Real.log (∑ v : Fin V, p v * Real.exp (X v)) - ∑ v : Fin V, p v * X v := by
    dsimp only [ψ]
    rw [hZ1, Real.log_mul (ne_of_gt (Real.exp_pos _)) (ne_of_gt hsum_pos), Real.log_exp]
    dsimp only [μ]; ring
  linarith

/-- **Shift-Invariant Logit-Oscillation CE, Softmax TV & Bidirectional Hoeffding KL Certificate
(`logit_oscillation_ce_tv_kl_cert`):**
For any nonempty vocabulary (`0 < V`) and teacher/student logits `zT, zS : Fin V → ℝ`, let
`D = max_v (zS v - zT v) - min_v (zS v - zT v)` be the exact shift-invariant logit-error
oscillation:
1. `0 ≤ D`, and if `∀ v, |zS v - zT v| ≤ ε`, then `D ≤ 2 * ε`.
2. Tight oscillation CE & softmax `ℓ₁`/TV bounds (2× sharper than uniform bounds under common shift):
   `∀ y, |crossEntropy zS y - crossEntropy zT y| ≤ D` and
   `∑ v, |softmaxVec zS v - softmaxVec zT v| ≤ 2 * Real.tanh (D / 4)`.
3. Exact KL-CGF identity:
   `klSoftmax zT zS = Real.log (∑ v, softmaxVec zT v * Real.exp (zS v - zT v)) - ∑ v, softmaxVec zT v * (zS v - zT v)`.
4. Exact bidirectional Hoeffding KL divergence bounds:
   `klSoftmax zT zS ≤ D ^ 2 / 8` AND `klSoftmax zS zT ≤ D ^ 2 / 8`. -/
theorem logit_oscillation_ce_tv_kl_cert {V : ℕ} (hV : 0 < V)
    (zT zS : Fin V → ℝ) :
    let hne : (Finset.univ : Finset (Fin V)).Nonempty := ⟨⟨0, hV⟩, Finset.mem_univ _⟩
    let dMax : ℝ := Finset.univ.sup' hne (fun v => zS v - zT v)
    let dMin : ℝ := Finset.univ.inf' hne (fun v => zS v - zT v)
    let D : ℝ := dMax - dMin
    0 ≤ D ∧
    (∀ {ε : ℝ}, (∀ v : Fin V, |zS v - zT v| ≤ ε) → D ≤ 2 * ε) ∧
    (∀ y : Fin V, |crossEntropy zS y - crossEntropy zT y| ≤ D) ∧
    (∑ v : Fin V, |softmaxVec zS v - softmaxVec zT v|) ≤ 2 * Real.tanh (D / 4) ∧
    klSoftmax zT zS =
      Real.log (∑ v : Fin V, softmaxVec zT v * Real.exp (zS v - zT v)) -
        ∑ v : Fin V, softmaxVec zT v * (zS v - zT v) ∧
    klSoftmax zT zS ≤ D ^ 2 / 8 ∧
    klSoftmax zS zT ≤ D ^ 2 / 8 := by
  intro hne dMax dMin D
  have hbounds : ∀ v : Fin V, dMin ≤ zS v - zT v ∧ zS v - zT v ≤ dMax := fun v =>
    ⟨Finset.inf'_le (f := fun w => zS w - zT w) (Finset.mem_univ v),
     Finset.le_sup' (f := fun w => zS w - zT w) (Finset.mem_univ v)⟩
  have hD_nn : 0 ≤ D := by
    have h0 := hbounds ⟨0, hV⟩
    dsimp only [D]; linarith
  have hD_le_eps : ∀ {ε : ℝ}, (∀ v : Fin V, |zS v - zT v| ≤ ε) → D ≤ 2 * ε := by
    intro ε hε
    have hmax_le : dMax ≤ ε := Finset.sup'_le hne _ (fun v _ => (abs_le.mp (hε v)).2)
    have hmin_ge : -ε ≤ dMin := Finset.le_inf' hne _ (fun v _ => (abs_le.mp (hε v)).1)
    dsimp only [D]; linarith
  -- Center `zS` by `c = (dMax + dMin) / 2`
  let c : ℝ := (dMax + dMin) / 2
  let zSc : Fin V → ℝ := fun v => zS v - c
  have hsoft_shift : softmaxVec zSc = softmaxVec zS := by
    funext v
    unfold softmaxVec
    have hsum_shift : ∑ w : Fin V, Real.exp (zSc w) = Real.exp (-c) * ∑ w : Fin V, Real.exp (zS w) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun w _ => ?_)
      dsimp only [zSc]
      rw [sub_eq_add_neg, Real.exp_add]; ring
    have hnum_shift : Real.exp (zSc v) = Real.exp (-c) * Real.exp (zS v) := by
      dsimp only [zSc]; rw [sub_eq_add_neg, Real.exp_add]; ring
    rw [hnum_shift, hsum_shift]
    exact mul_div_mul_left _ _ (ne_of_gt (Real.exp_pos _))
  have hce_shift : ∀ y : Fin V, crossEntropy zSc y = crossEntropy zS y := by
    intro y
    unfold crossEntropy logSumExp
    have hsum_shift : ∑ w : Fin V, Real.exp (zSc w) = Real.exp (-c) * ∑ w : Fin V, Real.exp (zS w) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun w _ => ?_)
      dsimp only [zSc]; rw [sub_eq_add_neg, Real.exp_add]; ring
    rw [hsum_shift, Real.log_mul (ne_of_gt (Real.exp_pos _)) (ne_of_gt (sum_exp_pos hV zS)),
        Real.log_exp]
    dsimp only [zSc]; ring
  have hcenter_bound : ∀ v : Fin V, |zSc v - zT v| ≤ D / 2 := by
    intro v
    have hv := hbounds v
    dsimp only [zSc, c, D]
    rw [abs_le]
    constructor <;> linarith
  have hce_tv := output_logit_ce_and_softmax_tv_cert hV zT zSc (by linarith) hcenter_bound
  have hce : ∀ y : Fin V, |crossEntropy zS y - crossEntropy zT y| ≤ D := by
    intro y
    have h := hce_tv.2.1 y
    rw [hce_shift y] at h
    linarith
  have htv : (∑ v : Fin V, |softmaxVec zS v - softmaxVec zT v|) ≤ 2 * Real.tanh (D / 4) := by
    have h := hce_tv.2.2.1
    rw [hsoft_shift] at h
    have h4 : D / 2 / 2 = D / 4 := by ring
    rwa [h4] at h
  -- Exact KL-CGF identity for any pair `(z1, z2)`
  have hkl_id : ∀ z1 z2 : Fin V → ℝ,
      klSoftmax z1 z2 =
        Real.log (∑ v : Fin V, softmaxVec z1 v * Real.exp (z2 v - z1 v)) -
          ∑ v : Fin V, softmaxVec z1 v * (z2 v - z1 v) := by
    intro z1 z2
    set S1 := ∑ w : Fin V, Real.exp (z1 w)
    set S2 := ∑ w : Fin V, Real.exp (z2 w)
    have hS1 : 0 < S1 := sum_exp_pos hV z1
    have hS2 : 0 < S2 := sum_exp_pos hV z2
    have hratio : ∑ v : Fin V, softmaxVec z1 v * Real.exp (z2 v - z1 v) = S2 / S1 := by
      calc ∑ v : Fin V, softmaxVec z1 v * Real.exp (z2 v - z1 v)
          = ∑ v : Fin V, Real.exp (z2 v) / S1 := by
              refine Finset.sum_congr rfl (fun v _ => ?_)
              unfold softmaxVec
              rw [div_mul_eq_mul_div, ← Real.exp_add]
              congr 2; ring
        _ = S2 / S1 := (Finset.sum_div _ _ _).symm
    have hlog_term : ∀ v : Fin V,
        Real.log (softmaxVec z1 v / softmaxVec z2 v) =
          Real.log (S2 / S1) - (z2 v - z1 v) := by
      intro v
      have hdiv : softmaxVec z1 v / softmaxVec z2 v =
          Real.exp (z1 v - z2 v) * (S2 / S1) := by
        unfold softmaxVec
        have he1 : Real.exp (z1 v) ≠ 0 := ne_of_gt (Real.exp_pos _)
        have he2 : Real.exp (z2 v) ≠ 0 := ne_of_gt (Real.exp_pos _)
        rw [Real.exp_sub]
        field_simp [ne_of_gt hS1, ne_of_gt hS2, he1, he2]
        dsimp only [S1, S2]; ring
      rw [hdiv, Real.log_mul (ne_of_gt (Real.exp_pos _)) (ne_of_gt (div_pos hS2 hS1)),
          Real.log_exp]
      ring
    unfold klSoftmax
    rw [hratio]
    calc ∑ v : Fin V, softmaxVec z1 v * Real.log (softmaxVec z1 v / softmaxVec z2 v)
        = ∑ v : Fin V, (softmaxVec z1 v * Real.log (S2 / S1) - softmaxVec z1 v * (z2 v - z1 v)) :=
            Finset.sum_congr rfl (fun v _ => by rw [hlog_term v]; ring)
      _ = (∑ v : Fin V, softmaxVec z1 v) * Real.log (S2 / S1) -
          ∑ v : Fin V, softmaxVec z1 v * (z2 v - z1 v) := by
            rw [Finset.sum_sub_distrib, ← Finset.sum_mul]
      _ = Real.log (S2 / S1) - ∑ v : Fin V, softmaxVec z1 v * (z2 v - z1 v) := by
            rw [sum_softmaxVec_eq_one hV z1, one_mul]
  have hkl_fwd : klSoftmax zT zS ≤ D ^ 2 / 8 := by
    rw [hkl_id zT zS]
    exact hoeffding_cgf_le hV (softmaxVec zT) (fun v => zS v - zT v) dMin dMax
      (softmaxVec_pos hV zT) (sum_softmaxVec_eq_one hV zT) hbounds
  have hkl_rev : klSoftmax zS zT ≤ D ^ 2 / 8 := by
    rw [hkl_id zS zT]
    have hbounds_rev : ∀ v : Fin V, -dMax ≤ zT v - zS v ∧ zT v - zS v ≤ -dMin := fun v =>
      ⟨by linarith [(hbounds v).2], by linarith [(hbounds v).1]⟩
    have h := hoeffding_cgf_le hV (softmaxVec zS) (fun v => zT v - zS v) (-dMax) (-dMin)
      (softmaxVec_pos hV zS) (sum_softmaxVec_eq_one hV zS) hbounds_rev
    have heq : (-dMin - -dMax) ^ 2 / 8 = D ^ 2 / 8 := by dsimp only [D]; ring
    rwa [heq] at h
  exact ⟨hD_nn, hD_le_eps, hce, htv, hkl_id zT zS, hkl_fwd, hkl_rev⟩

/-- Joint hidden-and-retrieval linear functional pullback bound through the fusion block. -/
private theorem fusion_linear_pullback_bound {dH dR dF : ℕ}
    (W_in_h : Rect dF dH) (W_in_r : Rect dF dR) (b_in : Fin dF → ℝ)
    (W_out : Rect dH dF) (σ : ℝ → ℝ)
    (w : Fin dH → ℝ) (hT hS : Fin dH → ℝ) (rT rS : Fin dR → ℝ)
    (ε_h ε_r : ℝ) (L : Fin dF → ℝ)
    (hL_nn : ∀ j : Fin dF, 0 ≤ L j)
    (hh : Real.sqrt (normSq (vecSub hT hS)) ≤ ε_h)
    (hr : Real.sqrt (normSq (vecSub rT rS)) ≤ ε_r)
    (hσ : ∀ (j : Fin dF) (x : ℝ),
      |x - fusionPreAct W_in_h W_in_r b_in hS rS j| ≤
        Real.sqrt (normSq (fun c => W_in_h j c)) * ε_h +
        Real.sqrt (normSq (fun c => W_in_r j c)) * ε_r →
      |σ x - σ (fusionPreAct W_in_h W_in_r b_in hS rS j)| ≤
        L j * |x - fusionPreAct W_in_h W_in_r b_in hS rS j|) :
    let u : Fin dF → ℝ := W_out.transpose.mulVec w
    |vecDot w (fusionHidden W_in_h W_in_r b_in W_out σ hT rT) -
     vecDot w (fusionHidden W_in_h W_in_r b_in W_out σ hS rS)| ≤
      Real.sqrt (normSq w) * ε_h +
      min ((∑ j : Fin dF, |u j| * L j * Real.sqrt (normSq (fun c => W_in_h j c))) * ε_h)
          (Real.sqrt (normSq (fun j => u j * L j)) * opNormRect W_in_h * ε_h) +
      min ((∑ j : Fin dF, |u j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r)
          (Real.sqrt (normSq (fun j => u j * L j)) * opNormRect W_in_r * ε_r) := by
  intro u
  set preT := fusionPreAct W_in_h W_in_r b_in hT rT
  set preS := fusionPreAct W_in_h W_in_r b_in hS rS
  have hpre_diff : ∀ j : Fin dF,
      preT j - preS j =
        (W_in_h.mulVec (vecSub hT hS)) j + (W_in_r.mulVec (vecSub rT rS)) j := by
    intro j
    dsimp only [preT, preS, fusionPreAct]
    simp only [Matrix.mulVec, dotProduct, vecSub]
    have h1 : (∑ c : Fin dH, W_in_h j c * hT c) - (∑ c : Fin dH, W_in_h j c * hS c) =
        ∑ c : Fin dH, W_in_h j c * (hT c - hS c) := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl (fun c _ => by ring)
    have h2 : (∑ c : Fin dR, W_in_r j c * rT c) - (∑ c : Fin dR, W_in_r j c * rS c) =
        ∑ c : Fin dR, W_in_r j c * (rT c - rS c) := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl (fun c _ => by ring)
    linarith
  have hpre_row_h : ∀ j : Fin dF,
      |(W_in_h.mulVec (vecSub hT hS)) j| ≤ Real.sqrt (normSq (fun c => W_in_h j c)) * ε_h := by
    intro j
    have hd : (W_in_h.mulVec (vecSub hT hS)) j = vecDot (fun c => W_in_h j c) (vecSub hT hS) := rfl
    rw [hd]
    exact (abs_vecDot_le_sqrt_normSq _ _).trans
      (mul_le_mul_of_nonneg_left hh (Real.sqrt_nonneg _))
  have hpre_row_r : ∀ j : Fin dF,
      |(W_in_r.mulVec (vecSub rT rS)) j| ≤ Real.sqrt (normSq (fun c => W_in_r j c)) * ε_r := by
    intro j
    have hd : (W_in_r.mulVec (vecSub rT rS)) j = vecDot (fun c => W_in_r j c) (vecSub rT rS) := rfl
    rw [hd]
    exact (abs_vecDot_le_sqrt_normSq _ _).trans
      (mul_le_mul_of_nonneg_left hr (Real.sqrt_nonneg _))
  have hpre_int : ∀ j : Fin dF,
      |preT j - preS j| ≤
        Real.sqrt (normSq (fun c => W_in_h j c)) * ε_h +
        Real.sqrt (normSq (fun c => W_in_r j c)) * ε_r := by
    intro j
    rw [hpre_diff j]
    exact (abs_add_le _ _).trans (add_le_add (hpre_row_h j) (hpre_row_r j))
  have hpull :
      vecDot w (fusionHidden W_in_h W_in_r b_in W_out σ hT rT) -
      vecDot w (fusionHidden W_in_h W_in_r b_in W_out σ hS rS) =
        vecDot w (vecSub hT hS) + ∑ j : Fin dF, u j * (σ (preT j) - σ (preS j)) := by
    unfold vecDot fusionHidden
    simp only [Matrix.mulVec, dotProduct, vecSub, u, Matrix.transpose_apply]
    calc (∑ i : Fin dH, w i * (hT i + ∑ j : Fin dF, W_out i j * σ (preT j))) -
          (∑ i : Fin dH, w i * (hS i + ∑ j : Fin dF, W_out i j * σ (preS j)))
        = (∑ i : Fin dH, w i * (hT i - hS i)) +
          ∑ i : Fin dH, ∑ j : Fin dF, (W_out i j * w i) * (σ (preT j) - σ (preS j)) := by
            rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl (fun i _ => ?_)
            rw [mul_add, mul_add, Finset.mul_sum, Finset.mul_sum]
            have hsub :
                (∑ j : Fin dF, w i * (W_out i j * σ (preT j))) -
                (∑ j : Fin dF, w i * (W_out i j * σ (preS j))) =
                ∑ j : Fin dF, W_out i j * w i * (σ (preT j) - σ (preS j)) := by
              rw [← Finset.sum_sub_distrib]
              exact Finset.sum_congr rfl (fun j _ => by ring)
            linarith
      _ = (∑ i : Fin dH, w i * (hT i - hS i)) +
          ∑ j : Fin dF, (∑ i : Fin dH, W_out i j * w i) * (σ (preT j) - σ (preS j)) := by
            congr 1
            rw [Finset.sum_comm]
            exact Finset.sum_congr rfl (fun j _ => (Finset.sum_mul ..).symm)
  have hdirect : |vecDot w (vecSub hT hS)| ≤ Real.sqrt (normSq w) * ε_h :=
    (abs_vecDot_le_sqrt_normSq w (vecSub hT hS)).trans
      (mul_le_mul_of_nonneg_left hh (Real.sqrt_nonneg _))
  have hsum_split :
      |∑ j : Fin dF, u j * (σ (preT j) - σ (preS j))| ≤
        (∑ j : Fin dF, |u j| * L j * |(W_in_h.mulVec (vecSub hT hS)) j|) +
        (∑ j : Fin dF, |u j| * L j * |(W_in_r.mulVec (vecSub rT rS)) j|) := by
    calc |∑ j : Fin dF, u j * (σ (preT j) - σ (preS j))|
        ≤ ∑ j : Fin dF, |u j * (σ (preT j) - σ (preS j))| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ j : Fin dF, (|u j| * L j * |(W_in_h.mulVec (vecSub hT hS)) j| +
            |u j| * L j * |(W_in_r.mulVec (vecSub rT rS)) j|) := by
            refine Finset.sum_le_sum (fun j _ => ?_)
            rw [abs_mul]
            have hσj := hσ j (preT j) (hpre_int j)
            have htri : |preT j - preS j| ≤
                |(W_in_h.mulVec (vecSub hT hS)) j| + |(W_in_r.mulVec (vecSub rT rS)) j| := by
              rw [hpre_diff j]; exact abs_add_le _ _
            have h1 : |σ (preT j) - σ (preS j)| ≤
                L j * (|(W_in_h.mulVec (vecSub hT hS)) j| + |(W_in_r.mulVec (vecSub rT rS)) j|) :=
              hσj.trans (mul_le_mul_of_nonneg_left htri (hL_nn j))
            have h2 := mul_le_mul_of_nonneg_left h1 (abs_nonneg (u j))
            linarith
      _ = _ := Finset.sum_add_distrib
  have h_h_L1 : (∑ j : Fin dF, |u j| * L j * |(W_in_h.mulVec (vecSub hT hS)) j|) ≤
      (∑ j : Fin dF, |u j| * L j * Real.sqrt (normSq (fun c => W_in_h j c))) * ε_h := by
    rw [Finset.sum_mul]
    refine Finset.sum_le_sum (fun j _ => ?_)
    have hnn : 0 ≤ |u j| * L j := mul_nonneg (abs_nonneg _) (hL_nn j)
    calc |u j| * L j * |(W_in_h.mulVec (vecSub hT hS)) j|
        ≤ |u j| * L j * (Real.sqrt (normSq (fun c => W_in_h j c)) * ε_h) :=
            mul_le_mul_of_nonneg_left (hpre_row_h j) hnn
      _ = |u j| * L j * Real.sqrt (normSq (fun c => W_in_h j c)) * ε_h := by ring
  have h_h_L2 : (∑ j : Fin dF, |u j| * L j * |(W_in_h.mulVec (vecSub hT hS)) j|) ≤
      Real.sqrt (normSq (fun j => u j * L j)) * opNormRect W_in_h * ε_h := by
    have hcs := abs_vecDot_le_sqrt_normSq
      (fun j => |u j| * L j) (fun j => |(W_in_h.mulVec (vecSub hT hS)) j|)
    have hdot_nn : 0 ≤ vecDot (fun j => |u j| * L j) (fun j => |(W_in_h.mulVec (vecSub hT hS)) j|) :=
      Finset.sum_nonneg (fun j _ => mul_nonneg (mul_nonneg (abs_nonneg _) (hL_nn j)) (abs_nonneg _))
    rw [abs_of_nonneg hdot_nn] at hcs
    have hns1 : normSq (fun j => |u j| * L j) = normSq (fun j => u j * L j) := by
      unfold normSq
      exact Finset.sum_congr rfl (fun j _ => by rw [mul_pow, sq_abs, mul_pow])
    have hns2 : normSq (fun j => |(W_in_h.mulVec (vecSub hT hS)) j|) =
        normSq (W_in_h.mulVec (vecSub hT hS)) := by
      unfold normSq
      exact Finset.sum_congr rfl (fun j _ => sq_abs _)
    rw [hns1, hns2] at hcs
    have hop := (sqrt_normSq_mulVec_le_opNorm W_in_h (vecSub hT hS)).trans
      (mul_le_mul_of_nonneg_left hh (opNormRect_nonneg _))
    calc (∑ j : Fin dF, |u j| * L j * |(W_in_h.mulVec (vecSub hT hS)) j|)
        ≤ Real.sqrt (normSq (fun j => u j * L j)) * Real.sqrt (normSq (W_in_h.mulVec (vecSub hT hS))) := hcs
      _ ≤ Real.sqrt (normSq (fun j => u j * L j)) * (opNormRect W_in_h * ε_h) :=
            mul_le_mul_of_nonneg_left hop (Real.sqrt_nonneg _)
      _ = Real.sqrt (normSq (fun j => u j * L j)) * opNormRect W_in_h * ε_h := by ring
  have h_r_L1 : (∑ j : Fin dF, |u j| * L j * |(W_in_r.mulVec (vecSub rT rS)) j|) ≤
      (∑ j : Fin dF, |u j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r := by
    rw [Finset.sum_mul]
    refine Finset.sum_le_sum (fun j _ => ?_)
    have hnn : 0 ≤ |u j| * L j := mul_nonneg (abs_nonneg _) (hL_nn j)
    calc |u j| * L j * |(W_in_r.mulVec (vecSub rT rS)) j|
        ≤ |u j| * L j * (Real.sqrt (normSq (fun c => W_in_r j c)) * ε_r) :=
            mul_le_mul_of_nonneg_left (hpre_row_r j) hnn
      _ = |u j| * L j * Real.sqrt (normSq (fun c => W_in_r j c)) * ε_r := by ring
  have h_r_L2 : (∑ j : Fin dF, |u j| * L j * |(W_in_r.mulVec (vecSub rT rS)) j|) ≤
      Real.sqrt (normSq (fun j => u j * L j)) * opNormRect W_in_r * ε_r := by
    have hcs := abs_vecDot_le_sqrt_normSq
      (fun j => |u j| * L j) (fun j => |(W_in_r.mulVec (vecSub rT rS)) j|)
    have hdot_nn : 0 ≤ vecDot (fun j => |u j| * L j) (fun j => |(W_in_r.mulVec (vecSub rT rS)) j|) :=
      Finset.sum_nonneg (fun j _ => mul_nonneg (mul_nonneg (abs_nonneg _) (hL_nn j)) (abs_nonneg _))
    rw [abs_of_nonneg hdot_nn] at hcs
    have hns1 : normSq (fun j => |u j| * L j) = normSq (fun j => u j * L j) := by
      unfold normSq
      exact Finset.sum_congr rfl (fun j _ => by rw [mul_pow, sq_abs, mul_pow])
    have hns2 : normSq (fun j => |(W_in_r.mulVec (vecSub rT rS)) j|) =
        normSq (W_in_r.mulVec (vecSub rT rS)) := by
      unfold normSq
      exact Finset.sum_congr rfl (fun j _ => sq_abs _)
    rw [hns1, hns2] at hcs
    have hop := (sqrt_normSq_mulVec_le_opNorm W_in_r (vecSub rT rS)).trans
      (mul_le_mul_of_nonneg_left hr (opNormRect_nonneg _))
    calc (∑ j : Fin dF, |u j| * L j * |(W_in_r.mulVec (vecSub rT rS)) j|)
        ≤ Real.sqrt (normSq (fun j => u j * L j)) * Real.sqrt (normSq (W_in_r.mulVec (vecSub rT rS))) := hcs
      _ ≤ Real.sqrt (normSq (fun j => u j * L j)) * (opNormRect W_in_r * ε_r) :=
            mul_le_mul_of_nonneg_left hop (Real.sqrt_nonneg _)
      _ = Real.sqrt (normSq (fun j => u j * L j)) * opNormRect W_in_r * ε_r := by ring
  rw [hpull]
  have htri := abs_add_le (vecDot w (vecSub hT hS)) (∑ j : Fin dF, u j * (σ (preT j) - σ (preS j)))
  have hm_h := le_min h_h_L1 h_h_L2
  have hm_r := le_min h_r_L1 h_r_L2
  linarith

/-- **Joint Hidden + Retrieval Pulled-Back Logit Certificate (`pulledBack_fusion_full_logit_cert`):**
Simultaneously propagates BOTH a terminal hidden-state transport error `‖hT - hS‖₂ ≤ ε_h` AND a
semantic retrieval error `‖rT - rS‖₂ ≤ ε_r` through the fusion layer `(W_in_h, W_in_r, b_in, W_out, σ)`
and LM head `(W_head, b_head)`, certifying both single-logit and pairwise-logit bounds with
`min(ℓ₁, ℓ₂)` sensitivity on each branch. -/
theorem pulledBack_fusion_full_logit_cert {V dH dR dF : ℕ}
    (W_in_h : Rect dF dH) (W_in_r : Rect dF dR) (b_in : Fin dF → ℝ)
    (W_out : Rect dH dF) (W_head : Rect V dH) (b_head : Fin V → ℝ)
    (σ : ℝ → ℝ) (hT hS : Fin dH → ℝ) (rT rS : Fin dR → ℝ)
    (ε_h ε_r : ℝ) (L : Fin dF → ℝ)
    (hL_nn : ∀ j : Fin dF, 0 ≤ L j)
    (hh : Real.sqrt (normSq (vecSub hT hS)) ≤ ε_h)
    (hr : Real.sqrt (normSq (vecSub rT rS)) ≤ ε_r)
    (hσ : ∀ (j : Fin dF) (x : ℝ),
      |x - fusionPreAct W_in_h W_in_r b_in hS rS j| ≤
        Real.sqrt (normSq (fun c => W_in_h j c)) * ε_h +
        Real.sqrt (normSq (fun c => W_in_r j c)) * ε_r →
      |σ x - σ (fusionPreAct W_in_h W_in_r b_in hS rS j)| ≤
        L j * |x - fusionPreAct W_in_h W_in_r b_in hS rS j|) :
    let zT := lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ hT rT)
    let zS := lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ hS rS)
    (∀ b : Fin V,
      let wRow : Fin dH → ℝ := fun i => W_head b i
      let uRow : Fin dF → ℝ := W_out.transpose.mulVec wRow
      |zT b - zS b| ≤
        Real.sqrt (normSq wRow) * ε_h +
        min ((∑ j : Fin dF, |uRow j| * L j * Real.sqrt (normSq (fun c => W_in_h j c))) * ε_h)
            (Real.sqrt (normSq (fun j => uRow j * L j)) * opNormRect W_in_h * ε_h) +
        min ((∑ j : Fin dF, |uRow j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r)
            (Real.sqrt (normSq (fun j => uRow j * L j)) * opNormRect W_in_r * ε_r)) ∧
    (∀ a b : Fin V,
      let wDiff : Fin dH → ℝ := fun i => W_head a i - W_head b i
      let uPair : Fin dF → ℝ := W_out.transpose.mulVec wDiff
      |(zT a - zT b) - (zS a - zS b)| ≤
        Real.sqrt (normSq wDiff) * ε_h +
        min ((∑ j : Fin dF, |uPair j| * L j * Real.sqrt (normSq (fun c => W_in_h j c))) * ε_h)
            (Real.sqrt (normSq (fun j => uPair j * L j)) * opNormRect W_in_h * ε_h) +
        min ((∑ j : Fin dF, |uPair j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r)
            (Real.sqrt (normSq (fun j => uPair j * L j)) * opNormRect W_in_r * ε_r)) := by
  intro zT zS
  constructor
  · intro b
    have heq : zT b - zS b =
        vecDot (fun i => W_head b i) (fusionHidden W_in_h W_in_r b_in W_out σ hT rT) -
        vecDot (fun i => W_head b i) (fusionHidden W_in_h W_in_r b_in W_out σ hS rS) := by
      dsimp only [zT, zS, lmLogits, vecDot, Matrix.mulVec, dotProduct]; ring
    rw [heq]
    exact fusion_linear_pullback_bound W_in_h W_in_r b_in W_out σ (fun i => W_head b i)
      hT hS rT rS ε_h ε_r L hL_nn hh hr hσ
  · intro a b
    have heq : (zT a - zT b) - (zS a - zS b) =
        vecDot (fun i => W_head a i - W_head b i) (fusionHidden W_in_h W_in_r b_in W_out σ hT rT) -
        vecDot (fun i => W_head a i - W_head b i) (fusionHidden W_in_h W_in_r b_in W_out σ hS rS) := by
      dsimp only [zT, zS, lmLogits, vecDot, Matrix.mulVec, dotProduct]
      have h1 : ∀ y : Fin dH → ℝ,
          (∑ i : Fin dH, W_head a i * y i) - (∑ i : Fin dH, W_head b i * y i) =
            ∑ i : Fin dH, (W_head a i - W_head b i) * y i := by
        intro y
        rw [← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl (fun i _ => by ring)
      linarith [h1 (fusionHidden W_in_h W_in_r b_in W_out σ hT rT),
                h1 (fusionHidden W_in_h W_in_r b_in W_out σ hS rS)]
    rw [heq]
    exact fusion_linear_pullback_bound W_in_h W_in_r b_in W_out σ
      (fun i => W_head a i - W_head b i) hT hS rT rS ε_h ε_r L hL_nn hh hr hσ

/-- **Flagship Chord v7.0 Master ATG Weight-Transport, Healing, Logit & Arithmetic Safety
Certificate (`atg_master_transport_logit_certificate`):**
Composes ALL layers of the Chord v7.0 ATG transport stack end-to-end with ZERO external
output-logit assumptions:
1. **Unrolled macro-block transport bound:** `‖h_T - h_S‖₂ ≤ ε_h = transportBudget L_layer b_layer e0 depth`.
2. **Mixed secant + remote-omission retrieval bound:** `‖r_dense - r_tilde‖₂ ≤ ε_r`.
3. **Internally derived per-token & uniform logit certificates:** derives `totalSingleBound b`
   and `ε_logit = max_b totalSingleBound b` directly from `ε_h`, `ε_r`, fusion weights, local
   activation bounds `L`, head-projection discrepancy, and terminal copy discrepancy.
4. **Strict Top-1 preservation:** `∀ b ≠ vStar, zTeacher b < zTeacher vStar`.
5. **Uniform AND oscillation-tightened CE, softmax `ℓ₁`/TV, and bidirectional Hoeffding KL:**
   `|ΔCE| ≤ 2 ε_logit`, `|ΔCE| ≤ D`, `‖p_S - p_T‖₁ ≤ 2 tanh(ε_logit / 2)`,
   `‖p_S - p_T‖₁ ≤ 2 tanh(D / 4)`, `D_KL(p_T ‖ p_S) ≤ D² / 8`, `D_KL(p_S ‖ p_T) ≤ D² / 8`,
   with `D ≤ 2 ε_logit`.
6. **O6 Clos-3 three-leg healing operator drift:** `‖(W1 + Δ1)(W2 + Δ2)(W3 + Δ3) - W1 W2 W3‖_op ≤ ∏(s_i + δ_i) - ∏ s_i`.
7. **Exact-real FFN FP16 + Q30 + `1/2`-ULP safety (`box_rmsNorm_swiglu_fp16_q30_safe`).**
8. **Exact integer reversible rail arithmetic with zero wraparound (`checkedStack_no_wraparound`).** -/
theorem atg_master_transport_logit_certificate
    {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {V dH dK dV dF r dClos dFF_in dFF_h N_rail H_rail d_h_rail V_rail : ℕ}
    (hV : 0 < V)
    -- 1. Layerwise transport recurrence
    (depth : ℕ) (e_traj L_layer b_layer : ℕ → ℝ) (e0 : ℝ)
    (hL_layer : ∀ n, 0 ≤ L_layer n) (he0 : e_traj 0 ≤ e0)
    (hstep : ∀ n, e_traj (n + 1) ≤ L_layer n * e_traj n + b_layer n)
    (hT hS : Fin dH → ℝ) (hh_err : Real.sqrt (normSq (vecSub hT hS)) ≤ e_traj depth)
    -- 2. Mixed secant + remote-omission semantic retrieval
    {Rset : Finset ι} {pages opened omitted : Finset P}
    {pageOf : P → SemanticPage ι dK dV}
    {B : P → Rect dV r} {Af : P → Rect dK r} {η : P → ℝ}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {u τ M_v : ℝ} (q : Fin dK → ℝ)
    (hpart : PagePartition Rset pages pageOf ω k v)
    (hopen_sub : opened ⊆ pages) (homit_sub : omitted ⊆ pages \ opened)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v)
    (hv : ∀ i ∈ Rset, Real.sqrt (normSq (v i)) ≤ M_v)
    (hspec : ∀ c ∈ (pages \ omitted) \ opened,
      opNormRect (pageCovRect (pageOf c) ω k v - B c * (Af c).transpose) ≤ η c)
    -- 3. Fusion, LM heads & terminal copy logits
    (W_in_h : Rect dF dH) (W_in_r : Rect dF dV) (b_in : Fin dF → ℝ)
    (W_out : Rect dH dF)
    (W_head_T W_head_S : Rect V dH) (b_head_T b_head_S copy_T copy_S : Fin V → ℝ)
    (σ : ℝ → ℝ) (vStar : Fin V) (L : Fin dF → ℝ) (R_out : ℝ)
    (hL_nn : ∀ j : Fin dF, 0 ≤ L j)
    (hRout :
      let rDense := visibleDenseRetrieval Rset u ω (fun i => τ * vecDot q (k i)) v
      Real.sqrt (normSq (fusionHidden W_in_h W_in_r b_in W_out σ hT rDense)) ≤ R_out)
    (hσ : ∀ (j : Fin dF) (x : ℝ),
      let rTilde := secantLowRankPagedRetrieval (pages \ omitted) opened pageOf B Af ω k v u τ q
      let ε_h := transportBudget L_layer b_layer e0 depth
      let ε_r :=
        (2 * M_v * pagedSecantTail (pages \ omitted) opened pageOf τ q +
          τ * Real.sqrt (normSq q) * secantLowRankSpecTail (pages \ omitted) opened pageOf η τ q) /
          secantPagedZ (pages \ omitted) opened pageOf ω k u τ q +
        2 * M_v * omittedSecantMass omitted pageOf τ q /
          (remoteOmitZLb pages opened omitted pageOf u τ q ω k +
            omittedSecantMass omitted pageOf τ q)
      |x - fusionPreAct W_in_h W_in_r b_in hS rTilde j| ≤
        Real.sqrt (normSq (fun c => W_in_h j c)) * ε_h +
        Real.sqrt (normSq (fun c => W_in_r j c)) * ε_r →
      |σ x - σ (fusionPreAct W_in_h W_in_r b_in hS rTilde j)| ≤
        L j * |x - fusionPreAct W_in_h W_in_r b_in hS rTilde j|)
    (hmargin : ∀ b : Fin V, b ≠ vStar →
      let rTilde := secantLowRankPagedRetrieval (pages \ omitted) opened pageOf B Af ω k v u τ q
      let zS : Fin V → ℝ := fun tok =>
        lmLogits W_head_S b_head_S (fusionHidden W_in_h W_in_r b_in W_out σ hS rTilde) tok + copy_S tok
      let ε_h := transportBudget L_layer b_layer e0 depth
      let ε_r :=
        (2 * M_v * pagedSecantTail (pages \ omitted) opened pageOf τ q +
          τ * Real.sqrt (normSq q) * secantLowRankSpecTail (pages \ omitted) opened pageOf η τ q) /
          secantPagedZ (pages \ omitted) opened pageOf ω k u τ q +
        2 * M_v * omittedSecantMass omitted pageOf τ q /
          (remoteOmitZLb pages opened omitted pageOf u τ q ω k +
            omittedSecantMass omitted pageOf τ q)
      let wDiffS : Fin dH → ℝ := fun i => W_head_S vStar i - W_head_S b i
      let uPair : Fin dF → ℝ := W_out.transpose.mulVec wDiffS
      let headDiffPair : Fin dH → ℝ :=
        fun i => (W_head_T vStar i - W_head_T b i) - (W_head_S vStar i - W_head_S b i)
      let pairErr :=
        Real.sqrt (normSq wDiffS) * ε_h +
        min ((∑ j : Fin dF, |uPair j| * L j * Real.sqrt (normSq (fun c => W_in_h j c))) * ε_h)
            (Real.sqrt (normSq (fun j => uPair j * L j)) * opNormRect W_in_h * ε_h) +
        min ((∑ j : Fin dF, |uPair j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r)
            (Real.sqrt (normSq (fun j => uPair j * L j)) * opNormRect W_in_r * ε_r) +
        Real.sqrt (normSq headDiffPair) * R_out +
        |(b_head_T vStar - b_head_T b) - (b_head_S vStar - b_head_S b)| +
        |(copy_T vStar - copy_T b) - (copy_S vStar - copy_S b)|
      pairErr < zS vStar - zS b)
    -- 4. O6 Clos-3 three-leg healing drift
    (W1 W2 W3 Δ1 Δ2 Δ3 : Rect dClos dClos) {s1 s2 s3 δ1 δ2 δ3 : ℝ}
    (hs1 : opNormRect W1 ≤ s1) (hs2 : opNormRect W2 ≤ s2) (hs3 : opNormRect W3 ≤ s3)
    (hδ1 : opNormRect Δ1 ≤ δ1) (hδ2 : opNormRect Δ2 ≤ δ2) (hδ3 : opNormRect Δ3 ≤ δ3)
    -- 5. Part V.4 exact-real FFN FP16 + Q30 safety
    (hd_ff : 0 < dFF_in) {ε_ff B_norm β_ff η_ff f_ff : ℝ}
    (hε_ff : 0 < ε_ff) (hB_ff : 0 ≤ B_norm) (nesterov : Bool)
    (γ₀ m₀ : Fin dFF_in → ℝ) (g_ff : ℕ → Fin dFF_in → ℝ)
    (hγ₀ : ∀ i : Fin dFF_in, |γ₀ i| ≤ B_norm)
    (W_g W_u : Rect dFF_h dFF_in) (W_d : Rect dFF_in dFF_h) (T_ff : ℕ) (x_ff : Fin dFF_in → ℝ)
    (hfp16_cap : opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (dFF_in : ℝ) < 65504)
    (hq30_cap : opNormRect W_d * opNormRect W_g * opNormRect W_u * B_norm ^ 2 * (dFF_in : ℝ) <
      (2 : ℝ) ^ (30 : ℕ))
    -- 6. Checked reversible integer rail safety
    {v0Fn : (Fin N_rail → Fin (H_rail * d_h_rail) → ℝ) → Fin N_rail → Fin (H_rail * d_h_rail) → ℝ}
    (inp : PreparedMultimodalInput N_rail (H_rail * d_h_rail) V_rail v0Fn)
    (idx_rail : ℕ) (cfgs : List (MultiHeadFullMixerV66Config N_rail H_rail d_h_rail))
    (uv : (Fin (N_rail * (H_rail * d_h_rail)) → BitVec 64) ×
          (Fin (N_rail * (H_rail * d_h_rail)) → BitVec 64))
    (hin_rail : CheckedStackInRange inp idx_rail cfgs uv) :
    let rDense := visibleDenseRetrieval Rset u ω (fun i => τ * vecDot q (k i)) v
    let rTilde := secantLowRankPagedRetrieval (pages \ omitted) opened pageOf B Af ω k v u τ q
    let zTeacher : Fin V → ℝ := fun tok =>
      lmLogits W_head_T b_head_T (fusionHidden W_in_h W_in_r b_in W_out σ hT rDense) tok + copy_T tok
    let zStudent : Fin V → ℝ := fun tok =>
      lmLogits W_head_S b_head_S (fusionHidden W_in_h W_in_r b_in W_out σ hS rTilde) tok + copy_S tok
    let ε_h := transportBudget L_layer b_layer e0 depth
    let ε_r :=
      (2 * M_v * pagedSecantTail (pages \ omitted) opened pageOf τ q +
        τ * Real.sqrt (normSq q) * secantLowRankSpecTail (pages \ omitted) opened pageOf η τ q) /
        secantPagedZ (pages \ omitted) opened pageOf ω k u τ q +
      2 * M_v * omittedSecantMass omitted pageOf τ q /
        (remoteOmitZLb pages opened omitted pageOf u τ q ω k +
          omittedSecantMass omitted pageOf τ q)
    let totalSingleBound : Fin V → ℝ := fun b =>
      let wRowS : Fin dH → ℝ := fun i => W_head_S b i
      let uRow : Fin dF → ℝ := W_out.transpose.mulVec wRowS
      Real.sqrt (normSq wRowS) * ε_h +
      min ((∑ j : Fin dF, |uRow j| * L j * Real.sqrt (normSq (fun c => W_in_h j c))) * ε_h)
          (Real.sqrt (normSq (fun j => uRow j * L j)) * opNormRect W_in_h * ε_h) +
      min ((∑ j : Fin dF, |uRow j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r)
          (Real.sqrt (normSq (fun j => uRow j * L j)) * opNormRect W_in_r * ε_r) +
      Real.sqrt (normSq (fun i => W_head_T b i - W_head_S b i)) * R_out +
      |b_head_T b - b_head_S b| + |copy_T b - copy_S b|
    let hne : (Finset.univ : Finset (Fin V)).Nonempty := ⟨⟨0, hV⟩, Finset.mem_univ _⟩
    let ε_logit : ℝ := Finset.univ.sup' hne totalSingleBound
    let D : ℝ :=
      Finset.univ.sup' hne (fun tok => zStudent tok - zTeacher tok) -
      Finset.univ.inf' hne (fun tok => zStudent tok - zTeacher tok)
    let γ_T : Fin dFF_in → ℝ :=
      fun i => (boxSoftSignTraj B_norm β_ff η_ff f_ff nesterov (γ₀ i) (m₀ i) (fun t => g_ff t i) T_ff).1
    let y_ff := rmsNormGain ε_ff γ_T x_ff
    let h_ff := swigluHidden W_g W_u y_ff
    let z_ff := swigluOut W_g W_u W_d y_ff
    Real.sqrt (normSq (vecSub hT hS)) ≤ ε_h ∧
    Real.sqrt (normSq (vecSub rDense rTilde)) ≤ ε_r ∧
    (∀ b : Fin V, |zStudent b - zTeacher b| ≤ totalSingleBound b) ∧
    (∀ b : Fin V, |zStudent b - zTeacher b| ≤ ε_logit) ∧
    (∀ b : Fin V, b ≠ vStar → zTeacher b < zTeacher vStar) ∧
    (∀ y : Fin V, |crossEntropy zStudent y - crossEntropy zTeacher y| ≤ 2 * ε_logit) ∧
    (∑ b : Fin V, |softmaxVec zStudent b - softmaxVec zTeacher b|) ≤
      2 * Real.tanh (ε_logit / 2) ∧
    (D ≤ 2 * ε_logit ∧
      (∀ y : Fin V, |crossEntropy zStudent y - crossEntropy zTeacher y| ≤ D) ∧
      (∑ b : Fin V, |softmaxVec zStudent b - softmaxVec zTeacher b|) ≤ 2 * Real.tanh (D / 4) ∧
      klSoftmax zTeacher zStudent ≤ D ^ 2 / 8 ∧
      klSoftmax zStudent zTeacher ≤ D ^ 2 / 8) ∧
    opNormRect ((W1 + Δ1) * (W2 + Δ2) * (W3 + Δ3) - W1 * W2 * W3) ≤
      (s1 + δ1) * (s2 + δ2) * (s3 + δ3) - s1 * s2 * s3 ∧
    ((∀ k_ff : Fin dFF_h, |h_ff k_ff| < 65504) ∧
      ∀ r_ff : Fin dFF_in,
        |z_ff r_ff| < (2 : ℝ) ^ (30 : ℕ) ∧
        |z_ff r_ff * (2 : ℝ) ^ (30 : ℕ)| < (2 : ℝ) ^ (62 : ℕ) ∧
        (checkedRoundQ30 (z_ff r_ff)).toInt = roundNearestEven (z_ff r_ff * (2 : ℝ) ^ (30 : ℕ)) ∧
        |((checkedRoundQ30 (z_ff r_ff)).toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ) - z_ff r_ff| ≤
          1 / (2 * (2 : ℝ) ^ (30 : ℕ))) ∧
    CheckedStackAllExact inp idx_rail cfgs uv := by
  intro rDense rTilde zTeacher zStudent ε_h ε_r totalSingleBound hne ε_logit D γ_T y_ff h_ff z_ff
  -- 1. Unroll layerwise hidden transport error
  have hh_unroll : Real.sqrt (normSq (vecSub hT hS)) ≤ ε_h :=
    hh_err.trans (transportBudget_unroll_and_ATG_drift.1 e_traj L_layer b_layer e0 hL_layer he0 hstep depth)
  -- 2. Mixed secant + remote-omission retrieval error
  have hmix := paged_mixed_secant_remote_cert q hpart hopen_sub homit_sub hu hτ hMv hv hspec
  have hsym : Real.sqrt (normSq (vecSub rDense rTilde)) =
      Real.sqrt (normSq (vecSub rTilde rDense)) := by
    congr 1; unfold normSq vecSub
    exact Finset.sum_congr rfl (fun j _ => by ring)
  have hr_err : Real.sqrt (normSq (vecSub rDense rTilde)) ≤ ε_r := by
    rw [hsym]; exact hmix.2.2.2.2
  -- 3. Joint fusion pullback on `(hT, rDense)` vs `(hS, rTilde)` under student head `W_head_S`
  have hfull := pulledBack_fusion_full_logit_cert W_in_h W_in_r b_in W_out W_head_S b_head_S σ
    hT hS rDense rTilde ε_h ε_r L hL_nn hh_unroll hr_err hσ
  set hOutT := fusionHidden W_in_h W_in_r b_in W_out σ hT rDense
  set zMidS := lmLogits W_head_S b_head_S hOutT
  set zBaseS := lmLogits W_head_S b_head_S (fusionHidden W_in_h W_in_r b_in W_out σ hS rTilde)
  -- 4. Derive per-token bound `|zStudent b - zTeacher b| ≤ totalSingleBound b`
  have hsingle : ∀ b : Fin V, |zStudent b - zTeacher b| ≤ totalSingleBound b := by
    intro b
    have h1 := hfull.1 b
    have hhead_copy :
        |zTeacher b - (zMidS b + copy_S b)| ≤
          Real.sqrt (normSq (fun i => W_head_T b i - W_head_S b i)) * R_out +
          |b_head_T b - b_head_S b| + |copy_T b - copy_S b| := by
      have hdiff : zTeacher b - (zMidS b + copy_S b) =
          vecDot (fun i => W_head_T b i - W_head_S b i) hOutT +
          (b_head_T b - b_head_S b) + (copy_T b - copy_S b) := by
        dsimp only [zTeacher, zMidS, hOutT, lmLogits, vecDot, Matrix.mulVec, dotProduct]
        have hsum_sub :
            (∑ i : Fin dH, W_head_T b i * fusionHidden W_in_h W_in_r b_in W_out σ hT rDense i) -
            (∑ i : Fin dH, W_head_S b i * fusionHidden W_in_h W_in_r b_in W_out σ hT rDense i) =
            ∑ i : Fin dH, (W_head_T b i - W_head_S b i) *
              fusionHidden W_in_h W_in_r b_in W_out σ hT rDense i := by
          rw [← Finset.sum_sub_distrib]
          exact Finset.sum_congr rfl (fun i _ => by ring)
        linarith
      rw [hdiff]
      have hcs : |vecDot (fun i => W_head_T b i - W_head_S b i) hOutT| ≤
          Real.sqrt (normSq (fun i => W_head_T b i - W_head_S b i)) * R_out :=
        (abs_vecDot_le_sqrt_normSq _ _).trans
          (mul_le_mul_of_nonneg_left hRout (Real.sqrt_nonneg _))
      have ht1 := abs_add_le
        (vecDot (fun i => W_head_T b i - W_head_S b i) hOutT + (b_head_T b - b_head_S b))
        (copy_T b - copy_S b)
      have ht2 := abs_add_le
        (vecDot (fun i => W_head_T b i - W_head_S b i) hOutT) (b_head_T b - b_head_S b)
      linarith
    have hsplit : zTeacher b - zStudent b =
        (zMidS b - zBaseS b) + (zTeacher b - (zMidS b + copy_S b)) := by
      dsimp only [zStudent, zBaseS]; ring
    rw [abs_sub_comm, hsplit]
    have htri := abs_add_le (zMidS b - zBaseS b) (zTeacher b - (zMidS b + copy_S b))
    dsimp only [totalSingleBound]
    linarith
  have hlinf : ∀ b : Fin V, |zStudent b - zTeacher b| ≤ ε_logit := fun b =>
    (hsingle b).trans (Finset.le_sup' totalSingleBound (Finset.mem_univ b))
  have hε_logit_nn : 0 ≤ ε_logit := (abs_nonneg _).trans (hlinf ⟨0, hV⟩)
  -- 5. Strict Top-1 preservation via pairwise bound
  have htop1 : ∀ b : Fin V, b ≠ vStar → zTeacher b < zTeacher vStar := by
    refine output_logit_top1_preserved zTeacher zStudent vStar (fun b =>
      let wDiffS : Fin dH → ℝ := fun i => W_head_S vStar i - W_head_S b i
      let uPair : Fin dF → ℝ := W_out.transpose.mulVec wDiffS
      let headDiffPair : Fin dH → ℝ :=
        fun i => (W_head_T vStar i - W_head_T b i) - (W_head_S vStar i - W_head_S b i)
      Real.sqrt (normSq wDiffS) * ε_h +
      min ((∑ j : Fin dF, |uPair j| * L j * Real.sqrt (normSq (fun c => W_in_h j c))) * ε_h)
          (Real.sqrt (normSq (fun j => uPair j * L j)) * opNormRect W_in_h * ε_h) +
      min ((∑ j : Fin dF, |uPair j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r)
          (Real.sqrt (normSq (fun j => uPair j * L j)) * opNormRect W_in_r * ε_r) +
      Real.sqrt (normSq headDiffPair) * R_out +
      |(b_head_T vStar - b_head_T b) - (b_head_S vStar - b_head_S b)| +
      |(copy_T vStar - copy_T b) - (copy_S vStar - copy_S b)|) ?_ hmargin
    intro b _
    have hp1 := hfull.2 vStar b
    let headDiffPair : Fin dH → ℝ :=
      fun i => (W_head_T vStar i - W_head_T b i) - (W_head_S vStar i - W_head_S b i)
    have hp2 :
        |(zTeacher vStar - zTeacher b) - ((zMidS vStar + copy_S vStar) - (zMidS b + copy_S b))| ≤
          Real.sqrt (normSq headDiffPair) * R_out +
          |(b_head_T vStar - b_head_T b) - (b_head_S vStar - b_head_S b)| +
          |(copy_T vStar - copy_T b) - (copy_S vStar - copy_S b)| := by
      have hdiff :
          (zTeacher vStar - zTeacher b) - ((zMidS vStar + copy_S vStar) - (zMidS b + copy_S b)) =
            vecDot headDiffPair hOutT +
            ((b_head_T vStar - b_head_T b) - (b_head_S vStar - b_head_S b)) +
            ((copy_T vStar - copy_T b) - (copy_S vStar - copy_S b)) := by
        dsimp only [zTeacher, zMidS, hOutT, headDiffPair, lmLogits, vecDot, Matrix.mulVec, dotProduct]
        have hsum :
            ((∑ i : Fin dH, W_head_T vStar i * fusionHidden W_in_h W_in_r b_in W_out σ hT rDense i) -
             (∑ i : Fin dH, W_head_T b i * fusionHidden W_in_h W_in_r b_in W_out σ hT rDense i)) -
            ((∑ i : Fin dH, W_head_S vStar i * fusionHidden W_in_h W_in_r b_in W_out σ hT rDense i) -
             (∑ i : Fin dH, W_head_S b i * fusionHidden W_in_h W_in_r b_in W_out σ hT rDense i)) =
            ∑ i : Fin dH, ((W_head_T vStar i - W_head_T b i) - (W_head_S vStar i - W_head_S b i)) *
              fusionHidden W_in_h W_in_r b_in W_out σ hT rDense i := by
          simp only [← Finset.sum_sub_distrib]
          exact Finset.sum_congr rfl (fun i _ => by ring)
        linarith
      rw [hdiff]
      have hcs : |vecDot headDiffPair hOutT| ≤ Real.sqrt (normSq headDiffPair) * R_out :=
        (abs_vecDot_le_sqrt_normSq _ _).trans
          (mul_le_mul_of_nonneg_left hRout (Real.sqrt_nonneg _))
      have ht1 := abs_add_le
        (vecDot headDiffPair hOutT + ((b_head_T vStar - b_head_T b) - (b_head_S vStar - b_head_S b)))
        ((copy_T vStar - copy_T b) - (copy_S vStar - copy_S b))
      have ht2 := abs_add_le
        (vecDot headDiffPair hOutT) ((b_head_T vStar - b_head_T b) - (b_head_S vStar - b_head_S b))
      linarith
    have hsplit :
        (zTeacher vStar - zTeacher b) - (zStudent vStar - zStudent b) =
          ((zMidS vStar - zMidS b) - (zBaseS vStar - zBaseS b)) +
          ((zTeacher vStar - zTeacher b) - ((zMidS vStar + copy_S vStar) - (zMidS b + copy_S b))) := by
      dsimp only [zStudent, zBaseS]; ring
    rw [hsplit]
    have htri := abs_add_le
      ((zMidS vStar - zMidS b) - (zBaseS vStar - zBaseS b))
      ((zTeacher vStar - zTeacher b) - ((zMidS vStar + copy_S vStar) - (zMidS b + copy_S b)))
    linarith
  -- 6. Uniform CE + softmax TV and oscillation CE/TV/KL certificates
  have hce_tv := output_logit_ce_and_softmax_tv_cert hV zTeacher zStudent hε_logit_nn hlinf
  have hosc := logit_oscillation_ce_tv_kl_cert hV zTeacher zStudent
  -- 7. O6 Clos-3 three-leg healing drift
  have ho6 := (transportBudget_unroll_and_ATG_drift.2.2.1 W1 W2 W3 Δ1 Δ2 Δ3 hs1 hs2 hs3 hδ1 hδ2 hδ3).1
  -- 8. Part V.4 exact-real FFN FP16 + Q30 safety
  have hffn := box_rmsNorm_swiglu_fp16_q30_safe hd_ff hε_ff hB_ff (β := β_ff) (η := η_ff)
    (f := f_ff) nesterov γ₀ m₀ g_ff hγ₀ W_g W_u W_d T_ff x_ff
  -- 9. Exact integer reversible rail safety
  have hrail := (checkedStack_no_wraparound inp idx_rail cfgs uv hin_rail).2.1
  exact ⟨hh_unroll, hr_err, hsingle, hlinf, htop1, hce_tv.2.1, hce_tv.2.2.1,
    ⟨hosc.2.1 hlinf, hosc.2.2.1, hosc.2.2.2.1, hosc.2.2.2.2.2.1, hosc.2.2.2.2.2.2⟩,
    ho6, ⟨hffn.2.2.2.1 hfp16_cap, hffn.2.2.2.2 hq30_cap⟩, hrail⟩

end MasterCompositionalCertificates

end
end V70
end Chord
