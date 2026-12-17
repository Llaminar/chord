-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.ATGVisionAndUnifiedOptV67

/-!
# Chord v6.7 Part VI — Sub-Quadratic Geometric Causal Semantic Training, ATG Multi-Hop Query-Ball Propagation, & Pulled-Back Output-Logit / Top-1 Preservation Certificates

This module formalizes Part VI of the Chord v6.7 mathematical specification in exact real
arithmetic (`trustLevel = 0`, zero unproved placeholders, standard axioms
`⊆ {propext, Classical.choice, Quot.sound}`). Finite-precision outward-rounding enclosures
and hardware-level guards in `benchmarks/v6_7_colab/semantic_paged_train_v67.py` and
`benchmarks/v6_7_colab/multihop_and_logit_certs_v67.py` are separate numerical layers built
on top of these exact-real contracts.

## §VI.1 Geometric Causal Prefix-Simplex / Cross-Polytope Partitioning & Sub-Quadratic Complexity
- **Spherical Cone, RMS Dispersion, & Triple-Min Radius Bounds (`spherical_cone_anchor_radius_bound`,
  `spherical_cone_rms_dispersion`, `spherical_cone_rms_le_sin`,
  `spherical_cone_pointwise_centroid_iff`, `spherical_cylinder_radius_bound`,
  `spherical_triple_min_radius_bound`, `spherical_cone_radius_bound`)**:
  For unit keys `‖k_i‖₂ = 1` assigned to a unit anchor `‖c‖₂ = 1` with `⟨k_i, c⟩ ≥ cos_min`:
  1. Exact anchor-ball Euclidean radius `‖k_i - c‖₂ ≤ √(2 (1 - cos_min))`.
  2. For nonnegative weights `ω_j ≥ 0` with positive total weight `W = ∑_{j ∈ S} ω_j > 0`
     and weighted centroid `W • k̄ = ∑_{j ∈ S} ω_j • k_j`: exact spherical RMS dispersion
     `(∑_{j ∈ S} ω_j ‖k_j - k̄‖₂²) / W = 1 - ‖k̄‖₂²`; when additionally `0 ≤ cos_min`,
     `cos_min² ≤ ‖k̄‖₂²` and `√(1 - ‖k̄‖₂²) ≤ √(1 - cos_min²)` (`spherical_cone_rms_le_sin`).
  3. Exact pointwise cap equivalence `‖k_i - k̄‖₂² ≤ 1 - ‖k̄‖₂² ↔ ‖k̄‖₂² ≤ ⟨k_i, k̄⟩`,
     accompanied by an explicit 2D counterexample (`spherical_cone_pointwise_counterexample`).
  4. Exact unconditional pointwise Cylinder-Pythagoras bound
     `‖k_i - k̄‖₂ ≤ √(Δ_a² + Δ_p²) = R_cyl` AND the combined three-way minimum radius theorem
     `‖k_i - k̄‖₂ ≤ min (min r_tri r_box) r_cyl` (`spherical_triple_min_radius_bound`),
     formalizing the exact-real geometry underlying `build_causal_geometric_prefix_diff` in
     `semantic_paged_train_v67.py` (separate from its FP64 rounding factors).
  5. Explicit **temporal-cancellation vs. cross-polytope cone witness**
     (`temporal_cancellation_vs_cone_witness`) contrasting temporal merging of opposite
     unit keys (`k̄ = 0`, `‖k_i - k̄‖₂ = 1`) against opposite cross-polytope anchors (`R = 0`).
- **Exact Causal Prefix-Scan Conservation & Conditional Non-Leakage
  (`causal_prefix_cone_causal_safe`, `causal_prefix_cone_recurrence`,
  `causal_prefix_cone_doc_reset`, `causal_prefix_cone_partition_conservation`)**:
  Formalizes strict positional (`j < t`) same-document (`doc j = doc t`) causal prefix
  accumulation for cone summaries `(W, KSum, VSum)`. Proves exact mathematical equality
  under arbitrary perturbations outside the strictly past same-document set whenever the
  past same-document membership predicate (`∀ j < t, doc₁ j = doc₁ t ↔ doc₂ j = doc₂ t`)
  and past same-document token data are preserved; stepwise same-document recurrence;
  document-boundary reset under contiguous documents; and exact conservation across cones.
- **Sub-Quadratic Semantic Training Complexity & Exact MAC Reconciliation
  (`ceilLog2_spec`, `paged1Level_sqrt_complexity`, `treeVisitedPerQuery_le_log`,
  `subquad_semantic_train_complexity`, `subquad_queryWork_concrete_witnesses`,
  `subquad_semantic_train_macs_witnesses`)**:
  Formalizes total-sequence abstract query work (`N × per-query work`) with normalized
  positive parameter domains, asymptotic `O(N^{3/2})` (1-level `M = ⌊√N⌋`, fixed `K`)
  and `O(N log N)` (`B`-ary tree summary traversal via exact integer `ceilLog2`, fixed
  `B, K_beam`; total retrieval work additionally includes exact leaf opening) upper bounds,
  finite-`N` strict crossovers, and exact-integer reconciliation against the
  `idealized_asymptotic_macs` (`retrieval_macs`) formulas of `estimate_subquad_semantic_macs`
  (`n_fine = 0`, `use_first_order = False`, bounded document boundaries) in
  `semantic_paged_train_v67.py` at `N = 4096, 32768, 131072`.

## §VI.2 Iterative Multi-Hop Semantic Reasoning — Expressivity Separation & Direct Query-Ball Propagation
- **2-Hop Expressivity Separation Witness (`twoHop_shared_observation_minimax`,
  `twoHop_singleHop_lower_bound`, `twoHop_iterative_quantitative_rate`,
  `twoHop_iterative_arbitrary_precision`, `twoHop_beats_singleHop_witness`)**:
  Concrete 4-record associative memory in `ℝ⁴` using actual `visibleDenseRetrieval`:
  1. Any predictor receiving identical observations on Episodes A and B incurs minimax
     (worst-episode) error `≥ 1 / √2` (`twoHop_shared_observation_minimax`).
  2. For the fixed initial query `q₀ = e₀`, shared keys, uniform weights `ω = 1`, and ANY
     `τ : ℝ`, `u > 0`, raw single-hop `visibleDenseRetrieval` ties target coordinates 2 and 3
     and incurs error `≥ 1 / √2` on BOTH Episode A and Episode B simultaneously.
  3. 2-hop iterative `visibleDenseRetrieval` (`q^{(2)} = y^{(1)}`, `u = 1`) achieves
     explicit quantitative error `≤ 10 / τ` for every `τ ≥ 3` (hence `< ε` for any `ε > 0`)
     simultaneously on BOTH Episode A and Episode B.
- **Direct Query-Ball-to-Score-Radius Multi-Hop Certificate (`queryBall_retrieval_cert`)**:
  For exact-real zero-order `cosh` centroid proxies (`certify_query_ball_retrieval_head`
  in `multihop_and_logit_certs_v67.py`): given `‖q - q̃‖₂ ≤ ρ_q`, `‖k_j‖₂ ≤ R_K`,
  `‖v_j‖₂ ≤ M_v`, evaluates the proxy at `q̃` with inflated uncertainty radius
  `Δ_c^{ball} = τ (‖q̃‖₂ R_c + ρ_q R_K)` and shifted denominator lower bound `Z_lb^{ball}`,
  proving `‖ŷ(q̃) - y_dense(q)‖₂ ≤ min (2 M_v) (2 M_v E_tail^{ball} / Z_lb^{ball})` with
  ZERO global `L_y = 2 τ M_v R_K` factor.
- **Inductive `H`-Hop Composition (`multiHop_queryBall_composition`,
  `multiHop_queryBall_anchored_rho_eq`, `multiHop_queryBall_fullOpen_exact`)**:
  Inductively propagates `2 M_v`-capped per-hop error `ε_s` and query-ball radius `ρ_s`
  under a Lipschitz refinement contract (`L_q s, L_φ s ≥ 0`, specializing to anchored
  `ρ_{s+1} = L_φ s · ε_s` at `L_q = 0`), and proves exact trajectory recovery under full
  opening at every hop on valid partitions without Lipschitz or norm-bound assumptions
  (together with vanishing certified radii `ρ_s = ε_s = 0` when `0 ≤ M_v`;
  `multiHop_queryBall_fullOpen_exact`).

## §VI.3 End-to-End Output-Logit, Cross-Entropy, Softmax TV & Pulled-Back Top-1 Preservation
- **Spectral Transpose Invariance (`opNormRect_transpose`)**:
  `opNormRect A.transpose = opNormRect A`.
- **Pulled-Back Paired Row-Norm + Local Activation Interval Certificate
  (`pulledBack_fusion_logit_pair_cert`, `pulledBack_strictly_beats_naive_witness`)**:
  For exact-real residual fusion `h_fused(r) = h + W_out · σ(W_in_h h + W_in_r r + b_in)`
  and LM-head rows `W_head` with `u = W_outᵀ (w_a - w_b)` (`OutputLogitCertifier` in
  `multihop_and_logit_certs_v67.py`), proves the pre-activation interval bound, exact
  pullback identity, local `ℓ₁`-interval bound `B₁`, pulled-back `ℓ₂` bound `B₂`,
  domination `min B₁ B₂ ≤ B₂ ≤ B_naive`, and two concrete `2×2` witnesses establishing
  `0 < B₁ < B₂ < B_naive` (Witness 1) and `B₂ < B₁` (Witness 2).
- **Exact Top-1 Argmax Preservation (`output_logit_top1_preserved`,
  `output_logit_top1_preserved_linf`)**:
  Exact pairwise margin preservation and `ℓ_∞` corollary certifying an identical unique
  strict argmax to the unapproximated exact-real dense logits.
- **Exact LogSumExp, Cross-Entropy & Sharp `2 tanh(ε / 2)` Softmax `ℓ₁`/TV Certificates
  (`output_logit_ce_and_softmax_tv_cert`, `softmax_l1_tanh_sharp_witness`)**:
  Under `∀ v, |z̃ v - z v| ≤ ε_logit` (`0 ≤ ε_logit`, `0 < V`), proves:
  - `|logSumExp z̃ - logSumExp z| ≤ ε_logit`,
  - `|CE(z̃, y) - CE(z, y)| ≤ 2 ε_logit`,
  - **Sharp** uniform softmax `ℓ₁` bound `∑_v |softmax(z̃)_v - softmax(z)_v| ≤ 2 * Real.tanh (ε_logit / 2)`
    (equivalently `TV ≤ Real.tanh (ε_logit / 2)`), together with an explicit `V = 2`
    exact-equality attainability witness for every `ε_logit ≥ 0` (`softmax_l1_tanh_sharp_witness`),
  - plus the weaker exponential/simplex corollaries `≤ exp (2 ε_logit) - 1`,
    `≤ 2 (exp (2 ε_logit) - 1)`, and `≤ 2`.

## §VI.4 Secant-Enhanced Exponential Page Moments, Certified Remote-Tail Omission, & Base-2 Softmax
- **Secant-Enhanced Exponential Page Moments (`secantSlope`, `secantChord`,
  `pageSecantZ`, `pageSecantApprox`, `pageSecantLowRankApprox`, `page_secantApprox_cert`,
  `secant_factor_lt_one_and_cosh_sub_one`, `paged_secantLowRank_retrieval_cert`,
  `paged_tangentLowRank_secant_cert`)**:
  Formalizes the affine secant chord `U_c(s)` over `[pageScoreLo, pageScoreHi]` (and its
  symmetric ball specialization `e^{m_c} (cosh Δ_c + (sinh Δ_c / Δ_c) (s - m_c))` on
  `[m_c - Δ_c, m_c + Δ_c]`) using Part IV's existing covariance moments `(B_c, Af_c)` with
  zero additional stored covariance moments. The symmetric ball-only specialization uses
  only Part IV's box-free tuple `(W_c, kBar_c, V_c, R_c, B_c, Af_c)` (zero extra stored
  scalars), whereas the tighter box+ball interval secant `[pageScoreLo, pageScoreHi]`
  additionally reads `SemanticPage`'s coordinatewise box corners `(kLo_c, kHi_c)` (zero
  incremental storage when `SemanticPage` boxes are already retained, or `+2 d_K`
  scalars/page over Part IV's box-free baseline). Proves `e^s ≤ U_c(s)`, exact computable
  mass bracket `W_c e^{m_c} ≤ Z_c ≤ W_c U_c(m_c)`, `E_sec ≤ E_cosh`, normalized low-rank
  secant retrieval certificate `(2 M_v E_sec + τ ‖q‖₂ E_{η,sec}) / Z_U` with
  `0 ≤ E_sec / Z_U ≤ 1 - sech Δ_max < 1` for all `Δ_max ≥ 0` (and
  `1 - sech Δ < min 1 (cosh Δ - 1)` for all `Δ > 0`), and the zero-output-change
  tightening of Part IV's `lowRankPagedRetrieval` replacing `E_cosh` with `E_sec`.
- **Certified Remote-Tail Omission (`paged_remoteTail_omission_cert`,
  `paged_remoteTail_omission_openedOnly_cert`)**:
  Proves that dropping any unopened remote subset `omitted ⊆ pages \ opened` requires zero
  value, centroid, box, or covariance evaluation on `omitted` during retrieval evaluation
  (`remoteOmitPagedZ`, `remoteOmitPagedRetrieval`, `remoteOmitZLb`, `remoteKeptTail`),
  while certification (`E_omit = ∑_{c ∈ omitted} W_c e^{h_c}` and opened-only
  `U_sec = ∑_{c ∉ O} W_c U_c(m_c)`) reads omitted-page weights and key-envelope geometry
  `(W_c, kBar_c, R_c, kLo_c, kHi_c)` via `pageScoreHi`/`pageScoreLo` with zero omitted
  `vSum` or covariance evaluation (under the global value-norm bound `M_v`), adding at most
  `2 M_v E_omit / Z_lb` error and proving the sharper opened-only bound
  `2 M_v U_sec / (Z_O + U_sec) ≤ 2 M_v U / (Z_O + U) ≤ 2 M_v` (strictly `< 2 M_v` whenever
  `0 < M_v` and `0 < Z_O`).
- **Exact Base-2 Softmax Identity (`exp2_rpow_eq_exp`, `exp2_softmax_exact`)**:
  Proves `(2 : ℝ) ^ (z / Real.log 2) = Real.exp z`, exact invariance of `softmaxVec`,
  `visibleDenseRetrieval`, and base-2 shifted Flash normalization `lse2 = log Z / log 2`
  in exact real arithmetic (separate from GPU `exp2f`/`MUFU.EX2` ULP rounding).
-/

namespace Chord

namespace V67

open scoped BigOperators

/-!
## §VI.1 Geometric Causal Prefix-Simplex / Cross-Polytope Partitioning & Sub-Quadratic Complexity
-/
section GeometricCausalPrefixAndComplexity

/-- Axial projection `⟨x, c⟩` onto anchor direction `c`. -/
def axialProj {d : ℕ} (c x : Fin d → ℝ) : ℝ :=
  vecDot x c

/-- Orthogonal residual `x - ⟨x, c⟩ c` relative to unit anchor `c`. -/
def perpProj {d : ℕ} (c x : Fin d → ℝ) : Fin d → ℝ :=
  fun r => x r - vecDot x c * c r

/-- Exact expansion `‖x - y‖₂² = ‖x‖₂² - 2 ⟨x, y⟩ + ‖y‖₂²`. -/
theorem normSq_vecSub_expand {d : ℕ} (x y : Fin d → ℝ) :
    normSq (vecSub x y) = normSq x - 2 * vecDot x y + normSq y := by
  unfold normSq vecSub vecDot
  have h1 : ∀ r : Fin d, (x r - y r) ^ 2 = x r ^ 2 - 2 * (x r * y r) + y r ^ 2 := fun r => by ring
  simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]

/-- Symmetry of squared Euclidean distance `‖x - y‖₂² = ‖y - x‖₂²`. -/
theorem normSq_vecSub_comm {d : ℕ} (x y : Fin d → ℝ) :
    normSq (vecSub x y) = normSq (vecSub y x) := by
  unfold normSq vecSub
  exact Finset.sum_congr rfl (fun r _ => by ring)

/-- Symmetry of `vecDot`. -/
theorem vecDot_comm {d : ℕ} (x y : Fin d → ℝ) : vecDot x y = vecDot y x := by
  unfold vecDot
  exact Finset.sum_congr rfl (fun r _ => mul_comm _ _)

/-- Exact spherical anchor-ball identity for unit vectors: `‖k - c‖₂² = 2 (1 - ⟨k, c⟩)`. -/
theorem unit_vecSub_normSq_eq {d : ℕ} {k c : Fin d → ℝ}
    (hk : normSq k = 1) (hc : normSq c = 1) :
    normSq (vecSub k c) = 2 * (1 - vecDot k c) := by
  rw [normSq_vecSub_expand, hk, hc]
  ring

/-- **Spherical Cone Anchor-Ball Radius Bound (`§VI.1`):**
For unit key `‖k‖₂ = 1` and unit anchor `‖c‖₂ = 1` with cosine alignment `cos_min ≤ ⟨k, c⟩`,
the Euclidean distance to the anchor satisfies `‖k - c‖₂² ≤ 2 (1 - cos_min)` and
`‖k - c‖₂ ≤ √(2 (1 - cos_min))`. -/
theorem spherical_cone_anchor_radius_bound {d : ℕ} {k c : Fin d → ℝ} {cos_min : ℝ}
    (hk : normSq k = 1) (hc : normSq c = 1) (hcos : cos_min ≤ vecDot k c) :
    normSq (vecSub k c) ≤ 2 * (1 - cos_min) ∧
      Real.sqrt (normSq (vecSub k c)) ≤ Real.sqrt (2 * (1 - cos_min)) := by
  have hsq : normSq (vecSub k c) ≤ 2 * (1 - cos_min) := by
    rw [unit_vecSub_normSq_eq hk hc]
    linarith
  exact ⟨hsq, Real.sqrt_le_sqrt hsq⟩

/-- **Exact Spherical Centroid RMS Dispersion Identity (`§VI.1`):**
For any finite set `S` of unit keys (`‖k_j‖₂ = 1`) with nonnegative weights `ω_j`, positive
total weight `W = ∑_{j ∈ S} ω_j > 0`, and weighted centroid `W • k̄ = ∑_{j ∈ S} ω_j • k_j`:
1. The weighted mean squared radius around `k̄` equals `1 - ‖k̄‖₂²` identically.
2. `‖k̄‖₂² ≤ 1` (hence `0 ≤ 1 - ‖k̄‖₂²`).
(The cone alignment bound `cos_min² ≤ ‖k̄‖₂²` under `0 ≤ cos_min` is proved separately in
`spherical_cone_rms_le_sin`.) -/
theorem spherical_cone_rms_dispersion {ι : Type*} {d : ℕ} (S : Finset ι)
    {ω : ι → ℝ} {W : ℝ} {k : ι → Fin d → ℝ} {kBar : Fin d → ℝ}
    (hω : ∀ j ∈ S, 0 ≤ ω j)
    (hW_eq : W = ∑ j ∈ S, ω j)
    (hW_pos : 0 < W)
    (hk_unit : ∀ j ∈ S, normSq (k j) = 1)
    (hkBar : ∀ r : Fin d, W * kBar r = ∑ j ∈ S, ω j * k j r) :
    (∑ j ∈ S, ω j * normSq (vecSub (k j) kBar)) / W = 1 - normSq kBar ∧
      normSq kBar ≤ 1 := by
  have hdot_sum : ∑ j ∈ S, ω j * vecDot (k j) kBar = W * normSq kBar := by
    unfold vecDot normSq
    calc ∑ j ∈ S, ω j * ∑ r : Fin d, k j r * kBar r
        = ∑ j ∈ S, ∑ r : Fin d, (ω j * k j r) * kBar r := by
          refine Finset.sum_congr rfl (fun j _ => ?_)
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl (fun r _ => by ring)
      _ = ∑ r : Fin d, (∑ j ∈ S, ω j * k j r) * kBar r := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl (fun r _ => by rw [Finset.sum_mul])
      _ = ∑ r : Fin d, (W * kBar r) * kBar r := by
          refine Finset.sum_congr rfl (fun r _ => by rw [hkBar r])
      _ = W * ∑ r : Fin d, kBar r ^ 2 := by
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl (fun r _ => by ring)
  have hsum_eq : ∑ j ∈ S, ω j * normSq (vecSub (k j) kBar) = W * (1 - normSq kBar) := by
    have hpt : ∀ j ∈ S,
        ω j * normSq (vecSub (k j) kBar) =
          ω j - 2 * (ω j * vecDot (k j) kBar) + ω j * normSq kBar := by
      intro j hj
      rw [normSq_vecSub_expand, hk_unit j hj]
      ring
    rw [Finset.sum_congr rfl hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib,
      ← Finset.mul_sum, ← Finset.sum_mul, ← hW_eq, hdot_sum]
    ring
  have hdisp : (∑ j ∈ S, ω j * normSq (vecSub (k j) kBar)) / W = 1 - normSq kBar := by
    rw [hsum_eq, mul_div_cancel_left₀ _ (ne_of_gt hW_pos)]
  have hnn : 0 ≤ (∑ j ∈ S, ω j * normSq (vecSub (k j) kBar)) / W :=
    div_nonneg
      (Finset.sum_nonneg (fun j hj => mul_nonneg (hω j hj) (normSq_nonneg_v66 _)))
      (le_of_lt hW_pos)
  exact ⟨hdisp, by linarith⟩

/-- Cone alignment lower-bounds `‖k̄‖₂² ≥ cos_min²` and upper-bounds `√(1 - ‖k̄‖₂²) ≤ √(1 - cos_min²)`
whenever `0 ≤ cos_min ≤ ⟨k_j, c⟩` for a unit anchor `‖c‖₂ = 1` (combined with
`spherical_cone_rms_dispersion` for unit keys, this bounds the RMS dispersion around `k̄`). -/
theorem spherical_cone_rms_le_sin {ι : Type*} {d : ℕ} (S : Finset ι)
    {ω : ι → ℝ} {W cos_min : ℝ} {k : ι → Fin d → ℝ} {kBar c : Fin d → ℝ}
    (hω : ∀ j ∈ S, 0 ≤ ω j)
    (hW_eq : W = ∑ j ∈ S, ω j)
    (hW_pos : 0 < W)
    (hc : normSq c = 1)
    (hcos_nn : 0 ≤ cos_min)
    (hcos : ∀ j ∈ S, cos_min ≤ vecDot (k j) c)
    (hkBar : ∀ r : Fin d, W * kBar r = ∑ j ∈ S, ω j * k j r) :
    cos_min ^ 2 ≤ normSq kBar ∧
      Real.sqrt (1 - normSq kBar) ≤ Real.sqrt (1 - cos_min ^ 2) := by
  have hdot : W * vecDot kBar c = ∑ j ∈ S, ω j * vecDot (k j) c := by
    unfold vecDot
    calc W * ∑ r : Fin d, kBar r * c r
        = ∑ r : Fin d, (W * kBar r) * c r := by
          rw [Finset.mul_sum]; exact Finset.sum_congr rfl (fun r _ => by ring)
      _ = ∑ r : Fin d, (∑ j ∈ S, ω j * k j r) * c r := by
          refine Finset.sum_congr rfl (fun r _ => by rw [hkBar r])
      _ = ∑ j ∈ S, ω j * ∑ r : Fin d, k j r * c r := by
          simp_rw [Finset.sum_mul]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl (fun j _ => ?_)
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl (fun r _ => by ring)
  have hge : W * cos_min ≤ W * vecDot kBar c := by
    rw [hdot, hW_eq, Finset.sum_mul]
    exact Finset.sum_le_sum (fun j hj => mul_le_mul_of_nonneg_left (hcos j hj) (hω j hj))
  have hcos_bar : cos_min ≤ vecDot kBar c := le_of_mul_le_mul_left hge hW_pos
  have hcs : (vecDot kBar c) ^ 2 ≤ normSq kBar := by
    have h := vecDot_sq_le_normSq_mul kBar c
    rwa [hc, mul_one] at h
  have hsq : cos_min ^ 2 ≤ normSq kBar :=
    (pow_le_pow_left₀ hcos_nn hcos_bar 2).trans hcs
  exact ⟨hsq, Real.sqrt_le_sqrt (by linarith)⟩

/-- **Exact Pointwise Centroid-Cap Equivalence (`§VI.1`):**
For any unit key `‖k‖₂ = 1` and any centroid `k̄`, the pointwise centroid radius inequality
`‖k - k̄‖₂² ≤ 1 - ‖k̄‖₂²` holds if and only if `‖k̄‖₂² ≤ ⟨k, k̄⟩` (i.e., `k` lies in the
spherical cap determined by the hyperplane through `k̄` orthogonal to `k̄`). -/
theorem spherical_cone_pointwise_centroid_iff {d : ℕ} {k kBar : Fin d → ℝ}
    (hk : normSq k = 1) :
    normSq (vecSub k kBar) ≤ 1 - normSq kBar ↔ normSq kBar ≤ vecDot k kBar := by
  rw [normSq_vecSub_expand, hk]
  constructor <;> intro h <;> linarith

/-- Explicit 2D non-vacuity counterexample showing why the pointwise bound
`‖k_i - k̄‖₂² ≤ 1 - ‖k̄‖₂²` can fail without the cap hypothesis `‖k̄‖₂² ≤ ⟨k_i, k̄⟩`:
with 3 equally weighted unit keys `k₀ = k₁ = (1, 0)` and `k₂ = (0, 1)`, the centroid is
`k̄ = (2/3, 1/3)`, so `1 - ‖k̄‖₂² = 4/9 < 8/9 = ‖k₂ - k̄‖₂²`.
This is why `build_causal_geometric_prefix_diff` in `semantic_paged_train_v67.py` uses the
unconditional Cylinder-Pythagoras bound `R_cyl` proved below. -/
theorem spherical_cone_pointwise_counterexample :
    ∃ (k : Fin 3 → Fin 2 → ℝ) (kBar : Fin 2 → ℝ),
      (∀ j : Fin 3, normSq (k j) = 1) ∧
      (∀ r : Fin 2, (3 : ℝ) * kBar r = ∑ j : Fin 3, k j r) ∧
      1 - normSq kBar < normSq (vecSub (k 2) kBar) := by
  let k : Fin 3 → Fin 2 → ℝ := fun j r =>
    match j.val, r.val with
    | 0, 0 => 1
    | 1, 0 => 1
    | 2, 1 => 1
    | _, _ => 0
  let kBar : Fin 2 → ℝ := fun r => if r.val = 0 then (2 : ℝ) / 3 else (1 : ℝ) / 3
  refine ⟨k, kBar, ?_, ?_, ?_⟩
  · intro j
    fin_cases j <;> simp [normSq, Fin.sum_univ_two, k]
  · intro r
    fin_cases r
    · simp [Fin.sum_univ_three, k, kBar]; norm_num
    · simp [Fin.sum_univ_three, k, kBar]
  · simp [normSq, vecSub, Fin.sum_univ_two, k, kBar]
    norm_num

/-- **Exact Cylinder-Pythagoras Decomposition (`§VI.1`):**
For ANY unit anchor `‖c‖₂ = 1` and ANY vectors `k, k̄ ∈ ℝᵈ`,
`‖k - k̄‖₂² = (⟨k, c⟩ - ⟨k̄, c⟩)² + ‖k^⊥ - k̄^⊥‖₂²`. -/
theorem cylinder_pythagoras_identity {d : ℕ} {c : Fin d → ℝ} (hc : normSq c = 1)
    (k kBar : Fin d → ℝ) :
    normSq (vecSub k kBar) =
      (axialProj c k - axialProj c kBar) ^ 2 +
        normSq (vecSub (perpProj c k) (perpProj c kBar)) := by
  set a : ℝ := axialProj c k - axialProj c kBar
  set uPerp : Fin d → ℝ := vecSub (perpProj c k) (perpProj c kBar)
  have hdot_u : vecDot (vecSub k kBar) c = a := by
    unfold a axialProj vecDot vecSub
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl (fun r _ => by ring)
  have hu_eq : ∀ r : Fin d, vecSub k kBar r = uPerp r + a * c r := by
    intro r
    dsimp only [uPerp, a, vecSub, perpProj, axialProj]
    ring
  have horth : vecDot uPerp c = 0 := by
    have h1 : ∀ r : Fin d, uPerp r * c r = vecSub k kBar r * c r - a * (c r) ^ 2 := by
      intro r
      have hr := hu_eq r
      have : uPerp r = vecSub k kBar r - a * c r := by linarith
      rw [this]
      ring
    unfold vecDot
    rw [Finset.sum_congr rfl (fun r _ => h1 r), Finset.sum_sub_distrib, ← Finset.mul_sum]
    have hc1 : ∑ r : Fin d, c r ^ 2 = 1 := hc
    have h2 : ∑ r : Fin d, vecSub k kBar r * c r = a := hdot_u
    rw [h2, hc1]
    ring
  have hexp : normSq (vecSub k kBar) = normSq uPerp + 2 * a * vecDot uPerp c + a ^ 2 * normSq c := by
    unfold normSq vecDot
    have h1 : ∀ r : Fin d,
        (vecSub k kBar r) ^ 2 =
          (uPerp r) ^ 2 + 2 * a * (uPerp r * c r) + a ^ 2 * (c r) ^ 2 := by
      intro r
      rw [hu_eq r]
      ring
    rw [Finset.sum_congr rfl (fun r _ => h1 r), Finset.sum_add_distrib, Finset.sum_add_distrib,
      ← Finset.mul_sum, ← Finset.mul_sum]
  rw [hexp, horth, hc]
  ring

/-- **Unconditional Pointwise Cylinder-Pythagoras Radius Bound (`§VI.1`):**
For ANY unit anchor `‖c‖₂ = 1`, any key `k`, and any centroid `k̄` with
`a_min ≤ ⟨k, c⟩ ≤ a_max` and `‖k^⊥‖₂ ≤ r_perp`, let:
- `Δ_a := max (⟨k̄, c⟩ - a_min) (a_max - ⟨k̄, c⟩)`,
- `Δ_p := r_perp + ‖k̄^⊥‖₂`,
- `R_cyl := √(Δ_a² + Δ_p²)`.
Then in exact real arithmetic `‖k - k̄‖₂ ≤ R_cyl` (underlying `r_cyl` in
`build_causal_geometric_prefix_diff` in `semantic_paged_train_v67.py`). -/
theorem spherical_cylinder_radius_bound {d : ℕ} {c k kBar : Fin d → ℝ}
    {a_min a_max r_perp : ℝ}
    (hc : normSq c = 1)
    (ha_lo : a_min ≤ axialProj c k) (ha_hi : axialProj c k ≤ a_max)
    (hp_le : Real.sqrt (normSq (perpProj c k)) ≤ r_perp) :
    let Δ_a := max (axialProj c kBar - a_min) (a_max - axialProj c kBar)
    let Δ_p := r_perp + Real.sqrt (normSq (perpProj c kBar))
    normSq (vecSub k kBar) ≤ Δ_a ^ 2 + Δ_p ^ 2 ∧
      Real.sqrt (normSq (vecSub k kBar)) ≤ Real.sqrt (Δ_a ^ 2 + Δ_p ^ 2) := by
  intro Δ_a Δ_p
  have habs_a : |axialProj c k - axialProj c kBar| ≤ Δ_a := by
    rw [abs_le]
    constructor
    · have h1 : axialProj c kBar - a_min ≤ Δ_a := le_max_left _ _
      linarith
    · have h2 : a_max - axialProj c kBar ≤ Δ_a := le_max_right _ _
      linarith
  have ha_sq : (axialProj c k - axialProj c kBar) ^ 2 ≤ Δ_a ^ 2 := by
    rw [← sq_abs (axialProj c k - axialProj c kBar)]
    exact pow_le_pow_left₀ (abs_nonneg _) habs_a 2
  have hneg_perp : normSq (fun r => -(perpProj c kBar r)) = normSq (perpProj c kBar) := by
    unfold normSq; exact Finset.sum_congr rfl (fun r _ => by ring)
  have hperp_tri : Real.sqrt (normSq (vecSub (perpProj c k) (perpProj c kBar))) ≤ Δ_p := by
    have hsub : vecSub (perpProj c k) (perpProj c kBar) =
        vecAdd (perpProj c k) (fun r => -(perpProj c kBar r)) := by
      funext r; simp [vecSub, vecAdd, sub_eq_add_neg]
    rw [hsub]
    calc Real.sqrt (normSq (vecAdd (perpProj c k) (fun r => -(perpProj c kBar r))))
        ≤ Real.sqrt (normSq (perpProj c k)) +
            Real.sqrt (normSq (fun r => -(perpProj c kBar r))) := sqrt_normSq_add_le _ _
      _ = Real.sqrt (normSq (perpProj c k)) + Real.sqrt (normSq (perpProj c kBar)) := by
            rw [hneg_perp]
      _ ≤ r_perp + Real.sqrt (normSq (perpProj c kBar)) := add_le_add hp_le le_rfl
  have hp_sq : normSq (vecSub (perpProj c k) (perpProj c kBar)) ≤ Δ_p ^ 2 := by
    have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg _) hperp_tri 2
    rwa [Real.sq_sqrt (normSq_nonneg_v66 _)] at hsq
  have htot : normSq (vecSub k kBar) ≤ Δ_a ^ 2 + Δ_p ^ 2 := by
    rw [cylinder_pythagoras_identity hc k kBar]
    exact add_le_add ha_sq hp_sq
  exact ⟨htot, Real.sqrt_le_sqrt htot⟩

/-- **Combined Three-Way Minimum Radius Bound (`min(r_tri, r_box, r_cyl)`, `§VI.1`):**
For any unit anchor `‖c‖₂ = 1`, key `k`, centroid `k̄`, anchor-ball bound `‖k - c‖₂ ≤ r_anc`,
coordinate box `kLo r ≤ k r ≤ kHi r`, axial interval `a_min ≤ ⟨k, c⟩ ≤ a_max`, and
perpendicular bound `‖k^⊥‖₂ ≤ r_perp`, let:
- `r_tri := r_anc + ‖k̄ - c‖₂` (anchor triangle radius),
- `r_box := ‖fun r => max (k̄ r - kLo r) (kHi r - k̄ r)‖₂` (box-corner radius),
- `r_cyl := √(Δ_a² + Δ_p²)` (Cylinder-Pythagoras radius).
Then in exact real arithmetic `‖k - k̄‖₂ ≤ min (min r_tri r_box) r_cyl` (formalizing the
exact-real geometry behind the triple-min radius in `build_causal_geometric_prefix_diff`
in `semantic_paged_train_v67.py`; FP64 rounding factors in Python are separate). -/
theorem spherical_triple_min_radius_bound {d : ℕ} {c k kBar kLo kHi : Fin d → ℝ}
    {r_anc a_min a_max r_perp : ℝ}
    (hc : normSq c = 1)
    (hanc : Real.sqrt (normSq (vecSub k c)) ≤ r_anc)
    (hbox : ∀ r : Fin d, kLo r ≤ k r ∧ k r ≤ kHi r)
    (ha_lo : a_min ≤ axialProj c k) (ha_hi : axialProj c k ≤ a_max)
    (hp_le : Real.sqrt (normSq (perpProj c k)) ≤ r_perp) :
    let r_tri := r_anc + Real.sqrt (normSq (vecSub kBar c))
    let r_box := Real.sqrt (normSq (fun r => max (kBar r - kLo r) (kHi r - kBar r)))
    let Δ_a := max (axialProj c kBar - a_min) (a_max - axialProj c kBar)
    let Δ_p := r_perp + Real.sqrt (normSq (perpProj c kBar))
    let r_cyl := Real.sqrt (Δ_a ^ 2 + Δ_p ^ 2)
    Real.sqrt (normSq (vecSub k kBar)) ≤ min (min r_tri r_box) r_cyl := by
  intro r_tri r_box Δ_a Δ_p r_cyl
  have htri : Real.sqrt (normSq (vecSub k kBar)) ≤ r_tri := by
    calc Real.sqrt (normSq (vecSub k kBar))
        ≤ Real.sqrt (normSq (vecSub k c)) + Real.sqrt (normSq (vecSub c kBar)) :=
          sqrt_normSq_sub_triangle k c kBar
      _ = Real.sqrt (normSq (vecSub k c)) + Real.sqrt (normSq (vecSub kBar c)) := by
          rw [normSq_vecSub_comm c kBar]
      _ ≤ r_anc + Real.sqrt (normSq (vecSub kBar c)) := add_le_add hanc le_rfl
  have hbox_le : Real.sqrt (normSq (vecSub k kBar)) ≤ r_box := by
    apply Real.sqrt_le_sqrt
    unfold normSq vecSub
    refine Finset.sum_le_sum (fun r _ => ?_)
    have hr := hbox r
    have habs : |k r - kBar r| ≤ max (kBar r - kLo r) (kHi r - kBar r) := by
      rw [abs_le]
      constructor
      · have h1 : kBar r - kLo r ≤ max (kBar r - kLo r) (kHi r - kBar r) := le_max_left _ _
        linarith [hr.1]
      · have h2 : kHi r - kBar r ≤ max (kBar r - kLo r) (kHi r - kBar r) := le_max_right _ _
        linarith [hr.2]
    rw [← sq_abs (k r - kBar r)]
    exact pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hcyl : Real.sqrt (normSq (vecSub k kBar)) ≤ r_cyl :=
    (spherical_cylinder_radius_bound (kBar := kBar) hc ha_lo ha_hi hp_le).2
  exact le_min (le_min htri hbox_le) hcyl

/-- **Unified Spherical Cone Radius Bound (`spherical_cone_radius_bound`, `§VI.1`):**
Combines all four cone-geometry guarantees for unit keys `‖k_j‖₂ = 1` assigned to a unit
anchor `‖c‖₂ = 1` with `0 ≤ cos_min ≤ ⟨k_j, c⟩`, nonnegative weights `ω_j ≥ 0`, positive
total weight `W > 0`, and weighted centroid `k̄`:
1. Anchor-ball bound: `∀ j ∈ S, ‖k_j - c‖₂ ≤ √(2 (1 - cos_min))`.
2. Exact RMS dispersion bound around centroid `k̄`:
   `(∑_{j ∈ S} ω_j ‖k_j - k̄‖₂²) / W = 1 - ‖k̄‖₂²` and `√(1 - ‖k̄‖₂²) ≤ √(1 - cos_min²)`.
3. Pointwise centroid-cap radius: whenever `‖k̄‖₂² ≤ ⟨k_j, k̄⟩`, `‖k_j - k̄‖₂ ≤ √(1 - ‖k̄‖₂²)`.
4. Unconditional pointwise Cylinder-Pythagoras radius: for EVERY `j ∈ S`,
   `‖k_j - k̄‖₂ ≤ √((1 - cos_min)² + (√(1 - cos_min²) + ‖k̄^⊥‖₂)²)`. -/
theorem spherical_cone_radius_bound {ι : Type*} {d : ℕ} (S : Finset ι)
    {ω : ι → ℝ} {W cos_min : ℝ} {k : ι → Fin d → ℝ} {kBar c : Fin d → ℝ}
    (hω : ∀ j ∈ S, 0 ≤ ω j)
    (hW_eq : W = ∑ j ∈ S, ω j)
    (hW_pos : 0 < W)
    (hc : normSq c = 1)
    (hk_unit : ∀ j ∈ S, normSq (k j) = 1)
    (hcos_nn : 0 ≤ cos_min)
    (hcos : ∀ j ∈ S, cos_min ≤ vecDot (k j) c)
    (hkBar : ∀ r : Fin d, W * kBar r = ∑ j ∈ S, ω j * k j r) :
    (∀ j ∈ S, Real.sqrt (normSq (vecSub (k j) c)) ≤ Real.sqrt (2 * (1 - cos_min))) ∧
    ((∑ j ∈ S, ω j * normSq (vecSub (k j) kBar)) / W = 1 - normSq kBar ∧
      Real.sqrt (1 - normSq kBar) ≤ Real.sqrt (1 - cos_min ^ 2)) ∧
    (∀ j ∈ S, normSq kBar ≤ vecDot (k j) kBar →
      Real.sqrt (normSq (vecSub (k j) kBar)) ≤ Real.sqrt (1 - normSq kBar)) ∧
    (∀ j ∈ S,
      Real.sqrt (normSq (vecSub (k j) kBar)) ≤
        Real.sqrt ((1 - cos_min) ^ 2 +
          (Real.sqrt (1 - cos_min ^ 2) + Real.sqrt (normSq (perpProj c kBar))) ^ 2)) := by
  have hrms := spherical_cone_rms_dispersion S hω hW_eq hW_pos hk_unit hkBar
  have hsin := spherical_cone_rms_le_sin S hω hW_eq hW_pos hc hcos_nn hcos hkBar
  refine ⟨?_, ⟨hrms.1, hsin.2⟩, ?_, ?_⟩
  · intro j hj
    exact (spherical_cone_anchor_radius_bound (hk_unit j hj) hc (hcos j hj)).2
  · intro j hj hcap
    exact Real.sqrt_le_sqrt ((spherical_cone_pointwise_centroid_iff (hk_unit j hj)).mpr hcap)
  · intro j hj
    have hdot_le_one : axialProj c (k j) ≤ 1 := by
      have hcs := abs_vecDot_le_sqrt_normSq (k j) c
      rw [hk_unit j hj, hc, Real.sqrt_one, mul_one] at hcs
      exact (le_abs_self _).trans hcs
    have hbar_lo : cos_min ≤ axialProj c kBar := by
      have hdot : W * axialProj c kBar = ∑ i ∈ S, ω i * vecDot (k i) c := by
        unfold axialProj vecDot
        calc W * ∑ r : Fin d, kBar r * c r
            = ∑ r : Fin d, (W * kBar r) * c r := by
              rw [Finset.mul_sum]; exact Finset.sum_congr rfl (fun r _ => by ring)
          _ = ∑ r : Fin d, (∑ i ∈ S, ω i * k i r) * c r := by
              refine Finset.sum_congr rfl (fun r _ => by rw [hkBar r])
          _ = ∑ i ∈ S, ω i * ∑ r : Fin d, k i r * c r := by
              simp_rw [Finset.sum_mul]
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl (fun i _ => ?_)
              rw [Finset.mul_sum]
              exact Finset.sum_congr rfl (fun r _ => by ring)
      have hge : W * cos_min ≤ W * axialProj c kBar := by
        rw [hdot, hW_eq, Finset.sum_mul]
        exact Finset.sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (hcos i hi) (hω i hi))
      exact le_of_mul_le_mul_left hge hW_pos
    have hbar_hi : axialProj c kBar ≤ 1 := by
      have hcs := abs_vecDot_le_sqrt_normSq kBar c
      rw [hc, Real.sqrt_one, mul_one] at hcs
      have hsq : Real.sqrt (normSq kBar) ≤ 1 :=
        Real.sqrt_le_iff.mpr ⟨by norm_num, by linarith [hrms.2]⟩
      exact ((le_abs_self _).trans hcs).trans hsq
    have hperp_sq : normSq (perpProj c (k j)) = 1 - (axialProj c (k j)) ^ 2 := by
      have hpyth := cylinder_pythagoras_identity hc (k j) (fun _ => 0)
      have hsub0 : vecSub (k j) (fun _ => 0) = k j := by funext r; simp [vecSub]
      have hax0 : axialProj c (fun _ => 0) = 0 := by unfold axialProj vecDot; simp
      have hpp0 : perpProj c (fun _ => 0) = fun _ => 0 := by
        funext r; unfold perpProj vecDot; simp
      have hsubp0 : vecSub (perpProj c (k j)) (fun _ => 0) = perpProj c (k j) := by
        funext r; simp [vecSub]
      rw [hsub0, hax0, hpp0, hsubp0, hk_unit j hj, sub_zero] at hpyth
      linarith
    have hperp_le : Real.sqrt (normSq (perpProj c (k j))) ≤ Real.sqrt (1 - cos_min ^ 2) := by
      rw [hperp_sq]
      apply Real.sqrt_le_sqrt
      have hsq_le : cos_min ^ 2 ≤ (axialProj c (k j)) ^ 2 :=
        pow_le_pow_left₀ hcos_nn (hcos j hj) 2
      linarith
    have hcyl := spherical_cylinder_radius_bound (kBar := kBar) hc (hcos j hj) hdot_le_one hperp_le
    have hmax_le : max (axialProj c kBar - cos_min) (1 - axialProj c kBar) ≤ 1 - cos_min :=
      max_le (by linarith) (by linarith)
    have hmax_nn : 0 ≤ max (axialProj c kBar - cos_min) (1 - axialProj c kBar) :=
      le_trans (by linarith) (le_max_left _ _)
    have hsq_da : (max (axialProj c kBar - cos_min) (1 - axialProj c kBar)) ^ 2 ≤ (1 - cos_min) ^ 2 :=
      pow_le_pow_left₀ hmax_nn hmax_le 2
    exact hcyl.2.trans (Real.sqrt_le_sqrt (by linarith))

/-- **Temporal-Cancellation vs. Cross-Polytope Cone Witness (`§VI.1`):**
Explicit geometric witness with two opposite unit keys `k₀ = (1, 0)` and `k₁ = (-1, 0)` in `ℝ²`
with equal weight `1`:
1. Merging `{k₀, k₁}` into one temporal page collapses the centroid to `k̄_temp = (0, 0)`,
   giving `1 - ‖k̄_temp‖₂² = 1` and radius `‖k_i - k̄_temp‖₂ = 1`.
2. Separating `k₀` and `k₁` onto opposite unit anchors `c₊ = (1, 0)` and `c₋ = (-1, 0)`
   gives exact alignment `⟨k₀, c₊⟩ = ⟨k₁, c₋⟩ = 1`, zero dispersion `1 - ‖c_±‖₂² = 0`,
   and zero pointwise radius `‖k_i - c_±‖₂ = 0`. -/
theorem temporal_cancellation_vs_cone_witness :
    ∃ (k : Fin 2 → Fin 2 → ℝ) (cPos cNeg kBarTemp : Fin 2 → ℝ),
      (∀ i : Fin 2, normSq (k i) = 1) ∧
      normSq cPos = 1 ∧ normSq cNeg = 1 ∧
      (∀ r : Fin 2, (2 : ℝ) * kBarTemp r = ∑ i : Fin 2, k i r) ∧
      kBarTemp = (fun _ => 0) ∧
      (1 - normSq kBarTemp = 1) ∧
      (∀ i : Fin 2, Real.sqrt (normSq (vecSub (k i) kBarTemp)) = 1) ∧
      vecDot (k 0) cPos = 1 ∧ vecDot (k 1) cNeg = 1 ∧
      Real.sqrt (normSq (vecSub (k 0) cPos)) = 0 ∧
      Real.sqrt (normSq (vecSub (k 1) cNeg)) = 0 ∧
      (1 - normSq cPos = 0 ∧ 1 - normSq cNeg = 0) := by
  let k : Fin 2 → Fin 2 → ℝ := fun i r =>
    if r.val = 0 then (if i.val = 0 then 1 else -1) else 0
  let cPos : Fin 2 → ℝ := fun r => if r.val = 0 then 1 else 0
  let cNeg : Fin 2 → ℝ := fun r => if r.val = 0 then -1 else 0
  let kBarTemp : Fin 2 → ℝ := fun _ => 0
  refine ⟨k, cPos, cNeg, kBarTemp, ?_, ?_, ?_, ?_, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i; fin_cases i <;> simp [normSq, k]
  · simp [normSq, cPos]
  · simp [normSq, cNeg]
  · intro r; fin_cases r <;> simp [Fin.sum_univ_two, k, kBarTemp]
  · simp [normSq, kBarTemp]
  · intro i; fin_cases i <;> simp [normSq, vecSub, k, kBarTemp]
  · simp [vecDot, k, cPos]
  · simp [vecDot, k, cNeg]
  · simp [normSq, vecSub, k, cPos]
  · simp [normSq, vecSub, k, cNeg]
  · simp [normSq, cPos]
  · simp [normSq, cNeg]

/-- Strictly causal (`j < t`), same-document (`doc j = doc t`) prefix member set for cone `c`. -/
def prefixConeMembers {N : ℕ} {C : Type*} [DecidableEq C]
    (doc : Fin N → ℕ) (cone : Fin N → C) (t : Fin N) (c : C) : Finset (Fin N) :=
  Finset.univ.filter (fun j => j.val < t.val ∧ doc j = doc t ∧ cone j = c)

/-- Strictly causal, same-document prefix total prior weight `W_{c,<t}`. -/
def prefixConeW {N : ℕ} {C : Type*} [DecidableEq C]
    (doc : Fin N → ℕ) (cone : Fin N → C) (ω : Fin N → ℝ) (t : Fin N) (c : C) : ℝ :=
  ∑ j ∈ prefixConeMembers doc cone t c, ω j

/-- Strictly causal, same-document prefix weighted key sum `KSum_{c,<t}`. -/
def prefixConeKSum {N dK : ℕ} {C : Type*} [DecidableEq C]
    (doc : Fin N → ℕ) (cone : Fin N → C) (ω : Fin N → ℝ) (k : Fin N → Fin dK → ℝ)
    (t : Fin N) (c : C) : Fin dK → ℝ :=
  fun r => ∑ j ∈ prefixConeMembers doc cone t c, ω j * k j r

/-- Strictly causal, same-document prefix weighted value sum `VSum_{c,<t}`. -/
def prefixConeVSum {N dV : ℕ} {C : Type*} [DecidableEq C]
    (doc : Fin N → ℕ) (cone : Fin N → C) (ω : Fin N → ℝ) (v : Fin N → Fin dV → ℝ)
    (t : Fin N) (c : C) : Fin dV → ℝ :=
  fun r => ∑ j ∈ prefixConeMembers doc cone t c, ω j * v j r

/-- **Exact Causal Prefix-Scan Conditional Non-Leakage (`causal_prefix_cone_causal_safe`, `§VI.1`):**
Formalizes strict positional (`j < t`) same-document (`doc j = doc t`) prefix safety in
exact real arithmetic (separate from floating-point reduction order and from Python's
additional event-threshold/validity-mask visibility modes):
1. Every token entering `(W_{c,<t}, KSum_{c,<t}, VSum_{c,<t})` strictly precedes `t`
   (`j < t`), belongs to the same document (`doc j = doc t`), and routes to cone `c`.
2. Whenever two sequences preserve the past same-document membership predicate
   (`∀ j < t, doc₁ j = doc₁ t ↔ doc₂ j = doc₂ t`) and agree on all strictly past
   same-document token data (`cone, ω, k, v` on `{j < t | doc₁ j = doc₁ t}`), arbitrary
   perturbations to token data at `j ≥ t` or on foreign documents (`doc j ≠ doc t`) leave
   `prefixConeMembers`, `prefixConeW`, `prefixConeKSum`, and `prefixConeVSum` at `(t, c)`
   mathematically identical. -/
theorem causal_prefix_cone_causal_safe {N dK dV : ℕ} {C : Type*} [DecidableEq C]
    (doc₁ doc₂ : Fin N → ℕ) (cone₁ cone₂ : Fin N → C)
    (ω₁ ω₂ : Fin N → ℝ) (k₁ k₂ : Fin N → Fin dK → ℝ) (v₁ v₂ : Fin N → Fin dV → ℝ)
    (t : Fin N) (c : C)
    (hdoc_same : ∀ j : Fin N, j.val < t.val → (doc₁ j = doc₁ t ↔ doc₂ j = doc₂ t))
    (hpast : ∀ j : Fin N, j.val < t.val → doc₁ j = doc₁ t →
      cone₁ j = cone₂ j ∧ ω₁ j = ω₂ j ∧ k₁ j = k₂ j ∧ v₁ j = v₂ j) :
    (∀ j ∈ prefixConeMembers doc₁ cone₁ t c, j.val < t.val ∧ doc₁ j = doc₁ t ∧ cone₁ j = c) ∧
    prefixConeMembers doc₁ cone₁ t c = prefixConeMembers doc₂ cone₂ t c ∧
    prefixConeW doc₁ cone₁ ω₁ t c = prefixConeW doc₂ cone₂ ω₂ t c ∧
    prefixConeKSum doc₁ cone₁ ω₁ k₁ t c = prefixConeKSum doc₂ cone₂ ω₂ k₂ t c ∧
    prefixConeVSum doc₁ cone₁ ω₁ v₁ t c = prefixConeVSum doc₂ cone₂ ω₂ v₂ t c := by
  have hmem : ∀ j ∈ prefixConeMembers doc₁ cone₁ t c,
      j.val < t.val ∧ doc₁ j = doc₁ t ∧ cone₁ j = c := by
    intro j hj
    exact (Finset.mem_filter.mp hj).2
  have hset : prefixConeMembers doc₁ cone₁ t c = prefixConeMembers doc₂ cone₂ t c := by
    ext j
    simp only [prefixConeMembers, Finset.mem_filter, Finset.mem_univ, true_and]
    constructor
    · rintro ⟨hlt, hd1, hc1⟩
      have hd2 : doc₂ j = doc₂ t := (hdoc_same j hlt).mp hd1
      have h1 := hpast j hlt hd1
      exact ⟨hlt, hd2, h1.1.symm.trans hc1⟩
    · rintro ⟨hlt, hd2, hc2⟩
      have hd1 : doc₁ j = doc₁ t := (hdoc_same j hlt).mpr hd2
      have h1 := hpast j hlt hd1
      exact ⟨hlt, hd1, h1.1.trans hc2⟩
  refine ⟨hmem, hset, ?_, ?_, ?_⟩
  · unfold prefixConeW
    rw [← hset]
    refine Finset.sum_congr rfl (fun j hj => ?_)
    have ⟨hlt, hd1, _⟩ := hmem j hj
    exact (hpast j hlt hd1).2.1
  · funext r
    unfold prefixConeKSum
    rw [← hset]
    refine Finset.sum_congr rfl (fun j hj => ?_)
    have ⟨hlt, hd1, _⟩ := hmem j hj
    have h := hpast j hlt hd1
    rw [h.2.1, h.2.2.1]
  · funext r
    unfold prefixConeVSum
    rw [← hset]
    refine Finset.sum_congr rfl (fun j hj => ?_)
    have ⟨hlt, hd1, _⟩ := hmem j hj
    have h := hpast j hlt hd1
    rw [h.2.1, h.2.2.2]

/-- **Segmented Same-Document Prefix-Scan Recurrence (`§VI.1`):**
Advancing one step within the same document (`t'.val = t.val + 1`, `doc t' = doc t`)
includes the contribution `(ω t, ω t • k t, ω t • v t)` in `(W, KSum, VSum)` for cone `c`
when `cone t = c` and leaves the cone unchanged when `cone t ≠ c`. -/
theorem causal_prefix_cone_recurrence {N dK dV : ℕ} {C : Type*} [DecidableEq C]
    (doc : Fin N → ℕ) (cone : Fin N → C)
    (ω : Fin N → ℝ) (k : Fin N → Fin dK → ℝ) (v : Fin N → Fin dV → ℝ)
    (t t' : Fin N) (c : C) (hstep : t'.val = t.val + 1) (hsame : doc t' = doc t) :
    prefixConeW doc cone ω t' c =
      prefixConeW doc cone ω t c + (if cone t = c then ω t else 0) ∧
    (∀ r : Fin dK, prefixConeKSum doc cone ω k t' c r =
      prefixConeKSum doc cone ω k t c r + (if cone t = c then ω t * k t r else 0)) ∧
    (∀ r : Fin dV, prefixConeVSum doc cone ω v t' c r =
      prefixConeVSum doc cone ω v t c r + (if cone t = c then ω t * v t r else 0)) := by
  have ht_not_mem : t ∉ prefixConeMembers doc cone t c := by
    simp [prefixConeMembers]
  by_cases hct : cone t = c
  · have hmem_eq : prefixConeMembers doc cone t' c = insert t (prefixConeMembers doc cone t c) := by
      ext j
      simp only [prefixConeMembers, Finset.mem_insert, Finset.mem_filter, Finset.mem_univ, true_and]
      rw [hstep, hsame]
      constructor
      · rintro ⟨hlt, hd, hc⟩
        rcases Nat.lt_succ_iff_lt_or_eq.mp hlt with hlt' | heq
        · exact Or.inr ⟨hlt', hd, hc⟩
        · exact Or.inl (Fin.ext heq)
      · rintro (rfl | ⟨hlt', hd, hc⟩)
        · exact ⟨Nat.lt_succ_self _, rfl, hct⟩
        · exact ⟨Nat.lt_succ_of_lt hlt', hd, hc⟩
    refine ⟨?_, ?_, ?_⟩
    · unfold prefixConeW
      rw [hmem_eq, Finset.sum_insert ht_not_mem, add_comm]
      simp only [hct, ↓reduceIte]
    · intro r
      unfold prefixConeKSum
      rw [hmem_eq, Finset.sum_insert ht_not_mem, add_comm]
      simp only [hct, ↓reduceIte]
    · intro r
      unfold prefixConeVSum
      rw [hmem_eq, Finset.sum_insert ht_not_mem, add_comm]
      simp only [hct, ↓reduceIte]
  · have hmem_eq : prefixConeMembers doc cone t' c = prefixConeMembers doc cone t c := by
      ext j
      simp only [prefixConeMembers, Finset.mem_filter, Finset.mem_univ, true_and]
      rw [hstep, hsame]
      constructor
      · rintro ⟨hlt, hd, hc⟩
        rcases Nat.lt_succ_iff_lt_or_eq.mp hlt with hlt' | heq
        · exact ⟨hlt', hd, hc⟩
        · exfalso
          have hjt : j = t := Fin.ext heq
          rw [hjt] at hc
          exact hct hc
      · rintro ⟨hlt', hd, hc⟩
        exact ⟨Nat.lt_succ_of_lt hlt', hd, hc⟩
    refine ⟨?_, ?_, ?_⟩
    · unfold prefixConeW
      rw [hmem_eq]
      simp only [hct, ↓reduceIte, add_zero]
    · intro r
      unfold prefixConeKSum
      rw [hmem_eq]
      simp only [hct, ↓reduceIte, add_zero]
    · intro r
      unfold prefixConeVSum
      rw [hmem_eq]
      simp only [hct, ↓reduceIte, add_zero]

/-- **Segmented Document-Boundary Reset (`§VI.1`):**
Under contiguous document segments (`∀ i j l, i ≤ j ≤ l → doc i = doc l → doc j = doc i`),
entering a new document at `t'` (`t'.val = t.val + 1`, `doc t' ≠ doc t`) resets every cone's
strictly causal same-document prefix set to `∅` and `(W, KSum, VSum)` to `0`. -/
theorem causal_prefix_cone_doc_reset {N dK dV : ℕ} {C : Type*} [DecidableEq C]
    (doc : Fin N → ℕ) (cone : Fin N → C)
    (ω : Fin N → ℝ) (k : Fin N → Fin dK → ℝ) (v : Fin N → Fin dV → ℝ)
    (hcontig : ∀ i j l : Fin N, i.val ≤ j.val → j.val ≤ l.val → doc i = doc l → doc j = doc i)
    (t t' : Fin N) (c : C) (hstep : t'.val = t.val + 1) (hdiff : doc t' ≠ doc t) :
    prefixConeMembers doc cone t' c = ∅ ∧
    prefixConeW doc cone ω t' c = 0 ∧
    prefixConeKSum doc cone ω k t' c = 0 ∧
    prefixConeVSum doc cone ω v t' c = 0 := by
  have hempty : prefixConeMembers doc cone t' c = ∅ := by
    rw [Finset.eq_empty_iff_forall_notMem]
    intro j hj
    have ⟨hlt, hd, _⟩ := (Finset.mem_filter.mp hj).2
    have hle1 : j.val ≤ t.val := by omega
    have hle2 : t.val ≤ t'.val := by omega
    have hdt : doc t = doc j := hcontig j t t' hle1 hle2 hd
    exact hdiff (hd.symm.trans hdt.symm)
  refine ⟨hempty, ?_, ?_, ?_⟩
  · simp [prefixConeW, hempty]
  · funext r; simp [prefixConeKSum, hempty]
  · funext r; simp [prefixConeVSum, hempty]

/-- **Exact Prefix-Cone Partition Conservation (`§VI.1`):**
Summing `(W_{c,<t}, KSum_{c,<t}, VSum_{c,<t})` across all cones `c : C` recovers the EXACT
full causal same-document prefix sums over `{j < t | doc j = doc t}` with zero dropped or
double-counted tokens. -/
theorem causal_prefix_cone_partition_conservation {N dK dV : ℕ} {C : Type*}
    [DecidableEq C] [Fintype C]
    (doc : Fin N → ℕ) (cone : Fin N → C)
    (ω : Fin N → ℝ) (k : Fin N → Fin dK → ℝ) (v : Fin N → Fin dV → ℝ)
    (t : Fin N) :
    let vis : Finset (Fin N) := Finset.univ.filter (fun j => j.val < t.val ∧ doc j = doc t)
    (∑ c : C, prefixConeW doc cone ω t c = ∑ j ∈ vis, ω j) ∧
    (∀ r : Fin dK, ∑ c : C, prefixConeKSum doc cone ω k t c r = ∑ j ∈ vis, ω j * k j r) ∧
    (∀ r : Fin dV, ∑ c : C, prefixConeVSum doc cone ω v t c r = ∑ j ∈ vis, ω j * v j r) := by
  intro vis
  have hdisj : ((Finset.univ : Finset C) : Set C).PairwiseDisjoint
      (fun c => prefixConeMembers doc cone t c) := by
    intro c₁ _ c₂ _ hne
    rw [Function.onFun, Finset.disjoint_left]
    intro j hj₁ hj₂
    have h1 := (Finset.mem_filter.mp hj₁).2.2.2
    have h2 := (Finset.mem_filter.mp hj₂).2.2.2
    exact hne (h1.symm.trans h2)
  have hcover : (Finset.univ : Finset C).biUnion (fun c => prefixConeMembers doc cone t c) = vis := by
    ext j
    simp only [Finset.mem_biUnion, Finset.mem_univ, true_and, prefixConeMembers, vis,
      Finset.mem_filter]
    constructor
    · rintro ⟨_, hlt, hd, _⟩
      exact ⟨hlt, hd⟩
    · rintro ⟨hlt, hd⟩
      exact ⟨cone j, hlt, hd, rfl⟩
  refine ⟨?_, ?_, ?_⟩
  · unfold prefixConeW
    rw [← Finset.sum_biUnion hdisj, hcover]
  · intro r
    unfold prefixConeKSum
    rw [← Finset.sum_biUnion hdisj, hcover]
  · intro r
    unfold prefixConeVSum
    rw [← Finset.sum_biUnion hdisj, hcover]

/-! ### Sub-Quadratic Semantic Training Complexity Models & Exact MAC Witnesses -/

/-- Normalized ceiling division `⌈a / max(1, b)⌉` on `ℕ` (`0` when `a = 0`), matching the
positive page-size clamping `max(1, page_size)` in `estimate_subquad_semantic_macs`. -/
def ceilDiv (a b : ℕ) : ℕ :=
  if a = 0 then 0 else (a + max 1 b - 1) / max 1 b

/-- Exact integer ceiling logarithm `⌈log₂ n⌉` (`0` for `n ≤ 1`), avoiding IEEE-754
`math.log2` rounding errors at large `n`. -/
def ceilLog2 (n : ℕ) : ℕ :=
  if n ≤ 1 then 0 else 1 + ceilLog2 ((n + 1) / 2)
termination_by n
decreasing_by omega

/-- Monotonicity of `ceilLog2`. -/
theorem ceilLog2_mono : ∀ {a b : ℕ}, a ≤ b → ceilLog2 a ≤ ceilLog2 b := by
  intro a
  induction a using Nat.strong_induction_on with
  | h a ih =>
    intro b hab
    by_cases ha : a ≤ 1
    · rw [ceilLog2]; simp only [ha, ↓reduceIte]
      exact Nat.zero_le _
    · have hb : ¬ b ≤ 1 := by omega
      conv_lhs => rw [ceilLog2]
      conv_rhs => rw [ceilLog2]
      simp only [ha, hb, ↓reduceIte]
      have hdiv : (a + 1) / 2 ≤ (b + 1) / 2 := Nat.div_le_div_right (by omega)
      have hlt : (a + 1) / 2 < a := by omega
      exact Nat.add_le_add_left (ih _ hlt hdiv) 1

/-- Exact mathematical specification of `ceilLog2`:
for every `1 ≤ n`, `n ≤ 2 ^ ceilLog2 n`, and whenever `1 < n`, `2 ^ (ceilLog2 n - 1) < n`. -/
theorem ceilLog2_spec : ∀ n : ℕ, 1 ≤ n →
    n ≤ 2 ^ ceilLog2 n ∧ (1 < n → 2 ^ (ceilLog2 n - 1) < n) := by
  intro n
  induction n using Nat.strong_induction_on with
  | h n ih =>
    intro hn
    by_cases h1 : n ≤ 1
    · have hn1 : n = 1 := by omega
      subst hn1
      rw [ceilLog2]
      simp
    · set m := (n + 1) / 2
      have hm_ge : 1 ≤ m := by omega
      have hm_lt : m < n := by omega
      have hih := ih m hm_lt hm_ge
      have hstep : ceilLog2 n = 1 + ceilLog2 m := by
        rw [ceilLog2]; simp only [h1, ↓reduceIte]; rfl
      rw [hstep]
      constructor
      · have h2m : n ≤ 2 * m := by omega
        calc n ≤ 2 * m := h2m
          _ ≤ 2 * 2 ^ ceilLog2 m := Nat.mul_le_mul_left 2 hih.1
          _ = 2 ^ (1 + ceilLog2 m) := by rw [Nat.add_comm, pow_succ, Nat.mul_comm]
      · intro _
        have hsub : 1 + ceilLog2 m - 1 = ceilLog2 m := by omega
        rw [hsub]
        by_cases hm1 : m ≤ 1
        · have hm_eq : m = 1 := by omega
          have hlog0 : ceilLog2 m = 0 := by rw [hm_eq, ceilLog2]; simp
          rw [hlog0]
          omega
        · have hm_gt : 1 < m := by omega
          have hlo := hih.2 hm_gt
          have hlog_pos : 1 ≤ ceilLog2 m := by
            rw [ceilLog2]; simp only [hm1, ↓reduceIte]; omega
          have hpow : 2 ^ ceilLog2 m = 2 * 2 ^ (ceilLog2 m - 1) := by
            conv_lhs => rw [show ceilLog2 m = (ceilLog2 m - 1) + 1 by omega]
            rw [pow_succ, Nat.mul_comm]
          omega

/-- Dense quadratic total sequence query work `N²` (`N × N`). -/
def denseTrainQueryWork (N : ℕ) : ℕ :=
  N * N

/-- 1-level paged total sequence query work `N * (⌈N / max(1, M)⌉ + K * max(1, M))`. -/
def paged1LevelQueryWork (N M K : ℕ) : ℕ :=
  N * (ceilDiv N M + K * max 1 M)

/-- `B`-ary hierarchical tree total sequence query work `N * (B * K_beam * d_tree)`. -/
def treeTrainQueryWork (N B K_beam d_tree : ℕ) : ℕ :=
  N * (B * K_beam * d_tree)

/-- Geometric prefix-simplex total sequence query work `N * (B_cells + W_loc + K_open * M_b)`. -/
def geoSimplexTrainQueryWork (N B_cells W_loc K_open M_b : ℕ) : ℕ :=
  N * (B_cells + W_loc + K_open * M_b)

/-- Asymptotic `O(N^{3/2})` upper bound for balanced 1-level paging (`M = ⌊√N⌋`, fixed `K`):
for every `N ≥ 1`, `paged1LevelQueryWork N (Nat.sqrt N) K ≤ N * ((K + 1) * Nat.sqrt N + 2)`. -/
theorem paged1Level_sqrt_complexity (N K : ℕ) (hN : 1 ≤ N) :
    paged1LevelQueryWork N (Nat.sqrt N) K ≤ N * ((K + 1) * Nat.sqrt N + 2) := by
  set m := Nat.sqrt N
  have hm_pos : 1 ≤ m := by
    have h1 : 1 ≤ Nat.sqrt 1 := by decide
    exact le_trans h1 (Nat.sqrt_le_sqrt hN)
  have hmax : max 1 m = m := max_eq_right hm_pos
  have hN0 : N ≠ 0 := by omega
  have hlt : N < (m + 1) * (m + 1) := Nat.lt_succ_sqrt N
  have hnum : N + m - 1 < (m + 3) * m := by
    have hsq : (m + 1) * (m + 1) + m ≤ (m + 3) * m + 1 := by nlinarith
    omega
  have hdiv : ceilDiv N m ≤ m + 2 := by
    unfold ceilDiv
    simp only [hN0, ↓reduceIte, hmax]
    have hlt' : (N + m - 1) / m < m + 3 :=
      (Nat.div_lt_iff_lt_mul (by omega : 0 < m)).mpr hnum
    omega
  unfold paged1LevelQueryWork
  rw [hmax]
  have hinner : ceilDiv N m + K * m ≤ (K + 1) * m + 2 := by nlinarith
  exact Nat.mul_le_mul_left N hinner

/-- **Finite-`N` Query-Work Crossover Theorem (`subquad_semantic_train_complexity`, `§VI.1`):**
For any positive sequence length `N > 0` and positive page size `M > 0`, whenever each
regime's per-query work is strictly below `N`, its total sequence query work strictly beats
dense `N²` query work. (Asymptotic `O(N^{3/2})` and `O(N log N)` upper bounds are proved in
`paged1Level_sqrt_complexity` and `treeVisitedPerQuery_le_log`; concrete witnesses at
`N = 4096, 32768, 131072` appear in `subquad_queryWork_concrete_witnesses` and
`subquad_semantic_train_macs_witnesses`.) -/
theorem subquad_semantic_train_complexity {N M K B K_beam d_tree B_cells W_loc K_open M_b : ℕ}
    (hN : 0 < N) (hM : 0 < M)
    (h1 : ceilDiv N M + K * M < N)
    (h2 : B * K_beam * d_tree < N)
    (h3 : B_cells + W_loc + K_open * M_b < N) :
    paged1LevelQueryWork N M K < denseTrainQueryWork N ∧
    treeTrainQueryWork N B K_beam d_tree < denseTrainQueryWork N ∧
    geoSimplexTrainQueryWork N B_cells W_loc K_open M_b < denseTrainQueryWork N := by
  have hmax : max 1 M = M := max_eq_right (by omega)
  unfold paged1LevelQueryWork treeTrainQueryWork geoSimplexTrainQueryWork denseTrainQueryWork
  rw [hmax]
  exact ⟨Nat.mul_lt_mul_of_pos_left h1 hN,
    Nat.mul_lt_mul_of_pos_left h2 hN,
    Nat.mul_lt_mul_of_pos_left h3 hN⟩

/-- Concrete total-sequence abstract query-work witnesses at `N = 4096, 32768, 131072`
matching the structural defaults of `estimate_subquad_semantic_macs` in
`semantic_paged_train_v67.py` (`paged_1level`: `M = ⌊√N⌋`, `K = 4`; `tree`: `B = 4, K_beam = 2,
d_tree ∈ {4, 6, 7}`; `geometric_simplex`: `B_cells = 16, W_loc = 16, K_open = 4, M_b = 16`). -/
theorem subquad_queryWork_concrete_witnesses :
    -- N = 4096
    (denseTrainQueryWork 4096 = 16777216 ∧
      paged1LevelQueryWork 4096 64 4 = 1310720 ∧
      geoSimplexTrainQueryWork 4096 16 16 4 16 = 393216 ∧
      treeTrainQueryWork 4096 4 2 4 = 131072 ∧
      12 * paged1LevelQueryWork 4096 64 4 < denseTrainQueryWork 4096 ∧
      42 * geoSimplexTrainQueryWork 4096 16 16 4 16 < denseTrainQueryWork 4096 ∧
      128 * treeTrainQueryWork 4096 4 2 4 = denseTrainQueryWork 4096) ∧
    -- N = 32768
    (denseTrainQueryWork 32768 = 1073741824 ∧
      paged1LevelQueryWork 32768 181 4 = 29687808 ∧
      geoSimplexTrainQueryWork 32768 16 16 4 16 = 3145728 ∧
      treeTrainQueryWork 32768 4 2 6 = 1572864 ∧
      36 * paged1LevelQueryWork 32768 181 4 < denseTrainQueryWork 32768 ∧
      341 * geoSimplexTrainQueryWork 32768 16 16 4 16 < denseTrainQueryWork 32768 ∧
      682 * treeTrainQueryWork 32768 4 2 6 < denseTrainQueryWork 32768) ∧
    -- N = 131072
    (denseTrainQueryWork 131072 = 17179869184 ∧
      paged1LevelQueryWork 131072 362 4 = 237371392 ∧
      geoSimplexTrainQueryWork 131072 16 16 4 16 = 12582912 ∧
      treeTrainQueryWork 131072 4 2 7 = 7340032 ∧
      72 * paged1LevelQueryWork 131072 362 4 < denseTrainQueryWork 131072 ∧
      1365 * geoSimplexTrainQueryWork 131072 16 16 4 16 < denseTrainQueryWork 131072 ∧
      2340 * treeTrainQueryWork 131072 4 2 7 < denseTrainQueryWork 131072) := by
  decide

/-- Exact bottom-up internal-node count of a `B`-ary tree over `n_pages` leaves
(matching `estimate_subquad_semantic_macs` in `semantic_paged_train_v67.py`, for `B ≥ 2`). -/
def treeInternalNodes (n_pages B : ℕ) : ℕ :=
  if 1 < n_pages ∧ 2 ≤ B then
    let next := (n_pages + B - 1) / B
    next + treeInternalNodes next B
  else
    0
termination_by n_pages
decreasing_by
  have h1 : n_pages + B ≤ n_pages * B := by nlinarith
  have hmul : n_pages + B - 1 < n_pages * B := by omega
  exact (Nat.div_lt_iff_lt_mul (by omega : 0 < B)).mpr hmul

/-- Exact top-down causal beam visited-node cap per query of a `B`-ary tree
(matching `estimate_subquad_semantic_macs` in `semantic_paged_train_v67.py`, for `B ≥ 2`). -/
def treeVisitedPerQuery (n_pages B K_beam : ℕ) : ℕ :=
  if 1 < n_pages ∧ 2 ≤ B then
    let next := (n_pages + B - 1) / B
    min n_pages (B * (K_beam + 2)) + treeVisitedPerQuery next B K_beam
  else
    min n_pages 1
termination_by n_pages
decreasing_by
  have h1 : n_pages + B ≤ n_pages * B := by nlinarith
  have hmul : n_pages + B - 1 < n_pages * B := by omega
  exact (Nat.div_lt_iff_lt_mul (by omega : 0 < B)).mpr hmul

/-- **Asymptotic `O(log n_pages)` Per-Query Tree Visit Bound (`§VI.1`):**
For every fixed branching factor `B ≥ 2`, fixed beam width `K_beam`, and leaf count `n_pages`,
`treeVisitedPerQuery n_pages B K_beam ≤ B * (K_beam + 2) * ceilLog2 n_pages + 1`,
giving `O(N log N)` total tree summary traversal work across `N` queries (total retrieval
work additionally includes exact leaf opening). -/
theorem treeVisitedPerQuery_le_log (B K_beam : ℕ) (hB : 2 ≤ B) :
    ∀ n_pages : ℕ,
      treeVisitedPerQuery n_pages B K_beam ≤ B * (K_beam + 2) * ceilLog2 n_pages + 1 := by
  intro n_pages
  induction n_pages using Nat.strong_induction_on with
  | h n ih =>
    by_cases hn : 1 < n
    · set next := (n + B - 1) / B
      have hcond : 1 < n ∧ 2 ≤ B := ⟨hn, hB⟩
      have hnext_lt : next < n := by
        have h1 : n + B ≤ n * B := by nlinarith
        have hmul : n + B - 1 < n * B := by omega
        exact (Nat.div_lt_iff_lt_mul (by omega : 0 < B)).mpr hmul
      have hnext_le_half : next ≤ (n + 1) / 2 := by
        set q := (n + 1) / 2
        have h2q : n ≤ 2 * q := by omega
        have hq_pos : 1 ≤ q := by omega
        have hmul : n + B - 1 < (q + 1) * B := by
          have hqb : 2 * q + B ≤ (q + 1) * B := by nlinarith
          omega
        have hlt' : (n + B - 1) / B < q + 1 :=
          (Nat.div_lt_iff_lt_mul (by omega : 0 < B)).mpr hmul
        omega
      have hlog_step : ceilLog2 n = 1 + ceilLog2 ((n + 1) / 2) := by
        have hnot1 : ¬ n ≤ 1 := by omega
        rw [ceilLog2]; simp only [hnot1, ↓reduceIte]
      have hlog_next : ceilLog2 next ≤ ceilLog2 ((n + 1) / 2) :=
        ceilLog2_mono hnext_le_half
      have hih := ih next hnext_lt
      rw [treeVisitedPerQuery, hlog_step]
      simp only [hcond]
      have hcap : min n (B * (K_beam + 2)) ≤ B * (K_beam + 2) := min_le_right _ _
      have hmul_le : B * (K_beam + 2) * ceilLog2 next ≤ B * (K_beam + 2) * ceilLog2 ((n + 1) / 2) :=
        Nat.mul_le_mul_left _ hlog_next
      calc min n (B * (K_beam + 2)) + treeVisitedPerQuery next B K_beam
          ≤ B * (K_beam + 2) + (B * (K_beam + 2) * ceilLog2 next + 1) := Nat.add_le_add hcap hih
        _ ≤ B * (K_beam + 2) + (B * (K_beam + 2) * ceilLog2 ((n + 1) / 2) + 1) := by omega
        _ = B * (K_beam + 2) * (1 + ceilLog2 ((n + 1) / 2)) + 1 := by ring
    · have hcond : ¬ (1 < n ∧ 2 ≤ B) := fun h => hn h.1
      rw [treeVisitedPerQuery]
      simp only [hcond, ↓reduceIte]
      have hmin : min n 1 ≤ 1 := min_le_right _ _
      omega

/-- Exact `dense_full_macs` from `estimate_subquad_semantic_macs` (`n_fine = 0`, `kd = K_reads * d_mem`). -/
def denseFullTrainMacs (N kd : ℕ) : ℕ :=
  2 * N * N * kd

/-- Exact `dense_causal_macs` from `estimate_subquad_semantic_macs` (`n_fine = 0`). -/
def denseCausalTrainMacs (N kd : ℕ) : ℕ :=
  N * (N + 1) * kd

/-- Exact `paged_1level` `idealized_asymptotic_macs` (`retrieval_macs`) from
`estimate_subquad_semantic_macs` (`n_fine = 0`, `use_first_order = False`), with normalized
page size `max 1 M`. -/
def paged1LevelTrainMacs (N M K_open kd : ℕ) : ℕ :=
  let m := max 1 M
  let n_pages := ceilDiv N m
  let k_exact := min n_pages (K_open + 2)
  2 * N * kd + 6 * N * n_pages * kd + 2 * N * k_exact * m * kd

/-- Exact `tree` `idealized_asymptotic_macs` (`retrieval_macs`) from
`estimate_subquad_semantic_macs` (`n_fine = 0`, `use_first_order = False`), with normalized
page size `max 1 M` and branching factor `max 2 B`. -/
def treeTrainMacs (N M B K_beam K_open kd : ℕ) : ℕ :=
  let m := max 1 M
  let bf := max 2 B
  let n_pages := ceilDiv N m
  let internal := treeInternalNodes n_pages bf
  let visited := treeVisitedPerQuery n_pages bf K_beam
  let k_exact := min n_pages (K_open + 2)
  (2 * N + 3 * internal * bf) * kd + 6 * N * visited * kd + 2 * N * k_exact * m * kd

/-- Exact-integer mathematical version of `geometric_simplex` `idealized_asymptotic_macs`
(`retrieval_macs`) from `estimate_subquad_semantic_macs` (`n_fine = 0`,
`use_first_order = False`, bounded document boundaries), computing exact integer
`scanSteps := ceilLog2 n_blk` internally with normalized positive dimensions
`(wl, b1, b2, mb)`. Matches Python's `math.ceil(math.log2(n_blk))` identically across
ordinary sequence lengths (including `N = 4096, 32768, 131072`) while avoiding IEEE-754
double-precision rounding divergence at extreme `n_blk` (e.g. `2^49 + 1`). -/
def geoSimplexTrainMacs (N W_loc B1 B2 K_coarse K_open M_b kd : ℕ) : ℕ :=
  let wl := max 1 W_loc
  let b1 := max 1 B1
  let b2 := max 1 B2
  let bc := b1 * b2
  let mb := max 1 M_b
  let n_blk := ceilDiv N wl
  let scanSteps := ceilLog2 n_blk
  let route := N * (b1 + if 1 < b2 then b2 else 0) * kd
  let scan_cones := bc + if 1 < b2 then b1 else 0
  let scan := n_blk * scanSteps * scan_cones * 3 * kd + 2 * N * kd
  let scored := if 1 < b2 then b1 + min b1 K_coarse * b2 else b1
  let summary := 6 * N * scored * kd
  let exact_toks := min N (3 * wl + min bc K_open * mb)
  let exact_open := 2 * N * exact_toks * kd
  route + scan + summary + exact_open

/-- **Exact `estimate_subquad_semantic_macs` Reconciliation Witnesses (`§VI.1`):**
Verifies exact integer `idealized_asymptotic_macs` (`retrieval_macs`) totals and strict
ordering `geo_simplex < tree < paged_1level < dense_causal < dense_full` at
`N = 4096, 32768, 131072` for `k_reads = 4, d_mem = 64` (`kd = 256`, `n_fine = 0`,
`use_first_order = False`, `w_loc = 16, b_coarse = 16, b_fine = 1, k_open = 4, m_bucket = 16`),
reconciling `semantic_paged_train_v67.py` to the last digit. -/
theorem subquad_semantic_train_macs_witnesses :
    -- N = 4096
    (denseFullTrainMacs 4096 256 = 8589934592 ∧
      denseCausalTrainMacs 4096 256 = 4296015872 ∧
      paged1LevelTrainMacs 4096 64 4 256 = 1210056704 ∧
      treeTrainMacs 4096 16 4 2 4 256 = 537132032 ∧
      geoSimplexTrainMacs 4096 16 16 1 4 4 16 256 = 379584512 ∧
      geoSimplexTrainMacs 4096 16 16 1 4 4 16 256 < treeTrainMacs 4096 16 4 2 4 256 ∧
      treeTrainMacs 4096 16 4 2 4 256 < paged1LevelTrainMacs 4096 64 4 256 ∧
      11 * geoSimplexTrainMacs 4096 16 16 1 4 4 16 256 < denseCausalTrainMacs 4096 256) ∧
    -- N = 32768
    (denseFullTrainMacs 32768 256 = 549755813888 ∧
      denseCausalTrainMacs 32768 256 = 274886295552 ∧
      paged1LevelTrainMacs 32768 181 4 256 = 27397193728 ∧
      treeTrainMacs 32768 16 4 2 4 256 = 5404361728 ∧
      geoSimplexTrainMacs 32768 16 16 1 4 4 16 256 = 3112173568 ∧
      geoSimplexTrainMacs 32768 16 16 1 4 4 16 256 < treeTrainMacs 32768 16 4 2 4 256 ∧
      treeTrainMacs 32768 16 4 2 4 256 < paged1LevelTrainMacs 32768 181 4 256 ∧
      88 * geoSimplexTrainMacs 32768 16 16 1 4 4 16 256 < denseCausalTrainMacs 32768 256) ∧
    -- N = 131072
    (denseFullTrainMacs 131072 256 = 8796093022208 ∧
      denseCausalTrainMacs 131072 256 = 4398080065536 ∧
      paged1LevelTrainMacs 131072 362 4 256 = 218909114368 ∧
      treeTrainMacs 131072 16 4 2 4 256 = 24838669312 ∧
      geoSimplexTrainMacs 131072 16 16 1 4 4 16 256 = 12650020864 ∧
      geoSimplexTrainMacs 131072 16 16 1 4 4 16 256 < treeTrainMacs 131072 16 4 2 4 256 ∧
      treeTrainMacs 131072 16 4 2 4 256 < paged1LevelTrainMacs 131072 362 4 256 ∧
      347 * geoSimplexTrainMacs 131072 16 16 1 4 4 16 256 < denseCausalTrainMacs 131072 256) := by
  have hint256 : treeInternalNodes 256 4 = 85 := by
    repeat (rw [treeInternalNodes]; simp)
  have hint2048 : treeInternalNodes 2048 4 = 683 := by
    repeat (rw [treeInternalNodes]; simp)
  have hint8192 : treeInternalNodes 8192 4 = 2731 := by
    repeat (rw [treeInternalNodes]; simp)
  have hvis256 : treeVisitedPerQuery 256 4 2 = 53 := by
    repeat (rw [treeVisitedPerQuery]; simp)
  have hvis2048 : treeVisitedPerQuery 2048 4 2 = 75 := by
    repeat (rw [treeVisitedPerQuery]; simp)
  have hvis8192 : treeVisitedPerQuery 8192 4 2 = 91 := by
    repeat (rw [treeVisitedPerQuery]; simp)
  have hlog256 : ceilLog2 256 = 8 := by
    repeat (rw [ceilLog2]; simp)
  have hlog2048 : ceilLog2 2048 = 11 := by
    repeat (rw [ceilLog2]; simp)
  have hlog8192 : ceilLog2 8192 = 13 := by
    repeat (rw [ceilLog2]; simp)
  simp only [denseFullTrainMacs, denseCausalTrainMacs, paged1LevelTrainMacs,
    treeTrainMacs, geoSimplexTrainMacs, ceilDiv]
  norm_num [hint256, hint2048, hint8192, hvis256, hvis2048, hvis8192,
    hlog256, hlog2048, hlog8192]

end GeometricCausalPrefixAndComplexity

/-!
## §VI.2 Iterative Multi-Hop Semantic Reasoning — Expressivity Separation & Query-Ball Certificates
-/
section MultiHopExpressivityAndQueryBall

/-- Standard basis vector `e_r` in `ℝ⁴`. -/
def basis4 (r : Fin 4) : Fin 4 → ℝ :=
  fun i => if i = r then 1 else 0

/-- Shared 4-record keys for the 2-hop separation witness: `(e₀, -e₀, e₁, -e₁)`. -/
def twoHopKeys : Fin 4 → Fin 4 → ℝ :=
  fun j =>
    match j.val with
    | 0 => basis4 0
    | 1 => fun i => -basis4 0 i
    | 2 => basis4 1
    | _ => fun i => -basis4 1 i

/-- Episode A values (`target = e₂`): `e₀ ↦ e₁`, `-e₀ ↦ -e₁`, `e₁ ↦ e₂`, `-e₁ ↦ e₃`. -/
def twoHopValsA : Fin 4 → Fin 4 → ℝ :=
  fun j =>
    match j.val with
    | 0 => basis4 1
    | 1 => fun i => -basis4 1 i
    | 2 => basis4 2
    | _ => basis4 3

/-- Episode B values (`target = e₃`): `e₀ ↦ -e₁`, `-e₀ ↦ e₁`, `e₁ ↦ e₂`, `-e₁ ↦ e₃`. -/
def twoHopValsB : Fin 4 → Fin 4 → ℝ :=
  fun j =>
    match j.val with
    | 0 => fun i => -basis4 1 i
    | 1 => basis4 1
    | 2 => basis4 2
    | _ => basis4 3

/-- **Shared-Observation Minimax Lower Bound (`§VI.2`):**
Any predictor `pred : Obs → Fin 4 → ℝ` receiving indistinguishable inputs `obsA = obsB`
on Episode A (`target = e₂`) and Episode B (`target = e₃`) — in particular, any predictor
independent of the distinguishing Hop-1 values `(v 0, v 1)` — incurs worst-episode
(minimax) error `max (‖pred obsA - e₂‖₂, ‖pred obsB - e₃‖₂) ≥ 1 / √2`. -/
theorem twoHop_shared_observation_minimax {Obs : Type*} (pred : Obs → Fin 4 → ℝ)
    {obsA obsB : Obs} (hblind : obsA = obsB) :
    1 / Real.sqrt 2 ≤
      max (Real.sqrt (normSq (vecSub (pred obsA) (basis4 2))))
          (Real.sqrt (normSq (vecSub (pred obsB) (basis4 3)))) := by
  rw [hblind]
  set f := pred obsB
  have hinv_sqrt2 : (1 / Real.sqrt 2) ^ 2 = (1 : ℝ) / 2 := by
    rw [div_pow, one_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
  have hinv_nn : 0 ≤ 1 / Real.sqrt 2 := by positivity
  have hsum : (1 : ℝ) ≤ normSq (vecSub f (basis4 2)) + normSq (vecSub f (basis4 3)) := by
    simp only [normSq, vecSub, Fin.sum_univ_four, basis4]
    norm_num
    nlinarith [sq_nonneg (f 0), sq_nonneg (f 1), sq_nonneg (f 2 - 1 / 2), sq_nonneg (f 3 - 1 / 2)]
  have hmax_sq : (1 : ℝ) / 2 ≤
      max (normSq (vecSub f (basis4 2))) (normSq (vecSub f (basis4 3))) := by
    rcases le_total (normSq (vecSub f (basis4 2))) (normSq (vecSub f (basis4 3))) with hle | hle
    · rw [max_eq_right hle]; linarith
    · rw [max_eq_left hle]; linarith
  rcases le_total (normSq (vecSub f (basis4 2))) (normSq (vecSub f (basis4 3))) with hle | hle
  · rw [max_eq_right hle] at hmax_sq
    have h1 : 1 / Real.sqrt 2 ≤ Real.sqrt (normSq (vecSub f (basis4 3))) := by
      rw [← Real.sqrt_sq hinv_nn, hinv_sqrt2]
      exact Real.sqrt_le_sqrt hmax_sq
    exact h1.trans (le_max_right _ _)
  · rw [max_eq_left hle] at hmax_sq
    have h1 : 1 / Real.sqrt 2 ≤ Real.sqrt (normSq (vecSub f (basis4 2))) := by
      rw [← Real.sqrt_sq hinv_nn, hinv_sqrt2]
      exact Real.sqrt_le_sqrt hmax_sq
    exact h1.trans (le_max_left _ _)

/-- **Part (1–2) of the 2-Hop Separation Witness (`§VI.2`):**
1. Shared-prediction minimax lower bound: for every `f : Fin 4 → ℝ`,
   `1 / √2 ≤ max ‖f - e₂‖₂ ‖f - e₃‖₂` (specializing `twoHop_shared_observation_minimax`).
2. Fixed-query raw 1-hop `visibleDenseRetrieval` failure on BOTH episodes: with initial
   query `q₀ = e₀`, shared keys `twoHopKeys`, uniform priors `ω = 1`, and ANY `τ : ℝ`,
   `u > 0`, raw single-hop `visibleDenseRetrieval` has strictly positive normalizer,
   assigns identical mass to coordinates `2` and `3`, and incurs error `≥ 1 / √2` against
   `e₂` on Episode A AND against `e₃` on Episode B. (This characterizes raw 1-hop readout
   output directly rather than an unrestricted nonlinear post-decoder.) -/
theorem twoHop_singleHop_lower_bound :
    (∀ f : Fin 4 → ℝ,
      1 / Real.sqrt 2 ≤
        max (Real.sqrt (normSq (vecSub f (basis4 2))))
            (Real.sqrt (normSq (vecSub f (basis4 3))))) ∧
    (∀ (τ u : ℝ), 0 < u →
      let y1A := visibleDenseRetrieval Finset.univ u (fun _ => 1)
        (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) twoHopValsA
      let y1B := visibleDenseRetrieval Finset.univ u (fun _ => 1)
        (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) twoHopValsB
      0 < visibleDenseZ Finset.univ u (fun _ => 1)
        (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) ∧
      y1A 2 = y1A 3 ∧ y1B 2 = y1B 3 ∧
      1 / Real.sqrt 2 ≤ Real.sqrt (normSq (vecSub y1A (basis4 2))) ∧
      1 / Real.sqrt 2 ≤ Real.sqrt (normSq (vecSub y1B (basis4 3)))) := by
  have hinv_sqrt2 : (1 / Real.sqrt 2) ^ 2 = (1 : ℝ) / 2 := by
    rw [div_pow, one_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
  have hinv_nn : 0 ≤ 1 / Real.sqrt 2 := by positivity
  constructor
  · intro f
    exact twoHop_shared_observation_minimax (obsA := ()) (obsB := ()) (fun _ : Unit => f) rfl
  · intro τ u hu
    dsimp only
    have hdot2 : vecDot (basis4 0) (twoHopKeys 2) = 0 := by
      simp [vecDot, basis4, twoHopKeys]
    have hdot3 : vecDot (basis4 0) (twoHopKeys 3) = 0 := by
      simp [vecDot, basis4, twoHopKeys]
    have hyA23 :
        visibleDenseRetrieval Finset.univ u (fun _ => 1)
          (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) twoHopValsA 2 =
        visibleDenseRetrieval Finset.univ u (fun _ => 1)
          (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) twoHopValsA 3 := by
      simp [visibleDenseRetrieval, Fin.sum_univ_four, twoHopValsA, basis4, hdot2, hdot3]
    have hyB23 :
        visibleDenseRetrieval Finset.univ u (fun _ => 1)
          (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) twoHopValsB 2 =
        visibleDenseRetrieval Finset.univ u (fun _ => 1)
          (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) twoHopValsB 3 := by
      simp [visibleDenseRetrieval, Fin.sum_univ_four, twoHopValsB, basis4, hdot2, hdot3]
    have hge_of_tie : ∀ y : Fin 4 → ℝ, y 2 = y 3 →
        1 / Real.sqrt 2 ≤ Real.sqrt (normSq (vecSub y (basis4 2))) ∧
        1 / Real.sqrt 2 ≤ Real.sqrt (normSq (vecSub y (basis4 3))) := by
      intro y htie
      have hsq2 : (1 : ℝ) / 2 ≤ normSq (vecSub y (basis4 2)) := by
        simp only [normSq, vecSub, Fin.sum_univ_four, basis4]
        norm_num
        rw [htie]
        nlinarith [sq_nonneg (y 0), sq_nonneg (y 1), sq_nonneg (y 3 - 1 / 2)]
      have hsq3 : (1 : ℝ) / 2 ≤ normSq (vecSub y (basis4 3)) := by
        simp only [normSq, vecSub, Fin.sum_univ_four, basis4]
        norm_num
        rw [htie]
        nlinarith [sq_nonneg (y 0), sq_nonneg (y 1), sq_nonneg (y 3 - 1 / 2)]
      constructor
      · rw [← Real.sqrt_sq hinv_nn, hinv_sqrt2]; exact Real.sqrt_le_sqrt hsq2
      · rw [← Real.sqrt_sq hinv_nn, hinv_sqrt2]; exact Real.sqrt_le_sqrt hsq3
    have hZpos : 0 < visibleDenseZ Finset.univ u (fun _ => 1)
        (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) :=
      visibleDenseZ_pos Finset.univ hu (fun _ _ => by norm_num)
    exact ⟨hZpos, hyA23, hyB23, (hge_of_tie _ hyA23).1, (hge_of_tie _ hyB23).2⟩

/-- **Quantitative 2-Hop Iterative Convergence Rate (`§VI.2`):**
For EVERY inverse temperature `τ ≥ 3` (with `u = 1` and `q^{(2)} = y^{(1)}`), 2-hop
iterative `visibleDenseRetrieval` recovers BOTH Episode A (`e₂`) and Episode B (`e₃`)
with explicit quantitative Euclidean error `≤ 10 / τ`. -/
theorem twoHop_iterative_quantitative_rate {τ : ℝ} (hτ3 : 3 ≤ τ) :
    let y1A := visibleDenseRetrieval Finset.univ 1 (fun _ => 1)
      (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) twoHopValsA
    let y2A := visibleDenseRetrieval Finset.univ 1 (fun _ => 1)
      (fun j => τ * vecDot y1A (twoHopKeys j)) twoHopValsA
    let y1B := visibleDenseRetrieval Finset.univ 1 (fun _ => 1)
      (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) twoHopValsB
    let y2B := visibleDenseRetrieval Finset.univ 1 (fun _ => 1)
      (fun j => τ * vecDot y1B (twoHopKeys j)) twoHopValsB
    Real.sqrt (normSq (vecSub y2A (basis4 2))) ≤ 10 / τ ∧
    Real.sqrt (normSq (vecSub y2B (basis4 3))) ≤ 10 / τ := by
  have hτ_pos : 0 < τ := by linarith
  dsimp only
  have hdot0 : vecDot (basis4 0) (twoHopKeys 0) = 1 := by
    simp [vecDot, basis4, twoHopKeys]
  have hdot1 : vecDot (basis4 0) (twoHopKeys 1) = -1 := by
    simp [vecDot, basis4, twoHopKeys]
  have hdot2 : vecDot (basis4 0) (twoHopKeys 2) = 0 := by
    simp [vecDot, basis4, twoHopKeys]
  have hdot3 : vecDot (basis4 0) (twoHopKeys 3) = 0 := by
    simp [vecDot, basis4, twoHopKeys]
  set Z1 : ℝ := 3 + Real.exp τ + Real.exp (-τ)
  have hZ1_eq : visibleDenseZ Finset.univ 1 (fun _ => 1)
      (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) = Z1 := by
    simp only [visibleDenseZ, Fin.sum_univ_four, hdot0, hdot1, hdot2, hdot3,
      mul_one, mul_neg, mul_zero, one_mul, Real.exp_zero, Z1]
    ring
  have hZ1_pos : 0 < Z1 := by
    dsimp only [Z1]; linarith [Real.exp_pos τ, Real.exp_pos (-τ)]
  set α : ℝ := (Real.exp τ - Real.exp (-τ)) / Z1
  have hexp_ge6 : (6 : ℝ) ≤ Real.exp τ := by
    have h1 : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
    have h3 : (8 : ℝ) ≤ Real.exp 3 := by
      have heq : Real.exp (3 : ℝ) = Real.exp 1 * Real.exp 1 * Real.exp 1 := by
        rw [← Real.exp_add, ← Real.exp_add]; congr 1; norm_num
      rw [heq]
      nlinarith [Real.exp_pos (1 : ℝ)]
    have hmono : Real.exp 3 ≤ Real.exp τ := Real.exp_le_exp.mpr hτ3
    linarith
  have hexp_neg_le1 : Real.exp (-τ) ≤ 1 :=
    (Real.exp_le_exp.mpr (by linarith)).trans_eq Real.exp_zero
  have hα_ge : (1 : ℝ) / 2 ≤ α := by
    dsimp only [α, Z1]
    rw [div_le_div_iff₀ (by norm_num : (0 : ℝ) < 2) hZ1_pos]
    linarith
  have hτα_ge : τ / 2 ≤ τ * α := by nlinarith
  have hτα_pos : 0 < τ * α := by linarith
  have hexp_decay : Real.exp (-(τ * α)) ≤ 2 / τ := by
    have h1 : τ / 2 ≤ Real.exp (τ / 2) := by linarith [Real.add_one_le_exp (τ / 2)]
    have h2 : Real.exp (τ / 2) ≤ Real.exp (τ * α) := Real.exp_le_exp.mpr hτα_ge
    have h3 : τ / 2 ≤ Real.exp (τ * α) := h1.trans h2
    rw [Real.exp_neg]
    have h4 := inv_anti₀ (by linarith : (0 : ℝ) < τ / 2) h3
    have h5 : (τ / 2)⁻¹ = 2 / τ := by field_simp
    linarith
  set y1A := visibleDenseRetrieval Finset.univ 1 (fun _ => 1)
    (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) twoHopValsA
  set y1B := visibleDenseRetrieval Finset.univ 1 (fun _ => 1)
    (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) twoHopValsB
  have hy1A0 : y1A 0 = 0 := by
    dsimp only [y1A, visibleDenseRetrieval]
    rw [Fin.sum_univ_four]
    simp [twoHopValsA, basis4]
  have hy1A1 : y1A 1 = α := by
    dsimp only [y1A, visibleDenseRetrieval, α]
    rw [hZ1_eq, Fin.sum_univ_four, hdot0, hdot1]
    simp [twoHopValsA, basis4]
    ring
  have hy1B0 : y1B 0 = 0 := by
    dsimp only [y1B, visibleDenseRetrieval]
    rw [Fin.sum_univ_four]
    simp [twoHopValsB, basis4]
  have hy1B1 : y1B 1 = -α := by
    dsimp only [y1B, visibleDenseRetrieval, α]
    rw [hZ1_eq, Fin.sum_univ_four, hdot0, hdot1]
    simp [twoHopValsB, basis4]
    ring
  have hA_d0 : vecDot y1A (twoHopKeys 0) = 0 := by
    simp [vecDot, twoHopKeys, basis4, hy1A0]
  have hA_d1 : vecDot y1A (twoHopKeys 1) = 0 := by
    simp [vecDot, twoHopKeys, basis4, hy1A0]
  have hA_d2 : vecDot y1A (twoHopKeys 2) = α := by
    simp [vecDot, twoHopKeys, basis4, hy1A1]
  have hA_d3 : vecDot y1A (twoHopKeys 3) = -α := by
    simp [vecDot, twoHopKeys, basis4, hy1A1]
  have hB_d0 : vecDot y1B (twoHopKeys 0) = 0 := by
    simp [vecDot, twoHopKeys, basis4, hy1B0]
  have hB_d1 : vecDot y1B (twoHopKeys 1) = 0 := by
    simp [vecDot, twoHopKeys, basis4, hy1B0]
  have hB_d2 : vecDot y1B (twoHopKeys 2) = -α := by
    simp [vecDot, twoHopKeys, basis4, hy1B1]
  have hB_d3 : vecDot y1B (twoHopKeys 3) = α := by
    simp [vecDot, twoHopKeys, basis4, hy1B1]
  set Z2 : ℝ := 3 + Real.exp (τ * α) + Real.exp (-(τ * α))
  have hZ2_pos : 0 < Z2 := by
    dsimp only [Z2]; linarith [Real.exp_pos (τ * α), Real.exp_pos (-(τ * α))]
  have hZ2A : visibleDenseZ Finset.univ 1 (fun _ => 1)
      (fun j => τ * vecDot y1A (twoHopKeys j)) = Z2 := by
    simp only [visibleDenseZ, Fin.sum_univ_four, hA_d0, hA_d1, hA_d2, hA_d3,
      mul_zero, mul_neg, one_mul, Real.exp_zero, Z2]
    ring
  have hZ2B : visibleDenseZ Finset.univ 1 (fun _ => 1)
      (fun j => τ * vecDot y1B (twoHopKeys j)) = Z2 := by
    simp only [visibleDenseZ, Fin.sum_univ_four, hB_d0, hB_d1, hB_d2, hB_d3,
      mul_zero, mul_neg, one_mul, Real.exp_zero, Z2]
    ring
  have hres_sq :
      ((Real.exp (τ * α) / Z2 - 1) ^ 2 + (Real.exp (-(τ * α)) / Z2) ^ 2) ≤ (10 / τ) ^ 2 := by
    have hdiff : Real.exp (τ * α) / Z2 - 1 = -(3 + Real.exp (-(τ * α))) / Z2 := by
      have hne : Z2 ≠ 0 := ne_of_gt hZ2_pos
      field_simp [hne]
      dsimp only [Z2]
      ring
    have hneg_le1 : Real.exp (-(τ * α)) ≤ 1 :=
      (Real.exp_le_exp.mpr (by linarith)).trans_eq Real.exp_zero
    have hZ2_ge : Real.exp (τ * α) ≤ Z2 := by
      dsimp only [Z2]; linarith [Real.exp_pos (-(τ * α))]
    have hterm1 : (3 + Real.exp (-(τ * α))) / Z2 ≤ 4 * Real.exp (-(τ * α)) := by
      have hnum : 3 + Real.exp (-(τ * α)) ≤ 4 := by linarith
      calc (3 + Real.exp (-(τ * α))) / Z2
          ≤ 4 / Z2 := div_le_div_of_nonneg_right hnum (le_of_lt hZ2_pos)
        _ ≤ 4 / Real.exp (τ * α) :=
            div_le_div_of_nonneg_left (by norm_num) (Real.exp_pos _) hZ2_ge
        _ = 4 * Real.exp (-(τ * α)) := by rw [Real.exp_neg, div_eq_mul_inv]
    have hterm2 : Real.exp (-(τ * α)) / Z2 ≤ Real.exp (-(τ * α)) := by
      calc Real.exp (-(τ * α)) / Z2
          ≤ 1 / Z2 := div_le_div_of_nonneg_right hneg_le1 (le_of_lt hZ2_pos)
        _ ≤ 1 / Real.exp (τ * α) :=
            div_le_div_of_nonneg_left (by norm_num) (Real.exp_pos _) hZ2_ge
        _ = Real.exp (-(τ * α)) := by rw [Real.exp_neg, one_div]
    have h1nn : 0 ≤ (3 + Real.exp (-(τ * α))) / Z2 :=
      div_nonneg (by linarith [Real.exp_pos (-(τ * α))]) (le_of_lt hZ2_pos)
    have h2nn : 0 ≤ Real.exp (-(τ * α)) / Z2 :=
      div_nonneg (le_of_lt (Real.exp_pos _)) (le_of_lt hZ2_pos)
    have hs1 : ((3 + Real.exp (-(τ * α))) / Z2) ^ 2 ≤ (4 * Real.exp (-(τ * α))) ^ 2 :=
      pow_le_pow_left₀ h1nn hterm1 2
    have hs2 : (Real.exp (-(τ * α)) / Z2) ^ 2 ≤ (Real.exp (-(τ * α))) ^ 2 :=
      pow_le_pow_left₀ h2nn hterm2 2
    have h5 : 5 * Real.exp (-(τ * α)) ≤ 10 / τ := by
      have hmul5 := mul_le_mul_of_nonneg_left hexp_decay (by norm_num : (0 : ℝ) ≤ 5)
      have h10 : (5 : ℝ) * (2 / τ) = 10 / τ := by ring
      linarith
    have h5sq : (5 * Real.exp (-(τ * α))) ^ 2 ≤ (10 / τ) ^ 2 :=
      pow_le_pow_left₀ (by positivity) h5 2
    rw [hdiff]
    have hneg_sq : (-(3 + Real.exp (-(τ * α))) / Z2) ^ 2 = ((3 + Real.exp (-(τ * α))) / Z2) ^ 2 := by
      ring
    rw [hneg_sq]
    nlinarith [sq_nonneg (Real.exp (-(τ * α)))]
  set y2A := visibleDenseRetrieval Finset.univ 1 (fun _ => 1)
    (fun j => τ * vecDot y1A (twoHopKeys j)) twoHopValsA
  set y2B := visibleDenseRetrieval Finset.univ 1 (fun _ => 1)
    (fun j => τ * vecDot y1B (twoHopKeys j)) twoHopValsB
  have hnormA : normSq (vecSub y2A (basis4 2)) =
      (Real.exp (τ * α) / Z2 - 1) ^ 2 + (Real.exp (-(τ * α)) / Z2) ^ 2 := by
    have hyA0 : y2A 0 = 0 := by
      dsimp only [y2A, visibleDenseRetrieval]
      rw [Fin.sum_univ_four]
      simp [twoHopValsA, basis4]
    have hyA1 : y2A 1 = 0 := by
      dsimp only [y2A, visibleDenseRetrieval]
      rw [Fin.sum_univ_four, hA_d0, hA_d1]
      simp [twoHopValsA, basis4]
    have hyA2 : y2A 2 = Real.exp (τ * α) / Z2 := by
      dsimp only [y2A, visibleDenseRetrieval]
      rw [hZ2A, Fin.sum_univ_four, hA_d2]
      simp [twoHopValsA, basis4]
    have hyA3 : y2A 3 = Real.exp (-(τ * α)) / Z2 := by
      dsimp only [y2A, visibleDenseRetrieval]
      rw [hZ2A, Fin.sum_univ_four, hA_d3]
      simp [twoHopValsA, basis4]
    dsimp only [normSq, vecSub]
    rw [Fin.sum_univ_four, hyA0, hyA1, hyA2, hyA3]
    simp [basis4]
  have hnormB : normSq (vecSub y2B (basis4 3)) =
      (Real.exp (τ * α) / Z2 - 1) ^ 2 + (Real.exp (-(τ * α)) / Z2) ^ 2 := by
    have hyB0 : y2B 0 = 0 := by
      dsimp only [y2B, visibleDenseRetrieval]
      rw [Fin.sum_univ_four]
      simp [twoHopValsB, basis4]
    have hyB1 : y2B 1 = 0 := by
      dsimp only [y2B, visibleDenseRetrieval]
      rw [Fin.sum_univ_four, hB_d0, hB_d1]
      simp [twoHopValsB, basis4]
    have hyB2 : y2B 2 = Real.exp (-(τ * α)) / Z2 := by
      dsimp only [y2B, visibleDenseRetrieval]
      rw [hZ2B, Fin.sum_univ_four, hB_d2]
      simp [twoHopValsB, basis4]
    have hyB3 : y2B 3 = Real.exp (τ * α) / Z2 := by
      dsimp only [y2B, visibleDenseRetrieval]
      rw [hZ2B, Fin.sum_univ_four, hB_d3]
      simp [twoHopValsB, basis4]
    dsimp only [normSq, vecSub]
    rw [Fin.sum_univ_four, hyB0, hyB1, hyB2, hyB3]
    simp [basis4]
    ring
  constructor
  · rw [hnormA]
    exact Real.sqrt_le_iff.mpr ⟨by positivity, hres_sq⟩
  · rw [hnormB]
    exact Real.sqrt_le_iff.mpr ⟨by positivity, hres_sq⟩

/-- Part (3) of the 2-hop separation witness: existential arbitrary-precision corollary
(`∀ ε > 0, ∃ τ > 0`) derived directly from `twoHop_iterative_quantitative_rate`. -/
theorem twoHop_iterative_arbitrary_precision :
    ∀ ε : ℝ, 0 < ε → ∃ τ : ℝ, 0 < τ ∧
      let y1A := visibleDenseRetrieval Finset.univ 1 (fun _ => 1)
        (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) twoHopValsA
      let y2A := visibleDenseRetrieval Finset.univ 1 (fun _ => 1)
        (fun j => τ * vecDot y1A (twoHopKeys j)) twoHopValsA
      let y1B := visibleDenseRetrieval Finset.univ 1 (fun _ => 1)
        (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) twoHopValsB
      let y2B := visibleDenseRetrieval Finset.univ 1 (fun _ => 1)
        (fun j => τ * vecDot y1B (twoHopKeys j)) twoHopValsB
      Real.sqrt (normSq (vecSub y2A (basis4 2))) < ε ∧
      Real.sqrt (normSq (vecSub y2B (basis4 3))) < ε := by
  intro ε hε
  let τ : ℝ := max 3 (10 / ε + 1)
  have hτ3 : 3 ≤ τ := le_max_left _ _
  have hτ_big : 10 / ε + 1 ≤ τ := le_max_right _ _
  have hτ_pos : 0 < τ := by linarith
  have h10_lt : 10 / τ < ε := by
    rw [div_lt_iff₀ hτ_pos]
    have hmul : 10 / ε * ε < τ * ε := mul_lt_mul_of_pos_right (by linarith) hε
    have hcancel : 10 / ε * ε = 10 := div_mul_cancel₀ 10 (ne_of_gt hε)
    linarith
  have hrate := twoHop_iterative_quantitative_rate hτ3
  exact ⟨τ, hτ_pos, hrate.1.trans_lt h10_lt, hrate.2.trans_lt h10_lt⟩

/-- **2-Hop Expressivity Separation Witness (`twoHop_beats_singleHop_witness`, `§VI.2`):**
Combines the shared-prediction minimax lower bound (`twoHop_singleHop_lower_bound.1`), the
fixed-query raw 1-hop `visibleDenseRetrieval` lower bound on both episodes
(`twoHop_singleHop_lower_bound.2`), and the existential 2-hop iterative arbitrary-precision
upper bound (`twoHop_iterative_arbitrary_precision`). -/
theorem twoHop_beats_singleHop_witness :
    (∀ f : Fin 4 → ℝ,
      1 / Real.sqrt 2 ≤
        max (Real.sqrt (normSq (vecSub f (basis4 2))))
            (Real.sqrt (normSq (vecSub f (basis4 3))))) ∧
    (∀ (τ u : ℝ), 0 < u →
      let y1A := visibleDenseRetrieval Finset.univ u (fun _ => 1)
        (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) twoHopValsA
      let y1B := visibleDenseRetrieval Finset.univ u (fun _ => 1)
        (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) twoHopValsB
      0 < visibleDenseZ Finset.univ u (fun _ => 1)
        (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) ∧
      y1A 2 = y1A 3 ∧ y1B 2 = y1B 3 ∧
      1 / Real.sqrt 2 ≤ Real.sqrt (normSq (vecSub y1A (basis4 2))) ∧
      1 / Real.sqrt 2 ≤ Real.sqrt (normSq (vecSub y1B (basis4 3)))) ∧
    (∀ ε : ℝ, 0 < ε → ∃ τ : ℝ, 0 < τ ∧
      let y1A := visibleDenseRetrieval Finset.univ 1 (fun _ => 1)
        (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) twoHopValsA
      let y2A := visibleDenseRetrieval Finset.univ 1 (fun _ => 1)
        (fun j => τ * vecDot y1A (twoHopKeys j)) twoHopValsA
      let y1B := visibleDenseRetrieval Finset.univ 1 (fun _ => 1)
        (fun j => τ * vecDot (basis4 0) (twoHopKeys j)) twoHopValsB
      let y2B := visibleDenseRetrieval Finset.univ 1 (fun _ => 1)
        (fun j => τ * vecDot y1B (twoHopKeys j)) twoHopValsB
      Real.sqrt (normSq (vecSub y2A (basis4 2))) < ε ∧
      Real.sqrt (normSq (vecSub y2B (basis4 3))) < ε) :=
  ⟨twoHop_singleHop_lower_bound.1, twoHop_singleHop_lower_bound.2,
    twoHop_iterative_arbitrary_precision⟩

/-! ### Direct Query-Ball-to-Score-Radius Multi-Hop Retrieval Certificate -/

/-- Exact `cosh` unopened-page kernel proxy `a_c(q̃) = exp(m̃_c) · cosh(Δ_c)`
(formalizing the exact-real zero-order centroid proxy of `certify_query_ball_retrieval_head`
in `multihop_and_logit_certs_v67.py`). -/
noncomputable def queryBallProxy (m Δ : ℝ) : ℝ :=
  Real.exp m * Real.cosh Δ

/-- The `cosh` page proxy is strictly positive everywhere. -/
theorem queryBallProxy_pos (m Δ : ℝ) : 0 < queryBallProxy m Δ := by
  unfold queryBallProxy
  exact mul_pos (Real.exp_pos m) (Real.cosh_pos Δ)

/-- Elementary `exp x + exp (-x) ≥ 2` inequality. -/
theorem two_le_exp_add_exp_neg (x : ℝ) : (2 : ℝ) ≤ Real.exp x + Real.exp (-x) := by
  have hpos : 0 < Real.exp x := Real.exp_pos x
  have hsq : 0 ≤ (Real.exp x - 1) ^ 2 := sq_nonneg _
  rw [Real.exp_neg]
  have hmul : 2 * Real.exp x ≤ (Real.exp x + (Real.exp x)⁻¹) * Real.exp x := by
    have hinv : (Real.exp x)⁻¹ * Real.exp x = 1 := inv_mul_cancel₀ (ne_of_gt hpos)
    nlinarith
  exact le_of_mul_le_mul_right hmul hpos

/-- Monotonicity of `Real.cosh` on `[0, ∞)`: `0 ≤ Δ → 0 ≤ dq → cosh Δ ≤ cosh (Δ + dq)`. -/
theorem cosh_le_cosh_add {Δ dq : ℝ} (hΔ : 0 ≤ Δ) (hdq : 0 ≤ dq) :
    Real.cosh Δ ≤ Real.cosh (Δ + dq) := by
  rw [Real.cosh_eq, Real.cosh_eq]
  have h1 : Real.exp (-Δ - dq) ≤ Real.exp Δ := Real.exp_le_exp.mpr (by linarith)
  have h2 : 1 ≤ Real.exp dq := by simpa using Real.exp_le_exp.mpr hdq
  have hmul : (Real.exp Δ - Real.exp (-Δ - dq)) * (Real.exp dq - 1) ≥ 0 :=
    mul_nonneg (by linarith) (by linarith)
  have he1 : Real.exp (Δ + dq) = Real.exp Δ * Real.exp dq := Real.exp_add Δ dq
  have he2 : Real.exp (-(Δ + dq)) = Real.exp (-Δ - dq) := by congr 1; ring
  have he3 : Real.exp (-Δ - dq) * Real.exp dq = Real.exp (-Δ) := by
    rw [← Real.exp_add]; congr 1; ring
  rw [he1, he2]
  linarith

/-- **Exact Query-Ball Unopened Kernel Error Bound (`§VI.2`):**
Whenever `0 ≤ Δ`, `0 ≤ dq`, and `|s - m| ≤ Δ + dq`,
`|exp s - exp m * cosh Δ| ≤ exp m * (exp (Δ + dq) - cosh Δ)`. -/
theorem abs_exp_sub_queryBallProxy_le {s m Δ dq : ℝ}
    (hΔ : 0 ≤ Δ) (hdq : 0 ≤ dq) (hband : |s - m| ≤ Δ + dq) :
    |Real.exp s - queryBallProxy m Δ| ≤
      Real.exp m * (Real.exp (Δ + dq) - Real.cosh Δ) := by
  unfold queryBallProxy
  set x := s - m
  have hx : -(Δ + dq) ≤ x ∧ x ≤ Δ + dq := abs_le.mp hband
  have hs : Real.exp s = Real.exp m * Real.exp x := by
    rw [← Real.exp_add]; congr 1; dsimp only [x]; ring
  rw [hs, ← mul_sub, abs_mul, abs_of_pos (Real.exp_pos m)]
  refine mul_le_mul_of_nonneg_left ?_ (le_of_lt (Real.exp_pos m))
  rw [abs_le]
  have hhi : Real.exp x ≤ Real.exp (Δ + dq) := Real.exp_le_exp.mpr hx.2
  have hlo : Real.exp (-(Δ + dq)) ≤ Real.exp x := Real.exp_le_exp.mpr hx.1
  have hcosh : Real.cosh Δ ≤ Real.cosh (Δ + dq) := cosh_le_cosh_add hΔ hdq
  rw [Real.cosh_eq, Real.cosh_eq] at hcosh
  have h2cosh : 2 * Real.cosh Δ ≤ Real.exp (Δ + dq) + Real.exp (-(Δ + dq)) := by
    rw [Real.cosh_eq]
    linarith
  constructor <;> linarith

/-- **Exact Query-Ball Opened Kernel Perturbation Bound (`§VI.2`):**
Whenever `|s - sTilde| ≤ dq`, `|exp s - exp sTilde| ≤ exp sTilde * (exp dq - 1)`. -/
theorem abs_exp_sub_exp_le_of_abs_le {s sTilde dq : ℝ}
    (hband : |s - sTilde| ≤ dq) :
    |Real.exp s - Real.exp sTilde| ≤ Real.exp sTilde * (Real.exp dq - 1) := by
  set x := s - sTilde
  have hx : -dq ≤ x ∧ x ≤ dq := abs_le.mp hband
  have hs : Real.exp s = Real.exp sTilde * Real.exp x := by
    rw [← Real.exp_add]; congr 1; dsimp only [x]; ring
  rw [hs, ← mul_sub_one, abs_mul, abs_of_pos (Real.exp_pos sTilde)]
  refine mul_le_mul_of_nonneg_left ?_ (le_of_lt (Real.exp_pos sTilde))
  rw [abs_le]
  have hhi : Real.exp x ≤ Real.exp dq := Real.exp_le_exp.mpr hx.2
  have hlo : Real.exp (-dq) ≤ Real.exp x := Real.exp_le_exp.mpr hx.1
  have h2 := two_le_exp_add_exp_neg dq
  constructor <;> linarith

/-- Paged normalizer evaluated at approximate query `q̃` using exact opened pages and the
`cosh` ball proxy `exp(m̃_c) cosh(Δ_c)` on unopened pages. -/
noncomputable def queryBallPagedZ {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (u τ : ℝ) (qTilde : Fin dK → ℝ) (ω : ι → ℝ) (k : ι → Fin dK → ℝ) : ℝ :=
  u + (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot qTilde (k j)))
    + (∑ c ∈ pages \ opened,
        (pageOf c).W * queryBallProxy (pageCentroidScore τ qTilde (pageOf c))
          (τ * Real.sqrt (normSq qTilde) * (pageOf c).ballRadius))

/-- Paged retrieval output evaluated at approximate query `q̃` with exact opened pages and
`cosh` ball proxy on unopened pages. -/
noncomputable def queryBallPagedRetrieval {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (u τ : ℝ) (qTilde : Fin dK → ℝ) (ω : ι → ℝ) (k : ι → Fin dK → ℝ)
    (v : ι → Fin dV → ℝ) : Fin dV → ℝ :=
  fun r =>
    ((∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot qTilde (k j)) * v j r)
      + (∑ c ∈ pages \ opened,
          queryBallProxy (pageCentroidScore τ qTilde (pageOf c))
            (τ * Real.sqrt (normSq qTilde) * (pageOf c).ballRadius) * (pageOf c).vSum r))
    / queryBallPagedZ pages opened pageOf u τ qTilde ω k

/-- Conservative query-ball denominator lower bound `Z_lb^{ball}` shifted by `-τ ρ_q R_K`. -/
noncomputable def queryBallZLb {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (u τ : ℝ) (qTilde : Fin dK → ℝ) (ρ_q R_K : ℝ)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) : ℝ :=
  u + Real.exp (-(τ * ρ_q * R_K)) *
    ((∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot qTilde (k j)))
      + (∑ c ∈ pages \ opened, (pageOf c).W * Real.exp (pageCentroidScore τ qTilde (pageOf c))))

/-- Direct query-ball aggregate tail uncertainty `E_tail^{ball}` with inflated score radius
`Δ_c^{ball} = τ (‖q̃‖₂ R_c + ρ_q R_K)`. -/
noncomputable def queryBallTail {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (τ : ℝ) (qTilde : Fin dK → ℝ) (ρ_q R_K : ℝ)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) : ℝ :=
  (∑ c ∈ opened,
    (∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot qTilde (k j))) *
      (Real.exp (τ * ρ_q * R_K) - 1))
  + (∑ c ∈ pages \ opened,
    (pageOf c).W * Real.exp (pageCentroidScore τ qTilde (pageOf c)) *
      (Real.exp (τ * (Real.sqrt (normSq qTilde) * (pageOf c).ballRadius + ρ_q * R_K))
        - Real.cosh (τ * Real.sqrt (normSq qTilde) * (pageOf c).ballRadius)))

/-- Weighted centroid inherits the global key norm bound `‖k_j‖₂ ≤ R_K → ‖k̄_c‖₂ ≤ R_K`. -/
theorem page_kBar_normSq_le {ι : Type*} {dK dV : ℕ} {p : SemanticPage ι dK dV}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ} {R_K : ℝ}
    (hp : PageValid p ω k v) (hk : ∀ j ∈ p.members, normSq (k j) ≤ R_K ^ 2) :
    normSq p.kBar ≤ R_K ^ 2 := by
  have hW_ne : p.W ≠ 0 := ne_of_gt hp.W_pos
  have heq : normSq p.kBar = normSq (fun r => ∑ j ∈ p.members, ω j * k j r) / p.W ^ 2 := by
    unfold normSq
    have h1 : ∀ r : Fin dK, p.kBar r ^ 2 = (∑ j ∈ p.members, ω j * k j r) ^ 2 / p.W ^ 2 := by
      intro r
      have hkr : p.kBar r = (∑ j ∈ p.members, ω j * k j r) / p.W := by
        rw [← hp.kBar_eq r, mul_div_cancel_left₀ _ hW_ne]
      rw [hkr, div_pow]
    simp_rw [h1, div_eq_mul_inv, ← Finset.sum_mul]
  rw [heq, div_le_iff₀ (sq_pos_of_pos hp.W_pos)]
  have hw := weighted_sum_normSq_le p.members ω k R_K
    (fun j hj => le_of_lt (hp.prior_pos j hj)) hk
  rw [← hp.W_eq] at hw
  linarith

/-- Positive-tail convex-hull bound for `queryBallPagedRetrieval`: `‖y_hat(q̃)‖₂² ≤ M_v²`. -/
theorem queryBallPagedRetrieval_normSq_le {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV : ℕ} {R : Finset ι} {pages opened : Finset P} {pageOf : P → SemanticPage ι dK dV}
    {u τ M_v : ℝ} {qTilde : Fin dK → ℝ} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition R pages pageOf ω k v) (hsub : opened ⊆ pages)
    (hu : 0 < u) (hv : ∀ j ∈ R, normSq (v j) ≤ M_v ^ 2) :
    normSq (queryBallPagedRetrieval pages opened pageOf u τ qTilde ω k v) ≤ M_v ^ 2 := by
  let wHat : P → ι → ℝ := fun c j =>
    if c ∈ opened then ω j * Real.exp (τ * vecDot qTilde (k j))
    else ω j * queryBallProxy (pageCentroidScore τ qTilde (pageOf c))
      (τ * Real.sqrt (normSq qTilde) * (pageOf c).ballRadius)
  set Z := queryBallPagedZ pages opened pageOf u τ qTilde ω k
  have hZ_eq : Z = u + ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, wHat c j := by
    dsimp only [Z, queryBallPagedZ]
    have hsplit : ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, wHat c j =
        (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, wHat c j) +
        (∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, wHat c j) := by
      rw [← Finset.sum_sdiff hsub, add_comm]
    rw [hsplit]
    have h1 : ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, wHat c j =
        ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot qTilde (k j)) :=
      Finset.sum_congr rfl (fun c hc => Finset.sum_congr rfl (fun j _ => by simp [wHat, hc]))
    have h2 : ∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, wHat c j =
        ∑ c ∈ pages \ opened, (pageOf c).W *
          queryBallProxy (pageCentroidScore τ qTilde (pageOf c))
            (τ * Real.sqrt (normSq qTilde) * (pageOf c).ballRadius) := by
      refine Finset.sum_congr rfl (fun c hc => ?_)
      have hnot : c ∉ opened := (Finset.mem_sdiff.mp hc).2
      have hval := hpart.valid c (Finset.sdiff_subset hc)
      simp only [wHat, hnot, ↓reduceIte]
      rw [← Finset.sum_mul, ← hval.W_eq]
    rw [h1, h2]; ring
  have hw_nn : ∀ c ∈ pages, ∀ j ∈ (pageOf c).members, 0 ≤ wHat c j := by
    intro c hc j hj
    have hω := le_of_lt ((hpart.valid c hc).prior_pos j hj)
    dsimp only [wHat]
    split_ifs
    · exact mul_nonneg hω (le_of_lt (Real.exp_pos _))
    · exact mul_nonneg hω (le_of_lt (queryBallProxy_pos _ _))
  have hsum_nn : 0 ≤ ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, wHat c j :=
    Finset.sum_nonneg (fun c hc => Finset.sum_nonneg (fun j hj => hw_nn c hc j hj))
  have hZ_pos : 0 < Z := by linarith
  have hnum_eq : ∀ r : Fin dV,
      ((∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot qTilde (k j)) * v j r)
        + (∑ c ∈ pages \ opened,
            queryBallProxy (pageCentroidScore τ qTilde (pageOf c))
              (τ * Real.sqrt (normSq qTilde) * (pageOf c).ballRadius) * (pageOf c).vSum r)) =
      ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, wHat c j * v j r := by
    intro r
    have hsplit : ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, wHat c j * v j r =
        (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, wHat c j * v j r) +
        (∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, wHat c j * v j r) := by
      rw [← Finset.sum_sdiff hsub, add_comm]
    rw [hsplit]
    congr 1
    · exact Finset.sum_congr rfl (fun c hc => Finset.sum_congr rfl (fun j _ => by simp [wHat, hc]))
    · refine Finset.sum_congr rfl (fun c hc => ?_)
      have hnot : c ∉ opened := (Finset.mem_sdiff.mp hc).2
      have hval := hpart.valid c (Finset.sdiff_subset hc)
      rw [hval.vSum_eq r, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      simp only [wHat, hnot, ↓reduceIte]; ring
  let S : Finset (Sigma (fun _ : P => ι)) :=
    pages.sigma (fun c => (pageOf c).members)
  have hZ_sig : ∑ x ∈ S, wHat x.1 x.2 = ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, wHat c j :=
    Finset.sum_sigma _ _ _
  have hnum_sig : ∀ r : Fin dV,
      ∑ x ∈ S, wHat x.1 x.2 * v x.2 r =
        ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, wHat c j * v j r :=
    fun r => Finset.sum_sigma _ _ _
  have hv_sig : ∀ x ∈ S, normSq (v x.2) ≤ M_v ^ 2 := by
    intro x hx
    have ⟨hc, hj⟩ := Finset.mem_sigma.mp hx
    have hjR : x.2 ∈ R := by
      rw [← hpart.cover]
      exact Finset.mem_biUnion.mpr ⟨x.1, hc, hj⟩
    exact hv x.2 hjR
  have hw_sig : ∀ x ∈ S, 0 ≤ wHat x.1 x.2 := by
    intro x hx
    have ⟨hc, hj⟩ := Finset.mem_sigma.mp hx
    exact hw_nn x.1 hc x.2 hj
  have hbound := weighted_sum_normSq_le S (fun x => wHat x.1 x.2) (fun x => v x.2) M_v hw_sig hv_sig
  have heq : normSq (queryBallPagedRetrieval pages opened pageOf u τ qTilde ω k v) =
      normSq (fun r => ∑ x ∈ S, wHat x.1 x.2 * v x.2 r) / Z ^ 2 := by
    unfold normSq queryBallPagedRetrieval
    simp_rw [hnum_eq, ← hnum_sig, div_pow, div_eq_mul_inv, ← Finset.sum_mul]
    rfl
  rw [heq, div_le_iff₀ (sq_pos_of_pos hZ_pos)]
  have hWleZ : ∑ x ∈ S, wHat x.1 x.2 ≤ Z := by linarith
  calc normSq (fun r => ∑ x ∈ S, wHat x.1 x.2 * v x.2 r)
      ≤ (∑ x ∈ S, wHat x.1 x.2) ^ 2 * M_v ^ 2 := hbound
    _ ≤ Z ^ 2 * M_v ^ 2 :=
        mul_le_mul_of_nonneg_right
          (pow_le_pow_left₀ (by linarith) hWleZ 2) (sq_nonneg M_v)
    _ = M_v ^ 2 * Z ^ 2 := by ring

/-- **Direct Query-Ball-to-Score-Radius Multi-Hop Certificate (`queryBall_retrieval_cert`, `§VI.2`):**
Given exact query `q`, approximate query `q̃` with `‖q - q̃‖₂ ≤ ρ_q`, key norm bound `‖k_j‖₂ ≤ R_K`,
and value norm bound `‖v_j‖₂ ≤ M_v` in exact real arithmetic:
1. `0 < u ≤ Z_lb^{ball} ≤ Z_dense(q)`.
2. `0 ≤ E_tail^{ball}`.
3. Evaluating the zero-order `cosh` centroid proxy at `q̃` with inflated uncertainty radius
   `Δ_c^{ball} = τ (‖q̃‖₂ R_c + ρ_q R_K)` certifies exact Euclidean error
   `‖ŷ(q̃) - y_dense(q)‖₂ ≤ 2 M_v E_tail^{ball} / Z_lb^{ball}` AND `≤ 2 M_v` —
   WITHOUT multiplying by global `L_y = 2 τ M_v R_K`! -/
theorem queryBall_retrieval_cert {ι P : Type*} [DecidableEq ι] [DecidableEq P] {dK dV : ℕ}
    {R : Finset ι} {pages opened : Finset P} {pageOf : P → SemanticPage ι dK dV}
    {u τ ρ_q R_K M_v : ℝ} {q qTilde : Fin dK → ℝ}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition R pages pageOf ω k v) (hsub : opened ⊆ pages)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hρ : 0 ≤ ρ_q) (hRK : 0 ≤ R_K) (hMv : 0 ≤ M_v)
    (hq : Real.sqrt (normSq (vecSub q qTilde)) ≤ ρ_q)
    (hk : ∀ j ∈ R, normSq (k j) ≤ R_K ^ 2)
    (hv : ∀ j ∈ R, normSq (v j) ≤ M_v ^ 2) :
    (u ≤ queryBallZLb pages opened pageOf u τ qTilde ρ_q R_K ω k ∧
      queryBallZLb pages opened pageOf u τ qTilde ρ_q R_K ω k ≤
        visibleDenseZ R u ω (fun j => τ * vecDot q (k j))) ∧
    0 ≤ queryBallTail pages opened pageOf τ qTilde ρ_q R_K ω k ∧
    Real.sqrt (normSq (vecSub
      (queryBallPagedRetrieval pages opened pageOf u τ qTilde ω k v)
      (visibleDenseRetrieval R u ω (fun j => τ * vecDot q (k j)) v))) ≤
      2 * M_v * queryBallTail pages opened pageOf τ qTilde ρ_q R_K ω k /
        queryBallZLb pages opened pageOf u τ qTilde ρ_q R_K ω k ∧
    Real.sqrt (normSq (vecSub
      (queryBallPagedRetrieval pages opened pageOf u τ qTilde ω k v)
      (visibleDenseRetrieval R u ω (fun j => τ * vecDot q (k j)) v))) ≤ 2 * M_v := by
  set Zlb := queryBallZLb pages opened pageOf u τ qTilde ρ_q R_K ω k
  set Etail := queryBallTail pages opened pageOf τ qTilde ρ_q R_K ω k
  set yHat := queryBallPagedRetrieval pages opened pageOf u τ qTilde ω k v
  set yDense := visibleDenseRetrieval R u ω (fun j => τ * vecDot q (k j)) v
  set dq := τ * ρ_q * R_K
  have hdq_nn : 0 ≤ dq := mul_nonneg (mul_nonneg hτ hρ) hRK
  have hω_pos_R : ∀ j ∈ R, 0 < ω j := by
    intro j hj
    rw [← hpart.cover] at hj
    obtain ⟨c, hc, hjc⟩ := Finset.mem_biUnion.mp hj
    exact (hpart.valid c hc).prior_pos j hjc
  have hω_nn_R : ∀ j ∈ R, 0 ≤ ω j := fun j hj => le_of_lt (hω_pos_R j hj)
  have hscore_diff : ∀ j ∈ R, |τ * vecDot q (k j) - τ * vecDot qTilde (k j)| ≤ dq := by
    intro j hj
    have hfac : τ * vecDot q (k j) - τ * vecDot qTilde (k j) =
        τ * vecDot (vecSub q qTilde) (k j) := by
      unfold vecDot vecSub
      rw [← mul_sub, ← Finset.sum_sub_distrib]
      congr 1; exact Finset.sum_congr rfl (fun r _ => by ring)
    have hkj : Real.sqrt (normSq (k j)) ≤ R_K := Real.sqrt_le_iff.mpr ⟨hRK, hk j hj⟩
    rw [hfac, abs_mul, abs_of_nonneg hτ]
    calc τ * |vecDot (vecSub q qTilde) (k j)|
        ≤ τ * (Real.sqrt (normSq (vecSub q qTilde)) * Real.sqrt (normSq (k j))) :=
          mul_le_mul_of_nonneg_left (abs_vecDot_le_sqrt_normSq _ _) hτ
      _ ≤ τ * (ρ_q * R_K) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul hq hkj (Real.sqrt_nonneg _) hρ) hτ
      _ = dq := by dsimp only [dq]; ring
  have hm_diff : ∀ c ∈ pages,
      |pageCentroidScore τ q (pageOf c) - pageCentroidScore τ qTilde (pageOf c)| ≤ dq := by
    intro c hc
    have hval := hpart.valid c hc
    have hk_c : ∀ j ∈ (pageOf c).members, normSq (k j) ≤ R_K ^ 2 := by
      intro j hj
      exact hk j (by rw [← hpart.cover]; exact Finset.mem_biUnion.mpr ⟨c, hc, hj⟩)
    have hkBar_le : Real.sqrt (normSq (pageOf c).kBar) ≤ R_K :=
      Real.sqrt_le_iff.mpr ⟨hRK, page_kBar_normSq_le hval hk_c⟩
    have hfac : pageCentroidScore τ q (pageOf c) - pageCentroidScore τ qTilde (pageOf c) =
        τ * vecDot (vecSub q qTilde) (pageOf c).kBar := by
      unfold pageCentroidScore vecDot vecSub
      rw [← mul_sub, ← Finset.sum_sub_distrib]
      congr 1; exact Finset.sum_congr rfl (fun r _ => by ring)
    rw [hfac, abs_mul, abs_of_nonneg hτ]
    calc τ * |vecDot (vecSub q qTilde) (pageOf c).kBar|
        ≤ τ * (Real.sqrt (normSq (vecSub q qTilde)) * Real.sqrt (normSq (pageOf c).kBar)) :=
          mul_le_mul_of_nonneg_left (abs_vecDot_le_sqrt_normSq _ _) hτ
      _ ≤ τ * (ρ_q * R_K) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul hq hkBar_le (Real.sqrt_nonneg _) hρ) hτ
      _ = dq := by dsimp only [dq]; ring
  have hZlb_ge : u ≤ Zlb := by
    dsimp only [Zlb, queryBallZLb]
    have h1 : 0 ≤ ∑ c ∈ opened, ∑ j ∈ (pageOf c).members,
        ω j * Real.exp (τ * vecDot qTilde (k j)) :=
      Finset.sum_nonneg (fun c hc => Finset.sum_nonneg (fun j hj =>
        mul_nonneg (le_of_lt ((hpart.valid c (hsub hc)).prior_pos j hj))
          (le_of_lt (Real.exp_pos _))))
    have h2 : 0 ≤ ∑ c ∈ pages \ opened,
        (pageOf c).W * Real.exp (pageCentroidScore τ qTilde (pageOf c)) :=
      Finset.sum_nonneg (fun c hc =>
        mul_nonneg (le_of_lt (hpart.valid c (Finset.sdiff_subset hc)).W_pos)
          (le_of_lt (Real.exp_pos _)))
    have h3 : 0 ≤ Real.exp (-(τ * ρ_q * R_K)) *
        ((∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot qTilde (k j))) +
         (∑ c ∈ pages \ opened, (pageOf c).W * Real.exp (pageCentroidScore τ qTilde (pageOf c)))) :=
      mul_nonneg (le_of_lt (Real.exp_pos _)) (add_nonneg h1 h2)
    linarith
  have hZlb_pos : 0 < Zlb := lt_of_lt_of_le hu hZlb_ge
  have hZlb_le : Zlb ≤ visibleDenseZ R u ω (fun j => τ * vecDot q (k j)) := by
    dsimp only [Zlb, queryBallZLb, visibleDenseZ]
    have hbi : ∑ j ∈ R, ω j * Real.exp (τ * vecDot q (k j)) =
        ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) := by
      rw [← hpart.cover, Finset.sum_biUnion hpart.disjoint]
    have hsplit : ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) =
        (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j))) +
        (∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j))) := by
      rw [← Finset.sum_sdiff hsub, add_comm]
    have hopen_le :
        Real.exp (-dq) *
          (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot qTilde (k j))) ≤
        ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum (fun c hc => ?_)
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum (fun j hj => ?_)
      have hjR : j ∈ R := by
        rw [← hpart.cover]; exact Finset.mem_biUnion.mpr ⟨c, hsub hc, hj⟩
      have hlo : τ * vecDot qTilde (k j) - dq ≤ τ * vecDot q (k j) := by
        linarith [(abs_le.mp (hscore_diff j hjR)).1]
      have hexp : Real.exp (-dq) * Real.exp (τ * vecDot qTilde (k j)) ≤
          Real.exp (τ * vecDot q (k j)) := by
        rw [← Real.exp_add]
        exact Real.exp_le_exp.mpr (by linarith)
      have hωj := le_of_lt ((hpart.valid c (hsub hc)).prior_pos j hj)
      calc Real.exp (-dq) * (ω j * Real.exp (τ * vecDot qTilde (k j)))
          = ω j * (Real.exp (-dq) * Real.exp (τ * vecDot qTilde (k j))) := by ring
        _ ≤ ω j * Real.exp (τ * vecDot q (k j)) := mul_le_mul_of_nonneg_left hexp hωj
    have hunref_le :
        Real.exp (-dq) *
          (∑ c ∈ pages \ opened, (pageOf c).W * Real.exp (pageCentroidScore τ qTilde (pageOf c))) ≤
        ∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum (fun c hc => ?_)
      have hcP := Finset.sdiff_subset hc
      have hval := hpart.valid c hcP
      have hlo : pageCentroidScore τ qTilde (pageOf c) - dq ≤ pageCentroidScore τ q (pageOf c) := by
        linarith [(abs_le.mp (hm_diff c hcP)).1]
      have hexp : Real.exp (-dq) * Real.exp (pageCentroidScore τ qTilde (pageOf c)) ≤
          Real.exp (pageCentroidScore τ q (pageOf c)) := by
        rw [← Real.exp_add]
        exact Real.exp_le_exp.mpr (by linarith)
      calc Real.exp (-dq) * ((pageOf c).W * Real.exp (pageCentroidScore τ qTilde (pageOf c)))
          = (pageOf c).W * (Real.exp (-dq) * Real.exp (pageCentroidScore τ qTilde (pageOf c))) := by
              ring
        _ ≤ (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c)) :=
            mul_le_mul_of_nonneg_left hexp (le_of_lt hval.W_pos)
        _ ≤ ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) :=
            page_weighted_jensen_exp hval τ q
    rw [hbi, hsplit]
    have : Real.exp (-(τ * ρ_q * R_K)) = Real.exp (-dq) := rfl
    rw [this, mul_add]
    linarith
  let wHat : P → ι → ℝ := fun c j =>
    if c ∈ opened then ω j * Real.exp (τ * vecDot qTilde (k j))
    else ω j * queryBallProxy (pageCentroidScore τ qTilde (pageOf c))
      (τ * Real.sqrt (normSq qTilde) * (pageOf c).ballRadius)
  let S : Finset (Sigma (fun _ : P => ι)) := pages.sigma (fun c => (pageOf c).members)
  have hweight_diff_sum :
      ∑ x ∈ S, |ω x.2 * Real.exp (τ * vecDot q (k x.2)) - wHat x.1 x.2| ≤ Etail := by
    rw [Finset.sum_sigma]
    have hsplit : ∑ c ∈ pages, ∑ j ∈ (pageOf c).members,
          |ω j * Real.exp (τ * vecDot q (k j)) - wHat c j| =
        (∑ c ∈ opened, ∑ j ∈ (pageOf c).members,
          |ω j * Real.exp (τ * vecDot q (k j)) - wHat c j|) +
        (∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members,
          |ω j * Real.exp (τ * vecDot q (k j)) - wHat c j|) := by
      rw [← Finset.sum_sdiff hsub, add_comm]
    rw [hsplit]
    dsimp only [Etail, queryBallTail]
    refine add_le_add ?_ ?_
    · refine Finset.sum_le_sum (fun c hc => ?_)
      rw [Finset.sum_mul]
      refine Finset.sum_le_sum (fun j hj => ?_)
      have hjR : j ∈ R := by
        rw [← hpart.cover]; exact Finset.mem_biUnion.mpr ⟨c, hsub hc, hj⟩
      have hωj := le_of_lt ((hpart.valid c (hsub hc)).prior_pos j hj)
      simp only [wHat, hc, ↓reduceIte]
      rw [← mul_sub, abs_mul, abs_of_nonneg hωj, mul_assoc]
      exact mul_le_mul_of_nonneg_left
        (abs_exp_sub_exp_le_of_abs_le (hscore_diff j hjR)) hωj
    · refine Finset.sum_le_sum (fun c hc => ?_)
      have hnot : c ∉ opened := (Finset.mem_sdiff.mp hc).2
      have hcP := Finset.sdiff_subset hc
      have hval := hpart.valid c hcP
      set Δc := τ * Real.sqrt (normSq qTilde) * (pageOf c).ballRadius
      have hΔc_nn : 0 ≤ Δc := mul_nonneg (mul_nonneg hτ (Real.sqrt_nonneg _)) hval.R_nonneg
      have hΔ_eq : τ * (Real.sqrt (normSq qTilde) * (pageOf c).ballRadius + ρ_q * R_K) =
          Δc + dq := by
        dsimp only [Δc, dq]; ring
      rw [hΔ_eq, hval.W_eq, Finset.sum_mul, Finset.sum_mul]
      refine Finset.sum_le_sum (fun j hj => ?_)
      have hjR : j ∈ R := by
        rw [← hpart.cover]; exact Finset.mem_biUnion.mpr ⟨c, hcP, hj⟩
      have hωj := le_of_lt (hval.prior_pos j hj)
      have hball_qTilde : |τ * vecDot qTilde (k j) - pageCentroidScore τ qTilde (pageOf c)| ≤ Δc := by
        have hdiff : vecDot qTilde (k j) - vecDot qTilde (pageOf c).kBar =
            vecDot qTilde (vecSub (k j) (pageOf c).kBar) := by
          unfold vecDot vecSub
          rw [← Finset.sum_sub_distrib]
          exact Finset.sum_congr rfl (fun r _ => by ring)
        have hrad : Real.sqrt (normSq (vecSub (k j) (pageOf c).kBar)) ≤ (pageOf c).ballRadius :=
          Real.sqrt_le_iff.mpr ⟨hval.R_nonneg, hval.ball_cover j hj⟩
        have hfac : τ * vecDot qTilde (k j) - pageCentroidScore τ qTilde (pageOf c) =
            τ * vecDot qTilde (vecSub (k j) (pageOf c).kBar) := by
          unfold pageCentroidScore; rw [← mul_sub, hdiff]
        rw [hfac, abs_mul, abs_of_nonneg hτ]
        calc τ * |vecDot qTilde (vecSub (k j) (pageOf c).kBar)|
            ≤ τ * (Real.sqrt (normSq qTilde) * Real.sqrt (normSq (vecSub (k j) (pageOf c).kBar))) :=
              mul_le_mul_of_nonneg_left (abs_vecDot_le_sqrt_normSq _ _) hτ
          _ ≤ τ * (Real.sqrt (normSq qTilde) * (pageOf c).ballRadius) :=
              mul_le_mul_of_nonneg_left
                (mul_le_mul_of_nonneg_left hrad (Real.sqrt_nonneg _)) hτ
          _ = Δc := by dsimp only [Δc]; ring
      have hband : |τ * vecDot q (k j) - pageCentroidScore τ qTilde (pageOf c)| ≤ Δc + dq := by
        have htri : |τ * vecDot q (k j) - pageCentroidScore τ qTilde (pageOf c)| ≤
            |τ * vecDot q (k j) - τ * vecDot qTilde (k j)| +
            |τ * vecDot qTilde (k j) - pageCentroidScore τ qTilde (pageOf c)| := by
          have := abs_add_le (τ * vecDot q (k j) - τ * vecDot qTilde (k j))
            (τ * vecDot qTilde (k j) - pageCentroidScore τ qTilde (pageOf c))
          simpa [sub_add_sub_cancel] using this
        linarith [hscore_diff j hjR]
      simp only [wHat, hnot, ↓reduceIte]
      rw [← mul_sub, abs_mul, abs_of_nonneg hωj]
      have hmul_assoc_rhs :
          ω j * Real.exp (pageCentroidScore τ qTilde (pageOf c)) * (Real.exp (Δc + dq) - Real.cosh Δc) =
            ω j * (Real.exp (pageCentroidScore τ qTilde (pageOf c)) * (Real.exp (Δc + dq) - Real.cosh Δc)) := by
        ring
      rw [hmul_assoc_rhs]
      exact mul_le_mul_of_nonneg_left
        (abs_exp_sub_queryBallProxy_le hΔc_nn hdq_nn hband) hωj
  have hEtail_nn : 0 ≤ Etail :=
    le_trans (Finset.sum_nonneg (fun _ _ => abs_nonneg _)) hweight_diff_sum
  have hyHat_norm : normSq yHat ≤ M_v ^ 2 :=
    queryBallPagedRetrieval_normSq_le hpart hsub hu hv
  have hyDense_norm : normSq yDense ≤ M_v ^ 2 :=
    visibleDenseRetrieval_normSq_le R hu hω_nn_R hv
  have htriv : Real.sqrt (normSq (vecSub yHat yDense)) ≤ 2 * M_v :=
    Real.sqrt_le_iff.mpr ⟨by linarith, normSq_vecSub_le_four_sq hMv hyHat_norm hyDense_norm⟩
  set Zd := visibleDenseZ R u ω (fun j => τ * vecDot q (k j))
  have hZd_pos : 0 < Zd := lt_of_lt_of_le hZlb_pos hZlb_le
  set Zh := queryBallPagedZ pages opened pageOf u τ qTilde ω k
  have hZh_eq : Zh = u + ∑ x ∈ S, wHat x.1 x.2 := by
    rw [Finset.sum_sigma]
    dsimp only [Zh, queryBallPagedZ]
    have hsplit : ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, wHat c j =
        (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, wHat c j) +
        (∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, wHat c j) := by
      rw [← Finset.sum_sdiff hsub, add_comm]
    rw [hsplit]
    have h1 : ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, wHat c j =
        ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot qTilde (k j)) :=
      Finset.sum_congr rfl (fun c hc => Finset.sum_congr rfl (fun j _ => by simp [wHat, hc]))
    have h2 : ∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, wHat c j =
        ∑ c ∈ pages \ opened, (pageOf c).W *
          queryBallProxy (pageCentroidScore τ qTilde (pageOf c))
            (τ * Real.sqrt (normSq qTilde) * (pageOf c).ballRadius) := by
      refine Finset.sum_congr rfl (fun c hc => ?_)
      have hnot : c ∉ opened := (Finset.mem_sdiff.mp hc).2
      have hval := hpart.valid c (Finset.sdiff_subset hc)
      simp only [wHat, hnot, ↓reduceIte]
      rw [← Finset.sum_mul, ← hval.W_eq]
    rw [h1, h2]; ring
  have hZh_pos : 0 < Zh := by
    have hnn : 0 ≤ ∑ x ∈ S, wHat x.1 x.2 := by
      refine Finset.sum_nonneg (fun x hx => ?_)
      have ⟨hc, hj⟩ := Finset.mem_sigma.mp hx
      have hωj := le_of_lt ((hpart.valid x.1 hc).prior_pos x.2 hj)
      dsimp only [wHat]; split_ifs
      · exact mul_nonneg hωj (le_of_lt (Real.exp_pos _))
      · exact mul_nonneg hωj (le_of_lt (queryBallProxy_pos _ _))
    linarith
  have hZd_sig : Zd = u + ∑ x ∈ S, ω x.2 * Real.exp (τ * vecDot q (k x.2)) := by
    rw [Finset.sum_sigma]
    dsimp only [Zd, visibleDenseZ]
    rw [← hpart.cover, Finset.sum_biUnion hpart.disjoint]
  have hnum_d : ∀ r : Fin dV,
      Zd * yDense r = ∑ x ∈ S, ω x.2 * Real.exp (τ * vecDot q (k x.2)) * v x.2 r := by
    intro r
    dsimp only [yDense, visibleDenseRetrieval]
    rw [mul_div_cancel₀ _ (ne_of_gt hZd_pos), Finset.sum_sigma,
      ← hpart.cover, Finset.sum_biUnion hpart.disjoint]
  have hnum_h : ∀ r : Fin dV,
      Zh * yHat r = ∑ x ∈ S, wHat x.1 x.2 * v x.2 r := by
    intro r
    dsimp only [yHat, queryBallPagedRetrieval]
    rw [mul_div_cancel₀ _ (ne_of_gt hZh_pos), Finset.sum_sigma]
    have hsplit : ∑ c ∈ pages, ∑ j ∈ (pageOf c).members, wHat c j * v j r =
        (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, wHat c j * v j r) +
        (∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, wHat c j * v j r) := by
      rw [← Finset.sum_sdiff hsub, add_comm]
    rw [hsplit]
    congr 1
    · exact Finset.sum_congr rfl (fun c hc => Finset.sum_congr rfl (fun j _ => by simp [wHat, hc]))
    · refine Finset.sum_congr rfl (fun c hc => ?_)
      have hnot : c ∉ opened := (Finset.mem_sdiff.mp hc).2
      have hval := hpart.valid c (Finset.sdiff_subset hc)
      rw [hval.vSum_eq r, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      simp only [wHat, hnot, ↓reduceIte]; ring
  have herr_coord : ∀ r : Fin dV,
      Zd * (yDense r - yHat r) =
        ∑ x ∈ S, (ω x.2 * Real.exp (τ * vecDot q (k x.2)) - wHat x.1 x.2) *
          (v x.2 r - yHat r) := by
    intro r
    have h0 : ∑ x ∈ S, wHat x.1 x.2 * v x.2 r - (u + ∑ x ∈ S, wHat x.1 x.2) * yHat r = 0 := by
      rw [← hnum_h r, ← hZh_eq]; ring
    have h1 : ∑ x ∈ S, (ω x.2 * Real.exp (τ * vecDot q (k x.2)) - wHat x.1 x.2) *
          (v x.2 r - yHat r) =
        (∑ x ∈ S, ω x.2 * Real.exp (τ * vecDot q (k x.2)) * v x.2 r)
        - (∑ x ∈ S, ω x.2 * Real.exp (τ * vecDot q (k x.2))) * yHat r
        - (∑ x ∈ S, wHat x.1 x.2 * v x.2 r - (∑ x ∈ S, wHat x.1 x.2) * yHat r) := by
      simp_rw [sub_mul, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
    rw [h1, mul_sub, hnum_d r]
    have hZd_sub : ∑ x ∈ S, ω x.2 * Real.exp (τ * vecDot q (k x.2)) = Zd - u := by linarith
    rw [hZd_sub]
    linarith
  have hv_sub_yHat : ∀ x ∈ S, normSq (vecSub (v x.2) yHat) ≤ (2 * M_v) ^ 2 := by
    intro x hx
    have ⟨hc, hj⟩ := Finset.mem_sigma.mp hx
    have hjR : x.2 ∈ R := by
      rw [← hpart.cover]; exact Finset.mem_biUnion.mpr ⟨x.1, hc, hj⟩
    exact normSq_vecSub_le_four_sq hMv (hv x.2 hjR) hyHat_norm
  have hsum_sq := signed_weighted_sum_normSq_le S
    (fun x => ω x.2 * Real.exp (τ * vecDot q (k x.2)) - wHat x.1 x.2)
    (fun x => vecSub (v x.2) yHat) (2 * M_v) hv_sub_yHat
  have hlhs_eq : Zd ^ 2 * normSq (vecSub yHat yDense) =
      normSq (fun r => ∑ x ∈ S,
        (ω x.2 * Real.exp (τ * vecDot q (k x.2)) - wHat x.1 x.2) *
          vecSub (v x.2) yHat r) := by
    rw [normSq_vecSub_comm]
    unfold normSq vecSub
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun r _ => ?_)
    dsimp only
    rw [← herr_coord r]
    ring
  have hmain_sq : normSq (vecSub yHat yDense) ≤ (2 * M_v * Etail / Zlb) ^ 2 := by
    rw [div_pow, le_div_iff₀ (sq_pos_of_pos hZlb_pos)]
    have hZ_sq : Zlb ^ 2 ≤ Zd ^ 2 := pow_le_pow_left₀ (le_of_lt hZlb_pos) hZlb_le 2
    have hE_sq : (∑ x ∈ S, |ω x.2 * Real.exp (τ * vecDot q (k x.2)) - wHat x.1 x.2|) ^ 2 ≤
        Etail ^ 2 :=
      pow_le_pow_left₀ (Finset.sum_nonneg (fun _ _ => abs_nonneg _)) hweight_diff_sum 2
    calc normSq (vecSub yHat yDense) * Zlb ^ 2
        ≤ normSq (vecSub yHat yDense) * Zd ^ 2 :=
          mul_le_mul_of_nonneg_left hZ_sq (normSq_nonneg_v66 _)
      _ = Zd ^ 2 * normSq (vecSub yHat yDense) := by ring
      _ ≤ (∑ x ∈ S, |ω x.2 * Real.exp (τ * vecDot q (k x.2)) - wHat x.1 x.2|) ^ 2 * (2 * M_v) ^ 2 := by
          rw [hlhs_eq]; exact hsum_sq
      _ ≤ Etail ^ 2 * (2 * M_v) ^ 2 :=
          mul_le_mul_of_nonneg_right hE_sq (sq_nonneg _)
      _ = (2 * M_v * Etail) ^ 2 := by ring
  have hmain : Real.sqrt (normSq (vecSub yHat yDense)) ≤ 2 * M_v * Etail / Zlb :=
    Real.sqrt_le_iff.mpr ⟨div_nonneg (mul_nonneg (by linarith) hEtail_nn) (le_of_lt hZlb_pos),
      hmain_sq⟩
  exact ⟨⟨hZlb_ge, hZlb_le⟩, hEtail_nn, hmain, htriv⟩

/-- Full-open zero-query-error tail vanishing identity: `queryBallTail` vanishes identically
when `opened = pages` and `ρ_q = 0`. -/
theorem queryBallTail_fullOpen_zero {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (τ : ℝ) (q : Fin dK → ℝ) (R_K : ℝ) (ω : ι → ℝ) (k : ι → Fin dK → ℝ) :
    queryBallTail pages pages pageOf τ q 0 R_K ω k = 0 := by
  simp [queryBallTail]

/-- Direct full-open retrieval equality (no norm or temperature hypotheses needed):
when `opened = pages`, `queryBallPagedRetrieval` equals `visibleDenseRetrieval` identically
on any valid `PagePartition`. -/
theorem queryBallPagedRetrieval_fullOpen_eq {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV : ℕ} {R : Finset ι} {pages : Finset P} {pageOf : P → SemanticPage ι dK dV}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition R pages pageOf ω k v) (u τ : ℝ) (q : Fin dK → ℝ) :
    queryBallPagedRetrieval pages pages pageOf u τ q ω k v =
      visibleDenseRetrieval R u ω (fun j => τ * vecDot q (k j)) v := by
  funext r
  unfold queryBallPagedRetrieval queryBallPagedZ visibleDenseRetrieval visibleDenseZ
  rw [Finset.sdiff_self, Finset.sum_empty, Finset.sum_empty, add_zero, add_zero]
  rw [← hpart.cover, Finset.sum_biUnion hpart.disjoint, Finset.sum_biUnion hpart.disjoint]

/-! ### Multi-Hop Inductive Composition (`H` Hops) -/

/-- Exact multi-hop query sequence `q_ex^(s)` generated by iterative `visibleDenseRetrieval`
and per-hop refinement map `refine`. -/
noncomputable def multiHopExactQ {ι : Type*} {dK dV : ℕ}
    (q0 : Fin dK → ℝ) (refine : ℕ → (Fin dK → ℝ) → (Fin dV → ℝ) → (Fin dK → ℝ))
    (R : Finset ι) (u : ℝ) (τ : ℕ → ℝ) (ω : ι → ℝ)
    (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) : ℕ → (Fin dK → ℝ)
  | 0 => q0
  | s + 1 =>
      let q_s := multiHopExactQ q0 refine R u τ ω k v s
      let y_s := visibleDenseRetrieval R u ω (fun j => τ s * vecDot q_s (k j)) v
      refine s q_s y_s

/-- Exact multi-hop retrieval output `y_ex^(s)` at hop `s`. -/
noncomputable def multiHopExactY {ι : Type*} {dK dV : ℕ}
    (q0 : Fin dK → ℝ) (refine : ℕ → (Fin dK → ℝ) → (Fin dV → ℝ) → (Fin dK → ℝ))
    (R : Finset ι) (u : ℝ) (τ : ℕ → ℝ) (ω : ι → ℝ)
    (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) (s : ℕ) : Fin dV → ℝ :=
  visibleDenseRetrieval R u ω
    (fun j => τ s * vecDot (multiHopExactQ q0 refine R u τ ω k v s) (k j)) v

/-- Approximate multi-hop query sequence `q̃^(s)` generated by iterative `queryBallPagedRetrieval`. -/
noncomputable def multiHopApproxQ {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (q0 : Fin dK → ℝ) (refine : ℕ → (Fin dK → ℝ) → (Fin dV → ℝ) → (Fin dK → ℝ))
    (pages : Finset P) (opened : ℕ → Finset P) (pageOf : P → SemanticPage ι dK dV)
    (u : ℝ) (τ : ℕ → ℝ) (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) :
    ℕ → (Fin dK → ℝ)
  | 0 => q0
  | s + 1 =>
      let q_s := multiHopApproxQ q0 refine pages opened pageOf u τ ω k v s
      let y_s := queryBallPagedRetrieval pages (opened s) pageOf u (τ s) q_s ω k v
      refine s q_s y_s

/-- Approximate multi-hop retrieval output `ŷ^(s)` at hop `s`. -/
noncomputable def multiHopApproxY {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (q0 : Fin dK → ℝ) (refine : ℕ → (Fin dK → ℝ) → (Fin dV → ℝ) → (Fin dK → ℝ))
    (pages : Finset P) (opened : ℕ → Finset P) (pageOf : P → SemanticPage ι dK dV)
    (u : ℝ) (τ : ℕ → ℝ) (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ)
    (s : ℕ) : Fin dV → ℝ :=
  queryBallPagedRetrieval pages (opened s) pageOf u (τ s)
    (multiHopApproxQ q0 refine pages opened pageOf u τ ω k v s) ω k v

/-- Inductive multi-hop certified query radius `ρ_q^(s)` (`ρ_q^(0) = 0`,
`ρ_q^(s+1) = L_q(s) ρ_q^(s) + L_φ(s) ε_s`, where `ε_s` is capped by `2 M_v`;
specializes to `L_φ(s) ε_s` for anchored refinement `L_q = 0`). -/
noncomputable def multiHopCertRho {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (q0 : Fin dK → ℝ) (refine : ℕ → (Fin dK → ℝ) → (Fin dV → ℝ) → (Fin dK → ℝ))
    (pages : Finset P) (opened : ℕ → Finset P) (pageOf : P → SemanticPage ι dK dV)
    (u : ℝ) (τ : ℕ → ℝ) (R_K M_v : ℝ) (L_q L_φ : ℕ → ℝ)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) : ℕ → ℝ
  | 0 => 0
  | s + 1 =>
      let ρ_s := multiHopCertRho q0 refine pages opened pageOf u τ R_K M_v L_q L_φ ω k v s
      let q_s := multiHopApproxQ q0 refine pages opened pageOf u τ ω k v s
      let ε_s := min (2 * M_v)
        (2 * M_v * queryBallTail pages (opened s) pageOf (τ s) q_s ρ_s R_K ω k /
          queryBallZLb pages (opened s) pageOf u (τ s) q_s ρ_s R_K ω k)
      L_q s * ρ_s + L_φ s * ε_s

/-- Inductive multi-hop certified retrieval error `ε_s = min (2 M_v) (2 M_v E_tail / Z_lb)` at hop `s`. -/
noncomputable def multiHopCertEps {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (q0 : Fin dK → ℝ) (refine : ℕ → (Fin dK → ℝ) → (Fin dV → ℝ) → (Fin dK → ℝ))
    (pages : Finset P) (opened : ℕ → Finset P) (pageOf : P → SemanticPage ι dK dV)
    (u : ℝ) (τ : ℕ → ℝ) (R_K M_v : ℝ) (L_q L_φ : ℕ → ℝ)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) (s : ℕ) : ℝ :=
  let ρ_s := multiHopCertRho q0 refine pages opened pageOf u τ R_K M_v L_q L_φ ω k v s
  let q_s := multiHopApproxQ q0 refine pages opened pageOf u τ ω k v s
  min (2 * M_v)
    (2 * M_v * queryBallTail pages (opened s) pageOf (τ s) q_s ρ_s R_K ω k /
      queryBallZLb pages (opened s) pageOf u (τ s) q_s ρ_s R_K ω k)

/-- **Inductive `H`-Hop Query-Ball Certificate Composition (`multiHop_queryBall_composition`, `§VI.2`):**
For ANY hop count `s : ℕ`, if every per-hop refinement step satisfies a global Lipschitz
contract with constants `(L_q s, L_φ s)` (`L_q = 0` for anchored query state `ρ_{s+1} = L_φ s · ε_s`),
then:
1. `0 ≤ ρ_s` and `0 ≤ ε_s`,
2. `‖q_ex^(s) - q̃^(s)‖₂ ≤ ρ_s`,
3. `‖ŷ^(s) - y_ex^(s)‖₂ ≤ ε_s` (with `ε_s` capped by `2 M_v`). -/
theorem multiHop_queryBall_composition {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV : ℕ} {R : Finset ι} {pages : Finset P} {opened : ℕ → Finset P}
    {pageOf : P → SemanticPage ι dK dV}
    {u R_K M_v : ℝ} {τ L_q L_φ : ℕ → ℝ}
    {q0 : Fin dK → ℝ} {refine : ℕ → (Fin dK → ℝ) → (Fin dV → ℝ) → (Fin dK → ℝ)}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition R pages pageOf ω k v)
    (hsub : ∀ s : ℕ, opened s ⊆ pages)
    (hu : 0 < u) (hτ : ∀ s : ℕ, 0 ≤ τ s) (hRK : 0 ≤ R_K) (hMv : 0 ≤ M_v)
    (hLq : ∀ s : ℕ, 0 ≤ L_q s) (hLφ : ∀ s : ℕ, 0 ≤ L_φ s)
    (hk : ∀ j ∈ R, normSq (k j) ≤ R_K ^ 2)
    (hv : ∀ j ∈ R, normSq (v j) ≤ M_v ^ 2)
    (hrefine : ∀ (s : ℕ) (q1 q2 : Fin dK → ℝ) (y1 y2 : Fin dV → ℝ),
      Real.sqrt (normSq (vecSub (refine s q1 y1) (refine s q2 y2))) ≤
        L_q s * Real.sqrt (normSq (vecSub q1 q2)) +
          L_φ s * Real.sqrt (normSq (vecSub y1 y2))) :
    ∀ s : ℕ,
      let ρ_s := multiHopCertRho q0 refine pages opened pageOf u τ R_K M_v L_q L_φ ω k v s
      let ε_s := multiHopCertEps q0 refine pages opened pageOf u τ R_K M_v L_q L_φ ω k v s
      0 ≤ ρ_s ∧ 0 ≤ ε_s ∧
      Real.sqrt (normSq (vecSub
        (multiHopExactQ q0 refine R u τ ω k v s)
        (multiHopApproxQ q0 refine pages opened pageOf u τ ω k v s))) ≤ ρ_s ∧
      Real.sqrt (normSq (vecSub
        (multiHopApproxY q0 refine pages opened pageOf u τ ω k v s)
        (multiHopExactY q0 refine R u τ ω k v s))) ≤ ε_s := by
  intro s
  induction s with
  | zero =>
    have hq0 : Real.sqrt (normSq (vecSub q0 q0)) ≤ 0 := by
      have h0 : normSq (vecSub q0 q0) = 0 := by unfold normSq vecSub; simp
      rw [h0, Real.sqrt_zero]
    have hcert := queryBall_retrieval_cert hpart (hsub 0) hu (hτ 0) le_rfl hRK hMv hq0 hk hv
    have hε0_nn : 0 ≤ multiHopCertEps q0 refine pages opened pageOf u τ R_K M_v L_q L_φ ω k v 0 :=
      le_min (by linarith)
        (div_nonneg (mul_nonneg (by linarith) hcert.2.1) (lt_of_lt_of_le hu hcert.1.1).le)
    exact ⟨le_rfl, hε0_nn, hq0, le_min hcert.2.2.2 hcert.2.2.1⟩
  | succ s ih =>
    rcases ih with ⟨hρ_nn, hε_nn, hq_le, hy_le⟩
    set ρ_s := multiHopCertRho q0 refine pages opened pageOf u τ R_K M_v L_q L_φ ω k v s
    set ε_s := multiHopCertEps q0 refine pages opened pageOf u τ R_K M_v L_q L_φ ω k v s
    have hρ_succ_nn : 0 ≤ L_q s * ρ_s + L_φ s * ε_s :=
      add_nonneg (mul_nonneg (hLq s) hρ_nn) (mul_nonneg (hLφ s) hε_nn)
    have hy_comm :
        Real.sqrt (normSq (vecSub
          (multiHopExactY q0 refine R u τ ω k v s)
          (multiHopApproxY q0 refine pages opened pageOf u τ ω k v s))) ≤ ε_s := by
      rw [normSq_vecSub_comm]; exact hy_le
    have hq_succ_le :
        Real.sqrt (normSq (vecSub
          (multiHopExactQ q0 refine R u τ ω k v (s + 1))
          (multiHopApproxQ q0 refine pages opened pageOf u τ ω k v (s + 1)))) ≤
          L_q s * ρ_s + L_φ s * ε_s := by
      have hlip := hrefine s
        (multiHopExactQ q0 refine R u τ ω k v s)
        (multiHopApproxQ q0 refine pages opened pageOf u τ ω k v s)
        (multiHopExactY q0 refine R u τ ω k v s)
        (multiHopApproxY q0 refine pages opened pageOf u τ ω k v s)
      exact hlip.trans (add_le_add
        (mul_le_mul_of_nonneg_left hq_le (hLq s))
        (mul_le_mul_of_nonneg_left hy_comm (hLφ s)))
    have hcert := queryBall_retrieval_cert hpart (hsub (s + 1)) hu (hτ (s + 1))
      hρ_succ_nn hRK hMv hq_succ_le hk hv
    have hε_succ_nn :
        0 ≤ multiHopCertEps q0 refine pages opened pageOf u τ R_K M_v L_q L_φ ω k v (s + 1) :=
      le_min (by linarith)
        (div_nonneg (mul_nonneg (by linarith) hcert.2.1) (lt_of_lt_of_le hu hcert.1.1).le)
    exact ⟨hρ_succ_nn, hε_succ_nn, hq_succ_le, le_min hcert.2.2.2 hcert.2.2.1⟩

/-- Anchored query-state specialization (`L_q = 0`): `ρ_{s+1} = L_φ(s) · ε_s`. -/
theorem multiHop_queryBall_anchored_rho_eq {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (q0 : Fin dK → ℝ) (refine : ℕ → (Fin dK → ℝ) → (Fin dV → ℝ) → (Fin dK → ℝ))
    (pages : Finset P) (opened : ℕ → Finset P) (pageOf : P → SemanticPage ι dK dV)
    (u : ℝ) (τ : ℕ → ℝ) (R_K M_v : ℝ) (L_φ : ℕ → ℝ)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) (s : ℕ) :
    multiHopCertRho q0 refine pages opened pageOf u τ R_K M_v (fun _ => 0) L_φ ω k v (s + 1) =
      L_φ s * multiHopCertEps q0 refine pages opened pageOf u τ R_K M_v (fun _ => 0) L_φ ω k v s := by
  simp [multiHopCertRho, multiHopCertEps]

/-- **Exact Multi-Hop Zero-Error Recovery Under Full Page Opening (`§VI.2`):**
When every hop opens all pages (`∀ s, opened s = pages`) and `0 ≤ M_v`, WITHOUT requiring
any global Lipschitz assumption on `refine`, both the certified radii `(ρ_s, ε_s)` and the
actual multi-hop discrepancies vanish identically at every hop `s : ℕ`:
`ρ_s = 0`, `ε_s = 0`, `q̃^(s) = q_ex^(s)`, and `ŷ^(s) = y_ex^(s)`. -/
theorem multiHop_queryBall_fullOpen_exact {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV : ℕ} {R : Finset ι} {pages : Finset P} {opened : ℕ → Finset P}
    {pageOf : P → SemanticPage ι dK dV}
    {u R_K M_v : ℝ} {τ L_q L_φ : ℕ → ℝ}
    {q0 : Fin dK → ℝ} {refine : ℕ → (Fin dK → ℝ) → (Fin dV → ℝ) → (Fin dK → ℝ)}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition R pages pageOf ω k v)
    (hfull : ∀ s : ℕ, opened s = pages)
    (hMv : 0 ≤ M_v) :
    ∀ s : ℕ,
      multiHopCertRho q0 refine pages opened pageOf u τ R_K M_v L_q L_φ ω k v s = 0 ∧
      multiHopCertEps q0 refine pages opened pageOf u τ R_K M_v L_q L_φ ω k v s = 0 ∧
      multiHopApproxQ q0 refine pages opened pageOf u τ ω k v s =
        multiHopExactQ q0 refine R u τ ω k v s ∧
      multiHopApproxY q0 refine pages opened pageOf u τ ω k v s =
        multiHopExactY q0 refine R u τ ω k v s := by
  have hmin0 : min (2 * M_v) 0 = 0 := min_eq_right (by linarith)
  intro s
  induction s with
  | zero =>
    have hρ0 : multiHopCertRho q0 refine pages opened pageOf u τ R_K M_v L_q L_φ ω k v 0 = 0 := rfl
    have hε0 : multiHopCertEps q0 refine pages opened pageOf u τ R_K M_v L_q L_φ ω k v 0 = 0 := by
      unfold multiHopCertEps
      dsimp only
      rw [hρ0, hfull 0, queryBallTail_fullOpen_zero]
      simp [hmin0]
    have hy0 : multiHopApproxY q0 refine pages opened pageOf u τ ω k v 0 =
        multiHopExactY q0 refine R u τ ω k v 0 := by
      unfold multiHopApproxY multiHopExactY
      rw [hfull 0]
      exact queryBallPagedRetrieval_fullOpen_eq hpart u (τ 0) q0
    exact ⟨hρ0, hε0, rfl, hy0⟩
  | succ s ih =>
    rcases ih with ⟨hρs, hεs, hqs, hys⟩
    have hρ_succ :
        multiHopCertRho q0 refine pages opened pageOf u τ R_K M_v L_q L_φ ω k v (s + 1) = 0 := by
      change L_q s * multiHopCertRho q0 refine pages opened pageOf u τ R_K M_v L_q L_φ ω k v s +
          L_φ s * multiHopCertEps q0 refine pages opened pageOf u τ R_K M_v L_q L_φ ω k v s = 0
      rw [hρs, hεs]; ring
    have hε_succ :
        multiHopCertEps q0 refine pages opened pageOf u τ R_K M_v L_q L_φ ω k v (s + 1) = 0 := by
      unfold multiHopCertEps
      dsimp only
      rw [hρ_succ, hfull (s + 1), queryBallTail_fullOpen_zero]
      simp [hmin0]
    have hq_succ :
        multiHopApproxQ q0 refine pages opened pageOf u τ ω k v (s + 1) =
          multiHopExactQ q0 refine R u τ ω k v (s + 1) := by
      change refine s (multiHopApproxQ q0 refine pages opened pageOf u τ ω k v s)
          (multiHopApproxY q0 refine pages opened pageOf u τ ω k v s) =
        refine s (multiHopExactQ q0 refine R u τ ω k v s)
          (multiHopExactY q0 refine R u τ ω k v s)
      rw [hqs, hys]
    have hy_succ :
        multiHopApproxY q0 refine pages opened pageOf u τ ω k v (s + 1) =
          multiHopExactY q0 refine R u τ ω k v (s + 1) := by
      unfold multiHopApproxY multiHopExactY
      rw [hfull (s + 1), hq_succ]
      exact queryBallPagedRetrieval_fullOpen_eq hpart u (τ (s + 1)) _
    exact ⟨hρ_succ, hε_succ, hq_succ, hy_succ⟩

end MultiHopExpressivityAndQueryBall

/-!
## §VI.3 End-to-End Output-Logit, Cross-Entropy, Softmax TV & Pulled-Back Top-1 Preservation
-/
section OutputLogitAndTop1Certs

/-- Induced Euclidean operator-norm inequality for `A.mulVec x`:
`‖A x‖₂ ≤ opNormRect A · ‖x‖₂`. -/
theorem sqrt_normSq_mulVec_le_opNorm {m n : ℕ} (A : Rect m n) (x : Fin n → ℝ) :
    Real.sqrt (normSq (A.mulVec x)) ≤ opNormRect A * Real.sqrt (normSq x) := by
  let xv : Vec n := WithLp.toLp 2 x
  have h1 := opNormRect_mulVec_le A xv
  have hnx : ‖xv‖ = Real.sqrt (normSq x) := by
    have hsq : ‖xv‖ ^ 2 = normSq x := vec_norm_sq_eq_normSq xv
    rw [← Real.sqrt_sq (norm_nonneg xv), hsq]
  have hny : ‖A.toEuclideanLin xv‖ = Real.sqrt (normSq (A.mulVec x)) := by
    have hsq : ‖A.toEuclideanLin xv‖ ^ 2 = normSq (A.toEuclideanLin xv).ofLp :=
      vec_norm_sq_eq_normSq _
    have hof : (A.toEuclideanLin xv).ofLp = A.mulVec x := by
      funext i; exact toEuclideanLin_ofLp A xv i
    rw [← Real.sqrt_sq (norm_nonneg _), hsq, hof]
  rwa [hnx, hny] at h1

/-- **Transpose Spectral Norm Invariance (`§VI.3`):**
For any rectangular real matrix `A : Rect m n`, `opNormRect A.transpose = opNormRect A`. -/
theorem opNormRect_transpose {m n : ℕ} (A : Rect m n) :
    opNormRect A.transpose = opNormRect A := by
  have hle : ∀ {p q : ℕ} (B : Rect p q), opNormRect B.transpose ≤ opNormRect B := by
    intro p q B
    rw [opNormRect_le_iff (opNormRect_nonneg B)]
    intro y
    set x := B.transpose.toEuclideanLin y
    by_cases hx : ‖x‖ = 0
    · rw [hx]; exact mul_nonneg (opNormRect_nonneg B) (norm_nonneg y)
    · have hx_pos : 0 < ‖x‖ := lt_of_le_of_ne (norm_nonneg x) (Ne.symm hx)
      have hsq : ‖x‖ ^ 2 ≤ (opNormRect B * ‖y‖) * ‖x‖ := by
        calc ‖x‖ ^ 2
            = inner ℝ x x := (real_inner_self_eq_norm_sq x).symm
          _ = inner ℝ (B.toEuclideanLin x) y := (toEuclideanLin_adjoint B x y).symm
          _ ≤ ‖B.toEuclideanLin x‖ * ‖y‖ := real_inner_le_norm _ _
          _ ≤ (opNormRect B * ‖x‖) * ‖y‖ :=
              mul_le_mul_of_nonneg_right (opNormRect_mulVec_le B x) (norm_nonneg y)
          _ = (opNormRect B * ‖y‖) * ‖x‖ := by ring
      have hsq' : ‖x‖ * ‖x‖ ≤ (opNormRect B * ‖y‖) * ‖x‖ := by linarith [sq ‖x‖]
      exact le_of_mul_le_mul_right hsq' hx_pos
  exact le_antisymm (hle A) (by simpa using hle A.transpose)

/-- Pre-activation of residual semantic fusion `a(r) = W_in_h h + W_in_r r + b_in`. -/
def fusionPreAct {dH dR dF : ℕ} (W_in_h : Rect dF dH) (W_in_r : Rect dF dR)
    (b_in : Fin dF → ℝ) (h : Fin dH → ℝ) (r : Fin dR → ℝ) : Fin dF → ℝ :=
  fun j => (W_in_h.mulVec h) j + (W_in_r.mulVec r) j + b_in j

/-- Residual semantic fusion hidden state `h_fused(r) = h + W_out · σ(W_in_h h + W_in_r r + b_in)`. -/
def fusionHidden {dH dR dF : ℕ} (W_in_h : Rect dF dH) (W_in_r : Rect dF dR)
    (b_in : Fin dF → ℝ) (W_out : Rect dH dF) (σ : ℝ → ℝ)
    (h : Fin dH → ℝ) (r : Fin dR → ℝ) : Fin dH → ℝ :=
  fun i => h i + (W_out.mulVec (fun j => σ (fusionPreAct W_in_h W_in_r b_in h r j))) i

/-- Affine LM-head logits `z = W_head h_fused + b_head`. -/
def lmLogits {V dH : ℕ} (W_head : Rect V dH) (b_head : Fin V → ℝ)
    (h_fused : Fin dH → ℝ) : Fin V → ℝ :=
  fun v => (W_head.mulVec h_fused) v + b_head v

/-- **Pulled-Back Paired Row-Norm + Local Activation Interval Certificate
(`pulledBack_fusion_logit_pair_cert`, `§VI.3`):**
For exact-real residual fusion `h_fused(r) = h + W_out · σ(W_in_h h + W_in_r r + b_in)`,
LM-head rows `W_head`, token pair `(a, b)`, and pulled-back sensitivity vector
`u = W_outᵀ (w_a - w_b)` (`OutputLogitCertifier` in `multihop_and_logit_certs_v67.py`):
Given `‖r - r̃‖₂ ≤ ε_r` (`0 ≤ ε_r`) and per-neuron local activation secant bounds
`0 ≤ L_j ≤ L_max` valid on the certified pre-activation intervals
`|x - ã_j| ≤ ‖(W_in_r)_j‖₂ ε_r`:
1. Every exact pre-activation lies in its certified interval: `|a_j - ã_j| ≤ ‖(W_in_r)_j‖₂ ε_r`.
2. Exact pullback identity:
   `(z_a - z_b) - (z̃_a - z̃_b) = ∑_j u_j (σ(a_j) - σ(ã_j))`.
3. Local `ℓ₁`-interval bound:
   `|(z_a - z_b) - (z̃_a - z̃_b)| ≤ (∑_j |u_j| L_j ‖(W_in_r)_j‖₂) ε_r`.
4. Pulled-back `ℓ₂` bound:
   `|(z_a - z_b) - (z̃_a - z̃_b)| ≤ ‖u ⊙ L‖₂ · opNormRect(W_in_r) · ε_r`.
5. Combining both via `min` dominates (`≤`) the naive global spectral bound
   `‖w_a - w_b‖₂ · opNormRect(W_out) · L_max · opNormRect(W_in_r) · ε_r` (via `B₂ ≤ B_naive`). -/
theorem pulledBack_fusion_logit_pair_cert {V dH dR dF : ℕ}
    (W_in_h : Rect dF dH) (W_in_r : Rect dF dR) (b_in : Fin dF → ℝ)
    (W_out : Rect dH dF) (W_head : Rect V dH) (b_head : Fin V → ℝ)
    (σ : ℝ → ℝ) (h : Fin dH → ℝ) (r rTilde : Fin dR → ℝ)
    (a b : Fin V) (ε_r L_max : ℝ) (L : Fin dF → ℝ)
    (hε : 0 ≤ ε_r)
    (hL_nn : ∀ j : Fin dF, 0 ≤ L j)
    (hL_max : 0 ≤ L_max)
    (hL_le : ∀ j : Fin dF, L j ≤ L_max)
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
    let wDiff : Fin dH → ℝ := fun i => W_head a i - W_head b i
    let u : Fin dF → ℝ := W_out.transpose.mulVec wDiff
    let boundL1 := (∑ j : Fin dF, |u j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r
    let boundL2 := Real.sqrt (normSq (fun j => u j * L j)) * opNormRect W_in_r * ε_r
    let boundNaive :=
      Real.sqrt (normSq wDiff) * opNormRect W_out * L_max * opNormRect W_in_r * ε_r
    (∀ j : Fin dF, |pre j - preTilde j| ≤ Real.sqrt (normSq (fun c => W_in_r j c)) * ε_r) ∧
    (z a - z b) - (zTilde a - zTilde b) = ∑ j : Fin dF, u j * (σ (pre j) - σ (preTilde j)) ∧
    |(z a - z b) - (zTilde a - zTilde b)| ≤ boundL1 ∧
    |(z a - z b) - (zTilde a - zTilde b)| ≤ boundL2 ∧
    min boundL1 boundL2 ≤ boundNaive := by
  intro pre preTilde z zTilde wDiff u boundL1 boundL2 boundNaive
  have hpre_diff : ∀ j : Fin dF, pre j - preTilde j = (W_in_r.mulVec (vecSub r rTilde)) j := by
    intro j
    dsimp only [pre, preTilde, fusionPreAct]
    simp only [Matrix.mulVec, dotProduct, vecSub]
    have : (∑ c : Fin dR, W_in_r j c * r c) - (∑ c : Fin dR, W_in_r j c * rTilde c) =
        ∑ c : Fin dR, W_in_r j c * (r c - rTilde c) := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl (fun c _ => by ring)
    linarith
  have hinterval : ∀ j : Fin dF,
      |pre j - preTilde j| ≤ Real.sqrt (normSq (fun c => W_in_r j c)) * ε_r := by
    intro j
    rw [hpre_diff j]
    have hdot : (W_in_r.mulVec (vecSub r rTilde)) j = vecDot (fun c => W_in_r j c) (vecSub r rTilde) := rfl
    rw [hdot]
    exact (abs_vecDot_le_sqrt_normSq _ _).trans
      (mul_le_mul_of_nonneg_left hr (Real.sqrt_nonneg _))
  have hpull : (z a - z b) - (zTilde a - zTilde b) =
      ∑ j : Fin dF, u j * (σ (pre j) - σ (preTilde j)) := by
    dsimp only [z, zTilde, lmLogits, u, wDiff]
    simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply, fusionHidden]
    have hdiff_act :
        (∑ i : Fin dH, W_head a i * (h i + ∑ j : Fin dF, W_out i j * σ (pre j))) -
        (∑ i : Fin dH, W_head b i * (h i + ∑ j : Fin dF, W_out i j * σ (pre j))) -
        ((∑ i : Fin dH, W_head a i * (h i + ∑ j : Fin dF, W_out i j * σ (preTilde j))) -
         (∑ i : Fin dH, W_head b i * (h i + ∑ j : Fin dF, W_out i j * σ (preTilde j)))) =
        ∑ i : Fin dH, (W_head a i - W_head b i) *
          ∑ j : Fin dF, W_out i j * (σ (pre j) - σ (preTilde j)) := by
      rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      have hinner : (∑ j : Fin dF, W_out i j * σ (pre j)) -
          (∑ j : Fin dF, W_out i j * σ (preTilde j)) =
          ∑ j : Fin dF, W_out i j * (σ (pre j) - σ (preTilde j)) := by
        rw [← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl (fun j _ => by ring)
      rw [← hinner]
      ring
    have hbias_cancel :
        ((∑ i : Fin dH, W_head a i * (h i + ∑ j : Fin dF, W_out i j * σ (pre j))) + b_head a -
         ((∑ i : Fin dH, W_head b i * (h i + ∑ j : Fin dF, W_out i j * σ (pre j))) + b_head b)) -
        ((∑ i : Fin dH, W_head a i * (h i + ∑ j : Fin dF, W_out i j * σ (preTilde j))) + b_head a -
         ((∑ i : Fin dH, W_head b i * (h i + ∑ j : Fin dF, W_out i j * σ (preTilde j))) + b_head b)) =
        (∑ i : Fin dH, W_head a i * (h i + ∑ j : Fin dF, W_out i j * σ (pre j))) -
        (∑ i : Fin dH, W_head b i * (h i + ∑ j : Fin dF, W_out i j * σ (pre j))) -
        ((∑ i : Fin dH, W_head a i * (h i + ∑ j : Fin dF, W_out i j * σ (preTilde j))) -
         (∑ i : Fin dH, W_head b i * (h i + ∑ j : Fin dF, W_out i j * σ (preTilde j)))) := by
      ring
    rw [hbias_cancel, hdiff_act]
    calc ∑ i : Fin dH, (W_head a i - W_head b i) *
            ∑ j : Fin dF, W_out i j * (σ (pre j) - σ (preTilde j))
        = ∑ i : Fin dH, ∑ j : Fin dF,
            W_out i j * (W_head a i - W_head b i) * (σ (pre j) - σ (preTilde j)) := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl (fun j _ => by ring)
      _ = ∑ j : Fin dF, (∑ i : Fin dH, W_out i j * (W_head a i - W_head b i)) *
            (σ (pre j) - σ (preTilde j)) := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl (fun j _ => by rw [Finset.sum_mul])
  have hsum_abs : |(z a - z b) - (zTilde a - zTilde b)| ≤
      ∑ j : Fin dF, |u j| * L j * |pre j - preTilde j| := by
    rw [hpull]
    calc |∑ j : Fin dF, u j * (σ (pre j) - σ (preTilde j))|
        ≤ ∑ j : Fin dF, |u j * (σ (pre j) - σ (preTilde j))| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ j : Fin dF, |u j| * |σ (pre j) - σ (preTilde j)| :=
          Finset.sum_congr rfl (fun j _ => abs_mul _ _)
      _ ≤ ∑ j : Fin dF, |u j| * (L j * |pre j - preTilde j|) :=
          Finset.sum_le_sum (fun j _ =>
            mul_le_mul_of_nonneg_left (hσ j (pre j) (hinterval j)) (abs_nonneg _))
      _ = ∑ j : Fin dF, |u j| * L j * |pre j - preTilde j| :=
          Finset.sum_congr rfl (fun j _ => by ring)
  have hL1 : |(z a - z b) - (zTilde a - zTilde b)| ≤ boundL1 := by
    dsimp only [boundL1]
    rw [Finset.sum_mul]
    refine hsum_abs.trans (Finset.sum_le_sum (fun j _ => ?_))
    have hcoeff_nn : 0 ≤ |u j| * L j := mul_nonneg (abs_nonneg _) (hL_nn j)
    calc |u j| * L j * |pre j - preTilde j|
        ≤ |u j| * L j * (Real.sqrt (normSq (fun c => W_in_r j c)) * ε_r) :=
          mul_le_mul_of_nonneg_left (hinterval j) hcoeff_nn
      _ = |u j| * L j * Real.sqrt (normSq (fun c => W_in_r j c)) * ε_r := by ring
  have hL2 : |(z a - z b) - (zTilde a - zTilde b)| ≤ boundL2 := by
    dsimp only [boundL2]
    let v1 : Fin dF → ℝ := fun j => |u j| * L j
    let v2 : Fin dF → ℝ := fun j => |pre j - preTilde j|
    have hdot_le : ∑ j : Fin dF, v1 j * v2 j ≤
        Real.sqrt (normSq v1) * Real.sqrt (normSq v2) :=
      (le_abs_self _).trans (abs_vecDot_le_sqrt_normSq v1 v2)
    have hv1_eq : normSq v1 = normSq (fun j => u j * L j) := by
      unfold normSq
      refine Finset.sum_congr rfl (fun j _ => ?_)
      dsimp only [v1]
      rw [mul_pow, sq_abs, ← mul_pow]
    have hv2_eq : normSq v2 = normSq (W_in_r.mulVec (vecSub r rTilde)) := by
      unfold normSq
      refine Finset.sum_congr rfl (fun j _ => ?_)
      dsimp only [v2]
      rw [sq_abs, hpre_diff j]
    have hmv_le : Real.sqrt (normSq (W_in_r.mulVec (vecSub r rTilde))) ≤
        opNormRect W_in_r * ε_r :=
      (sqrt_normSq_mulVec_le_opNorm W_in_r (vecSub r rTilde)).trans
        (mul_le_mul_of_nonneg_left hr (opNormRect_nonneg W_in_r))
    calc |(z a - z b) - (zTilde a - zTilde b)|
        ≤ ∑ j : Fin dF, v1 j * v2 j := hsum_abs
      _ ≤ Real.sqrt (normSq v1) * Real.sqrt (normSq v2) := hdot_le
      _ = Real.sqrt (normSq (fun j => u j * L j)) *
            Real.sqrt (normSq (W_in_r.mulVec (vecSub r rTilde))) := by rw [hv1_eq, hv2_eq]
      _ ≤ Real.sqrt (normSq (fun j => u j * L j)) * (opNormRect W_in_r * ε_r) :=
          mul_le_mul_of_nonneg_left hmv_le (Real.sqrt_nonneg _)
      _ = Real.sqrt (normSq (fun j => u j * L j)) * opNormRect W_in_r * ε_r := by ring
  have hL2_le_naive : boundL2 ≤ boundNaive := by
    dsimp only [boundL2, boundNaive]
    have huL_sq : normSq (fun j => u j * L j) ≤ L_max ^ 2 * normSq u := by
      unfold normSq
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum (fun j _ => ?_)
      have hLj_sq : L j ^ 2 ≤ L_max ^ 2 := pow_le_pow_left₀ (hL_nn j) (hL_le j) 2
      have h1 : u j ^ 2 * L j ^ 2 ≤ u j ^ 2 * L_max ^ 2 :=
        mul_le_mul_of_nonneg_left hLj_sq (sq_nonneg _)
      linarith [mul_pow (u j) (L j) 2]
    have huL_le : Real.sqrt (normSq (fun j => u j * L j)) ≤ L_max * Real.sqrt (normSq u) := by
      calc Real.sqrt (normSq (fun j => u j * L j))
          ≤ Real.sqrt (L_max ^ 2 * normSq u) := Real.sqrt_le_sqrt huL_sq
        _ = Real.sqrt (L_max ^ 2) * Real.sqrt (normSq u) := Real.sqrt_mul (sq_nonneg L_max) _
        _ = L_max * Real.sqrt (normSq u) := by rw [Real.sqrt_sq hL_max]
    have hu_le : Real.sqrt (normSq u) ≤ opNormRect W_out * Real.sqrt (normSq wDiff) := by
      have h := sqrt_normSq_mulVec_le_opNorm W_out.transpose wDiff
      rwa [opNormRect_transpose] at h
    have hprod_le : Real.sqrt (normSq (fun j => u j * L j)) ≤
        Real.sqrt (normSq wDiff) * opNormRect W_out * L_max := by
      calc Real.sqrt (normSq (fun j => u j * L j))
          ≤ L_max * Real.sqrt (normSq u) := huL_le
        _ ≤ L_max * (opNormRect W_out * Real.sqrt (normSq wDiff)) :=
            mul_le_mul_of_nonneg_left hu_le hL_max
        _ = Real.sqrt (normSq wDiff) * opNormRect W_out * L_max := by ring
    have hfac_nn : 0 ≤ opNormRect W_in_r * ε_r := mul_nonneg (opNormRect_nonneg _) hε
    calc Real.sqrt (normSq (fun j => u j * L j)) * opNormRect W_in_r * ε_r
        = Real.sqrt (normSq (fun j => u j * L j)) * (opNormRect W_in_r * ε_r) := by ring
      _ ≤ (Real.sqrt (normSq wDiff) * opNormRect W_out * L_max) * (opNormRect W_in_r * ε_r) :=
          mul_le_mul_of_nonneg_right hprod_le hfac_nn
      _ = Real.sqrt (normSq wDiff) * opNormRect W_out * L_max * opNormRect W_in_r * ε_r := by ring
  exact ⟨hinterval, hpull, hL1, hL2, (min_le_right _ _).trans hL2_le_naive⟩

/-- **Concrete Strict-Improvement & Complementarity Witnesses (`§VI.3`):**
1. Diagonal `2×2` witness where `0 < B₁ (= 1/4) < B₂ (= 1/2) < B_naive (= 1)` (hence
   `min B₁ B₂ < B_naive` strictly and `B₁ < B₂` strictly).
2. Identity `2×2` witness where `B₂ (= √2) < B₁ (= 2)`.
Together, the two witnesses prove that neither `B₁` nor `B₂` dominates the other across all
regimes, so taking `min B₁ B₂` strictly improves on the losing constituent bound in each
regime and can strictly improve on the naive global spectral bound `B_naive`. -/
theorem pulledBack_strictly_beats_naive_witness :
    (∃ (W_out W_in_r : Rect 2 2) (wDiff L : Fin 2 → ℝ),
      let u := W_out.transpose.mulVec wDiff
      let boundL1 := ∑ j : Fin 2, |u j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))
      let boundL2 := Real.sqrt (normSq (fun j => u j * L j)) * opNormRect W_in_r
      let boundNaive := Real.sqrt (normSq wDiff) * opNormRect W_out * 1 * opNormRect W_in_r
      (∀ j : Fin 2, 0 ≤ L j ∧ L j ≤ 1) ∧
      0 < boundL1 ∧ boundL1 < boundL2 ∧ boundL2 < boundNaive) ∧
    (∃ (W_in_r : Rect 2 2) (u L : Fin 2 → ℝ),
      let boundL1 := ∑ j : Fin 2, |u j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))
      let boundL2 := Real.sqrt (normSq (fun j => u j * L j)) * opNormRect W_in_r
      (∀ j : Fin 2, 0 ≤ L j) ∧
      boundL2 < boundL1) := by
  constructor
  · let W_out : Rect 2 2 := 1
    let W_in_r : Rect 2 2 := Matrix.diagonal (fun i : Fin 2 => if i.val = 0 then (1 : ℝ) else 1 / 2)
    let wDiff : Fin 2 → ℝ := fun i => if i.val = 0 then 0 else 1
    let L : Fin 2 → ℝ := fun i => if i.val = 0 then 1 else 1 / 2
    have hWout_op : opNormRect W_out = 1 := opNormRect_one (by norm_num)
    have hWinr_op : opNormRect W_in_r = 1 := by
      apply le_antisymm
      · rw [opNormRect_le_iff (by norm_num : (0 : ℝ) ≤ 1)]
        intro x
        rw [one_mul]
        have hsq : ‖W_in_r.toEuclideanLin x‖ ^ 2 ≤ ‖x‖ ^ 2 := by
          rw [vec_norm_sq_eq_normSq, vec_norm_sq_eq_normSq]
          have h0 : (W_in_r.toEuclideanLin x).ofLp 0 = x.ofLp 0 := by
            rw [toEuclideanLin_ofLp]; simp [W_in_r, Matrix.mulVec_diagonal]
          have h1 : (W_in_r.toEuclideanLin x).ofLp 1 = (1 / 2) * x.ofLp 1 := by
            rw [toEuclideanLin_ofLp]; simp [W_in_r, Matrix.mulVec_diagonal]
          simp only [normSq, Fin.sum_univ_two, h0, h1]
          nlinarith [sq_nonneg (x.ofLp 1)]
        have hle := Real.sqrt_le_sqrt hsq
        rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (norm_nonneg _)] at hle
      · let e0 : Vec 2 := WithLp.toLp 2 (fun i : Fin 2 => if i.val = 0 then (1 : ℝ) else 0)
        have he0_norm : ‖e0‖ = 1 := by
          have hsq : ‖e0‖ ^ 2 = 1 := by
            rw [vec_norm_sq_eq_normSq]
            simp [normSq, e0]
          rw [← Real.sqrt_sq (norm_nonneg e0), hsq, Real.sqrt_one]
        have hAe0 : ‖W_in_r.toEuclideanLin e0‖ = 1 := by
          have hsq : ‖W_in_r.toEuclideanLin e0‖ ^ 2 = 1 := by
            rw [vec_norm_sq_eq_normSq]
            have h0 : (W_in_r.toEuclideanLin e0).ofLp 0 = 1 := by
              rw [toEuclideanLin_ofLp]; simp [W_in_r, e0, Matrix.mulVec_diagonal]
            have h1 : (W_in_r.toEuclideanLin e0).ofLp 1 = 0 := by
              rw [toEuclideanLin_ofLp]; simp [W_in_r, e0, Matrix.mulVec_diagonal]
            unfold normSq
            rw [Fin.sum_univ_two, h0, h1]
            norm_num
          rw [← Real.sqrt_sq (norm_nonneg _), hsq, Real.sqrt_one]
        have h := opNormRect_mulVec_le W_in_r e0
        rw [hAe0, he0_norm, mul_one] at h
        exact h
    refine ⟨W_out, W_in_r, wDiff, L, ?_, ?_, ?_, ?_⟩
    · intro j
      fin_cases j
      · simp [L]
      · simp [L]; norm_num
    · have hu0 : (W_out.transpose.mulVec wDiff) 0 = 0 := by simp [W_out, wDiff]
      have hu1 : (W_out.transpose.mulVec wDiff) 1 = 1 := by simp [W_out, wDiff]
      have hr1 : Real.sqrt (normSq (fun c => W_in_r 1 c)) = 1 / 2 := by
        have hsq : normSq (fun c => W_in_r 1 c) = (1 / 2 : ℝ) ^ 2 := by
          simp [normSq, Fin.sum_univ_two, W_in_r]
        rw [hsq, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 1 / 2)]
      simp only [Fin.sum_univ_two, hu0, hu1, hr1, L]
      norm_num
    · have hu0 : (W_out.transpose.mulVec wDiff) 0 = 0 := by simp [W_out, wDiff]
      have hu1 : (W_out.transpose.mulVec wDiff) 1 = 1 := by simp [W_out, wDiff]
      have hr1 : Real.sqrt (normSq (fun c => W_in_r 1 c)) = 1 / 2 := by
        have hsq : normSq (fun c => W_in_r 1 c) = (1 / 2 : ℝ) ^ 2 := by
          simp [normSq, Fin.sum_univ_two, W_in_r]
        rw [hsq, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 1 / 2)]
      have huL : Real.sqrt (normSq (fun j => (W_out.transpose.mulVec wDiff) j * L j)) = 1 / 2 := by
        have hsq : normSq (fun j => (W_out.transpose.mulVec wDiff) j * L j) = (1 / 2 : ℝ) ^ 2 := by
          simp [normSq, Fin.sum_univ_two, hu0, hu1, L]
        rw [hsq, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 1 / 2)]
      simp only [Fin.sum_univ_two, hu0, hu1, hr1, L, hWinr_op]
      rw [show Real.sqrt (normSq (fun j : Fin 2 => (W_out.transpose.mulVec wDiff) j *
          (if j.val = 0 then (1 : ℝ) else 1 / 2))) = 1 / 2 from huL]
      norm_num
    · have hu0 : (W_out.transpose.mulVec wDiff) 0 = 0 := by simp [W_out, wDiff]
      have hu1 : (W_out.transpose.mulVec wDiff) 1 = 1 := by simp [W_out, wDiff]
      have huL : Real.sqrt (normSq (fun j => (W_out.transpose.mulVec wDiff) j * L j)) = 1 / 2 := by
        have hsq : normSq (fun j => (W_out.transpose.mulVec wDiff) j * L j) = (1 / 2 : ℝ) ^ 2 := by
          simp [normSq, Fin.sum_univ_two, hu0, hu1, L]
        rw [hsq, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 1 / 2)]
      have hw : Real.sqrt (normSq wDiff) = 1 := by
        simp [normSq, Fin.sum_univ_two, wDiff]
      rw [huL, hw, hWout_op, hWinr_op]
      norm_num
  · let W_in_r : Rect 2 2 := 1
    let u : Fin 2 → ℝ := fun _ => 1
    let L : Fin 2 → ℝ := fun _ => 1
    have hWinr_op : opNormRect W_in_r = 1 := opNormRect_one (by norm_num)
    refine ⟨W_in_r, u, L, fun _ => by norm_num, ?_⟩
    have hl1 : ∑ j : Fin 2, |u j| * L j * Real.sqrt (normSq (fun c => W_in_r j c)) = 2 := by
      simp [Fin.sum_univ_two, normSq, W_in_r, u, L]
      norm_num
    have hl2 : Real.sqrt (normSq (fun j => u j * L j)) * opNormRect W_in_r = Real.sqrt 2 := by
      rw [hWinr_op, mul_one]
      have hsq : normSq (fun j : Fin 2 => u j * L j) = 2 := by
        simp [normSq, u, L]
      rw [hsq]
    rw [hl1, hl2]
    have hlt : Real.sqrt 2 < Real.sqrt 4 := Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
    have h4 : Real.sqrt 4 = 2 := by
      rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 2)]
    linarith

/-- **Exact Top-1 Argmax Preservation Theorem (`output_logit_top1_preserved`, `§VI.3`):**
If every competing token `v ≠ vStar` has approximate margin strictly exceeding its certified
pairwise logit-difference error `ε_pair v < z̃ vStar - z̃ v`, then the exact unapproximated
dense logits `z` preserve the exact same unique strict top-1 argmax (`∀ v ≠ vStar, z v < z vStar`). -/
theorem output_logit_top1_preserved {V : ℕ} (z zTilde : Fin V → ℝ) (vStar : Fin V)
    (ε_pair : Fin V → ℝ)
    (hcert : ∀ v : Fin V, v ≠ vStar → |(z vStar - z v) - (zTilde vStar - zTilde v)| ≤ ε_pair v)
    (hmargin : ∀ v : Fin V, v ≠ vStar → ε_pair v < zTilde vStar - zTilde v) :
    ∀ v : Fin V, v ≠ vStar → z v < z vStar := by
  intro v hv
  have hlo := (abs_le.mp (hcert v hv)).1
  have hm := hmargin v hv
  linarith

/-- Coarse `ℓ_∞` top-1 preservation corollary: `2 ε_logit < z̃ vStar - z̃ v` preserves unique
top-1 argmax under `∀ v, |z̃ v - z v| ≤ ε_logit`. -/
theorem output_logit_top1_preserved_linf {V : ℕ} (z zTilde : Fin V → ℝ) (vStar : Fin V)
    {ε_logit : ℝ}
    (hlinf : ∀ v : Fin V, |zTilde v - z v| ≤ ε_logit)
    (hmargin : ∀ v : Fin V, v ≠ vStar → 2 * ε_logit < zTilde vStar - zTilde v) :
    ∀ v : Fin V, v ≠ vStar → z v < z vStar := by
  refine output_logit_top1_preserved z zTilde vStar (fun _ => 2 * ε_logit) ?_ hmargin
  intro v _
  have h1 := abs_le.mp (hlinf vStar)
  have h2 := abs_le.mp (hlinf v)
  rw [abs_le]
  constructor <;> linarith

/-! ### LogSumExp, Cross-Entropy & Sharp Softmax `ℓ₁`/TV Certificates -/

/-- Exact log-sum-exp `log (∑_v exp (z v))` over vocabulary `Fin V`. -/
noncomputable def logSumExp {V : ℕ} (z : Fin V → ℝ) : ℝ :=
  Real.log (∑ v : Fin V, Real.exp (z v))

/-- Exact negative log-likelihood / cross-entropy loss `CE(z, y) = logSumExp z - z y`. -/
noncomputable def crossEntropy {V : ℕ} (z : Fin V → ℝ) (y : Fin V) : ℝ :=
  logSumExp z - z y

/-- Exact softmax probability vector `softmax(z)_v = exp (z v) / ∑_w exp (z w)`. -/
noncomputable def softmaxVec {V : ℕ} (z : Fin V → ℝ) : Fin V → ℝ :=
  fun v => Real.exp (z v) / ∑ w : Fin V, Real.exp (z w)

/-- Strict positivity of the softmax partition function when `0 < V`. -/
theorem sum_exp_pos {V : ℕ} (hV : 0 < V) (z : Fin V → ℝ) :
    0 < ∑ v : Fin V, Real.exp (z v) := by
  let v0 : Fin V := ⟨0, hV⟩
  exact Finset.sum_pos' (fun v _ => le_of_lt (Real.exp_pos (z v)))
    ⟨v0, Finset.mem_univ v0, Real.exp_pos (z v0)⟩

/-- Every softmax probability is strictly positive when `0 < V`. -/
theorem softmaxVec_pos {V : ℕ} (hV : 0 < V) (z : Fin V → ℝ) (v : Fin V) :
    0 < softmaxVec z v :=
  div_pos (Real.exp_pos (z v)) (sum_exp_pos hV z)

/-- Softmax probabilities sum to `1` when `0 < V`. -/
theorem sum_softmaxVec_eq_one {V : ℕ} (hV : 0 < V) (z : Fin V → ℝ) :
    ∑ v : Fin V, softmaxVec z v = 1 := by
  unfold softmaxVec
  rw [← Finset.sum_div, div_self (ne_of_gt (sum_exp_pos hV z))]

/-- Elementary hyperbolic identity `Real.tanh (x / 2) = (Real.exp x - 1) / (Real.exp x + 1)`. -/
theorem tanh_half_eq_exp_sub_one_div {x : ℝ} :
    Real.tanh (x / 2) = (Real.exp x - 1) / (Real.exp x + 1) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have he : Real.exp (x / 2) ≠ 0 := ne_of_gt (Real.exp_pos _)
  have hmul : Real.exp (x / 2) * Real.exp (x / 2) = Real.exp x := by
    rw [← Real.exp_add]; congr 1; ring
  have hinv : Real.exp (-(x / 2)) * Real.exp (x / 2) = 1 := by
    rw [← Real.exp_add]; simp
  have hpos : Real.exp (x / 2) + Real.exp (-(x / 2)) ≠ 0 :=
    ne_of_gt (add_pos (Real.exp_pos _) (Real.exp_pos _))
  have hpos2 : Real.exp x + 1 ≠ 0 := ne_of_gt (by linarith [Real.exp_pos x])
  rw [div_div_div_cancel_right₀ (by norm_num : (2 : ℝ) ≠ 0)]
  rw [div_eq_div_iff hpos hpos2]
  calc (Real.exp (x / 2) - Real.exp (-(x / 2))) * (Real.exp x + 1)
      = (Real.exp (x / 2) - Real.exp (-(x / 2))) *
          (Real.exp (x / 2) * Real.exp (x / 2) + Real.exp (-(x / 2)) * Real.exp (x / 2)) := by
        rw [hmul, hinv]
    _ = (Real.exp (x / 2) * Real.exp (x / 2) - Real.exp (-(x / 2)) * Real.exp (x / 2)) *
          (Real.exp (x / 2) + Real.exp (-(x / 2))) := by ring
    _ = (Real.exp x - 1) * (Real.exp (x / 2) + Real.exp (-(x / 2))) := by rw [hmul, hinv]

/-- **Sharp Uniform Softmax `ℓ₁` / TV Perturbation Theorem (`§VI.3`):**
For any nonempty vocabulary (`0 < V`) and uniform logit perturbation `∀ v, |z̃ v - z v| ≤ ε_logit`
(`0 ≤ ε_logit`), the exact `ℓ₁` distance satisfies the sharp bound
`∑_v |softmax(z̃)_v - softmax(z)_v| ≤ 2 * Real.tanh (ε_logit / 2)`
(equivalently total variation distance `d_TV(p̃, p) = (1/2) ‖p̃ - p‖₁ ≤ Real.tanh (ε_logit / 2)`). -/
theorem softmax_l1_le_two_tanh_half {V : ℕ} (hV : 0 < V)
    (z zTilde : Fin V → ℝ) {ε_logit : ℝ} (hε : 0 ≤ ε_logit)
    (hz : ∀ v : Fin V, |zTilde v - z v| ≤ ε_logit) :
    (∑ v : Fin V, |softmaxVec zTilde v - softmaxVec z v|) ≤ 2 * Real.tanh (ε_logit / 2) := by
  classical
  set S := ∑ v : Fin V, Real.exp (z v)
  set STilde := ∑ v : Fin V, Real.exp (zTilde v)
  have hS_pos : 0 < S := sum_exp_pos hV z
  have hST_pos : 0 < STilde := sum_exp_pos hV zTilde
  let A : Finset (Fin V) := Finset.univ.filter (fun v => softmaxVec z v ≤ softmaxVec zTilde v)
  let B : Finset (Fin V) := Finset.univ.filter (fun v => ¬ softmaxVec z v ≤ softmaxVec zTilde v)
  have hAB_disj : Disjoint A B :=
    Finset.disjoint_left.mpr (fun _ hvA hvB => (Finset.mem_filter.mp hvB).2 (Finset.mem_filter.mp hvA).2)
  have hAB_union : A ∪ B = Finset.univ := Finset.filter_union_filter_not_eq _ _
  -- Step 1: Scheffé identity `∑ |p̃ - p| = 2 * (∑_{v ∈ A} p̃ - ∑_{v ∈ A} p)`
  set P := ∑ v ∈ A, softmaxVec z v
  set PTilde := ∑ v ∈ A, softmaxVec zTilde v
  have hscheffe : ∑ v : Fin V, |softmaxVec zTilde v - softmaxVec z v| = 2 * (PTilde - P) := by
    have hsplit : ∑ v : Fin V, |softmaxVec zTilde v - softmaxVec z v| =
        (∑ v ∈ A, |softmaxVec zTilde v - softmaxVec z v|) +
        (∑ v ∈ B, |softmaxVec zTilde v - softmaxVec z v|) := by
      rw [← hAB_union, Finset.sum_union hAB_disj]
    have hA_eq : ∑ v ∈ A, |softmaxVec zTilde v - softmaxVec z v| = PTilde - P := by
      have hpt : ∀ v ∈ A, |softmaxVec zTilde v - softmaxVec z v| = softmaxVec zTilde v - softmaxVec z v := by
        intro v hv
        have hle := (Finset.mem_filter.mp hv).2
        exact abs_of_nonneg (sub_nonneg.mpr hle)
      rw [Finset.sum_congr rfl hpt, Finset.sum_sub_distrib]
    have hB_eq : ∑ v ∈ B, |softmaxVec zTilde v - softmaxVec z v| = PTilde - P := by
      have hpt : ∀ v ∈ B, |softmaxVec zTilde v - softmaxVec z v| = softmaxVec z v - softmaxVec zTilde v := by
        intro v hv
        have hlt : softmaxVec zTilde v < softmaxVec z v := lt_of_not_ge (Finset.mem_filter.mp hv).2
        rw [abs_of_neg (sub_neg.mpr hlt)]; ring
      have hsum_z : P + ∑ v ∈ B, softmaxVec z v = 1 := by
        rw [← Finset.sum_union hAB_disj, hAB_union]; exact sum_softmaxVec_eq_one hV z
      have hsum_zT : PTilde + ∑ v ∈ B, softmaxVec zTilde v = 1 := by
        rw [← Finset.sum_union hAB_disj, hAB_union]; exact sum_softmaxVec_eq_one hV zTilde
      rw [Finset.sum_congr rfl hpt, Finset.sum_sub_distrib]
      linarith
    rw [hsplit, hA_eq, hB_eq]; ring
  -- Step 2: Partition-sum ratio bound `PTilde ≤ c² P / (1 - P + c² P)` with `c = exp ε_logit ≥ 1`
  set c := Real.exp ε_logit
  have hc_ge1 : 1 ≤ c := by simpa [c] using Real.exp_le_exp.mpr hε
  have hc_pos : 0 < c := Real.exp_pos ε_logit
  set NA := ∑ v ∈ A, Real.exp (z v)
  set NB := ∑ v ∈ B, Real.exp (z v)
  set NAT := ∑ v ∈ A, Real.exp (zTilde v)
  set NBT := ∑ v ∈ B, Real.exp (zTilde v)
  have hS_split : NA + NB = S := by
    dsimp only [NA, NB, S]
    rw [← Finset.sum_union hAB_disj, hAB_union]
  have hST_split : NAT + NBT = STilde := by
    dsimp only [NAT, NBT, STilde]
    rw [← Finset.sum_union hAB_disj, hAB_union]
  have hNA_nn : 0 ≤ NA := Finset.sum_nonneg (fun _ _ => le_of_lt (Real.exp_pos _))
  have hNB_nn : 0 ≤ NB := Finset.sum_nonneg (fun _ _ => le_of_lt (Real.exp_pos _))
  have hNAT_nn : 0 ≤ NAT := Finset.sum_nonneg (fun _ _ => le_of_lt (Real.exp_pos _))
  have hNBT_nn : 0 ≤ NBT := Finset.sum_nonneg (fun _ _ => le_of_lt (Real.exp_pos _))
  have hNAT_le : NAT ≤ c * NA := by
    dsimp only [NAT, NA, c]
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun v _ => ?_)
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith [(abs_le.mp (hz v)).2])
  have hNBT_ge : c⁻¹ * NB ≤ NBT := by
    dsimp only [NBT, NB, c]
    rw [← Real.exp_neg, Finset.mul_sum]
    refine Finset.sum_le_sum (fun v _ => ?_)
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith [(abs_le.mp (hz v)).1])
  have hP_eq : P = NA / S := by
    dsimp only [P, NA, softmaxVec]; rw [← Finset.sum_div]
  have h1mP_eq : 1 - P = NB / S := by
    rw [hP_eq, ← hS_split]
    have hSne : NA + NB ≠ 0 := ne_of_gt (by linarith)
    field_simp [hSne]
    ring
  have hPT_eq : PTilde = NAT / STilde := by
    dsimp only [PTilde, NAT, softmaxVec]; rw [← Finset.sum_div]
  have hP_nn : 0 ≤ P := by rw [hP_eq]; exact div_nonneg hNA_nn (le_of_lt hS_pos)
  have h1mP_nn : 0 ≤ 1 - P := by rw [h1mP_eq]; exact div_nonneg hNB_nn (le_of_lt hS_pos)
  have hden_pos : 0 < 1 - P + c ^ 2 * P := by
    have hP_le1 : P ≤ 1 := by linarith
    have hc2 : 1 ≤ c ^ 2 := by nlinarith
    nlinarith
  have hPT_le : PTilde ≤ c ^ 2 * P / (1 - P + c ^ 2 * P) := by
    rw [hPT_eq, div_le_div_iff₀ hST_pos hden_pos]
    -- Show `NAT * (1 - P + c² P) ≤ c² * P * (NAT + NBT)` ↔ `NAT * (1 - P) ≤ c² * P * NBT`
    have hcross : NAT * NB ≤ c ^ 2 * NA * NBT := by
      have h1 : NAT * NB ≤ (c * NA) * NB := mul_le_mul_of_nonneg_right hNAT_le hNB_nn
      have h2 : c * (c⁻¹ * NB) = NB := by
        rw [← mul_assoc, mul_inv_cancel₀ (ne_of_gt hc_pos), one_mul]
      have h3 : (c * NA) * NB = (c ^ 2 * NA) * (c⁻¹ * NB) := by
        calc (c * NA) * NB = (c * NA) * (c * (c⁻¹ * NB)) := by rw [h2]
          _ = (c ^ 2 * NA) * (c⁻¹ * NB) := by ring
      have h4 : (c ^ 2 * NA) * (c⁻¹ * NB) ≤ (c ^ 2 * NA) * NBT :=
        mul_le_mul_of_nonneg_left hNBT_ge (mul_nonneg (sq_nonneg c) hNA_nn)
      exact h1.trans (h3.trans_le h4)
    have hcross_div : NAT * (1 - P) ≤ c ^ 2 * P * NBT := by
      rw [h1mP_eq, hP_eq]
      have h1 := div_le_div_of_nonneg_right hcross (le_of_lt hS_pos)
      have hL : NAT * (NB / S) = NAT * NB / S := by ring
      have hR : c ^ 2 * (NA / S) * NBT = c ^ 2 * NA * NBT / S := by ring
      rw [hL, hR]
      exact h1
    rw [← hST_split]
    nlinarith
  -- Step 3: Exact AM-GM identity `(1 - P + c² P) - (c + 1)² P (1 - P) = (c P - (1 - P))² ≥ 0`
  have hdiff_le : PTilde - P ≤ (c - 1) / (c + 1) := by
    have hsub : c ^ 2 * P / (1 - P + c ^ 2 * P) - P ≤ (c - 1) / (c + 1) := by
      have hnum_eq : c ^ 2 * P / (1 - P + c ^ 2 * P) - P =
          (c ^ 2 - 1) * P * (1 - P) / (1 - P + c ^ 2 * P) := by
        have hne : 1 - P + c ^ 2 * P ≠ 0 := ne_of_gt hden_pos
        field_simp [hne]
        ring
      rw [hnum_eq, div_le_div_iff₀ hden_pos (by linarith : 0 < c + 1)]
      have hsq : 0 ≤ (c * P - (1 - P)) ^ 2 := sq_nonneg _
      have hcm1 : 0 ≤ c - 1 := by linarith
      nlinarith
    linarith
  rw [hscheffe, tanh_half_eq_exp_sub_one_div]
  linarith

/-- **Exact Sharpness (Attainability) Witness for `2 * Real.tanh (ε / 2)` (`§VI.3`):**
For EVERY `ε ≥ 0`, the two-class logits `z = (0, ε)` and `z̃ = (ε, 0)` satisfy
`∀ v, |z̃ v - z v| ≤ ε` AND attain exact equality
`∑ v : Fin 2, |softmaxVec z̃ v - softmaxVec z v| = 2 * Real.tanh (ε / 2)`. -/
theorem softmax_l1_tanh_sharp_witness {ε : ℝ} (hε : 0 ≤ ε) :
    ∃ z zTilde : Fin 2 → ℝ,
      (∀ v : Fin 2, |zTilde v - z v| ≤ ε) ∧
      (∑ v : Fin 2, |softmaxVec zTilde v - softmaxVec z v|) = 2 * Real.tanh (ε / 2) := by
  let z : Fin 2 → ℝ := fun v => if v.val = 0 then 0 else ε
  let zTilde : Fin 2 → ℝ := fun v => if v.val = 0 then ε else 0
  refine ⟨z, zTilde, ?_, ?_⟩
  · intro v
    fin_cases v
    · simp [z, zTilde, abs_of_nonneg hε]
    · simp [z, zTilde, abs_of_nonneg hε]
  · set c := Real.exp ε
    have hc_ge1 : 1 ≤ c := by simpa [c] using Real.exp_le_exp.mpr hε
    have hc_pos : 0 < c := Real.exp_pos ε
    have hden_pos : 0 < 1 + c := by linarith
    have hSz : ∑ v : Fin 2, Real.exp (z v) = 1 + c := by
      simp [Fin.sum_univ_two, z, c]
    have hSzT : ∑ v : Fin 2, Real.exp (zTilde v) = c + 1 := by
      simp [Fin.sum_univ_two, zTilde, c]
    have hp0 : softmaxVec z 0 = 1 / (1 + c) := by
      unfold softmaxVec; rw [hSz]; simp [z]
    have hp1 : softmaxVec z 1 = c / (1 + c) := by
      unfold softmaxVec; rw [hSz]; simp [z, c]
    have hpT0 : softmaxVec zTilde 0 = c / (1 + c) := by
      unfold softmaxVec; rw [hSzT, add_comm]; simp [zTilde, c]
    have hpT1 : softmaxVec zTilde 1 = 1 / (1 + c) := by
      unfold softmaxVec; rw [hSzT, add_comm]; simp [zTilde]
    have hdiff_nn : 0 ≤ (c - 1) / (1 + c) := div_nonneg (by linarith) (le_of_lt hden_pos)
    have hd0 : softmaxVec zTilde 0 - softmaxVec z 0 = (c - 1) / (1 + c) := by
      rw [hpT0, hp0, sub_div]
    have hd1 : softmaxVec zTilde 1 - softmaxVec z 1 = -((c - 1) / (1 + c)) := by
      rw [hpT1, hp1, ← sub_div]
      ring
    rw [Fin.sum_univ_two, hd0, hd1, abs_neg, abs_of_nonneg hdiff_nn, tanh_half_eq_exp_sub_one_div]
    have hc_eq : c + 1 = 1 + c := add_comm c 1
    rw [← hc_eq]
    ring

/-- **Exact LogSumExp, Cross-Entropy & Sharp Softmax `ℓ₁`/TV Certificates
(`output_logit_ce_and_softmax_tv_cert`, `§VI.3`):**
For any nonempty vocabulary (`0 < V`) and uniform logit perturbation `∀ v, |z̃ v - z v| ≤ ε_logit`
(`0 ≤ ε_logit`):
1. **LogSumExp 1-Lipschitzness:** `|logSumExp z̃ - logSumExp z| ≤ ε_logit`.
2. **Cross-Entropy stability:** `∀ y : Fin V, |CE(z̃, y) - CE(z, y)| ≤ 2 ε_logit`.
3. **Sharp Softmax `ℓ₁` bound:** `∑_v |softmax(z̃)_v - softmax(z)_v| ≤ 2 * Real.tanh (ε_logit / 2)`
   (attained with equality on `V = 2` by `softmax_l1_tanh_sharp_witness`).
4. **Weaker exponential & simplex corollaries:**
   `≤ Real.exp (2 * ε_logit) - 1`, `≤ 2 * (Real.exp (2 * ε_logit) - 1)`, and `≤ 2`. -/
theorem output_logit_ce_and_softmax_tv_cert {V : ℕ} (hV : 0 < V)
    (z zTilde : Fin V → ℝ) {ε_logit : ℝ} (hε : 0 ≤ ε_logit)
    (hz : ∀ v : Fin V, |zTilde v - z v| ≤ ε_logit) :
    |logSumExp zTilde - logSumExp z| ≤ ε_logit ∧
    (∀ y : Fin V, |crossEntropy zTilde y - crossEntropy z y| ≤ 2 * ε_logit) ∧
    (∑ v : Fin V, |softmaxVec zTilde v - softmaxVec z v|) ≤ 2 * Real.tanh (ε_logit / 2) ∧
    (∑ v : Fin V, |softmaxVec zTilde v - softmaxVec z v|) ≤ Real.exp (2 * ε_logit) - 1 ∧
    (∑ v : Fin V, |softmaxVec zTilde v - softmaxVec z v|) ≤ 2 * (Real.exp (2 * ε_logit) - 1) ∧
    (∑ v : Fin V, |softmaxVec zTilde v - softmaxVec z v|) ≤ 2 := by
  set S := ∑ v : Fin V, Real.exp (z v)
  set STilde := ∑ v : Fin V, Real.exp (zTilde v)
  have hS_pos : 0 < S := sum_exp_pos hV z
  have hST_pos : 0 < STilde := sum_exp_pos hV zTilde
  have hexp_lo : ∀ v : Fin V, Real.exp (-ε_logit) * Real.exp (z v) ≤ Real.exp (zTilde v) := by
    intro v
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith [(abs_le.mp (hz v)).1])
  have hexp_hi : ∀ v : Fin V, Real.exp (zTilde v) ≤ Real.exp ε_logit * Real.exp (z v) := by
    intro v
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith [(abs_le.mp (hz v)).2])
  have hS_lo : Real.exp (-ε_logit) * S ≤ STilde := by
    dsimp only [S, STilde]
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum (fun v _ => hexp_lo v)
  have hS_hi : STilde ≤ Real.exp ε_logit * S := by
    dsimp only [S, STilde]
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum (fun v _ => hexp_hi v)
  have hlse : |logSumExp zTilde - logSumExp z| ≤ ε_logit := by
    unfold logSumExp
    rw [abs_le]
    have hlog_hi : Real.log STilde ≤ ε_logit + Real.log S := by
      have h1 := Real.log_le_log hST_pos hS_hi
      rw [Real.log_mul (ne_of_gt (Real.exp_pos _)) (ne_of_gt hS_pos), Real.log_exp] at h1
      exact h1
    have hlog_lo : -ε_logit + Real.log S ≤ Real.log STilde := by
      have h1 := Real.log_le_log (mul_pos (Real.exp_pos _) hS_pos) hS_lo
      rw [Real.log_mul (ne_of_gt (Real.exp_pos _)) (ne_of_gt hS_pos), Real.log_exp] at h1
      exact h1
    constructor <;> linarith
  have hce : ∀ y : Fin V, |crossEntropy zTilde y - crossEntropy z y| ≤ 2 * ε_logit := by
    intro y
    unfold crossEntropy
    have hrew : (logSumExp zTilde - zTilde y) - (logSumExp z - z y) =
        (logSumExp zTilde - logSumExp z) - (zTilde y - z y) := by ring
    rw [hrew]
    have htri := abs_sub (logSumExp zTilde - logSumExp z) (zTilde y - z y)
    linarith [hz y]
  have htanh : ∑ v : Fin V, |softmaxVec zTilde v - softmaxVec z v| ≤ 2 * Real.tanh (ε_logit / 2) :=
    softmax_l1_le_two_tanh_half hV z zTilde hε hz
  set c := Real.exp ε_logit
  have hc_ge1 : 1 ≤ c := by simpa [c] using Real.exp_le_exp.mpr hε
  have hc2_eq : Real.exp (2 * ε_logit) = c ^ 2 := by
    dsimp only [c]; rw [sq, ← Real.exp_add]; congr 1; ring
  have htanh_le_exp : 2 * Real.tanh (ε_logit / 2) ≤ Real.exp (2 * ε_logit) - 1 := by
    rw [tanh_half_eq_exp_sub_one_div, hc2_eq]
    have hpos : 0 < c + 1 := by linarith
    rw [mul_div_assoc', div_le_iff₀ hpos]
    nlinarith
  have htanh_le_two : 2 * Real.tanh (ε_logit / 2) ≤ 2 := by
    rw [tanh_half_eq_exp_sub_one_div]
    have hpos : 0 < c + 1 := by linarith
    have hlt : (c - 1) / (c + 1) ≤ 1 := by
      rw [div_le_one hpos]; linarith
    linarith
  have hl1_exp : ∑ v : Fin V, |softmaxVec zTilde v - softmaxVec z v| ≤ Real.exp (2 * ε_logit) - 1 :=
    htanh.trans htanh_le_exp
  have hexp_ge1 : 1 ≤ Real.exp (2 * ε_logit) := by
    simpa using Real.exp_le_exp.mpr (by linarith : (0 : ℝ) ≤ 2 * ε_logit)
  have hl1_coarse : ∑ v : Fin V, |softmaxVec zTilde v - softmaxVec z v| ≤
      2 * (Real.exp (2 * ε_logit) - 1) := by linarith
  have hl1_triv : ∑ v : Fin V, |softmaxVec zTilde v - softmaxVec z v| ≤ 2 :=
    htanh.trans htanh_le_two
  exact ⟨hlse, hce, htanh, hl1_exp, hl1_coarse, hl1_triv⟩

end OutputLogitAndTop1Certs

/-!
## §VI.4 Secant-Enhanced Exponential Page Moments, Certified Remote-Tail Omission, & Base-2 Softmax
-/
section SecantMomentsAndRemoteTailOmission

/-! ### 1. Exact Base-2 Softmax & Flash Normalization Identities -/

/-- **Exact Base-2 Exponential Identity (`§VI.4`):**
In exact real arithmetic, `(2 : ℝ) ^ (z / Real.log 2) = Real.exp z` for every `z : ℝ`
(hardware `exp2f` / `MUFU.EX2` introduces separate finite-precision ULP error). -/
theorem exp2_rpow_eq_exp (z : ℝ) :
    (2 : ℝ) ^ (z / Real.log 2) = Real.exp z := by
  rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2)]
  rw [mul_div_cancel₀ z (ne_of_gt (Real.log_pos (by norm_num : (1 : ℝ) < 2)))]

/-- **Exact Base-2 Softmax, Retrieval, & Shifted Flash-LSE Equivalence (`exp2_softmax_exact`, `§VI.4`):**
1. `(2 : ℝ) ^ (z / Real.log 2) = Real.exp z` for all `z : ℝ`.
2. Rewriting `softmaxVec` in base 2 is identically equal to natural-exponential `softmaxVec`.
3. Rewriting `visibleDenseRetrieval` in base 2 is identically equal to natural-exponential
   `visibleDenseRetrieval`.
4. For any `0 < Z`, storing base-2 log-sum-exp `lse2 = Real.log Z / Real.log 2` gives exact
   probability recovery `(2 : ℝ) ^ (s / Real.log 2 - lse2) = Real.exp s / Z`. -/
theorem exp2_softmax_exact :
    (∀ z : ℝ, (2 : ℝ) ^ (z / Real.log 2) = Real.exp z) ∧
    (∀ {V : ℕ} (z : Fin V → ℝ) (v : Fin V),
      (2 : ℝ) ^ (z v / Real.log 2) / (∑ w : Fin V, (2 : ℝ) ^ (z w / Real.log 2)) =
        softmaxVec z v) ∧
    (∀ {ι : Type*} {d : ℕ} (R : Finset ι) (u : ℝ) (ω s : ι → ℝ) (v : ι → Fin d → ℝ) (r : Fin d),
      (∑ j ∈ R, ω j * (2 : ℝ) ^ (s j / Real.log 2) * v j r) /
          (u + ∑ j ∈ R, ω j * (2 : ℝ) ^ (s j / Real.log 2)) =
        visibleDenseRetrieval R u ω s v r) ∧
    (∀ (s Z : ℝ), 0 < Z →
      (2 : ℝ) ^ (s / Real.log 2 - Real.log Z / Real.log 2) = Real.exp s / Z) := by
  refine ⟨exp2_rpow_eq_exp, ?_, ?_, ?_⟩
  · intro V z v
    unfold softmaxVec
    simp_rw [exp2_rpow_eq_exp]
  · intro ι d R u ω s v r
    unfold visibleDenseRetrieval visibleDenseZ
    simp_rw [exp2_rpow_eq_exp]
  · intro s Z hZ
    rw [← sub_div, exp2_rpow_eq_exp, Real.exp_sub, Real.exp_log hZ]

/-! ### 2. Secant-Enhanced Exponential Page Moments -/

/-- Affine secant slope of `Real.exp` over `[lo, hi]` (with continuous limit `exp lo` at `hi = lo`). -/
noncomputable def secantSlope (lo hi : ℝ) : ℝ :=
  if hi = lo then Real.exp lo else (Real.exp hi - Real.exp lo) / (hi - lo)

/-- Affine secant chord `U(x)` interpolating `Real.exp` across `[lo, hi]`
(equals `exp lo` when `hi = lo`). -/
noncomputable def secantChord (lo hi x : ℝ) : ℝ :=
  if hi = lo then Real.exp lo
  else ((hi - x) / (hi - lo)) * Real.exp lo + ((x - lo) / (hi - lo)) * Real.exp hi

/-- Strict positivity of `secantSlope` whenever `lo ≤ hi`. -/
theorem secantSlope_pos {lo hi : ℝ} (h : lo ≤ hi) : 0 < secantSlope lo hi := by
  unfold secantSlope
  by_cases heq : hi = lo
  · simp only [heq, ↓reduceIte]; exact Real.exp_pos lo
  · simp only [heq, ↓reduceIte]
    have hlt : lo < hi := lt_of_le_of_ne h (Ne.symm heq)
    exact div_pos (sub_pos.mpr (Real.exp_lt_exp.mpr hlt)) (sub_pos.mpr hlt)

/-- Exact affine decomposition `secantChord lo hi x = secantChord lo hi m + secantSlope lo hi * (x - m)`
valid whenever `lo < hi` (or `hi = lo` and `x = m`). -/
theorem secantChord_eq_affine {lo hi m x : ℝ} (h : lo < hi ∨ (hi = lo ∧ x = m)) :
    secantChord lo hi x = secantChord lo hi m + secantSlope lo hi * (x - m) := by
  unfold secantChord secantSlope
  rcases h with hlt | ⟨heq, hxm⟩
  · have hne : hi ≠ lo := ne_of_gt hlt
    have hsub_ne : hi - lo ≠ 0 := sub_ne_zero.mpr hne
    simp only [hne, ↓reduceIte]
    field_simp [hsub_ne]
    ring
  · simp only [heq, hxm, ↓reduceIte, sub_self, mul_zero, add_zero]

/-- Exact symmetric-interval specialization `[m - Δ, m + Δ]` (`Δ ≥ 0`):
1. Midpoint value `secantChord (m - Δ) (m + Δ) m = exp m * cosh Δ`.
2. Slope `secantSlope (m - Δ) (m + Δ) = exp m * (if Δ = 0 then 1 else sinh Δ / Δ)`.
3. For every `s ∈ [m - Δ, m + Δ]`:
   `secantChord (m - Δ) (m + Δ) s = exp m * (cosh Δ + (if Δ = 0 then 1 else sinh Δ / Δ) * (s - m))`. -/
theorem secantChord_symm_eq {m Δ s : ℝ} (hΔ : 0 ≤ Δ)
    (hlo : m - Δ ≤ s) (hhi : s ≤ m + Δ) :
    secantChord (m - Δ) (m + Δ) m = Real.exp m * Real.cosh Δ ∧
    secantSlope (m - Δ) (m + Δ) = Real.exp m * (if Δ = 0 then 1 else Real.sinh Δ / Δ) ∧
    secantChord (m - Δ) (m + Δ) s =
      Real.exp m * (Real.cosh Δ + (if Δ = 0 then 1 else Real.sinh Δ / Δ) * (s - m)) := by
  by_cases h0 : Δ = 0
  · subst h0
    have hsm : s = m := by linarith
    subst hsm
    simp [secantChord, secantSlope]
  · have hΔ_pos : 0 < Δ := lt_of_le_of_ne hΔ (Ne.symm h0)
    have hne : m + Δ ≠ m - Δ := by linarith
    have hdiff : (m + Δ) - (m - Δ) = 2 * Δ := by ring
    have he_plus : Real.exp (m + Δ) = Real.exp m * Real.exp Δ := Real.exp_add m Δ
    have he_minus : Real.exp (m - Δ) = Real.exp m * Real.exp (-Δ) := by
      rw [sub_eq_add_neg, Real.exp_add]
    have hmid : secantChord (m - Δ) (m + Δ) m = Real.exp m * Real.cosh Δ := by
      unfold secantChord
      simp only [hne, ↓reduceIte, hdiff, he_plus, he_minus, Real.cosh_eq]
      have h2Δ : (2 * Δ) ≠ 0 := ne_of_gt (by linarith)
      field_simp [h2Δ]
      ring
    have hslope : secantSlope (m - Δ) (m + Δ) = Real.exp m * (Real.sinh Δ / Δ) := by
      unfold secantSlope
      simp only [hne, ↓reduceIte, hdiff, he_plus, he_minus, Real.sinh_eq]
      have h2Δ : (2 * Δ) ≠ 0 := ne_of_gt (by linarith)
      field_simp [h2Δ]
    have hpt : secantChord (m - Δ) (m + Δ) s =
        Real.exp m * (Real.cosh Δ + (Real.sinh Δ / Δ) * (s - m)) := by
      rw [secantChord_eq_affine (m := m) (Or.inl (by linarith)), hmid, hslope]
      ring
    simp only [h0, ↓reduceIte]
    exact ⟨hmid, hslope, hpt⟩

/-- **Exact Convexity Sandwich (`§VI.4`):**
For every `lo ≤ x ≤ hi`, `Real.exp x ≤ secantChord lo hi x` (and hence `0 < secantChord lo hi x`). -/
theorem exp_le_secantChord {lo hi x : ℝ} (hlo : lo ≤ x) (hhi : x ≤ hi) :
    Real.exp x ≤ secantChord lo hi x := by
  unfold secantChord
  by_cases heq : hi = lo
  · have hx : x = lo := by linarith
    simp only [heq, hx, ↓reduceIte, le_refl]
  · simp only [heq, ↓reduceIte]
    have hlt : lo < hi := lt_of_le_of_ne (hlo.trans hhi) (Ne.symm heq)
    have hden : 0 < hi - lo := sub_pos.mpr hlt
    have ha : 0 ≤ (hi - x) / (hi - lo) := div_nonneg (sub_nonneg.mpr hhi) (le_of_lt hden)
    have hb : 0 ≤ (x - lo) / (hi - lo) := div_nonneg (sub_nonneg.mpr hlo) (le_of_lt hden)
    have hab : (hi - x) / (hi - lo) + (x - lo) / (hi - lo) = 1 := by
      rw [← add_div, show hi - x + (x - lo) = hi - lo by ring, div_self (ne_of_gt hden)]
    have hcomb : ((hi - x) / (hi - lo)) * lo + ((x - lo) / (hi - lo)) * hi = x := by
      field_simp [ne_of_gt hden]; ring
    have hconv := convexOn_exp.2 (Set.mem_univ lo) (Set.mem_univ hi) ha hb hab
    simp only [smul_eq_mul] at hconv
    rwa [hcomb] at hconv

/-- Interval-widening monotonicity of `secantChord`: if `lo' ≤ lo ≤ x ≤ hi ≤ hi'`, then
`secantChord lo hi x ≤ secantChord lo' hi' x`. In particular, the box+ball interval
`[pageScoreLo, pageScoreHi] ⊆ [m_c - Δ_c, m_c + Δ_c]` satisfies
`secantChord l_c h_c m_c ≤ exp m_c * cosh Δ_c`! -/
theorem secantChord_mono_interval {lo' lo x hi hi' : ℝ}
    (hlo' : lo' ≤ lo) (hlo : lo ≤ x) (hhi : x ≤ hi) (hhi' : hi ≤ hi') :
    secantChord lo hi x ≤ secantChord lo' hi' x := by
  by_cases heq : hi = lo
  · have hx : x = lo := by linarith
    unfold secantChord
    simp only [heq, ↓reduceIte]
    rw [← hx]
    exact exp_le_secantChord (hlo'.trans hlo) (hhi.trans hhi')
  · have hlt : lo < hi := lt_of_le_of_ne (hlo.trans hhi) (Ne.symm heq)
    have hlt' : lo' < hi' := lt_of_le_of_lt hlo' (lt_of_lt_of_le hlt hhi')
    have hden : 0 < hi - lo := sub_pos.mpr hlt
    have ha : 0 ≤ (hi - x) / (hi - lo) := div_nonneg (sub_nonneg.mpr hhi) (le_of_lt hden)
    have hb : 0 ≤ (x - lo) / (hi - lo) := div_nonneg (sub_nonneg.mpr hlo) (le_of_lt hden)
    have h1 : Real.exp lo ≤ secantChord lo' hi' lo :=
      exp_le_secantChord hlo' ((le_of_lt hlt).trans hhi')
    have h2 : Real.exp hi ≤ secantChord lo' hi' hi :=
      exp_le_secantChord (hlo'.trans (le_of_lt hlt)) hhi'
    have haff : ((hi - x) / (hi - lo)) * secantChord lo' hi' lo +
        ((x - lo) / (hi - lo)) * secantChord lo' hi' hi = secantChord lo' hi' x := by
      unfold secantChord
      have hne' : hi' ≠ lo' := ne_of_gt hlt'
      simp only [hne', ↓reduceIte]
      have hden' : hi' - lo' ≠ 0 := sub_ne_zero.mpr hne'
      field_simp [ne_of_gt hden, hden']
      ring
    calc secantChord lo hi x
        = ((hi - x) / (hi - lo)) * Real.exp lo + ((x - lo) / (hi - lo)) * Real.exp hi := by
          unfold secantChord; simp only [heq, ↓reduceIte]
      _ ≤ ((hi - x) / (hi - lo)) * secantChord lo' hi' lo +
            ((x - lo) / (hi - lo)) * secantChord lo' hi' hi :=
          add_le_add (mul_le_mul_of_nonneg_left h1 ha) (mul_le_mul_of_nonneg_left h2 hb)
      _ = secantChord lo' hi' x := haff

/-- **Boundedness & Strict Dominance of the Secant Factor `1 - sech Δ` (`§VI.4`):**
For EVERY `Δ > 0`, `0 < 1 - 1 / Real.cosh Δ`, `1 - 1 / Real.cosh Δ < 1`, AND
`1 - 1 / Real.cosh Δ < Real.cosh Δ - 1` (bounded strictly below `1` forever, whereas the
tangent first-order factor `cosh Δ - 1` grows exponentially!). -/
theorem secant_factor_lt_one_and_cosh_sub_one {Δ : ℝ} (hΔ : 0 < Δ) :
    0 < 1 - 1 / Real.cosh Δ ∧
    1 - 1 / Real.cosh Δ < 1 ∧
    1 - 1 / Real.cosh Δ < Real.cosh Δ - 1 := by
  have hc_pos : 0 < Real.cosh Δ := Real.cosh_pos Δ
  have hc_gt1 : 1 < Real.cosh Δ := by
    rw [Real.cosh_eq]
    have hexp_gt1 : 1 < Real.exp Δ := by simpa using Real.exp_lt_exp.mpr hΔ
    have hsq : 0 < (Real.exp Δ - 1) ^ 2 := sq_pos_of_pos (by linarith)
    have hinv : Real.exp (-Δ) * Real.exp Δ = 1 := by rw [← Real.exp_add]; simp
    have hmul : 2 * Real.exp Δ < (Real.exp Δ + Real.exp (-Δ)) * Real.exp Δ := by nlinarith
    have h2 : 2 < Real.exp Δ + Real.exp (-Δ) := lt_of_mul_lt_mul_right hmul (le_of_lt (Real.exp_pos Δ))
    linarith
  have hinv_pos : 0 < 1 / Real.cosh Δ := one_div_pos.mpr hc_pos
  have hinv_lt1 : 1 / Real.cosh Δ < 1 := (div_lt_one hc_pos).mpr hc_gt1
  refine ⟨by linarith, by linarith, ?_⟩
  have heq : 1 - 1 / Real.cosh Δ = (Real.cosh Δ - 1) / Real.cosh Δ := by
    field_simp [ne_of_gt hc_pos]
  rw [heq, div_lt_iff₀ hc_pos]
  nlinarith

/-- Secant page mass upper bound `W_c · U_c(m_c)` (zero covariance storage required). -/
noncomputable def pageSecantZ {ι : Type*} {dK dV : ℕ}
    (p : SemanticPage ι dK dV) (lo hi τ : ℝ) (q : Fin dK → ℝ) : ℝ :=
  p.W * secantChord lo hi (pageCentroidScore τ q p)

/-- Full-covariance secant-enhanced page value contribution
`A_p^{sec}(q) = U_c(m_c) V_p + τ b_c C_p q` using existing `(V_p, C_p)`. -/
noncomputable def pageSecantApprox {ι : Type*} {dK dV : ℕ}
    (p : SemanticPage ι dK dV) (lo hi τ : ℝ) (q : Fin dK → ℝ)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) : Fin dV → ℝ :=
  let m_c := pageCentroidScore τ q p
  fun j => secantChord lo hi m_c * p.vSum j +
    τ * secantSlope lo hi * vecDot (pageFirstMomentCov p ω k v j) q

/-- Rank-`r` factored secant-enhanced page value contribution
`A_p^{sec, r}(q) = U_c(m_c) V_p + τ b_c B_p (A_pᵀ q)` reusing Part IV's existing
`(V_p, B_p, A_p)` with zero additional stored covariance moments (when invoked with
symmetric ball bounds `[m_c - Δ_c, m_c + Δ_c]`, it depends only on Part IV's box-free
tuple; when invoked with box+ball bounds `[pageScoreLo, pageScoreHi]`, it additionally
reads `SemanticPage`'s box corners `(kLo, kHi)`). -/
noncomputable def pageSecantLowRankApprox {ι : Type*} {dK dV r : ℕ}
    (p : SemanticPage ι dK dV) (B : Rect dV r) (Af : Rect dK r)
    (lo hi τ : ℝ) (q : Fin dK → ℝ) : Fin dV → ℝ :=
  let m_c := pageCentroidScore τ q p
  fun j => secantChord lo hi m_c * p.vSum j +
    τ * secantSlope lo hi * (B.mulVec (Af.transpose.mulVec q)) j

/-- Exact affine page-mass and page-value identities + per-page secant error certificate
(`page_secantApprox_cert`, `§VI.4`):
For any valid page `p` and score bracket `∀ i ∈ p.members, lo ≤ τ ⟨q, k_i⟩ ≤ hi`:
1. Exact secant mass identity: `∑_{i ∈ p} ω_i U_c(s_i) = W_c U_c(m_c)`.
2. Exact secant value identity: `pageSecantApprox p lo hi τ q ω k v j = ∑_{i ∈ p} ω_i U_c(s_i) v_{i,j}`.
3. Exact computable page-mass bracket: `W_c e^{m_c} ≤ Z_c^{exact} ≤ W_c U_c(m_c)` and
   `0 ≤ W_c U_c(m_c) - Z_c^{exact} ≤ W_c (U_c(m_c) - e^{m_c})`.
4. Exact vector numerator error bound:
   `‖A_p^{sec}(q) - A_p^{exact}(q)‖₂ ≤ M_v W_c (U_c(m_c) - e^{m_c})`. -/
theorem page_secantApprox_cert {ι : Type*} {dK dV : ℕ} {p : SemanticPage ι dK dV}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {lo hi τ M_v : ℝ} (q : Fin dK → ℝ)
    (hp : PageValid p ω k v) (hMv : 0 ≤ M_v)
    (hbr : ∀ i ∈ p.members, lo ≤ τ * vecDot q (k i) ∧ τ * vecDot q (k i) ≤ hi)
    (hv : ∀ i ∈ p.members, Real.sqrt (normSq (v i)) ≤ M_v) :
    let m_c := pageCentroidScore τ q p
    let Z_ex := ∑ i ∈ p.members, ω i * Real.exp (τ * vecDot q (k i))
    (∑ i ∈ p.members, ω i * secantChord lo hi (τ * vecDot q (k i)) = pageSecantZ p lo hi τ q) ∧
    (∀ j : Fin dV, pageSecantApprox p lo hi τ q ω k v j =
      ∑ i ∈ p.members, ω i * secantChord lo hi (τ * vecDot q (k i)) * v i j) ∧
    (p.W * Real.exp m_c ≤ Z_ex ∧ Z_ex ≤ pageSecantZ p lo hi τ q ∧
      pageSecantZ p lo hi τ q - Z_ex ≤ p.W * (secantChord lo hi m_c - Real.exp m_c)) ∧
    Real.sqrt (normSq (vecSub (pageSecantApprox p lo hi τ q ω k v)
        (pageExactValueContrib p τ q ω k v))) ≤
      M_v * (p.W * (secantChord lo hi m_c - Real.exp m_c)) := by
  intro m_c Z_ex
  -- First show `lo ≤ m_c ≤ hi` from weighted average of `s_i ∈ [lo, hi]`
  have hm_lo : lo ≤ m_c := by
    have havg := pageCentroidScore_weighted_avg hp τ q
    have hge : p.W * lo ≤ p.W * m_c := by
      rw [havg, hp.W_eq, Finset.sum_mul]
      exact Finset.sum_le_sum (fun i hi' =>
        mul_le_mul_of_nonneg_left (hbr i hi').1 (le_of_lt (hp.prior_pos i hi')))
    exact le_of_mul_le_mul_left hge hp.W_pos
  have hm_hi : m_c ≤ hi := by
    have havg := pageCentroidScore_weighted_avg hp τ q
    have hle : p.W * m_c ≤ p.W * hi := by
      rw [havg, hp.W_eq, Finset.sum_mul]
      exact Finset.sum_le_sum (fun i hi' =>
        mul_le_mul_of_nonneg_left (hbr i hi').2 (le_of_lt (hp.prior_pos i hi')))
    exact le_of_mul_le_mul_left hle hp.W_pos
  have haff_i : ∀ i ∈ p.members,
      secantChord lo hi (τ * vecDot q (k i)) =
        secantChord lo hi m_c + secantSlope lo hi * (τ * vecDot q (k i) - m_c) := by
    intro i hi'
    by_cases heq : hi = lo
    · have hsi : τ * vecDot q (k i) = m_c := by linarith [(hbr i hi').1, (hbr i hi').2]
      exact secantChord_eq_affine (Or.inr ⟨heq, hsi⟩)
    · exact secantChord_eq_affine (Or.inl (lt_of_le_of_ne (hm_lo.trans hm_hi) (Ne.symm heq)))
  have hZ_sec : ∑ i ∈ p.members, ω i * secantChord lo hi (τ * vecDot q (k i)) =
      pageSecantZ p lo hi τ q := by
    unfold pageSecantZ
    have hpt : ∀ i ∈ p.members,
        ω i * secantChord lo hi (τ * vecDot q (k i)) =
          ω i * secantChord lo hi m_c +
            secantSlope lo hi * (ω i * (τ * vecDot q (k i)) - ω i * m_c) := by
      intro i hi'; rw [haff_i i hi']; ring
    rw [Finset.sum_congr rfl hpt, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum,
      Finset.sum_sub_distrib, ← Finset.sum_mul, ← hp.W_eq, ← pageCentroidScore_weighted_avg hp τ q]
    ring
  have hA_sec : ∀ j : Fin dV, pageSecantApprox p lo hi τ q ω k v j =
      ∑ i ∈ p.members, ω i * secantChord lo hi (τ * vecDot q (k i)) * v i j := by
    intro j
    unfold pageSecantApprox
    rw [← pageFirstMomentApply_eq_cov_mul]
    unfold pageFirstMomentApply
    rw [hp.vSum_eq j, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun i hi' => ?_)
    have hs_diff : τ * vecDot q (vecSub (k i) p.kBar) = τ * vecDot q (k i) - m_c := by
      unfold m_c pageCentroidScore vecDot vecSub
      rw [← mul_sub, ← Finset.sum_sub_distrib]
      congr 1; exact Finset.sum_congr rfl (fun c _ => by ring)
    rw [haff_i i hi', ← hs_diff]
    ring
  have hZ_lo : p.W * Real.exp m_c ≤ Z_ex := page_weighted_jensen_exp hp τ q
  have hZ_hi : Z_ex ≤ pageSecantZ p lo hi τ q := by
    rw [← hZ_sec]
    exact Finset.sum_le_sum (fun i hi' =>
      mul_le_mul_of_nonneg_left
        (exp_le_secantChord (hbr i hi').1 (hbr i hi').2) (le_of_lt (hp.prior_pos i hi')))
  have hZ_gap : pageSecantZ p lo hi τ q - Z_ex ≤ p.W * (secantChord lo hi m_c - Real.exp m_c) := by
    unfold pageSecantZ; linarith
  have hA_err : Real.sqrt (normSq (vecSub (pageSecantApprox p lo hi τ q ω k v)
      (pageExactValueContrib p τ q ω k v))) ≤
      M_v * (p.W * (secantChord lo hi m_c - Real.exp m_c)) := by
    have hdiff_eq : vecSub (pageSecantApprox p lo hi τ q ω k v) (pageExactValueContrib p τ q ω k v) =
        fun j => ∑ i ∈ p.members,
          (ω i * (secantChord lo hi (τ * vecDot q (k i)) - Real.exp (τ * vecDot q (k i)))) * v i j := by
      funext j
      unfold vecSub pageExactValueContrib
      rw [hA_sec j, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl (fun i _ => by ring)
    have hw_nn : ∀ i ∈ p.members,
        0 ≤ ω i * (secantChord lo hi (τ * vecDot q (k i)) - Real.exp (τ * vecDot q (k i))) := by
      intro i hi'
      exact mul_nonneg (le_of_lt (hp.prior_pos i hi'))
        (sub_nonneg.mpr (exp_le_secantChord (hbr i hi').1 (hbr i hi').2))
    have hv_sq : ∀ i ∈ p.members, normSq (v i) ≤ M_v ^ 2 := fun i hi' => by
      have h := pow_le_pow_left₀ (Real.sqrt_nonneg _) (hv i hi') 2
      rwa [Real.sq_sqrt (normSq_nonneg_v66 _)] at h
    have hsum_w : ∑ i ∈ p.members,
          ω i * (secantChord lo hi (τ * vecDot q (k i)) - Real.exp (τ * vecDot q (k i))) =
        pageSecantZ p lo hi τ q - Z_ex := by
      simp_rw [mul_sub, Finset.sum_sub_distrib, hZ_sec]; rfl
    have hnsq := weighted_sum_normSq_le p.members
      (fun i => ω i * (secantChord lo hi (τ * vecDot q (k i)) - Real.exp (τ * vecDot q (k i))))
      v M_v hw_nn hv_sq
    rw [← hdiff_eq, hsum_w] at hnsq
    have hgap_nn : 0 ≤ pageSecantZ p lo hi τ q - Z_ex := sub_nonneg.mpr hZ_hi
    have hbound_nn : 0 ≤ p.W * (secantChord lo hi m_c - Real.exp m_c) := hgap_nn.trans hZ_gap
    have hsq : normSq (vecSub (pageSecantApprox p lo hi τ q ω k v) (pageExactValueContrib p τ q ω k v)) ≤
        (M_v * (p.W * (secantChord lo hi m_c - Real.exp m_c))) ^ 2 := by
      calc normSq (vecSub (pageSecantApprox p lo hi τ q ω k v) (pageExactValueContrib p τ q ω k v))
          ≤ (pageSecantZ p lo hi τ q - Z_ex) ^ 2 * M_v ^ 2 := hnsq
        _ ≤ (p.W * (secantChord lo hi m_c - Real.exp m_c)) ^ 2 * M_v ^ 2 :=
            mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hgap_nn hZ_gap 2) (sq_nonneg M_v)
        _ = (M_v * (p.W * (secantChord lo hi m_c - Real.exp m_c))) ^ 2 := by ring
    exact Real.sqrt_le_iff.mpr ⟨mul_nonneg hMv hbound_nn, hsq⟩
  exact ⟨hZ_sec, hA_sec, ⟨hZ_lo, hZ_hi, hZ_gap⟩, hA_err⟩

/-- Secant-enhanced upper denominator `Z_U = u + ∑_{opened} Z_c + ∑_{unopened} W_c U_c(m_c)`. -/
noncomputable def secantPagedZ {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (u τ : ℝ) (q : Fin dK → ℝ) : ℝ :=
  u + (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j))) +
    ∑ c ∈ pages \ opened,
      pageSecantZ (pageOf c) (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q

/-- Normalized positive-secant low-rank paged retrieval output `y_U^{(r)}(opened)`:
evaluates opened pages exactly and unopened pages via `pageSecantLowRankApprox` over
`[pageScoreLo, pageScoreHi]`, reusing Part IV's existing `(V_c, B_c, Af_c)` with zero
additional stored covariance moments and zero incremental storage whenever `SemanticPage`
box corners `(kLo_c, kHi_c)` are already retained (or `+2 d_K` scalars/page over Part IV's
box-free baseline; the symmetric ball-only specialization `[m_c - Δ_c, m_c + Δ_c]` uses
only Part IV's box-free tuple). -/
noncomputable def secantLowRankPagedRetrieval {ι P : Type*} [DecidableEq P] {dK dV r : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (B : P → Rect dV r) (Af : P → Rect dK r)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ)
    (u τ : ℝ) (q : Fin dK → ℝ) : Fin dV → ℝ :=
  let ZU := secantPagedZ pages opened pageOf ω k u τ q
  fun j =>
    ((∑ c ∈ opened, pageExactValueContrib (pageOf c) τ q ω k v j) +
      ∑ c ∈ pages \ opened,
        pageSecantLowRankApprox (pageOf c) (B c) (Af c)
          (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q j) / ZU

/-- Computable secant aggregate tail `E_sec = ∑_{c ∉ opened} W_c (U_c(m_c) - exp(m_c))`. -/
noncomputable def pagedSecantTail {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (τ : ℝ) (q : Fin dK → ℝ) : ℝ :=
  ∑ c ∈ pages \ opened,
    (pageOf c).W *
      (secantChord (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
          (pageCentroidScore τ q (pageOf c)) -
        Real.exp (pageCentroidScore τ q (pageOf c)))

/-- Computable secant-weighted low-rank spectral remainder sum
`E_{η,sec} = ∑_{c ∉ opened} b_c · η_c`. -/
noncomputable def secantLowRankSpecTail {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (η : P → ℝ) (τ : ℝ) (q : Fin dK → ℝ) : ℝ :=
  ∑ c ∈ pages \ opened,
    secantSlope (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) * η c

/-- Exact domination `E_sec ≤ E_cosh`: the box+ball secant tail is ALWAYS at most the
symmetric-ball `cosh` tail `lowRankPagedCoshTail`. -/
theorem pagedSecantTail_le_coshTail {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {τ : ℝ} (hτ : 0 ≤ τ) (q : Fin dK → ℝ)
    (hvalid : ∀ c ∈ pages, PageValid (pageOf c) ω k v) :
    pagedSecantTail pages opened pageOf τ q ≤ lowRankPagedCoshTail pages opened pageOf τ q := by
  unfold pagedSecantTail lowRankPagedCoshTail
  refine Finset.sum_le_sum (fun c hc => ?_)
  have hval := hvalid c (Finset.sdiff_subset hc)
  set p := pageOf c
  set m_c := pageCentroidScore τ q p
  set Δ := τ * Real.sqrt (normSq q) * p.ballRadius
  have hΔ_nn : 0 ≤ Δ := mul_nonneg (mul_nonneg hτ (Real.sqrt_nonneg _)) hval.R_nonneg
  have hbr : ∀ i ∈ p.members, pageScoreLo τ q p ≤ τ * vecDot q (k i) ∧
      τ * vecDot q (k i) ≤ pageScoreHi τ q p :=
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
  have hmono : secantChord (pageScoreLo τ q p) (pageScoreHi τ q p) m_c ≤
      secantChord (m_c - Δ) (m_c + Δ) m_c :=
    secantChord_mono_interval hlo_ge hm_lo hm_hi hhi_le
  have hsym := (secantChord_symm_eq (m := m_c) (Δ := Δ) (s := m_c) hΔ_nn (by linarith) (by linarith)).1
  rw [hsym, Real.cosh_eq] at hmono
  have hdiff : secantChord (pageScoreLo τ q p) (pageScoreHi τ q p) m_c - Real.exp m_c ≤
      Real.exp m_c * ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1) := by linarith
  have hW_nn : 0 ≤ p.W := le_of_lt hval.W_pos
  calc p.W * (secantChord (pageScoreLo τ q p) (pageScoreHi τ q p) m_c - Real.exp m_c)
      ≤ p.W * (Real.exp m_c * ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1)) :=
        mul_le_mul_of_nonneg_left hdiff hW_nn
    _ = p.W * Real.exp m_c * ((Real.exp Δ + Real.exp (-Δ)) / 2 - 1) := by ring

/-- **Flagship Secant-Enhanced Low-Rank Paged Retrieval Certificate
(`paged_secantLowRank_retrieval_cert`, `§VI.4`):**
For ANY valid disjoint page partition covering `Rset`, ANY `opened ⊆ pages`, and ANY
rank-`r` factored page covariances `(B c, Af c)` with certified spectral residuals `η c`:
1. `0 < Z_dense ≤ Z_U` (exact upper denominator bound).
2. `0 ≤ E_sec ≤ E_cosh`.
3. Exact normalized low-rank retrieval certificate:
   `‖y_U^{(r)}(opened) - y_dense‖₂ ≤ (2 M_v E_sec + τ ‖q‖₂ E_{η,sec}) / Z_U`.
4. **Uniform `1 - sech Δ < 1` boundedness:** Whenever every unopened page has
   `τ ‖q‖₂ R_c ≤ Δ_max` (`0 ≤ Δ_max`), the normalized secant factor satisfies
   `0 ≤ E_sec / Z_U ≤ 1 - 1 / Real.cosh Δ_max < 1` for all `Δ_max ≥ 0` (with strict middle
   inequality `E_sec / Z_U < 1 - 1 / Real.cosh Δ_max` whenever `0 < Δ_max` and `0 < u`;
   at `Δ_max = 0` both sides equal `0`). -/
theorem paged_secantLowRank_retrieval_cert {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV r : ℕ} {Rset : Finset ι} {pages opened : Finset P}
    {pageOf : P → SemanticPage ι dK dV}
    {B : P → Rect dV r} {Af : P → Rect dK r} {η : P → ℝ}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {u τ M_v Δ_max : ℝ} (q : Fin dK → ℝ)
    (hpart : PagePartition Rset pages pageOf ω k v) (hsub : opened ⊆ pages)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v) (hΔmax : 0 ≤ Δ_max)
    (hv : ∀ i ∈ Rset, Real.sqrt (normSq (v i)) ≤ M_v)
    (hspec : ∀ c ∈ pages \ opened,
      opNormRect (pageCovRect (pageOf c) ω k v - B c * (Af c).transpose) ≤ η c)
    (hΔ_bound : ∀ c ∈ pages \ opened, τ * Real.sqrt (normSq q) * (pageOf c).ballRadius ≤ Δ_max) :
    0 < visibleDenseZ Rset u ω (fun i => τ * vecDot q (k i)) ∧
    visibleDenseZ Rset u ω (fun i => τ * vecDot q (k i)) ≤
      secantPagedZ pages opened pageOf ω k u τ q ∧
    0 ≤ pagedSecantTail pages opened pageOf τ q ∧
    pagedSecantTail pages opened pageOf τ q ≤ lowRankPagedCoshTail pages opened pageOf τ q ∧
    Real.sqrt (normSq (vecSub
      (secantLowRankPagedRetrieval pages opened pageOf B Af ω k v u τ q)
      (visibleDenseRetrieval Rset u ω (fun i => τ * vecDot q (k i)) v))) ≤
      (2 * M_v * pagedSecantTail pages opened pageOf τ q +
        τ * Real.sqrt (normSq q) * secantLowRankSpecTail pages opened pageOf η τ q) /
        secantPagedZ pages opened pageOf ω k u τ q ∧
    pagedSecantTail pages opened pageOf τ q / secantPagedZ pages opened pageOf ω k u τ q ≤
      1 - 1 / Real.cosh Δ_max := by
  set Zd := visibleDenseZ Rset u ω (fun i => τ * vecDot q (k i))
  set ZU := secantPagedZ pages opened pageOf ω k u τ q
  set Esec := pagedSecantTail pages opened pageOf τ q
  set Eeta := secantLowRankSpecTail pages opened pageOf η τ q
  set yU := secantLowRankPagedRetrieval pages opened pageOf B Af ω k v u τ q
  set yD := visibleDenseRetrieval Rset u ω (fun i => τ * vecDot q (k i)) v
  have hmemR : ∀ c ∈ pages, ∀ i ∈ (pageOf c).members, i ∈ Rset := fun c hc i hi => by
    rw [← hpart.cover]; exact Finset.mem_biUnion.mpr ⟨c, hc, hi⟩
  have hω_nn : ∀ i ∈ Rset, 0 ≤ ω i := fun i hi => by
    rw [← hpart.cover] at hi
    obtain ⟨c, hc, hic⟩ := Finset.mem_biUnion.mp hi
    exact le_of_lt ((hpart.valid c hc).prior_pos i hic)
  have hZd_pos : 0 < Zd := visibleDenseZ_pos Rset hu hω_nn
  have hpart_split : ∀ (f : ι → ℝ),
      ∑ i ∈ Rset, f i =
        (∑ c ∈ opened, ∑ i ∈ (pageOf c).members, f i) +
        (∑ c ∈ pages \ opened, ∑ i ∈ (pageOf c).members, f i) := by
    intro f
    rw [← hpart.cover, Finset.sum_biUnion hpart.disjoint, ← Finset.sum_sdiff hsub, add_comm]
  -- Per-page secant certificate on each unopened page
  have hpage_sec : ∀ c ∈ pages \ opened,
      let p := pageOf c
      let lo := pageScoreLo τ q p
      let hi := pageScoreHi τ q p
      let m_c := pageCentroidScore τ q p
      let Z_ex := ∑ i ∈ p.members, ω i * Real.exp (τ * vecDot q (k i))
      (p.W * Real.exp m_c ≤ Z_ex ∧ Z_ex ≤ pageSecantZ p lo hi τ q ∧
        pageSecantZ p lo hi τ q - Z_ex ≤ p.W * (secantChord lo hi m_c - Real.exp m_c)) ∧
      Real.sqrt (normSq (vecSub (pageSecantApprox p lo hi τ q ω k v)
          (pageExactValueContrib p τ q ω k v))) ≤
        M_v * (p.W * (secantChord lo hi m_c - Real.exp m_c)) := by
    intro c hc
    have hcp := Finset.sdiff_subset hc
    have hval := hpart.valid c hcp
    have hbr : ∀ i ∈ (pageOf c).members,
        pageScoreLo τ q (pageOf c) ≤ τ * vecDot q (k i) ∧
        τ * vecDot q (k i) ≤ pageScoreHi τ q (pageOf c) :=
      fun i hi => page_score_in_interval hval hτ q hi
    have hv_c : ∀ i ∈ (pageOf c).members, Real.sqrt (normSq (v i)) ≤ M_v :=
      fun i hi => hv i (hmemR c hcp i hi)
    have hcert := page_secantApprox_cert q hval hMv hbr hv_c
    exact ⟨hcert.2.2.1, hcert.2.2.2⟩
  -- Step 1: `Zd ≤ ZU` and `0 ≤ ZU - Zd ≤ Esec`
  have hZd_le_ZU : Zd ≤ ZU := by
    dsimp only [Zd, ZU, visibleDenseZ, secantPagedZ]
    rw [hpart_split]
    have hsum_le : ∑ c ∈ pages \ opened, ∑ i ∈ (pageOf c).members, ω i * Real.exp (τ * vecDot q (k i)) ≤
        ∑ c ∈ pages \ opened,
          pageSecantZ (pageOf c) (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q :=
      Finset.sum_le_sum (fun c hc => (hpage_sec c hc).1.2.1)
    linarith
  have hZU_pos : 0 < ZU := lt_of_lt_of_le hZd_pos hZd_le_ZU
  have hZU_sub_Zd : ZU - Zd ≤ Esec := by
    dsimp only [Zd, ZU, Esec, visibleDenseZ, secantPagedZ, pagedSecantTail]
    rw [hpart_split]
    have hdiff_eq :
        (u + (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j))) +
          ∑ c ∈ pages \ opened,
            pageSecantZ (pageOf c) (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q) -
        (u + ((∑ c ∈ opened, ∑ i ∈ (pageOf c).members, ω i * Real.exp (τ * vecDot q (k i))) +
          ∑ c ∈ pages \ opened, ∑ i ∈ (pageOf c).members, ω i * Real.exp (τ * vecDot q (k i)))) =
        ∑ c ∈ pages \ opened,
          (pageSecantZ (pageOf c) (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q -
            ∑ i ∈ (pageOf c).members, ω i * Real.exp (τ * vecDot q (k i))) := by
      rw [Finset.sum_sub_distrib]; ring
    rw [hdiff_eq]
    exact Finset.sum_le_sum (fun c hc => (hpage_sec c hc).1.2.2)
  have hEsec_nn : 0 ≤ Esec := (sub_nonneg.mpr hZd_le_ZU).trans hZU_sub_Zd
  have hEsec_le_cosh : Esec ≤ lowRankPagedCoshTail pages opened pageOf τ q :=
    pagedSecantTail_le_coshTail pages opened pageOf hτ q hpart.valid
  -- Step 2: Per-page low-rank covariance residual bound for `pageSecantLowRankApprox`
  have hpage_lr : ∀ c ∈ pages \ opened,
      Real.sqrt (normSq (vecSub
        (pageSecantLowRankApprox (pageOf c) (B c) (Af c)
          (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q)
        (pageSecantApprox (pageOf c)
          (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q ω k v))) ≤
      τ * Real.sqrt (normSq q) *
        (secantSlope (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) * η c) := by
    intro c hc
    have hcp := Finset.sdiff_subset hc
    have hval := hpart.valid c hcp
    set p := pageOf c
    set lo := pageScoreLo τ q p
    set hi := pageScoreHi τ q p
    -- Show `lo ≤ hi` (since `p.W > 0` forces `p.members` nonempty)
    have hlo_le_hi : lo ≤ hi := by
      have hne_mem : p.members.Nonempty := by
        by_contra hempty
        rw [Finset.not_nonempty_iff_eq_empty] at hempty
        have hW0 : p.W = 0 := by rw [hval.W_eq, hempty, Finset.sum_empty]
        linarith [hval.W_pos]
      obtain ⟨i0, hi0⟩ := hne_mem
      have hb0 := page_score_in_interval hval hτ q hi0
      exact hb0.1.trans hb0.2
    have hb_nn : 0 ≤ secantSlope lo hi := le_of_lt (secantSlope_pos hlo_le_hi)
    set Emat : Rect dV dK := pageCovRect p ω k v - B c * (Af c).transpose
    have hcoord : ∀ j : Fin dV,
        vecSub (pageSecantLowRankApprox p (B c) (Af c) lo hi τ q)
          (pageSecantApprox p lo hi τ q ω k v) j =
        -(τ * secantSlope lo hi) * (Emat.mulVec q) j := by
      intro j
      unfold vecSub pageSecantLowRankApprox pageSecantApprox
      rw [lowRank_factor_apply_assoc]
      have hEm : (Emat.mulVec q) j =
          vecDot (pageFirstMomentCov p ω k v j) q - (B c * (Af c).transpose).mulVec q j := by
        dsimp only [Emat]
        rw [Matrix.sub_mulVec]
        simp only [Pi.sub_apply, Matrix.mulVec, dotProduct, vecDot, pageCovRect, Matrix.of_apply]
      rw [hEm]; ring
    have hnsq : normSq (vecSub (pageSecantLowRankApprox p (B c) (Af c) lo hi τ q)
          (pageSecantApprox p lo hi τ q ω k v)) =
        (τ * secantSlope lo hi) ^ 2 * normSq (Emat.mulVec q) := by
      unfold normSq
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      rw [hcoord j]; ring
    rw [hnsq, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (mul_nonneg hτ hb_nn)]
    have hmv : Real.sqrt (normSq (Emat.mulVec q)) ≤ η c * Real.sqrt (normSq q) :=
      (sqrt_normSq_mulVec_le_opNorm Emat q).trans
        (mul_le_mul_of_nonneg_right (hspec c hc) (Real.sqrt_nonneg _))
    calc τ * secantSlope lo hi * Real.sqrt (normSq (Emat.mulVec q))
        ≤ τ * secantSlope lo hi * (η c * Real.sqrt (normSq q)) :=
          mul_le_mul_of_nonneg_left hmv (mul_nonneg hτ hb_nn)
      _ = τ * Real.sqrt (normSq q) * (secantSlope lo hi * η c) := by ring
  -- Step 3: Triangle inequality over finite sums `√‖∑ f c‖² ≤ ∑ √‖f c‖²`
  have hsum_tri : ∀ (S : Finset P) (f : P → Fin dV → ℝ),
      Real.sqrt (normSq (fun j => ∑ c ∈ S, f c j)) ≤ ∑ c ∈ S, Real.sqrt (normSq (f c)) := by
    intro S f
    induction S using Finset.induction with
    | empty => simp [normSq]
    | @insert a s ha ih =>
      have heq : (fun j => ∑ c ∈ insert a s, f c j) = vecAdd (f a) (fun j => ∑ c ∈ s, f c j) := by
        funext j; simp [vecAdd, Finset.sum_insert ha]
      rw [heq, Finset.sum_insert ha]
      exact (sqrt_normSq_add_le _ _).trans (add_le_add le_rfl ih)
  -- Step 4: Exact identity `ZU • (yU - yD) = (A_U^{(r)} - A_exact) - (ZU - Zd) • yD`
  have hA_diff_norm :
      Real.sqrt (normSq (fun j =>
        (∑ c ∈ pages \ opened,
          (pageSecantLowRankApprox (pageOf c) (B c) (Af c)
            (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q j -
           pageExactValueContrib (pageOf c) τ q ω k v j)))) ≤
      M_v * Esec + τ * Real.sqrt (normSq q) * Eeta := by
    calc Real.sqrt (normSq (fun j =>
            ∑ c ∈ pages \ opened,
              (pageSecantLowRankApprox (pageOf c) (B c) (Af c)
                (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q j -
               pageExactValueContrib (pageOf c) τ q ω k v j)))
        ≤ ∑ c ∈ pages \ opened,
            Real.sqrt (normSq (vecSub
              (pageSecantLowRankApprox (pageOf c) (B c) (Af c)
                (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q)
              (pageExactValueContrib (pageOf c) τ q ω k v))) :=
          hsum_tri (pages \ opened) _
      _ ≤ ∑ c ∈ pages \ opened,
            (M_v * ((pageOf c).W *
              (secantChord (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
                  (pageCentroidScore τ q (pageOf c)) -
                Real.exp (pageCentroidScore τ q (pageOf c)))) +
             τ * Real.sqrt (normSq q) *
              (secantSlope (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) * η c)) := by
          refine Finset.sum_le_sum (fun c hc => ?_)
          have htri := sqrt_normSq_sub_triangle
            (pageSecantLowRankApprox (pageOf c) (B c) (Af c)
              (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q)
            (pageSecantApprox (pageOf c)
              (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q ω k v)
            (pageExactValueContrib (pageOf c) τ q ω k v)
          exact htri.trans (by linarith [hpage_lr c hc, (hpage_sec c hc).2])
      _ = M_v * Esec + τ * Real.sqrt (normSq q) * Eeta := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]; rfl
  have hyD_norm : Real.sqrt (normSq yD) ≤ M_v := by
    have hv_sq : ∀ i ∈ Rset, normSq (v i) ≤ M_v ^ 2 := fun i hi => by
      have h := pow_le_pow_left₀ (Real.sqrt_nonneg _) (hv i hi) 2
      rwa [Real.sq_sqrt (normSq_nonneg_v66 _)] at h
    exact Real.sqrt_le_iff.mpr ⟨hMv, visibleDenseRetrieval_normSq_le Rset hu hω_nn hv_sq⟩
  have hmain : Real.sqrt (normSq (vecSub yU yD)) ≤
      (2 * M_v * Esec + τ * Real.sqrt (normSq q) * Eeta) / ZU := by
    let diffA : Fin dV → ℝ := fun j =>
      ∑ c ∈ pages \ opened,
        (pageSecantLowRankApprox (pageOf c) (B c) (Af c)
          (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q j -
         pageExactValueContrib (pageOf c) τ q ω k v j)
    let diffZ : Fin dV → ℝ := fun j => -(ZU - Zd) * yD j
    have hcoord : ∀ j : Fin dV, ZU * vecSub yU yD j = vecAdd diffA diffZ j := by
      intro j
      unfold vecSub vecAdd
      dsimp only [yU, yD, secantLowRankPagedRetrieval, visibleDenseRetrieval, diffA, diffZ]
      have hA_d : Zd * ((∑ i ∈ Rset, ω i * Real.exp (τ * vecDot q (k i)) * v i j) / Zd) =
          (∑ c ∈ opened, pageExactValueContrib (pageOf c) τ q ω k v j) +
          (∑ c ∈ pages \ opened, pageExactValueContrib (pageOf c) τ q ω k v j) := by
        rw [mul_div_cancel₀ _ (ne_of_gt hZd_pos)]
        exact hpart_split (fun i => ω i * Real.exp (τ * vecDot q (k i)) * v i j)
      have hZU_yU : ZU * (((∑ c ∈ opened, pageExactValueContrib (pageOf c) τ q ω k v j) +
          ∑ c ∈ pages \ opened,
            pageSecantLowRankApprox (pageOf c) (B c) (Af c)
              (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q j) / ZU) =
          (∑ c ∈ opened, pageExactValueContrib (pageOf c) τ q ω k v j) +
          ∑ c ∈ pages \ opened,
            pageSecantLowRankApprox (pageOf c) (B c) (Af c)
              (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q j :=
        mul_div_cancel₀ _ (ne_of_gt hZU_pos)
      rw [mul_sub, hZU_yU, Finset.sum_sub_distrib]
      linarith
    have hZU_norm : ZU * Real.sqrt (normSq (vecSub yU yD)) =
        Real.sqrt (normSq (vecAdd diffA diffZ)) := by
      have hnsq : ZU ^ 2 * normSq (vecSub yU yD) = normSq (vecAdd diffA diffZ) := by
        unfold normSq
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        rw [← hcoord j]; ring
      rw [← hnsq, Real.sqrt_mul (sq_nonneg ZU), Real.sqrt_sq (le_of_lt hZU_pos)]
    have hdiffZ_norm : Real.sqrt (normSq diffZ) ≤ M_v * Esec := by
      have hnsq : normSq diffZ = (ZU - Zd) ^ 2 * normSq yD := by
        unfold normSq diffZ
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl (fun j _ => by ring)
      rw [hnsq, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (sub_nonneg.mpr hZd_le_ZU)]
      calc (ZU - Zd) * Real.sqrt (normSq yD)
          ≤ Esec * M_v := mul_le_mul hZU_sub_Zd hyD_norm (Real.sqrt_nonneg _) hEsec_nn
        _ = M_v * Esec := by ring
    rw [le_div_iff₀ hZU_pos, mul_comm]
    calc ZU * Real.sqrt (normSq (vecSub yU yD))
        = Real.sqrt (normSq (vecAdd diffA diffZ)) := hZU_norm
      _ ≤ Real.sqrt (normSq diffA) + Real.sqrt (normSq diffZ) := sqrt_normSq_add_le _ _
      _ ≤ (M_v * Esec + τ * Real.sqrt (normSq q) * Eeta) + M_v * Esec :=
          add_le_add hA_diff_norm hdiffZ_norm
      _ = 2 * M_v * Esec + τ * Real.sqrt (normSq q) * Eeta := by ring
  -- Step 5: Uniform `1 - sech Δ_max` boundedness `E_sec / Z_U ≤ 1 - 1 / cosh Δ_max`
  have hsech : Esec / ZU ≤ 1 - 1 / Real.cosh Δ_max := by
    rw [div_le_iff₀ hZU_pos]
    have hc_pos : 0 < Real.cosh Δ_max := Real.cosh_pos Δ_max
    have hfactor_nn : 0 ≤ 1 - 1 / Real.cosh Δ_max := by
      have hc_ge1 : 1 ≤ Real.cosh Δ_max := by
        rw [Real.cosh_eq]
        have := two_le_exp_add_exp_neg Δ_max
        linarith
      have : 1 / Real.cosh Δ_max ≤ 1 := (div_le_one hc_pos).mpr hc_ge1
      linarith
    have hsum_U_le_ZU :
        ∑ c ∈ pages \ opened,
          pageSecantZ (pageOf c) (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q ≤
        ZU := by
      dsimp only [ZU, secantPagedZ]
      have hopen_nn : 0 ≤ ∑ c ∈ opened, ∑ j ∈ (pageOf c).members,
          ω j * Real.exp (τ * vecDot q (k j)) :=
        Finset.sum_nonneg (fun c hc => Finset.sum_nonneg (fun j hj =>
          mul_nonneg (le_of_lt ((hpart.valid c (hsub hc)).prior_pos j hj))
            (le_of_lt (Real.exp_pos _))))
      linarith
    have hEsec_le_U : Esec ≤ (1 - 1 / Real.cosh Δ_max) *
        ∑ c ∈ pages \ opened,
          pageSecantZ (pageOf c) (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q := by
      dsimp only [Esec, pagedSecantTail]
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum (fun c hc => ?_)
      have hval := hpart.valid c (Finset.sdiff_subset hc)
      set p := pageOf c
      set m_c := pageCentroidScore τ q p
      set Δc := τ * Real.sqrt (normSq q) * p.ballRadius
      have hΔc_le : Δc ≤ Δ_max := hΔ_bound c hc
      have hΔc_nn : 0 ≤ Δc := mul_nonneg (mul_nonneg hτ (Real.sqrt_nonneg _)) hval.R_nonneg
      have hbr : ∀ i ∈ p.members, pageScoreLo τ q p ≤ τ * vecDot q (k i) ∧
          τ * vecDot q (k i) ≤ pageScoreHi τ q p :=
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
      have hU_le : secantChord (pageScoreLo τ q p) (pageScoreHi τ q p) m_c ≤
          Real.exp m_c * Real.cosh Δ_max := by
        have hmono : secantChord (pageScoreLo τ q p) (pageScoreHi τ q p) m_c ≤
            secantChord (m_c - Δ_max) (m_c + Δ_max) m_c :=
          secantChord_mono_interval
            (le_trans (by linarith) (le_max_right _ _)) hm_lo hm_hi
            (le_trans (min_le_right _ _) (by linarith))
        have hsym := (secantChord_symm_eq (m := m_c) (Δ := Δ_max) (s := m_c)
          hΔmax (by linarith) (by linarith)).1
        rwa [hsym] at hmono
      have hpt : secantChord (pageScoreLo τ q p) (pageScoreHi τ q p) m_c - Real.exp m_c ≤
          (1 - 1 / Real.cosh Δ_max) * secantChord (pageScoreLo τ q p) (pageScoreHi τ q p) m_c := by
        have hdiv : secantChord (pageScoreLo τ q p) (pageScoreHi τ q p) m_c / Real.cosh Δ_max ≤
            Real.exp m_c := (div_le_iff₀ hc_pos).mpr hU_le
        have hrew : (1 - 1 / Real.cosh Δ_max) *
            secantChord (pageScoreLo τ q p) (pageScoreHi τ q p) m_c =
            secantChord (pageScoreLo τ q p) (pageScoreHi τ q p) m_c -
              secantChord (pageScoreLo τ q p) (pageScoreHi τ q p) m_c / Real.cosh Δ_max := by
          ring
        linarith
      unfold pageSecantZ
      have hW_nn : 0 ≤ p.W := le_of_lt hval.W_pos
      calc p.W * (secantChord (pageScoreLo τ q p) (pageScoreHi τ q p) m_c - Real.exp m_c)
          ≤ p.W * ((1 - 1 / Real.cosh Δ_max) *
              secantChord (pageScoreLo τ q p) (pageScoreHi τ q p) m_c) :=
            mul_le_mul_of_nonneg_left hpt hW_nn
        _ = (1 - 1 / Real.cosh Δ_max) *
              (p.W * secantChord (pageScoreLo τ q p) (pageScoreHi τ q p) m_c) := by ring
    exact hEsec_le_U.trans (mul_le_mul_of_nonneg_left hsum_U_le_ZU hfactor_nn)
  exact ⟨hZd_pos, hZd_le_ZU, hEsec_nn, hEsec_le_cosh, hmain, hsech⟩

/-- **Zero-Output-Change Secant Tightening of Part IV `lowRankPagedRetrieval` (`§VI.4`):**
Keeps the exact existing Part IV tangent low-rank retrieval output `lowRankPagedRetrieval`
and Jensen denominator `Z^{(1)}`, tightening `lowRankPagedCoshTail` down to
`pagedSecantTail ≤ lowRankPagedCoshTail`:
`‖y^{(1, r)}(opened) - y_dense‖₂ ≤ (2 M_v E_sec + τ ‖q‖₂ E_η) / Z^{(1)}`. -/
theorem paged_tangentLowRank_secant_cert {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV r : ℕ} {Rset : Finset ι} {pages opened : Finset P}
    {pageOf : P → SemanticPage ι dK dV}
    {B : P → Rect dV r} {Af : P → Rect dK r} {η : P → ℝ}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {u τ M_v : ℝ} (q : Fin dK → ℝ)
    (hpart : PagePartition Rset pages pageOf ω k v) (hsub : opened ⊆ pages)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v)
    (hv : ∀ i ∈ Rset, Real.sqrt (normSq (v i)) ≤ M_v)
    (hspec : ∀ c ∈ pages \ opened,
      opNormRect (pageCovRect (pageOf c) ω k v - B c * (Af c).transpose) ≤ η c) :
    0 < lowRankPagedZ pages opened pageOf ω k u τ q ∧
    lowRankPagedZ pages opened pageOf ω k u τ q ≤
      visibleDenseZ Rset u ω (fun i => τ * vecDot q (k i)) ∧
    pagedSecantTail pages opened pageOf τ q ≤ lowRankPagedCoshTail pages opened pageOf τ q ∧
    Real.sqrt (normSq (vecSub
      (lowRankPagedRetrieval pages opened pageOf B Af ω k v u τ q)
      (visibleDenseRetrieval Rset u ω (fun i => τ * vecDot q (k i)) v))) ≤
      (2 * M_v * pagedSecantTail pages opened pageOf τ q +
        τ * Real.sqrt (normSq q) * lowRankPagedSpecTail pages opened pageOf η τ q) /
        lowRankPagedZ pages opened pageOf ω k u τ q := by
  set Z1 := lowRankPagedZ pages opened pageOf ω k u τ q
  set Zd := visibleDenseZ Rset u ω (fun i => τ * vecDot q (k i))
  set Esec := pagedSecantTail pages opened pageOf τ q
  set Eeta := lowRankPagedSpecTail pages opened pageOf η τ q
  set y1 := lowRankPagedRetrieval pages opened pageOf B Af ω k v u τ q
  set yD := visibleDenseRetrieval Rset u ω (fun i => τ * vecDot q (k i)) v
  have hmemR : ∀ c ∈ pages, ∀ i ∈ (pageOf c).members, i ∈ Rset := fun c hc i hi => by
    rw [← hpart.cover]; exact Finset.mem_biUnion.mpr ⟨c, hc, hi⟩
  have hω_nn : ∀ i ∈ Rset, 0 ≤ ω i := fun i hi => by
    rw [← hpart.cover] at hi
    obtain ⟨c, hc, hic⟩ := Finset.mem_biUnion.mp hi
    exact le_of_lt ((hpart.valid c hc).prior_pos i hic)
  have hpart_split : ∀ (f : ι → ℝ),
      ∑ i ∈ Rset, f i =
        (∑ c ∈ opened, ∑ i ∈ (pageOf c).members, f i) +
        (∑ c ∈ pages \ opened, ∑ i ∈ (pageOf c).members, f i) := by
    intro f
    rw [← hpart.cover, Finset.sum_biUnion hpart.disjoint, ← Finset.sum_sdiff hsub, add_comm]
  have hZ1_pos : 0 < Z1 := by
    dsimp only [Z1, lowRankPagedZ]
    have h1 : 0 ≤ ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) :=
      Finset.sum_nonneg (fun c hc => Finset.sum_nonneg (fun j hj =>
        mul_nonneg (le_of_lt ((hpart.valid c (hsub hc)).prior_pos j hj))
          (le_of_lt (Real.exp_pos _))))
    have h2 : 0 ≤ ∑ c ∈ pages \ opened, (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c)) :=
      Finset.sum_nonneg (fun c hc =>
        mul_nonneg (le_of_lt (hpart.valid c (Finset.sdiff_subset hc)).W_pos)
          (le_of_lt (Real.exp_pos _)))
    linarith
  have hZ1_le_Zd : Z1 ≤ Zd := by
    dsimp only [Z1, Zd, lowRankPagedZ, visibleDenseZ]
    rw [hpart_split]
    have hj : ∑ c ∈ pages \ opened, (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c)) ≤
        ∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) :=
      Finset.sum_le_sum (fun c hc =>
        page_weighted_jensen_exp (hpart.valid c (Finset.sdiff_subset hc)) τ q)
    linarith
  have hZd_pos : 0 < Zd := lt_of_lt_of_le hZ1_pos hZ1_le_Zd
  -- Per-page tangent remainder bounded by `secantChord - exp m_c`
  have hpage_tan : ∀ c ∈ pages \ opened,
      let p := pageOf c
      let m_c := pageCentroidScore τ q p
      let Z_ex := ∑ i ∈ p.members, ω i * Real.exp (τ * vecDot q (k i))
      Z_ex - p.W * Real.exp m_c ≤
        p.W * (secantChord (pageScoreLo τ q p) (pageScoreHi τ q p) m_c - Real.exp m_c) ∧
      Real.sqrt (normSq (vecSub (pageExactValueContrib p τ q ω k v)
          (pageFirstOrderApprox p τ q ω k v))) ≤
        M_v * (p.W * (secantChord (pageScoreLo τ q p) (pageScoreHi τ q p) m_c - Real.exp m_c)) := by
    intro c hc
    have hcp := Finset.sdiff_subset hc
    have hval := hpart.valid c hcp
    set p := pageOf c
    set lo := pageScoreLo τ q p
    set hi := pageScoreHi τ q p
    set m_c := pageCentroidScore τ q p
    have hbr : ∀ i ∈ p.members, lo ≤ τ * vecDot q (k i) ∧ τ * vecDot q (k i) ≤ hi :=
      fun i hi' => page_score_in_interval hval hτ q hi'
    have hv_c : ∀ i ∈ p.members, Real.sqrt (normSq (v i)) ≤ M_v :=
      fun i hi' => hv i (hmemR c hcp i hi')
    have hsec := page_secantApprox_cert q hval hMv hbr hv_c
    have hZ_bound : (∑ i ∈ p.members, ω i * Real.exp (τ * vecDot q (k i))) - p.W * Real.exp m_c ≤
        p.W * (secantChord lo hi m_c - Real.exp m_c) := by
      have h1 := hsec.2.2.1.2.1
      unfold pageSecantZ at h1
      linarith
    -- Nonnegative recordwise tangent residual `c_i = ω_i (exp s_i - exp m_c (1 + s_i - m_c)) ≥ 0`
    have hrem_nn : ∀ i ∈ p.members,
        0 ≤ ω i * (Real.exp (τ * vecDot q (k i)) -
          Real.exp m_c * (1 + (τ * vecDot q (k i) - m_c))) := by
      intro i hi'
      have hexp : Real.exp m_c * (1 + (τ * vecDot q (k i) - m_c)) ≤ Real.exp (τ * vecDot q (k i)) := by
        have h1 : 1 + (τ * vecDot q (k i) - m_c) ≤ Real.exp (τ * vecDot q (k i) - m_c) := by
          linarith [Real.add_one_le_exp (τ * vecDot q (k i) - m_c)]
        calc Real.exp m_c * (1 + (τ * vecDot q (k i) - m_c))
            ≤ Real.exp m_c * Real.exp (τ * vecDot q (k i) - m_c) :=
              mul_le_mul_of_nonneg_left h1 (le_of_lt (Real.exp_pos m_c))
          _ = Real.exp (τ * vecDot q (k i)) := by rw [← Real.exp_add]; congr 1; ring
      exact mul_nonneg (le_of_lt (hval.prior_pos i hi')) (sub_nonneg.mpr hexp)
    have hsum_rem : ∑ i ∈ p.members,
          ω i * (Real.exp (τ * vecDot q (k i)) -
            Real.exp m_c * (1 + (τ * vecDot q (k i) - m_c))) =
        (∑ i ∈ p.members, ω i * Real.exp (τ * vecDot q (k i))) - p.W * Real.exp m_c := by
      have hpt : ∀ i ∈ p.members,
          ω i * (Real.exp (τ * vecDot q (k i)) - Real.exp m_c * (1 + (τ * vecDot q (k i) - m_c))) =
            ω i * Real.exp (τ * vecDot q (k i)) -
              Real.exp m_c * (ω i + ω i * (τ * vecDot q (k i)) - ω i * m_c) :=
        fun i _ => by ring
      rw [Finset.sum_congr rfl hpt, Finset.sum_sub_distrib, ← Finset.mul_sum,
        Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul,
        ← hval.W_eq, ← pageCentroidScore_weighted_avg hval τ q]
      ring
    have hdiff_eq : vecSub (pageExactValueContrib p τ q ω k v) (pageFirstOrderApprox p τ q ω k v) =
        fun j => ∑ i ∈ p.members,
          (ω i * (Real.exp (τ * vecDot q (k i)) -
            Real.exp m_c * (1 + (τ * vecDot q (k i) - m_c)))) * v i j := by
      funext j
      unfold vecSub pageExactValueContrib pageFirstOrderApprox pageFirstMomentApply
      rw [hval.vSum_eq j, mul_add]
      simp_rw [Finset.mul_sum]
      rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      have hs_diff : τ * vecDot q (vecSub (k i) p.kBar) = τ * vecDot q (k i) - m_c := by
        unfold m_c pageCentroidScore vecDot vecSub
        rw [← mul_sub, ← Finset.sum_sub_distrib]
        congr 1; exact Finset.sum_congr rfl (fun r _ => by ring)
      have hrew : Real.exp m_c * (τ * (ω i * vecDot q (vecSub (k i) p.kBar) * v i j)) =
          Real.exp m_c * (ω i * (τ * vecDot q (vecSub (k i) p.kBar)) * v i j) := by ring
      rw [hrew, hs_diff]
      ring
    have hv_sq : ∀ i ∈ p.members, normSq (v i) ≤ M_v ^ 2 := fun i hi' => by
      have h := pow_le_pow_left₀ (Real.sqrt_nonneg _) (hv_c i hi') 2
      rwa [Real.sq_sqrt (normSq_nonneg_v66 _)] at h
    have hnsq := weighted_sum_normSq_le p.members _ v M_v hrem_nn hv_sq
    rw [← hdiff_eq, hsum_rem] at hnsq
    have hrem_tot_nn : 0 ≤ (∑ i ∈ p.members, ω i * Real.exp (τ * vecDot q (k i))) - p.W * Real.exp m_c := by
      linarith [hsec.2.2.1.1]
    have hsq : normSq (vecSub (pageExactValueContrib p τ q ω k v) (pageFirstOrderApprox p τ q ω k v)) ≤
        (M_v * (p.W * (secantChord lo hi m_c - Real.exp m_c))) ^ 2 := by
      calc normSq (vecSub (pageExactValueContrib p τ q ω k v) (pageFirstOrderApprox p τ q ω k v))
          ≤ ((∑ i ∈ p.members, ω i * Real.exp (τ * vecDot q (k i))) - p.W * Real.exp m_c) ^ 2 * M_v ^ 2 := hnsq
        _ ≤ (p.W * (secantChord lo hi m_c - Real.exp m_c)) ^ 2 * M_v ^ 2 :=
            mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hrem_tot_nn hZ_bound 2) (sq_nonneg M_v)
        _ = (M_v * (p.W * (secantChord lo hi m_c - Real.exp m_c))) ^ 2 := by ring
    exact ⟨hZ_bound, Real.sqrt_le_iff.mpr ⟨mul_nonneg hMv (hrem_tot_nn.trans hZ_bound), hsq⟩⟩
  have hZd_sub_Z1 : Zd - Z1 ≤ Esec := by
    dsimp only [Zd, Z1, Esec, visibleDenseZ, lowRankPagedZ, pagedSecantTail]
    rw [hpart_split]
    have hdiff_eq :
        (u + ((∑ c ∈ opened, ∑ i ∈ (pageOf c).members, ω i * Real.exp (τ * vecDot q (k i))) +
          ∑ c ∈ pages \ opened, ∑ i ∈ (pageOf c).members, ω i * Real.exp (τ * vecDot q (k i)))) -
        (u + (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j))) +
          ∑ c ∈ pages \ opened, (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c))) =
        ∑ c ∈ pages \ opened,
          ((∑ i ∈ (pageOf c).members, ω i * Real.exp (τ * vecDot q (k i))) -
            (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c))) := by
      rw [Finset.sum_sub_distrib]; ring
    rw [hdiff_eq]
    exact Finset.sum_le_sum (fun c hc => (hpage_tan c hc).1)
  have hEsec_nn : 0 ≤ Esec := (sub_nonneg.mpr hZ1_le_Zd).trans hZd_sub_Z1
  have hpage_lr : ∀ c ∈ pages \ opened,
      Real.sqrt (normSq (vecSub
        (pageLowRankFirstOrderApprox (pageOf c) (B c) (Af c) τ q)
        (pageFirstOrderApprox (pageOf c) τ q ω k v))) ≤
      τ * Real.sqrt (normSq q) * (Real.exp (pageCentroidScore τ q (pageOf c)) * η c) := by
    intro c hc
    set p := pageOf c
    set m_c := pageCentroidScore τ q p
    set Emat : Rect dV dK := pageCovRect p ω k v - B c * (Af c).transpose
    have hcoord : ∀ j : Fin dV,
        vecSub (pageLowRankFirstOrderApprox p (B c) (Af c) τ q)
          (pageFirstOrderApprox p τ q ω k v) j =
        -(Real.exp m_c * τ) * (Emat.mulVec q) j := by
      intro j
      unfold vecSub pageLowRankFirstOrderApprox pageFirstOrderApprox
      rw [pageFirstMomentApply_eq_cov_mul, lowRank_factor_apply_assoc]
      have hEm : (Emat.mulVec q) j =
          vecDot (pageFirstMomentCov p ω k v j) q - (B c * (Af c).transpose).mulVec q j := by
        dsimp only [Emat]
        rw [Matrix.sub_mulVec]
        simp only [Pi.sub_apply, Matrix.mulVec, dotProduct, vecDot, pageCovRect, Matrix.of_apply]
      rw [hEm]; dsimp only [m_c]; ring
    have hnsq : normSq (vecSub (pageLowRankFirstOrderApprox p (B c) (Af c) τ q)
          (pageFirstOrderApprox p τ q ω k v)) =
        (Real.exp m_c * τ) ^ 2 * normSq (Emat.mulVec q) := by
      unfold normSq; rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => by rw [hcoord j]; ring)
    rw [hnsq, Real.sqrt_mul (sq_nonneg _),
      Real.sqrt_sq (mul_nonneg (le_of_lt (Real.exp_pos m_c)) hτ)]
    have hmv : Real.sqrt (normSq (Emat.mulVec q)) ≤ η c * Real.sqrt (normSq q) :=
      (sqrt_normSq_mulVec_le_opNorm Emat q).trans
        (mul_le_mul_of_nonneg_right (hspec c hc) (Real.sqrt_nonneg _))
    calc Real.exp m_c * τ * Real.sqrt (normSq (Emat.mulVec q))
        ≤ Real.exp m_c * τ * (η c * Real.sqrt (normSq q)) :=
          mul_le_mul_of_nonneg_left hmv (mul_nonneg (le_of_lt (Real.exp_pos m_c)) hτ)
      _ = τ * Real.sqrt (normSq q) * (Real.exp m_c * η c) := by ring
  have hsum_tri : ∀ (S : Finset P) (f : P → Fin dV → ℝ),
      Real.sqrt (normSq (fun j => ∑ c ∈ S, f c j)) ≤ ∑ c ∈ S, Real.sqrt (normSq (f c)) := by
    intro S f
    induction S using Finset.induction with
    | empty => simp [normSq]
    | @insert a s ha ih =>
      have heq : (fun j => ∑ c ∈ insert a s, f c j) = vecAdd (f a) (fun j => ∑ c ∈ s, f c j) := by
        funext j; simp [vecAdd, Finset.sum_insert ha]
      rw [heq, Finset.sum_insert ha]
      exact (sqrt_normSq_add_le _ _).trans (add_le_add le_rfl ih)
  have hA_diff_norm :
      Real.sqrt (normSq (fun j =>
        ∑ c ∈ pages \ opened,
          (pageLowRankFirstOrderApprox (pageOf c) (B c) (Af c) τ q j -
           pageExactValueContrib (pageOf c) τ q ω k v j))) ≤
      M_v * Esec + τ * Real.sqrt (normSq q) * Eeta := by
    calc Real.sqrt (normSq (fun j =>
            ∑ c ∈ pages \ opened,
              (pageLowRankFirstOrderApprox (pageOf c) (B c) (Af c) τ q j -
               pageExactValueContrib (pageOf c) τ q ω k v j)))
        ≤ ∑ c ∈ pages \ opened,
            Real.sqrt (normSq (vecSub
              (pageLowRankFirstOrderApprox (pageOf c) (B c) (Af c) τ q)
              (pageExactValueContrib (pageOf c) τ q ω k v))) :=
          hsum_tri (pages \ opened) _
      _ ≤ ∑ c ∈ pages \ opened,
            (M_v * ((pageOf c).W *
              (secantChord (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
                  (pageCentroidScore τ q (pageOf c)) -
                Real.exp (pageCentroidScore τ q (pageOf c)))) +
             τ * Real.sqrt (normSq q) * (Real.exp (pageCentroidScore τ q (pageOf c)) * η c)) := by
          refine Finset.sum_le_sum (fun c hc => ?_)
          have htri := sqrt_normSq_sub_triangle
            (pageLowRankFirstOrderApprox (pageOf c) (B c) (Af c) τ q)
            (pageFirstOrderApprox (pageOf c) τ q ω k v)
            (pageExactValueContrib (pageOf c) τ q ω k v)
          have hcomm : Real.sqrt (normSq (vecSub (pageFirstOrderApprox (pageOf c) τ q ω k v)
              (pageExactValueContrib (pageOf c) τ q ω k v))) ≤
              M_v * ((pageOf c).W *
                (secantChord (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
                    (pageCentroidScore τ q (pageOf c)) -
                  Real.exp (pageCentroidScore τ q (pageOf c)))) := by
            rw [normSq_vecSub_comm]; exact (hpage_tan c hc).2
          exact htri.trans (by linarith [hpage_lr c hc])
      _ = M_v * Esec + τ * Real.sqrt (normSq q) * Eeta := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]; rfl
  have hyD_norm : Real.sqrt (normSq yD) ≤ M_v := by
    have hv_sq : ∀ i ∈ Rset, normSq (v i) ≤ M_v ^ 2 := fun i hi => by
      have h := pow_le_pow_left₀ (Real.sqrt_nonneg _) (hv i hi) 2
      rwa [Real.sq_sqrt (normSq_nonneg_v66 _)] at h
    exact Real.sqrt_le_iff.mpr ⟨hMv, visibleDenseRetrieval_normSq_le Rset hu hω_nn hv_sq⟩
  have hmain : Real.sqrt (normSq (vecSub y1 yD)) ≤
      (2 * M_v * Esec + τ * Real.sqrt (normSq q) * Eeta) / Z1 := by
    let diffA : Fin dV → ℝ := fun j =>
      ∑ c ∈ pages \ opened,
        (pageLowRankFirstOrderApprox (pageOf c) (B c) (Af c) τ q j -
         pageExactValueContrib (pageOf c) τ q ω k v j)
    let diffZ : Fin dV → ℝ := fun j => (Zd - Z1) * yD j
    have hcoord : ∀ j : Fin dV, Z1 * vecSub y1 yD j = vecAdd diffA diffZ j := by
      intro j
      unfold vecSub vecAdd
      dsimp only [y1, yD, lowRankPagedRetrieval, visibleDenseRetrieval, diffA, diffZ]
      have hA_d : Zd * ((∑ i ∈ Rset, ω i * Real.exp (τ * vecDot q (k i)) * v i j) / Zd) =
          (∑ c ∈ opened, pageExactValueContrib (pageOf c) τ q ω k v j) +
          (∑ c ∈ pages \ opened, pageExactValueContrib (pageOf c) τ q ω k v j) := by
        rw [mul_div_cancel₀ _ (ne_of_gt hZd_pos)]
        exact hpart_split (fun i => ω i * Real.exp (τ * vecDot q (k i)) * v i j)
      have hZ1_y1 : Z1 * (((∑ c ∈ opened, pageExactValueContrib (pageOf c) τ q ω k v j) +
          ∑ c ∈ pages \ opened, pageLowRankFirstOrderApprox (pageOf c) (B c) (Af c) τ q j) / Z1) =
          (∑ c ∈ opened, pageExactValueContrib (pageOf c) τ q ω k v j) +
          ∑ c ∈ pages \ opened, pageLowRankFirstOrderApprox (pageOf c) (B c) (Af c) τ q j :=
        mul_div_cancel₀ _ (ne_of_gt hZ1_pos)
      rw [mul_sub, hZ1_y1, Finset.sum_sub_distrib]
      linarith
    have hZ1_norm : Z1 * Real.sqrt (normSq (vecSub y1 yD)) =
        Real.sqrt (normSq (vecAdd diffA diffZ)) := by
      have hnsq : Z1 ^ 2 * normSq (vecSub y1 yD) = normSq (vecAdd diffA diffZ) := by
        unfold normSq; rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun j _ => by rw [← hcoord j]; ring)
      rw [← hnsq, Real.sqrt_mul (sq_nonneg Z1), Real.sqrt_sq (le_of_lt hZ1_pos)]
    have hdiffZ_norm : Real.sqrt (normSq diffZ) ≤ M_v * Esec := by
      have hnsq : normSq diffZ = (Zd - Z1) ^ 2 * normSq yD := by
        unfold normSq diffZ; rw [Finset.mul_sum]
        exact Finset.sum_congr rfl (fun j _ => by ring)
      rw [hnsq, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (sub_nonneg.mpr hZ1_le_Zd)]
      calc (Zd - Z1) * Real.sqrt (normSq yD)
          ≤ Esec * M_v := mul_le_mul hZd_sub_Z1 hyD_norm (Real.sqrt_nonneg _) hEsec_nn
        _ = M_v * Esec := by ring
    rw [le_div_iff₀ hZ1_pos, mul_comm]
    calc Z1 * Real.sqrt (normSq (vecSub y1 yD))
        = Real.sqrt (normSq (vecAdd diffA diffZ)) := hZ1_norm
      _ ≤ Real.sqrt (normSq diffA) + Real.sqrt (normSq diffZ) := sqrt_normSq_add_le _ _
      _ ≤ (M_v * Esec + τ * Real.sqrt (normSq q) * Eeta) + M_v * Esec :=
          add_le_add hA_diff_norm hdiffZ_norm
      _ = 2 * M_v * Esec + τ * Real.sqrt (normSq q) * Eeta := by ring
  exact ⟨hZ1_pos, hZ1_le_Zd, pagedSecantTail_le_coshTail pages opened pageOf hτ q hpart.valid, hmain⟩

/-! ### 3. Certified Remote-Tail Omission -/

/-- Paged normalizer with remote subset `omitted` dropped completely during retrieval
evaluation (zero evaluation of any metadata or records on `omitted`). -/
noncomputable def remoteOmitPagedZ {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened omitted : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (u τ : ℝ) (q : Fin dK → ℝ) (ω : ι → ℝ) (k : ι → Fin dK → ℝ) : ℝ :=
  u + (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j))) +
    ∑ c ∈ (pages \ opened) \ omitted,
      (pageOf c).W * pagedProxy (pageScoreLo τ q (pageOf c))
        (pageScoreHi τ q (pageOf c)) (pageCentroidScore τ q (pageOf c))

/-- Paged retrieval output with remote subset `omitted` dropped completely during retrieval
evaluation (zero value, centroid, box, or covariance evaluation on `omitted`). -/
noncomputable def remoteOmitPagedRetrieval {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened omitted : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (u τ : ℝ) (q : Fin dK → ℝ) (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ) :
    Fin dV → ℝ :=
  fun r =>
    ((∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) * v j r) +
      ∑ c ∈ (pages \ opened) \ omitted,
        pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
          (pageCentroidScore τ q (pageOf c)) * (pageOf c).vSum r) /
    remoteOmitPagedZ pages opened omitted pageOf u τ q ω k

/-- Conservative lower denominator `Z_lb` ignoring omitted pages completely (`0 < u ≤ Z_lb ≤ Z_dense`). -/
noncomputable def remoteOmitZLb {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened omitted : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (u τ : ℝ) (q : Fin dK → ℝ) (ω : ι → ℝ) (k : ι → Fin dK → ℝ) : ℝ :=
  u + (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j))) +
    ∑ c ∈ (pages \ opened) \ omitted,
      (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c))

/-- Total upper-bound mass `E_omit = ∑_{c ∈ omitted} W_c exp(h_c)` of omitted remote pages.
Note: while retrieval evaluation (`remoteOmitPagedZ`, `remoteOmitPagedRetrieval`) ignores
`omitted` completely, computing this certificate term reads omitted-page weights `W_c` and
key-envelope metadata `(kBar_c, R_c, kLo_c, kHi_c)` via `pageScoreHi` (with zero omitted
`vSum` or covariance evaluation). -/
noncomputable def remoteOmitMassBound {ι P : Type*} {dK dV : ℕ}
    (omitted : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (τ : ℝ) (q : Fin dK → ℝ) : ℝ :=
  ∑ c ∈ omitted, (pageOf c).W * Real.exp (pageScoreHi τ q (pageOf c))

/-- Kept-unopened aggregate proxy tail `E_kept = ∑_{c ∈ (pages \ opened) \ omitted} W_c (exp h_c - a_c)`. -/
noncomputable def remoteKeptTail {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened omitted : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (τ : ℝ) (q : Fin dK → ℝ) : ℝ :=
  ∑ c ∈ (pages \ opened) \ omitted,
    (pageOf c).W * (Real.exp (pageScoreHi τ q (pageOf c)) -
      pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
        (pageCentroidScore τ q (pageOf c)))

/-- **Certified Remote-Tail Omission Theorem (`paged_remoteTail_omission_cert`, `§VI.4`):**
For ANY valid page partition `PagePartition R pages pageOf ω k v`, ANY `opened ⊆ pages`,
and ANY omitted remote subset `omitted ⊆ pages \ opened`, retrieval evaluation
(`remoteOmitPagedRetrieval`, `remoteOmitPagedZ`, `remoteOmitZLb`, `remoteKeptTail`)
performs ZERO value, centroid, box, or covariance evaluation on `omitted`, while the
omission certificate term `E_omit = remoteOmitMassBound` reads omitted-page weights and
key-envelope geometry `(W_c, kBar_c, R_c, kLo_c, kHi_c)` via `pageScoreHi` (with zero
omitted `vSum` or covariance evaluation, under the global value-norm bound `hv`):
1. `0 < u ≤ Z_lb ≤ Z_dense`.
2. `‖y_omit - y_dense‖₂ ≤ 2 M_v E_kept / Z_lb + 2 M_v E_omit / Z_lb`
   (omitting `omitted` adds at most `2 M_v E_omit / Z_lb`, and `E_kept = 0` when
   `omitted = pages \ opened`). -/
theorem paged_remoteTail_omission_cert {ι P : Type*} [DecidableEq ι] [DecidableEq P] {dK dV : ℕ}
    {R : Finset ι} {pages opened omitted : Finset P} {pageOf : P → SemanticPage ι dK dV}
    {u τ M_v : ℝ} {q : Fin dK → ℝ} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition R pages pageOf ω k v)
    (hsub : opened ⊆ pages) (homit : omitted ⊆ pages \ opened)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v)
    (hv : ∀ j ∈ R, normSq (v j) ≤ M_v ^ 2) :
    u ≤ remoteOmitZLb pages opened omitted pageOf u τ q ω k ∧
    remoteOmitZLb pages opened omitted pageOf u τ q ω k ≤
      visibleDenseZ R u ω (fun j => τ * vecDot q (k j)) ∧
    Real.sqrt (normSq (vecSub
      (remoteOmitPagedRetrieval pages opened omitted pageOf u τ q ω k v)
      (visibleDenseRetrieval R u ω (fun j => τ * vecDot q (k j)) v))) ≤
      2 * M_v * remoteKeptTail pages opened omitted pageOf τ q /
        remoteOmitZLb pages opened omitted pageOf u τ q ω k +
      2 * M_v * remoteOmitMassBound omitted pageOf τ q /
        remoteOmitZLb pages opened omitted pageOf u τ q ω k := by
  set kept := (pages \ opened) \ omitted
  set Zlb := remoteOmitZLb pages opened omitted pageOf u τ q ω k
  set Zd := visibleDenseZ R u ω (fun j => τ * vecDot q (k j))
  set Zo := remoteOmitPagedZ pages opened omitted pageOf u τ q ω k
  set yO := remoteOmitPagedRetrieval pages opened omitted pageOf u τ q ω k v
  set yD := visibleDenseRetrieval R u ω (fun j => τ * vecDot q (k j)) v
  set Ekept := remoteKeptTail pages opened omitted pageOf τ q
  set Eomit := remoteOmitMassBound omitted pageOf τ q
  have hω_pos : ∀ c ∈ pages, ∀ j ∈ (pageOf c).members, 0 < ω j :=
    fun c hc j hj => (hpart.valid c hc).prior_pos j hj
  have hsplit3 : ∀ (f : P → ℝ),
      ∑ c ∈ pages, f c = (∑ c ∈ opened, f c) + (∑ c ∈ kept, f c) + (∑ c ∈ omitted, f c) := by
    intro f
    have h1 : ∑ c ∈ pages, f c = (∑ c ∈ opened, f c) + ∑ c ∈ pages \ opened, f c := by
      rw [← Finset.sum_sdiff hsub, add_comm]
    have h2 : ∑ c ∈ pages \ opened, f c = (∑ c ∈ kept, f c) + ∑ c ∈ omitted, f c := by
      dsimp only [kept]; rw [Finset.sum_sdiff homit]
    rw [h1, h2]; ring
  -- Step 1: `u ≤ Zlb ≤ Zd`
  have hZlb_ge : u ≤ Zlb := by
    dsimp only [Zlb, remoteOmitZLb]
    have h1 : 0 ≤ ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) :=
      Finset.sum_nonneg (fun c hc => Finset.sum_nonneg (fun j hj =>
        mul_nonneg (le_of_lt (hω_pos c (hsub hc) j hj)) (le_of_lt (Real.exp_pos _))))
    have h2 : 0 ≤ ∑ c ∈ kept, (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c)) :=
      Finset.sum_nonneg (fun c hc =>
        mul_nonneg (le_of_lt (hpart.valid c (Finset.sdiff_subset (Finset.sdiff_subset hc))).W_pos)
          (le_of_lt (Real.exp_pos _)))
    linarith
  have hZlb_pos : 0 < Zlb := lt_of_lt_of_le hu hZlb_ge
  have hZlb_le : Zlb ≤ Zd := by
    dsimp only [Zlb, Zd, remoteOmitZLb, visibleDenseZ]
    rw [← hpart.cover, Finset.sum_biUnion hpart.disjoint, hsplit3]
    have hkept_j : ∑ c ∈ kept, (pageOf c).W * Real.exp (pageCentroidScore τ q (pageOf c)) ≤
        ∑ c ∈ kept, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) :=
      Finset.sum_le_sum (fun c hc =>
        page_weighted_jensen_exp (hpart.valid c (Finset.sdiff_subset (Finset.sdiff_subset hc))) τ q)
    have homit_nn : 0 ≤ ∑ c ∈ omitted, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) :=
      Finset.sum_nonneg (fun c hc => Finset.sum_nonneg (fun j hj =>
        mul_nonneg (le_of_lt (hω_pos c (Finset.sdiff_subset (homit hc)) j hj))
          (le_of_lt (Real.exp_pos _))))
    linarith
  have hZd_pos : 0 < Zd := lt_of_lt_of_le hZlb_pos hZlb_le
  -- Step 2: Unified record-level weight `wOmit c j` (0 on `omitted`!)
  let wOmit : P → ι → ℝ := fun c j =>
    if c ∈ opened then ω j * Real.exp (τ * vecDot q (k j))
    else if c ∈ omitted then 0
    else ω j * pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
      (pageCentroidScore τ q (pageOf c))
  let S : Finset (Sigma (fun _ : P => ι)) := pages.sigma (fun c => (pageOf c).members)
  have hwO_nn : ∀ x ∈ S, 0 ≤ wOmit x.1 x.2 := by
    intro x hx
    have ⟨hc, hj⟩ := Finset.mem_sigma.mp hx
    have hωj := le_of_lt (hω_pos x.1 hc x.2 hj)
    dsimp only [wOmit]; split_ifs
    · exact mul_nonneg hωj (le_of_lt (Real.exp_pos _))
    · exact le_refl 0
    · exact mul_nonneg hωj (le_of_lt (pagedProxy_pos _ _ _))
  have hZo_eq : Zo = u + ∑ x ∈ S, wOmit x.1 x.2 := by
    rw [Finset.sum_sigma, hsplit3]
    dsimp only [Zo, remoteOmitPagedZ]
    have h1 : ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, wOmit c j =
        ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) :=
      Finset.sum_congr rfl (fun c hc => Finset.sum_congr rfl (fun j _ => by simp [wOmit, hc]))
    have h2 : ∑ c ∈ kept, ∑ j ∈ (pageOf c).members, wOmit c j =
        ∑ c ∈ kept, (pageOf c).W * pagedProxy (pageScoreLo τ q (pageOf c))
          (pageScoreHi τ q (pageOf c)) (pageCentroidScore τ q (pageOf c)) := by
      refine Finset.sum_congr rfl (fun c hc => ?_)
      have hnot_om : c ∉ omitted := (Finset.mem_sdiff.mp hc).2
      have hnot_op : c ∉ opened := (Finset.mem_sdiff.mp (Finset.sdiff_subset hc)).2
      have hval := hpart.valid c (Finset.sdiff_subset (Finset.sdiff_subset hc))
      simp only [wOmit, hnot_op, hnot_om, ↓reduceIte]
      rw [← Finset.sum_mul, ← hval.W_eq]
    have h3 : ∑ c ∈ omitted, ∑ j ∈ (pageOf c).members, wOmit c j = 0 := by
      refine Finset.sum_eq_zero (fun c hc => Finset.sum_eq_zero (fun j _ => ?_))
      have hnot_op : c ∉ opened := (Finset.mem_sdiff.mp (homit hc)).2
      simp only [wOmit, hnot_op, hc, ↓reduceIte]
    rw [h1, h2, h3]; ring
  have hZo_pos : 0 < Zo := by linarith [Finset.sum_nonneg hwO_nn]
  have hnum_O : ∀ r : Fin dV, Zo * yO r = ∑ x ∈ S, wOmit x.1 x.2 * v x.2 r := by
    intro r
    dsimp only [yO, remoteOmitPagedRetrieval]
    rw [mul_div_cancel₀ _ (ne_of_gt hZo_pos), Finset.sum_sigma, hsplit3]
    have h1 : ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, wOmit c j * v j r =
        ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) * v j r :=
      Finset.sum_congr rfl (fun c hc => Finset.sum_congr rfl (fun j _ => by simp [wOmit, hc]))
    have h2 : ∑ c ∈ kept, ∑ j ∈ (pageOf c).members, wOmit c j * v j r =
        ∑ c ∈ kept, pagedProxy (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c))
          (pageCentroidScore τ q (pageOf c)) * (pageOf c).vSum r := by
      refine Finset.sum_congr rfl (fun c hc => ?_)
      have hnot_om : c ∉ omitted := (Finset.mem_sdiff.mp hc).2
      have hnot_op : c ∉ opened := (Finset.mem_sdiff.mp (Finset.sdiff_subset hc)).2
      have hval := hpart.valid c (Finset.sdiff_subset (Finset.sdiff_subset hc))
      rw [hval.vSum_eq r, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      simp only [wOmit, hnot_op, hnot_om, ↓reduceIte]; ring
    have h3 : ∑ c ∈ omitted, ∑ j ∈ (pageOf c).members, wOmit c j * v j r = 0 := by
      refine Finset.sum_eq_zero (fun c hc => Finset.sum_eq_zero (fun j _ => ?_))
      have hnot_op : c ∉ opened := (Finset.mem_sdiff.mp (homit hc)).2
      simp only [wOmit, hnot_op, hc, ↓reduceIte, zero_mul]
    rw [h1, h2, h3, add_zero]
  -- Convex hull bound `‖yO‖₂² ≤ M_v²`
  have hv_sig : ∀ x ∈ S, normSq (v x.2) ≤ M_v ^ 2 := fun x hx => by
    have ⟨hc, hj⟩ := Finset.mem_sigma.mp hx
    exact hv x.2 (by rw [← hpart.cover]; exact Finset.mem_biUnion.mpr ⟨x.1, hc, hj⟩)
  have hyO_norm : normSq yO ≤ M_v ^ 2 := by
    have hbound := weighted_sum_normSq_le S (fun x => wOmit x.1 x.2) (fun x => v x.2) M_v hwO_nn hv_sig
    have heq : normSq yO = normSq (fun r => ∑ x ∈ S, wOmit x.1 x.2 * v x.2 r) / Zo ^ 2 := by
      unfold normSq
      have hpt : ∀ r : Fin dV, yO r ^ 2 = (∑ x ∈ S, wOmit x.1 x.2 * v x.2 r) ^ 2 / Zo ^ 2 := by
        intro r
        have hr : yO r = (∑ x ∈ S, wOmit x.1 x.2 * v x.2 r) / Zo := by
          rw [← hnum_O r, mul_div_cancel_left₀ _ (ne_of_gt hZo_pos)]
        rw [hr, div_pow]
      simp_rw [hpt, div_eq_mul_inv, ← Finset.sum_mul]
    rw [heq, div_le_iff₀ (sq_pos_of_pos hZo_pos)]
    have hWle : ∑ x ∈ S, wOmit x.1 x.2 ≤ Zo := by linarith
    calc normSq (fun r => ∑ x ∈ S, wOmit x.1 x.2 * v x.2 r)
        ≤ (∑ x ∈ S, wOmit x.1 x.2) ^ 2 * M_v ^ 2 := hbound
      _ ≤ Zo ^ 2 * M_v ^ 2 :=
          mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (Finset.sum_nonneg hwO_nn) hWle 2) (sq_nonneg _)
      _ = M_v ^ 2 * Zo ^ 2 := by ring
  -- Weight discrepancy sum `∑ |w_dense - w_omit| ≤ Ekept + Eomit`
  have hdiff_sum :
      ∑ x ∈ S, |ω x.2 * Real.exp (τ * vecDot q (k x.2)) - wOmit x.1 x.2| ≤ Ekept + Eomit := by
    rw [Finset.sum_sigma, hsplit3]
    have h1 : ∑ c ∈ opened, ∑ j ∈ (pageOf c).members,
        |ω j * Real.exp (τ * vecDot q (k j)) - wOmit c j| = 0 :=
      Finset.sum_eq_zero (fun c hc => Finset.sum_eq_zero (fun j _ => by simp [wOmit, hc]))
    have h2 : ∑ c ∈ kept, ∑ j ∈ (pageOf c).members,
        |ω j * Real.exp (τ * vecDot q (k j)) - wOmit c j| ≤ Ekept := by
      dsimp only [Ekept, remoteKeptTail]
      refine Finset.sum_le_sum (fun c hc => ?_)
      have hnot_om : c ∉ omitted := (Finset.mem_sdiff.mp hc).2
      have hnot_op : c ∉ opened := (Finset.mem_sdiff.mp (Finset.sdiff_subset hc)).2
      have hval := hpart.valid c (Finset.sdiff_subset (Finset.sdiff_subset hc))
      rw [hval.W_eq, Finset.sum_mul]
      refine Finset.sum_le_sum (fun j hj => ?_)
      have hbr := page_score_in_interval hval hτ q hj
      have hωj := le_of_lt (hval.prior_pos j hj)
      simp only [wOmit, hnot_op, hnot_om, ↓reduceIte]
      rw [← mul_sub, abs_mul, abs_of_nonneg hωj]
      exact mul_le_mul_of_nonneg_left (abs_exp_sub_pagedProxy_le hbr.1 hbr.2) hωj
    have h3 : ∑ c ∈ omitted, ∑ j ∈ (pageOf c).members,
        |ω j * Real.exp (τ * vecDot q (k j)) - wOmit c j| ≤ Eomit := by
      dsimp only [Eomit, remoteOmitMassBound]
      refine Finset.sum_le_sum (fun c hc => ?_)
      have hnot_op : c ∉ opened := (Finset.mem_sdiff.mp (homit hc)).2
      have hval := hpart.valid c (Finset.sdiff_subset (homit hc))
      rw [hval.W_eq, Finset.sum_mul]
      refine Finset.sum_le_sum (fun j hj => ?_)
      have hbr := page_score_in_interval hval hτ q hj
      have hωj := le_of_lt (hval.prior_pos j hj)
      simp only [wOmit, hnot_op, hc, ↓reduceIte, sub_zero]
      rw [abs_of_nonneg (mul_nonneg hωj (le_of_lt (Real.exp_pos _)))]
      exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hbr.2) hωj
    linarith
  -- Step 3: Exact error identity `Zd * (yD - yO) = ∑ (w_dense - wOmit) (v - yO)`
  have hZd_sig : Zd = u + ∑ x ∈ S, ω x.2 * Real.exp (τ * vecDot q (k x.2)) := by
    rw [Finset.sum_sigma]; dsimp only [Zd, visibleDenseZ]
    rw [← hpart.cover, Finset.sum_biUnion hpart.disjoint]
  have hnum_d : ∀ r : Fin dV,
      Zd * yD r = ∑ x ∈ S, ω x.2 * Real.exp (τ * vecDot q (k x.2)) * v x.2 r := by
    intro r; dsimp only [yD, visibleDenseRetrieval]
    rw [mul_div_cancel₀ _ (ne_of_gt hZd_pos), Finset.sum_sigma,
      ← hpart.cover, Finset.sum_biUnion hpart.disjoint]
  have herr_coord : ∀ r : Fin dV,
      Zd * (yD r - yO r) =
        ∑ x ∈ S, (ω x.2 * Real.exp (τ * vecDot q (k x.2)) - wOmit x.1 x.2) * (v x.2 r - yO r) := by
    intro r
    have h0 : ∑ x ∈ S, wOmit x.1 x.2 * v x.2 r - (u + ∑ x ∈ S, wOmit x.1 x.2) * yO r = 0 := by
      rw [← hnum_O r, ← hZo_eq]; ring
    have h1 : ∑ x ∈ S, (ω x.2 * Real.exp (τ * vecDot q (k x.2)) - wOmit x.1 x.2) * (v x.2 r - yO r) =
        (∑ x ∈ S, ω x.2 * Real.exp (τ * vecDot q (k x.2)) * v x.2 r)
        - (∑ x ∈ S, ω x.2 * Real.exp (τ * vecDot q (k x.2))) * yO r
        - (∑ x ∈ S, wOmit x.1 x.2 * v x.2 r - (∑ x ∈ S, wOmit x.1 x.2) * yO r) := by
      simp_rw [sub_mul, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
    rw [h1, mul_sub, hnum_d r]
    have hZd_sub : ∑ x ∈ S, ω x.2 * Real.exp (τ * vecDot q (k x.2)) = Zd - u := by linarith
    rw [hZd_sub]; linarith
  have hv_sub : ∀ x ∈ S, normSq (vecSub (v x.2) yO) ≤ (2 * M_v) ^ 2 :=
    fun x hx => normSq_vecSub_le_four_sq hMv (hv_sig x hx) hyO_norm
  have hsum_sq := signed_weighted_sum_normSq_le S
    (fun x => ω x.2 * Real.exp (τ * vecDot q (k x.2)) - wOmit x.1 x.2)
    (fun x => vecSub (v x.2) yO) (2 * M_v) hv_sub
  have hlhs_eq : Zd ^ 2 * normSq (vecSub yO yD) =
      normSq (fun r => ∑ x ∈ S,
        (ω x.2 * Real.exp (τ * vecDot q (k x.2)) - wOmit x.1 x.2) * vecSub (v x.2) yO r) := by
    rw [normSq_vecSub_comm]; unfold normSq vecSub; rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun r _ => by dsimp only; rw [← herr_coord r]; ring)
  have hEtot_nn : 0 ≤ Ekept + Eomit :=
    le_trans (Finset.sum_nonneg (fun _ _ => abs_nonneg _)) hdiff_sum
  have hmain_sq : normSq (vecSub yO yD) ≤ (2 * M_v * (Ekept + Eomit) / Zlb) ^ 2 := by
    rw [div_pow, le_div_iff₀ (sq_pos_of_pos hZlb_pos)]
    have hZ_sq : Zlb ^ 2 ≤ Zd ^ 2 := pow_le_pow_left₀ (le_of_lt hZlb_pos) hZlb_le 2
    have hE_sq : (∑ x ∈ S, |ω x.2 * Real.exp (τ * vecDot q (k x.2)) - wOmit x.1 x.2|) ^ 2 ≤
        (Ekept + Eomit) ^ 2 :=
      pow_le_pow_left₀ (Finset.sum_nonneg (fun _ _ => abs_nonneg _)) hdiff_sum 2
    calc normSq (vecSub yO yD) * Zlb ^ 2
        ≤ normSq (vecSub yO yD) * Zd ^ 2 := mul_le_mul_of_nonneg_left hZ_sq (normSq_nonneg_v66 _)
      _ = Zd ^ 2 * normSq (vecSub yO yD) := by ring
      _ ≤ (∑ x ∈ S, |ω x.2 * Real.exp (τ * vecDot q (k x.2)) - wOmit x.1 x.2|) ^ 2 * (2 * M_v) ^ 2 := by
          rw [hlhs_eq]; exact hsum_sq
      _ ≤ (Ekept + Eomit) ^ 2 * (2 * M_v) ^ 2 := mul_le_mul_of_nonneg_right hE_sq (sq_nonneg _)
      _ = (2 * M_v * (Ekept + Eomit)) ^ 2 := by ring
  have hmain : Real.sqrt (normSq (vecSub yO yD)) ≤
      2 * M_v * Ekept / Zlb + 2 * M_v * Eomit / Zlb := by
    have h1 := Real.sqrt_le_iff.mpr
      ⟨div_nonneg (mul_nonneg (by linarith) hEtot_nn) (le_of_lt hZlb_pos), hmain_sq⟩
    have hrew : 2 * M_v * (Ekept + Eomit) / Zlb =
        2 * M_v * Ekept / Zlb + 2 * M_v * Eomit / Zlb := by ring
    rwa [hrew] at h1
  exact ⟨hZlb_ge, hZlb_le, hmain⟩

/-- **Sharper Opened-Only Remote-Tail Omission Certificate (`§VI.4`):**
When omitting ALL unopened pages (`omitted = pages \ opened`), retrieval evaluation
(`remoteOmitPagedRetrieval`, `remoteOmitPagedZ`) evaluates ONLY `opened` (zero work on
`pages \ opened`), while the certificate bounds
`U_sec = ∑_{c ∉ O} W_c U_c(m_c) ≤ U = ∑_{c ∉ O} W_c exp(h_c)` read unopened weights and
key-envelope geometry `(W_c, kBar_c, R_c, kLo_c, kHi_c)` with zero unopened `vSum` or
covariance evaluation (under the global value-norm bound `hv`). Using the exact
denominator `Z_dense = Z_O + T` and monotonicity of `t ↦ t / (Z_O + t)` sharpens the
bound from `2 M_v U / Z_O` down to
`2 M_v U_sec / (Z_O + U_sec) ≤ 2 M_v U / (Z_O + U) ≤ 2 M_v` (with the final inequality
strictly `< 2 M_v` whenever `0 < M_v` and `0 < Z_O`; at `M_v = 0` all three equal `0`). -/
theorem paged_remoteTail_omission_openedOnly_cert {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV : ℕ} {R : Finset ι} {pages opened : Finset P} {pageOf : P → SemanticPage ι dK dV}
    {u τ M_v : ℝ} {q : Fin dK → ℝ} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hpart : PagePartition R pages pageOf ω k v) (hsub : opened ⊆ pages)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v)
    (hv : ∀ j ∈ R, normSq (v j) ≤ M_v ^ 2) :
    0 < remoteOmitPagedZ pages opened (pages \ opened) pageOf u τ q ω k ∧
    (∑ c ∈ pages \ opened,
      pageSecantZ (pageOf c) (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q) ≤
      remoteOmitMassBound (pages \ opened) pageOf τ q ∧
    Real.sqrt (normSq (vecSub
      (remoteOmitPagedRetrieval pages opened (pages \ opened) pageOf u τ q ω k v)
      (visibleDenseRetrieval R u ω (fun j => τ * vecDot q (k j)) v))) ≤
      2 * M_v *
        (∑ c ∈ pages \ opened,
          pageSecantZ (pageOf c) (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q) /
        (remoteOmitPagedZ pages opened (pages \ opened) pageOf u τ q ω k +
          ∑ c ∈ pages \ opened,
            pageSecantZ (pageOf c) (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q) ∧
    2 * M_v *
        (∑ c ∈ pages \ opened,
          pageSecantZ (pageOf c) (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q) /
        (remoteOmitPagedZ pages opened (pages \ opened) pageOf u τ q ω k +
          ∑ c ∈ pages \ opened,
            pageSecantZ (pageOf c) (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q) ≤
      2 * M_v * remoteOmitMassBound (pages \ opened) pageOf τ q /
        (remoteOmitPagedZ pages opened (pages \ opened) pageOf u τ q ω k +
          remoteOmitMassBound (pages \ opened) pageOf τ q) := by
  set ZO := remoteOmitPagedZ pages opened (pages \ opened) pageOf u τ q ω k
  set Usec := ∑ c ∈ pages \ opened,
    pageSecantZ (pageOf c) (pageScoreLo τ q (pageOf c)) (pageScoreHi τ q (pageOf c)) τ q
  set U := remoteOmitMassBound (pages \ opened) pageOf τ q
  set yO := remoteOmitPagedRetrieval pages opened (pages \ opened) pageOf u τ q ω k v
  set yD := visibleDenseRetrieval R u ω (fun j => τ * vecDot q (k j)) v
  set Zd := visibleDenseZ R u ω (fun j => τ * vecDot q (k j))
  set T := ∑ c ∈ pages \ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j))
  have hZO_eq : ZO = u + ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) := by
    dsimp only [ZO, remoteOmitPagedZ]
    rw [Finset.sdiff_self, Finset.sum_empty, add_zero]
  have hopen_nn : 0 ≤ ∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j)) :=
    Finset.sum_nonneg (fun c hc => Finset.sum_nonneg (fun j hj =>
      mul_nonneg (le_of_lt ((hpart.valid c (hsub hc)).prior_pos j hj)) (le_of_lt (Real.exp_pos _))))
  have hZO_pos : 0 < ZO := by linarith
  have hT_nn : 0 ≤ T :=
    Finset.sum_nonneg (fun c hc => Finset.sum_nonneg (fun j hj =>
      mul_nonneg (le_of_lt ((hpart.valid c (Finset.sdiff_subset hc)).prior_pos j hj))
        (le_of_lt (Real.exp_pos _))))
  have hZd_eq : Zd = ZO + T := by
    dsimp only [Zd, visibleDenseZ, T]
    rw [hZO_eq, ← hpart.cover, Finset.sum_biUnion hpart.disjoint, ← Finset.sum_sdiff hsub]
    ring
  have hZd_pos : 0 < Zd := by linarith
  -- Show `T ≤ Usec ≤ U`
  have hT_le_Usec : T ≤ Usec := by
    dsimp only [T, Usec]
    refine Finset.sum_le_sum (fun c hc => ?_)
    have hval := hpart.valid c (Finset.sdiff_subset hc)
    have hbr : ∀ i ∈ (pageOf c).members,
        pageScoreLo τ q (pageOf c) ≤ τ * vecDot q (k i) ∧
        τ * vecDot q (k i) ≤ pageScoreHi τ q (pageOf c) :=
      fun i hi => page_score_in_interval hval hτ q hi
    have hv_c : ∀ i ∈ (pageOf c).members, Real.sqrt (normSq (v i)) ≤ M_v := fun i hi =>
      Real.sqrt_le_iff.mpr ⟨hMv, hv i (by rw [← hpart.cover]; exact Finset.mem_biUnion.mpr ⟨c, Finset.sdiff_subset hc, hi⟩)⟩
    exact (page_secantApprox_cert q hval hMv hbr hv_c).2.2.1.2.1
  have hUsec_le_U : Usec ≤ U := by
    dsimp only [Usec, U, remoteOmitMassBound, pageSecantZ]
    refine Finset.sum_le_sum (fun c hc => ?_)
    have hval := hpart.valid c (Finset.sdiff_subset hc)
    set p := pageOf c
    set lo := pageScoreLo τ q p
    set hi := pageScoreHi τ q p
    set m_c := pageCentroidScore τ q p
    have hbr : ∀ i ∈ p.members, lo ≤ τ * vecDot q (k i) ∧ τ * vecDot q (k i) ≤ hi :=
      fun i hi' => page_score_in_interval hval hτ q hi'
    have hm_lo : lo ≤ m_c := by
      have havg := pageCentroidScore_weighted_avg hval τ q
      have hge : p.W * lo ≤ p.W * m_c := by
        rw [havg, hval.W_eq, Finset.sum_mul]
        exact Finset.sum_le_sum (fun i hi' =>
          mul_le_mul_of_nonneg_left (hbr i hi').1 (le_of_lt (hval.prior_pos i hi')))
      exact le_of_mul_le_mul_left hge hval.W_pos
    have hm_hi : m_c ≤ hi := by
      have havg := pageCentroidScore_weighted_avg hval τ q
      have hle : p.W * m_c ≤ p.W * hi := by
        rw [havg, hval.W_eq, Finset.sum_mul]
        exact Finset.sum_le_sum (fun i hi' =>
          mul_le_mul_of_nonneg_left (hbr i hi').2 (le_of_lt (hval.prior_pos i hi')))
      exact le_of_mul_le_mul_left hle hval.W_pos
    have hchord_le : secantChord lo hi m_c ≤ Real.exp hi := by
      unfold secantChord
      by_cases heq : hi = lo
      · simp only [heq, ↓reduceIte, le_refl]
      · simp only [heq, ↓reduceIte]
        have hlt : lo < hi := lt_of_le_of_ne (hm_lo.trans hm_hi) (Ne.symm heq)
        have hden : 0 < hi - lo := sub_pos.mpr hlt
        have ha : 0 ≤ (hi - m_c) / (hi - lo) := div_nonneg (sub_nonneg.mpr hm_hi) (le_of_lt hden)
        have hexp_le : Real.exp lo ≤ Real.exp hi := Real.exp_le_exp.mpr (le_of_lt hlt)
        have hab : (hi - m_c) / (hi - lo) + (m_c - lo) / (hi - lo) = 1 := by
          rw [← add_div, show hi - m_c + (m_c - lo) = hi - lo by ring, div_self (ne_of_gt hden)]
        calc ((hi - m_c) / (hi - lo)) * Real.exp lo + ((m_c - lo) / (hi - lo)) * Real.exp hi
            ≤ ((hi - m_c) / (hi - lo)) * Real.exp hi + ((m_c - lo) / (hi - lo)) * Real.exp hi :=
              add_le_add (mul_le_mul_of_nonneg_left hexp_le ha) le_rfl
          _ = ((hi - m_c) / (hi - lo) + (m_c - lo) / (hi - lo)) * Real.exp hi := by ring
          _ = Real.exp hi := by rw [hab, one_mul]
    exact mul_le_mul_of_nonneg_left hchord_le (le_of_lt hval.W_pos)
  -- Show `‖yO‖₂² ≤ M_v²` and `‖yO - yD‖₂ ≤ 2 M_v * T / (ZO + T)`
  let Sopen : Finset (Sigma (fun _ : P => ι)) := opened.sigma (fun c => (pageOf c).members)
  let Sunref : Finset (Sigma (fun _ : P => ι)) := (pages \ opened).sigma (fun c => (pageOf c).members)
  have hyO_num : ∀ r : Fin dV, ZO * yO r =
      ∑ x ∈ Sopen, ω x.2 * Real.exp (τ * vecDot q (k x.2)) * v x.2 r := by
    intro r
    dsimp only [yO, remoteOmitPagedRetrieval]
    rw [Finset.sdiff_self, Finset.sum_empty, add_zero, mul_div_cancel₀ _ (ne_of_gt hZO_pos),
      Finset.sum_sigma]
  have hyO_norm : normSq yO ≤ M_v ^ 2 := by
    have hw_nn : ∀ x ∈ Sopen, 0 ≤ ω x.2 * Real.exp (τ * vecDot q (k x.2)) := fun x hx => by
      have ⟨hc, hj⟩ := Finset.mem_sigma.mp hx
      exact mul_nonneg (le_of_lt ((hpart.valid x.1 (hsub hc)).prior_pos x.2 hj)) (le_of_lt (Real.exp_pos _))
    have hv_op : ∀ x ∈ Sopen, normSq (v x.2) ≤ M_v ^ 2 := fun x hx => by
      have ⟨hc, hj⟩ := Finset.mem_sigma.mp hx
      exact hv x.2 (by rw [← hpart.cover]; exact Finset.mem_biUnion.mpr ⟨x.1, hsub hc, hj⟩)
    have hbound := weighted_sum_normSq_le Sopen _ (fun x => v x.2) M_v hw_nn hv_op
    have heq : normSq yO = normSq (fun r => ∑ x ∈ Sopen, ω x.2 * Real.exp (τ * vecDot q (k x.2)) * v x.2 r) / ZO ^ 2 := by
      unfold normSq
      have hpt : ∀ r : Fin dV, yO r ^ 2 =
          (∑ x ∈ Sopen, ω x.2 * Real.exp (τ * vecDot q (k x.2)) * v x.2 r) ^ 2 / ZO ^ 2 := by
        intro r
        have hr : yO r = (∑ x ∈ Sopen, ω x.2 * Real.exp (τ * vecDot q (k x.2)) * v x.2 r) / ZO := by
          rw [← hyO_num r, mul_div_cancel_left₀ _ (ne_of_gt hZO_pos)]
        rw [hr, div_pow]
      simp_rw [hpt, div_eq_mul_inv, ← Finset.sum_mul]
    rw [heq, div_le_iff₀ (sq_pos_of_pos hZO_pos)]
    have hWle : ∑ x ∈ Sopen, ω x.2 * Real.exp (τ * vecDot q (k x.2)) ≤ ZO := by
      rw [Finset.sum_sigma, hZO_eq]; linarith
    calc normSq (fun r => ∑ x ∈ Sopen, ω x.2 * Real.exp (τ * vecDot q (k x.2)) * v x.2 r)
        ≤ (∑ x ∈ Sopen, ω x.2 * Real.exp (τ * vecDot q (k x.2))) ^ 2 * M_v ^ 2 := hbound
      _ ≤ ZO ^ 2 * M_v ^ 2 :=
          mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (Finset.sum_nonneg hw_nn) hWle 2) (sq_nonneg _)
      _ = M_v ^ 2 * ZO ^ 2 := by ring
  have herr_coord : ∀ r : Fin dV,
      Zd * (yD r - yO r) =
        ∑ x ∈ Sunref, (ω x.2 * Real.exp (τ * vecDot q (k x.2))) * (v x.2 r - yO r) := by
    intro r
    have hnum_d : Zd * yD r =
        (∑ x ∈ Sopen, ω x.2 * Real.exp (τ * vecDot q (k x.2)) * v x.2 r) +
        (∑ x ∈ Sunref, ω x.2 * Real.exp (τ * vecDot q (k x.2)) * v x.2 r) := by
      dsimp only [yD, visibleDenseRetrieval]
      rw [mul_div_cancel₀ _ (ne_of_gt hZd_pos), Finset.sum_sigma, Finset.sum_sigma,
        ← hpart.cover, Finset.sum_biUnion hpart.disjoint, ← Finset.sum_sdiff hsub, add_comm]
    have hT_sig : ∑ x ∈ Sunref, ω x.2 * Real.exp (τ * vecDot q (k x.2)) = T :=
      Finset.sum_sigma _ _ _
    simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hT_sig]
    rw [hnum_d, ← hyO_num r, hZd_eq]
    ring
  have hw_un_nn : ∀ x ∈ Sunref, 0 ≤ ω x.2 * Real.exp (τ * vecDot q (k x.2)) := fun x hx => by
    have ⟨hc, hj⟩ := Finset.mem_sigma.mp hx
    exact mul_nonneg (le_of_lt ((hpart.valid x.1 (Finset.sdiff_subset hc)).prior_pos x.2 hj))
      (le_of_lt (Real.exp_pos _))
  have hv_un_sub : ∀ x ∈ Sunref, normSq (vecSub (v x.2) yO) ≤ (2 * M_v) ^ 2 := fun x hx => by
    have ⟨hc, hj⟩ := Finset.mem_sigma.mp hx
    have hjR : x.2 ∈ R := by
      rw [← hpart.cover]; exact Finset.mem_biUnion.mpr ⟨x.1, Finset.sdiff_subset hc, hj⟩
    exact normSq_vecSub_le_four_sq hMv (hv x.2 hjR) hyO_norm
  have hsum_sq := weighted_sum_normSq_le Sunref _ (fun x => vecSub (v x.2) yO) (2 * M_v) hw_un_nn hv_un_sub
  have hT_sig : ∑ x ∈ Sunref, ω x.2 * Real.exp (τ * vecDot q (k x.2)) = T := Finset.sum_sigma _ _ _
  rw [hT_sig] at hsum_sq
  have hT_bound : Real.sqrt (normSq (vecSub yO yD)) ≤ 2 * M_v * T / (ZO + T) := by
    have hlhs_eq : Zd ^ 2 * normSq (vecSub yO yD) =
        normSq (fun r => ∑ x ∈ Sunref, ω x.2 * Real.exp (τ * vecDot q (k x.2)) * vecSub (v x.2) yO r) := by
      rw [normSq_vecSub_comm]; unfold normSq vecSub; rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun r _ => by dsimp only; rw [← herr_coord r]; ring)
    have hsq : normSq (vecSub yO yD) ≤ (2 * M_v * T / (ZO + T)) ^ 2 := by
      rw [div_pow, le_div_iff₀ (sq_pos_of_pos (by linarith : 0 < ZO + T)), ← hZd_eq, mul_comm, hlhs_eq]
      linarith [show (2 * M_v * T) ^ 2 = T ^ 2 * (2 * M_v) ^ 2 by ring]
    exact Real.sqrt_le_iff.mpr
      ⟨div_nonneg (mul_nonneg (by linarith) hT_nn) (by linarith), hsq⟩
  -- Monotonicity of `t ↦ t / (ZO + t)` for `0 ≤ t1 ≤ t2`
  have hmono_frac : ∀ {t1 t2 : ℝ}, 0 ≤ t1 → t1 ≤ t2 →
      2 * M_v * t1 / (ZO + t1) ≤ 2 * M_v * t2 / (ZO + t2) := by
    intro t1 t2 ht1 hle
    rw [div_le_div_iff₀ (by linarith) (by linarith)]
    have hdiff : 0 ≤ 2 * M_v * ZO * (t2 - t1) :=
      mul_nonneg (mul_nonneg (by linarith) (le_of_lt hZO_pos)) (by linarith)
    linarith
  exact ⟨hZO_pos, hUsec_le_U,
    hT_bound.trans (hmono_frac hT_nn hT_le_Usec),
    hmono_frac (hT_nn.trans hT_le_Usec) hUsec_le_U⟩

end SecantMomentsAndRemoteTailOmission

end V67

end Chord
