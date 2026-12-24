-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.OutOfCoreStreamingTranspilerV80
import Chord.HadamardQuantAndResidentMegakernelV80
import Chord.CalibrationCoverageV80
import Chord.CompileTimeSwiGLUOptimalityV73
import Chord.VocabCompressionOptimalityV73
import Chord.RoPEEnvelopeAndTiltGainCertV80

/-!
# Chord v8.0 Module #65 — Universal Hub Zero-Shot Dense-to-MoE Surrogate Minimization, Certified Dynamic Neuron Selection & Conditional KL Transfer

Exact-real (`ℝ`), matrix-algebraic, combinatorial, and Unified Hub-space (`HubSpec`) formalization of
zero-backprop Dense-to-MoE / dynamic-sparse SwiGLU surrogate minimization, certified dynamic neuron
selection, and conditional terminal-KL transfer across ALL 7 canonical architectures in
`DenseAttentionBridge.family` (zero hardcoded model constants, zero `sorry`, `trustLevel = 0`):

1. **§1. Pruning Absorption (`W_down` Delta-Ridge) vs. Zero-Drop Symmetric Quantization:**
   - `floorSplit` (exact orthogonal projection + Pythagorean irreducible pruning floor
     `F (Y - A * D) = F (Y - A * Z) + F (A * (D - Z))`),
   - `dualFit` (universal Woodbury push-through `Aᵀ (A Aᵀ + μ I)⁻¹ Y = (Aᵀ A + μ I)⁻¹ Aᵀ Y`
     for all `μ > 0`, valid for both `w > n` and `w ≤ n`),
   - `absorb` (exact iff criterion `F (Y - A * fit A Y μ) < F Y ↔ Aᵀ Y ≠ 0`),
   - `halfStep` (nearest-code symmetric quantization bound: given nearest code `q`, `|q| ≤ Q` and
     `|x - q * Δ| ≤ Δ / 2`),
   - `quantWins` (exact Frobenius crossover for abstract feature/weight perturbations `E, D`:
     `F U + F V + 2 * frobInner U V < F R`),
   - `w8PayloadDominance` (for `0 < d`, ideal SwiGLU weight-payload crossover excluding scales and
     metadata: `3 * d * wFull < 6 * d * wKeep ↔ wFull < 2 * wKeep`).
2. **§2. Block-Partition Refinement, Static Clustering Obstruction & Affine-Router Blindness:**
   - `refineOracle` (exact nested partition refinement dominance `E_fine* ≤ E_coarse*`),
   - `excess` (exact symmetric-difference router excess decomposition `‖q‖² + 2 ⟨e, q⟩`),
   - `recover` (sufficient `gap_k / 2` score-perturbation oracle recovery via `topK_stable`),
   - `refinementReversalWitness` (operational 4-child witness proving parent-score conservation,
     coarse top-1 oracle optimality `16`, fine top-2 oracle optimality `9 < 16`, and noisy fine
     top-2 score separation yielding `25 > 16`),
   - `clusterGapBound`, `clusterGapWitness`, `unitRealized` (for EVERY balanced `E`-block partition
     with `0 < k < E, b ≥ 2`, an exact SwiGLU realization where neuron-level `top-(kb)` incurs `0`
     loss while EVERY `k`-block selection incurs `≥ min E (k * b) - k > 0` loss),
   - `affineRouterSwiGLUOblivion` (exact representational obstruction: on `(±1, 0), (0, ±1)`, ANY
     affine router `a x + b y + c` has exact zero signed cross-moment / covariance with
     `|SiLU(1) x| - |SiLU(1) y|`, making strict separation impossible even with infinite data).
3. **§3. Router-Consistent `W_down` Refit, Exact Dual Full-`d` RRR & Joint Schur Dominance:**
   - `routedFit` (exact proximal-ridge dominance over any oracle-fitted competitor failing the
     predicted-feature normal equation),
   - `dualM`, `dualGram`, `complete` (exposing `Lᵀ L = G X μ`), `sameGram`, `topModes`, `dualRRR`
     (exact global optimality of full-`d` rank-`≤ r` dual reduced-rank regression
     `B_r = fit X R μ * V_r * V_rᵀ` matching best rank-`≤ r` Frobenius approximation of
     `M = diag(√(κ_i / (κ_i + μ))) Qᵀ R`),
   - `jointSchurWitness` (operational scalar witness proving exact Step-1 refit minimality
     `D* = 1/2`, exact Step-2 frozen-`D` bypass minimality `B* = 1/4` (`obj = 3/8`), and strict
     global joint Schur dominance at `(1/3, 1/3)` (`obj = 1/3 < 3/8`)).
4. **§4. Certified Dynamic Neuron Selection, Exact-Real Split-Nibble Bit-Plane `W8` & Bandwidth Laws:**
   - `gateFirstSkipBound` (exact deterministic omitted-neuron tail bound via Cauchy-Schwarz plus
     exact zero-loss on `siluAct (g i) = 0`),
   - `sketchResidual`, `sketchScoreBand` (certified bilinear predictor error band using
     `siluAct_lipschitz_eleven_tenths`),
   - `candidateCover` (exact two-stage certified top-`K` oracle containment: given any candidate
     score lower bound `θ ≤ s j` (`∀ j ∈ C`), pruning `U i < θ` cannot exclude ANY true top-`K`
     neuron),
   - `softGateDistortion` (exact `(m - 1)^2` output-scaling and `((m^2 * siluAct (m * g) - siluAct g) * u)^2`
     pre+post-scaling squared distortion identities),
   - `gateFirstBandwidthSpeedup`, `bilinearBandwidthLedger` (ideal `B = 1` MLP weight-payload
     traffic laws before scale/index/alignment/cache metadata: Gate-First or Split-Nibble certified
     traffic `1 + α + ρ < 3` for `0 ≤ ρ ≤ α ≤ 1, ρ < 1`; separate `INT4` bilinear + `W8` direct
     traffic `1 + 3 * ρ` beating dense `W8` iff `ρ < 2/3` with `300/101 ≈ 2.97×` at `ρ = 0.34` and
     `12/5 = 2.40×` at `ρ = 0.50`),
   - `bitPlaneSplitSigned`, `bitPlaneSplit16`, `bitPlaneSplitOffset`, `bitPlaneSplitFullInt8`
     (exact lossless unique bit-plane decompositions: centered signed `q = 16·q_hi + q_lo` on
     `[-120, 119]` with `|q - 16·q_hi| ≤ 8`, AND full-range offset-binary `q = 16·(u_hi - 8) + u_lo`
     covering 100% of signed `INT8` `[-128, 127]` with strictly tighter midpoint error `≤ 15/2`),
   - `bitPlaneRowDot`, `bitPlaneDotExactAndError`, `bitPlaneFullInt8RowBridge`,
     `bitPlaneCertifiedCover` (exact-real Stage-2 dot-product reconstruction assuming cached Stage-1
     high-plane partial sums, L1/L2 coarse-vs-exact error bounds, symmetric `W8` (`[-127, 127]`)
     rebased `halfStep` -> `bitPlaneSplitFullInt8` -> `bitPlaneRowDot` bridge on the SAME codes, and
     end-to-end certified top-`K` cover whose threshold `θ = C.inf' hC L` is constructed PURELY from
     Stage-1 `qHi` projections with zero exact-score oracle assumption),
   - `bitPlaneStorageAndTraffic` (ideal weight-payload storage `1/2 + 1/2 = 1 < 3/2` excluding
     scales/metadata/buffers; direct bit-plane `1 + 2 * ρ` strictly beating dense `W8` (`3`) for
     `ρ < 1` and separate-INT4 (`1 + 3 * ρ`) for `ρ > 0` with `25/7 ≈ 3.57×` at `ρ = 0.34`,
     `3.00×` at `ρ = 0.50`, `18/7 ≈ 2.57×` at `ρ = 2/3`; certified bit-plane `1 + α + ρ` strictly
     beating dense `W8` (`3`) for `ρ < 1` and certified separate-INT4 (`1 + 2 * α + ρ`) for `α > 0`,
     and beating direct separate-INT4 (`1 + 3 * ρ`) iff `α < 2 * ρ`).
5. **§5. Sequential Cascade Recurrence, Drift Cancellation & Terminal-Fisher Surrogate DP:**
   - `cascadeBound` (exact multiplicative recurrence unrolling for `δ (i + 1) ≤ a i * δ i + e i`),
   - `cancel` (exact one-step incoming-drift cancellation `(S + Z) - (T + Y) = Z - (Y - (S - T))`),
   - `targetGain` (exact algebraic Frobenius ridge comparison `F e - F (e - q) = 2 * frobInner e q - F q`),
   - `fisherDP` (exact heterogeneous discrete Bellman optimality for supplied separable surrogate
     `∑ (J l)² E l` via `Vocab.jointBellman` on total padded selectors),
   - `starvation` (operational 2-layer feasible-allocation witness proving unweighted DP selects
     `(2, 3)`, Fisher-weighted DP selects `(3, 2)`, and the realized logit defect yields arbitrarily
     large `C`-fold exact binary-logit terminal KL blowup),
   - `sourceCap` (exact Cauchy-Schwarz transfer from `∑ J_l² E_l` to terminal logit oscillation).
6. **§6. Transitive 7-Architecture Universal Hub Bridges & Kernel-Reducible Policy Ledger:**
   - `MoELaw`, `sevenZeroShotMoEBridge`, `surrogateToDecoding` (inheriting Module `#64`'s
     `sevenRoPEEnvelopeAndTiltBridge`, `sevenExecutableBridge`, `sequential_compound`, `EX06`,
     and conditionally transferring supplied layerwise surrogate bounds `∑ J_l² E_l` + `R_out`
     into full `#61` `Decoding` incl. terminal `klSoftmax` across all 7 architectures in
     `DenseAttentionBridge.family`),
   - `sevenGateFirst`, `sevenBitPlaneCertified` (binding `ExecutableHub.swigluOut B x` directly to
     `gateFirstSkipBound` and purely Stage-1 certified bit-plane candidate containment across all
     7 architectures),
   - `policyTuple65`, `policyLedger65`, `policyCertCoupling65` (kernel-reducible 10-tuple integer
     policy ledger coupled directly to `halfStep` + `bitPlaneFullInt8RowBridge` on the same `INT8`
     codes, `sketchScoreBand`, `bilinearBandwidthLedger`, and `bitPlaneStorageAndTraffic`, mechanically
     extracted via `Kernel.whnf` in `ExportSpecsV80Ext`).
-/

namespace Chord.V80.ZeroShotDenseToMoEKLD
noncomputable section

open Finset Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V73 Chord.V73.UnifiedRep
open ParetoHub ExecutableHub NativeMTPKernel DenseAttentionBridge AttentionAccuracyAndScalingLaw
open WideCellVarianceCert RoPEEnvelopeAndTiltCert
open scoped RealInnerProductSpace

variable {n d w v r m L : ℕ} {μ : ℝ}

/-- Frobenius squared norm shorthand `‖A‖_F²` on rectangular matrices `Rect n d`. -/
abbrev F (A : Rect n d) : ℝ := frobSqRect A

/-- Regularized primal normal matrix `Aᵀ A + μ I_w`. -/
def G (A : Rect n w) (μ : ℝ) : Rect w w := A.transpose * A + μ • (1 : Rect w w)

/-- Closed-form primal ridge estimator `(Aᵀ A + μ I_w)⁻¹ Aᵀ Y`. -/
def fit (A : Rect n w) (Y : Rect n d) (μ : ℝ) : Rect w d := (G A μ)⁻¹ * (A.transpose * Y)

/-! ## §1. Pruning Absorption (`W_down` Delta-Ridge) vs. Zero-Drop Symmetric Quantization -/

/-- Exact Pythagorean pruning-floor decomposition: for any retained feature matrix `A` and dropped
output target `Y`, there exists `Z` with `Aᵀ (Y - A Z) = 0` such that EVERY down-projection
correction `D` satisfies `F (Y - A D) = F (Y - A Z) + F (A (D - Z))`. -/
theorem floorSplit (A : Rect n w) (Y : Rect n d) :
    ∃ Z : Rect w d, A.transpose * (Y - A * Z) = 0 ∧
      ∀ D : Rect w d, F (Y - A * D) = F (Y - A * Z) + F (A * (D - Z)) := by
  let K := LinearMap.range A.toEuclideanLin
  let y : Fin d → Chord.V67.Vec n := fun j => WithLp.toLp 2 (Y.col j)
  have ex (j : Fin d) : ∃ z, A.toEuclideanLin z = K.starProjection (y j) :=
    K.starProjection_apply_mem (y j)
  choose z hz using ex
  let Z : Rect w d := Matrix.of fun i j => (z j).ofLp i
  have hZ : A.transpose * (Y - A * Z) = 0 := by
    ext i j
    let u := y j - A.toEuclideanLin (z j)
    have hu : u ∈ Kᗮ := by
      unfold u
      rw [hz]
      exact Submodule.sub_starProjection_mem_orthogonal _
    let x := A.transpose.toEuclideanLin u
    have he := (K.mem_orthogonal _).mp hu _ (show A.toEuclideanLin x ∈ K from ⟨x, rfl⟩)
    rw [toEuclideanLin_adjoint] at he
    have hx : x = 0 := inner_self_eq_zero.mp he
    have hh : x.ofLp i = 0 := by rw [hx]; rfl
    have hu' : u.ofLp = (Y - A * Z).col j := by
      funext k
      change Y k j - (A.toEuclideanLin (z j)).ofLp k = Y k j - (A * Z) k j
      rw [toEuclideanLin_ofLp]
      rfl
    unfold x at hh
    rw [toEuclideanLin_ofLp, hu'] at hh
    exact hh
  refine ⟨Z, hZ, fun D => ?_⟩
  have hn : (A.transpose * A + (1 : ℝ) • (1 : Rect w w)) * (Z.transpose - Z.transpose).transpose =
      A.transpose * (Y - A * Z.transpose.transpose) := by simp [hZ]
  have he := (proximal_ridge_normal_eq A Y Z.transpose Z.transpose zero_lt_one).1 hn D.transpose
  simp only [proxRidgeObj, Matrix.transpose_transpose, ← Matrix.transpose_sub,
    sub_self, one_mul] at he
  have hz0 : frobSqRect (0 : Rect d w) = 0 := by simp [frobSqRect, frobInner]
  have hn' (U V : Rect n d) : F (U - V) = F (V - U) := by
    unfold F frobSqRect frobInner
    refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
    simp only [Matrix.sub_apply]
    ring
  rw [hn' Y _, hn' Y (A * Z)]
  unfold F
  rw [hz0] at he
  linarith only [he]

/-- Universal Woodbury push-through identity for every `μ > 0` and arbitrary dimensions `(n, w)`:
`Aᵀ (A Aᵀ + μ I_n)⁻¹ Y = (Aᵀ A + μ I_w)⁻¹ Aᵀ Y`. -/
theorem dualFit (A : Rect n w) (Y : Rect n d) (hμ : 0 < μ) :
    A.transpose * ((A * A.transpose + μ • (1 : Rect n n))⁻¹ * Y) = fit A Y μ := by
  have hi := (proximal_ridge_gram_posDef_invertible A Y 0 hμ).2.2.2.2.2.1
  have hj := (proximal_ridge_gram_posDef_invertible A.transpose (0 : Rect w d) 0 hμ).2.2.2.2.2.1
  rw [Matrix.transpose_transpose] at hj
  let K := A * A.transpose + μ • (1 : Rect n n)
  have h := OutOfCoreStreaming.OOC48 A Y (K⁻¹ * Y) μ
    (by rw [← Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hj, Matrix.one_mul])
  unfold fit G
  rw [← h, ← Matrix.mul_assoc _ (A.transpose * A + μ • (1 : Rect w w)),
    Matrix.nonsing_inv_mul _ hi, Matrix.one_mul]

/-- Exact strict ridge-absorption criterion (`μ > 0`): closed-form `W_down` ridge strictly reduces
calibration residual iff `Aᵀ Y ≠ 0`. -/
theorem absorb (A : Rect n w) (Y : Rect n d) (hμ : 0 < μ) :
    F (Y - A * fit A Y μ) < F Y ↔ A.transpose * Y ≠ 0 := by
  have hi := (proximal_ridge_gram_posDef_invertible A Y 0 hμ).2.2.2.2.2.1
  have hn : (A.transpose * A + μ • (1 : Rect w w)) * (fit A Y μ).transpose.transpose =
      A.transpose * Y := by
    unfold fit G
    rw [Matrix.transpose_transpose, ← Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hi, Matrix.one_mul]
  constructor
  · intro hl hz
    simp [fit, hz] at hl
  · intro hnz
    have ne : (fit A Y μ).transpose ≠ 0 := by
      intro hd
      rw [hd, Matrix.transpose_zero, Matrix.mul_zero] at hn
      exact hnz hn.symm
    simpa [F] using (feedback_drop A Y _ hμ hn).2.2.1 ne

/-- Nearest-code symmetric quantization bound: assuming `Δ > 0`, `|x| ≤ Q * Δ`, and nearest-integer
code optimality `∀ z, |x - q * Δ| ≤ |x - z * Δ|`, we have `|q| ≤ Q` and `|x - q * Δ| ≤ Δ / 2`
(specializing to `Q = 127` for symmetric `W8`). -/
theorem halfStep (x Δ : ℝ) (Q : ℕ) (hd : 0 < Δ) (hx : |x| ≤ Q * Δ)
    (q : ℤ) (hq : ∀ z : ℤ, |x - q * Δ| ≤ |x - z * Δ|) :
    |q| ≤ (Q : ℤ) ∧ |x - q * Δ| ≤ Δ / 2 := by
  have he : |x - q * Δ| ≤ Δ / 2 := by
    refine (hq (round (x / Δ))).trans ?_
    have e := mul_le_mul_of_nonneg_right (abs_sub_round (x / Δ)) hd.le
    rw [← abs_of_pos hd, ← abs_mul, abs_of_pos hd, sub_mul, div_mul_cancel₀ _ hd.ne'] at e
    linarith
  refine ⟨?_, he⟩
  have h : |(q : ℝ)| < (Q : ℝ) + 1 := by
    apply (mul_lt_mul_iff_left₀ hd).mp
    rw [← abs_of_pos hd, ← abs_mul, abs_of_pos hd]
    have ht := abs_sub_abs_le_abs_sub (q * Δ) x
    rw [abs_sub_comm] at ht
    linarith
  have ht : |q| < (Q : ℤ) + 1 := by exact_mod_cast h
  omega

/-- Exact Frobenius crossover for abstract feature perturbation `E` and weight perturbation `D`
against pruning residual `R`: `F ((A + E)(W + D)ᵀ - A Wᵀ) < F R` iff
`F (A Dᵀ) + F (E (W + D)ᵀ) + 2 ⟨A Dᵀ, E (W + D)ᵀ⟩_F < F R`. -/
theorem quantWins (A E : Rect n w) (W D : Rect d w) (R : Rect n d) :
    let U := A * D.transpose
    let V := E * (W + D).transpose
    F ((A + E) * (W + D).transpose - A * W.transpose) < F R ↔
      F U + F V + 2 * frobInner U V < F R := by
  intro U V
  have h : (A + E) * (W + D).transpose - A * W.transpose = U + V := by
    unfold U V
    rw [Matrix.add_mul, Matrix.transpose_add, Matrix.mul_add A]
    abel
  rw [h]
  suffices F (U + V) = F U + F V + 2 * frobInner U V by rw [this]
  unfold F frobSqRect frobInner
  simp only [← sum_add_distrib, mul_sum]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  rw [Matrix.add_apply]
  ring

/-- Ideal SwiGLU weight-payload crossover (excluding scales, metadata, and shared-core buffers):
zero-drop `W8` (`3 * d * wFull` bytes) uses strictly fewer payload bytes than pruned `BF16`
(`6 * d * wKeep` bytes) iff `wFull < 2 * wKeep` (i.e., `wKeep > wFull / 2`). -/
theorem w8PayloadDominance {d wFull wKeep : ℕ} (hd : 0 < d) :
    3 * d * wFull < 6 * d * wKeep ↔ wFull < 2 * wKeep := by
  have hmul : 6 * d * wKeep = 3 * d * (2 * wKeep) := by ring
  rw [hmul]
  exact Nat.mul_lt_mul_left (by omega : 0 < 3 * d)

/-! ## §2. Block-Partition Refinement, Static Clustering Obstruction & Affine-Router Blindness -/

/-- Squared vector reconstruction miss `‖y - ∑_{i ∈ S} a i‖₂²` for a selected support `S`. -/
def miss {ι : Type} (y : RVec d) (a : ι → RVec d) (S : Finset ι) : ℝ :=
  normSq (y - ∑ i ∈ S, a i)

/-- Exact nested partition-refinement dominance: splitting each coarse expert into `m` fine sub-experts
at matched active width `U.card = S.card * m` weakly improves the true reconstruction oracle. -/
theorem refineOracle (y : RVec d) (a : Fin n × Fin m → RVec d)
    (S : Finset (Fin n)) (U : Finset (Fin n × Fin m))
    (opt : U.card = S.card * m ∧ ∀ V, Finset.card V = U.card → miss y a U ≤ miss y a V) :
    miss y a U ≤ miss y (fun i => ∑ j, a (i, j)) S := by
  have h := opt.2 (S ×ˢ univ) (by simp [opt.1])
  simpa only [miss, sum_product] using h

/-- Exact symmetric-difference router excess decomposition: for any reference mask `S` and predicted
mask `U`, `miss y a U - miss y a S = ‖q‖₂² + 2 ⟨e, q⟩` where `e = y - ∑_{S} a` and
`q = ∑_{S \ U} a - ∑_{U \ S} a`. -/
theorem excess (y : RVec d) (a : Fin n → RVec d) (S U : Finset (Fin n)) :
    let e := y - ∑ i ∈ S, a i
    let q := (∑ i ∈ S \ U, a i) - ∑ i ∈ U \ S, a i
    miss y a U - miss y a S = normSq q + 2 * dotProduct e q := by
  intro e q
  have h : y - ∑ i ∈ U, a i = e + q := by
    have hs := sum_sdiff (show S ∩ U ⊆ S from inter_subset_left) (f := a)
    have hu := sum_sdiff (show S ∩ U ⊆ U from inter_subset_right) (f := a)
    rw [show S \ (S ∩ U) = S \ U by ext; simp] at hs
    rw [show U \ (S ∩ U) = U \ S by ext; simp] at hu
    unfold e q
    rw [← hs, ← hu]
    abel
  unfold miss
  rw [h]
  change normSq (e + q) - normSq e = _
  simp only [normSq, dotProduct, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [Pi.add_apply]
  ring

/-- Sufficient `gap_k / 2` score-perturbation oracle-recovery theorem: if `|p i - s i| ≤ ε` for every
expert `i` and the top-`k` score gap strictly exceeds `2 * ε`, then predicted top-`k` recovers the
exact oracle set `S`. -/
theorem recover (c : Rule) (s p : RVec n) (S : Finset (Fin n)) (ε : ℝ)
    (hm : c.m = 0) (hp : c.p = 1) (hk : 0 < c.k) (hc : S.card = c.k)
    (he : ∀ i, |p i - s i| ≤ ε)
    (hg : ∀ i ∈ S, ∀ j ∉ S, s j + 2 * ε < s i) :
    kept c univ s = S ∧ kept c univ p = S := by
  apply topK_stable (a := -ε) (b := ε) hm hp hk (subset_univ _) hc
  · exact fun i _ => abs_le.mp (he i)
  · intro i hi j _ hj
    linarith [hg i hi j hj]

/-- Operational 4-child scalar refinement-reversal witness (illustrating the mechanism by which finer
partitioning can degrade a noisy router): with children `(7, 2) | (3, 1)`, dense target `13`, and
noisy fine scores `(7, 2) | (3/2, 5/2)` conserving exact parent sums `(9, 4)`, proves:
1. exact parent-score conservation `∀ i, ∑ j, p (i, j) = ∑ j, s (i, j)`,
2. coarse top-1 (`{0}`) is globally optimal among all 1-block selections (`miss = 16`),
3. fine oracle (`{(0, 0), (1, 0)}`) is globally optimal among all 2-child selections (`miss = 9 < 16`),
4. noisy fine top-2 (`{(0, 0), (1, 1)}`) strictly dominates every excluded fine score under `p` yet
   incurs `miss = 25 > 16`. -/
theorem refinementReversalWitness :
    let y : RVec 1 := ![13]
    let a : Fin 2 × Fin 2 → RVec 1 := fun q =>
      match q with
      | (0, 0) => ![7]
      | (0, 1) => ![2]
      | (1, 0) => ![3]
      | (1, 1) => ![1]
    let coarse : Fin 2 → RVec 1 := fun i => ∑ j : Fin 2, a (i, j)
    let s : Fin 2 × Fin 2 → ℝ := fun q => a q 0
    let p : Fin 2 × Fin 2 → ℝ := fun q =>
      match q with
      | (0, 0) => 7
      | (0, 1) => 2
      | (1, 0) => 3 / 2
      | (1, 1) => 5 / 2
    let sCoarse : Finset (Fin 2) := {0}
    let sFine : Finset (Fin 2 × Fin 2) := {(0, 0), (1, 0)}
    let sNoisy : Finset (Fin 2 × Fin 2) := {(0, 0), (1, 1)}
    (∀ i : Fin 2, ∑ j : Fin 2, p (i, j) = ∑ j : Fin 2, s (i, j)) ∧
    (sCoarse.card = 1 ∧ ∀ S : Finset (Fin 2), S.card = 1 → miss y coarse sCoarse ≤ miss y coarse S) ∧
    (sFine.card = 2 ∧ ∀ U : Finset (Fin 2 × Fin 2), U.card = 2 → miss y a sFine ≤ miss y a U) ∧
    (sNoisy.card = 2 ∧ ∀ u ∈ sNoisy, ∀ v ∉ sNoisy, p v < p u) ∧
    miss y coarse sCoarse = 16 ∧ miss y a sFine = 9 ∧ miss y a sNoisy = 25 ∧
    miss y a sFine < miss y coarse sCoarse ∧ miss y coarse sCoarse < miss y a sNoisy := by
  intro y a coarse s p sCoarse sFine sNoisy
  have hcons : ∀ i : Fin 2, ∑ j : Fin 2, p (i, j) = ∑ j : Fin 2, s (i, j) := by
    intro i
    fin_cases i
    · simp [Fin.sum_univ_two, p, s, a]
    · simp [Fin.sum_univ_two, p, s, a]; norm_num
  have hmc : miss y coarse sCoarse = 16 := by
    simp [miss, normSq, coarse, a, y, sCoarse, Fin.sum_univ_two]
    norm_num
  have hmf : miss y a sFine = 9 := by
    have hne : ((0 : Fin 2), (0 : Fin 2)) ≠ ((1 : Fin 2), (0 : Fin 2)) := by decide
    simp [miss, normSq, a, y, sFine, Finset.sum_pair hne]
    norm_num
  have hmn : miss y a sNoisy = 25 := by
    have hne : ((0 : Fin 2), (0 : Fin 2)) ≠ ((1 : Fin 2), (1 : Fin 2)) := by decide
    simp [miss, normSq, a, y, sNoisy, Finset.sum_pair hne]
    norm_num
  have hoptC : ∀ S : Finset (Fin 2), S.card = 1 → miss y coarse sCoarse ≤ miss y coarse S := by
    intro S hS
    obtain ⟨i, rfl⟩ := Finset.card_eq_one.mp hS
    rw [hmc]
    fin_cases i <;> simp [miss, normSq, coarse, a, y, Fin.sum_univ_two] <;> norm_num
  have hoptF : ∀ U : Finset (Fin 2 × Fin 2), U.card = 2 → miss y a sFine ≤ miss y a U := by
    intro U hU
    obtain ⟨u, v, huv, rfl⟩ := Finset.card_eq_two.mp hU
    rw [hmf]
    rcases u with ⟨u1, u2⟩
    rcases v with ⟨v1, v2⟩
    fin_cases u1 <;> fin_cases u2 <;> fin_cases v1 <;> fin_cases v2
    all_goals first
      | exact False.elim (huv rfl)
      | (simp [miss, normSq, a, y]; norm_num)
  have hsep : ∀ u ∈ sNoisy, ∀ v ∉ sNoisy, p v < p u := by
    intro u hu v hv
    rcases u with ⟨u1, u2⟩
    rcases v with ⟨v1, v2⟩
    fin_cases u1 <;> fin_cases u2 <;> fin_cases v1 <;> fin_cases v2
    all_goals simp_all [sNoisy, p]
    all_goals norm_num
  refine ⟨hcons, ⟨by decide, hoptC⟩, ⟨by decide, hoptF⟩, ⟨by decide, hsep⟩,
    hmc, hmf, hmn, ?_, ?_⟩ <;> linarith

/-- General score-gap lower bound comparing neuron-level top-`K` support `A` against any equal-size
block-constrained support `U`: `|A \ U| * (hi - lo) ≤ ∑_{i ∈ A} s i - ∑_{i ∈ U} s i`. -/
theorem clusterGapBound {ι : Type} [DecidableEq ι] (s : ι → ℝ)
    (A U : Finset ι) (hc : A.card = U.card) (lo hi : ℝ)
    (ha : ∀ i ∈ A \ U, hi ≤ s i) (hu : ∀ i ∈ U \ A, s i ≤ lo) :
    ((A \ U).card : ℝ) * (hi - lo) ≤ ∑ i ∈ A, s i - ∑ i ∈ U, s i := by
  rw [← sum_sdiff_sub_sum_sdiff, mul_sub]
  have h := sum_le_card_nsmul _ _ _ hu
  rw [← card_sdiff_comm hc, nsmul_eq_mul] at h
  exact sub_le_sub (by simpa only [nsmul_eq_mul] using card_nsmul_le_sum _ _ _ ha) h

/-- Union of all neuron indices belonging to a chosen set `B` of balanced blocks of width `b`. -/
def blockRows {ι : Type} {E b : ℕ} (p : Fin E × Fin b ≃ ι) (B : Finset (Fin E)) : Finset ι :=
  (B ×ˢ (univ : Finset (Fin b))).map p.toEmbedding

/-- Unit omission loss counting active neurons in `A` omitted by selected support `S`. -/
def unitLoss {ι : Type} [DecidableEq ι] (A S : Finset ι) : ℝ := ∑ _i ∈ A \ S, (1 : ℝ)

/-- Universal irreducible block-clustering penalty (`∀ partition, ∃ active set A`): for EVERY balanced
`E`-block partition of width `b ≥ 2` and `0 < k < E`, there exists an active set `A` of size `k * b`
where neuron-level `top-(kb)` incurs `0` loss while EVERY `k`-block selection (even an exact block
oracle!) incurs strictly positive loss `≥ min E (k * b) - k > 0`. -/
theorem clusterGapWitness {ι : Type} [DecidableEq ι] {E b k : ℕ}
    (p : Fin E × Fin b ≃ ι) (hk : 0 < k) (he : k < E) (hb : 2 ≤ b) :
    ∃ A : Finset ι, #A = k * b ∧ unitLoss A A = 0 ∧ ∀ B : Finset (Fin E), #B ≤ k →
      #(blockRows p B) = #B * b ∧ 0 < unitLoss A (blockRows p B) ∧
      ((min E (k * b) - k : ℕ) : ℝ) ≤ unitLoss A (blockRows p B) := by
  let j : Fin b := ⟨0, by omega⟩
  let f : Fin E ↪ ι := ⟨fun i => p (i, j), fun _ _ h => congrArg Prod.fst (p.injective h)⟩
  obtain ⟨R, _, hr⟩ := exists_subset_card_eq (show min E (k * b) ≤ #(univ : Finset (Fin E)) by simp)
  have hs : R.map f ⊆ blockRows p univ := by
    intro x hx
    obtain ⟨i, _, rfl⟩ := mem_map.mp hx
    exact mem_map.mpr ⟨(i, j), by simp, rfl⟩
  obtain ⟨A, ha, _, hc⟩ := exists_subsuperset_card_eq hs (n := k * b) (by simp [hr])
    (by simpa [blockRows] using Nat.mul_le_mul_right b he.le)
  refine ⟨A, hc, by simp [unitLoss], ?_⟩
  intro B hB
  have hsub : (R \ B).map f ⊆ A \ blockRows p B := by
    intro x hx
    obtain ⟨i, hi, rfl⟩ := mem_map.mp hx
    obtain ⟨hiR, hiB⟩ := mem_sdiff.mp hi
    refine mem_sdiff.mpr ⟨ha (mem_map.mpr ⟨i, hiR, rfl⟩), ?_⟩
    intro h
    obtain ⟨z, hz, hz'⟩ := mem_map.mp h
    have heq : z = (i, j) := p.injective hz'
    subst z
    exact hiB (mem_product.mp hz).1
  have hc' := card_le_card hsub
  rw [card_map] at hc'
  have := card_le_card_sdiff_add_card (s := R) (t := B)
  have hm := Nat.mul_le_mul_left k hb
  have h : min E (k * b) - k ≤ #(A \ blockRows p B) := by omega
  exact ⟨by simp [blockRows], by simp [unitLoss, show 0 < #(A \ blockRows p B) by omega],
    by simpa [unitLoss] using h⟩

/-- Exact SwiGLU realization of `unitLoss`: any active set `A` is realized by `swigluScalar 1 (u i)`
with strictly higher magnitude on `A` and exact omission error `(∑ i, y i) - ∑ i ∈ S, y i = unitLoss A S`. -/
theorem unitRealized {ι : Type} [Fintype ι] [DecidableEq ι] (A : Finset ι) :
    ∃ u : ι → ℝ,
      let y := fun i => swigluScalar 1 (u i)
      (∀ i ∈ A, ∀ j ∉ A, |y j| < |y i|) ∧
      ∀ S : Finset ι, (∑ i, y i) - ∑ i ∈ S, y i = unitLoss A S := by
  refine ⟨fun i => if i ∈ A then (siluAct 1)⁻¹ else 0, ?_⟩
  intro y
  have hp : siluAct 1 ≠ 0 := by unfold siluAct; positivity
  have hy (i : ι) : y i = if i ∈ A then 1 else 0 := by
    by_cases h : i ∈ A <;> simp [y, swigluScalar, h, hp]
  constructor
  · intro i hi j hj
    simp [hy, hi, hj]
  · intro S
    simp only [hy, sum_ite_mem, univ_inter, unitLoss]
    rw [← sum_sdiff_eq_sub (show S ∩ A ⊆ A from inter_subset_right)]
    congr 1
    ext i
    simp

/-- Exact affine-router representational obstruction on SwiGLU: on the four equiprobable inputs
`(±1, 0), (0, ±1)`, EVERY affine router score difference `r(x, y) = a x + b y + c` has exact zero
signed cross-moment (and zero covariance on the symmetric 4-point support) with the SwiGLU magnitude
difference `m(x, y) = |swigluScalar 1 x| - |swigluScalar 1 y|` and therefore CANNOT strictly separate
the two neurons even with infinite calibration data. -/
theorem affineRouterSwiGLUOblivion (a b c : ℝ) :
    let m := fun x y : ℝ => |swigluScalar 1 x| - |swigluScalar 1 y|
    let r := fun x y : ℝ => a * x + b * y + c
    let z := fun x y => m x y * r x y
    0 < m 1 0 ∧ m (-1) 0 = m 1 0 ∧ m 0 1 = -m 1 0 ∧ m 0 (-1) = -m 1 0 ∧
    z 1 0 + z (-1) 0 + z 0 1 + z 0 (-1) = 0 ∧
    ¬ (0 < z 1 0 ∧ 0 < z (-1) 0 ∧ 0 < z 0 1 ∧ 0 < z 0 (-1)) := by
  dsimp only
  simp only [swigluScalar, mul_zero, mul_one, mul_neg, abs_neg, abs_zero, sub_zero,
    zero_sub, add_zero, zero_add, true_and]
  refine ⟨by unfold siluAct; positivity, by ring, ?_⟩
  rintro ⟨h₁, h₂, h₃, h₄⟩
  linarith

/-! ## §3. Router-Consistent `W_down` Refit, Exact Dual Full-`d` RRR & Joint Schur Dominance -/

/-- Exact proximal-ridge router-consistency dominance (`μ > 0`): fitting `P` on the deployed
predicted features `A = A_pred` strictly beats any oracle-fitted competitor `O` in proximal
objective `proxRidgeObj A Y W μ` iff `O` fails the predicted-feature normal equation. -/
theorem routedFit (A : Rect n w) (Y : Rect n d) (W O : Rect d w) (hμ : 0 < μ) :
    let b := A.transpose * (Y - A * W.transpose)
    let P := W + (fit A (Y - A * W.transpose) μ).transpose
    proxRidgeObj A Y W μ P < proxRidgeObj A Y W μ O ↔ G A μ * (O - W).transpose ≠ b := by
  intro b P
  have hi := (proximal_ridge_gram_posDef_invertible A Y W hμ).2.2.2.2.2.1
  have hn : G A μ * (P - W).transpose = b := by
    unfold P fit G b
    rw [add_sub_cancel_left, Matrix.transpose_transpose, ← Matrix.mul_assoc,
      Matrix.mul_nonsing_inv _ hi, Matrix.one_mul]
  have h := proximal_ridge_normal_eq A Y W P hμ
  constructor
  · intro lt ho
    exact lt.not_ge ((proximal_ridge_normal_eq A Y W O hμ).2.1.mpr ho P)
  · intro ne
    refine lt_of_le_of_ne (h.2.1.mpr hn O) ?_
    intro eq
    exact ne (by rw [h.2.2 hn O eq.symm]; exact hn)

/-- Dual whitened kernel-projected target `M = diag(√(κ_i / (κ_i + μ))) Qᵀ R` built solely from the
`[n, n]` dual Gram eigen-decomposition of `X Xᵀ`. -/
def dualM (X : Rect n w) (R : Rect n d) (μ : ℝ) : Rect n d :=
  let k := svdEigVal X.transpose
  let Qt : Rect n n := Matrix.of fun i j => (svdRightBasis X.transpose i).ofLp j
  Matrix.diagonal (fun i => Real.sqrt (k i / (k i + μ))) * Qt * R

open Matrix in
/-- Exact dual Gram identity: `(dualM X R μ)ᵀ (dualM X R μ) = Rᵀ (X * fit X R μ)` for all `μ > 0`. -/
theorem dualGram (X : Rect n w) (R : Rect n d) (hμ : 0 < μ) :
    (dualM X R μ).transpose * dualM X R μ = R.transpose * (X * fit X R μ) := by
  let k := svdEigVal X.transpose
  let Q : Rect n n := Matrix.of fun i j => (svdRightBasis X.transpose i).ofLp j
  let f := fun i => Real.sqrt (k i / (k i + μ))
  let K := X * X.transpose
  have ho : Q * Q.transpose = 1 := by
    ext i j
    have e : inner ℝ (svdRightBasis X.transpose j) (svdRightBasis X.transpose i) =
        if i = j then 1 else 0 := by
      by_cases h : i = j
      · subst j
        simp [(svdRightBasis X.transpose).orthonormal.1]
      · simpa [h] using (svdRightBasis X.transpose).orthonormal.2 (Ne.symm h)
    rw [EuclideanSpace.inner_eq_star_dotProduct, star_trivial] at e
    rw [one_apply]
    exact e
  have ho' := mul_eq_one_comm.mp ho
  have he : Q * K = diagonal k * Q := by
    ext i j
    have eig : (X.transpose.transpose * X.transpose).toEuclideanLin (svdRightBasis X.transpose i) =
        k i • svdRightBasis X.transpose i :=
      (gram_isSymmetric X.transpose).apply_eigenvectorBasis finrank_euclideanSpace_fin i
    rw [transpose_transpose] at eig
    have e := congrArg (fun v : Chord.V67.Vec n => v.ofLp j) eig
    dsimp only at e
    rw [toEuclideanLin_ofLp] at e
    rw [diagonal_mul]
    have ht : K.transpose = K := by simp [K]
    rw [← ht, mul_apply]
    simp only [transpose_apply]
    simp_rw [mul_comm (Q i _)]
    exact e
  let U := (K + μ • (1 : Rect n n))⁻¹ * R
  have hj := (proximal_ridge_gram_posDef_invertible X.transpose (0 : Rect w d) 0 hμ).2.2.2.2.2.1
  rw [transpose_transpose] at hj
  have hu : (K + μ • 1) * U = R := by
    unfold U
    rw [← Matrix.mul_assoc, mul_nonsing_inv _ hj, Matrix.one_mul]
  have hn : Q * R = diagonal k * (Q * U) + μ • (Q * U) := by
    conv =>
      lhs
      rw [← hu, Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul, Matrix.mul_add, Matrix.mul_smul,
        ← Matrix.mul_assoc, he, Matrix.mul_assoc]
  have hx : diagonal f * (diagonal f * (Q * R)) = Q * (K * U) := by
    rw [hn, ← Matrix.mul_assoc Q K, he, Matrix.mul_assoc]
    ext i j
    simp only [diagonal_mul, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
    have hi : 0 ≤ k i := svdEigVal_nonneg _ _
    have hsq : (f i) ^ 2 = k i / (k i + μ) := Real.sq_sqrt (by positivity)
    rw [← mul_assoc, ← sq, hsq, ← add_mul]
    field_simp
  rw [← dualFit X R hμ]
  change (diagonal f * Q * R).transpose * (diagonal f * Q * R) =
    R.transpose * (X * (X.transpose * U))
  rw [← Matrix.mul_assoc X, transpose_mul, transpose_mul, diagonal_transpose]
  simp only [Matrix.mul_assoc]
  rw [hx, ← Matrix.mul_assoc Q.transpose, ho', Matrix.one_mul]
  rw [← Matrix.mul_assoc X]

open Matrix in
/-- Exact square-completion whitening identity for full-`d` regularized regression: constructs
invertible `L` (`L * Li = 1`, `Li * L = 1`, `Lᵀ L = G X μ`) such that `(L B)ᵀ (L B) = Mᵀ M` and
`F (X C - R) + μ F C = F R - F M + F (L (B - C))` for every `C`. -/
theorem complete (X : Rect n w) (R : Rect n d) (hμ : 0 < μ) :
    let B := fit X R μ
    let M := dualM X R μ
    ∃ L Li : Rect w w, L * Li = 1 ∧ Li * L = 1 ∧ L.transpose * L = G X μ ∧
      (L * B).transpose * (L * B) = M.transpose * M ∧
      ∀ C : Rect w d, F (X * C - R) + μ * F C = F R - F M + F (L * (B - C)) := by
  intro B M
  have hi := (proximal_ridge_gram_posDef_invertible X R 0 hμ)
  have hp : (G X μ).PosDef := hi.2.1
  obtain ⟨Li, L, hl, hiL⟩ := CalibrationCoverage.whitening hp
  have hL := mul_eq_one_comm.mp hiL
  have hg : L.transpose * L = G X μ := by
    have e := congrArg (fun Z : Rect w w => L.transpose * Z * L) hl
    rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, ← transpose_mul, hiL, transpose_one,
      Matrix.one_mul, Matrix.mul_assoc, hiL, Matrix.mul_one, Matrix.mul_one] at e
    exact e.symm
  have hn : G X μ * B = X.transpose * R := by
    unfold B fit G
    rw [← Matrix.mul_assoc, mul_nonsing_inv _ hi.2.2.2.2.2.1, Matrix.one_mul]
  have he : (L * B).transpose * (L * B) = M.transpose * M := by
    rw [transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc L.transpose, hg, hn]
    have e : M.transpose * M = R.transpose * (X * B) := dualGram X R hμ
    have et := congrArg Matrix.transpose e
    simp only [transpose_mul, transpose_transpose] at et
    rw [← Matrix.mul_assoc, ← et]
  refine ⟨L, Li, hL, hiL, hg, he, ?_⟩
  have tr {a b : ℕ} (Z : Rect a b) : F Z = (Z.transpose * Z).trace := by
    simp only [F, frobSqRect, frobInner, Matrix.trace, Matrix.diag_apply, Matrix.mul_apply,
      transpose_apply]
    rw [sum_comm]
  have hf : F (L * B) = F M := by rw [tr, tr M, he]
  have hc (C : Rect w d) : F (L * C) = F (X * C) + μ * F C := by
    rw [tr, tr (X * C), tr C, transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc L.transpose, hg]
    unfold G
    rw [Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul, Matrix.mul_add, Matrix.mul_smul, trace_add,
      trace_smul, smul_eq_mul, transpose_mul, Matrix.mul_assoc, Matrix.mul_assoc]
  have ht {a b : ℕ} (Z : Rect a b) : F Z.transpose = F Z := frobInner_transpose Z Z
  have hf' {a b : ℕ} (U V : Rect a b) : F (U - V) = F (V - U) := by
    unfold F frobSqRect frobInner
    refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
    simp only [Matrix.sub_apply]
    ring
  have obj (C : Rect w d) : F (X * C - R) + μ * F C =
      F (X * B - R) + μ * F B + F (L * (B - C)) := by
    rw [hc, hf' B C, Matrix.mul_sub, hf' (X * B) (X * C), ← Matrix.mul_sub]
    have e := (proximal_ridge_normal_eq X R 0 B.transpose hμ).1
      (by simpa [G] using hn) C.transpose
    simp only [proxRidgeObj, sub_zero, ← Matrix.transpose_sub, transpose_transpose] at e
    unfold F at ht
    rw [ht, ht B, ht (C - B)] at e
    unfold F
    linarith
  have hz := obj 0
  rw [Matrix.mul_zero, hf', sub_zero, sub_zero, hf, show F (0 : Rect w d) = 0 by
    simp [F, frobSqRect, frobInner]] at hz
  intro C
  linarith only [hz, obj C]

/-- Matrices with identical Gram matrices `Aᵀ A = Bᵀ B` share exact right singular bases and singular
values. -/
theorem sameGram {A : Rect w d} {B : Rect n d} (h : A.transpose * A = B.transpose * B) :
    svdRightBasis A = svdRightBasis B ∧ svdSingVal A = svdSingVal B := by
  have aux (M N : Rect d d) (hm : M.toEuclideanLin.IsSymmetric)
      (hn : N.toEuclideanLin.IsSymmetric) (eq : M = N) :
      hm.eigenvectorBasis finrank_euclideanSpace_fin =
        hn.eigenvectorBasis finrank_euclideanSpace_fin ∧
      hm.eigenvalues finrank_euclideanSpace_fin = hn.eigenvalues finrank_euclideanSpace_fin := by
    subst N
    exact ⟨rfl, rfl⟩
  obtain ⟨hb, he⟩ := aux _ _ (gram_isSymmetric A) (gram_isSymmetric B) h
  refine ⟨hb, ?_⟩
  unfold svdSingVal svdEigVal
  rw [he]

/-- Existence of a tie-consistent top-`min r d` singular-mode support `S` with exact spectral
separation threshold `τ`. -/
theorem topModes (M : Rect n d) (r : ℕ) :
    ∃ S : Finset (Fin d), S.card = min r d ∧
    ∃ τ : ℝ, 0 ≤ τ ∧ (∀ i ∈ S, τ ≤ svdSingVal M i ^ 2) ∧ (∀ i ∉ S, svdSingVal M i ^ 2 ≤ τ) := by
  let S : Finset (Fin d) := univ.map (Fin.castLEEmb (min_le_right r d))
  have hs (i : Fin d) : i ∈ S ↔ i.val < min r d := by
    constructor
    · intro h
      obtain ⟨j, _, rfl⟩ := mem_map.mp h
      exact j.isLt
    · intro h
      exact mem_map.mpr ⟨⟨i.val, h⟩, mem_univ _, rfl⟩
  have eig : Antitone (fun i => svdSingVal M i ^ 2) := by
    simp_rw [svdSingVal_sq, ← svdEigVal_eq_norm_sq]
    exact (gram_isSymmetric M).eigenvalues_antitone finrank_euclideanSpace_fin
  refine ⟨S, by simp [S], ?_⟩
  by_cases h : min r d < d
  · let j : Fin d := ⟨min r d, h⟩
    refine ⟨(svdSingVal M j) ^ 2, sq_nonneg _, fun i hi => eig (show i ≤ j from
      Nat.le_of_lt ((hs i).mp hi)), fun i hi => eig (show j ≤ i from le_of_not_gt (mt (hs i).mpr hi))⟩
  · exact ⟨0, le_rfl, fun _ _ => sq_nonneg _, fun i hi =>
      False.elim (hi ((hs i).mpr (lt_of_lt_of_le i.isLt (not_lt.mp h))))⟩

/-- Exact global optimality of full-`d` dual reduced-rank regression (`μ > 0`): projecting the full
ridge estimator onto the leading `min r d` right singular modes `V` of `M = dualM X R μ`
(`B = fit X R μ * V * Vᵀ`, requiring zero inverse-sqrt eigenvalue cutoff!) achieves the exact
global minimum of `F (X C - R) + μ F C` over all `rank(C) ≤ r`, matching the exact Eckart-Young
Frobenius truncation of `M`. -/
theorem dualRRR (X : Rect n w) (R : Rect n d) (r : ℕ) (hμ : 0 < μ) :
    let M := dualM X R μ
    let g := fun B : Rect w d => F (X * B - R) + μ * F B
    ∃ S : Finset (Fin d), S.card = min r d ∧
      let V := svdTruncRightFactor M S
      let B := fit X R μ * V * V.transpose
      B.rank ≤ r ∧ IsLeast {z | ∃ C : Rect w d, C.rank ≤ r ∧ z = g C} (g B) ∧
      g B = F R - F M + F (M - svdTruncateSet M S) ∧
      IsLeast {z | ∃ C : Rect n d, C.rank ≤ r ∧ z = F (M - C)} (F (M - svdTruncateSet M S)) := by
  intro M g
  let A := fit X R μ
  obtain ⟨L, Li, hl, hi, _, he, hc⟩ := complete X R hμ
  let Z := L * A
  obtain ⟨hb, hs⟩ := sameGram (A := Z) (B := M) he
  obtain ⟨S, hS, τ, ht, hin, hout⟩ := topModes M r
  refine ⟨S, hS, ?_⟩
  intro V B
  have rank {a : ℕ} (C : Rect a d) (h : C.rank ≤ r) : C.rank ≤ S.card := by
    rw [hS]
    exact le_min h (by simpa using Matrix.rank_le_card_width C)
  have hr : B.rank ≤ r := by
    have ht' : (A * V).rank ≤ S.card := by simpa using Matrix.rank_le_card_width (A * V)
    exact (Matrix.rank_mul_le_left _ _).trans (ht'.trans (hS.le.trans (min_le_left _ _)))
  have mul : Z * V = svdTruncLeftFactor Z S := by
    ext i j
    have eq := congrArg (fun v : Chord.V67.Vec w => v.ofLp i) (svd_apply_basis Z j.val)
    dsimp only at eq
    rw [toEuclideanLin_ofLp, hb] at eq
    exact eq
  have eq : L * B = svdTruncateSet Z S := by
    have hv : V = svdTruncRightFactor Z S := by
      unfold V svdTruncRightFactor
      rw [hb]
    change L * (A * V * V.transpose) = _
    rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, mul, hv]
    rfl
  have gg : g B = F R - F M + F (M - svdTruncateSet M S) := by
    unfold g
    rw [hc B, Matrix.mul_sub, eq]
    change F R - F M + frobSqRect (Z - svdTruncateSet Z S) =
      F R - F M + frobSqRect (M - svdTruncateSet M S)
    rw [Vocab.truncEnergy, Vocab.truncEnergy, hs]
  refine ⟨hr, ⟨⟨B, hr, rfl⟩, ?_⟩, gg, ⟨⟨svdTruncateSet M S,
    (svdTruncateSet_rank_le _ _).trans (hS.le.trans (min_le_left _ _)), rfl⟩, ?_⟩⟩
  · rintro _ ⟨C, hrc, rfl⟩
    rw [gg]
    unfold g
    rw [hc, Matrix.mul_sub]
    apply add_le_add_right
    unfold F
    rw [Vocab.truncEnergy, ← hs]
    exact Vocab.frobLower Z (L * C) S τ ht (by rw [hs]; exact hin)
      (by rw [hs]; exact hout) ((Matrix.rank_mul_le_right _ _).trans (rank C hrc))
  · rintro _ ⟨C, hrc, rfl⟩
    unfold F
    rw [Vocab.truncEnergy]
    exact Vocab.frobLower M C S τ ht hin hout (rank C hrc)

/-- Operational scalar witness proving joint optimization of `(D, B)` under
`obj(D, B) = (D + B - 1)² + D² + B²` strictly dominates sequential refit + bypass:
1. Step-1 refit (`B = 0`) is globally minimized at `D* = 1/2` (`obj = 1/2`),
2. Step-2 bypass with frozen `D = 1/2` is globally minimized at `B* = 1/4` (`obj = 3/8`),
3. Joint Schur optimum `(1/3, 1/3)` globally minimizes `obj` over all `(D, B)` with `1/3 < 3/8`. -/
theorem jointSchurWitness :
    let obj (D B : ℝ) : ℝ := (D + B - 1) ^ 2 + D ^ 2 + B ^ 2
    (∀ D : ℝ, obj (1 / 2) 0 ≤ obj D 0) ∧
    (∀ B : ℝ, obj (1 / 2) (1 / 4) ≤ obj (1 / 2) B) ∧
    (∀ D B : ℝ, obj (1 / 3) (1 / 3) ≤ obj D B) ∧
    obj (1 / 2) 0 = 1 / 2 ∧ obj (1 / 2) (1 / 4) = 3 / 8 ∧ obj (1 / 3) (1 / 3) = 1 / 3 ∧
    obj (1 / 3) (1 / 3) < obj (1 / 2) (1 / 4) := by
  refine ⟨fun D => ?_, fun B => ?_, fun D B => ?_, by norm_num, by norm_num, by norm_num, by norm_num⟩
  · have h1 : ((D + 0 - 1) ^ 2 + D ^ 2 + 0 ^ 2) - ((1 / 2 + 0 - 1) ^ 2 + (1 / 2) ^ 2 + 0 ^ 2) =
        2 * (D - 1 / 2) ^ 2 := by ring
    nlinarith [sq_nonneg (D - 1 / 2)]
  · have h2 : ((1 / 2 + B - 1) ^ 2 + (1 / 2) ^ 2 + B ^ 2) -
        ((1 / 2 + 1 / 4 - 1) ^ 2 + (1 / 2) ^ 2 + (1 / 4) ^ 2) =
        2 * (B - 1 / 4) ^ 2 := by ring
    nlinarith [sq_nonneg (B - 1 / 4)]
  · have hsq :
        ((D + B - 1) ^ 2 + D ^ 2 + B ^ 2) - ((1 / 3 + 1 / 3 - 1) ^ 2 + (1 / 3) ^ 2 + (1 / 3) ^ 2) =
          (D - 1 / 3) ^ 2 + (B - 1 / 3) ^ 2 + ((D - 1 / 3) + (B - 1 / 3)) ^ 2 := by
      ring
    nlinarith [sq_nonneg (D - 1 / 3), sq_nonneg (B - 1 / 3), sq_nonneg ((D - 1 / 3) + (B - 1 / 3))]

/-! ## §4. Certified Dynamic Neuron Selection (Gate-First, Bilinear Sketch & Soft-Gate Distortion) -/

section DynamicNeuronSelection
variable {V : Type} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- Exact deterministic omitted-neuron tail bound for Gate-First SwiGLU skipping:
`‖∑_{i ∈ D} swigluScalar (g i) ⟨u i, x⟩ • d i‖ ≤ ∑_{i ∈ D} |siluAct (g i)| * (‖u i‖ * ‖x‖) * ‖d i‖`,
with exact zero omission loss on any zero-gate neuron `siluAct (g i) = 0`. -/
theorem gateFirstSkipBound {ι : Type} (D : Finset ι) (x : V) (g : ι → ℝ) (u d : ι → V) :
    (‖∑ i ∈ D, swigluScalar (g i) ⟪u i, x⟫ • d i‖ ≤
      ∑ i ∈ D, |siluAct (g i)| * (‖u i‖ * ‖x‖) * ‖d i‖) ∧
    (∀ i, siluAct (g i) = 0 → swigluScalar (g i) ⟪u i, x⟫ • d i = 0) := by
  refine ⟨(norm_sum_le _ _).trans (sum_le_sum fun i _ => ?_), ?_⟩
  · rw [norm_smul, Real.norm_eq_abs, swigluScalar, abs_mul]
    exact mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (abs_real_inner_le_norm _ _) (abs_nonneg _)) (norm_nonneg _)
  · intro i h
    simp [swigluScalar, h]

/-- Orthogonal low-rank inner-product residual bound: whenever `w - p ⊥ q` and `p ⊥ x - q`,
`|⟨w, x⟩ - ⟨p, q⟩| ≤ ‖w - p‖ * ‖x - q‖`. -/
theorem sketchResidual (w x p q : V) (h : ⟪w - p, q⟫ = 0) (h' : ⟪p, x - q⟫ = 0) :
    |⟪w, x⟫ - ⟪p, q⟫| ≤ ‖w - p‖ * ‖x - q‖ := by
  have e : ⟪w, x⟫ - ⟪p, q⟫ = ⟪w - p, x - q⟫ := by
    rw [inner_sub_right, h, sub_zero, inner_sub_left]
    rw [inner_sub_right, sub_eq_zero] at h'
    rw [h']
  rw [e]
  exact abs_real_inner_le_norm _ _

/-- Certified bilinear SwiGLU score-error band (composing `siluAct_lipschitz_eleven_tenths`):
for `|g - G| ≤ ε` and `|u - U| ≤ η`,
`| |swigluScalar g u| - |swigluScalar G U| | ≤ (11/10 * ε) * (|U| + η) + |siluAct G| * η`. -/
theorem sketchScoreBand (g u G U ε η : ℝ) (hg : |g - G| ≤ ε) (hu : |u - U| ≤ η) :
    abs (|swigluScalar g u| - |swigluScalar G U|) ≤
      (11 / 10 * ε) * (|U| + η) + |siluAct G| * η := by
  have hs := (Chord.V70.siluAct_lipschitz_eleven_tenths g G).trans
    (mul_le_mul_of_nonneg_left hg (by norm_num))
  have ht : |u| ≤ |U| + η := by linarith [abs_sub_abs_le_abs_sub u U]
  apply (abs_abs_sub_abs_le _ _).trans
  rw [show swigluScalar g u - swigluScalar G U =
    (siluAct g - siluAct G) * u + siluAct G * (u - U) by unfold swigluScalar; ring]
  apply (abs_add_le _ _).trans
  rw [abs_mul, abs_mul]
  exact add_le_add (mul_le_mul hs ht (abs_nonneg _) ((abs_nonneg _).trans hs))
    (mul_le_mul_of_nonneg_left hu (abs_nonneg _))

/-- Exact two-stage certified candidate-cover theorem: given any provisional top-`K` candidate set `C`
(`A.card = C.card`), any score lower bound `θ ≤ s j` (`∀ j ∈ C`), and sound upper bounds
`s i ≤ U i`, pruning every neuron with `U i < θ` NEVER excludes any true top-`K` neuron `i ∈ A`. -/
theorem candidateCover {ι : Type} (A C : Finset ι) (s U : ι → ℝ) (θ : ℝ)
    (hc : A.card = C.card) (ht : ∀ i ∈ A, ∀ j ∉ A, s j ≤ s i)
    (hl : ∀ j ∈ C, θ ≤ s j) (hu : ∀ i, s i ≤ U i) :
    ∀ i ∈ A, θ ≤ U i := by
  intro i hi
  apply le_trans _ (hu i)
  by_cases h : C ⊆ A
  · exact hl i ((eq_of_subset_of_card_le h hc.le).symm ▸ hi)
  · obtain ⟨j, hj, hn⟩ := not_subset.mp h
    exact (hl j hj).trans (ht i hi j hn)

/-- Exact soft-gate amplitude distortion identities: output-only scaling by `m` incurs
`(m - 1)² ‖v‖²`, while scaling both input and output of SwiGLU by `m` incurs
`((m² * siluAct (m * g) - siluAct g) * u)² ‖v‖²` (when `u ≠ 0` and `v ≠ 0`, amplitude scales
asymptotically as `m³` and squared distortion as `m⁶` for fixed `g > 0` as `m → ∞`). -/
theorem softGateDistortion (m g u : ℝ) (v : V) :
    ‖m • v - v‖ ^ 2 = (m - 1) ^ 2 * ‖v‖ ^ 2 ∧
    ‖m • (swigluScalar (m * g) (m * u) • v) - swigluScalar g u • v‖ ^ 2 =
      ((m ^ 2 * siluAct (m * g) - siluAct g) * u) ^ 2 * ‖v‖ ^ 2 := by
  constructor
  · rw [show m • v - v = (m - 1) • v by rw [sub_smul, one_smul], norm_smul, Real.norm_eq_abs,
      mul_pow, sq_abs]
  · rw [smul_smul, ← sub_smul, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
    unfold swigluScalar
    ring

/-- Ideal `B = 1` MLP weight-payload bandwidth speedup law (before scale/index/alignment metadata):
gate-first or bilinear predictor traffic `(bg + 2 * ρ * bu) * n` beats BF16 dense (`6 * n`) iff
`bg + 2 * ρ * bu < 6`, and strictly beats dense `W8` (`3 * n`) iff `bg + 2 * ρ * bu < 3`. -/
theorem gateFirstBandwidthSpeedup (n bg bu ρ : ℝ) (hn : 0 < n) (hp : 0 < bg + 2 * ρ * bu) :
    let t := bg + 2 * ρ * bu
    (t * n < 6 * n ↔ t < 6) ∧ (6 * n / (3 * n) < 6 * n / (t * n) ↔ t < 3) := by
  refine ⟨mul_lt_mul_iff_left₀ hn, ?_⟩
  rw [div_lt_div_iff_of_pos_left (by positivity) (by positivity) (by positivity)]
  exact mul_lt_mul_iff_left₀ hn

/-- Ideal `B = 1` weight-payload speedup ledger (before scale/index/alignment/cache metadata)
covering Gate-First or Split-Nibble certified `W8` refinement (`1 + α + ρ ≤ 2 + ρ < 3` for all
`0 ≤ ρ ≤ α ≤ 1` with `ρ < 1`, beating dense `W8`'s `2×` ideal speedup even at `α = 1`) and direct
separate `INT4` bilinear predictor + `W8` execution (`1 + 3 * ρ`: strictly beats dense `W8` (`3`)
iff `ρ < 2/3`, yielding `300/101 ≈ 2.97×` at `ρ = 0.34` and `12/5 = 2.40×` at `ρ = 0.50` vs BF16
dense `6`). -/
theorem bilinearBandwidthLedger {α ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hρα : ρ ≤ α) (hα1 : α ≤ 1) :
    (1 + α + ρ < 3 ∧ 2 < 6 / (1 + α + ρ)) ∧
    (1 + 3 * ρ < 3 ↔ ρ < 2 / 3) ∧
    (6 : ℝ) / (1 + 3 * (34 / 100)) = 300 / 101 ∧
    (6 : ℝ) / (1 + 3 * (1 / 2)) = 12 / 5 := by
  have hden : 0 < 1 + α + ρ := by linarith
  have h1 : 1 + α + ρ < 3 := by linarith
  have h2 : 2 < 6 / (1 + α + ρ) := by
    rw [lt_div_iff₀ hden]
    linarith
  exact ⟨⟨h1, h2⟩, by constructor <;> intro h <;> linarith, by norm_num, by norm_num⟩

/-- Exact lossless centered signed split-nibble bit-plane decomposition for any even radix `2 * h`
(`h ≥ 1`) and coarse bound `Q : ℕ`: every signed integer `q ∈ [-(2 * h * Q + h), 2 * h * Q + h - 1]`
decomposes uniquely as `q = (2 * h) * q_hi + q_lo` with `q_hi ∈ [-Q, Q]`, `q_lo ∈ [-h, h - 1]`,
and exact Stage-1 truncation error `|q - (2 * h) * q_hi| ≤ h`. -/
theorem bitPlaneSplitSigned {h Q : ℕ} (hh : 0 < h) (q : ℤ)
    (hlo : -(2 * (h : ℤ) * (Q : ℤ) + (h : ℤ)) ≤ q)
    (hhi : q ≤ 2 * (h : ℤ) * (Q : ℤ) + (h : ℤ) - 1) :
    ∃! p : ℤ × ℤ,
      -(Q : ℤ) ≤ p.1 ∧ p.1 ≤ (Q : ℤ) ∧
      -(h : ℤ) ≤ p.2 ∧ p.2 ≤ (h : ℤ) - 1 ∧
      q = (2 * (h : ℤ)) * p.1 + p.2 ∧
      |q - (2 * (h : ℤ)) * p.1| ≤ (h : ℤ) := by
  let B : ℤ := 2 * (h : ℤ)
  have hB : 0 < B := by unfold B; omega
  let qHi : ℤ := (q + (h : ℤ)) / B
  let qLo : ℤ := (q + (h : ℤ)) % B - (h : ℤ)
  have hdiv : B * qHi + (q + (h : ℤ)) % B = q + (h : ℤ) := Int.mul_ediv_add_emod (q + (h : ℤ)) B
  have hmod0 : 0 ≤ (q + (h : ℤ)) % B := Int.emod_nonneg _ (by omega)
  have hmodB : (q + (h : ℤ)) % B < B := Int.emod_lt_of_pos _ hB
  have hq : q = B * qHi + qLo := by unfold qLo; linarith
  have hLo1 : -(h : ℤ) ≤ qLo := by unfold qLo; omega
  have hLo2 : qLo ≤ (h : ℤ) - 1 := by unfold qLo B at *; omega
  have hHi1 : -(Q : ℤ) ≤ qHi := by
    have hmul : B * (-(Q : ℤ) - 1) < B * qHi := by unfold B at *; nlinarith
    have hlt : -(Q : ℤ) - 1 < qHi := by nlinarith
    omega
  have hHi2 : qHi ≤ (Q : ℤ) := by
    have hmul : B * qHi < B * ((Q : ℤ) + 1) := by unfold B at *; nlinarith
    have hlt : qHi < (Q : ℤ) + 1 := by nlinarith
    omega
  have herr : |q - B * qHi| ≤ (h : ℤ) := by
    rw [show q - B * qHi = qLo by linarith]
    exact abs_le.mpr ⟨by omega, by omega⟩
  refine ⟨(qHi, qLo), ⟨hHi1, hHi2, hLo1, hLo2, hq, herr⟩, ?_⟩
  rintro ⟨a, b⟩ ⟨_, _, hb1, hb2, heq, _⟩
  have hdiff : B * (a - qHi) = qLo - b := by linarith
  have hlt1 : -B < B * (a - qHi) := by unfold B at *; linarith
  have hlt2 : B * (a - qHi) < B := by unfold B at *; linarith
  have ha1 : -1 < a - qHi := by nlinarith
  have ha2 : a - qHi < 1 := by nlinarith
  have ha : a = qHi := by omega
  have hb : b = qLo := by subst ha; linarith
  exact Prod.ext ha hb

/-- Exact `4+4`-bit signed split-nibble specialization (`B = 16, Q = 7`): every `q ∈ [-120, 119]`
decomposes uniquely as `q = 16 * q_hi + q_lo` with `q_hi ∈ [-7, 7]`, `q_lo ∈ [-8, 7]`, and
`|q - 16 * q_hi| ≤ 8`. -/
theorem bitPlaneSplit16 (q : ℤ) (hlo : -120 ≤ q) (hhi : q ≤ 119) :
    ∃! p : ℤ × ℤ,
      -7 ≤ p.1 ∧ p.1 ≤ 7 ∧ -8 ≤ p.2 ∧ p.2 ≤ 7 ∧
      q = 16 * p.1 + p.2 ∧ |q - 16 * p.1| ≤ 8 := by
  simpa using bitPlaneSplitSigned (h := 8) (Q := 7) (by omega) q (by omega) (by omega)

/-- Exact full-range offset-binary bit-plane decomposition for any radix `B ≥ 1` and half-range
`M : ℕ` (nonempty whenever `M ≥ 1`): every `q ∈ [-B * M, B * M - 1]` decomposes uniquely into
unsigned upper/lower digits `u_hi ∈ [0, 2 * M - 1]` and `u_lo ∈ [0, B - 1]` with
`q = B * (u_hi - M) + u_lo` and exact-real Stage-1 midpoint error
`|q - (B * (u_hi - M) + (B - 1) / 2)| ≤ (B - 1) / 2`. -/
theorem bitPlaneSplitOffset {B M : ℕ} (hB : 0 < B) (q : ℤ)
    (hlo : -((B : ℤ) * (M : ℤ)) ≤ q) (hhi : q ≤ (B : ℤ) * (M : ℤ) - 1) :
    ∃! p : ℤ × ℤ,
      0 ≤ p.1 ∧ p.1 ≤ 2 * (M : ℤ) - 1 ∧
      0 ≤ p.2 ∧ p.2 ≤ (B : ℤ) - 1 ∧
      q = (B : ℤ) * (p.1 - (M : ℤ)) + p.2 ∧
      |(q : ℝ) - ((B : ℝ) * ((p.1 : ℝ) - (M : ℝ)) + ((B : ℝ) - 1) / 2)| ≤
        ((B : ℝ) - 1) / 2 := by
  let u : ℤ := q + (B : ℤ) * (M : ℤ)
  have hBpos : (0 : ℤ) < (B : ℤ) := by omega
  let uHi : ℤ := u / (B : ℤ)
  let uLo : ℤ := u % (B : ℤ)
  have hdiv : (B : ℤ) * uHi + uLo = u := Int.mul_ediv_add_emod u (B : ℤ)
  have hLo1 : 0 ≤ uLo := Int.emod_nonneg u (by omega)
  have hLo2 : uLo ≤ (B : ℤ) - 1 := by
    have hlt := Int.emod_lt_of_pos u hBpos
    omega
  have hu0 : 0 ≤ u := by unfold u; omega
  have huTop : u ≤ 2 * (B : ℤ) * (M : ℤ) - 1 := by unfold u; linarith
  have hHi1 : 0 ≤ uHi := Int.ediv_nonneg hu0 (by omega)
  have hHi2 : uHi ≤ 2 * (M : ℤ) - 1 := by
    have hmul : (B : ℤ) * uHi < (B : ℤ) * (2 * (M : ℤ)) := by nlinarith
    have hlt : uHi < 2 * (M : ℤ) := by nlinarith
    omega
  have hq : q = (B : ℤ) * (uHi - (M : ℤ)) + uLo := by unfold u at hdiv; linarith
  have herr : |(q : ℝ) - ((B : ℝ) * ((uHi : ℝ) - (M : ℝ)) + ((B : ℝ) - 1) / 2)| ≤
      ((B : ℝ) - 1) / 2 := by
    have hqR : (q : ℝ) = (B : ℝ) * ((uHi : ℝ) - (M : ℝ)) + (uLo : ℝ) := by exact_mod_cast hq
    have hLo1R : (0 : ℝ) ≤ (uLo : ℝ) := by exact_mod_cast hLo1
    have hLo2R : (uLo : ℝ) ≤ (B : ℝ) - 1 := by exact_mod_cast hLo2
    rw [hqR, show (B : ℝ) * ((uHi : ℝ) - (M : ℝ)) + (uLo : ℝ) -
      ((B : ℝ) * ((uHi : ℝ) - (M : ℝ)) + ((B : ℝ) - 1) / 2) =
      (uLo : ℝ) - ((B : ℝ) - 1) / 2 by ring]
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  refine ⟨(uHi, uLo), ⟨hHi1, hHi2, hLo1, hLo2, hq, herr⟩, ?_⟩
  rintro ⟨a, b⟩ ⟨_, _, hb1, hb2, heq, _⟩
  have hdiff : (B : ℤ) * (a - uHi) = uLo - b := by linarith
  have hlt1 : -(B : ℤ) < (B : ℤ) * (a - uHi) := by linarith
  have hlt2 : (B : ℤ) * (a - uHi) < (B : ℤ) := by linarith
  have ha1 : -1 < a - uHi := by nlinarith
  have ha2 : a - uHi < 1 := by nlinarith
  have ha : a = uHi := by omega
  have hb : b = uLo := by subst ha; linarith
  exact Prod.ext ha hb

/-- Exact full-`INT8` `4+4`-bit offset-binary specialization (`B = 16, M = 8`): covers 100% of
signed `INT8` (`[-128, 127]`, including all symmetric `W8` codes `[-127, 127]` with zero range
clamping) via unsigned nibbles `u_hi, u_lo ∈ [0, 15]` and achieves the strictly tighter Stage-1
midpoint error `≤ 15/2 < 8`. -/
theorem bitPlaneSplitFullInt8 (q : ℤ) (hlo : -128 ≤ q) (hhi : q ≤ 127) :
    ∃! p : ℤ × ℤ,
      0 ≤ p.1 ∧ p.1 ≤ 15 ∧ 0 ≤ p.2 ∧ p.2 ≤ 15 ∧
      q = 16 * (p.1 - 8) + p.2 ∧
      |(q : ℝ) - (16 * ((p.1 : ℝ) - 8) + 15 / 2)| ≤ 15 / 2 := by
  have h := bitPlaneSplitOffset (B := 16) (M := 8) (by omega) q (by omega) (by omega)
  norm_num at h
  exact h

/-- Exact split-nibble bit-plane reconstructed row dot product
`∑ r, (s * (B * qHi r + qLo r)) * x r`. -/
def bitPlaneRowDot {d : ℕ} (s B : ℝ) (qHi qLo : Fin d → ℤ) (x : Fin d → ℝ) : ℝ :=
  ∑ r : Fin d, (s * (B * (qHi r : ℝ) + (qLo r : ℝ))) * x r

/-- Exact-real (`ℝ`) split-nibble bit-plane dot-product reconstruction (skipping Stage-2 high-plane
reads assuming Stage-1 partial sums `gHi` are cached) and deterministic L1/L2 coarse-vs-exact
dot-product error bounds (`c = 0, δ = 8` for signed split; `c = 15/2, δ = 15/2` for rebased
full-`INT8` offset-binary split). -/
theorem bitPlaneDotExactAndError {d : ℕ} (s B c δ : ℝ) (hδ0 : 0 ≤ δ)
    (qHi qLo : Fin d → ℤ) (x : Fin d → ℝ) (hδ : ∀ r, |(qLo r : ℝ) - c| ≤ δ) :
    let gExact := bitPlaneRowDot s B qHi qLo x
    let gHi := ∑ r : Fin d, (s * (qHi r : ℝ)) * x r
    let gLo := ∑ r : Fin d, (s * (qLo r : ℝ)) * x r
    let gCoarse := B * gHi + s * c * (∑ r : Fin d, x r)
    gExact = B * gHi + gLo ∧
    |gExact - gCoarse| ≤ δ * |s| * (∑ r : Fin d, |x r|) ∧
    |gExact - gCoarse| ≤ δ * |s| * Real.sqrt d * Real.sqrt (∑ r : Fin d, (x r) ^ 2) := by
  intro gExact gHi gLo gCoarse
  have hexact : gExact = B * gHi + gLo := by
    simp only [gExact, bitPlaneRowDot, gHi, gLo, mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun r _ => ?_
    ring
  have hdiff : gExact - gCoarse = ∑ r : Fin d, s * ((qLo r : ℝ) - c) * x r := by
    simp only [gExact, bitPlaneRowDot, gCoarse, gHi, mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
    refine sum_congr rfl fun r _ => ?_
    ring
  have hl1 : |gExact - gCoarse| ≤ δ * |s| * (∑ r : Fin d, |x r|) := by
    rw [hdiff, mul_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (sum_le_sum fun r _ => ?_)
    rw [abs_mul, abs_mul]
    have h1 : |s| * |(qLo r : ℝ) - c| ≤ |s| * δ :=
      mul_le_mul_of_nonneg_left (hδ r) (abs_nonneg s)
    have h2 := mul_le_mul_of_nonneg_right h1 (abs_nonneg (x r))
    linarith
  have hcs : (∑ r : Fin d, |x r|) ≤ Real.sqrt d * Real.sqrt (∑ r : Fin d, (x r) ^ 2) := by
    have h1 := sum_mul_sq_le_sq_mul_sq (univ : Finset (Fin d)) (fun _ => (1 : ℝ)) (fun r => |x r|)
    have h2 : (∑ r : Fin d, |x r|) ^ 2 ≤ (d : ℝ) * ∑ r : Fin d, (x r) ^ 2 := by
      simpa [sq_abs] using h1
    have h3 : (∑ r : Fin d, |x r|) ≤ Real.sqrt ((d : ℝ) * ∑ r : Fin d, (x r) ^ 2) :=
      Real.le_sqrt_of_sq_le h2
    rwa [Real.sqrt_mul (Nat.cast_nonneg d)] at h3
  have hl2 : |gExact - gCoarse| ≤ δ * |s| * Real.sqrt d * Real.sqrt (∑ r : Fin d, (x r) ^ 2) := by
    calc |gExact - gCoarse|
        ≤ δ * |s| * (∑ r : Fin d, |x r|) := hl1
      _ ≤ δ * |s| * (Real.sqrt d * Real.sqrt (∑ r : Fin d, (x r) ^ 2)) :=
          mul_le_mul_of_nonneg_left hcs (mul_nonneg hδ0 (abs_nonneg s))
      _ = δ * |s| * Real.sqrt d * Real.sqrt (∑ r : Fin d, (x r) ^ 2) := by ring
  exact ⟨hexact, hl1, hl2⟩

/-- Symmetric `W8` (`[-127, 127]`) end-to-end rebased bit-plane row bridge: composes `halfStep`,
`bitPlaneSplitFullInt8`, and `bitPlaneDotExactAndError` on the SAME nearest-integer quantized codes
`q r` (`|q r| ≤ 127`), explicitly rebasing `qHi r := uHi r - 8` so that `bitPlaneRowDot` matches
the exact-real `W8` dot product `∑ r, (s * q r) * x r` with zero `+128` offset bias, Stage-1
midpoint error `≤ (15 / 2) * s * ∑ r, |x r|`, and full real-vs-`W8` dot error `≤ (s / 2) * ∑ r, |x r|`. -/
theorem bitPlaneFullInt8RowBridge {d : ℕ} (w x : Fin d → ℝ) (s : ℝ) (hs : 0 < s)
    (hw : ∀ r, |w r| ≤ (127 : ℕ) * s) (q : Fin d → ℤ)
    (hq : ∀ r (z : ℤ), |w r - (q r : ℝ) * s| ≤ |w r - (z : ℝ) * s|) :
    ∃ uHi uLo : Fin d → ℤ,
      let qHi : Fin d → ℤ := fun r => uHi r - 8
      let gHi := ∑ r : Fin d, (s * (qHi r : ℝ)) * x r
      let gLo := ∑ r : Fin d, (s * (uLo r : ℝ)) * x r
      let gCoarse := 16 * gHi + s * (15 / 2) * (∑ r : Fin d, x r)
      (∀ r, |q r| ≤ 127 ∧ |w r - (q r : ℝ) * s| ≤ s / 2) ∧
      (∀ r, 0 ≤ uHi r ∧ uHi r ≤ 15 ∧ 0 ≤ uLo r ∧ uLo r ≤ 15 ∧
        q r = 16 * qHi r + uLo r) ∧
      (∑ r : Fin d, (s * (q r : ℝ)) * x r = bitPlaneRowDot s 16 qHi uLo x) ∧
      bitPlaneRowDot s 16 qHi uLo x = 16 * gHi + gLo ∧
      |bitPlaneRowDot s 16 qHi uLo x - gCoarse| ≤ (15 / 2) * s * (∑ r : Fin d, |x r|) ∧
      |∑ r : Fin d, w r * x r - bitPlaneRowDot s 16 qHi uLo x| ≤ (s / 2) * (∑ r : Fin d, |x r|) := by
  have hstep : ∀ r, |q r| ≤ (127 : ℤ) ∧ |w r - (q r : ℝ) * s| ≤ s / 2 :=
    fun r => halfStep (w r) s 127 hs (hw r) (q r) (hq r)
  have hex : ∀ r, ∃ p : ℤ × ℤ, 0 ≤ p.1 ∧ p.1 ≤ 15 ∧ 0 ≤ p.2 ∧ p.2 ≤ 15 ∧
      q r = 16 * (p.1 - 8) + p.2 ∧
      |(q r : ℝ) - (16 * ((p.1 : ℝ) - 8) + 15 / 2)| ≤ 15 / 2 := fun r => by
    have hqabs := abs_le.mp (hstep r).1
    obtain ⟨p, hp, _⟩ := bitPlaneSplitFullInt8 (q r) (by omega) (by omega)
    exact ⟨p, hp⟩
  choose p hp using hex
  let uHi : Fin d → ℤ := fun r => (p r).1
  let uLo : Fin d → ℤ := fun r => (p r).2
  refine ⟨uHi, uLo, ?_⟩
  intro qHi gHi gLo gCoarse
  have hloBound : ∀ r, |(uLo r : ℝ) - 15 / 2| ≤ 15 / 2 := fun r => by
    have h1 : (0 : ℝ) ≤ (uLo r : ℝ) := by exact_mod_cast (hp r).2.2.1
    have h2 : (uLo r : ℝ) ≤ 15 := by exact_mod_cast (hp r).2.2.2.1
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  have hdot := bitPlaneDotExactAndError s 16 (15 / 2) (15 / 2) (by norm_num) qHi uLo x hloBound
  have heq : ∑ r : Fin d, (s * (q r : ℝ)) * x r = bitPlaneRowDot s 16 qHi uLo x := by
    unfold bitPlaneRowDot
    refine sum_congr rfl fun r _ => ?_
    have hqr : (q r : ℝ) = 16 * (qHi r : ℝ) + (uLo r : ℝ) := by
      exact_mod_cast (hp r).2.2.2.2.1
    rw [hqr]
  have hreal : |∑ r : Fin d, w r * x r - bitPlaneRowDot s 16 qHi uLo x| ≤
      (s / 2) * (∑ r : Fin d, |x r|) := by
    rw [← heq, ← sum_sub_distrib, mul_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (sum_le_sum fun r _ => ?_)
    rw [show w r * x r - s * (q r : ℝ) * x r = (w r - (q r : ℝ) * s) * x r by ring, abs_mul]
    exact mul_le_mul_of_nonneg_right (hstep r).2 (abs_nonneg (x r))
  refine ⟨hstep, fun r => ⟨(hp r).1, (hp r).2.1, (hp r).2.2.1, (hp r).2.2.2.1,
    (hp r).2.2.2.2.1⟩, heq, hdot.1, ?_, hreal⟩
  simpa [gCoarse, gHi, abs_of_pos hs] using hdot.2.1

/-- End-to-end exact-real certified bit-plane top-`K` neuron cover with purely Stage-1 constructed
threshold: composes `bitPlaneDotExactAndError`, `sketchScoreBand`, and `candidateCover` to build
both certified Stage-1 lower/upper score bounds `L i ≤ |swigluScalar (gExact i) (uExact i)| ≤ U i`
and the purely Stage-1 threshold `θ = C.inf' hC L` (requiring ZERO exact-score oracle assumption),
guaranteeing `∀ i ∈ A, θ ≤ U i` plus exact-real Stage-2 reconstruction from `qLo` assuming cached
Stage-1 `qHi` partial sums. -/
theorem bitPlaneCertifiedCover {ι : Type} {d : ℕ} (A C : Finset ι) (hC : C.Nonempty)
    (B cG cU δG δU : ℝ) (hδG0 : 0 ≤ δG) (hδU0 : 0 ≤ δU)
    (sG sU : ι → ℝ) (qHiG qLoG qHiU qLoU : ι → Fin d → ℤ) (x : Fin d → ℝ)
    (hG : ∀ i r, |(qLoG i r : ℝ) - cG| ≤ δG) (hU : ∀ i r, |(qLoU i r : ℝ) - cU| ≤ δU)
    (hc : A.card = C.card)
    (ht : ∀ i ∈ A, ∀ j ∉ A,
      |swigluScalar (bitPlaneRowDot (sG j) B (qHiG j) (qLoG j) x)
        (bitPlaneRowDot (sU j) B (qHiU j) (qLoU j) x)| ≤
      |swigluScalar (bitPlaneRowDot (sG i) B (qHiG i) (qLoG i) x)
        (bitPlaneRowDot (sU i) B (qHiU i) (qLoU i) x)|) :
    let gExact := fun i => bitPlaneRowDot (sG i) B (qHiG i) (qLoG i) x
    let uExact := fun i => bitPlaneRowDot (sU i) B (qHiU i) (qLoU i) x
    let xL1 := ∑ r : Fin d, |x r|
    let xSum := ∑ r : Fin d, x r
    let gCoarse := fun i => B * (∑ r : Fin d, (sG i * (qHiG i r : ℝ)) * x r) + sG i * cG * xSum
    let uCoarse := fun i => B * (∑ r : Fin d, (sU i * (qHiU i r : ℝ)) * x r) + sU i * cU * xSum
    let ε := fun i => δG * |sG i| * xL1
    let η := fun i => δU * |sU i| * xL1
    let band := fun i => (11 / 10 * ε i) * (|uCoarse i| + η i) + |siluAct (gCoarse i)| * η i
    let L := fun i => |swigluScalar (gCoarse i) (uCoarse i)| - band i
    let U := fun i => |swigluScalar (gCoarse i) (uCoarse i)| + band i
    let θ := C.inf' hC L
    (∀ i, gExact i = B * (∑ r : Fin d, (sG i * (qHiG i r : ℝ)) * x r) +
        ∑ r : Fin d, (sG i * (qLoG i r : ℝ)) * x r ∧
      uExact i = B * (∑ r : Fin d, (sU i * (qHiU i r : ℝ)) * x r) +
        ∑ r : Fin d, (sU i * (qLoU i r : ℝ)) * x r) ∧
    (∀ i, L i ≤ |swigluScalar (gExact i) (uExact i)| ∧
      |swigluScalar (gExact i) (uExact i)| ≤ U i) ∧
    (∀ i ∈ A, θ ≤ U i) := by
  intro gExact uExact xL1 xSum gCoarse uCoarse ε η band L U θ
  have hrec : ∀ i,
      (gExact i = B * (∑ r : Fin d, (sG i * (qHiG i r : ℝ)) * x r) +
        ∑ r : Fin d, (sG i * (qLoG i r : ℝ)) * x r ∧
       |gExact i - gCoarse i| ≤ ε i) ∧
      (uExact i = B * (∑ r : Fin d, (sU i * (qHiU i r : ℝ)) * x r) +
        ∑ r : Fin d, (sU i * (qLoU i r : ℝ)) * x r ∧
       |uExact i - uCoarse i| ≤ η i) := fun i => by
    have hg := bitPlaneDotExactAndError (sG i) B cG δG hδG0 (qHiG i) (qLoG i) x (hG i)
    have hu := bitPlaneDotExactAndError (sU i) B cU δU hδU0 (qHiU i) (qLoU i) x (hU i)
    exact ⟨⟨hg.1, hg.2.1⟩, ⟨hu.1, hu.2.1⟩⟩
  have hLU : ∀ i, L i ≤ |swigluScalar (gExact i) (uExact i)| ∧
      |swigluScalar (gExact i) (uExact i)| ≤ U i := fun i => by
    have hsb := abs_le.mp (sketchScoreBand (gExact i) (uExact i) (gCoarse i) (uCoarse i)
      (ε i) (η i) (hrec i).1.2 (hrec i).2.2)
    unfold L U band
    exact ⟨by linarith [hsb.1], by linarith [hsb.2]⟩
  have hl : ∀ j ∈ C, θ ≤ |swigluScalar (gExact j) (uExact j)| := fun j hj =>
    (Finset.inf'_le L hj).trans (hLU j).1
  exact ⟨fun i => ⟨(hrec i).1.1, (hrec i).2.1⟩, hLU,
    candidateCover A C (fun i => |swigluScalar (gExact i) (uExact i)|) U θ hc ht hl
      (fun i => (hLU i).2)⟩

/-- Ideal weight-payload storage & `B = 1` traffic law for Split-Nibble Bit-Plane
`W8 = 16·q_hi + q_lo` (excluding scales, indices, alignment, and partial-sum cache buffers):
1. `q_hi` (4-bit) + `q_lo` (4-bit) = `1` byte/weight (equal to dense `W8`, strictly less than
   separate-INT4-predictor + `W8`'s `3/2` bytes/weight on `W_gate, W_up`).
2. Certified bit-plane (`1 + α + ρ`, `0 < ρ ≤ α ≤ 1, ρ < 1`) satisfies
   `1 + 2 * ρ ≤ 1 + α + ρ ≤ 2 + ρ < 3` (strictly beating dense `W8` even at `α = 1`), ALWAYS
   strictly beats certified separate-INT4 (`1 + 2 * α + ρ`) since `α > 0`, and strictly beats
   direct uncertified separate-INT4 (`1 + 3 * ρ`) iff `α < 2 * ρ`.
3. Direct bit-plane (`1 + 2 * ρ`) strictly beats direct separate-INT4 (`1 + 3 * ρ`) for ALL
   `ρ > 0` and dense `W8` (`3`) for ALL `ρ < 1`, yielding ideal BF16 speedups `25/7 ≈ 3.57×` at
   `ρ = 0.34`, `3.00×` at `ρ = 0.50`, and `18/7 ≈ 2.57×` at `ρ = 2/3`. -/
theorem bitPlaneStorageAndTraffic {α ρ : ℝ} (hρ0 : 0 < ρ) (hρ1 : ρ < 1)
    (hρα : ρ ≤ α) (hα1 : α ≤ 1) :
    ((1 / 2 : ℝ) + 1 / 2 = 1 ∧ (1 : ℝ) < 1 + 1 / 2) ∧
    (1 + 2 * ρ ≤ 1 + α + ρ ∧ 1 + α + ρ ≤ 2 + ρ ∧ 2 + ρ < 3 ∧
      1 + α + ρ < 1 + 2 * α + ρ ∧ (1 + α + ρ < 1 + 3 * ρ ↔ α < 2 * ρ)) ∧
    (1 + 2 * ρ < 1 + 3 * ρ ∧ 6 / (1 + 3 * ρ) < 6 / (1 + 2 * ρ) ∧ 2 < 6 / (1 + 2 * ρ)) ∧
    ((6 : ℝ) / (1 + 2 * (34 / 100)) = 25 / 7 ∧
     (6 : ℝ) / (1 + 2 * (1 / 2)) = 3 ∧
     (6 : ℝ) / (1 + 2 * (2 / 3)) = 18 / 7) := by
  have h1 : 6 / (1 + 3 * ρ) < 6 / (1 + 2 * ρ) :=
    div_lt_div_of_pos_left (by norm_num) (by linarith) (by linarith)
  have h2 : 2 < 6 / (1 + 2 * ρ) := by
    rw [lt_div_iff₀ (by linarith)]
    linarith
  exact ⟨⟨by norm_num, by norm_num⟩,
    ⟨by linarith, by linarith, by linarith, by linarith,
      by constructor <;> intro h <;> linarith⟩,
    ⟨by linarith, h1, h2⟩, ⟨by norm_num, by norm_num, by norm_num⟩⟩

end DynamicNeuronSelection

/-! ## §5. Sequential Cascade Drift Cancellation & Terminal-Fisher Heterogeneous Budget DP -/

/-- Exact multiplicative depth-compounding recurrence unrolling for
`δ (i + 1) ≤ a i * δ i + e i` (`a i ≥ 0`, specializing to `a i = 1 + L_i`). -/
theorem cascadeBound (δ a e : ℕ → ℝ) (L : ℕ)
    (ha : ∀ i < L, 0 ≤ a i) (hs : ∀ i < L, δ (i + 1) ≤ a i * δ i + e i) :
    δ L ≤ δ 0 * (∏ i ∈ range L, a i) +
      ∑ i ∈ range L, e i * ∏ j ∈ Ico (i + 1) L, a j := by
  induction L with
  | zero => simp
  | succ L ih =>
    have h := (hs L (by omega)).trans (add_le_add_left
      (mul_le_mul_of_nonneg_left (ih (fun i hi => ha i (by omega))
      (fun i hi => hs i (by omega))) (ha L (by omega))) _)
    rw [prod_range_succ, sum_range_succ, Ico_self, prod_empty, mul_one]
    apply h.trans_eq
    have he : (∑ i ∈ range L, e i * ∏ j ∈ Ico (i + 1) (L + 1), a j) =
        (∑ i ∈ range L, e i * ∏ j ∈ Ico (i + 1) L, a j) * a L := by
      rw [sum_mul]
      refine sum_congr rfl fun i hi => ?_
      rw [prod_Ico_succ_top (mem_range.mp hi : i + 1 ≤ L), mul_assoc]
    rw [he]
    ring

/-- Exact one-step incoming-drift cancellation identity for state-compensating sequential targets:
`(S + Z) - (T + Y) = Z - (Y - (S - T))`. -/
theorem cancel (S T Y Z : Rect n d) :
    (S + Z) - (T + Y) = Z - (Y - (S - T)) := by
  abel

/-- Exact algebraic Frobenius comparison between output-only target `R` and state-compensating
target `R - D` (valid for all `μ : ℝ`, specializing to ridge regression for `μ > 0`):
`F e - F (e - q) = 2 * frobInner e q - F q` where `e = D + A * fit A R μ - R` and
`q = A * fit A D μ`. -/
theorem targetGain (A : Rect n w) (R D : Rect n d) (μ : ℝ) :
    let e := D + A * fit A R μ - R
    let q := A * fit A D μ
    F e - F (D + A * fit A (R - D) μ - R) = 2 * frobInner e q - F q := by
  intro e q
  have h : D + A * fit A (R - D) μ - R = e - q := by
    unfold e q fit
    simp only [Matrix.mul_sub]
    abel
  rw [h]
  unfold F frobSqRect frobInner
  simp only [← sum_sub_distrib, mul_sum]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  rw [Matrix.sub_apply]
  ring

/-- Subtype of admissible per-layer active-width / expert-count candidates in `K i`. -/
abbrev Pick (K : ℕ → Finset ℕ) (i : ℕ) := ↥(K i)

/-- Terminal-Fisher weighted per-layer surrogate cost `(J i)² * E i k`. -/
def price (K : ℕ → Finset ℕ) (J : ℕ → ℝ) (E : ℕ → ℕ → ℝ) (i : ℕ) (k : Pick K i) : ℝ :=
  (J i) ^ 2 * E i k.val

/-- Exact heterogeneous discrete Bellman DP optimality for any supplied separable terminal-Fisher
surrogate `∑ (J i)² * E i k` over total padded per-layer selectors `a : (i : ℕ) → Pick K i`
(matching `Vocab.jointBellman`, where inactive indices `i ≥ L` carry nonempty dummy sets). -/
theorem fisherDP (K : ℕ → Finset ℕ) (J : ℕ → ℝ) (E : ℕ → ℕ → ℝ)
    (c : (i : ℕ) → Pick K i → ℕ) (L B : ℕ) (P : ℕ → ℕ → ℝ)
    (a : (i : ℕ) → Pick K i) (ha : Vocab.spend c a L ≤ B)
    (hb : ∀ i < L, ∀ b k, b + c i k ≤ B →
      P (i + 1) (b + c i k) ≤ P i b + price K J E i k)
    (ht : ∀ i < L, P (i + 1) (Vocab.spend c a (i + 1)) =
      P i (Vocab.spend c a i) + price K J E i (a i))
    (he : ∀ b ≤ B, P L (Vocab.spend c a L) ≤ P L b) :
    IsLeast (Vocab.attainable c (price K J E) L B) (Vocab.loss (price K J E) a L) := by
  exact Vocab.jointBellman c (price K J E) L B P a ha hb ht he

/-- Operational 2-layer unweighted-DP early-layer starvation witness: for every factor `C ≥ 1`,
constructs `a > 1`, feasible budget-`≤ 5` choices `{2, 3} × {2, 3}`, per-layer errors
`E0 = (1/4, 0)` / `E1 = (1, 0)`, and Jacobians `J0 = 2 * a`, `J1 = 1` such that:
1. `(2, 3)` and `(3, 2)` are feasible while `(3, 3)` violates the budget (`6 > 5`),
2. unweighted objective `E0 + E1` is strictly minimized on the feasible set by `(2, 3)`,
3. Fisher-weighted objective `J0² E0 + J1² E1` is strictly minimized on the same feasible set by `(3, 2)`,
4. the realized binary-logit defect `z(k0, k1) = ![J0 √E0 + J1 √E1, -(J0 √E0 + J1 √E1)]`
   (oscillation `2 * (J0 √E0 + J1 √E1)`) gives `C * klSoftmax 0 (z 3 2) < klSoftmax 0 (z 2 3)`. -/
theorem starvation (C : ℝ) (hC : 1 ≤ C) :
    let E0 : ℕ → ℝ := fun k => if k = 2 then 1 / 4 else 0
    let E1 : ℕ → ℝ := fun k => if k = 2 then 1 else 0
    let feas : ℕ → ℕ → Prop := fun k0 k1 => (k0 = 2 ∨ k0 = 3) ∧ (k1 = 2 ∨ k1 = 3) ∧ k0 + k1 ≤ 5
    ∃ a : ℝ, 1 < a ∧
      let J0 : ℝ := 2 * a
      let J1 : ℝ := 1
      let unwt := fun k0 k1 => E0 k0 + E1 k1
      let wt := fun k0 k1 => J0 ^ 2 * E0 k0 + J1 ^ 2 * E1 k1
      let z := fun k0 k1 : ℕ =>
        let mag := J0 * Real.sqrt (E0 k0) + J1 * Real.sqrt (E1 k1)
        (![mag, -mag] : RVec 2)
      feas 2 3 ∧ feas 3 2 ∧ ¬ feas 3 3 ∧
      (∀ k0 k1, feas k0 k1 → (k0, k1) ≠ (2, 3) → unwt 2 3 < unwt k0 k1) ∧
      (∀ k0 k1, feas k0 k1 → (k0, k1) ≠ (3, 2) → wt 3 2 < wt k0 k1) ∧
      0 < klSoftmax (0 : RVec 2) (z 3 2) ∧
      C * klSoftmax (0 : RVec 2) (z 3 2) < klSoftmax (0 : RVec 2) (z 2 3) := by
  intro E0 E1 feas
  have hp : 0 < FailureTaxonomy.K 1 := by
    simpa using FailureTaxonomy.FT02 (x := 0) le_rfl zero_lt_one
  let a := 1 + C * FailureTaxonomy.K 1 + Real.log 2
  have hc : 0 < C := lt_of_lt_of_le zero_lt_one hC
  have hl : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have ha : 1 < a := by unfold a; linarith [mul_pos hc hp]
  refine ⟨a, ha, ?_⟩
  intro J0 J1 unwt wt z
  have hsqrt4 : Real.sqrt (4 : ℝ) = 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have hz32 : z 3 2 = ![1, -1] := by
    ext i
    fin_cases i <;> simp [z, J0, J1, E0, E1]
  have hz23 : z 2 3 = ![a, -a] := by
    ext i
    fin_cases i <;> simp [z, J0, J1, E0, E1, hsqrt4] <;> ring
  have hunwt : ∀ k0 k1, feas k0 k1 → (k0, k1) ≠ (2, 3) → unwt 2 3 < unwt k0 k1 := by
    rintro k0 k1 ⟨h0 | h0, h1 | h1, hsum⟩ hne <;> subst h0 <;> subst h1
    · simp only [unwt, E0, E1]; norm_num
    · exact False.elim (hne rfl)
    · simp only [unwt, E0, E1]; norm_num
    · omega
  have hwt : ∀ k0 k1, feas k0 k1 → (k0, k1) ≠ (3, 2) → wt 3 2 < wt k0 k1 := by
    rintro k0 k1 ⟨h0 | h0, h1 | h1, hsum⟩ hne <;> subst h0 <;> subst h1
    · simp only [wt, J0, J1, E0, E1, ite_true, show (3 : ℕ) ≠ 2 by decide, ite_false]; nlinarith
    · simp only [wt, J0, J1, E0, E1, ite_true, show (3 : ℕ) ≠ 2 by decide, ite_false]; nlinarith
    · exact False.elim (hne rfl)
    · omega
  refine ⟨⟨Or.inl rfl, Or.inr rfl, by omega⟩, ⟨Or.inr rfl, Or.inl rfl, by omega⟩, by omega,
    hunwt, hwt, ?_, ?_⟩
  · rw [hz32, FailureTaxonomy.FT01]
    exact hp
  · rw [hz32, hz23, FailureTaxonomy.FT01, FailureTaxonomy.FT01]
    have e : Real.exp a / 2 ≤ Real.cosh a := by
      rw [Real.cosh_eq]
      linarith [Real.exp_pos (-a)]
    have q := Real.log_le_log (by positivity) e
    rw [Real.log_div (by positivity) (by norm_num), Real.log_exp] at q
    exact lt_of_lt_of_le (by unfold a; linarith) q

/-- Exact Cauchy-Schwarz transfer from separable Fisher objective `∑ J_l² E_l` to terminal logit
oscillation `width hv ((∑ l ∈ range L, a l) + u)`. -/
theorem sourceCap (hv : 0 < v) (L : ℕ) (a : ℕ → RVec v) (u : RVec v)
    (J E : ℕ → ℝ) (he : ∀ l < L, 0 ≤ E l)
    (hc : ∀ l < L, width hv (a l) ≤ J l * Real.sqrt (E l)) :
    width hv ((∑ l ∈ range L, a l) + u) ≤
      Real.sqrt (L * ∑ l ∈ range L, (J l) ^ 2 * E l) + width hv u := by
  let f := fun l => J l * Real.sqrt (E l)
  have hsum : ∑ l ∈ range L, f l ≤ Real.sqrt (L * ∑ l ∈ range L, (J l) ^ 2 * E l) := by
    have h := sum_mul_sq_le_sq_mul_sq (range L) (fun _ => (1 : ℝ)) f
    have e : ∑ l ∈ range L, (f l) ^ 2 = ∑ l ∈ range L, (J l) ^ 2 * E l := by
      refine sum_congr rfl fun i hi => ?_
      unfold f
      rw [mul_pow, Real.sq_sqrt (he _ (mem_range.mp hi))]
    apply Real.le_sqrt_of_sq_le
    rw [e] at h
    simpa using h
  have cap (x : RVec v) (j i : Fin v) : x j - x i ≤ width hv x :=
    sub_le_sub (le_sup' x (mem_univ j)) (inf'_le x (mem_univ i))
  refine sub_le_iff_le_add.mpr (sup'_le _ _ fun j _ => ?_)
  refine sub_le_iff_le_add'.mp (le_inf' _ _ fun i _ => ?_)
  apply sub_le_iff_le_add'.mpr
  apply sub_le_iff_le_add.mp
  simp only [Pi.add_apply, Finset.sum_apply, add_sub_add_comm, ← sum_sub_distrib]
  exact add_le_add ((sum_le_sum fun l hl => (cap (a l) j i).trans
    (hc l (mem_range.mp hl))).trans hsum) (cap u j i)

/-! ## §6. Transitive 7-Architecture Universal Hub Bridges & Kernel-Extractable Policy Ledger -/

/-- Operational zero-shot Dense-to-MoE logit-transport law on any `HubSpec`: decomposes terminal
student logit perturbation via `ExecutableHub.EX06` and transfers any oscillation cap `R` into full
greedy, KL, Pinsker, temperature, and slice decoding certificates (`AttentionAccuracyAndScalingLaw.Decoding`). -/
def MoELaw (H : HubSpec) : Prop :=
  ∀ (T : Net H.d H.vocab H.ops.length) (S : HubModel H)
    (c : Context H.vocab) (t : ℕ) (hv : 0 < H.vocab),
    let u := total T S.net c t
    u = (∑ j, src T S.net c t j) + outputDefect T S.net c t ∧
    ∀ R τ : ℝ, width hv u ≤ R → 0 < τ →
      Decoding hv (evalLogits T c t) (evalLogits S.net c t) R τ

/-- Transitive 7-architecture master theorem across ALL 7 canonical architectures in
`DenseAttentionBridge.family`, inheriting Module `#64` (`sevenRoPEEnvelopeAndTiltBridge`),
`sevenExecutableBridge`, `DenseToHybridIteration2.sequential_compound`, and `MoELaw`. -/
theorem sevenZeroShotMoEBridge (H : HubSpec) (h : H ∈ DenseAttentionBridge.family) :
    ready H = true ∧ ExecutableCertificate H ∧
    LayerLaw H ∧ HorizonLaw H.vocab ∧ (∃ hv : 0 < H.vocab, AllocationLaw hv) ∧
    WideLaw H ∧ RoPEEnvelopeTiltLaw H ∧ SpectrumSlowBandLaw H ∧
    DenseToHybridIteration2.SequentialCompoundLaw H ∧ MoELaw H := by
  obtain ⟨ok, _, _, _, ly, hor, ⟨hv, al, ex⟩, wl, rl, sl⟩ := sevenRoPEEnvelopeAndTiltBridge H h
  refine ⟨ok, sevenExecutableBridge H h, ly, hor, ⟨hv, al⟩, wl, rl, sl,
    DenseToHybridIteration2.sequential_compound H, ?_⟩
  obtain ⟨_, _, _, _, b, _⟩ := ex
  intro T S c t hv' u
  obtain ⟨eq, de⟩ := EX06 T S.net c t
  refine ⟨de, ?_⟩
  intro R τ hR ht
  let z := evalLogits T c t
  let y := evalLogits S.net c t
  let f : ℕ → RVec H.vocab := fun i => if i = 0 then z else y
  have step (i : ℕ) (hi : i < 1) (j k : Fin H.vocab) :
      (f (i + 1) k - f (i + 1) j) - (f i k - f i j) ≤ 0 * |drift b.a| + R := by
    have hu : u k - u j ≤ width hv' u :=
      sub_le_sub (le_sup' u (mem_univ k)) (inf'_le u (mem_univ j))
    rw [show i = 0 by omega]
    change (evalLogits S.net c t k - evalLogits S.net c t j) -
      (z k - z j) ≤ 0 * |drift b.a| + R
    rw [eq, Pi.add_apply, Pi.add_apply]
    change (z k + u k - (z j + u j)) - (z k - z j) ≤ 0 * |drift b.a| + R
    linarith
  have hd := (ly 1 1 (by decide) hv' (fun _ => b) f (fun _ => 0)
    (fun _ => R) (by simp) step).2 τ ht
  simpa [f, z, y] using hd

/-- Conditional surrogate-to-decoding transfer across ALL 7 canonical architectures in
`DenseAttentionBridge.family`: composes `sevenZeroShotMoEBridge` (`EX06` + `MoELaw`) and `sourceCap`
to turn per-source (`H.ops.length + 1` sources) oscillation sensitivity bounds
`width hv (src j) ≤ J j * √(E j)` and output-defect cap `Rout` directly into full `#61` `Decoding`
certificates (greedy, KL, Pinsker, temperature, slice). -/
theorem surrogateToDecoding (H : HubSpec) (h : H ∈ DenseAttentionBridge.family)
    (T : Net H.d H.vocab H.ops.length) (S : HubModel H)
    (c : Context H.vocab) (t : ℕ) (hv : 0 < H.vocab)
    (J E : ℕ → ℝ) (Rout τ : ℝ) (hτ : 0 < τ)
    (hE : ∀ j < H.ops.length + 1, 0 ≤ E j)
    (hSrc : ∀ j : Fin (H.ops.length + 1),
      width hv (src T S.net c t j) ≤ J j.val * Real.sqrt (E j.val))
    (hOut : width hv (outputDefect T S.net c t) ≤ Rout) :
    Decoding hv (evalLogits T c t) (evalLogits S.net c t)
      (Real.sqrt ((H.ops.length + 1 : ℕ) * ∑ j ∈ range (H.ops.length + 1), (J j) ^ 2 * E j) +
        Rout) τ := by
  have hmoe := (sevenZeroShotMoEBridge H h).2.2.2.2.2.2.2.2.2 T S c t hv
  let a : ℕ → RVec H.vocab := fun j =>
    if hj : j < H.ops.length + 1 then src T S.net c t ⟨j, hj⟩ else 0
  have hsum : (∑ j : Fin (H.ops.length + 1), src T S.net c t j) =
      ∑ j ∈ range (H.ops.length + 1), a j := by
    rw [← Fin.sum_univ_eq_sum_range a]
    refine sum_congr rfl fun j _ => ?_
    dsimp only [a]
    split_ifs with hlt
    · rfl
    · exact absurd j.isLt hlt
  have ha : ∀ j < H.ops.length + 1, width hv (a j) ≤ J j * Real.sqrt (E j) := by
    intro j hj
    dsimp only [a]
    split_ifs
    exact hSrc ⟨j, hj⟩
  have hcap := sourceCap hv (H.ops.length + 1) a (outputDefect T S.net c t) J E hE ha
  have hu : width hv (total T S.net c t) ≤
      Real.sqrt ((H.ops.length + 1 : ℕ) * ∑ j ∈ range (H.ops.length + 1), (J j) ^ 2 * E j) +
        Rout := by
    rw [hmoe.1, hsum]
    linarith [hcap, hOut]
  exact hmoe.2 _ τ hu hτ

/-- Euclidean embedding helper `RVec d → EuclideanSpace ℝ (Fin d)` for Module `#65`. -/
abbrev eu65 {d : ℕ} (x : RVec d) : EuclideanSpace ℝ (Fin d) := WithLp.toLp 2 x

/-- Exact 7-architecture executable SwiGLU gate-first skip bound: binds `ExecutableHub.swigluOut B x`
directly to `gateFirstSkipBound` for EVERY `H ∈ DenseAttentionBridge.family`, arbitrary feature width
`w`, input `x`, and selected active neuron set `S`. -/
theorem sevenGateFirst (H : HubSpec) (h : H ∈ DenseAttentionBridge.family)
    {w : ℕ} (B : Feature H.d w) (x : RVec H.d) (S : Finset (Fin w)) :
    let g := lin B.gate x
    let u := fun i => eu65 (B.up i)
    let d := fun i => eu65 fun r => B.down r i
    let y := fun i => swigluScalar (g i) ⟪u i, eu65 x⟫ • d i
    ready H = true ∧ ‖eu65 (ExecutableHub.swigluOut B x) - ∑ i ∈ S, y i‖ ≤
      ∑ i ∈ univ \ S, |siluAct (g i)| * (‖u i‖ * ‖eu65 x‖) * ‖d i‖ := by
  intro g u d y
  have e : eu65 (ExecutableHub.swigluOut B x) = ∑ i, y i := by
    ext j
    simp only [eu65, ExecutableHub.swigluOut, y, u, d, g, WithLp.ofLp_sum, Finset.sum_apply,
      PiLp.smul_apply, smul_eq_mul, PiLp.inner_apply, Real.inner_apply, swigluScalar]
    change ∑ i, B.down j i * (siluAct (lin B.gate x i) * (∑ r, B.up i r * x r)) = _
    exact sum_congr rfl fun _ _ => mul_comm _ _
  refine ⟨List.all_eq_true.mp readyLedger H h, ?_⟩
  rw [e, ← sum_sdiff_eq_sub (subset_univ S)]
  exact (gateFirstSkipBound _ (eu65 x) g u d).1

/-- Exact 7-architecture certified Split-Nibble Bit-Plane SwiGLU execution bridge: for EVERY
`H ∈ DenseAttentionBridge.family` and any `Feature H.d w` whose gate and up matrices are bit-plane
represented (`B.gate i r = sG i * (16 * qHiG i r + qLoG i r)` and
`B.up i r = sU i * (16 * qHiU i r + qLoU i r)` for integer high planes `qHiG, qHiU` — covering both
signed `[-7, 7]` and rebased `[-8, 7]` 4-bit nibbles — with bounded low-plane residuals `δG, δU`),
composes `bitPlaneCertifiedCover` (purely Stage-1 threshold `θ = C.inf' hC L`) and `sevenGateFirst`
over the SAME matrices and input `x`, certifying:
1. `ready H = true`,
2. exact-real Stage-2 reconstruction of `lin B.gate x i` and `lin B.up x i`,
3. zero false-negative pruning `A ⊆ S_cand` where `S_cand = {i | θ ≤ U i}`, and
4. exact `ExecutableHub.swigluOut B x` output-error bound for ANY executed support `S`. -/
theorem sevenBitPlaneCertified (H : HubSpec) (h : H ∈ DenseAttentionBridge.family)
    {w : ℕ} (B : Feature H.d w) (x : RVec H.d)
    (A C : Finset (Fin w)) (hC : C.Nonempty) (hc : A.card = C.card)
    (cG cU δG δU : ℝ) (hδG0 : 0 ≤ δG) (hδU0 : 0 ≤ δU)
    (sG sU : Fin w → ℝ) (qHiG qLoG qHiU qLoU : Fin w → Fin H.d → ℤ)
    (hGate : ∀ i r, B.gate i r = sG i * (16 * (qHiG i r : ℝ) + (qLoG i r : ℝ)))
    (hUp : ∀ i r, B.up i r = sU i * (16 * (qHiU i r : ℝ) + (qLoU i r : ℝ)))
    (hG : ∀ i r, |(qLoG i r : ℝ) - cG| ≤ δG)
    (hU : ∀ i r, |(qLoU i r : ℝ) - cU| ≤ δU)
    (ht : ∀ i ∈ A, ∀ j ∉ A,
      |swigluScalar (lin B.gate x j) (lin B.up x j)| ≤
      |swigluScalar (lin B.gate x i) (lin B.up x i)|) :
    let xL1 := ∑ r : Fin H.d, |x r|
    let xSum := ∑ r : Fin H.d, x r
    let gCoarse := fun i => 16 * (∑ r : Fin H.d, (sG i * (qHiG i r : ℝ)) * x r) + sG i * cG * xSum
    let uCoarse := fun i => 16 * (∑ r : Fin H.d, (sU i * (qHiU i r : ℝ)) * x r) + sU i * cU * xSum
    let ε := fun i => δG * |sG i| * xL1
    let η := fun i => δU * |sU i| * xL1
    let band := fun i => (11 / 10 * ε i) * (|uCoarse i| + η i) + |siluAct (gCoarse i)| * η i
    let L := fun i => |swigluScalar (gCoarse i) (uCoarse i)| - band i
    let U := fun i => |swigluScalar (gCoarse i) (uCoarse i)| + band i
    let θ := C.inf' hC L
    let sCand := univ.filter (fun i => θ ≤ U i)
    let g := lin B.gate x
    let u := fun i => eu65 (B.up i)
    let dv := fun i => eu65 fun r => B.down r i
    let y := fun i => swigluScalar (g i) ⟪u i, eu65 x⟫ • dv i
    ready H = true ∧
    (∀ i, lin B.gate x i = 16 * (∑ r : Fin H.d, (sG i * (qHiG i r : ℝ)) * x r) +
        ∑ r : Fin H.d, (sG i * (qLoG i r : ℝ)) * x r ∧
      lin B.up x i = 16 * (∑ r : Fin H.d, (sU i * (qHiU i r : ℝ)) * x r) +
        ∑ r : Fin H.d, (sU i * (qLoU i r : ℝ)) * x r) ∧
    A ⊆ sCand ∧
    ∀ S : Finset (Fin w),
      ‖eu65 (ExecutableHub.swigluOut B x) - ∑ i ∈ S, y i‖ ≤
        ∑ i ∈ univ \ S, |siluAct (g i)| * (‖u i‖ * ‖eu65 x‖) * ‖dv i‖ := by
  intro xL1 xSum gCoarse uCoarse ε η band L U θ sCand g u dv y
  have hgEq : ∀ i, lin B.gate x i = bitPlaneRowDot (sG i) 16 (qHiG i) (qLoG i) x := fun i => by
    change ∑ r : Fin H.d, B.gate i r * x r =
      ∑ r : Fin H.d, (sG i * (16 * (qHiG i r : ℝ) + (qLoG i r : ℝ))) * x r
    exact sum_congr rfl fun r _ => by rw [hGate i r]
  have huEq : ∀ i, lin B.up x i = bitPlaneRowDot (sU i) 16 (qHiU i) (qLoU i) x := fun i => by
    change ∑ r : Fin H.d, B.up i r * x r =
      ∑ r : Fin H.d, (sU i * (16 * (qHiU i r : ℝ) + (qLoU i r : ℝ))) * x r
    exact sum_congr rfl fun r _ => by rw [hUp i r]
  have ht' : ∀ i ∈ A, ∀ j ∉ A,
      |swigluScalar (bitPlaneRowDot (sG j) 16 (qHiG j) (qLoG j) x)
        (bitPlaneRowDot (sU j) 16 (qHiU j) (qLoU j) x)| ≤
      |swigluScalar (bitPlaneRowDot (sG i) 16 (qHiG i) (qLoG i) x)
        (bitPlaneRowDot (sU i) 16 (qHiU i) (qLoU i) x)| := by
    intro i hi j hj
    simpa only [← hgEq, ← huEq] using ht i hi j hj
  have hcov := bitPlaneCertifiedCover A C hC 16 cG cU δG δU hδG0 hδU0
    sG sU qHiG qLoG qHiU qLoU x hG hU hc ht'
  refine ⟨List.all_eq_true.mp readyLedger H h, ?_, ?_, fun S => (sevenGateFirst H h B x S).2⟩
  · intro i
    rw [hgEq i, huEq i]
    exact hcov.1 i
  · intro i hi
    exact mem_filter.mpr ⟨mem_univ i, hcov.2.2 i hi⟩

/-- Kernel-reducible Module `#65` 10-tuple integer policy ledger:
`(w8Qmax, bitPlaneRadix, offsetMidNum, offsetMidDen, siluLipNum, siluLipDen, sepInt4P34Num, sepInt4P34Den, bitPlaneP34Num, bitPlaneP34Den)` =
`(127, 16, 15, 2, 11, 10, 300, 101, 25, 7)` (mechanically extracted via `Kernel.whnf`
in `ExportSpecsV80Ext`). -/
def policyTuple65 : ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ :=
  (2 ^ 7 - 1, 2 ^ 4, 15, 2, 11, 10, 300, 101, 25, 7)

/-- Exact kernel-reducible Module `#65` policy ledger. -/
theorem policyLedger65 : policyTuple65 = (127, 16, 15, 2, 11, 10, 300, 101, 25, 7) := rfl

/-- Direct semantic coupling tying all 10 entries of `policyTuple65` directly to:
1. `halfStep` + `bitPlaneFullInt8RowBridge` on the SAME nearest-integer quantized `INT8` weight row
   (`w8Qmax = 127`, `bitPlaneRadix = 16`, `offsetMid = 15/2`),
2. `sketchScoreBand` (`siluLip = 11/10`),
3. `bilinearBandwidthLedger` (`sepInt4P34 = 300/101`), and
4. `bitPlaneStorageAndTraffic` (`bitPlaneP34 = 25/7` plus certified crossover `1 + α + ρ < 1 + 3 * ρ ↔ α < 2 * ρ`). -/
theorem policyCertCoupling65 {d : ℕ} (w x : Fin d → ℝ) (s : ℝ) (hs : 0 < s)
    (hw : ∀ r, |w r| ≤ (policyTuple65.1 : ℕ) * s) (q : Fin d → ℤ)
    (hq : ∀ r (z : ℤ), |w r - (q r : ℝ) * s| ≤ |w r - (z : ℝ) * s|)
    (g u G U ε η α ρ : ℝ) (hg : |g - G| ≤ ε) (hu : |u - U| ≤ η)
    (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (hρα : ρ ≤ α) (hα1 : α ≤ 1) :
    (∃ uHi uLo : Fin d → ℤ,
      let qHi : Fin d → ℤ := fun r => uHi r - 8
      let B : ℝ := (policyTuple65.2.1 : ℝ)
      let mid : ℝ := (policyTuple65.2.2.1 : ℝ) / (policyTuple65.2.2.2.1 : ℝ)
      let gHi := ∑ r : Fin d, (s * (qHi r : ℝ)) * x r
      let gLo := ∑ r : Fin d, (s * (uLo r : ℝ)) * x r
      (∀ r, |q r| ≤ (policyTuple65.1 : ℤ) ∧ |w r - (q r : ℝ) * s| ≤ s / 2) ∧
      (∀ r, 0 ≤ uHi r ∧ uHi r ≤ (policyTuple65.2.2.1 : ℤ) ∧
        0 ≤ uLo r ∧ uLo r ≤ (policyTuple65.2.2.1 : ℤ) ∧
        q r = (policyTuple65.2.1 : ℤ) * qHi r + uLo r) ∧
      bitPlaneRowDot s B qHi uLo x = B * gHi + gLo ∧
      |bitPlaneRowDot s B qHi uLo x - (B * gHi + s * mid * (∑ r : Fin d, x r))| ≤
        mid * s * (∑ r : Fin d, |x r|)) ∧
    abs (|swigluScalar g u| - |swigluScalar G U|) ≤
      ((policyTuple65.2.2.2.2.1 : ℝ) / (policyTuple65.2.2.2.2.2.1 : ℝ) * ε) * (|U| + η) +
        |siluAct G| * η ∧
    (6 : ℝ) / (1 + 3 * (34 / 100)) =
      (policyTuple65.2.2.2.2.2.2.1 : ℝ) / (policyTuple65.2.2.2.2.2.2.2.1 : ℝ) ∧
    (6 : ℝ) / (1 + 2 * (34 / 100)) =
      (policyTuple65.2.2.2.2.2.2.2.2.1 : ℝ) / (policyTuple65.2.2.2.2.2.2.2.2.2 : ℝ) ∧
    (1 + α + ρ < 1 + 3 * ρ ↔ α < 2 * ρ) := by
  have hrow := bitPlaneFullInt8RowBridge w x s hs (by simpa [policyTuple65] using hw) q hq
  have hsb := sketchScoreBand g u G U ε η hg hu
  have hbw := (bilinearBandwidthLedger (α := 1) (ρ := 34 / 100)
    (by norm_num) (by norm_num) (by norm_num) le_rfl).2.2.1
  have hst := bitPlaneStorageAndTraffic hρ0 hρ1 hρα hα1
  refine ⟨?_, ?_, ?_, ?_, hst.2.1.2.2.2.2⟩
  · obtain ⟨uHi, uLo, h1, h2, _, h4, h5, _⟩ := hrow
    exact ⟨uHi, uLo, by simpa [policyTuple65] using h1, by simpa [policyTuple65] using h2,
      by simpa [policyTuple65] using h4, by simpa [policyTuple65] using h5⟩
  · simpa [policyTuple65] using hsb
  · simpa [policyTuple65] using hbw
  · simpa [policyTuple65] using hst.2.2.2.1

end
end Chord.V80.ZeroShotDenseToMoEKLD
