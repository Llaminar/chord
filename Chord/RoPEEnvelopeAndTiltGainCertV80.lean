-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.WideCellMinimaxBreakdownAndVarianceCertV80
import Mathlib.Analysis.Real.Pi.Bounds

/-!
# Chord v8.0 Module #64 — RoPE Band-Spinning Envelopes, Slow-Band Protected Selection & Sharp Tilt-Gain Certificates

Exact-real, geometric, combinatorial, and Unified Hub-space (`HubSpec`) formalization of the
two-part `32K+` retrieval gap and its provably robust `32K → 1M+` solution:

1. **Failure Mode A — Multi-Band `rotate_half` RoPE Geometry, AABB Inflation & Coupled-Phase Gap:**
   - Exact 2D rotation isometry and relative-phase identities (`rot2D`, `dot2`, `rotNormSq`,
     `rotRelative`) lifted to `rotate_half` paired coordinates `(j, j + m)` on `Vec (m + m)`
     (`rotateHalf`, `rotateHalfNormSq`, `rotateHalfDot`).
   - Sharp per-plane `√2` AABB inflation over the 2D disk support (`planeBoxSharp` and exact
     equality witness `planeBoxSharpWitness`), associative `D/2` pair-norm merge (`pairNormOn`,
     `pairNormOn_nonneg`, `pairNormOn_sound`, `pairNormMerge`), exact two-sided hybrid envelope
     dominating both `AdaptiveRetrieval.lower` and `AdaptiveRetrieval.upper` (`pairU64`, `hyb64`,
     `hybrid64`, `hybridPointExact`), and Astra's sharp coupled-harmonic ceiling
     (`coupledArcGap`: `-cos t + cos (t / 2) ≤ 9 / 8 < 2`).
   - Multi-band blindness & rescue witness (`multiBandBlindnessAndRescueWitness`): in `6D`
     (`1` unspun slow semantic plane + `2` spun high-frequency planes), a zero-score spun
     distractor cell beats an aligned needle cell under BOTH full `upper` AND tight `hyb64`
     for large spun amplitude `R_H`, whereas the slow-band box upper bound `slowBoxU64`
     (reusing existing `k_min/k_max` metadata with zero extra VRAM) strictly ranks the needle
     ahead of the distractor for ALL `R_H > 0`.

2. **Model-Agnostic Arbitrary-Spectrum Slow-Band Protected Frontier Selection (`K1` & Phase 2B `Launch A`, Uniform `0 → 1M` Rule 7 + UniversalHub Generality):**
   - Arbitrary per-plane frequency spectrum `ω : Fin m → ℝ` unspun slow-band mask
     `slowPlanes ω span θCut = {j | |ω j| * span < θCut}` (`slowPlanesAntitone`,
     `slowPlanesPartialRoPE` covering partial RoPE `ω j = 0` and pure NoPE `ω ≡ 0`,
     `slowPlanesMonotoneCutoff` proving exact equivalence with suffix cutoffs for any nonnegative
     nonincreasing spectrum satisfying the prefix/suffix threshold separation).
   - Mask-based protected slot policy `lowSlotsMask` (`lowSlotsMaskBudgetPartition`: activates `1`
     protected slot strictly when BOTH spun `S ≠ univ` and unspun `S.Nonempty` planes coexist at
     `2 ≤ k`, cleanly returning `0` on pure NoPE `S = univ` or fully-spun `S = ∅`), monotone rank
     subsetting (`rankSubset64`), single-level survival (`protected64`), multi-level inductive
     ancestor survival (`reservedSurvivalPath`), and concrete multi-regime witnesses
     (`leafSpinCutoffWitness`, `oneMillionUnspunCutoffWitness`, `multiRegimeSpectrumWitnesses`
     across `rope_theta ∈ {10^4, 5×10^5, 10^6, 10^7}`, partial RoPE, and pure NoPE).

3. **Failure Mode B — Sharp Tilt-Gain Law `betaDelta`, Zero-Metadata Spread Tightening & Honest KL:**
   - Greatest interior tilt slope `betaDelta δ a = beta (a / (1 - δ))` (`betaDeltaGreatest`,
     `betaDeltaMono`), exact `2(1 - δ)` recovery ratio over Module `#63`'s `beta (2 * a)`
     (`tiltGainRecovery`: `63 / 32 = 1.96875×` at `δ = 1 / 64`, `32×` smaller relative gap vs
     `1 / a`, and exact unit slope on `a ≤ 63 / 64`).
   - Honest forward-KL upper bound (`tiltKLUpperBound`:
     `D_KL(p ‖ q_δ) ≤ D_KL(p ‖ Unif) + log (1 / δ) ≤ log (|u| / δ)`) paired with a sharp
     2-token counterexample refuting the naive `log (1 / δ)` claim (`tiltNaiveKLCounterexample`).
   - Convex-hull norm preservation (`tiltConvexHullNormBound`) and Phase 2B projected `R_g = C_g U`
     + radial ball clipping compatibility (`tiltPhase2BRadialCompat`).

4. **Operational `Row64` Certificate, Drift Identity, 7-Architecture UniversalHub Bridge & Policy Ledger:**
   - Separate Module `#64` row certificate (`Row64`) preserving Module `#63`'s `WideRow` untouched,
     zero-metadata dual-endpoint + Samuelson spread tightening (`aEff`, `spread64`), `1/64` weight
     floor (`b64`, `tiltFloor64`), exact emitted mass & numerator identities (`m64`, `score64`,
     `tiltMoment64`, `emittedMass64`, `emittedNumerator64`, `emitted64`, `fold64`), exact readout
     drift decomposition (`corr64`, `drift64`, `driftEq64`), operational Hub law (`RoPEEnvelopeTiltLaw`,
     `liftWide64`), transitive 7-architecture master theorem (`sevenRoPEEnvelopeAndTiltBridge`),
     multi-step stochastic rollout horizon (`ropeStochasticHorizon`), non-vacuous concrete witnesses
     (`row64TighteningWitness`, `row64Wide700Witness`), and kernel-extractable coupled policy ledger
     (`policyTuple64`, `policyLedger64`, `policyCertCoupling64`).

## Interpretation contract

* All geometric, envelope, rank-survival, tilt, KL, and readout-drift theorems hold over exact real
  arithmetic (`ℝ`); GPU floating-point rounding enclosures, PTX spill budgets, and live checkpoint
  EM scores remain runtime/kernel implementation obligations verified separately on hardware.
* `multiBandBlindnessAndRescueWitness` and `reservedSurvivalPath` certify needle survival conditional
  on slow-band ranking dominance along the ancestor path; they do not claim unconditional recall when
  a head's signal lies exclusively in spun high-frequency planes.
-/

namespace Chord.V80.RoPEEnvelopeAndTiltCert
noncomputable section

open Chord Chord.V67 Chord.V70 Chord.V73 Chord.V73.UnifiedRep Chord.V73.GroupedPaged.Subquadratic
open Finset Real ParetoHub ExecutableHub AdaptiveRetrieval
open DenseAttentionBridge BridgeTailTightening AttentionAccuracyAndScalingLaw NativeMTPKernel
open WideCellVarianceCert

/-! ## §1. Exact 2D `rotate_half` RoPE Geometry, AABB Inflation & Hybrid Envelopes -/

/-- Planar 2D rotation by angle `θ` acting on `(x, y) ∈ ℝ × ℝ`. -/
def rot2D (θ : ℝ) (v : ℝ × ℝ) : ℝ × ℝ :=
  (v.1 * cos θ - v.2 * sin θ, v.1 * sin θ + v.2 * cos θ)

/-- Planar Euclidean inner product on `ℝ × ℝ`. -/
def dot2 (v w : ℝ × ℝ) : ℝ := v.1 * w.1 + v.2 * w.2

/-- Exact 2D rotational invariance of squared Euclidean pair norm. -/
theorem rotNormSq (θ : ℝ) (v : ℝ × ℝ) :
    dot2 (rot2D θ v) (rot2D θ v) = dot2 v v := by
  unfold dot2 rot2D
  dsimp only
  linear_combination (v.1 ^ 2 + v.2 ^ 2) * Real.sin_sq_add_cos_sq θ

/-- Exact relative-phase identity for planar RoPE inner products:
`⟨R(a) q, R(b) k⟩ = ⟨q, R(b - a) k⟩`. -/
theorem rotRelative (a b : ℝ) (q k : ℝ × ℝ) :
    dot2 (rot2D a q) (rot2D b k) = dot2 q (rot2D (b - a) k) := by
  simp only [dot2, rot2D, Real.sin_sub, Real.cos_sub]
  ring

/-- Multi-plane `rotate_half` RoPE operator on `Vec (m + m)` pairing `(Fin.castAdd m j, Fin.natAdd m j)`
(matching HuggingFace/Qwen2.5 `rotate_half` layout with `D = 2 * m`). -/
def rotateHalf {m : ℕ} (θ : Fin m → ℝ) (v : AdaptiveRetrieval.Vec (m + m)) :
    AdaptiveRetrieval.Vec (m + m) :=
  WithLp.toLp 2 fun a : Fin (m + m) =>
    if h : a.val < m then
      let j : Fin m := ⟨a.val, h⟩
      (rot2D (θ j) (v (Fin.castAdd m j), v (Fin.natAdd m j))).1
    else
      let j : Fin m := ⟨a.val - m, by omega⟩
      (rot2D (θ j) (v (Fin.castAdd m j), v (Fin.natAdd m j))).2

private theorem rotateHalf_castAdd {m : ℕ} (θ : Fin m → ℝ)
    (v : AdaptiveRetrieval.Vec (m + m)) (j : Fin m) :
    rotateHalf θ v (Fin.castAdd m j) =
      (rot2D (θ j) (v (Fin.castAdd m j), v (Fin.natAdd m j))).1 := by
  unfold rotateHalf
  change (if h : (Fin.castAdd m j).val < m then _ else _) = _
  rw [dite_eq_left (show (Fin.castAdd m j).val < m by simp)]
  rfl

private theorem rotateHalf_natAdd {m : ℕ} (θ : Fin m → ℝ)
    (v : AdaptiveRetrieval.Vec (m + m)) (j : Fin m) :
    rotateHalf θ v (Fin.natAdd m j) =
      (rot2D (θ j) (v (Fin.castAdd m j), v (Fin.natAdd m j))).2 := by
  unfold rotateHalf
  change (if h : (Fin.natAdd m j).val < m then _ else _) = _
  have hge : ¬ (Fin.natAdd m j).val < m := by simp
  rw [dite_eq_right hge]
  have heq : (⟨(Fin.natAdd m j).val - m, by omega⟩ : Fin m) = j := by
    ext; simp
  rw [heq]

/-- Exact `rotate_half` RoPE Euclidean norm preservation across all `m` paired planes. -/
theorem rotateHalfNormSq {m : ℕ} (θ : Fin m → ℝ) (v : AdaptiveRetrieval.Vec (m + m)) :
    ‖rotateHalf θ v‖ ^ 2 = ‖v‖ ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq,
    Fin.sum_univ_add, Fin.sum_univ_add, ← sum_add_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  simp only [Real.norm_eq_abs, sq_abs, rotateHalf_castAdd, rotateHalf_natAdd]
  have h := rotNormSq (θ j) (v (Fin.castAdd m j), v (Fin.natAdd m j))
  unfold dot2 at h
  dsimp only at h
  linarith

/-- Exact `rotate_half` RoPE relative-phase inner product across all `m` paired planes:
`⟨rotateHalf a q, rotateHalf b k⟩ = ⟨q, rotateHalf (b - a) k⟩`. -/
theorem rotateHalfDot {m : ℕ} (a b : Fin m → ℝ)
    (q k : AdaptiveRetrieval.Vec (m + m)) :
    inner ℝ (rotateHalf a q) (rotateHalf b k) =
      inner ℝ q (rotateHalf (fun j => b j - a j) k) := by
  rw [EuclideanSpace.inner_eq_star_dotProduct, EuclideanSpace.inner_eq_star_dotProduct,
    dotProduct, dotProduct, Fin.sum_univ_add, Fin.sum_univ_add, ← sum_add_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  simp only [star_trivial, rotateHalf_castAdd, rotateHalf_natAdd]
  have h := rotRelative (a j) (b j)
    (q (Fin.castAdd m j), q (Fin.natAdd m j))
    (k (Fin.castAdd m j), k (Fin.natAdd m j))
  unfold dot2 at h
  dsimp only at h
  linarith

/-- Sharp per-plane 2D AABB inflation bound: for any 2D coordinate box `[lx, hx] × [ly, hy]`
contained in `[-r, r]²` (`r ≥ 0`), the axis-aligned box support is at most
`r * (|qx| + |qy|) ≤ √2 * r * √(qx² + qy²)` (up to a `√2` factor above the exact 2D disk bound). -/
theorem planeBoxSharp (qx qy lx hx ly hy r : ℝ) (hr : 0 ≤ r)
    (hlx : |lx| ≤ r) (hhx : |hx| ≤ r) (hly : |ly| ≤ r) (hhy : |hy| ≤ r) :
    let box2 := max (qx * lx) (qx * hx) + max (qy * ly) (qy * hy)
    box2 ≤ r * (|qx| + |qy|) ∧ r * (|qx| + |qy|) ≤ √2 * (r * √(qx ^ 2 + qy ^ 2)) := by
  intro box2
  have h1 : max (qx * lx) (qx * hx) ≤ r * |qx| := by
    refine max_le ?_ ?_
    · exact (le_abs_self _).trans (by rw [abs_mul, mul_comm]; exact mul_le_mul_of_nonneg_right hlx (abs_nonneg qx))
    · exact (le_abs_self _).trans (by rw [abs_mul, mul_comm]; exact mul_le_mul_of_nonneg_right hhx (abs_nonneg qx))
  have h2 : max (qy * ly) (qy * hy) ≤ r * |qy| := by
    refine max_le ?_ ?_
    · exact (le_abs_self _).trans (by rw [abs_mul, mul_comm]; exact mul_le_mul_of_nonneg_right hly (abs_nonneg qy))
    · exact (le_abs_self _).trans (by rw [abs_mul, mul_comm]; exact mul_le_mul_of_nonneg_right hhy (abs_nonneg qy))
  have hl1 : |qx| + |qy| ≤ √2 * √(qx ^ 2 + qy ^ 2) := by
    have hsq : (|qx| + |qy|) ^ 2 ≤ (√2 * √(qx ^ 2 + qy ^ 2)) ^ 2 := by
      rw [mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2),
        Real.sq_sqrt (by positivity : 0 ≤ qx ^ 2 + qy ^ 2)]
      nlinarith [sq_abs qx, sq_abs qy, sq_nonneg (|qx| - |qy|)]
    have hrt := Real.sqrt_le_sqrt hsq
    rwa [Real.sqrt_sq (by positivity), Real.sqrt_sq (by positivity)] at hrt
  refine ⟨by linarith, ?_⟩
  have hmul := mul_le_mul_of_nonneg_left hl1 hr
  linarith

/-- Sharpness witness for `planeBoxSharp`: for `q = (1, 1)` and four quarter-turn axis keys
`(±r, 0), (0, ±r)` (`r > 0`), the 2D AABB upper bound equals `2 * r = √2 * (r * √2)`, attaining
the exact `√2` inflation factor above the exact 2D disk support `r * √2`. -/
theorem planeBoxSharpWitness {r : ℝ} (hr : 0 < r) :
    let box2 := max ((1 : ℝ) * (-r)) ((1 : ℝ) * r) + max ((1 : ℝ) * (-r)) ((1 : ℝ) * r)
    let disk2 := r * √((1 : ℝ) ^ 2 + (1 : ℝ) ^ 2)
    box2 = 2 * r ∧ disk2 = r * √2 ∧ box2 = √2 * disk2 ∧ disk2 < box2 := by
  intro box2 disk2
  have hbox : box2 = 2 * r := by
    simp only [box2, one_mul, max_eq_right (by linarith : -r ≤ r)]
    ring
  have hdisk : disk2 = r * √2 := by
    norm_num [disk2]
  have hratio : box2 = √2 * disk2 := by
    rw [hbox, hdisk]
    have h2 : √2 * √2 = 2 := Real.mul_self_sqrt (by norm_num)
    nlinarith
  have hlt : disk2 < box2 := by
    rw [hbox, hdisk]
    have hsq : √2 < 2 := by
      rw [Real.sqrt_lt' (by norm_num)]
      norm_num
    nlinarith
  exact ⟨hbox, hdisk, hratio, hlt⟩

/-- Sharp coupled-harmonic RoPE ceiling: for two planes rotating at harmonic ratio `2 : 1`,
`-cos t + cos (t / 2) ≤ 9 / 8 < 2` for every real phase `t`, proving that coupled phases can
strictly beat the independent sum-of-radii bound `2`. -/
theorem coupledArcGap (t : ℝ) : -cos t + cos (t / 2) ≤ 9 / 8 := by
  have e : cos t = 2 * cos (t / 2) ^ 2 - 1 := by
    simpa only [show 2 * (t / 2) = t by ring] using Real.cos_two_mul (t / 2)
  nlinarith [sq_nonneg (cos (t / 2) - 1 / 4)]

/-- Exact per-plane maximum 2D key norm `r_j(u) = max_{i ∈ u} √(k_i(j)² + k_i(j+m)²)` over a
nonempty cell `u` (`D/2` values per node, strictly RoPE-phase-invariant). -/
def pairNormOn {m : ℕ} (k : ℕ → AdaptiveRetrieval.Vec (m + m))
    (u : Cell) (hu : u.Nonempty) (j : Fin m) : ℝ :=
  u.sup' hu fun i => √(k i (Fin.castAdd m j) ^ 2 + k i (Fin.natAdd m j) ^ 2)

/-- Nonnegativity of `pairNormOn`. -/
theorem pairNormOn_nonneg {m : ℕ} (k : ℕ → AdaptiveRetrieval.Vec (m + m))
    (u : Cell) (hu : u.Nonempty) (j : Fin m) : 0 ≤ pairNormOn k u hu j := by
  obtain ⟨i, hi⟩ := hu
  exact le_trans (Real.sqrt_nonneg _) (le_sup' (fun t => √(k t (Fin.castAdd m j) ^ 2 + k t (Fin.natAdd m j) ^ 2)) hi)

/-- Pointwise soundness of `pairNormOn`: every key in `u` satisfies `k_x² + k_y² ≤ r_j(u)²`. -/
theorem pairNormOn_sound {m : ℕ} (k : ℕ → AdaptiveRetrieval.Vec (m + m))
    (u : Cell) (hu : u.Nonempty) (j : Fin m) {i : ℕ} (hi : i ∈ u) :
    k i (Fin.castAdd m j) ^ 2 + k i (Fin.natAdd m j) ^ 2 ≤ pairNormOn k u hu j ^ 2 := by
  have hle : √(k i (Fin.castAdd m j) ^ 2 + k i (Fin.natAdd m j) ^ 2) ≤ pairNormOn k u hu j :=
    le_sup' (fun t => √(k t (Fin.castAdd m j) ^ 2 + k t (Fin.natAdd m j) ^ 2)) hi
  have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg _) hle 2
  rwa [Real.sq_sqrt (by positivity)] at hsq

/-- Exact associative `max` merge law for `pairNormOn` across any union of nonempty cells. -/
theorem pairNormMerge {m : ℕ} (k : ℕ → AdaptiveRetrieval.Vec (m + m))
    {u v : Cell} (hu : u.Nonempty) (hv : v.Nonempty) (j : Fin m) :
    pairNormOn k (u ∪ v) (hu.mono subset_union_left) j =
      max (pairNormOn k u hu j) (pairNormOn k v hv j) := by
  unfold pairNormOn
  exact sup'_union hu hv _

/-- Exact per-plane hybrid upper bound intersecting the 2D `rotate_half` coordinate box support
with the 2D phase-invariant disk bound `r_j * √(q_j² + q_{j+m}²)`. -/
def pairU64 {m : ℕ} (q : AdaptiveRetrieval.Vec (m + m)) (B : Box (m + m))
    (r : Fin m → ℝ) (j : Fin m) : ℝ :=
  let i := Fin.castAdd m j
  let k := Fin.natAdd m j
  min (max (q i * B.lo i) (q i * B.hi i) + max (q k * B.lo k) (q k * B.hi k))
    (r j * √(q i ^ 2 + q k ^ 2))

/-- Full hybrid plane-wise + Euclidean-ball upper envelope on `Vec (m + m)`. -/
def hyb64 {m : ℕ} (q : AdaptiveRetrieval.Vec (m + m)) (B : Box (m + m))
    (A : Ball (m + m)) (r : Fin m → ℝ) : ℝ :=
  min (∑ j, pairU64 q B r j) (ballU q A)

/-- Two-sided soundness and weak dominance (`≤`) of `hyb64` over `AdaptiveRetrieval.lower`/`upper`
(with strict improvement possible on non-singleton spun cells, e.g.
`multiBandBlindnessAndRescueWitness`, and exact equality on singleton cells per
`hybridPointExact`): for any key `x` inside box `B`, ball `A`, and per-plane disk radii `r`,
`lower q B A ≤ -hyb64 (-q) B A r ≤ ⟨q, x⟩ ≤ hyb64 q B A r ≤ upper q B A`. -/
theorem hybrid64 {m : ℕ} (q x : AdaptiveRetrieval.Vec (m + m)) (B : Box (m + m))
    (A : Ball (m + m)) (r : Fin m → ℝ) (hl : ∀ i, B.lo i ≤ x i) (hh : ∀ i, x i ≤ B.hi i)
    (hb : ‖x - A.c‖ ≤ A.r) (hr : ∀ j, 0 ≤ r j)
    (hs : ∀ j, x (Fin.castAdd m j) ^ 2 + x (Fin.natAdd m j) ^ 2 ≤ r j ^ 2) :
    AdaptiveRetrieval.lower q B A ≤ -hyb64 (-q) B A r ∧ -hyb64 (-q) B A r ≤ inner ℝ q x ∧
    inner ℝ q x ≤ hyb64 q B A r ∧ hyb64 q B A r ≤ AdaptiveRetrieval.upper q B A := by
  have h (p : AdaptiveRetrieval.Vec (m + m)) :
      inner ℝ p x ≤ hyb64 p B A r ∧ hyb64 p B A r ≤ AdaptiveRetrieval.upper p B A := by
    have t (j : Fin m) :=
      pairBound_sound (p (Fin.castAdd m j)) (p (Fin.natAdd m j)) _ _ _ _ _ _ _
        (hl _) (hh _) (hl _) (hh _) (hr j) (hs j)
    refine ⟨le_min ?_ (ballPoint p x hb), min_le_min ?_ le_rfl⟩
    · rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, Fin.sum_univ_add, ← sum_add_distrib]
      refine sum_le_sum fun j _ => ?_
      simpa only [star_trivial, mul_comm, pairU64] using (t j).1
    · rw [boxU, Fin.sum_univ_add, ← sum_add_distrib]
      exact sum_le_sum fun j _ => (t j).2
  exact ⟨neg_le_neg (h (-q)).2, by simpa using neg_le_neg (h (-q)).1, h q⟩

/-- Leaf/constant-cell exactness of `hyb64`: on a singleton box, zero-radius ball, and exact
per-plane radii, both `-hyb64 (-q)` and `hyb64 q` equal `⟨q, x⟩`. -/
theorem hybridPointExact {m : ℕ} (q x : AdaptiveRetrieval.Vec (m + m)) :
    let B : Box (m + m) := ⟨fun a => x a, fun a => x a⟩
    let A : Ball (m + m) := ⟨x, 0⟩
    let r : Fin m → ℝ := fun j => √(x (Fin.castAdd m j) ^ 2 + x (Fin.natAdd m j) ^ 2)
    (-hyb64 (-q) B A r) = inner ℝ q x ∧ hyb64 q B A r = inner ℝ q x := by
  intro B A r
  have h := hybrid64 q x B A r (fun _ => le_rfl) (fun _ => le_rfl)
    (by simp [A]) (fun j => Real.sqrt_nonneg _)
    (fun j => by
      have hnn : 0 ≤ x (Fin.castAdd m j) ^ 2 + x (Fin.natAdd m j) ^ 2 := by positivity
      simp only [r, Real.sq_sqrt hnn, le_refl])
  have hp := pointExact q x
  exact ⟨le_antisymm h.2.1 (hp.1.symm.le.trans h.1), le_antisymm (h.2.2.2.trans hp.2.le) h.2.2.1⟩

/-- Zero-extra-VRAM slow-band `rotate_half` AABB upper bound restricted to an unspun plane mask
`slow : Finset (Fin m)` (reusing existing `k_min/k_max` metadata in the same `K1` loop). -/
def slowBoxU64 {m : ℕ} (slow : Finset (Fin m)) (q : AdaptiveRetrieval.Vec (m + m))
    (B : Box (m + m)) : ℝ :=
  ∑ j ∈ slow,
    (max (q (Fin.castAdd m j) * B.lo (Fin.castAdd m j))
         (q (Fin.castAdd m j) * B.hi (Fin.castAdd m j)) +
     max (q (Fin.natAdd m j) * B.lo (Fin.natAdd m j))
         (q (Fin.natAdd m j) * B.hi (Fin.natAdd m j)))

/-- **Multi-band RoPE blindness & zero-VRAM slow-band rescue witness (`D = 6`, `m = 3` `rotate_half`
planes: plane `0` = unspun slow semantic band, planes `1, 2` = spun high-frequency bands).**
For any aligned semantic needle strength `R_t > 0` and any spun distractor amplitude `R_H > 0`
with `R_t < 2 * √2 * R_H`:
1. Every distractor key has exact score `0 < R_t` (zero semantic match).
2. Under BOTH full post-RoPE `boxU` (`= 4 * R_H`) AND tight `hyb64` (`= 2 * √2 * R_H`), the
   zero-score spun distractor strictly beats the aligned needle (`hyb64 tgt < hyb64 dec ≤ boxU dec`),
   witnessing the spun-band upper-bound obstruction even for `hyb64`.
3. Under the zero-extra-VRAM slow-band envelope `slowBoxU64 {0}`, the needle strictly beats the
   distractor (`0 < R_t`) completely independent of `R_H`. -/
theorem multiBandBlindnessAndRescueWitness {R_t R_H : ℝ}
    (ht : 0 < R_t) (hH : 0 < R_H) (hgt : R_t < 2 * √2 * R_H) :
    let q : AdaptiveRetrieval.Vec (3 + 3) := WithLp.toLp 2 ![1, 1, 1, 0, 1, 1]
    let kDec : ℕ → AdaptiveRetrieval.Vec (3 + 3) := fun s =>
      match s % 4 with
      | 0 => R_H • WithLp.toLp 2 ![0, 1, -1, 0, 0, 0]
      | 1 => R_H • WithLp.toLp 2 ![0, 0, 0, 0, 1, -1]
      | 2 => R_H • WithLp.toLp 2 ![0, -1, 1, 0, 0, 0]
      | _ => R_H • WithLp.toLp 2 ![0, 0, 0, 0, -1, 1]
    let kTgt : AdaptiveRetrieval.Vec (3 + 3) := WithLp.toLp 2 ![R_t, 0, 0, 0, 0, 0]
    let decCell : Cell := {0, 1, 2, 3}
    have hdec : decCell.Nonempty := ⟨0, by decide⟩
    let decBox := boxOn kDec decCell hdec
    let decBall : Ball (3 + 3) := ⟨0, R_H * √2⟩
    let decR : Fin 3 → ℝ := ![0, R_H, R_H]
    let tgtBox : Box (3 + 3) := ⟨fun a => kTgt a, fun a => kTgt a⟩
    let tgtBall : Ball (3 + 3) := ⟨kTgt, 0⟩
    let tgtR : Fin 3 → ℝ := ![R_t, 0, 0]
    let slow : Finset (Fin 3) := {0}
    (∀ i ∈ decCell, inner ℝ q (kDec i) = 0) ∧
    (∀ i ∈ decCell, ‖kDec i - decBall.c‖ ≤ decBall.r) ∧
    (∀ i ∈ decCell, ∀ j : Fin 3,
      kDec i (Fin.castAdd 3 j) ^ 2 + kDec i (Fin.natAdd 3 j) ^ 2 ≤ decR j ^ 2) ∧
    inner ℝ q kTgt = R_t ∧
    hyb64 q tgtBox tgtBall tgtR = R_t ∧
    hyb64 q decBox decBall decR = 2 * √2 * R_H ∧
    boxU q decBox = 4 * R_H ∧
    hyb64 q tgtBox tgtBall tgtR < hyb64 q decBox decBall decR ∧
    hyb64 q decBox decBall decR < boxU q decBox ∧
    slowBoxU64 slow q decBox = 0 ∧
    slowBoxU64 slow q tgtBox = R_t ∧
    slowBoxU64 slow q decBox < slowBoxU64 slow q tgtBox := by
  intro q kDec kTgt decCell hdec decBox decBall decR tgtBox tgtBall tgtR slow
  have hinner : ∀ i ∈ decCell, inner ℝ q (kDec i) = 0 := by
    intro i hi
    simp only [decCell, mem_insert, mem_singleton] at hi
    rcases hi with rfl | rfl | rfl | rfl <;>
      (rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct];
       simp [q, kDec, Fin.sum_univ_six])
  have hball_mem : ∀ i ∈ decCell, ‖kDec i - decBall.c‖ ≤ decBall.r := by
    intro i hi
    simp only [decCell, mem_insert, mem_singleton] at hi
    rcases hi with rfl | rfl | rfl | rfl <;>
      (simp only [decBall, sub_zero, kDec, norm_smul, Real.norm_of_nonneg hH.le,
        EuclideanSpace.norm_eq, Fin.sum_univ_six]; norm_num)
  have hdecR_mem : ∀ i ∈ decCell, ∀ j : Fin 3,
      kDec i (Fin.castAdd 3 j) ^ 2 + kDec i (Fin.natAdd 3 j) ^ 2 ≤ decR j ^ 2 := by
    intro i hi j
    simp only [decCell, mem_insert, mem_singleton] at hi
    rcases hi with rfl | rfl | rfl | rfl <;> fin_cases j <;>
      simp [kDec, decR]
  have hqt : inner ℝ q kTgt = R_t := by
    rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct]
    simp [q, kTgt, Fin.sum_univ_six]
  have htgtH : hyb64 q tgtBox tgtBall tgtR = R_t := by
    have hpe := (hybridPointExact q kTgt).2
    have hreq : (fun j : Fin 3 => √(kTgt (Fin.castAdd 3 j) ^ 2 + kTgt (Fin.natAdd 3 j) ^ 2)) = tgtR := by
      ext j; fin_cases j <;> simp [kTgt, tgtR, Real.sqrt_sq ht.le]
    simpa only [tgtBox, tgtBall, hreq, hqt] using hpe
  have hlo_eq (a : Fin 6) :
      decBox.lo a = min (kDec 0 a) (min (kDec 1 a) (min (kDec 2 a) (kDec 3 a))) := by
    simp only [decBox, boxOn, decCell,
      inf'_insert (show ({1, 2, 3} : Cell).Nonempty by decide),
      inf'_insert (show ({2, 3} : Cell).Nonempty by decide),
      inf'_insert (singleton_nonempty 3), inf'_singleton]
  have hhi_eq (a : Fin 6) :
      decBox.hi a = max (kDec 0 a) (max (kDec 1 a) (max (kDec 2 a) (kDec 3 a))) := by
    simp only [decBox, boxOn, decCell,
      sup'_insert (show ({1, 2, 3} : Cell).Nonempty by decide),
      sup'_insert (show ({2, 3} : Cell).Nonempty by decide),
      sup'_insert (singleton_nonempty 3), sup'_singleton]
  have hlo (a : Fin 6) : decBox.lo a = if a.val = 0 ∨ a.val = 3 then 0 else -R_H := by
    rw [hlo_eq]
    fin_cases a <;> simp [kDec, hH.le]
  have hhi (a : Fin 6) : decBox.hi a = if a.val = 0 ∨ a.val = 3 then 0 else R_H := by
    rw [hhi_eq]
    fin_cases a <;> simp [kDec, hH.le]
  have hq0 : q (0 : Fin 6) = 1 := rfl
  have hq1 : q (1 : Fin 6) = 1 := rfl
  have hq2 : q (2 : Fin 6) = 1 := rfl
  have hq3 : q (3 : Fin 6) = 0 := rfl
  have hq4 : q (4 : Fin 6) = 1 := rfl
  have hq5 : q (5 : Fin 6) = 1 := rfl
  have hdecBoxU : boxU q decBox = 4 * R_H := by
    rw [boxU, Fin.sum_univ_add, Fin.sum_univ_three, Fin.sum_univ_three]
    have hneg : -R_H ≤ R_H := by linarith
    simp only [hlo, hhi]
    change (max (q (0 : Fin 6) * 0) (q (0 : Fin 6) * 0) +
        max (q (1 : Fin 6) * -R_H) (q (1 : Fin 6) * R_H) +
        max (q (2 : Fin 6) * -R_H) (q (2 : Fin 6) * R_H)) +
      (max (q (3 : Fin 6) * 0) (q (3 : Fin 6) * 0) +
        max (q (4 : Fin 6) * -R_H) (q (4 : Fin 6) * R_H) +
        max (q (5 : Fin 6) * -R_H) (q (5 : Fin 6) * R_H)) = 4 * R_H
    norm_num [hq0, hq1, hq2, hq3, hq4, hq5, max_eq_right hneg]
    ring
  have hpairSum : (∑ j : Fin 3, pairU64 q decBox decR j) = 2 * √2 * R_H := by
    rw [Fin.sum_univ_three]
    have hp0 : pairU64 q decBox decR 0 = 0 := by
      simp [pairU64, q, decR, hlo, hhi]
    have hsq2 : √2 ≤ 2 := by
      rw [Real.sqrt_le_left (by norm_num)]
      norm_num
    have hneg : -R_H ≤ R_H := by linarith
    have hc1 : q (Fin.castAdd 3 1) = 1 := rfl
    have hn1 : q (Fin.natAdd 3 1) = 1 := rfl
    have hc2 : q (Fin.castAdd 3 2) = 1 := rfl
    have hn2 : q (Fin.natAdd 3 2) = 1 := rfl
    have hp1 : pairU64 q decBox decR 1 = R_H * √2 := by
      simp only [pairU64, hc1, hn1, hlo, hhi, decR]
      norm_num [max_eq_right hneg]
      nlinarith
    have hp2 : pairU64 q decBox decR 2 = R_H * √2 := by
      simp only [pairU64, hc2, hn2, hlo, hhi, decR]
      norm_num [max_eq_right hneg]
      nlinarith
    rw [hp0, hp1, hp2]
    ring
  have hqn : ‖q‖ = √5 := by
    rw [EuclideanSpace.norm_eq, Fin.sum_univ_add, Fin.sum_univ_three, Fin.sum_univ_three]
    have hc0 : q (Fin.castAdd 3 0) = 1 := rfl
    have hc1 : q (Fin.castAdd 3 1) = 1 := rfl
    have hc2 : q (Fin.castAdd 3 2) = 1 := rfl
    have hn0 : q (Fin.natAdd 3 0) = 0 := rfl
    have hn1 : q (Fin.natAdd 3 1) = 1 := rfl
    have hn2 : q (Fin.natAdd 3 2) = 1 := rfl
    norm_num [hc0, hc1, hc2, hn0, hn1, hn2]
  have hdecBallU : ballU q decBall = √5 * (R_H * √2) := by
    simp only [ballU, decBall, inner_zero_right, zero_add, hqn]
  have hdecH : hyb64 q decBox decBall decR = 2 * √2 * R_H := by
    rw [hyb64, hpairSum, hdecBallU, min_eq_left]
    have h25 : (2 : ℝ) ≤ √5 := by
      rw [Real.le_sqrt (by norm_num) (by norm_num)]
      norm_num
    nlinarith [Real.sqrt_nonneg 2]
  have hlt_hb : 2 * √2 * R_H < 4 * R_H := by
    have hsq : √2 < 2 := by
      rw [Real.sqrt_lt' (by norm_num)]
      norm_num
    nlinarith
  have hslowDec : slowBoxU64 slow q decBox = 0 := by
    simp [slowBoxU64, slow, q, hlo, hhi]
  have hslowTgt : slowBoxU64 slow q tgtBox = R_t := by
    simp [slowBoxU64, slow, q, tgtBox, kTgt]
  exact ⟨hinner, hball_mem, hdecR_mem, hqt, htgtH, hdecH, hdecBoxU,
    by rw [htgtH, hdecH]; exact hgt,
    by rw [hdecH, hdecBoxU]; exact hlt_hb,
    hslowDec, hslowTgt, by rw [hslowDec, hslowTgt]; exact ht⟩

/-! ## §2. Model-Agnostic Arbitrary-Spectrum Slow-Band Protected Selection (`K1` & Phase 2B `Launch A`) -/

/-- Model-agnostic unspun slow-band plane set for ANY per-plane frequency spectrum `ω : Fin m → ℝ`
(arbitrary `rope_theta`, YaRN/NTK/Llama-3 non-geometric `inv_freq`, partial RoPE `ω j = 0`, or
NoPE `ω ≡ 0`) at any cell span `span : ℝ` and phase threshold `θCut : ℝ` (canonical `π / 2`):
`slowPlanes ω span θCut = {j : Fin m | |ω j| * span < θCut}`. -/
def slowPlanes {m : ℕ} (ω : Fin m → ℝ) (span θCut : ℝ) : Finset (Fin m) :=
  univ.filter fun j => |ω j| * span < θCut

/-- Model-agnostic protected slow-band slot count over ANY unspun plane set `S ⊆ Fin m`:
activates `1` protected slot strictly when BOTH unspun (`S.Nonempty`) AND spun (`S ≠ univ`)
planes coexist at a competitive stage (`2 ≤ k`, `ok = true`), cleanly returning `0` on pure NoPE
(`S = univ`, zero spun planes) OR fully-spun extreme horizons (`S = ∅`, never admitting spun planes). -/
def lowSlotsMask {m : ℕ} (S : Finset (Fin m)) (k : ℕ) (ok : Bool) : ℕ :=
  if S.Nonempty ∧ S ≠ univ ∧ 2 ≤ k ∧ ok = true then 1 else 0

/-- Monotone shrinking of the unspun slow-band plane set as cell span increases (`0 ≤ s₁ ≤ s₂`). -/
theorem slowPlanesAntitone {m : ℕ} (ω : Fin m → ℝ) {s₁ s₂ : ℝ} (hs : s₁ ≤ s₂) (θCut : ℝ) :
    slowPlanes ω s₂ θCut ⊆ slowPlanes ω s₁ θCut := by
  intro j hj
  simp only [slowPlanes, mem_filter, mem_univ, true_and] at hj ⊢
  exact lt_of_le_of_lt (mul_le_mul_of_nonneg_left hs (abs_nonneg _)) hj

/-- Partial-RoPE and NoPE invariance: any non-rotary plane (`ω j = 0`, e.g. Qwen4
`partial_rotary_factor = 0.25` or DeepSeek MLA) stays in `slowPlanes ω span θCut` at ALL horizons
`span : ℝ` (`0 → 1M → ∞`) for any `θCut > 0`; for pure NoPE (`∀ j, ω j = 0`), `slowPlanes = univ`
and `lowSlotsMask` cleanly returns `0` (zero spun planes). -/
theorem slowPlanesPartialRoPE {m : ℕ} (ω : Fin m → ℝ) (span : ℝ) {θCut : ℝ} (hθ : 0 < θCut) :
    (∀ j : Fin m, ω j = 0 → j ∈ slowPlanes ω span θCut) ∧
    ((∀ j : Fin m, ω j = 0) →
      slowPlanes ω span θCut = univ ∧ ∀ k : ℕ, lowSlotsMask (slowPlanes ω span θCut) k true = 0) := by
  refine ⟨fun j hj => ?_, fun hall => ?_⟩
  · simp only [slowPlanes, mem_filter, mem_univ, true_and, hj, abs_zero, zero_mul]
    exact hθ
  · have hu : slowPlanes ω span θCut = univ := by
      ext j
      simp only [slowPlanes, mem_filter, mem_univ, true_and, iff_true, hall j, abs_zero, zero_mul]
      exact hθ
    exact ⟨hu, fun k => by rw [hu]; exact ite_eq_right fun h => h.2.1 rfl⟩

/-- Exact zero-budget-expansion slot partitioning for the model-agnostic mask policy `lowSlotsMask`:
whenever BOTH unspun (`S.Nonempty`) and spun (`S ≠ univ`) planes coexist at `2 ≤ k`,
`lowSlotsMask S k true = 1 ≤ k - (k + 1) / 2` and total selection `k_retr + k_low + k_sm = k` is
unchanged, while `S = ∅` (all spun) and `S = univ` (none spun) cleanly return `0`. -/
theorem lowSlotsMaskBudgetPartition {m : ℕ} (S : Finset (Fin m)) (k : ℕ)
    (hne : S.Nonempty) (hnu : S ≠ univ) (hk : 2 ≤ k) :
    let k_retr := (k + 1) / 2
    let k_low := lowSlotsMask S k true
    let k_sm := k - k_retr - k_low
    k_low = 1 ∧ k_low ≤ k - k_retr ∧ k_retr + k_low + k_sm = k ∧
    lowSlotsMask (∅ : Finset (Fin m)) k true = 0 ∧
    lowSlotsMask (univ : Finset (Fin m)) k true = 0 := by
  intro k_retr k_low k_sm
  have h1 : k_low = 1 := ite_eq_left ⟨hne, hnu, hk, rfl⟩
  have h0e : lowSlotsMask (∅ : Finset (Fin m)) k true = 0 :=
    ite_eq_right fun h => Finset.not_nonempty_empty h.1
  have h0u : lowSlotsMask (univ : Finset (Fin m)) k true = 0 :=
    ite_eq_right fun h => h.2.1 rfl
  exact ⟨h1, by omega, by omega, h0e, h0u⟩

/-- Monotonicity of strict-better rank count under frontier subsetting: removing already-selected
slots `R` can only decrease (never increase) a cell's rank under any priority `P`. -/
theorem rankSubset64 {F G : Cells} (h : F ⊆ G) (P : Cell → ℝ) (idn : Cell → ℕ) (u : Cell) :
    rank0 F P idn u ≤ rank0 G P idn u := by
  classical
  unfold rank0 countIf
  exact card_le_card (filter_subset_filter _ h)

/-- Single-stage protected-slot survival theorem: if `R` is the set already selected by primary
slots and `s` runs top-`s.cap` selection on the remaining frontier `F \ R` under slow-band
priority `P`, then ANY cell `u ∈ F` whose full-frontier slow-band rank satisfies
`rank0 F P idn u < s.cap` is guaranteed to survive in `R ∪ s.selected`.
(Survival holds as stated; enforcing the actual selected cardinality `s.selected.card ≤ s.cap`
additionally uses the inherited tie-breaker injectivity condition `Set.InjOn idn s.frontier`.) -/
theorem protected64 {P : Cell → ℝ} {idn : Cell → ℕ} {s : AdaptiveRetrieval.Stage}
    {F R : Cells} (hs : s.frontier = F \ R) (ht : Top P idn s) {u : Cell} (hu : u ∈ F)
    (hr : rank0 F P idn u < s.cap) : u ∈ R ∪ s.selected := by
  by_cases h : u ∈ R
  · exact mem_union_left _ h
  refine mem_union_right _ ((ht u).mpr ⟨by rw [hs]; exact mem_sdiff.mpr ⟨hu, h⟩, ?_⟩)
  exact lt_of_le_of_lt (rankSubset64 (by rw [hs]; exact sdiff_subset) P idn u) hr

/-- Protected slow-band slot count at any tree level `lvl ≥ 0` (including leaf level `lvl = 0`
through `1M` `lvl = 16`) with spun-band cutoff `jCut`, total plane count `halfD = D / 2`, total
stage budget `k`, and slow-band enabled flag `ok`: reserves `1` protected slot strictly when
`0 < jCut < halfD` and `2 ≤ k`, and cleanly returns `0` whenever `jCut = 0` or `jCut ≥ halfD`
so spun planes are never pulled into the slow band at `512K–1M+`. -/
def lowSlots64 (jCut halfD k : ℕ) (ok : Bool) : ℕ :=
  if 0 < jCut ∧ jCut < halfD ∧ 2 ≤ k ∧ ok = true then 1 else 0

/-- Exact zero-budget-expansion slot partitioning for `K1` and Phase 2B `Launch A` uniformly
across all spun levels `lvl = 0..16` (`16 .. 1,048,576`):
whenever `0 < jCut < halfD` and `2 ≤ k`, reserving `k_low = lowSlots64 jCut halfD k true = 1`
out of `k - (k + 1) / 2` keeps total stage selection `k_retr + k_low + k_sm = k` unchanged
(preserving Module `#63`'s `1M` capacity `k1Capacity1MExact` and `O(log T)` work), while
`jCut ≥ halfD` fails closed to `0` slots rather than admitting spun planes. -/
theorem lowSlotsBudgetPartition (jCut halfD k : ℕ) (hj : 0 < jCut) (hlt : jCut < halfD) (hk : 2 ≤ k) :
    let k_retr := (k + 1) / 2
    let k_low := lowSlots64 jCut halfD k true
    let k_sm := k - k_retr - k_low
    k_low = 1 ∧ k_low ≤ k - k_retr ∧ k_retr + k_low + k_sm = k ∧
    lowSlots64 halfD halfD k true = 0 := by
  intro k_retr k_low k_sm
  have h1 : k_low = 1 := ite_eq_left ⟨hj, hlt, hk, rfl⟩
  have h0 : lowSlots64 halfD halfD k true = 0 := ite_eq_right fun h => lt_irrefl halfD h.2.1
  refine ⟨h1, by omega, by omega, h0⟩

/-- Exact equivalence between arbitrary-spectrum mask policy `lowSlotsMask` and suffix cutoff
policy `lowSlots64` for ANY nonnegative nonincreasing spectrum `ω : Fin m → ℝ` satisfying the
prefix/suffix threshold separation (`hsp`, `hun`) at cutoff `jCut ≤ m` (subsuming every
geometric `rope_theta > 1` model). -/
theorem slowPlanesMonotoneCutoff {m jCut : ℕ} (ω : Fin m → ℝ) (span θCut : ℝ)
    (hnn : ∀ j : Fin m, 0 ≤ ω j)
    (hsp : ∀ j : Fin m, j.val < jCut → θCut ≤ ω j * span)
    (hun : ∀ j : Fin m, jCut ≤ j.val → ω j * span < θCut) :
    slowPlanes ω span θCut = (univ.filter fun j : Fin m => jCut ≤ j.val) ∧
    ∀ k : ℕ, ∀ ok : Bool, lowSlotsMask (slowPlanes ω span θCut) k ok = lowSlots64 jCut m k ok := by
  have hset : slowPlanes ω span θCut = (univ.filter fun j : Fin m => jCut ≤ j.val) := by
    ext j
    simp only [slowPlanes, mem_filter, mem_univ, true_and, abs_of_nonneg (hnn j)]
    constructor
    · intro hlt
      by_contra hnot
      exact not_le.mpr hlt (hsp j (Nat.lt_of_not_ge hnot))
    · exact hun j
  refine ⟨hset, fun k ok => ?_⟩
  rw [hset]
  unfold lowSlotsMask lowSlots64
  have hiff :
      ((univ.filter fun j : Fin m => jCut ≤ j.val).Nonempty ∧
       (univ.filter fun j : Fin m => jCut ≤ j.val) ≠ univ) ↔ (0 < jCut ∧ jCut < m) := by
    constructor
    · rintro ⟨⟨j, hj⟩, hnu⟩
      have hjm : jCut < m := lt_of_le_of_lt (mem_filter.mp hj).2 j.isLt
      have hpos : 0 < jCut := by
        by_contra h0
        have hzero : jCut = 0 := by omega
        apply hnu
        ext x
        simp [hzero]
      exact ⟨hpos, hjm⟩
    · rintro ⟨hpos, hlt⟩
      refine ⟨⟨⟨jCut, hlt⟩, mem_filter.mpr ⟨mem_univ _, le_rfl⟩⟩, fun heq => ?_⟩
      have hmem : (⟨0, lt_trans hpos hlt⟩ : Fin m) ∈ univ.filter (fun j : Fin m => jCut ≤ j.val) := by
        rw [heq]; exact mem_univ _
      have hle : jCut ≤ 0 := (mem_filter.mp hmem).2
      omega
  by_cases h : (0 < jCut ∧ jCut < m) ∧ (2 ≤ k ∧ ok = true)
  · rw [ite_eq_left (show _ ∧ _ ∧ 2 ≤ k ∧ ok = true from ⟨(hiff.mpr h.1).1, (hiff.mpr h.1).2, h.2⟩),
      ite_eq_left ⟨h.1.1, h.1.2, h.2⟩]
  · rw [ite_eq_right (fun hc => h ⟨hiff.mp ⟨hc.1, hc.2.1⟩, hc.2.2⟩),
      ite_eq_right (fun hc => h ⟨⟨hc.1, hc.2.1⟩, hc.2.2⟩)]

private theorem rpow_million_pow32 (j : ℕ) :
    ((1000000 : ℝ) ^ ((j : ℝ) / 64)) ^ (32 : ℕ) = (10 : ℝ) ^ (3 * j) := by
  have h10 : (0 : ℝ) ≤ 10 := by norm_num
  have hmil : (1000000 : ℝ) = (10 : ℝ) ^ (6 : ℕ) := by norm_num
  rw [hmil, ← Real.rpow_natCast, ← Real.rpow_natCast, ← Real.rpow_mul h10, ← Real.rpow_mul h10]
  have hexp : ((6 : ℕ) : ℝ) * ((j : ℝ) / 64) * ((32 : ℕ) : ℝ) = ((3 * j : ℕ) : ℝ) := by
    push_cast; ring
  rw [hexp, Real.rpow_natCast]

/-- **Exact `Qwen2.5` leaf-level (`lvl = 0`, nominal `page_size = 16` span bound) RoPE spin cutoff
certificate:** for `rope_theta = 1,000,000` and `D = 128` (`halfD = 64` `rotate_half` planes,
`ω_j = (10^6)^(-j / 64)`), using the nominal span bound `16` (which upper-bounds the discrete
endpoint separation `15` of sixteen consecutive token positions), plane `0` sweeps more than
`2.5` full turns (`5 * π < 16`), plane `j = 10` is strictly spun (`π / 2 < 16 * ω_10`), plane
`j = 11` is strictly unspun (`16 * ω_11 < π / 2`), certifying exact nominal-span cutoff
`j_cut(0) = 11 < 64` and activating `lowSlots64 11 64 k true = 1` uniformly at `lvl = 0` for
every `k ≥ 2`. -/
theorem leafSpinCutoffWitness :
    5 * Real.pi < (16 : ℝ) ∧
    Real.pi / 2 < 16 * (1000000 : ℝ) ^ (-((10 : ℝ) / 64)) ∧
    16 * (1000000 : ℝ) ^ (-((11 : ℝ) / 64)) < Real.pi / 2 ∧
    ∀ k : ℕ, 2 ≤ k → lowSlots64 11 64 k true = 1 := by
  have hpi_lo : (3.1415 : ℝ) < Real.pi := Real.pi_gt_d4
  have hpi_hi : Real.pi < (3.1416 : ℝ) := Real.pi_lt_d4
  have hpi_pos : (0 : ℝ) < Real.pi := by linarith
  have h10_pos : (0 : ℝ) < (1000000 : ℝ) := by norm_num
  have hturn : 5 * Real.pi < (16 : ℝ) := by linarith
  have hspun10 : Real.pi / 2 < 16 * (1000000 : ℝ) ^ (-((10 : ℝ) / 64)) := by
    have hpow : (1000000 : ℝ) ^ ((10 : ℝ) / 64) < 10 := by
      have hlt : ((1000000 : ℝ) ^ ((10 : ℝ) / 64)) ^ (32 : ℕ) < (10 : ℝ) ^ (32 : ℕ) := by
        rw [show (10 : ℝ) = ((10 : ℕ) : ℝ) by norm_num, rpow_million_pow32]
        norm_num
      exact lt_of_pow_lt_pow_left₀ 32 (by norm_num) hlt
    have hdiv : (10 : ℝ) < 32 / Real.pi := by
      rw [lt_div_iff₀ hpi_pos]; linarith
    have hlt_inv : (1000000 : ℝ) ^ ((10 : ℝ) / 64) < 32 / Real.pi := hpow.trans hdiv
    rw [Real.rpow_neg h10_pos.le, ← div_eq_mul_inv,
      lt_div_iff₀ (Real.rpow_pos_of_pos h10_pos _)]
    rw [lt_div_iff₀ hpi_pos] at hlt_inv
    linarith
  have hunspun11 : 16 * (1000000 : ℝ) ^ (-((11 : ℝ) / 64)) < Real.pi / 2 := by
    have hdiv : 32 / Real.pi < (51 / 5 : ℝ) := by
      rw [div_lt_iff₀ hpi_pos]; linarith
    have hpow : (51 / 5 : ℝ) < (1000000 : ℝ) ^ ((11 : ℝ) / 64) := by
      have hlt : (51 / 5 : ℝ) ^ (32 : ℕ) < ((1000000 : ℝ) ^ ((11 : ℝ) / 64)) ^ (32 : ℕ) := by
        rw [show (11 : ℝ) = ((11 : ℕ) : ℝ) by norm_num, rpow_million_pow32]
        norm_num
      exact lt_of_pow_lt_pow_left₀ 32 (Real.rpow_nonneg h10_pos.le _) hlt
    have hlt_inv : 32 / Real.pi < (1000000 : ℝ) ^ ((11 : ℝ) / 64) := hdiv.trans hpow
    rw [Real.rpow_neg h10_pos.le, ← div_eq_mul_inv,
      div_lt_iff₀ (Real.rpow_pos_of_pos h10_pos _)]
    rw [div_lt_iff₀ hpi_pos] at hlt_inv
    linarith
  exact ⟨hturn, hspun10, hunspun11, fun k hk => ite_eq_left ⟨by omega, by omega, hk, rfl⟩⟩

/-- **Exact `512K` (`lvl = 15`, `524,288` tokens) and `1M` (`lvl = 16`, `1,048,576` tokens)
unspun cutoff certificate (Rule 7 uniform `0 → 1M` guarantee):**
for `Qwen2.5` (`rope_theta = 1,000,000`, `D = 128`, `halfD = 64`), WITHOUT clamping `j_cut`
into spun planes:
- at `512K` (`lvl = 15`), exact `j_cut(15) = 59 < 64` leaves `5` strictly unspun planes (`59..63`);
- at binary `1M = 2^20 = 1,048,576` (`lvl = 16`), exact `j_cut(16) = 63 < 64` keeps plane `63`
  strictly unspun (`1,048,576 * ω_63 < π / 2`), activating `lowSlots64 63 64 k true = 1` across
  the full `0 → 1M` regime while `lowSlots64 64 64 k true = 0` fails closed if all planes spin. -/
theorem oneMillionUnspunCutoffWitness :
    Real.pi / 2 < 524288 * (1000000 : ℝ) ^ (-((58 : ℝ) / 64)) ∧
    524288 * (1000000 : ℝ) ^ (-((59 : ℝ) / 64)) < Real.pi / 2 ∧
    Real.pi / 2 < 1048576 * (1000000 : ℝ) ^ (-((62 : ℝ) / 64)) ∧
    1048576 * (1000000 : ℝ) ^ (-((63 : ℝ) / 64)) < Real.pi / 2 ∧
    (∀ k : ℕ, 2 ≤ k → lowSlots64 59 64 k true = 1 ∧ lowSlots64 63 64 k true = 1 ∧
      lowSlots64 64 64 k true = 0) := by
  have hpi_lo : (3.1415 : ℝ) < Real.pi := Real.pi_gt_d4
  have hpi_hi : Real.pi < (3.1416 : ℝ) := Real.pi_lt_d4
  have hpi_pos : (0 : ℝ) < Real.pi := by linarith
  have h10_pos : (0 : ℝ) < (1000000 : ℝ) := by norm_num
  have h58 : Real.pi / 2 < 524288 * (1000000 : ℝ) ^ (-((58 : ℝ) / 64)) := by
    have hpow : (1000000 : ℝ) ^ ((58 : ℝ) / 64) < 333000 := by
      have hlt : ((1000000 : ℝ) ^ ((58 : ℝ) / 64)) ^ (32 : ℕ) < (333000 : ℝ) ^ (32 : ℕ) := by
        rw [show (58 : ℝ) = ((58 : ℕ) : ℝ) by norm_num, rpow_million_pow32]; norm_num
      exact lt_of_pow_lt_pow_left₀ 32 (by norm_num) hlt
    have hdiv : (333000 : ℝ) < 1048576 / Real.pi := by rw [lt_div_iff₀ hpi_pos]; linarith
    have hlt_inv : (1000000 : ℝ) ^ ((58 : ℝ) / 64) < 1048576 / Real.pi := hpow.trans hdiv
    rw [Real.rpow_neg h10_pos.le, ← div_eq_mul_inv, lt_div_iff₀ (Real.rpow_pos_of_pos h10_pos _)]
    rw [lt_div_iff₀ hpi_pos] at hlt_inv; linarith
  have h59 : 524288 * (1000000 : ℝ) ^ (-((59 : ℝ) / 64)) < Real.pi / 2 := by
    have hdiv : 1048576 / Real.pi < (334000 : ℝ) := by rw [div_lt_iff₀ hpi_pos]; linarith
    have hpow : (334000 : ℝ) < (1000000 : ℝ) ^ ((59 : ℝ) / 64) := by
      have hlt : (334000 : ℝ) ^ (32 : ℕ) < ((1000000 : ℝ) ^ ((59 : ℝ) / 64)) ^ (32 : ℕ) := by
        rw [show (59 : ℝ) = ((59 : ℕ) : ℝ) by norm_num, rpow_million_pow32]; norm_num
      exact lt_of_pow_lt_pow_left₀ 32 (Real.rpow_nonneg h10_pos.le _) hlt
    have hlt_inv : 1048576 / Real.pi < (1000000 : ℝ) ^ ((59 : ℝ) / 64) := hdiv.trans hpow
    rw [Real.rpow_neg h10_pos.le, ← div_eq_mul_inv, div_lt_iff₀ (Real.rpow_pos_of_pos h10_pos _)]
    rw [div_lt_iff₀ hpi_pos] at hlt_inv; linarith
  have h62 : Real.pi / 2 < 1048576 * (1000000 : ℝ) ^ (-((62 : ℝ) / 64)) := by
    have hpow : (1000000 : ℝ) ^ ((62 : ℝ) / 64) < 667000 := by
      have hlt : ((1000000 : ℝ) ^ ((62 : ℝ) / 64)) ^ (32 : ℕ) < (667000 : ℝ) ^ (32 : ℕ) := by
        rw [show (62 : ℝ) = ((62 : ℕ) : ℝ) by norm_num, rpow_million_pow32]; norm_num
      exact lt_of_pow_lt_pow_left₀ 32 (by norm_num) hlt
    have hdiv : (667000 : ℝ) < 2097152 / Real.pi := by rw [lt_div_iff₀ hpi_pos]; linarith
    have hlt_inv : (1000000 : ℝ) ^ ((62 : ℝ) / 64) < 2097152 / Real.pi := hpow.trans hdiv
    rw [Real.rpow_neg h10_pos.le, ← div_eq_mul_inv, lt_div_iff₀ (Real.rpow_pos_of_pos h10_pos _)]
    rw [lt_div_iff₀ hpi_pos] at hlt_inv; linarith
  have h63 : 1048576 * (1000000 : ℝ) ^ (-((63 : ℝ) / 64)) < Real.pi / 2 := by
    have hdiv : 2097152 / Real.pi < (668000 : ℝ) := by rw [div_lt_iff₀ hpi_pos]; linarith
    have hpow : (668000 : ℝ) < (1000000 : ℝ) ^ ((63 : ℝ) / 64) := by
      have hlt : (668000 : ℝ) ^ (32 : ℕ) < ((1000000 : ℝ) ^ ((63 : ℝ) / 64)) ^ (32 : ℕ) := by
        rw [show (63 : ℝ) = ((63 : ℕ) : ℝ) by norm_num, rpow_million_pow32]; norm_num
      exact lt_of_pow_lt_pow_left₀ 32 (Real.rpow_nonneg h10_pos.le _) hlt
    have hlt_inv : 2097152 / Real.pi < (1000000 : ℝ) ^ ((63 : ℝ) / 64) := hdiv.trans hpow
    rw [Real.rpow_neg h10_pos.le, ← div_eq_mul_inv, div_lt_iff₀ (Real.rpow_pos_of_pos h10_pos _)]
    rw [div_lt_iff₀ hpi_pos] at hlt_inv; linarith
  exact ⟨h58, h59, h62, h63, fun k hk =>
    ⟨ite_eq_left ⟨by omega, by omega, hk, rfl⟩,
     ite_eq_left ⟨by omega, by omega, hk, rfl⟩,
     ite_eq_right fun h => lt_irrefl 64 h.2.1⟩⟩

/-- **Multi-regime model-agnostic RoPE spectrum witnesses (`#2510` UniversalHub generality):**
verifies `slowPlanes` and `lowSlotsMask` concretely across FIVE distinct architectural regimes:
1. **`rope_theta = 10^4` (Llama-2 / Mistral / Gemma):** at `span = 16`, plane `0` spins and
   plane `63` stays unspun (`lowSlotsMask = 1`); at `span = 1,048,576 (1M)`, ALL `64` planes spin
   past `π / 2`, so `slowPlanes = ∅` and `lowSlotsMask = 0` (fail-closed, never admitting spun planes).
2. **`rope_theta = 5×10^5` (Llama-3):** at `512K (524,288)`, plane `0` spins and plane `63` stays
   strictly unspun (`lowSlotsMask = 1`).
3. **`rope_theta = 10^6` (Qwen2.5):** at `1M (1,048,576)`, plane `0` spins and plane `63` stays
   strictly unspun (`lowSlotsMask = 1`).
4. **`rope_theta = 10^7` (Qwen3 / Qwen4 / Yi):** at `1M (1,048,576)`, plane `0` spins while
   plane `55` (and hence all `9` slowest planes `55..63`) stay strictly unspun (`lowSlotsMask = 1`).
5. **Partial RoPE (`ω j = 0` on non-rotary planes, e.g. Qwen4 `0.25` / DeepSeek MLA) & Pure NoPE
   (`ω ≡ 0`):** non-rotary planes remain unspun for ALL `span > 0` (`lowSlotsMask = 1` whenever
   any rotary plane spins), while pure NoPE gives `slowPlanes = univ` and `lowSlotsMask = 0`. -/
theorem multiRegimeSpectrumWitnesses :
    let geom (θ : ℝ) : Fin 64 → ℝ := fun j => θ ^ (-((j.val : ℝ) / 64))
    let partialSpec : Fin 64 → ℝ := fun j => if j.val < 16 then (10000 : ℝ) ^ (-((j.val : ℝ) / 16)) else 0
    let nopeSpec : Fin 64 → ℝ := fun _ => 0
    (lowSlotsMask (slowPlanes (geom 10000) 16 (Real.pi / 2)) 4 true = 1 ∧
     slowPlanes (geom 10000) 1048576 (Real.pi / 2) = ∅ ∧
     lowSlotsMask (slowPlanes (geom 10000) 1048576 (Real.pi / 2)) 4 true = 0) ∧
    (lowSlotsMask (slowPlanes (geom 500000) 524288 (Real.pi / 2)) 4 true = 1) ∧
    (lowSlotsMask (slowPlanes (geom 1000000) 1048576 (Real.pi / 2)) 4 true = 1) ∧
    (lowSlotsMask (slowPlanes (geom 10000000) 1048576 (Real.pi / 2)) 4 true = 1) ∧
    (∀ span : ℝ, Real.pi / 2 ≤ span →
      lowSlotsMask (slowPlanes partialSpec span (Real.pi / 2)) 4 true = 1) ∧
    (∀ span : ℝ, slowPlanes nopeSpec span (Real.pi / 2) = univ ∧
      lowSlotsMask (slowPlanes nopeSpec span (Real.pi / 2)) 4 true = 0) := by
  intro geom partialSpec nopeSpec
  have hpi_lo : (3.1415 : ℝ) < Real.pi := Real.pi_gt_d4
  have hpi_hi : Real.pi < (3.1416 : ℝ) := Real.pi_lt_d4
  have hpi_pos : (0 : ℝ) < Real.pi := by linarith
  have hpi2_pos : (0 : ℝ) < Real.pi / 2 := by linarith
  have hgeom_nonneg (θ : ℝ) (hθ : 0 < θ) (j : Fin 64) : 0 ≤ geom θ j :=
    Real.rpow_nonneg hθ.le _
  have hgeom0 (θ : ℝ) : geom θ 0 = 1 := by simp [geom]
  have hnot_mem0 (θ span : ℝ) (hθ : 0 < θ) (hs : Real.pi / 2 ≤ span) :
      (0 : Fin 64) ∉ slowPlanes (geom θ) span (Real.pi / 2) := by
    simp only [slowPlanes, mem_filter, mem_univ, true_and, hgeom0, abs_one, one_mul]
    linarith
  have hnu_of0 (θ span : ℝ) (hθ : 0 < θ) (hs : Real.pi / 2 ≤ span) :
      slowPlanes (geom θ) span (Real.pi / 2) ≠ univ := fun hu =>
    hnot_mem0 θ span hθ hs (hu.symm ▸ mem_univ (0 : Fin 64))
  -- Regime 1a: theta = 1e4 at span = 16 -> j = 63 unspun
  have h1e4_16_u : (63 : Fin 64) ∈ slowPlanes (geom 10000) 16 (Real.pi / 2) := by
    have hθ : (0 : ℝ) < 10000 := by norm_num
    simp only [slowPlanes, mem_filter, mem_univ, true_and, abs_of_nonneg (hgeom_nonneg 10000 hθ _)]
    have hpow : (11 : ℝ) < (10000 : ℝ) ^ ((63 : ℝ) / 64) := by
      have hlt : (11 : ℝ) ^ (64 : ℕ) < ((10000 : ℝ) ^ ((63 : ℝ) / 64)) ^ (64 : ℕ) := by
        conv_rhs => rw [← Real.rpow_natCast, ← Real.rpow_mul hθ.le]
        have heq : ((63 : ℝ) / 64) * ((64 : ℕ) : ℝ) = ((63 : ℕ) : ℝ) := by norm_num
        rw [heq, Real.rpow_natCast]; norm_num
      exact lt_of_pow_lt_pow_left₀ 64 (Real.rpow_nonneg hθ.le _) hlt
    have hdiv : 32 / Real.pi < (11 : ℝ) := by rw [div_lt_iff₀ hpi_pos]; linarith
    have hlt_inv := hdiv.trans hpow
    change (10000 : ℝ) ^ (-((63 : ℝ) / 64)) * 16 < Real.pi / 2
    rw [Real.rpow_neg hθ.le, mul_comm, ← div_eq_mul_inv, div_lt_iff₀ (Real.rpow_pos_of_pos hθ _)]
    rw [div_lt_iff₀ hpi_pos] at hlt_inv; linarith
  -- Regime 1b: theta = 1e4 at span = 1M -> ALL planes spin (slowPlanes = ∅)
  have h1e4_1m_empty : slowPlanes (geom 10000) 1048576 (Real.pi / 2) = ∅ := by
    have hθ : (0 : ℝ) < 10000 := by norm_num
    rw [eq_empty_iff_forall_notMem]
    intro j hj
    simp only [slowPlanes, mem_filter, mem_univ, true_and, abs_of_nonneg (hgeom_nonneg 10000 hθ j)] at hj
    have hge : (10000 : ℝ) ^ (-(1 : ℝ)) ≤ geom 10000 j := by
      unfold geom
      apply Real.rpow_le_rpow_of_exponent_le (by norm_num : (1 : ℝ) ≤ 10000)
      have hjlt : (j.val : ℝ) ≤ 64 := by exact_mod_cast j.isLt.le
      linarith
    have hlow : Real.pi / 2 ≤ (10000 : ℝ) ^ (-(1 : ℝ)) * 1048576 := by
      rw [Real.rpow_neg hθ.le, Real.rpow_one]; linarith
    have hmul := mul_le_mul_of_nonneg_right hge (by norm_num : (0 : ℝ) ≤ 1048576)
    exact not_lt.mpr (hlow.trans hmul) hj
  -- Regime 2: theta = 5e5 at span = 512K -> j = 63 unspun
  have h5e5_u : (63 : Fin 64) ∈ slowPlanes (geom 500000) 524288 (Real.pi / 2) := by
    have hθ : (0 : ℝ) < 500000 := by norm_num
    simp only [slowPlanes, mem_filter, mem_univ, true_and, abs_of_nonneg (hgeom_nonneg 500000 hθ _)]
    have hpow : (340000 : ℝ) < (500000 : ℝ) ^ ((63 : ℝ) / 64) := by
      have hlt : (340000 : ℝ) ^ (64 : ℕ) < ((500000 : ℝ) ^ ((63 : ℝ) / 64)) ^ (64 : ℕ) := by
        conv_rhs => rw [← Real.rpow_natCast, ← Real.rpow_mul hθ.le]
        have heq : ((63 : ℝ) / 64) * ((64 : ℕ) : ℝ) = ((63 : ℕ) : ℝ) := by norm_num
        rw [heq, Real.rpow_natCast]; norm_num
      exact lt_of_pow_lt_pow_left₀ 64 (Real.rpow_nonneg hθ.le _) hlt
    have hdiv : 1048576 / Real.pi < (340000 : ℝ) := by rw [div_lt_iff₀ hpi_pos]; linarith
    have hlt_inv := hdiv.trans hpow
    change (500000 : ℝ) ^ (-((63 : ℝ) / 64)) * 524288 < Real.pi / 2
    rw [Real.rpow_neg hθ.le, mul_comm, ← div_eq_mul_inv, div_lt_iff₀ (Real.rpow_pos_of_pos hθ _)]
    rw [div_lt_iff₀ hpi_pos] at hlt_inv; linarith
  -- Regime 3: theta = 1e6 at span = 1M -> j = 63 unspun (via oneMillionUnspunCutoffWitness)
  have h1e6_u : (63 : Fin 64) ∈ slowPlanes (geom 1000000) 1048576 (Real.pi / 2) := by
    have hθ : (0 : ℝ) < 1000000 := by norm_num
    simp only [slowPlanes, mem_filter, mem_univ, true_and, abs_of_nonneg (hgeom_nonneg 1000000 hθ _)]
    have h63 := oneMillionUnspunCutoffWitness.2.2.2.1
    change (1000000 : ℝ) ^ (-((63 : ℝ) / 64)) * 1048576 < Real.pi / 2
    linarith
  -- Regime 4: theta = 1e7 at span = 1M -> j = 55 unspun
  have h1e7_u : (55 : Fin 64) ∈ slowPlanes (geom 10000000) 1048576 (Real.pi / 2) := by
    have hθ : (0 : ℝ) < 10000000 := by norm_num
    simp only [slowPlanes, mem_filter, mem_univ, true_and, abs_of_nonneg (hgeom_nonneg 10000000 hθ _)]
    have hpow : (670000 : ℝ) < (10000000 : ℝ) ^ ((55 : ℝ) / 64) := by
      have hlt : (670000 : ℝ) ^ (64 : ℕ) < ((10000000 : ℝ) ^ ((55 : ℝ) / 64)) ^ (64 : ℕ) := by
        conv_rhs => rw [← Real.rpow_natCast, ← Real.rpow_mul hθ.le]
        have heq : ((55 : ℝ) / 64) * ((64 : ℕ) : ℝ) = ((55 : ℕ) : ℝ) := by norm_num
        rw [heq, Real.rpow_natCast]; norm_num
      exact lt_of_pow_lt_pow_left₀ 64 (Real.rpow_nonneg hθ.le _) hlt
    have hdiv : 2097152 / Real.pi < (670000 : ℝ) := by rw [div_lt_iff₀ hpi_pos]; linarith
    have hlt_inv := hdiv.trans hpow
    change (10000000 : ℝ) ^ (-((55 : ℝ) / 64)) * 1048576 < Real.pi / 2
    rw [Real.rpow_neg hθ.le, mul_comm, ← div_eq_mul_inv, div_lt_iff₀ (Real.rpow_pos_of_pos hθ _)]
    rw [div_lt_iff₀ hpi_pos] at hlt_inv; linarith
  -- Regime 5a: partial RoPE (first 16 rotary, remaining 48 non-rotary with ω j = 0)
  have hpart (span : ℝ) (hs : Real.pi / 2 ≤ span) :
      lowSlotsMask (slowPlanes partialSpec span (Real.pi / 2)) 4 true = 1 := by
    have hmem16 : (16 : Fin 64) ∈ slowPlanes partialSpec span (Real.pi / 2) :=
      (slowPlanesPartialRoPE partialSpec span hpi2_pos).1 16 (by simp [partialSpec])
    have hnot0 : (0 : Fin 64) ∉ slowPlanes partialSpec span (Real.pi / 2) := by
      simp only [slowPlanes, mem_filter, mem_univ, true_and, partialSpec]
      norm_num
      linarith
    have hnu : slowPlanes partialSpec span (Real.pi / 2) ≠ univ := fun hu =>
      hnot0 (hu.symm ▸ mem_univ (0 : Fin 64))
    exact ite_eq_left ⟨⟨16, hmem16⟩, hnu, by omega, rfl⟩
  refine ⟨⟨ite_eq_left ⟨⟨63, h1e4_16_u⟩, hnu_of0 10000 16 (by norm_num) (by linarith), by omega, rfl⟩,
      h1e4_1m_empty, by rw [h1e4_1m_empty]; exact ite_eq_right fun h => Finset.not_nonempty_empty h.1⟩,
    ite_eq_left ⟨⟨63, h5e5_u⟩, hnu_of0 500000 524288 (by norm_num) (by linarith), by omega, rfl⟩,
    ite_eq_left ⟨⟨63, h1e6_u⟩, hnu_of0 1000000 1048576 (by norm_num) (by linarith), by omega, rfl⟩,
    ite_eq_left ⟨⟨55, h1e7_u⟩, hnu_of0 10000000 1048576 (by norm_num) (by linarith), by omega, rfl⟩,
    hpart, fun span => ?_⟩
  have hnope := (slowPlanesPartialRoPE nopeSpec span hpi2_pos).2 (fun _ => rfl)
  exact ⟨hnope.1, hnope.2 4⟩

/-- Multi-level inductive needle-ancestor survival theorem: along any `L`-stage top-down tree
descent where surviving at level `j` passes `target (j + 1)` into `F (j + 1)`, if `target j`
achieves slow-band rank `< (s j).cap` at every stage `j < L`, then the final leaf `target L`
survives into `F L` unconditionally (independent of spun-band amplitudes in primary slots `R j`). -/
theorem reservedSurvivalPath (L : ℕ) (P : ℕ → Cell → ℝ) (idn : Cell → ℕ)
    (F R : ℕ → Cells) (s : ℕ → AdaptiveRetrieval.Stage) (target : ℕ → Cell)
    (hinit : target 0 ∈ F 0)
    (hfront : ∀ j < L, (s j).frontier = F j \ R j)
    (htop : ∀ j < L, Top (P j) idn (s j))
    (hrank : ∀ j < L, rank0 (F j) (P j) idn (target j) < (s j).cap)
    (hstep : ∀ j < L, target j ∈ R j ∪ (s j).selected → target (j + 1) ∈ F (j + 1)) :
    ∀ j ≤ L, target j ∈ F j := by
  intro j hj
  induction j with
  | zero => exact hinit
  | succ k ih =>
    have hk : k < L := Nat.lt_of_succ_le hj
    have hmem : target k ∈ F k := ih (Nat.le_of_lt hk)
    exact hstep k hk (protected64 (hfront k hk) (htop k hk) hmem (hrank k hk))

/-! ## §3. Failure Mode B — Sharp Tilt-Gain Law `betaDelta`, Honest KL & Phase 2B Compatibility -/

/-- Policy tuple for Module `#64`: `(δ_num, δ_den, 1 - δ numerator, gain_den, low_slots, slack_cap)`
= `(1, 64, 63, 32, 1, 0)` evaluated at Qwen2.5 leaf-level cutoff `j_cut(0) = 11 < 64` and `k = 4`
(kernel-reducible for Mechanical Bridge extraction). -/
def policyTuple64 : ℕ × ℕ × ℕ × ℕ × ℕ × ℕ :=
  (1, 64, 64 - 1, 64 / 2, lowSlots64 11 64 4 true, WideCellVarianceCert.policyTuple.2.2.2.2.2)

/-- Kernel-reducible verification of `policyTuple64 = (1, 64, 63, 32, 1, 0)`. -/
theorem policyLedger64 : policyTuple64 = (1, 64, 63, 32, 1, 0) := by decide

/-- Parametric sharp convex-tilt slope `betaDelta δ a = 1 / max 1 (a / (1 - δ))`, which equals
`1` for all `a ≤ 1 - δ` (in particular `betaDelta δ 0 = 1` at zero spread for `δ < 1`) and
equals `min 1 ((1 - δ) / a)` whenever `a > 0` and `δ < 1`, guaranteeing strictly positive
implied weights `≥ δ > 0` across every token in the cell when `δ > 0`. -/
def betaDelta (δ a : ℝ) : ℝ := beta (a / (1 - δ))

/-- Exact maximality characterization of `betaDelta δ a`: for `δ < 1` and `b ≥ 0`, `b ≤ betaDelta δ a`
if and only if `b ≤ 1` and `b * a ≤ 1 - δ` (the greatest unit-capped tilt achieving floor `δ`). -/
theorem betaDeltaGreatest {δ a b : ℝ} (hd : δ < 1) (hb : 0 ≤ b) :
    b ≤ betaDelta δ a ↔ b ≤ 1 ∧ b * a ≤ 1 - δ := by
  rw [betaDelta, beta, le_div_iff₀ (lt_of_lt_of_le zero_lt_one (le_max_left _ _)),
    mul_max_of_nonneg _ _ hb, max_le_iff, mul_one, ← mul_div_assoc, div_le_one (sub_pos.mpr hd)]

/-- Monotonicity of `betaDelta`: shrinking the effective negative spread `a` (via `hyb64`,
dual-endpoint, or Samuelson tightening) or lowering the weight floor `δ` never decreases `C_g` gain. -/
theorem betaDeltaMono {δ₁ δ₂ a₁ a₂ : ℝ} (ha : a₁ ≤ a₂) (hd : δ₁ ≤ δ₂) (hd₂ : δ₂ < 1) :
    betaDelta δ₂ a₂ ≤ betaDelta δ₁ a₁ := by
  have h2 : 1 - δ₂ ≤ 1 - δ₁ := by linarith
  have hpos : 0 < betaDelta δ₂ a₂ := (betaSafe _).1
  have hmax := (betaDeltaGreatest hd₂ hpos.le).mp le_rfl
  exact (betaDeltaGreatest (lt_of_le_of_lt hd hd₂) hpos.le).mpr
    ⟨hmax.1, (mul_le_mul_of_nonneg_left ha hpos.le).trans (hmax.2.trans h2)⟩

/-- Exact `2×` attenuation diagnosis & recovery theorem: for any `δ ∈ (0, 1)` and `a ≥ 1`,
`betaDelta δ a / beta (2 * a) = 2 * (1 - δ)` (at `δ = 1 / 64`, `63 / 32 = 1.96875×` stronger `C_g`),
unit first-order slope holds on `a ≤ 1 - δ`, and at `δ = 1 / 64` the relative attenuation gap
`1 / a - betaDelta (1 / 64) a` is exactly `1 / 32` of Module `#63`'s `1 / a - beta (2 * a)`. -/
theorem tiltGainRecovery {δ a : ℝ} (hd0 : 0 < δ) (hd1 : δ < 1) (ha : 1 ≤ a) :
    betaDelta δ a / beta (2 * a) = 2 * (1 - δ) ∧
    (∀ x ≤ 1 - δ, betaDelta δ x = 1) ∧
    (1 / a - betaDelta (1 / 64) a) = (1 / 32) * (1 / a - beta (2 * a)) := by
  have ha0 : 0 < a := by linarith
  have hsub : 0 < 1 - δ := sub_pos.mpr hd1
  have hge1 : (1 : ℝ) ≤ a / (1 - δ) := (le_div_iff₀ hsub).mpr (by linarith)
  have hge2 : (1 : ℝ) ≤ 2 * a := by linarith
  have hge64 : (1 : ℝ) ≤ a / (1 - 1 / 64) := (le_div_iff₀ (by norm_num)).mpr (by linarith)
  refine ⟨?_, fun x hx => ?_, ?_⟩
  · rw [betaDelta, beta, beta, max_eq_right hge1, max_eq_right hge2]
    field_simp
  · have hp : 0 < betaDelta δ x := (betaSafe _).1
    exact le_antisymm ((betaDeltaGreatest hd1 hp.le).mp le_rfl).1
      ((betaDeltaGreatest hd1 zero_le_one).mpr ⟨le_rfl, by linarith⟩)
  · rw [betaDelta, beta, beta, max_eq_right hge64, max_eq_right hge2]
    field_simp
    ring

/-- **Honest forward-KL upper bound for strictly interior tilted cell distributions.**
For any nonempty cell `u`, any probability distribution `p` on `u` (`p i ≥ 0`, `∑_{i ∈ u} p i = 1`),
and any weights `w i ≥ δ > 0` defining `q i = w i / |u|`:
`∑_{i ∈ S} p i * log (p i / q i) ≤ ∑_{i ∈ S} p i * log (p i * |u|) + log (1 / δ) ≤ log (|u| / δ)`
(evaluated over positive-support atoms `S = {i ∈ u | 0 < p i}`, avoiding `0 * log 0` ambiguity).
Interpreting the left-hand side as probability-distribution KL divergence `D_KL(p ‖ q)` requires
`∑_{i ∈ u} w i = |u|` (so `∑_{i ∈ u} q i = 1`), which holds automatically for centered
operational tilt `w i = 1 + b * (raw i - avg)`. -/
theorem tiltKLUpperBound {u : Cell} (hu : u.Nonempty) (p w : ℕ → ℝ) {δ : ℝ} (hδ : 0 < δ)
    (hp0 : ∀ i ∈ u, 0 ≤ p i) (hpsum : ∑ i ∈ u, p i = 1)
    (hw : ∀ i ∈ u, δ ≤ w i) :
    let q := fun i => w i / (u.card : ℝ)
    let S := u.filter fun i => 0 < p i
    (∑ i ∈ S, p i * log (p i / q i)) ≤
      (∑ i ∈ S, p i * log (p i * (u.card : ℝ))) + log (1 / δ) ∧
    (∑ i ∈ S, p i * log (p i * (u.card : ℝ))) + log (1 / δ) ≤ log ((u.card : ℝ) / δ) := by
  intro q S
  have hn : 0 < (u.card : ℝ) := by exact_mod_cast hu.card_pos
  have hSsum : ∑ i ∈ S, p i = 1 := by
    rw [← hpsum]
    refine sum_subset (filter_subset _ _) fun i hi hnot => ?_
    have hle : p i ≤ 0 := not_lt.mp fun hpos => hnot (mem_filter.mpr ⟨hi, hpos⟩)
    exact le_antisymm hle (hp0 i hi)
  have h1 : (∑ i ∈ S, p i * log (p i / q i)) ≤
      (∑ i ∈ S, p i * log (p i * (u.card : ℝ))) + log (1 / δ) := by
    have hsplit : (∑ i ∈ S, p i * log (p i * (u.card : ℝ))) + log (1 / δ) =
        ∑ i ∈ S, p i * (log (p i * (u.card : ℝ)) + log (1 / δ)) := by
      have hm : (∑ i ∈ S, p i * (log (p i * (u.card : ℝ)) + log (1 / δ))) =
          (∑ i ∈ S, p i * log (p i * (u.card : ℝ))) + ∑ i ∈ S, p i * log (1 / δ) := by
        rw [← sum_add_distrib]
        exact sum_congr rfl fun i _ => mul_add _ _ _
      rw [hm, ← sum_mul, hSsum, one_mul]
    rw [hsplit]
    refine sum_le_sum fun i hi => ?_
    have hiu : i ∈ u := (mem_filter.mp hi).1
    have hpi : 0 < p i := (mem_filter.mp hi).2
    have hwi : 0 < w i := lt_of_lt_of_le hδ (hw i hiu)
    refine mul_le_mul_of_nonneg_left ?_ hpi.le
    have hdiv : p i / q i = (p i * (u.card : ℝ)) * (1 / w i) := by
      unfold q; field_simp
    rw [hdiv, log_mul (by positivity) (by positivity)]
    exact add_le_add le_rfl (log_le_log (by positivity) (one_div_le_one_div_of_le hδ (hw i hiu)))
  have h2 : (∑ i ∈ S, p i * log (p i * (u.card : ℝ))) + log (1 / δ) ≤ log ((u.card : ℝ) / δ) := by
    have hle_u : ∑ i ∈ S, p i * log (p i * (u.card : ℝ)) ≤ log (u.card : ℝ) := by
      calc
        ∑ i ∈ S, p i * log (p i * (u.card : ℝ))
            ≤ ∑ i ∈ S, p i * log (u.card : ℝ) := by
              refine sum_le_sum fun i hi => ?_
              have hiu : i ∈ u := (mem_filter.mp hi).1
              have hpi : 0 < p i := (mem_filter.mp hi).2
              have hple1 : p i ≤ 1 := by
                rw [← hpsum]
                exact single_le_sum hp0 hiu
              exact mul_le_mul_of_nonneg_left
                (log_le_log (by positivity) (by nlinarith)) hpi.le
        _ = log (u.card : ℝ) := by rw [← sum_mul, hSsum, one_mul]
    have hlog : log (u.card : ℝ) + log (1 / δ) = log ((u.card : ℝ) / δ) := by
      rw [← log_mul hn.ne' (one_div_pos.mpr hδ).ne', mul_one_div]
    linarith
  exact ⟨h1, h2⟩

/-- **Sharp 2-token counterexample refuting the naive `D_KL(p ‖ q_δ) ≤ log (1 / δ)` bound at
`δ = 1 / 64`:** for `n = 2`, point mass `p = (1, 0)`, and valid tilted weights
`w = (1 / 64, 127 / 64)` (`w_0 ≥ 1 / 64`, `w_0 + w_1 = 2`, `q = (1 / 128, 127 / 128)`),
`D_KL(p ‖ q) = log 128 > log 64 = log (1 / δ)`, attaining `log (n / δ) = log 128` with equality. -/
theorem tiltNaiveKLCounterexample :
    let δ : ℝ := 1 / 64
    let q0 : ℝ := δ / 2
    let w0 : ℝ := δ
    let w1 : ℝ := 2 - δ
    δ ≤ w0 ∧ δ ≤ w1 ∧ w0 + w1 = 2 ∧
    (1 : ℝ) * log (1 / q0) = log 128 ∧
    log (1 / δ) < (1 : ℝ) * log (1 / q0) := by
  intro δ q0 w0 w1
  refine ⟨le_rfl, by norm_num [w1, δ], by norm_num [w0, w1, δ], ?_, ?_⟩
  · norm_num [q0, δ]
  · norm_num [q0, δ]
    exact Real.log_lt_log (by norm_num) (by norm_num)

/-- Semantic coupling tying every entry of `policyTuple64 = (1, 64, 63, 32, 1, 0)` directly to
the weight floor `1/64`, unit-slope threshold `63/64`, `63/32` gain recovery over `#63`,
slow-band slot reservation `1 ≤ k - (k + 1) / 2` across all spun levels `0 < jCut < halfD`
(uniformly `lvl = 0..16`, `16 .. 1,048,576`), and zero wide-cell constant slack. -/
theorem policyCertCoupling64 (a m V H : ℝ) (hv : 0 ≤ V) (hh : 0 ≤ H) :
    let (p, d, c, h, b, z) := policyTuple64
    let δ := (p : ℝ) / d
    (∀ y ≥ -a, δ ≤ 1 + betaDelta δ a * y) ∧
    (a ≤ (c : ℝ) / d → betaDelta δ a = 1) ∧
    (1 ≤ a → betaDelta δ a / beta (2 * a) = (c : ℝ) / h) ∧
    (∀ jCut halfD k : ℕ, 0 < jCut → jCut < halfD → 2 ≤ k →
      lowSlots64 jCut halfD k true = b ∧ b ≤ k - (k + 1) / 2) ∧
    massScore (z : ℝ) m V H = m := by
  rw [policyLedger64]
  dsimp only
  norm_num
  have hp : 0 < betaDelta (1 / 64) a := (betaSafe _).1
  have hg := (betaDeltaGreatest (a := a) (by norm_num : (1 : ℝ) / 64 < 1) hp.le).mp le_rfl
  refine ⟨fun y hy => ?_, fun ha => ?_, fun ha => ?_, fun jCut halfD k hj hlt hk => ?_, massScoreZeroSlack hv hh⟩
  · linarith [mul_le_mul_of_nonneg_left hy hp.le]
  · exact le_antisymm hg.1 ((betaDeltaGreatest (by norm_num) zero_le_one).mpr ⟨le_rfl, by linarith⟩)
  · have ha0 : 0 < a := by linarith
    rw [betaDelta, beta, beta,
      max_eq_right (show (1 : ℝ) ≤ a / (1 - 1 / 64) from (le_div_iff₀ (by norm_num)).mpr (by linarith)),
      max_eq_right (by linarith : (1 : ℝ) ≤ 2 * a)]
    field_simp
    ring
  · exact ⟨ite_eq_left ⟨hj, hlt, hk, rfl⟩, by omega⟩

/-! ## §4. Operational `Row64` Certificate, Drift Decomposition, 7-Architecture Hub Bridge & Witnesses -/

variable {d T : ℕ}

/-- Module `#64` operational row certificate extending Module `#63`'s `WideRow` with a certified
per-cell score variance upper bound `Vq` (leaving `WideRow` and its `1/2` floor untouched). -/
structure Row64 (d T : ℕ) where
  /-- Underlying Module `#63` wide-cell partition row. -/
  r : WideRow d T
  /-- Per-cell score variance upper bound `Vq u ≥ varianceOn r.a u`. -/
  Vq : Cell → ℝ
  /-- Soundness proof for `Vq` across all cells of the cover. -/
  varOK : ∀ u ∈ r.a.cells, varianceOn r.a u ≤ Vq u

/-- Three-way tightened effective negative spread `aEff` for cell `u`:
minimum of (1) lower-endpoint spread `bar_x - lo_u`, (2) zero-metadata dual-endpoint spread
`(|u| - 1) * (hi_u - bar_x)`, and (3) finite-population Samuelson bound `√((|u| - 1) * Vq u)`. -/
def aEff (s : Row64 d T) (u : Cell) : ℝ :=
  let x := avg s.r.a u
  let a := x - s.r.a.lo u
  let n := (u.card : ℝ) - 1
  min (min a (n * (s.r.a.width u - a))) (√(n * s.Vq u))

/-- Module `#64` canonical sharp tilt slope `betaDelta (1 / 64) (aEff s u)`. -/
def b64 (s : Row64 d T) (u : Cell) : ℝ :=
  betaDelta ((policyTuple64.1 : ℝ) / policyTuple64.2.1) (aEff s u)

/-- Exact first-order readout correction shift from upgrading Module `#63`'s slope `r.b` to
Module `#64`'s sharp slope `b64`. -/
def corr64 (s : Row64 d T) : ℝ :=
  let r := s.r
  ∑ u ∈ r.a.cells, cellMass (emitted r) u * ((b64 s u - r.b u) *
    meanLogit (fun i => (raw r.a i - avg r.a u) * r.a.v i) u)

/-- Soundness of three-way spread tightening `aEff`: every token `i ∈ u` satisfies
`avg s.r.a u - raw s.r.a i ≤ aEff s u` (combining box lower bound, zero-metadata dual-endpoint
upper-spread balance, and finite-population Samuelson variance tightening). -/
theorem spread64 (s : Row64 d T) (u : Cell) (hu : u ∈ s.r.a.cells)
    (i : ℕ) (hi : i ∈ u) : avg s.r.a u - raw s.r.a i ≤ aEff s u := by
  let a := s.r.a
  let y := fun j => raw a j - avg a u
  have hp := (s.r.a.cover.live u hu).card_pos
  have hn : 0 < (u.card : ℝ) := by exact_mod_cast hp
  have hn1 : 0 ≤ (u.card : ℝ) - 1 := sub_nonneg.mpr (by exact_mod_cast hp)
  have hz : ∑ j ∈ u, y j = 0 := by
    rw [show y = fun j => raw a j - avg a u from rfl, sum_sub_distrib, sum_const,
      nsmul_eq_mul, WideCellVarianceCert.avg, meanLogit, mul_div_cancel₀ _ hn.ne', sub_self]
  have hb : ∑ j ∈ u.erase i, y j ≤ ∑ _j ∈ u.erase i, (a.lo u + a.width u - avg a u) :=
    sum_le_sum fun j hj => sub_le_sub (a.sound u hu j (mem_erase.mp hj).2).2 le_rfl
  rw [sum_const, nsmul_eq_mul, card_erase_of_mem hi, Nat.cast_sub hp, Nat.cast_one] at hb
  have ht := (samuelson hi hz).trans (mul_le_mul_of_nonneg_left (s.varOK u hu) hn1)
  have hrt := Real.sqrt_le_sqrt ht
  rw [Real.sqrt_sq_eq_abs] at hrt
  have hneg : avg a u - raw a i = -y i := (neg_sub _ _).symm
  refine le_min (le_min (sub_le_sub le_rfl (a.sound u hu i hi).1) ?_) ?_
  · rw [hneg]
    rw [show a.lo u + a.width u - avg a u = a.width u - (avg a u - a.lo u) by ring] at hb
    linarith [sum_erase_add u y hi]
  · exact hneg.le.trans ((neg_le_abs _).trans hrt)

/-- Strict `1 / 64` positive weight floor under `b64`: every token `i ∈ u` satisfies
`1 / 64 ≤ 1 + b64 s u * (raw s.r.a i - avg s.r.a u)`. -/
theorem tiltFloor64 (s : Row64 d T) (u : Cell) (hu : u ∈ s.r.a.cells)
    (i : ℕ) (hi : i ∈ u) :
    1 / 64 ≤ 1 + b64 s u * (raw s.r.a i - avg s.r.a u) := by
  have h := policyCertCoupling64 (aEff s u) 0 0 0 le_rfl le_rfl
  rw [policyLedger64] at h
  unfold b64
  rw [policyLedger64]
  norm_num at h ⊢
  exact h.1 _ (by linarith [spread64 s u hu i hi])

/-- Convex-hull norm preservation under `b64` in ANY normed space: whenever `‖v i‖ ≤ M` for all
`i ∈ u`, the `b64`-tilted closed-cell value average satisfies `‖o_cell‖ ≤ M`. -/
theorem tiltConvexHullNormBound {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (s : Row64 d T) (u : Cell) (hu : u ∈ s.r.a.cells) (v : ℕ → E) (M : ℝ)
    (hv : ∀ i ∈ u, ‖v i‖ ≤ M) :
    ‖((u.card : ℝ)⁻¹) • ∑ i ∈ u, (1 + b64 s u * (raw s.r.a i - avg s.r.a u)) • v i‖ ≤ M :=
  convexTiltNormBound (s.r.a.cover.live u hu) (raw s.r.a) v (b64 s u) M
    (fun i hi => le_trans (by norm_num : (0 : ℝ) ≤ 1 / 64) (tiltFloor64 s u hu i hi)) hv

/-- Exact compatibility of `b64` with Phase 2B projected cross-moment `R_g = C_g U` and radial
metric-projection ball clipping `radialClip M`: under `b64 s u`, (1) projection error obeys
`projResidualCert` with `b = b64 s u`, (2) `‖radialClip M oProj‖ ≤ M`, and (3) for any exact
cell target `‖oExact‖ ≤ M`, radial clipping never increases Euclidean error. -/
theorem tiltPhase2BRadialCompat {dv : ℕ} (s : Row64 d T) (u : Cell)
    (vPerp : ℕ → AdaptiveRetrieval.Vec dv) (D ρPerp M : ℝ) (hD : 0 ≤ D) (hM : 0 ≤ M)
    (hx : ∀ i ∈ u, |raw s.r.a i - avg s.r.a u| ≤ D)
    (hρ : (∑ i ∈ u, ‖vPerp i‖) ≤ ρPerp)
    (oProj oExact : AdaptiveRetrieval.Vec dv) (hex : ‖oExact‖ ≤ M) :
    ‖(b64 s u / (u.card : ℝ)) • ∑ i ∈ u, (raw s.r.a i - avg s.r.a u) • vPerp i‖ ≤
      (b64 s u / (u.card : ℝ)) * D * ρPerp ∧
    ‖radialClip M oProj‖ ≤ M ∧
    ‖radialClip M oProj - oExact‖ ≤ ‖oProj - oExact‖ := by
  have hbpos : 0 < b64 s u := (betaSafe _).1
  have hproj := projResidualCert u (raw s.r.a) vPerp (b64 s u) D ρPerp hD hx hρ
  rw [abs_of_pos hbpos] at hproj
  exact ⟨hproj, radialClipNormLe hM oProj, radialClipNonexpansive hM oProj oExact hex⟩

/-- Cell effective log-mass score reused unchanged from Module `#63` (`massScore`). -/
def m64 (s : Row64 d T) (u : Cell) : ℝ :=
  massScore (s.r.C u) (avg s.r.a u) (s.r.V u) (s.r.H u)

/-- **Rule 7 Uniform `0 → 1M+` Closed-Cell Tilt & Zero-Slack Safety Certificate:**
uniformly across EVERY cell cardinality `n_u = u.card ≥ 1` (covering `[1, 1_048_576]` and beyond):
1. `m64` stays strictly zero-slack (`C u = 0 → m64 s u = avg s.r.a u`), completely decoupled from
   `b64`, preventing slack-induced phantom mass inflation across `32K–1M` (aggregate closed-cell
   mass still depends on true logits and cell cardinality);
2. Every token obeys `1 / 64 ≤ 1 + b64 s u * (raw s.r.a i - avg s.r.a u)` and `‖o_cell‖ ≤ M`;
3. `0 < b64 s u ≤ 1`, AND `betaDelta (1 / 64) (avg s.r.a u - s.r.a.lo u) ≤ b64 s u` (so
   three-way tightening never underperforms the raw lower-endpoint spread `a_raw` at any cell
   cardinality). -/
theorem uniformZeroTo1MTiltSafety {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (s : Row64 d T) (u : Cell) (hu : u ∈ s.r.a.cells) (v : ℕ → E) (M : ℝ)
    (hv : ∀ i ∈ u, ‖v i‖ ≤ M) :
    (s.r.C u = 0 → m64 s u = avg s.r.a u) ∧
    (∀ i ∈ u, 1 / 64 ≤ 1 + b64 s u * (raw s.r.a i - avg s.r.a u)) ∧
    ‖((u.card : ℝ)⁻¹) • ∑ i ∈ u, (1 + b64 s u * (raw s.r.a i - avg s.r.a u)) • v i‖ ≤ M ∧
    0 < b64 s u ∧ b64 s u ≤ 1 ∧
    betaDelta (1 / 64) (avg s.r.a u - s.r.a.lo u) ≤ b64 s u := by
  have hcert := s.r.cert u hu
  have hle : aEff s u ≤ avg s.r.a u - s.r.a.lo u := (min_le_left _ _).trans (min_le_left _ _)
  have hmono : betaDelta (1 / 64) (avg s.r.a u - s.r.a.lo u) ≤ b64 s u := by
    unfold b64
    rw [policyLedger64]
    norm_num
    exact betaDeltaMono hle le_rfl (by norm_num)
  refine ⟨fun hC => ?_, fun i hi => tiltFloor64 s u hu i hi,
    tiltConvexHullNormBound s u hu v M hv, (betaSafe _).1, (betaSafe _).2.1, hmono⟩
  unfold m64
  rw [hC]
  exact massScoreZeroSlack hcert.2.1 hcert.2.2.1

/-- Per-token emitted logit inside cell `u` under Module `#64`'s sharp tilt `b64`. -/
def score64 (s : Row64 d T) (u : Cell) (i : ℕ) : ℝ :=
  m64 s u + log (1 + b64 s u * (raw s.r.a i - avg s.r.a u))

/-- Exact per-cell moment shift identity comparing Module `#64` (`score64`) and Module `#63` (`score`). -/
theorem tiltMoment64 (s : Row64 d T) (u : Cell) (hu : u ∈ s.r.a.cells) (v : ℕ → ℝ) :
    ∑ i ∈ u, exp (score64 s u i) * v i =
      (∑ i ∈ u, exp (score s.r u (raw s.r.a i)) * v i) +
      exp (m64 s u) * ((b64 s u - s.r.b u) * ∑ i ∈ u, (raw s.r.a i - avg s.r.a u) * v i) := by
  rw [mul_sum, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun i hi => ?_
  have h := lt_of_lt_of_le (by norm_num : (0 : ℝ) < 1 / 64) (tiltFloor64 s u hu i hi)
  rw [score64, exp_add, exp_log h, expScore s.r u hu i hi]
  unfold m64
  ring

/-- Exact cell partition-function mass preservation under `score64`:
`∑_{i ∈ u} exp (score64 s u i) = |u| * exp (m64 s u)` (identical to Module `#63`, zero mass bias). -/
theorem emittedMass64 (s : Row64 d T) (u : Cell) (hu : u ∈ s.r.a.cells) :
    ∑ i ∈ u, exp (score64 s u i) = (u.card : ℝ) * exp (m64 s u) := by
  have hn : 0 < (u.card : ℝ) := by exact_mod_cast (s.r.a.cover.live u hu).card_pos
  have hz : ∑ i ∈ u, (raw s.r.a i - avg s.r.a u) = 0 := by
    rw [sum_sub_distrib, sum_const, nsmul_eq_mul, WideCellVarianceCert.avg, meanLogit,
      mul_div_cancel₀ _ hn.ne', sub_self]
  simpa only [m64, mul_one, emittedMass s.r u hu, hz, mul_zero, add_zero] using
    tiltMoment64 s u hu (fun _ => 1)

/-- Exact emitted cell numerator identity under `score64` (matches exact unprojected `K2b`
mean + `b64`-scaled centered cross-moment over exact reals). -/
theorem emittedNumerator64 (s : Row64 d T) (u : Cell) (hu : u ∈ s.r.a.cells) :
    ∑ i ∈ u, exp (score64 s u i) * s.r.a.v i =
      exp (m64 s u) * ((∑ i ∈ u, s.r.a.v i) +
        b64 s u * ∑ i ∈ u, (raw s.r.a i - avg s.r.a u) * s.r.a.v i) := by
  rw [tiltMoment64 s u hu, emittedNumerator s.r u hu]
  unfold m64
  ring

/-- Full emitted score vector on `Fin T` induced by `score64` across the disjoint cover. -/
def emitted64 (s : Row64 d T) : RVec T := fun i =>
  ∑ u ∈ s.r.a.cells, if i.val ∈ u then score64 s u i.val else 0

/-- Exact cover-folding identity converting a token sum over `Fin T` into nested sums over cover
cells `u ∈ s.r.a.cells`. -/
theorem fold64 (s : Row64 d T) (f : Cell → ℕ → ℝ) (v : ℕ → ℝ)
    (x : RVec T) (hx : ∀ i, x i = ∑ u ∈ s.r.a.cells, if i.val ∈ u then f u i.val else 0) :
    ∑ i, exp (x i) * v i.val = ∑ u ∈ s.r.a.cells, ∑ i ∈ u, exp (f u i) * v i := by
  let g (i : ℕ) := if hi : i < T then exp (x ⟨i, hi⟩) * v i else 0
  have eq (i : Fin T) : exp (x i) * v i.val = g i.val := by simp [g]
  simp_rw [eq]
  rw [Fin.sum_univ_eq_sum_range g, ← sumCells s.r.a.cover]
  refine sum_congr rfl fun u hu => sum_congr rfl fun i hi => ?_
  have ht := mem_range.mp (s.r.a.cover.inside u hu hi)
  unfold g
  rw [dite_eq_left ht, hx, sum_eq_single_of_mem u hu, ite_eq_left hi]
  exact fun w hw hne => ite_eq_right fun h => hne (s.r.a.cover.unique w hw u hu i h hi)

/-- Exact readout drift between Module `#64`'s emitted attention vector `emitted64 s` and the
exact dense attention vector `denseX s.r`. -/
def drift64 (s : Row64 d T) : ℝ :=
  readout (emitted64 s) (fun i => s.r.a.v i.val) -
  readout (denseX s.r) (fun i => s.r.a.v i.val)

/-- Exact readout drift decomposition: `drift64 s = wideDrift s.r + corr64 s`, proving that
upgrading `r.b → b64` shifts readout exclusively by the cell-mass-weighted cross-moment term
`corr64 s` with zero partition-function distortion. -/
theorem driftEq64 (s : Row64 d T) : drift64 s = wideDrift s.r + corr64 s := by
  let f := fun u i => score s.r u (raw s.r.a i)
  let Z := ∑ i, exp (emitted s.r i)
  have fold0 := fun v => fold64 s f v (emitted s.r) (fun _ => rfl)
  have fold1 := fun v => fold64 s (score64 s) v (emitted64 s) (fun _ => rfl)
  have hz : ∑ i, exp (emitted64 s i) = Z := by
    have h1 := fold1 (fun _ => 1)
    have h0 := fold0 (fun _ => 1)
    simp only [mul_one] at h0 h1
    refine h1.trans ((sum_congr rfl fun u hu => ?_).trans h0.symm)
    exact (emittedMass64 s u hu).trans (emittedMass s.r u hu).symm
  have hm (u : Cell) (hu : u ∈ s.r.a.cells) :
      cellMass (emitted s.r) u = (u.card : ℝ) * exp (m64 s u) / Z := by
    rw [show (u.card : ℝ) * exp (m64 s u) = _ from (emittedMass s.r u hu).symm, sum_div]
    refine sum_congr rfl fun i hi => ?_
    have ht := mem_range.mp (s.r.a.cover.inside u hu hi)
    rw [dite_eq_left ht]
    change exp (emitted s.r ⟨i, ht⟩) / Z = _
    unfold WideCellVarianceCert.emitted
    rw [sum_eq_single_of_mem u hu, ite_eq_left hi]
    · rfl
    · exact fun w hw hne => ite_eq_right fun h => hne (s.r.a.cover.unique w hw u hu i h hi)
  unfold drift64 wideDrift
  rw [sub_add_eq_add_sub, sub_left_inj]
  unfold readout
  simp only [softmaxVec, smul_eq_mul, div_mul_eq_mul_div, ← sum_div, hz]
  rw [fold1, fold0, sum_div, sum_div, corr64, ← sum_add_distrib]
  refine sum_congr rfl fun u hu => ?_
  have hn : 0 < (u.card : ℝ) := by exact_mod_cast (s.r.a.cover.live u hu).card_pos
  rw [tiltMoment64 s u hu, hm u hu, meanLogit, add_div]
  unfold f
  congr 1
  field_simp

/-- Operational Unified Hub law for Module `#64`: lifts multi-layer `Row64` drift budgets
(incorporating exact `corr64` and optional per-layer projection/clip residual `η l`) to exact
logit oscillation, greedy argmax preservation, Pinsker/KL bound, and full stochastic temperature
decoding certificates (`AttentionAccuracyAndScalingLaw.Decoding`). -/
def RoPEEnvelopeTiltLaw (H : HubSpec) : Prop :=
  ∀ (T L : ℕ) (_ : 0 < T) (hv : 0 < H.vocab) (s : ℕ → Row64 H.d T)
    (z : ℕ → RVec H.vocab) (J e η g : ℕ → ℝ),
    (∀ l < L, 0 ≤ J l) →
    (∀ l < L, |g l - drift64 (s l)| ≤ η l) →
    (∀ l < L, ∀ i j, (z (l + 1) j - z (l + 1) i) - (z l j - z l i) ≤ J l * |g l| + e l) →
    let R := ∑ l ∈ range L, (J l * (2 * wideCost (s l).r * (s l).r.M) +
      (J l * (|corr64 (s l)| + η l) + e l))
    let w := greedyArgmax hv (z 0)
    (∀ i j, (z L j - z 0 j) - (z L i - z 0 i) ≤ R) ∧
    ((∀ j, j ≠ w → z 0 j + R < z 0 w) → w = greedyArgmax hv (z L)) ∧
    Real.sqrt (klSoftmax (z 0) (z L) / 2) ≤ R / 4 ∧
    ∀ τ : ℝ, 0 < τ → Decoding hv (z 0) (z L) R τ

/-- General compositional lift from Module `#63`'s `WideLaw H` to Module `#64`'s
`RoPEEnvelopeTiltLaw H` via `driftEq64`. -/
theorem liftWide64 (H : HubSpec) (wl : WideLaw H) : RoPEEnvelopeTiltLaw H := by
  intro T L ht hv s z J e η g hj hη hs
  apply wl T L ht hv (fun l => (s l).r) z J
    (fun l => J l * (|corr64 (s l)| + η l) + e l) hj
  intro l hl i j
  have h : |g l| ≤ |wideDrift (s l).r| + (|corr64 (s l)| + η l) := by
    have t := abs_add_le (drift64 (s l)) (g l - drift64 (s l))
    rw [add_sub_cancel] at t
    refine t.trans ?_
    rw [← add_assoc]
    exact add_le_add (by rw [driftEq64]; exact abs_add_le _ _) (hη l hl)
  exact (hs l hl i j).trans (by linarith [mul_le_mul_of_nonneg_left h (hj l hl)])

/-- Universal model-agnostic arbitrary-spectrum slow-band protection law for ANY `HubSpec`:
for EVERY paired plane count `m` (`2 * m ≤ H.d`), EVERY frequency spectrum `ω : Fin m → ℝ`
(arbitrary `rope_theta`, YaRN/NTK/Llama-3 `inv_freq`, partial RoPE `ω j = 0`, or pure NoPE),
EVERY span `span : ℝ`, and EVERY phase threshold `θCut > 0`, letting `S = slowPlanes ω span θCut`:
(1) `lowSlotsMask S k true = 1` with zero budget expansion whenever both unspun and spun planes
    coexist (`S.Nonempty ∧ S ≠ univ`, `2 ≤ k`), while pure NoPE (`S = univ`) and fully spun
    (`S = ∅`) cleanly disable `k_low = 0`;
(2) any non-rotary plane (`ω j = 0`) stays unspun at all horizons `span : ℝ`;
(3) any frontier cell ranked `< s.cap` under `slowBoxU64 S q` survives in `R ∪ s.selected`
    (with actual selected-cardinality enforcement `s.selected.card ≤ s.cap` additionally using the
    inherited tie-breaker injectivity condition `Set.InjOn idn s.frontier`). -/
def SpectrumSlowBandLaw (H : HubSpec) : Prop :=
  ∀ (m : ℕ) (_ : 2 * m ≤ H.d) (ω : Fin m → ℝ) (span θCut : ℝ), 0 < θCut →
    let S := slowPlanes ω span θCut
    (∀ j : Fin m, ω j = 0 → j ∈ S) ∧
    (∀ k : ℕ, 2 ≤ k → S.Nonempty → S ≠ univ →
      lowSlotsMask S k true = 1 ∧ lowSlotsMask S k true ≤ k - (k + 1) / 2) ∧
    (∀ k : ℕ, S = ∅ ∨ S = univ → lowSlotsMask S k true = 0) ∧
    ∀ (q : AdaptiveRetrieval.Vec (m + m)) (boxOf : Cell → Box (m + m)) (idn : Cell → ℕ)
      (s : AdaptiveRetrieval.Stage) (F R : Cells) (u : Cell),
      s.frontier = F \ R → Top (fun c => slowBoxU64 S q (boxOf c)) idn s →
      u ∈ F → rank0 F (fun c => slowBoxU64 S q (boxOf c)) idn u < s.cap →
      u ∈ R ∪ s.selected

/-- Every `HubSpec` satisfies the model-agnostic `SpectrumSlowBandLaw H` (zero hardcoded
`rope_theta`, `head_dim`, or layer constants). -/
theorem spectrumSlowBandUniversal (H : HubSpec) : SpectrumSlowBandLaw H := by
  intro m _ ω span θCut hθ S
  refine ⟨(slowPlanesPartialRoPE ω span hθ).1, fun k hk hne hnu => ?_, fun k hdeg => ?_,
    fun q boxOf idn s F R u hs ht hu hr => protected64 hs ht hu hr⟩
  · have hp := lowSlotsMaskBudgetPartition S k hne hnu hk
    exact ⟨hp.1, hp.2.1⟩
  · rcases hdeg with he | hu
    · rw [he]; exact ite_eq_right fun h => Finset.not_nonempty_empty h.1
    · rw [hu]; exact ite_eq_right fun h => h.2.1 rfl

/-- **Transitive 7-architecture master theorem across ALL 7 canonical `HubSpec` families in
`DenseAttentionBridge.family`**, inheriting `ready`, `Certified`, realizable `HubModel`,
`TailTightened`, Module `#61` `LayerLaw` + `HorizonLaw` + `AllocationLaw` + `StochasticExample`,
Module `#63` `WideLaw`, AND Module `#64` `RoPEEnvelopeTiltLaw` + model-agnostic
`SpectrumSlowBandLaw`. -/
theorem sevenRoPEEnvelopeAndTiltBridge (H : HubSpec) (h : H ∈ DenseAttentionBridge.family) :
    ready H = true ∧ Certified H ∧ Nonempty (HubModel H) ∧ TailTightened H ∧
    LayerLaw H ∧ HorizonLaw H.vocab ∧
    (∃ hv : 0 < H.vocab, AllocationLaw hv ∧ StochasticExample H hv) ∧
    WideLaw H ∧ RoPEEnvelopeTiltLaw H ∧ SpectrumSlowBandLaw H := by
  obtain ⟨c, a, t, ly, hor, al, wl⟩ := sevenWideCellVarianceBridge H h
  exact ⟨List.all_eq_true.mp readyLedger H h, c, a, t, ly, hor, al, wl,
    liftWide64 H wl, spectrumSlowBandUniversal H⟩

/-- Multi-step stochastic rollout horizon certificate composing `RoPEEnvelopeTiltLaw` with Module
`#61`'s `HorizonLaw` across all 7 architectures in `DenseAttentionBridge.family`. -/
theorem ropeStochasticHorizon (H : HubSpec) (h : H ∈ DenseAttentionBridge.family)
    (hv : 0 < H.vocab) {τ : ℝ} (hτ : 0 < τ)
    (z₀ zL : (m : ℕ) → (Fin m → Fin H.vocab) → RVec H.vocab)
    (K k : ℕ) (u : Fin k → Fin H.vocab) (δ : ℕ → ℝ)
    (R : (t : ℕ) → (Fin t → Fin H.vocab) → ℝ)
    (hstep : ∀ t ∈ range K, ∀ w : Fin t → Fin H.vocab,
      ∃ (T L : ℕ) (_ : 0 < T) (s : ℕ → Row64 H.d T) (z : ℕ → RVec H.vocab) (J e η g : ℕ → ℝ),
        z 0 = z₀ (k + t) (Fin.append u w) ∧
        z L = zL (k + t) (Fin.append u w) ∧
        (∀ l < L, 0 ≤ J l) ∧
        (∀ l < L, |g l - drift64 (s l)| ≤ η l) ∧
        (∀ l < L, ∀ i j, (z (l + 1) j - z (l + 1) i) - (z l j - z l i) ≤ J l * |g l| + e l) ∧
        (∑ l ∈ range L, (J l * (2 * wideCost (s l).r * (s l).r.M) +
          (J l * (|corr64 (s l)| + η l) + e l))) = R t w)
    (hexp : ∀ t ∈ range K,
      (∑ w, wordProb (fun m p => tempSoftmax τ (z₀ m p)) t k u w *
        Real.tanh (R t w / (4 * τ))) ≤ δ t) :
    let P : (m : ℕ) → (Fin m → Fin H.vocab) → RVec H.vocab := fun m p => tempSoftmax τ (z₀ m p)
    let Q : (m : ℕ) → (Fin m → Fin H.vocab) → RVec H.vocab := fun m p => tempSoftmax τ (zL m p)
    let D := ∑ t ∈ range K, δ t
    trajTV P Q K k u ≤ D ∧ Outcomes (wordProb P K k u) (wordProb Q K k u) D := by
  obtain ⟨_, _, _, _, _, hor, _, _, rl, _⟩ := sevenRoPEEnvelopeAndTiltBridge H h
  intro P Q D
  refine hor P Q (fun m p => tempSoftmaxProb hv τ (z₀ m p))
    (fun m p => tempSoftmaxProb hv τ (zL m p)) K k u δ
    (fun t w => Real.tanh (R t w / (4 * τ))) (fun t ht w => ?_) hexp
  obtain ⟨T, L, hT, s, z, J, e, η, g, hz0, hzL, hJ, hη, hinc, hReq⟩ := hstep t ht w
  have hdec := (rl T L hT hv s z J e η g hJ hη hinc).2.2.2 τ hτ
  rw [hz0, hzL, hReq] at hdec
  exact hdec.2.1

/-- Non-vacuous concrete `Row64` zero-metadata dual-endpoint tightening witness (`T = 4`, logits
`[0, 0, 0, -1]` enclosed in loose post-RoPE box `[-10, 0]`):
`a_raw = 39 / 4`, yet `aEff = 3 / 4 ≤ 63 / 64`, restoring the exact unit first-order Boltzmann
slope `b64 = 1` versus Module `#63`'s `beta (2 * 39 / 4) = 2 / 39` (`19.5×` gain recovery with
zero new metadata). -/
theorem row64TighteningWitness (hd : 0 < d) :
    ∃ s : Row64 d 4, range 4 ∈ s.r.a.cells ∧
      avg s.r.a (range 4) - s.r.a.lo (range 4) = 39 / 4 ∧
      aEff s (range 4) = 3 / 4 ∧
      s.r.b (range 4) = 2 / 39 ∧
      b64 s (range 4) = 1 ∧
      s.r.b (range 4) < b64 s (range 4) := by
  let q : RVec d := fun x => if x = ⟨0, hd⟩ then 1 else 0
  let k : Stream d := fun i _ => if i = 3 then (-1 : ℝ) else 0
  have eq (i) : dot q (k i) = if i = 3 then (-1 : ℝ) else 0 := by
    simp [dot, q, k]
  have co : Cover {range 4} (range 4) 1 := by
    constructor <;> simp
  let a : DenseAttentionBridge.Row d 4 :=
    ⟨1, {range 4}, co, q, k, fun _ => 1, fun _ => -10, fun _ => 10, by
      intro u _ i _
      simp only [eq]
      split <;> norm_num⟩
  have e0 : raw a 0 = 0 := eq 0
  have e1 : raw a 1 = 0 := eq 1
  have e2 : raw a 2 = 0 := eq 2
  have e3 : raw a 3 = -1 := eq 3
  have hm : avg a (range 4) = -1 / 4 := by
    norm_num [WideCellVarianceCert.avg, meanLogit, sum_range_succ, e0, e1, e2, e3]
  have hv : varianceOn a (range 4) = 3 / 16 := by
    norm_num [varianceOn, meanLogit, hm, sum_range_succ, e0, e1, e2, e3]
  have hcorr : corrOn a (range 4) ≤ 1 := by
    rw [corrOn, hm, meanLogit, sum_range_succ, sum_range_succ, sum_range_succ, sum_range_succ]
    simp only [range_zero, sum_empty, zero_add, e0, e1, e2, e3, card_range]
    push_cast
    have h1 : exp (0 - (-1 / 4 : ℝ)) ≤ exp 1 := exp_le_exp.mpr (by norm_num)
    have h2 : exp (-1 - (-1 / 4 : ℝ)) ≤ exp 1 := exp_le_exp.mpr (by norm_num)
    rw [log_le_iff_le_exp (by positivity)]
    linarith
  have hb63 : beta (2 * (39 / 4 : ℝ)) = 2 / 39 := by
    rw [beta, max_eq_right (by norm_num : (1 : ℝ) ≤ 2 * (39 / 4))]
    norm_num
  let r : WideRow d 4 :=
    ⟨a, fun _ => 0, fun _ => 3 / 16, fun _ => 1, fun _ => 2 / 39, 1,
      by intro _ _; norm_num [a],
      zero_le_one,
      by
        intro u hu
        obtain rfl := mem_singleton.mp (show u ∈ ({range 4} : Cells) from hu)
        exact ⟨hv.le, hcorr⟩,
      by
        intro u hu
        obtain rfl := mem_singleton.mp (show u ∈ ({range 4} : Cells) from hu)
        rw [hm]
        refine ⟨le_rfl, by norm_num, by norm_num, by norm_num, ?_⟩
        change (2 / 39 : ℝ) * (-1 / 4 - (-10)) ≤ 1 / 2
        norm_num⟩
  let s : Row64 d 4 :=
    ⟨r, fun _ => 3 / 16, by
      intro u hu
      obtain rfl := mem_singleton.mp (show u ∈ ({range 4} : Cells) from hu)
      exact hv.le⟩
  have haraw : avg s.r.a (range 4) - s.r.a.lo (range 4) = 39 / 4 := by
    change avg a (range 4) - (-10) = 39 / 4
    rw [hm]; norm_num
  have haeff : aEff s (range 4) = 3 / 4 := by
    unfold aEff
    change min (min (avg a (range 4) - (-10)) (((range 4).card - 1 : ℝ) * (10 - (avg a (range 4) - (-10)))))
      (√(((range 4).card - 1 : ℝ) * (3 / 16))) = 3 / 4
    rw [hm, card_range]
    have hrt : √((4 - 1 : ℝ) * (3 / 16)) = 3 / 4 := by
      rw [show (4 - 1 : ℝ) * (3 / 16) = (3 / 4) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    rw [show ((4 : ℕ) : ℝ) = (4 : ℝ) by norm_num, hrt]
    norm_num
  have hb64 : b64 s (range 4) = 1 := by
    unfold b64
    rw [policyLedger64, haeff]
    norm_num [betaDelta, beta]
  exact ⟨s, mem_singleton_self _, haraw, haeff, rfl, hb64, by rw [hb64]; change (2 / 39 : ℝ) < 1; norm_num⟩

/-- Non-vacuous concrete `w = 700` wide-cell `Row64` witness wrapping Module `#63`'s
`wideExampleZeroSlack`: exposes zero wide-cell slack `s.r.C (range 2) = 0` and proves
`b64 s (range 2) / s.r.b (range 2) = 63 / 32` (`1.96875×` exact `C_g` tilt recovery on a
`w = 700` zero-slack wide cell). -/
theorem row64Wide700Witness (hd : 0 < d) :
    ∃ s : Row64 d 2, range 2 ∈ s.r.a.cells ∧
      s.r.C (range 2) = 0 ∧
      s.r.a.width (range 2) = 700 ∧
      aEff s (range 2) = 350 ∧
      s.r.b (range 2) = beta 700 ∧
      b64 s (range 2) / s.r.b (range 2) = 63 / 32 := by
  let q : RVec d := fun x => if x = ⟨0, hd⟩ then 1 else 0
  let k : Stream d := fun i _ => if i = 0 then -350 else 350
  have eq (i) : dot q (k i) = if i = 0 then -350 else 350 := by simp [dot, q, k]
  have co : Cover {range 2} (range 2) 1 := by constructor <;> simp
  let a : DenseAttentionBridge.Row d 2 :=
    ⟨1, {range 2}, co, q, k, fun i => if i = 0 then -1 else 1, fun _ => -350, fun _ => 700, by
      intro u _ i _
      simp only [eq]; split <;> norm_num⟩
  have e0 : raw a 0 = -350 := eq 0
  have e1 : raw a 1 = 350 := eq 1
  have hm : avg a (range 2) = 0 := by norm_num [WideCellVarianceCert.avg, meanLogit, sum_range_succ, e0, e1]
  have hv : varianceOn a (range 2) = 122500 := by
    norm_num [varianceOn, meanLogit, hm, sum_range_succ, e0, e1]
  have hcorr : corrOn a (range 2) ≤ 350 := by
    rw [corrOn, hm, meanLogit, sum_range_succ, sum_range_succ]
    simp only [range_zero, sum_empty, zero_add, sub_zero, e0, e1, card_range]
    push_cast
    have l := exp_le_exp.mpr (show (-350 : ℝ) ≤ 350 by norm_num)
    rw [log_le_iff_le_exp (by positivity)]
    linarith
  let r700 : WideRow d 2 :=
    ⟨a, fun _ => 0, fun _ => 122500, fun _ => 350, fun _ => beta 700, 1,
      by intro i _; change |if i = 0 then (-1 : ℝ) else 1| ≤ 1; split <;> norm_num,
      zero_le_one,
      by intro u hu; obtain rfl := mem_singleton.mp (show u ∈ ({range 2} : Cells) from hu); exact ⟨hv.le, hcorr⟩,
      by
        intro u hu
        obtain rfl := mem_singleton.mp (show u ∈ ({range 2} : Cells) from hu)
        rw [hm]
        have hb := guardedBeta 350
        have h700 : (2 : ℝ) * 350 = 700 := by norm_num
        rw [h700] at hb
        refine ⟨le_rfl, by norm_num, by norm_num, hb.1.le, ?_⟩
        linarith [hb.2.2.1]⟩
  let s700 : Row64 d 2 :=
    ⟨r700, fun _ => 122500, by
      intro u hu; obtain rfl := mem_singleton.mp (show u ∈ ({range 2} : Cells) from hu); exact hv.le⟩
  have haeff : aEff s700 (range 2) = 350 := by
    unfold aEff
    change min (min (avg a (range 2) - (-350)) (((range 2).card - 1 : ℝ) * (700 - (avg a (range 2) - (-350)))))
      (√(((range 2).card - 1 : ℝ) * 122500)) = 350
    rw [hm, card_range]
    have hrt : √((2 - 1 : ℝ) * 122500) = 350 := by
      rw [show (2 - 1 : ℝ) * 122500 = 350 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    rw [show ((2 : ℕ) : ℝ) = (2 : ℝ) by norm_num, hrt]
    norm_num
  have hgain : b64 s700 (range 2) / s700.r.b (range 2) = 63 / 32 := by
    unfold b64
    rw [haeff, policyLedger64]
    change betaDelta ((1 : ℕ) / (64 : ℕ)) 350 / beta 700 = 63 / 32
    norm_num [betaDelta, beta]
  exact ⟨s700, mem_singleton_self _, rfl, rfl, haeff, rfl, hgain⟩

end
end Chord.V80.RoPEEnvelopeAndTiltCert
