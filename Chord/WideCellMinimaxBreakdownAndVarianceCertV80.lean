-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.BridgeTailTighteningV80
import Chord.AttentionAccuracyAndScalingLawV80

/-!
# Chord v8.0 Module #63 — Wide-Cell Minimax Breakdown, Multi-Subtree Starvation, RoPE Blindness & Variance/Convex-Tilt Certificates

Exact-real, combinatorial, geometric, and Unified Hub-space (`HubSpec`) formalization of:
1. **Theoretical Miss #1 (Dual Breakdown of Uncalibrated Minimax `m_eff` at Large Width `w`):**
   - Exact cell normalizer identity `normalizer`, shift-invariant drift `delta`, sharp finite-width
     two-sided sandwich `deltaRange`, endpoint Jensen violation `endpoint`, strict midpoint
     positivity `midpointPos`, exact two-zero-crossing theorem `twoZeroCrossings`, strict `w = 700`
     witness `witness700` (`307/100 < delta 700 (1/2)`), divergence laws `driftUp`/`driftDown`,
     `closedCellDrowning`, and `evenSmallSlackPenalty` (proving strict closed-mass inflation under
     uniform positive logit slack, providing a mathematical mechanism consistent with the
     empirically observed `32K` `cap05` degradation).
2. **Theoretical Miss #2 (Depth-Induced Multi-Subtree Beam Starvation, RoPE Blindness & Tight `1M` Capacity):**
   - Exact quota collapse `quotaCollapse`, starvation lower bound `starve`, multi-subtree pruning
     `multiSubtreeStarvation`, guarded survival `guardedRank`, `guard`/`notAtLeaf`, subquadratic
     preservation `guardedSubquadratic`, 4D quarter-turn RoPE witness `ropeQuarterTurnWitness`
     (`0 < 2 * √2 < 4`), `Ω(√d)` RoPE AABB inflation `ropeBoxOmegaSqrtD`, high-level RoPE
     blindness witness `ropeBlindnessWitness`, and exact `1M`-context Triton `K1` capacity theorem
     `k1Capacity1MExact` (`71` closed slots / `71` candidates at `L = 16, b = 4`, vs `56` at `128K`).
3. **Exact Associative `O(D)` Chan Variance Merge & Finite-Population Moment Bounds:**
   - Exact Chan parallel merge (`chanScalarMerge`, `chanIsotropicMerge`, `chanDiagonalMerge`),
     deterministic score-variance bounds (`isotropicVarBound`, `minkowskiDiagVarBound`,
     `bhatiaDavis`), finite-population Samuelson tightening (`samuelson`, `samuelsonUpperTight`),
     and the sharp finite-population outlier counterexample `varianceOneExplosion` (`n = 2048,
     Var = 1 -> logMeanExp > 37`).
4. **Zero-Slack Surrogate `m_cert`, Strictly Positive Convex Tilt `beta_u` & Phase 2B Radial Clipping:**
   - `boost`, `boostBox`, `centerOptimal`, `massScore`, `massBox`, `massScoreZeroSlack`, `oddsCap`,
     `beta`, `betaSafe`, `tiltPositive`, `guardedBeta` (`w_i ≥ 1/2 > 0` everywhere),
     `convexTiltEqCrossMoment`, `convexTiltNormBound`, `orthogonalProjNormSq`,
     `radialClip`/`radialClipNormLe`/`radialClipNonexpansive` (metric-projection non-expansiveness),
     and `projResidualCert`.
5. **WideRow Certificates, Stochastic Decoding Composition & 7-Architecture `HubSpec` Bridge:**
   - `WideRow`, `score`, `expScore`, `emittedMass`, `emittedNumerator`, `cellLogMassCert`,
     `tokenBound`, `wideBound`, `WideLaw`, `sevenWideCellVarianceBridge` (transitively across all 7
     architectures in `DenseAttentionBridge.family`), `wideStochasticHorizon`, `familyLive`,
     `wideExample`, `wideExampleNarrowProd`, `wideExampleZeroSlack`, and the kernel-extractable
     coupled policy ledger `policyTuple`/`policyLedger`/`policyCertCoupling`.
-/

namespace Chord.V80.WideCellVarianceCert
noncomputable section

open Chord Chord.V67 Chord.V70 Chord.V73 Chord.V73.UnifiedRep Chord.V73.GroupedPaged.Subquadratic
open Finset Real Filter Asymptotics ParetoHub ExecutableHub AdaptiveRetrieval
open DenseAttentionBridge BridgeTailTightening AttentionAccuracyAndScalingLaw NativeMTPKernel
open DenseAttentionBridge renaming slope → sec

/-! ## §1. Theoretical Miss #1 — Dual Breakdown of Uncalibrated Minimax `m_eff` -/

/-- Shift-normalized minimax cell logit drift `fitted 0 w (t * w) - t * w` at skew `t`. -/
def delta (w t : ℝ) : ℝ := fitted 0 w (t * w) - t * w

/-- Leading finite-width asymptotic profile `(1/2 - t) * w + log w / 2 + log t + 1/2`. -/
def base (w t : ℝ) : ℝ := (1 / 2 - t) * w + log w / 2 + log t + 1 / 2

/-- Common-shift invariance of `fitted l w (l + t * w) - (l + t * w)`. -/
theorem shift (l w t : ℝ) : fitted l w (l + t * w) - (l + t * w) = delta w t := by
  simp only [delta, fitted, add_sub_cancel_left, sub_zero]
  ring

/-- Exact closed-cell normalizer identity: `DenseAttentionBridge.moment` with unit values equals
`|u| * exp (fitted l w bar_x)`. -/
theorem normalizer {d : ℕ} (u : Cell) (q : RVec d) (k : Stream d) (l w : ℝ)
    (hu : u.Nonempty) (hw : 0 ≤ w) (hl : ∀ i ∈ u, l ≤ dot q (k i)) :
    moment u q k (fun _ => 1) l w =
      (u.card : ℝ) * exp (fitted l w (meanLogit (fun i => dot q (k i)) u)) := by
  have hn : 0 < (u.card : ℝ) := by exact_mod_cast hu.card_pos
  have hm : l ≤ meanLogit (fun i => dot q (k i)) u := by
    rw [meanLogit, le_div_iff₀ hn]
    simpa [mul_comm] using sum_le_sum hl
  have hs : 0 < sec w := by
    rcases hw.eq_or_lt with e | e
    · simp [← e, sec]
    · simp only [sec, ite_eq_right e.ne']
      exact div_pos (by linarith [add_one_le_exp w]) e
  rw [momentEq u q k _ l w hl hw, fitted, exp_add,
    exp_log (by have := sub_nonneg.mpr hm; positivity)]
  have hp (i : ℕ) (hi : i ∈ u) :
      exp (fitted l w (dot q (k i))) * 1 =
        exp (l - DenseAttentionBridge.gap w / 2) * (1 + sec w * (dot q (k i) - l)) := by
    rw [fitted, exp_add, exp_log (by have := sub_nonneg.mpr (hl i hi); positivity), mul_one]
  rw [sum_congr rfl hp, ← mul_sum, sum_add_distrib, ← mul_sum, sum_sub_distrib, meanLogit]
  simp only [sum_const, nsmul_eq_mul]
  field_simp

/-- Sharp non-asymptotic two-sided sandwich on `delta w t` for all `w > 0` and `t ∈ (0, 1]`. -/
theorem deltaRange {w t : ℝ} (hw : 0 < w) (ht : 0 < t) (ht1 : t ≤ 1) :
    base w t - 1 / sec w / 2 ≤ delta w t ∧
      delta w t ≤ base w t + 1 / (t * (exp w - 1)) := by
  have hs : 0 < sec w := by
    simp only [sec, ite_eq_right hw.ne']
    exact div_pos (by linarith [add_one_le_exp w]) hw
  have es : sec w * w = exp w - 1 := by
    simp only [sec, ite_eq_right hw.ne', div_mul_cancel₀ _ hw.ne']
  have hsw : log (sec w) + log w ≤ w := by
    rw [← log_mul hs.ne' hw.ne']
    simpa using log_le_log (mul_pos hs hw) (show sec w * w ≤ exp w by linarith)
  have hl : log t + w ≤ log (1 + sec w * (t * w)) := by
    have hl' := log_le_log (mul_pos ht (exp_pos w))
      (show t * exp w ≤ 1 + sec w * (t * w) by linarith [congrArg (fun x => t * x) es])
    rw [log_mul ht.ne' (exp_pos w).ne', log_exp] at hl'
    exact hl'
  have hp : 0 < sec w * (t * w) := by positivity
  have hc := log_le_sub_one_of_pos (show 0 < (1 + sec w * (t * w)) / (sec w * (t * w)) by positivity)
  rw [log_div (by positivity) hp.ne', log_mul hs.ne' (mul_pos ht hw).ne',
    log_mul ht.ne' hw.ne', add_div, div_self hp.ne'] at hc
  rw [show t * (exp w - 1) = sec w * (t * w) by rw [← es]; ring]
  simp only [delta, fitted, sub_zero, DenseAttentionBridge.gap, base]
  have hi : 0 < 1 / sec w := by positivity
  constructor <;> linarith

/-- Strict Jensen lower-bound violation at the right endpoint `t = 1` for every `w > 0`. -/
theorem endpoint {w : ℝ} (hw : 0 < w) :
    delta w 1 = -DenseAttentionBridge.gap w / 2 ∧ delta w 1 < 0 := by
  have e : delta w 1 = -DenseAttentionBridge.gap w / 2 := by
    simp only [delta, fitted, one_mul, sub_zero, sec, ite_eq_right hw.ne',
      div_mul_cancel₀ _ hw.ne', add_sub_cancel, log_exp]
    ring
  have hp : 0 < DenseAttentionBridge.gap w := by
    have hl := gapStrict (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hw.le) hw
    simpa [show DenseAttentionBridge.gap 0 = 0 by simp [DenseAttentionBridge.gap, sec]] using hl
  exact ⟨e, by linarith⟩

/-- Strict Jensen lower-bound violation also at the left endpoint `t = 0` for every `w > 0`. -/
theorem leftEndpoint {w : ℝ} (hw : 0 < w) :
    delta w 0 = -DenseAttentionBridge.gap w / 2 ∧ delta w 0 < 0 := by
  have e : delta w 0 = -DenseAttentionBridge.gap w / 2 := by
    simp [delta, fitted]
    ring
  exact ⟨e, (endpoint hw).1 ▸ (endpoint hw).2 |> fun h => by linarith⟩

private theorem half_exp_ineq {t : ℝ} (ht : 0 < t) :
    (1 - t) * exp t < (1 + t) * exp (-t) := by
  let g : ℝ → ℝ := fun x => (1 + x) * exp (-x) - (1 - x) * exp x
  have hderiv : ∀ x ∈ Set.Icc (0 : ℝ) t,
      HasDerivAt g (x * (exp x - exp (-x))) x := by
    intro x _
    have h1 : HasDerivAt (fun x : ℝ => (1 + x) * exp (-x))
        (1 * exp (-x) + (1 + x) * (exp (-x) * (-1))) x := by
      have ha : HasDerivAt (fun x : ℝ => (1 : ℝ) + x) 1 x :=
        (hasDerivAt_id x).const_add (1 : ℝ)
      have hb : HasDerivAt (fun x : ℝ => exp (-x)) (exp (-x) * (-1)) x :=
        (hasDerivAt_neg x).exp
      exact ha.fun_mul hb
    have h2 : HasDerivAt (fun x : ℝ => (1 - x) * exp x)
        ((-1) * exp x + (1 - x) * exp x) x := by
      have ha : HasDerivAt (fun x : ℝ => (1 : ℝ) - x) (-1) x :=
        (hasDerivAt_id x).const_sub (1 : ℝ)
      exact ha.fun_mul (Real.hasDerivAt_exp x)
    convert h1.fun_sub h2 using 1
    ring
  have hmono : StrictMonoOn g (Set.Icc 0 t) := by
    apply strictMonoOn_of_deriv_pos (convex_Icc 0 t)
    · intro x hx
      exact (hderiv x hx).continuousAt.continuousWithinAt
    · intro x hx
      rw [interior_Icc] at hx
      rw [(hderiv x ⟨hx.1.le, hx.2.le⟩).deriv]
      have hexp : exp (-x) < exp x := exp_lt_exp.mpr (by linarith [hx.1])
      exact mul_pos hx.1 (sub_pos.mpr hexp)
  have hlt := hmono (Set.left_mem_Icc.mpr ht.le) (Set.right_mem_Icc.mpr ht.le) ht
  have hg0 : g 0 = 0 := by simp [g]
  rw [hg0] at hlt
  linarith

private theorem delta_strictConcaveOn {w : ℝ} (hw : 0 < w) :
    StrictConcaveOn ℝ (Set.Icc (0 : ℝ) 1) (delta w) := by
  have he : 0 < exp w - 1 := by linarith [add_one_lt_exp hw.ne']
  have hsec : sec w * w = exp w - 1 := by
    simp only [sec, ite_eq_right hw.ne', div_mul_cancel₀ _ hw.ne']
  refine ⟨convex_Icc 0 1, ?_⟩
  intro x hx y hy hne a b ha hb hab
  have hpx : 0 < 1 + x * (exp w - 1) := by nlinarith [hx.1]
  have hpy : 0 < 1 + y * (exp w - 1) := by nlinarith [hy.1]
  have hne' : 1 + x * (exp w - 1) ≠ 1 + y * (exp w - 1) := by
    intro h
    apply hne
    have hmul : (x - y) * (exp w - 1) = 0 := by linarith
    rcases mul_eq_zero.mp hmul with hxy | h0
    · linarith
    · exact (he.ne' h0).elim
  have hlog := strictConcaveOn_log_Ioi.2 hpx hpy hne' ha hb hab
  have hlin : a * (1 + x * (exp w - 1)) + b * (1 + y * (exp w - 1)) =
      1 + (a * x + b * y) * (exp w - 1) := by
    nlinarith [hab]
  rw [smul_eq_mul, smul_eq_mul, smul_eq_mul, smul_eq_mul, hlin] at hlog
  have hrew (u : ℝ) : delta w u = log (1 + u * (exp w - 1)) - DenseAttentionBridge.gap w / 2 - u * w := by
    simp only [delta, fitted, sub_zero]
    rw [show sec w * (u * w) = u * (exp w - 1) by rw [← hsec]; ring]
    ring
  simp only [smul_eq_mul, hrew]
  have hgap : (a + b) * (DenseAttentionBridge.gap w / 2) = DenseAttentionBridge.gap w / 2 := by
    rw [hab, one_mul]
  have hxw : a * (x * w) + b * (y * w) = (a * x + b * y) * w := by ring
  linarith

/-- Strict midpoint positivity for EVERY `w > 0`: `0 < delta w (1/2)` (explaining why even
symmetric cells `theta = 1/2` suffer systematic upward logit inflation at every positive width). -/
theorem midpointPos {w : ℝ} (hw : 0 < w) : 0 < delta w (1 / 2) := by
  have he : 0 < exp w - 1 := by linarith [add_one_lt_exp hw.ne']
  have hsec : sec w * w = exp w - 1 := by
    simp only [sec, ite_eq_right hw.ne', div_mul_cancel₀ _ hw.ne']
  let uStar : ℝ := 1 / w - 1 / (exp w - 1)
  have hu0 : 0 < uStar := by
    unfold uStar
    rw [sub_pos, one_div_lt_one_div he hw]
    linarith [add_one_lt_exp hw.ne']
  have huHalf : uStar < 1 / 2 := by
    have hineq := half_exp_ineq (show 0 < w / 2 by positivity)
    have hmul := mul_lt_mul_of_pos_right hineq (show 0 < 2 * exp (w / 2) by positivity)
    have hL : (1 - w / 2) * exp (w / 2) * (2 * exp (w / 2)) = (2 - w) * exp w := by
      have hsq : exp (w / 2) * exp (w / 2) = exp w := by rw [← exp_add]; ring_nf
      calc
        (1 - w / 2) * exp (w / 2) * (2 * exp (w / 2)) =
            (2 - w) * (exp (w / 2) * exp (w / 2)) := by ring
        _ = (2 - w) * exp w := by rw [hsq]
    have hR : (1 + w / 2) * exp (-(w / 2)) * (2 * exp (w / 2)) = 2 + w := by
      have : exp (-(w / 2)) * exp (w / 2) = 1 := by rw [← exp_add, neg_add_cancel, exp_zero]
      calc
        (1 + w / 2) * exp (-(w / 2)) * (2 * exp (w / 2)) =
            (2 + w) * (exp (-(w / 2)) * exp (w / 2)) := by ring
        _ = 2 + w := by rw [this, mul_one]
    rw [hL, hR] at hmul
    unfold uStar
    rw [div_sub_div _ _ hw.ne' he.ne', div_lt_div_iff₀ (mul_pos hw he) zero_lt_two]
    linarith
  have hu1 : uStar < 1 := by linarith
  have h1u0 : 0 < 1 - uStar := by linarith
  have h1u1 : 1 - uStar < 1 := by linarith
  have hfu : delta w uStar = DenseAttentionBridge.gap w / 2 := by
    have harg : 1 + sec w * (uStar * w) = sec w := by
      rw [show sec w * (uStar * w) = uStar * (exp w - 1) by rw [← hsec]; ring]
      unfold uStar
      simp only [sec, ite_eq_right hw.ne']
      field_simp [hw.ne', he.ne']
      ring
    have hu_eq : uStar * w = 1 - 1 / sec w := by
      unfold uStar
      simp only [sec, ite_eq_right hw.ne']
      field_simp [hw.ne', he.ne']
    simp only [delta, fitted, sub_zero, DenseAttentionBridge.gap]
    rw [harg, hu_eq]
    ring
  have hf1u : -DenseAttentionBridge.gap w / 2 < delta w (1 - uStar) := by
    have hsc := (delta_strictConcaveOn hw).2
      (Set.left_mem_Icc.mpr zero_le_one) (Set.right_mem_Icc.mpr zero_le_one)
      zero_ne_one hu0 h1u0 (by ring)
    rw [smul_eq_mul, smul_eq_mul, smul_eq_mul, smul_eq_mul, mul_zero, zero_add, mul_one,
      (leftEndpoint hw).1, (endpoint hw).1] at hsc
    linarith
  have hmid := (delta_strictConcaveOn hw).2
    (show uStar ∈ Set.Icc (0 : ℝ) 1 from ⟨hu0.le, hu1.le⟩)
    (show 1 - uStar ∈ Set.Icc (0 : ℝ) 1 from ⟨h1u0.le, h1u1.le⟩)
    (by linarith) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
  have hhalf : (1 / 2 : ℝ) • uStar + (1 / 2 : ℝ) • (1 - uStar) = 1 / 2 := by
    simp only [smul_eq_mul]; ring
  rw [hhalf, smul_eq_mul, smul_eq_mul, hfu] at hmid
  linarith

/-- Exact two-zero-crossing theorem for every `w > 0`: `delta w` vanishes at unique roots
`t₁ ∈ (0, 1/2)` and `t₂ ∈ (1/2, 1)`, is strictly positive (phantom inflation) on `(t₁, t₂)`, and
is strictly negative (Jensen lower-bound violation) on `[0, t₁) ∪ (t₂, 1]`. -/
theorem twoZeroCrossings {w : ℝ} (hw : 0 < w) :
    ∃ t₁ t₂ : ℝ, 0 < t₁ ∧ t₁ < 1 / 2 ∧ 1 / 2 < t₂ ∧ t₂ < 1 ∧
      delta w t₁ = 0 ∧ delta w t₂ = 0 ∧
      (∀ t ∈ Set.Ioo t₁ t₂, 0 < delta w t) ∧
      (∀ t ∈ Set.Ico 0 t₁, delta w t < 0) ∧
      (∀ t ∈ Set.Ioc t₂ 1, delta w t < 0) := by
  have he : 0 < exp w - 1 := by linarith [add_one_lt_exp hw.ne']
  have hsec : sec w * w = exp w - 1 := by
    simp only [sec, ite_eq_right hw.ne', div_mul_cancel₀ _ hw.ne']
  have hcont : ContinuousOn (delta w) (Set.Icc 0 1) := by
    have hrew : ∀ t, delta w t = log (1 + t * (exp w - 1)) - DenseAttentionBridge.gap w / 2 - t * w := by
      intro t
      simp only [delta, fitted, sub_zero]
      rw [show sec w * (t * w) = t * (exp w - 1) by rw [← hsec]; ring]
      ring
    have hfn : delta w = fun t => log (1 + t * (exp w - 1)) - DenseAttentionBridge.gap w / 2 - t * w :=
      funext hrew
    rw [hfn]
    refine ((ContinuousOn.log ?_ ?_).sub continuousOn_const).sub (continuousOn_id.mul continuousOn_const)
    · exact continuousOn_const.add (continuousOn_id.mul continuousOn_const)
    · intro t ht
      have : 0 < 1 + t * (exp w - 1) := by nlinarith [ht.1]
      exact this.ne'
  have h0 : delta w 0 < 0 := (leftEndpoint hw).2
  have hm : 0 < delta w (1 / 2) := midpointPos hw
  have h1 : delta w 1 < 0 := (endpoint hw).2
  have hI1 : ContinuousOn (delta w) (Set.Icc 0 (1 / 2)) :=
    hcont.mono (Set.Icc_subset_Icc_right (by norm_num))
  have hI2 : ContinuousOn (delta w) (Set.Icc (1 / 2) 1) :=
    hcont.mono (Set.Icc_subset_Icc_left (by norm_num))
  obtain ⟨t₁, ht₁_mem, ht₁_eq⟩ := intermediate_value_Icc (by norm_num : (0 : ℝ) ≤ 1 / 2) hI1
    ⟨h0.le, hm.le⟩
  obtain ⟨t₂, ht₂_mem, ht₂_eq⟩ := intermediate_value_Icc' (by norm_num : (1 / 2 : ℝ) ≤ 1) hI2
    ⟨h1.le, hm.le⟩
  have ht₁_pos : 0 < t₁ := lt_of_le_of_ne ht₁_mem.1 (by rintro rfl; linarith)
  have ht₁_lt : t₁ < 1 / 2 := lt_of_le_of_ne ht₁_mem.2 (by rintro rfl; linarith)
  have ht₂_gt : 1 / 2 < t₂ := lt_of_le_of_ne ht₂_mem.1 (by rintro rfl; linarith)
  have ht₂_lt : t₂ < 1 := lt_of_le_of_ne ht₂_mem.2 (by rintro rfl; linarith)
  have hsc := delta_strictConcaveOn hw
  have hbetween : ∀ {a b c : ℝ}, a ∈ Set.Icc (0 : ℝ) 1 → c ∈ Set.Icc (0 : ℝ) 1 →
      a < b → b < c → 0 ≤ delta w a → 0 ≤ delta w c → 0 < delta w b := by
    intro a b c ha hc hab hbc hda hdc
    have hca : 0 < c - a := by linarith
    let α := (c - b) / (c - a)
    let β := (b - a) / (c - a)
    have hα : 0 < α := div_pos (by linarith) hca
    have hβ : 0 < β := div_pos (by linarith) hca
    have hsum : α + β = 1 := by unfold α β; field_simp [hca.ne']; ring
    have hcomb : α • a + β • c = b := by
      simp only [smul_eq_mul, α, β]; field_simp [hca.ne']; ring
    have hstrict := hsc.2 ha hc (by linarith) hα hβ hsum
    rw [hcomb, smul_eq_mul, smul_eq_mul] at hstrict
    nlinarith
  refine ⟨t₁, t₂, ht₁_pos, ht₁_lt, ht₂_gt, ht₂_lt, ht₁_eq, ht₂_eq, ?_, ?_, ?_⟩
  · intro t ht
    exact hbetween ⟨ht₁_pos.le, by linarith⟩ ⟨by linarith, ht₂_lt.le⟩ ht.1 ht.2 ht₁_eq.ge ht₂_eq.ge
  · intro t ht
    by_contra hge
    push Not at hge
    have := hbetween ⟨ht.1, by linarith [ht.2]⟩ ⟨by norm_num, by norm_num⟩ ht.2 ht₁_lt hge hm.le
    linarith
  · intro t ht
    by_contra hge
    push Not at hge
    have := hbetween ⟨by norm_num, by norm_num⟩ ⟨by linarith [ht.1], ht.2⟩ ht₂_gt ht.1 hm.le hge
    linarith

/-- Strict numerical witness at live L4 `8K` width `w = 700` and symmetric skew `t = 1/2`:
`delta 700 (1/2) > 3.07` (`> 21×` the Jensen baseline `n * exp bar_x` even at zero skew). -/
theorem witness700 : (307 : ℝ) / 100 < delta 700 (1 / 2) := by
  have h1 : 1000000 < exp 700 := by
    have e : exp 20 = exp 1 ^ 20 := by rw [← exp_nat_mul]; norm_num
    have hh : (2 : ℝ) ^ 20 < exp 1 ^ 20 := by
      gcongr
      linarith [add_one_lt_exp (by norm_num : (1 : ℝ) ≠ 0)]
    rw [← e] at hh
    have he : exp 20 < exp 700 := exp_lt_exp.mpr (by norm_num)
    linarith
  have h2 : 1 / sec 700 < (1 : ℝ) / 1000 := by
    simp only [sec, ite_eq_right (by norm_num : (700 : ℝ) ≠ 0)]
    have hh : 0 < exp 700 - 1 := by linarith
    rw [div_lt_div_iff₀ (div_pos hh (by norm_num)) (by norm_num)]
    linarith
  have h3 : 5.145 < log (175 : ℝ) := by
    apply (lt_log_iff_exp_lt (by norm_num : (0 : ℝ) < 175)).mpr
    rw [show (5.145 : ℝ) = (5 : ℕ) * 1 + 0.145 by norm_num, exp_add, exp_nat_mul]
    have he : exp 1 ≤ 2.72 := by
      have e := exp_bound (by norm_num : |(1 : ℝ)| ≤ 1) (by norm_num : 0 < 6)
      norm_num [sum_range_succ, Nat.factorial] at e
      linarith [(abs_le.mp e).2]
    have he' := exp_bound_div_one_sub_of_interval (by norm_num : (0 : ℝ) ≤ 0.145) (by norm_num)
    exact lt_of_le_of_lt
      (mul_le_mul (pow_le_pow_left₀ (exp_pos _).le he 5) he' (exp_pos _).le (by positivity))
      (by norm_num)
  rw [show (175 : ℝ) = 700 * (1 / 2 * (1 / 2)) by norm_num, log_mul (by norm_num) (by norm_num),
    log_mul (by norm_num) (by norm_num)] at h3
  have lo := (deltaRange (by norm_num : 0 < (700 : ℝ)) (by norm_num : 0 < (1 : ℝ) / 2) (by norm_num)).1
  unfold base at lo
  linarith

/-- Unbounded upward divergence of `delta w t` as `w → ∞` for every `t ∈ (0, 1/2]`. -/
theorem driftUp {t : ℝ} (ht : 0 < t) (hs : t ≤ 1 / 2) :
    Tendsto (fun w => delta w t) atTop atTop := by
  refine tendsto_atTop.2 fun b => ?_
  filter_upwards [eventually_ge_atTop (exp (2 * (b - log t)))] with w hw
  have hp := (exp_pos _).trans_le hw
  have hl := log_le_log (exp_pos _) hw
  rw [log_exp] at hl
  have h : 1 ≤ sec w := by
    rw [sec, ite_eq_right hp.ne', le_div_iff₀ hp]
    linarith [add_one_le_exp w]
  have hc := (div_le_one (by linarith : 0 < sec w)).mpr h
  have hm := mul_nonneg (sub_nonneg.mpr hs) hp.le
  have low := (deltaRange hp ht (by linarith)).1
  unfold base at low
  linarith

/-- Unbounded downward divergence (linear Jensen violation) of `delta w t` for every `t ∈ (1/2, 1]`. -/
theorem driftDown {t : ℝ} (ht : 1 / 2 < t) (hs : t ≤ 1) :
    Tendsto (fun w => delta w t) atTop atBot := by
  let c := t - 1 / 2
  have hc : 0 < c := by unfold c; linarith
  refine tendsto_atBot.2 fun b => ?_
  filter_upwards [eventually_ge_atTop (2 : ℝ),
    eventually_ge_atTop ((2 - log c + 2 * log t - 2 * b) / c)] with w hw hw'
  have hm := (div_le_iff₀ hc).mp hw'
  have hp : 0 < w := by linarith
  have hl := log_le_sub_one_of_pos (mul_pos hc hp)
  rw [log_mul hc.ne' hp.ne'] at hl
  have hd : 1 ≤ t * (exp w - 1) := by
    nlinarith [add_one_le_exp w]
  have hi := (div_le_one (by linarith : 0 < t * (exp w - 1))).mpr hd
  have up := (deltaRange hp (by linarith : 0 < t) hs).2
  unfold base at up
  unfold c at hm hl
  linarith

/-- Closed-cell softmax drowning theorem: even when an opened needle `sStar` strictly dominates
every actual key in a closed cell of mean `m` and size `n ≥ 1`, under uncalibrated minimax
`fitted (m - t * w) w m` with `t ∈ (0, 1/2]`, the closed-cell softmax weight exceeds `1 - ε`
(and the needle weight drops below `ε`) for all sufficiently large enclosure width `w`. -/
theorem closedCellDrowning {n : ℕ} (hn : 0 < n) (sStar m t ε : ℝ)
    (ht : 0 < t) (hs : t ≤ 1 / 2) (hε : 0 < ε) :
    ∀ᶠ w in atTop,
      let meff := fitted (m - t * w) w m
      let pClosed := ((n : ℝ) * exp meff) / (exp sStar + (n : ℝ) * exp meff)
      1 - ε < pClosed ∧ exp sStar / (exp sStar + (n : ℝ) * exp meff) < ε := by
  have hn_pos : (0 : ℝ) < n := by exact_mod_cast hn
  let thresh : ℝ := sStar - m + log (1 / ε)
  have hdrift := (tendsto_atTop.1 (driftUp ht hs)) (thresh + 1)
  filter_upwards [hdrift] with w hw
  intro meff pClosed
  have hmeff : meff = m + delta w t := by
    have hsh := shift (m - t * w) w t
    have : m - t * w + t * w = m := by ring
    rw [this] at hsh
    linarith [hsh]
  have hden : 0 < exp sStar + (n : ℝ) * exp meff := by positivity
  have hgt : sStar + log (1 / ε) < meff := by
    unfold thresh at hw
    linarith
  have hexp_gt : exp sStar * (1 / ε) < exp meff := by
    have := exp_lt_exp.mpr hgt
    rwa [exp_add, exp_log (one_div_pos.mpr hε)] at this
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hscale : exp sStar * (1 / ε) < (n : ℝ) * exp meff :=
    lt_of_lt_of_le hexp_gt (le_mul_of_one_le_left (exp_pos _).le hn1)
  have hneedle : exp sStar / (exp sStar + (n : ℝ) * exp meff) < ε := by
    rw [div_lt_iff₀ hden]
    have hmul : exp sStar < ε * ((n : ℝ) * exp meff) := by
      have := mul_lt_mul_of_pos_left hscale hε
      field_simp [hε.ne'] at this
      linarith
    nlinarith [exp_pos sStar]
  have hsum : exp sStar / (exp sStar + (n : ℝ) * exp meff) + pClosed = 1 := by
    unfold pClosed
    rw [← add_div, div_self hden.ne']
  exact ⟨by linarith, hneedle⟩

/-- Even-small-slack (`+c`) closed-mass inflation theorem: adding ANY uniform positive logit
slack `c > 0` to closed cells strictly multiplies closed-to-exact odds by `exp c` and raises
closed mass fraction `q₀` to `exp c * q₀ / ((1 - q₀) + exp c * q₀) > q₀`, with explicit
quantitative witness `164/100 < exp (1/2)` — providing a mathematical mechanism consistent with
the empirically observed `32K` `cap05` degradation (without unconditionally implying recall loss
for degenerate constant-value heads). -/
theorem evenSmallSlackPenalty {E C₀ c : ℝ} (hE : 0 < E) (hC : 0 < C₀) (hc : 0 < c) :
    let q₀ := C₀ / (E + C₀)
    let qC := (C₀ * exp c) / (E + C₀ * exp c)
    qC = (exp c * q₀) / ((1 - q₀) + exp c * q₀) ∧ q₀ < qC ∧
    (164 : ℝ) / 100 < exp (1 / 2) := by
  intro q₀ qC
  have hEC : 0 < E + C₀ := by linarith
  have hECc : 0 < E + C₀ * exp c := by positivity
  have h1q : 1 - q₀ = E / (E + C₀) := by
    unfold q₀
    field_simp [hEC.ne']
    ring
  have hform : qC = (exp c * q₀) / ((1 - q₀) + exp c * q₀) := by
    rw [h1q]
    unfold qC q₀
    field_simp [hEC.ne', hECc.ne']
  have hlt : q₀ < qC := by
    unfold q₀ qC
    rw [div_lt_div_iff₀ hEC hECc]
    have hexp : 1 < exp c := one_lt_exp_iff.mpr hc
    nlinarith [mul_pos hE hC]
  have h164 : (164 : ℝ) / 100 < exp (1 / 2) := by
    have hsum := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2) 4
    norm_num [sum_range_succ, Nat.factorial] at hsum
    linarith
  exact ⟨hform, hlt, h164⟩

/-! ## §2. Theoretical Miss #2 — Multi-Subtree Beam Starvation, RoPE Blindness & Tight `1M` Capacity -/

/-- Exact quota collapse threshold: for `B ≥ 1` and `j ≥ 1` with `B ≤ 2^j`, `quota B b j = b`. -/
theorem quotaCollapse {B b j : ℕ} (hB : 0 < B) (hj : 0 < j) (h : B ≤ 2 ^ j) :
    quota B b j = b := by
  have hlt : B - 1 < 2 ^ j := by omega
  simp [quota, hj.ne', hB.ne', Nat.div_eq_of_lt hlt]

/-- Stage starvation lower bound: any target set `A` loses at least `A.card - s.cap` cells under
top-`cap` frontier selection. -/
theorem starve {U : Cell → ℝ} {idn : Cell → ℕ} {s : AdaptiveRetrieval.Stage} (t : Top U idn s)
    (hinj : Set.InjOn idn (s.frontier : Set Cell)) (A : Cells) :
    A.card - s.cap ≤ (A \ s.selected).card := by
  have h := top_selected_card U idn s t hinj
  have hle : A.card ≤ (A \ s.selected).card + s.selected.card := card_le_card_sdiff_add_card
  omega

/-- Multi-subtree beam starvation theorem: at any internal level `j ≥ 1` with `B ≤ 2^j`, if
`M` relevant subtrees coexist in the frontier (`A.card = M`) and `b < M`, then top-`quota B b j`
selection strictly prunes at least `M - b ≥ 1` relevant subtrees. -/
theorem multiSubtreeStarvation {U : Cell → ℝ} {idn : Cell → ℕ} {s : AdaptiveRetrieval.Stage}
    {B b j M : ℕ} (hB : 0 < B) (hj : 0 < j) (hdepth : B ≤ 2 ^ j)
    (hcap : s.cap = quota B b j) (t : Top U idn s)
    (hinj : Set.InjOn idn (s.frontier : Set Cell)) {A : Cells} (hM : A.card = M) (hbM : b < M) :
    M - b ≤ (A \ s.selected).card ∧ 1 ≤ (A \ s.selected).card := by
  have hq : s.cap = b := hcap.trans (quotaCollapse hB hj hdepth)
  have hs := starve t hinj A
  rw [hM, hq] at hs
  exact ⟨hs, by omega⟩

/-- Guarded survival criterion under pure top-`cap` upper-bound selection (`Top U idn s`): if
target set `A ⊆ s.frontier` satisfies `A.card + rank0 (s.frontier \ A) U idn u ≤ s.cap`, then
`u ∈ s.selected` (for mixed-priority kernels reserving `⌈cap/2⌉` upper-bound slots, instantiate
with `s.cap` equal to that reserved retrieval quota). -/
theorem guardedRank {U : Cell → ℝ} {idn : Cell → ℕ} {s : AdaptiveRetrieval.Stage}
    (t : Top U idn s) {A : Cells} (hs : A ⊆ s.frontier) {u : Cell} (hu : u ∈ A)
    (hk : A.card + rank0 (s.frontier \ A) U idn u ≤ s.cap) : u ∈ s.selected := by
  classical
  refine (t u).mpr ⟨hs hu, ?_⟩
  let F := s.frontier
  let E := (F \ A).filter (fun v => ahead U idn v u)
  have h : F.filter (fun v => ahead U idn v u) ⊆ A.erase u ∪ E := by
    intro v hv
    obtain ⟨hv, he⟩ := mem_filter.mp hv
    by_cases hA : v ∈ A
    · have hne : v ≠ u := by rintro rfl; exact ahead_irrefl _ _ _ he
      exact mem_union_left _ (mem_erase.mpr ⟨hne, hA⟩)
    · exact mem_union_right _ (mem_filter.mpr ⟨mem_sdiff.mpr ⟨hv, hA⟩, he⟩)
  have hl := (card_le_card h).trans (card_union_le _ _)
  rw [card_erase_of_mem hu] at hl
  have hp := card_pos.mpr (show A.Nonempty from ⟨u, hu⟩)
  change (F.filter (fun v => ahead U idn v u)).card < _
  change A.card + E.card ≤ _ at hk
  omega

/-- Guarded beam schedule: keeps exact leaf opening budget `B` at `j = 0` while enforcing
internal beam floor `max b f` at every level `j ≥ 1` whenever `B ≥ 1` (and preserving the
no-opening policy `quota 0 _ _ = 0` when `B = 0`). -/
def guard (B b f j : ℕ) : ℕ := quota B (max b f) j

/-- Concrete verification that `guard` preserves leaf budget `B` while raising `lvl ≥ 5` beam
from `2` to `4`. -/
theorem notAtLeaf :
    quota 1 4 0 = 1 ∧ quota 32 2 4 = 3 ∧ quota 32 2 5 = 2 ∧
      guard 32 2 4 5 = 4 ∧ guard 32 2 4 0 = 32 := by decide

/-- Exact kernel-extractable guard schedule tuple `(quota 1 4 0, quota 32 2 4, quota 32 2 5,
guard 32 2 4 5, guard 32 2 4 0)`. -/
theorem guardLedger :
    (quota 1 4 0, quota 32 2 4, quota 32 2 5, guard 32 2 4 5, guard 32 2 4 0) =
      (1, 3, 2, 4, 32) := by decide

/-- Guarded beam `max b f` preserves exact two-sided `Θ(log T + B)` per-query and
`Θ(T * (log T + B))` prefill complexity, plus strict `o(T²)` subquadratic crossover. -/
theorem guardedSubquadratic (B : ℕ → ℕ) (b f k : ℕ) (hf : 1 ≤ f)
    (hB : ∀ᶠ t in atTop, B t ≤ pages (t / 2))
    (hBo : (fun t : ℕ => (B t : ℝ)) =o[atTop] (fun t => (t : ℝ))) :
    IsTheta atTop (fun t : ℕ => (rowUnits t (B t) (max b f) : ℝ))
      (fun t : ℕ => log t + B t) ∧
    IsTheta atTop (fun t : ℕ => (totalUnits t (B t) (max b f) k : ℝ))
      (fun t : ℕ => t * (log t + B t)) ∧
    (fun t : ℕ => (totalUnits t (B t) (max b f) k : ℝ)) =o[atTop] (fun t => (t : ℝ) * t) := by
  have hbf : 1 ≤ max b f := le_trans hf (le_max_right b f)
  have hr := rowAndTotal B (max b f) k hbf hB
  have he := eventuallyFaster B (max b f) k hbf hBo
  exact ⟨hr.1, hr.2, he.1⟩

/-- Constructive 4D quarter-turn RoPE phantom-support witness (Hilbert audited): for
`q = (1, 1, 1, 1)` and four quarter-turns of `k₀ = (1, 0, -1, 0)`, EVERY actual key score is `0`
(true support `0`), yet the minimal enclosing Euclidean ball upper bound is `2 * √2` and the
coordinatewise AABB upper bound is `4` (`0 < 2 * √2 < 4`). -/
theorem ropeQuarterTurnWitness :
    let q : AdaptiveRetrieval.Vec 4 := WithLp.toLp 2 ![1, 1, 1, 1]
    let k : ℕ → AdaptiveRetrieval.Vec 4 := fun s =>
      match s % 4 with
      | 0 => WithLp.toLp 2 ![1, 0, -1, 0]
      | 1 => WithLp.toLp 2 ![0, 1, 0, -1]
      | 2 => WithLp.toLp 2 ![-1, 0, 1, 0]
      | _ => WithLp.toLp 2 ![0, -1, 0, 1]
    let u : Cell := {0, 1, 2, 3}
    have hu : u.Nonempty := ⟨0, by decide⟩
    let b := boxOn k u hu
    let ball : Ball 4 := ⟨0, √2⟩
    (∀ i ∈ u, inner ℝ q (k i) = 0) ∧
    (∀ i ∈ u, ‖k i - ball.c‖ ≤ ball.r) ∧
    ballU q ball = 2 * √2 ∧
    boxU q b = 4 ∧
    (0 : ℝ) < ballU q ball ∧ ballU q ball < boxU q b := by
  intro q k u hu b ball
  have hinner : ∀ i ∈ u, inner ℝ q (k i) = 0 := by
    intro i hi
    simp only [u, mem_insert, mem_singleton] at hi
    rcases hi with rfl | rfl | rfl | rfl <;>
      (rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct];
       simp [q, k, Fin.sum_univ_four])
  have hball_mem : ∀ i ∈ u, ‖k i - ball.c‖ ≤ ball.r := by
    intro i hi
    simp only [u, mem_insert, mem_singleton] at hi
    rcases hi with rfl | rfl | rfl | rfl <;>
      (simp only [ball, sub_zero, EuclideanSpace.norm_eq, k, Fin.sum_univ_four];
       norm_num)
  have hqn : ‖q‖ = 2 := by
    rw [EuclideanSpace.norm_eq]
    norm_num [q, Fin.sum_univ_four]
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have hballU : ballU q ball = 2 * √2 := by
    simp [ballU, ball, hqn]
  have hboxU : boxU q b = 4 := by
    have hlo (a : Fin 4) : b.lo a = -1 := by
      fin_cases a <;>
        simp [b, boxOn, u, k, inf'_insert (show ({1, 2, 3} : Cell).Nonempty by decide),
          inf'_insert (show ({2, 3} : Cell).Nonempty by decide), inf'_insert (singleton_nonempty 3)]
    have hhi (a : Fin 4) : b.hi a = 1 := by
      fin_cases a <;>
        simp [b, boxOn, u, k, sup'_insert (show ({1, 2, 3} : Cell).Nonempty by decide),
          sup'_insert (show ({2, 3} : Cell).Nonempty by decide), sup'_insert (singleton_nonempty 3)]
    simp only [boxU, hlo, hhi, Fin.sum_univ_four]
    norm_num [q]
  have hlt1 : (0 : ℝ) < 2 * √2 := by positivity
  have hlt2 : 2 * √2 < 4 := by
    have hsq : √2 < 2 := by
      rw [Real.sqrt_lt' (by norm_num)]
      norm_num
    linarith
  exact ⟨hinner, hball_mem, hballU, hboxU, hballU.symm ▸ hlt1, by rw [hballU, hboxU]; exact hlt2⟩

/-- General `d = 2 * m` multi-plane RoPE AABB width construction: rotating a constant
equal-plane-amplitude key across four joint quarter-turns yields `‖q‖ = √(2 * m)`,
`‖k i‖ = √m`, and box width `boxU - boxL = 4 * m = 2 * √(2 * m) * ‖q‖`. Normalizing both query
and keys gives width `4 * m / (√(2 * m) * √m) = 2 * √2` for `m > 0`. -/
theorem ropeBoxOmegaSqrtD (m : ℕ) :
    let q : AdaptiveRetrieval.Vec (2 * m) := WithLp.toLp 2 (fun _ => (1 : ℝ))
    let k : ℕ → AdaptiveRetrieval.Vec (2 * m) := fun s =>
      WithLp.toLp 2 fun a : Fin (2 * m) =>
        match s % 4 with
        | 0 => if a.val % 2 = 0 then (1 : ℝ) else 0
        | 1 => if a.val % 2 = 1 then (1 : ℝ) else 0
        | 2 => if a.val % 2 = 0 then (-1 : ℝ) else 0
        | _ => if a.val % 2 = 1 then (-1 : ℝ) else 0
    let u : Cell := {0, 1, 2, 3}
    have hu : u.Nonempty := ⟨0, by decide⟩
    let b := boxOn k u hu
    ‖q‖ = √((2 * m : ℕ) : ℝ) ∧
    (∀ i ∈ u, ‖k i‖ = √(m : ℝ)) ∧
    boxU q b - boxL q b = 4 * (m : ℝ) ∧
    boxU q b - boxL q b = 2 * √((2 * m : ℕ) : ℝ) * ‖q‖ := by
  intro q k u hu b
  have hqn : ‖q‖ = √((2 * m : ℕ) : ℝ) := by
    rw [EuclideanSpace.norm_eq]
    simp [q]
  have hodd : ((univ : Finset (Fin (2 * m))).filter fun a : Fin (2 * m) => a.val % 2 = 0).card = m := by
    let f : Fin m → Fin (2 * m) := fun i => ⟨2 * i.val, by omega⟩
    have himg : (univ : Finset (Fin m)).image f =
        (univ : Finset (Fin (2 * m))).filter (fun a => a.val % 2 = 0) := by
      ext a
      simp only [mem_image, mem_univ, true_and, mem_filter, f]
      constructor
      · rintro ⟨i, rfl⟩; dsimp only; omega
      · intro h
        refine ⟨⟨a.val / 2, by omega⟩, Fin.ext ?_⟩
        dsimp only
        omega
    rw [← himg, card_image_of_injective]
    · simp
    · intro i j hij
      have := congrArg Fin.val hij
      dsimp only [f] at this
      exact Fin.ext (by omega)
  have heven : ((univ : Finset (Fin (2 * m))).filter fun a : Fin (2 * m) => a.val % 2 = 1).card = m := by
    let f : Fin m → Fin (2 * m) := fun i => ⟨2 * i.val + 1, by omega⟩
    have himg : (univ : Finset (Fin m)).image f =
        (univ : Finset (Fin (2 * m))).filter (fun a => a.val % 2 = 1) := by
      ext a
      simp only [mem_image, mem_univ, true_and, mem_filter, f]
      constructor
      · rintro ⟨i, rfl⟩; dsimp only; omega
      · intro h
        refine ⟨⟨a.val / 2, by omega⟩, Fin.ext ?_⟩
        dsimp only
        omega
    rw [← himg, card_image_of_injective]
    · simp
    · intro i j hij
      have := congrArg Fin.val hij
      dsimp only [f] at this
      exact Fin.ext (by omega)
  have hkn : ∀ i ∈ u, ‖k i‖ = √(m : ℝ) := by
    intro i hi
    simp only [u, mem_insert, mem_singleton] at hi
    rcases hi with rfl | rfl | rfl | rfl
    · rw [EuclideanSpace.norm_eq]
      have hs : (∑ a : Fin (2 * m), ‖k 0 a‖ ^ 2) = (m : ℝ) := by
        have hrew : ∀ a : Fin (2 * m), ‖k 0 a‖ ^ 2 = if a.val % 2 = 0 then (1 : ℝ) else 0 := by
          intro a; by_cases h : a.val % 2 = 0 <;> simp [k, h]
        simp only [hrew, sum_ite, sum_const_zero, add_zero, sum_const, nsmul_eq_mul, mul_one, hodd]
      rw [hs]
    · rw [EuclideanSpace.norm_eq]
      have hs : (∑ a : Fin (2 * m), ‖k 1 a‖ ^ 2) = (m : ℝ) := by
        have hrew : ∀ a : Fin (2 * m), ‖k 1 a‖ ^ 2 = if a.val % 2 = 1 then (1 : ℝ) else 0 := by
          intro a; by_cases h : a.val % 2 = 1 <;> simp [k, h]
        simp only [hrew, sum_ite, sum_const_zero, add_zero, sum_const, nsmul_eq_mul, mul_one, heven]
      rw [hs]
    · rw [EuclideanSpace.norm_eq]
      have hs : (∑ a : Fin (2 * m), ‖k 2 a‖ ^ 2) = (m : ℝ) := by
        have hrew : ∀ a : Fin (2 * m), ‖k 2 a‖ ^ 2 = if a.val % 2 = 0 then (1 : ℝ) else 0 := by
          intro a; by_cases h : a.val % 2 = 0 <;> simp [k, h]
        simp only [hrew, sum_ite, sum_const_zero, add_zero, sum_const, nsmul_eq_mul, mul_one, hodd]
      rw [hs]
    · rw [EuclideanSpace.norm_eq]
      have hs : (∑ a : Fin (2 * m), ‖k 3 a‖ ^ 2) = (m : ℝ) := by
        have hrew : ∀ a : Fin (2 * m), ‖k 3 a‖ ^ 2 = if a.val % 2 = 1 then (1 : ℝ) else 0 := by
          intro a; by_cases h : a.val % 2 = 1 <;> simp [k, h]
        simp only [hrew, sum_ite, sum_const_zero, add_zero, sum_const, nsmul_eq_mul, mul_one, heven]
      rw [hs]
  have hlo (a : Fin (2 * m)) : b.lo a = -1 := by
    have h2 : a.val % 2 = 0 ∨ a.val % 2 = 1 := by omega
    rcases h2 with h | h <;>
      simp [b, boxOn, u, k, h, inf'_insert (show ({1, 2, 3} : Cell).Nonempty by decide),
        inf'_insert (show ({2, 3} : Cell).Nonempty by decide), inf'_insert (singleton_nonempty 3)]
  have hhi (a : Fin (2 * m)) : b.hi a = 1 := by
    have h2 : a.val % 2 = 0 ∨ a.val % 2 = 1 := by omega
    rcases h2 with h | h <;>
      simp [b, boxOn, u, k, h, sup'_insert (show ({1, 2, 3} : Cell).Nonempty by decide),
        sup'_insert (show ({2, 3} : Cell).Nonempty by decide), sup'_insert (singleton_nonempty 3)]
  have hbw : boxU q b - boxL q b = 4 * (m : ℝ) := by
    simp only [boxL, boxU, hlo, hhi, q]
    norm_num [sum_const]
    ring
  have hscale : 4 * (m : ℝ) = 2 * √((2 * m : ℕ) : ℝ) * ‖q‖ := by
    rw [hqn, mul_assoc, Real.mul_self_sqrt (by positivity : (0 : ℝ) ≤ ((2 * m : ℕ) : ℝ))]
    push_cast
    ring
  exact ⟨hqn, hkn, hbw, by rw [hbw, hscale]⟩

/-- High-level RoPE envelope blindness witness (`#2446` `i=3` L26 `0/28`): a rotated decoy cell of
key norm `√2 * R_d` whose actual scores are ALL `0` strictly outranks (`ahead U idn decoy target`)
an aligned target cell of score `2 * R_t > 0` whenever `R_t < √2 * R_d`. -/
theorem ropeBlindnessWitness {R_t R_d : ℝ} (ht : 0 < R_t) (hd : 0 < R_d) (hgt : R_t < √2 * R_d) :
    let q : AdaptiveRetrieval.Vec 4 := WithLp.toLp 2 ![1, 1, 1, 1]
    let kDec : ℕ → AdaptiveRetrieval.Vec 4 := fun s =>
      match s % 4 with
      | 0 => R_d • WithLp.toLp 2 ![1, 0, -1, 0]
      | 1 => R_d • WithLp.toLp 2 ![0, 1, 0, -1]
      | 2 => R_d • WithLp.toLp 2 ![-1, 0, 1, 0]
      | _ => R_d • WithLp.toLp 2 ![0, -1, 0, 1]
    let kTgt : AdaptiveRetrieval.Vec 4 := (R_t / 2) • q
    let decCell : Cell := {0, 1, 2, 3}
    have hdec : decCell.Nonempty := ⟨0, by decide⟩
    let decBox := boxOn kDec decCell hdec
    let decBall : Ball 4 := ⟨0, R_d * √2⟩
    let tgtBox : Box 4 := ⟨fun a => kTgt a, fun a => kTgt a⟩
    let tgtBall : Ball 4 := ⟨kTgt, 0⟩
    (∀ i ∈ decCell, inner ℝ q (kDec i) = 0) ∧
    (∀ i ∈ decCell, ‖kDec i - decBall.c‖ ≤ decBall.r) ∧
    inner ℝ q kTgt = 2 * R_t ∧
    (0 : ℝ) < inner ℝ q kTgt ∧
    AdaptiveRetrieval.upper q tgtBox tgtBall = 2 * R_t ∧
    AdaptiveRetrieval.upper q decBox decBall = 2 * √2 * R_d ∧
    AdaptiveRetrieval.upper q tgtBox tgtBall < AdaptiveRetrieval.upper q decBox decBall := by
  intro q kDec kTgt decCell hdec decBox decBall tgtBox tgtBall
  have hinner : ∀ i ∈ decCell, inner ℝ q (kDec i) = 0 := by
    intro i hi
    simp only [decCell, mem_insert, mem_singleton] at hi
    rcases hi with rfl | rfl | rfl | rfl <;>
      (rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct];
       simp [q, kDec, Fin.sum_univ_four])
  have hball_mem : ∀ i ∈ decCell, ‖kDec i - decBall.c‖ ≤ decBall.r := by
    intro i hi
    simp only [decCell, mem_insert, mem_singleton] at hi
    rcases hi with rfl | rfl | rfl | rfl <;>
      (simp only [decBall, sub_zero, kDec, norm_smul, Real.norm_of_nonneg hd.le,
        EuclideanSpace.norm_eq, Fin.sum_univ_four]; norm_num)
  have hqn : ‖q‖ = 2 := by
    rw [EuclideanSpace.norm_eq]
    norm_num [q, Fin.sum_univ_four]
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have hqt : inner ℝ q kTgt = 2 * R_t := by
    simp only [kTgt, inner_smul_right, real_inner_self_eq_norm_sq, hqn]
    ring
  have htgtU : AdaptiveRetrieval.upper q tgtBox tgtBall = 2 * R_t := by
    have := (pointExact q kTgt).2
    simpa [tgtBox, tgtBall, hqt] using this
  have hdecBallU : ballU q decBall = 2 * √2 * R_d := by
    simp only [ballU, decBall, inner_zero_right, zero_add, hqn]
    ring
  have hdecBoxU : boxU q decBox = 4 * R_d := by
    have hlo (a : Fin 4) : decBox.lo a = -R_d := by
      have hnd : -R_d ≤ 0 := by linarith
      have hnd' : -R_d ≤ R_d := by linarith
      fin_cases a <;>
        simp [decBox, boxOn, decCell, kDec, inf'_insert (show ({1, 2, 3} : Cell).Nonempty by decide),
          inf'_insert (show ({2, 3} : Cell).Nonempty by decide), inf'_insert (singleton_nonempty 3),
          min_eq_left hnd, min_eq_right hnd, min_eq_right hnd', min_eq_left hd.le,
          min_eq_right hd.le]
    have hhi (a : Fin 4) : decBox.hi a = R_d := by
      have hnd : -R_d ≤ 0 := by linarith
      have hnd' : -R_d ≤ R_d := by linarith
      fin_cases a <;>
        simp [decBox, boxOn, decCell, kDec, sup'_insert (show ({1, 2, 3} : Cell).Nonempty by decide),
          sup'_insert (show ({2, 3} : Cell).Nonempty by decide), sup'_insert (singleton_nonempty 3),
          max_eq_left hnd, max_eq_right hnd, max_eq_right hnd', max_eq_left hd.le,
          max_eq_right hd.le]
    simp only [boxU, hlo, hhi, Fin.sum_univ_four]
    have hneg : -R_d ≤ R_d := by linarith
    simp [q, max_eq_right hneg]
    ring
  have hdecU : AdaptiveRetrieval.upper q decBox decBall = 2 * √2 * R_d := by
    rw [AdaptiveRetrieval.upper, hdecBoxU, hdecBallU, min_eq_right]
    have hsq : √2 ≤ 2 := by
      rw [Real.sqrt_le_left (by norm_num)]
      norm_num
    nlinarith
  exact ⟨hinner, hball_mem, hqt, by linarith, htgtU, hdecU, by rw [htgtU, hdecU]; linarith⟩

/-- Worst-case Triton `K1` top-down state `(open_above, closed_so_far, max_cand_so_far)` descending
`steps` levels from `LVL_TOP - 1` down to `LVL_TOP - steps` under full binary-decomposition root
occupancy (`r_j = 1` at every level), defined via explicit total `Nat.rec` (zero `_unsafe_rec`). -/
def k1Descent (L B b : ℕ) : ℕ → ℕ × ℕ × ℕ :=
  Nat.rec (0, 0, 0) fun step st =>
    let lvl := L - 1 - step
    let cand := 2 * st.1 + 1
    let q := quota B b lvl
    let sel := min cand q
    let closed := cand - sel
    (sel, st.2.1 + closed, max st.2.2 cand)

/-- Exact worst-case closed cell count in `K1` for `L` active levels, open budget `B`, beam `b`. -/
def k1ClosedMax (L B b : ℕ) : ℕ := (k1Descent L B b L).2.1

/-- Exact worst-case candidate buffer size in `K1` for `L` active levels, open budget `B`, beam `b`. -/
def k1CandMax (L B b : ℕ) : ℕ := (k1Descent L B b L).2.2

/-- Exact static worst-case `K1` capacity ledger (`128K`, `256K`, `512K`, `1M`, `2M` at
`b = 4, 1 ≤ B ≤ 64`, under full root occupancy): proves `BLOCK_F = 64` covers through `256K`
(`56` at `128K`, `61` at `256K`), overflows at `512K` (`66 > 64`) and `1M` (`71 > 64`, attained at
`B = 1`), and `BLOCK_C = 128`, `BLOCK_F = 128` covers static sizing through `L = 17` (`2M`,
`76 ≤ 128`, `71 ≤ 128`; current Triton `K1` runtime enforces `L ≤ 16`). -/
theorem k1Capacity1MExact :
    (∀ B ∈ Icc 1 64, k1ClosedMax 13 B 4 ≤ 56 ∧ k1CandMax 13 B 4 ≤ 71) ∧
    (∀ B ∈ Icc 1 64, k1ClosedMax 14 B 4 ≤ 61 ∧ k1CandMax 14 B 4 ≤ 71) ∧
    (∀ B ∈ Icc 1 64, k1ClosedMax 15 B 4 ≤ 66 ∧ k1CandMax 15 B 4 ≤ 71) ∧
    (∀ B ∈ Icc 1 64, k1ClosedMax 16 B 4 ≤ 71 ∧ k1CandMax 16 B 4 ≤ 71) ∧
    (∀ B ∈ Icc 1 64, k1ClosedMax 17 B 4 ≤ 76 ∧ k1CandMax 17 B 4 ≤ 71) ∧
    k1ClosedMax 13 1 4 = 56 ∧ k1ClosedMax 14 1 4 = 61 ∧ k1ClosedMax 15 1 4 = 66 ∧
    k1ClosedMax 16 1 4 = 71 ∧ k1ClosedMax 17 1 4 = 76 ∧ k1CandMax 16 64 4 = 71 := by decide

/-- Exact kernel-extractable `K1` capacity ledger `(L, k1ClosedMax L 1 4, k1CandMax L 64 4)` across
`128K` (`L=13`), `256K` (`L=14`), `512K` (`L=15`), `1M` (`L=16`), and `2M` (`L=17`). -/
theorem k1CapacityLedger :
    ([13, 14, 15, 16, 17].map fun L => (L, k1ClosedMax L 1 4, k1CandMax L 64 4)) =
      [(13, 56, 71), (14, 61, 71), (15, 66, 71), (16, 71, 71), (17, 76, 71)] := by decide

/-! ## §3. Exact Associative `O(D)` Chan Variance Merge & Finite-Population Moment Bounds -/

/-- Exact scalar Chan parallel merge identity for centered sum of squares `M₂` across any two
disjoint nonempty cells `u` and `v`. -/
theorem chanScalarMerge (x : ℕ → ℝ) {u v : Cell} (hd : Disjoint u v)
    (hu : u.Nonempty) (hv : v.Nonempty) :
    let mU := meanLogit x u
    let mV := meanLogit x v
    let mP := meanLogit x (u ∪ v)
    let nU : ℝ := u.card
    let nV : ℝ := v.card
    (∑ i ∈ u ∪ v, (x i - mP) ^ 2) =
      (∑ i ∈ u, (x i - mU) ^ 2) + (∑ i ∈ v, (x i - mV) ^ 2) +
        (nU * nV / (nU + nV)) * (mU - mV) ^ 2 := by
  intro mU mV mP nU nV
  have hU : 0 < nU := Nat.cast_pos.mpr hu.card_pos
  have hV : 0 < nV := Nat.cast_pos.mpr hv.card_pos
  have hP : 0 < nU + nV := by linarith
  have hsumU : (∑ i ∈ u, x i) = nU * mU := by
    unfold mU meanLogit nU; field_simp [hU.ne']
  have hsumV : (∑ i ∈ v, x i) = nV * mV := by
    unfold mV meanLogit nV; field_simp [hV.ne']
  have hcard : ((u ∪ v).card : ℝ) = nU + nV := by
    rw [card_union_of_disjoint hd]; push_cast; rfl
  have hmP : mP = (nU * mU + nV * mV) / (nU + nV) := by
    unfold mP meanLogit
    rw [sum_union hd, hsumU, hsumV, hcard]
  have hshift (s : Cell) (mS a : ℝ) (hs : (∑ i ∈ s, x i) = (s.card : ℝ) * mS) :
      (∑ i ∈ s, (x i - a) ^ 2) = (∑ i ∈ s, (x i - mS) ^ 2) + (s.card : ℝ) * (mS - a) ^ 2 := by
    have h0 : ∑ i ∈ s, (x i - mS) = 0 := by
      rw [sum_sub_distrib, sum_const, nsmul_eq_mul, hs]; ring
    have hexp : ∀ i ∈ s, (x i - a) ^ 2 =
        (x i - mS) ^ 2 + 2 * (mS - a) * (x i - mS) + (mS - a) ^ 2 := by
      intro i _; ring
    rw [sum_congr rfl hexp, sum_add_distrib, sum_add_distrib, ← mul_sum, h0, mul_zero, add_zero,
      sum_const, nsmul_eq_mul]
  rw [sum_union hd, hshift u mU mP hsumU, hshift v mV mP hsumV]
  have halg : nU * (mU - mP) ^ 2 + nV * (mV - mP) ^ 2 =
      (nU * nV / (nU + nV)) * (mU - mV) ^ 2 := by
    rw [hmP]
    field_simp [hP.ne']
    ring
  change _ + nU * (mU - mP) ^ 2 + (_ + nV * (mV - mP) ^ 2) = _
  linarith

/-- Exact `O(D)` coordinatewise diagonal Chan parallel merge (`+4D B/node`). -/
theorem chanDiagonalMerge {d : ℕ} (k : ℕ → AdaptiveRetrieval.Vec d) {u v : Cell}
    (hd : Disjoint u v) (hu : u.Nonempty) (hv : v.Nonempty) (a : Fin d) :
    let mU := meanLogit (fun i => k i a) u
    let mV := meanLogit (fun i => k i a) v
    let mP := meanLogit (fun i => k i a) (u ∪ v)
    let nU : ℝ := u.card
    let nV : ℝ := v.card
    (∑ i ∈ u ∪ v, (k i a - mP) ^ 2) =
      (∑ i ∈ u, (k i a - mU) ^ 2) + (∑ i ∈ v, (k i a - mV) ^ 2) +
        (nU * nV / (nU + nV)) * (mU - mV) ^ 2 :=
  chanScalarMerge (fun i => k i a) hd hu hv

/-- Vector mean over a cell in `EuclideanSpace ℝ (Fin d)`. -/
def vecMean {d : ℕ} (k : ℕ → AdaptiveRetrieval.Vec d) (u : Cell) : AdaptiveRetrieval.Vec d :=
  ((u.card : ℝ)⁻¹) • ∑ i ∈ u, k i

/-- Exact `+4 B/node` isotropic scalar Chan parallel merge in `EuclideanSpace ℝ (Fin d)`:
`∑_{i ∈ u ∪ v} ‖k i - μ_{u ∪ v}‖² = M₂(u) + M₂(v) + (|u| * |v| / (|u| + |v|)) * ‖μ_u - μ_v‖²`. -/
theorem chanIsotropicMerge {d : ℕ} (k : ℕ → AdaptiveRetrieval.Vec d) {u v : Cell}
    (hd : Disjoint u v) (hu : u.Nonempty) (hv : v.Nonempty) :
    let nU : ℝ := u.card
    let nV : ℝ := v.card
    (∑ i ∈ u ∪ v, ‖k i - vecMean k (u ∪ v)‖ ^ 2) =
      (∑ i ∈ u, ‖k i - vecMean k u‖ ^ 2) + (∑ i ∈ v, ‖k i - vecMean k v‖ ^ 2) +
        (nU * nV / (nU + nV)) * ‖vecMean k u - vecMean k v‖ ^ 2 := by
  intro nU nV
  have hcoord (s : Cell) (a : Fin d) : vecMean k s a = meanLogit (fun i => k i a) s := by
    simp [vecMean, meanLogit, div_eq_inv_mul]
  have hsq (x : AdaptiveRetrieval.Vec d) : ‖x‖ ^ 2 = ∑ a : Fin d, (x a) ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq]
    refine sum_congr rfl fun a _ => ?_
    rw [Real.norm_eq_abs, sq_abs]
  simp_rw [hsq, PiLp.sub_apply, hcoord]
  rw [sum_comm, sum_comm (s := u), sum_comm (s := v), mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun a _ => ?_
  exact chanDiagonalMerge k hd hu hv a

/-- Deterministic isotropic score-variance upper bound (`+4 B/node`):
`Var_u(⟨q, k⟩) ≤ ‖q‖² * ((1/|u|) ∑_{i ∈ u} ‖k i - μ_u‖²)`. -/
theorem isotropicVarBound {d : ℕ} (q : AdaptiveRetrieval.Vec d)
    (k : ℕ → AdaptiveRetrieval.Vec d) (u : Cell) :
    meanLogit (fun i => (inner ℝ q (k i) - meanLogit (fun j => inner ℝ q (k j)) u) ^ 2) u ≤
      ‖q‖ ^ 2 * meanLogit (fun i => ‖k i - vecMean k u‖ ^ 2) u := by
  unfold meanLogit
  rw [← mul_div_assoc, mul_sum]
  refine div_le_div_of_nonneg_right (sum_le_sum fun i _ => ?_) (Nat.cast_nonneg _)
  have hlin : inner ℝ q (k i) - (∑ j ∈ u, inner ℝ q (k j)) / (u.card : ℝ) =
      inner ℝ q (k i - vecMean k u) := by
    rw [inner_sub_right, vecMean, mean_inner_eq_meanLogit, meanLogit]
  rw [hlin]
  have hcs := abs_real_inner_le_norm q (k i - vecMean k u)
  have hsq := pow_le_pow_left₀ (abs_nonneg _) hcs 2
  simpa [sq_abs, mul_pow] using hsq

/-- Deterministic Minkowski `L¹`-diagonal score-variance upper bound (`+4D B/node`):
`Var_u(⟨q, k⟩) ≤ (∑ a, |q a| * √(v_diag u a))²`. -/
theorem minkowskiDiagVarBound {d : ℕ} (q : AdaptiveRetrieval.Vec d)
    (k : ℕ → AdaptiveRetrieval.Vec d) (u : Cell) :
    meanLogit (fun i => (inner ℝ q (k i) - meanLogit (fun j => inner ℝ q (k j)) u) ^ 2) u ≤
      (∑ a : Fin d, |q a| *
        √(meanLogit (fun i => (k i a - meanLogit (fun j => k j a) u) ^ 2) u)) ^ 2 := by
  rcases u.eq_empty_or_nonempty with rfl | hu
  · simp [meanLogit]
  have hn : 0 < (u.card : ℝ) := by exact_mod_cast hu.card_pos
  let δ : Fin d → ℕ → ℝ := fun a i => k i a - meanLogit (fun j => k j a) u
  have hlin (i : ℕ) : inner ℝ q (k i) - meanLogit (fun j => inner ℝ q (k j)) u =
      ∑ a : Fin d, q a * δ a i := by
    have hmean : meanLogit (fun j => inner ℝ q (k j)) u =
        ∑ a : Fin d, q a * meanLogit (fun j => k j a) u := by
      unfold meanLogit
      simp_rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, star_trivial, mul_comm (k _ _)]
      rw [sum_comm, sum_div]
      refine sum_congr rfl fun a _ => ?_
      rw [← mul_sum, mul_div_assoc]
    rw [hmean, EuclideanSpace.inner_eq_star_dotProduct, dotProduct, ← sum_sub_distrib]
    refine sum_congr rfl fun a _ => ?_
    simp only [star_trivial, δ]
    ring
  have hcs_pair (a b : Fin d) :
      (∑ i ∈ u, δ a i * δ b i) / (u.card : ℝ) ≤
        √(meanLogit (fun i => (δ a i) ^ 2) u) * √(meanLogit (fun i => (δ b i) ^ 2) u) := by
    have h1 := sum_mul_sq_le_sq_mul_sq u (δ a) (δ b)
    have h2 : ((∑ i ∈ u, δ a i * δ b i) / (u.card : ℝ)) ^ 2 ≤
        meanLogit (fun i => (δ a i) ^ 2) u * meanLogit (fun i => (δ b i) ^ 2) u := by
      unfold meanLogit
      rw [div_pow, div_mul_div_comm, ← sq]
      exact div_le_div_of_nonneg_right h1 (by positivity)
    have hnnA : 0 ≤ meanLogit (fun i => (δ a i) ^ 2) u :=
      div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) hn.le
    have hnnB : 0 ≤ meanLogit (fun i => (δ b i) ^ 2) u :=
      div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) hn.le
    have hrt := Real.sqrt_le_sqrt h2
    rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul hnnA] at hrt
    exact (le_abs_self _).trans hrt
  have hexpL :
      meanLogit (fun i => (inner ℝ q (k i) - meanLogit (fun j => inner ℝ q (k j)) u) ^ 2) u =
        ∑ a : Fin d, ∑ b : Fin d, (q a * q b) * ((∑ i ∈ u, δ a i * δ b i) / (u.card : ℝ)) := by
    have hrew (i : ℕ) : (inner ℝ q (k i) - meanLogit (fun j => inner ℝ q (k j)) u) ^ 2 =
        ∑ a : Fin d, ∑ b : Fin d, q a * δ a i * (q b * δ b i) := by
      rw [hlin, sq, sum_mul]
      refine sum_congr rfl fun a _ => ?_
      rw [mul_sum]
    change (∑ i ∈ u, (inner ℝ q (k i) - meanLogit (fun j => inner ℝ q (k j)) u) ^ 2) / (u.card : ℝ) = _
    simp_rw [hrew]
    rw [sum_comm, sum_div]
    refine sum_congr rfl fun a _ => ?_
    rw [sum_comm, sum_div]
    refine sum_congr rfl fun b _ => ?_
    rw [← mul_div_assoc, mul_sum]
    congr 1
    refine sum_congr rfl fun i _ => ?_
    ring
  have hexpR :
      (∑ a : Fin d, |q a| * √(meanLogit (fun i => (δ a i) ^ 2) u)) ^ 2 =
        ∑ a : Fin d, ∑ b : Fin d, (|q a| * |q b|) *
          (√(meanLogit (fun i => (δ a i) ^ 2) u) * √(meanLogit (fun i => (δ b i) ^ 2) u)) := by
    rw [sq, sum_mul]
    refine sum_congr rfl fun a _ => ?_
    rw [mul_sum]
    refine sum_congr rfl fun b _ => ?_
    ring
  rw [hexpL, hexpR]
  refine sum_le_sum fun a _ => sum_le_sum fun b _ => ?_
  have habs_cs : |(∑ i ∈ u, δ a i * δ b i) / (u.card : ℝ)| ≤
      √(meanLogit (fun i => (δ a i) ^ 2) u) * √(meanLogit (fun i => (δ b i) ^ 2) u) := by
    have h1 := sum_mul_sq_le_sq_mul_sq u (δ a) (δ b)
    have h2 : ((∑ i ∈ u, δ a i * δ b i) / (u.card : ℝ)) ^ 2 ≤
        meanLogit (fun i => (δ a i) ^ 2) u * meanLogit (fun i => (δ b i) ^ 2) u := by
      unfold meanLogit
      rw [div_pow, div_mul_div_comm, ← sq]
      exact div_le_div_of_nonneg_right h1 (by positivity)
    have hnnA : 0 ≤ meanLogit (fun i => (δ a i) ^ 2) u :=
      div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) hn.le
    simpa [Real.sqrt_sq_eq_abs, Real.sqrt_mul hnnA] using Real.sqrt_le_sqrt h2
  calc
    (q a * q b) * ((∑ i ∈ u, δ a i * δ b i) / (u.card : ℝ))
        ≤ |(q a * q b) * ((∑ i ∈ u, δ a i * δ b i) / (u.card : ℝ))| := le_abs_self _
    _ = (|q a| * |q b|) * |(∑ i ∈ u, δ a i * δ b i) / (u.card : ℝ)| := by rw [abs_mul, abs_mul]
    _ ≤ (|q a| * |q b|) *
          (√(meanLogit (fun i => (δ a i) ^ 2) u) * √(meanLogit (fun i => (δ b i) ^ 2) u)) :=
      mul_le_mul_of_nonneg_left habs_cs (by positivity)

/-- Bhatia-Davis / Popoviciu variance bound (`0` extra bytes): for centered scores `y i ∈ [-a, c]`,
`Var(y) ≤ a * c ≤ (a + c)² / 4`. -/
theorem bhatiaDavis {u : Cell} {y : ℕ → ℝ} {a c : ℝ} (hu : u.Nonempty)
    (hy : ∑ j ∈ u, y j = 0) (hc : ∀ i ∈ u, -a ≤ y i ∧ y i ≤ c) :
    meanLogit (fun i => y i ^ 2) u ≤ a * c ∧ a * c ≤ (a + c) ^ 2 / 4 := by
  have h (i) (hi : i ∈ u) : y i ^ 2 ≤ a * c + (c - a) * y i := by
    nlinarith [mul_nonneg (sub_nonneg.mpr (hc i hi).1) (sub_nonneg.mpr (hc i hi).2)]
  have hp : 0 < (u.card : ℝ) := by exact_mod_cast hu.card_pos
  refine ⟨(div_le_iff₀ hp).mpr ?_, by nlinarith [sq_nonneg (a - c)]⟩
  have hh := sum_le_sum h
  rw [sum_add_distrib, sum_const, nsmul_eq_mul, ← mul_sum, hy, mul_zero, add_zero,
    mul_comm (u.card : ℝ)] at hh
  exact hh

/-- Exact finite-population Samuelson inequality: for centered scores `y` on `u`, every token
obeys `(y i)² ≤ (|u| - 1) * Var_u(y)`. -/
theorem samuelson {u : Cell} {y : ℕ → ℝ} {i : ℕ} (hi : i ∈ u)
    (hy : ∑ j ∈ u, y j = 0) :
    (y i) ^ 2 ≤ ((u.card : ℝ) - 1) * meanLogit (fun j => (y j) ^ 2) u := by
  have hp := card_pos.mpr (show u.Nonempty from ⟨i, hi⟩)
  have hn : 0 < (u.card : ℝ) := by exact_mod_cast hp
  have h := sum_mul_sq_le_sq_mul_sq (u.erase i) (fun _ => (1 : ℝ)) y
  have hz : (∑ j ∈ u.erase i, y j) = -y i := by linarith [sum_erase_add u y hi]
  have hs : (∑ j ∈ u.erase i, y j ^ 2) = (∑ j ∈ u, y j ^ 2) - y i ^ 2 := by
    rw [← sum_erase_add u (fun j => y j ^ 2) hi, add_sub_cancel_right]
  simp only [one_mul, hz, neg_sq, one_pow, sum_const, nsmul_eq_mul, mul_one, hs,
    card_erase_of_mem hi, Nat.cast_sub hp, Nat.cast_one] at h
  rw [meanLogit, ← mul_div_assoc, le_div_iff₀ hn]
  linarith

/-- Variance-tightened finite-population score envelope: whenever `Var_u(x) ≤ V`, every token in
`u` satisfies `x i ≤ bar_x + √((|u| - 1) * V)`. -/
theorem samuelsonUpperTight {u : Cell} {x : ℕ → ℝ} {V : ℝ} (i : ℕ) (hi : i ∈ u)
    (hV : meanLogit (fun j => (x j - meanLogit x u) ^ 2) u ≤ V) :
    x i ≤ meanLogit x u + √(((u.card : ℝ) - 1) * V) := by
  have hp : 1 ≤ u.card := card_pos.mpr ⟨i, hi⟩
  have hn : 0 < (u.card : ℝ) := by exact_mod_cast hp
  have h1 : (0 : ℝ) ≤ (u.card : ℝ) - 1 := by
    have : (1 : ℝ) ≤ u.card := by exact_mod_cast hp
    linarith
  have hz : ∑ j ∈ u, (x j - meanLogit x u) = 0 := by
    rw [sum_sub_distrib, sum_const, nsmul_eq_mul, meanLogit, mul_div_cancel₀ _ hn.ne', sub_self]
  have hs := (samuelson hi hz).trans (mul_le_mul_of_nonneg_left hV h1)
  have hrt := Real.sqrt_le_sqrt hs
  rw [Real.sqrt_sq_eq_abs] at hrt
  linarith [(le_abs_self (x i - meanLogit x u)).trans hrt]

/-- Sharp finite-population variance-one outlier counterexample (`n = 2048`): even with exact zero
mean and exact unit population variance `Var = 1`, placing a single outlier at `√2047` yields
`logMeanExp > 37` logits — proving a small variance bound alone cannot prevent outlier exponential
excess without exact opening, motivating conservative mean-anchored wide-cell estimates rather
than variance-only boosts. -/
theorem varianceOneExplosion :
    let u : Cell := range 2048
    let a : ℝ := √2047
    let x : ℕ → ℝ := fun i => if i = 0 then a else -(1 / a)
    meanLogit x u = 0 ∧
    meanLogit (fun i => (x i - meanLogit x u) ^ 2) u = 1 ∧
    (37 : ℝ) < log (meanLogit (fun i => exp (x i)) u) := by
  intro u a x
  have ha_pos : 0 < a := Real.sqrt_pos.mpr (by norm_num)
  have ha_sq : a ^ 2 = 2047 := Real.sq_sqrt (by norm_num)
  have h0_mem : 0 ∈ u := mem_range.mpr (by decide)
  have hsum_x : (∑ i ∈ u, x i) = 0 := by
    rw [← add_sum_erase _ _ h0_mem]
    have her : ∑ i ∈ u.erase 0, x i = ∑ _i ∈ u.erase 0, -(1 / a) :=
      sum_congr rfl fun i hi => by simp [x, (mem_erase.mp hi).1]
    rw [her, sum_const, card_erase_of_mem h0_mem, card_range, nsmul_eq_mul]
    simp only [x, ite_true]
    have : (2047 : ℝ) = a ^ 2 := ha_sq.symm
    field_simp [ha_pos.ne']
    norm_num
    linarith
  have hmean : meanLogit x u = 0 := by
    unfold meanLogit
    rw [hsum_x, zero_div]
  have hvar : meanLogit (fun i => (x i - meanLogit x u) ^ 2) u = 1 := by
    rw [hmean]
    simp only [sub_zero, meanLogit]
    rw [← add_sum_erase _ _ h0_mem]
    have her : ∑ i ∈ u.erase 0, (x i) ^ 2 = ∑ _i ∈ u.erase 0, (1 / a ^ 2) :=
      sum_congr rfl fun i hi => by
        simp only [x, (mem_erase.mp hi).1, ite_false]
        ring
    rw [her, sum_const, card_erase_of_mem h0_mem, card_range, nsmul_eq_mul]
    simp only [x, ite_true, ha_sq]
    norm_num
  have hlog : (37 : ℝ) < log (meanLogit (fun i => exp (x i)) u) := by
    have h45 : (45 : ℝ) < a := by
      rw [Real.lt_sqrt (by norm_num)]
      norm_num
    have he1 : (27 : ℝ) / 10 < exp 1 := by
      have hs := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 1) 5
      norm_num [sum_range_succ, Nat.factorial] at hs
      linarith
    have h2048 : (2048 : ℝ) < exp 8 := by
      have hp : ((27 : ℝ) / 10) ^ 8 < exp 1 ^ 8 := pow_lt_pow_left₀ he1 (by norm_num) (by decide)
      rw [← exp_nat_mul] at hp
      norm_num at hp
      linarith
    have hexp_a : exp 37 * 2048 < exp a := by
      calc
        exp 37 * 2048 < exp 37 * exp 8 := mul_lt_mul_of_pos_left h2048 (exp_pos _)
        _ = exp 45 := by rw [← exp_add]; norm_num
        _ < exp a := exp_lt_exp.mpr h45
    have hsum_gt : exp a < ∑ i ∈ u, exp (x i) := by
      rw [← add_sum_erase _ _ h0_mem]
      simp only [x, ite_true]
      have hpos : 0 < ∑ i ∈ u.erase 0, exp (if i = 0 then a else -(1 / a)) :=
        sum_pos (fun _ _ => exp_pos _) ⟨1, mem_erase.mpr ⟨by decide, mem_range.mpr (by decide)⟩⟩
      linarith
    have hmean_pos : 0 < meanLogit (fun i => exp (x i)) u := by
      unfold meanLogit
      exact div_pos (sum_pos (fun _ _ => exp_pos _) ⟨0, h0_mem⟩) (by norm_num [u])
    rw [lt_log_iff_exp_lt hmean_pos]
    unfold meanLogit
    simp only [u, card_range, Nat.cast_ofNat]
    rw [lt_div_iff₀ (by norm_num : (0 : ℝ) < 2048)]
    linarith
  exact ⟨hmean, hvar, hlog⟩

/-! ## §4. Zero-Slack `m_cert`, Strictly Positive Convex Tilt `beta_u` & Phase 2B Radial Clipping -/

/-- Minimax center shift `min B (H / 2)` on `[0, H]` subject to cap `B`. -/
def boost (B H : ℝ) : ℝ := min B (H / 2)

/-- Basic bounds for `boost B H`. -/
theorem boostBox {B H : ℝ} (hb : 0 ≤ B) (hh : 0 ≤ H) :
    0 ≤ boost B H ∧ boost B H ≤ B ∧ boost B H ≤ H / 2 :=
  ⟨le_min hb (by positivity), min_le_left _ _, min_le_right _ _⟩

/-- Minimax optimality of `boost B H`: minimizes worst-case error `max y (H - y)` over all `y ≤ B`. -/
theorem centerOptimal {B H y : ℝ} (hy : y ≤ B) :
    max (boost B H) (H - boost B H) ≤ max y (H - y) := by
  unfold boost
  rcases le_total B (H / 2) with h | h
  · rw [min_eq_left h, max_eq_right (by linarith : B ≤ H - B)]
    exact le_trans (by linarith : H - B ≤ H - y) (le_max_right _ _)
  · rw [min_eq_right h]
    have h1 := le_max_left y (H - y)
    have h2 := le_max_right y (H - y)
    exact max_le (by linarith) (by linarith)

/-- Certified closed-cell log-weight surrogate parameterized by explicit cap `c ≥ 0`
(`c = 0` on wide uncertified-variance cells gives pure Jensen `m`, zero constant positive slack!). -/
def massScore (c m V H : ℝ) : ℝ := m + boost (min c (V / 2)) H

/-- Universal Jensen lower bound + three simultaneous upper bounds (`+c`, `+V/2`, `+H/2`). -/
theorem massBox {c m V H : ℝ} (hc : 0 ≤ c) (hv : 0 ≤ V) (hh : 0 ≤ H) :
    m ≤ massScore c m V H ∧ massScore c m V H ≤ m + c ∧
    massScore c m V H ≤ m + V / 2 ∧ massScore c m V H ≤ m + H / 2 := by
  obtain ⟨a, b, d⟩ := boostBox (B := min c (V / 2)) (le_min hc (by positivity)) hh
  obtain ⟨b1, b2⟩ := le_min_iff.mp b
  unfold massScore
  exact ⟨by linarith, by linarith, by linarith, by linarith⟩

/-- Zero constant positive slack on wide cells (`c = 0` -> exact pure Jensen `m`). -/
theorem massScoreZeroSlack {m V H : ℝ} (hv : 0 ≤ V) (hh : 0 ≤ H) :
    massScore 0 m V H = m := by
  have hb := massBox (c := 0) (m := m) le_rfl hv hh
  linarith

/-- Anti-drowning theorem (`2K..1M+`): whenever exact opened tokens contain a needle `s`
(`exp s + c ≤ z`) and closed mass obeys `c ≤ N * exp (s - d)`, total closed attention mass is
bounded above by `(N * exp (-d)) / (1 + N * exp (-d))` (attained e.g. at `s = d = 0, N = c = 1,
z = 2`). -/
theorem oddsCap {z c s N d : ℝ} (hc : 0 ≤ c) (hz : exp s + c ≤ z)
    (hb : c ≤ N * exp (s - d)) :
    c / z ≤ (N * exp (-d)) / (1 + N * exp (-d)) := by
  have hr : c ≤ exp s * (N * exp (-d)) := by
    rw [mul_left_comm, ← exp_add, ← sub_eq_add_neg]; exact hb
  have hn : 0 ≤ N * exp (-d) := nonneg_of_mul_nonneg_right (hc.trans hr) (exp_pos _)
  rw [div_le_div_iff₀ (lt_of_lt_of_le (by positivity) hz) (by positivity)]
  nlinarith [mul_le_mul_of_nonneg_left hz hn]

/-- Damped convex-tilt denominator `1 / max 1 a`. -/
def beta (a : ℝ) : ℝ := 1 / max 1 a

/-- Positivity, unit cap, and `beta a * a ≤ 1`. -/
theorem betaSafe (a : ℝ) : 0 < beta a ∧ beta a ≤ 1 ∧ beta a * a ≤ 1 := by
  have h := le_max_left (1 : ℝ) a
  have hp : 0 < max 1 a := by linarith
  exact ⟨one_div_pos.mpr hp, (div_le_one hp).mpr h,
    by rw [beta, div_mul_eq_mul_div, one_mul]; exact (div_le_one hp).mpr (le_max_right _ _)⟩

/-- Nonnegative implied weight under `beta a`. -/
theorem tiltPositive {a t : ℝ} (h : -a ≤ t) : 0 ≤ 1 + beta a * t := by
  have hs := betaSafe a
  nlinarith [mul_le_mul_of_nonneg_left h hs.1.le]

/-- Strictly interior convex tilt `beta (2 * a) = 1 / max 1 (2 * a)`: guarantees every implied
token weight is `≥ 1/2 > 0` (eliminating zero-weight infinite forward KL!) AND recovers exact
first-order Boltzmann scaling `beta (2 * a) = 1` whenever `a ≤ 1/2`. -/
theorem guardedBeta (a : ℝ) :
    0 < beta (2 * a) ∧ beta (2 * a) ≤ 1 ∧ beta (2 * a) * a ≤ 1 / 2 ∧
    (∀ y ≥ -a, 1 / 2 ≤ 1 + beta (2 * a) * y) ∧
    (a ≤ 1 / 2 → beta (2 * a) = 1) := by
  obtain ⟨hp, hl, hb⟩ := betaSafe (2 * a)
  refine ⟨hp, hl, by linarith, fun y hy => ?_, fun h => ?_⟩
  · linarith [mul_le_mul_of_nonneg_left hy hp.le]
  · rw [beta, max_eq_left (by linarith : 2 * a ≤ 1), div_one]

/-- Exact algebraic equivalence between the convex-tilted token average and mean value plus
first-order centered cross-moment `(b / |u|) • ∑_{i ∈ u} (x i - bar_x) • v i`. -/
theorem convexTiltEqCrossMoment {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (u : Cell) (x : ℕ → ℝ) (v : ℕ → E) (b : ℝ) :
    ((u.card : ℝ)⁻¹) • ∑ i ∈ u, (1 + b * (x i - meanLogit x u)) • v i =
      ((u.card : ℝ)⁻¹) • (∑ i ∈ u, v i) +
        (b / (u.card : ℝ)) • ∑ i ∈ u, (x i - meanLogit x u) • v i := by
  have hsum :
      (∑ i ∈ u, (1 + b * (x i - meanLogit x u)) • v i) =
        (∑ i ∈ u, v i) + b • ∑ i ∈ u, (x i - meanLogit x u) • v i := by
    rw [smul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    rw [add_smul, one_smul, mul_smul]
  rw [hsum, smul_add, smul_smul, div_eq_inv_mul]

/-- Exact convex-hull norm preservation in ANY normed space: whenever `1 + b * (x i - bar_x) ≥ 0`
for all `i ∈ u` and `‖v i‖ ≤ M`, the convex-tilted cross-moment cell output satisfies `‖o_cell‖ ≤ M`. -/
theorem convexTiltNormBound {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {u : Cell} (hu : u.Nonempty) (x : ℕ → ℝ) (v : ℕ → E) (b M : ℝ)
    (hw : ∀ i ∈ u, 0 ≤ 1 + b * (x i - meanLogit x u))
    (hv : ∀ i ∈ u, ‖v i‖ ≤ M) :
    ‖((u.card : ℝ)⁻¹) • ∑ i ∈ u, (1 + b * (x i - meanLogit x u)) • v i‖ ≤ M := by
  have hn : 0 < (u.card : ℝ) := by exact_mod_cast hu.card_pos
  have hsum_w : (∑ i ∈ u, (1 + b * (x i - meanLogit x u))) = (u.card : ℝ) := by
    rw [sum_add_distrib, sum_const, nsmul_eq_mul, mul_one, ← mul_sum, sum_sub_distrib,
      sum_const, nsmul_eq_mul, meanLogit, mul_div_cancel₀ _ hn.ne', sub_self, mul_zero, add_zero]
  rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hn.le)]
  calc
    (u.card : ℝ)⁻¹ * ‖∑ i ∈ u, (1 + b * (x i - meanLogit x u)) • v i‖
        ≤ (u.card : ℝ)⁻¹ * ∑ i ∈ u, (1 + b * (x i - meanLogit x u)) * M := by
          refine mul_le_mul_of_nonneg_left ((norm_sum_le _ _).trans (sum_le_sum fun i hi => ?_))
            (inv_nonneg.mpr hn.le)
          rw [norm_smul, Real.norm_of_nonneg (hw i hi)]
          exact mul_le_mul_of_nonneg_left (hv i hi) (hw i hi)
    _ = M := by
          rw [← sum_mul, hsum_w, inv_mul_cancel_left₀ hn.ne']

/-- Orthogonal projection splitting norm bound (Hilbert audited): for any orthogonal projection `P`
(`Pᵀ = P`, `P * P = P`) and vectors `u, v` with `‖u‖ ≤ M, ‖v‖ ≤ M`,
`‖P u + (1 - P) v‖² = ‖P u‖² + ‖(1 - P) v‖² ≤ 2 * M²`. -/
theorem orthogonalProjNormSq {d : ℕ} (P : Matrix (Fin d) (Fin d) ℝ)
    (hsym : P.transpose = P) (hidem : P * P = P) (u v : AdaptiveRetrieval.Vec d) {M : ℝ}
    (hu : ‖u‖ ≤ M) (hv : ‖v‖ ≤ M) :
    let Pu : AdaptiveRetrieval.Vec d := WithLp.toLp 2 (P.mulVec u.ofLp)
    let Qv : AdaptiveRetrieval.Vec d := WithLp.toLp 2 ((1 - P).mulVec v.ofLp)
    ‖Pu + Qv‖ ^ 2 = ‖Pu‖ ^ 2 + ‖Qv‖ ^ 2 ∧ ‖Pu + Qv‖ ^ 2 ≤ 2 * M ^ 2 := by
  intro Pu Qv
  have hPQ : P.transpose * (1 - P) = 0 := by
    rw [hsym, mul_sub, Matrix.mul_one, hidem, sub_self]
  have horth_any (x y : AdaptiveRetrieval.Vec d) :
      inner ℝ (WithLp.toLp 2 (P.mulVec x.ofLp)) (WithLp.toLp 2 ((1 - P).mulVec y.ofLp)) = 0 := by
    rw [EuclideanSpace.inner_eq_star_dotProduct]
    change ((1 - P).mulVec y.ofLp) ⬝ᵥ star (P.mulVec x.ofLp) = 0
    rw [dotProduct_comm, star_trivial, Matrix.dotProduct_mulVec, ← Matrix.vecMul_transpose,
      Matrix.vecMul_vecMul, hPQ, Matrix.vecMul_zero, zero_dotProduct]
  have hpyth : ‖Pu + Qv‖ ^ 2 = ‖Pu‖ ^ 2 + ‖Qv‖ ^ 2 := by
    rw [norm_add_sq_real, horth_any u v]; ring
  have hsplit_any (x : AdaptiveRetrieval.Vec d) :
      ‖x‖ ^ 2 = ‖WithLp.toLp 2 (P.mulVec x.ofLp)‖ ^ 2 +
        ‖WithLp.toLp 2 ((1 - P).mulVec x.ofLp)‖ ^ 2 := by
    let Px : AdaptiveRetrieval.Vec d := WithLp.toLp 2 (P.mulVec x.ofLp)
    let Qx : AdaptiveRetrieval.Vec d := WithLp.toLp 2 ((1 - P).mulVec x.ofLp)
    have hsum : Px + Qx = x := by
      ext a
      simp [Px, Qx, Matrix.sub_mulVec]
    calc
      ‖x‖ ^ 2 = ‖Px + Qx‖ ^ 2 := by rw [hsum]
      _ = ‖Px‖ ^ 2 + ‖Qx‖ ^ 2 := by rw [norm_add_sq_real, horth_any x x]; ring
  have hP_le : ‖Pu‖ ^ 2 ≤ ‖u‖ ^ 2 := by linarith [hsplit_any u, sq_nonneg ‖WithLp.toLp 2 ((1 - P).mulVec u.ofLp)‖]
  have hQ_le : ‖Qv‖ ^ 2 ≤ ‖v‖ ^ 2 := by linarith [hsplit_any v, sq_nonneg ‖WithLp.toLp 2 (P.mulVec v.ofLp)‖]
  have hu2 : ‖u‖ ^ 2 ≤ M ^ 2 := pow_le_pow_left₀ (norm_nonneg u) hu 2
  have hv2 : ‖v‖ ^ 2 ≤ M ^ 2 := pow_le_pow_left₀ (norm_nonneg v) hv 2
  exact ⟨hpyth, by linarith⟩

/-- Metric projection (radial clipping) onto the closed Euclidean ball of radius `M`. -/
def radialClip {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] (M : ℝ) (y : E) : E :=
  if ‖y‖ ≤ M then y else (M / ‖y‖) • y

/-- Radial clipping ALWAYS enforces `‖radialClip M y‖ ≤ M` for any `M ≥ 0`. -/
theorem radialClipNormLe {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {M : ℝ} (hM : 0 ≤ M) (y : E) : ‖radialClip M y‖ ≤ M := by
  unfold radialClip
  split_ifs with h
  · exact h
  · have hy : 0 < ‖y‖ := lt_of_le_of_lt hM (not_le.mp h)
    rw [norm_smul, Real.norm_of_nonneg (div_nonneg hM hy.le), div_mul_cancel₀ _ hy.ne']

/-- Metric-projection non-expansiveness theorem (Hilbert audited): for any `M ≥ 0` and any convex
target vector `z` with `‖z‖ ≤ M` (in particular exact softmax cell output `o_exact`), radial
clipping onto the ball of radius `M` NEVER increases Euclidean error:
`‖radialClip M y - z‖ ≤ ‖y - z‖`. -/
theorem radialClipNonexpansive {d : ℕ} {M : ℝ} (hM : 0 ≤ M)
    (y z : AdaptiveRetrieval.Vec d) (hz : ‖z‖ ≤ M) :
    ‖radialClip M y - z‖ ≤ ‖y - z‖ := by
  unfold radialClip
  split_ifs with h
  · exact le_rfl
  · have hy : 0 < ‖y‖ := lt_of_le_of_lt hM (not_le.mp h)
    set r := ‖y‖
    set t := M / r
    have ht0 : 0 ≤ t := div_nonneg hM hy.le
    have ht1 : t < 1 := (div_lt_one hy).mpr (not_le.mp h)
    have htr : t * r = M := div_mul_cancel₀ M hy.ne'
    have hcs : inner ℝ y z ≤ t * r ^ 2 := by
      calc
        inner ℝ y z ≤ |inner ℝ y z| := le_abs_self _
        _ ≤ ‖y‖ * ‖z‖ := abs_real_inner_le_norm y z
        _ ≤ r * M := mul_le_mul_of_nonneg_left hz hy.le
        _ = t * r ^ 2 := by rw [← htr]; ring
    have hsq : ‖t • y - z‖ ^ 2 ≤ ‖y - z‖ ^ 2 := by
      rw [norm_sub_sq_real, norm_sub_sq_real, norm_smul, Real.norm_of_nonneg ht0,
        inner_smul_left, conj_trivial]
      have hdiff :
          (r ^ 2 - 2 * inner ℝ y z + ‖z‖ ^ 2) - ((t * r) ^ 2 - 2 * (t * inner ℝ y z) + ‖z‖ ^ 2) =
            (1 - t) * ((1 + t) * r ^ 2 - 2 * inner ℝ y z) := by ring
      have hnn : 0 ≤ (1 - t) * ((1 + t) * r ^ 2 - 2 * inner ℝ y z) :=
        mul_nonneg (by linarith) (by nlinarith)
      linarith
    have hrt := Real.sqrt_le_sqrt hsq
    rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (norm_nonneg _)] at hrt

/-- Exact Phase 2B projected rank-`r` cross-moment residual certificate (Hilbert audited):
under `max_{i ∈ u} |x i - bar_x| ≤ D` and `∑_{i ∈ u} ‖v_perp i‖ ≤ ρ_perp`, the projection error
obeys `‖(b / |u|) • ∑_{i ∈ u} (x i - bar_x) • v_perp i‖ ≤ (|b| / |u|) * D * ρ_perp`. -/
theorem projResidualCert {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (u : Cell) (x : ℕ → ℝ) (vPerp : ℕ → E) (b D ρPerp : ℝ)
    (hD : 0 ≤ D) (hx : ∀ i ∈ u, |x i - meanLogit x u| ≤ D)
    (hρ : (∑ i ∈ u, ‖vPerp i‖) ≤ ρPerp) :
    ‖(b / (u.card : ℝ)) • ∑ i ∈ u, (x i - meanLogit x u) • vPerp i‖ ≤
      (|b| / (u.card : ℝ)) * D * ρPerp := by
  have hn : (0 : ℝ) ≤ u.card := Nat.cast_nonneg _
  rw [norm_smul, Real.norm_eq_abs, abs_div, abs_of_nonneg hn]
  have hsum :
      ‖∑ i ∈ u, (x i - meanLogit x u) • vPerp i‖ ≤ D * ρPerp := by
    calc
      ‖∑ i ∈ u, (x i - meanLogit x u) • vPerp i‖
          ≤ ∑ i ∈ u, ‖(x i - meanLogit x u) • vPerp i‖ := norm_sum_le _ _
      _ = ∑ i ∈ u, |x i - meanLogit x u| * ‖vPerp i‖ := by
          refine sum_congr rfl fun i _ => ?_
          rw [norm_smul, Real.norm_eq_abs]
      _ ≤ ∑ i ∈ u, D * ‖vPerp i‖ :=
          sum_le_sum fun i hi => mul_le_mul_of_nonneg_right (hx i hi) (norm_nonneg _)
      _ = D * ∑ i ∈ u, ‖vPerp i‖ := by rw [← mul_sum]
      _ ≤ D * ρPerp := mul_le_mul_of_nonneg_left hρ hD
  calc
    |b| / (u.card : ℝ) * ‖∑ i ∈ u, (x i - meanLogit x u) • vPerp i‖
        ≤ |b| / (u.card : ℝ) * (D * ρPerp) :=
          mul_le_mul_of_nonneg_left hsum (div_nonneg (abs_nonneg b) hn)
    _ = |b| / (u.card : ℝ) * D * ρPerp := by ring

/-! ## §5. WideRow Certificates, Stochastic Composition & 7-Architecture Transitive `HubSpec` Bridge -/

section HubBridge
variable {d T : ℕ}

/-- Raw dot-product score for a bridge row. -/
def raw (a : DenseAttentionBridge.Row d T) (i : ℕ) : ℝ := dot a.q (a.k i)

/-- Empirical mean score over a cell `u`. -/
def avg (a : DenseAttentionBridge.Row d T) : Cell → ℝ := meanLogit (raw a)

/-- Empirical population score variance over a cell `u`. -/
def varianceOn (a : DenseAttentionBridge.Row d T) (u : Cell) : ℝ :=
  meanLogit (fun i => (raw a i - avg a u) ^ 2) u

/-- Exact cell log-MGF excess `log ((1/|u|) ∑_{i ∈ u} exp (x_i - bar_x))`. -/
def corrOn (a : DenseAttentionBridge.Row d T) (u : Cell) : ℝ :=
  log (meanLogit (fun i => exp (raw a i - avg a u)) u)

/-- Certified wide-cell attention row carrying per-cell slack cap `C` (`0` on wide cells!),
variance certificate `V`, MGF-excess certificate `H`, strictly interior convex tilt `b`, and
value bound `M`. -/
structure WideRow (d T : ℕ) where
  /-- Underlying certified partition row from `DenseAttentionBridge`. -/
  a : DenseAttentionBridge.Row d T
  /-- Per-cell additive slack cap (`0` on wide cells for zero constant slack!). -/
  C : Cell → ℝ
  /-- Certified score-variance upper bound. -/
  V : Cell → ℝ
  /-- Certified log-MGF excess upper bound. -/
  H : Cell → ℝ
  /-- Strictly interior convex-tilt slope (`b u * (bar_x - lo) ≤ 1/2`). -/
  b : Cell → ℝ
  /-- Value magnitude bound `∀ i < T, |v i| ≤ M`. -/
  M : ℝ
  /-- Proof that values lie in `[-M, M]`. -/
  hv : ∀ i < T, |a.v i| ≤ M
  /-- Nonnegativity of `M`. -/
  hm : 0 ≤ M
  /-- Soundness of variance and log-MGF excess bounds on every cover cell. -/
  enclosure : ∀ u ∈ a.cells, varianceOn a u ≤ V u ∧ corrOn a u ≤ H u
  /-- Admissibility of `(C, V, H, b)` guaranteeing strictly positive weights `≥ 1/2`. -/
  cert : ∀ u ∈ a.cells,
    0 ≤ C u ∧ 0 ≤ V u ∧ 0 ≤ H u ∧ 0 ≤ b u ∧ b u * (avg a u - a.lo u) ≤ 1 / 2

/-- Emitted per-token effective logit inside cell `u`. -/
def score (r : WideRow d T) (u : Cell) (s : ℝ) : ℝ :=
  massScore (r.C u) (avg r.a u) (r.V u) (r.H u) + log (1 + r.b u * (s - avg r.a u))

/-- Exact dense query-key score vector on `Fin T`. -/
def denseX (r : WideRow d T) : RVec T := fun i => raw r.a i

/-- Emitted score vector induced by the wide-cell surrogate across the disjoint cover. -/
def emitted (r : WideRow d T) : RVec T := fun i =>
  ∑ u ∈ r.a.cells, if i.val ∈ u then score r u (denseX r i) else 0

/-- Per-cell worst-case pointwise logit envelope error. -/
def envErr (r : WideRow d T) (u : Cell) : ℝ :=
  let l := r.a.lo u
  let h := l + r.a.width u
  max (h - score r u l) (score r u h - l)

/-- Two-endpoint cell mass cap `max (cellMass denseX u) (cellMass emitted u)`. -/
def both (r : WideRow d T) (u : Cell) : ℝ :=
  max (cellMass (denseX r) u) (cellMass (emitted r) u)

/-- Mass-weighted row error certificate. -/
def wideCost (r : WideRow d T) : ℝ := weighted r.a.cells (both r) (envErr r)

/-- Signed attention output discrepancy between emitted surrogate and exact dense readout. -/
def wideDrift (r : WideRow d T) : ℝ :=
  readout (emitted r) (fun i => r.a.v i) - readout (denseX r) (fun i => r.a.v i)

/-- Exact positive exponential weight emitted for each token `i ∈ u`. -/
theorem expScore (r : WideRow d T) (u : Cell) (hu : u ∈ r.a.cells)
    (i : ℕ) (hi : i ∈ u) :
    exp (score r u (raw r.a i)) =
      exp (massScore (r.C u) (avg r.a u) (r.V u) (r.H u)) *
        (1 + r.b u * (raw r.a i - avg r.a u)) := by
  obtain ⟨_, _, _, hb, ha⟩ := r.cert u hu
  have h : r.a.lo u ≤ raw r.a i := (r.a.sound u hu i hi).1
  rw [score, exp_add, exp_log (by linarith [mul_le_mul_of_nonneg_left h hb])]

/-- Exact closed-cell partition mass conservation: the sum of emitted token weights across `u`
equals identically `|u| * exp (massScore (r.C u) (avg r.a u) (r.V u) (r.H u))`. -/
theorem emittedMass (r : WideRow d T) (u : Cell) (hu : u ∈ r.a.cells) :
    (∑ i ∈ u, exp (score r u (raw r.a i))) =
      (u.card : ℝ) * exp (massScore (r.C u) (avg r.a u) (r.V u) (r.H u)) := by
  have hn : 0 < (u.card : ℝ) := by exact_mod_cast (r.a.cover.live u hu).card_pos
  have hz : (∑ i ∈ u, (raw r.a i - avg r.a u)) = 0 := by
    rw [sum_sub_distrib, sum_const, nsmul_eq_mul, avg, meanLogit, mul_div_cancel₀ _ hn.ne', sub_self]
  rw [sum_congr rfl (expScore r u hu), ← mul_sum, sum_add_distrib, ← mul_sum, hz]
  simp [mul_comm]

/-- Exact-real unprojected cell-numerator identity: the emitted numerator over `u` equals
`exp (m_cert u) * (sum_v + b u * crossMoment_u)`, matching unprojected GPU `K2b` with matching
parameters and zero or separately accounted calibration (under exact or outward-rounded enclosure
endpoints). Phase 2B evaluates a projected moment `R_g = C_g U` with optional radial clipping or
mean fallback, whose discrepancy from this unprojected numerator is bounded separately by
`projResidualCert` and `radialClipNonexpansive`. -/
theorem emittedNumerator (r : WideRow d T) (u : Cell) (hu : u ∈ r.a.cells) :
    (∑ i ∈ u, exp (score r u (raw r.a i)) * r.a.v i) =
      exp (massScore (r.C u) (avg r.a u) (r.V u) (r.H u)) *
        ((∑ i ∈ u, r.a.v i) + r.b u * ∑ i ∈ u, (raw r.a i - avg r.a u) * r.a.v i) := by
  have hterm : ∀ i ∈ u,
      exp (score r u (raw r.a i)) * r.a.v i =
        exp (massScore (r.C u) (avg r.a u) (r.V u) (r.H u)) *
          (r.a.v i + r.b u * ((raw r.a i - avg r.a u) * r.a.v i)) := by
    intro i hi
    rw [expScore r u hu i hi]
    ring
  rw [sum_congr rfl hterm, ← mul_sum, sum_add_distrib, ← mul_sum]

/-- Certified per-cell log-partition accuracy, zero-slack non-inflation, and Samuelson score
envelope directly driven by `WideRow.enclosure` (`varianceOn ≤ V` and `corrOn ≤ H`):
1. `|log Z_emit - log Z_dense| ≤ H u - boost (min (C u) (V u / 2)) (H u)`,
2. `log Z_emit ≤ log Z_dense + C u` (so `C u = 0 → Z_emit ≤ Z_dense`, zero phantom inflation!),
3. Every token `i ∈ u` obeys `raw r.a i ≤ avg r.a u + √((|u| - 1) * V u)`. -/
theorem cellLogMassCert (r : WideRow d T) (u : Cell) (hu : u ∈ r.a.cells) :
    let zEmit := ∑ i ∈ u, exp (score r u (raw r.a i))
    let zDense := ∑ i ∈ u, exp (raw r.a i)
    |log zEmit - log zDense| ≤
      r.H u - boost (min (r.C u) (r.V u / 2)) (r.H u) ∧
    log zEmit ≤ log zDense + r.C u ∧
    (r.C u = 0 → zEmit ≤ zDense) ∧
    ∀ i ∈ u, raw r.a i ≤ avg r.a u + √(((u.card : ℝ) - 1) * r.V u) := by
  intro zEmit zDense
  obtain ⟨hV, hH⟩ := r.enclosure u hu
  obtain ⟨hC0, hV0, hH0, _, _⟩ := r.cert u hu
  have hlive := r.a.cover.live u hu
  have hn : 0 < (u.card : ℝ) := by exact_mod_cast hlive.card_pos
  have hzE : zEmit = (u.card : ℝ) * exp (massScore (r.C u) (avg r.a u) (r.V u) (r.H u)) :=
    emittedMass r u hu
  have hlogE : log zEmit = log (u.card : ℝ) + massScore (r.C u) (avg r.a u) (r.V u) (r.H u) := by
    rw [hzE, log_mul hn.ne' (exp_pos _).ne', log_exp]
  have hzD_factor :
      zDense = (u.card : ℝ) * exp (avg r.a u) *
        meanLogit (fun i => exp (raw r.a i - avg r.a u)) u := by
    have hsplit (i : ℕ) : exp (raw r.a i) = exp (avg r.a u) * exp (raw r.a i - avg r.a u) := by
      rw [← exp_add]; ring_nf
    unfold zDense meanLogit
    simp_rw [hsplit, ← mul_sum]
    field_simp [hn.ne']
  have hmeanExp_pos : 0 < meanLogit (fun i => exp (raw r.a i - avg r.a u)) u :=
    div_pos (sum_pos (fun _ _ => exp_pos _) hlive) hn
  have hlogD : log zDense = log (u.card : ℝ) + avg r.a u + corrOn r.a u := by
    rw [hzD_factor, log_mul (mul_pos hn (exp_pos _)).ne' hmeanExp_pos.ne',
      log_mul hn.ne' (exp_pos _).ne', log_exp, corrOn]
  have hcorr_nn : 0 ≤ corrOn r.a u := by
    have hsum0 : (∑ i ∈ u, (raw r.a i - avg r.a u)) = 0 := by
      rw [sum_sub_distrib, sum_const, nsmul_eq_mul, avg, meanLogit, mul_div_cancel₀ _ hn.ne',
        sub_self]
    have hge1 : (1 : ℝ) ≤ meanLogit (fun i => exp (raw r.a i - avg r.a u)) u := by
      rw [meanLogit, one_le_div hn]
      have h1 : (u.card : ℝ) = ∑ i ∈ u, (1 + (raw r.a i - avg r.a u)) := by
        rw [sum_add_distrib, sum_const, nsmul_eq_mul, mul_one, hsum0, add_zero]
      rw [h1]
      exact sum_le_sum fun i _ => by linarith [add_one_le_exp (raw r.a i - avg r.a u)]
    exact log_nonneg hge1
  have hbb := boostBox (B := min (r.C u) (r.V u / 2)) (le_min hC0 (by positivity)) hH0
  have hbC : boost (min (r.C u) (r.V u / 2)) (r.H u) ≤ r.C u :=
    hbb.2.1.trans (min_le_left _ _)
  have hdiff : log zEmit - log zDense =
      boost (min (r.C u) (r.V u / 2)) (r.H u) - corrOn r.a u := by
    rw [hlogE, hlogD, massScore]
    ring
  have habs : |log zEmit - log zDense| ≤
      r.H u - boost (min (r.C u) (r.V u / 2)) (r.H u) := by
    rw [hdiff, abs_le]
    constructor <;> linarith [hbb.1, hbb.2.2, hcorr_nn, hH]
  have hleC : log zEmit ≤ log zDense + r.C u := by linarith [hdiff, hbC, hcorr_nn]
  have hzero : r.C u = 0 → zEmit ≤ zDense := by
    intro hc0
    have hlog_le : log zEmit ≤ log zDense := by linarith [hleC, hc0]
    have hzE_pos : 0 < zEmit := by rw [hzE]; positivity
    have hzD_pos : 0 < zDense := sum_pos (fun _ _ => exp_pos _) hlive
    exact (log_le_log_iff hzE_pos hzD_pos).mp hlog_le
  exact ⟨habs, hleC, hzero, fun i hi => samuelsonUpperTight i hi hV⟩

/-- Pointwise token logit error bounded by per-cell `envErr`. -/
theorem tokenBound (r : WideRow d T) (u : Cell) (hu : u ∈ r.a.cells)
    (i : Fin T) (hi : i.val ∈ u) : |emitted r i - denseX r i| ≤ envErr r u := by
  have eq : emitted r i = score r u (denseX r i) := by
    unfold emitted
    rw [sum_eq_single_of_mem u hu, ite_eq_left hi]
    exact fun v hv ne => ite_eq_right fun hj => ne (r.a.cover.unique v hv u hu i hj hi)
  have hx : r.a.lo u ≤ denseX r i ∧ denseX r i ≤ r.a.lo u + r.a.width u := r.a.sound u hu i hi
  obtain ⟨_, _, _, hb, ha⟩ := r.cert u hu
  have mono (x y : ℝ) (hl : r.a.lo u ≤ x) (hxy : x ≤ y) : score r u x ≤ score r u y := by
    have h1 := mul_le_mul_of_nonneg_left hl hb
    have h2 := mul_le_mul_of_nonneg_left hxy hb
    unfold score
    exact add_le_add le_rfl (log_le_log (by linarith) (by linarith))
  rw [eq, abs_le]
  exact ⟨by linarith [mono _ _ le_rfl hx.1,
      show r.a.lo u + r.a.width u - score r u (r.a.lo u) ≤ envErr r u from le_max_left _ _],
    by linarith [mono _ _ hx.1 hx.2,
      show score r u (r.a.lo u + r.a.width u) - r.a.lo u ≤ envErr r u from le_max_right _ _]⟩

/-- Complete row-level log-partition, forward-KL, TV, and value-output error certificate for any
`WideRow`. -/
theorem wideBound (ht : 0 < T) (r : WideRow d T) :
    |logSumExp (emitted r) - logSumExp (denseX r)| ≤ wideCost r ∧
    klSoftmax (denseX r) (emitted r) ≤ 2 * wideCost r ∧
    (∑ i, |softmaxVec (emitted r) i - softmaxVec (denseX r) i|) / 2 ≤ wideCost r ∧
    |wideDrift r| ≤ 2 * wideCost r * r.M := by
  have h := massWeighted r.a.cover ht (denseX r) (emitted r) (both r) (envErr r)
    (tokenBound r) (fun _ _ => ⟨le_max_left _ _, le_max_right _ _⟩)
  have l := route ht (denseX r) (emitted r) (fun i => r.a.v i) (fun i => r.a.v i) r.M 0
    (fun i => by rw [Real.norm_eq_abs]; exact r.hv i i.isLt) (by simp)
  rw [zero_add, Real.norm_eq_abs] at l
  exact ⟨h.1, h.2.1, h.2.2.1,
    l.trans (mul_le_mul_of_nonneg_right (by unfold wideCost; linarith [h.2.2.1]) r.hm)⟩

/-- Multi-layer wide-cell transport law on any `HubSpec`: propagates certified `WideRow` drifts
to exact greedy argmax preservation (`exactGreedyEquiv`), Pinsker/KL bound (`probAccuracyGap`),
and full stochastic temperature/slice decoding certificates (`Decoding` from Module `#61`). -/
def WideLaw (H : HubSpec) : Prop :=
  ∀ (T L : ℕ) (_ : 0 < T) (hv : 0 < H.vocab) (r : ℕ → WideRow H.d T)
    (z : ℕ → RVec H.vocab) (J e : ℕ → ℝ),
    (∀ l < L, 0 ≤ J l) →
    (∀ l < L, ∀ i j, (z (l + 1) j - z (l + 1) i) - (z l j - z l i) ≤
      J l * |wideDrift (r l)| + e l) →
    let R := ∑ l ∈ range L, (J l * (2 * wideCost (r l) * (r l).M) + e l)
    let w := greedyArgmax hv (z 0)
    (∀ i j, (z L j - z 0 j) - (z L i - z 0 i) ≤ R) ∧
    ((∀ j, j ≠ w → z 0 j + R < z 0 w) → w = greedyArgmax hv (z L)) ∧
    Real.sqrt (klSoftmax (z 0) (z L) / 2) ≤ R / 4 ∧
    ∀ τ : ℝ, 0 < τ → AttentionAccuracyAndScalingLaw.Decoding hv (z 0) (z L) R τ

/-- Transitive 7-architecture master theorem across ALL 7 real architectures in
`DenseAttentionBridge.family`, inheriting `Certified`, executable `HubModel`, `TailTightened`,
Module `#61` `LayerLaw` + `HorizonLaw` + `AllocationLaw` + `StochasticExample`, AND `WideLaw`. -/
theorem sevenWideCellVarianceBridge (H : HubSpec) (h : H ∈ DenseAttentionBridge.family) :
    Certified H ∧ Nonempty (HubModel H) ∧ TailTightened H ∧
    LayerLaw H ∧ HorizonLaw H.vocab ∧
    (∃ hv : 0 < H.vocab, AllocationLaw hv ∧ StochasticExample H hv) ∧ WideLaw H := by
  obtain ⟨c, a, t, _, ly, hor, al, _⟩ := sevenStochasticAttentionBridge H h
  refine ⟨c, a, t, ly, hor, al, ?_⟩
  intro T L ht hv r z J e hj step R w
  have oscB (i j) : (z L j - z 0 j) - (z L i - z 0 i) ≤ R := by
    rw [show z L j - z 0 j - (z L i - z 0 i) = (z L j - z L i) - (z 0 j - z 0 i) by ring,
      ← sum_range_sub (fun l => z l j - z l i)]
    refine sum_le_sum fun l hl => ?_
    have hlt := mem_range.mp hl
    exact (step l hlt i j).trans
      (add_le_add_left (mul_le_mul_of_nonneg_left (wideBound ht (r l)).2.2.2 (hj l hlt)) _)
  obtain ⟨_, hal, _⟩ := al
  have hdec (τ : ℝ) (hτ : 0 < τ) : AttentionAccuracyAndScalingLaw.Decoding hv (z 0) (z L) R τ := by
    have hall := hal (ι := Unit) (fun _ => 1) (fun _ => 1) (fun _ => by norm_num) 1 1 (R - 1)
      zero_lt_one zero_lt_one
    have hR' : (1 : ℝ) / (1 / ∑ _ : Unit, ((1 : ℝ) * 1) ^ ((1 : ℝ) + 1)⁻¹) ^ ((1 : ℝ) + 1) +
        (R - 1) = R := by
      norm_num
    have hEa : (∑ _ : Unit, (1 : ℝ) * 1 /
        ((1 / ∑ _ : Unit, ((1 : ℝ) * 1) ^ ((1 : ℝ) + 1)⁻¹) *
          ((1 : ℝ) * 1) ^ ((1 : ℝ) + 1)⁻¹) ^ (1 : ℝ)) + (R - 1) = R :=
      hall.2.2.1.trans hR'
    have hd := (hall.2.2.2.2 (z 0) (z L) τ hτ (fun i j => (oscB i j).trans_eq hEa.symm)).1
    rwa [hR'] at hd
  exact ⟨oscB, exactGreedyEquiv hv _ _ R oscB,
    (probAccuracyGap hv _ _ (fun _ => 0) R oscB (by simp)).2.2.2.1, hdec⟩

/-- Non-vacuity check: every architecture in `DenseAttentionBridge.family` has positive hidden
dimension and vocabulary size. -/
theorem familyLive (H : HubSpec) (h : H ∈ DenseAttentionBridge.family) :
    0 < H.d ∧ 0 < H.vocab := by
  have ok : DenseAttentionBridge.family.all (fun X => decide (0 < X.d ∧ 0 < X.vocab)) = true := by
    decide
  exact of_decide_eq_true (List.all_eq_true.mp ok H h)

/-- Multi-step stochastic rollout horizon certificate composing `WideLaw`
(`sevenWideCellVarianceBridge`) with Module `#61`'s `HorizonLaw`: for any
`H ∈ DenseAttentionBridge.family`, any temperature `τ > 0`, and dense/wide-cell prefix logit
trajectories `(z₀, zL)` whose step-`t`, suffix-`w` multi-layer `WideRow` perturbation budget is
`R t w` with expected `tanh (R t w / (4 * τ)) ≤ δ t`, the `K`-step trajectory TV and every
outcome-set probability discrepancy are bounded by `∑ t ∈ range K, δ t`. -/
theorem wideStochasticHorizon (H : HubSpec) (h : H ∈ DenseAttentionBridge.family)
    (hv : 0 < H.vocab) {τ : ℝ} (hτ : 0 < τ)
    (z₀ zL : (m : ℕ) → (Fin m → Fin H.vocab) → RVec H.vocab)
    (K k : ℕ) (u : Fin k → Fin H.vocab) (δ : ℕ → ℝ)
    (R : (t : ℕ) → (Fin t → Fin H.vocab) → ℝ)
    (hstep : ∀ t ∈ range K, ∀ w : Fin t → Fin H.vocab,
      ∃ (T L : ℕ) (_ : 0 < T) (r : ℕ → WideRow H.d T) (z : ℕ → RVec H.vocab) (J e : ℕ → ℝ),
        z 0 = z₀ (k + t) (Fin.append u w) ∧
        z L = zL (k + t) (Fin.append u w) ∧
        (∀ l < L, 0 ≤ J l) ∧
        (∀ l < L, ∀ i j, (z (l + 1) j - z (l + 1) i) - (z l j - z l i) ≤
          J l * |wideDrift (r l)| + e l) ∧
        (∑ l ∈ range L, (J l * (2 * wideCost (r l) * (r l).M) + e l)) = R t w)
    (hexp : ∀ t ∈ range K,
      (∑ w, wordProb (fun m p => tempSoftmax τ (z₀ m p)) t k u w *
        Real.tanh (R t w / (4 * τ))) ≤ δ t) :
    let P : (m : ℕ) → (Fin m → Fin H.vocab) → RVec H.vocab := fun m p => tempSoftmax τ (z₀ m p)
    let Q : (m : ℕ) → (Fin m → Fin H.vocab) → RVec H.vocab := fun m p => tempSoftmax τ (zL m p)
    let D := ∑ t ∈ range K, δ t
    trajTV P Q K k u ≤ D ∧ Outcomes (wordProb P K k u) (wordProb Q K k u) D := by
  obtain ⟨_, _, _, _, hor, _, wl⟩ := sevenWideCellVarianceBridge H h
  intro P Q D
  refine hor P Q (fun m p => tempSoftmaxProb hv τ (z₀ m p))
    (fun m p => tempSoftmaxProb hv τ (zL m p)) K k u δ
    (fun t w => Real.tanh (R t w / (4 * τ))) (fun t ht w => ?_) hexp
  obtain ⟨T, L, hT, r, z, J, e, hz0, hzL, hJ, hinc, hReq⟩ := hstep t ht w
  have hdec := (wl T L hT hv r z J e hJ hinc).2.2.2 τ hτ
  rw [hz0, hzL, hReq] at hdec
  exact hdec.2.1

/-- Abstract admissible positive-cap `WideRow` witness (`w = 2`, `c = 1/2`, `V = 1`, `H = 1`,
`b = 1/2 -> massScore = 1/2`; independent of production's `w ≤ 1` narrow-cell gate, which is
witnessed separately by `wideExampleNarrowProd`). -/
theorem wideExample (hd : 0 < d) :
    ∃ r : WideRow d 2, range 2 ∈ r.a.cells ∧
      raw r.a 0 = -1 ∧ raw r.a 1 = 1 ∧ r.b (range 2) = 1 / 2 ∧
      massScore (r.C (range 2)) (avg r.a (range 2)) (r.V (range 2)) (r.H (range 2)) = 1 / 2 := by
  let q : RVec d := fun x => if x = ⟨0, hd⟩ then 1 else 0
  let k : Stream d := fun i _ => if i = 0 then -1 else 1
  have eq (i) : dot q (k i) = if i = 0 then -1 else 1 := by
    simp [dot, q, k]
  have co : Cover {range 2} (range 2) 1 := by
    constructor <;> simp
  let a : DenseAttentionBridge.Row d 2 :=
    ⟨1, {range 2}, co, q, k, fun i => if i = 0 then -1 else 1, fun _ => -1, fun _ => 2, by
      intro u _ i _
      simp only [eq]
      split <;> norm_num⟩
  have e0 : raw a 0 = -1 := eq 0
  have e1 : raw a 1 = 1 := eq 1
  have m : avg a (range 2) = 0 := by
    norm_num [avg, meanLogit, sum_range_succ, e0, e1]
  have v : varianceOn a (range 2) = 1 := by
    norm_num [varianceOn, meanLogit, m, sum_range_succ, e0, e1]
  have h : corrOn a (range 2) ≤ 1 := by
    rw [corrOn, m, meanLogit, sum_range_succ, sum_range_succ]
    simp only [range_zero, sum_empty, zero_add, sub_zero, e0, e1, card_range]
    push_cast
    have l := exp_le_exp.mpr (show (-1 : ℝ) ≤ 1 by norm_num)
    rw [log_le_iff_le_exp (by positivity)]
    linarith
  let r : WideRow d 2 :=
    ⟨a, fun _ => 1 / 2, fun _ => 1, fun _ => 1, fun _ => 1 / 2, 1,
      by
        intro i _
        change |if i = 0 then (-1 : ℝ) else 1| ≤ 1
        split <;> norm_num,
      le_of_lt zero_lt_one,
      by
        intro u hu
        obtain rfl := mem_singleton.mp (show u ∈ ({range 2} : Cells) from hu)
        exact ⟨v.le, h⟩,
      by
        intro u hu
        obtain rfl := mem_singleton.mp (show u ∈ ({range 2} : Cells) from hu)
        rw [m]
        change (0 : ℝ) ≤ 1 / 2 ∧ (0 : ℝ) ≤ 1 ∧ 0 ≤ (1 : ℝ) ∧ 0 ≤ (1 : ℝ) / 2 ∧
          1 / 2 * (0 - (-1 : ℝ)) ≤ 1 / 2
        norm_num⟩
  refine ⟨r, mem_singleton_self _, e0, e1, rfl, ?_⟩
  change massScore (1 / 2) (avg a (range 2)) 1 1 = 1 / 2
  rw [m]
  norm_num [massScore, boost]

/-- Non-vacuous zero-slack wide-cell `WideRow` witness (`c = 0`, width `700`, `bar_x = 0`,
`b = beta 700 = 1/700 > 0`, exact `m_cert = bar_x = 0`, zero constant positive slack!). -/
theorem wideExampleZeroSlack (hd : 0 < d) :
    ∃ r : WideRow d 2, range 2 ∈ r.a.cells ∧
      r.a.width (range 2) = 700 ∧ r.C (range 2) = 0 ∧
      r.b (range 2) = beta 700 ∧
      massScore (r.C (range 2)) (avg r.a (range 2)) (r.V (range 2)) (r.H (range 2)) = 0 := by
  let q : RVec d := fun x => if x = ⟨0, hd⟩ then 1 else 0
  let k : Stream d := fun i _ => if i = 0 then -350 else 350
  have eq (i) : dot q (k i) = if i = 0 then -350 else 350 := by
    simp [dot, q, k]
  have co : Cover {range 2} (range 2) 1 := by
    constructor <;> simp
  let a : DenseAttentionBridge.Row d 2 :=
    ⟨1, {range 2}, co, q, k, fun i => if i = 0 then -1 else 1, fun _ => -350, fun _ => 700, by
      intro u _ i _
      simp only [eq]
      split <;> norm_num⟩
  have e0 : raw a 0 = -350 := eq 0
  have e1 : raw a 1 = 350 := eq 1
  have m : avg a (range 2) = 0 := by
    norm_num [avg, meanLogit, sum_range_succ, e0, e1]
  have v : varianceOn a (range 2) = 122500 := by
    norm_num [varianceOn, meanLogit, m, sum_range_succ, e0, e1]
  have h : corrOn a (range 2) ≤ 350 := by
    rw [corrOn, m, meanLogit, sum_range_succ, sum_range_succ]
    simp only [range_zero, sum_empty, zero_add, sub_zero, e0, e1, card_range]
    push_cast
    have l := exp_le_exp.mpr (show (-350 : ℝ) ≤ 350 by norm_num)
    rw [log_le_iff_le_exp (by positivity)]
    linarith
  let r : WideRow d 2 :=
    ⟨a, fun _ => 0, fun _ => 122500, fun _ => 350, fun _ => beta 700, 1,
      by
        intro i _
        change |if i = 0 then (-1 : ℝ) else 1| ≤ 1
        split <;> norm_num,
      le_of_lt zero_lt_one,
      by
        intro u hu
        obtain rfl := mem_singleton.mp (show u ∈ ({range 2} : Cells) from hu)
        exact ⟨v.le, h⟩,
      by
        intro u hu
        obtain rfl := mem_singleton.mp (show u ∈ ({range 2} : Cells) from hu)
        rw [m]
        have hb := guardedBeta 350
        have h700 : (2 : ℝ) * 350 = 700 := by norm_num
        rw [h700] at hb
        refine ⟨le_rfl, by norm_num, by norm_num, hb.1.le, ?_⟩
        linarith [hb.2.2.1]⟩
  refine ⟨r, mem_singleton_self _, rfl, rfl, rfl, ?_⟩
  change massScore 0 (avg a (range 2)) 122500 350 = 0
  rw [m]
  exact massScoreZeroSlack (by norm_num) (by norm_num)

/-- Non-vacuous production narrow-cell `WideRow` witness matching the exact `w ≤ 1` production
narrow-cell boost rule (`x = ±1/4`, `w = 1/2 ≤ 1`, `C = 1/64 = w²/16`, `V = 1/16`, `H = 1/4`,
`b = beta (1/2) = 1 -> massScore = 1/64 = w²/16`). -/
theorem wideExampleNarrowProd (hd : 0 < d) :
    ∃ r : WideRow d 2, range 2 ∈ r.a.cells ∧
      r.a.width (range 2) = 1 / 2 ∧ r.a.width (range 2) ≤ 1 ∧
      r.C (range 2) = (r.a.width (range 2)) ^ 2 / 16 ∧
      r.b (range 2) = 1 ∧
      massScore (r.C (range 2)) (avg r.a (range 2)) (r.V (range 2)) (r.H (range 2)) = 1 / 64 := by
  let q : RVec d := fun x => if x = ⟨0, hd⟩ then 1 else 0
  let k : Stream d := fun i _ => if i = 0 then -(1 / 4) else 1 / 4
  have eq (i) : dot q (k i) = if i = 0 then -(1 / 4) else 1 / 4 := by
    simp [dot, q, k]
  have co : Cover {range 2} (range 2) 1 := by
    constructor <;> simp
  let a : DenseAttentionBridge.Row d 2 :=
    ⟨1, {range 2}, co, q, k, fun i => if i = 0 then -1 else 1, fun _ => -(1 / 4), fun _ => 1 / 2, by
      intro u _ i _
      simp only [eq]
      split <;> norm_num⟩
  have e0 : raw a 0 = -(1 / 4) := eq 0
  have e1 : raw a 1 = 1 / 4 := eq 1
  have m : avg a (range 2) = 0 := by
    norm_num [avg, meanLogit, sum_range_succ, e0, e1]
  have v : varianceOn a (range 2) = 1 / 16 := by
    norm_num [varianceOn, meanLogit, m, sum_range_succ, e0, e1]
  have h : corrOn a (range 2) ≤ 1 / 4 := by
    rw [corrOn, m, meanLogit, sum_range_succ, sum_range_succ]
    simp only [range_zero, sum_empty, zero_add, sub_zero, e0, e1, card_range]
    push_cast
    have l := exp_le_exp.mpr (show -(1 / 4 : ℝ) ≤ 1 / 4 by norm_num)
    rw [log_le_iff_le_exp (by positivity)]
    linarith
  let r : WideRow d 2 :=
    ⟨a, fun _ => 1 / 64, fun _ => 1 / 16, fun _ => 1 / 4, fun _ => 1, 1,
      by
        intro i _
        change |if i = 0 then (-1 : ℝ) else 1| ≤ 1
        split <;> norm_num,
      le_of_lt zero_lt_one,
      by
        intro u hu
        obtain rfl := mem_singleton.mp (show u ∈ ({range 2} : Cells) from hu)
        exact ⟨v.le, h⟩,
      by
        intro u hu
        obtain rfl := mem_singleton.mp (show u ∈ ({range 2} : Cells) from hu)
        rw [m]
        change (0 : ℝ) ≤ 1 / 64 ∧ (0 : ℝ) ≤ 1 / 16 ∧ 0 ≤ (1 : ℝ) / 4 ∧ (0 : ℝ) ≤ 1 ∧
          1 * (0 - -(1 / 4 : ℝ)) ≤ 1 / 2
        norm_num⟩
  refine ⟨r, mem_singleton_self _, rfl, by norm_num, by norm_num [r, a], rfl, ?_⟩
  change massScore (1 / 64) (avg a (range 2)) (1 / 16) (1 / 4) = 1 / 64
  rw [m]
  norm_num [massScore, boost]

/-- Certified integer policy tuple `(w700DriftLbNum, w700DriftLbDen, defaultBeamFloor,
tiltMinWeightNum, tiltMinWeightDen, wideCellConstantSlackCap)` extracted directly by
`ExportSpecsV80Ext` via `Kernel.whnf`. -/
def policyTuple : ℕ × ℕ × ℕ × ℕ × ℕ × ℕ :=
  (307, 100, guard 32 2 4 5, 1, 2, 0)

/-- Exact kernel-extractable Module `#63` policy ledger. -/
theorem policyLedger : policyTuple = (307, 100, 4, 1, 2, 0) := by decide

/-- Direct semantic coupling tying every entry of `policyTuple` to the proven real-valued and
combinatorial theorems (`witness700`, `guard`, `guardedBeta`, `massScoreZeroSlack`). -/
theorem policyCertCoupling (a m V H : ℝ) (hv : 0 ≤ V) (hh : 0 ≤ H) :
    ((policyTuple.1 : ℝ) / (policyTuple.2.1 : ℝ)) < delta 700 (1 / 2) ∧
    policyTuple.2.2.1 = guard 32 2 4 5 ∧
    (∀ y ≥ -a, ((policyTuple.2.2.2.1 : ℝ) / (policyTuple.2.2.2.2.1 : ℝ)) ≤
      1 + beta (2 * a) * y) ∧
    massScore (policyTuple.2.2.2.2.2 : ℝ) m V H = m := by
  refine ⟨?_, rfl, ?_, ?_⟩
  · simpa [policyTuple] using witness700
  · intro y hy
    simpa [policyTuple] using (guardedBeta a).2.2.2.1 y hy
  · simpa [policyTuple] using massScoreZeroSlack (m := m) hv hh

end HubBridge

end
end Chord.V80.WideCellVarianceCert
