-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.HorizonParityAndEnvelopeCertV80

/-!
# Chord v8.0 Module 67 — Frequency-Decoupled Phase-Invariant RoPE Retrieval

Exact real-arithmetic (`ℝ`) formalization of frequency-decoupled, phase-invariant RoPE retrieval
envelopes over arbitrary `HubSpec` head dimensions (`2 * m ≤ H.d`), arbitrary frequency spectra
`ω : Fin m → ℝ`, and arbitrary scalar position schedules `pos : ℕ → ℝ` (covering integer positions,
partial RoPE, pure NoPE, and per-query scaled/chunked schedules; zero hardcoded model constants).

Scope boundaries:
- All bounds are proved in exact real arithmetic (`ℝ`) and do not model finite-precision FP32/FP16/BF16
  rounding, GPU kernels, or empirical benchmark latency/recall.
- Pair-norm horizon invariance (`pairInvariant`, `horizon67`, `dyadic67`) means rotation leaves each
  cell's pair-norm supremum unchanged; enlarging a cell can still increase the supremum if newly
  included raw keys have strictly larger pair norms.
- Directional ball-dominance bounds (`fixedAnchorDominance67`, `meanCenteredDominance67`) hold for
  aligned queries with positive norm products, not universally over all query directions.
- Global Cauchy-Schwarz comparison (`pairedCS67`, `global67`) compares the per-plane disk sum
  `∑ j, n2 (plane q j) * r j` against the aggregate per-plane norm radius `‖q‖ * √(∑ j, r j ^ 2)`,
  which can exceed a tight global ball radius `‖q‖ * max_{t ∈ u} ‖k t‖` when different keys attain
  different per-plane suprema; similarly, a slow-band chord bound is not universally tighter than a
  pure disk on every slow-band instance.
- Associative cell merges (`halfSpanMerge67`, `merge67`) apply under a shared residual center `c`
  and shared anchor `τ`.
- Transitive search guarantees (`search67`, `sevenRoPEPhaseInvariantBridge`, `bridgeWitness67`)
  establish competitor-set shrinkage and conditional target-pop membership under a sound priority
  run, not unconditional search termination or empirical recall.
-/

namespace Chord.V80.RoPEPhaseInvariantRetrieval
noncomputable section

open Chord Chord.V67 Chord.V70 Chord.V73 Chord.V73.UnifiedRep Chord.V73.GroupedPaged.Subquadratic
open Finset Real ParetoHub ExecutableHub AdaptiveRetrieval DenseAttentionBridge
open BridgeTailTightening AttentionAccuracyAndScalingLaw
open WideCellVarianceCert RoPEEnvelopeAndTiltCert HorizonParity

/-! ## 1. Chord geometry and sharp support on a symmetric arc -/
open RoPEEnvelopeAndTiltCert renaming rot2D → rot67

/-- Euclidean `ℓ₂` norm on a single 2D rotary plane `ℝ × ℝ`. -/
def n2 (v : ℝ × ℝ) : ℝ := √(v.1 ^ 2 + v.2 ^ 2)

/-- Signed planar rotation chord coefficient `2 * sin (θ / 2)` for angular displacement `θ`;
nonnegative on `[0, π]`, where `n2 (rot67 θ v - v) = chord θ * n2 v` holds for all `v : ℝ × ℝ`. -/
def chord (θ : ℝ) : ℝ := 2 * sin (θ / 2)

theorem n2_rot (a : ℝ) (v : ℝ × ℝ) : n2 (rot67 a v) = n2 v := by
  simpa only [n2, pow_two, dot2] using congrArg Real.sqrt (rotNormSq a v)

theorem n2_nonneg (v : ℝ × ℝ) : 0 ≤ n2 v := Real.sqrt_nonneg _

theorem n2_sq (v : ℝ × ℝ) : n2 v ^ 2 = v.1 ^ 2 + v.2 ^ 2 := Real.sq_sqrt (by positivity)

/-- Signed 2D cross term `q.2 * k.1 - q.1 * k.2` paired with `dot2 q k` in Lagrange's identity. -/
def det67 (q k : ℝ × ℝ) : ℝ := q.2 * k.1 - q.1 * k.2

theorem lagrange67 (q k : ℝ × ℝ) :
    dot2 q k ^ 2 + det67 q k ^ 2 = (n2 q * n2 k) ^ 2 := by
  rw [mul_pow, n2_sq, n2_sq, dot2, det67]
  ring

theorem dot_abs_le67 (q k : ℝ × ℝ) : |dot2 q k| ≤ n2 q * n2 k := by
  rw [← sq_le_sq₀ (abs_nonneg _) (mul_nonneg (n2_nonneg _) (n2_nonneg _)), sq_abs, ← lagrange67]
  exact le_add_of_nonneg_right (sq_nonneg _)

theorem dot_le (q k : ℝ × ℝ) : dot2 q k ≤ n2 q * n2 k :=
  (le_abs_self _).trans (dot_abs_le67 q k)

theorem chord_sq67 (θ : ℝ) : chord θ ^ 2 = 2 - 2 * cos θ := by
  rw [chord, mul_pow, Real.sin_sq_eq_half_sub, mul_div_cancel₀ _ (by norm_num : (2 : ℝ) ≠ 0)]
  ring

theorem chord_nonneg67 {φ : ℝ} (h : 0 ≤ φ) (hp : φ ≤ π) : 0 ≤ chord φ :=
  mul_nonneg (by norm_num) (Real.sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith))

theorem displacement67 (k : ℝ × ℝ) (θ : ℝ) :
    n2 (rot67 θ k - k) ^ 2 = (2 - 2 * cos θ) * n2 k ^ 2 := by
  simp only [n2_sq, Prod.fst_sub, Prod.snd_sub, rot67]
  linear_combination (k.1 ^ 2 + k.2 ^ 2) * Real.sin_sq_add_cos_sq θ

theorem chordDot (θ : ℝ) (v : ℝ × ℝ) :
    dot2 (rot67 θ v - v) (rot67 θ v - v) = (2 * sin (θ / 2)) ^ 2 * dot2 v v := by
  have e := displacement67 v θ
  rw [← chord_sq67, n2_sq, n2_sq] at e
  simpa only [chord, dot2, sq] using e

theorem chordNorm (θ : ℝ) (v : ℝ × ℝ) : n2 (rot67 θ v - v) = 2 * |sin (θ / 2)| * n2 v := by
  apply (sq_eq_sq₀ (n2_nonneg _) (mul_nonneg (by positivity) (n2_nonneg _))).mp
  rw [displacement67, ← chord_sq67, chord, mul_pow, mul_pow, mul_pow, sq_abs]

theorem displacement_le67 (k : ℝ × ℝ) {θ φ : ℝ} (ht : |θ| ≤ φ) (hp : φ ≤ π) :
    n2 (rot67 θ k - k) ≤ chord φ * n2 k := by
  have hc := chord_nonneg67 ((abs_nonneg θ).trans ht) hp
  rw [← sq_le_sq₀ (n2_nonneg _) (mul_nonneg hc (n2_nonneg _)), displacement67, mul_pow, chord_sq67]
  apply mul_le_mul_of_nonneg_right _ (sq_nonneg _)
  have h := Real.cos_le_cos_of_nonneg_of_le_pi (abs_nonneg θ) hp ht
  rw [Real.cos_abs] at h
  linarith

theorem arc67 (q k : ℝ × ℝ) {θ φ : ℝ} (ht : |θ| ≤ φ) (hp : φ ≤ π) :
    |dot2 q (rot67 θ k) - dot2 q k| ≤ chord φ * n2 q * n2 k := by
  rw [show dot2 q (rot67 θ k) - dot2 q k = dot2 q (rot67 θ k - k) by
        simp only [dot2, Prod.fst_sub, Prod.snd_sub]; ring, mul_comm (chord φ), mul_assoc]
  exact (dot_abs_le67 _ _).trans (mul_le_mul_of_nonneg_left (displacement_le67 k ht hp) (n2_nonneg _))

theorem sharp67 {φ : ℝ} (h : 0 ≤ φ) (hp : φ ≤ π) :
    ∃ q k : ℝ × ℝ, n2 q = 1 ∧ n2 k = 1 ∧ |dot2 q (rot67 φ k) - dot2 q k| = chord φ := by
  refine ⟨(-sin (φ / 2), cos (φ / 2)), (1, 0), ?_, by simp [n2], ?_⟩
  · simp [n2, Real.sin_sq_add_cos_sq]
  · rw [← abs_of_nonneg (chord_nonneg67 h hp)]
    congr 1
    have hs := Real.sin_sub φ (φ / 2)
    rw [show φ - φ / 2 = φ / 2 by ring] at hs
    simp only [dot2, rot67, chord]
    linear_combination -hs

theorem chord_values67 :
    chord (π / 3) = 1 ∧ chord (π / 2) = √2 ∧ chord π = 2 := by
  unfold chord
  rw [show π / 3 / 2 = π / 6 by ring, show π / 2 / 2 = π / 4 by ring,
      Real.sin_pi_div_six, Real.sin_pi_div_four, Real.sin_pi_div_two]
  exact ⟨by ring, by ring, by ring⟩

theorem crossover67 {φ : ℝ} (h : 0 ≤ φ) (hp : φ ≤ π) :
    (chord φ < 1 ↔ φ < π / 3) ∧ (chord φ ≤ 1 ↔ φ ≤ π / 3) := by
  have ha : φ / 2 ∈ Set.Icc (-(π / 2)) (π / 2) := ⟨by linarith, by linarith⟩
  have hb : π / 6 ∈ Set.Icc (-(π / 2)) (π / 2) := ⟨by linarith, by linarith⟩
  have hl := Real.strictMonoOn_sin.lt_iff_lt ha hb
  have hw := Real.strictMonoOn_sin.le_iff_le ha hb
  rw [Real.sin_pi_div_six] at hl hw
  unfold chord
  constructor <;> constructor <;> intro he <;> first
    | linarith [hl.mp (by linarith)]
    | linarith [hl.mpr (by linarith)]
    | linarith [hw.mp (by linarith)]
    | linarith [hw.mpr (by linarith)]

theorem arc_relative67 (q k : ℝ × ℝ) {a b φ : ℝ} (ht : |b - a| ≤ φ) (hp : φ ≤ π) :
    |dot2 (rot67 a q) (rot67 b k) - dot2 q k| ≤ chord φ * n2 q * n2 k := by
  rw [rotRelative]
  exact arc67 q k ht hp

theorem sector_eval67 (q k : ℝ × ℝ) (θ : ℝ) :
    dot2 q (rot67 θ k) = dot2 q k * cos θ + det67 q k * sin θ := by
  simp only [dot2, det67, rot67]
  ring

/-- Exact support value `max_{|θ| ≤ φ} dot2 q (rot67 θ k)` over a symmetric angular sector `[-φ, φ]`
for `0 ≤ φ ≤ π` (proved attained in `sector_max67`). -/
def sector67 (q k : ℝ × ℝ) (φ : ℝ) :=
  if n2 q * n2 k * cos φ ≤ dot2 q k then n2 q * n2 k
  else dot2 q k * cos φ + |det67 q k| * sin φ

theorem sector_max67 (q k : ℝ × ℝ) {φ : ℝ} (h : 0 ≤ φ) (hp : φ ≤ π) :
    IsGreatest ((fun θ => dot2 q (rot67 θ k)) '' {θ : ℝ | |θ| ≤ φ}) (sector67 q k φ) := by
  let r := n2 q * n2 k
  have hr : 0 ≤ r := mul_nonneg (n2_nonneg _) (n2_nonneg _)
  have phase : ∀ a b : ℝ, 0 ≤ a → a ≤ b → b ≤ π → r * cos b ≤ dot2 q k → dot2 q k ≤ r * cos a →
      ∃ t ∈ Set.Icc a b, ∀ x : ℝ, dot2 q k * cos x + |det67 q k| * sin x = r * cos (t - x) := by
    intro a b ha hab hb h₁ h₂
    obtain ⟨t, ht, he⟩ := intermediate_value_Icc' hab
      (f := fun x => r * cos x) (by fun_prop) (show dot2 q k ∈ Set.Icc _ _ from ⟨h₁, h₂⟩)
    have hs : |det67 q k| = r * sin t := by
      have ht' := Real.sin_nonneg_of_nonneg_of_le_pi (ha.trans ht.1) (ht.2.trans hb)
      rw [← sq_eq_sq₀ (abs_nonneg _) (mul_nonneg hr ht'), sq_abs]
      have hl : dot2 q k ^ 2 + det67 q k ^ 2 = r ^ 2 := lagrange67 q k
      rw [← he] at hl
      linear_combination hl - r ^ 2 * Real.sin_sq_add_cos_sq t
    refine ⟨t, ht, fun x => ?_⟩
    rw [hs, ← he, Real.cos_sub]
    ring
  have hit : ∀ t : ℝ, 0 ≤ t → t ≤ φ →
      dot2 q k * cos t + |det67 q k| * sin t ∈ (fun θ => dot2 q (rot67 θ k)) '' {θ : ℝ | |θ| ≤ φ} := by
    intro t ht htφ
    by_cases hd : 0 ≤ det67 q k
    · exact ⟨t, by simpa [abs_of_nonneg ht] using htφ, by simp only [sector_eval67, abs_of_nonneg hd]⟩
    · refine ⟨-t, by simpa [abs_of_nonneg ht] using htφ, ?_⟩
      simp only [sector_eval67, Real.cos_neg, Real.sin_neg, abs_of_neg (not_le.mp hd)]
      ring
  unfold sector67
  split
  next hi =>
    obtain ⟨t, ht, he⟩ := phase 0 φ le_rfl h hp hi (by simpa [r] using dot_le q k)
    have hm := hit t ht.1 ht.2
    rw [he, sub_self, Real.cos_zero, mul_one] at hm
    refine ⟨hm, ?_⟩
    rintro _ ⟨θ, _, rfl⟩
    simpa only [n2_rot] using dot_le q (rot67 θ k)
  next ho =>
    obtain ⟨t, ht, he⟩ := phase φ π h hp le_rfl (by simpa [r] using (abs_le.mp (dot_abs_le67 q k)).1)
      (le_of_not_ge ho)
    refine ⟨hit φ h le_rfl, ?_⟩
    rintro _ ⟨θ, (hθ : |θ| ≤ φ), rfl⟩
    calc
      _ ≤ dot2 q k * cos |θ| + |det67 q k| * sin |θ| := by
        simp only [sector_eval67, Real.cos_abs]
        apply add_le_add_right
        rw [← Real.abs_sin_eq_sin_abs_of_abs_le_pi (hθ.trans hp), ← abs_mul]
        exact le_abs_self _
      _ ≤ _ := by
        rw [he, he]
        exact mul_le_mul_of_nonneg_left (Real.cos_le_cos_of_nonneg_of_le_pi
          (sub_nonneg.mpr ht.1) ((sub_le_self _ (abs_nonneg θ)).trans ht.2) (by linarith)) hr

theorem sector_edge67 (q k : ℝ × ℝ) {φ : ℝ} (h : 0 ≤ φ) (hp : φ ≤ π)
    (out : dot2 q k ≤ n2 q * n2 k * cos φ) :
    sector67 q k φ = max (dot2 q (rot67 φ k)) (dot2 q (rot67 (-φ) k)) := by
  have hs := Real.sin_nonneg_of_nonneg_of_le_pi h hp
  rw [sector_eval67, sector_eval67, cos_neg, sin_neg, mul_neg, max_add_add_left,
    ← abs_eq_max_neg, abs_mul, abs_of_nonneg hs, sector67]
  split
  · rename_i hi
    have he := le_antisymm out hi
    have hd : |det67 q k| = n2 q * n2 k * sin φ := by
      rw [← sq_eq_sq₀ (abs_nonneg _) (mul_nonneg (mul_nonneg (n2_nonneg _) (n2_nonneg _)) hs), sq_abs]
      have hl := lagrange67 q k
      rw [he] at hl
      linear_combination hl - (n2 q * n2 k) ^ 2 * Real.sin_sq_add_cos_sq φ
    rw [he, hd]
    linear_combination -(n2 q * n2 k) * Real.sin_sq_add_cos_sq φ
  · rfl

/-! ## 2. Exact phase bands for arbitrary spectra -/

/-- Intermediate phase-variation band `a ≤ |ω j| * δ < b` between slow and fast rotary planes. -/
def midBand {m : ℕ} (ω : Fin m → ℝ) (δ a b : ℝ) := slowPlanes ω δ b \ slowPlanes ω δ a

/-- High phase-variation band `b ≤ |ω j| * δ` where planes use phase-invariant pair-norm disks. -/
def fastBand {m : ℕ} (ω : Fin m → ℝ) (δ b : ℝ) := univ \ slowPlanes ω δ b

theorem bandPartition67 {m : ℕ} (ω : Fin m → ℝ) (δ : ℝ) {a b : ℝ} (hab : a ≤ b) :
    let S := slowPlanes ω δ a
    let M := midBand ω δ a b
    let F := fastBand ω δ b
    S ∪ M ∪ F = univ ∧ Disjoint S M ∧ Disjoint S F ∧ Disjoint M F := by
  have h : slowPlanes ω δ a ⊆ slowPlanes ω δ b := fun _ hj =>
    mem_filter.mpr ⟨mem_univ _, ((mem_filter.mp hj).2).trans_le hab⟩
  exact ⟨by dsimp [midBand, fastBand]; rw [union_sdiff_of_subset h, union_sdiff_of_subset (subset_univ _)],
    Finset.disjoint_sdiff, Finset.disjoint_sdiff.mono_left h, Finset.disjoint_sdiff.mono_left sdiff_subset⟩

theorem bandOrigin67 {m : ℕ} (ω : Fin m → ℝ) {a b : ℝ} (ha : 0 < a) (hab : a ≤ b) :
    slowPlanes ω 0 a = univ ∧ midBand ω 0 a b = ∅ ∧ fastBand ω 0 b = ∅ := by
  simp [midBand, fastBand, slowPlanes, ha, ha.trans_le hab]

theorem bandMigration67 {m : ℕ} (ω : Fin m → ℝ) {δ ε a b : ℝ} (h : δ ≤ ε) (ha : 0 < a) (hab : a ≤ b) :
    slowPlanes ω ε a ⊆ slowPlanes ω δ a ∧ fastBand ω δ b ⊆ fastBand ω ε b ∧
    midBand ω δ a b ⊆ midBand ω ε a b ∪ fastBand ω ε b ∧
    (∀ j, ω j = 0 → j ∈ slowPlanes ω ε a) ∧
    ((∀ j, ω j = 0) → slowPlanes ω ε a = univ ∧ midBand ω ε a b = ∅ ∧ fastBand ω ε b = ∅) := by
  have z := slowPlanesPartialRoPE ω ε ha
  refine ⟨slowPlanesAntitone ω h a, sdiff_subset_sdiff_right _ (slowPlanesAntitone ω h b), ?_, z.1, ?_⟩
  · intro j hj
    by_cases hjb : j ∈ slowPlanes ω ε b
    · exact mem_union_left _ (mem_sdiff.mpr ⟨hjb, fun p => (mem_sdiff.mp hj).2 (slowPlanesAntitone ω h a p)⟩)
    · exact mem_union_right _ (mem_sdiff.mpr ⟨mem_univ _, hjb⟩)
  · intro hz
    simp [midBand, fastBand, (z.2 hz).1, ((slowPlanesPartialRoPE ω ε (ha.trans_le hab)).2 hz).1]

/-- Universal geometric RoPE frequency spectrum with base `ropeTheta` on the first `rotPlanes`
planes and zero frequency on the remaining non-rotary planes. -/
def geomFreq (ropeTheta : ℝ) (m rotPlanes : ℕ) (j : Fin m) : ℝ :=
  if j.val < rotPlanes then ropeTheta ^ (-((j.val : ℝ) / rotPlanes)) else 0

theorem geomSpectrum67 {θ : ℝ} (ht : 1 < θ) (m r : ℕ) :
    let f := geomFreq θ m r
    (∀ j : Fin m, j.val < r → 0 < f j) ∧ (∀ j : Fin m, r ≤ j.val → f j = 0) ∧
    StrictAntiOn f {j | j.val < r} ∧ Antitone (fun j => |f j|) := by
  have hp (j : Fin m) (hj : j.val < r) : 0 < geomFreq θ m r j := by
    rw [geomFreq, ite_eq_left hj]; exact Real.rpow_pos_of_pos (zero_lt_one.trans ht) _
  have hz (j : Fin m) (hj : r ≤ j.val) : geomFreq θ m r j = 0 := ite_eq_right (not_lt.mpr hj)
  have hs : StrictAntiOn (geomFreq θ m r) {j | j.val < r} := by
    intro i hi j hj hij
    change i.val < r at hi
    change j.val < r at hj
    have hr : 0 < r := Nat.zero_lt_of_lt hj
    rw [geomFreq, geomFreq, ite_eq_left hi, ite_eq_left hj]
    exact Real.rpow_lt_rpow_of_exponent_lt ht (neg_lt_neg (div_lt_div_of_pos_right
      (Nat.cast_lt.mpr hij) (by positivity)))
  refine ⟨hp, hz, hs, fun i j hij => ?_⟩
  dsimp only
  by_cases h : j.val < r
  · have g := lt_of_le_of_lt (show i.val ≤ j.val from hij) h
    rw [abs_of_pos (hp i g), abs_of_pos (hp j h)]
    exact hs.antitoneOn g h hij
  · rw [hz j (le_of_not_gt h), abs_zero]; exact abs_nonneg _

theorem bandOrder67 {m : ℕ} (ω : Fin m → ℝ) (hw : Antitone fun j => |ω j|) {δ a b : ℝ}
    (hd : 0 ≤ δ) (hab : a ≤ b) :
    (∀ i ∈ fastBand ω δ b, ∀ j ∈ midBand ω δ a b ∪ slowPlanes ω δ a, i < j) ∧
    (∀ i ∈ midBand ω δ a b, ∀ j ∈ slowPlanes ω δ a, i < j) := by
  have sep {c : ℝ} {i j : Fin m} (hi : i ∉ slowPlanes ω δ c) (hj : j ∈ slowPlanes ω δ c) : i < j :=
    lt_of_not_ge fun h => hi (mem_filter.mpr ⟨mem_univ _, lt_of_le_of_lt
      (mul_le_mul_of_nonneg_right (hw h) hd) (mem_filter.mp hj).2⟩)
  refine ⟨fun _ hi _ hj => sep (mem_sdiff.mp hi).2 ?_, fun _ hi _ hj => sep (mem_sdiff.mp hi).2 hj⟩
  rcases mem_union.mp hj with h | h
  · exact (mem_sdiff.mp h).1
  · exact mem_filter.mpr ⟨mem_univ _, ((mem_filter.mp h).2).trans_le hab⟩

/-- When the slow band is nonempty, `π ≤ δ`, and the geometric step satisfies `θ < 2 ^ m`,
the first slow plane has a middle-band predecessor, so both fast and middle bands are nonempty. -/
theorem occupied67 {m : ℕ} [NeZero m] {θ δ : ℝ} (ht : 1 < θ) (hr : θ < (2 : ℝ) ^ m)
    (hd : π ≤ δ) (hs : (slowPlanes (geomFreq θ m m) δ (π / 2)).Nonempty) :
    (fastBand (geomFreq θ m m) δ π).Nonempty ∧ (midBand (geomFreq θ m m) δ (π / 2) π).Nonempty := by
  let S := slowPlanes (geomFreq θ m m) δ (π / 2)
  let j := S.min' hs
  have hj : j ∈ S := min'_mem _ _
  have h0 : (0 : Fin m) ∈ fastBand (geomFreq θ m m) δ π := by
    simp [fastBand, slowPlanes, geomFreq, hd]
  have hj0 : j ≠ 0 := fun he => (mem_sdiff.mp h0).2 (he ▸
    mem_filter.mpr ⟨mem_univ _, ((mem_filter.mp hj).2).trans (half_lt_self pi_pos)⟩)
  have hjp : 0 < j.val := Nat.pos_of_ne_zero fun h => hj0 (Fin.ext h)
  let i : Fin m := ⟨j.val - 1, by omega⟩
  have hi : i < j := Nat.sub_lt hjp (by decide)
  refine ⟨⟨0, h0⟩, i, mem_sdiff.mpr ⟨mem_filter.mpr ⟨mem_univ _, ?_⟩, fun h => hi.not_ge (min'_le _ i h)⟩⟩
  have hp := zero_lt_one.trans ht
  have hstep : θ ^ (m : ℝ)⁻¹ < 2 := lt_of_pow_lt_pow_left₀ m (by norm_num)
    (by rw [Real.rpow_inv_natCast_pow hp.le (NeZero.ne m)]; exact hr)
  have he : geomFreq θ m m i = θ ^ (m : ℝ)⁻¹ * geomFreq θ m m j := by
    rw [geomFreq, geomFreq, ite_eq_left i.isLt, ite_eq_left j.isLt, ← Real.rpow_add hp]
    have hij : (i.val : ℝ) + 1 = j.val := by exact_mod_cast (show i.val + 1 = j.val from Nat.sub_add_cancel hjp)
    rw [← hij]; congr 1; ring
  have hd0 := pi_pos.le.trans hd
  rw [he, abs_mul, abs_of_pos (Real.rpow_pos_of_pos hp _), mul_assoc]
  exact (mul_le_mul_of_nonneg_right hstep.le (mul_nonneg (abs_nonneg _) hd0)).trans_lt
    (by linarith only [show |geomFreq θ m m j| * δ < π / 2 from (mem_filter.mp hj).2])

theorem spectrumWitnesses67 :
    let full (θ D : ℝ) := ∀ δ : ℝ, π ≤ δ → δ ≤ D →
      (slowPlanes (geomFreq θ 64 64) δ (π / 2)).Nonempty ∧ (fastBand (geomFreq θ 64 64) δ π).Nonempty ∧
      (midBand (geomFreq θ 64 64) δ (π / 2) π).Nonempty
    full 10000 16 ∧ full 1000000 1048576 ∧ full 10000000 1048576 ∧
    (∀ δ : ℝ, 1048576 ≤ δ → slowPlanes (geomFreq 10000 64 64) δ (π / 2) = ∅) ∧
    (∀ δ : ℝ, π ≤ δ → (16 : Fin 64) ∈ slowPlanes (geomFreq 10000 64 16) δ (π / 2) ∧
      (0 : Fin 64) ∈ fastBand (geomFreq 10000 64 16) δ π) ∧
    (∀ δ : ℝ, slowPlanes (geomFreq 10000 64 0) δ (π / 2) = univ ∧
      midBand (geomFreq 10000 64 0) δ (π / 2) π = ∅ ∧ fastBand (geomFreq 10000 64 0) δ π = ∅) := by
  intro full
  have hf (θ : ℝ) : (fun j : Fin 64 => θ ^ (-((j.val : ℝ) / 64))) = geomFreq θ 64 64 := by
    funext j; simp [geomFreq, j.isLt]
  obtain ⟨⟨h4, hE, _⟩, _, h6, h7, _, _⟩ := multiRegimeSpectrumWitnesses
  simp only [hf] at h4 h6 h7 hE
  have lift (θ D : ℝ) (ht : 1 < θ) (hr : θ < (2 : ℝ) ^ 64)
      (hs : lowSlotsMask (slowPlanes (geomFreq θ 64 64) D (π / 2)) 4 true = 1) : full θ D := by
    intro δ hd hD
    unfold lowSlotsMask at hs
    split at hs
    · rename_i h
      have e := h.1.mono (slowPlanesAntitone _ hD _)
      exact ⟨e, occupied67 ht hr hd e⟩
    · contradiction
  refine ⟨lift _ _ (by norm_num) (by norm_num) h4, lift _ _ (by norm_num) (by norm_num) h6,
    lift _ _ (by norm_num) (by norm_num) h7, fun δ hd => ?_, fun δ hd => ?_, fun δ => ?_⟩
  · exact subset_empty.mp (hE ▸ slowPlanesAntitone _ hd _)
  · norm_num [slowPlanes, geomFreq, fastBand, hd, pi_pos]
  · simp [slowPlanes, geomFreq, midBand, fastBand, pi_pos]

/-! ## Paired coordinates, rephasing, and exact summary algebra -/

section Paired
variable {m : ℕ} {u v : Cell}

/-- Extract the `j`-th half-split rotary coordinate pair `(x j, x (m + j))` from `E66 (m + m)`. -/
def plane (x : E66 (m + m)) (j : Fin m) := (x (Fin.castAdd m j), x (Fin.natAdd m j))

theorem plane_ext {x y : E66 (m + m)} (h : ∀ j, plane x j = plane y j) : x = y := by
  ext a
  exact Fin.addCases (m := m) (n := m) (fun j => congrArg Prod.fst (h j))
    (fun j => congrArg Prod.snd (h j)) a

theorem plane_rot (a : Fin m → ℝ) (x : E66 (m + m)) (j : Fin m) :
    plane (rotateHalf a x) j = rot67 (a j) (plane x j) := by
  apply Prod.ext
  · simp [plane, rotateHalf, Fin.natAdd, Fin.castAdd, Fin.castLE]
  · simp [plane, rotateHalf, Fin.natAdd, Fin.castAdd, Fin.castLE]

theorem sum_dot (q x : E66 (m + m)) :
    inner ℝ q x = ∑ j, dot2 (plane q j) (plane x j) := by
  rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, Fin.sum_univ_add, ← sum_add_distrib]
  simp only [star_trivial, plane, dot2, mul_comm]

theorem rephase (a b : Fin m → ℝ) (x : E66 (m + m)) :
    rotateHalf a (rotateHalf b x) = rotateHalf (fun j => a j + b j) x := by
  apply plane_ext
  intro j
  simp only [plane_rot, rot67, sin_add, cos_add, Prod.mk.injEq]
  constructor <;> ring

theorem rot_zero (x : E66 (m + m)) : rotateHalf (fun _ => 0) x = x := by
  apply plane_ext
  intro j
  simp [plane_rot, rot67]

/-- Key vector `k t` after applying half-split RoPE rotation at position `pos t` under spectrum `ω`. -/
def rotKey (ω : Fin m → ℝ) (pos : ℕ → ℝ) (k : ℕ → E66 (m + m)) (t : ℕ) :=
  rotateHalf (fun j => ω j * pos t) (k t)

/-- Key vector `k t` rotated to a common cell anchor position `τ` under spectrum `ω`. -/
def anchorKey (ω : Fin m → ℝ) (k : ℕ → E66 (m + m)) (τ : ℝ) (t : ℕ) :=
  rotateHalf (fun j => ω j * τ) (k t)

theorem anchor67 (ω : Fin m → ℝ) (pos : ℕ → ℝ) (k : ℕ → E66 (m + m)) (τ : ℝ) (t : ℕ) :
    rotKey ω pos k t = rotateHalf (fun j => ω j * (pos t - τ)) (anchorKey ω k τ t) ∧
    rotateHalf (fun j => ω j * (τ - pos t)) (rotKey ω pos k t) = anchorKey ω k τ t ∧
    rotateHalf (fun j => -(ω j * pos t)) (rotKey ω pos k t) = k t := by
  simp only [rotKey, anchorKey, rephase, mul_sub, sub_add_cancel, neg_add_cancel, rot_zero, and_self]

theorem pairInvariant (ω : Fin m → ℝ) (pos : ℕ → ℝ) (k : ℕ → E66 (m + m))
    (hu : u.Nonempty) (j : Fin m) :
    pairNormOn (rotKey ω pos k) u hu j = pairNormOn k u hu j := by
  refine sup'_congr hu rfl fun t _ => ?_
  change n2 (plane (rotKey ω pos k t) j) = n2 (plane (k t) j)
  rw [rotKey, plane_rot, n2_rot]

/-- Maximum position deviation `max_{i ∈ u} |pos i - τ|` of cell `u` around anchor `τ`. -/
def halfSpan (pos : ℕ → ℝ) (τ : ℝ) (hu : u.Nonempty) : ℝ :=
  u.sup' hu (fun i => |pos i - τ|)

/-- Exact associative merge law for cell half-spans around a shared anchor `τ` (valid for all `m`,
including `m = 0`). -/
theorem halfSpanMerge67 (pos : ℕ → ℝ) (τ : ℝ) (hu : u.Nonempty) (hv : v.Nonempty) :
    halfSpan pos τ (hu.mono (subset_union_left (s₂ := v))) =
      max (halfSpan pos τ hu) (halfSpan pos τ hv) :=
  sup'_union hu hv _

theorem merge67 (k : ℕ → E66 (m + m)) (c : E66 (m + m)) (pos : ℕ → ℝ) (τ : ℝ)
    (hu : u.Nonempty) (hv : v.Nonempty) (j : Fin m) :
    let h : (u ∪ v).Nonempty := hu.mono subset_union_left
    let e := fun i => k i - c
    pairNormOn k (u ∪ v) h j = max (pairNormOn k u hu j) (pairNormOn k v hv j) ∧
    pairNormOn e (u ∪ v) h j = max (pairNormOn e u hu j) (pairNormOn e v hv j) ∧
    halfSpan pos τ h = max (halfSpan pos τ hu) (halfSpan pos τ hv) :=
  ⟨pairNormMerge k hu hv j, pairNormMerge _ hu hv j, halfSpanMerge67 pos τ hu hv⟩

theorem horizon67 (ω : Fin m → ℝ) (pos : ℕ → ℝ) (k : ℕ → E66 (m + m))
    (hu : u.Nonempty) (j : Fin m) (R : ℝ) :
    (pairNormOn (rotKey ω pos k) u hu j ≤ R ↔ ∀ t ∈ u, n2 (plane (k t) j) ≤ R) ∧
    ((∀ t ∈ u, n2 (plane (k t) j) = R) → pairNormOn (rotKey ω pos k) u hu j = R) := by
  rw [pairInvariant]
  exact ⟨sup'_le_iff hu _, fun h => (sup'_congr hu rfl h).trans (sup'_const hu R)⟩

theorem dyadic67 (ω : Fin m → ℝ) (pos : ℕ → ℝ) (k : ℕ → E66 (m + m))
    (j : Fin m) (R : ℝ) (start ℓ : ℕ) :
    let w : Cell := Ico start (start + 2 ^ ℓ)
    ∃ hw : w.Nonempty, w.card = 2 ^ ℓ ∧
      ((∀ t, n2 (plane (k t) j) ≤ R) → pairNormOn (rotKey ω pos k) w hw j ≤ R) ∧
      ((∀ t, n2 (plane (k t) j) = R) → pairNormOn (rotKey ω pos k) w hw j = R) := by
  intro w
  have hc : w.card = 2 ^ ℓ := by simp [w, Nat.card_Ico]
  have hw := card_pos.mp (hc.symm ▸ (show 0 < (2 : ℕ) ^ ℓ by positivity) : 0 < w.card)
  obtain ⟨h, e⟩ := horizon67 ω pos k hw j R
  exact ⟨hw, hc, fun f => h.mpr fun t _ => f t, fun f => e fun t _ => f t⟩

end Paired

/-! ## Anchor estimate. Either the key or the center can pay for rotation. -/

/-- Anchor-frame planar upper bound combining residual radius `ρ` with the sharper chord margin
`chord φ * min r (n2 c)` where whichever of the raw-key norm bound `r` or center norm `n2 c` is
smaller pays for rotation. -/
def localBound (q c : ℝ × ℝ) (ρ r φ : ℝ) :=
  dot2 q c + (ρ + chord φ * min r (n2 c)) * n2 q

theorem local_sound (q k c : ℝ × ℝ) {θ φ ρ r : ℝ} (ht : |θ| ≤ φ) (hp : φ ≤ π)
    (he : n2 (k - c) ≤ ρ) (hr : n2 k ≤ r) :
    dot2 q (rot67 θ k) ≤ localBound q c ρ r φ ∧
    dot2 q (rot67 θ k) ≤ r * n2 q := by
  have hn := n2_nonneg q
  have hc : 0 ≤ chord φ :=
    mul_nonneg (by norm_num) (sin_nonneg_of_nonneg_of_le_pi
      (by linarith [abs_nonneg θ]) (by linarith [pi_pos]))
  have err (p : ℝ × ℝ) : dot2 p k - dot2 p c ≤ n2 p * ρ := by
    calc
      _ = dot2 p (k - c) := by simp [dot2]; ring
      _ ≤ _ := (dot_le p _).trans (mul_le_mul_of_nonneg_left he (n2_nonneg p))
  constructor
  · unfold localBound
    rcases le_total r (n2 c) with h | h
    · rw [min_eq_left h]
      have a := (abs_le.mp (arc67 q k ht hp)).2.trans
        (mul_le_mul_of_nonneg_left hr (mul_nonneg hc hn))
      linarith [err q]
    · rw [min_eq_right h]
      have e := err (rot67 (-θ) q)
      have rel (x : ℝ × ℝ) :
          dot2 (rot67 (-θ) q) x =
            dot2 q (rot67 θ x) := by
        simpa [show rot67 0 x = x by simp [rot67]]
          using rotRelative (-θ) 0 q x
      rw [rel, rel, n2_rot] at e
      linarith [(abs_le.mp (arc67 q c ht hp)).2]
  · refine (dot_le q _).trans ?_
    rw [n2_rot, mul_comm r]
    exact mul_le_mul_of_nonneg_left hr hn

section Envelope
variable {m : ℕ} {u : Cell}

/-- Ordered phase cutoffs `0 < a ≤ b ≤ π` separating slow, intermediate, and fast rotary planes. -/
structure Cuts67 where
  /-- Upper phase cutoff separating the slow band (`|ω j| * δ < a`) from the middle band. -/
  a : ℝ
  /-- Upper phase cutoff separating the middle band (`a ≤ |ω j| * δ < b`) from the fast band
  (`b ≤ |ω j| * δ`). -/
  b : ℝ
  pos : 0 < a
  ord : a ≤ b
  cap : b ≤ π

/-- Frequency-decoupled 3-band RoPE cell envelope over arbitrary spectrum `ω` and schedule `pos`,
using anchor-aligned local bounds on slow planes, `min local disk` on mid planes, and phase-invariant
pair-norm disks on fast planes. -/
def U67 (s : Cuts67) (ω : Fin m → ℝ) (pos : ℕ → ℝ) (k : ℕ → E66 (m + m))
    (τ : ℝ) (c p : E66 (m + m)) (hu : u.Nonempty) : ℝ :=
  let δ := halfSpan pos τ hu
  ∑ j : Fin m,
    let r := pairNormOn k u hu j
    let d := r * n2 (plane p j)
    let ρ := pairNormOn (fun t => k t - c) u hu j
    let l := localBound (plane p j) (plane c j) ρ r (|ω j| * δ)
    if j ∈ slowPlanes ω δ s.a then l else
      if j ∈ slowPlanes ω δ s.b then min l d else d

theorem U67_upper (s : Cuts67) (ω : Fin m → ℝ) (pos : ℕ → ℝ) (k : ℕ → E66 (m + m))
    (τ : ℝ) (c p : E66 (m + m)) (hu : u.Nonempty) {t : ℕ} (ht : t ∈ u) :
    inner ℝ p (rotateHalf (fun j => ω j * (pos t - τ)) (k t)) ≤ U67 s ω pos k τ c p hu := by
  rw [sum_dot]
  refine sum_le_sum fun j _ => ?_
  dsimp only
  rw [plane_rot]
  have hk : n2 (plane (k t) j) ≤ pairNormOn k u hu j := le_sup' (fun i => n2 (plane (k i) j)) ht
  have he : n2 (plane (k t) j - plane c j) ≤ pairNormOn (fun i => k i - c) u hu j :=
    le_sup' (fun i => n2 (plane (k i - c) j)) ht
  have hφ : |ω j * (pos t - τ)| ≤ |ω j| * halfSpan pos τ hu := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left (le_sup' (fun i => |pos i - τ|) ht) (abs_nonneg _)
  have h := fun hπ => local_sound (plane p j) _ _ hφ hπ he hk
  split
  · rename_i hslow
    exact (h (le_trans (mem_filter.mp hslow).2.le (s.ord.trans s.cap))).1
  · split
    · rename_i hmid
      exact le_min_iff.mpr (h ((mem_filter.mp hmid).2.le.trans s.cap))
    · refine (dot_le _ _).trans ?_
      rw [n2_rot, mul_comm (pairNormOn _ _ _ _)]
      exact mul_le_mul_of_nonneg_left hk (n2_nonneg _)

theorem U67_sound (s : Cuts67) (ω : Fin m → ℝ) (pos : ℕ → ℝ) (k : ℕ → E66 (m + m))
    (τ pq : ℝ) (c q : E66 (m + m)) (hu : u.Nonempty) {t : ℕ} (ht : t ∈ u) :
    let p := rotateHalf (fun j => ω j * (pq - τ)) q
    let z := inner ℝ (rotateHalf (fun j => ω j * pq) q) (rotKey ω pos k t)
    (-U67 s ω pos k τ c (-p) hu) ≤ z ∧ z ≤ U67 s ω pos k τ c p hu := by
  intro p z
  have e : z = inner ℝ p (rotateHalf (fun j => ω j * (pos t - τ)) (k t)) := by
    unfold z p rotKey
    rw [rotateHalfDot, rotateHalfDot]
    simp only [mul_sub, sub_sub_sub_cancel_right]
  rw [e]
  exact ⟨by simpa using neg_le_neg (U67_upper s ω pos k τ c (-p) hu ht),
    U67_upper s ω pos k τ c p hu ht⟩

theorem fastOnly67 (s : Cuts67) (ω : Fin m → ℝ) (pos : ℕ → ℝ) (k : ℕ → E66 (m + m))
    (τ : ℝ) (c p : E66 (m + m)) (hu : u.Nonempty)
    (hf : ∀ j, j ∈ fastBand ω (halfSpan pos τ hu) s.b) :
    U67 s ω pos k τ c p hu = ∑ j, pairNormOn k u hu j * n2 (plane p j) := by
  refine sum_congr rfl fun j _ => ?_
  have h := (mem_sdiff.mp (hf j)).2
  have g : j ∉ slowPlanes ω (halfSpan pos τ hu) s.a :=
    fun a => h (mem_filter.mpr ⟨mem_univ _, ((mem_filter.mp a).2).trans_le s.ord⟩)
  simp only [h, g, ite_false]

theorem noop67 (q c : ℝ × ℝ) (ρ r δ : ℝ) :
    localBound q c ρ r (|(0 : ℝ)| * δ) = dot2 q c + ρ * n2 q := by
  simp [localBound, chord]

end Envelope

/-! ## 4. Strict comparisons for aligned queries -/

theorem fixedAnchorRadius67 (k : ℝ × ℝ) (φ : ℝ) (hφ : φ ∈ Set.Icc 0 π) :
    IsLeast {R : ℝ | ∀ θ : ℝ, |θ| ≤ φ → n2 (rot67 θ k - k) ≤ R}
      (n2 (rot67 φ k - k)) := by
  refine ⟨fun θ h => ?_, fun R h => h φ (abs_of_nonneg hφ.1).le⟩
  have hs : 0 ≤ sin (φ / 2) := sin_nonneg_of_nonneg_of_le_pi (by linarith [hφ.1]) (by linarith [hφ.2, pi_pos])
  rw [chordNorm φ, abs_of_nonneg hs]
  exact displacement_le67 k h hφ.2

theorem fixedAnchorDominance67 (q k : ℝ × ℝ) (φ : ℝ) (hφ : φ ∈ Set.Ioc 0 π)
    (ha : dot2 q k = n2 q * n2 k) (hp : 0 < n2 q * n2 k) :
    let U := dot2 q k + n2 q * n2 (rot67 φ k - k)
    U = (1 + 2 * sin (φ / 2)) * n2 q * n2 k ∧
    n2 q * n2 k < U ∧ (φ = π → U = 3 * n2 q * n2 k) := by
  intro U
  have hs := Real.sin_pos_of_pos_of_lt_pi (half_pos hφ.1) (by linarith [hφ.2, Real.pi_pos])
  have he : U = (1 + 2 * sin (φ / 2)) * n2 q * n2 k := by
    unfold U
    rw [ha, chordNorm, abs_of_pos hs]
    ring
  refine ⟨he, ?_, fun h => ?_⟩
  · rw [he, mul_assoc]
    exact lt_mul_of_one_lt_left hp (by linarith)
  · rw [he, h, Real.sin_pi_div_two]
    ring

theorem meanCenteredDominance67 (q k : ℝ × ℝ) (α : ℝ) (hα : α ∈ Set.Ioo 0 (π / 2))
    (ha : dot2 q k = n2 q * n2 k) (hp : 0 < n2 q * n2 k) :
    let x := rot67 α k
    let y := rot67 (-α) k
    let c := (1 / 2 : ℝ) • (x + y)
    let r := sin α * n2 k
    let U := dot2 q c + n2 q * r
    n2 (x - c) = r ∧ n2 (y - c) = r ∧
    (∀ (z : ℝ × ℝ) (R : ℝ), n2 (x - z) ≤ R → n2 (y - z) ≤ R → r ≤ R) ∧
    U = (cos α + sin α) * n2 q * n2 k ∧ n2 q * n2 k < U ∧
    U ≤ √2 * n2 q * n2 k ∧ (α = π / 4 → U = √2 * n2 q * n2 k) := by
  intro x y c r U
  have hs := Real.sin_pos_of_pos_of_lt_pi hα.1 (by linarith [hα.2, Real.pi_pos])
  have hc := Real.cos_pos_of_mem_Ioo (show α ∈ Set.Ioo (-(π / 2)) (π / 2) from
    ⟨by linarith [hα.1, Real.pi_pos], hα.2⟩)
  have hm : c = (cos α * k.1, cos α * k.2) := by
    ext <;> simp [c, x, y, rot67] <;> ring
  have hr : 0 ≤ r := mul_nonneg hs.le (n2_nonneg _)
  have hx : n2 (x - c) = r := by
    rw [hm]
    apply (sq_eq_sq₀ (n2_nonneg _) hr).mp
    rw [n2_sq, show r = sin α * n2 k from rfl, mul_pow, n2_sq]
    simp only [x, rot67, Prod.fst_sub, Prod.snd_sub]
    ring
  have he : U = (cos α + sin α) * n2 q * n2 k := by
    have hd : dot2 q c = cos α * dot2 q k := by rw [hm]; simp only [dot2]; ring
    unfold U r
    rw [hd, ha]
    ring
  refine ⟨hx, ?_, ?_, he, ?_, ?_, fun h => ?_⟩
  · have hy : y - c = -(x - c) := by ext <;> simp [c] <;> ring
    rw [hy, ← hx]
    simp only [n2, Prod.fst_neg, Prod.snd_neg, neg_sq]
  · intro z R h₁ h₂
    have hR : 0 ≤ R := (n2_nonneg _).trans h₁
    rw [← hx]
    have h : 2 * n2 (x - c) ^ 2 + 2 * n2 (c - z) ^ 2 =
        n2 (x - z) ^ 2 + n2 (y - z) ^ 2 := by
      simp only [n2_sq, c, Prod.fst_sub, Prod.snd_sub, Prod.fst_add, Prod.snd_add,
        Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
      ring
    apply (sq_le_sq₀ (n2_nonneg _) hR).mp
    linarith [pow_le_pow_left₀ (n2_nonneg _) h₁ 2,
      pow_le_pow_left₀ (n2_nonneg _) h₂ 2, sq_nonneg (n2 (c - z))]
  · rw [he, mul_assoc]
    apply lt_mul_of_one_lt_left hp
    apply (sq_lt_sq₀ zero_le_one (by positivity)).mp
    nlinarith [Real.sin_sq_add_cos_sq α, mul_pos hs hc]
  · rw [he, mul_assoc, mul_assoc (√2)]
    apply mul_le_mul_of_nonneg_right _ hp.le
    apply Real.le_sqrt_of_sq_le
    nlinarith [Real.sin_sq_add_cos_sq α, sq_nonneg (sin α - cos α)]
  · rw [he, h, Real.sin_pi_div_four, Real.cos_pi_div_four]
    ring

/-! ## From per-plane support to a product of global norms -/

theorem pairedCS67 {m : ℕ} (q : E66 (m + m)) (r : Fin m → ℝ) :
    ∑ j, n2 (plane q j) * r j ≤ ‖q‖ * √(∑ j, r j ^ 2) := by
  have e : ∑ j, n2 (plane q j) ^ 2 = ‖q‖ ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_add, ← sum_add_distrib]
    simp only [n2_sq, plane, Real.norm_eq_abs, sq_abs]
  have h := sum_mul_sq_le_sq_mul_sq univ (fun j => n2 (plane q j)) r
  rw [e] at h
  simpa only [Real.sqrt_mul (sq_nonneg ‖q‖), Real.sqrt_sq (norm_nonneg q)] using Real.le_sqrt_of_sq_le h

theorem global67 {m : ℕ} (q : E66 (m + m)) (a : Fin m → ℝ) (r : Fin m → ℝ) :
    ∑ j, n2 (plane (rotateHalf a q) j) * r j ≤ ‖q‖ * √(∑ j, r j ^ 2) := by
  have e := (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp (rotateHalfNormSq a q)
  simpa only [e] using pairedCS67 (rotateHalf a q) r

theorem disjointPlanes67 (R : ℝ) (hR : 0 < R) :
    let q : E66 (2 + 2) := WithLp.toLp 2 ![1, 0, 0, 0]
    let r : Fin 2 → ℝ := ![0, R]
    (∑ j, n2 (plane q j) * r j) = 0 ∧ 0 < ‖q‖ * √(∑ j, r j ^ 2) := by
  intro q r
  norm_num [q, r, plane, n2, EuclideanSpace.norm_eq, Fin.sum_univ_add, Fin.sum_univ_two,
    Fin.castAdd, Fin.natAdd, Fin.castLE, hR, Real.sqrt_sq hR.le]

/-- All three bands contribute. Both ball radii and the rotated coordinate box are computed on the same keys. -/
theorem separation67 :
    let u : Cell := {0, 1}
    let hu : u.Nonempty := ⟨0, by simp [u]⟩
    let s : Cuts67 := ⟨π / 3, π, by positivity, by linarith [pi_pos], le_rfl⟩
    let ω : Fin 3 → ℝ := ![0, π / 2, π / 2 + 2 * π]
    let pos : ℕ → ℝ := fun t => t
    let c : E66 (3 + 3) := WithLp.toLp 2 ![-1, 1, 1, 0, 0, 0]
    let q : E66 (3 + 3) := WithLp.toLp 2 ![1, 1, 1, 0, 0, 1]
    let raw := fun _ : ℕ => c
    let k := rotKey ω pos raw
    let μ := (1 / 2 : ℝ) • (k 0 + k 1)
    let L := U67 s ω pos raw 0 c q hu
    let ball (z : E66 (3 + 3)) := ballU q ⟨z, rad66 (fun t => k t - z) hu⟩
    let D := ∑ j, n2 (plane q j) * pairNormOn raw u hu j
    let B := boxU q (boxOn k u hu)
    L = √2 ∧ D = 2 + √2 ∧ B = 2 ∧ ball μ = 5 / 2 ∧ ball (k 0) = 5 ∧
    L < D ∧ L < B ∧ L < ball μ ∧ L < ball (k 0) := by
  intro u hu s ω pos c q raw k μ L ball D B
  have hδ : halfSpan pos 0 hu = 1 := by
    norm_num [halfSpan, u, pos, sup'_insert (singleton_nonempty _)]
  have hs : ¬π / 2 < π / 3 := by linarith [pi_pos]
  have hf : ¬π / 2 + 2 * π < π := by linarith [pi_pos]
  have hm : ¬π / 2 + 2 * π < π / 3 := by linarith [pi_pos]
  have hk : k 0 = c := by simp [k, rotKey, pos, rot_zero, raw]
  have hk' : k 1 = (WithLp.toLp 2 ![-1, 0, 0, 0, 1, 1] : E66 (3 + 3)) := by
    apply plane_ext
    intro j
    unfold k rotKey
    rw [plane_rot]
    fin_cases j <;> norm_num [rot67, raw, c, pos, ω, plane, Fin.castAdd, Fin.castLE, Fin.natAdd]
  have hl : L = √2 := by
    unfold L U67
    dsimp only
    rw [hδ]
    norm_num [s, ω, slowPlanes, Fin.sum_univ_three, pairNormOn, u, raw, sup'_const, localBound,
      n2, plane, dot2, c, q, Fin.natAdd, Fin.castAdd, Fin.castLE, abs_of_pos pi_pos, pi_pos,
      abs_of_pos (by positivity : 0 < π / 2), abs_of_pos (by positivity : 0 < π / 2 + 2 * π),
      hs, hf, hm, half_lt_self pi_pos, chord_values67.2.1, show chord 0 = 0 by simp [chord]]
  have rt : √2 < 2 := by nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
  have d : D = 2 + √2 := by
    norm_num [D, pairNormOn, raw, sup'_const, q, c, plane, n2, Fin.sum_univ_three,
      Fin.castAdd, Fin.castLE, Fin.natAdd]
  have b : B = 2 := by
    norm_num [B, boxU, boxOn, u, sup'_insert (singleton_nonempty _), inf'_insert (singleton_nonempty _),
      Fin.sum_univ_add, Fin.sum_univ_three, hk, hk', q, c, Fin.castAdd, Fin.castLE, Fin.natAdd]
  have hμ : ball μ = 5 / 2 := by
    norm_num [ball, μ, ballU, rad66, u, sup'_insert (singleton_nonempty _), hk, hk', q, c,
      EuclideanSpace.inner_eq_star_dotProduct, dotProduct, EuclideanSpace.norm_eq,
      Fin.sum_univ_add, Fin.sum_univ_three, Fin.castAdd, Fin.castLE, Fin.natAdd]
    rw [show √(4 : ℝ) = 2 by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
    norm_num
  have ha : ball (k 0) = 5 := by
    norm_num [ball, ballU, rad66, u, sup'_insert (singleton_nonempty _), hk, hk', q, c,
      EuclideanSpace.inner_eq_star_dotProduct, dotProduct, EuclideanSpace.norm_eq,
      Fin.sum_univ_add, Fin.sum_univ_three, Fin.castAdd, Fin.castLE, Fin.natAdd]
  refine ⟨hl, d, b, hμ, ha, ?_, ?_, ?_, ?_⟩ <;> linarith

/-! ## Full head scores and transitive search -/

/-- Concatenate rotary coordinates `x : E66 a` and residual coordinates `y : E66 b` into `E66 d`
along `h : a + b = d`. -/
def join67 {a b d : ℕ} (h : a + b = d) (x : E66 a) (y : E66 b) : E66 d :=
  h ▸ (WithLp.toLp 2 (Fin.append (fun i => x i) (fun i => y i)) : E66 (a + b))

theorem join_inner67 {a b d : ℕ} (h : a + b = d) (x z : E66 a) (y w : E66 b) :
    inner ℝ (join67 h x y) (join67 h z w) = inner ℝ x z + inner ℝ y w := by
  subst d
  simp [join67, EuclideanSpace.inner_eq_star_dotProduct, dotProduct, Fin.sum_univ_add]

/-- Attention head data embedding `m` rotary pairs (`2 * m ≤ d`) plus `d - (m + m)` residual
non-rotary coordinates inside a full `d`-dimensional head space `E66 d`. -/
structure Head67 (m d : ℕ) where
  fit : 2 * m ≤ d
  /-- Phase band cutoffs `0 < a ≤ b ≤ π` for `U67`. -/
  cuts : Cuts67
  /-- Per-plane rotary angular frequencies `ω : Fin m → ℝ`. -/
  ω : Fin m → ℝ
  /-- Scalar position schedule `pos : ℕ → ℝ` mapping token indices to rotary coordinates. -/
  pos : ℕ → ℝ
  /-- Query rotary position coordinate `pq : ℝ`. -/
  pq : ℝ
  /-- Per-cell anchor position `τ : Cell → ℝ`. -/
  τ : Cell → ℝ
  /-- Per-cell pre-rotation center vector `c : Cell → E66 (m + m)`. -/
  c : Cell → E66 (m + m)
  /-- Pre-rotation query rotary coordinates `q : E66 (m + m)`. -/
  q : E66 (m + m)
  /-- Pre-rotation token key rotary coordinates `k : ℕ → E66 (m + m)`. -/
  k : ℕ → E66 (m + m)
  /-- Query residual coordinates outside the `2 * m` rotary subspace. -/
  y : E66 (d - (m + m))
  /-- Key residual coordinates outside the `2 * m` rotary subspace. -/
  w : ℕ → E66 (d - (m + m))

namespace Head67
variable {m d : ℕ} (X : Head67 m d)

include X in
theorem dims : m + m + (d - (m + m)) = d := Nat.add_sub_of_le (by simpa [two_mul] using X.fit)

/-- Full `d`-dimensional rotated query vector concatenating rotated `X.q` and residual `X.y`. -/
def Q : E66 d := join67 X.dims (rotateHalf (fun j => X.ω j * X.pq) X.q) X.y

/-- Full `d`-dimensional rotated key vector at token `t` concatenating `rotKey` and residual `X.w t`. -/
def K (t : ℕ) : E66 d := join67 X.dims (rotKey X.ω X.pos X.k t) (X.w t)

/-- Tightened cell priority taking `min (old x)` and the `U67` plus residual norm bound; sound on
every cell where `old` already upper-bounds the exact scores (`meet_sound`). -/
def meet (old : Cell → ℝ) (x : Cell) : ℝ :=
  if h : x.Nonempty then
    let p := rotateHalf (fun j => X.ω j * (X.pq - X.τ x)) X.q
    min (old x) (U67 X.cuts X.ω X.pos X.k (X.τ x) (X.c x) p h + ‖X.y‖ * rad66 X.w h)
  else old x

theorem meet_le (old : Cell → ℝ) (x : Cell) : X.meet old x ≤ old x := by
  unfold meet
  split
  · exact min_le_left _ _
  · exact le_rfl

theorem meet_sound {old : Cell → ℝ} {x : Cell} {t : ℕ} (ht : t ∈ x)
    (ho : inner ℝ X.Q (X.K t) ≤ old x) : inner ℝ X.Q (X.K t) ≤ X.meet old x := by
  have h : x.Nonempty := ⟨t, ht⟩
  rw [meet, dite_eq_left h]
  refine le_min ho ?_
  rw [Q, K, join_inner67]
  exact add_le_add (U67_sound X.cuts X.ω X.pos X.k (X.τ x) X.pq (X.c x) X.q h ht).2
    (((le_abs_self _).trans (abs_real_inner_le_norm _ _)).trans
      (mul_le_mul_of_nonneg_left (le_sup' (fun j => ‖X.w j‖) ht) (norm_nonneg _)))

end Head67

theorem search67 {m d n i : ℕ} (X : Head67 m d) {C : Cell → Cells} {U : Cell → ℝ}
    {R N F D : Cells} {t : Cell} (ho : ∀ x ∈ N, ∀ j ∈ x, inner ℝ X.Q (X.K j) ≤ U x)
    (p : Route66 N R C i t) (bin : ∀ x, C x = ∅ ∨ (C x).card = 2)
    (run : Run66 C (X.meet U) R n F D) :
    let z := inner ℝ X.Q (X.K i)
    off66 N i z (X.meet U) ⊆ off66 N i z U ∧
    ((off66 N i z (X.meet U)).card < (off66 N i z U).card ↔
      ∃ x ∈ N, i ∉ x ∧ X.meet U x < z ∧ z ≤ U x) ∧
    ((path66 N i t).card + (off66 N i z (X.meet U)).card < n → t ∈ D) := by
  intro z
  have h := tighten66 (N := N) (i := i) (s := z) (fun x _ => X.meet_le U x)
  exact ⟨h.1, h.2, reach66 run bin p (fun x hx hi => X.meet_sound hi (ho x hx i hi))⟩

theorem sevenRoPEPhaseInvariantBridge (H : HubSpec) (fh : H ∈ DenseAttentionBridge.family)
    {m r n i : ℕ} (X : Head67 m H.d) {C : Cell → Cells} {U : Cell → ℝ}
    {R N F D : Cells} {t : Cell} (c : E66 H.d) (A : E66 H.d → E66 r) (B : E66 H.d → E66 H.d)
    (hs : split66 A B) (ho : ∀ x ∈ N, ∀ j ∈ x, inner ℝ X.Q (X.K j) ≤ U x)
    (p : Route66 N R C i t) (bin : ∀ x, C x = ∅ ∨ (C x).card = 2)
    (run : Run66 C (node66 X.Q c X.K A B (X.meet U)) R n F D) :
    let z := inner ℝ X.Q (X.K i)
    let W := node66 X.Q c X.K A B U
    let V := node66 X.Q c X.K A B (X.meet U)
    ready H = true ∧ Certified H ∧ Nonempty (HubModel H) ∧ TailTightened H ∧
    LayerLaw H ∧ HorizonLaw H.vocab ∧
    (∃ hv : 0 < H.vocab, AllocationLaw hv ∧ StochasticExample H hv) ∧
    WideLaw H ∧ RoPEEnvelopeTiltLaw H ∧ SpectrumSlowBandLaw H ∧
    V = X.meet W ∧
    off66 N i z V ⊆ off66 N i z W ∧ off66 N i z V ⊆ off66 N i z (X.meet U) ∧
    off66 N i z V ⊆ off66 N i z U ∧
    ((path66 N i t).card + (off66 N i z V).card < n → t ∈ D) := by
  intro z W V
  obtain ⟨hr, hc, hm, ht, hl, hh, ha, hw, he, hsp, _, _, search⟩ := sevenHorizonParityBridge H fh
  have sound : ∀ x ∈ N, ∀ j ∈ x, inner ℝ X.Q (X.K j) ≤ X.meet U x :=
    fun x hx j hj => X.meet_sound hj (ho x hx j hj)
  obtain ⟨sub, reach⟩ := search r n i C (X.meet U) R N F D t X.Q c X.K A B hs sound p bin run
  have e : V = X.meet W := by
    funext x
    by_cases hx : x.Nonempty
    · simp only [V, W, node66, Head67.meet, dite_eq_left hx]
      exact min_right_comm _ _ _
    · simp only [V, W, node66, Head67.meet, dite_eq_right hx]
  refine ⟨hr, hc, hm, ht, hl, hh, ha, hw, he, hsp, e, ?_, sub, ?_, reach⟩
  · rw [e]
    exact (tighten66 (fun x _ => X.meet_le W x)).1
  · exact Subset.trans sub (tighten66 (fun x _ => X.meet_le U x)).1

/-- A genuine two-root trace. Both the original priority `U` and Module #66's projected bound `W`
retain the distractor in the off-path competitor set, while Module #67's tightened priority `V`
removes the distractor from the off-path competitor set (leaving it in the frontier) so a single
target pop clears the strict budget test. -/
theorem traceWitness67 (H : HubSpec) (fh : H ∈ DenseAttentionBridge.family) :
    let t : Cell := {0}
    let v : Cell := {1}
    let N : Cells := {t, v}
    let C : Cell → Cells := fun _ => ∅
    let U : Cell → ℝ := fun _ => 1
    ∃ X : Head67 1 H.d,
      let W := node66 X.Q 0 X.K (fun _ => (0 : E66 1)) id U
      let V := node66 X.Q 0 X.K (fun _ => (0 : E66 1)) id (X.meet U)
      let z := inner ℝ X.Q (X.K 0)
      z = 1 ∧ inner ℝ X.Q (X.K 1) = -1 ∧
      (∀ x ∈ N, ∀ j ∈ x, inner ℝ X.Q (X.K j) ≤ U x) ∧
      Route66 N N C 0 t ∧ Run66 C V N 1 {v} {t} ∧
      off66 N 0 z U = {v} ∧ off66 N 0 z W = {v} ∧ off66 N 0 z V = ∅ ∧
      (path66 N 0 t).card + (off66 N 0 z V).card < 1 := by
  intro t v N C U
  have fit : 2 * 1 ≤ H.d := by
    have ha : DenseAttentionBridge.family.all (fun G => decide (2 * 1 ≤ G.d)) = true := by decide
    exact of_decide_eq_true (List.all_eq_true.mp ha H fh)
  let a : E66 (1 + 1) := WithLp.toLp 2 ![1, 0]
  let X : Head67 1 H.d := ⟨fit, ⟨π / 3, π, by positivity, by linarith [pi_pos], le_rfl⟩,
    fun _ => 1, fun j => j * π, 0, fun x => if x = t then 0 else π,
    fun _ => a, a, fun _ => a, 0, fun _ => 0⟩
  let A := fun _ : E66 H.d => (0 : E66 1)
  let W := node66 X.Q 0 X.K A id U
  let V := node66 X.Q 0 X.K A id (X.meet U)
  have hs : split66 A id := by intro x y; simp [A]
  have ht : t ∈ N := by simp [N]
  have hvn : v ≠ t := by decide
  have score (j : ℕ) : inner ℝ X.Q (X.K j) = cos (j * π) := by
    rw [Head67.Q, Head67.K, join_inner67, rotKey, rotateHalfDot, sum_dot]
    simp only [plane_rot]
    simp [X, rot67, dot2, a, plane, Fin.castAdd, Fin.natAdd, Fin.castLE]
  have good : inner ℝ X.Q (X.K 0) = 1 := by simp [score]
  have bad : inner ℝ X.Q (X.K 1) = -1 := by simp [score]
  have ho : ∀ x ∈ N, ∀ j ∈ x, inner ℝ X.Q (X.K j) ≤ U x :=
    fun _ _ j _ => (score j).le.trans (cos_le_one _)
  have hqnorm : ‖X.Q‖ = 1 := by
    apply (sq_eq_sq₀ (norm_nonneg _) zero_le_one).mp
    rw [← real_inner_self_eq_norm_sq, Head67.Q, join_inner67, inner_zero_right, add_zero,
      real_inner_self_eq_norm_sq, rotateHalfNormSq]
    norm_num [X, a, EuclideanSpace.norm_sq_eq, Fin.sum_univ_add, Fin.castAdd, Fin.natAdd, Fin.castLE]
  have hk1norm : ‖X.K 1‖ = 1 := by
    apply (sq_eq_sq₀ (norm_nonneg _) zero_le_one).mp
    rw [← real_inner_self_eq_norm_sq, Head67.K, join_inner67, inner_zero_right, add_zero,
      real_inner_self_eq_norm_sq, rotKey, rotateHalfNormSq]
    norm_num [X, a, EuclideanSpace.norm_sq_eq, Fin.sum_univ_add, Fin.castAdd, Fin.natAdd, Fin.castLE]
  have wv : W v = 1 := by
    have hne : v.Nonempty := ⟨1, by simp [v]⟩
    unfold W
    rw [node66, dite_eq_left hne]
    simp [A, U, upper66, boxU, boxOn, rad66, v, hqnorm, hk1norm]
  have vt : 1 ≤ V t := by
    have hi : 0 ∈ t := by simp [t]
    have hne : t.Nonempty := ⟨0, hi⟩
    unfold V
    rw [← good, node66, dite_eq_left hne]
    exact le_min (X.meet_sound hi (ho t ht 0 hi)) (splitBound66 hs _ _ _ hne hi)
  have vv : V v < 1 := by
    have hne : v.Nonempty := ⟨1, by simp [v]⟩
    unfold V
    rw [node66, dite_eq_left hne]
    refine lt_of_le_of_lt (min_le_left _ _) ?_
    rw [Head67.meet, dite_eq_left hne]
    refine lt_of_le_of_lt (min_le_right _ _) ?_
    norm_num [X, hvn, U67, halfSpan, pairNormOn, slowPlanes, v, localBound, chord, pi_pos,
      n2, a, dot2, plane, rotateHalf, rot67, Fin.natAdd, Fin.castAdd, Fin.castLE]
  have route : Route66 N N C 0 t := by
    refine ⟨Subset.rfl, by simp [C], ⟨t, ht, by simp [t]⟩, ?_⟩
    simp [N, v, t]
  have run : Run66 C V N 1 {v} {t} := by
    have hbest : ∀ y ∈ N, V y ≤ V t := by
      intro y hy
      rcases (show y = t ∨ y = v by simpa [N] using hy) with rfl | rfl
      · exact le_rfl
      · exact vv.le.trans vt
    simpa [N, C, hvn, Ne.symm hvn] using Run66.pop (Run66.init (C := C) (U := V) (R := N))
      ht (by simp) (by simp [C]) hbest
  have off : off66 N 0 1 V = ∅ := by simp [off66, N, t, v]; exact vv
  have offW : off66 N 0 1 W = {v} := by
    ext x
    simp only [off66, mem_filter, mem_insert, mem_singleton, N, t, v]
    constructor
    · rintro ⟨rfl | rfl, h0, _⟩
      · exact (h0 (by simp)).elim
      · rfl
    · rintro rfl
      exact ⟨Or.inr rfl, by decide, by rw [wv]⟩
  refine ⟨X, good, bad, ho, route, run, ?_, ?_, ?_, ?_⟩
  · simp [good, off66, N, t, v, U]
    decide
  · rw [good]; exact offW
  · rw [good]; exact off
  · change (path66 N 0 t).card + (off66 N 0 (inner ℝ X.Q (X.K 0)) V).card < 1
    rw [good, off]
    decide

/-- Direct in-module operational non-vacuity check: instantiates `sevenRoPEPhaseInvariantBridge` on
`traceWitness67` for every architecture in `DenseAttentionBridge.family`, proving strict competitor
shrinkage `off66 V ⊂ off66 W` attributable to Module #67 beyond Module #66's `node66 U` alone. -/
theorem bridgeWitness67 (H : HubSpec) (fh : H ∈ DenseAttentionBridge.family) :
    let t : Cell := {0}
    let v : Cell := {1}
    let N : Cells := {t, v}
    let U : Cell → ℝ := fun _ => 1
    ∃ X : Head67 1 H.d,
      let W := node66 X.Q 0 X.K (fun _ => (0 : E66 1)) id U
      let V := node66 X.Q 0 X.K (fun _ => (0 : E66 1)) id (X.meet U)
      let z := inner ℝ X.Q (X.K 0)
      ready H = true ∧ Certified H ∧ Nonempty (HubModel H) ∧ TailTightened H ∧
      LayerLaw H ∧ HorizonLaw H.vocab ∧ WideLaw H ∧ RoPEEnvelopeTiltLaw H ∧
      SpectrumSlowBandLaw H ∧ V = X.meet W ∧
      off66 N 0 z V ⊂ off66 N 0 z W ∧ t ∈ ({t} : Cells) := by
  intro t v N U
  obtain ⟨X, _, _, ho, route, run, _, hW, hV, hbud⟩ := traceWitness67 H fh
  have hs : split66 (fun _ : E66 H.d => (0 : E66 1)) id := by intro x y; simp
  have bin : ∀ x : Cell, (∅ : Cells) = ∅ ∨ (∅ : Cells).card = 2 := fun _ => Or.inl rfl
  obtain ⟨hr, hc, hm, ht, hl, hh, _, hw, he, hsp, heq, hsubW, _, _, hreach⟩ :=
    sevenRoPEPhaseInvariantBridge H fh X 0 (fun _ => (0 : E66 1)) id hs ho route bin run
  refine ⟨X, hr, hc, hm, ht, hl, hh, hw, he, hsp, heq, ?_, hreach hbud⟩
  rw [Finset.ssubset_iff_subset_ne]
  exact ⟨hsubW, by rw [hV, hW]; simp⟩

/-- Pair width and chord coefficient, crossover denominator, peak denominator,
half-turn inflation factor, inherited wide-cell slack. These are identities, not tuning knobs. -/
def policyTuple67 : ℕ × ℕ × ℕ × ℕ × ℕ := (2, 3, 4, 3, policyTuple66.2.2.2.2.2)

theorem policyLedger67 : policyTuple67 = (2, 3, 4, 3, 0) := by rfl

theorem policyCertCoupling67 :
    let (w, cross, peak, infl, slack) := policyTuple67
    (∀ m : ℕ, w * m = m + m) ∧
    (∀ φ : ℝ, chord φ = w * sin (φ / w)) ∧
    (∀ φ ∈ Set.Icc (0 : ℝ) π, chord φ < 1 ↔ φ < π / cross) ∧
    chord (π / cross) = 1 ∧ chord (π / w) = √(w : ℝ) ∧ chord π = (w : ℝ) ∧
    (∀ q k : ℝ × ℝ, dot2 q k = n2 q * n2 k → 0 < n2 q * n2 k →
      dot2 q k + n2 q * n2 (rot67 π k - k) = infl * n2 q * n2 k) ∧
    (∀ α ∈ Set.Ioo (0 : ℝ) (π / w), cos α + sin α ≤ √(w : ℝ)) ∧
    cos (π / peak) + sin (π / peak) = √(w : ℝ) ∧
    (∀ δ : ℝ, chord (|(0 : ℝ)| * δ) = (slack : ℝ)) ∧
    (∀ m V H : ℝ, 0 ≤ V → 0 ≤ H → massScore (slack : ℝ) m V H = m) := by
  rw [policyLedger67]
  dsimp only
  norm_num only [Nat.cast_ofNat, Nat.cast_zero]
  refine ⟨two_mul, fun _ => rfl, fun _ h => (crossover67 h.1 h.2).1,
    chord_values67.1, chord_values67.2.1, chord_values67.2.2, ?_, ?_, ?_, ?_, ?_⟩
  · intro q k ha hp
    exact (fixedAnchorDominance67 q k π ⟨pi_pos, le_rfl⟩ ha hp).2.2 rfl
  · intro α h
    have hμ := (meanCenteredDominance67 (1, 0) (1, 0) α h
      (by norm_num [dot2, n2]) (by norm_num [n2])).2.2.2
    have hle := hμ.2.2.1
    rw [hμ.1] at hle
    simpa [n2] using hle
  · rw [Real.cos_pi_div_four, Real.sin_pi_div_four]
    ring
  · simp [chord]
  · exact fun m V H hv hh => massScoreZeroSlack (m := m) hv hh

end
end Chord.V80.RoPEPhaseInvariantRetrieval
