/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Chord.ActiveComputeAndMoE

/-!
# Capacity and the shared cross-vendor cut

The two accelerators in A and the four in B are pooled inside each island.
All A–B traffic crosses a single aggregate bandwidth budget. Host memory
is a separate NUMA pool. Rates and capacities are model inputs.
-/

noncomputable section

namespace Chord

open Finset

/-- The switch and host links can impose additional constraints. -/
structure HeterogeneousRig where
  /-- Pooled hot-island VRAM. -/
  memA : ℝ
  /-- Pooled expert-clique VRAM. -/
  memB : ℝ
  /-- Host memory across the NUMA nodes. -/
  memH : ℝ
  /-- Sustained hot-island arithmetic rate. -/
  computeA : ℝ
  /-- Sustained expert arithmetic rate. -/
  computeB : ℝ
  /-- Intra-clique switch bandwidth. -/
  switchBW : ℝ
  /-- Host staging bandwidth. -/
  hostBW : ℝ
  /-- Shared cut capacity in bytes per time unit. -/
  uplink : ℝ
  /-- All three memory pools are nonempty. -/
  memory : 0 < memA ∧ 0 < memB ∧ 0 < memH
  /-- The two accelerator rates are positive. -/
  compute : 0 < computeA ∧ 0 < computeB
  /-- All modeled link rates are positive. -/
  bandwidth : 0 < switchBW ∧ 0 < hostBW ∧ 0 < uplink

/-- Fixed island loads and an additional divisible, GPU-only load. -/
def resident (r : HeterogeneousRig) (a b host movable : ℝ) : Prop :=
  ∃ x y : ℝ, 0 ≤ x ∧ 0 ≤ y ∧ x + y = movable ∧
    a + x ≤ r.memA ∧ b + y ≤ r.memB ∧ host ≤ r.memH

theorem residency_iff (r : HeterogeneousRig) (a b host : ℝ) {m : ℝ} (hm : 0 ≤ m) :
    resident r a b host m ↔
    a ≤ r.memA ∧ b ≤ r.memB ∧ host ≤ r.memH ∧ a + b + m ≤ r.memA + r.memB := by
  constructor
  · rintro ⟨x, y, hx, hy, he, ha, hb, hh⟩
    exact ⟨by linarith, by linarith, hh, by linarith⟩
  · rintro ⟨ha, hb, hh, h⟩
    refine ⟨min m (r.memA - a), m - min m (r.memA - a), ?_, ?_, ?_, ?_, ?_, hh⟩
    · exact le_min hm (sub_nonneg.mpr ha)
    · exact sub_nonneg.mpr (min_le_left _ _)
    · ring
    · linarith [min_le_right m (r.memA - a)]
    · have ht : m - (r.memB - b) ≤ min m (r.memA - a) :=
        le_min (by linarith) (by linarith)
      linarith

/-- Capacities in decimal GB. The separation is independent of the rates. -/
def consumerRig (ca cb sw host up : ℝ) (hc : 0 < ca ∧ 0 < cb)
    (hb : 0 < sw ∧ 0 < host ∧ 0 < up) : HeterogeneousRig where
  memA := 2 * 24
  memB := 4 * 32
  memH := 2 * 128
  computeA := ca
  computeB := cb
  switchBW := sw
  hostBW := host
  uplink := up
  memory := by norm_num
  compute := hc
  bandwidth := hb

/-- Two-byte weights and gradients, two four-byte AdamW moments, 32 one-GB
checkpoints. The alternative keeps two billion AdamW weights in A and twelve
billion balanced-path weights in B. Scratch reserves are 8 and 16 GB. -/
theorem consumer_separation (ca cb sw host up : ℝ) (hc : 0 < ca ∧ 0 < cb)
    (hb : 0 < sw ∧ 0 < host ∧ 0 < up) :
    let r := consumerRig ca cb sw host up hc hb
    let dense : ℝ := 14 * (2 + 2 + 2 * 4) + 32 * 1
    let a : ℝ := 2 * (2 + 2 + 2 * 4) + 2 * 1 + 8
    let b : ℝ := 12 * (2 + 2 + 8 * (1 - saving 4096 64 64)) + 16
    let h : ℝ := 14 * 2 * 4
    r.memA + r.memB < dense ∧ ¬ resident r 0 0 0 dense ∧
    a < r.memA ∧ b < r.memB ∧ h < r.memH ∧ resident r a b h 0 := by
  dsimp only
  rw [saving_8192, residency_iff _ _ _ _ (by norm_num), residency_iff _ _ _ _ le_rfl]
  norm_num [consumerRig]

/-- Aggregate capacity alone can hide an overloaded hot island. -/
theorem pinned_separation (r : HeterogeneousRig) :
    ∃ a : ℝ, a < r.memA + r.memB ∧ ¬ resident r a 0 0 0 := by
  have h := r.memory.2.1
  refine ⟨r.memA + r.memB / 2, by linarith, ?_⟩
  rw [residency_iff _ _ _ _ le_rfl]
  exact fun hbad => by linarith [hbad.1]

/-- J indexes remote token-expert assignments. Both legs carry one uncompressed
activation per assignment and share the same cut over the measured interval. -/
theorem uplink_floor (r : HeterogeneousRig) {J : Type*} [Fintype J]
    (send back : J → ℝ) (φ M K d b T : ℝ)
    (assign : (Fintype.card J : ℝ) = φ * M * K)
    (dispatch : ∀ j, d * b ≤ send j) (receive : ∀ j, d * b ≤ back j)
    (link : ∑ j, (send j + back j) ≤ T * r.uplink) :
    2 * φ * M * K * d * b ≤ ∑ j, (send j + back j) ∧
    2 * φ * M * K * d * b / r.uplink ≤ T := by
  have h : 2 * φ * M * K * d * b ≤ ∑ j, (send j + back j) := by
    calc
      _ = ∑ _ : J, (d * b + d * b) := by
        rw [sum_const, card_univ, nsmul_eq_mul, assign]
        ring
      _ ≤ _ := sum_le_sum fun j _ => add_le_add (dispatch j) (receive j)
  exact ⟨h, (div_le_iff₀ r.bandwidth.2.2).mpr (h.trans link)⟩

/-- Exact serialization time at saturation. A second identical dispatch and
return pair doubles the original pair's cost. -/
def cutTime (r : HeterogeneousRig) (jobs d b : ℝ) : ℝ :=
  (jobs * d * b + jobs * d * b) / r.uplink

theorem redispatch_penalty (r : HeterogeneousRig) {jobs d b : ℝ}
    (hj : 0 < jobs) (hd : 0 < d) (hb : 0 < b) :
    cutTime r (jobs + jobs) d b = 2 * cutTime r jobs d b ∧
    cutTime r jobs d b < cutTime r (jobs + jobs) d b := by
  have hp := r.bandwidth.2.2
  have ht : 0 < cutTime r jobs d b := by unfold cutTime; positivity
  have he : cutTime r (jobs + jobs) d b = 2 * cutTime r jobs d b := by
    unfold cutTime
    ring
  exact ⟨he, by linarith⟩

/-- Perfect overlap in the fluid model with no other bottleneck. -/
theorem overlap_iff (r : HeterogeneousRig) {jobs d b : ℝ}
    (hj : 0 < jobs) (hd : 0 < d) (hb : 0 < b) (F : ℝ) :
    cutTime r jobs d b ≤ jobs * F / r.computeB ↔
      r.computeB / r.uplink ≤ F / (2 * d * b) := by
  rw [cutTime, div_le_div_iff₀ r.bandwidth.2.2 r.compute.2,
    div_le_div_iff₀ r.bandwidth.2.2 (by positivity)]
  calc
    _ ↔ jobs * (r.computeB * (2 * d * b)) ≤ jobs * (F * r.uplink) := by
      ring_nf
    _ ↔ _ := mul_le_mul_iff_right₀ hj

/-- Width threshold for the one-product convention F = 2 d w. -/
theorem critical_width (r : HeterogeneousRig) {jobs d b : ℝ}
    (hj : 0 < jobs) (hd : 0 < d) (hb : 0 < b) (w : ℝ) :
    max (cutTime r jobs d b) (jobs * (2 * d * w) / r.computeB) =
      jobs * (2 * d * w) / r.computeB ↔ r.computeB * b / r.uplink ≤ w := by
  rw [max_eq_right_iff, overlap_iff r hj hd hb, div_le_div_iff₀ r.bandwidth.2.2
    (by positivity), div_le_iff₀ r.bandwidth.2.2]
  calc
    _ ↔ 2 * d * (r.computeB * b) ≤ 2 * d * (w * r.uplink) := by ring_nf
    _ ↔ _ := mul_le_mul_iff_right₀ (by positivity)

/-- Vendor-specific deterministic kernels on the same input sequence,
including any shared branch. Routing is recomputed from that input. -/
def islandIncrement {X : Type*} {E : ℕ} (input : ℕ → X)
    (route : X → Finset (Fin E)) (kernel : Bool → Fin E → X → ℝ)
    (place : ℕ → Fin E → Bool) (i : ℕ) : ℝ :=
  ∑ e ∈ route (input i), kernel (place i e) e (input i)

/-- Replaying each selected expert on its original island removes exactly
the placement discrepancy. Other input or reduction changes are excluded. -/
theorem same_island {X : Type*} {E : ℕ} (input : ℕ → X)
    (route : X → Finset (Fin E)) (kernel : Bool → Fin E → X → ℝ)
    (fwd rev : ℕ → Fin E → Bool) (n : ℕ) (u v : ℕ → ℝ)
    (hs : ∀ i < n, ∀ e ∈ route (input i), fwd i e = rev i e) :
    let a := islandIncrement input route kernel fwd
    let b := islandIncrement input route kernel rev
    (∀ i < n, a i = b i) ∧ certificate n a b u v = ∑ i ∈ range n, (u i + v i) := by
  dsimp only
  have he : ∀ i < n, islandIncrement input route kernel fwd i =
      islandIncrement input route kernel rev i := by
    intro i hi
    apply sum_congr rfl
    intro e he
    rw [hs i hi e he]
  exact ⟨he, certificate_no_drift n _ _ _ _ he⟩

/-- An actual nonzero aggregate increment mismatch, with rounding budgets fixed. -/
theorem placement_improvement (n : ℕ) (a same cross u v : ℕ → ℝ)
    (hs : ∀ i < n, a i = same i) (hx : ∃ i < n, a i ≠ cross i) :
    certificate n a same u v < certificate n a cross u v := by
  rw [certificate_no_drift n _ _ _ _ hs]
  exact certificate_strict n _ _ _ _ hx

/-- Even deterministic same-island execution cannot repair a changed replay
input. One selected identity expert suffices to exhibit nonzero drift. -/
theorem input_drift_witness :
    ∃ (route : ℝ → Finset (Fin 1)) (kernel : Bool → Fin 1 → ℝ → ℝ)
      (place : ℕ → Fin 1 → Bool),
      islandIncrement (fun _ => 0) route kernel place 0 ≠
      islandIncrement (fun _ => 1) route kernel place 0 := by
  refine ⟨fun _ => univ, fun _ _ x => x, fun _ _ => true, ?_⟩
  simp [islandIncrement]

end Chord

end
