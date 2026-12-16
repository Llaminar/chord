/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Chord.ReversibleBarrier
import Mathlib.Analysis.SpecificLimits.Basic

/-!
# Direct bilinear work, Monarch paths and lazy expert updates

One multiply and one addition are charged for each parameter-token incidence
in each required pass. A schedule can repeat incidences. The lower bound uses
coverage and therefore does not constrain alternative matrix algorithms.
-/

noncomputable section

namespace Chord

open Finset Filter Topology

/-- Three passes are primal, input cotangent and weight cotangent.
The additional passes rematerialize the primal. -/
abbrev Incidence (P N repeats : ℕ) :=
  Fin (3 + repeats) × Fin N × Fin P

theorem direct_work_floor {P N r : ℕ} {Calls : Type*} [Fintype Calls]
    (schedule : Calls → Incidence P N r) (covers : Function.Surjective schedule) :
    (6 + 2 * r) * P * N ≤ 2 * Fintype.card Calls := by
  have h := Fintype.card_le_of_surjective schedule covers
  simp [Incidence, Fintype.card_prod] at h
  calc
    _ = 2 * ((3 + r) * (N * P)) := by ring
    _ ≤ _ := Nat.mul_le_mul_left 2 h

/-- Enumerating the product once gives the matching schedules. -/
theorem direct_work_exact (P N : ℕ) :
    2 * Fintype.card (Incidence P N 0) = 6 * P * N ∧
    2 * Fintype.card (Incidence P N 1) = 8 * P * N := by
  simp only [Incidence, Fintype.card_prod, Fintype.card_fin]
  constructor <;> ring

/-- A full layer checkpoint schedule and the instrumented inverse each repeat
one primal per layer. Here P counts active weights per layer. -/
theorem replay_work_memory {U : Type*} [AddCommGroup U] [SMul ℝ U] {E K : ℕ}
    (ps : List (RoutedLayer U E K)) (x : U × U) (P N t : ℕ)
    (hd : 2 < ps.length) (ht : 0 < t) :
    let r := replay t ps (forwardNetwork ps x)
    2 * Fintype.card (Incidence P N 0) * ps.length + 2 * P * N * r.2.1 =
      2 * Fintype.card (Incidence P N 1) * ps.length ∧
    r.2.2 < ps.length * t := by
  rw [replay_cost]
  dsimp only
  rw [(direct_work_exact P N).1, (direct_work_exact P N).2]
  exact ⟨by ring, Nat.mul_lt_mul_of_pos_right hd ht⟩

/-- Equal-sized private experts. Shared weights and routing are outside this ratio. -/
theorem expert_fraction {E K : ℕ} (hk : K < E) {cost : ℝ} (hc : 0 < cost)
    (S : Finset (Fin E)) (hs : S.card = K) :
    (∑ _ ∈ S, cost) / (∑ _ : Fin E, cost) = (K : ℝ) / E ∧
    (∑ _ ∈ S, cost) < ∑ _ : Fin E, cost := by
  have h : (K : ℝ) < E := by exact_mod_cast hk
  simp only [sum_const, hs, card_univ, Fintype.card_fin, nsmul_eq_mul]
  exact ⟨mul_div_mul_right _ _ hc.ne', mul_lt_mul_of_pos_right h hc⟩

theorem router_dominated_iff {d : ℝ} (hd : 0 < d) (E K w : ℝ) :
    2 * d * E < 2 * K * d * w ↔ E < K * w := by
  rw [show 2 * K * d * w = 2 * d * (K * w) by ring]
  exact mul_lt_mul_iff_right₀ (by positivity)

/-- Compare a routed pass including its router with an unrouted all-expert pass. -/
theorem routed_speedup_iff {d : ℝ} (hd : 0 < d) (E K w : ℝ) :
    2 * d * E + 2 * K * d * w < 2 * E * d * w ↔ E < (E - K) * w := by
  rw [← lt_sub_iff_add_lt, show 2 * E * d * w - 2 * K * d * w =
    2 * d * ((E - K) * w) by ring]
  exact mul_lt_mul_iff_right₀ (by positivity)

/-- Sharp AM–GM bound for a pair of Monarch legs. -/
theorem monarch_optimum {h a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : h = a * b) :
    4 * h * √h ≤ 2 * h * (a + b) ∧
    (2 * h * (a + b) = 4 * h * √h ↔ a = √h ∧ b = √h) := by
  have hh : 0 < h := hab.symm ▸ mul_pos ha hb
  have hs := Real.sq_sqrt hh.le
  have hsum : 2 * √h ≤ a + b := by
    nlinarith [sq_nonneg (a - b), Real.sqrt_nonneg h]
  constructor
  · nlinarith [mul_le_mul_of_nonneg_left hsum hh.le]
  · constructor
    · intro he
      have eq : 2 * √h = a + b := by
        apply mul_left_cancel₀ hh.ne'
        linarith
      have heq : a = b := by nlinarith [congrArg (fun x : ℝ => x ^ 2) eq]
      constructor <;> linarith
    · rintro ⟨h₁, h₂⟩
      rw [h₁, h₂]
      ring

theorem monarch_beats_dense {h : ℝ} (hh : 0 < h) (a b : ℝ) :
    2 * h * (a + b) < 2 * h ^ 2 ↔ a + b < h := by
  rw [show 2 * h ^ 2 = 2 * h * h by ring]
  exact mul_lt_mul_iff_right₀ (by positivity)

theorem balanced_threshold {h : ℝ} (hh : 0 < h) :
    2 * h * (√h + √h) < 2 * h ^ 2 ↔ 4 < h := by
  rw [monarch_beats_dense hh]
  have hs := Real.sq_sqrt hh.le
  have hp := Real.sqrt_pos.mpr hh
  constructor <;> intro he <;> nlinarith

/-- The two moment arrays per weight versus momentum per weight and
one second moment per leg per path. -/
theorem path_slots (h a b : ℕ) :
    (∑ _ : Fin h, (2 * a + 2 * b)) = 2 * h * (a + b) ∧
    (∑ _ : Fin h, ((a + 1) + (b + 1))) = h * (a + b) + 2 * h := by
  simp only [sum_const, card_univ, Fintype.card_fin, smul_eq_mul]
  constructor <;> ring

/-- Fraction of AdamW state saved, excluding parameters and gradients. -/
def saving (h a b : ℝ) : ℝ := 1 - (h * (a + b) + 2 * h) / (2 * h * (a + b))

theorem saving_exact {h a b : ℝ} (hh : 0 < h) (hs : 0 < a + b) :
    saving h a b = (a + b - 2) / (2 * (a + b)) := by
  unfold saving
  field_simp
  ring

theorem balanced_saving {k : ℝ} (hk : 0 < k) :
    saving (k * k) k k = (k - 1) / (2 * k) := by
  rw [saving_exact (by positivity) (by positivity)]
  field_simp
  ring

theorem saving_strict {j k : ℝ} (hj : 0 < j) (hjk : j < k) :
    saving (j * j) j j < saving (k * k) k k ∧ saving (k * k) k k < 1 / 2 := by
  have hk := hj.trans hjk
  rw [balanced_saving hj, balanced_saving hk]
  constructor <;> field_simp <;> linarith

theorem saving_limit :
    Tendsto (fun k : ℕ => saving ((k + 1 : ℝ) * (k + 1)) (k + 1) (k + 1))
      atTop (𝓝 (1 / 2)) := by
  have h : Tendsto (fun k : ℕ => 1 / ((k : ℝ) + 1)) atTop (𝓝 0) :=
    tendsto_one_div_add_atTop_nhds_zero_nat
  have h' := (tendsto_const_nhds (x := (1 : ℝ)) |>.sub h).div_const 2
  rw [sub_zero] at h'
  apply h'.congr
  intro k
  rw [balanced_saving (by positivity)]
  field_simp

theorem saving_8192 : saving 4096 64 64 = 63 / 128 := by
  norm_num [saving]

/-- Eager decoupled decay starting at absolute clock t with no other update. -/
def idleDecay (η : ℕ → ℝ) (c w : ℝ) (t : ℕ) : ℕ → ℝ
  | 0 => w
  | n + 1 => (1 - η (t + n) * c) * idleDecay η c w t n

theorem lazy_decay (η : ℕ → ℝ) (c w : ℝ) (t n : ℕ) :
    idleDecay η c w t n = (∏ i ∈ Ico t (t + n), (1 - η i * c)) * w := by
  induction n with
  | zero => simp [idleDecay]
  | succ n ih =>
    rw [idleDecay, ih, ← Nat.add_assoc, prod_Ico_succ_top (Nat.le_add_right t n)]
    ring

/-- Two reads of a shared prefix-product clock replace the entire idle loop
when no earlier decay factor has vanished. The interval product above also
handles vanishing factors. -/
theorem lazy_prefix_clock (η : ℕ → ℝ) (c w : ℝ) (t n : ℕ)
    (hne : (∏ i ∈ range t, (1 - η i * c)) ≠ 0) :
    idleDecay η c w t n =
      ((∏ i ∈ range (t + n), (1 - η i * c)) / ∏ i ∈ range t, (1 - η i * c)) * w := by
  rw [lazy_decay, ← prod_range_mul_prod_Ico _ (Nat.le_add_right t n),
    mul_div_cancel_left₀ _ hne]

theorem lazy_constant (η c w : ℝ) (t n : ℕ) :
    idleDecay (fun _ => η) c w t n = (1 - η * c) ^ n * w := by
  rw [lazy_decay]
  simp

/-- Cost in expert-state touches for one event, assuming the scalar decay
product is available independently of each idle expert. -/
theorem lazy_traffic {E K : ℕ} (S : Finset (Fin E)) (hs : S.card = K) (hk : K < E)
    {m : ℕ} (hm : 0 < m) :
    (∑ _ ∈ S, m) = K * m ∧ (∑ _ ∈ S, m) < ∑ _ : Fin E, m := by
  simp only [sum_const, hs, smul_eq_mul, card_univ, Fintype.card_fin]
  exact ⟨trivial, Nat.mul_lt_mul_of_pos_right hk hm⟩

/-- Even one nonzero momentum update invalidates pure idle decay. -/
theorem momentum_separation {η m : ℝ} (hη : η ≠ 0) (hm : m ≠ 0) (w c : ℝ) :
    (1 - η * c) * w - η * m ≠ idleDecay (fun _ => η) c w 0 1 := by
  rw [lazy_constant, pow_one]
  intro h
  exact mul_ne_zero hη hm (by linarith)

end Chord

end
