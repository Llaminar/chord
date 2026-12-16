/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Chord.Prelude

/-!
# Reversible sparse shears, boundary storage and replay

A list fixes the weights and all routing functions. Only the two rails
cross an inverse layer. The checkpoint bound concerns independent prefix
replays from fixed anchors, without saving intermediate replay results.
-/

noncomputable section

namespace Chord

open Finset

section Network

variable {U : Type*} {E K : ℕ}

/-- The selection budget includes ties broken by any deterministic rule. -/
structure RoutedLayer (U : Type*) (E K : ℕ) where
  /-- Multiplier common to the two updates. -/
  scale : ℝ
  /-- First shear evaluated on the old second rail. -/
  mix : U → U
  /-- Unconditional term in the second shear. -/
  shared : U → U
  /-- Deterministic selected experts, indexed by the updated first rail. -/
  route : U → Finset (Fin E)
  /-- At most K selected experts at any input. -/
  budget : ∀ x, (route x).card ≤ K
  /-- Input-dependent expert coefficients. -/
  weight : U → Fin E → ℝ
  /-- One arbitrary function per private expert. -/
  expert : Fin E → U → U

variable [AddCommGroup U] [SMul ℝ U]

/-- The shared expert and only the selected, weighted experts. -/
def sparseMoE (p : RoutedLayer U E K) (u : U) : U :=
  p.shared u + ∑ e ∈ p.route u, p.weight u e • p.expert e u

/-- Apply the two triangular updates in order. -/
def shear (p : RoutedLayer U E K) (x : U × U) : U × U :=
  let u := x.1 + p.scale • p.mix x.2
  (u, x.2 + p.scale • sparseMoE p u)

/-- The updated first rail determines the route without any saved decisions. -/
def unshear (p : RoutedLayer U E K) (x : U × U) : U × U :=
  let v := x.2 - p.scale • sparseMoE p x.1
  (x.1 - p.scale • p.mix v, v)

/-- Layers in execution order. -/
def forwardNetwork (ps : List (RoutedLayer U E K)) (x : U × U) : U × U :=
  ps.foldl (fun state p => shear p state) x

/-- One traversal from last layer to first. -/
def reverseNetwork (ps : List (RoutedLayer U E K)) (x : U × U) : U × U :=
  ps.foldr unshear x

theorem reverseNetwork_comp_forwardNetwork (ps : List (RoutedLayer U E K)) :
    reverseNetwork ps ∘ forwardNetwork ps = id := by
  funext x
  induction ps generalizing x with
  | nil => simp [forwardNetwork, reverseNetwork]
  | cons p ps ih =>
    change unshear p (reverseNetwork ps (forwardNetwork ps (shear p x))) = x
    simp only [Function.comp_apply, id_eq] at ih
    rw [ih]
    simp [shear, unshear]

theorem forwardNetwork_comp_reverseNetwork (ps : List (RoutedLayer U E K)) :
    forwardNetwork ps ∘ reverseNetwork ps = id := by
  funext x
  induction ps generalizing x with
  | nil => simp [forwardNetwork, reverseNetwork]
  | cons p ps ih =>
    change forwardNetwork ps (shear p (unshear p (reverseNetwork ps x))) = x
    simpa [shear, unshear] using ih x

/-- Instrument the inverse traversal with layer calls and peak full payload slots.
Each step reuses the same residual and adjoint buffers. -/
def replay (t : ℕ) (ps : List (RoutedLayer U E K)) (x : U × U) :
    (U × U) × ℕ × ℕ :=
  ps.foldr (fun p s => (unshear p s.1, s.2.1 + 1, max (t + t) s.2.2)) (x, 0, t + t)

theorem replay_cost (t : ℕ) (ps : List (RoutedLayer U E K)) (x : U × U) :
    replay t ps (forwardNetwork ps x) = (x, ps.length, 2 * t) := by
  induction ps generalizing x with
  | nil => simp [replay, forwardNetwork, two_mul]
  | cons p ps ih =>
    simp only [replay, forwardNetwork, List.foldl_cons, List.foldr_cons, List.length_cons] at *
    rw [ih]
    simp [two_mul, shear, unshear]

end Network

/-- An independent residual and adjoint over a common alphabet need two full buffers. -/
theorem boundary_floor {q t m : ℕ} (hq : 1 < q)
    (enc : ((Fin t → Fin q) × (Fin t → Fin q)) → Fin m → Fin q)
    (dec : (Fin m → Fin q) → (Fin t → Fin q) × (Fin t → Fin q))
    (h : Function.LeftInverse dec enc) : 2 * t ≤ m := by
  have he := Fintype.card_le_of_injective enc h.injective
  simpa [Fintype.card_prod, Fintype.card_fun, ← pow_add, pow_le_pow_iff_right₀ hq,
    two_mul] using he

/-- A non-injective branch with a colliding residual update on integers. -/
theorem residual_collision :
    ∃ g : ℤ → ℤ, ¬ Function.Injective g ∧
      ¬ ∃ inv : ℤ → ℤ, Function.LeftInverse inv (fun x => x + g x) := by
  refine ⟨fun x => -|x|, fun h => ?_, ?_⟩
  · have := h (a₁ := 1) (a₂ := -1) (by norm_num)
    norm_num at this
  · rintro ⟨inv, h⟩
    have := h.injective (a₁ := 0) (a₂ := 1) (by norm_num)
    norm_num at this

/-- Recover each offset by starting over at the stored segment input. -/
def prefixReplays (s : ℕ) : ℝ := ∑ j ∈ range s, (j : ℝ)

theorem prefixReplays_exact (s : ℕ) :
    prefixReplays s = s * ((s : ℝ) - 1) / 2 := by
  induction s with
  | zero => simp [prefixReplays]
  | succ s ih =>
    unfold prefixReplays at *
    rw [sum_range_succ, ih]
    push_cast
    ring

/-- Cauchy–Schwarz applied to actual segment lengths. Add L for the initial pass. -/
theorem checkpoint_floor {C L : ℕ} (hC : 0 < C) (s : Fin C → ℕ)
    (hL : ∑ i, s i = L) :
    (L : ℝ) * (L / (C : ℝ) - 1) / 2 ≤ ∑ i, prefixReplays (s i) := by
  have hc : (0 : ℝ) < C := by exact_mod_cast hC
  have hs : ∑ i, (s i : ℝ) = L := by exact_mod_cast hL
  have cs := sum_mul_sq_le_sq_mul_sq univ (fun _ : Fin C => (1 : ℝ)) (fun i => (s i : ℝ))
  simp [hs] at cs
  simp_rw [prefixReplays_exact, mul_sub, mul_one, ← sq]
  simp_rw [div_eq_mul_inv _ (2 : ℝ)]
  rw [← sum_mul, sum_sub_distrib, hs]
  field_simp
  nlinarith

/-- For fixed positive depth, increasing the checkpoint budget strictly
decreases the real-valued floor, even between divisors of L. -/
theorem checkpoint_tradeoff {C D L : ℕ} (hc : 0 < C) (hd : C < D) (hl : 0 < L) :
    (L : ℝ) * (L / (D : ℝ) - 1) / 2 < (L : ℝ) * (L / (C : ℝ) - 1) / 2 := by
  have hC : (0 : ℝ) < C := by exact_mod_cast hc
  have hD : (C : ℝ) < D := by exact_mod_cast hd
  have hL : (0 : ℝ) < L := by exact_mod_cast hl
  have h := div_lt_div_of_pos_left hL hC hD
  exact div_lt_div_of_pos_right (mul_lt_mul_of_pos_left (sub_lt_sub_right h 1) hL)
    (by norm_num)

theorem checkpoint_strict {C L : ℕ} (hC : 0 < C) (h : C < L)
    (s : Fin C → ℕ) (hL : ∑ i, s i = L) :
    0 < ∑ i, prefixReplays (s i) := by
  have hc : (0 : ℝ) < C := by exact_mod_cast hC
  have hl : (C : ℝ) < L := by exact_mod_cast h
  have hp := hc.trans hl
  have hr := sub_pos.mpr ((one_lt_div hc).mpr hl)
  exact lt_of_lt_of_le (by positivity) (checkpoint_floor hC s hL)

theorem zero_replay_storage {C L : ℕ} (hC : 0 < C) (s : Fin C → ℕ)
    (hL : ∑ i, s i = L) (hz : ∑ i, prefixReplays (s i) = 0) (t : ℕ) :
    L * t ≤ C * t := by
  apply Nat.mul_le_mul_right
  exact le_of_not_gt fun h => (checkpoint_strict hC h s hL).ne hz.symm

/-- Equal segments attain the lower bound, including unit segments. -/
theorem uniform_checkpoint_sharp {C : ℕ} (hc : 0 < C) (s : ℕ) :
    ∑ _ : Fin C, prefixReplays s =
      ((C : ℝ) * s) * ((C : ℝ) * s / C - 1) / 2 := by
  have hp : (0 : ℝ) < C := by exact_mod_cast hc
  simp [prefixReplays_exact]
  field_simp

/-- Integer balancing is necessary at a minimum. Moving the last layer
of the longer segment to the shorter one saves exactly the excess over one. -/
theorem segment_exchange {s t : ℕ} (h : t < s) :
    prefixReplays (s + 1) + prefixReplays t -
      (prefixReplays s + prefixReplays (t + 1)) = (s : ℝ) - t ∧
    prefixReplays s + prefixReplays (t + 1) < prefixReplays (s + 1) + prefixReplays t := by
  have hst : (t : ℝ) < s := by exact_mod_cast h
  unfold prefixReplays
  rw [sum_range_succ, sum_range_succ]
  constructor <;> linarith

/-- Real error budget for one coordinate. Use zero increments and radii on idle writes. -/
def certificate (n : ℕ) (a b u v : ℕ → ℝ) : ℝ :=
  ∑ i ∈ range n, (|a i - b i| + u i + v i)

/-- Forward addition and backward subtraction have independently bounded errors. -/
theorem shear_roundoff {x xp y yp a b u v : ℝ}
    (hf : |xp - (x + a)| ≤ u) (hr : |y - (yp - b)| ≤ v) :
    |y - x| ≤ |yp - xp| + |a - b| + u + v := by
  rw [abs_le] at hf hr ⊢
  constructor
  · linarith [neg_le_abs (yp - xp), neg_le_abs (a - b)]
  · linarith [le_abs_self (yp - xp), le_abs_self (a - b)]

/-- Index zero is the common terminal buffer. Each step undoes one write. -/
theorem sweep_certificate (n : ℕ) (x y a b u v : ℕ → ℝ) (h0 : y 0 = x 0)
    (hf : ∀ i < n, |x i - (x (i + 1) + a i)| ≤ u i)
    (hr : ∀ i < n, |y (i + 1) - (y i - b i)| ≤ v i) :
    |y n - x n| ≤ certificate n a b u v := by
  induction n with
  | zero => simp [certificate, h0]
  | succ n ih =>
    have h := ih (fun i hi => hf i (Nat.lt_succ_of_lt hi))
      (fun i hi => hr i (Nat.lt_succ_of_lt hi))
    unfold certificate at *
    rw [sum_range_succ]
    linarith [shear_roundoff (hf n (by omega)) (hr n (by omega))]

/-- Summing the sweep over the boundary also covers interleaved rail updates. -/
theorem boundary_certificate {I : Type*} [Fintype I] (n : ℕ)
    (x y a b u v : I → ℕ → ℝ) (h0 : ∀ j, y j 0 = x j 0)
    (hf : ∀ j i, i < n → |x j i - (x j (i + 1) + a j i)| ≤ u j i)
    (hr : ∀ j i, i < n → |y j (i + 1) - (y j i - b j i)| ≤ v j i) :
    ∑ j, |y j n - x j n| ≤ ∑ j, certificate n (a j) (b j) (u j) (v j) :=
  sum_le_sum fun j _ => sweep_certificate n _ _ _ _ _ _ (h0 j) (hf j) (hr j)

theorem certificate_no_drift (n : ℕ) (a b u v : ℕ → ℝ)
    (h : ∀ i < n, a i = b i) :
    certificate n a b u v = ∑ i ∈ range n, (u i + v i) := by
  apply sum_congr rfl
  intro i hi
  simp [h i (mem_range.mp hi)]

theorem certificate_strict (n : ℕ) (a b u v : ℕ → ℝ)
    (h : ∃ i < n, a i ≠ b i) :
    ∑ i ∈ range n, (u i + v i) < certificate n a b u v := by
  obtain ⟨j, hj, hne⟩ := h
  apply sum_lt_sum
  · intro i _
    linarith [abs_nonneg (a i - b i)]
  · exact ⟨j, mem_range.mpr hj, by linarith [abs_pos.mpr (sub_ne_zero.mpr hne)]⟩

/-- Exact integer accumulation in any nonnegative unit, in particular 2^(-1074). -/
theorem dyadic_certificate (n : ℕ) (a b u v : ℕ → ℤ) {d : ℝ} (hd : 0 ≤ d) :
    certificate n (fun i => d * a i) (fun i => d * b i)
      (fun i => d * u i) (fun i => d * v i) =
    d * ((∑ i ∈ range n, (|a i - b i| + u i + v i) : ℤ) : ℝ) := by
  unfold certificate
  push_cast
  rw [mul_sum]
  apply sum_congr rfl
  intro i _
  rw [← mul_sub, abs_mul, abs_of_nonneg hd]
  ring

end Chord

end
