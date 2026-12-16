/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Chord.ReversibleBarrier
import Mathlib.Data.Fintype.CardEmbedding
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

/-!
# Exact binding, vocabulary rank and identity probes

The sparse witness uses one allowed port per row. A permutation orders
the cyclic complement first and the common ports last. Both write and read
layouts are instances. All matrix statements concern real arithmetic.
-/

noncomputable section

namespace Chord

open Finset Matrix

section Binding

variable {q k m : ℕ} {State : Type*} [Fintype State]

/-- A query to a particular key must expose any discrepancy between tables. -/
theorem recall_capacity (encode : (Fin k → Fin q) → State)
    (read : State → Fin k → Fin q) (exactRead : ∀ t i, read (encode t) i = t i) :
    q ^ k ≤ Fintype.card State := by
  have hi : Function.LeftInverse read encode := fun t => funext (exactRead t)
  simpa [Fintype.card_fun] using Fintype.card_le_of_injective encode hi.injective

theorem recall_collision (encode : (Fin k → Fin q) → State)
    (h : Fintype.card State < q ^ k) :
    ∃ x y, encode x = encode y ∧ ∃ i, x i ≠ y i := by
  obtain ⟨x, y, hxy, he⟩ := Fintype.exists_ne_map_eq_of_card_lt encode
    (by simpa [Fintype.card_fun] using h)
  exact ⟨x, y, he, not_forall.mp (fun hall => hxy (funext hall))⟩

/-- Exact query decoding through a real linear summary requires k coordinates. -/
theorem linear_recall_floor (encode : (Fin k → ℝ) →ₗ[ℝ] (Fin m → ℝ))
    (read : (Fin m → ℝ) → Fin k → ℝ)
    (exactRead : ∀ t i, read (encode t) i = t i) : k ≤ m := by
  have hi : Function.LeftInverse read encode := fun t => funext (exactRead t)
  simpa [Module.finrank_pi] using LinearMap.finrank_le_finrank_of_injective hi.injective

theorem linear_recall_collision (encode : (Fin k → ℝ) →ₗ[ℝ] (Fin m → ℝ))
    (h : m < k) : ∃ x y, encode x = encode y ∧ ∃ i, x i ≠ y i := by
  have hn : ¬ Function.Injective encode := by
    intro hi
    apply h.not_ge
    simpa [Module.finrank_pi] using LinearMap.finrank_le_finrank_of_injective hi
  obtain ⟨x, y, he, hne⟩ := Function.not_injective_iff.mp hn
  exact ⟨x, y, he, not_forall.mp (fun hall => hne (funext hall))⟩

/-- If targets must be pairwise distinct, count injections instead of all functions. -/
theorem distinct_recall_capacity (encode : (Fin k ↪ Fin q) → State)
    (read : State → Fin k → Fin q) (exactRead : ∀ t i, read (encode t) i = t i) :
    q.descFactorial k ≤ Fintype.card State := by
  have hi : Function.Injective encode := by
    intro x y he
    apply Function.Embedding.ext
    intro i
    rw [← exactRead x i, he, exactRead]
  simpa [Fintype.card_embedding_eq] using Fintype.card_le_of_injective encode hi

/-- One previous position per key, updated only after scoring a token. -/
def lastIndex (key : ℕ → Fin k) : ℕ → Fin k → Option ℕ
  | 0 => fun _ => none
  | n + 1 => Function.update (lastIndex key n) (key n) (some n)

/-- The single index selects precisely the latest strict predecessor, including
when a key repeats at the query position. -/
theorem lastIndex_spec (key : ℕ → Fin k) (n : ℕ) (i : Fin k) (j : ℕ) :
    lastIndex key n i = some j ↔
    j < n ∧ key j = i ∧ ∀ t, j < t → t < n → key t ≠ i := by
  induction n with
  | zero => simp [lastIndex]
  | succ n ih =>
    rw [lastIndex]
    by_cases h : i = key n
    · subst i
      rw [Function.update_self, Option.some.injEq]
      constructor
      · rintro rfl
        exact ⟨by omega, rfl, fun t ht htn => by omega⟩
      · rintro ⟨hj, _, hlast⟩
        have : ¬ j < n := fun hlt => hlast n hlt (by omega) rfl
        omega
    · rw [Function.update_of_ne h, ih]
      constructor
      · rintro ⟨hj, he, hlast⟩
        refine ⟨by omega, he, fun t ht htn => ?_⟩
        by_cases heq : t = n
        · exact heq.symm ▸ Ne.symm h
        · exact hlast t ht (by omega)
      · rintro ⟨hj, he, hlast⟩
        have hn : j ≠ n := fun heq => h (by rw [← heq, he])
        exact ⟨by omega, he, fun t ht htn => hlast t ht (by omega)⟩

end Binding

section Vocabulary

variable {V d r : ℕ}

/-- The embedding/readout bank with an independent sparse summand. -/
def hybrid (S : Matrix (Fin V) (Fin d) ℝ) (U : Matrix (Fin V) (Fin r) ℝ)
    (P : Matrix (Fin r) (Fin d) ℝ) := S + U * P

theorem factor_barrier (U : Matrix (Fin V) (Fin r) ℝ)
    (P : Matrix (Fin r) (Fin d) ℝ) (hr : r < d) :
    (U * P).rank ≤ r ∧ (U * P).rank < d ∧ ¬ Function.Injective (U * P).mulVec := by
  have h : (U * P).rank ≤ r :=
    (rank_mul_le_left U P).trans (by simpa using U.rank_le_card_width)
  refine ⟨h, h.trans_lt hr, fun hi => ?_⟩
  have he := linearIndependent_iff_card_eq_finrank_span.mp (mulVec_injective_iff.mp hi)
  rw [rank_eq_finrank_span_cols] at h
  simp only [Fintype.card_fin, Set.finrank] at he
  exact (h.trans_lt hr).ne he.symm

/-- Move the common interval starting at first to the end of the enumeration.
Use first = 0 for reads and first = d/2 for writes. -/
def portPermutation (d g first : ℕ) (h : first + g ≤ d) : Equiv.Perm (Fin d) :=
  let order : Fin d → Fin d := fun i =>
    ⟨if i.val < first then i.val else if i.val < d - g then i.val + g
      else first + (i.val - (d - g)), by split_ifs <;> omega⟩
  Equiv.ofBijective order (Finite.injective_iff_bijective.mp (by
    intro i j he
    have hv := congrArg Fin.val he
    apply Fin.ext
    simp only [order] at hv
    split_ifs at hv <;> omega))

/-- The last g enumerated coordinates are common. The rest use cyclic offsets. -/
def allowedPort (g f : ℕ) (σ : Equiv.Perm (Fin d)) (i : Fin V) (j : Fin d) : Prop :=
  d - g ≤ (σ.symm j).val ∨ ∃ k < f, (i.val + k) % (d - g) = (σ.symm j).val

/-- Pick the first cyclic port, except in the common part of the matching. -/
def cyclicBank (V g : ℕ) (σ : Equiv.Perm (Fin d)) : Matrix (Fin V) (Fin d) ℝ :=
  Matrix.of fun i j =>
    if (if i.val < d then i.val else i.val % (d - g)) = (σ.symm j).val then 1 else 0

theorem cyclic_support {g f : ℕ} (hf : 0 < f) (σ : Equiv.Perm (Fin d))
    (i : Fin V) (j : Fin d) (hn : cyclicBank V g σ i j ≠ 0) :
    allowedPort g f σ i j := by
  simp only [cyclicBank, of_apply, ne_eq, ite_eq_right_iff, one_ne_zero, imp_false,
    not_not] at hn
  by_cases hc : d - g ≤ (σ.symm j).val
  · exact Or.inl hc
  · refine Or.inr ⟨0, hf, ?_⟩
    rw [Nat.add_zero]
    split at hn
    · rw [hn, Nat.mod_eq_of_lt (by omega)]
    · exact hn

/-- Order the matched rows by column. The minor is the identity permutation. -/
theorem cyclic_minor (hV : d ≤ V) (g : ℕ) (σ : Equiv.Perm (Fin d)) :
    (cyclicBank V g σ).submatrix (Fin.castLE hV ∘ σ.symm) id = 1 := by
  ext i j
  simp [cyclicBank, Matrix.one_apply, (σ.symm i).isLt, Fin.val_inj]

theorem cyclic_full_rank (hV : d ≤ V) (g : ℕ) (σ : Equiv.Perm (Fin d)) :
    ((cyclicBank V g σ).submatrix (Fin.castLE hV ∘ σ.symm) id).det = 1 ∧
    (cyclicBank V g σ).rank = d := by
  have h := rank_submatrix_le (cyclicBank V g σ) (Fin.castLE hV ∘ σ.symm) id
  rw [cyclic_minor, rank_one, Fintype.card_fin] at h
  rw [cyclic_minor, det_one]
  exact ⟨rfl, le_antisymm (by simpa using (cyclicBank V g σ).rank_le_card_width) h⟩

/-- Constant factors of inner width one give a strictly positive dense fill. -/
def filledBank (V g : ℕ) (σ : Equiv.Perm (Fin d)) : Matrix (Fin V) (Fin d) ℝ :=
  hybrid (r := 1) (cyclicBank V g σ) (Matrix.of fun _ _ => 1) (Matrix.of fun _ _ => 1)

theorem filled_positive (g : ℕ) (σ : Equiv.Perm (Fin d)) (i : Fin V) (j : Fin d) :
    0 < filledBank V g σ i j := by
  simp [filledBank, hybrid, cyclicBank, Matrix.mul_apply]
  split_ifs <;> norm_num

theorem filled_full_rank (hV : d ≤ V) (g : ℕ) (σ : Equiv.Perm (Fin d)) :
    (filledBank V g σ).rank = d := by
  let S := filledBank V g σ
  let A := S.submatrix (Fin.castLE hV ∘ σ.symm) id
  have he : A = 1 + Matrix.of (fun _ _ => (1 : ℝ)) := by
    ext i j
    have hc := congrArg (fun M : Matrix (Fin d) (Fin d) ℝ => M i j) (cyclic_minor hV g σ)
    simpa [A, S, filledBank, hybrid, Matrix.mul_apply] using hc
  have hv (x : Fin d → ℝ) (i : Fin d) : (A *ᵥ x) i = x i + ∑ j, x j := by
    rw [he, add_mulVec, one_mulVec]
    simp [mulVec, dotProduct]
  have hi : Function.Injective A.mulVec := by
    intro x y hxy
    have h (i : Fin d) : x i + ∑ j, x j = y i + ∑ j, y j := by
      rw [← hv, ← hv, hxy]
    have hs := sum_congr (s₁ := univ) rfl (fun i _ => h i)
    simp only [sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at hs
    have ht : ∑ j, x j = ∑ j, y j := by
      apply mul_left_cancel₀ (show (1 : ℝ) + d ≠ 0 by positivity)
      linarith
    funext i
    exact add_right_cancel ((h i).trans (by rw [ht]))
  have hl : A.rank ≤ S.rank := rank_submatrix_le _ _ _
  rw [rank_of_isUnit A (mulVec_injective_iff_isUnit.mp hi), Fintype.card_fin] at hl
  exact le_antisymm (by simpa using S.rank_le_card_width) hl

end Vocabulary


/-- Partial sum over odd exponents 1 through 2n-1 of twice atanh(1/3). -/
def logTwoLower (n : ℕ) : ℚ :=
  ∑ k ∈ range n, 2 * (1 / (2 * (k : ℚ) + 1)) * (1 / 3 : ℚ) ^ (2 * k + 1)

theorem logTwoLower_bounds {n : ℕ} (hn : 0 < n) :
    0 < (logTwoLower n : ℝ) ∧ (logTwoLower n : ℝ) < Real.log 2 := by
  let term (k : ℕ) := 2 * (1 / (2 * (k : ℝ) + 1)) * (1 / 3 : ℝ) ^ (2 * k + 1)
  have hs : HasSum term (Real.log 2) := by
    simpa [term, show (2 : ℝ) + 1 = 3 by norm_num, one_add_one_eq_two]
      using Real.hasSum_log_one_add_inv (show (0 : ℝ) < 1 by norm_num)
  have hp (k : ℕ) : 0 < term k := by unfold term; positivity
  have he : (logTwoLower n : ℝ) = ∑ k ∈ range n, term k := by
    unfold logTwoLower term
    push_cast
    rfl
  rw [he]
  refine ⟨sum_pos (fun i _ => hp i) (nonempty_range_iff.mpr hn.ne'), ?_⟩
  have h := hs.summable.sum_le_tsum (range (n + 1)) (fun i _ => (hp i).le)
  rw [hs.tsum_eq, sum_range_succ] at h
  exact (lt_add_of_pos_right _ (hp n)).trans_le h

theorem bit_deficit {δ : ℝ} (h0 : 0 ≤ δ) (h1 : δ < 1) :
    -Real.log (1 - δ ^ 2) / Real.log 2 ≤ δ ^ 2 / ((1 - δ ^ 2) * Real.log 2) := by
  have hp : 0 < 1 - δ ^ 2 := by nlinarith
  have hl := Real.log_le_sub_one_of_pos (inv_pos.mpr hp)
  rw [Real.log_inv] at hl
  rw [div_mul_eq_div_div] -- division by the product of the two positive factors
  apply div_le_div_of_nonneg_right _ (Real.log_pos (by norm_num)).le
  exact hl.trans_eq (by field_simp; ring)

/-- The rational expression before upward rounding in the benchmark. -/
def bitBound (δ : ℚ) : ℚ := δ ^ 2 / ((1 - δ ^ 2) * logTwoLower 21)

theorem rational_bit_bound {δ : ℚ} (h0 : 0 ≤ δ) (h1 : δ < 1) :
    -Real.log (1 - (δ : ℝ) ^ 2) / Real.log 2 ≤ (bitBound δ : ℝ) := by
  have ha : 0 ≤ (δ : ℝ) := by exact_mod_cast h0
  have hb : (δ : ℝ) < 1 := by exact_mod_cast h1
  have hp : 0 < 1 - (δ : ℝ) ^ 2 := by nlinarith
  obtain ⟨hl, hu⟩ := logTwoLower_bounds (n := 21) (by norm_num)
  apply (bit_deficit ha hb).trans
  unfold bitBound
  push_cast
  exact div_le_div_of_nonneg_left (sq_nonneg _) (mul_pos hp hl)
    (mul_le_mul_of_nonneg_left hu.le hp.le)

section Probe

variable {n : ℕ}

/-- Squared Frobenius error on the complete table of basis probes. -/
def probeError (R : Matrix (Fin n) (Fin n) ℝ) : ℝ :=
  ∑ i, ∑ j, ((1 - R) i j) ^ 2

theorem probe_kernel (R : Matrix (Fin n) (Fin n) ℝ) (hr : probeError R < 1)
    (x : Fin n → ℝ) (hx : R *ᵥ x = 0) : x = 0 := by
  have he : (1 - R) *ᵥ x = x := by rw [sub_mulVec, one_mulVec, hx, sub_zero]
  have henergy : (∑ i, x i ^ 2) ≤ probeError R * ∑ j, x j ^ 2 := by
    unfold probeError
    rw [sum_mul]
    apply sum_le_sum
    intro i _
    have h := sum_mul_sq_le_sq_mul_sq univ ((1 - R) i) x
    change ((1 - R) *ᵥ x) i ^ 2 ≤ _ at h
    rw [he] at h
    exact h
  funext i
  by_contra hne
  have hp : 0 < ∑ j, x j ^ 2 :=
    sum_pos' (fun j _ => sq_nonneg _) ⟨i, mem_univ i, sq_pos_of_ne_zero hne⟩
  exact (not_lt.mpr henergy) (mul_lt_of_lt_one_left hp hr)

theorem probe_invertible (R : Matrix (Fin n) (Fin n) ℝ) (hr : probeError R < 1) :
    IsUnit R ∧ R.rank = n := by
  have hu : IsUnit R := by
    apply mulVec_injective_iff_isUnit.mp
    intro x y hxy
    apply sub_eq_zero.mp
    apply probe_kernel R hr
    rw [mulVec_sub, hxy, sub_self]
  exact ⟨hu, by rw [rank_of_isUnit R hu, Fintype.card_fin]⟩

/-- Convert the entrywise boundary certificate to the squared probe discrepancy. -/
theorem probe_entry_bound (R : Matrix (Fin n) (Fin n) ℝ) {B : ℝ}
    (hB : (∑ i, ∑ j, |(1 - R) i j|) ≤ B) : probeError R ≤ B ^ 2 := by
  calc
    probeError R ≤ ∑ i, (∑ j, |(1 - R) i j|) ^ 2 := by
      apply sum_le_sum
      intro i _
      simpa only [sq_abs] using
        sum_sq_le_sq_sum_of_nonneg (s := univ) (f := fun j => |(1 - R) i j|)
          (fun j _ => abs_nonneg _)
    _ ≤ (∑ i, ∑ j, |(1 - R) i j|) ^ 2 :=
      sum_sq_le_sq_sum_of_nonneg (fun _ _ => sum_nonneg fun _ _ => abs_nonneg _)
    _ ≤ _ := pow_le_pow_left₀ (by positivity) hB 2

theorem probe64 (R : Matrix (Fin 64) (Fin 64) ℝ) {B : ℝ}
    (hB : (∑ i, ∑ j, |(1 - R) i j|) ≤ B) (hδ : B / 8 < 1 / 8) :
    B < 1 ∧ IsUnit R ∧ R.rank = 64 := by
  have hp : 0 ≤ B := le_trans (by positivity) hB
  have hb : B < 1 := by linarith
  exact ⟨hb, probe_invertible R ((probe_entry_bound R hB).trans_lt (by nlinarith))⟩

/-- End-to-end 64-column certificate. A common terminal table and the two
local addition bounds suffice. No invertibility assumption on R is needed. -/
theorem sweep_rank64 (R : Matrix (Fin 64) (Fin 64) ℝ) (n : ℕ)
    (x y a b u v : Fin 64 × Fin 64 → ℕ → ℝ)
    (h0 : ∀ j, y j 0 = x j 0)
    (hf : ∀ j i, i < n → |x j i - (x j (i + 1) + a j i)| ≤ u j i)
    (hr : ∀ j i, i < n → |y j (i + 1) - (y j i - b j i)| ≤ v j i)
    (hx : ∀ j, x j n = (1 : Matrix (Fin 64) (Fin 64) ℝ) j.1 j.2)
    (hy : ∀ j, y j n = R j.1 j.2)
    (hδ : (∑ j, certificate n (a j) (b j) (u j) (v j)) / 8 < 1 / 8) :
    IsUnit R ∧ R.rank = 64 := by
  have h := boundary_certificate n x y a b u v h0 hf hr
  rw [Fintype.sum_prod_type] at h
  apply (probe64 R _ hδ).2
  simpa only [hx, hy, Matrix.sub_apply, abs_sub_comm] using h

/-- Strictness cannot be relaxed even in dimension one. -/
theorem probe_sharp :
    ∃ R : Matrix (Fin 1) (Fin 1) ℝ, probeError R = 1 ∧ R.rank = 0 := by
  exact ⟨0, by simp [probeError], rank_zero⟩

end Probe

end Chord

end
