/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Chord.Prelude
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic

/-!
# O(d^(3/2)) Clos-Monarch and Hadamard-Clos projections

Formalizes the three-factor Clos-Monarch map `B_3 P^T B_2 P B_1` and the
two-factor Hadamard-Clos map `H_a P^T B_2 P B_1` for factored width `d = a * b`:
1. Exact parameter counts, AM-GM lower bounds, and dense crossover thresholds.
2. The `T7` strided slice-rank separation: every two-factor Monarch slice has
   vanishing `2×2` minors (rank `≤ 1`) and squared Frobenius distance `≥ 1`
   from `I_2`, whereas both 3-factor Clos-Monarch and 2-factor Hadamard-Clos
   recover arbitrary `a × a` target slices with `0` residual.
3. Symmetric `g^(1/k)` leg initialization balance and exact `k`-factor
   decoupled weight-decay matching (including Bernoulli's inequality for the
   first-order `λ / k` approximation).
-/

noncomputable section

namespace Chord

open Finset

section ParameterBounds

/-- Parameter count of a square `d = a * b` 3-factor Clos-Monarch map
`B_3 P^T B_2 P B_1`: `b` blocks of `a×a`, `a` blocks of `b×b`, `b` blocks of `a×a`. -/
def clos3Params (a b : ℝ) : ℝ := b * a ^ 2 + a * b ^ 2 + b * a ^ 2

/-- Parameter count of a square `d = a * b` 2-factor Hadamard-Clos map
`H_a P^T B_2 P B_1` (fixed orthogonal `H_a` has `0` learnable parameters). -/
def hmon2Params (a b : ℝ) : ℝ := b * a ^ 2 + a * b ^ 2

/-- Exact factored form `d * (2*a + b)` for 3-factor Clos-Monarch. -/
theorem clos3Params_eq (a b : ℝ) : clos3Params a b = (a * b) * (2 * a + b) := by
  unfold clos3Params
  ring

/-- Exact factored form `d * (a + b)` for 2-factor Hadamard-Clos. -/
theorem hmon2Params_eq (a b : ℝ) : hmon2Params a b = (a * b) * (a + b) := by
  unfold hmon2Params
  ring

/-- Exact square-factor count `3 * k^3` for `a = b = k` (`d = k^2`). -/
theorem clos3Params_square (k : ℝ) : clos3Params k k = 3 * k ^ 3 := by
  unfold clos3Params
  ring

/-- Exact square-factor count `2 * k^3` for `a = b = k` (`d = k^2`). -/
theorem hmon2Params_square (k : ℝ) : hmon2Params k k = 2 * k ^ 3 := by
  unfold hmon2Params
  ring

/-- AM-GM lower bound for 2-factor Hadamard-Clos: `hmon2Params a b ≥ 2 * (a*b)^(3/2)`
expressed via `Real.sqrt` without needing fractional exponents. -/
theorem hmon2_amgm {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    2 * (a * b) * √(a * b) ≤ hmon2Params a b := by
  rw [hmon2Params_eq]
  have hsq : 0 ≤ (√a - √b) ^ 2 := sq_nonneg _
  have hsum : 2 * √(a * b) ≤ a + b := by
    rw [Real.sqrt_mul ha.le]
    nlinarith [Real.sq_sqrt ha.le, Real.sq_sqrt hb.le]
  nlinarith [mul_pos ha hb]

/-- Equality in `hmon2_amgm` holds iff `a = b`. -/
theorem hmon2_amgm_eq_iff {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    hmon2Params a b = 2 * (a * b) * √(a * b) ↔ a = b := by
  rw [hmon2Params_eq]
  have hab : 0 < a * b := mul_pos ha hb
  constructor
  · intro h
    have hsum : a + b = 2 * √(a * b) := by nlinarith
    rw [Real.sqrt_mul ha.le] at hsum
    have hdiff : (√a - √b) ^ 2 = 0 := by
      nlinarith [Real.sq_sqrt ha.le, Real.sq_sqrt hb.le]
    have hsq : √a = √b := sub_eq_zero.mp (sq_eq_zero_iff.mp hdiff)
    have hsq2 := congrArg (fun x => x ^ 2) hsq
    simpa [Real.sq_sqrt ha.le, Real.sq_sqrt hb.le] using hsq2
  · intro h
    subst h
    rw [Real.sqrt_mul_self ha.le]
    ring

/-- AM-GM lower bound for 3-factor Clos-Monarch: `2 * √2 * (a*b) * √(a*b) ≤ clos3Params a b`. -/
theorem clos3_amgm {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    2 * √2 * (a * b) * √(a * b) ≤ clos3Params a b := by
  rw [clos3Params_eq]
  have h2a : 0 ≤ 2 * a := by linarith
  have hsq : 0 ≤ (√(2 * a) - √b) ^ 2 := sq_nonneg _
  have hmul : √(2 * a) * √b = √2 * √(a * b) := by
    rw [← Real.sqrt_mul h2a, mul_assoc, Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2)]
  have hsum : 2 * √2 * √(a * b) ≤ 2 * a + b := by
    nlinarith [Real.sq_sqrt h2a, Real.sq_sqrt hb.le, hmul]
  nlinarith [mul_pos ha hb]

/-- 3-factor Clos-Monarch uses strictly fewer parameters than dense `d^2` iff `2*a + b < a*b`. -/
theorem clos3_beats_dense_iff {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    clos3Params a b < (a * b) ^ 2 ↔ 2 * a + b < a * b := by
  rw [clos3Params_eq]
  have hab : 0 < a * b := mul_pos ha hb
  constructor <;> intro h <;> nlinarith

/-- For square factors `a = b = k > 0`, 3-factor Clos-Monarch beats dense iff `3 < k` (`d > 9`). -/
theorem clos3_square_threshold {k : ℝ} (hk : 0 < k) :
    clos3Params k k < (k ^ 2) ^ 2 ↔ 3 < k := by
  rw [clos3Params_square]
  have hk3 : 0 < k ^ 3 := pow_pos hk 3
  constructor <;> intro h <;> nlinarith

/-- Concrete verified `Q/K/V/O` compression ratios at `d = 128`, `256`, and `4096`. -/
theorem clos3_compression_witnesses :
    (128 : ℝ) ^ 2 / clos3Params 8 16 = 4 ∧
    (256 : ℝ) ^ 2 / clos3Params 16 16 = 16 / 3 ∧
    (4096 : ℝ) ^ 2 / clos3Params 64 64 = 64 / 3 := by
  unfold clos3Params
  norm_num

end ParameterBounds

section SliceRankT7

/-- Strided `T7` slice of a 2-factor Monarch matrix `P^T B_2 P B_1` at fixed
input block `r₀` and fixed within-output coordinate `c₀`:
`M_{(r, c₀), (r₀, c')} = B_2(c₀, r, r₀) * B_1(r₀, c₀, c')`. -/
def mon2Slice {a b : ℕ} (B1 : Fin b → Fin a → Fin a → ℝ)
    (B2 : Fin a → Fin b → Fin b → ℝ) (r₀ : Fin b) (c₀ : Fin a) :
    Fin b → Fin a → ℝ :=
  fun r c' => B2 c₀ r r₀ * B1 r₀ c₀ c'

/-- Every `2×2` minor of any 2-factor Monarch `T7` slice vanishes identically (rank `≤ 1`). -/
theorem mon2Slice_det2_zero {a b : ℕ} (B1 : Fin b → Fin a → Fin a → ℝ)
    (B2 : Fin a → Fin b → Fin b → ℝ) (r₀ : Fin b) (c₀ : Fin a)
    (r₁ r₂ : Fin b) (c₁ c₂ : Fin a) :
    mon2Slice B1 B2 r₀ c₀ r₁ c₁ * mon2Slice B1 B2 r₀ c₀ r₂ c₂ -
    mon2Slice B1 B2 r₀ c₀ r₁ c₂ * mon2Slice B1 B2 r₀ c₀ r₂ c₁ = 0 := by
  unfold mon2Slice
  ring

/-- Universal rank-1 `I_2` lower bound: NO rank-1 outer product `u_i v_j` can get
within squared Frobenius distance `< 1` of the `2×2` identity matrix `I_2`. -/
theorem rank1_id2_frobenius_lower_bound (u₀ u₁ v₀ v₁ : ℝ) :
    1 ≤ (u₀ * v₀ - 1) ^ 2 + (u₀ * v₁) ^ 2 + (u₁ * v₀) ^ 2 + (u₁ * v₁ - 1) ^ 2 := by
  have h1 : 0 ≤ (u₀ * v₀ + u₁ * v₁ - 1) ^ 2 := sq_nonneg _
  have h2 : 0 ≤ (u₀ * v₁ - u₁ * v₀) ^ 2 := sq_nonneg _
  nlinarith

/-- Any 2-factor Monarch `T7` slice has squared Frobenius error `≥ 1` against `I_2`
on any two distinct rows and columns. -/
theorem mon2_T7_obstruction {a b : ℕ} (B1 : Fin b → Fin a → Fin a → ℝ)
    (B2 : Fin a → Fin b → Fin b → ℝ) (r₀ : Fin b) (c₀ : Fin a)
    (r₁ r₂ : Fin b) (c₁ c₂ : Fin a) :
    1 ≤ (mon2Slice B1 B2 r₀ c₀ r₁ c₁ - 1) ^ 2 +
        (mon2Slice B1 B2 r₀ c₀ r₁ c₂) ^ 2 +
        (mon2Slice B1 B2 r₀ c₀ r₂ c₁) ^ 2 +
        (mon2Slice B1 B2 r₀ c₀ r₂ c₂ - 1) ^ 2 := by
  unfold mon2Slice
  exact rank1_id2_frobenius_lower_bound (B2 c₀ r₁ r₀) (B2 c₀ r₂ r₀) (B1 r₀ c₀ c₁) (B1 r₀ c₀ c₂)

/-- Strided `T7` slice of a 3-factor Clos-Monarch matrix `B_3 P^T B_2 P B_1` at fixed
input block `r₀` and output coordinate `c₀`: sums over all `a` middle switches `s`. -/
def clos3Slice {a b : ℕ} (B1 : Fin b → Fin a → Fin a → ℝ)
    (B2 : Fin a → Fin b → Fin b → ℝ) (B3 : Fin b → Fin a → Fin a → ℝ)
    (r₀ : Fin b) (c₀ : Fin a) : Fin b → Fin a → ℝ :=
  fun r c' => ∑ s : Fin a, B3 r c₀ s * B2 s r r₀ * B1 r₀ s c'

/-- Strided `T7` slice of a 2-factor Hadamard-Clos matrix `(I_b ⊗ H) P^T B_2 P B_1`
with any fixed outer matrix `H : Fin a → Fin a → ℝ`. -/
def hmon2Slice {a b : ℕ} (H : Fin a → Fin a → ℝ)
    (B1 : Fin b → Fin a → Fin a → ℝ) (B2 : Fin a → Fin b → Fin b → ℝ)
    (r₀ : Fin b) (c₀ : Fin a) : Fin b → Fin a → ℝ :=
  fun r c' => ∑ s : Fin a, H c₀ s * B2 s r r₀ * B1 r₀ s c'

/-- 3-factor Clos-Monarch recovers ANY arbitrary square `a × a` target slice `T`
(in particular `I_a`, giving full rank `a` and `0` residual) when `b = a`. -/
theorem clos3_T7_exact_recovery {a : ℕ} (r₀ c₀ : Fin a) (T : Fin a → Fin a → ℝ) :
    ∃ (B1 : Fin a → Fin a → Fin a → ℝ) (B2 : Fin a → Fin a → Fin a → ℝ)
      (B3 : Fin a → Fin a → Fin a → ℝ),
      clos3Slice B1 B2 B3 r₀ c₀ = T := by
  refine ⟨fun _ s c' => T s c',
          fun s r _ => if r = s then 1 else 0,
          fun r _ s => if r = s then 1 else 0, ?_⟩
  funext r c'
  unfold clos3Slice
  rw [Finset.sum_eq_single r]
  · simp
  · intro s _ hsr
    have hne : r ≠ s := hsr.symm
    simp [hne]
  · intro h
    exact absurd (Finset.mem_univ r) h

/-- 2-factor Hadamard-Clos (`H_a P^T B_2 P B_1`, ONLY 2 learnable legs!) recovers ANY
arbitrary `a × a` target slice `T` with `0` residual for ANY fixed `H` whose row `c₀`
has nonzero entries (e.g., Walsh-Hadamard `|H(c₀, s)| = 1/√a ≠ 0`). -/
theorem hmon2_T7_exact_recovery {a : ℕ} (H : Fin a → Fin a → ℝ) (r₀ c₀ : Fin a)
    (hH : ∀ s : Fin a, H c₀ s ≠ 0) (T : Fin a → Fin a → ℝ) :
    ∃ (B1 : Fin a → Fin a → Fin a → ℝ) (B2 : Fin a → Fin a → Fin a → ℝ),
      hmon2Slice H B1 B2 r₀ c₀ = T := by
  refine ⟨fun _ s c' => T s c',
          fun s r _ => if r = s then (H c₀ s)⁻¹ else 0, ?_⟩
  funext r c'
  unfold hmon2Slice
  rw [Finset.sum_eq_single r]
  · simp [mul_inv_cancel₀ (hH r)]
  · intro s _ hsr
    have hne : r ≠ s := hsr.symm
    simp [hne]
  · intro h
    exact absurd (Finset.mem_univ r) h

end SliceRankT7

section BalancedInitAndDecay

/-- Symmetric `g^(1/k)` leg scaling reproduces the exact target output gain `g`. -/
theorem balanced_leg_product {g : ℝ} {k : ℕ} (hg : 0 < g) (hk : 0 < k) :
    (g ^ ((1 : ℝ) / k)) ^ k = g := by
  rw [← Real.rpow_natCast (g ^ ((1 : ℝ) / k)) k, ← Real.rpow_mul hg.le]
  have hkne : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hk)
  simp [hkne]

/-- Sensitivity of a 3-factor product to leg `i` is the product of the other two leg scales.
Under balanced `g^(1/3)` init all three legs have identical sensitivity `g^(2/3)`;
under unbalanced `(1, 1, g)` init leg 3 is `1/g` times more sensitive than legs 1 and 2. -/
theorem unbalanced_vs_balanced_sensitivity {g : ℝ} (hg : 0 < g) :
    let s := g ^ ((1 : ℝ) / 3)
    (s * s = g ^ ((2 : ℝ) / 3)) ∧
    ((1 : ℝ) * 1 / (g * 1) = g⁻¹) := by
  dsimp only
  constructor
  · rw [← Real.rpow_add hg]
    norm_num
  · ring

/-- Exact `k`-factor decoupled weight-decay matching (Astra Finding C):
setting `wd_leg = (1 - (1 - η * wd)^(1/k)) / (η * m)` makes the `k`-factor product
shrink by **literally** `1 - η * wd` per step. -/
theorem exact_k_factor_weight_decay {η wd m : ℝ} {k : ℕ}
    (hη : 0 < η) (hm : 0 < m) (hk : 0 < k) (hstep : η * wd < 1) :
    let wd_leg := (1 - (1 - η * wd) ^ ((1 : ℝ) / k)) / (η * m)
    (1 - (η * m) * wd_leg) ^ k = 1 - η * wd := by
  dsimp only
  have hηm : η * m ≠ 0 := (mul_pos hη hm).ne'
  have h1 : 1 - (η * m) * ((1 - (1 - η * wd) ^ ((1 : ℝ) / k)) / (η * m)) =
      (1 - η * wd) ^ ((1 : ℝ) / k) := by
    field_simp [hηm]
    ring
  rw [h1]
  exact balanced_leg_product (by linarith) hk

/-- First-order `wd_leg = wd / (k * m)` weight decay under-decays slightly relative to `1 - η*wd`
by Bernoulli's inequality: `(1 - η*wd / k)^k ≥ 1 - η*wd` (for `0 ≤ η*wd ≤ k`). -/
theorem first_order_k_factor_decay_bernoulli {η wd : ℝ} {k : ℕ}
    (hk : 0 < k) (hbound : η * wd ≤ k) :
    1 - η * wd ≤ (1 - η * wd / k) ^ k := by
  have hkpos : (0 : ℝ) < k := Nat.cast_pos.mpr hk
  have hge : (-2 : ℝ) ≤ -(η * wd / k) := by
    have : η * wd / k ≤ 1 := (div_le_one hkpos).mpr hbound
    linarith
  have hbern := one_add_mul_le_pow hge k
  have heq : 1 + (k : ℝ) * (-(η * wd / k)) = 1 - η * wd := by
    field_simp [hkpos.ne']
    ring
  have hsub : 1 + (-(η * wd / k)) = 1 - η * wd / k := by ring
  rw [hsub, heq] at hbern
  exact hbern

/-- Uncorrected dense weight decay on all `k` legs amplifies shrinkage:
for `0 < η*wd < 1` and `2 ≤ k`, `(1 - η*wd)^k < 1 - η*wd`. -/
theorem uncorrected_k_factor_overdecay {η wd : ℝ} {k : ℕ}
    (hpos : 0 < η * wd) (hlt : η * wd < 1) (hk : 2 ≤ k) :
    (1 - η * wd) ^ k < 1 - η * wd := by
  have h0 : 0 < 1 - η * wd := by linarith
  have h1 : 1 - η * wd < 1 := by linarith
  have hk1 : 1 < k := by omega
  simpa using pow_lt_self_of_lt_one₀ h0 h1 hk1

end BalancedInitAndDecay

end Chord
