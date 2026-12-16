/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Chord.Prelude
import Mathlib.LinearAlgebra.Matrix.Block

/-!
# Contractive Householder Gated Delta, resonance pole, soft-ball bound, and WY block-doubling

Formalizes the complete operator theory of Chord v6.2/v6.3's Gated Delta memory:
1. Exact Pythagorean norm identity and spectral contraction for `a(I - β k k^T)` on `β ∈ [0, 2]`,
   plus the signed-eigenvalue separation between `β ∈ [0, 1]` and `β ∈ (1, 2]`.
2. Exact sum-of-squares one-step matrix Frobenius energy inequality
   `‖S'‖_F^2 ≤ a^2 ‖S‖_F^2 + (β / (2 - β)) ‖v‖^2`, uniform length-independent bound,
   and exact forced-response resonance blow-up as `β → 2` (`Z* = 4000` at `a = 0.9995, β = 2`)
   contrasted against the unconditional `Z* < 3` bound under the certified cap `β ≤ 3/2`.
3. Direction-preserving soft-ball value bounding `‖softBall R v‖^2 < R^2`.
4. Exact WY chunkwise triangular equivalence (valid even at exact resets `a_t = 0`)
   and exact two-sided Block-Doubling Schur inverse for `[[A, 0], [C, B]]`.
-/

noncomputable section

namespace Chord

open Finset Matrix

section VectorAndMatrixHelpers

/-- Euclidean inner product on `Fin d → ℝ`. -/
def dot {d : ℕ} (x y : Fin d → ℝ) : ℝ := ∑ i : Fin d, x i * y i

/-- Squared Euclidean norm on `Fin d → ℝ`. -/
def normSq {d : ℕ} (x : Fin d → ℝ) : ℝ := ∑ i : Fin d, (x i) ^ 2

/-- Squared Frobenius norm of a real `m × d` matrix. -/
def frobSq {m d : ℕ} (S : Fin m → Fin d → ℝ) : ℝ :=
  ∑ i : Fin m, ∑ j : Fin d, (S i j) ^ 2

/-- Matrix-vector product `(S k)_i = ∑_j S_{ij} k_j`. -/
def matVec {m d : ℕ} (S : Fin m → Fin d → ℝ) (k : Fin d → ℝ) : Fin m → ℝ :=
  fun i => ∑ j : Fin d, S i j * k j

theorem normSq_nonneg {d : ℕ} (x : Fin d → ℝ) : 0 ≤ normSq x :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem frobSq_nonneg {m d : ℕ} (S : Fin m → Fin d → ℝ) : 0 ≤ frobSq S :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem dot_comm {d : ℕ} (x y : Fin d → ℝ) : dot x y = dot y x := by
  unfold dot
  exact Finset.sum_congr rfl fun i _ => mul_comm _ _

theorem dot_self {d : ℕ} (x : Fin d → ℝ) : dot x x = normSq x := by
  unfold dot normSq
  exact Finset.sum_congr rfl fun i _ => (sq (x i)).symm

end VectorAndMatrixHelpers

section HouseholderContraction

/-- Householder-Delta rank-1 transition applied to vector `x`: `a (x - β ⟨x, k⟩ k)`. -/
def householderMap {d : ℕ} (a β : ℝ) (k x : Fin d → ℝ) : Fin d → ℝ :=
  fun j => a * (x j - β * dot x k * k j)

/-- Exact Pythagorean norm identity for `householderMap` at unit key `‖k‖^2 = 1`:
`‖a(x - β ⟨x, k⟩ k)‖^2 = a^2 (‖x‖^2 - β (2 - β) ⟨x, k⟩^2)`. -/
theorem householder_normSq_exact {d : ℕ} {a β : ℝ} {k x : Fin d → ℝ}
    (hk : normSq k = 1) :
    normSq (householderMap a β k x) =
      a ^ 2 * (normSq x - β * (2 - β) * (dot x k) ^ 2) := by
  set c : ℝ := dot x k
  have hc : c = ∑ j : Fin d, x j * k j := rfl
  have hexp :
      normSq (householderMap a β k x) =
        a ^ 2 * (normSq x - 2 * β * c * (∑ j : Fin d, x j * k j) + (β * c) ^ 2 * normSq k) := by
    unfold normSq householderMap
    change ∑ j : Fin d, (a * (x j - β * c * k j)) ^ 2 = _
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib,
        Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [hexp, ← hc, hk]
  ring

/-- Spectral contraction on `β ∈ [0, 2]`: for unit `k`, `‖a(I - β k k^T) x‖^2 ≤ a^2 ‖x‖^2`. -/
theorem householder_contraction {d : ℕ} {a β : ℝ} {k x : Fin d → ℝ}
    (hk : normSq k = 1) (hβ0 : 0 ≤ β) (hβ2 : β ≤ 2) :
    normSq (householderMap a β k x) ≤ a ^ 2 * normSq x := by
  rw [householder_normSq_exact hk]
  have hterm : 0 ≤ β * (2 - β) * (dot x k) ^ 2 := by
    have h2 : 0 ≤ 2 - β := by linarith
    positivity
  nlinarith [sq_nonneg a]

/-- Exact eigen-action along the key `k`: `a(I - β k k^T) k = a (1 - β) k`. -/
theorem householder_on_key {d : ℕ} {a β : ℝ} {k : Fin d → ℝ} (hk : normSq k = 1) :
    householderMap a β k k = fun j => (a * (1 - β)) * k j := by
  funext j
  unfold householderMap
  rw [dot_self, hk]
  ring

/-- Eigenvalue sign separation: `β ∈ [0, 1]` yields strictly nonnegative key eigenvalue
`a(1 - β) ≥ 0`, whereas `β ∈ (1, 2]` yields strictly negative key eigenvalue `a(1 - β) < 0`
(unlocking signed state flips / Householder reflections while staying contractive). -/
theorem householder_eigenvalue_separation {a β₁ β₂ : ℝ}
    (ha : 0 < a) (h1 : β₁ ≤ 1) (h2 : 1 < β₂) :
    0 ≤ a * (1 - β₁) ∧ a * (1 - β₂) < 0 := by
  constructor
  · nlinarith
  · nlinarith

end HouseholderContraction

section MatrixEnergyAndResonance

/-- One step of the Contractive Householder Gated Delta matrix recurrence:
`S' = a S (I - β k k^T) + β v k^T`. -/
def deltaStep {m d : ℕ} (a β : ℝ) (k : Fin d → ℝ) (v : Fin m → ℝ)
    (S : Fin m → Fin d → ℝ) : Fin m → Fin d → ℝ :=
  fun i j => a * (S i j - β * matVec S k i * k j) + β * v i * k j

/-- Exact single-row Frobenius expansion: along unit `k`, row `i` satisfies
`‖row_i(S')‖^2 = a^2 ‖row_i(S)‖^2 + (a(1-β) s_i + β v_i)^2 - a^2 s_i^2`,
where `s_i = (S k)_i`. -/
theorem deltaStep_row_normSq {m d : ℕ} {a β : ℝ} {k : Fin d → ℝ} {v : Fin m → ℝ}
    {S : Fin m → Fin d → ℝ} (hk : normSq k = 1) (i : Fin m) :
    normSq (deltaStep a β k v S i) =
      a ^ 2 * normSq (S i) +
      ((a * (1 - β) * matVec S k i + β * v i) ^ 2 - (a * matVec S k i) ^ 2) := by
  set s : ℝ := matVec S k i
  have hs : s = ∑ j : Fin d, S i j * k j := rfl
  have hsum :
      normSq (deltaStep a β k v S i) =
        a ^ 2 * normSq (S i) + 2 * a * (β * v i - a * β * s) * (∑ j : Fin d, S i j * k j) +
        (β * v i - a * β * s) ^ 2 * normSq k := by
    unfold normSq deltaStep
    change ∑ j : Fin d, (a * (S i j - β * s * k j) + β * v i * k j) ^ 2 = _
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum,
        ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [hsum, ← hs, hk]
  ring

/-- Exact sum-of-squares completing-the-square identity (Astra Finding A):
for `0 ≤ β < 2`, the discrepancy between the upper bound `a^2 s^2 + (β/(2-β)) v^2`
and the actual updated key-component `(a(1-β) s + β v)^2` is the exact square
`(β / (2 - β)) * (a(2 - β) s - (1 - β) v)^2 ≥ 0`. -/
theorem delta_sos_identity {a β s v : ℝ} (hβ2 : β < 2) :
    (a ^ 2 * s ^ 2 + (β / (2 - β)) * v ^ 2) - (a * (1 - β) * s + β * v) ^ 2 =
      (β / (2 - β)) * (a * (2 - β) * s - (1 - β) * v) ^ 2 := by
  have hne : 2 - β ≠ 0 := by linarith
  field_simp [hne]
  ring

/-- Exact one-step matrix Frobenius energy inequality for Contractive Householder Delta:
for unit `k` and `0 ≤ β < 2`, `‖S'‖_F^2 ≤ a^2 ‖S‖_F^2 + (β / (2 - β)) ‖v‖^2`. -/
theorem householder_delta_energy_step {m d : ℕ} {a β : ℝ} {k : Fin d → ℝ}
    {v : Fin m → ℝ} {S : Fin m → Fin d → ℝ}
    (hk : normSq k = 1) (hβ0 : 0 ≤ β) (hβ2 : β < 2) :
    frobSq (deltaStep a β k v S) ≤ a ^ 2 * frobSq S + (β / (2 - β)) * normSq v := by
  unfold frobSq
  have hrow : ∀ i : Fin m,
      normSq (deltaStep a β k v S i) ≤
        a ^ 2 * normSq (S i) + (β / (2 - β)) * (v i) ^ 2 := by
    intro i
    rw [deltaStep_row_normSq hk i]
    have hsos := delta_sos_identity (a := a) (β := β) (s := matVec S k i) (v := v i) hβ2
    have hnonneg : 0 ≤ (β / (2 - β)) * (a * (2 - β) * matVec S k i - (1 - β) * v i) ^ 2 := by
      have h2 : 0 < 2 - β := by linarith
      positivity
    linarith
  calc ∑ i : Fin m, ∑ j : Fin d, (deltaStep a β k v S i j) ^ 2
      = ∑ i : Fin m, normSq (deltaStep a β k v S i) := rfl
    _ ≤ ∑ i : Fin m, (a ^ 2 * normSq (S i) + (β / (2 - β)) * (v i) ^ 2) :=
        Finset.sum_le_sum fun i _ => hrow i
    _ = a ^ 2 * (∑ i : Fin m, normSq (S i)) + (β / (2 - β)) * (∑ i : Fin m, (v i) ^ 2) := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    _ = a ^ 2 * (∑ i : Fin m, ∑ j : Fin d, (S i j) ^ 2) + (β / (2 - β)) * normSq v := rfl

/-- Multi-step sequential Gated Delta state starting from zero matrix `S_0 = 0`. -/
def deltaRun {m d : ℕ} (a β : ℕ → ℝ) (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) :
    ℕ → Fin m → Fin d → ℝ
  | 0 => fun _ _ => 0
  | t + 1 => deltaStep (a t) (β t) (k t) (v t) (deltaRun a β k v t)

/-- Monotonicity of the Householder energy multiplier `β ↦ β / (2 - β)` on `[0, 2)`. -/
theorem beta_multiplier_mono {β βmax : ℝ} (hle : β ≤ βmax) (hmax : βmax < 2) :
    β / (2 - β) ≤ βmax / (2 - βmax) := by
  have h1 : 0 < 2 - β := by linarith
  have h2 : 0 < 2 - βmax := by linarith
  rw [div_le_div_iff₀ h1 h2]
  nlinarith

/-- Global uniform length-independent Frobenius state bound across arbitrary sequence length `N`:
for `0 ≤ a_t ≤ a_max < 1`, `0 ≤ β_t ≤ β_max < 2`, unit keys `‖k_t‖^2 = 1`, and `‖v_t‖^2 ≤ R2`,
`‖S_N‖_F^2 ≤ (β_max / (2 - β_max)) * R2 / (1 - a_max^2)`. -/
theorem householder_delta_uniform_bound {m d : ℕ} {a β : ℕ → ℝ}
    {k : ℕ → Fin d → ℝ} {v : ℕ → Fin m → ℝ} {amax βmax R2 : ℝ}
    (ha0 : ∀ t, 0 ≤ a t) (haMax : ∀ t, a t ≤ amax) (hamax1 : amax < 1)
    (hβ0 : ∀ t, 0 ≤ β t) (hβMax : ∀ t, β t ≤ βmax) (hβmax2 : βmax < 2)
    (hk : ∀ t, normSq (k t) = 1) (hv : ∀ t, normSq (v t) ≤ R2) (hR2 : 0 ≤ R2) :
    ∀ t : ℕ, frobSq (deltaRun a β k v t) ≤
      (βmax / (2 - βmax)) * R2 / (1 - amax ^ 2) := by
  have hβmax0 : 0 ≤ βmax := le_trans (hβ0 0) (hβMax 0)
  have hamax0 : 0 ≤ amax := le_trans (ha0 0) (haMax 0)
  have hden : 0 < 1 - amax ^ 2 := by nlinarith
  have h2m : 0 < 2 - βmax := by linarith
  set B : ℝ := (βmax / (2 - βmax)) * R2 / (1 - amax ^ 2)
  have hB0 : 0 ≤ B := by positivity
  intro t
  induction t with
  | zero =>
    change frobSq (fun _ _ => 0) ≤ B
    have hzero : frobSq (fun (_ : Fin m) (_ : Fin d) => (0 : ℝ)) = 0 := by
      unfold frobSq
      simp
    rw [hzero]
    exact hB0
  | succ t ih =>
    change frobSq (deltaStep (a t) (β t) (k t) (v t) (deltaRun a β k v t)) ≤ B
    have hstep := householder_delta_energy_step (a := a t) (β := β t) (k := k t)
      (v := v t) (S := deltaRun a β k v t) (hk t) (hβ0 t) (lt_of_le_of_lt (hβMax t) hβmax2)
    have hsq : (a t) ^ 2 ≤ amax ^ 2 := by nlinarith [ha0 t, haMax t]
    have hmult : β t / (2 - β t) ≤ βmax / (2 - βmax) :=
      beta_multiplier_mono (hβMax t) hβmax2
    have h1 : (a t) ^ 2 * frobSq (deltaRun a β k v t) ≤ amax ^ 2 * B :=
      mul_le_mul hsq ih (frobSq_nonneg _) (sq_nonneg amax)
    have h2 : (β t / (2 - β t)) * normSq (v t) ≤ (βmax / (2 - βmax)) * R2 :=
      mul_le_mul hmult (hv t) (normSq_nonneg _) (by positivity)
    have hfixed : amax ^ 2 * B + (βmax / (2 - βmax)) * R2 = B := by
      dsimp only [B]
      field_simp [hden.ne']
      ring
    linarith

/-- Certified safe Householder cap (`β_max = 3/2`, Astra Finding A):
the energy multiplier is bounded by `3` while retaining negative eigenvalues down to `-1/2`. -/
theorem safe_beta_cap_multiplier :
    ((3 : ℝ) / 2) / (2 - (3 : ℝ) / 2) = 3 ∧ 1 - (3 : ℝ) / 2 = -(1 : ℝ) / 2 := by
  norm_num

/-- Exact alternating steady-state amplitude `Z* = β / (1 - a(β - 1))` for the scalar
repeated-key alternating-value recurrence `z_{t+1} = a(1 - β) z_t + β (-1)^t`. -/
def resonanceAmp (a β : ℝ) : ℝ := β / (1 - a * (β - 1))

/-- `±Z*` is an exact period-2 alternating orbit of `z ↦ a(1 - β) z ± β`. -/
theorem resonance_orbit_exact {a β : ℝ} (hden : 1 - a * (β - 1) ≠ 0) :
    let Z := resonanceAmp a β
    a * (1 - β) * Z - β = -Z ∧ a * (1 - β) * (-Z) + β = Z := by
  dsimp only [resonanceAmp]
  constructor <;> (field_simp [hden]; ring)

/-- Concrete Astra resonance witnesses at `a = 0.9995`:
`β = 2` hits `Z* = 4000`, `β = 1.999` exceeds `1300`, whereas at the certified cap
`β ≤ 3/2` EVERY `a ∈ [0, 1)` satisfies `Z* < 3` unconditionally! -/
theorem resonance_witnesses_and_safe_cap :
    resonanceAmp (9995 / 10000) 2 = 4000 ∧
    1300 < resonanceAmp (9995 / 10000) (1999 / 1000) ∧
    ∀ {a β : ℝ}, 0 ≤ a → a < 1 → 0 ≤ β → β ≤ 3 / 2 → resonanceAmp a β < 3 := by
  refine ⟨?_, ?_, ?_⟩
  · unfold resonanceAmp; norm_num
  · unfold resonanceAmp; norm_num
  · intro a β ha0 ha1 hβ0 hβcap
    unfold resonanceAmp
    have hden : 1 / 2 < 1 - a * (β - 1) := by nlinarith
    have hpos : 0 < 1 - a * (β - 1) := by linarith
    rw [div_lt_iff₀ hpos]
    nlinarith

/-- Unbounded resonance pole: as `a → 1` and `β → 2`, `resonanceAmp a β` exceeds any `M`. -/
theorem resonance_unbounded (M : ℝ) :
    ∃ a β : ℝ, 0 < a ∧ a < 1 ∧ 1 < β ∧ β < 2 ∧ M < resonanceAmp a β := by
  set K : ℝ := max M 1 + 1
  have hK : 2 ≤ K := by
    have : (1 : ℝ) ≤ max M 1 := le_max_right M 1
    linarith
  have hKpos : 0 < K := by linarith
  refine ⟨1 - 1 / (4 * K), 2 - 1 / (4 * K), ?_, ?_, ?_, ?_, ?_⟩
  · have : 1 / (4 * K) < 1 := (div_lt_one (by positivity)).mpr (by linarith)
    linarith
  · have : 0 < 1 / (4 * K) := by positivity
    linarith
  · have : 1 / (4 * K) < 1 := (div_lt_one (by positivity)).mpr (by linarith)
    linarith
  · have : 0 < 1 / (4 * K) := by positivity
    linarith
  · unfold resonanceAmp
    have h4K : 0 < 4 * K := by positivity
    have hden_eq : 1 - (1 - 1 / (4 * K)) * (2 - 1 / (4 * K) - 1) =
        (8 * K - 1) / (16 * K ^ 2) := by
      field_simp [h4K.ne']
      ring
    have hden_pos : 0 < 1 - (1 - 1 / (4 * K)) * (2 - 1 / (4 * K) - 1) := by
      rw [hden_eq]
      have hnum : 0 < 8 * K - 1 := by linarith
      positivity
    rw [lt_div_iff₀ hden_pos, hden_eq]
    have hM : M < K := lt_of_le_of_lt (le_max_left M 1) (lt_add_one _)
    have hdiv : (8 * K - 1) / (16 * K ^ 2) < 1 / (2 * K) := by
      rw [div_lt_div_iff₀ (by positivity) (by positivity)]
      nlinarith
    have hfrac : 0 ≤ (8 * K - 1) / (16 * K ^ 2) :=
      div_nonneg (by linarith) (by positivity)
    have hprod : M * ((8 * K - 1) / (16 * K ^ 2)) < K * (1 / (2 * K)) := by
      rcases lt_or_ge 0 M with hM0 | hM0
      · exact mul_lt_mul'' hM hdiv hM0.le hfrac
      · have h1 : M * ((8 * K - 1) / (16 * K ^ 2)) ≤ 0 :=
          mul_nonpos_of_nonpos_of_nonneg hM0 hfrac
        have h2 : 0 < K * (1 / (2 * K)) := by positivity
        linarith
    have hhalf : K * (1 / (2 * K)) = 1 / 2 := by
      field_simp [hKpos.ne']
    have hnum_gt : 1 / 2 < 2 - 1 / (4 * K) := by
      have : 1 / (4 * K) < 1 := (div_lt_one (by positivity)).mpr (by linarith)
      linarith
    linarith

end MatrixEnergyAndResonance

section SoftBall

/-- Direction-preserving soft-ball value bound: `softBall R v = v / √(1 + ‖v‖^2 / R^2)`. -/
def softBall {d : ℕ} (R : ℝ) (v : Fin d → ℝ) : Fin d → ℝ :=
  fun j => v j / √(1 + normSq v / R ^ 2)

/-- `softBall R v` preserves exact vector direction with strictly positive scalar factor. -/
theorem softBall_direction_preserving {d : ℕ} {R : ℝ} (v : Fin d → ℝ) :
    ∃ c : ℝ, 0 < c ∧ softBall R v = fun j => c * v j := by
  have hden : 0 < 1 + normSq v / R ^ 2 := by
    have : 0 ≤ normSq v / R ^ 2 := div_nonneg (normSq_nonneg v) (sq_nonneg R)
    linarith
  refine ⟨(√(1 + normSq v / R ^ 2))⁻¹, inv_pos.mpr (Real.sqrt_pos.mpr hden), ?_⟩
  funext j
  unfold softBall
  ring

/-- `softBall R v` satisfies the strict uniform bound `‖softBall R v‖^2 < R^2` for ALL `v`. -/
theorem softBall_normSq_lt {d : ℕ} {R : ℝ} (hR : 0 < R) (v : Fin d → ℝ) :
    normSq (softBall R v) < R ^ 2 := by
  have hR2 : 0 < R ^ 2 := sq_pos_of_pos hR
  have hden : 0 < 1 + normSq v / R ^ 2 := by
    have : 0 ≤ normSq v / R ^ 2 := div_nonneg (normSq_nonneg v) hR2.le
    linarith
  have hsq : normSq (softBall R v) = normSq v / (1 + normSq v / R ^ 2) := by
    set q : ℝ := √(1 + normSq v / R ^ 2)
    have hsimp : normSq (softBall R v) = normSq v / q ^ 2 := by
      unfold normSq softBall
      change ∑ j : Fin d, (v j / q) ^ 2 = (∑ j : Fin d, (v j) ^ 2) / q ^ 2
      rw [div_eq_mul_inv, Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro j _
      rw [div_pow, div_eq_mul_inv]
    rw [hsimp, Real.sq_sqrt hden.le]
  rw [hsq, div_lt_iff₀ hden]
  have hmul : R ^ 2 * (1 + normSq v / R ^ 2) = R ^ 2 + normSq v := by
    field_simp [hR2.ne']
  linarith

end SoftBall

section ChunkwiseWYAndBlockDoubling

/-- Cumulative product `decayProd a j i = ∏_{r ∈ Ioc j i} a r` (equals `1` when `i ≤ j`).
Uses explicit products with zero division, remaining exact even at `a_r = 0` resets! -/
def decayProd (a : ℕ → ℝ) (j i : ℕ) : ℝ :=
  ∏ r ∈ Finset.Ioc j i, a r

theorem decayProd_self (a : ℕ → ℝ) (i : ℕ) : decayProd a i i = 1 := by
  simp [decayProd]

theorem decayProd_succ {a : ℕ → ℝ} {j i : ℕ} (hji : j ≤ i) :
    decayProd a j (i + 1) = a (i + 1) * decayProd a j i := by
  unfold decayProd
  have hIoc : Finset.Ioc j (i + 1) = insert (i + 1) (Finset.Ioc j i) := by
    ext x
    simp only [Finset.mem_Ioc, Finset.mem_insert]
    omega
  rw [hIoc, Finset.prod_insert]
  simp

/-- Exact closed-form unrolling of `deltaStep` over a chunk of length `t`:
defining innovations `e_r = β_r (v_r - a_r S_r k_r)`, every sequential state `S_t`
equals the prefix-decayed initial state plus the decayed sum of rank-1 innovations
`e_r k_r^T`, with ZERO division by `a_r` (valid even when any `a_r = 0`!). -/
def deltaFrom {m d : ℕ} (S0 : Fin m → Fin d → ℝ)
    (a β : ℕ → ℝ) (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) :
    ℕ → Fin m → Fin d → ℝ
  | 0 => S0
  | t + 1 => deltaStep (a t) (β t) (k t) (v t) (deltaFrom S0 a β k v t)

/-- Sequential innovation vector `e_r = β_r (v_r - a_r S_r k_r)`. -/
def deltaInnov {m d : ℕ} (S0 : Fin m → Fin d → ℝ)
    (a β : ℕ → ℝ) (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) (r : ℕ) : Fin m → ℝ :=
  fun i => β r * (v r i - a r * matVec (deltaFrom S0 a β k v r) (k r) i)

/-- Exact chunkwise state unrolling (valid for ALL `a_r` including exact zeros `a_r = 0`
and ALL `β_r ∈ [0, 2]`):
`S_t = (∏_{r < t} a_r) S_0 + ∑_{r < t} (∏_{j ∈ (r, t)} a_j) e_r k_r^T`. -/
theorem chunkwise_state_unroll {m d : ℕ} (S0 : Fin m → Fin d → ℝ)
    (a β : ℕ → ℝ) (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) :
    ∀ t : ℕ, ∀ i j,
      deltaFrom S0 a β k v t i j =
        (∏ r ∈ Finset.range t, a r) * S0 i j +
        ∑ r ∈ Finset.range t, (∏ p ∈ Finset.Ioo r t, a p) * deltaInnov S0 a β k v r i * k r j := by
  intro t
  induction t with
  | zero =>
    intro i j
    simp [deltaFrom]
  | succ t ih =>
    intro i j
    have hstep : deltaFrom S0 a β k v (t + 1) i j =
        a t * deltaFrom S0 a β k v t i j + deltaInnov S0 a β k v t i * k t j := by
      change deltaStep (a t) (β t) (k t) (v t) (deltaFrom S0 a β k v t) i j = _
      unfold deltaStep deltaInnov
      ring
    rw [hstep, ih i j, Finset.prod_range_succ, Finset.sum_range_succ, mul_add,
        Finset.mul_sum]
    have hIoo_self : Finset.Ioo t (t + 1) = ∅ := by
      ext x; simp only [Finset.mem_Ioo, Finset.notMem_empty, iff_false]; omega
    rw [hIoo_self, Finset.prod_empty, one_mul]
    have hsum_eq :
        ∑ r ∈ Finset.range t,
          a t * ((∏ p ∈ Finset.Ioo r t, a p) * deltaInnov S0 a β k v r i * k r j) =
        ∑ r ∈ Finset.range t,
          (∏ p ∈ Finset.Ioo r (t + 1), a p) * deltaInnov S0 a β k v r i * k r j := by
      apply Finset.sum_congr rfl
      intro r hr
      have hrt : r < t := Finset.mem_range.mp hr
      have hIoo_succ : Finset.Ioo r (t + 1) = insert t (Finset.Ioo r t) := by
        ext x; simp only [Finset.mem_Ioo, Finset.mem_insert]; omega
      rw [hIoo_succ, Finset.prod_insert (by simp)]
      ring
    rw [hsum_eq]
    ring

/-- Exact WY unit lower-triangular linear system satisfied by the chunk innovations `e_t`:
`e_t + ∑_{r < t} β_t (∏_{p ∈ (r, t]} a_p) ⟨k_t, k_r⟩ e_r = β_t (v_t - (∏_{r ≤ t} a_r) S_0 k_t)`.
This proves the WY batched triangular solve `(I + L) E = rhs` in `chunkwise_gated_delta`
is **algebraically identical** to sequential Gated Delta, with zero division even when `a_r = 0`! -/
theorem wy_triangular_system_exact {m d : ℕ} (S0 : Fin m → Fin d → ℝ)
    (a β : ℕ → ℝ) (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) (t : ℕ) (i : Fin m) :
    deltaInnov S0 a β k v t i +
      ∑ r ∈ Finset.range t,
        β t * (∏ p ∈ Finset.Ioc r t, a p) * dot (k t) (k r) * deltaInnov S0 a β k v r i =
      β t * (v t i - (∏ r ∈ Finset.range (t + 1), a r) * matVec S0 (k t) i) := by
  have hmv : matVec (deltaFrom S0 a β k v t) (k t) i =
      (∏ r ∈ Finset.range t, a r) * matVec S0 (k t) i +
      ∑ r ∈ Finset.range t,
        (∏ p ∈ Finset.Ioo r t, a p) * deltaInnov S0 a β k v r i * dot (k t) (k r) := by
    unfold matVec dot
    simp_rw [chunkwise_state_unroll S0 a β k v t i]
    simp_rw [add_mul, Finset.sum_add_distrib, Finset.sum_mul]
    congr 1
    · rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j _
      ring
    · rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro r _
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j _
      ring
  have hsum :
      ∑ r ∈ Finset.range t,
        β t * (∏ p ∈ Finset.Ioc r t, a p) * dot (k t) (k r) * deltaInnov S0 a β k v r i =
      β t * a t * ∑ r ∈ Finset.range t,
        (∏ p ∈ Finset.Ioo r t, a p) * deltaInnov S0 a β k v r i * dot (k t) (k r) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro r hr
    have hrt : r < t := Finset.mem_range.mp hr
    have hIoc : Finset.Ioc r t = insert t (Finset.Ioo r t) := by
      ext x; simp only [Finset.mem_Ioc, Finset.mem_Ioo, Finset.mem_insert]; omega
    rw [hIoc, Finset.prod_insert (by simp)]
    ring
  rw [hsum]
  change β t * (v t i - a t * matVec (deltaFrom S0 a β k v t) (k t) i) + _ = _
  rw [hmv, Finset.prod_range_succ]
  ring

/-- Exact Block-Doubling Schur-Complement Inverse (used in `invert_unit_lower_doubling`):
for any block lower-triangular matrix `M = [[A, 0], [C, B]]` with two-sided inverses
`Ainv` of `A` and `Binv` of `B`, `Minv = [[Ainv, 0], [-Binv * C * Ainv, Binv]]`
is the **exact** left and right inverse of `M`! -/
theorem block_doubling_schur_inverse {p q : Type*} [Fintype p] [Fintype q]
    [DecidableEq p] [DecidableEq q]
    (A Ainv : Matrix p p ℝ) (B Binv : Matrix q q ℝ) (C : Matrix q p ℝ)
    (hAL : Ainv * A = 1) (hAR : A * Ainv = 1)
    (hBL : Binv * B = 1) (hBR : B * Binv = 1) :
    let M : Matrix (p ⊕ q) (p ⊕ q) ℝ := Matrix.fromBlocks A 0 C B
    let Minv : Matrix (p ⊕ q) (p ⊕ q) ℝ := Matrix.fromBlocks Ainv 0 (-(Binv * C * Ainv)) Binv
    Minv * M = 1 ∧ M * Minv = 1 := by
  dsimp only
  constructor
  · rw [Matrix.fromBlocks_multiply, ← Matrix.fromBlocks_one]
    congr 1
    · simp [hAL]
    · simp
    · simp only [Matrix.neg_mul, Matrix.mul_assoc, hAL, Matrix.mul_one, neg_add_cancel]
    · simp [hBL]
  · rw [Matrix.fromBlocks_multiply, ← Matrix.fromBlocks_one]
    congr 1
    · simp [hAR]
    · simp
    · simp only [Matrix.mul_neg]
      rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, hBR, Matrix.one_mul, add_neg_cancel]
    · simp [hBR]

end ChunkwiseWYAndBlockDoubling

end Chord
