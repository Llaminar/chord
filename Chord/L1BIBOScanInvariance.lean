/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Chord.Prelude
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecificLimits.Basic

/-!
# Length bounds and transient behavior of the causal scan

Time is the number of consumed tokens. Thus scan at N+1 is the state
usually indexed by N. The empty prefix starts at zero.
-/

noncomputable section

namespace Chord

open Finset Filter Topology

/-- One scalar lane, with zero state before the first token. -/
def scan (ρ a : ℝ) (v : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => ρ * scan ρ a v n + a * v n

/-- Absolute row sum at the final token. -/
def response (ρ a : ℝ) (n : ℕ) : ℝ := ∑ j ∈ range n, |a * ρ ^ j|

/-- Gain parameterized by absolute impulse mass. -/
def gainL1 (g w ρ : ℝ) : ℝ := g * (1 - ρ) * Real.tanh w

/-- Gain parameterized by squared impulse energy. -/
def gainL2 (w ρ : ℝ) : ℝ := √(1 - ρ ^ 2) * Real.tanh w

/-- The three training shifts are special cases of an arbitrary finite logit offset. -/
def shiftedDecay (s θ ξ : ℝ) : ℝ := 1 / (1 + Real.exp (-(s * θ + ξ)))

theorem phase_range (s θ ξ : ℝ) :
    0 < shiftedDecay s θ ξ ∧ shiftedDecay s θ ξ < 1 := by
  unfold shiftedDecay
  constructor
  · positivity
  · exact (div_lt_one (by positivity)).mpr (lt_add_of_pos_right _ (Real.exp_pos _))

section Gain

variable {ρ g w : ℝ}

theorem response_step (hρ : 0 < ρ) (a : ℝ) (n : ℕ) :
    response ρ a (n + 1) = ρ * response ρ a n + |a| := by
  unfold response
  rw [sum_range_succ', mul_sum, pow_zero, mul_one]
  congr 1
  apply sum_congr rfl
  intro i _
  rw [pow_succ, ← mul_assoc, abs_mul, abs_of_pos hρ, mul_comm]

theorem response_exact (hg : 0 < g) (hρ : 0 < ρ) (hr : ρ < 1) (w : ℝ) (n : ℕ) :
    response ρ (gainL1 g w ρ) n = g * |Real.tanh w| * (1 - ρ ^ n) := by
  induction n with
  | zero => simp [response]
  | succ n ih =>
    rw [response_step hρ, ih, gainL1, abs_mul, abs_of_pos (mul_pos hg (sub_pos.mpr hr)),
      pow_succ]
    ring

theorem response_lt (hg : 0 < g) (hρ : 0 < ρ) (hr : ρ < 1) (w : ℝ) (n : ℕ) :
    response ρ (gainL1 g w ρ) n < g := by
  rw [response_exact hg hρ hr]
  have h := mul_lt_mul_of_pos_left (Real.abs_tanh_lt_one w) hg
  nlinarith [mul_nonneg (mul_nonneg hg.le (abs_nonneg (Real.tanh w))) (pow_nonneg hρ.le n)]

theorem phase_gain (hg : 0 < g) (s θ ξ w : ℝ) (n : ℕ) :
    let r := shiftedDecay s θ ξ
    response r (gainL1 g w r) n = g * |Real.tanh w| * (1 - r ^ n) ∧
      response r (gainL1 g w r) n < g := by
  obtain ⟨hp, hr⟩ := phase_range s θ ξ
  exact ⟨response_exact hg hp hr w n, response_lt hg hp hr w n⟩

/-- A sharp finite-prefix estimate for arbitrary gain and bounded inputs. -/
theorem scan_bound (hρ : 0 < ρ) (a : ℝ) (v : ℕ → ℝ) (n : ℕ) {B : ℝ}
    (hv : ∀ i < n, |v i| ≤ B) : |scan ρ a v n| ≤ response ρ a n * B := by
  induction n with
  | zero => simp [scan, response]
  | succ n ih =>
    have h := ih (fun i hi => hv i (by omega))
    rw [scan, response_step hρ]
    apply (abs_add_le _ _).trans
    rw [abs_mul, abs_of_pos hρ, abs_mul, add_mul, mul_assoc]
    exact add_le_add (mul_le_mul_of_nonneg_left h hρ.le)
      (mul_le_mul_of_nonneg_left (hv n (by omega)) (abs_nonneg a))

theorem scan_uniform (hg : 0 < g) (hρ : 0 < ρ) (hr : ρ < 1) (w : ℝ)
    (v : ℕ → ℝ) (n : ℕ) {B : ℝ} (hb : 0 ≤ B) (hv : ∀ i < n, |v i| ≤ B) :
    |scan ρ (gainL1 g w ρ) v n| ≤ g * B :=
  (scan_bound hρ _ _ _ hv).trans (mul_le_mul_of_nonneg_right (response_lt hg hρ hr w n).le hb)

/-- At zero gain either sign works. The witness always has unit magnitude. -/
theorem scan_attained (hρ : 0 < ρ) (a : ℝ) (n : ℕ) :
    let s : ℝ := if 0 ≤ a then 1 else -1
    |s| = 1 ∧ scan ρ a (fun _ => s) n = response ρ a n := by
  dsimp only
  have he : a * (if 0 ≤ a then 1 else -1) = |a| := by
    split
    · rw [mul_one, abs_of_nonneg (by assumption)]
    · rw [mul_neg_one, abs_of_neg (by linarith)]
  constructor
  · split <;> norm_num
  · induction n with
    | zero => simp [scan, response]
    | succ n ih => rw [scan, ih, he, response_step hρ]

theorem unit_context (g w ρ : ℝ) (n : ℕ) :
    scan ρ (gainL1 g w ρ) (fun _ => 1) n = g * Real.tanh w * (1 - ρ ^ n) := by
  induction n with
  | zero => simp [scan]
  | succ n ih =>
    rw [scan, ih, gainL1, pow_succ]
    ring

theorem tanh_amplitude (hw : w ≠ 0) : 0 < |Real.tanh w| := by
  rw [Real.tanh_eq]
  apply abs_pos.mpr
  apply div_ne_zero _ (by positivity)
  exact sub_ne_zero.mpr fun he => hw (by linarith [Real.exp_injective he])

/-- The actual change under constant unit context, including negative gains. -/
def gap (g w ρ : ℝ) (m n : ℕ) : ℝ :=
  |scan ρ (gainL1 g w ρ) (fun _ => 1) n - scan ρ (gainL1 g w ρ) (fun _ => 1) m|

theorem gap_exact (hg : 0 < g) (hρ : 0 < ρ) (hr : ρ < 1) (w : ℝ)
    {m n : ℕ} (hmn : m < n) :
    gap g w ρ m n = g * |Real.tanh w| * (ρ ^ m - ρ ^ n) := by
  have ht := pow_lt_pow_right_of_lt_one₀ hρ hr hmn
  rw [gap, unit_context, unit_context, ← mul_sub,
    show 1 - ρ ^ n - (1 - ρ ^ m) = ρ ^ m - ρ ^ n by ring,
    abs_mul, abs_mul, abs_of_pos hg, abs_of_pos (sub_pos.mpr ht)]

theorem gap_strict (hg : 0 < g) (hρ : 0 < ρ) (hr : ρ < 1) (hw : w ≠ 0)
    {m n : ℕ} (hmn : m < n) : 0 < gap g w ρ m n := by
  rw [gap_exact hg hρ hr w hmn]
  exact mul_pos (mul_pos hg (tanh_amplitude hw))
    (sub_pos.mpr (pow_lt_pow_right_of_lt_one₀ hρ hr hmn))

/-- Nonzero logit is necessary for a strictly positive shift. -/
theorem gap_zero (g ρ : ℝ) (m n : ℕ) : gap g 0 ρ m n = 0 := by
  simp [gap, unit_context]

/-- At least a doubling of length gives the exact lower envelope x(1-x)
for x = ρ^m. Equality occurs at n = 2m. -/
theorem gap_doubling (hg : 0 < g) (hρ : 0 < ρ) (hr : ρ < 1) (w : ℝ)
    {m n : ℕ} (hm : 0 < m) (hn : 2 * m ≤ n) :
    g * |Real.tanh w| * (ρ ^ m * (1 - ρ ^ m)) ≤ gap g w ρ m n := by
  rw [gap_exact hg hρ hr w (by omega)]
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  have he := pow_le_pow_of_le_one hρ.le hr.le hn
  rw [two_mul, pow_add] at he
  linarith

theorem gap_window (hg : 0 < g) (hρ : 0 < ρ) (hr : ρ < 1) (w : ℝ)
    {m n : ℕ} (hm : 0 < m) (hn : 2 * m ≤ n) {c : ℝ}
    (hlo : c ≤ ρ ^ m) (hhi : ρ ^ m ≤ 1 - c) :
    g * |Real.tanh w| * (c * (1 - c)) ≤ gap g w ρ m n := by
  apply le_trans _ (gap_doubling hg hρ hr w hm hn)
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  nlinarith [mul_nonneg (sub_nonneg.mpr hlo) (sub_nonneg.mpr hhi)]

/-- A lower persistence bound alone fails for c = 1/2, m = 1, n = 2. -/
theorem gap_counterexample :
    (1 / 2 : ℝ) ≤ (9 / 10 : ℝ) ^ 1 ∧
    gap 1 1 (9 / 10) 1 2 < 1 * |Real.tanh 1| * (1 / 2 * (1 - 1 / 2)) := by
  constructor
  · norm_num
  · rw [gap_exact (by norm_num) (by norm_num) (by norm_num) _ (by decide)]
    exact mul_lt_mul_of_pos_left (by norm_num) (mul_pos one_pos (tanh_amplitude one_ne_zero))

end Gain


section Separation

variable {ρ g w : ℝ}

theorem derivative_L1 (hg : 0 < g) (w ρ : ℝ) :
    HasDerivAt (gainL1 g w) (-g * Real.tanh w) ρ ∧
    |deriv (gainL1 g w) ρ| < g := by
  have h : HasDerivAt (gainL1 g w) (-g * Real.tanh w) ρ := by
    simpa [gainL1] using! ((((hasDerivAt_id' ρ).const_sub 1).const_mul g).mul_const
      (Real.tanh w))
  refine ⟨h, ?_⟩
  rw [h.deriv, abs_mul, abs_neg, abs_of_pos hg]
  exact mul_lt_of_lt_one_right hg (Real.abs_tanh_lt_one w)

theorem derivative_L2 (hρ : 0 < ρ) (hr : ρ < 1) (w : ℝ) :
    |deriv (gainL2 w) ρ| = ρ * |Real.tanh w| / √(1 - ρ ^ 2) := by
  have hp : 0 < 1 - ρ ^ 2 := by nlinarith
  have h : HasDerivAt (fun x : ℝ => 1 - x ^ 2) (-(2 * ρ)) ρ := by
    simpa using ((hasDerivAt_id' ρ).fun_pow 2).const_sub 1
  unfold gainL2
  rw [((h.sqrt hp.ne').mul_const (Real.tanh w)).deriv, abs_mul, abs_div, abs_neg,
    abs_of_pos (by positivity : 0 < 2 * ρ), abs_of_pos (by positivity : 0 < 2 * √(1 - ρ ^ 2))]
  field_simp

/-- Infinite absolute impulse sum for the older energy normalization. -/
theorem energy_response (hρ : 0 < ρ) (hr : ρ < 1) (w : ℝ) :
    HasSum (fun j : ℕ => |gainL2 w ρ * ρ ^ j|)
      (|Real.tanh w| * √((1 + ρ) / (1 - ρ))) := by
  have hp := sub_pos.mpr hr
  have h := (hasSum_geometric_of_lt_one hρ.le hr).mul_left |gainL2 w ρ|
  have he : |gainL2 w ρ| * (1 - ρ)⁻¹ = |Real.tanh w| * √((1 + ρ) / (1 - ρ)) := by
    rw [gainL2, abs_mul, abs_of_nonneg (Real.sqrt_nonneg _),
      show 1 - ρ ^ 2 = (1 + ρ) * (1 - ρ) by ring, Real.sqrt_mul (by positivity),
      Real.sqrt_div (by positivity)]
    have hs := Real.sq_sqrt hp.le
    field_simp
    rw [hs]
  rw [he] at h
  simpa only [abs_mul, abs_pow, abs_of_pos hρ] using h

/-- Both old quantities exceed any fixed ceiling throughout a left
neighborhood of one. The same decay witnesses both failures. -/
theorem energy_blowup (hw : w ≠ 0) (M : ℝ) :
    ∀ᶠ r : ℝ in 𝓝[<] 1, 0 < r ∧ r < 1 ∧
      M < ∑' j : ℕ, |gainL2 w r * r ^ j| ∧ M < |deriv (gainL2 w) r| := by
  have ht := tanh_amplitude hw
  have hid : Tendsto (fun x : ℝ => x) (𝓝[<] 1) (𝓝 1) :=
    tendsto_id.mono_left nhdsWithin_le_nhds
  have h₁ : Tendsto (fun r : ℝ => M * √(1 - r)) (𝓝[<] 1) (𝓝 0) := by
    simpa using ((tendsto_const_nhds (x := (1 : ℝ))).sub hid).sqrt.const_mul M
  have h₂ : Tendsto (fun r : ℝ => M * √(1 - r ^ 2)) (𝓝[<] 1) (𝓝 0) := by
    simpa using ((tendsto_const_nhds (x := (1 : ℝ))).sub (hid.pow 2)).sqrt.const_mul M
  have hu : ∀ᶠ r : ℝ in 𝓝[<] 1, r ∈ Set.Ioo (1 / 2) 1 :=
    Ioo_mem_nhdsLT (by norm_num)
  filter_upwards [hu, h₁.eventually (eventually_lt_nhds ht),
    h₂.eventually (eventually_lt_nhds (half_pos ht))] with r hr h₁r h₂r
  obtain ⟨hl, hr⟩ := hr
  have hp : 0 < r := by linarith
  have hq : 0 < 1 - r ^ 2 := by nlinarith
  refine ⟨hp, hr, ?_, ?_⟩
  · rw [(energy_response hp hr w).tsum_eq, Real.sqrt_div (by positivity), ← mul_div_assoc,
      lt_div_iff₀ (Real.sqrt_pos.mpr (sub_pos.mpr hr))]
    have hs : 1 ≤ √(1 + r) := by
      simpa using Real.sqrt_le_sqrt (show 1 ≤ 1 + r by linarith)
    exact h₁r.trans_le (le_mul_of_one_le_right ht.le hs)
  · rw [derivative_L2 hp hr, lt_div_iff₀ (Real.sqrt_pos.mpr hq)]
    exact h₂r.trans (by nlinarith)

theorem energy_witness (hw : w ≠ 0) (M : ℝ) :
    ∃ r : ℝ, 0 < r ∧ r < 1 ∧
      M < ∑' j : ℕ, |gainL2 w r * r ^ j| ∧ M < |deriv (gainL2 w) r| :=
  (energy_blowup hw M).exists

end Separation


section Depth

variable {I : Type*} [Fintype I]

/-- Each mixer coordinate is either a substochastic route row or a causal
scan of coordinates from the current rail. The index type can include both
token and channel, with different horizons and decay rates at each output. -/
def MixerLane (v : I → ℝ) (y : ℝ) : Prop :=
  (∃ p : I → ℝ, (∀ i, 0 ≤ p i) ∧ (∑ i, p i) ≤ 1 ∧ y = ∑ i, p i * v i) ∨
  (∃ (ρ w : ℝ) (n : ℕ) (src : ℕ → I), 0 < ρ ∧ ρ < 1 ∧
    y = scan ρ (gainL1 2 w ρ) (v ∘ src) n)

theorem mixer_bound (v z : I → ℝ) (hz : ∀ j, MixerLane v (z j)) :
    ‖z‖ ≤ 2 * ‖v‖ := by
  have hv (i : I) : |v i| ≤ ‖v‖ := by simpa using norm_le_pi_norm v i
  apply (pi_norm_le_iff_of_nonneg (by positivity)).mpr
  intro j
  rw [Real.norm_eq_abs]
  rcases hz j with ⟨p, hp, hm, he⟩ | ⟨ρ, w, n, src, hρ, hr, he⟩
  · rw [he]
    calc
      _ ≤ ∑ i, |p i * v i| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ i, p i * ‖v‖ := by
        apply sum_le_sum
        intro i _
        rw [abs_mul, abs_of_nonneg (hp i)]
        exact mul_le_mul_of_nonneg_left (hv i) (hp i)
      _ ≤ 2 * ‖v‖ := by
        rw [← sum_mul]
        exact mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
  · rw [he]
    exact scan_uniform (by norm_num) hρ hr w _ n (norm_nonneg v) (fun i _ => hv (src i))

/-- Product of the two maximum row-sum operator norms in the sup norm. -/
def legProduct (A B : (I → ℝ) →L[ℝ] (I → ℝ)) := ‖A‖ * ‖B‖

theorem legs_bound (A B : (I → ℝ) →L[ℝ] (I → ℝ)) (z : I → ℝ)
    {C : ℝ} (hz : ‖z‖ ≤ C) : ‖B (A z)‖ ≤ C * legProduct A B := by
  calc
    _ ≤ ‖B‖ * ‖A z‖ := B.le_opNorm _
    _ ≤ ‖B‖ * (‖A‖ * C) := mul_le_mul_of_nonneg_left
      ((A.le_opNorm _).trans (mul_le_mul_of_nonneg_left hz (norm_nonneg _))) (norm_nonneg _)
    _ = _ := by unfold legProduct; ring

/-- Four simultaneous controls at every prefix of a depth-L forward run.
The nonlinear preactivation can depend arbitrarily on the updated left rail. -/
theorem depth_bounds {L : ℕ} (hL : 0 < L) {E : ℝ}
    (u v z : ℕ → I → ℝ) (G : ℕ → (I → ℝ) → I → ℝ)
    (A B : ℕ → (I → ℝ) →L[ℝ] (I → ℝ))
    (hu : ‖u 0‖ ≤ E) (hv : ‖v 0‖ ≤ E)
    (hmix : ∀ i < L, ∀ j, MixerLane (v i) (z i j))
    (hf : ∀ i < L, u (i + 1) = u i + (1 / (L : ℝ)) • B i (A i (z i)))
    (hg : ∀ i < L, v (i + 1) = v i + (1 / (L : ℝ)) •
      (fun j => Real.tanh (G i (u (i + 1)) j))) :
    ‖v L‖ ≤ E + 1 ∧
    ‖u L‖ ≤ E + 2 * (E + 1) * (1 / (L : ℝ)) * ∑ i ∈ range L, legProduct (A i) (B i) := by
  have hl : (0 : ℝ) < L := by exact_mod_cast hL
  let α := 1 / (L : ℝ)
  have ha : 0 < α := by unfold α; positivity
  have hα : (L : ℝ) * α = 1 := by unfold α; field_simp
  have aux (n : ℕ) (hn : n ≤ L) :
      ‖v n‖ ≤ E + n * α ∧ ‖v n‖ ≤ E + 1 ∧
      ‖u n‖ ≤ E + 2 * (E + 1) * α * ∑ i ∈ range n, legProduct (A i) (B i) ∧
      (n < L → ‖z n‖ ≤ 2 * (E + 1)) := by
    induction n with
    | zero =>
      refine ⟨by simpa using hv, by linarith, by simpa using hu, fun h => ?_⟩
      exact (mixer_bound _ _ (hmix 0 h)).trans (by linarith)
    | succ n ih =>
      have hn' : n < L := hn
      obtain ⟨hvn, _, hun, hzn⟩ := ih hn'.le
      have ht : ‖fun j => Real.tanh (G n (u (n + 1)) j)‖ ≤ 1 := by
        apply (pi_norm_le_iff_of_nonneg zero_le_one).mpr
        intro j
        rw [Real.norm_eq_abs]
        exact (Real.abs_tanh_lt_one _).le
      have hnl : ((n + 1 : ℕ) : ℝ) ≤ L := by exact_mod_cast hn
      have hstep : ‖v (n + 1)‖ ≤ E + ((n + 1 : ℕ) : ℝ) * α := by
        rw [hg n hn']
        apply (norm_add_le _ _).trans
        rw [norm_smul, Real.norm_of_nonneg ha.le, Nat.cast_succ]
        change ‖v n‖ + α * _ ≤ _
        linarith [mul_le_mul_of_nonneg_left ht ha.le]
      have hright : ‖v (n + 1)‖ ≤ E + 1 := by
        linarith [mul_le_mul_of_nonneg_right hnl ha.le]
      refine ⟨hstep, hright, ?_, ?_⟩
      · rw [hf n hn', sum_range_succ]
        apply (norm_add_le _ _).trans
        rw [norm_smul, Real.norm_of_nonneg ha.le]
        change ‖u n‖ + α * _ ≤ _
        linarith [mul_le_mul_of_nonneg_left (legs_bound (A n) (B n) _ (hzn hn')) ha.le]
      · intro h
        exact (mixer_bound _ _ (hmix (n + 1) h)).trans (by linarith)
  have result := aux L le_rfl
  exact ⟨result.2.1, result.2.2.1⟩

end Depth

end Chord

end
