/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Chord.Prelude
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Sliding-window locality, erasable copy pointer, and `last_2_successors` equivalence

Formalizes three architectural invariants of Chord v6.3:
1. Strict causal sliding-window locality with a learned null key: strictly positive
   denominator (even on empty valid windows), zero outside-window influence, strict
   convex magnitude contraction, additive `L`-layer causal receptive-field horizon
   (`L * (W - 1)`), and boundary-truncated causal key-convolution locality.
2. Multiplicative retention weights (`erase_weights`) for the erasable `S = 1` copy
   pointer: exact log-prefix equivalence, unit-interval positivity, single-step reset
   attenuation, post-reset preservation independent of earlier resets, and 2-slot
   convex combination bounds.
3. Exact equivalence between the `O(1)`-per-token online `last_2_successors` state
   machine, its declarative maximum-predecessor specification, and the 20-bit
   packed-key radix-sort offset-3 algorithm.
-/

namespace Chord

open Finset

section SlidingWindow

/-- Valid causal sliding-window indices at query position `t` with window width `W`:
all positions `j` satisfying `j ≤ t` and `t < j + W`. -/
def windowIndices (W t : ℕ) : Finset ℕ :=
  (Finset.range (t + 1)).filter (fun j => t < j + W)

/-- Membership characterization of `windowIndices W t`. -/
theorem mem_windowIndices (W t j : ℕ) :
    j ∈ windowIndices W t ↔ j ≤ t ∧ t < j + W := by
  simp [windowIndices]

/-- A zero-width window contains no valid positions. -/
theorem windowIndices_zero (t : ℕ) : windowIndices 0 t = ∅ := by
  ext j
  simp only [mem_windowIndices, notMem_empty, iff_false]
  omega

/-- For positive width `W`, `windowIndices W t` is the closed interval `[t - (W - 1), t]`. -/
theorem windowIndices_eq_Icc {W : ℕ} (hW : 0 < W) (t : ℕ) :
    windowIndices W t = Finset.Icc (t - (W - 1)) t := by
  ext j
  simp only [mem_windowIndices, Finset.mem_Icc]
  omega

/-- Exact cardinality of `windowIndices W t`. -/
theorem windowIndices_card (W t : ℕ) : (windowIndices W t).card = min W (t + 1) := by
  cases W with
  | zero => simp [windowIndices_zero]
  | succ W' =>
    rw [windowIndices_eq_Icc (Nat.succ_pos W'), Nat.card_Icc]
    omega

/-- A sliding window of width `W` contains at most `W` positions. -/
theorem windowIndices_card_le (W t : ℕ) : (windowIndices W t).card ≤ W := by
  rw [windowIndices_card]
  exact min_le_left W (t + 1)

/-- Null-key softmax denominator over an arbitrary finite set of valid key indices. -/
noncomputable def nullKeyDenom (valid : Finset ℕ) (s_null : ℝ) (score : ℕ → ℝ) : ℝ :=
  Real.exp s_null + ∑ j ∈ valid, Real.exp (score j)

/-- Null-key softmax attention output over an arbitrary finite set of valid key indices;
the null key carries logit `s_null` and value `0`. -/
noncomputable def nullKeyAttn (valid : Finset ℕ) (s_null : ℝ) (score v : ℕ → ℝ) : ℝ :=
  (∑ j ∈ valid, Real.exp (score j) * v j) / nullKeyDenom valid s_null score

/-- Sliding-window softmax denominator with learned null-key score `s_null`. -/
noncomputable def windowDenom (W t : ℕ) (s_null : ℝ) (score : ℕ → ℝ) : ℝ :=
  nullKeyDenom (windowIndices W t) s_null score

/-- Causal sliding-window attention with width `W` and learned null-key score `s_null`. -/
noncomputable def windowAttn (W t : ℕ) (s_null : ℝ) (score v : ℕ → ℝ) : ℝ :=
  nullKeyAttn (windowIndices W t) s_null score v

/-- The null-key softmax denominator is strictly positive for every valid index set,
including the empty set, ruling out `0 / 0` NaNs. -/
theorem nullKeyDenom_pos (valid : Finset ℕ) (s_null : ℝ) (score : ℕ → ℝ) :
    0 < nullKeyDenom valid s_null score := by
  unfold nullKeyDenom
  have hsum : 0 ≤ ∑ j ∈ valid, Real.exp (score j) :=
    Finset.sum_nonneg fun j _ => (Real.exp_pos (score j)).le
  linarith [Real.exp_pos s_null]

/-- Strict denominator positivity for sliding-window attention (even when `W = 0`). -/
theorem windowDenom_pos (W t : ℕ) (s_null : ℝ) (score : ℕ → ℝ) :
    0 < windowDenom W t s_null score :=
  nullKeyDenom_pos (windowIndices W t) s_null score

/-- With no valid keys, null-key attention outputs exactly `0`. -/
theorem nullKeyAttn_empty (s_null : ℝ) (score v : ℕ → ℝ) :
    nullKeyAttn ∅ s_null score v = 0 := by
  simp [nullKeyAttn]

/-- If a sliding window has no valid indices, `windowAttn` outputs exactly `0`. -/
theorem windowAttn_empty {W t : ℕ} (h : windowIndices W t = ∅) (s_null : ℝ) (score v : ℕ → ℝ) :
    windowAttn W t s_null score v = 0 := by
  simp [windowAttn, h, nullKeyAttn_empty]

/-- For width `W = 0`, `windowAttn` outputs `0`. -/
theorem windowAttn_zero (t : ℕ) (s_null : ℝ) (score v : ℕ → ℝ) :
    windowAttn 0 t s_null score v = 0 :=
  windowAttn_empty (windowIndices_zero t) s_null score v

/-- Null-key attention depends only on scores and values within `valid`. -/
theorem nullKeyAttn_congr {valid : Finset ℕ} (s_null : ℝ) {score₁ score₂ v₁ v₂ : ℕ → ℝ}
    (h : ∀ j ∈ valid, score₁ j = score₂ j ∧ v₁ j = v₂ j) :
    nullKeyAttn valid s_null score₁ v₁ = nullKeyAttn valid s_null score₂ v₂ := by
  unfold nullKeyAttn nullKeyDenom
  congr 1
  · exact Finset.sum_congr rfl fun j hj => by rw [(h j hj).1, (h j hj).2]
  · congr 1
    exact Finset.sum_congr rfl fun j hj => by rw [(h j hj).1]

/-- Strict outside-window zero influence: arbitrary perturbations outside
`j ≤ t ∧ t < j + W` (in particular all `j` with `j + W ≤ t` or `t < j`) leave
`windowAttn` at `t` strictly identical. -/
theorem window_outside_zero (W t : ℕ) (s_null : ℝ) {score₁ score₂ v₁ v₂ : ℕ → ℝ}
    (h : ∀ j, j ≤ t → t < j + W → score₁ j = score₂ j ∧ v₁ j = v₂ j) :
    windowAttn W t s_null score₁ v₁ = windowAttn W t s_null score₂ v₂ :=
  nullKeyAttn_congr s_null fun j hj => by
    rw [mem_windowIndices] at hj
    exact h j hj.1 hj.2

private theorem nullKey_num_abs_le {valid : Finset ℕ} {score v : ℕ → ℝ} {M : ℝ}
    (hv : ∀ j ∈ valid, |v j| ≤ M) :
    |∑ j ∈ valid, Real.exp (score j) * v j| ≤ (∑ j ∈ valid, Real.exp (score j)) * M := by
  calc
    |∑ j ∈ valid, Real.exp (score j) * v j|
        ≤ ∑ j ∈ valid, |Real.exp (score j) * v j| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ j ∈ valid, Real.exp (score j) * |v j| := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [abs_mul, abs_of_pos (Real.exp_pos (score j))]
    _ ≤ ∑ j ∈ valid, Real.exp (score j) * M :=
          Finset.sum_le_sum fun j hj =>
            mul_le_mul_of_nonneg_left (hv j hj) (Real.exp_pos (score j)).le
    _ = (∑ j ∈ valid, Real.exp (score j)) * M := (Finset.sum_mul _ _ _).symm

/-- Coordinate-wise magnitude bound for null-key softmax attention: if every valid
value has `|v j| ≤ M` (`0 ≤ M`), then `|nullKeyAttn| ≤ M`. -/
theorem nullKeyAttn_abs_le_max {valid : Finset ℕ} (s_null : ℝ) {score v : ℕ → ℝ} {M : ℝ}
    (hM : 0 ≤ M) (hv : ∀ j ∈ valid, |v j| ≤ M) :
    |nullKeyAttn valid s_null score v| ≤ M := by
  have hD : 0 < nullKeyDenom valid s_null score := nullKeyDenom_pos valid s_null score
  rw [nullKeyAttn, abs_div, abs_of_pos hD, div_le_iff₀ hD]
  have hnum := nullKey_num_abs_le (score := score) hv
  have hlt : ∑ j ∈ valid, Real.exp (score j) < nullKeyDenom valid s_null score := by
    unfold nullKeyDenom
    linarith [Real.exp_pos s_null]
  nlinarith

/-- Strict coordinate-wise contraction for null-key softmax attention: because
`Real.exp s_null > 0` absorbs positive probability mass on value `0`,
`|nullKeyAttn| < M` strictly whenever `M > 0`. -/
theorem nullKeyAttn_abs_lt_max {valid : Finset ℕ} (s_null : ℝ) {score v : ℕ → ℝ} {M : ℝ}
    (hM : 0 < M) (hv : ∀ j ∈ valid, |v j| ≤ M) :
    |nullKeyAttn valid s_null score v| < M := by
  have hD : 0 < nullKeyDenom valid s_null score := nullKeyDenom_pos valid s_null score
  rw [nullKeyAttn, abs_div, abs_of_pos hD, div_lt_iff₀ hD]
  have hnum := nullKey_num_abs_le (score := score) hv
  have hlt : ∑ j ∈ valid, Real.exp (score j) < nullKeyDenom valid s_null score := by
    unfold nullKeyDenom
    linarith [Real.exp_pos s_null]
  nlinarith

/-- Convex magnitude bound for sliding-window attention: `|windowAttn| ≤ M` whenever
all in-window values satisfy `|v j| ≤ M` (`0 ≤ M`). -/
theorem window_abs_le_max (W t : ℕ) (s_null : ℝ) {score v : ℕ → ℝ} {M : ℝ}
    (hM : 0 ≤ M) (hv : ∀ j, j ≤ t → t < j + W → |v j| ≤ M) :
    |windowAttn W t s_null score v| ≤ M :=
  nullKeyAttn_abs_le_max s_null hM fun j hj => by
    rw [mem_windowIndices] at hj
    exact hv j hj.1 hj.2

/-- Strict convex magnitude contraction for sliding-window attention when `M > 0`. -/
theorem window_abs_lt_max (W t : ℕ) (s_null : ℝ) {score v : ℕ → ℝ} {M : ℝ}
    (hM : 0 < M) (hv : ∀ j, j ≤ t → t < j + W → |v j| ≤ M) :
    |windowAttn W t s_null score v| < M :=
  nullKeyAttn_abs_lt_max s_null hM fun j hj => by
    rw [mem_windowIndices] at hj
    exact hv j hj.1 hj.2

/-- A sequence operator `f` is `H`-causally local if its output at `t` depends only on
inputs in `[t - H, t]`. -/
def CausalLocal {α β : Type*} (H : ℕ) (f : (ℕ → α) → (ℕ → β)) : Prop :=
  ∀ (x y : ℕ → α) (t : ℕ), (∀ j, t - H ≤ j → j ≤ t → x j = y j) → f x t = f y t

/-- The identity sequence operator is `0`-causally local. -/
theorem causalLocal_id {α : Type*} : CausalLocal 0 (fun x : ℕ → α => x) := by
  intro x y t h
  exact h t (by omega) le_rfl

/-- Composing an `H₁`-local operator with an `H₂`-local operator yields an
`(H₁ + H₂)`-local operator. -/
theorem causalLocal_comp {α β γ : Type*} {H₁ H₂ : ℕ}
    {f : (ℕ → α) → (ℕ → β)} {g : (ℕ → β) → (ℕ → γ)}
    (hf : CausalLocal H₁ f) (hg : CausalLocal H₂ g) :
    CausalLocal (H₁ + H₂) (fun x => g (f x)) := by
  intro x y t hxy
  apply hg (f x) (f y) t
  intro u hu1 hu2
  apply hf x y u
  intro j hj1 hj2
  exact hxy j (by omega) (by omega)

/-- Sliding-window attention of width `W > 0` is `(W - 1)`-causally local. -/
theorem windowAttn_causalLocal {W : ℕ} (hW : 0 < W) (s_null : ℝ) :
    CausalLocal (W - 1)
      (fun sv : ℕ → ℝ × ℝ => fun t => windowAttn W t s_null (fun j => (sv j).1) (fun j => (sv j).2)) := by
  intro sv₁ sv₂ t h
  refine window_outside_zero W t s_null fun j hjt hlt => ?_
  have heq : sv₁ j = sv₂ j := h j (by omega) hjt
  exact ⟨congrArg Prod.fst heq, congrArg Prod.snd heq⟩

/-- Sequential composition of `L` indexed sequence operators, applying layer `0` first
and layer `L - 1` last. -/
def stackLayers {α : Type*} : ℕ → (ℕ → (ℕ → α) → (ℕ → α)) → (ℕ → α) → (ℕ → α)
  | 0, _, x => x
  | L + 1, layer, x => layer L (stackLayers L layer x)

/-- Stacked `L`-layer causal receptive field bound: composing `L` operators that each
depend only on `[t - (W - 1), t]` yields an operator depending only on
`[t - L * (W - 1), t]`. -/
theorem stacked_window_horizon {α : Type*} (L W : ℕ)
    (layer : ℕ → (ℕ → α) → (ℕ → α))
    (h : ∀ ℓ < L, CausalLocal (W - 1) (layer ℓ)) :
    CausalLocal (L * (W - 1)) (stackLayers L layer) := by
  induction L with
  | zero =>
    simpa [stackLayers] using (causalLocal_id (α := α))
  | succ L ih =>
    have hprev : CausalLocal (L * (W - 1)) (stackLayers L layer) :=
      ih fun ℓ hℓ => h ℓ (Nat.lt_succ_of_lt hℓ)
    have hcurr : CausalLocal (W - 1) (layer L) := h L (Nat.lt_succ_self L)
    have hcomp := causalLocal_comp hprev hcurr
    have hmul : L * (W - 1) + (W - 1) = (L + 1) * (W - 1) := by ring
    simpa [stackLayers, hmul] using hcomp

/-- Concrete receptive-field horizon for `L = 4` layers of width `W = 16`: `4 * 15 = 60`. -/
theorem stacked_window_horizon_L4_W16 {α : Type*}
    (layer : ℕ → (ℕ → α) → (ℕ → α))
    (h : ∀ ℓ < 4, CausalLocal (16 - 1) (layer ℓ)) :
    CausalLocal 60 (stackLayers 4 layer) :=
  stacked_window_horizon 4 16 layer h

/-- Concrete receptive-field horizon for `L = 6` layers of width `W = 24`: `6 * 23 = 138`. -/
theorem stacked_window_horizon_L6_W24 {α : Type*}
    (layer : ℕ → (ℕ → α) → (ℕ → α))
    (h : ∀ ℓ < 6, CausalLocal (24 - 1) (layer ℓ)) :
    CausalLocal 138 (stackLayers 6 layer) :=
  stacked_window_horizon 6 24 layer h

/-- Boundary-truncated causal convolution of kernel width `k` at window start `t0` and
offset `j` (absolute position `t0 + j`), restricting taps to `0 .. min (k - 1) j`
(and empty when `k = 0`). -/
def truncCausalConv (k t0 j : ℕ) (w x : ℕ → ℝ) : ℝ :=
  ∑ d ∈ Finset.range (min k (j + 1)), w d * x (t0 + j - d)

/-- For `k > 0`, the truncated tap range is literally `0 .. min (k - 1) j`. -/
theorem truncCausalConv_eq_Icc {k : ℕ} (hk : 0 < k) (t0 j : ℕ) (w x : ℕ → ℝ) :
    truncCausalConv k t0 j w x =
      ∑ d ∈ Finset.Icc 0 (min (k - 1) j), w d * x (t0 + j - d) := by
  unfold truncCausalConv
  refine Finset.sum_congr ?_ fun _ _ => rfl
  ext d
  simp only [Finset.mem_range, Finset.mem_Icc]
  omega

/-- Every tap accessed by `truncCausalConv` lies inside `[t0, t0 + j]`. -/
theorem truncCausalConv_taps_in_window {k t0 j d : ℕ}
    (hd : d ∈ Finset.range (min k (j + 1))) :
    t0 ≤ t0 + j - d ∧ t0 + j - d ≤ t0 + j := by
  rw [Finset.mem_range] at hd
  omega

/-- Truncated boundary causal convolution locality: zero dependence on any position
strictly before the window start `t0` (or after `t0 + j`). -/
theorem truncCausalConv_locality (k t0 j : ℕ) (w : ℕ → ℝ) {x₁ x₂ : ℕ → ℝ}
    (h : ∀ i, t0 ≤ i → i ≤ t0 + j → x₁ i = x₂ i) :
    truncCausalConv k t0 j w x₁ = truncCausalConv k t0 j w x₂ := by
  unfold truncCausalConv
  refine Finset.sum_congr rfl fun d hd => ?_
  obtain ⟨hlo, hhi⟩ := truncCausalConv_taps_in_window hd
  rw [h (t0 + j - d) hlo hhi]

/-- In the window interior (`k ≤ j + 1`), truncated causal convolution coincides with
untruncated causal convolution of kernel width `k`. -/
theorem truncCausalConv_eq_full {k j : ℕ} (hkj : k ≤ j + 1) (t0 : ℕ) (w x : ℕ → ℝ) :
    truncCausalConv k t0 j w x = ∑ d ∈ Finset.range k, w d * x (t0 + j - d) := by
  unfold truncCausalConv
  rw [min_eq_left hkj]

end SlidingWindow

section ErasablePointer

/-- Multiplicative retention weight from slot `s` to query `t`, defined as the product
of keep probabilities `k r` over `r ∈ (s, t]`. -/
def eraseWeight (k : ℕ → ℝ) (s t : ℕ) : ℝ :=
  ∏ r ∈ Finset.Ioc s t, k r

/-- Cumulative log-keep prefix sum `∑_{r=1}^{t} log (k r)`. -/
noncomputable def logPrefix (k : ℕ → ℝ) (t : ℕ) : ℝ :=
  ∑ r ∈ Finset.Icc 1 t, Real.log (k r)

private theorem Icc_one_eq_union_Ioc {s t : ℕ} (hst : s ≤ t) :
    Finset.Icc 1 t = Finset.Icc 1 s ∪ Finset.Ioc s t := by
  ext r
  simp only [Finset.mem_Icc, Finset.mem_union, Finset.mem_Ioc]
  omega

private theorem disjoint_Icc_Ioc (s t : ℕ) :
    Disjoint (Finset.Icc 1 s) (Finset.Ioc s t) := by
  rw [Finset.disjoint_left]
  intro r hr1 hr2
  rw [Finset.mem_Icc] at hr1
  rw [Finset.mem_Ioc] at hr2
  omega

/-- Exact log-prefix representation of `eraseWeight`: for `s ≤ t` and positive keep
probabilities on `(s, t]`, `eraseWeight k s t = exp (logPrefix k t - logPrefix k s)`. -/
theorem eraseWeight_eq_exp_logPrefix {k : ℕ → ℝ} {s t : ℕ}
    (hk : ∀ r ∈ Finset.Ioc s t, 0 < k r) (hst : s ≤ t) :
    eraseWeight k s t = Real.exp (logPrefix k t - logPrefix k s) := by
  have hlog : logPrefix k t - logPrefix k s = ∑ r ∈ Finset.Ioc s t, Real.log (k r) := by
    unfold logPrefix
    rw [Icc_one_eq_union_Ioc hst, Finset.sum_union (disjoint_Icc_Ioc s t)]
    ring
  rw [hlog, Real.exp_sum]
  unfold eraseWeight
  exact Finset.prod_congr rfl fun r hr => (Real.exp_log (hk r hr)).symm

/-- For keep probabilities in `(0, 1]`, `eraseWeight k s t` lies in `(0, 1]`. -/
theorem eraseWeight_bounds {k : ℕ → ℝ} (hk : ∀ r, 0 < k r ∧ k r ≤ 1) (s t : ℕ) :
    0 < eraseWeight k s t ∧ eraseWeight k s t ≤ 1 := by
  unfold eraseWeight
  constructor
  · exact Finset.prod_pos fun r _ => (hk r).1
  · exact Finset.prod_le_one₀ (fun r _ => (hk r).1.le) (fun r _ => (hk r).2)

/-- Semigroup factorization of retention weights across any intermediate step `s ≤ m ≤ t`. -/
theorem eraseWeight_mul_split (k : ℕ → ℝ) {s m t : ℕ} (hsm : s ≤ m) (hmt : m ≤ t) :
    eraseWeight k s t = eraseWeight k s m * eraseWeight k m t := by
  unfold eraseWeight
  have hunion : Finset.Ioc s t = Finset.Ioc s m ∪ Finset.Ioc m t := by
    ext r
    simp only [Finset.mem_Ioc, Finset.mem_union]
    omega
  have hdisj : Disjoint (Finset.Ioc s m) (Finset.Ioc m t) := by
    rw [Finset.disjoint_left]
    intro r hr1 hr2
    rw [Finset.mem_Ioc] at hr1 hr2
    omega
  rw [hunion, Finset.prod_union hdisj]

/-- Retention weights from `s` to `t` are completely unaffected by keep/reset values
at any earlier position `r₀ ≤ s` (or later position `r > t`). -/
theorem eraseWeight_indep_before {k₁ k₂ : ℕ → ℝ} {s t : ℕ}
    (h : ∀ r, s < r → r ≤ t → k₁ r = k₂ r) :
    eraseWeight k₁ s t = eraseWeight k₂ s t := by
  unfold eraseWeight
  refine Finset.prod_congr rfl fun r hr => ?_
  rw [Finset.mem_Ioc] at hr
  exact h r hr.1 hr.2

/-- Every intermediate factor `k r` (`s < r ≤ t`) upper-bounds the retention weight. -/
theorem eraseWeight_le_factor {k : ℕ → ℝ} (hk : ∀ r, 0 < k r ∧ k r ≤ 1)
    {s r t : ℕ} (hsr : s < r) (hrt : r ≤ t) :
    eraseWeight k s t ≤ k r := by
  unfold eraseWeight
  have hr : r ∈ Finset.Ioc s t := Finset.mem_Ioc.mpr ⟨hsr, hrt⟩
  rw [← Finset.mul_prod_erase (Finset.Ioc s t) k hr]
  have hrest : ∏ j ∈ (Finset.Ioc s t).erase r, k j ≤ 1 :=
    Finset.prod_le_one₀ (fun j _ => (hk j).1.le) (fun j _ => (hk j).2)
  calc
    k r * ∏ j ∈ (Finset.Ioc s t).erase r, k j ≤ k r * 1 :=
      mul_le_mul_of_nonneg_left hrest (hk r).1.le
    _ = k r := mul_one (k r)

/-- Exact reset attenuation: a single reset position `r ∈ (s, t]` with `k r ≤ ε`
attenuates the retention weight to `eraseWeight k s t ≤ ε`. -/
theorem eraseWeight_reset_bound {k : ℕ → ℝ} (hk : ∀ r, 0 < k r ∧ k r ≤ 1)
    {s t : ℕ} {ε : ℝ} (hreset : ∃ r, s < r ∧ r ≤ t ∧ k r ≤ ε) :
    eraseWeight k s t ≤ ε := by
  obtain ⟨r, hsr, hrt, hkr⟩ := hreset
  exact (eraseWeight_le_factor hk hsr hrt).trans hkr

/-- Post-reset preservation: if every keep probability on `(s, t]` is at least `1 - δ`
(`δ ≤ 1`), then `eraseWeight k s t ≥ (1 - δ) ^ (t - s)`, independent of any reset at
`r₀ ≤ s`. -/
theorem eraseWeight_post_reset {k : ℕ → ℝ} {s t : ℕ} {δ : ℝ}
    (hδ : δ ≤ 1) (hkeep : ∀ r, s < r → r ≤ t → 1 - δ ≤ k r) :
    (1 - δ) ^ (t - s) ≤ eraseWeight k s t := by
  unfold eraseWeight
  have h0 : 0 ≤ 1 - δ := by linarith
  calc
    (1 - δ) ^ (t - s) = (1 - δ) ^ (Finset.Ioc s t).card := by rw [Nat.card_Ioc]
    _ = ∏ _ ∈ Finset.Ioc s t, (1 - δ) := (Finset.prod_const (1 - δ)).symm
    _ ≤ ∏ r ∈ Finset.Ioc s t, k r := by
          refine Finset.prod_le_prod₀ (fun _ _ => h0) fun r hr => ?_
          rw [Finset.mem_Ioc] at hr
          exact hkeep r hr.1 hr.2

/-- General 2-slot convex combination bound on `[0, 1]`. -/
theorem two_slot_convex_bounds {p w₁ w₂ : ℝ}
    (hp0 : 0 ≤ p) (hp1 : p ≤ 1)
    (hw₁0 : 0 ≤ w₁) (hw₁1 : w₁ ≤ 1)
    (hw₂0 : 0 ≤ w₂) (hw₂1 : w₂ ≤ 1) :
    0 ≤ p * w₁ + (1 - p) * w₂ ∧ p * w₁ + (1 - p) * w₂ ≤ 1 := by
  constructor
  · nlinarith
  · nlinarith

/-- 2-slot disambiguation convex bound for `eraseWeight`: for `p ∈ [0, 1]` and any two
candidate slots `s₁, s₂`, the blended retention weight lies in `(0, 1]`. -/
theorem eraseWeight_two_slot_bounds {k : ℕ → ℝ} (hk : ∀ r, 0 < k r ∧ k r ≤ 1)
    {p : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (s₁ s₂ t : ℕ) :
    0 < p * eraseWeight k s₁ t + (1 - p) * eraseWeight k s₂ t ∧
      p * eraseWeight k s₁ t + (1 - p) * eraseWeight k s₂ t ≤ 1 := by
  obtain ⟨hw₁0, hw₁1⟩ := eraseWeight_bounds hk s₁ t
  obtain ⟨hw₂0, hw₂1⟩ := eraseWeight_bounds hk s₂ t
  constructor
  · have hmin : 0 < min (eraseWeight k s₁ t) (eraseWeight k s₂ t) := lt_min hw₁0 hw₂0
    have h1 : p * min (eraseWeight k s₁ t) (eraseWeight k s₂ t) ≤ p * eraseWeight k s₁ t :=
      mul_le_mul_of_nonneg_left (min_le_left _ _) hp0
    have h2 : (1 - p) * min (eraseWeight k s₁ t) (eraseWeight k s₂ t) ≤
        (1 - p) * eraseWeight k s₂ t :=
      mul_le_mul_of_nonneg_left (min_le_right _ _) (by linarith)
    linarith
  · exact (two_slot_convex_bounds hp0 hp1 hw₁0.le hw₁1 hw₂0.le hw₂1).2

end ErasablePointer

section Last2Successors

/-- Online state table for `last_2_successors` after scanning prefixes up to step `t`.
For `t ≥ 2`, `source = ids (t - 2)` records `(some (t - 1), prev_first)`. -/
def last2State (ids : ℕ → ℕ) : ℕ → ℕ → Option ℕ × Option ℕ
  | 0 => fun _ => (none, none)
  | 1 => fun _ => (none, none)
  | t + 2 =>
    let prev := last2State ids (t + 1)
    let src := ids t
    Function.update prev src (some (t + 1), (prev src).1)

/-- Online `O(1)`-per-token `last_2_successors` query at position `t`. -/
def last2Online (ids : ℕ → ℕ) (t : ℕ) : Option ℕ × Option ℕ :=
  last2State ids t (ids t)

/-- Finite set of eligible source positions `p` with `p + 2 ≤ t` and `ids p = tok`. -/
def eligibleSources (ids : ℕ → ℕ) (t tok : ℕ) : Finset ℕ :=
  (Finset.range (t - 1)).filter (fun p => ids p = tok)

/-- Membership characterization of `eligibleSources`. -/
theorem mem_eligibleSources (ids : ℕ → ℕ) (t tok p : ℕ) :
    p ∈ eligibleSources ids t tok ↔ p + 2 ≤ t ∧ ids p = tok := by
  simp only [eligibleSources, Finset.mem_filter, Finset.mem_range]
  omega

/-- Extract the two largest elements of a finite set of natural numbers. -/
def topTwo (S : Finset ℕ) : Option ℕ × Option ℕ :=
  if h₁ : S.Nonempty then
    let p₁ := S.max' h₁
    let S' := S.erase p₁
    if h₂ : S'.Nonempty then
      (some p₁, some (S'.max' h₂))
    else
      (some p₁, none)
  else
    (none, none)

/-- Extract the two largest elements of a finite set of natural numbers, each shifted by `+ 1`. -/
def topTwoSucc (S : Finset ℕ) : Option ℕ × Option ℕ :=
  ((topTwo S).1.map (· + 1), (topTwo S).2.map (· + 1))

/-- Declarative specification of `last_2_successors` for an arbitrary query token `tok`
at step `t`. -/
def last2SpecFor (ids : ℕ → ℕ) (t tok : ℕ) : Option ℕ × Option ℕ :=
  topTwoSucc (eligibleSources ids t tok)

/-- Direct declarative specification of `last_2_successors` at step `t`:
the two largest positions `p` with `p + 2 ≤ t` and `ids p = ids t`, each shifted by `+ 1`. -/
def last2Spec (ids : ℕ → ℕ) (t : ℕ) : Option ℕ × Option ℕ :=
  last2SpecFor ids t (ids t)

/-- `topTwo` of the empty set is `(none, none)`. -/
theorem topTwo_empty : topTwo ∅ = (none, none) := by
  simp [topTwo]

/-- `topTwoSucc` of the empty set is `(none, none)`. -/
theorem topTwoSucc_empty : topTwoSucc ∅ = (none, none) := by
  simp [topTwoSucc, topTwo_empty]

private theorem topTwo_fst_eq (S : Finset ℕ) :
    (topTwo S).1 = if h : S.Nonempty then some (S.max' h) else none := by
  unfold topTwo
  by_cases h₁ : S.Nonempty
  · rw [dite_eq_left h₁, dite_eq_left h₁]
    dsimp only
    by_cases h₂ : (S.erase (S.max' h₁)).Nonempty
    · rw [dite_eq_left h₂]
    · rw [dite_eq_right h₂]
  · rw [dite_eq_right h₁, dite_eq_right h₁]

/-- Inserting a new strict maximum `m` into `S` shifts the previous top element into
the second slot: `topTwo (insert m S) = (some m, (topTwo S).1)`. -/
theorem topTwo_insert_gt {S : Finset ℕ} {m : ℕ} (hm : ∀ x ∈ S, x < m) :
    topTwo (insert m S) = (some m, (topTwo S).1) := by
  have hne : (insert m S).Nonempty := Finset.insert_nonempty m S
  have hmax : (insert m S).max' hne = m := by
    apply le_antisymm
    · rw [Finset.max'_le_iff]
      intro x hx
      rcases Finset.mem_insert.mp hx with rfl | hxS
      · exact le_rfl
      · exact (hm x hxS).le
    · exact Finset.le_max' (insert m S) m (Finset.mem_insert_self m S)
  have hm_not : m ∉ S := fun hmS => (hm m hmS).false
  have herase : (insert m S).erase m = S := Finset.erase_insert hm_not
  rw [topTwo, dite_eq_left hne]
  dsimp only
  rw [hmax, herase, topTwo_fst_eq]
  split_ifs <;> rfl

/-- Shifted insertion law for `topTwoSucc`. -/
theorem topTwoSucc_insert_gt {S : Finset ℕ} {m : ℕ} (hm : ∀ x ∈ S, x < m) :
    topTwoSucc (insert m S) = (some (m + 1), (topTwoSucc S).1) := by
  unfold topTwoSucc
  rw [topTwo_insert_gt hm]
  rfl

private theorem eligibleSources_zero (ids : ℕ → ℕ) (tok : ℕ) :
    eligibleSources ids 0 tok = ∅ := by
  ext p
  simp [mem_eligibleSources]

private theorem eligibleSources_one (ids : ℕ → ℕ) (tok : ℕ) :
    eligibleSources ids 1 tok = ∅ := by
  ext p
  simp [mem_eligibleSources]

private theorem eligibleSources_step_self (ids : ℕ → ℕ) (t : ℕ) :
    eligibleSources ids (t + 2) (ids t) = insert t (eligibleSources ids (t + 1) (ids t)) := by
  ext p
  simp only [mem_eligibleSources, Finset.mem_insert]
  constructor
  · rintro ⟨hp, hid⟩
    by_cases hpt : p = t
    · exact Or.inl hpt
    · exact Or.inr ⟨by omega, hid⟩
  · rintro (rfl | ⟨hp, hid⟩)
    · exact ⟨le_rfl, rfl⟩
    · exact ⟨by omega, hid⟩

private theorem eligibleSources_step_ne (ids : ℕ → ℕ) (t tok : ℕ) (hne : tok ≠ ids t) :
    eligibleSources ids (t + 2) tok = eligibleSources ids (t + 1) tok := by
  ext p
  simp only [mem_eligibleSources]
  constructor
  · rintro ⟨hp, hid⟩
    have hpt : p ≠ t := fun h => hne (by rw [← hid, h])
    exact ⟨by omega, hid⟩
  · rintro ⟨hp, hid⟩
    exact ⟨by omega, hid⟩

/-- Full table invariant: at every step `t` and for every token `tok`, the online
`last2State` table matches the declarative `last2SpecFor` specification. -/
theorem last2State_eq_last2SpecFor (ids : ℕ → ℕ) (t tok : ℕ) :
    last2State ids t tok = last2SpecFor ids t tok := by
  induction t generalizing tok with
  | zero =>
    simp [last2State, last2SpecFor, eligibleSources_zero, topTwoSucc_empty]
  | succ n ih =>
    cases n with
    | zero =>
      simp [last2State, last2SpecFor, eligibleSources_one, topTwoSucc_empty]
    | succ t =>
      simp only [last2State]
      by_cases htok : tok = ids t
      · subst htok
        rw [Function.update_self, ih (ids t), last2SpecFor, last2SpecFor]
        change (some (t + 1), (topTwoSucc (eligibleSources ids (t + 1) (ids t))).1) =
          topTwoSucc (eligibleSources ids (t + 2) (ids t))
        rw [eligibleSources_step_self]
        refine (topTwoSucc_insert_gt fun p hp => ?_).symm
        rw [mem_eligibleSources] at hp
        omega
      · rw [Function.update_of_ne htok, ih tok, last2SpecFor, last2SpecFor]
        change topTwoSucc (eligibleSources ids (t + 1) tok) =
          topTwoSucc (eligibleSources ids (t + 2) tok)
        rw [eligibleSources_step_ne ids t tok htok]

/-- Exact equivalence of the online `O(1)`-per-token `last_2_successors` state machine
and the declarative specification `last2Spec` for all sequences `ids` and positions `t`. -/
theorem last2Online_eq_last2Spec (ids : ℕ → ℕ) (t : ℕ) :
    last2Online ids t = last2Spec ids t :=
  last2State_eq_last2SpecFor ids t (ids t)

/-- Order-theoretic characterization of the first returned successor in `last2Spec`. -/
theorem last2Spec_fst_eq_some_iff (ids : ℕ → ℕ) (t s₁ : ℕ) :
    (last2Spec ids t).1 = some s₁ ↔
      ∃ p₁, s₁ = p₁ + 1 ∧ p₁ + 2 ≤ t ∧ ids p₁ = ids t ∧
        ∀ p, p + 2 ≤ t → ids p = ids t → p ≤ p₁ := by
  unfold last2Spec last2SpecFor topTwoSucc
  rw [topTwo_fst_eq]
  split_ifs with hne
  · simp only [Option.map_some, Option.some.injEq]
    constructor
    · intro hs
      refine ⟨(eligibleSources ids t (ids t)).max' hne, hs.symm, ?_, ?_, ?_⟩
      · exact ((mem_eligibleSources ids t (ids t) _).mp (Finset.max'_mem _ hne)).1
      · exact ((mem_eligibleSources ids t (ids t) _).mp (Finset.max'_mem _ hne)).2
      · intro p hp hid
        exact Finset.le_max' _ p ((mem_eligibleSources ids t (ids t) p).mpr ⟨hp, hid⟩)
    · rintro ⟨p₁, rfl, hp₁, hid₁, hmax⟩
      congr 1
      apply le_antisymm
      · exact Finset.max'_le _ _ _ fun p hp => by
          rw [mem_eligibleSources] at hp
          exact hmax p hp.1 hp.2
      · exact Finset.le_max' _ p₁ ((mem_eligibleSources ids t (ids t) p₁).mpr ⟨hp₁, hid₁⟩)
  · simp only [Option.map_none, reduceCtorEq, false_iff]
    rintro ⟨p₁, _, hp₁, hid₁, _⟩
    exact hne ⟨p₁, (mem_eligibleSources ids t (ids t) p₁).mpr ⟨hp₁, hid₁⟩⟩

/-- Order-theoretic characterization of the second returned successor in `last2Spec`. -/
theorem last2Spec_snd_eq_some_iff (ids : ℕ → ℕ) (t s₂ : ℕ) :
    (last2Spec ids t).2 = some s₂ ↔
      ∃ p₁ p₂, s₂ = p₂ + 1 ∧ p₂ < p₁ ∧ p₁ + 2 ≤ t ∧
        ids p₁ = ids t ∧ ids p₂ = ids t ∧
        (∀ p, p + 2 ≤ t → ids p = ids t → p ≤ p₁) ∧
        (∀ p, p + 2 ≤ t → ids p = ids t → p < p₁ → p ≤ p₂) := by
  unfold last2Spec last2SpecFor topTwoSucc topTwo
  set S := eligibleSources ids t (ids t)
  by_cases h₁ : S.Nonempty
  · rw [dite_eq_left h₁]
    dsimp only
    set p₁ := S.max' h₁
    by_cases h₂ : (S.erase p₁).Nonempty
    · rw [dite_eq_left h₂]
      simp only [Option.map_some, Option.some.injEq]
      set p₂ := (S.erase p₁).max' h₂
      have hp₁mem : p₁ ∈ S := Finset.max'_mem S h₁
      have hp₂mem : p₂ ∈ S.erase p₁ := Finset.max'_mem (S.erase p₁) h₂
      have hp₁spec := (mem_eligibleSources ids t (ids t) p₁).mp hp₁mem
      have hp₂inS : p₂ ∈ S := Finset.mem_of_mem_erase hp₂mem
      have hp₂spec := (mem_eligibleSources ids t (ids t) p₂).mp hp₂inS
      have hp₂ne : p₂ ≠ p₁ := Finset.ne_of_mem_erase hp₂mem
      have hp₂lt : p₂ < p₁ := lt_of_le_of_ne (Finset.le_max' S p₂ hp₂inS) hp₂ne
      constructor
      · intro hs
        refine ⟨p₁, p₂, hs.symm, hp₂lt, hp₁spec.1, hp₁spec.2, hp₂spec.2, ?_, ?_⟩
        · intro p hp hid
          exact Finset.le_max' S p ((mem_eligibleSources ids t (ids t) p).mpr ⟨hp, hid⟩)
        · intro p hp hid hlt
          exact Finset.le_max' (S.erase p₁) p
            (Finset.mem_erase.mpr ⟨hlt.ne, (mem_eligibleSources ids t (ids t) p).mpr ⟨hp, hid⟩⟩)
      · rintro ⟨q₁, q₂, rfl, hq₂lt, hq₁le, hq₁id, hq₂id, hq₁max, hq₂max⟩
        have hq₁eq : q₁ = p₁ := by
          apply le_antisymm
          · exact Finset.le_max' S q₁ ((mem_eligibleSources ids t (ids t) q₁).mpr ⟨hq₁le, hq₁id⟩)
          · exact hq₁max p₁ hp₁spec.1 hp₁spec.2
        subst hq₁eq
        congr 1
        apply le_antisymm
        · exact hq₂max p₂ hp₂spec.1 hp₂spec.2 hp₂lt
        · exact Finset.le_max' (S.erase p₁) q₂
            (Finset.mem_erase.mpr ⟨hq₂lt.ne,
              (mem_eligibleSources ids t (ids t) q₂).mpr ⟨by omega, hq₂id⟩⟩)
    · rw [dite_eq_right h₂]
      simp only [Option.map_none, reduceCtorEq, false_iff]
      rintro ⟨q₁, q₂, _, hq₂lt, hq₁le, hq₁id, hq₂id, hq₁max, _⟩
      have hq₁eq : p₁ = q₁ := by
        apply le_antisymm
        · exact Finset.max'_le S _ _ fun p hp => by
            rw [mem_eligibleSources] at hp
            exact hq₁max p hp.1 hp.2
        · exact Finset.le_max' S q₁ ((mem_eligibleSources ids t (ids t) q₁).mpr ⟨hq₁le, hq₁id⟩)
      exact h₂ ⟨q₂, Finset.mem_erase.mpr ⟨by omega,
        (mem_eligibleSources ids t (ids t) q₂).mpr ⟨by omega, hq₂id⟩⟩⟩
  · rw [dite_eq_right h₁]
    simp only [Option.map_none, reduceCtorEq, false_iff]
    rintro ⟨q₁, _, _, _, hq₁le, hq₁id, _, _, _⟩
    exact h₁ ⟨q₁, (mem_eligibleSources ids t (ids t) q₁).mpr ⟨hq₁le, hq₁id⟩⟩

/-- Absence of a first successor iff no eligible prior occurrence exists. -/
theorem last2Spec_fst_eq_none_iff (ids : ℕ → ℕ) (t : ℕ) :
    (last2Spec ids t).1 = none ↔ ∀ p, p + 2 ≤ t → ids p ≠ ids t := by
  unfold last2Spec last2SpecFor topTwoSucc
  rw [topTwo_fst_eq]
  split_ifs with hne
  · simp only [Option.map_some, reduceCtorEq, false_iff, not_forall, not_not]
    obtain ⟨p, hp⟩ := hne
    rw [mem_eligibleSources] at hp
    exact ⟨p, hp.1, hp.2⟩
  · simp only [Option.map_none, true_iff]
    intro p hp hid
    exact hne ⟨p, (mem_eligibleSources ids t (ids t) p).mpr ⟨hp, hid⟩⟩

/-- Whenever `last2Online` returns two successors `(some s₁, some s₂)`, they are
strictly ordered and strictly causal: `s₂ < s₁ < t`. -/
theorem last2Online_strict_order {ids : ℕ → ℕ} {t s₁ s₂ : ℕ}
    (h : last2Online ids t = (some s₁, some s₂)) : s₂ < s₁ ∧ s₁ < t := by
  rw [last2Online_eq_last2Spec] at h
  have h1 : (last2Spec ids t).1 = some s₁ := congrArg Prod.fst h
  have h2 : (last2Spec ids t).2 = some s₂ := congrArg Prod.snd h
  obtain ⟨p₁, hs₁, hp₁le, hp₁id, hp₁max⟩ := (last2Spec_fst_eq_some_iff ids t s₁).mp h1
  obtain ⟨q₁, p₂, hs₂, hp₂lt, hq₁le, hq₁id, _, hq₁max, _⟩ :=
    (last2Spec_snd_eq_some_iff ids t s₂).mp h2
  have heq : p₁ = q₁ := le_antisymm (hq₁max p₁ hp₁le hp₁id) (hp₁max q₁ hq₁le hq₁id)
  omega

/-- 20-bit packed radix-sort key `id * 2^20 + pos` for sequence positions `pos < 2^20`. -/
def packKey (id pos : ℕ) : ℕ :=
  id * 2 ^ 20 + pos

/-- 20-bit key-packing order isomorphism: for positions `< 2^20`, integer order on
`packKey` is equivalent to lexicographic order on `(id, pos)`. -/
theorem packKey_lt_iff {id₁ pos₁ id₂ pos₂ : ℕ}
    (h₁ : pos₁ < 2 ^ 20) (h₂ : pos₂ < 2 ^ 20) :
    packKey id₁ pos₁ < packKey id₂ pos₂ ↔ id₁ < id₂ ∨ (id₁ = id₂ ∧ pos₁ < pos₂) := by
  unfold packKey
  omega

/-- 20-bit key-packing injectivity for positions `< 2^20`. -/
theorem packKey_injective {id₁ pos₁ id₂ pos₂ : ℕ}
    (h₁ : pos₁ < 2 ^ 20) (h₂ : pos₂ < 2 ^ 20)
    (heq : packKey id₁ pos₁ = packKey id₂ pos₂) :
    id₁ = id₂ ∧ pos₁ = pos₂ := by
  unfold packKey at heq
  omega

/-- For any token sequence of length `N ≤ 2^20`, all packed keys are pairwise distinct,
guaranteeing a unique deterministic tie-free `argsort`. -/
theorem packKey_seq_injective (ids : ℕ → ℕ) {N : ℕ} (hN : N ≤ 2 ^ 20) :
    Function.Injective (fun p : Fin N => packKey (ids p.val) p.val) := by
  intro p₁ p₂ heq
  have h := packKey_injective (lt_of_lt_of_le p₁.isLt hN) (lt_of_lt_of_le p₂.isLt hN) heq
  exact Fin.ext h.2

/-- Exact lossless unpacking of `packKey` via division and remainder by `2^20`. -/
theorem packKey_div_mod (id : ℕ) {pos : ℕ} (hpos : pos < 2 ^ 20) :
    packKey id pos / 2 ^ 20 = id ∧ packKey id pos % 2 ^ 20 = pos := by
  unfold packKey
  omega

/-- Prior occurrence indices `i < j` in a sorted position list `pos` whose position
satisfies `pos i + 2 ≤ pos j` (i.e. `pos i ≤ pos j - 2`). -/
def eligibleIdx (pos : ℕ → ℕ) (j : ℕ) : Finset ℕ :=
  (Finset.range j).filter (fun i => pos i + 2 ≤ pos j)

/-- Offset-3 candidate selector among `{j - 1, j - 2, j - 3}` in a sorted list of
positions for a fixed token:
- if `j ≥ 1` and `pos (j - 1) + 2 ≤ pos j`, returns `(j - 1, j - 2)` (clipped at `0`);
- otherwise `pos (j - 1) = pos j - 1`, forcing `pos (j - 2) + 2 ≤ pos j`, and returns
  `(j - 2, j - 3)` (clipped at `0`). -/
def offset3Last2 (pos : ℕ → ℕ) (j : ℕ) : Option ℕ × Option ℕ :=
  if 1 ≤ j ∧ pos (j - 1) + 2 ≤ pos j then
    (some (j - 1), if 2 ≤ j then some (j - 2) else none)
  else if 2 ≤ j then
    (some (j - 2), if 3 ≤ j then some (j - 3) else none)
  else
    (none, none)

/-- In a strictly increasing position sequence `pos`, the eligible prior indices before `j`
form an exact prefix range: either `range j` (when `pos (j - 1) + 2 ≤ pos j`) or
`range (j - 1)` (when `pos (j - 1) = pos j - 1` or `j = 0`). -/
theorem eligibleIdx_eq_range {pos : ℕ → ℕ} {j : ℕ}
    (hmono : ∀ a b, a < b → b ≤ j → pos a < pos b) :
    eligibleIdx pos j =
      if 1 ≤ j ∧ pos (j - 1) + 2 ≤ pos j then Finset.range j else Finset.range (j - 1) := by
  split_ifs with h
  · ext i
    simp only [eligibleIdx, Finset.mem_filter, Finset.mem_range, and_iff_left_iff_imp]
    intro hij
    by_cases heq : i = j - 1
    · rw [heq]
      exact h.2
    · have hlt : pos i < pos (j - 1) := hmono i (j - 1) (by omega) (by omega)
      omega
  · ext i
    simp only [eligibleIdx, Finset.mem_filter, Finset.mem_range]
    constructor
    · rintro ⟨hij, hpos⟩
      have hne : i ≠ j - 1 := by
        intro heq
        apply h
        refine ⟨by omega, ?_⟩
        rw [← heq]
        exact hpos
      omega
    · intro hi
      have h1 : pos i < pos (j - 1) := hmono i (j - 1) (by omega) (by omega)
      have h2 : pos (j - 1) < pos j := hmono (j - 1) j (by omega) le_rfl
      exact ⟨by omega, by omega⟩

private theorem topTwo_range_zero : topTwo (Finset.range 0) = (none, none) := by
  simpa using topTwo_empty

private theorem topTwo_range_one : topTwo (Finset.range 1) = (some 0, none) := by
  rw [Finset.range_add_one (n := 0),
    topTwo_insert_gt (fun _ h => absurd h (by simp)),
    topTwo_range_zero]

private theorem topTwo_range_succ_succ (n : ℕ) :
    topTwo (Finset.range (n + 2)) = (some (n + 1), some n) := by
  have h1 : topTwo (Finset.range (n + 1)) = (some n, (topTwo (Finset.range n)).1) := by
    rw [Finset.range_add_one]
    exact topTwo_insert_gt fun x hx => Finset.mem_range.mp hx
  rw [Finset.range_add_one (n := n + 1),
    topTwo_insert_gt (fun x hx => Finset.mem_range.mp hx), h1]

/-- Sorted-adjacent offset-3 sufficiency: in a strictly increasing list of positions
of a fixed token, the at-most-2 largest prior indices with `pos i + 2 ≤ pos j` are
given exactly by `offset3Last2 pos j`. -/
theorem last2_within_offset3 {pos : ℕ → ℕ} {j : ℕ}
    (hmono : ∀ a b, a < b → b ≤ j → pos a < pos b) :
    topTwo (eligibleIdx pos j) = offset3Last2 pos j := by
  rw [eligibleIdx_eq_range hmono]
  unfold offset3Last2
  split_ifs with h1 h2 h3
  · obtain ⟨k, rfl⟩ : ∃ k, j = k + 2 := ⟨j - 2, by omega⟩
    simpa [Nat.add_sub_cancel] using topTwo_range_succ_succ k
  · have hj : j = 1 := by omega
    subst hj
    simpa using topTwo_range_one
  · obtain ⟨k, rfl⟩ : ∃ k, j = k + 3 := ⟨j - 3, by omega⟩
    have hsub : k + 3 - 1 = k + 2 := by omega
    rw [hsub]
    simpa [Nat.add_sub_cancel] using topTwo_range_succ_succ k
  · have hj : j = 2 := by omega
    subst hj
    simpa using topTwo_range_one
  · have hsub : j - 1 = 0 := by omega
    rw [hsub]
    exact topTwo_range_zero

/-- Explicit two-branch dichotomy for offset-3 sufficiency when `1 ≤ j`:
either `pos (j - 1) + 2 ≤ pos j` (selecting from `{j - 1, j - 2}`), or
`pos (j - 1) + 1 = pos j` (forcing `pos (j - 2) + 2 ≤ pos j` for `j ≥ 2` and selecting
from `{j - 2, j - 3}`). -/
theorem last2_within_offset3_cases {pos : ℕ → ℕ} {j : ℕ} (hj : 1 ≤ j)
    (hmono : ∀ a b, a < b → b ≤ j → pos a < pos b) :
    (pos (j - 1) + 2 ≤ pos j ∧
      topTwo (eligibleIdx pos j) = (some (j - 1), if 2 ≤ j then some (j - 2) else none)) ∨
    (pos (j - 1) + 1 = pos j ∧
      (2 ≤ j → pos (j - 2) + 2 ≤ pos j) ∧
      topTwo (eligibleIdx pos j) =
        (if 2 ≤ j then some (j - 2) else none, if 3 ≤ j then some (j - 3) else none)) := by
  rw [last2_within_offset3 hmono]
  unfold offset3Last2
  have hlt : pos (j - 1) < pos j := hmono (j - 1) j (by omega) le_rfl
  by_cases hgap : pos (j - 1) + 2 ≤ pos j
  · left
    refine ⟨hgap, ?_⟩
    rw [ite_eq_left ⟨hj, hgap⟩]
  · right
    have hadj : pos (j - 1) + 1 = pos j := by omega
    refine ⟨hadj, ?_, ?_⟩
    · intro h2
      have hlt2 : pos (j - 2) < pos (j - 1) := hmono (j - 2) (j - 1) (by omega) (by omega)
      omega
    · rw [ite_eq_right (fun h => hgap h.2)]
      split_ifs <;> first | rfl | omega

/-- Every index returned by `topTwo (eligibleIdx pos j)` lies in `{j - 1, j - 2, j - 3}`. -/
theorem last2_within_offset3_mem {pos : ℕ → ℕ} {j : ℕ}
    (hmono : ∀ a b, a < b → b ≤ j → pos a < pos b) :
    (∀ i, (topTwo (eligibleIdx pos j)).1 = some i → i = j - 1 ∨ i = j - 2 ∨ i = j - 3) ∧
    (∀ i, (topTwo (eligibleIdx pos j)).2 = some i → i = j - 1 ∨ i = j - 2 ∨ i = j - 3) := by
  rw [last2_within_offset3 hmono]
  unfold offset3Last2
  split_ifs <;> simp

/-- Strictly increasing maps commute with `topTwo`. -/
theorem topTwo_image_strictMono {S : Finset ℕ} {f : ℕ → ℕ}
    (hf : ∀ a ∈ S, ∀ b ∈ S, a < b → f a < f b) :
    topTwo (S.image f) = ((topTwo S).1.map f, (topTwo S).2.map f) := by
  have hinj : ∀ a ∈ S, ∀ b ∈ S, f a = f b → a = b := by
    intro a ha b hb heq
    rcases lt_trichotomy a b with hlt | rfl | hgt
    · exact absurd heq (hf a ha b hb hlt).ne
    · rfl
    · exact absurd heq.symm (hf b hb a ha hgt).ne
  have hmax_img : ∀ (T : Finset ℕ) (hT : T ⊆ S) (hne : T.Nonempty),
      (T.image f).max' (hne.image f) = f (T.max' hne) := by
    intro T hT hne
    apply le_antisymm
    · rw [Finset.max'_le_iff]
      intro y hy
      obtain ⟨a, haT, rfl⟩ := Finset.mem_image.mp hy
      have hale : a ≤ T.max' hne := Finset.le_max' T a haT
      rcases eq_or_lt_of_le hale with rfl | hlt
      · exact le_rfl
      · exact (hf a (hT haT) (T.max' hne) (hT (Finset.max'_mem T hne)) hlt).le
    · exact Finset.le_max' (T.image f) (f (T.max' hne))
        (Finset.mem_image_of_mem f (Finset.max'_mem T hne))
  by_cases h₁ : S.Nonempty
  · have h₁' : (S.image f).Nonempty := h₁.image f
    set a₁ := S.max' h₁
    have ha₁ : a₁ ∈ S := Finset.max'_mem S h₁
    have hmax₁ : (S.image f).max' h₁' = f a₁ := hmax_img S (Subset.refl S) h₁
    have herase : (S.image f).erase (f a₁) = (S.erase a₁).image f := by
      ext y
      simp only [Finset.mem_erase, Finset.mem_image]
      constructor
      · rintro ⟨hne, a, haS, rfl⟩
        exact ⟨a, ⟨fun heq => hne (congrArg f heq), haS⟩, rfl⟩
      · rintro ⟨a, ⟨hne, haS⟩, rfl⟩
        exact ⟨fun heq => hne (hinj a haS a₁ ha₁ heq), a, haS, rfl⟩
    unfold topTwo
    rw [dite_eq_left h₁', dite_eq_left h₁]
    dsimp only
    rw [hmax₁, herase]
    by_cases h₂ : (S.erase a₁).Nonempty
    · have h₂' : ((S.erase a₁).image f).Nonempty := h₂.image f
      rw [dite_eq_left h₂', dite_eq_left h₂]
      simp only [Option.map_some, Prod.mk.injEq, Option.some.injEq]
      exact ⟨rfl, hmax_img (S.erase a₁) (Finset.erase_subset a₁ S) h₂⟩
    · have h₂' : ¬ ((S.erase a₁).image f).Nonempty := fun ⟨y, hy⟩ => by
        obtain ⟨a, ha, _⟩ := Finset.mem_image.mp hy
        exact h₂ ⟨a, ha⟩
      rw [dite_eq_right h₂', dite_eq_right h₂]
      rfl
  · have h₁' : ¬ (S.image f).Nonempty := fun ⟨y, hy⟩ => by
      obtain ⟨a, ha, _⟩ := Finset.mem_image.mp hy
      exact h₁ ⟨a, ha⟩
    unfold topTwo
    rw [dite_eq_right h₁', dite_eq_right h₁]
    rfl

/-- End-to-end equivalence between the online `last2Online` state machine and the
sorted-block offset-3 radix-sort lookup: if `pos 0 < ... < pos j` enumerates all
occurrences of token `tok` up to `pos j`, then `last2Online ids (pos j)` equals
`offset3Last2 pos j` mapped through `i ↦ pos i + 1`. -/
theorem last2Online_eq_offset3_on_sorted {ids : ℕ → ℕ} {tok : ℕ} {pos : ℕ → ℕ} {j : ℕ}
    (hmono : ∀ a b, a < b → b ≤ j → pos a < pos b)
    (hmem : ∀ i ≤ j, ids (pos i) = tok)
    (hsurj : ∀ p ≤ pos j, ids p = tok → ∃ i ≤ j, pos i = p) :
    last2Online ids (pos j) =
      ((offset3Last2 pos j).1.map (fun i => pos i + 1),
       (offset3Last2 pos j).2.map (fun i => pos i + 1)) := by
  rw [last2Online_eq_last2Spec, last2Spec, last2SpecFor, hmem j le_rfl]
  have helig : eligibleSources ids (pos j) tok = (eligibleIdx pos j).image pos := by
    ext p
    simp only [mem_eligibleSources, Finset.mem_image, eligibleIdx, Finset.mem_filter,
      Finset.mem_range]
    constructor
    · rintro ⟨hp, hid⟩
      obtain ⟨i, hij, rfl⟩ := hsurj p (by omega) hid
      have hne : i ≠ j := by
        rintro rfl
        omega
      exact ⟨i, ⟨by omega, hp⟩, rfl⟩
    · rintro ⟨i, ⟨hij, hp⟩, rfl⟩
      exact ⟨hp, hmem i (by omega)⟩
  rw [helig]
  unfold topTwoSucc
  rw [topTwo_image_strictMono (fun a ha b hb hab => by
    simp only [eligibleIdx, Finset.mem_filter, Finset.mem_range] at ha hb
    exact hmono a b hab (by omega))]
  rw [last2_within_offset3 hmono]
  simp only [Option.map_map]
  rfl

end Last2Successors

end Chord
