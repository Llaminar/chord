-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.DenseToHybridRecipeV80

/-!
# Chord v8.0 Module #45 — Dense-to-Hybrid Iteration 2 Remediation & Exact Unified Hub Certificates

Exact-real (`ℝ`), finite-dimensional, and axiom-free integer companion formalization to Module #44
(`Chord.V80.DenseToHybridRecipe`), proving all Iteration-2 root-cause remediation laws **once** in
Unified/Hub space (`ParetoHub.HubSpec`, `ready H = true`) with zero edits to any existing module,
and instantiating them **transitively** onto all seven frontier and canonical Hub architectures
(`hubQwen3508B`, `hubQwen354B`, `hubQwen2505B`, `hubNemoChonk95B`, `hubDeepSeekV41`,
`hubQwen38Flash180B`, and `v80ParetoHubCanonical`) via Module #38's `ParetoHub.readyLedger`.

## Scope & Theorem Index (`DHI01`–`DHI17`)
All analytic theorems are exact-real conditional results verified at `trustLevel = 0` using only
standard Lean axioms (`[propext, Classical.choice, Quot.sound]`); both `Qwen2.5-0.5B` Iteration-2
streaming cache ledgers (`iter2_cache8`, `iter2_cache128`) are axiom-free kernel `decide` witnesses.
Empirical measurements, CUDA execution, FP32/BF16 storage/rounding, higher-order (`≥ 3`-way) KL
interactions, and native context-window training limits remain external verification obligations.

1. **Affine Heterogeneous Window Conservation & Equal-Budget Swap Dominance (`DHI01`–`DHI02`):**
   - `affine_window_conservation` (`DHI01`): Exact affine decomposition of total `SWA(W) + Sink(S)
     + GDN` storage bytes across `n` converted KV groups (`∑ swa b r (w i) S = n * (r + S * b) +
     (∑ w i) * b`), proving exact byte neutrality `∑ swa b r (w i) S = n * swa b r W₀ S ↔ ∑ w i =
     n * W₀` and monotone byte ordering for `0 < b`.
   - `heterogeneous_window_dominance` (`DHI02`): Exact two-tier matched-budget swap dominance over
     any disjoint upgrade/downgrade group sets `A, B : Finset (Fin n)` satisfying `A.card * (wHi -
     W₀) = B.card * (W₀ - wLo)` (`wLo ≤ W₀ ≤ wHi`): proves exact cache-byte equality and strictly
     lower total distortion whenever `B.card * pMax < A.card * gMin`.
2. **Exact `ρ`-Weighted Output Decomposition, Cumulant Log-Z Deficit & Calibration (`DHI03`–`DHI06`):**
   - `hasDerivAt_sigmoid`, `sigmoid_lipschitz`, & `output_weighted_decomp` (`DHI03`): Exact
     algebraic identities for `yTrue - yComb` in `RVec H.d`, exact `1/4`-Lipschitz continuity of
     the logistic sigmoid `|sigmoid u - sigmoid v| ≤ (1 / 4) * |u - v|`, the Pi-norm bound
     `‖yTrue - yComb‖ ≤ |ρ| * ‖rTrue - rHat‖ + (1 / 4) * |lRem - lHat| * ‖rHat - yLoc‖` (matching
     `DHR04`), and the Euclidean `normSq` MSE bound
     `normSq (yTrue - yComb) ≤ 2 * ρ^2 * normSq (rTrue - rHat) + (1 / 8) * (lRem - lHat)^2 *
     normSq (rHat - yLoc)`.
   - `exp_ge_quad_lower` & `jensen_cumulant_gap` (`DHI04`): Exact-real quantitative quadratic-
     cumulant Jensen lower bound proving linear 1st-order `log W + μ` underestimates
     `log (∑ w_i exp(a_i))` by at least `log (1 + exp(-M) / 2 * Var_w(a))`, strictly positive
     whenever `0 < Var_w(a)`.
   - `trace_variance_identity` (`DHI05`): Exact weighted Euclidean trace-variance identity in
     `RVec H.d`, `(∑ w_i normSq (k_i - kBar)) / W = (∑ w_i normSq (k_i)) / W - normSq kBar ≥ 0`,
     mathematically certifying the scalar running second-moment statistic `τ = ∑ w_i normSq (k_i)`
     (FP32 4-byte runtime storage is external).
   - `weighted_ols_optimality` (`DHI06`): Exact Pythagorean optimality of weighted Euclidean scalar
     calibration `L_ω(s) = L_ω(s*) + D * (s - s*)²`, proving strict dominance `L_ω(s*) < L_ω(s)`
     over any mismatched slope `s ≠ s*` (such as unweighted OLS).
3. **Pairwise-Interaction Swap Dominance & Two-Stage Cross-Layer Drift Contraction (`DHI07`–`DHI10`):**
   - `pairwise_swap_dominance` (`DHI07`): Exact 1-for-1 equal-cardinality quadratic surrogate swap
     identity `Q(C) - Q(C') = (c a - c b) + (∑ k ∈ C.erase a, I a k) - (∑ k ∈ C.erase a, I b k)`,
     certifying strict surrogate reduction `Q(C') < Q(C)` even when linear selection prefers `b`
     (`c a < c b`).
   - `sequential_compound` (`DHI08`–`DHI10`): Unified Hub-space proof of joint two-stage sequential
     `W_o + W_down` outgoing-drift Frobenius contraction (`DHI08`), exact `H.ops.length`-layer
     geometric drift compounding contraction with strict dominance and uniform depth ceiling
     `D₀ + (ρ * e) / (1 - ρ * γ)` under `ρ * γ < 1` (`DHI09`), and composed zero-leakage
     protected-subspace invariance `B (ΔW_o a + ΔW_down x) = 0` for arbitrary rectangular column
     widths `m₁, m₂` (`DHI10`).
4. **Unified Hub Bundle, Readiness Equivalence, Seven-Architecture Inheritance & Ledgers (`DHI11`–`DHI17`):**
   - `HubIteration2Bundle`, `inheritReady` (`DHI11`), `bundle_iff` (`DHI12`), `family` (`DHI13`),
     `seven` (`DHI14`), `qwen25_iter2_bridge` (`DHI15`), and axiom-free `decide` Iteration-2 exact
     `O(1)` streaming cache ledgers at `T = 8,192` (`iter2_cache8`, `DHI16`) and extrapolated
     `T = 131,072` (`iter2_cache128`, `DHI17`, noting Qwen2.5-0.5B's native configuration is
     `32,768` tokens).
-/

namespace Chord.V80.DenseToHybridIteration2

open Finset Chord Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V71
open Chord.V73 Chord.V73.GroupedPaged Chord.V73.AttnToDelta
open Chord.V73.OneShotQwen25Dense Chord.V73.NemoChonkNano Chord.V73.UnifiedRep
open ParetoHub FailureTaxonomy AdaptiveRetrieval DenseToHybridRecipe

noncomputable section

/-! ## §1. Affine Heterogeneous Window Conservation & Equal-Budget Swap Dominance -/

/-- Exact affine window conservation specification across `n` converted `SWA(W) + Sink(S) + GDN`
KV groups. -/
def AffineWindowLaw : Prop :=
  (∀ (n b r S : ℕ) (w : Fin n → ℕ),
    ∑ i : Fin n, swa b r (w i) S = n * (r + S * b) + (∑ i : Fin n, w i) * b) ∧
  (∀ (n b r S W₀ : ℕ) (w : Fin n → ℕ), 0 < b →
    (∑ i : Fin n, swa b r (w i) S = n * swa b r W₀ S ↔ ∑ i : Fin n, w i = n * W₀)) ∧
  (∀ (n b r S : ℕ) (w₁ w₂ : Fin n → ℕ), 0 < b →
    (∑ i : Fin n, swa b r (w₁ i) S ≤ ∑ i : Fin n, swa b r (w₂ i) S ↔
      ∑ i : Fin n, w₁ i ≤ ∑ i : Fin n, w₂ i))

/-- `DHI01`: Exact affine storage decomposition of `n` converted Design-D KV groups into
`n * (r + S * b) + (∑ w_i) * b`, certifying exact budget neutrality `∑ swa = n * swa(W₀) ↔
∑ w_i = n * W₀` and monotone byte ordering whenever `0 < b`. -/
theorem affine_window_conservation : AffineWindowLaw := by
  have hsum : ∀ (n b r S : ℕ) (w : Fin n → ℕ),
      ∑ i : Fin n, swa b r (w i) S = n * (r + S * b) + (∑ i : Fin n, w i) * b := by
    intro n b r S w
    have hpt : ∀ i : Fin n, swa b r (w i) S = (r + S * b) + w i * b := by
      intro i; unfold swa; ring
    simp_rw [hpt, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, smul_eq_mul, ← sum_mul]
    ring
  refine ⟨hsum, ?_, ?_⟩
  · intro n b r S W₀ w hb
    rw [hsum]
    have hunif : n * swa b r W₀ S = n * (r + S * b) + (n * W₀) * b := by unfold swa; ring
    rw [hunif, add_right_inj, Nat.mul_left_inj (Nat.ne_of_gt hb)]
  · intro n b r S w₁ w₂ hb
    rw [hsum, hsum, add_le_add_iff_left, Nat.mul_le_mul_right_iff hb]

/-- Equal-budget heterogeneous two-tier window swap dominance specification: given disjoint upgrade
set `A` and downgrade set `B` of converted groups satisfying `A.card * (wHi - W₀) = B.card * (W₀ -
wLo)` (`wLo ≤ W₀ ≤ wHi`), upgrading `A` from `W₀` to `wHi` and downgrading `B` from `W₀` to `wLo`
preserves exact cache bytes while strictly lowering total distortion whenever `B.card * pMax <
A.card * gMin`. -/
def HetWindowDominance : Prop :=
  ∀ (n b r S wLo W₀ wHi : ℕ) (A B : Finset (Fin n)) (c : Fin n → ℕ → ℝ) (gMin pMax : ℝ),
    wLo ≤ W₀ → W₀ ≤ wHi → Disjoint A B →
    A.card * (wHi - W₀) = B.card * (W₀ - wLo) →
    (∀ i ∈ A, gMin ≤ c i W₀ - c i wHi) →
    (∀ j ∈ B, c j wLo - c j W₀ ≤ pMax) →
    (B.card : ℝ) * pMax < (A.card : ℝ) * gMin →
    let wHet : Fin n → ℕ := fun i => if i ∈ A then wHi else if i ∈ B then wLo else W₀
    (∑ i : Fin n, swa b r (wHet i) S = n * swa b r W₀ S) ∧
    (∑ i : Fin n, c i (wHet i) < ∑ i : Fin n, c i W₀)

/-- `DHI02`: Exact two-tier equal-budget heterogeneous window swap dominance: proves simultaneous
exact `swa` cache-byte conservation and strict total distortion reduction `∑ c_i(wHet_i) <
∑ c_i(W₀)` whenever marginal savings on `A` strictly exceed marginal penalty on `B`. -/
theorem heterogeneous_window_dominance : HetWindowDominance := by
  intro n b r S wLo W₀ wHi A B c gMin pMax hlo hhi hdisj hbal hg hp hstrict wHet
  have hsumW : ∑ i : Fin n, wHet i = n * W₀ := by
    have hsplit : ∑ i : Fin n, wHet i =
        (∑ i ∈ A, wHet i) + (∑ i ∈ B, wHet i) + ∑ i ∈ (univ \ (A ∪ B)), wHet i := by
      rw [← sum_union hdisj, add_comm, sum_sdiff (subset_univ (A ∪ B))]
    have hA : ∑ i ∈ A, wHet i = A.card * wHi := by
      have : ∀ i ∈ A, wHet i = wHi := fun i hi => by simp [wHet, hi]
      rw [sum_congr rfl this, sum_const, smul_eq_mul]
    have hB : ∑ i ∈ B, wHet i = B.card * wLo := by
      have : ∀ i ∈ B, wHet i = wLo := fun i hi => by
        have hnotA : i ∉ A := Finset.disjoint_right.mp hdisj hi
        simp [wHet, hnotA, hi]
      rw [sum_congr rfl this, sum_const, smul_eq_mul]
    have hR : ∑ i ∈ (univ \ (A ∪ B)), wHet i = (univ \ (A ∪ B)).card * W₀ := by
      have : ∀ i ∈ univ \ (A ∪ B), wHet i = W₀ := fun i hi => by
        have hnot : i ∉ A ∪ B := (mem_sdiff.mp hi).2
        simp [wHet, not_or.mp (by simpa [mem_union] using hnot)]
      rw [sum_congr rfl this, sum_const, smul_eq_mul]
    have hcard : A.card + B.card + (univ \ (A ∪ B)).card = n := by
      have hu : (A ∪ B).card = A.card + B.card := card_union_of_disjoint hdisj
      have hs : (univ \ (A ∪ B)).card + (A ∪ B).card = n := by
        simpa [Fintype.card_fin] using card_sdiff_add_card_eq_card (subset_univ (A ∪ B))
      omega
    rw [hsplit, hA, hB, hR]
    have hAhi : A.card * wHi = A.card * W₀ + A.card * (wHi - W₀) := by
      rw [← Nat.mul_add, Nat.add_sub_of_le hhi]
    have hBlo : B.card * wLo + B.card * (W₀ - wLo) = B.card * W₀ := by
      rw [← Nat.mul_add, Nat.add_sub_of_le hlo]
    have htot : (A.card + B.card + (univ \ (A ∪ B)).card) * W₀ = n * W₀ := by rw [hcard]
    zify [hlo, hhi] at hbal hAhi hBlo htot ⊢
    linarith
  constructor
  · rw [affine_window_conservation.1, hsumW]
    unfold swa; ring
  · have hdiff : ∑ i : Fin n, c i W₀ - ∑ i : Fin n, c i (wHet i) =
        ∑ i : Fin n, (c i W₀ - c i (wHet i)) := by rw [sum_sub_distrib]
    have hpart : ∑ i : Fin n, (c i W₀ - c i (wHet i)) =
        (∑ i ∈ A, (c i W₀ - c i wHi)) - (∑ j ∈ B, (c j wLo - c j W₀)) := by
      have h1 : ∑ i : Fin n, (c i W₀ - c i (wHet i)) =
          (∑ i ∈ A, (c i W₀ - c i (wHet i))) + (∑ j ∈ B, (c j W₀ - c j (wHet j))) +
            ∑ k ∈ univ \ (A ∪ B), (c k W₀ - c k (wHet k)) := by
        rw [← sum_union hdisj, add_comm, sum_sdiff (subset_univ (A ∪ B))]
      have hA' : ∑ i ∈ A, (c i W₀ - c i (wHet i)) = ∑ i ∈ A, (c i W₀ - c i wHi) :=
        sum_congr rfl fun i hi => by simp [wHet, hi]
      have hB' : ∑ j ∈ B, (c j W₀ - c j (wHet j)) = -(∑ j ∈ B, (c j wLo - c j W₀)) := by
        rw [← sum_neg_distrib]
        refine sum_congr rfl fun j hj => ?_
        have hnotA : j ∉ A := Finset.disjoint_right.mp hdisj hj
        simp [wHet, hnotA, hj]
      have hR' : ∑ k ∈ univ \ (A ∪ B), (c k W₀ - c k (wHet k)) = 0 := by
        refine sum_eq_zero fun k hk => ?_
        have hnot : k ∉ A ∪ B := (mem_sdiff.mp hk).2
        simp [wHet, not_or.mp (by simpa [mem_union] using hnot)]
      rw [h1, hA', hB', hR']
      ring
    have hAg : (A.card : ℝ) * gMin ≤ ∑ i ∈ A, (c i W₀ - c i wHi) := by
      simpa [sum_const, nsmul_eq_mul] using sum_le_sum hg
    have hBp : ∑ j ∈ B, (c j wLo - c j W₀) ≤ (B.card : ℝ) * pMax := by
      simpa [sum_const, nsmul_eq_mul] using sum_le_sum hp
    linarith

/-! ## §2. Exact `ρ`-Weighted Output Decomposition, Cumulant Log-Z Deficit & Calibration -/

/-- Exact logistic sigmoid `σ(u) = (1 + exp(-u))⁻¹` used to mix local and remote attention branches
via `ρ = σ(l_rem - l_loc)`. -/
def sigmoid (u : ℝ) : ℝ := (1 + Real.exp (-u))⁻¹

/-- Helper: exact derivative and `(0, 1)` range of `sigmoid`. -/
theorem hasDerivAt_sigmoid (u : ℝ) :
    HasDerivAt sigmoid (sigmoid u * (1 - sigmoid u)) u := by
  have hden : 0 < 1 + Real.exp (-u) := by positivity
  have h1 : HasDerivAt (fun x : ℝ => 1 + Real.exp (-x)) (-Real.exp (-u)) u := by
    have hneg : HasDerivAt (fun x : ℝ => -x) (-1) u := hasDerivAt_neg u
    have hexp : HasDerivAt (fun x : ℝ => Real.exp (-x)) (Real.exp (-u) * (-1)) u :=
      (Real.hasDerivAt_exp (-u)).comp u hneg
    simpa using hexp.const_add (1 : ℝ)
  have hinv := h1.inv (ne_of_gt hden)
  have hfun : sigmoid = (fun x : ℝ => 1 + Real.exp (-x))⁻¹ := rfl
  rw [hfun]
  convert hinv using 1
  dsimp only [Pi.inv_apply]
  field_simp [ne_of_gt hden]
  ring

/-- `DHI03a`: Exact `1/4`-Lipschitz continuity of the logistic sigmoid `|sigmoid u - sigmoid v| ≤
(1 / 4) * |u - v|` on all of `ℝ`. -/
theorem sigmoid_lipschitz (u v : ℝ) : |sigmoid u - sigmoid v| ≤ (1 / 4 : ℝ) * |u - v| := by
  have hbound : ∀ x ∈ (Set.univ : Set ℝ), ‖sigmoid x * (1 - sigmoid x)‖ ≤ (1 / 4 : ℝ) := by
    intro x _
    have hexp : 0 < Real.exp (-x) := Real.exp_pos (-x)
    have hden : 0 < 1 + Real.exp (-x) := by linarith
    have hs0 : 0 < sigmoid x := by unfold sigmoid; positivity
    have hs1 : sigmoid x < 1 := by
      unfold sigmoid
      rw [inv_lt_one_iff₀]
      right; linarith
    have hnn : 0 ≤ sigmoid x * (1 - sigmoid x) := by nlinarith
    rw [Real.norm_of_nonneg hnn]
    nlinarith [sq_nonneg (sigmoid x - 1 / 2)]
  have hlip := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (f := sigmoid) (f' := fun x => sigmoid x * (1 - sigmoid x))
    (fun x _ => (hasDerivAt_sigmoid x).hasDerivWithinAt)
    hbound convex_univ (Set.mem_univ v) (Set.mem_univ u)
  simpa only [Real.norm_eq_abs] using hlip

/-- Exact `ρ`-weighted combined attention output decomposition and `1/4`-Lipschitz log-Z error
certificate in Hub hidden space `RVec H.d` (both Pi norm `‖·‖` matching `DHR04` and Euclidean
squared MSE `normSq` matching `DHI06`). -/
def OutputWeightedLaw (H : HubSpec) : Prop :=
  ∀ (yLoc rTrue rHat : RVec H.d) (lLoc lRem lHat : ℝ),
    let ρ := sigmoid (lRem - lLoc)
    let ρHat := sigmoid (lHat - lLoc)
    let yTrue := (1 - ρ) • yLoc + ρ • rTrue
    let yComb := (1 - ρHat) • yLoc + ρHat • rHat
    (yTrue - yComb = ρ • (rTrue - rHat) + (ρ - ρHat) • (rHat - yLoc)) ∧
    (yTrue - yComb = ρHat • (rTrue - rHat) + (ρ - ρHat) • (rTrue - yLoc)) ∧
    (‖yTrue - yComb‖ ≤ |ρ| * ‖rTrue - rHat‖ + (1 / 4 : ℝ) * |lRem - lHat| * ‖rHat - yLoc‖) ∧
    (normSq (yTrue - yComb) ≤
      2 * ρ ^ 2 * normSq (rTrue - rHat) + (1 / 8 : ℝ) * (lRem - lHat) ^ 2 * normSq (rHat - yLoc))

/-- `DHI03`: Exact `ρ`-weighted combined output decomposition and exact-real `1/4`-Lipschitz log-Z
error bounds in `RVec H.d` (both Pi norm `‖·‖` and Euclidean squared MSE `normSq`), proving that
true output error weights remote value error by `ρ` (MSE by `ρ²`) and remote log-partition error by
`(1 / 4) * ‖rHat - yLoc‖` (MSE by `(1 / 8) * normSq (rHat - yLoc)`). -/
theorem output_weighted_decomp (H : HubSpec) : OutputWeightedLaw H := by
  intro yLoc rTrue rHat lLoc lRem lHat ρ ρHat yTrue yComb
  have h1 : yTrue - yComb = ρ • (rTrue - rHat) + (ρ - ρHat) • (rHat - yLoc) := by
    ext j; simp [yTrue, yComb]; ring
  have h2 : yTrue - yComb = ρHat • (rTrue - rHat) + (ρ - ρHat) • (rTrue - yLoc) := by
    ext j; simp [yTrue, yComb]; ring
  have hsig : |ρ - ρHat| ≤ (1 / 4 : ℝ) * |lRem - lHat| := by
    have hsub : (lRem - lLoc) - (lHat - lLoc) = lRem - lHat := by ring
    simpa only [ρ, ρHat, hsub] using sigmoid_lipschitz (lRem - lLoc) (lHat - lLoc)
  refine ⟨h1, h2, ?_, ?_⟩
  · have htri : ‖yTrue - yComb‖ ≤ |ρ| * ‖rTrue - rHat‖ + |ρ - ρHat| * ‖rHat - yLoc‖ := by
      rw [h1]
      calc ‖ρ • (rTrue - rHat) + (ρ - ρHat) • (rHat - yLoc)‖
          ≤ ‖ρ • (rTrue - rHat)‖ + ‖(ρ - ρHat) • (rHat - yLoc)‖ := norm_add_le _ _
        _ = |ρ| * ‖rTrue - rHat‖ + |ρ - ρHat| * ‖rHat - yLoc‖ := by
            simp only [norm_smul, Real.norm_eq_abs]
    have hmul : |ρ - ρHat| * ‖rHat - yLoc‖ ≤ (1 / 4 : ℝ) * |lRem - lHat| * ‖rHat - yLoc‖ :=
      mul_le_mul_of_nonneg_right hsig (norm_nonneg _)
    linarith
  · have hsq_sig : (ρ - ρHat) ^ 2 ≤ (1 / 16 : ℝ) * (lRem - lHat) ^ 2 := by
      have hsq : |ρ - ρHat| ^ 2 ≤ ((1 / 4 : ℝ) * |lRem - lHat|) ^ 2 :=
        pow_le_pow_left₀ (abs_nonneg _) hsig 2
      have h1' : |ρ - ρHat| ^ 2 = (ρ - ρHat) ^ 2 := sq_abs _
      have h2' : ((1 / 4 : ℝ) * |lRem - lHat|) ^ 2 = (1 / 16 : ℝ) * (lRem - lHat) ^ 2 := by
        rw [mul_pow, sq_abs]; norm_num
      linarith
    have hpt : ∀ j : Fin H.d, (yTrue j - yComb j) ^ 2 ≤
        2 * ρ ^ 2 * (rTrue j - rHat j) ^ 2 +
          2 * (ρ - ρHat) ^ 2 * (rHat j - yLoc j) ^ 2 := by
      intro j
      have hjeq : yTrue j - yComb j = ρ * (rTrue j - rHat j) + (ρ - ρHat) * (rHat j - yLoc j) := by
        have := congr_fun h1 j
        simpa using this
      rw [hjeq]
      nlinarith [sq_nonneg (ρ * (rTrue j - rHat j) - (ρ - ρHat) * (rHat j - yLoc j))]
    have hsum_le : normSq (yTrue - yComb) ≤
        2 * ρ ^ 2 * normSq (rTrue - rHat) + 2 * (ρ - ρHat) ^ 2 * normSq (rHat - yLoc) := by
      unfold normSq
      have hstep := sum_le_sum fun j (_ : j ∈ (univ : Finset (Fin H.d))) => hpt j
      simpa only [Pi.sub_apply, sum_add_distrib, ← mul_sum] using hstep
    have hns_nn : 0 ≤ normSq (rHat - yLoc) := sum_nonneg fun _ _ => sq_nonneg _
    nlinarith

/-- Helper: exact quadratic lower bound `1 + x + exp(-M)/2 * x² ≤ exp x` for all `M ≥ 0` and
`x ≥ -M`. -/
theorem exp_ge_quad_lower (M x : ℝ) (hM : 0 ≤ M) (hx : -M ≤ x) :
    1 + x + Real.exp (-M) / 2 * x ^ 2 ≤ Real.exp x := by
  let f : ℝ → ℝ := fun t => Real.exp t - (1 + t + Real.exp (-M) / 2 * t ^ 2)
  let g : ℝ → ℝ := fun t => Real.exp t - (1 + Real.exp (-M) * t)
  have hf_deriv : ∀ t, HasDerivAt f (g t) t := by
    intro t
    have h1 : HasDerivAt (fun u : ℝ => 1 + u + Real.exp (-M) / 2 * u ^ 2)
        (1 + Real.exp (-M) * t) t := by
      have ha : HasDerivAt (fun u : ℝ => (1 : ℝ) + u) 1 t := by
        simpa using (hasDerivAt_id t).const_add (1 : ℝ)
      have hb : HasDerivAt (fun u : ℝ => Real.exp (-M) / 2 * u ^ 2)
          (Real.exp (-M) / 2 * (2 * t)) t := by
        simpa using ((hasDerivAt_pow 2 t).const_mul (Real.exp (-M) / 2))
      convert ha.add hb using 1; ring
    exact (Real.hasDerivAt_exp t).sub h1
  have hg_deriv : ∀ t, HasDerivAt g (Real.exp t - Real.exp (-M)) t := by
    intro t
    have h1 : HasDerivAt (fun u : ℝ => 1 + Real.exp (-M) * u) (Real.exp (-M)) t := by
      simpa using ((hasDerivAt_id t).const_mul (Real.exp (-M))).const_add (1 : ℝ)
    exact (Real.hasDerivAt_exp t).sub h1
  have hg_mono : MonotoneOn g (Set.Ici (-M)) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici (-M)) ?_ ?_ ?_
    · exact Continuous.continuousOn (by continuity)
    · exact fun t _ => (hg_deriv t).differentiableAt.differentiableWithinAt
    · intro t ht
      rw [(hg_deriv t).deriv]
      have ht' : -M ≤ t := le_of_lt (by simpa [interior_Ici] using ht)
      exact sub_nonneg.mpr (Real.exp_le_exp.mpr ht')
  have hg0 : g 0 = 0 := by simp [g]
  have hf0 : f 0 = 0 := by simp [f]
  have hge : 0 ≤ f x := by
    rcases le_total 0 x with h0x | hx0
    · have hf_mono : MonotoneOn f (Set.Ici (0 : ℝ)) := by
        refine monotoneOn_of_deriv_nonneg (convex_Ici 0) ?_ ?_ ?_
        · exact Continuous.continuousOn (by continuity)
        · exact fun t _ => (hf_deriv t).differentiableAt.differentiableWithinAt
        · intro t ht
          rw [(hf_deriv t).deriv]
          have ht0 : 0 ≤ t := le_of_lt (by simpa [interior_Ici] using ht)
          have hmem0 : (0 : ℝ) ∈ Set.Ici (-M) := by simp; linarith
          have hmemt : t ∈ Set.Ici (-M) := by simp; linarith
          linarith [hg_mono hmem0 hmemt ht0]
      linarith [hf_mono (show (0 : ℝ) ∈ Set.Ici (0 : ℝ) from by simp) h0x h0x]
    · have hf_anti : AntitoneOn f (Set.Icc (-M) 0) := by
        refine antitoneOn_of_deriv_nonpos (convex_Icc (-M) 0) ?_ ?_ ?_
        · exact Continuous.continuousOn (by continuity)
        · exact fun t _ => (hf_deriv t).differentiableAt.differentiableWithinAt
        · intro t ht
          rw [(hf_deriv t).deriv]
          have hI : -M < t ∧ t < 0 := by simpa [interior_Icc] using ht
          have hmem0 : (0 : ℝ) ∈ Set.Ici (-M) := by simp; linarith
          have hmemt : t ∈ Set.Ici (-M) := by simp; linarith
          linarith [hg_mono hmemt hmem0 hI.2.le]
      have hmemx : x ∈ Set.Icc (-M) 0 := ⟨hx, hx0⟩
      have hmem0 : (0 : ℝ) ∈ Set.Icc (-M) 0 := ⟨by linarith, le_rfl⟩
      linarith [hf_anti hmemx hmem0 hx0]
  linarith [show f x = Real.exp x - (1 + x + Real.exp (-M) / 2 * x ^ 2) from rfl]

/-- Quantitative quadratic-cumulant Jensen deficit specification proving linear 1st-order
`log W + μ` systematically underestimates `log (∑ w_i exp(a_i))` by at least
`log (1 + exp(-M) / 2 * Var_w(a))`. -/
def JensenCumulantLaw : Prop :=
  ∀ (n : ℕ) (w a : Fin n → ℝ) (M : ℝ),
    0 ≤ M → (∀ i, 0 ≤ w i) → 0 < ∑ i, w i →
    let W := ∑ i, w i
    let μ := (∑ i, w i * a i) / W
    let var := (∑ i, w i * (a i - μ) ^ 2) / W
    let Z := ∑ i, w i * Real.exp (a i)
    (∀ i, -M ≤ a i - μ) →
    Real.log (1 + Real.exp (-M) / 2 * var) ≤ Real.log Z - (Real.log W + μ) ∧
    Real.log W + μ ≤ Real.log Z ∧
    (0 < var → Real.log W + μ < Real.log Z)

/-- `DHI04`: Exact-real quantitative quadratic-cumulant Jensen lower bound for remote softmax
log-partition approximation: proves `log (1 + exp(-M) / 2 * Var_w(a)) ≤ log Z - (log W + μ)` and
strict underestimation whenever `0 < Var_w(a)`. -/
theorem jensen_cumulant_gap : JensenCumulantLaw := by
  intro n w a M hM hw hW W μ var Z hlow
  have hvar_nn : 0 ≤ var := by
    unfold var
    exact div_nonneg (sum_nonneg fun i _ => mul_nonneg (hw i) (sq_nonneg _)) hW.le
  have hZ_pos : 0 < Z := by
    have hex : ∃ i : Fin n, 0 < w i := by
      by_contra h
      push Not at h
      have hle : ∑ i : Fin n, w i ≤ 0 := sum_nonpos fun i _ => h i
      linarith
    obtain ⟨i₀, hi₀⟩ := hex
    have hterm : 0 < w i₀ * Real.exp (a i₀) := mul_pos hi₀ (Real.exp_pos _)
    have hle : w i₀ * Real.exp (a i₀) ≤ ∑ i : Fin n, w i * Real.exp (a i) :=
      single_le_sum (fun i _ => mul_nonneg (hw i) (Real.exp_pos _).le) (mem_univ i₀)
    linarith
  have hmean0 : ∑ i : Fin n, w i * (a i - μ) = 0 := by
    have : ∑ i : Fin n, w i * (a i - μ) = (∑ i : Fin n, w i * a i) - (∑ i : Fin n, w i) * μ := by
      simp_rw [mul_sub, sum_sub_distrib, ← sum_mul]
    rw [this]
    unfold μ W
    field_simp [ne_of_gt hW]
    ring
  have hquad : ∑ i : Fin n, w i * (1 + (a i - μ) + Real.exp (-M) / 2 * (a i - μ) ^ 2) ≤
      ∑ i : Fin n, w i * Real.exp (a i - μ) :=
    sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (exp_ge_quad_lower M (a i - μ) hM (hlow i)) (hw i)
  have hlhs : ∑ i : Fin n, w i * (1 + (a i - μ) + Real.exp (-M) / 2 * (a i - μ) ^ 2) =
      W * (1 + Real.exp (-M) / 2 * var) := by
    have h1 : ∀ i : Fin n, w i * (1 + (a i - μ) + Real.exp (-M) / 2 * (a i - μ) ^ 2) =
        w i + w i * (a i - μ) + (Real.exp (-M) / 2) * (w i * (a i - μ) ^ 2) := fun i => by ring
    simp_rw [h1, sum_add_distrib, ← mul_sum, hmean0]
    unfold var W
    field_simp [ne_of_gt hW]
    ring
  have hrhs : ∑ i : Fin n, w i * Real.exp (a i - μ) = Z / Real.exp μ := by
    have h1 : ∀ i : Fin n, w i * Real.exp (a i - μ) = (w i * Real.exp (a i)) / Real.exp μ := by
      intro i; rw [Real.exp_sub]; ring
    simp_rw [h1, ← sum_div]
    rfl
  have hratio : 1 + Real.exp (-M) / 2 * var ≤ Z / (W * Real.exp μ) := by
    rw [hlhs, hrhs] at hquad
    rw [le_div_iff₀ (mul_pos hW (Real.exp_pos μ))]
    have hmul : W * (1 + Real.exp (-M) / 2 * var) * Real.exp μ ≤ Z := by
      have := (le_div_iff₀ (Real.exp_pos μ)).mp hquad
      linarith
    linarith
  have harg_pos : 0 < 1 + Real.exp (-M) / 2 * var := by positivity
  have hlog : Real.log (1 + Real.exp (-M) / 2 * var) ≤ Real.log (Z / (W * Real.exp μ)) :=
    Real.log_le_log harg_pos hratio
  have hlog_eq : Real.log (Z / (W * Real.exp μ)) = Real.log Z - (Real.log W + μ) := by
    rw [Real.log_div (ne_of_gt hZ_pos) (ne_of_gt (mul_pos hW (Real.exp_pos μ))),
      Real.log_mul (ne_of_gt hW) (ne_of_gt (Real.exp_pos μ)), Real.log_exp]
  rw [hlog_eq] at hlog
  have hterm_nn : 0 ≤ Real.exp (-M) / 2 * var :=
    mul_nonneg (div_nonneg (Real.exp_pos (-M)).le (by norm_num)) hvar_nn
  have hlog_nn : 0 ≤ Real.log (1 + Real.exp (-M) / 2 * var) :=
    Real.log_nonneg (by linarith)
  refine ⟨hlog, by linarith, fun hv => ?_⟩
  have hlog_pos : 0 < Real.log (1 + Real.exp (-M) / 2 * var) := by
    apply Real.log_pos
    have : 0 < Real.exp (-M) / 2 * var := mul_pos (div_pos (Real.exp_pos (-M)) (by norm_num)) hv
    linarith
  linarith

/-- Exact weighted key-variance trace identity in `RVec H.d`, certifying the 4-byte running scalar
statistic `τ = ∑ w_i ‖k_i‖²`. -/
def TraceVarianceLaw (H : HubSpec) : Prop :=
  ∀ (n : ℕ) (w : Fin n → ℝ) (k : Fin n → RVec H.d),
    (∀ i, 0 ≤ w i) → 0 < ∑ i, w i →
    let W := ∑ i, w i
    let kBar : RVec H.d := fun j => (∑ i, w i * k i j) / W
    let τ := ∑ i, w i * normSq (k i)
    (∑ i, w i * normSq (k i - kBar)) / W = τ / W - normSq kBar ∧
    0 ≤ τ / W - normSq kBar

/-- `DHI05`: Exact weighted trace-variance identity in Hub key space `RVec H.d`: proves that the
4-byte scalar statistic `τ = ∑ w_i ‖k_i‖²` together with the already-maintained weighted key mean
`kBar` yields exact non-negative remote key trace variance `(∑ w_i ‖k_i - kBar‖²) / W = τ / W -
‖kBar‖² ≥ 0`. -/
theorem trace_variance_identity (H : HubSpec) : TraceVarianceLaw H := by
  intro n w k hw hW W kBar τ
  have hid : (∑ i : Fin n, w i * normSq (k i - kBar)) / W = τ / W - normSq kBar := by
    have hcoord : ∀ j : Fin H.d,
        ∑ i : Fin n, w i * (k i j - kBar j) ^ 2 =
          (∑ i : Fin n, w i * (k i j) ^ 2) - W * (kBar j) ^ 2 := by
      intro j
      have hexp : ∀ i : Fin n, w i * (k i j - kBar j) ^ 2 =
          w i * (k i j) ^ 2 - 2 * kBar j * (w i * k i j) + w i * (kBar j) ^ 2 := fun i => by ring
      simp_rw [hexp, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_mul]
      have hkb : ∑ i : Fin n, w i * k i j = W * kBar j := by
        unfold kBar W; field_simp [ne_of_gt hW]
      rw [hkb]
      ring
    have htot : ∑ i : Fin n, w i * normSq (k i - kBar) = τ - W * normSq kBar := by
      unfold normSq τ
      simp_rw [Pi.sub_apply, mul_sum]
      rw [sum_comm]
      simp_rw [hcoord, sum_sub_distrib, ← mul_sum]
      congr 1
      rw [sum_comm]
      simp_rw [← mul_sum]
      rfl
    rw [htot, sub_div, mul_div_cancel_left₀ _ (ne_of_gt hW)]
  have hnn : 0 ≤ (∑ i : Fin n, w i * normSq (k i - kBar)) / W := by
    refine div_nonneg (sum_nonneg fun i _ => mul_nonneg (hw i) ?_) hW.le
    exact sum_nonneg fun j _ => sq_nonneg _
  exact ⟨hid, hid ▸ hnn⟩

/-- Exact `ρ²`-weighted output-aligned scalar calibration optimality specification in `RVec H.d`. -/
def WeightedOLSLaw (H : HubSpec) : Prop :=
  ∀ (n : ℕ) (ω : Fin n → ℝ) (y g : Fin n → RVec H.d),
    let D := ∑ t, ω t * normSq (g t)
    let N := ∑ t, ω t * dot (g t) (y t)
    let L : ℝ → ℝ := fun s => ∑ t, ω t * normSq (y t - s • g t)
    0 < D →
    let sOpt := N / D
    (∀ s : ℝ, L s = L sOpt + D * (s - sOpt) ^ 2) ∧
    (∀ s : ℝ, s ≠ sOpt → L sOpt < L s)

/-- `DHI06`: Exact Pythagorean optimality of `ρ²`-weighted output-aligned scalar calibration in
`RVec H.d`: proves `L_ω(s) = L_ω(sOpt) + D * (s - sOpt)²` for all `s`, certifying strict MSE
dominance `L_ω(sOpt) < L_ω(s)` over any mismatched slope `s ≠ sOpt` (such as unweighted OLS). -/
theorem weighted_ols_optimality (H : HubSpec) : WeightedOLSLaw H := by
  intro n ω y g D N L hD sOpt
  have hquad : ∀ s : ℝ, L s = (∑ t, ω t * normSq (y t)) - 2 * N * s + D * s ^ 2 := by
    intro s
    have hpt : ∀ t : Fin n, ω t * normSq (y t - s • g t) =
        ω t * normSq (y t) - 2 * s * (ω t * dot (g t) (y t)) + s ^ 2 * (ω t * normSq (g t)) := by
      intro t
      unfold normSq dot
      have hinner : ∀ j : Fin H.d, (y t j - s * g t j) ^ 2 =
          (y t j) ^ 2 - 2 * s * (g t j * y t j) + s ^ 2 * (g t j) ^ 2 := fun j => by ring
      simp_rw [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, hinner, sum_add_distrib, sum_sub_distrib,
        ← mul_sum]
      ring
    unfold L D N
    simp_rw [hpt, sum_add_distrib, sum_sub_distrib, ← mul_sum]
    ring
  have hpyth : ∀ s : ℝ, L s = L sOpt + D * (s - sOpt) ^ 2 := by
    intro s
    rw [hquad s, hquad sOpt]
    have hN : N = D * sOpt := by unfold sOpt; field_simp [ne_of_gt hD]
    rw [hN]; ring
  refine ⟨hpyth, fun s hne => ?_⟩
  have hpos : 0 < D * (s - sOpt) ^ 2 := mul_pos hD (sq_pos_of_ne_zero (sub_ne_zero.mpr hne))
  linarith [hpyth s]

/-! ## §3. Pairwise-Interaction Swap Dominance & Two-Stage Cross-Layer Drift Contraction -/

/-- Exact 1-for-1 equal-cardinality quadratic pairwise-interaction swap specification. -/
def PairwiseSwapLaw : Prop :=
  ∀ (n : ℕ) (c : Fin n → ℝ) (I : Fin n → Fin n → ℝ) (C : Finset (Fin n)) (a b : Fin n),
    (∀ i j, I i j = I j i) → (∀ i, I i i = 0) →
    a ∈ C → b ∉ C →
    let Q : Finset (Fin n) → ℝ := fun S => (∑ i ∈ S, c i) + (1 / 2 : ℝ) * ∑ i ∈ S, ∑ j ∈ S, I i j
    let C' := insert b (C.erase a)
    C'.card = C.card ∧
    Q C - Q C' = (c a - c b) + (∑ k ∈ C.erase a, I a k) - ∑ k ∈ C.erase a, I b k ∧
    (c b - c a < (∑ k ∈ C.erase a, I a k) - ∑ k ∈ C.erase a, I b k → Q C' < Q C)

/-- `DHI07`: Exact 1-for-1 equal-budget pairwise-interaction swap identity and strict dominance
theorem: proves `C'.card = C.card`, exact quadratic gain `Q(C) - Q(C') = (c a - c b) +
∑_{k ∈ C \ {a}} I(a, k) - ∑_{k ∈ C \ {a}} I(b, k)`, and strict improvement `Q(C') < Q(C)` even
when linear selection prefers retaining `b` over `a` (`c a < c b`). -/
theorem pairwise_swap_dominance : PairwiseSwapLaw := by
  intro n c I C a b hsym hdiag ha hb Q C'
  have hb_er : b ∉ C.erase a := fun h => hb (mem_of_mem_erase h)
  have ha_er : a ∉ C.erase a := notMem_erase a C
  have hcard : C'.card = C.card := by
    unfold C'
    rw [card_insert_of_notMem hb_er, card_erase_add_one ha]
  have hquad_ins : ∀ (S : Finset (Fin n)) (x : Fin n), x ∉ S →
      (∑ i ∈ insert x S, ∑ j ∈ insert x S, I i j) =
        (∑ i ∈ S, ∑ j ∈ S, I i j) + 2 * ∑ k ∈ S, I x k := by
    intro S x hx
    rw [sum_insert hx]
    have hinner : ∑ i ∈ S, ∑ j ∈ insert x S, I i j =
        (∑ i ∈ S, I i x) + ∑ i ∈ S, ∑ j ∈ S, I i j := by
      simp_rw [sum_insert hx, sum_add_distrib]
    have hrow : ∑ j ∈ insert x S, I x j = ∑ k ∈ S, I x k := by
      rw [sum_insert hx, hdiag x, zero_add]
    have hcol : ∑ i ∈ S, I i x = ∑ k ∈ S, I x k := sum_congr rfl fun k _ => hsym k x
    rw [hrow, hinner, hcol]
    ring
  have hQC : Q C = Q (C.erase a) + c a + ∑ k ∈ C.erase a, I a k := by
    have hCeq : C = insert a (C.erase a) := (insert_erase ha).symm
    conv_lhs => rw [hCeq]
    unfold Q
    rw [sum_insert ha_er, hquad_ins (C.erase a) a ha_er]
    ring
  have hQC' : Q C' = Q (C.erase a) + c b + ∑ k ∈ C.erase a, I b k := by
    unfold Q C'
    rw [sum_insert hb_er, hquad_ins (C.erase a) b hb_er]
    ring
  have hdiff : Q C - Q C' = (c a - c b) + (∑ k ∈ C.erase a, I a k) - ∑ k ∈ C.erase a, I b k := by
    linarith
  exact ⟨hcard, hdiff, fun h => by linarith⟩

/-- Joint two-stage sequential `W_o + W_down` outgoing-drift contraction, depth-`H.ops.length`
geometric drift compounding contraction, and composed zero-leakage protected-subspace invariance on
Hub hidden space `H.d`. -/
def SequentialCompoundLaw (H : HubSpec) : Prop :=
  (∀ (N a₁ a₂ : ℕ) (X₁ : Rect N a₁) (X₂ : Rect N a₂)
    (E₁ D₁ E₂ : Rect N H.d) (W₁ Z₁ : Rect H.d a₁) (W₂ Z₂ : Rect H.d a₂) (μ₁ μ₂ : ℝ),
    0 < μ₁ → 0 < μ₂ →
    (X₁.transpose * X₁ + μ₁ • 1) * (Z₁ - W₁).transpose =
      X₁.transpose * ((E₁ + D₁) - X₁ * W₁.transpose) → Z₁ ≠ W₁ →
    let Dmid := (E₁ + D₁) - X₁ * Z₁.transpose
    (X₂.transpose * X₂ + μ₂ • 1) * (Z₂ - W₂).transpose =
      X₂.transpose * ((E₂ + Dmid) - X₂ * W₂.transpose) → Z₂ ≠ W₂ →
    frobSqRect Dmid < frobSqRect ((E₁ + D₁) - X₁ * W₁.transpose) ∧
    frobSqRect ((E₂ + Dmid) - X₂ * Z₂.transpose) <
      frobSqRect ((E₂ + Dmid) - X₂ * W₂.transpose)) ∧
  (∀ (γ ρ e D₀ : ℝ) (D : ℕ → ℝ),
    0 ≤ γ → 0 ≤ ρ → ρ < 1 → 0 ≤ e → 0 ≤ D₀ →
    D 0 ≤ D₀ → (∀ l, D (l + 1) ≤ ρ * (γ * D l + e)) →
    let k := H.ops.length
    let Du : ℕ → ℝ := fun m => γ ^ m * D₀ + e * ∑ j ∈ range m, γ ^ j
    D k ≤ (ρ * γ) ^ k * D₀ + (ρ * e) * ∑ j ∈ range k, (ρ * γ) ^ j ∧
    (0 < e → 0 < k → D k < Du k) ∧
    (ρ * γ < 1 → D k ≤ D₀ + (ρ * e) / (1 - ρ * γ))) ∧
  (∀ (m₁ m₂ k : ℕ) (B : Rect k H.d) (P : Rect H.d H.d) (Uo : Rect H.d m₁) (Ud : Rect H.d m₂)
    (a : RVec m₁) (x : RVec m₂),
    B * P = 0 →
    B.mulVec ((P * Uo).mulVec a + (P * Ud).mulVec x) = 0)

/-- `DHI08`–`DHI10`: Combined Unified Hub-space proof of two-stage sequential `W_o + W_down`
outgoing-drift contraction (`DHI08`), exact `H.ops.length`-layer geometric compounding contraction
with strict dominance and uniform depth ceiling (`DHI09`), and composed zero-leakage protected-
subspace invariance (`DHI10`). -/
theorem sequential_compound (H : HubSpec) : SequentialCompoundLaw H := by
  refine ⟨?_, ?_, ?_⟩
  · intro N a₁ a₂ X₁ X₂ E₁ D₁ E₂ W₁ Z₁ W₂ Z₂ μ₁ μ₂ hμ₁ hμ₂ he₁ hz₁ Dmid he₂ hz₂
    exact ⟨(ridge_outgoing_drift_contraction X₁ E₁ D₁ W₁ Z₁ μ₁ hμ₁ he₁ hz₁).2,
      (ridge_outgoing_drift_contraction X₂ E₂ Dmid W₂ Z₂ μ₂ hμ₂ he₂ hz₂).2⟩
  · intro γ ρ e D₀ D hγ hρ hρ1 he hD0 h0 hstep k Du
    have hind : ∀ m : ℕ, D m ≤ (ρ * γ) ^ m * D₀ + (ρ * e) * ∑ j ∈ range m, (ρ * γ) ^ j := by
      intro m
      induction m with
      | zero => simpa using h0
      | succ m ih =>
        have h1 : D (m + 1) ≤ ρ * (γ * ((ρ * γ) ^ m * D₀ +
            (ρ * e) * ∑ j ∈ range m, (ρ * γ) ^ j) + e) := by
          have hmul : γ * D m ≤ γ * ((ρ * γ) ^ m * D₀ + (ρ * e) * ∑ j ∈ range m, (ρ * γ) ^ j) :=
            mul_le_mul_of_nonneg_left ih hγ
          have hadd : γ * D m + e ≤ γ * ((ρ * γ) ^ m * D₀ +
              (ρ * e) * ∑ j ∈ range m, (ρ * γ) ^ j) + e := by linarith
          exact (hstep m).trans (mul_le_mul_of_nonneg_left hadd hρ)
        have h2 : ρ * (γ * ((ρ * γ) ^ m * D₀ + (ρ * e) * ∑ j ∈ range m, (ρ * γ) ^ j) + e) =
            (ρ * γ) ^ (m + 1) * D₀ + (ρ * e) * ∑ j ∈ range (m + 1), (ρ * γ) ^ j := by
          rw [sum_range_succ']
          simp only [pow_zero, pow_succ', ← mul_sum]
          ring
        linarith
    have hDk := hind k
    refine ⟨hDk, ?_, ?_⟩
    · intro hepos hkpos
      have hpow : (ρ * γ) ^ k ≤ γ ^ k := by
        rw [mul_pow]
        have hρk : ρ ^ k ≤ 1 := pow_le_one₀ hρ hρ1.le
        have hγk : 0 ≤ γ ^ k := pow_nonneg hγ k
        nlinarith
      have hsum_le : ∑ j ∈ range k, (ρ * γ) ^ j ≤ ∑ j ∈ range k, γ ^ j := by
        refine sum_le_sum fun j _ => ?_
        rw [mul_pow]
        have hρj : ρ ^ j ≤ 1 := pow_le_one₀ hρ hρ1.le
        have hγj : 0 ≤ γ ^ j := pow_nonneg hγ j
        nlinarith
      have hsum_pos : 0 < ∑ j ∈ range k, γ ^ j := by
        have h0in : 0 ∈ range k := mem_range.mpr hkpos
        have hle : γ ^ 0 ≤ ∑ j ∈ range k, γ ^ j :=
          single_le_sum (fun j _ => pow_nonneg hγ j) h0in
        simp only [pow_zero] at hle
        linarith
      have hterm1 : (ρ * γ) ^ k * D₀ ≤ γ ^ k * D₀ := mul_le_mul_of_nonneg_right hpow hD0
      have hterm2 : (ρ * e) * ∑ j ∈ range k, (ρ * γ) ^ j < e * ∑ j ∈ range k, γ ^ j := by
        have h1 : (ρ * e) * ∑ j ∈ range k, (ρ * γ) ^ j ≤ (ρ * e) * ∑ j ∈ range k, γ ^ j :=
          mul_le_mul_of_nonneg_left hsum_le (mul_nonneg hρ he)
        have h2 : (ρ * e) * ∑ j ∈ range k, γ ^ j < e * ∑ j ∈ range k, γ ^ j := by
          have : ρ * e < e := by nlinarith
          exact mul_lt_mul_of_pos_right this hsum_pos
        linarith
      unfold Du
      linarith
    · intro hrg1
      have hrg_nn : 0 ≤ ρ * γ := mul_nonneg hρ hγ
      have hpow1 : (ρ * γ) ^ k ≤ 1 := pow_le_one₀ hrg_nn hrg1.le
      have hgeo : ∑ j ∈ range k, (ρ * γ) ^ j = (1 - (ρ * γ) ^ k) / (1 - ρ * γ) := by
        have hne : ρ * γ ≠ 1 := ne_of_lt hrg1
        have h := geom_sum_eq hne k
        have hflip : ((ρ * γ) ^ k - 1) / (ρ * γ - 1) = (1 - (ρ * γ) ^ k) / (1 - ρ * γ) := by
          field_simp [sub_ne_zero.mpr hne, sub_ne_zero.mpr hne.symm]; ring
        linarith
      have hgeo_le : ∑ j ∈ range k, (ρ * γ) ^ j ≤ 1 / (1 - ρ * γ) := by
        rw [hgeo]
        exact div_le_div_of_nonneg_right (by linarith [pow_nonneg hrg_nn k]) (by linarith)
      have h1 : (ρ * γ) ^ k * D₀ ≤ D₀ := by nlinarith
      have h2 : (ρ * e) * ∑ j ∈ range k, (ρ * γ) ^ j ≤ (ρ * e) / (1 - ρ * γ) := by
        have := mul_le_mul_of_nonneg_left hgeo_le (mul_nonneg hρ he)
        simpa [div_eq_mul_inv] using this
      linarith
  · intro m₁ m₂ k B P Uo Ud a x hBP
    simp only [Matrix.mulVec_add, Matrix.mulVec_mulVec, ← Matrix.mul_assoc, hBP,
      Matrix.zero_mul, Matrix.zero_mulVec, add_zero]

/-! ## §4. Unified Hub Bundle, Exact Readiness Equivalence & Seven-Architecture Inheritance -/

/-- Complete Unified Hub Iteration-2 remediation bundle for a single architecture specification
`H : ParetoHub.HubSpec`: packages `ready H = true`, Module #44's complete `HubDenseToHybridBundle H`
(transitively containing Module #42's `HubFailureBundle H` and `DHR01`–`DHR11`), and all eight new
Iteration-2 remediation laws (`AffineWindowLaw`, `HetWindowDominance`, `OutputWeightedLaw H`,
`JensenCumulantLaw`, `TraceVarianceLaw H`, `WeightedOLSLaw H`, `PairwiseSwapLaw`, and
`SequentialCompoundLaw H`). -/
def HubIteration2Bundle (H : HubSpec) : Prop :=
  ready H = true ∧ HubDenseToHybridBundle H ∧ AffineWindowLaw ∧ HetWindowDominance ∧
  OutputWeightedLaw H ∧ JensenCumulantLaw ∧ TraceVarianceLaw H ∧ WeightedOLSLaw H ∧
  PairwiseSwapLaw ∧ SequentialCompoundLaw H

/-- `DHI11`: Single-architecture Unified Hub inheritance: any `H : HubSpec` with
`ParetoHub.ready H = true` automatically inherits the complete `HubIteration2Bundle H`. -/
theorem inheritReady (H : HubSpec) (h : ready H = true) : HubIteration2Bundle H :=
  ⟨h, DenseToHybridRecipe.inheritReady H h, affine_window_conservation,
   heterogeneous_window_dominance, output_weighted_decomp H, jensen_cumulant_gap,
   trace_variance_identity H, weighted_ols_optimality H, pairwise_swap_dominance,
   sequential_compound H⟩

/-- `DHI12`: Exact biconditional equivalence `HubIteration2Bundle H ↔ ready H = true`. -/
theorem bundle_iff (H : HubSpec) : HubIteration2Bundle H ↔ ready H = true :=
  ⟨fun h => h.1, inheritReady H⟩

/-- `DHI13`: List-wise transitive inheritance across any certified `hs.all ready = true` family. -/
theorem family (hs : List HubSpec) (h : hs.all ready = true) :
    ∀ H ∈ hs, HubIteration2Bundle H :=
  fun H hm => inheritReady H (List.all_eq_true.mp h H hm)

/-- `DHI14`: One-line transitive instantiation of `HubIteration2Bundle` across all seven frontier
and canonical Hub architectures in Module #38's `ParetoHub.readyLedger` (`hubQwen3508B`,
`hubQwen354B`, `hubQwen2505B`, `hubNemoChonk95B`, `hubDeepSeekV41`, `hubQwen38Flash180B`, and
`v80ParetoHubCanonical`) with zero per-architecture re-proofs. -/
theorem seven : ∀ H ∈ [hubQwen3508B, hubQwen354B, hubQwen2505B, hubNemoChonk95B,
    hubDeepSeekV41, hubQwen38Flash180B, v80ParetoHubCanonical], HubIteration2Bundle H :=
  family _ ParetoHub.readyLedger

/-! ## §5. Axiom-Free `Qwen2.5-0.5B` Iteration-2 `O(1)` Streaming Cache Ledgers (`T = 8K, 128K`) -/

/-- `DHI16`: Axiom-free kernel `decide` `T = 8,192` Iteration-2 exact `O(1)` streaming cache ledger
for `Qwen2.5-0.5B` (`dense = 100,663,296 B`), verifying arithmetic consistency of all five
Iteration-2 heterogeneous-window / mixed-capacity tracks:
1. `Bounded4_Het_32p8x`: `4 AB(1024) + 4 W256 + 4 W128 + 10 W64 + 14 W32 + 12 W16 = 3,068,064 B`
   (bit-exact equal bytes to uniform `Bounded4_W64`, `∑ W_i = 2,816 = 44 * 64`, `32.81×` `O(1)`);
2. `Bounded6_MixedCap_33p3x`: `4 AB(1024) + 2 AB(512) + 2 W128 + 4 W64 + 12 W32 + 24 W16 =
   3,021,616 B` (`adaptiveSlots 4 512 = 60`, `adaptive 512 4 1 = 191,568 B`, strictly `< 3,068,064`
   and `> 33×` `O(1)`);
3. `Bounded4_D18Beat_39p1x`: `4 AB(1024) + 2 W64 + 6 W32 + 36 W16 = 2,576,544 B` (strictly `< D18`
   `2,577,984 B` and `> 39×` `O(1)` while retaining all 4 top adaptive-bounded retrieval groups);
4. `Bounded6_FullCap_30p0x`: `6 AB(1024) + 2 W128 + 2 W64 + 4 W32 + 34 W16 = 3,354,672 B`
   (strictly `> 30×` `O(1)`);
5. `Split12_v2_Het_18p1x`: `12 AB(1024) + 2 W128 + 4 W64 + 6 W32 + 24 W16 = 5,574,368 B`
   (strictly `< Split12_adaptive_bounded_1024` `5,581,536 B`). -/
theorem iter2_cache8 :
    4 * 256 + 4 * 128 + 10 * 64 + 14 * 32 + 12 * 16 = 44 * 64 ∧
    4 * adaptive 1024 5 1 + 4 * groupD 256 + 4 * groupD 128 + 10 * groupD 64 +
      14 * groupD 32 + 12 * groupD 16 = 3068064 ∧
    adaptiveSlots 4 512 = 60 ∧
    adaptive 512 4 1 = 191568 ∧
    4 * adaptive 1024 5 1 + 2 * adaptive 512 4 1 + 2 * groupD 128 + 4 * groupD 64 +
      12 * groupD 32 + 24 * groupD 16 = 3021616 ∧
    3021616 < 3068064 ∧ 33 * 3021616 < 100663296 ∧
    4 * adaptive 1024 5 1 + 2 * groupD 64 + 6 * groupD 32 + 36 * groupD 16 = 2576544 ∧
    2576544 < hybridCache 8192 18 ∧ 39 * 2576544 < 100663296 ∧
    6 * adaptive 1024 5 1 + 2 * groupD 128 + 2 * groupD 64 + 4 * groupD 32 +
      34 * groupD 16 = 3354672 ∧
    30 * 3354672 < 100663296 ∧
    12 * adaptive 1024 5 1 + 6 * groupD 26 + 30 * groupD 32 = 5581536 ∧
    12 * adaptive 1024 5 1 + 2 * groupD 128 + 4 * groupD 64 + 6 * groupD 32 +
      24 * groupD 16 = 5574368 ∧
    5574368 < 5581536 := by decide

/-- `DHI17`: Axiom-free kernel `decide` extrapolated `T = 131,072` `O(1)` streaming compression
ledger for `Qwen2.5-0.5B` (`dense = 1,610,612,736 B`; extrapolated resource accounting beyond
Qwen2.5-0.5B's native `32,768` position configuration): proves `> 625×` (`Bounded4_D18Beat`),
`> 533×` (`Bounded6_MixedCap`), `> 524×` (`Bounded4_Het`), `> 480×` (`Bounded6_FullCap`), and
`> 288×` (`Split12_v2_Het`). Verifies arithmetic consistency only. -/
theorem iter2_cache128 :
    625 * 2576544 < 1610612736 ∧
    533 * 3021616 < 1610612736 ∧
    524 * 3068064 < 1610612736 ∧
    480 * 3354672 < 1610612736 ∧
    288 * 5574368 < 1610612736 := by decide

/-- `DHI15`: Exact `Qwen2.5-0.5B` Iteration-2 Hub-to-Ledger Consistency Bridge conjoining transitive
Hub inheritance `HubIteration2Bundle hubQwen2505B` (`seven`) with the exact Iteration-2 `O(1)`
streaming cache byte identities (`3,068,064 B`, `3,021,616 B`, `2,576,544 B`, `3,354,672 B`,
`5,574,368 B`; conjoins inheritance and arithmetic identities without constructing an operational
converted Hub spec). -/
theorem qwen25_iter2_bridge :
    HubIteration2Bundle hubQwen2505B ∧
    4 * adaptive 1024 5 1 + 4 * groupD 256 + 4 * groupD 128 + 10 * groupD 64 +
      14 * groupD 32 + 12 * groupD 16 = 3068064 ∧
    4 * adaptive 1024 5 1 + 2 * adaptive 512 4 1 + 2 * groupD 128 + 4 * groupD 64 +
      12 * groupD 32 + 24 * groupD 16 = 3021616 ∧
    4 * adaptive 1024 5 1 + 2 * groupD 64 + 6 * groupD 32 + 36 * groupD 16 = 2576544 ∧
    2576544 < hybridCache 8192 18 ∧
    6 * adaptive 1024 5 1 + 2 * groupD 128 + 2 * groupD 64 + 4 * groupD 32 +
      34 * groupD 16 = 3354672 ∧
    12 * adaptive 1024 5 1 + 2 * groupD 128 + 4 * groupD 64 + 6 * groupD 32 +
      24 * groupD 16 = 5574368 :=
  ⟨seven hubQwen2505B (by simp),
   iter2_cache8.2.1, iter2_cache8.2.2.2.2.1, iter2_cache8.2.2.2.2.2.2.2.1,
   iter2_cache8.2.2.2.2.2.2.2.2.1, iter2_cache8.2.2.2.2.2.2.2.2.2.2.1,
   iter2_cache8.2.2.2.2.2.2.2.2.2.2.2.2.2.1⟩

end
end Chord.V80.DenseToHybridIteration2
