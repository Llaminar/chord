-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.DenseToHybridIteration2V80

/-!
# Chord v8.0 Module #46 — Backbone-vs-Vocabulary Allocation & Low-Rank + Sparse Vocab (`E ≈ U V^T + S`)

Exact-real (`ℝ`), finite-dimensional, and axiom-free integer Unified/Hub-space formalization
(`Chord.V80.VocabAllocationSparse`) addressing Review P0 #2 (Backbone-vs-Vocabulary Budget
Allocation & `E ≈ U V^T + S` Low-Rank + Sparse Vocabulary Compression):

- **Component Interaction & Additive Ranking (`VAS01`):** Proves the exact interaction identity
  `D_comb = D_bb + D_voc + D_interaction`, conditional additive-proxy ranking preservation whenever
  `|I_A|, |I_B| ≤ ε` and strict additive separation `(D_bb,A + D_voc,A) + 2ε < D_bb,B + D_voc,B`
  holds, the exact second-order Fisher quadratic cross-term identity `covar z u_bb u_voc`, and the
  exact Cauchy–Schwarz enclosure `|covar z u_bb u_voc| ≤ sd z u_bb * sd z u_voc` on `RVec H.vocab`.
- **Constrained Convex Budget Allocation (`VAS02`):** Proves constrained equal-marginal-damage
  global optimality on `Set.Icc (0 : ℝ) B` (requiring feasibility `sStar ∈ Set.Icc 0 B` and
  supporting-line bounds on `[0, B]`), exact finite-difference reallocation equivalence, a
  genuinely predictive Mean Value Theorem derivative-bound reallocation law
  (`deriv f ≤ Mf < mg ≤ deriv g`), and the exact quadratic Pythagorean excess-loss identity with
  certified feasibility `sOpt ∈ Set.Icc 0 B` whenever `0 ≤ B`, `0 < α`, `0 < β`.
- **Low-Rank + Sparse Vocabulary (`E ≈ U V^T + S`, `VAS03`):** Proves exact orthogonal Frobenius
  residual reduction on `Rect H.vocab H.d`, strict improvement over pure low-rank whenever a
  selected residual entry is nonzero (`∃ p ∈ Ω, R p.1 p.2 ≠ 0`), global optimality of
  behavioral-impact-weighted top-`k` support selection over all `|Ω'| ≤ k` (under nonnegative
  weights and pointwise dominance), exact monotone CSR AND Hybrid index+value deployment byte-cost
  conservation (`lrsCsrBytes`, `lrsHybridBytes`), and axiom-free decidable deployment-validity
  predicates (`lrsCsrValid`, `lrsHybridValid`, enforcing `H_ex ≤ V`, nonzero capacity, and bit-width
  sufficiency via `Nat.pow`).
- **Unified Hub Transitivity & Axiom-Free Ledgers (`VAS04`–`VAS10`):** All general laws are proved
  **once** in Unified/Hub space (`ParetoHub.HubSpec`, `ready H = true`, importing Module #45
  `Chord.DenseToHybridIteration2V80` with zero edits to any existing module) and instantiated
  **transitively** onto all seven frontier and canonical Hub architectures (`hubQwen3508B`,
  `hubQwen354B`, `hubQwen2505B`, `hubNemoChonk95B`, `hubDeepSeekV41`, `hubQwen38Flash180B`, and
  `v80ParetoHubCanonical`) via Module #38's `ParetoHub.readyLedger`, paired with axiom-free kernel
  `decide` matched-budget and BF16 `E ≈ U V^T + S` deployment byte ledgers for `Qwen3.5-0.8B` and
  `Qwen3.5-4B` anchored directly to `q35`, `q4A`, `tied`, and `Sub5.fourTierVocabParams`.

## Scope & Theorem Index (`VAS01`–`VAS10`)
All analytic theorems are exact-real conditional results verified at `trustLevel = 0` using only
standard Lean axioms (`[propext, Classical.choice, Quot.sound]`); all six integer storage, validity,
and parameter/byte ledger declarations (`lrsCsrBytes`, `lrsCsrValid`, `lrsHybridBytes`,
`lrsHybridValid`, `qwen35_0p8b_pareto_ledger`, `qwen35_4b_pareto_ledger`) depend on **zero axioms**.
Empirical measurements, CUDA/Triton execution, finite-precision rounding, lookup latency, and
empirical smallness of `D_interaction` remain external verification obligations.

1. **Backbone-vs-Vocabulary Allocation & `E ≈ U V^T + S` Laws (`VAS01`–`VAS03`):**
   - `component_interaction_law` (`VAS01`): Exact `D_comb = D_bb + D_voc + D_interaction` identity,
     conditional additive-proxy ranking preservation (`|I_A|, |I_B| ≤ ε ∧ (D_bb,A + D_voc,A) + 2ε <
     D_bb,B + D_voc,B → D_comb,A < D_comb,B`), exact Fisher quadratic cross-term identity
     `(1/2) softmaxVar z (u_bb + u_voc) - (1/2) softmaxVar z u_bb - (1/2) softmaxVar z u_voc =
     covar z u_bb u_voc`, and Cauchy–Schwarz bound `|covar z u_bb u_voc| ≤ sd z u_bb * sd z u_voc`
     on `RVec H.vocab`.
   - `convex_budget_allocation` (`VAS02`): Constrained equal-marginal-damage global optimality on
     `Set.Icc (0 : ℝ) B`, exact finite-difference reallocation equivalence, predictive MVT
     derivative-bound reallocation law (`deriv f ≤ Mf < mg ≤ deriv g`), and exact quadratic
     Pythagorean excess loss with certified feasibility `sOpt ∈ Set.Icc (0 : ℝ) B` for `0 ≤ B`.
   - `low_rank_plus_sparse_vocab` (`VAS03`): Exact orthogonal Frobenius reduction
     `frobSqRect (E - (L + S_Ω)) = frobSqRect (E - L) - ∑_{p ∈ Ω} (E p.1 p.2 - L p.1 p.2)²`, strict
     improvement whenever a selected residual entry is nonzero, behavioral-weight top-`k` support
     global optimality over all `|Ω'| ≤ k` (under nonnegative weights and pointwise dominance), and
     monotone exact CSR AND Hybrid index+value byte-cost laws (`lrsCsrBytes`, `lrsHybridBytes`) with
     axiom-free deployment-validity predicates (`lrsCsrValid`, `lrsHybridValid`).
2. **Unified Hub Bundle, Seven-Architecture Inheritance & Axiom-Free Ledgers (`VAS04`–`VAS10`):**
   - `HubVocabAllocationBundle`, `inheritReady` (`VAS04`), `bundle_iff` (`VAS05`), `family`
     (`VAS06`), `seven` (`VAS07`), `qwen35_vas_bridge` (`VAS08`), and axiom-free kernel `decide`
     matched-budget + `E ≈ U V^T + S` byte ledgers for `Qwen3.5-0.8B` (`qwen35_0p8b_pareto_ledger`,
     `VAS09`) and `Qwen3.5-4B` (`qwen35_4b_pareto_ledger`, `VAS10`).
-/

namespace Chord.V80.VocabAllocationSparse

open Finset Chord Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V71
open Chord.V73 Chord.V73.GroupedPaged Chord.V73.AttnToDelta
open Chord.V73.OneShotQwen25Dense Chord.V73.OneShotQwen35 Chord.V73.NemoChonkNano
open Chord.V73.UnifiedRep ParetoHub FailureTaxonomy AdaptiveRetrieval MinimaxVocab
open DenseToHybridRecipe DenseToHybridIteration2

noncomputable section

/-! ## §1. Backbone-vs-Vocabulary Allocation & `E ≈ U V^T + S` Low-Rank + Sparse Vocab (`VAS01`–`VAS03`) -/

/-- Empirical component interaction residual `D_interaction = D_combined - D_backbone - D_vocab`. -/
def dInteraction (dComb dBb dVoc : ℝ) : ℝ := dComb - dBb - dVoc

/-- Unified Hub-space component-interaction decomposition, conditional additive-proxy ranking
preservation (`|I_A|, |I_B| ≤ ε ∧ (D_bb,A + D_voc,A) + 2ε < D_bb,B + D_voc,B → D_comb,A <
D_comb,B`), and exact second-order Fisher cross-term identity with Cauchy–Schwarz enclosure on
`RVec H.vocab`. -/
def ComponentInteractionLaw (H : HubSpec) : Prop :=
  (∀ dComb dBb dVoc : ℝ, dComb = dBb + dVoc + dInteraction dComb dBb dVoc) ∧
  (∀ (dCombA dBbA dVocA dCombB dBbB dVocB ε : ℝ),
    |dInteraction dCombA dBbA dVocA| ≤ ε →
    |dInteraction dCombB dBbB dVocB| ≤ ε →
    |(dCombA - dCombB) - ((dBbA + dVocA) - (dBbB + dVocB))| ≤ 2 * ε ∧
    ((dBbA + dVocA) + 2 * ε < dBbB + dVocB → dCombA < dCombB)) ∧
  (∀ (z uBb uVoc : RVec H.vocab),
    (1 / 2 : ℝ) * softmaxVar z (uBb + uVoc) -
      (1 / 2 : ℝ) * softmaxVar z uBb - (1 / 2 : ℝ) * softmaxVar z uVoc =
      covar z uBb uVoc ∧
    |covar z uBb uVoc| ≤ sd z uBb * sd z uVoc)

/-- `VAS01`: Exact `D_combined = D_backbone + D_vocab + D_interaction` decomposition, conditional
additive-proxy ranking preservation whenever `|I_A|, |I_B| ≤ ε` and `(D_bb,A + D_voc,A) + 2ε <
D_bb,B + D_voc,B`, exact Fisher quadratic cross-term identity `covar z u_bb u_voc`, and exact
Cauchy–Schwarz enclosure `|covar z u_bb u_voc| ≤ sd z u_bb * sd z u_voc` on `RVec H.vocab`. -/
theorem component_interaction_law (H : HubSpec) (hr : ready H = true) :
    ComponentInteractionLaw H := by
  have hV : 0 < H.vocab := (readyDims hr).2.2.1
  refine ⟨fun dComb dBb dVoc => by unfold dInteraction; ring, ?_, ?_⟩
  · intro dCombA dBbA dVocA dCombB dBbB dVocB ε hA hB
    have hdiff : (dCombA - dCombB) - ((dBbA + dVocA) - (dBbB + dVocB)) =
        dInteraction dCombA dBbA dVocA - dInteraction dCombB dBbB dVocB := by
      unfold dInteraction; ring
    have hbd : |(dCombA - dCombB) - ((dBbA + dVocA) - (dBbB + dVocB))| ≤ 2 * ε := by
      rw [hdiff]
      calc |dInteraction dCombA dBbA dVocA - dInteraction dCombB dBbB dVocB|
          ≤ |dInteraction dCombA dBbA dVocA| + |dInteraction dCombB dBbB dVocB| := abs_sub _ _
        _ ≤ 2 * ε := by linarith
    refine ⟨hbd, fun hlt => ?_⟩
    have hle := (abs_le.mp hbd).2
    linarith
  · intro z uBb uVoc
    have hmean : softmaxMean z (uBb + uVoc) = softmaxMean z uBb + softmaxMean z uVoc := by
      unfold softmaxMean
      simp_rw [Pi.add_apply, mul_add, sum_add_distrib]
    have hquad : (1 / 2 : ℝ) * softmaxVar z (uBb + uVoc) -
        (1 / 2 : ℝ) * softmaxVar z uBb - (1 / 2 : ℝ) * softmaxVar z uVoc =
        covar z uBb uVoc := by
      unfold softmaxVar covar
      rw [hmean]
      have hpt : ∀ i : Fin H.vocab,
          (1 / 2 : ℝ) * (softmaxVec z i * (uBb i + uVoc i - (softmaxMean z uBb + softmaxMean z uVoc)) ^ 2) -
          (1 / 2 : ℝ) * (softmaxVec z i * (uBb i - softmaxMean z uBb) ^ 2) -
          (1 / 2 : ℝ) * (softmaxVec z i * (uVoc i - softmaxMean z uVoc) ^ 2) =
          softmaxVec z i * (uBb i - softmaxMean z uBb) * (uVoc i - softmaxMean z uVoc) :=
        fun i => by ring
      simp_rw [mul_sum, ← sum_sub_distrib, Pi.add_apply]
      exact sum_congr rfl fun i _ => hpt i
    have hcs : |covar z uBb uVoc| ≤ sd z uBb * sd z uVoc := by
      have hp : ∀ i, 0 ≤ softmaxVec z i := fun i => (softmaxVec_pos hV z i).le
      let a : Fin H.vocab → ℝ := fun i => √(softmaxVec z i) * (uBb i - softmaxMean z uBb)
      let b : Fin H.vocab → ℝ := fun i => √(softmaxVec z i) * (uVoc i - softmaxMean z uVoc)
      have hcov_eq : covar z uBb uVoc = ∑ i, a i * b i := by
        unfold covar
        refine sum_congr rfl fun i _ => ?_
        have hsq : √(softmaxVec z i) * √(softmaxVec z i) = softmaxVec z i := Real.mul_self_sqrt (hp i)
        calc softmaxVec z i * (uBb i - softmaxMean z uBb) * (uVoc i - softmaxMean z uVoc)
            = (√(softmaxVec z i) * √(softmaxVec z i)) *
                (uBb i - softmaxMean z uBb) * (uVoc i - softmaxMean z uVoc) := by rw [hsq]
          _ = a i * b i := by unfold a b; ring
      have ha_sq : ∑ i, a i ^ 2 = softmaxVar z uBb := by
        unfold softmaxVar
        refine sum_congr rfl fun i _ => ?_
        unfold a; rw [mul_pow, Real.sq_sqrt (hp i)]
      have hb_sq : ∑ i, b i ^ 2 = softmaxVar z uVoc := by
        unfold softmaxVar
        refine sum_congr rfl fun i _ => ?_
        unfold b; rw [mul_pow, Real.sq_sqrt (hp i)]
      have hcs_sq : (∑ i, a i * b i) ^ 2 ≤ (∑ i, a i ^ 2) * (∑ i, b i ^ 2) :=
        sum_mul_sq_le_sq_mul_sq univ a b
      have hvar_b_nn : 0 ≤ softmaxVar z uBb :=
        sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)
      have hvar_v_nn : 0 ≤ softmaxVar z uVoc :=
        sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)
      rw [hcov_eq]
      rw [ha_sq, hb_sq] at hcs_sq
      have hsqrt : √((∑ i, a i * b i) ^ 2) ≤ √(softmaxVar z uBb * softmaxVar z uVoc) :=
        Real.sqrt_le_sqrt hcs_sq
      rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul hvar_b_nn] at hsqrt
      exact hsqrt
    exact ⟨hquad, hcs⟩

/-- Constrained convex Pareto backbone-vs-vocabulary budget allocation specification over fixed
total parameter savings `B = s_bb + s_voc` on the feasible domain `Set.Icc (0 : ℝ) B`:
1. Constrained equal-marginal-damage global optimality on `Set.Icc 0 B` (requiring `sStar ∈
   Set.Icc 0 B` and supporting-line bounds on `Set.Icc 0 B`);
2. Exact finite-difference reallocation equivalence AND predictive derivative-bound sufficient
   condition (`deriv f ≤ Mf < mg ≤ deriv g` via the Mean Value Theorem);
3. Exact quadratic Pythagorean excess-loss identity with certified feasibility `sOpt ∈ Set.Icc 0 B`
   whenever `0 ≤ B`, `0 < α`, `0 < β`. -/
def ConvexAllocationLaw : Prop :=
  (∀ (B sStar m : ℝ) (f g : ℝ → ℝ),
    sStar ∈ Set.Icc (0 : ℝ) B →
    (∀ s ∈ Set.Icc (0 : ℝ) B, f sStar + m * (s - sStar) ≤ f s) →
    (∀ t ∈ Set.Icc (0 : ℝ) B, g (B - sStar) + m * (t - (B - sStar)) ≤ g t) →
    ∀ s ∈ Set.Icc (0 : ℝ) B, f sStar + g (B - sStar) ≤ f s + g (B - s)) ∧
  (∀ (B s₀ Δ : ℝ) (f g : ℝ → ℝ),
    f (s₀ + Δ) + g (B - (s₀ + Δ)) < f s₀ + g (B - s₀) ↔
      f (s₀ + Δ) - f s₀ < g (B - s₀) - g (B - s₀ - Δ)) ∧
  (∀ (B s₀ Δ Mf mg : ℝ) (f g : ℝ → ℝ),
    0 < Δ → Mf < mg →
    ContinuousOn f (Set.Icc s₀ (s₀ + Δ)) →
    DifferentiableOn ℝ f (Set.Ioo s₀ (s₀ + Δ)) →
    ContinuousOn g (Set.Icc (B - s₀ - Δ) (B - s₀)) →
    DifferentiableOn ℝ g (Set.Ioo (B - s₀ - Δ) (B - s₀)) →
    (∀ x ∈ Set.Ioo s₀ (s₀ + Δ), deriv f x ≤ Mf) →
    (∀ y ∈ Set.Ioo (B - s₀ - Δ) (B - s₀), mg ≤ deriv g y) →
    f (s₀ + Δ) + g (B - (s₀ + Δ)) < f s₀ + g (B - s₀)) ∧
  (∀ (B α β : ℝ), 0 ≤ B → 0 < α → 0 < β →
    let sOpt := (β / (α + β)) * B
    sOpt ∈ Set.Icc (0 : ℝ) B ∧
    ∀ s : ℝ,
      α * s ^ 2 + β * (B - s) ^ 2 =
        (α * sOpt ^ 2 + β * (B - sOpt) ^ 2) + (α + β) * (s - sOpt) ^ 2 ∧
      (s ≠ sOpt → α * sOpt ^ 2 + β * (B - sOpt) ^ 2 < α * s ^ 2 + β * (B - s) ^ 2))

/-- `VAS02`: Constrained convex backbone-vs-vocabulary budget allocation optimality on `Set.Icc 0 B`:
equal-marginal-damage subgradient optimality with feasibility `sStar ∈ Set.Icc 0 B`, exact
finite-difference reallocation equivalence, predictive MVT derivative-bound reallocation law, and
exact quadratic Pythagorean excess-loss identity with certified feasibility `sOpt ∈ Set.Icc 0 B`. -/
theorem convex_budget_allocation : ConvexAllocationLaw := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro B sStar m f g _hfStar hf hg s hs
    have h1 := hf s hs
    have h2 := hg (B - s) ⟨by linarith [hs.2], by linarith [hs.1]⟩
    linarith
  · intro B s₀ Δ f g
    have heq : B - (s₀ + Δ) = B - s₀ - Δ := by ring
    rw [heq]
    constructor <;> intro h <;> linarith
  · intro B s₀ Δ Mf mg f g hΔ hM hfc hfd hgc hgd hfb hgb
    obtain ⟨c₁, hc₁, hslope₁⟩ := exists_deriv_eq_slope f (by linarith : s₀ < s₀ + Δ) hfc hfd
    obtain ⟨c₂, hc₂, hslope₂⟩ :=
      exists_deriv_eq_slope g (by linarith : B - s₀ - Δ < B - s₀) hgc hgd
    have hd1 : (f (s₀ + Δ) - f s₀) / Δ ≤ Mf := by
      have hden : s₀ + Δ - s₀ = Δ := by ring
      rw [hden] at hslope₁
      linarith [hfb c₁ hc₁]
    have hd2 : mg ≤ (g (B - s₀) - g (B - s₀ - Δ)) / Δ := by
      have hden : B - s₀ - (B - s₀ - Δ) = Δ := by ring
      rw [hden] at hslope₂
      linarith [hgb c₂ hc₂]
    have hmul1 : f (s₀ + Δ) - f s₀ ≤ Mf * Δ := (div_le_iff₀ hΔ).mp hd1
    have hmul2 : mg * Δ ≤ g (B - s₀) - g (B - s₀ - Δ) := (le_div_iff₀ hΔ).mp hd2
    have hstrict : Mf * Δ < mg * Δ := mul_lt_mul_of_pos_right hM hΔ
    have heq : B - (s₀ + Δ) = B - s₀ - Δ := by ring
    rw [heq]
    linarith
  · intro B α β hB hα hβ sOpt
    have hden : 0 < α + β := by linarith
    have hfeas : sOpt ∈ Set.Icc (0 : ℝ) B := by
      refine ⟨mul_nonneg (div_nonneg hβ.le hden.le) hB, ?_⟩
      have hfrac : β / (α + β) ≤ 1 := (div_le_one hden).mpr (by linarith)
      have hmul := mul_le_mul_of_nonneg_right hfrac hB
      simpa [sOpt] using hmul
    refine ⟨hfeas, fun s => ?_⟩
    have hpyth : α * s ^ 2 + β * (B - s) ^ 2 =
        (α * sOpt ^ 2 + β * (B - sOpt) ^ 2) + (α + β) * (s - sOpt) ^ 2 := by
      unfold sOpt
      field_simp [ne_of_gt hden]
      ring
    refine ⟨hpyth, fun hne => ?_⟩
    have hpos : 0 < (α + β) * (s - sOpt) ^ 2 :=
      mul_pos hden (sq_pos_of_ne_zero (sub_ne_zero.mpr hne))
    linarith

/-- Exact CSR byte storage for low-rank + sparse vocabulary `E ≈ U V^T + S`, strictly charging BOTH
values and CSR indices (`U:[V,r]` + `V_mat:[D,r]` at `valB` bytes/elem + `k_nnz` sparse entries at
`valB + colIdxB` bytes/entry + `(V + 1)` row pointers at `rowPtrB` bytes). Total `ℕ` arithmetic
formula; physical layout validity is enforced separately by `lrsCsrValid`. -/
def lrsCsrBytes (V D r k_nnz valB colIdxB rowPtrB : ℕ) : ℕ :=
  valB * (V * r + D * r) + (valB + colIdxB) * k_nnz + rowPtrB * (V + 1)

/-- Axiom-free decidable deployment-validity predicate for CSR low-rank + sparse vocabulary storage:
enforces positive dimensions and byte widths, `r ≤ D`, `k_nnz ≤ V * D`, column index bit-width
sufficiency `D ≤ Nat.pow 2 (8 * colIdxB)`, and row-pointer bit-width sufficiency
`k_nnz < Nat.pow 2 (8 * rowPtrB)`. -/
def lrsCsrValid (V D r k_nnz valB colIdxB rowPtrB : ℕ) : Prop :=
  0 < V ∧ 0 < D ∧ 0 < valB ∧ 0 < colIdxB ∧ 0 < rowPtrB ∧
  r ≤ D ∧ k_nnz ≤ V * D ∧ D ≤ Nat.pow 2 (8 * colIdxB) ∧ k_nnz < Nat.pow 2 (8 * rowPtrB)

/-- Exact Hybrid Head + Low-Rank + Sparse CSR byte storage (exact `H_ex` head rows + rank-`r`
tail `(V - H_ex)` rows + `k_nnz` sparse CSR tail corrections + `V`-entry permutation map at `permB`
bytes/entry). Total `ℕ` arithmetic formula; physical layout validity (including `H_ex ≤ V`) is
enforced separately by `lrsHybridValid`. -/
def lrsHybridBytes (V D H_ex r k_nnz valB colIdxB rowPtrB permB : ℕ) : ℕ :=
  valB * (H_ex * D + (V - H_ex) * r + D * r) + (valB + colIdxB) * k_nnz +
    rowPtrB * (V - H_ex + 1) + permB * V

/-- Axiom-free decidable deployment-validity predicate for Hybrid Head + Low-Rank + Sparse CSR
vocabulary storage: enforces positive dimensions and byte widths, `H_ex ≤ V`, `r ≤ D`, tail nonzero
capacity `k_nnz ≤ (V - H_ex) * D`, column index width `D ≤ Nat.pow 2 (8 * colIdxB)`, row-pointer
width `k_nnz < Nat.pow 2 (8 * rowPtrB)`, and permutation-map width `V ≤ Nat.pow 2 (8 * permB)`. -/
def lrsHybridValid (V D H_ex r k_nnz valB colIdxB rowPtrB permB : ℕ) : Prop :=
  0 < V ∧ 0 < D ∧ 0 < valB ∧ 0 < colIdxB ∧ 0 < rowPtrB ∧ 0 < permB ∧
  H_ex ≤ V ∧ r ≤ D ∧ k_nnz ≤ (V - H_ex) * D ∧
  D ≤ Nat.pow 2 (8 * colIdxB) ∧ k_nnz < Nat.pow 2 (8 * rowPtrB) ∧ V ≤ Nat.pow 2 (8 * permB)

/-- Exact optimal sparse correction `S_Ω` on support `Ω` canceling `R = E - L` coordinatewise on
`Ω` and vanishing outside `Ω`. -/
def sparseOnSupport {V d : ℕ} (R : Rect V d) (Ω : Finset (Fin V × Fin d)) : Rect V d :=
  Matrix.of fun i j => if (i, j) ∈ Ω then R i j else 0

/-- Unified Hub-space low-rank + sparse vocabulary approximation law (`E ≈ U V^T + S`) on
`Rect H.vocab H.d`: exact orthogonal Frobenius residual reduction, strict improvement over pure
low-rank whenever a selected residual entry is nonzero (`∃ p ∈ Ω, R p.1 p.2 ≠ 0`), behavioral-weight
top-`k` support global optimality over all `|Ω'| ≤ k` (under nonnegative weights and pointwise
dominance), and exact monotone CSR AND Hybrid index+value byte-cost conservation. -/
def LowRankSparseVocabLaw (H : HubSpec) : Prop :=
  (∀ (E L : Rect H.vocab H.d) (Ω : Finset (Fin H.vocab × Fin H.d)),
    let R := E - L
    frobSqRect (E - (L + sparseOnSupport R Ω)) =
      frobSqRect R - ∑ p ∈ Ω, (R p.1 p.2) ^ 2 ∧
    ((∃ p ∈ Ω, R p.1 p.2 ≠ 0) →
      frobSqRect (E - (L + sparseOnSupport R Ω)) < frobSqRect R)) ∧
  (∀ (R : Rect H.vocab H.d) (w : Fin H.vocab × Fin H.d → ℝ)
    (Ω Ω' : Finset (Fin H.vocab × Fin H.d)),
    (∀ p, 0 ≤ w p) → Ω'.card ≤ Ω.card →
    (∀ p ∈ Ω, ∀ q ∉ Ω, w q * (R q.1 q.2) ^ 2 ≤ w p * (R p.1 p.2) ^ 2) →
    ∑ p ∈ univ \ Ω, w p * (R p.1 p.2) ^ 2 ≤ ∑ p ∈ univ \ Ω', w p * (R p.1 p.2) ^ 2) ∧
  (∀ (V D r k₁ k₂ valB colIdxB rowPtrB : ℕ), 0 < valB + colIdxB →
    (lrsCsrBytes V D r k₁ valB colIdxB rowPtrB ≤ lrsCsrBytes V D r k₂ valB colIdxB rowPtrB ↔
      k₁ ≤ k₂)) ∧
  (∀ (V D H_ex r k₁ k₂ valB colIdxB rowPtrB permB : ℕ), 0 < valB + colIdxB →
    (lrsHybridBytes V D H_ex r k₁ valB colIdxB rowPtrB permB ≤
      lrsHybridBytes V D H_ex r k₂ valB colIdxB rowPtrB permB ↔ k₁ ≤ k₂))

/-- `VAS03`: Unified Hub-space `E ≈ U V^T + S` low-rank + sparse approximation law on
`Rect H.vocab H.d`: proves exact orthogonal Frobenius reduction, strict dominance over pure
low-rank whenever a selected residual entry is nonzero, global optimality of behavioral-impact-
weighted top-`k` sparse support selection over all `|Ω'| ≤ k` (under nonnegative weights and
pointwise dominance), and monotone CSR AND Hybrid index+value byte conservation. -/
theorem low_rank_plus_sparse_vocab (H : HubSpec) : LowRankSparseVocabLaw H := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro E L Ω R
    have htot : frobSqRect R = ∑ p : Fin H.vocab × Fin H.d, (R p.1 p.2) ^ 2 := by
      unfold frobSqRect frobInner
      rw [Fintype.sum_prod_type]
      refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
    have hres : frobSqRect (E - (L + sparseOnSupport R Ω)) =
        ∑ p ∈ univ \ Ω, (R p.1 p.2) ^ 2 := by
      have hpt : ∀ i j, (E - (L + sparseOnSupport R Ω)) i j =
          if (i, j) ∈ Ω then 0 else R i j := by
        intro i j
        simp only [Matrix.sub_apply, Matrix.add_apply, sparseOnSupport, Matrix.of_apply, R]
        split_ifs <;> ring
      unfold frobSqRect frobInner
      have h1 : (∑ i : Fin H.vocab, ∑ j : Fin H.d,
            (E - (L + sparseOnSupport R Ω)) i j * (E - (L + sparseOnSupport R Ω)) i j) =
          ∑ p : Fin H.vocab × Fin H.d, (if p ∈ Ω then (0 : ℝ) else (R p.1 p.2) ^ 2) := by
        rw [Fintype.sum_prod_type]
        refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
        rw [hpt i j]
        split_ifs <;> ring
      rw [h1]
      have hsplit : ∑ p : Fin H.vocab × Fin H.d, (if p ∈ Ω then (0 : ℝ) else (R p.1 p.2) ^ 2) =
          (∑ p ∈ univ \ Ω, if p ∈ Ω then (0 : ℝ) else (R p.1 p.2) ^ 2) +
            ∑ p ∈ Ω, if p ∈ Ω then (0 : ℝ) else (R p.1 p.2) ^ 2 :=
        (sum_sdiff (subset_univ Ω)).symm
      rw [hsplit]
      have hzero : ∑ p ∈ Ω, (if p ∈ Ω then (0 : ℝ) else (R p.1 p.2) ^ 2) = 0 :=
        sum_eq_zero fun p hp => by simp [hp]
      have hrest : ∑ p ∈ univ \ Ω, (if p ∈ Ω then (0 : ℝ) else (R p.1 p.2) ^ 2) =
          ∑ p ∈ univ \ Ω, (R p.1 p.2) ^ 2 :=
        sum_congr rfl fun p hp => by simp [(mem_sdiff.mp hp).2]
      rw [hzero, hrest, add_zero]
    have hpart : ∑ p ∈ univ \ Ω, (R p.1 p.2) ^ 2 + ∑ p ∈ Ω, (R p.1 p.2) ^ 2 =
        ∑ p : Fin H.vocab × Fin H.d, (R p.1 p.2) ^ 2 := sum_sdiff (subset_univ Ω)
    have hid : frobSqRect (E - (L + sparseOnSupport R Ω)) =
        frobSqRect R - ∑ p ∈ Ω, (R p.1 p.2) ^ 2 := by
      rw [hres, htot]; linarith
    refine ⟨hid, fun ⟨p₀, hp₀, hne⟩ => ?_⟩
    have hpos : 0 < ∑ p ∈ Ω, (R p.1 p.2) ^ 2 := by
      have h1 : 0 < (R p₀.1 p₀.2) ^ 2 := sq_pos_of_ne_zero hne
      have h2 : (R p₀.1 p₀.2) ^ 2 ≤ ∑ p ∈ Ω, (R p.1 p.2) ^ 2 :=
        single_le_sum (f := fun p : Fin H.vocab × Fin H.d => (R p.1 p.2) ^ 2)
          (fun _ _ => sq_nonneg _) hp₀
      linarith
    linarith
  · intro R w Ω Ω' hw hcard hdom
    let s : Fin H.vocab × Fin H.d → ℝ := fun p => w p * (R p.1 p.2) ^ 2
    have hsnn : ∀ p, 0 ≤ s p := fun p => mul_nonneg (hw p) (sq_nonneg _)
    have hgain : ∑ p ∈ Ω', s p ≤ ∑ p ∈ Ω, s p := by
      have h1 : ∑ p ∈ Ω', s p = ∑ p ∈ Ω' ∩ Ω, s p + ∑ p ∈ Ω' \ Ω, s p := by
        rw [add_comm, ← sum_union (disjoint_sdiff_inter Ω' Ω), sdiff_union_inter]
      have h2 : ∑ p ∈ Ω, s p = ∑ p ∈ Ω' ∩ Ω, s p + ∑ p ∈ Ω \ Ω', s p := by
        rw [inter_comm, add_comm, ← sum_union (disjoint_sdiff_inter Ω Ω'), sdiff_union_inter]
      rw [h1, h2]
      have hcard_diff : (Ω' \ Ω).card ≤ (Ω \ Ω').card := by
        have hc1 : (Ω' \ Ω).card + (Ω' ∩ Ω).card = Ω'.card := by
          rw [← card_union_of_disjoint (disjoint_sdiff_inter Ω' Ω), sdiff_union_inter]
        have hc2 : (Ω \ Ω').card + (Ω' ∩ Ω).card = Ω.card := by
          rw [inter_comm, ← card_union_of_disjoint (disjoint_sdiff_inter Ω Ω'), sdiff_union_inter]
        omega
      by_cases hemp : (Ω' \ Ω).Nonempty
      · have hne2 : (Ω \ Ω').Nonempty := by
          rw [Finset.nonempty_iff_ne_empty]
          intro he
          have h0 : (Ω \ Ω').card = 0 := by simp [he]
          have hpos : 0 < (Ω' \ Ω).card := hemp.card_pos
          omega
        obtain ⟨qMax, hqMax, hqMax_ge⟩ := exists_max_image (Ω' \ Ω) s hemp
        have hq_not_Ω : qMax ∉ Ω := (mem_sdiff.mp hqMax).2
        have hle_left : ∑ p ∈ Ω' \ Ω, s p ≤ ((Ω' \ Ω).card : ℝ) * s qMax := by
          simpa [sum_const, nsmul_eq_mul] using sum_le_sum hqMax_ge
        have hle_right : ((Ω \ Ω').card : ℝ) * s qMax ≤ ∑ p ∈ Ω \ Ω', s p := by
          have hall : ∀ p ∈ Ω \ Ω', s qMax ≤ s p := fun p hp =>
            hdom p (mem_sdiff.mp hp).1 qMax hq_not_Ω
          simpa [sum_const, nsmul_eq_mul] using sum_le_sum hall
        have hcard_r : ((Ω' \ Ω).card : ℝ) ≤ ((Ω \ Ω').card : ℝ) := by exact_mod_cast hcard_diff
        have hmul_c : ((Ω' \ Ω).card : ℝ) * s qMax ≤ ((Ω \ Ω').card : ℝ) * s qMax :=
          mul_le_mul_of_nonneg_right hcard_r (hsnn qMax)
        linarith
      · rw [Finset.not_nonempty_iff_eq_empty] at hemp
        rw [hemp, sum_empty]
        have hnn : 0 ≤ ∑ p ∈ Ω \ Ω', s p := sum_nonneg fun p _ => hsnn p
        linarith
    have htot1 : ∑ p ∈ univ \ Ω, s p + ∑ p ∈ Ω, s p = ∑ p : Fin H.vocab × Fin H.d, s p :=
      sum_sdiff (subset_univ Ω)
    have htot2 : ∑ p ∈ univ \ Ω', s p + ∑ p ∈ Ω', s p = ∑ p : Fin H.vocab × Fin H.d, s p :=
      sum_sdiff (subset_univ Ω')
    linarith
  · intro V D r k₁ k₂ valB colIdxB rowPtrB hpos
    unfold lrsCsrBytes
    have h1 : valB * (V * r + D * r) + (valB + colIdxB) * k₁ + rowPtrB * (V + 1) ≤
        valB * (V * r + D * r) + (valB + colIdxB) * k₂ + rowPtrB * (V + 1) ↔
        (valB + colIdxB) * k₁ ≤ (valB + colIdxB) * k₂ := by omega
    rw [h1, Nat.mul_le_mul_left_iff hpos]
  · intro V D H_ex r k₁ k₂ valB colIdxB rowPtrB permB hpos
    unfold lrsHybridBytes
    exact (show _ ↔ (valB + colIdxB) * k₁ ≤ (valB + colIdxB) * k₂ by omega).trans
      (Nat.mul_le_mul_left_iff hpos)

/-! ## §2. Unified Hub Bundle, Exact Readiness Equivalence & Seven-Architecture Inheritance (`VAS04`–`VAS07`) -/

/-- Complete Unified Hub Backbone-vs-Vocabulary Allocation & Low-Rank + Sparse Vocabulary bundle for
a single architecture specification `H : ParetoHub.HubSpec`: packages `ready H = true`, Module #45's
complete `HubIteration2Bundle H` (transitively containing Modules #44 and #42), and all three new
Module #46 P0 #2 laws (`ComponentInteractionLaw H`, `ConvexAllocationLaw`, and
`LowRankSparseVocabLaw H`). -/
def HubVocabAllocationBundle (H : HubSpec) : Prop :=
  ready H = true ∧ HubIteration2Bundle H ∧ ComponentInteractionLaw H ∧
  ConvexAllocationLaw ∧ LowRankSparseVocabLaw H

/-- `VAS04`: Single-architecture Unified Hub inheritance: any `H : HubSpec` with
`ParetoHub.ready H = true` automatically inherits the complete `HubVocabAllocationBundle H`. -/
theorem inheritReady (H : HubSpec) (h : ready H = true) : HubVocabAllocationBundle H :=
  ⟨h, DenseToHybridIteration2.inheritReady H h, component_interaction_law H h,
   convex_budget_allocation, low_rank_plus_sparse_vocab H⟩

/-- `VAS05`: Exact biconditional packaging equivalence `HubVocabAllocationBundle H ↔ ready H = true`. -/
theorem bundle_iff (H : HubSpec) : HubVocabAllocationBundle H ↔ ready H = true :=
  ⟨fun h => h.1, inheritReady H⟩

/-- `VAS06`: List-wise transitive inheritance across any certified `hs.all ready = true` family. -/
theorem family (hs : List HubSpec) (h : hs.all ready = true) :
    ∀ H ∈ hs, HubVocabAllocationBundle H :=
  fun H hm => inheritReady H (List.all_eq_true.mp h H hm)

/-- `VAS07`: One-line transitive instantiation of `HubVocabAllocationBundle` across all seven frontier
and canonical Hub architectures in Module #38's `ParetoHub.readyLedger` (`hubQwen3508B`,
`hubQwen354B`, `hubQwen2505B`, `hubNemoChonk95B`, `hubDeepSeekV41`, `hubQwen38Flash180B`, and
`v80ParetoHubCanonical`) with zero per-architecture re-proofs. -/
theorem seven : ∀ H ∈ [hubQwen3508B, hubQwen354B, hubQwen2505B, hubNemoChonk95B,
    hubDeepSeekV41, hubQwen38Flash180B, v80ParetoHubCanonical], HubVocabAllocationBundle H :=
  family _ ParetoHub.readyLedger

/-! ## §3. Axiom-Free `Qwen3.5-0.8B` & `Qwen3.5-4B` Allocation & `E ≈ U V^T + S` Byte Ledgers (`VAS08`–`VAS10`) -/

/-- `VAS09`: Axiom-free kernel `decide` matched-budget `-20.025%` (`601,726,784` params)
backbone-vs-vocabulary allocation and BF16 `E ≈ U V^T + S` index+value byte ledger for
`Qwen3.5-0.8B` (`hubQwen3508B`: `tied = true`, `V = 248,320`, `d = 1,024`, tied vocab
`254,279,680`, core `498,113,344`, dense total `q35 hubQwen3508B 16 3584 = 752,393,024`, FFN group
cost `3 * 1,024 * 128 = 393,216`):
1. Four bit-exact equal-total (`601,726,784`, `5 * 601,726,784 ≤ 4 * 752,393,024`) allocations:
   - **Arm A (archived reference budget, `2.68%` core / `53.99%` vocab):** `34` FFN groups
     (`13,369,344`) + `116,982,784` vocab (`233,965,568 B` BF16);
   - **Arm B (proposed arithmetic design, `10.03%` core / `39.61%` vocab):** `127` FFN groups
     (`49,938,432`) + `153,551,872` vocab;
   - **Arm C (proposed arithmetic design, `15.00%` core / `29.87%` vocab):** `190` FFN groups
     (`74,711,040`) + `178,324,480` vocab (`356,648,960 B` BF16);
   - **Arm D (proposed arithmetic design, `19.97%` core / `20.13%` vocab):** `253` FFN groups
     (`99,483,648`) + `203,097,088` vocab;
2. Four proposed BF16 (`2 B` val + `2 B` `uint16` col + `4 B` `uint32` rowPtr, plus `4 B * V` perm
   map for Hybrid) `E ≈ U V^T + S` arithmetic layout designs certified valid (`lrsCsrValid`,
   `lrsHybridValid`) and bounded against Arm A (`233,965,568 B`) and Arm C (`356,648,960 B`).
Verifies arithmetic consistency and structural validity only. -/
theorem qwen35_0p8b_pareto_ledger :
    hubQwen3508B.vocab = 248320 ∧ hubQwen3508B.d = 1024 ∧ hubQwen3508B.tied = true ∧
    q35 hubQwen3508B 16 3584 = 752393024 ∧
    248320 * 1024 = 254279680 ∧ 498113344 + 254279680 = 752393024 ∧
    3 * 1024 * 128 = 393216 ∧
    (498113344 - 34 * 393216) + 116982784 = 601726784 ∧
    (498113344 - 127 * 393216) + 153551872 = 601726784 ∧
    (498113344 - 190 * 393216) + 178324480 = 601726784 ∧
    (498113344 - 253 * 393216) + 203097088 = 601726784 ∧
    5 * 601726784 ≤ 4 * 752393024 ∧
    lrsCsrValid 248320 1024 384 10368000 2 2 4 ∧
    lrsCsrBytes 248320 1024 384 10368000 2 2 4 = 233961476 ∧
    233961476 ≤ 2 * 116982784 ∧
    lrsCsrValid 248320 1024 640 9000000 2 2 4 ∧
    lrsCsrBytes 248320 1024 640 9000000 2 2 4 = 356153604 ∧
    356153604 ≤ 2 * 178324480 ∧
    lrsHybridValid 248320 1024 32768 256 12500000 2 2 4 4 ∧
    lrsHybridBytes 248320 1024 32768 256 12500000 2 2 4 4 = 229851268 ∧
    229851268 ≤ 2 * 116982784 ∧
    lrsHybridValid 248320 1024 65536 512 8000000 2 2 4 4 ∧
    lrsHybridBytes 248320 1024 65536 512 8000000 2 2 4 4 = 356161540 ∧
    356161540 ≤ 2 * 178324480 := by
  unfold lrsCsrValid lrsHybridValid
  decide

/-- `VAS10`: Axiom-free kernel `decide` matched-budget `-20.02%` (`≤ 3,363,952,640` params)
backbone-vs-vocabulary allocation and BF16 `E ≈ U V^T + S` byte ledger for `Qwen3.5-4B`
(`hubQwen354B`: `tied = true`, `V = 248,320`, `d = 2,560`, tied vocab `635,699,200`, core
`3,570,052,096`, dense total `q35 hubQwen354B 32 9216 = 4,205,751,296`, FFN group cost
`3 * 2,560 * 128 = 983,040`):
1. **Archived Iter-5 reference budget (`q4A = 3,363,952,640`):** retains `294,267,904` vocabulary
   parameters (`Sub5.fourTierVocabParams`), an exact **`53.71%`** vocabulary reduction
   (`341,431,296 / 635,699,200 = 53.709568...%`, certified by integer rounding bounds below);
2. **Balanced `20%/20%` proposed arithmetic design:** `726` FFN groups (`713,687,040` = `19.99%` of
   core) + `507,587,584` vocab (`20.15%` vocab cut) = exact `3,363,952,640`;
3. **Full-vocabulary proposed arithmetic design (`0%` vocab parameter cut):** `857` FFN groups
   (`842,465,280` = `23.60%` of core, certified by integer rounding bounds below) + full
   `635,699,200` vocabulary capacity = `3,363,286,016 < 3,363,952,640` (strictly `< 80%` of
   `4,205,751,296`; preserves original vocabulary rows bit-exact when the teacher embedding matrix
   is copied unchanged);
4. **Proposed 4B BF16 `E ≈ U V^T + S` CSR arithmetic design** under the `20%` vocab cut (`r = 1,920`,
   `k_nnz = 12,000,000` sparse corrections, `lrsCsrValid` certified, `1,012,372,484 B ≤
   1,015,175,168 B`).
Verifies arithmetic consistency and structural validity only. -/
theorem qwen35_4b_pareto_ledger :
    hubQwen354B.vocab = 248320 ∧ hubQwen354B.d = 2560 ∧ hubQwen354B.tied = true ∧
    q35 hubQwen354B 32 9216 = 4205751296 ∧ q4A = 3363952640 ∧
    Sub5.fourTierVocabParams 32768 2560 26944 40416 67360 80832 1600 1120 880 720 = 294267904 ∧
    53705 * 635699200 ≤ 100000 * (635699200 - 294267904) ∧
    100000 * (635699200 - 294267904) < 53715 * 635699200 ∧
    248320 * 2560 = 635699200 ∧ 3570052096 + 635699200 = 4205751296 ∧
    3 * 2560 * 128 = 983040 ∧
    (3570052096 - 726 * 983040) + 507587584 = 3363952640 ∧
    5 * 3363952640 ≤ 4 * 4205751296 ∧
    (3570052096 - 857 * 983040) + 635699200 = 3363286016 ∧
    23595 * 3570052096 ≤ 100000 * (857 * 983040) ∧
    100000 * (857 * 983040) < 23605 * 3570052096 ∧
    3363286016 < 3363952640 ∧ 5 * 3363286016 ≤ 4 * 4205751296 ∧
    lrsCsrValid 248320 2560 1920 12000000 2 2 4 ∧
    lrsCsrBytes 248320 2560 1920 12000000 2 2 4 = 1012372484 ∧
    1012372484 ≤ 2 * 507587584 := by
  unfold lrsCsrValid
  decide

/-- `VAS08`: Exact `Qwen3.5-0.8B` & `Qwen3.5-4B` Hub-to-Ledger Consistency Bridge conjoining
transitive Hub inheritance (`seven`) for BOTH `hubQwen3508B` and `hubQwen354B` with their tied-
vocab flags, Module #38 ledger evaluators (`q35`, `q4A`, `Sub5.fourTierVocabParams`), matched-
budget parameter designs, and `E ≈ U V^T + S` CSR byte ledgers (conjoins inheritance and arithmetic
identities without constructing an operational compressed Hub spec). -/
theorem qwen35_vas_bridge :
    HubVocabAllocationBundle hubQwen3508B ∧
    HubVocabAllocationBundle hubQwen354B ∧
    hubQwen3508B.tied = true ∧
    q35 hubQwen3508B 16 3584 = 752393024 ∧
    (498113344 - 190 * 393216) + 178324480 = 601726784 ∧
    lrsCsrBytes 248320 1024 640 9000000 2 2 4 = 356153604 ∧
    hubQwen354B.tied = true ∧
    q35 hubQwen354B 32 9216 = 4205751296 ∧
    q4A = 3363952640 ∧
    Sub5.fourTierVocabParams 32768 2560 26944 40416 67360 80832 1600 1120 880 720 = 294267904 ∧
    (3570052096 - 726 * 983040) + 507587584 = 3363952640 ∧
    (3570052096 - 857 * 983040) + 635699200 = 3363286016 ∧
    lrsCsrBytes 248320 2560 1920 12000000 2 2 4 = 1012372484 := by
  rcases qwen35_0p8b_pareto_ledger with
    ⟨_, _, ht08, hq08, _, _, _, _, _, hArmC, _, _, _, _, _, _, hCsr08, _⟩
  rcases qwen35_4b_pareto_ledger with
    ⟨_, _, ht4, hq4, hq4A, hVoc4, _, _, _, _, _, hBal4, _, hFull4, _, _, _, _, _, hCsr4, _⟩
  exact ⟨seven hubQwen3508B (by simp), seven hubQwen354B (by simp),
    ht08, hq08, hArmC, hCsr08, ht4, hq4, hq4A, hVoc4, hBal4, hFull4, hCsr4⟩

end
end Chord.V80.VocabAllocationSparse
