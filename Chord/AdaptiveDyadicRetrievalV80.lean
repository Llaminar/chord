-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.SubquadraticGroupedPagedV73

/-!
# Chord v8.0 Module #41 — Adaptive Query-Dependent Dyadic Retrieval

First-principles exact-real, combinatorial, and asymptotic formalization of Chord v8.0's
exact-envelope branch-and-bound adaptive dyadic attention and query-dependent page refinement
(`namespace Chord.V80.AdaptiveRetrieval`, `trustLevel = 0`, zero `sorry`, standard axioms only):

1. **Failure-Mode Lower Bounds (§1):**
   - `dilution_mean_shift` and `dilution_merge_halving`: exact `Δ / N` mean-pooling dilution and
     halving per binary merge.
   - `static_mean_dilution_miss` and `static_mean_dilution_row_miss`: scalar feasibility plus an
     explicit feasible token row `I = range m` (`(b + 1) * N ≤ m`) exhibiting dense margin `≥ M`,
     actual dense `prob ≥ 1 - α`, `b` disjoint equal-size distractor blocks, and strict exclusion
     (`b ≤ rank0`) by any top-`b` mean router.
   - `static_promotion_omission` and `residual_selectivity_collapse`: deterministic basis-key
     omission for any query-independent top-`K` selection (`K < d`) and exact `1 / |R| ≤ 1 / 2`
     uniform residual value average.
2. **Whole-Interval Causal Dyadic Cover & Disjoint Refinement (§2):**
   - `refineCover`, `expandPage`, `splitBlock`: exact disjoint `Cover` preservation under arbitrary
     cell refinement, binary dyadic block split (`+1` cell), and leaf page expansion (`+|u| - 1`).
   - `wholeCut_cover`, `wholeGroups_cover`, `wholeGroups_at_query`, `wholeGroups_remote_dyadic`:
     exact unpromoted whole-interval causal dyadic cover for a supplied run start `s ≤ t`, with
     every nonsingleton cell classified as an aligned `dyadicBlock (s + sinks m) ℓ j`.
3. **Exact Envelope Semilattice / Option Monoid, 2D Circular Tightening & Counterexample (§3):**
   - `boxU_eq_center_radius`, `boxMerge_assoc`/`comm`/`idem`, `boxOn_merge`, `optBoxMerge_*`:
     exact bottom-up join-semilattice on `Box d` and monoid with identity `none` on `Option (Box d)`.
   - `mergeNested`, `ballMono`, `ballBoth`, `ballPoint`, `enclosed`, `pointExact`, `combinedMono`,
     `mean_inner_eq_meanLogit`: exact nested Euclidean ball + combined AABB/ball soundness,
     monotonicity, leaf exactness, and vector-mean linearity (constant work in node count for
     fixed dimension `d`).
   - `exact_radius_not_monotone`: explicit empirical 4-token child / 8-token parent sample witness
     verifying `v ⊆ u`, exact empirical means (`3/2` vs `1`), exact empirical max radii (`3/2` vs
     `1`), and strict monotonicity violation `ballU q parent < ballU q child` (`2 < 3`).
   - `pairCircle_sound`, `pairBound_sound`, `pairBound_le_box`: 2-coordinate circular norm
     intersection never looser than the 2D box upper bound.
4. **Zero False Pruning, Exact Rank Order, Budget Capacity & Summary Collision (§4):**
   - `safe`, `stopped`: conditional 100% exact argmax singleton coverage under strict threshold
     pruning (`U u < θ ≤ x i`).
   - `orderRank`, `top_selected_card`: exact bijection identifying any order-preserving position
     with `rank0`, and exact capacity enforcement `s.selected.card = min s.frontier.card s.cap`
     under injective immutable IDs (`Set.InjOn idn s.frontier`).
   - `pathIff`, `pathIff_budgeted`, `path_sufficient_competitor_count`: conditional iff path-rank
     criterion with budget capacity enforcement and sufficient competitor-count test.
   - `indistinguishable_summary_obstruction`: explicit 4-token decoy vs target pages in `ℝ²`
     sharing identical AABB, zero vector sum, and squared norms while separating scores (`0` vs `2`).
5. **Exact Partition-Function Sandwich, TV, Value Output & Forward KL Bounds (§5):**
   - `jensenCell`, `sandwich`, `closedBound`, `errorBounds`, `errorBounds_perCell`,
     `errorBounds_combined`, `valueBound`, `compressed_group_output_eq`: exact closed-form TV,
     value-norm, and forward-KL certificates (combining clipped global and per-cell bounds via
     `min`), plus exact equality between compressed log-count-corrected cell-mean output and
     expanded token-level `prob I y` output.
   - `kl_unbounded_from_mass_alone`: constructive witness exporting a full `Approx` certificate
     proving certified residual mass `eta ≤ ε₀` alone admits no finite forward-KL bound without
     controlling score spread.
6. **Two-Sided Prefill & Decode Complexity, Memory & Asymptotic Crossover (§6):**
   - `splitBound`, `fullQuota_level_eq`, `fullQuota_opens`, `closeBound`, `bytesBound`: exact
     split cap, full-quota opening count `min B n`, amortized tree closures `≤ 2 * (T / 16)`, and
     linear stored tree payload bound.
   - `rowAndTotal`: exact two-sided `IsTheta` complexity `Θ(log T + B)` per query and
     `Θ(T * (log T + B))` prefill under the padded work-unit model whenever `B(T) ≤ pages (T / 2)`.
   - `eventuallyFaster`: strict subquadratic separation `totalUnits = o(T²)` and eventual strict
     crossover `totalUnits < dense T` whenever `B(T) = o(T)`.
-/

open Finset Filter Topology Asymptotics
open Chord.V73.GroupedPaged.Subquadratic

namespace Chord.V80.AdaptiveRetrieval
noncomputable section

/-- A nonempty or empty finite set of token positions. -/
abbrev Cell := Finset ℕ

/-- Score mean over a finite token cell `u`. -/
def meanLogit (x : ℕ → ℝ) (u : Cell) : ℝ := (∑ i ∈ u, x i) / u.card

/-! ## §1. Failure-Mode Lower Bounds (Mean Dilution & Static Promotion) -/

/-- Replacing one token's score `x i₀` by `x i₀ + Δ` inside a cell `u` shifts `meanLogit` by
exactly `Δ / u.card`. -/
theorem dilution_mean_shift (x : ℕ → ℝ) (u : Cell) {i₀ : ℕ} (hi₀ : i₀ ∈ u) (Δ : ℝ) :
    meanLogit (Function.update x i₀ (x i₀ + Δ)) u = meanLogit x u + Δ / u.card := by
  classical
  have hsum :
      (∑ i ∈ u, Function.update x i₀ (x i₀ + Δ) i) = (∑ i ∈ u, x i) + Δ := by
    rw [← add_sum_erase _ _ hi₀, ← add_sum_erase _ x hi₀, Function.update_self]
    have heq :
        ∑ i ∈ u.erase i₀, Function.update x i₀ (x i₀ + Δ) i = ∑ i ∈ u.erase i₀, x i := by
      apply sum_congr rfl
      intro i hi
      exact Function.update_of_ne (mem_erase.mp hi).1 _ _
    rw [heq]
    ring
  unfold meanLogit
  rw [hsum, add_div]

/-- Merging two equal-size disjoint cells `(u, v)` halves a single-token shift from `Δ / N` to
`Δ / (2 * N)`. -/
theorem dilution_merge_halving (x : ℕ → ℝ) {u v : Cell} (hd : Disjoint u v)
    (hcard : u.card = v.card) {i₀ : ℕ} (hi₀ : i₀ ∈ u) (Δ : ℝ) :
    meanLogit (Function.update x i₀ (x i₀ + Δ)) (u ∪ v) - meanLogit x (u ∪ v) =
      (meanLogit (Function.update x i₀ (x i₀ + Δ)) u - meanLogit x u) / 2 := by
  have h1 := dilution_mean_shift x (u ∪ v) (mem_union_left v hi₀) Δ
  have h2 := dilution_mean_shift x u hi₀ Δ
  rw [h1, h2, card_union_of_disjoint hd, ← hcard]
  push_cast
  ring

/-- Scalar amplitude feasibility lemma for mean-pooling dilution (`N ≥ 2`, `τ > 0`, `0 < α < 1`,
`1 / N < c < 1`): yields `A > 0` satisfying `M ≤ A - c * A`, the dense probability lower bound
surrogate `1 - α ≤ 1 / (1 + (m - 1) * exp(-(1 - c) * A / τ))`, and `A / N < c * A`. See
`static_mean_dilution_row_miss` (after `prob` and `rank0`) for the full feasible token-row witness
with actual dense `prob`, disjoint competing blocks, and deterministic top-`b` exclusion. -/
theorem static_mean_dilution_miss {N m : ℕ} (hN : 2 ≤ N)
    {τ M α c : ℝ} (hτ : 0 < τ) (hα0 : 0 < α) (hα1 : α < 1)
    (hc1 : (1 : ℝ) / N < c) (hc2 : c < 1) :
    ∃ A : ℝ, 0 < A ∧
      M ≤ A - c * A ∧
      1 - α ≤ 1 / (1 + ((m - 1 : ℕ) : ℝ) * Real.exp (-((1 - c) * A) / τ)) ∧
      A / N < c * A := by
  have h1c : 0 < 1 - c := sub_pos.mpr hc2
  let B : ℝ := max (max 1 M) (τ * Real.log ((((m - 1 : ℕ) : ℝ) + 1) * (1 - α) / α) + 1)
  have hBpos : 0 < B := lt_of_lt_of_le (by norm_num) ((le_max_left 1 M).trans (le_max_left _ _))
  refine ⟨B / (1 - c), div_pos hBpos h1c, ?_, ?_, ?_⟩
  · have hmul : B / (1 - c) - c * (B / (1 - c)) = B := by
      field_simp [h1c.ne']
    rw [hmul]
    exact (le_max_right 1 M).trans (le_max_left _ _)
  · have hmul : (1 - c) * (B / (1 - c)) = B := mul_div_cancel₀ B h1c.ne'
    rw [hmul]
    have hlog_le : τ * Real.log ((((m - 1 : ℕ) : ℝ) + 1) * (1 - α) / α) ≤ B := by
      have htmp : τ * Real.log ((((m - 1 : ℕ) : ℝ) + 1) * (1 - α) / α) + 1 ≤ B := le_max_right _ _
      linarith
    have hdiv_le : Real.log ((((m - 1 : ℕ) : ℝ) + 1) * (1 - α) / α) ≤ B / τ :=
      (le_div_iff₀ hτ).mpr (by linarith)
    have harg_pos : 0 < ((((m - 1 : ℕ) : ℝ) + 1) * (1 - α) / α) := by
      have hm0 : (0 : ℝ) < ((m - 1 : ℕ) : ℝ) + 1 := by positivity
      exact div_pos (mul_pos hm0 (sub_pos.mpr hα1)) hα0
    have hexp_ge : ((((m - 1 : ℕ) : ℝ) + 1) * (1 - α) / α) ≤ Real.exp (B / τ) := by
      rw [← Real.exp_log harg_pos]
      exact Real.exp_le_exp.mpr hdiv_le
    have hneg_exp : Real.exp (-B / τ) ≤ α / ((((m - 1 : ℕ) : ℝ) + 1) * (1 - α)) := by
      rw [neg_div, Real.exp_neg]
      have h1 : (Real.exp (B / τ))⁻¹ ≤ ((((m - 1 : ℕ) : ℝ) + 1) * (1 - α) / α)⁻¹ :=
        inv_anti₀ harg_pos hexp_ge
      simpa [inv_div] using h1
    have hterm :
        ((m - 1 : ℕ) : ℝ) * Real.exp (-B / τ) ≤ α / (1 - α) := by
      have hm_le : ((m - 1 : ℕ) : ℝ) ≤ ((m - 1 : ℕ) : ℝ) + 1 := by linarith
      have hm_nonneg : (0 : ℝ) ≤ ((m - 1 : ℕ) : ℝ) := Nat.cast_nonneg _
      have hm1_pos : (0 : ℝ) < ((m - 1 : ℕ) : ℝ) + 1 := by positivity
      calc
        ((m - 1 : ℕ) : ℝ) * Real.exp (-B / τ)
            ≤ ((m - 1 : ℕ) : ℝ) * (α / ((((m - 1 : ℕ) : ℝ) + 1) * (1 - α))) :=
          mul_le_mul_of_nonneg_left hneg_exp hm_nonneg
        _ ≤ (((m - 1 : ℕ) : ℝ) + 1) * (α / ((((m - 1 : ℕ) : ℝ) + 1) * (1 - α))) :=
          mul_le_mul_of_nonneg_right hm_le (div_nonneg hα0.le (mul_nonneg hm1_pos.le (sub_pos.mpr hα1).le))
        _ = α / (1 - α) := by
          field_simp [hm1_pos.ne', (sub_pos.mpr hα1).ne']
    have hden_le : 1 + ((m - 1 : ℕ) : ℝ) * Real.exp (-B / τ) ≤ 1 / (1 - α) := by
      have hsum : 1 + α / (1 - α) = 1 / (1 - α) := by
        field_simp [(sub_pos.mpr hα1).ne']
        ring
      linarith
    have hden_pos : 0 < 1 + ((m - 1 : ℕ) : ℝ) * Real.exp (-B / τ) := by positivity
    have h1a : 0 < 1 - α := sub_pos.mpr hα1
    rw [le_div_iff₀ hden_pos]
    have hmul_le := mul_le_mul_of_nonneg_left hden_le h1a.le
    rw [mul_one_div_cancel h1a.ne'] at hmul_le
    exact hmul_le
  · have hApos : 0 < B / (1 - c) := div_pos hBpos h1c
    have hNpos : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
    rw [div_eq_mul_inv, mul_comm (B / (1 - c))]
    have hinv : (N : ℝ)⁻¹ < c := by simpa [one_div] using hc1
    exact mul_lt_mul_of_pos_right hinv hApos

/-- Standard basis vector `e_j` in `EuclideanSpace ℝ (Fin d)`. -/
def stdBasis {d : ℕ} (j : Fin d) : EuclideanSpace ℝ (Fin d) :=
  WithLp.toLp 2 (fun a => if a = j then (1 : ℝ) else 0)

theorem inner_stdBasis {d : ℕ} (j i : Fin d) :
    inner ℝ (stdBasis j) (stdBasis i) = if i = j then (1 : ℝ) else 0 := by
  rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct]
  simp only [stdBasis, star_trivial]
  by_cases h : i = j
  · subst h
    rw [ite_eq_left rfl]
    rw [Finset.sum_eq_single i]
    · simp
    · intro a _ hne
      simp [hne]
    · intro hi
      exact (hi (mem_univ i)).elim
  · rw [ite_eq_right h]
    apply Finset.sum_eq_zero
    intro a _
    by_cases ha : a = i
    · subst ha
      simp [h]
    · simp [ha]

/-- Query-independent static promotion omission: for any `K < d` and any fixed query-independent
selection `S : Finset (Fin d)` of at most `K` promoted positions among `d` orthonormal basis keys,
there exists an omitted key `j ∉ S` such that querying `q = A • e_j` scores `A` on the omitted
key and `0` on every promoted key (for any margin `A > 0`). -/
theorem static_promotion_omission {d K : ℕ} (hKd : K < d) (S : Finset (Fin d))
    (hS : S.card ≤ K) (A : ℝ) :
    ∃ j : Fin d, j ∉ S ∧
      inner ℝ (A • stdBasis j) (stdBasis j) = A ∧
      ∀ i ∈ S, inner ℝ (A • stdBasis j) (stdBasis i) = 0 := by
  have hlt : S.card < (Finset.univ : Finset (Fin d)).card := by
    rw [Finset.card_univ, Fintype.card_fin]
    omega
  have hne : (Finset.univ \ S).Nonempty := by
    rw [← card_pos, card_sdiff_of_subset (subset_univ S)]
    omega
  obtain ⟨j, hj⟩ := hne
  have hjnot : j ∉ S := (mem_sdiff.mp hj).2
  refine ⟨j, hjnot, ?_, ?_⟩
  · rw [inner_smul_left, conj_trivial, inner_stdBasis, ite_eq_left rfl, mul_one]
  · intro i hi
    have hne' : i ≠ j := fun h => hjnot (h ▸ hi)
    rw [inner_smul_left, conj_trivial, inner_stdBasis, ite_eq_right hne', mul_zero]

/-- Residual selectivity collapse: on any nontrivial residual cell `R` (`2 ≤ R.card`), assigning
value `1` to one needle `i₀ ∈ R` and `0` elsewhere forces the uniform residual value to equal
`1 / R.card ≤ 1 / 2`, regardless of the logit weight placed on `R`. -/
theorem residual_selectivity_collapse (R : Cell) (hR : 2 ≤ R.card) {i₀ : ℕ} (hi₀ : i₀ ∈ R) :
    let v : ℕ → ℝ := fun i => if i = i₀ then 1 else 0
    (∑ i ∈ R, v i) / R.card = 1 / R.card ∧ (∑ i ∈ R, v i) / R.card ≤ (1 : ℝ) / 2 := by
  intro v
  have hsum : (∑ i ∈ R, v i) = 1 := by
    rw [Finset.sum_eq_single i₀]
    · simp [v]
    · intro i _ hne
      simp [v, hne]
    · intro h
      exact (h hi₀).elim
  rw [hsum]
  refine ⟨rfl, ?_⟩
  have h2 : (2 : ℝ) ≤ R.card := by exact_mod_cast hR
  exact one_div_le_one_div_of_le (by norm_num) h2

/-! ## §2. Whole-Interval Causal Dyadic Cover & Exact Disjoint Refinement -/

/-- Replace a cell `u ∈ C` by a refined cover `D` of `u`. -/
def replaceCell (C : Cells) (u : Cell) (D : Cells) : Cells :=
  C.erase u ∪ D

/-- Exact disjoint `Cover` preservation under replacing any cell `u ∈ C` by a cover `D` of `u`. -/
theorem refineCover {C D : Cells} {I u : Cell} {n r : ℕ}
    (c : Cover C I n) (hu : u ∈ C) (d : Cover D u r) :
    Cover (replaceCell C u D) I (n - 1 + r) := by
  have e : Cover (C.erase u) (I \ u) (n - 1) := by
    constructor
    · rw [card_erase_of_mem hu, c.size]
    · exact fun g hg => c.live g (mem_erase.mp hg).2
    · intro g hg i hi
      obtain ⟨hne, h⟩ := mem_erase.mp hg
      exact mem_sdiff.mpr ⟨c.inside g h hi,
        fun hj => hne (c.unique g h u hu i hi hj)⟩
    · intro i hi
      obtain ⟨hI, hn⟩ := mem_sdiff.mp hi
      obtain ⟨g, hg, h⟩ := c.total i hI
      exact ⟨g, mem_erase.mpr ⟨by rintro rfl; exact hn h, hg⟩, h⟩
    · exact fun g hg k hk =>
        c.unique g (mem_erase.mp hg).2 k (mem_erase.mp hk).2
  have hd : Disjoint (I \ u) u :=
    disjoint_left.mpr fun _ hi => (mem_sdiff.mp hi).2
  have h := e.join d hd
  rw [sdiff_union_of_subset (c.inside u hu)] at h
  exact h

/-- Opening a closed cell `u ∈ C` into exact singleton tokens `atoms u` preserves `Cover` and
changes cardinality to `n - 1 + u.card`. -/
theorem expandPage {C : Cells} {I u : Cell} {n : ℕ}
    (c : Cover C I n) (hu : u ∈ C) :
    Cover (replaceCell C u (atoms u)) I (n - 1 + u.card) :=
  refineCover c hu (atoms_cover u)

/-- Splitting an aligned internal dyadic block `dyadicBlock a (l + 1) j ∈ C` into its two
disjoint children preserves `Cover` and increases cardinality by exactly `+1`. -/
theorem splitBlock {C : Cells} {I : Cell} {n a l j : ℕ}
    (c : Cover C I n) (hu : dyadicBlock a (l + 1) j ∈ C) :
    Cover (replaceCell C (dyadicBlock a (l + 1) j)
      ({dyadicBlock a l (2 * j)} ∪ {dyadicBlock a l (2 * j + 1)})) I (n + 1) := by
  have one (i : ℕ) : Cover {dyadicBlock a l i} (dyadicBlock a l i) 1 := by
    have h : (dyadicBlock a l i).Nonempty := by
      rw [← card_pos, dyadicBlock_card]
      positivity
    constructor <;> simp [h]
  have d := (one (2 * j)).join (one (2 * j + 1)) (dyadicBlock_disjoint a l j)
  rw [dyadicBlock_union] at d
  have hn : 0 < n := c.size ▸ card_pos.mpr ⟨_, hu⟩
  have h := refineCover c hu d
  rwa [show n - 1 + (1 + 1) = n + 1 by omega] at h

/-- Emit `n` consecutive unpromoted whole-interval blocks of width `w` starting at `a`. -/
def wholeWide (a w : ℕ) : ℕ → Cells
  | 0 => ∅
  | n + 1 => wholeWide a w n ∪ {Ico (a + w * n) (a + w * (n + 1))}

theorem wholeWide_cover (a w n : ℕ) (hw : 0 < w) :
    Cover (wholeWide a w n) (Ico a (a + w * n)) n := by
  induction n with
  | zero => constructor <;> simp [wholeWide]
  | succ n ih =>
    have hs : a + w * (n + 1) = a + w * n + w := by ring
    have hne : (Ico (a + w * n) (a + w * (n + 1))).Nonempty := by
      rw [← card_pos, Nat.card_Ico, hs]
      omega
    have one : Cover {Ico (a + w * n) (a + w * (n + 1))}
        (Ico (a + w * n) (a + w * (n + 1))) 1 := by
      constructor <;> simp [hne]
    rw [wholeWide]
    exact ih.adj one (by omega) (by omega)

/-- Unpromoted whole-interval binary dyadic cut over `d` levels starting from `n` base pages. -/
def wholeCut (a : ℕ) : ℕ → ℕ → ℕ → Cells
  | 0, _, _ => ∅
  | d + 1, w, n => wholeCut a d (2 * w) (older n) ∪ wholeWide (a + 2 * w * older n) w (keep n)

theorem wholeCut_cover (a d w n : ℕ) (hw : 0 < w) (hd : n < 2 ^ d) :
    Cover (wholeCut a d w n) (Ico a (a + w * n)) (nodes d n) := by
  induction d generalizing w n with
  | zero =>
    have hn : n = 0 := by
      simp only [pow_zero] at hd
      omega
    subst hn
    constructor <;> simp [wholeCut, nodes]
  | succ d ih =>
    have hrec : 2 * older n + keep n = n := by
      unfold keep older
      omega
    have hlt : older n < 2 ^ d := by
      unfold older
      rw [pow_succ] at hd
      omega
    have hc := ih (2 * w) (older n) (by omega) hlt
    have hw' := wholeWide_cover (a + 2 * w * older n) w (keep n) hw
    have ha : a ≤ a + 2 * w * older n := by omega
    have hb : a + 2 * w * older n ≤ a + 2 * w * older n + w * keep n := by omega
    have hcomb := hc.adj hw' ha hb
    have hend : a + 2 * w * older n + w * keep n = a + w * n := by
      calc
        a + 2 * w * older n + w * keep n = a + w * (2 * older n + keep n) := by ring
        _ = a + w * n := by rw [hrec]
    rw [hend] at hcomb
    simpa [wholeCut, nodes, Nat.add_comm] using hcomb

/-- Exact number of cells in the initial unpromoted causal whole-interval partition of length `m`. -/
def wholeCost (m : ℕ) : ℕ :=
  sinks m + nodes (depth m) (pages m) + (m - (sinks m + 16 * pages m))

/-- Initial unpromoted whole-interval causal partition of `Ico s (s + m)` into direct sinks,
whole-interval remote dyadic blocks (eligible for `splitBlock` / `expandPage`), and exact local
suffix singletons. -/
def wholeGroups (s m : ℕ) : Cells :=
  atoms (Ico s (s + sinks m)) ∪
    wholeCut (s + sinks m) (depth m) 16 (pages m) ∪
    atoms (Ico (s + sinks m + 16 * pages m) (s + m))

private theorem pages_lt_pow_depth (m : ℕ) : pages m < 2 ^ depth m := by
  unfold depth pages
  by_cases h0 : m / 16 = 0
  · have : (m - 260) / 16 = 0 := by omega
    rw [this]
    positivity
  · have hle : (m - 260) / 16 ≤ m / 16 := Nat.div_le_div_right (by omega)
    have hlt : m / 16 < 2 ^ (Nat.log 2 (m / 16) + 1) := Nat.lt_pow_succ_log_self (by decide) _
    omega

/-- Exact disjoint cover of `Ico s (s + m)` by `wholeGroups s m`. -/
theorem wholeGroups_cover (s m : ℕ) :
    Cover (wholeGroups s m) (Ico s (s + m)) (wholeCost m) := by
  have h1 : Cover (atoms (Ico s (s + sinks m))) (Ico s (s + sinks m)) (sinks m) := by
    have h := atoms_cover (Ico s (s + sinks m))
    rwa [Nat.card_Ico, show s + sinks m - s = sinks m by omega] at h
  have h2 : Cover (wholeCut (s + sinks m) (depth m) 16 (pages m))
      (Ico (s + sinks m) (s + sinks m + 16 * pages m)) (nodes (depth m) (pages m)) :=
    wholeCut_cover (s + sinks m) (depth m) 16 (pages m) (by decide) (pages_lt_pow_depth m)
  have hle_m : sinks m + 16 * pages m ≤ m := by
    unfold sinks pages
    omega
  have h3 : Cover (atoms (Ico (s + sinks m + 16 * pages m) (s + m)))
      (Ico (s + sinks m + 16 * pages m) (s + m)) (m - (sinks m + 16 * pages m)) := by
    have h := atoms_cover (Ico (s + sinks m + 16 * pages m) (s + m))
    rwa [Nat.card_Ico, show s + m - (s + sinks m + 16 * pages m) = m - (sinks m + 16 * pages m) by omega] at h
  have h12 := h1.adj h2 (by omega) (by omega)
  have h123 := h12.adj h3 (by omega) (by omega)
  simpa [wholeGroups, wholeCost] using h123

/-- Inclusive absolute query coordinates `[s, t]` in a document starting at `s`: `wholeGroups`
yields an exact disjoint causal cover whose remote blocks are unpromoted aligned intervals ready
for adaptive `splitBlock` / `expandPage` refinement. -/
theorem wholeGroups_at_query {s t : ℕ} (h : s ≤ t) :
    Cover (wholeGroups s (t + 1 - s)) (Icc s t) (wholeCost (t + 1 - s)) := by
  have hu := wholeGroups_cover s (t + 1 - s)
  have hi : Ico s (s + (t + 1 - s)) = Icc s t := by
    ext i
    simp only [mem_Ico, mem_Icc]
    omega
  rwa [hi] at hu

private theorem wholeWide_dyadic (base ℓ k m₀ : ℕ) :
    ∀ g ∈ wholeWide (base + (16 * 2 ^ ℓ) * m₀) (16 * 2 ^ ℓ) k,
      ∃ j', g = dyadicBlock base ℓ j' := by
  induction k with
  | zero => intro g hg; simp [wholeWide] at hg
  | succ k ih =>
    intro g hg
    rw [wholeWide] at hg
    rcases mem_union.mp hg with h1 | h2
    · exact ih g h1
    · refine ⟨m₀ + k, ?_⟩
      rw [mem_singleton.mp h2]
      unfold dyadicBlock
      congr 1 <;> ring

private theorem wholeCut_dyadic (base d ℓ n : ℕ) :
    ∀ g ∈ wholeCut base d (16 * 2 ^ ℓ) n,
      ∃ ℓ' j', g = dyadicBlock base ℓ' j' := by
  induction d generalizing ℓ n with
  | zero => intro g hg; simp [wholeCut] at hg
  | succ d ih =>
    intro g hg
    rw [wholeCut] at hg
    rcases mem_union.mp hg with h1 | h2
    · have hw : 2 * (16 * 2 ^ ℓ) = 16 * 2 ^ (ℓ + 1) := by rw [pow_succ]; ring
      rw [hw] at h1
      exact ih (ℓ + 1) (older n) g h1
    · have hbase : base + 2 * (16 * 2 ^ ℓ) * older n = base + 16 * 2 ^ ℓ * (2 * older n) := by ring
      rw [hbase] at h2
      obtain ⟨j', hj'⟩ := wholeWide_dyadic base ℓ (keep n) (2 * older n) g h2
      exact ⟨ℓ, j', hj'⟩

/-- Every nonsingleton cell emitted by `wholeGroups s m` is an aligned dyadic block
`dyadicBlock (s + sinks m) ℓ' j'`, ready for direct `splitBlock` / `expandPage` refinement. -/
theorem wholeGroups_remote_dyadic (s m : ℕ) :
    ∀ g ∈ wholeGroups s m, 1 < g.card → ∃ ℓ' j', g = dyadicBlock (s + sinks m) ℓ' j' := by
  intro g hg hcard
  unfold wholeGroups at hg
  rcases mem_union.mp hg with h12 | h3
  · rcases mem_union.mp h12 with h1 | h2
    · obtain ⟨i, _, rfl⟩ := mem_image.mp h1
      simp at hcard
    · simpa using wholeCut_dyadic (s + sinks m) (depth m) 0 (pages m) g (by simpa using h2)
  · obtain ⟨i, _, rfl⟩ := mem_image.mp h3
    simp at hcard

/-! ## §3. Exact Envelope Semilattice / Option Monoid, Nested Ball & 2D Circular Bounds -/

/-- `d`-dimensional real Euclidean key/query space. -/
abbrev Vec (d : ℕ) := EuclideanSpace ℝ (Fin d)

variable {d : ℕ}

/-- Coordinatewise axis-aligned bounding box (AABB) in `ℝ^d`. Validity (`∀ a, b.lo a ≤ b.hi a`) is
assumed explicitly where needed. -/
structure Box (d : ℕ) where
  /-- Coordinatewise lower endpoint. -/
  lo : Fin d → ℝ
  /-- Coordinatewise upper endpoint. -/
  hi : Fin d → ℝ

/-- Exact AABB of a nonempty token cell `u` under key map `k : ℕ → Vec d`. -/
def boxOn (k : ℕ → Vec d) (u : Cell) (h : u.Nonempty) : Box d :=
  ⟨fun a => u.inf' h (fun i => k i a), fun a => u.sup' h (fun i => k i a)⟩

/-- Join-semilattice merge operator for two AABB envelopes (`O(1)` in node count for fixed `d`). -/
def boxMerge (v w : Box d) : Box d :=
  ⟨fun a => min (v.lo a) (w.lo a), fun a => max (v.hi a) (w.hi a)⟩

theorem boxMerge_assoc (a b c : Box d) :
    boxMerge (boxMerge a b) c = boxMerge a (boxMerge b c) := by
  cases a; cases b; cases c
  simp only [boxMerge, Box.mk.injEq]
  exact ⟨funext fun i => min_assoc _ _ _, funext fun i => max_assoc _ _ _⟩

theorem boxMerge_comm (a b : Box d) : boxMerge a b = boxMerge b a := by
  cases a; cases b
  simp only [boxMerge, Box.mk.injEq]
  exact ⟨funext fun i => min_comm _ _, funext fun i => max_comm _ _⟩

theorem boxMerge_idem (a : Box d) : boxMerge a a = a := by
  cases a
  simp only [boxMerge, Box.mk.injEq]
  exact ⟨funext fun i => min_self _, funext fun i => max_self _⟩

/-- Monoid merge on `Option (Box d)` with `none` representing the empty-cell identity. -/
def optBoxMerge : Option (Box d) → Option (Box d) → Option (Box d)
  | none, y => y
  | x, none => x
  | some a, some b => some (boxMerge a b)

theorem optBoxMerge_none_left (x : Option (Box d)) : optBoxMerge none x = x := rfl

theorem optBoxMerge_none_right (x : Option (Box d)) : optBoxMerge x none = x := by
  cases x <;> rfl

theorem optBoxMerge_assoc (x y z : Option (Box d)) :
    optBoxMerge (optBoxMerge x y) z = optBoxMerge x (optBoxMerge y z) := by
  cases x <;> cases y <;> cases z <;> simp [optBoxMerge, boxMerge_assoc]

/-- Exact AABB support upper bound `max_{x ∈ b} ⟨q, x⟩`. -/
def boxU (q : Vec d) (b : Box d) : ℝ :=
  ∑ a, max (q a * b.lo a) (q a * b.hi a)

/-- Exact AABB support lower bound `min_{x ∈ b} ⟨q, x⟩`. -/
def boxL (q : Vec d) (b : Box d) : ℝ := -boxU (-q) b

/-- Algebraic center-radius identity: `boxU q b = ∑ a, q a * c a + ∑ a, |q a| * r a` for any
valid box (`b.lo a ≤ b.hi a`), where `c = (hi + lo) / 2` and `r = (hi - lo) / 2`. -/
theorem boxU_eq_center_radius (q : Vec d) (b : Box d) (hb : ∀ a, b.lo a ≤ b.hi a) :
    boxU q b =
      (∑ a, q a * ((b.hi a + b.lo a) / 2)) + ∑ a, |q a| * ((b.hi a - b.lo a) / 2) := by
  rw [← sum_add_distrib]
  unfold boxU
  apply sum_congr rfl
  intro a _
  rcases le_total 0 (q a) with hq | hq
  · have hle : q a * b.lo a ≤ q a * b.hi a := mul_le_mul_of_nonneg_left (hb a) hq
    rw [max_eq_right hle, abs_of_nonneg hq]
    ring
  · have hle : q a * b.hi a ≤ q a * b.lo a := mul_le_mul_of_nonpos_left (hb a) hq
    rw [max_eq_left hle, abs_of_nonpos hq]
    ring

/-- Bottom-up semilattice merge exactness: `boxOn k (u ∪ v)` equals `boxMerge (boxOn k u) (boxOn k v)`. -/
theorem boxOn_merge (k : ℕ → Vec d) {u v : Cell} (hu : u.Nonempty) (hv : v.Nonempty) :
    boxOn k (u ∪ v) (hu.mono subset_union_left) = boxMerge (boxOn k u hu) (boxOn k v hv) := by
  cases h : boxOn k (u ∪ v) (hu.mono subset_union_left)
  simp only [boxOn, boxMerge, Box.mk.injEq] at h ⊢
  rcases h with ⟨hlo, hhi⟩
  constructor
  · funext a
    rw [← hlo]
    exact inf'_union hu hv (fun i => k i a)
  · funext a
    rw [← hhi]
    exact sup'_union hu hv (fun i => k i a)

/-- Euclidean ball envelope `(c, r)` in `ℝ^d`. -/
structure Ball (d : ℕ) where
  /-- Ball center (typically key mean). -/
  c : Vec d
  /-- Ball radius enclosing all keys (or child balls). -/
  r : ℝ

/-- Cauchy-Schwarz ball upper bound `⟨q, c⟩ + ‖q‖ * r`. -/
def ballU (q : Vec d) (b : Ball d) : ℝ := inner ℝ q b.c + ‖q‖ * b.r

/-- Cauchy-Schwarz ball lower bound `-ballU (-q) b`. -/
def ballL (q : Vec d) (b : Ball d) : ℝ := -ballU (-q) b

/-- Geometric nesting predicate `v ⊆ u` between two Euclidean balls. -/
def nested (v u : Ball d) : Prop := v.r + ‖v.c - u.c‖ ≤ u.r

/-- Conservative `O(1)` bottom-up ball merge around parent center `c`. -/
def mergeBall (v w : Ball d) (c : Vec d) : Ball d :=
  ⟨c, max (v.r + ‖v.c - c‖) (w.r + ‖w.c - c‖)⟩

theorem mergeNested (v w : Ball d) (c : Vec d) :
    nested v (mergeBall v w c) ∧ nested w (mergeBall v w c) :=
  ⟨le_max_left _ _, le_max_right _ _⟩

theorem ballMono (q : Vec d) {v u : Ball d} (h : nested v u) :
    ballU q v ≤ ballU q u := by
  have a := (le_abs_self _).trans (abs_real_inner_le_norm q (v.c - u.c))
  rw [inner_sub_right] at a
  have b := mul_le_mul_of_nonneg_left (show v.r + ‖v.c - u.c‖ ≤ u.r from h)
    (norm_nonneg q)
  unfold ballU
  linarith

theorem ballBoth (q : Vec d) {v u : Ball d} (h : nested v u) :
    ballL q u ≤ ballL q v ∧ ballU q v ≤ ballU q u :=
  ⟨neg_le_neg (ballMono (-q) h), ballMono q h⟩

theorem ballPoint (q x : Vec d) {u : Ball d} (h : ‖x - u.c‖ ≤ u.r) :
    inner ℝ q x ≤ ballU q u := by
  simpa [ballU] using ballMono q (v := ⟨x, 0⟩) (u := u) (by simpa [nested])

theorem boxMono (q : Vec d) {v u : Box d}
    (h₁ : ∀ a, u.lo a ≤ v.lo a) (h₂ : ∀ a, v.hi a ≤ u.hi a)
    (h₃ : ∀ a, v.lo a ≤ v.hi a) : boxU q v ≤ boxU q u := by
  apply sum_le_sum
  intro a _
  rcases le_total 0 (q a) with h | h
  · exact (max_le (mul_le_mul_of_nonneg_left ((h₃ a).trans (h₂ a)) h)
      (mul_le_mul_of_nonneg_left (h₂ a) h)).trans (le_max_right _ _)
  · exact (max_le (mul_le_mul_of_nonpos_left (h₁ a) h)
      (mul_le_mul_of_nonpos_left ((h₁ a).trans (h₃ a)) h)).trans (le_max_left _ _)

theorem boxPoint (q x : Vec d) (b : Box d)
    (h₁ : ∀ a, b.lo a ≤ x a) (h₂ : ∀ a, x a ≤ b.hi a) :
    inner ℝ q x ≤ boxU q b := by
  simpa [boxU, EuclideanSpace.inner_eq_star_dotProduct, dotProduct, mul_comm]
    using boxMono q (v := ⟨fun a => x a, fun a => x a⟩) (u := b) h₁ h₂
      (fun _ => le_rfl)

theorem boxOn_sound (k : ℕ → Vec d) (q : Vec d) {u : Cell} (hu : u.Nonempty)
    {i : ℕ} (hi : i ∈ u) :
    boxL q (boxOn k u hu) ≤ inner ℝ q (k i) ∧ inner ℝ q (k i) ≤ boxU q (boxOn k u hu) := by
  have h1 : ∀ a, (boxOn k u hu).lo a ≤ k i a := fun a => inf'_le (fun j => k j a) hi
  have h2 : ∀ a, k i a ≤ (boxOn k u hu).hi a := fun a => le_sup' (fun j => k j a) hi
  refine ⟨?_, boxPoint q (k i) (boxOn k u hu) h1 h2⟩
  simpa [boxL, inner_neg_left] using neg_le_neg (boxPoint (-q) (k i) (boxOn k u hu) h1 h2)

theorem boxOn_mono (k : ℕ → Vec d) (q : Vec d) {v u : Cell} (hv : v.Nonempty) (hvu : v ⊆ u) :
    boxL q (boxOn k u (hv.mono hvu)) ≤ boxL q (boxOn k v hv) ∧
    boxU q (boxOn k v hv) ≤ boxU q (boxOn k u (hv.mono hvu)) := by
  have hlo : ∀ a, (boxOn k u (hv.mono hvu)).lo a ≤ (boxOn k v hv).lo a :=
    fun a => le_inf' hv _ (fun i hi => inf'_le _ (hvu hi))
  have hhi : ∀ a, (boxOn k v hv).hi a ≤ (boxOn k u (hv.mono hvu)).hi a :=
    fun a => sup'_le hv (fun j => k j a) (fun i hi => le_sup' (fun j => k j a) (hvu hi))
  have hord : ∀ a, (boxOn k v hv).lo a ≤ (boxOn k v hv).hi a := by
    intro a
    obtain ⟨i, hi⟩ := hv
    exact (inf'_le (fun j => k j a) hi).trans (le_sup' (fun j => k j a) hi)
  exact ⟨neg_le_neg (boxMono (-q) hlo hhi hord), boxMono q hlo hhi hord⟩

/-- Combined AABB + ball upper bound `min (boxU q b) (ballU q a)`. -/
def upper (q : Vec d) (b : Box d) (a : Ball d) : ℝ :=
  min (boxU q b) (ballU q a)

/-- Combined AABB + ball lower bound `-upper (-q) b a`. -/
def lower (q : Vec d) (b : Box d) (a : Ball d) : ℝ := -upper (-q) b a

/-- Soundness of the combined AABB + Euclidean ball envelope. -/
theorem enclosed (q x : Vec d) (b : Box d) (a : Ball d)
    (hl : ∀ j, b.lo j ≤ x j) (hh : ∀ j, x j ≤ b.hi j)
    (hr : ‖x - a.c‖ ≤ a.r) :
    lower q b a ≤ inner ℝ q x ∧ inner ℝ q x ≤ upper q b a := by
  have f (z : Vec d) : inner ℝ z x ≤ upper z b a :=
    le_min (boxPoint z x b hl hh) (ballPoint z x hr)
  exact ⟨by simpa [lower, inner_neg_left] using neg_le_neg (f (-q)), f q⟩

/-- Leaf exactness: on a singleton cell, combined lower and upper bounds equal `⟨q, x⟩`. -/
theorem pointExact (q x : Vec d) :
    let b : Box d := ⟨fun a => x a, fun a => x a⟩
    let c : Ball d := ⟨x, 0⟩
    lower q b c = inner ℝ q x ∧ upper q b c = inner ℝ q x := by
  simp [lower, upper, boxU, ballU, EuclideanSpace.inner_eq_star_dotProduct,
    dotProduct, mul_comm, sum_neg_distrib]

/-- Child monotonicity for combined AABB + nested ball envelopes. -/
theorem combinedMono (q : Vec d) {a b : Box d} {v u : Ball d}
    (h₁ : ∀ j, b.lo j ≤ a.lo j) (h₂ : ∀ j, a.hi j ≤ b.hi j)
    (h₃ : ∀ j, a.lo j ≤ a.hi j) (h : nested v u) :
    lower q b u ≤ lower q a v ∧ upper q a v ≤ upper q b u := by
  have f (z : Vec d) : upper z a v ≤ upper z b u :=
    min_le_min (boxMono z h₁ h₂ h₃) (ballMono z h)
  exact ⟨neg_le_neg (f (-q)), f q⟩

/-- Constructive empirical-radius non-monotonicity counterexample in `ℝ¹`:
defines actual keys `k : ℕ → Vec 1` on child `v = {0, 1, 2, 3} ⊂ u = {0..7}` (`k = (0, 2, 2, 2, 0, 0, 0, 2)`),
proves `v ⊆ u`, exact empirical vector means `μ_v = 3/2` and `μ_u = 1`, exact empirical maximum
radii `r_v = 3/2` (attained at `0 ∈ v`) and `r_u = 1` (attained at `0 ∈ u`), and derives
`ballU q parentBall < ballU q childBall` (`2 < 3`). -/
theorem exact_radius_not_monotone :
    let q : Vec 1 := WithLp.toLp 2 (fun _ => (1 : ℝ))
    let k : ℕ → Vec 1 := fun i =>
      WithLp.toLp 2 (fun _ => if i ∈ ({1, 2, 3, 7} : Cell) then (2 : ℝ) else 0)
    let v : Cell := {0, 1, 2, 3}
    let u : Cell := {0, 1, 2, 3, 4, 5, 6, 7}
    let μ_v : Vec 1 := ((v.card : ℝ)⁻¹) • ∑ i ∈ v, k i
    let μ_u : Vec 1 := ((u.card : ℝ)⁻¹) • ∑ i ∈ u, k i
    let childBall : Ball 1 := ⟨μ_v, 3 / 2⟩
    let parentBall : Ball 1 := ⟨μ_u, 1⟩
    v ⊆ u ∧
    μ_v = WithLp.toLp 2 (fun _ => (3 / 2 : ℝ)) ∧
    μ_u = WithLp.toLp 2 (fun _ => (1 : ℝ)) ∧
    (∀ i ∈ v, ‖k i - μ_v‖ ≤ 3 / 2) ∧
    ‖k 0 - μ_v‖ = 3 / 2 ∧
    (∀ i ∈ u, ‖k i - μ_u‖ ≤ 1) ∧
    ‖k 0 - μ_u‖ = 1 ∧
    ballU q parentBall < ballU q childBall := by
  intro q k v u μ_v μ_u childBall parentBall
  have hsub : v ⊆ u := by decide
  have hμv : μ_v = WithLp.toLp 2 (fun _ => (3 / 2 : ℝ)) := by
    ext a
    fin_cases a
    simp [μ_v, v, k]
    norm_num
  have hμu : μ_u = WithLp.toLp 2 (fun _ => (1 : ℝ)) := by
    ext a
    fin_cases a
    simp [μ_u, u, k]
    norm_num
  have hnorm1 (x : Vec 1) : ‖x‖ = |x 0| := by
    rw [EuclideanSpace.norm_eq]
    simp [Real.sqrt_sq_eq_abs]
  have hrv : ∀ i ∈ v, ‖k i - μ_v‖ ≤ 3 / 2 := by
    intro i hi
    rw [hμv, hnorm1]
    simp only [v, mem_insert, mem_singleton] at hi
    rcases hi with rfl | rfl | rfl | rfl <;> (simp [k]; norm_num)
  have hrv0 : ‖k 0 - μ_v‖ = 3 / 2 := by
    rw [hμv, hnorm1]
    simp [k]
    norm_num
  have hru : ∀ i ∈ u, ‖k i - μ_u‖ ≤ 1 := by
    intro i hi
    rw [hμu, hnorm1]
    simp only [u, mem_insert, mem_singleton] at hi
    rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (simp [k]; try norm_num)
  have hru0 : ‖k 0 - μ_u‖ = 1 := by
    rw [hμu, hnorm1]
    simp [k]
  have hlt : ballU q parentBall < ballU q childBall := by
    have hnorm : ‖q‖ = 1 := by
      rw [EuclideanSpace.norm_eq]
      norm_num [q]
    have hc : inner ℝ q childBall.c = 3 / 2 := by
      change inner ℝ q μ_v = 3 / 2
      rw [hμv, EuclideanSpace.inner_eq_star_dotProduct, dotProduct]
      norm_num [q]
    have hp : inner ℝ q parentBall.c = 1 := by
      change inner ℝ q μ_u = 1
      rw [hμu, EuclideanSpace.inner_eq_star_dotProduct, dotProduct]
      norm_num [q]
    unfold ballU
    rw [hnorm, hc, hp]
    norm_num
  exact ⟨hsub, hμv, hμu, hrv, hrv0, hru, hru0, hlt⟩

/-- 2-coordinate Cauchy-Schwarz circular bound: if `x^2 + y^2 ≤ ρ^2` (`ρ ≥ 0`), then
`q₁ * x + q₂ * y ≤ ρ * √(q₁^2 + q₂^2)`. -/
theorem pairCircle_sound (q₁ q₂ x y ρ : ℝ) (hρ : 0 ≤ ρ) (hr : x ^ 2 + y ^ 2 ≤ ρ ^ 2) :
    q₁ * x + q₂ * y ≤ ρ * Real.sqrt (q₁ ^ 2 + q₂ ^ 2) := by
  have hcs : (q₁ * x + q₂ * y) ^ 2 ≤ (q₁ ^ 2 + q₂ ^ 2) * (x ^ 2 + y ^ 2) := by
    nlinarith [sq_nonneg (q₁ * y - q₂ * x)]
  have hmul : (q₁ ^ 2 + q₂ ^ 2) * (x ^ 2 + y ^ 2) ≤ (ρ * Real.sqrt (q₁ ^ 2 + q₂ ^ 2)) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (by positivity)]
    have hq : 0 ≤ q₁ ^ 2 + q₂ ^ 2 := by positivity
    nlinarith
  have hsq : (q₁ * x + q₂ * y) ^ 2 ≤ (ρ * Real.sqrt (q₁ ^ 2 + q₂ ^ 2)) ^ 2 := hcs.trans hmul
  have hrhs : 0 ≤ ρ * Real.sqrt (q₁ ^ 2 + q₂ ^ 2) := mul_nonneg hρ (Real.sqrt_nonneg _)
  have habs : |q₁ * x + q₂ * y| ≤ ρ * Real.sqrt (q₁ ^ 2 + q₂ ^ 2) := by
    rw [← Real.sqrt_sq_eq_abs, ← Real.sqrt_sq hrhs]
    exact Real.sqrt_le_sqrt hsq
  exact (le_abs_self _).trans habs

/-- Combined 2-coordinate box-and-circle envelope: taking the minimum of the 2D box support and
the circular norm bound `ρ * √(q₁^2 + q₂^2)` is sound and never looser than the 2D box bound. -/
theorem pairBound_sound (q₁ q₂ x y lo₁ hi₁ lo₂ hi₂ ρ : ℝ)
    (h1l : lo₁ ≤ x) (h1h : x ≤ hi₁) (h2l : lo₂ ≤ y) (h2h : y ≤ hi₂)
    (hρ : 0 ≤ ρ) (hr : x ^ 2 + y ^ 2 ≤ ρ ^ 2) :
    let pairBox := max (q₁ * lo₁) (q₁ * hi₁) + max (q₂ * lo₂) (q₂ * hi₂)
    let pairCirc := ρ * Real.sqrt (q₁ ^ 2 + q₂ ^ 2)
    q₁ * x + q₂ * y ≤ min pairBox pairCirc ∧ min pairBox pairCirc ≤ pairBox := by
  intro pairBox pairCirc
  have hb1 : q₁ * x ≤ max (q₁ * lo₁) (q₁ * hi₁) := by
    rcases le_total 0 q₁ with hq | hq
    · exact (mul_le_mul_of_nonneg_left h1h hq).trans (le_max_right _ _)
    · exact (mul_le_mul_of_nonpos_left h1l hq).trans (le_max_left _ _)
  have hb2 : q₂ * y ≤ max (q₂ * lo₂) (q₂ * hi₂) := by
    rcases le_total 0 q₂ with hq | hq
    · exact (mul_le_mul_of_nonneg_left h2h hq).trans (le_max_right _ _)
    · exact (mul_le_mul_of_nonpos_left h2l hq).trans (le_max_left _ _)
  exact ⟨le_min (add_le_add hb1 hb2) (pairCircle_sound q₁ q₂ x y ρ hρ hr), min_le_left _ _⟩

/-- Projection corollary: the 2-coordinate box-and-circle minimum never exceeds the 2D box bound. -/
theorem pairBound_le_box (q₁ q₂ lo₁ hi₁ lo₂ hi₂ ρ : ℝ) :
    min (max (q₁ * lo₁) (q₁ * hi₁) + max (q₂ * lo₂) (q₂ * hi₂)) (ρ * Real.sqrt (q₁ ^ 2 + q₂ ^ 2)) ≤
      max (q₁ * lo₁) (q₁ * hi₁) + max (q₂ * lo₂) (q₂ * hi₂) :=
  min_le_left _ _

/-- Linearity bridge from vector key mean to scalar `meanLogit`:
`⟨q, |u|⁻¹ • ∑ i ∈ u, k i⟩ = meanLogit (fun i => ⟨q, k i⟩) u`. -/
theorem mean_inner_eq_meanLogit (q : Vec d) (k : ℕ → Vec d) (u : Cell) :
    inner ℝ q (((u.card : ℝ)⁻¹) • ∑ i ∈ u, k i) = meanLogit (fun i => inner ℝ q (k i)) u := by
  rw [inner_smul_right, inner_sum, meanLogit, div_eq_inv_mul]

/-- Complete raw-score chain for any nonempty cell `u`:
`l ≤ min_{i ∈ u} x i ≤ meanLogit x u ≤ max_{i ∈ u} x i ≤ r`. -/
theorem meanBounds (x : ℕ → ℝ) (u : Cell) (h : u.Nonempty)
    (l r : ℝ) (hr : ∀ i ∈ u, l ≤ x i ∧ x i ≤ r) :
    l ≤ u.inf' h x ∧ u.inf' h x ≤ meanLogit x u ∧
    meanLogit x u ≤ u.sup' h x ∧ u.sup' h x ≤ r := by
  have hc : 0 < (u.card : ℝ) := by exact_mod_cast card_pos.mpr h
  refine ⟨le_inf' h x (fun i hi => (hr i hi).1), ?_, ?_,
    sup'_le h x (fun i hi => (hr i hi).2)⟩
  · apply (le_div_iff₀ hc).mpr
    simpa [mul_comm] using
      (sum_le_sum (s := u) (f := fun _ => u.inf' h x) (g := x)
        (fun i hi => inf'_le x hi))
  · apply (div_le_iff₀ hc).mpr
    simpa [mul_comm] using
      (sum_le_sum (s := u) (f := x) (g := fun _ => u.sup' h x)
        (fun i hi => le_sup' x hi))

/-! ## §4. Zero False Pruning, Exact Rank Order & Indistinguishability Obstruction -/

/-- Upper-bound soundness predicate across a collection of cells `A`. -/
def Sound (x : ℕ → ℝ) (U : Cell → ℝ) (A : Cells) : Prop :=
  ∀ u ∈ A, ∀ i ∈ u, x i ≤ U u

/-- Threshold safety: no ancestor of a token with `θ ≤ x i` can have `U u < θ`. -/
theorem safe (x : ℕ → ℝ) (U : Cell → ℝ) (A : Cells)
    (h : Sound x U A) {u : Cell} {i : ℕ} {θ : ℝ}
    (hu : u ∈ A) (hi : i ∈ u) (ht : θ ≤ x i) : θ ≤ U u :=
  ht.trans (h u hu i hi)

/-- 100% Exact Needle Recall Theorem: if a valid cover `C` of `I` satisfies strict stopping
`∀ u ∈ C, 1 < u.card → U u < θ` for a threshold `θ ≤ x i`, then `{i}` MUST already be an exact
singleton in `C`. -/
theorem stopped {I : Cell} {C : Cells} {n : ℕ}
    (c : Cover C I n) (x : ℕ → ℝ) (U : Cell → ℝ) (h : Sound x U C)
    (θ : ℝ) (done : ∀ u ∈ C, 1 < u.card → U u < θ)
    {i : ℕ} (hi : i ∈ I) (ht : θ ≤ x i) : {i} ∈ C := by
  obtain ⟨u, hu, hit⟩ := c.total i hi
  have h1 := not_lt.mpr (safe x U C h hu hit ht)
  have h2 : ¬ 1 < u.card := fun hc => h1 (done u hu hc)
  have h3 := card_pos.mpr (c.live u hu)
  obtain ⟨j, hj⟩ := card_eq_one.mp (show u.card = 1 by omega)
  subst u
  rwa [mem_singleton.mp hit]

/-- Strict descending upper-bound order with ascending immutable ID tie-break. -/
def ahead (U : Cell → ℝ) (idn : Cell → ℕ) (u v : Cell) : Prop :=
  U v < U u ∨ (U v = U u ∧ idn u < idn v)

theorem ahead_irrefl (U : Cell → ℝ) (idn : Cell → ℕ) (u : Cell) : ¬ ahead U idn u u := by
  unfold ahead
  rintro (h | ⟨_, h⟩)
  · exact lt_irrefl _ h
  · exact lt_irrefl _ h

/-- Count of cells in `F` satisfying predicate `p`. -/
def countIf (F : Cells) (p : Cell → Prop) : ℕ :=
  letI := Classical.decPred p
  (F.filter p).card

theorem countMono {F : Cells} {p r : Cell → Prop}
    (h : ∀ u, p u → r u) : countIf F p ≤ countIf F r := by
  classical
  unfold countIf
  convert card_le_card (monotone_filter_right F (fun u _ => h u))

/-- Zero-based strict rank of cell `u` inside frontier `F` under `ahead U idn`. -/
def rank0 (F : Cells) (U : Cell → ℝ) (idn : Cell → ℕ) (u : Cell) : ℕ :=
  countIf F (fun v => ahead U idn v u)

/-- Competitor-count upper bound on `rank0`: any cell with `s ≤ U u` has `rank0` bounded above by
the number of distinct frontier cells with `s ≤ U v`. -/
theorem rankBound (F : Cells) (U : Cell → ℝ) (idn : Cell → ℕ)
    (u : Cell) (s : ℝ) (h : s ≤ U u) :
    rank0 F U idn u ≤ countIf F (fun v => v ≠ u ∧ s ≤ U v) := by
  apply countMono
  intro v ha
  refine ⟨?_, ?_⟩
  · rintro rfl
    exact ahead_irrefl U idn v ha
  · rcases ha with hh | ⟨he, _⟩
    · exact h.trans hh.le
    · exact h.trans he.le

/-- Exact rank-order theorem (`OrderSpec`): any order-preserving position map `pos : Cell → ℕ`
from `A` into `[0, A.card)` respecting `ahead U idn` on injective IDs equals `rank0 A U idn`. -/
theorem orderRank (A : Cells) (U : Cell → ℝ) (idn : Cell → ℕ)
    (pos : Cell → ℕ) (hinj_id : Set.InjOn idn (A : Set Cell))
    (hord : ∀ u ∈ A, ∀ v ∈ A, pos u < pos v ↔ ahead U idn u v)
    (hlt : ∀ u ∈ A, pos u < A.card) :
    ∀ u ∈ A, pos u = rank0 A U idn u := by
  classical
  have hpos_inj : Set.InjOn pos (A : Set Cell) := by
    intro u hu v hv heq
    by_contra hne
    have htri : ahead U idn u v ∨ ahead U idn v u := by
      rcases lt_trichotomy (U u) (U v) with hltU | heqU | hgtU
      · exact Or.inr (Or.inl hltU)
      · have hne_id : idn u ≠ idn v := fun hid => hne (hinj_id hu hv hid)
        rcases lt_or_gt_of_ne hne_id with hltI | hgtI
        · exact Or.inl (Or.inr ⟨heqU.symm, hltI⟩)
        · exact Or.inr (Or.inr ⟨heqU, hgtI⟩)
      · exact Or.inl (Or.inl hgtU)
    rcases htri with h1 | h2
    · have : pos u < pos v := (hord u hu v hv).mpr h1
      omega
    · have : pos v < pos u := (hord v hv u hu).mpr h2
      omega
  have himg : A.image pos = range A.card := by
    apply eq_of_subset_of_card_le
    · intro k hk
      obtain ⟨v, hv, rfl⟩ := mem_image.mp hk
      exact mem_range.mpr (hlt v hv)
    · rw [card_range, card_image_of_injOn hpos_inj]
  intro u hu
  unfold rank0 countIf
  have hfilter_img :
      (A.filter (fun v => ahead U idn v u)).image pos = range (pos u) := by
    ext k
    simp only [mem_image, mem_filter, mem_range]
    constructor
    · rintro ⟨v, ⟨hv, ha⟩, rfl⟩
      exact (hord v hv u hu).mpr ha
    · intro hk
      have hk_range : k ∈ range A.card := mem_range.mpr (lt_trans hk (hlt u hu))
      rw [← himg] at hk_range
      obtain ⟨v, hv, rfl⟩ := mem_image.mp hk_range
      exact ⟨v, ⟨hv, (hord v hv u hu).mp hk⟩, rfl⟩
  have hcard_eq :
      (A.filter (fun v => ahead U idn v u)).card = (range (pos u)).card := by
    rw [← hfilter_img, card_image_of_injOn (hpos_inj.mono (filter_subset _ _))]
  rw [card_range] at hcard_eq
  convert hcard_eq.symm

/-- One stage of a level-by-level frontier selection algorithm. -/
structure Stage where
  /-- Eligible frontier cells at this level. -/
  frontier : Cells
  /-- Selection quota at this level. -/
  cap : ℕ
  /-- Cells selected to split (or open at level 0). -/
  selected : Cells

/-- Exact top-`cap` selection specification under `ahead U idn`. -/
def Top (U : Cell → ℝ) (idn : Cell → ℕ) (s : Stage) : Prop :=
  ∀ v, v ∈ s.selected ↔ v ∈ s.frontier ∧ rank0 s.frontier U idn v < s.cap

/-- Exact budget-capacity enforcement (`B05`): whenever `Top U idn s` holds with injective immutable
IDs on `s.frontier`, `s.selected.card = min s.frontier.card s.cap` (in particular,
`s.selected.card ≤ s.cap`). -/
theorem top_selected_card (U : Cell → ℝ) (idn : Cell → ℕ) (s : Stage)
    (ht : Top U idn s) (hinj_id : Set.InjOn idn (s.frontier : Set Cell)) :
    s.selected.card = min s.frontier.card s.cap := by
  classical
  have htrans : ∀ u v w, ahead U idn u v → ahead U idn v w → ahead U idn u w := by
    intro u v w huv hvw
    rcases huv with h1 | ⟨he1, hi1⟩ <;> rcases hvw with h2 | ⟨he2, hi2⟩
    · exact Or.inl (lt_trans h2 h1)
    · exact Or.inl (he2 ▸ h1)
    · exact Or.inl (he1.symm ▸ h2)
    · exact Or.inr ⟨he2.trans he1, lt_trans hi1 hi2⟩
  have htot : ∀ u ∈ s.frontier, ∀ v ∈ s.frontier, u ≠ v → ahead U idn u v ∨ ahead U idn v u := by
    intro u hu v hv hne
    rcases lt_trichotomy (U u) (U v) with hltU | heqU | hgtU
    · exact Or.inr (Or.inl hltU)
    · have hne_id : idn u ≠ idn v := fun hid => hne (hinj_id hu hv hid)
      rcases lt_or_gt_of_ne hne_id with hltI | hgtI
      · exact Or.inl (Or.inr ⟨heqU.symm, hltI⟩)
      · exact Or.inr (Or.inr ⟨heqU, hgtI⟩)
    · exact Or.inl (Or.inl hgtU)
  have hrank_lt : ∀ u ∈ s.frontier, rank0 s.frontier U idn u < s.frontier.card := by
    intro u hu
    unfold rank0 countIf
    have hss : s.frontier.filter (fun v => ahead U idn v u) ⊂ s.frontier := by
      refine Finset.ssubset_iff_subset_ne.mpr ⟨filter_subset _ _, fun heq => ?_⟩
      have : u ∈ s.frontier.filter (fun v => ahead U idn v u) := heq.symm ▸ hu
      exact ahead_irrefl U idn u (mem_filter.mp this).2
    exact card_lt_card hss
  have hrank_ord : ∀ u ∈ s.frontier, ∀ v ∈ s.frontier,
      ahead U idn u v → rank0 s.frontier U idn u < rank0 s.frontier U idn v := by
    intro u hu v hv huv
    unfold rank0 countIf
    have hsub : s.frontier.filter (fun w => ahead U idn w u) ⊂
        s.frontier.filter (fun w => ahead U idn w v) := by
      refine Finset.ssubset_iff_subset_ne.mpr ⟨?_, ?_⟩
      · intro w hw
        rw [mem_filter] at hw ⊢
        exact ⟨hw.1, htrans w u v hw.2 huv⟩
      · intro heq
        have hu_in : u ∈ s.frontier.filter (fun w => ahead U idn w v) :=
          mem_filter.mpr ⟨hu, huv⟩
        rw [← heq, mem_filter] at hu_in
        exact ahead_irrefl U idn u hu_in.2
    exact card_lt_card hsub
  have hrank_inj : Set.InjOn (rank0 s.frontier U idn) (s.frontier : Set Cell) := by
    intro u hu v hv heq
    by_contra hne
    rcases htot u hu v hv hne with h1 | h2
    · exact (ne_of_lt (hrank_ord u hu v hv h1)) heq
    · exact (ne_of_gt (hrank_ord v hv u hu h2)) heq
  have himg_all : s.frontier.image (rank0 s.frontier U idn) = range s.frontier.card := by
    apply eq_of_subset_of_card_le
    · intro k hk
      obtain ⟨v, hv, rfl⟩ := mem_image.mp hk
      exact mem_range.mpr (hrank_lt v hv)
    · rw [card_range, card_image_of_injOn hrank_inj]
  have hsel_sub : s.selected ⊆ s.frontier := fun v hv => (ht v).mp hv |>.1
  have hsel_img : s.selected.image (rank0 s.frontier U idn) = range (min s.frontier.card s.cap) := by
    ext k
    simp only [mem_image, mem_range, lt_min_iff]
    constructor
    · rintro ⟨v, hv, rfl⟩
      have htv := (ht v).mp hv
      exact ⟨hrank_lt v htv.1, htv.2⟩
    · rintro ⟨hk1, hk2⟩
      have hk_in : k ∈ range s.frontier.card := mem_range.mpr hk1
      rw [← himg_all] at hk_in
      obtain ⟨v, hv, rfl⟩ := mem_image.mp hk_in
      exact ⟨v, (ht v).mpr ⟨hv, hk2⟩, rfl⟩
  rw [← card_image_of_injOn (hrank_inj.mono hsel_sub), hsel_img, card_range]

/-- Exact necessary & sufficient path-rank criterion (`PathSpec`): a target ancestor path
`a 0, ..., a m` is selected at stage `m` if and only if its rank lies strictly below `cap` at every
stage `j ≤ m`. -/
theorem pathIff (U : Cell → ℝ) (idn : Cell → ℕ)
    (f : ℕ → Stage) (a : ℕ → Cell) (m : ℕ)
    (ht : ∀ j ≤ m, Top U idn (f j))
    (h0 : a 0 ∈ (f 0).frontier)
    (link : ∀ j < m, a (j + 1) ∈ (f (j + 1)).frontier ↔ a j ∈ (f j).selected) :
    a m ∈ (f m).selected ↔
      ∀ j ≤ m, rank0 (f j).frontier U idn (a j) < (f j).cap := by
  induction m with
  | zero =>
    simpa [h0] using ht 0 (by omega) (a 0)
  | succ m ih =>
    have h := ih (fun j hj => ht j (by omega)) (fun j hj => link j (by omega))
    rw [ht _ le_rfl, link m (by omega), h]
    exact ⟨fun ⟨p, r⟩ j hj => by
      by_cases he : j = m + 1
      · exact he.symm ▸ r
      · exact p j (by omega),
      fun p => ⟨fun j hj => p j (by omega), p _ le_rfl⟩⟩

/-- Budget-enforced path-rank theorem (`B05`): under `Top U idn` and injective immutable IDs at
every stage `j ≤ m`, every stage respects exact cardinality `min frontier.card cap ≤ cap` AND the
target is selected at stage `m` iff its rank is `< cap` at every stage `j ≤ m`. -/
theorem pathIff_budgeted (U : Cell → ℝ) (idn : Cell → ℕ)
    (f : ℕ → Stage) (a : ℕ → Cell) (m : ℕ)
    (ht : ∀ j ≤ m, Top U idn (f j))
    (hinj : ∀ j ≤ m, Set.InjOn idn ((f j).frontier : Set Cell))
    (h0 : a 0 ∈ (f 0).frontier)
    (link : ∀ j < m, a (j + 1) ∈ (f (j + 1)).frontier ↔ a j ∈ (f j).selected) :
    (∀ j ≤ m, (f j).selected.card = min (f j).frontier.card (f j).cap ∧
      (f j).selected.card ≤ (f j).cap) ∧
    (a m ∈ (f m).selected ↔
      ∀ j ≤ m, rank0 (f j).frontier U idn (a j) < (f j).cap) := by
  refine ⟨fun j hj => ?_, pathIff U idn f a m ht h0 link⟩
  have hcard := top_selected_card U idn (f j) (ht j hj) (hinj j hj)
  exact ⟨hcard, hcard.le.trans (Nat.min_le_right _ _)⟩

/-- Sufficient competitor-count guarantee for budgeted level-by-level recovery: if `s* ≤ U (a j)`
and strictly fewer than `(f j).cap` competing frontier nodes satisfy `s* ≤ U v` at every stage
`j ≤ m`, then target `a m` is guaranteed to be selected/opened. -/
theorem path_sufficient_competitor_count (U : Cell → ℝ) (idn : Cell → ℕ)
    (f : ℕ → Stage) (a : ℕ → Cell) (m : ℕ) (sStar : ℝ)
    (ht : ∀ j ≤ m, Top U idn (f j))
    (h0 : a 0 ∈ (f 0).frontier)
    (link : ∀ j < m, a (j + 1) ∈ (f (j + 1)).frontier ↔ a j ∈ (f j).selected)
    (hs : ∀ j ≤ m, sStar ≤ U (a j))
    (hcomp : ∀ j ≤ m, countIf (f j).frontier (fun v => v ≠ a j ∧ sStar ≤ U v) < (f j).cap) :
    a m ∈ (f m).selected := by
  rw [pathIff U idn f a m ht h0 link]
  intro j hj
  exact lt_of_le_of_lt (rankBound (f j).frontier U idn (a j) sStar (hs j hj)) (hcomp j hj)

/-- Summary-only indistinguishability obstruction: in `ℝ²` with `q = (1, 1)`, a 4-key decoy page
`{(1,-1), (-1,1), (1,-1), (-1,1)}` and a target page `{(1,-1), (-1,1), (1,1), (-1,-1)}` have
IDENTICAL AABB `[-1,1]^2`, IDENTICAL mean `(0,0)`, and IDENTICAL Euclidean radius `√2`, yet max
score `0` on the decoy page versus `2` on the target page. -/
theorem indistinguishable_summary_obstruction :
    let q : Vec 2 := WithLp.toLp 2 ![1, 1]
    let decoy : ℕ → Vec 2 := fun i =>
      if i % 2 = 0 then WithLp.toLp 2 ![1, -1] else WithLp.toLp 2 ![-1, 1]
    let target : ℕ → Vec 2 := fun i =>
      match i with
      | 0 => WithLp.toLp 2 ![1, -1]
      | 1 => WithLp.toLp 2 ![-1, 1]
      | 2 => WithLp.toLp 2 ![1, 1]
      | _ => WithLp.toLp 2 ![-1, -1]
    let u : Cell := {0, 1, 2, 3}
    have hu : u.Nonempty := ⟨0, by decide⟩
    boxOn decoy u hu = boxOn target u hu ∧
    (∑ i ∈ u, decoy i) = 0 ∧
    (∑ i ∈ u, target i) = 0 ∧
    (∀ i ∈ u, ‖decoy i‖ ^ 2 = 2 ∧ ‖target i‖ ^ 2 = 2) ∧
    (∀ i ∈ u, inner ℝ q (decoy i) = 0) ∧
    inner ℝ q (target 2) = 2 := by
  intro q decoy target u hu
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold boxOn
    congr 1
    · funext a
      fin_cases a <;> simp [u, decoy, target]
    · funext a
      fin_cases a <;> simp [u, decoy, target]
  · ext a
    fin_cases a <;> simp [u, decoy]
  · ext a
    fin_cases a <;> simp [u, target]
  · intro i hi
    simp only [u, mem_insert, mem_singleton] at hi
    rcases hi with rfl | rfl | rfl | rfl <;>
      simp [EuclideanSpace.norm_sq_eq, decoy, target, Fin.sum_univ_two] <;> norm_num
  · intro i hi
    simp only [u, mem_insert, mem_singleton] at hi
    rcases hi with rfl | rfl | rfl | rfl <;>
      (rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct];
       simp [q, decoy, Fin.sum_univ_two])
  · rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct]
    simp [q, target, Fin.sum_univ_two]
    norm_num

/-! ## §5. Exact Partition-Function Sandwich, TV, Value Output & Forward KL Bounds -/

/-- Unnormalized partition function `∑ i ∈ I, exp(x i)`. -/
def mass (I : Cell) (x : ℕ → ℝ) : ℝ := ∑ i ∈ I, Real.exp (x i)

/-- Softmax attention probability `exp(x i) / mass I x`. -/
def prob (I : Cell) (x : ℕ → ℝ) (i : ℕ) : ℝ := Real.exp (x i) / mass I x

/-- Total variation distance `½ ∑ i ∈ I, |p i - r i|`. -/
def tv (I : Cell) (p r : ℕ → ℝ) : ℝ := (∑ i ∈ I, |p i - r i|) / 2

/-- Forward KL divergence `∑ i ∈ I, p i * log (p i / r i)`. -/
def kl (I : Cell) (p r : ℕ → ℝ) : ℝ := ∑ i ∈ I, p i * Real.log (p i / r i)

/-- Upper-bound partition mass `∑ u ∈ C, |u| * exp(U u)`. -/
def ubMass (C : Cells) (U : Cell → ℝ) : ℝ :=
  ∑ u ∈ C, (u.card : ℝ) * Real.exp (U u)

/-- Exact finite-sum decomposition over any disjoint `Cover C I n`. -/
theorem sumCells {C : Cells} {I : Cell} {n : ℕ} (c : Cover C I n)
    (f : ℕ → ℝ) : (∑ u ∈ C, ∑ i ∈ u, f i) = ∑ i ∈ I, f i := by
  have h : C.biUnion id = I := by
    ext i
    rw [mem_biUnion]
    exact ⟨by rintro ⟨u, hu, hi⟩; exact c.inside u hu hi, c.total i⟩
  have hd : (C : Set Cell).PairwiseDisjoint id := by
    intro u hu v hv hne
    exact disjoint_left.mpr fun i hi hj => hne (c.unique u hu v hv i hi hj)
  rw [← h, sum_biUnion hd]
  rfl

/-- Cell-level Jensen lower bound: `|u| * exp(meanLogit x u) ≤ ∑ i ∈ u, exp(x i)`. -/
theorem jensenCell (x : ℕ → ℝ) (u : Cell) (h : u.Nonempty) :
    (u.card : ℝ) * Real.exp (meanLogit x u) ≤ mass u x := by
  let a := meanLogit x u
  have hs : ∑ i ∈ u, (x i - a + 1) = (u.card : ℝ) := by
    have hc : (u.card : ℝ) ≠ 0 := by exact_mod_cast (card_pos.mpr h).ne'
    rw [sum_add_distrib, sum_sub_distrib, sum_const, sum_const, nsmul_eq_mul,
      nsmul_eq_mul]
    unfold a meanLogit
    field_simp
    ring
  change (u.card : ℝ) * Real.exp a ≤ ∑ i ∈ u, Real.exp (x i)
  rw [← hs, sum_mul]
  apply sum_le_sum
  intro i _
  have hi := mul_le_mul_of_nonneg_right (Real.add_one_le_exp (x i - a))
    (Real.exp_pos a).le
  rwa [← Real.exp_add, sub_add_cancel] at hi

/-- Certified piecewise-constant cell-mean approximation over cover `C` of `I`. -/
structure Approx (I : Cell) (C : Cells) (x y : ℕ → ℝ)
    (L U : Cell → ℝ) (δ : ℝ) : Prop where
  /-- Domain is nonempty. -/
  live : I.Nonempty
  /-- `C` is a disjoint cover of `I`. -/
  cover : Cover C I C.card
  /-- Approximate logits equal cell means. -/
  mean : ∀ u ∈ C, ∀ i ∈ u, y i = meanLogit x u
  /-- Sound cell lower and upper logit bounds. -/
  bounds : ∀ u ∈ C, ∀ i ∈ u, L u ≤ x i ∧ x i ≤ U u
  /-- Exact bounds on singleton cells. -/
  exactOne : ∀ u ∈ C, u.card = 1 → L u = U u
  /-- Uniform spread cap `U u - L u ≤ δ`. -/
  spread : ∀ u ∈ C, U u - L u ≤ δ

/-- Nonsingleton (closed) cells in a cover `C`. -/
def closedSet (C : Cells) : Cells := C.filter fun u => 1 < u.card

/-- Certified upper bound on total closed-cell attention mass, clipped to `1`. -/
def eta (C : Cells) (I : Cell) (U : Cell → ℝ) (y : ℕ → ℝ) : ℝ :=
  min 1 (ubMass (closedSet C) U / mass I y)

/-- Exact partition-function sandwich (`SandwichSpec`): `Z_0 ≤ Z ≤ Z_ub`. -/
theorem sandwich (I : Cell) (C : Cells) (x y : ℕ → ℝ)
    (L U : Cell → ℝ) (δ : ℝ) (a : Approx I C x y L U δ) :
    mass I y ≤ mass I x ∧ mass I x ≤ ubMass C U := by
  unfold mass ubMass
  rw [← sumCells a.cover (fun i => Real.exp (x i)),
      ← sumCells a.cover (fun i => Real.exp (y i))]
  constructor
  · apply sum_le_sum
    intro u hu
    have h := sum_congr (s₁ := u) (s₂ := u) rfl
      (fun i hi => congrArg Real.exp (a.mean u hu i hi))
    rw [h, sum_const, nsmul_eq_mul]
    exact jensenCell x u (a.cover.live u hu)
  · apply sum_le_sum
    intro u hu
    simpa using (sum_le_sum (s := u) (f := fun i => Real.exp (x i))
      (g := fun _ => Real.exp (U u))
      (fun i hi => Real.exp_le_exp.mpr (a.bounds u hu i hi).2))

theorem massPos {I : Cell} (hi : I.Nonempty) (x : ℕ → ℝ) : 0 < mass I x :=
  sum_pos (fun i _ => Real.exp_pos (x i)) hi

theorem probSum {I : Cell} (hi : I.Nonempty) (x : ℕ → ℝ) :
    ∑ i ∈ I, prob I x i = 1 := by
  unfold prob
  rw [← sum_div]
  exact div_self (massPos hi x).ne'

theorem probPos {I : Cell} (hi : I.Nonempty) (x : ℕ → ℝ) (i : ℕ) :
    0 < prob I x i := div_pos (Real.exp_pos _) (massPos hi _)

theorem centered {I : Cell} {C : Cells} {x y : ℕ → ℝ}
    {L U : Cell → ℝ} {δ : ℝ} (a : Approx I C x y L U δ) :
    ∑ i ∈ I, prob I y i * (x i - y i) = 0 := by
  rw [← sumCells a.cover]
  apply sum_eq_zero
  intro u hu
  have h : 0 < (u.card : ℝ) := by exact_mod_cast card_pos.mpr (a.cover.live u hu)
  unfold prob
  have he : (∑ i ∈ u, Real.exp (y i) / mass I y * (x i - y i)) =
      ∑ i ∈ u, Real.exp (meanLogit x u) / mass I y * (x i - meanLogit x u) := by
    apply sum_congr rfl
    intro i hi
    rw [a.mean u hu i hi]
  rw [he]
  rw [← mul_sum, sum_sub_distrib, sum_const, nsmul_eq_mul, meanLogit,
    mul_div_cancel₀ _ h.ne', sub_self, mul_zero]

theorem klExpand {I : Cell} (hi : I.Nonempty) (x y : ℕ → ℝ) :
    kl I (prob I x) (prob I y) =
    (∑ i ∈ I, prob I x i * (x i - y i)) - Real.log (mass I x / mass I y) := by
  have h (i : ℕ) : Real.log (prob I x i / prob I y i) =
      (x i - y i) - Real.log (mass I x / mass I y) := by
    rw [Real.log_div (probPos hi x i).ne' (probPos hi y i).ne', prob, prob,
      Real.log_div (Real.exp_pos _).ne' (massPos hi x).ne',
      Real.log_div (Real.exp_pos _).ne' (massPos hi y).ne',
      Real.log_div (massPos hi x).ne' (massPos hi y).ne',
      Real.log_exp, Real.log_exp]
    ring
  unfold kl
  simp_rw [h, mul_sub (prob I x _) (_ - _) (Real.log _)]
  rw [sum_sub_distrib, ← sum_mul, probSum hi, one_mul]

/-- Total dense attention mass residing inside closed cells of `C`. -/
def loadClosed (I : Cell) (x : ℕ → ℝ) (C : Cells) : ℝ :=
  ∑ u ∈ closedSet C, ∑ i ∈ u, prob I x i

theorem closedBound {I : Cell} {C : Cells} {x y : ℕ → ℝ}
    {L U : Cell → ℝ} {δ : ℝ} (a : Approx I C x y L U δ) :
    loadClosed I x C ≤ eta C I U y := by
  have hx := massPos a.live x
  have hy := massPos a.live y
  apply le_min
  · have h := sumCells a.cover (prob I x)
    rw [probSum a.live] at h
    rw [← h]
    exact sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun u _ _ =>
      sum_nonneg fun i _ => (probPos a.live x i).le
  · apply (le_div_iff₀ hy).mpr
    unfold loadClosed ubMass
    rw [sum_mul]
    apply sum_le_sum
    intro u hu
    have hc := (mem_filter.mp hu).1
    rw [sum_mul]
    have h0 (i : ℕ) (hi : i ∈ u) :
        prob I x i * mass I y ≤ Real.exp (U u) := by
      calc
        _ ≤ prob I x i * mass I x :=
          mul_le_mul_of_nonneg_left (sandwich I C x y L U δ a).1 (probPos a.live x i).le
        _ = Real.exp (x i) := div_mul_cancel₀ _ hx.ne'
        _ ≤ _ := Real.exp_le_exp.mpr (a.bounds u hc i hi).2
    simpa using sum_le_sum h0

theorem cellDeviation {I : Cell} {C : Cells} {x y : ℕ → ℝ}
    {L U : Cell → ℝ} {δ : ℝ} (a : Approx I C x y L U δ)
    {u : Cell} (hu : u ∈ C) {i : ℕ} (hi : i ∈ u) :
    |x i - y i| ≤ U u - L u := by
  obtain ⟨l, h₁, h₂, r⟩ := meanBounds x u (a.cover.live u hu) _ _ (a.bounds u hu)
  have hl := l.trans h₁
  have hr := h₂.trans r
  obtain ⟨le₁, le₂⟩ := a.bounds u hu i hi
  rw [a.mean u hu i hi, abs_le]
  constructor <;> linarith

theorem deviation {I : Cell} {C : Cells} {x y : ℕ → ℝ}
    {L U : Cell → ℝ} {δ : ℝ} (a : Approx I C x y L U δ)
    {i : ℕ} (hi : i ∈ I) : |x i - y i| ≤ δ := by
  obtain ⟨u, hu, h⟩ := a.cover.total i hi
  exact (cellDeviation a hu h).trans (a.spread u hu)

theorem sumClosed {I : Cell} {C : Cells} {x y : ℕ → ℝ}
    {L U : Cell → ℝ} {δ : ℝ} (a : Approx I C x y L U δ)
    (f : ℕ → ℝ) (b : ℝ) (hb : 0 ≤ b)
    (h : ∀ i ∈ I, f i ≤ prob I x i * b)
    (hz : ∀ i ∈ I, x i = y i → f i ≤ 0) :
    ∑ i ∈ I, f i ≤ eta C I U y * b := by
  refine le_trans ?_ (mul_le_mul_of_nonneg_right (closedBound a) hb)
  rw [← sumCells a.cover, loadClosed, closedSet, sum_filter, sum_mul]
  apply sum_le_sum
  intro u hu
  split
  · rw [sum_mul]
    exact sum_le_sum fun i hi => h i (a.cover.inside u hu hi)
  · rename_i hsmall
    rw [zero_mul]
    apply sum_nonpos
    intro i hi
    have hcard := card_pos.mpr (a.cover.live u hu)
    obtain ⟨j, hj⟩ := card_eq_one.mp (show u.card = 1 by omega)
    apply hz i (a.cover.inside u hu hi)
    rw [a.mean u hu i hi]
    subst u
    simp [meanLogit, mem_singleton.mp hi]

/-- Exact TV and forward-KL error bounds (`ErrorSpec`) in residual mass `eta` and spread `δ`. -/
theorem errorBounds (I : Cell) (C : Cells) (x y : ℕ → ℝ)
    (L U : Cell → ℝ) (δ : ℝ) (a : Approx I C x y L U δ) :
    let p := prob I x
    let r := prob I y
    let e := eta C I U y
    tv I p r ≤ e * (1 - Real.exp (-δ)) ∧
    kl I p r ≤ min (e * δ) (2 * δ * tv I p r) := by
  have h0 : 0 ≤ δ := by
    obtain ⟨i, hi⟩ := a.live
    exact (abs_nonneg _).trans (deviation a hi)
  have hy := massPos a.live y
  have hxy := (sandwich I C x y L U δ a).1
  have he : 1 ≤ mass I x / mass I y := (one_le_div hy).mpr hxy
  have hr (i : ℕ) : prob I x i * Real.exp (y i - x i) ≤ prob I y i := by
    rw [prob, prob, div_mul_eq_mul_div, ← Real.exp_add, add_sub_cancel]
    exact div_le_div_of_nonneg_left (Real.exp_pos _).le hy hxy
  constructor
  · have ht : tv I (prob I x) (prob I y) =
        ∑ i ∈ I, max (prob I x i - prob I y i) 0 := by
      have eq (w : ℝ) : max w 0 = (|w| + w) / 2 := by
        rcases le_total 0 w with h | h
        · rw [max_eq_left h, abs_of_nonneg h]
          ring
        · rw [max_eq_right h, abs_of_nonpos h]
          ring
      simp_rw [eq]
      rw [← sum_div, sum_add_distrib, sum_sub_distrib, probSum a.live,
        probSum a.live, sub_self, add_zero]
      rfl
    rw [ht]
    have hd : 0 ≤ 1 - Real.exp (-δ) :=
      sub_nonneg.mpr (Real.exp_le_one_iff.mpr (neg_nonpos.mpr h0))
    apply sumClosed a _ _ hd
    · intro i hi
      have h := (le_abs_self _).trans (deviation a hi)
      have hi' := (mul_le_mul_of_nonneg_left
        (Real.exp_le_exp.mpr (show -δ ≤ y i - x i by linarith))
        (probPos a.live x i).le).trans (hr i)
      exact max_le (by linarith) (mul_nonneg (probPos a.live x i).le hd)
    · intro i _ hi
      have h := hr i
      rw [hi, sub_self, Real.exp_zero, mul_one] at h
      exact max_le (sub_nonpos.mpr h) le_rfl
  · rw [klExpand a.live]
    refine le_trans (sub_le_self _ (Real.log_nonneg he)) (le_min ?_ ?_)
    · apply sumClosed a _ _ h0
      · exact fun i hi => mul_le_mul_of_nonneg_left
          ((le_abs_self _).trans (deviation a hi)) (probPos a.live x i).le
      · intro i _ hi
        rw [hi, sub_self, mul_zero]
    · have eq : 2 * δ * tv I (prob I x) (prob I y) =
          ∑ i ∈ I, |prob I x i - prob I y i| * δ := by
        rw [← sum_mul, tv]
        ring
      rw [eq, ← sub_zero (∑ i ∈ I, prob I x i * (x i - y i)), ← centered a,
        ← sum_sub_distrib]
      apply sum_le_sum
      intro i hi
      rw [← sub_mul]
      exact (le_abs_self _).trans (by
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (deviation a hi) (abs_nonneg _))

/-- Sharper per-cell TV and forward-KL error bounds weighted by each closed cell's own upper mass
`|u| * exp(U u)` and local spread `U u - L u`. -/
theorem errorBounds_perCell (I : Cell) (C : Cells) (x y : ℕ → ℝ)
    (L U : Cell → ℝ) (δ : ℝ) (a : Approx I C x y L U δ) :
    tv I (prob I x) (prob I y) ≤
      (∑ u ∈ closedSet C, (u.card : ℝ) * Real.exp (U u) * (1 - Real.exp (-(U u - L u)))) /
        mass I y ∧
    kl I (prob I x) (prob I y) ≤
      (∑ u ∈ closedSet C, (u.card : ℝ) * Real.exp (U u) * (U u - L u)) / mass I y := by
  have hx := massPos a.live x
  have hy := massPos a.live y
  have hxy := (sandwich I C x y L U δ a).1
  have he : 1 ≤ mass I x / mass I y := (one_le_div hy).mpr hxy
  have hr (i : ℕ) : prob I x i * Real.exp (y i - x i) ≤ prob I y i := by
    rw [prob, prob, div_mul_eq_mul_div, ← Real.exp_add, add_sub_cancel]
    exact div_le_div_of_nonneg_left (Real.exp_pos _).le hy hxy
  have hprob_ub (u : Cell) (hu : u ∈ C) (i : ℕ) (hi : i ∈ u) :
      prob I x i ≤ Real.exp (U u) / mass I y := by
    rw [le_div_iff₀ hy]
    calc
      prob I x i * mass I y ≤ prob I x i * mass I x :=
        mul_le_mul_of_nonneg_left hxy (probPos a.live x i).le
      _ = Real.exp (x i) := div_mul_cancel₀ _ hx.ne'
      _ ≤ Real.exp (U u) := Real.exp_le_exp.mpr (a.bounds u hu i hi).2
  constructor
  · have ht : tv I (prob I x) (prob I y) =
        ∑ i ∈ I, max (prob I x i - prob I y i) 0 := by
      have eq (w : ℝ) : max w 0 = (|w| + w) / 2 := by
        rcases le_total 0 w with h | h
        · rw [max_eq_left h, abs_of_nonneg h]; ring
        · rw [max_eq_right h, abs_of_nonpos h]; ring
      simp_rw [eq]
      rw [← sum_div, sum_add_distrib, sum_sub_distrib, probSum a.live,
        probSum a.live, sub_self, add_zero]
      rfl
    rw [ht, ← sumCells a.cover, closedSet, sum_filter, sum_div]
    apply sum_le_sum
    intro u hu
    split
    · have hsp : 0 ≤ U u - L u := by
        obtain ⟨i, hi⟩ := a.cover.live u hu
        exact (abs_nonneg _).trans (cellDeviation a hu hi)
      have hd : 0 ≤ 1 - Real.exp (-(U u - L u)) :=
        sub_nonneg.mpr (Real.exp_le_one_iff.mpr (neg_nonpos.mpr hsp))
      have hterm : ∀ i ∈ u,
          max (prob I x i - prob I y i) 0 ≤
            Real.exp (U u) * (1 - Real.exp (-(U u - L u))) / mass I y := by
        intro i hi
        have hdev := (le_abs_self _).trans (cellDeviation a hu hi)
        have hi' := (mul_le_mul_of_nonneg_left
          (Real.exp_le_exp.mpr (show -(U u - L u) ≤ y i - x i by linarith))
          (probPos a.live x i).le).trans (hr i)
        have h1 : max (prob I x i - prob I y i) 0 ≤
            prob I x i * (1 - Real.exp (-(U u - L u))) :=
          max_le (by linarith) (mul_nonneg (probPos a.live x i).le hd)
        have h2 := mul_le_mul_of_nonneg_right (hprob_ub u hu i hi) hd
        rw [div_mul_eq_mul_div] at h2
        exact h1.trans h2
      have hsum := sum_le_sum hterm
      rw [sum_const, nsmul_eq_mul] at hsum
      simpa [mul_div_assoc, mul_assoc] using hsum
    · rename_i hsmall
      rw [zero_div]
      apply sum_nonpos
      intro i hi
      have hcard := card_pos.mpr (a.cover.live u hu)
      obtain ⟨j, hj⟩ := card_eq_one.mp (show u.card = 1 by omega)
      have hxy_i : x i = y i := by
        rw [a.mean u hu i hi]
        subst u
        simp [meanLogit, mem_singleton.mp hi]
      have h := hr i
      rw [hxy_i, sub_self, Real.exp_zero, mul_one] at h
      exact max_le (sub_nonpos.mpr h) le_rfl
  · rw [klExpand a.live]
    refine le_trans (sub_le_self _ (Real.log_nonneg he)) ?_
    rw [← sumCells a.cover, closedSet, sum_filter, sum_div]
    apply sum_le_sum
    intro u hu
    split
    · have hsp : 0 ≤ U u - L u := by
        obtain ⟨i, hi⟩ := a.cover.live u hu
        exact (abs_nonneg _).trans (cellDeviation a hu hi)
      have hterm : ∀ i ∈ u,
          prob I x i * (x i - y i) ≤ Real.exp (U u) * (U u - L u) / mass I y := by
        intro i hi
        have h1 : prob I x i * (x i - y i) ≤ prob I x i * (U u - L u) :=
          mul_le_mul_of_nonneg_left ((le_abs_self _).trans (cellDeviation a hu hi))
            (probPos a.live x i).le
        have h2 := mul_le_mul_of_nonneg_right (hprob_ub u hu i hi) hsp
        rw [div_mul_eq_mul_div] at h2
        exact h1.trans h2
      have hsum := sum_le_sum hterm
      rw [sum_const, nsmul_eq_mul] at hsum
      simpa [mul_div_assoc, mul_assoc] using hsum
    · rename_i hsmall
      rw [zero_div]
      apply sum_nonpos
      intro i hi
      have hcard := card_pos.mpr (a.cover.live u hu)
      obtain ⟨j, hj⟩ := card_eq_one.mp (show u.card = 1 by omega)
      have hxy_i : x i = y i := by
        rw [a.mean u hu i hi]
        subst u
        simp [meanLogit, mem_singleton.mp hi]
      rw [hxy_i, sub_self, mul_zero]

/-- Combined global-clipped + per-cell TV and forward-KL error bounds (`N07`), taking the minimum
of `errorBounds` and `errorBounds_perCell` to match the monograph's combined certificate. -/
theorem errorBounds_combined (I : Cell) (C : Cells) (x y : ℕ → ℝ)
    (L U : Cell → ℝ) (δ : ℝ) (a : Approx I C x y L U δ) :
    let p := prob I x
    let r := prob I y
    let e := eta C I U y
    tv I p r ≤ min (e * (1 - Real.exp (-δ)))
      ((∑ u ∈ closedSet C, (u.card : ℝ) * Real.exp (U u) * (1 - Real.exp (-(U u - L u)))) / mass I y) ∧
    kl I p r ≤ min (min (e * δ) (2 * δ * tv I p r))
      ((∑ u ∈ closedSet C, (u.card : ℝ) * Real.exp (U u) * (U u - L u)) / mass I y) := by
  have h1 := errorBounds I C x y L U δ a
  have h2 := errorBounds_perCell I C x y L U δ a
  exact ⟨le_min h1.1 h2.1, le_min h1.2 h2.2⟩

/-- Exact compressed-group attention output equivalence (`N08`): emitting one group per cell
`u ∈ C` with log-count-corrected logit `meanLogit x u + Real.log u.card` and mean value
`|u|⁻¹ • ∑ i ∈ u, v i` produces the EXACT same normalized output vector as the expanded
token-level `prob I y` mixture. -/
theorem compressed_group_output_eq {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (I : Cell) (C : Cells) (x y : ℕ → ℝ) (L U : Cell → ℝ) (δ : ℝ)
    (a : Approx I C x y L U δ) (v : ℕ → E) :
    let Zg : ℝ := ∑ u ∈ C, Real.exp (meanLogit x u + Real.log (u.card : ℝ))
    (Zg⁻¹) • (∑ u ∈ C, Real.exp (meanLogit x u + Real.log (u.card : ℝ)) •
      (((u.card : ℝ)⁻¹) • ∑ i ∈ u, v i)) =
      ∑ i ∈ I, prob I y i • v i := by
  intro Zg
  have hcell_exp (u : Cell) (hu : u ∈ C) :
      Real.exp (meanLogit x u + Real.log (u.card : ℝ)) = (u.card : ℝ) * Real.exp (meanLogit x u) := by
    have hc : (0 : ℝ) < u.card := by exact_mod_cast card_pos.mpr (a.cover.live u hu)
    rw [Real.exp_add, Real.exp_log hc, mul_comm]
  have hZg : Zg = mass I y := by
    unfold Zg mass
    rw [← sumCells a.cover]
    apply sum_congr rfl
    intro u hu
    rw [hcell_exp u hu]
    have hsum : (∑ i ∈ u, Real.exp (y i)) = ∑ _i ∈ u, Real.exp (meanLogit x u) :=
      sum_congr rfl (fun i hi => congrArg Real.exp (a.mean u hu i hi))
    rw [hsum, sum_const, nsmul_eq_mul]
  rw [hZg]
  have hnum :
      (∑ u ∈ C, Real.exp (meanLogit x u + Real.log (u.card : ℝ)) •
        (((u.card : ℝ)⁻¹) • ∑ i ∈ u, v i)) =
        ∑ i ∈ I, Real.exp (y i) • v i := by
    have hbi : C.biUnion id = I := by
      ext i
      rw [mem_biUnion]
      exact ⟨by rintro ⟨u, hu, hi⟩; exact a.cover.inside u hu hi, a.cover.total i⟩
    have hd : (C : Set Cell).PairwiseDisjoint id := fun u hu w hw hne =>
      disjoint_left.mpr fun i hi hj => hne (a.cover.unique u hu w hw i hi hj)
    rw [← hbi, sum_biUnion hd]
    apply sum_congr rfl
    intro u hu
    have hc : (u.card : ℝ) ≠ 0 := by exact_mod_cast (card_pos.mpr (a.cover.live u hu)).ne'
    rw [hcell_exp u hu, smul_smul, mul_comm (u.card : ℝ), mul_assoc, mul_inv_cancel₀ hc, mul_one,
      smul_sum]
    apply sum_congr rfl
    intro i hi
    rw [a.mean u hu i hi]
  rw [hnum, smul_sum]
  apply sum_congr rfl
  intro i _
  rw [smul_smul, prob, div_eq_inv_mul]

/-- Constructive finite-row deterministic mean-routing miss (`B02`): for any block size `N ≥ 2`,
competitor count `b ≥ 1`, row length `m ≥ (b + 1) * N`, temperature `τ > 0`, margin `M : ℝ`,
failure tolerance `0 < α < 1`, and distractor level `1 / N < c < 1`, constructs an actual token
row `I = range m`, score function `s`, target block `u₀ = range N` containing needle `0`, and `b`
disjoint equal-size competing blocks `u_r = Ico (r * N) ((r + 1) * N)` (`1 ≤ r ≤ b`) such that:
1. Dense argmax margin is `≥ M` (`M ≤ s 0 - c * A` and `∀ i ∈ I, i ≠ 0 → s i ≤ c * A`),
2. Actual dense softmax probability satisfies `1 - α ≤ prob I (fun i => s i / τ) 0`,
3. Target block mean is `A / N < c * A` while every competing block has mean `c * A`, and
4. Target block `u₀` has `b ≤ rank0 F (meanLogit s) idn u₀` on the `(b + 1)`-block frontier `F`,
   so EVERY top-`b` mean router deterministically excludes `u₀`. -/
theorem static_mean_dilution_row_miss {N b m : ℕ} (hN : 2 ≤ N) (hb : 1 ≤ b)
    (hm : (b + 1) * N ≤ m) {τ M α c : ℝ} (hτ : 0 < τ) (hα0 : 0 < α) (hα1 : α < 1)
    (hc1 : (1 : ℝ) / N < c) (hc2 : c < 1) (idn : Cell → ℕ) :
    ∃ (A : ℝ) (s : ℕ → ℝ),
      let I : Cell := range m
      let u0 : Cell := range N
      let comp : ℕ → Cell := fun r => Ico (r * N) ((r + 1) * N)
      let F : Cells := insert u0 ((Icc 1 b).image comp)
      0 < A ∧
      M ≤ s 0 - c * A ∧
      (∀ i ∈ I, i ≠ 0 → s i ≤ c * A) ∧
      1 - α ≤ prob I (fun i => s i / τ) 0 ∧
      meanLogit s u0 = A / N ∧
      (∀ r ∈ Icc 1 b, meanLogit s (comp r) = c * A) ∧
      meanLogit s u0 < c * A ∧
      b ≤ rank0 F (meanLogit s) idn u0 := by
  classical
  obtain ⟨A, hApos, hM, hprob_surr, hmean_lt⟩ :=
    static_mean_dilution_miss (m := m) (M := M) hN hτ hα0 hα1 hc1 hc2
  let s : ℕ → ℝ := fun i =>
    if i = 0 then A else if N ≤ i ∧ i < (b + 1) * N then c * A else 0
  refine ⟨A, s, ?_⟩
  intro I u0 comp F
  have hcA_nn : 0 ≤ c * A := by
    have hc_pos : 0 < c := lt_trans (by positivity) hc1
    exact mul_nonneg hc_pos.le hApos.le
  have hs0 : s 0 = A := by simp [s]
  have hs_other : ∀ i ∈ I, i ≠ 0 → s i ≤ c * A := by
    intro i _ hne
    simp only [s, ite_eq_right hne]
    split_ifs
    · exact le_rfl
    · exact hcA_nn
  have hprob_actual : 1 - α ≤ prob I (fun i => s i / τ) 0 := by
    have h0_mem : 0 ∈ I := mem_range.mpr (by nlinarith)
    have hmass_le :
        mass I (fun i => s i / τ) ≤
          Real.exp (A / τ) * (1 + ((m - 1 : ℕ) : ℝ) * Real.exp (-((1 - c) * A) / τ)) := by
      unfold mass
      rw [← add_sum_erase _ _ h0_mem]
      dsimp only
      rw [hs0]
      have herase :
          ∑ i ∈ I.erase 0, Real.exp (s i / τ) ≤
            ∑ _i ∈ I.erase 0, Real.exp (c * A / τ) := by
        apply sum_le_sum
        intro i hi
        have hne : i ≠ 0 := (mem_erase.mp hi).1
        have hiI : i ∈ I := (mem_erase.mp hi).2
        exact Real.exp_le_exp.mpr (div_le_div_of_nonneg_right (hs_other i hiI hne) hτ.le)
      rw [sum_const, card_erase_of_mem h0_mem, card_range, nsmul_eq_mul] at herase
      have hexp_eq : Real.exp (c * A / τ) = Real.exp (A / τ) * Real.exp (-((1 - c) * A) / τ) := by
        rw [← Real.exp_add]
        congr 1
        field_simp [hτ.ne']
        ring
      rw [hexp_eq] at herase
      linarith
    have hden_pos : 0 < 1 + ((m - 1 : ℕ) : ℝ) * Real.exp (-((1 - c) * A) / τ) := by positivity
    have hmass_pos : 0 < mass I (fun i => s i / τ) := massPos ⟨0, h0_mem⟩ _
    unfold prob
    dsimp only
    rw [hs0]
    have hdiv :
        1 / (1 + ((m - 1 : ℕ) : ℝ) * Real.exp (-((1 - c) * A) / τ)) ≤
          Real.exp (A / τ) / mass I (fun i => s i / τ) := by
      rw [div_le_div_iff₀ hden_pos hmass_pos]
      linarith
    exact hprob_surr.trans hdiv
  have hmean_u0 : meanLogit s u0 = A / N := by
    unfold meanLogit
    have h0_u0 : 0 ∈ u0 := mem_range.mpr (by omega)
    have hsum : (∑ i ∈ u0, s i) = A := by
      rw [Finset.sum_eq_single 0]
      · exact hs0
      · intro i hi hne
        have hi_lt : i < N := mem_range.mp hi
        simp only [s, ite_eq_right hne]
        rw [ite_eq_right (by omega)]
      · intro h; exact (h h0_u0).elim
    rw [hsum, card_range]
  have hmean_comp : ∀ r ∈ Icc 1 b, meanLogit s (comp r) = c * A := by
    intro r hr
    have hr1 : 1 ≤ r := (mem_Icc.mp hr).1
    have hrb : r ≤ b := (mem_Icc.mp hr).2
    have hcard : (comp r).card = N := by
      simp only [comp, Nat.card_Ico]
      have : (r + 1) * N = r * N + N := by ring
      omega
    have hsum : (∑ i ∈ comp r, s i) = (N : ℝ) * (c * A) := by
      have hcongr : (∑ i ∈ comp r, s i) = ∑ _i ∈ comp r, (c * A) := by
        apply sum_congr rfl
        intro i hi
        have hi1 : r * N ≤ i := (mem_Ico.mp hi).1
        have hi2 : i < (r + 1) * N := (mem_Ico.mp hi).2
        have hne : i ≠ 0 := by nlinarith
        have hge : N ≤ i := by nlinarith
        have hlt : i < (b + 1) * N := by nlinarith
        have hand : N ≤ i ∧ i < (b + 1) * N := ⟨hge, hlt⟩
        simp only [s, ite_eq_right hne, ite_eq_left hand]
      rw [hcongr, sum_const, hcard, nsmul_eq_mul]
    unfold meanLogit
    rw [hsum, hcard]
    have hNpos : (N : ℝ) ≠ 0 := by exact_mod_cast (by omega : N ≠ 0)
    field_simp [hNpos]
  have hrank_ge : b ≤ rank0 F (meanLogit s) idn u0 := by
    unfold rank0 countIf
    have hsub : (Icc 1 b).image comp ⊆ F.filter (fun v => ahead (meanLogit s) idn v u0) := by
      intro v hv
      obtain ⟨r, hr, rfl⟩ := mem_image.mp hv
      rw [mem_filter]
      refine ⟨mem_insert_of_mem (mem_image_of_mem comp hr), Or.inl ?_⟩
      rw [hmean_u0, hmean_comp r hr]
      exact hmean_lt
    have hinj_c : Set.InjOn comp (Icc 1 b : Set ℕ) := by
      intro r1 _ r2 _ heq
      have h1 : r1 * N ∈ comp r2 := by
        rw [← heq]
        exact mem_Ico.mpr ⟨le_rfl, by nlinarith⟩
      have h2 : r2 * N ∈ comp r1 := by
        rw [heq]
        exact mem_Ico.mpr ⟨le_rfl, by nlinarith⟩
      have ha := (mem_Ico.mp h1).1
      have hb' := (mem_Ico.mp h2).1
      have hmul : r1 * N = r2 * N := by omega
      exact Nat.eq_of_mul_eq_mul_right (by omega : 0 < N) hmul
    have hcard_img : ((Icc 1 b).image comp).card = b := by
      rw [card_image_of_injOn hinj_c, Nat.card_Icc]
      omega
    have hle := card_le_card hsub
    rw [hcard_img] at hle
    exact hle
  exact ⟨hApos, by rwa [hs0], hs_other, hprob_actual, hmean_u0, hmean_comp, by rwa [hmean_u0], hrank_ge⟩

/-- Attention value output error bound in ANY normed space (`L_∞`, `L_2`, etc.):
`‖o - õ‖ ≤ 2 * M * TV(p, r)` where `M = max_{i ∈ I} ‖v i‖`. -/
theorem valueBound {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (I : Cell) (p r : ℕ → ℝ) (v : ℕ → E) (M : ℝ) (h : ∀ i ∈ I, ‖v i‖ ≤ M) :
    ‖(∑ i ∈ I, p i • v i) - ∑ i ∈ I, r i • v i‖ ≤ 2 * M * tv I p r := by
  rw [← sum_sub_distrib]
  refine (norm_sum_le _ _).trans ?_
  have he : 2 * M * tv I p r = ∑ i ∈ I, |p i - r i| * M := by
    rw [← sum_mul, tv]
    ring
  rw [he]
  apply sum_le_sum
  intro i hi
  rw [← sub_smul, norm_smul, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_left (h i hi) (abs_nonneg _)

/-- Negative witness (`B06`): certified residual upper-bound mass `eta ≤ ε₀` alone admits NO finite
forward-KL upper bound without controlling score spread `δ`. For any `0 < ε₀` and any `K : ℝ`,
there exist `(a, M)` and a valid 3-token instance (`{0}` exact at logit `0`, closed pair `{1, 2}`
at logits `(a, -M)`) exporting a FULL `Approx` certificate with `eta ≤ ε₀` yet
`K < kl I (prob I x) (prob I y)`. -/
theorem kl_unbounded_from_mass_alone {ε₀ : ℝ} (hε : 0 < ε₀) (K : ℝ) :
    ∃ (a M : ℝ),
      let I : Cell := {0, 1, 2}
      let C : Cells := {{0}, {1, 2}}
      let x : ℕ → ℝ := fun i => if i = 0 then 0 else if i = 1 then a else -M
      let y : ℕ → ℝ := fun i => if i = 0 then 0 else (a - M) / 2
      let L : Cell → ℝ := fun u => if u = {0} then 0 else -M
      let U : Cell → ℝ := fun u => if u = {0} then 0 else a
      Approx I C x y L U (a + M) ∧ eta C I U y ≤ ε₀ ∧ K < kl I (prob I x) (prob I y) := by
  let a : ℝ := Real.log (min 1 (ε₀ / 2))
  have ha_pos : 0 < min 1 (ε₀ / 2) := lt_min (by norm_num) (by linarith)
  have hexp_a : Real.exp a = min 1 (ε₀ / 2) := Real.exp_log ha_pos
  have ha_le0 : a ≤ 0 := by
    have : Real.exp a ≤ Real.exp 0 := by
      rw [hexp_a, Real.exp_zero]
      exact min_le_left _ _
    exact Real.exp_le_exp.mp this
  let p1_lb : ℝ := Real.exp a / (1 + 2 * Real.exp a)
  have hp1_pos : 0 < p1_lb := by positivity
  let M : ℝ := max (1 - a) (4 * ((max K 0 + Real.log (1 + 2 * Real.exp a) + 1) / p1_lb) - a)
  have hM_ge : -M ≤ a := by
    have : 1 - a ≤ M := le_max_left _ _
    linarith
  refine ⟨a, M, ?_⟩
  intro I C x y L U
  have happrox : Approx I C x y L U (a + M) := by
    refine ⟨⟨0, by simp [I]⟩, ?_, ?_, ?_, ?_, ?_⟩
    · constructor
      · rfl
      · intro g hg
        simp only [C, mem_insert, mem_singleton] at hg
        rcases hg with rfl | rfl <;> decide
      · intro g hg
        simp only [C, mem_insert, mem_singleton] at hg
        rcases hg with rfl | rfl <;> decide
      · intro i hi
        simp only [I, mem_insert, mem_singleton] at hi
        rcases hi with rfl | rfl | rfl
        · exact ⟨{0}, by simp [C], by simp⟩
        · exact ⟨{1, 2}, by simp [C], by simp⟩
        · exact ⟨{1, 2}, by simp [C], by simp⟩
      · intro g hg h hh i hi hj
        simp only [C, mem_insert, mem_singleton] at hg hh
        rcases hg with rfl | rfl <;> rcases hh with rfl | rfl
        · rfl
        · simp at hi hj; omega
        · simp at hi hj; omega
        · rfl
    · intro u hu i hi
      simp only [C, mem_insert, mem_singleton] at hu
      rcases hu with rfl | rfl
      · have hi0 : i = 0 := mem_singleton.mp hi
        subst hi0
        simp [y, meanLogit, x]
      · simp only [mem_insert, mem_singleton] at hi
        have h12 : ({1, 2} : Cell).card = 2 := by decide
        have hne : (1 : ℕ) ≠ 2 := by decide
        have hmean12 : meanLogit x {1, 2} = (a - M) / 2 := by
          unfold meanLogit
          rw [sum_pair hne, h12]
          simp [x]
          ring
        rw [hmean12]
        rcases hi with rfl | rfl <;> simp [y]
    · intro u hu i hi
      simp only [C, mem_insert, mem_singleton] at hu
      rcases hu with rfl | rfl
      · have hi0 : i = 0 := mem_singleton.mp hi
        subst hi0
        simp [L, U, x]
      · have hne0 : ({1, 2} : Cell) ≠ {0} := by decide
        simp only [L, U, ite_eq_right hne0]
        simp only [mem_insert, mem_singleton] at hi
        rcases hi with rfl | rfl
        · simp only [x, Nat.reduceEqDiff, ite_false, ite_true]
          exact ⟨hM_ge, le_rfl⟩
        · simp only [x, Nat.reduceEqDiff, ite_false]
          exact ⟨le_rfl, hM_ge⟩
    · intro u hu hcard
      simp only [C, mem_insert, mem_singleton] at hu
      rcases hu with rfl | rfl
      · simp [L, U]
      · exfalso
        have : ({1, 2} : Cell).card = 2 := by decide
        omega
    · intro u hu
      simp only [C, mem_insert, mem_singleton] at hu
      rcases hu with rfl | rfl
      · simp only [L, U, ite_true, sub_self]
        linarith
      · have hne0 : ({1, 2} : Cell) ≠ {0} := by decide
        simp only [L, U, ite_eq_right hne0]
        linarith
  refine ⟨happrox, ?_, ?_⟩
  · have hclosed : closedSet C = {{1, 2}} := by decide
    have hmass_y : mass I y = 1 + 2 * Real.exp ((a - M) / 2) := by
      have h012 : I = {0, 1, 2} := rfl
      rw [mass, h012]
      simp only [mem_insert, mem_singleton, OfNat.zero_ne_ofNat, OfNat.one_ne_ofNat,
        Nat.reduceEqDiff, or_self, not_false_eq_true, sum_insert, sum_singleton, y, ite_true,
        ite_false, Real.exp_zero]
      ring
    have hub : ubMass (closedSet C) U = 2 * Real.exp a := by
      rw [hclosed, ubMass, sum_singleton]
      have hne : ({1, 2} : Cell) ≠ {0} := by decide
      have hcard : ({1, 2} : Cell).card = 2 := by decide
      simp [U, hne, hcard]
    unfold eta
    refine (min_le_right _ _).trans ?_
    rw [hub, hmass_y]
    have hden_ge : 1 ≤ 1 + 2 * Real.exp ((a - M) / 2) := by linarith [Real.exp_pos ((a - M) / 2)]
    have hle1 : 2 * Real.exp a / (1 + 2 * Real.exp ((a - M) / 2)) ≤ 2 * Real.exp a :=
      div_le_self (by positivity) hden_ge
    have hle2 : 2 * Real.exp a ≤ ε₀ := by
      rw [hexp_a]
      have := min_le_right 1 (ε₀ / 2)
      linarith
    exact hle1.trans hle2
  · have hI_ne : I.Nonempty := ⟨0, by simp [I]⟩
    rw [klExpand hI_ne x y]
    have hmass_x : mass I x = 1 + Real.exp a + Real.exp (-M) := by
      rw [mass]
      simp only [I, mem_insert, mem_singleton, OfNat.zero_ne_ofNat, OfNat.one_ne_ofNat,
        Nat.reduceEqDiff, or_self, not_false_eq_true, sum_insert, sum_singleton, x, ite_true,
        ite_false, Real.exp_zero]
      ring
    have hmass_y : mass I y = 1 + 2 * Real.exp ((a - M) / 2) := by
      rw [mass]
      simp only [I, mem_insert, mem_singleton, OfNat.zero_ne_ofNat, OfNat.one_ne_ofNat,
        Nat.reduceEqDiff, or_self, not_false_eq_true, sum_insert, sum_singleton, y, ite_true,
        ite_false, Real.exp_zero]
      ring
    have hmx_le : mass I x ≤ 1 + 2 * Real.exp a := by
      rw [hmass_x]
      have : Real.exp (-M) ≤ Real.exp a := Real.exp_le_exp.mpr hM_ge
      linarith
    have hmy_ge : 1 ≤ mass I y := by
      rw [hmass_y]
      linarith [Real.exp_pos ((a - M) / 2)]
    have hlog_le : Real.log (mass I x / mass I y) ≤ Real.log (1 + 2 * Real.exp a) := by
      apply Real.log_le_log (div_pos (massPos hI_ne x) (massPos hI_ne y))
      exact (div_le_self (massPos hI_ne x).le hmy_ge).trans hmx_le
    have hsum_eq :
        (∑ i ∈ I, prob I x i * (x i - y i)) =
          (prob I x 1 - prob I x 2) * ((a + M) / 2) := by
      simp only [I, mem_insert, mem_singleton, OfNat.zero_ne_ofNat, OfNat.one_ne_ofNat,
        Nat.reduceEqDiff, or_self, not_false_eq_true, sum_insert, sum_singleton, x, y, ite_true,
        ite_false]
      ring
    have hdiff_p : p1_lb / 2 ≤ prob I x 1 - prob I x 2 := by
      have hp1 : p1_lb ≤ prob I x 1 := by
        unfold p1_lb prob
        simp only [x, ite_true]
        exact div_le_div_of_nonneg_left (Real.exp_pos a).le (massPos hI_ne x) hmx_le
      have hratio : Real.exp (-M) ≤ Real.exp a / 2 := by
        have hgap : (1 : ℝ) ≤ a + M := by
          have : 1 - a ≤ M := le_max_left _ _
          linarith
        have h1 : Real.exp (-M) / Real.exp a = Real.exp (-(a + M)) := by
          rw [← Real.exp_sub]
          ring_nf
        have h2 : Real.exp (-(a + M)) ≤ Real.exp (-1) := Real.exp_le_exp.mpr (by linarith)
        have h3 : Real.exp (-1) ≤ (1 : ℝ) / 2 := by
          rw [Real.exp_neg, inv_le_comm₀ (Real.exp_pos 1) (by norm_num)]
          have : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
          linarith
        have hdiv : Real.exp (-M) / Real.exp a ≤ 1 / 2 := h1.symm ▸ h2.trans h3
        have := (div_le_iff₀ (Real.exp_pos a)).mp hdiv
        linarith
      have hp2 : prob I x 2 ≤ prob I x 1 / 2 := by
        unfold prob
        simp only [x, Nat.reduceEqDiff, ite_false, ite_true]
        rw [div_div]
        have hmx_pos : 0 < mass I x := massPos hI_ne x
        rw [div_le_div_iff₀ hmx_pos (by positivity)]
        nlinarith
      linarith
    have haM_ge : 4 * ((max K 0 + Real.log (1 + 2 * Real.exp a) + 1) / p1_lb) ≤ a + M := by
      have : 4 * ((max K 0 + Real.log (1 + 2 * Real.exp a) + 1) / p1_lb) - a ≤ M := le_max_right _ _
      linarith
    have hterm_ge :
        max K 0 + Real.log (1 + 2 * Real.exp a) + 1 ≤
          (prob I x 1 - prob I x 2) * ((a + M) / 2) := by
      have haM_pos : 0 ≤ (a + M) / 2 := by
        have : 1 - a ≤ M := le_max_left _ _
        linarith
      have h1 : (p1_lb / 2) * ((a + M) / 2) ≤ (prob I x 1 - prob I x 2) * ((a + M) / 2) :=
        mul_le_mul_of_nonneg_right hdiff_p haM_pos
      have h2 : max K 0 + Real.log (1 + 2 * Real.exp a) + 1 ≤ (p1_lb / 2) * ((a + M) / 2) := by
        have hmul := mul_le_mul_of_nonneg_left haM_ge (show 0 ≤ p1_lb / 4 by linarith)
        have hsimp : (p1_lb / 4) * (4 * ((max K 0 + Real.log (1 + 2 * Real.exp a) + 1) / p1_lb)) =
            max K 0 + Real.log (1 + 2 * Real.exp a) + 1 := by
          field_simp [hp1_pos.ne']
        linarith
      exact h2.trans h1
    rw [hsum_eq]
    linarith [le_max_left K 0]

/-! ## §6. Two-Sided Prefill & Decode Complexity, Memory & Asymptotic Crossover -/

/-- Geometric level-by-level selection quota: `B` page openings at level `0`, and
`b + (B - 1) / 2^j` internal splits at level `j ≥ 1` (or `0` when `B = 0`). -/
def quota (B b j : ℕ) : ℕ :=
  if j = 0 then B else if B = 0 then 0 else b + (B - 1) / 2 ^ j

/-- Upper bound on active remote dyadic levels for `n` complete pages. -/
def levels (n : ℕ) : ℕ := Nat.log 2 (n + 2)

/-- Total internal split budget across active levels. -/
def splitCap (n B b : ℕ) : ℕ :=
  ∑ j ∈ range (levels n), quota B b (j + 1)

/-- Final softmax group count after `splits` binary splits and `opens` page openings of width `P`. -/
def entries (roots splits opens P : ℕ) : ℕ :=
  roots + splits - opens + P * opens

/-- Per-query work units at document length `m` under extra-page budget `B` and base width `b`. -/
def rowUnits (m B b : ℕ) : ℕ :=
  let a := pages m
  let r := nodes (depth m) a
  let f := splitCap a B b
  let o := min a B
  (m - 16 * a) + (r + 2 * f) + entries r f o 16

/-- Total prefill work units over document length `T`, including `k`-charged tree construction. -/
def totalUnits (T B b k : ℕ) : ℕ :=
  (∑ i ∈ range T, rowUnits (i + 1) B b) + k * slots (depth T) (pages T)

theorem floorSeries (l m : ℕ) :
    ∑ j ∈ range l, m / 2 ^ (j + 1) ≤ m := by
  induction l generalizing m with
  | zero => simp
  | succ l ih =>
    rw [sum_range_succ']
    have h : ∀ i : ℕ, m / 2 ^ (i + 1 + 1) = m / 2 / 2 ^ (i + 1) := by
      intro i
      rw [Nat.div_div_eq_div_mul, pow_succ' 2 (i + 1)]
    simp_rw [h]
    specialize ih (m / 2)
    simp only [zero_add, pow_one]
    omega

/-- Exact split-budget upper bound (`SplitSpec`): `splitCap n B b ≤ b * levels n + B`. -/
theorem splitBound (n B b : ℕ) : splitCap n B b ≤ b * levels n + B := by
  have h : splitCap n B b ≤
      ∑ j ∈ range (levels n), (b + (B - 1) / 2 ^ (j + 1)) := by
    apply sum_le_sum
    intro j _
    simp only [quota, Nat.succ_ne_zero, ↓reduceIte]
    split
    · exact Nat.zero_le _
    · exact le_rfl
  rw [sum_add_distrib, sum_const, card_range, smul_eq_mul, mul_comm _ b] at h
  have h' := floorSeries (levels n) (B - 1)
  omega

/-- Number of blocks available at level `j` starting from `n` base pages under the v7.3/v8.0
carry rule `n_{j+1} = older n_j`. -/
def avail (n : ℕ) : ℕ → ℕ
  | 0 => n
  | j + 1 => older (avail n j)

/-- Full-quota frontier size at level `j` descending from top level `L`. -/
def frontierSize (n B b L j : ℕ) : ℕ :=
  if L ≤ j then 0
  else keep (avail n j) + 2 * min (frontierSize n B b L (j + 1)) (quota B b (j + 1))
termination_by L - j

/-- Exact full-quota opening count: for `b ≥ 1` and `L` above all active levels (`avail n L = 0`),
the full-quota geometric frontier satisfies `min (frontierSize n B b L j) (quota B b j) =
min (avail n j) (quota B b j)` at every level `j`, hence opens exactly `min n B` pages at `j = 0`. -/
theorem fullQuota_level_eq (n B b L : ℕ) (hb : 1 ≤ b) (hL : avail n L = 0) :
    ∀ j ≤ L, min (frontierSize n B b L j) (quota B b j) = min (avail n j) (quota B b j) := by
  intro j hj
  induction hdiff : L - j generalizing j with
  | zero =>
    have hjL : j = L := by omega
    subst hjL
    rw [frontierSize.eq_def, ite_eq_left le_rfl, hL]
  | succ k ih =>
    have hjlt : j < L := by omega
    have hnext := ih (j + 1) (by omega) (by omega)
    rw [frontierSize.eq_def, ite_eq_right (by omega), hnext]
    have hrec : keep (avail n j) + 2 * avail n (j + 1) = avail n j := by
      simp only [avail, keep, older]
      omega
    by_cases hB : B = 0
    · subst hB
      simp [quota]
    · have hq2 : quota B b j ≤ 2 * quota B b (j + 1) := by
        cases j with
        | zero =>
          simp only [quota, ↓reduceIte, Nat.succ_ne_zero, hB]
          omega
        | succ j' =>
          simp only [quota, Nat.succ_ne_zero, ↓reduceIte, hB]
          have hdiv : (B - 1) / 2 ^ (j' + 1) ≤ 2 * ((B - 1) / 2 ^ (j' + 1 + 1)) + 1 := by
            have h1 : (B - 1) / 2 ^ (j' + 1 + 1) = (B - 1) / 2 ^ (j' + 1) / 2 := by
              rw [Nat.div_div_eq_div_mul, pow_succ]
            omega
          omega
      omega

theorem fullQuota_opens (n B b L : ℕ) (hb : 1 ≤ b) (hL : avail n L = 0) :
    min (frontierSize n B b L 0) B = min n B := by
  simpa [avail, quota] using fullQuota_level_eq n B b L hb hL 0 (Nat.zero_le L)

/-- Amortized tree closure count (`CloseSpec`). -/
theorem closeBound (l t : ℕ) :
    (∑ i ∈ range t, closures l i) = built l t ∧ built l t ≤ 2 * (t / 16) :=
  amortized l t

/-- Linear KV-head tree storage accounting. -/
def byteCount (l n h bytes : ℕ) : ℕ := slots l n * h * bytes

theorem bytesBound (l n h bytes : ℕ) :
    byteCount l n h bytes ≤ 2 * n * h * bytes :=
  Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (slots_le l n))

/-- Exact lower bound on `nodes (depth m) (pages m)`: when `pages m ≥ 1`, every active dyadic
level contributes at least `1` retained root, giving `Nat.log 2 (pages m) ≤ nodes (depth m) (pages m)`. -/
private theorem log_le_nodes : ∀ d n : ℕ, n < 2 ^ d → Nat.log 2 n ≤ nodes d n := by
  intro d
  induction d with
  | zero =>
    intro n hn
    have : n = 0 := by simp only [pow_zero] at hn; omega
    subst this
    simp [nodes]
  | succ d ih =>
    intro n hn
    by_cases h2 : n < 2
    · have : Nat.log 2 n = 0 := Nat.log_of_lt h2
      omega
    · have hrec : older n < 2 ^ d := by
        unfold older
        rw [pow_succ] at hn
        omega
      have hih := ih (older n) hrec
      have hkeep : 2 ≤ keep n := by
        unfold keep older
        omega
      have hlog : Nat.log 2 n ≤ Nat.log 2 (older n) + 2 := by
        by_cases ho : older n = 0
        · have : n ≤ 3 := by unfold older at ho; omega
          have : Nat.log 2 n ≤ 1 := by
            rcases (by omega : n = 2 ∨ n = 3) with rfl | rfl <;> decide
          omega
        · have hlt' := Nat.lt_pow_succ_log_self (by decide : 1 < 2) (older n)
          have hp1 : 2 ≤ 2 ^ (Nat.log 2 (older n) + 1) := by
            have : 1 ≤ Nat.log 2 (older n) + 1 := by omega
            calc
              2 = 2 ^ 1 := by decide
              _ ≤ 2 ^ (Nat.log 2 (older n) + 1) := Nat.pow_le_pow_right (by decide) this
          have h2' : n < 2 ^ (Nat.log 2 (older n) + 3) := by
            have hpow3 : 2 ^ (Nat.log 2 (older n) + 3) = 4 * 2 ^ (Nat.log 2 (older n) + 1) := by
              rw [show Nat.log 2 (older n) + 3 = (Nat.log 2 (older n) + 1) + 2 by omega, pow_add]
              ring
            have hnb : n ≤ 2 * older n + 3 := by unfold older; omega
            omega
          have := Nat.log_lt_of_lt_pow (by omega : n ≠ 0) h2'
          omega
      rw [nodes]
      omega

private theorem rowUnits_upper (m B b : ℕ) :
    rowUnits m B b ≤ 276 + (6 + 3 * b) * (Nat.log 2 (m + 2) + 1) + 19 * B := by
  unfold rowUnits entries
  dsimp only
  have ha_le : pages m ≤ m := by unfold pages; omega
  have hr_le : nodes (depth m) (pages m) ≤ 3 * depth m := nodes_le (depth m) (pages m)
  have hd_le : depth m ≤ Nat.log 2 (m + 2) + 1 := by
    unfold depth
    have : m / 16 ≤ m + 2 := by omega
    have := Nat.log_mono_right (b := 2) this
    omega
  have hl_le : levels (pages m) ≤ Nat.log 2 (m + 2) :=
    Nat.log_mono_right (by omega)
  have hf_le : splitCap (pages m) B b ≤ b * Nat.log 2 (m + 2) + B :=
    (splitBound (pages m) B b).trans (Nat.add_le_add_right (Nat.mul_le_mul_left b hl_le) B)
  have hloc : m - 16 * pages m ≤ 275 := by
    unfold pages
    omega
  have ho_le : min (pages m) B ≤ B := Nat.min_le_right _ _
  have hr_le2 : nodes (depth m) (pages m) ≤ 3 * (Nat.log 2 (m + 2) + 1) :=
    hr_le.trans (Nat.mul_le_mul_left 3 hd_le)
  have h1 :
      nodes (depth m) (pages m) + splitCap (pages m) B b - min (pages m) B ≤
        nodes (depth m) (pages m) + splitCap (pages m) B b := Nat.sub_le _ _
  have hmul_b : b * Nat.log 2 (m + 2) ≤ b * (Nat.log 2 (m + 2) + 1) :=
    Nat.mul_le_mul_left b (Nat.le_succ _)
  have hexp : (6 + 3 * b) * (Nat.log 2 (m + 2) + 1) =
      6 * (Nat.log 2 (m + 2) + 1) + 3 * (b * (Nat.log 2 (m + 2) + 1)) := by ring
  omega

private theorem rowUnits_lower (m B b : ℕ) (hB : B ≤ pages m) :
    Nat.log 2 (pages m) + 15 * B ≤ rowUnits m B b := by
  unfold rowUnits entries
  dsimp only
  have hmin : min (pages m) B = B := Nat.min_eq_right hB
  rw [hmin]
  have hr : Nat.log 2 (pages m) ≤ nodes (depth m) (pages m) :=
    log_le_nodes (depth m) (pages m) (pages_lt_pow_depth m)
  omega

private theorem half_le_log_two : (1 : ℝ) / 2 ≤ Real.log 2 := by
  have h1 : (1 : ℝ) / 2 ≤ Real.exp (-(1 / 2 : ℝ)) := by
    linarith [Real.add_one_le_exp (-(1 / 2 : ℝ))]
  have h2 : Real.exp (1 / 2 : ℝ) ≤ 2 := by
    have hinv := inv_anti₀ (by norm_num : (0 : ℝ) < 1 / 2) h1
    rw [← Real.exp_neg, neg_neg] at hinv
    norm_num at hinv
    exact hinv
  have := Real.log_le_log (Real.exp_pos (1 / 2 : ℝ)) h2
  rwa [Real.log_exp] at this

private theorem log_two_le_one : Real.log 2 ≤ 1 := by
  have h2 : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
  have := Real.log_le_log (by norm_num : (0 : ℝ) < 2) h2
  rwa [Real.log_exp] at this

private theorem exp_one_le_four : Real.exp 1 ≤ 4 := by
  have h1 : (1 : ℝ) / 2 ≤ Real.exp (-(1 / 2 : ℝ)) := by
    linarith [Real.add_one_le_exp (-(1 / 2 : ℝ))]
  have h2 : Real.exp (1 / 2 : ℝ) ≤ 2 := by
    have hinv := inv_anti₀ (by norm_num : (0 : ℝ) < 1 / 2) h1
    rw [← Real.exp_neg, neg_neg] at hinv
    norm_num at hinv
    exact hinv
  have hsq : Real.exp 1 = Real.exp (1 / 2 : ℝ) * Real.exp (1 / 2 : ℝ) := by
    rw [← Real.exp_add]
    norm_num
  rw [hsq]
  nlinarith [Real.exp_pos (1 / 2 : ℝ)]

/-- Exact two-sided per-query and prefill complexity (`CostSpec`):
for any `b ≥ 1` and extra-page schedule `B(t)` with `∀ᶠ t, B t ≤ pages (t / 2)`,
`rowUnits t (B t) b = Θ(log t + B t)` and `totalUnits t (B t) b k = Θ(t * (log t + B t))`. -/
theorem rowAndTotal (B : ℕ → ℕ) (b k : ℕ) (_hb : 1 ≤ b)
    (hB : ∀ᶠ t in atTop, B t ≤ pages (t / 2)) :
    IsTheta atTop (fun t : ℕ => (rowUnits t (B t) b : ℝ))
      (fun t : ℕ => Real.log t + B t) ∧
    IsTheta atTop (fun t : ℕ => (totalUnits t (B t) b k : ℝ))
      (fun t : ℕ => t * (Real.log t + B t)) := by
  have hlog_nat_le : ∀ t : ℕ, 16 ≤ t → (Nat.log 2 (t + 2) : ℝ) ≤ 4 * Real.log (t : ℝ) := by
    intro t ht
    have hpow : (2 : ℝ) ^ (Nat.log 2 (t + 2)) ≤ (t + 2 : ℕ) := by
      exact_mod_cast Nat.pow_log_le_self 2 (by omega : t + 2 ≠ 0)
    have h2pos : (0 : ℝ) < (2 : ℝ) ^ (Nat.log 2 (t + 2)) := by positivity
    have hle := Real.log_le_log h2pos hpow
    rw [Real.log_pow] at hle
    have ht2 : ((t + 2 : ℕ) : ℝ) ≤ (t : ℝ) ^ 2 := by
      have : (t : ℝ) ≥ 16 := by exact_mod_cast ht
      push_cast
      nlinarith
    have hlog_t2 : Real.log ((t + 2 : ℕ) : ℝ) ≤ 2 * Real.log (t : ℝ) := by
      have := Real.log_le_log (by positivity) ht2
      rwa [Real.log_pow] at this
    have hmul : (Nat.log 2 (t + 2) : ℝ) * (1 / 2) ≤ 2 * Real.log (t : ℝ) := by
      calc
        (Nat.log 2 (t + 2) : ℝ) * (1 / 2) ≤ (Nat.log 2 (t + 2) : ℝ) * Real.log 2 :=
          mul_le_mul_of_nonneg_left half_le_log_two (Nat.cast_nonneg _)
        _ ≤ Real.log ((t + 2 : ℕ) : ℝ) := hle
        _ ≤ 2 * Real.log (t : ℝ) := hlog_t2
    linarith
  have hreal_log_le : ∀ t : ℕ, 2048 ≤ t → Real.log (t : ℝ) ≤ 4 * (Nat.log 2 (pages (t / 2)) : ℝ) := by
    intro t ht
    have hp_ge : t / 64 ≤ pages (t / 2) := by
      unfold pages
      omega
    have hlt_pow : pages (t / 2) < 2 ^ (Nat.log 2 (pages (t / 2)) + 1) :=
      Nat.lt_pow_succ_log_self (by decide) _
    have ht_le : (t : ℝ) ≤ 128 * (2 : ℝ) ^ (Nat.log 2 (pages (t / 2)) + 1) := by
      have : t ≤ 128 * pages (t / 2) := by omega
      have h1 : (t : ℝ) ≤ 128 * (pages (t / 2) : ℝ) := by exact_mod_cast this
      have h2 : (pages (t / 2) : ℝ) ≤ (2 : ℝ) ^ (Nat.log 2 (pages (t / 2)) + 1) := by
        exact_mod_cast hlt_pow.le
      nlinarith
    have hp16 : 16 ≤ pages (t / 2) := by omega
    have hlog_ge4 : 4 ≤ Nat.log 2 (pages (t / 2)) :=
      (Nat.log_pow (by decide : 1 < 2) 4).symm.le.trans (Nat.log_mono_right hp16)
    have h128 : (128 : ℝ) = (2 : ℝ) ^ 7 := by norm_num
    have ht_pow : (t : ℝ) ≤ (2 : ℝ) ^ (Nat.log 2 (pages (t / 2)) + 8) := by
      rw [h128, ← pow_add] at ht_le
      have hexp : 7 + (Nat.log 2 (pages (t / 2)) + 1) = Nat.log 2 (pages (t / 2)) + 8 := by omega
      rwa [hexp] at ht_le
    have hlog_le := Real.log_le_log (by positivity : (0 : ℝ) < t) ht_pow
    rw [Real.log_pow] at hlog_le
    have hcast : (Nat.log 2 (pages (t / 2)) + 8 : ℝ) ≤ 3 * (Nat.log 2 (pages (t / 2)) : ℝ) := by
      have : (4 : ℝ) ≤ (Nat.log 2 (pages (t / 2)) : ℝ) := by exact_mod_cast hlog_ge4
      linarith
    have h1 : ((Nat.log 2 (pages (t / 2)) + 8 : ℕ) : ℝ) * Real.log 2 ≤
        3 * (Nat.log 2 (pages (t / 2)) : ℝ) := by
      push_cast
      nlinarith [log_two_le_one, Real.log_pos (by norm_num : (1 : ℝ) < 2)]
    linarith
  have hrow_O : (fun t : ℕ => (rowUnits t (B t) b : ℝ)) =O[atTop] fun t : ℕ => Real.log t + B t := by
    refine isBigO_iff.mpr ⟨(276 + (6 + 3 * b) * 5 + 19 : ℝ), ?_⟩
    filter_upwards [eventually_ge_atTop 16] with t ht
    have hlog_ge1 : (1 : ℝ) ≤ Real.log (t : ℝ) := by
      have h2 : Real.exp 1 ≤ 16 := by linarith [exp_one_le_four]
      have ht16 : (16 : ℝ) ≤ t := by exact_mod_cast ht
      rw [← Real.log_exp 1]
      exact Real.log_le_log (Real.exp_pos 1) (h2.trans ht16)
    have hup : (rowUnits t (B t) b : ℝ) ≤
        276 + (6 + 3 * b) * ((Nat.log 2 (t + 2) : ℝ) + 1) + 19 * (B t : ℝ) := by
      exact_mod_cast rowUnits_upper t (B t) b
    have hln := hlog_nat_le t ht
    rw [Real.norm_of_nonneg (by positivity), Real.norm_of_nonneg (by linarith [Nat.cast_nonneg (α := ℝ) (B t)])]
    have hb_nn : (0 : ℝ) ≤ B t := Nat.cast_nonneg _
    have h3b_nn : (0 : ℝ) ≤ (6 + 3 * b : ℝ) := by positivity
    nlinarith
  have hrow_Om : (fun t : ℕ => Real.log t + B t) =O[atTop] fun t : ℕ => (rowUnits t (B t) b : ℝ) := by
    refine isBigO_iff.mpr ⟨4, ?_⟩
    filter_upwards [hB, eventually_ge_atTop 2048] with t hBt ht
    have hle_p : pages (t / 2) ≤ pages t := by
      unfold pages
      exact Nat.div_le_div_right (by omega)
    have hlow := rowUnits_lower t (B t) b (hBt.trans hle_p)
    have hlog_mono : Nat.log 2 (pages (t / 2)) ≤ Nat.log 2 (pages t) := Nat.log_mono_right hle_p
    have hrl := hreal_log_le t ht
    have hlow_r : (Nat.log 2 (pages (t / 2)) : ℝ) + 15 * (B t : ℝ) ≤ (rowUnits t (B t) b : ℝ) := by
      have : Nat.log 2 (pages (t / 2)) + 15 * B t ≤ rowUnits t (B t) b := by omega
      exact_mod_cast this
    have hlog_nn : 0 ≤ Real.log (t : ℝ) := Real.log_nonneg (by exact_mod_cast (by omega : 1 ≤ t))
    rw [Real.norm_of_nonneg (by positivity), Real.norm_of_nonneg (by positivity)]
    linarith
  have htot_O : (fun t : ℕ => (totalUnits t (B t) b k : ℝ)) =O[atTop] fun t : ℕ => t * (Real.log t + B t) := by
    refine isBigO_iff.mpr ⟨(276 + (6 + 3 * b) * 5 + 19 + 2 * k : ℝ), ?_⟩
    filter_upwards [eventually_ge_atTop 16] with t ht
    have hlog_ge1 : (1 : ℝ) ≤ Real.log (t : ℝ) := by
      have h2 : Real.exp 1 ≤ 16 := by linarith [exp_one_le_four]
      have ht16 : (16 : ℝ) ≤ t := by exact_mod_cast ht
      rw [← Real.log_exp 1]
      exact Real.log_le_log (Real.exp_pos 1) (h2.trans ht16)
    have hsum_le : ∑ i ∈ range t, rowUnits (i + 1) (B t) b ≤
        t * (276 + (6 + 3 * b) * (Nat.log 2 (t + 2) + 1) + 19 * B t) := by
      calc
        ∑ i ∈ range t, rowUnits (i + 1) (B t) b
            ≤ ∑ _i ∈ range t, (276 + (6 + 3 * b) * (Nat.log 2 (t + 2) + 1) + 19 * B t) := by
              apply sum_le_sum
              intro i hi
              have hi_lt : i < t := mem_range.mp hi
              have h1 := rowUnits_upper (i + 1) (B t) b
              have h2 : Nat.log 2 (i + 1 + 2) ≤ Nat.log 2 (t + 2) := Nat.log_mono_right (by omega)
              have h3 : (6 + 3 * b) * (Nat.log 2 (i + 1 + 2) + 1) ≤
                  (6 + 3 * b) * (Nat.log 2 (t + 2) + 1) :=
                Nat.mul_le_mul_left _ (by omega)
              omega
        _ = t * (276 + (6 + 3 * b) * (Nat.log 2 (t + 2) + 1) + 19 * B t) := by
              rw [sum_const, card_range, smul_eq_mul]
    have hslot_le : slots (depth t) (pages t) ≤ 2 * t := by
      have hs := slots_le (depth t) (pages t)
      have hp : pages t ≤ t := by unfold pages; omega
      omega
    have htot_nat : totalUnits t (B t) b k ≤
        t * (276 + (6 + 3 * b) * (Nat.log 2 (t + 2) + 1) + 19 * B t + 2 * k) := by
      unfold totalUnits
      have hk : k * slots (depth t) (pages t) ≤ t * (2 * k) := by nlinarith
      nlinarith
    have htot_r : (totalUnits t (B t) b k : ℝ) ≤
        (t : ℝ) * (276 + (6 + 3 * b) * ((Nat.log 2 (t + 2) : ℝ) + 1) + 19 * (B t : ℝ) + 2 * k) := by
      exact_mod_cast htot_nat
    have hln := hlog_nat_le t ht
    have ht_nn : (0 : ℝ) ≤ t := Nat.cast_nonneg _
    have hb_nn : (0 : ℝ) ≤ B t := Nat.cast_nonneg _
    have hk_nn : (0 : ℝ) ≤ k := Nat.cast_nonneg _
    rw [Real.norm_of_nonneg (by positivity), Real.norm_of_nonneg (by positivity)]
    have hinner :
        276 + (6 + 3 * b : ℝ) * ((Nat.log 2 (t + 2) : ℝ) + 1) + 19 * (B t : ℝ) + 2 * (k : ℝ) ≤
          (276 + (6 + 3 * b : ℝ) * 5 + 19 + 2 * (k : ℝ)) * (Real.log (t : ℝ) + (B t : ℝ)) := by
      have h3b_nn : (0 : ℝ) ≤ (6 + 3 * b : ℝ) := by positivity
      nlinarith
    exact htot_r.trans (by
      have := mul_le_mul_of_nonneg_left hinner ht_nn
      simpa [mul_assoc, mul_left_comm, mul_comm] using this)
  have htot_Om : (fun t : ℕ => t * (Real.log t + B t)) =O[atTop] fun t : ℕ => (totalUnits t (B t) b k : ℝ) := by
    refine isBigO_iff.mpr ⟨16, ?_⟩
    filter_upwards [hB, eventually_ge_atTop 2048] with t hBt ht
    let S : Finset ℕ := Ico (t / 2) t
    have hSsub : S ⊆ range t := by
      intro i hi
      exact mem_range.mpr (mem_Ico.mp hi).2
    have hScard : t / 3 ≤ S.card := by
      simp only [S, Nat.card_Ico]
      omega
    have hsum_ge :
        S.card * (Nat.log 2 (pages (t / 2)) + 15 * B t) ≤
          ∑ i ∈ range t, rowUnits (i + 1) (B t) b := by
      calc
        S.card * (Nat.log 2 (pages (t / 2)) + 15 * B t)
            = ∑ _i ∈ S, (Nat.log 2 (pages (t / 2)) + 15 * B t) := by
              rw [sum_const, smul_eq_mul]
        _ ≤ ∑ i ∈ S, rowUnits (i + 1) (B t) b := by
              apply sum_le_sum
              intro i hi
              have hi_ge : t / 2 ≤ i := (mem_Ico.mp hi).1
              have hp_mono : pages (t / 2) ≤ pages (i + 1) := by
                unfold pages
                exact Nat.div_le_div_right (by omega)
              have hlow := rowUnits_lower (i + 1) (B t) b (hBt.trans hp_mono)
              have hlog_m : Nat.log 2 (pages (t / 2)) ≤ Nat.log 2 (pages (i + 1)) :=
                Nat.log_mono_right hp_mono
              omega
        _ ≤ ∑ i ∈ range t, rowUnits (i + 1) (B t) b :=
              sum_le_sum_of_subset_of_nonneg hSsub (fun _ _ _ => Nat.zero_le _)
    have htot_ge :
        (t / 3) * (Nat.log 2 (pages (t / 2)) + 15 * B t) ≤ totalUnits t (B t) b k := by
      unfold totalUnits
      have h1 := Nat.mul_le_mul_right (Nat.log 2 (pages (t / 2)) + 15 * B t) hScard
      omega
    have ht3 : (t : ℝ) / 4 ≤ ((t / 3 : ℕ) : ℝ) := by
      have : t ≤ 4 * (t / 3) := by omega
      have h1 : (t : ℝ) ≤ 4 * ((t / 3 : ℕ) : ℝ) := by exact_mod_cast this
      linarith
    have hrl := hreal_log_le t ht
    have htot_ge_r :
        ((t / 3 : ℕ) : ℝ) * ((Nat.log 2 (pages (t / 2)) : ℝ) + 15 * (B t : ℝ)) ≤
          (totalUnits t (B t) b k : ℝ) := by
      exact_mod_cast htot_ge
    have hlog_nn : 0 ≤ Real.log (t : ℝ) := Real.log_nonneg (by exact_mod_cast (by omega : 1 ≤ t))
    rw [Real.norm_of_nonneg (by positivity), Real.norm_of_nonneg (by positivity)]
    have h1 : (t : ℝ) * (Real.log (t : ℝ) + (B t : ℝ)) ≤
        16 * (((t / 3 : ℕ) : ℝ) * ((Nat.log 2 (pages (t / 2)) : ℝ) + 15 * (B t : ℝ))) := by
      have hmid : Real.log (t : ℝ) + (B t : ℝ) ≤
          4 * ((Nat.log 2 (pages (t / 2)) : ℝ) + 15 * (B t : ℝ)) := by linarith
      have ht_nn : (0 : ℝ) ≤ t := Nat.cast_nonneg _
      have h3_nn : (0 : ℝ) ≤ (Nat.log 2 (pages (t / 2)) : ℝ) + 15 * (B t : ℝ) := by positivity
      nlinarith
    linarith
  exact ⟨⟨hrow_O, hrow_Om⟩, ⟨htot_O, htot_Om⟩⟩

/-- Strict subquadratic separation and eventual crossover vs dense attention (`CrossoverSpec`):
whenever `b ≥ 1` and `B(t) = o(t)`, `totalUnits t (B t) b k = o(t²)` AND eventually
`totalUnits t (B t) b k < dense t`. -/
theorem eventuallyFaster (B : ℕ → ℕ) (b k : ℕ) (hb : 1 ≤ b)
    (hBo : (fun t => (B t : ℝ)) =o[atTop] (fun t => (t : ℝ))) :
    ((fun t => (totalUnits t (B t) b k : ℝ)) =o[atTop] (fun t => (t : ℝ) * t)) ∧
    (∀ᶠ t in atTop, totalUnits t (B t) b k < dense t) := by
  have hB_half : ∀ᶠ t in atTop, B t ≤ pages (t / 2) := by
    have hsmall := hBo.bound (show (0 : ℝ) < 1 / 128 by norm_num)
    filter_upwards [hsmall, eventually_ge_atTop 2048] with t hbt ht
    rw [Real.norm_of_nonneg (Nat.cast_nonneg _), Real.norm_of_nonneg (Nat.cast_nonneg _)] at hbt
    have hle : (B t : ℝ) ≤ (t / 128 : ℕ) + 1 := by
      have : ((t / 128 : ℕ) : ℝ) + 1 ≥ (t : ℝ) / 128 := by
        have : t < 128 * (t / 128 + 1) := by omega
        have h1 : (t : ℝ) < 128 * (((t / 128 : ℕ) : ℝ) + 1) := by exact_mod_cast this
        linarith
      linarith
    have hBt_nat : B t ≤ t / 128 + 1 := by
      have : (B t : ℝ) ≤ ((t / 128 + 1 : ℕ) : ℝ) := by simpa using hle
      exact_mod_cast this
    unfold pages
    omega
  have htheta := (rowAndTotal B b k hb hB_half).2
  have hlog_o : (fun t : ℕ => Real.log (t : ℝ)) =o[atTop] fun t : ℕ => (t : ℝ) :=
    Real.isLittleO_log_id_atTop.comp_tendsto tendsto_natCast_atTop_atTop
  have hsum_o : (fun t : ℕ => Real.log (t : ℝ) + (B t : ℝ)) =o[atTop] fun t : ℕ => (t : ℝ) :=
    hlog_o.add hBo
  have hmul_o : (fun t : ℕ => (t : ℝ) * (Real.log (t : ℝ) + (B t : ℝ))) =o[atTop]
      fun t : ℕ => (t : ℝ) * t :=
    (isBigO_refl (fun t : ℕ => (t : ℝ)) atTop).mul_isLittleO hsum_o
  have hsub : (fun t : ℕ => (totalUnits t (B t) b k : ℝ)) =o[atTop] fun t : ℕ => (t : ℝ) * t :=
    htheta.1.trans_isLittleO hmul_o
  refine ⟨hsub, ?_⟩
  have hsmall := hsub.bound (show (0 : ℝ) < 1 / 4 by norm_num)
  filter_upwards [hsmall, eventually_ge_atTop 4] with t hlt ht
  rw [Real.norm_of_nonneg (Nat.cast_nonneg _), Real.norm_of_nonneg (by positivity)] at hlt
  have hdense : (t : ℝ) * t / 2 ≤ (dense t : ℝ) := by
    have hd : t * t ≤ 2 * dense t := by
      rw [dense_eq]
      exact Nat.mul_le_mul_left t (by omega)
    have h1 : (t : ℝ) * t ≤ 2 * (dense t : ℝ) := by exact_mod_cast hd
    linarith
  have htpos : (0 : ℝ) < (t : ℝ) * t := by positivity
  have hlt_r : (totalUnits t (B t) b k : ℝ) < (dense t : ℝ) := by linarith
  exact_mod_cast hlt_r

end
end Chord.V80.AdaptiveRetrieval
