/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Chord.ArchitectureV64
import Mathlib.Data.Fin.Tuple.Sort

/-!
# P0 Formalization: Universal Suffix-Backoff Planner & Faithful `v6.4` vs `v6.5` Forward Separation

Formalizes the P0 retrieval, bounded packed-key planner, implementation-faithful pointer/erasure,
and shared-forward prediction separation models for `Chord v6.4` vs unified `Chord v6.5`:

### Section 1 — Universal Abstract Suffix-Backoff Equivalence
- `insertTop2_correct`: exact global top-2 distinct-slot maximality characterization (`IsTop2`).
- `suffixBackoffMerge_eq_spec`: **universal** Rank-1 and Rank-2 equality
  `∀ ids t, suffixBackoffMerge ids t = suffixBackoffSpec ids t` across all sequences, lengths,
  collisions, and prefix boundaries.
- `suffixBackoffSpec_causal`, `v65_general_fuzzy_dominance`, `v65_preserves_mqar_unigram`.

### Section 2 — Bounded Packed-Key GPU Planner Bridge Given Signed-Key `argsort` Semantics
- Prefix-masked `m`-gram code `maskedNgramCode` (`m ∈ {1, 2, 3}`, reserving `0` for invalid
  prefixes; supports zero-indexed `V ≤ 16,383` via `ids k + 1 < 2^14`):
  `ngramCode_eq_iff_suffixMatchLen_ge`.
- Bitwise `BitVec 64` key packing `(code <<< 20) ||| pos`: `packedSuffixKey_bitvec_exact`
  (exact arithmetic equality, nonnegative signed `int64` fit `0 ≤ key < 2^63`, signed and unsigned
  lexicographic order preservation).
- Non-vacuity of the sorting contract (`exists_sortedKeyOrder` via `Tuple.sort`), sorted-block
  derivation (`sortedSuffixBlock_complete` discharging `hmono`, `hmem`, `hsurj`), masked per-order
  GPU offset-3 extraction (`orderTop2_eq_offset3`), and bounded planner certification
  (`gpuSuffixPlan_eq_spec` given signed-key `argsort` semantics for `N < 2^20`, `V ≤ 16,383`).

### Section 3 — Implementation-Faithful `Chord v6.4` Pointer & Clipped Erasure Model
- Clipped log-prefix retention `clippedEraseWeight` (`models_chord_v62.py:312-316`):
  routed finite-sigmoid counterexample (`v64_clipped_erasure_counterexample`, `s = 1, t = 2`)
  proving unclipped `< ε` fails at `ε = 10^-8`, plus corrected bound
  `≤ max (max ε 10^-6) (exp (-30))`.
- Exact 0/1/2-slot `v6.4` mixer pointer with `s < 2` / `t = 0` missing-context mask, clipped
  retention, and outer gate `g(X_t)` (`v64_pointer_weights_cases`,
  `v64_readGate_candidate_substitution_invariant`, `v64_readGate_candidate_blind`,
  `v64_selector_shift_invariant`), plus exact terminal `v64CopyBoost` expansion (no outer gate;
  effective embeddings/retention supplied or constrained via `ImplementationDerived`).
- Concrete and universal unigram eviction (`v64_fuzzy_episode_unigram_miss`,
  `v64_unigram_evicts_after_two_collisions`, `v64_eviction_zero_target_bonus`).

### Section 4 — Faithful `Chord v6.5` Masked Null Softmax & Shared-Forward Prediction Separation
- Exact 0/1/2-slot `maskedNullSoftmax` (`c = 0: (1,0,0)`, `c = 1: (1 - σ(a₁), σ(a₁), 0)`,
  `c = 2: softmax(0, a₁, a₂)`) with `3 × 2` learned bias table `B : Fin 3 → Fin 2 → ℝ` and
  `v65MixerPointer` (`v65_maskedNull_cases`, `v65_copy_mass_strictly_increases`, exact iff
  `v65_singleton_accepts_rejects`, `v65_nullSoftmax3_rejects_bad`,
  `v65_nullSoftmax3_accepts_confident`, `v65_clipped_erasure_bound`).
- Implementation-derived shared forward models (`ImplementationDerived`, `forward64`, `forward65`)
  proving:
  1. Finite-sigmoid (`keep = σ(log 9) = 0.9`) eviction-driven argmax separation on
     `fuzzyCollisionEpisode` (`t = 14`, comparing actual routed slots `(11, 7)` vs `(3, 11)`):
     `v64_v65_eviction_forward_separation`.
  2. Controlled same-candidate scoring separation on `A B C 10 D B C 11 A B C` (`t = 10`,
     both routing `{3, 7}`, with exact threshold `a_3 - a_7 > log(E_7 / E_3)` and separate
     finite-sigmoid witness): `v64_v65_same_candidates_separation`, `v64_v65_same_candidates_witness`.
  3. General non-zero base-logit margin separation (`v65_positive_base_margin_separation`).
- Honest `ImplementationDerived` defeat counterexamples (`v65_defeated_counterexamples`):
  conflicting newer trigram (both Rank-1 AND wrong prediction), non-constant-state aggressive
  erasure, and strict adverse base-logit margin `> γ`.
- Exact pointer parameter delta (`2d + 5L + 6`: `+272` MAD / `+548` prose).
-/

noncomputable section

namespace Chord

/-! ### Section 1: Universal Abstract Suffix-Backoff Index & Merge Equivalence -/

section V65UniversalSuffixIndex

/-- Exact suffix match length `m ∈ {0, 1, 2, 3}` between causal position `j` and query
position `t` (checking `z_j = z_t`, then `z_{j-1} = z_{t-1}`, then `z_{j-2} = z_{t-2}` when
in bounds). -/
def suffixMatchLen (ids : ℕ → ℕ) (t j : ℕ) : ℕ :=
  if ids j = ids t then
    if 1 ≤ j ∧ 1 ≤ t ∧ ids (j - 1) = ids (t - 1) then
      if 2 ≤ j ∧ 2 ≤ t ∧ ids (j - 2) = ids (t - 2) then 3 else 2
    else 1
  else 0

theorem suffixMatchLen_le_three (ids : ℕ → ℕ) (t j : ℕ) :
    suffixMatchLen ids t j ≤ 3 := by
  unfold suffixMatchLen
  split_ifs <;> omega

theorem suffixMatchLen_pos_iff (ids : ℕ → ℕ) (t j : ℕ) :
    0 < suffixMatchLen ids t j ↔ ids j = ids t := by
  unfold suffixMatchLen
  split_ifs <;> simp_all

/-- Strict causality of `suffixMatchLen`: depends ONLY on indices `≤ max t j`. -/
theorem suffixMatchLen_causal (ids₁ ids₂ : ℕ → ℕ) (t j : ℕ) (hjt : j ≤ t)
    (hagree : ∀ k ≤ t, ids₁ k = ids₂ k) :
    suffixMatchLen ids₁ t j = suffixMatchLen ids₂ t j := by
  unfold suffixMatchLen
  have h0j : ids₁ j = ids₂ j := hagree j hjt
  have h0t : ids₁ t = ids₂ t := hagree t le_rfl
  have h1j : ids₁ (j - 1) = ids₂ (j - 1) := hagree (j - 1) (by omega)
  have h1t : ids₁ (t - 1) = ids₂ (t - 1) := hagree (t - 1) (by omega)
  have h2j : ids₁ (j - 2) = ids₂ (j - 2) := hagree (j - 2) (by omega)
  have h2t : ids₁ (t - 2) = ids₂ (t - 2) := hagree (t - 2) (by omega)
  rw [h0j, h0t, h1j, h1t, h2j, h2t]

/-- A routed candidate slot `(slot = j + 1, matchLen = m ∈ {1, 2, 3})`. -/
structure SuffixCandidate where
  /-- Successor position `j + 1` to copy from. -/
  slot : ℕ
  /-- Matched suffix order `m ∈ {1, 2, 3}`. -/
  matchLen : ℕ
  deriving DecidableEq, Repr

/-- Lexicographic ranking predicate: candidate `a` beats `b` iff `a` has strictly longer
matched suffix, or equal suffix length and strictly more recent position. -/
def candBetter (a b : SuffixCandidate) : Bool :=
  (b.matchLen < a.matchLen) || (a.matchLen == b.matchLen && b.slot < a.slot)

theorem candBetter_iff (a b : SuffixCandidate) :
    candBetter a b = true ↔
      b.matchLen < a.matchLen ∨ (a.matchLen = b.matchLen ∧ b.slot < a.slot) := by
  unfold candBetter
  simp [Bool.or_eq_true, Bool.and_eq_true]

theorem candBetter_false_iff (a b : SuffixCandidate) :
    candBetter a b = false ↔
      a.matchLen < b.matchLen ∨ (a.matchLen = b.matchLen ∧ a.slot ≤ b.slot) := by
  cases h : candBetter a b with
  | false =>
    have hnot : ¬(b.matchLen < a.matchLen ∨ (a.matchLen = b.matchLen ∧ b.slot < a.slot)) := by
      intro hc; rw [← candBetter_iff] at hc; rw [h] at hc; cases hc
    simp only [true_iff]
    omega
  | true =>
    rw [candBetter_iff] at h
    simp only [Bool.true_eq_false, false_iff]
    omega

theorem candBetter_asymm {a b : SuffixCandidate} (h : candBetter a b = true) :
    candBetter b a = false := by
  rw [candBetter_iff] at h
  rw [candBetter_false_iff]
  omega

theorem candBetter_trans {a b c : SuffixCandidate}
    (hab : candBetter a b = false) (hbc : candBetter b c = false) :
    candBetter a c = false := by
  rw [candBetter_false_iff] at hab hbc ⊢
  omega

theorem candBetter_eq_of_both_false {a b : SuffixCandidate}
    (hab : candBetter a b = false) (hba : candBetter b a = false) :
    a = b := by
  rw [candBetter_false_iff] at hab hba
  cases a; cases b
  simp only at hab hba
  congr <;> omega

/-- Insert a candidate into a deduplicated top-2 pair `(best₁, best₂)` ordered by
`(matchLen, slot)`, keeping the longest `matchLen` if the same `slot` appears twice. -/
def insertTop2 (c : SuffixCandidate) :
    Option SuffixCandidate × Option SuffixCandidate →
      Option SuffixCandidate × Option SuffixCandidate
  | (none, _) => (some c, none)
  | (some a, none) =>
    if c.slot = a.slot then
      (some (if a.matchLen < c.matchLen then c else a), none)
    else if candBetter c a then
      (some c, some a)
    else
      (some a, some c)
  | (some a, some b) =>
    if c.slot = a.slot then
      (some (if a.matchLen < c.matchLen then c else a), some b)
    else if c.slot = b.slot then
      let b' := if b.matchLen < c.matchLen then c else b
      if candBetter b' a then (some b', some a) else (some a, some b')
    else if candBetter c a then
      (some c, some a)
    else if candBetter c b then
      (some a, some c)
    else
      (some a, some b)

/-- Global specification of the two maximal distinct-slot candidates in a candidate list `cs`
(after retaining each slot's maximum `matchLen`). -/
def IsTop2 (cs : List SuffixCandidate) :
    Option SuffixCandidate × Option SuffixCandidate → Prop
  | (none, none) => cs = []
  | (none, some _) => False
  | (some a, none) =>
    a ∈ cs ∧ ∀ c ∈ cs, c.slot = a.slot ∧ c.matchLen ≤ a.matchLen
  | (some a, some b) =>
    a ∈ cs ∧ b ∈ cs ∧ a.slot ≠ b.slot ∧ candBetter b a = false ∧
      (∀ c ∈ cs, candBetter c a = false) ∧
      (∀ c ∈ cs, c.slot ≠ a.slot → candBetter c b = false)

/-- Uniqueness of the global top-2 pair for any candidate list `cs`. -/
theorem IsTop2.unique {cs : List SuffixCandidate}
    {r₁ r₂ : Option SuffixCandidate × Option SuffixCandidate}
    (h₁ : IsTop2 cs r₁) (h₂ : IsTop2 cs r₂) : r₁ = r₂ := by
  rcases r₁ with ⟨a₁, b₁⟩
  rcases r₂ with ⟨a₂, b₂⟩
  cases a₁ with
  | none =>
    cases b₁ with
    | some _ => exact False.elim h₁
    | none =>
      have hnil : cs = [] := h₁
      subst hnil
      cases a₂ with
      | none =>
        cases b₂ with
        | none => rfl
        | some _ => exact False.elim h₂
      | some a₂ =>
        cases b₂ with
        | none => cases h₂.1
        | some _ => cases h₂.1
  | some a₁ =>
    cases b₁ with
    | none =>
      rcases h₁ with ⟨ha₁, hall₁⟩
      cases a₂ with
      | none =>
        cases b₂ with
        | none => rw [h₂] at ha₁; cases ha₁
        | some _ => exact False.elim h₂
      | some a₂ =>
        cases b₂ with
        | none =>
          rcases h₂ with ⟨ha₂, hall₂⟩
          have h12 := hall₁ a₂ ha₂
          have h21 := hall₂ a₁ ha₁
          have heq : a₁ = a₂ := by
            cases a₁; cases a₂; simp only at h12 h21; congr <;> omega
          rw [heq]
        | some b₂ =>
          rcases h₂ with ⟨ha₂, hb₂, hne, _⟩
          have h1 := (hall₁ a₂ ha₂).1
          have h2 := (hall₁ b₂ hb₂).1
          exact absurd (h1.trans h2.symm) hne
    | some b₁ =>
      rcases h₁ with ⟨ha₁, hb₁, hne₁, _, hmax₁, hsec₁⟩
      cases a₂ with
      | none =>
        cases b₂ with
        | none => rw [h₂] at ha₁; cases ha₁
        | some _ => exact False.elim h₂
      | some a₂ =>
        cases b₂ with
        | none =>
          rcases h₂ with ⟨_, hall₂⟩
          have h1 := (hall₂ a₁ ha₁).1
          have h2 := (hall₂ b₁ hb₁).1
          exact absurd (h1.trans h2.symm) hne₁
        | some b₂ =>
          rcases h₂ with ⟨ha₂, hb₂, hne₂, _, hmax₂, hsec₂⟩
          have ha_eq : a₁ = a₂ :=
            candBetter_eq_of_both_false (hmax₂ a₁ ha₁) (hmax₁ a₂ ha₂)
          subst ha_eq
          have hb_eq : b₁ = b₂ :=
            candBetter_eq_of_both_false
              (hsec₂ b₁ hb₁ (Ne.symm hne₁))
              (hsec₁ b₂ hb₂ (Ne.symm hne₂))
          rw [hb_eq]

/-- Inductive invariant: `insertTop2` preserves exact global `IsTop2` maximality. -/
theorem insertTop2_preserves_isTop2 {cs : List SuffixCandidate} {c : SuffixCandidate}
    {acc : Option SuffixCandidate × Option SuffixCandidate} (h : IsTop2 cs acc) :
    IsTop2 (c :: cs) (insertTop2 c acc) := by
  rcases acc with ⟨oa, ob⟩
  cases oa with
  | none =>
    cases ob with
    | some _ => exact False.elim h
    | none =>
      have hnil : cs = [] := h
      subst hnil
      simp only [insertTop2, IsTop2, List.mem_singleton, forall_eq]
      exact ⟨trivial, trivial, le_rfl⟩
  | some a =>
    cases ob with
    | none =>
      rcases h with ⟨ha, hall⟩
      simp only [insertTop2]
      by_cases hca : c.slot = a.slot
      · simp only [hca, ↓reduceIte]
        by_cases hml : a.matchLen < c.matchLen
        · simp only [hml, ↓reduceIte, IsTop2]
          refine ⟨List.mem_cons_self .., fun x hx => ?_⟩
          rcases List.mem_cons.mp hx with rfl | hxs
          · exact ⟨rfl, le_rfl⟩
          · have hx' := hall x hxs
            exact ⟨hx'.1.trans hca.symm, by omega⟩
        · simp only [hml, ↓reduceIte, IsTop2]
          refine ⟨List.mem_cons_of_mem c ha, fun x hx => ?_⟩
          rcases List.mem_cons.mp hx with rfl | hxs
          · exact ⟨hca, by omega⟩
          · exact hall x hxs
      · simp only [hca, ↓reduceIte]
        cases hcb : candBetter c a with
        | true =>
          simp only [↓reduceIte, IsTop2]
          have hab : candBetter a c = false := candBetter_asymm hcb
          refine ⟨List.mem_cons_self .., List.mem_cons_of_mem c ha, hca, hab, ?_, ?_⟩
          · intro x hx
            rcases List.mem_cons.mp hx with rfl | hxs
            · rw [candBetter_false_iff]; right; exact ⟨rfl, le_rfl⟩
            · have hx' := hall x hxs
              have hxa : candBetter x a = false := by
                rw [candBetter_false_iff]; by_cases hlt : x.matchLen < a.matchLen
                · left; exact hlt
                · right; omega
              exact candBetter_trans hxa hab
          · intro x hx hne
            rcases List.mem_cons.mp hx with rfl | hxs
            · exact absurd rfl hne
            · have hx' := hall x hxs
              rw [candBetter_false_iff]
              by_cases hlt : x.matchLen < a.matchLen
              · left; exact hlt
              · right; omega
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte, IsTop2]
          refine ⟨List.mem_cons_of_mem c ha, List.mem_cons_self .., Ne.symm hca, hcb, ?_, ?_⟩
          · intro x hx
            rcases List.mem_cons.mp hx with rfl | hxs
            · exact hcb
            · have hx' := hall x hxs
              rw [candBetter_false_iff]
              by_cases hlt : x.matchLen < a.matchLen
              · left; exact hlt
              · right; omega
          · intro x hx hne
            rcases List.mem_cons.mp hx with rfl | hxs
            · rw [candBetter_false_iff]; right; exact ⟨rfl, le_rfl⟩
            · exact absurd (hall x hxs).1 hne
    | some b =>
      rcases h with ⟨ha, hb, hab_ne, hba, hmax, hsec⟩
      simp only [insertTop2]
      by_cases hca : c.slot = a.slot
      · simp only [hca, ↓reduceIte]
        by_cases hml : a.matchLen < c.matchLen
        · simp only [hml, ↓reduceIte, IsTop2]
          have hac : candBetter a c = false := by rw [candBetter_false_iff]; left; exact hml
          refine ⟨List.mem_cons_self .., List.mem_cons_of_mem c hb, by omega,
            candBetter_trans hba hac, ?_, ?_⟩
          · intro x hx
            rcases List.mem_cons.mp hx with rfl | hxs
            · rw [candBetter_false_iff]; right; exact ⟨rfl, le_rfl⟩
            · exact candBetter_trans (hmax x hxs) hac
          · intro x hx hne
            rcases List.mem_cons.mp hx with rfl | hxs
            · exact absurd rfl hne
            · exact hsec x hxs (by omega)
        · simp only [hml, ↓reduceIte, IsTop2]
          refine ⟨List.mem_cons_of_mem c ha, List.mem_cons_of_mem c hb, hab_ne, hba, ?_, ?_⟩
          · intro x hx
            rcases List.mem_cons.mp hx with rfl | hxs
            · rw [candBetter_false_iff]
              by_cases hlt : x.matchLen < a.matchLen
              · left; exact hlt
              · right; omega
            · exact hmax x hxs
          · intro x hx hne
            rcases List.mem_cons.mp hx with rfl | hxs
            · exact absurd hca hne
            · exact hsec x hxs hne
      · simp only [hca, ↓reduceIte]
        by_cases hcb : c.slot = b.slot
        · simp only [hcb, ↓reduceIte]
          set b' : SuffixCandidate := if b.matchLen < c.matchLen then c else b
          have hb'_mem : b' ∈ c :: cs := by
            dsimp [b']; split_ifs
            · exact List.mem_cons_self ..
            · exact List.mem_cons_of_mem c hb
          have hb'_slot : b'.slot = b.slot := by dsimp [b']; split_ifs <;> [exact hcb; rfl]
          have hb'_ge_b : candBetter b b' = false := by
            dsimp [b']; split_ifs with hlt
            · rw [candBetter_false_iff]; left; exact hlt
            · rw [candBetter_false_iff]; right; exact ⟨rfl, le_rfl⟩
          have hb'_ge_c : candBetter c b' = false := by
            dsimp [b']; split_ifs with hlt
            · rw [candBetter_false_iff]; right; exact ⟨rfl, le_rfl⟩
            · rw [candBetter_false_iff]
              by_cases hlt' : c.matchLen < b.matchLen
              · left; exact hlt'
              · right; omega
          cases hcmp : candBetter b' a with
          | true =>
            simp only [↓reduceIte, IsTop2]
            have hab' : candBetter a b' = false := candBetter_asymm hcmp
            refine ⟨hb'_mem, List.mem_cons_of_mem c ha, by omega, hab', ?_, ?_⟩
            · intro x hx
              rcases List.mem_cons.mp hx with rfl | hxs
              · exact hb'_ge_c
              · exact candBetter_trans (hmax x hxs) hab'
            · intro x hx hne
              rcases List.mem_cons.mp hx with rfl | hxs
              · exact absurd (hcb.trans hb'_slot.symm) hne
              · exact hmax x hxs
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte, IsTop2]
            refine ⟨List.mem_cons_of_mem c ha, hb'_mem, by omega, hcmp, ?_, ?_⟩
            · intro x hx
              rcases List.mem_cons.mp hx with rfl | hxs
              · exact candBetter_trans hb'_ge_c hcmp
              · exact hmax x hxs
            · intro x hx hne
              rcases List.mem_cons.mp hx with rfl | hxs
              · exact hb'_ge_c
              · exact candBetter_trans (hsec x hxs hne) hb'_ge_b
        · simp only [hcb, ↓reduceIte]
          cases hcmpA : candBetter c a with
          | true =>
            simp only [↓reduceIte, IsTop2]
            have hac : candBetter a c = false := candBetter_asymm hcmpA
            refine ⟨List.mem_cons_self .., List.mem_cons_of_mem c ha, hca, hac, ?_, ?_⟩
            · intro x hx
              rcases List.mem_cons.mp hx with rfl | hxs
              · rw [candBetter_false_iff]; right; exact ⟨rfl, le_rfl⟩
              · exact candBetter_trans (hmax x hxs) hac
            · intro x hx hne
              rcases List.mem_cons.mp hx with rfl | hxs
              · exact absurd rfl hne
              · exact hmax x hxs
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte]
            cases hcmpB : candBetter c b with
            | true =>
              simp only [↓reduceIte, IsTop2]
              have hbc : candBetter b c = false := candBetter_asymm hcmpB
              refine ⟨List.mem_cons_of_mem c ha, List.mem_cons_self .., Ne.symm hca, hcmpA, ?_, ?_⟩
              · intro x hx
                rcases List.mem_cons.mp hx with rfl | hxs
                · exact hcmpA
                · exact hmax x hxs
              · intro x hx hne
                rcases List.mem_cons.mp hx with rfl | hxs
                · rw [candBetter_false_iff]; right; exact ⟨rfl, le_rfl⟩
                · exact candBetter_trans (hsec x hxs hne) hbc
            | false =>
              simp only [Bool.false_eq_true, ↓reduceIte, IsTop2]
              refine ⟨List.mem_cons_of_mem c ha, List.mem_cons_of_mem c hb, hab_ne, hba, ?_, ?_⟩
              · intro x hx
                rcases List.mem_cons.mp hx with rfl | hxs
                · exact hcmpA
                · exact hmax x hxs
              · intro x hx hne
                rcases List.mem_cons.mp hx with rfl | hxs
                · exact hcmpB
                · exact hsec x hxs hne

/-- **Exact correctness of `insertTop2` fold (`insertTop2_correct`):**
folding `insertTop2` over ANY list of candidates `cs` computes the unique global `IsTop2`
pair of maximal distinct slots (retaining each slot's greatest `matchLen`). -/
theorem insertTop2_correct (cs : List SuffixCandidate) :
    IsTop2 cs (cs.foldl (fun acc c => insertTop2 c acc) (none, none)) := by
  have hgen : ∀ (l seen : List SuffixCandidate) (acc : Option SuffixCandidate × Option SuffixCandidate),
      IsTop2 seen acc → IsTop2 (l.reverse ++ seen) (l.foldl (fun a c => insertTop2 c a) acc) := by
    intro l
    induction l with
    | nil => intro seen acc h; simpa using h
    | cons c tl ih =>
      intro seen acc h
      simp only [List.foldl_cons, List.reverse_cons, List.append_assoc, List.singleton_append]
      exact ih (c :: seen) (insertTop2 c acc) (insertTop2_preserves_isTop2 h)
  have hres := hgen cs [] (none, none) rfl
  simp only [List.append_nil] at hres
  have hmem_iff : ∀ x, x ∈ cs.reverse ↔ x ∈ cs := fun _ => List.mem_reverse
  rcases hfold : cs.foldl (fun acc c => insertTop2 c acc) (none, none) with ⟨oa, ob⟩
  rw [hfold] at hres
  cases oa with
  | none =>
    cases ob with
    | some _ => exact False.elim hres
    | none =>
      simp only [IsTop2] at hres ⊢
      exact List.reverse_eq_nil_iff.mp hres
  | some a =>
    cases ob with
    | none =>
      rcases hres with ⟨ha, hall⟩
      exact ⟨(hmem_iff a).mp ha, fun c hc => hall c ((hmem_iff c).mpr hc)⟩
    | some b =>
      rcases hres with ⟨ha, hb, hne, hba, hmax, hsec⟩
      exact ⟨(hmem_iff a).mp ha, (hmem_iff b).mp hb, hne, hba,
        fun c hc => hmax c ((hmem_iff c).mpr hc),
        fun c hc hneq => hsec c ((hmem_iff c).mpr hc) hneq⟩

/-- Candidate list generated by scanning all strictly causal positions `j ∈ [0, t - 2]`. -/
def suffixSpecCandidates (ids : ℕ → ℕ) (t : ℕ) : List SuffixCandidate :=
  (List.range (t - 1)).filterMap (fun j =>
    let m := suffixMatchLen ids t j
    if 0 < m then some ⟨j + 1, m⟩ else none)

/-- Declarative global specification of the `Chord v6.5` 2-slot variable-order
suffix-backoff index: scans all strictly causal source positions `j ∈ [0, t - 2]`,
computes `m = suffixMatchLen ids t j`, and retains the top-2 distinct candidates
ranked by `(longest match m, most recent j)`. -/
def suffixBackoffSpec (ids : ℕ → ℕ) (t : ℕ) :
    Option SuffixCandidate × Option SuffixCandidate :=
  (suffixSpecCandidates ids t).foldl (fun acc c => insertTop2 c acc) (none, none)

theorem suffixBackoffSpec_isTop2 (ids : ℕ → ℕ) (t : ℕ) :
    IsTop2 (suffixSpecCandidates ids t) (suffixBackoffSpec ids t) :=
  insertTop2_correct (suffixSpecCandidates ids t)

theorem mem_suffixSpecCandidates_iff (ids : ℕ → ℕ) (t : ℕ) (c : SuffixCandidate) :
    c ∈ suffixSpecCandidates ids t ↔
      ∃ j, j + 2 ≤ t ∧ 0 < suffixMatchLen ids t j ∧ c = ⟨j + 1, suffixMatchLen ids t j⟩ := by
  unfold suffixSpecCandidates
  simp only [List.mem_filterMap, List.mem_range]
  constructor
  · rintro ⟨j, hj, hopt⟩
    split_ifs at hopt with hpos
    simp only [Option.some.injEq] at hopt
    exact ⟨j, by omega, hpos, hopt.symm⟩
  · rintro ⟨j, hjt, hpos, rfl⟩
    refine ⟨j, by omega, ?_⟩
    simp [hpos]

/-- **Strict causality of `suffixBackoffSpec`:** perturbing ANY future token at indices `> t`
leaves both routed slots and their match lengths 100% identically unchanged. -/
theorem suffixBackoffSpec_causal (ids₁ ids₂ : ℕ → ℕ) (t : ℕ)
    (hagree : ∀ k ≤ t, ids₁ k = ids₂ k) :
    suffixBackoffSpec ids₁ t = suffixBackoffSpec ids₂ t := by
  unfold suffixBackoffSpec suffixSpecCandidates
  congr 1
  apply List.filterMap_congr
  intro j hj
  have hjt : j ≤ t := by have := List.mem_range.mp hj; omega
  rw [suffixMatchLen_causal ids₁ ids₂ t j hjt hagree]

/-- Per-order top-2 extractor (`m ∈ {1, 2, 3}`): returns the at-most-2 most recent causal
positions `j ≤ t - 2` whose `suffixMatchLen ids t j ≥ m`, tagged with order `m`. -/
def orderTop2 (ids : ℕ → ℕ) (t m : ℕ) : List SuffixCandidate :=
  let ms := (List.range (t - 1)).filter (fun j => m ≤ suffixMatchLen ids t j)
  match ms.reverse with
  | [] => []
  | [j1] => [⟨j1 + 1, m⟩]
  | j1 :: j2 :: _ => [⟨j1 + 1, m⟩, ⟨j2 + 1, m⟩]

/-- 3-order suffix-backoff candidate pool (`m = 3, 2, 1`). -/
def suffixMergeCandidates (ids : ℕ → ℕ) (t : ℕ) : List SuffixCandidate :=
  orderTop2 ids t 3 ++ orderTop2 ids t 2 ++ orderTop2 ids t 1

/-- 3-order radix-merge planner: combines the `≤ 6` candidates from orders `m = 3, 2, 1`
via `insertTop2`. -/
def suffixBackoffMerge (ids : ℕ → ℕ) (t : ℕ) :
    Option SuffixCandidate × Option SuffixCandidate :=
  (suffixMergeCandidates ids t).foldl (fun acc c => insertTop2 c acc) (none, none)

private theorem orderTop2_mem_implies (ids : ℕ → ℕ) (t m : ℕ) {c : SuffixCandidate}
    (hc : c ∈ orderTop2 ids t m) :
    ∃ j, j + 2 ≤ t ∧ m ≤ suffixMatchLen ids t j ∧ c = ⟨j + 1, m⟩ := by
  unfold orderTop2 at hc
  dsimp only at hc
  set ms := (List.range (t - 1)).filter (fun j => m ≤ suffixMatchLen ids t j)
  have hmem_ms : ∀ j ∈ ms.reverse, j + 2 ≤ t ∧ m ≤ suffixMatchLen ids t j := by
    intro j hj
    have := List.mem_reverse.mp hj
    simp only [ms, List.mem_filter, List.mem_range, decide_eq_true_eq] at this
    exact ⟨by omega, this.2⟩
  cases hr : ms.reverse with
  | nil => rw [hr] at hc; cases hc
  | cons j1 tl =>
    rw [hr] at hc
    cases tl with
    | nil =>
      simp only [List.mem_singleton] at hc
      have hj1 := hmem_ms j1 (by rw [hr]; exact List.mem_cons_self ..)
      exact ⟨j1, hj1.1, hj1.2, hc⟩
    | cons j2 tl2 =>
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with rfl | rfl
      · have hj1 := hmem_ms j1 (by rw [hr]; exact List.mem_cons_self ..)
        exact ⟨j1, hj1.1, hj1.2, rfl⟩
      · have hj2 := hmem_ms j2 (by rw [hr]; exact List.mem_cons_of_mem _ (List.mem_cons_self ..))
        exact ⟨j2, hj2.1, hj2.2, rfl⟩

private theorem mem_orderTop2_of_at_most_one_gt (ids : ℕ → ℕ) (t m j : ℕ)
    (hjt : j + 2 ≤ t) (hm : m ≤ suffixMatchLen ids t j)
    (hle1 : ∀ k₁ k₂, k₁ + 2 ≤ t → k₂ + 2 ≤ t → j < k₁ → j < k₂ →
      m ≤ suffixMatchLen ids t k₁ → m ≤ suffixMatchLen ids t k₂ → k₁ = k₂) :
    ⟨j + 1, m⟩ ∈ orderTop2 ids t m := by
  unfold orderTop2
  dsimp only
  set ms := (List.range (t - 1)).filter (fun k => m ≤ suffixMatchLen ids t k)
  have hj_mem : j ∈ ms := by
    simp only [ms, List.mem_filter, List.mem_range, decide_eq_true_eq]
    exact ⟨by omega, hm⟩
  have hrev_sorted : ms.reverse.Pairwise (· > ·) :=
    List.pairwise_reverse.mpr (List.pairwise_lt_range.filter _)
  have hmem_ms : ∀ k ∈ ms.reverse, k + 2 ≤ t ∧ m ≤ suffixMatchLen ids t k := by
    intro k hk
    have := List.mem_reverse.mp hk
    simp only [ms, List.mem_filter, List.mem_range, decide_eq_true_eq] at this
    exact ⟨by omega, this.2⟩
  have hj_rev : j ∈ ms.reverse := List.mem_reverse.mpr hj_mem
  cases hr : ms.reverse with
  | nil => rw [hr] at hj_rev; cases hj_rev
  | cons j1 tl =>
    rw [hr] at hj_rev hrev_sorted
    cases tl with
    | nil =>
      simp only [List.mem_singleton] at hj_rev
      subst hj_rev
      exact List.mem_singleton.mpr rfl
    | cons j2 tl2 =>
      rcases List.mem_cons.mp hj_rev with rfl | hrest
      · exact List.mem_cons_self ..
      · rcases List.mem_cons.mp hrest with rfl | htl2
        · exact List.mem_cons_of_mem _ (List.mem_cons_self ..)
        · have hp1 := List.pairwise_cons.mp hrev_sorted
          have hp2 := List.pairwise_cons.mp hp1.2
          have hj1_gt_j2 : j2 < j1 := hp1.1 j2 (List.mem_cons_self ..)
          have hj2_gt_j : j < j2 := hp2.1 j htl2
          have hj1_spec := hmem_ms j1 (by rw [hr]; exact List.mem_cons_self ..)
          have hj2_spec := hmem_ms j2 (by rw [hr]; exact List.mem_cons_of_mem _ (List.mem_cons_self ..))
          have heq := hle1 j1 j2 hj1_spec.1 hj2_spec.1 (by omega) hj2_gt_j hj1_spec.2 hj2_spec.2
          omega

private theorem mem_mergeCandidates_of_order {ids : ℕ → ℕ} {t m : ℕ} {c : SuffixCandidate}
    (hm1 : 1 ≤ m) (hm3 : m ≤ 3) (hc : c ∈ orderTop2 ids t m) :
    c ∈ suffixMergeCandidates ids t := by
  unfold suffixMergeCandidates
  have hcases : m = 1 ∨ m = 2 ∨ m = 3 := by omega
  rcases hcases with rfl | rfl | rfl <;> simp [hc]

private theorem mergeCand_le_specCand (ids : ℕ → ℕ) (t : ℕ) {c : SuffixCandidate}
    (hc : c ∈ suffixMergeCandidates ids t) :
    ∃ c' ∈ suffixSpecCandidates ids t, c'.slot = c.slot ∧ c.matchLen ≤ c'.matchLen := by
  unfold suffixMergeCandidates at hc
  simp only [List.mem_append] at hc
  rcases hc with (h3 | h2) | h1
  · rcases orderTop2_mem_implies ids t 3 h3 with ⟨j, hjt, hm, rfl⟩
    refine ⟨⟨j + 1, suffixMatchLen ids t j⟩, ?_, rfl, hm⟩
    exact (mem_suffixSpecCandidates_iff ids t _).mpr ⟨j, hjt, by omega, rfl⟩
  · rcases orderTop2_mem_implies ids t 2 h2 with ⟨j, hjt, hm, rfl⟩
    refine ⟨⟨j + 1, suffixMatchLen ids t j⟩, ?_, rfl, hm⟩
    exact (mem_suffixSpecCandidates_iff ids t _).mpr ⟨j, hjt, by omega, rfl⟩
  · rcases orderTop2_mem_implies ids t 1 h1 with ⟨j, hjt, hm, rfl⟩
    refine ⟨⟨j + 1, suffixMatchLen ids t j⟩, ?_, rfl, hm⟩
    exact (mem_suffixSpecCandidates_iff ids t _).mpr ⟨j, hjt, by omega, rfl⟩

/-- **Universal Abstract GPU Merge Equivalence (`suffixBackoffMerge_eq_spec`):**
For EVERY token sequence `ids : ℕ → ℕ` and EVERY position `t : ℕ` (including `t = 0, 1, 2`,
0/1/2+ trigrams, bigram/unigram fallbacks, and duplicate positions across orders),
the 3-order merge `suffixBackoffMerge ids t` equals the global declarative specification
`suffixBackoffSpec ids t` on BOTH Rank-1 AND Rank-2! -/
theorem suffixBackoffMerge_eq_spec (ids : ℕ → ℕ) (t : ℕ) :
    suffixBackoffMerge ids t = suffixBackoffSpec ids t := by
  have hmerge : IsTop2 (suffixMergeCandidates ids t) (suffixBackoffMerge ids t) :=
    insertTop2_correct (suffixMergeCandidates ids t)
  have hspec : IsTop2 (suffixSpecCandidates ids t) (suffixBackoffSpec ids t) :=
    suffixBackoffSpec_isTop2 ids t
  suffices hspec_on_merge : IsTop2 (suffixMergeCandidates ids t) (suffixBackoffSpec ids t) from
    hmerge.unique hspec_on_merge
  rcases hres : suffixBackoffSpec ids t with ⟨oa, ob⟩
  rw [hres] at hspec
  cases oa with
  | none =>
    cases ob with
    | some _ => exact False.elim hspec
    | none =>
      have hnil : suffixSpecCandidates ids t = [] := hspec
      simp only [IsTop2]
      cases hmc : suffixMergeCandidates ids t with
      | nil => rfl
      | cons c _ =>
        rcases mergeCand_le_specCand ids t (by rw [hmc]; exact List.mem_cons_self ..) with ⟨c', hc', _⟩
        rw [hnil] at hc'
        cases hc'
  | some a =>
    cases ob with
    | none =>
      rcases hspec with ⟨ha_spec, hall⟩
      rcases (mem_suffixSpecCandidates_iff ids t a).mp ha_spec with ⟨ja, hjat, hma_pos, rfl⟩
      have hma_le3 : suffixMatchLen ids t ja ≤ 3 := suffixMatchLen_le_three ids t ja
      have ha_in_merge : ⟨ja + 1, suffixMatchLen ids t ja⟩ ∈ suffixMergeCandidates ids t := by
        apply mem_mergeCandidates_of_order hma_pos hma_le3
        apply mem_orderTop2_of_at_most_one_gt ids t (suffixMatchLen ids t ja) ja hjat le_rfl
        intro k₁ k₂ hk₁ hk₂ hgt1 _ hm1 _
        have hk1_spec : ⟨k₁ + 1, suffixMatchLen ids t k₁⟩ ∈ suffixSpecCandidates ids t :=
          (mem_suffixSpecCandidates_iff ids t _).mpr ⟨k₁, hk₁, by omega, rfl⟩
        have := (hall _ hk1_spec).1
        dsimp only at this
        omega
      refine ⟨ha_in_merge, fun c hc => ?_⟩
      rcases mergeCand_le_specCand ids t hc with ⟨c', hc', hslot, hml⟩
      have hc'_all := hall c' hc'
      exact ⟨hslot.symm.trans hc'_all.1, le_trans hml hc'_all.2⟩
    | some b =>
      rcases hspec with ⟨ha_spec, hb_spec, hne, hba, hmax, hsec⟩
      rcases (mem_suffixSpecCandidates_iff ids t a).mp ha_spec with ⟨ja, hjat, hma_pos, rfl⟩
      rcases (mem_suffixSpecCandidates_iff ids t b).mp hb_spec with ⟨jb, hjbt, hmb_pos, rfl⟩
      have ha_in_merge : ⟨ja + 1, suffixMatchLen ids t ja⟩ ∈ suffixMergeCandidates ids t := by
        apply mem_mergeCandidates_of_order hma_pos (suffixMatchLen_le_three ids t ja)
        apply mem_orderTop2_of_at_most_one_gt ids t (suffixMatchLen ids t ja) ja hjat le_rfl
        intro k₁ k₂ hk₁ _ hgt1 _ hm1 _
        have hk1_spec : ⟨k₁ + 1, suffixMatchLen ids t k₁⟩ ∈ suffixSpecCandidates ids t :=
          (mem_suffixSpecCandidates_iff ids t _).mpr ⟨k₁, hk₁, by omega, rfl⟩
        have hfalse := hmax _ hk1_spec
        rw [candBetter_false_iff] at hfalse
        dsimp only at hfalse
        omega
      have hb_in_merge : ⟨jb + 1, suffixMatchLen ids t jb⟩ ∈ suffixMergeCandidates ids t := by
        apply mem_mergeCandidates_of_order hmb_pos (suffixMatchLen_le_three ids t jb)
        apply mem_orderTop2_of_at_most_one_gt ids t (suffixMatchLen ids t jb) jb hjbt le_rfl
        intro k₁ k₂ hk₁ hk₂ hgt1 hgt2 hm1 hm2
        have hEqJa : ∀ k, k + 2 ≤ t → jb < k → suffixMatchLen ids t jb ≤ suffixMatchLen ids t k →
            k = ja := by
          intro k hkt hgtk hmk
          by_contra hkne
          have hk_spec : ⟨k + 1, suffixMatchLen ids t k⟩ ∈ suffixSpecCandidates ids t :=
            (mem_suffixSpecCandidates_iff ids t _).mpr ⟨k, hkt, by omega, rfl⟩
          have hfalse := hsec _ hk_spec (by dsimp only; omega)
          rw [candBetter_false_iff] at hfalse
          dsimp only at hfalse
          omega
        exact (hEqJa k₁ hk₁ hgt1 hm1).trans (hEqJa k₂ hk₂ hgt2 hm2).symm
      refine ⟨ha_in_merge, hb_in_merge, hne, hba, ?_, ?_⟩
      · intro c hc
        rcases mergeCand_le_specCand ids t hc with ⟨c', hc', hslot, hml⟩
        have hcc' : candBetter c c' = false := by
          rw [candBetter_false_iff]
          by_cases hlt : c.matchLen < c'.matchLen
          · left; exact hlt
          · right; exact ⟨by omega, by omega⟩
        exact candBetter_trans hcc' (hmax c' hc')
      · intro c hc hne_a
        rcases mergeCand_le_specCand ids t hc with ⟨c', hc', hslot, hml⟩
        have hcc' : candBetter c c' = false := by
          rw [candBetter_false_iff]
          by_cases hlt : c.matchLen < c'.matchLen
          · left; exact hlt
          · right; exact ⟨by omega, by omega⟩
        exact candBetter_trans hcc' (hsec c' hc' (by rw [hslot]; exact hne_a))

/-- **General arbitrary-length fuzzy dominance (`v65_general_fuzzy_dominance`):**
For ANY sequence `ids`, ANY query `t`, and ANY causal trigram match `j₀ ≤ t - 2` with no
strictly later trigram match in `(j₀, t - 2]`, `suffixBackoffSpec ids t` (and hence
`suffixBackoffMerge ids t`) returns `⟨j₀ + 1, 3⟩` at Rank-1 regardless of arbitrarily many
intervening unigram/bigram collisions! -/
theorem v65_general_fuzzy_dominance (ids : ℕ → ℕ) (t j₀ : ℕ)
    (hj₀t : j₀ + 2 ≤ t) (hm3 : suffixMatchLen ids t j₀ = 3)
    (hno_later : ∀ j, j₀ < j → j + 2 ≤ t → suffixMatchLen ids t j < 3) :
    (suffixBackoffSpec ids t).1 = some ⟨j₀ + 1, 3⟩ := by
  have hspec := suffixBackoffSpec_isTop2 ids t
  have hj₀_mem : ⟨j₀ + 1, 3⟩ ∈ suffixSpecCandidates ids t :=
    (mem_suffixSpecCandidates_iff ids t _).mpr ⟨j₀, hj₀t, by omega, by rw [hm3]⟩
  rcases hres : suffixBackoffSpec ids t with ⟨oa, ob⟩
  rw [hres] at hspec
  cases oa with
  | none =>
    cases ob with
    | some _ => exact False.elim hspec
    | none => rw [hspec] at hj₀_mem; cases hj₀_mem
  | some a =>
    have ha_eq : a = ⟨j₀ + 1, 3⟩ := by
      have ha_spec : a ∈ suffixSpecCandidates ids t := by
        cases ob with
        | none => exact hspec.1
        | some _ => exact hspec.1
      rcases (mem_suffixSpecCandidates_iff ids t a).mp ha_spec with ⟨ja, hjat, _, rfl⟩
      have hja_le3 : suffixMatchLen ids t ja ≤ 3 := suffixMatchLen_le_three ids t ja
      have hnot_better : candBetter ⟨j₀ + 1, 3⟩ ⟨ja + 1, suffixMatchLen ids t ja⟩ = false := by
        cases ob with
        | none =>
          have hall := hspec.2 ⟨j₀ + 1, 3⟩ hj₀_mem
          rw [candBetter_false_iff]; dsimp only at hall ⊢
          right; exact ⟨by omega, by omega⟩
        | some _ => exact hspec.2.2.2.2.1 ⟨j₀ + 1, 3⟩ hj₀_mem
      rw [candBetter_false_iff] at hnot_better
      dsimp only at hnot_better
      have hma3 : suffixMatchLen ids t ja = 3 := by omega
      have hja_le_j0 : ja ≤ j₀ := by
        by_contra hgt
        have := hno_later ja (by omega) hjat
        omega
      have hj0_le_ja : j₀ ≤ ja := by omega
      have hja_eq : ja = j₀ := by omega
      subst hja_eq
      rw [hm3]
    rw [ha_eq]

/-- **Exact unigram MQAR singleton preservation (`v65_preserves_mqar_unigram`):**
Whenever key `ids t` occurs uniquely at `j₀ ≤ t - 2`, `suffixBackoffSpec ids t` returns the
exact singleton `(some ⟨j₀ + 1, suffixMatchLen ids t j₀⟩, none)`. -/
theorem v65_preserves_mqar_unigram (ids : ℕ → ℕ) (t j₀ : ℕ)
    (hj₀t : j₀ + 2 ≤ t) (hmatch : ids j₀ = ids t)
    (huniq : ∀ j, j + 2 ≤ t → j ≠ j₀ → ids j ≠ ids t) :
    suffixBackoffSpec ids t = (some ⟨j₀ + 1, suffixMatchLen ids t j₀⟩, none) := by
  have hspec := suffixBackoffSpec_isTop2 ids t
  have hm_pos : 0 < suffixMatchLen ids t j₀ := (suffixMatchLen_pos_iff ids t j₀).mpr hmatch
  have htarget : IsTop2 (suffixSpecCandidates ids t)
      (some ⟨j₀ + 1, suffixMatchLen ids t j₀⟩, none) := by
    refine ⟨(mem_suffixSpecCandidates_iff ids t _).mpr ⟨j₀, hj₀t, hm_pos, rfl⟩, fun c hc => ?_⟩
    rcases (mem_suffixSpecCandidates_iff ids t c).mp hc with ⟨j, hjt, hpos, rfl⟩
    have hid : ids j = ids t := (suffixMatchLen_pos_iff ids t j).mp hpos
    have hjeq : j = j₀ := by
      by_contra hne
      exact huniq j hjt hne hid
    subst hjeq
    exact ⟨rfl, le_rfl⟩
  exact hspec.unique htarget

end V65UniversalSuffixIndex

/-! ### Section 2: Complete Bounded Packed-Key GPU Planner Bridge (`N < 2^20`, `V ≤ 2^14 - 1`) -/

section V65PackedGPUPlannerBridge

/-- Prefix-masked `m`-gram code (`m ∈ {1, 2, 3}`), reserving `0` for invalid prefixes `t < m - 1`
and shifting every token ID by `+ 1` inside 14-bit lanes (Astra §3.1A). -/
def maskedNgramCode (ids : ℕ → ℕ) (m t : ℕ) : ℕ :=
  match m with
  | 1 => ids t + 1
  | 2 => if 1 ≤ t then (ids t + 1) + (ids (t - 1) + 1) * 2 ^ 14 else 0
  | 3 =>
    if 2 ≤ t then
      (ids t + 1) + (ids (t - 1) + 1) * 2 ^ 14 + (ids (t - 2) + 1) * 2 ^ 28
    else 0
  | _ => 0

theorem maskedNgramCode_lt_42 (ids : ℕ → ℕ) {m t : ℕ}
    (hb : ∀ k ≤ t, ids k + 1 < 2 ^ 14) :
    maskedNgramCode ids m t < 2 ^ 42 := by
  have h0 : ids t + 1 < 2 ^ 14 := hb t le_rfl
  have h1 : ids (t - 1) + 1 < 2 ^ 14 := hb (t - 1) (by omega)
  have h2 : ids (t - 2) + 1 < 2 ^ 14 := hb (t - 2) (by omega)
  rcases m with _ | _ | _ | _ | _ <;> simp only [maskedNgramCode] <;> (try split_ifs) <;> omega

/-- **Exact masked `m`-gram encoding equivalence (`ngramCode_eq_iff_suffixMatchLen_ge`):**
For `m ∈ {1, 2, 3}`, valid query prefix `m - 1 ≤ t`, and bounded vocabulary (`ids k + 1 < 2^14`),
two positions have equal prefix-masked `m`-gram codes iff `m ≤ suffixMatchLen ids t j`
(automatically excluding incomplete source prefixes `j < m - 1` because `0` is reserved!). -/
theorem ngramCode_eq_iff_suffixMatchLen_ge (ids : ℕ → ℕ) {m t j : ℕ}
    (hm1 : 1 ≤ m) (hm3 : m ≤ 3) (hmt : m - 1 ≤ t)
    (hb : ∀ k ≤ max t j, ids k + 1 < 2 ^ 14) :
    maskedNgramCode ids m j = maskedNgramCode ids m t ↔ m ≤ suffixMatchLen ids t j := by
  have ht0 : ids t + 1 < 2 ^ 14 := hb t (le_max_left t j)
  have ht1 : ids (t - 1) + 1 < 2 ^ 14 := hb (t - 1) (by omega)
  have ht2 : ids (t - 2) + 1 < 2 ^ 14 := hb (t - 2) (by omega)
  have hj0 : ids j + 1 < 2 ^ 14 := hb j (le_max_right t j)
  have hj1 : ids (j - 1) + 1 < 2 ^ 14 := hb (j - 1) (by omega)
  have hj2 : ids (j - 2) + 1 < 2 ^ 14 := hb (j - 2) (by omega)
  have hcases : m = 1 ∨ m = 2 ∨ m = 3 := by omega
  rcases hcases with rfl | rfl | rfl
  · simp only [maskedNgramCode]
    unfold suffixMatchLen
    constructor
    · intro heq
      have h0 : ids j = ids t := by omega
      simp only [h0, ↓reduceIte]
      split_ifs <;> omega
    · intro hle
      by_cases h0 : ids j = ids t
      · omega
      · simp only [h0, ↓reduceIte] at hle; omega
  · simp only [maskedNgramCode]
    unfold suffixMatchLen
    have ht_ge1 : 1 ≤ t := by omega
    simp only [ht_ge1, ↓reduceIte]
    by_cases hj_ge1 : 1 ≤ j
    · simp only [hj_ge1, ↓reduceIte]
      constructor
      · intro heq
        have h0 : ids j = ids t := by omega
        have h1 : ids (j - 1) = ids (t - 1) := by omega
        simp only [h0, h1, and_self, ↓reduceIte]
        split_ifs <;> omega
      · intro hle
        by_cases h0 : ids j = ids t
        · simp only [h0, ↓reduceIte] at hle
          by_cases h1 : ids (j - 1) = ids (t - 1)
          · omega
          · simp only [h1, and_false, ↓reduceIte] at hle; omega
        · simp only [h0, ↓reduceIte] at hle; omega
    · simp only [hj_ge1, ↓reduceIte]
      constructor
      · intro heq; omega
      · intro hle
        by_cases h0 : ids j = ids t
        · simp only [h0, false_and, ↓reduceIte] at hle; omega
        · simp only [h0, ↓reduceIte] at hle; omega
  · simp only [maskedNgramCode]
    unfold suffixMatchLen
    have ht_ge2 : 2 ≤ t := by omega
    have ht_ge1 : 1 ≤ t := by omega
    simp only [ht_ge2, ↓reduceIte]
    by_cases hj_ge2 : 2 ≤ j
    · have hj_ge1 : 1 ≤ j := by omega
      simp only [hj_ge2, ↓reduceIte]
      constructor
      · intro heq
        have h0 : ids j = ids t := by omega
        have h1 : ids (j - 1) = ids (t - 1) := by omega
        have h2 : ids (j - 2) = ids (t - 2) := by omega
        simp only [h0, hj_ge1, ht_ge1, h1, h2, and_self, ↓reduceIte]
        omega
      · intro hle
        by_cases h0 : ids j = ids t
        · simp only [h0, ↓reduceIte] at hle
          by_cases h1 : ids (j - 1) = ids (t - 1)
          · simp only [hj_ge1, ht_ge1, h1, and_self, ↓reduceIte] at hle
            by_cases h2 : ids (j - 2) = ids (t - 2)
            · omega
            · simp only [h2, and_false, ↓reduceIte] at hle; omega
          · simp only [hj_ge1, ht_ge1, h1, and_false, ↓reduceIte] at hle; omega
        · simp only [h0, ↓reduceIte] at hle; omega
    · simp only [hj_ge2, ↓reduceIte]
      constructor
      · intro heq; omega
      · intro hle
        by_cases h0 : ids j = ids t
        · simp only [h0, ↓reduceIte] at hle
          by_cases h1 : 1 ≤ j ∧ 1 ≤ t ∧ ids (j - 1) = ids (t - 1)
          · simp only [h1, and_self, false_and, ↓reduceIte] at hle; omega
          · simp only [h1, ↓reduceIte] at hle; omega
        · simp only [h0, ↓reduceIte] at hle; omega

/-- Bit-level `BitVec 64` radix key `(code <<< 20) ||| pos` matching `models_chord_v62.py:284`
and Astra §3.1A (`3 * 14 + 20 = 62 < 63`). -/
def packSuffixKeyBV (code pos : ℕ) : BitVec 64 :=
  (BitVec.ofNat 64 code <<< 20) ||| BitVec.ofNat 64 pos

/-- **Bitwise `BitVec 64` packing exactness, signed `int64` safety, and lexicographic order
(`packedSuffixKey_bitvec_exact`):**
For `code < 2^42` and `pos < 2^20`:
1. `(packSuffixKeyBV code pos).toNat = code * 2^20 + pos` (shift/OR = arithmetic),
2. `(packSuffixKeyBV code pos).toNat < 2^63` (nonnegative signed `int64`, zero overflow),
3. `(packSuffixKeyBV code pos).toInt = (code * 2^20 + pos : ℤ)`,
4. Signed `int64` comparison (`toInt < toInt`) equals strict lexicographic `(code, pos)` order! -/
theorem packedSuffixKey_bitvec_exact {c₁ c₂ p₁ p₂ : ℕ}
    (hc₁ : c₁ < 2 ^ 42) (hc₂ : c₂ < 2 ^ 42) (hp₁ : p₁ < 2 ^ 20) (hp₂ : p₂ < 2 ^ 20) :
    (packSuffixKeyBV c₁ p₁).toNat = c₁ * 2 ^ 20 + p₁ ∧
    (packSuffixKeyBV c₁ p₁).toNat < 2 ^ 63 ∧
    (packSuffixKeyBV c₁ p₁).toInt = (c₁ * 2 ^ 20 + p₁ : ℤ) ∧
    ((packSuffixKeyBV c₁ p₁).toInt < (packSuffixKeyBV c₂ p₂).toInt ↔
      c₁ < c₂ ∨ (c₁ = c₂ ∧ p₁ < p₂)) := by
  have hnat : ∀ {c p : ℕ}, c < 2 ^ 42 → p < 2 ^ 20 →
      (packSuffixKeyBV c p).toNat = c * 2 ^ 20 + p := by
    intro c p hc hp
    have hshift : (BitVec.ofNat 64 c <<< 20).toNat = c * 2 ^ 20 := by
      simp only [BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, Nat.shiftLeft_eq]
      have h1 : c % 2 ^ 64 = c := Nat.mod_eq_of_lt (by omega)
      rw [h1]
      exact Nat.mod_eq_of_lt (by omega)
    have hpos : (BitVec.ofNat 64 p).toNat = p := by
      simp only [BitVec.toNat_ofNat]
      exact Nat.mod_eq_of_lt (by omega)
    have hdisj : (BitVec.ofNat 64 c <<< 20) &&& BitVec.ofNat 64 p = 0 := by
      apply BitVec.eq_of_getElem_eq
      intro i hi
      have hz : (0 : BitVec 64)[i] = false := by simp
      rw [BitVec.getElem_and, hz, Bool.and_eq_false_iff]
      by_cases h20 : i < 20
      · left
        rw [BitVec.getElem_shiftLeft]
        simp [h20]
      · right
        have hge : 20 ≤ i := Nat.le_of_not_lt h20
        have hpow : 2 ^ 20 ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) hge
        have hbit : (BitVec.ofNat 64 p).toNat < 2 ^ i := by rw [hpos]; omega
        rw [BitVec.getElem_eq_testBit_toNat, Nat.testBit, Nat.shiftRight_eq_div_pow,
          Nat.div_eq_of_lt hbit]
        rfl
    unfold packSuffixKeyBV
    rw [← BitVec.add_eq_or_of_and_eq_zero _ _ hdisj, BitVec.toNat_add, hshift, hpos]
    exact Nat.mod_eq_of_lt (by omega)
  have h1 := hnat hc₁ hp₁
  have h2 := hnat hc₂ hp₂
  have hlt1 : (packSuffixKeyBV c₁ p₁).toNat < 2 ^ 63 := by omega
  have hlt2 : (packSuffixKeyBV c₂ p₂).toNat < 2 ^ 63 := by omega
  have hint1 : (packSuffixKeyBV c₁ p₁).toInt = (c₁ * 2 ^ 20 + p₁ : ℤ) := by
    rw [BitVec.toInt_eq_toNat_of_lt (by omega), h1]
    push_cast; rfl
  have hint2 : (packSuffixKeyBV c₂ p₂).toInt = (c₂ * 2 ^ 20 + p₂ : ℤ) := by
    rw [BitVec.toInt_eq_toNat_of_lt (by omega), h2]
    push_cast; rfl
  refine ⟨h1, hlt1, hint1, ?_⟩
  rw [hint1, hint2]
  constructor
  · intro h; omega
  · intro h; rcases h with hlt | ⟨rfl, hplt⟩ <;> omega

/-- A verified sorting permutation `order : Fin N → Fin N` of signed `int64` packed keys
`(codes t <<< 20) ||| t` (modeling `torch.argsort(keys)` in `models_chord_v62.py:285`). -/
structure SortedKeyOrder (codes : ℕ → ℕ) (N : ℕ) where
  /-- Permutation mapping sorted index `idx : Fin N` to original sequence position `order idx`. -/
  order : Fin N → Fin N
  /-- Inverse permutation mapping original position `t : Fin N` to sorted rank `invOrder t`. -/
  invOrder : Fin N → Fin N
  /-- Left inverse: `invOrder (order idx) = idx`. -/
  left_inv : ∀ idx : Fin N, invOrder (order idx) = idx
  /-- Right inverse: `order (invOrder t) = t`. -/
  right_inv : ∀ t : Fin N, order (invOrder t) = t
  /-- Signed `int64` monotonicity across sorted indices. -/
  sorted : ∀ a b : Fin N, a < b →
    (packSuffixKeyBV (codes (order a).val) (order a).val).toInt ≤
      (packSuffixKeyBV (codes (order b).val) (order b).val).toInt

/-- Exact GPU offset-3 extractor at sorted index `idx` (`models_chord_v62.py:289–302`). -/
def gpuOffset3At (codes : ℕ → ℕ) {N : ℕ} (ord : SortedKeyOrder codes N) (idx : Fin N) :
    Option ℕ × Option ℕ :=
  let cand (d_off : ℕ) : Option ℕ :=
    if h : d_off ≤ idx.val then
      let prev := ord.order ⟨idx.val - d_off, by omega⟩
      let cur := ord.order idx
      if codes prev.val = codes cur.val ∧ prev.val + 2 ≤ cur.val then
        some (prev.val + 1)
      else none
    else none
  let c0 := cand 1
  let c1 := cand 2
  let c2 := cand 3
  let first := match c0 with | some s => some s | none => c1
  let second := match c0 with | some _ => c1 | none => c2
  (first, second)

/-- Scattered GPU `last_2_successors` output at original position `t < N`
(`models_chord_v62.py:304`: `out.scatter_(1, order, packed)`). -/
def gpuLast2Scattered (codes : ℕ → ℕ) {N : ℕ} (ord : SortedKeyOrder codes N) (t : Fin N) :
    Option ℕ × Option ℕ :=
  gpuOffset3At codes ord (ord.invOrder t)

/-- **Discharging `hmono`, `hmem`, `hsurj` of `WindowAndPointer.last2Online_eq_offset3_on_sorted`
from an actual signed-`int64` sorting permutation (`sortedSuffixBlock_complete`):**
for any sorted index `idx`, the contiguous prefix of same-code entries ending at `idx`
satisfies all three sorted-block hypotheses, and `gpuLast2Scattered` equals `last2Spec`! -/
theorem sortedSuffixBlock_complete (codes : ℕ → ℕ) {N : ℕ} (hN : N < 2 ^ 20)
    (hcodes : ∀ t < N, codes t < 2 ^ 42)
    (ord : SortedKeyOrder codes N) (t : Fin N) :
    gpuLast2Scattered codes ord t = last2Spec codes t.val := by
  set idx : Fin N := ord.invOrder t
  have hord_idx : ord.order idx = t := ord.right_inv t
  -- Strict lexicographic monotonicity of `(codes (order a), order a)` from signed int64 sort
  have hlex : ∀ a b : Fin N, a < b →
      codes (ord.order a).val < codes (ord.order b).val ∨
        (codes (ord.order a).val = codes (ord.order b).val ∧
          (ord.order a).val < (ord.order b).val) := by
    intro a b hab
    have hle := ord.sorted a b hab
    have hne : (ord.order a).val ≠ (ord.order b).val := by
      intro heq
      have hfin : ord.order a = ord.order b := Fin.ext heq
      have hidx : a = b := by rw [← ord.left_inv a, ← ord.left_inv b, hfin]
      exact (ne_of_lt hab) hidx
    have ha := packedSuffixKey_bitvec_exact
      (c₁ := codes (ord.order a).val) (c₂ := codes (ord.order b).val)
      (p₁ := (ord.order a).val) (p₂ := (ord.order b).val)
      (hcodes _ (ord.order a).isLt) (hcodes _ (ord.order b).isLt)
      (lt_trans (ord.order a).isLt hN) (lt_trans (ord.order b).isLt hN)
    have hb := packedSuffixKey_bitvec_exact
      (c₁ := codes (ord.order b).val) (c₂ := codes (ord.order a).val)
      (p₁ := (ord.order b).val) (p₂ := (ord.order a).val)
      (hcodes _ (ord.order b).isLt) (hcodes _ (ord.order a).isLt)
      (lt_trans (ord.order b).isLt hN) (lt_trans (ord.order a).isLt hN)
    have hlt : (packSuffixKeyBV (codes (ord.order a).val) (ord.order a).val).toInt <
        (packSuffixKeyBV (codes (ord.order b).val) (ord.order b).val).toInt := by
      rw [ha.2.2.1, hb.2.2.1] at hle ⊢
      have hne_val : (codes (ord.order a).val * 2 ^ 20 + (ord.order a).val : ℤ) ≠
          (codes (ord.order b).val * 2 ^ 20 + (ord.order b).val : ℤ) := by
        intro heq
        have hpos_lt_a : (ord.order a).val < 2 ^ 20 := by omega
        have hpos_lt_b : (ord.order b).val < 2 ^ 20 := by omega
        omega
      exact lt_of_le_of_ne hle hne_val
    exact ha.2.2.2.mp hlt
  have hcode_mono : ∀ a b : Fin N, a ≤ b → codes (ord.order a).val ≤ codes (ord.order b).val := by
    intro a b hab
    rcases eq_or_lt_of_le hab with rfl | hlt
    · exact le_rfl
    · rcases hlex a b hlt with h1 | ⟨h2, _⟩ <;> omega
  -- Find start `lo ≤ idx` of the contiguous `codes = codes t` block
  set blockSet : Finset ℕ :=
    (Finset.range (idx.val + 1)).filter (fun k =>
      ∃ h : k < N, codes (ord.order ⟨k, h⟩).val = codes t.val)
  have hidx_in : idx.val ∈ blockSet := by
    simp only [blockSet, Finset.mem_filter, Finset.mem_range]
    exact ⟨Nat.lt_succ_self _, idx.isLt, by rw [hord_idx]⟩
  have hlo_mem : blockSet.min' ⟨idx.val, hidx_in⟩ ∈ blockSet := Finset.min'_mem blockSet ⟨idx.val, hidx_in⟩
  have hlo_min : ∀ k ∈ blockSet, blockSet.min' ⟨idx.val, hidx_in⟩ ≤ k :=
    fun k hk => Finset.min'_le blockSet k hk
  generalize blockSet.min' ⟨idx.val, hidx_in⟩ = lo at hlo_mem hlo_min
  have hidx_lt : idx.val < N := idx.isLt
  simp only [blockSet, Finset.mem_filter, Finset.mem_range] at hlo_mem
  have hlo_le : lo ≤ idx.val := by omega
  rcases hlo_mem.2 with ⟨hlo_lt, hlo_code⟩
  -- Define block enumeration `pos i = (ord.order ⟨lo + i, _⟩).val`
  have hj_exists : ∃ j, lo + j = idx.val := ⟨idx.val - lo, by omega⟩
  rcases hj_exists with ⟨j, hj_eq⟩
  let pos : ℕ → ℕ := fun i =>
    if h : lo + i < N then (ord.order ⟨lo + i, h⟩).val else 0
  have hpos_eq : ∀ (i : ℕ) (_hi : i ≤ j), pos i = (ord.order ⟨lo + i, by omega⟩).val := by
    intro i hi
    simp only [pos, show lo + i < N by omega, ↓reduceDIte]
  have hpos_j : pos j = t.val := by
    rw [hpos_eq j le_rfl]
    have hidx_eq : (⟨lo + j, by omega⟩ : Fin N) = idx := Fin.ext (by dsimp only; omega)
    rw [hidx_eq, hord_idx]
  -- Discharge ALL THREE hypotheses of `WindowAndPointer.last2Online_eq_offset3_on_sorted`!
  have hmem : ∀ i ≤ j, codes (pos i) = codes t.val := by
    intro i hi
    rw [hpos_eq i hi]
    have h1 := hcode_mono ⟨lo, hlo_lt⟩ ⟨lo + i, by omega⟩ (Fin.le_def.mpr (by dsimp only; omega))
    have h2 := hcode_mono ⟨lo + i, by omega⟩ idx (Fin.le_def.mpr (by dsimp only; omega))
    rw [hlo_code] at h1
    rw [hord_idx] at h2
    omega
  have hmono : ∀ a b, a < b → b ≤ j → pos a < pos b := by
    intro a b hab hbj
    rw [hpos_eq a (by omega), hpos_eq b hbj]
    have hca := hmem a (by omega)
    have hcb := hmem b hbj
    rw [hpos_eq a (by omega)] at hca
    rw [hpos_eq b hbj] at hcb
    rcases hlex ⟨lo + a, by omega⟩ ⟨lo + b, by omega⟩ (Fin.lt_def.mpr (by dsimp only; omega)) with hlt | ⟨_, hplt⟩
    · omega
    · exact hplt
  have hsurj : ∀ p ≤ pos j, codes p = codes t.val → ∃ i ≤ j, pos i = p := by
    intro p hp hcp
    rw [hpos_j] at hp
    have ht_lt : t.val < N := t.isLt
    have hpN : p < N := by omega
    set k : Fin N := ord.invOrder ⟨p, hpN⟩
    have hk_lt : k.val < N := k.isLt
    have hk_ord : ord.order k = ⟨p, hpN⟩ := ord.right_inv ⟨p, hpN⟩
    have hk_le_idx : k.val ≤ idx.val := by
      by_contra hgt
      rcases hlex idx k (Fin.lt_def.mpr (by omega)) with h1 | ⟨_, h2⟩
      · rw [hord_idx, hk_ord] at h1; dsimp only at h1; omega
      · rw [hord_idx, hk_ord] at h2; dsimp only at h2; omega
    have hk_in : k.val ∈ blockSet := by
      simp only [blockSet, Finset.mem_filter, Finset.mem_range]
      exact ⟨by omega, k.isLt, by rw [hk_ord]; exact hcp⟩
    have hlo_le_k : lo ≤ k.val := hlo_min k.val hk_in
    refine ⟨k.val - lo, by omega, ?_⟩
    rw [hpos_eq (k.val - lo) (by omega)]
    have hkeq : (⟨lo + (k.val - lo), by omega⟩ : Fin N) = k := Fin.ext (by dsimp only; omega)
    rw [hkeq, hk_ord]
  -- Apply `WindowAndPointer.last2Online_eq_offset3_on_sorted`
  have hoff := last2Online_eq_offset3_on_sorted hmono hmem hsurj
  rw [last2Online_eq_last2Spec, hpos_j] at hoff
  rw [hoff]
  -- Now show `gpuLast2Scattered codes ord t` matches `offset3Last2 pos j` mapped by `i ↦ pos i + 1`
  have hlt_lo_ne : ∀ (k : ℕ) (_hk : k < lo), codes (ord.order ⟨k, by omega⟩).val ≠ codes t.val := by
    intro k hk heq
    have hkin : k ∈ blockSet := by
      simp only [blockSet, Finset.mem_filter, Finset.mem_range]
      exact ⟨by omega, by omega, heq⟩
    have := hlo_min k hkin
    omega
  have hcand_eq : ∀ d_off : ℕ, 1 ≤ d_off → d_off ≤ 3 →
      (if h : d_off ≤ idx.val then
        let prev := ord.order ⟨idx.val - d_off, by omega⟩
        let cur := ord.order idx
        if codes prev.val = codes cur.val ∧ prev.val + 2 ≤ cur.val then
          some (prev.val + 1)
        else none
      else none) =
      (if d_off ≤ j ∧ pos (j - d_off) + 2 ≤ pos j then
        some (pos (j - d_off) + 1)
      else none) := by
    intro d_off hd1 _
    by_cases hdj : d_off ≤ j
    · have hdi : d_off ≤ idx.val := by omega
      simp only [hdi, hdj, true_and, ↓reduceDIte]
      have hidx_sub : (⟨idx.val - d_off, by omega⟩ : Fin N) = ⟨lo + (j - d_off), by omega⟩ :=
        Fin.ext (by dsimp only; omega)
      have hprev_eq : (ord.order ⟨idx.val - d_off, by omega⟩).val = pos (j - d_off) := by
        rw [hidx_sub, hpos_eq (j - d_off) (by omega)]
      have hcode_eq : codes (ord.order ⟨idx.val - d_off, by omega⟩).val = codes (ord.order idx).val := by
        rw [hprev_eq, hord_idx, hmem (j - d_off) (by omega)]
      rw [hcode_eq, hprev_eq, hord_idx, hpos_j]
      simp only [true_and]
    · by_cases hdi : d_off ≤ idx.val
      · have hlt_lo : idx.val - d_off < lo := by omega
        have hne := hlt_lo_ne (idx.val - d_off) hlt_lo
        simp only [hdi, hdj, false_and, ↓reduceDIte, ↓reduceIte, hord_idx, hne]
      · simp only [hdi, hdj, false_and, ↓reduceDIte, ↓reduceIte]
  unfold gpuLast2Scattered gpuOffset3At offset3Last2
  dsimp only
  rw [hcand_eq 1 (by omega) (by omega), hcand_eq 2 (by omega) (by omega),
    hcand_eq 3 (by omega) (by omega)]
  by_cases h1 : 1 ≤ j ∧ pos (j - 1) + 2 ≤ pos j
  · by_cases h2 : 2 ≤ j
    · have h2p : pos (j - 2) + 2 ≤ pos j := by
        have := hmono (j - 2) (j - 1) (by omega) (by omega)
        omega
      simp [h1, h2, h2p]
    · simp [h1, h2]
  · by_cases h2 : 2 ≤ j
    · have h1_lt : pos (j - 1) < pos j := hmono (j - 1) j (by omega) le_rfl
      have h2_lt : pos (j - 2) < pos (j - 1) := hmono (j - 2) (j - 1) (by omega) (by omega)
      have h2p : pos (j - 2) + 2 ≤ pos j := by omega
      by_cases h3 : 3 ≤ j
      · have h3_lt : pos (j - 3) < pos (j - 2) := hmono (j - 3) (j - 2) (by omega) (by omega)
        have h3p : pos (j - 3) + 2 ≤ pos j := by omega
        simp [h1, h2, h2p, h3, h3p]
      · simp [h1, h2, h2p, h3]
    · have h3 : ¬(3 ≤ j) := by omega
      simp [h1, h2, h3]

/-- Masked per-order GPU candidate list from `gpuLast2Scattered` (masking incomplete prefixes
`t < m - 1` to `[]` and tagging valid slots with order `m`). -/
def gpuOrderCandidates (ids : ℕ → ℕ) {N : ℕ} (m : ℕ)
    (ord : SortedKeyOrder (maskedNgramCode ids m) N) (t : Fin N) : List SuffixCandidate :=
  if m - 1 ≤ t.val then
    let (s1, s2) := gpuLast2Scattered (maskedNgramCode ids m) ord t
    ([s1, s2].filterMap id).map (fun s => ⟨s, m⟩)
  else []

/-- **Masked per-order GPU extraction equals `orderTop2` (`orderTop2_eq_offset3`):**
For `m ∈ {1, 2, 3}`, `N < 2^20`, bounded vocab `ids k + 1 < 2^14`, and any signed-`int64`
sorting permutation `ord`, `gpuOrderCandidates ids m ord t = orderTop2 ids t.val m`
(including empty, singleton, 2-slot, and invalid-prefix cases!). -/
theorem orderTop2_eq_offset3 (ids : ℕ → ℕ) {N : ℕ} (hN : N < 2 ^ 20)
    (hb : ∀ k < N, ids k + 1 < 2 ^ 14) {m : ℕ} (hm1 : 1 ≤ m) (hm3 : m ≤ 3)
    (ord : SortedKeyOrder (maskedNgramCode ids m) N) (t : Fin N) :
    gpuOrderCandidates ids m ord t = orderTop2 ids t.val m := by
  unfold gpuOrderCandidates
  have hcodes : ∀ k < N, maskedNgramCode ids m k < 2 ^ 42 := fun k hk =>
    maskedNgramCode_lt_42 ids (fun i hi => hb i (by omega))
  by_cases hmt : m - 1 ≤ t.val
  · simp only [hmt, ↓reduceIte]
    rw [sortedSuffixBlock_complete (maskedNgramCode ids m) hN hcodes ord t]
    -- Show `last2Spec (maskedNgramCode ids m) t.val` matches `orderTop2 ids t.val m`
    set S : Finset ℕ := eligibleSources (maskedNgramCode ids m) t.val (maskedNgramCode ids m t.val)
    set ms : List ℕ := (List.range (t.val - 1)).filter (fun j => m ≤ suffixMatchLen ids t.val j)
    have hms_mem : ∀ j, j ∈ ms ↔ j ∈ S := by
      intro j
      simp only [ms, S, List.mem_filter, List.mem_range, decide_eq_true_eq, mem_eligibleSources]
      constructor
      · rintro ⟨hj, hm⟩
        have hb_max : ∀ k ≤ max t.val j, ids k + 1 < 2 ^ 14 := fun k hk => hb k (by omega)
        exact ⟨by omega, (ngramCode_eq_iff_suffixMatchLen_ge ids hm1 hm3 hmt hb_max).mpr hm⟩
      · rintro ⟨hjt, hcode⟩
        have hb_max : ∀ k ≤ max t.val j, ids k + 1 < 2 ^ 14 := fun k hk => hb k (by omega)
        exact ⟨by omega, (ngramCode_eq_iff_suffixMatchLen_ge ids hm1 hm3 hmt hb_max).mp hcode⟩
    have hrev_sorted : ms.reverse.Pairwise (· > ·) :=
      List.pairwise_reverse.mpr (List.pairwise_lt_range.filter _)
    unfold orderTop2
    dsimp only
    change (let (s1, s2) := last2Spec (maskedNgramCode ids m) t.val
      ([s1, s2].filterMap id).map (fun s => SuffixCandidate.mk s m)) =
      match ms.reverse with
      | [] => ([] : List SuffixCandidate)
      | [j1] => [SuffixCandidate.mk (j1 + 1) m]
      | j1 :: j2 :: _ => [SuffixCandidate.mk (j1 + 1) m, SuffixCandidate.mk (j2 + 1) m]
    cases hr : ms.reverse with
    | nil =>
      have hS_empty : S = ∅ := by
        ext j; simp only [Finset.notMem_empty, iff_false]
        intro hj; have := List.mem_reverse.mpr ((hms_mem j).mpr hj); rw [hr] at this; cases this
      have hsp : last2Spec (maskedNgramCode ids m) t.val = (none, none) := by
        unfold last2Spec last2SpecFor; rw [show eligibleSources _ _ _ = ∅ from hS_empty, topTwoSucc_empty]
      rw [hsp]; rfl
    | cons j1 tl =>
      rw [hr] at hrev_sorted
      have hj1_S : j1 ∈ S := (hms_mem j1).mp (List.mem_reverse.mp (by rw [hr]; exact List.mem_cons_self ..))
      have hpair1 := List.pairwise_cons.mp hrev_sorted
      have hj1_max : ∀ p ∈ S, p ≤ j1 := by
        intro p hp
        have hp_rev : p ∈ j1 :: tl := by rw [← hr]; exact List.mem_reverse.mpr ((hms_mem p).mpr hp)
        rcases List.mem_cons.mp hp_rev with rfl | htl
        · exact le_rfl
        · exact le_of_lt (hpair1.1 p htl)
      have h1 : (last2Spec (maskedNgramCode ids m) t.val).1 = some (j1 + 1) := by
        rw [last2Spec_fst_eq_some_iff]
        have hj1_e := (mem_eligibleSources _ _ _ _).mp hj1_S
        refine ⟨j1, rfl, hj1_e.1, hj1_e.2, fun p hp hid =>
          hj1_max p ((mem_eligibleSources _ _ _ _).mpr ⟨hp, hid⟩)⟩
      cases tl with
      | nil =>
        have h2 : (last2Spec (maskedNgramCode ids m) t.val).2 = none := by
          cases h2c : (last2Spec (maskedNgramCode ids m) t.val).2 with
          | none => rfl
          | some s2 =>
            rcases (last2Spec_snd_eq_some_iff _ _ _).mp h2c with ⟨p1, p2, _, hp2_lt, hp1_le, hp1_id, hp2_id, hmax1, _⟩
            have hp2_S : p2 ∈ S := (mem_eligibleSources _ _ _ _).mpr ⟨by omega, hp2_id⟩
            have hp2_rev : p2 ∈ [j1] := by rw [← hr]; exact List.mem_reverse.mpr ((hms_mem p2).mpr hp2_S)
            have hp2_eq : p2 = j1 := List.mem_singleton.mp hp2_rev
            have hp1_S : p1 ∈ S := (mem_eligibleSources _ _ _ _).mpr ⟨hp1_le, hp1_id⟩
            have := hj1_max p1 hp1_S
            omega
        have hsp : last2Spec (maskedNgramCode ids m) t.val = (some (j1 + 1), none) := Prod.ext h1 h2
        rw [hsp]; rfl
      | cons j2 tl2 =>
        have hj2_S : j2 ∈ S := (hms_mem j2).mp (List.mem_reverse.mp (by rw [hr]; exact List.mem_cons_of_mem _ (List.mem_cons_self ..)))
        have hpair2 := List.pairwise_cons.mp hpair1.2
        have hj2_lt_j1 : j2 < j1 := hpair1.1 j2 (List.mem_cons_self ..)
        have h2 : (last2Spec (maskedNgramCode ids m) t.val).2 = some (j2 + 1) := by
          rw [last2Spec_snd_eq_some_iff]
          have hj1_e := (mem_eligibleSources _ _ _ _).mp hj1_S
          have hj2_e := (mem_eligibleSources _ _ _ _).mp hj2_S
          refine ⟨j1, j2, rfl, hj2_lt_j1, hj1_e.1, hj1_e.2, hj2_e.2,
            fun p hp hid => hj1_max p ((mem_eligibleSources _ _ _ _).mpr ⟨hp, hid⟩),
            fun p hp hid hlt => ?_⟩
          have hp_rev : p ∈ j1 :: j2 :: tl2 := by
            rw [← hr]; exact List.mem_reverse.mpr ((hms_mem p).mpr ((mem_eligibleSources _ _ _ _).mpr ⟨hp, hid⟩))
          rcases List.mem_cons.mp hp_rev with rfl | hrest
          · omega
          · rcases List.mem_cons.mp hrest with rfl | htl2
            · exact le_rfl
            · exact le_of_lt (hpair2.1 p htl2)
        have hsp : last2Spec (maskedNgramCode ids m) t.val = (some (j1 + 1), some (j2 + 1)) := Prod.ext h1 h2
        rw [hsp]; rfl
  · simp only [hmt, ↓reduceIte]
    unfold orderTop2
    dsimp only
    have hempty : (List.range (t.val - 1)).filter (fun j => m ≤ suffixMatchLen ids t.val j) = [] := by
      rw [List.filter_eq_nil_iff]
      intro j hj
      simp only [decide_eq_true_eq, not_le]
      unfold suffixMatchLen
      split_ifs <;> omega
    rw [hempty]
    rfl

/-- Non-vacuity of the sorting contract (`exists_sortedKeyOrder`): for ANY code sequence and
ANY length `N`, a valid `SortedKeyOrder codes N` exists (constructed via `Tuple.sort`). -/
theorem exists_sortedKeyOrder (codes : ℕ → ℕ) (N : ℕ) :
    Nonempty (SortedKeyOrder codes N) := by
  let f : Fin N → ℤ := fun i => (packSuffixKeyBV (codes i.val) i.val).toInt
  let e : Equiv.Perm (Fin N) := Tuple.sort f
  exact ⟨{
    order := e
    invOrder := e.symm
    left_inv := fun i => e.symm_apply_apply i
    right_inv := fun i => e.apply_symm_apply i
    sorted := fun a b hab => Tuple.monotone_sort f hab.le
  }⟩

/-- Full GPU 3-order suffix-backoff planner: packs `G_1, G_2, G_3` into nonnegative 62-bit
signed `int64` keys (`0 ≤ key < 2^63`), applies signed-key sorting permutations `ord1, ord2, ord3`,
runs offset-3 + scatter + prefix masking, and merges the `≤ 6` candidates via `insertTop2`. -/
def gpuSuffixPlan (ids : ℕ → ℕ) {N : ℕ}
    (ord1 : SortedKeyOrder (maskedNgramCode ids 1) N)
    (ord2 : SortedKeyOrder (maskedNgramCode ids 2) N)
    (ord3 : SortedKeyOrder (maskedNgramCode ids 3) N)
    (t : Fin N) : Option SuffixCandidate × Option SuffixCandidate :=
  (gpuOrderCandidates ids 3 ord3 t ++
   gpuOrderCandidates ids 2 ord2 t ++
   gpuOrderCandidates ids 1 ord1 t).foldl (fun acc c => insertTop2 c acc) (none, none)

/-- **Bounded GPU Suffix Planner Certification Given Signed-Key `argsort` Semantics
(`gpuSuffixPlan_eq_spec`):**
For ANY sequence `ids`, ANY length `N < 2^20`, ANY zero-indexed vocabulary `V ≤ 16,383`
(`ids k + 1 < 2^14`), ANY three signed-`int64` sorting permutations `ord1, ord2, ord3`
(guaranteed to exist by `exists_sortedKeyOrder`), and EVERY position `t < N`, the packed
offset-3 + scatter + prefix-mask + merge planner equals BOTH Rank-1 AND Rank-2 of
`suffixBackoffSpec ids t`. -/
theorem gpuSuffixPlan_eq_spec (ids : ℕ → ℕ) {N : ℕ} (hN : N < 2 ^ 20)
    (hb : ∀ k < N, ids k + 1 < 2 ^ 14)
    (ord1 : SortedKeyOrder (maskedNgramCode ids 1) N)
    (ord2 : SortedKeyOrder (maskedNgramCode ids 2) N)
    (ord3 : SortedKeyOrder (maskedNgramCode ids 3) N)
    (t : Fin N) :
    gpuSuffixPlan ids ord1 ord2 ord3 t = suffixBackoffSpec ids t.val := by
  unfold gpuSuffixPlan
  rw [orderTop2_eq_offset3 ids hN hb (by omega) (by omega) ord3 t,
      orderTop2_eq_offset3 ids hN hb (by omega) (by omega) ord2 t,
      orderTop2_eq_offset3 ids hN hb (by omega) (by omega) ord1 t]
  exact suffixBackoffMerge_eq_spec ids t.val

end V65PackedGPUPlannerBridge

/-! ### Section 3: Implementation-Faithful `Chord v6.4` Old Model & Failure Reproduction -/

section V64FaithfulModel

/-- Exact `v6.4` unigram 2-slot candidate list `{s₁, s₂}` from `last2Spec`. -/
def v64UnigramCandidates (ids : ℕ → ℕ) (t : ℕ) : List ℕ :=
  let (s1, s2) := last2Spec ids t
  [s1, s2].filterMap id

/-- Concrete 15-token fuzzy-recall colliding prefix (indices `0..14`: `A=1, B=2, C=3`, target
`v_true=10` at slot `3`, distractors `(D=4, B, C) ↦ 11` at slot `7` and `(E=5, B, C) ↦ 12` at
slot `11`, query `(A, B, C)` at `t = 14`). -/
def fuzzyCollisionEpisode : ℕ → ℕ
  | 0 => 1 | 1 => 2 | 2 => 3 | 3 => 10
  | 4 => 4 | 5 => 2 | 6 => 3 | 7 => 11
  | 8 => 5 | 9 => 2 | 10 => 3 | 11 => 12
  | 12 => 1 | 13 => 2 | 14 => 3
  | _ => 0

/-- Controlled 11-token two-candidate scoring episode (`A B C 10 D B C 11 A B C` at `t = 10`,
Astra audit §2): BOTH `v6.4` and `v6.5` retain the EXACT SAME two candidates `{3, 7}`,
isolating scoring + erasure from eviction. -/
def controlledScoringEpisode : ℕ → ℕ
  | 0 => 1 | 1 => 2 | 2 => 3 | 3 => 10
  | 4 => 4 | 5 => 2 | 6 => 3 | 7 => 11
  | 8 => 1 | 9 => 2 | 10 => 3
  | _ => 0

/-- **v6.4 Concrete Eviction Witness (`v64_fuzzy_episode_unigram_miss`):**
At `t = 14`, `v6.4` returns ONLY `(some 11, some 7)` (distractors `12` and `11`) and
completely evicts true successor slot `3` (`v_true = 10`). -/
theorem v64_fuzzy_episode_unigram_miss :
    last2Spec fuzzyCollisionEpisode 14 = (some 11, some 7) ∧
    (3 ∉ v64UnigramCandidates fuzzyCollisionEpisode 14) ∧
    fuzzyCollisionEpisode 3 = 10 ∧
    fuzzyCollisionEpisode 7 = 11 ∧
    fuzzyCollisionEpisode 11 = 12 := by
  have hdec1 : ∀ p < 13, fuzzyCollisionEpisode p = fuzzyCollisionEpisode 14 → p ≤ 10 := by decide
  have hdec2 : ∀ p < 10, fuzzyCollisionEpisode p = fuzzyCollisionEpisode 14 → p ≤ 6 := by decide
  have h1 : (last2Spec fuzzyCollisionEpisode 14).1 = some 11 := by
    rw [last2Spec_fst_eq_some_iff]
    refine ⟨10, rfl, by omega, rfl, fun p hp hid => hdec1 p (by omega) hid⟩
  have h2 : (last2Spec fuzzyCollisionEpisode 14).2 = some 7 := by
    rw [last2Spec_snd_eq_some_iff]
    refine ⟨10, 6, rfl, by omega, by omega, rfl, rfl,
      fun p hp hid => hdec1 p (by omega) hid,
      fun p _ hid hlt => hdec2 p hlt hid⟩
  have hspec : last2Spec fuzzyCollisionEpisode 14 = (some 11, some 7) := Prod.ext h1 h2
  refine ⟨hspec, ?_, rfl, rfl, rfl⟩
  unfold v64UnigramCandidates
  rw [hspec]
  decide

/-- **v6.4 Universal Eviction Theorem (`v64_unigram_evicts_after_two_collisions`):**
Whenever any two later collisions `j₀ < j₁ < j₂ ≤ t - 2` match `ids t`, `last2Spec`
evicts `j₀ + 1`. -/
theorem v64_unigram_evicts_after_two_collisions (ids : ℕ → ℕ) (t j₀ j₁ j₂ : ℕ)
    (h01 : j₀ < j₁) (h12 : j₁ < j₂) (h2t : j₂ + 2 ≤ t)
    (hm1 : ids j₁ = ids t) (hm2 : ids j₂ = ids t) :
    j₀ + 1 ∉ v64UnigramCandidates ids t := by
  intro hmem
  unfold v64UnigramCandidates at hmem
  rcases hsp : last2Spec ids t with ⟨s1, s2⟩
  rw [hsp] at hmem
  have hs1_or_s2 : s1 = some (j₀ + 1) ∨ s2 = some (j₀ + 1) := by
    cases s1 <;> cases s2 <;> simp_all [eq_comm]
  rcases hs1_or_s2 with rfl | rfl
  · have hfst : (last2Spec ids t).1 = some (j₀ + 1) := by rw [hsp]
    rcases (last2Spec_fst_eq_some_iff ids t (j₀ + 1)).mp hfst with ⟨p₁, hp1_eq, _, _, hmax⟩
    have hle := hmax j₂ h2t hm2
    omega
  · have hsnd : (last2Spec ids t).2 = some (j₀ + 1) := by rw [hsp]
    rcases (last2Spec_snd_eq_some_iff ids t (j₀ + 1)).mp hsnd with
      ⟨p₁, p₂, hp2_eq, _, _, _, _, hmax1, hmax2⟩
    have hj2_le : j₂ ≤ p₁ := hmax1 j₂ h2t hm2
    have hj1_le : j₁ ≤ p₂ := hmax2 j₁ (by omega) hm1 (by omega)
    omega

/-- Implementation-faithful clipped log-prefix retention (`models_chord_v62.py:312–316`):
`E_s = exp(clamp_{[-30, 0]}(∑_{i ∈ (s, t]} log(max(k_i, 10^-6))))`. -/
def clippedEraseWeight (k : ℕ → ℝ) (s t : ℕ) : ℝ :=
  Real.exp (max (-30 : ℝ) (min 0 (∑ i ∈ Finset.Ioc s t, Real.log (max (k i) (1 / 1000000 : ℝ)))))

theorem clippedEraseWeight_bounds (k : ℕ → ℝ) (s t : ℕ) :
    Real.exp (-30) ≤ clippedEraseWeight k s t ∧ clippedEraseWeight k s t ≤ 1 := by
  unfold clippedEraseWeight
  constructor
  · exact Real.exp_le_exp.mpr (le_max_left _ _)
  · calc Real.exp (max (-30 : ℝ) (min 0 _))
        ≤ Real.exp 0 := Real.exp_le_exp.mpr (max_le (by norm_num) (min_le_left _ _))
      _ = 1 := Real.exp_zero

/-- **Implementation-faithful clipped erasure reset bound (`clippedEraseWeight_reset_bound`):**
Whenever `∀ i, k i ≤ 1` and some reset `r ∈ (s, t]` has `k r ≤ ε`,
`clippedEraseWeight k s t ≤ max (max ε (1 / 1000000)) (Real.exp (-30))`. -/
theorem clippedEraseWeight_reset_bound {k : ℕ → ℝ} {s r t : ℕ} {ε : ℝ}
    (hk1 : ∀ i, k i ≤ 1) (hsr : s < r) (hrt : r ≤ t) (hkr : k r ≤ ε) :
    clippedEraseWeight k s t ≤ max (max ε (1 / 1000000 : ℝ)) (Real.exp (-30)) := by
  have hlog_nonpos : ∀ i, Real.log (max (k i) (1 / 1000000 : ℝ)) ≤ 0 := fun i =>
    Real.log_nonpos (by positivity) (max_le (hk1 i) (by norm_num))
  have hr_mem : r ∈ Finset.Ioc s t := Finset.mem_Ioc.mpr ⟨hsr, hrt⟩
  have hsum_le : ∑ i ∈ Finset.Ioc s t, Real.log (max (k i) (1 / 1000000 : ℝ)) ≤
      Real.log (max (k r) (1 / 1000000 : ℝ)) := by
    have hsplit := Finset.add_sum_erase (Finset.Ioc s t)
      (fun i => Real.log (max (k i) (1 / 1000000 : ℝ))) hr_mem
    have hrest : ∑ i ∈ (Finset.Ioc s t).erase r, Real.log (max (k i) (1 / 1000000 : ℝ)) ≤ 0 :=
      Finset.sum_nonpos fun i _ => hlog_nonpos i
    linarith
  have hmin_le : min 0 (∑ i ∈ Finset.Ioc s t, Real.log (max (k i) (1 / 1000000 : ℝ))) ≤
      Real.log (max ε (1 / 1000000 : ℝ)) := by
    calc min 0 (∑ i ∈ Finset.Ioc s t, Real.log (max (k i) (1 / 1000000 : ℝ)))
        ≤ ∑ i ∈ Finset.Ioc s t, Real.log (max (k i) (1 / 1000000 : ℝ)) := min_le_right _ _
      _ ≤ Real.log (max (k r) (1 / 1000000 : ℝ)) := hsum_le
      _ ≤ Real.log (max ε (1 / 1000000 : ℝ)) :=
          Real.log_le_log (by positivity) (max_le_max_right _ hkr)
  unfold clippedEraseWeight
  by_cases hcmp : (-30 : ℝ) ≤ min 0 (∑ i ∈ Finset.Ioc s t, Real.log (max (k i) (1 / 1000000 : ℝ)))
  · rw [max_eq_right hcmp]
    calc Real.exp (min 0 _)
        ≤ Real.exp (Real.log (max ε (1 / 1000000 : ℝ))) := Real.exp_le_exp.mpr hmin_le
      _ = max ε (1 / 1000000 : ℝ) := Real.exp_log (by positivity)
      _ ≤ max (max ε (1 / 1000000 : ℝ)) (Real.exp (-30)) := le_max_left _ _
  · rw [max_eq_left (le_of_not_ge hcmp)]
    exact le_max_right _ _

/-- **Routed finite-sigmoid counterexample to unclipped `< ε` on the Python implementation:**
On the all-zeros sequence at `t = 2`, `last2Spec` routes singleton successor slot `s = 1`, and
with finite sigmoid bias `b_k = -log 99999999` (`k_i = σ(b_k) = 10^-8`), the clamped
implementation gives `(1/3) * clippedEraseWeight k 1 2 = 10^-6 / 3 > 10^-8`! -/
theorem v64_clipped_erasure_counterexample :
    let ids : ℕ → ℕ := fun _ => 0
    let k : ℕ → ℝ := fun _ => sigmoid (-Real.log 99999999)
    last2Spec ids 2 = (some 1, none) ∧
    (∀ i, k i = (1 : ℝ) / 100000000) ∧
    (1 / 3 : ℝ) * clippedEraseWeight k 1 2 > (1 : ℝ) / 100000000 := by
  dsimp only
  have hsig : sigmoid (-Real.log 99999999) = (1 : ℝ) / 100000000 := by
    unfold sigmoid
    rw [neg_neg, Real.exp_log (by norm_num)]
    norm_num
  have hsp : last2Spec (fun _ : ℕ => (0 : ℕ)) 2 = (some 1, none) := by
    apply Prod.ext
    · rw [last2Spec_fst_eq_some_iff]
      refine ⟨0, rfl, by omega, rfl, fun p hp _ => by omega⟩
    · cases h2 : (last2Spec (fun _ : ℕ => (0 : ℕ)) 2).2 with
      | none => rfl
      | some s2 =>
        rcases (last2Spec_snd_eq_some_iff _ _ _).mp h2 with ⟨p1, p2, _, hlt, hp1, _⟩
        omega
  refine ⟨hsp, fun _ => hsig, ?_⟩
  unfold clippedEraseWeight
  have hIoc : Finset.Ioc 1 2 = {2} := by decide
  rw [hIoc, Finset.sum_singleton, hsig]
  have hmax : max ((1 : ℝ) / 100000000) (1 / 1000000 : ℝ) = (1 / 1000000 : ℝ) := by
    apply max_eq_right; norm_num
  rw [hmax]
  have hlog_neg : Real.log (1 / 1000000 : ℝ) ≤ 0 := Real.log_nonpos (by norm_num) (by norm_num)
  rw [min_eq_right hlog_neg]
  have hlog_gt : (-30 : ℝ) ≤ Real.log (1 / 1000000 : ℝ) := by
    rw [← Real.exp_le_exp, Real.exp_log (by norm_num)]
    have h3 : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
    have hpow : (2 : ℝ) ^ (30 : ℕ) ≤ Real.exp 30 := by
      calc (2 : ℝ) ^ (30 : ℕ) ≤ (Real.exp 1) ^ (30 : ℕ) :=
            pow_le_pow_left₀ (by norm_num) h3 30
        _ = Real.exp ((30 : ℕ) * (1 : ℝ)) := (Real.exp_nat_mul 1 30).symm
        _ = Real.exp 30 := by norm_num
    have hexp_neg : Real.exp (-30) = (Real.exp 30)⁻¹ := Real.exp_neg 30
    rw [hexp_neg]
    have hpos : (0 : ℝ) < Real.exp 30 := Real.exp_pos 30
    rw [inv_le_comm₀ hpos (by norm_num)]
    norm_num at hpow ⊢
    linarith
  rw [max_eq_right hlog_gt, Real.exp_log (by norm_num)]
  norm_num

/-- Faithful `v6.4` predecessor dot-product scorer (`models_chord_v62.py:332–337`):
returns `0` whenever `s < 2` or `t = 0` (`F.pad(x[:, :-1], (0, 0, 1, 0))` + `masked_fill(s < 2, 0)`). -/
def v64PredecessorScore {d : ℕ} (X : ℕ → Fin d → ℝ) (t s : ℕ) : ℝ :=
  if 1 ≤ t ∧ 2 ≤ s then
    (∑ i : Fin d, X (t - 1) i * X (s - 2) i) / √(d : ℝ)
  else 0

/-- Faithful `v6.4` raw selector + clipped retention slot weights `(w₁, w₂)` for 0, 1, or 2 slots
(`models_chord_v62.py:339–341`). -/
def v64SlotWeights {d : ℕ} (X : ℕ → Fin d → ℝ) (k : ℕ → ℝ) (t : ℕ)
    (slots : Option ℕ × Option ℕ) : ℝ × ℝ :=
  match slots with
  | (none, _) => (0, 0)
  | (some s₁, none) => (clippedEraseWeight k s₁ t, 0)
  | (some s₁, some s₂) =>
    let p := sigmoid (v64PredecessorScore X t s₁ - v64PredecessorScore X t s₂)
    (p * clippedEraseWeight k s₁ t, (1 - p) * clippedEraseWeight k s₂ t)

/-- Faithful `v6.4` outer read gate `g(X_t) = σ(w_r^T X_t + b_r)` (`models_chord_v62.py:348`). -/
def v64ReadGate {d : ℕ} (w_r : Fin d → ℝ) (b_r : ℝ) (X_t : Fin d → ℝ) : ℝ :=
  sigmoid ((∑ i : Fin d, w_r i * X_t i) + b_r)

/-- Faithful `v6.4` mixer pointer output `g(X_t) * (w₁ X_{s₁} + w₂ X_{s₂})`
(`models_chord_v62.py:343–348`). -/
def v64MixerPointer {d : ℕ} (w_r : Fin d → ℝ) (b_r : ℝ) (X : ℕ → Fin d → ℝ) (k : ℕ → ℝ)
    (t : ℕ) (slots : Option ℕ × Option ℕ) : Fin d → ℝ :=
  let g := v64ReadGate w_r b_r (X t)
  let (w₁, w₂) := v64SlotWeights X k t slots
  match slots with
  | (none, _) => fun _ => 0
  | (some s₁, none) => fun i => g * (w₁ * X s₁ i)
  | (some s₁, some s₂) => fun i => g * (w₁ * X s₁ i + w₂ * X s₂ i)

/-- **Faithful 0/1/2-slot `v6.4` pointer weight & mixer output cases (`v64_pointer_weights_cases`):**
Exact weights and outer-gated `v64MixerPointer` outputs for empty, singleton, and 2-slot plans
including `s < 2` and `t = 0` missing-context masks, clipped retention, and `v64ReadGate`. -/
theorem v64_pointer_weights_cases {d : ℕ} (w_r : Fin d → ℝ) (b_r : ℝ)
    (X : ℕ → Fin d → ℝ) (k : ℕ → ℝ) (t s₁ s₂ : ℕ) :
    v64SlotWeights X k t (none, none) = (0, 0) ∧
    v64SlotWeights X k t (some s₁, none) = (clippedEraseWeight k s₁ t, 0) ∧
    (let p := sigmoid (v64PredecessorScore X t s₁ - v64PredecessorScore X t s₂);
      v64SlotWeights X k t (some s₁, some s₂) =
        (p * clippedEraseWeight k s₁ t, (1 - p) * clippedEraseWeight k s₂ t)) ∧
    v64MixerPointer w_r b_r X k t (none, none) = (fun _ => 0) ∧
    v64MixerPointer w_r b_r X k t (some s₁, none) =
      (fun i => v64ReadGate w_r b_r (X t) * (clippedEraseWeight k s₁ t * X s₁ i)) ∧
    (let p := sigmoid (v64PredecessorScore X t s₁ - v64PredecessorScore X t s₂);
      v64MixerPointer w_r b_r X k t (some s₁, some s₂) =
        fun i => v64ReadGate w_r b_r (X t) *
          (p * clippedEraseWeight k s₁ t * X s₁ i +
           (1 - p) * clippedEraseWeight k s₂ t * X s₂ i)) ∧
    (s₁ < 2 → v64PredecessorScore X t s₁ = 0) ∧
    (t = 0 → v64PredecessorScore X t s₁ = 0) := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · intro hs; unfold v64PredecessorScore; simp [show ¬(2 ≤ s₁) by omega]
  · intro ht; unfold v64PredecessorScore; simp [ht]

/-- **Outer read-gate invariance under candidate substitution (`v64_readGate_candidate_substitution_invariant`):**
Holding query state `X_t` fixed, the outer read gate `v64ReadGate w_r b_r (X t)` depends ONLY on
`X_t` and is unaffected by substituting any candidate slots or candidate states (note: a deeper
contextualized `X_t` can still carry indirect history information). -/
theorem v64_readGate_candidate_substitution_invariant {d : ℕ} (w_r : Fin d → ℝ) (b_r : ℝ)
    (X₁ X₂ : ℕ → Fin d → ℝ) (t : ℕ) (hXt : X₁ t = X₂ t) :
    v64ReadGate w_r b_r (X₁ t) = v64ReadGate w_r b_r (X₂ t) := by
  rw [hXt]

/-- **Outer-gated 2-slot equal-retention total mass identity (`v64_readGate_candidate_blind`):**
On a 2-slot plan with equal candidate retention `E₁ = E₂`, the outer-gated total mixer
coefficient mass equals `g(X_t) * E₁` independently of both predecessor match scores. -/
theorem v64_readGate_candidate_blind {d : ℕ} (w_r : Fin d → ℝ) (b_r : ℝ)
    (X : ℕ → Fin d → ℝ) (k : ℕ → ℝ) (t s₁ s₂ : ℕ)
    (hE : clippedEraseWeight k s₁ t = clippedEraseWeight k s₂ t) :
    let g := v64ReadGate w_r b_r (X t)
    let w := v64SlotWeights X k t (some s₁, some s₂)
    g * (w.1 + w.2) = g * clippedEraseWeight k s₁ t := by
  dsimp only [v64SlotWeights]
  rw [← hE]
  ring

/-- **Common score shift invariance of the `v6.4` selector (`v64_selector_shift_invariant`):**
Adding ANY common additive shift `δ` to candidate scores `(a₁, a₂) ↦ (a₁ + δ, a₂ + δ)`
(e.g. both candidates dropping by `-100`) leaves `v6.4`'s selector weights identically
unchanged! -/
theorem v64_selector_shift_invariant (a₁ a₂ δ : ℝ) :
    sigmoid ((a₁ + δ) - (a₂ + δ)) = sigmoid (a₁ - a₂) ∧
    1 - sigmoid ((a₁ + δ) - (a₂ + δ)) = 1 - sigmoid (a₁ - a₂) ∧
    sigmoid (a₁ - a₂) + (1 - sigmoid (a₁ - a₂)) = 1 := by
  have h : (a₁ + δ) - (a₂ + δ) = a₁ - a₂ := by ring
  rw [h]
  exact ⟨rfl, rfl, by ring⟩

/-- `v6.4` Layer-0 terminal `copy_boost` (`models_chord_v64.py:769–779`) taking supplied
effective normalized quantized embeddings `E0` and retention sequence `k0` (constrained to be
token-determined and finite-sigmoid via `ImplementationDerived`), count-dependent scalar
`boost[c - 1]`, factor `4`, vocabulary scatter, and NO outer read gate. -/
def v64CopyBoost {V d : ℕ} (E0 : ℕ → Fin d → ℝ) (k0 : ℕ → ℝ) (boost : Fin 2 → ℝ)
    (ids : ℕ → ℕ) (t : ℕ) (v : Fin V) : ℝ :=
  let slots := last2Spec ids t
  let (w₁, w₂) := v64SlotWeights E0 k0 t slots
  match slots with
  | (none, _) => 0
  | (some s₁, none) =>
    4 * boost ⟨0, by decide⟩ * (if ids s₁ = v.val then w₁ else 0)
  | (some s₁, some s₂) =>
    4 * boost ⟨1, by decide⟩ *
      ((if ids s₁ = v.val then w₁ else 0) + (if ids s₂ = v.val then w₂ else 0))

/-- **Exact `v6.4` Layer-0 `copy_boost` expansion (`v64_copyBoost_exact`):**
Expands all 3 slot counts (`0`, `1`, `2`) explicitly showing count-dependent `4 * boost[c - 1]`,
token scatter, and zero dependence on terminal state `H` or outer read gate (for supplied
effective embeddings `E0` and retention `k0`). -/
theorem v64_copyBoost_exact {V d : ℕ} (E0 : ℕ → Fin d → ℝ) (k0 : ℕ → ℝ) (boost : Fin 2 → ℝ)
    (ids : ℕ → ℕ) (t : ℕ) (v : Fin V) :
    (last2Spec ids t = (none, none) → v64CopyBoost E0 k0 boost ids t v = 0) ∧
    (∀ s₁, last2Spec ids t = (some s₁, none) →
      v64CopyBoost E0 k0 boost ids t v =
        4 * boost ⟨0, by decide⟩ * (if ids s₁ = v.val then clippedEraseWeight k0 s₁ t else 0)) ∧
    (∀ s₁ s₂, last2Spec ids t = (some s₁, some s₂) →
      let p := sigmoid (v64PredecessorScore E0 t s₁ - v64PredecessorScore E0 t s₂)
      v64CopyBoost E0 k0 boost ids t v =
        4 * boost ⟨1, by decide⟩ *
          ((if ids s₁ = v.val then p * clippedEraseWeight k0 s₁ t else 0) +
           (if ids s₂ = v.val then (1 - p) * clippedEraseWeight k0 s₂ t else 0))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro h; unfold v64CopyBoost; rw [h]
  · intro s₁ h; unfold v64CopyBoost; rw [h]; rfl
  · intro s₁ s₂ h; unfold v64CopyBoost; rw [h]; rfl

/-- **Token eviction implies zero `v6.4` target bonus (`v64_eviction_zero_target_bonus`):**
Whenever the target token `y.val` does NOT equal `ids s` for any slot `s` returned by
`v64UnigramCandidates ids t`, `v64CopyBoost` adds identically `0` to logit `y`. -/
theorem v64_eviction_zero_target_bonus {V d : ℕ} (E0 : ℕ → Fin d → ℝ) (k0 : ℕ → ℝ)
    (boost : Fin 2 → ℝ) (ids : ℕ → ℕ) (t : ℕ) (y : Fin V)
    (hmiss : ∀ s ∈ v64UnigramCandidates ids t, ids s ≠ y.val) :
    v64CopyBoost E0 k0 boost ids t y = 0 := by
  unfold v64CopyBoost
  unfold v64UnigramCandidates at hmiss
  rcases hsp : last2Spec ids t with ⟨o1, o2⟩
  rw [hsp] at hmiss
  cases o1 with
  | none => rfl
  | some s₁ =>
    cases o2 with
    | none =>
      have hne1 : ids s₁ ≠ y.val := hmiss s₁ (by simp)
      simp [hne1]
    | some s₂ =>
      have hne1 : ids s₁ ≠ y.val := hmiss s₁ (by simp)
      have hne2 : ids s₂ ≠ y.val := hmiss s₂ (by simp)
      simp [hne1, hne2]

end V64FaithfulModel

/-! ### Section 4: Faithful `Chord v6.5` Masked Null Softmax & Shared-Forward Prediction Separation -/

section V65MaskedNullAndForwardSeparation

/-- Denominator `Z = 1 + exp(a₁) + exp(a₂)` of the 2-slot null softmax `(0, a₁, a₂)`. -/
def nullSoftmax3Denom (a₁ a₂ : ℝ) : ℝ :=
  1 + Real.exp a₁ + Real.exp a₂

/-- 2-slot null softmax `(π₀, π₁, π₂) = softmax(0, a₁, a₂)`. -/
def nullSoftmax3 (a₁ a₂ : ℝ) : ℝ × ℝ × ℝ :=
  let Z := nullSoftmax3Denom a₁ a₂
  (1 / Z, Real.exp a₁ / Z, Real.exp a₂ / Z)

/-- **Exact 0/1/2-slot masked null softmax (`maskedNullSoftmax`, Astra §3.1B):**
- `c = 0`: `(1, 0, 0)`
- `c = 1` (slot 1 valid): `(1 - σ(a₁), σ(a₁), 0)`
- `c = 2`: `softmax(0, a₁, a₂)`. -/
def maskedNullSoftmax : Option ℝ → Option ℝ → ℝ × ℝ × ℝ
  | none, none => (1, 0, 0)
  | some a₁, none => (1 - sigmoid a₁, sigmoid a₁, 0)
  | none, some a₂ => (1 - sigmoid a₂, 0, sigmoid a₂)
  | some a₁, some a₂ => nullSoftmax3 a₁ a₂

theorem sigmoid_pos (x : ℝ) : 0 < sigmoid x := by
  unfold sigmoid
  positivity

theorem sigmoid_lt_one (x : ℝ) : sigmoid x < 1 := by
  unfold sigmoid
  rw [div_lt_one (by positivity)]
  linarith [Real.exp_pos (-x)]

theorem sigmoid_eq_exp_div (x : ℝ) : sigmoid x = Real.exp x / (1 + Real.exp x) := by
  unfold sigmoid
  have h1 : 0 < 1 + Real.exp (-x) := by positivity
  have h2 : 0 < 1 + Real.exp x := by positivity
  rw [div_eq_div_iff h1.ne' h2.ne']
  have hmul : Real.exp x * Real.exp (-x) = 1 := by rw [← Real.exp_add]; simp
  nlinarith

theorem one_sub_sigmoid_eq (x : ℝ) : 1 - sigmoid x = 1 / (1 + Real.exp x) := by
  rw [sigmoid_eq_exp_div]
  have h2 : 0 < 1 + Real.exp x := by positivity
  field_simp [h2.ne']
  ring

theorem nullSoftmax3_wellformed (a₁ a₂ : ℝ) :
    0 < nullSoftmax3Denom a₁ a₂ ∧
    0 < (nullSoftmax3 a₁ a₂).1 ∧
    0 < (nullSoftmax3 a₁ a₂).2.1 ∧
    0 < (nullSoftmax3 a₁ a₂).2.2 ∧
    (nullSoftmax3 a₁ a₂).1 + (nullSoftmax3 a₁ a₂).2.1 + (nullSoftmax3 a₁ a₂).2.2 = 1 := by
  unfold nullSoftmax3 nullSoftmax3Denom
  have hZ : 0 < 1 + Real.exp a₁ + Real.exp a₂ := by positivity
  refine ⟨hZ, by positivity, by positivity, by positivity, ?_⟩
  field_simp [hZ.ne']

/-- **Exact 0/1/2-slot masked null-softmax cases (`v65_maskedNull_cases`):**
Verifies exact distributions, simplex sum `= 1`, strict null positivity `π₀ > 0`, and
non-negativity across all valid-slot masks `c ∈ {0, 1, 2}`. -/
theorem v65_maskedNull_cases (o₁ o₂ : Option ℝ) :
    let π := maskedNullSoftmax o₁ o₂
    0 < π.1 ∧ 0 ≤ π.2.1 ∧ 0 ≤ π.2.2 ∧ π.1 + π.2.1 + π.2.2 = 1 ∧
    (o₁ = none → π.2.1 = 0) ∧ (o₂ = none → π.2.2 = 0) := by
  cases o₁ with
  | none =>
    cases o₂ with
    | none =>
      dsimp only [maskedNullSoftmax]
      exact ⟨by norm_num, le_rfl, le_rfl, by ring, fun _ => rfl, fun _ => rfl⟩
    | some a₂ =>
      dsimp only [maskedNullSoftmax]
      have h0 := sigmoid_pos a₂
      have h1 := sigmoid_lt_one a₂
      exact ⟨by linarith, le_rfl, h0.le, by ring, fun _ => rfl, fun h => by cases h⟩
  | some a₁ =>
    cases o₂ with
    | none =>
      dsimp only [maskedNullSoftmax]
      have h0 := sigmoid_pos a₁
      have h1 := sigmoid_lt_one a₁
      exact ⟨by linarith, h0.le, le_rfl, by ring, (fun h => by cases h), (fun _ => rfl)⟩
    | some a₂ =>
      dsimp only [maskedNullSoftmax]
      have hw := nullSoftmax3_wellformed a₁ a₂
      exact ⟨hw.2.1, hw.2.2.1.le, hw.2.2.2.1.le, hw.2.2.2.2,
        (fun h => by cases h), (fun h => by cases h)⟩

/-- **Common score shift strictly increases total copy mass and strictly decreases null mass
(`v65_copy_mass_strictly_increases`):**
Contrasting with `v64_selector_shift_invariant` (which leaves `v6.4`'s relative 2-slot selector
unchanged): for ANY nonempty plan (`c = 1` or `c = 2`) and ANY `δ > 0`, shifting candidate
scores by `+δ` STRICTLY increases total valid copy mass `π₁ + π₂` and STRICTLY decreases null
mass `π₀`. -/
theorem v65_copy_mass_strictly_increases {δ : ℝ} (hδ : 0 < δ) (a₁ a₂ : ℝ) :
    ((maskedNullSoftmax (some a₁) none).2.1 <
      (maskedNullSoftmax (some (a₁ + δ)) none).2.1) ∧
    ((maskedNullSoftmax (some (a₁ + δ)) none).1 <
      (maskedNullSoftmax (some a₁) none).1) ∧
    ((maskedNullSoftmax (some a₁) (some a₂)).2.1 + (maskedNullSoftmax (some a₁) (some a₂)).2.2 <
      (maskedNullSoftmax (some (a₁ + δ)) (some (a₂ + δ))).2.1 +
        (maskedNullSoftmax (some (a₁ + δ)) (some (a₂ + δ))).2.2) ∧
    ((maskedNullSoftmax (some (a₁ + δ)) (some (a₂ + δ))).1 <
      (maskedNullSoftmax (some a₁) (some a₂)).1) := by
  have h1 : (maskedNullSoftmax (some a₁) none).2.1 <
      (maskedNullSoftmax (some (a₁ + δ)) none).2.1 := by
    simp only [maskedNullSoftmax]
    rw [sigmoid_eq_exp_div, sigmoid_eq_exp_div]
    have hlt : Real.exp a₁ < Real.exp (a₁ + δ) := Real.exp_lt_exp.mpr (by linarith)
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    nlinarith
  have hnull2 : (nullSoftmax3 (a₁ + δ) (a₂ + δ)).1 < (nullSoftmax3 a₁ a₂).1 := by
    unfold nullSoftmax3 nullSoftmax3Denom
    dsimp only
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    have he1 : Real.exp a₁ < Real.exp (a₁ + δ) := Real.exp_lt_exp.mpr (by linarith)
    have he2 : Real.exp a₂ < Real.exp (a₂ + δ) := Real.exp_lt_exp.mpr (by linarith)
    linarith
  have hw1 := nullSoftmax3_wellformed a₁ a₂
  have hw2 := nullSoftmax3_wellformed (a₁ + δ) (a₂ + δ)
  refine ⟨h1, ?_, ?_, hnull2⟩
  · simp only [maskedNullSoftmax] at h1 ⊢
    linarith
  · simp only [maskedNullSoftmax]
    linarith [hw1.2.2.2.2, hw2.2.2.2.2]

/-- **Exact iff singleton (`c = 1`) acceptance and rejection thresholds
(`v65_singleton_accepts_rejects`):**
For every `0 < ε < 1`:
- `π₁ < ε ↔ a₁ < log(ε / (1 - ε))` (bad-singleton rejection),
- `1 - ε < π₁ ↔ log((1 - ε) / ε) < a₁` (MQAR singleton acceptance),
contrasting directly with `v6.4`'s forced singleton weight `1`. -/
theorem v65_singleton_accepts_rejects {a₁ ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < 1) :
    ((maskedNullSoftmax (some a₁) none).2.1 < ε ↔ a₁ < Real.log (ε / (1 - ε))) ∧
    (1 - ε < (maskedNullSoftmax (some a₁) none).2.1 ↔ Real.log ((1 - ε) / ε) < a₁) := by
  simp only [maskedNullSoftmax]
  have h1me : 0 < 1 - ε := by linarith
  have hden : 0 < 1 + Real.exp a₁ := by positivity
  constructor
  · rw [sigmoid_eq_exp_div, div_lt_iff₀ hden]
    conv_rhs => rw [← Real.exp_lt_exp, Real.exp_log (div_pos hε0 h1me), lt_div_iff₀ h1me]
    constructor <;> intro h <;> nlinarith
  · rw [sigmoid_eq_exp_div, lt_div_iff₀ hden]
    conv_rhs => rw [← Real.exp_lt_exp, Real.exp_log (div_pos h1me hε0), div_lt_iff₀ hε0]
    constructor <;> intro h <;> nlinarith

/-- **2-slot strict rejection of bad candidates (`v65_nullSoftmax3_rejects_bad`):** -/
theorem v65_nullSoftmax3_rejects_bad {a₁ a₂ ε : ℝ} (hε : 0 < ε)
    (ha₁ : a₁ ≤ Real.log (ε / 2)) (ha₂ : a₂ ≤ Real.log (ε / 2)) :
    (nullSoftmax3 a₁ a₂).2.1 + (nullSoftmax3 a₁ a₂).2.2 < ε ∧
    1 - ε < (nullSoftmax3 a₁ a₂).1 := by
  have he1 : Real.exp a₁ ≤ ε / 2 := by
    calc Real.exp a₁ ≤ Real.exp (Real.log (ε / 2)) := Real.exp_le_exp.mpr ha₁
      _ = ε / 2 := Real.exp_log (by linarith)
  have he2 : Real.exp a₂ ≤ ε / 2 := by
    calc Real.exp a₂ ≤ Real.exp (Real.log (ε / 2)) := Real.exp_le_exp.mpr ha₂
      _ = ε / 2 := Real.exp_log (by linarith)
  have hZ : 0 < nullSoftmax3Denom a₁ a₂ := (nullSoftmax3_wellformed a₁ a₂).1
  have hcopy_lt : (nullSoftmax3 a₁ a₂).2.1 + (nullSoftmax3 a₁ a₂).2.2 < ε := by
    unfold nullSoftmax3
    dsimp only
    rw [← add_div, div_lt_iff₀ hZ]
    unfold nullSoftmax3Denom
    nlinarith [Real.exp_pos a₁, Real.exp_pos a₂]
  have hsum := (nullSoftmax3_wellformed a₁ a₂).2.2.2.2
  exact ⟨hcopy_lt, by linarith⟩

/-- **2-slot strict acceptance of confident matches (`v65_nullSoftmax3_accepts_confident`):** -/
theorem v65_nullSoftmax3_accepts_confident {a₁ a₂ ε : ℝ}
    (hε0 : 0 < ε) (hε1 : ε < 1)
    (ha₁ : Real.log (2 / ε) ≤ a₁) (hgap : Real.log (2 / ε) ≤ a₁ - a₂) :
    1 - ε < (nullSoftmax3 a₁ a₂).2.1 := by
  have h2e : 0 < 2 / ε := div_pos (by norm_num) hε0
  have he1 : 2 / ε ≤ Real.exp a₁ := by
    calc 2 / ε = Real.exp (Real.log (2 / ε)) := (Real.exp_log h2e).symm
      _ ≤ Real.exp a₁ := Real.exp_le_exp.mpr ha₁
  have hratio : 2 / ε ≤ Real.exp (a₁ - a₂) := by
    calc 2 / ε = Real.exp (Real.log (2 / ε)) := (Real.exp_log h2e).symm
      _ ≤ Real.exp (a₁ - a₂) := Real.exp_le_exp.mpr hgap
  have h2_mul : (2 / ε) * Real.exp a₂ ≤ Real.exp a₁ := by
    rw [Real.exp_sub] at hratio
    exact (le_div_iff₀ (Real.exp_pos a₂)).mp hratio
  have hZ : 0 < nullSoftmax3Denom a₁ a₂ := (nullSoftmax3_wellformed a₁ a₂).1
  unfold nullSoftmax3
  dsimp only
  rw [lt_div_iff₀ hZ]
  unfold nullSoftmax3Denom
  have h1 : 1 ≤ (ε / 2) * Real.exp a₁ := by
    have := mul_le_mul_of_nonneg_left he1 (show (0 : ℝ) ≤ ε / 2 by linarith)
    have hsimp : (ε / 2) * (2 / ε) = 1 := by field_simp [hε0.ne']
    linarith
  have h2 : Real.exp a₂ ≤ (ε / 2) * Real.exp a₁ := by
    have := mul_le_mul_of_nonneg_left h2_mul (show (0 : ℝ) ≤ ε / 2 by linarith)
    have hsimp : (ε / 2) * ((2 / ε) * Real.exp a₂) = Real.exp a₂ := by field_simp [hε0.ne']
    linarith
  have h1me : 0 < 1 - ε := by linarith
  nlinarith [Real.exp_pos a₁, Real.exp_pos a₂]

/-- **Implementation-faithful clipped erasure attenuation for distinct candidate slots
(`v65_clipped_erasure_bound`):**
Because `w_i = π_i * clippedEraseWeight k s_i t` is NOT renormalized after erasure, each
slot `s_i` with a reset `k r_i ≤ ε` in `(s_i, t]` obeys `w_i ≤ max (max ε 10^-6) (exp (-30))`! -/
theorem v65_clipped_erasure_bound {o₁ o₂ : Option ℝ} {k : ℕ → ℝ} {s₁ s₂ r₁ r₂ t : ℕ} {ε : ℝ}
    (hk1 : ∀ i, k i ≤ 1)
    (hr₁ : s₁ < r₁ ∧ r₁ ≤ t ∧ k r₁ ≤ ε)
    (hr₂ : s₂ < r₂ ∧ r₂ ≤ t ∧ k r₂ ≤ ε) :
    let π := maskedNullSoftmax o₁ o₂
    π.2.1 * clippedEraseWeight k s₁ t ≤ max (max ε (1 / 1000000 : ℝ)) (Real.exp (-30)) ∧
    π.2.2 * clippedEraseWeight k s₂ t ≤ max (max ε (1 / 1000000 : ℝ)) (Real.exp (-30)) := by
  have hw := v65_maskedNull_cases o₁ o₂
  have hπ1_le : (maskedNullSoftmax o₁ o₂).2.1 ≤ 1 := by linarith [hw.1, hw.2.2.1, hw.2.2.2.1]
  have hπ2_le : (maskedNullSoftmax o₁ o₂).2.2 ≤ 1 := by linarith [hw.1, hw.2.1, hw.2.2.2.1]
  have he1_nn : 0 ≤ clippedEraseWeight k s₁ t :=
    le_trans (Real.exp_pos _).le (clippedEraseWeight_bounds k s₁ t).1
  have he2_nn : 0 ≤ clippedEraseWeight k s₂ t :=
    le_trans (Real.exp_pos _).le (clippedEraseWeight_bounds k s₂ t).1
  have he1 := clippedEraseWeight_reset_bound hk1 hr₁.1 hr₁.2.1 hr₁.2.2
  have he2 := clippedEraseWeight_reset_bound hk1 hr₂.1 hr₂.2.1 hr₂.2.2
  exact ⟨le_trans (mul_le_of_le_one_left he1_nn hπ1_le) he1,
    le_trans (mul_le_of_le_one_left he2_nn hπ2_le) he2⟩

/-- Exact `Chord v6.5` candidate score `a_{ts} = w_r^T H_t + B[m - 1, c - 1] + ρ_{ts}`
(Astra §3.1B), with learned `3 × 2` table `B : Fin 3 → Fin 2 → ℝ` and zero-guarded
contextual agreement `ρ_{ts} = ⟨H_{t - m}, H_{s - 1 - m}⟩ / d`. -/
def v65ContextualScore {d : ℕ} (w_r : Fin d → ℝ) (B : Fin 3 → Fin 2 → ℝ)
    (H : ℕ → Fin d → ℝ) (t : ℕ) (c : Fin 2) (cand : SuffixCandidate) : ℝ :=
  let mIdx : Fin 3 := ⟨min (cand.matchLen - 1) 2, by omega⟩
  (∑ i : Fin d, w_r i * H t i) + B mIdx c +
    if cand.matchLen ≤ t ∧ cand.matchLen + 1 ≤ cand.slot then
      (∑ i : Fin d, H (t - cand.matchLen) i * H (cand.slot - 1 - cand.matchLen) i) / (d : ℝ)
    else 0

/-- Exact `Chord v6.5` deep terminal contextual copy weights `(w₁, w₂)` from `suffixBackoffSpec`. -/
def v65SlotWeights {d : ℕ} (w_r : Fin d → ℝ) (B : Fin 3 → Fin 2 → ℝ)
    (H : ℕ → Fin d → ℝ) (k : ℕ → ℝ) (t : ℕ)
    (plan : Option SuffixCandidate × Option SuffixCandidate) : ℝ × ℝ :=
  match plan with
  | (none, _) => (0, 0)
  | (some c₁, none) =>
    let a₁ := v65ContextualScore w_r B H t ⟨0, by decide⟩ c₁
    let π := maskedNullSoftmax (some a₁) none
    (π.2.1 * clippedEraseWeight k c₁.slot t, 0)
  | (some c₁, some c₂) =>
    let a₁ := v65ContextualScore w_r B H t ⟨1, by decide⟩ c₁
    let a₂ := v65ContextualScore w_r B H t ⟨1, by decide⟩ c₂
    let π := maskedNullSoftmax (some a₁) (some a₂)
    (π.2.1 * clippedEraseWeight k c₁.slot t, π.2.2 * clippedEraseWeight k c₂.slot t)

/-- Exact `Chord v6.5` mixer pointer replacement `P_t = ∑_s w_{ts} X_s` (Astra §3.1B):
uses candidate-conditioned masked null softmax `v65SlotWeights` with NO separate candidate-blind
outer gate. -/
def v65MixerPointer {d : ℕ} (w_r : Fin d → ℝ) (B : Fin 3 → Fin 2 → ℝ)
    (X : ℕ → Fin d → ℝ) (k : ℕ → ℝ) (t : ℕ)
    (plan : Option SuffixCandidate × Option SuffixCandidate) : Fin d → ℝ :=
  let (w₁, w₂) := v65SlotWeights w_r B X k t plan
  match plan with
  | (none, _) => fun _ => 0
  | (some c₁, none) => fun i => w₁ * X c₁.slot i
  | (some c₁, some c₂) => fun i => w₁ * X c₁.slot i + w₂ * X c₂.slot i

/-- Exact `Chord v6.5` deep terminal contextual vocabulary copy bonus `γ * Σ w_s e_{z_s}`
(operating on terminal normalized state `H`, replacing Layer-0 `copy_boost`). -/
def v65DeepBonus {V d : ℕ} (w_r : Fin d → ℝ) (B : Fin 3 → Fin 2 → ℝ) (γ : ℝ)
    (H : ℕ → Fin d → ℝ) (k : ℕ → ℝ) (ids : ℕ → ℕ) (t : ℕ) (v : Fin V) : ℝ :=
  let plan := suffixBackoffSpec ids t
  let (w₁, w₂) := v65SlotWeights w_r B H k t plan
  match plan with
  | (none, _) => 0
  | (some c₁, none) =>
    γ * (if ids c₁.slot = v.val then w₁ else 0)
  | (some c₁, some c₂) =>
    γ * ((if ids c₁.slot = v.val then w₁ else 0) + (if ids c₂.slot = v.val then w₂ else 0))

/-- Shared terminal-logit input bundle evaluating BOTH `forward64` and `forward65` on the same
token sequence, query position, base logits, Layer-0 effective embeddings `E0` (with Layer-0
retention `keep64`), and deep terminal states `H` (with deep retention `keep65`). -/
structure SharedForwardInput (V d : ℕ) where
  /-- Input token stream. -/
  ids : ℕ → ℕ
  /-- Query position. -/
  t : ℕ
  /-- Backbone linear-head base logits `W_head H_t`. -/
  baseLogit : Fin V → ℝ
  /-- Effective normalized quantized initial embeddings `E_0` (used by `v6.4` Layer-0 `copy_boost`). -/
  E0 : ℕ → Fin d → ℝ
  /-- Deep terminal normalized hidden states `H` (used by `v6.5` deep contextual readout). -/
  H : ℕ → Fin d → ℝ
  /-- `v6.4` Layer-0 retention gate sequence `k_{0,i} ∈ (0, 1)` derived from `E_0`. -/
  keep64 : ℕ → ℝ
  /-- `v6.5` deep terminal retention gate sequence `k_{L,i} ∈ (0, 1)` derived from `H`. -/
  keep65 : ℕ → ℝ
  /-- `v6.4` learned boost table `[c = 1, c = 2]`. -/
  boost64 : Fin 2 → ℝ
  /-- `v6.5` terminal readout scalar `γ`. -/
  γ65 : ℝ
  /-- `v6.5` terminal read-score projection `w_r`. -/
  readWeight65 : Fin d → ℝ
  /-- `v6.5` learned `3 × 2` match-order × count bias table `B[m - 1, c - 1]`. -/
  B65 : Fin 3 → Fin 2 → ℝ

/-- Effective-state implementation realizability predicate constraining `SharedForwardInput`:
- `E0` comes from a token embedding table (`E0 s = embTable (ids s)`),
- `baseLogit` comes from a linear head on terminal state `H t` (`W_head H t`),
- `keep64` comes from a finite real-valued sigmoid affine on Layer-0 `E0`
  (`models_chord_v64.py:772–774`),
- `keep65` comes from a finite real-valued sigmoid affine on deep terminal `H`.
(Scope: constrains effective normalized embeddings `E0` and terminal states `H` with distinct
layer-specific retention affines; does not model Q30 quantization rounding, RMSNorm internals,
or backbone layer weight provenance.) -/
def ImplementationDerived {V d : ℕ} (inp : SharedForwardInput V d) : Prop :=
  (∃ embTable : ℕ → Fin d → ℝ, ∀ s, inp.E0 s = embTable (inp.ids s)) ∧
  (∃ Whead : Fin V → Fin d → ℝ, ∀ v, inp.baseLogit v = ∑ i : Fin d, Whead v i * inp.H inp.t i) ∧
  (∃ (wk64 : Fin d → ℝ) (bk64 : ℝ), ∀ s, inp.keep64 s = sigmoid ((∑ i : Fin d, wk64 i * inp.E0 s i) + bk64)) ∧
  (∃ (wk65 : Fin d → ℝ) (bk65 : ℝ), ∀ s, inp.keep65 s = sigmoid ((∑ i : Fin d, wk65 i * inp.H s i) + bk65))

/-- Complete `Chord v6.4` output logits `baseLogit + v64CopyBoost` (using Layer-0 `E0, keep64`). -/
def forward64 {V d : ℕ} (inp : SharedForwardInput V d) (v : Fin V) : ℝ :=
  inp.baseLogit v + v64CopyBoost inp.E0 inp.keep64 inp.boost64 inp.ids inp.t v

/-- Complete `Chord v6.5` output logits `baseLogit + v65DeepBonus` (using deep `H, keep65`). -/
def forward65 {V d : ℕ} (inp : SharedForwardInput V d) (v : Fin V) : ℝ :=
  inp.baseLogit v + v65DeepBonus inp.readWeight65 inp.B65 inp.γ65 inp.H inp.keep65 inp.ids inp.t v

/-- **General positive base-logit margin separation (`v65_positive_base_margin_separation`):**
For ANY `SharedForwardInput V d` and target `y`, `forward65` selects `y` as its unique strict
argmax whenever every competing token's base-logit advantage is strictly below `v6.5`'s
contextual copy bonus margin `B_65(y) - B_65(v)` (and similarly `v6.4` fails whenever some
competitor `c` satisfies `baseLogit y - baseLogit c < B_64(c) - B_64(y)`). -/
theorem v65_positive_base_margin_separation {V d : ℕ} (inp : SharedForwardInput V d) (y : Fin V) :
    ((∀ v : Fin V, v ≠ y →
        inp.baseLogit v - inp.baseLogit y <
          v65DeepBonus inp.readWeight65 inp.B65 inp.γ65 inp.H inp.keep65 inp.ids inp.t y -
          v65DeepBonus inp.readWeight65 inp.B65 inp.γ65 inp.H inp.keep65 inp.ids inp.t v) →
      ∀ v : Fin V, v ≠ y → forward65 inp v < forward65 inp y) ∧
    (∀ c : Fin V,
      inp.baseLogit y - inp.baseLogit c <
        v64CopyBoost inp.E0 inp.keep64 inp.boost64 inp.ids inp.t c -
        v64CopyBoost inp.E0 inp.keep64 inp.boost64 inp.ids inp.t y →
      forward64 inp y < forward64 inp c) := by
  constructor
  · intro h v hv
    have := h v hv
    unfold forward65
    linarith
  · intro c hc
    unfold forward64
    linarith

/-- **v6.5 Fuzzy Episode Exact Retrieval Witness:**
On `fuzzyCollisionEpisode` at `t = 14`, `suffixBackoffSpec` (and `suffixBackoffMerge`)
recovers `(some ⟨3, 3⟩, some ⟨11, 2⟩)` with target `ids 3 = 10` at Rank-1! -/
theorem v65_fuzzy_episode_recovers_target :
    suffixBackoffSpec fuzzyCollisionEpisode 14 = (some ⟨3, 3⟩, some ⟨11, 2⟩) ∧
    suffixBackoffMerge fuzzyCollisionEpisode 14 = (some ⟨3, 3⟩, some ⟨11, 2⟩) ∧
    fuzzyCollisionEpisode 3 = 10 ∧
    fuzzyCollisionEpisode 11 = 12 := by
  have hsp : suffixBackoffSpec fuzzyCollisionEpisode 14 = (some ⟨3, 3⟩, some ⟨11, 2⟩) := by
    unfold suffixBackoffSpec suffixSpecCandidates insertTop2 candBetter suffixMatchLen
    decide
  exact ⟨hsp, (suffixBackoffMerge_eq_spec fuzzyCollisionEpisode 14).trans hsp, rfl, rfl⟩

/-- **Separation 1 — Finite-Sigmoid Implementation-Derived Eviction Separation on
`fuzzyCollisionEpisode` (`v64_v65_eviction_forward_separation`):**
Constructs an explicit `ImplementationDerived` `SharedForwardInput 16 2` on
`fuzzyCollisionEpisode` at `t = 14` with finite sigmoid keep gate `k_i = σ(log 9) = 9/10`
(zero saturated `keep = 1`!), comparing actual routed slots `(11, 7)` vs `(3, 11)`:
- `v6.4` assigns `0` bonus to target `10`, and `forward64 10 < forward64 12`,
- `v6.5` routes `(⟨3, 3⟩, ⟨11, 2⟩)` (`10, 12`) with `B[3] = 2, B[2] = 0`, overcoming the
  8-step retention decay `(9/10)^8` so `∀ v ≠ 10, forward65 v < forward65 10`! -/
theorem v64_v65_eviction_forward_separation :
    ∃ inp : SharedForwardInput 16 2,
      ImplementationDerived inp ∧
      inp.ids = fuzzyCollisionEpisode ∧ inp.t = 14 ∧
      (∀ s, inp.keep64 s = (9 : ℝ) / 10) ∧
      (∀ s, inp.keep65 s = (9 : ℝ) / 10) ∧
      (∀ v, inp.baseLogit v = 0) ∧
      forward64 inp ⟨10, by decide⟩ < forward64 inp ⟨12, by decide⟩ ∧
      (∀ v : Fin 16, v ≠ ⟨10, by decide⟩ →
        forward65 inp v < forward65 inp ⟨10, by decide⟩) := by
  let inp : SharedForwardInput 16 2 := {
    ids := fuzzyCollisionEpisode
    t := 14
    baseLogit := fun _ => 0
    E0 := fun _ _ => 0
    H := fun _ _ => 0
    keep64 := fun _ => (9 : ℝ) / 10
    keep65 := fun _ => (9 : ℝ) / 10
    boost64 := fun _ => 1
    γ65 := 1
    readWeight65 := fun _ => 0
    B65 := fun m _ => if m.val = 2 then 2 else 0
  }
  have hsig9 : sigmoid (Real.log 9) = (9 : ℝ) / 10 := by
    rw [sigmoid_eq_exp_div, Real.exp_log (by norm_num)]
    norm_num
  have hderiv : ImplementationDerived inp := by
    refine ⟨⟨fun _ _ => 0, fun _ => rfl⟩, ⟨fun _ _ => 0, fun _ => by simp [inp]⟩,
      ⟨fun _ => 0, Real.log 9, fun _ => by simp [inp, hsig9]⟩,
      ⟨fun _ => 0, Real.log 9, fun _ => by simp [inp, hsig9]⟩⟩
  have hlog910_neg : Real.log ((9 : ℝ) / 10) < 0 := Real.log_neg (by norm_num) (by norm_num)
  have hlog910_ge : (-1 : ℝ) / 5 ≤ Real.log ((9 : ℝ) / 10) := by
    have h1 := Real.one_sub_inv_le_log_of_pos (show (0 : ℝ) < 9 / 10 by norm_num)
    norm_num at h1 ⊢
    linarith
  have hE_eq : ∀ s, s ≤ 14 →
      clippedEraseWeight (fun _ => (9 : ℝ) / 10) s 14 =
        Real.exp (((14 - s : ℕ) : ℝ) * Real.log (9 / 10)) := by
    intro s hs
    unfold clippedEraseWeight
    have hmax : max ((9 : ℝ) / 10) (1 / 1000000 : ℝ) = 9 / 10 := max_eq_left (by norm_num)
    simp only [hmax, Finset.sum_const, Nat.card_Ioc, nsmul_eq_mul]
    have hprod_le0 : ((14 - s : ℕ) : ℝ) * Real.log (9 / 10) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg _) hlog910_neg.le
    have hprod_ge30 : (-30 : ℝ) ≤ ((14 - s : ℕ) : ℝ) * Real.log (9 / 10) := by
      have hns : ((14 - s : ℕ) : ℝ) ≤ 14 := by exact_mod_cast (show 14 - s ≤ 14 by omega)
      nlinarith
    rw [min_eq_right hprod_le0, max_eq_right hprod_ge30]
  refine ⟨inp, hderiv, rfl, rfl, fun _ => rfl, fun _ => rfl, fun _ => rfl, ?_, ?_⟩
  · -- v6.4 gives 0 to token 10 and > 0 to distractor token 12
    have h10 : forward64 inp ⟨10, by decide⟩ = 0 := by
      unfold forward64
      have hz : v64CopyBoost (V := 16) inp.E0 inp.keep64 inp.boost64 inp.ids inp.t ⟨10, by decide⟩ = 0 := by
        apply v64_eviction_zero_target_bonus
        intro s hs
        unfold v64UnigramCandidates at hs
        change s ∈ (let (s1, s2) := last2Spec fuzzyCollisionEpisode 14; [s1, s2].filterMap id) at hs
        rw [v64_fuzzy_episode_unigram_miss.1] at hs
        simp only [List.filterMap_cons, List.filterMap_nil, id_eq, List.mem_cons,
          List.not_mem_nil, or_false] at hs
        rcases hs with rfl | rfl <;> decide
      rw [hz]
      simp [inp]
    have h12 : 0 < forward64 inp ⟨12, by decide⟩ := by
      unfold forward64 v64CopyBoost v64SlotWeights
      change 0 < (0 : ℝ) + _
      rw [v64_fuzzy_episode_unigram_miss.1]
      have hid11 : fuzzyCollisionEpisode 11 = 12 := rfl
      have hid7 : fuzzyCollisionEpisode 7 ≠ 12 := by decide
      simp only [inp, hid11, hid7, ↓reduceIte, add_zero, zero_add]
      have hp : 0 < sigmoid (v64PredecessorScore (d := 2) (fun _ _ => (0 : ℝ)) 14 11 -
          v64PredecessorScore (d := 2) (fun _ _ => (0 : ℝ)) 14 7) := sigmoid_pos _
      have he : 0 < clippedEraseWeight (fun _ => (9 : ℝ) / 10) 11 14 :=
        lt_of_lt_of_le (Real.exp_pos _) (clippedEraseWeight_bounds _ _ _).1
      positivity
    linarith
  · -- v6.5 routes (⟨3, 3⟩, ⟨11, 2⟩) with B[3]=2 > B[2]=0, E_3 = (9/10)^11, E_11 = (9/10)^3
    intro v hv
    have hsp := v65_fuzzy_episode_recovers_target.1
    have ha3 : v65ContextualScore inp.readWeight65 inp.B65 inp.H 14 ⟨1, by decide⟩ ⟨3, 3⟩ = 2 := by
      unfold v65ContextualScore
      simp [inp]
    have ha11 : v65ContextualScore inp.readWeight65 inp.B65 inp.H 14 ⟨1, by decide⟩ ⟨11, 2⟩ = 0 := by
      unfold v65ContextualScore
      simp [inp]
    have hE3 : clippedEraseWeight inp.keep65 3 14 = Real.exp (11 * Real.log (9 / 10)) := by
      simpa [inp] using hE_eq 3 (by omega)
    have hE11 : clippedEraseWeight inp.keep65 11 14 = Real.exp (3 * Real.log (9 / 10)) := by
      simpa [inp] using hE_eq 11 (by omega)
    have hfwd : ∀ u : Fin 16,
        forward65 inp u =
          (if (10 : ℕ) = u.val then (nullSoftmax3 2 0).2.1 * clippedEraseWeight inp.keep65 3 14 else 0) +
          (if (12 : ℕ) = u.val then (nullSoftmax3 2 0).2.2 * clippedEraseWeight inp.keep65 11 14 else 0) := by
      intro u
      unfold forward65 v65DeepBonus v65SlotWeights
      change (0 : ℝ) + _ = _
      rw [hsp, zero_add]
      dsimp only
      have ht14 : inp.t = 14 := rfl
      rw [ht14, ha3, ha11]
      simp only [inp, maskedNullSoftmax, one_mul]
      rfl
    rw [hfwd v, hfwd ⟨10, by decide⟩]
    simp only [↓reduceIte, show (12 : ℕ) ≠ 10 by decide, add_zero]
    have hv10 : (10 : ℕ) ≠ v.val := fun heq => hv (Fin.ext heq.symm)
    simp only [hv10, ↓reduceIte, zero_add]
    have hw := nullSoftmax3_wellformed 2 0
    by_cases hv12 : (12 : ℕ) = v.val
    · simp only [hv12, ↓reduceIte]
      rw [hE3, hE11]
      unfold nullSoftmax3
      dsimp only
      rw [div_mul_eq_mul_div, div_mul_eq_mul_div]
      apply div_lt_div_of_pos_right _ hw.1
      rw [← Real.exp_add, ← Real.exp_add]
      exact Real.exp_lt_exp.mpr (by linarith)
    · simp only [hv12, ↓reduceIte]
      have he3_pos : 0 < clippedEraseWeight inp.keep65 3 14 :=
        lt_of_lt_of_le (Real.exp_pos _) (clippedEraseWeight_bounds _ _ _).1
      exact mul_pos hw.2.2.1 he3_pos

/-- Exact slot-matching fact for Astra's controlled 2-candidate episode
`A B C 10 D B C 11 A B C` at `t = 10`: BOTH `v6.4` and `v6.5` retain `{3, 7}`! -/
theorem controlledScoringEpisode_plans :
    last2Spec controlledScoringEpisode 10 = (some 7, some 3) ∧
    suffixBackoffSpec controlledScoringEpisode 10 = (some ⟨3, 3⟩, some ⟨7, 2⟩) ∧
    controlledScoringEpisode 3 = 10 ∧
    controlledScoringEpisode 7 = 11 := by
  have hdec1 : ∀ p < 9, controlledScoringEpisode p = controlledScoringEpisode 10 → p ≤ 6 := by decide
  have hdec2 : ∀ p < 6, controlledScoringEpisode p = controlledScoringEpisode 10 → p ≤ 2 := by decide
  have h1 : (last2Spec controlledScoringEpisode 10).1 = some 7 := by
    rw [last2Spec_fst_eq_some_iff]
    refine ⟨6, rfl, by omega, rfl, fun p hp hid => hdec1 p (by omega) hid⟩
  have h2 : (last2Spec controlledScoringEpisode 10).2 = some 3 := by
    rw [last2Spec_snd_eq_some_iff]
    refine ⟨6, 2, rfl, by omega, by omega, rfl, rfl,
      fun p hp hid => hdec1 p (by omega) hid,
      fun p _ hid hlt => hdec2 p hlt hid⟩
  have h65 : suffixBackoffSpec controlledScoringEpisode 10 = (some ⟨3, 3⟩, some ⟨7, 2⟩) := by
    unfold suffixBackoffSpec suffixSpecCandidates insertTop2 candBetter suffixMatchLen
    decide
  exact ⟨Prod.ext h1 h2, h65, rfl, rfl⟩

/-- **Separation 2 — Controlled Same-Candidate Scoring + Post-Erasure Threshold Theorem
(`v64_v65_same_candidates_separation`):**
On `controlledScoringEpisode` (`t = 10`, where BOTH `v6.4` and `v6.5` retain the EXACT SAME
candidates `{3, 7}`), for ANY `SharedForwardInput 16 d` with equal base logits on `{10, 11}`,
token-determined Layer-0 embeddings (`E0 s = emb (ids s)`), `boost64[1] > 0`, `γ65 > 0`, and
strict recency retention decay `E_3 < E_7`:
1. `v6.4` Layer-0 scores slots `7` and `3` identically (`ids (7 - 2) = 2 = ids (3 - 2)`), so
   `v6.4` STRICTLY favors distractor `11` over target `10`: `forward64 10 < forward64 11`;
2. `v6.5` STRICTLY favors target `10` over distractor `11` (`forward65 11 < forward65 10`)
   **IF AND ONLY IF** `a_3 - a_7 > Real.log (E_7 / E_3)`.
(See `v64_v65_same_candidates_witness` below for an explicit `ImplementationDerived` full-argmax
witness.) -/
theorem v64_v65_same_candidates_separation {d : ℕ}
    (inp : SharedForwardInput 16 d) (emb : ℕ → Fin d → ℝ)
    (hids : inp.ids = controlledScoringEpisode) (ht : inp.t = 10)
    (hbase : inp.baseLogit ⟨10, by decide⟩ = inp.baseLogit ⟨11, by decide⟩)
    (hE0 : ∀ s, inp.E0 s = emb (controlledScoringEpisode s))
    (hboost : 0 < inp.boost64 ⟨1, by decide⟩)
    (hγ : 0 < inp.γ65)
    (hE_lt64 : clippedEraseWeight inp.keep64 3 10 < clippedEraseWeight inp.keep64 7 10) :
    let a₃ := v65ContextualScore inp.readWeight65 inp.B65 inp.H 10 ⟨1, by decide⟩ ⟨3, 3⟩
    let a₇ := v65ContextualScore inp.readWeight65 inp.B65 inp.H 10 ⟨1, by decide⟩ ⟨7, 2⟩
    let E₃ := clippedEraseWeight inp.keep65 3 10
    let E₇ := clippedEraseWeight inp.keep65 7 10
    forward64 inp ⟨10, by decide⟩ < forward64 inp ⟨11, by decide⟩ ∧
    (forward65 inp ⟨11, by decide⟩ < forward65 inp ⟨10, by decide⟩ ↔
      Real.log (E₇ / E₃) < a₃ - a₇) := by
  dsimp only
  have hE3_pos : 0 < clippedEraseWeight inp.keep65 3 10 :=
    lt_of_lt_of_le (Real.exp_pos _) (clippedEraseWeight_bounds _ _ _).1
  have hE7_pos : 0 < clippedEraseWeight inp.keep65 7 10 :=
    lt_of_lt_of_le (Real.exp_pos _) (clippedEraseWeight_bounds _ _ _).1
  have hplans := controlledScoringEpisode_plans
  constructor
  · -- Part 1: v6.4 scores 7 and 3 identically, so E3 < E7 forces distractor 11 > target 10
    have hscore_eq : v64PredecessorScore inp.E0 10 7 = v64PredecessorScore inp.E0 10 3 := by
      unfold v64PredecessorScore
      simp only [show (1 ≤ 10 ∧ 2 ≤ 7) = True by decide, show (1 ≤ 10 ∧ 2 ≤ 3) = True by decide,
        ↓reduceIte]
      have h1 : inp.E0 (7 - 2) = emb 2 := by rw [hE0]; rfl
      have h2 : inp.E0 (3 - 2) = emb 2 := by rw [hE0]; rfl
      rw [h1, h2]
    have hp_half : sigmoid (v64PredecessorScore inp.E0 10 7 - v64PredecessorScore inp.E0 10 3) =
        1 / 2 := by
      rw [hscore_eq, sub_self]
      unfold sigmoid
      norm_num
    unfold forward64 v64CopyBoost v64SlotWeights
    rw [hids, ht, hplans.1, hbase]
    simp only [show controlledScoringEpisode 7 = 11 from rfl,
      show controlledScoringEpisode 3 = 10 from rfl,
      show (11 : ℕ) ≠ 10 by decide, show (10 : ℕ) ≠ 11 by decide,
      ↓reduceIte, zero_add, add_zero, hp_half]
    nlinarith
  · -- Part 2: v6.5 favors 10 iff a3 - a7 > log(E7 / E3)
    unfold forward65 v65DeepBonus v65SlotWeights
    rw [hids, ht, hplans.2.1, hbase]
    simp only [maskedNullSoftmax,
      show controlledScoringEpisode 3 = 10 from rfl,
      show controlledScoringEpisode 7 = 11 from rfl,
      show (10 : ℕ) ≠ 11 by decide, show (11 : ℕ) ≠ 10 by decide,
      ↓reduceIte, zero_add, add_zero]
    set a₃ := v65ContextualScore inp.readWeight65 inp.B65 inp.H 10 ⟨1, by decide⟩ ⟨3, 3⟩
    set a₇ := v65ContextualScore inp.readWeight65 inp.B65 inp.H 10 ⟨1, by decide⟩ ⟨7, 2⟩
    have hZ : 0 < nullSoftmax3Denom a₃ a₇ := (nullSoftmax3_wellformed a₃ a₇).1
    unfold nullSoftmax3
    dsimp only
    constructor
    · intro hlt
      have h1 : Real.exp a₇ / nullSoftmax3Denom a₃ a₇ * clippedEraseWeight inp.keep65 7 10 <
          Real.exp a₃ / nullSoftmax3Denom a₃ a₇ * clippedEraseWeight inp.keep65 3 10 := by
        nlinarith
      have h2 : Real.exp a₇ * clippedEraseWeight inp.keep65 7 10 <
          Real.exp a₃ * clippedEraseWeight inp.keep65 3 10 := by
        have hmul := mul_lt_mul_of_pos_right h1 hZ
        have hs1 : Real.exp a₇ / nullSoftmax3Denom a₃ a₇ * clippedEraseWeight inp.keep65 7 10 *
            nullSoftmax3Denom a₃ a₇ =
            Real.exp a₇ * clippedEraseWeight inp.keep65 7 10 := by field_simp [hZ.ne']
        have hs2 : Real.exp a₃ / nullSoftmax3Denom a₃ a₇ * clippedEraseWeight inp.keep65 3 10 *
            nullSoftmax3Denom a₃ a₇ =
            Real.exp a₃ * clippedEraseWeight inp.keep65 3 10 := by field_simp [hZ.ne']
        linarith
      rw [← Real.exp_lt_exp, Real.exp_log (div_pos hE7_pos hE3_pos), Real.exp_sub,
        div_lt_div_iff₀ hE3_pos (Real.exp_pos a₇)]
      linarith
    · intro hlog
      rw [← Real.exp_lt_exp, Real.exp_log (div_pos hE7_pos hE3_pos), Real.exp_sub,
        div_lt_div_iff₀ hE3_pos (Real.exp_pos a₇)] at hlog
      have h1 : Real.exp a₇ / nullSoftmax3Denom a₃ a₇ * clippedEraseWeight inp.keep65 7 10 <
          Real.exp a₃ / nullSoftmax3Denom a₃ a₇ * clippedEraseWeight inp.keep65 3 10 := by
        rw [div_mul_eq_mul_div, div_mul_eq_mul_div]
        exact div_lt_div_of_pos_right (by linarith) hZ
      nlinarith

/-- **Realizable `ImplementationDerived` strict argmax witness for Separation 2
(`v64_v65_same_candidates_witness`):**
Explicit `keep64 = keep65 = σ(log 9) = 9/10`, `B[3] = 2, B[2] = 0` witness on
`controlledScoringEpisode` where `ImplementationDerived inp`,
`forward64 10 < forward64 11`, AND `∀ v ≠ 10, forward65 v < forward65 10`. -/
theorem v64_v65_same_candidates_witness :
    ∃ inp : SharedForwardInput 16 2,
      ImplementationDerived inp ∧
      inp.ids = controlledScoringEpisode ∧ inp.t = 10 ∧
      forward64 inp ⟨10, by decide⟩ < forward64 inp ⟨11, by decide⟩ ∧
      (∀ v : Fin 16, v ≠ ⟨10, by decide⟩ →
        forward65 inp v < forward65 inp ⟨10, by decide⟩) := by
  let inp : SharedForwardInput 16 2 := {
    ids := controlledScoringEpisode
    t := 10
    baseLogit := fun _ => 0
    E0 := fun _ _ => 0
    H := fun _ _ => 0
    keep64 := fun _ => (9 : ℝ) / 10
    keep65 := fun _ => (9 : ℝ) / 10
    boost64 := fun _ => 1
    γ65 := 1
    readWeight65 := fun _ => 0
    B65 := fun m _ => if m.val = 2 then 2 else 0
  }
  have hsig9 : sigmoid (Real.log 9) = (9 : ℝ) / 10 := by
    rw [sigmoid_eq_exp_div, Real.exp_log (by norm_num)]
    norm_num
  have hderiv : ImplementationDerived inp :=
    ⟨⟨fun _ _ => 0, fun _ => rfl⟩, ⟨fun _ _ => 0, fun _ => by simp [inp]⟩,
      ⟨fun _ => 0, Real.log 9, fun _ => by simp [inp, hsig9]⟩,
      ⟨fun _ => 0, Real.log 9, fun _ => by simp [inp, hsig9]⟩⟩
  have hlog910_neg : Real.log ((9 : ℝ) / 10) < 0 := Real.log_neg (by norm_num) (by norm_num)
  have hlog910_ge : (-1 : ℝ) / 5 ≤ Real.log ((9 : ℝ) / 10) := by
    have h1 := Real.one_sub_inv_le_log_of_pos (show (0 : ℝ) < 9 / 10 by norm_num)
    norm_num at h1 ⊢
    linarith
  have hE_eq : ∀ s, s ≤ 10 →
      clippedEraseWeight (fun _ => (9 : ℝ) / 10) s 10 = Real.exp (((10 - s : ℕ) : ℝ) * Real.log (9 / 10)) := by
    intro s hs
    unfold clippedEraseWeight
    have hmax : max ((9 : ℝ) / 10) (1 / 1000000 : ℝ) = 9 / 10 := max_eq_left (by norm_num)
    simp only [hmax, Finset.sum_const, Nat.card_Ioc, nsmul_eq_mul]
    have hprod_le0 : ((10 - s : ℕ) : ℝ) * Real.log (9 / 10) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg _) hlog910_neg.le
    have hprod_ge30 : (-30 : ℝ) ≤ ((10 - s : ℕ) : ℝ) * Real.log (9 / 10) := by
      have hns : ((10 - s : ℕ) : ℝ) ≤ 10 := by exact_mod_cast (show 10 - s ≤ 10 by omega)
      nlinarith
    rw [min_eq_right hprod_le0, max_eq_right hprod_ge30]
  have hE3 : clippedEraseWeight inp.keep65 3 10 = Real.exp (7 * Real.log (9 / 10)) := by
    simpa [inp] using hE_eq 3 (by omega)
  have hE7 : clippedEraseWeight inp.keep65 7 10 = Real.exp (3 * Real.log (9 / 10)) := by
    simpa [inp] using hE_eq 7 (by omega)
  have hE_lt64 : clippedEraseWeight inp.keep64 3 10 < clippedEraseWeight inp.keep64 7 10 := by
    change clippedEraseWeight inp.keep65 3 10 < clippedEraseWeight inp.keep65 7 10
    rw [hE3, hE7]
    exact Real.exp_lt_exp.mpr (by linarith)
  have hsep := v64_v65_same_candidates_separation inp (fun _ _ => 0) rfl rfl rfl (fun _ => rfl)
    (by norm_num) (by norm_num) hE_lt64
  refine ⟨inp, hderiv, rfl, rfl, hsep.1, ?_⟩
  have ha3 : v65ContextualScore inp.readWeight65 inp.B65 inp.H 10 ⟨1, by decide⟩ ⟨3, 3⟩ = 2 := by
    unfold v65ContextualScore; simp [inp]
  have ha7 : v65ContextualScore inp.readWeight65 inp.B65 inp.H 10 ⟨1, by decide⟩ ⟨7, 2⟩ = 0 := by
    unfold v65ContextualScore; simp [inp]
  have hlog_ratio : Real.log (clippedEraseWeight inp.keep65 7 10 / clippedEraseWeight inp.keep65 3 10) <
      2 - 0 := by
    rw [hE7, hE3, ← Real.exp_sub, Real.log_exp]
    linarith
  have h11_lt_10 : forward65 inp ⟨11, by decide⟩ < forward65 inp ⟨10, by decide⟩ :=
    hsep.2.mpr (by rw [ha3, ha7]; exact hlog_ratio)
  intro v hv
  by_cases hv11 : v = ⟨11, by decide⟩
  · rw [hv11]; exact h11_lt_10
  · have hv0 : forward65 inp v = 0 := by
      unfold forward65 v65DeepBonus
      change (0 : ℝ) + _ = 0
      rw [controlledScoringEpisode_plans.2.1]
      have hne10 : controlledScoringEpisode 3 ≠ v.val := fun h => hv (Fin.ext h.symm)
      have hne11 : controlledScoringEpisode 7 ≠ v.val := fun h => hv11 (Fin.ext h.symm)
      simp [inp, hne10, hne11]
    have h10_pos : 0 < forward65 inp ⟨10, by decide⟩ := by
      unfold forward65 v65DeepBonus v65SlotWeights
      change 0 < (0 : ℝ) + _
      rw [controlledScoringEpisode_plans.2.1]
      dsimp only
      have ht10 : inp.t = 10 := rfl
      rw [ht10, ha3, ha7]
      simp only [inp, maskedNullSoftmax,
        show controlledScoringEpisode 3 = 10 from rfl,
        show controlledScoringEpisode 7 = 11 from rfl,
        show (11 : ℕ) ≠ 10 by decide, ↓reduceIte, add_zero, zero_add, one_mul]
      have hw : 0 < (nullSoftmax3 2 0).2.1 := (nullSoftmax3_wellformed 2 0).2.2.1
      have he : 0 < clippedEraseWeight (fun _ => (9 : ℝ) / 10) 3 10 :=
        lt_of_lt_of_le (Real.exp_pos _) (clippedEraseWeight_bounds _ _ _).1
      positivity
    linarith

/-- **Honest `ImplementationDerived` `v6.5` Failure Counterexamples (`v65_defeated_counterexamples`):**
Proves `v6.5` is NOT unconditionally infallible — all three failure modes exist mathematically
under `ImplementationDerived` finite-sigmoid parameters:
1. Conflicting newer trigram `(A, B, C) ↦ 12` wins Rank-1 AND defeats `10` in `forward65`;
2. State-derived aggressive erasure (`H 4 = (1, 0)` triggering `keep65 4 = 1/1000`,
   `keep65_other = 9/10` via a shared affine on `H`, with `keep64 = 9/10` from `E0`) defeats a
   positive score margin (`a_3 > a_7`) on `controlledScoringEpisode`;
3. On `controlledScoringEpisode` at `t = 10` with `0 ≤ γ65`, any strict adverse base-logit margin
   `baseLogit 10 + γ65 < baseLogit 11` defeats `forward65` (`forward65 10 < forward65 11`). -/
theorem v65_defeated_counterexamples :
    -- (1) Conflicting newer trigram wins Rank-1 AND wrong final prediction `12 > 10`
    (let conflictEp : ℕ → ℕ
      | 0 => 1 | 1 => 2 | 2 => 3 | 3 => 10
      | 4 => 1 | 5 => 2 | 6 => 3 | 7 => 12
      | 8 => 1 | 9 => 2 | 10 => 3 | _ => 0
     ∃ inp : SharedForwardInput 16 2,
       ImplementationDerived inp ∧
       inp.ids = conflictEp ∧ inp.t = 10 ∧
       suffixBackoffSpec conflictEp 10 = (some ⟨7, 3⟩, some ⟨3, 3⟩) ∧
       conflictEp 7 = 12 ∧
       forward65 inp ⟨10, by decide⟩ < forward65 inp ⟨12, by decide⟩) ∧
    -- (2) State-derived aggressive erasure defeats positive score margin on `controlledScoringEpisode`
    (∃ inp : SharedForwardInput 16 2,
      ImplementationDerived inp ∧
      inp.ids = controlledScoringEpisode ∧ inp.t = 10 ∧
      (∀ v, inp.baseLogit v = 0) ∧ 0 < inp.γ65 ∧
      v65ContextualScore inp.readWeight65 inp.B65 inp.H 10 ⟨1, by decide⟩ ⟨7, 2⟩ <
        v65ContextualScore inp.readWeight65 inp.B65 inp.H 10 ⟨1, by decide⟩ ⟨3, 3⟩ ∧
      forward65 inp ⟨10, by decide⟩ < forward65 inp ⟨11, by decide⟩) ∧
    -- (3) On `controlledScoringEpisode` at `t = 10` with `0 ≤ γ65`, strict adverse base margin `> γ65` defeats `forward65`
    (∀ (inp : SharedForwardInput 16 2),
      0 ≤ inp.γ65 →
      inp.baseLogit ⟨10, by decide⟩ + inp.γ65 < inp.baseLogit ⟨11, by decide⟩ →
      inp.ids = controlledScoringEpisode → inp.t = 10 →
      forward65 inp ⟨10, by decide⟩ < forward65 inp ⟨11, by decide⟩) := by
  have hsig9 : sigmoid (Real.log 9) = (9 : ℝ) / 10 := by
    rw [sigmoid_eq_exp_div, Real.exp_log (by norm_num)]
    norm_num
  have hlog910_neg : Real.log ((9 : ℝ) / 10) < 0 := Real.log_neg (by norm_num) (by norm_num)
  have hlog910_ge : (-1 : ℝ) / 5 ≤ Real.log ((9 : ℝ) / 10) := by
    have h1 := Real.one_sub_inv_le_log_of_pos (show (0 : ℝ) < 9 / 10 by norm_num)
    norm_num at h1 ⊢
    linarith
  refine ⟨?_, ?_, ?_⟩
  · -- (1) Conflicting newer trigram wins Rank-1 AND beats 10 in `forward65`
    let conflictEp : ℕ → ℕ
      | 0 => 1 | 1 => 2 | 2 => 3 | 3 => 10
      | 4 => 1 | 5 => 2 | 6 => 3 | 7 => 12
      | 8 => 1 | 9 => 2 | 10 => 3 | _ => 0
    have hsp : suffixBackoffSpec conflictEp 10 = (some ⟨7, 3⟩, some ⟨3, 3⟩) := by
      unfold suffixBackoffSpec suffixSpecCandidates insertTop2 candBetter suffixMatchLen
      decide
    let inp : SharedForwardInput 16 2 := {
      ids := conflictEp
      t := 10
      baseLogit := fun _ => 0
      E0 := fun _ _ => 0
      H := fun _ _ => 0
      keep64 := fun _ => (9 : ℝ) / 10
      keep65 := fun _ => (9 : ℝ) / 10
      boost64 := fun _ => 1
      γ65 := 1
      readWeight65 := fun _ => 0
      B65 := fun _ _ => 0
    }
    have hderiv : ImplementationDerived inp :=
      ⟨⟨fun _ _ => 0, fun _ => rfl⟩, ⟨fun _ _ => 0, fun _ => by simp [inp]⟩,
        ⟨fun _ => 0, Real.log 9, fun _ => by simp [inp, hsig9]⟩,
        ⟨fun _ => 0, Real.log 9, fun _ => by simp [inp, hsig9]⟩⟩
    have hE_eq : ∀ s, s ≤ 10 →
        clippedEraseWeight (fun _ => (9 : ℝ) / 10) s 10 =
          Real.exp (((10 - s : ℕ) : ℝ) * Real.log (9 / 10)) := by
      intro s hs
      unfold clippedEraseWeight
      have hmax : max ((9 : ℝ) / 10) (1 / 1000000 : ℝ) = 9 / 10 := max_eq_left (by norm_num)
      simp only [hmax, Finset.sum_const, Nat.card_Ioc, nsmul_eq_mul]
      have hprod_le0 : ((10 - s : ℕ) : ℝ) * Real.log (9 / 10) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg _) hlog910_neg.le
      have hprod_ge30 : (-30 : ℝ) ≤ ((10 - s : ℕ) : ℝ) * Real.log (9 / 10) := by
        have hns : ((10 - s : ℕ) : ℝ) ≤ 10 := by exact_mod_cast (show 10 - s ≤ 10 by omega)
        nlinarith
      rw [min_eq_right hprod_le0, max_eq_right hprod_ge30]
    have hE3 : clippedEraseWeight inp.keep65 3 10 = Real.exp (7 * Real.log (9 / 10)) := by
      simpa [inp] using hE_eq 3 (by omega)
    have hE7 : clippedEraseWeight inp.keep65 7 10 = Real.exp (3 * Real.log (9 / 10)) := by
      simpa [inp] using hE_eq 7 (by omega)
    have ha7 : v65ContextualScore inp.readWeight65 inp.B65 inp.H 10 ⟨1, by decide⟩ ⟨7, 3⟩ = 0 := by
      unfold v65ContextualScore; simp [inp]
    have ha3 : v65ContextualScore inp.readWeight65 inp.B65 inp.H 10 ⟨1, by decide⟩ ⟨3, 3⟩ = 0 := by
      unfold v65ContextualScore; simp [inp]
    refine ⟨inp, hderiv, rfl, rfl, hsp, rfl, ?_⟩
    unfold forward65 v65DeepBonus v65SlotWeights
    change (0 : ℝ) + _ < (0 : ℝ) + _
    rw [hsp]
    dsimp only
    have ht10 : inp.t = 10 := rfl
    rw [ht10, ha7, ha3]
    simp only [inp, maskedNullSoftmax, hE3, hE7,
      show conflictEp 7 = 12 from rfl, show conflictEp 3 = 10 from rfl,
      show (12 : ℕ) ≠ 10 by decide, show (10 : ℕ) ≠ 12 by decide,
      ↓reduceIte, zero_add, add_zero, one_mul]
    have hZ := (nullSoftmax3_wellformed 0 0).1
    unfold nullSoftmax3
    dsimp only
    rw [div_mul_eq_mul_div, div_mul_eq_mul_div]
    apply div_lt_div_of_pos_right _ hZ
    rw [Real.exp_zero, one_mul, one_mul]
    exact Real.exp_lt_exp.mpr (by linarith)
  · -- (2) Non-constant state `H 4 = (1, 0)` triggers `keep65 4 = 1/1000`, `keep65_other = 9/10` (`keep64 = 9/10` from `E0`)
    let Hstate : ℕ → Fin 2 → ℝ := fun s i => if s = 4 ∧ i.val = 0 then 1 else 0
    let wkVec : Fin 2 → ℝ := fun i => if i.val = 0 then -Real.log 999 - Real.log 9 else 0
    let inp : SharedForwardInput 16 2 := {
      ids := controlledScoringEpisode
      t := 10
      baseLogit := fun _ => 0
      E0 := fun _ _ => 0
      H := Hstate
      keep64 := fun _ => (9 : ℝ) / 10
      keep65 := fun i => if i = 4 then (1 : ℝ) / 1000 else (9 : ℝ) / 10
      boost64 := fun _ => 1
      γ65 := 1
      readWeight65 := fun _ => 0
      B65 := fun m _ => if m.val = 2 then 1 else 0
    }
    have hsig1000 : sigmoid (-Real.log 999) = (1 : ℝ) / 1000 := by
      unfold sigmoid
      rw [neg_neg, Real.exp_log (by norm_num)]
      norm_num
    have hderiv : ImplementationDerived inp := by
      refine ⟨⟨fun _ _ => 0, fun _ => rfl⟩, ⟨fun _ _ => 0, fun _ => by simp [inp]⟩,
        ⟨fun _ => 0, Real.log 9, fun _ => by simp [inp, hsig9]⟩,
        ⟨wkVec, Real.log 9, fun s => ?_⟩⟩
      simp only [inp, Hstate, wkVec, Fin.sum_univ_two]
      by_cases hs4 : s = 4
      · simp only [hs4, Fin.val_zero, Fin.val_one, one_ne_zero, and_true, and_false,
          ↓reduceIte, mul_one, mul_zero, add_zero]
        have heq : -Real.log 999 - Real.log 9 + Real.log 9 = -Real.log 999 := by ring
        rw [heq, hsig1000]
      · simp only [hs4, false_and, ↓reduceIte, mul_zero, add_zero, zero_add, hsig9]
    have hE7 : clippedEraseWeight inp.keep65 7 10 = Real.exp (3 * Real.log (9 / 10)) := by
      unfold clippedEraseWeight
      have hterm : ∀ i ∈ Finset.Ioc 7 10,
          Real.log (max (inp.keep65 i) (1 / 1000000 : ℝ)) = Real.log (9 / 10) := by
        intro i hi
        have hne : i ≠ 4 := by simp only [Finset.mem_Ioc] at hi; omega
        have h1 : inp.keep65 i = 9 / 10 := by simp [inp, hne]
        rw [h1, max_eq_left (by norm_num : (1 / 1000000 : ℝ) ≤ 9 / 10)]
      rw [Finset.sum_congr rfl hterm, Finset.sum_const, Nat.card_Ioc, nsmul_eq_mul]
      norm_num
      have hle0 : 3 * Real.log (9 / 10) ≤ 0 := by linarith
      have hge30 : (-30 : ℝ) ≤ 3 * Real.log (9 / 10) := by linarith
      rw [min_eq_right hle0, max_eq_right hge30]
    have hE3 : clippedEraseWeight inp.keep65 3 10 =
        Real.exp (Real.log (1 / 1000) + 6 * Real.log (9 / 10)) := by
      unfold clippedEraseWeight
      have h4_in : (4 : ℕ) ∈ Finset.Ioc 3 10 := by decide
      rw [← Finset.add_sum_erase _ _ h4_in]
      have hrest : ∑ i ∈ (Finset.Ioc 3 10).erase 4,
          Real.log (max (inp.keep65 i) (1 / 1000000 : ℝ)) = 6 * Real.log (9 / 10) := by
        have hterm : ∀ i ∈ (Finset.Ioc 3 10).erase 4,
            Real.log (max (inp.keep65 i) (1 / 1000000 : ℝ)) = Real.log (9 / 10) := by
          intro i hi
          have hne : i ≠ 4 := (Finset.mem_erase.mp hi).1
          have h1 : inp.keep65 i = 9 / 10 := by simp [inp, hne]
          rw [h1, max_eq_left (by norm_num : (1 / 1000000 : ℝ) ≤ 9 / 10)]
        rw [Finset.sum_congr rfl hterm, Finset.sum_const]
        have hcard : ((Finset.Ioc 3 10).erase 4).card = 6 := by decide
        rw [hcard, nsmul_eq_mul]
        norm_num
      rw [hrest]
      have h4 : inp.keep65 4 = 1 / 1000 := by simp [inp]
      rw [h4, max_eq_left (by norm_num : (1 / 1000000 : ℝ) ≤ 1 / 1000)]
      have hlog1000_neg : Real.log ((1 : ℝ) / 1000) ≤ 0 := Real.log_nonpos (by norm_num) (by norm_num)
      have hlog1000_ge : (-10 : ℝ) ≤ Real.log ((1 : ℝ) / 1000) := by
        rw [← Real.exp_le_exp, Real.exp_log (by norm_num)]
        have h1 : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
        have h2 : (2 : ℝ) ^ (10 : ℕ) ≤ Real.exp 10 := by
          calc (2 : ℝ) ^ (10 : ℕ) ≤ (Real.exp 1) ^ (10 : ℕ) :=
                pow_le_pow_left₀ (by norm_num) h1 10
            _ = Real.exp ((10 : ℕ) * (1 : ℝ)) := (Real.exp_nat_mul 1 10).symm
            _ = Real.exp 10 := by norm_num
        rw [Real.exp_neg 10, inv_le_comm₀ (Real.exp_pos 10) (by norm_num)]
        norm_num at h2 ⊢; linarith
      have hle0 : Real.log (1 / 1000) + 6 * Real.log (9 / 10) ≤ 0 := by linarith
      have hge30 : (-30 : ℝ) ≤ Real.log (1 / 1000) + 6 * Real.log (9 / 10) := by linarith
      rw [min_eq_right hle0, max_eq_right hge30]
    have ha3 : v65ContextualScore inp.readWeight65 inp.B65 inp.H 10 ⟨1, by decide⟩ ⟨3, 3⟩ = 1 := by
      unfold v65ContextualScore; simp [inp]
    have ha7 : v65ContextualScore inp.readWeight65 inp.B65 inp.H 10 ⟨1, by decide⟩ ⟨7, 2⟩ = 0 := by
      unfold v65ContextualScore
      simp [inp, Hstate]
    refine ⟨inp, hderiv, rfl, rfl, fun _ => rfl, by norm_num, by rw [ha3, ha7]; norm_num, ?_⟩
    unfold forward65 v65DeepBonus v65SlotWeights
    change (0 : ℝ) + _ < (0 : ℝ) + _
    rw [controlledScoringEpisode_plans.2.1]
    dsimp only
    have ht10 : inp.t = 10 := rfl
    rw [ht10, ha3, ha7]
    simp only [inp, maskedNullSoftmax, hE3, hE7,
      show controlledScoringEpisode 3 = 10 from rfl,
      show controlledScoringEpisode 7 = 11 from rfl,
      show (10 : ℕ) ≠ 11 by decide, show (11 : ℕ) ≠ 10 by decide,
      ↓reduceIte, zero_add, add_zero, one_mul]
    have hZ := (nullSoftmax3_wellformed 1 0).1
    unfold nullSoftmax3
    dsimp only
    rw [div_mul_eq_mul_div, div_mul_eq_mul_div]
    apply div_lt_div_of_pos_right _ hZ
    rw [← Real.exp_add, ← Real.exp_add]
    have hlog1000_lt : Real.log ((1 : ℝ) / 1000) < -3 := by
      rw [← Real.exp_lt_exp, Real.exp_log (by norm_num)]
      have h1 : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
      have h3 : (2 : ℝ) ^ (3 : ℕ) ≤ Real.exp 3 := by
        calc (2 : ℝ) ^ (3 : ℕ) ≤ (Real.exp 1) ^ (3 : ℕ) :=
              pow_le_pow_left₀ (by norm_num) h1 3
          _ = Real.exp ((3 : ℕ) * (1 : ℝ)) := (Real.exp_nat_mul 1 3).symm
          _ = Real.exp 3 := by norm_num
      have h4 : Real.exp 3 < 1000 := by
        have hhalf : (1 : ℝ) / 2 ≤ Real.exp (-(1 / 2 : ℝ)) := by
          linarith [Real.add_one_le_exp (-(1 / 2 : ℝ))]
        have hpos : 0 < Real.exp (1 / 2 : ℝ) := Real.exp_pos _
        rw [Real.exp_neg, le_inv_comm₀ (by norm_num) hpos] at hhalf
        have he1 : Real.exp 1 ≤ 4 := by
          have hm : Real.exp 1 = Real.exp (1 / 2 : ℝ) * Real.exp (1 / 2 : ℝ) := by
            rw [← Real.exp_add]; norm_num
          rw [hm]; nlinarith
        have hcube : Real.exp 3 = (Real.exp 1) ^ (3 : ℕ) := by
          rw [← Real.exp_nat_mul]; norm_num
        rw [hcube]
        calc (Real.exp 1) ^ (3 : ℕ) ≤ (4 : ℝ) ^ (3 : ℕ) :=
              pow_le_pow_left₀ (Real.exp_pos _).le he1 3
          _ < 1000 := by norm_num
      rw [Real.exp_neg 3, lt_inv_comm₀ (by norm_num) (Real.exp_pos 3)]
      linarith
    exact Real.exp_lt_exp.mpr (by linarith)
  · -- (3) Strict adverse base logit margin `> γ65` defeats forward65
    intro inp hγ hbase hids ht
    unfold forward65 v65DeepBonus v65SlotWeights
    rw [hids, ht, controlledScoringEpisode_plans.2.1]
    simp only [maskedNullSoftmax,
      show controlledScoringEpisode 3 = 10 from rfl,
      show controlledScoringEpisode 7 = 11 from rfl,
      show (10 : ℕ) ≠ 11 by decide, show (11 : ℕ) ≠ 10 by decide,
      ↓reduceIte, zero_add, add_zero]
    set a₃ := v65ContextualScore inp.readWeight65 inp.B65 inp.H 10 ⟨1, by decide⟩ ⟨3, 3⟩
    set a₇ := v65ContextualScore inp.readWeight65 inp.B65 inp.H 10 ⟨1, by decide⟩ ⟨7, 2⟩
    have hw := nullSoftmax3_wellformed a₃ a₇
    have hπ1_le : (nullSoftmax3 a₃ a₇).2.1 ≤ 1 := by linarith [hw.2.1, hw.2.2.2.1, hw.2.2.2.2]
    have hπ2_nn : 0 ≤ (nullSoftmax3 a₃ a₇).2.2 := hw.2.2.2.1.le
    have hE3_le : clippedEraseWeight inp.keep65 3 10 ≤ 1 := (clippedEraseWeight_bounds _ _ _).2
    have hE3_nn : 0 ≤ clippedEraseWeight inp.keep65 3 10 :=
      le_trans (Real.exp_pos _).le (clippedEraseWeight_bounds _ _ _).1
    have hE7_nn : 0 ≤ clippedEraseWeight inp.keep65 7 10 :=
      le_trans (Real.exp_pos _).le (clippedEraseWeight_bounds _ _ _).1
    have h1 : (nullSoftmax3 a₃ a₇).2.1 * clippedEraseWeight inp.keep65 3 10 ≤ 1 :=
      le_trans (mul_le_of_le_one_left hE3_nn hπ1_le) hE3_le
    have h2 : 0 ≤ (nullSoftmax3 a₃ a₇).2.2 * clippedEraseWeight inp.keep65 7 10 :=
      mul_nonneg hπ2_nn hE7_nn
    nlinarith

/-- Exact `Chord v6.4` pointer-subsystem parameter count `L * (2d + 2) + 2` (Astra §3.2). -/
def v64PointerParams (L d : ℕ) : ℕ := L * (2 * d + 2) + 2

/-- Exact `Chord v6.5` unified pointer-subsystem parameter count `(L + 1) * (2d + 7) + 1`
(Astra §3.2; exact delta `2d + 5L + 6`: `+272` at `d = 128, L = 2`; `+548` at `d = 256, L = 6`). -/
def v65PointerParams (L d : ℕ) : ℕ := (L + 1) * (2 * d + 7) + 1

/-- Exact parameter-overhead identity comparing `v6.4` and `v6.5` pointer subsystems. -/
theorem v65_pointer_param_delta (L d : ℕ) :
    v65PointerParams L d = v64PointerParams L d + (2 * d + 5 * L + 6) ∧
    v65PointerParams 2 128 - v64PointerParams 2 128 = 272 ∧
    v65PointerParams 6 256 - v64PointerParams 6 256 = 548 := by
  unfold v65PointerParams v64PointerParams
  refine ⟨by ring, by decide, by decide⟩

end V65MaskedNullAndForwardSeparation

end Chord
