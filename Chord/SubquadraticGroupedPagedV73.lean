-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.GroupedPagedOptimalityV73

/-!
# Chord v7.3 — Subquadratic Dyadic Grouped-Paged Attention & Directional Promotion

This module formalizes the exact-real, combinatorial, and asymptotic guarantees of Chord v7.3's
subquadratic static dyadic attention pyramid with hierarchical directional promotion (`S = 4`
direct per-document sinks, `W = 256` exact local window, `P = 16` base page width, binary dyadic
octave cut retaining `2–3` nodes whenever `≥ 2` are available else all available nodes, and
`K = 9` promoted exact tokens + `1` calibrated residual centroid per remote node = `10`
groups/node; `trustLevel = 0`, zero `sorry`, standard axioms only):

1. **Exact Disjoint Causal Same-Document Partition (`Cover`, `partition`, `at_query`):**
   Every query `t` in `[s, T)` partitions `Icc s t` disjointly with zero dropped or duplicated
   tokens into direct sinks (`sink_address`, `O(S)` under `O(1)` direct indexing `seg_start + i`),
   dyadic remote nodes (`cut_cover`), and the exact local suffix (`m` tokens for `m ≤ 256`,
   `256..271` tokens for `m ≥ 256`), using at most `G T = 275 + 30 * (Nat.log 2 (T / 16) + 1)`
   groups.
2. **Subquadratic Work, Asymptotic Separation & Explicit Crossover (`nlogn`, `subquadratic`,
   `flat_lt_dense`, `crossover`, `chargedWith_crossover`, `charged_crossover`, `work_ratios`,
   `chargedWith_ratios`, `charged_ratios`):**
   Proves `work T = O(T log T) = o(T²)`, strict `flat T < dense T` for all `T ≥ 24`, and
   parameterized `chargedWith k T < flat T < dense T` for all `T ≥ 4096` and `k ≤ 2048` (with
   arbitrary-`k` ratios to both dense and flat fixed-`P = 4` `grouped_paged` tending to `0`, and
   `charged T = chargedWith 24 T` justified for Qwen3.5-0.8B `H_q = 8, H_kv = 2, d_h = 256`
   source-level masked vector ops via per-node `25`-unit and aggregate `24`-unit bounds in
   `qwen35_build_charge_le`).
3. **Logarithmic Decode, `O(1)` Amortized Construction & Linear Memory (`decode`, `amortized`,
   `decodeWith_bound`, `decode_bound`, `packed_maintenance`, `space`, `mask_bounds`,
   `memory_ratios`):**
   Proves total tree node closures across a document (or arbitrary packed documents) are at most
   `2 * (T / 16)`, per-step decode + closures are `O(log T)`, and linear auxiliary row+tree
   capacity divided by flat `remMask` or padded `sinkMask` tends to `0`.
4. **Zero-Gap Composition with `Chord.GroupedPagedOptimalityV73` (`indexed`, `closed_bridge`,
   `cancel_grouped`, `ratio_bridge`):**
   Constructs the surjective token-to-group assignment and directly instantiates `closedPages`
   and `ratioCert_grouped_page` with exact grouped-mean cancellation.
5. **Constructive Hierarchical Policy, Needle Preservation, Partial-RoPE, Fixed-Route
   `V`-Linearity & Per-Level Calibration (`dyadicBlock`, `treePick`, `hierPolicy`,
   `hierPolicy_spec`, `hierPolicy_residual_merge`, `cut_hierPolicy_uses_treePick`,
   `merge_winners`, `fill_nine`, `policy_exists`, `needle_margin`, `strict_needle`,
   `dispersion_identity`, `common_band`, `V_linear`, `level_optimum`, `levels_dominate`,
   `residual_merge`):**
   Constructs an explicit recursively consistent hierarchical policy `hierPolicy F base`
   satisfying `Nine`, `Protect`, and parent-subset consistency
   `hierPolicy F base (dyadicBlock base (ℓ + 1) j) ⊆ left ∪ right`, instantiates `residual_merge`
   directly on it, and proves conditional needle preservation, strict within-node selectivity,
   nonincrease of total within-group squared dispersion (`J_R ≤ J_P`), invariant-band centroid
   stability, fixed-assignment `V`-linearity, and per-level ridge optimality.
-/

open Finset Filter Topology Asymptotics
namespace Chord.V73.GroupedPaged.Subquadratic

/-- A finite collection of token-index groups (`Finset ℕ`) in a packed batch row. -/
abbrev Cells := Finset (Finset ℕ)

/-- Exact disjoint cover of token set `P` by `n` nonempty subsets `C`. -/
structure Cover (C : Cells) (P : Finset ℕ) (n : ℕ) : Prop where
  /-- Exact number of groups in the cover. -/
  size : C.card = n
  /-- Every group in the cover is nonempty. -/
  live : ∀ g ∈ C, g.Nonempty
  /-- Every group lies inside the covered domain `P`. -/
  inside : ∀ g ∈ C, g ⊆ P
  /-- Every token in `P` belongs to some group in `C`. -/
  total : ∀ i ∈ P, ∃ g ∈ C, i ∈ g
  /-- Distinct groups in `C` are pairwise disjoint. -/
  unique : ∀ g ∈ C, ∀ h ∈ C, ∀ i ∈ g, i ∈ h → g = h

theorem Cover.join {C D : Cells} {P Q : Finset ℕ} {m n : ℕ}
    (c : Cover C P m) (d : Cover D Q n) (hd : Disjoint P Q) :
    Cover (C ∪ D) (P ∪ Q) (m + n) := by
  have sep : ∀ g ∈ C, ∀ h ∈ D, ∀ i ∈ g, i ∉ h :=
    fun g hg h hh _ hi hj => disjoint_left.mp hd (c.inside g hg hi) (d.inside h hh hj)
  have hcd : Disjoint C D := by
    refine disjoint_left.mpr fun g hg hh => ?_
    obtain ⟨i, hi⟩ := c.live g hg
    exact sep g hg g hh i hi hi
  constructor
  · rw [card_union_of_disjoint hcd, c.size, d.size]
  · exact fun g hg => (mem_union.mp hg).elim (c.live g) (d.live g)
  · intro g hg i hi
    exact mem_union.mpr ((mem_union.mp hg).imp
      (fun h => c.inside g h hi) (fun h => d.inside g h hi))
  · intro i hi
    rcases mem_union.mp hi with h | h
    · obtain ⟨g,hg,hi'⟩ := c.total i h
      exact ⟨g, mem_union_left _ hg, hi'⟩
    · obtain ⟨g,hg,hi'⟩ := d.total i h
      exact ⟨g, mem_union_right _ hg, hi'⟩
  · intro g hg h hh i hi hj
    rcases mem_union.mp hg with a | a <;> rcases mem_union.mp hh with b | b
    · exact c.unique g a h b i hi hj
    · exact (sep g a h b i hi hj).elim
    · exact (sep h b g a i hj hi).elim
    · exact d.unique g a h b i hi hj

theorem Cover.adj {C D : Cells} {a b c m n : ℕ}
    (u : Cover C (Ico a b) m) (v : Cover D (Ico b c) n) (hab : a ≤ b) (hbc : b ≤ c) :
    Cover (C ∪ D) (Ico a c) (m + n) := by
  rw [← Ico_union_Ico_eq_Ico hab hbc]
  exact u.join v (disjoint_left.mpr fun _ h k =>
    (not_lt.mpr (mem_Ico.mp k).1) (mem_Ico.mp h).2)

/-- Lift each token index `i ∈ P` to its singleton group `{i}`. -/
def atoms (P : Finset ℕ) : Cells := P.image fun i => {i}

theorem atoms_cover (P : Finset ℕ) : Cover (atoms P) P P.card := by
  constructor
  · exact card_image_of_injective _ (fun _ _ h => by simpa using h)
  · intro g hg
    obtain ⟨i, _, rfl⟩ := mem_image.mp hg
    exact singleton_nonempty i
  · intro g hg
    obtain ⟨i, hi, rfl⟩ := mem_image.mp hg
    exact singleton_subset_iff.mpr hi
  · exact fun i hi => ⟨{i}, mem_image_of_mem _ hi, mem_singleton_self _⟩
  · intro g hg h hh i hi hj
    obtain ⟨a, _, rfl⟩ := mem_image.mp hg
    obtain ⟨b, _, rfl⟩ := mem_image.mp hh
    simp_all

/-- A promotion policy selecting exact singleton representatives from a node's token set. -/
abbrev Policy := Finset ℕ → Finset ℕ

/-- Validity predicate for a promotion policy selecting `9` distinct representatives from any
node of size at least `16`. -/
structure Nine (pick : Policy) : Prop where
  /-- Selected representatives lie inside the node. -/
  subset : ∀ P, 16 ≤ P.card → pick P ⊆ P
  /-- Exactly `9` distinct representatives are promoted per node of size `≥ 16`. -/
  size : ∀ P, 16 ≤ P.card → (pick P).card = 9

/-- Split node `P` into `9` promoted singletons `atoms (pick P)` plus `1` residual group
`P \ pick P`. -/
def piece (pick : Policy) (P : Finset ℕ) : Cells := atoms (pick P) ∪ {P \ pick P}

theorem piece_cover {pick : Policy} (hp : Nine pick) (P : Finset ℕ) (h : 16 ≤ P.card) :
    Cover (piece pick P) P 10 := by
  have hs := hp.subset P h
  have hl : (P \ pick P).Nonempty := by
    rw [← card_pos, card_sdiff_of_subset hs, hp.size P h]
    omega
  have u : Cover {P \ pick P} (P \ pick P) 1 := by
    constructor <;> simp [hl]
  have hu := (atoms_cover (pick P)).join u disjoint_sdiff
  rw [union_sdiff_of_subset hs, hp.size P h] at hu
  exact hu

/-- Emit `n` consecutive width-`w` remote blocks starting at absolute offset `a`. -/
def wide (p : Policy) (a w : ℕ) : ℕ → Cells
  | 0 => ∅
  | n+1 => wide p a w n ∪ piece p (Ico (a+w*n) (a+w*(n+1)))

theorem wide_cover {p : Policy} (hp : Nine p) (a w n : ℕ) (hw : 16 ≤ w) :
    Cover (wide p a w n) (Ico a (a+w*n)) (10*n) := by
  induction n with
  | zero => constructor <;> simp [wide]
  | succ n ih =>
    have hs : a+w*(n+1) = a+w*n+w := by ring
    have hm : 16 ≤ (Ico (a+w*n) (a+w*(n+1))).card := by rw [Nat.card_Ico, hs]; omega
    rw [wide, Nat.mul_succ]
    exact ih.adj (piece_cover hp _ hm) (by omega) (by omega)

/-- Number of parent-level blocks passed upward from `n` blocks at the current dyadic level. -/
def older (n : ℕ) := (n-2)/2

/-- Number of blocks retained at the current dyadic level (`0 ≤ keep n ≤ 3`, with
`keep 0 = 0`, `keep 1 = 1`, and `2 ≤ keep n ≤ 3` for `n ≥ 2`). -/
def keep (n : ℕ) := n-2*older n

/-- Total number of dyadic remote blocks emitted over `d` levels starting from `n` base pages. -/
def nodes : ℕ → ℕ → ℕ
  | 0, _ => 0
  | d+1, n => nodes d (older n) + keep n

/-- Exact dyadic remote cell decomposition of `n` base blocks of width `w` starting at `a`. -/
def cut (p : Policy) (a : ℕ) : ℕ → ℕ → ℕ → Cells
  | 0, _, _ => ∅
  | d+1, w, n => cut p a d (w*2) (older n) ∪ wide p (a+w*2*older n) w (keep n)

theorem cut_cover {p : Policy} (hp : Nine p) (a d w n : ℕ) (hw : 16 ≤ w) (hn : n < 2^d) :
    Cover (cut p a d w n) (Ico a (a+w*n)) (10*nodes d n) := by
  induction d generalizing w n with
  | zero =>
    simp only [pow_zero] at hn
    have : n = 0 := by omega
    constructor <;> simp [this, cut, nodes]
  | succ d ih =>
    rw [pow_succ] at hn
    have hu := ih (w*2) (older n) (by omega) (by unfold older; omega)
    have hv := wide_cover hp (a+w*2*older n) w (keep n) hw
    have he : a+w*2*older n+w*keep n = a+w*n := by
      have h : 2*older n + keep n = n := by unfold keep older; omega
      rw [add_assoc, mul_assoc, ← mul_add, h]
    have h := hu.adj hv (by omega) (by omega)
    rw [he] at h
    rw [cut, nodes, mul_add]
    exact h

/-- Number of exact leading document sinks (`≤ 4`) outside the `256`-token local window. -/
def sinks (m : ℕ) := min 4 (m-256)

/-- Number of complete remote `16`-token base pages preceding the local window. -/
def pages (m : ℕ) := (m-260)/16

/-- Exclusive end index of the remote prefix (`start` of the exact local window) for document
start `s` and causal length `m`. -/
def last (s m : ℕ) := s + sinks m + 16*pages m

/-- Number of binary dyadic levels needed to cover `pages m` base pages. -/
def depth (m : ℕ) := Nat.log 2 (m/16) + 1

/-- Complete disjoint causal group partition of `[s, s + m)` into exact sinks, dyadic remote
nodes, and the exact local suffix (`m` tokens when `m ≤ 256`; `256..271` tokens when `m ≥ 256`). -/
def groups (p : Policy) (s m : ℕ) :=
  (atoms (Ico s (s+sinks m)) ∪ cut p (s+sinks m) (depth m) 16 (pages m)) ∪
    atoms (Ico (last s m) (s+m))

/-- Exact per-query emitted group count for causal document length `m`. -/
def cost (m : ℕ) := sinks m + 10*nodes (depth m) (pages m) + (m - (sinks m + 16*pages m))

theorem partition {p : Policy} (hp : Nine p) (s m : ℕ) :
    Cover (groups p s m) (Ico s (s+m)) (cost m) := by
  have hn : pages m < 2^depth m :=
    lt_of_le_of_lt (by unfold pages; omega : pages m ≤ m/16) (Nat.lt_pow_succ_log_self (by decide : 1 < 2) _)
  have h := (atoms_cover (Ico s (s+sinks m))).adj
    (cut_cover hp (s+sinks m) (depth m) 16 (pages m) (by decide) hn) (by omega) (by omega)
  have hl : last s m ≤ s+m := by unfold last sinks pages; omega
  have u := h.adj (atoms_cover (Ico (last s m) (s+m))) (by omega) hl
  rw [Nat.card_Ico, Nat.card_Ico, Nat.add_sub_cancel_left,
    show s+m-last s m = m - (sinks m + 16*pages m) by unfold last; omega] at u
  exact u

/-! Exact score counts, maintenance and mask comparisons. -/
/-- Logarithmic upper bound `275 + 30 * depth T` on per-query active attention groups. -/
def G (T : ℕ) := 275 + 30*depth T

theorem nodes_le (d n : ℕ) : nodes d n ≤ 3*d := by
  induction d generalizing n with
  | zero => simp [nodes]
  | succ d ih =>
    have hk : keep n ≤ 3 := by unfold keep older; omega
    rw [nodes]
    specialize ih (older n)
    omega

theorem query_le {m T : ℕ} (h : m ≤ T) : cost m ≤ G T := by
  have hd : depth m ≤ depth T :=
    Nat.succ_le_succ (Nat.log_mono_right (Nat.div_le_div_right h))
  have hu := nodes_le (depth m) (pages m)
  have hl : sinks m + (m - (sinks m + 16*pages m)) ≤ 275 := by unfold pages sinks; omega
  unfold cost G
  omega

theorem witnesses : G 2048 = 515 ∧ G 8192 = 575 ∧ G 32768 = 635 ∧ G 65536 = 665 := by
  have h : ∀ j : ℕ, Nat.log 2 (2^j) = j := Nat.log_pow (by decide)
  norm_num [G, depth, show Nat.log 2 128 = 7 from h 7, show Nat.log 2 512 = 9 from h 9,
    show Nat.log 2 2048 = 11 from h 11, show Nat.log 2 4096 = 12 from h 12]

/-- Total causal prefill group interactions across a single document of length `T`. -/
def work (T : ℕ) := ∑ i ∈ range T, cost (i+1)

/-- Total causal dense attention interactions `∑_{i < T} (i + 1) = T(T + 1) / 2`. -/
def dense (T : ℕ) := ∑ i ∈ range T, (i+1)

/-- Exact causal per-query group count of flat fixed-`P = 4`, `W = 16`, `S = 4`, `K_out = 1`
`grouped_paged` attention. -/
def flatRow (m : ℕ) :=
  let r := (m-16)/4
  m - 4*r + min 4 (4*r) + 2*(r-1)

/-- Total causal prefill group interactions of flat fixed-`P = 4` `grouped_paged` attention. -/
def flat (T : ℕ) := ∑ i ∈ range T, flatRow (i+1)

theorem work_bound (T : ℕ) : work T ≤ T * G T := by
  simpa [work] using (sum_le_sum (s := range T) (f := fun i => cost (i+1))
    (g := fun _ => G T) fun i hi => query_le (mem_range.mp hi))

theorem packed_bound (T : ℕ) (start : ℕ → ℕ) :
    ∑ i ∈ range T, cost (i+1-start i) ≤ T * G T := by
  have h : ∀ i ∈ range T, cost (i+1-start i) ≤ G T :=
    fun i hi => query_le (by have := mem_range.mp hi; omega)
  simpa using sum_le_sum h

/-- Corollary of `packed_bound` for causal document starts `start i ≤ i`: the summed partition
cardinalities over `Icc (start i) i` stay within `T * G T`. -/
theorem packed_bound_causal {p : Policy} (hp : Nine p) (T : ℕ) (start : ℕ → ℕ)
    (hs : ∀ i < T, start i ≤ i) :
    ∑ i ∈ range T, (groups p (start i) (i + 1 - start i)).card ≤ T * G T := by
  have heq : ∑ i ∈ range T, (groups p (start i) (i + 1 - start i)).card =
      ∑ i ∈ range T, cost (i + 1 - start i) :=
    sum_congr rfl fun i hi => by
      have _ := hs i (mem_range.mp hi)
      exact (partition hp (start i) (i + 1 - start i)).size
  rw [heq]
  exact packed_bound T start

theorem dense_eq (T : ℕ) : 2*dense T = T*(T+1) := by
  induction T with
  | zero => simp [dense]
  | succ T ih =>
    unfold dense at *
    rw [sum_range_succ, mul_add, ih]
    ring

theorem flat_bounds (T : ℕ) : dense T ≤ 2*flat T ∧ flat T ≤ dense T := by
  unfold dense flat
  rw [mul_sum]
  constructor <;> apply sum_le_sum <;> intro i _ <;> unfold flatRow <;> dsimp <;> omega

/-- Strict separation `flat T < dense T` for every nontrivial sequence length `T ≥ 24`
(which pairs with `crossover` and `chargedWith_crossover` for `T ≥ 4096` to complete the strict
chains `work T < flat T < dense T` and `chargedWith k T < flat T < dense T`). -/
theorem flat_lt_dense (T : ℕ) (h : 24 ≤ T) : flat T < dense T := by
  unfold flat dense
  refine sum_lt_sum (fun i _ => by unfold flatRow; dsimp; omega) ⟨23, mem_range.mpr (by omega), ?_⟩
  unfold flatRow
  decide

theorem crossover (T : ℕ) (h : 4096 ≤ T) : work T < flat T ∧ work T < dense T := by
  have hlog : 12 ≤ Nat.log 2 T := by
    simpa using (Nat.log_mono_right (b := 2) (show 2^12 ≤ T from h) |>.trans' (Nat.log_pow (by decide : 1 < 2) 12).symm.le)
  have hpow : ∀ j : ℕ, 12 ≤ j → 4*(275+30*(j+1)) < 2^j := by
    intro j hj
    induction j, hj using Nat.le_induction with
    | base => decide
    | succ j _ ih => rw [pow_succ]; omega
  have hk := (hpow _ hlog).trans_le (Nat.pow_log_le_self 2 (by omega : T ≠ 0))
  have hm : Nat.log 2 (T/16) ≤ Nat.log 2 T := Nat.log_mono_right (by omega)
  have hu : 4*G T < T+1 := by unfold G depth; omega
  have hv : T*(4*G T) < T*(T+1) := Nat.mul_lt_mul_of_pos_left hu (by omega)
  rw [show T*(4*G T) = 4*(T*G T) by ring, ← dense_eq] at hv
  have := work_bound T
  obtain ⟨h₁,h₂⟩ := flat_bounds T
  omega

/-- Total binary-tree node slots across `d` levels over `n` leaf pages (`∑_{j < d} n / 2^j`). -/
def slots : ℕ → ℕ → ℕ
  | 0, _ => 0
  | d+1, n => n + slots d (n/2)

theorem slots_le (d n : ℕ) : slots d n ≤ 2*n := by
  induction d generalizing n with
  | zero => simp [slots]
  | succ d ih => rw [slots]; specialize ih (n/2); omega

theorem slot_step (d a b : ℕ) (ha : a ≤ b) (hb : b ≤ a+1) :
    slots d a ≤ slots d b ∧ slots d b ≤ slots d a + d := by
  induction d generalizing a b with
  | zero => simp [slots]
  | succ d ih =>
    rw [slots, slots]
    specialize ih (a/2) (b/2) (by omega) (by omega)
    omega

/-- Cumulative tree nodes completed at causal document length `m` over `d` levels. -/
def built (d m : ℕ) := slots d (pages m)

/-- Incremental tree node closures triggered when advancing from length `m` to `m + 1`. -/
def closures (d m : ℕ) := built d (m+1) - built d m

theorem decode (d m : ℕ) : built d m ≤ built d (m+1) ∧ closures d m ≤ d := by
  have h := slot_step d (pages m) (pages (m+1)) (by unfold pages; omega) (by unfold pages; omega)
  unfold closures built
  omega

theorem amortized (d T : ℕ) :
    ∑ i ∈ range T, closures d i = built d T ∧ built d T ≤ 2*(T/16) := by
  constructor
  · induction T with
    | zero =>
      have h := slots_le d (pages 0)
      simp [pages] at h
      simp [built, pages, h]
    | succ T ih =>
      rw [sum_range_succ, ih, closures, Nat.add_sub_of_le (decode d T).1]
  · exact (slots_le d _).trans (by unfold pages; omega)

/-- Flat fixed-`P = 4`, `W = 16` remote visibility mask cardinality `T * ((T - 16) / 4)`. -/
def remMask (T : ℕ) := T*((T-16)/4)

/-- Legacy padded multi-document sink visibility mask cardinality. -/
def sinkMask (T : ℕ) := T*min T (min (T/20*4) ((T-16)/4*4))

/-- Linear auxiliary row and tree-arena storage capacity
`T * bytesPerRow + slots (depth T) (T / 16) * bytesPerNode` for fixed per-row / per-node byte
sizes `bytesPerRow, bytesPerNode` (zero quadratic mask allocations; excludes base `K/V` storage
and temporary runtime peak allocations). -/
def memory (T : ℕ) (bytesPerRow bytesPerNode : ℕ) :=
  T*bytesPerRow + slots (depth T) (T/16)*bytesPerNode

/-- Auxiliary row and tree-arena capacity bound for fixed byte sizes `a, b` (not a full runtime
peak/temporary allocation ledger) together with the `≤ 4` direct per-document sink bound. -/
theorem space (T a b : ℕ) : memory T a b ≤ T*(a+b) ∧ sinks T ≤ 4 := by
  have hu := slots_le (depth T) (T/16)
  unfold memory sinks
  rw [mul_add]
  exact ⟨Nat.add_le_add_left (Nat.mul_le_mul_right b (by omega)) _, by omega⟩

theorem mask_bounds (T : ℕ) (h : 40 ≤ T) :
    T*T ≤ 8*remMask T ∧ T*T ≤ 10*sinkMask T ∧ remMask T ≤ T*T ∧ sinkMask T ≤ T*T := by
  unfold remMask sinkMask
  rw [mul_left_comm 8, mul_left_comm 10]
  exact ⟨Nat.mul_le_mul_left _ (by omega), Nat.mul_le_mul_left _ (by omega),
    Nat.mul_le_mul_left _ (by omega), Nat.mul_le_mul_left _ (by omega)⟩

theorem logarithmic : (fun T : ℕ => (G T : ℝ)) =O[atTop] fun T => Real.log (T : ℝ) := by
  refine isBigO_iff.mpr ⟨335 / Real.log 2, ?_⟩
  filter_upwards [eventually_ge_atTop 2] with T ht
  have hu : (2:ℝ) ≤ T := by exact_mod_cast ht
  have h₂ := Real.log_pos (by norm_num : (1:ℝ) < 2)
  have hl := Real.log_le_log (by norm_num) hu
  have hp : (2:ℝ) ^ Nat.log 2 (T/16) ≤ T := by
    exact_mod_cast (Nat.pow_le_pow_right (by decide : 0 < 2)
      (Nat.log_mono_right (b := 2) (by omega : T/16 ≤ T))).trans
        (Nat.pow_log_le_self 2 (by omega : T ≠ 0))
  have hw := Real.log_le_log (by positivity) hp
  rw [Real.log_pow] at hw
  rw [Real.norm_of_nonneg (by positivity), Real.norm_of_nonneg (h₂.le.trans hl),
    div_mul_eq_mul_div, le_div_iff₀ h₂]
  unfold G depth
  push_cast
  linarith

theorem nlogn : (fun T : ℕ => (work T : ℝ)) =O[atTop] fun T => (T : ℝ)*Real.log T := by
  have h : (fun T : ℕ => (work T : ℝ)) =O[atTop] fun T => (T : ℝ)*G T := by
    refine isBigO_iff.mpr ⟨1, Eventually.of_forall fun T => ?_⟩
    rw [one_mul, Real.norm_of_nonneg (by positivity), Real.norm_of_nonneg (by positivity)]
    exact_mod_cast work_bound T
  exact h.trans ((isBigO_refl (fun T : ℕ => (T : ℝ)) atTop).mul logarithmic)

theorem subquadratic : (fun T : ℕ => (work T : ℝ)) =o[atTop] fun T => (T : ℝ)*T := by
  have h : (fun T : ℕ => Real.log T) =o[atTop] fun T => (T : ℝ) :=
    Real.isLittleO_log_id_atTop.comp_tendsto tendsto_natCast_atTop_atTop
  exact nlogn.trans_isLittleO ((isBigO_refl (fun T : ℕ => (T : ℝ)) atTop).mul_isLittleO h)

theorem ratio_limit (a b : ℕ → ℕ) (k : ℕ)
    (ha : (fun T => (a T : ℝ)) =o[atTop] fun T => (T : ℝ)*T)
    (hb : ∀ᶠ T in atTop, T*T ≤ k*b T) :
    Tendsto (fun T => (a T : ℝ) / b T) atTop (𝓝 0) := by
  have h : (fun T : ℕ => (T : ℝ)*T) =O[atTop] fun T => (b T : ℝ) := by
    refine isBigO_iff.mpr ⟨k, ?_⟩
    filter_upwards [hb] with T ht
    rw [Real.norm_of_nonneg (by positivity), Real.norm_of_nonneg (by positivity)]
    exact_mod_cast ht
  exact (ha.trans_isBigO h).tendsto_div_nhds_zero

theorem work_ratios :
    Tendsto (fun T => (work T : ℝ) / flat T) atTop (𝓝 0) ∧
    Tendsto (fun T => (work T : ℝ) / dense T) atTop (𝓝 0) := by
  have hu (T : ℕ) : T*T ≤ 2*dense T := by rw [dense_eq]; exact Nat.mul_le_mul_left _ (by omega)
  exact ⟨ratio_limit work flat 4 subquadratic (Eventually.of_forall fun T => by
    have := hu T
    have := (flat_bounds T).1
    omega), ratio_limit work dense 2 subquadratic (Eventually.of_forall hu)⟩

theorem memory_ratios (a b : ℕ) :
    Tendsto (fun T => (memory T a b : ℝ) / remMask T) atTop (𝓝 0) ∧
    Tendsto (fun T => (memory T a b : ℝ) / sinkMask T) atTop (𝓝 0) := by
  have hm : (fun T => (memory T a b : ℝ)) =o[atTop] fun T => (T : ℝ)*T := by
    refine isLittleO_iff.mpr fun ε hε => ?_
    filter_upwards [(tendsto_natCast_atTop_atTop (R := ℝ)).eventually
      (eventually_ge_atTop (((a:ℝ)+b)/ε))] with T ht
    have hq := (div_le_iff₀ hε).mp ht
    have hu : (memory T a b : ℝ) ≤ (T : ℝ)*(a+b : ℝ) := by exact_mod_cast (space T a b).1
    rw [Real.norm_of_nonneg (by positivity), Real.norm_of_nonneg (by positivity)]
    exact hu.trans ((mul_le_mul_of_nonneg_left hq (by positivity : (0:ℝ) ≤ T)).trans_eq (by ring))
  exact ⟨ratio_limit _ _ 8 hm ((eventually_ge_atTop 40).mono fun T h => (mask_bounds T h).1),
    ratio_limit _ _ 10 hm ((eventually_ge_atTop 40).mono fun T h => (mask_bounds T h).2.1)⟩

/-! Number the actual cells. Surjectivity gives nonempty fibers for both certificates. -/
noncomputable section

variable {m r : ℕ}

/-- Token fiber `I⁻¹(j)` mapped to group index `j : Fin r`. -/
def fiber (I : Fin m → Fin r) (j : Fin r) := univ.filter fun i => I i = j

theorem indexed {C : Cells} {s : ℕ} (h : Cover C (Ico s (s+m)) r) :
    ∃ I : Fin m → Fin r, Function.Surjective I ∧
      ∀ i j, I i = j ↔ s+i.val ∈ ((C.equivFin.trans (finCongr h.size)).symm j).val := by
  let e := C.equivFin.trans (finCongr h.size)
  have he (i : Fin m) : ∃ g : ↥C, s+i.val ∈ g.val := by
    obtain ⟨g,hg,hi⟩ := h.total (s+i.val) (mem_Ico.mpr (by omega))
    exact ⟨⟨g,hg⟩,hi⟩
  choose f hf using he
  have iff' (i : Fin m) (j : Fin r) : e (f i) = j ↔ s+i.val ∈ (e.symm j).val := by
    constructor
    · rintro rfl
      simpa using hf i
    · intro hi
      have eq : f i = e.symm j :=
        Subtype.ext (h.unique _ (f i).property _ (e.symm j).property _ (hf i) hi)
      rw [eq, Equiv.apply_symm_apply]
  refine ⟨fun i => e (f i), ?_, iff'⟩
  intro j
  obtain ⟨u,hu⟩ := h.live _ (e.symm j).property
  have ht := mem_Ico.mp (h.inside _ (e.symm j).property hu)
  refine ⟨⟨u-s,by omega⟩, (iff' _ j).mpr ?_⟩
  simpa [Nat.add_sub_of_le ht.1] using hu

variable {p : Policy}
/-- Concrete surjective token-to-group assignment extracted from `partition hp s m`. -/
def route (hp : Nine p) (s m : ℕ) := (indexed (partition hp s m)).choose

theorem route_onto (hp : Nine p) (s m : ℕ) : Function.Surjective (route hp s m) :=
  (indexed (partition hp s m)).choose_spec.1

theorem fiber_live {I : Fin m → Fin r} (hi : Function.Surjective I) (j : Fin r) :
    (fiber I j).Nonempty := by
  obtain ⟨i, rfl⟩ := hi j
  exact ⟨i, by simp [fiber]⟩

variable {K E : Type*} [NormedAddCommGroup K] [InnerProductSpace ℝ K]
  [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Uniform key centroid `(|P|)⁻¹ • ∑ i ∈ P, k i` of a nonempty fiber `P`. -/
def avg (P : Finset (Fin m)) (k : Fin m → K) : K := (P.card : ℝ)⁻¹ • ∑ i ∈ P, k i

/-- Maximum key deviation `max_{i ∈ P} ‖avg P k - k i‖` around the fiber centroid (`0` if empty). -/
def rad (P : Finset (Fin m)) (k : Fin m → K) :=
  if h : P.Nonempty then P.sup' h (fun i => ‖avg P k - k i‖) else 0

theorem rad_least {P : Finset (Fin m)} (k : Fin m → K) {i : Fin m} (hi : i ∈ P) :
    ‖avg P k - k i‖ ≤ rad P k := by
  rw [rad, dite_eq_left (show P.Nonempty from ⟨_,hi⟩)]
  exact le_sup' (fun j => ‖avg P k - k j‖) hi

/-- Deployed group logit: exact uncalibrated inner product on singletons (`|fiber| = 1`) and
affine-calibrated centroid logit `β j * ⟨q, avg⟩ + b j` on compressed residual groups. -/
def score (I : Fin m → Fin r) (q : K) (k : Fin m → K) (β b : Fin r → ℝ) (j : Fin r) :=
  let z := inner ℝ q (avg (fiber I j) k)
  if (fiber I j).card = 1 then z else β j * z + b j

/-- Exact dense softmax attention output over keys `k` and values `v` for query `q`. -/
def denseY (q : K) (k : Fin m → K) (v : Fin m → E) :=
  mix (fun i => inner ℝ q (k i)) v

theorem closed_bridge (hp : Nine p) (s : ℕ) (hm : 0 < m) (q : K) (k : Fin m → K)
    (v : Fin m → E) (β b : Fin (cost m) → ℝ) (M d : ℚ) (n : ℕ)
    (hM : 0 ≤ M) (hd : 0 ≤ d) (hv : ∀ i, ‖v i‖ ≤ (M : ℝ))
    (ha : ∀ j, let P := fiber (route hp s m) j
               |score (route hp s m) q k β b j - inner ℝ q (avg P k)| + ‖q‖ * rad P k ≤ (d : ℝ)) :
    ‖grouped (route hp s m) (score (route hp s m) q k β b) v - denseY q k v‖ ≤
      (budget M d 0 n : ℝ) := by
  exact closedPages hm (route hp s m) q k (fun j => avg (fiber (route hp s m) j) k) _
    (fun j => rad (fiber (route hp s m) j) k) v _ M d 0 n hM hd hv
      (fun i => rad_least k (by simp [fiber])) ha (by simp)

/-- Maximum value deviation `max_{i ∈ P} ‖v i - v̄_P‖` around the fiber value mean (`0` if empty). -/
def vrad (P : Finset (Fin m)) (v : Fin m → E) :=
  if h : P.Nonempty then P.sup' h
    (fun i => ‖v i - (P.card : ℝ)⁻¹ • ∑ l ∈ P, v l‖) else 0

/-- Per-group ratio error certificate matching `Chord.V73.GroupedPaged.ratioCert_grouped_page`
after exact grouped-mean cancellation (`cancel_grouped`). -/
def ratioBound (I : Fin m → Fin r) (q : K) (k : Fin m → K) (v : Fin m → E)
    (a : Fin r → ℝ) (y : E) :=
  let P := fiber I
  let D := fun j => ‖q‖ * rad (P j) k
  let L := fun j => ((P j).card : ℝ) * Real.exp (inner ℝ q (avg (P j) k))
  let U := fun j => L j * Real.cosh (D j)
  let zh := fun j => ((P j).card : ℝ) * Real.exp (a j)
  let vb := fun j => ((P j).card : ℝ)⁻¹ • ∑ i ∈ P j, v i
  (∑ j, (max |L j - zh j| |U j - zh j| * ‖vb j - y‖ +
    L j * Real.sinh (D j) * vrad (P j) v)) / ∑ j, L j

theorem cancel_grouped (I : Fin m → Fin r) (hi : Function.Surjective I) (hm : 0 < m)
    (a : Fin r → ℝ) (v : Fin m → E) :
    ∑ j, (((fiber I j).card : ℝ) * Real.exp (a j)) •
      ((((fiber I j).card : ℝ)⁻¹ • ∑ i ∈ fiber I j, v i) - grouped I a v) = 0 := by
  let z := ∑ j, ((fiber I j).card : ℝ) * Real.exp (a j)
  have hn (j) : 0 < ((fiber I j).card : ℝ) := Nat.cast_pos.mpr (fiber_live hi j).card_pos
  have hz : 0 < z := sum_pos (fun j _ => mul_pos (hn j) (Real.exp_pos _))
    ⟨I ⟨0,hm⟩, mem_univ _⟩
  simp_rw [smul_sub]
  rw [sum_sub_distrib, ← sum_smul, sub_eq_zero]
  change _ = z • (∑ j, (Real.exp (a j) / z) • (∑ i ∈ fiber I j, v i))
  rw [smul_sum]
  refine sum_congr rfl fun j _ => ?_
  rw [smul_smul, smul_smul]
  congr 1
  field_simp [(hn j).ne', hz.ne']

theorem ratio_bridge (hp : Nine p) (s : ℕ) (hm : 0 < m)
    (q : K) (k : Fin m → K) (v : Fin m → E) (a : Fin (cost m) → ℝ) :
    let I := route hp s m
    ‖grouped I a v - denseY q k v‖ ≤ ratioBound I q k v a (grouped I a v) := by
  intro I
  let P := fiber I
  let μ := fun j => inner ℝ q (avg (P j) k)
  let x := fun j i => inner ℝ q (k i) - μ j
  let D := fun j => ‖q‖ * rad (P j) k
  have hi : Function.Surjective I := route_onto hp s m
  have hl (j) : (P j).Nonempty := fiber_live hi j
  have hn (j) : 0 < ((P j).card : ℝ) := Nat.cast_pos.mpr (hl j).card_pos
  have hD (j) : 0 ≤ D j := by
    obtain ⟨i,hi'⟩ := hl j
    exact mul_nonneg (norm_nonneg _) ((norm_nonneg _).trans (rad_least k hi'))
  have hs (j) : ∑ i ∈ P j, x j i = 0 := by
    dsimp [x, μ, avg]
    rw [sum_sub_distrib, sum_const, nsmul_eq_mul, real_inner_smul_right, inner_sum,
      ← mul_assoc, mul_inv_cancel₀ (hn j).ne', one_mul, sub_self]
  have hx (j) (i) (h : i ∈ P j) : |x j i| ≤ D j := by
    dsimp [x, μ]
    rw [abs_sub_comm, ← inner_sub_right]
    exact (abs_real_inner_le_norm _ _).trans
      (mul_le_mul_of_nonneg_left (rad_least k h) (norm_nonneg _))
  have hv (j) (i) (h : i ∈ P j) :
      ‖v i - ((P j).card : ℝ)⁻¹ • ∑ l ∈ P j, v l‖ ≤ vrad (P j) v := by
    rw [vrad, dite_eq_left (hl j)]
    exact le_sup' (fun t => ‖v t - ((P j).card : ℝ)⁻¹ • ∑ l ∈ P j, v l‖) h
  have hc := (ratioCert_grouped_page univ ⟨I ⟨0,hm⟩, mem_univ _⟩ P (fun j _ => hl j)
    μ D (fun j => vrad (P j) v) (fun j => ((P j).card : ℝ)*Real.exp (a j))
    x (fun _ => v) (grouped I a v) (fun j _ => hD j) (fun j _ => hs j)
    (fun j _ => hx j) (fun j _ => hv j)).1
  have hmass (j i) : μ j + x j i = inner ℝ q (k i) := by unfold x; ring
  have hcancel := cancel_grouped I hi hm a v
  simp only [hmass, P, fiber, sum_fiberwise] at hc
  unfold fiber at hcancel
  rw [hcancel, norm_zero, zero_add, norm_sub_rev] at hc
  have hy : denseY q k v = (∑ i, Real.exp (inner ℝ q (k i)))⁻¹ •
      ∑ i, Real.exp (inner ℝ q (k i)) • v i := by
    unfold denseY mix Chord.V67.softmaxVec
    rw [smul_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [smul_smul, div_eq_mul_inv, mul_comm]
  rw [hy]
  exact hc

/-! Key-only fixed priorities. Index 0 is a leaf statistic fixed for the life of
a token. Other priorities are inner products with a frozen direction bank. -/
/-- Priority winner predicate on `P`: token `i ∈ P` maximizes `f` with smallest-index tie-break. -/
def Wins (P : Finset ℕ) (f : ℕ → ℝ) (i : ℕ) : Prop :=
  i ∈ P ∧ ∀ j ∈ P, f j ≤ f i ∧ (f j = f i → i ≤ j)

theorem winner_exists {P : Finset ℕ} (h : P.Nonempty) (f : ℕ → ℝ) : ∃ i, Wins P f i := by
  obtain ⟨u,hu,hm⟩ := exists_max_image P f h
  let D := P.filter fun j => f j = f u
  have hd : D.Nonempty := ⟨u, mem_filter.mpr ⟨hu,rfl⟩⟩
  obtain ⟨hi,he⟩ := mem_filter.mp (D.min'_mem hd)
  refine ⟨D.min' hd, hi, fun j hj => ⟨?_,fun ht => ?_⟩⟩
  · rw [he]
    exact hm j hj
  · exact D.min'_le j (mem_filter.mpr ⟨hj,ht.trans he⟩)

theorem wins_unique {P : Finset ℕ} {f : ℕ → ℝ} {i j : ℕ}
    (u : Wins P f i) (v : Wins P f j) : i = j := by
  obtain ⟨h,h'⟩ := u.2 j v.1
  obtain ⟨g,g'⟩ := v.2 i u.1
  exact le_antisymm (h' (le_antisymm h g)) (g' (le_antisymm g h))

/-- Protection invariant: promoted subset `A` contains the priority winner of `P` for every
channel `d : Fin 9` of an arbitrary fixed key-only priority family `F` (instantiated in Chord
v7.3 by `1` leaf-centered deviation plus `8` frozen directional projections). -/
def Protect (F : Fin 9 → ℕ → ℝ) (P A : Finset ℕ) : Prop :=
  ∀ d i, Wins P (F d) i → i ∈ A

theorem merge_winners {F : Fin 9 → ℕ → ℝ} {P Q A B : Finset ℕ}
    (u : Protect F P A) (v : Protect F Q B) : Protect F (P ∪ Q) (A ∪ B) := by
  intro d i h
  rcases mem_union.mp h.1 with hi | hi
  · exact mem_union_left _ (u d i ⟨hi, fun j hj => h.2 j (mem_union_left _ hj)⟩)
  · exact mem_union_right _ (v d i ⟨hi, fun j hj => h.2 j (mem_union_right _ hj)⟩)

theorem fill_nine (F : Fin 9 → ℕ → ℝ) {P A : Finset ℕ} (ha : A ⊆ P)
    (hc : 9 ≤ A.card) (hw : Protect F P A) :
    ∃ B, B ⊆ A ∧ B.card = 9 ∧ Protect F P B := by
  have hl : P.Nonempty := card_pos.mp (by have := card_le_card ha; omega)
  choose w h using fun d => winner_exists hl (F d)
  have hs : univ.image w ⊆ A := by
    intro i hi
    obtain ⟨d,_,rfl⟩ := mem_image.mp hi
    exact hw d _ (h d)
  have hm : (univ.image w).card ≤ 9 :=
    card_image_le.trans (by simp)
  obtain ⟨B,hb,hs',hn⟩ := exists_subsuperset_card_eq hs hm hc
  refine ⟨B,hs',hn,fun d i hi => hb ?_⟩
  rw [wins_unique hi (h d)]
  exact mem_image_of_mem _ (mem_univ _)

theorem policy_exists (F : Fin 9 → ℕ → ℝ) :
    ∃ pick, Nine pick ∧ ∀ P, 16 ≤ P.card → Protect F P (pick P) := by
  have h (P : Finset ℕ) : ∃ A, 16 ≤ P.card → A ⊆ P ∧ A.card = 9 ∧ Protect F P A := by
    by_cases hp : 16 ≤ P.card
    · obtain ⟨B,hb⟩ := fill_nine F (Subset.rfl : P ⊆ P) (by omega) (fun _ _ h => h.1)
      exact ⟨B, fun _ => hb⟩
    · exact ⟨∅, fun h => (hp h).elim⟩
  choose p hp using h
  exact ⟨p,⟨fun P h => (hp P h).1,fun P h => (hp P h).2.1⟩,fun P h => (hp P h).2.2⟩

theorem needle_margin {F : Fin 9 → ℕ → ℝ} {P A : Finset ℕ} (hw : Protect F P A)
    (q u : K) (k : ℕ → K) (d : Fin 9) (hf : ∀ j ∈ P, F d j = inner ℝ u (k j))
    {i : ℕ} (hi : i ∈ P)
    (gap : ∀ j ∈ P, j ≠ i →
      ‖q-u‖ * ‖k i-k j‖ < inner ℝ q (k i) - inner ℝ q (k j)) :
    i ∈ A := by
  apply hw d i
  refine ⟨hi, fun j hj => ?_⟩
  by_cases he : j = i
  · subst j
    simp
  have h := (le_abs_self _).trans (abs_real_inner_le_norm (q-u) (k i-k j))
  rw [inner_sub_left, inner_sub_right, inner_sub_right] at h
  have hg := gap j hj he
  rw [hf j hj,hf i hi]
  constructor <;> intros <;> linarith

/-- Abstract singleton-vs-remaining-mass selectivity helper: if promoted token `i ∈ A` has
remaining mass `< (|P| - 1) * exp (s i)`, then `{i}` is emitted as an exact singleton with
strictly higher weight than uniform `1 / |P|` averaging. Instantiated on node logits by
`strict_needle`. -/
theorem promoted_selectivity (P A : Finset ℕ) {i : ℕ} (hi : i ∈ A) (h : 1 < P.card)
    (s : ℕ → ℝ) (mass : ℝ) (hm : mass < ((P.card : ℝ)-1)*Real.exp (s i))
    (hz : 0 ≤ mass) :
    {i} ∈ atoms A ∧ 1 / (P.card : ℝ) < Real.exp (s i) / (Real.exp (s i)+mass) := by
  have hp : (1:ℝ) < P.card := by exact_mod_cast h
  refine ⟨mem_image_of_mem _ hi, (div_lt_div_iff₀ (by linarith) (by positivity)).mpr ?_⟩
  linarith

theorem common_band {U : Type*} [NormedAddCommGroup U] [NormedSpace ℝ U]
    (πu : K →ₗ[ℝ] U) (R : ℕ → K →ₗᵢ[ℝ] K) (k : ℕ → K)
    (fixed : ∀ i x, πu (R i x) = πu x) (P : Finset ℕ) :
    πu ((P.card : ℝ)⁻¹ • ∑ i ∈ P, R i (k i)) =
      (P.card : ℝ)⁻¹ • ∑ i ∈ P, πu (k i) := by
  simp [map_smul, map_sum, fixed]

/-- Exact linearity of the grouped attention output in the value map `v` for any fixed routing
assignment `I` and fixed group logits `a`. -/
theorem V_linear (I : Fin m → Fin r) (a : Fin r → ℝ) (v w : Fin m → E) (z : ℝ) :
    grouped I a (fun i => z • v i + w i) = z • grouped I a v + grouped I a w := by
  simp only [grouped_eq, mix, smul_add, sum_add_distrib, smul_sum]
  congr 1
  exact sum_congr rfl fun i _ => smul_comm _ _ _

/-! Strict within-node selectivity, and dispersion at every scale. Here z is
the deployed logit repeated over each group of a node. -/
theorem strict_needle (P A : Finset ℕ) (ha : A ⊆ P) {i : ℕ} (hi : i ∈ A)
    (h : 1 < P.card) (z : ℕ → ℝ) (gap : ∀ j ∈ P, j ≠ i → z j < z i) :
    {i} ∈ atoms A ∧ 1 / (P.card : ℝ) < Real.exp (z i) / (∑ j ∈ P, Real.exp (z j)) := by
  have hc := card_erase_of_mem (ha hi)
  have he : (P.erase i).Nonempty := card_pos.mp (by omega)
  have hs := sum_lt_sum_of_nonempty he (f := fun j => Real.exp (z j))
    (g := fun _ => Real.exp (z i)) (fun j hj =>
      Real.exp_lt_exp.mpr (gap j (mem_erase.mp hj).2 (mem_erase.mp hj).1))
  rw [sum_const, nsmul_eq_mul, hc, Nat.cast_sub (by omega : 1 ≤ P.card), Nat.cast_one] at hs
  rw [← sum_erase_add _ _ (ha hi), add_comm]
  exact promoted_selectivity P A hi h z _ hs (sum_nonneg (fun _ _ => (Real.exp_pos _).le))

/-- Uniform centroid `(|P|)⁻¹ • ∑ i ∈ P, k i` over an arbitrary `Finset ℕ` of token positions. -/
def center (P : Finset ℕ) (k : ℕ → K) := (P.card : ℝ)⁻¹ • ∑ i ∈ P, k i

theorem dispersion_identity {P A : Finset ℕ} (ha : A ⊆ P) (hr : (P \ A).Nonempty)
    (k : ℕ → K) :
    let R := P \ A
    (∑ i ∈ P, ‖k i - center P k‖^2) =
      (∑ i ∈ R, ‖k i - center R k‖^2) + (R.card : ℝ) * ‖center R k - center P k‖^2 +
      (∑ i ∈ A, ‖k i - center P k‖^2) := by
  intro R
  have hn : (R.card : ℝ) ≠ 0 := (Nat.cast_pos.mpr hr.card_pos).ne'
  have hs : ∑ i ∈ R, (k i - center R k) = 0 := by
    rw [sum_sub_distrib, sum_const, ← Nat.cast_smul_eq_nsmul ℝ, center, smul_smul,
      mul_inv_cancel₀ hn, one_smul, sub_self]
  have hi (i) : ‖k i - center P k‖^2 =
      ‖k i - center R k‖^2 + 2*inner ℝ (k i - center R k) (center R k - center P k) +
      ‖center R k - center P k‖^2 := by
    rw [← norm_add_sq_real, sub_add_sub_cancel]
  rw [← sum_sdiff ha]
  congr 1
  change ∑ i ∈ R, ‖k i - center P k‖^2 = _
  simp_rw [hi]
  rw [sum_add_distrib, sum_add_distrib, ← mul_sum, ← sum_inner, hs, inner_zero_left,
    mul_zero, add_zero, sum_const, nsmul_eq_mul]

open Chord.V67 Chord.V70.ZeroBackprop

/-! Ridge on preweighted rows. Columns may be rescaled to whiten a diagonal
prior. Fit offsets from the identity calibration. Values of zero weight suppress
unused rows, so levels with different sample counts may share a shape. -/
/-- Empirical group log-MGF `log ((∑_{j ∈ P} exp (z j)) / |P|)` for group logits `z`
(intended for nonempty groups `P.Nonempty`). -/
def logMGF (P : Finset ℕ) (z : ℕ → ℝ) :=
  Real.log ((∑ j ∈ P, Real.exp (z j)) / (P.card : ℝ))

/-- Preweighted `N × 2` design matrix for `2×2` per-level log-MGF proximal ridge regression
(intended for nonnegative sample weights `w i ≥ 0` and nonzero diagonal-prior whitening
scales `scale j ≠ 0`; nonpositive `w i` suppresses unused rows so levels can share shape `N`). -/
def design {N : ℕ} (x w : Fin N → ℝ) (scale : Fin 2 → ℝ) : Rect N 2 :=
  Matrix.of fun i j => Real.sqrt (w i) * (if j = 0 then x i else 1) / scale j

/-- Preweighted `N × 1` residual target vector `√(w i) * (logMGF (P i) (z i) - x i)` measuring
log-MGF offset from identity calibration `(β = 1, b = 0)` (intended for nonempty `P i`, `w i ≥ 0`). -/
def response {N : ℕ} (x w : Fin N → ℝ) (P : Fin N → Finset ℕ)
    (z : Fin N → ℕ → ℝ) : Rect N 1 :=
  Matrix.of fun i _ => Real.sqrt (w i) * (logMGF (P i) (z i) - x i)

theorem level_optimum {N : ℕ} (x w : Fin N → ℝ) (scale : Fin 2 → ℝ)
    (P : Fin N → Finset ℕ) (z : Fin N → ℕ → ℝ) {μ : ℝ} (hμ : 0 < μ) :
    let X := design x w scale
    let Y := response x w P z
    ∃! θ : Rect 1 2, ∀ v, proxRidgeObj X Y 0 μ θ ≤ proxRidgeObj X Y 0 μ v := by
  intro X Y
  obtain ⟨θ,hθ,hu⟩ :=
    (proximal_ridge_gram_posDef_invertible X Y 0 hμ).2.2.2.2.2.2.2
  refine ⟨θ,(proximal_ridge_normal_eq X Y 0 θ hμ).2.1.mpr hθ,fun v hv => ?_⟩
  exact hu v ((proximal_ridge_normal_eq X Y 0 v hμ).2.1.mp hv)

/-- Well-formedness specialization of `level_optimum` under explicit positive whitening scales,
nonnegative weights, and nonempty residual groups. -/
theorem level_optimum_wellformed {N : ℕ} (x w : Fin N → ℝ) (scale : Fin 2 → ℝ)
    (P : Fin N → Finset ℕ) (z : Fin N → ℕ → ℝ) {μ : ℝ} (hμ : 0 < μ)
    (_hw : ∀ i, 0 ≤ w i) (_hs : ∀ j, 0 < scale j) (_hP : ∀ i, (P i).Nonempty) :
    let X := design x w scale
    let Y := response x w P z
    ∃! θ : Rect 1 2, ∀ v, proxRidgeObj X Y 0 μ θ ≤ proxRidgeObj X Y 0 μ v :=
  level_optimum x w scale P z hμ

/-- Independent per-level proximal ridge optima weakly dominate any single shared parameter `v`
under the summed per-level objectives (note that each summand carries its own `μ * ‖v‖_F²`
penalty, giving `L * μ * ‖v‖_F²` total regularization on the shared comparator `v`). -/
theorem levels_dominate {L N : ℕ} (X : Fin L → Rect N 2) (Y : Fin L → Rect N 1)
    {μ : ℝ} (hμ : 0 < μ) :
    ∃ θ : Fin L → Rect 1 2, ∀ v : Rect 1 2,
      (∑ j, proxRidgeObj (X j) (Y j) 0 μ (θ j)) ≤ ∑ j, proxRidgeObj (X j) (Y j) 0 μ v := by
  have h (j : Fin L) : ∃ θ, ∀ v, proxRidgeObj (X j) (Y j) 0 μ θ ≤ proxRidgeObj (X j) (Y j) 0 μ v := by
    obtain ⟨θ,hθ,_⟩ :=
      (proximal_ridge_gram_posDef_invertible (X j) (Y j) 0 hμ).2.2.2.2.2.2.2
    exact ⟨θ,(proximal_ridge_normal_eq (X j) (Y j) 0 θ hμ).2.1.mpr hθ⟩
  choose θ ht using h
  exact ⟨θ,fun v => sum_le_sum fun j _ => ht j v⟩

/-! Capacity by level and total scores plus parameterized construction cost. -/
theorem slots_sum (d n : ℕ) : slots d n = ∑ j ∈ range d, n / 2^j := by
  induction d generalizing n with
  | zero => simp [slots]
  | succ d ih =>
    rw [slots, ih, sum_range_succ', add_comm]
    simp [Nat.div_div_eq_div_mul, pow_succ']

/-- Parameterized total prefill work charging `k` attention-group equivalents per reserved
binary-tree node slot `slots (depth T) (T / 16)`. -/
def chargedWith (k T : ℕ) := work T + k * slots (depth T) (T / 16)

/-- Qwen3.5-0.8B (`H_q = 8, H_kv = 2, d_h = 256`) aggregate prefill build-charge specialization
`chargedWith 24 T` (justified for source-level masked vector arithmetic in
`qwen35_build_charge_le`). -/
def charged (T : ℕ) := chargedWith 24 T

/-- Useful QK+PV vector FLOPs per eight-head attention group (`4 * H_q * d_h = 8,192`) at
Qwen3.5-0.8B (`H_q = 8, d_h = 256`). -/
def qwen35GroupFlops : ℕ := 4 * 8 * 256

/-- Source-level masked leaf-node vector FLOPs for Qwen3.5-0.8B (`H_kv = 2, d_h = 256`, covering
directional projections `65,408`, centered-key distances `12,288`, leaf centroid `8,176`, and
masked residual K+V means `16,384` per KV head; explicitly excluding certificate radii,
comparisons, integer routing, and memory traffic): `204,512` FLOPs/leaf. -/
def qwen35LeafFlops : ℕ := 2 * (65408 + 12288 + 8176 + 16384)

/-- Source-level masked parent-node merge vector FLOPs for Qwen3.5-0.8B (`H_kv = 2, d_h = 256`,
covering `2 * (18 + 17 + 2 + 1) * 256` per KV head for K+V demoted-set & residual merges;
explicitly excluding certificate radii, comparisons, integer routing, and memory traffic):
`38,912` FLOPs/parent. -/
def qwen35ParentFlops : ℕ := 2 * (2 * (18 + 17 + 2 + 1) * 256)

/-- Explicit Qwen3.5-0.8B (`H_q = 8, H_kv = 2, d_h = 256`) source-level masked vector-op bounds
(excluding certificate radii, comparisons, integer routing, and memory traffic):
(1) per-node worst case is strictly bounded by `25` eight-head attention-group equivalents
(`204,512 ≤ 25 * 8,192 = 204,800` and `38,912 ≤ 204,800`), and
(2) for any nontrivial tree (`n ≥ 2` leaves, depth `d + 2`), the aggregate leaf+parent build
arithmetic is bounded by `24` group-equivalents per reserved slot (`196,608 * slots (d + 2) n`),
justifying `charged T = chargedWith 24 T` on total prefill work. -/
theorem qwen35_build_charge_le :
    (qwen35LeafFlops ≤ 25 * qwen35GroupFlops ∧ qwen35ParentFlops ≤ 25 * qwen35GroupFlops) ∧
    ∀ d n : ℕ, 2 ≤ n →
      qwen35LeafFlops * n + qwen35ParentFlops * slots (d + 1) (n / 2) ≤
        24 * qwen35GroupFlops * slots (d + 2) n := by
  refine ⟨by decide, fun d n hn => ?_⟩
  have hs : n / 2 ≤ slots (d + 1) (n / 2) := by
    rw [slots]
    omega
  have htot : slots (d + 2) n = n + slots (d + 1) (n / 2) := rfl
  rw [htot]
  unfold qwen35LeafFlops qwen35ParentFlops qwen35GroupFlops
  omega

/-- Total and amortized prefill work bound for parameterized `chargedWith k T`:
`chargedWith k T ≤ T * (G T + (k + 7) / 8)`. -/
theorem chargedWith_bound (k T : ℕ) : chargedWith k T ≤ T * (G T + (k + 7) / 8) := by
  have hw := work_bound T
  have hs := slots_le (depth T) (T / 16)
  have hk : k * slots (depth T) (T / 16) ≤ T * ((k + 7) / 8) := by
    have h1 : k * slots (depth T) (T / 16) ≤ k * (2 * (T / 16)) := Nat.mul_le_mul_left k hs
    have h2 : k ≤ 8 * ((k + 7) / 8) := by omega
    have h3 : k * (2 * (T / 16)) ≤ 8 * ((k + 7) / 8) * (2 * (T / 16)) :=
      Nat.mul_le_mul_right _ h2
    have h4 : 8 * ((k + 7) / 8) * (2 * (T / 16)) = (16 * (T / 16)) * ((k + 7) / 8) := by ring
    have h5 : (16 * (T / 16)) * ((k + 7) / 8) ≤ T * ((k + 7) / 8) :=
      Nat.mul_le_mul_right _ (by omega)
    exact h1.trans (h3.trans (h4.le.trans h5))
  unfold chargedWith
  rw [Nat.mul_add]
  exact Nat.add_le_add hw hk

theorem charge_bound (T : ℕ) : charged T ≤ T * (G T + 3) := by
  simpa [charged] using chargedWith_bound 24 T

/-- `O(T log T)` prefill complexity for any fixed build charge parameter `k`. -/
theorem chargedWith_nlogn (k : ℕ) :
    (fun T : ℕ => (chargedWith k T : ℝ)) =O[atTop] fun T => (T : ℝ) * Real.log T := by
  have hh : (fun T : ℕ => (chargedWith k T : ℝ)) =O[atTop] fun T => (T : ℝ) * G T := by
    refine isBigO_iff.mpr ⟨(1 + (k + 7) / 8 : ℕ), Eventually.of_forall fun T => ?_⟩
    rw [Real.norm_of_nonneg (by positivity), Real.norm_of_nonneg (by positivity)]
    have hk : chargedWith k T ≤ (1 + (k + 7) / 8) * (T * G T) := by
      have hG : 1 ≤ G T := by unfold G; omega
      have hb := chargedWith_bound k T
      have h1 : G T + (k + 7) / 8 ≤ (1 + (k + 7) / 8) * G T := by
        rw [add_mul, one_mul]
        exact Nat.add_le_add_left (Nat.le_mul_of_pos_right _ (by omega)) _
      have hmul : T * (G T + (k + 7) / 8) ≤ (1 + (k + 7) / 8) * (T * G T) := by
        calc T * (G T + (k + 7) / 8) ≤ T * ((1 + (k + 7) / 8) * G T) := Nat.mul_le_mul_left T h1
          _ = (1 + (k + 7) / 8) * (T * G T) := by ring
      exact hb.trans hmul
    exact_mod_cast hk
  exact hh.trans ((isBigO_refl (fun T : ℕ => (T : ℝ)) atTop).mul logarithmic)

theorem charged_nlogn :
    (fun T : ℕ => (charged T : ℝ)) =O[atTop] fun T => (T : ℝ)*Real.log T :=
  chargedWith_nlogn 24

/-- Strictly subquadratic `o(T²)` prefill complexity for any fixed build charge parameter `k`. -/
theorem chargedWith_subquadratic (k : ℕ) :
    (fun T : ℕ => (chargedWith k T : ℝ)) =o[atTop] fun T => (T : ℝ) * T := by
  have h : (fun T : ℕ => Real.log T) =o[atTop] fun T => (T : ℝ) :=
    Real.isLittleO_log_id_atTop.comp_tendsto tendsto_natCast_atTop_atTop
  exact (chargedWith_nlogn k).trans_isLittleO ((isBigO_refl (fun T : ℕ => (T : ℝ)) atTop).mul_isLittleO h)

theorem charged_subquadratic :
    (fun T : ℕ => (charged T : ℝ)) =o[atTop] fun T => (T : ℝ)*T :=
  chargedWith_subquadratic 24

/-- Explicit crossover for any build-cost parameter `k ≤ 2048` (see `chargedWith_eventually_lt`
for arbitrary finite `k : ℕ`): `chargedWith k T < flat T < dense T` for all `T ≥ 4096`. -/
theorem chargedWith_crossover (k T : ℕ) (hk_le : k ≤ 2048) (h : 4096 ≤ T) :
    chargedWith k T < flat T ∧ flat T < dense T ∧ chargedWith k T < dense T := by
  have hlog : 12 ≤ Nat.log 2 T :=
    (Nat.log_pow (by decide : 1 < 2) 12).symm.le.trans (Nat.log_mono_right h)
  have hpow : ∀ j : ℕ, 12 ≤ j → 4 * (275 + 30 * (j + 1) + 256) < 2^j := by
    intro j hj
    induction j, hj using Nat.le_induction with
    | base => norm_num
    | succ j _ ih =>
      rw [pow_succ]
      linarith
  have hk := (hpow _ hlog).trans_le (Nat.pow_log_le_self 2 (by omega : T ≠ 0))
  have hm : Nat.log 2 (T / 16) ≤ Nat.log 2 T := Nat.log_mono_right (by omega)
  have hc : (k + 7) / 8 ≤ 256 := by omega
  have hu : 4 * (G T + (k + 7) / 8) < T + 1 := by unfold G depth; omega
  have hv : T * (4 * (G T + (k + 7) / 8)) < T * (T + 1) := Nat.mul_lt_mul_of_pos_left hu (by omega)
  rw [show T * (4 * (G T + (k + 7) / 8)) = 4 * (T * (G T + (k + 7) / 8)) by ring, ← dense_eq] at hv
  have hb := chargedWith_bound k T
  obtain ⟨h₁, _⟩ := flat_bounds T
  have hfd := flat_lt_dense T (by omega)
  exact ⟨by omega, hfd, by omega⟩

theorem charged_crossover (T : ℕ) (h : 4096 ≤ T) :
    charged T < flat T ∧ charged T < dense T := by
  obtain ⟨h1, _, h3⟩ := chargedWith_crossover 24 T (by omega) h
  exact ⟨h1, h3⟩

/-- Vanishing work ratios to both flat `P = 4` paging and dense attention for any fixed build
charge parameter `k`. -/
theorem chargedWith_ratios (k : ℕ) :
    Tendsto (fun T => (chargedWith k T : ℝ) / flat T) atTop (𝓝 0) ∧
    Tendsto (fun T => (chargedWith k T : ℝ) / dense T) atTop (𝓝 0) := by
  have hu (T : ℕ) : T*T ≤ 2*dense T := by rw [dense_eq]; exact Nat.mul_le_mul_left _ (by omega)
  exact ⟨ratio_limit (chargedWith k) flat 4 (chargedWith_subquadratic k) (Eventually.of_forall fun T => by
    have := hu T
    have := (flat_bounds T).1
    omega), ratio_limit (chargedWith k) dense 2 (chargedWith_subquadratic k) (Eventually.of_forall hu)⟩

/-- Eventual strict crossover `chargedWith k T < flat T < dense T` for ANY finite build-charge
constant `k : ℕ` (no upper bound on `k`). -/
theorem chargedWith_eventually_lt (k : ℕ) :
    ∀ᶠ T in atTop, chargedWith k T < flat T ∧ flat T < dense T := by
  have h1 := ((chargedWith_ratios k).1.eventually (gt_mem_nhds (by norm_num : (0 : ℝ) < 1)))
  filter_upwards [h1, eventually_ge_atTop 24] with T hr hT
  have hfd := flat_lt_dense T hT
  have hfpos : (0 : ℝ) < flat T := by
    have hdp : 0 < dense T := by have := dense_eq T; nlinarith
    have hfb := (flat_bounds T).1
    exact_mod_cast (by omega : 0 < flat T)
  have hlt : (chargedWith k T : ℝ) < flat T := (div_lt_one hfpos).mp hr
  exact ⟨by exact_mod_cast hlt, hfd⟩

theorem charged_ratios :
    Tendsto (fun T => (charged T : ℝ) / flat T) atTop (𝓝 0) ∧
    Tendsto (fun T => (charged T : ℝ) / dense T) atTop (𝓝 0) :=
  chargedWith_ratios 24

/-! Parent residuals use child residuals and demoted singletons only.
The same equation works for keys, values and additive features. -/
omit [NormedSpace ℝ E] in
theorem residual_merge {P Q A B C : Finset ℕ} (ha : A ⊆ P) (hb : B ⊆ Q)
    (hd : Disjoint P Q) (hc : C ⊆ A ∪ B) (v : ℕ → E) :
    ∑ i ∈ (P ∪ Q) \ C, v i =
      (∑ i ∈ P \ A, v i) + (∑ i ∈ Q \ B, v i) + ∑ i ∈ (A ∪ B) \ C, v i := by
  have hu := union_subset_union ha hb
  have h₁ := sum_sdiff (f := v) (hc.trans hu)
  have h₂ := sum_sdiff (f := v) hc
  have h₃ := sum_sdiff (f := v) ha
  have h₄ := sum_sdiff (f := v) hb
  rw [sum_union hd] at h₁
  rw [sum_union (Disjoint.mono ha hb hd)] at h₂
  apply add_right_cancel (b := ∑ i ∈ C, v i)
  rw [h₁, add_assoc, h₂, ← h₃, ← h₄]
  abel

/-- Binary-tree aligned dyadic token interval at base offset `base`, level `ℓ`, and block
index `j`: `Ico (base + (16 * 2^ℓ) * j) (base + (16 * 2^ℓ) * (j + 1))`. -/
def dyadicBlock (base ℓ j : ℕ) : Finset ℕ :=
  Ico (base + (16 * 2^ℓ) * j) (base + (16 * 2^ℓ) * (j + 1))

/-- Exact cardinality `16 * 2^ℓ` of `dyadicBlock base ℓ j`. -/
theorem dyadicBlock_card (base ℓ j : ℕ) : (dyadicBlock base ℓ j).card = 16 * 2^ℓ := by
  unfold dyadicBlock
  rw [Nat.card_Ico]
  have : base + 16 * 2^ℓ * (j + 1) = base + 16 * 2^ℓ * j + 16 * 2^ℓ := by ring
  omega

/-- Adjacent sibling blocks `2 * j` and `2 * j + 1` at level `ℓ` are pairwise disjoint. -/
theorem dyadicBlock_disjoint (base ℓ j : ℕ) :
    Disjoint (dyadicBlock base ℓ (2 * j)) (dyadicBlock base ℓ (2 * j + 1)) := by
  refine disjoint_left.mpr fun x hx hy => ?_
  have h1 := (mem_Ico.mp hx).2
  have h2 := (mem_Ico.mp hy).1
  omega

/-- Adjacent sibling blocks at level `ℓ` union identically to parent block `j` at level `ℓ + 1`. -/
theorem dyadicBlock_union (base ℓ j : ℕ) :
    dyadicBlock base ℓ (2 * j) ∪ dyadicBlock base ℓ (2 * j + 1) =
      dyadicBlock base (ℓ + 1) j := by
  unfold dyadicBlock
  have ha : base + 16 * 2^ℓ * (2 * j) ≤ base + 16 * 2^ℓ * (2 * j + 1) :=
    Nat.add_le_add_left (Nat.mul_le_mul_left _ (by omega)) _
  have hb : base + 16 * 2^ℓ * (2 * j + 1) ≤ base + 16 * 2^ℓ * (2 * j + 1 + 1) :=
    Nat.add_le_add_left (Nat.mul_le_mul_left _ (by omega)) _
  have h1 : base + 16 * 2^ℓ * (2 * j) = base + 16 * 2^(ℓ + 1) * j := by rw [pow_succ]; ring
  have h2 : base + 16 * 2^ℓ * (2 * j + 1 + 1) = base + 16 * 2^(ℓ + 1) * (j + 1) := by
    rw [pow_succ]; ring
  rw [Ico_union_Ico_eq_Ico ha hb, h1, h2]

/-- A dyadic block uniquely determines its `(level, index)` pair `(ℓ, j)` relative to `base`. -/
theorem dyadicBlock_injective (base ℓ₁ j₁ ℓ₂ j₂ : ℕ)
    (h : dyadicBlock base ℓ₁ j₁ = dyadicBlock base ℓ₂ j₂) : ℓ₁ = ℓ₂ ∧ j₁ = j₂ := by
  have hc : 16 * 2^ℓ₁ = 16 * 2^ℓ₂ := by
    rw [← dyadicBlock_card base ℓ₁ j₁, ← dyadicBlock_card base ℓ₂ j₂, h]
  have hpow : 2^ℓ₁ = 2^ℓ₂ := by omega
  have hℓ : ℓ₁ = ℓ₂ := Nat.pow_right_injective (by decide : 2 ≤ 2) hpow
  subst hℓ
  have hpos : 0 < 16 * 2^ℓ₁ := by positivity
  have hm1 : base + 16 * 2^ℓ₁ * j₁ ∈ dyadicBlock base ℓ₁ j₂ := by
    rw [← h]
    exact mem_Ico.mpr ⟨le_rfl, by nlinarith⟩
  have hm2 : base + 16 * 2^ℓ₁ * j₂ ∈ dyadicBlock base ℓ₁ j₁ := by
    rw [h]
    exact mem_Ico.mpr ⟨le_rfl, by nlinarith⟩
  have ha := (mem_Ico.mp hm1).1
  have hb := (mem_Ico.mp hm2).1
  have heq : 16 * 2^ℓ₁ * j₁ = 16 * 2^ℓ₁ * j₂ := by omega
  exact ⟨rfl, Nat.eq_of_mul_eq_mul_left hpos heq⟩

/-- Single bottom-up parent merge step selecting `9` distinct representatives strictly from
the union of the two children's promoted sets (`C ⊆ L ∪ R`) while preserving `Protect F`. -/
def treePickStep (F : Fin 9 → ℕ → ℝ) (base ℓ j : ℕ)
    (L : {A : Finset ℕ // A ⊆ dyadicBlock base ℓ (2 * j) ∧ A.card = 9 ∧
      Protect F (dyadicBlock base ℓ (2 * j)) A})
    (R : {A : Finset ℕ // A ⊆ dyadicBlock base ℓ (2 * j + 1) ∧ A.card = 9 ∧
      Protect F (dyadicBlock base ℓ (2 * j + 1)) A}) :
    {C : Finset ℕ // C ⊆ L.1 ∪ R.1 ∧ C ⊆ dyadicBlock base (ℓ + 1) j ∧ C.card = 9 ∧
      Protect F (dyadicBlock base (ℓ + 1) j) C} :=
  have hsub : L.1 ∪ R.1 ⊆ dyadicBlock base (ℓ + 1) j := by
    rw [← dyadicBlock_union]
    exact union_subset_union L.2.1 R.2.1
  have hdisj : Disjoint L.1 R.1 := Disjoint.mono L.2.1 R.2.1 (dyadicBlock_disjoint base ℓ j)
  have hcard : 9 ≤ (L.1 ∪ R.1).card := by
    rw [card_union_of_disjoint hdisj, L.2.2.1, R.2.2.1]
    decide
  have hprot : Protect F (dyadicBlock base (ℓ + 1) j) (L.1 ∪ R.1) := by
    rw [← dyadicBlock_union]
    exact merge_winners L.2.2.2 R.2.2.2
  have hex := fill_nine F hsub hcard hprot
  ⟨hex.choose, hex.choose_spec.1, hex.choose_spec.1.trans hsub, hex.choose_spec.2.1,
    hex.choose_spec.2.2⟩

/-- Recursively constructed bottom-up hierarchical promotion set on aligned dyadic blocks:
leaves (`ℓ = 0`) select `9` representatives covering all `9` priority winners via `fill_nine`,
and each parent (`ℓ + 1`) calls `treePickStep` on its two children (`⊆ left ∪ right`),
preserving `Protect F` inductively via `merge_winners`. -/
def treePickSpec (F : Fin 9 → ℕ → ℝ) (base : ℕ) :
    ∀ ℓ j : ℕ, {A : Finset ℕ // A ⊆ dyadicBlock base ℓ j ∧ A.card = 9 ∧
      Protect F (dyadicBlock base ℓ j) A}
  | 0, j =>
    have hcard : 9 ≤ (dyadicBlock base 0 j).card := by rw [dyadicBlock_card]; decide
    have hex := fill_nine F (Subset.rfl : dyadicBlock base 0 j ⊆ dyadicBlock base 0 j) hcard
      (fun _ _ hw => hw.1)
    ⟨hex.choose, hex.choose_spec⟩
  | ℓ + 1, j =>
    let S := treePickStep F base ℓ j (treePickSpec F base ℓ (2 * j))
      (treePickSpec F base ℓ (2 * j + 1))
    ⟨S.1, S.2.2.1, S.2.2.2.1, S.2.2.2.2⟩

/-- Promoted 9-token representative set chosen recursively by `treePickSpec` at `(ℓ, j)`. -/
def treePick (F : Fin 9 → ℕ → ℝ) (base ℓ j : ℕ) : Finset ℕ := (treePickSpec F base ℓ j).1

/-- Parent promotion set is a subset of the union of its two children's promotion sets. -/
theorem treePick_subset_children (F : Fin 9 → ℕ → ℝ) (base ℓ j : ℕ) :
    treePick F base (ℓ + 1) j ⊆
      treePick F base ℓ (2 * j) ∪ treePick F base ℓ (2 * j + 1) :=
  (treePickStep F base ℓ j (treePickSpec F base ℓ (2 * j))
    (treePickSpec F base ℓ (2 * j + 1))).2.1

/-- Total `Policy` lifting the recursive hierarchical `treePick F base` onto every aligned
dyadic block `dyadicBlock base ℓ j` (and falling back to `fill_nine` on non-dyadic sets of
size `≥ 16`). -/
def hierPolicy (F : Fin 9 → ℕ → ℝ) (base : ℕ) : Policy := fun P =>
  open scoped Classical in
  if h : ∃ ℓ j, P = dyadicBlock base ℓ j then
    treePick F base h.choose h.choose_spec.choose
  else if h16 : 16 ≤ P.card then
    (fill_nine F (Subset.rfl : P ⊆ P) (by omega) (fun _ _ hw => hw.1)).choose
  else ∅

/-- On every aligned dyadic block `dyadicBlock base ℓ j`, `hierPolicy` agrees identically with
the recursive bottom-up `treePick`. -/
theorem hierPolicy_eq_treePick (F : Fin 9 → ℕ → ℝ) (base ℓ j : ℕ) :
    hierPolicy F base (dyadicBlock base ℓ j) = treePick F base ℓ j := by
  classical
  have hex : ∃ ℓ' j', dyadicBlock base ℓ j = dyadicBlock base ℓ' j' := ⟨ℓ, j, rfl⟩
  rw [hierPolicy, dite_eq_left hex]
  obtain ⟨hℓ, hj⟩ := dyadicBlock_injective base ℓ j hex.choose hex.choose_spec.choose hex.choose_spec.choose_spec
  exact congrArg₂ (treePick F base) hℓ.symm hj.symm

/-- Complete hierarchical policy certificate: `hierPolicy F base` satisfies `Nine`, satisfies
`Protect F` on all eligible nodes, AND obeys recursive parent-subset consistency
`hierPolicy F base (dyadicBlock base (ℓ + 1) j) ⊆ left ∪ right` on every aligned sibling pair. -/
theorem hierPolicy_spec (F : Fin 9 → ℕ → ℝ) (base : ℕ) :
    Nine (hierPolicy F base) ∧
    (∀ P, 16 ≤ P.card → Protect F P (hierPolicy F base P)) ∧
    (∀ ℓ j, hierPolicy F base (dyadicBlock base (ℓ + 1) j) ⊆
      hierPolicy F base (dyadicBlock base ℓ (2 * j)) ∪
      hierPolicy F base (dyadicBlock base ℓ (2 * j + 1))) := by
  classical
  have hmain : ∀ P, 16 ≤ P.card →
      hierPolicy F base P ⊆ P ∧ (hierPolicy F base P).card = 9 ∧
        Protect F P (hierPolicy F base P) := by
    intro P hP
    by_cases hex : ∃ ℓ j, P = dyadicBlock base ℓ j
    · obtain ⟨ℓ, j, rfl⟩ := hex
      rw [hierPolicy_eq_treePick]
      exact (treePickSpec F base ℓ j).2
    · rw [hierPolicy, dite_eq_right hex, dite_eq_left hP]
      exact (fill_nine F (Subset.rfl : P ⊆ P) (by omega) (fun _ _ hw => hw.1)).choose_spec
  refine ⟨⟨fun P hP => (hmain P hP).1, fun P hP => (hmain P hP).2.1⟩,
    fun P hP => (hmain P hP).2.2, fun ℓ j => ?_⟩
  rw [hierPolicy_eq_treePick, hierPolicy_eq_treePick, hierPolicy_eq_treePick]
  exact treePick_subset_children F base ℓ j

omit [NormedSpace ℝ E] in
/-- Direct instantiation of `residual_merge` for the constructive hierarchical policy
`hierPolicy F base`: every parent residual sum equals the sum of its two child residual sums
plus the demoted child representatives, with zero descendant scans. -/
theorem hierPolicy_residual_merge (F : Fin 9 → ℕ → ℝ) (base ℓ j : ℕ) (v : ℕ → E) :
    let P := dyadicBlock base ℓ (2 * j)
    let Q := dyadicBlock base ℓ (2 * j + 1)
    let p := hierPolicy F base
    ∑ i ∈ dyadicBlock base (ℓ + 1) j \ p (dyadicBlock base (ℓ + 1) j), v i =
      (∑ i ∈ P \ p P, v i) + (∑ i ∈ Q \ p Q, v i) +
      ∑ i ∈ (p P ∪ p Q) \ p (dyadicBlock base (ℓ + 1) j), v i := by
  intro P Q p
  have hspec := hierPolicy_spec F base
  have hP : 16 ≤ P.card := by
    rw [dyadicBlock_card]
    have : 1 ≤ 2^ℓ := Nat.one_le_two_pow
    omega
  have hQ : 16 ≤ Q.card := by
    rw [dyadicBlock_card]
    have : 1 ≤ 2^ℓ := Nat.one_le_two_pow
    omega
  rw [← dyadicBlock_union]
  exact residual_merge (hspec.1.subset P hP) (hspec.1.subset Q hQ)
    (dyadicBlock_disjoint base ℓ j) (by rw [dyadicBlock_union]; exact hspec.2.2 ℓ j) v

private theorem wide_hierPolicy_uses_treePick (F : Fin 9 → ℕ → ℝ) (base ℓ k m₀ : ℕ) :
    ∀ g ∈ wide (hierPolicy F base) (base + (16 * 2^ℓ) * m₀) (16 * 2^ℓ) k,
      ∃ j', g ∈ piece (fun _ => treePick F base ℓ j') (dyadicBlock base ℓ j') := by
  induction k with
  | zero => intro g hg; simp [wide] at hg
  | succ k ih =>
    intro g hg
    rw [wide] at hg
    rcases mem_union.mp hg with h1 | h2
    · exact ih g h1
    · refine ⟨m₀ + k, ?_⟩
      have hblk : Ico (base + 16 * 2^ℓ * m₀ + 16 * 2^ℓ * k)
          (base + 16 * 2^ℓ * m₀ + 16 * 2^ℓ * (k + 1)) = dyadicBlock base ℓ (m₀ + k) := by
        unfold dyadicBlock
        congr 1 <;> ring
      rw [hblk] at h2
      simpa [piece, hierPolicy_eq_treePick] using h2

/-- Every remote cell emitted by `cut (hierPolicy F base) base d (16 * 2^ℓ) n` arises solely
from an aligned dyadic block `dyadicBlock base ℓ' j'` (so `groups (hierPolicy F (s + sinks m)) s m`
uses ONLY the recursive `treePick` hierarchy and never triggers the non-dyadic fallback). -/
theorem cut_hierPolicy_uses_treePick (F : Fin 9 → ℕ → ℝ) (base d ℓ n : ℕ) :
    ∀ g ∈ cut (hierPolicy F base) base d (16 * 2^ℓ) n,
      ∃ ℓ' j', g ∈ piece (fun _ => treePick F base ℓ' j') (dyadicBlock base ℓ' j') := by
  induction d generalizing ℓ n with
  | zero => intro g hg; simp [cut] at hg
  | succ d ih =>
    intro g hg
    rw [cut] at hg
    rcases mem_union.mp hg with h1 | h2
    · have hw : 16 * 2^ℓ * 2 = 16 * 2^(ℓ + 1) := by rw [pow_succ]; ring
      rw [hw] at h1
      exact ih (ℓ + 1) (older n) g h1
    · have hbase : base + 16 * 2^ℓ * 2 * older n = base + 16 * 2^ℓ * (2 * older n) := by ring
      rw [hbase] at h2
      obtain ⟨j', hj'⟩ := wide_hierPolicy_uses_treePick F base ℓ (keep n) (2 * older n) g h2
      exact ⟨ℓ, j', hj'⟩

/-! Inclusive absolute query coordinates, packed decoding and causal sinks. -/
theorem at_query (hp : Nine p) {s t T : ℕ} (h : s ≤ t) (ht : t < T) :
    Cover (groups p s (t+1-s)) (Icc s t) (cost (t+1-s)) ∧
    (groups p s (t+1-s)).card ≤ G T := by
  have hu := partition hp s (t+1-s)
  have hi : Ico s (s+(t+1-s)) = Icc s t := by ext i; simp; omega
  rw [hi] at hu
  exact ⟨hu,hu.size.le.trans (query_le (by omega))⟩

/-- Exact direct per-document sink membership equivalence (`O(S)` per query under `O(1)`
direct indexing `seg_start + i`, with zero `[B, T, N_s]` sink visibility mask). -/
theorem sink_address {s m i : ℕ} :
    i < 4 ∧ s+i < last s m ↔ s+i ∈ Ico s (s+sinks m) := by
  rw [mem_Ico]
  unfold last pages sinks
  omega

/-- Parameterized per-step decode work plus `k`-charged incremental tree closures is `O(log T)`. -/
theorem decodeWith_bound (k : ℕ) {T m : ℕ} (h : m < T) :
    cost (m + 1) + k * closures (depth T) m ≤ 275 + (30 + k) * depth T := by
  have h₁ := query_le (show m + 1 ≤ T by omega)
  have h₂ := (decode (depth T) m).2
  have h₃ : k * closures (depth T) m ≤ k * depth T := Nat.mul_le_mul_left k h₂
  unfold G at h₁
  nlinarith

theorem decode_bound {T m : ℕ} (h : m < T) :
    cost (m+1) + 24*closures (depth T) m ≤ 275 + 54*depth T :=
  decodeWith_bound 24 h

theorem packed_maintenance {D : ℕ} (len : Fin D → ℕ) (d : ℕ) :
    ∑ j, built d (len j) ≤ 2*((∑ j, len j)/16) := by
  have h : (∑ j, built d (len j)) ≤ ∑ j, 2*(len j/16) :=
    sum_le_sum fun j _ => (amortized d (len j)).2
  have hh : (∑ j, 16*(len j/16)) ≤ ∑ j, len j :=
    sum_le_sum fun j _ => by omega
  rw [← mul_sum] at h hh
  omega

end
end Chord.V73.GroupedPaged.Subquadratic
