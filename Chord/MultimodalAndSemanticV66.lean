/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Chord.SemanticPagingV66

/-!
# Chord v6.6 — Multimodal Understanding, Protected Delta, Typed Pointer, Q30 Reversibility, & Clos-3 Polar

This module (together with `Chord.SemanticPagingV66`) formally verifies the mathematical
contract of **Chord v6.6** (`trustLevel = 0`, zero `sorry`) across multimodal scheduling,
protected segmented Delta, pre-truncation compacted lexical planning, genuinely segmented
2-level prefix scans, checked Q30 reversibility, concrete end-to-end multimodal causality,
and finite-step matrix Newton–Schulz contraction:

1. **Completed-Event Visibility, Finite Schedule Validity, & Heterogeneous `LocalOp` (§1)**:
   - `EventMeta` with `(doc, event, span, isText, completed)` and `Permits a b`.
   - `LocalOp mi mj f` generalizing visibility to heterogeneous multi-stage operators
     (vision/media stems, summary emitters, fine memory, mixers, shear branches, terminal heads).
   - `ValidSchedule` enforcing completed observed inputs, within-document event monotonicity
     (supporting per-document event restart), document contiguity, singleton text events
     (inclusive input causality `j ≤ i` for next-token prediction), and shared-event span integrity.
   - Prefix-local metadata builder, completed-span bidirectional encoder locality, document-masked
     window (`nullKeyAttn_congr`) and ShortConv (`truncCausalConv_locality`) locality.
   - Exact winner-takes-all capacity-1 MoE noncausality witness AND positive token-local MoE theorem.

2. **Protected Householder Delta with Pre-Read Document Reset, Subunit/Scaled Normalization,
   Effective Gates, & Segmented Lag (§2)**:
   - Explicit pre-read reset `fromZero (docStart t) state` and exact equivalence to the zero-cost
     `(a'_t = if docStart t then 0 else a_t, q'_t = if docStart t then 0 else q_t)` encoding,
     immediately yielding `read = 0` at doc starts, arbitrary-incoming-state independence,
     chunkwise WY solver exactness across internal document boundaries (`wy_triangular_system_exact`),
     document-reset precedence over identity hold, and `LocalOp` visibility!
   - Subunit-key + exact identity-hold uniform energy bound, `normDiv` normalization bridge
     (instantiated on `projConjKey4`), concrete `protectedEffectiveGates` + `softBall_normSq_lt`,
     FP32-slack scaled-key bound `‖k‖² ≤ K, β K < 2`, segmented lag (`segmentedLagKey`,
     `segmentedLagBeta`), and an explicit nonzero `deltaFrom` decay-gap witness.

3. **Typed Lexical Suffix-Backoff Pointer, Cross-Document Context Guard, Pre-Filtered GPU Planner,
   Multi-CTA Associative Merge & Causal-Tree Segmented Scan, & Frozen Media Clock (§3)**:
   - Vocabulary-bounded `LexToken` (`isLex = true → tok < V ≤ 16383`), pre-truncation
     `typedSpecCandidates`, `IsTop2` characterization, prefix causality, sentinel-eviction witness,
     AND `>3` consecutive ineligible-predecessors witness (`5 7 5 [M] 5 [M] 5 [M] 5`).
   - Pre-filtered `typedGpuSuffixPlan` equivalence to `typedSuffixSpec`.
   - `typedContextValid` closing the cross-document contextual scoring leak (`H_{s-1-m}`),
     full `v66ContextualScore`, `v66SlotWeights`, `v66MixerPointer`, `v66DeepBonus`, concrete
     cross-document leak counterexample for v6.5 vs zero leak for v6.6.
   - Multi-CTA associative `mergeTop2` homomorphism & associativity, associative segmented
     `segMerge` & 2-level tiled scan equivalence, AND **non-associative causal-tree scan
     prefix independence** (eliminating V3's floating-point cancellation future leak bitwise!).
   - Fixed frozen-media-clock theorem for actual text queries following arbitrary media spans,
     `frozenLexEraseWeight_eq_clipped`, and actual `sigmoid 4.5` erasure witness.

4. **Continuous Multimodal `PreparedInput`, Exact Q30 Packing Equivalence, Persistent Packing,
   Split-Stack, Immutable Replay Condition, & End-to-End Causal + Reversible Execution (§5)**:
   - Stabilized `rmsNorm` coordinate bound (including zero inputs & per-channel gains) and exact
     `400×` safety headroom (`128 / 0.32 = 400`).
   - Exact BitVec 64 equivalence `isPacked (checkedPackInitial x x) ↔ ∀ i, -2^37 ≤ (x i).toInt < 2^37`.
   - `packedAdvance_stays_packed`, forced lossless widening on unaligned / out-of-range increments,
     `packedAdvance_append` split-stack identity, and necessary-and-sufficient replay theorem
     `seqShearEvenRev r (seqShearEvenFwd l (u, v)) = (u, v) ↔ seqShearDelta l v = seqShearDelta r v`.
   - Concrete `PreparedInput` (decoupling `x0`, `v0`, `mmMeta`, `lexical`, `route` from `emb(ids)`)
     and the **joint end-to-end multimodal execution theorem** proving BOTH observable-logit
     `LocalOp` causality AND bit-exact Q30 round-trip reversibility!

5. **Clos-3 `16×16` Finite-Step Newton–Schulz Spectral Invariant & Typed Leg-Moment Accounting (§6)**:
   - Finite-step cubic Newton–Schulz scalar invariant `s ∈ [0, 1] → (3s - s³)/2 ∈ [0, 1]`
     iterated for arbitrary step counts `T`.
   - Approximate-orthogonality spectral bound `|⟨x, (UᵀU - I)x⟩| ≤ δ ‖x‖² → ‖Ux‖² ≤ (1 + δ) ‖x‖²`
     plus positive-dimension exact isometry.
   - Typed persistent FP32 leg-moment structures (`Clos3PolarLegState`, `Clos3AdamLegState`),
     block count derived from `clos3Params_square`, and exact `257 / 512` ratio (`49.8046875%`
     persistent FP32 leg-moment savings for `0 < nBlocks`, separated from master weights,
     workspace, and non-leg params).
-/

namespace Chord

open scoped BigOperators

/-!
## Section 1: Completed-Event Visibility, Finite Schedule Validity, Heterogeneous `LocalOp`, & MoE
-/
section CompletedEventVisibility

/-- Event metadata attached to every position in a multimodal packed stream (`P0-2`).
Text tokens occupy singleton completed events; bidirectional media spans (e.g., an image
emitted by an external vision stem) share a single `(doc, event, span)` tuple once completed.
Note: For next-token prediction, inclusive input causality (`j ≤ i`) permits reading the
observed token at position `i` while predicting target `i + 1`. -/
structure EventMeta where
  /-- Packed document identifier (independent streams never interact). -/
  doc : ℕ
  /-- Completed-event timestamp within `doc` (may restart per document). -/
  event : ℕ
  /-- Span identifier (distinct spans / unfinished chunks cannot share an event). -/
  span : ℕ
  /-- `true` for discrete text tokens, `false` for continuous media summary/patch positions. -/
  isText : Bool
  /-- `true` iff this input position belongs to a completed observed event (excludes targets). -/
  completed : Bool
  deriving DecidableEq, Repr

/-- Visibility predicate between metadata entries: query metadata `a` may observe source `b`
iff they lie in the same document, `b` is completed, and `b.event ≤ a.event` (`P0-1`, `P0-2`). -/
def Permits (a b : EventMeta) : Prop :=
  b.doc = a.doc ∧ b.event ≤ a.event ∧ b.completed = true

instance instDecidablePermits (a b : EventMeta) : Decidable (Permits a b) := by
  unfold Permits; infer_instance

/-- Heterogeneous visibility-respecting operator (`P0-1`): output at `j : J` depends ONLY on
inputs `i : I` permitted by `Permits (mj j) (mi i)`. Works across vision stems, summary
compressors, fine-memory encoders, mixers, reversible shears, and terminal heads! -/
def LocalOp {I J X Y : Type*} (mi : I → EventMeta) (mj : J → EventMeta)
    (f : (I → X) → J → Y) : Prop :=
  ∀ x y j, (∀ i, Permits (mj j) (mi i) → x i = y i) → f x j = f y j

/-- Finite schedule validity predicate (`P0-2`):
1. Every observed input position in the schedule is completed (`completed = true`).
2. Within-document event monotonicity (allows per-document event counter restarts!).
3. Packed document contiguity (`i ≤ j ≤ k` and `doc i = doc k` implies `doc j = doc i`).
4. Singleton text events within each document (inclusive input causality for next-token prediction).
5. Shared-event span integrity (equal `(doc, event)` implies identical `span`). -/
structure ValidSchedule {N : ℕ} (m : Fin N → EventMeta) : Prop where
  all_completed : ∀ i : Fin N, (m i).completed = true
  doc_event_mono : ∀ i j : Fin N, i ≤ j → (m i).doc = (m j).doc → (m i).event ≤ (m j).event
  doc_contiguous : ∀ i j k : Fin N, i ≤ j → j ≤ k → (m i).doc = (m k).doc → (m j).doc = (m i).doc
  text_strict_before : ∀ r t : Fin N, r < t → (m r).doc = (m t).doc → (m t).isText = true →
    (m r).event < (m t).event
  text_strict_after : ∀ r t : Fin N, t < r → (m r).doc = (m t).doc → (m t).isText = true →
    (m t).event < (m r).event
  same_event_same_span : ∀ i j : Fin N, (m i).doc = (m j).doc → (m i).event = (m j).event →
    (m i).span = (m j).span

/-- Reflexivity of `Permits` on completed metadata. -/
theorem permits_refl {a : EventMeta} (hc : a.completed = true) : Permits a a :=
  ⟨rfl, le_rfl, hc⟩

/-- Transitivity of `Permits`: if `a` may see `b` and `b` may see `c`, then `a` may see `c`. -/
theorem permits_trans {a b c : EventMeta} (hab : Permits a b) (hbc : Permits b c) :
    Permits a c :=
  ⟨hbc.1.trans hab.1, le_trans hbc.2.1 hab.2.1, hbc.2.2⟩

/-- Document isolation: `Permits a b` implies `b.doc = a.doc`. -/
theorem permits_doc_eq {a b : EventMeta} (h : Permits a b) : b.doc = a.doc := h.1

/-- Under a valid schedule, a text position `i` can ONLY observe positions `j ≤ i` in the same
document (inclusive input causality for next-token prediction, `P2-1`). -/
theorem validSchedule_text_causal {N : ℕ} {m : Fin N → EventMeta} (hs : ValidSchedule m)
    {i j : Fin N} (ht : (m i).isText = true) (hp : Permits (m i) (m j)) : j ≤ i := by
  by_contra hlt
  have hij : i < j := lt_of_not_ge hlt
  have hstrict := hs.text_strict_after j i hij hp.1 ht
  exact absurd hp.2.1 (not_le_of_gt hstrict)

/-- Under a valid schedule, a future text token `j > i` can NEVER be visible to any earlier
position `i` (including earlier bidirectional media spans). -/
theorem validSchedule_no_future_text {N : ℕ} {m : Fin N → EventMeta} (hs : ValidSchedule m)
    {i j : Fin N} (hij : i < j) (ht : (m j).isText = true) : ¬ Permits (m i) (m j) := by
  intro hp
  have hstrict := hs.text_strict_before i j hij hp.1.symm ht
  exact absurd hp.2.1 (not_le_of_gt hstrict)

/-- Identity operator is `LocalOp` when every metadata entry is completed. -/
theorem localOp_id {I X : Type*} {m : I → EventMeta} (hc : ∀ i, (m i).completed = true) :
    LocalOp m m (fun x : I → X => x) :=
  fun _ _ j h => h j (permits_refl (hc j))

/-- Pointwise operator `j ↦ g j (x j)` is `LocalOp` when `m` is completed. -/
theorem localOp_pointwise {I X Y : Type*} {m : I → EventMeta}
    (hc : ∀ i, (m i).completed = true) (g : I → X → Y) :
    LocalOp m m (fun x j => g j (x j)) := by
  intro x y j h
  dsimp only
  rw [h j (permits_refl (hc j))]

/-- **Heterogeneous Composition Theorem (`P0-1`):**
Composing `f : (I → X) → (J → Y)` and `g : (J → Y) → (K → Z)` preserves `LocalOp` across
arbitrary index sets and representation types! -/
theorem localOp_comp {I J K X Y Z : Type*}
    {mi : I → EventMeta} {mj : J → EventMeta} {mk : K → EventMeta}
    {f : (I → X) → J → Y} {g : (J → Y) → K → Z}
    (hf : LocalOp mi mj f) (hg : LocalOp mj mk g) :
    LocalOp mi mk (fun x => g (f x)) := by
  intro x y k hxy
  apply hg (f x) (f y) k
  intro j hjk
  apply hf x y j
  intro i hij
  exact hxy i (permits_trans hjk hij)

/-- Pairing two `LocalOp` maps into a product stream preserves `LocalOp`. -/
theorem localOp_pair {I J X Y Z : Type*} {mi : I → EventMeta} {mj : J → EventMeta}
    {f : (I → X) → J → Y} {g : (I → X) → J → Z}
    (hf : LocalOp mi mj f) (hg : LocalOp mi mj g) :
    LocalOp mi mj (fun x j => (f x j, g x j)) := by
  intro x y j hxy
  exact Prod.ext (hf x y j hxy) (hg x y j hxy)

/-- An arbitrary-depth homogeneous stack of `LocalOp` layers preserves `LocalOp`. -/
theorem localOp_stack {I X : Type*} {m : I → EventMeta} (hc : ∀ i, (m i).completed = true)
    (layers : List ((I → X) → I → X)) (hall : ∀ op ∈ layers, LocalOp m m op) :
    LocalOp m m (layers.foldl (fun acc op => fun x => op (acc x)) id) := by
  suffices hgen : ∀ (ls : List ((I → X) → I → X)) (init : (I → X) → I → X),
      LocalOp m m init → (∀ op ∈ ls, LocalOp m m op) →
      LocalOp m m (ls.foldl (fun acc op => fun x => op (acc x)) init) by
    exact hgen layers id (localOp_id hc) hall
  intro ls
  induction ls with
  | nil => intro init hinit _; exact hinit
  | cons op rest ih =>
    intro init hinit hrest
    exact ih (fun x => op (init x))
      (localOp_comp hinit (hrest op (List.mem_cons_self ..)))
      (fun f hf => hrest f (List.mem_cons_of_mem _ hf))

/-- **Completed-Span Bidirectional Encoder Locality (`P0-1`):**
A bidirectional vision/audio encoder producing summary or fine features at index `j : J` from
all raw patches `i : I` sharing the exact same `(doc, event, span)` tuple (with `completed = true`)
satisfies `LocalOp mi mj`! -/
theorem completedSpanEncoder_local {I J X Y : Type*}
    {mi : I → EventMeta} {mj : J → EventMeta}
    (enc : (I → X) → J → Y)
    (hspan : ∀ x y j,
      (∀ i, (mi i).doc = (mj j).doc ∧ (mi i).event = (mj j).event ∧
            (mi i).span = (mj j).span ∧ (mi i).completed = true → x i = y i) →
      enc x j = enc y j) :
    LocalOp mi mj enc := by
  intro x y j hxy
  apply hspan x y j
  intro i ⟨hdoc, hev, _, hcomp⟩
  exact hxy i ⟨hdoc, le_of_eq hev, hcomp⟩

/-- **Prefix-Causal Metadata Builder Locality (`P0-2`):**
Any schedule metadata generator built from a finite prefix scan of input stream headers
(assigning doc IDs, span IDs, and event counters strictly from positions `0..t`) depends ONLY
on prefix headers `0..t`, ruling out future-dependent metadata generators! -/
def buildPrefixMeta {H : Type*} (step : EventMeta → H → EventMeta) (init : EventMeta)
    (hdr : ℕ → H) : ℕ → EventMeta
  | 0 => step init (hdr 0)
  | t + 1 => step (buildPrefixMeta step init hdr t) (hdr (t + 1))

theorem buildPrefixMeta_prefix_causal {H : Type*} (step : EventMeta → H → EventMeta)
    (init : EventMeta) {hdr₁ hdr₂ : ℕ → H} (t : ℕ)
    (hpre : ∀ i ≤ t, hdr₁ i = hdr₂ i) :
    buildPrefixMeta step init hdr₁ t = buildPrefixMeta step init hdr₂ t := by
  induction t with
  | zero => simp [buildPrefixMeta, hpre 0 le_rfl]
  | succ k ih =>
    simp only [buildPrefixMeta]
    rw [ih (fun i hi => hpre i (Nat.le_succ_of_le hi)), hpre (k + 1) le_rfl]

/-- **Document-Masked Window Attention Locality (`P0-1`, reusing `nullKeyAttn_congr`):**
Window attention at position `t` restricted to valid indices
`{j : Fin N | Permits (m t) (m j) ∧ j.val ≤ t.val ∧ t.val - j.val < W}` respects `LocalOp`! -/
theorem docMaskedWindow_local {N : ℕ} {m : Fin N → EventMeta} (W : ℕ)
    (s_null : ℝ) (scoreFn : (Fin N → ℝ) → ℕ → ℕ → ℝ)
    (hscore : ∀ x y (t : Fin N) (j : Fin N),
      Permits (m t) (m j) → (∀ i, Permits (m t) (m i) → x i = y i) →
      scoreFn x t.val j.val = scoreFn y t.val j.val) :
    LocalOp m m (fun (x : Fin N → ℝ) (t : Fin N) =>
      let validFin : Finset (Fin N) :=
        Finset.univ.filter (fun j => Permits (m t) (m j) ∧ j.val ≤ t.val ∧ t.val - j.val < W)
      let validNat : Finset ℕ := validFin.image Fin.val
      let extX : ℕ → ℝ := fun idx => if h : idx < N then x ⟨idx, h⟩ else 0
      nullKeyAttn validNat s_null (scoreFn x t.val) extX) := by
  intro x y t hxy
  dsimp only
  apply nullKeyAttn_congr
  intro idx hidx
  rcases Finset.mem_image.mp hidx with ⟨j, hj, rfl⟩
  have hp : Permits (m t) (m j) := (Finset.mem_filter.mp hj).2.1
  exact ⟨hscore x y t j hp hxy, by simp only [j.isLt, ↓reduceDIte]; exact hxy j hp⟩

/-- Set of positions in the packed stream sharing the document of `t : Fin N`. -/
def docPosSet {N : ℕ} (m : Fin N → EventMeta) (t : Fin N) : Finset ℕ :=
  (Finset.univ.filter (fun j : Fin N => (m j).doc = (m t).doc)).image Fin.val

theorem mem_docPosSet_self {N : ℕ} (m : Fin N → EventMeta) (t : Fin N) :
    t.val ∈ docPosSet m t :=
  Finset.mem_image.mpr ⟨t, Finset.mem_filter.mpr ⟨Finset.mem_univ t, rfl⟩, rfl⟩

/-- Start index of the contiguous document containing `t : Fin N`. -/
def docStartIdx {N : ℕ} (m : Fin N → EventMeta) (t : Fin N) : ℕ :=
  (docPosSet m t).min' ⟨t.val, mem_docPosSet_self m t⟩

theorem docStartIdx_le {N : ℕ} (m : Fin N → EventMeta) (t : Fin N) :
    docStartIdx m t ≤ t.val :=
  Finset.min'_le (docPosSet m t) t.val (mem_docPosSet_self m t)

/-- Every position `j` in `[docStartIdx m t, t.val]` under a `ValidSchedule` is permitted by `m t`. -/
theorem validSchedule_docInterval_permits {N : ℕ} {m : Fin N → EventMeta} (hs : ValidSchedule m)
    (t j : Fin N) (hlo : docStartIdx m t ≤ j.val) (hhi : j ≤ t) :
    Permits (m t) (m j) := by
  have hmin_mem : docStartIdx m t ∈ docPosSet m t := Finset.min'_mem (docPosSet m t) _
  rcases Finset.mem_image.mp hmin_mem with ⟨r0, hr0, hr0val⟩
  have hr0doc : (m r0).doc = (m t).doc := (Finset.mem_filter.mp hr0).2
  have hr0_le_j : r0 ≤ j := by change r0.val ≤ j.val; omega
  have hjdoc : (m j).doc = (m t).doc := by
    have := hs.doc_contiguous r0 j t hr0_le_j hhi hr0doc
    exact this.trans hr0doc
  exact ⟨hjdoc, hs.doc_event_mono j t hhi hjdoc, hs.all_completed j⟩

/-- **Document-Masked Causal ShortConv Locality (`P0-1`, reusing `truncCausalConv_locality`):**
Truncated causal width-`k` convolution starting at `t0 = docStartIdx m t` evaluated at local
offset `t.val - t0` (absolute position `t0 + (t.val - t0) = t.val`) respects `LocalOp m m`! -/
theorem docMaskedShortConv_local {N : ℕ} {m : Fin N → EventMeta} (hs : ValidSchedule m)
    (k : ℕ) (w : ℕ → ℝ) :
    LocalOp m m (fun (x : Fin N → ℝ) (t : Fin N) =>
      truncCausalConv k (docStartIdx m t) (t.val - docStartIdx m t) w
        (fun idx => if h : idx < N then x ⟨idx, h⟩ else 0)) := by
  intro x y t hxy
  have hle_start : docStartIdx m t ≤ t.val := docStartIdx_le m t
  refine truncCausalConv_locality k (docStartIdx m t) (t.val - docStartIdx m t) w ?_
  intro i hi_lo hi_hi
  have hi_le_t : i ≤ t.val := by omega
  have hiN : i < N := lt_of_le_of_lt hi_le_t t.isLt
  simp only [hiN, ↓reduceDIte]
  have hp : Permits (m t) (m ⟨i, hiN⟩) :=
    validSchedule_docInterval_permits hs t ⟨i, hiN⟩ hi_lo (Fin.mk_le_mk.mpr hi_le_t)
  exact hxy ⟨i, hiN⟩ hp

/-- **Exact Winner-Takes-All Capacity-1 Global MoE Noncausality Witness (`P1-1`):**
In a true capacity-1 expert over `{0, 1}`, ONLY the single winning token retains its value and
the other token is dropped to `0`. Perturbing future token `1` from `0` to `2` changes causal
token `0`'s output from `1` to `0`, proving global-capacity MoE violates `LocalOp`! -/
noncomputable def fullCap1MoE (x : Fin 2 → ℝ) (i : Fin 2) : ℝ :=
  if i.val = (if x ⟨0, by decide⟩ ≥ x ⟨1, by decide⟩ then 0 else 1) then x i else 0

theorem global_capacity1_moe_noncausal_witness :
    let m : Fin 2 → EventMeta := fun i => ⟨0, i.val, i.val, true, true⟩
    ¬ LocalOp m m fullCap1MoE := by
  dsimp only
  intro hloc
  let m : Fin 2 → EventMeta := fun i => ⟨0, i.val, i.val, true, true⟩
  let x : Fin 2 → ℝ := fun i => if i.val = 0 then 1 else 0
  let y : Fin 2 → ℝ := fun i => if i.val = 0 then 1 else 2
  have hagree : ∀ i : Fin 2, Permits (m ⟨0, by decide⟩) (m i) → x i = y i := by
    intro i hp
    have hi0 : i.val = 0 := Nat.eq_zero_of_le_zero hp.2.1
    dsimp only [x, y]
    simp [hi0]
  have heq := hloc x y ⟨0, by decide⟩ hagree
  have hx0 : fullCap1MoE x ⟨0, by decide⟩ = 1 := by
    simp [fullCap1MoE, x]
  have hy0 : fullCap1MoE y ⟨0, by decide⟩ = 0 := by
    simp [fullCap1MoE, y]
  linarith

/-- **Positive MoE Counterpart (`P1-1`):**
Deterministic token-local top-`k` MoE routing (routing and expert evaluation depend only on
each token's own hidden vector `x j`) strictly satisfies `LocalOp m m`! -/
theorem tokenLocalMoE_local {I X Y : Type*} {m : I → EventMeta}
    (hc : ∀ i, (m i).completed = true) (routeAndEval : X → Y) :
    LocalOp m m (fun (x : I → X) (j : I) => routeAndEval (x j)) :=
  localOp_pointwise hc (fun _ => routeAndEval)

end CompletedEventVisibility

/-!
## Section 2: Protected Householder Delta with Pre-Read Document Reset, Normalization, & Segmented Lag
-/
section ProtectedDeltaV66

/-- Pre-read state reset primitive (`P0-3`): zeroes the Delta state BEFORE reading `S_t q_t`
whenever `docStart = true`. -/
def fromZero {S : Type*} [Zero S] (start : Bool) (s : S) : S :=
  if start then 0 else s

/-- Matrix-vector read `S q` for `S : Fin m → Fin d → ℝ` and `q : Fin d → ℝ`. -/
def deltaMatVec {m d : ℕ} (S : Fin m → Fin d → ℝ) (q : Fin d → ℝ) : Fin m → ℝ :=
  fun r => ∑ j : Fin d, S r j * q j

/-- Segmented Delta recurrence with explicit **pre-read** document reset (`P0-3`).
At each step `t`: `pre := fromZero (docStart t) state`, `read := pre q_t`,
`next := deltaStep (a t) (β t) (k t) (v t) pre`. -/
def segmentedDeltaFrom {m d : ℕ} (docStart : ℕ → Bool) (S0 : Fin m → Fin d → ℝ)
    (a β : ℕ → ℝ) (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) : ℕ → Fin m → Fin d → ℝ
  | 0 => S0
  | t + 1 =>
    let pre := fromZero (docStart t) (segmentedDeltaFrom docStart S0 a β k v t)
    deltaStep (a t) (β t) (k t) (v t) pre

/-- Segmented pre-read output at step `t` (`P0-3`). -/
def segmentedDeltaRead {m d : ℕ} (docStart : ℕ → Bool) (S0 : Fin m → Fin d → ℝ)
    (a β : ℕ → ℝ) (q k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) (t : ℕ) : Fin m → ℝ :=
  deltaMatVec (fromZero (docStart t) (segmentedDeltaFrom docStart S0 a β k v t)) (q t)

/-- At every document start (`docStart t = true`), the pre-read output is IDENTICALLY `0` (`P0-3`). -/
theorem segmentedDeltaRead_docStart_zero {m d : ℕ} (docStart : ℕ → Bool)
    (S0 : Fin m → Fin d → ℝ) (a β : ℕ → ℝ) (q k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ)
    (t : ℕ) (hstart : docStart t = true) :
    segmentedDeltaRead docStart S0 a β q k v t = 0 := by
  funext r
  simp [segmentedDeltaRead, fromZero, hstart, deltaMatVec]

/-- Zero-cost algebraic encoding of pre-read document reset (`P0-3`):
masking `a' t = if docStart t then 0 else a t` and `q' t = if docStart t then 0 else q t`
reproduces `segmentedDeltaFrom` AND `segmentedDeltaRead` **identically** inside plain `deltaFrom`!
This immediately proves chunkwise WY exactness across internal document boundaries via
`chunkwise_state_unroll` and `wy_triangular_system_exact`, with ZERO change to the WY recurrence! -/
theorem segmentedDeltaFrom_eq_deltaFrom_masked {m d : ℕ} (docStart : ℕ → Bool)
    (S0 : Fin m → Fin d → ℝ) (a β : ℕ → ℝ) (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) (t : ℕ) :
    segmentedDeltaFrom docStart S0 a β k v t =
      deltaFrom S0 (fun i => if docStart i then 0 else a i) β k v t := by
  induction t with
  | zero => rfl
  | succ n ih =>
    simp only [segmentedDeltaFrom, deltaFrom, ih]
    cases hd : docStart n
    · simp [fromZero]
    · funext r j
      simp [fromZero, deltaStep, matVec]

theorem segmentedDeltaRead_eq_deltaFrom_masked {m d : ℕ} (docStart : ℕ → Bool)
    (S0 : Fin m → Fin d → ℝ) (a β : ℕ → ℝ) (q k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) (t : ℕ) :
    segmentedDeltaRead docStart S0 a β q k v t =
      deltaMatVec (deltaFrom S0 (fun i => if docStart i then 0 else a i) β k v t)
        (if docStart t then 0 else q t) := by
  rw [segmentedDeltaRead, segmentedDeltaFrom_eq_deltaFrom_masked]
  cases hd : docStart t
  · simp [fromZero]
  · funext r
    simp [fromZero, deltaMatVec]

/-- **Document-Reset Incoming-State Independence (`P0-3`):**
For ANY two arbitrary incoming states `S1, S2` entering step `t0`, if `docStart t0 = true`
and inputs agree from `t0` onward, then ALL subsequent states (`t > t0`) and ALL reads (`t ≥ t0`)
are identically equal! -/
theorem segmentedDelta_reset_indep {m d : ℕ} (docStart : ℕ → Bool)
    (S1 S2 : Fin m → Fin d → ℝ) (a β : ℕ → ℝ) (q k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ)
    (t0 : ℕ) (hstart : docStart t0 = true) :
    (∀ dt : ℕ, segmentedDeltaFrom docStart S1 a β k v (t0 + 1 + dt) =
               segmentedDeltaFrom docStart S2 a β k v (t0 + 1 + dt)) ∧
    (∀ dt : ℕ, segmentedDeltaRead docStart S1 a β q k v (t0 + dt) =
               segmentedDeltaRead docStart S2 a β q k v (t0 + dt)) := by
  have hst : ∀ dt : ℕ, segmentedDeltaFrom docStart S1 a β k v (t0 + 1 + dt) =
      segmentedDeltaFrom docStart S2 a β k v (t0 + 1 + dt) := by
    intro dt
    induction dt with
    | zero =>
      simp [segmentedDeltaFrom, fromZero, hstart]
    | succ r ih =>
      have hidx : t0 + 1 + (r + 1) = (t0 + 1 + r) + 1 := by omega
      rw [hidx]
      simp [segmentedDeltaFrom, ih]
  refine ⟨hst, fun dt => ?_⟩
  cases dt with
  | zero =>
    simp [segmentedDeltaRead, fromZero, hstart]
  | succ r =>
    have hidx : t0 + (r + 1) = t0 + 1 + r := by omega
    rw [hidx]
    simp [segmentedDeltaRead, hst r]

/-- Exact identity-hold step (`a = 1, β = 0`): leaves the Householder Delta state unchanged
with zero decay and zero write interference. -/
theorem deltaStep_identity_hold {m d : ℕ} (k : Fin d → ℝ) (v : Fin m → ℝ)
    (S : Fin m → Fin d → ℝ) :
    deltaStep 1 0 k v S = S := by
  funext r j
  simp [deltaStep]

/-- Exact protected-span preservation across `L` consecutive identity-hold steps. -/
theorem deltaRun_protected_span_exact {m d : ℕ} (a β : ℕ → ℝ)
    (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) (t0 L : ℕ)
    (hhold : ∀ t, t0 ≤ t → t < t0 + L → a t = 1 ∧ β t = 0) :
    deltaRun a β k v (t0 + L) = deltaRun a β k v t0 := by
  induction L with
  | zero => simp
  | succ n ih =>
    have hsub : ∀ t, t0 ≤ t → t < t0 + n → a t = 1 ∧ β t = 0 :=
      fun t h1 h2 => hhold t h1 (by omega)
    have hlast := hhold (t0 + n) (by omega) (by omega)
    have hstep : t0 + (n + 1) = (t0 + n) + 1 := by omega
    rw [hstep, deltaRun, hlast.1, hlast.2, deltaStep_identity_hold, ih hsub]

/-- Single-row energy bound for subunit keys (`‖k‖₂² ≤ 1`), handling zero keys cleanly. -/
theorem deltaStep_row_normSq_subunit {d : ℕ} {a β : ℝ} (k : Fin d → ℝ) (v : ℝ)
    (x : Fin d → ℝ) (hk : normSq k ≤ 1) (hβ0 : 0 ≤ β) (hβ2 : β < 2) :
    normSq (fun j => a * x j + β * (v - a * ∑ i : Fin d, x i * k i) * k j) ≤
      a ^ 2 * normSq x + (β / (2 - β)) * v ^ 2 := by
  set s := ∑ i : Fin d, x i * k i
  set e := β * (v - a * s)
  have hexp : normSq (fun j => a * x j + e * k j) =
      a ^ 2 * normSq x + 2 * a * e * s + e ^ 2 * normSq k := by
    unfold normSq
    have h1 : ∀ j : Fin d, (a * x j + e * k j) ^ 2 =
        a ^ 2 * (x j) ^ 2 + 2 * a * e * (x j * k j) + e ^ 2 * (k j) ^ 2 := fun j => by ring
    simp_rw [h1, Finset.sum_add_distrib, ← Finset.mul_sum]
    rfl
  rw [hexp]
  have h1 : e ^ 2 * normSq k ≤ e ^ 2 := by nlinarith [sq_nonneg e]
  have h2 : 2 * a * e * s + e ^ 2 ≤ (β / (2 - β)) * v ^ 2 := by
    have hden : 0 < 2 - β := by linarith
    have hdiff : (β / (2 - β)) * v ^ 2 - (2 * a * e * s + e ^ 2) =
        β * (2 - β) * (a * s - (1 - β) / (2 - β) * v) ^ 2 := by
      dsimp only [e]
      field_simp [ne_of_gt hden]
      ring
    have hnn : 0 ≤ β * (2 - β) * (a * s - (1 - β) / (2 - β) * v) ^ 2 := by positivity
    linarith
  linarith

/-- One-step Frobenius energy bound for Householder Delta with subunit key `‖k‖₂² ≤ 1`. -/
theorem householder_delta_energy_step_subunit {m d : ℕ} {a β : ℝ} (k : Fin d → ℝ)
    (v : Fin m → ℝ) (S : Fin m → Fin d → ℝ)
    (hk : normSq k ≤ 1) (hβ0 : 0 ≤ β) (hβ2 : β < 2) :
    frobSq (deltaStep a β k v S) ≤
      a ^ 2 * frobSq S + (β / (2 - β)) * normSq v := by
  have hrow : ∀ r : Fin m,
      normSq (deltaStep a β k v S r) =
        normSq (fun j => a * S r j + β * (v r - a * ∑ i : Fin d, S r i * k i) * k j) := by
    intro r
    unfold normSq deltaStep matVec
    refine Finset.sum_congr rfl (fun j _ => by ring)
  unfold frobSq normSq
  calc
    ∑ r : Fin m, ∑ j : Fin d, (deltaStep a β k v S r j) ^ 2
        = ∑ r : Fin m, normSq (deltaStep a β k v S r) := rfl
    _ = ∑ r : Fin m, normSq (fun j => a * S r j + β * (v r - a * ∑ i : Fin d, S r i * k i) * k j) :=
          Finset.sum_congr rfl (fun r _ => hrow r)
    _ ≤ ∑ r : Fin m, (a ^ 2 * normSq (S r) + (β / (2 - β)) * (v r) ^ 2) :=
          Finset.sum_le_sum (fun r _ => deltaStep_row_normSq_subunit k (v r) (S r) hk hβ0 hβ2)
    _ = a ^ 2 * ∑ r : Fin m, ∑ j : Fin d, (S r j) ^ 2 + (β / (2 - β)) * ∑ r : Fin m, (v r) ^ 2 := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]; rfl

/-- **FP32-Slack Generalized Key-Norm Energy Step (`P1-3`):**
For ANY positive key-norm ceiling `K > 0` (covering FP32 rounded normalization such as
`K = 1.000001` where seven ones round to `‖k‖₂² ≈ 1.000000125`), whenever `‖k‖₂² ≤ K`,
`0 ≤ β`, and `β * K < 2`, the one-step Frobenius energy satisfies:
`‖S'‖_F² ≤ a² ‖S‖_F² + (β / (2 - β * K)) * ‖v‖₂²`. -/
theorem householder_delta_energy_step_scaled_key {m d : ℕ} {a β K : ℝ}
    (k : Fin d → ℝ) (v : Fin m → ℝ) (S : Fin m → Fin d → ℝ)
    (hK : 0 < K) (hk : normSq k ≤ K) (hβ0 : 0 ≤ β) (hβK : β * K < 2) :
    frobSq (deltaStep a β k v S) ≤
      a ^ 2 * frobSq S + (β / (2 - β * K)) * normSq v := by
  set sK := Real.sqrt K
  have hsK_pos : 0 < sK := Real.sqrt_pos.mpr hK
  have hsK_sq : sK ^ 2 = K := Real.sq_sqrt (le_of_lt hK)
  let k' : Fin d → ℝ := fun j => k j / sK
  let v' : Fin m → ℝ := fun r => v r / sK
  have hk' : normSq k' ≤ 1 := by
    unfold normSq
    have hdiv : ∑ j : Fin d, (k j / sK) ^ 2 = normSq k / K := by
      unfold normSq
      simp_rw [div_pow, hsK_sq, div_eq_mul_inv, ← Finset.sum_mul]
    rw [hdiv, div_le_one hK]
    exact hk
  have hstep_eq : deltaStep a β k v S = deltaStep a (β * K) k' v' S := by
    funext r j
    unfold deltaStep matVec
    dsimp only [k', v']
    have hsum : ∑ i : Fin d, S r i * (k i / sK) = (∑ i : Fin d, S r i * k i) / sK := by
      simp_rw [div_eq_mul_inv, ← mul_assoc, ← Finset.sum_mul]
    rw [hsum]
    have hne : sK ≠ 0 := ne_of_gt hsK_pos
    field_simp [hne]
    rw [hsK_sq]
    ring
  rw [hstep_eq]
  have hbound := householder_delta_energy_step_subunit (a := a) k' v' S hk' (by positivity) hβK
  have hv' : normSq v' = normSq v / K := by
    unfold normSq
    dsimp only [v']
    simp_rw [div_pow, hsK_sq, div_eq_mul_inv, ← Finset.sum_mul]
  rw [hv'] at hbound
  have hcoef : (β * K) / (2 - β * K) * (normSq v / K) = (β / (2 - β * K)) * normSq v := by
    have hne : K ≠ 0 := ne_of_gt hK
    field_simp [hne]
  linarith

/-- **Stabilized L2 Normalization Bridge (`P1-2`):**
`F.normalize(u, dim=-1, eps=ε)` produces a vector with exact squared norm `≤ 1` on EVERY input
(including zero vectors!), instantiating the subunit-key hypothesis for `projConjKey4`. -/
noncomputable def normDiv {d : ℕ} (ε : ℝ) (u : Fin d → ℝ) : Fin d → ℝ :=
  fun i => u i / max (Real.sqrt (normSq u)) ε

theorem normDiv_normSq_le_one {d : ℕ} (u : Fin d → ℝ) {ε : ℝ} (hε : 0 < ε) :
    normSq (normDiv ε u) ≤ 1 := by
  set denom := max (Real.sqrt (normSq u)) ε
  have hden_pos : 0 < denom := lt_of_lt_of_le hε (le_max_right _ _)
  have hsq_le : normSq u ≤ denom ^ 2 := by
    have h1 : Real.sqrt (normSq u) ≤ denom := le_max_left _ _
    have h2 := pow_le_pow_left₀ (Real.sqrt_nonneg _) h1 2
    rwa [Real.sq_sqrt (normSq_nonneg_v66 u)] at h2
  have hcalc : normSq (normDiv ε u) = normSq u / denom ^ 2 := by
    unfold normSq normDiv
    simp_rw [div_pow, div_eq_mul_inv, ← Finset.sum_mul]
    rfl
  rw [hcalc, div_le_one (sq_pos_of_pos hden_pos)]
  exact hsq_le

/-- Concrete effective protected-Delta gate pair (`P0-3`, `P1-2`):
Document reset (`docStart = true`) strictly takes precedence over identity hold (`protect = true`):
- `docStart = true`  → `a = 0` (previous document erased), `β = if protect then 0 else βmax * sigmoid br`
- `docStart = false ∧ protect = true` → `(a = 1, β = 0)` (exact identity hold)
- otherwise → `(amax * sigmoid ar, βmax * sigmoid br)` (normal active step). -/
noncomputable def protectedEffectiveGates (docStart protect : Bool)
    (amax βmax ar br : ℝ) : ℝ × ℝ :=
  (if docStart then 0 else if protect then 1 else amax * sigmoid ar,
   if protect then 0 else βmax * sigmoid br)

/-- **Uniform Energy Bound for Segmented Protected Delta (`P0-3`, `P1-2`):**
Survives arbitrary combinations of pre-read document resets, exact `(a = 1, β = 0)` identity holds,
and active contractive steps with subunit keys (`normDiv ε (projConjKey4 ...)`) and `softBall` values! -/
theorem segmentedDelta_uniform_bound_protected {m d : ℕ}
    (docStart protect : ℕ → Bool)
    {amax βmax M : ℝ} (ha0 : 0 ≤ amax) (ha1 : amax < 1)
    (hβ0 : 0 ≤ βmax) (hβ2 : βmax < 2) (hM : 0 ≤ M)
    (ar br : ℕ → ℝ) (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ)
    (hk : ∀ t, normSq (k t) ≤ 1) (hv : ∀ t, normSq (v t) ≤ M) :
    let aEff : ℕ → ℝ := fun t => (protectedEffectiveGates (docStart t) (protect t) amax βmax (ar t) (br t)).1
    let βEff : ℕ → ℝ := fun t => (protectedEffectiveGates (docStart t) (protect t) amax βmax (ar t) (br t)).2
    let B : ℝ := (βmax / ((2 - βmax) * (1 - amax ^ 2))) * M
    ∀ t : ℕ, frobSq (segmentedDeltaFrom docStart 0 aEff βEff k v t) ≤ B := by
  dsimp only
  set aEff : ℕ → ℝ := fun t => (protectedEffectiveGates (docStart t) (protect t) amax βmax (ar t) (br t)).1
  set βEff : ℕ → ℝ := fun t => (protectedEffectiveGates (docStart t) (protect t) amax βmax (ar t) (br t)).2
  set B : ℝ := (βmax / ((2 - βmax) * (1 - amax ^ 2))) * M
  have h1a : 0 < 1 - amax ^ 2 := by nlinarith
  have h2b : 0 < 2 - βmax := by linarith
  have hB_nn : 0 ≤ B := by positivity
  intro t
  induction t with
  | zero =>
    have h0 : frobSq (0 : Fin m → Fin d → ℝ) = 0 := by simp [frobSq]
    simpa [segmentedDeltaFrom, h0] using hB_nn
  | succ n ih =>
    simp only [segmentedDeltaFrom]
    set pre := fromZero (docStart n) (segmentedDeltaFrom docStart 0 aEff βEff k v n)
    have hpre : frobSq pre ≤ B := by
      cases hd : docStart n
      · simpa [pre, fromZero, hd] using ih
      · have h0 : frobSq (0 : Fin m → Fin d → ℝ) = 0 := by simp [frobSq]
        simpa [pre, fromZero, hd, h0] using hB_nn
    have hsa_pos : 0 < sigmoid (ar n) := sigmoid_pos (ar n)
    have hsa_lt : sigmoid (ar n) < 1 := sigmoid_lt_one (ar n)
    have hsb_pos : 0 < sigmoid (br n) := sigmoid_pos (br n)
    have hsb_lt : sigmoid (br n) < 1 := sigmoid_lt_one (br n)
    cases hp : protect n
    · have hβ_nn : 0 ≤ βEff n := by
        dsimp only [βEff, protectedEffectiveGates]; simp [hp]; positivity
      have hβ_le : βEff n ≤ βmax := by
        dsimp only [βEff, protectedEffectiveGates]; simp [hp]
        nlinarith
      have ha_sq : (aEff n) ^ 2 ≤ amax ^ 2 := by
        cases hd : docStart n
        · dsimp only [aEff, protectedEffectiveGates]; simp [hd, hp]
          have h1 : 0 ≤ amax * sigmoid (ar n) := by positivity
          have h2 : amax * sigmoid (ar n) ≤ amax := by nlinarith
          nlinarith
        · dsimp only [aEff, protectedEffectiveGates]; simp [hd]; nlinarith
      have hstep := householder_delta_energy_step_subunit (a := aEff n) (k n) (v n) pre (hk n) hβ_nn (by linarith)
      have hfrac : βEff n / (2 - βEff n) ≤ βmax / (2 - βmax) := by
        rw [div_le_div_iff₀ (by linarith) h2b]; nlinarith
      have hv_bound : (βEff n / (2 - βEff n)) * normSq (v n) ≤ (βmax / (2 - βmax)) * M :=
        mul_le_mul hfrac (hv n) (normSq_nonneg_v66 (v n)) (by positivity)
      have hfrob_nn : 0 ≤ frobSq pre :=
        Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => sq_nonneg _))
      have ha_bound : (aEff n) ^ 2 * frobSq pre ≤ amax ^ 2 * B :=
        mul_le_mul ha_sq hpre hfrob_nn (sq_nonneg amax)
      have hclose : amax ^ 2 * B + (βmax / (2 - βmax)) * M = B := by
        dsimp only [B]
        field_simp [ne_of_gt h2b, ne_of_gt h1a]
        ring
      linarith
    · cases hd : docStart n
      · have ha1' : aEff n = 1 := by simp [aEff, protectedEffectiveGates, hd, hp]
        have hβ0' : βEff n = 0 := by simp [βEff, protectedEffectiveGates, hp]
        rw [ha1', hβ0', deltaStep_identity_hold]
        exact hpre
      · have ha0' : aEff n = 0 := by simp [aEff, protectedEffectiveGates, hd]
        have hβ0' : βEff n = 0 := by simp [βEff, protectedEffectiveGates, hp]
        have hzero : deltaStep 0 0 (k n) (v n) pre = 0 := by
          funext r j; simp [deltaStep]
        rw [ha0', hβ0', hzero]
        have h0 : frobSq (0 : Fin m → Fin d → ℝ) = 0 := by simp [frobSq]
        linarith

/-- **Document-Start Boundary Flag (`P0-3`, `P1-2`):**
`true` at `t = 0`, at every out-of-range index, and whenever `(m t).doc ≠ (m (t - 1)).doc`. -/
def docStartBool {N : ℕ} (m : Fin N → EventMeta) (t : ℕ) : Bool :=
  if h : t < N then
    if ht : t = 0 then true
    else decide ((m ⟨t, h⟩).doc ≠ (m ⟨t - 1, by omega⟩).doc)
  else true

/-- Under a `ValidSchedule`, the start index `docStartIdx m t` of `t`'s document always has
`docStartBool m (docStartIdx m t) = true`. -/
theorem docStartBool_docStartIdx {N : ℕ} {m : Fin N → EventMeta} (t : Fin N) :
    docStartBool m (docStartIdx m t) = true := by
  have hle : docStartIdx m t ≤ t.val := docStartIdx_le m t
  have hlt : docStartIdx m t < N := lt_of_le_of_lt hle t.isLt
  unfold docStartBool
  simp only [hlt, ↓reduceDIte]
  split_ifs with h0
  · rfl
  · simp only [decide_eq_true_eq]
    have hmin_mem : docStartIdx m t ∈ docPosSet m t := Finset.min'_mem (docPosSet m t) _
    rcases Finset.mem_image.mp hmin_mem with ⟨r0, hr0, hr0val⟩
    have hr0doc : (m r0).doc = (m t).doc := (Finset.mem_filter.mp hr0).2
    have hdoc_t0 : (m ⟨docStartIdx m t, hlt⟩).doc = (m t).doc := by
      have heq : (⟨docStartIdx m t, hlt⟩ : Fin N) = r0 := Fin.ext hr0val.symm
      rw [heq]; exact hr0doc
    intro hsame
    have hprev_doc : (m ⟨docStartIdx m t - 1, by omega⟩).doc = (m t).doc :=
      hsame.symm.trans hdoc_t0
    have hprev_mem : docStartIdx m t - 1 ∈ docPosSet m t :=
      Finset.mem_image.mpr ⟨⟨docStartIdx m t - 1, by omega⟩,
        Finset.mem_filter.mpr ⟨Finset.mem_univ _, hprev_doc⟩, rfl⟩
    have hmin_le : docStartIdx m t ≤ docStartIdx m t - 1 :=
      Finset.min'_le (docPosSet m t) (docStartIdx m t - 1) hprev_mem
    omega

/-- **Document-Segmented Width-4 Conjunctive ShortConv (`P0-3`, `P1-2`, closes R2 §4.2):**
Unlike v6.5's unsegmented `conjConv4` (starting at `0`), starts each causal convolution at
`t0 = docStartIdx m t`, preventing prior-document hidden states from leaking into `k_t, v_t`! -/
noncomputable def segConjConv4 {N : ℕ} (m : Fin N → EventMeta)
    (wa wb wc : ℕ → ℝ) (m2 m3 : ℝ) (x : Fin N → ℝ) (t : Fin N) : ℝ :=
  let extX : ℕ → ℝ := fun idx => if h : idx < N then x ⟨idx, h⟩ else 0
  let t0 := docStartIdx m t
  conj3 Real.tanh m2 m3
    (truncCausalConv 4 t0 (t.val - t0) wa extX)
    (truncCausalConv 4 t0 (t.val - t0) wb extX)
    (truncCausalConv 4 t0 (t.val - t0) wc extX)

/-- Channelwise document-segmented width-4 conjunctive ShortConv on `Fin N → Fin d → ℝ`. -/
noncomputable def segConjConv4Vec {N d : ℕ} (m : Fin N → EventMeta)
    (wa wb wc : ℕ → ℝ) (m2 m3 : ℝ) (x : Fin N → Fin d → ℝ) (t : Fin N) : Fin d → ℝ :=
  fun j => segConjConv4 m wa wb wc m2 m3 (fun s => x s j) t

/-- **Single-Pass Document-Segmented Runtime Delta Key (`P1-2`, closes R2 §4.2):**
Projects `x` by `W`, applies document-segmented `segConjConv4Vec m`, and divides ONCE by
`max(‖u‖₂, 10⁻⁶)` via `normDiv (1 / 1000000)` — exact correspondence with `models_chord_v66.py`! -/
noncomputable def segProjConjKey4 {N dIn d : ℕ} (m : Fin N → EventMeta)
    (W : Fin d → Fin dIn → ℝ) (wa wb wc : ℕ → ℝ) (m2 m3 : ℝ)
    (x : Fin N → Fin dIn → ℝ) (t : Fin N) : Fin d → ℝ :=
  let lin : Fin N → Fin d → ℝ := fun s j => ∑ c : Fin dIn, W j c * x s c
  normDiv (1 / 1000000 : ℝ) (segConjConv4Vec m wa wb wc m2 m3 lin t)

/-- Document-segmented runtime SoftBall Delta value (`P1-2`, closes R2 §4.2). -/
noncomputable def segProjSoftBallVal {N dIn mDim : ℕ} (m : Fin N → EventMeta) (R : ℝ)
    (Wv : Fin mDim → Fin dIn → ℝ) (wa wb wc : ℕ → ℝ) (m2 m3 : ℝ)
    (x : Fin N → Fin dIn → ℝ) (t : Fin N) : Fin mDim → ℝ :=
  let lin : Fin N → Fin mDim → ℝ := fun s i => ∑ c : Fin dIn, Wv i c * x s c
  softBall R (segConjConv4Vec m wa wb wc m2 m3 lin t)

/-- Single-pass subunit norm bound for legacy `projConjKey4` (no double normalization, `P1-2`). -/
theorem projConjKey4_normSq_le_one {dIn d : ℕ}
    (W : Fin d → Fin dIn → ℝ) (wa wb wc : ℕ → ℝ) (m2 m3 : ℝ)
    (x : ℕ → Fin dIn → ℝ) (t : ℕ) :
    normSq (projConjKey4 W wa wb wc m2 m3 x t) ≤ 1 := by
  unfold projConjKey4
  exact normDiv_normSq_le_one _ (by norm_num : (0 : ℝ) < 1 / 1000000)

/-- Single-pass subunit norm bound for document-segmented `segProjConjKey4` (`P1-2`). -/
theorem segProjConjKey4_normSq_le_one {N dIn d : ℕ} (m : Fin N → EventMeta)
    (W : Fin d → Fin dIn → ℝ) (wa wb wc : ℕ → ℝ) (m2 m3 : ℝ)
    (x : Fin N → Fin dIn → ℝ) (t : Fin N) :
    normSq (segProjConjKey4 m W wa wb wc m2 m3 x t) ≤ 1 :=
  normDiv_normSq_le_one _ (by norm_num : (0 : ℝ) < 1 / 1000000)

/-- Locality of document-segmented `segConjConv4Vec` under `ValidSchedule m` (`P0-3`, `P1-2`). -/
theorem segConjConv4Vec_local {N d : ℕ} {m : Fin N → EventMeta} (hs : ValidSchedule m)
    (wa wb wc : ℕ → ℝ) (m2 m3 : ℝ) :
    LocalOp m m (segConjConv4Vec m wa wb wc m2 m3 (d := d)) := by
  intro x y t hagree
  funext j
  unfold segConjConv4Vec segConjConv4
  dsimp only
  have hconv : ∀ w : ℕ → ℝ,
      truncCausalConv 4 (docStartIdx m t) (t.val - docStartIdx m t) w
        (fun idx => if h : idx < N then x ⟨idx, h⟩ j else 0) =
      truncCausalConv 4 (docStartIdx m t) (t.val - docStartIdx m t) w
        (fun idx => if h : idx < N then y ⟨idx, h⟩ j else 0) := fun w =>
    docMaskedShortConv_local hs 4 w (fun s => x s j) (fun s => y s j) t
      (fun i hi => congrFun (hagree i hi) j)
  rw [hconv wa, hconv wb, hconv wc]

/-- Document-segmented `segProjConjKey4` strictly satisfies `LocalOp m m` (`P0-3`, `P1-2`). -/
theorem segProjConjKey4_local {N dIn d : ℕ} {m : Fin N → EventMeta} (hs : ValidSchedule m)
    (W : Fin d → Fin dIn → ℝ) (wa wb wc : ℕ → ℝ) (m2 m3 : ℝ) :
    LocalOp m m (segProjConjKey4 m W wa wb wc m2 m3) := by
  have hlin : LocalOp m m (fun (x : Fin N → Fin dIn → ℝ) (s : Fin N) (j : Fin d) =>
      ∑ c : Fin dIn, W j c * x s c) :=
    localOp_pointwise hs.all_completed (fun _ (v : Fin dIn → ℝ) j => ∑ c : Fin dIn, W j c * v c)
  have hconv : LocalOp m m (fun (x : Fin N → Fin dIn → ℝ) t =>
      segConjConv4Vec m wa wb wc m2 m3 (fun s j => ∑ c : Fin dIn, W j c * x s c) t) :=
    localOp_comp hlin (segConjConv4Vec_local hs wa wb wc m2 m3)
  unfold segProjConjKey4
  exact localOp_comp hconv (localOp_pointwise hs.all_completed (fun _ u => normDiv (1 / 1000000 : ℝ) u))

/-- Document-segmented `segProjSoftBallVal` strictly satisfies `LocalOp m m` (`P0-3`, `P1-2`). -/
theorem segProjSoftBallVal_local {N dIn mDim : ℕ} {m : Fin N → EventMeta} (hs : ValidSchedule m)
    (R : ℝ) (Wv : Fin mDim → Fin dIn → ℝ) (wa wb wc : ℕ → ℝ) (m2 m3 : ℝ) :
    LocalOp m m (segProjSoftBallVal m R Wv wa wb wc m2 m3) := by
  have hlin : LocalOp m m (fun (x : Fin N → Fin dIn → ℝ) (s : Fin N) (i : Fin mDim) =>
      ∑ c : Fin dIn, Wv i c * x s c) :=
    localOp_pointwise hs.all_completed (fun _ (v : Fin dIn → ℝ) i => ∑ c : Fin dIn, Wv i c * v c)
  have hconv : LocalOp m m (fun (x : Fin N → Fin dIn → ℝ) t =>
      segConjConv4Vec m wa wb wc m2 m3 (fun s i => ∑ c : Fin dIn, Wv i c * x s c) t) :=
    localOp_comp hlin (segConjConv4Vec_local hs wa wb wc m2 m3)
  unfold segProjSoftBallVal
  exact localOp_comp hconv (localOp_pointwise hs.all_completed (fun _ u => softBall R u))

/-- **FP32-Slack Uniform Energy Bound for Segmented Protected Delta (`P1-3`):**
Lifts `householder_delta_energy_step_scaled_key` to arbitrary horizon `t` under rounded-key
ceiling `‖k_t‖₂² ≤ K` (`K > 0`, `βmax * K < 2`) across resets, identity holds, and active writes! -/
theorem segmentedDelta_uniform_bound_scaled_key {m d : ℕ}
    (docStart protect : ℕ → Bool)
    {amax βmax K M : ℝ} (ha0 : 0 ≤ amax) (ha1 : amax < 1)
    (hK : 0 < K) (hβ0 : 0 ≤ βmax) (hβK : βmax * K < 2) (hM : 0 ≤ M)
    (ar br : ℕ → ℝ) (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ)
    (hk : ∀ t, normSq (k t) ≤ K) (hv : ∀ t, normSq (v t) ≤ M) :
    let aEff : ℕ → ℝ := fun t => (protectedEffectiveGates (docStart t) (protect t) amax βmax (ar t) (br t)).1
    let βEff : ℕ → ℝ := fun t => (protectedEffectiveGates (docStart t) (protect t) amax βmax (ar t) (br t)).2
    let B : ℝ := (βmax / ((2 - βmax * K) * (1 - amax ^ 2))) * M
    ∀ t : ℕ, frobSq (segmentedDeltaFrom docStart 0 aEff βEff k v t) ≤ B := by
  dsimp only
  set aEff : ℕ → ℝ := fun t => (protectedEffectiveGates (docStart t) (protect t) amax βmax (ar t) (br t)).1
  set βEff : ℕ → ℝ := fun t => (protectedEffectiveGates (docStart t) (protect t) amax βmax (ar t) (br t)).2
  set B : ℝ := (βmax / ((2 - βmax * K) * (1 - amax ^ 2))) * M
  have h1a : 0 < 1 - amax ^ 2 := by nlinarith
  have h2bK : 0 < 2 - βmax * K := by linarith
  have hB_nn : 0 ≤ B := by positivity
  intro t
  induction t with
  | zero =>
    have h0 : frobSq (0 : Fin m → Fin d → ℝ) = 0 := by simp [frobSq]
    simpa [segmentedDeltaFrom, h0] using hB_nn
  | succ n ih =>
    simp only [segmentedDeltaFrom]
    set pre := fromZero (docStart n) (segmentedDeltaFrom docStart 0 aEff βEff k v n)
    have hpre : frobSq pre ≤ B := by
      cases hd : docStart n
      · simpa [pre, fromZero, hd] using ih
      · have h0 : frobSq (0 : Fin m → Fin d → ℝ) = 0 := by simp [frobSq]
        simpa [pre, fromZero, hd, h0] using hB_nn
    have hsa_pos : 0 < sigmoid (ar n) := sigmoid_pos (ar n)
    have hsa_lt : sigmoid (ar n) < 1 := sigmoid_lt_one (ar n)
    have hsb_pos : 0 < sigmoid (br n) := sigmoid_pos (br n)
    have hsb_lt : sigmoid (br n) < 1 := sigmoid_lt_one (br n)
    cases hp : protect n
    · have hβ_nn : 0 ≤ βEff n := by
        dsimp only [βEff, protectedEffectiveGates]; simp [hp]; positivity
      have hβ_le : βEff n ≤ βmax := by
        dsimp only [βEff, protectedEffectiveGates]; simp [hp]; nlinarith
      have hβnK : βEff n * K < 2 := by nlinarith
      have ha_sq : (aEff n) ^ 2 ≤ amax ^ 2 := by
        cases hd : docStart n
        · dsimp only [aEff, protectedEffectiveGates]; simp [hd, hp]
          have h1 : 0 ≤ amax * sigmoid (ar n) := by positivity
          have h2 : amax * sigmoid (ar n) ≤ amax := by nlinarith
          nlinarith
        · dsimp only [aEff, protectedEffectiveGates]; simp [hd]; nlinarith
      have hstep := householder_delta_energy_step_scaled_key (a := aEff n) (k n) (v n) pre hK (hk n) hβ_nn hβnK
      have hfrac : βEff n / (2 - βEff n * K) ≤ βmax / (2 - βmax * K) := by
        rw [div_le_div_iff₀ (by linarith) h2bK]; nlinarith
      have hv_bound : (βEff n / (2 - βEff n * K)) * normSq (v n) ≤ (βmax / (2 - βmax * K)) * M :=
        mul_le_mul hfrac (hv n) (normSq_nonneg_v66 (v n)) (by positivity)
      have hfrob_nn : 0 ≤ frobSq pre :=
        Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => sq_nonneg _))
      have ha_bound : (aEff n) ^ 2 * frobSq pre ≤ amax ^ 2 * B :=
        mul_le_mul ha_sq hpre hfrob_nn (sq_nonneg amax)
      have hclose : amax ^ 2 * B + (βmax / (2 - βmax * K)) * M = B := by
        dsimp only [B]
        field_simp [ne_of_gt h2bK, ne_of_gt h1a]
        ring
      linarith
    · cases hd : docStart n
      · have ha1' : aEff n = 1 := by simp [aEff, protectedEffectiveGates, hd, hp]
        have hβ0' : βEff n = 0 := by simp [βEff, protectedEffectiveGates, hp]
        rw [ha1', hβ0', deltaStep_identity_hold]
        exact hpre
      · have ha0' : aEff n = 0 := by simp [aEff, protectedEffectiveGates, hd]
        have hβ0' : βEff n = 0 := by simp [βEff, protectedEffectiveGates, hp]
        have hzero : deltaStep 0 0 (k n) (v n) pre = 0 := by
          funext r j; simp [deltaStep]
        rw [ha0', hβ0', hzero]
        have h0 : frobSq (0 : Fin m → Fin d → ℝ) = 0 := by simp [frobSq]
        linarith

/-- Concrete single-pass document-segmented runtime instantiation of
`segmentedDelta_uniform_bound_protected` with `segProjConjKey4` and `segProjSoftBallVal` (`P1-2`). -/
theorem segmentedDelta_runtime_conjKey_softBall_bound {N mDim dIn d : ℕ}
    (mmMeta : Fin N → EventMeta) (protect : ℕ → Bool)
    {amax βmax R : ℝ} (ha0 : 0 ≤ amax) (ha1 : amax < 1)
    (hβ0 : 0 ≤ βmax) (hβ2 : βmax < 2) (hR : 0 < R)
    (Wk : Fin d → Fin dIn → ℝ) (Wv : Fin mDim → Fin dIn → ℝ)
    (wa wb wc : ℕ → ℝ) (m2 m3 : ℝ)
    (x : Fin N → Fin dIn → ℝ) (ar br : ℕ → ℝ) :
    let dstart := docStartBool mmMeta
    let kNorm : ℕ → Fin d → ℝ := fun t =>
      if h : t < N then segProjConjKey4 mmMeta Wk wa wb wc m2 m3 x ⟨t, h⟩ else 0
    let vBall : ℕ → Fin mDim → ℝ := fun t =>
      if h : t < N then segProjSoftBallVal mmMeta R Wv wa wb wc m2 m3 x ⟨t, h⟩ else 0
    let aEff : ℕ → ℝ := fun t => (protectedEffectiveGates (dstart t) (protect t) amax βmax (ar t) (br t)).1
    let βEff : ℕ → ℝ := fun t => (protectedEffectiveGates (dstart t) (protect t) amax βmax (ar t) (br t)).2
    ∀ t : ℕ, frobSq (segmentedDeltaFrom dstart 0 aEff βEff kNorm vBall t) ≤
      (βmax / ((2 - βmax) * (1 - amax ^ 2))) * R ^ 2 := by
  refine segmentedDelta_uniform_bound_protected (docStartBool mmMeta) protect ha0 ha1 hβ0 hβ2 (sq_nonneg R)
    ar br _ _ (fun t => ?_) (fun t => ?_)
  · split_ifs with h
    · exact segProjConjKey4_normSq_le_one mmMeta Wk wa wb wc m2 m3 x ⟨t, h⟩
    · simp [normSq]
  · split_ifs with h
    · exact le_of_lt (softBall_normSq_lt hR _)
    · simp [normSq]; positivity

/-- **End-to-End Segmented Protected Delta Locality (`P0-3`, `P1-2`, closes R2 §4.2):**
When query, key, value, and gate streams each satisfy `LocalOp mmMeta mmMeta` (e.g., driven by
`segProjConjKey4`, `segProjSoftBallVal`, and pointwise gates), BOTH the unlagged AND
segmented-lagged `segmentedDeltaRead` operators strictly satisfy `LocalOp mmMeta mmMeta`! -/
private theorem segmentedDelta_congr_from_reset {m d : ℕ} (docStart : ℕ → Bool)
    (S0 : Fin m → Fin d → ℝ)
    {a₁ a₂ β₁ β₂ : ℕ → ℝ} {q₁ q₂ k₁ k₂ : ℕ → Fin d → ℝ} {v₁ v₂ : ℕ → Fin m → ℝ}
    {t0 t : ℕ} (hstart : docStart t0 = true) (hle : t0 ≤ t)
    (ha : ∀ i, t0 ≤ i → i ≤ t → a₁ i = a₂ i)
    (hβ : ∀ i, t0 ≤ i → i ≤ t → β₁ i = β₂ i)
    (hq : q₁ t = q₂ t)
    (hk : ∀ i, t0 ≤ i → i ≤ t → k₁ i = k₂ i)
    (hv : ∀ i, t0 ≤ i → i ≤ t → v₁ i = v₂ i) :
    segmentedDeltaRead docStart S0 a₁ β₁ q₁ k₁ v₁ t =
      segmentedDeltaRead docStart S0 a₂ β₂ q₂ k₂ v₂ t := by
  have hst : ∀ dt : ℕ, t0 + dt ≤ t →
      fromZero (docStart (t0 + dt)) (segmentedDeltaFrom docStart S0 a₁ β₁ k₁ v₁ (t0 + dt)) =
      fromZero (docStart (t0 + dt)) (segmentedDeltaFrom docStart S0 a₂ β₂ k₂ v₂ (t0 + dt)) := by
    intro dt hdt
    induction dt with
    | zero => simp [fromZero, hstart]
    | succ r ih =>
      have hprev := ih (by omega)
      have hr_le : t0 + r ≤ t := by omega
      have hr_ge : t0 ≤ t0 + r := by omega
      have hidx : t0 + (r + 1) = (t0 + r) + 1 := by omega
      rw [hidx]
      simp only [segmentedDeltaFrom]
      rw [hprev, ha _ hr_ge hr_le, hβ _ hr_ge hr_le, hk _ hr_ge hr_le, hv _ hr_ge hr_le]
  have ht_eq : t = t0 + (t - t0) := by omega
  rw [ht_eq] at hq ⊢
  unfold segmentedDeltaRead
  rw [hst (t - t0) (by omega), hq]

theorem segmentedDeltaRead_local {N mDim dIn d : ℕ} {mmMeta : Fin N → EventMeta}
    (hs : ValidSchedule mmMeta)
    (qFn kFn : (Fin N → Fin dIn → ℝ) → Fin N → Fin d → ℝ)
    (vFn : (Fin N → Fin dIn → ℝ) → Fin N → Fin mDim → ℝ)
    (aFn βFn : (Fin N → Fin dIn → ℝ) → Fin N → ℝ)
    (hq : LocalOp mmMeta mmMeta qFn) (hk : LocalOp mmMeta mmMeta kFn)
    (hv : LocalOp mmMeta mmMeta vFn) (ha : LocalOp mmMeta mmMeta aFn)
    (hβ : LocalOp mmMeta mmMeta βFn) :
    LocalOp mmMeta mmMeta (fun (x : Fin N → Fin dIn → ℝ) (t : Fin N) =>
      let extQ : ℕ → Fin d → ℝ := fun i => if h : i < N then qFn x ⟨i, h⟩ else 0
      let extK : ℕ → Fin d → ℝ := fun i => if h : i < N then kFn x ⟨i, h⟩ else 0
      let extV : ℕ → Fin mDim → ℝ := fun i => if h : i < N then vFn x ⟨i, h⟩ else 0
      let extA : ℕ → ℝ := fun i => if h : i < N then aFn x ⟨i, h⟩ else 0
      let extB : ℕ → ℝ := fun i => if h : i < N then βFn x ⟨i, h⟩ else 0
      segmentedDeltaRead (docStartBool mmMeta) 0 extA extB extQ extK extV t.val) := by
  intro x y t hagree
  dsimp only
  have hstart : docStartBool mmMeta (docStartIdx mmMeta t) = true := docStartBool_docStartIdx t
  have hle : docStartIdx mmMeta t ≤ t.val := docStartIdx_le mmMeta t
  have hperm_i : ∀ {i : ℕ} (hiN : i < N), docStartIdx mmMeta t ≤ i → i ≤ t.val →
      ∀ r : Fin N, Permits (mmMeta ⟨i, hiN⟩) (mmMeta r) → x r = y r := by
    intro i hiN hlo hhi r hr
    have hpi : Permits (mmMeta t) (mmMeta ⟨i, hiN⟩) :=
      validSchedule_docInterval_permits hs t ⟨i, hiN⟩ hlo (Fin.mk_le_mk.mpr hhi)
    exact hagree r (permits_trans hpi hr)
  refine segmentedDelta_congr_from_reset (docStartBool mmMeta) 0 hstart hle ?_ ?_ ?_ ?_ ?_
  · intro i hlo hhi
    have hiN : i < N := lt_of_le_of_lt hhi t.isLt
    simp only [hiN, ↓reduceDIte]
    exact ha x y ⟨i, hiN⟩ (hperm_i hiN hlo hhi)
  · intro i hlo hhi
    have hiN : i < N := lt_of_le_of_lt hhi t.isLt
    simp only [hiN, ↓reduceDIte]
    exact hβ x y ⟨i, hiN⟩ (hperm_i hiN hlo hhi)
  · simp only [t.isLt, ↓reduceDIte]
    exact hq x y t hagree
  · intro i hlo hhi
    have hiN : i < N := lt_of_le_of_lt hhi t.isLt
    simp only [hiN, ↓reduceDIte]
    exact hk x y ⟨i, hiN⟩ (hperm_i hiN hlo hhi)
  · intro i hlo hhi
    have hiN : i < N := lt_of_le_of_lt hhi t.isLt
    simp only [hiN, ↓reduceDIte]
    exact hv x y ⟨i, hiN⟩ (hperm_i hiN hlo hhi)

/-- Concrete runtime instantiation of `segmentedDeltaRead_local` wiring `segProjConjKey4` and
`segProjSoftBallVal` directly into `segmentedDeltaRead` (`P0-3`, `P1-2`, closes R2 §4.2). -/
theorem segmentedDelta_runtime_local {N mDim dIn d : ℕ} {mmMeta : Fin N → EventMeta}
    (hs : ValidSchedule mmMeta) (protect : Fin N → Bool)
    (amax βmax R : ℝ)
    (Wq Wk : Fin d → Fin dIn → ℝ) (Wv : Fin mDim → Fin dIn → ℝ)
    (wa wb wc : ℕ → ℝ) (m2 m3 : ℝ)
    (war wbr : Fin dIn → ℝ) (bar bbr : ℝ) :
    LocalOp mmMeta mmMeta (fun (x : Fin N → Fin dIn → ℝ) (t : Fin N) =>
      let qFn : (Fin N → Fin dIn → ℝ) → Fin N → Fin d → ℝ :=
        fun z s => segProjConjKey4 mmMeta Wq wa wb wc m2 m3 z s
      let kFn : (Fin N → Fin dIn → ℝ) → Fin N → Fin d → ℝ :=
        fun z s => segProjConjKey4 mmMeta Wk wa wb wc m2 m3 z s
      let vFn : (Fin N → Fin dIn → ℝ) → Fin N → Fin mDim → ℝ :=
        fun z s => segProjSoftBallVal mmMeta R Wv wa wb wc m2 m3 z s
      let aFn : (Fin N → Fin dIn → ℝ) → Fin N → ℝ := fun z s =>
        (protectedEffectiveGates (docStartBool mmMeta s.val) (protect s) amax βmax
          (vecDot war (z s) + bar) (vecDot wbr (z s) + bbr)).1
      let βFn : (Fin N → Fin dIn → ℝ) → Fin N → ℝ := fun z s =>
        (protectedEffectiveGates (docStartBool mmMeta s.val) (protect s) amax βmax
          (vecDot war (z s) + bar) (vecDot wbr (z s) + bbr)).2
      let extQ : ℕ → Fin d → ℝ := fun i => if h : i < N then qFn x ⟨i, h⟩ else 0
      let extK : ℕ → Fin d → ℝ := fun i => if h : i < N then kFn x ⟨i, h⟩ else 0
      let extV : ℕ → Fin mDim → ℝ := fun i => if h : i < N then vFn x ⟨i, h⟩ else 0
      let extA : ℕ → ℝ := fun i => if h : i < N then aFn x ⟨i, h⟩ else 0
      let extB : ℕ → ℝ := fun i => if h : i < N then βFn x ⟨i, h⟩ else 0
      segmentedDeltaRead (docStartBool mmMeta) 0 extA extB extQ extK extV t.val) :=
  segmentedDeltaRead_local hs
    (segProjConjKey4 mmMeta Wq wa wb wc m2 m3)
    (segProjConjKey4 mmMeta Wk wa wb wc m2 m3)
    (segProjSoftBallVal mmMeta R Wv wa wb wc m2 m3)
    (fun z s => (protectedEffectiveGates (docStartBool mmMeta s.val) (protect s) amax βmax
      (vecDot war (z s) + bar) (vecDot wbr (z s) + bbr)).1)
    (fun z s => (protectedEffectiveGates (docStartBool mmMeta s.val) (protect s) amax βmax
      (vecDot war (z s) + bar) (vecDot wbr (z s) + bbr)).2)
    (segProjConjKey4_local hs Wq wa wb wc m2 m3)
    (segProjConjKey4_local hs Wk wa wb wc m2 m3)
    (segProjSoftBallVal_local hs R Wv wa wb wc m2 m3)
    (localOp_pointwise hs.all_completed (fun s u =>
      (protectedEffectiveGates (docStartBool mmMeta s.val) (protect s) amax βmax
        (vecDot war u + bar) (vecDot wbr u + bbr)).1))
    (localOp_pointwise hs.all_completed (fun s u =>
      (protectedEffectiveGates (docStartBool mmMeta s.val) (protect s) amax βmax
        (vecDot war u + bar) (vecDot wbr u + bbr)).2))

/-- **Segmented Lagged Delta Key & Gate (`P1-3`):**
Zeroes both the lagged write key and write gate at `t = 0` AND at every document start
`docStart t = true`, eliminating cross-document key leakage under optional lag-1 Delta. -/
def segmentedLagKey {d : ℕ} (docStart : ℕ → Bool) (k : ℕ → Fin d → ℝ) : ℕ → Fin d → ℝ
  | 0 => 0
  | t + 1 => if docStart (t + 1) then 0 else k t

/-- Segmented lag-1 write gate zeroing writes at `t = 0` and at every document start (`P1-3`). -/
def segmentedLagBeta (docStart : ℕ → Bool) (β : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => if docStart (t + 1) then 0 else β (t + 1)

theorem segmentedLag_docStart_zero {d : ℕ} (docStart : ℕ → Bool)
    (k : ℕ → Fin d → ℝ) (β : ℕ → ℝ) (t : ℕ) (h : t = 0 ∨ docStart t = true) :
    segmentedLagKey docStart k t = 0 ∧ segmentedLagBeta docStart β t = 0 := by
  cases t with
  | zero => exact ⟨rfl, rfl⟩
  | succ n =>
    rcases h with h0 | hd
    · exact absurd h0 (Nat.succ_ne_zero n)
    · simp [segmentedLagKey, segmentedLagBeta, hd]

/-- Segmented **lagged** protected Delta readout also strictly satisfies `LocalOp mmMeta mmMeta`
(`P1-3`), because `segmentedLagKey` and `segmentedLagBeta` zero writes at `docStartIdx`! -/
theorem segmentedLaggedDeltaRead_local {N mDim dIn d : ℕ} {mmMeta : Fin N → EventMeta}
    (hs : ValidSchedule mmMeta)
    (qFn kFn : (Fin N → Fin dIn → ℝ) → Fin N → Fin d → ℝ)
    (vFn : (Fin N → Fin dIn → ℝ) → Fin N → Fin mDim → ℝ)
    (aFn βFn : (Fin N → Fin dIn → ℝ) → Fin N → ℝ)
    (hq : LocalOp mmMeta mmMeta qFn) (hk : LocalOp mmMeta mmMeta kFn)
    (hv : LocalOp mmMeta mmMeta vFn) (ha : LocalOp mmMeta mmMeta aFn)
    (hβ : LocalOp mmMeta mmMeta βFn) :
    LocalOp mmMeta mmMeta (fun (x : Fin N → Fin dIn → ℝ) (t : Fin N) =>
      let dstart := docStartBool mmMeta
      let extQ : ℕ → Fin d → ℝ := fun i => if h : i < N then qFn x ⟨i, h⟩ else 0
      let extK : ℕ → Fin d → ℝ := fun i => if h : i < N then kFn x ⟨i, h⟩ else 0
      let extV : ℕ → Fin mDim → ℝ := fun i => if h : i < N then vFn x ⟨i, h⟩ else 0
      let extA : ℕ → ℝ := fun i => if h : i < N then aFn x ⟨i, h⟩ else 0
      let extB : ℕ → ℝ := fun i => if h : i < N then βFn x ⟨i, h⟩ else 0
      segmentedDeltaRead dstart 0 extA (segmentedLagBeta dstart extB) extQ
        (segmentedLagKey dstart extK) extV t.val) := by
  intro x y t hagree
  dsimp only
  have hstart : docStartBool mmMeta (docStartIdx mmMeta t) = true := docStartBool_docStartIdx t
  have hle : docStartIdx mmMeta t ≤ t.val := docStartIdx_le mmMeta t
  have hperm_i : ∀ {i : ℕ} (hiN : i < N), docStartIdx mmMeta t ≤ i → i ≤ t.val →
      ∀ r : Fin N, Permits (mmMeta ⟨i, hiN⟩) (mmMeta r) → x r = y r := by
    intro i hiN hlo hhi r hr
    have hpi : Permits (mmMeta t) (mmMeta ⟨i, hiN⟩) :=
      validSchedule_docInterval_permits hs t ⟨i, hiN⟩ hlo (Fin.mk_le_mk.mpr hhi)
    exact hagree r (permits_trans hpi hr)
  refine segmentedDelta_congr_from_reset (docStartBool mmMeta) 0 hstart hle ?_ ?_ ?_ ?_ ?_
  · intro i hlo hhi
    have hiN : i < N := lt_of_le_of_lt hhi t.isLt
    simp only [hiN, ↓reduceDIte]
    exact ha x y ⟨i, hiN⟩ (hperm_i hiN hlo hhi)
  · intro i hlo hhi
    cases i with
    | zero => rfl
    | succ r =>
      simp only [segmentedLagBeta]
      by_cases hds : docStartBool mmMeta (r + 1) = true
      · simp only [hds, ↓reduceIte]
      · have hiN : r + 1 < N := lt_of_le_of_lt hhi t.isLt
        simp only [hds, hiN, ↓reduceDIte]
        exact hβ x y ⟨r + 1, hiN⟩ (hperm_i hiN hlo hhi)
  · simp only [t.isLt, ↓reduceDIte]
    exact hq x y t hagree
  · intro i hlo hhi
    cases i with
    | zero => rfl
    | succ r =>
      simp only [segmentedLagKey]
      by_cases hds : docStartBool mmMeta (r + 1) = true
      · simp only [hds, ↓reduceIte]
      · have hne : r + 1 ≠ docStartIdx mmMeta t := fun heq => hds (heq ▸ hstart)
        have hr_lo : docStartIdx mmMeta t ≤ r := by omega
        have hr_hi : r ≤ t.val := by omega
        have hrN : r < N := lt_of_le_of_lt hr_hi t.isLt
        simp only [hds, hrN, ↓reduceDIte]
        exact hk x y ⟨r, hrN⟩ (hperm_i hrN hr_lo hr_hi)
  · intro i hlo hhi
    have hiN : i < N := lt_of_le_of_lt hhi t.isLt
    simp only [hiN, ↓reduceDIte]
    exact hv x y ⟨i, hiN⟩ (hperm_i hiN hlo hhi)

/-- **Unprotected Delta Decay-Gap Witness on an Explicit Nonzero `deltaFrom` Trajectory (`P2-2`):**
Starting from unit state `S0 = [[1]]` and applying 1,000 steps with `a = 0.9995, β = 0`,
the unprotected Delta state decays strictly below `61/100` (`0.9995^1000 < 0.61`), whereas
a protected identity-hold head (`a = 1, β = 0`) preserves `S_1000 = 1` with zero loss! -/
theorem unprotected_delta_decay_trajectory_witness :
    let S0 : Fin 1 → Fin 1 → ℝ := fun _ _ => 1
    let k0 : ℕ → Fin 1 → ℝ := fun _ _ => 0
    let v0 : ℕ → Fin 1 → ℝ := fun _ _ => 0
    deltaFrom S0 (fun _ => (1 : ℝ)) (fun _ => 0) k0 v0 1000 ⟨0, by decide⟩ ⟨0, by decide⟩ = 1 ∧
    deltaFrom S0 (fun _ => (9995 / 10000 : ℝ)) (fun _ => 0) k0 v0 1000 ⟨0, by decide⟩ ⟨0, by decide⟩ < 61 / 100 := by
  have htraj : ∀ (a : ℝ) (n : ℕ),
      deltaFrom (fun (_ : Fin 1) (_ : Fin 1) => (1 : ℝ)) (fun _ => a) (fun _ => 0)
        (fun _ _ => 0) (fun _ _ => 0) n ⟨0, by decide⟩ ⟨0, by decide⟩ = a ^ n := by
    intro a n
    induction n with
    | zero => simp [deltaFrom]
    | succ r ih =>
      simp only [deltaFrom, deltaStep, matVec, ih, pow_succ']
      ring
  refine ⟨?_, ?_⟩
  · rw [htraj]; norm_num
  · rw [htraj]
    have h1 : (9995 / 10000 : ℝ) ^ 1000 ≤ Real.exp (-(1 / 2 : ℝ)) := by
      have hstep : (9995 / 10000 : ℝ) ≤ Real.exp (-(5 / 10000 : ℝ)) := by
        have := Real.add_one_le_exp (-(5 / 10000 : ℝ)); linarith
      calc (9995 / 10000 : ℝ) ^ 1000
          ≤ (Real.exp (-(5 / 10000 : ℝ))) ^ 1000 := pow_le_pow_left₀ (by norm_num) hstep 1000
        _ = Real.exp (-(1 / 2 : ℝ)) := by rw [← Real.exp_nat_mul]; congr 1; norm_num
    have h2 : Real.exp (-(1 / 2 : ℝ)) < 61 / 100 := by
      have hs : (51 / 50 : ℝ) ≤ Real.exp (1 / 50 : ℝ) := by
        have := Real.add_one_le_exp (1 / 50 : ℝ); linarith
      have hp : (51 / 50 : ℝ) ^ 25 ≤ Real.exp (1 / 2 : ℝ) := by
        calc (51 / 50 : ℝ) ^ 25 ≤ (Real.exp (1 / 50 : ℝ)) ^ 25 := pow_le_pow_left₀ (by norm_num) hs 25
          _ = Real.exp (1 / 2 : ℝ) := by rw [← Real.exp_nat_mul]; congr 1; norm_num
      have hnum : (100 / 61 : ℝ) < (51 / 50 : ℝ) ^ 25 := by norm_num
      have hgt : (100 / 61 : ℝ) < Real.exp (1 / 2 : ℝ) := lt_of_lt_of_le hnum hp
      rw [Real.exp_neg]
      have hinv := inv_strictAnti₀ (by norm_num : (0 : ℝ) < 100 / 61) hgt
      norm_num at hinv
      exact hinv
    exact lt_of_le_of_lt h1 h2

end ProtectedDeltaV66

/-!
## Section 3: Typed Lexical Pointer, Context Guard, Pre-Filtered GPU Plan, Multi-CTA Merge & Causal Scan
-/
section TypedLexicalPointerV66

/-- Typed stream token with document ID, lexical eligibility flag, and vocabulary ID (`P0-4`). -/
structure LexToken where
  /-- Vocabulary token ID (meaningful only when `isLex = true`). -/
  tok : ℕ
  /-- `true` iff this position is an eligible discrete text token (`false` for media). -/
  isLex : Bool
  /-- Document identifier preventing cross-document lexical matching and context leaks. -/
  doc : ℕ
  deriving DecidableEq, Repr

/-- Vocabulary-safety predicate ensuring every eligible lexical token lies inside `[0, V)` with
`V ≤ 16383` (14-bit suffix-backoff lanes, `P0-4`, `P0-5`). -/
def LexVocabValid (V : ℕ) (seq : ℕ → LexToken) : Prop :=
  V ≤ 16383 ∧ ∀ i, (seq i).isLex = true → (seq i).tok < V

/-- Exact order-`m` typed lexical suffix match requiring ALL `m` suffix tokens at `j` and `t`
to be lexical (`isLex = true`), in the same document (`doc = (seq t).doc`), and equal in `tok`. -/
def typedOrderMatches (seq : ℕ → LexToken) (j t m : ℕ) : Bool :=
  (decide (m ≥ 1)) && (decide (j + 1 ≥ m)) && (decide (t + 1 ≥ m)) &&
  (List.range m).all (fun d =>
    let a := seq (j - d)
    let b := seq (t - d)
    a.isLex && b.isLex && decide (a.doc = (seq t).doc) && decide (b.doc = (seq t).doc) &&
      decide (a.tok = b.tok))

/-- Maximum typed lexical suffix match length in `{0, 1, 2, 3}` (0 if ineligible). -/
def typedMatchLen (seq : ℕ → LexToken) (j t : ℕ) : ℕ :=
  if typedOrderMatches seq j t 3 then 3
  else if typedOrderMatches seq j t 2 then 2
  else if typedOrderMatches seq j t 1 then 1
  else 0

/-- Pre-truncation eligible typed candidate list at query `t` (`P0-5`):
ONLY emits a candidate `(slot = j + 1, matchLen = m)` when `j + 2 ≤ t`, `(seq t).isLex = true`,
`(seq (j + 1)).isLex = true`, `(seq (j + 1)).doc = (seq t).doc`, and `m ≥ 1`. -/
def typedSpecCandidates (seq : ℕ → LexToken) (t : ℕ) : List SuffixCandidate :=
  if (seq t).isLex then
    (List.range (t - 1)).filterMap (fun j =>
      let succ := seq (j + 1)
      let m := typedMatchLen seq j t
      if succ.isLex && decide (succ.doc = (seq t).doc) && decide (m > 0) then
        some ⟨j + 1, m⟩
      else none)
  else []

/-- Exact top-2 candidate reduction over any candidate list via `insertTop2`. -/
def top2Of (cs : List SuffixCandidate) : Option SuffixCandidate × Option SuffixCandidate :=
  cs.foldl (fun acc c => insertTop2 c acc) (none, none)

/-- Typed pre-truncation top-2 lexical suffix specification (`P0-5`). -/
def typedSuffixSpec (seq : ℕ → LexToken) (t : ℕ) :
    Option SuffixCandidate × Option SuffixCandidate :=
  top2Of (typedSpecCandidates seq t)

/-- `typedSuffixSpec` satisfies `IsTop2` with respect to `typedSpecCandidates` (`P0-5`). -/
theorem typedSuffixSpec_isTop2 (seq : ℕ → LexToken) (t : ℕ) :
    IsTop2 (typedSpecCandidates seq t) (typedSuffixSpec seq t) :=
  insertTop2_correct (typedSpecCandidates seq t)

/-- Clean helper for `List.filterMap` congruence on list members. -/
private theorem filterMap_congr_mem {α β : Type*} {l : List α} {f g : α → Option β}
    (h : ∀ x ∈ l, f x = g x) : l.filterMap f = l.filterMap g := by
  induction l with
  | nil => rfl
  | cons a rest ih =>
    simp only [List.filterMap_cons, h a (List.mem_cons_self ..)]
    cases g a <;> simp [ih (fun x hx => h x (List.mem_cons_of_mem _ hx))]

/-- **Typed Suffix-Spec Prefix Causality (`P0-5`):**
`typedSuffixSpec seq t` depends ONLY on stream positions `0..t`. -/
theorem typedSuffixSpec_causal {seq₁ seq₂ : ℕ → LexToken} (t : ℕ)
    (hpre : ∀ i ≤ t, seq₁ i = seq₂ i) :
    typedSuffixSpec seq₁ t = typedSuffixSpec seq₂ t := by
  suffices hcand : typedSpecCandidates seq₁ t = typedSpecCandidates seq₂ t by
    simp [typedSuffixSpec, hcand]
  unfold typedSpecCandidates
  rw [hpre t le_rfl]
  split_ifs with ht
  · apply filterMap_congr_mem
    intro j hj
    have hjlt : j < t - 1 := List.mem_range.mp hj
    have hj1 : j + 1 ≤ t := by omega
    have hsucc : seq₁ (j + 1) = seq₂ (j + 1) := hpre (j + 1) hj1
    have hord : ∀ m, typedOrderMatches seq₁ j t m = typedOrderMatches seq₂ j t m := by
      intro m
      unfold typedOrderMatches
      congr 1
      apply Bool.eq_iff_iff.mpr
      simp only [List.all_eq_true]
      constructor <;> intro h d hd <;>
        simpa [hpre (j - d) (by omega), hpre (t - d) (by omega), hpre t le_rfl] using h d hd
    have hm : typedMatchLen seq₁ j t = typedMatchLen seq₂ j t := by
      unfold typedMatchLen
      rw [hord 3, hord 2, hord 1]
    dsimp only
    rw [hsucc, hm]
  · rfl

/-- Every candidate emitted by `typedSpecCandidates` is strictly causal (`j + 1 < t`), lexical,
same-document, and vocabulary-valid when `LexVocabValid V seq` holds (`P0-4`). -/
theorem typedSpecCandidates_valid {V : ℕ} {seq : ℕ → LexToken} (hV : LexVocabValid V seq)
    {t : ℕ} {c : SuffixCandidate} (hc : c ∈ typedSpecCandidates seq t) :
    c.slot < t ∧ 1 ≤ c.matchLen ∧ c.matchLen ≤ 3 ∧
      (seq c.slot).isLex = true ∧ (seq c.slot).doc = (seq t).doc ∧ (seq c.slot).tok < V := by
  unfold typedSpecCandidates at hc
  split_ifs at hc with ht
  · rw [List.mem_filterMap] at hc
    rcases hc with ⟨j, hj, hsome⟩
    have hjlt : j < t - 1 := List.mem_range.mp hj
    dsimp only at hsome
    split_ifs at hsome with hcond
    · injection hsome with hceq
      subst hceq
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
      rcases hcond with ⟨⟨hlex, hdoc⟩, hmpos⟩
      have hmle : typedMatchLen seq j t ≤ 3 := by
        unfold typedMatchLen; split_ifs <;> omega
      dsimp only
      exact ⟨by omega, hmpos, hmle, hlex, hdoc, hV.2 (j + 1) hlex⟩
  · cases hc

/-- **Genuine Four-Ineligible-Predecessors Witness (`P0-5`, closes R2 §6):**
On `5 7 5 [M] 5 [M] 5 [M] 5 [M] 5` (positions `0..10`), ALL FOUR most recent matching
occurrences of `5` (at positions `2, 4, 6, 8`) are followed by media tokens (`isLex = false`,
sentinel `tok = 0`), so a naive raw planner creates spurious media trigrams `[5, 0, 5]`
(`slot 9, m=3` and `slot 7, m=3`), completely evicting the valid successor `7` at slot `1`,
whereas pre-truncation `typedSuffixSpec` skips ALL four media successors and recovers
`(slot = 1, matchLen = 1)`! -/
theorem four_ineligible_predecessors_witness :
    let seq : ℕ → LexToken := fun i =>
      match i with
      | 0 => ⟨5, true, 0⟩
      | 1 => ⟨7, true, 0⟩
      | 2 => ⟨5, true, 0⟩
      | 3 => ⟨0, false, 0⟩
      | 4 => ⟨5, true, 0⟩
      | 5 => ⟨0, false, 0⟩
      | 6 => ⟨5, true, 0⟩
      | 7 => ⟨0, false, 0⟩
      | 8 => ⟨5, true, 0⟩
      | 9 => ⟨0, false, 0⟩
      | _ => ⟨5, true, 0⟩
    let rawIds : ℕ → ℕ := fun i => (seq i).tok
    suffixBackoffSpec rawIds 10 = (some ⟨9, 3⟩, some ⟨7, 3⟩) ∧
    typedSuffixSpec seq 10 = (some ⟨1, 1⟩, none) := by
  decide

/-- **Pre-Filtered Typed GPU Planner & Exact Equivalence (`P0-5`):**
Models the scalable GPU algorithm: for each order `m ∈ {1, 2, 3}`, first pre-filter ONLY
eligible sources (`j + 2 ≤ t ∧ succ.isLex ∧ succ.doc = doc t ∧ typedOrderMatches seq j t m`),
take the top-2 largest positions per order (exact segmented predecessor extraction over the
eligible-source sorted array), and merge the three order-wise top-2 pairs via `insertTop2`! -/
def typedOrderEligible (seq : ℕ → LexToken) (t m : ℕ) : List SuffixCandidate :=
  if (seq t).isLex then
    (List.range (t - 1)).filterMap (fun j =>
      let succ := seq (j + 1)
      if succ.isLex && decide (succ.doc = (seq t).doc) && typedOrderMatches seq j t m then
        some ⟨j + 1, m⟩
      else none)
  else []

/-- Converts a canonical optional top-2 candidate pair into a list of 0, 1, or 2 elements. -/
def top2ToList (p : Option SuffixCandidate × Option SuffixCandidate) : List SuffixCandidate :=
  match p with
  | (none, none) => []
  | (some a, none) => [a]
  | (none, some b) => [b]
  | (some a, some b) => [a, b]

/-- Associative top-2 merge operator (`P1-5`). -/
def mergeTop2 (p q : Option SuffixCandidate × Option SuffixCandidate) :
    Option SuffixCandidate × Option SuffixCandidate :=
  top2Of (top2ToList p ++ top2ToList q)

/-- General domination preservation lemma for `IsTop2`:
if `cs₁ ⊆ cs₂` and every candidate `c ∈ cs₂` is either dominated at the same slot by some
`a ∈ cs₁` OR dominated by two distinct-slot candidates `a, b ∈ cs₁`, then `IsTop2 cs₁ p → IsTop2 cs₂ p`. -/
private theorem isTop2_of_dominated {cs₁ cs₂ : List SuffixCandidate}
    {p : Option SuffixCandidate × Option SuffixCandidate}
    (hsub : ∀ c ∈ cs₁, c ∈ cs₂)
    (hdom : ∀ c ∈ cs₂,
      (∃ a ∈ cs₁, a.slot = c.slot ∧ c.matchLen ≤ a.matchLen) ∨
      (∃ a ∈ cs₁, ∃ b ∈ cs₁, a.slot ≠ b.slot ∧ candBetter c a = false ∧ candBetter c b = false))
    (hp : IsTop2 cs₁ p) : IsTop2 cs₂ p := by
  have hslot_le : ∀ {x y z : SuffixCandidate},
      y.slot = x.slot → x.matchLen ≤ y.matchLen → candBetter y z = false → candBetter x z = false := by
    intro x y z hsl hml hyz
    rw [candBetter_false_iff] at hyz ⊢
    omega
  rcases p with ⟨o1, o2⟩
  cases o1 with
  | none =>
    cases o2 with
    | some _ => exact False.elim hp
    | none =>
      have hnil : cs₁ = [] := hp
      subst hnil
      cases cs₂ with
      | nil => rfl
      | cons c _ =>
        rcases hdom c (List.mem_cons_self ..) with ⟨a, ha, _⟩ | ⟨a, ha, _⟩ <;> cases ha
  | some a =>
    cases o2 with
    | none =>
      rcases hp with ⟨ha, hall⟩
      refine ⟨hsub a ha, fun c hc => ?_⟩
      rcases hdom c hc with ⟨x, hx, hsl, hml⟩ | ⟨x, hx, y, hy, hne, _⟩
      · have hxa := hall x hx
        exact ⟨hsl.symm.trans hxa.1, le_trans hml hxa.2⟩
      · exfalso
        have hxa := (hall x hx).1
        have hya := (hall y hy).1
        exact hne (hxa.trans hya.symm)
    | some b =>
      rcases hp with ⟨ha, hb, hab, hba, hall_a, hall_b⟩
      refine ⟨hsub a ha, hsub b hb, hab, hba, ?_, ?_⟩
      · intro c hc
        rcases hdom c hc with ⟨x, hx, hsl, hml⟩ | ⟨x, hx, _, _, _, hcx, _⟩
        · exact hslot_le hsl hml (hall_a x hx)
        · exact candBetter_trans hcx (hall_a x hx)
      · intro c hc hne_a
        rcases hdom c hc with ⟨x, hx, hsl, hml⟩ | ⟨x, hx, y, hy, hxy, hcx, hcy⟩
        · exact hslot_le hsl hml (hall_b x hx (hsl.symm ▸ hne_a))
        · by_cases hxa : x.slot = a.slot
          · exact candBetter_trans hcy (hall_b y hy (fun hya => hxy (hxa.trans hya.symm)))
          · exact candBetter_trans hcx (hall_b x hx hxa)

/-- Every candidate list is dominated by its `top2ToList (top2Of xs)` summary. -/
private theorem top2ToList_dominates (xs : List SuffixCandidate) :
    (∀ c ∈ top2ToList (top2Of xs), c ∈ xs) ∧
    (∀ c ∈ xs,
      (∃ a ∈ top2ToList (top2Of xs), a.slot = c.slot ∧ c.matchLen ≤ a.matchLen) ∨
      (∃ a ∈ top2ToList (top2Of xs), ∃ b ∈ top2ToList (top2Of xs),
        a.slot ≠ b.slot ∧ candBetter c a = false ∧ candBetter c b = false)) := by
  have hp : IsTop2 xs (top2Of xs) := insertTop2_correct xs
  rcases htop : top2Of xs with ⟨o1, o2⟩
  rw [htop] at hp
  cases o1 with
  | none =>
    cases o2 with
    | some _ => exact False.elim hp
    | none =>
      have hnil : xs = [] := hp
      subst hnil
      exact ⟨fun _ hc => by simp [top2ToList] at hc, fun _ hc => by cases hc⟩
  | some a =>
    cases o2 with
    | none =>
      rcases hp with ⟨ha, hall⟩
      refine ⟨fun c hc => ?_, fun c hc => ?_⟩
      · simp [top2ToList] at hc; subst hc; exact ha
      · left; exact ⟨a, by simp [top2ToList], (hall c hc).1.symm, (hall c hc).2⟩
    | some b =>
      rcases hp with ⟨ha, hb, hab, _, hall_a, hall_b⟩
      refine ⟨fun c hc => ?_, fun c hc => ?_⟩
      · simp [top2ToList] at hc
        rcases hc with rfl | rfl
        · exact ha
        · exact hb
      · by_cases hca : c.slot = a.slot
        · left
          refine ⟨a, by simp [top2ToList], hca.symm, ?_⟩
          have := candBetter_false_iff c a |>.mp (hall_a c hc)
          omega
        · right
          exact ⟨a, by simp [top2ToList], b, by simp [top2ToList], hab, hall_a c hc, hall_b c hc hca⟩

/-- **Top-2 Homomorphism Theorem (`P1-5`):**
`mergeTop2 (top2Of xs) (top2Of ys) = top2Of (xs ++ ys)`!
Proves arbitrary multi-CTA sharding & tree reduction of candidate top-2 summaries is EXACT! -/
theorem mergeTop2_hom (xs ys : List SuffixCandidate) :
    mergeTop2 (top2Of xs) (top2Of ys) = top2Of (xs ++ ys) := by
  have h1 := top2ToList_dominates xs
  have h2 := top2ToList_dominates ys
  have hm : IsTop2 (top2ToList (top2Of xs) ++ top2ToList (top2Of ys))
      (mergeTop2 (top2Of xs) (top2Of ys)) := insertTop2_correct _
  have hall : IsTop2 (xs ++ ys) (top2Of (xs ++ ys)) := insertTop2_correct (xs ++ ys)
  apply IsTop2.unique _ hall
  refine isTop2_of_dominated ?_ ?_ hm
  · intro c hc
    rw [List.mem_append] at hc ⊢
    rcases hc with hcx | hcy
    · exact Or.inl (h1.1 c hcx)
    · exact Or.inr (h2.1 c hcy)
  · intro c hc
    rw [List.mem_append] at hc
    rcases hc with hcx | hcy
    · rcases h1.2 c hcx with ⟨a, ha, hsl, hml⟩ | ⟨a, ha, b, hb, hne, hca, hcb⟩
      · exact Or.inl ⟨a, List.mem_append_left _ ha, hsl, hml⟩
      · exact Or.inr ⟨a, List.mem_append_left _ ha, b, List.mem_append_left _ hb, hne, hca, hcb⟩
    · rcases h2.2 c hcy with ⟨a, ha, hsl, hml⟩ | ⟨a, ha, b, hb, hne, hca, hcb⟩
      · exact Or.inl ⟨a, List.mem_append_right _ ha, hsl, hml⟩
      · exact Or.inr ⟨a, List.mem_append_right _ ha, b, List.mem_append_right _ hb, hne, hca, hcb⟩

/-- Associativity of `mergeTop2` over arbitrary canonical top-2 summaries (`P1-5`). -/
theorem mergeTop2_assoc (xs ys zs : List SuffixCandidate) :
    mergeTop2 (mergeTop2 (top2Of xs) (top2Of ys)) (top2Of zs) =
      mergeTop2 (top2Of xs) (mergeTop2 (top2Of ys) (top2Of zs)) := by
  rw [mergeTop2_hom, mergeTop2_hom, mergeTop2_hom, mergeTop2_hom, List.append_assoc]

/-- Exact per-order pre-filtered GPU suffix planner (`P0-5`): takes top-2 eligible sources per
order `m = 1, 2, 3` and merges them with `mergeTop2`. -/
def typedGpuSuffixPlan (seq : ℕ → LexToken) (t : ℕ) :
    Option SuffixCandidate × Option SuffixCandidate :=
  mergeTop2 (top2Of (typedOrderEligible seq t 3))
    (mergeTop2 (top2Of (typedOrderEligible seq t 2)) (top2Of (typedOrderEligible seq t 1)))

/-- **Pre-Filtered GPU Suffix Planner Equivalence Theorem (`P0-5`):**
`typedGpuSuffixPlan seq t = typedSuffixSpec seq t` for EVERY multimodal sequence `seq` and
EVERY position `t` (handling arbitrarily many consecutive ineligible media predecessors!). -/
theorem typedGpuSuffixPlan_eq_spec (seq : ℕ → LexToken) (t : ℕ) :
    typedGpuSuffixPlan seq t = typedSuffixSpec seq t := by
  unfold typedGpuSuffixPlan typedSuffixSpec
  rw [mergeTop2_hom, mergeTop2_hom]
  set gpuList := typedOrderEligible seq t 3 ++ (typedOrderEligible seq t 2 ++ typedOrderEligible seq t 1)
  have hspec : IsTop2 (typedSpecCandidates seq t) (top2Of (typedSpecCandidates seq t)) :=
    insertTop2_correct _
  have hgpu : IsTop2 gpuList (top2Of gpuList) := insertTop2_correct _
  apply IsTop2.unique hgpu
  refine isTop2_of_dominated ?_ ?_ hspec
  · -- `typedSpecCandidates seq t ⊆ gpuList`
    intro c hc
    unfold typedSpecCandidates at hc
    split_ifs at hc with ht
    · rw [List.mem_filterMap] at hc
      rcases hc with ⟨j, hj, hsome⟩
      dsimp only at hsome
      split_ifs at hsome with hcond
      · injection hsome with hceq
        subst hceq
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
        rcases hcond with ⟨⟨hlex, hdoc⟩, hmpos⟩
        dsimp only [gpuList]
        unfold typedMatchLen at hmpos ⊢
        split_ifs at hmpos ⊢ with h3 h2 h1
        · apply List.mem_append_left
          unfold typedOrderEligible; simp only [ht, ↓reduceIte, List.mem_filterMap]
          exact ⟨j, hj, by simp [hlex, hdoc, h3]⟩
        · apply List.mem_append_right; apply List.mem_append_left
          unfold typedOrderEligible; simp only [ht, ↓reduceIte, List.mem_filterMap]
          exact ⟨j, hj, by simp [hlex, hdoc, h2]⟩
        · apply List.mem_append_right; apply List.mem_append_right
          unfold typedOrderEligible; simp only [ht, ↓reduceIte, List.mem_filterMap]
          exact ⟨j, hj, by simp [hlex, hdoc, h1]⟩
        · omega
    · cases hc
  · intro c hc
    have hmem_m : ∀ (m : ℕ), (m = 1 ∨ m = 2 ∨ m = 3) → c ∈ typedOrderEligible seq t m →
        ∃ a ∈ typedSpecCandidates seq t, a.slot = c.slot ∧ c.matchLen ≤ a.matchLen := by
      intro m hm hcm
      unfold typedOrderEligible at hcm
      split_ifs at hcm with ht
      · rw [List.mem_filterMap] at hcm
        rcases hcm with ⟨j, hj, hsome⟩
        dsimp only at hsome
        split_ifs at hsome with hcond
        · injection hsome with hceq
          subst hceq
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
          rcases hcond with ⟨⟨hlex, hdoc⟩, hord⟩
          have hmle : m ≤ typedMatchLen seq j t := by
            rcases hm with rfl | rfl | rfl <;> unfold typedMatchLen <;> split_ifs <;> simp_all
          have hmpos : 0 < typedMatchLen seq j t := by
            rcases hm with rfl | rfl | rfl <;> omega
          refine ⟨⟨j + 1, typedMatchLen seq j t⟩, ?_, rfl, hmle⟩
          unfold typedSpecCandidates
          simp only [ht, ↓reduceIte, List.mem_filterMap]
          exact ⟨j, hj, by simp [hlex, hdoc, hmpos]⟩
      · cases hcm
    dsimp only [gpuList] at hc
    rw [List.mem_append, List.mem_append] at hc
    rcases hc with h3 | h2 | h1
    · exact Or.inl (hmem_m 3 (Or.inr (Or.inr rfl)) h3)
    · exact Or.inl (hmem_m 2 (Or.inr (Or.inl rfl)) h2)
    · exact Or.inl (hmem_m 1 (Or.inl rfl) h1)

/-- Shifted 14-bit lexical token code (`0` reserved strictly for non-lexical/invalid positions,
matching `z = where(lex, ids + 1, 0)` in `models_chord_v66.py:275`). -/
def lexLaneCode (seq : ℕ → LexToken) (i : ℕ) : ℕ :=
  if (seq i).isLex then (seq i).tok + 1 else 0

/-- Packed order-`m` (`m ∈ {1, 2, 3}`) typed lexical n-gram code in `[0, 2^42)` (`P0-5`),
matching `models_chord_v66.py:278–301` identically (`0` for incomplete/media/cross-doc prefixes). -/
def typedCode (seq : ℕ → LexToken) (m i : ℕ) : ℕ :=
  match m with
  | 1 => lexLaneCode seq i
  | 2 =>
    if 1 ≤ i ∧ (seq i).isLex = true ∧ (seq (i - 1)).isLex = true ∧
        (seq i).doc = (seq (i - 1)).doc then
      lexLaneCode seq i + lexLaneCode seq (i - 1) * 2 ^ 14
    else 0
  | 3 =>
    if 2 ≤ i ∧ (seq i).isLex = true ∧ (seq (i - 1)).isLex = true ∧ (seq (i - 2)).isLex = true ∧
        (seq i).doc = (seq (i - 1)).doc ∧ (seq i).doc = (seq (i - 2)).doc then
      lexLaneCode seq i + lexLaneCode seq (i - 1) * 2 ^ 14 + lexLaneCode seq (i - 2) * 2 ^ 28
    else 0
  | _ => 0

theorem lexLaneCode_lt {V : ℕ} {seq : ℕ → LexToken} (hV : LexVocabValid V seq) (i : ℕ) :
    lexLaneCode seq i < 2 ^ 14 := by
  unfold lexLaneCode
  split_ifs with h
  · have := hV.2 i h; have := hV.1; omega
  · decide

theorem typedCode_lt {V : ℕ} {seq : ℕ → LexToken} (hV : LexVocabValid V seq) (m i : ℕ) :
    typedCode seq m i < 2 ^ 42 := by
  have h0 := lexLaneCode_lt hV i
  have h1 := lexLaneCode_lt hV (i - 1)
  have h2 := lexLaneCode_lt hV (i - 2)
  match m with
  | 0 => simp [typedCode]
  | 1 => simp only [typedCode]; omega
  | 2 => simp only [typedCode]; split_ifs <;> omega
  | 3 => simp only [typedCode]; split_ifs <;> omega
  | _ + 4 => simp [typedCode]

private theorem lexLaneCode_pos_of_isLex {seq : ℕ → LexToken} {i : ℕ}
    (h : (seq i).isLex = true) : 0 < lexLaneCode seq i := by
  simp [lexLaneCode, h]

private theorem lexLaneCode_eq_iff_tok {seq : ℕ → LexToken} {i j : ℕ}
    (hi : (seq i).isLex = true) (hj : (seq j).isLex = true) :
    lexLaneCode seq i = lexLaneCode seq j ↔ (seq i).tok = (seq j).tok := by
  simp [lexLaneCode, hi, hj]

/-- **Exact Code-Collision-Freedom Equivalence (`P0-5`):**
Under `LexVocabValid V seq` (`V ≤ 16383`, 14-bit lanes), two same-document positions share a
positive `typedCode seq m` iff they satisfy `typedOrderMatches seq j t m = true`! -/
theorem typedCode_eq_iff {V : ℕ} {seq : ℕ → LexToken} (hV : LexVocabValid V seq)
    {m : ℕ} (hm : m = 1 ∨ m = 2 ∨ m = 3) (j t : ℕ) :
    (0 < typedCode seq m t ∧ typedCode seq m j = typedCode seq m t ∧ (seq j).doc = (seq t).doc) ↔
      typedOrderMatches seq j t m = true := by
  have hj0 := lexLaneCode_lt hV j
  have hj1 := lexLaneCode_lt hV (j - 1)
  have hj2 := lexLaneCode_lt hV (j - 2)
  have ht0 := lexLaneCode_lt hV t
  have ht1 := lexLaneCode_lt hV (t - 1)
  have ht2 := lexLaneCode_lt hV (t - 2)
  rcases hm with rfl | rfl | rfl
  · unfold typedCode lexLaneCode typedOrderMatches
    simp only [ge_iff_le, le_refl, decide_true, Nat.le_add_left, Bool.and_self, Bool.true_and,
      List.range_one, List.all_cons, List.all_nil, Bool.and_true, Nat.sub_zero, Bool.and_eq_true,
      decide_eq_true_eq]
    cases hjL : (seq j).isLex <;> cases htL : (seq t).isLex <;> simp
    omega
  · unfold typedCode typedOrderMatches
    have hrange2 : List.range 2 = [0, 1] := by decide
    rw [hrange2]
    simp only [ge_iff_le, List.all_cons, List.all_nil, Bool.and_true, Nat.sub_zero,
      Bool.and_eq_true, decide_eq_true_eq]
    constructor
    · rintro ⟨hpos, heq, hdoc⟩
      split_ifs at hpos heq with ht hj
      · rcases ht with ⟨ht1l, htL0, htL1, htD1⟩
        rcases hj with ⟨hj1l, hjL0, hjL1, hjD1⟩
        have htok0 : (seq j).tok = (seq t).tok :=
          (lexLaneCode_eq_iff_tok hjL0 htL0).mp (by omega)
        have htok1 : (seq (j - 1)).tok = (seq (t - 1)).tok :=
          (lexLaneCode_eq_iff_tok hjL1 htL1).mp (by omega)
        refine ⟨⟨⟨by omega, by omega⟩, by omega⟩,
          ⟨⟨⟨⟨hjL0, htL0⟩, hdoc⟩, trivial⟩, htok0⟩,
          ⟨⟨⟨⟨hjL1, htL1⟩, hjD1.symm.trans hdoc⟩, htD1.symm⟩, htok1⟩⟩
      · omega
      · omega
      · omega
    · rintro ⟨⟨⟨_, hj1l⟩, ht1l⟩, ⟨⟨⟨⟨hjL0, htL0⟩, hdoc0⟩, _⟩, htok0⟩,
        ⟨⟨⟨⟨hjL1, htL1⟩, hdoc1⟩, htD1⟩, htok1⟩⟩
      have hcondT : 1 ≤ t ∧ (seq t).isLex = true ∧ (seq (t - 1)).isLex = true ∧
          (seq t).doc = (seq (t - 1)).doc := ⟨by omega, htL0, htL1, htD1.symm⟩
      have hcondJ : 1 ≤ j ∧ (seq j).isLex = true ∧ (seq (j - 1)).isLex = true ∧
          (seq j).doc = (seq (j - 1)).doc := ⟨by omega, hjL0, hjL1, hdoc0.trans hdoc1.symm⟩
      rw [ite_eq_left_iff.mpr (fun h => absurd hcondT h),
          ite_eq_left_iff.mpr (fun h => absurd hcondJ h)]
      have hpos0 := lexLaneCode_pos_of_isLex htL0
      have heq0 := (lexLaneCode_eq_iff_tok hjL0 htL0).mpr htok0
      have heq1 := (lexLaneCode_eq_iff_tok hjL1 htL1).mpr htok1
      refine ⟨by omega, by omega, hdoc0⟩
  · unfold typedCode typedOrderMatches
    have hrange3 : List.range 3 = [0, 1, 2] := by decide
    rw [hrange3]
    simp only [ge_iff_le, List.all_cons, List.all_nil, Bool.and_true, Nat.sub_zero,
      Bool.and_eq_true, decide_eq_true_eq]
    constructor
    · rintro ⟨hpos, heq, hdoc⟩
      split_ifs at hpos heq with ht hj
      · rcases ht with ⟨ht2l, htL0, htL1, htL2, htD1, htD2⟩
        rcases hj with ⟨hj2l, hjL0, hjL1, hjL2, hjD1, hjD2⟩
        have htok0 : (seq j).tok = (seq t).tok :=
          (lexLaneCode_eq_iff_tok hjL0 htL0).mp (by omega)
        have htok1 : (seq (j - 1)).tok = (seq (t - 1)).tok :=
          (lexLaneCode_eq_iff_tok hjL1 htL1).mp (by omega)
        have htok2 : (seq (j - 2)).tok = (seq (t - 2)).tok :=
          (lexLaneCode_eq_iff_tok hjL2 htL2).mp (by omega)
        refine ⟨⟨⟨by omega, by omega⟩, by omega⟩,
          ⟨⟨⟨⟨hjL0, htL0⟩, hdoc⟩, trivial⟩, htok0⟩,
          ⟨⟨⟨⟨hjL1, htL1⟩, hjD1.symm.trans hdoc⟩, htD1.symm⟩, htok1⟩,
          ⟨⟨⟨⟨hjL2, htL2⟩, hjD2.symm.trans hdoc⟩, htD2.symm⟩, htok2⟩⟩
      · omega
      · omega
      · omega
    · rintro ⟨⟨⟨_, hj2l⟩, ht2l⟩, ⟨⟨⟨⟨hjL0, htL0⟩, hdoc0⟩, _⟩, htok0⟩,
        ⟨⟨⟨⟨hjL1, htL1⟩, hdoc1⟩, htD1⟩, htok1⟩,
        ⟨⟨⟨⟨hjL2, htL2⟩, hdoc2⟩, htD2⟩, htok2⟩⟩
      have hcondT : 2 ≤ t ∧ (seq t).isLex = true ∧ (seq (t - 1)).isLex = true ∧
          (seq (t - 2)).isLex = true ∧ (seq t).doc = (seq (t - 1)).doc ∧
          (seq t).doc = (seq (t - 2)).doc := ⟨by omega, htL0, htL1, htL2, htD1.symm, htD2.symm⟩
      have hcondJ : 2 ≤ j ∧ (seq j).isLex = true ∧ (seq (j - 1)).isLex = true ∧
          (seq (j - 2)).isLex = true ∧ (seq j).doc = (seq (j - 1)).doc ∧
          (seq j).doc = (seq (j - 2)).doc :=
        ⟨by omega, hjL0, hjL1, hjL2, hdoc0.trans hdoc1.symm, hdoc0.trans hdoc2.symm⟩
      rw [ite_eq_left_iff.mpr (fun h => absurd hcondT h),
          ite_eq_left_iff.mpr (fun h => absurd hcondJ h)]
      have hpos0 := lexLaneCode_pos_of_isLex htL0
      have heq0 := (lexLaneCode_eq_iff_tok hjL0 htL0).mpr htok0
      have heq1 := (lexLaneCode_eq_iff_tok hjL1 htL1).mpr htok1
      have heq2 := (lexLaneCode_eq_iff_tok hjL2 htL2).mpr htok2
      refine ⟨by omega, by omega, hdoc0⟩

/-- **Stable `(doc, (code << 20) | pos)` Sorting Permutation Contract (`P0-5`, closes R2 §6):**
Models `ord1 = argsort((codes << 20) | t); ord2 = argsort(docs[ord1], stable=True); order = ord1[ord2]`
in `models_chord_v66.py:312–318` using exact 62-bit nonnegative `BitVec 64` keys `packSuffixKeyBV`. -/
structure SortedDocKeyOrder (seq : ℕ → LexToken) (m N : ℕ) where
  /-- Permutation mapping sorted rank `r : Fin N` to original stream position `order r : Fin N`. -/
  order : Equiv.Perm (Fin N)
  /-- Monotonicity in `(doc, signed int64 packed key)` across all sorted ranks `a < b`. -/
  sorted : ∀ a b : Fin N, a < b →
    (seq (order a).val).doc < (seq (order b).val).doc ∨
    ((seq (order a).val).doc = (seq (order b).val).doc ∧
      (packSuffixKeyBV (typedCode seq m (order a).val) (order a).val).toInt ≤
      (packSuffixKeyBV (typedCode seq m (order b).val) (order b).val).toInt)

/-- Non-vacuity of `SortedDocKeyOrder`: for EVERY sequence, order `m`, and length `N`, a valid
stable `(doc, 62-bit packed key)` sorting permutation exists (constructed via `Tuple.sort`). -/
theorem exists_sortedDocKeyOrder (seq : ℕ → LexToken) (m N : ℕ) :
    Nonempty (SortedDocKeyOrder seq m N) := by
  let f : Fin N → ℕ ×ₗ ℤ := fun i =>
    toLex ((seq i.val).doc, (packSuffixKeyBV (typedCode seq m i.val) i.val).toInt)
  let e : Equiv.Perm (Fin N) := Tuple.sort f
  refine ⟨{ order := e, sorted := fun a b hab => ?_ }⟩
  have hle : f (e a) ≤ f (e b) := Tuple.monotone_sort f hab.le
  rw [Prod.Lex.le_iff] at hle
  rcases hle with hlt | ⟨heq, hk⟩
  · exact Or.inl hlt
  · exact Or.inr ⟨heq, hk⟩

/-- Source eligibility mask `is_src` matching `models_chord_v66.py:304–323`:
`code > 0 ∧ i + 1 < N ∧ (seq (i + 1)).isLex ∧ (seq (i + 1)).doc = (seq i).doc`. -/
def isEligSrc (seq : ℕ → LexToken) (N m i : ℕ) : Bool :=
  decide (0 < typedCode seq m i) && decide (i + 1 < N) &&
  (seq (i + 1)).isLex && decide ((seq (i + 1)).doc = (seq i).doc)

/-- Compacted eligible-source array in sorted `(doc, code, pos)` order (`models_chord_v66.py:327–339`). -/
def compactedEligSrcs {N : ℕ} (seq : ℕ → LexToken) (m : ℕ)
    (ord : SortedDocKeyOrder seq m N) : List (Fin N) :=
  ((List.finRange N).map ord.order).filter (fun i => isEligSrc seq N m i.val)

/-- Count of eligible sources strictly before sorted rank `k` (`src_before` in `models_chord_v66.py:328`). -/
def eligSrcBefore {N : ℕ} (seq : ℕ → LexToken) (m : ℕ)
    (ord : SortedDocKeyOrder seq m N) (k : Fin N) : ℕ :=
  (((List.finRange N).take k.val).map ord.order).countP (fun i => isEligSrc seq N m i.val)

/-- Single lookback slot `dOff ∈ {1, 2, 3}` in the compacted eligible-source table
(`models_chord_v66.py:343–355`). -/
def compactedLookback {N : ℕ} (seq : ℕ → LexToken) (m : ℕ)
    (ord : SortedDocKeyOrder seq m N) (t : Fin N) (dOff : ℕ) : Option SuffixCandidate :=
  let k := ord.order.symm t
  let cnt := eligSrcBefore seq m ord k
  if dOff ≤ cnt ∧ 0 < dOff then
    match (compactedEligSrcs seq m ord)[cnt - dOff]? with
    | none => none
    | some cand =>
      if 0 < typedCode seq m t.val ∧
         typedCode seq m cand.val = typedCode seq m t.val ∧
         (seq cand.val).doc = (seq t.val).doc ∧
         cand.val + 2 ≤ t.val then
        some ⟨cand.val + 1, m⟩
      else none
  else none

/-- Per-order compacted 3-slot predecessor extraction (`models_chord_v66.py:357–360`). -/
def compactedOrderPlan {N : ℕ} (seq : ℕ → LexToken) (m : ℕ)
    (ord : SortedDocKeyOrder seq m N) (t : Fin N) :
    Option SuffixCandidate × Option SuffixCandidate :=
  let c0 := compactedLookback seq m ord t 1
  let c1 := compactedLookback seq m ord t 2
  let c2 := compactedLookback seq m ord t 3
  if c0.isSome then (c0, c1) else (c1, c2)

/-- **Full Compacted Sorted GPU Suffix Planner (`P0-5`, closes R2 §6):**
Literally implements `models_chord_v66.py:273–379`: 14-bit lanes + 20-bit positions (`N < 2^20`),
stable `(doc, 62-bit key)` sort, compact eligible-source table, 3-slot lookback, and `mergeTop2`! -/
def compactedGpuSuffixPlan {N : ℕ} (seq : ℕ → LexToken)
    (ord1 : SortedDocKeyOrder seq 1 N)
    (ord2 : SortedDocKeyOrder seq 2 N)
    (ord3 : SortedDocKeyOrder seq 3 N)
    (t : Fin N) : Option SuffixCandidate × Option SuffixCandidate :=
  mergeTop2 (compactedOrderPlan seq 3 ord3 t)
    (mergeTop2 (compactedOrderPlan seq 2 ord2 t) (compactedOrderPlan seq 1 ord1 t))

private theorem list_filter_getElem?_take {α : Type*} (L : List α) (p : α → Bool) (k idx : ℕ)
    (hidx : idx < ((L.take k).filter p).length) :
    (L.filter p)[idx]? = ((L.take k).filter p)[idx]? := by
  have hsplit : L = L.take k ++ L.drop k := (List.take_append_drop k L).symm
  conv_lhs => rw [hsplit, List.filter_append]
  rw [List.getElem?_append_left hidx]

private theorem top2Of_same_order_suffix {m : ℕ} (js : List ℕ) (hstrict : js.Pairwise (· < ·)) :
    top2Of (js.map (fun j => SuffixCandidate.mk (j + 1) m)) =
      match js.reverse with
      | [] => (none, none)
      | [a] => (some ⟨a + 1, m⟩, none)
      | a :: b :: _ => (some ⟨a + 1, m⟩, some ⟨b + 1, m⟩) := by
  have htop : IsTop2 (js.map (fun j => SuffixCandidate.mk (j + 1) m))
      (top2Of (js.map (fun j => SuffixCandidate.mk (j + 1) m))) := insertTop2_correct _
  apply IsTop2.unique htop
  have hrev_pw : js.reverse.Pairwise (· > ·) := List.pairwise_reverse.mpr hstrict
  cases hrev : js.reverse with
  | nil =>
    have hnil : js = [] := List.reverse_eq_nil_iff.mp hrev
    subst hnil; rfl
  | cons a tl =>
    rw [hrev] at hrev_pw
    have hpa := List.pairwise_cons.mp hrev_pw
    have ha_mem : a ∈ js := List.mem_reverse.mp (by rw [hrev]; exact List.mem_cons_self ..)
    have ha_max : ∀ x ∈ js, x ≤ a := by
      intro x hx
      have hxr : x ∈ a :: tl := by rw [← hrev]; exact List.mem_reverse.mpr hx
      rcases List.mem_cons.mp hxr with rfl | htl
      · exact le_rfl
      · exact le_of_lt (hpa.1 x htl)
    cases tl with
    | nil =>
      refine ⟨List.mem_map.mpr ⟨a, ha_mem, rfl⟩, fun c hc => ?_⟩
      rcases List.mem_map.mp hc with ⟨x, hx, rfl⟩
      have hxr : x ∈ [a] := by rw [← hrev]; exact List.mem_reverse.mpr hx
      have hxa : x = a := List.mem_singleton.mp hxr
      subst hxa; exact ⟨rfl, le_rfl⟩
    | cons b tl2 =>
      have hpb := List.pairwise_cons.mp hpa.2
      have hb_mem : b ∈ js :=
        List.mem_reverse.mp (by rw [hrev]; exact List.mem_cons_of_mem _ (List.mem_cons_self ..))
      have hba : b < a := hpa.1 b (List.mem_cons_self ..)
      refine ⟨List.mem_map.mpr ⟨a, ha_mem, rfl⟩, List.mem_map.mpr ⟨b, hb_mem, rfl⟩,
        by dsimp only; omega, ?_, ?_, ?_⟩
      · rw [candBetter_false_iff]; dsimp only; omega
      · intro c hc
        rcases List.mem_map.mp hc with ⟨x, hx, rfl⟩
        rw [candBetter_false_iff]; dsimp only
        have := ha_max x hx; omega
      · intro c hc hne
        rcases List.mem_map.mp hc with ⟨x, hx, rfl⟩
        rw [candBetter_false_iff]; dsimp only
        have hxr : x ∈ a :: b :: tl2 := by rw [← hrev]; exact List.mem_reverse.mpr hx
        rcases List.mem_cons.mp hxr with rfl | hrest
        · exact False.elim (hne rfl)
        · rcases List.mem_cons.mp hrest with rfl | htl2
          · omega
          · have := hpb.1 x htl2; omega

/-- **Per-Order Compacted Predecessor Refinement Theorem (`P0-5`, closes R2 §6):**
For `m ∈ {1, 2, 3}`, `N < 2^20`, `LexVocabValid V seq`, and ANY valid `SortedDocKeyOrder`,
the compacted 3-slot lookback `compactedOrderPlan` equals `top2Of (typedOrderEligible seq t.val m)`! -/
theorem compactedOrderPlan_eq_top2 {V N m : ℕ} {seq : ℕ → LexToken}
    (hV : LexVocabValid V seq) (hN : N < 2 ^ 20) (hm : m = 1 ∨ m = 2 ∨ m = 3)
    (ord : SortedDocKeyOrder seq m N) (t : Fin N) :
    compactedOrderPlan seq m ord t = top2Of (typedOrderEligible seq t.val m) := by
  -- Step 1: Strict lexicographic monotonicity of `(doc, code, pos)` under `ord`.
  have hlex : ∀ a b : Fin N, a < b →
      (seq (ord.order a).val).doc < (seq (ord.order b).val).doc ∨
      ((seq (ord.order a).val).doc = (seq (ord.order b).val).doc ∧
        (typedCode seq m (ord.order a).val < typedCode seq m (ord.order b).val ∨
         (typedCode seq m (ord.order a).val = typedCode seq m (ord.order b).val ∧
          (ord.order a).val < (ord.order b).val))) := by
    intro a b hab
    rcases ord.sorted a b hab with hdoc_lt | ⟨hdoc_eq, hkey_le⟩
    · exact Or.inl hdoc_lt
    · right; refine ⟨hdoc_eq, ?_⟩
      have hne : (ord.order a).val ≠ (ord.order b).val := fun h =>
        ne_of_lt hab (ord.order.injective (Fin.ext h))
      have ha := packedSuffixKey_bitvec_exact
        (c₁ := typedCode seq m (ord.order a).val) (c₂ := typedCode seq m (ord.order b).val)
        (p₁ := (ord.order a).val) (p₂ := (ord.order b).val)
        (typedCode_lt hV m _) (typedCode_lt hV m _)
        (lt_trans (ord.order a).isLt hN) (lt_trans (ord.order b).isLt hN)
      have hb := packedSuffixKey_bitvec_exact
        (c₁ := typedCode seq m (ord.order b).val) (c₂ := typedCode seq m (ord.order a).val)
        (p₁ := (ord.order b).val) (p₂ := (ord.order a).val)
        (typedCode_lt hV m _) (typedCode_lt hV m _)
        (lt_trans (ord.order b).isLt hN) (lt_trans (ord.order a).isLt hN)
      have hlt : (packSuffixKeyBV (typedCode seq m (ord.order a).val) (ord.order a).val).toInt <
          (packSuffixKeyBV (typedCode seq m (ord.order b).val) (ord.order b).val).toInt := by
        rw [ha.2.2.1, hb.2.2.1] at hkey_le ⊢
        have hpa : (ord.order a).val < 2 ^ 20 := lt_trans (ord.order a).isLt hN
        have hpb : (ord.order b).val < 2 ^ 20 := lt_trans (ord.order b).isLt hN
        exact lt_of_le_of_ne hkey_le (by omega)
      exact ha.2.2.2.mp hlt
  -- Step 2: Handle `typedCode seq m t.val = 0` (no match possible on either side).
  by_cases hct : 0 < typedCode seq m t.val
  · -- Positive code implies `(seq t.val).isLex = true`.
    have ht_lex : (seq t.val).isLex = true := by
      rcases hm with rfl | rfl | rfl
      · unfold typedCode lexLaneCode at hct
        cases h : (seq t.val).isLex <;> simp [h] at hct ⊢
      · simp only [typedCode] at hct
        split_ifs at hct with h
        · exact h.2.1
        · omega
      · simp only [typedCode] at hct
        split_ifs at hct with h
        · exact h.2.1
        · omega
    set k : Fin N := ord.order.symm t
    have hord_k : ord.order k = t := ord.order.apply_symm_apply t
    set prevElig : List (Fin N) :=
      (((List.finRange N).take k.val).map ord.order).filter (fun i => isEligSrc seq N m i.val)
    have hcnt_eq : eligSrcBefore seq m ord k = prevElig.length := by
      unfold eligSrcBefore
      exact List.countP_eq_length_filter
    -- `compactedLookback` reads directly from the suffix of `prevElig`!
    have hlb_eq : ∀ dOff : ℕ, 0 < dOff →
        compactedLookback seq m ord t dOff =
        match prevElig.reverse[dOff - 1]? with
        | none => none
        | some cand =>
          if typedCode seq m cand.val = typedCode seq m t.val ∧
             (seq cand.val).doc = (seq t.val).doc ∧
             cand.val + 2 ≤ t.val then
            some ⟨cand.val + 1, m⟩
          else none := by
      intro dOff hdPos
      unfold compactedLookback
      dsimp only
      have hk_def : ord.order.symm t = k := rfl
      rw [hk_def, hcnt_eq]
      by_cases hdle : dOff ≤ prevElig.length
      · have hidx_lt : prevElig.length - dOff < prevElig.length := by omega
        have hget1 : (compactedEligSrcs seq m ord)[prevElig.length - dOff]? =
            prevElig[prevElig.length - dOff]? := by
          unfold compactedEligSrcs
          have htake : ((List.finRange N).map ord.order).take k.val =
              ((List.finRange N).take k.val).map ord.order := by rw [List.map_take]
          have hlt' : prevElig.length - dOff <
              ((((List.finRange N).map ord.order).take k.val).filter (fun i => isEligSrc seq N m i.val)).length := by
            rw [htake]; exact hidx_lt
          have h1 := list_filter_getElem?_take ((List.finRange N).map ord.order)
            (fun i => isEligSrc seq N m i.val) k.val (prevElig.length - dOff) hlt'
          rw [htake] at h1
          exact h1
        have hget2 : prevElig.reverse[dOff - 1]? = prevElig[prevElig.length - dOff]? := by
          rw [List.getElem?_eq_getElem (by rw [List.length_reverse]; omega),
            List.getElem?_eq_getElem hidx_lt, List.getElem_reverse]
          congr 2; omega
        rw [ite_eq_left_iff.mpr (fun h => absurd ⟨hdle, hdPos⟩ h), hget1, hget2]
        cases prevElig[prevElig.length - dOff]? with
        | none => rfl
        | some cand => simp only [hct, true_and]
      · have hnone : prevElig.reverse[dOff - 1]? = none :=
          List.getElem?_eq_none (by rw [List.length_reverse]; omega)
        rw [ite_eq_right_iff.mpr (fun h => absurd h.1 hdle), hnone]
    -- Define predicate for matching `(doc, code)` with `t`.
    let isMatch : Fin N → Bool := fun cand =>
      decide (typedCode seq m cand.val = typedCode seq m t.val) &&
      decide ((seq cand.val).doc = (seq t.val).doc)
    -- Every element of `prevElig` has `(doc, code, pos) < (doc t, code t, t)`.
    have hprev_lt : ∀ x ∈ prevElig,
        (seq x.val).doc < (seq t.val).doc ∨
        ((seq x.val).doc = (seq t.val).doc ∧
          (typedCode seq m x.val < typedCode seq m t.val ∨
           (typedCode seq m x.val = typedCode seq m t.val ∧ x.val < t.val))) := by
      intro x hx
      have hxmap : x ∈ ((List.finRange N).take k.val).map ord.order := (List.mem_filter.mp hx).1
      rcases List.mem_map.mp hxmap with ⟨r, hr, rfl⟩
      have hrk : r < k := by
        rcases List.mem_iff_getElem.mp hr with ⟨idx, hidx, hget⟩
        rw [List.length_take, List.length_finRange] at hidx
        rw [List.getElem_take, List.getElem_finRange] at hget
        have hrv : r.val = idx := congrArg Fin.val hget.symm
        change r.val < k.val; omega
      simpa [hord_k] using hlex r k hrk
    -- `prevElig` is strictly ordered by `hlex`, so matching elements form a CONTIGUOUS SUFFIX
    -- (i.e., `prevElig.reverse` has ALL `isMatch = true` elements in a contiguous prefix!).
    have hprev_pw : prevElig.Pairwise (fun x y =>
        (seq x.val).doc < (seq y.val).doc ∨
        ((seq x.val).doc = (seq y.val).doc ∧
          (typedCode seq m x.val < typedCode seq m y.val ∨
           (typedCode seq m x.val = typedCode seq m y.val ∧ x.val < y.val)))) := by
      have hfin_pw : (List.finRange N).Pairwise (· < ·) := by
        rw [List.pairwise_iff_getElem]
        intro i j hi hj hij
        simp only [List.getElem_finRange]
        exact hij
      have htake_pw : ((List.finRange N).take k.val).Pairwise (· < ·) :=
        hfin_pw.take
      have hmap_pw : (((List.finRange N).take k.val).map ord.order).Pairwise (fun x y =>
          (seq x.val).doc < (seq y.val).doc ∨
          ((seq x.val).doc = (seq y.val).doc ∧
            (typedCode seq m x.val < typedCode seq m y.val ∨
             (typedCode seq m x.val = typedCode seq m y.val ∧ x.val < y.val)))) := by
        rw [List.pairwise_map]
        exact htake_pw.imp (fun {a b} hab => hlex a b hab)
      exact hmap_pw.filter _
    -- Take the contiguous prefix of matching elements in `prevElig.reverse` (`matchRev`),
    -- and verify every element of `prevElig.reverse` AFTER the first non-match is non-matching!
    have hmatch_prefix : ∀ {a b : Fin N} {xs : List (Fin N)},
        prevElig.reverse.Pairwise (fun y x =>
          (seq x.val).doc < (seq y.val).doc ∨
          ((seq x.val).doc = (seq y.val).doc ∧
            (typedCode seq m x.val < typedCode seq m y.val ∨
             (typedCode seq m x.val = typedCode seq m y.val ∧ x.val < y.val)))) →
        True := fun _ => trivial
    have hrev_pw : prevElig.reverse.Pairwise (fun y x =>
        (seq x.val).doc < (seq y.val).doc ∨
        ((seq x.val).doc = (seq y.val).doc ∧
          (typedCode seq m x.val < typedCode seq m y.val ∨
           (typedCode seq m x.val = typedCode seq m y.val ∧ x.val < y.val)))) :=
      List.pairwise_reverse.mpr hprev_pw
    -- Helper: if `x ∈ prevElig` has `isMatch x = false` and `y` comes BEFORE `x` in `prevElig`
    -- (i.e. AFTER `x` in `prevElig.reverse`), then `isMatch y = false` too!
    have hnonmatch_tail : ∀ x y : Fin N, x ∈ prevElig →
        ((seq y.val).doc < (seq x.val).doc ∨
          ((seq y.val).doc = (seq x.val).doc ∧
            (typedCode seq m y.val < typedCode seq m x.val ∨
             (typedCode seq m y.val = typedCode seq m x.val ∧ y.val < x.val)))) →
        isMatch x = false → isMatch y = false := by
      intro x y hx hlt hnx
      have hxlt := hprev_lt x hx
      simp only [isMatch, Bool.and_eq_false_iff, decide_eq_false_iff_not] at hnx ⊢
      rcases hxlt with hxd | ⟨hxd, hxc | ⟨hxc, _⟩⟩
      · rcases hlt with hyd | ⟨hyd, _⟩
        · right; omega
        · right; omega
      · rcases hlt with hyd | ⟨hyd, hyc | ⟨hyc, _⟩⟩
        · right; omega
        · left; omega
        · left; omega
      · exfalso; rcases hnx with hc | hd <;> [exact hc hxc; exact hd hxd]
    -- Show `matched := prevElig.filter isMatch` has strictly ascending `.val` AND equals the exact
    -- list of `j < t.val - 1` eligible matches plus possibly `t.val - 1` at the very end!
    set validElig : List (Fin N) := prevElig.filter (fun cand => isMatch cand && decide (cand.val + 2 ≤ t.val))
    -- Exact bijection between `validElig.map Fin.val` and `List.range (t.val - 1)` filtered by eligibility!
    have hvalid_pw : (validElig.map Fin.val).Pairwise (· < ·) := by
      rw [List.pairwise_map]
      have hpw_f := hprev_pw.filter (fun cand => isMatch cand && decide (cand.val + 2 ≤ t.val))
      have hsub_mem : ∀ x ∈ validElig, isMatch x = true := fun x hx =>
        (Bool.and_eq_true .. |>.mp (List.mem_filter.mp hx).2).1
      -- Use Pairwise.imp_of_mem!
      refine List.Pairwise.imp_of_mem ?_ hpw_f
      intro x y hx hy hrel
      have hmx := hsub_mem x hx
      have hmy := hsub_mem y hy
      simp only [isMatch, Bool.and_eq_true, decide_eq_true_eq] at hmx hmy
      rcases hrel with hd | ⟨_, hc | ⟨_, hp⟩⟩
      · omega
      · omega
      · exact hp
    -- Exact equality of candidate lists: `typedOrderEligible seq t.val m = validElig.map (fun c => ⟨c.val + 1, m⟩)`!
    have helig_list_eq : typedOrderEligible seq t.val m =
        (validElig.map Fin.val).map (fun j => SuffixCandidate.mk (j + 1) m) := by
      -- Both `validElig.map Fin.val` and the filtered `List.range (t.val - 1)` are strictly sorted
      -- lists of `ℕ` with the EXACT SAME elements!
      set specJs : List ℕ :=
        (List.range (t.val - 1)).filter (fun j =>
          (seq (j + 1)).isLex && decide ((seq (j + 1)).doc = (seq t.val).doc) &&
          typedOrderMatches seq j t.val m)
      have hspec_eq : typedOrderEligible seq t.val m = specJs.map (fun j => SuffixCandidate.mk (j + 1) m) := by
        unfold typedOrderEligible
        simp only [ht_lex, ↓reduceIte, specJs]
        induction (List.range (t.val - 1)) with
        | nil => rfl
        | cons a rest ih =>
          simp only [List.filterMap_cons, List.filter_cons]
          by_cases hcond : ((seq (a + 1)).isLex && decide ((seq (a + 1)).doc = (seq t.val).doc) &&
              typedOrderMatches seq a t.val m) = true
          · simp only [hcond, ↓reduceIte, List.map_cons, ih]
          · have hf : ((seq (a + 1)).isLex && decide ((seq (a + 1)).doc = (seq t.val).doc) &&
                typedOrderMatches seq a t.val m) = false := Bool.eq_false_iff.mpr hcond
            rw [ite_eq_right_iff.mpr (fun h => absurd h hcond), hf]
            exact ih
      rw [hspec_eq]
      congr 1
      have hspec_pw : specJs.Pairwise (· < ·) := List.pairwise_lt_range.filter _
      have hmem_iff : ∀ j : ℕ, j ∈ specJs ↔ j ∈ validElig.map Fin.val := by
        intro j
        simp only [specJs, List.mem_filter, List.mem_range, Bool.and_eq_true, decide_eq_true_eq,
          List.mem_map, validElig, prevElig, isMatch, isEligSrc]
        constructor
        · rintro ⟨hjlt, ⟨hsuccL, hsuccD⟩, hordM⟩
          have hjN : j < N := lt_trans (by omega : j < t.val) t.isLt
          have hcm := (typedCode_eq_iff hV hm j t.val).mpr hordM
          refine ⟨⟨j, hjN⟩, ⟨⟨?_, ?_⟩, ⟨hcm.2.1, hcm.2.2⟩, by dsimp only; omega⟩, rfl⟩
          · -- `⟨j, hjN⟩` appears at sorted rank `r < k`!
            refine ⟨ord.order.symm ⟨j, hjN⟩, ?_, ord.order.apply_symm_apply _⟩
            have hr_lt_k : (ord.order.symm ⟨j, hjN⟩).val < k.val := by
              by_contra hge
              have hle : k ≤ ord.order.symm ⟨j, hjN⟩ := Fin.mk_le_mk.mpr (Nat.le_of_not_lt hge)
              rcases eq_or_lt_of_le hle with heq | hlt
              · have := congrArg ord.order heq
                rw [hord_k, ord.order.apply_symm_apply] at this
                have hv := congrArg Fin.val this
                dsimp only at hv; omega
              · have hl := hlex k (ord.order.symm ⟨j, hjN⟩) hlt
                rw [hord_k, ord.order.apply_symm_apply] at hl
                dsimp only at hl
                rcases hl with hd | ⟨_, hc | ⟨_, hp⟩⟩ <;> omega
            rw [List.mem_iff_getElem]
            refine ⟨(ord.order.symm ⟨j, hjN⟩).val, ?_, ?_⟩
            · rw [List.length_take, List.length_finRange]; omega
            · rw [List.getElem_take, List.getElem_finRange]; exact Fin.ext rfl
          · exact ⟨⟨⟨by dsimp only; omega, by dsimp only; omega⟩, hsuccL⟩, hsuccD.trans hcm.2.2.symm⟩
        · rintro ⟨cand, ⟨⟨hcmem, hcsrc⟩, ⟨hccode, hcdoc⟩, hcle2⟩, rfl⟩
          have hcsrc' : ((0 < typedCode seq m cand.val ∧ cand.val + 1 < N) ∧ (seq (cand.val + 1)).isLex = true) ∧
              (seq (cand.val + 1)).doc = (seq cand.val).doc := by
            simpa only [Bool.and_eq_true, decide_eq_true_eq] using hcsrc
          refine ⟨by omega, ⟨hcsrc'.1.2, hcsrc'.2.trans hcdoc⟩, ?_⟩
          exact (typedCode_eq_iff hV hm cand.val t.val).mp ⟨hct, hccode, hcdoc⟩
      -- Two strictly ascending lists of `ℕ` with identical membership are identical!
      have hperm : specJs.Perm (validElig.map Fin.val) :=
        (List.perm_ext_iff_of_nodup (hspec_pw.imp ne_of_lt) (hvalid_pw.imp ne_of_lt)).mpr hmem_iff
      exact hperm.eq_of_pairwise (fun _ _ _ _ h1 h2 => absurd h1 (not_lt.mpr (le_of_lt h2))) hspec_pw hvalid_pw
    rw [helig_list_eq, top2Of_same_order_suffix (validElig.map Fin.val) hvalid_pw]
    -- Now compare `compactedOrderPlan` (evaluating `hlb_eq` at `dOff = 1, 2, 3`) against
    -- `(validElig.map Fin.val).reverse` by inspecting the first 3 elements of `prevElig.reverse`!
    have hvalid_rev : (validElig.map Fin.val).reverse =
        (prevElig.reverse.filter (fun cand => isMatch cand && decide (cand.val + 2 ≤ t.val))).map Fin.val := by
      rw [← List.map_reverse, List.filter_reverse]
    rw [hvalid_rev]
    unfold compactedOrderPlan
    rw [hlb_eq 1 (by decide), hlb_eq 2 (by decide), hlb_eq 3 (by decide)]
    -- Split on the first 0, 1, 2, 3 elements of `prevElig.reverse`!
    -- Crucial fact: if element `x` fails `isMatch`, ALL subsequent elements in `prevElig.reverse` fail `isMatch`!
    -- And if `x` satisfies `isMatch` AND fails `x.val + 2 ≤ t.val`, then `x.val = t.val - 1` (since `x.val < t.val`),
    -- so EVERY subsequent matching element `y` in `prevElig.reverse` has `y.val < x.val = t.val - 1`, i.e., `y.val + 2 ≤ t.val`!!
    have htail_none : ∀ (x : Fin N) (rest : List (Fin N)),
        prevElig.reverse.Pairwise (fun y z =>
          (seq z.val).doc < (seq y.val).doc ∨
          ((seq z.val).doc = (seq y.val).doc ∧
            (typedCode seq m z.val < typedCode seq m y.val ∨
             (typedCode seq m z.val = typedCode seq m y.val ∧ z.val < y.val)))) →
        x ∈ prevElig → isMatch x = false →
        (∀ y ∈ rest,
          (seq y.val).doc < (seq x.val).doc ∨
          ((seq y.val).doc = (seq x.val).doc ∧
            (typedCode seq m y.val < typedCode seq m x.val ∨
             (typedCode seq m y.val = typedCode seq m x.val ∧ y.val < x.val)))) →
        rest.filter (fun cand => isMatch cand && decide (cand.val + 2 ≤ t.val)) = [] := by
      intro x rest _ hx hnx hall
      rw [List.filter_eq_nil_iff]
      intro y hy
      have hny := hnonmatch_tail x y hx (hall y hy) hnx
      simp [hny]
    cases hr : prevElig.reverse with
    | nil => simp
    | cons a r1 =>
      rw [hr] at hrev_pw
      have ha_mem : a ∈ prevElig := List.mem_reverse.mp (by rw [hr]; exact List.mem_cons_self ..)
      have ha_lt := hprev_lt a ha_mem
      have hpa := List.pairwise_cons.mp hrev_pw
      by_cases ham : isMatch a = true
      · have ham' : typedCode seq m a.val = typedCode seq m t.val ∧ (seq a.val).doc = (seq t.val).doc := by
          simpa only [isMatch, Bool.and_eq_true, decide_eq_true_eq] using ham
        have ha_lt_t : a.val < t.val := by
          rcases ha_lt with hd | ⟨_, hc | ⟨_, hp⟩⟩ <;> omega
        cases r1 with
        | nil =>
          by_cases ha2 : a.val + 2 ≤ t.val <;> simp [ham, ham', ha2]
        | cons b r2 =>
          have hb_mem : b ∈ prevElig :=
            List.mem_reverse.mp (by rw [hr]; exact List.mem_cons_of_mem _ (List.mem_cons_self ..))
          have hpb := List.pairwise_cons.mp hpa.2
          have hab := hpa.1 b (List.mem_cons_self ..)
          by_cases hbm : isMatch b = true
          · have hbm' : typedCode seq m b.val = typedCode seq m t.val ∧ (seq b.val).doc = (seq t.val).doc := by
              simpa only [isMatch, Bool.and_eq_true, decide_eq_true_eq] using hbm
            have hba : b.val < a.val := by
              rcases hab with hd | ⟨_, hc | ⟨_, hp⟩⟩ <;> omega
            have hb2 : b.val + 2 ≤ t.val := by omega
            cases r2 with
            | nil =>
              by_cases ha2 : a.val + 2 ≤ t.val <;> simp [ham, ham', hbm, hbm', ha2, hb2]
            | cons c r3 =>
              have hc_mem : c ∈ prevElig :=
                List.mem_reverse.mp (by rw [hr]; exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))
              have hpc := List.pairwise_cons.mp hpb.2
              have hbc := hpb.1 c (List.mem_cons_self ..)
              by_cases hcm : isMatch c = true
              · have hcm' : typedCode seq m c.val = typedCode seq m t.val ∧ (seq c.val).doc = (seq t.val).doc := by
                  simpa only [isMatch, Bool.and_eq_true, decide_eq_true_eq] using hcm
                have hcb : c.val < b.val := by
                  rcases hbc with hd | ⟨_, hc | ⟨_, hp⟩⟩ <;> omega
                have hc2 : c.val + 2 ≤ t.val := by omega
                by_cases ha2 : a.val + 2 ≤ t.val <;> simp [ham, ham', hbm, hbm', hcm, hcm', ha2, hb2, hc2]
              · have hcmf : isMatch c = false := Bool.eq_false_iff.mpr hcm
                have hc_cond : ¬ (typedCode seq m c.val = typedCode seq m t.val ∧
                    (seq c.val).doc = (seq t.val).doc ∧ c.val + 2 ≤ t.val) := by
                  rintro ⟨h1, h2, _⟩; exact hcm (by simp [isMatch, h1, h2])
                have hr3_nil : r3.filter (fun cand => isMatch cand && decide (cand.val + 2 ≤ t.val)) = [] :=
                  htail_none c r3 (by rw [hr]; exact hrev_pw) hc_mem hcmf hpc.1
                by_cases ha2 : a.val + 2 ≤ t.val <;>
                  simp [ham, ham', hbm, hbm', hcmf, hc_cond, ha2, hb2, hr3_nil]
          · have hbmf : isMatch b = false := Bool.eq_false_iff.mpr hbm
            have hb_cond : ¬ (typedCode seq m b.val = typedCode seq m t.val ∧
                (seq b.val).doc = (seq t.val).doc ∧ b.val + 2 ≤ t.val) := by
              rintro ⟨h1, h2, _⟩; exact hbm (by simp [isMatch, h1, h2])
            have hr2_nil : r2.filter (fun cand => isMatch cand && decide (cand.val + 2 ≤ t.val)) = [] :=
              htail_none b r2 (by rw [hr]; exact hrev_pw) hb_mem hbmf hpb.1
            cases r2 with
            | nil =>
              by_cases ha2 : a.val + 2 ≤ t.val <;> simp [ham, ham', hbmf, hb_cond, ha2]
            | cons c r3 =>
              have hcmf : isMatch c = false := hnonmatch_tail b c hb_mem (hpb.1 c (List.mem_cons_self ..)) hbmf
              have hc_cond : ¬ (typedCode seq m c.val = typedCode seq m t.val ∧
                  (seq c.val).doc = (seq t.val).doc ∧ c.val + 2 ≤ t.val) := by
                rintro ⟨h1, h2, _⟩
                have : isMatch c = true := by simp [isMatch, h1, h2]
                rw [hcmf] at this; cases this
              by_cases ha2 : a.val + 2 ≤ t.val <;>
                simp [ham, ham', hbmf, hb_cond, hc_cond, ha2, hr2_nil]
      · have hamf : isMatch a = false := Bool.eq_false_iff.mpr ham
        have ha_cond : ¬ (typedCode seq m a.val = typedCode seq m t.val ∧
            (seq a.val).doc = (seq t.val).doc ∧ a.val + 2 ≤ t.val) := by
          rintro ⟨h1, h2, _⟩; exact ham (by simp [isMatch, h1, h2])
        have hr1_nil : r1.filter (fun cand => isMatch cand && decide (cand.val + 2 ≤ t.val)) = [] :=
          htail_none a r1 (by rw [hr]; exact hrev_pw) ha_mem hamf hpa.1
        cases r1 with
        | nil => simp [hamf, ha_cond]
        | cons b r2 =>
          have hbmf : isMatch b = false := hnonmatch_tail a b ha_mem (hpa.1 b (List.mem_cons_self ..)) hamf
          have hb_cond : ¬ (typedCode seq m b.val = typedCode seq m t.val ∧
              (seq b.val).doc = (seq t.val).doc ∧ b.val + 2 ≤ t.val) := by
            rintro ⟨h1, h2, _⟩
            have : isMatch b = true := by simp [isMatch, h1, h2]
            rw [hbmf] at this; cases this
          cases r2 with
          | nil => simp [hamf, ha_cond, hb_cond, hr1_nil]
          | cons c r3 =>
            have hcmf : isMatch c = false :=
              hnonmatch_tail a c ha_mem (hpa.1 c (List.mem_cons_of_mem _ (List.mem_cons_self ..))) hamf
            have hc_cond : ¬ (typedCode seq m c.val = typedCode seq m t.val ∧
                (seq c.val).doc = (seq t.val).doc ∧ c.val + 2 ≤ t.val) := by
              rintro ⟨h1, h2, _⟩
              have : isMatch c = true := by simp [isMatch, h1, h2]
              rw [hcmf] at this; cases this
            simp [hamf, ha_cond, hb_cond, hc_cond, hr1_nil]
  · -- `typedCode seq m t.val = 0`: both `compactedOrderPlan` and `typedOrderEligible` return empty!
    have hlb_none : ∀ dOff, compactedLookback seq m ord t dOff = none := by
      intro dOff
      unfold compactedLookback
      dsimp only
      split_ifs
      · cases (compactedEligSrcs seq m ord)[eligSrcBefore seq m ord (ord.order.symm t) - dOff]? with
        | none => rfl
        | some cand => simp [hct]
      · rfl
    have hord_nil : typedOrderEligible seq t.val m = [] := by
      unfold typedOrderEligible
      split_ifs with ht
      · rw [List.filterMap_eq_nil_iff]
        intro j _
        dsimp only
        split_ifs with hcond
        · exfalso
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
          exact hct ((typedCode_eq_iff hV hm j t.val).mpr hcond.2).1
        · rfl
      · rfl
    unfold compactedOrderPlan
    rw [hlb_none 1, hlb_none 2, hlb_none 3, hord_nil]
    rfl

/-- **Full Compacted Sorted GPU Suffix Planner Equivalence Theorem (`P0-5`, closes R2 §6):**
For ANY length `N < 2^20`, ANY vocabulary-valid sequence `LexVocabValid V seq` (`V ≤ 16383`),
ANY valid stable `(doc, 62-bit packed key)` sorting permutations `ord1, ord2, ord3` (guaranteed
to exist by `exists_sortedDocKeyOrder`), and EVERY position `t : Fin N`, the compacted
sorted-predecessor GPU algorithm equals `typedSuffixSpec seq t.val` identically! -/
theorem compactedGpuSuffixPlan_eq_spec {V N : ℕ} {seq : ℕ → LexToken}
    (hV : LexVocabValid V seq) (hN : N < 2 ^ 20)
    (ord1 : SortedDocKeyOrder seq 1 N)
    (ord2 : SortedDocKeyOrder seq 2 N)
    (ord3 : SortedDocKeyOrder seq 3 N)
    (t : Fin N) :
    compactedGpuSuffixPlan seq ord1 ord2 ord3 t = typedSuffixSpec seq t.val := by
  unfold compactedGpuSuffixPlan
  rw [compactedOrderPlan_eq_top2 hV hN (Or.inr (Or.inr rfl)) ord3 t,
      compactedOrderPlan_eq_top2 hV hN (Or.inr (Or.inl rfl)) ord2 t,
      compactedOrderPlan_eq_top2 hV hN (Or.inl rfl) ord1 t]
  exact typedGpuSuffixPlan_eq_spec seq t.val

/-- **Cross-Document Contextual Agreement Guard (`P0-4`):**
Returns `true` ONLY when `m ≤ t`, `m + 1 ≤ s`, AND BOTH outside-suffix context positions
`t - m` and `s - 1 - m` are eligible lexical tokens in the SAME document as query `t`! -/
def typedContextValid (seq : ℕ → LexToken) (t : ℕ) (cand : SuffixCandidate) : Bool :=
  decide (cand.matchLen ≤ t) &&
  decide (cand.matchLen + 1 ≤ cand.slot) &&
  (seq (t - cand.matchLen)).isLex &&
  (seq (cand.slot - 1 - cand.matchLen)).isLex &&
  decide ((seq (t - cand.matchLen)).doc = (seq t).doc) &&
  decide ((seq (cand.slot - 1 - cand.matchLen)).doc = (seq t).doc)

/-- **Chord v6.6 Document-Safe Contextual Candidate Score (`P0-4`):**
Zeroes outside-suffix agreement `ρ_{ts}` whenever `typedContextValid` is `false`, preserving
valid unigram copying at document starts while closing the cross-document context leak! -/
noncomputable def v66ContextualScore {d : ℕ} (w_r : Fin d → ℝ) (B : Fin 3 → Fin 2 → ℝ)
    (seq : ℕ → LexToken) (H : ℕ → Fin d → ℝ) (t : ℕ) (c : Fin 2) (cand : SuffixCandidate) : ℝ :=
  let mIdx : Fin 3 := ⟨min (cand.matchLen - 1) 2, by omega⟩
  (∑ i : Fin d, w_r i * H t i) + B mIdx c +
    if typedContextValid seq t cand then
      (∑ i : Fin d, H (t - cand.matchLen) i * H (cand.slot - 1 - cand.matchLen) i) / (d : ℝ)
    else 0

/-- Frozen media lexical log-step (`P1-4`): non-lexical media positions contribute `0` log-decay. -/
noncomputable def frozenLexLogStep (isLex : ℕ → Bool) (k : ℕ → ℝ) (i : ℕ) : ℝ :=
  if isLex i then Real.log (max (k i) (1 / 1000000 : ℝ)) else 0

/-- Frozen media lexical erasure weight (`P1-4`). -/
noncomputable def frozenLexEraseWeight (isLex : ℕ → Bool) (k : ℕ → ℝ) (s t : ℕ) : ℝ :=
  Real.exp (max (-30 : ℝ) (min 0 (∑ i ∈ Finset.Ioc s t, frozenLexLogStep isLex k i)))

/-- **Reusable Identity (`P1-4`):**
`frozenLexEraseWeight l k s t = clippedEraseWeight (fun i => if l i then k i else 1) s t`,
immediately inheriting all v6.5 clipped-erasure bounds `(0 < · ≤ 1)` and reset bounds! -/
theorem frozenLexEraseWeight_eq_clipped (isLex : ℕ → Bool) (k : ℕ → ℝ) (s t : ℕ) :
    frozenLexEraseWeight isLex k s t =
      clippedEraseWeight (fun i => if isLex i then k i else 1) s t := by
  unfold frozenLexEraseWeight clippedEraseWeight
  congr 3
  refine Finset.sum_congr rfl (fun i _ => ?_)
  unfold frozenLexLogStep
  dsimp only
  cases h : isLex i
  · simp only [Bool.false_eq_true, ↓reduceIte]
    have hmax : max (1 : ℝ) (1 / 1000000 : ℝ) = 1 := max_eq_left (by norm_num)
    rw [hmax, Real.log_one]
  · simp

/-- **Exact Frozen-Clock Theorem for Actual Lexical Queries Following Media Spans (`P1-4`):**
When ALL positions strictly between source `s` and query `t` (`s < i < t`) are non-lexical
media (`isLex i = false`) and query `t` itself IS an eligible text query (`isLex t = true`),
the erasure weight equals `exp(max (-30) (min 0 (log (max (k t) 1e-6))))`, completely
independent of the media span length (even across 16,384+ image patches)! -/
theorem frozen_lex_clock_over_media_span (isLex : ℕ → Bool) (k : ℕ → ℝ) {s t : ℕ}
    (hst : s < t)
    (hmedia : ∀ i, s < i → i < t → isLex i = false)
    (hlex : isLex t = true) :
    frozenLexEraseWeight isLex k s t =
      Real.exp (max (-30 : ℝ) (min 0 (Real.log (max (k t) (1 / 1000000 : ℝ))))) := by
  unfold frozenLexEraseWeight
  congr 3
  have hmem : t ∈ Finset.Ioc s t := Finset.mem_Ioc.mpr ⟨hst, le_rfl⟩
  rw [Finset.sum_eq_single_of_mem t hmem]
  · simp [frozenLexLogStep, hlex]
  · intro i hi hne
    have hlt : i < t := lt_of_le_of_ne (Finset.mem_Ioc.mp hi).2 hne
    have hgt : s < i := (Finset.mem_Ioc.mp hi).1
    simp [frozenLexLogStep, hmedia i hgt hlt]

/-- **Actual `sigmoid 4.5` Unfrozen Media-Clock Erasure Witness (`P2-3`):**
Without freezing the lexical clock, init keep gate `k = sigmoid 4.5 < 0.99` collapses over
1,000 image tokens to `(sigmoid 4.5)^1000 < 5 / 100000` (`> 20,000×` attenuation)! -/
theorem media_clock_sigmoid45_erasure_witness :
    (sigmoid (45 / 10 : ℝ)) ^ 1000 < 5 / 100000 := by
  have hsig_pos : 0 < sigmoid (45 / 10 : ℝ) := sigmoid_pos _
  -- `1 - sigmoid 4.5 = 1 / (1 + exp 4.5) > 1 / 100` ↔ `exp 4.5 < 99`!
  -- Wait: `exp 4.5 ≈ 90.017 < 99`! Prove `exp (9/2) < 99` via `exp(-1/2) ≥ 1 - 1/2`? Too weak.
  -- Use `exp(x) ≤ 1 / (1 - x)` for `x < 1` at `x = 1/4`: `exp(1/4) ≤ 4/3`, so `exp(9/2) = exp(1/4)^18 ≤ (4/3)^18`?
  -- `(4/3)^18 = 177.2` too large; use `x = 1/8`: `(8/7)^36 = 123.3`; use `x = 1/16`: `(16/15)^72 = 104.7`;
  -- use `x = 1/20`: `(20/19)^90 = 101.5`; use `x = 1/30`: `(30/29)^135 = 97.4 < 99`!!
  have h30 : Real.exp (1 / 30 : ℝ) ≤ 30 / 29 := by
    have h1 : (29 / 30 : ℝ) ≤ Real.exp (-(1 / 30 : ℝ)) := by
      have := Real.add_one_le_exp (-(1 / 30 : ℝ)); linarith
    rw [Real.exp_neg] at h1
    have h2 := inv_anti₀ (by norm_num : (0 : ℝ) < 29 / 30) h1
    rw [inv_inv] at h2
    linarith
  have hexp45 : Real.exp (45 / 10 : ℝ) < 99 := by
    have hpow : Real.exp (45 / 10 : ℝ) = (Real.exp (1 / 30 : ℝ)) ^ 135 := by
      rw [← Real.exp_nat_mul]; congr 1; norm_num
    rw [hpow]
    have hle : (Real.exp (1 / 30 : ℝ)) ^ 135 ≤ (30 / 29 : ℝ) ^ 135 :=
      pow_le_pow_left₀ (le_of_lt (Real.exp_pos _)) h30 135
    have hnum : (30 / 29 : ℝ) ^ 135 < 99 := by norm_num
    linarith
  have hsig_lt : sigmoid (45 / 10 : ℝ) < 99 / 100 := by
    rw [sigmoid_eq_exp_div]
    have hden : 0 < 1 + Real.exp (45 / 10 : ℝ) := by linarith [Real.exp_pos (45 / 10 : ℝ)]
    rw [div_lt_div_iff₀ hden (by norm_num : (0 : ℝ) < 100)]
    linarith
  have h1000 : (sigmoid (45 / 10 : ℝ)) ^ 1000 ≤ (99 / 100 : ℝ) ^ 1000 :=
    pow_le_pow_left₀ (le_of_lt hsig_pos) (le_of_lt hsig_lt) 1000
  have hbound : (99 / 100 : ℝ) ^ 1000 ≤ Real.exp (-10) := by
    have hs : (99 / 100 : ℝ) ≤ Real.exp (-(1 / 100 : ℝ)) := by
      have := Real.add_one_le_exp (-(1 / 100 : ℝ)); linarith
    calc (99 / 100 : ℝ) ^ 1000
        ≤ (Real.exp (-(1 / 100 : ℝ))) ^ 1000 := pow_le_pow_left₀ (by norm_num) hs 1000
      _ = Real.exp (-10) := by rw [← Real.exp_nat_mul]; congr 1; norm_num
  have hexp10 : Real.exp (-10 : ℝ) < 5 / 100000 := by
    -- `exp 10 > 20000`: `(6/5)^50 = 9100` too small; `(11/10)^100 = 13780`; `(21/20)^200 = 17292`;
    -- `(51/50)^500 = 19956`; `(101/100)^1000 = 20959 > 20000`!
    -- Even faster: `exp 12 > 51000` is small exponent, or `(11/10)^20 = 6.7275 ≤ exp 2` -> `6.7275^5 = 13780` too small;
    -- use `exp 1 > 2.71` via `1 + 1 + 1/2 + 1/6 + 1/24 = 65/24 = 2.7083` (`(65/24)^10 = 21319 > 20000`!!)
    -- Or `(101/100)^100` -> `((101/100)^100)^10`! Let's check `(101/100)^100 > 27/10` (`2.7048 > 2.7` -> `(27/10)^10 = 20589.1 > 20000`!!):
    have h1 : (27 / 10 : ℝ) ≤ Real.exp 1 := by
      have hs : (101 / 100 : ℝ) ≤ Real.exp (1 / 100 : ℝ) := by
        have := Real.add_one_le_exp (1 / 100 : ℝ); linarith
      have hp : (101 / 100 : ℝ) ^ 100 ≤ Real.exp 1 := by
        calc (101 / 100 : ℝ) ^ 100 ≤ (Real.exp (1 / 100 : ℝ)) ^ 100 := pow_le_pow_left₀ (by norm_num) hs 100
          _ = Real.exp 1 := by rw [← Real.exp_nat_mul]; congr 1; norm_num
      have hnum : (27 / 10 : ℝ) ≤ (101 / 100 : ℝ) ^ 100 := by norm_num
      linarith
    have h10 : (20000 : ℝ) < Real.exp 10 := by
      have hp : (27 / 10 : ℝ) ^ 10 ≤ Real.exp 10 := by
        calc (27 / 10 : ℝ) ^ 10 ≤ (Real.exp 1) ^ 10 := pow_le_pow_left₀ (by norm_num) h1 10
          _ = Real.exp 10 := by rw [← Real.exp_nat_mul]; congr 1; norm_num
      have hnum : (20000 : ℝ) < (27 / 10 : ℝ) ^ 10 := by norm_num
      linarith
    rw [Real.exp_neg]
    have hinv := inv_strictAnti₀ (by norm_num : (0 : ℝ) < 20000) h10
    have h5 : (20000 : ℝ)⁻¹ = 5 / 100000 := by norm_num
    linarith
  exact lt_of_le_of_lt (le_trans h1000 hbound) hexp10

/-- Exact Chord v6.6 slot weights using `v66ContextualScore` and `frozenLexEraseWeight` (`P0-4`). -/
noncomputable def v66SlotWeights {d : ℕ} (w_r : Fin d → ℝ) (B : Fin 3 → Fin 2 → ℝ)
    (seq : ℕ → LexToken) (H : ℕ → Fin d → ℝ) (k : ℕ → ℝ) (t : ℕ)
    (plan : Option SuffixCandidate × Option SuffixCandidate) : ℝ × ℝ :=
  let isLex : ℕ → Bool := fun i => (seq i).isLex
  match plan with
  | (none, _) => (0, 0)
  | (some c₁, none) =>
    let a₁ := v66ContextualScore w_r B seq H t ⟨0, by decide⟩ c₁
    let π := maskedNullSoftmax (some a₁) none
    (π.2.1 * frozenLexEraseWeight isLex k c₁.slot t, 0)
  | (some c₁, some c₂) =>
    let a₁ := v66ContextualScore w_r B seq H t ⟨1, by decide⟩ c₁
    let a₂ := v66ContextualScore w_r B seq H t ⟨1, by decide⟩ c₂
    let π := maskedNullSoftmax (some a₁) (some a₂)
    (π.2.1 * frozenLexEraseWeight isLex k c₁.slot t, π.2.2 * frozenLexEraseWeight isLex k c₂.slot t)

/-- Exact Chord v6.6 mixer lexical pointer output (`P0-4`). -/
noncomputable def v66MixerPointer {d : ℕ} (w_r : Fin d → ℝ) (B : Fin 3 → Fin 2 → ℝ)
    (seq : ℕ → LexToken) (X : ℕ → Fin d → ℝ) (k : ℕ → ℝ) (t : ℕ) : Fin d → ℝ :=
  let plan := typedSuffixSpec seq t
  let (w₁, w₂) := v66SlotWeights w_r B seq X k t plan
  match plan with
  | (none, _) => fun _ => 0
  | (some c₁, none) => fun i => w₁ * X c₁.slot i
  | (some c₁, some c₂) => fun i => w₁ * X c₁.slot i + w₂ * X c₂.slot i

/-- Exact Chord v6.6 deep terminal lexical copy bonus (`P0-4`). -/
noncomputable def v66DeepBonus {V d : ℕ} (w_r : Fin d → ℝ) (B : Fin 3 → Fin 2 → ℝ) (γ : ℝ)
    (seq : ℕ → LexToken) (H : ℕ → Fin d → ℝ) (k : ℕ → ℝ) (t : ℕ) (v : Fin V) : ℝ :=
  let plan := typedSuffixSpec seq t
  let (w₁, w₂) := v66SlotWeights w_r B seq H k t plan
  match plan with
  | (none, _) => 0
  | (some c₁, none) =>
    γ * (if (seq c₁.slot).tok = v.val then w₁ else 0)
  | (some c₁, some c₂) =>
    γ * ((if (seq c₁.slot).tok = v.val then w₁ else 0) +
         (if (seq c₂.slot).tok = v.val then w₂ else 0))

/-- **Cross-Document Contextual Scoring Separation Witness (`P0-4`):**
On `[docA:9, docB:5, docB:7, docB:5]` (positions `0..3`), `typedSuffixSpec` at `t = 3` selects
`(some ⟨2, 1⟩, none)`. Changing ONLY document A's hidden state `H 0` alters `v65ContextualScore`
(by `1`), whereas `v66ContextualScore` is IDENTICAL (`0` cross-document leak)! -/
theorem v66_closes_cross_doc_context_leak :
    let seq : ℕ → LexToken := fun i =>
      match i with
      | 0 => ⟨9, true, 0⟩
      | 1 => ⟨5, true, 1⟩
      | 2 => ⟨7, true, 1⟩
      | _ => ⟨5, true, 1⟩
    let w_r : Fin 1 → ℝ := fun _ => 0
    let B : Fin 3 → Fin 2 → ℝ := fun _ _ => 0
    let H1 : ℕ → Fin 1 → ℝ := fun idx _ => if idx = 0 then 0 else 1
    let H2 : ℕ → Fin 1 → ℝ := fun _ _ => 1
    let cand : SuffixCandidate := ⟨2, 1⟩
    typedSuffixSpec seq 3 = (some cand, none) ∧
    v65ContextualScore w_r B H1 3 ⟨0, by decide⟩ cand ≠
      v65ContextualScore w_r B H2 3 ⟨0, by decide⟩ cand ∧
    v66ContextualScore w_r B seq H1 3 ⟨0, by decide⟩ cand =
      v66ContextualScore w_r B seq H2 3 ⟨0, by decide⟩ cand := by
  refine ⟨by decide, ?_, ?_⟩
  · unfold v65ContextualScore
    norm_num
  · unfold v66ContextualScore typedContextValid
    norm_num

/-- **Chord v6.6 Lexical Pointer Visibility Theorem (`P0-4`, `P0-1`):**
Under any `ValidSchedule mmMeta` aligned with `seq` (`(seq i).doc = (mmMeta i).doc`),
BOTH `v66MixerPointer` AND `v66DeepBonus` satisfy `LocalOp mmMeta mmMeta` — perturbing hidden
states outside `Permits (mmMeta t)` (including earlier documents or future tokens) cannot change
the contextual score, retention weight, mixer pointer vector, or terminal copy bonus at `t`! -/
theorem v66MixerPointer_local {N d : ℕ} {mmMeta : Fin N → EventMeta}
    (hsched : ValidSchedule mmMeta) (seq : ℕ → LexToken)
    (hdoc : ∀ i : Fin N, (seq i.val).doc = (mmMeta i).doc)
    (w_r w_k : Fin d → ℝ) (b_k : ℝ) (B : Fin 3 → Fin 2 → ℝ) :
    let extH : (Fin N → Fin d → ℝ) → ℕ → Fin d → ℝ :=
      fun X i => if h : i < N then X ⟨i, h⟩ else 0
    let keepOf : (Fin N → Fin d → ℝ) → ℕ → ℝ :=
      fun X i => sigmoid (vecDot w_k (extH X i) + b_k)
    LocalOp mmMeta mmMeta (fun (X : Fin N → Fin d → ℝ) (t : Fin N) =>
      v66MixerPointer w_r B seq (extH X) (keepOf X) t.val) := by
  dsimp only
  intro X₁ X₂ t hagree
  set ext1 : ℕ → Fin d → ℝ := fun i => if h : i < N then X₁ ⟨i, h⟩ else 0
  set ext2 : ℕ → Fin d → ℝ := fun i => if h : i < N then X₂ ⟨i, h⟩ else 0
  have hmem_plan : ∀ c : SuffixCandidate,
      (typedSuffixSpec seq t.val).1 = some c ∨ (typedSuffixSpec seq t.val).2 = some c →
      c ∈ typedSpecCandidates seq t.val := by
    have htop := typedSuffixSpec_isTop2 seq t.val
    rcases hp : typedSuffixSpec seq t.val with ⟨o1, o2⟩
    rw [hp] at htop
    intro c hc
    cases o1 with
    | none =>
      cases o2 with
      | none => rcases hc with h | h <;> cases h
      | some _ => exact False.elim htop
    | some a =>
      cases o2 with
      | none =>
        rcases hc with h | h
        · cases h; exact htop.1
        · cases h
      | some b =>
        rcases hc with h | h
        · cases h; exact htop.1
        · cases h; exact htop.2.1
  have hcand_info : ∀ c ∈ typedSpecCandidates seq t.val,
      c.slot < t.val ∧ (seq c.slot).doc = (seq t.val).doc := by
    intro c hc
    unfold typedSpecCandidates at hc
    split_ifs at hc with ht
    · rw [List.mem_filterMap] at hc
      rcases hc with ⟨j, hj, hsome⟩
      have hjlt := List.mem_range.mp hj
      dsimp only at hsome
      split_ifs at hsome with hcond
      · injection hsome with hceq
        subst hceq
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
        dsimp only
        exact ⟨by omega, hcond.1.2⟩
    · cases hc
  have hcand_permits : ∀ {i : ℕ} (hiN : i < N), i ≤ t.val → (seq i).doc = (seq t.val).doc →
      ext1 i = ext2 i := by
    intro i hiN hle hdeq
    simp only [ext1, ext2, hiN, ↓reduceDIte]
    have hdm : (mmMeta ⟨i, hiN⟩).doc = (mmMeta t).doc := by
      rw [← hdoc ⟨i, hiN⟩, ← hdoc t]; exact hdeq
    have hp : Permits (mmMeta t) (mmMeta ⟨i, hiN⟩) :=
      ⟨hdm, hsched.doc_event_mono ⟨i, hiN⟩ t (Fin.mk_le_mk.mpr hle) hdm, hsched.all_completed _⟩
    exact hagree ⟨i, hiN⟩ hp
  have hscore_eq : ∀ (c : SuffixCandidate) (cIdx : Fin 2),
      c ∈ typedSpecCandidates seq t.val →
      v66ContextualScore w_r B seq ext1 t.val cIdx c =
      v66ContextualScore w_r B seq ext2 t.val cIdx c := by
    intro c cIdx hc
    have hlt : c.slot < t.val := (hcand_info c hc).1
    unfold v66ContextualScore
    have ht_eq : ext1 t.val = ext2 t.val := hcand_permits t.isLt le_rfl rfl
    rw [ht_eq]
    split_ifs with hv
    · unfold typedContextValid at hv
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hv
      rcases hv with ⟨⟨⟨⟨⟨hm_t, hm_s⟩, _⟩, _⟩, hdoc_q⟩, hdoc_s⟩
      have hq_eq : ext1 (t.val - c.matchLen) = ext2 (t.val - c.matchLen) :=
        hcand_permits (by omega) (by omega) hdoc_q
      have hs_eq : ext1 (c.slot - 1 - c.matchLen) = ext2 (c.slot - 1 - c.matchLen) :=
        hcand_permits (by omega) (by omega) hdoc_s
      rw [hq_eq, hs_eq]
    · rfl
  have herase_eq : ∀ (c : SuffixCandidate), c ∈ typedSpecCandidates seq t.val →
      frozenLexEraseWeight (fun i => (seq i).isLex) (fun i => sigmoid (vecDot w_k (ext1 i) + b_k)) c.slot t.val =
      frozenLexEraseWeight (fun i => (seq i).isLex) (fun i => sigmoid (vecDot w_k (ext2 i) + b_k)) c.slot t.val := by
    intro c hc
    have hinfo := hcand_info c hc
    unfold frozenLexEraseWeight
    congr 3
    refine Finset.sum_congr rfl (fun i hi => ?_)
    have hsi : c.slot < i ∧ i ≤ t.val := Finset.mem_Ioc.mp hi
    have hiN : i < N := by omega
    have hcsN : c.slot < N := by omega
    have hdoc_s : (mmMeta ⟨c.slot, hcsN⟩).doc = (mmMeta t).doc := by
      rw [← hdoc ⟨c.slot, hcsN⟩, ← hdoc t]; exact hinfo.2
    have hdoc_i : (mmMeta ⟨i, hiN⟩).doc = (mmMeta t).doc := by
      have := hsched.doc_contiguous ⟨c.slot, hcsN⟩ ⟨i, hiN⟩ t
        (Fin.mk_le_mk.mpr (le_of_lt hsi.1)) (Fin.mk_le_mk.mpr hsi.2) hdoc_s
      exact this.trans hdoc_s
    have hi_eq : ext1 i = ext2 i := hcand_permits hiN hsi.2 (by rw [hdoc ⟨i, hiN⟩, hdoc t, hdoc_i])
    simp [frozenLexLogStep, hi_eq]
  change v66MixerPointer w_r B seq ext1 (fun i => sigmoid (vecDot w_k (ext1 i) + b_k)) t.val =
    v66MixerPointer w_r B seq ext2 (fun i => sigmoid (vecDot w_k (ext2 i) + b_k)) t.val
  unfold v66MixerPointer v66SlotWeights
  rcases hplan : typedSuffixSpec seq t.val with ⟨o1, o2⟩
  cases o1 with
  | none => rfl
  | some c1 =>
    have hc1 : c1 ∈ typedSpecCandidates seq t.val := hmem_plan c1 (Or.inl (congrArg Prod.fst hplan))
    have hs1 := hcand_info c1 hc1
    have hx1 : ext1 c1.slot = ext2 c1.slot :=
      hcand_permits (by omega) (le_of_lt hs1.1) hs1.2
    cases o2 with
    | none =>
      dsimp only
      rw [hscore_eq c1 ⟨0, by decide⟩ hc1, herase_eq c1 hc1, hx1]
    | some c2 =>
      have hc2 : c2 ∈ typedSpecCandidates seq t.val := hmem_plan c2 (Or.inr (congrArg Prod.snd hplan))
      have hs2 := hcand_info c2 hc2
      have hx2 : ext1 c2.slot = ext2 c2.slot :=
        hcand_permits (by omega) (le_of_lt hs2.1) hs2.2
      dsimp only
      rw [hscore_eq c1 ⟨1, by decide⟩ hc1, hscore_eq c2 ⟨1, by decide⟩ hc2,
        herase_eq c1 hc1, herase_eq c2 hc2, hx1, hx2]

/-- **Chord v6.6 Deep Lexical Copy Bonus Locality (`P0-4`, closes R2 §4.1):**
Under any `ValidSchedule mmMeta` aligned with `seq` (`(seq i).doc = (mmMeta i).doc`),
`v66DeepBonus` strictly satisfies `LocalOp mmMeta mmMeta` on hidden states `H`! -/
theorem v66DeepBonus_local {N V d : ℕ} {mmMeta : Fin N → EventMeta}
    (hsched : ValidSchedule mmMeta) (seq : ℕ → LexToken)
    (hdoc : ∀ i : Fin N, (seq i.val).doc = (mmMeta i).doc)
    (w_r w_k : Fin d → ℝ) (b_k : ℝ) (B : Fin 3 → Fin 2 → ℝ) (γ : ℝ) :
    let extH : (Fin N → Fin d → ℝ) → ℕ → Fin d → ℝ :=
      fun X i => if h : i < N then X ⟨i, h⟩ else 0
    let keepOf : (Fin N → Fin d → ℝ) → ℕ → ℝ :=
      fun X i => sigmoid (vecDot w_k (extH X i) + b_k)
    LocalOp mmMeta mmMeta (fun (X : Fin N → Fin d → ℝ) (t : Fin N) (v : Fin V) =>
      v66DeepBonus w_r B γ seq (extH X) (keepOf X) t.val v) := by
  dsimp only
  intro X₁ X₂ t hagree
  set ext1 : ℕ → Fin d → ℝ := fun i => if h : i < N then X₁ ⟨i, h⟩ else 0
  set ext2 : ℕ → Fin d → ℝ := fun i => if h : i < N then X₂ ⟨i, h⟩ else 0
  have hmem_plan : ∀ c : SuffixCandidate,
      (typedSuffixSpec seq t.val).1 = some c ∨ (typedSuffixSpec seq t.val).2 = some c →
      c ∈ typedSpecCandidates seq t.val := by
    have htop := typedSuffixSpec_isTop2 seq t.val
    rcases hp : typedSuffixSpec seq t.val with ⟨o1, o2⟩
    rw [hp] at htop
    intro c hc
    cases o1 with
    | none =>
      cases o2 with
      | none => rcases hc with h | h <;> cases h
      | some _ => exact False.elim htop
    | some a =>
      cases o2 with
      | none =>
        rcases hc with h | h
        · cases h; exact htop.1
        · cases h
      | some b =>
        rcases hc with h | h
        · cases h; exact htop.1
        · cases h; exact htop.2.1
  have hcand_info : ∀ c ∈ typedSpecCandidates seq t.val,
      c.slot < t.val ∧ (seq c.slot).doc = (seq t.val).doc := by
    intro c hc
    unfold typedSpecCandidates at hc
    split_ifs at hc with ht
    · rw [List.mem_filterMap] at hc
      rcases hc with ⟨j, hj, hsome⟩
      have hjlt := List.mem_range.mp hj
      dsimp only at hsome
      split_ifs at hsome with hcond
      · injection hsome with hceq
        subst hceq
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
        dsimp only
        exact ⟨by omega, hcond.1.2⟩
    · cases hc
  have hcand_permits : ∀ {i : ℕ} (hiN : i < N), i ≤ t.val → (seq i).doc = (seq t.val).doc →
      ext1 i = ext2 i := by
    intro i hiN hle hdeq
    simp only [ext1, ext2, hiN, ↓reduceDIte]
    have hdm : (mmMeta ⟨i, hiN⟩).doc = (mmMeta t).doc := by
      rw [← hdoc ⟨i, hiN⟩, ← hdoc t]; exact hdeq
    have hp : Permits (mmMeta t) (mmMeta ⟨i, hiN⟩) :=
      ⟨hdm, hsched.doc_event_mono ⟨i, hiN⟩ t (Fin.mk_le_mk.mpr hle) hdm, hsched.all_completed _⟩
    exact hagree ⟨i, hiN⟩ hp
  have hscore_eq : ∀ (c : SuffixCandidate) (cIdx : Fin 2),
      c ∈ typedSpecCandidates seq t.val →
      v66ContextualScore w_r B seq ext1 t.val cIdx c =
      v66ContextualScore w_r B seq ext2 t.val cIdx c := by
    intro c cIdx hc
    have hlt : c.slot < t.val := (hcand_info c hc).1
    unfold v66ContextualScore
    have ht_eq : ext1 t.val = ext2 t.val := hcand_permits t.isLt le_rfl rfl
    rw [ht_eq]
    split_ifs with hv
    · unfold typedContextValid at hv
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hv
      rcases hv with ⟨⟨⟨⟨⟨hm_t, hm_s⟩, _⟩, _⟩, hdoc_q⟩, hdoc_s⟩
      have hq_eq : ext1 (t.val - c.matchLen) = ext2 (t.val - c.matchLen) :=
        hcand_permits (by omega) (by omega) hdoc_q
      have hs_eq : ext1 (c.slot - 1 - c.matchLen) = ext2 (c.slot - 1 - c.matchLen) :=
        hcand_permits (by omega) (by omega) hdoc_s
      rw [hq_eq, hs_eq]
    · rfl
  have herase_eq : ∀ (c : SuffixCandidate), c ∈ typedSpecCandidates seq t.val →
      frozenLexEraseWeight (fun i => (seq i).isLex) (fun i => sigmoid (vecDot w_k (ext1 i) + b_k)) c.slot t.val =
      frozenLexEraseWeight (fun i => (seq i).isLex) (fun i => sigmoid (vecDot w_k (ext2 i) + b_k)) c.slot t.val := by
    intro c hc
    have hinfo := hcand_info c hc
    unfold frozenLexEraseWeight
    congr 3
    refine Finset.sum_congr rfl (fun i hi => ?_)
    have hsi : c.slot < i ∧ i ≤ t.val := Finset.mem_Ioc.mp hi
    have hiN : i < N := by omega
    have hcsN : c.slot < N := by omega
    have hdoc_s : (mmMeta ⟨c.slot, hcsN⟩).doc = (mmMeta t).doc := by
      rw [← hdoc ⟨c.slot, hcsN⟩, ← hdoc t]; exact hinfo.2
    have hdoc_i : (mmMeta ⟨i, hiN⟩).doc = (mmMeta t).doc := by
      have := hsched.doc_contiguous ⟨c.slot, hcsN⟩ ⟨i, hiN⟩ t
        (Fin.mk_le_mk.mpr (le_of_lt hsi.1)) (Fin.mk_le_mk.mpr hsi.2) hdoc_s
      exact this.trans hdoc_s
    have hi_eq : ext1 i = ext2 i := hcand_permits hiN hsi.2 (by rw [hdoc ⟨i, hiN⟩, hdoc t, hdoc_i])
    simp [frozenLexLogStep, hi_eq]
  funext v
  change v66DeepBonus w_r B γ seq ext1 (fun i => sigmoid (vecDot w_k (ext1 i) + b_k)) t.val v =
    v66DeepBonus w_r B γ seq ext2 (fun i => sigmoid (vecDot w_k (ext2 i) + b_k)) t.val v
  unfold v66DeepBonus v66SlotWeights
  rcases hplan : typedSuffixSpec seq t.val with ⟨o1, o2⟩
  cases o1 with
  | none => rfl
  | some c1 =>
    have hc1 : c1 ∈ typedSpecCandidates seq t.val := hmem_plan c1 (Or.inl (congrArg Prod.fst hplan))
    cases o2 with
    | none =>
      dsimp only
      rw [hscore_eq c1 ⟨0, by decide⟩ hc1, herase_eq c1 hc1]
    | some c2 =>
      have hc2 : c2 ∈ typedSpecCandidates seq t.val := hmem_plan c2 (Or.inr (congrArg Prod.snd hplan))
      dsimp only
      rw [hscore_eq c1 ⟨1, by decide⟩ hc1, hscore_eq c2 ⟨1, by decide⟩ hc2,
        herase_eq c1 hc1, herase_eq c2 hc2]

/-- **Schedule-Aligned Lexical Sequence Noninterference (`P0-4`, closes R2 §4.1):**
Even when the lexical token stream `seq` ITSELF is perturbed at earlier documents or future
positions (subject only to document alignment `(seq i).doc = (mmMeta i).doc`), `typedSuffixSpec`,
`v66MixerPointer`, and `v66DeepBonus` at `t` remain IDENTICAL whenever `(seq, H)` agree on
all `Permits (mmMeta t)` positions! -/
theorem typedSuffixSpec_aligned_local {N : ℕ} {mmMeta : Fin N → EventMeta}
    (hsched : ValidSchedule mmMeta) {seq₁ seq₂ : ℕ → LexToken}
    (hdoc1 : ∀ i : Fin N, (seq₁ i.val).doc = (mmMeta i).doc)
    (hdoc2 : ∀ i : Fin N, (seq₂ i.val).doc = (mmMeta i).doc)
    (t : Fin N)
    (hagree : ∀ i : Fin N, Permits (mmMeta t) (mmMeta i) → seq₁ i.val = seq₂ i.val) :
    typedSuffixSpec seq₁ t.val = typedSuffixSpec seq₂ t.val := by
  have hsame : ∀ {i : ℕ} (hiN : i < N), i ≤ t.val →
      ((seq₁ i).doc = (seq₁ t.val).doc ↔ (seq₂ i).doc = (seq₂ t.val).doc) ∧
      ((seq₁ i).doc = (seq₁ t.val).doc → seq₁ i = seq₂ i) := by
    intro i hiN hle
    have hd1 : (seq₁ i).doc = (mmMeta ⟨i, hiN⟩).doc := hdoc1 ⟨i, hiN⟩
    have hd2 : (seq₂ i).doc = (mmMeta ⟨i, hiN⟩).doc := hdoc2 ⟨i, hiN⟩
    have hdt1 : (seq₁ t.val).doc = (mmMeta t).doc := hdoc1 t
    have hdt2 : (seq₂ t.val).doc = (mmMeta t).doc := hdoc2 t
    refine ⟨by rw [hd1, hd2, hdt1, hdt2], fun hdeq => ?_⟩
    have hdm : (mmMeta ⟨i, hiN⟩).doc = (mmMeta t).doc := by rw [← hd1, ← hdt1]; exact hdeq
    exact hagree ⟨i, hiN⟩ ⟨hdm, hsched.doc_event_mono ⟨i, hiN⟩ t (Fin.mk_le_mk.mpr hle) hdm,
      hsched.all_completed _⟩
  suffices hcand : typedSpecCandidates seq₁ t.val = typedSpecCandidates seq₂ t.val by
    simp [typedSuffixSpec, hcand]
  unfold typedSpecCandidates
  have ht_eq : seq₁ t.val = seq₂ t.val := (hsame t.isLt le_rfl).2 rfl
  rw [ht_eq]
  split_ifs with ht
  · apply filterMap_congr_mem
    intro j hj
    have hjlt : j < t.val - 1 := List.mem_range.mp hj
    have hj1N : j + 1 < N := lt_of_le_of_lt (by omega) t.isLt
    have hord : ∀ m, typedOrderMatches seq₁ j t.val m = typedOrderMatches seq₂ j t.val m := by
      intro m
      unfold typedOrderMatches
      congr 1
      apply Bool.eq_iff_iff.mpr
      simp only [List.all_eq_true, Bool.and_eq_true, decide_eq_true_eq]
      constructor
      · intro h d hd
        have h1 := h d hd
        have hjd_N : j - d < N := by omega
        have htd_N : t.val - d < N := by omega
        have hjeq := (hsame hjd_N (by omega)).2 h1.1.1.2
        have hteq := (hsame htd_N (by omega)).2 h1.1.2
        rw [← hjeq, ← hteq, ← ht_eq]; exact h1
      · intro h d hd
        have h2 := h d hd
        have hjd_N : j - d < N := by omega
        have htd_N : t.val - d < N := by omega
        have hjeq := (hsame hjd_N (by omega)).2 ((hsame hjd_N (by omega)).1.mpr h2.1.1.2)
        have hteq := (hsame htd_N (by omega)).2 ((hsame htd_N (by omega)).1.mpr h2.1.2)
        rw [hjeq, hteq, ht_eq]; exact h2
    have hm : typedMatchLen seq₁ j t.val = typedMatchLen seq₂ j t.val := by
      unfold typedMatchLen; rw [hord 3, hord 2, hord 1]
    dsimp only
    by_cases hsd : (seq₁ (j + 1)).doc = (seq₁ t.val).doc
    · have hs_eq : seq₁ (j + 1) = seq₂ (j + 1) := (hsame hj1N (by omega)).2 hsd
      rw [hs_eq, hm]
    · have hsd1 : (seq₁ (j + 1)).doc ≠ (seq₂ t.val).doc := by rw [← ht_eq]; exact hsd
      have hsd2 : (seq₂ (j + 1)).doc ≠ (seq₂ t.val).doc :=
        fun h2 => hsd ((hsame hj1N (by omega)).1.mpr h2)
      simp [hsd1, hsd2]
  · rfl

/-- Joint `(lexical, H)` noninterference for `v66DeepBonus` (`P0-4`, `P0-1`, closes R2 §4.1):
perturbing BOTH lexical tokens AND hidden states outside `Permits (mmMeta t)` leaves
`v66DeepBonus` at `t` identical (assuming both streams respect `(seq i).doc = (mmMeta i).doc`). -/
theorem v66DeepBonus_joint_congr {N V d : ℕ} {mmMeta : Fin N → EventMeta}
    (hsched : ValidSchedule mmMeta)
    {seq₁ seq₂ : ℕ → LexToken}
    (hdoc1 : ∀ i : Fin N, (seq₁ i.val).doc = (mmMeta i).doc)
    (hdoc2 : ∀ i : Fin N, (seq₂ i.val).doc = (mmMeta i).doc)
    {X₁ X₂ : Fin N → Fin d → ℝ}
    (w_r w_k : Fin d → ℝ) (b_k : ℝ) (B : Fin 3 → Fin 2 → ℝ) (γ : ℝ) (t : Fin N)
    (hseq : ∀ i : Fin N, Permits (mmMeta t) (mmMeta i) → seq₁ i.val = seq₂ i.val)
    (hX : ∀ i : Fin N, Permits (mmMeta t) (mmMeta i) → X₁ i = X₂ i) :
    let extH : (Fin N → Fin d → ℝ) → ℕ → Fin d → ℝ :=
      fun X i => if h : i < N then X ⟨i, h⟩ else 0
    let keepOf : (Fin N → Fin d → ℝ) → ℕ → ℝ :=
      fun X i => sigmoid (vecDot w_k (extH X i) + b_k)
    ∀ v : Fin V,
      v66DeepBonus w_r B γ seq₁ (extH X₁) (keepOf X₁) t.val v =
      v66DeepBonus w_r B γ seq₂ (extH X₂) (keepOf X₂) t.val v := by
  dsimp only
  -- First align `X₁` to `X₂` on `seq₁` via `v66DeepBonus_local`, then align `seq₁` to `seq₂`!
  have hstep1 := congrFun (v66DeepBonus_local (V := V) hsched seq₁ hdoc1 w_r w_k b_k B γ X₁ X₂ t hX)
  dsimp only at hstep1
  intro v
  rw [hstep1 v]
  set ext2 : ℕ → Fin d → ℝ := fun i => if h : i < N then X₂ ⟨i, h⟩ else 0
  set keep2 : ℕ → ℝ := fun i => sigmoid (vecDot w_k (ext2 i) + b_k)
  have hplan_eq : typedSuffixSpec seq₁ t.val = typedSuffixSpec seq₂ t.val :=
    typedSuffixSpec_aligned_local hsched hdoc1 hdoc2 t hseq
  have hsame : ∀ {i : ℕ} (hiN : i < N), i ≤ t.val →
      ((seq₁ i).doc = (seq₁ t.val).doc ↔ (seq₂ i).doc = (seq₂ t.val).doc) ∧
      ((seq₁ i).doc = (seq₁ t.val).doc → seq₁ i = seq₂ i) := by
    intro i hiN hle
    have hd1 := hdoc1 ⟨i, hiN⟩; have hd2 := hdoc2 ⟨i, hiN⟩
    have hdt1 := hdoc1 t; have hdt2 := hdoc2 t
    refine ⟨by rw [hd1, hd2, hdt1, hdt2], fun hdeq => ?_⟩
    have hdm : (mmMeta ⟨i, hiN⟩).doc = (mmMeta t).doc := by rw [← hd1, ← hdt1]; exact hdeq
    exact hseq ⟨i, hiN⟩ ⟨hdm, hsched.doc_event_mono ⟨i, hiN⟩ t (Fin.mk_le_mk.mpr hle) hdm,
      hsched.all_completed _⟩
  have hmem_plan : ∀ c : SuffixCandidate,
      (typedSuffixSpec seq₁ t.val).1 = some c ∨ (typedSuffixSpec seq₁ t.val).2 = some c →
      c ∈ typedSpecCandidates seq₁ t.val := by
    have htop := typedSuffixSpec_isTop2 seq₁ t.val
    rcases hp : typedSuffixSpec seq₁ t.val with ⟨o1, o2⟩
    rw [hp] at htop
    intro c hc
    cases o1 with
    | none => cases o2 with | none => rcases hc with h | h <;> cases h | some _ => exact False.elim htop
    | some a => cases o2 with
      | none =>
        rcases hc with h | h
        · cases h; exact htop.1
        · cases h
      | some b =>
        rcases hc with h | h
        · cases h; exact htop.1
        · cases h; exact htop.2.1
  have hcand_info : ∀ c ∈ typedSpecCandidates seq₁ t.val,
      c.slot < t.val ∧ (seq₁ c.slot).doc = (seq₁ t.val).doc := by
    intro c hc
    unfold typedSpecCandidates at hc
    split_ifs at hc with ht
    · rw [List.mem_filterMap] at hc
      rcases hc with ⟨j, hj, hsome⟩
      have hjlt := List.mem_range.mp hj
      dsimp only at hsome
      split_ifs at hsome with hcond
      · injection hsome with hceq; subst hceq
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
        dsimp only
        exact ⟨by omega, hcond.1.2⟩
    · cases hc
  have hctx_eq : ∀ c ∈ typedSpecCandidates seq₁ t.val,
      typedContextValid seq₁ t.val c = typedContextValid seq₂ t.val c := by
    intro c hc
    have hlt := (hcand_info c hc).1
    unfold typedContextValid
    apply Bool.eq_iff_iff.mpr
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    constructor
    · rintro ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩
      have hq := (hsame (by omega : t.val - c.matchLen < N) (by omega)).2 h5
      have hs := (hsame (by omega : c.slot - 1 - c.matchLen < N) (by omega)).2 h6
      have ht := (hsame t.isLt le_rfl).2 rfl
      rw [← hq, ← hs, ← ht]; exact ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩
    · rintro ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩
      have h5' := (hsame (by omega : t.val - c.matchLen < N) (by omega)).1.mpr h5
      have h6' := (hsame (by omega : c.slot - 1 - c.matchLen < N) (by omega)).1.mpr h6
      have hq := (hsame (by omega : t.val - c.matchLen < N) (by omega)).2 h5'
      have hs := (hsame (by omega : c.slot - 1 - c.matchLen < N) (by omega)).2 h6'
      have ht := (hsame t.isLt le_rfl).2 rfl
      rw [hq, hs, ht]; exact ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩
  have herase_eq : ∀ c ∈ typedSpecCandidates seq₁ t.val,
      frozenLexEraseWeight (fun i => (seq₁ i).isLex) keep2 c.slot t.val =
      frozenLexEraseWeight (fun i => (seq₂ i).isLex) keep2 c.slot t.val := by
    intro c hc
    have hinfo := hcand_info c hc
    unfold frozenLexEraseWeight
    congr 3
    refine Finset.sum_congr rfl (fun i hi => ?_)
    have hsi := Finset.mem_Ioc.mp hi
    have hiN : i < N := by omega
    have hcsN : c.slot < N := by omega
    have hdoc_s : (mmMeta ⟨c.slot, hcsN⟩).doc = (mmMeta t).doc := by
      rw [← hdoc1 ⟨c.slot, hcsN⟩, ← hdoc1 t]; exact hinfo.2
    have hdoc_i : (mmMeta ⟨i, hiN⟩).doc = (mmMeta t).doc :=
      (hsched.doc_contiguous ⟨c.slot, hcsN⟩ ⟨i, hiN⟩ t
        (Fin.mk_le_mk.mpr (le_of_lt hsi.1)) (Fin.mk_le_mk.mpr hsi.2) hdoc_s).trans hdoc_s
    have hi_eq := (hsame hiN hsi.2).2 (by rw [hdoc1 ⟨i, hiN⟩, hdoc1 t, hdoc_i])
    simp [frozenLexLogStep, hi_eq]
  unfold v66DeepBonus v66SlotWeights
  rw [← hplan_eq]
  rcases hplan : typedSuffixSpec seq₁ t.val with ⟨o1, o2⟩
  cases o1 with
  | none => rfl
  | some c1 =>
    have hc1 := hmem_plan c1 (Or.inl (congrArg Prod.fst hplan))
    have hc1_lt : c1.slot < N := lt_trans (hcand_info c1 hc1).1 t.isLt
    have h1eq := (hsame hc1_lt (le_of_lt (hcand_info c1 hc1).1)).2 (hcand_info c1 hc1).2
    cases o2 with
    | none =>
      dsimp only
      unfold v66ContextualScore
      rw [hctx_eq c1 hc1, herase_eq c1 hc1, h1eq]
    | some c2 =>
      have hc2 := hmem_plan c2 (Or.inr (congrArg Prod.snd hplan))
      have hc2_lt : c2.slot < N := lt_trans (hcand_info c2 hc2).1 t.isLt
      have h2eq := (hsame hc2_lt (le_of_lt (hcand_info c2 hc2).1)).2 (hcand_info c2 hc2).2
      dsimp only
      unfold v66ContextualScore
      rw [hctx_eq c1 hc1, hctx_eq c2 hc2, herase_eq c1 hc1, herase_eq c2 hc2, h1eq, h2eq]

/-- **Multi-CTA Associative Segmented Log-Prefix Merge (`P1-5`):**
`segMerge (r1, s1) (r2, s2) = (r1 || r2, if r2 then s2 else s1 + s2)` is associative over `ℝ`,
proving 2-level tiled CTA scans across arbitrary sequence lengths (including partial last chunks)
match the exact sequential segmented prefix scan! -/
def segMerge (p q : Bool × ℝ) : Bool × ℝ :=
  (p.1 || q.1, if q.1 then q.2 else p.2 + q.2)

theorem segMerge_assoc (p q r : Bool × ℝ) :
    segMerge (segMerge p q) r = segMerge p (segMerge q r) := by
  rcases p with ⟨rp, sp⟩
  rcases q with ⟨rq, sq⟩
  rcases r with ⟨rr, sr⟩
  cases rp <;> cases rq <;> cases rr <;> simp [segMerge, add_assoc]

/-- Sequential segmented scan fold from an identity `(false, 0)`. -/
def segScanList (xs : List (Bool × ℝ)) : Bool × ℝ :=
  xs.foldl segMerge (false, 0)

theorem segScanList_append (xs ys : List (Bool × ℝ)) :
    segScanList (xs ++ ys) = segMerge (segScanList xs) (segScanList ys) := by
  have hgen : ∀ (init : Bool × ℝ) (zs : List (Bool × ℝ)),
      zs.foldl segMerge init = segMerge init (zs.foldl segMerge (false, 0)) := by
    intro init zs
    induction zs generalizing init with
    | nil => rcases init with ⟨r, s⟩; simp [segMerge]
    | cons z rest ih =>
      simp only [List.foldl_cons]
      rw [ih (segMerge init z), ih (segMerge (false, 0) z), segMerge_assoc]
      congr 1
      rcases z with ⟨rz, sz⟩
      cases rz <;> simp [segMerge]
  unfold segScanList
  rw [List.foldl_append, hgen]

/-- **Non-Associative Causal-Tree Prefix Scan Independence (`P0-6`):**
Models our V4 CUDA prefix scan using explicit exclusive carries from strictly earlier groups
(NEVER `ws - local_sum` floating-point cancellation!):
for ANY deterministic binary operator `op` (including non-associative IEEE FP32 addition!),
output `t` depends ONLY on inputs `0..t`! -/
def causalTreeScan {α : Type*} (op : α → α → α) (zero : α) (xs : ℕ → α) : ℕ → α
  | 0 => op zero (xs 0)
  | t + 1 => op (causalTreeScan op zero xs t) (xs (t + 1))

theorem causalTreeScan_prefix_indep {α : Type*} (op : α → α → α) (zero : α)
    {xs ys : ℕ → α} (t : ℕ) (hpre : ∀ i ≤ t, xs i = ys i) :
    causalTreeScan op zero xs t = causalTreeScan op zero ys t := by
  induction t with
  | zero => simp [causalTreeScan, hpre 0 le_rfl]
  | succ k ih =>
    simp only [causalTreeScan]
    rw [ih (fun i hi => hpre i (Nat.le_succ_of_le hi)), hpre (k + 1) le_rfl]

/-- Under exact real addition, `causalTreeScan (+) 0 xs t` equals `∑ i ∈ Finset.range (t + 1), xs i` (`P0-6`). -/
theorem causalTreeScan_eq_sum (xs : ℕ → ℝ) (t : ℕ) :
    causalTreeScan (· + ·) 0 xs t = ∑ i ∈ Finset.range (t + 1), xs i := by
  induction t with
  | zero => simp [causalTreeScan]
  | succ k ih =>
    simp only [causalTreeScan, ih, Finset.sum_range_succ]

/-- **Generic Non-Associative Segmented Merge Operator (`P0-6`, `P1-5`, closes R2 §4.5):**
Parameterized over ANY deterministic binary operation `addOp : α → α → α` (NOT assumed
associative — directly covering IEEE FP32 addition!). Whenever `q.1 = true` (document reset),
`p.2` is completely discarded BEFORE incorporating `q.2` — banning global `csum - doc_base`! -/
def segOp {α : Type*} (addOp : α → α → α) (p q : Bool × α) : Bool × α :=
  (p.1 || q.1, if q.1 then q.2 else addOp p.2 q.2)

/-- Left-to-right inclusive segmented scan over `len` elements starting at `base` (`P0-6`, `P1-5`). -/
def scanRangeSeg {α : Type*} (addOp : α → α → α) (zero : α)
    (xs : ℕ → Bool × α) (base : ℕ) : ℕ → Bool × α
  | 0 => (false, zero)
  | len + 1 => segOp addOp (scanRangeSeg addOp zero xs base len) (xs (base + len))

/-- Exclusive prior-tile carry for tile `g` in a 2-level tiled segmented parallel scan (`P0-6`, `P1-5`):
combines ONLY strictly earlier tile summaries `0 .. g - 1` left-to-right, NEVER `ws - local_sum`! -/
def tileCarrySeg {α : Type*} (addOp : α → α → α) (zero : α) (tileSize : ℕ)
    (xs : ℕ → Bool × α) : ℕ → Bool × α
  | 0 => (false, zero)
  | g + 1 =>
    segOp addOp (tileCarrySeg addOp zero tileSize xs g)
      (scanRangeSeg addOp zero xs (g * tileSize) tileSize)

/-- **Genuinely Segmented 2-Level Tiled Parallel Scan (`P0-6`, `P1-5`, closes R2 §4.5):**
Models our V4 CUDA multi-CTA / warp-tiled segmented log-prefix scan of tile size `B > 0`:
1. Computes exclusive prior-tile carry `tileCarrySeg` over strictly earlier tiles `0 .. (t / B) - 1`.
2. Computes local inclusive prefix `scanRangeSeg` over lanes `0 .. (t % B)` within tile `t / B`
   (ZERO dependence on lanes `> t % B`!).
3. Combines `segOp addOp (carry (t / B)) (localScan (t / B) (t % B + 1))`, resetting before
   new-document terms so prior documents NEVER corrupt FP32 accumulation in later documents! -/
def tiledSegScan {α : Type*} (addOp : α → α → α) (zero : α) (tileSize : ℕ)
    (xs : ℕ → Bool × α) (t : ℕ) : Bool × α :=
  segOp addOp
    (tileCarrySeg addOp zero tileSize xs (t / tileSize))
    (scanRangeSeg addOp zero xs ((t / tileSize) * tileSize) (t % tileSize + 1))

private theorem scanRangeSeg_congr {α : Type*} (addOp : α → α → α) (zero : α)
    {xs ys : ℕ → Bool × α} (base len : ℕ)
    (h : ∀ i, base ≤ i → i < base + len → xs i = ys i) :
    scanRangeSeg addOp zero xs base len = scanRangeSeg addOp zero ys base len := by
  induction len with
  | zero => rfl
  | succ n ih =>
    simp only [scanRangeSeg]
    rw [ih (fun i h1 h2 => h i h1 (by omega)), h (base + n) (by omega) (by omega)]

private theorem scanRangeSeg_post_reset {α : Type*} (addOp : α → α → α) (zero : α)
    {xs ys : ℕ → Bool × α} (base len t0 : ℕ)
    (hlo : base ≤ t0) (hhi : t0 < base + len) (hreset : (xs t0).1 = true)
    (hagree : ∀ i, t0 ≤ i → i < base + len → xs i = ys i) :
    (scanRangeSeg addOp zero xs base len).1 = true ∧
    scanRangeSeg addOp zero xs base len = scanRangeSeg addOp zero ys base len := by
  induction len with
  | zero => omega
  | succ n ih =>
    simp only [scanRangeSeg, segOp]
    by_cases hlast : base + n = t0
    · have heq : xs (base + n) = ys (base + n) := hagree (base + n) (by omega) (by omega)
      have hr : (xs (base + n)).1 = true := hlast ▸ hreset
      rw [← heq, hr]
      simp
    · have ht0_lt : t0 < base + n := by omega
      have hih := ih ht0_lt (fun i h1 h2 => hagree i h1 (by omega))
      have heq : xs (base + n) = ys (base + n) := hagree (base + n) (by omega) (by omega)
      rw [hih.2, heq]
      have h1 : (scanRangeSeg addOp zero ys base n).1 = true := hih.2 ▸ hih.1
      rw [h1]
      simp

private theorem tileCarrySeg_congr {α : Type*} (addOp : α → α → α) (zero : α) (B : ℕ)
    {xs ys : ℕ → Bool × α} (g : ℕ)
    (h : ∀ i, i < g * B → xs i = ys i) :
    tileCarrySeg addOp zero B xs g = tileCarrySeg addOp zero B ys g := by
  induction g with
  | zero => rfl
  | succ k ih =>
    simp only [tileCarrySeg]
    have hmul : (k + 1) * B = k * B + B := Nat.succ_mul k B
    rw [ih (fun i hi => h i (by omega)),
        scanRangeSeg_congr addOp zero (k * B) B (fun i _ h2 => h i (by omega))]

private theorem tileCarrySeg_post_reset {α : Type*} (addOp : α → α → α) (zero : α) (B : ℕ)
    {xs ys : ℕ → Bool × α} (g t0 : ℕ)
    (hhi : t0 < g * B) (hreset : (xs t0).1 = true)
    (hagree : ∀ i, t0 ≤ i → i < g * B → xs i = ys i) :
    (tileCarrySeg addOp zero B xs g).1 = true ∧
    tileCarrySeg addOp zero B xs g = tileCarrySeg addOp zero B ys g := by
  induction g with
  | zero => simp at hhi
  | succ k ih =>
    have hmul : (k + 1) * B = k * B + B := Nat.succ_mul k B
    simp only [tileCarrySeg, segOp]
    by_cases hlt : t0 < k * B
    · have hih := ih hlt (fun i h1 h2 => hagree i h1 (by omega))
      have htile := scanRangeSeg_congr addOp zero (k * B) B
        (fun i h1 h2 => hagree i (by omega) (by omega))
      rw [hih.2, htile]
      have h1 : (tileCarrySeg addOp zero B ys k).1 = true := hih.2 ▸ hih.1
      rw [h1]
      simp
    · have hge : k * B ≤ t0 := Nat.le_of_not_lt hlt
      have htile := scanRangeSeg_post_reset addOp zero (k * B) B t0 hge (by omega) hreset
        (fun i h1 h2 => hagree i h1 (by omega))
      rw [htile.2]
      have hr : (scanRangeSeg addOp zero ys (k * B) B).1 = true := htile.2 ▸ htile.1
      rw [hr]
      simp

/-- **Strict Non-Associative Prefix Independence of 2-Level Tiled Scan (`P0-6`, closes R2 §4.5):**
For ANY deterministic binary operation `addOp` (including non-associative IEEE FP32!), ANY
positive tile size `B > 0`, and ANY position `t`, `tiledSegScan` depends ONLY on `0 .. t`! -/
theorem tiledSegScan_prefix_indep {α : Type*} (addOp : α → α → α) (zero : α)
    (B : ℕ) {xs ys : ℕ → Bool × α} (t : ℕ)
    (hpre : ∀ i ≤ t, xs i = ys i) :
    tiledSegScan addOp zero B xs t = tiledSegScan addOp zero B ys t := by
  have hdiv : (t / B) * B + t % B = t := by rw [Nat.mul_comm]; exact Nat.div_add_mod t B
  unfold tiledSegScan
  rw [tileCarrySeg_congr addOp zero B (t / B) (fun i hi => hpre i (by omega)),
      scanRangeSeg_congr addOp zero ((t / B) * B) (t % B + 1) (fun i _ h2 => hpre i (by omega))]

/-- **Strict Non-Associative Post-Reset Document Independence of 2-Level Tiled Scan (`P0-6`,
closes R2 §4.5):** For ANY deterministic binary operation `addOp` (including IEEE FP32!), ANY
`B`, if a document resets at `t0` (`(xs t0).1 = true`), then for EVERY `t ≥ t0`,
`tiledSegScan` depends ONLY on `[t0, t]` — **0 ULPs** of cross-document FP32 leakage! -/
theorem tiledSegScan_post_reset_indep {α : Type*} (addOp : α → α → α) (zero : α)
    (B : ℕ) {xs ys : ℕ → Bool × α} {t0 t : ℕ}
    (hle : t0 ≤ t) (hreset : (xs t0).1 = true)
    (hseg : ∀ i, t0 ≤ i → i ≤ t → xs i = ys i) :
    tiledSegScan addOp zero B xs t = tiledSegScan addOp zero B ys t := by
  have hdiv : (t / B) * B + t % B = t := by rw [Nat.mul_comm]; exact Nat.div_add_mod t B
  unfold tiledSegScan
  by_cases hsame : (t / B) * B ≤ t0
  · -- Reset occurs within the SAME tile as `t`: local scan absorbs the reset and discards `carry`!
    have hloc := scanRangeSeg_post_reset addOp zero ((t / B) * B) (t % B + 1) t0 hsame
      (by omega) hreset (fun i h1 h2 => hseg i h1 (by omega))
    unfold segOp
    rw [hloc.2]
    have hr : (scanRangeSeg addOp zero ys ((t / B) * B) (t % B + 1)).1 = true := hloc.2 ▸ hloc.1
    rw [hr]
    simp
  · -- Reset occurred in a STRICTLY EARLIER tile: `carry` already discarded all prior documents!
    have hlt : t0 < (t / B) * B := Nat.lt_of_not_ge hsame
    have hcar := tileCarrySeg_post_reset addOp zero B (t / B) t0 hlt hreset
      (fun i h1 h2 => hseg i h1 (by omega))
    have hloc := scanRangeSeg_congr addOp zero ((t / B) * B) (t % B + 1)
      (fun i h1 h2 => hseg i (by omega) (by omega))
    rw [hcar.2, hloc]

/-- **Exact Real-Valued Multi-CTA Equivalence (`P1-5`):**
Under exact real addition `(· + ·)` with identity `0`, `tiledSegScan (· + ·) 0 B xs t` equals
the exact sequential segmented scan `segScanList ((List.range (t + 1)).map xs)` for EVERY tile
size `B > 0` and EVERY position `t` (including arbitrary partial last tiles)! -/
private theorem scanRangeSeg_real_eq (xs : ℕ → Bool × ℝ) (base len : ℕ) :
    scanRangeSeg (· + ·) 0 xs base len =
      segScanList ((List.range len).map (fun j => xs (base + j))) := by
  induction len with
  | zero => rfl
  | succ n ih =>
    simp only [scanRangeSeg, List.range_succ, List.map_append, List.map_singleton,
      segScanList_append, ← ih]
    unfold segScanList segOp segMerge
    simp

private theorem tileCarrySeg_real_eq (B : ℕ) (xs : ℕ → Bool × ℝ) (g : ℕ) :
    tileCarrySeg (· + ·) 0 B xs g = segScanList ((List.range (g * B)).map xs) := by
  induction g with
  | zero => simp [tileCarrySeg, segScanList]
  | succ k ih =>
    simp only [tileCarrySeg]
    rw [ih, scanRangeSeg_real_eq]
    have hmul : (k + 1) * B = k * B + B := Nat.succ_mul k B
    rw [hmul, List.range_add, List.map_append, segScanList_append]
    congr 1
    simp [List.map_map, Function.comp_def]

theorem tiledSegScan_real_eq_segScanList (B : ℕ) (xs : ℕ → Bool × ℝ) (t : ℕ) :
    tiledSegScan (· + ·) 0 B xs t = segScanList ((List.range (t + 1)).map xs) := by
  have hdiv : (t / B) * B + (t % B + 1) = t + 1 := by
    have := Nat.div_add_mod t B; rw [Nat.mul_comm] at this; omega
  calc tiledSegScan (· + ·) 0 B xs t
      = segMerge (tileCarrySeg (· + ·) 0 B xs (t / B))
                 (scanRangeSeg (· + ·) 0 xs ((t / B) * B) (t % B + 1)) := rfl
    _ = segMerge (segScanList ((List.range ((t / B) * B)).map xs))
                 (segScanList ((List.range (t % B + 1)).map (fun j => xs ((t / B) * B + j)))) := by
        rw [tileCarrySeg_real_eq, scanRangeSeg_real_eq]
    _ = segScanList ((List.range ((t / B) * B)).map xs ++
                     (List.range (t % B + 1)).map (fun j => xs ((t / B) * B + j))) :=
        (segScanList_append _ _).symm
    _ = segScanList ((List.range (t + 1)).map xs) := by
        conv_rhs => rw [← hdiv, List.range_add, List.map_append, List.map_map]
        rfl

/-- **Per-Position Retention Bridge (`P1-5`):**
For any two positions `s ≤ t` with no document reset strictly in `(s, t]`, subtracting the
2-level tiled segmented scan value at `s` from that at `t` recovers the exact interval sum
`∑ i ∈ Finset.Ioc s t, (xs i).2` (bridging directly to `frozenLexEraseWeight`)! -/
theorem tiledSegScan_real_sub_eq_sum (B : ℕ) (xs : ℕ → Bool × ℝ) {s t : ℕ}
    (hst : s ≤ t) (hnorst : ∀ i, s < i → i ≤ t → (xs i).1 = false) :
    (tiledSegScan (· + ·) 0 B xs t).2 - (tiledSegScan (· + ·) 0 B xs s).2 =
      ∑ i ∈ Finset.Ioc s t, (xs i).2 := by
  rw [tiledSegScan_real_eq_segScanList B, tiledSegScan_real_eq_segScanList B]
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hst
  induction d with
  | zero => simp
  | succ k ih =>
    have hidx : s + (k + 1) + 1 = (s + k + 1) + 1 := by omega
    have hrst : (xs (s + k + 1)).1 = false := hnorst (s + k + 1) (by omega) (by omega)
    have hstep : (segScanList ((List.range ((s + k + 1) + 1)).map xs)).2 =
        (segScanList ((List.range (s + k + 1)).map xs)).2 + (xs (s + k + 1)).2 := by
      rw [List.range_succ, List.map_append, List.map_singleton, segScanList_append]
      unfold segScanList segMerge
      simp [hrst]
    have hsum_step : ∑ i ∈ Finset.Ioc s (s + (k + 1)), (xs i).2 =
        (∑ i ∈ Finset.Ioc s (s + k), (xs i).2) + (xs (s + k + 1)).2 := by
      have heq : Finset.Ioc s (s + (k + 1)) = insert (s + k + 1) (Finset.Ioc s (s + k)) := by
        ext i; simp only [Finset.mem_Ioc, Finset.mem_insert]; omega
      have hnot : (s + k + 1) ∉ Finset.Ioc s (s + k) := by simp [Finset.mem_Ioc]
      rw [heq, Finset.sum_insert hnot, add_comm]
    rw [hidx, hstep, hsum_step, ← ih (by omega) (fun i h1 h2 => hnorst i h1 (by omega))]
    ring

/-- **One Doubling Stage of Hillis–Steele Segmented Scan (`P0-6`, `P1-5`, exact match to
`models_chord_v66.py:frozen_segmented_erase_weights`):**
Combines `s (t - stride)` and `s t` via `segOp addOp` whenever `stride ≤ t`, leaving `t < stride`
untouched — ZERO subtraction, ZERO future access, ZERO cross-doc leakage even for non-associative
IEEE FP32 addition! -/
def hillisSteeleStep {α : Type*} (addOp : α → α → α) (stride : ℕ)
    (s : ℕ → Bool × α) (t : ℕ) : Bool × α :=
  if t < stride then s t else segOp addOp (s (t - stride)) (s t)

/-- **`k`-Stage Hillis–Steele Segmented Doubling Scan (`stride = 1, 2, 4, ..., 2^(k-1)`):**
Exact bit-for-bit formal model of `frozen_segmented_erase_weights` in `models_chord_v66.py`! -/
def hillisSteeleSegScan {α : Type*} (addOp : α → α → α) :
    ℕ → (ℕ → Bool × α) → (ℕ → Bool × α)
  | 0, s => s
  | k + 1, s => hillisSteeleStep addOp (2 ^ k) (hillisSteeleSegScan addOp k s)

/-- Strict non-associative prefix independence of Hillis–Steele `segOp` doubling (`P0-6`). -/
theorem hillisSteeleSegScan_prefix_indep {α : Type*} (addOp : α → α → α) (k : ℕ)
    {xs ys : ℕ → Bool × α} (t : ℕ)
    (hpre : ∀ i ≤ t, xs i = ys i) :
    hillisSteeleSegScan addOp k xs t = hillisSteeleSegScan addOp k ys t := by
  induction k generalizing t with
  | zero => exact hpre t le_rfl
  | succ m ih =>
    unfold hillisSteeleSegScan hillisSteeleStep
    split_ifs with hlt
    · exact ih t hpre
    · have hsub : t - 2 ^ m ≤ t := Nat.sub_le t (2 ^ m)
      rw [ih (t - 2 ^ m) (fun i hi => hpre i (le_trans hi hsub)), ih t hpre]

private theorem hillisSteeleSegScan_reset_flag {α : Type*} (addOp : α → α → α) (k : ℕ)
    (xs : ℕ → Bool × α) (t : ℕ) :
    (hillisSteeleSegScan addOp k xs t).1 = true ↔
      ∃ j, j ≤ t ∧ t < j + 2 ^ k ∧ (xs j).1 = true := by
  induction k generalizing t with
  | zero =>
    simp only [hillisSteeleSegScan, pow_zero]
    constructor
    · intro h; exact ⟨t, le_rfl, by omega, h⟩
    · rintro ⟨j, h1, h2, hr⟩
      have hj : j = t := by omega
      rwa [← hj]
  | succ m ih =>
    unfold hillisSteeleSegScan hillisSteeleStep
    have hpow : 2 ^ (m + 1) = 2 ^ m + 2 ^ m := by ring
    split_ifs with hlt
    · rw [ih t]
      constructor
      · rintro ⟨j, h1, h2, hr⟩; exact ⟨j, h1, by omega, hr⟩
      · rintro ⟨j, h1, h2, hr⟩; exact ⟨j, h1, by omega, hr⟩
    · simp only [segOp, Bool.or_eq_true, ih (t - 2 ^ m), ih t]
      constructor
      · rintro (⟨j, h1, h2, hr⟩ | ⟨j, h1, h2, hr⟩)
        · exact ⟨j, by omega, by omega, hr⟩
        · exact ⟨j, h1, by omega, hr⟩
      · rintro ⟨j, h1, h2, hr⟩
        by_cases hj : j ≤ t - 2 ^ m
        · left; exact ⟨j, hj, by omega, hr⟩
        · right; exact ⟨j, h1, by omega, hr⟩

/-- **Strict Non-Associative Post-Reset Cross-Document Independence of Hillis–Steele Doubling (`P0-6`):**
For ANY deterministic (possibly non-associative FP32!) addition `addOp`, ANY number of doubling
stages `k`, and ANY document reset at `t0 ≤ t` (`(xs t0).1 = true`), `hillisSteeleSegScan` at `t`
depends ONLY on `[t0, t]` — **0 ULPs** of cross-document leakage! -/
theorem hillisSteeleSegScan_post_reset_indep {α : Type*} (addOp : α → α → α) (k : ℕ)
    {xs ys : ℕ → Bool × α} {t0 t : ℕ}
    (hle : t0 ≤ t) (hreset : (xs t0).1 = true)
    (hseg : ∀ i, t0 ≤ i → i ≤ t → xs i = ys i) :
    hillisSteeleSegScan addOp k xs t = hillisSteeleSegScan addOp k ys t := by
  induction k generalizing t with
  | zero => exact hseg t hle le_rfl
  | succ m ih =>
    unfold hillisSteeleSegScan hillisSteeleStep
    split_ifs with hlt
    · exact ih hle hseg
    · by_cases hshort : t < t0 + 2 ^ m
      · -- Reset `t0` already absorbed into stage-`m` window at `t`, so `segOp` discards `t - 2^m`!
        have hrt : (hillisSteeleSegScan addOp m xs t).1 = true :=
          (hillisSteeleSegScan_reset_flag addOp m xs t).mpr ⟨t0, hle, hshort, hreset⟩
        have heq_t : hillisSteeleSegScan addOp m xs t = hillisSteeleSegScan addOp m ys t :=
          ih hle hseg
        unfold segOp
        rw [heq_t]
        have hr_y : (hillisSteeleSegScan addOp m ys t).1 = true := heq_t ▸ hrt
        rw [hr_y]
        simp
      · -- Both `t - 2^m` and `t` lie in `[t0, t]`, so IH applies directly to both inputs!
        have hle_prev : t0 ≤ t - 2 ^ m := by omega
        have hsub : t - 2 ^ m ≤ t := Nat.sub_le t (2 ^ m)
        rw [ih hle_prev (fun i h1 h2 => hseg i h1 (le_trans h2 hsub)), ih hle hseg]

private theorem hillisSteeleSegScan_real_eq_range (k : ℕ) (xs : ℕ → Bool × ℝ) (t : ℕ) :
    hillisSteeleSegScan (· + ·) k xs t =
      scanRangeSeg (· + ·) 0 xs (t + 1 - min (t + 1) (2 ^ k)) (min (t + 1) (2 ^ k)) := by
  induction k generalizing t with
  | zero =>
    have hmin : min (t + 1) (2 ^ 0) = 1 := by simp
    have hbase : t + 1 - 1 = t := by omega
    simp only [hillisSteeleSegScan, hmin, hbase, scanRangeSeg, segOp]
    cases h : xs t with
    | mk r v => cases r <;> simp
  | succ m ih =>
    unfold hillisSteeleSegScan hillisSteeleStep
    have hpow : 2 ^ (m + 1) = 2 ^ m + 2 ^ m := by ring
    split_ifs with hlt
    · have hm1 : min (t + 1) (2 ^ m) = t + 1 := Nat.min_eq_left (by omega)
      have hm2 : min (t + 1) (2 ^ (m + 1)) = t + 1 := Nat.min_eq_left (by omega)
      rw [ih t, hm1, hm2]
    · have hge : 2 ^ m ≤ t := Nat.le_of_not_lt hlt
      rw [ih (t - 2 ^ m), ih t]
      have hmin_r : min (t + 1) (2 ^ m) = 2 ^ m := Nat.min_eq_right (by omega)
      rw [hmin_r]
      set L := min (t - 2 ^ m + 1) (2 ^ m)
      have hmin_tot : min (t + 1) (2 ^ (m + 1)) = L + 2 ^ m := by
        dsimp only [L]; omega
      have hbase_eq : t - 2 ^ m + 1 - L = t + 1 - (L + 2 ^ m) := by omega
      have hmid_eq : (t + 1 - (L + 2 ^ m)) + L = t + 1 - 2 ^ m := by omega
      rw [hmin_tot, hbase_eq]
      change segMerge
        (scanRangeSeg (· + ·) 0 xs (t + 1 - (L + 2 ^ m)) L)
        (scanRangeSeg (· + ·) 0 xs (t + 1 - 2 ^ m) (2 ^ m)) =
        scanRangeSeg (· + ·) 0 xs (t + 1 - (L + 2 ^ m)) (L + 2 ^ m)
      rw [scanRangeSeg_real_eq, scanRangeSeg_real_eq, scanRangeSeg_real_eq, ← segScanList_append]
      congr 1
      rw [List.range_add, List.map_append, List.map_map]
      congr 1
      refine List.map_congr_left (fun j _ => ?_)
      simp only [Function.comp_apply]
      congr 1
      omega

/-- **Exact Real-Valued Hillis–Steele Equivalence (`P1-5`):**
Once `t < 2 ^ k`, `hillisSteeleSegScan (· + ·) k xs t` equals the exact sequential segmented
scan `segScanList ((List.range (t + 1)).map xs)` — and therefore matches `tiledSegScan` identically
over exact reals! -/
theorem hillisSteeleSegScan_real_eq_segScanList (k : ℕ) (xs : ℕ → Bool × ℝ) {t : ℕ}
    (ht : t < 2 ^ k) :
    hillisSteeleSegScan (· + ·) k xs t = segScanList ((List.range (t + 1)).map xs) := by
  rw [hillisSteeleSegScan_real_eq_range]
  have hmin : min (t + 1) (2 ^ k) = t + 1 := Nat.min_eq_left (by omega)
  have hbase : t + 1 - (t + 1) = 0 := Nat.sub_self _
  rw [hmin, hbase, scanRangeSeg_real_eq]
  simp

theorem hillisSteeleSegScan_real_sub_eq_sum (k : ℕ) (xs : ℕ → Bool × ℝ) {s t : ℕ}
    (hst : s ≤ t) (ht : t < 2 ^ k) (hnorst : ∀ i, s < i → i ≤ t → (xs i).1 = false) :
    (hillisSteeleSegScan (· + ·) k xs t).2 - (hillisSteeleSegScan (· + ·) k xs s).2 =
      ∑ i ∈ Finset.Ioc s t, (xs i).2 := by
  rw [hillisSteeleSegScan_real_eq_segScanList k xs ht,
      hillisSteeleSegScan_real_eq_segScanList k xs (lt_of_le_of_lt hst ht),
      ← tiledSegScan_real_eq_segScanList 1 xs t,
      ← tiledSegScan_real_eq_segScanList 1 xs s]
  exact tiledSegScan_real_sub_eq_sum 1 xs hst hnorst

end TypedLexicalPointerV66

/-!
## Section 5: Continuous Multimodal `PreparedInput`, Exact Q30 Packing, Persistent Packing,
             Split-Stack, Immutable Replay Condition, & End-to-End Causal + Reversible Execution
-/
section MultimodalReversibleV66

/-- **Stabilized RMSNorm Coordinate Bound (including zero vectors and coordinate gains, `P1-10`):**
Uses `ModularLatticeRails.rmsNorm ε` (`ε > 0`), proving for EVERY `x : Fin d → ℝ` (including `x = 0`)
and coordinatewise gain `gain i` bounded by `|gain i| ≤ gMax`:
`(s * gain i * rmsNorm ε x i)² ≤ (s * gMax)² * d`. -/
theorem scaled_rmsNorm_sq_le {d : ℕ} (hd : 0 < d) {ε : ℝ} (hε : 0 < ε)
    (s gMax : ℝ) (gain x : Fin d → ℝ)
    (hgain : ∀ j, |gain j| ≤ gMax) (i : Fin d) :
    (s * gain i * rmsNorm ε x i) ^ 2 ≤ (s * gMax) ^ 2 * (d : ℝ) := by
  unfold rmsNorm
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  set denomSq := (∑ j : Fin d, (x j) ^ 2) / (d : ℝ) + ε
  have hden_pos : 0 < denomSq := by
    have hsum : 0 ≤ ∑ j : Fin d, (x j) ^ 2 := Finset.sum_nonneg (fun _ _ => sq_nonneg _)
    have hdiv : 0 ≤ (∑ j : Fin d, (x j) ^ 2) / (d : ℝ) := div_nonneg hsum (le_of_lt hd_pos)
    linarith
  have hterm : (x i) ^ 2 ≤ ∑ j : Fin d, (x j) ^ 2 :=
    Finset.single_le_sum (f := fun j => (x j) ^ 2) (fun j _ => sq_nonneg (x j)) (Finset.mem_univ i)
  have hrms_sq : (x i / Real.sqrt denomSq) ^ 2 ≤ (d : ℝ) := by
    rw [div_pow, Real.sq_sqrt (le_of_lt hden_pos), div_le_iff₀ hden_pos]
    have h2 : (d : ℝ) * denomSq = ∑ j : Fin d, (x j) ^ 2 + (d : ℝ) * ε := by
      dsimp only [denomSq]
      field_simp [ne_of_gt hd_pos]
    nlinarith
  have hg_sq : (gain i) ^ 2 ≤ gMax ^ 2 := by
    have h1 := hgain i
    have h2 := pow_le_pow_left₀ (abs_nonneg (gain i)) h1 2
    rwa [sq_abs] at h2
  have hsg : (s * gain i) ^ 2 ≤ (s * gMax) ^ 2 := by
    rw [mul_pow, mul_pow]
    exact mul_le_mul_of_nonneg_left hg_sq (sq_nonneg s)
  calc (s * gain i * (x i / Real.sqrt denomSq)) ^ 2
      = (s * gain i) ^ 2 * (x i / Real.sqrt denomSq) ^ 2 := by ring
    _ ≤ (s * gMax) ^ 2 * (d : ℝ) :=
        mul_le_mul hsg hrms_sq (sq_nonneg _) (sq_nonneg _)

/-- At `d = 256` and `s = 0.02`, stabilized RMSNorm bounds every coordinate by `|coord| ≤ 0.32`,
leaving **exactly `400×`** safety margin inside the packed Q30 range `[-128, 128)` (`P2-5`). -/
theorem rmsnorm_init_headroom_d256_exact :
    (2 / 100 : ℝ) ^ 2 * (256 : ℝ) = (32 / 100 : ℝ) ^ 2 ∧
    (128 : ℝ) / (32 / 100 : ℝ) = 400 := by
  norm_num

/-- Predicate indicating whether a `PackedRailState` is currently in 9-byte packed form. -/
def isPackedRail {d : ℕ} : PackedRailState d → Prop
  | .packed _ _ _ _ => True
  | .wide _ _ => False

/-- Helper lemma connecting the arithmetic right shift of `(x - (x &&& 63))` to `x.toInt / 64`
(`P1-10`). -/
private theorem sub_low6_sshiftRight6_toInt (x : BitVec 64) :
    ((x - (x &&& (63 : BitVec 64))).sshiftRight 6).toInt = x.toInt / 64 := by
  have hr_nat : (x &&& (63 : BitVec 64)).toNat = x.toNat % 64 := by
    rw [BitVec.toNat_and, show (63 : BitVec 64).toNat = 2 ^ 6 - 1 by decide,
      Nat.and_two_pow_sub_one_eq_mod]
  set y : BitVec 64 := x - (x &&& (63 : BitVec 64))
  have hy_nat : y.toNat = x.toNat - x.toNat % 64 := by
    rw [BitVec.toNat_sub, hr_nat]
    have hxlt : x.toNat < 2 ^ 64 := x.isLt
    have hmod : x.toNat % 64 ≤ x.toNat := Nat.mod_le _ _
    omega
  have hy_toInt : y.toInt = x.toInt - (x.toNat % 64 : ℤ) := by
    rw [BitVec.toInt_eq_toNat_cond, BitVec.toInt_eq_toNat_cond]
    have hxlt : x.toNat < 2 ^ 64 := x.isLt
    have hmod_lt : x.toNat % 64 < 64 := Nat.mod_lt _ (by decide)
    have hsame : (2 * y.toNat < 2 ^ 64) ↔ (2 * x.toNat < 2 ^ 64) := by omega
    by_cases h : 2 * x.toNat < 2 ^ 64
    · have hyh : 2 * y.toNat < 2 ^ 64 := hsame.mpr h
      simp only [h, hyh, ↓reduceIte]
      omega
    · have hyh : ¬ (2 * y.toNat < 2 ^ 64) := fun hc => h (hsame.mp hc)
      simp only [h, hyh, ↓reduceIte]
      omega
  rw [BitVec.toInt_sshiftRight, hy_toInt, Int.shiftRight_eq_div_pow]
  have hdiv : (x.toInt - (x.toNat % 64 : ℤ)) / (2 ^ 6 : ℕ) = x.toInt / 64 := by
    have h64 : ((2 ^ 6 : ℕ) : ℤ) = 64 := by norm_num
    rw [h64]
    have hmod_eq : x.toInt % 64 = (x.toNat % 64 : ℤ) := by
      rw [BitVec.toInt_eq_toNat_cond]
      split_ifs <;> omega
    omega
  exact hdiv

/-- **Exact Initial Packing Eligibility Theorem (`P1-10`):**
Cloning ANY continuous FP32 Q30 vector `x` to `(u₀, v₀) = (x, x)` packs into 9-byte
`PackedRailState.packed` (`-128 ≤ real < 128`) **if and only if** every quantized coordinate
satisfies `-2^37 ≤ (x i).toInt ∧ (x i).toInt < 2^37`! -/
theorem checkedPackInitial_packed_iff {d : ℕ} (x : Fin d → BitVec 64) :
    isPackedRail (checkedPackInitial x x) ↔
      ∀ i : Fin d, -(2 ^ 37 : ℤ) ≤ (x i).toInt ∧ (x i).toInt < (2 ^ 37 : ℤ) := by
  unfold checkedPackInitial
  split_ifs with hok
  · simp only [isPackedRail, true_iff]
    intro i
    have h := hok i
    rw [sub_low6_sshiftRight6_toInt] at h
    omega
  · simp only [isPackedRail, false_iff]
    intro hall
    apply hok
    intro i
    have hi := hall i
    refine ⟨rfl, ?_, ?_, ?_, ?_⟩ <;> (rw [sub_low6_sshiftRight6_toInt]; omega)

/-- **Forced Lossless Widening Theorem (`P1-11`):**
If ANY coordinate of `dq` violates 64-unit alignment (`dq i &&& 63 ≠ 0`, e.g., an unquantized
FP32 gate outside the FP16 boundary), `checkedUpdateRail` automatically widens a packed state to
`.wide` with zero bit flips! -/
theorem checkedUpdateRail_widens_of_unaligned {d : ℕ}
    (U V : Fin d → BitVec 32) (r : Fin d → BitVec 8) (hr : ∀ i, (r i).toNat < 64)
    (updateU : Bool) (dq : Fin d → BitVec 64)
    (hbad : ∃ i : Fin d, dq i &&& (63 : BitVec 64) ≠ 0) :
    ¬ isPackedRail (checkedUpdateRail (.packed U V r hr) updateU dq) := by
  unfold checkedUpdateRail
  dsimp only
  have hnot : ¬ (∀ i : Fin d,
      dq i &&& (63 : BitVec 64) = 0 ∧
      -(2 ^ 31 : ℤ) ≤ (((if updateU then U else V) i).signExtend 64 + (dq i).sshiftRight 6).toInt ∧
      (((if updateU then U else V) i).signExtend 64 + (dq i).sshiftRight 6).toInt < (2 ^ 31 : ℤ)) := by
    intro hall
    rcases hbad with ⟨i, hi⟩
    exact hi (hall i).1
  simp only [hnot, ↓reduceIte]
  cases updateU <;> simp [isPackedRail]

/-- **Exact Round-to-Nearest-Even Integer Quantizer (`P0-9`, `P1-10`, closes R2 §7.1):**
Maps any real number `x : ℝ` to the nearest integer, breaking exact half-integer ties
(`x - ⌊x⌋ = 1/2`) to the even integer (matching IEEE 754 `torch.round` / CUDA `llrintf`). -/
noncomputable def roundNearestEven (x : ℝ) : ℤ :=
  let n : ℤ := Int.floor x
  let frac : ℝ := x - (n : ℝ)
  if frac < 1 / 2 then n
  else if 1 / 2 < frac then n + 1
  else if n % 2 = 0 then n else n + 1

/-- Round-to-nearest-even incurs rounding error at most `1 / 2`. -/
theorem abs_roundNearestEven_sub_le (x : ℝ) :
    |(roundNearestEven x : ℝ) - x| ≤ 1 / 2 := by
  unfold roundNearestEven
  dsimp only
  have hlo : (Int.floor x : ℝ) ≤ x := Int.floor_le x
  have hhi : x < (Int.floor x : ℝ) + 1 := Int.lt_floor_add_one x
  split_ifs with h1 h2 h3
  · rw [abs_le]; constructor <;> linarith
  · push_cast; rw [abs_le]; constructor <;> linarith
  · rw [abs_le]; constructor <;> linarith
  · push_cast; rw [abs_le]; constructor <;> linarith

/-- **Concrete Checked Q30 Quantizer (`P0-9`, closes R2 §7.1):**
Quantizes `x : ℝ` via round-to-nearest-even of `x * 2^30` into signed `BitVec 64`,
ruling out vacuous quantizers such as `fun _ => 0`! -/
noncomputable def checkedRoundQ30 (x : ℝ) : BitVec 64 :=
  BitVec.ofInt 64 (roundNearestEven (x * (2 : ℝ) ^ (30 : ℕ)))

/-- Under the implementation's `2^62` scaled-magnitude guard (`|x * 2^30| < 2^62`,
`models_chord_v66.py`), `checkedRoundQ30 x` does not wrap in signed `BitVec 64` and achieves
exact `1 / 2` Q30-unit (`2^-31` real) accuracy! -/
theorem checkedRoundQ30_exact {x : ℝ}
    (hguard : |x * (2 : ℝ) ^ (30 : ℕ)| < (2 : ℝ) ^ (62 : ℕ)) :
    (checkedRoundQ30 x).toInt = roundNearestEven (x * (2 : ℝ) ^ (30 : ℕ)) ∧
    |((checkedRoundQ30 x).toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ) - x| ≤ 1 / (2 * (2 : ℝ) ^ (30 : ℕ)) := by
  set n : ℤ := roundNearestEven (x * (2 : ℝ) ^ (30 : ℕ))
  have herr : |(n : ℝ) - x * (2 : ℝ) ^ (30 : ℕ)| ≤ 1 / 2 := abs_roundNearestEven_sub_le _
  have habs_x := abs_lt.mp hguard
  have herr_b := abs_le.mp herr
  have hlo_r : (-(2 : ℝ) ^ (63 : ℕ)) ≤ (n : ℝ) := by
    have : (2 : ℝ) ^ (62 : ℕ) < (2 : ℝ) ^ (63 : ℕ) - 1 := by norm_num
    linarith
  have hhi_r : (n : ℝ) < (2 : ℝ) ^ (63 : ℕ) := by
    have : (2 : ℝ) ^ (62 : ℕ) + 1 < (2 : ℝ) ^ (63 : ℕ) := by norm_num
    linarith
  have hlo_z : -(2 ^ 63 : ℤ) ≤ n := by exact_mod_cast hlo_r
  have hhi_z : n < (2 ^ 63 : ℤ) := by exact_mod_cast hhi_r
  have htoInt : (checkedRoundQ30 x).toInt = n := by
    unfold checkedRoundQ30
    rw [BitVec.toInt_ofInt]
    exact Int.bmod_eq_of_le (by omega) (by omega)
  refine ⟨htoInt, ?_⟩
  rw [htoInt]
  have hpow : (0 : ℝ) < (2 : ℝ) ^ (30 : ℕ) := by positivity
  have hfac : (n : ℝ) / (2 : ℝ) ^ (30 : ℕ) - x =
      ((n : ℝ) - x * (2 : ℝ) ^ (30 : ℕ)) / (2 : ℝ) ^ (30 : ℕ) := by
    field_simp [ne_of_gt hpow]
  rw [hfac, abs_div, abs_of_pos hpow]
  calc |(n : ℝ) - x * (2 : ℝ) ^ (30 : ℕ)| / (2 : ℝ) ^ (30 : ℕ)
      ≤ (1 / 2 : ℝ) / (2 : ℝ) ^ (30 : ℕ) := div_le_div_of_nonneg_right herr (le_of_lt hpow)
    _ = 1 / (2 * (2 : ℝ) ^ (30 : ℕ)) := by ring

/-- **Continuous-to-Quantized Initial Packing Bridge (`P1-10`, closes R2 §7):**
Connects `scaled_rmsNorm_sq_le` -> `checkedRoundQ30` -> `checkedPackInitial_packed_iff`!
Whenever `0 < d`, `0 < ε`, and `(s * gMax)^2 * d ≤ 127^2` (for instance `s = 0.02, gMax = 1,
d = 256` where `0.32^2 = 0.1024 ≤ 16129`), EVERY stabilized RMSNorm-scaled input vector
satisfies the `2^62` quantization guard AND packs losslessly into 9-byte `.packed` rails! -/
theorem rmsNorm_continuous_packs_initially {d : ℕ} (hd : 0 < d) {ε : ℝ} (hε : 0 < ε)
    (s gMax : ℝ) (gain x : Fin d → ℝ)
    (hgain : ∀ j, |gain j| ≤ gMax)
    (hcap : (s * gMax) ^ 2 * (d : ℝ) ≤ (127 : ℝ) ^ 2) :
    let y : Fin d → ℝ := fun i => s * gain i * rmsNorm ε x i
    let yq : Fin d → BitVec 64 := fun i => checkedRoundQ30 (y i)
    (∀ i : Fin d, |y i * (2 : ℝ) ^ (30 : ℕ)| < (2 : ℝ) ^ (62 : ℕ)) ∧
    isPackedRail (checkedPackInitial yq yq) := by
  dsimp only
  have hy_abs : ∀ i : Fin d, |s * gain i * rmsNorm ε x i| ≤ 127 := by
    intro i
    have hsq := le_trans (scaled_rmsNorm_sq_le hd hε s gMax gain x hgain i) hcap
    have h1 := sq_le_sq.mp hsq
    rwa [abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 127)] at h1
  have hguard : ∀ i : Fin d, |(s * gain i * rmsNorm ε x i) * (2 : ℝ) ^ (30 : ℕ)| < (2 : ℝ) ^ (62 : ℕ) := by
    intro i
    rw [abs_mul, abs_of_pos (by positivity : (0 : ℝ) < (2 : ℝ) ^ (30 : ℕ))]
    have hi := hy_abs i
    have hbig : (127 : ℝ) * (2 : ℝ) ^ (30 : ℕ) < (2 : ℝ) ^ (62 : ℕ) := by norm_num
    nlinarith
  refine ⟨hguard, ?_⟩
  rw [checkedPackInitial_packed_iff]
  intro i
  have hex := (checkedRoundQ30_exact (hguard i)).1
  rw [hex]
  have herr := abs_le.mp (abs_roundNearestEven_sub_le ((s * gain i * rmsNorm ε x i) * (2 : ℝ) ^ (30 : ℕ)))
  have habs := abs_le.mp (hy_abs i)
  have hpow : (0 : ℝ) ≤ (2 : ℝ) ^ (30 : ℕ) := by positivity
  have hscaled_lo : -(127 : ℝ) * (2 : ℝ) ^ (30 : ℕ) ≤ (s * gain i * rmsNorm ε x i) * (2 : ℝ) ^ (30 : ℕ) :=
    mul_le_mul_of_nonneg_right habs.1 hpow
  have hscaled_hi : (s * gain i * rmsNorm ε x i) * (2 : ℝ) ^ (30 : ℕ) ≤ (127 : ℝ) * (2 : ℝ) ^ (30 : ℕ) :=
    mul_le_mul_of_nonneg_right habs.2 hpow
  have h230 : (2 : ℝ) ^ (30 : ℕ) = 1073741824 := by norm_num
  have h237 : (2 : ℝ) ^ (37 : ℕ) = 137438953472 := by norm_num
  have hlo_r : (-(2 : ℝ) ^ (37 : ℕ)) ≤ (roundNearestEven ((s * gain i * rmsNorm ε x i) * (2 : ℝ) ^ (30 : ℕ)) : ℝ) := by
    rw [h237, h230]; rw [h230] at hscaled_lo herr; linarith
  have hhi_r : (roundNearestEven ((s * gain i * rmsNorm ε x i) * (2 : ℝ) ^ (30 : ℕ)) : ℝ) < (2 : ℝ) ^ (37 : ℕ) := by
    rw [h237, h230]; rw [h230] at hscaled_hi herr; linarith
  exact ⟨by exact_mod_cast hlo_r, by exact_mod_cast hhi_r⟩

/-- **Exact Necessary-and-Sufficient Persistent Packing Equivalence (`P1-11`, closes R2 §7.2):**
A checked update of a packed rail stays `.packed` **if and only if** every coordinate of `dq` is
64-aligned (`dq i &&& 63 = 0`) AND keeps the updated signed quotient inside `[-2^31, 2^31)`! -/
theorem checkedUpdateRail_stays_packed_iff {d : ℕ}
    (U V : Fin d → BitVec 32) (r : Fin d → BitVec 8) (hr : ∀ i, (r i).toNat < 64)
    (updateU : Bool) (dq : Fin d → BitVec 64) :
    isPackedRail (checkedUpdateRail (.packed U V r hr) updateU dq) ↔
      ∀ i : Fin d,
        dq i &&& (63 : BitVec 64) = 0 ∧
        -(2 ^ 31 : ℤ) ≤ (((if updateU then U else V) i).signExtend 64 + (dq i).sshiftRight 6).toInt ∧
        (((if updateU then U else V) i).signExtend 64 + (dq i).sshiftRight 6).toInt < (2 ^ 31 : ℤ) := by
  cases updateU <;> unfold checkedUpdateRail <;> dsimp only
  · simp only [Bool.false_eq_true, ↓reduceIte]
    split_ifs with hok
    · exact ⟨fun _ => hok, fun _ => trivial⟩
    · exact ⟨False.elim, fun h => absurd h hok⟩
  · simp only [↓reduceIte]
    split_ifs with hok
    · exact ⟨fun _ => hok, fun _ => trivial⟩
    · exact ⟨False.elim, fun h => absurd h hok⟩

/-- **Forced Lossless Widening on Range Overflow (`P1-11`, closes R2 §7.2):**
If ANY coordinate's updated signed quotient exits `[-2^31, 2^31)`, `checkedUpdateRail`
automatically widens `.packed` to `.wide` with zero bit flips! -/
theorem checkedUpdateRail_widens_of_range_overflow {d : ℕ}
    (U V : Fin d → BitVec 32) (r : Fin d → BitVec 8) (hr : ∀ i, (r i).toNat < 64)
    (updateU : Bool) (dq : Fin d → BitVec 64)
    (hbad : ∃ i : Fin d,
      (((if updateU then U else V) i).signExtend 64 + (dq i).sshiftRight 6).toInt < -(2 ^ 31 : ℤ) ∨
      (2 ^ 31 : ℤ) ≤ (((if updateU then U else V) i).signExtend 64 + (dq i).sshiftRight 6).toInt) :
    ¬ isPackedRail (checkedUpdateRail (.packed U V r hr) updateU dq) := by
  rw [checkedUpdateRail_stays_packed_iff]
  intro hall
  rcases hbad with ⟨i, hlo | hhi⟩ <;> [exact absurd (hall i).2.1 (not_le_of_gt hlo);
    exact absurd (hall i).2.2 (not_lt_of_ge hhi)]

/-- **Persistent Packing Preservation Theorem (`P1-11`):**
A checked rail update preserves `.packed` (zero fallbacks, `9 d` bytes) whenever every increment
is aligned (`dq i &&& 63 = 0`) and keeps the updated signed quotient within `[-2^31, 2^31)`. -/
theorem checkedUpdateRail_stays_packed {d : ℕ}
    (U V : Fin d → BitVec 32) (r : Fin d → BitVec 8) (hr : ∀ i, (r i).toNat < 64)
    (updateU : Bool) (dq : Fin d → BitVec 64)
    (hok : ∀ i : Fin d,
      dq i &&& (63 : BitVec 64) = 0 ∧
      -(2 ^ 31 : ℤ) ≤ (((if updateU then U else V) i).signExtend 64 + (dq i).sshiftRight 6).toInt ∧
      (((if updateU then U else V) i).signExtend 64 + (dq i).sshiftRight 6).toInt < (2 ^ 31 : ℤ)) :
    isPackedRail (checkedUpdateRail (.packed U V r hr) updateU dq) :=
  (checkedUpdateRail_stays_packed_iff U V r hr updateU dq).mpr hok

/-- **Stack-Wide Persistent Packing Preservation (`P1-11`, closes R2 §7.2):**
Inductively lifts `checkedUpdateRail_stays_packed` across an ENTIRE depth-`L` reversible stack
`packedAdvance startIdx layers st`: whenever `st` starts `.packed` and every step's combined
increment stays 64-aligned and keeps the updated signed quotient within `[-2^31, 2^31)`, the
entire forward stack remains in 9-byte `.packed` representation with ZERO `.wide` fallbacks! -/
theorem packedAdvance_stays_packed {d : ℕ} (startIdx : ℕ)
    (layers : List (SeqShearLayer (Fin d → BitVec 64))) (st : PackedRailState d)
    (hinit : isPackedRail st)
    (hsteps : ∀ (k : ℕ) (hk : k < layers.length) (curSt : PackedRailState d),
      curSt = packedAdvance startIdx (layers.take k) st →
      ∀ U V r hr, curSt = .packed U V r hr →
      let layer := layers[k]'hk
      let (u, v) := unpackRailState curSt
      let updateU := decide ((startIdx + k) % 2 = 0)
      let dq := if (startIdx + k) % 2 = 0 then seqShearDelta layer v else seqShearDelta layer u
      ∀ i : Fin d,
        dq i &&& (63 : BitVec 64) = 0 ∧
        -(2 ^ 31 : ℤ) ≤ (((if updateU then U else V) i).signExtend 64 + (dq i).sshiftRight 6).toInt ∧
        (((if updateU then U else V) i).signExtend 64 + (dq i).sshiftRight 6).toInt < (2 ^ 31 : ℤ)) :
    isPackedRail (packedAdvance startIdx layers st) := by
  induction layers generalizing startIdx st with
  | nil => exact hinit
  | cons layer rest ih =>
    simp only [packedAdvance]
    have hstep0 : isPackedRail (packedSeqShearStep startIdx layer st) := by
      cases hst : st with
      | wide _ _ => rw [hst] at hinit; exact False.elim hinit
      | packed U V r hr =>
        have h0 := hsteps 0 (by simp) st (by simp [packedAdvance]) U V r hr hst
        dsimp only [Nat.add_zero] at h0
        rw [hst] at h0
        unfold packedSeqShearStep
        by_cases hev : startIdx % 2 = 0
        · simp only [hev, ↓reduceIte] at h0 ⊢
          exact checkedUpdateRail_stays_packed U V r hr true _ (by simpa [seqShearDelta] using h0)
        · simp only [hev, ↓reduceIte] at h0 ⊢
          exact checkedUpdateRail_stays_packed U V r hr false _ (by simpa [seqShearDelta] using h0)
    refine ih (startIdx + 1) (packedSeqShearStep startIdx layer st) hstep0 ?_
    intro k hk curSt hcur U V r hr hpack
    have hk' : k + 1 < (layer :: rest).length := by simp; omega
    have hcur' : curSt = packedAdvance startIdx ((layer :: rest).take (k + 1)) st := by
      simpa [packedAdvance] using hcur
    have hres := hsteps (k + 1) hk' curSt hcur' U V r hr hpack
    have hidx : startIdx + (k + 1) = startIdx + 1 + k := by omega
    simpa [hidx] using hres

/-- **IEEE-Valid FP32 Readout & Separate-Rail Midpoint Refinement Bound (`P1-11`, closes R3 §4.5):**
Models actual IEEE binary32 rounding INCLUDING subnormals (`|roundFP32 z - z| ≤ 2^(-24) * |z| + 2^(-150)`
on `[-257, 257]`, which holds for EVERY IEEE binary32 number including `2^(-150)`!) and Python's
actual two-step separate-rail midpoint `roundFP32 (roundFP32 (roundFP32 uReal + roundFP32 vReal) / 2)`
(`(state.u + state.v) * 0.5` in `models_chord_v66.py:2009`).
Proves for every packed Q30 pair (`-2^37 ≤ u.toInt, v.toInt < 2^37`):
1. Single-rail dequantization error `|roundFP32 uReal - uReal| ≤ 2^(-17) + 2^(-150)`.
2. Separate-rail FP32 midpoint error `|pyMid - midReal| ≤ 2^(-15)`. -/
theorem fp32_separate_rail_midpoint_bound (roundFP32 : ℝ → ℝ)
    (hfp32 : ∀ z : ℝ, |z| ≤ 257 →
      |roundFP32 z - z| ≤ (2 : ℝ) ^ (-(24 : ℤ)) * |z| + (2 : ℝ) ^ (-(150 : ℤ)))
    {u v : BitVec 64}
    (hu : -(2 ^ 37 : ℤ) ≤ u.toInt ∧ u.toInt < (2 ^ 37 : ℤ))
    (hv : -(2 ^ 37 : ℤ) ≤ v.toInt ∧ v.toInt < (2 ^ 37 : ℤ)) :
    let uReal : ℝ := (u.toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ)
    let vReal : ℝ := (v.toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ)
    let midReal : ℝ := (uReal + vReal) / 2
    let pyMid : ℝ := roundFP32 (roundFP32 (roundFP32 uReal + roundFP32 vReal) / 2)
    |roundFP32 uReal - uReal| ≤ (2 : ℝ) ^ (-(17 : ℤ)) + (2 : ℝ) ^ (-(150 : ℤ)) ∧
    |pyMid - midReal| ≤ (2 : ℝ) ^ (-(15 : ℤ)) := by
  dsimp only
  have hbound : ∀ q : BitVec 64, -(2 ^ 37 : ℤ) ≤ q.toInt ∧ q.toInt < (2 ^ 37 : ℤ) →
      |(q.toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ)| ≤ 128 := by
    intro q ⟨hlo, hhi⟩
    have hpow : (0 : ℝ) < (2 : ℝ) ^ (30 : ℕ) := by positivity
    rw [abs_div, abs_of_pos hpow, div_le_iff₀ hpow, abs_le]
    have hlo_r : (-(2 : ℝ) ^ (37 : ℕ)) ≤ (q.toInt : ℝ) := by exact_mod_cast hlo
    have hhi_r : (q.toInt : ℝ) < (2 : ℝ) ^ (37 : ℕ) := by exact_mod_cast hhi
    have h128 : (128 : ℝ) * (2 : ℝ) ^ (30 : ℕ) = (2 : ℝ) ^ (37 : ℕ) := by norm_num
    constructor <;> linarith
  set uR : ℝ := (u.toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ)
  set vR : ℝ := (v.toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ)
  have hu128 : |uR| ≤ 128 := hbound u hu
  have hv128 : |vR| ≤ 128 := hbound v hv
  have h2m24_nn : (0 : ℝ) ≤ (2 : ℝ) ^ (-(24 : ℤ)) := by positivity
  have heu : |roundFP32 uR - uR| ≤ (2 : ℝ) ^ (-(17 : ℤ)) + (2 : ℝ) ^ (-(150 : ℤ)) := by
    have h1 := hfp32 uR (by linarith)
    have hsc : (2 : ℝ) ^ (-(24 : ℤ)) * 128 = (2 : ℝ) ^ (-(17 : ℤ)) := by norm_num
    nlinarith
  have hev : |roundFP32 vR - vR| ≤ (2 : ℝ) ^ (-(17 : ℤ)) + (2 : ℝ) ^ (-(150 : ℤ)) := by
    have h1 := hfp32 vR (by linarith)
    have hsc : (2 : ℝ) ^ (-(24 : ℤ)) * 128 = (2 : ℝ) ^ (-(17 : ℤ)) := by norm_num
    nlinarith
  refine ⟨heu, ?_⟩
  have hru_le : |roundFP32 uR| ≤ 128 + ((2 : ℝ) ^ (-(17 : ℤ)) + (2 : ℝ) ^ (-(150 : ℤ))) := by
    have htri : |roundFP32 uR| = |(roundFP32 uR - uR) + uR| := by ring_nf
    rw [htri]
    linarith [abs_add_le (roundFP32 uR - uR) uR]
  have hrv_le : |roundFP32 vR| ≤ 128 + ((2 : ℝ) ^ (-(17 : ℤ)) + (2 : ℝ) ^ (-(150 : ℤ))) := by
    have htri : |roundFP32 vR| = |(roundFP32 vR - vR) + vR| := by ring_nf
    rw [htri]
    linarith [abs_add_le (roundFP32 vR - vR) vR]
  have hsum_le : |roundFP32 uR + roundFP32 vR| ≤ 257 := by
    have hhalf_cap : 128 + ((2 : ℝ) ^ (-(17 : ℤ)) + (2 : ℝ) ^ (-(150 : ℤ))) ≤ 257 / 2 := by norm_num
    have hru_cap : |roundFP32 uR| ≤ 257 / 2 := le_trans hru_le hhalf_cap
    have hrv_cap : |roundFP32 vR| ≤ 257 / 2 := le_trans hrv_le hhalf_cap
    have hab := abs_add_le (roundFP32 uR) (roundFP32 vR)
    linarith
  have hesum : |roundFP32 (roundFP32 uR + roundFP32 vR) - (roundFP32 uR + roundFP32 vR)| ≤
      (2 : ℝ) ^ (-(24 : ℤ)) * 257 + (2 : ℝ) ^ (-(150 : ℤ)) := by
    have h1 := hfp32 (roundFP32 uR + roundFP32 vR) hsum_le
    nlinarith
  have hhalf_le : |roundFP32 (roundFP32 uR + roundFP32 vR) / 2| ≤ 129 := by
    have htri : |roundFP32 (roundFP32 uR + roundFP32 vR)| =
        |(roundFP32 (roundFP32 uR + roundFP32 vR) - (roundFP32 uR + roundFP32 vR)) +
          (roundFP32 uR + roundFP32 vR)| := by ring_nf
    have hbound_s : |roundFP32 (roundFP32 uR + roundFP32 vR)| ≤ 258 := by
      rw [htri]
      have htiny : (2 : ℝ) ^ (-(24 : ℤ)) * 257 + (2 : ℝ) ^ (-(150 : ℤ)) ≤ 1 := by norm_num
      linarith [abs_add_le (roundFP32 (roundFP32 uR + roundFP32 vR) - (roundFP32 uR + roundFP32 vR))
        (roundFP32 uR + roundFP32 vR)]
    rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2), div_le_iff₀ (by norm_num : (0 : ℝ) < 2)]
    linarith
  have hemid : |roundFP32 (roundFP32 (roundFP32 uR + roundFP32 vR) / 2) -
      roundFP32 (roundFP32 uR + roundFP32 vR) / 2| ≤
      (2 : ℝ) ^ (-(24 : ℤ)) * 129 + (2 : ℝ) ^ (-(150 : ℤ)) := by
    have h1 := hfp32 (roundFP32 (roundFP32 uR + roundFP32 vR) / 2) (by linarith)
    nlinarith
  have hdecomp :
      roundFP32 (roundFP32 (roundFP32 uR + roundFP32 vR) / 2) - (uR + vR) / 2 =
      (roundFP32 (roundFP32 (roundFP32 uR + roundFP32 vR) / 2) - roundFP32 (roundFP32 uR + roundFP32 vR) / 2) +
      ((roundFP32 (roundFP32 uR + roundFP32 vR) - (roundFP32 uR + roundFP32 vR)) / 2 +
       ((roundFP32 uR - uR) + (roundFP32 vR - vR)) / 2) := by ring
  rw [hdecomp]
  have ht1 := abs_add_le
    (roundFP32 (roundFP32 (roundFP32 uR + roundFP32 vR) / 2) - roundFP32 (roundFP32 uR + roundFP32 vR) / 2)
    ((roundFP32 (roundFP32 uR + roundFP32 vR) - (roundFP32 uR + roundFP32 vR)) / 2 +
     ((roundFP32 uR - uR) + (roundFP32 vR - vR)) / 2)
  have ht2 := abs_add_le
    ((roundFP32 (roundFP32 uR + roundFP32 vR) - (roundFP32 uR + roundFP32 vR)) / 2)
    (((roundFP32 uR - uR) + (roundFP32 vR - vR)) / 2)
  have hd1 : |(roundFP32 (roundFP32 uR + roundFP32 vR) - (roundFP32 uR + roundFP32 vR)) / 2| ≤
      ((2 : ℝ) ^ (-(24 : ℤ)) * 257 + (2 : ℝ) ^ (-(150 : ℤ))) / 2 := by
    rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    exact div_le_div_of_nonneg_right hesum (by norm_num)
  have hd2 : |((roundFP32 uR - uR) + (roundFP32 vR - vR)) / 2| ≤
      (2 : ℝ) ^ (-(17 : ℤ)) + (2 : ℝ) ^ (-(150 : ℤ)) := by
    rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    have hab := abs_add_le (roundFP32 uR - uR) (roundFP32 vR - vR)
    have hsum2 : |roundFP32 uR - uR + (roundFP32 vR - vR)| ≤
        2 * ((2 : ℝ) ^ (-(17 : ℤ)) + (2 : ℝ) ^ (-(150 : ℤ))) := by linarith [hab, heu, hev]
    have hdiv := div_le_div_of_nonneg_right hsum2 (by norm_num : (0 : ℝ) ≤ 2)
    linarith
  have hnum :
      ((2 : ℝ) ^ (-(24 : ℤ)) * 129 + (2 : ℝ) ^ (-(150 : ℤ))) +
      (((2 : ℝ) ^ (-(24 : ℤ)) * 257 + (2 : ℝ) ^ (-(150 : ℤ))) / 2 +
       ((2 : ℝ) ^ (-(17 : ℤ)) + (2 : ℝ) ^ (-(150 : ℤ)))) ≤ (2 : ℝ) ^ (-(15 : ℤ)) := by norm_num
  linarith

/-- IEEE-valid single-rail & exact-midpoint FP32 readout bound (`P1-11`). -/
theorem fp32_dequant_readout_bound (roundFP32 : ℝ → ℝ)
    (hfp32 : ∀ z : ℝ, |z| ≤ 257 →
      |roundFP32 z - z| ≤ (2 : ℝ) ^ (-(24 : ℤ)) * |z| + (2 : ℝ) ^ (-(150 : ℤ)))
    {u v : BitVec 64}
    (hu : -(2 ^ 37 : ℤ) ≤ u.toInt ∧ u.toInt < (2 ^ 37 : ℤ))
    (hv : -(2 ^ 37 : ℤ) ≤ v.toInt ∧ v.toInt < (2 ^ 37 : ℤ)) :
    let uReal : ℝ := (u.toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ)
    let vReal : ℝ := (v.toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ)
    let midReal : ℝ := (uReal + vReal) / 2
    |roundFP32 uReal - uReal| ≤ (2 : ℝ) ^ (-(17 : ℤ)) + (2 : ℝ) ^ (-(150 : ℤ)) ∧
    |roundFP32 midReal - midReal| ≤ (2 : ℝ) ^ (-(17 : ℤ)) + (2 : ℝ) ^ (-(150 : ℤ)) := by
  dsimp only
  have hbound : ∀ q : BitVec 64, -(2 ^ 37 : ℤ) ≤ q.toInt ∧ q.toInt < (2 ^ 37 : ℤ) →
      |(q.toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ)| ≤ 128 := by
    intro q ⟨hlo, hhi⟩
    have hpow : (0 : ℝ) < (2 : ℝ) ^ (30 : ℕ) := by positivity
    rw [abs_div, abs_of_pos hpow, div_le_iff₀ hpow, abs_le]
    have hlo_r : (-(2 : ℝ) ^ (37 : ℕ)) ≤ (q.toInt : ℝ) := by exact_mod_cast hlo
    have hhi_r : (q.toInt : ℝ) < (2 : ℝ) ^ (37 : ℕ) := by exact_mod_cast hhi
    have h128 : (128 : ℝ) * (2 : ℝ) ^ (30 : ℕ) = (2 : ℝ) ^ (37 : ℕ) := by norm_num
    constructor <;> linarith
  have hu128 := hbound u hu
  have hv128 := hbound v hv
  have hmid128 : |((u.toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ) + (v.toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ)) / 2| ≤ 128 := by
    rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2), div_le_iff₀ (by norm_num : (0 : ℝ) < 2)]
    linarith [abs_add_le ((u.toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ)) ((v.toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ))]
  have hscale : (2 : ℝ) ^ (-(24 : ℤ)) * 128 = (2 : ℝ) ^ (-(17 : ℤ)) := by norm_num
  have h2m24 : (0 : ℝ) ≤ (2 : ℝ) ^ (-(24 : ℤ)) := by positivity
  refine ⟨?_, ?_⟩
  · have h1 := hfp32 ((u.toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ)) (by linarith [hu128])
    nlinarith [h1, hu128, hscale, h2m24]
  · have h1 := hfp32 (((u.toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ) + (v.toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ)) / 2) (by linarith [hmid128])
    nlinarith [h1, hmid128, hscale, h2m24]

/-- **Split-Stack Composition Identity (`P1-11`):**
Advancing packed rails through `xs ++ ys` starting at `startIdx` is identical to advancing
through `xs` from `startIdx` and then through `ys` from `startIdx + xs.length`! -/
theorem packedAdvance_append {d : ℕ} (startIdx : ℕ)
    (xs ys : List (SeqShearLayer (Fin d → BitVec 64))) (st : PackedRailState d) :
    packedAdvance startIdx (xs ++ ys) st =
      packedAdvance (startIdx + xs.length) ys (packedAdvance startIdx xs st) := by
  induction xs generalizing startIdx st with
  | nil => simp [packedAdvance]
  | cons layer rest ih =>
    simp only [List.cons_append, packedAdvance, List.length_cons]
    rw [ih (startIdx + 1) (packedSeqShearStep startIdx layer st)]
    have hidx : startIdx + 1 + rest.length = startIdx + (rest.length + 1) := by omega
    rw [hidx]

/-- **Necessary-and-Sufficient Single-Step Replay Condition (`P0-9`, closes R2 §7.2):**
A reverse shear layer `r` recovers `(u, v)` from forward shear layer `l` **if and only if**
the combined quantized increment `seqShearDelta r v` equals `seqShearDelta l v`!
Identical immutable anchors, routes, weights, and autocast precision are **sufficient**
implementation conditions guaranteeing `seqShearDelta r = seqShearDelta l`. -/
theorem seqShearEvenRev_fwd_iff {A : Type*} [AddCommGroup A]
    (l r : SeqShearLayer A) (u v : A) :
    seqShearEvenRev r (seqShearEvenFwd l (u, v)) = (u, v) ↔
      seqShearDelta l v = seqShearDelta r v := by
  simp only [seqShearEvenRev, seqShearEvenFwd, Prod.mk.injEq, and_true]
  constructor
  · intro h
    have h1 : u + seqShearDelta l v - seqShearDelta r v + seqShearDelta r v = u + seqShearDelta r v := by
      rw [h]
    have h2 : u + seqShearDelta l v = u + seqShearDelta r v := by
      simpa [sub_add_cancel] using h1
    exact add_left_cancel h2
  · intro h
    rw [h, add_sub_cancel_right]

theorem seqShearOddRev_fwd_iff {A : Type*} [AddCommGroup A]
    (l r : SeqShearLayer A) (u v : A) :
    seqShearOddRev r (seqShearOddFwd l (u, v)) = (u, v) ↔
      seqShearDelta l u = seqShearDelta r u := by
  simp only [seqShearOddRev, seqShearOddFwd, Prod.mk.injEq, true_and]
  constructor
  · intro h
    have h1 : v + seqShearDelta l u - seqShearDelta r u + seqShearDelta r u = v + seqShearDelta r u := by
      rw [h]
    have h2 : v + seqShearDelta l u = v + seqShearDelta r u := by
      simpa [sub_add_cancel] using h1
    exact add_left_cancel h2
  · intro h
    rw [h, add_sub_cancel_right]

/-- Checked finite-value Q30 quantization wrapper (`P0-9`): maps a real tensor into `BitVec 64`
through a caller-supplied deterministic rounding function (e.g., round-to-nearest-even of
`x * 2^30`) alongside an explicit boundedness witness preventing overflow/NaN wraparound. -/
def quantizeQ30Stream {N d : ℕ} (roundQ30 : ℝ → BitVec 64)
    (x : Fin N → Fin d → ℝ) : Fin (N * d) → BitVec 64 :=
  fun idx =>
    have hd : 0 < d := by
      by_contra h0
      have hd0 : d = 0 := Nat.eq_zero_of_not_pos h0
      have hmul : N * d = 0 := by rw [hd0, Nat.mul_zero]
      have hlt : idx.val < N * d := idx.isLt
      omega
    have hN : idx.val / d < N :=
      Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm N d))
    have hD : idx.val % d < d := Nat.mod_lt _ hd
    roundQ30 (x ⟨idx.val / d, hN⟩ ⟨idx.val % d, hD⟩)

/-- **Prepared Multimodal Input Bundle (`P0-9`, `P0-4`, closes R2 §4.1 & §7.1):**
Decouples reversible rail execution and replay completely from `self.emb(ids)` while enforcing:
- `hx0_bound`: finite `2^62` scaled-magnitude quantization guard on every coordinate of `x0`,
- `hx0q`: exact checked round-to-nearest-even Q30 quantization via `checkedRoundQ30`,
- `hv0`: continuous value-residual anchor bound directly to `anchorFn x0`,
- `hsched`: finite `ValidSchedule mmMeta`,
- `hvocab`: 14-bit `LexVocabValid V lexical`,
- `hdoc` & `hlex`: exact document & text-eligibility alignment between `lexical` and `mmMeta`,
- `hroute`: verified pre-truncation `typedSuffixSpec` route! -/
structure PreparedMultimodalInput (N d V : ℕ) (anchorFn : (Fin N → Fin d → ℝ) → Fin N → Fin d → ℝ) where
  /-- Continuous initial multimodal stream (text embeddings + RMSNorm-scaled media summaries). -/
  x0 : Fin N → Fin d → ℝ
  /-- Flat Q30 quantized initial rail stream matching `quantizeQ30Stream checkedRoundQ30 x0`. -/
  x0q : Fin (N * d) → BitVec 64
  /-- Validated completed-event metadata schedule for every position. -/
  mmMeta : Fin N → EventMeta
  /-- Vocabulary-safe typed lexical token sequence (`isLex = false` on media spans). -/
  lexical : ℕ → LexToken
  /-- Pre-validated typed top-2 lexical suffix route matching `typedSuffixSpec`. -/
  route : ℕ → Option SuffixCandidate × Option SuffixCandidate
  /-- Continuous value-residual anchor derived directly from `x0` via `anchorFn`. -/
  v0 : Fin N → Fin d → ℝ
  hx0_bound : ∀ (t : Fin N) (i : Fin d), |x0 t i * (2 : ℝ) ^ (30 : ℕ)| < (2 : ℝ) ^ (62 : ℕ)
  hx0q : x0q = quantizeQ30Stream checkedRoundQ30 x0
  hv0 : v0 = anchorFn x0
  hsched : ValidSchedule mmMeta
  hvocab : LexVocabValid V lexical
  hdoc : ∀ i : Fin N, (lexical i.val).doc = (mmMeta i).doc
  hlex : ∀ i : Fin N, (lexical i.val).isLex = (mmMeta i).isText
  hroute : ∀ t : Fin N, route t.val = typedSuffixSpec lexical t.val

/-- Convert a flat `Fin (N * d) → BitVec 64` rail back to a sequence `Fin N → Fin d → BitVec 64`. -/
def unflattenRail {N d : ℕ} (r : Fin (N * d) → BitVec 64) : Fin N → Fin d → BitVec 64 :=
  fun t i => r ⟨t.val * d + i.val, by
    have h1 : t.val * d + i.val < t.val * d + d := Nat.add_lt_add_left i.isLt _
    have h2 : (t.val + 1) * d ≤ N * d := Nat.mul_le_mul_right d (Nat.succ_le_of_lt t.isLt)
    linarith⟩

/-- Flatten a sequence `Fin N → Fin d → BitVec 64` back to `Fin (N * d) → BitVec 64`. -/
def flattenRail {N d : ℕ} (s : Fin N → Fin d → BitVec 64) : Fin (N * d) → BitVec 64 :=
  fun idx =>
    have hd : 0 < d := by
      by_contra h0
      have hd0 : d = 0 := Nat.eq_zero_of_not_pos h0
      have hmul : N * d = 0 := by rw [hd0, Nat.mul_zero]
      have hlt : idx.val < N * d := idx.isLt
      omega
    s ⟨idx.val / d, Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm N d))⟩
      ⟨idx.val % d, Nat.mod_lt _ hd⟩

theorem unflatten_flattenRail {N d : ℕ} (s : Fin N → Fin d → BitVec 64) :
    unflattenRail (flattenRail s) = s := by
  funext t i
  have hd : 0 < d := Nat.lt_of_le_of_lt (Nat.zero_le i.val) i.isLt
  simp only [unflattenRail, flattenRail]
  have hdiv : (t.val * d + i.val) / d = t.val := by
    rw [Nat.mul_comm t.val d, Nat.mul_add_div hd, Nat.div_eq_of_lt i.isLt, Nat.add_zero]
  have hmod : (t.val * d + i.val) % d = i.val := by
    rw [Nat.mul_comm t.val d, Nat.mul_add_mod, Nat.mod_eq_of_lt i.isLt]
  congr 1
  · exact Fin.ext hdiv
  · exact Fin.ext hmod

theorem flatten_unflattenRail {N d : ℕ} (r : Fin (N * d) → BitVec 64) :
    flattenRail (unflattenRail r) = r := by
  funext idx
  simp only [flattenRail, unflattenRail]
  congr 1
  exact Fin.ext (by dsimp only; rw [Nat.mul_comm (idx.val / d) d]; exact Nat.div_add_mod idx.val d)

/-- **Reversible SeqSingleShear Step Preserves `LocalOp` (`P0-1`):**
If a layer's mixer `F` and FFN `G` (viewed on `Fin N → Fin d → BitVec 64` sequences) both satisfy
`LocalOp mmMeta mmMeta`, then the paired `(u, v)` shear update satisfies `LocalOp mmMeta mmMeta`! -/
theorem seqShearStep_localOp {N d : ℕ} {mmMeta : Fin N → EventMeta}
    (hc : ∀ i, (mmMeta i).completed = true)
    (idx : ℕ) (F G : (Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64)
    (hF : LocalOp mmMeta mmMeta F) (hG : LocalOp mmMeta mmMeta G) :
    LocalOp mmMeta mmMeta (fun (uv : Fin N → (Fin d → BitVec 64) × (Fin d → BitVec 64)) (t : Fin N) =>
      let u : Fin N → Fin d → BitVec 64 := fun i => (uv i).1
      let v : Fin N → Fin d → BitVec 64 := fun i => (uv i).2
      if idx % 2 = 0 then
        let fv := F v
        let gv := G (fun i r => v i r + fv i r)
        (fun r => u t r + fv t r + gv t r, v t)
      else
        let fu := F u
        let gu := G (fun i r => u i r + fu i r)
        (u t, fun r => v t r + fu t r + gu t r)) := by
  intro uv₁ uv₂ t hagree
  dsimp only
  have hu_t : (uv₁ t).1 = (uv₂ t).1 := congrArg Prod.fst (hagree t (permits_refl (hc t)))
  have hv_t : (uv₁ t).2 = (uv₂ t).2 := congrArg Prod.snd (hagree t (permits_refl (hc t)))
  split_ifs
  · have hfv_all : ∀ i, Permits (mmMeta t) (mmMeta i) →
        F (fun k => (uv₁ k).2) i = F (fun k => (uv₂ k).2) i := by
      intro i hi
      apply hF
      intro k hk
      exact congrArg Prod.snd (hagree k (permits_trans hi hk))
    have hfv_t : F (fun k => (uv₁ k).2) t = F (fun k => (uv₂ k).2) t :=
      hfv_all t (permits_refl (hc t))
    have hgv_t : G (fun i r => (uv₁ i).2 r + F (fun k => (uv₁ k).2) i r) t =
        G (fun i r => (uv₂ i).2 r + F (fun k => (uv₂ k).2) i r) t := by
      apply hG
      intro i hi
      funext r
      have h1 := congrArg (fun p : (Fin d → BitVec 64) × (Fin d → BitVec 64) => p.2 r) (hagree i hi)
      have h2 := congrFun (hfv_all i hi) r
      rw [h1, h2]
    refine Prod.ext (funext fun r => ?_) hv_t
    dsimp only
    rw [congrFun hu_t r, congrFun hfv_t r, congrFun hgv_t r]
  · have hfu_all : ∀ i, Permits (mmMeta t) (mmMeta i) →
        F (fun k => (uv₁ k).1) i = F (fun k => (uv₂ k).1) i := by
      intro i hi
      apply hF
      intro k hk
      exact congrArg Prod.fst (hagree k (permits_trans hi hk))
    have hfu_t : F (fun k => (uv₁ k).1) t = F (fun k => (uv₂ k).1) t :=
      hfu_all t (permits_refl (hc t))
    have hgu_t : G (fun i r => (uv₁ i).1 r + F (fun k => (uv₁ k).1) i r) t =
        G (fun i r => (uv₂ i).1 r + F (fun k => (uv₂ k).1) i r) t := by
      apply hG
      intro i hi
      funext r
      have h1 := congrArg (fun p : (Fin d → BitVec 64) × (Fin d → BitVec 64) => p.1 r) (hagree i hi)
      have h2 := congrFun (hfu_all i hi) r
      rw [h1, h2]
    refine Prod.ext hu_t (funext fun r => ?_)
    dsimp only
    rw [congrFun hv_t r, congrFun hfu_t r, congrFun hgu_t r]

/-- Helper: structured `Fin N` single-step shear matching flat `seqShearStepFwd`. -/
private def v66StructStep {N d : ℕ} (idx : ℕ)
    (fg : ((Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64) ×
          ((Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64))
    (uv : Fin N → (Fin d → BitVec 64) × (Fin d → BitVec 64)) (t : Fin N) :
    (Fin d → BitVec 64) × (Fin d → BitVec 64) :=
  let u : Fin N → Fin d → BitVec 64 := fun i => (uv i).1
  let v : Fin N → Fin d → BitVec 64 := fun i => (uv i).2
  if idx % 2 = 0 then
    let fv := fg.1 v
    let gv := fg.2 (fun i r => v i r + fv i r)
    (fun r => u t r + fv t r + gv t r, v t)
  else
    let fu := fg.1 u
    let gu := fg.2 (fun i r => u i r + fu i r)
    (u t, fun r => v t r + fu t r + gu t r)

/-- Helper: structured `Fin N` multi-layer shear stack matching flat `seqShearForward`. -/
private def v66StructFwd {N d : ℕ} (idx : ℕ) :
    List (((Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64) ×
          ((Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64)) →
    (Fin N → (Fin d → BitVec 64) × (Fin d → BitVec 64)) →
    Fin N → (Fin d → BitVec 64) × (Fin d → BitVec 64)
  | [], uv => uv
  | fg :: rest, uv => v66StructFwd (idx + 1) rest (v66StructStep idx fg uv)

/-- **Joint End-to-End Chord v6.6 Causality & Reversibility Theorem (`P0-1`, `P0-9`):**
Connects ALL architectural components into ONE unified guarantee:
1. A completed-span multimodal encoder (`LocalOp mi mmMeta`) prepares continuous input `x0`,
   quantized into Q30 rails `(x0q, x0q)` and packed via `checkedPackInitial`.
2. `L` reversible `SeqSingleShear` layers whose mixers and FFNs each satisfy `LocalOp mmMeta mmMeta`
   advance the packed Q30 rails.
3. An external visible terminal head (`terminalFusedLogits` over `K` visible semantic evidence
   reads + nonlinear fusion + `v66DeepBonus` lexical readout) produces observable vocabulary logits.

Then simultaneously:
  (a) **End-to-end observable-logit noninterference (`LocalOp`)**: perturbing ANY raw multimodal
      input outside `Permits (mmMeta t)` produces IDENTICAL final vocabulary logits at `t`!
  (b) **Bit-exact packed Q30 reversibility**: `unpackRailState (packedInvert ... (packedAdvance ...))`
      recovers `(x0q, x0q)` with ZERO bit flips regardless of packed/fallback path or terminal head! -/
theorem v66_end_to_end_causal_and_reversible {I : Type*} {N d V K dMem : ℕ}
    {mi : I → EventMeta} {mmMeta : Fin N → EventMeta}
    (hsched : ValidSchedule mmMeta)
    (roundQ30 : ℝ → BitVec 64)
    (stemEnc : (I → ℝ) → Fin N → Fin d → ℝ)
    (hstem : LocalOp mi mmMeta stemEnc)
    (startIdx : ℕ)
    (layerFns : List (((Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64) ×
                      ((Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64)))
    (hlocalLayers : ∀ fg ∈ layerFns,
      LocalOp mmMeta mmMeta fg.1 ∧ LocalOp mmMeta mmMeta fg.2)
    (W_head : Fin V → Fin d → ℝ)
    (dequantAvg : ((Fin d → BitVec 64) × (Fin d → BitVec 64)) → Fin d → ℝ)
    (semReads : (Fin N → (Fin d → BitVec 64) × (Fin d → BitVec 64)) →
      Fin N → Fin K → Fin dMem → ℝ)
    (hsemLocal : LocalOp mmMeta mmMeta semReads)
    (fusion : (Fin d → ℝ) → (Fin K → Fin dMem → ℝ) → Fin d → ℝ)
    (lexBonus : (Fin N → (Fin d → BitVec 64) × (Fin d → BitVec 64)) → Fin N → Fin V → ℝ)
    (hlexLocal : LocalOp mmMeta mmMeta lexBonus) :
    let toFlatLayer :
        (((Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64) ×
         ((Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64)) →
        SeqShearLayer (Fin (N * d) → BitVec 64) := fun fg =>
      { F := fun r => flattenRail (fg.1 (unflattenRail r))
        G := fun r => flattenRail (fg.2 (unflattenRail r)) }
    let flatLayers := layerFns.map toFlatLayer
    let runRails : (I → ℝ) → Fin N → (Fin d → BitVec 64) × (Fin d → BitVec 64) := fun raw =>
      let x0q := quantizeQ30Stream roundQ30 (stemEnc raw)
      let stEnd := packedAdvance startIdx flatLayers (checkedPackInitial x0q x0q)
      let (uEnd, vEnd) := unpackRailState stEnd
      fun t => (unflattenRail uEnd t, unflattenRail vEnd t)
    let observableLogits : (I → ℝ) → Fin N → Fin V → ℝ := fun raw t =>
      let uv := runRails raw
      terminalFusedLogits W_head (dequantAvg (uv t)) (semReads uv t) fusion (lexBonus uv t)
    -- (a) End-to-end observable-logit causality (`LocalOp mi mmMeta observableLogits`)
    LocalOp mi mmMeta observableLogits ∧
    -- (b) Bit-exact packed Q30 reversibility for every raw multimodal input
    (∀ raw : I → ℝ,
      let x0q := quantizeQ30Stream roundQ30 (stemEnc raw)
      unpackRailState (packedInvert startIdx flatLayers
        (packedAdvance startIdx flatLayers (checkedPackInitial x0q x0q))) = (x0q, x0q)) := by
  dsimp only
  let toFlatLayer :
      (((Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64) ×
       ((Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64)) →
      SeqShearLayer (Fin (N * d) → BitVec 64) := fun fg =>
    { F := fun r => flattenRail (fg.1 (unflattenRail r))
      G := fun r => flattenRail (fg.2 (unflattenRail r)) }
  let flatLayers := layerFns.map toFlatLayer
  have hstruct_eq : ∀ (idx : ℕ) (ls : List _) (u v : Fin (N * d) → BitVec 64),
      let (uE, vE) := seqShearForward idx (ls.map toFlatLayer) (u, v)
      (fun t => (unflattenRail uE t, unflattenRail vE t)) =
        v66StructFwd idx ls (fun t => (unflattenRail u t, unflattenRail v t)) := by
    intro idx ls
    induction ls generalizing idx with
    | nil => intro u v; rfl
    | cons fg rest ih =>
      intro u v
      simp only [List.map_cons, seqShearForward, v66StructFwd]
      rcases h1 : seqShearStepFwd idx (toFlatLayer fg) (u, v) with ⟨u1, v1⟩
      have hstep_eq : (fun t => (unflattenRail u1 t, unflattenRail v1 t)) =
          v66StructStep idx fg (fun t => (unflattenRail u t, unflattenRail v t)) := by
        unfold seqShearStepFwd seqShearEvenFwd seqShearOddFwd seqShearDelta toFlatLayer at h1
        dsimp only at h1
        funext t
        by_cases hev : idx % 2 = 0
        · simp only [hev, ↓reduceIte, Prod.mk.injEq] at h1
          rcases h1 with ⟨rfl, rfl⟩
          simp only [v66StructStep, hev, ↓reduceIte]
          refine Prod.ext (funext fun r => ?_) rfl
          have hadd : unflattenRail (v + flattenRail (fg.1 (unflattenRail v))) =
              fun i c => unflattenRail v i c + fg.1 (unflattenRail v) i c := by
            funext i c
            have hfl := congrFun (congrFun (unflatten_flattenRail (fg.1 (unflattenRail v))) i) c
            simp only [Pi.add_apply, unflattenRail] at hfl ⊢
            rw [hfl]
          have hf1 := congrFun (congrFun (unflatten_flattenRail (fg.1 (unflattenRail v))) t) r
          have hg1 := congrFun (congrFun (unflatten_flattenRail (fg.2 (unflattenRail (v + flattenRail (fg.1 (unflattenRail v)))))) t) r
          simp only [Pi.add_apply, unflattenRail] at hf1 hg1 ⊢
          rw [hf1, hg1, hadd]
          abel
        · simp only [hev, ↓reduceIte, Prod.mk.injEq] at h1
          rcases h1 with ⟨rfl, rfl⟩
          simp only [v66StructStep, hev, ↓reduceIte]
          refine Prod.ext rfl (funext fun r => ?_)
          have hadd : unflattenRail (u + flattenRail (fg.1 (unflattenRail u))) =
              fun i c => unflattenRail u i c + fg.1 (unflattenRail u) i c := by
            funext i c
            have hfl := congrFun (congrFun (unflatten_flattenRail (fg.1 (unflattenRail u))) i) c
            simp only [Pi.add_apply, unflattenRail] at hfl ⊢
            rw [hfl]
          have hf1 := congrFun (congrFun (unflatten_flattenRail (fg.1 (unflattenRail u))) t) r
          have hg1 := congrFun (congrFun (unflatten_flattenRail (fg.2 (unflattenRail (u + flattenRail (fg.1 (unflattenRail u)))))) t) r
          simp only [Pi.add_apply, unflattenRail] at hf1 hg1 ⊢
          rw [hf1, hg1, hadd]
          abel
      rw [ih (idx + 1) u1 v1, hstep_eq]
  have hstruct_local : ∀ (idx : ℕ)
      (ls : List (((Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64) ×
                  ((Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64))),
      (∀ fg ∈ ls, LocalOp mmMeta mmMeta fg.1 ∧ LocalOp mmMeta mmMeta fg.2) →
      LocalOp mmMeta mmMeta (v66StructFwd idx ls) := by
    intro idx ls
    induction ls generalizing idx with
    | nil => intro _; exact localOp_id hsched.all_completed
    | cons fg rest ih =>
      intro hall
      have hhead := hall fg (List.mem_cons_self ..)
      have hst : LocalOp mmMeta mmMeta (v66StructStep idx fg) :=
        seqShearStep_localOp hsched.all_completed idx fg.1 fg.2 hhead.1 hhead.2
      have htail := ih (idx + 1) (fun x hx => hall x (List.mem_cons_of_mem _ hx))
      change LocalOp mmMeta mmMeta (fun uv => v66StructFwd (idx + 1) rest (v66StructStep idx fg uv))
      exact localOp_comp hst htail
  have hinit_local : LocalOp mi mmMeta (fun (raw : I → ℝ) (t : Fin N) =>
      let q : Fin d → BitVec 64 := fun r => roundQ30 (stemEnc raw t r)
      (q, q)) := by
    intro raw₁ raw₂ t hxy
    have hs := hstem raw₁ raw₂ t hxy
    simp [hs]
  have hrails_eq : ∀ raw : I → ℝ,
      (let x0q := quantizeQ30Stream roundQ30 (stemEnc raw)
       let stEnd := packedAdvance startIdx flatLayers (checkedPackInitial x0q x0q)
       let (uEnd, vEnd) := unpackRailState stEnd
       fun t => (unflattenRail uEnd t, unflattenRail vEnd t)) =
      v66StructFwd startIdx layerFns (fun t =>
        let q : Fin d → BitVec 64 := fun r => roundQ30 (stemEnc raw t r)
        (q, q)) := by
    intro raw
    dsimp only
    rw [packedAdvance_eq_wideAdvance, checkedPackInitial_exact]
    have hq_unflat : unflattenRail (quantizeQ30Stream roundQ30 (stemEnc raw)) =
        fun t r => roundQ30 (stemEnc raw t r) := by
      funext t r
      have hd : 0 < d := Nat.lt_of_le_of_lt (Nat.zero_le r.val) r.isLt
      simp only [unflattenRail, quantizeQ30Stream]
      have hdiv : (t.val * d + r.val) / d = t.val := by
        rw [Nat.mul_comm t.val d, Nat.mul_add_div hd, Nat.div_eq_of_lt r.isLt, Nat.add_zero]
      have hmod : (t.val * d + r.val) % d = r.val := by
        rw [Nat.mul_comm t.val d, Nat.mul_add_mod, Nat.mod_eq_of_lt r.isLt]
      congr 1
      refine congrArg₂ (stemEnc raw) (Fin.ext hdiv) (Fin.ext hmod)
    have hse := hstruct_eq startIdx layerFns
      (quantizeQ30Stream roundQ30 (stemEnc raw)) (quantizeQ30Stream roundQ30 (stemEnc raw))
    rw [hq_unflat] at hse
    exact hse
  have hrun_local : LocalOp mi mmMeta (fun (raw : I → ℝ) =>
      let x0q := quantizeQ30Stream roundQ30 (stemEnc raw)
      let stEnd := packedAdvance startIdx flatLayers (checkedPackInitial x0q x0q)
      let (uEnd, vEnd) := unpackRailState stEnd
      fun t => (unflattenRail uEnd t, unflattenRail vEnd t)) := by
    have hcomp := localOp_comp hinit_local (hstruct_local startIdx layerFns hlocalLayers)
    intro raw₁ raw₂ t hxy
    have h1 := congrFun (hrails_eq raw₁) t
    have h2 := congrFun (hrails_eq raw₂) t
    dsimp only at h1 h2 ⊢
    rw [h1, h2]
    exact hcomp raw₁ raw₂ t hxy
  have hhead_local : LocalOp mmMeta mmMeta (fun (uv : Fin N → (Fin d → BitVec 64) × (Fin d → BitVec 64)) (t : Fin N) =>
      terminalFusedLogits W_head (dequantAvg (uv t)) (semReads uv t) fusion (lexBonus uv t)) := by
    intro uv₁ uv₂ t hxy
    dsimp only
    have huv := hxy t (permits_refl (hsched.all_completed t))
    have hsem := hsemLocal uv₁ uv₂ t hxy
    have hlex := hlexLocal uv₁ uv₂ t hxy
    rw [huv, hsem, hlex]
  constructor
  · exact localOp_comp hrun_local hhead_local
  · intro raw
    rw [packedInvert_eq_wideInvert, packedAdvance_eq_wideAdvance,
      seqShearReverse_comp_forward, checkedPackInitial_exact]

/-- **Visible Joint Rail + External Fine-Memory Record Set (`P0-8`, `P0-1`, closes R2 §4.3 & §4.4):**
Indexes BOTH rail-derived evidence (`Sum.inl i`, metadata `mmMeta i`) AND independently encoded
external high-resolution fine memory (`Sum.inr f`, metadata `mFine f`), keeping ONLY records
strictly permitted by `Permits (mmMeta t)`! -/
def visibleJointRecords {N : ℕ} {F : Type*} [Fintype F]
    (mmMeta : Fin N → EventMeta) (mFine : F → EventMeta) (t : Fin N) :
    Finset (Sum (Fin N) F) :=
  Finset.univ.filter (fun idx => Permits (mmMeta t) (Sum.elim mmMeta mFine idx))

/-- **Concrete Joint Rail + External Fine-Memory Certified Paged Semantic Readout (`P0-8`, `P0-1`):**
Evaluates `concretePagedRetrieval` over `visibleJointRecords mmMeta mFine t` using `buildVisiblePageOf`
and deterministic `selectTopPages`, reading jointly from final rail states `railState` AND
external fine-resolution memory `fineMem`! -/
noncomputable def concreteJointSemanticRead {I F P : Type*} [Fintype F]
    [LinearOrder P] [DecidableEq P] {N d dF dK dV : ℕ}
    (mmMeta : Fin N → EventMeta) (mFine : F → EventMeta)
    (railState : (I → ℝ) → Fin N → Fin d → ℝ)
    (fineMem : (I → ℝ) → F → Fin dF → ℝ)
    (bucketOf : Sum (Fin N) F → P)
    (kBudget : ℕ)
    (uFn τFn : (Fin d → ℝ) → ℝ)
    (qProj : (Fin d → ℝ) → Fin dK → ℝ)
    (ωRail : (Fin d → ℝ) → ℝ) (ωFine : (Fin dF → ℝ) → ℝ)
    (kRail : (Fin d → ℝ) → Fin dK → ℝ) (kFine : (Fin dF → ℝ) → Fin dK → ℝ)
    (vRail : (Fin d → ℝ) → Fin dV → ℝ) (vFine : (Fin dF → ℝ) → Fin dV → ℝ)
    (raw : I → ℝ) (t : Fin N) : Fin dV → ℝ :=
  let R := visibleJointRecords mmMeta mFine t
  let ht := railState raw t
  let ω : Sum (Fin N) F → ℝ := Sum.elim (fun i => ωRail (railState raw i)) (fun f => ωFine (fineMem raw f))
  let k : Sum (Fin N) F → Fin dK → ℝ := Sum.elim (fun i => kRail (railState raw i)) (fun f => kFine (fineMem raw f))
  let v : Sum (Fin N) F → Fin dV → ℝ := Sum.elim (fun i => vRail (railState raw i)) (fun f => vFine (fineMem raw f))
  concretePagedRetrieval R bucketOf kBudget (uFn ht) (τFn ht) (qProj ht) ω k v

/-- **Concrete Joint Fine+Rail Paged Retrieval Locality (`P0-8`, `P0-1`, closes R2 §4.3):**
Whenever `railState` satisfies `LocalOp mi mmMeta` and external `fineMem` satisfies `LocalOp mi mFine`,
`concreteJointSemanticRead` (including page construction, bounding boxes/balls, top-`k` selection,
and positive-tail retrieval) strictly satisfies `LocalOp mi mmMeta`! -/
theorem concreteJointSemanticRead_local {I F P : Type*} [Fintype F]
    [LinearOrder P] [DecidableEq P] {N d dF dK dV : ℕ}
    {mi : I → EventMeta} {mmMeta : Fin N → EventMeta} {mFine : F → EventMeta}
    (railState : (I → ℝ) → Fin N → Fin d → ℝ)
    (fineMem : (I → ℝ) → F → Fin dF → ℝ)
    (hrail : LocalOp mi mmMeta railState)
    (hfine : LocalOp mi mFine fineMem)
    (bucketOf : Sum (Fin N) F → P) (kBudget : ℕ)
    (uFn τFn : (Fin d → ℝ) → ℝ) (qProj : (Fin d → ℝ) → Fin dK → ℝ)
    (ωRail : (Fin d → ℝ) → ℝ) (ωFine : (Fin dF → ℝ) → ℝ)
    (kRail : (Fin d → ℝ) → Fin dK → ℝ) (kFine : (Fin dF → ℝ) → Fin dK → ℝ)
    (vRail : (Fin d → ℝ) → Fin dV → ℝ) (vFine : (Fin dF → ℝ) → Fin dV → ℝ) :
    LocalOp mi mmMeta (concreteJointSemanticRead mmMeta mFine railState fineMem bucketOf kBudget
      uFn τFn qProj ωRail ωFine kRail kFine vRail vFine) := by
  intro raw₁ raw₂ t hagree
  unfold concreteJointSemanticRead
  dsimp only
  have hht : railState raw₁ t = railState raw₂ t := hrail raw₁ raw₂ t hagree
  rw [hht]
  have hrec : ∀ idx ∈ visibleJointRecords mmMeta mFine t,
      (match idx with
        | Sum.inl i => railState raw₁ i = railState raw₂ i
        | Sum.inr f => fineMem raw₁ f = fineMem raw₂ f) := by
    intro idx hidx
    have hp : Permits (mmMeta t) (Sum.elim mmMeta mFine idx) := (Finset.mem_filter.mp hidx).2
    cases idx with
    | inl i =>
      exact hrail raw₁ raw₂ i (fun r hr => hagree r (permits_trans hp hr))
    | inr f =>
      exact hfine raw₁ raw₂ f (fun r hr => hagree r (permits_trans hp hr))
  refine concretePagedRetrieval_congr (visibleJointRecords mmMeta mFine t) kBudget
    (uFn (railState raw₂ t)) (τFn (railState raw₂ t)) (qProj (railState raw₂ t))
    (fun _ _ => rfl) ?_ ?_ ?_
  · intro idx hidx; cases idx with
    | inl i => simp [hrec (Sum.inl i) hidx]
    | inr f => simp [hrec (Sum.inr f) hidx]
  · intro idx hidx; cases idx with
    | inl i => simp [hrec (Sum.inl i) hidx]
    | inr f => simp [hrec (Sum.inr f) hidx]
  · intro idx hidx; cases idx with
    | inl i => simp [hrec (Sum.inl i) hidx]
    | inr f => simp [hrec (Sum.inr f) hidx]

/-- **Concrete End-to-End Multimodal Chord v6.6 Causality, Reversibility, & Paging Certificate
(`P0-1`, `P0-2`, `P0-4`, `P0-8`, `P0-9`, closes R2 §4.4):**
Instantiates the generic theorem with ALL concrete v6.6 architectural components simultaneously:
1. Valid raw input schedule `ValidSchedule mi` and valid output schedule `ValidSchedule mmMeta`
   with completed-span bidirectional multimodal stem (`completedSpanEncoder_local`) AND
   independently encoded external fine-resolution memory (`completedSpanEncoder_local` on `mFine`).
2. Checked round-to-nearest-even Q30 quantization (`checkedRoundQ30`) with `2^62` guard and
   exact alignment of lexical metadata (`hdoc`, `hlex`, `hvocab`).
3. Depth-`L` reversible `SeqSingleShear` stack where every layer's mixer combines our PROVEN
   `LocalOp` v6.6 primitives (document-masked window + segmented protected Delta driven by
   `segProjConjKey4`/`segProjSoftBallVal` + `v66MixerPointer`) and token-local FFN!
4. External joint fine+rail `K`-head `concreteJointSemanticRead` + `terminalFusedLogits` +
   `v66DeepBonus`!
Proves simultaneously:
  (a) **End-to-end observable-logit `LocalOp mi mmMeta`** (from raw pixels/tokens to vocab logits!),
  (b) **Bit-exact packed Q30 reversibility** (`unpackRailState (packedInvert ... (packedAdvance ...)) = (x0q, x0q)`), AND
  (c) **Computable Euclidean paging error certificate** on every semantic head at every position! -/
theorem v66_concrete_multimodal_causal_and_reversible
    {Nraw N d dF V K dK dMem : ℕ} {F P : Type*} [Fintype F]
    [LinearOrder P] [DecidableEq P]
    {mi : Fin Nraw → EventMeta} {mmMeta : Fin N → EventMeta} {mFine : F → EventMeta}
    (_hmi : ValidSchedule mi) (hsched : ValidSchedule mmMeta)
    (stemEnc : (Fin Nraw → ℝ) → Fin N → Fin d → ℝ)
    (hstemSpan : ∀ x y j,
      (∀ i, (mi i).doc = (mmMeta j).doc ∧ (mi i).event = (mmMeta j).event ∧
            (mi i).span = (mmMeta j).span ∧ (mi i).completed = true → x i = y i) →
      stemEnc x j = stemEnc y j)
    (fineEnc : (Fin Nraw → ℝ) → F → Fin dF → ℝ)
    (hfineSpan : ∀ x y f,
      (∀ i, (mi i).doc = (mFine f).doc ∧ (mi i).event = (mFine f).event ∧
            (mi i).span = (mFine f).span ∧ (mi i).completed = true → x i = y i) →
      fineEnc x f = fineEnc y f)
    (lexical : ℕ → LexToken)
    (hdoc : ∀ i : Fin N, (lexical i.val).doc = (mmMeta i).doc)
    -- Concrete depth-`L` layer parameters (document-masked window, segmented Delta, typed pointer, token-local FFN)
    (startIdx : ℕ)
    (dequantOne : (Fin d → BitVec 64) → Fin d → ℝ)
    (quantDelta : (Fin d → ℝ) → Fin d → BitVec 64)
    (layerConfigs : List (
      (Fin N → Bool) × ℝ × ℝ × ℝ ×
      (Fin d → Fin d → ℝ) × (Fin d → Fin d → ℝ) × (Fin d → Fin d → ℝ) ×
      (ℕ → ℝ) × (ℕ → ℝ) × (ℕ → ℝ) × ℝ × ℝ ×
      (Fin d → ℝ) × (Fin d → ℝ) × ℝ × ℝ ×
      (Fin d → ℝ) × (Fin d → ℝ) × ℝ × (Fin 3 → Fin 2 → ℝ) ×
      ((Fin d → ℝ) → Fin d → ℝ)))
    -- Terminal head parameters
    (W_head : Fin V → Fin d → ℝ)
    (dequantAvg : ((Fin d → BitVec 64) × (Fin d → BitVec 64)) → Fin d → ℝ)
    (bucketOf : Sum (Fin N) F → P) (kBudget : ℕ)
    (uFn τFn : Fin K → (Fin d → ℝ) → ℝ)
    (qProj : Fin K → (Fin d → ℝ) → Fin dK → ℝ)
    (ωRail : Fin K → (Fin d → ℝ) → ℝ) (ωFine : Fin K → (Fin dF → ℝ) → ℝ)
    (kRail : Fin K → (Fin d → ℝ) → Fin dK → ℝ) (kFine : Fin K → (Fin dF → ℝ) → Fin dK → ℝ)
    (vRail : Fin K → (Fin d → ℝ) → Fin dMem → ℝ) (vFine : Fin K → (Fin dF → ℝ) → Fin dMem → ℝ)
    (M : ℝ) (hM : 0 ≤ M)
    (huPos : ∀ head h, 0 < uFn head h)
    (hτNN : ∀ head h, 0 ≤ τFn head h)
    (hωRPos : ∀ head h, 0 < ωRail head h) (hωFPos : ∀ head f, 0 < ωFine head f)
    (hvRBound : ∀ head h, normSq (vRail head h) ≤ M ^ 2)
    (hvFBound : ∀ head f, normSq (vFine head f) ≤ M ^ 2)
    (fusion : (Fin d → ℝ) → (Fin K → Fin dMem → ℝ) → Fin d → ℝ)
    (wrTerm wkTerm : Fin d → ℝ) (bkTerm : ℝ) (BTerm : Fin 3 → Fin 2 → ℝ) (γTerm : ℝ) :
    let makeConcreteLayer := fun cfg =>
      let (protect, amax, βmax, Rball, Wq, Wk, Wv, wa, wb, wc, m2, m3,
           war, wbr, bar, bbr, wr, wk, bk, Bptr, ffnFn) := cfg
      let Ffn : (Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64 := fun qIn t =>
        let x : Fin N → Fin d → ℝ := fun s => dequantOne (qIn s)
        let extQ : ℕ → Fin d → ℝ := fun i => if h : i < N then segProjConjKey4 mmMeta Wq wa wb wc m2 m3 x ⟨i, h⟩ else 0
        let extK : ℕ → Fin d → ℝ := fun i => if h : i < N then segProjConjKey4 mmMeta Wk wa wb wc m2 m3 x ⟨i, h⟩ else 0
        let extV : ℕ → Fin d → ℝ := fun i => if h : i < N then segProjSoftBallVal mmMeta Rball Wv wa wb wc m2 m3 x ⟨i, h⟩ else 0
        let extA : ℕ → ℝ := fun i => if h : i < N then
          (protectedEffectiveGates (docStartBool mmMeta i) (protect ⟨i, h⟩) amax βmax
            (vecDot war (x ⟨i, h⟩) + bar) (vecDot wbr (x ⟨i, h⟩) + bbr)).1 else 0
        let extB : ℕ → ℝ := fun i => if h : i < N then
          (protectedEffectiveGates (docStartBool mmMeta i) (protect ⟨i, h⟩) amax βmax
            (vecDot war (x ⟨i, h⟩) + bar) (vecDot wbr (x ⟨i, h⟩) + bbr)).2 else 0
        let dRead := segmentedDeltaRead (docStartBool mmMeta) 0 extA extB extQ extK extV t.val
        let extH : ℕ → Fin d → ℝ := fun i => if h : i < N then x ⟨i, h⟩ else 0
        let pRead := v66MixerPointer wr Bptr lexical extH
          (fun i => sigmoid (vecDot wk (extH i) + bk)) t.val
        quantDelta (vecAdd dRead pRead)
      let Gfn : (Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64 := fun qIn t =>
        quantDelta (ffnFn (dequantOne (qIn t)))
      (Ffn, Gfn)
    let layerFns := layerConfigs.map makeConcreteLayer
    let toFlatLayer :
        (((Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64) ×
         ((Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64)) →
        SeqShearLayer (Fin (N * d) → BitVec 64) := fun fg =>
      { F := fun r => flattenRail (fg.1 (unflattenRail r))
        G := fun r => flattenRail (fg.2 (unflattenRail r)) }
    let flatLayers := layerFns.map toFlatLayer
    let runRails : (Fin Nraw → ℝ) → Fin N → (Fin d → BitVec 64) × (Fin d → BitVec 64) := fun raw =>
      let x0q := quantizeQ30Stream checkedRoundQ30 (stemEnc raw)
      let stEnd := packedAdvance startIdx flatLayers (checkedPackInitial x0q x0q)
      let (uEnd, vEnd) := unpackRailState stEnd
      fun t => (unflattenRail uEnd t, unflattenRail vEnd t)
    let railMean : (Fin Nraw → ℝ) → Fin N → Fin d → ℝ := fun raw t => dequantAvg (runRails raw t)
    let semReads : (Fin Nraw → ℝ) → Fin N → Fin K → Fin dMem → ℝ := fun raw t head =>
      concreteJointSemanticRead mmMeta mFine railMean fineEnc bucketOf kBudget
        (uFn head) (τFn head) (qProj head) (ωRail head) (ωFine head)
        (kRail head) (kFine head) (vRail head) (vFine head) raw t
    let observableLogits : (Fin Nraw → ℝ) → Fin N → Fin V → ℝ := fun raw t =>
      let H := railMean raw
      let extH : ℕ → Fin d → ℝ := fun i => if h : i < N then H ⟨i, h⟩ else 0
      let lexB : Fin V → ℝ := v66DeepBonus wrTerm BTerm γTerm lexical extH
        (fun i => sigmoid (vecDot wkTerm (extH i) + bkTerm)) t.val
      terminalFusedLogits W_head (H t) (semReads raw t) fusion lexB
    -- (a) End-to-end observable-logit causality
    LocalOp mi mmMeta observableLogits ∧
    -- (b) Bit-exact packed Q30 reversibility
    (∀ raw : Fin Nraw → ℝ,
      let x0q := quantizeQ30Stream checkedRoundQ30 (stemEnc raw)
      unpackRailState (packedInvert startIdx flatLayers
        (packedAdvance startIdx flatLayers (checkedPackInitial x0q x0q))) = (x0q, x0q)) ∧
    -- (c) Computable Euclidean paging error certificate on every head & position
    (∀ (raw : Fin Nraw → ℝ) (t : Fin N) (head : Fin K),
      let R := visibleJointRecords mmMeta mFine t
      let ht := railMean raw t
      let ω : Sum (Fin N) F → ℝ :=
        Sum.elim (fun i => ωRail head (railMean raw i)) (fun f => ωFine head (fineEnc raw f))
      let k : Sum (Fin N) F → Fin dK → ℝ :=
        Sum.elim (fun i => kRail head (railMean raw i)) (fun f => kFine head (fineEnc raw f))
      let v : Sum (Fin N) F → Fin dMem → ℝ :=
        Sum.elim (fun i => vRail head (railMean raw i)) (fun f => vFine head (fineEnc raw f))
      let pages := visiblePageIds R bucketOf
      let pageOf := buildVisiblePageOf R bucketOf ω k v
      let opened := selectTopPages (fun c => pageScoreHi (τFn head ht) (qProj head ht) (pageOf c)) kBudget pages
      normSq (vecSub (semReads raw t head)
        (visibleDenseRetrieval R (uFn head ht) ω (fun j => τFn head ht * vecDot (qProj head ht) (k j)) v)) ≤
      min (4 * M ^ 2)
        ((2 * M * pagedTailUncertainty pages opened pageOf (τFn head ht) (qProj head ht) /
          pagedZLowerBound pages opened pageOf (uFn head ht) (τFn head ht) (qProj head ht) ω k) ^ 2)) := by
  dsimp only
  have hstem : LocalOp mi mmMeta stemEnc := completedSpanEncoder_local stemEnc hstemSpan
  have hfine : LocalOp mi mFine fineEnc := completedSpanEncoder_local fineEnc hfineSpan
  let makeConcreteLayer := fun (cfg : (Fin N → Bool) × ℝ × ℝ × ℝ ×
      (Fin d → Fin d → ℝ) × (Fin d → Fin d → ℝ) × (Fin d → Fin d → ℝ) ×
      (ℕ → ℝ) × (ℕ → ℝ) × (ℕ → ℝ) × ℝ × ℝ ×
      (Fin d → ℝ) × (Fin d → ℝ) × ℝ × ℝ ×
      (Fin d → ℝ) × (Fin d → ℝ) × ℝ × (Fin 3 → Fin 2 → ℝ) ×
      ((Fin d → ℝ) → Fin d → ℝ)) =>
    let (protect, amax, βmax, Rball, Wq, Wk, Wv, wa, wb, wc, m2, m3,
         war, wbr, bar, bbr, wr, wk, bk, Bptr, ffnFn) := cfg
    (fun (qIn : Fin N → Fin d → BitVec 64) (t : Fin N) =>
      let x : Fin N → Fin d → ℝ := fun s => dequantOne (qIn s)
      let extQ : ℕ → Fin d → ℝ := fun i => if h : i < N then segProjConjKey4 mmMeta Wq wa wb wc m2 m3 x ⟨i, h⟩ else 0
      let extK : ℕ → Fin d → ℝ := fun i => if h : i < N then segProjConjKey4 mmMeta Wk wa wb wc m2 m3 x ⟨i, h⟩ else 0
      let extV : ℕ → Fin d → ℝ := fun i => if h : i < N then segProjSoftBallVal mmMeta Rball Wv wa wb wc m2 m3 x ⟨i, h⟩ else 0
      let extA : ℕ → ℝ := fun i => if h : i < N then
        (protectedEffectiveGates (docStartBool mmMeta i) (protect ⟨i, h⟩) amax βmax
          (vecDot war (x ⟨i, h⟩) + bar) (vecDot wbr (x ⟨i, h⟩) + bbr)).1 else 0
      let extB : ℕ → ℝ := fun i => if h : i < N then
        (protectedEffectiveGates (docStartBool mmMeta i) (protect ⟨i, h⟩) amax βmax
          (vecDot war (x ⟨i, h⟩) + bar) (vecDot wbr (x ⟨i, h⟩) + bbr)).2 else 0
      let dRead := segmentedDeltaRead (docStartBool mmMeta) 0 extA extB extQ extK extV t.val
      let extH : ℕ → Fin d → ℝ := fun i => if h : i < N then x ⟨i, h⟩ else 0
      let pRead := v66MixerPointer wr Bptr lexical extH
        (fun i => sigmoid (vecDot wk (extH i) + bk)) t.val
      quantDelta (vecAdd dRead pRead),
     fun (qIn : Fin N → Fin d → BitVec 64) (t : Fin N) =>
      quantDelta (ffnFn (dequantOne (qIn t))))
  let layerFns := layerConfigs.map makeConcreteLayer
  let toFlatLayer :
      (((Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64) ×
       ((Fin N → Fin d → BitVec 64) → Fin N → Fin d → BitVec 64)) →
      SeqShearLayer (Fin (N * d) → BitVec 64) := fun fg =>
    { F := fun r => flattenRail (fg.1 (unflattenRail r))
      G := fun r => flattenRail (fg.2 (unflattenRail r)) }
  let flatLayers := layerFns.map toFlatLayer
  let railMean : (Fin Nraw → ℝ) → Fin N → Fin d → ℝ := fun raw t =>
    let x0q := quantizeQ30Stream checkedRoundQ30 (stemEnc raw)
    let stEnd := packedAdvance startIdx flatLayers (checkedPackInitial x0q x0q)
    let (uEnd, vEnd) := unpackRailState stEnd
    dequantAvg (unflattenRail uEnd t, unflattenRail vEnd t)
  have hlayers_local : ∀ fg ∈ layerFns,
      LocalOp mmMeta mmMeta fg.1 ∧ LocalOp mmMeta mmMeta fg.2 := by
    intro fg hfg
    rcases List.mem_map.mp hfg with ⟨cfg, _, rfl⟩
    rcases cfg with ⟨protect, amax, βmax, Rball, Wq, Wk, Wv, wa, wb, wc, m2, m3,
      war, wbr, bar, bbr, wr, wk, bk, Bptr, ffnFn⟩
    constructor
    · have hdeq : LocalOp mmMeta mmMeta (fun (qIn : Fin N → Fin d → BitVec 64) (s : Fin N) => dequantOne (qIn s)) :=
        localOp_pointwise hsched.all_completed (fun _ => dequantOne)
      have hdelta := segmentedDelta_runtime_local hsched protect amax βmax Rball
        Wq Wk Wv wa wb wc m2 m3 war wbr bar bbr
      have hptr := v66MixerPointer_local hsched lexical hdoc wr wk bk Bptr
      intro q₁ q₂ t hagree
      have hxa : ∀ i, Permits (mmMeta t) (mmMeta i) → dequantOne (q₁ i) = dequantOne (q₂ i) :=
        fun i hi => hdeq q₁ q₂ i (fun r hr => hagree r (permits_trans hi hr))
      have hd_eq := hdelta (fun s => dequantOne (q₁ s)) (fun s => dequantOne (q₂ s)) t hxa
      have hp_eq := hptr (fun s => dequantOne (q₁ s)) (fun s => dequantOne (q₂ s)) t hxa
      dsimp only [makeConcreteLayer] at hd_eq hp_eq ⊢
      rw [hd_eq, hp_eq]
    · exact localOp_pointwise hsched.all_completed (fun _ q => quantDelta (ffnFn (dequantOne q)))
  have hgen := v66_end_to_end_causal_and_reversible (K := 1) (dMem := 1)
    hsched checkedRoundQ30 stemEnc hstem startIdx layerFns hlayers_local
    (fun (v : Fin d) (i : Fin d) => if v = i then 1 else 0)
    dequantAvg
    (fun _ _ _ _ => 0) (fun _ _ _ _ => rfl)
    (fun _ _ => 0)
    (fun _ _ _ => 0) (fun _ _ _ _ => rfl)
  have hrail_local : LocalOp mi mmMeta railMean := by
    intro raw₁ raw₂ t hagree
    have hlog := hgen.1 raw₁ raw₂ t hagree
    funext j
    have hj := congrFun hlog j
    simp only [terminalFusedLogits, vecDot, vecAdd, Pi.zero_apply, add_zero] at hj
    have hid : ∀ x : Fin d → ℝ, ∑ i : Fin d, (if j = i then (1 : ℝ) else 0) * x i = x j := by
      intro x; simp
    rw [hid, hid] at hj
    exact hj
  have hsem_local : ∀ head : Fin K, LocalOp mi mmMeta (fun raw t =>
      concreteJointSemanticRead mmMeta mFine railMean fineEnc bucketOf kBudget
        (uFn head) (τFn head) (qProj head) (ωRail head) (ωFine head)
        (kRail head) (kFine head) (vRail head) (vFine head) raw t) := fun head =>
    concreteJointSemanticRead_local railMean fineEnc hrail_local hfine bucketOf kBudget
      (uFn head) (τFn head) (qProj head) (ωRail head) (ωFine head)
      (kRail head) (kFine head) (vRail head) (vFine head)
  have hbonus_local := v66DeepBonus_local (V := V) hsched lexical hdoc wrTerm wkTerm bkTerm BTerm γTerm
  refine ⟨?_, hgen.2, ?_⟩
  · intro raw₁ raw₂ t hagree
    have hHt : railMean raw₁ t = railMean raw₂ t := hrail_local raw₁ raw₂ t hagree
    have hSem : (fun head => concreteJointSemanticRead mmMeta mFine railMean fineEnc bucketOf kBudget
        (uFn head) (τFn head) (qProj head) (ωRail head) (ωFine head)
        (kRail head) (kFine head) (vRail head) (vFine head) raw₁ t) =
      (fun head => concreteJointSemanticRead mmMeta mFine railMean fineEnc bucketOf kBudget
        (uFn head) (τFn head) (qProj head) (ωRail head) (ωFine head)
        (kRail head) (kFine head) (vRail head) (vFine head) raw₂ t) :=
      funext (fun head => hsem_local head raw₁ raw₂ t hagree)
    have hLex := hbonus_local (railMean raw₁) (railMean raw₂) t
      (fun i hi => hrail_local raw₁ raw₂ i (fun r hr => hagree r (permits_trans hi hr)))
    dsimp only at hLex ⊢
    change terminalFusedLogits W_head (railMean raw₁ t)
        (fun head => concreteJointSemanticRead mmMeta mFine railMean fineEnc bucketOf kBudget
          (uFn head) (τFn head) (qProj head) (ωRail head) (ωFine head)
          (kRail head) (kFine head) (vRail head) (vFine head) raw₁ t) fusion
        (v66DeepBonus wrTerm BTerm γTerm lexical (fun i => if h : i < N then railMean raw₁ ⟨i, h⟩ else 0)
          (fun i => sigmoid (vecDot wkTerm (if h : i < N then railMean raw₁ ⟨i, h⟩ else 0) + bkTerm)) t.val) =
      terminalFusedLogits W_head (railMean raw₂ t)
        (fun head => concreteJointSemanticRead mmMeta mFine railMean fineEnc bucketOf kBudget
          (uFn head) (τFn head) (qProj head) (ωRail head) (ωFine head)
          (kRail head) (kFine head) (vRail head) (vFine head) raw₂ t) fusion
        (v66DeepBonus wrTerm BTerm γTerm lexical (fun i => if h : i < N then railMean raw₂ ⟨i, h⟩ else 0)
          (fun i => sigmoid (vecDot wkTerm (if h : i < N then railMean raw₂ ⟨i, h⟩ else 0) + bkTerm)) t.val)
    rw [hHt, hSem]
    exact congrArg (fun bonus => terminalFusedLogits W_head (railMean raw₂ t)
      (fun head => concreteJointSemanticRead mmMeta mFine railMean fineEnc bucketOf kBudget
        (uFn head) (τFn head) (qProj head) (ωRail head) (ωFine head)
        (kRail head) (kFine head) (vRail head) (vFine head) raw₂ t) fusion bonus) hLex
  · intro raw t head
    refine concretePagedRetrieval_cert (visibleJointRecords mmMeta mFine t) bucketOf kBudget
      (qProj head _) _ _ _ (huPos head _) (hτNN head _) hM ?_ ?_
    · intro idx _; cases idx with
      | inl i => exact hωRPos head _
      | inr f => exact hωFPos head _
    · intro idx _; cases idx with
      | inl i => exact hvRBound head _
      | inr f => exact hvFBound head _


/-- **Source-to-Output Event Alignment Contract (`P0-2`, closes Astra R3 §4.2 & R4 §3.2):**
Binds every output stream position `j : Fin N` (text token OR compressed media summary) to a
completed source raw event `srcOf j : Fin Nraw` preserving `(doc, event, span, isText)` identically,
AND requires **ordered bijective coverage of ALL raw text tokens** (`text_strict_mono` + `text_surj`),
explicitly allowing arbitrary media compression while mathematically ruling out dropped, duplicated,
or shifted text prediction boundaries (such as `shifted (i : Fin 4) := raw (i.succ)`)! -/
structure EventAligned {Nraw N : ℕ} (mi : Fin Nraw → EventMeta)
    (mmMeta : Fin N → EventMeta) (srcOf : Fin N → Fin Nraw) : Prop where
  /-- Preserves document identifier identically. -/
  doc_eq : ∀ j : Fin N, (mmMeta j).doc = (mi (srcOf j)).doc
  /-- Preserves causal event timestamp identically. -/
  event_eq : ∀ j : Fin N, (mmMeta j).event = (mi (srcOf j)).event
  /-- Preserves span identifier identically. -/
  span_eq : ∀ j : Fin N, (mmMeta j).span = (mi (srcOf j)).span
  /-- Preserves text-vs-media flag identically. -/
  text_eq : ∀ j : Fin N, (mmMeta j).isText = (mi (srcOf j)).isText
  /-- Every referenced source position is completed. -/
  src_completed : ∀ j : Fin N, (mi (srcOf j)).completed = true
  /-- Text positions preserve strict temporal order (zero reordered or duplicated text tokens). -/
  text_strict_mono : ∀ j₁ j₂ : Fin N,
    (mmMeta j₁).isText = true → (mmMeta j₂).isText = true → j₁ < j₂ → srcOf j₁ < srcOf j₂
  /-- Every raw text token appears in the output stream (zero dropped/shifted text boundaries;
      non-text media spans may be freely compressed to `S` summary tokens). -/
  text_surj : ∀ r : Fin Nraw, (mi r).isText = true → ∃ j : Fin N, (mmMeta j).isText = true ∧ srcOf j = r

/-- Ordered text coverage makes `srcOf` injective on text positions (`P0-2`, closes R4 §3.2). -/
theorem eventAligned_text_inj {Nraw N : ℕ} {mi : Fin Nraw → EventMeta}
    {mmMeta : Fin N → EventMeta} {srcOf : Fin N → Fin Nraw}
    (halign : EventAligned mi mmMeta srcOf) {j₁ j₂ : Fin N}
    (ht₁ : (mmMeta j₁).isText = true) (ht₂ : (mmMeta j₂).isText = true)
    (heq : srcOf j₁ = srcOf j₂) : j₁ = j₂ := by
  rcases lt_trichotomy j₁ j₂ with hlt | rfl | hgt
  · exact absurd heq (ne_of_lt (halign.text_strict_mono j₁ j₂ ht₁ ht₂ hlt))
  · rfl
  · exact absurd heq.symm (ne_of_lt (halign.text_strict_mono j₂ j₁ ht₂ ht₁ hgt))

/-- Ordered bijective raw-text coverage preserves the first text prediction boundary (rules out
Astra R4 §3.2 shifted-text counterexample `src j = j.succ`!). -/
theorem eventAligned_first_text_preserved {Nraw N : ℕ} {mi : Fin Nraw → EventMeta}
    {mmMeta : Fin N → EventMeta} {srcOf : Fin N → Fin Nraw}
    (halign : EventAligned mi mmMeta srcOf) (r0 : Fin Nraw)
    (ht0 : (mi r0).isText = true)
    (hmin : ∀ r' : Fin Nraw, r' < r0 → (mi r').isText = false) :
    ∃! j0 : Fin N, (mmMeta j0).isText = true ∧ srcOf j0 = r0 ∧
      (∀ j' : Fin N, j' < j0 → (mmMeta j').isText = false) := by
  rcases halign.text_surj r0 ht0 with ⟨j0, htj0, hsrc0⟩
  refine ⟨j0, ⟨htj0, hsrc0, ?_⟩, ?_⟩
  · intro j' hjlt
    by_contra hne
    have htj' : (mmMeta j').isText = true := Bool.eq_true_of_not_eq_false hne
    have hlt_raw : srcOf j' < r0 := by rw [← hsrc0]; exact halign.text_strict_mono j' j0 htj' htj0 hjlt
    have hfalse := hmin (srcOf j') hlt_raw
    have htrue : (mi (srcOf j')).isText = true := by rw [← halign.text_eq j']; exact htj'
    rw [hfalse] at htrue; cases htrue
  · rintro j1 ⟨htj1, hsrc1, _⟩
    exact eventAligned_text_inj halign htj1 htj0 (hsrc1.trans hsrc0.symm)

/-- Concrete Q30 scalar dequantization matching Python `v62.dequantize` (`q / 2^30`). -/
noncomputable def dequantQ30Val (q : BitVec 64) : ℝ :=
  (q.toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ)

/-- Concrete Q30 vector dequantization matching Python `v62.dequantize` (`q / 2^30`). -/
noncomputable def dequantQ30Vec {d : ℕ} (q : Fin d → BitVec 64) : Fin d → ℝ :=
  fun c => dequantQ30Val (q c)

/-- Concrete Q30 dual-rail midpoint dequantization matching `(dequant(u) + dequant(v)) / 2`. -/
noncomputable def dequantQ30Avg {d : ℕ} (uv : (Fin d → BitVec 64) × (Fin d → BitVec 64)) : Fin d → ℝ :=
  fun c => (dequantQ30Val (uv.1 c) + dequantQ30Val (uv.2 c)) / 2

/-- **Concrete Pointwise Continuous Value-Residual Anchor (`P0-9`, closes Astra R3 §4.1):**
Pointwise `RMSNorm` + linear `W_v` projection evaluated on `x`. -/
noncomputable def pointwiseAnchor {N d : ℕ} (ε : ℝ) (gNorm : Fin d → ℝ)
    (Wv0 : Fin d → Fin d → ℝ) (x : Fin N → Fin d → ℝ) : Fin N → Fin d → ℝ :=
  fun t i => ∑ j : Fin d, Wv0 i j * (gNorm j * rmsNorm ε (x t) j)

theorem pointwiseAnchor_local {N d : ℕ} {m : Fin N → EventMeta} (hs : ValidSchedule m)
    (ε : ℝ) (gNorm : Fin d → ℝ) (Wv0 : Fin d → Fin d → ℝ) :
    LocalOp m m (pointwiseAnchor ε gNorm Wv0) :=
  localOp_pointwise hs.all_completed (fun _ xt i => ∑ j : Fin d, Wv0 i j * (gNorm j * rmsNorm ε xt j))

/-- **Quantized Pointwise Value-Residual Anchor (`P0-9`, closes Astra R4 §3.1):**
Exact mathematical match for Python `ChordV66._compute_v0(x0)`: applies `checkedRoundQ30` +
`dequantQ30Vec` BEFORE `RMSNorm` and linear `W_v` (so sub-Q30 coordinates like `2^-33` round
to `0` identically in BOTH Lean and Python!). -/
noncomputable def quantizedPointwiseAnchor {N d : ℕ} (ε : ℝ) (gNorm : Fin d → ℝ)
    (Wv0 : Fin d → Fin d → ℝ) (x : Fin N → Fin d → ℝ) : Fin N → Fin d → ℝ :=
  pointwiseAnchor ε gNorm Wv0 (fun t => dequantQ30Vec (fun c => checkedRoundQ30 (x t c)))

theorem quantizedPointwiseAnchor_local {N d : ℕ} {m : Fin N → EventMeta} (hs : ValidSchedule m)
    (ε : ℝ) (gNorm : Fin d → ℝ) (Wv0 : Fin d → Fin d → ℝ) :
    LocalOp m m (quantizedPointwiseAnchor ε gNorm Wv0) := by
  intro x y t hagree
  unfold quantizedPointwiseAnchor pointwiseAnchor
  dsimp only
  rw [hagree t (permits_refl (hs.all_completed t))]

/-- Derived event-aligned lexical sequence from raw tokens `rawTok : Fin Nraw → ℕ` (`P0-1`, `P0-2`). -/
def deriveLexical {Nraw N : ℕ} (mmMeta : Fin N → EventMeta) (srcOf : Fin N → Fin Nraw)
    (rawTok : Fin Nraw → ℕ) (i : ℕ) : LexToken :=
  if h : i < N then
    let j : Fin N := ⟨i, h⟩
    if (mmMeta j).isText then
      { doc := (mmMeta j).doc, isLex := true, tok := rawTok (srcOf j) }
    else
      { doc := (mmMeta j).doc, isLex := false, tok := 0 }
  else
    { doc := 0, isLex := false, tok := 0 }

/-- **Concrete Causal Multimodal Preparation Function (`P0-1`, `P0-2`, `P0-9`, closes R3/R4/R5 §3.1–§3.2):**
Requires `ValidSchedule mi` (raw schedule validity), `EventAligned mi mmMeta srcOf` (ordered
bijective raw-text coverage), `ValidSchedule mmMeta`, AND `LocalOp mi mmMeta stemEnc` directly
at construction time, and computes `v0` through `quantizedPointwiseAnchor` matching Python
`ChordV66._compute_v0(x0)` identically! -/
noncomputable def prepareMultimodalStream {Nraw N d V : ℕ}
    {mi : Fin Nraw → EventMeta} {mmMeta : Fin N → EventMeta} {srcOf : Fin N → Fin Nraw}
    (_hrawSched : ValidSchedule mi)
    (_halign : EventAligned mi mmMeta srcOf)
    (hsched : ValidSchedule mmMeta)
    (stemEnc : (Fin Nraw → ℝ) → Fin N → Fin d → ℝ)
    (_hstem : LocalOp mi mmMeta stemEnc)
    (ε : ℝ) (gNorm : Fin d → ℝ) (Wv0 : Fin d → Fin d → ℝ)
    (rawFeat : Fin Nraw → ℝ) (rawTok : Fin Nraw → ℕ)
    (hV : V ≤ 16383)
    (hbound : ∀ (t : Fin N) (i : Fin d), |stemEnc rawFeat t i * (2 : ℝ) ^ (30 : ℕ)| < (2 : ℝ) ^ (62 : ℕ))
    (hvocabRaw : ∀ j : Fin N, (mmMeta j).isText = true → rawTok (srcOf j) < V) :
    PreparedMultimodalInput N d V (quantizedPointwiseAnchor ε gNorm Wv0) where
  x0 := stemEnc rawFeat
  x0q := quantizeQ30Stream checkedRoundQ30 (stemEnc rawFeat)
  mmMeta := mmMeta
  lexical := deriveLexical mmMeta srcOf rawTok
  route := typedSuffixSpec (deriveLexical mmMeta srcOf rawTok)
  v0 := quantizedPointwiseAnchor ε gNorm Wv0 (stemEnc rawFeat)
  hx0_bound := hbound
  hx0q := rfl
  hv0 := rfl
  hsched := hsched
  hvocab := by
    refine ⟨hV, ?_⟩
    intro i hlex
    unfold deriveLexical at hlex ⊢
    by_cases hN : i < N
    · simp only [hN, ↓reduceDIte] at hlex ⊢
      by_cases htxt : (mmMeta ⟨i, hN⟩).isText = true
      · simp only [htxt, ↓reduceIte] at hlex ⊢
        exact hvocabRaw ⟨i, hN⟩ htxt
      · simp only [htxt] at hlex
        simp at hlex
    · simp only [hN, ↓reduceDIte] at hlex
      simp at hlex
  hdoc := by
    intro j
    unfold deriveLexical
    simp only [j.isLt, ↓reduceDIte]
    split_ifs <;> rfl
  hlex := by
    intro j
    unfold deriveLexical
    simp only [j.isLt, ↓reduceDIte]
    split_ifs with htxt
    · exact htxt.symm
    · exact (Bool.eq_false_iff.mpr htxt).symm
  hroute := fun _ => rfl

/-- **Joint Provenance & Causality of `prepareMultimodalStream` (`P0-1`, `P0-2`, `P0-9`, closes R5-L1 & §3.2):**
If two raw multimodal inputs `(rawFeat₁, rawTok₁)` and `(rawFeat₂, rawTok₂)` agree on every raw
position `r` permitted by `mmMeta t`, then `prepareMultimodalStream` produces IDENTICAL `x0`,
unquantized AND quantized `v0` (`quantizedPointwiseAnchor`), `lexical`, AND `typedSuffixSpec`
on all permitted positions! -/
theorem prepareMultimodalStream_local {Nraw N d : ℕ}
    {mi : Fin Nraw → EventMeta} {mmMeta : Fin N → EventMeta} {srcOf : Fin N → Fin Nraw}
    (_hrawSched : ValidSchedule mi)
    (halign : EventAligned mi mmMeta srcOf) (hsched : ValidSchedule mmMeta)
    (stemEnc : (Fin Nraw → ℝ) → Fin N → Fin d → ℝ) (hstem : LocalOp mi mmMeta stemEnc)
    (ε : ℝ) (gNorm : Fin d → ℝ) (Wv0 : Fin d → Fin d → ℝ)
    {rawFeat₁ rawFeat₂ : Fin Nraw → ℝ} {rawTok₁ rawTok₂ : Fin Nraw → ℕ}
    (t : Fin N)
    (hagree : ∀ r : Fin Nraw, Permits (mmMeta t) (mi r) →
      rawFeat₁ r = rawFeat₂ r ∧ rawTok₁ r = rawTok₂ r) :
    (∀ j : Fin N, Permits (mmMeta t) (mmMeta j) →
      stemEnc rawFeat₁ j = stemEnc rawFeat₂ j ∧
      pointwiseAnchor ε gNorm Wv0 (stemEnc rawFeat₁) j =
        pointwiseAnchor ε gNorm Wv0 (stemEnc rawFeat₂) j ∧
      quantizedPointwiseAnchor ε gNorm Wv0 (stemEnc rawFeat₁) j =
        quantizedPointwiseAnchor ε gNorm Wv0 (stemEnc rawFeat₂) j ∧
      deriveLexical mmMeta srcOf rawTok₁ j.val = deriveLexical mmMeta srcOf rawTok₂ j.val) ∧
    typedSuffixSpec (deriveLexical mmMeta srcOf rawTok₁) t.val =
      typedSuffixSpec (deriveLexical mmMeta srcOf rawTok₂) t.val := by
  have hx : ∀ j : Fin N, Permits (mmMeta t) (mmMeta j) →
      stemEnc rawFeat₁ j = stemEnc rawFeat₂ j := by
    intro j hj
    exact hstem rawFeat₁ rawFeat₂ j (fun r hr => (hagree r (permits_trans hj hr)).1)
  have hv : ∀ j : Fin N, Permits (mmMeta t) (mmMeta j) →
      pointwiseAnchor ε gNorm Wv0 (stemEnc rawFeat₁) j =
        pointwiseAnchor ε gNorm Wv0 (stemEnc rawFeat₂) j := by
    intro j hj
    exact pointwiseAnchor_local hsched ε gNorm Wv0 (stemEnc rawFeat₁) (stemEnc rawFeat₂) j
      (fun k hk => hx k (permits_trans hj hk))
  have hvq : ∀ j : Fin N, Permits (mmMeta t) (mmMeta j) →
      quantizedPointwiseAnchor ε gNorm Wv0 (stemEnc rawFeat₁) j =
        quantizedPointwiseAnchor ε gNorm Wv0 (stemEnc rawFeat₂) j := by
    intro j hj
    exact quantizedPointwiseAnchor_local hsched ε gNorm Wv0 (stemEnc rawFeat₁) (stemEnc rawFeat₂) j
      (fun k hk => hx k (permits_trans hj hk))
  have hlex_eq : ∀ j : Fin N, Permits (mmMeta t) (mmMeta j) →
      deriveLexical mmMeta srcOf rawTok₁ j.val = deriveLexical mmMeta srcOf rawTok₂ j.val := by
    intro j hj
    have hp_src : Permits (mmMeta t) (mi (srcOf j)) := by
      refine ⟨(halign.doc_eq j).symm.trans hj.1, ?_, halign.src_completed j⟩
      rw [← halign.event_eq j]; exact hj.2.1
    have htok := (hagree (srcOf j) hp_src).2
    unfold deriveLexical
    simp only [j.isLt, ↓reduceDIte]
    split_ifs <;> simp [htok]
  refine ⟨fun j hj => ⟨hx j hj, hv j hj, hvq j hj, hlex_eq j hj⟩, ?_⟩
  refine typedSuffixSpec_aligned_local hsched
    (fun j => by unfold deriveLexical; simp only [j.isLt, ↓reduceDIte]; split_ifs <;> rfl)
    (fun j => by unfold deriveLexical; simp only [j.isLt, ↓reduceDIte]; split_ifs <;> rfl)
    t hlex_eq

/-- Channelwise document-segmented signed linear width-4 ShortConv WITH per-channel taps & biases
(exact model of `DocMaskedSignedShortConv` in `models_chord_v66.py:785`). -/
noncomputable def segLinearConv4Vec {N d : ℕ} (m : Fin N → EventMeta)
    (w : Fin d → ℕ → ℝ) (bias : Fin d → ℝ) (x : Fin N → Fin d → ℝ) (t : Fin N) : Fin d → ℝ :=
  fun c =>
    let extX : ℕ → ℝ := fun idx => if h : idx < N then x ⟨idx, h⟩ c else 0
    let t0 := docStartIdx m t
    truncCausalConv 4 t0 (t.val - t0) (w c) extX + bias c

theorem segLinearConv4Vec_local {N d : ℕ} {m : Fin N → EventMeta} (hs : ValidSchedule m)
    (w : Fin d → ℕ → ℝ) (bias : Fin d → ℝ) :
    LocalOp m m (segLinearConv4Vec m w bias) := by
  intro x y t hagree
  funext c
  unfold segLinearConv4Vec
  dsimp only
  have hc : truncCausalConv 4 (docStartIdx m t) (t.val - docStartIdx m t) (w c)
        (fun idx => if h : idx < N then x ⟨idx, h⟩ c else 0) =
      truncCausalConv 4 (docStartIdx m t) (t.val - docStartIdx m t) (w c)
        (fun idx => if h : idx < N then y ⟨idx, h⟩ c else 0) :=
    docMaskedShortConv_local hs 4 (w c) (fun s => x s c) (fun s => y s c) t
      (fun i hi => congrFun (hagree i hi) c)
  rw [hc]

/-- Channelwise document-segmented conjunctive degree-3 width-4 ShortConv WITH separate per-channel
learned taps, biases, and `mix2`/`mix3` (exact model of `DocMaskedConjunctiveShortConv` in
`models_chord_v66.py:752`). -/
noncomputable def segConjConv4ChVec {N d : ℕ} (m : Fin N → EventMeta)
    (wa wb wc : Fin d → ℕ → ℝ) (ba bb bc m2 m3 : Fin d → ℝ)
    (x : Fin N → Fin d → ℝ) (t : Fin N) : Fin d → ℝ :=
  fun c =>
    let extX : ℕ → ℝ := fun idx => if h : idx < N then x ⟨idx, h⟩ c else 0
    let t0 := docStartIdx m t
    conj3 Real.tanh (m2 c) (m3 c)
      (truncCausalConv 4 t0 (t.val - t0) (wa c) extX + ba c)
      (truncCausalConv 4 t0 (t.val - t0) (wb c) extX + bb c)
      (truncCausalConv 4 t0 (t.val - t0) (wc c) extX + bc c)

theorem segConjConv4ChVec_local {N d : ℕ} {m : Fin N → EventMeta} (hs : ValidSchedule m)
    (wa wb wc : Fin d → ℕ → ℝ) (ba bb bc m2 m3 : Fin d → ℝ) :
    LocalOp m m (segConjConv4ChVec m wa wb wc ba bb bc m2 m3) := by
  intro x y t hagree
  funext c
  unfold segConjConv4ChVec
  dsimp only
  have hconv : ∀ w : ℕ → ℝ,
      truncCausalConv 4 (docStartIdx m t) (t.val - docStartIdx m t) w
        (fun idx => if h : idx < N then x ⟨idx, h⟩ c else 0) =
      truncCausalConv 4 (docStartIdx m t) (t.val - docStartIdx m t) w
        (fun idx => if h : idx < N then y ⟨idx, h⟩ c else 0) := fun w =>
    docMaskedShortConv_local hs 4 w (fun s => x s c) (fun s => y s c) t
      (fun i hi => congrFun (hagree i hi) c)
  rw [hconv (wa c), hconv (wb c), hconv (wc c)]

/-- **Document & Completed-Event Masked W-Token Causal Window Attention WITH RoPE (`P0-1`, `P0-2`):**
Exact vector-valued model of `MixerV66.window_read` (`models_chord_v66.py:869–908`):
applies positional RoPE `ropeQ t (q t)` and `ropeK j (k j)`, attends ONLY over visible causal
indices `{j | Permits (m t) (m j) ∧ j ≤ t ∧ t - j < W}`, includes the learned `nullKey` anchor
score `scale * ⟨q_rot, nullKey⟩`, and returns the weighted sum over `v j`! -/
noncomputable def docMaskedWindowVecRead {N d : ℕ} (m : Fin N → EventMeta) (W : ℕ)
    (ropeQ ropeK : Fin N → (Fin d → ℝ) → Fin d → ℝ) (nullKey : Fin d → ℝ) (scale : ℝ)
    (q k v : Fin N → Fin d → ℝ) (t : Fin N) : Fin d → ℝ :=
  let validFin : Finset (Fin N) :=
    Finset.univ.filter (fun j => Permits (m t) (m j) ∧ j.val ≤ t.val ∧ t.val - j.val < W)
  let validNat : Finset ℕ := validFin.image Fin.val
  let qt := ropeQ t (q t)
  let sNull := scale * vecDot qt nullKey
  let scoreOf : ℕ → ℝ := fun idx =>
    if h : idx < N then scale * vecDot qt (ropeK ⟨idx, h⟩ (k ⟨idx, h⟩)) else 0
  fun c => nullKeyAttn validNat sNull scoreOf (fun idx => if h : idx < N then v ⟨idx, h⟩ c else 0)

theorem docMaskedWindowVecRead_congr {N d : ℕ} {m : Fin N → EventMeta}
    (W : ℕ) (ropeQ ropeK : Fin N → (Fin d → ℝ) → Fin d → ℝ) (nullKey : Fin d → ℝ) (scale : ℝ)
    {q₁ q₂ k₁ k₂ v₁ v₂ : Fin N → Fin d → ℝ} (t : Fin N)
    (hq : q₁ t = q₂ t)
    (hkv : ∀ j : Fin N, Permits (m t) (m j) → k₁ j = k₂ j ∧ v₁ j = v₂ j) :
    docMaskedWindowVecRead m W ropeQ ropeK nullKey scale q₁ k₁ v₁ t =
      docMaskedWindowVecRead m W ropeQ ropeK nullKey scale q₂ k₂ v₂ t := by
  funext c
  unfold docMaskedWindowVecRead
  rw [hq]
  apply nullKeyAttn_congr
  intro idx hidx
  rcases Finset.mem_image.mp hidx with ⟨j, hj, rfl⟩
  have hp : Permits (m t) (m j) := (Finset.mem_filter.mp hj).2.1
  have ⟨hk, hv⟩ := hkv j hp
  simp only [j.isLt, ↓reduceDIte]
  exact ⟨by rw [hk], congrFun hv c⟩

/-- Complete executable layer configuration matching EVERY branch of `MixerV66.forward`
(`models_chord_v66.py:910–984`, closes Astra R3 §4.3)! -/
structure FullMixerV66Config (N d : ℕ) where
  /-- Query linear projection matrix. -/
  Wq : Fin d → Fin d → ℝ
  /-- Key linear projection matrix. -/
  Wk : Fin d → Fin d → ℝ
  /-- Value linear projection matrix. -/
  Wv : Fin d → Fin d → ℝ
  /-- Output linear projection matrix. -/
  Wo : Fin d → Fin d → ℝ
  /-- Whether to blend the pointwise `v0` anchor into values. -/
  useV0 : Bool
  /-- Value-residual anchor blend coefficient `λ ∈ [0, 1]`. -/
  v0Lam : ℝ
  /-- Causal sliding window width `W`. -/
  window : ℕ
  /-- Query rotary position embedding operator. -/
  ropeQ : Fin N → (Fin d → ℝ) → Fin d → ℝ
  /-- Key rotary position embedding operator. -/
  ropeK : Fin N → (Fin d → ℝ) → Fin d → ℝ
  /-- Learned null-key anchor vector for sliding window attention. -/
  nullKey : Fin d → ℝ
  /-- Window attention logit scale `1 / √d_head`. -/
  winScale : ℝ
  /-- Query conjunctive ShortConv tap weights for branch `a`. -/
  qWa : Fin d → ℕ → ℝ
  /-- Query conjunctive ShortConv tap weights for branch `b`. -/
  qWb : Fin d → ℕ → ℝ
  /-- Query conjunctive ShortConv tap weights for branch `c`. -/
  qWc : Fin d → ℕ → ℝ
  /-- Query conjunctive ShortConv per-channel bias for branch `a`. -/
  qBa : Fin d → ℝ
  /-- Query conjunctive ShortConv per-channel bias for branch `b`. -/
  qBb : Fin d → ℝ
  /-- Query conjunctive ShortConv per-channel bias for branch `c`. -/
  qBc : Fin d → ℝ
  /-- Query conjunctive ShortConv degree-2 mixing weights. -/
  qM2 : Fin d → ℝ
  /-- Query conjunctive ShortConv degree-3 mixing weights. -/
  qM3 : Fin d → ℝ
  /-- Key conjunctive ShortConv tap weights for branch `a`. -/
  kWa : Fin d → ℕ → ℝ
  /-- Key conjunctive ShortConv tap weights for branch `b`. -/
  kWb : Fin d → ℕ → ℝ
  /-- Key conjunctive ShortConv tap weights for branch `c`. -/
  kWc : Fin d → ℕ → ℝ
  /-- Key conjunctive ShortConv per-channel bias for branch `a`. -/
  kBa : Fin d → ℝ
  /-- Key conjunctive ShortConv per-channel bias for branch `b`. -/
  kBb : Fin d → ℝ
  /-- Key conjunctive ShortConv per-channel bias for branch `c`. -/
  kBc : Fin d → ℝ
  /-- Key conjunctive ShortConv degree-2 mixing weights. -/
  kM2 : Fin d → ℝ
  /-- Key conjunctive ShortConv degree-3 mixing weights. -/
  kM3 : Fin d → ℝ
  /-- Value signed linear ShortConv per-channel tap weights. -/
  vW : Fin d → ℕ → ℝ
  /-- Value signed linear ShortConv per-channel bias. -/
  vB : Fin d → ℝ
  /-- Per-position protected-head mask (`true` freezes state across non-text positions). -/
  protect : Fin N → Bool
  /-- Whether to apply document-segmented lag-1 keys & betas in Delta. -/
  useLag : Bool
  /-- Maximum Delta retention factor `a_max`. -/
  amax : ℝ
  /-- Maximum Delta write rate `β_max`. -/
  βmax : ℝ
  /-- Soft-ball radius `R_ball` for Delta values. -/
  Rball : ℝ
  /-- Delta retention gate linear projection weights. -/
  war : Fin d → ℝ
  /-- Delta write-rate gate linear projection weights. -/
  wbr : Fin d → ℝ
  /-- Delta retention gate bias. -/
  bar : ℝ
  /-- Delta write-rate gate bias. -/
  bbr : ℝ
  /-- Delta RMSNorm stability epsilon. -/
  εDelta : ℝ
  /-- Delta RMSNorm learned channel gain. -/
  dNormGain : Fin d → ℝ
  /-- Pointwise calibrated Delta output gate `CalibratedDeltaGate(x_t)`. -/
  dGate : (Fin d → ℝ) → Fin d → ℝ
  /-- Contextual suffix-copy pointer read-query projection vector. -/
  wr : Fin d → ℝ
  /-- Contextual suffix-copy pointer keep-gate projection vector. -/
  wk : Fin d → ℝ
  /-- Contextual suffix-copy pointer keep-gate bias. -/
  bk : ℝ
  /-- Contextual suffix-copy pointer `(matchLen, rank)` bias table. -/
  Bptr : Fin 3 → Fin 2 → ℝ
  /-- Token-local FFN (RMSNorm + SwiGLU) operator. -/
  ffnFn : (Fin d → ℝ) → Fin d → ℝ

/-- Delta branch helper for `v66FullConcreteMixer` (separate Q/K conjunctive + V signed linear
ShortConvs -> single-pass normDiv/softBall -> optional segmented lag-1 -> protected pre-read
doc-reset Delta -> Delta RMSNorm + CalibratedDeltaGate). -/
noncomputable def v66DeltaBranch {N d : ℕ} (mmMeta : Fin N → EventMeta)
    (cfg : FullMixerV66Config N d)
    (qRaw kRaw vEff x : Fin N → Fin d → ℝ) (t : Fin N) : Fin d → ℝ :=
  let qd : Fin N → Fin d → ℝ := fun s =>
    normDiv (1 / 1000000 : ℝ)
      (segConjConv4ChVec mmMeta cfg.qWa cfg.qWb cfg.qWc cfg.qBa cfg.qBb cfg.qBc cfg.qM2 cfg.qM3 qRaw s)
  let kd : Fin N → Fin d → ℝ := fun s =>
    normDiv (1 / 1000000 : ℝ)
      (segConjConv4ChVec mmMeta cfg.kWa cfg.kWb cfg.kWc cfg.kBa cfg.kBb cfg.kBc cfg.kM2 cfg.kM3 kRaw s)
  let vd : Fin N → Fin d → ℝ := fun s =>
    softBall cfg.Rball (segLinearConv4Vec mmMeta cfg.vW cfg.vB vEff s)
  let dstart := docStartBool mmMeta
  let extQ : ℕ → Fin d → ℝ := fun i => if h : i < N then qd ⟨i, h⟩ else 0
  let extK : ℕ → Fin d → ℝ := fun i => if h : i < N then kd ⟨i, h⟩ else 0
  let extV : ℕ → Fin d → ℝ := fun i => if h : i < N then vd ⟨i, h⟩ else 0
  let extA : ℕ → ℝ := fun i => if h : i < N then
    (protectedEffectiveGates (dstart i) (cfg.protect ⟨i, h⟩) cfg.amax cfg.βmax
      (vecDot cfg.war (x ⟨i, h⟩) + cfg.bar) (vecDot cfg.wbr (x ⟨i, h⟩) + cfg.bbr)).1 else 0
  let extB : ℕ → ℝ := fun i => if h : i < N then
    (protectedEffectiveGates (dstart i) (cfg.protect ⟨i, h⟩) cfg.amax cfg.βmax
      (vecDot cfg.war (x ⟨i, h⟩) + cfg.bar) (vecDot cfg.wbr (x ⟨i, h⟩) + cfg.bbr)).2 else 0
  let dRaw : Fin d → ℝ :=
    if cfg.useLag then
      segmentedDeltaRead dstart 0 extA (segmentedLagBeta dstart extB) extQ (segmentedLagKey dstart extK) extV t.val
    else
      segmentedDeltaRead dstart 0 extA extB extQ extK extV t.val
  let dNormed : Fin d → ℝ := fun i => cfg.dNormGain i * rmsNorm cfg.εDelta dRaw i
  fun i => cfg.dGate (x t) i * dNormed i

private theorem v66DeltaBranch_congr {N d : ℕ} {mmMeta : Fin N → EventMeta} (hs : ValidSchedule mmMeta)
    (cfg : FullMixerV66Config N d)
    {qRaw₁ qRaw₂ kRaw₁ kRaw₂ vEff₁ vEff₂ x₁ x₂ : Fin N → Fin d → ℝ} (t : Fin N)
    (hq_eq : ∀ j, Permits (mmMeta t) (mmMeta j) → qRaw₁ j = qRaw₂ j)
    (hk_eq : ∀ j, Permits (mmMeta t) (mmMeta j) → kRaw₁ j = kRaw₂ j)
    (hv_eq : ∀ j, Permits (mmMeta t) (mmMeta j) → vEff₁ j = vEff₂ j)
    (hx : ∀ j, Permits (mmMeta t) (mmMeta j) → x₁ j = x₂ j) :
    v66DeltaBranch mmMeta cfg qRaw₁ kRaw₁ vEff₁ x₁ t =
      v66DeltaBranch mmMeta cfg qRaw₂ kRaw₂ vEff₂ x₂ t := by
  have hxt : x₁ t = x₂ t := hx t (permits_refl (hs.all_completed t))
  have hqd_eq : ∀ j, Permits (mmMeta t) (mmMeta j) →
      normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta cfg.qWa cfg.qWb cfg.qWc cfg.qBa cfg.qBb cfg.qBc cfg.qM2 cfg.qM3 qRaw₁ j) =
      normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta cfg.qWa cfg.qWb cfg.qWc cfg.qBa cfg.qBb cfg.qBc cfg.qM2 cfg.qM3 qRaw₂ j) := by
    intro j hj; congr 1
    exact segConjConv4ChVec_local hs cfg.qWa cfg.qWb cfg.qWc cfg.qBa cfg.qBb cfg.qBc cfg.qM2 cfg.qM3
      qRaw₁ qRaw₂ j (fun r hr => hq_eq r (permits_trans hj hr))
  have hkd_eq : ∀ j, Permits (mmMeta t) (mmMeta j) →
      normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta cfg.kWa cfg.kWb cfg.kWc cfg.kBa cfg.kBb cfg.kBc cfg.kM2 cfg.kM3 kRaw₁ j) =
      normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta cfg.kWa cfg.kWb cfg.kWc cfg.kBa cfg.kBb cfg.kBc cfg.kM2 cfg.kM3 kRaw₂ j) := by
    intro j hj; congr 1
    exact segConjConv4ChVec_local hs cfg.kWa cfg.kWb cfg.kWc cfg.kBa cfg.kBb cfg.kBc cfg.kM2 cfg.kM3
      kRaw₁ kRaw₂ j (fun r hr => hk_eq r (permits_trans hj hr))
  have hvd_eq : ∀ j, Permits (mmMeta t) (mmMeta j) →
      softBall cfg.Rball (segLinearConv4Vec mmMeta cfg.vW cfg.vB vEff₁ j) =
      softBall cfg.Rball (segLinearConv4Vec mmMeta cfg.vW cfg.vB vEff₂ j) := by
    intro j hj; congr 1
    exact segLinearConv4Vec_local hs cfg.vW cfg.vB vEff₁ vEff₂ j
      (fun r hr => hv_eq r (permits_trans hj hr))
  have hstart : docStartBool mmMeta (docStartIdx mmMeta t) = true := docStartBool_docStartIdx t
  have hle_st : docStartIdx mmMeta t ≤ t.val := docStartIdx_le mmMeta t
  have hperm : ∀ (i : ℕ) (hlo : docStartIdx mmMeta t ≤ i) (hhi : i ≤ t.val),
      Permits (mmMeta t) (mmMeta ⟨i, lt_of_le_of_lt hhi t.isLt⟩) := fun i hlo hhi =>
    validSchedule_docInterval_permits hs t ⟨i, lt_of_le_of_lt hhi t.isLt⟩ hlo (Fin.mk_le_mk.mpr hhi)
  unfold v66DeltaBranch
  dsimp only
  have ha_seg : ∀ i, docStartIdx mmMeta t ≤ i → i ≤ t.val →
      (if h : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (cfg.protect ⟨i, h⟩) cfg.amax cfg.βmax (vecDot cfg.war (x₁ ⟨i, h⟩) + cfg.bar) (vecDot cfg.wbr (x₁ ⟨i, h⟩) + cfg.bbr)).1 else 0) =
      (if h : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (cfg.protect ⟨i, h⟩) cfg.amax cfg.βmax (vecDot cfg.war (x₂ ⟨i, h⟩) + cfg.bar) (vecDot cfg.wbr (x₂ ⟨i, h⟩) + cfg.bbr)).1 else 0) := by
    intro i hlo hhi
    have hiN : i < N := lt_of_le_of_lt hhi t.isLt
    simp only [hiN, ↓reduceDIte, hx ⟨i, hiN⟩ (hperm i hlo hhi)]
  have hb_seg : ∀ i, docStartIdx mmMeta t ≤ i → i ≤ t.val →
      (if h : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (cfg.protect ⟨i, h⟩) cfg.amax cfg.βmax (vecDot cfg.war (x₁ ⟨i, h⟩) + cfg.bar) (vecDot cfg.wbr (x₁ ⟨i, h⟩) + cfg.bbr)).2 else 0) =
      (if h : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (cfg.protect ⟨i, h⟩) cfg.amax cfg.βmax (vecDot cfg.war (x₂ ⟨i, h⟩) + cfg.bar) (vecDot cfg.wbr (x₂ ⟨i, h⟩) + cfg.bbr)).2 else 0) := by
    intro i hlo hhi
    have hiN : i < N := lt_of_le_of_lt hhi t.isLt
    simp only [hiN, ↓reduceDIte, hx ⟨i, hiN⟩ (hperm i hlo hhi)]
  have hq_t :
      (if h : t.val < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta cfg.qWa cfg.qWb cfg.qWc cfg.qBa cfg.qBb cfg.qBc cfg.qM2 cfg.qM3 qRaw₁ ⟨t.val, h⟩) else 0) =
      (if h : t.val < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta cfg.qWa cfg.qWb cfg.qWc cfg.qBa cfg.qBb cfg.qBc cfg.qM2 cfg.qM3 qRaw₂ ⟨t.val, h⟩) else 0) := by
    simp only [t.isLt, ↓reduceDIte]
    exact hqd_eq t (permits_refl (hs.all_completed t))
  have hk_seg : ∀ i, docStartIdx mmMeta t ≤ i → i ≤ t.val →
      (if h : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta cfg.kWa cfg.kWb cfg.kWc cfg.kBa cfg.kBb cfg.kBc cfg.kM2 cfg.kM3 kRaw₁ ⟨i, h⟩) else 0) =
      (if h : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta cfg.kWa cfg.kWb cfg.kWc cfg.kBa cfg.kBb cfg.kBc cfg.kM2 cfg.kM3 kRaw₂ ⟨i, h⟩) else 0) := by
    intro i hlo hhi
    have hiN : i < N := lt_of_le_of_lt hhi t.isLt
    simp only [hiN, ↓reduceDIte]
    exact hkd_eq ⟨i, hiN⟩ (hperm i hlo hhi)
  have hv_seg : ∀ i, docStartIdx mmMeta t ≤ i → i ≤ t.val →
      (if h : i < N then softBall cfg.Rball (segLinearConv4Vec mmMeta cfg.vW cfg.vB vEff₁ ⟨i, h⟩) else 0) =
      (if h : i < N then softBall cfg.Rball (segLinearConv4Vec mmMeta cfg.vW cfg.vB vEff₂ ⟨i, h⟩) else 0) := by
    intro i hlo hhi
    have hiN : i < N := lt_of_le_of_lt hhi t.isLt
    simp only [hiN, ↓reduceDIte]
    exact hvd_eq ⟨i, hiN⟩ (hperm i hlo hhi)
  have hdel_eq :
      (if cfg.useLag then
        segmentedDeltaRead (docStartBool mmMeta) 0
          (fun i => if h : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (cfg.protect ⟨i, h⟩) cfg.amax cfg.βmax (vecDot cfg.war (x₁ ⟨i, h⟩) + cfg.bar) (vecDot cfg.wbr (x₁ ⟨i, h⟩) + cfg.bbr)).1 else 0)
          (segmentedLagBeta (docStartBool mmMeta) (fun i => if h : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (cfg.protect ⟨i, h⟩) cfg.amax cfg.βmax (vecDot cfg.war (x₁ ⟨i, h⟩) + cfg.bar) (vecDot cfg.wbr (x₁ ⟨i, h⟩) + cfg.bbr)).2 else 0))
          (fun i => if h : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta cfg.qWa cfg.qWb cfg.qWc cfg.qBa cfg.qBb cfg.qBc cfg.qM2 cfg.qM3 qRaw₁ ⟨i, h⟩) else 0)
          (segmentedLagKey (docStartBool mmMeta) (fun i => if h : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta cfg.kWa cfg.kWb cfg.kWc cfg.kBa cfg.kBb cfg.kBc cfg.kM2 cfg.kM3 kRaw₁ ⟨i, h⟩) else 0))
          (fun i => if h : i < N then softBall cfg.Rball (segLinearConv4Vec mmMeta cfg.vW cfg.vB vEff₁ ⟨i, h⟩) else 0) t.val
      else
        segmentedDeltaRead (docStartBool mmMeta) 0
          (fun i => if h : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (cfg.protect ⟨i, h⟩) cfg.amax cfg.βmax (vecDot cfg.war (x₁ ⟨i, h⟩) + cfg.bar) (vecDot cfg.wbr (x₁ ⟨i, h⟩) + cfg.bbr)).1 else 0)
          (fun i => if h : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (cfg.protect ⟨i, h⟩) cfg.amax cfg.βmax (vecDot cfg.war (x₁ ⟨i, h⟩) + cfg.bar) (vecDot cfg.wbr (x₁ ⟨i, h⟩) + cfg.bbr)).2 else 0)
          (fun i => if h : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta cfg.qWa cfg.qWb cfg.qWc cfg.qBa cfg.qBb cfg.qBc cfg.qM2 cfg.qM3 qRaw₁ ⟨i, h⟩) else 0)
          (fun i => if h : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta cfg.kWa cfg.kWb cfg.kWc cfg.kBa cfg.kBb cfg.kBc cfg.kM2 cfg.kM3 kRaw₁ ⟨i, h⟩) else 0)
          (fun i => if h : i < N then softBall cfg.Rball (segLinearConv4Vec mmMeta cfg.vW cfg.vB vEff₁ ⟨i, h⟩) else 0) t.val) =
      (if cfg.useLag then
        segmentedDeltaRead (docStartBool mmMeta) 0
          (fun i => if h : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (cfg.protect ⟨i, h⟩) cfg.amax cfg.βmax (vecDot cfg.war (x₂ ⟨i, h⟩) + cfg.bar) (vecDot cfg.wbr (x₂ ⟨i, h⟩) + cfg.bbr)).1 else 0)
          (segmentedLagBeta (docStartBool mmMeta) (fun i => if h : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (cfg.protect ⟨i, h⟩) cfg.amax cfg.βmax (vecDot cfg.war (x₂ ⟨i, h⟩) + cfg.bar) (vecDot cfg.wbr (x₂ ⟨i, h⟩) + cfg.bbr)).2 else 0))
          (fun i => if h : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta cfg.qWa cfg.qWb cfg.qWc cfg.qBa cfg.qBb cfg.qBc cfg.qM2 cfg.qM3 qRaw₂ ⟨i, h⟩) else 0)
          (segmentedLagKey (docStartBool mmMeta) (fun i => if h : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta cfg.kWa cfg.kWb cfg.kWc cfg.kBa cfg.kBb cfg.kBc cfg.kM2 cfg.kM3 kRaw₂ ⟨i, h⟩) else 0))
          (fun i => if h : i < N then softBall cfg.Rball (segLinearConv4Vec mmMeta cfg.vW cfg.vB vEff₂ ⟨i, h⟩) else 0) t.val
      else
        segmentedDeltaRead (docStartBool mmMeta) 0
          (fun i => if h : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (cfg.protect ⟨i, h⟩) cfg.amax cfg.βmax (vecDot cfg.war (x₂ ⟨i, h⟩) + cfg.bar) (vecDot cfg.wbr (x₂ ⟨i, h⟩) + cfg.bbr)).1 else 0)
          (fun i => if h : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (cfg.protect ⟨i, h⟩) cfg.amax cfg.βmax (vecDot cfg.war (x₂ ⟨i, h⟩) + cfg.bar) (vecDot cfg.wbr (x₂ ⟨i, h⟩) + cfg.bbr)).2 else 0)
          (fun i => if h : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta cfg.qWa cfg.qWb cfg.qWc cfg.qBa cfg.qBb cfg.qBc cfg.qM2 cfg.qM3 qRaw₂ ⟨i, h⟩) else 0)
          (fun i => if h : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta cfg.kWa cfg.kWb cfg.kWc cfg.kBa cfg.kBb cfg.kBc cfg.kM2 cfg.kM3 kRaw₂ ⟨i, h⟩) else 0)
          (fun i => if h : i < N then softBall cfg.Rball (segLinearConv4Vec mmMeta cfg.vW cfg.vB vEff₂ ⟨i, h⟩) else 0) t.val) := by
    split_ifs
    · refine segmentedDelta_congr_from_reset (docStartBool mmMeta) 0 hstart hle_st ha_seg ?_ hq_t ?_ hv_seg
      · intro i hlo hhi
        cases i with
        | zero => rfl
        | succ m =>
          unfold segmentedLagBeta; dsimp only
          by_cases hr : docStartBool mmMeta (m + 1) = true
          · simp only [hr, ↓reduceIte]
          · simp only [hr]
            exact hb_seg (m + 1) hlo hhi
      · intro i hlo hhi
        cases i with
        | zero => rfl
        | succ m =>
          unfold segmentedLagKey; dsimp only
          by_cases hr : docStartBool mmMeta (m + 1) = true
          · simp only [hr, ↓reduceIte]
          · simp only [hr]
            have hm_ge : docStartIdx mmMeta t ≤ m := by
              by_contra hlt
              have hm_eq : m + 1 = docStartIdx mmMeta t := by omega
              rw [hm_eq] at hr
              exact hr hstart
            exact hk_seg m hm_ge (by omega)
    · exact segmentedDelta_congr_from_reset (docStartBool mmMeta) 0 hstart hle_st ha_seg hb_seg hq_t hk_seg hv_seg
  funext i
  rw [hxt, hdel_eq]

/-- **Full 6-Branch Executable `MixerV66` (`models_chord_v66.py:910–984`, closes Astra R3 §4.3):**
Combines ALL six branches of `MixerV66`:
  1. `wqkv` + optional continuous value-residual `v0` blend,
  2. Document & completed-event masked W-token causal Window attention WITH RoPE,
  3. Separate per-channel Q/K conjunctive ShortConvs + V signed linear ShortConv + single-pass
     `normDiv`/`softBall` + optional segmented lag-1 + protected pre-read doc-reset Delta,
  4. Delta RMSNorm + pointwise `CalibratedDeltaGate`,
  5. Typed contextual `SuffixCopyPointer` (`v66MixerPointer`),
  6. Output projection `Wo`! -/
noncomputable def v66FullConcreteMixer {N d : ℕ} (mmMeta : Fin N → EventMeta)
    (cfg : FullMixerV66Config N d) (lexical : ℕ → LexToken)
    (v0 : Fin N → Fin d → ℝ) (x : Fin N → Fin d → ℝ) (t : Fin N) : Fin d → ℝ :=
  let qRaw : Fin N → Fin d → ℝ := fun s i => ∑ c : Fin d, cfg.Wq i c * x s c
  let kRaw : Fin N → Fin d → ℝ := fun s i => ∑ c : Fin d, cfg.Wk i c * x s c
  let vRaw : Fin N → Fin d → ℝ := fun s i => ∑ c : Fin d, cfg.Wv i c * x s c
  let vEff : Fin N → Fin d → ℝ := fun s =>
    if cfg.useV0 then fun i => (1 - cfg.v0Lam) * vRaw s i + cfg.v0Lam * v0 s i else vRaw s
  let winOut : Fin d → ℝ :=
    docMaskedWindowVecRead mmMeta cfg.window cfg.ropeQ cfg.ropeK cfg.nullKey cfg.winScale qRaw kRaw vEff t
  let dGated : Fin d → ℝ := v66DeltaBranch mmMeta cfg qRaw kRaw vEff x t
  let extH : ℕ → Fin d → ℝ := fun i => if h : i < N then x ⟨i, h⟩ else 0
  let ptrOut : Fin d → ℝ :=
    v66MixerPointer cfg.wr cfg.Bptr lexical extH (fun i => sigmoid (vecDot cfg.wk (extH i) + cfg.bk)) t.val
  let mixed : Fin d → ℝ := vecAdd (vecAdd winOut dGated) ptrOut
  fun i => ∑ c : Fin d, cfg.Wo i c * mixed c

/-- Joint congruence of `v66MixerPointer` under varying `(lex, x)` (`P0-1`, `P0-4`). -/
private theorem v66MixerPointer_joint_congr {N d : ℕ} {mmMeta : Fin N → EventMeta}
    (hs : ValidSchedule mmMeta)
    {lex₁ lex₂ : ℕ → LexToken}
    (hdoc₁ : ∀ i : Fin N, (lex₁ i.val).doc = (mmMeta i).doc)
    (hdoc₂ : ∀ i : Fin N, (lex₂ i.val).doc = (mmMeta i).doc)
    (wr wk : Fin d → ℝ) (bk : ℝ) (Bptr : Fin 3 → Fin 2 → ℝ)
    {x₁ x₂ : Fin N → Fin d → ℝ} (t : Fin N)
    (hlex : ∀ j : Fin N, Permits (mmMeta t) (mmMeta j) → lex₁ j.val = lex₂ j.val)
    (hx : ∀ j : Fin N, Permits (mmMeta t) (mmMeta j) → x₁ j = x₂ j) :
    v66MixerPointer wr Bptr lex₁ (fun i => if h : i < N then x₁ ⟨i, h⟩ else 0)
      (fun i => sigmoid (vecDot wk (if h : i < N then x₁ ⟨i, h⟩ else 0) + bk)) t.val =
    v66MixerPointer wr Bptr lex₂ (fun i => if h : i < N then x₂ ⟨i, h⟩ else 0)
      (fun i => sigmoid (vecDot wk (if h : i < N then x₂ ⟨i, h⟩ else 0) + bk)) t.val := by
  -- Step 1: switch x₁ -> x₂ under fixed lex₁ via proven `v66MixerPointer_local`
  have hx_eq := v66MixerPointer_local hs lex₁ hdoc₁ wr wk bk Bptr x₁ x₂ t hx
  dsimp only at hx_eq
  rw [hx_eq]
  -- Step 2: switch lex₁ -> lex₂ under fixed x₂
  set extH : ℕ → Fin d → ℝ := fun i => if h : i < N then x₂ ⟨i, h⟩ else 0
  set keep2 : ℕ → ℝ := fun i => sigmoid (vecDot wk (extH i) + bk)
  have hplan_eq : typedSuffixSpec lex₁ t.val = typedSuffixSpec lex₂ t.val :=
    typedSuffixSpec_aligned_local hs hdoc₁ hdoc₂ t hlex
  have hsame : ∀ {i : ℕ} (hiN : i < N), i ≤ t.val →
      ((lex₁ i).doc = (lex₁ t.val).doc ↔ (lex₂ i).doc = (lex₂ t.val).doc) ∧
      ((lex₁ i).doc = (lex₁ t.val).doc → lex₁ i = lex₂ i) := by
    intro i hiN hle
    have hd1 : (lex₁ i).doc = (mmMeta ⟨i, hiN⟩).doc := hdoc₁ ⟨i, hiN⟩
    have hd2 : (lex₂ i).doc = (mmMeta ⟨i, hiN⟩).doc := hdoc₂ ⟨i, hiN⟩
    have hdt1 : (lex₁ t.val).doc = (mmMeta t).doc := hdoc₁ t
    have hdt2 : (lex₂ t.val).doc = (mmMeta t).doc := hdoc₂ t
    refine ⟨by rw [hd1, hd2, hdt1, hdt2], fun hdeq => ?_⟩
    have hdm : (mmMeta ⟨i, hiN⟩).doc = (mmMeta t).doc := by rw [← hd1, ← hdt1]; exact hdeq
    exact hlex ⟨i, hiN⟩ ⟨hdm, hs.doc_event_mono ⟨i, hiN⟩ t (Fin.mk_le_mk.mpr hle) hdm, hs.all_completed _⟩
  have hmem_plan : ∀ c : SuffixCandidate,
      (typedSuffixSpec lex₁ t.val).1 = some c ∨ (typedSuffixSpec lex₁ t.val).2 = some c →
      c ∈ typedSpecCandidates lex₁ t.val := by
    have htop := typedSuffixSpec_isTop2 lex₁ t.val
    rcases hp : typedSuffixSpec lex₁ t.val with ⟨o1, o2⟩
    rw [hp] at htop
    intro c hc
    cases o1 with
    | none => cases o2 with | none => rcases hc with h | h <;> cases h | some _ => exact False.elim htop
    | some a => cases o2 with
      | none => rcases hc with h | h <;> cases h; exact htop.1
      | some b =>
        rcases hc with h | h <;> cases h
        · exact htop.1
        · exact htop.2.1
  have hcand_info : ∀ c ∈ typedSpecCandidates lex₁ t.val,
      c.slot < t.val ∧ (lex₁ c.slot).doc = (lex₁ t.val).doc := by
    intro c hc
    unfold typedSpecCandidates at hc
    split_ifs at hc with ht
    · rw [List.mem_filterMap] at hc
      rcases hc with ⟨j, hj, hsome⟩
      have hjlt := List.mem_range.mp hj
      dsimp only at hsome
      split_ifs at hsome with hcond
      · injection hsome with hceq; subst hceq
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
        exact ⟨by dsimp only; omega, hcond.1.2⟩
    · cases hc
  have hctx_eq : ∀ c ∈ typedSpecCandidates lex₁ t.val,
      typedContextValid lex₁ t.val c = typedContextValid lex₂ t.val c := by
    intro c hc
    have hlt := (hcand_info c hc).1
    unfold typedContextValid
    apply Bool.eq_iff_iff.mpr
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    constructor
    · rintro ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩
      have hq := (hsame (by omega : t.val - c.matchLen < N) (by omega)).2 h5
      have hs' := (hsame (by omega : c.slot - 1 - c.matchLen < N) (by omega)).2 h6
      have ht := (hsame t.isLt le_rfl).2 rfl
      rw [← hq, ← hs', ← ht]; exact ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩
    · rintro ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩
      have h5' := (hsame (by omega : t.val - c.matchLen < N) (by omega)).1.mpr h5
      have h6' := (hsame (by omega : c.slot - 1 - c.matchLen < N) (by omega)).1.mpr h6
      have hq := (hsame (by omega : t.val - c.matchLen < N) (by omega)).2 h5'
      have hs' := (hsame (by omega : c.slot - 1 - c.matchLen < N) (by omega)).2 h6'
      have ht := (hsame t.isLt le_rfl).2 rfl
      rw [hq, hs', ht]; exact ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩
  have herase_eq : ∀ c ∈ typedSpecCandidates lex₁ t.val,
      frozenLexEraseWeight (fun i => (lex₁ i).isLex) keep2 c.slot t.val =
      frozenLexEraseWeight (fun i => (lex₂ i).isLex) keep2 c.slot t.val := by
    intro c hc
    have hinfo := hcand_info c hc
    unfold frozenLexEraseWeight
    congr 3
    refine Finset.sum_congr rfl (fun i hi => ?_)
    have hsi := Finset.mem_Ioc.mp hi
    have hiN : i < N := by omega
    have hcsN : c.slot < N := by omega
    have hdoc_s : (mmMeta ⟨c.slot, hcsN⟩).doc = (mmMeta t).doc := by
      rw [← hdoc₁ ⟨c.slot, hcsN⟩, ← hdoc₁ t]; exact hinfo.2
    have hdoc_i : (mmMeta ⟨i, hiN⟩).doc = (mmMeta t).doc :=
      (hs.doc_contiguous ⟨c.slot, hcsN⟩ ⟨i, hiN⟩ t
        (Fin.mk_le_mk.mpr (le_of_lt hsi.1)) (Fin.mk_le_mk.mpr hsi.2) hdoc_s).trans hdoc_s
    have hi_eq := (hsame hiN hsi.2).2 (by rw [hdoc₁ ⟨i, hiN⟩, hdoc₁ t, hdoc_i])
    simp [frozenLexLogStep, hi_eq]
  unfold v66MixerPointer v66SlotWeights
  rw [← hplan_eq]
  rcases hplan : typedSuffixSpec lex₁ t.val with ⟨o1, o2⟩
  cases o1 with
  | none => rfl
  | some c1 =>
    have hc1 := hmem_plan c1 (Or.inl (congrArg Prod.fst hplan))
    cases o2 with
    | none =>
      dsimp only
      unfold v66ContextualScore
      rw [hctx_eq c1 hc1, herase_eq c1 hc1]
    | some c2 =>
      have hc2 := hmem_plan c2 (Or.inr (congrArg Prod.snd hplan))
      dsimp only
      unfold v66ContextualScore
      rw [hctx_eq c1 hc1, hctx_eq c2 hc2, herase_eq c1 hc1, herase_eq c2 hc2]

/-- **Joint Locality of Full 6-Branch `v66FullConcreteMixer` in `(x, v0, lexical)` (`P0-1`, R3 §4.3):**
Under `ValidSchedule mmMeta`, if `(x₁, v0₁, lex₁)` and `(x₂, v0₂, lex₂)` agree on all positions
permitted by `mmMeta t`, then `v66FullConcreteMixer` produces the EXACT same output at `t`! -/
theorem v66FullConcreteMixer_congr {N d : ℕ} {mmMeta : Fin N → EventMeta} (hs : ValidSchedule mmMeta)
    (cfg : FullMixerV66Config N d)
    {lex₁ lex₂ : ℕ → LexToken}
    (hdoc₁ : ∀ i : Fin N, (lex₁ i.val).doc = (mmMeta i).doc)
    (hdoc₂ : ∀ i : Fin N, (lex₂ i.val).doc = (mmMeta i).doc)
    {v0₁ v0₂ x₁ x₂ : Fin N → Fin d → ℝ} (t : Fin N)
    (hagree : ∀ j : Fin N, Permits (mmMeta t) (mmMeta j) →
      x₁ j = x₂ j ∧ v0₁ j = v0₂ j ∧ lex₁ j.val = lex₂ j.val) :
    v66FullConcreteMixer mmMeta cfg lex₁ v0₁ x₁ t =
      v66FullConcreteMixer mmMeta cfg lex₂ v0₂ x₂ t := by
  have hx : ∀ j : Fin N, Permits (mmMeta t) (mmMeta j) → x₁ j = x₂ j := fun j hj => (hagree j hj).1
  have hv0 : ∀ j : Fin N, Permits (mmMeta t) (mmMeta j) → v0₁ j = v0₂ j := fun j hj => (hagree j hj).2.1
  have hlex : ∀ j : Fin N, Permits (mmMeta t) (mmMeta j) → lex₁ j.val = lex₂ j.val := fun j hj => (hagree j hj).2.2
  unfold v66FullConcreteMixer
  dsimp only
  have hq_eq : ∀ j, Permits (mmMeta t) (mmMeta j) →
      (fun i => ∑ c : Fin d, cfg.Wq i c * x₁ j c) = (fun i => ∑ c : Fin d, cfg.Wq i c * x₂ j c) := by
    intro j hj; funext i; rw [hx j hj]
  have hk_eq : ∀ j, Permits (mmMeta t) (mmMeta j) →
      (fun i => ∑ c : Fin d, cfg.Wk i c * x₁ j c) = (fun i => ∑ c : Fin d, cfg.Wk i c * x₂ j c) := by
    intro j hj; funext i; rw [hx j hj]
  have hv_eq : ∀ j, Permits (mmMeta t) (mmMeta j) →
      (if cfg.useV0 then fun i => (1 - cfg.v0Lam) * (∑ c : Fin d, cfg.Wv i c * x₁ j c) + cfg.v0Lam * v0₁ j i
       else fun i => ∑ c : Fin d, cfg.Wv i c * x₁ j c) =
      (if cfg.useV0 then fun i => (1 - cfg.v0Lam) * (∑ c : Fin d, cfg.Wv i c * x₂ j c) + cfg.v0Lam * v0₂ j i
       else fun i => ∑ c : Fin d, cfg.Wv i c * x₂ j c) := by
    intro j hj; rw [hx j hj, hv0 j hj]
  have hwin := docMaskedWindowVecRead_congr (m := mmMeta)
    (q₁ := fun s i => ∑ c : Fin d, cfg.Wq i c * x₁ s c)
    (q₂ := fun s i => ∑ c : Fin d, cfg.Wq i c * x₂ s c)
    (k₁ := fun s i => ∑ c : Fin d, cfg.Wk i c * x₁ s c)
    (k₂ := fun s i => ∑ c : Fin d, cfg.Wk i c * x₂ s c)
    (v₁ := fun s => if cfg.useV0 then fun i => (1 - cfg.v0Lam) * (∑ c : Fin d, cfg.Wv i c * x₁ s c) + cfg.v0Lam * v0₁ s i
      else fun i => ∑ c : Fin d, cfg.Wv i c * x₁ s c)
    (v₂ := fun s => if cfg.useV0 then fun i => (1 - cfg.v0Lam) * (∑ c : Fin d, cfg.Wv i c * x₂ s c) + cfg.v0Lam * v0₂ s i
      else fun i => ∑ c : Fin d, cfg.Wv i c * x₂ s c)
    cfg.window cfg.ropeQ cfg.ropeK cfg.nullKey cfg.winScale t
    (hq_eq t (permits_refl (hs.all_completed t)))
    (fun j hj => ⟨hk_eq j hj, hv_eq j hj⟩)
  have hdel := v66DeltaBranch_congr hs cfg t hq_eq hk_eq hv_eq hx
  have hptr := v66MixerPointer_joint_congr hs hdoc₁ hdoc₂ cfg.wr cfg.wk cfg.bk cfg.Bptr t hlex hx
  funext i
  rw [hwin, hdel, hptr]

/-- Helper advancing a depth-`L` stack of concrete `(FullMixerV66Config)` layers cleanly via `packedAdvance`. -/
private noncomputable def fullPreparedFlatLayers {Nraw N d : ℕ}
    (mmMeta : Fin N → EventMeta) (srcOf : Fin N → Fin Nraw)
    (stemEnc : (Fin Nraw → ℝ) → Fin N → Fin d → ℝ)
    (εAnc : ℝ) (gAnc : Fin d → ℝ) (Wv0 : Fin d → Fin d → ℝ)
    (dequantOne : (Fin d → BitVec 64) → Fin d → ℝ)
    (layerConfigs : List (FullMixerV66Config N d))
    (rawFeat : Fin Nraw → ℝ) (rawTok : Fin Nraw → ℕ) :
    List (SeqShearLayer (Fin (N * d) → BitVec 64)) :=
  let lex := deriveLexical mmMeta srcOf rawTok
  let v0 := pointwiseAnchor εAnc gAnc Wv0 (stemEnc rawFeat)
  layerConfigs.map (fun cfg =>
    { F := fun r => flattenRail (fun t c =>
          checkedRoundQ30 (v66FullConcreteMixer mmMeta cfg lex v0
            (fun s => dequantOne (unflattenRail r s)) t c))
      G := fun r => flattenRail (fun t c =>
          checkedRoundQ30 (cfg.ffnFn (dequantOne (unflattenRail r t)) c)) })

/-- Helper extracting the decoded terminal rail mean from `fullPreparedFlatLayers`. -/
private noncomputable def fullPreparedRailMean {Nraw N d : ℕ}
    (mmMeta : Fin N → EventMeta) (srcOf : Fin N → Fin Nraw)
    (stemEnc : (Fin Nraw → ℝ) → Fin N → Fin d → ℝ)
    (εAnc : ℝ) (gAnc : Fin d → ℝ) (Wv0 : Fin d → Fin d → ℝ)
    (startIdx : ℕ) (dequantOne : (Fin d → BitVec 64) → Fin d → ℝ)
    (layerConfigs : List (FullMixerV66Config N d))
    (dequantAvg : ((Fin d → BitVec 64) × (Fin d → BitVec 64)) → Fin d → ℝ)
    (rawFeat : Fin Nraw → ℝ) (rawTok : Fin Nraw → ℕ) (t : Fin N) : Fin d → ℝ :=
  let x0q := quantizeQ30Stream checkedRoundQ30 (stemEnc rawFeat)
  let stEnd := packedAdvance startIdx
    (fullPreparedFlatLayers mmMeta srcOf stemEnc εAnc gAnc Wv0 dequantOne layerConfigs rawFeat rawTok)
    (checkedPackInitial x0q x0q)
  let uv := unpackRailState stEnd
  dequantAvg (unflattenRail uv.1 t, unflattenRail uv.2 t)

/-- **Full Prepared End-to-End Multimodal Chord v6.6 Causality, Reversibility, & Paging Certificate
(`P0-1`, `P0-2`, `P0-4`, `P0-8`, `P0-9`, closes Astra R3 §4.1, §4.2, & §4.3 completely!):**
Takes observed raw multimodal streams `(rawFeat, rawTok)` directly through `prepareMultimodalStream`
(with `EventAligned mi mmMeta srcOf` preventing shifted schedules, `pointwiseAnchor` preventing
future-peeking value anchors, and `deriveLexical` deriving lexical tokens & routes directly from
the raw input rather than fixing them as a parameter!), runs a depth-`L` checked Q30 reversible
stack of full 6-branch `v66FullConcreteMixer` + token-local FFN layers (including RoPE Window,
`v0` anchor blend, separate per-channel Q/K conjunctive & V signed linear ShortConvs, optional lag,
protected pre-read doc-reset Delta, Delta RMSNorm + `CalibratedDeltaGate`, typed pointer, `Wo`, and
`checkedRoundQ30`), and evaluates external joint fine+rail `concreteJointSemanticRead` +
`terminalFusedLogits` + `v66DeepBonus`!
Proves simultaneously:
  (a) **End-to-end joint observable-logit causality** from `(rawFeat, rawTok)` to vocab logits,
  (b) **Bit-exact packed Q30 reversibility** of the full depth-`L` stack, AND
  (c) **Computable per-head Euclidean paging error certificate** over joint rail + fine memory! -/
theorem v66_full_prepared_multimodal_causal_and_reversible
    {Nraw N d dF V K dK dMem : ℕ} {F P : Type*} [Fintype F]
    [LinearOrder P] [DecidableEq P]
    {mi : Fin Nraw → EventMeta} {mmMeta : Fin N → EventMeta} {mFine : F → EventMeta}
    {srcOf : Fin N → Fin Nraw}
    (halign : EventAligned mi mmMeta srcOf)
    (_hmi : ValidSchedule mi) (hsched : ValidSchedule mmMeta)
    (stemEnc : (Fin Nraw → ℝ) → Fin N → Fin d → ℝ)
    (hstemSpan : ∀ x y j,
      (∀ i, (mi i).doc = (mmMeta j).doc ∧ (mi i).event = (mmMeta j).event ∧
            (mi i).span = (mmMeta j).span ∧ (mi i).completed = true → x i = y i) →
      stemEnc x j = stemEnc y j)
    (fineEnc : (Fin Nraw → ℝ) → F → Fin dF → ℝ)
    (hfineSpan : ∀ x y f,
      (∀ i, (mi i).doc = (mFine f).doc ∧ (mi i).event = (mFine f).event ∧
            (mi i).span = (mFine f).span ∧ (mi i).completed = true → x i = y i) →
      fineEnc x f = fineEnc y f)
    -- Pointwise value-residual anchor parameters
    (εAnc : ℝ) (gAnc : Fin d → ℝ) (Wv0 : Fin d → Fin d → ℝ)
    -- Depth-`L` full 6-branch mixer + FFN configs & Q30 decoding
    (startIdx : ℕ)
    (dequantOne : (Fin d → BitVec 64) → Fin d → ℝ)
    (layerConfigs : List (FullMixerV66Config N d))
    -- Terminal head parameters
    (W_head : Fin V → Fin d → ℝ)
    (dequantAvg : ((Fin d → BitVec 64) × (Fin d → BitVec 64)) → Fin d → ℝ)
    (bucketOf : Sum (Fin N) F → P) (kBudget : ℕ)
    (uFn τFn : Fin K → (Fin d → ℝ) → ℝ)
    (qProj : Fin K → (Fin d → ℝ) → Fin dK → ℝ)
    (ωRail : Fin K → (Fin d → ℝ) → ℝ) (ωFine : Fin K → (Fin dF → ℝ) → ℝ)
    (kRail : Fin K → (Fin d → ℝ) → Fin dK → ℝ) (kFine : Fin K → (Fin dF → ℝ) → Fin dK → ℝ)
    (vRail : Fin K → (Fin d → ℝ) → Fin dMem → ℝ) (vFine : Fin K → (Fin dF → ℝ) → Fin dMem → ℝ)
    (M : ℝ) (hM : 0 ≤ M)
    (huPos : ∀ head h, 0 < uFn head h)
    (hτNN : ∀ head h, 0 ≤ τFn head h)
    (hωRPos : ∀ head h, 0 < ωRail head h) (hωFPos : ∀ head f, 0 < ωFine head f)
    (hvRBound : ∀ head h, normSq (vRail head h) ≤ M ^ 2)
    (hvFBound : ∀ head f, normSq (vFine head f) ≤ M ^ 2)
    (fusion : (Fin d → ℝ) → (Fin K → Fin dMem → ℝ) → Fin d → ℝ)
    (wrTerm wkTerm : Fin d → ℝ) (bkTerm : ℝ) (BTerm : Fin 3 → Fin 2 → ℝ) (γTerm : ℝ) :
    let railMean := fullPreparedRailMean mmMeta srcOf stemEnc εAnc gAnc Wv0 startIdx dequantOne layerConfigs dequantAvg
    let semReads := fun (rawFeat : Fin Nraw → ℝ) (rawTok : Fin Nraw → ℕ) (t : Fin N) (head : Fin K) =>
      concreteJointSemanticRead mmMeta mFine (fun rf => railMean rf rawTok) fineEnc bucketOf kBudget
        (uFn head) (τFn head) (qProj head) (ωRail head) (ωFine head)
        (kRail head) (kFine head) (vRail head) (vFine head) rawFeat t
    let observableLogits := fun (rawFeat : Fin Nraw → ℝ) (rawTok : Fin Nraw → ℕ) (t : Fin N) =>
      let H := railMean rawFeat rawTok
      let lex := deriveLexical mmMeta srcOf rawTok
      let extH : ℕ → Fin d → ℝ := fun i => if h : i < N then H ⟨i, h⟩ else 0
      let lexB : Fin V → ℝ := v66DeepBonus wrTerm BTerm γTerm lex extH
        (fun i => sigmoid (vecDot wkTerm (extH i) + bkTerm)) t.val
      terminalFusedLogits W_head (H t) (semReads rawFeat rawTok t) fusion lexB
    -- (a) End-to-end joint observable-logit causality in BOTH raw features AND raw tokens!
    (∀ (rawFeat₁ rawFeat₂ : Fin Nraw → ℝ) (rawTok₁ rawTok₂ : Fin Nraw → ℕ) (t : Fin N),
      (∀ r : Fin Nraw, Permits (mmMeta t) (mi r) → rawFeat₁ r = rawFeat₂ r ∧ rawTok₁ r = rawTok₂ r) →
      observableLogits rawFeat₁ rawTok₁ t = observableLogits rawFeat₂ rawTok₂ t) ∧
    -- (b) Bit-exact packed Q30 reversibility for ANY prepared stream
    (∀ (rawFeat : Fin Nraw → ℝ) (rawTok : Fin Nraw → ℕ),
      let x0q := quantizeQ30Stream checkedRoundQ30 (stemEnc rawFeat)
      let fl := fullPreparedFlatLayers mmMeta srcOf stemEnc εAnc gAnc Wv0 dequantOne layerConfigs rawFeat rawTok
      unpackRailState (packedInvert startIdx fl
        (packedAdvance startIdx fl (checkedPackInitial x0q x0q))) = (x0q, x0q)) ∧
    -- (c) Computable Euclidean paging error certificate on every head & position
    (∀ (rawFeat : Fin Nraw → ℝ) (rawTok : Fin Nraw → ℕ) (t : Fin N) (head : Fin K),
      let R := visibleJointRecords mmMeta mFine t
      let ht := railMean rawFeat rawTok t
      let ω : Sum (Fin N) F → ℝ :=
        Sum.elim (fun i => ωRail head (railMean rawFeat rawTok i)) (fun f => ωFine head (fineEnc rawFeat f))
      let k : Sum (Fin N) F → Fin dK → ℝ :=
        Sum.elim (fun i => kRail head (railMean rawFeat rawTok i)) (fun f => kFine head (fineEnc rawFeat f))
      let v : Sum (Fin N) F → Fin dMem → ℝ :=
        Sum.elim (fun i => vRail head (railMean rawFeat rawTok i)) (fun f => vFine head (fineEnc rawFeat f))
      let pages := visiblePageIds R bucketOf
      let pageOf := buildVisiblePageOf R bucketOf ω k v
      let opened := selectTopPages (fun c => pageScoreHi (τFn head ht) (qProj head ht) (pageOf c)) kBudget pages
      normSq (vecSub (semReads rawFeat rawTok t head)
        (visibleDenseRetrieval R (uFn head ht) ω (fun j => τFn head ht * vecDot (qProj head ht) (k j)) v)) ≤
      min (4 * M ^ 2)
        ((2 * M * pagedTailUncertainty pages opened pageOf (τFn head ht) (qProj head ht) /
          pagedZLowerBound pages opened pageOf (uFn head ht) (τFn head ht) (qProj head ht) ω k) ^ 2)) := by
  dsimp only
  have hstem : LocalOp mi mmMeta stemEnc := completedSpanEncoder_local stemEnc hstemSpan
  have hfine : LocalOp mi mFine fineEnc := completedSpanEncoder_local fineEnc hfineSpan
  have hdoc_lex : ∀ (rt : Fin Nraw → ℕ) (j : Fin N), (deriveLexical mmMeta srcOf rt j.val).doc = (mmMeta j).doc := by
    intro rt j; unfold deriveLexical; simp only [j.isLt, ↓reduceDIte]; split_ifs <;> rfl
  -- Joint causality of `seqShearForward` over `fullPreparedFlatLayers` by induction on `layerConfigs`!
  have hstack_eq : ∀ (cfgs : List (FullMixerV66Config N d)) (sIdx : ℕ)
      (rf₁ rf₂ : Fin Nraw → ℝ) (rt₁ rt₂ : Fin Nraw → ℕ)
      (u₁ v₁ u₂ v₂ : Fin (N * d) → BitVec 64) (t : Fin N),
      (∀ r : Fin Nraw, Permits (mmMeta t) (mi r) → rf₁ r = rf₂ r ∧ rt₁ r = rt₂ r) →
      (∀ j : Fin N, Permits (mmMeta t) (mmMeta j) →
        unflattenRail u₁ j = unflattenRail u₂ j ∧ unflattenRail v₁ j = unflattenRail v₂ j) →
      let p₁ := seqShearForward sIdx
        (fullPreparedFlatLayers mmMeta srcOf stemEnc εAnc gAnc Wv0 dequantOne cfgs rf₁ rt₁) (u₁, v₁)
      let p₂ := seqShearForward sIdx
        (fullPreparedFlatLayers mmMeta srcOf stemEnc εAnc gAnc Wv0 dequantOne cfgs rf₂ rt₂) (u₂, v₂)
      unflattenRail p₁.1 t = unflattenRail p₂.1 t ∧ unflattenRail p₁.2 t = unflattenRail p₂.2 t := by
    intro cfgs
    induction cfgs with
    | nil =>
      intro sIdx rf₁ rf₂ rt₁ rt₂ u₁ v₁ u₂ v₂ t _ huv
      exact huv t (permits_refl (hsched.all_completed t))
    | cons cfg rest ih =>
      intro sIdx rf₁ rf₂ rt₁ rt₂ u₁ v₁ u₂ v₂ t hraw huv
      let fl1 := fullPreparedFlatLayers mmMeta srcOf stemEnc εAnc gAnc Wv0 dequantOne (cfg :: rest) rf₁ rt₁
      let fl2 := fullPreparedFlatLayers mmMeta srcOf stemEnc εAnc gAnc Wv0 dequantOne (cfg :: rest) rf₂ rt₂
      let L1 : SeqShearLayer (Fin (N * d) → BitVec 64) :=
        { F := fun r => flattenRail (fun q c =>
            checkedRoundQ30 (v66FullConcreteMixer mmMeta cfg (deriveLexical mmMeta srcOf rt₁)
              (pointwiseAnchor εAnc gAnc Wv0 (stemEnc rf₁))
              (fun s => dequantOne (unflattenRail r s)) q c))
          G := fun r => flattenRail (fun q c =>
            checkedRoundQ30 (cfg.ffnFn (dequantOne (unflattenRail r q)) c)) }
      let L2 : SeqShearLayer (Fin (N * d) → BitVec 64) :=
        { F := fun r => flattenRail (fun q c =>
            checkedRoundQ30 (v66FullConcreteMixer mmMeta cfg (deriveLexical mmMeta srcOf rt₂)
              (pointwiseAnchor εAnc gAnc Wv0 (stemEnc rf₂))
              (fun s => dequantOne (unflattenRail r s)) q c))
          G := fun r => flattenRail (fun q c =>
            checkedRoundQ30 (cfg.ffnFn (dequantOne (unflattenRail r q)) c)) }
      have hF_congr : ∀ (a₁ a₂ : Fin (N * d) → BitVec 64) (q : Fin N),
          Permits (mmMeta t) (mmMeta q) →
          (∀ k, Permits (mmMeta q) (mmMeta k) → unflattenRail a₁ k = unflattenRail a₂ k) →
          unflattenRail (L1.F a₁) q = unflattenRail (L2.F a₂) q := by
        intro a₁ a₂ q hq ha
        dsimp only [L1, L2]
        rw [unflatten_flattenRail, unflatten_flattenRail]
        funext c; congr 1
        have hprep_q := (prepareMultimodalStream_local _hmi halign hsched stemEnc hstem εAnc gAnc Wv0 q
          (fun r hr => hraw r (permits_trans hq hr))).1
        exact congrFun (v66FullConcreteMixer_congr hsched cfg (hdoc_lex rt₁) (hdoc_lex rt₂) q
          (fun k hk => ⟨congrArg dequantOne (ha k hk), (hprep_q k hk).2.1, (hprep_q k hk).2.2.2⟩)) c
      have hG_congr : ∀ (a₁ a₂ : Fin (N * d) → BitVec 64) (q : Fin N),
          unflattenRail a₁ q = unflattenRail a₂ q →
          unflattenRail (L1.G a₁) q = unflattenRail (L2.G a₂) q := by
        intro a₁ a₂ q ha
        dsimp only [L1, L2]
        rw [unflatten_flattenRail, unflatten_flattenRail]
        funext c; rw [ha]
      have step_loc : ∀ j : Fin N, Permits (mmMeta t) (mmMeta j) →
          let p₁ := seqShearStepFwd sIdx L1 (u₁, v₁)
          let p₂ := seqShearStepFwd sIdx L2 (u₂, v₂)
          unflattenRail p₁.1 j = unflattenRail p₂.1 j ∧ unflattenRail p₁.2 j = unflattenRail p₂.2 j := by
        intro j hj
        have hadd : ∀ (a b : Fin (N * d) → BitVec 64) (q : Fin N) (c : Fin d),
            unflattenRail (a + b) q c = unflattenRail a q c + unflattenRail b q c := fun _ _ _ _ => rfl
        unfold seqShearStepFwd
        split_ifs
        · unfold seqShearEvenFwd seqShearDelta
          dsimp only
          have hfv := hF_congr v₁ v₂ j hj (fun k hk => (huv k (permits_trans hj hk)).2)
          have hgv := hG_congr (v₁ + L1.F v₁) (v₂ + L2.F v₂) j (by funext c; rw [hadd, hadd, congrFun (huv j hj).2 c, congrFun hfv c])
          refine ⟨?_, (huv j hj).2⟩
          funext c; rw [hadd, hadd, hadd, hadd, congrFun (huv j hj).1 c, congrFun hfv c, congrFun hgv c]
        · unfold seqShearOddFwd seqShearDelta
          dsimp only
          have hfu := hF_congr u₁ u₂ j hj (fun k hk => (huv k (permits_trans hj hk)).1)
          have hgu := hG_congr (u₁ + L1.F u₁) (u₂ + L2.F u₂) j (by funext c; rw [hadd, hadd, congrFun (huv j hj).1 c, congrFun hfu c])
          refine ⟨(huv j hj).1, ?_⟩
          funext c; rw [hadd, hadd, hadd, hadd, congrFun (huv j hj).2 c, congrFun hfu c, congrFun hgu c]
      rcases h1 : seqShearStepFwd sIdx L1 (u₁, v₁) with ⟨u1', v1'⟩
      rcases h2 : seqShearStepFwd sIdx L2 (u₂, v₂) with ⟨u2', v2'⟩
      have huv' : ∀ j : Fin N, Permits (mmMeta t) (mmMeta j) →
          unflattenRail u1' j = unflattenRail u2' j ∧ unflattenRail v1' j = unflattenRail v2' j := by
        intro j hj
        have hs := step_loc j hj
        rw [h1, h2] at hs
        exact hs
      have hrec := ih (sIdx + 1) rf₁ rf₂ rt₁ rt₂ u1' v1' u2' v2' t hraw huv'
      change unflattenRail (seqShearForward (sIdx + 1)
          (fullPreparedFlatLayers mmMeta srcOf stemEnc εAnc gAnc Wv0 dequantOne rest rf₁ rt₁)
          (seqShearStepFwd sIdx L1 (u₁, v₁))).1 t =
        unflattenRail (seqShearForward (sIdx + 1)
          (fullPreparedFlatLayers mmMeta srcOf stemEnc εAnc gAnc Wv0 dequantOne rest rf₂ rt₂)
          (seqShearStepFwd sIdx L2 (u₂, v₂))).1 t ∧
        unflattenRail (seqShearForward (sIdx + 1)
          (fullPreparedFlatLayers mmMeta srcOf stemEnc εAnc gAnc Wv0 dequantOne rest rf₁ rt₁)
          (seqShearStepFwd sIdx L1 (u₁, v₁))).2 t =
        unflattenRail (seqShearForward (sIdx + 1)
          (fullPreparedFlatLayers mmMeta srcOf stemEnc εAnc gAnc Wv0 dequantOne rest rf₂ rt₂)
          (seqShearStepFwd sIdx L2 (u₂, v₂))).2 t
      rw [h1, h2]
      exact hrec
  have hrail_joint : ∀ (rf₁ rf₂ : Fin Nraw → ℝ) (rt₁ rt₂ : Fin Nraw → ℕ) (t : Fin N),
      (∀ r : Fin Nraw, Permits (mmMeta t) (mi r) → rf₁ r = rf₂ r ∧ rt₁ r = rt₂ r) →
      fullPreparedRailMean mmMeta srcOf stemEnc εAnc gAnc Wv0 startIdx dequantOne layerConfigs dequantAvg rf₁ rt₁ t =
      fullPreparedRailMean mmMeta srcOf stemEnc εAnc gAnc Wv0 startIdx dequantOne layerConfigs dequantAvg rf₂ rt₂ t := by
    intro rf₁ rf₂ rt₁ rt₂ t hraw
    have hinit : ∀ j : Fin N, Permits (mmMeta t) (mmMeta j) →
        unflattenRail (quantizeQ30Stream checkedRoundQ30 (stemEnc rf₁)) j =
        unflattenRail (quantizeQ30Stream checkedRoundQ30 (stemEnc rf₂)) j := by
      intro j hj
      funext c
      have hhd : 0 < d := Nat.lt_of_le_of_lt (Nat.zero_le c.val) c.isLt
      unfold unflattenRail quantizeQ30Stream
      have hdiv : (j.val * d + c.val) / d = j.val := by
        rw [Nat.mul_comm j.val d, Nat.mul_add_div hhd, Nat.div_eq_of_lt c.isLt, Nat.add_zero]
      have hmod : (j.val * d + c.val) % d = c.val := by
        rw [Nat.mul_comm j.val d, Nat.mul_add_mod, Nat.mod_eq_of_lt c.isLt]
      have hstem_j : stemEnc rf₁ j = stemEnc rf₂ j :=
        hstem rf₁ rf₂ j (fun r hr => (hraw r (permits_trans hj hr)).1)
      have hj_eq : (⟨(j.val * d + c.val) / d, Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq (by
        have h1 : j.val * d + c.val < j.val * d + d := Nat.add_lt_add_left c.isLt _
        have h2 : (j.val + 1) * d ≤ N * d := Nat.mul_le_mul_right d (Nat.succ_le_of_lt j.isLt)
        linarith) (Nat.mul_comm N d))⟩ : Fin N) = j := Fin.ext hdiv
      have hc_eq : (⟨(j.val * d + c.val) % d, Nat.mod_lt _ hhd⟩ : Fin d) = c := Fin.ext hmod
      dsimp only
      rw [hj_eq, hc_eq, hstem_j]
    have hst := hstack_eq layerConfigs startIdx rf₁ rf₂ rt₁ rt₂
      (quantizeQ30Stream checkedRoundQ30 (stemEnc rf₁)) (quantizeQ30Stream checkedRoundQ30 (stemEnc rf₁))
      (quantizeQ30Stream checkedRoundQ30 (stemEnc rf₂)) (quantizeQ30Stream checkedRoundQ30 (stemEnc rf₂))
      t hraw (fun j hj => ⟨hinit j hj, hinit j hj⟩)
    unfold fullPreparedRailMean
    dsimp only
    rw [packedAdvance_eq_wideAdvance, checkedPackInitial_exact,
        packedAdvance_eq_wideAdvance, checkedPackInitial_exact]
    dsimp only at hst
    rw [hst.1, hst.2]
  set rM := fullPreparedRailMean mmMeta srcOf stemEnc εAnc gAnc Wv0 startIdx dequantOne layerConfigs dequantAvg
  refine ⟨?_, ?_, ?_⟩
  · -- (a) Joint observable-logit causality in (rawFeat, rawTok)
    intro rf₁ rf₂ rt₁ rt₂ t hraw
    have hHt : rM rf₁ rt₁ t = rM rf₂ rt₂ t := hrail_joint rf₁ rf₂ rt₁ rt₂ t hraw
    have hSem : ∀ head : Fin K,
        concreteJointSemanticRead mmMeta mFine (fun rf => rM rf rt₁) fineEnc bucketOf kBudget
          (uFn head) (τFn head) (qProj head) (ωRail head) (ωFine head)
          (kRail head) (kFine head) (vRail head) (vFine head) rf₁ t =
        concreteJointSemanticRead mmMeta mFine (fun rf => rM rf rt₂) fineEnc bucketOf kBudget
          (uFn head) (τFn head) (qProj head) (ωRail head) (ωFine head)
          (kRail head) (kFine head) (vRail head) (vFine head) rf₂ t := by
      intro head
      unfold concreteJointSemanticRead
      dsimp only
      rw [hHt]
      refine concretePagedRetrieval_congr (visibleJointRecords mmMeta mFine t) kBudget
        (uFn head (rM rf₂ rt₂ t)) (τFn head (rM rf₂ rt₂ t)) (qProj head (rM rf₂ rt₂ t))
        (fun _ _ => rfl) ?_ ?_ ?_
      · intro idx hidx
        have hp : Permits (mmMeta t) (Sum.elim mmMeta mFine idx) := (Finset.mem_filter.mp hidx).2
        cases idx with
        | inl i => simp [hrail_joint rf₁ rf₂ rt₁ rt₂ i (fun r hr => hraw r (permits_trans hp hr))]
        | inr f => simp [hfine rf₁ rf₂ f (fun r hr => (hraw r (permits_trans hp hr)).1)]
      · intro idx hidx
        have hp : Permits (mmMeta t) (Sum.elim mmMeta mFine idx) := (Finset.mem_filter.mp hidx).2
        cases idx with
        | inl i => simp [hrail_joint rf₁ rf₂ rt₁ rt₂ i (fun r hr => hraw r (permits_trans hp hr))]
        | inr f => simp [hfine rf₁ rf₂ f (fun r hr => (hraw r (permits_trans hp hr)).1)]
      · intro idx hidx
        have hp : Permits (mmMeta t) (Sum.elim mmMeta mFine idx) := (Finset.mem_filter.mp hidx).2
        cases idx with
        | inl i => simp [hrail_joint rf₁ rf₂ rt₁ rt₂ i (fun r hr => hraw r (permits_trans hp hr))]
        | inr f => simp [hfine rf₁ rf₂ f (fun r hr => (hraw r (permits_trans hp hr)).1)]
    have hLex := v66DeepBonus_joint_congr (V := V) hsched (hdoc_lex rt₁) (hdoc_lex rt₂)
      (X₁ := rM rf₁ rt₁) (X₂ := rM rf₂ rt₂) wrTerm wkTerm bkTerm BTerm γTerm t
      (fun j hj => (prepareMultimodalStream_local _hmi halign hsched stemEnc hstem εAnc gAnc Wv0 t hraw).1 j hj |>.2.2.2)
      (fun j hj => hrail_joint rf₁ rf₂ rt₁ rt₂ j (fun r hr => hraw r (permits_trans hj hr)))
    dsimp only at hLex ⊢
    rw [hHt, funext hSem, funext hLex]
  · -- (b) Bit-exact packed Q30 reversibility
    intro rf rt
    rw [packedInvert_eq_wideInvert, packedAdvance_eq_wideAdvance,
      seqShearReverse_comp_forward, checkedPackInitial_exact]
  · -- (c) Computable Euclidean paging error certificate
    intro rf rt t head
    refine concretePagedRetrieval_cert (visibleJointRecords mmMeta mFine t) bucketOf kBudget
      (qProj head _) _ _ _ (huPos head _) (hτNN head _) hM ?_ ?_
    · intro idx _; cases idx with
      | inl i => exact hωRPos head _
      | inr f => exact hωFPos head _
    · intro idx _; cases idx with
      | inl i => exact hvRBound head _
      | inr f => exact hvFBound head _

/-- Concrete multi-head, pre-RMSNorm layer configuration matching `BlockV66` / `MixerV66`
(`models_chord_v66.py:920–1150`, closes Astra R4 §3.3!): `H` heads of width `d_h` (`d = H * d_h`),
explicit pre-mixer RMSNorm, and derived per-head protection mask `(h.val < nProtected) && !(mmMeta t).isText`. -/
structure MultiHeadFullMixerV66Config (N H d_h : ℕ) where
  /-- Pre-mixer RMSNorm stability epsilon. -/
  εNorm1 : ℝ
  /-- Pre-mixer RMSNorm learned channel gain. -/
  norm1Gain : Fin (H * d_h) → ℝ
  /-- Full model-width query projection matrix. -/
  Wq : Fin (H * d_h) → Fin (H * d_h) → ℝ
  /-- Full model-width key projection matrix. -/
  Wk : Fin (H * d_h) → Fin (H * d_h) → ℝ
  /-- Full model-width value projection matrix. -/
  Wv : Fin (H * d_h) → Fin (H * d_h) → ℝ
  /-- Full model-width output projection matrix. -/
  Wo : Fin (H * d_h) → Fin (H * d_h) → ℝ
  /-- Whether to blend the quantized pointwise `v0` anchor into values. -/
  useV0 : Bool
  /-- Per-head value-residual anchor blend coefficient `λ_h ∈ [0, 1]`. -/
  v0Lam : Fin H → ℝ
  /-- Causal sliding window width `W`. -/
  window : ℕ
  /-- Per-head query rotary position embedding operator. -/
  ropeQ : Fin H → Fin N → (Fin d_h → ℝ) → Fin d_h → ℝ
  /-- Per-head key rotary position embedding operator. -/
  ropeK : Fin H → Fin N → (Fin d_h → ℝ) → Fin d_h → ℝ
  /-- Per-head learned null-key anchor vector. -/
  nullKey : Fin H → Fin d_h → ℝ
  /-- Window attention logit scale `1 / √d_h`. -/
  winScale : ℝ
  /-- Per-head query conjunctive ShortConv tap weights for branch `a`. -/
  qWa : Fin H → Fin d_h → ℕ → ℝ
  /-- Per-head query conjunctive ShortConv tap weights for branch `b`. -/
  qWb : Fin H → Fin d_h → ℕ → ℝ
  /-- Per-head query conjunctive ShortConv tap weights for branch `c`. -/
  qWc : Fin H → Fin d_h → ℕ → ℝ
  /-- Per-head query conjunctive ShortConv biases for branch `a`. -/
  qBa : Fin H → Fin d_h → ℝ
  /-- Per-head query conjunctive ShortConv biases for branch `b`. -/
  qBb : Fin H → Fin d_h → ℝ
  /-- Per-head query conjunctive ShortConv biases for branch `c`. -/
  qBc : Fin H → Fin d_h → ℝ
  /-- Per-head query conjunctive ShortConv degree-2 mixing weights. -/
  qM2 : Fin H → Fin d_h → ℝ
  /-- Per-head query conjunctive ShortConv degree-3 mixing weights. -/
  qM3 : Fin H → Fin d_h → ℝ
  /-- Per-head key conjunctive ShortConv tap weights for branch `a`. -/
  kWa : Fin H → Fin d_h → ℕ → ℝ
  /-- Per-head key conjunctive ShortConv tap weights for branch `b`. -/
  kWb : Fin H → Fin d_h → ℕ → ℝ
  /-- Per-head key conjunctive ShortConv tap weights for branch `c`. -/
  kWc : Fin H → Fin d_h → ℕ → ℝ
  /-- Per-head key conjunctive ShortConv biases for branch `a`. -/
  kBa : Fin H → Fin d_h → ℝ
  /-- Per-head key conjunctive ShortConv biases for branch `b`. -/
  kBb : Fin H → Fin d_h → ℝ
  /-- Per-head key conjunctive ShortConv biases for branch `c`. -/
  kBc : Fin H → Fin d_h → ℝ
  /-- Per-head key conjunctive ShortConv degree-2 mixing weights. -/
  kM2 : Fin H → Fin d_h → ℝ
  /-- Per-head key conjunctive ShortConv degree-3 mixing weights. -/
  kM3 : Fin H → Fin d_h → ℝ
  /-- Per-head value signed linear ShortConv tap weights. -/
  vW : Fin H → Fin d_h → ℕ → ℝ
  /-- Per-head value signed linear ShortConv biases. -/
  vB : Fin H → Fin d_h → ℝ
  /-- Number of protected heads whose Delta state freezes (`a=1, β=0`) on non-text positions. -/
  nProtected : ℕ
  /-- Whether to apply document-segmented lag-1 keys & betas in Delta. -/
  useLag : Bool
  /-- Maximum Delta retention factor `a_max`. -/
  amax : ℝ
  /-- Maximum Delta write rate `β_max`. -/
  βmax : ℝ
  /-- Soft-ball radius `R_ball` for Delta values. -/
  Rball : ℝ
  /-- Per-head Delta retention gate projection weights (operating on full pre-normed vector). -/
  war : Fin H → Fin (H * d_h) → ℝ
  /-- Per-head Delta write-rate gate projection weights. -/
  wbr : Fin H → Fin (H * d_h) → ℝ
  /-- Per-head Delta retention gate bias. -/
  bar : Fin H → ℝ
  /-- Per-head Delta write-rate gate bias. -/
  bbr : Fin H → ℝ
  /-- Per-head Delta RMSNorm stability epsilon. -/
  εDelta : ℝ
  /-- Per-head Delta RMSNorm learned channel gain. -/
  dNormGain : Fin H → Fin d_h → ℝ
  /-- Pointwise calibrated Delta output gate `CalibratedDeltaGate(x_norm_t)`. -/
  dGate : (Fin (H * d_h) → ℝ) → Fin H → Fin d_h → ℝ
  /-- Contextual suffix-copy pointer read-query projection vector. -/
  wr : Fin (H * d_h) → ℝ
  /-- Contextual suffix-copy pointer keep-gate projection vector. -/
  wk : Fin (H * d_h) → ℝ
  /-- Contextual suffix-copy pointer keep-gate bias. -/
  bk : ℝ
  /-- Contextual suffix-copy pointer `(matchLen, rank)` bias table. -/
  Bptr : Fin 3 → Fin 2 → ℝ
  /-- Token-local pre-norm FFN (RMSNorm + SwiGLU) operator. -/
  ffnFn : (Fin (H * d_h) → ℝ) → Fin (H * d_h) → ℝ

/-- Slice head `h : Fin H` of width `d_h` out of a flat `Fin (H * d_h)` model vector. -/
def headSlice {H d_h : ℕ} (v : Fin (H * d_h) → ℝ) (h : Fin H) (c : Fin d_h) : ℝ :=
  v ⟨h.val * d_h + c.val, by
    have h1 : h.val * d_h + c.val < h.val * d_h + d_h := Nat.add_lt_add_left c.isLt _
    have h2 : (h.val + 1) * d_h ≤ H * d_h := Nat.mul_le_mul_right d_h (Nat.succ_le_of_lt h.isLt)
    linarith⟩

/-- Recombine `H` per-head vectors `Fin H → Fin d_h → ℝ` into a flat `Fin (H * d_h) → ℝ` vector. -/
def headConcat {H d_h : ℕ} (vh : Fin H → Fin d_h → ℝ) (idx : Fin (H * d_h)) : ℝ :=
  have hd : 0 < d_h := by
    by_contra h0
    have hd0 : d_h = 0 := Nat.eq_zero_of_not_pos h0
    have hmul : H * d_h = 0 := by rw [hd0, Nat.mul_zero]
    have hlt : idx.val < H * d_h := idx.isLt
    omega
  let h : Fin H := ⟨idx.val / d_h, Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm H d_h))⟩
  let c : Fin d_h := ⟨idx.val % d_h, Nat.mod_lt _ hd⟩
  vh h c

/-- Per-head Delta branch for `v66MultiHeadConcreteMixer` with derived protection mask
`decide (h.val < cfg.nProtected) && !(mmMeta s).isText`. -/
noncomputable def v66MultiHeadDeltaHead {N H d_h : ℕ} (mmMeta : Fin N → EventMeta)
    (cfg : MultiHeadFullMixerV66Config N H d_h) (h : Fin H)
    (qH kH vH : Fin N → Fin d_h → ℝ) (xNorm : Fin N → Fin (H * d_h) → ℝ) (t : Fin N) : Fin d_h → ℝ :=
  let qd : Fin N → Fin d_h → ℝ := fun s =>
    normDiv (1 / 1000000 : ℝ)
      (segConjConv4ChVec mmMeta (cfg.qWa h) (cfg.qWb h) (cfg.qWc h)
        (cfg.qBa h) (cfg.qBb h) (cfg.qBc h) (cfg.qM2 h) (cfg.qM3 h) qH s)
  let kd : Fin N → Fin d_h → ℝ := fun s =>
    normDiv (1 / 1000000 : ℝ)
      (segConjConv4ChVec mmMeta (cfg.kWa h) (cfg.kWb h) (cfg.kWc h)
        (cfg.kBa h) (cfg.kBb h) (cfg.kBc h) (cfg.kM2 h) (cfg.kM3 h) kH s)
  let vd : Fin N → Fin d_h → ℝ := fun s =>
    softBall cfg.Rball (segLinearConv4Vec mmMeta (cfg.vW h) (cfg.vB h) vH s)
  let dstart := docStartBool mmMeta
  let protOf : Fin N → Bool := fun s => decide (h.val < cfg.nProtected) && !(mmMeta s).isText
  let extQ : ℕ → Fin d_h → ℝ := fun i => if hi : i < N then qd ⟨i, hi⟩ else 0
  let extK : ℕ → Fin d_h → ℝ := fun i => if hi : i < N then kd ⟨i, hi⟩ else 0
  let extV : ℕ → Fin d_h → ℝ := fun i => if hi : i < N then vd ⟨i, hi⟩ else 0
  let extA : ℕ → ℝ := fun i => if hi : i < N then
    (protectedEffectiveGates (dstart i) (protOf ⟨i, hi⟩) cfg.amax cfg.βmax
      (vecDot (cfg.war h) (xNorm ⟨i, hi⟩) + cfg.bar h)
      (vecDot (cfg.wbr h) (xNorm ⟨i, hi⟩) + cfg.bbr h)).1 else 0
  let extB : ℕ → ℝ := fun i => if hi : i < N then
    (protectedEffectiveGates (dstart i) (protOf ⟨i, hi⟩) cfg.amax cfg.βmax
      (vecDot (cfg.war h) (xNorm ⟨i, hi⟩) + cfg.bar h)
      (vecDot (cfg.wbr h) (xNorm ⟨i, hi⟩) + cfg.bbr h)).2 else 0
  let dRaw : Fin d_h → ℝ :=
    if cfg.useLag then
      segmentedDeltaRead dstart 0 extA (segmentedLagBeta dstart extB) extQ (segmentedLagKey dstart extK) extV t.val
    else
      segmentedDeltaRead dstart 0 extA extB extQ extK extV t.val
  let dNormed : Fin d_h → ℝ := fun c => cfg.dNormGain h c * rmsNorm cfg.εDelta dRaw c
  fun c => cfg.dGate (xNorm t) h c * dNormed c

private theorem v66MultiHeadDeltaHead_congr {N H d_h : ℕ} {mmMeta : Fin N → EventMeta}
    (hs : ValidSchedule mmMeta) (cfg : MultiHeadFullMixerV66Config N H d_h) (h : Fin H)
    {qH₁ qH₂ kH₁ kH₂ vH₁ vH₂ : Fin N → Fin d_h → ℝ}
    {xN₁ xN₂ : Fin N → Fin (H * d_h) → ℝ} (t : Fin N)
    (hq : ∀ j, Permits (mmMeta t) (mmMeta j) → qH₁ j = qH₂ j)
    (hk : ∀ j, Permits (mmMeta t) (mmMeta j) → kH₁ j = kH₂ j)
    (hv : ∀ j, Permits (mmMeta t) (mmMeta j) → vH₁ j = vH₂ j)
    (hx : ∀ j, Permits (mmMeta t) (mmMeta j) → xN₁ j = xN₂ j) :
    v66MultiHeadDeltaHead mmMeta cfg h qH₁ kH₁ vH₁ xN₁ t =
      v66MultiHeadDeltaHead mmMeta cfg h qH₂ kH₂ vH₂ xN₂ t := by
  have hxt : xN₁ t = xN₂ t := hx t (permits_refl (hs.all_completed t))
  have hqd_eq : ∀ j, Permits (mmMeta t) (mmMeta j) →
      normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta (cfg.qWa h) (cfg.qWb h) (cfg.qWc h)
        (cfg.qBa h) (cfg.qBb h) (cfg.qBc h) (cfg.qM2 h) (cfg.qM3 h) qH₁ j) =
      normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta (cfg.qWa h) (cfg.qWb h) (cfg.qWc h)
        (cfg.qBa h) (cfg.qBb h) (cfg.qBc h) (cfg.qM2 h) (cfg.qM3 h) qH₂ j) := by
    intro j hj; congr 1
    exact segConjConv4ChVec_local hs (cfg.qWa h) (cfg.qWb h) (cfg.qWc h)
      (cfg.qBa h) (cfg.qBb h) (cfg.qBc h) (cfg.qM2 h) (cfg.qM3 h) qH₁ qH₂ j
      (fun r hr => hq r (permits_trans hj hr))
  have hkd_eq : ∀ j, Permits (mmMeta t) (mmMeta j) →
      normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta (cfg.kWa h) (cfg.kWb h) (cfg.kWc h)
        (cfg.kBa h) (cfg.kBb h) (cfg.kBc h) (cfg.kM2 h) (cfg.kM3 h) kH₁ j) =
      normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta (cfg.kWa h) (cfg.kWb h) (cfg.kWc h)
        (cfg.kBa h) (cfg.kBb h) (cfg.kBc h) (cfg.kM2 h) (cfg.kM3 h) kH₂ j) := by
    intro j hj; congr 1
    exact segConjConv4ChVec_local hs (cfg.kWa h) (cfg.kWb h) (cfg.kWc h)
      (cfg.kBa h) (cfg.kBb h) (cfg.kBc h) (cfg.kM2 h) (cfg.kM3 h) kH₁ kH₂ j
      (fun r hr => hk r (permits_trans hj hr))
  have hvd_eq : ∀ j, Permits (mmMeta t) (mmMeta j) →
      softBall cfg.Rball (segLinearConv4Vec mmMeta (cfg.vW h) (cfg.vB h) vH₁ j) =
      softBall cfg.Rball (segLinearConv4Vec mmMeta (cfg.vW h) (cfg.vB h) vH₂ j) := by
    intro j hj; congr 1
    exact segLinearConv4Vec_local hs (cfg.vW h) (cfg.vB h) vH₁ vH₂ j
      (fun r hr => hv r (permits_trans hj hr))
  have hstart : docStartBool mmMeta (docStartIdx mmMeta t) = true := docStartBool_docStartIdx t
  have hle_st : docStartIdx mmMeta t ≤ t.val := docStartIdx_le mmMeta t
  have hperm : ∀ (i : ℕ) (hlo : docStartIdx mmMeta t ≤ i) (hhi : i ≤ t.val),
      Permits (mmMeta t) (mmMeta ⟨i, lt_of_le_of_lt hhi t.isLt⟩) := fun i hlo hhi =>
    validSchedule_docInterval_permits hs t ⟨i, lt_of_le_of_lt hhi t.isLt⟩ hlo (Fin.mk_le_mk.mpr hhi)
  unfold v66MultiHeadDeltaHead
  dsimp only
  have ha_seg : ∀ i, docStartIdx mmMeta t ≤ i → i ≤ t.val →
      (if hi : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (decide (h.val < cfg.nProtected) && !(mmMeta ⟨i, hi⟩).isText) cfg.amax cfg.βmax (vecDot (cfg.war h) (xN₁ ⟨i, hi⟩) + cfg.bar h) (vecDot (cfg.wbr h) (xN₁ ⟨i, hi⟩) + cfg.bbr h)).1 else 0) =
      (if hi : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (decide (h.val < cfg.nProtected) && !(mmMeta ⟨i, hi⟩).isText) cfg.amax cfg.βmax (vecDot (cfg.war h) (xN₂ ⟨i, hi⟩) + cfg.bar h) (vecDot (cfg.wbr h) (xN₂ ⟨i, hi⟩) + cfg.bbr h)).1 else 0) := by
    intro i hlo hhi; have hiN : i < N := lt_of_le_of_lt hhi t.isLt
    simp only [hiN, ↓reduceDIte, hx ⟨i, hiN⟩ (hperm i hlo hhi)]
  have hb_seg : ∀ i, docStartIdx mmMeta t ≤ i → i ≤ t.val →
      (if hi : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (decide (h.val < cfg.nProtected) && !(mmMeta ⟨i, hi⟩).isText) cfg.amax cfg.βmax (vecDot (cfg.war h) (xN₁ ⟨i, hi⟩) + cfg.bar h) (vecDot (cfg.wbr h) (xN₁ ⟨i, hi⟩) + cfg.bbr h)).2 else 0) =
      (if hi : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (decide (h.val < cfg.nProtected) && !(mmMeta ⟨i, hi⟩).isText) cfg.amax cfg.βmax (vecDot (cfg.war h) (xN₂ ⟨i, hi⟩) + cfg.bar h) (vecDot (cfg.wbr h) (xN₂ ⟨i, hi⟩) + cfg.bbr h)).2 else 0) := by
    intro i hlo hhi; have hiN : i < N := lt_of_le_of_lt hhi t.isLt
    simp only [hiN, ↓reduceDIte, hx ⟨i, hiN⟩ (hperm i hlo hhi)]
  have hq_t :
      (if hi : t.val < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta (cfg.qWa h) (cfg.qWb h) (cfg.qWc h) (cfg.qBa h) (cfg.qBb h) (cfg.qBc h) (cfg.qM2 h) (cfg.qM3 h) qH₁ ⟨t.val, hi⟩) else 0) =
      (if hi : t.val < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta (cfg.qWa h) (cfg.qWb h) (cfg.qWc h) (cfg.qBa h) (cfg.qBb h) (cfg.qBc h) (cfg.qM2 h) (cfg.qM3 h) qH₂ ⟨t.val, hi⟩) else 0) := by
    simp only [t.isLt, ↓reduceDIte]; exact hqd_eq t (permits_refl (hs.all_completed t))
  have hk_seg : ∀ i, docStartIdx mmMeta t ≤ i → i ≤ t.val →
      (if hi : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta (cfg.kWa h) (cfg.kWb h) (cfg.kWc h) (cfg.kBa h) (cfg.kBb h) (cfg.kBc h) (cfg.kM2 h) (cfg.kM3 h) kH₁ ⟨i, hi⟩) else 0) =
      (if hi : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta (cfg.kWa h) (cfg.kWb h) (cfg.kWc h) (cfg.kBa h) (cfg.kBb h) (cfg.kBc h) (cfg.kM2 h) (cfg.kM3 h) kH₂ ⟨i, hi⟩) else 0) := by
    intro i hlo hhi; have hiN : i < N := lt_of_le_of_lt hhi t.isLt
    simp only [hiN, ↓reduceDIte]; exact hkd_eq ⟨i, hiN⟩ (hperm i hlo hhi)
  have hv_seg : ∀ i, docStartIdx mmMeta t ≤ i → i ≤ t.val →
      (if hi : i < N then softBall cfg.Rball (segLinearConv4Vec mmMeta (cfg.vW h) (cfg.vB h) vH₁ ⟨i, hi⟩) else 0) =
      (if hi : i < N then softBall cfg.Rball (segLinearConv4Vec mmMeta (cfg.vW h) (cfg.vB h) vH₂ ⟨i, hi⟩) else 0) := by
    intro i hlo hhi; have hiN : i < N := lt_of_le_of_lt hhi t.isLt
    simp only [hiN, ↓reduceDIte]; exact hvd_eq ⟨i, hiN⟩ (hperm i hlo hhi)
  have hdel :
      (if cfg.useLag then
        segmentedDeltaRead (docStartBool mmMeta) 0
          (fun i => if hi : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (decide (h.val < cfg.nProtected) && !(mmMeta ⟨i, hi⟩).isText) cfg.amax cfg.βmax (vecDot (cfg.war h) (xN₁ ⟨i, hi⟩) + cfg.bar h) (vecDot (cfg.wbr h) (xN₁ ⟨i, hi⟩) + cfg.bbr h)).1 else 0)
          (segmentedLagBeta (docStartBool mmMeta) (fun i => if hi : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (decide (h.val < cfg.nProtected) && !(mmMeta ⟨i, hi⟩).isText) cfg.amax cfg.βmax (vecDot (cfg.war h) (xN₁ ⟨i, hi⟩) + cfg.bar h) (vecDot (cfg.wbr h) (xN₁ ⟨i, hi⟩) + cfg.bbr h)).2 else 0))
          (fun i => if hi : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta (cfg.qWa h) (cfg.qWb h) (cfg.qWc h) (cfg.qBa h) (cfg.qBb h) (cfg.qBc h) (cfg.qM2 h) (cfg.qM3 h) qH₁ ⟨i, hi⟩) else 0)
          (segmentedLagKey (docStartBool mmMeta) (fun i => if hi : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta (cfg.kWa h) (cfg.kWb h) (cfg.kWc h) (cfg.kBa h) (cfg.kBb h) (cfg.kBc h) (cfg.kM2 h) (cfg.kM3 h) kH₁ ⟨i, hi⟩) else 0))
          (fun i => if hi : i < N then softBall cfg.Rball (segLinearConv4Vec mmMeta (cfg.vW h) (cfg.vB h) vH₁ ⟨i, hi⟩) else 0) t.val
      else
        segmentedDeltaRead (docStartBool mmMeta) 0
          (fun i => if hi : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (decide (h.val < cfg.nProtected) && !(mmMeta ⟨i, hi⟩).isText) cfg.amax cfg.βmax (vecDot (cfg.war h) (xN₁ ⟨i, hi⟩) + cfg.bar h) (vecDot (cfg.wbr h) (xN₁ ⟨i, hi⟩) + cfg.bbr h)).1 else 0)
          (fun i => if hi : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (decide (h.val < cfg.nProtected) && !(mmMeta ⟨i, hi⟩).isText) cfg.amax cfg.βmax (vecDot (cfg.war h) (xN₁ ⟨i, hi⟩) + cfg.bar h) (vecDot (cfg.wbr h) (xN₁ ⟨i, hi⟩) + cfg.bbr h)).2 else 0)
          (fun i => if hi : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta (cfg.qWa h) (cfg.qWb h) (cfg.qWc h) (cfg.qBa h) (cfg.qBb h) (cfg.qBc h) (cfg.qM2 h) (cfg.qM3 h) qH₁ ⟨i, hi⟩) else 0)
          (fun i => if hi : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta (cfg.kWa h) (cfg.kWb h) (cfg.kWc h) (cfg.kBa h) (cfg.kBb h) (cfg.kBc h) (cfg.kM2 h) (cfg.kM3 h) kH₁ ⟨i, hi⟩) else 0)
          (fun i => if hi : i < N then softBall cfg.Rball (segLinearConv4Vec mmMeta (cfg.vW h) (cfg.vB h) vH₁ ⟨i, hi⟩) else 0) t.val) =
      (if cfg.useLag then
        segmentedDeltaRead (docStartBool mmMeta) 0
          (fun i => if hi : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (decide (h.val < cfg.nProtected) && !(mmMeta ⟨i, hi⟩).isText) cfg.amax cfg.βmax (vecDot (cfg.war h) (xN₂ ⟨i, hi⟩) + cfg.bar h) (vecDot (cfg.wbr h) (xN₂ ⟨i, hi⟩) + cfg.bbr h)).1 else 0)
          (segmentedLagBeta (docStartBool mmMeta) (fun i => if hi : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (decide (h.val < cfg.nProtected) && !(mmMeta ⟨i, hi⟩).isText) cfg.amax cfg.βmax (vecDot (cfg.war h) (xN₂ ⟨i, hi⟩) + cfg.bar h) (vecDot (cfg.wbr h) (xN₂ ⟨i, hi⟩) + cfg.bbr h)).2 else 0))
          (fun i => if hi : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta (cfg.qWa h) (cfg.qWb h) (cfg.qWc h) (cfg.qBa h) (cfg.qBb h) (cfg.qBc h) (cfg.qM2 h) (cfg.qM3 h) qH₂ ⟨i, hi⟩) else 0)
          (segmentedLagKey (docStartBool mmMeta) (fun i => if hi : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta (cfg.kWa h) (cfg.kWb h) (cfg.kWc h) (cfg.kBa h) (cfg.kBb h) (cfg.kBc h) (cfg.kM2 h) (cfg.kM3 h) kH₂ ⟨i, hi⟩) else 0))
          (fun i => if hi : i < N then softBall cfg.Rball (segLinearConv4Vec mmMeta (cfg.vW h) (cfg.vB h) vH₂ ⟨i, hi⟩) else 0) t.val
      else
        segmentedDeltaRead (docStartBool mmMeta) 0
          (fun i => if hi : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (decide (h.val < cfg.nProtected) && !(mmMeta ⟨i, hi⟩).isText) cfg.amax cfg.βmax (vecDot (cfg.war h) (xN₂ ⟨i, hi⟩) + cfg.bar h) (vecDot (cfg.wbr h) (xN₂ ⟨i, hi⟩) + cfg.bbr h)).1 else 0)
          (fun i => if hi : i < N then (protectedEffectiveGates (docStartBool mmMeta i) (decide (h.val < cfg.nProtected) && !(mmMeta ⟨i, hi⟩).isText) cfg.amax cfg.βmax (vecDot (cfg.war h) (xN₂ ⟨i, hi⟩) + cfg.bar h) (vecDot (cfg.wbr h) (xN₂ ⟨i, hi⟩) + cfg.bbr h)).2 else 0)
          (fun i => if hi : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta (cfg.qWa h) (cfg.qWb h) (cfg.qWc h) (cfg.qBa h) (cfg.qBb h) (cfg.qBc h) (cfg.qM2 h) (cfg.qM3 h) qH₂ ⟨i, hi⟩) else 0)
          (fun i => if hi : i < N then normDiv (1 / 1000000 : ℝ) (segConjConv4ChVec mmMeta (cfg.kWa h) (cfg.kWb h) (cfg.kWc h) (cfg.kBa h) (cfg.kBb h) (cfg.kBc h) (cfg.kM2 h) (cfg.kM3 h) kH₂ ⟨i, hi⟩) else 0)
          (fun i => if hi : i < N then softBall cfg.Rball (segLinearConv4Vec mmMeta (cfg.vW h) (cfg.vB h) vH₂ ⟨i, hi⟩) else 0) t.val) := by
    split_ifs
    · refine segmentedDelta_congr_from_reset (docStartBool mmMeta) 0 hstart hle_st ha_seg ?_ hq_t ?_ hv_seg
      · intro i hlo hhi
        cases i with
        | zero => rfl
        | succ m =>
          unfold segmentedLagBeta; dsimp only
          by_cases hr : docStartBool mmMeta (m + 1) = true
          · simp only [hr, ↓reduceIte]
          · simp only [hr]; exact hb_seg (m + 1) hlo hhi
      · intro i hlo hhi
        cases i with
        | zero => rfl
        | succ m =>
          unfold segmentedLagKey; dsimp only
          by_cases hr : docStartBool mmMeta (m + 1) = true
          · simp only [hr, ↓reduceIte]
          · simp only [hr]
            have hm_ge : docStartIdx mmMeta t ≤ m := by
              by_contra hlt
              have hm_eq : m + 1 = docStartIdx mmMeta t := by omega
              rw [hm_eq] at hr; exact hr hstart
            exact hk_seg m hm_ge (by omega)
    · exact segmentedDelta_congr_from_reset (docStartBool mmMeta) 0 hstart hle_st ha_seg hb_seg hq_t hk_seg hv_seg
  funext c
  rw [hxt, hdel]

/-- **Multi-Head Pre-RMSNorm Concrete `MixerV66` (`models_chord_v66.py:920–1150`, closes R4 §3.3):**
Applies explicit pre-mixer RMSNorm, full `Wq/Wk/Wv`, per-head `v0` anchor blend, `H`-head RoPE
Window + `H`-head protected/lagged Delta (with derived protection mask `(h < nProtected) && !isText`),
typed contextual `SuffixCopyPointer`, and output projection `Wo`! -/
noncomputable def v66MultiHeadConcreteMixer {N H d_h : ℕ} (mmMeta : Fin N → EventMeta)
    (cfg : MultiHeadFullMixerV66Config N H d_h) (lexical : ℕ → LexToken)
    (v0 : Fin N → Fin (H * d_h) → ℝ) (x : Fin N → Fin (H * d_h) → ℝ) (t : Fin N) :
    Fin (H * d_h) → ℝ :=
  let xNorm : Fin N → Fin (H * d_h) → ℝ := fun s i => cfg.norm1Gain i * rmsNorm cfg.εNorm1 (x s) i
  let qFull : Fin N → Fin (H * d_h) → ℝ := fun s i => ∑ c, cfg.Wq i c * xNorm s c
  let kFull : Fin N → Fin (H * d_h) → ℝ := fun s i => ∑ c, cfg.Wk i c * xNorm s c
  let vFull : Fin N → Fin (H * d_h) → ℝ := fun s i => ∑ c, cfg.Wv i c * xNorm s c
  let qH : Fin H → Fin N → Fin d_h → ℝ := fun h s => headSlice (qFull s) h
  let kH : Fin H → Fin N → Fin d_h → ℝ := fun h s => headSlice (kFull s) h
  let vEffH : Fin H → Fin N → Fin d_h → ℝ := fun h s =>
    if cfg.useV0 then
      fun c => (1 - cfg.v0Lam h) * headSlice (vFull s) h c + cfg.v0Lam h * headSlice (v0 s) h c
    else headSlice (vFull s) h
  let winFull : Fin (H * d_h) → ℝ := headConcat (fun h =>
    docMaskedWindowVecRead mmMeta cfg.window (cfg.ropeQ h) (cfg.ropeK h) (cfg.nullKey h) cfg.winScale
      (qH h) (kH h) (vEffH h) t)
  let delFull : Fin (H * d_h) → ℝ := headConcat (fun h =>
    v66MultiHeadDeltaHead mmMeta cfg h (qH h) (kH h) (vEffH h) xNorm t)
  let extH : ℕ → Fin (H * d_h) → ℝ := fun i => if hi : i < N then xNorm ⟨i, hi⟩ else 0
  let ptrOut : Fin (H * d_h) → ℝ :=
    v66MixerPointer cfg.wr cfg.Bptr lexical extH (fun i => sigmoid (vecDot cfg.wk (extH i) + cfg.bk)) t.val
  let mixed : Fin (H * d_h) → ℝ := vecAdd (vecAdd winFull delFull) ptrOut
  fun i => ∑ c, cfg.Wo i c * mixed c

theorem v66MultiHeadConcreteMixer_congr {N H d_h : ℕ} {mmMeta : Fin N → EventMeta}
    (hs : ValidSchedule mmMeta) (cfg : MultiHeadFullMixerV66Config N H d_h)
    {lex₁ lex₂ : ℕ → LexToken}
    (hdoc₁ : ∀ i : Fin N, (lex₁ i.val).doc = (mmMeta i).doc)
    (hdoc₂ : ∀ i : Fin N, (lex₂ i.val).doc = (mmMeta i).doc)
    {v0₁ v0₂ x₁ x₂ : Fin N → Fin (H * d_h) → ℝ} (t : Fin N)
    (hagree : ∀ j : Fin N, Permits (mmMeta t) (mmMeta j) →
      x₁ j = x₂ j ∧ v0₁ j = v0₂ j ∧ lex₁ j.val = lex₂ j.val) :
    v66MultiHeadConcreteMixer mmMeta cfg lex₁ v0₁ x₁ t =
      v66MultiHeadConcreteMixer mmMeta cfg lex₂ v0₂ x₂ t := by
  have hx : ∀ j, Permits (mmMeta t) (mmMeta j) → x₁ j = x₂ j := fun j hj => (hagree j hj).1
  have hv0 : ∀ j, Permits (mmMeta t) (mmMeta j) → v0₁ j = v0₂ j := fun j hj => (hagree j hj).2.1
  have hlex : ∀ j, Permits (mmMeta t) (mmMeta j) → lex₁ j.val = lex₂ j.val := fun j hj => (hagree j hj).2.2
  unfold v66MultiHeadConcreteMixer
  dsimp only
  have hxN : ∀ j, Permits (mmMeta t) (mmMeta j) →
      (fun i => cfg.norm1Gain i * rmsNorm cfg.εNorm1 (x₁ j) i) =
      (fun i => cfg.norm1Gain i * rmsNorm cfg.εNorm1 (x₂ j) i) := by
    intro j hj; funext i; rw [hx j hj]
  have hqH : ∀ (h : Fin H) (j : Fin N), Permits (mmMeta t) (mmMeta j) →
      headSlice (fun i => ∑ c, cfg.Wq i c * (cfg.norm1Gain c * rmsNorm cfg.εNorm1 (x₁ j) c)) h =
      headSlice (fun i => ∑ c, cfg.Wq i c * (cfg.norm1Gain c * rmsNorm cfg.εNorm1 (x₂ j) c)) h := by
    intro h j hj; funext c; unfold headSlice; rw [hx j hj]
  have hkH : ∀ (h : Fin H) (j : Fin N), Permits (mmMeta t) (mmMeta j) →
      headSlice (fun i => ∑ c, cfg.Wk i c * (cfg.norm1Gain c * rmsNorm cfg.εNorm1 (x₁ j) c)) h =
      headSlice (fun i => ∑ c, cfg.Wk i c * (cfg.norm1Gain c * rmsNorm cfg.εNorm1 (x₂ j) c)) h := by
    intro h j hj; funext c; unfold headSlice; rw [hx j hj]
  have hvH : ∀ (h : Fin H) (j : Fin N), Permits (mmMeta t) (mmMeta j) →
      (if cfg.useV0 then fun c => (1 - cfg.v0Lam h) * headSlice (fun i => ∑ k, cfg.Wv i k * (cfg.norm1Gain k * rmsNorm cfg.εNorm1 (x₁ j) k)) h c + cfg.v0Lam h * headSlice (v0₁ j) h c
       else headSlice (fun i => ∑ k, cfg.Wv i k * (cfg.norm1Gain k * rmsNorm cfg.εNorm1 (x₁ j) k)) h) =
      (if cfg.useV0 then fun c => (1 - cfg.v0Lam h) * headSlice (fun i => ∑ k, cfg.Wv i k * (cfg.norm1Gain k * rmsNorm cfg.εNorm1 (x₂ j) k)) h c + cfg.v0Lam h * headSlice (v0₂ j) h c
       else headSlice (fun i => ∑ k, cfg.Wv i k * (cfg.norm1Gain k * rmsNorm cfg.εNorm1 (x₂ j) k)) h) := by
    intro h j hj; rw [hx j hj, hv0 j hj]
  have hwin :
      (fun h => docMaskedWindowVecRead mmMeta cfg.window (cfg.ropeQ h) (cfg.ropeK h) (cfg.nullKey h) cfg.winScale
        (fun s => headSlice (fun i => ∑ c, cfg.Wq i c * (cfg.norm1Gain c * rmsNorm cfg.εNorm1 (x₁ s) c)) h)
        (fun s => headSlice (fun i => ∑ c, cfg.Wk i c * (cfg.norm1Gain c * rmsNorm cfg.εNorm1 (x₁ s) c)) h)
        (fun s => if cfg.useV0 then fun c => (1 - cfg.v0Lam h) * headSlice (fun i => ∑ k, cfg.Wv i k * (cfg.norm1Gain k * rmsNorm cfg.εNorm1 (x₁ s) k)) h c + cfg.v0Lam h * headSlice (v0₁ s) h c
                  else headSlice (fun i => ∑ k, cfg.Wv i k * (cfg.norm1Gain k * rmsNorm cfg.εNorm1 (x₁ s) k)) h) t) =
      (fun h => docMaskedWindowVecRead mmMeta cfg.window (cfg.ropeQ h) (cfg.ropeK h) (cfg.nullKey h) cfg.winScale
        (fun s => headSlice (fun i => ∑ c, cfg.Wq i c * (cfg.norm1Gain c * rmsNorm cfg.εNorm1 (x₂ s) c)) h)
        (fun s => headSlice (fun i => ∑ c, cfg.Wk i c * (cfg.norm1Gain c * rmsNorm cfg.εNorm1 (x₂ s) c)) h)
        (fun s => if cfg.useV0 then fun c => (1 - cfg.v0Lam h) * headSlice (fun i => ∑ k, cfg.Wv i k * (cfg.norm1Gain k * rmsNorm cfg.εNorm1 (x₂ s) k)) h c + cfg.v0Lam h * headSlice (v0₂ s) h c
                  else headSlice (fun i => ∑ k, cfg.Wv i k * (cfg.norm1Gain k * rmsNorm cfg.εNorm1 (x₂ s) k)) h) t) := by
    funext h
    exact docMaskedWindowVecRead_congr (m := mmMeta)
      (q₁ := fun s => headSlice (fun i => ∑ c, cfg.Wq i c * (cfg.norm1Gain c * rmsNorm cfg.εNorm1 (x₁ s) c)) h)
      (q₂ := fun s => headSlice (fun i => ∑ c, cfg.Wq i c * (cfg.norm1Gain c * rmsNorm cfg.εNorm1 (x₂ s) c)) h)
      (k₁ := fun s => headSlice (fun i => ∑ c, cfg.Wk i c * (cfg.norm1Gain c * rmsNorm cfg.εNorm1 (x₁ s) c)) h)
      (k₂ := fun s => headSlice (fun i => ∑ c, cfg.Wk i c * (cfg.norm1Gain c * rmsNorm cfg.εNorm1 (x₂ s) c)) h)
      (v₁ := fun s => if cfg.useV0 then fun c => (1 - cfg.v0Lam h) * headSlice (fun i => ∑ k, cfg.Wv i k * (cfg.norm1Gain k * rmsNorm cfg.εNorm1 (x₁ s) k)) h c + cfg.v0Lam h * headSlice (v0₁ s) h c
                      else headSlice (fun i => ∑ k, cfg.Wv i k * (cfg.norm1Gain k * rmsNorm cfg.εNorm1 (x₁ s) k)) h)
      (v₂ := fun s => if cfg.useV0 then fun c => (1 - cfg.v0Lam h) * headSlice (fun i => ∑ k, cfg.Wv i k * (cfg.norm1Gain k * rmsNorm cfg.εNorm1 (x₂ s) k)) h c + cfg.v0Lam h * headSlice (v0₂ s) h c
                      else headSlice (fun i => ∑ k, cfg.Wv i k * (cfg.norm1Gain k * rmsNorm cfg.εNorm1 (x₂ s) k)) h)
      cfg.window (cfg.ropeQ h) (cfg.ropeK h) (cfg.nullKey h) cfg.winScale t
      (hqH h t (permits_refl (hs.all_completed t)))
      (fun j hj => ⟨hkH h j hj, hvH h j hj⟩)
  have hdel :
      (fun h => v66MultiHeadDeltaHead mmMeta cfg h
        (fun s => headSlice (fun i => ∑ c, cfg.Wq i c * (cfg.norm1Gain c * rmsNorm cfg.εNorm1 (x₁ s) c)) h)
        (fun s => headSlice (fun i => ∑ c, cfg.Wk i c * (cfg.norm1Gain c * rmsNorm cfg.εNorm1 (x₁ s) c)) h)
        (fun s => if cfg.useV0 then fun c => (1 - cfg.v0Lam h) * headSlice (fun i => ∑ k, cfg.Wv i k * (cfg.norm1Gain k * rmsNorm cfg.εNorm1 (x₁ s) k)) h c + cfg.v0Lam h * headSlice (v0₁ s) h c
                  else headSlice (fun i => ∑ k, cfg.Wv i k * (cfg.norm1Gain k * rmsNorm cfg.εNorm1 (x₁ s) k)) h)
        (fun s i => cfg.norm1Gain i * rmsNorm cfg.εNorm1 (x₁ s) i) t) =
      (fun h => v66MultiHeadDeltaHead mmMeta cfg h
        (fun s => headSlice (fun i => ∑ c, cfg.Wq i c * (cfg.norm1Gain c * rmsNorm cfg.εNorm1 (x₂ s) c)) h)
        (fun s => headSlice (fun i => ∑ c, cfg.Wk i c * (cfg.norm1Gain c * rmsNorm cfg.εNorm1 (x₂ s) c)) h)
        (fun s => if cfg.useV0 then fun c => (1 - cfg.v0Lam h) * headSlice (fun i => ∑ k, cfg.Wv i k * (cfg.norm1Gain k * rmsNorm cfg.εNorm1 (x₂ s) k)) h c + cfg.v0Lam h * headSlice (v0₂ s) h c
                  else headSlice (fun i => ∑ k, cfg.Wv i k * (cfg.norm1Gain k * rmsNorm cfg.εNorm1 (x₂ s) k)) h)
        (fun s i => cfg.norm1Gain i * rmsNorm cfg.εNorm1 (x₂ s) i) t) := by
    funext h
    exact v66MultiHeadDeltaHead_congr hs cfg h t (hqH h) (hkH h) (hvH h) hxN
  have hptr := v66MixerPointer_joint_congr hs hdoc₁ hdoc₂ cfg.wr cfg.wk cfg.bk cfg.Bptr t hlex hxN
  funext i
  rw [hwin, hdel, hptr]

/-- Single checked multi-head reversible layer directly consuming a validated `PreparedMultimodalInput`
and concrete `dequantQ30Vec` (`q / 2^30`). -/
noncomputable def checkedPreparedLayer {N H d_h V : ℕ}
    {v0Fn : (Fin N → Fin (H * d_h) → ℝ) → Fin N → Fin (H * d_h) → ℝ}
    (inp : PreparedMultimodalInput N (H * d_h) V v0Fn)
    (cfg : MultiHeadFullMixerV66Config N H d_h) :
    SeqShearLayer (Fin (N * (H * d_h)) → BitVec 64) :=
  { F := fun r => flattenRail (fun t c =>
      checkedRoundQ30 (v66MultiHeadConcreteMixer inp.mmMeta cfg inp.lexical inp.v0
        (fun s => dequantQ30Vec (unflattenRail r s)) t c))
    G := fun r => flattenRail (fun t c =>
      checkedRoundQ30 (cfg.ffnFn (dequantQ30Vec (unflattenRail r t)) c)) }

/-- Concrete depth-`L` checked reversible stack directly consuming `PreparedMultimodalInput`. -/
noncomputable def checkedPreparedFlatLayers {N H d_h V : ℕ}
    {v0Fn : (Fin N → Fin (H * d_h) → ℝ) → Fin N → Fin (H * d_h) → ℝ}
    (inp : PreparedMultimodalInput N (H * d_h) V v0Fn)
    (cfgs : List (MultiHeadFullMixerV66Config N H d_h)) :
    List (SeqShearLayer (Fin (N * (H * d_h)) → BitVec 64)) :=
  cfgs.map (checkedPreparedLayer inp)

/-- Signed 64-bit integer addition non-overflow predicate (`[-2^63, 2^63 - 1]`, closes R5-L2). -/
def Int64AddInRange (a b : BitVec 64) : Prop :=
  (-((2 : ℤ) ^ (63 : ℕ))) ≤ a.toInt + b.toInt ∧ a.toInt + b.toInt < (2 : ℤ) ^ (63 : ℕ)

/-- When `a.toInt + b.toInt ∈ [-2^63, 2^63)`, `BitVec 64` addition equals exact signed integer
addition with ZERO modular wraparound (closes R5-L2!). -/
theorem bv64_add_toInt_exact {a b : BitVec 64} (h : Int64AddInRange a b) :
    (a + b).toInt = a.toInt + b.toInt := by
  rw [BitVec.toInt_add, Int.bmod_def]
  have h1 := h.1
  have h2 := h.2
  norm_num at h1 h2 ⊢
  omega

/-- **Checked In-Range Execution Predicate (`P0-9`, closes Astra R4 §3.3 & R5-L2):**
Inductively checks EVERY quantization bound (`|val * 2^30| < 2^62`) AND EVERY signed 64-bit rail
addition (`src + qf`, `qf + qg`, and `dst + (qf + qg)`) across all `L` layers of the concrete
multi-head stack, mathematically excluding signed rail wraparound (including R5's 5-layer witness)! -/
def CheckedStackInRange {N H d_h V : ℕ}
    {v0Fn : (Fin N → Fin (H * d_h) → ℝ) → Fin N → Fin (H * d_h) → ℝ}
    (inp : PreparedMultimodalInput N (H * d_h) V v0Fn) :
    ℕ → List (MultiHeadFullMixerV66Config N H d_h) →
      (Fin (N * (H * d_h)) → BitVec 64) × (Fin (N * (H * d_h)) → BitVec 64) → Prop
  | _, [], _ => True
  | idx, cfg :: rest, (u, v) =>
    let L := checkedPreparedLayer inp cfg
    let src := if idx % 2 = 0 then v else u
    let dst := if idx % 2 = 0 then u else v
    let qf := L.F src
    let mid := src + qf
    let qg := L.G mid
    let dq := qf + qg
    (∀ t c, |v66MultiHeadConcreteMixer inp.mmMeta cfg inp.lexical inp.v0
        (fun s => dequantQ30Vec (unflattenRail src s)) t c * (2 : ℝ) ^ (30 : ℕ)| < (2 : ℝ) ^ (62 : ℕ)) ∧
    (∀ t c, Int64AddInRange (unflattenRail src t c) (unflattenRail qf t c)) ∧
    (∀ t c, |cfg.ffnFn (dequantQ30Vec (unflattenRail mid t)) c * (2 : ℝ) ^ (30 : ℕ)| < (2 : ℝ) ^ (62 : ℕ)) ∧
    (∀ t c, Int64AddInRange (unflattenRail qf t c) (unflattenRail qg t c)) ∧
    (∀ t c, Int64AddInRange (unflattenRail dst t c) (unflattenRail dq t c)) ∧
    CheckedStackInRange inp (idx + 1) rest (seqShearStepFwd idx L (u, v))

/-- Exact mathematical `ℤ` rail evolution (no modular reduction) mirroring `seqShearForward` for
proving complete stack-wide signed integer exactness (`closes R5-L2`). -/
noncomputable def exactIntRailAdvance {N H d_h V : ℕ}
    {v0Fn : (Fin N → Fin (H * d_h) → ℝ) → Fin N → Fin (H * d_h) → ℝ}
    (inp : PreparedMultimodalInput N (H * d_h) V v0Fn) :
    ℕ → List (MultiHeadFullMixerV66Config N H d_h) →
      (Fin N → Fin (H * d_h) → ℤ) × (Fin N → Fin (H * d_h) → ℤ) →
      (Fin N → Fin (H * d_h) → ℤ) × (Fin N → Fin (H * d_h) → ℤ)
  | _, [], uv => uv
  | idx, cfg :: rest, (uZ, vZ) =>
    let srcZ := if idx % 2 = 0 then vZ else uZ
    let dstZ := if idx % 2 = 0 then uZ else vZ
    let srcR : Fin N → Fin (H * d_h) → ℝ := fun t c => (srcZ t c : ℝ) / (2 : ℝ) ^ (30 : ℕ)
    let dfZ : Fin N → Fin (H * d_h) → ℤ := fun t c =>
      roundNearestEven (v66MultiHeadConcreteMixer inp.mmMeta cfg inp.lexical inp.v0 srcR t c * (2 : ℝ) ^ (30 : ℕ))
    let midR : Fin N → Fin (H * d_h) → ℝ := fun t c => ((srcZ t c + dfZ t c : ℤ) : ℝ) / (2 : ℝ) ^ (30 : ℕ)
    let dgZ : Fin N → Fin (H * d_h) → ℤ := fun t c =>
      roundNearestEven (cfg.ffnFn (midR t) c * (2 : ℝ) ^ (30 : ℕ))
    let dstZ' : Fin N → Fin (H * d_h) → ℤ := fun t c => dstZ t c + (dfZ t c + dgZ t c)
    let nextUV := if idx % 2 = 0 then (dstZ', vZ) else (uZ, dstZ')
    exactIntRailAdvance inp (idx + 1) rest nextUV

/-- Recursive per-layer non-wraparound refinement across ALL `L` layers of `cfgs`:
proves BOTH exact quantization AND exact signed-integer intermediate/destination rail additions! -/
def CheckedStackAllExact {N H d_h V : ℕ}
    {v0Fn : (Fin N → Fin (H * d_h) → ℝ) → Fin N → Fin (H * d_h) → ℝ}
    (inp : PreparedMultimodalInput N (H * d_h) V v0Fn) :
    ℕ → List (MultiHeadFullMixerV66Config N H d_h) →
      (Fin (N * (H * d_h)) → BitVec 64) × (Fin (N * (H * d_h)) → BitVec 64) → Prop
  | _, [], _ => True
  | idx, cfg :: rest, (u, v) =>
    let L := checkedPreparedLayer inp cfg
    let src := if idx % 2 = 0 then v else u
    let dst := if idx % 2 = 0 then u else v
    let qf := L.F src
    let mid := src + qf
    let qg := L.G mid
    let dq := qf + qg
    (∀ t c, (unflattenRail qf t c).toInt =
      roundNearestEven (v66MultiHeadConcreteMixer inp.mmMeta cfg inp.lexical inp.v0
        (fun s => dequantQ30Vec (unflattenRail src s)) t c * (2 : ℝ) ^ (30 : ℕ))) ∧
    (∀ t c, (unflattenRail mid t c).toInt =
      (unflattenRail src t c).toInt + (unflattenRail qf t c).toInt) ∧
    (∀ t c, (unflattenRail qg t c).toInt =
      roundNearestEven (cfg.ffnFn (dequantQ30Vec (unflattenRail mid t)) c * (2 : ℝ) ^ (30 : ℕ))) ∧
    (∀ t c, (unflattenRail dq t c).toInt =
      (unflattenRail qf t c).toInt + (unflattenRail qg t c).toInt) ∧
    (∀ t c, (unflattenRail (dst + dq) t c).toInt =
      (unflattenRail dst t c).toInt + ((unflattenRail qf t c).toInt + (unflattenRail qg t c).toInt)) ∧
    CheckedStackAllExact inp (idx + 1) rest (seqShearStepFwd idx L (u, v))

/-- Under `inp.hx0_bound` + `CheckedStackInRange`, EVERY initial coordinate, EVERY layer's `qf`/`qg`
quantization, AND EVERY intermediate (`src + qf`) and destination (`dst + (qf + qg)`) signed 64-bit
addition equals exact mathematical `ℤ` arithmetic with ZERO wraparound (`closes R5-L2`)! -/
theorem checkedStack_no_wraparound {N H d_h V : ℕ}
    {v0Fn : (Fin N → Fin (H * d_h) → ℝ) → Fin N → Fin (H * d_h) → ℝ}
    (inp : PreparedMultimodalInput N (H * d_h) V v0Fn)
    (idx : ℕ) (cfgs : List (MultiHeadFullMixerV66Config N H d_h))
    (uv : (Fin (N * (H * d_h)) → BitVec 64) × (Fin (N * (H * d_h)) → BitVec 64))
    (hin : CheckedStackInRange inp idx cfgs uv) :
    (∀ t c, (checkedRoundQ30 (inp.x0 t c)).toInt = roundNearestEven (inp.x0 t c * (2 : ℝ) ^ (30 : ℕ))) ∧
    CheckedStackAllExact inp idx cfgs uv ∧
    (let uvEnd := seqShearForward idx (checkedPreparedFlatLayers inp cfgs) uv
     let zInit := (fun t c => (unflattenRail uv.1 t c).toInt, fun t c => (unflattenRail uv.2 t c).toInt)
     let zEnd := exactIntRailAdvance inp idx cfgs zInit
     (∀ t c, (unflattenRail uvEnd.1 t c).toInt = zEnd.1 t c) ∧
     (∀ t c, (unflattenRail uvEnd.2 t c).toInt = zEnd.2 t c)) := by
  refine ⟨fun t c => (checkedRoundQ30_exact (inp.hx0_bound t c)).1, ?_, ?_⟩
  · induction cfgs generalizing idx uv with
    | nil => trivial
    | cons cfg rest ih =>
      rcases uv with ⟨u, v⟩
      rcases hin with ⟨hf, hmid, hg, hdq, hdst, hrest⟩
      refine ⟨fun t c => ?_, fun t c => ?_, fun t c => ?_, fun t c => ?_, fun t c => ?_, ih (idx + 1) _ hrest⟩
      · simp only [checkedPreparedLayer, unflatten_flattenRail]
        exact (checkedRoundQ30_exact (hf t c)).1
      · exact bv64_add_toInt_exact (hmid t c)
      · simp only [checkedPreparedLayer, unflatten_flattenRail]
        exact (checkedRoundQ30_exact (hg t c)).1
      · exact bv64_add_toInt_exact (hdq t c)
      · exact (bv64_add_toInt_exact (hdst t c)).trans (congrArg _ (bv64_add_toInt_exact (hdq t c)))
  · induction cfgs generalizing idx uv with
    | nil =>
      rcases uv with ⟨u, v⟩
      exact ⟨fun _ _ => rfl, fun _ _ => rfl⟩
    | cons cfg rest ih =>
      rcases uv with ⟨u, v⟩
      rcases hin with ⟨hf, hmid, hg, hdq, hdst, hrest⟩
      set L := checkedPreparedLayer inp cfg
      have hqf_eq : ∀ t c, (unflattenRail (L.F (if idx % 2 = 0 then v else u)) t c).toInt =
          roundNearestEven (v66MultiHeadConcreteMixer inp.mmMeta cfg inp.lexical inp.v0
            (fun s => dequantQ30Vec (unflattenRail (if idx % 2 = 0 then v else u) s)) t c * (2 : ℝ) ^ (30 : ℕ)) := by
        intro t c
        simp only [L, checkedPreparedLayer, unflatten_flattenRail]
        exact (checkedRoundQ30_exact (hf t c)).1
      have hmid_eq : ∀ t c, (unflattenRail ((if idx % 2 = 0 then v else u) + L.F (if idx % 2 = 0 then v else u)) t c).toInt =
          (unflattenRail (if idx % 2 = 0 then v else u) t c).toInt +
            (unflattenRail (L.F (if idx % 2 = 0 then v else u)) t c).toInt := fun t c =>
        bv64_add_toInt_exact (hmid t c)
      have hqg_eq : ∀ t c, (unflattenRail (L.G ((if idx % 2 = 0 then v else u) + L.F (if idx % 2 = 0 then v else u))) t c).toInt =
          roundNearestEven (cfg.ffnFn (dequantQ30Vec (unflattenRail ((if idx % 2 = 0 then v else u) + L.F (if idx % 2 = 0 then v else u)) t)) c * (2 : ℝ) ^ (30 : ℕ)) := by
        intro t c
        simp only [L, checkedPreparedLayer, unflatten_flattenRail]
        exact (checkedRoundQ30_exact (hg t c)).1
      have hdst_eq : ∀ t c, (unflattenRail ((if idx % 2 = 0 then u else v) + (L.F (if idx % 2 = 0 then v else u) + L.G ((if idx % 2 = 0 then v else u) + L.F (if idx % 2 = 0 then v else u)))) t c).toInt =
          (unflattenRail (if idx % 2 = 0 then u else v) t c).toInt +
            ((unflattenRail (L.F (if idx % 2 = 0 then v else u)) t c).toInt +
              (unflattenRail (L.G ((if idx % 2 = 0 then v else u) + L.F (if idx % 2 = 0 then v else u))) t c).toInt) := by
        intro t c
        have h1 := bv64_add_toInt_exact (hdst t c)
        have h2 := bv64_add_toInt_exact (hdq t c)
        exact h1.trans (congrArg _ h2)
      have hrec := ih (idx + 1) (seqShearStepFwd idx L (u, v)) hrest
      have hsrcR : (fun s => dequantQ30Vec (unflattenRail (if idx % 2 = 0 then v else u) s)) =
          (fun t c => ((if idx % 2 = 0 then (fun t c => (unflattenRail v t c).toInt) else (fun t c => (unflattenRail u t c).toInt)) t c : ℝ) / (2 : ℝ) ^ (30 : ℕ)) := by
        funext t c; split_ifs <;> rfl
      have hmidR : (fun t => dequantQ30Vec (unflattenRail ((if idx % 2 = 0 then v else u) + L.F (if idx % 2 = 0 then v else u)) t)) =
          (fun t c => (((if idx % 2 = 0 then (fun t c => (unflattenRail v t c).toInt) else (fun t c => (unflattenRail u t c).toInt)) t c +
            roundNearestEven (v66MultiHeadConcreteMixer inp.mmMeta cfg inp.lexical inp.v0
              (fun t c => ((if idx % 2 = 0 then (fun t c => (unflattenRail v t c).toInt) else (fun t c => (unflattenRail u t c).toInt)) t c : ℝ) / (2 : ℝ) ^ (30 : ℕ)) t c * (2 : ℝ) ^ (30 : ℕ)) : ℤ) : ℝ) / (2 : ℝ) ^ (30 : ℕ)) := by
        funext t c
        unfold dequantQ30Vec dequantQ30Val
        rw [hmid_eq t c, hqf_eq t c, hsrcR]
        split_ifs <;> rfl
      have hstepZ : (fun t c => (unflattenRail (seqShearStepFwd idx L (u, v)).1 t c).toInt,
                     fun t c => (unflattenRail (seqShearStepFwd idx L (u, v)).2 t c).toInt) =
          (if idx % 2 = 0 then
            (fun t c => (unflattenRail u t c).toInt +
              (roundNearestEven (v66MultiHeadConcreteMixer inp.mmMeta cfg inp.lexical inp.v0
                (fun t c => ((unflattenRail v t c).toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ)) t c * (2 : ℝ) ^ (30 : ℕ)) +
               roundNearestEven (cfg.ffnFn (fun c => (((unflattenRail v t c).toInt +
                roundNearestEven (v66MultiHeadConcreteMixer inp.mmMeta cfg inp.lexical inp.v0
                  (fun t c => ((unflattenRail v t c).toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ)) t c * (2 : ℝ) ^ (30 : ℕ)) : ℤ) : ℝ) / (2 : ℝ) ^ (30 : ℕ)) c * (2 : ℝ) ^ (30 : ℕ))),
             fun t c => (unflattenRail v t c).toInt)
           else
            (fun t c => (unflattenRail u t c).toInt,
             fun t c => (unflattenRail v t c).toInt +
              (roundNearestEven (v66MultiHeadConcreteMixer inp.mmMeta cfg inp.lexical inp.v0
                (fun t c => ((unflattenRail u t c).toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ)) t c * (2 : ℝ) ^ (30 : ℕ)) +
               roundNearestEven (cfg.ffnFn (fun c => (((unflattenRail u t c).toInt +
                roundNearestEven (v66MultiHeadConcreteMixer inp.mmMeta cfg inp.lexical inp.v0
                  (fun t c => ((unflattenRail u t c).toInt : ℝ) / (2 : ℝ) ^ (30 : ℕ)) t c * (2 : ℝ) ^ (30 : ℕ)) : ℤ) : ℝ) / (2 : ℝ) ^ (30 : ℕ)) c * (2 : ℝ) ^ (30 : ℕ))))) := by
        split_ifs with hpar
        · ext t c
          · simp only [seqShearStepFwd, hpar, ↓reduceIte, seqShearEvenFwd, seqShearDelta]
            have hd := hdst_eq t c; simp only [hpar, ↓reduceIte] at hd
            have hq := hqf_eq t c; simp only [hpar, ↓reduceIte] at hq
            have hg' := hqg_eq t c; simp only [hpar, ↓reduceIte] at hg'
            have hm := hmidR; simp only [hpar, ↓reduceIte] at hm
            rw [hd, hq, hg', congrFun hm t]; rfl
          · simp only [seqShearStepFwd, hpar, ↓reduceIte, seqShearEvenFwd]
        · ext t c
          · simp only [seqShearStepFwd, hpar, ↓reduceIte, seqShearOddFwd]
          · simp only [seqShearStepFwd, hpar, ↓reduceIte, seqShearOddFwd, seqShearDelta]
            have hd := hdst_eq t c; simp only [hpar, ↓reduceIte] at hd
            have hq := hqf_eq t c; simp only [hpar, ↓reduceIte] at hq
            have hg' := hqg_eq t c; simp only [hpar, ↓reduceIte] at hg'
            have hm := hmidR; simp only [hpar, ↓reduceIte] at hm
            rw [hd, hq, hg', congrFun hm t]; rfl
      change (∀ t c, (unflattenRail (seqShearForward (idx + 1) (checkedPreparedFlatLayers inp rest)
          (seqShearStepFwd idx L (u, v))).1 t c).toInt =
        (exactIntRailAdvance inp idx (cfg :: rest)
          (fun t c => (unflattenRail u t c).toInt, fun t c => (unflattenRail v t c).toInt)).1 t c) ∧
        (∀ t c, (unflattenRail (seqShearForward (idx + 1) (checkedPreparedFlatLayers inp rest)
          (seqShearStepFwd idx L (u, v))).2 t c).toInt =
        (exactIntRailAdvance inp idx (cfg :: rest)
          (fun t c => (unflattenRail u t c).toInt, fun t c => (unflattenRail v t c).toInt)).2 t c)
      unfold exactIntRailAdvance
      dsimp only
      have hstepZ' : (fun t c => (unflattenRail (seqShearStepFwd idx L (u, v)).1 t c).toInt,
                      fun t c => (unflattenRail (seqShearStepFwd idx L (u, v)).2 t c).toInt) =
          (if idx % 2 = 0 then
            (fun t c => (if idx % 2 = 0 then fun t c => (unflattenRail u t c).toInt else fun t c => (unflattenRail v t c).toInt) t c +
              (roundNearestEven (v66MultiHeadConcreteMixer inp.mmMeta cfg inp.lexical inp.v0
                (fun t c => ((if idx % 2 = 0 then fun t c => (unflattenRail v t c).toInt else fun t c => (unflattenRail u t c).toInt) t c : ℝ) / (2 : ℝ) ^ (30 : ℕ)) t c * (2 : ℝ) ^ (30 : ℕ)) +
               roundNearestEven (cfg.ffnFn (fun c => (((if idx % 2 = 0 then fun t c => (unflattenRail v t c).toInt else fun t c => (unflattenRail u t c).toInt) t c +
                roundNearestEven (v66MultiHeadConcreteMixer inp.mmMeta cfg inp.lexical inp.v0
                  (fun t c => ((if idx % 2 = 0 then fun t c => (unflattenRail v t c).toInt else fun t c => (unflattenRail u t c).toInt) t c : ℝ) / (2 : ℝ) ^ (30 : ℕ)) t c * (2 : ℝ) ^ (30 : ℕ)) : ℤ) : ℝ) / (2 : ℝ) ^ (30 : ℕ)) c * (2 : ℝ) ^ (30 : ℕ))),
             fun t c => (unflattenRail v t c).toInt)
           else
            (fun t c => (unflattenRail u t c).toInt,
             fun t c => (if idx % 2 = 0 then fun t c => (unflattenRail u t c).toInt else fun t c => (unflattenRail v t c).toInt) t c +
              (roundNearestEven (v66MultiHeadConcreteMixer inp.mmMeta cfg inp.lexical inp.v0
                (fun t c => ((if idx % 2 = 0 then fun t c => (unflattenRail v t c).toInt else fun t c => (unflattenRail u t c).toInt) t c : ℝ) / (2 : ℝ) ^ (30 : ℕ)) t c * (2 : ℝ) ^ (30 : ℕ)) +
               roundNearestEven (cfg.ffnFn (fun c => (((if idx % 2 = 0 then fun t c => (unflattenRail v t c).toInt else fun t c => (unflattenRail u t c).toInt) t c +
                roundNearestEven (v66MultiHeadConcreteMixer inp.mmMeta cfg inp.lexical inp.v0
                  (fun t c => ((if idx % 2 = 0 then fun t c => (unflattenRail v t c).toInt else fun t c => (unflattenRail u t c).toInt) t c : ℝ) / (2 : ℝ) ^ (30 : ℕ)) t c * (2 : ℝ) ^ (30 : ℕ)) : ℤ) : ℝ) / (2 : ℝ) ^ (30 : ℕ)) c * (2 : ℝ) ^ (30 : ℕ))))) := by
        split_ifs with hpar <;> simpa [hpar] using hstepZ
      rw [← hstepZ']
      exact hrec

/-- Concrete decoded rail mean computed DIRECTLY from a validated `PreparedMultimodalInput`
using concrete `dequantQ30Vec` and `dequantQ30Avg` (`(q_u + q_v) / 2`). -/
noncomputable def checkedPreparedRailMean {N H d_h V : ℕ}
    {v0Fn : (Fin N → Fin (H * d_h) → ℝ) → Fin N → Fin (H * d_h) → ℝ}
    (inp : PreparedMultimodalInput N (H * d_h) V v0Fn)
    (startIdx : ℕ) (cfgs : List (MultiHeadFullMixerV66Config N H d_h)) (t : Fin N) :
    Fin (H * d_h) → ℝ :=
  let stEnd := packedAdvance startIdx (checkedPreparedFlatLayers inp cfgs) (checkedPackInitial inp.x0q inp.x0q)
  let uv := unpackRailState stEnd
  dequantQ30Avg (unflattenRail uv.1 t, unflattenRail uv.2 t)

/-- Concrete terminal RMSNorm applied pointwise to `checkedPreparedRailMean`, matching Python
`h_full = self.norm_f((state.u + state.v) * 0.5)` (`closes R5-L3`)! -/
noncomputable def checkedPreparedNormMean {N H d_h V : ℕ}
    {v0Fn : (Fin N → Fin (H * d_h) → ℝ) → Fin N → Fin (H * d_h) → ℝ}
    (inp : PreparedMultimodalInput N (H * d_h) V v0Fn)
    (startIdx : ℕ) (cfgs : List (MultiHeadFullMixerV66Config N H d_h))
    (εNormF : ℝ) (gNormF : Fin (H * d_h) → ℝ) (t : Fin N) :
    Fin (H * d_h) → ℝ :=
  fun c => gNormF c * rmsNorm εNormF (checkedPreparedRailMean inp startIdx cfgs t) c

/-- **Checked Guarded Multi-Head End-to-End Chord v6.6 Refinement Theorem (closes Astra R4 §3.1–§3.3 & R5-L1–L3!):**
Directly consumes validated `PreparedMultimodalInput` instances (requiring BOTH `ValidSchedule mi`
AND `ValidSchedule mmMeta` + `EventAligned` ordered bijective raw-text coverage + `quantizedPointwiseAnchor`),
a depth-`L` stack of multi-head pre-RMSNorm `MultiHeadFullMixerV66Config` layers with derived protection
masks `(h < nProtected) && !isText`, concrete `dequantQ30Vec`/`dequantQ30Avg`, terminal `norm_f`
(`checkedPreparedNormMean`), and `CheckedStackInRange` guards covering EVERY quantization AND EVERY
signed 64-bit intermediate & destination rail addition, proving simultaneously:
  (a) **Ordered bijective raw-text coverage** (no shifted/dropped text boundaries!),
  (b) **Complete stack-wide signed `BitVec 64` non-wraparound** (every `x0q`, `qf`, `qg`, `src+qf`,
      `qf+qg`, `dst+(qf+qg)` AND final rails equal exact mathematical `ℤ` `exactIntRailAdvance`!),
  (c) **End-to-end joint `(rawFeat, rawTok)` observable-logit causality** through terminal `norm_f`,
  (d) **Bit-exact packed Q30 reversibility** recovering `(inp.x0q, inp.x0q)`, AND
  (e) **Computable per-head Euclidean paging error certificate** over joint normalized rail + fine memory! -/
theorem v66_checked_prepared_multimodal_refinement
    {Nraw N H d_h dF V K dK dMem : ℕ} {F P : Type*} [Fintype F]
    [LinearOrder P] [DecidableEq P]
    {mi : Fin Nraw → EventMeta} {mmMeta : Fin N → EventMeta} {mFine : F → EventMeta}
    {srcOf : Fin N → Fin Nraw}
    (hrawSched : ValidSchedule mi)
    (halign : EventAligned mi mmMeta srcOf)
    (hsched : ValidSchedule mmMeta)
    (stemEnc : (Fin Nraw → ℝ) → Fin N → Fin (H * d_h) → ℝ)
    (hstemSpan : ∀ x y j,
      (∀ i, (mi i).doc = (mmMeta j).doc ∧ (mi i).event = (mmMeta j).event ∧
            (mi i).span = (mmMeta j).span ∧ (mi i).completed = true → x i = y i) →
      stemEnc x j = stemEnc y j)
    (fineEnc : (Fin Nraw → ℝ) → F → Fin dF → ℝ)
    (hfineSpan : ∀ x y f,
      (∀ i, (mi i).doc = (mFine f).doc ∧ (mi i).event = (mFine f).event ∧
            (mi i).span = (mFine f).span ∧ (mi i).completed = true → x i = y i) →
      fineEnc x f = fineEnc y f)
    (εAnc : ℝ) (gAnc : Fin (H * d_h) → ℝ) (Wv0 : Fin (H * d_h) → Fin (H * d_h) → ℝ)
    (hV : V ≤ 16383)
    (startIdx : ℕ) (cfgs : List (MultiHeadFullMixerV66Config N H d_h))
    (εNormF : ℝ) (gNormF : Fin (H * d_h) → ℝ)
    (W_head : Fin V → Fin (H * d_h) → ℝ)
    (bucketOf : Sum (Fin N) F → P) (kBudget : ℕ)
    (uFn τFn : Fin K → (Fin (H * d_h) → ℝ) → ℝ)
    (qProj : Fin K → (Fin (H * d_h) → ℝ) → Fin dK → ℝ)
    (ωRail : Fin K → (Fin (H * d_h) → ℝ) → ℝ) (ωFine : Fin K → (Fin dF → ℝ) → ℝ)
    (kRail : Fin K → (Fin (H * d_h) → ℝ) → Fin dK → ℝ) (kFine : Fin K → (Fin dF → ℝ) → Fin dK → ℝ)
    (vRail : Fin K → (Fin (H * d_h) → ℝ) → Fin dMem → ℝ) (vFine : Fin K → (Fin dF → ℝ) → Fin dMem → ℝ)
    (M : ℝ) (hM : 0 ≤ M)
    (huPos : ∀ head h, 0 < uFn head h)
    (hτNN : ∀ head h, 0 ≤ τFn head h)
    (hωRPos : ∀ head h, 0 < ωRail head h) (hωFPos : ∀ head f, 0 < ωFine head f)
    (hvRBound : ∀ head h, normSq (vRail head h) ≤ M ^ 2)
    (hvFBound : ∀ head f, normSq (vFine head f) ≤ M ^ 2)
    (fusion : (Fin (H * d_h) → ℝ) → (Fin K → Fin dMem → ℝ) → Fin (H * d_h) → ℝ)
    (wrTerm wkTerm : Fin (H * d_h) → ℝ) (bkTerm : ℝ) (BTerm : Fin 3 → Fin 2 → ℝ) (γTerm : ℝ)
    -- Two guarded prepared raw multimodal inputs
    (rawFeat₁ rawFeat₂ : Fin Nraw → ℝ) (rawTok₁ rawTok₂ : Fin Nraw → ℕ)
    (hbound₁ : ∀ t c, |stemEnc rawFeat₁ t c * (2 : ℝ) ^ (30 : ℕ)| < (2 : ℝ) ^ (62 : ℕ))
    (hbound₂ : ∀ t c, |stemEnc rawFeat₂ t c * (2 : ℝ) ^ (30 : ℕ)| < (2 : ℝ) ^ (62 : ℕ))
    (hvocab₁ : ∀ j, (mmMeta j).isText = true → rawTok₁ (srcOf j) < V)
    (hvocab₂ : ∀ j, (mmMeta j).isText = true → rawTok₂ (srcOf j) < V) :
    let hstem := completedSpanEncoder_local stemEnc hstemSpan
    let inp₁ := prepareMultimodalStream hrawSched halign hsched stemEnc hstem εAnc gAnc Wv0 rawFeat₁ rawTok₁ hV hbound₁ hvocab₁
    let inp₂ := prepareMultimodalStream hrawSched halign hsched stemEnc hstem εAnc gAnc Wv0 rawFeat₂ rawTok₂ hV hbound₂ hvocab₂
    let evalLogits := fun (inp : PreparedMultimodalInput N (H * d_h) V (quantizedPointwiseAnchor εAnc gAnc Wv0))
        (rf : Fin Nraw → ℝ) (t : Fin N) =>
      let Hnorm := checkedPreparedNormMean inp startIdx cfgs εNormF gNormF
      let sem := fun head : Fin K =>
        concreteJointSemanticRead mmMeta mFine (fun _ => Hnorm) fineEnc bucketOf kBudget
          (uFn head) (τFn head) (qProj head) (ωRail head) (ωFine head)
          (kRail head) (kFine head) (vRail head) (vFine head) rf t
      let extH : ℕ → Fin (H * d_h) → ℝ := fun i => if hi : i < N then Hnorm ⟨i, hi⟩ else 0
      let lexB : Fin V → ℝ := v66DeepBonus wrTerm BTerm γTerm inp.lexical extH
        (fun i => sigmoid (vecDot wkTerm (extH i) + bkTerm)) t.val
      terminalFusedLogits W_head (Hnorm t) sem fusion lexB
    -- (a) Ordered bijective raw-text coverage (every raw text token uniquely preserved in order)
    (∀ r : Fin Nraw, (mi r).isText = true → ∃! j : Fin N, (mmMeta j).isText = true ∧ srcOf j = r) ∧
    -- (b) Complete stack-wide signed BitVec 64 non-wraparound (quantize + all intermediate/dst additions + final rails)
    (CheckedStackInRange inp₁ startIdx cfgs (inp₁.x0q, inp₁.x0q) →
      (∀ t c, (checkedRoundQ30 (inp₁.x0 t c)).toInt = roundNearestEven (inp₁.x0 t c * (2 : ℝ) ^ (30 : ℕ))) ∧
      CheckedStackAllExact inp₁ startIdx cfgs (inp₁.x0q, inp₁.x0q) ∧
      (let uvEnd := seqShearForward startIdx (checkedPreparedFlatLayers inp₁ cfgs) (inp₁.x0q, inp₁.x0q)
       let zInit := (fun t c => (unflattenRail inp₁.x0q t c).toInt, fun t c => (unflattenRail inp₁.x0q t c).toInt)
       let zEnd := exactIntRailAdvance inp₁ startIdx cfgs zInit
       (∀ t c, (unflattenRail uvEnd.1 t c).toInt = zEnd.1 t c) ∧
       (∀ t c, (unflattenRail uvEnd.2 t c).toInt = zEnd.2 t c))) ∧
    -- (c) End-to-end joint observable-logit causality in (rawFeat, rawTok) through terminal RMSNorm
    (∀ t : Fin N,
      (∀ r : Fin Nraw, Permits (mmMeta t) (mi r) → rawFeat₁ r = rawFeat₂ r ∧ rawTok₁ r = rawTok₂ r) →
      evalLogits inp₁ rawFeat₁ t = evalLogits inp₂ rawFeat₂ t) ∧
    -- (d) Bit-exact packed Q30 reversibility recovering (inp₁.x0q, inp₁.x0q)
    (unpackRailState (packedInvert startIdx (checkedPreparedFlatLayers inp₁ cfgs)
      (packedAdvance startIdx (checkedPreparedFlatLayers inp₁ cfgs)
        (checkedPackInitial inp₁.x0q inp₁.x0q))) = (inp₁.x0q, inp₁.x0q)) ∧
    -- (e) Computable Euclidean paging error certificate on normalized Hnorm + fine memory
    (∀ (t : Fin N) (head : Fin K),
      let Hnorm := checkedPreparedNormMean inp₁ startIdx cfgs εNormF gNormF
      let R := visibleJointRecords mmMeta mFine t
      let ht := Hnorm t
      let ω : Sum (Fin N) F → ℝ := Sum.elim (fun i => ωRail head (Hnorm i)) (fun f => ωFine head (fineEnc rawFeat₁ f))
      let k : Sum (Fin N) F → Fin dK → ℝ := Sum.elim (fun i => kRail head (Hnorm i)) (fun f => kFine head (fineEnc rawFeat₁ f))
      let v : Sum (Fin N) F → Fin dMem → ℝ := Sum.elim (fun i => vRail head (Hnorm i)) (fun f => vFine head (fineEnc rawFeat₁ f))
      let pages := visiblePageIds R bucketOf
      let pageOf := buildVisiblePageOf R bucketOf ω k v
      let opened := selectTopPages (fun c => pageScoreHi (τFn head ht) (qProj head ht) (pageOf c)) kBudget pages
      let semRead := concreteJointSemanticRead mmMeta mFine (fun _ => Hnorm) fineEnc bucketOf kBudget
          (uFn head) (τFn head) (qProj head) (ωRail head) (ωFine head)
          (kRail head) (kFine head) (vRail head) (vFine head) rawFeat₁ t
      normSq (vecSub semRead
        (visibleDenseRetrieval R (uFn head ht) ω (fun j => τFn head ht * vecDot (qProj head ht) (k j)) v)) ≤
      min (4 * M ^ 2)
        ((2 * M * pagedTailUncertainty pages opened pageOf (τFn head ht) (qProj head ht) /
          pagedZLowerBound pages opened pageOf (uFn head ht) (τFn head ht) (qProj head ht) ω k) ^ 2)) := by
  dsimp only
  have hstem := completedSpanEncoder_local stemEnc hstemSpan
  have hfine := completedSpanEncoder_local fineEnc hfineSpan
  set inp₁ := prepareMultimodalStream hrawSched halign hsched stemEnc hstem εAnc gAnc Wv0 rawFeat₁ rawTok₁ hV hbound₁ hvocab₁
  set inp₂ := prepareMultimodalStream hrawSched halign hsched stemEnc hstem εAnc gAnc Wv0 rawFeat₂ rawTok₂ hV hbound₂ hvocab₂
  have hrail_eq : ∀ (t : Fin N),
      (∀ r : Fin Nraw, Permits (mmMeta t) (mi r) → rawFeat₁ r = rawFeat₂ r ∧ rawTok₁ r = rawTok₂ r) →
      checkedPreparedRailMean inp₁ startIdx cfgs t = checkedPreparedRailMean inp₂ startIdx cfgs t := by
    intro t hraw
    have hv0_loc : ∀ j : Fin N, Permits (mmMeta t) (mmMeta j) → inp₁.v0 j = inp₂.v0 j := by
      intro j hj
      exact quantizedPointwiseAnchor_local hsched εAnc gAnc Wv0 (stemEnc rawFeat₁) (stemEnc rawFeat₂) j
        (fun k hk => hstem rawFeat₁ rawFeat₂ k (fun r hr => (hraw r (permits_trans (permits_trans hj hk) hr)).1))
    have hlex_loc : ∀ j : Fin N, Permits (mmMeta t) (mmMeta j) → inp₁.lexical j.val = inp₂.lexical j.val := by
      intro j hj
      exact (prepareMultimodalStream_local hrawSched halign hsched stemEnc hstem εAnc gAnc Wv0 t hraw).1 j hj |>.2.2.2
    have hstack : ∀ (ls : List (MultiHeadFullMixerV66Config N H d_h)) (sIdx : ℕ)
        (u₁ v₁ u₂ v₂ : Fin (N * (H * d_h)) → BitVec 64),
        (∀ j, Permits (mmMeta t) (mmMeta j) →
          unflattenRail u₁ j = unflattenRail u₂ j ∧ unflattenRail v₁ j = unflattenRail v₂ j) →
        let p₁ := seqShearForward sIdx (checkedPreparedFlatLayers inp₁ ls) (u₁, v₁)
        let p₂ := seqShearForward sIdx (checkedPreparedFlatLayers inp₂ ls) (u₂, v₂)
        unflattenRail p₁.1 t = unflattenRail p₂.1 t ∧ unflattenRail p₁.2 t = unflattenRail p₂.2 t := by
      intro ls
      induction ls with
      | nil => intro _ _ _ _ _ huv; exact huv t (permits_refl (hsched.all_completed t))
      | cons cfg rest ih =>
        intro sIdx u₁ v₁ u₂ v₂ huv
        set L1 := checkedPreparedLayer inp₁ cfg
        set L2 := checkedPreparedLayer inp₂ cfg
        have hF : ∀ a₁ a₂ (q : Fin N), Permits (mmMeta t) (mmMeta q) →
            (∀ k, Permits (mmMeta q) (mmMeta k) → unflattenRail a₁ k = unflattenRail a₂ k) →
            unflattenRail (L1.F a₁) q = unflattenRail (L2.F a₂) q := by
          intro a₁ a₂ q hq ha
          simp only [L1, L2, checkedPreparedLayer, unflatten_flattenRail]
          funext c; congr 1
          exact congrFun (v66MultiHeadConcreteMixer_congr hsched cfg inp₁.hdoc inp₂.hdoc q
            (fun k hk => ⟨congrArg dequantQ30Vec (ha k hk),
              hv0_loc k (permits_trans hq hk), hlex_loc k (permits_trans hq hk)⟩)) c
        have hG : ∀ a₁ a₂ (q : Fin N), unflattenRail a₁ q = unflattenRail a₂ q →
            unflattenRail (L1.G a₁) q = unflattenRail (L2.G a₂) q := by
          intro a₁ a₂ q ha
          simp only [L1, L2, checkedPreparedLayer, unflatten_flattenRail]
          funext c; rw [ha]
        have hstep : ∀ j, Permits (mmMeta t) (mmMeta j) →
            let p₁ := seqShearStepFwd sIdx L1 (u₁, v₁)
            let p₂ := seqShearStepFwd sIdx L2 (u₂, v₂)
            unflattenRail p₁.1 j = unflattenRail p₂.1 j ∧ unflattenRail p₁.2 j = unflattenRail p₂.2 j := by
          intro j hj
          have hadd : ∀ (a b : Fin (N * (H * d_h)) → BitVec 64) (q : Fin N) (c : Fin (H * d_h)),
              unflattenRail (a + b) q c = unflattenRail a q c + unflattenRail b q c := fun _ _ _ _ => rfl
          unfold seqShearStepFwd; split_ifs
          · unfold seqShearEvenFwd seqShearDelta; dsimp only
            have hfv := hF v₁ v₂ j hj (fun k hk => (huv k (permits_trans hj hk)).2)
            have hgv := hG (v₁ + L1.F v₁) (v₂ + L2.F v₂) j (by funext c; rw [hadd, hadd, congrFun (huv j hj).2 c, congrFun hfv c])
            refine ⟨?_, (huv j hj).2⟩
            funext c; rw [hadd, hadd, hadd, hadd, congrFun (huv j hj).1 c, congrFun hfv c, congrFun hgv c]
          · unfold seqShearOddFwd seqShearDelta; dsimp only
            have hfu := hF u₁ u₂ j hj (fun k hk => (huv k (permits_trans hj hk)).1)
            have hgu := hG (u₁ + L1.F u₁) (u₂ + L2.F u₂) j (by funext c; rw [hadd, hadd, congrFun (huv j hj).1 c, congrFun hfu c])
            refine ⟨(huv j hj).1, ?_⟩
            funext c; rw [hadd, hadd, hadd, hadd, congrFun (huv j hj).2 c, congrFun hfu c, congrFun hgu c]
        rcases h1 : seqShearStepFwd sIdx L1 (u₁, v₁) with ⟨u1', v1'⟩
        rcases h2 : seqShearStepFwd sIdx L2 (u₂, v₂) with ⟨u2', v2'⟩
        have huv' : ∀ j, Permits (mmMeta t) (mmMeta j) →
            unflattenRail u1' j = unflattenRail u2' j ∧ unflattenRail v1' j = unflattenRail v2' j := by
          intro j hj; have hst := hstep j hj; rw [h1, h2] at hst; exact hst
        have hrec := ih (sIdx + 1) u1' v1' u2' v2' huv'
        change unflattenRail (seqShearForward (sIdx + 1) (checkedPreparedFlatLayers inp₁ rest) (seqShearStepFwd sIdx L1 (u₁, v₁))).1 t =
          unflattenRail (seqShearForward (sIdx + 1) (checkedPreparedFlatLayers inp₂ rest) (seqShearStepFwd sIdx L2 (u₂, v₂))).1 t ∧
          unflattenRail (seqShearForward (sIdx + 1) (checkedPreparedFlatLayers inp₁ rest) (seqShearStepFwd sIdx L1 (u₁, v₁))).2 t =
          unflattenRail (seqShearForward (sIdx + 1) (checkedPreparedFlatLayers inp₂ rest) (seqShearStepFwd sIdx L2 (u₂, v₂))).2 t
        rw [h1, h2]; exact hrec
    have hinit : ∀ j, Permits (mmMeta t) (mmMeta j) →
        unflattenRail inp₁.x0q j = unflattenRail inp₂.x0q j := by
      intro j hj; funext c
      have hhd : 0 < H * d_h := Nat.lt_of_le_of_lt (Nat.zero_le c.val) c.isLt
      simp only [inp₁, inp₂, prepareMultimodalStream, unflattenRail, quantizeQ30Stream]
      have hdiv : (j.val * (H * d_h) + c.val) / (H * d_h) = j.val := by
        rw [Nat.mul_comm j.val _, Nat.mul_add_div hhd, Nat.div_eq_of_lt c.isLt, Nat.add_zero]
      have hmod : (j.val * (H * d_h) + c.val) % (H * d_h) = c.val := by
        rw [Nat.mul_comm j.val _, Nat.mul_add_mod, Nat.mod_eq_of_lt c.isLt]
      have hstem_j : stemEnc rawFeat₁ j = stemEnc rawFeat₂ j :=
        hstem rawFeat₁ rawFeat₂ j (fun r hr => (hraw r (permits_trans hj hr)).1)
      have hj_eq : (⟨(j.val * (H * d_h) + c.val) / (H * d_h), Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq (by
        have h1 : j.val * (H * d_h) + c.val < j.val * (H * d_h) + (H * d_h) := Nat.add_lt_add_left c.isLt _
        have h2 : (j.val + 1) * (H * d_h) ≤ N * (H * d_h) := Nat.mul_le_mul_right _ (Nat.succ_le_of_lt j.isLt)
        linarith) (Nat.mul_comm N (H * d_h)))⟩ : Fin N) = j := Fin.ext hdiv
      have hc_eq : (⟨(j.val * (H * d_h) + c.val) % (H * d_h), Nat.mod_lt _ hhd⟩ : Fin (H * d_h)) = c := Fin.ext hmod
      rw [hj_eq, hc_eq, hstem_j]
    have hst := hstack cfgs startIdx inp₁.x0q inp₁.x0q inp₂.x0q inp₂.x0q (fun j hj => ⟨hinit j hj, hinit j hj⟩)
    unfold checkedPreparedRailMean; dsimp only
    rw [packedAdvance_eq_wideAdvance, checkedPackInitial_exact, packedAdvance_eq_wideAdvance, checkedPackInitial_exact]
    dsimp only at hst; rw [hst.1, hst.2]
  have hnorm_eq : ∀ (t : Fin N),
      (∀ r : Fin Nraw, Permits (mmMeta t) (mi r) → rawFeat₁ r = rawFeat₂ r ∧ rawTok₁ r = rawTok₂ r) →
      checkedPreparedNormMean inp₁ startIdx cfgs εNormF gNormF t =
        checkedPreparedNormMean inp₂ startIdx cfgs εNormF gNormF t := by
    intro t hraw
    unfold checkedPreparedNormMean
    rw [hrail_eq t hraw]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · -- (a) Ordered bijective raw-text coverage
    intro r htr
    rcases halign.text_surj r htr with ⟨j, htj, hsrc⟩
    exact ⟨j, ⟨htj, hsrc⟩, fun j' ⟨htj', hsrc'⟩ => eventAligned_text_inj halign htj' htj (hsrc'.trans hsrc.symm)⟩
  · -- (b) Complete stack-wide signed BitVec 64 non-wraparound
    intro hin; exact checkedStack_no_wraparound inp₁ startIdx cfgs (inp₁.x0q, inp₁.x0q) hin
  · -- (c) End-to-end joint observable-logit causality through terminal RMSNorm
    intro t hraw
    have hHt := hnorm_eq t hraw
    have hSem : ∀ head : Fin K,
        concreteJointSemanticRead mmMeta mFine (fun _ => checkedPreparedNormMean inp₁ startIdx cfgs εNormF gNormF) fineEnc bucketOf kBudget
          (uFn head) (τFn head) (qProj head) (ωRail head) (ωFine head)
          (kRail head) (kFine head) (vRail head) (vFine head) rawFeat₁ t =
        concreteJointSemanticRead mmMeta mFine (fun _ => checkedPreparedNormMean inp₂ startIdx cfgs εNormF gNormF) fineEnc bucketOf kBudget
          (uFn head) (τFn head) (qProj head) (ωRail head) (ωFine head)
          (kRail head) (kFine head) (vRail head) (vFine head) rawFeat₂ t := by
      intro head; unfold concreteJointSemanticRead; dsimp only; rw [hHt]
      refine concretePagedRetrieval_congr (visibleJointRecords mmMeta mFine t) kBudget
        (uFn head (checkedPreparedNormMean inp₂ startIdx cfgs εNormF gNormF t))
        (τFn head (checkedPreparedNormMean inp₂ startIdx cfgs εNormF gNormF t))
        (qProj head (checkedPreparedNormMean inp₂ startIdx cfgs εNormF gNormF t))
        (fun _ _ => rfl) ?_ ?_ ?_
      · intro idx hidx
        have hp : Permits (mmMeta t) (Sum.elim mmMeta mFine idx) := (Finset.mem_filter.mp hidx).2
        cases idx with
        | inl i => simp [hnorm_eq i (fun r hr => hraw r (permits_trans hp hr))]
        | inr f => simp [hfine rawFeat₁ rawFeat₂ f (fun r hr => (hraw r (permits_trans hp hr)).1)]
      · intro idx hidx
        have hp : Permits (mmMeta t) (Sum.elim mmMeta mFine idx) := (Finset.mem_filter.mp hidx).2
        cases idx with
        | inl i => simp [hnorm_eq i (fun r hr => hraw r (permits_trans hp hr))]
        | inr f => simp [hfine rawFeat₁ rawFeat₂ f (fun r hr => (hraw r (permits_trans hp hr)).1)]
      · intro idx hidx
        have hp : Permits (mmMeta t) (Sum.elim mmMeta mFine idx) := (Finset.mem_filter.mp hidx).2
        cases idx with
        | inl i => simp [hnorm_eq i (fun r hr => hraw r (permits_trans hp hr))]
        | inr f => simp [hfine rawFeat₁ rawFeat₂ f (fun r hr => (hraw r (permits_trans hp hr)).1)]
    have hLex := v66DeepBonus_joint_congr (V := V) hsched inp₁.hdoc inp₂.hdoc
      (X₁ := checkedPreparedNormMean inp₁ startIdx cfgs εNormF gNormF)
      (X₂ := checkedPreparedNormMean inp₂ startIdx cfgs εNormF gNormF)
      wrTerm wkTerm bkTerm BTerm γTerm t
      (fun j hj => (prepareMultimodalStream_local hrawSched halign hsched stemEnc hstem εAnc gAnc Wv0 t hraw).1 j hj |>.2.2.2)
      (fun j hj => hnorm_eq j (fun r hr => hraw r (permits_trans hj hr)))
    dsimp only at hLex ⊢
    rw [hHt, funext hSem, funext hLex]
  · -- (d) Bit-exact packed Q30 reversibility
    rw [packedInvert_eq_wideInvert, packedAdvance_eq_wideAdvance,
      seqShearReverse_comp_forward, checkedPackInitial_exact]
  · -- (e) Computable Euclidean paging error certificate
    intro t head
    refine concretePagedRetrieval_cert (visibleJointRecords mmMeta mFine t) bucketOf kBudget
      (qProj head _) _ _ _ (huPos head _) (hτNN head _) hM ?_ ?_
    · intro idx _; cases idx with | inl i => exact hωRPos head _ | inr f => exact hωFPos head _
    · intro idx _; cases idx with | inl i => exact hvRBound head _ | inr f => exact hvFBound head _

end MultimodalReversibleV66

/-!
## Section 6: Clos-3 `16×16` Finite-Step Newton–Schulz Invariant & Typed Leg-Moment Accounting
-/
section Clos3PolarV66

/-- Standard cubic Newton–Schulz scalar singular-value map `φ(s) = (3s - s³) / 2` (`P1-12`). -/
noncomputable def nsCubicScalar (s : ℝ) : ℝ :=
  (3 * s - s ^ 3) / 2

/-- **Finite-Step Cubic Newton–Schulz Singular-Value Invariant (`P1-12`):**
For ANY singular value `s ∈ [0, 1]`, one Newton–Schulz step preserves `[0, 1]` and moves
monotonically toward `1` (`s ≤ φ(s) ≤ 1`), while fixing `0` (`φ(0) = 0`) and `1` (`φ(1) = 1`)! -/
theorem nsCubicScalar_invariant {s : ℝ} (h0 : 0 ≤ s) (h1 : s ≤ 1) :
    s ≤ nsCubicScalar s ∧ nsCubicScalar s ≤ 1 := by
  unfold nsCubicScalar
  have h1s : 0 ≤ 1 - s := sub_nonneg.mpr h1
  constructor
  · have h : (3 * s - s ^ 3) / 2 - s = s * (1 - s) * (1 + s) / 2 := by ring
    have hnn : 0 ≤ s * (1 - s) * (1 + s) / 2 := by positivity
    linarith
  · have h : 1 - (3 * s - s ^ 3) / 2 = (1 - s) ^ 2 * (2 + s) / 2 := by ring
    have hnn : 0 ≤ (1 - s) ^ 2 * (2 + s) / 2 := by positivity
    linarith

/-- Arbitrary `T`-step iteration of `nsCubicScalar` preserves `[0, 1]` and is nondecreasing (`P1-12`). -/
theorem nsCubicScalar_iter_invariant (T : ℕ) {s : ℝ} (h0 : 0 ≤ s) (h1 : s ≤ 1) :
    s ≤ nsCubicScalar^[T] s ∧ nsCubicScalar^[T] s ≤ 1 := by
  induction T with
  | zero => exact ⟨le_rfl, h1⟩
  | succ n ih =>
    rw [Function.iterate_succ_apply']
    have hstep := nsCubicScalar_invariant (le_trans h0 ih.1) ih.2
    exact ⟨le_trans ih.1 hstep.1, hstep.2⟩

/-- **Approximate-Orthogonality Spectral Bound (`P1-12`):**
If `U : Fin n → Fin n → ℝ` has Gram-matrix deviation `|⟨x, (Uᵀ U - I) x⟩| ≤ δ ‖x‖₂²`
(e.g., after `T` finite Newton–Schulz iterations), then `‖U x‖₂² ≤ (1 + δ) ‖x‖₂²`! -/
theorem approx_orthog_normSq_le {n : ℕ} (U : Fin n → Fin n → ℝ) {δ : ℝ}
    (hgram : ∀ x : Fin n → ℝ,
      |∑ j : Fin n, ∑ k : Fin n, x j * x k * ((∑ i : Fin n, U i j * U i k) - (if j = k then 1 else 0))| ≤
        δ * normSq x)
    (x : Fin n → ℝ) :
    normSq (fun i => ∑ j : Fin n, U i j * x j) ≤ (1 + δ) * normSq x := by
  have hexp : normSq (fun i => ∑ j : Fin n, U i j * x j) - normSq x =
      ∑ j : Fin n, ∑ k : Fin n, x j * x k * ((∑ i : Fin n, U i j * U i k) - (if j = k then 1 else 0)) := by
    have hUx : normSq (fun i => ∑ j : Fin n, U i j * x j) =
        ∑ j : Fin n, ∑ k : Fin n, x j * x k * (∑ i : Fin n, U i j * U i k) := by
      unfold normSq
      calc ∑ i : Fin n, (∑ j : Fin n, U i j * x j) ^ 2
          = ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, (U i j * x j) * (U i k * x k) := by
            refine Finset.sum_congr rfl (fun i _ => ?_)
            rw [sq, Finset.sum_mul]
            refine Finset.sum_congr rfl (fun j _ => Finset.mul_sum ..)
        _ = ∑ j : Fin n, ∑ i : Fin n, ∑ k : Fin n, (U i j * x j) * (U i k * x k) := Finset.sum_comm
        _ = ∑ j : Fin n, ∑ k : Fin n, ∑ i : Fin n, (U i j * x j) * (U i k * x k) :=
            Finset.sum_congr rfl (fun _ _ => Finset.sum_comm)
        _ = ∑ j : Fin n, ∑ k : Fin n, x j * x k * (∑ i : Fin n, U i j * U i k) := by
            refine Finset.sum_congr rfl (fun j _ => Finset.sum_congr rfl (fun k _ => ?_))
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl (fun i _ => by ring)
    have hId : normSq x =
        ∑ j : Fin n, ∑ k : Fin n, x j * x k * (if j = k then (1 : ℝ) else 0) := by
      unfold normSq
      refine Finset.sum_congr rfl (fun j _ => ?_)
      simp [sq]
    rw [hUx, hId, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun k _ => by ring)
  have hle := (le_abs_self _).trans (hgram x)
  linarith

/-- Positive-dimension exact orthogonal isometry (`P2-6`): for `0 < n` and exact `Uᵀ U = I`,
`‖U x‖₂² = ‖x‖₂²` and the operator norm is attained at `1` on basis vector `e_0`. -/
theorem clos3_polar_exact_isometry {n : ℕ} (hn : 0 < n) (U : Fin n → Fin n → ℝ)
    (horth : ∀ j k : Fin n, (∑ i : Fin n, U i j * U i k) = if j = k then 1 else 0) :
    (∀ x : Fin n → ℝ, normSq (fun i => ∑ j : Fin n, U i j * x j) = normSq x) ∧
    (∃ e : Fin n → ℝ, normSq e = 1 ∧ normSq (fun i => ∑ j : Fin n, U i j * e j) = 1) := by
  have hiso : ∀ x : Fin n → ℝ, normSq (fun i => ∑ j : Fin n, U i j * x j) = normSq x := by
    intro x
    have h1 := approx_orthog_normSq_le U (δ := 0) (fun y => by simp [horth]) x
    have h2 : normSq (fun i => ∑ j : Fin n, U i j * x j) - normSq x = 0 := by
      -- Reuse expansion from `approx_orthog_normSq_le` with `horth`!
      have hge := approx_orthog_normSq_le U (δ := 0) (fun y => by simp [horth]) x
      unfold normSq
      have hUx : ∑ i : Fin n, (∑ j : Fin n, U i j * x j) ^ 2 =
          ∑ j : Fin n, ∑ k : Fin n, x j * x k * (∑ i : Fin n, U i j * U i k) := by
        calc ∑ i : Fin n, (∑ j : Fin n, U i j * x j) ^ 2
            = ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, (U i j * x j) * (U i k * x k) := by
              refine Finset.sum_congr rfl (fun i _ => ?_)
              rw [sq, Finset.sum_mul]
              refine Finset.sum_congr rfl (fun j _ => Finset.mul_sum ..)
          _ = ∑ j : Fin n, ∑ i : Fin n, ∑ k : Fin n, (U i j * x j) * (U i k * x k) := Finset.sum_comm
          _ = ∑ j : Fin n, ∑ k : Fin n, ∑ i : Fin n, (U i j * x j) * (U i k * x k) :=
              Finset.sum_congr rfl (fun _ _ => Finset.sum_comm)
          _ = ∑ j : Fin n, ∑ k : Fin n, x j * x k * (∑ i : Fin n, U i j * U i k) := by
              refine Finset.sum_congr rfl (fun j _ => Finset.sum_congr rfl (fun k _ => ?_))
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl (fun i _ => by ring)
      rw [hUx]
      simp_rw [horth]
      have hId : ∑ j : Fin n, ∑ k : Fin n, x j * x k * (if j = k then (1 : ℝ) else 0) =
          ∑ j : Fin n, (x j) ^ 2 := by
        refine Finset.sum_congr rfl (fun j _ => by simp [sq])
      rw [hId, sub_self]
    linarith
  refine ⟨hiso, ⟨fun i => if i = ⟨0, hn⟩ then 1 else 0, ?_, ?_⟩⟩
  · unfold normSq; simp
  · rw [hiso]; unfold normSq; simp

/-- Matrix multiplication `(A B)_{ij} = ∑_r A_{ir} B_{rj}` on `Fin`. -/
def matMul {m k n : ℕ} (A : Fin m → Fin k → ℝ) (B : Fin k → Fin n → ℝ) : Fin m → Fin n → ℝ :=
  fun i j => ∑ r : Fin k, A i r * B r j

/-- Matrix transpose `(Aᵀ)_{ij} = A_{ji}` on `Fin`. -/
def matTrans {m n : ℕ} (A : Fin m → Fin n → ℝ) : Fin n → Fin m → ℝ :=
  fun i j => A j i

/-- Matrix-vector product `(A v)_i = ∑_j A_{ij} v_j` on `Fin`. -/
def matVecMul {m n : ℕ} (A : Fin m → Fin n → ℝ) (v : Fin n → ℝ) : Fin m → ℝ :=
  fun i => ∑ j : Fin n, A i j * v j

/-- **Actual Matrix Cubic Newton–Schulz Iteration Step (`P1-12`, closes R2 §8.1):**
`Y = (1/2) X (3 I - Xᵀ X)`, matching `optim_chord_v66.py` (`X = 1.5 X - 0.5 X (Xᵀ X)`)! -/
noncomputable def nsCubicMat {n : ℕ} (X : Fin n → Fin n → ℝ) : Fin n → Fin n → ℝ :=
  let G := matMul (matTrans X) X
  fun i j => (1 / 2 : ℝ) * (3 * X i j - matMul X G i j)

/-- Exact zero-momentum preservation: `nsCubicMat^[T] 0 = 0` for arbitrary step count `T` (`P1-12`). -/
theorem nsCubicMat_zero {n : ℕ} (T : ℕ) :
    nsCubicMat^[T] (0 : Fin n → Fin n → ℝ) = 0 := by
  induction T with
  | zero => rfl
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih]
    funext i j
    simp [nsCubicMat, matMul, matTrans]

private theorem vecDot_matVecMul_gram {m n : ℕ} (X : Fin m → Fin n → ℝ) (a b : Fin n → ℝ) :
    vecDot (matVecMul X a) (matVecMul X b) =
      vecDot a (matVecMul (matMul (matTrans X) X) b) := by
  unfold vecDot matVecMul matMul matTrans
  calc ∑ i : Fin m, (∑ j : Fin n, X i j * a j) * (∑ k : Fin n, X i k * b k)
      = ∑ i : Fin m, ∑ j : Fin n, ∑ k : Fin n, (X i j * a j) * (X i k * b k) := by
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl (fun j _ => Finset.mul_sum ..)
    _ = ∑ j : Fin n, ∑ i : Fin m, ∑ k : Fin n, (X i j * a j) * (X i k * b k) := Finset.sum_comm
    _ = ∑ j : Fin n, ∑ k : Fin n, ∑ i : Fin m, (X i j * a j) * (X i k * b k) :=
        Finset.sum_congr rfl (fun _ _ => Finset.sum_comm)
    _ = ∑ j : Fin n, a j * ∑ k : Fin n, (∑ i : Fin m, X i j * X i k) * b k := by
        refine Finset.sum_congr rfl (fun j _ => ?_)
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun k _ => ?_)
        rw [Finset.sum_mul, Finset.mul_sum]
        refine Finset.sum_congr rfl (fun i _ => by ring)

private theorem matVecMul_matMul {m k n : ℕ} (A : Fin m → Fin k → ℝ) (B : Fin k → Fin n → ℝ)
    (v : Fin n → ℝ) :
    matVecMul (matMul A B) v = matVecMul A (matVecMul B v) := by
  funext i
  unfold matVecMul matMul
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun r _ => Finset.sum_congr rfl (fun j _ => by ring))

/-- **Exact Matrix Cubic Newton–Schulz Gram Identity (Astra §8.1, `P1-12`):**
For ANY real matrix `X : Fin n → Fin n → ℝ` and vector `v`, setting `w := (I - Xᵀ X) v`:
`4 * (‖v‖₂² - ‖(nsCubicMat X) v‖₂²) = 4 * ‖w‖₂² - ‖X w‖₂²`! -/
theorem nsCubicMat_gram_identity {n : ℕ} (X : Fin n → Fin n → ℝ) (v : Fin n → ℝ) :
    let G := matMul (matTrans X) X
    let w : Fin n → ℝ := vecSub v (matVecMul G v)
    4 * (normSq v - normSq (matVecMul (nsCubicMat X) v)) =
      4 * normSq w - normSq (matVecMul X w) := by
  dsimp only
  set G := matMul (matTrans X) X
  set g := matVecMul G v
  set w : Fin n → ℝ := vecSub v g
  have h2Y : ∀ i : Fin n, 2 * matVecMul (nsCubicMat X) v i =
      2 * matVecMul X v i + matVecMul X w i := by
    intro i
    have hXG : matVecMul (matMul X G) v i = matVecMul X g i := congrFun (matVecMul_matMul X G v) i
    have hXw : matVecMul X w i = matVecMul X v i - matVecMul X g i := by
      unfold matVecMul w vecSub
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun j _ => by ring)
    have hY : matVecMul (nsCubicMat X) v i = (1 / 2 : ℝ) * (3 * matVecMul X v i - matVecMul (matMul X G) v i) := by
      unfold matVecMul nsCubicMat
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => by dsimp only [G]; ring)
    rw [hY, hXG, hXw]
    ring
  have h4Y : 4 * normSq (matVecMul (nsCubicMat X) v) =
      4 * normSq (matVecMul X v) + 4 * vecDot (matVecMul X v) (matVecMul X w) + normSq (matVecMul X w) := by
    unfold normSq vecDot
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    have hsq : (2 * matVecMul (nsCubicMat X) v i) ^ 2 = (2 * matVecMul X v i + matVecMul X w i) ^ 2 :=
      congrArg (· ^ 2) (h2Y i)
    linarith
  have hXv : normSq (matVecMul X v) = normSq v - vecDot v w := by
    have hdot : normSq (matVecMul X v) = vecDot (matVecMul X v) (matVecMul X v) := by
      unfold normSq vecDot; exact Finset.sum_congr rfl (fun i _ => by ring)
    rw [hdot, vecDot_matVecMul_gram]
    change vecDot v g = normSq v - vecDot v w
    unfold vecDot normSq w vecSub
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun i _ => by ring)
  have hXvw : vecDot (matVecMul X v) (matVecMul X w) = vecDot v w - normSq w := by
    have hsym : vecDot (matVecMul X v) (matVecMul X w) = vecDot (matVecMul X w) (matVecMul X v) := by
      unfold vecDot; exact Finset.sum_congr rfl (fun i _ => by ring)
    rw [hsym, vecDot_matVecMul_gram]
    change vecDot w g = vecDot v w - normSq w
    unfold vecDot normSq w vecSub
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun i _ => by ring)
  linarith

/-- **One-Step Matrix Spectral-Norm Preservation (`P1-12`, closes R2 §8.1):**
If `Xᵀ X ⪯ I` (`∀ u, ‖X u‖₂² ≤ ‖u‖₂²`), then `(nsCubicMat X)ᵀ (nsCubicMat X) ⪯ I`! -/
theorem nsCubicMat_step_contractive {n : ℕ} {X : Fin n → Fin n → ℝ}
    (hX : ∀ u : Fin n → ℝ, normSq (matVecMul X u) ≤ normSq u) :
    ∀ v : Fin n → ℝ, normSq (matVecMul (nsCubicMat X) v) ≤ normSq v := by
  intro v
  have hid := nsCubicMat_gram_identity X v
  dsimp only at hid
  set w := vecSub v (matVecMul (matMul (matTrans X) X) v)
  have hXw := hX w
  have hw_nn := normSq_nonneg_v66 w
  linarith

/-- **Arbitrary Finite-Step `T`-Iteration Matrix Spectral Contraction (`P1-12`, closes R2 §8.1):**
For ANY finite step count `T : ℕ` (including `T = 7` in `optim_chord_v66.py`), iterating
`nsCubicMat` preserves `‖(nsCubicMat^[T] X) v‖₂² ≤ ‖v‖₂²`! -/
theorem nsCubicMat_iter_contractive {n : ℕ} (T : ℕ) {X : Fin n → Fin n → ℝ}
    (hX : ∀ u : Fin n → ℝ, normSq (matVecMul X u) ≤ normSq u) :
    ∀ v : Fin n → ℝ, normSq (matVecMul (nsCubicMat^[T] X) v) ≤ normSq v := by
  induction T with
  | zero => exact hX
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    exact nsCubicMat_step_contractive ih

/-- Thresholded Frobenius normalization `if ‖M‖_F > ε then M / ‖M‖_F else 0`, matching BOTH
`optim_chord_v66.py:cubic_newton_schulz_batched` AND CUDA V4 `clos3_polar_step_v4_kernel` identically
(closes Astra R3 §8.1)! -/
noncomputable def frobNormMat {n : ℕ} (ε : ℝ) (M : Fin n → Fin n → ℝ) : Fin n → Fin n → ℝ :=
  if Real.sqrt (frobSq M) > ε then
    fun i j => M i j / Real.sqrt (frobSq M)
  else
    0

/-- Frobenius-normalized momentum automatically satisfies `X₀ᵀ X₀ ⪯ I` on EVERY matrix `M`
(including `‖M‖_F ≤ ε`!) for any `ε > 0` (`P1-12`). -/
theorem frobNormMat_contractive {n : ℕ} {ε : ℝ} (hε : 0 < ε) (M : Fin n → Fin n → ℝ) :
    ∀ v : Fin n → ℝ, normSq (matVecMul (frobNormMat ε M) v) ≤ normSq v := by
  by_cases hgt : Real.sqrt (frobSq M) > ε
  · have hden_pos : 0 < Real.sqrt (frobSq M) := lt_trans hε hgt
    have hfrob_nn : 0 ≤ frobSq M :=
      Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => sq_nonneg _))
    have hfrob : frobSq (frobNormMat ε M) ≤ 1 := by
      have hcalc : frobSq (frobNormMat ε M) = frobSq M / (Real.sqrt (frobSq M)) ^ 2 := by
        unfold frobSq frobNormMat
        simp only [hgt, ↓reduceIte]
        simp_rw [div_pow, div_eq_mul_inv, ← Finset.sum_mul]
        rfl
      rw [hcalc, Real.sq_sqrt hfrob_nn, div_le_one (by nlinarith [Real.sq_sqrt hfrob_nn])]
    intro v
    have hrow : ∀ i : Fin n, (matVecMul (frobNormMat ε M) v i) ^ 2 ≤
        normSq (frobNormMat ε M i) * normSq v := fun i =>
      vecDot_sq_le_normSq_mul (frobNormMat ε M i) v
    calc normSq (matVecMul (frobNormMat ε M) v)
        ≤ ∑ i : Fin n, normSq (frobNormMat ε M i) * normSq v := Finset.sum_le_sum (fun i _ => hrow i)
      _ = frobSq (frobNormMat ε M) * normSq v := by rw [← Finset.sum_mul]; rfl
      _ ≤ 1 * normSq v := mul_le_mul_of_nonneg_right hfrob (normSq_nonneg_v66 v)
      _ = normSq v := one_mul _
  · intro v
    have hf0 : frobNormMat ε M = 0 := by unfold frobNormMat; simp [hgt]
    rw [hf0]
    have hm0 : matVecMul (0 : Fin n → Fin n → ℝ) v = 0 := by funext i; simp [matVecMul]
    rw [hm0]
    have h0 : normSq (0 : Fin n → ℝ) = 0 := by simp [normSq]
    rw [h0]
    exact normSq_nonneg_v66 v

/-- **End-to-End Finite-Step Polar Step Contraction on Arbitrary Momentum (`P1-12`, closes R3 §8.1):**
For ANY momentum matrix `M : Fin n → Fin n → ℝ`, ANY `ε > 0`, and ANY finite step count `T`
(including `T = 7`), `U_T = nsCubicMat^[T] (frobNormMat ε M)` satisfies `‖U_T v‖₂² ≤ ‖v‖₂²`
and vanishes identically whenever `‖M‖_F ≤ ε` (including `M = 0`)! -/
theorem nsCubicMat_frobNorm_iter_contractive {n : ℕ} (T : ℕ) {ε : ℝ} (hε : 0 < ε)
    (M : Fin n → Fin n → ℝ) :
    (∀ v : Fin n → ℝ, normSq (matVecMul (nsCubicMat^[T] (frobNormMat ε M)) v) ≤ normSq v) ∧
    (Real.sqrt (frobSq M) ≤ ε → nsCubicMat^[T] (frobNormMat ε M) = 0) := by
  refine ⟨nsCubicMat_iter_contractive T (frobNormMat_contractive hε M), fun hle => ?_⟩
  have hnot : ¬ (Real.sqrt (frobSq M) > ε) := not_lt.mpr hle
  have hf0 : frobNormMat ε M = 0 := by unfold frobNormMat; simp [hnot]
  rw [hf0]
  exact nsCubicMat_zero T

/-- Block-diagonal Clos stage operator lifting `b` square `k×k` blocks onto `Fin (b * k)` (`P1-12`). -/
def blockDiagApply {b k : ℕ} (blocks : Fin b → Fin k → Fin k → ℝ)
    (v : Fin (b * k) → ℝ) : Fin (b * k) → ℝ :=
  fun idx =>
    have hk : 0 < k := by
      by_contra h0
      have hk0 : k = 0 := Nat.eq_zero_of_not_pos h0
      have hmul : b * k = 0 := by rw [hk0, Nat.mul_zero]
      have hlt : idx.val < b * k := idx.isLt
      omega
    let blk : Fin b := ⟨idx.val / k, Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm b k))⟩
    let row : Fin k := ⟨idx.val % k, Nat.mod_lt _ hk⟩
    ∑ col : Fin k, blocks blk row col * v ⟨blk.val * k + col.val, by
      have h1 : blk.val * k + col.val < blk.val * k + k := Nat.add_lt_add_left col.isLt _
      have h2 : (blk.val + 1) * k ≤ b * k := Nat.mul_le_mul_right k (Nat.succ_le_of_lt blk.isLt)
      linarith⟩

private theorem normSq_block_decomp {b k : ℕ} (v : Fin (b * k) → ℝ) :
    normSq v = ∑ c : Fin b, normSq (fun j : Fin k => v ⟨c.val * k + j.val, by
      have h1 : c.val * k + j.val < c.val * k + k := Nat.add_lt_add_left j.isLt _
      have h2 : (c.val + 1) * k ≤ b * k := Nat.mul_le_mul_right k (Nat.succ_le_of_lt c.isLt)
      linarith⟩) := by
  unfold normSq
  let e : Fin b × Fin k ≃ Fin (b * k) := finProdFinEquiv
  rw [← Equiv.sum_comp e, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl (fun c _ => Finset.sum_congr rfl (fun j _ => ?_))
  have hval : (e (c, j)).val = c.val * k + j.val := by
    simp [e, finProdFinEquiv]; ring
  congr 1
  exact congrArg v (Fin.ext hval)

/-- Lifting per-block operator bounds to the full `(b * k)` block-diagonal Clos stage (`P1-12`). -/
theorem blockDiagApply_norm_le {b k : ℕ} (blocks : Fin b → Fin k → Fin k → ℝ) {L : ℝ}
    (hL : 0 ≤ L)
    (hblk : ∀ (c : Fin b) (u : Fin k → ℝ),
      Real.sqrt (normSq (matVecMul (blocks c) u)) ≤ L * Real.sqrt (normSq u))
    (v : Fin (b * k) → ℝ) :
    Real.sqrt (normSq (blockDiagApply blocks v)) ≤ L * Real.sqrt (normSq v) := by
  have hsq : normSq (blockDiagApply blocks v) ≤ L ^ 2 * normSq v := by
    rw [normSq_block_decomp (blockDiagApply blocks v), normSq_block_decomp v, Finset.mul_sum]
    refine Finset.sum_le_sum (fun c _ => ?_)
    let vc : Fin k → ℝ := fun j => v ⟨c.val * k + j.val, by
      have h1 : c.val * k + j.val < c.val * k + k := Nat.add_lt_add_left j.isLt _
      have h2 : (c.val + 1) * k ≤ b * k := Nat.mul_le_mul_right k (Nat.succ_le_of_lt c.isLt)
      linarith⟩
    have hslice : (fun j : Fin k => blockDiagApply blocks v ⟨c.val * k + j.val, by
        have h1 : c.val * k + j.val < c.val * k + k := Nat.add_lt_add_left j.isLt _
        have h2 : (c.val + 1) * k ≤ b * k := Nat.mul_le_mul_right k (Nat.succ_le_of_lt c.isLt)
        linarith⟩) = matVecMul (blocks c) vc := by
      funext j
      have hk : 0 < k := Nat.lt_of_le_of_lt (Nat.zero_le j.val) j.isLt
      have hlt_bk : c.val * k + j.val < b * k := by
        have h1 : c.val * k + j.val < c.val * k + k := Nat.add_lt_add_left j.isLt _
        have h2 : (c.val + 1) * k ≤ b * k := Nat.mul_le_mul_right k (Nat.succ_le_of_lt c.isLt)
        linarith
      unfold blockDiagApply matVecMul
      have hdiv : (c.val * k + j.val) / k = c.val := by
        rw [Nat.mul_comm c.val k, Nat.mul_add_div hk, Nat.div_eq_of_lt j.isLt, Nat.add_zero]
      have hmod : (c.val * k + j.val) % k = j.val := by
        rw [Nat.mul_comm c.val k, Nat.mul_add_mod, Nat.mod_eq_of_lt j.isLt]
      dsimp only
      have hc : (⟨(c.val * k + j.val) / k, Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq hlt_bk (Nat.mul_comm b k))⟩ : Fin b) = c :=
        Fin.ext hdiv
      have hj : (⟨(c.val * k + j.val) % k, Nat.mod_lt _ hk⟩ : Fin k) = j := Fin.ext hmod
      refine Finset.sum_congr rfl (fun col _ => ?_)
      simp only [hc, hj, vc]
      congr 1
      exact congrArg v (Fin.ext (by dsimp only; rw [hdiv]))
    rw [hslice]
    have h1 := hblk c vc
    have h2 := pow_le_pow_left₀ (Real.sqrt_nonneg _) h1 2
    rw [Real.sq_sqrt (normSq_nonneg_v66 _), mul_pow, Real.sq_sqrt (normSq_nonneg_v66 _)] at h2
    exact h2
  calc Real.sqrt (normSq (blockDiagApply blocks v))
      ≤ Real.sqrt (L ^ 2 * normSq v) := Real.sqrt_le_sqrt hsq
    _ = Real.sqrt (L ^ 2) * Real.sqrt (normSq v) := Real.sqrt_mul (sq_nonneg L) _
    _ = L * Real.sqrt (normSq v) := by rw [Real.sqrt_sq hL]

/-- Intervening Clos stage permutation/reshape preserves Euclidean norm identically (`P1-12`). -/
theorem permApply_normSq_eq {m : ℕ} (σ : Equiv.Perm (Fin m)) (v : Fin m → ℝ) :
    normSq (fun i => v (σ i)) = normSq v := by
  unfold normSq
  exact Equiv.sum_comp σ (fun i => (v i) ^ 2)

/-- **Updated 3-Stage Clos-3 Polar Composition Bound (`P1-12`, closes Astra R3 §4.6):**
Starting directly from the ACTUAL updated `b` `k×k` Clos-3 blocks in all 3 stages
`W'_s c = (1 - η λ) W_s c - (η * scale) nsCubicMat^[T] (frobNormMat ε (M_s c))` (`s = 1, 2, 3`),
lifts them to full `(b * k)` block-diagonal stage operators `S'_s := blockDiagApply W'_s`
interleaved with exact norm-preserving Clos permutations `σ₁, σ₂ : Equiv.Perm (Fin (b * k))`,
and proves the composed 3-stage updated Clos-3 linear map `S'_3 ∘ P₂ ∘ S'_2 ∘ P₁ ∘ S'_1` satisfies
the exact product bound derived directly from the per-block Polar updates! -/
theorem clos3_updated_three_stage_bound {b k : ℕ}
    (W1 W2 W3 M1 M2 M3 : Fin b → Fin k → Fin k → ℝ)
    (σ1 σ2 : Equiv.Perm (Fin (b * k))) (T : ℕ)
    {ε η lam scale L1 L2 L3 : ℝ}
    (hε : 0 < ε) (hL1 : 0 ≤ L1) (hL2 : 0 ≤ L2) (hL3 : 0 ≤ L3)
    (hW1 : ∀ c u, Real.sqrt (normSq (matVecMul (W1 c) u)) ≤ L1 * Real.sqrt (normSq u))
    (hW2 : ∀ c u, Real.sqrt (normSq (matVecMul (W2 c) u)) ≤ L2 * Real.sqrt (normSq u))
    (hW3 : ∀ c u, Real.sqrt (normSq (matVecMul (W3 c) u)) ≤ L3 * Real.sqrt (normSq u)) :
    let upd := fun (W M : Fin b → Fin k → Fin k → ℝ) (c : Fin b) (i j : Fin k) =>
      (1 - η * lam) * W c i j - (η * scale) * (nsCubicMat^[T] (frobNormMat ε (M c))) i j
    let S1 := blockDiagApply (upd W1 M1)
    let S2 := blockDiagApply (upd W2 M2)
    let S3 := blockDiagApply (upd W3 M3)
    let perm := fun (σ : Equiv.Perm (Fin (b * k))) (x : Fin (b * k) → ℝ) (i : Fin (b * k)) => x (σ i)
    ∀ v : Fin (b * k) → ℝ,
      Real.sqrt (normSq (S3 (perm σ2 (S2 (perm σ1 (S1 v)))))) ≤
        ((|1 - η * lam| * L3 + |η * scale|) *
         (|1 - η * lam| * L2 + |η * scale|) *
         (|1 - η * lam| * L1 + |η * scale|)) * Real.sqrt (normSq v) := by
  dsimp only
  have hblk_upd : ∀ (W M : Fin b → Fin k → Fin k → ℝ) (L : ℝ),
      0 ≤ L →
      (∀ c u, Real.sqrt (normSq (matVecMul (W c) u)) ≤ L * Real.sqrt (normSq u)) →
      ∀ (c : Fin b) (u : Fin k → ℝ),
        Real.sqrt (normSq (matVecMul (fun i j =>
          (1 - η * lam) * W c i j - (η * scale) * (nsCubicMat^[T] (frobNormMat ε (M c))) i j) u)) ≤
        (|1 - η * lam| * L + |η * scale|) * Real.sqrt (normSq u) := by
    intro W M L _ hW c u
    have hU := (nsCubicMat_frobNorm_iter_contractive T hε (M c)).1
    have hsc : ∀ (a : ℝ) (x : Fin k → ℝ),
        Real.sqrt (normSq (fun i => a * x i)) = |a| * Real.sqrt (normSq x) := by
      intro a x
      have h1 : normSq (fun i => a * x i) = a ^ 2 * normSq x := by
        unfold normSq; simp_rw [mul_pow, ← Finset.mul_sum]
      rw [h1, Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq_eq_abs]
    have hvec : matVecMul (fun i j =>
          (1 - η * lam) * W c i j - (η * scale) * (nsCubicMat^[T] (frobNormMat ε (M c))) i j) u =
        vecAdd (fun i => (1 - η * lam) * matVecMul (W c) u i)
               (fun i => (-(η * scale)) * matVecMul (nsCubicMat^[T] (frobNormMat ε (M c))) u i) := by
      funext i
      unfold matVecMul vecAdd
      simp_rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun j _ => by ring)
    rw [hvec]
    calc Real.sqrt (normSq (vecAdd _ _))
        ≤ Real.sqrt (normSq (fun i => (1 - η * lam) * matVecMul (W c) u i)) +
          Real.sqrt (normSq (fun i => (-(η * scale)) * matVecMul (nsCubicMat^[T] (frobNormMat ε (M c))) u i)) :=
          sqrt_normSq_add_le _ _
      _ = |1 - η * lam| * Real.sqrt (normSq (matVecMul (W c) u)) +
          |-(η * scale)| * Real.sqrt (normSq (matVecMul (nsCubicMat^[T] (frobNormMat ε (M c))) u)) := by
          rw [hsc, hsc]
      _ ≤ |1 - η * lam| * (L * Real.sqrt (normSq u)) + |η * scale| * Real.sqrt (normSq u) := by
          rw [abs_neg]
          exact add_le_add
            (mul_le_mul_of_nonneg_left (hW c u) (abs_nonneg _))
            (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (hU u)) (abs_nonneg _))
      _ = (|1 - η * lam| * L + |η * scale|) * Real.sqrt (normSq u) := by ring
  have hB1 : 0 ≤ |1 - η * lam| * L1 + |η * scale| := by positivity
  have hB2 : 0 ≤ |1 - η * lam| * L2 + |η * scale| := by positivity
  have hB3 : 0 ≤ |1 - η * lam| * L3 + |η * scale| := by positivity
  have hS1 := blockDiagApply_norm_le _ hB1 (hblk_upd W1 M1 L1 hL1 hW1)
  have hS2 := blockDiagApply_norm_le _ hB2 (hblk_upd W2 M2 L2 hL2 hW2)
  have hS3 := blockDiagApply_norm_le _ hB3 (hblk_upd W3 M3 L3 hL3 hW3)
  intro v
  calc Real.sqrt (normSq (blockDiagApply _ (fun i => blockDiagApply _ (fun j => blockDiagApply _ v (σ1 j)) (σ2 i))))
      ≤ (|1 - η * lam| * L3 + |η * scale|) *
          Real.sqrt (normSq (fun i => blockDiagApply _ (fun j => blockDiagApply _ v (σ1 j)) (σ2 i))) := hS3 _
    _ = (|1 - η * lam| * L3 + |η * scale|) *
          Real.sqrt (normSq (blockDiagApply _ (fun j => blockDiagApply _ v (σ1 j)))) := by
          rw [permApply_normSq_eq σ2]
    _ ≤ (|1 - η * lam| * L3 + |η * scale|) *
          ((|1 - η * lam| * L2 + |η * scale|) *
            Real.sqrt (normSq (fun j => blockDiagApply _ v (σ1 j)))) :=
          mul_le_mul_of_nonneg_left (hS2 _) hB3
    _ = (|1 - η * lam| * L3 + |η * scale|) *
          ((|1 - η * lam| * L2 + |η * scale|) *
            Real.sqrt (normSq (blockDiagApply _ v))) := by
          rw [permApply_normSq_eq σ1]
    _ ≤ (|1 - η * lam| * L3 + |η * scale|) *
          ((|1 - η * lam| * L2 + |η * scale|) *
            ((|1 - η * lam| * L1 + |η * scale|) * Real.sqrt (normSq v))) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (hS1 v) hB2) hB3
    _ = ((|1 - η * lam| * L3 + |η * scale|) *
         (|1 - η * lam| * L2 + |η * scale|) *
         (|1 - η * lam| * L1 + |η * scale|)) * Real.sqrt (normSq v) := by ring

/-- **Decoupled Weight-Decay + Polar Block Update & 3-Stage Clos Composition Bound (`P1-12`):**
1. A decoupled weight-decay + scaled finite-step Polar block update
   `W' = (1 - η λ) W - (η * scale) U_T` (where `‖W v‖₂ ≤ L_W ‖v‖₂` and `‖U_T v‖₂ ≤ ‖v‖₂`)
   satisfies `‖W' v‖₂ ≤ (|1 - η λ| * L_W + |η * scale|) * ‖v‖₂`.
2. Composing three Clos-3 stage operators `A_3 ∘ A_2 ∘ A_1` with operator bounds `L_1, L_2, L_3 ≥ 0`
   satisfies `‖(A_3 A_2 A_1) v‖₂ ≤ (L_3 * L_2 * L_1) * ‖v‖₂`! -/
theorem clos3_polar_block_update_and_composition {n : ℕ}
    (W M : Fin n → Fin n → ℝ) (T : ℕ) {ε η lam scale L_W : ℝ}
    (hε : 0 < ε) (hLW : ∀ v : Fin n → ℝ, Real.sqrt (normSq (matVecMul W v)) ≤ L_W * Real.sqrt (normSq v))
    (A1 A2 A3 : Fin n → Fin n → ℝ) {L1 L2 L3 : ℝ}
    (hL2 : 0 ≤ L2) (hL3 : 0 ≤ L3)
    (hA1 : ∀ v, Real.sqrt (normSq (matVecMul A1 v)) ≤ L1 * Real.sqrt (normSq v))
    (hA2 : ∀ v, Real.sqrt (normSq (matVecMul A2 v)) ≤ L2 * Real.sqrt (normSq v))
    (hA3 : ∀ v, Real.sqrt (normSq (matVecMul A3 v)) ≤ L3 * Real.sqrt (normSq v)) :
    let U := nsCubicMat^[T] (frobNormMat ε M)
    let W' : Fin n → Fin n → ℝ := fun i j => (1 - η * lam) * W i j - (η * scale) * U i j
    (∀ v : Fin n → ℝ,
      Real.sqrt (normSq (matVecMul W' v)) ≤ (|1 - η * lam| * L_W + |η * scale|) * Real.sqrt (normSq v)) ∧
    (∀ v : Fin n → ℝ,
      Real.sqrt (normSq (matVecMul (matMul A3 (matMul A2 A1)) v)) ≤
        (L3 * L2 * L1) * Real.sqrt (normSq v)) := by
  dsimp only
  have hU_sq := (nsCubicMat_frobNorm_iter_contractive T hε M).1
  have hscale_norm : ∀ (c : ℝ) (x : Fin n → ℝ),
      Real.sqrt (normSq (fun i => c * x i)) = |c| * Real.sqrt (normSq x) := by
    intro c x
    have h1 : normSq (fun i => c * x i) = c ^ 2 * normSq x := by
      unfold normSq; simp_rw [mul_pow, ← Finset.mul_sum]
    rw [h1, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]
  constructor
  · intro v
    have hvec : matVecMul (fun i j => (1 - η * lam) * W i j - (η * scale) *
          (nsCubicMat^[T] (frobNormMat ε M)) i j) v =
        vecAdd (fun i => (1 - η * lam) * matVecMul W v i)
               (fun i => (-(η * scale)) * matVecMul (nsCubicMat^[T] (frobNormMat ε M)) v i) := by
      funext i
      unfold matVecMul vecAdd
      simp_rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun j _ => by ring)
    rw [hvec]
    have hU_lin : Real.sqrt (normSq (matVecMul (nsCubicMat^[T] (frobNormMat ε M)) v)) ≤
        Real.sqrt (normSq v) := Real.sqrt_le_sqrt (hU_sq v)
    calc Real.sqrt (normSq (vecAdd _ _))
        ≤ Real.sqrt (normSq (fun i => (1 - η * lam) * matVecMul W v i)) +
          Real.sqrt (normSq (fun i => (-(η * scale)) * matVecMul (nsCubicMat^[T] (frobNormMat ε M)) v i)) :=
          sqrt_normSq_add_le _ _
      _ = |1 - η * lam| * Real.sqrt (normSq (matVecMul W v)) +
          |-(η * scale)| * Real.sqrt (normSq (matVecMul (nsCubicMat^[T] (frobNormMat ε M)) v)) := by
          rw [hscale_norm, hscale_norm]
      _ ≤ |1 - η * lam| * (L_W * Real.sqrt (normSq v)) + |η * scale| * Real.sqrt (normSq v) := by
          rw [abs_neg]
          exact add_le_add
            (mul_le_mul_of_nonneg_left (hLW v) (abs_nonneg _))
            (mul_le_mul_of_nonneg_left hU_lin (abs_nonneg _))
      _ = (|1 - η * lam| * L_W + |η * scale|) * Real.sqrt (normSq v) := by ring
  · intro v
    rw [matVecMul_matMul, matVecMul_matMul]
    calc Real.sqrt (normSq (matVecMul A3 (matVecMul A2 (matVecMul A1 v))))
        ≤ L3 * Real.sqrt (normSq (matVecMul A2 (matVecMul A1 v))) := hA3 _
      _ ≤ L3 * (L2 * Real.sqrt (normSq (matVecMul A1 v))) := mul_le_mul_of_nonneg_left (hA2 _) hL3
      _ ≤ L3 * (L2 * (L1 * Real.sqrt (normSq v))) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (hA1 v) hL2) hL3
      _ = (L3 * L2 * L1) * Real.sqrt (normSq v) := by ring

/-- Typed persistent FP32 leg-moment state for `Clos3PolarOptim` over `nBlocks` `16×16` blocks
(`1` FP32 momentum matrix + `1` FP32 scalar RMS per block = `257` FP32 scalars = `1,028` bytes/block;
explicitly separated from master weights, temporary Newton–Schulz workspace, and non-leg AdamW state,
`P1-13`, `P2-7`). -/
structure Clos3PolarLegState (nBlocks : ℕ) where
  /-- Persistent FP32 momentum matrix per `16×16` leg block. -/
  momentum : Fin nBlocks → Fin 16 → Fin 16 → BitVec 32
  /-- Persistent FP32 block-RMS scalar per `16×16` leg block. -/
  blockRms : Fin nBlocks → BitVec 32

/-- Typed persistent FP32 leg-moment state for AdamW over `nBlocks` `16×16` blocks
(`2` FP32 moment matrices per block = `512` FP32 scalars = `2,048` bytes/block). -/
structure Clos3AdamLegState (nBlocks : ℕ) where
  /-- Persistent FP32 first-moment matrix per `16×16` leg block. -/
  expAvg : Fin nBlocks → Fin 16 → Fin 16 → BitVec 32
  /-- Persistent FP32 second-moment matrix per `16×16` leg block. -/
  expAvgSq : Fin nBlocks → Fin 16 → Fin 16 → BitVec 32

/-- Exact persistent FP32 leg-moment byte count of `Clos3PolarLegState` (`1,028 * nBlocks`). -/
def polarLegStateBytes (nBlocks : ℕ) : ℕ :=
  nBlocks * (16 * 16 * 4 + 4)

/-- Exact persistent FP32 leg-moment byte count of `Clos3AdamLegState` (`2,048 * nBlocks`). -/
def adamLegStateBytes (nBlocks : ℕ) : ℕ :=
  nBlocks * (2 * 16 * 16 * 4)

/-- **Typed Persistent FP32 Leg-Moment Savings Theorem (`P1-13`, `P2-7`):**
For ANY positive number of `16×16` Clos-3 leg blocks (`0 < nBlocks`, e.g., `48` blocks per
square `d = 256` Clos-3 projection via `clos3Params_square 16 = 3 * 16^3 = 48 * 256`),
persistent FP32 leg-moment memory drops to exact ratio `257 / 512` (`49.8046875%` reduction),
saving exactly `48,960` bytes per square `d = 256` Clos-3 map! -/
theorem clos3_polar_persistent_leg_savings {nBlocks : ℕ} (hn : 0 < nBlocks) :
    (polarLegStateBytes nBlocks : ℝ) / (adamLegStateBytes nBlocks : ℝ) = 257 / 512 ∧
    clos3Params 16 16 = (48 : ℝ) * (16 * 16) ∧
    adamLegStateBytes 48 - polarLegStateBytes 48 = 48960 := by
  refine ⟨?_, ?_, ?_⟩
  · unfold polarLegStateBytes adamLegStateBytes
    have hpos : (nBlocks : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hn)
    push_cast
    field_simp [hpos]
    norm_num
  · rw [clos3Params_square]
    norm_num
  · decide

end Clos3PolarV66

end Chord
