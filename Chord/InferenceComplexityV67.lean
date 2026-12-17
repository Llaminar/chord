-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.SemanticScalingAndCertsV67

/-!
# Chord v6.7 Part VII — Formal Incremental Inference Equivalence, `O(1)` Decode State & Megakernel HBM Complexity, and Dense-Transformer Crossovers

This module formalizes Part VII of the Chord v6.7 specification in exact real and integer
arithmetic (`trustLevel = 0`, zero unproved placeholders, standard axioms
`⊆ {propext, Classical.choice, Quot.sound}`). Finite-precision GPU kernel enclosures and
hardware CUDA-Graph dispatch in `benchmarks/v6_7_colab/inference_chord_v67.py` and
`benchmarks/v6_7_colab/bench_inference_v67.py` sit on top of these exact mathematical contracts.

## §VII.1 Incremental Causal Short-Conv Shift Buffer Equivalence
- Fixed-capacity `(K - 1)`-tap shift register `ConvShiftBuf K` with document-boundary reset
  (`convBufStep`, `convBufPrefill`, `convBufDecodeState`).
- Proves exact equivalence between incremental streaming decode and full-sequence
  `Chord.truncCausalConv` both without resets (`convBufStep_eq_truncCausalConv`) and across
  document boundaries (`convBufStep_docReset_eq_truncCausalConv`), plus multi-step
  `prefill + k * decode_step` invariance (`convBuf_prefill_then_decode_exact`).

## §VII.2 Incremental Bounded Sliding-Window `W` Ring Buffer Equivalence
- Fixed `W`-slot circular ring buffer `WindowRingState W dK dV` (`nextSlot : Fin W`,
  `filled ≤ W`, keys/values/docIds indexed by `Fin W` — strictly independent of context
  length `L`).
- Proves exact slot-modulo bijection `j ↦ ⟨j % W, _⟩` between `Chord.windowIndices W t` and
  active ring slots (`windowRing_index_bijection`), exact vector document-masked sliding-window
  attention equivalence for all `t : ℕ` including arbitrary wrap-around
  (`windowRing_decode_eq_fullWindowAttn`), exact specialization to `Chord.windowAttn`
  (`windowRing_decode_eq_chord_windowAttn`), and multi-step `prefill + k * decode_step`
  equivalence (`windowRing_prefill_then_decode_exact`).

## §VII.3 Incremental Recurrent Delta-Rule State Equivalence
- Fixed `m × d` recurrent state `DeltaDecodeState m d` with automatic streaming document
  boundary detection (`deltaDecodeStep`, `deltaDecodePrefill`).
- Proves exact equivalence with `Chord.segmentedDeltaFrom` and `Chord.segmentedDeltaRead`
  (`deltaDecodePrefill_eq_segmentedDeltaFrom`, `deltaDecodeStep_eq_segmentedDeltaRead`),
  multi-step `prefill + k * decode_step` equivalence (`deltaDecode_prefill_then_decode_exact`),
  and zero-output document-boundary isolation (`deltaDecode_docBoundary_zero`).

## §VII.4 Incremental 3-Order Lexical Suffix-Backoff Pointer Tables: Finite-Byte Encoded `O(1)` vs Word-RAM & Exact Typed Multimodal Routing
- **Word-RAM Bounded-Slot Pointer Table (`BoundedPtrSlot`, `BoundedPtrTable C Key`,
  `boundedPtrReplay_exact_of_no_collision`, `boundedUnigramTable_exact_last2Spec`):**
  Concrete `C`-slot direct-mapped table indexed by `Fin C` with explicit tag check and
  collision-overwrite policy over mathematical `Option ℕ` positions (word-RAM model).
- **Finite-Horizon Fixed-Byte Encoded Pointer Table (`EncodedPtrSlot`, `EncodedPtrTable C Key P`,
  `encodePtrSlot`, `decodePtrSlot`, `encodePtrTableToBytes_injective`,
  `encodedPtrReplay_refines_boundedPtrReplay`, `encodedUnigramTable_exact_last2Spec`, B1):**
  Restricts stored successor positions to finite horizon `Fin P` (`slot1, slot2 : Option (Fin P)`),
  constructs an explicit lossless mixed-radix codec + decoder into `Fin C → Fin (2 ^ (8 * slotBytes))`
  (exact `C * slotBytes` bytes, `2 ^ (8 * C * slotBytes)` states) whenever
  `(K_card + 1) * (P + 1)^2 ≤ 2 ^ (8 * slotBytes)`, proves exact bitwidth fits for byte-vocab
  (`K = 256, P = 2^32, 16 B/slot -> 4,096 B`), 60-bit keys (`P = 2^31, 16 B/slot`), and
  reference 24-byte hash entries (`K = 2^127, P = 2^31, 24 B/slot`), and proves exact refinement
  to `Chord.last2Spec` for every context length `t ≤ P` (preventing position overflow).
- **Global Exact Streaming Pointer (`SuffixPtrDecodeState`, `suffixPtrDecode_eq_suffixBackoffSpec`,
  `suffixPtrDecode_tab1_eq_last2Spec`, `suffixPtr_prefill_then_decode_exact`):**
  Abstract unbounded-key 3-order top-2 tables proving universal equality with
  `Chord.suffixBackoffSpec` and `Chord.last2Spec`.
- **Document-Aware Multimodal Typed Pointer (`TypedSuffixPtrDecodeState`,
  `typedSuffixPtrDecode_eq_typedSuffixSpec`, `typedSuffixPtr_prefill_then_decode_exact`,
  `typedSuffixPtr_crossDoc_blocked_witness`):**
  Gates on `LexToken.isLex` and `LexToken.doc` across packed multimodal streams and proves
  universal equality with `Chord.typedSuffixSpec` via `Chord.typedGpuSuffixPlan_eq_spec`,
  together with a kernel-checked cross-document isolation witness blocking leakage on
  `[(7, doc 0), (9, doc 0), (7, doc 1)]` at `t = 2`.

## §VII.5 Streaming Low-Rank Secant Page Cache & Certified Lazy Top-1 Decode Preservation (Box+Ball, Ball-Only, & Unit-Prior Self-Contained Backing)
- Streaming sequential pagination (`frozenPageMembers`, `openPageMembers`, `streamingPageIds`,
  `frozenPageIds`, `openedFrozenPages`, `streamingPageOf`) partitioning `Finset.range t` into
  `t / m` frozen pages of exact size `m` plus `1` streaming open buffer of size `t % m < m`
  (`streamingPage_partition_exact`, `streamingPage_step_update`, `streamingPage_frozen_immutable`).
- **Box+Ball Certified Lazy Top-1 (`streaming_secant_lazy_top1_preserved`)** using Part VI's
  `secantLowRankPagedRetrieval` over `[pageScoreLo, pageScoreHi]` (reads `(kLo, kHi)`,
  corresponding to `secantBoxPageTotalScalars = 771` and `boxBallPageMacs = 768`).
- **Box-Free Ball-Only Certified Lazy Top-1 (`ballSecantLowRankPagedRetrieval`,
  `ballSecant_indep_of_box`, `paged_ballSecantLowRank_retrieval_cert`,
  `streaming_ballSecant_lazy_top1_preserved`)** using `[m_c - Δ_c, m_c + Δ_c]` with proved
  exact box-corner independence (corresponding to Part IV's box-free `lowRankPageTotalScalars
  = 643` and `ballOnlyPageMacs = 640`).
- **Unit-Prior Self-Contained Reopening (`unitPrior`, `unitPrior_reopen_determined_by_rawKV`,
  `streaming_secant_unitPrior_top1_preserved`, `streaming_ballSecant_unitPrior_top1_preserved`, B3):**
  Specializes exact reopening to unit priors `ω_i ≡ 1` (matching `inference_chord_v67.py`),
  proving that raw `(k, v)` records alone uniquely determine every opened page's exact denominator
  and numerator with zero per-record prior storage (`b_prior = 0`), while arbitrary non-uniform
  priors explicitly require `b_prior > 0` per-record storage in §VII.7.
- Both Top-1 theorems are conditional on the margin certificate succeeding for `opened ⊆
  streamingPageIds m t` (no universal upper bound on `(openedFrozenPages m t opened).card` is
  claimed for adversarial degenerate pages).

## §VII.6 Unified Multi-Step `prefill + k * decode_step` Backbone Composition (Packed-Document Isolated)
- Bundles all four backbone primitives (`ConvShiftBuf`, `WindowRingState`, `DeltaDecodeState`,
  `TypedSuffixPtrDecodeState`) in `ChordBackboneDecodeState` and proves
  `chordBackbone_prefill_then_decode_exact` + `chordBackbone_prefill_then_decode_docConv_exact`:
  prefilling `P` tokens followed by `n` decode steps simultaneously reproduces exact
  full-sequence causal outputs for Conv1d, document-masked sliding-window attention, segmented
  Delta-Rule recurrence, and document-isolated multimodal `Chord.typedSuffixSpec` at every
  continuation position `P + s` (`s < n`).

## §VII.7 Reference Implementation vs Routing-Table-Only Memory Models, Execution-Cost Bridge, Conditional HBM/Launch Models, & Crossovers
- **Two explicitly separated pointer-storage models (B6):**
  1. **Reference Implementation Model (`refBoundedPointerBytes`, `refChordBackboneBytes`,
     `refSemPageBytes`, `refChordSummaryOnlyCacheBytes`, `refChordCertifiedResidentCacheBytes`):**
     Matches `inference_chord_v67.py`'s `bounded_o1` (`C = 2048`, non-lagged keys) cache layout
     byte-for-byte, including shared window/doc `int64` metadata `8 * (3 * W + 3)` (`600 B`:
     `win_pos, win_doc, win_ev, recent_docs`), per-layer + terminal FP16 pointer history vectors
     and FP64 clocks `(N_L + 1) * C * (d_m * 2 + 8)`, hash entries `C * 24`, slot metadata
     `C * 17` (`5,408,768 B` Nano / `41,191,424 B` 12-layer), mixed FP16-factor / FP32-certificate
     semantic pages (`5,200 B` ball-only / `6,224 B` box+ball), fixed `m`-slot open buffer
     (`16,640 B`), and optional frozen raw backing (`b_prior = 0` for unit priors). Proves
     honest short-context inversions at `L = 256` AND exact biconditional (`↔`) crossovers for
     every `L : ℕ` (`1,571` summary / `2,152` ball resident / `2,202` box resident Nano;
     `1,250` summary / `1,286` ball resident / `1,288` box resident 12-layer; `> 54×` summary-only
     and `> 21×` all-VRAM resident at 12-layer `128K`).
  2. **Routing-Table-Only Analytical Model (`boundedPointerBytes`, `chordBackboneBoundedBytes`,
     `chordSummaryOnlyCacheBytes`, `chordCertifiedResidentCacheBytes`, plus
     `chordWeightedCertifiedResidentCacheBytes` with explicit `b_prior`):**
     Stateless-value routing-table-only layout (`98,304 B` at `3 × 2048 × 16 B`, or `4,096 B`
     for exact byte-vocab unigram under `t ≤ 2^32`), plus explicit `exactPointerHistoryBytes`.
- **Formal Execution-to-Cost Bridge & Multi-Pass Raw Evaluation Parameter (`B3`):**
  Parameterizes MAC and HBM formulas by `rawOpenReads` (`cachedRawOpenReads k = k` for
  cached-once reuse vs `progressiveRawOpenReads k = k * (k + 1) / 2` for stateless progressive
  1-by-1 fallback across `k + 1` passes) and proves `certified_unitPrior_decode_step_cost_bridge`
  binding `(openedFrozenPages m t opened).card` directly from a certified Top-1 execution to both
  cached-once and progressive MAC/HBM crossovers.
- **Explicit Prefix Conventions (A3) & Complete Universal Corollaries (A1):**
  HBM uses pre-step cached prefix length `L` (evaluating `L + 1` records pre-freeze + optional
  `freezeWriteBytes`); MACs use inclusive evaluated length `L_eval` (`= L + 1` from pre-step `L`).
  `inference_crossover_all_L_ge_256` covers BOTH Nano and 12-layer (summary-only,
  resident, MACs, and HBM for arbitrary matched `W_bytes`), alongside
  `inference_ref_impl_crossover_theorem` and concrete witnesses (`inference_ref_impl_witness`,
  `inference_nano_witness`, `inference_12layer_witness`,
  `inference_exact_pointer_short_context_inversion_witness`).
-/

namespace Chord

namespace V67

open scoped BigOperators

/-!
## §VII.1 Exact Incremental Causal Short-Conv Shift Buffer (`ConvShiftBuf`)
-/

/-- Fixed-capacity `(K - 1)`-tap causal shift buffer for kernel width `K`
(`buf d` holds the `(d + 1)`-step lagged input `x (t - 1 - d)`, or `0` before sequence/document
start). Storage is `K - 1` scalars per channel, independent of context length `L`. -/
structure ConvShiftBuf (K : ℕ) where
  /-- Fixed `(K - 1)`-tap shift register storing lagged inputs `x (t - 1 - d)` (or `0`). -/
  buf : Fin (K - 1) → ℝ

/-- Initial zero-filled causal shift buffer of kernel width `K`. -/
def convBufInit (K : ℕ) : ConvShiftBuf K :=
  ⟨fun _ => 0⟩

/-- Single-step causal convolution output from shift buffer `st` and current sample `x_t`
with filter taps `w 0, w 1, ..., w (K - 1)` (`0` when `K = 0`). -/
def convBufRead (K : ℕ) (w : ℕ → ℝ) (st : ConvShiftBuf K) (x_t : ℝ) : ℝ :=
  if K = 0 then 0
  else w 0 * x_t + ∑ d : Fin (K - 1), w (d.val + 1) * st.buf d

/-- Shift-register advance: inserts `x_t` at tap lag `0` and shifts older taps right by `1`. -/
def convBufAdvance (K : ℕ) (st : ConvShiftBuf K) (x_t : ℝ) : ConvShiftBuf K :=
  ⟨fun d =>
    if h0 : d.val = 0 then x_t
    else st.buf ⟨d.val - 1, by omega⟩⟩

/-- Document-aware single incremental decode step for causal short-conv: resets the shift buffer
to zero when `docStart = true`, computes the causal convolution output, and returns the updated
shift buffer and output scalar. -/
def convBufStep (K : ℕ) (docStart : Bool) (w : ℕ → ℝ) (st : ConvShiftBuf K) (x_t : ℝ) :
    ConvShiftBuf K × ℝ :=
  let pre := if docStart then convBufInit K else st
  (convBufAdvance K pre x_t, convBufRead K w pre x_t)

/-- Prefill the causal shift buffer over prefix positions `0 .. t - 1`. -/
def convBufPrefill (K : ℕ) (docStart : ℕ → Bool) (x : ℕ → ℝ) : ℕ → ConvShiftBuf K
  | 0 => convBufInit K
  | t + 1 =>
    let pre := if docStart t then convBufInit K else convBufPrefill K docStart x t
    convBufAdvance K pre (x t)

/-- Pre-step buffer entering step `t` after applying the document-boundary reset `docStart t`. -/
def convBufPreState (K : ℕ) (docStart : ℕ → Bool) (x : ℕ → ℝ) (t : ℕ) : ConvShiftBuf K :=
  if docStart t then convBufInit K else convBufPrefill K docStart x t

/-- Multi-step decode state after advancing `k` steps from initial state `st` starting at `start`. -/
def convBufDecodeState (K : ℕ) (docStart : ℕ → Bool) (x : ℕ → ℝ)
    (st : ConvShiftBuf K) (start : ℕ) : ℕ → ConvShiftBuf K
  | 0 => st
  | k + 1 =>
    (convBufStep K (docStart (start + k)) (fun _ => 0)
      (convBufDecodeState K docStart x st start k) (x (start + k))).1

/-- Helper: any shift buffer whose slots equal `if d < j then x (t0 + j - 1 - d) else 0`
evaluates `convBufRead` to `Chord.truncCausalConv K t0 j w x`. -/
private theorem convBufRead_eq_truncCausalConv_of_buf {K t0 j : ℕ} {w x : ℕ → ℝ}
    {st : ConvShiftBuf K}
    (hbuf : ∀ d : Fin (K - 1), st.buf d = if d.val < j then x (t0 + j - 1 - d.val) else 0) :
    convBufRead K w st (x (t0 + j)) = truncCausalConv K t0 j w x := by
  cases K with
  | zero =>
    simp [convBufRead, truncCausalConv]
  | succ K' =>
    simp only [convBufRead, Nat.succ_ne_zero, ↓reduceIte, truncCausalConv]
    have hsum :
        ∑ d : Fin (K' + 1 - 1), w (d.val + 1) * st.buf d =
          ∑ d ∈ Finset.range K',
            if d < j then w (d + 1) * x (t0 + j - 1 - d) else 0 := by
      refine Finset.sum_bij (fun (d : Fin (K' + 1 - 1)) _ => d.val) ?_ ?_ ?_ ?_
      · intro d _
        exact Finset.mem_range.mpr (by omega)
      · intro d₁ _ d₂ _ h
        exact Fin.ext h
      · intro d hd
        exact ⟨⟨d, by have := Finset.mem_range.mp hd; omega⟩, Finset.mem_univ _, rfl⟩
      · intro d _
        rw [hbuf d]
        split_ifs <;> ring
    rw [hsum]
    have hfilter :
        (∑ d ∈ Finset.range K', if d < j then w (d + 1) * x (t0 + j - 1 - d) else 0) =
          ∑ d ∈ Finset.range (min K' j), w (d + 1) * x (t0 + j - (d + 1)) := by
      rw [← Finset.sum_filter]
      have hset : (Finset.range K').filter (fun d => d < j) = Finset.range (min K' j) := by
        ext d
        simp only [Finset.mem_filter, Finset.mem_range, lt_min_iff]
      rw [hset]
      refine Finset.sum_congr rfl fun d _ => ?_
      have hidx : t0 + j - 1 - d = t0 + j - (d + 1) := by omega
      rw [hidx]
    rw [hfilter]
    have hmin : min (K' + 1) (j + 1) = min K' j + 1 := by omega
    rw [hmin, Finset.sum_range_succ']
    simp only [Nat.sub_zero, add_comm]

/-- Exact no-reset shift-buffer invariant: after `t` prefill steps, slot `d` holds
`x (t - 1 - d)` whenever `d < t`, and `0` otherwise. -/
theorem convBufPrefill_noReset_spec (K : ℕ) (x : ℕ → ℝ) (t : ℕ) :
    ∀ d : Fin (K - 1),
      (convBufPrefill K (fun _ => false) x t).buf d =
        if d.val < t then x (t - 1 - d.val) else 0 := by
  induction t with
  | zero =>
    intro d
    simp [convBufPrefill, convBufInit]
  | succ t ih =>
    intro d
    simp only [convBufPrefill, Bool.false_eq_true, ↓reduceIte, convBufAdvance]
    by_cases h0 : d.val = 0
    · simp only [h0, ↓reduceDIte, Nat.zero_lt_succ, ↓reduceIte, Nat.add_sub_cancel, Nat.sub_zero]
    · simp only [h0, ↓reduceDIte]
      rw [ih ⟨d.val - 1, by omega⟩]
      by_cases hlt : d.val < t + 1
      · have hlt' : d.val - 1 < t := by omega
        have hidx : t - 1 - (d.val - 1) = t + 1 - 1 - d.val := by omega
        simp only [hlt, hlt', ↓reduceIte, hidx]
      · have hlt' : ¬ d.val - 1 < t := by omega
        simp only [hlt, hlt', ↓reduceIte]

/-- **Exact Incremental Causal Short-Conv Equivalence (`convBufStep_eq_truncCausalConv`, `§VII.1`):**
For EVERY kernel width `K : ℕ`, step `t : ℕ`, taps `w`, and signal `x`, one incremental step
of the `(K - 1)`-slot shift buffer reproduces `Chord.truncCausalConv K 0 t w x` identically. -/
theorem convBufStep_eq_truncCausalConv (K t : ℕ) (w x : ℕ → ℝ) :
    (convBufStep K false w (convBufPrefill K (fun _ => false) x t) (x t)).2 =
      truncCausalConv K 0 t w x := by
  simp only [convBufStep, Bool.false_eq_true, ↓reduceIte]
  have h := convBufRead_eq_truncCausalConv_of_buf (K := K) (t0 := 0) (j := t) (w := w) (x := x)
    (st := convBufPrefill K (fun _ => false) x t) (fun d => by
      simpa [Nat.zero_add] using convBufPrefill_noReset_spec K x t d)
  simpa [Nat.zero_add] using h

/-- Document-reset pre-step invariant: at offset `j` from a document start `t0` with no
intervening resets in `(t0, t0 + j]`, the pre-step shift buffer entering step `t0 + j` holds
`x (t0 + j - 1 - d)` for `d < j` and `0` otherwise (zero leakage from positions `< t0`). -/
theorem convBufPreState_docReset_spec (K t0 : ℕ) (docStart : ℕ → Bool) (x : ℕ → ℝ)
    (hstart : docStart t0 = true) :
    ∀ j : ℕ, (∀ i, t0 < i → i ≤ t0 + j → docStart i = false) →
      ∀ d : Fin (K - 1),
        (convBufPreState K docStart x (t0 + j)).buf d =
          if d.val < j then x (t0 + j - 1 - d.val) else 0 := by
  intro j
  induction j with
  | zero =>
    intro _ d
    simp [convBufPreState, hstart, convBufInit]
  | succ j ih =>
    intro hno d
    have hno_curr : docStart (t0 + (j + 1)) = false := hno (t0 + (j + 1)) (by omega) le_rfl
    have hno_prev : ∀ i, t0 < i → i ≤ t0 + j → docStart i = false :=
      fun i h1 h2 => hno i h1 (by omega)
    have hstep : convBufPreState K docStart x (t0 + (j + 1)) =
        convBufAdvance K (convBufPreState K docStart x (t0 + j)) (x (t0 + j)) := by
      unfold convBufPreState
      rw [hno_curr]
      simp only [Bool.false_eq_true, ↓reduceIte]
      have heq : t0 + (j + 1) = (t0 + j) + 1 := by omega
      rw [heq, convBufPrefill]
    rw [hstep]
    simp only [convBufAdvance]
    by_cases h0 : d.val = 0
    · simp only [h0, ↓reduceDIte, Nat.zero_lt_succ, ↓reduceIte]
      have hidx : t0 + (j + 1) - 1 - 0 = t0 + j := by omega
      rw [hidx]
    · simp only [h0, ↓reduceDIte]
      rw [ih hno_prev ⟨d.val - 1, by omega⟩]
      by_cases hlt : d.val < j + 1
      · have hlt' : d.val - 1 < j := by omega
        have hidx : t0 + j - 1 - (d.val - 1) = t0 + (j + 1) - 1 - d.val := by omega
        simp only [hlt, hlt', ↓reduceIte, hidx]
      · have hlt' : ¬ d.val - 1 < j := by omega
        simp only [hlt, hlt', ↓reduceIte]

/-- **Document-Reset Causal Conv Decode Equivalence (`convBufStep_docReset_eq_truncCausalConv`, `§VII.1`):**
Within any document starting at `t0` (`docStart t0 = true`, no resets in `(t0, t0 + j]`),
incremental streaming `convBufStep` reproduces `Chord.truncCausalConv K t0 j w x` identically
with zero cross-document leakage. -/
theorem convBufStep_docReset_eq_truncCausalConv (K t0 j : ℕ) (docStart : ℕ → Bool) (w x : ℕ → ℝ)
    (hstart : docStart t0 = true)
    (hno : ∀ i, t0 < i → i ≤ t0 + j → docStart i = false) :
    (convBufStep K (docStart (t0 + j)) w (convBufPrefill K docStart x (t0 + j)) (x (t0 + j))).2 =
      truncCausalConv K t0 j w x := by
  change convBufRead K w (convBufPreState K docStart x (t0 + j)) (x (t0 + j)) =
    truncCausalConv K t0 j w x
  exact convBufRead_eq_truncCausalConv_of_buf
    (convBufPreState_docReset_spec K t0 docStart x hstart j hno)

/-- **Multi-Step Prefill + `k * decode_step` Equivalence for Causal Short-Conv (`§VII.1`):**
Prefilling `P` tokens and executing `k` incremental decode steps produces the exact state
`convBufPrefill K docStart x (P + k)` and exact full-sequence output at every continuation step
`P + s` (`s < k`). -/
theorem convBuf_prefill_then_decode_exact (K P : ℕ) (docStart : ℕ → Bool) (w x : ℕ → ℝ) :
    ∀ k : ℕ,
      convBufDecodeState K docStart x (convBufPrefill K docStart x P) P k =
        convBufPrefill K docStart x (P + k) ∧
      (∀ s < k,
        (convBufStep K (docStart (P + s)) w
          (convBufDecodeState K docStart x (convBufPrefill K docStart x P) P s) (x (P + s))).2 =
          (convBufStep K (docStart (P + s)) w
            (convBufPrefill K docStart x (P + s)) (x (P + s))).2) := by
  have hst : ∀ k : ℕ,
      convBufDecodeState K docStart x (convBufPrefill K docStart x P) P k =
        convBufPrefill K docStart x (P + k) := by
    intro k
    induction k with
    | zero => simp [convBufDecodeState]
    | succ k ih =>
      simp only [convBufDecodeState, convBufStep, ih]
      have heq : P + (k + 1) = (P + k) + 1 := by omega
      rw [heq, convBufPrefill]
  intro k
  exact ⟨hst k, fun s _ => by rw [hst s]⟩

/-!
## §VII.2 Exact Incremental Bounded Sliding-Window `W` Ring Buffer (`WindowRingState`)
-/

/-- Fixed-capacity `W`-slot circular sliding-window ring buffer (`0 < W`).
Every buffer array is indexed by `Fin W` and `filled ≤ W`, so state size is strictly
`O(W (dK + dV))`, completely independent of context length `L`. -/
structure WindowRingState (W dK dV : ℕ) where
  /-- Circular key buffer indexed by slot `Fin W`. -/
  keys : Fin W → Fin dK → ℝ
  /-- Circular value buffer indexed by slot `Fin W`. -/
  vals : Fin W → Fin dV → ℝ
  /-- Circular document-ID buffer indexed by slot `Fin W`. -/
  docIds : Fin W → ℕ
  /-- Next write slot modulo `W`. -/
  nextSlot : Fin W
  /-- Number of populated slots (`min W t ≤ W`). -/
  filled : ℕ

/-- Initial empty sliding-window ring buffer (`W > 0`). -/
def windowRingInit {W : ℕ} (hW : 0 < W) (dK dV : ℕ) : WindowRingState W dK dV :=
  ⟨fun _ _ => 0, fun _ _ => 0, fun _ => 0, ⟨0, hW⟩, 0⟩

/-- Push one token's `(k_t, v_t, doc_t)` into the circular ring buffer in `O(dK + dV)` time. -/
def windowRingPush {W dK dV : ℕ} (hW : 0 < W) (st : WindowRingState W dK dV)
    (k_t : Fin dK → ℝ) (v_t : Fin dV → ℝ) (doc_t : ℕ) : WindowRingState W dK dV :=
  ⟨Function.update st.keys st.nextSlot k_t,
   Function.update st.vals st.nextSlot v_t,
   Function.update st.docIds st.nextSlot doc_t,
   ⟨(st.nextSlot.val + 1) % W, Nat.mod_lt _ hW⟩,
   min W (st.filled + 1)⟩

/-- Active populated ring-buffer slots matching the current document `doc_t`. -/
def windowRingDocSlots {W dK dV : ℕ} (st : WindowRingState W dK dV) (doc_t : ℕ) :
    Finset (Fin W) :=
  Finset.univ.filter (fun s => s.val < st.filled ∧ st.docIds s = doc_t)

/-- Null-key softmax attention readout computed directly over the `≤ W` active same-document
slots of the ring buffer (`O(W (dK + dV))`, independent of `L`). -/
noncomputable def windowRingRead {W dK dV : ℕ}
    (scoreFn : (Fin dK → ℝ) → (Fin dK → ℝ) → ℝ) (s_null : ℝ)
    (st : WindowRingState W dK dV) (q_t : Fin dK → ℝ) (doc_t : ℕ) : Fin dV → ℝ :=
  let active := windowRingDocSlots st doc_t
  let denom := Real.exp s_null + ∑ s ∈ active, Real.exp (scoreFn q_t (st.keys s))
  fun r => (∑ s ∈ active, Real.exp (scoreFn q_t (st.keys s)) * st.vals s r) / denom

/-- Inclusive causal single-token sliding-window decode step: writes `(k_t, v_t, doc_t)` into
`nextSlot`, then evaluates `windowRingRead` over the active same-document ring slots. -/
noncomputable def windowRingDecodeStep {W dK dV : ℕ} (hW : 0 < W)
    (scoreFn : (Fin dK → ℝ) → (Fin dK → ℝ) → ℝ) (s_null : ℝ)
    (st : WindowRingState W dK dV) (q_t k_t : Fin dK → ℝ) (v_t : Fin dV → ℝ) (doc_t : ℕ) :
    WindowRingState W dK dV × (Fin dV → ℝ) :=
  let st' := windowRingPush hW st k_t v_t doc_t
  (st', windowRingRead scoreFn s_null st' q_t doc_t)

/-- Prefill the sliding-window ring buffer over prefix positions `0 .. t - 1`. -/
def windowRingPrefill {W dK dV : ℕ} (hW : 0 < W)
    (k : ℕ → Fin dK → ℝ) (v : ℕ → Fin dV → ℝ) (doc : ℕ → ℕ) :
    ℕ → WindowRingState W dK dV
  | 0 => windowRingInit hW dK dV
  | t + 1 => windowRingPush hW (windowRingPrefill hW k v doc t) (k t) (v t) (doc t)

/-- Multi-step ring-buffer decode state after advancing `k_steps` steps from `st` at `start`. -/
def windowRingDecodeState {W dK dV : ℕ} (hW : 0 < W)
    (k : ℕ → Fin dK → ℝ) (v : ℕ → Fin dV → ℝ) (doc : ℕ → ℕ)
    (st : WindowRingState W dK dV) (start : ℕ) : ℕ → WindowRingState W dK dV
  | 0 => st
  | n + 1 =>
    windowRingPush hW (windowRingDecodeState hW k v doc st start n)
      (k (start + n)) (v (start + n)) (doc (start + n))

/-- Full-sequence declarative causal sliding-window vector attention with learned null key
`s_null` and strict document isolation over `Chord.windowIndices W t`. -/
noncomputable def fullWindowAttnVec {dK dV : ℕ} (W : ℕ)
    (scoreFn : (Fin dK → ℝ) → (Fin dK → ℝ) → ℝ) (s_null : ℝ)
    (q k : ℕ → Fin dK → ℝ) (v : ℕ → Fin dV → ℝ) (doc : ℕ → ℕ) (t : ℕ) : Fin dV → ℝ :=
  let valid := (windowIndices W t).filter (fun j => doc j = doc t)
  let denom := Real.exp s_null + ∑ j ∈ valid, Real.exp (scoreFn (q t) (k j))
  fun r => (∑ j ∈ valid, Real.exp (scoreFn (q t) (k j)) * v j r) / denom

/-- Exact ring-buffer prefill invariant (`§VII.2`): after `t` pushes:
1. `nextSlot.val = t % W`,
2. `filled = min W t` (hence always `≤ W`),
3. every recent position `j < t` with `t ≤ j + W` resides at slot `⟨j % W, _⟩` with exact
   `(k j, v j, doc j)`. -/
theorem windowRingPrefill_invariant {W dK dV : ℕ} (hW : 0 < W)
    (k : ℕ → Fin dK → ℝ) (v : ℕ → Fin dV → ℝ) (doc : ℕ → ℕ) :
    ∀ t : ℕ,
      (windowRingPrefill hW k v doc t).nextSlot.val = t % W ∧
      (windowRingPrefill hW k v doc t).filled = min W t ∧
      (∀ j < t, t ≤ j + W →
        (windowRingPrefill hW k v doc t).keys ⟨j % W, Nat.mod_lt j hW⟩ = k j ∧
        (windowRingPrefill hW k v doc t).vals ⟨j % W, Nat.mod_lt j hW⟩ = v j ∧
        (windowRingPrefill hW k v doc t).docIds ⟨j % W, Nat.mod_lt j hW⟩ = doc j) := by
  intro t
  induction t with
  | zero =>
    refine ⟨?_, ?_, fun j hj _ => absurd hj (Nat.not_lt_zero j)⟩
    · simp [windowRingPrefill, windowRingInit]
    · simp [windowRingPrefill, windowRingInit]
  | succ t ih =>
    rcases ih with ⟨hnext, hfill, hmem⟩
    refine ⟨?_, ?_, ?_⟩
    · simp only [windowRingPrefill, windowRingPush, hnext]
      rw [Nat.mod_add_mod]
    · simp only [windowRingPrefill, windowRingPush, hfill]
      omega
    · intro j hjt hwin
      simp only [windowRingPrefill, windowRingPush]
      by_cases hjeq : j = t
      · subst hjeq
        have hslot : (⟨j % W, Nat.mod_lt j hW⟩ : Fin W) = (windowRingPrefill hW k v doc j).nextSlot :=
          Fin.ext hnext.symm
        rw [hslot, Function.update_self, Function.update_self, Function.update_self]
        exact ⟨rfl, rfl, rfl⟩
      · have hjlt : j < t := by omega
        have hdiff_lt : t - j < W := by omega
        have hmod_ne : j % W ≠ t % W := by
          intro hmod
          have hdiv : W ∣ (t - j) := by
            have h1 := Nat.div_add_mod t W
            have h2 := Nat.div_add_mod j W
            have hq : j / W ≤ t / W := Nat.div_le_div_right (le_of_lt hjlt)
            refine ⟨t / W - j / W, ?_⟩
            rw [Nat.mul_sub_left_distrib]
            omega
          have hpos : 0 < t - j := by omega
          have hle : W ≤ t - j := Nat.le_of_dvd hpos hdiv
          omega
        have hslot_ne : (⟨j % W, Nat.mod_lt j hW⟩ : Fin W) ≠ (windowRingPrefill hW k v doc t).nextSlot := by
          intro heq
          have hval : j % W = (windowRingPrefill hW k v doc t).nextSlot.val := congrArg Fin.val heq
          rw [hnext] at hval
          exact hmod_ne hval
        rw [Function.update_of_ne hslot_ne, Function.update_of_ne hslot_ne,
          Function.update_of_ne hslot_ne]
        exact hmem j hjlt (by omega)

/-- **Exact Ring-Buffer Modulo Bijection (`windowRing_index_bijection`, `§VII.2`):**
For every `W > 0` and `t : ℕ` (both before wrap-around `t + 1 ≤ W` and after arbitrary
wrap-around `t + 1 > W`), `j ↦ ⟨j % W, _⟩` is a bijection from `Chord.windowIndices W t` onto
`{s : Fin W | s.val < min W (t + 1)}`. -/
theorem windowRing_index_bijection {W : ℕ} (hW : 0 < W) (t : ℕ) :
    (∀ j ∈ windowIndices W t, j % W < min W (t + 1)) ∧
    (∀ j₁ ∈ windowIndices W t, ∀ j₂ ∈ windowIndices W t, j₁ % W = j₂ % W → j₁ = j₂) ∧
    (∀ s : Fin W, s.val < min W (t + 1) →
      ∃ j ∈ windowIndices W t, j % W = s.val) := by
  refine ⟨?_, ?_, ?_⟩
  · intro j hj
    rw [mem_windowIndices] at hj
    by_cases hwrap : t + 1 ≤ W
    · have hmin : min W (t + 1) = t + 1 := min_eq_right hwrap
      rw [hmin, Nat.mod_eq_of_lt (by omega)]
      omega
    · have hmin : min W (t + 1) = W := min_eq_left (by omega)
      rw [hmin]
      exact Nat.mod_lt j hW
  · intro j₁ hj₁ j₂ hj₂ hmod
    rw [mem_windowIndices] at hj₁ hj₂
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have hdiv : W ∣ (j₂ - j₁) := by
        have h1 := Nat.div_add_mod j₁ W
        have h2 := Nat.div_add_mod j₂ W
        have hq : j₁ / W ≤ j₂ / W := Nat.div_le_div_right (le_of_lt hlt)
        refine ⟨j₂ / W - j₁ / W, ?_⟩
        rw [Nat.mul_sub_left_distrib]
        omega
      have hle : W ≤ j₂ - j₁ := Nat.le_of_dvd (by omega) hdiv
      omega
    · have hdiv : W ∣ (j₁ - j₂) := by
        have h1 := Nat.div_add_mod j₁ W
        have h2 := Nat.div_add_mod j₂ W
        have hq : j₂ / W ≤ j₁ / W := Nat.div_le_div_right (le_of_lt hgt)
        refine ⟨j₁ / W - j₂ / W, ?_⟩
        rw [Nat.mul_sub_left_distrib]
        omega
      have hle : W ≤ j₁ - j₂ := Nat.le_of_dvd (by omega) hdiv
      omega
  · intro s hs
    by_cases hwrap : t + 1 ≤ W
    · have hmin : min W (t + 1) = t + 1 := min_eq_right hwrap
      rw [hmin] at hs
      refine ⟨s.val, ?_, Nat.mod_eq_of_lt s.isLt⟩
      rw [mem_windowIndices]
      omega
    · by_cases hle : s.val ≤ t % W
      · set j := W * (t / W) + s.val
        have htd := Nat.div_add_mod t W
        have hmod_lt : t % W < W := Nat.mod_lt t hW
        refine ⟨j, ?_, ?_⟩
        · rw [mem_windowIndices]
          constructor <;> omega
        · have hmod : (W * (t / W) + s.val) % W = s.val % W := Nat.mul_add_mod W (t / W) s.val
          rw [hmod, Nat.mod_eq_of_lt s.isLt]
      · have hqpos : 1 ≤ t / W := by
          have htd := Nat.div_add_mod t W
          have hmod_lt : t % W < W := Nat.mod_lt t hW
          by_cases hq0 : t / W = 0
          · rw [hq0, Nat.mul_zero, Nat.zero_add] at htd
            omega
          · exact Nat.pos_of_ne_zero hq0
        set j := W * (t / W - 1) + s.val
        have htd := Nat.div_add_mod t W
        have hs_lt : s.val < W := s.isLt
        have hmod_lt : t % W < W := Nat.mod_lt t hW
        have hmul : W * (t / W - 1) + W = W * (t / W) := by
          have h1 : (t / W - 1) + 1 = t / W := by omega
          calc W * (t / W - 1) + W = W * ((t / W - 1) + 1) := by ring
            _ = W * (t / W) := by rw [h1]
        refine ⟨j, ?_, ?_⟩
        · rw [mem_windowIndices]
          constructor <;> omega
        · have hmod : (W * (t / W - 1) + s.val) % W = s.val % W :=
            Nat.mul_add_mod W (t / W - 1) s.val
          rw [hmod, Nat.mod_eq_of_lt s.isLt]

/-- **Exact Incremental Sliding-Window Ring Attention Equivalence
(`windowRing_decode_eq_fullWindowAttn`, `§VII.2`):**
For EVERY window width `W > 0` and EVERY token position `t : ℕ` (both before and after
arbitrary circular wrap-around), one incremental `windowRingDecodeStep` reproduces exact
full-sequence document-masked sliding-window attention `fullWindowAttnVec` identically. -/
theorem windowRing_decode_eq_fullWindowAttn {W dK dV : ℕ} (hW : 0 < W)
    (scoreFn : (Fin dK → ℝ) → (Fin dK → ℝ) → ℝ) (s_null : ℝ)
    (q k : ℕ → Fin dK → ℝ) (v : ℕ → Fin dV → ℝ) (doc : ℕ → ℕ) (t : ℕ) :
    (windowRingDecodeStep hW scoreFn s_null (windowRingPrefill hW k v doc t)
      (q t) (k t) (v t) (doc t)).2 =
      fullWindowAttnVec W scoreFn s_null q k v doc t := by
  have hpush_eq : windowRingPush hW (windowRingPrefill hW k v doc t) (k t) (v t) (doc t) =
      windowRingPrefill hW k v doc (t + 1) := rfl
  set st' := windowRingPrefill hW k v doc (t + 1)
  have hinv := windowRingPrefill_invariant hW k v doc (t + 1)
  rcases hinv with ⟨_, hfill, hmem⟩
  change st'.filled = min W (t + 1) at hfill
  have hbij := windowRing_index_bijection hW t
  rcases hbij with ⟨hmap, hinj, hsurj⟩
  have hsum_eq : ∀ (g : (Fin dK → ℝ) → (Fin dV → ℝ) → ℝ),
      ∑ s ∈ windowRingDocSlots st' (doc t), g (st'.keys s) (st'.vals s) =
        ∑ j ∈ (windowIndices W t).filter (fun j => doc j = doc t), g (k j) (v j) := by
    intro g
    symm
    refine Finset.sum_bij (fun j _ => (⟨j % W, Nat.mod_lt j hW⟩ : Fin W)) ?_ ?_ ?_ ?_
    · intro j hj
      simp only [Finset.mem_filter] at hj
      have hjw := (mem_windowIndices W t j).mp hj.1
      have hslot := hmem j (by omega) (by omega)
      simp only [windowRingDocSlots, Finset.mem_filter, Finset.mem_univ, true_and]
      rw [hfill]
      exact ⟨hmap j hj.1, by rw [hslot.2.2, hj.2]⟩
    · intro j₁ hj₁ j₂ hj₂ heq
      simp only [Finset.mem_filter] at hj₁ hj₂
      exact hinj j₁ hj₁.1 j₂ hj₂.1 (congrArg Fin.val heq)
    · intro s hs
      simp only [windowRingDocSlots, Finset.mem_filter, Finset.mem_univ, true_and] at hs
      rw [hfill] at hs
      obtain ⟨j, hjw, hmod⟩ := hsurj s hs.1
      have hjw' := (mem_windowIndices W t j).mp hjw
      have hslot := hmem j (by omega) (by omega)
      have hs_eq : (⟨j % W, Nat.mod_lt j hW⟩ : Fin W) = s := Fin.ext hmod
      refine ⟨j, ?_, hs_eq⟩
      simp only [Finset.mem_filter]
      refine ⟨hjw, ?_⟩
      rw [← hslot.2.2, hs_eq, hs.2]
    · intro j hj
      simp only [Finset.mem_filter] at hj
      have hjw := (mem_windowIndices W t j).mp hj.1
      have hslot := hmem j (by omega) (by omega)
      rw [hslot.1, hslot.2.1]
  funext r
  unfold windowRingDecodeStep windowRingRead fullWindowAttnVec
  change (∑ s ∈ windowRingDocSlots st' (doc t),
      Real.exp (scoreFn (q t) (st'.keys s)) * st'.vals s r) /
      (Real.exp s_null + ∑ s ∈ windowRingDocSlots st' (doc t),
        Real.exp (scoreFn (q t) (st'.keys s))) =
    (∑ j ∈ (windowIndices W t).filter (fun j => doc j = doc t),
      Real.exp (scoreFn (q t) (k j)) * v j r) /
      (Real.exp s_null + ∑ j ∈ (windowIndices W t).filter (fun j => doc j = doc t),
        Real.exp (scoreFn (q t) (k j)))
  rw [hsum_eq (fun kv vv => Real.exp (scoreFn (q t) kv) * vv r),
    hsum_eq (fun kv _ => Real.exp (scoreFn (q t) kv))]

/-- Exact specialization to `Chord.windowAttn` (single document, scalar value):
`windowRingDecodeStep` matches `Chord.windowAttn` from `Chord.WindowAndPointer` identically. -/
theorem windowRing_decode_eq_chord_windowAttn {W dK : ℕ} (hW : 0 < W)
    (scoreFn : (Fin dK → ℝ) → (Fin dK → ℝ) → ℝ) (s_null : ℝ)
    (q k : ℕ → Fin dK → ℝ) (v : ℕ → ℝ) (t : ℕ) :
    (windowRingDecodeStep hW scoreFn s_null
      (windowRingPrefill hW k (fun j _ => v j) (fun _ => 0) t)
      (q t) (k t) (fun _ => v t) 0).2 (⟨0, Nat.zero_lt_one⟩ : Fin 1) =
      windowAttn W t s_null (fun j => scoreFn (q t) (k j)) v := by
  rw [windowRing_decode_eq_fullWindowAttn hW scoreFn s_null q k (fun j _ => v j) (fun _ => 0) t]
  unfold fullWindowAttnVec windowAttn nullKeyAttn nullKeyDenom
  simp

/-- **Multi-Step Prefill + `k * decode_step` Equivalence for Sliding-Window Ring Buffer (`§VII.2`):**
Prefilling `P` tokens and executing `k` incremental decode steps reproduces the exact state
`windowRingPrefill hW k v doc (P + k)` and exact `fullWindowAttnVec` at every continuation step
`P + s` (`s < k`). -/
theorem windowRing_prefill_then_decode_exact {W dK dV : ℕ} (hW : 0 < W)
    (scoreFn : (Fin dK → ℝ) → (Fin dK → ℝ) → ℝ) (s_null : ℝ)
    (q k : ℕ → Fin dK → ℝ) (v : ℕ → Fin dV → ℝ) (doc : ℕ → ℕ) (P : ℕ) :
    ∀ n : ℕ,
      windowRingDecodeState hW k v doc (windowRingPrefill hW k v doc P) P n =
        windowRingPrefill hW k v doc (P + n) ∧
      (∀ s < n,
        (windowRingDecodeStep hW scoreFn s_null
          (windowRingDecodeState hW k v doc (windowRingPrefill hW k v doc P) P s)
          (q (P + s)) (k (P + s)) (v (P + s)) (doc (P + s))).2 =
          fullWindowAttnVec W scoreFn s_null q k v doc (P + s)) := by
  have hst : ∀ n : ℕ,
      windowRingDecodeState hW k v doc (windowRingPrefill hW k v doc P) P n =
        windowRingPrefill hW k v doc (P + n) := by
    intro n
    induction n with
    | zero => simp [windowRingDecodeState]
    | succ n ih =>
      simp only [windowRingDecodeState, ih]
      have heq : P + (n + 1) = (P + n) + 1 := by omega
      rw [heq, windowRingPrefill]
  intro n
  refine ⟨hst n, fun s _ => ?_⟩
  rw [hst s]
  exact windowRing_decode_eq_fullWindowAttn hW scoreFn s_null q k v doc (P + s)

/-!
## §VII.3 Exact Incremental Recurrent Delta-Rule State (`DeltaDecodeState`)
-/

/-- Fixed-size `m × d` recurrent Delta-Rule decode state with last seen document ID for automatic
streaming document-boundary resets. State size is `m * d` scalars + 1 document tag, strictly
`O(1)` independent of context length `L`. -/
structure DeltaDecodeState (m d : ℕ) where
  /-- Fixed `m × d` recurrent associative state matrix `S_t`. -/
  S : Fin m → Fin d → ℝ
  /-- Most recently processed document ID (`none` before step `0`). -/
  lastDoc : Option ℕ

/-- Initial zero recurrent Delta-Rule state. -/
def deltaDecodeInit (m d : ℕ) : DeltaDecodeState m d :=
  ⟨0, none⟩

/-- Streaming document-start indicator derived from document IDs `doc : ℕ → ℕ`:
`true` at `t = 0` or whenever `doc (t - 1) ≠ doc t`. -/
def streamDocStart (doc : ℕ → ℕ) (t : ℕ) : Bool :=
  if t = 0 then true else decide (doc (t - 1) ≠ doc t)

/-- Single incremental decode step for segmented Householder Gated Delta (`Chord.deltaStep`):
resets `S` to `0` automatically on document change, reads `pre · q_t`, updates
`S' = a_t pre (I - β_t k_t k_tᵀ) + β_t v_t k_tᵀ`, and returns `(nextState, read)`. -/
def deltaDecodeStep {m d : ℕ} (st : DeltaDecodeState m d) (doc_t : ℕ)
    (a_t β_t : ℝ) (q_t k_t : Fin d → ℝ) (v_t : Fin m → ℝ) :
    DeltaDecodeState m d × (Fin m → ℝ) :=
  let isStart : Bool := match st.lastDoc with
    | none => true
    | some prev => decide (prev ≠ doc_t)
  let pre := fromZero isStart st.S
  let read := deltaMatVec pre q_t
  let S' := deltaStep a_t β_t k_t v_t pre
  (⟨S', some doc_t⟩, read)

/-- Prefill the recurrent Delta-Rule state over prefix positions `0 .. t - 1`. -/
def deltaDecodePrefill {m d : ℕ} (doc : ℕ → ℕ) (a β : ℕ → ℝ)
    (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) : ℕ → DeltaDecodeState m d
  | 0 => deltaDecodeInit m d
  | t + 1 =>
    (deltaDecodeStep (deltaDecodePrefill doc a β k v t)
      (doc t) (a t) (β t) 0 (k t) (v t)).1

/-- Multi-step decode state after advancing `n` steps from `st` starting at `start`. -/
def deltaDecodeState {m d : ℕ} (doc : ℕ → ℕ) (a β : ℕ → ℝ)
    (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ)
    (st : DeltaDecodeState m d) (start : ℕ) : ℕ → DeltaDecodeState m d
  | 0 => st
  | n + 1 =>
    (deltaDecodeStep (deltaDecodeState doc a β k v st start n)
      (doc (start + n)) (a (start + n)) (β (start + n)) 0
      (k (start + n)) (v (start + n))).1

/-- Exact Delta prefill invariant: `deltaDecodePrefill` matches `Chord.segmentedDeltaFrom`
identically at every step `t : ℕ`, with exact `lastDoc` tracking. -/
theorem deltaDecodePrefill_eq_segmentedDeltaFrom {m d : ℕ} (doc : ℕ → ℕ) (a β : ℕ → ℝ)
    (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) :
    ∀ t : ℕ,
      (deltaDecodePrefill doc a β k v t).S =
        segmentedDeltaFrom (streamDocStart doc) 0 a β k v t ∧
      (deltaDecodePrefill doc a β k v t).lastDoc =
        if t = 0 then none else some (doc (t - 1)) := by
  intro t
  induction t with
  | zero =>
    simp [deltaDecodePrefill, deltaDecodeInit, segmentedDeltaFrom]
  | succ t ih =>
    rcases ih with ⟨hS, hdoc⟩
    refine ⟨?_, ?_⟩
    · simp only [deltaDecodePrefill, deltaDecodeStep, segmentedDeltaFrom, hS, hdoc]
      cases t with
      | zero =>
        simp [streamDocStart]
      | succ t' =>
        simp [streamDocStart]
    · simp [deltaDecodePrefill, deltaDecodeStep]

/-- **Exact Incremental Delta-Rule Read Equivalence (`deltaDecodeStep_eq_segmentedDeltaRead`, `§VII.3`):**
For EVERY token step `t : ℕ`, one incremental `deltaDecodeStep` reproduces exact full-sequence
`Chord.segmentedDeltaRead (streamDocStart doc) 0 a β q k v t` identically. -/
theorem deltaDecodeStep_eq_segmentedDeltaRead {m d : ℕ} (doc : ℕ → ℕ) (a β : ℕ → ℝ)
    (q k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) (t : ℕ) :
    (deltaDecodeStep (deltaDecodePrefill doc a β k v t)
      (doc t) (a t) (β t) (q t) (k t) (v t)).2 =
      segmentedDeltaRead (streamDocStart doc) 0 a β q k v t := by
  have ⟨hS, hdoc⟩ := deltaDecodePrefill_eq_segmentedDeltaFrom doc a β k v t
  simp only [deltaDecodeStep, segmentedDeltaRead, hS, hdoc]
  cases t with
  | zero => simp [streamDocStart]
  | succ t' => simp [streamDocStart]

/-- **Document-Boundary Zero Read Isolation (`deltaDecode_docBoundary_zero`, `§VII.3`):**
At any document start (`t = 0` or `doc (t - 1) ≠ doc t`), the incremental Delta decode read is
identically `0`. -/
theorem deltaDecode_docBoundary_zero {m d : ℕ} (doc : ℕ → ℕ) (a β : ℕ → ℝ)
    (q k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) (t : ℕ)
    (hbound : t = 0 ∨ doc (t - 1) ≠ doc t) :
    (deltaDecodeStep (deltaDecodePrefill doc a β k v t)
      (doc t) (a t) (β t) (q t) (k t) (v t)).2 = 0 := by
  rw [deltaDecodeStep_eq_segmentedDeltaRead]
  refine segmentedDeltaRead_docStart_zero (streamDocStart doc) 0 a β q k v t ?_
  unfold streamDocStart
  rcases hbound with rfl | hne
  · simp
  · by_cases ht : t = 0
    · simp [ht]
    · simp [ht, hne]

/-- **Multi-Step Prefill + `k * decode_step` Equivalence for Recurrent Delta-Rule (`§VII.3`):**
Prefilling `P` tokens and executing `n` incremental decode steps reproduces exact
`segmentedDeltaFrom` at `P + n` and exact `segmentedDeltaRead` at every `P + s` (`s < n`). -/
theorem deltaDecode_prefill_then_decode_exact {m d : ℕ} (doc : ℕ → ℕ) (a β : ℕ → ℝ)
    (q k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) (P : ℕ) :
    ∀ n : ℕ,
      deltaDecodeState doc a β k v (deltaDecodePrefill doc a β k v P) P n =
        deltaDecodePrefill doc a β k v (P + n) ∧
      (∀ s < n,
        (deltaDecodeStep (deltaDecodeState doc a β k v (deltaDecodePrefill doc a β k v P) P s)
          (doc (P + s)) (a (P + s)) (β (P + s)) (q (P + s)) (k (P + s)) (v (P + s))).2 =
          segmentedDeltaRead (streamDocStart doc) 0 a β q k v (P + s)) := by
  have hst : ∀ n : ℕ,
      deltaDecodeState doc a β k v (deltaDecodePrefill doc a β k v P) P n =
        deltaDecodePrefill doc a β k v (P + n) := by
    intro n
    induction n with
    | zero => simp [deltaDecodeState]
    | succ n ih =>
      simp only [deltaDecodeState, ih]
      have heq : P + (n + 1) = (P + n) + 1 := by omega
      rw [heq, deltaDecodePrefill]
  intro n
  refine ⟨hst n, fun s _ => ?_⟩
  rw [hst s]
  exact deltaDecodeStep_eq_segmentedDeltaRead doc a β q k v (P + s)

/-!
## §VII.4 Exact Incremental `O(1)` 3-Order Lexical Suffix-Backoff Pointer Table (`SuffixPtrDecodeState`)
-/

/-- Streaming `O(1)`-per-token 3-order suffix-backoff lexical pointer table state.
Maintains the top-2 most recent eligible successor slots `(j + 1)` with `j + 2 ≤ step` keyed by
unigram (`tab1`), bigram (`tab2`), and trigram (`tab3`), together with a 3-token history
`(prev1, prev2, prev3) = (ids (step - 1), ids (step - 2), ids (step - 3))`. -/
structure SuffixPtrDecodeState where
  /-- Unigram top-2 eligible successor-slot lookup table. -/
  tab1 : ℕ → Option ℕ × Option ℕ
  /-- Bigram top-2 eligible successor-slot lookup table. -/
  tab2 : ℕ × ℕ → Option ℕ × Option ℕ
  /-- Trigram top-2 eligible successor-slot lookup table. -/
  tab3 : ℕ × ℕ × ℕ → Option ℕ × Option ℕ
  /-- Most recent observed token `ids (step - 1)`. -/
  prev1 : Option ℕ
  /-- Second most recent observed token `ids (step - 2)`. -/
  prev2 : Option ℕ
  /-- Third most recent observed token `ids (step - 3)`. -/
  prev3 : Option ℕ
  /-- Current streaming token index `t`. -/
  step : ℕ

/-- Initial empty 3-order suffix-backoff streaming state at step `0`. -/
def suffixPtrInit : SuffixPtrDecodeState :=
  ⟨fun _ => (none, none), fun _ => (none, none), fun _ => (none, none), none, none, none, 0⟩

/-- Convert a top-2 successor slot pair into a `≤ 2`-element `List SuffixCandidate` of order `m`. -/
def pairToCands (m : ℕ) (p : Option ℕ × Option ℕ) : List SuffixCandidate :=
  match p with
  | (none, _) => []
  | (some s1, none) => [⟨s1, m⟩]
  | (some s1, some s2) => [⟨s1, m⟩, ⟨s2, m⟩]

/-- `O(1)`-per-token candidate lookup from `st` given current token `tok`: performs at most 3
direct table lookups (`tab3`, `tab2`, `tab1`) and merges the `≤ 6` candidates via `insertTop2`. -/
def suffixPtrQuery (st : SuffixPtrDecodeState) (tok : ℕ) :
    Option SuffixCandidate × Option SuffixCandidate :=
  let c3 := match st.prev2, st.prev1 with
    | some z2, some z1 => pairToCands 3 (st.tab3 (z2, z1, tok))
    | _, _ => []
  let c2 := match st.prev1 with
    | some z1 => pairToCands 2 (st.tab2 (z1, tok))
    | none => []
  let c1 := pairToCands 1 (st.tab1 tok)
  (c3 ++ c2 ++ c1).foldl (fun acc c => insertTop2 c acc) (none, none)

/-- `O(1)`-per-token table update after observing `tok` at index `st.step`: promotes the single
newly eligible source position `j = st.step - 1` (successor slot `st.step`, valid when
`st.prev1 = some z1`) into `tab1`, `tab2`, and `tab3` (at most 3 `O(1)` table writes), then
shifts the 3-token history register. -/
def suffixPtrAdvance (st : SuffixPtrDecodeState) (tok : ℕ) : SuffixPtrDecodeState :=
  let tab1' := match st.prev1 with
    | some z1 => Function.update st.tab1 z1 (some st.step, (st.tab1 z1).1)
    | none => st.tab1
  let tab2' := match st.prev2, st.prev1 with
    | some z2, some z1 =>
        Function.update st.tab2 (z2, z1) (some st.step, (st.tab2 (z2, z1)).1)
    | _, _ => st.tab2
  let tab3' := match st.prev3, st.prev2, st.prev1 with
    | some z3, some z2, some z1 =>
        Function.update st.tab3 (z3, z2, z1) (some st.step, (st.tab3 (z3, z2, z1)).1)
    | _, _, _ => st.tab3
  ⟨tab1', tab2', tab3', some tok, st.prev1, st.prev2, st.step + 1⟩

/-- Single incremental `O(1)` decode step for the 3-order lexical pointer: queries `st` for `tok`,
then advances the tables and 3-token history. -/
def suffixPtrDecodeStep (st : SuffixPtrDecodeState) (tok : ℕ) :
    SuffixPtrDecodeState × (Option SuffixCandidate × Option SuffixCandidate) :=
  (suffixPtrAdvance st tok, suffixPtrQuery st tok)

/-- Prefill the `O(1)` 3-order lexical pointer table over prefix positions `0 .. t - 1`. -/
def suffixPtrPrefill (ids : ℕ → ℕ) : ℕ → SuffixPtrDecodeState
  | 0 => suffixPtrInit
  | t + 1 => suffixPtrAdvance (suffixPtrPrefill ids t) (ids t)

/-- Multi-step decode state after advancing `n` steps from `st` starting at `start`. -/
def suffixPtrDecodeState (ids : ℕ → ℕ) (st : SuffixPtrDecodeState) (start : ℕ) :
    ℕ → SuffixPtrDecodeState
  | 0 => st
  | n + 1 => suffixPtrAdvance (suffixPtrDecodeState ids st start n) (ids (start + n))

/-- Eligible unigram source positions `j` with `j + 2 ≤ t` and `ids j = z1`. -/
def eligUnigram (ids : ℕ → ℕ) (t z1 : ℕ) : Finset ℕ :=
  (Finset.range (t - 1)).filter (fun j => ids j = z1)

/-- Eligible bigram source positions `j` with `j + 2 ≤ t`, `1 ≤ j`, `ids (j - 1) = z2`,
and `ids j = z1`. -/
def eligBigram (ids : ℕ → ℕ) (t z2 z1 : ℕ) : Finset ℕ :=
  (Finset.range (t - 1)).filter (fun j => 1 ≤ j ∧ ids (j - 1) = z2 ∧ ids j = z1)

/-- Eligible trigram source positions `j` with `j + 2 ≤ t`, `2 ≤ j`, `ids (j - 2) = z3`,
`ids (j - 1) = z2`, and `ids j = z1`. -/
def eligTrigram (ids : ℕ → ℕ) (t z3 z2 z1 : ℕ) : Finset ℕ :=
  (Finset.range (t - 1)).filter
    (fun j => 2 ≤ j ∧ ids (j - 2) = z3 ∧ ids (j - 1) = z2 ∧ ids j = z1)

/-- Helper bridge between `topTwoSucc` over `(Finset.range n).filter P` and the reversed-list
top-2 extraction used in `Chord.orderTop2`. -/
private theorem pairToCands_topTwoSucc_eq_listFilter (m : ℕ) (P : ℕ → Prop) [DecidablePred P] :
    ∀ n : ℕ,
      pairToCands m (topTwoSucc ((Finset.range n).filter P)) =
        match ((List.range n).filter (fun j => decide (P j))).reverse with
        | [] => []
        | [j1] => [⟨j1 + 1, m⟩]
        | j1 :: j2 :: _ => [⟨j1 + 1, m⟩, ⟨j2 + 1, m⟩] := by
  intro n
  induction n with
  | zero =>
    simp [topTwoSucc_empty, pairToCands]
  | succ n ih =>
    have hfin : (Finset.range (n + 1)).filter P =
        if P n then insert n ((Finset.range n).filter P) else (Finset.range n).filter P := by
      ext j
      by_cases hPn : P n
      · simp only [hPn, ↓reduceIte, Finset.mem_filter, Finset.mem_range, Finset.mem_insert]
        constructor
        · rintro ⟨hj, hPj⟩
          by_cases hjn : j = n
          · exact Or.inl hjn
          · exact Or.inr ⟨by omega, hPj⟩
        · rintro (rfl | ⟨hj, hPj⟩)
          · exact ⟨Nat.lt_succ_self _, hPn⟩
          · exact ⟨by omega, hPj⟩
      · simp only [hPn, ↓reduceIte, Finset.mem_filter, Finset.mem_range]
        constructor
        · rintro ⟨hj, hPj⟩
          have hjn : j ≠ n := fun heq => hPn (heq ▸ hPj)
          exact ⟨by omega, hPj⟩
        · rintro ⟨hj, hPj⟩
          exact ⟨by omega, hPj⟩
    have hlist : ((List.range (n + 1)).filter (fun j => decide (P j))).reverse =
        if P n then n :: ((List.range n).filter (fun j => decide (P j))).reverse
        else ((List.range n).filter (fun j => decide (P j))).reverse := by
      rw [List.range_succ, List.filter_append, List.reverse_append]
      by_cases hPn : P n
      · simp [hPn]
      · simp [hPn]
    rw [hfin, hlist]
    by_cases hPn : P n
    · simp only [hPn, ↓reduceIte]
      have hgt : ∀ x ∈ (Finset.range n).filter P, x < n := by
        intro x hx; exact Finset.mem_range.mp (Finset.mem_filter.mp hx).1
      rw [topTwoSucc_insert_gt hgt]
      set rev := ((List.range n).filter (fun j => decide (P j))).reverse
      cases hrev : rev with
      | nil =>
        have hempty : (Finset.range n).filter P = ∅ := by
          ext j
          simp only [Finset.mem_filter, Finset.mem_range, Finset.notMem_empty, iff_false]
          rintro ⟨hj, hPj⟩
          have hmem : j ∈ rev := by
            simp only [rev, List.mem_reverse, List.mem_filter, List.mem_range, decide_eq_true_eq]
            exact ⟨hj, hPj⟩
          rw [hrev] at hmem
          cases hmem
        simp [hempty, topTwoSucc_empty, pairToCands]
      | cons j1 tl =>
        rw [hrev] at ih
        have hfst : (topTwoSucc ((Finset.range n).filter P)).1 = some (j1 + 1) := by
          cases htl : tl with
          | nil =>
            rw [htl] at ih
            unfold pairToCands at ih
            cases hp : topTwoSucc ((Finset.range n).filter P) with
            | mk a b =>
              rw [hp] at ih
              cases a with
              | none => cases ih
              | some s1 =>
                cases b with
                | none =>
                  simp only [List.cons.injEq, SuffixCandidate.mk.injEq, and_true] at ih
                  simp [ih]
                | some s2 => cases ih
          | cons j2 tl2 =>
            rw [htl] at ih
            unfold pairToCands at ih
            cases hp : topTwoSucc ((Finset.range n).filter P) with
            | mk a b =>
              rw [hp] at ih
              cases a with
              | none => cases ih
              | some s1 =>
                cases b with
                | none => cases ih
                | some s2 =>
                  simp only [List.cons.injEq, SuffixCandidate.mk.injEq, and_true] at ih
                  simp [ih.1]
        simp [pairToCands, hfst]
    · simp only [hPn, ↓reduceIte]
      exact ih

/-- Full 3-order prefill table invariant: after `t` streaming steps, `step = t`,
`(prev1, prev2, prev3)` hold the last 3 tokens, and `tab1`/`tab2`/`tab3` equal `topTwoSucc` of
`eligUnigram`/`eligBigram`/`eligTrigram` identically on every key! -/
theorem suffixPtrPrefill_invariant (ids : ℕ → ℕ) :
    ∀ t : ℕ,
      (suffixPtrPrefill ids t).step = t ∧
      (suffixPtrPrefill ids t).prev1 = (if 1 ≤ t then some (ids (t - 1)) else none) ∧
      (suffixPtrPrefill ids t).prev2 = (if 2 ≤ t then some (ids (t - 2)) else none) ∧
      (suffixPtrPrefill ids t).prev3 = (if 3 ≤ t then some (ids (t - 3)) else none) ∧
      (∀ z1, (suffixPtrPrefill ids t).tab1 z1 = topTwoSucc (eligUnigram ids t z1)) ∧
      (∀ z2 z1, (suffixPtrPrefill ids t).tab2 (z2, z1) = topTwoSucc (eligBigram ids t z2 z1)) ∧
      (∀ z3 z2 z1,
        (suffixPtrPrefill ids t).tab3 (z3, z2, z1) = topTwoSucc (eligTrigram ids t z3 z2 z1)) := by
  intro t
  induction t with
  | zero =>
    refine ⟨rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
    · intro z1; simp [suffixPtrPrefill, suffixPtrInit, eligUnigram, topTwoSucc_empty]
    · intro z2 z1; simp [suffixPtrPrefill, suffixPtrInit, eligBigram, topTwoSucc_empty]
    · intro z3 z2 z1; simp [suffixPtrPrefill, suffixPtrInit, eligTrigram, topTwoSucc_empty]
  | succ t ih =>
    rcases ih with ⟨hstep, hp1, hp2, hp3, ht1, ht2, ht3⟩
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · simp [suffixPtrPrefill, suffixPtrAdvance, hstep]
    · simp [suffixPtrPrefill, suffixPtrAdvance]
    · simp only [suffixPtrPrefill, suffixPtrAdvance, hp1]
      by_cases h1 : 1 ≤ t
      · have h2 : 2 ≤ t + 1 := by omega
        have hsub : t + 1 - 2 = t - 1 := by omega
        simp [h1, h2, hsub]
      · have h2 : ¬ 2 ≤ t + 1 := by omega
        simp [h1, h2]
    · simp only [suffixPtrPrefill, suffixPtrAdvance, hp2]
      by_cases h2 : 2 ≤ t
      · have h3 : 3 ≤ t + 1 := by omega
        have hsub : t + 1 - 3 = t - 2 := by omega
        simp [h2, h3, hsub]
      · have h3 : ¬ 3 ≤ t + 1 := by omega
        simp [h2, h3]
    · -- tab1 update
      intro z1
      simp only [suffixPtrPrefill, suffixPtrAdvance, hstep, hp1]
      by_cases h1 : 1 ≤ t
      · simp only [h1, ↓reduceIte]
        by_cases hz : z1 = ids (t - 1)
        · subst hz
          rw [Function.update_self, ht1]
          have hset : eligUnigram ids (t + 1) (ids (t - 1)) =
              insert (t - 1) (eligUnigram ids t (ids (t - 1))) := by
            ext j
            simp only [eligUnigram, Finset.mem_filter, Finset.mem_range, Finset.mem_insert]
            constructor
            · rintro ⟨hj, hid⟩
              by_cases hjeq : j = t - 1
              · exact Or.inl hjeq
              · exact Or.inr ⟨by omega, hid⟩
            · rintro (rfl | ⟨hj, hid⟩)
              · exact ⟨by omega, rfl⟩
              · exact ⟨by omega, hid⟩
          rw [hset, topTwoSucc_insert_gt (fun j hj => by
            have := Finset.mem_range.mp (Finset.mem_filter.mp hj).1; omega)]
          have ht_eq : t - 1 + 1 = t := by omega
          rw [ht_eq]
        · rw [Function.update_of_ne hz, ht1]
          have hset : eligUnigram ids (t + 1) z1 = eligUnigram ids t z1 := by
            ext j
            simp only [eligUnigram, Finset.mem_filter, Finset.mem_range]
            constructor
            · rintro ⟨hj, hid⟩
              have hne : j ≠ t - 1 := fun heq => hz (by rw [← hid, heq])
              exact ⟨by omega, hid⟩
            · rintro ⟨hj, hid⟩
              exact ⟨by omega, hid⟩
          rw [hset]
      · have ht0 : t = 0 := by omega
        subst ht0
        simp [ht1, eligUnigram]
    · -- tab2 update
      intro z2 z1
      simp only [suffixPtrPrefill, suffixPtrAdvance, hstep, hp1, hp2]
      by_cases h2 : 2 ≤ t
      · have h1 : 1 ≤ t := by omega
        simp only [h1, h2, ↓reduceIte]
        by_cases hz : (z2, z1) = (ids (t - 2), ids (t - 1))
        · rcases Prod.mk.inj hz with ⟨rfl, rfl⟩
          rw [Function.update_self, ht2]
          have hset : eligBigram ids (t + 1) (ids (t - 2)) (ids (t - 1)) =
              insert (t - 1) (eligBigram ids t (ids (t - 2)) (ids (t - 1))) := by
            ext j
            simp only [eligBigram, Finset.mem_filter, Finset.mem_range, Finset.mem_insert]
            constructor
            · rintro ⟨hj, hj1, hprev, hid⟩
              by_cases hjeq : j = t - 1
              · exact Or.inl hjeq
              · exact Or.inr ⟨by omega, hj1, hprev, hid⟩
            · rintro (rfl | ⟨hj, hj1, hprev, hid⟩)
              · refine ⟨by omega, by omega, ?_, rfl⟩
                have hsub : t - 1 - 1 = t - 2 := by omega
                rw [hsub]
              · exact ⟨by omega, hj1, hprev, hid⟩
          rw [hset, topTwoSucc_insert_gt (fun j hj => by
            have := Finset.mem_range.mp (Finset.mem_filter.mp hj).1; omega)]
          have ht_eq : t - 1 + 1 = t := by omega
          rw [ht_eq]
        · rw [Function.update_of_ne hz, ht2]
          have hset : eligBigram ids (t + 1) z2 z1 = eligBigram ids t z2 z1 := by
            ext j
            simp only [eligBigram, Finset.mem_filter, Finset.mem_range]
            constructor
            · rintro ⟨hj, hj1, hprev, hid⟩
              have hne : j ≠ t - 1 := by
                intro heq
                apply hz
                subst heq
                have hsub : t - 1 - 1 = t - 2 := by omega
                rw [hsub] at hprev
                exact Prod.ext hprev.symm hid.symm
              exact ⟨by omega, hj1, hprev, hid⟩
            · rintro ⟨hj, hj1, hprev, hid⟩
              exact ⟨by omega, hj1, hprev, hid⟩
          rw [hset]
      · simp only [h2, ↓reduceIte]
        rw [ht2]
        have hset : eligBigram ids (t + 1) z2 z1 = eligBigram ids t z2 z1 := by
          ext j
          simp only [eligBigram, Finset.mem_filter, Finset.mem_range]
          omega
        rw [hset]
    · -- tab3 update
      intro z3 z2 z1
      simp only [suffixPtrPrefill, suffixPtrAdvance, hstep, hp1, hp2, hp3]
      by_cases h3 : 3 ≤ t
      · have h2 : 2 ≤ t := by omega
        have h1 : 1 ≤ t := by omega
        simp only [h1, h2, h3, ↓reduceIte]
        by_cases hz : (z3, z2, z1) = (ids (t - 3), ids (t - 2), ids (t - 1))
        · rcases Prod.mk.inj hz with ⟨rfl, hz'⟩
          rcases Prod.mk.inj hz' with ⟨rfl, rfl⟩
          rw [Function.update_self, ht3]
          have hset : eligTrigram ids (t + 1) (ids (t - 3)) (ids (t - 2)) (ids (t - 1)) =
              insert (t - 1) (eligTrigram ids t (ids (t - 3)) (ids (t - 2)) (ids (t - 1))) := by
            ext j
            simp only [eligTrigram, Finset.mem_filter, Finset.mem_range, Finset.mem_insert]
            constructor
            · rintro ⟨hj, hj2, hp2', hp1', hid⟩
              by_cases hjeq : j = t - 1
              · exact Or.inl hjeq
              · exact Or.inr ⟨by omega, hj2, hp2', hp1', hid⟩
            · rintro (rfl | ⟨hj, hj2, hp2', hp1', hid⟩)
              · refine ⟨by omega, by omega, ?_, ?_, rfl⟩
                · have hsub : t - 1 - 2 = t - 3 := by omega
                  rw [hsub]
                · have hsub : t - 1 - 1 = t - 2 := by omega
                  rw [hsub]
              · exact ⟨by omega, hj2, hp2', hp1', hid⟩
          rw [hset, topTwoSucc_insert_gt (fun j hj => by
            have := Finset.mem_range.mp (Finset.mem_filter.mp hj).1; omega)]
          have ht_eq : t - 1 + 1 = t := by omega
          rw [ht_eq]
        · rw [Function.update_of_ne hz, ht3]
          have hset : eligTrigram ids (t + 1) z3 z2 z1 = eligTrigram ids t z3 z2 z1 := by
            ext j
            simp only [eligTrigram, Finset.mem_filter, Finset.mem_range]
            constructor
            · rintro ⟨hj, hj2, hp2', hp1', hid⟩
              have hne : j ≠ t - 1 := by
                intro heq
                apply hz
                subst heq
                have hsub2 : t - 1 - 2 = t - 3 := by omega
                have hsub1 : t - 1 - 1 = t - 2 := by omega
                rw [hsub2] at hp2'
                rw [hsub1] at hp1'
                exact Prod.ext hp2'.symm (Prod.ext hp1'.symm hid.symm)
              exact ⟨by omega, hj2, hp2', hp1', hid⟩
            · rintro ⟨hj, hj2, hp2', hp1', hid⟩
              exact ⟨by omega, hj2, hp2', hp1', hid⟩
          rw [hset]
      · simp only [h3, ↓reduceIte]
        rw [ht3]
        have hset : eligTrigram ids (t + 1) z3 z2 z1 = eligTrigram ids t z3 z2 z1 := by
          ext j
          simp only [eligTrigram, Finset.mem_filter, Finset.mem_range]
          omega
        rw [hset]

/-- Exact characterization of `suffixMatchLen ≥ m` for `m ∈ {1, 2, 3}`. -/
private theorem suffixMatchLen_ge_iff (ids : ℕ → ℕ) (t j : ℕ) :
    (1 ≤ suffixMatchLen ids t j ↔ ids j = ids t) ∧
    (2 ≤ suffixMatchLen ids t j ↔ 1 ≤ j ∧ 1 ≤ t ∧ ids (j - 1) = ids (t - 1) ∧ ids j = ids t) ∧
    (3 ≤ suffixMatchLen ids t j ↔
      2 ≤ j ∧ 2 ≤ t ∧ ids (j - 2) = ids (t - 2) ∧ ids (j - 1) = ids (t - 1) ∧ ids j = ids t) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold suffixMatchLen; split_ifs <;> simp_all
  · unfold suffixMatchLen; split_ifs <;> simp_all
  · unfold suffixMatchLen
    split_ifs with h1 h2 h3 <;> simp_all
    intro hj2 ht2 _
    exact h2 (by omega) (by omega)

/-- **Exact Incremental `O(1)` 3-Order Lexical Pointer Equivalence
(`suffixPtrDecode_eq_suffixBackoffSpec`, `§VII.4`):**
For EVERY token sequence `ids : ℕ → ℕ` and EVERY position `t : ℕ`, the `O(1)` streaming
3-order lookup `suffixPtrDecodeStep` reproduces the global `O(L)` declarative specification
`Chord.suffixBackoffSpec ids t` identically (with zero `O(L)` prefix scan)! -/
theorem suffixPtrDecode_eq_suffixBackoffSpec (ids : ℕ → ℕ) (t : ℕ) :
    (suffixPtrDecodeStep (suffixPtrPrefill ids t) (ids t)).2 = suffixBackoffSpec ids t := by
  rw [← suffixBackoffMerge_eq_spec ids t]
  unfold suffixPtrDecodeStep suffixPtrQuery suffixBackoffMerge suffixMergeCandidates
  have ⟨_, hp1, hp2, _, ht1, ht2, ht3⟩ := suffixPtrPrefill_invariant ids t
  -- Show each of c1, c2, c3 equals `orderTop2 ids t 1`, `orderTop2 ids t 2`, `orderTop2 ids t 3`
  have hc1 : pairToCands 1 ((suffixPtrPrefill ids t).tab1 (ids t)) = orderTop2 ids t 1 := by
    rw [ht1]
    have h1 := pairToCands_topTwoSucc_eq_listFilter 1 (fun j => 1 ≤ suffixMatchLen ids t j) (t - 1)
    have hset : eligUnigram ids t (ids t) =
        (Finset.range (t - 1)).filter (fun j => 1 ≤ suffixMatchLen ids t j) := by
      ext j
      simp only [eligUnigram, Finset.mem_filter, Finset.mem_range, (suffixMatchLen_ge_iff ids t j).1]
    rw [hset, h1]
    rfl
  have hc2 :
      (match (suffixPtrPrefill ids t).prev1 with
        | some z1 => pairToCands 2 ((suffixPtrPrefill ids t).tab2 (z1, ids t))
        | none => []) = orderTop2 ids t 2 := by
    rw [hp1]
    by_cases h1 : 1 ≤ t
    · simp only [h1, ↓reduceIte, ht2]
      have h2 := pairToCands_topTwoSucc_eq_listFilter 2 (fun j => 2 ≤ suffixMatchLen ids t j) (t - 1)
      have hset : eligBigram ids t (ids (t - 1)) (ids t) =
          (Finset.range (t - 1)).filter (fun j => 2 ≤ suffixMatchLen ids t j) := by
        ext j
        simp only [eligBigram, Finset.mem_filter, Finset.mem_range,
          (suffixMatchLen_ge_iff ids t j).2.1, h1, true_and]
      rw [hset, h2]
      rfl
    · have ht0 : t = 0 := by omega
      subst ht0
      simp [orderTop2]
  have hc3 :
      (match (suffixPtrPrefill ids t).prev2, (suffixPtrPrefill ids t).prev1 with
        | some z2, some z1 => pairToCands 3 ((suffixPtrPrefill ids t).tab3 (z2, z1, ids t))
        | _, _ => []) = orderTop2 ids t 3 := by
    rw [hp2, hp1]
    by_cases h2 : 2 ≤ t
    · have h1 : 1 ≤ t := by omega
      simp only [h1, h2, ↓reduceIte, ht3]
      have h3 := pairToCands_topTwoSucc_eq_listFilter 3 (fun j => 3 ≤ suffixMatchLen ids t j) (t - 1)
      have hset : eligTrigram ids t (ids (t - 2)) (ids (t - 1)) (ids t) =
          (Finset.range (t - 1)).filter (fun j => 3 ≤ suffixMatchLen ids t j) := by
        ext j
        simp only [eligTrigram, Finset.mem_filter, Finset.mem_range,
          (suffixMatchLen_ge_iff ids t j).2.2, h2, true_and]
      rw [hset, h3]
      rfl
    · by_cases h1 : 1 ≤ t
      · have ht1' : t = 1 := by omega
        subst ht1'
        simp [orderTop2]
      · have ht0 : t = 0 := by omega
        subst ht0
        simp [orderTop2]
  simp only [hc1, hc2, hc3]

/-- Exact unigram bridge to `Chord.WindowAndPointer.last2Spec`: the `tab1` lookup at step `t`
equals `last2Spec ids t` identically. -/
theorem suffixPtrDecode_tab1_eq_last2Spec (ids : ℕ → ℕ) (t : ℕ) :
    (suffixPtrPrefill ids t).tab1 (ids t) = last2Spec ids t := by
  have ⟨_, _, _, _, ht1, _, _⟩ := suffixPtrPrefill_invariant ids t
  rw [ht1]
  rfl

/-- **Multi-Step Prefill + `k * decode_step` Equivalence for `O(1)` Lexical Pointer (`§VII.4`):**
Prefilling `P` tokens and executing `n` incremental decode steps reproduces exact
`suffixBackoffSpec ids (P + s)` at every continuation step `P + s` (`s < n`). -/
theorem suffixPtr_prefill_then_decode_exact (ids : ℕ → ℕ) (P : ℕ) :
    ∀ n : ℕ,
      suffixPtrDecodeState ids (suffixPtrPrefill ids P) P n = suffixPtrPrefill ids (P + n) ∧
      (∀ s < n,
        (suffixPtrDecodeStep (suffixPtrDecodeState ids (suffixPtrPrefill ids P) P s)
          (ids (P + s))).2 = suffixBackoffSpec ids (P + s)) := by
  have hst : ∀ n : ℕ,
      suffixPtrDecodeState ids (suffixPtrPrefill ids P) P n = suffixPtrPrefill ids (P + n) := by
    intro n
    induction n with
    | zero => simp [suffixPtrDecodeState]
    | succ n ih =>
      simp only [suffixPtrDecodeState, ih]
      have heq : P + (n + 1) = (P + n) + 1 := by omega
      rw [heq, suffixPtrPrefill]
  intro n
  refine ⟨hst n, fun s _ => ?_⟩
  rw [hst s]
  exact suffixPtrDecode_eq_suffixBackoffSpec ids (P + s)

/-! ### Fixed-Capacity `O(1)` Bounded Pointer Table (`BoundedPtrTable`, B1) -/

/-- Single slot of a concrete fixed-capacity direct-mapped pointer table storing an explicit key
tag (for collision detection) and top-2 successor positions. -/
structure BoundedPtrSlot (Key : Type*) where
  /-- Key tag currently stored in this slot (`none` when unoccupied). -/
  key : Option Key
  /-- Most recent eligible successor position. -/
  slot1 : Option ℕ
  /-- Second most recent eligible successor position. -/
  slot2 : Option ℕ

/-- Concrete fixed-capacity `C`-slot direct-mapped pointer table indexed by `Fin C`
(strictly `C * slotBytes` bytes independent of context length `L`, modeling `bounded_o1` mode). -/
structure BoundedPtrTable (C : ℕ) (Key : Type*) where
  /-- Fixed array of `C` tagged top-2 successor slots. -/
  slots : Fin C → BoundedPtrSlot Key

/-- Derived byte storage of a `C`-slot `BoundedPtrTable` with `slotBytes` bytes per slot
(`= Fintype.card (Fin C) * slotBytes`, proved in `boundedPtrTableBytes_eq_card`, strictly
independent of context length `L`). -/
def boundedPtrTableBytes (C slotBytes : ℕ) : ℕ :=
  C * slotBytes

/-- Exact carrier-cardinality derivation: `boundedPtrTableBytes C slotBytes = Fintype.card (Fin C) * slotBytes`. -/
theorem boundedPtrTableBytes_eq_card (C slotBytes : ℕ) :
    boundedPtrTableBytes C slotBytes = Fintype.card (Fin C) * slotBytes := by
  unfold boundedPtrTableBytes
  rw [Fintype.card_fin]

/-- Empty `C`-slot bounded pointer table. -/
def boundedPtrInit (C : ℕ) (Key : Type*) : BoundedPtrTable C Key :=
  ⟨fun _ => ⟨none, none, none⟩⟩

/-- Collision-safe tagged lookup in a fixed `C`-slot bounded pointer table: returns
`(slot1, slot2)` iff `slots (bucket k)` matches tag `some k`, else `(none, none)`. -/
def boundedPtrLookup {C : ℕ} {Key : Type*} [DecidableEq Key]
    (bucket : Key → Fin C) (tb : BoundedPtrTable C Key) (k : Key) :
    Option ℕ × Option ℕ :=
  let e := tb.slots (bucket k)
  if e.key = some k then (e.slot1, e.slot2) else (none, none)

/-- Direct-mapped insertion with explicit overwrite-on-collision eviction policy: if
`slots (bucket k)` already holds `k`, shifts `slot1 → slot2` and records `some pos`; on bucket
collision with another key (or empty slot), overwrites the bucket with `⟨some k, some pos, none⟩`. -/
def boundedPtrInsert {C : ℕ} {Key : Type*} [DecidableEq Key]
    (bucket : Key → Fin C) (tb : BoundedPtrTable C Key) (k : Key) (pos : ℕ) :
    BoundedPtrTable C Key :=
  let idx := bucket k
  let e := tb.slots idx
  let e' : BoundedPtrSlot Key :=
    if e.key = some k then ⟨some k, some pos, e.slot1⟩
    else ⟨some k, some pos, none⟩
  ⟨Function.update tb.slots idx e'⟩

/-- Replay `n` optional `(key, pos)` insertion events into a fixed `C`-slot `BoundedPtrTable`. -/
def boundedPtrReplay {C : ℕ} {Key : Type*} [DecidableEq Key]
    (bucket : Key → Fin C) (ev : ℕ → Option (Key × ℕ)) : ℕ → BoundedPtrTable C Key
  | 0 => boundedPtrInit C Key
  | n + 1 =>
    match ev n with
    | none => boundedPtrReplay bucket ev n
    | some (k, pos) => boundedPtrInsert bucket (boundedPtrReplay bucket ev n) k pos

/-- Reference unbounded `Function.update` replay of the same `n` optional `(key, pos)` events. -/
def unboundedPtrReplay {Key : Type*} [DecidableEq Key]
    (ev : ℕ → Option (Key × ℕ)) : ℕ → (Key → Option ℕ × Option ℕ)
  | 0 => fun _ => (none, none)
  | n + 1 =>
    match ev n with
    | none => unboundedPtrReplay ev n
    | some (k, pos) =>
      let prev := unboundedPtrReplay ev n
      Function.update prev k (some pos, (prev k).1)

/-- **Conditional Exactness of Fixed-Capacity `BoundedPtrTable` (`§VII.4`, B1):**
Whenever no two distinct keys inserted during steps `0 .. n - 1` collide under `bucket : Key → Fin C`:
1. Every occupied bucket tag equals a previously inserted key hashing to that bucket.
2. On EVERY key `k : Key`, `boundedPtrLookup` on the concrete `C`-slot table (`C * slotBytes`
   bytes) equals the exact unbounded table `unboundedPtrReplay ev n k` identically! -/
theorem boundedPtrReplay_exact_of_no_collision {C : ℕ} {Key : Type*} [DecidableEq Key]
    (bucket : Key → Fin C) (ev : ℕ → Option (Key × ℕ)) (n : ℕ)
    (hno_coll : ∀ i < n, ∀ j < n, ∀ k₁ p₁ k₂ p₂,
      ev i = some (k₁, p₁) → ev j = some (k₂, p₂) → bucket k₁ = bucket k₂ → k₁ = k₂) :
    (∀ (idx : Fin C) (k : Key),
      (boundedPtrReplay bucket ev n).slots idx = ⟨some k,
        ((boundedPtrReplay bucket ev n).slots idx).slot1,
        ((boundedPtrReplay bucket ev n).slots idx).slot2⟩ →
      ∃ i < n, ∃ p, ev i = some (k, p) ∧ bucket k = idx) ∧
    (∀ k : Key,
      boundedPtrLookup bucket (boundedPtrReplay bucket ev n) k = unboundedPtrReplay ev n k) := by
  induction n with
  | zero =>
    refine ⟨?_, ?_⟩
    · intro idx k hslot
      simp [boundedPtrReplay, boundedPtrInit] at hslot
    · intro k
      simp [boundedPtrReplay, boundedPtrInit, boundedPtrLookup, unboundedPtrReplay]
  | succ n ih =>
    have hno_prev : ∀ i < n, ∀ j < n, ∀ k₁ p₁ k₂ p₂,
        ev i = some (k₁, p₁) → ev j = some (k₂, p₂) → bucket k₁ = bucket k₂ → k₁ = k₂ :=
      fun i hi j hj => hno_coll i (Nat.lt_succ_of_lt hi) j (Nat.lt_succ_of_lt hj)
    rcases ih hno_prev with ⟨htag, hlook⟩
    have hunseen : ∀ m k,
        (∀ i < m, ∀ p, ev i ≠ some (k, p)) → unboundedPtrReplay ev m k = (none, none) := by
      intro m
      induction m with
      | zero => intro _ _; rfl
      | succ m ihm =>
        intro k hne
        dsimp only [unboundedPtrReplay]
        cases hm : ev m with
        | none => exact ihm k (fun i hi => hne i (Nat.lt_succ_of_lt hi))
        | some kp =>
          rcases kp with ⟨km, pm⟩
          dsimp only
          have hkne : k ≠ km := fun heq => hne m (Nat.lt_succ_self m) pm (heq ▸ hm)
          rw [Function.update_of_ne hkne]
          exact ihm k (fun i hi => hne i (Nat.lt_succ_of_lt hi))
    simp only [boundedPtrReplay, unboundedPtrReplay]
    cases hevn : ev n with
    | none =>
      refine ⟨fun idx k hs => ?_, hlook⟩
      obtain ⟨i, hi, p, hei, hbi⟩ := htag idx k hs
      exact ⟨i, Nat.lt_succ_of_lt hi, p, hei, hbi⟩
    | some kp =>
      rcases kp with ⟨kn, pn⟩
      dsimp only
      refine ⟨?_, ?_⟩
      · intro idx k hs
        by_cases hidx : idx = bucket kn
        · subst hidx
          simp only [boundedPtrInsert, Function.update_self] at hs
          split_ifs at hs with hmatch
          · have hkeq : kn = k := by
              have := congrArg BoundedPtrSlot.key hs
              simpa using this
            subst hkeq
            exact ⟨n, Nat.lt_succ_self n, pn, hevn, rfl⟩
          · have hkeq : kn = k := by
              have := congrArg BoundedPtrSlot.key hs
              simpa using this
            subst hkeq
            exact ⟨n, Nat.lt_succ_self n, pn, hevn, rfl⟩
        · simp only [boundedPtrInsert, Function.update_of_ne hidx] at hs
          obtain ⟨i, hi, p, hei, hbi⟩ := htag idx k hs
          exact ⟨i, Nat.lt_succ_of_lt hi, p, hei, hbi⟩
      · intro k
        by_cases hk : k = kn
        · subst hk
          have hprev := hlook k
          unfold boundedPtrLookup at hprev ⊢
          unfold boundedPtrInsert
          dsimp only
          rw [Function.update_self, Function.update_self]
          by_cases hmatch : ((boundedPtrReplay bucket ev n).slots (bucket k)).key = some k
          · simp only [hmatch, ↓reduceIte] at hprev ⊢
            rw [← hprev]
          · simp only [hmatch, ↓reduceIte] at hprev ⊢
            rw [← hprev]
        · rw [Function.update_of_ne hk]
          by_cases hbk : bucket k = bucket kn
          · have hun : unboundedPtrReplay ev n k = (none, none) := by
              refine hunseen n k (fun i hi p hei => ?_)
              exact hk (hno_coll i (Nat.lt_succ_of_lt hi) n (Nat.lt_succ_self n) k p kn pn hei hevn hbk)
            rw [hun]
            unfold boundedPtrLookup
            simp only [boundedPtrInsert, hbk, Function.update_self]
            have hne_opt : some kn ≠ some k := fun h => hk (Option.some.inj h).symm
            by_cases hmatch : ((boundedPtrReplay bucket ev n).slots (bucket kn)).key = some kn
            · simp only [hmatch, ↓reduceIte, hne_opt]
            · simp only [hmatch, ↓reduceIte, hne_opt]
          · unfold boundedPtrLookup
            simp only [boundedPtrInsert, Function.update_of_ne hbk]
            exact hlook k

/-- **Unconditional Word-RAM Exactness of Fixed-Capacity Direct Unigram Pointer Table (`§VII.4`, B1):**
For ANY positive table capacity `C > 0` covering the token vocabulary (`∀ i, ids i < C`), direct
indexing `tok ↦ tok % C` has ZERO collisions for ALL `t : ℕ`, and word-RAM `boundedPtrReplay`
(storing mathematical `Option ℕ` positions) reproduces `Chord.last2Spec ids t` identically for
every `t : ℕ`. For a true fixed-byte-width (`C * slotBytes`) representation without an unbounded
word-RAM assumption, see `EncodedPtrTable` and `encodedUnigramTable_exact_last2Spec` below, which
explicitly requires context horizon `t ≤ P` (e.g. `P = 2^32` at `16 B/slot`, `4,096 B` total). -/
theorem boundedUnigramTable_exact_last2Spec {C : ℕ} (hC : 0 < C)
    (ids : ℕ → ℕ) (hvocab : ∀ i, ids i < C) (t : ℕ) :
    let bucket : ℕ → Fin C := fun tok => ⟨tok % C, Nat.mod_lt tok hC⟩
    let ev : ℕ → Option (ℕ × ℕ) := fun i => if i = 0 then none else some (ids (i - 1), i)
    boundedPtrLookup bucket (boundedPtrReplay bucket ev t) (ids t) = last2Spec ids t := by
  intro bucket ev
  have hno_coll : ∀ i < t, ∀ j < t, ∀ k₁ p₁ k₂ p₂,
      ev i = some (k₁, p₁) → ev j = some (k₂, p₂) → bucket k₁ = bucket k₂ → k₁ = k₂ := by
    intro i _ j _ k₁ p₁ k₂ p₂ hi hj hbk
    dsimp only [ev] at hi hj
    by_cases hi0 : i = 0
    · simp [hi0] at hi
    by_cases hj0 : j = 0
    · simp [hj0] at hj
    simp only [hi0, hj0, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hi hj
    rcases hi with ⟨rfl, _⟩
    rcases hj with ⟨rfl, _⟩
    have hmod : ids (i - 1) % C = ids (j - 1) % C := congrArg Fin.val hbk
    rw [Nat.mod_eq_of_lt (hvocab (i - 1)), Nat.mod_eq_of_lt (hvocab (j - 1))] at hmod
    exact hmod
  rw [(boundedPtrReplay_exact_of_no_collision bucket ev t hno_coll).2 (ids t)]
  have hstate : ∀ n tok, unboundedPtrReplay ev n tok = last2State ids n tok := by
    intro n
    induction n with
    | zero => intro tok; rfl
    | succ n ih =>
      intro tok
      cases n with
      | zero => simp [unboundedPtrReplay, ev, last2State]
      | succ n' =>
        have hfun : unboundedPtrReplay ev (n' + 1) = last2State ids (n' + 1) := funext ih
        change (match ev (n' + 1) with
          | none => unboundedPtrReplay ev (n' + 1)
          | some (k, pos) =>
            let prev := unboundedPtrReplay ev (n' + 1)
            Function.update prev k (some pos, (prev k).1)) tok =
          last2State ids (n' + 2) tok
        rw [hfun]
        simp [ev, last2State]
  rw [hstate t (ids t)]
  exact last2State_eq_last2SpecFor ids t (ids t)

/-! ### Finite-Horizon Fixed-Byte Encoded Pointer Table (`EncodedPtrTable`, B1) -/

/-- Canonical lossless encoding of `Option (Fin N)` into `Fin (N + 1)` (`none ↦ 0`, `some x ↦ x + 1`). -/
def encodeOptFin {N : ℕ} : Option (Fin N) → Fin (N + 1)
  | none => ⟨0, Nat.succ_pos N⟩
  | some x => ⟨x.val + 1, Nat.succ_lt_succ x.isLt⟩

/-- Inverse decoder from `Fin (N + 1)` back to `Option (Fin N)`. -/
def decodeOptFin {N : ℕ} (c : Fin (N + 1)) : Option (Fin N) :=
  if h : c.val = 0 then none else some ⟨c.val - 1, by omega⟩

/-- Exact round-trip inverse property: `decodeOptFin (encodeOptFin o) = o`. -/
theorem decodeOptFin_encodeOptFin {N : ℕ} (o : Option (Fin N)) :
    decodeOptFin (encodeOptFin o) = o := by
  cases o with
  | none => simp [encodeOptFin, decodeOptFin]
  | some x =>
    simp only [encodeOptFin, decodeOptFin, Nat.succ_ne_zero, ↓reduceDIte, Nat.add_sub_cancel]

/-- Single fixed-width slot of a concrete bounded pointer table over a **finite position horizon
`P`** (`slot1, slot2 : Option (Fin P)`), admitting an explicit lossless byte-array encoding into
`slotBytes` bytes whenever `(K_card + 1) * (P + 1)^2 ≤ 2 ^ (8 * slotBytes)` (`§VII.4`, B1). -/
structure EncodedPtrSlot (Key : Type*) (P : ℕ) where
  /-- Key tag currently stored in this slot (`none` when unoccupied). -/
  key : Option Key
  /-- Most recent eligible successor position strictly below finite horizon `P`. -/
  slot1 : Option (Fin P)
  /-- Second most recent eligible successor position strictly below finite horizon `P`. -/
  slot2 : Option (Fin P)

/-- Concrete fixed-capacity, finite-horizon `C`-slot direct-mapped pointer table (`§VII.4`, B1). -/
structure EncodedPtrTable (C : ℕ) (Key : Type*) (P : ℕ) where
  /-- Fixed array of `C` finite-domain tagged top-2 successor slots. -/
  slots : Fin C → EncodedPtrSlot Key P

/-- Exact mixed-radix slot encoder mapping `EncodedPtrSlot (Fin K_card) P` into
`Fin ((K_card + 1) * (P + 1) * (P + 1))`. -/
def encodePtrSlot {K_card P : ℕ} (s : EncodedPtrSlot (Fin K_card) P) :
    Fin ((K_card + 1) * (P + 1) * (P + 1)) :=
  let a := (encodeOptFin s.key).val
  let b := (encodeOptFin s.slot1).val
  let c := (encodeOptFin s.slot2).val
  have ha : a < K_card + 1 := (encodeOptFin s.key).isLt
  have hb : b < P + 1 := (encodeOptFin s.slot1).isLt
  have hc : c < P + 1 := (encodeOptFin s.slot2).isLt
  have hab : a * (P + 1) + b < (K_card + 1) * (P + 1) := by
    have h1 : a ≤ K_card := Nat.lt_succ_iff.mp ha
    have h2 : a * (P + 1) ≤ K_card * (P + 1) := Nat.mul_le_mul_right (P + 1) h1
    have h3 : (K_card + 1) * (P + 1) = K_card * (P + 1) + (P + 1) := by ring
    omega
  have habc : (a * (P + 1) + b) * (P + 1) + c < (K_card + 1) * (P + 1) * (P + 1) := by
    have h1 : a * (P + 1) + b + 1 ≤ (K_card + 1) * (P + 1) := hab
    have h2 : (a * (P + 1) + b + 1) * (P + 1) ≤ (K_card + 1) * (P + 1) * (P + 1) :=
      Nat.mul_le_mul_right (P + 1) h1
    have h3 : (a * (P + 1) + b + 1) * (P + 1) = (a * (P + 1) + b) * (P + 1) + (P + 1) := by ring
    omega
  ⟨(a * (P + 1) + b) * (P + 1) + c, habc⟩

/-- Exact inverse decoder from `Fin ((K_card + 1) * (P + 1) * (P + 1))` back to
`EncodedPtrSlot (Fin K_card) P`. -/
def decodePtrSlot {K_card P : ℕ} (code : Fin ((K_card + 1) * (P + 1) * (P + 1))) :
    EncodedPtrSlot (Fin K_card) P :=
  let hP : 0 < P + 1 := Nat.succ_pos P
  let c := code.val % (P + 1)
  let q := code.val / (P + 1)
  let b := q % (P + 1)
  let a := q / (P + 1)
  have hq : q < (K_card + 1) * (P + 1) := Nat.div_lt_of_lt_mul (by
    simpa [Nat.mul_comm] using code.isLt)
  have ha : a < K_card + 1 := Nat.div_lt_of_lt_mul (by
    simpa [Nat.mul_comm] using hq)
  ⟨decodeOptFin ⟨a, ha⟩,
   decodeOptFin ⟨b, Nat.mod_lt q hP⟩,
   decodeOptFin ⟨c, Nat.mod_lt code.val hP⟩⟩

/-- **Exact Lossless Slot Codec Inversion (`decodePtrSlot_encodePtrSlot`, `§VII.4`, B1):**
Every `EncodedPtrSlot (Fin K_card) P` is recovered losslessly from its mixed-radix integer code. -/
theorem decodePtrSlot_encodePtrSlot {K_card P : ℕ} (s : EncodedPtrSlot (Fin K_card) P) :
    decodePtrSlot (encodePtrSlot s) = s := by
  cases s with
  | mk key s1 s2 =>
    have hP : 0 < P + 1 := Nat.succ_pos P
    have hb : (encodeOptFin s1).val < P + 1 := (encodeOptFin s1).isLt
    have hc : (encodeOptFin s2).val < P + 1 := (encodeOptFin s2).isLt
    have hmod1 :
        (((encodeOptFin key).val * (P + 1) + (encodeOptFin s1).val) * (P + 1) +
          (encodeOptFin s2).val) % (P + 1) = (encodeOptFin s2).val := by
      rw [Nat.mul_add_mod_of_lt hc]
    have hdiv1 :
        (((encodeOptFin key).val * (P + 1) + (encodeOptFin s1).val) * (P + 1) +
          (encodeOptFin s2).val) / (P + 1) =
          (encodeOptFin key).val * (P + 1) + (encodeOptFin s1).val := by
      rw [Nat.mul_comm _ (P + 1), Nat.mul_add_div hP, Nat.div_eq_of_lt hc, add_zero]
    have hmod2 :
        ((encodeOptFin key).val * (P + 1) + (encodeOptFin s1).val) % (P + 1) =
          (encodeOptFin s1).val := by
      rw [Nat.mul_add_mod_of_lt hb]
    have hdiv2 :
        ((encodeOptFin key).val * (P + 1) + (encodeOptFin s1).val) / (P + 1) =
          (encodeOptFin key).val := by
      rw [Nat.mul_comm _ (P + 1), Nat.mul_add_div hP, Nat.div_eq_of_lt hb, add_zero]
    unfold decodePtrSlot encodePtrSlot
    dsimp only
    congr 1
    · conv_rhs => rw [← decodeOptFin_encodeOptFin key]
      congr 1
      apply Fin.ext
      dsimp only
      rw [hdiv1, hdiv2]
    · conv_rhs => rw [← decodeOptFin_encodeOptFin s1]
      congr 1
      apply Fin.ext
      dsimp only
      rw [hdiv1, hmod2]
    · conv_rhs => rw [← decodeOptFin_encodeOptFin s2]
      congr 1
      apply Fin.ext
      dsimp only
      rw [hmod1]

/-- Lossless fixed-byte-width slot encoder into `Fin (2 ^ (8 * slotBytes))` whenever
`(K_card + 1) * (P + 1) * (P + 1) ≤ 2 ^ (8 * slotBytes)`. -/
def encodePtrSlotToBytes {K_card P slotBytes : ℕ}
    (hfit : (K_card + 1) * (P + 1) * (P + 1) ≤ 2 ^ (8 * slotBytes))
    (s : EncodedPtrSlot (Fin K_card) P) : Fin (2 ^ (8 * slotBytes)) :=
  ⟨(encodePtrSlot s).val, lt_of_lt_of_le (encodePtrSlot s).isLt hfit⟩

/-- Lossless fixed-byte-width whole-table encoder mapping every `EncodedPtrTable C (Fin K_card) P`
into `C` fixed words of `slotBytes` bytes (`exact C * slotBytes` bytes total). -/
def encodePtrTableToBytes {C K_card P slotBytes : ℕ}
    (hfit : (K_card + 1) * (P + 1) * (P + 1) ≤ 2 ^ (8 * slotBytes))
    (tb : EncodedPtrTable C (Fin K_card) P) : Fin C → Fin (2 ^ (8 * slotBytes)) :=
  fun idx => encodePtrSlotToBytes hfit (tb.slots idx)

/-- **Lossless Fixed-Byte Table Injection & Total Bit-Space Cardinality
(`encodePtrTableToBytes_injective`, `§VII.4`, B1):**
Whenever `(K_card + 1) * (P + 1)^2 ≤ 2 ^ (8 * slotBytes)`:
1. `encodePtrTableToBytes hfit` is **strictly injective** (every table state is uniquely recovered
   from its `C * slotBytes`-byte encoding).
2. The target byte-array state space has exact cardinality `2 ^ (8 * boundedPtrTableBytes C slotBytes)`
   (true finite fixed-byte storage, strictly `O(1)` in context length for all `t ≤ P`). -/
theorem encodePtrTableToBytes_injective {C K_card P slotBytes : ℕ}
    (hfit : (K_card + 1) * (P + 1) * (P + 1) ≤ 2 ^ (8 * slotBytes)) :
    Function.Injective (encodePtrTableToBytes (C := C) hfit) ∧
    Fintype.card (Fin C → Fin (2 ^ (8 * slotBytes))) =
      2 ^ (8 * boundedPtrTableBytes C slotBytes) := by
  constructor
  · intro tb₁ tb₂ heq
    cases tb₁ with | mk slots₁ =>
    cases tb₂ with | mk slots₂ =>
    congr 1
    funext idx
    have hidx := congrFun heq idx
    have hval : (encodePtrSlot (slots₁ idx)).val = (encodePtrSlot (slots₂ idx)).val := by
      simpa [encodePtrTableToBytes, encodePtrSlotToBytes] using congrArg Fin.val hidx
    have hcode : encodePtrSlot (slots₁ idx) = encodePtrSlot (slots₂ idx) := Fin.ext hval
    have hdec := congrArg decodePtrSlot hcode
    rwa [decodePtrSlot_encodeOptFin_aux, decodePtrSlot_encodeOptFin_aux] at hdec
  · simp only [Fintype.card_fun, Fintype.card_fin, boundedPtrTableBytes, ← pow_mul]
    congr 1
    ring
where
  decodePtrSlot_encodeOptFin_aux {K_card P : ℕ} (s : EncodedPtrSlot (Fin K_card) P) :
      decodePtrSlot (encodePtrSlot s) = s := decodePtrSlot_encodePtrSlot s

/-- **Concrete Slot-Width Fit Witnesses (`encodedPtrSlot_width_witnesses`, `§VII.4`, B1):**
Kernel-verifies lossless fixed-byte fits for three standard pointer table configurations:
1. Byte-vocab unigram (`K = 256`, 32-bit positions `P = 2^32`, `slotBytes = 16`, `4,096 B` total).
2. 60-bit tagged keys + signed-int32 position horizon (`K = 2^60`, `P = 2^31`, `slotBytes = 16`).
3. Reference 24-byte hash entry (`key_oc: int64, key_doc: int64, slot0: int32, slot1: int32`:
   `K = 2^127`, `P = 2^31`, `slotBytes = 24`). -/
theorem encodedPtrSlot_width_witnesses :
    (256 + 1) * (2 ^ 32 + 1) * (2 ^ 32 + 1) ≤ 2 ^ (8 * 16) ∧
    boundedPtrTableBytes 256 16 = 4096 ∧
    (2 ^ 60 + 1) * (2 ^ 31 + 1) * (2 ^ 31 + 1) ≤ 2 ^ (8 * 16) ∧
    (2 ^ 127 + 1) * (2 ^ 31 + 1) * (2 ^ 31 + 1) ≤ 2 ^ (8 * 24) := by
  norm_num [boundedPtrTableBytes]

/-- Empty `C`-slot finite-horizon `EncodedPtrTable`. -/
def encodedPtrInit (C : ℕ) (Key : Type*) (P : ℕ) : EncodedPtrTable C Key P :=
  ⟨fun _ => ⟨none, none, none⟩⟩

/-- Collision-safe tagged lookup in an `EncodedPtrTable C Key P`. -/
def encodedPtrLookup {C P : ℕ} {Key : Type*} [DecidableEq Key]
    (bucket : Key → Fin C) (tb : EncodedPtrTable C Key P) (k : Key) :
    Option (Fin P) × Option (Fin P) :=
  let e := tb.slots (bucket k)
  if e.key = some k then (e.slot1, e.slot2) else (none, none)

/-- Direct-mapped finite-horizon insertion with tag check and collision overwrite. -/
def encodedPtrInsert {C P : ℕ} {Key : Type*} [DecidableEq Key]
    (bucket : Key → Fin C) (tb : EncodedPtrTable C Key P) (k : Key) (pos : Fin P) :
    EncodedPtrTable C Key P :=
  let idx := bucket k
  let e := tb.slots idx
  let e' : EncodedPtrSlot Key P :=
    if e.key = some k then ⟨some k, some pos, e.slot1⟩
    else ⟨some k, some pos, none⟩
  ⟨Function.update tb.slots idx e'⟩

/-- Replay `n` optional `(key, pos)` insertion events into an `EncodedPtrTable C Key P`
(ignoring any out-of-range event `pos ≥ P`). -/
def encodedPtrReplay {C P : ℕ} {Key : Type*} [DecidableEq Key]
    (bucket : Key → Fin C) (ev : ℕ → Option (Key × ℕ)) : ℕ → EncodedPtrTable C Key P
  | 0 => encodedPtrInit C Key P
  | n + 1 =>
    match ev n with
    | none => encodedPtrReplay bucket ev n
    | some (k, pos) =>
      if h : pos < P then
        encodedPtrInsert bucket (encodedPtrReplay bucket ev n) k ⟨pos, h⟩
      else
        encodedPtrReplay bucket ev n

/-- Lift a finite-horizon `EncodedPtrTable C Key P` to the word-RAM `BoundedPtrTable C Key`. -/
def encodedPtrToBounded {C P : ℕ} {Key : Type*}
    (tb : EncodedPtrTable C Key P) : BoundedPtrTable C Key :=
  ⟨fun idx =>
    ⟨(tb.slots idx).key,
     (tb.slots idx).slot1.map Fin.val,
     (tb.slots idx).slot2.map Fin.val⟩⟩

/-- **Exact Refinement from Fixed-Byte `EncodedPtrTable` to `BoundedPtrTable`
(`encodedPtrReplay_refines_boundedPtrReplay`, `§VII.4`, B1):**
Whenever every inserted position during steps `0 .. n - 1` stays strictly below the finite
horizon `P`, replaying on the fixed-byte `EncodedPtrTable` refines `boundedPtrReplay` identically,
and its lifted lookup equals `boundedPtrLookup` on every key `k`. -/
theorem encodedPtrReplay_refines_boundedPtrReplay {C P : ℕ} {Key : Type*} [DecidableEq Key]
    (bucket : Key → Fin C) (ev : ℕ → Option (Key × ℕ)) (n : ℕ)
    (hbound : ∀ i < n, ∀ k pos, ev i = some (k, pos) → pos < P) :
    encodedPtrToBounded (encodedPtrReplay (P := P) bucket ev n) =
      boundedPtrReplay bucket ev n ∧
    (∀ k : Key,
      let res := encodedPtrLookup bucket (encodedPtrReplay (P := P) bucket ev n) k
      (res.1.map Fin.val, res.2.map Fin.val) =
        boundedPtrLookup bucket (boundedPtrReplay bucket ev n) k) := by
  have hst : encodedPtrToBounded (encodedPtrReplay (P := P) bucket ev n) =
      boundedPtrReplay bucket ev n := by
    induction n with
    | zero =>
      unfold encodedPtrReplay encodedPtrInit encodedPtrToBounded boundedPtrReplay boundedPtrInit
      rfl
    | succ n ih =>
      have hprev : encodedPtrToBounded (encodedPtrReplay (P := P) bucket ev n) =
          boundedPtrReplay bucket ev n :=
        ih (fun i hi => hbound i (Nat.lt_succ_of_lt hi))
      simp only [encodedPtrReplay, boundedPtrReplay]
      cases hevn : ev n with
      | none => exact hprev
      | some kp =>
        rcases kp with ⟨kn, pn⟩
        have hlt : pn < P := hbound n (Nat.lt_succ_self n) kn pn hevn
        simp only [hlt, ↓reduceDIte]
        rw [← hprev]
        unfold encodedPtrToBounded encodedPtrInsert boundedPtrInsert
        dsimp only
        congr 1
        funext idx
        by_cases hidx : idx = bucket kn
        · subst hidx
          simp only [Function.update_self]
          by_cases hkey : ((encodedPtrReplay (P := P) bucket ev n).slots (bucket kn)).key = some kn
          · simp only [hkey, ↓reduceIte, Option.map_some]
          · simp only [hkey, ↓reduceIte, Option.map_some, Option.map_none]
        · simp only [Function.update_of_ne hidx]
  refine ⟨hst, fun k => ?_⟩
  rw [← hst]
  unfold encodedPtrLookup boundedPtrLookup encodedPtrToBounded
  dsimp only
  split_ifs <;> rfl

/-- **Finite-Byte Exact Unigram Pointer Theorem (`encodedUnigramTable_exact_last2Spec`, `§VII.4`, B1):**
Under the explicit finite position-horizon bound `t ≤ P` (preventing position-width overflow) and
fixed-byte slot fit `(C + 1) * (P + 1)^2 ≤ 2 ^ (8 * slotBytes)` (e.g. `C = 256, P = 2^32,
slotBytes = 16`, exact `4,096 B` total):
1. The fixed-byte `EncodedPtrTable C (Fin C) P` embeds **losslessly** into
   `Fin C → Fin (2 ^ (8 * slotBytes))` (`2 ^ (8 * C * slotBytes)` states).
2. For EVERY sequence `ids` over vocabulary `< C` and EVERY query position `t ≤ P`, the lifted
   lookup of `encodedPtrReplay` equals `Chord.last2Spec ids t` identically! -/
theorem encodedUnigramTable_exact_last2Spec {C P slotBytes : ℕ}
    (hfit : (C + 1) * (P + 1) * (P + 1) ≤ 2 ^ (8 * slotBytes))
    (ids : ℕ → ℕ) (hvocab : ∀ i, ids i < C) {t : ℕ} (ht : t ≤ P) :
    let idsFin : ℕ → Fin C := fun i => ⟨ids i, hvocab i⟩
    let evFin : ℕ → Option (Fin C × ℕ) := fun i => if i = 0 then none else some (idsFin (i - 1), i)
    Function.Injective (encodePtrTableToBytes (C := C) hfit) ∧
    (let res := encodedPtrLookup id (encodedPtrReplay (P := P) id evFin t) (idsFin t)
     (res.1.map Fin.val, res.2.map Fin.val) = last2Spec ids t) := by
  intro idsFin evFin
  refine ⟨(encodePtrTableToBytes_injective hfit).1, ?_⟩
  have hbound : ∀ i < t, ∀ k pos, evFin i = some (k, pos) → pos < P := by
    intro i hi k pos hev
    dsimp only [evFin] at hev
    by_cases hi0 : i = 0
    · simp [hi0] at hev
    · simp only [hi0, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hev
      omega
  dsimp only
  rw [(encodedPtrReplay_refines_boundedPtrReplay id evFin t hbound).2 (idsFin t)]
  have hno_coll : ∀ i < t, ∀ j < t, ∀ k₁ p₁ k₂ p₂,
      evFin i = some (k₁, p₁) → evFin j = some (k₂, p₂) → id k₁ = id k₂ → k₁ = k₂ :=
    fun _ _ _ _ _ _ _ _ _ _ h => h
  rw [(boundedPtrReplay_exact_of_no_collision id evFin t hno_coll).2 (idsFin t)]
  have hstate : ∀ n (tok : Fin C), unboundedPtrReplay evFin n tok = last2State ids n tok.val := by
    intro n
    induction n with
    | zero => intro _; rfl
    | succ n ih =>
      intro tok
      cases n with
      | zero => simp [unboundedPtrReplay, evFin, last2State]
      | succ n' =>
        change (match evFin (n' + 1) with
          | none => unboundedPtrReplay evFin (n' + 1)
          | some (k, pos) =>
            let prev := unboundedPtrReplay evFin (n' + 1)
            Function.update prev k (some pos, (prev k).1)) tok =
          last2State ids (n' + 2) tok.val
        simp only [evFin, Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel]
        by_cases htok : tok = idsFin n'
        · subst htok
          rw [Function.update_self, ih (idsFin n')]
          simp [last2State, idsFin]
        · have hval_ne : tok.val ≠ ids n' := fun h => htok (Fin.ext h)
          rw [Function.update_of_ne htok, ih tok]
          simp [last2State, Function.update_of_ne hval_ne]
  rw [hstate t (idsFin t)]
  exact last2State_eq_last2SpecFor ids t (ids t)

/-! ### Document-Aware Multimodal Typed Lexical Pointer (`TypedSuffixPtrDecodeState`, B2) -/

/-- Streaming document-aware multimodal 3-order suffix-backoff state matching
`Chord.typedSuffixSpec` across arbitrary packed documents and interleaved media tokens. -/
structure TypedSuffixPtrDecodeState where
  /-- Document-scoped unigram top-2 successor table keyed by `(doc, tok)`. -/
  tab1 : ℕ × ℕ → Option ℕ × Option ℕ
  /-- Document-scoped bigram top-2 successor table keyed by `(doc, prev1Tok, tok)`. -/
  tab2 : ℕ × ℕ × ℕ → Option ℕ × Option ℕ
  /-- Document-scoped trigram top-2 successor table keyed by `(doc, prev2Tok, prev1Tok, tok)`. -/
  tab3 : ℕ × ℕ × ℕ × ℕ → Option ℕ × Option ℕ
  /-- Immediately preceding `LexToken` (`seq (step - 1)`). -/
  prev1 : Option LexToken
  /-- Second preceding `LexToken` (`seq (step - 2)`). -/
  prev2 : Option LexToken
  /-- Third preceding `LexToken` (`seq (step - 3)`). -/
  prev3 : Option LexToken
  /-- Current streaming token index `t`. -/
  step : ℕ

/-- Initial empty document-aware multimodal suffix-backoff state at step `0`. -/
def typedSuffixPtrInit : TypedSuffixPtrDecodeState :=
  ⟨fun _ => (none, none), fun _ => (none, none), fun _ => (none, none), none, none, none, 0⟩

/-- Lift a top-2 successor slot pair into an optional `SuffixCandidate` pair of order `m`. -/
def pairToTop2Opt (m : ℕ) (p : Option ℕ × Option ℕ) :
    Option SuffixCandidate × Option SuffixCandidate :=
  (p.1.map (fun s => ⟨s, m⟩), p.2.map (fun s => ⟨s, m⟩))

/-- Document-aware multimodal query at step `t` for token `cur : LexToken`:
returns `(none, none)` when `cur.isLex = false`, otherwise performs at most 3 document-scoped
table lookups (`tab3`, `tab2`, `tab1`) gated on `isLex` and matching `doc`, merging via
`Chord.mergeTop2`. -/
def typedSuffixPtrQuery (st : TypedSuffixPtrDecodeState) (cur : LexToken) :
    Option SuffixCandidate × Option SuffixCandidate :=
  if cur.isLex then
    let r1 := pairToTop2Opt 1 (st.tab1 (cur.doc, cur.tok))
    let r2 := match st.prev1 with
      | some p1 =>
        if p1.isLex && decide (p1.doc = cur.doc) then
          pairToTop2Opt 2 (st.tab2 (cur.doc, p1.tok, cur.tok))
        else (none, none)
      | none => (none, none)
    let r3 := match st.prev2, st.prev1 with
      | some p2, some p1 =>
        if p2.isLex && p1.isLex && decide (p2.doc = cur.doc) && decide (p1.doc = cur.doc) then
          pairToTop2Opt 3 (st.tab3 (cur.doc, p2.tok, p1.tok, cur.tok))
        else (none, none)
      | _, _ => (none, none)
    mergeTop2 r3 (mergeTop2 r2 r1)
  else (none, none)

/-- Document-aware multimodal table advance after observing `cur : LexToken` at index `st.step`:
only promotes `j = st.step - 1` (successor `cur` at `st.step`) into `tab1`/`tab2`/`tab3` when
`cur` and every token in the matched suffix have `isLex = true` and identical `doc = cur.doc`. -/
def typedSuffixPtrAdvance (st : TypedSuffixPtrDecodeState) (cur : LexToken) :
    TypedSuffixPtrDecodeState :=
  let tab1' :=
    if cur.isLex then
      match st.prev1 with
      | some p1 =>
        if p1.isLex && decide (p1.doc = cur.doc) then
          Function.update st.tab1 (p1.doc, p1.tok)
            (some st.step, (st.tab1 (p1.doc, p1.tok)).1)
        else st.tab1
      | none => st.tab1
    else st.tab1
  let tab2' :=
    if cur.isLex then
      match st.prev2, st.prev1 with
      | some p2, some p1 =>
        if p2.isLex && p1.isLex && decide (p2.doc = cur.doc) && decide (p1.doc = cur.doc) then
          Function.update st.tab2 (p1.doc, p2.tok, p1.tok)
            (some st.step, (st.tab2 (p1.doc, p2.tok, p1.tok)).1)
        else st.tab2
      | _, _ => st.tab2
    else st.tab2
  let tab3' :=
    if cur.isLex then
      match st.prev3, st.prev2, st.prev1 with
      | some p3, some p2, some p1 =>
        if p3.isLex && p2.isLex && p1.isLex &&
            decide (p3.doc = cur.doc) && decide (p2.doc = cur.doc) && decide (p1.doc = cur.doc) then
          Function.update st.tab3 (p1.doc, p3.tok, p2.tok, p1.tok)
            (some st.step, (st.tab3 (p1.doc, p3.tok, p2.tok, p1.tok)).1)
        else st.tab3
      | _, _, _ => st.tab3
    else st.tab3
  ⟨tab1', tab2', tab3', some cur, st.prev1, st.prev2, st.step + 1⟩

/-- Single incremental document-aware multimodal lexical pointer decode step. -/
def typedSuffixPtrDecodeStep (st : TypedSuffixPtrDecodeState) (cur : LexToken) :
    TypedSuffixPtrDecodeState × (Option SuffixCandidate × Option SuffixCandidate) :=
  (typedSuffixPtrAdvance st cur, typedSuffixPtrQuery st cur)

/-- Prefill the document-aware multimodal pointer table over `0 .. t - 1`. -/
def typedSuffixPtrPrefill (seq : ℕ → LexToken) : ℕ → TypedSuffixPtrDecodeState
  | 0 => typedSuffixPtrInit
  | t + 1 => typedSuffixPtrAdvance (typedSuffixPtrPrefill seq t) (seq t)

/-- Multi-step decode state for the document-aware multimodal pointer table. -/
def typedSuffixPtrDecodeState (seq : ℕ → LexToken)
    (st : TypedSuffixPtrDecodeState) (start : ℕ) : ℕ → TypedSuffixPtrDecodeState
  | 0 => st
  | n + 1 => typedSuffixPtrAdvance (typedSuffixPtrDecodeState seq st start n) (seq (start + n))

/-- Eligible document-scoped typed unigram source positions `j < t - 1`. -/
def typedElig1 (seq : ℕ → LexToken) (t d z1 : ℕ) : Finset ℕ :=
  (Finset.range (t - 1)).filter (fun j =>
    (seq (j + 1)).isLex = true ∧ (seq (j + 1)).doc = d ∧
    (seq j).isLex = true ∧ (seq j).doc = d ∧ (seq j).tok = z1)

/-- Eligible document-scoped typed bigram source positions `j < t - 1`. -/
def typedElig2 (seq : ℕ → LexToken) (t d z2 z1 : ℕ) : Finset ℕ :=
  (Finset.range (t - 1)).filter (fun j =>
    1 ≤ j ∧ (seq (j + 1)).isLex = true ∧ (seq (j + 1)).doc = d ∧
    (seq j).isLex = true ∧ (seq j).doc = d ∧ (seq j).tok = z1 ∧
    (seq (j - 1)).isLex = true ∧ (seq (j - 1)).doc = d ∧ (seq (j - 1)).tok = z2)

/-- Eligible document-scoped typed trigram source positions `j < t - 1`. -/
def typedElig3 (seq : ℕ → LexToken) (t d z3 z2 z1 : ℕ) : Finset ℕ :=
  (Finset.range (t - 1)).filter (fun j =>
    2 ≤ j ∧ (seq (j + 1)).isLex = true ∧ (seq (j + 1)).doc = d ∧
    (seq j).isLex = true ∧ (seq j).doc = d ∧ (seq j).tok = z1 ∧
    (seq (j - 1)).isLex = true ∧ (seq (j - 1)).doc = d ∧ (seq (j - 1)).tok = z2 ∧
    (seq (j - 2)).isLex = true ∧ (seq (j - 2)).doc = d ∧ (seq (j - 2)).tok = z3)

/-- Helper: `top2Of` over a fixed-order `filterMap` of `List.range n` equals `pairToTop2Opt m`
of `topTwoSucc ((Finset.range n).filter P)`. -/
private theorem top2Of_filterMap_range_eq_pairToTop2Opt (m : ℕ) (P : ℕ → Prop) [DecidablePred P] :
    ∀ n : ℕ,
      top2Of ((List.range n).filterMap (fun j => if P j then some ⟨j + 1, m⟩ else none)) =
        pairToTop2Opt m (topTwoSucc ((Finset.range n).filter P)) := by
  have hslot_le : ∀ n s,
      ((topTwoSucc ((Finset.range n).filter P)).1 = some s ∨
       (topTwoSucc ((Finset.range n).filter P)).2 = some s) → s ≤ n := by
    intro n s hs
    unfold topTwoSucc topTwo at hs
    by_cases hne : ((Finset.range n).filter P).Nonempty
    · simp only [hne, ↓reduceDIte] at hs
      by_cases hne2 : (((Finset.range n).filter P).erase (((Finset.range n).filter P).max' hne)).Nonempty
      · simp only [hne2, ↓reduceDIte, Option.map_some, Option.some.injEq] at hs
        rcases hs with rfl | rfl
        · have hmem := Finset.max'_mem _ hne
          have := Finset.mem_range.mp (Finset.mem_filter.mp hmem).1
          omega
        · have hmem := Finset.mem_of_mem_erase (Finset.max'_mem _ hne2)
          have := Finset.mem_range.mp (Finset.mem_filter.mp hmem).1
          omega
      · simp only [hne2, ↓reduceDIte, Option.map_some, Option.map_none, Option.some.injEq,
          reduceCtorEq, or_false] at hs
        subst hs
        have hmem := Finset.max'_mem _ hne
        have := Finset.mem_range.mp (Finset.mem_filter.mp hmem).1
        omega
    · simp [hne] at hs
  intro n
  induction n with
  | zero =>
    simp [top2Of, topTwoSucc_empty, pairToTop2Opt]
  | succ n ih =>
    have hfin : (Finset.range (n + 1)).filter P =
        if P n then insert n ((Finset.range n).filter P) else (Finset.range n).filter P := by
      ext j
      by_cases hPn : P n
      · simp only [hPn, ↓reduceIte, Finset.mem_filter, Finset.mem_range, Finset.mem_insert]
        constructor
        · rintro ⟨hj, hPj⟩
          by_cases hjn : j = n
          · exact Or.inl hjn
          · exact Or.inr ⟨by omega, hPj⟩
        · rintro (rfl | ⟨hj, hPj⟩)
          · exact ⟨Nat.lt_succ_self _, hPn⟩
          · exact ⟨by omega, hPj⟩
      · simp only [hPn, ↓reduceIte, Finset.mem_filter, Finset.mem_range]
        constructor
        · rintro ⟨hj, hPj⟩
          have hjn : j ≠ n := fun heq => hPn (heq ▸ hPj)
          exact ⟨by omega, hPj⟩
        · rintro ⟨hj, hPj⟩
          exact ⟨by omega, hPj⟩
    rw [List.range_succ, List.filterMap_append, hfin]
    by_cases hPn : P n
    · simp only [hPn, ↓reduceIte, List.filterMap_cons, List.filterMap_nil]
      unfold top2Of
      rw [List.foldl_append]
      change insertTop2 ⟨n + 1, m⟩
        (top2Of ((List.range n).filterMap (fun j => if P j then some ⟨j + 1, m⟩ else none))) =
        pairToTop2Opt m (topTwoSucc (insert n ((Finset.range n).filter P)))
      rw [ih]
      have hgt : ∀ x ∈ (Finset.range n).filter P, x < n :=
        fun x hx => Finset.mem_range.mp (Finset.mem_filter.mp hx).1
      rw [topTwoSucc_insert_gt hgt]
      cases hpair : topTwoSucc ((Finset.range n).filter P) with
      | mk o1 o2 =>
        cases o1 with
        | none =>
          cases o2 with
          | none => simp [pairToTop2Opt, insertTop2]
          | some s2 =>
            exfalso
            by_cases hne : ((Finset.range n).filter P).Nonempty
            · simp only [topTwoSucc, topTwo, hne, ↓reduceDIte] at hpair
              split_ifs at hpair <;> simp at hpair
            · simp only [topTwoSucc, topTwo, hne, ↓reduceDIte] at hpair
              simp at hpair
        | some s1 =>
          have hs1 : s1 ≤ n := hslot_le n s1 (Or.inl (by rw [hpair]))
          have hcb1 : candBetter ⟨n + 1, m⟩ ⟨s1, m⟩ = true := by
            rw [candBetter_iff]; right; exact ⟨rfl, by dsimp only; omega⟩
          have hne1 : n + 1 ≠ s1 := by omega
          cases o2 with
          | none =>
            unfold pairToTop2Opt insertTop2
            simp [hne1, hcb1]
          | some s2 =>
            have hs2 : s2 ≤ n := hslot_le n s2 (Or.inr (by rw [hpair]))
            have hne2 : n + 1 ≠ s2 := by omega
            unfold pairToTop2Opt insertTop2
            simp [hne1, hne2, hcb1]
    · simp only [hPn, ↓reduceIte, List.filterMap_cons, List.filterMap_nil, List.append_nil]
      exact ih

/-- Full 3-order document-aware multimodal prefill invariant (`§VII.4`, B2). -/
theorem typedSuffixPtrPrefill_invariant (seq : ℕ → LexToken) :
    ∀ t : ℕ,
      (typedSuffixPtrPrefill seq t).step = t ∧
      (typedSuffixPtrPrefill seq t).prev1 = (if 1 ≤ t then some (seq (t - 1)) else none) ∧
      (typedSuffixPtrPrefill seq t).prev2 = (if 2 ≤ t then some (seq (t - 2)) else none) ∧
      (typedSuffixPtrPrefill seq t).prev3 = (if 3 ≤ t then some (seq (t - 3)) else none) ∧
      (∀ d z1, (typedSuffixPtrPrefill seq t).tab1 (d, z1) =
        topTwoSucc (typedElig1 seq t d z1)) ∧
      (∀ d z2 z1, (typedSuffixPtrPrefill seq t).tab2 (d, z2, z1) =
        topTwoSucc (typedElig2 seq t d z2 z1)) ∧
      (∀ d z3 z2 z1, (typedSuffixPtrPrefill seq t).tab3 (d, z3, z2, z1) =
        topTwoSucc (typedElig3 seq t d z3 z2 z1)) := by
  intro t
  induction t with
  | zero =>
    refine ⟨rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
    · intro d z1; simp [typedSuffixPtrPrefill, typedSuffixPtrInit, typedElig1, topTwoSucc_empty]
    · intro d z2 z1; simp [typedSuffixPtrPrefill, typedSuffixPtrInit, typedElig2, topTwoSucc_empty]
    · intro d z3 z2 z1
      simp [typedSuffixPtrPrefill, typedSuffixPtrInit, typedElig3, topTwoSucc_empty]
  | succ t ih =>
    rcases ih with ⟨hstep, hp1, hp2, hp3, ht1, ht2, ht3⟩
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · simp [typedSuffixPtrPrefill, typedSuffixPtrAdvance, hstep]
    · simp [typedSuffixPtrPrefill, typedSuffixPtrAdvance]
    · simp only [typedSuffixPtrPrefill, typedSuffixPtrAdvance, hp1]
      by_cases h1 : 1 ≤ t
      · have h2 : 2 ≤ t + 1 := by omega
        have hsub : t + 1 - 2 = t - 1 := by omega
        simp [h1, h2, hsub]
      · have h2 : ¬ 2 ≤ t + 1 := by omega
        simp [h1, h2]
    · simp only [typedSuffixPtrPrefill, typedSuffixPtrAdvance, hp2]
      by_cases h2 : 2 ≤ t
      · have h3 : 3 ≤ t + 1 := by omega
        have hsub : t + 1 - 3 = t - 2 := by omega
        simp [h2, h3, hsub]
      · have h3 : ¬ 3 ≤ t + 1 := by omega
        simp [h2, h3]
    · -- tab1
      intro d z1
      simp only [typedSuffixPtrPrefill, typedSuffixPtrAdvance, hstep, hp1]
      by_cases h1 : 1 ≤ t
      · have ht_eq : t - 1 + 1 = t := by omega
        simp only [h1, ↓reduceIte]
        by_cases hcond : (seq t).isLex = true ∧ (seq (t - 1)).isLex = true ∧
            (seq (t - 1)).doc = (seq t).doc
        · rcases hcond with ⟨hl_t, hl_1, hd_1⟩
          simp only [hl_t, hl_1, hd_1, decide_true, Bool.and_self, ↓reduceIte]
          by_cases hk : (d, z1) = ((seq t).doc, (seq (t - 1)).tok)
          · rcases Prod.mk.inj hk with ⟨rfl, rfl⟩
            rw [Function.update_self, ht1]
            have hset : typedElig1 seq (t + 1) (seq t).doc (seq (t - 1)).tok =
                insert (t - 1) (typedElig1 seq t (seq t).doc (seq (t - 1)).tok) := by
              ext j
              simp only [typedElig1, Finset.mem_filter, Finset.mem_range, Finset.mem_insert]
              constructor
              · rintro ⟨hj, hrest⟩
                by_cases hjeq : j = t - 1
                · exact Or.inl hjeq
                · exact Or.inr ⟨by omega, hrest⟩
              · rintro (rfl | ⟨hj, hrest⟩)
                · exact ⟨by omega, by rw [ht_eq]; exact hl_t, by rw [ht_eq], hl_1, hd_1, rfl⟩
                · exact ⟨by omega, hrest⟩
            rw [hset, topTwoSucc_insert_gt (fun j hj => by
              have := Finset.mem_range.mp (Finset.mem_filter.mp hj).1; omega), ht_eq]
          · rw [Function.update_of_ne hk, ht1]
            have hset : typedElig1 seq (t + 1) d z1 = typedElig1 seq t d z1 := by
              ext j
              simp only [typedElig1, Finset.mem_filter, Finset.mem_range]
              constructor
              · rintro ⟨hj, hlt', hdt', hl1', hd1', hz1'⟩
                have hne : j ≠ t - 1 := by
                  intro heq; subst heq; rw [ht_eq] at hdt'
                  exact hk (Prod.ext hdt'.symm hz1'.symm)
                exact ⟨by omega, hlt', hdt', hl1', hd1', hz1'⟩
              · rintro ⟨hj, hrest⟩; exact ⟨by omega, hrest⟩
            rw [hset]
        · have hset : typedElig1 seq (t + 1) d z1 = typedElig1 seq t d z1 := by
            ext j
            simp only [typedElig1, Finset.mem_filter, Finset.mem_range]
            constructor
            · rintro ⟨hj, hlt', hdt', hl1', hd1', hz1'⟩
              have hne : j ≠ t - 1 := by
                intro heq; subst heq; rw [ht_eq] at hlt' hdt'
                exact hcond ⟨hlt', hl1', hd1'.trans hdt'.symm⟩
              exact ⟨by omega, hlt', hdt', hl1', hd1', hz1'⟩
            · rintro ⟨hj, hrest⟩; exact ⟨by omega, hrest⟩
          rw [hset]
          by_cases hlt : (seq t).isLex = true
          · simp only [hlt, ↓reduceIte]
            have hfalse : ((seq (t - 1)).isLex && decide ((seq (t - 1)).doc = (seq t).doc)) = false := by
              cases hl1 : (seq (t - 1)).isLex
              · simp
              · by_cases hd1 : (seq (t - 1)).doc = (seq t).doc
                · exact absurd ⟨hlt, hl1, hd1⟩ hcond
                · simp [hd1]
            simp [hfalse, ht1]
          · simp [hlt, ht1]
      · have ht0 : t = 0 := by omega
        subst ht0
        simp only [Nat.not_le.mpr Nat.zero_lt_one, ↓reduceIte]
        by_cases hlt : (seq 0).isLex = true
        · simp [hlt, ht1, typedElig1]
        · simp [hlt, ht1, typedElig1]
    · -- tab2
      intro d z2 z1
      simp only [typedSuffixPtrPrefill, typedSuffixPtrAdvance, hstep, hp1, hp2]
      by_cases h2 : 2 ≤ t
      · have h1 : 1 ≤ t := by omega
        have ht_eq : t - 1 + 1 = t := by omega
        have hsub1 : t - 1 - 1 = t - 2 := by omega
        simp only [h1, h2, ↓reduceIte]
        by_cases hcond : (seq t).isLex = true ∧ (seq (t - 1)).isLex = true ∧
            (seq (t - 2)).isLex = true ∧ (seq (t - 1)).doc = (seq t).doc ∧
            (seq (t - 2)).doc = (seq t).doc
        · rcases hcond with ⟨hl_t, hl_1, hl_2, hd_1, hd_2⟩
          simp only [hl_t, hl_1, hl_2, hd_1, hd_2, decide_true, Bool.and_self, ↓reduceIte]
          by_cases hk : (d, z2, z1) = ((seq t).doc, (seq (t - 2)).tok, (seq (t - 1)).tok)
          · rcases Prod.mk.inj hk with ⟨rfl, hk'⟩
            rcases Prod.mk.inj hk' with ⟨rfl, rfl⟩
            rw [Function.update_self, ht2]
            have hset : typedElig2 seq (t + 1) (seq t).doc (seq (t - 2)).tok (seq (t - 1)).tok =
                insert (t - 1)
                  (typedElig2 seq t (seq t).doc (seq (t - 2)).tok (seq (t - 1)).tok) := by
              ext j
              simp only [typedElig2, Finset.mem_filter, Finset.mem_range, Finset.mem_insert]
              constructor
              · rintro ⟨hj, hrest⟩
                by_cases hjeq : j = t - 1
                · exact Or.inl hjeq
                · exact Or.inr ⟨by omega, hrest⟩
              · rintro (rfl | ⟨hj, hrest⟩)
                · exact ⟨by omega, by omega, by rw [ht_eq]; exact hl_t, by rw [ht_eq],
                    hl_1, hd_1, rfl, by rw [hsub1]; exact hl_2, by rw [hsub1]; exact hd_2,
                    by rw [hsub1]⟩
                · exact ⟨by omega, hrest⟩
            rw [hset, topTwoSucc_insert_gt (fun j hj => by
              have := Finset.mem_range.mp (Finset.mem_filter.mp hj).1; omega), ht_eq]
          · rw [Function.update_of_ne hk, ht2]
            have hset : typedElig2 seq (t + 1) d z2 z1 = typedElig2 seq t d z2 z1 := by
              ext j
              simp only [typedElig2, Finset.mem_filter, Finset.mem_range]
              constructor
              · rintro ⟨hj, hj1, hlt', hdt', hl1', hd1', hz1', hl2', hd2', hz2'⟩
                have hne : j ≠ t - 1 := by
                  intro heq; subst heq; rw [ht_eq] at hdt'; rw [hsub1] at hz2'
                  exact hk (Prod.ext hdt'.symm (Prod.ext hz2'.symm hz1'.symm))
                exact ⟨by omega, hj1, hlt', hdt', hl1', hd1', hz1', hl2', hd2', hz2'⟩
              · rintro ⟨hj, hrest⟩; exact ⟨by omega, hrest⟩
            rw [hset]
        · have hset : typedElig2 seq (t + 1) d z2 z1 = typedElig2 seq t d z2 z1 := by
            ext j
            simp only [typedElig2, Finset.mem_filter, Finset.mem_range]
            constructor
            · rintro ⟨hj, hj1, hlt', hdt', hl1', hd1', hz1', hl2', hd2', hz2'⟩
              have hne : j ≠ t - 1 := by
                intro heq; subst heq; rw [ht_eq] at hlt' hdt'; rw [hsub1] at hl2' hd2'
                exact hcond ⟨hlt', hl1', hl2', hd1'.trans hdt'.symm, hd2'.trans hdt'.symm⟩
              exact ⟨by omega, hj1, hlt', hdt', hl1', hd1', hz1', hl2', hd2', hz2'⟩
            · rintro ⟨hj, hrest⟩; exact ⟨by omega, hrest⟩
          rw [hset]
          by_cases hlt : (seq t).isLex = true
          · simp only [hlt, ↓reduceIte]
            have hfalse :
                ((seq (t - 2)).isLex && (seq (t - 1)).isLex &&
                  decide ((seq (t - 2)).doc = (seq t).doc) &&
                  decide ((seq (t - 1)).doc = (seq t).doc)) = false := by
              cases hl2 : (seq (t - 2)).isLex <;> cases hl1 : (seq (t - 1)).isLex
              · simp
              · simp
              · simp
              · by_cases hd2 : (seq (t - 2)).doc = (seq t).doc <;>
                  by_cases hd1 : (seq (t - 1)).doc = (seq t).doc
                · exact absurd ⟨hlt, hl1, hl2, hd1, hd2⟩ hcond
                · simp [hd1]
                · simp [hd2]
                · simp [hd2]
            simp [hfalse, ht2]
          · simp [hlt, ht2]
      · simp only [h2, ↓reduceIte]
        have hset : typedElig2 seq (t + 1) d z2 z1 = typedElig2 seq t d z2 z1 := by
          ext j
          simp only [typedElig2, Finset.mem_filter, Finset.mem_range]
          omega
        rw [hset]
        by_cases hlt : (seq t).isLex = true
        · simp [hlt, ht2]
        · simp [hlt, ht2]
    · -- tab3
      intro d z3 z2 z1
      simp only [typedSuffixPtrPrefill, typedSuffixPtrAdvance, hstep, hp1, hp2, hp3]
      by_cases h3 : 3 ≤ t
      · have h2 : 2 ≤ t := by omega
        have h1 : 1 ≤ t := by omega
        have ht_eq : t - 1 + 1 = t := by omega
        have hsub1 : t - 1 - 1 = t - 2 := by omega
        have hsub2 : t - 1 - 2 = t - 3 := by omega
        simp only [h1, h2, h3, ↓reduceIte]
        by_cases hcond : (seq t).isLex = true ∧ (seq (t - 1)).isLex = true ∧
            (seq (t - 2)).isLex = true ∧ (seq (t - 3)).isLex = true ∧
            (seq (t - 1)).doc = (seq t).doc ∧ (seq (t - 2)).doc = (seq t).doc ∧
            (seq (t - 3)).doc = (seq t).doc
        · rcases hcond with ⟨hl_t, hl_1, hl_2, hl_3, hd_1, hd_2, hd_3⟩
          simp only [hl_t, hl_1, hl_2, hl_3, hd_1, hd_2, hd_3, decide_true, Bool.and_self,
            ↓reduceIte]
          by_cases hk : (d, z3, z2, z1) =
              ((seq t).doc, (seq (t - 3)).tok, (seq (t - 2)).tok, (seq (t - 1)).tok)
          · rcases Prod.mk.inj hk with ⟨rfl, hk1⟩
            rcases Prod.mk.inj hk1 with ⟨rfl, hk2⟩
            rcases Prod.mk.inj hk2 with ⟨rfl, rfl⟩
            rw [Function.update_self, ht3]
            have hset :
                typedElig3 seq (t + 1) (seq t).doc (seq (t - 3)).tok (seq (t - 2)).tok
                    (seq (t - 1)).tok =
                  insert (t - 1) (typedElig3 seq t (seq t).doc (seq (t - 3)).tok
                    (seq (t - 2)).tok (seq (t - 1)).tok) := by
              ext j
              simp only [typedElig3, Finset.mem_filter, Finset.mem_range, Finset.mem_insert]
              constructor
              · rintro ⟨hj, hrest⟩
                by_cases hjeq : j = t - 1
                · exact Or.inl hjeq
                · exact Or.inr ⟨by omega, hrest⟩
              · rintro (rfl | ⟨hj, hrest⟩)
                · exact ⟨by omega, by omega, by rw [ht_eq]; exact hl_t, by rw [ht_eq],
                    hl_1, hd_1, rfl, by rw [hsub1]; exact hl_2, by rw [hsub1]; exact hd_2,
                    by rw [hsub1], by rw [hsub2]; exact hl_3, by rw [hsub2]; exact hd_3,
                    by rw [hsub2]⟩
                · exact ⟨by omega, hrest⟩
            rw [hset, topTwoSucc_insert_gt (fun j hj => by
              have := Finset.mem_range.mp (Finset.mem_filter.mp hj).1; omega), ht_eq]
          · rw [Function.update_of_ne hk, ht3]
            have hset : typedElig3 seq (t + 1) d z3 z2 z1 = typedElig3 seq t d z3 z2 z1 := by
              ext j
              simp only [typedElig3, Finset.mem_filter, Finset.mem_range]
              constructor
              · rintro ⟨hj, hj2, hlt', hdt', hl1', hd1', hz1', hl2', hd2', hz2', hl3', hd3', hz3'⟩
                have hne : j ≠ t - 1 := by
                  intro heq; subst heq; rw [ht_eq] at hdt'; rw [hsub1] at hz2'; rw [hsub2] at hz3'
                  exact hk (Prod.ext hdt'.symm (Prod.ext hz3'.symm (Prod.ext hz2'.symm hz1'.symm)))
                exact ⟨by omega, hj2, hlt', hdt', hl1', hd1', hz1', hl2', hd2', hz2', hl3', hd3', hz3'⟩
              · rintro ⟨hj, hrest⟩; exact ⟨by omega, hrest⟩
            rw [hset]
        · have hset : typedElig3 seq (t + 1) d z3 z2 z1 = typedElig3 seq t d z3 z2 z1 := by
            ext j
            simp only [typedElig3, Finset.mem_filter, Finset.mem_range]
            constructor
            · rintro ⟨hj, hj2, hlt', hdt', hl1', hd1', hz1', hl2', hd2', hz2', hl3', hd3', hz3'⟩
              have hne : j ≠ t - 1 := by
                intro heq; subst heq
                rw [ht_eq] at hlt' hdt'; rw [hsub1] at hl2' hd2'; rw [hsub2] at hl3' hd3'
                exact hcond ⟨hlt', hl1', hl2', hl3', hd1'.trans hdt'.symm, hd2'.trans hdt'.symm,
                  hd3'.trans hdt'.symm⟩
              exact ⟨by omega, hj2, hlt', hdt', hl1', hd1', hz1', hl2', hd2', hz2', hl3', hd3', hz3'⟩
            · rintro ⟨hj, hrest⟩; exact ⟨by omega, hrest⟩
          rw [hset]
          by_cases hlt : (seq t).isLex = true
          · simp only [hlt, ↓reduceIte]
            have hfalse :
                ((seq (t - 3)).isLex && (seq (t - 2)).isLex && (seq (t - 1)).isLex &&
                  decide ((seq (t - 3)).doc = (seq t).doc) &&
                  decide ((seq (t - 2)).doc = (seq t).doc) &&
                  decide ((seq (t - 1)).doc = (seq t).doc)) = false := by
              cases hl3 : (seq (t - 3)).isLex <;> cases hl2 : (seq (t - 2)).isLex <;>
                cases hl1 : (seq (t - 1)).isLex
              · simp
              · simp
              · simp
              · simp
              · simp
              · simp
              · simp
              · by_cases hd3 : (seq (t - 3)).doc = (seq t).doc <;>
                  by_cases hd2 : (seq (t - 2)).doc = (seq t).doc <;>
                  by_cases hd1 : (seq (t - 1)).doc = (seq t).doc
                · exact absurd ⟨hlt, hl1, hl2, hl3, hd1, hd2, hd3⟩ hcond
                · simp [hd1]
                · simp [hd2]
                · simp [hd2]
                · simp [hd3]
                · simp [hd3]
                · simp [hd3]
                · simp [hd3]
            simp [hfalse, ht3]
          · simp [hlt, ht3]
      · simp only [h3, ↓reduceIte]
        have hset : typedElig3 seq (t + 1) d z3 z2 z1 = typedElig3 seq t d z3 z2 z1 := by
          ext j
          simp only [typedElig3, Finset.mem_filter, Finset.mem_range]
          omega
        rw [hset]
        by_cases hlt : (seq t).isLex = true
        · simp [hlt, ht3]
        · simp [hlt, ht3]

/-- Helper characterization of `typedOrderMatches seq j t m` for `m ∈ {1, 2, 3}`. -/
private theorem typedOrderMatches_iff (seq : ℕ → LexToken) (j t : ℕ) :
    (typedOrderMatches seq j t 1 = true ↔
      (seq j).isLex = true ∧ (seq t).isLex = true ∧
      (seq j).doc = (seq t).doc ∧ (seq j).tok = (seq t).tok) ∧
    (typedOrderMatches seq j t 2 = true ↔
      1 ≤ j ∧ 1 ≤ t ∧
      (seq j).isLex = true ∧ (seq t).isLex = true ∧
      (seq j).doc = (seq t).doc ∧ (seq j).tok = (seq t).tok ∧
      (seq (j - 1)).isLex = true ∧ (seq (t - 1)).isLex = true ∧
      (seq (j - 1)).doc = (seq t).doc ∧ (seq (t - 1)).doc = (seq t).doc ∧
      (seq (j - 1)).tok = (seq (t - 1)).tok) ∧
    (typedOrderMatches seq j t 3 = true ↔
      2 ≤ j ∧ 2 ≤ t ∧
      (seq j).isLex = true ∧ (seq t).isLex = true ∧
      (seq j).doc = (seq t).doc ∧ (seq j).tok = (seq t).tok ∧
      (seq (j - 1)).isLex = true ∧ (seq (t - 1)).isLex = true ∧
      (seq (j - 1)).doc = (seq t).doc ∧ (seq (t - 1)).doc = (seq t).doc ∧
      (seq (j - 1)).tok = (seq (t - 1)).tok ∧
      (seq (j - 2)).isLex = true ∧ (seq (t - 2)).isLex = true ∧
      (seq (j - 2)).doc = (seq t).doc ∧ (seq (t - 2)).doc = (seq t).doc ∧
      (seq (j - 2)).tok = (seq (t - 2)).tok) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold typedOrderMatches
    simp [List.range_succ, and_assoc]
  · unfold typedOrderMatches
    simp only [List.range_succ, List.range_zero, List.nil_append, List.all_append, List.all_cons,
      List.all_nil, Bool.and_true, Bool.and_eq_true, decide_eq_true_eq, Nat.sub_zero]
    constructor
    · rintro ⟨⟨⟨_, hj⟩, ht⟩, ⟨⟨⟨⟨hlj, hlt⟩, hdj⟩, _⟩, htj⟩,
        ⟨⟨⟨⟨hlj1, hlt1⟩, hdj1⟩, hdt1⟩, htj1⟩⟩
      exact ⟨by omega, by omega, hlj, hlt, hdj, htj, hlj1, hlt1, hdj1, hdt1, htj1⟩
    · rintro ⟨hj, ht, hlj, hlt, hdj, htj, hlj1, hlt1, hdj1, hdt1, htj1⟩
      exact ⟨⟨⟨by omega, by omega⟩, by omega⟩, ⟨⟨⟨⟨hlj, hlt⟩, hdj⟩, trivial⟩, htj⟩,
        ⟨⟨⟨⟨hlj1, hlt1⟩, hdj1⟩, hdt1⟩, htj1⟩⟩
  · unfold typedOrderMatches
    simp only [List.range_succ, List.range_zero, List.nil_append, List.all_append, List.all_cons,
      List.all_nil, Bool.and_true, Bool.and_eq_true, decide_eq_true_eq, Nat.sub_zero]
    constructor
    · rintro ⟨⟨⟨_, hj⟩, ht⟩, ⟨⟨⟨⟨⟨hlj, hlt⟩, hdj⟩, _⟩, htj⟩,
        ⟨⟨⟨⟨hlj1, hlt1⟩, hdj1⟩, hdt1⟩, htj1⟩⟩,
        ⟨⟨⟨⟨hlj2, hlt2⟩, hdj2⟩, hdt2⟩, htj2⟩⟩
      exact ⟨by omega, by omega, hlj, hlt, hdj, htj, hlj1, hlt1, hdj1, hdt1, htj1,
        hlj2, hlt2, hdj2, hdt2, htj2⟩
    · rintro ⟨hj, ht, hlj, hlt, hdj, htj, hlj1, hlt1, hdj1, hdt1, htj1,
        hlj2, hlt2, hdj2, hdt2, htj2⟩
      exact ⟨⟨⟨by omega, by omega⟩, by omega⟩, ⟨⟨⟨⟨⟨hlj, hlt⟩, hdj⟩, trivial⟩, htj⟩,
        ⟨⟨⟨⟨hlj1, hlt1⟩, hdj1⟩, hdt1⟩, htj1⟩⟩,
        ⟨⟨⟨⟨hlj2, hlt2⟩, hdj2⟩, hdt2⟩, htj2⟩⟩

/-- **Exact Incremental Document-Aware Multimodal Lexical Pointer Equivalence
(`typedSuffixPtrDecode_eq_typedSuffixSpec`, `§VII.4`, B2):**
For EVERY packed multimodal sequence `seq : ℕ → LexToken` and EVERY position `t : ℕ`,
`typedSuffixPtrDecodeStep` reproduces `Chord.typedSuffixSpec seq t` identically — blocking all
cross-document leakage and ineligible media tokens! -/
theorem typedSuffixPtrDecode_eq_typedSuffixSpec (seq : ℕ → LexToken) (t : ℕ) :
    (typedSuffixPtrDecodeStep (typedSuffixPtrPrefill seq t) (seq t)).2 =
      typedSuffixSpec seq t := by
  rw [← typedGpuSuffixPlan_eq_spec seq t]
  unfold typedSuffixPtrDecodeStep typedSuffixPtrQuery typedGpuSuffixPlan
  have ⟨_, hp1, hp2, _, ht1, ht2, ht3⟩ := typedSuffixPtrPrefill_invariant seq t
  by_cases hlt : (seq t).isLex = true
  · simp only [hlt, ↓reduceIte]
    have h1 : pairToTop2Opt 1 ((typedSuffixPtrPrefill seq t).tab1 ((seq t).doc, (seq t).tok)) =
        top2Of (typedOrderEligible seq t 1) := by
      rw [ht1]
      unfold typedOrderEligible
      simp only [hlt, ↓reduceIte]
      have hfm :
          (List.range (t - 1)).filterMap (fun j =>
            if ((seq (j + 1)).isLex && decide ((seq (j + 1)).doc = (seq t).doc) &&
                typedOrderMatches seq j t 1) = true then some (⟨j + 1, 1⟩ : SuffixCandidate) else none) =
          (List.range (t - 1)).filterMap (fun j =>
            if ((seq (j + 1)).isLex = true ∧ (seq (j + 1)).doc = (seq t).doc ∧
                (seq j).isLex = true ∧ (seq j).doc = (seq t).doc ∧ (seq j).tok = (seq t).tok)
            then some (⟨j + 1, 1⟩ : SuffixCandidate) else none) := by
        refine List.filterMap_congr fun j _ => ?_
        have hiff :
            (((seq (j + 1)).isLex && decide ((seq (j + 1)).doc = (seq t).doc) &&
                typedOrderMatches seq j t 1) = true) ↔
            ((seq (j + 1)).isLex = true ∧ (seq (j + 1)).doc = (seq t).doc ∧
              (seq j).isLex = true ∧ (seq j).doc = (seq t).doc ∧ (seq j).tok = (seq t).tok) := by
          simp only [Bool.and_eq_true, decide_eq_true_eq, (typedOrderMatches_iff seq j t).1, hlt,
            true_and, and_assoc]
        exact ite_congr (propext hiff) (fun _ => rfl) (fun _ => rfl)
      rw [hfm, top2Of_filterMap_range_eq_pairToTop2Opt]
      rfl
    have h2 :
        (match (typedSuffixPtrPrefill seq t).prev1 with
          | some p1 =>
            if p1.isLex && decide (p1.doc = (seq t).doc) then
              pairToTop2Opt 2 ((typedSuffixPtrPrefill seq t).tab2 ((seq t).doc, p1.tok, (seq t).tok))
            else (none, none)
          | none => (none, none)) =
        top2Of (typedOrderEligible seq t 2) := by
      rw [hp1]
      by_cases hcond : 1 ≤ t ∧ (seq (t - 1)).isLex = true ∧ (seq (t - 1)).doc = (seq t).doc
      · rcases hcond with ⟨ht1_ge, hl1, hd1⟩
        simp only [ht1_ge, hl1, hd1, decide_true, Bool.and_self, ↓reduceIte, ht2]
        unfold typedOrderEligible
        simp only [hlt, ↓reduceIte]
        have hfm :
            (List.range (t - 1)).filterMap (fun j =>
              if ((seq (j + 1)).isLex && decide ((seq (j + 1)).doc = (seq t).doc) &&
                  typedOrderMatches seq j t 2) = true then some (⟨j + 1, 2⟩ : SuffixCandidate) else none) =
            (List.range (t - 1)).filterMap (fun j =>
              if (1 ≤ j ∧ (seq (j + 1)).isLex = true ∧ (seq (j + 1)).doc = (seq t).doc ∧
                  (seq j).isLex = true ∧ (seq j).doc = (seq t).doc ∧ (seq j).tok = (seq t).tok ∧
                  (seq (j - 1)).isLex = true ∧ (seq (j - 1)).doc = (seq t).doc ∧
                  (seq (j - 1)).tok = (seq (t - 1)).tok)
              then some (⟨j + 1, 2⟩ : SuffixCandidate) else none) := by
          refine List.filterMap_congr fun j _ => ?_
          have hiff :
              (((seq (j + 1)).isLex && decide ((seq (j + 1)).doc = (seq t).doc) &&
                  typedOrderMatches seq j t 2) = true) ↔
              (1 ≤ j ∧ (seq (j + 1)).isLex = true ∧ (seq (j + 1)).doc = (seq t).doc ∧
                (seq j).isLex = true ∧ (seq j).doc = (seq t).doc ∧ (seq j).tok = (seq t).tok ∧
                (seq (j - 1)).isLex = true ∧ (seq (j - 1)).doc = (seq t).doc ∧
                (seq (j - 1)).tok = (seq (t - 1)).tok) := by
            simp only [Bool.and_eq_true, decide_eq_true_eq, (typedOrderMatches_iff seq j t).2.1,
              ht1_ge, hlt, hl1, hd1, true_and]
            tauto
          exact ite_congr (propext hiff) (fun _ => rfl) (fun _ => rfl)
        rw [hfm, top2Of_filterMap_range_eq_pairToTop2Opt]
        rfl
      · have hempty : typedOrderEligible seq t 2 = [] := by
          unfold typedOrderEligible
          simp only [hlt, ↓reduceIte]
          rw [List.filterMap_eq_nil_iff]
          intro j _
          have hf : ((seq (j + 1)).isLex && decide ((seq (j + 1)).doc = (seq t).doc) &&
              typedOrderMatches seq j t 2) = false := by
            by_contra ht'
            have htr : ((seq (j + 1)).isLex && decide ((seq (j + 1)).doc = (seq t).doc) &&
                typedOrderMatches seq j t 2) = true := by cases _ : ((seq (j + 1)).isLex &&
                  decide ((seq (j + 1)).doc = (seq t).doc) && typedOrderMatches seq j t 2) <;>
                  simp_all
            simp only [Bool.and_eq_true, decide_eq_true_eq, (typedOrderMatches_iff seq j t).2.1] at htr
            rcases htr with ⟨⟨_, _⟩, _, ht1', _, _, _, _, _, hl1', _, hd1', _⟩
            exact hcond ⟨ht1', hl1', hd1'⟩
          simp [hf]
        rw [hempty]
        change _ = (none, none)
        by_cases ht1_ge : 1 ≤ t
        · simp only [ht1_ge, ↓reduceIte]
          have hfalse : ((seq (t - 1)).isLex && decide ((seq (t - 1)).doc = (seq t).doc)) = false := by
            cases hl1 : (seq (t - 1)).isLex
            · simp
            · by_cases hd1 : (seq (t - 1)).doc = (seq t).doc
              · exact absurd ⟨ht1_ge, hl1, hd1⟩ hcond
              · simp [hd1]
          simp [hfalse]
        · simp [ht1_ge]
    have h3 :
        (match (typedSuffixPtrPrefill seq t).prev2, (typedSuffixPtrPrefill seq t).prev1 with
          | some p2, some p1 =>
            if p2.isLex && p1.isLex && decide (p2.doc = (seq t).doc) && decide (p1.doc = (seq t).doc) then
              pairToTop2Opt 3
                ((typedSuffixPtrPrefill seq t).tab3 ((seq t).doc, p2.tok, p1.tok, (seq t).tok))
            else (none, none)
          | _, _ => (none, none)) =
        top2Of (typedOrderEligible seq t 3) := by
      rw [hp2, hp1]
      by_cases hcond : 2 ≤ t ∧ (seq (t - 1)).isLex = true ∧ (seq (t - 2)).isLex = true ∧
          (seq (t - 1)).doc = (seq t).doc ∧ (seq (t - 2)).doc = (seq t).doc
      · rcases hcond with ⟨ht2_ge, hl1, hl2, hd1, hd2⟩
        have ht1_ge : 1 ≤ t := by omega
        simp only [ht2_ge, ht1_ge, hl1, hl2, hd1, hd2, decide_true, Bool.and_self, ↓reduceIte, ht3]
        unfold typedOrderEligible
        simp only [hlt, ↓reduceIte]
        have hfm :
            (List.range (t - 1)).filterMap (fun j =>
              if ((seq (j + 1)).isLex && decide ((seq (j + 1)).doc = (seq t).doc) &&
                  typedOrderMatches seq j t 3) = true then some (⟨j + 1, 3⟩ : SuffixCandidate) else none) =
            (List.range (t - 1)).filterMap (fun j =>
              if (2 ≤ j ∧ (seq (j + 1)).isLex = true ∧ (seq (j + 1)).doc = (seq t).doc ∧
                  (seq j).isLex = true ∧ (seq j).doc = (seq t).doc ∧ (seq j).tok = (seq t).tok ∧
                  (seq (j - 1)).isLex = true ∧ (seq (j - 1)).doc = (seq t).doc ∧
                  (seq (j - 1)).tok = (seq (t - 1)).tok ∧
                  (seq (j - 2)).isLex = true ∧ (seq (j - 2)).doc = (seq t).doc ∧
                  (seq (j - 2)).tok = (seq (t - 2)).tok)
              then some (⟨j + 1, 3⟩ : SuffixCandidate) else none) := by
          refine List.filterMap_congr fun j _ => ?_
          have hiff :
              (((seq (j + 1)).isLex && decide ((seq (j + 1)).doc = (seq t).doc) &&
                  typedOrderMatches seq j t 3) = true) ↔
              (2 ≤ j ∧ (seq (j + 1)).isLex = true ∧ (seq (j + 1)).doc = (seq t).doc ∧
                (seq j).isLex = true ∧ (seq j).doc = (seq t).doc ∧ (seq j).tok = (seq t).tok ∧
                (seq (j - 1)).isLex = true ∧ (seq (j - 1)).doc = (seq t).doc ∧
                (seq (j - 1)).tok = (seq (t - 1)).tok ∧
                (seq (j - 2)).isLex = true ∧ (seq (j - 2)).doc = (seq t).doc ∧
                (seq (j - 2)).tok = (seq (t - 2)).tok) := by
            simp only [Bool.and_eq_true, decide_eq_true_eq, (typedOrderMatches_iff seq j t).2.2,
              ht2_ge, hlt, hl1, hl2, hd1, hd2, true_and]
            tauto
          exact ite_congr (propext hiff) (fun _ => rfl) (fun _ => rfl)
        rw [hfm, top2Of_filterMap_range_eq_pairToTop2Opt]
        rfl
      · have hempty : typedOrderEligible seq t 3 = [] := by
          unfold typedOrderEligible
          simp only [hlt, ↓reduceIte]
          rw [List.filterMap_eq_nil_iff]
          intro j _
          have hf : ((seq (j + 1)).isLex && decide ((seq (j + 1)).doc = (seq t).doc) &&
              typedOrderMatches seq j t 3) = false := by
            by_contra ht'
            have htr : ((seq (j + 1)).isLex && decide ((seq (j + 1)).doc = (seq t).doc) &&
                typedOrderMatches seq j t 3) = true := by cases _ : ((seq (j + 1)).isLex &&
                  decide ((seq (j + 1)).doc = (seq t).doc) && typedOrderMatches seq j t 3) <;>
                  simp_all
            simp only [Bool.and_eq_true, decide_eq_true_eq, (typedOrderMatches_iff seq j t).2.2] at htr
            rcases htr with ⟨⟨_, _⟩, _, ht2', _, _, _, _, _, hl1', _, hd1', _, _, hl2', _, hd2', _⟩
            exact hcond ⟨ht2', hl1', hl2', hd1', hd2'⟩
          simp [hf]
        rw [hempty]
        change _ = (none, none)
        by_cases ht2_ge : 2 ≤ t
        · have ht1_ge : 1 ≤ t := by omega
          simp only [ht2_ge, ht1_ge, ↓reduceIte]
          have hfalse :
              ((seq (t - 2)).isLex && (seq (t - 1)).isLex &&
                decide ((seq (t - 2)).doc = (seq t).doc) &&
                decide ((seq (t - 1)).doc = (seq t).doc)) = false := by
            cases hl2 : (seq (t - 2)).isLex <;> cases hl1 : (seq (t - 1)).isLex
            · simp
            · simp
            · simp
            · by_cases hd2 : (seq (t - 2)).doc = (seq t).doc <;>
                by_cases hd1 : (seq (t - 1)).doc = (seq t).doc
              · exact absurd ⟨ht2_ge, hl1, hl2, hd1, hd2⟩ hcond
              · simp [hd1]
              · simp [hd2]
              · simp [hd2]
          simp [hfalse]
        · simp [ht2_ge]
    rw [h1, h2, h3]
  · simp only [hlt]
    unfold typedOrderEligible
    simp [hlt, top2Of, mergeTop2, top2ToList]

/-- **Multi-Step `prefill(P) + n * decode_step` Equivalence for Document-Aware Typed Pointer (`§VII.4`, B2):** -/
theorem typedSuffixPtr_prefill_then_decode_exact (seq : ℕ → LexToken) (P : ℕ) :
    ∀ n : ℕ,
      typedSuffixPtrDecodeState seq (typedSuffixPtrPrefill seq P) P n =
        typedSuffixPtrPrefill seq (P + n) ∧
      (∀ s < n,
        (typedSuffixPtrDecodeStep
          (typedSuffixPtrDecodeState seq (typedSuffixPtrPrefill seq P) P s)
          (seq (P + s))).2 = typedSuffixSpec seq (P + s)) := by
  have hst : ∀ n : ℕ,
      typedSuffixPtrDecodeState seq (typedSuffixPtrPrefill seq P) P n =
        typedSuffixPtrPrefill seq (P + n) := by
    intro n
    induction n with
    | zero => simp [typedSuffixPtrDecodeState]
    | succ n ih =>
      simp only [typedSuffixPtrDecodeState, ih]
      have heq : P + (n + 1) = (P + n) + 1 := by omega
      rw [heq, typedSuffixPtrPrefill]
  intro n
  refine ⟨hst n, fun s _ => ?_⟩
  rw [hst s]
  exact typedSuffixPtrDecode_eq_typedSuffixSpec seq (P + s)

/-- **Kernel-Verified Packed-Document Isolation Witness (`§VII.4`, B2):**
On `[(tok=7, doc=0), (tok=9, doc=0), (tok=7, doc=1)]` at `t = 2`, the global single-stream
pointer returns `(some ⟨1, 1⟩, none)`, whereas `typedSuffixPtrDecodeStep` (= `typedSuffixSpec`)
blocks the cross-document successor and returns `(none, none)`. -/
theorem typedSuffixPtr_crossDoc_blocked_witness :
    let seq : ℕ → LexToken := fun i =>
      match i with
      | 0 => ⟨7, true, 0⟩
      | 1 => ⟨9, true, 0⟩
      | _ => ⟨7, true, 1⟩
    (suffixPtrDecodeStep (suffixPtrPrefill (fun i => (seq i).tok) 2) (seq 2).tok).2 =
      (some ⟨1, 1⟩, none) ∧
    (typedSuffixPtrDecodeStep (typedSuffixPtrPrefill seq 2) (seq 2)).2 = (none, none) ∧
    typedSuffixSpec seq 2 = (none, none) := by
  intro seq
  refine ⟨?_, ?_, ?_⟩
  · rw [suffixPtrDecode_eq_suffixBackoffSpec]; decide
  · rw [typedSuffixPtrDecode_eq_typedSuffixSpec]; decide
  · decide

/-!
## §VII.5 Streaming Low-Rank Secant Page Cache & Certified Lazy Top-1 Decode Preservation
-/

/-- Member set of frozen sequential page `p` of fixed page size `m`:
`{p * m, p * m + 1, ..., p * m + m - 1}`. -/
def frozenPageMembers (m p : ℕ) : Finset ℕ :=
  (Finset.range m).image (fun r => p * m + r)

/-- Member set of the trailing streaming open page at prefix length `t` with page size `m`:
`{(t / m) * m, ..., t - 1}` (cardinality `t % m < m`, empty when `m ∣ t`). -/
def openPageMembers (m t : ℕ) : Finset ℕ :=
  (Finset.range (t % m)).image (fun r => (t / m) * m + r)

/-- Active streaming page IDs partitioning `Finset.range t` for page size `m`:
`0 .. t / m - 1` (frozen completed pages) plus `t / m` whenever `t % m ≠ 0` (open buffer). -/
def streamingPageIds (m t : ℕ) : Finset ℕ :=
  if t % m = 0 then Finset.range (t / m) else Finset.range (t / m + 1)

/-- Member set of streaming page `p` at prefix length `t` (`m > 0`). -/
def streamingPageMembers (m t p : ℕ) : Finset ℕ :=
  (Finset.range t).filter (fun i => i / m = p)

/-- Streaming `SemanticPage` for page ID `p` at prefix length `t`. -/
noncomputable def streamingPageOf {dK dV : ℕ} (m t : ℕ)
    (ω : ℕ → ℝ) (k : ℕ → Fin dK → ℝ) (v : ℕ → Fin dV → ℝ) (p : ℕ) :
    SemanticPage ℕ dK dV :=
  buildPageOf (streamingPageMembers m t p) ω k v

/-- Exact cardinality of every frozen page (`m` records). -/
theorem frozenPageMembers_card (m p : ℕ) : (frozenPageMembers m p).card = m := by
  unfold frozenPageMembers
  rw [Finset.card_image_of_injective _ (fun a b h => by omega), Finset.card_range]

/-- Exact cardinality of the streaming open buffer (`t % m < m` records). -/
theorem openPageMembers_card {m : ℕ} (hm : 0 < m) (t : ℕ) :
    (openPageMembers m t).card = t % m ∧ (openPageMembers m t).card < m := by
  unfold openPageMembers
  rw [Finset.card_image_of_injective _ (fun a b h => by omega), Finset.card_range]
  exact ⟨rfl, Nat.mod_lt t hm⟩

/-- Every frozen page `p < t / m` equals `frozenPageMembers m p` (independent of `t`). -/
theorem streamingPageMembers_frozen_eq {m t p : ℕ} (hm : 0 < m) (hp : p < t / m) :
    streamingPageMembers m t p = frozenPageMembers m p := by
  ext i
  simp only [streamingPageMembers, frozenPageMembers, Finset.mem_filter, Finset.mem_range,
    Finset.mem_image]
  constructor
  · rintro ⟨_, hdiv⟩
    refine ⟨i % m, Nat.mod_lt i hm, ?_⟩
    have hdm := Nat.div_add_mod i m
    rw [hdiv] at hdm
    linarith
  · rintro ⟨r, hr, rfl⟩
    have hlt : p * m + r < t := by
      have h1 : m * (p + 1) ≤ m * (t / m) := Nat.mul_le_mul_left m (by omega)
      have h2 := Nat.div_add_mod t m
      have h3 : p * m + m = m * (p + 1) := by ring
      omega
    have hdiv : (p * m + r) / m = p := by
      rw [Nat.mul_comm p m, Nat.mul_add_div hm, Nat.div_eq_of_lt hr, add_zero]
    exact ⟨hlt, hdiv⟩

/-- The trailing streaming open page `p = t / m` equals `openPageMembers m t`. -/
theorem streamingPageMembers_open_eq {m : ℕ} (hm : 0 < m) (t : ℕ) :
    streamingPageMembers m t (t / m) = openPageMembers m t := by
  ext i
  simp only [streamingPageMembers, openPageMembers, Finset.mem_filter, Finset.mem_range,
    Finset.mem_image]
  constructor
  · rintro ⟨hit, hdiv⟩
    have hdm_i := Nat.div_add_mod i m
    have hdm_t := Nat.div_add_mod t m
    rw [hdiv] at hdm_i
    refine ⟨i % m, ?_, ?_⟩
    · nlinarith
    · nlinarith
  · rintro ⟨r, hr, rfl⟩
    have hdm_t := Nat.div_add_mod t m
    have hdiv : (t / m * m + r) / m = t / m := by
      rw [Nat.mul_comm (t / m) m, Nat.mul_add_div hm,
        Nat.div_eq_of_lt (lt_trans hr (Nat.mod_lt t hm)), add_zero]
    exact ⟨by nlinarith, hdiv⟩

/-- **Streaming Page Cache Step & Boundary-Freeze Transitions (`streamingPage_step_update`, `§VII.5`):**
Appending token `t` to a streaming page cache of page size `m > 0`:
1. If `t % m + 1 < m` (interior open-page append): frozen count `(t + 1) / m = t / m` is
   unchanged, every frozen page `p < t / m` is unchanged, and
   `openPageMembers m (t + 1) = insert t (openPageMembers m t)`.
2. If `t % m + 1 = m` (page-freeze boundary): the open page completes to
   `insert t (openPageMembers m t) = frozenPageMembers m (t / m)` (frozen once as page `t / m`,
   `(t + 1) / m = t / m + 1`), all earlier frozen pages are unchanged, and the new open buffer
   resets to `openPageMembers m (t + 1) = ∅`. -/
theorem streamingPage_step_update {m : ℕ} (hm : 0 < m) (t : ℕ) :
    (t % m + 1 < m →
      (t + 1) / m = t / m ∧
      openPageMembers m (t + 1) = insert t (openPageMembers m t)) ∧
    (t % m + 1 = m →
      (t + 1) / m = t / m + 1 ∧
      insert t (openPageMembers m t) = frozenPageMembers m (t / m) ∧
      openPageMembers m (t + 1) = ∅) := by
  have hdm := Nat.div_add_mod t m
  have hdiv_mod_succ :
      (t % m + 1 < m → (t + 1) / m = t / m ∧ (t + 1) % m = t % m + 1) ∧
      (t % m + 1 = m → (t + 1) / m = t / m + 1 ∧ (t + 1) % m = 0) := by
    constructor
    · intro hlt
      have h1 : t + 1 = m * (t / m) + (t % m + 1) := by omega
      have hd : (t + 1) / m = t / m := by
        rw [h1, Nat.mul_add_div hm, Nat.div_eq_of_lt hlt, add_zero]
      have hrm : (t + 1) % m = t % m + 1 := by
        rw [h1, Nat.mul_add_mod, Nat.mod_eq_of_lt hlt]
      exact ⟨hd, hrm⟩
    · intro heq
      have h1 : t + 1 = m * (t / m + 1) + 0 := by nlinarith
      have hd : (t + 1) / m = t / m + 1 := by
        rw [h1, Nat.mul_add_div hm]; simp
      have hrm : (t + 1) % m = 0 := by
        rw [h1, Nat.mul_add_mod]; simp
      exact ⟨hd, hrm⟩
  constructor
  · intro hlt
    obtain ⟨hd, hrm⟩ := hdiv_mod_succ.1 hlt
    refine ⟨hd, ?_⟩
    ext i
    simp only [openPageMembers, hd, hrm, Finset.mem_image, Finset.mem_range, Finset.mem_insert]
    constructor
    · rintro ⟨r, hr, rfl⟩
      by_cases hreq : r = t % m
      · subst hreq; exact Or.inl (by nlinarith)
      · exact Or.inr ⟨r, by omega, rfl⟩
    · rintro (hi_eq | ⟨r, hr, rfl⟩)
      · exact ⟨t % m, by omega, by rw [hi_eq]; linarith⟩
      · exact ⟨r, by omega, rfl⟩
  · intro heq
    obtain ⟨hd, hrm⟩ := hdiv_mod_succ.2 heq
    refine ⟨hd, ?_, ?_⟩
    · ext i
      simp only [openPageMembers, frozenPageMembers, Finset.mem_insert, Finset.mem_image,
        Finset.mem_range]
      constructor
      · rintro (hi_eq | ⟨r, hr, rfl⟩)
        · exact ⟨t % m, by omega, by rw [hi_eq]; linarith⟩
        · exact ⟨r, by omega, rfl⟩
      · rintro ⟨r, hr, rfl⟩
        by_cases hreq : r = t % m
        · subst hreq; exact Or.inl (by nlinarith)
        · exact Or.inr ⟨r, by omega, rfl⟩
    · simp [openPageMembers, hrm]

/-- **Frozen Page Mathematical Invariance (`streamingPage_frozen_immutable`, `§VII.5`, A4):**
Once page `p` is frozen (`(p + 1) * m ≤ t₁ ≤ t₂`), for fixed source streams `(ω, k, v)`, its
`SemanticPage` summary `(W, kBar, vSum, ballRadius, kLo, kHi)` AND its exact first-order
covariance `pageCovRect` are mathematically invariant across ALL future decode steps `t₂ ≥ t₁`,
justifying build-once frozen-page memoization in stateful streaming caches. -/
theorem streamingPage_frozen_immutable {dK dV : ℕ} {m t₁ t₂ p : ℕ}
    (hm : 0 < m) (hfrz : (p + 1) * m ≤ t₁) (hle : t₁ ≤ t₂)
    (ω : ℕ → ℝ) (k : ℕ → Fin dK → ℝ) (v : ℕ → Fin dV → ℝ) :
    streamingPageOf m t₂ ω k v p = streamingPageOf m t₁ ω k v p ∧
    streamingPageOf m t₁ ω k v p = buildPageOf (frozenPageMembers m p) ω k v ∧
    pageCovRect (streamingPageOf m t₂ ω k v p) ω k v =
      pageCovRect (streamingPageOf m t₁ ω k v p) ω k v := by
  have hp1 : p < t₁ / m := by
    have hdm := Nat.div_add_mod t₁ m
    have hmod := Nat.mod_lt t₁ hm
    nlinarith
  have hp2 : p < t₂ / m := lt_of_lt_of_le hp1 (Nat.div_le_div_right hle)
  have h1 : streamingPageOf m t₁ ω k v p = buildPageOf (frozenPageMembers m p) ω k v := by
    unfold streamingPageOf
    rw [streamingPageMembers_frozen_eq hm hp1]
  have h2 : streamingPageOf m t₂ ω k v p = buildPageOf (frozenPageMembers m p) ω k v := by
    unfold streamingPageOf
    rw [streamingPageMembers_frozen_eq hm hp2]
  have heq : streamingPageOf m t₂ ω k v p = streamingPageOf m t₁ ω k v p := h2.trans h1.symm
  exact ⟨heq, h1, by rw [heq]⟩

/-- **Exact Streaming Page Partition Validity (`streamingPage_partition_exact`, `§VII.5`):**
For EVERY prefix length `t : ℕ`, positive page size `m > 0`, and strictly positive priors on
`0 .. t - 1`, the streaming frozen + open pages form a valid disjoint `Chord.PagePartition`
covering `Finset.range t` identically. -/
theorem streamingPage_partition_exact {dK dV : ℕ} {m : ℕ} (hm : 0 < m) (t : ℕ)
    {ω : ℕ → ℝ} {k : ℕ → Fin dK → ℝ} {v : ℕ → Fin dV → ℝ}
    (hω : ∀ i < t, 0 < ω i) :
    PagePartition (Finset.range t) (streamingPageIds m t)
      (streamingPageOf m t ω k v) ω k v := by
  refine ⟨?_, ?_, ?_⟩
  · intro p hp
    unfold streamingPageOf
    refine buildPageOf_valid ?_ ?_
    · refine ⟨p * m, ?_⟩
      simp only [streamingPageMembers, Finset.mem_filter, Finset.mem_range]
      have hdm := Nat.div_add_mod t m
      have hplt : p * m < t := by
        unfold streamingPageIds at hp
        by_cases hmod : t % m = 0
        · simp only [hmod, ↓reduceIte, Finset.mem_range] at hp
          have h1 : (p + 1) * m ≤ (t / m) * m := Nat.mul_le_mul_right m (by omega)
          nlinarith
        · simp only [hmod, ↓reduceIte, Finset.mem_range] at hp
          have hle : p ≤ t / m := by omega
          have h1 : p * m ≤ (t / m) * m := Nat.mul_le_mul_right m hle
          have hmod_pos : 0 < t % m := by omega
          nlinarith
      exact ⟨hplt, Nat.mul_div_cancel p hm⟩
    · intro i hi
      simp only [streamingPageMembers, Finset.mem_filter, Finset.mem_range] at hi
      exact hω i hi.1
  · intro p₁ _ p₂ _ hne
    rw [Function.onFun, Finset.disjoint_left]
    intro i hi₁ hi₂
    simp only [streamingPageOf, buildPageOf, streamingPageMembers, Finset.mem_filter,
      Finset.mem_range] at hi₁ hi₂
    exact hne (hi₁.2.symm.trans hi₂.2)
  · ext i
    simp only [Finset.mem_biUnion, Finset.mem_range, streamingPageOf, buildPageOf,
      streamingPageMembers, Finset.mem_filter]
    constructor
    · rintro ⟨_, _, hi, _⟩; exact hi
    · intro hit
      refine ⟨i / m, ?_, hit, rfl⟩
      unfold streamingPageIds
      have hdm_i := Nat.div_add_mod i m
      have hdm_t := Nat.div_add_mod t m
      have hmod_i := Nat.mod_lt i hm
      by_cases hmod : t % m = 0
      · simp only [hmod, ↓reduceIte, Finset.mem_range]
        by_contra hge
        have h1 : m * (t / m) ≤ m * (i / m) := Nat.mul_le_mul_left m (by omega)
        omega
      · simp only [hmod, ↓reduceIte, Finset.mem_range]
        have hle : i / m ≤ t / m := Nat.div_le_div_right (le_of_lt hit)
        omega

/-- **End-to-End Certified Lazy Secant Top-1 Decode Preservation
(`streaming_secant_lazy_top1_preserved`, `§VII.5`):**
At decode step `t` with streaming page cache `streamingPageIds m t` (`m > 0`), opening ANY
subset `opened ⊆ streamingPageIds m t` (in particular opening ONLY the trailing open buffer and
ZERO frozen pages!) and evaluating all remaining frozen pages via Part VI's compact rank-`r`
secant moments `(B c, Af c)` with certified error
`ε_r = (2 M_v E_sec + τ ‖q‖₂ E_{η,sec}) / Z_U`:
whenever the approximate greedy top-1 token `vStar` beats every competing token `b ≠ vStar` by
strictly more than the pulled-back pairwise fusion bound `min B₁(vStar, b) B₂(vStar, b)`, then
`vStar` is the **EXACT unique strict argmax** of the unapproximated dense-prefix logits! -/
theorem streaming_secant_lazy_top1_preserved {V dH dK dV dF r : ℕ}
    {m t : ℕ} (hm : 0 < m)
    {opened : Finset ℕ} (hsub : opened ⊆ streamingPageIds m t)
    {B : ℕ → Rect dV r} {Af : ℕ → Rect dK r} {η : ℕ → ℝ}
    {ω : ℕ → ℝ} {k : ℕ → Fin dK → ℝ} {v : ℕ → Fin dV → ℝ}
    {u τ M_v Δ_max L_max : ℝ} (q : Fin dK → ℝ)
    (W_in_h : Rect dF dH) (W_in_r : Rect dF dV) (b_in : Fin dF → ℝ)
    (W_out : Rect dH dF) (W_head : Rect V dH) (b_head : Fin V → ℝ)
    (σ : ℝ → ℝ) (h : Fin dH → ℝ) (L : Fin dF → ℝ) (vStar : Fin V)
    (hω : ∀ i < t, 0 < ω i) (hu : 0 < u) (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v)
    (hΔmax : 0 ≤ Δ_max) (hL_nn : ∀ j : Fin dF, 0 ≤ L j) (hL_max : 0 ≤ L_max)
    (hL_le : ∀ j : Fin dF, L j ≤ L_max)
    (hv : ∀ i < t, Real.sqrt (normSq (v i)) ≤ M_v)
    (hspec : ∀ c ∈ streamingPageIds m t \ opened,
      opNormRect (pageCovRect (streamingPageOf m t ω k v c) ω k v - B c * (Af c).transpose) ≤ η c)
    (hΔ_bound : ∀ c ∈ streamingPageIds m t \ opened,
      τ * Real.sqrt (normSq q) * (streamingPageOf m t ω k v c).ballRadius ≤ Δ_max)
    (hσ : ∀ (j : Fin dF) (x : ℝ),
      |x - fusionPreAct W_in_h W_in_r b_in h
          (secantLowRankPagedRetrieval (streamingPageIds m t) opened
            (streamingPageOf m t ω k v) B Af ω k v u τ q) j| ≤
        Real.sqrt (normSq (fun c => W_in_r j c)) *
          ((2 * M_v * pagedSecantTail (streamingPageIds m t) opened
              (streamingPageOf m t ω k v) τ q +
            τ * Real.sqrt (normSq q) * secantLowRankSpecTail (streamingPageIds m t) opened
              (streamingPageOf m t ω k v) η τ q) /
            secantPagedZ (streamingPageIds m t) opened (streamingPageOf m t ω k v) ω k u τ q) →
      |σ x - σ (fusionPreAct W_in_h W_in_r b_in h
          (secantLowRankPagedRetrieval (streamingPageIds m t) opened
            (streamingPageOf m t ω k v) B Af ω k v u τ q) j)| ≤
        L j * |x - fusionPreAct W_in_h W_in_r b_in h
          (secantLowRankPagedRetrieval (streamingPageIds m t) opened
            (streamingPageOf m t ω k v) B Af ω k v u τ q) j|)
    (hmargin : ∀ b : Fin V, b ≠ vStar →
      let wDiff : Fin dH → ℝ := fun i => W_head vStar i - W_head b i
      let u_pb : Fin dF → ℝ := W_out.transpose.mulVec wDiff
      let ε_r :=
        (2 * M_v * pagedSecantTail (streamingPageIds m t) opened
            (streamingPageOf m t ω k v) τ q +
          τ * Real.sqrt (normSq q) * secantLowRankSpecTail (streamingPageIds m t) opened
            (streamingPageOf m t ω k v) η τ q) /
          secantPagedZ (streamingPageIds m t) opened (streamingPageOf m t ω k v) ω k u τ q
      let zTilde := lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h
        (secantLowRankPagedRetrieval (streamingPageIds m t) opened
          (streamingPageOf m t ω k v) B Af ω k v u τ q))
      min ((∑ j : Fin dF, |u_pb j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r)
          (Real.sqrt (normSq (fun j => u_pb j * L j)) * opNormRect W_in_r * ε_r) <
        zTilde vStar - zTilde b) :
    ∀ b : Fin V, b ≠ vStar →
      lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h
        (visibleDenseRetrieval (Finset.range t) u ω (fun i => τ * vecDot q (k i)) v)) b <
      lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h
        (visibleDenseRetrieval (Finset.range t) u ω (fun i => τ * vecDot q (k i)) v)) vStar := by
  have hpart := streamingPage_partition_exact hm t hω (k := k) (v := v)
  have hv_mem : ∀ i ∈ Finset.range t, Real.sqrt (normSq (v i)) ≤ M_v :=
    fun i hi => hv i (Finset.mem_range.mp hi)
  have hsec := paged_secantLowRank_retrieval_cert q hpart hsub hu hτ hMv hΔmax
    hv_mem hspec hΔ_bound
  set rExact := visibleDenseRetrieval (Finset.range t) u ω (fun i => τ * vecDot q (k i)) v
  set rTilde := secantLowRankPagedRetrieval (streamingPageIds m t) opened
    (streamingPageOf m t ω k v) B Af ω k v u τ q
  set ε_r :=
    (2 * M_v * pagedSecantTail (streamingPageIds m t) opened
        (streamingPageOf m t ω k v) τ q +
      τ * Real.sqrt (normSq q) * secantLowRankSpecTail (streamingPageIds m t) opened
        (streamingPageOf m t ω k v) η τ q) /
      secantPagedZ (streamingPageIds m t) opened (streamingPageOf m t ω k v) ω k u τ q
  have hr_le : Real.sqrt (normSq (vecSub rExact rTilde)) ≤ ε_r := by
    rw [normSq_vecSub_comm]
    exact hsec.2.2.2.2.1
  have hε_nn : 0 ≤ ε_r := (Real.sqrt_nonneg _).trans hr_le
  set z := lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h rExact)
  set zTilde := lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h rTilde)
  let ε_pair : Fin V → ℝ := fun b =>
    let wDiff : Fin dH → ℝ := fun i => W_head vStar i - W_head b i
    let u_pb : Fin dF → ℝ := W_out.transpose.mulVec wDiff
    min ((∑ j : Fin dF, |u_pb j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r)
        (Real.sqrt (normSq (fun j => u_pb j * L j)) * opNormRect W_in_r * ε_r)
  refine output_logit_top1_preserved z zTilde vStar ε_pair ?_ ?_
  · intro b _
    have hpb := pulledBack_fusion_logit_pair_cert W_in_h W_in_r b_in W_out W_head b_head
      σ h rExact rTilde vStar b ε_r L_max L hε_nn hL_nn hL_max hL_le hr_le hσ
    exact le_min hpb.2.2.1 hpb.2.2.2.1
  · intro b hb
    exact hmargin b hb

/-! ### Box-Free Ball-Only Symmetric Secant Retrieval & Certified Top-1 Preservation (B4) -/

/-- Construct a box-free canonical `SemanticPage` from `(members, W, kBar, vSum, ballRadius)`
alone (ignoring original `kLo, kHi` completely by deriving the circumscribing cube
`[kBar - R, kBar + R]`). -/
def ballOnlyPage {ι : Type*} {dK dV : ℕ} (p : SemanticPage ι dK dV) : SemanticPage ι dK dV :=
  ⟨p.members, p.W, p.kBar, p.vSum, p.ballRadius,
   fun r => p.kBar r - p.ballRadius, fun r => p.kBar r + p.ballRadius⟩

/-- Symmetric ball-only secant score radius `Δ_c = τ ‖q‖₂ R_c`. -/
noncomputable def pageBallDelta {ι : Type*} {dK dV : ℕ} (τ : ℝ) (q : Fin dK → ℝ)
    (p : SemanticPage ι dK dV) : ℝ :=
  τ * Real.sqrt (normSq q) * p.ballRadius

/-- Box-free symmetric ball-only secant upper denominator `Z_{U,ball}` (zero reads of `kLo, kHi`). -/
noncomputable def ballSecantPagedZ {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (u τ : ℝ) (q : Fin dK → ℝ) : ℝ :=
  u + (∑ c ∈ opened, ∑ j ∈ (pageOf c).members, ω j * Real.exp (τ * vecDot q (k j))) +
    ∑ c ∈ pages \ opened,
      pageSecantZ (pageOf c)
        (pageCentroidScore τ q (pageOf c) - pageBallDelta τ q (pageOf c))
        (pageCentroidScore τ q (pageOf c) + pageBallDelta τ q (pageOf c)) τ q

/-- Box-free symmetric ball-only low-rank secant retrieval `y_{U,ball}^{(r)}(opened)`:
depends ONLY on Part IV's box-free tuple `(W_c, kBar_c, V_c, R_c, B_c, Af_c)` (`643` scalars/page
and `640` MACs/page at `r = 4, dK = dV = 64`), with ZERO reads of `kLo` or `kHi`. -/
noncomputable def ballSecantLowRankPagedRetrieval {ι P : Type*} [DecidableEq P] {dK dV r : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (B : P → Rect dV r) (Af : P → Rect dK r)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ)
    (u τ : ℝ) (q : Fin dK → ℝ) : Fin dV → ℝ :=
  let ZU := ballSecantPagedZ pages opened pageOf ω k u τ q
  fun j =>
    ((∑ c ∈ opened, pageExactValueContrib (pageOf c) τ q ω k v j) +
      ∑ c ∈ pages \ opened,
        pageSecantLowRankApprox (pageOf c) (B c) (Af c)
          (pageCentroidScore τ q (pageOf c) - pageBallDelta τ q (pageOf c))
          (pageCentroidScore τ q (pageOf c) + pageBallDelta τ q (pageOf c)) τ q j) / ZU

/-- Box-free symmetric ball-only secant spectral tail `E_{η,ball}`. -/
noncomputable def ballSecantLowRankSpecTail {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (pages opened : Finset P) (pageOf : P → SemanticPage ι dK dV)
    (η : P → ℝ) (τ : ℝ) (q : Fin dK → ℝ) : ℝ :=
  ∑ c ∈ pages \ opened,
    secantSlope
      (pageCentroidScore τ q (pageOf c) - pageBallDelta τ q (pageOf c))
      (pageCentroidScore τ q (pageOf c) + pageBallDelta τ q (pageOf c)) * η c

/-- **Exact Box-Corner Independence of Ball-Only Secant Retrieval (`§VII.5`, B4):**
Arbitrary changes to `(kLo, kHi)` on every page leave `ballSecantPagedZ`,
`ballSecantLowRankPagedRetrieval`, `lowRankPagedCoshTail`, and `ballSecantLowRankSpecTail`
identically unchanged (matching Part IV's box-free `643`-scalar tuple and `640`-MAC cost). -/
theorem ballSecant_indep_of_box {ι P : Type*} [DecidableEq P] {dK dV r : ℕ}
    (pages opened : Finset P) (pageOf₁ pageOf₂ : P → SemanticPage ι dK dV)
    (B : P → Rect dV r) (Af : P → Rect dK r) (η : P → ℝ)
    (ω : ι → ℝ) (k : ι → Fin dK → ℝ) (v : ι → Fin dV → ℝ)
    (u τ : ℝ) (q : Fin dK → ℝ)
    (hsub : opened ⊆ pages)
    (heq : ∀ c ∈ pages,
      (pageOf₁ c).members = (pageOf₂ c).members ∧
      (pageOf₁ c).W = (pageOf₂ c).W ∧
      (pageOf₁ c).kBar = (pageOf₂ c).kBar ∧
      (pageOf₁ c).vSum = (pageOf₂ c).vSum ∧
      (pageOf₁ c).ballRadius = (pageOf₂ c).ballRadius) :
    ballSecantPagedZ pages opened pageOf₁ ω k u τ q =
      ballSecantPagedZ pages opened pageOf₂ ω k u τ q ∧
    ballSecantLowRankPagedRetrieval pages opened pageOf₁ B Af ω k v u τ q =
      ballSecantLowRankPagedRetrieval pages opened pageOf₂ B Af ω k v u τ q ∧
    lowRankPagedCoshTail pages opened pageOf₁ τ q =
      lowRankPagedCoshTail pages opened pageOf₂ τ q ∧
    ballSecantLowRankSpecTail pages opened pageOf₁ η τ q =
      ballSecantLowRankSpecTail pages opened pageOf₂ η τ q := by
  have hZ : ballSecantPagedZ pages opened pageOf₁ ω k u τ q =
      ballSecantPagedZ pages opened pageOf₂ ω k u τ q := by
    unfold ballSecantPagedZ
    congr 1
    · congr 1
      refine Finset.sum_congr rfl fun c hc => ?_
      rw [(heq c (hsub hc)).1]
    · refine Finset.sum_congr rfl fun c hc => ?_
      have h := heq c (Finset.sdiff_subset hc)
      unfold pageSecantZ pageCentroidScore pageBallDelta
      rw [h.2.1, h.2.2.1, h.2.2.2.2]
  have hR : ballSecantLowRankPagedRetrieval pages opened pageOf₁ B Af ω k v u τ q =
      ballSecantLowRankPagedRetrieval pages opened pageOf₂ B Af ω k v u τ q := by
    funext j
    unfold ballSecantLowRankPagedRetrieval
    rw [hZ]
    congr 1
    congr 1
    · refine Finset.sum_congr rfl fun c hc => ?_
      unfold pageExactValueContrib
      rw [(heq c (hsub hc)).1]
    · refine Finset.sum_congr rfl fun c hc => ?_
      have h := heq c (Finset.sdiff_subset hc)
      unfold pageSecantLowRankApprox pageCentroidScore pageBallDelta
      rw [h.2.2.1, h.2.2.2.1, h.2.2.2.2]
  have hC : lowRankPagedCoshTail pages opened pageOf₁ τ q =
      lowRankPagedCoshTail pages opened pageOf₂ τ q := by
    unfold lowRankPagedCoshTail
    refine Finset.sum_congr rfl fun c hc => ?_
    have h := heq c (Finset.sdiff_subset hc)
    unfold pageCentroidScore
    rw [h.2.1, h.2.2.1, h.2.2.2.2]
  have hS : ballSecantLowRankSpecTail pages opened pageOf₁ η τ q =
      ballSecantLowRankSpecTail pages opened pageOf₂ η τ q := by
    unfold ballSecantLowRankSpecTail
    refine Finset.sum_congr rfl fun c hc => ?_
    have h := heq c (Finset.sdiff_subset hc)
    unfold pageCentroidScore pageBallDelta
    rw [h.2.2.1, h.2.2.2.2]
  exact ⟨hZ, hR, hC, hS⟩

private theorem pageScore_ballOnlyPage {ι : Type*} {dK dV : ℕ}
    {p : SemanticPage ι dK dV} {τ : ℝ} (hτ : 0 ≤ τ) (hR : 0 ≤ p.ballRadius) (q : Fin dK → ℝ) :
    pageScoreLo τ q (ballOnlyPage p) = pageCentroidScore τ q p - pageBallDelta τ q p ∧
    pageScoreHi τ q (ballOnlyPage p) = pageCentroidScore τ q p + pageBallDelta τ q p := by
  have hl2_le_l1 : Real.sqrt (normSq q) ≤ ∑ r : Fin dK, |q r| := by
    have hsq_le : normSq q ≤ (∑ r : Fin dK, |q r|) ^ 2 := by
      unfold normSq
      have h1 : ∀ r : Fin dK, (q r) ^ 2 ≤ |q r| * (∑ s : Fin dK, |q s|) := fun r => by
        have hle : |q r| ≤ ∑ s : Fin dK, |q s| :=
          Finset.single_le_sum (fun s _ => abs_nonneg (q s)) (Finset.mem_univ r)
        calc (q r) ^ 2 = |q r| * |q r| := by rw [← sq, sq_abs]
          _ ≤ |q r| * ∑ s : Fin dK, |q s| := mul_le_mul_of_nonneg_left hle (abs_nonneg _)
      calc ∑ r : Fin dK, (q r) ^ 2
          ≤ ∑ r : Fin dK, |q r| * (∑ s : Fin dK, |q s|) := Finset.sum_le_sum fun r _ => h1 r
        _ = (∑ r : Fin dK, |q r|) ^ 2 := by rw [← Finset.sum_mul, sq]
    exact Real.sqrt_le_iff.mpr ⟨Finset.sum_nonneg (fun r _ => abs_nonneg _), hsq_le⟩
  have hbox_lo : pageBoxLo τ q (ballOnlyPage p) =
      pageCentroidScore τ q p - τ * (∑ r : Fin dK, |q r|) * p.ballRadius := by
    unfold pageBoxLo ballOnlyPage pageCentroidScore vecDot
    have hpt : ∀ r : Fin dK,
        (if 0 ≤ q r then q r * (p.kBar r - p.ballRadius) else q r * (p.kBar r + p.ballRadius)) =
          q r * p.kBar r - |q r| * p.ballRadius := by
      intro r
      by_cases hq : 0 ≤ q r
      · simp only [hq, ↓reduceIte, abs_of_nonneg hq]; ring
      · simp only [hq, ↓reduceIte, abs_of_neg (lt_of_not_ge hq)]; ring
    simp_rw [hpt, Finset.sum_sub_distrib, ← Finset.sum_mul]
    ring
  have hbox_hi : pageBoxHi τ q (ballOnlyPage p) =
      pageCentroidScore τ q p + τ * (∑ r : Fin dK, |q r|) * p.ballRadius := by
    unfold pageBoxHi ballOnlyPage pageCentroidScore vecDot
    have hpt : ∀ r : Fin dK,
        (if 0 ≤ q r then q r * (p.kBar r + p.ballRadius) else q r * (p.kBar r - p.ballRadius)) =
          q r * p.kBar r + |q r| * p.ballRadius := by
      intro r
      by_cases hq : 0 ≤ q r
      · simp only [hq, ↓reduceIte, abs_of_nonneg hq]; ring
      · simp only [hq, ↓reduceIte, abs_of_neg (lt_of_not_ge hq)]; ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.sum_mul]
    ring
  have hmul_le : pageBallDelta τ q p ≤ τ * (∑ r : Fin dK, |q r|) * p.ballRadius := by
    unfold pageBallDelta
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hl2_le_l1 hτ) hR
  constructor
  · unfold pageScoreLo
    rw [hbox_lo]
    change max (pageCentroidScore τ q p - τ * (∑ r : Fin dK, |q r|) * p.ballRadius)
      (pageCentroidScore τ q p - pageBallDelta τ q p) =
      pageCentroidScore τ q p - pageBallDelta τ q p
    exact max_eq_right (by linarith)
  · unfold pageScoreHi
    rw [hbox_hi]
    change min (pageCentroidScore τ q p + τ * (∑ r : Fin dK, |q r|) * p.ballRadius)
      (pageCentroidScore τ q p + pageBallDelta τ q p) =
      pageCentroidScore τ q p + pageBallDelta τ q p
    exact min_eq_right (by linarith)

private theorem ballOnlyPage_valid {ι : Type*} {dK dV : ℕ}
    {p : SemanticPage ι dK dV} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    (hp : PageValid p ω k v) : PageValid (ballOnlyPage p) ω k v := by
  refine ⟨hp.prior_pos, hp.W_eq, hp.W_pos, hp.kBar_eq, hp.vSum_eq, hp.R_nonneg, hp.ball_cover, ?_⟩
  intro j hj r
  have hsq : (k j r - p.kBar r) ^ 2 ≤ p.ballRadius ^ 2 := by
    have hterm : (k j r - p.kBar r) ^ 2 ≤ normSq (vecSub (k j) p.kBar) := by
      unfold normSq vecSub
      exact Finset.single_le_sum (f := fun s : Fin dK => (k j s - p.kBar s) ^ 2)
        (fun s _ => sq_nonneg _) (Finset.mem_univ r)
    exact hterm.trans (hp.ball_cover j hj)
  have habs : |k j r - p.kBar r| ≤ p.ballRadius := by
    have h1 := Real.sqrt_le_sqrt hsq
    rw [Real.sqrt_sq_eq_abs, Real.sqrt_sq hp.R_nonneg] at h1
    exact h1
  exact ⟨by change p.kBar r - p.ballRadius ≤ k j r; linarith [(abs_le.mp habs).1],
         by change k j r ≤ p.kBar r + p.ballRadius; linarith [(abs_le.mp habs).2]⟩

/-- **Box-Free Ball-Only Secant Low-Rank Retrieval Certificate
(`paged_ballSecantLowRank_retrieval_cert`, `§VII.5`, B4):**
Certifies the box-free symmetric ball-only secant retrieval (`ballSecantLowRankPagedRetrieval`,
using zero `kLo`/`kHi` metadata and `640` MACs/page at `r = 4, dK = dV = 64`):
`‖y_{U,ball}^{(r)}(opened) - y_dense‖₂ ≤ (2 M_v E_cosh + τ ‖q‖₂ E_{η,ball}) / Z_{U,ball}`
with `0 ≤ E_cosh / Z_{U,ball} ≤ 1 - 1 / Real.cosh Δ_max < 1`. -/
theorem paged_ballSecantLowRank_retrieval_cert {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV r : ℕ} {Rset : Finset ι} {pages opened : Finset P}
    {pageOf : P → SemanticPage ι dK dV}
    {B : P → Rect dV r} {Af : P → Rect dK r} {η : P → ℝ}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {u τ M_v Δ_max : ℝ} (q : Fin dK → ℝ)
    (hpart : PagePartition Rset pages pageOf ω k v) (hsub : opened ⊆ pages)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v) (hΔmax : 0 ≤ Δ_max)
    (hv : ∀ i ∈ Rset, Real.sqrt (normSq (v i)) ≤ M_v)
    (hspec : ∀ c ∈ pages \ opened,
      opNormRect (pageCovRect (pageOf c) ω k v - B c * (Af c).transpose) ≤ η c)
    (hΔ_bound : ∀ c ∈ pages \ opened, τ * Real.sqrt (normSq q) * (pageOf c).ballRadius ≤ Δ_max) :
    0 < visibleDenseZ Rset u ω (fun i => τ * vecDot q (k i)) ∧
    visibleDenseZ Rset u ω (fun i => τ * vecDot q (k i)) ≤
      ballSecantPagedZ pages opened pageOf ω k u τ q ∧
    Real.sqrt (normSq (vecSub
      (ballSecantLowRankPagedRetrieval pages opened pageOf B Af ω k v u τ q)
      (visibleDenseRetrieval Rset u ω (fun i => τ * vecDot q (k i)) v))) ≤
      (2 * M_v * lowRankPagedCoshTail pages opened pageOf τ q +
        τ * Real.sqrt (normSq q) * ballSecantLowRankSpecTail pages opened pageOf η τ q) /
        ballSecantPagedZ pages opened pageOf ω k u τ q ∧
    lowRankPagedCoshTail pages opened pageOf τ q /
        ballSecantPagedZ pages opened pageOf ω k u τ q ≤
      1 - 1 / Real.cosh Δ_max := by
  let pageBall : P → SemanticPage ι dK dV := fun c => ballOnlyPage (pageOf c)
  have hpart_b : PagePartition Rset pages pageBall ω k v :=
    ⟨fun c hc => ballOnlyPage_valid (hpart.valid c hc), hpart.disjoint, hpart.cover⟩
  have hspec_b : ∀ c ∈ pages \ opened,
      opNormRect (pageCovRect (pageBall c) ω k v - B c * (Af c).transpose) ≤ η c :=
    fun c hc => hspec c hc
  have hcert := paged_secantLowRank_retrieval_cert q hpart_b hsub hu hτ hMv hΔmax
    hv hspec_b hΔ_bound
  have hZ_eq : secantPagedZ pages opened pageBall ω k u τ q =
      ballSecantPagedZ pages opened pageOf ω k u τ q := by
    unfold secantPagedZ ballSecantPagedZ
    congr 1
    refine Finset.sum_congr rfl fun c hc => ?_
    have hval := hpart.valid c (Finset.sdiff_subset hc)
    have ⟨hlo, hhi⟩ := pageScore_ballOnlyPage hτ hval.R_nonneg q
    unfold pageSecantZ
    rw [hlo, hhi]
    rfl
  have hR_eq : secantLowRankPagedRetrieval pages opened pageBall B Af ω k v u τ q =
      ballSecantLowRankPagedRetrieval pages opened pageOf B Af ω k v u τ q := by
    funext j
    unfold secantLowRankPagedRetrieval ballSecantLowRankPagedRetrieval
    rw [hZ_eq]
    congr 1
    congr 1
    refine Finset.sum_congr rfl fun c hc => ?_
    have hval := hpart.valid c (Finset.sdiff_subset hc)
    have ⟨hlo, hhi⟩ := pageScore_ballOnlyPage hτ hval.R_nonneg q
    unfold pageSecantLowRankApprox
    rw [hlo, hhi]
    rfl
  have hE_eq : pagedSecantTail pages opened pageBall τ q =
      lowRankPagedCoshTail pages opened pageOf τ q := by
    unfold pagedSecantTail lowRankPagedCoshTail
    refine Finset.sum_congr rfl fun c hc => ?_
    have hval := hpart.valid c (Finset.sdiff_subset hc)
    have ⟨hlo, hhi⟩ := pageScore_ballOnlyPage hτ hval.R_nonneg q
    rw [hlo, hhi]
    have hΔ_nn : 0 ≤ pageBallDelta τ q (pageOf c) :=
      mul_nonneg (mul_nonneg hτ (Real.sqrt_nonneg _)) hval.R_nonneg
    have hsym := (secantChord_symm_eq (m := pageCentroidScore τ q (pageOf c))
      (Δ := pageBallDelta τ q (pageOf c)) (s := pageCentroidScore τ q (pageOf c))
      hΔ_nn (by linarith) (by linarith)).1
    change (pageOf c).W *
        (secantChord (pageCentroidScore τ q (pageOf c) - pageBallDelta τ q (pageOf c))
            (pageCentroidScore τ q (pageOf c) + pageBallDelta τ q (pageOf c))
            (pageCentroidScore τ q (pageOf c)) -
          Real.exp (pageCentroidScore τ q (pageOf c))) = _
    rw [hsym, Real.cosh_eq]
    unfold pageBallDelta
    ring
  have hS_eq : secantLowRankSpecTail pages opened pageBall η τ q =
      ballSecantLowRankSpecTail pages opened pageOf η τ q := by
    unfold secantLowRankSpecTail ballSecantLowRankSpecTail
    refine Finset.sum_congr rfl fun c hc => ?_
    have hval := hpart.valid c (Finset.sdiff_subset hc)
    have ⟨hlo, hhi⟩ := pageScore_ballOnlyPage hτ hval.R_nonneg q
    rw [hlo, hhi]
  rw [hZ_eq, hR_eq, hE_eq, hS_eq] at hcert
  exact ⟨hcert.1, hcert.2.1, hcert.2.2.2.2.1, hcert.2.2.2.2.2⟩

/-- **Box-Free Ball-Only Certified Lazy Top-1 Decode Preservation
(`streaming_ballSecant_lazy_top1_preserved`, `§VII.5`, B4):**
End-to-end Top-1 greedy token preservation using strictly box-free ball-only secant retrieval
(`ballSecantLowRankPagedRetrieval`, `643` scalars/page and `640` MACs/page at `r = 4, 64×64`),
conditional on the pulled-back pairwise margin exceeding the certified error bound for `opened`. -/
theorem streaming_ballSecant_lazy_top1_preserved {V dH dK dV dF r : ℕ}
    {m t : ℕ} (hm : 0 < m)
    {opened : Finset ℕ} (hsub : opened ⊆ streamingPageIds m t)
    {B : ℕ → Rect dV r} {Af : ℕ → Rect dK r} {η : ℕ → ℝ}
    {ω : ℕ → ℝ} {k : ℕ → Fin dK → ℝ} {v : ℕ → Fin dV → ℝ}
    {u τ M_v Δ_max L_max : ℝ} (q : Fin dK → ℝ)
    (W_in_h : Rect dF dH) (W_in_r : Rect dF dV) (b_in : Fin dF → ℝ)
    (W_out : Rect dH dF) (W_head : Rect V dH) (b_head : Fin V → ℝ)
    (σ : ℝ → ℝ) (h : Fin dH → ℝ) (L : Fin dF → ℝ) (vStar : Fin V)
    (hω : ∀ i < t, 0 < ω i) (hu : 0 < u) (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v)
    (hΔmax : 0 ≤ Δ_max) (hL_nn : ∀ j : Fin dF, 0 ≤ L j) (hL_max : 0 ≤ L_max)
    (hL_le : ∀ j : Fin dF, L j ≤ L_max)
    (hv : ∀ i < t, Real.sqrt (normSq (v i)) ≤ M_v)
    (hspec : ∀ c ∈ streamingPageIds m t \ opened,
      opNormRect (pageCovRect (streamingPageOf m t ω k v c) ω k v - B c * (Af c).transpose) ≤ η c)
    (hΔ_bound : ∀ c ∈ streamingPageIds m t \ opened,
      τ * Real.sqrt (normSq q) * (streamingPageOf m t ω k v c).ballRadius ≤ Δ_max)
    (hσ : ∀ (j : Fin dF) (x : ℝ),
      |x - fusionPreAct W_in_h W_in_r b_in h
          (ballSecantLowRankPagedRetrieval (streamingPageIds m t) opened
            (streamingPageOf m t ω k v) B Af ω k v u τ q) j| ≤
        Real.sqrt (normSq (fun c => W_in_r j c)) *
          ((2 * M_v * lowRankPagedCoshTail (streamingPageIds m t) opened
              (streamingPageOf m t ω k v) τ q +
            τ * Real.sqrt (normSq q) * ballSecantLowRankSpecTail (streamingPageIds m t) opened
              (streamingPageOf m t ω k v) η τ q) /
            ballSecantPagedZ (streamingPageIds m t) opened (streamingPageOf m t ω k v) ω k u τ q) →
      |σ x - σ (fusionPreAct W_in_h W_in_r b_in h
          (ballSecantLowRankPagedRetrieval (streamingPageIds m t) opened
            (streamingPageOf m t ω k v) B Af ω k v u τ q) j)| ≤
        L j * |x - fusionPreAct W_in_h W_in_r b_in h
          (ballSecantLowRankPagedRetrieval (streamingPageIds m t) opened
            (streamingPageOf m t ω k v) B Af ω k v u τ q) j|)
    (hmargin : ∀ b : Fin V, b ≠ vStar →
      let wDiff : Fin dH → ℝ := fun i => W_head vStar i - W_head b i
      let u_pb : Fin dF → ℝ := W_out.transpose.mulVec wDiff
      let ε_r :=
        (2 * M_v * lowRankPagedCoshTail (streamingPageIds m t) opened
            (streamingPageOf m t ω k v) τ q +
          τ * Real.sqrt (normSq q) * ballSecantLowRankSpecTail (streamingPageIds m t) opened
            (streamingPageOf m t ω k v) η τ q) /
          ballSecantPagedZ (streamingPageIds m t) opened (streamingPageOf m t ω k v) ω k u τ q
      let zTilde := lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h
        (ballSecantLowRankPagedRetrieval (streamingPageIds m t) opened
          (streamingPageOf m t ω k v) B Af ω k v u τ q))
      min ((∑ j : Fin dF, |u_pb j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r)
          (Real.sqrt (normSq (fun j => u_pb j * L j)) * opNormRect W_in_r * ε_r) <
        zTilde vStar - zTilde b) :
    ∀ b : Fin V, b ≠ vStar →
      lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h
        (visibleDenseRetrieval (Finset.range t) u ω (fun i => τ * vecDot q (k i)) v)) b <
      lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h
        (visibleDenseRetrieval (Finset.range t) u ω (fun i => τ * vecDot q (k i)) v)) vStar := by
  have hpart := streamingPage_partition_exact hm t hω (k := k) (v := v)
  have hv_mem : ∀ i ∈ Finset.range t, Real.sqrt (normSq (v i)) ≤ M_v :=
    fun i hi => hv i (Finset.mem_range.mp hi)
  have hsec := paged_ballSecantLowRank_retrieval_cert q hpart hsub hu hτ hMv hΔmax
    hv_mem hspec hΔ_bound
  set rExact := visibleDenseRetrieval (Finset.range t) u ω (fun i => τ * vecDot q (k i)) v
  set rTilde := ballSecantLowRankPagedRetrieval (streamingPageIds m t) opened
    (streamingPageOf m t ω k v) B Af ω k v u τ q
  set ε_r :=
    (2 * M_v * lowRankPagedCoshTail (streamingPageIds m t) opened
        (streamingPageOf m t ω k v) τ q +
      τ * Real.sqrt (normSq q) * ballSecantLowRankSpecTail (streamingPageIds m t) opened
        (streamingPageOf m t ω k v) η τ q) /
      ballSecantPagedZ (streamingPageIds m t) opened (streamingPageOf m t ω k v) ω k u τ q
  have hr_le : Real.sqrt (normSq (vecSub rExact rTilde)) ≤ ε_r := by
    rw [normSq_vecSub_comm]
    exact hsec.2.2.1
  have hε_nn : 0 ≤ ε_r := (Real.sqrt_nonneg _).trans hr_le
  set z := lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h rExact)
  set zTilde := lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h rTilde)
  let ε_pair : Fin V → ℝ := fun b =>
    let wDiff : Fin dH → ℝ := fun i => W_head vStar i - W_head b i
    let u_pb : Fin dF → ℝ := W_out.transpose.mulVec wDiff
    min ((∑ j : Fin dF, |u_pb j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r)
        (Real.sqrt (normSq (fun j => u_pb j * L j)) * opNormRect W_in_r * ε_r)
  refine output_logit_top1_preserved z zTilde vStar ε_pair ?_ ?_
  · intro b _
    have hpb := pulledBack_fusion_logit_pair_cert W_in_h W_in_r b_in W_out W_head b_head
      σ h rExact rTilde vStar b ε_r L_max L hε_nn hL_nn hL_max hL_le hr_le hσ
    exact le_min hpb.2.2.1 hpb.2.2.2.1
  · intro b hb
    exact hmargin b hb

/-! ### Formal Opened-Frozen Set & Unit-Prior Self-Contained Reopening (`§VII.5`, B3) -/

/-- Finset of frozen page indices `{0, ..., t / m - 1}` at prefix length `t`. -/
def frozenPageIds (m t : ℕ) : Finset ℕ :=
  Finset.range (t / m)

/-- Formally defined subset of **frozen** pages opened during a certified lazy semantic retrieval
step at prefix length `t` (separating frozen-page reopenings from the trailing open buffer). -/
def openedFrozenPages (m t : ℕ) (opened : Finset ℕ) : Finset ℕ :=
  opened ∩ frozenPageIds m t

/-- The number of opened frozen pages never exceeds the total frozen page count `t / m`. -/
theorem openedFrozenPages_card_le (m t : ℕ) (opened : Finset ℕ) :
    (openedFrozenPages m t opened).card ≤ t / m := by
  calc (openedFrozenPages m t opened).card
      ≤ (frozenPageIds m t).card := Finset.card_le_card Finset.inter_subset_right
    _ = t / m := Finset.card_range (t / m)

/-- Canonical unit source prior `ω_i ≡ 1` (matching `inference_chord_v67.py`'s unit-weight
semantic page moments, requiring zero per-record prior storage `b_prior = 0` for exact reopening). -/
def unitPrior : ℕ → ℝ := fun _ => 1

/-- **Self-Contained Raw K/V Reopening under Unit Priors (`unitPrior_reopen_determined_by_rawKV`, `§VII.5`, B3):**
When source priors are uniform unit weights `ω = unitPrior`, every opened page's exact denominator
contribution `∑ j ∈ members, ω j * exp (τ ⟨q, k j⟩)` and exact value numerator
`pageExactValueContrib` are **uniquely determined by the stored raw `(k, v)` records alone**
(zero per-record prior storage `b_prior = 0`). Arbitrary non-uniform priors `ω_i` cannot be
reconstructed from `(k, v)` alone and require explicit per-record `b_prior` bytes in §VII.7. -/
theorem unitPrior_reopen_determined_by_rawKV {ι : Type*} {dK dV : ℕ}
    (p₁ p₂ : SemanticPage ι dK dV) (τ : ℝ) (q : Fin dK → ℝ)
    (k₁ k₂ : ι → Fin dK → ℝ) (v₁ v₂ : ι → Fin dV → ℝ)
    (hmem : p₁.members = p₂.members)
    (hk : ∀ j ∈ p₁.members, k₁ j = k₂ j)
    (hv : ∀ j ∈ p₁.members, v₁ j = v₂ j) :
    (∑ j ∈ p₁.members, (1 : ℝ) * Real.exp (τ * vecDot q (k₁ j))) =
      (∑ j ∈ p₂.members, (1 : ℝ) * Real.exp (τ * vecDot q (k₂ j))) ∧
    (∀ r : Fin dV,
      pageExactValueContrib p₁ τ q (fun _ => 1) k₁ v₁ r =
        pageExactValueContrib p₂ τ q (fun _ => 1) k₂ v₂ r) := by
  constructor
  · rw [← hmem]
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [hk j hj]
  · intro r
    unfold pageExactValueContrib
    rw [← hmem]
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [hk j hj, hv j hj]

/-- **Unit-Prior Self-Contained Box+Ball Certified Lazy Top-1 (`streaming_secant_unitPrior_top1_preserved`, `§VII.5`, B3):**
Specializes `streaming_secant_lazy_top1_preserved` to unit priors `ω = unitPrior`, where raw `(k, v)`
backing (`b_prior = 0`) is provably sufficient to reopen any subset `opened ⊆ streamingPageIds m t`. -/
theorem streaming_secant_unitPrior_top1_preserved {V dH dK dV dF r : ℕ}
    {m t : ℕ} (hm : 0 < m)
    {opened : Finset ℕ} (hsub : opened ⊆ streamingPageIds m t)
    {B : ℕ → Rect dV r} {Af : ℕ → Rect dK r} {η : ℕ → ℝ}
    {k : ℕ → Fin dK → ℝ} {v : ℕ → Fin dV → ℝ}
    {u τ M_v Δ_max L_max : ℝ} (q : Fin dK → ℝ)
    (W_in_h : Rect dF dH) (W_in_r : Rect dF dV) (b_in : Fin dF → ℝ)
    (W_out : Rect dH dF) (W_head : Rect V dH) (b_head : Fin V → ℝ)
    (σ : ℝ → ℝ) (h : Fin dH → ℝ) (L : Fin dF → ℝ) (vStar : Fin V)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v)
    (hΔmax : 0 ≤ Δ_max) (hL_nn : ∀ j : Fin dF, 0 ≤ L j) (hL_max : 0 ≤ L_max)
    (hL_le : ∀ j : Fin dF, L j ≤ L_max)
    (hv : ∀ i < t, Real.sqrt (normSq (v i)) ≤ M_v)
    (hspec : ∀ c ∈ streamingPageIds m t \ opened,
      opNormRect (pageCovRect (streamingPageOf m t unitPrior k v c) unitPrior k v -
        B c * (Af c).transpose) ≤ η c)
    (hΔ_bound : ∀ c ∈ streamingPageIds m t \ opened,
      τ * Real.sqrt (normSq q) * (streamingPageOf m t unitPrior k v c).ballRadius ≤ Δ_max)
    (hσ : ∀ (j : Fin dF) (x : ℝ),
      |x - fusionPreAct W_in_h W_in_r b_in h
          (secantLowRankPagedRetrieval (streamingPageIds m t) opened
            (streamingPageOf m t unitPrior k v) B Af unitPrior k v u τ q) j| ≤
        Real.sqrt (normSq (fun c => W_in_r j c)) *
          ((2 * M_v * pagedSecantTail (streamingPageIds m t) opened
              (streamingPageOf m t unitPrior k v) τ q +
            τ * Real.sqrt (normSq q) * secantLowRankSpecTail (streamingPageIds m t) opened
              (streamingPageOf m t unitPrior k v) η τ q) /
            secantPagedZ (streamingPageIds m t) opened (streamingPageOf m t unitPrior k v)
              unitPrior k u τ q) →
      |σ x - σ (fusionPreAct W_in_h W_in_r b_in h
          (secantLowRankPagedRetrieval (streamingPageIds m t) opened
            (streamingPageOf m t unitPrior k v) B Af unitPrior k v u τ q) j)| ≤
        L j * |x - fusionPreAct W_in_h W_in_r b_in h
          (secantLowRankPagedRetrieval (streamingPageIds m t) opened
            (streamingPageOf m t unitPrior k v) B Af unitPrior k v u τ q) j|)
    (hmargin : ∀ b : Fin V, b ≠ vStar →
      let wDiff : Fin dH → ℝ := fun i => W_head vStar i - W_head b i
      let u_pb : Fin dF → ℝ := W_out.transpose.mulVec wDiff
      let ε_r :=
        (2 * M_v * pagedSecantTail (streamingPageIds m t) opened
            (streamingPageOf m t unitPrior k v) τ q +
          τ * Real.sqrt (normSq q) * secantLowRankSpecTail (streamingPageIds m t) opened
            (streamingPageOf m t unitPrior k v) η τ q) /
          secantPagedZ (streamingPageIds m t) opened (streamingPageOf m t unitPrior k v)
            unitPrior k u τ q
      let zTilde := lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h
        (secantLowRankPagedRetrieval (streamingPageIds m t) opened
          (streamingPageOf m t unitPrior k v) B Af unitPrior k v u τ q))
      min ((∑ j : Fin dF, |u_pb j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r)
          (Real.sqrt (normSq (fun j => u_pb j * L j)) * opNormRect W_in_r * ε_r) <
        zTilde vStar - zTilde b) :
    ∀ b : Fin V, b ≠ vStar →
      lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h
        (visibleDenseRetrieval (Finset.range t) u unitPrior (fun i => τ * vecDot q (k i)) v)) b <
      lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h
        (visibleDenseRetrieval (Finset.range t) u unitPrior (fun i => τ * vecDot q (k i)) v)) vStar :=
  streaming_secant_lazy_top1_preserved hm hsub q W_in_h W_in_r b_in W_out W_head b_head
    σ h L vStar (fun _ _ => zero_lt_one) hu hτ hMv hΔmax hL_nn hL_max hL_le hv hspec hΔ_bound
    hσ hmargin

/-- **Unit-Prior Self-Contained Ball-Only Certified Lazy Top-1
(`streaming_ballSecant_unitPrior_top1_preserved`, `§VII.5`, B3 & B4):**
Specializes box-free `streaming_ballSecant_lazy_top1_preserved` to unit priors `ω = unitPrior`,
matching `inference_chord_v67.py`'s ball-only moments + raw `(k, v)` backing (`b_prior = 0`). -/
theorem streaming_ballSecant_unitPrior_top1_preserved {V dH dK dV dF r : ℕ}
    {m t : ℕ} (hm : 0 < m)
    {opened : Finset ℕ} (hsub : opened ⊆ streamingPageIds m t)
    {B : ℕ → Rect dV r} {Af : ℕ → Rect dK r} {η : ℕ → ℝ}
    {k : ℕ → Fin dK → ℝ} {v : ℕ → Fin dV → ℝ}
    {u τ M_v Δ_max L_max : ℝ} (q : Fin dK → ℝ)
    (W_in_h : Rect dF dH) (W_in_r : Rect dF dV) (b_in : Fin dF → ℝ)
    (W_out : Rect dH dF) (W_head : Rect V dH) (b_head : Fin V → ℝ)
    (σ : ℝ → ℝ) (h : Fin dH → ℝ) (L : Fin dF → ℝ) (vStar : Fin V)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v)
    (hΔmax : 0 ≤ Δ_max) (hL_nn : ∀ j : Fin dF, 0 ≤ L j) (hL_max : 0 ≤ L_max)
    (hL_le : ∀ j : Fin dF, L j ≤ L_max)
    (hv : ∀ i < t, Real.sqrt (normSq (v i)) ≤ M_v)
    (hspec : ∀ c ∈ streamingPageIds m t \ opened,
      opNormRect (pageCovRect (streamingPageOf m t unitPrior k v c) unitPrior k v -
        B c * (Af c).transpose) ≤ η c)
    (hΔ_bound : ∀ c ∈ streamingPageIds m t \ opened,
      τ * Real.sqrt (normSq q) * (streamingPageOf m t unitPrior k v c).ballRadius ≤ Δ_max)
    (hσ : ∀ (j : Fin dF) (x : ℝ),
      |x - fusionPreAct W_in_h W_in_r b_in h
          (ballSecantLowRankPagedRetrieval (streamingPageIds m t) opened
            (streamingPageOf m t unitPrior k v) B Af unitPrior k v u τ q) j| ≤
        Real.sqrt (normSq (fun c => W_in_r j c)) *
          ((2 * M_v * lowRankPagedCoshTail (streamingPageIds m t) opened
              (streamingPageOf m t unitPrior k v) τ q +
            τ * Real.sqrt (normSq q) * ballSecantLowRankSpecTail (streamingPageIds m t) opened
              (streamingPageOf m t unitPrior k v) η τ q) /
            ballSecantPagedZ (streamingPageIds m t) opened (streamingPageOf m t unitPrior k v)
              unitPrior k u τ q) →
      |σ x - σ (fusionPreAct W_in_h W_in_r b_in h
          (ballSecantLowRankPagedRetrieval (streamingPageIds m t) opened
            (streamingPageOf m t unitPrior k v) B Af unitPrior k v u τ q) j)| ≤
        L j * |x - fusionPreAct W_in_h W_in_r b_in h
          (ballSecantLowRankPagedRetrieval (streamingPageIds m t) opened
            (streamingPageOf m t unitPrior k v) B Af unitPrior k v u τ q) j|)
    (hmargin : ∀ b : Fin V, b ≠ vStar →
      let wDiff : Fin dH → ℝ := fun i => W_head vStar i - W_head b i
      let u_pb : Fin dF → ℝ := W_out.transpose.mulVec wDiff
      let ε_r :=
        (2 * M_v * lowRankPagedCoshTail (streamingPageIds m t) opened
            (streamingPageOf m t unitPrior k v) τ q +
          τ * Real.sqrt (normSq q) * ballSecantLowRankSpecTail (streamingPageIds m t) opened
            (streamingPageOf m t unitPrior k v) η τ q) /
          ballSecantPagedZ (streamingPageIds m t) opened (streamingPageOf m t unitPrior k v)
            unitPrior k u τ q
      let zTilde := lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h
        (ballSecantLowRankPagedRetrieval (streamingPageIds m t) opened
          (streamingPageOf m t unitPrior k v) B Af unitPrior k v u τ q))
      min ((∑ j : Fin dF, |u_pb j| * L j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r)
          (Real.sqrt (normSq (fun j => u_pb j * L j)) * opNormRect W_in_r * ε_r) <
        zTilde vStar - zTilde b) :
    ∀ b : Fin V, b ≠ vStar →
      lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h
        (visibleDenseRetrieval (Finset.range t) u unitPrior (fun i => τ * vecDot q (k i)) v)) b <
      lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h
        (visibleDenseRetrieval (Finset.range t) u unitPrior (fun i => τ * vecDot q (k i)) v)) vStar :=
  streaming_ballSecant_lazy_top1_preserved hm hsub q W_in_h W_in_r b_in W_out W_head b_head
    σ h L vStar (fun _ _ => zero_lt_one) hu hτ hMv hΔmax hL_nn hL_max hL_le hv hspec hΔ_bound
    hσ hmargin

/-!
## §VII.6 Unified Multi-Step `prefill + k * decode_step` Backbone Composition (Packed-Document Isolated)
-/

/-- Unified Chord v6.7 single-layer backbone incremental decode state bundling all four
recurrent/local/lexical primitives with full packed-document isolation:
1. Causal short-conv shift buffer (`ConvShiftBuf K_c`),
2. Bounded `W`-slot sliding-window ring buffer (`WindowRingState W dK dV`),
3. Recurrent Delta-Rule matrix state (`DeltaDecodeState m d`),
4. Document-aware multimodal 3-order lexical pointer table (`TypedSuffixPtrDecodeState`). -/
structure ChordBackboneDecodeState (K_c W dK dV m d : ℕ) where
  /-- Causal short-conv shift buffer state. -/
  conv : ConvShiftBuf K_c
  /-- Bounded `W`-slot sliding-window ring buffer state. -/
  win : WindowRingState W dK dV
  /-- Recurrent Householder Delta-Rule matrix state. -/
  delta : DeltaDecodeState m d
  /-- Document-aware multimodal 3-order lexical suffix-backoff table state. -/
  ptr : TypedSuffixPtrDecodeState

/-- Unified per-step inputs for the 4 backbone branches at token position `t`. -/
structure ChordBackboneStepInput (dK dV m d : ℕ) where
  /-- Scalar input channel for causal short-conv. -/
  convX : ℝ
  /-- Sliding-window query vector. -/
  winQ : Fin dK → ℝ
  /-- Sliding-window key vector. -/
  winK : Fin dK → ℝ
  /-- Sliding-window value vector. -/
  winV : Fin dV → ℝ
  /-- Delta-Rule decay gate `a_t`. -/
  deltaA : ℝ
  /-- Delta-Rule update step size `β_t`. -/
  deltaBeta : ℝ
  /-- Delta-Rule query vector `q_t`. -/
  deltaQ : Fin d → ℝ
  /-- Delta-Rule key vector `k_t`. -/
  deltaK : Fin d → ℝ
  /-- Delta-Rule value vector `v_t`. -/
  deltaV : Fin m → ℝ
  /-- Typed multimodal lexical token `(tok, isLex, doc)` enforcing document/media isolation. -/
  lexTok : LexToken

/-- Unified per-step outputs from the 4 backbone branches at token position `t`. -/
structure ChordBackboneStepOutput (dV m : ℕ) where
  /-- Causal short-conv scalar output. -/
  convOut : ℝ
  /-- Sliding-window attention vector output. -/
  winOut : Fin dV → ℝ
  /-- Recurrent Delta-Rule readout vector. -/
  deltaOut : Fin m → ℝ
  /-- Document-isolated multimodal top-2 lexical suffix-backoff routed slots. -/
  ptrOut : Option SuffixCandidate × Option SuffixCandidate

/-- Initial empty unified backbone decode state (`0 < W`). -/
def chordBackboneInit {W : ℕ} (hW : 0 < W) (K_c dK dV m d : ℕ) :
    ChordBackboneDecodeState K_c W dK dV m d :=
  ⟨convBufInit K_c, windowRingInit hW dK dV, deltaDecodeInit m d, typedSuffixPtrInit⟩

/-- Single incremental decode step advancing all four document-isolated backbone states. -/
noncomputable def chordBackboneDecodeStep {K_c W dK dV m d : ℕ} (hW : 0 < W)
    (convW : ℕ → ℝ) (scoreFn : (Fin dK → ℝ) → (Fin dK → ℝ) → ℝ) (s_null : ℝ)
    (st : ChordBackboneDecodeState K_c W dK dV m d)
    (inp : ChordBackboneStepInput dK dV m d) :
    ChordBackboneDecodeState K_c W dK dV m d × ChordBackboneStepOutput dV m :=
  let isDocStart : Bool := match st.delta.lastDoc with
    | none => true
    | some prev => decide (prev ≠ inp.lexTok.doc)
  let (conv', convOut) := convBufStep K_c isDocStart convW st.conv inp.convX
  let (win', winOut) := windowRingDecodeStep hW scoreFn s_null st.win
    inp.winQ inp.winK inp.winV inp.lexTok.doc
  let (delta', deltaOut) := deltaDecodeStep st.delta inp.lexTok.doc
    inp.deltaA inp.deltaBeta inp.deltaQ inp.deltaK inp.deltaV
  let (ptr', ptrOut) := typedSuffixPtrDecodeStep st.ptr inp.lexTok
  (⟨conv', win', delta', ptr'⟩, ⟨convOut, winOut, deltaOut, ptrOut⟩)

/-- Prefill the unified backbone state over prefix positions `0 .. t - 1`. -/
noncomputable def chordBackbonePrefill (K_c : ℕ) {W dK dV m d : ℕ} (hW : 0 < W)
    (convW : ℕ → ℝ) (scoreFn : (Fin dK → ℝ) → (Fin dK → ℝ) → ℝ) (s_null : ℝ)
    (seq : ℕ → ChordBackboneStepInput dK dV m d) :
    ℕ → ChordBackboneDecodeState K_c W dK dV m d
  | 0 => chordBackboneInit hW K_c dK dV m d
  | t + 1 =>
    (chordBackboneDecodeStep hW convW scoreFn s_null
      (chordBackbonePrefill K_c hW convW scoreFn s_null seq t) (seq t)).1

/-- Multi-step decode state after advancing `n` tokens from `st` starting at `start`. -/
noncomputable def chordBackboneDecodeIter {K_c W dK dV m d : ℕ} (hW : 0 < W)
    (convW : ℕ → ℝ) (scoreFn : (Fin dK → ℝ) → (Fin dK → ℝ) → ℝ) (s_null : ℝ)
    (seq : ℕ → ChordBackboneStepInput dK dV m d)
    (st : ChordBackboneDecodeState K_c W dK dV m d) (start : ℕ) :
    ℕ → ChordBackboneDecodeState K_c W dK dV m d
  | 0 => st
  | n + 1 =>
    (chordBackboneDecodeStep hW convW scoreFn s_null
      (chordBackboneDecodeIter hW convW scoreFn s_null seq st start n) (seq (start + n))).1

/-- Component projection invariant: prefilling `chordBackbonePrefill` for `t` tokens matches
all four individual component prefill states identically. -/
theorem chordBackbonePrefill_components (K_c : ℕ) {W dK dV m d : ℕ} (hW : 0 < W)
    (convW : ℕ → ℝ) (scoreFn : (Fin dK → ℝ) → (Fin dK → ℝ) → ℝ) (s_null : ℝ)
    (seq : ℕ → ChordBackboneStepInput dK dV m d) :
    ∀ t : ℕ,
      (chordBackbonePrefill K_c hW convW scoreFn s_null seq t).conv =
        convBufPrefill K_c (streamDocStart (fun i => (seq i).lexTok.doc)) (fun i => (seq i).convX) t ∧
      (chordBackbonePrefill K_c hW convW scoreFn s_null seq t).win =
        windowRingPrefill hW (fun i => (seq i).winK) (fun i => (seq i).winV)
          (fun i => (seq i).lexTok.doc) t ∧
      (chordBackbonePrefill K_c hW convW scoreFn s_null seq t).delta =
        deltaDecodePrefill (fun i => (seq i).lexTok.doc) (fun i => (seq i).deltaA)
          (fun i => (seq i).deltaBeta) (fun i => (seq i).deltaK) (fun i => (seq i).deltaV) t ∧
      (chordBackbonePrefill K_c hW convW scoreFn s_null seq t).ptr =
        typedSuffixPtrPrefill (fun i => (seq i).lexTok) t := by
  intro t
  induction t with
  | zero =>
    exact ⟨rfl, rfl, rfl, rfl⟩
  | succ t ih =>
    rcases ih with ⟨hconv, hwin, hdelta, hptr⟩
    have hdoc := (deltaDecodePrefill_eq_segmentedDeltaFrom
      (fun i => (seq i).lexTok.doc) (fun i => (seq i).deltaA) (fun i => (seq i).deltaBeta)
      (fun i => (seq i).deltaK) (fun i => (seq i).deltaV) t).2
    have hflag :
        (match (chordBackbonePrefill K_c hW convW scoreFn s_null seq t).delta.lastDoc with
          | none => true
          | some prev => decide (prev ≠ (seq t).lexTok.doc)) =
          streamDocStart (fun i => (seq i).lexTok.doc) t := by
      rw [hdelta, hdoc]
      cases t with
      | zero => simp [streamDocStart]
      | succ t' => simp [streamDocStart]
    refine ⟨?_, ?_, ?_, ?_⟩
    · simp only [chordBackbonePrefill, chordBackboneDecodeStep, convBufStep, hflag, hconv]
      rfl
    · simp only [chordBackbonePrefill, chordBackboneDecodeStep, windowRingDecodeStep, hwin]
      rfl
    · simp only [chordBackbonePrefill, chordBackboneDecodeStep, hdelta]
      rfl
    · simp only [chordBackbonePrefill, chordBackboneDecodeStep, typedSuffixPtrDecodeStep, hptr]
      rfl

/-- **Flagship Unified Packed-Document-Isolated `prefill(P) + n * decode_step` Equivalence
(`chordBackbone_prefill_then_decode_exact`, `§VII.6`, B2):**
For EVERY prefix length `P : ℕ` and continuation length `n : ℕ`, prefilling `P` tokens and
iterating `chordBackboneDecodeStep` for `n` steps simultaneously reproduces exact full-sequence
causal outputs for all four branches with full packed-document isolation:
1. Causal short-conv (`convBufStep` with `streamDocStart`, matching `truncCausalConv` within
   every document),
2. Document-masked sliding-window attention (`fullWindowAttnVec`),
3. Segmented Householder Gated Delta (`Chord.segmentedDeltaRead`), and
4. Document-isolated multimodal 3-order lexical routing (`Chord.typedSuffixSpec`).
(Scope: proves exact four-branch stateful equivalence for supplied branch input streams.) -/
theorem chordBackbone_prefill_then_decode_exact (K_c : ℕ) {W dK dV m d : ℕ} (hW : 0 < W)
    (convW : ℕ → ℝ) (scoreFn : (Fin dK → ℝ) → (Fin dK → ℝ) → ℝ) (s_null : ℝ)
    (seq : ℕ → ChordBackboneStepInput dK dV m d) (P : ℕ) :
    ∀ n : ℕ,
      chordBackboneDecodeIter hW convW scoreFn s_null seq
        (chordBackbonePrefill K_c hW convW scoreFn s_null seq P) P n =
        chordBackbonePrefill K_c hW convW scoreFn s_null seq (P + n) ∧
      (∀ s < n,
        let out := (chordBackboneDecodeStep hW convW scoreFn s_null
          (chordBackboneDecodeIter hW convW scoreFn s_null seq
            (chordBackbonePrefill K_c hW convW scoreFn s_null seq P) P s)
          (seq (P + s))).2
        out.convOut =
          (convBufStep K_c (streamDocStart (fun i => (seq i).lexTok.doc) (P + s)) convW
            (convBufPrefill K_c (streamDocStart (fun i => (seq i).lexTok.doc))
              (fun i => (seq i).convX) (P + s)) (seq (P + s)).convX).2 ∧
        out.winOut =
          fullWindowAttnVec W scoreFn s_null (fun i => (seq i).winQ) (fun i => (seq i).winK)
            (fun i => (seq i).winV) (fun i => (seq i).lexTok.doc) (P + s) ∧
        out.deltaOut =
          segmentedDeltaRead (streamDocStart (fun i => (seq i).lexTok.doc)) 0
            (fun i => (seq i).deltaA) (fun i => (seq i).deltaBeta)
            (fun i => (seq i).deltaQ) (fun i => (seq i).deltaK) (fun i => (seq i).deltaV)
            (P + s) ∧
        out.ptrOut = typedSuffixSpec (fun i => (seq i).lexTok) (P + s)) := by
  have hst : ∀ n : ℕ,
      chordBackboneDecodeIter hW convW scoreFn s_null seq
        (chordBackbonePrefill K_c hW convW scoreFn s_null seq P) P n =
        chordBackbonePrefill K_c hW convW scoreFn s_null seq (P + n) := by
    intro n
    induction n with
    | zero => simp [chordBackboneDecodeIter]
    | succ n ih =>
      simp only [chordBackboneDecodeIter, ih]
      have heq : P + (n + 1) = (P + n) + 1 := by omega
      rw [heq, chordBackbonePrefill]
  intro n
  refine ⟨hst n, fun s _ => ?_⟩
  dsimp only
  rw [hst s]
  set t := P + s
  have ⟨hconv, hwin, hdelta, hptr⟩ :=
    chordBackbonePrefill_components K_c hW convW scoreFn s_null seq t
  have hdoc := (deltaDecodePrefill_eq_segmentedDeltaFrom
    (fun i => (seq i).lexTok.doc) (fun i => (seq i).deltaA) (fun i => (seq i).deltaBeta)
    (fun i => (seq i).deltaK) (fun i => (seq i).deltaV) t).2
  have hflag :
      (match (chordBackbonePrefill K_c hW convW scoreFn s_null seq t).delta.lastDoc with
        | none => true
        | some prev => decide (prev ≠ (seq t).lexTok.doc)) =
        streamDocStart (fun i => (seq i).lexTok.doc) t := by
    rw [hdelta, hdoc]
    cases t with
    | zero => simp [streamDocStart]
    | succ t' => simp [streamDocStart]
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [chordBackboneDecodeStep, hflag, hconv]
  · simp only [chordBackboneDecodeStep, hwin]
    exact windowRing_decode_eq_fullWindowAttn hW scoreFn s_null
      (fun i => (seq i).winQ) (fun i => (seq i).winK) (fun i => (seq i).winV)
      (fun i => (seq i).lexTok.doc) t
  · simp only [chordBackboneDecodeStep, hdelta]
    exact deltaDecodeStep_eq_segmentedDeltaRead
      (fun i => (seq i).lexTok.doc) (fun i => (seq i).deltaA) (fun i => (seq i).deltaBeta)
      (fun i => (seq i).deltaQ) (fun i => (seq i).deltaK) (fun i => (seq i).deltaV) t
  · simp only [chordBackboneDecodeStep, hptr]
    exact typedSuffixPtrDecode_eq_typedSuffixSpec (fun i => (seq i).lexTok) t

/-- Direct within-document `truncCausalConv` corollary for `chordBackbone_prefill_then_decode_exact`. -/
theorem chordBackbone_prefill_then_decode_docConv_exact (K_c : ℕ) {W dK dV m d : ℕ} (hW : 0 < W)
    (convW : ℕ → ℝ) (scoreFn : (Fin dK → ℝ) → (Fin dK → ℝ) → ℝ) (s_null : ℝ)
    (seq : ℕ → ChordBackboneStepInput dK dV m d) (P s t0 : ℕ)
    (ht0 : t0 ≤ P + s)
    (hstart : streamDocStart (fun i => (seq i).lexTok.doc) t0 = true)
    (hno : ∀ i, t0 < i → i ≤ P + s → streamDocStart (fun i => (seq i).lexTok.doc) i = false) :
    (chordBackboneDecodeStep hW convW scoreFn s_null
      (chordBackboneDecodeIter hW convW scoreFn s_null seq
        (chordBackbonePrefill K_c hW convW scoreFn s_null seq P) P s)
      (seq (P + s))).2.convOut =
      truncCausalConv K_c t0 (P + s - t0) convW (fun i => (seq i).convX) := by
  have hmain := (chordBackbone_prefill_then_decode_exact K_c hW convW scoreFn s_null seq P (s + 1)).2
    s (Nat.lt_succ_self s)
  rw [hmain.1]
  have heq : P + s = t0 + (P + s - t0) := by omega
  conv_lhs => rw [heq]
  exact convBufStep_docReset_eq_truncCausalConv K_c t0 (P + s - t0)
    (streamDocStart (fun i => (seq i).lexTok.doc)) convW (fun i => (seq i).convX) hstart
    (fun i h1 h2 => hno i h1 (by omega))

/-!
## §VII.7 Reference Implementation vs Routing-Table-Only Memory Models, Execution-Cost Bridge, Conditional HBM/Launch Models, & Crossovers
-/

/-- Per-layer Chord v6.7 numeric backbone decode state bytes with explicit per-component byte
widths (`b_conv` for `n_conv` shift buffers of width `K_c - 1`, `b_win` for the `W`-slot K/V
ring buffer, `b_delta` for the `d_m × d_h` Delta-Rule state). Carrier-cardinality equality to
`Fin (K_c - 1)`, `Fin W`, and `Fin d_h` is proved in `chordLayerBackboneBytes_eq_card`
(strictly independent of context length `L`). -/
def chordLayerBackboneBytes (d_m d_h W K_c n_conv b_conv b_win b_delta : ℕ) : ℕ :=
  n_conv * (K_c - 1) * d_m * b_conv + 2 * W * d_m * b_win + d_m * d_h * b_delta

/-- Exact carrier-cardinality derivation of `chordLayerBackboneBytes` from the finite state
index types `Fin (K_c - 1)`, `Fin W`, and `Fin d_h`. -/
theorem chordLayerBackboneBytes_eq_card (d_m d_h W K_c n_conv b_conv b_win b_delta : ℕ) :
    chordLayerBackboneBytes d_m d_h W K_c n_conv b_conv b_win b_delta =
      n_conv * Fintype.card (Fin (K_c - 1)) * d_m * b_conv +
        2 * Fintype.card (Fin W) * d_m * b_win +
        d_m * Fintype.card (Fin d_h) * b_delta := by
  unfold chordLayerBackboneBytes
  simp [Fintype.card_fin]

/-- Routing-table-only (stateless-value) bounded pointer table bytes across `n_orders` tables of
`C` fixed-width slots each (`n_orders * boundedPtrTableBytes C slotBytes`, backed by lossless
finite-horizon `EncodedPtrTable` in §VII.4). Excludes per-layer pointer value history vectors;
for the full reference implementation layout including history vectors & clocks see
`refBoundedPointerBytes` below (B6). -/
def boundedPointerBytes (n_orders C slotBytes : ℕ) : ℕ :=
  n_orders * boundedPtrTableBytes C slotBytes

/-- Exact-history pointer backing bytes for implementations storing `n_streams` full-length
token-history streams of width `d_ptr` (`b_ptr` bytes/scalar), growing linearly as `Θ(L)`
(models `pointer_mode="exact"` history backing in `inference_chord_v67.py`, B1 & B6). -/
def exactPointerHistoryBytes (n_streams d_ptr b_ptr L : ℕ) : ℕ :=
  n_streams * d_ptr * b_ptr * L

/-- **Reference Implementation Bounded Pointer Bytes (`refBoundedPointerBytes`, `§VII.7`, B6):**
Exact byte formula for `inference_chord_v67.py`'s `pointer_mode="bounded_o1"` cache at batch size
`1` and capacity `C`:
- Hash table (`C * htSlotBytes`, `24 B/slot` for `key_oc: int64, key_doc: int64, slot0/1: int32`),
- Per-layer + terminal bounded history vectors & FP64 cumulative erasure clocks
  `(N_L + 1) * C * (d_m * b_ptr + b_clock)` (`b_ptr = 2` FP16, `b_clock = 8` FP64),
- Slot metadata (`C * slotMetaBytes`, `17 B/slot` for `tok: int32, lex: int8, doc: int64, orig_pos: int32`).
Strictly `O(1)` independent of `L` (`5,408,768 B` Nano / `41,191,424 B` 12-layer at `C = 2048`). -/
def refBoundedPointerBytes (N_L d_m C b_ptr b_clock htSlotBytes slotMetaBytes : ℕ) : ℕ :=
  C * htSlotBytes + (N_L + 1) * C * (d_m * b_ptr + b_clock) + C * slotMetaBytes

/-- Total `O(1)` **routing-table-only (stateless-value) analytical** backbone decode state bytes
across `N_L` layers (`b_conv, b_win, b_delta`) and `n_orders` routing tables (`C * slotBytes`). -/
def chordBackboneBoundedBytes
    (N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes : ℕ) : ℕ :=
  N_L * chordLayerBackboneBytes d_m d_h W K_c n_conv b_conv b_win b_delta +
    boundedPointerBytes n_orders C slotBytes

/-- Total `O(1)` **Reference Implementation (`inference_chord_v67.py` `bounded_o1`, non-lagged keys)**
backbone + bounded pointer history + shared window/document `int64` metadata bytes at batch size `1`:
`N_L * chordLayerBackboneBytes + refBoundedPointerBytes + 8 * (3 * W + 3)`
(where `8 * (3 * W + 3)` accounts for the 4 shared `int64` arrays `win_pos, win_doc, win_ev` of
length `W` and `recent_docs` of length `3`, = `600 B` at `W = 24`). -/
def refChordBackboneBytes
    (N_L d_m d_h W K_c n_conv b_conv b_win b_delta
     C b_ptr b_clock htSlotBytes slotMetaBytes : ℕ) : ℕ :=
  N_L * chordLayerBackboneBytes d_m d_h W K_c n_conv b_conv b_win b_delta +
    refBoundedPointerBytes N_L d_m C b_ptr b_clock htSlotBytes slotMetaBytes +
    8 * (3 * W + 3)

/-- Standard Dense Transformer KV-cache bytes at context length `L` across `N_L` layers,
total KV width `d_kv` (`= n_kv_heads * d_head`), and `b_kv` bytes per scalar:
`2 * N_L * d_kv * b_kv * L` (strictly linear `Θ(L)` growth). -/
def denseKVCacheBytes (N_L d_kv b_kv L : ℕ) : ℕ :=
  2 * N_L * d_kv * b_kv * L

/-- **Backbone `O(1)` (Routing-Table-Only) vs Dense `Θ(L)` KV-Cache Compression Theorem
(`chordBackbone_beats_denseKV_crossover`, `§VII.7`, B1 & B6):**
For any positive Dense KV rate `D_tok = 2 * N_L * d_kv * b_kv > 0`, letting
`B_bb := chordBackboneBoundedBytes ...`:
1. For EVERY context length `L > B_bb / D_tok`, `B_bb < denseKVCacheBytes N_L d_kv b_kv L`.
2. For EVERY target compression factor `c : ℕ` and EVERY `L ≥ c * (B_bb / D_tok + 1)`,
   `c * B_bb ≤ denseKVCacheBytes N_L d_kv b_kv L` (unbounded `Ω(L)` memory advantage). -/
theorem chordBackbone_beats_denseKV_crossover
    {N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes d_kv b_kv : ℕ}
    (hD : 0 < 2 * N_L * d_kv * b_kv) :
    let B_bb :=
      chordBackboneBoundedBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes
    (∀ L : ℕ, B_bb / (2 * N_L * d_kv * b_kv) < L →
      B_bb < denseKVCacheBytes N_L d_kv b_kv L) ∧
    (∀ c L : ℕ, c * (B_bb / (2 * N_L * d_kv * b_kv) + 1) ≤ L →
      c * B_bb ≤ denseKVCacheBytes N_L d_kv b_kv L) := by
  intro B_bb
  set D := 2 * N_L * d_kv * b_kv
  have hdiv : B_bb < D * (B_bb / D + 1) := by
    have hdm := Nat.div_add_mod B_bb D
    have hmod := Nat.mod_lt B_bb hD
    rw [Nat.mul_add, Nat.mul_one]
    omega
  constructor
  · intro L hL
    have hge : B_bb / D + 1 ≤ L := by omega
    exact lt_of_lt_of_le hdiv (Nat.mul_le_mul_left D hge)
  · intro c L hL
    have h1 : c * B_bb ≤ c * (D * (B_bb / D + 1)) := Nat.mul_le_mul_left c (le_of_lt hdiv)
    have h2 : c * (D * (B_bb / D + 1)) = D * (c * (B_bb / D + 1)) := by ring
    have h3 : D * (c * (B_bb / D + 1)) ≤ D * L := Nat.mul_le_mul_left D hL
    exact le_trans h1 (h2 ▸ h3)

/-- Per-page scalar storage for box+ball secant low-rank page moments: Part IV's box-free
`lowRankPageTotalScalars r dK dV = (r + 1) * (dK + dV) + 3` plus the two coordinatewise key
box corners `(kLo, kHi)` (`2 * dK` scalars). -/
def secantBoxPageTotalScalars (r dK dV : ℕ) : ℕ :=
  lowRankPageTotalScalars r dK dV + 2 * dK

/-- **Analytical Model 1 — Routing-Table-Only Summary-Only / Offloaded-Backing Cache Bytes (`§VII.7`, B3 & B6):**
Stores the routing-table-only `O(1)` backbone + `L / max 1 m` compact frozen summaries (`b_sem`
bytes/scalar) + `L % max 1 m` trailing streaming open records (`b_raw` bytes/scalar). Applies to
summary-only approximate decoding OR certified decoding whose exact frozen raw records reside on
host/external storage (explicitly excluding GPU-resident raw backing for frozen pages). -/
def chordSummaryOnlyCacheBytes
    (N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes
     K_r m dK dV pageScalars b_sem b_raw L : ℕ) : ℕ :=
  let m' := max 1 m
  chordBackboneBoundedBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes +
    K_r * ((L / m') * pageScalars * b_sem + (L % m') * (dK + dV) * b_raw)

/-- **Analytical Model 2 — Unit-Prior (`ω ≡ 1`) All-VRAM Certified Resident Cache Bytes (`§VII.7`, B3 & B6):**
Self-contained GPU-resident certified cache for **unit-prior (`ω = unitPrior`)** semantic memory
(where raw `(k, v)` records alone uniquely determine exact reopened page sums by
`unitPrior_reopen_determined_by_rawKV`, requiring `b_prior = 0`): stores the routing-table-only
`O(1)` backbone + ALL `L / max 1 m` compact frozen summaries + ALL `L` raw `(k, v)` records.
For arbitrary non-uniform priors `ω_i`, use `chordWeightedCertifiedResidentCacheBytes` with
`b_prior > 0`. -/
def chordCertifiedResidentCacheBytes
    (N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes
     K_r m dK dV pageScalars b_sem b_raw L : ℕ) : ℕ :=
  let m' := max 1 m
  chordBackboneBoundedBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes +
    K_r * ((L / m') * pageScalars * b_sem + L * (dK + dV) * b_raw)

/-- **Arbitrary-Prior All-VRAM Certified Resident Cache Bytes (`§VII.7`, B3):**
Extends `chordCertifiedResidentCacheBytes` with explicit per-record prior width `b_prior` bytes
for non-uniform source priors `ω_i` (reducing identically to `chordCertifiedResidentCacheBytes`
when `b_prior = 0` under unit priors `ω = unitPrior`). -/
def chordWeightedCertifiedResidentCacheBytes
    (N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes
     K_r m dK dV pageScalars b_sem b_raw b_prior L : ℕ) : ℕ :=
  chordCertifiedResidentCacheBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes
      K_r m dK dV pageScalars b_sem b_raw L +
    K_r * L * b_prior

/-- Setting `b_prior = 0` (unit priors `ω ≡ 1`) recovers `chordCertifiedResidentCacheBytes` exactly. -/
theorem chordWeightedResident_zeroPrior_eq
    (N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes
     K_r m dK dV pageScalars b_sem b_raw L : ℕ) :
    chordWeightedCertifiedResidentCacheBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta
        n_orders C slotBytes K_r m dK dV pageScalars b_sem b_raw 0 L =
      chordCertifiedResidentCacheBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta
        n_orders C slotBytes K_r m dK dV pageScalars b_sem b_raw L := by
  simp [chordWeightedCertifiedResidentCacheBytes]

/-- Exact inclusion relation: `chordSummaryOnlyCacheBytes ≤ chordCertifiedResidentCacheBytes`,
with exact gap `K_r * (m * (L / m)) * (dK + dV) * b_raw` equal to the GPU-resident raw backing
of all `L / m` frozen pages (`0 < m`). -/
theorem chordSummaryOnly_le_certifiedResident
    {N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes
     K_r m dK dV pageScalars b_sem b_raw L : ℕ} (hm : 0 < m) :
    chordSummaryOnlyCacheBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes
        K_r m dK dV pageScalars b_sem b_raw L +
      K_r * (m * (L / m)) * (dK + dV) * b_raw =
    chordCertifiedResidentCacheBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes
        K_r m dK dV pageScalars b_sem b_raw L := by
  have hmax : max 1 m = m := max_eq_right hm
  unfold chordSummaryOnlyCacheBytes chordCertifiedResidentCacheBytes
  rw [hmax]
  dsimp only
  have hdm : m * (L / m) + L % m = L := Nat.div_add_mod L m
  calc chordBackboneBoundedBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes +
          K_r * ((L / m) * pageScalars * b_sem + L % m * (dK + dV) * b_raw) +
          K_r * (m * (L / m)) * (dK + dV) * b_raw
      = chordBackboneBoundedBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes +
          K_r * ((L / m) * pageScalars * b_sem + (m * (L / m) + L % m) * (dK + dV) * b_raw) := by
        ring
    _ = chordBackboneBoundedBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes +
          K_r * ((L / m) * pageScalars * b_sem + L * (dK + dV) * b_raw) := by
        rw [hdm]

/-- **Summary-Only / Offloaded-Backing Cache vs Dense KV Crossover (`§VII.7`, B3 & B6):**
Whenever per-page semantic summary bytes `P_page = K_r * pageScalars * b_sem` are strictly below
`m * D_tok`, `chordSummaryOnlyCacheBytes < denseKVCacheBytes` for EVERY `L` above the closed-form
threshold. -/
theorem chordSummaryOnlyCache_beats_denseKV_crossover
    {N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes
     K_r m dK dV pageScalars b_sem b_raw d_kv b_kv L : ℕ}
    (hm : 0 < m)
    (hrate : K_r * pageScalars * b_sem < m * (2 * N_L * d_kv * b_kv))
    (hL : (chordBackboneBoundedBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta
              n_orders C slotBytes +
            K_r * (m - 1) * (dK + dV) * b_raw) * m <
          (m * (2 * N_L * d_kv * b_kv) - K_r * pageScalars * b_sem) * L) :
    chordSummaryOnlyCacheBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes
        K_r m dK dV pageScalars b_sem b_raw L <
      denseKVCacheBytes N_L d_kv b_kv L := by
  have hmax : max 1 m = m := max_eq_right hm
  have hmod_le : L % m ≤ m - 1 := by have := Nat.mod_lt L hm; omega
  have hqm : m * (L / m) ≤ L := Nat.mul_div_le L m
  set B_bb := chordBackboneBoundedBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes
  set B_open := K_r * (m - 1) * (dK + dV) * b_raw
  set P_page := K_r * pageScalars * b_sem
  set D_tok := 2 * N_L * d_kv * b_kv
  have hmul_lt :
      m * chordSummaryOnlyCacheBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes
          K_r m dK dV pageScalars b_sem b_raw L <
        m * denseKVCacheBytes N_L d_kv b_kv L := by
    unfold chordSummaryOnlyCacheBytes denseKVCacheBytes
    rw [hmax]
    dsimp only
    have hsem :
        m * (K_r * ((L / m) * pageScalars * b_sem + L % m * (dK + dV) * b_raw)) ≤
          P_page * L + B_open * m := by
      have hrew :
          m * (K_r * ((L / m) * pageScalars * b_sem + L % m * (dK + dV) * b_raw)) =
            P_page * (m * (L / m)) + (K_r * (L % m) * (dK + dV) * b_raw) * m := by
        dsimp only [P_page]; ring
      rw [hrew]
      refine Nat.add_le_add (Nat.mul_le_mul_left P_page hqm) ?_
      have h1 : K_r * (L % m) * (dK + dV) * b_raw ≤ B_open := by
        dsimp only [B_open]
        exact Nat.mul_le_mul_right b_raw
          (Nat.mul_le_mul_right (dK + dV) (Nat.mul_le_mul_left K_r hmod_le))
      exact Nat.mul_le_mul_right m h1
    have hdist :
        m * (B_bb + K_r * ((L / m) * pageScalars * b_sem + L % m * (dK + dV) * b_raw)) =
          B_bb * m + m * (K_r * ((L / m) * pageScalars * b_sem + L % m * (dK + dV) * b_raw)) := by
      ring
    have hrhs : m * (2 * N_L * d_kv * b_kv * L) = (m * D_tok - P_page) * L + P_page * L := by
      have h1 : (m * D_tok - P_page) + P_page = m * D_tok := Nat.sub_add_cancel (le_of_lt hrate)
      calc m * (2 * N_L * d_kv * b_kv * L) = (m * D_tok) * L := by dsimp only [D_tok]; ring
        _ = ((m * D_tok - P_page) + P_page) * L := by rw [h1]
        _ = (m * D_tok - P_page) * L + P_page * L := by rw [Nat.add_mul]
    have hBsum : (B_bb + B_open) * m = B_bb * m + B_open * m := by ring
    rw [hdist, hrhs]
    omega
  exact Nat.lt_of_mul_lt_mul_left hmul_lt

/-- **Unit-Prior All-VRAM Certified Resident Cache vs Dense KV Crossover (`§VII.7`, B3 & B6):**
Even when retaining BOTH compact frozen summaries AND 100% of exact raw semantic `(k, v)`
backing records in GPU VRAM (self-contained under unit priors `ω = unitPrior`), letting
`P_res := K_r * (pageScalars * b_sem + m * (dK + dV) * b_raw)`: whenever `P_res < m * D_tok`,
for EVERY `L` satisfying `B_bb * m < (m * D_tok - P_res) * L`, the complete resident certified
Chord cache is strictly smaller than Dense Transformer KV-cache bytes! -/
theorem chordCertifiedResidentCache_beats_denseKV_crossover
    {N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes
     K_r m dK dV pageScalars b_sem b_raw d_kv b_kv L : ℕ}
    (hm : 0 < m)
    (hrate : K_r * (pageScalars * b_sem + m * (dK + dV) * b_raw) < m * (2 * N_L * d_kv * b_kv))
    (hL : chordBackboneBoundedBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta
              n_orders C slotBytes * m <
          (m * (2 * N_L * d_kv * b_kv) -
            K_r * (pageScalars * b_sem + m * (dK + dV) * b_raw)) * L) :
    chordCertifiedResidentCacheBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes
        K_r m dK dV pageScalars b_sem b_raw L <
      denseKVCacheBytes N_L d_kv b_kv L := by
  have hmax : max 1 m = m := max_eq_right hm
  have hqm : m * (L / m) ≤ L := Nat.mul_div_le L m
  set B_bb := chordBackboneBoundedBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta n_orders C slotBytes
  set P_res := K_r * (pageScalars * b_sem + m * (dK + dV) * b_raw)
  set D_tok := 2 * N_L * d_kv * b_kv
  have hmul_lt :
      m * chordCertifiedResidentCacheBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta
            n_orders C slotBytes K_r m dK dV pageScalars b_sem b_raw L <
        m * denseKVCacheBytes N_L d_kv b_kv L := by
    unfold chordCertifiedResidentCacheBytes denseKVCacheBytes
    rw [hmax]
    dsimp only
    have hsem :
        m * (K_r * ((L / m) * pageScalars * b_sem + L * (dK + dV) * b_raw)) ≤ P_res * L := by
      have hrew :
          m * (K_r * ((L / m) * pageScalars * b_sem + L * (dK + dV) * b_raw)) =
            (K_r * pageScalars * b_sem) * (m * (L / m)) +
            (K_r * m * (dK + dV) * b_raw) * L := by ring
      have hPres : P_res * L =
          (K_r * pageScalars * b_sem) * L + (K_r * m * (dK + dV) * b_raw) * L := by
        dsimp only [P_res]; ring
      rw [hrew, hPres]
      exact Nat.add_le_add_right (Nat.mul_le_mul_left _ hqm) _
    have hdist :
        m * (B_bb + K_r * ((L / m) * pageScalars * b_sem + L * (dK + dV) * b_raw)) =
          B_bb * m + m * (K_r * ((L / m) * pageScalars * b_sem + L * (dK + dV) * b_raw)) := by
      ring
    have hrhs : m * (2 * N_L * d_kv * b_kv * L) = (m * D_tok - P_res) * L + P_res * L := by
      have h1 : (m * D_tok - P_res) + P_res = m * D_tok := Nat.sub_add_cancel (le_of_lt hrate)
      calc m * (2 * N_L * d_kv * b_kv * L) = (m * D_tok) * L := by dsimp only [D_tok]; ring
        _ = ((m * D_tok - P_res) + P_res) * L := by rw [h1]
        _ = (m * D_tok - P_res) * L + P_res * L := by rw [Nat.add_mul]
    rw [hdist, hrhs]
    omega
  exact Nat.lt_of_mul_lt_mul_left hmul_lt

/-! ### Reference Implementation (`inference_chord_v67.py` `bounded_o1`) Semantic & Resident Memory Models (B6) -/

/-- **Reference Implementation Mixed-Precision Frozen Page Summary Bytes (`refSemPageBytes`, `§VII.7`, B6):**
Matches `inference_chord_v67.py:2325-2327` byte-for-byte: `K_r` read heads storing
`pageFactorScalars` factor/moment scalars in `b_fac` bytes (`FP16`: `640` ball-only or `768`
box+ball at `r = 4, dK = dV = 64`), `n_cert` FP32 certificate scalars (`W, R, eta_r, v_err`, `4 × 4 B`),
plus `pageMetaBytes` (`16 B` for `(doc, ev)` `int64`). Evaluates to `5,200 B` (ball-only) and
`6,224 B` (box+ball) at `K_r = 4, r = 4, dK = dV = 64`. -/
def refSemPageBytes (K_r pageFactorScalars b_fac n_cert b_cert pageMetaBytes : ℕ) : ℕ :=
  K_r * (pageFactorScalars * b_fac + n_cert * b_cert) + pageMetaBytes

/-- **Reference Implementation Summary-Only / Offloaded-Backing Cache Bytes
(`refChordSummaryOnlyCacheBytes`, `§VII.7`, B6):**
Matches `inference_chord_v67.py:2295-2338` (`cert_top1=False` / summary-only or offloaded backing)
byte-for-byte at batch size `1`:
`refChordBackboneBytes` (FP32 numeric backbone + full `C`-slot bounded pointer hash/history/clocks/meta)
+ `(L / m) * refSemPageBytes` frozen mixed-precision page summaries
+ fixed `m`-slot open page buffer `m * (K_r * (dK + dV) * b_raw + recMetaBytes)` (`16,640 B`). -/
def refChordSummaryOnlyCacheBytes
    (N_L d_m d_h W K_c n_conv b_conv b_win b_delta
     C b_ptr b_clock htSlotBytes slotMetaBytes
     K_r m dK dV pageFactorScalars b_fac n_cert b_cert pageMetaBytes b_raw recMetaBytes L : ℕ) : ℕ :=
  let m' := max 1 m
  refChordBackboneBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta
      C b_ptr b_clock htSlotBytes slotMetaBytes +
    (L / m') * refSemPageBytes K_r pageFactorScalars b_fac n_cert b_cert pageMetaBytes +
    m' * (K_r * (dK + dV) * b_raw + recMetaBytes)

/-- **Reference Implementation All-VRAM Certified Resident Cache Bytes
(`refChordCertifiedResidentCacheBytes`, `§VII.7`, B3 & B6):**
Adds GPU-resident frozen raw backing `(L / m) * m * (K_r * ((dK + dV) * b_raw + b_prior) +
rawRecMetaBytes)` to `refChordSummaryOnlyCacheBytes` (`b_prior = 0` for unit-prior systems like
`inference_chord_v67.py`; `rawRecMetaBytes = 0` for K/V-only `frozen_raw_pages` as in
`inference_chord_v67.py:2333-2336`, or `16` when counting per-record `(doc, ev)`). -/
def refChordCertifiedResidentCacheBytes
    (N_L d_m d_h W K_c n_conv b_conv b_win b_delta
     C b_ptr b_clock htSlotBytes slotMetaBytes
     K_r m dK dV pageFactorScalars b_fac n_cert b_cert pageMetaBytes
     b_raw recMetaBytes rawRecMetaBytes b_prior L : ℕ) : ℕ :=
  let m' := max 1 m
  refChordSummaryOnlyCacheBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta
      C b_ptr b_clock htSlotBytes slotMetaBytes
      K_r m dK dV pageFactorScalars b_fac n_cert b_cert pageMetaBytes b_raw recMetaBytes L +
    (L / m') * m' * (K_r * ((dK + dV) * b_raw + b_prior) + rawRecMetaBytes)

/-- **Reference Implementation Summary-Only vs Dense KV Crossover (`§VII.7`, B6):**
Exact closed-form crossover accounting for the full `refBoundedPointerBytes` history/clocks/metadata,
mixed-precision `refSemPageBytes`, and fixed `m`-slot open page buffer. -/
theorem refChordSummaryOnly_beats_denseKV_crossover
    {N_L d_m d_h W K_c n_conv b_conv b_win b_delta
     C b_ptr b_clock htSlotBytes slotMetaBytes
     K_r m dK dV pageFactorScalars b_fac n_cert b_cert pageMetaBytes b_raw recMetaBytes
     d_kv b_kv L : ℕ}
    (hm : 0 < m)
    (hrate : refSemPageBytes K_r pageFactorScalars b_fac n_cert b_cert pageMetaBytes <
      m * (2 * N_L * d_kv * b_kv))
    (hL : (refChordBackboneBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta
              C b_ptr b_clock htSlotBytes slotMetaBytes +
            m * (K_r * (dK + dV) * b_raw + recMetaBytes)) * m <
          (m * (2 * N_L * d_kv * b_kv) -
            refSemPageBytes K_r pageFactorScalars b_fac n_cert b_cert pageMetaBytes) * L) :
    refChordSummaryOnlyCacheBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta
        C b_ptr b_clock htSlotBytes slotMetaBytes
        K_r m dK dV pageFactorScalars b_fac n_cert b_cert pageMetaBytes b_raw recMetaBytes L <
      denseKVCacheBytes N_L d_kv b_kv L := by
  have hmax : max 1 m = m := max_eq_right hm
  have hqm : m * (L / m) ≤ L := Nat.mul_div_le L m
  set B_fixed :=
    refChordBackboneBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta
      C b_ptr b_clock htSlotBytes slotMetaBytes +
    m * (K_r * (dK + dV) * b_raw + recMetaBytes)
  set P_page := refSemPageBytes K_r pageFactorScalars b_fac n_cert b_cert pageMetaBytes
  set D_tok := 2 * N_L * d_kv * b_kv
  have hmul_lt :
      m * refChordSummaryOnlyCacheBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta
            C b_ptr b_clock htSlotBytes slotMetaBytes
            K_r m dK dV pageFactorScalars b_fac n_cert b_cert pageMetaBytes b_raw recMetaBytes L <
        m * denseKVCacheBytes N_L d_kv b_kv L := by
    unfold refChordSummaryOnlyCacheBytes denseKVCacheBytes
    rw [hmax]
    dsimp only
    have hdist :
        m * (refChordBackboneBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta
                C b_ptr b_clock htSlotBytes slotMetaBytes +
              (L / m) * P_page + m * (K_r * (dK + dV) * b_raw + recMetaBytes)) =
          B_fixed * m + P_page * (m * (L / m)) := by
      dsimp only [B_fixed]; ring
    have hrhs : m * (2 * N_L * d_kv * b_kv * L) = (m * D_tok - P_page) * L + P_page * L := by
      have h1 : (m * D_tok - P_page) + P_page = m * D_tok := Nat.sub_add_cancel (le_of_lt hrate)
      calc m * (2 * N_L * d_kv * b_kv * L) = (m * D_tok) * L := by dsimp only [D_tok]; ring
        _ = ((m * D_tok - P_page) + P_page) * L := by rw [h1]
        _ = (m * D_tok - P_page) * L + P_page * L := by rw [Nat.add_mul]
    have hP_le : P_page * (m * (L / m)) ≤ P_page * L := Nat.mul_le_mul_left P_page hqm
    rw [hdist, hrhs]
    omega
  exact Nat.lt_of_mul_lt_mul_left hmul_lt

/-- **Reference Implementation All-VRAM Certified Resident vs Dense KV Crossover (`§VII.7`, B3 & B6):**
Exact closed-form crossover accounting for full `refBoundedPointerBytes`, mixed-precision frozen
summaries, fixed `m`-slot open buffer, AND full GPU-resident frozen raw backing (including
optional `rawRecMetaBytes` and `b_prior`). -/
theorem refChordCertifiedResident_beats_denseKV_crossover
    {N_L d_m d_h W K_c n_conv b_conv b_win b_delta
     C b_ptr b_clock htSlotBytes slotMetaBytes
     K_r m dK dV pageFactorScalars b_fac n_cert b_cert pageMetaBytes
     b_raw recMetaBytes rawRecMetaBytes b_prior d_kv b_kv L : ℕ}
    (hm : 0 < m)
    (hrate : refSemPageBytes K_r pageFactorScalars b_fac n_cert b_cert pageMetaBytes +
        m * (K_r * ((dK + dV) * b_raw + b_prior) + rawRecMetaBytes) <
      m * (2 * N_L * d_kv * b_kv))
    (hL : (refChordBackboneBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta
              C b_ptr b_clock htSlotBytes slotMetaBytes +
            m * (K_r * (dK + dV) * b_raw + recMetaBytes)) * m <
          (m * (2 * N_L * d_kv * b_kv) -
            (refSemPageBytes K_r pageFactorScalars b_fac n_cert b_cert pageMetaBytes +
              m * (K_r * ((dK + dV) * b_raw + b_prior) + rawRecMetaBytes))) * L) :
    refChordCertifiedResidentCacheBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta
        C b_ptr b_clock htSlotBytes slotMetaBytes
        K_r m dK dV pageFactorScalars b_fac n_cert b_cert pageMetaBytes
        b_raw recMetaBytes rawRecMetaBytes b_prior L <
      denseKVCacheBytes N_L d_kv b_kv L := by
  have hmax : max 1 m = m := max_eq_right hm
  have hqm : m * (L / m) ≤ L := Nat.mul_div_le L m
  set B_fixed :=
    refChordBackboneBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta
      C b_ptr b_clock htSlotBytes slotMetaBytes +
    m * (K_r * (dK + dV) * b_raw + recMetaBytes)
  set P_res :=
    refSemPageBytes K_r pageFactorScalars b_fac n_cert b_cert pageMetaBytes +
    m * (K_r * ((dK + dV) * b_raw + b_prior) + rawRecMetaBytes)
  set D_tok := 2 * N_L * d_kv * b_kv
  have hmul_lt :
      m * refChordCertifiedResidentCacheBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta
            C b_ptr b_clock htSlotBytes slotMetaBytes
            K_r m dK dV pageFactorScalars b_fac n_cert b_cert pageMetaBytes
            b_raw recMetaBytes rawRecMetaBytes b_prior L <
        m * denseKVCacheBytes N_L d_kv b_kv L := by
    unfold refChordCertifiedResidentCacheBytes refChordSummaryOnlyCacheBytes denseKVCacheBytes
    rw [hmax]
    dsimp only
    have hdist :
        m * (refChordBackboneBytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta
                C b_ptr b_clock htSlotBytes slotMetaBytes +
              (L / m) * refSemPageBytes K_r pageFactorScalars b_fac n_cert b_cert pageMetaBytes +
              m * (K_r * (dK + dV) * b_raw + recMetaBytes) +
              (L / m) * m * (K_r * ((dK + dV) * b_raw + b_prior) + rawRecMetaBytes)) =
          B_fixed * m + P_res * (m * (L / m)) := by
      dsimp only [B_fixed, P_res]; ring
    have hrhs : m * (2 * N_L * d_kv * b_kv * L) = (m * D_tok - P_res) * L + P_res * L := by
      have h1 : (m * D_tok - P_res) + P_res = m * D_tok := Nat.sub_add_cancel (le_of_lt hrate)
      calc m * (2 * N_L * d_kv * b_kv * L) = (m * D_tok) * L := by dsimp only [D_tok]; ring
        _ = ((m * D_tok - P_res) + P_res) * L := by rw [h1]
        _ = (m * D_tok - P_res) * L + P_res * L := by rw [Nat.add_mul]
    have hP_le : P_res * (m * (L / m)) ≤ P_res * L := Nat.mul_le_mul_left P_res hqm
    rw [hdist, hrhs]
    omega
  exact Nat.lt_of_mul_lt_mul_left hmul_lt

/-! ### Conditional Analytical HBM Traffic, Cumulative Fallback Reads, & Kernel-Launch Models (B3, B5, A3) -/

/-- Cumulative raw frozen-page evaluations under **cached-once / pre-selected reuse**: each opened
frozen page is read once (`rawOpenReads = k_open`). -/
def cachedRawOpenReads (k_open : ℕ) : ℕ :=
  k_open

/-- Cumulative raw frozen-page evaluations under **stateless progressive 1-by-1 fallback**
across `k_open + 1` passes (re-evaluating the accumulated opened set `0 + 1 + ... + k_open =
k_open * (k_open + 1) / 2`, e.g., `10` raw-page evaluations for `k_open = 4` across `5` passes,
`§VII.7`, B3). -/
def progressiveRawOpenReads (k_open : ℕ) : ℕ :=
  ∑ i ∈ Finset.range (k_open + 1), i

/-- Exact triangular-number closed form: `2 * progressiveRawOpenReads k_open = k_open * (k_open + 1)`. -/
theorem progressiveRawOpenReads_eq (k_open : ℕ) :
    2 * progressiveRawOpenReads k_open = k_open * (k_open + 1) := by
  unfold progressiveRawOpenReads
  induction k_open with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, Nat.mul_add, ih]
    ring

/-- Monotonicity of `progressiveRawOpenReads`. -/
theorem progressiveRawOpenReads_mono {a b : ℕ} (hab : a ≤ b) :
    progressiveRawOpenReads a ≤ progressiveRawOpenReads b :=
  Finset.sum_le_sum_of_subset (Finset.range_mono (Nat.succ_le_succ hab))

/-- Per-layer Chord v6.7 backbone single-token analytical HBM read+write traffic:
- Causal short-conv shift buffer: reads `(K_c - 1) d_m` and writes `(K_c - 1) d_m` (`2×`).
- Sliding-window `W`-slot ring buffer: reads `≤ W` K/V slots (`2 W d_m`) and writes ONLY 1
  newly appended K/V slot (`2 d_m`), NOT all `W` slots.
- Recurrent Delta-Rule state: reads `d_m d_h` and writes `d_m d_h` (`2×`). -/
def chordLayerBackboneRWBytes (d_m d_h W K_c n_conv b_conv b_win b_delta : ℕ) : ℕ :=
  2 * n_conv * (K_c - 1) * d_m * b_conv +
    (2 * W + 2) * d_m * b_win +
    2 * d_m * d_h * b_delta

/-- Conditional analytical Dense Transformer single-token decode HBM traffic at **pre-step cached
prefix length `L`** (so post-step inclusive attention accesses `L + 1` KV positions: `L` cached
reads + `1` new KV write), active text-decode weight bytes `W_bytes` (analytical input), and
`n_eager_dense` intermediate activation round-trips per layer (`§VII.7`, B5 & A3). -/
def denseDecodeHBMBytes (W_bytes N_L d_m d_kv b_kv b_act n_eager_dense L : ℕ) : ℕ :=
  W_bytes + 2 * N_L * d_kv * b_kv * (L + 1) + 2 * N_L * n_eager_dense * d_m * b_act

/-- Conditional analytical Chord v6.7 single-token decode HBM traffic at **pre-step cached prefix
length `L`** (evaluating `L + 1` records **before** any end-of-step boundary freeze: `L / m`
frozen pages + `L % m + 1` open records, then charging optional `freezeWriteBytes` if
`(L + 1) % m = 0`), parameterized explicitly by:
- active text-decode weight bytes `W_bytes` (analytical input; matched `W_chord ≤ W_dense` in
  `chordDecodeHBM_beats_dense_crossover`),
- per-component backbone R/W (`chordLayerBackboneRWBytes` + `ptrRWBytes`),
- intermediate activation round-trips per layer `n_inter_rt` (`n_eager` vs `n_fused`),
- semantic scan pass count `n_sem_passes` (`1` on fast accept, `k_open + 1` on progressive fallback),
- **cumulative raw frozen-page evaluations `rawOpenReads`** (`cachedRawOpenReads k_open = k_open`
  under cached-once reuse, OR `progressiveRawOpenReads k_open = k_open * (k_open + 1) / 2` under
  stateless progressive re-evaluation, B3),
- new open-buffer record write `K_r * (dK + dV) * b_raw` + optional boundary-freeze summary
  write `freezeWriteBytes` (`0` on interior steps, `≤ K_r * pageScalars * b_sem` on freeze steps). -/
def chordDecodeHBMBytes
    (W_bytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta ptrRWBytes b_act n_inter_rt
     K_r m dK dV pageScalars b_sem b_raw n_sem_passes rawOpenReads freezeWriteBytes L : ℕ) : ℕ :=
  let m' := max 1 m
  let bbRW := N_L * chordLayerBackboneRWBytes d_m d_h W K_c n_conv b_conv b_win b_delta + ptrRWBytes
  let interRW := 2 * N_L * n_inter_rt * d_m * b_act
  let semScan :=
    n_sem_passes * K_r * ((L / m') * pageScalars * b_sem + (L % m' + 1) * (dK + dV) * b_raw)
  let semOpen := K_r * rawOpenReads * m' * (dK + dV) * b_raw
  let semWrite := K_r * (dK + dV) * b_raw + freezeWriteBytes
  W_bytes + bbRW + interRW + semScan + semOpen + semWrite

/-- Host kernel-launch count per decode token for eager multi-kernel dispatch (`k_layer` launches
per layer + `k_head` terminal/semantic launches). -/
def eagerLaunchCount (N_L k_layer k_head : ℕ) : ℕ :=
  N_L * k_layer + k_head

/-- Host kernel-launch count per decode token under static-buffer `torch.cuda.CUDAGraph` replay. -/
def cudaGraphLaunchCount : ℕ := 1

/-- **Explicit Kernel-Launch Reduction Theorem (`cudaGraph_strictly_reduces_launches`, `§VII.7`, B5):**
Whenever an eager decode step issues strictly more than 1 kernel launch, single-graph replay
reduces host launches by exact `N_L * k_layer + k_head - 1`. -/
theorem cudaGraph_strictly_reduces_launches {N_L k_layer k_head : ℕ}
    (hgt : 1 < N_L * k_layer + k_head) :
    cudaGraphLaunchCount < eagerLaunchCount N_L k_layer k_head ∧
    eagerLaunchCount N_L k_layer k_head - cudaGraphLaunchCount = N_L * k_layer + k_head - 1 := by
  unfold cudaGraphLaunchCount eagerLaunchCount
  exact ⟨hgt, rfl⟩

/-- **Conditional Analytical Fused Megakernel vs Eager HBM Traffic Identity
(`megakernel_strictly_beats_eager_hbm`, `§VII.7`, B5):**
Under identical weights, backbone R/W, semantic scan passes, raw-page evaluations, and freeze
writes, reducing per-layer intermediate activation HBM round-trips from `n_eager` to
`n_fused ≤ n_eager` saves exact `2 * N_L * (n_eager - n_fused) * d_m * b_act` HBM bytes/token
(strictly positive whenever `n_fused < n_eager` and `0 < N_L, 0 < d_m, 0 < b_act`). -/
theorem megakernel_strictly_beats_eager_hbm
    {W_bytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta ptrRWBytes b_act n_eager n_fused
     K_r m dK dV pageScalars b_sem b_raw n_sem_passes rawOpenReads freezeWriteBytes L : ℕ}
    (hfuse : n_fused ≤ n_eager) :
    chordDecodeHBMBytes W_bytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta ptrRWBytes b_act
        n_eager K_r m dK dV pageScalars b_sem b_raw n_sem_passes rawOpenReads freezeWriteBytes L -
      chordDecodeHBMBytes W_bytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta ptrRWBytes b_act
        n_fused K_r m dK dV pageScalars b_sem b_raw n_sem_passes rawOpenReads freezeWriteBytes L =
      2 * N_L * (n_eager - n_fused) * d_m * b_act ∧
    (n_fused < n_eager → 0 < N_L → 0 < d_m → 0 < b_act →
      chordDecodeHBMBytes W_bytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta ptrRWBytes b_act
          n_fused K_r m dK dV pageScalars b_sem b_raw n_sem_passes rawOpenReads freezeWriteBytes L <
        chordDecodeHBMBytes W_bytes N_L d_m d_h W K_c n_conv b_conv b_win b_delta ptrRWBytes b_act
          n_eager K_r m dK dV pageScalars b_sem b_raw n_sem_passes rawOpenReads freezeWriteBytes L) := by
  unfold chordDecodeHBMBytes
  dsimp only
  have hdiff :
      2 * N_L * n_eager * d_m * b_act - 2 * N_L * n_fused * d_m * b_act =
        2 * N_L * (n_eager - n_fused) * d_m * b_act := by
    have h1 : 2 * N_L * n_eager * d_m * b_act = (2 * N_L * d_m * b_act) * n_eager := by ring
    have h2 : 2 * N_L * n_fused * d_m * b_act = (2 * N_L * d_m * b_act) * n_fused := by ring
    have h3 : 2 * N_L * (n_eager - n_fused) * d_m * b_act =
        (2 * N_L * d_m * b_act) * (n_eager - n_fused) := by ring
    rw [h1, h2, h3, ← Nat.mul_sub_left_distrib]
  have hle : 2 * N_L * n_fused * d_m * b_act ≤ 2 * N_L * n_eager * d_m * b_act := by
    have h1 : 2 * N_L * n_fused * d_m * b_act = (2 * N_L * d_m * b_act) * n_fused := by ring
    have h2 : 2 * N_L * n_eager * d_m * b_act = (2 * N_L * d_m * b_act) * n_eager := by ring
    rw [h1, h2]
    exact Nat.mul_le_mul_left _ hfuse
  constructor
  · omega
  · intro hlt hNL hdm hb
    have hpos : 0 < 2 * N_L * (n_eager - n_fused) * d_m * b_act := by
      have hsub : 0 < n_eager - n_fused := by omega
      positivity
    omega

/-- **Conditional Analytical Fused Megakernel vs Dense Per-Token HBM Crossover (`§VII.7`, B3 & B5):**
Conditioned on analytical matched-weight assumption `W_chord ≤ W_dense`, scan pass count
`n_sem_passes`, cumulative raw-page evaluations `rawOpenReads`, and freeze write `freezeWriteBytes`:
whenever `n_sem_passes * K_r * pageScalars * b_sem < m * (2 * N_L * d_kv * b_kv)`, Chord decode
HBM traffic is strictly below Dense decode HBM traffic for every pre-step prefix length `L` above
the closed-form threshold. -/
theorem chordDecodeHBM_beats_dense_crossover
    {W_chord W_dense N_L d_m d_h W K_c n_conv b_conv b_win b_delta ptrRWBytes b_act n_fused
     n_eager_dense K_r m dK dV pageScalars b_sem b_raw n_sem_passes rawOpenReads freezeWriteBytes
     d_kv b_kv L : ℕ}
    (hm : 0 < m)
    (hW : W_chord ≤ W_dense)
    (hrate : n_sem_passes * K_r * pageScalars * b_sem < m * (2 * N_L * d_kv * b_kv))
    (hL : (N_L * chordLayerBackboneRWBytes d_m d_h W K_c n_conv b_conv b_win b_delta +
            ptrRWBytes + 2 * N_L * n_fused * d_m * b_act +
            n_sem_passes * K_r * m * (dK + dV) * b_raw +
            K_r * rawOpenReads * m * (dK + dV) * b_raw +
            K_r * (dK + dV) * b_raw + freezeWriteBytes) * m <
          (m * (2 * N_L * d_kv * b_kv) - n_sem_passes * K_r * pageScalars * b_sem) * L) :
    chordDecodeHBMBytes W_chord N_L d_m d_h W K_c n_conv b_conv b_win b_delta ptrRWBytes b_act
        n_fused K_r m dK dV pageScalars b_sem b_raw n_sem_passes rawOpenReads freezeWriteBytes L <
      denseDecodeHBMBytes W_dense N_L d_m d_kv b_kv b_act n_eager_dense L := by
  have hmax : max 1 m = m := max_eq_right hm
  have hmod1 : L % m + 1 ≤ m := by have := Nat.mod_lt L hm; omega
  have hqm : m * (L / m) ≤ L := Nat.mul_div_le L m
  set P_scan := n_sem_passes * K_r * pageScalars * b_sem
  set D_tok := 2 * N_L * d_kv * b_kv
  set B_const :=
    N_L * chordLayerBackboneRWBytes d_m d_h W K_c n_conv b_conv b_win b_delta +
    ptrRWBytes + 2 * N_L * n_fused * d_m * b_act +
    n_sem_passes * K_r * m * (dK + dV) * b_raw +
    K_r * rawOpenReads * m * (dK + dV) * b_raw +
    K_r * (dK + dV) * b_raw + freezeWriteBytes
  have hmul_lt :
      m * chordDecodeHBMBytes W_chord N_L d_m d_h W K_c n_conv b_conv b_win b_delta ptrRWBytes b_act
          n_fused K_r m dK dV pageScalars b_sem b_raw n_sem_passes rawOpenReads freezeWriteBytes L <
        m * denseDecodeHBMBytes W_dense N_L d_m d_kv b_kv b_act n_eager_dense L := by
    have hscan_le :
        m * (n_sem_passes * K_r * ((L / m) * pageScalars * b_sem + (L % m + 1) * (dK + dV) * b_raw)) ≤
          P_scan * L + (n_sem_passes * K_r * m * (dK + dV) * b_raw) * m := by
      have hrew :
          m * (n_sem_passes * K_r * ((L / m) * pageScalars * b_sem + (L % m + 1) * (dK + dV) * b_raw)) =
            P_scan * (m * (L / m)) + (n_sem_passes * K_r * (L % m + 1) * (dK + dV) * b_raw) * m := by
        dsimp only [P_scan]; ring
      rw [hrew]
      refine Nat.add_le_add (Nat.mul_le_mul_left P_scan hqm) ?_
      have h1 : n_sem_passes * K_r * (L % m + 1) * (dK + dV) * b_raw ≤
          n_sem_passes * K_r * m * (dK + dV) * b_raw :=
        Nat.mul_le_mul_right b_raw (Nat.mul_le_mul_right (dK + dV) (Nat.mul_le_mul_left _ hmod1))
      exact Nat.mul_le_mul_right m h1
    have hlhs_le :
        m * chordDecodeHBMBytes W_chord N_L d_m d_h W K_c n_conv b_conv b_win b_delta ptrRWBytes b_act
            n_fused K_r m dK dV pageScalars b_sem b_raw n_sem_passes rawOpenReads freezeWriteBytes L ≤
          m * W_chord + B_const * m + P_scan * L := by
      unfold chordDecodeHBMBytes
      rw [hmax]
      dsimp only
      have hB : B_const * m =
          (N_L * chordLayerBackboneRWBytes d_m d_h W K_c n_conv b_conv b_win b_delta + ptrRWBytes +
            2 * N_L * n_fused * d_m * b_act + K_r * rawOpenReads * m * (dK + dV) * b_raw +
            K_r * (dK + dV) * b_raw + freezeWriteBytes) * m +
          (n_sem_passes * K_r * m * (dK + dV) * b_raw) * m := by
        dsimp only [B_const]; ring
      have hdist :
          m * (W_chord +
            (N_L * chordLayerBackboneRWBytes d_m d_h W K_c n_conv b_conv b_win b_delta + ptrRWBytes) +
            2 * N_L * n_fused * d_m * b_act +
            n_sem_passes * K_r * ((L / m) * pageScalars * b_sem + (L % m + 1) * (dK + dV) * b_raw) +
            K_r * rawOpenReads * m * (dK + dV) * b_raw +
            (K_r * (dK + dV) * b_raw + freezeWriteBytes)) =
          m * W_chord +
          (N_L * chordLayerBackboneRWBytes d_m d_h W K_c n_conv b_conv b_win b_delta + ptrRWBytes +
            2 * N_L * n_fused * d_m * b_act + K_r * rawOpenReads * m * (dK + dV) * b_raw +
            K_r * (dK + dV) * b_raw + freezeWriteBytes) * m +
          m * (n_sem_passes * K_r * ((L / m) * pageScalars * b_sem + (L % m + 1) * (dK + dV) * b_raw)) := by
        ring
      rw [hdist]
      omega
    have hrhs_ge :
        m * W_chord + (m * D_tok - P_scan) * L + P_scan * L ≤
          m * denseDecodeHBMBytes W_dense N_L d_m d_kv b_kv b_act n_eager_dense L := by
      unfold denseDecodeHBMBytes
      have hW_mul : m * W_chord ≤ m * W_dense := Nat.mul_le_mul_left m hW
      have hsub : (m * D_tok - P_scan) * L + P_scan * L = m * (D_tok * L) := by
        have h1 : (m * D_tok - P_scan) + P_scan = m * D_tok := Nat.sub_add_cancel (le_of_lt hrate)
        calc (m * D_tok - P_scan) * L + P_scan * L = ((m * D_tok - P_scan) + P_scan) * L := by
              rw [← Nat.add_mul]
          _ = (m * D_tok) * L := by rw [h1]
          _ = m * (D_tok * L) := by ring
      have hD_le : m * (D_tok * L) ≤ m * (D_tok * (L + 1)) :=
        Nat.mul_le_mul_left m (Nat.mul_le_mul_left D_tok (Nat.le_succ L))
      have hdist :
          m * (W_dense + 2 * N_L * d_kv * b_kv * (L + 1) + 2 * N_L * n_eager_dense * d_m * b_act) =
            m * W_dense + m * (D_tok * (L + 1)) + m * (2 * N_L * n_eager_dense * d_m * b_act) := by
        dsimp only [D_tok]; ring
      rw [hdist]
      omega
    omega
  exact Nat.lt_of_mul_lt_mul_left hmul_lt

/-! ### Ball-Only (`640`) vs Box+Ball (`768`) Per-Page Decode MACs & Crossovers (B3, B4, A2, A3) -/

/-- Box-free symmetric ball-only secant per-page MACs (`ballSecantLowRankPagedRetrieval`):
centroid dot (`dK`) + rank-`r` `A_pᵀ q` and `B_p ·` (`r * (dK + dV)`) + `vSum` scaling (`dV`)
= `(r + 1) * (dK + dV)` (`640` MACs/page at `r = 4, dK = dV = 64`). -/
def ballOnlyPageMacs (r dK dV : ℕ) : ℕ :=
  (r + 1) * (dK + dV)

/-- Box+ball interval secant per-page MACs (`secantLowRankPagedRetrieval`):
`ballOnlyPageMacs r dK dV` plus the `2 * dK` coordinatewise reductions for `pageScoreLo` and
`pageScoreHi` = `(r + 1) * (dK + dV) + 2 * dK` (`768` MACs/page at `r = 4, dK = dV = 64`). -/
def boxBallPageMacs (r dK dV : ℕ) : ℕ :=
  ballOnlyPageMacs r dK dV + 2 * dK

/-- Dense Transformer per-token KV-attention MACs at **inclusive evaluated length `L_eval`**
(corresponding to `L_eval = L + 1` in the pre-step HBM convention of `denseDecodeHBMBytes`, A3),
parameterized by query attention width `d_q` (`d_q = d_kv` for MHA, `d_q ≥ d_kv` for GQA/MQA, A2):
`2 * N_L * d_q * L_eval`. -/
def denseDecodeAttnMacs (N_L d_q L_eval : ℕ) : ℕ :=
  2 * N_L * d_q * L_eval

/-- Chord v6.7 per-token sequence-mixing + semantic-cache decode MACs at **inclusive evaluated
length `L_eval`** (evaluated after freezing complete multiples of `m`, i.e., `L_eval / m` frozen
pages + `L_eval % m` trailing open records; translates from pre-step HBM length `L` via
`L_eval = L + 1`, A3), parameterized explicitly by:
- per-page frozen MAC cost `pageMacs` (`ballOnlyPageMacs` = `640` or `boxBallPageMacs` = `768`),
- semantic scan pass count `n_passes` (`1` on single-pass lazy accept, `k_open + 1` on progressive),
- **cumulative raw frozen-page evaluations `rawOpenReads`** (`cachedRawOpenReads` or
  `progressiveRawOpenReads` of `(openedFrozenPages m L_eval opened).card`, B3). -/
def chordDecodeMixMacs
    (N_L d_m d_h W K_c n_conv K_r m dK dV pageMacs n_passes rawOpenReads L_eval : ℕ) : ℕ :=
  let m' := max 1 m
  let bbMacs := N_L * (2 * W * d_m + 3 * d_m * d_h + K_c * n_conv * d_m)
  let semMacs :=
    n_passes * K_r * ((L_eval / m') * pageMacs + (L_eval % m') * (dK + dV)) +
      K_r * rawOpenReads * m' * (dK + dV)
  bbMacs + semMacs

/-- **Per-Token Decode Attention/Memory MAC Crossover Theorem
(`chordDecodeMacs_beats_dense_crossover`, `§VII.7`, B3, B4, A2 & A3):**
Conditioned on `pageMacs`, `n_passes`, and cumulative `rawOpenReads`: whenever
`n_passes * K_r * pageMacs < m * (2 * N_L * d_q)`, Chord v6.7 sequence-mixing + semantic-cache
MACs are strictly smaller than Dense attention MACs for EVERY inclusive evaluated length `L_eval`
above the explicit closed-form crossover threshold! -/
theorem chordDecodeMacs_beats_dense_crossover
    {N_L d_m d_h W K_c n_conv K_r m dK dV pageMacs n_passes rawOpenReads d_q L_eval : ℕ}
    (hm : 0 < m)
    (hrate : n_passes * K_r * pageMacs < m * (2 * N_L * d_q))
    (hL : (N_L * (2 * W * d_m + 3 * d_m * d_h + K_c * n_conv * d_m) +
            n_passes * K_r * (m - 1) * (dK + dV) +
            K_r * rawOpenReads * m * (dK + dV)) * m <
          (m * (2 * N_L * d_q) - n_passes * K_r * pageMacs) * L_eval) :
    chordDecodeMixMacs N_L d_m d_h W K_c n_conv K_r m dK dV pageMacs n_passes rawOpenReads L_eval <
      denseDecodeAttnMacs N_L d_q L_eval := by
  have hmax : max 1 m = m := max_eq_right hm
  have hmod_le : L_eval % m ≤ m - 1 := by have := Nat.mod_lt L_eval hm; omega
  have hqm : m * (L_eval / m) ≤ L_eval := Nat.mul_div_le L_eval m
  set P_mac := n_passes * K_r * pageMacs
  set D_mac := 2 * N_L * d_q
  set B_const :=
    N_L * (2 * W * d_m + 3 * d_m * d_h + K_c * n_conv * d_m) +
    n_passes * K_r * (m - 1) * (dK + dV) +
    K_r * rawOpenReads * m * (dK + dV)
  have hmul_lt :
      m * chordDecodeMixMacs N_L d_m d_h W K_c n_conv K_r m dK dV pageMacs n_passes
            rawOpenReads L_eval <
        m * denseDecodeAttnMacs N_L d_q L_eval := by
    have hscan_le :
        m * (n_passes * K_r * ((L_eval / m) * pageMacs + L_eval % m * (dK + dV))) ≤
          P_mac * L_eval + (n_passes * K_r * (m - 1) * (dK + dV)) * m := by
      have hrew :
          m * (n_passes * K_r * ((L_eval / m) * pageMacs + L_eval % m * (dK + dV))) =
            P_mac * (m * (L_eval / m)) + (n_passes * K_r * (L_eval % m) * (dK + dV)) * m := by
        dsimp only [P_mac]; ring
      rw [hrew]
      refine Nat.add_le_add (Nat.mul_le_mul_left P_mac hqm) ?_
      have h1 : n_passes * K_r * (L_eval % m) * (dK + dV) ≤ n_passes * K_r * (m - 1) * (dK + dV) :=
        Nat.mul_le_mul_right (dK + dV) (Nat.mul_le_mul_left _ hmod_le)
      exact Nat.mul_le_mul_right m h1
    have hlhs_le :
        m * chordDecodeMixMacs N_L d_m d_h W K_c n_conv K_r m dK dV pageMacs n_passes
              rawOpenReads L_eval ≤
          B_const * m + P_mac * L_eval := by
      unfold chordDecodeMixMacs
      rw [hmax]
      dsimp only
      have hB : B_const * m =
          (N_L * (2 * W * d_m + 3 * d_m * d_h + K_c * n_conv * d_m) +
            K_r * rawOpenReads * m * (dK + dV)) * m +
          (n_passes * K_r * (m - 1) * (dK + dV)) * m := by
        dsimp only [B_const]; ring
      have hdist :
          m * (N_L * (2 * W * d_m + 3 * d_m * d_h + K_c * n_conv * d_m) +
              (n_passes * K_r * ((L_eval / m) * pageMacs + L_eval % m * (dK + dV)) +
                K_r * rawOpenReads * m * (dK + dV))) =
            (N_L * (2 * W * d_m + 3 * d_m * d_h + K_c * n_conv * d_m) +
              K_r * rawOpenReads * m * (dK + dV)) * m +
            m * (n_passes * K_r * ((L_eval / m) * pageMacs + L_eval % m * (dK + dV))) := by
        ring
      rw [hdist]
      omega
    have hrhs_eq :
        m * denseDecodeAttnMacs N_L d_q L_eval = (m * D_mac - P_mac) * L_eval + P_mac * L_eval := by
      unfold denseDecodeAttnMacs
      have h1 : (m * D_mac - P_mac) + P_mac = m * D_mac := Nat.sub_add_cancel (le_of_lt hrate)
      calc m * (2 * N_L * d_q * L_eval) = (m * D_mac) * L_eval := by dsimp only [D_mac]; ring
        _ = ((m * D_mac - P_mac) + P_mac) * L_eval := by rw [h1]
        _ = (m * D_mac - P_mac) * L_eval + P_mac * L_eval := by rw [Nat.add_mul]
    rw [hrhs_eq]
    omega
  exact Nat.lt_of_mul_lt_mul_left hmul_lt

/-! ### Formal Certified Execution-to-Cost Bridge (`§VII.7`, B3) -/

/-- **Formal Certified Execution-to-Cost Bridge (`certified_unitPrior_decode_step_cost_bridge`, `§VII.7`, B3):**
Directly links a concrete **unit-prior (`ω = unitPrior`, `b_prior = 0`)** certified ball-only
lazy retrieval step over `opened ⊆ streamingPageIds m (L + 1)` to its actual resource costs via
`k_open := (openedFrozenPages m (L + 1) opened).card`:
1. **Exact Top-1 Preservation:** `vStar` is the exact unique strict argmax of the unapproximated
   dense-prefix logits over `Finset.range (L + 1)` (self-contained using raw `(k, v)` alone).
2. **Cached-Once Reuse Cost Crossover:** With `rawOpenReads = cachedRawOpenReads k_open = k_open`
   (`n_passes = 1`), BOTH inclusive-length `(L + 1)` MACs AND pre-step `L` HBM traffic strictly
   beat Dense whenever `k_open ≤ k_max` and the crossover thresholds hold.
3. **Stateless Progressive Re-Evaluation Cost Crossover:** With `rawOpenReads =
   progressiveRawOpenReads k_open = k_open * (k_open + 1) / 2` across `k_max + 1` progressive
   passes, BOTH inclusive-length `(L + 1)` MACs AND pre-step `L` HBM traffic strictly beat Dense
   whenever `k_open ≤ k_max` and the progressive crossover thresholds hold! -/
theorem certified_unitPrior_decode_step_cost_bridge
    {V dH dK dV dF r m L : ℕ} (hm : 0 < m)
    {opened : Finset ℕ} (hsub : opened ⊆ streamingPageIds m (L + 1))
    {B : ℕ → Rect dV r} {Af : ℕ → Rect dK r} {η : ℕ → ℝ}
    {k : ℕ → Fin dK → ℝ} {v : ℕ → Fin dV → ℝ}
    {u τ M_v Δ_max L_max : ℝ} (q : Fin dK → ℝ)
    (W_in_h : Rect dF dH) (W_in_r : Rect dF dV) (b_in : Fin dF → ℝ)
    (W_out : Rect dH dF) (W_head : Rect V dH) (b_head : Fin V → ℝ)
    (σ : ℝ → ℝ) (h : Fin dH → ℝ) (L_lip : Fin dF → ℝ) (vStar : Fin V)
    (hu : 0 < u) (hτ : 0 ≤ τ) (hMv : 0 ≤ M_v)
    (hΔmax : 0 ≤ Δ_max) (hL_nn : ∀ j : Fin dF, 0 ≤ L_lip j) (hL_max : 0 ≤ L_max)
    (hL_le : ∀ j : Fin dF, L_lip j ≤ L_max)
    (hv : ∀ i < L + 1, Real.sqrt (normSq (v i)) ≤ M_v)
    (hspec : ∀ c ∈ streamingPageIds m (L + 1) \ opened,
      opNormRect (pageCovRect (streamingPageOf m (L + 1) unitPrior k v c) unitPrior k v -
        B c * (Af c).transpose) ≤ η c)
    (hΔ_bound : ∀ c ∈ streamingPageIds m (L + 1) \ opened,
      τ * Real.sqrt (normSq q) * (streamingPageOf m (L + 1) unitPrior k v c).ballRadius ≤ Δ_max)
    (hσ : ∀ (j : Fin dF) (x : ℝ),
      |x - fusionPreAct W_in_h W_in_r b_in h
          (ballSecantLowRankPagedRetrieval (streamingPageIds m (L + 1)) opened
            (streamingPageOf m (L + 1) unitPrior k v) B Af unitPrior k v u τ q) j| ≤
        Real.sqrt (normSq (fun c => W_in_r j c)) *
          ((2 * M_v * lowRankPagedCoshTail (streamingPageIds m (L + 1)) opened
              (streamingPageOf m (L + 1) unitPrior k v) τ q +
            τ * Real.sqrt (normSq q) * ballSecantLowRankSpecTail (streamingPageIds m (L + 1)) opened
              (streamingPageOf m (L + 1) unitPrior k v) η τ q) /
            ballSecantPagedZ (streamingPageIds m (L + 1)) opened
              (streamingPageOf m (L + 1) unitPrior k v) unitPrior k u τ q) →
      |σ x - σ (fusionPreAct W_in_h W_in_r b_in h
          (ballSecantLowRankPagedRetrieval (streamingPageIds m (L + 1)) opened
            (streamingPageOf m (L + 1) unitPrior k v) B Af unitPrior k v u τ q) j)| ≤
        L_lip j * |x - fusionPreAct W_in_h W_in_r b_in h
          (ballSecantLowRankPagedRetrieval (streamingPageIds m (L + 1)) opened
            (streamingPageOf m (L + 1) unitPrior k v) B Af unitPrior k v u τ q) j|)
    (hmargin : ∀ b : Fin V, b ≠ vStar →
      let wDiff : Fin dH → ℝ := fun i => W_head vStar i - W_head b i
      let u_pb : Fin dF → ℝ := W_out.transpose.mulVec wDiff
      let ε_r :=
        (2 * M_v * lowRankPagedCoshTail (streamingPageIds m (L + 1)) opened
            (streamingPageOf m (L + 1) unitPrior k v) τ q +
          τ * Real.sqrt (normSq q) * ballSecantLowRankSpecTail (streamingPageIds m (L + 1)) opened
            (streamingPageOf m (L + 1) unitPrior k v) η τ q) /
          ballSecantPagedZ (streamingPageIds m (L + 1)) opened
            (streamingPageOf m (L + 1) unitPrior k v) unitPrior k u τ q
      let zTilde := lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h
        (ballSecantLowRankPagedRetrieval (streamingPageIds m (L + 1)) opened
          (streamingPageOf m (L + 1) unitPrior k v) B Af unitPrior k v u τ q))
      min ((∑ j : Fin dF, |u_pb j| * L_lip j * Real.sqrt (normSq (fun c => W_in_r j c))) * ε_r)
          (Real.sqrt (normSq (fun j => u_pb j * L_lip j)) * opNormRect W_in_r * ε_r) <
        zTilde vStar - zTilde b)
    {W_chord W_dense N_L d_m d_h W K_c n_conv b_conv b_win b_delta ptrRWBytes b_act n_fused
     n_eager_dense K_r b_sem b_raw freezeWriteBytes d_kv b_kv d_q k_max : ℕ}
    (hk_open : (openedFrozenPages m (L + 1) opened).card ≤ k_max)
    (hW : W_chord ≤ W_dense)
    (hrate_mac : (k_max + 1) * K_r * ballOnlyPageMacs r dK dV < m * (2 * N_L * d_q))
    (hrate_hbm : (k_max + 1) * K_r * lowRankPageTotalScalars r dK dV * b_sem <
      m * (2 * N_L * d_kv * b_kv))
    (hL_mac : (N_L * (2 * W * d_m + 3 * d_m * d_h + K_c * n_conv * d_m) +
            (k_max + 1) * K_r * (m - 1) * (dK + dV) +
            K_r * progressiveRawOpenReads k_max * m * (dK + dV)) * m <
          (m * (2 * N_L * d_q) - (k_max + 1) * K_r * ballOnlyPageMacs r dK dV) * (L + 1))
    (hL_hbm : (N_L * chordLayerBackboneRWBytes d_m d_h W K_c n_conv b_conv b_win b_delta +
            ptrRWBytes + 2 * N_L * n_fused * d_m * b_act +
            (k_max + 1) * K_r * m * (dK + dV) * b_raw +
            K_r * progressiveRawOpenReads k_max * m * (dK + dV) * b_raw +
            K_r * (dK + dV) * b_raw + freezeWriteBytes) * m <
          (m * (2 * N_L * d_kv * b_kv) -
            (k_max + 1) * K_r * lowRankPageTotalScalars r dK dV * b_sem) * L) :
    let k_open := (openedFrozenPages m (L + 1) opened).card
    (∀ b : Fin V, b ≠ vStar →
      lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h
        (visibleDenseRetrieval (Finset.range (L + 1)) u unitPrior
          (fun i => τ * vecDot q (k i)) v)) b <
      lmLogits W_head b_head (fusionHidden W_in_h W_in_r b_in W_out σ h
        (visibleDenseRetrieval (Finset.range (L + 1)) u unitPrior
          (fun i => τ * vecDot q (k i)) v)) vStar) ∧
    chordDecodeMixMacs N_L d_m d_h W K_c n_conv K_r m dK dV
        (ballOnlyPageMacs r dK dV) 1 (cachedRawOpenReads k_open) (L + 1) <
      denseDecodeAttnMacs N_L d_q (L + 1) ∧
    chordDecodeMixMacs N_L d_m d_h W K_c n_conv K_r m dK dV
        (ballOnlyPageMacs r dK dV) (k_max + 1) (progressiveRawOpenReads k_open) (L + 1) <
      denseDecodeAttnMacs N_L d_q (L + 1) ∧
    chordDecodeHBMBytes W_chord N_L d_m d_h W K_c n_conv b_conv b_win b_delta ptrRWBytes b_act
        n_fused K_r m dK dV (lowRankPageTotalScalars r dK dV) b_sem b_raw
        1 (cachedRawOpenReads k_open) freezeWriteBytes L <
      denseDecodeHBMBytes W_dense N_L d_m d_kv b_kv b_act n_eager_dense L ∧
    chordDecodeHBMBytes W_chord N_L d_m d_h W K_c n_conv b_conv b_win b_delta ptrRWBytes b_act
        n_fused K_r m dK dV (lowRankPageTotalScalars r dK dV) b_sem b_raw
        (k_max + 1) (progressiveRawOpenReads k_open) freezeWriteBytes L <
      denseDecodeHBMBytes W_dense N_L d_m d_kv b_kv b_act n_eager_dense L := by
  intro k_open
  have hprog_mono : progressiveRawOpenReads k_open ≤ progressiveRawOpenReads k_max :=
    progressiveRawOpenReads_mono hk_open
  have hcached_le_prog : cachedRawOpenReads k_open ≤ progressiveRawOpenReads k_max := by
    have h1 : k_open ≤ progressiveRawOpenReads k_open := by
      have h2 := progressiveRawOpenReads_eq k_open
      nlinarith
    exact le_trans h1 hprog_mono
  have hpass1 : 1 ≤ k_max + 1 := Nat.succ_pos k_max
  refine ⟨streaming_ballSecant_unitPrior_top1_preserved hm hsub q W_in_h W_in_r b_in W_out
      W_head b_head σ h L_lip vStar hu hτ hMv hΔmax hL_nn hL_max hL_le hv hspec hΔ_bound
      hσ hmargin, ?_, ?_, ?_, ?_⟩
  · have hmac_prog :
        chordDecodeMixMacs N_L d_m d_h W K_c n_conv K_r m dK dV
            (ballOnlyPageMacs r dK dV) (k_max + 1) (progressiveRawOpenReads k_max) (L + 1) <
          denseDecodeAttnMacs N_L d_q (L + 1) :=
      chordDecodeMacs_beats_dense_crossover hm hrate_mac hL_mac
    refine lt_of_le_of_lt ?_ hmac_prog
    unfold chordDecodeMixMacs
    dsimp only
    gcongr
  · have hmac_prog :
        chordDecodeMixMacs N_L d_m d_h W K_c n_conv K_r m dK dV
            (ballOnlyPageMacs r dK dV) (k_max + 1) (progressiveRawOpenReads k_max) (L + 1) <
          denseDecodeAttnMacs N_L d_q (L + 1) :=
      chordDecodeMacs_beats_dense_crossover hm hrate_mac hL_mac
    refine lt_of_le_of_lt ?_ hmac_prog
    unfold chordDecodeMixMacs
    dsimp only
    gcongr
  · have hhbm_prog :
        chordDecodeHBMBytes W_chord N_L d_m d_h W K_c n_conv b_conv b_win b_delta ptrRWBytes b_act
            n_fused K_r m dK dV (lowRankPageTotalScalars r dK dV) b_sem b_raw
            (k_max + 1) (progressiveRawOpenReads k_max) freezeWriteBytes L <
          denseDecodeHBMBytes W_dense N_L d_m d_kv b_kv b_act n_eager_dense L :=
      chordDecodeHBM_beats_dense_crossover hm hW hrate_hbm hL_hbm
    refine lt_of_le_of_lt ?_ hhbm_prog
    unfold chordDecodeHBMBytes
    dsimp only
    gcongr
  · have hhbm_prog :
        chordDecodeHBMBytes W_chord N_L d_m d_h W K_c n_conv b_conv b_win b_delta ptrRWBytes b_act
            n_fused K_r m dK dV (lowRankPageTotalScalars r dK dV) b_sem b_raw
            (k_max + 1) (progressiveRawOpenReads k_max) freezeWriteBytes L <
          denseDecodeHBMBytes W_dense N_L d_m d_kv b_kv b_act n_eager_dense L :=
      chordDecodeHBM_beats_dense_crossover hm hW hrate_hbm hL_hbm
    refine lt_of_le_of_lt ?_ hhbm_prog
    unfold chordDecodeHBMBytes
    dsimp only
    gcongr

/-! ### Complete Universal Crossovers: Reference Implementation (`B6`) & Routing-Table-Only Analytical (`A1`) -/

/-- **Complete Routing-Table-Only Analytical Universal `∀ L ≥ 256` Crossover Corollary
(`inference_crossover_all_L_ge_256`, `§VII.7`, A1, A3 & B6):**
Proves simultaneously for **EVERY `L ≥ 256`** under the **routing-table-only (stateless-value)
analytical layout** (`FP32` numeric backbone + `3 × 2048 × 16 B` routing table `98,304 B`,
unit-prior raw K/V backing `b_prior = 0`, `FP16` semantic/raw/KV) across **BOTH Nano (`N_L = 4,
d = 256`) and 12-Layer (`N_L = 12, d = 768`)** scales:
1. Nano All-VRAM Certified Resident AND Summary-Only `<` Dense FP16 KV-cache (`∀ L ≥ 256`).
2. 12-Layer All-VRAM Certified Resident AND Summary-Only `<` Dense FP16 KV-cache (`∀ L ≥ 256`).
3. Nano AND 12-Layer Box+Ball Decode MACs (`768` MACs/page, `n_passes = 1`, `rawOpenReads ≤ 4`)
   `<` Dense attention MACs for EVERY inclusive evaluated length `L_eval ≥ 256` (hence also for
   `L_eval = L + 1` whenever pre-step `L ≥ 256`!).
4. Nano AND 12-Layer Fused Megakernel HBM Traffic (`∀ W_bytes : ℕ`, analytical matched weights
   `W_chord = W_dense`, `n_fused = 2`, `n_passes = 1`, `rawOpenReads ≤ 4`, worst-case freeze
   write `6,168 B`) `<` Dense HBM (`n_eager_dense = 8`) for EVERY pre-step `L ≥ 256`!
*(For the full `inference_chord_v67.py` reference layout including bounded pointer history vectors
& FP64 clocks, see `inference_ref_impl_crossover_theorem` below.)* -/
theorem inference_crossover_all_L_ge_256 :
    ∀ L : ℕ, 256 ≤ L →
      -- 1. Nano resident & summary-only
      chordCertifiedResidentCacheBytes 4 256 64 24 4 3 4 4 4 3 2048 16
          4 16 64 64 (secantBoxPageTotalScalars 4 64 64) 2 2 L <
        denseKVCacheBytes 4 256 2 L ∧
      chordSummaryOnlyCacheBytes 4 256 64 24 4 3 4 4 4 3 2048 16
          4 16 64 64 (secantBoxPageTotalScalars 4 64 64) 2 2 L <
        denseKVCacheBytes 4 256 2 L ∧
      -- 2. 12-layer resident & summary-only
      chordCertifiedResidentCacheBytes 12 768 64 24 4 3 4 4 4 3 2048 16
          4 16 64 64 (secantBoxPageTotalScalars 4 64 64) 2 2 L <
        denseKVCacheBytes 12 768 2 L ∧
      chordSummaryOnlyCacheBytes 12 768 64 24 4 3 4 4 4 3 2048 16
          4 16 64 64 (secantBoxPageTotalScalars 4 64 64) 2 2 L <
        denseKVCacheBytes 12 768 2 L ∧
      -- 3. Nano & 12-layer Box+Ball MACs (inclusive L_eval = L, rawOpenReads ≤ 4)
      (∀ rawOpenReads ≤ 4,
        chordDecodeMixMacs 4 256 64 24 4 3 4 16 64 64 (boxBallPageMacs 4 64 64) 1 rawOpenReads L <
          denseDecodeAttnMacs 4 256 L) ∧
      (∀ rawOpenReads ≤ 4,
        chordDecodeMixMacs 12 768 64 24 4 3 4 16 64 64 (boxBallPageMacs 4 64 64) 1 rawOpenReads L <
          denseDecodeAttnMacs 12 768 L) ∧
      -- 4. Nano & 12-layer Fused HBM for ANY matched active weight bytes W_bytes
      (∀ W_bytes : ℕ, ∀ rawOpenReads ≤ 4,
        chordDecodeHBMBytes W_bytes 4 256 64 24 4 3 4 4 4 96 2 2
            4 16 64 64 (secantBoxPageTotalScalars 4 64 64) 2 2 1 rawOpenReads 6168 L <
          denseDecodeHBMBytes W_bytes 4 256 256 2 2 8 L) ∧
      (∀ W_bytes : ℕ, ∀ rawOpenReads ≤ 4,
        chordDecodeHBMBytes W_bytes 12 768 64 24 4 3 4 4 4 96 2 2
            4 16 64 64 (secantBoxPageTotalScalars 4 64 64) 2 2 1 rawOpenReads 6168 L <
          denseDecodeHBMBytes W_bytes 12 768 768 2 2 8 L) := by
  intro L hL
  have hres4 :
      chordCertifiedResidentCacheBytes 4 256 64 24 4 3 4 4 4 3 2048 16
          4 16 64 64 (secantBoxPageTotalScalars 4 64 64) 2 2 L <
        denseKVCacheBytes 4 256 2 L := by
    refine chordCertifiedResidentCache_beats_denseKV_crossover (by omega) (by decide) ?_
    have hbb : chordBackboneBoundedBytes 4 256 64 24 4 3 4 4 4 3 2048 16 = 593920 := by decide
    have hsc : secantBoxPageTotalScalars 4 64 64 = 771 := by decide
    rw [hbb, hsc]
    omega
  have hres12 :
      chordCertifiedResidentCacheBytes 12 768 64 24 4 3 4 4 4 3 2048 16
          4 16 64 64 (secantBoxPageTotalScalars 4 64 64) 2 2 L <
        denseKVCacheBytes 12 768 2 L := by
    refine chordCertifiedResidentCache_beats_denseKV_crossover (by omega) (by decide) ?_
    have hbb : chordBackboneBoundedBytes 12 768 64 24 4 3 4 4 4 3 2048 16 = 4558848 := by decide
    have hsc : secantBoxPageTotalScalars 4 64 64 = 771 := by decide
    rw [hbb, hsc]
    omega
  have hsum4 :
      chordSummaryOnlyCacheBytes 4 256 64 24 4 3 4 4 4 3 2048 16
          4 16 64 64 (secantBoxPageTotalScalars 4 64 64) 2 2 L <
        denseKVCacheBytes 4 256 2 L := by
    have hinc := chordSummaryOnly_le_certifiedResident
      (N_L := 4) (d_m := 256) (d_h := 64) (W := 24) (K_c := 4) (n_conv := 3)
      (b_conv := 4) (b_win := 4) (b_delta := 4) (n_orders := 3) (C := 2048) (slotBytes := 16)
      (K_r := 4) (m := 16) (dK := 64) (dV := 64) (pageScalars := secantBoxPageTotalScalars 4 64 64)
      (b_sem := 2) (b_raw := 2) (L := L) (by omega)
    omega
  have hsum12 :
      chordSummaryOnlyCacheBytes 12 768 64 24 4 3 4 4 4 3 2048 16
          4 16 64 64 (secantBoxPageTotalScalars 4 64 64) 2 2 L <
        denseKVCacheBytes 12 768 2 L := by
    have hinc := chordSummaryOnly_le_certifiedResident
      (N_L := 12) (d_m := 768) (d_h := 64) (W := 24) (K_c := 4) (n_conv := 3)
      (b_conv := 4) (b_win := 4) (b_delta := 4) (n_orders := 3) (C := 2048) (slotBytes := 16)
      (K_r := 4) (m := 16) (dK := 64) (dV := 64) (pageScalars := secantBoxPageTotalScalars 4 64 64)
      (b_sem := 2) (b_raw := 2) (L := L) (by omega)
    omega
  refine ⟨hres4, hsum4, hres12, hsum12, ?_, ?_, ?_, ?_⟩
  · intro rawOpenReads hk
    refine chordDecodeMacs_beats_dense_crossover (by omega) (by decide) ?_
    have hpm : boxBallPageMacs 4 64 64 = 768 := by decide
    rw [hpm]
    omega
  · intro rawOpenReads hk
    refine chordDecodeMacs_beats_dense_crossover (by omega) (by decide) ?_
    have hpm : boxBallPageMacs 4 64 64 = 768 := by decide
    rw [hpm]
    omega
  · intro W_bytes rawOpenReads hk
    refine chordDecodeHBM_beats_dense_crossover (by omega) le_rfl (by decide) ?_
    have hrw : chordLayerBackboneRWBytes 256 64 24 4 3 4 4 4 = 200704 := by decide
    have hsc : secantBoxPageTotalScalars 4 64 64 = 771 := by decide
    rw [hrw, hsc]
    omega
  · intro W_bytes rawOpenReads hk
    refine chordDecodeHBM_beats_dense_crossover (by omega) le_rfl (by decide) ?_
    have hrw : chordLayerBackboneRWBytes 768 64 24 4 3 4 4 4 = 602112 := by decide
    have hsc : secantBoxPageTotalScalars 4 64 64 = 771 := by decide
    rw [hrw, hsc]
    omega

/-- **Reference Implementation (`inference_chord_v67.py` `bounded_o1`, `C = 2048`) Exact
Biconditional Crossover & Progressive-Fallback Theorem (`inference_ref_impl_crossover_theorem`, `§VII.7`, B3 & B6):**
Models the EXACT `inference_chord_v67.py` `memory_bytes()` layout (FP32 numeric backbone +
shared `int64` window/doc metadata `8 * (3 * W + 3) = 600 B` + `refBoundedPointerBytes`: `C = 2048`
hash slots × `24 B`, `(N_L + 1) * 2048` FP16 history vectors + FP64 clocks, `2048 × 17 B` slot
meta = `5,408,768 B` Nano / `41,191,424 B` 12-layer; mixed FP16 factors + FP32 certs + `16 B` page
meta = `5,200 B` ball-only / `6,224 B` box+ball; fixed `16`-slot open buffer `16,640 B`; unit-prior
frozen raw K/V backing `16,384 B/page` with `b_prior = 0`), proving **EXACT BICONDITIONALS (`↔`)**
for every `L : ℕ`:
1. **Nano (`N_L = 4, d = 256`):**
   - Summary-only (`ball`) `<` Dense FP16 KV **`↔ 1,571 ≤ L`** (note `L = 1,570` loses by `504 B`!).
   - All-VRAM Certified Resident (`ball`, `b_prior = 0`) `<` Dense FP16 KV **`↔ 2,152 ≤ L`**
     (and `box+ball` resident **`↔ 2,202 ≤ L`**).
   - Progressive 5-pass fallback (`k_open = 4`, `progressiveRawOpenReads 4 = 10` raw reads):
     fused HBM `<` Dense HBM for EVERY `W_bytes` and EVERY pre-step `L ≥ 491`!
2. **12-Layer (`N_L = 12, d = 768`):**
   - Summary-only (`ball`) `<` Dense FP16 KV **`↔ 1,250 ≤ L`**.
   - All-VRAM Certified Resident (`ball`, `b_prior = 0`) `<` Dense FP16 KV **`↔ 1,286 ≤ L`**
     (and `box+ball` resident **`↔ 1,288 ≤ L`**).
   - Progressive 5-pass fallback (`k_open = 4`, `progressiveRawOpenReads 4 = 10` raw reads):
     BOTH MACs (`∀ L_eval ≥ 256`) AND fused HBM (`∀ W_bytes, ∀ L ≥ 256`) strictly beat Dense! -/
theorem inference_ref_impl_crossover_theorem :
    -- 1. Nano Reference Implementation exact biconditional crossovers
    (∀ L : ℕ,
      refChordSummaryOnlyCacheBytes 4 256 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 (ballOnlyPageMacs 4 64 64) 2 4 4 16 2 16 L <
        denseKVCacheBytes 4 256 2 L ↔ 1571 ≤ L) ∧
    (∀ L : ℕ,
      refChordCertifiedResidentCacheBytes 4 256 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 (ballOnlyPageMacs 4 64 64) 2 4 4 16 2 16 0 0 L <
        denseKVCacheBytes 4 256 2 L ↔ 2152 ≤ L) ∧
    (∀ L : ℕ,
      refChordCertifiedResidentCacheBytes 4 256 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 (boxBallPageMacs 4 64 64) 2 4 4 16 2 16 0 0 L <
        denseKVCacheBytes 4 256 2 L ↔ 2202 ≤ L) ∧
    (∀ W_bytes L : ℕ, 491 ≤ L →
      chordDecodeHBMBytes W_bytes 4 256 64 24 4 3 4 4 4 96 2 2
          4 16 64 64 (secantBoxPageTotalScalars 4 64 64) 2 2 5 (progressiveRawOpenReads 4) 6168 L <
        denseDecodeHBMBytes W_bytes 4 256 256 2 2 8 L) ∧
    -- 2. 12-Layer Reference Implementation exact biconditional crossovers
    (∀ L : ℕ,
      refChordSummaryOnlyCacheBytes 12 768 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 (ballOnlyPageMacs 4 64 64) 2 4 4 16 2 16 L <
        denseKVCacheBytes 12 768 2 L ↔ 1250 ≤ L) ∧
    (∀ L : ℕ,
      refChordCertifiedResidentCacheBytes 12 768 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 (ballOnlyPageMacs 4 64 64) 2 4 4 16 2 16 0 0 L <
        denseKVCacheBytes 12 768 2 L ↔ 1286 ≤ L) ∧
    (∀ L : ℕ,
      refChordCertifiedResidentCacheBytes 12 768 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 (boxBallPageMacs 4 64 64) 2 4 4 16 2 16 0 0 L <
        denseKVCacheBytes 12 768 2 L ↔ 1288 ≤ L) ∧
    (∀ L : ℕ, 256 ≤ L →
      chordDecodeMixMacs 12 768 64 24 4 3 4 16 64 64 (boxBallPageMacs 4 64 64)
          5 (progressiveRawOpenReads 4) L <
        denseDecodeAttnMacs 12 768 L) ∧
    (∀ W_bytes L : ℕ, 256 ≤ L →
      chordDecodeHBMBytes W_bytes 12 768 64 24 4 3 4 4 4 96 2 2
          4 16 64 64 (secantBoxPageTotalScalars 4 64 64) 2 2 5 (progressiveRawOpenReads 4) 6168 L <
        denseDecodeHBMBytes W_bytes 12 768 768 2 2 8 L) := by
  have hbb4 : refChordBackboneBytes 4 256 64 24 4 3 4 4 4 2048 2 8 24 17 = 5904984 := by decide
  have hbb12 : refChordBackboneBytes 12 768 64 24 4 3 4 4 4 2048 2 8 24 17 = 45652568 := by decide
  have hp_ball : refSemPageBytes 4 (ballOnlyPageMacs 4 64 64) 2 4 4 16 = 5200 := by decide
  have hp_box : refSemPageBytes 4 (boxBallPageMacs 4 64 64) 2 4 4 16 = 6224 := by decide
  have hmax16 : max 1 16 = 16 := by decide
  have hprog4 : progressiveRawOpenReads 4 = 10 := by
    have h := progressiveRawOpenReads_eq 4
    omega
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro L
    unfold refChordSummaryOnlyCacheBytes denseKVCacheBytes
    rw [hbb4, hp_ball, hmax16]
    dsimp only
    omega
  · intro L
    unfold refChordCertifiedResidentCacheBytes refChordSummaryOnlyCacheBytes denseKVCacheBytes
    rw [hbb4, hp_ball, hmax16]
    dsimp only
    omega
  · intro L
    unfold refChordCertifiedResidentCacheBytes refChordSummaryOnlyCacheBytes denseKVCacheBytes
    rw [hbb4, hp_box, hmax16]
    dsimp only
    omega
  · intro W_bytes L hL
    refine chordDecodeHBM_beats_dense_crossover (by omega) le_rfl (by decide) ?_
    have hrw : chordLayerBackboneRWBytes 256 64 24 4 3 4 4 4 = 200704 := by decide
    have hsc : secantBoxPageTotalScalars 4 64 64 = 771 := by decide
    rw [hrw, hsc, hprog4]
    omega
  · intro L
    unfold refChordSummaryOnlyCacheBytes denseKVCacheBytes
    rw [hbb12, hp_ball, hmax16]
    dsimp only
    omega
  · intro L
    unfold refChordCertifiedResidentCacheBytes refChordSummaryOnlyCacheBytes denseKVCacheBytes
    rw [hbb12, hp_ball, hmax16]
    dsimp only
    omega
  · intro L
    unfold refChordCertifiedResidentCacheBytes refChordSummaryOnlyCacheBytes denseKVCacheBytes
    rw [hbb12, hp_box, hmax16]
    dsimp only
    omega
  · intro L hL
    refine chordDecodeMacs_beats_dense_crossover (by omega) (by decide) ?_
    have hpm : boxBallPageMacs 4 64 64 = 768 := by decide
    rw [hpm, hprog4]
    omega
  · intro W_bytes L hL
    refine chordDecodeHBM_beats_dense_crossover (by omega) le_rfl (by decide) ?_
    have hrw : chordLayerBackboneRWBytes 768 64 24 4 3 4 4 4 = 602112 := by decide
    have hsc : secantBoxPageTotalScalars 4 64 64 = 771 := by decide
    rw [hrw, hsc, hprog4]
    omega

/-- **Concrete Reference Implementation (`inference_chord_v67.py` `bounded_o1`, `C = 2048`) Witness
(`inference_ref_impl_witness`, `§VII.7`, B3 & B6):**
Kernel-verifies exact reference byte counts (including the `8 * (3 * W + 3) = 600 B` shared
`win_pos, win_doc, win_ev, recent_docs` arrays), honest short-context inversions at `L = 256`,
tight crossover boundaries (`L = 1570`, `L = 2151/2152`, `L = 1249/1250`), and `128K` ratios:
- **Nano (`N_L = 4, d = 256`):** `ref_ptr = 5,408,768 B`, `ref_bb = 5,904,984 B`, short-context
  inversion `6,004,824 > 1,048,576` at `L = 256`, tight `L = 1570` (`6,431,224 > 6,430,720`),
  tight resident `L = 2151/2152` (`8,813,880 > 8,810,496` vs `8,813,880 < 8,814,592`); at `128K`:
  `48,520,024 B` summary-only (`11.065×`) and `182,737,752 B` all-VRAM resident (`2.938×`) vs
  `536,870,912 B` Dense KV.
- **12-Layer (`N_L = 12, d = 768`):** `ref_ptr = 41,191,424 B`, `ref_bb = 45,652,568 B`,
  short-context inversion `45,752,408 > 9,437,184` at `L = 256`, tight `L = 1249/1250` boundary;
  at `128K`: `88,267,608 B` summary-only (`54.741×`) and `222,485,336 B` all-VRAM resident
  (`21.718×`) vs `4,831,838,208 B` Dense KV.
- **Progressive 5-pass fallback (`k_open = 4`, `10` raw reads):** `progressiveRawOpenReads 4 = 10`
  (`163,840 B` raw-page read traffic vs `65,536 B` for cached-once `4` reads). -/
theorem inference_ref_impl_witness :
    -- 1. Nano Reference Implementation byte counts, inversions, tight boundaries, & 128K ratios
    (refBoundedPointerBytes 4 256 2048 2 8 24 17 = 5408768 ∧
      refChordBackboneBytes 4 256 64 24 4 3 4 4 4 2048 2 8 24 17 = 5904984 ∧
      refSemPageBytes 4 (ballOnlyPageMacs 4 64 64) 2 4 4 16 = 5200 ∧
      refSemPageBytes 4 (boxBallPageMacs 4 64 64) 2 4 4 16 = 6224 ∧
      refChordSummaryOnlyCacheBytes 4 256 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 640 2 4 4 16 2 16 256 = 6004824 ∧
      denseKVCacheBytes 4 256 2 256 <
        refChordSummaryOnlyCacheBytes 4 256 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 640 2 4 4 16 2 16 256 ∧
      refChordSummaryOnlyCacheBytes 4 256 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 640 2 4 4 16 2 16 1570 = 6431224 ∧
      denseKVCacheBytes 4 256 2 1570 = 6430720 ∧
      refChordCertifiedResidentCacheBytes 4 256 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 640 2 4 4 16 2 16 0 0 2151 = 8813880 ∧
      denseKVCacheBytes 4 256 2 2151 = 8810496 ∧
      denseKVCacheBytes 4 256 2 2152 = 8814592 ∧
      refChordSummaryOnlyCacheBytes 4 256 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 640 2 4 4 16 2 16 131072 = 48520024 ∧
      refChordCertifiedResidentCacheBytes 4 256 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 640 2 4 4 16 2 16 0 0 131072 = 182737752 ∧
      11 * refChordSummaryOnlyCacheBytes 4 256 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 640 2 4 4 16 2 16 131072 < denseKVCacheBytes 4 256 2 131072 ∧
      29 * refChordCertifiedResidentCacheBytes 4 256 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 640 2 4 4 16 2 16 0 0 131072 < 10 * denseKVCacheBytes 4 256 2 131072) ∧
    -- 2. 12-Layer Reference Implementation byte counts, inversions, tight crossover, & 128K ratios
    (refBoundedPointerBytes 12 768 2048 2 8 24 17 = 41191424 ∧
      refChordBackboneBytes 12 768 64 24 4 3 4 4 4 2048 2 8 24 17 = 45652568 ∧
      refChordSummaryOnlyCacheBytes 12 768 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 640 2 4 4 16 2 16 256 = 45752408 ∧
      denseKVCacheBytes 12 768 2 256 <
        refChordSummaryOnlyCacheBytes 12 768 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 640 2 4 4 16 2 16 256 ∧
      denseKVCacheBytes 12 768 2 1249 <
        refChordSummaryOnlyCacheBytes 12 768 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 640 2 4 4 16 2 16 1249 ∧
      refChordSummaryOnlyCacheBytes 12 768 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 640 2 4 4 16 2 16 131072 = 88267608 ∧
      refChordCertifiedResidentCacheBytes 12 768 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 640 2 4 4 16 2 16 0 0 131072 = 222485336 ∧
      54 * refChordSummaryOnlyCacheBytes 12 768 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 640 2 4 4 16 2 16 131072 < denseKVCacheBytes 12 768 2 131072 ∧
      21 * refChordCertifiedResidentCacheBytes 12 768 64 24 4 3 4 4 4 2048 2 8 24 17
          4 16 64 64 640 2 4 4 16 2 16 0 0 131072 < denseKVCacheBytes 12 768 2 131072) ∧
    -- 3. Progressive vs cached-once raw-page evaluation accounting (k_open = 4)
    (cachedRawOpenReads 4 * 4 * 16 * 128 * 2 = 65536 ∧
      progressiveRawOpenReads 4 = 10 ∧
      progressiveRawOpenReads 4 * 4 * 16 * 128 * 2 = 163840) := by
  decide

/-- **Concrete Nano (`N_L = 4, d = 256`) Routing-Table-Only Analytical Witness (`§VII.7`, B1 & B3–B6):**
Verifies exact integer byte counts, MACs, HBM traffic, and launch-count reductions under the
**routing-table-only (stateless-value) analytical layout** (for the full `inference_chord_v67.py`
reference layout with bounded pointer history vectors & FP64 clocks, see `inference_ref_impl_witness`!):
1. Page storage & MACs (`raw = 2048`, `cov_r4 = 512` (4×), `ballOnly = 643` scalars / `640` MACs,
   `boxBall = 771` scalars / `768` MACs).
2. Routing-table-only mixed-precision (`FP32` backbone `495,616 B` + `3 × 2048 × 16 B` routing
   table `98,304 B` = `593,920 B`, unit-prior `b_prior = 0`, `FP16` sem/raw/KV):
   - All-VRAM Certified Resident (`box+ball`): `954,752 B` vs `1,048,576 B` at `L = 256`;
     `185,339,904 B` vs `536,870,912 B` at `L = 131,072` (`2.89×` smaller).
   - Summary-Only / Offloaded-Backing (`box+ball`): `51,122,176 B` at `128K` (`10.50×` smaller;
     ball-only `42,733,568 B` is `12.56×` smaller).
3. Uniform-FP16 (`256`-slot finite-horizon `EncodedPtrTable` exact unigram table `4,096 B` valid
   for all `t ≤ 2^32` + FP16 backbone = `251,904 B`):
   - Summary-only `350,592 B` (`L = 256`) → `50,780,160 B` (`L = 131,072`, `10.57×`),
     All-VRAM Resident `184,997,888 B` (`L = 131,072`, `2.90×`).
4. Decode MACs (inclusive `L_eval`, `rawOpenReads = 4`, `n_passes = 1`): box+ball `25,456,640`
   (`10.54×`) and ball-only `21,262,336` (`12.62×`) vs Dense `268,435,456` at `128K`.
5. Conditional analytical HBM & launch reduction (analytical matched weights `W_text = 2,385,048 B`,
   FP32 backbone R/W, `rawOpenReads = 4`, freeze write `6,168 B`): fused megakernel saves exact
   `40,960 B/tok` vs eager, achieves `> 10×` (`1`-pass) and `> 5×` (`2`-pass) at `128K`, and
   CUDAGraph cuts `52` eager launches (`4 × 12 + 4`) to `1`. -/
theorem inference_nano_witness :
    -- 1. Page scalar & MAC economics
    (rawPageKVScalars 16 64 64 = 2048 ∧
      4 * lowRankCovScalars 4 64 64 = rawPageKVScalars 16 64 64 ∧
      lowRankPageTotalScalars 4 64 64 = 643 ∧
      secantBoxPageTotalScalars 4 64 64 = 771 ∧
      ballOnlyPageMacs 4 64 64 = 640 ∧
      boxBallPageMacs 4 64 64 = 768) ∧
    -- 2. Routing-Table-Only Mixed-Precision (FP32 backbone + 3x2048x16 B routing table + FP16 sem/raw/KV)
    (chordBackboneBoundedBytes 4 256 64 24 4 3 4 4 4 3 2048 16 = 593920 ∧
      boundedPointerBytes 3 2048 16 = 98304 ∧
      chordCertifiedResidentCacheBytes 4 256 64 24 4 3 4 4 4 3 2048 16 4 16 64 64 771 2 2 256 =
        954752 ∧
      denseKVCacheBytes 4 256 2 256 = 1048576 ∧
      chordCertifiedResidentCacheBytes 4 256 64 24 4 3 4 4 4 3 2048 16 4 16 64 64 771 2 2 131072 =
        185339904 ∧
      chordSummaryOnlyCacheBytes 4 256 64 24 4 3 4 4 4 3 2048 16 4 16 64 64 771 2 2 131072 =
        51122176 ∧
      chordSummaryOnlyCacheBytes 4 256 64 24 4 3 4 4 4 3 2048 16 4 16 64 64 643 2 2 131072 =
        42733568 ∧
      denseKVCacheBytes 4 256 2 131072 = 536870912 ∧
      10 * chordSummaryOnlyCacheBytes 4 256 64 24 4 3 4 4 4 3 2048 16 4 16 64 64 771 2 2 131072 <
        denseKVCacheBytes 4 256 2 131072 ∧
      12 * chordSummaryOnlyCacheBytes 4 256 64 24 4 3 4 4 4 3 2048 16 4 16 64 64 643 2 2 131072 <
        denseKVCacheBytes 4 256 2 131072) ∧
    -- 3. Uniform-FP16 (256-slot finite-horizon exact unigram table = 4096 B, valid for t ≤ 2^32)
    (chordBackboneBoundedBytes 4 256 64 24 4 3 2 2 2 1 256 16 = 251904 ∧
      chordSummaryOnlyCacheBytes 4 256 64 24 4 3 2 2 2 1 256 16 4 16 64 64 771 2 2 256 = 350592 ∧
      chordSummaryOnlyCacheBytes 4 256 64 24 4 3 2 2 2 1 256 16 4 16 64 64 771 2 2 131072 =
        50780160 ∧
      chordCertifiedResidentCacheBytes 4 256 64 24 4 3 2 2 2 1 256 16 4 16 64 64 771 2 2 131072 =
        184997888) ∧
    -- 4. Decode MACs (inclusive L_eval, box+ball 768 vs ball-only 640, rawOpenReads = 4, n_passes = 1)
    (chordDecodeMixMacs 4 256 64 24 4 3 4 16 64 64 768 1 4 256 = 339968 ∧
      denseDecodeAttnMacs 4 256 256 = 524288 ∧
      chordDecodeMixMacs 4 256 64 24 4 3 4 16 64 64 768 1 4 131072 = 25456640 ∧
      chordDecodeMixMacs 4 256 64 24 4 3 4 16 64 64 640 1 4 131072 = 21262336 ∧
      denseDecodeAttnMacs 4 256 131072 = 268435456 ∧
      10 * chordDecodeMixMacs 4 256 64 24 4 3 4 16 64 64 768 1 4 131072 <
        denseDecodeAttnMacs 4 256 131072 ∧
      12 * chordDecodeMixMacs 4 256 64 24 4 3 4 16 64 64 640 1 4 131072 <
        denseDecodeAttnMacs 4 256 131072) ∧
    -- 5. Analytical HBM traffic (matched text weights 2,385,048 B, FP32 bb R/W, freeze=6168) & launches
    (chordDecodeHBMBytes 2385048 4 256 64 24 4 3 4 4 4 96 2 12 4 16 64 64 771 2 2 1 4 6168 131072 -
      chordDecodeHBMBytes 2385048 4 256 64 24 4 3 4 4 4 96 2 2 4 16 64 64 771 2 2 1 4 6168 131072 =
        40960 ∧
      10 * chordDecodeHBMBytes 2385048 4 256 64 24 4 3 4 4 4 96 2 2 4 16 64 64 771 2 2 1 4 6168 131072 <
        denseDecodeHBMBytes 2385048 4 256 256 2 2 8 131072 ∧
      5 * chordDecodeHBMBytes 2385048 4 256 64 24 4 3 4 4 4 96 2 2 4 16 64 64 771 2 2 2 4 6168 131072 <
        denseDecodeHBMBytes 2385048 4 256 256 2 2 8 131072 ∧
      eagerLaunchCount 4 12 4 - cudaGraphLaunchCount = 51) := by
  decide

/-- **Concrete 12-Layer (`d = 768`, `H = 12`, `d_h = 64`) Routing-Table-Only Analytical Witness (`§VII.7`, B3 & B6):**
Under the **routing-table-only (stateless-value) analytical layout** (`FP32` numeric backbone
`4,460,544 B` + `3 × 2048 × 16 B` routing table `98,304 B` = `4,558,848 B`, unit-prior `b_prior = 0`,
`FP16` sem/raw/KV):
- At `L = 256`: All-VRAM Certified Resident `4,919,680 B` `<` Dense KV `9,437,184 B`.
- At `L = 131,072`: Dense KV = `4,831,838,208 B` (`4.50 GiB`) vs Backbone `4,558,848 B` (`> 1,059×`),
  All-VRAM Resident `189,304,832 B` (`> 25×`), Summary-Only `55,087,104 B` (`> 87×`, ball-only
  `46,698,496 B`, `> 103×`).
*(For the full `inference_chord_v67.py` reference layout with bounded pointer history vectors &
FP64 clocks — `> 54×` summary-only and `> 21×` resident at `128K` — see `inference_ref_impl_witness`!)* -/
theorem inference_12layer_witness :
    chordBackboneBoundedBytes 12 768 64 24 4 3 4 4 4 3 2048 16 = 4558848 ∧
    chordCertifiedResidentCacheBytes 12 768 64 24 4 3 4 4 4 3 2048 16 4 16 64 64 771 2 2 256 =
      4919680 ∧
    denseKVCacheBytes 12 768 2 256 = 9437184 ∧
    denseKVCacheBytes 12 768 2 131072 = 4831838208 ∧
    chordCertifiedResidentCacheBytes 12 768 64 24 4 3 4 4 4 3 2048 16 4 16 64 64 771 2 2 131072 =
      189304832 ∧
    chordSummaryOnlyCacheBytes 12 768 64 24 4 3 4 4 4 3 2048 16 4 16 64 64 771 2 2 131072 =
      55087104 ∧
    chordSummaryOnlyCacheBytes 12 768 64 24 4 3 4 4 4 3 2048 16 4 16 64 64 643 2 2 131072 =
      46698496 ∧
    1059 * chordBackboneBoundedBytes 12 768 64 24 4 3 4 4 4 3 2048 16 <
      denseKVCacheBytes 12 768 2 131072 ∧
    25 * chordCertifiedResidentCacheBytes 12 768 64 24 4 3 4 4 4 3 2048 16 4 16 64 64 771 2 2 131072 <
      denseKVCacheBytes 12 768 2 131072 ∧
    87 * chordSummaryOnlyCacheBytes 12 768 64 24 4 3 4 4 4 3 2048 16 4 16 64 64 771 2 2 131072 <
      denseKVCacheBytes 12 768 2 131072 ∧
    103 * chordSummaryOnlyCacheBytes 12 768 64 24 4 3 4 4 4 3 2048 16 4 16 64 64 643 2 2 131072 <
      denseKVCacheBytes 12 768 2 131072 := by
  decide

/-- **Honest Pointer-History Short-Context Inversion Witness (`§VII.7`, B1 & B6):**
Demonstrates formally why storing per-layer + terminal pointer history vectors (`N_L + 1` streams
of FP16 vectors, whether in `exact` mode or even an idealized 256-slot prefix of `bounded_o1`)
causes a short-context memory inversion at `L = 256` on BOTH Nano and 12-layer scales:
1. **Nano (`N_L = 4, d = 256`):** FP32 numeric backbone `495,616 B` + `5 × 256 × 256 × 2 = 655,360 B`
   = `1,150,976 B > 1,048,576 B` Dense FP16 KV-cache (before semantic cache or hash/clock metadata).
2. **12-Layer (`N_L = 12, d = 768`):** FP32 numeric backbone `4,460,544 B` + `13 × 256 × 768 × 2 =
   5,111,808 B` = `9,572,352 B > 9,437,184 B` Dense FP16 KV-cache.
In `bounded_o1` reference mode (`C = 2048`), the fixed pointer history amortizes away at
`L ≥ 1,250` (12-layer) and `L ≥ 1,571` (Nano) (`inference_ref_impl_crossover_theorem`). -/
theorem inference_exact_pointer_short_context_inversion_witness :
    (4 * chordLayerBackboneBytes 256 64 24 4 3 4 4 4 = 495616 ∧
      exactPointerHistoryBytes 5 256 2 256 = 655360 ∧
      4 * chordLayerBackboneBytes 256 64 24 4 3 4 4 4 + exactPointerHistoryBytes 5 256 2 256 =
        1150976 ∧
      denseKVCacheBytes 4 256 2 256 <
        4 * chordLayerBackboneBytes 256 64 24 4 3 4 4 4 + exactPointerHistoryBytes 5 256 2 256) ∧
    (12 * chordLayerBackboneBytes 768 64 24 4 3 4 4 4 = 4460544 ∧
      exactPointerHistoryBytes 13 768 2 256 = 5111808 ∧
      12 * chordLayerBackboneBytes 768 64 24 4 3 4 4 4 + exactPointerHistoryBytes 13 768 2 256 =
        9572352 ∧
      denseKVCacheBytes 12 768 2 256 <
        12 * chordLayerBackboneBytes 768 64 24 4 3 4 4 4 + exactPointerHistoryBytes 13 768 2 256) := by
  decide

end V67

end Chord
