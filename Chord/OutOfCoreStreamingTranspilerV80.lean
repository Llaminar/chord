-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.UnifiedRepresentationAndSkillTransportV73

/-!
# Chord v8.0 Module #39 — Optimal Out-of-Core RAM/SSD-to-GPU Streaming Transpiler

First-principles mathematical foundation for transpiling frontier models whose weight footprint
exceeds GPU VRAM (and even host RAM) by streaming weights from SSD/RAM into reusable double-buffered
GPU arenas while executing numerical compute on GPU (`#666`).

## Scope & Modeling Conventions
- **Logical byte cuts (`OOC01`–`OOC05`, `OOC44`, `OOC53`, `OOC56`):** Count distinct logical payload
  bytes; multiplicity and retained cache capacity are explicit inputs.
- **Constructive multi-pass impossibility (`OOC06`–`OOC09`, `OOC45`, `OOC49`–`OOC50`, `OOC57`, `OOC60`):**
  Proves that no one-pass algorithm committing layer-1 choices before observing layer `L` can solve
  global non-uniform DP FFN width allocation (`OOC07`, `OOC49`), uncompensated fixed-deletion Fisher
  selection (`OOC08`, `OOC50`, `OOC57`), or **compensated positive-definite terminal-Fisher OBS**
  over `Chord.V70.ZeroBackprop.softmaxVar` (`OOC60`).
- **Pipeline scheduling (`OOC14`–`OOC22`, `OOC43`, `OOC46`, `OOC55`, `OOC58`, `OOC61`–`OOC65`):**
  Models nonnegative integer stage durations `(H2D, Compute, D2H)` under BOTH unrestricted
  intermediate buffering (`tick`/`run`/`valid`, `OOC14`–`OOC18`, `OOC58`) AND **exact two-slot
  double-buffered input/output slot-reuse lifetimes** (`tick2`/`run2`/`valid2`, `OOC61`–`OOC65`),
  including the non-uniform counterexample (`OOC18`), the two-slot backpressure counterexamples
  (`OOC63`), componentwise optimality of `run2` (`OOC62`), exact uniform makespan (`OOC64`), and the
  monotone non-uniform double-buffered upper envelope (`OOC65`).
- **Exact-real algebraic tiling equivalence vs conditional finite-precision perturbation bounds
  (`OOC23`–`OOC34`, `OOC47`, `OOC48`, `OOC51`–`OOC52`, `OOC59`):**
  Distinguishes (i) exact-real (`ℝ`) fiberwise/microbatch/neuron/expert/vocab tiling equalities
  (zero extra real-valued KLD, importing `UnifiedRep.expertPermutation`), (ii) conditional
  finite-precision perturbation envelopes (given supplied rounding/residual/logit-discrepancy
  bounds, connecting to `DeepSeekV41.kl_tilt_identity` and `UnifiedRep.unifiedFisherCap` in `OOC29`),
  and (iii) exact algebraic dual-ridge / Woodbury / block-Schur certificates. Finite-precision
  floating-point summation is non-associative in general; bitwise equivalence requires a fixed
  reproducible reduction or exact accumulator outside these conditional envelopes.
- **Modeled single-L4 reservation ledgers (`OOC35`–`OOC42`):** Axiom-free kernel `decide` witnesses
  checking arithmetic inequalities under stipulated hardware budgets (`gpuCap = 22.5 GiB`,
  `ramCap = 53 GiB`, `diskCap = 235 GiB`) and an explicit double-buffered reservation policy
  (`N_cal = 4096`, `f_tile = 512`, `E_tile = 1`, `c_v = 1024`, `slots = 2`). These verify modeled
  arena reservations rather than measured CUDA allocator peaks, physical Colab availability,
  additional shard subdivision (e.g. Qwen3.8 PLE shards), or runtime GPU-only execution.
-/

namespace Chord.V80.OutOfCoreStreaming

open Chord.V67 Chord.V73 Chord.V70 Chord.V70.ZeroBackprop Finset

/-! ## §1. Three-Tier Memory Hierarchy, Logical Cuts, & Multi-Pass Adversaries -/

/-- Unconditional logical byte-cut lower bound: reading at least `need` and writing at least `out`
incurs at least `need.card + out.card` total bytes of I/O. -/
theorem OOC01 (need rd out wr : Finset ℕ) (hi : need ⊆ rd) (ho : out ⊆ wr) :
    need.card + out.card ≤ rd.card + wr.card :=
  Nat.add_le_add (card_le_card hi) (card_le_card ho)

/-- Exact biconditional tightness of the logical cut bound (`OOC01`): equality holds if and only if
no redundant reads or writes occur (`rd = need ∧ wr = out`). -/
theorem OOC02 (need rd out wr : Finset ℕ) (hi : need ⊆ rd) (ho : out ⊆ wr) :
    rd.card + wr.card = need.card + out.card ↔ rd = need ∧ wr = out := by
  constructor
  · intro h
    have a := card_le_card hi
    have b := card_le_card ho
    exact ⟨(eq_of_subset_of_card_le hi (by omega)).symm,
      (eq_of_subset_of_card_le ho (by omega)).symm⟩
  · rintro ⟨rfl, rfl⟩
    rfl

/-- Compulsory SSD read volume for one initial full weight scan of `w` bytes followed by `extra`
additional scans when `cache` bytes of source weights remain resident in host RAM (saturating to
zero additional reads when `cache ≥ w`). -/
def reads (w extra cache : ℕ) : ℕ := w + extra * (w - cache)

/-- Exact cache-savings conservation identity for `k + 1` scans with `c ≤ w` resident bytes. -/
theorem OOC03 (w k c : ℕ) (hc : c ≤ w) :
    reads w k c + k * c = (k + 1) * w := by
  unfold reads
  rw [add_assoc, ← Nat.mul_add, Nat.sub_add_cancel hc, Nat.add_mul, one_mul, add_comm]

/-- Zero-cache specialization: without host weight retention (`c = 0`), `k + 1` full scans read
exactly `(k + 1) * w` bytes. -/
theorem OOC04 (w k : ℕ) : reads w k 0 = (k + 1) * w := by
  simpa using OOC03 w k 0 (Nat.zero_le _)

/-- Constructive witness showing partial host-RAM caching (`c = 4` out of `w = 10`) strictly beats
uncached factor-2 re-reading (`16 < 20`). -/
theorem OOC05 : reads 10 1 4 = 16 ∧ reads 10 1 4 < 2 * 10 := by decide

/-- General prefix-indistinguishability adversary: if two instances yield identical observations
before commitment yet require distinct optimal outputs, no single-pass causal committer succeeds
on both. -/
theorem OOC06 {X Y : Type} (observe : X → Y) (a b : X) (h : observe a = observe b)
    (opt : X → ℕ) (different : opt a ≠ opt b) :
    ¬ ∃ commit : Y → ℕ, ∀ x, commit (observe x) = opt x := by
  rintro ⟨f, hf⟩
  apply different
  rw [← hf a, ← hf b, h]

/-- Two-layer global DP FFN width adversary: widths `x, y ∈ {1, 2}` with total budget `x + y ≤ 3`.
Narrowing layer 1 costs `4`; narrowing layer 2 costs `1` (`late = false`) or `9` (`late = true`). -/
def widthLoss (late : Bool) (x y : ℕ) : ℕ :=
  (if x = 1 then 4 else 0) + (if y = 1 then (if late then 9 else 1) else 0)

/-- The adversary `widthLoss` flips the unique optimal layer-1 width from `x = 2` (`late = false`)
to `x = 1` (`late = true`, i.e., `y = 2`). -/
theorem OOC07 (x y : ℕ) (hx : 1 ≤ x ∧ x ≤ 2) (hy : 1 ≤ y ∧ y ≤ 2)
    (hb : x + y ≤ 3) :
    (widthLoss false x y ≤ widthLoss false 2 1 ↔ x = 2) ∧
    (widthLoss true x y ≤ widthLoss true 1 2 ↔ y = 2) := by
  rcases hx with ⟨hx, hx'⟩
  rcases hy with ⟨hy, hy'⟩
  interval_cases x <;> interval_cases y <;> decide

/-- Integer variance numerator (`4 * softmaxVar 0 ![x, y]`) for binary perturbations under uniform
2-class softmax. -/
def binVar4 (x y : ℤ) : ℤ := 2 * (x ^ 2 + y ^ 2) - (x + y) ^ 2

/-- Strict integer Fisher variance separation (`4 < 16`) for uncompensated fixed-deletion
perturbations `(1, -1)` vs `(2, -2)` (extended to compensated positive-definite OBS in `OOC60`). -/
theorem OOC08 : binVar4 1 (-1) = 4 ∧ binVar4 2 (-2) = 16 ∧
    binVar4 1 (-1) < binVar4 2 (-2) := by decide

/-- Two-pass vs FFN-only re-read accounting: re-reading only FFN weights `f ≤ w` in Pass 2 costs
`w + f + o ≤ 2 * w + o`, attaining a `1.5×` read ratio (for `0 < w`) iff `2 * f = w`. -/
theorem OOC09 (w f o : ℕ) (hf : f ≤ w) :
    w + f + o ≤ 2 * w + o ∧ (w + f + o = 2 * w + o ↔ f = w) ∧
    (2 * (w + f) = 3 * w ↔ 2 * f = w) := by omega

/-- Exact iff crossover between SSD activation spilling (`1×` weight read + `2 * l * s` spill/reload)
and `k + 1` token-group weight re-streaming (`(k + 1) * w` weight reads). -/
theorem OOC10 (w k l s : ℕ) :
    w + 2 * l * s < (k + 1) * w ↔ 2 * l * s < k * w := by
  rw [Nat.add_mul, one_mul]
  omega

/-- Generalized crossover with common baseline I/O `base` and auxiliary metadata `(auxS, auxR)`. -/
theorem OOC11 (base spill replay auxS auxR : ℕ) :
    base + spill + auxS < base + replay + auxR ↔
      spill + auxS < replay + auxR := by omega

/-! ## §2. Fixed Arena Reservation Model & Globally Optimal Finite Tile Planner -/

/-- Fixed arena reservation formula with `slots` staging slots, independent input (`i`) and output
(`o`) tile lifetimes, live activation frames (`live`), solver scratch (`work`), and runtime
overhead (`overhead`). -/
def arena (slots i o live work overhead : ℕ) : ℕ :=
  slots * (i + o) + live + work + overhead

/-- Lower bound on any positive-slot arena reservation: the arena must be at least both a single
input+output tile pair (`i + o`) and the resident activation frame (`a`). -/
theorem OOC12 (n i o a s r : ℕ) (hn : 0 < n) :
    max (i + o) a ≤ arena n i o a s r := by
  have h := Nat.mul_le_mul_right (i + o) hn
  unfold arena
  omega

/-- Existence of a globally time-optimal feasible tiling plan over any finite candidate grid
`choices` containing at least one feasible witness `(v witness ≤ g, r witness ≤ h)`. -/
theorem OOC13 {T : Type} (choices : Finset T) (v r time : T → ℕ) (g h : ℕ)
    (witness : T) (hw : witness ∈ choices) (hv : v witness ≤ g) (hr : r witness ≤ h) :
    ∃ t ∈ choices, v t ≤ g ∧ r t ≤ h ∧
      ∀ u ∈ choices, v u ≤ g → r u ≤ h → time t ≤ time u := by
  let ok := choices.filter fun t => v t ≤ g ∧ r t ≤ h
  have hn : ok.Nonempty := ⟨witness, mem_filter.mpr ⟨hw, hv, hr⟩⟩
  obtain ⟨t, ht, hmin⟩ := exists_min_image ok time hn
  obtain ⟨h1, h2, h3⟩ := mem_filter.mp ht
  exact ⟨t, h1, h2, h3, fun u hu h4 h5 => hmin u (mem_filter.mpr ⟨hu, h4, h5⟩)⟩

/-! ## §3. Three-Machine Flow-Shop (`H2D`, `Compute`, `D2H`) & Operational Intensity

`tick`/`run`/`valid` (`OOC14`–`OOC18`, `OOC58`) model a fixed-order three-machine flow shop with
unrestricted intermediate buffering (which provides universal lower bounds for every finite-slot
policy). The exact two-slot double-buffered model enforcing `i - 2` input and output slot-release
lifetimes is formalized separately in `tick2`/`run2`/`valid2` (`OOC61`–`OOC65`). -/

/-- Stage durations or cumulative completion ticks `(t_h2d, t_compute, t_d2h)` on three machines. -/
abbrev Times := ℕ × ℕ × ℕ

/-- One greedy transition of the unrestricted-buffer 3-machine flow shop (`H2D`, `Compute`, `D2H`). -/
def tick (p t : Times) : Times :=
  let x := p.1 + t.1
  let y := max x p.2.1 + t.2.1
  (x, y, max y p.2.2 + t.2.2)

/-- Cumulative completion ticks of the unrestricted-buffer 3-machine schedule after `n` tiles. -/
def run (a : ℕ → Times) : ℕ → Times
  | 0 => (0, 0, 0)
  | n + 1 => tick (run a n) (a n)

/-- Feasibility predicate for any unrestricted-buffer 3-machine schedule `p` executing `a` in order. -/
def valid (a p : ℕ → Times) : Prop :=
  p 0 = (0, 0, 0) ∧ ∀ i,
    (p i).1 + (a i).1 ≤ (p (i + 1)).1 ∧
    max (p (i + 1)).1 (p i).2.1 + (a i).2.1 ≤ (p (i + 1)).2.1 ∧
    max (p (i + 1)).2.1 (p i).2.2 + (a i).2.2 ≤ (p (i + 1)).2.2

/-- The greedy unrestricted-buffer flow-shop schedule `run a` is always valid. -/
theorem OOC14 (a : ℕ → Times) : valid a (run a) :=
  ⟨rfl, fun _ => ⟨le_rfl, le_rfl, le_rfl⟩⟩

/-- Componentwise optimality of `run a` over all unrestricted-buffer valid schedules `p` (and hence
also a componentwise lower bound for every finite-slot double-buffered schedule; see `OOC61`). -/
theorem OOC15 (a p : ℕ → Times) (h : valid a p) (n : ℕ) :
    (run a n).1 ≤ (p n).1 ∧ (run a n).2.1 ≤ (p n).2.1 ∧ (run a n).2.2 ≤ (p n).2.2 := by
  induction n with
  | zero => simp [run, h.1]
  | succ n ih =>
    obtain ⟨hx, hy, hz⟩ := h.2 n
    have x := (Nat.add_le_add_right ih.1 (a n).1).trans hx
    have y := (Nat.add_le_add_right (max_le_max x ih.2.1) (a n).2.1).trans hy
    exact ⟨x, y, (Nat.add_le_add_right (max_le_max y ih.2.2) (a n).2.2).trans hz⟩

/-- Unconditional per-machine bottleneck lower bounds: total makespan `(run a n).2.2` is bounded
below by the cumulative work on each of the three streams (`H2D`, `Compute`, `D2H`). -/
theorem OOC16 (a : ℕ → Times) (n : ℕ) :
    (∑ i ∈ range n, (a i).1) = (run a n).1 ∧
    (∑ i ∈ range n, (a i).2.1) ≤ (run a n).2.1 ∧
    (∑ i ∈ range n, (a i).2.2) ≤ (run a n).2.2 ∧
    (run a n).1 ≤ (run a n).2.1 ∧ (run a n).2.1 ≤ (run a n).2.2 := by
  induction n with
  | zero => simp [run]
  | succ n ih =>
    simp only [sum_range_succ, run, tick]
    omega

/-- Exact closed-form completion ticks of `run` for `n + 1` uniform tiles with durations `(a, b, c)`. -/
theorem OOC17 (a b c n : ℕ) :
    run (fun _ => (a, b, c)) (n + 1) =
      (a + n * a, a + b + n * max a b, a + b + c + n * max (max a b) c) := by
  induction n with
  | zero => simp [run, tick]
  | succ n ih =>
    rw [run, ih]
    simp only [tick, Nat.succ_mul, Prod.mk.injEq]
    have h1 := Nat.mul_le_mul_left n (le_max_left a b)
    have h2 := Nat.mul_le_mul_left n (le_max_left (max a b) c)
    rcases le_total a b with h | h
    · rw [max_eq_right h] at *
      rcases le_total b c with t | t
      · rw [max_eq_right t] at *
        omega
      · rw [max_eq_left t] at *
        omega
    · rw [max_eq_left h] at *
      rcases le_total a c with t | t
      · rw [max_eq_right t] at *
        omega
      · rw [max_eq_left t] at *
        omega

/-- Constructive counterexample disproving the naïve non-uniform bound
`∑ max(a_u, b_u, c_u) + a_1 + c_K`: on tiles `(1, 10, 10)` and `(1, 1, 1)`, exact optimal
makespan is `22`, strictly exceeding `10 + 1 + 1 + 1 = 13`. -/
theorem OOC18 : (tick (tick (0, 0, 0) (1, 10, 10)) (1, 1, 1)).2.2 = 22 ∧
    10 + 1 + 1 + 1 < (22 : ℕ) := by decide

/-- Strict pipelining speedup over serialized execution `(n + 1) * (a + b + c)` for all positive
stage times and `n > 0` (`K ≥ 2` tiles). -/
theorem OOC19 (a b c n : ℕ) (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) (hn : 0 < n) :
    a + b + c + n * max (max a b) c < (n + 1) * (a + b + c) := by
  have h : max (max a b) c < a + b + c := by omega
  rw [Nat.succ_mul, add_comm (a + b + c)]
  exact Nat.add_lt_add_right (Nat.mul_lt_mul_of_pos_left h hn) _

/-- Zero-stall compute dominance on a uniform tile iff `a ≤ b ∧ c ≤ b`. -/
theorem OOC20 (a b c : ℕ) :
    max (max a b) c = b ↔ a ≤ b ∧ c ≤ b := by omega

/-- Event-driven zero-stall condition for one machine transition: zero bubble iff `ready ≤ prev`. -/
theorem OOC21 (prev ready cost : ℕ) :
    max prev ready + cost = prev + cost ↔ ready ≤ prev := by omega

/-- Exact full-duplex compute-bound operational intensity criterion (`H2D` and `D2H` overlapped on
independent bandwidths `bi, bo`). -/
theorem OOC22 (flops wi wo compute bi bo : ℝ) (hc : 0 < compute)
    (hi : 0 < bi) (ho : 0 < bo) :
    max (wi / bi) (wo / bo) ≤ flops / compute ↔
    wi * compute ≤ flops * bi ∧ wo * compute ≤ flops * bo := by
  rw [max_le_iff, div_le_div_iff₀ hi hc, div_le_div_iff₀ ho hc]

/-! ## §4. Exact-Real Algebraic Tiling Equivalence & Conditional Perturbation Envelopes

Theorems `OOC23`–`OOC28` (and `OOC59`) prove **exact real-arithmetic (`ℝ`) equivalence** under
tiling and permutation (zero extra real-valued KLD). Theorems `OOC29`–`OOC34` and `OOC47` prove
**conditional finite-precision perturbation enclosures** given supplied rounding, residual, or
logit-discrepancy bounds; they do not claim bitwise floating-point identity across non-associative
summation orders. For a nonempty vocabulary, the pairwise KL divergence between the two resulting
student distributions vanishes iff their logits differ by a constant shift (`UnifiedRep.zeroKLIffShift`);
a constant shift also preserves teacher-to-student KLD, whereas for a fixed teacher other
non-constant perturbations can also preserve teacher-to-student KLD when the signed tilt in `OOC29`
cancels the student-to-student divergence. -/

section Algebra

variable {N B : ℕ}

/-- Exact-real fiberwise tile-partition summation identity. -/
theorem OOC23 (tile : Fin N → Fin B) (v : Fin N → ℝ) :
    ∑ b, ∑ i ∈ univ with tile i = b, v i = ∑ i, v i :=
  sum_fiberwise univ tile v

/-- Exact-real microbatched Gram / cross-covariance equivalence: summing `X_b^T Y_b` over arbitrary
disjoint token tiles recovers monolithic `X^T Y` identically over `ℝ`. -/
theorem OOC24 {d r : ℕ} (tile : Fin N → Fin B) (X : Rect N d) (Y : Rect N r)
    (j : Fin d) (k : Fin r) :
    ∑ b, ∑ i ∈ univ with tile i = b, X i j * Y i k = (X.transpose * Y) j k := by
  rw [OOC23 tile (fun i => X i j * Y i k)]
  rfl

/-- Exact-real MoE expert-tile routing-permutation equivalence (directly invoking Module #37 `UR07`,
jointly permuting weights and outputs). -/
theorem OOC25 {d : ℕ} (π : Equiv.Perm (Fin N)) (w : Fin N → ℝ) (v : Fin N → Fin d → ℝ) :
    ∑ i, w (π i) • v (π i) = ∑ i, w i • v i :=
  UnifiedRep.expertPermutation π w v

/-- Exact-real row-tiled shifted log-sum-exp partition identity across arbitrary per-tile shifts
`m b` and global shift `r`. -/
theorem OOC26 (tile : Fin N → Fin B) (z : Fin N → ℝ) (m : Fin B → ℝ) (r : ℝ) :
    ∑ b, Real.exp (m b - r) *
      (∑ i ∈ univ with tile i = b, Real.exp (z i - m b)) =
      ∑ i, Real.exp (z i - r) := by
  rw [← OOC23 tile (fun i => Real.exp (z i - r))]
  refine sum_congr rfl fun b _ => ?_
  rw [mul_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [← Real.exp_add]
  congr 1
  ring

/-- Exact-real shift invariance of streamed softmax probabilities. -/
theorem OOC27 (z : Fin N → ℝ) (r : ℝ) (j : Fin N) :
    Real.exp (z j - r) / (∑ i, Real.exp (z i - r)) = softmaxVec z j := by
  simp only [Real.exp_sub, ← sum_div, softmaxVec]
  exact div_div_div_cancel_right₀ (Real.exp_pos r).ne' _ _

/-- Exact-real row-tiled full-vocabulary KL divergence reindexing identity (`0` extra real-valued
KLD relative to monolithic exact-real evaluation). -/
theorem OOC28 (tile : Fin N → Fin B) (z s : Fin N → ℝ) :
    ∑ b, ∑ i ∈ univ with tile i = b,
      softmaxVec z i * Real.log (softmaxVec z i / softmaxVec s i) = klSoftmax z s :=
  OOC23 tile _

/-- Conditional two-sided teacher-to-student KLD perturbation sandwich for any supplied logit
discrepancy `u` with oscillation bound `diamLe u R`, combining `DeepSeekV41.kl_tilt_identity`
(capturing the signed linear tilt `t`) with `UnifiedRep.unifiedFisherCap` (`UR09`). -/
theorem OOC29 (hn : 0 < N) (z s u : Fin N → ℝ) (R : ℝ) (hr : 0 < R)
    (hd : OneShotQwen35.diamLe u R) :
    let t := ∑ i, (softmaxVec z i - softmaxVec s i) * u i
    let e := klSoftmax z (s + u) - klSoftmax z s
    OneShotQwen35.phi (-R) * softmaxVar s u - t ≤ e ∧
    e ≤ min (OneShotQwen35.phi R * softmaxVar s u)
      (Real.log ((Real.exp R - 1) / R) - 1 + R / (Real.exp R - 1)) - t := by
  dsimp only
  rw [DeepSeekV41.kl_tilt_identity hn]
  have h := UnifiedRep.unifiedFisherCap hn s u R hr hd
  constructor <;> linarith [h.1, h.2]

/-- Triangle enclosure between two finite-precision evaluations `x` and `y` via supplied bounds
`e, f` against an exact real target `t`. -/
theorem OOC30 (x y t e f : ℝ) (hx : |x - t| ≤ e) (hy : |y - t| ≤ f) :
    |x - y| ≤ e + f :=
  (abs_sub_le x t y).trans (add_le_add hx (by rwa [abs_sub_comm]))

/-- Conditional scalar rearrangement lemma for regularized linear-system perturbation bounds:
given a separately established norm/residual inequality `hs : gap * err ≤ residual + dR + dG * (w + err)`
with `dG < gap`, isolates `err ≤ (residual + dR + dG * w) / (gap - dG)`. -/
theorem OOC31 (gap residual dG dR w err : ℝ) (h : dG < gap)
    (hs : gap * err ≤ residual + dR + dG * (w + err)) :
    err ≤ (residual + dR + dG * w) / (gap - dG) := by
  rw [le_div_iff₀ (sub_pos.mpr h)]
  linarith

/-- One inductive step for Higham's relative rounding error product bound. -/
theorem OOC32 (x d u g : ℝ) (hx : |x - 1| ≤ g) (hd : |d| ≤ u) :
    |x * (1 + d) - 1| ≤ g + (g + 1) * u := by
  have h : |x| ≤ g + 1 := by
    have t := abs_sub_le x 1 0
    simp only [sub_zero, abs_one] at t
    exact t.trans (by linarith)
  rw [show x * (1 + d) - 1 = (x - 1) + x * d by ring]
  apply (abs_add_le _ _).trans
  rw [abs_mul]
  exact add_le_add hx (mul_le_mul h hd (abs_nonneg _) ((abs_nonneg x).trans h))

/-- Monotonicity of Higham's `γ_k = k * u / (1 - k * u)` recursion step. -/
theorem OOC33 (u a : ℝ) (hu : 0 ≤ u) (ha : 0 ≤ a) (ht : a + u < 1) :
    a / (1 - a) + (a / (1 - a) + 1) * u ≤ (a + u) / (1 - (a + u)) := by
  have h1 : 0 < 1 - a := by linarith
  have h2 : 0 < 1 - (a + u) := by linarith
  field_simp
  nlinarith

/-- Conditional Higham product error bound `|∏ (1 + d_i) - 1| ≤ k * u / (1 - k * u)` for any
supplied finite sequence of rounding factors `|d_i| ≤ u` with `k * u < 1`. -/
theorem OOC34 (ds : List ℝ) (u : ℝ) (hu : 0 ≤ u) (hd : ∀ d ∈ ds, |d| ≤ u)
    (hk : ds.length * u < 1) :
    |(ds.map (fun d => 1 + d)).prod - 1| ≤ ds.length * u / (1 - ds.length * u) := by
  induction ds with
  | nil => simp
  | cons d ds ih =>
    simp only [List.length_cons, Nat.cast_add, Nat.cast_one, add_mul, one_mul] at hk ⊢
    have h := ih (fun e he => hd e (List.mem_cons_of_mem _ he)) (by linarith)
    rw [List.map_cons, List.prod_cons, mul_comm (1 + d)]
    exact (OOC32 _ _ _ _ h (hd d (List.mem_cons_self ..))).trans
      (OOC33 u _ hu (by positivity) hk)

end Algebra

/-! ## §5. Axiom-Free Six-Model Modeled Single-L4 Reservation Ledger (`decide`)

The definitions below stipulate assumed Colab L4 hardware budgets (`22.5 GiB` GPU, `53 GiB` host
RAM, `235 GiB` local SSD) and a fixed arena reservation model (`N_cal = 4096`, `f_tile = 512`,
`E_tile = 1`, `c_v = 1024`, `slots = 2`, `96 * d^2 + 4 GiB` solver scratch, `2 GiB` CUDA runtime
overhead, `1 GiB` host overhead). All six arithmetic witnesses verify the modeled arena reservations
with zero axioms; actual CUDA allocator peaks, physical Colab availability, secondary shard
subdivision (e.g. Qwen3.8 PLE shards), and combined input+output disk storage remain deployment
constraints outside these arithmetic witnesses. -/

/-- Exact binary gibibyte (`2^30 = 1,073,741,824` bytes). -/
def GiB : ℕ := Nat.pow 2 30

/-- Assumed single Colab L4 usable GPU VRAM budget (`22.5 GiB = 24,159,191,040` bytes). -/
def gpuCap : ℕ := 45 * GiB / 2

/-- Assumed single Colab L4 host RAM budget (`53 GiB = 56,908,316,672` bytes). -/
def ramCap : ℕ := 53 * GiB

/-- Assumed single Colab L4 local SSD budget (`235 GiB = 252,329,328,640` bytes). -/
def diskCap : ℕ := 235 * GiB

/-- Exact byte verification of the stipulated 3-tier capacity budgets. -/
theorem OOC35 :
    gpuCap = 24159191040 ∧ ramCap = 56908316672 ∧ diskCap = 252329328640 := by decide

/-- BF16 byte size of one Qwen2.5-style GQA (`g = 8`) attention mixer + 2 RMSNorms (`d`, `q`). -/
def denseMix (d q : ℕ) : ℕ :=
  let k := 8 * (d / q)
  2 * (2 * d * (d + k) + d + 2 * k + 2 * d)

/-- BF16 byte size of one full dense decoder layer (attention mixer + SwiGLU FFN of width `f`). -/
def denseBlock (d q f : ℕ) : ℕ := denseMix d q + 6 * d * f

/-- BF16 byte size of one NemoChonk-Nano-95B Gated DeltaProduct mixer tile. -/
def nanoGDP : ℕ := 2 * (3072 * (16896 + 3072 + 96) + 4 * 16896 + 1536 + 48)

/-- BF16 byte size of one full NemoChonk-Nano-95B 512-expert MoE layer (`6.51 GB` untiled). -/
def nanoMoE : ℕ := 2 * (512 * 2 * 768 * 4096 + 3072 * (512 + 2 * 768 + 2 * 4096) + 1280)

/-- `4 KiB`-page-aligned double-buffered weight slot ceiling across mixer, expert, neuron, and
vocab tiles (`O(1)` in depth `L`, expert count `E`, and vocabulary size `V`). -/
def pageSlot (mixer expert neuron vocab : ℕ) : ℕ :=
  (max (max mixer expert) (max neuron vocab) + 4095) / 4096 * 4096

/-- BF16 activation frame bytes for `N_cal = 4096` tokens, hidden width `d`, and `rails` live streams. -/
def frame (d rails : ℕ) : ℕ := 2 * 4096 * d * rails

/-- Modeled pinned host RAM arena reservation (`slots = 2`, input + output staging + paired
teacher/student activation frames). -/
def pinned (p d rails : ℕ) : ℕ := arena 2 p p (2 * frame d rails) 0 0

/-- Modeled peak GPU VRAM arena reservation (`slots = 2`, input + output slots, 4 live frames,
`96 d^2 + 4 GiB` solver workspace, `2 GiB` CUDA runtime overhead). -/
def vram (p d rails : ℕ) : ℕ := arena 2 p p (4 * frame d rails) (96 * d * d + 4 * GiB) (2 * GiB)

/-- Summary byte vector: `[params, W_in, 2*W_in, disk_free, disk_deficit, page_slot, pinned_ram,
host_reservation, gpu_reservation, 2pass_ssd_reads_with_host_cache]`. Intended domain:
`pinned p d rails + GiB ≤ ramCap` (verified explicitly in each concrete witness `OOC36`–`OOC41`). -/
def record (params p d rails : ℕ) : List ℕ :=
  let w := 2 * params
  let h := pinned p d rails + GiB
  [params, w, 2 * w, diskCap - w, w - diskCap, p, pinned p d rails, h, vram p d rails,
    reads w 1 (ramCap - h)]

/-- Axiom-free modeled reservation ledger for `Qwen2.5-14B` (`14.77B` params, `29.54 GB` BF16
> `22.5 GiB` VRAM, fully host-RAM cached across Pass 2 -> `1.00×` modeled SSD reads). -/
theorem OOC36 :
    let p := pageSlot (denseMix 5120 40) 0 (6 * 5120 * 512) (2 * 1024 * 5120)
    [denseMix 5120 40, 0, 6 * 5120 * 512, 2 * 1024 * 5120, 6 * 5120 * 13824] =
      ([125863936, 0, 15728640, 10485760, 424673280] : List ℕ) ∧
    denseBlock 5120 40 13824 = 550537216 ∧
    2 * (OneShotQwen25Dense.params 152064 5120 48 40 8 13824 2) + 48 * (6 * 5120 * 13824) = 49924384768 ∧
    record (OneShotQwen25Dense.params 152064 5120 48 40 8 13824 2) p 5120 1 =
      [14770033664, 29540067328, 59080134656, 222789261312, 0, 125865984,
       587350016, 1661091840, 9630269440, 29540067328] ∧
    pinned p 5120 1 + GiB ≤ ramCap ∧ vram p 5120 1 ≤ gpuCap := by decide

/-- Axiom-free modeled reservation ledger for `Qwen2.5-32B` (`32.76B` params, `65.53 GB` BF16
> BOTH `22.5 GiB` VRAM and `53 GiB` host RAM, `1.16×` modeled SSD reads with host cache). -/
theorem OOC37 :
    let p := pageSlot (denseMix 5120 40) 0 (6 * 5120 * 512) (2 * 1024 * 5120)
    [denseMix 5120 40, 0, 6 * 5120 * 512, 2 * 1024 * 5120, 6 * 5120 * 27648] =
      ([125863936, 0, 15728640, 10485760, 849346560] : List ℕ) ∧
    denseBlock 5120 40 27648 = 975210496 ∧
    2 * (OneShotQwen25Dense.params 152064 5120 64 40 8 27648 2) + 64 * (6 * 5120 * 27648) = 119885932544 ∧
    record (OneShotQwen25Dense.params 152064 5120 64 40 8 27648 2) p 5120 1 =
      [32763876352, 65527752704, 131055505408, 186801575936, 0, 125865984,
       587350016, 1661091840, 9630269440, 75808280576] ∧
    pinned p 5120 1 + GiB ≤ ramCap ∧ vram p 5120 1 ≤ gpuCap := by decide

/-- Axiom-free modeled reservation ledger for `Qwen2.5-72B` (`72.71B` params, `145.41 GB` BF16,
`13.38 GiB` modeled GPU reservation ≤ `22.5 GiB`). -/
theorem OOC38 :
    let p := pageSlot (denseMix 8192 64) 0 (6 * 8192 * 512) (2 * 1024 * 8192)
    [denseMix 8192 64, 0, 6 * 8192 * 512, 2 * 1024 * 8192, 6 * 8192 * 29568] =
      ([302043136, 0, 25165824, 16777216, 1453326336] : List ℕ) ∧
    denseBlock 8192 64 29568 = 1755369472 ∧
    2 * (OneShotQwen25Dense.params 152064 8192 80 64 8 29568 2) + 80 * (6 * 8192 * 29568) = 261678514176 ∧
    record (OneShotQwen25Dense.params 152064 8192 80 64 8 29568 2) p 8192 1 =
      [72706203648, 145412407296, 290824814592, 106916921344, 0, 302043136,
       1342390272, 2416132096, 14361509888, 236332630016] ∧
    pinned p 8192 1 + GiB ≤ ramCap ∧ vram p 8192 1 ≤ gpuCap := by decide

/-- Axiom-free modeled reservation ledger for `NemoChonk-Nano-95B` (`95.19B` params from
`NemoChonkNano.textCount 512`, `190.38 GB` BF16, `7.58 GiB` modeled GPU reservation with `E_tile = 1`). -/
theorem OOC39 :
    let p := pageSlot nanoGDP (2 * 2 * 768 * 4096) (4 * 3072 * 512) (2 * 1024 * 3072)
    [nanoGDP, 2 * 2 * 768 * 4096, 4 * 3072 * 512, 2 * 1024 * 3072, nanoMoE] =
      ([123411552, 12582912, 6291456, 6291456, 6505368064] : List ℕ) ∧
    record (NemoChonkNano.textCount 512) p 3072 3 =
      [95192439007, 190384878014, 380769756028, 61944450626, 0, 123412480,
       644644864, 1718386688, 8144060416, 325579826044] ∧
    pinned p 3072 3 + GiB ≤ ramCap ∧ vram p 3072 3 ≤ gpuCap := by decide

/-- Axiom-free modeled reservation ledger for `Qwen3.8-Flash-Next-180B` (`180.00B` params from
`Qwen38FlashNext.total`, `360.00 GB` BF16, `7.33 GiB` modeled GPU reservation; `107.67 GB`
local-disk input deficit over `235 GiB` explicitly reported; PLE shard subdivision is handled
separately). -/
theorem OOC40 :
    let p := pageSlot (2 * Qwen38FlashNext.gd) (2 * Qwen38FlashNext.e) (6 * 2560 * 512) (2 * 1024 * 2560)
    [2 * Qwen38FlashNext.gd, 2 * Qwen38FlashNext.e, 6 * 2560 * 512, 2 * 1024 * 2560, 2 * Qwen38FlashNext.moe] =
      ([115917248, 9830400, 7864320, 5242880, 5045621760] : List ℕ) ∧
    record Qwen38FlashNext.total p 2560 4 =
      [179999981424, 359999962848, 719999925696, 0, 107670634208, 115920896,
       631455744, 1705197568, 7870824448, 664796806592] ∧
    pinned p 2560 4 + GiB ≤ ramCap ∧ vram p 2560 4 ≤ gpuCap := by decide

/-- Axiom-free modeled reservation ledger for nominal `DeepSeek-v4.1-748B` (`552B + 196B = 748B`,
`1.496 TB` BF16, `9.00 GiB` modeled GPU reservation; `128 MiB` mixer-tile ceiling and `1` live rail
are explicit schedule assumptions, and `1.24 TB` local-disk input deficit is explicitly reported). -/
theorem OOC41 :
    let p := pageSlot (128 * Nat.pow 2 20) (6 * 5120 * 2304) (6 * 5120 * 512) (2 * 1024 * 5120)
    [128 * Nat.pow 2 20, 6 * 5120 * 2304, 6 * 5120 * 512, 2 * 1024 * 5120, 385 * (6 * 5120 * 2304)] =
      ([134217728, 70778880, 15728640, 10485760, 27249868800] : List ℕ) ∧
    record ((552 + 196) * 1000000000) p 5120 1 =
      [748000000000, 1496000000000, 2992000000000, 0, 1243670671360, 134217728,
       620756992, 1694498816, 9663676416, 2936786182144] ∧
    pinned p 5120 1 + GiB ≤ ramCap ∧ vram p 5120 1 ≤ gpuCap := by decide

/-- Cross-lane byte identities and dense-Fisher simultaneous-residency impossibility: an explicit
dense FP64 token-coupled Fisher matrix at `(N_cal = 4096, d = 5120)` takes `3,518,437,208,883,200 B`
(`3.518 PB` = `3.125 PiB`), strictly exceeding the combined 3-tier capacity
`gpuCap + ramCap + diskCap = 333,396,836,352 B` and therefore cannot be simultaneously resident
within the modeled hierarchy (motivating matrix-free JVP, diagonal, factored, or recomputed
alternatives). -/
theorem OOC42 :
    2 * Qwen38FlashNext.total + 35 * 8 = 359999963128 ∧
    NemoChonkNano.quantizedStorageBytes = 54687837630 ∧
    2 * 129280 * 5120 = (1323827200 : ℕ) ∧
    40 * 385 * (3 * 5120 * 2304) = (544997376000 : ℕ) ∧
    (384006168 + 384016682) * 256 = (196613849600 : ℕ) ∧
    DeepSeekV41.fourBankMemory 1048576 384 = 880802304 ∧
    8 * Nat.pow (4096 * 5120) 2 = (3518437208883200 : ℕ) ∧
    gpuCap + ramCap + diskCap = 333396836352 ∧
    gpuCap + ramCap + diskCap < 8 * Nat.pow (4096 * 5120) 2 := by decide

/-- Exact integer ceilings of the modeled L4 (`121 TFLOPS` BF16) compute-bound ridge intensities
(`FLOP/B`) at `1`, `5`, `16`, and `32 GB/s` transfer bandwidths (`7562.5 → 7563`, `3781.25 → 3782`). -/
theorem OOC43 : 121000 / 1 = (121000 : ℕ) ∧ 121000 / 5 = (24200 : ℕ) ∧
    (121000 + 15) / 16 = (7563 : ℕ) ∧ (121000 + 31) / 32 = (3782 : ℕ) := by decide

/-! ## §6. Structural Cut Tightness, Dual/Woodbury/Schur Certificates, & Two-Slot Pipeline -/

/-- Cache-cut complement bound: every source byte outside `cached ⊆ w` must be fetched across the
SSD cut, and fetching `w \ cached` attains the exact lower bound `w.card - cached.card`. -/
theorem OOC44 (w cached fetched : Finset ℕ) (hc : cached ⊆ w)
    (h : w ⊆ cached ∪ fetched) :
    w.card - cached.card ≤ fetched.card ∧ (w \ cached).card = w.card - cached.card := by
  have he := card_sdiff_of_subset hc
  refine ⟨?_, he⟩
  rw [← he]
  apply card_le_card
  intro x hx
  obtain ⟨h1, h2⟩ := mem_sdiff.mp hx
  exact (mem_union.mp (h h1)).resolve_left h2

/-- Finite-alphabet state-transcript counting bound: reconstructing `X` from retained state `S`
and second-pass reads `R` enforces `|X| ≤ |S| * |R|`. -/
theorem OOC45 {X S R : Type} [Fintype X] [Fintype S] [Fintype R]
    (state : X → S) (later : X → R) (emit : S → R → X)
    (h : ∀ x, emit (state x) (later x) = x) :
    Fintype.card X ≤ Fintype.card S * Fintype.card R := by
  rw [← Fintype.card_prod]
  apply Fintype.card_le_of_injective (fun x => (state x, later x))
  intro x y he
  simpa only [h] using congrArg (fun p : S × R => emit p.1 p.2) he

/-- Exact double-buffered 2-slot non-overlap certificate for periodic 3-stream execution at cadence
`m = max(a, b, c)`: adjacent tiles never collide on any stream, and both input and output slots
(`slot = i mod 2`) are released before tile `i + 2` reuses them. -/
theorem OOC46 (a b c i : ℕ) :
    let m := max (max a b) c
    i * m + a ≤ (i + 1) * m ∧ i * m + a + b ≤ (i + 1) * m + a ∧
    i * m + a + b + c ≤ (i + 1) * m + a + b ∧
    i * m + a + b ≤ (i + 2) * m ∧ i * m + a + b + c ≤ (i + 2) * m + a := by
  dsimp only
  rw [Nat.add_mul, Nat.add_mul, one_mul]
  omega

/-- Conditional normwise perturbation envelope for tiled inner products given supplied elementwise
multiplicative rounding factors `|t i - 1| ≤ g`. -/
theorem OOC47 {n : ℕ} (x y t : Fin n → ℝ) (g : ℝ) (ht : ∀ i, |t i - 1| ≤ g) :
    |(∑ i, x i * y i * t i) - ∑ i, x i * y i| ≤ g * ∑ i, |x i * y i| := by
  rw [← sum_sub_distrib, mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
  rw [show x i * y i * t i - x i * y i = (t i - 1) * (x i * y i) by ring, abs_mul]
  exact mul_le_mul_of_nonneg_right (ht i) (abs_nonneg _)

/-- Exact algebraic dual-to-primal ridge implication: given any solution `U` to the `N_cal × N_cal`
dual system `(A A^T + μ I) U = Y`, the vector `W = A^T U` satisfies the `f × f` primal normal
equation `(A^T A + μ I) W = A^T Y` identically (enabling `O(N_cal^2)` solve memory when `N_cal ≪ f`
and `A A^T` is accumulated by neuron tiles per `OOC59`). -/
theorem OOC48 {n f d : ℕ} (A : Rect n f) (Y U : Rect n d) (μ : ℝ)
    (h : (A * A.transpose + μ • (1 : Rect n n)) * U = Y) :
    (A.transpose * A + μ • (1 : Rect f f)) * (A.transpose * U) = A.transpose * Y := by
  rw [← h]
  simp only [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.one_mul,
    Matrix.mul_smul, Matrix.mul_assoc]

/-- Constructive 1-pass impossibility of irrevocable global non-uniform DP FFN width commitment. -/
theorem OOC49 :
    ¬ ∃ choose : Unit → ℕ, ∀ late : Bool, ∃ y : ℕ,
      (1 ≤ choose () ∧ choose () ≤ 2) ∧ (1 ≤ y ∧ y ≤ 2) ∧ choose () + y ≤ 3 ∧
      widthLoss late (choose ()) y ≤ widthLoss late (if late then 1 else 2)
        (if late then 2 else 1) := by
  rintro ⟨choose, h⟩
  obtain ⟨x, a, b, c, t⟩ := h false
  obtain ⟨y, d, e, f, u⟩ := h true
  have h1 := (OOC07 _ _ a b c).1.mp t
  have h2 := (OOC07 _ _ d e f).2.mp u
  omega

/-- Scaled uncompensated fixed-deletion Fisher loss on the integer binary adversary (`4` on aligned
deletion, `16` on misaligned deletion). -/
def fisherLoss (late first : Bool) : ℤ :=
  if late = first then binVar4 1 (-1) else binVar4 2 (-2)

/-- Constructive 1-pass impossibility for the uncompensated fixed-deletion integer Fisher decision
model `fisherLoss` (upgraded to full compensated positive-definite OBS in `OOC60`). -/
theorem OOC50 : ¬ ∃ commit : Unit → Bool,
    ∀ late other : Bool, fisherLoss late (commit ()) ≤ fisherLoss late other := by
  rintro ⟨commit, h⟩
  have a := h true true
  have b := h false false
  cases hc : commit () <;> simp [hc, fisherLoss, binVar4] at a b

/-- Conditional Woodbury right-inverse certificate: given `K` with `(A A^T + μ I) K = I` (`μ > 0`),
`μ⁻¹ (I - A^T K A)` is an exact right inverse of `(A^T A + μ I)`. In implementations that stream
columns of `A` without explicitly materializing `A^T K A`, diagonal OBS entries evaluate in
`O(N_cal^2)` solver memory. -/
theorem OOC51 {n f : ℕ} (A : Rect n f) (K : Rect n n) (μ : ℝ) (hp : 0 < μ)
    (hk : (A * A.transpose + μ • (1 : Rect n n)) * K = 1) :
    (A.transpose * A + μ • (1 : Rect f f)) *
      (μ⁻¹ • ((1 : Rect f f) - A.transpose * K * A)) = 1 := by
  have h := OOC48 A (1 : Rect n n) K μ hk
  rw [Matrix.mul_smul, Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc, h, Matrix.mul_one]
  rw [add_sub_cancel_left, inv_smul_smul₀ hp.ne']

/-- Exact block-Schur elimination certificate for two coupled neuron blocks `(P, Q; Q^T, D)`. -/
theorem OOC52 {m n d : ℕ} (P I : Rect m m) (Q : Rect m n) (D : Rect n n)
    (U X : Rect m d) (V Y : Rect n d) (hi : P * I = 1)
    (hy : (D - Q.transpose * I * Q) * Y = V - Q.transpose * I * U)
    (hx : X = I * (U - Q * Y)) :
    P * X + Q * Y = U ∧ Q.transpose * X + D * Y = V := by
  subst X
  constructor
  · rw [← Matrix.mul_assoc, hi, Matrix.one_mul, sub_add_cancel]
  · rw [Matrix.sub_mul, Matrix.mul_assoc (Q.transpose * I)] at hy
    rw [← Matrix.mul_assoc, Matrix.mul_sub]
    rw [sub_eq_iff_eq_add.mp hy]
    abel

/-- Single-checkpoint activation spill cut: storing and reloading every byte outside resident set
`keep ⊆ act` requires at least `2 * (act.card - keep.card)` total bytes of SSD I/O. -/
theorem OOC53 (act keep storeSet reload : Finset ℕ)
    (hk : keep ⊆ act) (hw : act ⊆ keep ∪ storeSet) (hr : act ⊆ keep ∪ reload) :
    2 * (act.card - keep.card) ≤ storeSet.card + reload.card := by
  have hw' := (OOC44 act keep storeSet hk hw).1
  have hr' := (OOC44 act keep reload hk hr).1
  omega

/-- Strict uncached multi-pass penalty: any extra full scan (`g > 0`) on a nonempty model (`w > 0`)
strictly exceeds single-pass weight I/O. -/
theorem OOC54 (w g : ℕ) (hw : 0 < w) (hg : 0 < g) :
    w < (g + 1) * w := by
  rw [Nat.succ_mul]
  have := Nat.mul_pos hg hw
  omega

/-- Shared/half-duplex bus compute-bound operational intensity criterion (`H2D + D2H` sharing bus
bandwidth `bus`). -/
theorem OOC55 (flops wi wo compute bus : ℝ) (hc : 0 < compute) (hb : 0 < bus) :
    (wi + wo) / bus ≤ flops / compute ↔ (wi + wo) * compute ≤ flops * bus :=
  div_le_div_iff₀ hb hc

/-- Multi-rescan compulsory SSD read lower bound directly linking `reads w.card k c` to the
logical byte-cut model (`OOC44`): across `1` initial scan plus `k` rescans where each rescan
caches at most `c` bytes (`cached j ⊆ w`, `(cached j).card ≤ c`), total SSD bytes read is at least
`reads w.card k c`. -/
theorem OOC56 (w init : Finset ℕ) (k c : ℕ) (cached fetched : ℕ → Finset ℕ)
    (hinit : w ⊆ init)
    (hsub : ∀ j < k, cached j ⊆ w)
    (hcap : ∀ j < k, (cached j).card ≤ c)
    (hcov : ∀ j < k, w ⊆ cached j ∪ fetched j) :
    reads w.card k c ≤ init.card + ∑ j ∈ range k, (fetched j).card := by
  unfold reads
  have h0 : w.card ≤ init.card := card_le_card hinit
  have hsum : k * (w.card - c) ≤ ∑ j ∈ range k, (fetched j).card := by
    have hconst : k * (w.card - c) = ∑ _j ∈ range k, (w.card - c) := by
      simp [sum_const, card_range]
    rw [hconst]
    refine sum_le_sum fun j hj => ?_
    have hj' : j < k := mem_range.mp hj
    have hcut := (OOC44 w (cached j) (fetched j) (hsub j hj') (hcov j hj')).1
    have hle : w.card - c ≤ w.card - (cached j).card := Nat.sub_le_sub_left (hcap j hj') w.card
    exact hle.trans hcut
  exact Nat.add_le_add h0 hsum

/-- Exact real-valued bridge connecting the integer variance formula `binVar4` (`OOC08`) directly
to `Chord.V70.ZeroBackprop.softmaxVar` on uniform 2-class logits `z = 0`:
`4 * softmaxVar 0 u = 2 * (u 0 ^ 2 + u 1 ^ 2) - (u 0 + u 1) ^ 2`, giving exact real Fisher losses
`1 < 4` on `![1, -1]` vs `![2, -2]`. -/
theorem OOC57 :
    (∀ u : Fin 2 → ℝ,
      4 * softmaxVar (fun _ : Fin 2 => (0 : ℝ)) u =
        2 * (u 0 ^ 2 + u 1 ^ 2) - (u 0 + u 1) ^ 2) ∧
    softmaxVar (fun _ : Fin 2 => (0 : ℝ)) ![1, -1] = 1 ∧
    softmaxVar (fun _ : Fin 2 => (0 : ℝ)) ![2, -2] = 4 ∧
    softmaxVar (fun _ : Fin 2 => (0 : ℝ)) ![1, -1] <
      softmaxVar (fun _ : Fin 2 => (0 : ℝ)) ![2, -2] := by
  have hgen : ∀ u : Fin 2 → ℝ,
      4 * softmaxVar (fun _ : Fin 2 => (0 : ℝ)) u =
        2 * (u 0 ^ 2 + u 1 ^ 2) - (u 0 + u 1) ^ 2 := by
    intro u
    have hs : ∀ i : Fin 2, softmaxVec (fun _ : Fin 2 => (0 : ℝ)) i = 1 / 2 := by
      intro i
      simp only [softmaxVec, Fin.sum_univ_two, Real.exp_zero]
      norm_num
    simp only [softmaxVar, softmaxMean, Fin.sum_univ_two, hs]
    ring
  have h1 : softmaxVar (fun _ : Fin 2 => (0 : ℝ)) ![1, -1] = 1 := by
    have t := hgen ![1, -1]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one] at t
    linarith
  have h2 : softmaxVar (fun _ : Fin 2 => (0 : ℝ)) ![2, -2] = 4 := by
    have t := hgen ![2, -2]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one] at t
    linarith
  exact ⟨hgen, h1, h2, by linarith⟩

/-- True monotone non-uniform upper envelope for the unrestricted-buffer schedule `run`
(complementing counterexample `OOC18`): if every tile `i ≤ n` satisfies `(a i).1 ≤ A`,
`(a i).2.1 ≤ B`, and `(a i).2.2 ≤ C`, then `(run a (n + 1)).2.2 ≤ A + B + C + n * max (max A B) C`. -/
theorem OOC58 (a : ℕ → Times) (A B C n : ℕ)
    (h : ∀ i ≤ n, (a i).1 ≤ A ∧ (a i).2.1 ≤ B ∧ (a i).2.2 ≤ C) :
    (run a (n + 1)).2.2 ≤ A + B + C + n * max (max A B) C := by
  have hmono : ∀ k ≤ n + 1,
      (run a k).1 ≤ (run (fun _ => (A, B, C)) k).1 ∧
      (run a k).2.1 ≤ (run (fun _ => (A, B, C)) k).2.1 ∧
      (run a k).2.2 ≤ (run (fun _ => (A, B, C)) k).2.2 := by
    intro k
    induction k with
    | zero => intro _; simp [run]
    | succ k ih =>
      intro hk
      obtain ⟨h1, h2, h3⟩ := ih (by omega)
      obtain ⟨ha, hb, hc⟩ := h k (by omega)
      simp only [run, tick]
      have hx : (run a k).1 + (a k).1 ≤ (run (fun _ => (A, B, C)) k).1 + A :=
        Nat.add_le_add h1 ha
      have hy : max ((run a k).1 + (a k).1) (run a k).2.1 + (a k).2.1 ≤
          max ((run (fun _ => (A, B, C)) k).1 + A) (run (fun _ => (A, B, C)) k).2.1 + B :=
        Nat.add_le_add (max_le_max hx h2) hb
      have hz : max (max ((run a k).1 + (a k).1) (run a k).2.1 + (a k).2.1) (run a k).2.2 + (a k).2.2 ≤
          max (max ((run (fun _ => (A, B, C)) k).1 + A) (run (fun _ => (A, B, C)) k).2.1 + B)
            (run (fun _ => (A, B, C)) k).2.2 + C :=
        Nat.add_le_add (max_le_max hy h3) hc
      exact ⟨hx, hy, hz⟩
  have hfin := (hmono (n + 1) le_rfl).2.2
  rw [OOC17 A B C n] at hfin
  exact hfin

/-- Exact-real neuron-tiled dual Gram equivalence (`A A^T = ∑_t A_t A_t^T`), directly linking
neuron-tiled FFN streaming (`f_tile = 512`) to the algebraic dual ridge (`OOC48`) and Woodbury
(`OOC51`) certificates over `ℝ`. -/
theorem OOC59 {n f T : ℕ} (tile : Fin f → Fin T) (A : Rect n f) (i k : Fin n) :
    ∑ t, ∑ j ∈ univ with tile j = t, A i j * A k j = (A * A.transpose) i k := by
  rw [OOC23 tile (fun j => A i j * A k j)]
  rfl

/-- Two-observation positive-definite terminal-Fisher quadratic over `Chord.V70.ZeroBackprop.softmaxVar`:
- `late = false` induces `H_0 = diag(1, 4)` via token-1 sensitivity `1` on coord `0` and token-2
  sensitivity `2` on coord `1` (`obsFisherQuad false x y = x^2 + 4 y^2`),
- `late = true` induces `H_1 = diag(4, 1)` (`obsFisherQuad true x y = 4 x^2 + y^2`). -/
noncomputable def obsFisherQuad (late : Bool) (x y : ℝ) : ℝ :=
  if late then
    softmaxVar (fun _ : Fin 2 => (0 : ℝ)) ![2 * x, -(2 * x)] +
      softmaxVar (fun _ : Fin 2 => (0 : ℝ)) ![y, -y]
  else
    softmaxVar (fun _ : Fin 2 => (0 : ℝ)) ![x, -x] +
      softmaxVar (fun _ : Fin 2 => (0 : ℝ)) ![2 * y, -(2 * y)]

/-- Constructive 1-pass impossibility of **compensated** positive-definite terminal-Fisher OBS:
even allowing arbitrary real compensation on the surviving coordinate (`y ∈ ℝ` when deleting
coord `0` via `x = -1`, or `x ∈ ℝ` when deleting coord `1` via `y = -1`), the exact constrained
OBS minimum is `1` vs `4` under `late = false` and `4` vs `1` under `late = true`, so no 1-pass
prefix committer can select a compensated-OBS-optimal deletion coordinate on both instances. -/
theorem OOC60 :
    (∀ x y : ℝ, obsFisherQuad false x y = x ^ 2 + 4 * y ^ 2 ∧
      obsFisherQuad true x y = 4 * x ^ 2 + y ^ 2) ∧
    (∀ y : ℝ, (1 : ℝ) ≤ obsFisherQuad false (-1) y) ∧
    (∀ x : ℝ, (4 : ℝ) ≤ obsFisherQuad false x (-1)) ∧
    (∀ y : ℝ, (4 : ℝ) ≤ obsFisherQuad true (-1) y) ∧
    (∀ x : ℝ, (1 : ℝ) ≤ obsFisherQuad true x (-1)) ∧
    obsFisherQuad false (-1) 0 = 1 ∧ obsFisherQuad true 0 (-1) = 1 ∧
    ¬ ∃ commit : Unit → Bool, ∀ late : Bool,
      ∃ comp : ℝ,
        (if commit () then obsFisherQuad late comp (-1) else obsFisherQuad late (-1) comp) ≤
          (if late then obsFisherQuad late 0 (-1) else obsFisherQuad late (-1) 0) := by
  have hform : ∀ x y : ℝ, obsFisherQuad false x y = x ^ 2 + 4 * y ^ 2 ∧
      obsFisherQuad true x y = 4 * x ^ 2 + y ^ 2 := by
    intro x y
    have hs : ∀ t : ℝ, softmaxVar (fun _ : Fin 2 => (0 : ℝ)) ![t, -t] = t ^ 2 := by
      intro t
      have h := OOC57.1 ![t, -t]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one] at h
      linarith
    constructor <;> simp only [obsFisherQuad, Bool.false_eq_true, ↓reduceIte, hs] <;> ring
  have hf0 : ∀ y : ℝ, (1 : ℝ) ≤ obsFisherQuad false (-1) y := fun y => by
    rw [(hform (-1) y).1]; nlinarith [sq_nonneg y]
  have hf1 : ∀ x : ℝ, (4 : ℝ) ≤ obsFisherQuad false x (-1) := fun x => by
    rw [(hform x (-1)).1]; nlinarith [sq_nonneg x]
  have ht0 : ∀ y : ℝ, (4 : ℝ) ≤ obsFisherQuad true (-1) y := fun y => by
    rw [(hform (-1) y).2]; nlinarith [sq_nonneg y]
  have ht1 : ∀ x : ℝ, (1 : ℝ) ≤ obsFisherQuad true x (-1) := fun x => by
    rw [(hform x (-1)).2]; nlinarith [sq_nonneg x]
  have hoptF : obsFisherQuad false (-1) 0 = 1 := by rw [(hform (-1) 0).1]; ring
  have hoptT : obsFisherQuad true 0 (-1) = 1 := by rw [(hform 0 (-1)).2]; ring
  refine ⟨hform, hf0, hf1, ht0, ht1, hoptF, hoptT, ?_⟩
  rintro ⟨commit, hc⟩
  cases h : commit ()
  · obtain ⟨comp, hle⟩ := hc true
    simp only [h, Bool.false_eq_true, ↓reduceIte, hoptT] at hle
    linarith [ht0 comp]
  · obtain ⟨comp, hle⟩ := hc false
    simp only [h, Bool.false_eq_true, ↓reduceIte, hoptF] at hle
    linarith [hf1 comp]

/-- One greedy transition of the **exact two-slot double-buffered** 3-machine pipeline given the
immediately preceding tile completion `prev` (`i - 1`) and two-back completion `older` (`i - 2`):
input slot reuse waits for `older.2.1` (`Compute_{i-2}`), and output slot reuse waits for
`older.2.2` (`D2H_{i-2}`). -/
def tick2 (prev older t : Times) : Times :=
  let h := max prev.1 older.2.1 + t.1
  let c := max (max h prev.2.1) older.2.2 + t.2.1
  (h, c, max c prev.2.2 + t.2.2)

/-- Exact two-slot double-buffered completion ticks after `n` tiles (with zero completion times for
nonpositive tile indices). -/
def run2 (a : ℕ → Times) : ℕ → Times
  | 0 => (0, 0, 0)
  | 1 => tick2 (0, 0, 0) (0, 0, 0) (a 0)
  | n + 2 => tick2 (run2 a (n + 1)) (run2 a n) (a (n + 1))

/-- Exact feasibility predicate for any two-slot double-buffered 3-machine schedule `p`: in addition
to single-machine serialization and intra-tile ordering (`valid`), every tile `i + 1` must wait for
tile `i - 1`'s compute completion before acquiring input slot `(i + 1) mod 2` and for tile `i - 1`'s
D2H completion before acquiring output slot `(i + 1) mod 2`. -/
def valid2 (a p : ℕ → Times) : Prop :=
  p 0 = (0, 0, 0) ∧
  (p 0).1 + (a 0).1 ≤ (p 1).1 ∧
  max (p 1).1 (p 0).2.1 + (a 0).2.1 ≤ (p 1).2.1 ∧
  max (p 1).2.1 (p 0).2.2 + (a 0).2.2 ≤ (p 1).2.2 ∧
  ∀ i,
    max (p (i + 1)).1 (p i).2.1 + (a (i + 1)).1 ≤ (p (i + 2)).1 ∧
    max (max (p (i + 2)).1 (p (i + 1)).2.1) (p i).2.2 + (a (i + 1)).2.1 ≤ (p (i + 2)).2.1 ∧
    max (p (i + 2)).2.1 (p (i + 1)).2.2 + (a (i + 1)).2.2 ≤ (p (i + 2)).2.2

/-- The greedy two-slot double-buffered schedule `run2 a` satisfies `valid2`, and EVERY two-slot
valid schedule `p` is also valid under the unrestricted-buffer predicate `valid`. -/
theorem OOC61 (a : ℕ → Times) :
    valid2 a (run2 a) ∧ ∀ p, valid2 a p → valid a p := by
  constructor
  · refine ⟨rfl, ?_, ?_, ?_, fun i => ⟨le_rfl, le_rfl, le_rfl⟩⟩
    · simp [run2, tick2]
    · simp [run2, tick2]
    · simp [run2, tick2]
  · intro p hp
    refine ⟨hp.1, fun i => ?_⟩
    cases i with
    | zero => exact ⟨hp.2.1, hp.2.2.1, hp.2.2.2.1⟩
    | succ j =>
      obtain ⟨h1, h2, h3⟩ := hp.2.2.2.2 j
      exact ⟨(Nat.add_le_add_right (le_max_left _ _) _).trans h1,
        (Nat.add_le_add_right (le_max_left _ _) _).trans h2, h3⟩

/-- Componentwise global optimality of `run2 a` over ALL valid two-slot double-buffered schedules `p`
at every tile index `n`. -/
theorem OOC62 (a p : ℕ → Times) (hp : valid2 a p) (n : ℕ) :
    (run2 a n).1 ≤ (p n).1 ∧ (run2 a n).2.1 ≤ (p n).2.1 ∧ (run2 a n).2.2 ≤ (p n).2.2 := by
  have hpair : ∀ k,
      ((run2 a k).1 ≤ (p k).1 ∧ (run2 a k).2.1 ≤ (p k).2.1 ∧ (run2 a k).2.2 ≤ (p k).2.2) ∧
      ((run2 a (k + 1)).1 ≤ (p (k + 1)).1 ∧ (run2 a (k + 1)).2.1 ≤ (p (k + 1)).2.1 ∧
        (run2 a (k + 1)).2.2 ≤ (p (k + 1)).2.2) := by
    intro k
    induction k with
    | zero =>
      refine ⟨by simp [run2, hp.1], ?_⟩
      have h0 : p 0 = (0, 0, 0) := hp.1
      have ha := hp.2.1
      have hb := hp.2.2.1
      have hc := hp.2.2.2.1
      rw [h0] at ha hb hc
      simp only [run2, tick2, Nat.zero_add] at ha hb hc ⊢
      omega
    | succ k ih =>
      obtain ⟨hprev2, hprev1⟩ := ih
      refine ⟨hprev1, ?_⟩
      obtain ⟨hh, hc, hd⟩ := hp.2.2.2.2 k
      simp only [run2, tick2]
      have hx : max (run2 a (k + 1)).1 (run2 a k).2.1 + (a (k + 1)).1 ≤ (p (k + 2)).1 :=
        (Nat.add_le_add_right (max_le_max hprev1.1 hprev2.2.1) _).trans hh
      have hy : max (max (max (run2 a (k + 1)).1 (run2 a k).2.1 + (a (k + 1)).1)
          (run2 a (k + 1)).2.1) (run2 a k).2.2 + (a (k + 1)).2.1 ≤ (p (k + 2)).2.1 :=
        (Nat.add_le_add_right (max_le_max (max_le_max hx hprev1.2.1) hprev2.2.2) _).trans hc
      have hz : max (max (max (max (run2 a (k + 1)).1 (run2 a k).2.1 + (a (k + 1)).1)
          (run2 a (k + 1)).2.1) (run2 a k).2.2 + (a (k + 1)).2.1)
          (run2 a (k + 1)).2.2 + (a (k + 1)).2.2 ≤ (p (k + 2)).2.2 :=
        (Nat.add_le_add_right (max_le_max hy hprev1.2.2) _).trans hd
      exact ⟨hx, hy, hz⟩
  exact (hpair n).1

/-- Kernel-verified witnesses separating exact two-slot double buffering (`run2` = `23` ticks) from
unrestricted buffering (`run` = `14` ticks) on BOTH input-slot backpressure
`(1,10,1),(1,1,1),(10,1,1)` and output-slot backpressure `(1,1,10),(1,1,1),(1,10,1)`. -/
theorem OOC63 :
    let inp : ℕ → Times := fun i => if i = 0 then (1, 10, 1) else if i = 1 then (1, 1, 1) else (10, 1, 1)
    let outp : ℕ → Times := fun i => if i = 0 then (1, 1, 10) else if i = 1 then (1, 1, 1) else (1, 10, 1)
    (run inp 3).2.2 = 14 ∧ (run2 inp 3).2.2 = 23 ∧
    (run outp 3).2.2 = 14 ∧ (run2 outp 3).2.2 = 23 := by decide

/-- Exact uniform two-slot double-buffered makespan: via `OOC15`+`OOC17` (lower bound) and the
periodic `valid2` schedule from `OOC46` + `OOC62` (upper bound), `run2` achieves the exact same
uniform optimal makespan `a + b + c + n * max (max a b) c` with strictly two input and two output
slots! -/
theorem OOC64 (a b c n : ℕ) :
    (run2 (fun _ => (a, b, c)) (n + 1)).2.2 = a + b + c + n * max (max a b) c := by
  let m := max (max a b) c
  let sched : ℕ → Times := fun k =>
    match k with
    | 0 => (0, 0, 0)
    | j + 1 => (j * m + a, j * m + a + b, j * m + a + b + c)
  have hvalid2 : valid2 (fun _ => (a, b, c)) sched := by
    refine ⟨rfl, ?_, ?_, ?_, fun i => ?_⟩
    · simp [sched]
    · simp [sched]
    · simp [sched]
    · have h46 := OOC46 a b c i
      dsimp only [sched]
      have hprev : i * m + a ≤ (i + 1) * m := h46.1
      have hcomp : i * m + a + b ≤ (i + 1) * m + a := h46.2.1
      have hd2h : i * m + a + b + c ≤ (i + 1) * m + a + b := h46.2.2.1
      have hslot_in : (sched i).2.1 ≤ (i + 1) * m := by
        cases i with
        | zero => simp [sched]
        | succ j => exact (OOC46 a b c j).2.2.2.1
      have hslot_out : (sched i).2.2 ≤ (i + 1) * m + a := by
        cases i with
        | zero => simp [sched]
        | succ j => exact (OOC46 a b c j).2.2.2.2
      dsimp only [sched] at hslot_in hslot_out ⊢
      refine ⟨?_, ?_, ?_⟩
      · omega
      · omega
      · omega
  have hup : (run2 (fun _ => (a, b, c)) (n + 1)).2.2 ≤ a + b + c + n * m := by
    have hopt := (OOC62 (fun _ => (a, b, c)) sched hvalid2 (n + 1)).2.2
    simp only [sched] at hopt
    omega
  have hlo : a + b + c + n * m ≤ (run2 (fun _ => (a, b, c)) (n + 1)).2.2 := by
    have hv : valid (fun _ => (a, b, c)) (run2 (fun _ => (a, b, c))) :=
      (OOC61 (fun _ => (a, b, c))).2 _ (OOC61 (fun _ => (a, b, c))).1
    have hlow := (OOC15 (fun _ => (a, b, c)) (run2 (fun _ => (a, b, c))) hv (n + 1)).2.2
    rw [OOC17 a b c n] at hlow
    exact hlow
  exact le_antisymm hup hlo

/-- Exact monotone non-uniform two-slot double-buffered upper envelope: if every tile `i ≤ n` has
stage durations bounded by `(A, B, C)`, then `run2 a` finishes no later than
`A + B + C + n * max (max A B) C`. -/
theorem OOC65 (a : ℕ → Times) (A B C n : ℕ)
    (h : ∀ i ≤ n, (a i).1 ≤ A ∧ (a i).2.1 ≤ B ∧ (a i).2.2 ≤ C) :
    (run2 a (n + 1)).2.2 ≤ A + B + C + n * max (max A B) C := by
  have hmono : ∀ k ≤ n,
      ((run2 a k).1 ≤ (run2 (fun _ => (A, B, C)) k).1 ∧
       (run2 a k).2.1 ≤ (run2 (fun _ => (A, B, C)) k).2.1 ∧
       (run2 a k).2.2 ≤ (run2 (fun _ => (A, B, C)) k).2.2) ∧
      ((run2 a (k + 1)).1 ≤ (run2 (fun _ => (A, B, C)) (k + 1)).1 ∧
       (run2 a (k + 1)).2.1 ≤ (run2 (fun _ => (A, B, C)) (k + 1)).2.1 ∧
       (run2 a (k + 1)).2.2 ≤ (run2 (fun _ => (A, B, C)) (k + 1)).2.2) := by
    intro k
    induction k with
    | zero =>
      intro hk
      obtain ⟨ha, hb, hc⟩ := h 0 hk
      refine ⟨by simp [run2], ?_⟩
      simp only [run2, tick2]
      omega
    | succ k ih =>
      intro hk
      obtain ⟨hp2, hp1⟩ := ih (by omega)
      obtain ⟨ha, hb, hc⟩ := h (k + 1) hk
      refine ⟨hp1, ?_⟩
      simp only [run2, tick2]
      have hx : max (run2 a (k + 1)).1 (run2 a k).2.1 + (a (k + 1)).1 ≤
          max (run2 (fun _ => (A, B, C)) (k + 1)).1 (run2 (fun _ => (A, B, C)) k).2.1 + A :=
        Nat.add_le_add (max_le_max hp1.1 hp2.2.1) ha
      have hy : max (max (max (run2 a (k + 1)).1 (run2 a k).2.1 + (a (k + 1)).1)
            (run2 a (k + 1)).2.1) (run2 a k).2.2 + (a (k + 1)).2.1 ≤
          max (max (max (run2 (fun _ => (A, B, C)) (k + 1)).1 (run2 (fun _ => (A, B, C)) k).2.1 + A)
            (run2 (fun _ => (A, B, C)) (k + 1)).2.1) (run2 (fun _ => (A, B, C)) k).2.2 + B :=
        Nat.add_le_add (max_le_max (max_le_max hx hp1.2.1) hp2.2.2) hb
      have hz : max (max (max (max (run2 a (k + 1)).1 (run2 a k).2.1 + (a (k + 1)).1)
            (run2 a (k + 1)).2.1) (run2 a k).2.2 + (a (k + 1)).2.1)
            (run2 a (k + 1)).2.2 + (a (k + 1)).2.2 ≤
          max (max (max (max (run2 (fun _ => (A, B, C)) (k + 1)).1
            (run2 (fun _ => (A, B, C)) k).2.1 + A) (run2 (fun _ => (A, B, C)) (k + 1)).2.1)
            (run2 (fun _ => (A, B, C)) k).2.2 + B)
            (run2 (fun _ => (A, B, C)) (k + 1)).2.2 + C :=
        Nat.add_le_add (max_le_max hy hp1.2.2) hc
      exact ⟨hx, hy, hz⟩
  have hfin := (hmono n le_rfl).2.2.2
  rw [OOC64 A B C n] at hfin
  exact hfin

end Chord.V80.OutOfCoreStreaming
