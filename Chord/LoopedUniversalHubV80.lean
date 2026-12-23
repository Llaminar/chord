-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.DerivedLedgerAndExecutableHubV80
import Chord.NativeMTPKernelV80

/-!
# Chord v8.0 Module #56 — Looped Transformers in `UniversalHub` and `ExecutableHub`

Structured loop programs `(prelude, body, K, coda)` over the existing flat `HubSpec`
operation language and over executable references into a stored `Net`, together with
the causal-memory semantics of looped execution, hardware residency arithmetic, and the
certified Dense → Looped transport bridge.

## Main results

* **Programs and erasure.** `copyAt`, `mapCode`, `charges` (stored tariff is independent of
  `K`, executed tariff is linear), `hookCost` (per-iteration modulation is additively priced),
  `erasure` and `evalUnrolled` (structured execution equals `evalRailsFrom` of the expanded
  network), `logits`, and `reinject` (legal two-rail anchor reinjection through `mixStep`).
* **Mode L1 (private logical-iteration state).** `missing` (no universal state-copy
  completion), `ghost` (exact softmax read error under an incorrect historical value).
* **Mode L2 (commit-on-exit).** `causal`, `pageCount`, `heterogeneous`, `masked`,
  `batchExit`, `demoRow`.
* **Mode L3 (Chord hybrid latent loop).** `retrievalCount` (stride-`s` retrieval issues
  exactly `⌈K/s⌉` calls), `twice` (the repository Delta write is not idempotent),
  `affineRepeat` (closed form of `K` persistent inner writes), `singleWrite` (exact
  condition for `K` inner writes to equal one public write).
* **Mode L4 (immutable public entry).** `entryExit`, `isolatedPolicies` (public state and
  history are invariant under *arbitrary* changes of private dynamics, stopping rule and
  cap), `isolated`, `isolatedWitness` (private states genuinely differ).
* **Mode L4+ (certified public projection).** `full` (forced-depth reference),
  `spinNever`, `forcedState`, `certifiedPublish` (run-reachable certificate),
  `floorStable`, `floorSharp`, `codeStable` (dual-norm boundary certificate),
  `quantizedPublish` (adaptive early exit commits exactly the forced full-depth history),
  `floorWitness`, `fullDepthWitness`.
* **Rooflines and capacity.** `fits`, `ridge`, `traffic`, `devices`, `ffnAffine`,
  `compact`, `ffnWidth`, `compactResident` (the `22,065,152 B` two-block W8 private body
  satisfies a declared `32 MB` capacity constraint; under *ideal full retention* its
  compulsory off-chip body traffic is independent of the loop count).
* **Dense → Looped transport.** `residual`, `residualObserved`, `residualTight` (the finite
  residual stopping certificate is attained), `conflict`, `modulation`, `transported`,
  `transportedExpanded`, `channel`.
* **Seven-architecture bridge.** `readyPower`, `routePower`, `certifiedRepeat`,
  `loopZExpanded`, `sampling`,
  and `sevenLoopedHubBridge`, inherited transitively from `NativeMTPKernel.sevenNative`
  across every member of `DenseAttentionBridge.family`.

No checkpoint quality, silicon residency, or Nsight efficiency is claimed; hardware results
are exact integer identities and thresholds over declared byte prices.
-/

namespace Chord.V80.LoopedUniversalHub
noncomputable section
open Chord Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V73 Chord.V73.UnifiedRep
open ParetoHub ExecutableHub DenseAttentionBridge DecodeRegimeOptimization
open NativeMTPKernel PromptSubcircuitAndMTP

variable {d v L : ℕ} {α β X : Type}

/-! ## 1. Structured loop programs -/

/-- A structured loop program: run `prelude`, then `loops` copies of `body`, then `coda`.
Instantiated at `Op` it is an architectural shape; at `Fin L` it references stored stages. -/
structure LoopProgram (A : Type := Op) where
  /-- Operations executed once before the loop. -/
  prelude : List A
  /-- The shared loop body. -/
  body : List A
  /-- Number of body repetitions `K`. -/
  loops : ℕ
  /-- Operations executed once after the loop. -/
  coda : List A

/-- `copies xs k` is the `k`-fold concatenation `xs ++ ⋯ ++ xs`. -/
def copies (xs : List α) : ℕ → List α
  | 0 => []
  | k+1 => copies xs k ++ xs

/-- Erasure of a structured program to its flat unrolled operation list. -/
def unroll (p : LoopProgram α) :=
  p.prelude ++ copies p.body p.loops ++ p.coda

/-- Every occurrence of a body position in the unrolled list selects the same stored
program element. -/
theorem copyAt (p : LoopProgram α) (k : ℕ) (hk : k < p.loops) (i : Fin p.body.length)
    (hi : p.prelude.length + k*p.body.length + i.val < (unroll p).length) :
    (unroll p)[p.prelude.length + k*p.body.length + i.val] = p.body[i.val] := by
  have len (n : ℕ) : (copies p.body n).length = n*p.body.length := by
    induction n with
    | zero => simp [copies]
    | succ n ih => rw [copies, List.length_append, ih, Nat.succ_mul]
  have part (n : ℕ) : copies p.body (k+1+n) = copies p.body k ++ (p.body ++ copies p.body n) := by
    induction n with
    | zero => simp [copies]
    | succ n ih => rw [Nat.add_succ, copies, ih]; simp only [copies, List.append_assoc]
  obtain ⟨n,hn⟩ := Nat.exists_eq_add_of_le hk
  have e : unroll p = (p.prelude ++ copies p.body k) ++ (p.body ++ (copies p.body n ++ p.coda)) := by
    rw [unroll, hn, part]; simp [List.append_assoc]
  simp only [e] at hi ⊢
  rw [List.getElem_append_right (by simp [len])]
  simp only [List.length_append, len, Nat.add_sub_cancel_left, List.getElem_append_left i.isLt]

/-- Relabel every element of a loop program through `f`, keeping the loop count. -/
def relabel (f : α → β) (p : LoopProgram α) : LoopProgram β :=
  ⟨p.prelude.map f, p.body.map f, p.loops, p.coda.map f⟩

/-- Relabeling commutes with unrolling. -/
theorem mapCode (f : α → β) (p : LoopProgram α) :
    (unroll p).map f = unroll (relabel f p) := by
  have h (k : ℕ) : (copies p.body k).map f = copies (p.body.map f) k := by
    induction k with
    | zero => rfl
    | succ k ih => simp only [copies, List.map_append, ih]
  simp only [unroll, relabel, List.map_append, h]

/-- Stored template tariff: each template position is priced once, independent of `K`. -/
def stored (w : α → ℕ) (p : LoopProgram α) :=
  tally w p.prelude + tally w p.body + tally w p.coda

/-- **Storage–execution separation.** The stored tariff does not depend on the loop
count, while the executed tariff is `T(P) + K·T(B) + T(C)`. -/
theorem charges (p : LoopProgram α) (w : α → ℕ) (k : ℕ) :
    stored w {p with loops := k} = stored w p ∧
    tally w (unroll p) = tally w p.prelude + p.loops * tally w p.body + tally w p.coda := by
  have add (x y : List α) : tally w (x ++ y) = tally w x + tally w y := by
    induction x with
    | nil => simp [tally]
    | cons a x ih => simp [tally, Nat.add_assoc] at ih ⊢; rw [ih]
  have h (n : ℕ) : tally w (copies p.body n) = n * tally w p.body := by
    induction n with
    | zero => simp [copies, tally]
    | succ n ih => rw [copies, add, ih, Nat.succ_mul]
  exact ⟨rfl, by rw [unroll, add, add, h]⟩

/-- Body visits interleaved with per-iteration modulation hooks `B D₀ B D₁ ⋯ B D_{K-1}`. -/
def visits (body : List α) (hook : ℕ → List α) : ℕ → List α
  | 0 => []
  | k+1 => visits body hook k ++ body ++ hook k

/-- Unrolled code of a modulated loop program. -/
def modCode (p : LoopProgram α) (hook : ℕ → List α) :=
  p.prelude ++ visits p.body hook p.loops ++ p.coda

/-- Empty modulation recovers the ordinary unroll; nonempty hooks are additively priced. -/
theorem hookCost (p : LoopProgram α) (hook : ℕ → List α) (w : α → ℕ) :
    modCode p (fun _ => []) = unroll p ∧
    tally w (modCode p hook) =
      tally w (unroll p) + ∑ k ∈ Finset.range p.loops, tally w (hook k) := by
  have append (x y : List α) : tally w (x ++ y) = tally w x + tally w y := by
    induction x with
    | nil => simp [tally]
    | cons a x ih => simp [tally, Nat.add_assoc] at ih ⊢; rw [ih]
  have zero (n : ℕ) : visits p.body (fun _ => []) n = copies p.body n := by
    induction n with
    | zero => rfl
    | succ n ih => simp [visits, copies, ih]
  have cost (n : ℕ) : tally w (visits p.body hook n) =
      tally w (copies p.body n) + ∑ k ∈ Finset.range n, tally w (hook k) := by
    induction n with
    | zero => simp [visits, copies]
    | succ n ih => simp only [visits, copies, append, ih, Finset.sum_range_succ]; omega
  constructor
  · simp only [modCode, unroll, zero]
  · simp only [modCode, unroll, append, cost]
    omega

/-! ## 2. Executable loop semantics -/

/-- A certified hub model together with an executable loop program over its stages. -/
structure LoopedHubModel (H : HubSpec) where
  /-- The underlying certified executable hub model. -/
  model : HubModel H
  /-- Loop program referencing positions of the stored stage list. -/
  code : LoopProgram (Fin H.ops.length)

/-- Expand a stored network along a stage-reference loop program: stage and link `i` of
the result are the stored stage and link referenced by `(unroll p)[i]`. -/
def expand (M : Net d v L) (p : LoopProgram (Fin L)) : Net d v (unroll p).length :=
  ⟨M.rails, M.railsPos, M.banks, M.pool, fun i => M.stages ((unroll p).get i),
   fun h i => M.links h ((unroll p).get i), M.tables, M.tied, M.dense, M.tails,
   M.embed, M.headLex, M.bias, M.draft, M.draftHeads, M.chunk, M.o6⟩

/-- The expanded network erases to the intended unrolled operation list. -/
theorem erasure (M : Net d v L) (p : LoopProgram (Fin L)) :
    (expand M p).spec.ops = unroll (relabel (tag ∘ M.stages) p) := by
  rw [← mapCode]
  change List.ofFn ((tag ∘ M.stages) ∘ (unroll p).get) = _
  rw [← List.map_ofFn, List.ofFn_get]

/-- Complete rail stream of a network: position ↦ rail state. -/
abbrev Flow (N : Net d v L) := ℕ → RailState N.rails d

/-- Execute `n` consecutive global stages of `N` starting at clock `j`. -/
def segment (N : Net d v L) (c : Context v) (j : ℕ) (x : Flow N) : ℕ → Flow N
  | 0 => x
  | n+1 => let y := segment N c j x n
           if h : j+n < L then advance N c ⟨j+n,h⟩ y else y

/-- Run a prelude of length `a` followed by `k` body segments of length `b`. -/
def passes (N : Net d v L) (c : Context v) (x : Flow N) (a b : ℕ) : ℕ → Flow N
  | 0 => segment N c 0 x a
  | k+1 => segment N c (a+k*b) (passes N c x a b k) b

/-- Structured looped evaluation: prelude, `K` body passes and coda on the expansion. -/
def evalLooped (M : Net d v L) (p : LoopProgram (Fin L)) (c : Context v)
    (x : Flow M) : Flow M :=
  let N := expand M p
  let a := p.prelude.length
  let b := p.body.length
  segment N c (a+p.loops*b) (passes N c x a b p.loops) p.coda.length

/-- **Exact structured execution.** Looped evaluation equals `evalRailsFrom` of the
expanded network over the full unrolled length. -/
theorem evalUnrolled (M : Net d v L) (p : LoopProgram (Fin L)) (c : Context v) (x : Flow M) :
    evalLooped M p c x = evalRailsFrom (expand M p) c x (unroll p).length := by
  let N := expand M p
  have seg (j n : ℕ) :
      segment N c j (evalRailsFrom N c x j) n = evalRailsFrom N c x (j+n) := by
    induction n with
    | zero => rfl
    | succ n ih => simp only [segment, ih, evalRailsFrom]; rfl
  have rep (a b k : ℕ) : passes N c x a b k = evalRailsFrom N c x (a+k*b) := by
    induction k with
    | zero => simpa [passes, evalRailsFrom] using seg 0 a
    | succ k ih => simp only [passes, ih, seg, Nat.succ_mul, ← Nat.add_assoc]
  have len (k : ℕ) : (copies p.body k).length = k * p.body.length := by
    induction k with
    | zero => simp [copies]
    | succ k ih => rw [copies, List.length_append, ih, Nat.succ_mul]
  change segment N c _ (passes N c x _ _ _) _ = evalRailsFrom N c x (unroll p).length
  rw [rep, seg]
  congr 1
  simp only [unroll, List.length_append, len]

/-- Legal anchor-reinjection mixing on `r ≥ 2` rails: identity skip, branch input
`rail₀ + rail₁`, branch output into rail `0` only. -/
def anchor {r : ℕ} (h : 1 < r) : Mixing r :=
  let a : Fin r := ⟨0, by omega⟩
  let b : Fin r := ⟨1,h⟩
  ⟨Matrix.of fun i j => if i = j then 1 else 0,
   fun i j => by simp only [Matrix.of_apply]; split <;> norm_num,
   fun i => by simp, fun j => by simp,
   fun i => (if i = a then 1 else 0) + (if i = b then 1 else 0),
   fun i => if i = a then 1 else 0⟩

/-- Replace every link of a network by the anchor-reinjection mixing. -/
def anchored (M : Net d v L) : Net d v L := {M with links := fun h _ => anchor h}

/-- **Anchor reinjection.** Under `anchored`, `mixStep` preserves the anchor rail and
feeds `latent + anchor` into the branch, adding its output to the latent rail. -/
theorem reinject (M : Net d v L) (h : 1 < M.rails) (i : Fin L)
    (c : Context v) (s : Flow M) (t : ℕ) :
    let N := anchored M
    let a := M.primary
    let b : Fin M.rails := ⟨1,h⟩
    let u := fun j => s j a + s j b
    mixStep N c i s t b = s t b ∧
    mixStep N c i s t a = s t a + branch (cache N c u) u t (u t) (N.stages i) := by
  intro N a b u
  have e : (fun j => ∑ r, (N.links h i).input r • s j r) = u := by
    funext j
    change (∑ r : Fin M.rails, (anchor h).input r • s j r) = _
    simp [anchor, add_smul, Finset.sum_add_distrib, u, a, b, Net.primary, ite_smul]
  have et := congrFun e t
  unfold mixStep
  rw [dite_eq_left (show 1 < N.rails from h)]
  simp only [e, et]
  have row (z : Fin M.rails) : (∑ r : Fin M.rails, (anchor h).mix z r • s t r) = s t z := by
    simp [anchor, ite_smul]
  change (∑ r : Fin M.rails, (anchor h).mix b r • s t r) + (anchor h).output b • _ = _ ∧
    (∑ r : Fin M.rails, (anchor h).mix a r • s t r) + (anchor h).output a • _ = _
  rw [row, row]
  simp [anchor, a, b, Net.primary]

/-! ## 3. Rooflines, retained traffic and L2 residency -/

/-- Exact integer capacity equivalence `A + c n ≤ z ↔ n ≤ ⌊(z - A)/c⌋`. -/
theorem fits (A c n z : ℕ) (hc : 0 < c) (ha : A ≤ z) :
    A + c * n ≤ z ↔ n ≤ (z-A) / c := by
  rw [Nat.le_div_iff_mul_le hc, Nat.mul_comm]
  omega

/-- Exact integer ridge-point crossover `U·P ≤ m·F·D ↔ ⌈U P / (F D)⌉ ≤ m`. -/
theorem ridge (F U peak bw m : ℕ) (hp : 0 < F*bw) :
    U*peak ≤ m*(F*bw) ↔ (U*peak + F*bw - 1) / (F*bw) ≤ m := by
  rw [iff_comm, ← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hp, Nat.succ_mul]
  omega

/-- Minimal off-chip body traffic `U + k (U - C)₊` for `k + 1` passes over `U` bytes with
`C` retained bytes. -/
def scan (U C k : ℕ) := U + k * (U-C)

/-- Ideal retained-byte accounting: full retention gives `U`, and
`scan + k·min(U,C) = (k+1)·U`. -/
theorem traffic (U C k : ℕ) :
    (U ≤ C → scan U C k = U) ∧
    scan U C k + k * min U C = (k+1)*U := by
  unfold scan
  constructor
  · intro h; simp [Nat.sub_eq_zero_of_le h]
  · rw [Nat.succ_mul, Nat.add_assoc, ← Nat.mul_add,
        show U-C+min U C = U by omega, Nat.add_comm]

/-- Qwen2.5-7B W8 layer bytes as a function of FFN width `f`. -/
def q8 (f : ℕ) := 29430784 + 10760*f
/-- Qwen2.5-7B BF16 layer bytes as a function of FFN width `f`. -/
def qb (f : ℕ) := 58743808 + 21504*f

/-- Concrete L4/A100 width thresholds, full-width retained traffic and ridge points. -/
theorem devices :
    q8 608 ≤ 36000000 ∧ 36000000 < q8 624 ∧
    q8 1168 ≤ 42000000 ∧ 42000000 < q8 1184 ∧
    q8 224 ≤ 32000000 ∧ 32000000 < q8 240 ∧
    42000000 < qb 0 ∧ scan (2*q8 18944) 42000000 13 = 5985510272 ∧
    (q8 18944*242000 + 466092032*300-1)/(466092032*300) = 404 ∧
    (qb 18944*312000 + 466092032*2039-1)/(466092032*2039) = 154 := by decide

/-- Bias-free W8 SwiGLU FFN block bytes with FP32 per-row scales: `3df + 4(2f + d)`. -/
def ffnW8 (d f : ℕ) : ℕ := 3 * d * f + 4 * (2 * f + d)

/-- W8 latent-bottleneck recurrence bytes `2dr + 3rf` plus FP32 per-row scales. -/
def latentW8 (d r f : ℕ) : ℕ := 2 * d * r + 3 * r * f + 4 * (r + d + f + f + r)

/-- The FFN block price is affine in width: `ffnW8 d f = 4d + (3d + 8) f`. -/
theorem ffnAffine (d f : ℕ) : ffnW8 d f = 4 * d + (3 * d + 8) * f := by
  unfold ffnW8; ring

/-- Compact private-body residency witnesses: the full 7B W8 layer (`233,268,224 B`) does
not fit a `42 MB` budget, while the two-block `d = 3584, f = 1024` W8 private body
(`22,065,152 B`), the three-block 4B body (`23,648,256 B`) and the latent bottleneck
(`6,850,560 B`) fit `32 MB`, with exact block-count thresholds. -/
theorem compact :
    ffnW8 3584 1024 = 11032576 ∧ 2 * ffnW8 3584 1024 = 22065152 ∧
    2 * ffnW8 3584 1024 ≤ 32000000 ∧ 32000000 < 3 * ffnW8 3584 1024 ∧
    ffnW8 2560 1024 = 7882752 ∧ 3 * ffnW8 2560 1024 = 23648256 ∧
    4 * ffnW8 2560 1024 ≤ 32000000 ∧ 32000000 < 5 * ffnW8 2560 1024 ∧
    latentW8 3584 512 2048 = 6850560 ∧ q8 18944 = 233268224 ∧ 42000000 < q8 18944 := by
  decide

/-- Exact maximal W8 FFN width for `d = 3584` on a `32 MB` budget: `f ≤ 2972`
(the `16`-aligned maximum is `2960`). -/
theorem ffnWidth (f : ℕ) : ffnW8 3584 f ≤ 32000000 ↔ f ≤ 2972 := by
  rw [ffnAffine, fits (4*3584) (3*3584+8) f 32000000 (by norm_num) (by norm_num)]

/-- **Compact loop under ideal retention.** The `22,065,152 B` two-block private body
satisfies the declared `32 MB` capacity constraint, so its *ideal* (full-retention) minimum
off-chip body traffic `scan` is `U` for every loop count; the full-width two-layer 7B body at
`K = 14` has ideal minimum `5,985,510,272 B` under the declared `42 MB` retention contract.
No cache-replacement behavior or achieved residency is modeled. -/
theorem compactResident (k : ℕ) :
    scan (2 * ffnW8 3584 1024) 32000000 k = 22065152 ∧
    scan (2*q8 18944) 42000000 13 = 5985510272 := by
  refine ⟨?_, by decide⟩
  rw [(traffic _ _ k).1 (by decide)]
  decide

/-! ## 4. Mode L1: private logical-iteration state -/

/-- Read a private record of logical depth `j` from a token that materialized depths
`≤ k` only. -/
def privateRead (k j : ℕ) (v : ℕ → ℕ) : Option ℕ :=
  if j ≤ k then some (v j) else none

/-- **Missing-depth state.** A shallow token lacks the deeper record, and no completion
function can reconstruct every next-depth record from the previous one. -/
theorem missing :
    privateRead 1 2 id = none ∧ privateRead 2 2 id = some 2 ∧
    ¬ ∃ fill : ℕ → ℕ, ∀ v : ℕ → ℕ, fill (v 1) = v 2 := by
  refine ⟨rfl, rfl, ?_⟩
  rintro ⟨fill,h⟩
  have x := h id
  have y := h (fun _ => 1)
  exact (by decide : (2 : ℕ) ≠ 1) (x.symm.trans y)

/-- Concrete softmax read with zero logits: `exactRead(a, 0) = a / 2`. -/
theorem ghost (a : ℝ) :
    exactRead 2 0 (fun _ => 0) (fun i _ => if i = 0 then a else 0) (0 : Fin 1) = a/2 := by
  simp [exactRead, alpha, dot, Pi.smul_apply]
  ring

/-! ## 5. Mode L2: commit-on-exit -/

/-- Early-exit iteration: apply `f` at most `n` times, halting as soon as `stop` holds. -/
def spin (f : X → X) (stop : X → Bool) : ℕ → X → X
  | 0, x => x
  | n+1, x => if stop x then x else spin f stop n (f x)

/-- An adaptive private computation cell over public state `S`, committed records `A`,
token inputs `I` and private latent state `X`. -/
structure Cell (I S A X : Type) where
  /-- Private initial state from public state, committed history and token input. -/
  start : S → List A → I → X
  /-- One private iteration (reads the immutable public snapshot). -/
  step : S → List A → I → X → X
  /-- Halting predicate on the private state. -/
  stop : X → Bool
  /-- Publication: new public state and one committed record. -/
  publish : S → X → S × A

variable {I S A : Type}

/-- Private exit state: one mandatory step, then at most `n` further early-exit steps. -/
def privateState (D : Cell I S A X) (n : ℕ) (p : S × List A) (i : I) : X :=
  let f := D.step p.1 p.2 i
  spin f D.stop n (f (D.start p.1 p.2 i))

/-- Public state and record published on exit for cap `n`. -/
def exitPair (D : Cell I S A X) (n : ℕ) (p : S × List A) (i : I) : S × A :=
  let f := D.step p.1 p.2 i
  let x := spin f D.stop n (f (D.start p.1 p.2 i))
  D.publish p.1 x

/-- Commit one token: publish on exit and append exactly one record. -/
def commit (D : Cell I S A X) (n : ℕ) (p : S × List A) (i : I) : S × List A :=
  let z := exitPair D n p i
  (z.1, p.2 ++ [z.2])

/-- Causal run over a token sequence. -/
def run (D : Cell I S A X) (n : ℕ) (p : S × List A) (u : List I) :=
  u.foldl (commit D n) p

/-- **Causal compositionality.** Runs compose, earlier records are never rewritten, and
exactly one record is committed per token. -/
theorem causal (D : Cell I S A X) (n : ℕ) (p : S × List A) (u w : List I) :
    run D n p (u ++ w) = run D n (run D n p u) w ∧
    (run D n p (u ++ w)).2.take (p.2.length + u.length) = (run D n p u).2 ∧
    (run D n p u).2.length = p.2.length + u.length := by
  have extn (l : List I) (q : S × List A) :
      ∃ a, (run D n q l).2 = q.2 ++ a ∧ a.length = l.length := by
    induction l generalizing q with
    | nil => exact ⟨[], by simp [run], rfl⟩
    | cons i l ih =>
      obtain ⟨a, ha, hl⟩ := ih (commit D n q i)
      refine ⟨(exitPair D n q i).2 :: a, ?_, by simp [hl]⟩
      change (run D n (commit D n q i) l).2 = _
      rw [ha]
      simp [commit]
  obtain ⟨a,ha,hl⟩ := extn u p
  have len : (run D n p u).2.length = p.2.length + u.length := by simp [ha,hl]
  have e : run D n p (u ++ w) = run D n (run D n p u) w := List.foldl_append
  obtain ⟨b,hb,_⟩ := extn w (run D n p u)
  exact ⟨e, by rw [e, hb, ← len, List.take_left], len⟩

/-- Completed dyadic page count of the committed history (Module #52 `leaves`). -/
theorem pageCount (D : Cell I S A X) (n : ℕ) (p : S × List A) (u : List I) (s P : ℕ) :
    leaves s P (run D n p u).2.length = (p.2.length + u.length - s) / P := by
  rw [(causal D n p u []).2.2]; rfl

/-- Increment cell: start at the input, add one per step, halt at `3`. -/
def demo : Cell ℕ ℕ ℕ ℕ :=
  ⟨fun _ _ i => i, fun _ _ _ x => x+1, fun x => decide (3 ≤ x), fun s x => (s+1,x)⟩

/-- Unequal private depths under one-commit semantics, and observable cap dependence. -/
theorem heterogeneous : run demo 2 (0,[]) [2,0] = (2,[3,3]) ∧
    run demo 0 (0,[]) [2,0] = (2,[3,1]) := by decide

/-- Frozen-state masked execution (fixed-shape graph) equals early-exit recursion. -/
theorem masked (f : X → X) (s : X → Bool) (n : ℕ) (x : X) :
    (fun z => if s z then z else f z)^[n] x = spin f s n x := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    rw [Function.iterate_succ_apply, spin]
    by_cases h : s x = true
    · rw [ite_eq_left h, ite_eq_left h]
      exact Function.iterate_fixed (ite_eq_left h : (if s x then x else f x) = x) n
    · rw [ite_eq_right h, ite_eq_right h, ih]

/-- Module #52 deferred canonical row equality survives adaptive commit. -/
theorem batchExit {F : Type} {s P W : ℕ} (hp : 0 < P)
    (build : Builder P α β) (op : NonAssocOp F) (z : F)
    (a : α → F) (r : Option β → F) (l : α → F) (proj : F → F)
    (x : ℕ → α) (m : ℕ) (rows : Fin m → BatchRow α β) (b : Fin m)
    (j : Fin (rows b).qLen) (hb : okAt s build x (rows b).cache)
    (hw : (rows b).qLen ≤ W)
    (hs : ∀ i, (rows b).cache.len ≤ i → i < (rows b).cache.len + (rows b).qLen →
      (rows b).specStream i = x i)
    (D : Cell F S A X) (n : ℕ) (p : S × List A) :
    commit D n p (batchForwardF s P W op z a r l proj m rows b j) =
      commit D n p (canonicalForwardF s P W build op z a r l proj x
        ((rows b).cache.len + j.val + 1)) := by
  unfold batchForwardF canonicalForwardF
  dsimp only
  rw [(causalTiles_deferred_eq_canonical hp build a r l x _ _ hb j.isLt hw hs).1]

/-- Evaluated non-associative two-row adaptive execution witness: the batched forward value
is pinned to `2` and its adaptive commit is `(1, [3])`. -/
theorem demoRow :
    let f : Builder 1 ℕ ℕ := fun _ _ _ => 0
    let x := fun j : ℕ => 2*j
    let b : Buf ℕ ℕ := ⟨0, x, imageAt 0 f x 0⟩
    let rows : Fin 2 → BatchRow ℕ ℕ := fun i => ⟨b, 2, x, i.val⟩
    let op : NonAssocOp ℕ := ⟨fun a b => 2*a+b⟩
    let y := batchForwardF 0 1 2 op 0 id (fun _ => 0) id id 2 rows 1 1
    y = 2 ∧ commit demo 2 (0,[]) y = (1,[3]) := by
  decide

/-! ## 6. Mode L3: Chord hybrid latent loop -/

/-- Number of public retrievals issued by a private loop of `K` iterations that
retrieves at iterations `0, s, 2s, …`. -/
def retrievals (s K : ℕ) : ℕ := ((Finset.range K).filter (fun k => s ∣ k)).card

/-- **Mode L3 retrieval count.** A stride-`s` retrieval schedule over `K` private
iterations issues exactly `⌈K / s⌉` public retrievals. -/
theorem retrievalCount (s K : ℕ) (hs : 0 < s) : retrievals s K = (K + s - 1) / s := by
  induction K with
  | zero => simp [retrievals, Nat.div_eq_of_lt (show s - 1 < s by omega)]
  | succ K ih =>
    have hK : K + 1 + s - 1 = (K + s - 1) + 1 := by omega
    have hd : s ∣ K + s - 1 + 1 ↔ s ∣ K := by
      rw [show K + s - 1 + 1 = K + s by omega]; exact Nat.dvd_add_self_right
    unfold retrievals at ih ⊢
    rw [Finset.range_add_one, Finset.filter_insert, hK, Nat.succ_div, ← ih]
    by_cases h : s ∣ K
    · rw [ite_eq_left h, ite_eq_left (hd.mpr h), Finset.card_insert_of_notMem (by simp)]
    · rw [ite_eq_right h, ite_eq_right (fun h2 => h (hd.mp h2)), Nat.add_zero]

/-- **L3c corruption witness.** The actual repository Delta write changes the state a
second time: `1/4 ≠ 7/16`. -/
theorem twice :
    let x : Fin 1 → ℝ := fun _ => 1/2
    let T := write tinyD 0 x
    T 0 0 = 1/4 ∧ write tinyD T x 0 0 = 7/16 := by
  intro x T
  norm_num [T,x,write,tinyD,deltaStep,matVec,lin,Matrix.mulVec,dotProduct,Fin.sum_univ_one,List.finRange]

/-- **Mode L3c repeated-write law.** Iterating an affine persistent write
`S ↦ A S + B` for `K` inner steps yields `A^K S + (∑_{i<K} A^i) B` in any ring. -/
theorem affineRepeat {R : Type} [Ring R] (A B S : R) (K : ℕ) :
    (fun T => A * T + B)^[K] S = A ^ K * S + (∑ i ∈ Finset.range K, A ^ i) * B := by
  induction K with
  | zero => simp
  | succ K ih =>
    rw [Function.iterate_succ_apply', ih, Finset.sum_range_succ', pow_succ']
    simp only [pow_succ', mul_add, add_mul, ← mul_assoc, Finset.mul_sum, Finset.sum_mul,
      pow_zero, one_mul, add_assoc]

/-- **Single-write equivalence.** `K` persistent inner writes agree with one public write for
every initial state iff `A^K = A` and `(∑_{i<K} A^i) B = B`. -/
theorem singleWrite {R : Type} [Ring R] (A B : R) (K : ℕ) :
    (∀ S, (fun T => A * T + B)^[K] S = A * S + B) ↔
      A ^ K = A ∧ (∑ i ∈ Finset.range K, A ^ i) * B = B := by
  simp only [affineRepeat]
  constructor
  · intro h
    have h0 := h 0
    simp only [mul_zero, zero_add] at h0
    have h1 := h 1
    rw [mul_one, mul_one, h0] at h1
    exact ⟨add_right_cancel h1, h0⟩
  · rintro ⟨h1, h2⟩ S
    rw [h1, h2]

/-! ## 7. Mode L4: immutable public entry, private adaptive computation -/

/-- Mode L4 cell: carry the immutable token entry alongside the private state and
publish from the public state and entry only. -/
def entry (D : Cell I S A X) (put : S → I → S × A) : Cell I S A (I × X) :=
  ⟨fun s a i => (i, D.start s a i),
   fun s a i y => (y.1, D.step s a i y.2),
   fun y => D.stop y.2, fun s y => put s y.1⟩

/-- Publication of a Mode L4 cell equals the entry publisher for every cap. -/
theorem entryExit (D : Cell I S A X) (put : S → I → S × A) (k : ℕ)
    (q : S × List A) (i : I) : exitPair (entry D put) k q i = put q.1 i := by
  have keep (f : X → X) (x : X) (n : ℕ) :
      (spin (fun y : I × X => (y.1, f y.2)) (fun y => D.stop y.2) n (i,x)).1 = i := by
    induction n generalizing x with
    | zero => rfl
    | succ n ih => rw [spin]; split
                   · rfl
                   · exact ih _
  simp only [exitPair, entry, keep]

/-- **Public-state independence across stopping policies.** Two Mode L4 cells with
arbitrary private state types, dynamics, halting rules and caps produce identical public
states and committed histories whenever they share the entry publisher. -/
theorem isolatedPolicies {Y : Type} (D : Cell I S A X) (E : Cell I S A Y)
    (put : S → I → S × A) (n m : ℕ) (p : S × List A) (u : List I) :
    run (entry D put) n p u = run (entry E put) m p u := by
  induction u generalizing p with
  | nil => rfl
  | cons i u ih =>
    change run _ n (commit _ n p i) u = run _ m (commit _ m p i) u
    simp only [commit, entryExit]
    exact ih _

/-- Public-entry state and history are independent of the private iteration cap. -/
theorem isolated (D : Cell I S A X) (put : S → I → S × A) (n m : ℕ)
    (p : S × List A) (u : List I) :
    run (entry D put) n p u = run (entry D put) m p u :=
  isolatedPolicies D D put n m p u

/-- Non-vacuity of Mode L4: different caps give genuinely different private states
(`1` vs `3`) while the public run is identical. -/
theorem isolatedWitness :
    let put : ℕ → ℕ → ℕ × ℕ := fun s i => (s+1, i)
    (privateState (entry demo put) 0 (0,[]) 0).2 = 1 ∧
    (privateState (entry demo put) 2 (0,[]) 0).2 = 3 ∧
    run (entry demo put) 0 (0,[]) [0] = run (entry demo put) 2 (0,[]) [0] := by
  intro put
  exact ⟨by decide, by decide, isolated demo put 0 2 _ _⟩

/-! ## 8. Mode L4+: certified public projection -/

/-- Forced-depth reference of a cell: never halt early, so cap `N` executes exactly
`N + 1` private updates. -/
def full (D : Cell I S A X) : Cell I S A X := {D with stop := fun _ => false}

/-- A never-halting early-exit loop is plain iteration. -/
theorem spinNever (f : X → X) (n : ℕ) (x : X) : spin f (fun _ => false) n x = f^[n] x := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih => rw [spin, ite_eq_right (by simp), ih, Function.iterate_succ_apply]

/-- The forced-depth reference at cap `N` performs exactly `N + 1` private updates. -/
theorem forcedState (D : Cell I S A X) (N : ℕ) (p : S × List A) (i : I) :
    privateState (full D) N p i = (D.step p.1 p.2 i)^[N+1] (D.start p.1 p.2 i) := by
  change spin (D.step p.1 p.2 i) (fun _ => false) N (D.step p.1 p.2 i (D.start p.1 p.2 i)) = _
  rw [spinNever, Function.iterate_succ_apply]

/-- **Certified publication along the actual run.** Let two cells publish through the same
code `q` and publisher. If, at every token actually reached by the first cell's run on `u`,
the first cell's exit at cap `n` has the same code as the second cell's exit at cap `N`,
then the two public runs coincide. -/
theorem certifiedPublish {C : Type} (D E : Cell I S A X) (q : X → C) (pub : S → C → S × A)
    (hD : ∀ s x, D.publish s x = pub s (q x)) (hE : ∀ s x, E.publish s x = pub s (q x))
    (n N : ℕ) (p : S × List A) (u : List I)
    (hcert : ∀ a i b, u = a ++ i :: b →
      q (privateState D n (run D n p a) i) = q (privateState E N (run D n p a) i)) :
    run D n p u = run E N p u := by
  induction u generalizing p with
  | nil => rfl
  | cons i u ih =>
    have ex : exitPair D n p i = exitPair E N p i := by
      change D.publish p.1 (privateState D n p i) = E.publish p.1 (privateState E N p i)
      rw [hD, hE]; exact congrArg _ (hcert [] i u rfl)
    have hc : commit D n p i = commit E N p i := by simp only [commit, ex]
    change run D n (commit D n p i) u = run E N (commit E N p i) u
    rw [← hc]
    exact ih _ fun a j b h => hcert (i :: a) j b (by rw [h]; rfl)

/-- Distance from `y` to the nearest decision boundary of the unit floor quantizer. -/
def margin (y : ℝ) : ℝ := min (y - ⌊y⌋) (⌊y⌋ + 1 - y)

/-- **Quantizer boundary stability.** A perturbation strictly smaller than the boundary
margin cannot change the committed floor code. -/
theorem floorStable (y y' : ℝ) (h : |y' - y| < margin y) : ⌊y'⌋ = ⌊y⌋ := by
  rw [Int.floor_eq_iff]
  have h1 := abs_lt.mp (lt_of_lt_of_le h (min_le_left _ _))
  have h2 := abs_lt.mp (lt_of_lt_of_le h (min_le_right _ _))
  constructor <;> linarith [h1.1, h2.2]

/-- The strict margin in `floorStable` is sharp: a perturbation equal to the margin can
change the code. -/
theorem floorSharp : |(1 : ℝ) - 3/4| = margin (3/4) ∧ ⌊(1 : ℝ)⌋ ≠ ⌊(3/4 : ℝ)⌋ := by
  have f : ⌊(3/4 : ℝ)⌋ = 0 := by rw [Int.floor_eq_iff]; norm_num
  refine ⟨?_, by rw [f]; norm_num⟩
  unfold margin; rw [f]; norm_num [abs_of_pos]

/-- Coordinatewise floor-quantized public projection `⌊W h⌋`. -/
def code {n d : ℕ} (W : Fin n → Fin d → ℝ) (h : Fin d → ℝ) : Fin n → ℤ :=
  fun i => ⌊∑ j, W i j * h j⌋

/-- **Dual-norm boundary certificate.** If every private coordinate moved by at most `R`
and `‖W_i‖₁ R` is strictly below the boundary margin of the reference projection, every
committed code coincides with the reference. -/
theorem codeStable {n d : ℕ} (W : Fin n → Fin d → ℝ) (h h' : Fin d → ℝ) (R : ℝ)
    (hR : ∀ j, |h' j - h j| ≤ R)
    (hm : ∀ i, (∑ j, |W i j|) * R < margin (∑ j, W i j * h j)) :
    code W h' = code W h := by
  funext i
  apply floorStable
  have e : (∑ j, W i j * h' j) - ∑ j, W i j * h j = ∑ j, W i j * (h' j - h j) := by
    rw [← Finset.sum_sub_distrib]; simp only [mul_sub]
  rw [e]
  refine lt_of_le_of_lt ?_ (hm i)
  rw [Finset.sum_mul]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (hR j) (abs_nonneg _)

/-- **Mode L4+ full-depth exactness.** A cell publishing through quantized codes `⌊W h⌋`
whose adaptive early exit at cap `k` stays within radius `R` of the *forced* full-depth
state (`full D` at cap `N`, i.e. exactly `N + 1` updates) at every token of the actual run,
with `‖W_i‖₁ R` below every reference boundary margin, commits exactly the forced
full-depth public history. -/
theorem quantizedPublish {n d : ℕ} (D : Cell I S A (Fin d → ℝ)) (W : Fin n → Fin d → ℝ)
    (pub : S → (Fin n → ℤ) → S × A) (hpub : ∀ s x, D.publish s x = pub s (code W x))
    (k N : ℕ) (R : ℝ) (p : S × List A) (u : List I)
    (hR : ∀ a i b, u = a ++ i :: b → ∀ j,
      |privateState D k (run D k p a) i j - privateState (full D) N (run D k p a) i j| ≤ R)
    (hm : ∀ a i b, u = a ++ i :: b → ∀ r,
      (∑ j, |W r j|) * R < margin (∑ j, W r j * privateState (full D) N (run D k p a) i j)) :
    run D k p u = run (full D) N p u :=
  certifiedPublish D (full D) (code W) pub hpub hpub k N p u
    fun a i b h => codeStable W _ _ R (hR a i b h) (hm a i b h)

/-- Concrete satisfiable instance of `floorStable` with genuinely distinct states. -/
theorem floorWitness :
    margin (3/4) = 1/4 ∧ |(5/8 : ℝ) - 3/4| < margin (3/4) ∧
      ⌊(5/8 : ℝ)⌋ = ⌊(3/4 : ℝ)⌋ ∧ (5/8 : ℝ) ≠ 3/4 := by
  have f : ⌊(3/4 : ℝ)⌋ = 0 := by rw [Int.floor_eq_iff]; norm_num
  have m : margin (3/4) = 1/4 := by unfold margin; rw [f]; norm_num
  refine ⟨m, by rw [m]; norm_num [abs_of_neg], ?_, by norm_num⟩
  rw [f, Int.floor_eq_iff]; norm_num

/-- Always-halting scalar cell for the Mode L4+ witness: entry `s + i + 1/2`, updates add
`1/8`, publication adds the floor code to the public state. -/
def halfCell : Cell ℤ ℤ ℤ (Fin 1 → ℝ) :=
  ⟨fun s _ i _ => ((s + i : ℤ) : ℝ) + 1/2, fun _ _ _ x j => x j + 1/8, fun _ => true,
   fun s x => (s + ⌊x 0⌋, ⌊x 0⌋)⟩

/-- **Non-vacuity of Mode L4+.** The most aggressive early exit (one update) commits exactly
the forced two-update public history for every public state, history and input sequence,
although the private exit states differ. -/
theorem fullDepthWitness (p : ℤ × List ℤ) (u : List ℤ) (i : ℤ) :
    run halfCell 0 p u = run (full halfCell) 1 p u ∧
    privateState halfCell 0 p i ≠ privateState (full halfCell) 1 p i := by
  have e0 (q : ℤ × List ℤ) (j : ℤ) :
      privateState halfCell 0 q j = fun _ => ((q.1 + j : ℤ) : ℝ) + 1/2 + 1/8 := rfl
  have e1 (q : ℤ × List ℤ) (j : ℤ) :
      privateState (full halfCell) 1 q j = fun _ => ((q.1 + j : ℤ) : ℝ) + 1/2 + 1/8 + 1/8 := by
    rw [forcedState]; rfl
  have fl (c : ℤ) : ⌊((c : ℤ) : ℝ) + 1/2 + 1/8 + 1/8⌋ = c := by
    rw [Int.floor_eq_iff]; constructor <;> linarith
  refine ⟨quantizedPublish halfCell (fun (_ : Fin 1) (_ : Fin 1) => (1 : ℝ))
    (fun (s : ℤ) (c : Fin 1 → ℤ) => (s + c 0, c 0))
    (fun s x => by simp [halfCell, code]) 0 1 (1/8) p u ?_ ?_, ?_⟩
  · intro a j b _ r
    rw [e0, e1]; norm_num [abs_of_neg]
  · intro a j b _ r
    rw [e1]
    simp only [Finset.univ_unique, Finset.sum_singleton, abs_one, one_mul, margin, fl]
    norm_num
    constructor <;> linarith
  · rw [e0, e1]
    intro h
    have := congrFun h 0
    linarith

/-! ## 9. Dense → Looped transport -/

open Finset in
/-- **Finite residual stopping certificate** in an arbitrary pseudometric space. -/
theorem residual [PseudoMetricSpace X] (x : ℕ → X) (q : ℝ) (hq : 0 ≤ q)
    (h : ∀ j, dist (x (j+1)) (x (j+2)) ≤ q * dist (x j) (x (j+1))) (j n : ℕ) :
    dist (x j) (x (j+n)) ≤ (∑ i ∈ range n, q^i) * dist (x j) (x (j+1)) := by
  induction n generalizing j with
  | zero => simp
  | succ n ih =>
    rw [show j + (n+1) = j+1+n by omega]
    refine (dist_triangle _ (x (j+1)) _).trans ?_
    have hb := (ih (j+1)).trans (mul_le_mul_of_nonneg_left (h j) (by positivity))
    rw [sum_range_succ', show (∑ i ∈ range n, q^(i+1)) =
      (∑ i ∈ range n, q^i) * q by simp only [pow_succ,sum_mul]]
    linarith

open Finset in
/-- **Observed-increment stopping certificate.** At depth `j + 1` the remaining distance to
any deeper iterate is bounded using only the already observed increment `d(x_j, x_{j+1})`. -/
theorem residualObserved [PseudoMetricSpace X] (x : ℕ → X) (q : ℝ) (hq : 0 ≤ q)
    (h : ∀ j, dist (x (j+1)) (x (j+2)) ≤ q * dist (x j) (x (j+1))) (j n : ℕ) :
    dist (x (j+1)) (x (j+1+n)) ≤ (∑ i ∈ range n, q^i) * (q * dist (x j) (x (j+1))) :=
  (residual x q hq h (j+1) n).trans
    (mul_le_mul_of_nonneg_left (h j) (sum_nonneg fun i _ => pow_nonneg hq i))

/-- The residual certificate is attained: for `x_k = 2^{-k}` the contraction premise holds
with `q = 1/2` and the bound at depth `2` with maximum depth `4` is exactly `3/16`. -/
theorem residualTight :
    let x : ℕ → ℝ := fun k => (1/2 : ℝ) ^ k
    (∀ j, dist (x (j+1)) (x (j+2)) ≤ (1/2) * dist (x j) (x (j+1))) ∧
    dist (x 2) (x (2+2)) = 3/16 ∧
    (∑ i ∈ Finset.range 2, (1/2 : ℝ)^i) * dist (x 2) (x 3) = 3/16 := by
  intro x
  have step (j : ℕ) : dist (x j) (x (j+1)) = (1/2 : ℝ) ^ (j+1) := by
    simp only [x, Real.dist_eq, pow_succ]
    rw [abs_of_nonneg (by nlinarith [pow_pos (show (0:ℝ) < 1/2 by norm_num) j])]
    ring
  refine ⟨fun j => ?_, ?_, ?_⟩
  · rw [step, step, pow_succ (1/2 : ℝ) (j+1)]; linarith
  · simp only [x, Real.dist_eq]; norm_num
  · rw [step]; norm_num [Finset.sum_range_succ]

/-- **Lipschitz transition incompatibility.** One shared Lipschitz transition cannot fit two
targets better than `(dist a b - L·dist x y) / 2`. -/
theorem conflict [PseudoMetricSpace X] (f : X → X) (x y a b : X) (L e : ℝ)
    (lip : dist (f x) (f y) ≤ L * dist x y)
    (hx : dist a (f x) ≤ e) (hy : dist b (f y) ≤ e) :
    dist a b ≤ 2*e + L*dist x y := by
  linarith [dist_triangle a (f x) b, dist_triangle (f x) (f y) b, dist_comm b (f y)]

/-- **Strict modulation gain.** A constant predictor has error `≥ 1` on targets `±1`, while
a per-iteration modulation `b ± g` realizes both exactly. -/
theorem modulation (z : ℝ) :
    1 ≤ max |z-1| |z+1| ∧
    (∀ b : ℝ, (b-1)^2 + (b+1)^2 = 2 + 2*b^2) ∧
    (∃ b g : ℝ, b+g = 1 ∧ b-g = -1) := by
  refine ⟨?_, fun b => by ring, 0, 1, by norm_num, by norm_num⟩
  rcases le_total 0 z with h|h
  · exact le_trans (by linarith [le_abs_self (z+1)]) (le_max_right _ _)
  · exact le_trans (by linarith [neg_le_abs (z-1)]) (le_max_left _ _)

/-- Existing signed error decomposition composed with the cubic Fisher theorem: the
Dense → Looped KL equals half the softmax variance of the transported defect up to a
cubic oscillation remainder. -/
theorem transported (T N : Net d v L) (c : Context v) (t : ℕ) (hv : 0 < v) :
    let u := (∑ j, src T N c t j) + outputDefect T N c t
    |klSoftmax (evalLogits T c t) (evalLogits N c t) - softmaxVar (evalLogits T c t) u / 2| ≤
      DeepSeekV41.osc hv u ^ 3 / 24 := by
  intro u
  rw [(EX06 T N c t).1, (EX06 T N c t).2]
  exact fisherCubic hv _ u

/-- `transported` specialized to a looped student `expand M p` against any dense teacher of
the same unrolled depth. -/
theorem transportedExpanded (M : Net d v L) (p : LoopProgram (Fin L))
    (T : Net d v (unroll p).length) (c : Context v) (t : ℕ) (hv : 0 < v) :
    let u := (∑ j, src T (expand M p) c t j) + outputDefect T (expand M p) c t
    |klSoftmax (evalLogits T c t) (evalLogits (expand M p) c t) -
        softmaxVar (evalLogits T c t) u / 2| ≤ DeepSeekV41.osc hv u ^ 3 / 24 :=
  transported T (expand M p) c t hv

/-- **Finite latent channel.** A vocabulary of size `V < 2^(w b)` cannot injectively encode
every possible `w`-coordinate, `b`-bit latent vector in one token; independently, each
explicit token appends exactly one committed record (the record type `A` is
unrestricted). -/
theorem channel (w b V : ℕ) (h : V < 2^(w*b)) (D : Cell I S A X)
    (p : S × List A) (i : I) (n m : ℕ) :
    (¬ ∃ enc : (Fin w → Fin (2^b)) → Fin V, Function.Injective enc) ∧
    (commit D n p i).2.length = p.2.length + 1 ∧
    (run D n p (List.replicate m i)).2.length = p.2.length + m := by
  refine ⟨?_, by simp [commit], by rw [(causal D n p _ []).2.2, List.length_replicate]⟩
  rintro ⟨enc, he⟩
  have hl := Fintype.card_le_of_injective enc he
  simp only [Fintype.card_fun, Fintype.card_fin, ← pow_mul, Nat.mul_comm b w] at hl
  exact h.not_ge hl

/-! ## 10. Whole-program repetition and the seven-architecture bridge -/

/-- Repeat an entire `l`-stage program `k` times. -/
def repeatAll (l k : ℕ) : LoopProgram (Fin l) := ⟨[], List.finRange l, k, []⟩

/-- `k`-fold whole-program repetition of a hub specification. -/
def power (H : HubSpec) (k : ℕ) := {H with ops := copies H.ops k}

/-- Generic repeated-list tariff. -/
theorem countCopies (w : α → ℕ) (xs : List α) (k : ℕ) :
    tally w (copies xs k) = k * tally w xs := by
  simpa [unroll, tally] using (charges ⟨[],xs,k,[]⟩ w k).2

/-- Every positive whole-program repetition of a ready hub remains structurally ready. -/
theorem readyPower (H : HubSpec) (ok : ready H = true) (k : ℕ) :
    ready (power H (k+1)) = true := by
  have nr' : nr (power H (k+1)) = k*nr H + nr H := by
    unfold nr power
    exact (countCopies _ _ _).trans (Nat.succ_mul _ _)
  have nt' : nt (power H (k+1)) = k*nt H + nt H := by
    unfold nt power
    exact (countCopies _ _ _).trans (Nat.succ_mul _ _)
  have sub (n : ℕ) : ∀ x ∈ copies H.ops n, x ∈ H.ops := by
    induction n with
    | zero => simp [copies]
    | succ n ih =>
      intro x hx
      exact (List.mem_append.mp hx).elim (ih x) id
  simp only [ready, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, nr', nt'] at ok ⊢
  rcases ok with ⟨⟨⟨⟨a,b,c,e,f,g⟩,r⟩,o⟩,t⟩
  refine ⟨⟨⟨⟨a,b,by omega,by change H.banks ≤ _; omega,?_,g⟩,r⟩,fun x hx => o x (sub _ x hx)⟩,?_⟩
  · rcases f with f|f
    · left; simp [f]
    · exact Or.inr f
  · intro x hx
    obtain ⟨lt,rest⟩ := t x hx
    exact ⟨by omega,rest⟩

/-- Exact round-robin bank schedule repetition under divisibility. -/
theorem routePower (b m k : ℕ) (h : b ∣ m) :
    copies (canonicalBankSchedule b m) k = canonicalBankSchedule b (k*m) := by
  induction k with
  | zero => simp [copies, canonicalBankSchedule]
  | succ k ih =>
    rw [copies, ih, Nat.succ_mul]
    by_cases hb : 0 < b
    · unfold canonicalBankSchedule
      symm
      simp only [hb, ↓reduceDIte, List.range_add, List.map_append, List.map_map,
        List.append_cancel_left_eq]
      apply List.map_congr_left
      intro i _
      apply Fin.ext
      change (k*m+i)%b = i%b
      rw [Nat.add_mod, Nat.mod_eq_zero_of_dvd (dvd_mul_of_dvd_right h k), zero_add, Nat.mod_mod]
    · simp [canonicalBankSchedule,hb]

/-- The expanded `k`-fold repetition has the repeated specification, is ready, and keeps
canonical bank routing. -/
def RepeatOK (H : HubSpec) (M : HubModel H) (k : ℕ) : Prop :=
  let N := expand M.net (repeatAll H.ops.length k)
  N.spec = power H k ∧ ready N.spec = true ∧
    readBanks N = canonicalBankSchedule N.banks (nt N.spec)

/-- The actual expanded stage schedule of every positive repetition is certified. -/
theorem certifiedRepeat (H : HubSpec) (M : HubModel H) (k : ℕ) (hd : H.banks ∣ nt H) :
    RepeatOK H M (k+1) := by
  let p := repeatAll H.ops.length (k+1)
  let N := expand M.net p
  have rep {Y : Type} (g : Fin H.ops.length → Y) :
      (unroll p).map g = copies (List.ofFn g) (k+1) := by
    rw [mapCode]; simp [p, repeatAll, relabel, unroll, List.ofFn_eq_map]
  have eo : N.spec.ops = copies M.net.spec.ops (k+1) := by
    rw [erasure, ← mapCode, rep]; rfl
  have es : N.spec = power H (k+1) := by
    have ee : N.spec = power M.net.spec (k+1) := by
      change {M.net.spec with ops := N.spec.ops} = _
      rw [eo]; rfl
    rw [ee, M.shape]
  have eb : readBanks N = copies (readBanks M.net) (k+1) := by
    have st : List.ofFn N.stages = copies (List.ofFn M.net.stages) (k+1) := by
      change List.ofFn (M.net.stages ∘ (unroll p).get) = _
      rw [← List.map_ofFn, List.ofFn_get, rep]
    have fm {Y Z : Type} (f : Y → Option Z) (xs : List Y) (n : ℕ) :
        (copies xs n).filterMap f = copies (xs.filterMap f) n := by
      induction n with
      | zero => rfl
      | succ n ih => simp only [copies, List.filterMap_append, ih]
    unfold readBanks
    rw [st]
    exact fm _ _ _
  have eq : M.net.banks = H.banks := congrArg HubSpec.banks M.shape
  refine ⟨es, by rw [es]; exact readyPower _ M.ok k, ?_⟩
  change readBanks N = canonicalBankSchedule M.net.banks (nt N.spec)
  rw [eb, M.bankRouting, es]
  have et : nt (power H (k+1)) = (k+1)*nt H := countCopies _ _ _
  rw [et]
  exact routePower _ _ _ (by rw [eq]; exact hd)

/-- Looped prefix logit kernel: logits of the structured looped execution at `t + k`. -/
def loopZ (M : Net d v L) (p : LoopProgram (Fin L)) (c : Context v) (t : ℕ) :
    PrefixKernel v := fun k u =>
  let a := extendCtx c t k u
  let y := evalLooped M p a (fun j _ => M.embed.mat (a j))
  lin M.head (y (t+k) M.primary) + M.bias

/-- The looped prefix kernel is the expanded network's executable logits on the extended
context. -/
theorem loopZExpanded (M : Net d v L) (p : LoopProgram (Fin L)) (c : Context v) (t k : ℕ)
    (u : Fin k → Fin v) :
    loopZ M p c t k u = evalLogits (expand M p) (extendCtx c t k u) (t+k) := by
  unfold loopZ
  dsimp only
  rw [evalUnrolled]
  change lin (expand M p).head (evalRailsFrom (expand M p) (extendCtx c t k u)
    (fun j _ => (expand M p).embed.mat (extendCtx c t k u j)) (unroll p).length (t+k)
    (expand M p).primary) + (expand M p).bias = _
  rw [evalRailsFrom_embed]
  rfl

/-- Exact speculative sampling of the filtered looped target for every proposal law. -/
def Sampling (M : Net d v L) : Prop :=
  ∀ (p : LoopProgram (Fin L)) (c : Context v) (t : ℕ) (rule : Rule)
    (σ : Type) (Q : σ → PrefixKernel v)
    (yes bonus : σ → Fin v → σ) (no : σ → Fin v → Fin v → σ),
    (∀ s k u, ProbVec v (Q s k u)) →
    ∀ (g r : ℕ) (s : σ) (k : ℕ) (u : Fin k → Fin v) (w : List (Fin v)),
      let P := filtered rule (fun _ _ => Finset.univ) (loopZ M p c t)
      stateTail P Q yes bonus no g r s k u w = targetTail P k u w

/-- Speculative decoding is exact for the filtered looped logit target. -/
theorem sampling (M : Net d v L) (hv : 0 < v) : Sampling M := by
  intro p c t rule σ Q yes bonus no hq g r s k u w
  exact filtered_stateExact rule _ _ Q yes bonus no
    (fun _ _ => ⟨⟨0,hv⟩, Finset.mem_univ _⟩) hq g r s k u w

/-- Terminal logit equality for the structured executable. -/
theorem logits (H : HubSpec) (D : LoopedHubModel H) (c : Context H.vocab) (t : ℕ) :
    let M := D.model.net
    let N := expand M D.code
    let y := evalLooped M D.code c (fun j _ => M.embed.mat (c j))
    lin M.head (y t M.primary) + M.bias = evalLogits N c t := by
  intro M N y
  unfold y
  rw [evalUnrolled]
  change lin N.head (evalRailsFrom N c (fun j _ => N.embed.mat (c j))
    (unroll D.code).length t N.primary) + N.bias = _
  rw [evalRailsFrom_embed]
  rfl

/-- **Seven-architecture looped bridge.** For every member of `DenseAttentionBridge.family`,
the certified `sevenNative` plan witness `R` additionally satisfies exact looped
speculative sampling, certified readiness and canonical routing for every positive
whole-program repetition, and exact structured/unrolled execution equality. -/
theorem sevenLoopedHubBridge (H : HubSpec) (hh : H ∈ family) :
    ready H = true ∧ ExecutableCertificate H ∧ BridgeTailTightening.TailTightened H ∧
    DecodeRegimeOptimized H ∧ promptLaw H ∧ 4096 ≤ H.vocab ∧ 7 ≤ H.ops.length ∧
    ∃ R : OptimizedPlan H, PlanCertified H R ∧ planLaw H R ∧ Sampling R.model.net ∧
      (∀ k, RepeatOK H R.model (k+1)) ∧
      ∀ (k : ℕ) (c : Context H.vocab) (x : Flow R.model.net),
        let p := repeatAll H.ops.length k
        evalLooped R.model.net p c x =
          evalRailsFrom (expand R.model.net p) c x (unroll p).length := by
  obtain ⟨ok,ex,tail,dec,pr,hv,R,cert,native⟩ := sevenNative H hh
  have a : family.all (fun G => decide (G.banks ∣ nt G)) = true := by decide
  have hd : H.banks ∣ nt H := of_decide_eq_true (List.all_eq_true.mp a H hh)
  exact ⟨ok,ex,tail,dec,pr,hv,(fitsSeven H hh).1,R,cert,native,
    sampling R.model.net (by omega), fun k => certifiedRepeat H R.model k hd, fun k c x => evalUnrolled _ _ c x⟩

end
end Chord.V80.LoopedUniversalHub
