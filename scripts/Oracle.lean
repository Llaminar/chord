/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Lean

open Lean

/-!
# Chord v8.0 Executable Lean Differential Oracle (`chord_oracle`)

Lightweight 100%-safe JSON-stdin → JSON-stdout batch oracle loading the compiled `Chord`
environment at `trustLevel = 0` (`loadExts = false`) and reducing Lean 4's authoritative computable
definitions directly inside the trusted Lean 4 C++ kernel (`Lean.Kernel.whnf`, zero `unsafe`, zero
Mathlib C object builds):

- **Strict RFC-8259 Duplicate-Key-Rejecting JSON Parser (`B03`):** Rejects duplicate decoded object
  keys (top-level or nested, including Unicode-escaped equivalents) before constructing object maps,
  plus huge exponents, lone surrogates, unescaped controls, and trailing tokens.
- **Complete Per-Case & Aggregate Resource Limits (`B04`):** Accounts for row/table initialization
  even on empty option rows AND enforces aggregate request/case/tile/op/DP-work caps across batches.
- **Machine-Checked `MV36` Proof-Carrying Bellman DP Certificate (`B05`):** Proves in Lean 4
  (`verifyBellmanCert_some_sound`, `verifyBellmanCert_none_sound`, backed by
  `bellman_inductive_lower_bound`, `bellmanCert_feasible_optimal`, `bellmanCert_infeasible_exact`)
  DIRECTLY FROM THE EXECUTABLE BOOLEAN CHECKER `verifyBellmanCert ... = true` that:
  (1) when `res = some (optLoss, chosen, totalCost)`, the returned path `chosen` is budget-feasible,
  valid, attains exact `totalCost` and `optLoss` (membership in the `MV36` attainable set), AND
  globally minimizes total loss (`IsLeast` optimality over ALL feasible policies `π`), and
  (2) when `res = none`, NO feasible policy exists.
-/

namespace ChordOracle

/-! ## §1. Machine-Checked Proof-Carrying `MV36` Bellman DP Certificate (`B05`) -/

/-- Extended-integer order on `Option Int` (`none = +∞`, `some x ≤ some y ↔ x ≤ y`). -/
private def optLe (a b : Option Int) : Bool :=
  match a, b with
  | _, none => true
  | none, some _ => false
  | some x, some y => decide (x ≤ y)

private def optAdd (a : Option Int) (d : Int) : Option Int :=
  a.map (· + d)

/-- Cumulative cost spent across prefix `0..i-1` under policy `π`. -/
def spendPolicy (cost : Nat → Nat → Nat) (π : Nat → Nat) : Nat → Nat
  | 0 => 0
  | i + 1 => spendPolicy cost π i + cost i (π i)

/-- Cumulative integer loss incurred across prefix `0..i-1` under policy `π`. -/
def lossPolicy (loss : Nat → Nat → Int) (π : Nat → Nat) : Nat → Int
  | 0 => 0
  | i + 1 => lossPolicy loss π i + loss i (π i)

private theorem spendPolicy_mono (cost : Nat → Nat → Nat) (π : Nat → Nat) {i j : Nat}
    (hij : i ≤ j) : spendPolicy cost π i ≤ spendPolicy cost π j := by
  induction j with
  | zero =>
    have hi : i = 0 := Nat.eq_zero_of_le_zero hij
    subst hi; exact Nat.le_refl _
  | succ k ih =>
    cases Nat.eq_or_lt_of_le hij with
    | inl heq => subst heq; exact Nat.le_refl _
    | inr hlt =>
      have hk := ih (Nat.le_of_lt_succ hlt)
      exact Nat.le_trans hk (Nat.le_add_right _ _)

/-- **Core `MV36` Inductive Bellman Lower Bound:** If a potential table `P : Nat → Nat → Option Int`
satisfies `P 0 b = some 0` for `b ≤ cap` and every valid Bellman transition inequality
`P (i + 1) (b + cost i k) ≤ P i b + loss i k`, then for EVERY feasible policy `π` (`spend ≤ cap`,
all chosen options valid), at every prefix `i ≤ C`, `P i (spend π i)` is finite (`some v`) and
`v ≤ lossPolicy loss π i`. -/
private theorem bellman_inductive_lower_bound
    (C cap : Nat) (cost : Nat → Nat → Nat) (loss : Nat → Nat → Int)
    (valid : Nat → Nat → Bool) (P : Nat → Nat → Option Int)
    (h0 : ∀ b ≤ cap, P 0 b = some 0)
    (hStep : ∀ i < C, ∀ b ≤ cap, ∀ k,
      valid i k = true → b + cost i k ≤ cap →
      optLe (P (i + 1) (b + cost i k)) (optAdd (P i b) (loss i k)) = true)
    (π : Nat → Nat)
    (hValid : ∀ i < C, valid i (π i) = true)
    (hBudget : spendPolicy cost π C ≤ cap) :
    ∀ i ≤ C, ∃ v : Int, P i (spendPolicy cost π i) = some v ∧ v ≤ lossPolicy loss π i := by
  intro i hi
  induction i with
  | zero =>
    refine ⟨0, h0 0 (Nat.zero_le _), Int.le_refl _⟩
  | succ m ih =>
    have hmLt : m < C := hi
    obtain ⟨vPrev, hPprev, hLePrev⟩ := ih (Nat.le_of_lt hmLt)
    have hSpendM : spendPolicy cost π m ≤ cap :=
      Nat.le_trans (spendPolicy_mono cost π (Nat.le_of_lt hmLt)) hBudget
    have hSpendNext : spendPolicy cost π m + cost m (π m) ≤ cap :=
      Nat.le_trans (spendPolicy_mono cost π hi) hBudget
    have hTr := hStep m hmLt (spendPolicy cost π m) hSpendM (π m) (hValid m hmLt) hSpendNext
    rw [hPprev] at hTr
    dsimp only [optAdd, Option.map] at hTr
    cases hNext : P (m + 1) (spendPolicy cost π m + cost m (π m)) with
    | none =>
      rw [hNext] at hTr
      simp [optLe] at hTr
    | some vNext =>
      rw [hNext] at hTr
      simp only [optLe, decide_eq_true_eq] at hTr
      refine ⟨vNext, hNext, Int.le_trans hTr (Int.add_le_add_right hLePrev _)⟩

/-- **`MV36` Global `IsLeast` Optimality Refinement:** Under a verified Bellman potential table `P`
whose terminal minimum `optLoss` dominates `P C b` for all `b ≤ cap`, EVERY feasible policy `π`
satisfies `optLoss ≤ lossPolicy loss π C`. -/
private theorem bellmanCert_feasible_optimal
    (C cap : Nat) (cost : Nat → Nat → Nat) (loss : Nat → Nat → Int)
    (valid : Nat → Nat → Bool) (P : Nat → Nat → Option Int) (optLoss : Int)
    (h0 : ∀ b ≤ cap, P 0 b = some 0)
    (hStep : ∀ i < C, ∀ b ≤ cap, ∀ k,
      valid i k = true → b + cost i k ≤ cap →
      optLe (P (i + 1) (b + cost i k)) (optAdd (P i b) (loss i k)) = true)
    (hTerm : ∀ b ≤ cap, optLe (some optLoss) (P C b) = true)
    (π : Nat → Nat)
    (hValid : ∀ i < C, valid i (π i) = true)
    (hBudget : spendPolicy cost π C ≤ cap) :
    optLoss ≤ lossPolicy loss π C := by
  obtain ⟨v, hPC, hLe⟩ :=
    bellman_inductive_lower_bound C cap cost loss valid P h0 hStep π hValid hBudget C (Nat.le_refl _)
  have hT := hTerm (spendPolicy cost π C) hBudget
  rw [hPC] at hT
  simp only [optLe, decide_eq_true_eq] at hT
  exact Int.le_trans hT hLe

/-- **`MV36` Infeasibility Soundness Refinement:** Under a verified Bellman potential table `P`
with `P C b = none` for all `b ≤ cap`, NO feasible policy `π` exists. -/
private theorem bellmanCert_infeasible_exact
    (C cap : Nat) (cost : Nat → Nat → Nat) (loss : Nat → Nat → Int)
    (valid : Nat → Nat → Bool) (P : Nat → Nat → Option Int)
    (h0 : ∀ b ≤ cap, P 0 b = some 0)
    (hStep : ∀ i < C, ∀ b ≤ cap, ∀ k,
      valid i k = true → b + cost i k ≤ cap →
      optLe (P (i + 1) (b + cost i k)) (optAdd (P i b) (loss i k)) = true)
    (hNone : ∀ b ≤ cap, P C b = none) :
    ¬ ∃ π : Nat → Nat, (∀ i < C, valid i (π i) = true) ∧ spendPolicy cost π C ≤ cap := by
  rintro ⟨π, hValid, hBudget⟩
  obtain ⟨v, hPC, _⟩ :=
    bellman_inductive_lower_bound C cap cost loss valid P h0 hStep π hValid hBudget C (Nat.le_refl _)
  rw [hNone (spendPolicy cost π C) hBudget] at hPC
  cases hPC

private def optMin (best : Option (Int × Nat)) (candVal : Int) (candIdx : Nat) : Option (Int × Nat) :=
  match best with
  | none => some (candVal, candIdx)
  | some (v, idx) => if candVal < v then some (candVal, candIdx) else some (v, idx)

private def evalCell (prev : Array (Option Int)) (costs : Array Nat) (losses : Array Int)
    (valids : Array Bool) (b : Nat) : Option (Int × Nat) := Id.run do
  let mut best : Option (Int × Nat) := none
  for k in [:costs.size] do
    if valids[k]! then
      let c := costs[k]!
      if c ≤ b then
        if let some pv := prev[b - c]! then
          best := optMin best (pv + losses[k]!) k
  return best

/-- Executable integer Bellman DP returning BOTH the full `(C + 1) × (cap + 1)` Bellman potential
table `P` and the recovered solution so `verifyBellmanCert` mechanically certifies all `MV36`
conditions on every solved instance. -/
private def solveBellmanIntCertified (cap : Nat) (costs : Array (Array Nat))
    (losses : Array (Array Int)) (valids : Array (Array Bool)) :
    Array (Array (Option Int)) × Option (Int × Array Nat × Nat) := Id.run do
  let cCnt := costs.size
  let initRow : Array (Option Int) := Array.replicate (cap + 1) (some 0)
  let mut table : Array (Array (Option Int)) := Array.mkEmpty (cCnt + 1)
  table := table.push initRow
  let mut dp := initRow
  let mut traces : Array (Array Nat) := Array.mkEmpty cCnt
  for c in [:cCnt] do
    let cRow := costs[c]!
    let lRow := losses[c]!
    let vRow := valids[c]!
    let mut nextDp : Array (Option Int) := Array.mkEmpty (cap + 1)
    let mut traceRow : Array Nat := Array.mkEmpty (cap + 1)
    for b in [:cap + 1] do
      match evalCell dp cRow lRow vRow b with
      | none =>
        nextDp := nextDp.push none
        traceRow := traceRow.push 0
      | some (v, k) =>
        nextDp := nextDp.push (some v)
        traceRow := traceRow.push k
    dp := nextDp
    table := table.push dp
    traces := traces.push traceRow

  match dp[cap]! with
  | none => return (table, none)
  | some optLoss =>
    let mut b := cap
    let mut revChosen : Array Nat := Array.mkEmpty cCnt
    let mut totalCost : Nat := 0
    for step in [:cCnt] do
      let c := cCnt - 1 - step
      let k := (traces[c]!)[b]!
      revChosen := revChosen.push k
      let stepCost := (costs[c]!)[k]!
      totalCost := totalCost + stepCost
      b := b - stepCost
    return (table, some (optLoss, revChosen.reverse, totalCost))

/-- Tail-recursive `Nat`-indexed universal Boolean checker (`allNat n p = true ↔ ∀ i < n, p i = true`). -/
private def allNatAux (n : Nat) (p : Nat → Bool) (i : Nat) : Bool :=
  if _h : i < n then
    if p i then allNatAux n p (i + 1) else false
  else
    true
termination_by n - i

private theorem allNatAux_eq_true (n : Nat) (p : Nat → Bool) (i : Nat) :
    allNatAux n p i = true → ∀ j, i ≤ j → j < n → p j = true := by
  unfold allNatAux
  split
  · rename_i hlt
    cases hpi : p i with
    | false =>
      simp
    | true =>
      simp only [↓reduceIte]
      intro hRec j hij hjn
      cases Nat.eq_or_lt_of_le hij with
      | inl heq => subst heq; exact hpi
      | inr hgt => exact allNatAux_eq_true n p (i + 1) hRec j hgt hjn
  · rename_i hge
    intro _ j hij hjn
    omega
termination_by n - i

private def allNat (n : Nat) (p : Nat → Bool) : Bool :=
  allNatAux n p 0

private theorem allNat_sound (n : Nat) (p : Nat → Bool) (h : allNat n p = true) :
    ∀ j < n, p j = true := fun j hjn =>
  allNatAux_eq_true n p 0 h j (Nat.zero_le _) hjn

/-- Array-indexed cost function matching `spendPolicy`. -/
def costFn (costs : Array (Array Nat)) (i k : Nat) : Nat :=
  (costs[i]!)[k]!

/-- Array-indexed loss function matching `lossPolicy`. -/
def lossFn (losses : Array (Array Int)) (i k : Nat) : Int :=
  (losses[i]!)[k]!

/-- Array-indexed in-bounds validity predicate for cluster `i`, option `k`. -/
def validFn (costs : Array (Array Nat)) (valids : Array (Array Bool)) (i k : Nat) : Bool :=
  decide (k < costs[i]!.size) && (valids[i]!)[k]!

/-- Array-indexed potential table view matching `bellman_inductive_lower_bound`. -/
def potFn (table : Array (Array (Option Int))) (i b : Nat) : Option Int :=
  (table[i]!)[b]!

/-- Array-indexed recovered policy view matching `spendPolicy` / `lossPolicy`. -/
def chosenFn (chosen : Array Nat) (i : Nat) : Nat :=
  chosen[i]!

/-- Executable Boolean Bellman certificate verifier directly connected by machine-checked soundness
theorems (`verifyBellmanCert_some_sound`, `verifyBellmanCert_none_sound`) to `MV36` global
`IsLeast` optimality (including returned-path feasibility/attainability) and exact infeasibility. -/
def verifyBellmanCert (cap : Nat) (costs : Array (Array Nat)) (losses : Array (Array Int))
    (valids : Array (Array Bool)) (table : Array (Array (Option Int)))
    (res : Option (Int × Array Nat × Nat)) : Bool :=
  let cCnt := costs.size
  (losses.size == cCnt) &&
  (valids.size == cCnt) &&
  (table.size == cCnt + 1) &&
  allNat (cCnt + 1) (fun i => table[i]!.size == cap + 1) &&
  allNat cCnt (fun i => losses[i]!.size == costs[i]!.size && valids[i]!.size == costs[i]!.size) &&
  -- 1. Base condition `h0`: ∀ b ≤ cap, P 0 b = some 0
  allNat (cap + 1) (fun b => potFn table 0 b == some 0) &&
  -- 2. Every `MV36` Bellman transition inequality `hStep`
  allNat cCnt (fun i =>
    allNat costs[i]!.size (fun k =>
      if (valids[i]!)[k]! then
        let ck := costFn costs i k
        if ck ≤ cap then
          allNat (cap - ck + 1) (fun b =>
            optLe (potFn table (i + 1) (b + ck)) (optAdd (potFn table i b) (lossFn losses i k)))
        else true
      else true)) &&
  -- 3. Terminal optimality + returned-path attainability (`some`) OR exact infeasibility (`none`)
  match res with
  | none =>
    allNat (cap + 1) (fun b => (potFn table cCnt b).isNone)
  | some (optLoss, chosen, totalCost) =>
    (chosen.size == cCnt) &&
    decide (totalCost ≤ cap) &&
    (potFn table cCnt cap == some optLoss) &&
    allNat cCnt (fun i => validFn costs valids i (chosenFn chosen i)) &&
    (spendPolicy (costFn costs) (chosenFn chosen) cCnt == totalCost) &&
    (lossPolicy (lossFn losses) (chosenFn chosen) cCnt == optLoss) &&
    allNat (cap + 1) (fun b => optLe (some optLoss) (potFn table cCnt b))

private theorem verifyBellmanCert_base_and_step
    (cap : Nat) (costs : Array (Array Nat)) (losses : Array (Array Int))
    (valids : Array (Array Bool)) (table : Array (Array (Option Int)))
    (h0Bool : allNat (cap + 1) (fun b => potFn table 0 b == some 0) = true)
    (hStepBool : allNat costs.size (fun i =>
      allNat costs[i]!.size (fun k =>
        if (valids[i]!)[k]! then
          let ck := costFn costs i k
          if ck ≤ cap then
            allNat (cap - ck + 1) (fun b =>
              optLe (potFn table (i + 1) (b + ck)) (optAdd (potFn table i b) (lossFn losses i k)))
          else true
        else true)) = true) :
    (∀ b ≤ cap, potFn table 0 b = some 0) ∧
    (∀ i < costs.size, ∀ b ≤ cap, ∀ k,
      validFn costs valids i k = true → b + costFn costs i k ≤ cap →
      optLe (potFn table (i + 1) (b + costFn costs i k))
        (optAdd (potFn table i b) (lossFn losses i k)) = true) := by
  constructor
  · intro b hb
    have hEq := allNat_sound (cap + 1) _ h0Bool b (Nat.lt_succ_of_le hb)
    exact beq_iff_eq.mp hEq
  · intro i hi b hb k hk hbk
    have hValPair : k < costs[i]!.size ∧ (valids[i]!)[k]! = true := by
      unfold validFn at hk
      rw [Bool.and_eq_true, decide_eq_true_eq] at hk
      exact hk
    have hRow := allNat_sound costs.size _ hStepBool i hi
    have hOpt := allNat_sound costs[i]!.size _ hRow k hValPair.1
    rw [hValPair.2] at hOpt
    dsimp only at hOpt
    have hckLe : costFn costs i k ≤ cap := Nat.le_trans (Nat.le_add_left _ _) hbk
    simp only [hckLe, ↓reduceIte] at hOpt
    have hbLt : b < cap - costFn costs i k + 1 := by omega
    exact allNat_sound (cap - costFn costs i k + 1) _ hOpt b hbLt

/-- **Direct Machine-Checked `B05` / `MV36` Soundness Theorem (Feasible Case):**
Whenever the executable verifier `verifyBellmanCert` returns `true` on `some (optLoss, chosen, totalCost)`:
1. The returned policy `chosen` is valid, in-bounds, budget-feasible (`spendPolicy = totalCost ≤ cap`),
   and attains exact loss `lossPolicy = optLoss` (membership in the `MV36` attainable set); AND
2. `optLoss` is globally least (`IsLeast`) over EVERY feasible policy `π`. -/
theorem verifyBellmanCert_some_sound
    (cap : Nat) (costs : Array (Array Nat)) (losses : Array (Array Int))
    (valids : Array (Array Bool)) (table : Array (Array (Option Int)))
    (optLoss : Int) (chosen : Array Nat) (totalCost : Nat)
    (hCert : verifyBellmanCert cap costs losses valids table (some (optLoss, chosen, totalCost)) = true) :
    chosen.size = costs.size ∧
    (∀ i < costs.size, chosenFn chosen i < costs[i]!.size ∧ (valids[i]!)[chosenFn chosen i]! = true) ∧
    spendPolicy (costFn costs) (chosenFn chosen) costs.size = totalCost ∧
    totalCost ≤ cap ∧
    lossPolicy (lossFn losses) (chosenFn chosen) costs.size = optLoss ∧
    (∀ π : Nat → Nat,
      (∀ i < costs.size, π i < costs[i]!.size ∧ (valids[i]!)[π i]! = true) →
      spendPolicy (costFn costs) π costs.size ≤ cap →
      optLoss ≤ lossPolicy (lossFn losses) π costs.size) := by
  unfold verifyBellmanCert at hCert
  dsimp only at hCert
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hCert
  obtain ⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, _⟩, h0Bool⟩, hStepBool⟩,
    ⟨⟨⟨⟨⟨⟨hSize, hCap⟩, _⟩, hChosenValid⟩, hSpend⟩, hLoss⟩, hTermBool⟩⟩ := hCert
  obtain ⟨h0, hStep⟩ := verifyBellmanCert_base_and_step cap costs losses valids table h0Bool hStepBool
  refine ⟨hSize, ?_, hSpend, hCap, hLoss, ?_⟩
  · intro i hi
    have hv := allNat_sound costs.size _ hChosenValid i hi
    unfold validFn at hv
    rw [Bool.and_eq_true, decide_eq_true_eq] at hv
    exact hv
  · intro π hPiValid hPiBudget
    have hPiFn : ∀ i < costs.size, validFn costs valids i (π i) = true := by
      intro i hi
      unfold validFn
      rw [Bool.and_eq_true, decide_eq_true_eq]
      exact hPiValid i hi
    have hTerm : ∀ b ≤ cap, optLe (some optLoss) (potFn table costs.size b) = true :=
      fun b hb => allNat_sound (cap + 1) _ hTermBool b (Nat.lt_succ_of_le hb)
    exact bellmanCert_feasible_optimal costs.size cap (costFn costs) (lossFn losses)
      (validFn costs valids) (potFn table) optLoss h0 hStep hTerm π hPiFn hPiBudget

/-- **Direct Machine-Checked `B05` / `MV36` Soundness Theorem (Infeasible Case):**
Whenever the executable verifier `verifyBellmanCert` returns `true` on `none`, NO valid
budget-feasible policy `π` exists. -/
theorem verifyBellmanCert_none_sound
    (cap : Nat) (costs : Array (Array Nat)) (losses : Array (Array Int))
    (valids : Array (Array Bool)) (table : Array (Array (Option Int)))
    (hCert : verifyBellmanCert cap costs losses valids table none = true) :
    ¬ ∃ π : Nat → Nat,
      (∀ i < costs.size, π i < costs[i]!.size ∧ (valids[i]!)[π i]! = true) ∧
      spendPolicy (costFn costs) π costs.size ≤ cap := by
  unfold verifyBellmanCert at hCert
  dsimp only at hCert
  simp only [Bool.and_eq_true] at hCert
  obtain ⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, _⟩, h0Bool⟩, hStepBool⟩, hNoneBool⟩ := hCert
  obtain ⟨h0, hStep⟩ := verifyBellmanCert_base_and_step cap costs losses valids table h0Bool hStepBool
  have hNone : ∀ b ≤ cap, potFn table costs.size b = none := by
    intro b hb
    have hbIsNone := allNat_sound (cap + 1) _ hNoneBool b (Nat.lt_succ_of_le hb)
    cases hEq : potFn table costs.size b with
    | none => rfl
    | some v => rw [hEq] at hbIsNone; simp at hbIsNone
  rintro ⟨π, hPiValid, hPiBudget⟩
  have hPiFn : ∀ i < costs.size, validFn costs valids i (π i) = true := by
    intro i hi
    unfold validFn
    rw [Bool.and_eq_true, decide_eq_true_eq]
    exact hPiValid i hi
  exact bellmanCert_infeasible_exact costs.size cap (costFn costs) (lossFn losses)
    (validFn costs valids) (potFn table) h0 hStep hNone ⟨π, hPiFn, hPiBudget⟩

/-! ## §2. Strict RFC-8259 Duplicate-Key-Rejecting JSON Parser (`B03`) -/

private structure JsonCursor where
  chars : Array Char
  pos : Nat

private def JsonCursor.eof (c : JsonCursor) : Bool :=
  c.pos ≥ c.chars.size

private def JsonCursor.peek? (c : JsonCursor) : Option Char :=
  if h : c.pos < c.chars.size then some c.chars[c.pos] else none

private def JsonCursor.advance (c : JsonCursor) : JsonCursor :=
  { c with pos := c.pos + 1 }

private def isJsonWs (ch : Char) : Bool :=
  ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r'

private def skipWs (c : JsonCursor) : JsonCursor := Id.run do
  let mut cur := c
  while h : cur.pos < cur.chars.size do
    if isJsonWs cur.chars[cur.pos] then
      cur := { cur with pos := cur.pos + 1 }
    else
      break
  return cur

private def hexVal (ch : Char) : Option Nat :=
  let n := ch.toNat
  if '0'.toNat ≤ n && n ≤ '9'.toNat then some (n - '0'.toNat)
  else if 'a'.toNat ≤ n && n ≤ 'f'.toNat then some (10 + n - 'a'.toNat)
  else if 'A'.toNat ≤ n && n ≤ 'F'.toNat then some (10 + n - 'A'.toNat)
  else none

private def parseHex4 (c : JsonCursor) : Except String (Nat × JsonCursor) := do
  if c.pos + 4 > c.chars.size then
    throw "truncated \\uXXXX escape"
  let mut val : Nat := 0
  let mut cur := c
  for _ in [:4] do
    let ch := cur.chars[cur.pos]!
    match hexVal ch with
    | some d =>
      val := val * 16 + d
      cur := cur.advance
    | none => throw s!"invalid hex digit `{ch}` in \\u escape"
  return (val, cur)

private def parseJsonString (c : JsonCursor) : Except String (String × JsonCursor) := do
  if c.peek? != some '"' then
    throw "expected '\"'"
  let mut cur := c.advance
  let mut out : Array Char := #[]
  while !cur.eof do
    let ch := cur.chars[cur.pos]!
    cur := cur.advance
    if ch == '"' then
      return (String.ofList out.toList, cur)
    else if ch.toNat < 0x20 then
      throw "unescaped control character in JSON string"
    else if ch == '\\' then
      match cur.peek? with
      | none => throw "unterminated JSON escape sequence"
      | some esc =>
        cur := cur.advance
        match esc with
        | '"' => out := out.push '"'
        | '\\' => out := out.push '\\'
        | '/' => out := out.push '/'
        | 'b' => out := out.push (Char.ofNat 0x08)
        | 'f' => out := out.push (Char.ofNat 0x0c)
        | 'n' => out := out.push '\n'
        | 'r' => out := out.push '\r'
        | 't' => out := out.push '\t'
        | 'u' =>
          let (u1, cur1) ← parseHex4 cur
          cur := cur1
          if 0xD800 ≤ u1 && u1 ≤ 0xDBFF then
            -- High surrogate: must be followed by low surrogate \uDC00..\uDFFF
            if cur.pos + 2 > cur.chars.size || cur.chars[cur.pos]! != '\\' || cur.chars[cur.pos + 1]! != 'u' then
              throw "lone high surrogate in JSON string"
            cur := cur.advance.advance
            let (u2, cur2) ← parseHex4 cur
            cur := cur2
            if !(0xDC00 ≤ u2 && u2 ≤ 0xDFFF) then
              throw "invalid low surrogate in JSON string"
            let cp := 0x10000 + ((u1 - 0xD800) * 0x400) + (u2 - 0xDC00)
            out := out.push (Char.ofNat cp)
          else if 0xDC00 ≤ u1 && u1 ≤ 0xDFFF then
            throw "lone low surrogate in JSON string"
          else
            out := out.push (Char.ofNat u1)
        | other => throw s!"invalid JSON escape `\\{other}`"
    else
      out := out.push ch
  throw "unterminated JSON string"

private def isDigit (ch : Char) : Bool :=
  '0'.toNat ≤ ch.toNat && ch.toNat ≤ '9'.toNat

private def parseJsonNumber (c : JsonCursor) : Except String (Json × JsonCursor) := do
  let start := c.pos
  let mut cur := c
  if cur.peek? == some '-' then
    cur := cur.advance
  match cur.peek? with
  | none => throw "expected digit in JSON number"
  | some '0' =>
    cur := cur.advance
    if let some nxt := cur.peek? then
      if isDigit nxt then
        throw "leading zero not allowed in RFC-8259 JSON number"
  | some ch =>
    if !isDigit ch then throw s!"invalid JSON number start `{ch}`"
    while !cur.eof && isDigit cur.chars[cur.pos]! do
      cur := cur.advance
  if cur.peek? == some '.' then
    cur := cur.advance
    if cur.eof || !isDigit cur.chars[cur.pos]! then
      throw "expected digit after decimal point in JSON number"
    while !cur.eof && isDigit cur.chars[cur.pos]! do
      cur := cur.advance
  if cur.peek? == some 'e' || cur.peek? == some 'E' then
    cur := cur.advance
    if cur.peek? == some '+' || cur.peek? == some '-' then
      cur := cur.advance
    if cur.eof || !isDigit cur.chars[cur.pos]! then
      throw "expected exponent digit in JSON number"
    let mut expVal : Nat := 0
    while !cur.eof && isDigit cur.chars[cur.pos]! do
      expVal := expVal * 10 + (cur.chars[cur.pos]!.toNat - '0'.toNat)
      if expVal > 300 then
        throw "JSON number exponent magnitude exceeds IEEE-754 safety limit 300"
      cur := cur.advance
  let tok := String.ofList (cur.chars.extract start cur.pos).toList
  match Json.parse tok with
  | .ok j@(.num _) => return (j, cur)
  | .ok _ => throw s!"unexpected non-numeric token `{tok}`"
  | .error e => throw s!"invalid JSON number `{tok}`: {e}"

private def consumeLiteral (c : JsonCursor) (lit : String) : Except String JsonCursor := do
  let ls := lit.toList.toArray
  if c.pos + ls.size > c.chars.size then
    throw s!"expected `{lit}`"
  for i in [:ls.size] do
    if c.chars[c.pos + i]! != ls[i]! then
      throw s!"expected `{lit}`"
  return { c with pos := c.pos + ls.size }

private partial def parseJsonVal (depth : Nat) (c : JsonCursor) : Except String (Json × JsonCursor) := do
  if depth > 128 then
    throw "JSON nesting depth exceeds safety limit 128"
  let cur := skipWs c
  match cur.peek? with
  | none => throw "unexpected end of JSON input"
  | some '"' =>
    let (s, nxt) ← parseJsonString cur
    return (Json.str s, nxt)
  | some 't' =>
    let nxt ← consumeLiteral cur "true"
    return (Json.bool true, nxt)
  | some 'f' =>
    let nxt ← consumeLiteral cur "false"
    return (Json.bool false, nxt)
  | some 'n' =>
    let nxt ← consumeLiteral cur "null"
    return (Json.null, nxt)
  | some '[' =>
    let mut cur2 := skipWs cur.advance
    let mut elems : Array Json := #[]
    if cur2.peek? == some ']' then
      return (Json.arr #[], cur2.advance)
    while true do
      let (v, cur3) ← parseJsonVal (depth + 1) cur2
      elems := elems.push v
      let cur4 := skipWs cur3
      match cur4.peek? with
      | some ',' => cur2 := skipWs cur4.advance
      | some ']' => return (Json.arr elems, cur4.advance)
      | _ => throw "expected `,` or `]` in JSON array"
    throw "unreachable"
  | some '{' =>
    let mut cur2 := skipWs cur.advance
    let mut pairs : Array (String × Json) := #[]
    let mut seen : Std.HashSet String := {}
    if cur2.peek? == some '}' then
      return (Json.mkObj [], cur2.advance)
    while true do
      let curKey := skipWs cur2
      if curKey.peek? != some '"' then
        throw "expected string key in JSON object"
      let (k, curAfterKey) ← parseJsonString curKey
      if seen.contains k then
        throw s!"duplicate JSON object key `{k}`"
      seen := seen.insert k
      let curColon := skipWs curAfterKey
      if curColon.peek? != some ':' then
        throw s!"expected `:` after JSON key `{k}`"
      let (v, curAfterVal) ← parseJsonVal (depth + 1) curColon.advance
      pairs := pairs.push (k, v)
      let curSep := skipWs curAfterVal
      match curSep.peek? with
      | some ',' => cur2 := skipWs curSep.advance
      | some '}' => return (Json.mkObj pairs.toList, curSep.advance)
      | _ => throw "expected `,` or `}` in JSON object"
    throw "unreachable"
  | some ch =>
    if ch == '-' || isDigit ch then
      parseJsonNumber cur
    else
      throw s!"unexpected character `{ch}` in JSON input"

private def parseJsonStrict (raw : String) : Except String Json := do
  let (v, rest) ← parseJsonVal 0 { chars := raw.toList.toArray, pos := 0 }
  let tail := skipWs rest
  if !tail.eof then
    throw "trailing non-whitespace content after JSON value"
  return v

/-! ## §3. Trusted Kernel (`Kernel.whnf`) Reduction & Expr Construction Helpers -/

private def litNat (n : Nat) : Expr := Expr.lit (.natVal n)

private def litBool (b : Bool) : Expr :=
  if b then mkConst ``Bool.true else mkConst ``Bool.false

private def tyNat : Expr := mkConst ``Nat
private def tyProd (α β : Expr) : Expr := mkApp2 (mkConst ``Prod [Level.zero, Level.zero]) α β

private def mkPairExpr (α β a b : Expr) : Expr :=
  mkApp4 (mkConst ``Prod.mk [Level.zero, Level.zero]) α β a b

private def mkListExpr (α : Expr) (xs : List Expr) : Expr :=
  xs.foldr (fun hd tl => mkApp3 (mkConst ``List.cons [Level.zero]) α hd tl)
    (mkApp (mkConst ``List.nil [Level.zero]) α)

private def mkTimesExpr (a b c : Nat) : Expr :=
  mkPairExpr tyNat (tyProd tyNat tyNat) (litNat a) (mkPairExpr tyNat tyNat (litNat b) (litNat c))

private def kWhnf (env : Environment) (e : Expr) : Except String Expr :=
  match Kernel.whnf env {} e with
  | .ok v => .ok v
  | .error _ => .error s!"kernel reduction failed for `{e}`"

private partial def kNat (env : Environment) (e : Expr) : Except String Nat := do
  let v ← kWhnf env e
  match v with
  | .lit (.natVal n) => .ok n
  | .const ``Nat.zero _ => .ok 0
  | .app (.const ``Nat.succ _) k => return (← kNat env k) + 1
  | other => .error s!"expected kernel Nat literal, got `{other}`"

private def kBool (env : Environment) (e : Expr) : Except String Bool := do
  let v ← kWhnf env e
  match v with
  | .const ``Bool.true _ => .ok true
  | .const ``Bool.false _ => .ok false
  | other => .error s!"expected kernel Bool, got `{other}`"

private def kPair {α β : Type} (env : Environment)
    (fa : Expr → Except String α) (fb : Expr → Except String β) (e : Expr) :
    Except String (α × β) := do
  let v ← kWhnf env e
  if v.isAppOfArity ``Prod.mk 4 then
    let args := v.getAppArgs
    return (← fa args[2]!, ← fb args[3]!)
  else
    .error s!"expected Prod.mk, got `{v}`"

private partial def kList {α : Type} (env : Environment)
    (elemFn : Expr → Except String α) (e : Expr) : Except String (List α) := do
  let v ← kWhnf env e
  if v.isAppOfArity ``List.nil 1 then
    .ok []
  else if v.isAppOfArity ``List.cons 3 then
    let args := v.getAppArgs
    let hd ← elemFn args[1]!
    let tl ← kList env elemFn args[2]!
    .ok (hd :: tl)
  else
    .error s!"expected List constructor, got `{v}`"

private def kAppNat (env : Environment) (nm : Name) (args : Array Expr) : Except String Nat :=
  kNat env (mkAppN (mkConst nm) args)

private def kAppBool (env : Environment) (nm : Name) (args : Array Expr) : Except String Bool :=
  kBool env (mkAppN (mkConst nm) args)

private def kTimes (env : Environment) (e : Expr) : Except String (Nat × Nat × Nat) :=
  kPair env (kNat env) (kPair env (kNat env) (kNat env)) e

private def countActiveLevels (env : Environment) (n : Nat) : Except String Nat := do
  let mut cur := n
  let mut lvls := 0
  while cur > 0 do
    lvls := lvls + 1
    let nxt ← kAppNat env `Chord.V73.GroupedPaged.Subquadratic.older #[litNat cur]
    if nxt ≥ cur then
      throw s!"non-decreasing `older` step at {cur}"
    cur := nxt
  return lvls

/-! ## §4. Strict JSON Field Helpers & Aggregate Resource Accounting (`B04`) -/

private def jNat (n : Nat) : Json := Json.num n
private def jInt (z : Int) : Json := Json.num z
private def jBool (b : Bool) : Json := Json.bool b
private def jStr (s : String) : Json := Json.str s
private def jNatList (xs : List Nat) : Json := Json.arr (xs.map jNat).toArray

private partial def canonicalizeJson : Json → Json
  | .obj m =>
    let pairs := m.toList.mergeSort (fun a b => a.1 ≤ b.1)
    Json.mkObj (pairs.map fun (k, v) => (k, canonicalizeJson v))
  | .arr xs => Json.arr (xs.map canonicalizeJson)
  | other => other

private def maxTotalRequests : Nat := 32
private def maxTotalCases : Nat := 10000
private def maxTotalTiles : Nat := 200000
private def maxTotalHubOps : Nat := 50000
private def maxTotalDpWork : Nat := 50000000

private structure WorkBudget where
  casesUsed : Nat := 0
  tilesUsed : Nat := 0
  hubOpsUsed : Nat := 0
  dpWorkUsed : Nat := 0

private def WorkBudget.addCases (b : WorkBudget) (n : Nat) : Except String WorkBudget :=
  if b.casesUsed + n > maxTotalCases then
    .error s!"aggregate batch case limit exceeded: {b.casesUsed + n} > {maxTotalCases}"
  else
    .ok { b with casesUsed := b.casesUsed + n }

private def WorkBudget.addTiles (b : WorkBudget) (n : Nat) : Except String WorkBudget :=
  if b.tilesUsed + n > maxTotalTiles then
    .error s!"aggregate batch tile limit exceeded: {b.tilesUsed + n} > {maxTotalTiles}"
  else
    .ok { b with tilesUsed := b.tilesUsed + n }

private def WorkBudget.addHubOps (b : WorkBudget) (n : Nat) : Except String WorkBudget :=
  if b.hubOpsUsed + n > maxTotalHubOps then
    .error s!"aggregate batch HubSpec op limit exceeded: {b.hubOpsUsed + n} > {maxTotalHubOps}"
  else
    .ok { b with hubOpsUsed := b.hubOpsUsed + n }

private def WorkBudget.addDpWork (b : WorkBudget) (n : Nat) : Except String WorkBudget :=
  if b.dpWorkUsed + n > maxTotalDpWork then
    .error s!"aggregate DP work budget exceeded: {b.dpWorkUsed + n} > {maxTotalDpWork}"
  else
    .ok { b with dpWorkUsed := b.dpWorkUsed + n }

private def reqField (obj : Json) (k : String) : Except String Json :=
  obj.getObjVal? k

private def optField (obj : Json) (k : String) : Option Json :=
  match obj.getObjVal? k with
  | .ok v => if v.isNull then none else some v
  | .error _ => none

private def reqNat (obj : Json) (k : String) : Except String Nat := do
  let v ← reqField obj k
  match v.getNat? with
  | .ok n => .ok n
  | .error e => .error s!"field `{k}`: {e}"

private def optNat (obj : Json) (k : String) (defaultVal : Nat) : Except String Nat :=
  match optField obj k with
  | none => .ok defaultVal
  | some v =>
    match v.getNat? with
    | .ok n => .ok n
    | .error e => .error s!"field `{k}`: {e}"

private def reqBool (obj : Json) (k : String) : Except String Bool := do
  let v ← reqField obj k
  match v.getBool? with
  | .ok b => .ok b
  | .error e => .error s!"field `{k}`: {e}"

private def reqStr (obj : Json) (k : String) : Except String String := do
  let v ← reqField obj k
  match v.getStr? with
  | .ok s => .ok s
  | .error e => .error s!"field `{k}`: {e}"

private def reqArr (obj : Json) (k : String) : Except String (Array Json) := do
  let v ← reqField obj k
  match v.getArr? with
  | .ok xs => .ok xs
  | .error e => .error s!"field `{k}`: {e}"

private def parseNatArray (j : Json) (ctx : String) : Except String (Array Nat) := do
  let arr ← match j.getArr? with
    | .ok xs => .ok xs
    | .error e => .error s!"{ctx}: {e}"
  arr.mapM fun x => match x.getNat? with
    | .ok n => .ok n
    | .error e => .error s!"{ctx}: {e}"

private def parseIntArray (j : Json) (ctx : String) : Except String (Array Int) := do
  let arr ← match j.getArr? with
    | .ok xs => .ok xs
    | .error e => .error s!"{ctx}: {e}"
  arr.mapM fun x => match x.getInt? with
    | .ok z => .ok z
    | .error e => .error s!"{ctx}: {e}"

private def parseBoolArray (j : Json) (ctx : String) : Except String (Array Bool) := do
  let arr ← match j.getArr? with
    | .ok xs => .ok xs
    | .error e => .error s!"{ctx}: {e}"
  arr.mapM fun x => match x.getBool? with
    | .ok b => .ok b
    | .error e => .error s!"{ctx}: {e}"

/-! ## §5. Op 1: `ooc_pipeline_batch` -/

private def parseTile (j : Json) : Except String (Nat × Nat × Nat) := do
  let xs ← parseNatArray j "tile"
  if h : xs.size = 3 then
    .ok (xs[0], xs[1], xs[2])
  else
    .error s!"tile must have length 3, got {xs.size}"

private def handleOocCase (env : Environment) (wb : WorkBudget) (c : Json) :
    Except String (Json × WorkBudget) := do
  let tileJsons ← reqArr c "tiles"
  let wb1 ← wb.addTiles tileJsons.size
  let tiles ← tileJsons.mapM parseTile
  let mut cur1 := mkTimesExpr 0 0 0
  let mut older2 := mkTimesExpr 0 0 0
  let mut cur2 := mkTimesExpr 0 0 0
  for (a, b, d) in tiles do
    let te := mkTimesExpr a b d
    let n1 ← kTimes env (mkApp2 (mkConst `Chord.V80.OutOfCoreStreaming.tick) cur1 te)
    cur1 := mkTimesExpr n1.1 n1.2.1 n1.2.2
    let n2 ← kTimes env (mkApp3 (mkConst `Chord.V80.OutOfCoreStreaming.tick2) cur2 older2 te)
    older2 := cur2
    cur2 := mkTimesExpr n2.1 n2.2.1 n2.2.2
  let r1 ← kTimes env cur1
  let r2 ← kTimes env cur2
  let mut fields : List (String × Json) := [
    ("run2_final", jNatList [r2.1, r2.2.1, r2.2.2]),
    ("run2_makespan", jNat r2.2.2),
    ("run_final", jNatList [r1.1, r1.2.1, r1.2.2]),
    ("run_makespan", jNat r1.2.2),
    ("tile_count", jNat tiles.size)
  ]
  if let some rj := optField c "reads" then
    let w ← reqNat rj "w"
    let extra ← reqNat rj "extra"
    let cache ← reqNat rj "cache"
    let v ← kAppNat env `Chord.V80.OutOfCoreStreaming.reads #[litNat w, litNat extra, litNat cache]
    fields := fields ++ [("reads_bytes", jNat v)]
  if let some aj := optField c "arena" then
    let sl ← reqNat aj "slots"
    let i ← reqNat aj "i"
    let o ← reqNat aj "o"
    let live ← reqNat aj "live"
    let work ← reqNat aj "work"
    let ov ← reqNat aj "overhead"
    let v ← kAppNat env `Chord.V80.OutOfCoreStreaming.arena
      #[litNat sl, litNat i, litNat o, litNat live, litNat work, litNat ov]
    fields := fields ++ [("arena_bytes", jNat v)]
  if let some sj := optField c "spill" then
    let w ← reqNat sj "w"
    let k ← reqNat sj "k"
    let l ← reqNat sj "l"
    let s ← reqNat sj "s"
    let spillIo := w + 2 * l * s
    let replayIo := (k + 1) * w
    fields := fields ++ [
      ("ooc10_rhs", jBool (decide (2 * l * s < k * w))),
      ("replay_io", jNat replayIo),
      ("spill_beats_replay", jBool (decide (spillIo < replayIo))),
      ("spill_io", jNat spillIo)
    ]
  if let some pj := optField c "page_slot" then
    let mx ← reqNat pj "mixer"
    let ex ← reqNat pj "expert"
    let nu ← reqNat pj "neuron"
    let vb ← reqNat pj "vocab"
    let v ← kAppNat env `Chord.V80.OutOfCoreStreaming.pageSlot #[litNat mx, litNat ex, litNat nu, litNat vb]
    fields := fields ++ [("page_slot_bytes", jNat v)]
  if let some recj := optField c "record" then
    let params ← reqNat recj "params"
    let p ← reqNat recj "p"
    let d ← reqNat recj "d"
    let rails ← reqNat recj "rails"
    let recVec ← kList env (kNat env)
      (mkAppN (mkConst `Chord.V80.OutOfCoreStreaming.record) #[litNat params, litNat p, litNat d, litNat rails])
    fields := fields ++ [("record", jNatList recVec)]
  return (Json.mkObj fields, wb1)

/-! ## §6. Op 2: `hub_spec_batch` -/

private def parsePathExpr (s : String) : Except String Expr :=
  match s with
  | "full" => .ok (mkConst `Chord.V80.ParetoHub.Path.full)
  | "dsa" => .ok (mkConst `Chord.V80.ParetoHub.Path.dsa)
  | "ced" => .ok (mkConst `Chord.V80.ParetoHub.Path.ced)
  | "qsa" => .ok (mkConst `Chord.V80.ParetoHub.Path.qsa)
  | "dyadic" => .ok (mkConst `Chord.V80.ParetoHub.Path.dyadic)
  | other => .error s!"unknown Path `{other}`"

private def parseOpExpr (j : Json) : Except String Expr := do
  let kind ← reqStr j "kind"
  match kind with
  | "delta" =>
    let p ← reqNat j "p"
    let heads ← reqNat j "heads"
    let dk ← reqNat j "dk"
    let dv ← reqNat j "dv"
    .ok (mkApp4 (mkConst `Chord.V80.ParetoHub.Op.delta) (litNat p) (litNat heads) (litNat dk) (litNat dv))
  | "readKV" =>
    let ps ← reqStr j "path"
    let p ← parsePathExpr ps
    .ok (mkApp (mkConst `Chord.V80.ParetoHub.Op.readKV) p)
  | "feature" =>
    let experts ← reqNat j "experts"
    let live ← reqNat j "live"
    let shared ← reqNat j "shared"
    let latent ← reqNat j "latent"
    let width ← reqNat j "width"
    let square ← reqBool j "square"
    let bank := mkAppN (mkConst `Chord.V80.ParetoHub.Bank.mk)
      #[litNat experts, litNat live, litNat shared, litNat latent, litNat width, litBool square]
    .ok (mkApp (mkConst `Chord.V80.ParetoHub.Op.feature) bank)
  | other => .error s!"unknown Op kind `{other}`"

private def parseTableExpr (j : Json) : Except String Expr := do
  let layer ← reqNat j "layer"
  let rows ← reqNat j "rows"
  let width ← reqNat j "width"
  let shards ← reqNat j "shards"
  let hot ← reqNat j "hot"
  .ok (mkAppN (mkConst `Chord.V80.ParetoHub.Table.mk)
    #[litNat layer, litNat rows, litNat width, litNat shards, litNat hot])

private def parseTailPairExpr (j : Json) : Except String Expr := do
  let xs ← parseNatArray j "tail_pair"
  if h : xs.size = 2 then
    .ok (mkPairExpr tyNat tyNat (litNat xs[0]) (litNat xs[1]))
  else
    .error s!"tail pair must have length 2, got {xs.size}"

private def applyAblationExpr (name : String) (hExpr : Expr) : Except String Expr :=
  match name with
  | "none" => .ok hExpr
  | "no_retrieval" | "ablateNoRetrieval" => .ok (mkApp (mkConst `Chord.V80.ParetoHub.ablateNoRetrieval) hExpr)
  | "dense_attn" | "ablateDenseAttn" => .ok (mkApp (mkConst `Chord.V80.ParetoHub.ablateDenseAttn) hExpr)
  | "rank1" | "ablateRank1" => .ok (mkApp (mkConst `Chord.V80.ParetoHub.ablateRank1) hExpr)
  | "tied_vocab" | "ablateTiedVocab" => .ok (mkApp (mkConst `Chord.V80.ParetoHub.ablateTiedVocab) hExpr)
  | "dense_ffn" | "ablateDenseFFN" => .ok (mkApp (mkConst `Chord.V80.ParetoHub.ablateDenseFFN) hExpr)
  | "adamw" | "ablateAdamW" => .ok (mkApp (mkConst `Chord.V80.ParetoHub.ablateAdamW) hExpr)
  | other => .error s!"unknown ablation `{other}`"

private def handleHubCase (env : Environment) (wb : WorkBudget) (c : Json) :
    Except String (Json × WorkBudget) := do
  let rails ← reqNat c "rails"
  let d ← reqNat c "d"
  let vocab ← reqNat c "vocab"
  let banks ← reqNat c "banks"
  let opsArr ← reqArr c "ops"
  let wb1 ← wb.addHubOps opsArr.size
  let opExprs ← opsArr.mapM parseOpExpr
  let tablesArr ← reqArr c "tables"
  let tableExprs ← tablesArr.mapM parseTableExpr
  let tied ← reqBool c "tied"
  let head ← reqNat c "head"
  let tailsArr ← reqArr c "tails"
  let tailExprs ← tailsArr.mapM parseTailPairExpr
  let draft ← reqNat c "draft"
  let chunk ← reqNat c "chunk"
  let o6 ← reqBool c "o6"

  let tyOp := mkConst `Chord.V80.ParetoHub.Op
  let tyTbl := mkConst `Chord.V80.ParetoHub.Table
  let baseH := mkAppN (mkConst `Chord.V80.ParetoHub.HubSpec.mk) #[
    litNat rails, litNat d, litNat vocab, litNat banks,
    mkListExpr tyOp opExprs.toList,
    mkListExpr tyTbl tableExprs.toList,
    litBool tied, litNat head,
    mkListExpr (tyProd tyNat tyNat) tailExprs.toList,
    litNat draft, litNat chunk, litBool o6
  ]
  let hExpr ← match optField c "ablation" with
    | none => .ok baseH
    | some aj =>
      match aj.getStr? with
      | .ok s => applyAblationExpr s baseH
      | .error e => .error s!"field `ablation`: {e}"

  let hWhnf ← kWhnf env hExpr
  if !hWhnf.isAppOfArity `Chord.V80.ParetoHub.HubSpec.mk 12 then
    throw s!"expected reduced HubSpec.mk, got `{hWhnf}`"
  let ha := hWhnf.getAppArgs
  let outBanks ← kNat env ha[3]!
  let outTied ← kBool env ha[6]!
  let outO6 ← kBool env ha[11]!
  let opsLen ← kNat env (mkApp2 (mkConst ``List.length [Level.zero]) tyOp ha[4]!)
  let ready ← kAppBool env `Chord.V80.ParetoHub.ready #[hWhnf]
  let fixedOps ← kAppNat env `Chord.V80.ParetoHub.fixedOps #[hWhnf]
  let nr ← kAppNat env `Chord.V80.ParetoHub.nr #[hWhnf]
  let nt ← kAppNat env `Chord.V80.ParetoHub.nt #[hWhnf]
  let stateBytes ← kAppNat env `Chord.V80.ParetoHub.state #[hWhnf]
  let tableParams ← kAppNat env `Chord.V80.ParetoHub.tableParams #[hWhnf]
  let shape ← kList env (kNat env) (mkApp (mkConst `Chord.V80.ParetoHub.shape) hWhnf)
  let privTot ← kAppNat env `Chord.V80.ParetoHub.privateFF #[hWhnf, litBool false]
  let privAct ← kAppNat env `Chord.V80.ParetoHub.privateFF #[hWhnf, litBool true]
  let ranksOk ← kAppBool env `Chord.V80.ParetoHub.ranksOK #[ha[1]!, ha[8]!]

  return (Json.mkObj [
    ("banks", jNat outBanks),
    ("fixed_ops", jNat fixedOps),
    ("nr", jNat nr),
    ("nt", jNat nt),
    ("o6", jBool outO6),
    ("ops_length", jNat opsLen),
    ("private_ff_active", jNat privAct),
    ("private_ff_total", jNat privTot),
    ("ranks_ok", jBool ranksOk),
    ("ready", jBool ready),
    ("shape", jNatList shape),
    ("state_bytes", jNat stateBytes),
    ("table_params", jNat tableParams),
    ("tied", jBool outTied)
  ], wb1)

/-! ## §7. Op 3: `adaptive_layout_batch` -/

private def handleAdaptiveCase (env : Environment) (wb : WorkBudget) (c : Json) :
    Except String (Json × WorkBudget) := do
  let seqlen ← reqNat c "seqlen"
  let budget ← reqNat c "extra_page_budget"
  let beam ← reqNat c "beam_width"
  let pageSize ← optNat c "page_size" 16
  let windowSize ← optNat c "window_size" 256
  let sinkTokens ← optNat c "sink_tokens" 4
  if pageSize = 0 then
    throw "field `page_size` must be > 0"
  let isCanon := pageSize == 16 && windowSize == 256 && sinkTokens == 4
  let nPagesMax ←
    if isCanon then kAppNat env `Chord.V73.GroupedPaged.Subquadratic.pages #[litNat seqlen]
    else pure ((seqlen - windowSize - sinkTokens) / pageSize)
  let nLevels ← countActiveLevels env nPagesMax
  let lvls := List.range nLevels
  let widths := lvls.map fun j => pageSize * Nat.pow 2 j
  let caps := widths.map fun w => seqlen / w
  let offsets := Id.run do
    let mut acc : Array Nat := Array.mkEmpty nLevels
    let mut off : Nat := 0
    for cap in caps do
      acc := acc.push off
      off := off + cap
    return acc.toList
  let totalSlots ← kAppNat env `Chord.V73.GroupedPaged.Subquadratic.slots
    #[litNat nLevels, litNat (seqlen / pageSize)]
  if caps.foldl (· + ·) 0 != totalSlots then
    throw s!"internal layout slot-sum mismatch at seqlen={seqlen}"
  let quotas ← lvls.mapM fun j =>
    kAppNat env `Chord.V80.AdaptiveRetrieval.quota #[litNat budget, litNat beam, litNat j]
  let avails ← lvls.mapM fun j =>
    kAppNat env `Chord.V80.AdaptiveRetrieval.avail #[litNat nPagesMax, litNat j]
  let front ← kAppNat env `Chord.V80.AdaptiveRetrieval.frontierSize
    #[litNat nPagesMax, litNat budget, litNat beam, litNat nLevels, litNat 0]
  let opens := min front budget
  let lvlBound ← kAppNat env `Chord.V80.AdaptiveRetrieval.levels #[litNat nPagesMax]
  let scVal ← kAppNat env `Chord.V80.AdaptiveRetrieval.splitCap #[litNat nPagesMax, litNat budget, litNat beam]
  let mut fields : List (String × Json) := [
    ("avail_per_level", jNatList avails),
    ("beam_width", jNat beam),
    ("canonical_defaults_applied", jBool isCanon),
    ("extra_page_budget", jNat budget),
    ("full_quota_opens", jNat opens),
    ("level_caps", jNatList caps),
    ("level_offsets", jNatList offsets),
    ("level_quotas", jNatList quotas),
    ("level_widths", jNatList widths),
    ("levels_log_bound", jNat lvlBound),
    ("n_levels", jNat nLevels),
    ("n_pages_max", jNat nPagesMax),
    ("page_size", jNat pageSize),
    ("seqlen", jNat seqlen),
    ("sink_tokens", jNat sinkTokens),
    ("split_cap", jNat scVal),
    ("total_slots", jNat totalSlots),
    ("window_size", jNat windowSize)
  ]
  if isCanon then
    let d ← kAppNat env `Chord.V73.GroupedPaged.Subquadratic.depth #[litNat seqlen]
    let gVal ← kAppNat env `Chord.V73.GroupedPaged.Subquadratic.G #[litNat seqlen]
    let nVal ← kAppNat env `Chord.V73.GroupedPaged.Subquadratic.nodes #[litNat d, litNat nPagesMax]
    let sVal ← kAppNat env `Chord.V73.GroupedPaged.Subquadratic.slots #[litNat d, litNat nPagesMax]
    let ruVal ← kAppNat env `Chord.V80.AdaptiveRetrieval.rowUnits #[litNat seqlen, litNat budget, litNat beam]
    fields := fields ++ [
      ("lean_G", jNat gVal),
      ("lean_depth", jNat d),
      ("lean_nodes", jNat nVal),
      ("lean_pages", jNat nPagesMax),
      ("lean_row_units", jNat ruVal),
      ("lean_slots_remote", jNat sVal)
    ]
  return (Json.mkObj fields, wb)

/-! ## §8. Op 4: `minimax_dp_batch` (With Full `B04` Work Limits & `B05` `MV36` Proof-Carrying Cert) -/

private def handleMinimaxDpCase (env : Environment) (wb : WorkBudget) (c : Json) :
    Except String (Json × WorkBudget) := do
  let cap ← reqNat c "cap_bins"
  if cap > 250000 then
    throw s!"field `cap_bins` ({cap}) exceeds oracle safety limit 250000"
  let costRowsJson ← reqArr c "costs"
  let lossRowsJson ← reqArr c "losses"
  if costRowsJson.size != lossRowsJson.size then
    throw s!"`costs` row count ({costRowsJson.size}) != `losses` row count ({lossRowsJson.size})"
  let costs ← costRowsJson.mapM fun row => parseNatArray row "costs row"
  let losses ← lossRowsJson.mapM fun row => parseIntArray row "losses row"
  let valids ← match optField c "valid" with
    | none => .ok (costs.map fun r => Array.replicate r.size true)
    | some vj =>
      let vRowsJson ← match vj.getArr? with
        | .ok xs => .ok xs
        | .error e => .error s!"field `valid`: {e}"
      if vRowsJson.size != costs.size then
        .error s!"`valid` row count ({vRowsJson.size}) != `costs` row count ({costs.size})"
      else
        vRowsJson.mapM fun row => parseBoolArray row "valid row"
  -- B04: Charge row/table initialization AND trace storage even for empty option rows (`max 1 k`)
  let mut rowWorkFactor : Nat := 1
  for i in [:costs.size] do
    let k := costs[i]!.size
    if losses[i]!.size != k || valids[i]!.size != k then
      throw s!"row {i} width mismatch across costs ({k}), losses ({losses[i]!.size}), valid ({valids[i]!.size})"
    rowWorkFactor := rowWorkFactor + max 1 k
  -- Multiply by 2 to account for both forward solve + `verifyBellmanCert` MV36 verification pass
  let caseDpWork := 2 * (cap + 1) * rowWorkFactor
  let wb1 ← wb.addDpWork caseDpWork

  let extraFields ← match optField c "price_row" with
    | none => .ok ([] : List (String × Json))
    | some pr =>
      let head ← reqNat pr "head"
      let tail ← reqNat pr "tail"
      let width ← reqNat pr "width"
      let rank ← reqNat pr "rank"
      let extra ← optNat pr "extra" 0
      let baseCost ← kAppNat env `Chord.V80.MinimaxVocab.cost
        #[litNat head, litNat tail, litNat width, litNat rank]
      .ok [("price_row_params", jNat (baseCost + extra))]

  let (table, res) := solveBellmanIntCertified cap costs losses valids
  -- B05: Run machine-verified `MV36` Bellman optimality / infeasibility certificate check!
  if !verifyBellmanCert cap costs losses valids table res then
    throw "internal MV36 Bellman certificate verification failed"

  match res with
  | none =>
    return (Json.mkObj ([
      ("cap_bins", jNat cap),
      ("chosen_cost", Json.null),
      ("chosen_indices", Json.arr #[]),
      ("feasible", jBool false),
      ("mv36_bellman_cert_verified", jBool true),
      ("opt_loss", Json.null)
    ] ++ extraFields), wb1)
  | some (optLoss, chosen, totalCost) =>
    return (Json.mkObj ([
      ("cap_bins", jNat cap),
      ("chosen_cost", jNat totalCost),
      ("chosen_indices", jNatList chosen.toList),
      ("feasible", jBool true),
      ("mv36_bellman_cert_verified", jBool true),
      ("opt_loss", jInt optLoss)
    ] ++ extraFields), wb1)

/-! ## §9. Single-Op & Multi-Request Batch Dispatcher (With Aggregate `WorkBudget`) -/

private def mapWithBudget (cases : Array Json) (wb : WorkBudget)
    (f : WorkBudget → Json → Except String (Json × WorkBudget)) :
    Except String (Array Json × WorkBudget) := do
  let mut curWb ← wb.addCases cases.size
  let mut out : Array Json := Array.mkEmpty cases.size
  for c in cases do
    let (res, nxtWb) ← f curWb c
    out := out.push res
    curWb := nxtWb
  return (out, curWb)

private def dispatchSingle (env : Environment) (wb : WorkBudget) (req : Json) :
    Except String (Json × WorkBudget) := do
  let op ← reqStr req "op"
  let cases ← reqArr req "cases"
  let (results, wb1) ← match op with
    | "ooc_pipeline_batch" => mapWithBudget cases wb (handleOocCase env)
    | "hub_spec_batch" => mapWithBudget cases wb (handleHubCase env)
    | "adaptive_layout_batch" => mapWithBudget cases wb (handleAdaptiveCase env)
    | "minimax_dp_batch" => mapWithBudget cases wb (handleMinimaxDpCase env)
    | other => .error s!"unknown oracle op `{other}` (expected one of: ooc_pipeline_batch, hub_spec_batch, adaptive_layout_batch, minimax_dp_batch)"
  return (Json.mkObj [
    ("case_count", jNat results.size),
    ("op", jStr op),
    ("results", Json.arr results)
  ], wb1)

private def dispatchPayload (env : Environment) (req : Json) : Except String Json :=
  match optField req "requests" with
  | some reqsJson => do
    if (optField req "op").isSome || (optField req "cases").isSome then
      throw "ambiguous request: cannot specify both `requests` and `op`/`cases`"
    let reqs ← match reqsJson.getArr? with
      | .ok xs => .ok xs
      | .error e => .error s!"field `requests`: {e}"
    if reqs.size > maxTotalRequests then
      throw s!"batch request count ({reqs.size}) exceeds safety limit {maxTotalRequests}"
    let mut wb : WorkBudget := {}
    let mut resps : Array Json := Array.mkEmpty reqs.size
    for sub in reqs do
      let (resp, wb1) ← dispatchSingle env wb sub
      resps := resps.push resp
      wb := wb1
    return canonicalizeJson <| Json.mkObj [
      ("ok", jBool true),
      ("responses", Json.arr resps),
      ("schema_version", jStr "chord.v8_0.lean_oracle.v1")
    ]
  | none => do
    let (single, _) ← dispatchSingle env {} req
    let op ← reqStr single "op"
    let cnt ← reqNat single "case_count"
    let results ← reqArr single "results"
    return canonicalizeJson <| Json.mkObj [
      ("case_count", jNat cnt),
      ("ok", jBool true),
      ("op", jStr op),
      ("results", Json.arr results),
      ("schema_version", jStr "chord.v8_0.lean_oracle.v1")
    ]

end ChordOracle

def main (args : List String) : IO UInt32 := do
  if !args.isEmpty then
    let err := ChordOracle.canonicalizeJson <| Json.mkObj [
      ("error", Json.str "chord_oracle takes no CLI arguments; pass a single JSON object on stdin"),
      ("ok", Json.bool false),
      ("schema_version", Json.str "chord.v8_0.lean_oracle.v1")
    ]
    IO.eprintln err.compress
    return 1
  let stdin ← IO.getStdin
  let raw ← stdin.readToEnd
  let req ← match ChordOracle.parseJsonStrict raw with
    | .ok r => pure r
    | .error e =>
      let err := ChordOracle.canonicalizeJson <| Json.mkObj [
        ("error", Json.str s!"invalid JSON on stdin: {e}"),
        ("ok", Json.bool false),
        ("schema_version", Json.str "chord.v8_0.lean_oracle.v1")
      ]
      IO.eprintln err.compress
      return 1
  try
    initSearchPath (← findSysroot)
    let env ← importModules #[{ module := `Chord }] {} (trustLevel := 0) (loadExts := false)
    -- Verify MV36 theorem authority is present in the compiled Chord environment
    if !env.contains `Chord.V80.MinimaxVocab.MV36 then
      throw <| IO.userError "missing authoritative theorem `Chord.V80.MinimaxVocab.MV36` in environment"
    match ChordOracle.dispatchPayload env req with
    | .error e =>
      let err := ChordOracle.canonicalizeJson <| Json.mkObj [
        ("error", Json.str e),
        ("ok", Json.bool false),
        ("schema_version", Json.str "chord.v8_0.lean_oracle.v1")
      ]
      IO.eprintln err.compress
      return 1
    | .ok resp =>
      IO.println resp.compress
      return 0
  catch e =>
    let err := ChordOracle.canonicalizeJson <| Json.mkObj [
      ("error", Json.str s!"oracle runtime error: {e}"),
      ("ok", Json.bool false),
      ("schema_version", Json.str "chord.v8_0.lean_oracle.v1")
    ]
    IO.eprintln err.compress
    return 1
