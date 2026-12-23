-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.PromptSubcircuitAndMTPV80

namespace Chord.V80.NativeMTPKernel

noncomputable section

open Finset Matrix Chord Chord.V70 Chord.V70.ZeroBackprop
open Chord.V67 hiding Vec
open Chord.V73 Chord.V73.UnifiedRep Chord.V73.GroupedPaged.Subquadratic
open Chord.V80.ParetoHub Chord.V80.ExecutableHub
open Chord.V80.DenseAttentionBridge
open Chord.V80.DecodeRegimeOptimization
open Chord.V80.PromptSubcircuitAndMTP

variable {v d r n K C : ℕ}

/-! ## Section 1 — Physical Prefix-Crop Dyadic Cache Model (`crop_exact` & `crop_serial`) -/

section Physical

variable {α β : Type} {S P : ℕ}

/-- Parametric physical KV + completed dyadic summary cache state for a single row and layer. -/
structure Buf (α β : Type) where
  /-- Current active prefix length. -/
  len : ℕ
  /-- Backing KV slot array indexed by absolute token position (stale entries `≥ len` unconstrained). -/
  kv : ℕ → α
  /-- Stored dyadic summary nodes indexed by `(level, blockIdx)`. -/
  node : ℕ → ℕ → Option β

/-- Number of completed sink-aligned physical pages of width `P` in a prefix of length `t`. -/
def leaves (S P t : ℕ) : ℕ := (t - S) / P

/-- Number of completed dyadic nodes at level `l` in a prefix of length `t`. -/
def countAt (S P t l : ℕ) : ℕ := leaves S P t / 2 ^ l

/-- Prefix-local deterministic node builder reading only the `P * 2 ^ l` KV tokens in its interval. -/
abbrev Builder (P : ℕ) (α β : Type) := (l i : ℕ) → (Fin (P * 2 ^ l) → α) → β

/-- Evaluate prefix-local builder `f` on the exact token interval `[S + i * P * 2^l, S + (i+1) * P * 2^l)`. -/
def buildAt (S : ℕ) (f : Builder P α β) (x : ℕ → α) (l i : ℕ) : β :=
  f l i (fun j => x (S + i * (P * 2 ^ l) + j.val))

/-- Canonical completed-node map at prefix length `t` (`some (buildAt ...)` for `i < countAt`, else `none`). -/
def imageAt (S : ℕ) (f : Builder P α β) (x : ℕ → α) (t l i : ℕ) : Option β :=
  if i < countAt S P t l then some (buildAt S f x l i) else none

/-- Physical cache invariant: active KV slots `< b.len` match `x`, and `b.node` equals `imageAt` at `b.len`. -/
def okAt (S : ℕ) (f : Builder P α β) (x : ℕ → α) (b : Buf α β) : Prop :=
  (∀ j < b.len, b.kv j = x j) ∧ b.node = imageAt S f x b.len

/-- Append tokens up to length `u` and materialize newly completed dyadic nodes in `[countAt b.len, countAt u)`. -/
def pushTo (S : ℕ) (f : Builder P α β) (x : ℕ → α) (b : Buf α β) (u : ℕ) : Buf α β :=
  let y := fun j => if b.len ≤ j ∧ j < u then x j else b.kv j
  ⟨u, y, fun l i =>
    if countAt S P b.len l ≤ i ∧ i < countAt S P u l then some (buildAt S f y l i) else b.node l i⟩

/-- Zero-replay prefix crop to length `t`: leaves stale KV slots untouched and clears only nodes in `[countAt t, countAt b.len)`. -/
def trim (S P : ℕ) (b : Buf α β) (t : ℕ) : Buf α β :=
  ⟨t, b.kv, fun l i => if countAt S P t l ≤ i ∧ i < countAt S P b.len l then none else b.node l i⟩

/-- Sequential 1-token append of `m` tokens from base cache `b`. -/
def serial (S : ℕ) (f : Builder P α β) (x : ℕ → α) (b : Buf α β) : ℕ → Buf α β
  | 0 => b
  | m + 1 => pushTo S f x (serial S f x b m) (b.len + m + 1)

private theorem countAtMono {t u : ℕ} (h : t ≤ u) (l : ℕ) : countAt S P t l ≤ countAt S P u l :=
  Nat.div_le_div_right (Nat.div_le_div_right (Nat.sub_le_sub_right h S))

/-- Every completed node `(l, i)` with `i < countAt S P t l` lies strictly inside prefix `[0, t)`. -/
theorem end_le {t l i : ℕ} (hp : 0 < P) (hi : i < countAt S P t l) :
    S + (i + 1) * (P * 2 ^ l) ≤ t := by
  have h1 : i + 1 ≤ leaves S P t / 2 ^ l := hi
  have h2 : (i + 1) * 2 ^ l ≤ leaves S P t :=
    (Nat.le_div_iff_mul_le (Nat.pow_pos (by decide : 0 < 2))).mp h1
  have h3 : leaves S P t * P ≤ t - S := Nat.div_mul_le_self (t - S) P
  have h4 : (i + 1) * (P * 2 ^ l) ≤ t - S := by
    calc (i + 1) * (P * 2 ^ l) = ((i + 1) * 2 ^ l) * P := by ring
      _ ≤ leaves S P t * P := Nat.mul_le_mul_right P h2
      _ ≤ t - S := h3
  have hpos : 0 < (i + 1) * (P * 2 ^ l) := Nat.mul_pos (Nat.succ_pos i) (Nat.mul_pos hp (Nat.pow_pos (by decide)))
  omega

/-- Appending tokens up to `u ≥ b.len` preserves `okAt`. -/
theorem push_ok (f : Builder P α β) (x : ℕ → α) (b : Buf α β)
    (hp : 0 < P) (hb : okAt S f x b) {u : ℕ} (hu : b.len ≤ u) :
    okAt S f x (pushTo S f x b u) := by
  have hkv : ∀ j < u, (pushTo S f x b u).kv j = x j := by
    intro j hj; dsimp only [pushTo]
    by_cases hge : b.len ≤ j
    · rw [ite_eq_left ⟨hge, hj⟩]
    · rw [ite_eq_right (fun h => hge h.1)]; exact hb.1 j (by omega)
  refine ⟨hkv, ?_⟩
  funext l i; dsimp only [pushTo, imageAt]
  by_cases hi : i < countAt S P u l
  · rw [ite_eq_left hi]
    by_cases hge : countAt S P b.len l ≤ i
    · rw [ite_eq_left ⟨hge, hi⟩]; congr 1; unfold buildAt; congr 1; funext j
      have hlt : S + i * (P * 2 ^ l) + j.val < u := by
        have hend := end_le (S := S) (P := P) hp hi
        have hj := j.isLt
        have : (i + 1) * (P * 2 ^ l) = i * (P * 2 ^ l) + P * 2 ^ l := by ring
        omega
      exact hkv _ hlt
    · rw [ite_eq_right (fun h => hge h.1), hb.2]; unfold imageAt; rw [ite_eq_left (by omega)]
  · rw [ite_eq_right hi, ite_eq_right (fun h => hi h.2), hb.2]; unfold imageAt
    have hle := countAtMono (S := S) (P := P) hu l
    rw [ite_eq_right (by omega)]

/-- Zero-replay prefix crop exactness: appending up to `u` and trimming to `t ∈ [b.len, u]` yields the
exact same length, active KV prefix `[0, t)`, and complete node table as appending directly to `t`. -/
theorem crop_exact (f : Builder P α β) (x : ℕ → α) (b : Buf α β)
    (hp : 0 < P) (hb : okAt S f x b) {t u : ℕ} (ht : b.len ≤ t) (hu : t ≤ u) :
    let a := trim S P (pushTo S f x b u) t
    let c := pushTo S f x b t
    a.len = c.len ∧ (∀ j < t, a.kv j = c.kv j) ∧ a.node = c.node := by
  have hpu := push_ok f x b hp hb (ht.trans hu)
  have hpt := push_ok f x b hp hb ht
  refine ⟨rfl, fun j hj => (hpu.1 j (lt_of_lt_of_le hj hu)).trans (hpt.1 j hj).symm, ?_⟩
  funext l i; dsimp only [trim, pushTo]
  have hnodeU : (pushTo S f x b u).node l i = imageAt S f x u l i := congrFun (congrFun hpu.2 l) i
  have hnodeT : (pushTo S f x b t).node l i = imageAt S f x t l i := congrFun (congrFun hpt.2 l) i
  change (if countAt S P t l ≤ i ∧ i < countAt S P u l then none else (pushTo S f x b u).node l i) =
    (pushTo S f x b t).node l i
  rw [hnodeU, hnodeT]; unfold imageAt
  have hle := countAtMono (S := S) (P := P) hu l
  by_cases h1 : i < countAt S P t l
  · rw [ite_eq_right (fun h => by omega), ite_eq_left (lt_of_lt_of_le h1 hle), ite_eq_left h1]
  · by_cases h2 : i < countAt S P u l
    · rw [ite_eq_left ⟨by omega, h2⟩, ite_eq_right h1]
    · rw [ite_eq_right (fun h => h2 h.2), ite_eq_right h2, ite_eq_right h1]

/-- Sequential 1-token append of `m` tokens produces length `b.len + m` and preserves `okAt`. -/
theorem serial_ok (f : Builder P α β) (x : ℕ → α) (b : Buf α β)
    (hp : 0 < P) (hb : okAt S f x b) (m : ℕ) :
    (serial S f x b m).len = b.len + m ∧ okAt S f x (serial S f x b m) := by
  induction m with
  | zero => exact ⟨rfl, hb⟩
  | succ m ih =>
    have hstep := push_ok f x (serial S f x b m) hp ih.2 (u := b.len + m + 1) (by omega)
    exact ⟨rfl, hstep⟩

/-- Main physical rollback equivalence: appending `g` speculative tokens and zero-replay cropping to `m ≤ g`
accepted tokens matches sequential 1-token decoding of the `m` accepted tokens on length, active KV `[0, b.len + m)`,
and ALL dyadic summary nodes (while leaving stale KV slots untouched). -/
theorem crop_serial (f : Builder P α β) (x : ℕ → α) (b : Buf α β)
    (hp : 0 < P) (hb : okAt S f x b) {m g : ℕ} (hm : m ≤ g) :
    let t := b.len + m
    let a := trim S P (pushTo S f x b (b.len + g)) t
    let c := serial S f x b m
    a.len = c.len ∧ (∀ j < t, a.kv j = c.kv j) ∧ a.node = c.node := by
  have hce := crop_exact f x b hp hb (t := b.len + m) (u := b.len + g) (by omega) (by omega)
  have hpt := push_ok f x b hp hb (u := b.len + m) (by omega)
  have hso := serial_ok f x b hp hb m
  refine ⟨hce.1.trans hso.1.symm, fun j hj => (hce.2.1 j hj).trans ((hpt.1 j hj).trans (hso.2.1 j (by omega)).symm), ?_⟩
  rw [hce.2.2, hpt.2, hso.2.2, hso.1]; rfl

end Physical

/-! ## Section 2 — Integration with Module `#48` `DyadicState` & Causal Multi-Token Parity -/

/-- Exact remote completed-page count `R_{S,P,W}(t) = (t - S - W) / P` visible to prefix length `t`. -/
def remoteN (S P W t : ℕ) : ℕ := (t - S - W) / P

/-- Exact bridge between Module `#48`/`#35` `pages` (`(t - 260) / 16`) and physical `remoteN`/`leaves` at `S=4, P=16, W=256`. -/
theorem depth48 (t : ℕ) :
    pages t = remoteN 4 16 256 t ∧ pages (t + 256) = leaves 4 16 t := by
  unfold pages remoteN leaves
  exact ⟨by omega, by omega⟩

/-- Prefix crop on Module `#48` `DyadicState`: preserves completed nodes `< pages t / 2^l`, clears nodes `≥ pages t / 2^l`,
and normalizes logical cumulative counters to length `t`. -/
def crop (s : DyadicState d) (t : ℕ) : DyadicState d :=
  let B := built (depth t) t
  ⟨t, fun l i => if i < pages t / 2 ^ l then s.node l i else none, 20 * B - 4 * pages t, 10 * B⟩

/-- Prefix crop preserves `TreeValid` on Module `#48` `DyadicState` for every `t ≤ s.len`. -/
theorem cropValid {k y : Stream d} {s : DyadicState d} {t : ℕ}
    (h : TreeValid k y s) (ht : t ≤ s.len) :
    TreeValid k y (crop s t) := by
  refine ⟨fun l i hi => ?_, Nat.sub_le _ _, rfl⟩
  dsimp only [crop] at hi ⊢
  rw [ite_eq_left hi]
  have hle : pages t / 2 ^ l ≤ pages s.len / 2 ^ l :=
    Nat.div_le_div_right (Nat.div_le_div_right (Nat.sub_le_sub_right ht 260))
  exact h.1 l i (lt_of_lt_of_le hi hle)

/-- Uniqueness of Module `#48` `NodeSummary` determined by `NodeValid`. -/
theorem nodeUnique {k y : Stream d} {a w : ℕ} {u v : NodeSummary d}
    (h : NodeValid k y a w u) (g : NodeValid k y a w v) : u = v := by
  cases u; cases v; congr 1
  · funext i; exact (h.1 i).trans (g.1 i).symm
  · exact h.2.trans g.2.symm

/-- Complete Module `#48` prefix-crop equivalence: `crop s t` preserves `TreeValid`, agrees with `runTree k y t` on
every completed node, clears every node past `pages t / 2^l`, and produces identical `queryTree` outputs for every query `q`. -/
theorem cropLaw {k y : Stream d} {s : DyadicState d} {t : ℕ}
    (h : TreeValid k y s) (ht : t ≤ s.len) :
    TreeValid k y (crop s t) ∧
    (∀ l i, i < pages t / 2 ^ l → (crop s t).node l i = (runTree k y t).node l i) ∧
    (∀ l i, pages t / 2 ^ l ≤ i → (crop s t).node l i = none) ∧
    (∀ q, queryTree (crop s t) k y q = queryTree (runTree k y t) k y q) := by
  have hcv := cropValid h ht
  have hrt := runTree_valid k y t
  refine ⟨hcv, fun l i hi => ?_, fun l i hi => by dsimp only [crop]; rw [ite_eq_right (by omega)], fun q => ?_⟩
  · obtain ⟨ns1, hg1, hv1⟩ := hcv.1 l i hi
    obtain ⟨ns2, hg2, hv2⟩ := hrt.1.1 l i (by rw [hrt.2]; exact hi)
    rw [hg1, hg2, nodeUnique hv1 hv2]
  · rw [queryTree_eq_coarse k y (crop s t) hcv q, queryTree_eq_coarse k y (runTree k y t) hrt.1 q, hrt.2]; rfl

section Parity

variable {α β Y : Type} {S P W : ℕ}

/-- Strictly-causal logical view of cache `b` visible to a query with inclusive prefix length `t`:
`(p_hi, KV[0..t), completed nodes strictly below p_hi)`. -/
def viewAt (S P W t : ℕ) (b : Buf α β) : ℕ × (Fin t → α) × (ℕ → ℕ → Option β) :=
  let r := min (remoteN S P W t) (leaves S P b.len)
  (r, (fun j : Fin t => b.kv j.val), (fun l i : ℕ => if i < r / 2 ^ l then b.node l i else none))

/-- Causal cap invariance: for EVERY `W ≥ 0` and EVERY later length `u ≥ t`, clamping `remoteN` by `leaves u`
never leaks future leaves past `remoteN S P W t`. -/
theorem causalCap {t u : ℕ} (ht : t ≤ u) :
    min (remoteN S P W t) (leaves S P u) = remoteN S P W t := by
  apply min_eq_left
  unfold remoteN leaves
  exact Nat.div_le_div_right (by omega)

/-- Multi-token verification parity: any causal kernel `kernel` depending only on `viewAt` produces the exact same
output at accepted position `b.len + m` under batched `g`-token speculative append (`m ≤ g`) as under sequential
`m`-token decoding. -/
theorem rowParity (f : Builder P α β) (x : ℕ → α) (b : Buf α β)
    (hp : 0 < P) (hb : okAt S f x b) {m g : ℕ} (hm : m ≤ g)
    (kernel : ℕ × (Fin (b.len + m) → α) × (ℕ → ℕ → Option β) → Y) :
    kernel (viewAt S P W (b.len + m) (pushTo S f x b (b.len + g))) =
    kernel (viewAt S P W (b.len + m) (serial S f x b m)) := by
  have hpg := push_ok f x b hp hb (u := b.len + g) (by omega)
  have hso := serial_ok f x b hp hb m
  congr 1
  unfold viewAt
  have hr1 : min (remoteN S P W (b.len + m)) (leaves S P (pushTo S f x b (b.len + g)).len) =
      remoteN S P W (b.len + m) := causalCap (by dsimp only [pushTo]; omega)
  have hr2 : min (remoteN S P W (b.len + m)) (leaves S P (serial S f x b m).len) =
      remoteN S P W (b.len + m) := causalCap (by omega)
  rw [hr1, hr2]
  refine Prod.ext rfl (Prod.ext ?_ ?_)
  · funext j
    exact (hpg.1 j.val (by dsimp only [pushTo]; omega)).trans (hso.2.1 j.val (by omega)).symm
  · funext l i
    dsimp only
    by_cases hi : i < remoteN S P W (b.len + m) / 2 ^ l
    · rw [ite_eq_left hi, ite_eq_left hi, hpg.2, hso.2.2]
      unfold imageAt
      have hle1 : remoteN S P W (b.len + m) / 2 ^ l ≤ countAt S P (pushTo S f x b (b.len + g)).len l :=
        Nat.div_le_div_right (by unfold remoteN leaves; dsimp only [pushTo]; exact Nat.div_le_div_right (by omega))
      have hle2 : remoteN S P W (b.len + m) / 2 ^ l ≤ countAt S P (serial S f x b m).len l :=
        Nat.div_le_div_right (by unfold remoteN leaves; rw [hso.1]; exact Nat.div_le_div_right (by omega))
      rw [ite_eq_left (lt_of_lt_of_le hi hle1), ite_eq_left (lt_of_lt_of_le hi hle2)]
    · rw [ite_eq_right hi, ite_eq_right hi]

/-- Provisional raw-KV-only append without touching the dyadic summary tree (`speculativeTreeWrites = 0`). -/
def pushKVOnly (x : ℕ → α) (b : Buf α β) (u : ℕ) : Buf α β :=
  ⟨u, (fun j => if b.len ≤ j ∧ j < u then x j else b.kv j), b.node⟩

/-- Deferred dyadic construction parity: whenever `g ≤ W`, verifying `g` speculative tokens using ONLY the
pre-existing committed dyadic tree `b.node` (zero speculative tree builds, zero speculative tree clears!)
yields exact `viewAt` parity with sequential decoding at every position `m ≤ g`. -/
theorem deferredRowParity (f : Builder P α β) (x : ℕ → α) (b : Buf α β)
    (hp : 0 < P) (hb : okAt S f x b) {m g : ℕ} (hm : m ≤ g) (hg : g ≤ W)
    (kernel : ℕ × (Fin (b.len + m) → α) × (ℕ → ℕ → Option β) → Y) :
    kernel (viewAt S P W (b.len + m) (pushKVOnly x b (b.len + g))) =
    kernel (viewAt S P W (b.len + m) (serial S f x b m)) := by
  have hso := serial_ok f x b hp hb m
  congr 1; unfold viewAt
  have hr1 : min (remoteN S P W (b.len + m)) (leaves S P (pushKVOnly x b (b.len + g)).len) =
      remoteN S P W (b.len + m) := causalCap (by dsimp only [pushKVOnly]; omega)
  have hr2 : min (remoteN S P W (b.len + m)) (leaves S P (serial S f x b m).len) =
      remoteN S P W (b.len + m) := causalCap (by omega)
  rw [hr1, hr2]
  refine Prod.ext rfl (Prod.ext ?_ ?_)
  · funext j; dsimp only [pushKVOnly]
    have hkv1 : (if b.len ≤ j.val ∧ j.val < b.len + g then x j.val else b.kv j.val) = x j.val := by
      by_cases hge : b.len ≤ j.val
      · rw [ite_eq_left ⟨hge, by omega⟩]
      · rw [ite_eq_right (fun h => hge h.1)]; exact hb.1 j.val (by omega)
    exact hkv1.trans (hso.2.1 j.val (by omega)).symm
  · funext l i; dsimp only [pushKVOnly]
    by_cases hi : i < remoteN S P W (b.len + m) / 2 ^ l
    · rw [ite_eq_left hi, ite_eq_left hi, hb.2, hso.2.2]
      unfold imageAt
      have hleB : remoteN S P W (b.len + m) / 2 ^ l ≤ countAt S P b.len l :=
        Nat.div_le_div_right (by unfold remoteN leaves; exact Nat.div_le_div_right (by omega))
      have hleS : remoteN S P W (b.len + m) / 2 ^ l ≤ countAt S P (serial S f x b m).len l :=
        Nat.div_le_div_right (by unfold remoteN leaves; rw [hso.1]; exact Nat.div_le_div_right (by omega))
      rw [ite_eq_left (lt_of_lt_of_le hi hleB), ite_eq_left (lt_of_lt_of_le hi hleS)]
    · rw [ite_eq_right hi, ite_eq_right hi]

end Parity

/-- Every remote dyadic node `(l, i)` in `[0, remoteN S P W t)` terminates at or before `t - W` (causal even at `W = 0`). -/
theorem remoteEnd {S P W t l i : ℕ} (hp : 0 < P) (hi : i < remoteN S P W t / 2 ^ l) :
    S + (i + 1) * (P * 2 ^ l) + W ≤ t := by
  have h1 : i + 1 ≤ remoteN S P W t / 2 ^ l := hi
  have h2 : (i + 1) * 2 ^ l ≤ remoteN S P W t :=
    (Nat.le_div_iff_mul_le (Nat.pow_pos (by decide : 0 < 2))).mp h1
  have h3 : remoteN S P W t * P ≤ t - S - W := Nat.div_mul_le_self (t - S - W) P
  have h4 : (i + 1) * (P * 2 ^ l) ≤ t - S - W := by
    calc (i + 1) * (P * 2 ^ l) = ((i + 1) * 2 ^ l) * P := by ring
      _ ≤ remoteN S P W t * P := Nat.mul_le_mul_right P h2
      _ ≤ t - S - W := h3
  have hpos : 0 < (i + 1) * (P * 2 ^ l) := Nat.mul_pos (Nat.succ_pos i) (Nat.mul_pos hp (Nat.pow_pos (by decide)))
  omega

/-- Deferred-construction trigger: whenever `j ≤ W` (e.g., `γ + 1 ≤ W`), every remote leaf required at `t + j`
was already committed at base length `t`. -/
theorem oldOnly {S P W t j : ℕ} (hj : j ≤ W) :
    remoteN S P W (t + j) ≤ leaves S P t := by
  unfold remoteN leaves
  exact Nat.div_le_div_right (by omega)

/-- General deferred-tree sufficiency: if `remoteN S P W u ≤ leaves S P T`, then every query prefix `t ≤ u`
achieves exact remote cap `remoteN S P W t` using only the pre-verify tree `leaves S P T`. -/
theorem defer {S P W T u : ℕ} (h : remoteN S P W u ≤ leaves S P T) :
    ∀ t ≤ u, min (remoteN S P W t) (leaves S P T) = remoteN S P W t := fun t ht => by
  apply min_eq_left
  exact (Nat.div_le_div_right (by omega) : remoteN S P W t ≤ remoteN S P W u).trans h

/-- Exact local-window span `L = t - (min S t + P * remoteN S P W t) = min (t - S) W + (t - S - W) % P ≤ W + P - 1`. -/
theorem localSpan {P : ℕ} (S W t : ℕ) (hp : 0 < P) :
    let L := t - (min S t + P * remoteN S P W t)
    L = min (t - S) W + (t - S - W) % P ∧ L ≤ W + P - 1 := by
  dsimp only
  have hdm : P * remoteN S P W t + (t - S - W) % P = t - S - W := by
    unfold remoteN; exact Nat.div_add_mod (t - S - W) P
  have hmod : (t - S - W) % P < P := Nat.mod_lt _ hp
  refine ⟨by omega, by omega⟩

/-- Universal pending-last-token alignment: for any positive emitted count `E ∈ [1, γ + 1]`, anchor index `E - 1`
lies in `[0, γ]` and retained cache length `T + (E - 1) + 1 = T + E ≤ T + γ + 1`. -/
theorem pending {T E γ : ℕ} (hE : 0 < E) (hg : E ≤ γ + 1) :
    E - 1 ≤ γ ∧ T + (E - 1) + 1 = T + E ∧ T + E ≤ T + γ + 1 := by
  omega

/-- Guarded finite floating-point KV record (`isFinite = true` on every coordinate of both `K` and `V`). -/
abbrev FiniteKV (d : ℕ) := Bool → Fin d → {a : Float // a.isFinite = true}

/-- Multi-token verification parity specialized to finite-checked KV operands (protecting locked `tl.dot` MMA
from future `0.0 * NaN = NaN` backward contamination). -/
theorem finiteView {S P W : ℕ} {β Y : Type}
    (f : Builder P (FiniteKV d) β) (x : ℕ → FiniteKV d) (b : Buf (FiniteKV d) β)
    (hp : 0 < P) (hb : okAt S f x b) {m g : ℕ} (hm : m ≤ g)
    (kernel : ℕ × (Fin (b.len + m) → FiniteKV d) × (ℕ → ℕ → Option β) → Y) :
    kernel (viewAt S P W (b.len + m) (pushTo S f x b (b.len + g))) =
    kernel (viewAt S P W (b.len + m) (serial S f x b m)) :=
  rowParity f x b hp hb hm kernel

/-- General recurrent-state non-invertibility obstruction: there exists a deterministic recurrent update `F`
and two distinct pre-states `(s0, s1)` reaching the identical terminal state after a 1-token step, proving
ordinary KV prefix crop cannot restore general recurrent/GDN states without explicit intermediate checkpoints. -/
theorem recurrentNoCrop :
    ∃ (F : ℕ → ℕ → ℕ) (s0 s1 x : ℕ), s0 ≠ s1 ∧ F s0 x = F s1 x :=
  ⟨fun _ x => x, 0, 1, 0, by decide, rfl⟩

/-! ## Section 3 — Exact Rollback Deletion Cardinality, Cross-Moment Pricing & Arithmetic Witnesses -/

/-- Exact set of `(level, nodeIdx)` pairs cleared when cropping committed leaves from `b` down to `a`. -/
def clearSet (D a b : ℕ) : Finset (Σ _ : ℕ, ℕ) :=
  (range D).sigma fun l => Ico (a / 2 ^ l) (b / 2 ^ l)

/-- Exact integer ceiling `⌈m / z⌉ = (m + z - 1) / z`. -/
def rounded (m z : ℕ) : ℕ := (m + z - 1) / z

/-- Exact cardinality of `clearSet D a b` equals `slots D b - slots D a` whenever `a ≤ b`. -/
theorem clearExact (D : ℕ) {a b : ℕ} (h : a ≤ b) :
    (clearSet D a b).card = slots D b - slots D a := by
  unfold clearSet
  rw [Finset.card_sigma, slots_sum, slots_sum]
  have hle : ∀ l ∈ range D, a / 2 ^ l ≤ b / 2 ^ l := fun l _ => Nat.div_le_div_right h
  have hsum : (∑ l ∈ range D, (b / 2 ^ l - a / 2 ^ l)) + ∑ l ∈ range D, a / 2 ^ l = ∑ l ∈ range D, b / 2 ^ l := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun l hl => Nat.sub_add_cancel (hle l hl)
  have hcard : ∀ l ∈ range D, (Ico (a / 2 ^ l) (b / 2 ^ l)).card = b / 2 ^ l - a / 2 ^ l :=
    fun l _ => Nat.card_Ico _ _
  rw [Finset.sum_congr rfl hcard]
  omega

/-- Exact integer ceiling characterization `m ≤ rounded m z * z < m + z` for `0 < z`. -/
theorem roundBound (m : ℕ) {z : ℕ} (hz : 0 < z) :
    m ≤ rounded m z * z ∧ rounded m z * z < m + z := by
  unfold rounded
  have hdm := Nat.div_add_mod (m + z - 1) z
  have hml := Nat.mod_lt (m + z - 1) hz
  have hc : ((m + z - 1) / z) * z = z * ((m + z - 1) / z) := Nat.mul_comm _ _
  omega

/-- Single-level quotient difference bound `y / z - x / z ≤ ⌈m / z⌉` whenever `y ≤ x + m`. -/
theorem oneLevel {x y m z : ℕ} (hz : 0 < z) (h : y ≤ x + m) :
    y / z - x / z ≤ rounded m z := by
  have hrb := roundBound m hz
  have hdmX := Nat.div_add_mod x z
  have hdmY := Nat.div_add_mod y z
  have hmlX := Nat.mod_lt x hz
  have hprod : z * (y / z) < z * (x / z + rounded m z + 1) := by
    have : z * (x / z + rounded m z + 1) = z * (x / z) + rounded m z * z + z := by ring
    omega
  have hlt : y / z < x / z + rounded m z + 1 := Nat.lt_of_mul_lt_mul_left hprod
  omega

/-- General per-level cleared-node ceiling `countAt (T+γ+1) l - countAt (T+n+1) l ≤ ⌈(γ - n) / (P * 2^l)⌉`. -/
theorem clearCeil {S P T γ n : ℕ} (l : ℕ) (hp : 0 < P) (hn : n ≤ γ) :
    countAt S P (T + γ + 1) l - countAt S P (T + n + 1) l ≤ rounded (γ - n) (P * 2 ^ l) := by
  unfold countAt leaves
  rw [Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul]
  exact oneLevel (Nat.mul_pos hp (Nat.pow_pos (by decide))) (by omega)

/-- Short-block (`γ < P`) rollback clears at most `D` dyadic nodes total (at most 1 per level). -/
theorem shortClear {S P T γ n : ℕ} (D : ℕ) (hp : γ < P) (hn : n ≤ γ) :
    (clearSet D (leaves S P (T + n + 1)) (leaves S P (T + γ + 1))).card ≤ D := by
  have hle : leaves S P (T + n + 1) ≤ leaves S P (T + γ + 1) :=
    Nat.div_le_div_right (by omega)
  have hstep : leaves S P (T + γ + 1) ≤ leaves S P (T + n + 1) + 1 := by
    have h1 := oneLevel (x := T + n + 1 - S) (y := T + γ + 1 - S) (m := γ - n) (z := P) (by omega) (by omega)
    have h0 : rounded (γ - n) P ≤ 1 := by
      unfold rounded
      rw [Nat.div_le_iff_le_mul_add_pred (by omega)]
      omega
    unfold leaves; omega
  rw [clearExact D hle, slots_sum, slots_sum]
  have hterm : ∀ l ∈ range D, leaves S P (T + γ + 1) / 2 ^ l ≤ leaves S P (T + n + 1) / 2 ^ l + 1 := fun l _ => by
    have hpow : 0 < 2 ^ l := Nat.pow_pos (by decide)
    have h1 := oneLevel (x := leaves S P (T + n + 1)) (y := leaves S P (T + γ + 1)) (m := 1) (z := 2 ^ l) hpow hstep
    have h0 : rounded 1 (2 ^ l) = 1 := by
      unfold rounded; simp [Nat.div_self hpow]
    omega
  have hsum : ∑ l ∈ range D, leaves S P (T + γ + 1) / 2 ^ l ≤
      ∑ l ∈ range D, (leaves S P (T + n + 1) / 2 ^ l + 1) := Finset.sum_le_sum hterm
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_range, smul_eq_mul, mul_one] at hsum
  omega

/-- Exact count of cleared cross-moment nodes at levels `c, c+1, …, c+D-1`. -/
theorem priceCross {a b : ℕ} (h : a ≤ b) (D c : ℕ) :
    ((range D).sigma (fun l => Ico (a / 2 ^ (c + l)) (b / 2 ^ (c + l)))).card =
      slots D (b / 2 ^ c) - slots D (a / 2 ^ c) := by
  have heq : ((range D).sigma (fun l => Ico (a / 2 ^ (c + l)) (b / 2 ^ (c + l)))) =
      clearSet D (a / 2 ^ c) (b / 2 ^ c) := by
    unfold clearSet; congr 1; funext l
    rw [pow_add, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]
  rw [heq]
  exact clearExact D (Nat.div_le_div_right h)

/-- Exact mixed-precision byte cost of clearing dyadic nodes from `a` to `b` across `L` layers and `H` KV heads. -/
def clearBytes (L H D c a b dh ek ea ec : ℕ) : ℕ :=
  L * H * ((slots D b - slots D a) * (2 * dh * ek + (2 * dh + 2) * ea + 1) +
    (slots (D - c) (b / 2 ^ c) - slots (D - c) (a / 2 ^ c)) * dh * dh * ec)

/-- Kernel-verified (`by decide`, using only permitted foundational axioms) boundary witnesses
(Qwen2.5-7B `a=15→16` clear = `4,535,216 B`; `x=83→84` transition; `W=0` edge). -/
theorem boundary :
    leaves 4 16 259 = 15 ∧
    leaves 4 16 260 = 16 ∧
    (clearSet 11 15 16).card = 5 ∧
    clearBytes 28 4 11 4 15 16 128 2 4 2 = 4535216 ∧
    remoteN 4 16 64 83 = 0 ∧
    remoteN 4 16 64 84 = 1 ∧
    remoteN 4 16 0 20 > leaves 4 16 19 := by decide

/-! ## Section 4 — Deterministic Filter (`top_k` + `min_p` + `top_p`) & Filtered-Target Lossless Law -/

/-- Valid deterministic sampling filter specification `(top_k, min_p, top_p)`. -/
structure Rule where
  /-- Top-k cutoff (`0` disables top-k truncation). -/
  k : ℕ
  /-- Relative min-p threshold `m ∈ [0, 1]`. -/
  m : ℝ
  /-- Nucleus cumulative mass threshold `p ∈ (0, 1]`. -/
  p : ℝ
  /-- Nonnegativity of `min_p`. -/
  hm0 : 0 ≤ m
  /-- Upper bound `min_p ≤ 1`. -/
  hm : m ≤ 1
  /-- Strict positivity of `top_p`. -/
  hp : 0 < p
  /-- Upper bound `top_p ≤ 1`. -/
  hp1 : p ≤ 1

/-- Strict deterministic tie-breaking order `(logit desc, global token ID asc)` matching `triton_sampling_src.py`. -/
def ahead (z : RVec v) (j i : Fin v) : Prop :=
  z i < z j ∨ (z i = z j ∧ j < i)

/-- Post-`top_k` and post-`min_p` surviving candidate set on eligible vocabulary `E`. -/
def stage (c : Rule) (E : Finset (Fin v)) (z : RVec v) : Finset (Fin v) := by
  classical
  exact E.filter fun i =>
    (c.k = 0 ∨ (E.filter fun j => ahead z j i).card < c.k) ∧
    ∀ j ∈ E, c.m * Real.exp (z j) ≤ Real.exp (z i)

/-- Final surviving nucleus support `F ⊆ stage c E z` under strict exclusive-prefix mass `< c.p * Z_surv`. -/
def kept (c : Rule) (E : Finset (Fin v)) (z : RVec v) : Finset (Fin v) := by
  classical
  let B := stage c E z
  exact B.filter fun i =>
    (∑ j ∈ B.filter (fun j => ahead z j i), Real.exp (z j)) < c.p * ∑ j ∈ B, Real.exp (z j)

/-- Prefix-dependent eligible vocabulary domain `E_k(u) ⊆ Fin v` (excluding explicitly masked `-∞` logits). -/
abbrev Domain (v : ℕ) := (k : ℕ) → (Fin k → Fin v) → Finset (Fin v)

/-- Filtered normalized probability distribution on eligible vocabulary `E` under rule `c`. -/
def filteredDist (c : Rule) (E : Finset (Fin v)) (z : RVec v) : RVec v :=
  sliced (kept c E z) z

/-- Prefix kernel obtained by applying deterministic filter `c` on domain `E` to temperature-scaled logit kernel `Z`. -/
def filtered (c : Rule) (E : Domain v) (Z : PrefixKernel v) : PrefixKernel v :=
  fun k u => filteredDist c (E k u) (Z k u)

private theorem aheadIrrefl (z : RVec v) (i : Fin v) : ¬ ahead z i i := by
  unfold ahead; intro h; rcases h with hlt | ⟨_, hlt⟩ <;> exact lt_irrefl _ hlt

private theorem aheadTrans (z : RVec v) {a b c : Fin v} (hab : ahead z a b) (hbc : ahead z b c) : ahead z a c := by
  unfold ahead at *
  rcases hab with h1 | ⟨he1, hl1⟩ <;> rcases hbc with h2 | ⟨he2, hl2⟩
  · exact Or.inl (lt_trans h2 h1)
  · exact Or.inl (he2 ▸ h1)
  · exact Or.inl (he1 ▸ h2)
  · exact Or.inr ⟨he2.trans he1, lt_trans hl1 hl2⟩

private theorem aheadTotal (z : RVec v) {a b : Fin v} (hne : a ≠ b) : ahead z a b ∨ ahead z b a := by
  unfold ahead
  rcases lt_trichotomy (z a) (z b) with hlt | heq | hgt
  · exact Or.inr (Or.inl hlt)
  · rcases lt_trichotomy a b with ha | hab | hb
    · exact Or.inl (Or.inr ⟨heq.symm, ha⟩)
    · exact False.elim (hne hab)
    · exact Or.inr (Or.inr ⟨heq, hb⟩)
  · exact Or.inl (Or.inl hgt)

private theorem existsTopIn (E : Finset (Fin v)) (hE : E.Nonempty) (z : RVec v) :
    ∃ istar ∈ E, ∀ j ∈ E, ¬ ahead z j istar := by
  induction E using Finset.induction with
  | empty => exact False.elim (Finset.not_nonempty_empty hE)
  | insert a s ha ih =>
    by_cases hs : s.Nonempty
    · obtain ⟨b, hb, htop⟩ := ih hs
      have hne : a ≠ b := fun h => ha (h ▸ hb)
      rcases aheadTotal z hne with hab | hba
      · refine ⟨a, mem_insert_self a s, fun j hj => ?_⟩
        rcases mem_insert.mp hj with rfl | hjs
        · exact aheadIrrefl z j
        · intro hja
          by_cases hjb : j = b
          · subst hjb; exact aheadIrrefl z a (aheadTrans z hab hja)
          · exact htop j hjs (aheadTrans z hja hab)
      · refine ⟨b, mem_insert_of_mem hb, fun j hj => ?_⟩
        rcases mem_insert.mp hj with rfl | hjs
        · intro hab; exact aheadIrrefl z j (aheadTrans z hab hba)
        · exact htop j hjs
    · rw [Finset.not_nonempty_iff_eq_empty] at hs; subst hs
      exact ⟨a, mem_singleton_self a, fun j hj => by rw [mem_singleton.mp hj]; exact aheadIrrefl z a⟩

private theorem existsBotIn (E : Finset (Fin v)) (hE : E.Nonempty) (z : RVec v) :
    ∃ w ∈ E, ∀ x ∈ E, x ≠ w → ahead z x w := by
  induction E using Finset.induction with
  | empty => exact False.elim (Finset.not_nonempty_empty hE)
  | insert a s ha ih =>
    by_cases hs : s.Nonempty
    · obtain ⟨b, hb, hbot⟩ := ih hs
      have hne : a ≠ b := fun h => ha (h ▸ hb)
      rcases aheadTotal z hne with hab | hba
      · refine ⟨b, mem_insert_of_mem hb, fun x hx hxb => ?_⟩
        rcases mem_insert.mp hx with rfl | hxs
        · exact hab
        · exact hbot x hxs hxb
      · refine ⟨a, mem_insert_self a s, fun x hx hxa => ?_⟩
        rcases mem_insert.mp hx with rfl | hxs
        · exact False.elim (hxa rfl)
        · by_cases hxb : x = b
          · subst hxb; exact hba
          · exact aheadTrans z (hbot x hxs hxb) hba
    · rw [Finset.not_nonempty_iff_eq_empty] at hs; subst hs
      exact ⟨a, mem_singleton_self a, fun x hx hxa => False.elim (hxa (mem_singleton.mp hx))⟩

/-- Every nonempty eligible set `E` yields a nonempty filtered support `kept c E z` (containing the rank-0 argmax). -/
theorem keptNonempty (c : Rule) (E : Finset (Fin v)) (hE : E.Nonempty) (z : RVec v) :
    (kept c E z).Nonempty := by
  classical
  obtain ⟨istar, hiE, htop⟩ := existsTopIn E hE z
  have hnoAhead : (E.filter fun j => ahead z j istar) = ∅ := by
    rw [Finset.filter_eq_empty_iff]; exact htop
  have hmax : ∀ j ∈ E, z j ≤ z istar := fun j hj => by
    by_contra hlt; push Not at hlt; exact htop j hj (Or.inl hlt)
  have hstage : istar ∈ stage c E z := by
    unfold stage; rw [Finset.mem_filter]
    refine ⟨hiE, ?_, fun j hj => ?_⟩
    · by_cases hk : c.k = 0
      · exact Or.inl hk
      · right; rw [hnoAhead, card_empty]; omega
    · calc c.m * Real.exp (z j) ≤ 1 * Real.exp (z j) := mul_le_mul_of_nonneg_right c.hm (Real.exp_pos _).le
        _ = Real.exp (z j) := one_mul _
        _ ≤ Real.exp (z istar) := Real.exp_le_exp.mpr (hmax j hj)
  have hBsub : stage c E z ⊆ E := Finset.filter_subset _ _
  have hBno : ((stage c E z).filter fun j => ahead z j istar) = ∅ := by
    rw [Finset.filter_eq_empty_iff]; exact fun j hj => htop j (hBsub hj)
  refine ⟨istar, ?_⟩
  unfold kept; dsimp only; rw [Finset.mem_filter]
  refine ⟨hstage, ?_⟩
  rw [hBno, Finset.sum_empty]
  exact mul_pos c.hp (Finset.sum_pos (fun j _ => Real.exp_pos (z j)) ⟨istar, hstage⟩)

/-- Every nonempty eligible set `E` produces a valid normalized `ProbVec` under deterministic filter `c`. -/
theorem filteredProb (c : Rule) (E : Finset (Fin v)) (he : E.Nonempty) (z : RVec v) :
    ProbVec v (filteredDist c E z) := by
  have ⟨i, _⟩ := he
  have hv : 0 < v := Nat.lt_of_le_of_lt (Nat.zero_le _) i.isLt
  exact slicedProb hv (kept c E z) (keptNonempty c E he z) z

/-- When `0 < c.k`, the final filtered support has cardinality at most `c.k` (certifying the `O(top_k)` register bound). -/
theorem keptCardLeTopK (c : Rule) (E : Finset (Fin v)) (z : RVec v) (hk : 0 < c.k) :
    (kept c E z).card ≤ c.k := by
  classical
  have hsub : kept c E z ⊆ E.filter fun i => (E.filter fun j => ahead z j i).card < c.k := by
    intro i hi
    have h1 : i ∈ stage c E z := (Finset.mem_filter.mp hi).1
    have h2 := Finset.mem_filter.mp h1
    rw [Finset.mem_filter]
    refine ⟨h2.1, ?_⟩
    rcases h2.2.1 with h0 | hlt
    · omega
    · exact hlt
  refine (Finset.card_le_card hsub).trans ?_
  set A := E.filter fun i => (E.filter fun j => ahead z j i).card < c.k
  by_contra hgt; push Not at hgt
  have hAne : A.Nonempty := Finset.card_pos.mp (by omega)
  obtain ⟨w, hwA, hlast⟩ := existsBotIn A hAne z
  have hsubE : A.erase w ⊆ E.filter fun j => ahead z j w := by
    intro x hx
    have h1 := Finset.mem_erase.mp hx
    rw [Finset.mem_filter]
    exact ⟨(Finset.mem_filter.mp h1.2).1, hlast x h1.2 h1.1⟩
  have hcard1 : (A.erase w).card ≤ (E.filter fun j => ahead z j w).card := Finset.card_le_card hsubE
  have hcard2 : (A.erase w).card = A.card - 1 := Finset.card_erase_of_mem hwA
  have hwlt : (E.filter fun j => ahead z j w).card < c.k := (Finset.mem_filter.mp hwA).2
  omega

/-- Exact finite-horizon filtered-target lossless speculative verification (`TV == 0` under any adaptive stateful proposal `Q`). -/
theorem filtered_stateExact {σ : Type}
    (c : Rule) (E : Domain v) (Z : PrefixKernel v)
    (Q : σ → PrefixKernel v)
    (yes bonus : σ → Fin v → σ) (no : σ → Fin v → Fin v → σ)
    (hE : ∀ k u, (E k u).Nonempty)
    (hq : ∀ s k u, ProbVec v (Q s k u))
    (K r : ℕ) (s : σ) (k : ℕ) (u : Fin k → Fin v) (w : List (Fin v)) :
    stateTail (filtered c E Z) Q yes bonus no K r s k u w =
      targetTail (filtered c E Z) k u w :=
  stateExact _ Q yes bonus no (fun k' u' => filteredProb c _ (hE k' u') _) hq K r s k u w

/-- Sparse residual support law: whenever `p` vanishes outside `A` (e.g., `|A| ≤ top_k ≤ 128`), `residDist p q`
also vanishes outside `A`, and `∑_{i ∈ A} max (p i - q i) 0 = 1 - overlap p q` (enabling 1-target-scan residual sampling). -/
theorem sparseResidual (p q : RVec v) (hp : ProbVec v p) (hq : ProbVec v q)
    (A : Finset (Fin v)) (hA : ∀ i ∈ Aᶜ, p i = 0) :
    (∀ i ∈ Aᶜ, residDist p q i = 0) ∧ (∑ i ∈ A, max (p i - q i) 0) = 1 - overlap p q := by
  have hres0 : ∀ i ∈ Aᶜ, residDist p q i = 0 := fun i hi => by
    unfold residDist
    split_ifs
    · rfl
    · rw [hA i hi, min_eq_left (hq.1 i), sub_self, zero_div]
  refine ⟨hres0, ?_⟩
  have hmax : ∀ i : Fin v, max (p i - q i) 0 = p i - min (p i) (q i) := fun i => by
    rcases le_total (p i) (q i) with h | h
    · rw [min_eq_left h, max_eq_right (by linarith), sub_self]
    · rw [min_eq_right h, max_eq_left (by linarith)]
  have hout : ∑ i ∈ Aᶜ, (p i - min (p i) (q i)) = 0 :=
    Finset.sum_eq_zero fun i hi => by rw [hA i hi, min_eq_left (hq.1 i), sub_self]
  calc ∑ i ∈ A, max (p i - q i) 0 = ∑ i ∈ A, (p i - min (p i) (q i)) :=
        Finset.sum_congr rfl fun i _ => hmax i
    _ = ∑ i ∈ A, (p i - min (p i) (q i)) + ∑ i ∈ Aᶜ, (p i - min (p i) (q i)) := by rw [hout, add_zero]
    _ = ∑ i, (p i - min (p i) (q i)) := Finset.sum_add_sum_compl A _
    _ = (∑ i, p i) - ∑ i, min (p i) (q i) := Finset.sum_sub_distrib _ _
    _ = 1 - overlap p q := by rw [hp.2]; rfl

/-! ## Section 5 — Optimal Proposal Filtering, Misalignment Bounds & Concrete Counterexamples -/

/-- Exact conditioning of discrete probability vector `r` onto subset `A ⊆ Fin v`. -/
def condOn (r : RVec v) (A : Finset (Fin v)) : RVec v :=
  fun i => if i ∈ A then r i / activeMass r A else 0

/-- Exact conditioning overlap formula `overlap (r|A) (r|D) = r(A ∩ D) / max(r(A), r(D))`. -/
theorem condOverlap (r : RVec v) (hr : ProbVec v r) (A D : Finset (Fin v))
    (ha : 0 < activeMass r A) (hd : 0 < activeMass r D) :
    overlap (condOn r A) (condOn r D) = activeMass r (A ∩ D) / max (activeMass r A) (activeMass r D) := by
  unfold overlap condOn activeMass at *
  rw [← Finset.sum_add_sum_compl (A ∩ D)]
  have hout : ∑ i ∈ (A ∩ D)ᶜ, min (if i ∈ A then r i / ∑ j ∈ A, r j else 0)
      (if i ∈ D then r i / ∑ j ∈ D, r j else 0) = 0 := by
    refine Finset.sum_eq_zero fun i hi => ?_
    have hnot : ¬ (i ∈ A ∧ i ∈ D) := fun ⟨hA, hD⟩ => Finset.mem_compl.mp hi (Finset.mem_inter.mpr ⟨hA, hD⟩)
    by_cases hA : i ∈ A
    · have hD : i ∉ D := fun h => hnot ⟨hA, h⟩
      rw [ite_eq_left hA, ite_eq_right hD, min_eq_right (div_nonneg (hr.1 i) ha.le)]
    · rw [ite_eq_right hA, min_eq_left]
      split_ifs
      · exact div_nonneg (hr.1 i) hd.le
      · exact le_rfl
  rw [hout, add_zero]
  have hin : ∑ i ∈ A ∩ D, min (if i ∈ A then r i / ∑ j ∈ A, r j else 0)
      (if i ∈ D then r i / ∑ j ∈ D, r j else 0) =
      ∑ i ∈ A ∩ D, r i / max (∑ j ∈ A, r j) (∑ j ∈ D, r j) := by
    refine Finset.sum_congr rfl fun i hi => ?_
    rcases Finset.mem_inter.mp hi with ⟨hA, hD⟩
    rw [ite_eq_left hA, ite_eq_left hD]
    rcases le_total (∑ j ∈ A, r j) (∑ j ∈ D, r j) with hle | hle
    · rw [max_eq_right hle, min_eq_right (div_le_div_of_nonneg_left (hr.1 i) ha hle)]
    · rw [max_eq_left hle, min_eq_left (div_le_div_of_nonneg_left (hr.1 i) hd hle)]
  rw [hin, ← Finset.sum_div]

/-- Complete characterization of support-constrained overlap optimizers: `overlap p q = p(S) ↔ ∀ i ∈ S, p i ≤ q i`. -/
theorem optimalIff (p q : RVec v) (S : Finset (Fin v)) (hp : ProbVec v p)
    (hs : ∀ i ∈ Sᶜ, q i = 0) :
    overlap p q = activeMass p S ↔ ∀ i ∈ S, p i ≤ q i := by
  have hout : ∑ i ∈ Sᶜ, min (p i) (q i) = 0 :=
    Finset.sum_eq_zero fun i hi => by rw [hs i hi, min_eq_right (hp.1 i)]
  have hov : overlap p q = ∑ i ∈ S, min (p i) (q i) := by
    unfold overlap; rw [← Finset.sum_add_sum_compl S, hout, add_zero]
  rw [hov]; unfold activeMass
  constructor
  · intro heq i hi
    have hle : ∀ j ∈ S, min (p j) (q j) ≤ p j := fun j _ => min_le_left _ _
    have hmeq : min (p i) (q i) = p i := by
      by_contra hne
      have hlt : min (p i) (q i) < p i := lt_of_le_of_ne (min_le_left _ _) hne
      have hsumlt : ∑ j ∈ S, min (p j) (q j) < ∑ j ∈ S, p j :=
        Finset.sum_lt_sum hle ⟨i, hi, hlt⟩
      linarith
    exact min_eq_left_iff.mp hmeq
  · intro hle
    exact Finset.sum_congr rfl fun i hi => min_eq_left (hle i hi)

/-- Exact acceptance-rate gain/loss decomposition when reconditioning proposal `q` onto subset `D`. -/
theorem reconditionGain (p q : RVec v) (D : Finset (Fin v))
    (hp : ProbVec v p) (hq : ProbVec v q) (hd : 0 < activeMass q D) :
    overlap p (condOn q D) - overlap p q =
      (∑ i ∈ D, min (max (p i - q i) 0) (q i / activeMass q D - q i)) - ∑ i ∈ Dᶜ, min (p i) (q i) := by
  have hsle : activeMass q D ≤ 1 := by
    unfold activeMass
    calc ∑ i ∈ D, q i ≤ ∑ i, q i := Finset.sum_le_univ_sum_of_nonneg hq.1
      _ = 1 := hq.2
  have hge : ∀ i ∈ D, q i ≤ q i / activeMass q D := fun i _ =>
    (le_div_iff₀ hd).mpr (mul_le_of_le_one_right (hq.1 i) hsle)
  have hterm : ∀ i ∈ D, min (p i) (q i / activeMass q D) - min (p i) (q i) =
      min (max (p i - q i) 0) (q i / activeMass q D - q i) := fun i hi => by
    have hqle := hge i hi
    rcases le_total (p i) (q i) with h1 | h1
    · rw [min_eq_left (h1.trans hqle), min_eq_left h1, sub_self, max_eq_right (by linarith), min_eq_left (by linarith)]
    · rw [min_eq_right h1, max_eq_left (by linarith)]
      rcases le_total (p i) (q i / activeMass q D) with h2 | h2
      · rw [min_eq_left h2, min_eq_left (by linarith)]
      · rw [min_eq_right h2, min_eq_right (by linarith)]
  have hout0 : ∑ i ∈ Dᶜ, min (p i) (condOn q D i) = 0 :=
    Finset.sum_eq_zero fun i hi => by
      unfold condOn; rw [ite_eq_right (Finset.mem_compl.mp hi), min_eq_right (hp.1 i)]
  have hin : ∑ i ∈ D, min (p i) (condOn q D i) = ∑ i ∈ D, min (p i) (q i / activeMass q D) :=
    Finset.sum_congr rfl fun i hi => by unfold condOn; rw [ite_eq_left hi]
  have h1 : overlap p (condOn q D) = ∑ i ∈ D, min (p i) (q i / activeMass q D) := by
    unfold overlap; rw [← Finset.sum_add_sum_compl D, hout0, add_zero, hin]
  have h2 : overlap p q = (∑ i ∈ D, min (p i) (q i)) + ∑ i ∈ Dᶜ, min (p i) (q i) := by
    unfold overlap; rw [← Finset.sum_add_sum_compl D]
  rw [h1, h2]
  have hdiff : (∑ i ∈ D, min (p i) (q i / activeMass q D)) - ∑ i ∈ D, min (p i) (q i) =
      ∑ i ∈ D, min (max (p i - q i) 0) (q i / activeMass q D - q i) := by
    rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl hterm
  linarith

/-- Sharp universal reconditioning bound `|overlap p (q|D) - overlap p q| ≤ 1 - q(D)`. -/
theorem reconditionBound (p q : RVec v) (D : Finset (Fin v))
    (hp : ProbVec v p) (hq : ProbVec v q) (hd : 0 < activeMass q D) :
    |overlap p (condOn q D) - overlap p q| ≤ 1 - activeMass q D := by
  rw [reconditionGain p q D hp hq hd]
  have hsle : activeMass q D ≤ 1 := by
    unfold activeMass
    calc ∑ i ∈ D, q i ≤ ∑ i, q i := Finset.sum_le_univ_sum_of_nonneg hq.1
      _ = 1 := hq.2
  have hA_nn : 0 ≤ ∑ i ∈ D, min (max (p i - q i) 0) (q i / activeMass q D - q i) :=
    Finset.sum_nonneg fun i _ => le_min (le_max_right _ _)
      (sub_nonneg.mpr ((le_div_iff₀ hd).mpr (mul_le_of_le_one_right (hq.1 i) hsle)))
  have hA_le : ∑ i ∈ D, min (max (p i - q i) 0) (q i / activeMass q D - q i) ≤ 1 - activeMass q D := by
    calc ∑ i ∈ D, min (max (p i - q i) 0) (q i / activeMass q D - q i)
        ≤ ∑ i ∈ D, (q i / activeMass q D - q i) := Finset.sum_le_sum fun _ _ => min_le_right _ _
      _ = (∑ i ∈ D, q i) / activeMass q D - ∑ i ∈ D, q i := by rw [Finset.sum_sub_distrib, ← Finset.sum_div]
      _ = 1 - activeMass q D := by change activeMass q D / activeMass q D - activeMass q D = _; rw [div_self hd.ne']
  have hB_nn : 0 ≤ ∑ i ∈ Dᶜ, min (p i) (q i) :=
    Finset.sum_nonneg fun i _ => le_min (hp.1 i) (hq.1 i)
  have hB_le : ∑ i ∈ Dᶜ, min (p i) (q i) ≤ 1 - activeMass q D := by
    have hcomp : ∑ i ∈ Dᶜ, q i = 1 - activeMass q D := by
      have := Finset.sum_add_sum_compl D q; unfold activeMass; rw [hq.2] at this; linarith
    calc ∑ i ∈ Dᶜ, min (p i) (q i) ≤ ∑ i ∈ Dᶜ, q i := Finset.sum_le_sum fun _ _ => min_le_right _ _
      _ = 1 - activeMass q D := hcomp
  rw [abs_le]; constructor <;> linarith

/-- Exact nucleus-denominator crossing criterion: shrinking survivor mass from `Z` to `Y ≤ Z` preserves
the exact crossing index `b = a` iff `ρ * (Z - Y) < ρ * Z - F a`. -/
theorem matchedWindow {ρ Z Y : ℝ} {a b : ℕ} (F G : ℕ → ℝ) (m : Monotone G)
    (hY : Y ≤ Z) (hp : 0 < ρ) (same : ∀ j ≤ a + 1, F j = G j)
    (hA : F a < ρ * Z ∧ ρ * Z ≤ F (a + 1))
    (hB : G b < ρ * Y ∧ ρ * Y ≤ G (b + 1)) :
    b ≤ a ∧ (b = a ↔ ρ * (Z - Y) < ρ * Z - F a) := by
  have hle : b ≤ a := by
    by_contra hgt; push Not at hgt
    have h1 : G (a + 1) ≤ G b := m hgt
    have h2 : F (a + 1) = G (a + 1) := same (a + 1) le_rfl
    have h3 : ρ * Y ≤ ρ * Z := mul_le_mul_of_nonneg_left hY hp.le
    linarith
  refine ⟨hle, ⟨fun hba => ?_, fun hlt => ?_⟩⟩
  · rw [same a (by omega), ← hba]; linarith
  · by_contra hne
    have hba1 : b + 1 ≤ a := by omega
    have h1 : G (b + 1) ≤ G a := m hba1
    have h2 : F a = G a := same a (by omega)
    linarith

/-- Concavity of acceptance overlap in proposal `q`: any mixture `(1 - λ) q₁ + λ q₂` achieves at least the
convex combination of acceptance rates. -/
theorem overlapConcave (p q1 q2 : RVec v) {lam : ℝ} (h0 : 0 ≤ lam) (h1 : lam ≤ 1) :
    (1 - lam) * overlap p q1 + lam * overlap p q2 ≤
      overlap p (fun i => (1 - lam) * q1 i + lam * q2 i) := by
  unfold overlap
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have h1m : 0 ≤ 1 - lam := by linarith
  apply le_min
  · calc (1 - lam) * min (p i) (q1 i) + lam * min (p i) (q2 i)
        ≤ (1 - lam) * p i + lam * p i :=
          add_le_add (mul_le_mul_of_nonneg_left (min_le_left _ _) h1m) (mul_le_mul_of_nonneg_left (min_le_left _ _) h0)
      _ = p i := by ring
  · exact add_le_add (mul_le_mul_of_nonneg_left (min_le_right _ _) h1m) (mul_le_mul_of_nonneg_left (min_le_right _ _) h0)

/-- Concrete oracle counterexample: even with PERFECT target logits on slice `S = {0, 1}`, re-applying
`top_p = 3/4` on `S` shrinks survivor mass `10 → 9` and degrades acceptance from `1` to `7/9`. -/
theorem matchedTopPCounterexample :
    let p : RVec 3 := ![7 / 9, 2 / 9, 0]
    let qRaw : RVec 3 := ![7 / 9, 2 / 9, 0]
    let qFilt : RVec 3 := ![1, 0, 0]
    ProbVec 3 p ∧ ProbVec 3 qRaw ∧ ProbVec 3 qFilt ∧
    overlap p qRaw = 1 ∧ overlap p qFilt = 7 / 9 := by
  dsimp only
  refine ⟨⟨fun i => by fin_cases i <;> norm_num, by simp [Fin.sum_univ_three]; norm_num⟩,
    ⟨fun i => by fin_cases i <;> norm_num, by simp [Fin.sum_univ_three]; norm_num⟩,
    ⟨fun i => by fin_cases i <;> norm_num, by simp [Fin.sum_univ_three]⟩,
    by unfold overlap; simp [Fin.sum_univ_three]; norm_num,
    by unfold overlap; simp [Fin.sum_univ_three]; norm_num⟩

/-- Concrete misalignment counterexample: hard `top_1` draft filtering on a near-tie degrades acceptance from `49/100` to `0`. -/
theorem hardTop1Counterexample :
    let p : RVec 2 := ![1, 0]
    let qRaw : RVec 2 := ![49 / 100, 51 / 100]
    let qTop1 : RVec 2 := ![0, 1]
    ProbVec 2 p ∧ ProbVec 2 qRaw ∧ ProbVec 2 qTop1 ∧
    overlap p qRaw = 49 / 100 ∧ overlap p qTop1 = 0 := by
  dsimp only
  refine ⟨⟨fun i => by fin_cases i <;> norm_num, by simp [Fin.sum_univ_two]⟩,
    ⟨fun i => by fin_cases i <;> norm_num, by simp [Fin.sum_univ_two]; norm_num⟩,
    ⟨fun i => by fin_cases i <;> norm_num, by simp [Fin.sum_univ_two]⟩,
    by unfold overlap; simp [Fin.sum_univ_two]; norm_num,
    by unfold overlap; simp [Fin.sum_univ_two]⟩

/-! ## Section 6 — Horizon-Indexed Adaptive Refresh, Frozen Verifier & 7-Architecture `sevenNative` -/

/-- Live adaptive drafter state pairing a capacity-certified nonempty support `S` with the active draft horizon index. -/
abbrev Live (v cap : ℕ) := {S : Finset (Fin v) // S.Nonempty ∧ S.card ≤ cap} × ℕ

section Refresh

variable {cap : ℕ}

/-- Advance draft horizon index on acceptance while keeping active vocabulary support frozen. -/
def acceptS (s : Live v cap) (_ : Fin v) : Live v cap := (s.1, s.2 + 1)

/-- Reset draft horizon index to `0` on bonus emission while keeping active vocabulary support unchanged. -/
def resetS (s : Live v cap) (_ : Fin v) : Live v cap := (s.1, 0)

/-- On rejection with emitted correction `i`, apply `boundedRefresh cap` and reset draft horizon index to `0`. -/
def rejectS (s : Live v cap) (_ i : Fin v) : Live v cap :=
  (⟨boundedRefresh cap s.1.val {i} true,
    s.1.property.1.mono (boundedRefreshMono _ _ _ _),
    boundedRefreshCard _ _ _ _ s.1.property.2⟩, 0)

/-- Horizon-indexed filtered proposal kernel over live support `s.1` using horizon logits `D[s.2]`. -/
def draft (c : Rule) (D : Fin K → PrefixKernel v) (s : Live v cap) : PrefixKernel v :=
  fun k u => filteredDist c s.1.val (if h : s.2 < K then D ⟨s.2, h⟩ k u else 0)

/-- Exact `Live` state trajectory under `(acceptS, resetS, rejectS)` matching `stateTail`'s remaining-budget counter. -/
def liveExec (K : ℕ) (s0 : Live v cap) (bad emit : ℕ → Fin v) (rej : ℕ → Bool) : ℕ → Live v cap
  | 0 => s0
  | t + 1 =>
    let st := liveExec K s0 bad emit rej t
    match execRem K (K - s0.2) rej t with
    | 0 => resetS st (emit t)
    | _ + 1 => if rej t then rejectS st (bad t) (emit t) else acceptS st (emit t)

/-- Time-indexed horizon proposal matching `execRem K r0` for mid-cycle-consistent realizable verification. -/
def slotQ (K r0 : ℕ) (cq : Rule) (D : Fin K → PrefixKernel v) (rej : ℕ → Bool) (t : ℕ)
    (A : Finset (Fin v)) : PrefixKernel v :=
  fun k u => filteredDist cq A (if h : K - execRem K r0 rej t < K then D ⟨_, h⟩ k u else 0)

/-- Monotonicity of the actual `liveExec` support trajectory holds unconditionally at every step. -/
private theorem liveExecMono (K : ℕ) (s0 : Live v cap) (bad emit : ℕ → Fin v) (rej : ℕ → Bool) :
    Monotone (fun t => (liveExec K s0 bad emit rej t).1.val) :=
  monotone_nat_of_le_succ fun t => by
    dsimp only [liveExec]
    cases hrem : execRem K (K - s0.2) rej t with
    | zero => exact Subset.rfl
    | succ r' =>
      cases hr : rej t with
      | false => exact Subset.rfl
      | true => exact boundedRefreshMono cap _ _ true

/-- Exact shared execution invariant coupling `liveExec` (`Live` support + horizon index + `draft` kernel) with
`refreshTraj` and `execRem K (K - s0.2)` whenever `s0.2 ≤ K` and bonus steps (`execRem = 0`) never reject. -/
theorem liveExecInvariant (K : ℕ) (cq : Rule) (D : Fin K → PrefixKernel v)
    (s0 : Live v cap) (hs : s0.2 ≤ K) (bad emit : ℕ → Fin v) (rej : ℕ → Bool)
    (t : ℕ) (hrem0 : ∀ j < t, execRem K (K - s0.2) rej j = 0 → rej j = false) :
    execRem K (K - s0.2) rej t ≤ K ∧
    (liveExec K s0 bad emit rej t).1.val = refreshTraj cap s0.1.val (fun j => {emit j}) rej t ∧
    (liveExec K s0 bad emit rej t).2 = K - execRem K (K - s0.2) rej t ∧
    draft (cap := cap) cq D (liveExec K s0 bad emit rej t) =
      slotQ K (K - s0.2) cq D rej t (liveExec K s0 bad emit rej t).1.val := by
  have hcore :
      execRem K (K - s0.2) rej t ≤ K ∧
      (liveExec K s0 bad emit rej t).1.val = refreshTraj cap s0.1.val (fun j => {emit j}) rej t ∧
      (liveExec K s0 bad emit rej t).2 = K - execRem K (K - s0.2) rej t := by
    induction t with
    | zero =>
      refine ⟨Nat.sub_le K s0.2, rfl, ?_⟩
      change s0.2 = K - (K - s0.2); omega
    | succ t ih =>
      obtain ⟨hle, hsupp, hhor⟩ := ih (fun j hj => hrem0 j (Nat.lt_succ_of_lt hj))
      cases hrem : execRem K (K - s0.2) rej t with
      | zero =>
        have hrej : rej t = false := hrem0 t (Nat.lt_succ_self t) hrem
        refine ⟨?_, ?_, ?_⟩
        · simp [execRem, hrem]
        · simp only [liveExec, hrem, resetS, refreshTraj, boundedRefresh, hrej, hsupp]; rfl
        · simp [liveExec, hrem, resetS, execRem]
      | succ r' =>
        have hrle : r' + 1 ≤ K := hrem ▸ hle
        cases hr : rej t with
        | true =>
          refine ⟨?_, ?_, ?_⟩
          · simp [execRem, hrem, hr]
          · simp only [liveExec, hrem, hr, rejectS, refreshTraj, hsupp]; rfl
          · simp [liveExec, hrem, hr, rejectS, execRem]
        | false =>
          refine ⟨?_, ?_, ?_⟩
          · simp [execRem, hrem, hr]; omega
          · simp [liveExec, hrem, hr, acceptS, refreshTraj, boundedRefresh, hsupp]
          · simp only [liveExec, hrem, hr, acceptS, execRem]
            change (liveExec K s0 bad emit rej t).2 + 1 = K - r'
            rw [hhor, hrem]; omega
  refine ⟨hcore.1, hcore.2.1, hcore.2.2, ?_⟩
  funext k' u'
  unfold draft slotQ
  rw [hcore.2.2]

/-- Coupled realizable filtered-target refresh execution law: given mid-cycle horizon bound `s.2 ≤ K` and
`#51.execStepValid` realizability on `[0, T)`, ONE shared `liveExec` trajectory simultaneously satisfies:
1. Exact `TV = 0` (`stateTail = targetTail`) for `(filtered ct E Z, draft cq D, acceptS, resetS, rejectS)`;
2. Exact step-by-step coupling `(L t).1.val = refreshTraj`, `(L t).2 = K - execRem`, and `Q (L t) = slotQ`;
3. Every step `j < T` realizes a strictly positive-mass `stateTail` branch under `(P, Q (L j), execPrefix u emit j)`;
4. Every actual support-expanding step `(L j).1.val ≠ (L (j+1)).1.val` (`j < T`) occurs at `0 < execRem` with `rej j = true`,
   strictly positive rejection probability, and strictly positive residual mass on `emit j`;
5. Unconditional monotonicity, capacity invariance `≤ cap`, and sharp support-growth cap `≤ min cap v - |s.1|`
   (when instantiating `D` with `mtpZ`, caller ensures `s.2 ≤ k` so `k - s.2` reaches the cycle anchor). -/
theorem filtered_refreshExecutionLaw
    (ct cq : Rule) (E : Domain v) (Z : PrefixKernel v)
    (he : ∀ k u, (E k u).Nonempty)
    (D : Fin K → PrefixKernel v) (s : Live v cap) (hs : s.2 ≤ K)
    (k : ℕ) (u : Fin k → Fin v) (T : ℕ)
    (bad emit : ℕ → Fin v) (rej : ℕ → Bool)
    (hvalid : ∀ j < T, execStepValid (filtered ct E Z) (slotQ K (K - s.2) cq D rej j)
      (refreshTraj cap s.1.val (fun t => {emit t}) rej) K (K - s.2) k u bad emit rej j) :
    let L := liveExec K s bad emit rej
    let X := refreshTraj cap s.1.val (fun t => {emit t}) rej
    let P := filtered ct E Z
    let Q := draft (cap := cap) cq D
    (∀ w, stateTail P Q acceptS resetS rejectS K (K - s.2) s k u w = targetTail P k u w) ∧
    (∑ w : Fin T → Fin v,
      |stateTail P Q acceptS resetS rejectS K (K - s.2) s k u (List.ofFn w) -
        targetTail P k u (List.ofFn w)|) / 2 = 0 ∧
    (∀ t ≤ T, (L t).1.val = X t ∧ (L t).2 = K - execRem K (K - s.2) rej t ∧
      Q (L t) = slotQ K (K - s.2) cq D rej t (L t).1.val) ∧
    (∀ j < T, execStepValid P (fun _ => Q (L j)) (fun t => (L t).1.val) K (K - s.2) k u bad emit rej j) ∧
    (∀ j < T, (L j).1.val ≠ (L (j + 1)).1.val →
      let p := P (k + j) (execPrefix u emit j)
      let q := Q (L j) (k + j) (execPrefix u emit j)
      0 < execRem K (K - s.2) rej j ∧ rej j = true ∧
      q (bad j) * acceptProb p q (bad j) < q (bad j) ∧ 0 < residDist p q (emit j)) ∧
    Monotone (fun t => (L t).1.val) ∧
    (∀ t, (L t).1.val.Nonempty ∧ (L t).1.val.card ≤ cap) ∧
    ((range T).filter fun j => (L j).1.val ≠ (L (j + 1)).1.val).card ≤ min cap v - s.1.val.card := by
  dsimp only
  have hst : ∀ w, stateTail (filtered ct E Z) (draft (cap := cap) cq D) acceptS resetS rejectS K (K - s.2) s k u w =
      targetTail (filtered ct E Z) k u w := fun w =>
    filtered_stateExact ct E Z (draft (cap := cap) cq D) acceptS resetS rejectS he
      (fun s' _ _ => filteredProb cq _ s'.1.property.1 _) K (K - s.2) s k u w
  have hrem0 : ∀ t ≤ T, ∀ j < t, execRem K (K - s.2) rej j = 0 → rej j = false := fun t ht j hj h0 => by
    have hvj := hvalid j (lt_of_lt_of_le hj ht)
    simp [execStepValid, h0] at hvj
    exact hvj.1
  have hinv : ∀ t ≤ T,
      (liveExec K s bad emit rej t).1.val = refreshTraj cap s.1.val (fun j => {emit j}) rej t ∧
      (liveExec K s bad emit rej t).2 = K - execRem K (K - s.2) rej t ∧
      draft (cap := cap) cq D (liveExec K s bad emit rej t) =
        slotQ K (K - s.2) cq D rej t (liveExec K s bad emit rej t).1.val := fun t ht =>
    (liveExecInvariant K cq D s hs bad emit rej t (hrem0 t ht)).2
  have hstepReal : ∀ j < T, execStepValid (filtered ct E Z)
      (fun _ => draft (cap := cap) cq D (liveExec K s bad emit rej j))
      (fun t => (liveExec K s bad emit rej t).1.val) K (K - s.2) k u bad emit rej j := fun j hj => by
    have hvj := hvalid j hj
    have hjinv := hinv j (Nat.le_of_lt hj)
    unfold execStepValid at hvj ⊢
    rw [hjinv.2.2, hjinv.1]
    exact hvj
  have hmono : Monotone (fun t => (liveExec K s bad emit rej t).1.val) := liveExecMono K s bad emit rej
  refine ⟨hst, ?_, hinv, hstepReal, ?_, hmono, fun t => (liveExec K s bad emit rej t).1.property, ?_⟩
  · have hz : ∑ w : Fin T → Fin v,
        |stateTail (filtered ct E Z) (draft (cap := cap) cq D) acceptS resetS rejectS K (K - s.2) s k u (List.ofFn w) -
          targetTail (filtered ct E Z) k u (List.ofFn w)| = 0 :=
      Finset.sum_eq_zero fun w _ => by rw [hst (List.ofFn w), sub_self, abs_zero]
    rw [hz, zero_div]
  · intro j hj hne
    have hvj := hstepReal j hj
    have hjinv := hinv j (Nat.le_of_lt hj)
    have hj1inv := hinv (j + 1) hj
    have hrej : rej j = true := by
      cases hr : rej j with
      | true => rfl
      | false =>
        exfalso; apply hne
        rw [hjinv.1, hj1inv.1]
        simp [refreshTraj, boundedRefresh, hr]
    cases hrem : execRem K (K - s.2) rej j with
    | zero => simp [execStepValid, hrem, hrej] at hvj
    | succ r' =>
      simp [execStepValid, hrem, hrej] at hvj
      exact ⟨Nat.succ_pos r', hrej, hvj.1, hvj.2⟩
  · classical
    set Y : ℕ → Finset (Fin v) := fun t => (liveExec K s bad emit rej t).1.val
    have hgrow : ∀ j < T, Y j ≠ Y (j + 1) → 1 ≤ (Y (j + 1) \ Y j).card := fun j _ hne' => by
      have hsub := hmono (Nat.le_succ j)
      have hne_emp : (Y (j + 1) \ Y j).Nonempty := by
        by_contra hemp; rw [Finset.not_nonempty_iff_eq_empty, Finset.sdiff_eq_empty_iff_subset] at hemp
        exact hne' (Finset.Subset.antisymm hsub hemp)
      exact Finset.card_pos.mpr hne_emp
    obtain ⟨h1, h2, _⟩ := mistakes Y hmono Nat.zero_lt_one (fun j => Y j ≠ Y (j + 1)) T hgrow
    have h3 : (Y T).card ≤ cap := (liveExec K s bad emit rej T).1.property.2
    have hmin : (Y T).card ≤ min cap v := le_min h3 h2
    have hY0 : (Y 0).card = s.1.val.card := rfl
    change ((range T).filter fun j => Y j ≠ Y (j + 1)).card ≤ min cap v - s.1.val.card
    omega

/-- Realizable support growth: under `#51.execStepValid` at arbitrary mid-cycle budget `r0`, every actual
support-expanding step `X j ≠ X (j+1)` occurs at a positive remaining draft slot with strictly positive
rejection probability and residual mass. -/
theorem realGrowth (ct cq : Rule) (E : Domain v) (Z : PrefixKernel v)
    (D : Fin K → PrefixKernel v)
    (s0 : {A : Finset (Fin v) // A.Nonempty ∧ A.card ≤ cap})
    (r0 k : ℕ) (u : Fin k → Fin v) (emit bad : ℕ → Fin v) (rej : ℕ → Bool) (T : ℕ)
    (hv : ∀ j < T, execStepValid (filtered ct E Z) (slotQ K r0 cq D rej j)
      (refreshTraj cap s0.val (fun t => {emit t}) rej) K r0 k u bad emit rej j) :
    let X := refreshTraj cap s0.val (fun t => {emit t}) rej
    ∀ j < T, X j ≠ X (j + 1) →
      let p := filtered ct E Z (k + j) (execPrefix u emit j)
      let q := slotQ K r0 cq D rej j (X j) (k + j) (execPrefix u emit j)
      0 < execRem K r0 rej j ∧ rej j = true ∧
      q (bad j) * acceptProb p q (bad j) < q (bad j) ∧ 0 < residDist p q (emit j) := by
  intro X j hj hne
  have hrej : rej j = true := by
    cases hr : rej j with
    | true => rfl
    | false =>
      exfalso; apply hne
      simp [X, refreshTraj, boundedRefresh, hr]
  have hvj := hv j hj
  cases hrem : execRem K r0 rej j with
  | zero => simp [execStepValid, hrem, hrej] at hvj
  | succ r' =>
    simp [execStepValid, hrem, hrej] at hvj
    exact ⟨Nat.succ_pos r', hrej, hvj.1, hvj.2⟩

end Refresh

/-- Pre-softmax logits of Module `#50` `frozenVerifierOf` for an `OptimizedPlan H`. -/
def frozenZ {H : HubSpec} (R : OptimizedPlan H) (c : Context H.vocab) (t : ℕ) : PrefixKernel H.vocab :=
  let M := R.model.net
  fun k u => lin M.head (frozenRails M R.encoder c (extendCtx c t k u) t H.ops.length (t + k) M.primary) + M.bias

/-- Exact softmax correspondence between `frozenZ` and Module `#50` `frozenVerifierOf`. -/
theorem frozenLink {H : HubSpec} (R : OptimizedPlan H) (c : Context H.vocab) (t k : ℕ)
    (u : Fin k → Fin H.vocab) :
    softmaxVec (frozenZ R c t k u) = frozenVerifierOf R.model.net R.encoder c t k u := rfl

/-- Prefix-indexed anchor hidden-state oracle `h_{base}` for shared-anchor MTP drafting. -/
abbrev Anchors (d v : ℕ) := (k : ℕ) → (Fin k → Fin v) → RVec d

/-- Shared-anchor `K`-horizon MTP logit family evaluating `predictLogits` from cycle-start anchor `a (k - j)`. -/
def mtpZ (W : Rect v d) (b : RVec v) (U : Rect d r) (B : Fin K → Rect r n)
    (hn : n ≤ d) (a : Anchors d v) : Fin K → PrefixKernel v :=
  fun j k u =>
    let h := a (k - j.val) (fun i => u (Fin.castLE (Nat.sub_le k j.val) i))
    predictLogits W b U (B j) (fun i => h (Fin.castLE hn i)) h

/-- Positive-temperature logit scaling `z / τ`. -/
def scaled (τ : {t : ℝ // 0 < t}) (Z : PrefixKernel v) : PrefixKernel v :=
  fun k u i => Z k u i / τ.val

/-- Native filtered-target + horizon-indexed MTP losslessness law for a certified `OptimizedPlan H`. -/
def planLaw (H : HubSpec) (R : OptimizedPlan H) : Prop :=
  ∀ (c : Context H.vocab) (t : ℕ) (ct cq : Rule)
    (τp τq : {t : ℝ // 0 < t})
    (U : Rect H.d H.d) (B : Fin 4 → Rect H.d (H.d / 2))
    (a : Anchors H.d H.vocab) (s : Live H.vocab 4096)
    (k : ℕ) (u : Fin k → Fin H.vocab) (w : List (Fin H.vocab)),
    let P := filtered ct (fun _ _ => univ) (scaled τp (frozenZ R c t))
    let M := R.model.net
    let D := mtpZ M.head M.bias U B (Nat.div_le_self _ _) a
    stateTail P (draft cq (fun j => scaled τq (D j))) acceptS resetS rejectS 4 (4 - s.2) s k u w =
      targetTail P k u w

/-- Master 7-Architecture Transitive Inheritance Theorem (Modules `#47`–`#52`): every real Hub architecture in
`family` satisfies `ready`, `ExecutableCertificate`, `TailTightened`, `DecodeRegimeOptimized`, `promptLaw`,
`4096 ≤ H.vocab`, and supports a certified `OptimizedPlan H` obeying `planLaw H R`. -/
theorem sevenNative :
    ∀ H ∈ family,
      ready H = true ∧
      ExecutableCertificate H ∧
      BridgeTailTightening.TailTightened H ∧
      DecodeRegimeOptimized H ∧
      promptLaw H ∧
      4096 ≤ H.vocab ∧
      ∃ R : OptimizedPlan H, PlanCertified H R ∧ planLaw H R := by
  intro H hh
  obtain ⟨ex, dec, pr⟩ := sevenPromptSubcircuitBridge H hh
  refine ⟨List.all_eq_true.mp readyLedger H hh, ex, (sevenDecodeBridge H hh).2.2.1, dec, pr, ?_, ?_⟩
  · simp only [family, List.mem_cons, List.not_mem_nil, or_false] at hh
    rcases hh with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
  · obtain ⟨⟨R, hR⟩⟩ := pr.2
    refine ⟨R, hR.1, ?_⟩
    intro c t ct cq τp τq U B a s k u w
    have hv := (dimensions R.model.ok).2.2.1
    have hu : (univ : Finset (Fin H.vocab)).Nonempty := ⟨⟨0, by omega⟩, mem_univ _⟩
    exact filtered_stateExact ct _ _ _ _ _ _ (fun _ _ => hu)
      (fun s' _ _ => filteredProb cq _ s'.1.property.1 _) _ _ s k u w

/-! ## Section 7 — Indirect-Gather Compulsory-Read Lower Bound & Native Physical MTP Tariffs -/

/-- Exact coordinate-level indirect-gather factorization on any unique in-range support embedding `e : Fin C ↪ Fin v`. -/
theorem gathered (W : Rect v d) (b : RVec v) (U : Rect d r) (B : Fin K → Rect r n)
    (x : RVec n) (h : RVec d) (e : Fin C ↪ Fin v) (k : Fin K) (i : Fin C) :
    predictLogits W b U (B k) x h (e i) =
      (lin W h + b) (e i) + lin (W * U) (lin (B k) x) (e i) := by
  rw [predictFactor]
  rfl

/-- Exact multiply-accumulate crossover between on-the-fly `(W_S U)` factorization and hidden-first `H_k W_S^T`:
factoring is strictly cheaper iff `C * d * (r + 1) < g * (d * r + C * d - C * r)`. -/
theorem factorMac (d r n C g : ℕ) :
    g * r * n + C * d + C * d * r + g * C * r < g * r * n + g * d * r + g * C * d ↔
      C * d * (r + 1) < g * (d * r + C * d - C * r) := by
  rw [Nat.mul_sub, Nat.mul_add, Nat.mul_add, Nat.mul_one]
  simp only [← Nat.mul_assoc]
  omega

/-- Information-theoretic compulsory-read lower bound: any local execution reading address trace `reads`
for a computation sensitive to every address in `I` must read all of `I`, incurring `≥ readBytes price univ`. -/
theorem compulsory {I Y : Type} [Fintype I] [DecidableEq I]
    (price : I → ℕ) (out : (I → ℝ) → Y) (x : I → ℝ) (reads : List I)
    (locality : ∀ y, (∀ i ∈ reads, x i = y i) → out x = out y)
    (sensitive : ∀ i, ∃ y, (∀ j, j ≠ i → x j = y j) ∧ out x ≠ out y) :
    readBytes price univ = readBytes price reads.toFinset ∧
    readBytes price univ ≤ (reads.map price).sum := by
  have hall : reads.toFinset = univ := by
    ext i; simp only [List.mem_toFinset, mem_univ, iff_true]
    by_contra hnot
    obtain ⟨y, hy, hne⟩ := sensitive i
    exact hne (locality y fun j hj => hy j fun heq => hnot (heq ▸ hj))
  refine ⟨by rw [hall], ?_⟩
  rw [← hall]; unfold readBytes
  clear locality hall
  induction reads with
  | nil => simp
  | cons a xs ih =>
    simp only [List.toFinset_cons, List.map_cons, List.sum_cons]
    by_cases ha : a ∈ xs.toFinset
    · rw [Finset.insert_eq_of_mem ha]; exact ih.trans (Nat.le_add_left _ _)
    · rw [Finset.sum_insert ha]; exact Nat.add_le_add_left ih _

/-- Disjoint physical parameter address space for native shared-basis MTP (`U` & `B_0..B_{K-1}`, `W_lm|_S`, `b_lm|_S`). -/
abbrev Addr (d r n K C : ℕ) := Fin (d * r + K * r * n) ⊕ Fin (C * d) ⊕ Fin C

/-- Exact compulsory-read byte cost `(d*r + K*r*n)*em + C*d*ew + C*eb` touching each active parameter once. -/
def cost (d r n K C em ew eb : ℕ) : ℕ :=
  (d * r + K * r * n) * em + C * d * ew + C * eb

/-- Exact tightness of `cost` on `Addr d r n K C`: `readBytes p univ = cost` and there exists a single-pass
enumeration trace attaining equality. -/
theorem tight (d r n K C em ew eb : ℕ) :
    let p : Addr d r n K C → ℕ := Sum.elim (fun _ => em) (Sum.elim (fun _ => ew) (fun _ => eb))
    readBytes p univ = cost d r n K C em ew eb ∧
    ∃ tr : List (Addr d r n K C), tr.toFinset = univ ∧ (tr.map p).sum = cost d r n K C em ew eb := by
  intro p
  have hrb : readBytes p univ = cost d r n K C em ew eb := by
    unfold readBytes cost p
    rw [Fintype.sum_sum_type, Fintype.sum_sum_type]
    simp only [Sum.elim_inl, Sum.elim_inr, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
    ring
  refine ⟨hrb, Finset.univ.toList, by simp, ?_⟩
  have hsum : ((Finset.univ : Finset (Addr d r n K C)).toList.map p).sum = ∑ a : Addr d r n K C, p a := by
    simp
  exact hsum.trans hrb

private theorem finPairLt {a b A B : ℕ} (ha : a < A) (hb : b < B) : a * B + b < A * B := by
  have h1 : a + 1 ≤ A := ha
  have h2 : (a + 1) * B ≤ A * B := Nat.mul_le_mul_right B h1
  have h3 : (a + 1) * B = a * B + B := by ring
  omega

private theorem predictLogitsOnes (Ws : Rect C d) (bs : RVec C) (U : Rect d r) (Bk : Rect r n) (c : Fin C) :
    predictLogits Ws bs U Bk (fun _ => 1) (fun _ => 1) c =
      (∑ a : Fin d, Ws c a * (1 + ∑ b : Fin r, U a b * ∑ j : Fin n, Bk b j)) + bs c := by
  unfold predictLogits predictHidden lin
  change (∑ a : Fin d, Ws c a * (1 + ∑ b : Fin r, U a b * ∑ j : Fin n, Bk b j * 1)) + bs c = _
  simp only [mul_one]

/-- Concrete non-vacuous sensitivity witness for `compulsory` on `Addr d r n K C`: for any `d, r, n, K, C > 0`,
all-ones MTP weights `(U, B, W_S, b_S)` and all-ones hidden/feature inputs are strictly sensitive to EVERY single
address in `Addr d r n K C`, so every correct local execution incurs `≥ cost d r n K C em ew eb` read bytes. -/
theorem mtpSensitiveWitness (hd : 0 < d) (hr : 0 < r) (hn : 0 < n) (hK : 0 < K) (hC : 0 < C)
    (em ew eb : ℕ) :
    let p : Addr d r n K C → ℕ := Sum.elim (fun _ => em) (Sum.elim (fun _ => ew) (fun _ => eb))
    let eval : (Addr d r n K C → ℝ) → (Fin K → Fin C → ℝ) := fun θ k c =>
      let U : Rect d r := Matrix.of fun a b => θ (Sum.inl ⟨a.val * r + b.val,
        Nat.lt_of_lt_of_le (finPairLt a.isLt b.isLt) (Nat.le_add_right _ _)⟩)
      let Bk : Rect r n := Matrix.of fun b j => θ (Sum.inl ⟨d * r + (k.val * r + b.val) * n + j.val, by
        have h1 := finPairLt (finPairLt k.isLt b.isLt) j.isLt; omega⟩)
      let Ws : Rect C d := Matrix.of fun row col => θ (Sum.inr (Sum.inl ⟨row.val * d + col.val,
        finPairLt row.isLt col.isLt⟩))
      let bs : RVec C := fun row => θ (Sum.inr (Sum.inr row))
      predictLogits Ws bs U Bk (fun _ => (1 : ℝ)) (fun _ => (1 : ℝ)) c
    ∀ reads : List (Addr d r n K C),
      (∀ y, (∀ a ∈ reads, (1 : ℝ) = y a) → eval (fun _ => 1) = eval y) →
      cost d r n K C em ew eb ≤ (reads.map p).sum := by
  intro p eval reads hloc
  have hsens : ∀ a : Addr d r n K C, ∃ y : Addr d r n K C → ℝ,
      (∀ b, b ≠ a → (1 : ℝ) = y b) ∧ eval (fun _ => 1) ≠ eval y := by
    intro a
    refine ⟨fun b => if b = a then 2 else 1, fun b hb => by simp [hb], ?_⟩
    rcases a with idx | (idx | row)
    · by_cases hU : idx.val < d * r
      · intro heq
        have hval := congrFun (congrFun heq ⟨0, hK⟩) ⟨0, hC⟩
        dsimp only [eval] at hval
        rw [predictLogitsOnes, predictLogitsOnes] at hval
        simp only [Matrix.of_apply] at hval
        have hws : ∀ a : Fin d, (if (Sum.inr (Sum.inl ⟨0 * d + a.val, finPairLt hC a.isLt⟩) : Addr d r n K C) =
            Sum.inl idx then (2 : ℝ) else 1) = 1 := fun _ => ite_eq_right (by simp)
        have hbs : (if (Sum.inr (Sum.inr ⟨0, hC⟩) : Addr d r n K C) = Sum.inl idx then (2 : ℝ) else 1) = 1 :=
          ite_eq_right (by simp)
        simp only [hws, hbs] at hval
        let a0 : Fin d := ⟨idx.val / r, (Nat.div_lt_iff_lt_mul hr).mpr hU⟩
        let b0 : Fin r := ⟨idx.val % r, Nat.mod_lt idx.val hr⟩
        have hdiv : a0.val * r + b0.val = idx.val := by
          dsimp only [a0, b0]; rw [Nat.mul_comm, Nat.div_add_mod]
        have hgeJ : ∀ (x : Fin r), (∑ _j : Fin n, (1 : ℝ)) ≤ ∑ j : Fin n,
            (if (Sum.inl ⟨d * r + (0 * r + x.val) * n + j.val, by
              have h1 := finPairLt (finPairLt hK x.isLt) j.isLt; omega⟩ : Addr d r n K C) =
              Sum.inl idx then (2 : ℝ) else 1) :=
          fun _ => Finset.sum_le_sum fun _ _ => by split_ifs <;> norm_num
        have hnnJ : (0 : ℝ) ≤ ∑ _j : Fin n, (1 : ℝ) := Finset.sum_nonneg fun _ _ => zero_le_one
        have hgeA : ∀ a : Fin d, (∑ _x : Fin r, (1 : ℝ) * ∑ _j : Fin n, (1 : ℝ)) ≤
            ∑ x : Fin r, (if (Sum.inl ⟨a.val * r + x.val,
              Nat.lt_of_lt_of_le (finPairLt a.isLt x.isLt) (Nat.le_add_right _ _)⟩ : Addr d r n K C) =
              Sum.inl idx then (2 : ℝ) else 1) *
              ∑ j : Fin n, (if (Sum.inl ⟨d * r + (0 * r + x.val) * n + j.val, by
                have h1 := finPairLt (finPairLt hK x.isLt) j.isLt; omega⟩ : Addr d r n K C) =
                Sum.inl idx then (2 : ℝ) else 1) :=
          fun _ => Finset.sum_le_sum fun x _ => mul_le_mul (by split_ifs <;> norm_num) (hgeJ x) hnnJ (by split_ifs <;> norm_num)
        have hlt0 : (∑ _x : Fin r, (1 : ℝ) * ∑ _j : Fin n, (1 : ℝ)) <
            ∑ x : Fin r, (if (Sum.inl ⟨a0.val * r + x.val,
              Nat.lt_of_lt_of_le (finPairLt a0.isLt x.isLt) (Nat.le_add_right _ _)⟩ : Addr d r n K C) =
              Sum.inl idx then (2 : ℝ) else 1) *
              ∑ j : Fin n, (if (Sum.inl ⟨d * r + (0 * r + x.val) * n + j.val, by
                have h1 := finPairLt (finPairLt hK x.isLt) j.isLt; omega⟩ : Addr d r n K C) =
                Sum.inl idx then (2 : ℝ) else 1) := by
          refine Finset.sum_lt_sum (fun x _ => mul_le_mul (by split_ifs <;> norm_num) (hgeJ x) hnnJ (by split_ifs <;> norm_num))
            ⟨b0, mem_univ b0, ?_⟩
          have heqIdx : (Sum.inl ⟨a0.val * r + b0.val,
              Nat.lt_of_lt_of_le (finPairLt a0.isLt b0.isLt) (Nat.le_add_right _ _)⟩ : Addr d r n K C) =
              Sum.inl idx := congrArg Sum.inl (Fin.ext hdiv)
          rw [ite_eq_left heqIdx]
          have hposN : (0 : ℝ) < ∑ _j : Fin n, (1 : ℝ) := by simp [hn]
          have := hgeJ b0; linarith
        have hsumlt : (∑ _a : Fin d, (1 : ℝ) * (1 + ∑ _x : Fin r, (1 : ℝ) * ∑ _j : Fin n, (1 : ℝ))) <
            ∑ a : Fin d, (1 : ℝ) * (1 + ∑ x : Fin r, (if (Sum.inl ⟨a.val * r + x.val,
              Nat.lt_of_lt_of_le (finPairLt a.isLt x.isLt) (Nat.le_add_right _ _)⟩ : Addr d r n K C) =
              Sum.inl idx then (2 : ℝ) else 1) *
              ∑ j : Fin n, (if (Sum.inl ⟨d * r + (0 * r + x.val) * n + j.val, by
                have h1 := finPairLt (finPairLt hK x.isLt) j.isLt; omega⟩ : Addr d r n K C) =
                Sum.inl idx then (2 : ℝ) else 1)) :=
          Finset.sum_lt_sum (fun a _ => by linarith [hgeA a]) ⟨a0, mem_univ a0, by linarith⟩
        linarith
      · intro heq
        let rem := idx.val - d * r
        have hrem : rem < K * r * n := by have := idx.isLt; omega
        let kb := rem / n
        let j0 : Fin n := ⟨rem % n, Nat.mod_lt rem hn⟩
        have hkb : kb < K * r := (Nat.div_lt_iff_lt_mul hn).mpr hrem
        let k0 : Fin K := ⟨kb / r, (Nat.div_lt_iff_lt_mul hr).mpr hkb⟩
        let b0 : Fin r := ⟨kb % r, Nat.mod_lt kb hr⟩
        have hdecomp : d * r + (k0.val * r + b0.val) * n + j0.val = idx.val := by
          have h1 : k0.val * r + b0.val = kb := by dsimp only [k0, b0]; rw [Nat.mul_comm, Nat.div_add_mod]
          have h2 : kb * n + j0.val = rem := by dsimp only [j0]; rw [Nat.mul_comm, Nat.div_add_mod]
          rw [h1]; omega
        have hval := congrFun (congrFun heq k0) ⟨0, hC⟩
        dsimp only [eval] at hval
        rw [predictLogitsOnes, predictLogitsOnes] at hval
        simp only [Matrix.of_apply] at hval
        have hws : ∀ a : Fin d, (if (Sum.inr (Sum.inl ⟨0 * d + a.val, finPairLt hC a.isLt⟩) : Addr d r n K C) =
            Sum.inl idx then (2 : ℝ) else 1) = 1 := fun _ => ite_eq_right (by simp)
        have hbs : (if (Sum.inr (Sum.inr ⟨0, hC⟩) : Addr d r n K C) = Sum.inl idx then (2 : ℝ) else 1) = 1 :=
          ite_eq_right (by simp)
        have hu1 : ∀ (a : Fin d) (x : Fin r), (if (Sum.inl ⟨a.val * r + x.val,
            Nat.lt_of_lt_of_le (finPairLt a.isLt x.isLt) (Nat.le_add_right _ _)⟩ : Addr d r n K C) =
            Sum.inl idx then (2 : ℝ) else 1) = 1 := fun a x =>
          ite_eq_right (fun h => by
            have hv : a.val * r + x.val = idx.val := congrArg Fin.val (Sum.inl.inj h)
            have hlt := finPairLt a.isLt x.isLt; omega)
        simp only [hws, hbs, hu1] at hval
        have hjlt : (∑ _j : Fin n, (1 : ℝ)) < ∑ j : Fin n,
            (if (Sum.inl ⟨d * r + (k0.val * r + b0.val) * n + j.val, by
              have h1 := finPairLt (finPairLt k0.isLt b0.isLt) j.isLt; omega⟩ : Addr d r n K C) =
              Sum.inl idx then (2 : ℝ) else 1) := by
          refine Finset.sum_lt_sum (fun _ _ => by split_ifs <;> norm_num) ⟨j0, mem_univ j0, ?_⟩
          have heqIdx : (Sum.inl ⟨d * r + (k0.val * r + b0.val) * n + j0.val, by
            have h1 := finPairLt (finPairLt k0.isLt b0.isLt) j0.isLt; omega⟩ : Addr d r n K C) =
            Sum.inl idx := congrArg Sum.inl (Fin.ext hdecomp)
          rw [ite_eq_left heqIdx]; norm_num
        have hblt : (∑ _x : Fin r, (1 : ℝ) * ∑ _j : Fin n, (1 : ℝ)) <
            ∑ x : Fin r, (1 : ℝ) * ∑ j : Fin n,
              (if (Sum.inl ⟨d * r + (k0.val * r + x.val) * n + j.val, by
                have h1 := finPairLt (finPairLt k0.isLt x.isLt) j.isLt; omega⟩ : Addr d r n K C) =
                Sum.inl idx then (2 : ℝ) else 1) :=
          Finset.sum_lt_sum (fun _ _ => by simp only [one_mul]; exact Finset.sum_le_sum fun _ _ => by split_ifs <;> norm_num)
            ⟨b0, mem_univ b0, by simp only [one_mul]; exact hjlt⟩
        have hsumlt : (∑ _a : Fin d, (1 : ℝ) * (1 + ∑ _x : Fin r, (1 : ℝ) * ∑ _j : Fin n, (1 : ℝ))) <
            ∑ _a : Fin d, (1 : ℝ) * (1 + ∑ x : Fin r, (1 : ℝ) * ∑ j : Fin n,
              (if (Sum.inl ⟨d * r + (k0.val * r + x.val) * n + j.val, by
                have h1 := finPairLt (finPairLt k0.isLt x.isLt) j.isLt; omega⟩ : Addr d r n K C) =
                Sum.inl idx then (2 : ℝ) else 1)) :=
          Finset.sum_lt_sum (fun _ _ => by linarith) ⟨⟨0, hd⟩, mem_univ _, by linarith⟩
        linarith
    · intro heq
      let r0 : Fin C := ⟨idx.val / d, (Nat.div_lt_iff_lt_mul hd).mpr idx.isLt⟩
      let c0 : Fin d := ⟨idx.val % d, Nat.mod_lt idx.val hd⟩
      have hdiv : r0.val * d + c0.val = idx.val := by
        dsimp only [r0, c0]; rw [Nat.mul_comm, Nat.div_add_mod]
      have hval := congrFun (congrFun heq ⟨0, hK⟩) r0
      dsimp only [eval] at hval
      rw [predictLogitsOnes, predictLogitsOnes] at hval
      simp only [Matrix.of_apply] at hval
      have hnotL : ∀ x : Fin (d * r + K * r * n),
          (if (Sum.inl x : Addr d r n K C) = Sum.inr (Sum.inl idx) then (2 : ℝ) else 1) = 1 :=
        fun _ => ite_eq_right (by simp)
      have hbs : (if (Sum.inr (Sum.inr r0) : Addr d r n K C) = Sum.inr (Sum.inl idx) then (2 : ℝ) else 1) = 1 :=
        ite_eq_right (by simp)
      simp only [hnotL, hbs] at hval
      have hposH : (0 : ℝ) < 1 + ∑ _x : Fin r, (1 : ℝ) * ∑ _j : Fin n, (1 : ℝ) := by
        have : (0 : ℝ) ≤ ∑ _x : Fin r, (1 : ℝ) * ∑ _j : Fin n, (1 : ℝ) :=
          Finset.sum_nonneg fun _ _ => mul_nonneg zero_le_one (Finset.sum_nonneg fun _ _ => zero_le_one)
        linarith
      have hsumlt : (∑ _a : Fin d, (1 : ℝ) * (1 + ∑ _x : Fin r, (1 : ℝ) * ∑ _j : Fin n, (1 : ℝ))) <
          ∑ a : Fin d, (if (Sum.inr (Sum.inl ⟨r0.val * d + a.val, finPairLt r0.isLt a.isLt⟩) :
            Addr d r n K C) = Sum.inr (Sum.inl idx) then (2 : ℝ) else 1) *
            (1 + ∑ _x : Fin r, (1 : ℝ) * ∑ _j : Fin n, (1 : ℝ)) := by
        refine Finset.sum_lt_sum (fun _ _ => mul_le_mul_of_nonneg_right (by split_ifs <;> norm_num) hposH.le)
          ⟨c0, mem_univ c0, ?_⟩
        have heqIdx : (Sum.inr (Sum.inl ⟨r0.val * d + c0.val, finPairLt r0.isLt c0.isLt⟩) :
            Addr d r n K C) = Sum.inr (Sum.inl idx) := congrArg (fun z => Sum.inr (Sum.inl z)) (Fin.ext hdiv)
        rw [ite_eq_left heqIdx]; linarith
      linarith
    · intro heq
      have hval := congrFun (congrFun heq ⟨0, hK⟩) row
      dsimp only [eval] at hval
      rw [predictLogitsOnes, predictLogitsOnes] at hval
      simp only [Matrix.of_apply] at hval
      have hnotL : ∀ x : Fin (d * r + K * r * n),
          (if (Sum.inl x : Addr d r n K C) = Sum.inr (Sum.inr row) then (2 : ℝ) else 1) = 1 :=
        fun _ => ite_eq_right (by simp)
      have hnotW : ∀ x : Fin (C * d),
          (if (Sum.inr (Sum.inl x) : Addr d r n K C) = Sum.inr (Sum.inr row) then (2 : ℝ) else 1) = 1 :=
        fun _ => ite_eq_right (by simp)
      simp only [hnotL, hnotW, ite_true] at hval
      linarith
  have hcomp := compulsory p eval (fun _ => 1) reads hloc hsens
  have htight := (tight d r n K C em ew eb).1
  rw [← htight]; exact hcomp.2

/-- Exact triple `(naivePerHorizon, sharedPreGather, nativeIndirectGather)` logical BF16 parameter bytes for
`γ = 4, r = d, n = d / 2, C = 4096, no bias`. -/
def tariffs (d : ℕ) : ℕ × ℕ × ℕ :=
  let u := d * d * 2
  let j := 4 * d * (d / 2) * 2
  let w := 4096 * d * 2
  (4 * u + j + 12 * w, u + j + 3 * w, cost d d (d / 2) 4 4096 2 2 0)

/-- Reprice a 21-category `CycleLedger` for native head-only indirect-gather MTP drafting and rollback cost `roll`,
preserving all verification and remaining auxiliary categories identically. -/
def reprice (L : CycleLedger) (d roll : ℕ) : CycleLedger :=
  { L with
    draftBackbone := 0
    draftInput := 0
    draftMtp := 2 * (d * d + 4 * d * (d / 2))
    draftOutput := 2 * 4096 * d
    draftKVRead := 0
    draftKVWrite := 0
    draftStateRead := 0
    draftStateWrite := 0
    rollbackTraffic := roll }

/-- Minimum parameter-pricing validity predicate for native head-only indirect-gather MTP execution traces
(distinct from Module `#51` `ValidCycleTrace`, which prices 4-layer sub-network autoregressive drafting). -/
def ValidNativeTrace (L : CycleLedger) (d v r n C : ℕ) : Prop :=
  0 < C ∧ C ≤ v ∧ 0 < n ∧ n ≤ d ∧ 0 < r ∧
  L.draftBackbone = 0 ∧ L.draftInput = 0 ∧
  2 * (d * r + 4 * r * n) ≤ L.draftMtp ∧ 2 * C * d ≤ L.draftOutput ∧
  0 < L.verifyBackbone ∧ 10 * d ≤ L.verifyInput ∧ 2 * v * d ≤ L.verifyOutput

/-- Native trace conservation: repricing `L` preserves `verifyTraffic`, sets `draftTraffic = cost`, sets
`rollbackTraffic = roll`, and obeys 21-category `traceConservation`. -/
theorem nativeTrace (L : CycleLedger) (d roll : ℕ) :
    let tr := cycleTrace (reprice L d roll)
    let R := ledgerFromTrace tr
    draftTraffic R = cost d d (d / 2) 4 4096 2 2 0 ∧
    verifyTraffic R = verifyTraffic L ∧
    R.rollbackTraffic = roll ∧
    totalTraffic R = (tr.map TxEvent.bytes).sum := by
  dsimp only
  have hcl := cycleTraceLedger (reprice L d roll)
  rw [hcl.1]
  refine ⟨?_, rfl, rfl, hcl.2.symm⟩
  unfold draftTraffic reprice cost; ring

/-- Repriced Qwen2.5-7B and physical Qwen3.5-4B traces satisfy `ValidNativeTrace` for every mixed flag and
arbitrary auxiliary charges. -/
theorem nativeValid (m : Bool) (a b c e f g : ℕ) :
    let x := qwen257b.hiddenDim
    let y := hubQwen354B.d
    ValidNativeTrace (ledgerFromTrace (cycleTrace (reprice (sevenLedger m a b c e f g) x f)))
      x qwen257b.vocab x (x / 2) 4096 ∧
    ValidNativeTrace (ledgerFromTrace (cycleTrace (reprice (fourPhysLedger m a b c e f g) y f)))
      y hubQwen354B.vocab y (y / 2) 4096 := by
  dsimp only
  rw [(cycleTraceLedger _).1, (cycleTraceLedger _).1]
  unfold ValidNativeTrace reprice sevenLedger fourPhysLedger
  dsimp only
  cases m <;> decide

/-- Kernel-verified (`by decide`, using only permitted foundational axioms) native physical tariffs:
Qwen2.5-7B (`506.46 MB / 165.15 MB / 106.43 MB`, saving `400.03 MB` vs naive), Qwen3.5-4B
(`330.30 MB / 102.24 MB / 60.29 MB`, saving `270.01 MB` vs naive), and exact Qwen3.5-4B GDN checkpoint traffic
(`51,904,512 B` read / `259,522,560 B` 5-slot write). -/
theorem physical :
    let x := qwen257b.hiddenDim
    let y := hubQwen354B.d
    tariffs x = (506462208, 165150720, 106430464) ∧
    tariffs y = (330301440, 102236160, 60293120) ∧
    (∀ m : Bool,
      let a := reprice (sevenLedger m 0 0 0 0 0 0) x 0
      let b := reprice (fourPhysLedger m 0 0 0 0 0 0) y 0
      draftTraffic a = 106430464 ∧
      draftTraffic b = 60293120 ∧
      b.verifyStateRead = 51904512 ∧
      b.verifyStateWrite = 259522560) := by decide

/-! ## Section 8 — Numerical Batch Invariance (`batchInvariantSpecExact` & `batchDriftSpecBound`) -/

section BatchInvariance

/-- Arbitrary non-associative binary combiner modeling finite-precision floating-point reduction (no associativity assumed). -/
structure NonAssocOp (F : Type) where
  /-- Binary reduction operation `a ⊕ b` (e.g., IEEE-754 BF16/FP32 addition). -/
  add : F → F → F

/-- Fixed left-associated tile reduction tree (models fixed `BLOCK_K`, `split_kv = 1`, deterministic reduction order). -/
def foldLeftTree {F : Type} (op : NonAssocOp F) : F → List F → F
  | acc, [] => acc
  | acc, x :: xs => foldLeftTree op (op.add acc x) xs

/-- BF16 exponent-0 round-toward-zero mantissa-truncation addition in units of `2⁻⁸` (`256 = 1.0`, `1 = 2⁻⁸ = 0.5 ULP(1.0)`). -/
def bf16UnitAdd (a b : ℤ) : ℤ :=
  let s := a + b
  if s < 256 then s else 2 * (s / 2)

/-- Concrete BF16 exponent-0 round-toward-zero non-associativity witness: changing split-K / tile reduction order on
identical inputs `[1.0, 2⁻⁸, 2⁻⁸]` (in units of `2⁻⁸`) changes the sum by `1 ULP` (`256 ≠ 258`), proving that
changing reduction order across batch sizes or query widths can introduce numerical drift. -/
theorem nonAssocSplitDrift :
    bf16UnitAdd (bf16UnitAdd 256 1) 1 = 256 ∧
    bf16UnitAdd 256 (bf16UnitAdd 1 1) = 258 ∧
    bf16UnitAdd (bf16UnitAdd 256 1) 1 ≠ bf16UnitAdd 256 (bf16UnitAdd 1 1) := by decide

/-- Constructive fixed-order causal tile stream extracted from physical cache `b : Buf α β` at causal prefix length `pos`:
emits sink tiles `[0, min S pos)`, completed remote leaf summaries `[0, min (remoteN S P W pos) (leaves S P b.len))`,
and local-window tiles `[min S pos + P * R, pos)` in fixed ascending order (modeling `split_kv = 1`, fixed `BLOCK_K = P`). -/
def causalTiles {α β F : Type} (S P W : ℕ)
    (sinkTile : α → F) (remoteTile : Option β → F) (localTile : α → F)
    (pos : ℕ) (b : Buf α β) : List F :=
  let R := min (remoteN S P W pos) (leaves S P b.len)
  let sinks := (List.range (min S pos)).map (fun i => sinkTile (b.kv i))
  let rems := (List.range R).map (fun i => remoteTile (b.node 0 i))
  let locStart := min S pos + P * R
  let locs := (List.range (pos - locStart)).map (fun j => localTile (b.kv (locStart + j)))
  sinks ++ rems ++ locs

/-- Canonical ground-truth causal tile stream for token stream `x : ℕ → α` at causal length `pos`, independent of
any physical cache layout, stale KV entries, batch size, or speculative tree state. -/
def canonicalTiles {α β F : Type} (S P W : ℕ) (f : Builder P α β)
    (sinkTile : α → F) (remoteTile : Option β → F) (localTile : α → F)
    (x : ℕ → α) (pos : ℕ) : List F :=
  let R := remoteN S P W pos
  let sinks := (List.range (min S pos)).map (fun i => sinkTile (x i))
  let rems := (List.range R).map (fun i => remoteTile (some (buildAt S f x 0 i)))
  let locStart := min S pos + P * R
  let locs := (List.range (pos - locStart)).map (fun j => localTile (x (locStart + j)))
  sinks ++ rems ++ locs

/-- Prefix-locality of `canonicalTiles`: two streams agreeing on `[0, pos)` generate identical causal tile lists. -/
theorem canonicalTiles_prefix_ext {α β F : Type} {S P W : ℕ} (hp : 0 < P) (f : Builder P α β)
    (sinkTile : α → F) (remoteTile : Option β → F) (localTile : α → F)
    {x y : ℕ → α} {pos : ℕ} (hxy : ∀ i < pos, x i = y i) :
    canonicalTiles S P W f sinkTile remoteTile localTile x pos =
      canonicalTiles S P W f sinkTile remoteTile localTile y pos := by
  unfold canonicalTiles; dsimp only
  have hsinks : (List.range (min S pos)).map (fun i => sinkTile (x i)) =
      (List.range (min S pos)).map (fun i => sinkTile (y i)) :=
    List.map_congr_left fun i hi => by
      have hilt : i < min S pos := List.mem_range.mp hi
      exact congrArg sinkTile (hxy i (lt_of_lt_of_le hilt (Nat.min_le_right _ _)))
  have hrems : (List.range (remoteN S P W pos)).map (fun i => remoteTile (some (buildAt S f x 0 i))) =
      (List.range (remoteN S P W pos)).map (fun i => remoteTile (some (buildAt S f y 0 i))) :=
    List.map_congr_left fun i hi => by
      have hilt : i < remoteN S P W pos := List.mem_range.mp hi
      have hi0 : i < remoteN S P W pos / 2 ^ 0 := by simpa using hilt
      have hend := remoteEnd hp hi0
      congr 2; unfold buildAt; congr 1; funext j
      have hmul : (i + 1) * (P * 2 ^ 0) = i * (P * 2 ^ 0) + P * 2 ^ 0 := by ring
      have hj : j.val < P * 2 ^ 0 := j.isLt
      exact hxy _ (by omega)
  have hlocs : (List.range (pos - (min S pos + P * remoteN S P W pos))).map
        (fun j => localTile (x (min S pos + P * remoteN S P W pos + j))) =
      (List.range (pos - (min S pos + P * remoteN S P W pos))).map
        (fun j => localTile (y (min S pos + P * remoteN S P W pos + j))) :=
    List.map_congr_left fun j hj => by
      have hjlt : j < pos - (min S pos + P * remoteN S P W pos) := List.mem_range.mp hj
      exact congrArg localTile (hxy _ (by omega))
  rw [hsinks, hrems, hlocs]

/-- Deferred speculative KV-only append produces the exact same `causalTiles` list as `canonicalTiles` (and as
sequential 1-token `serial` append) whenever `j < g ≤ W` and `okAt S f x b`. -/
theorem causalTiles_deferred_eq_canonical {α β F : Type} {S P W : ℕ} (hp : 0 < P)
    (f : Builder P α β) (sinkTile : α → F) (remoteTile : Option β → F) (localTile : α → F)
    (x spec : ℕ → α) (b : Buf α β) (hb : okAt S f x b) {j g : ℕ} (hj : j < g) (hg : g ≤ W)
    (hspec : ∀ i, b.len ≤ i → i < b.len + g → spec i = x i) :
    causalTiles S P W sinkTile remoteTile localTile (b.len + j + 1) (pushKVOnly spec b (b.len + g)) =
      canonicalTiles S P W f sinkTile remoteTile localTile x (b.len + j + 1) ∧
    causalTiles S P W sinkTile remoteTile localTile (b.len + j + 1) (pushKVOnly spec b (b.len + g)) =
      causalTiles S P W sinkTile remoteTile localTile (b.len + j + 1) (serial S f x b (j + 1)) := by
  have hkvP : ∀ i < b.len + j + 1, (pushKVOnly spec b (b.len + g)).kv i = x i := fun i hi => by
    dsimp only [pushKVOnly]
    by_cases hge : b.len ≤ i
    · rw [ite_eq_left ⟨hge, by omega⟩]; exact hspec i hge (by omega)
    · rw [ite_eq_right (fun h => hge h.1)]; exact hb.1 i (by omega)
  have hnodeP : ∀ i < remoteN S P W (b.len + j + 1),
      (pushKVOnly spec b (b.len + g)).node 0 i = some (buildAt S f x 0 i) := fun i hi => by
    dsimp only [pushKVOnly]
    rw [hb.2]; unfold imageAt
    have hold : remoteN S P W (b.len + (j + 1)) ≤ leaves S P b.len := oldOnly (by omega)
    have hic : i < countAt S P b.len 0 := by
      unfold countAt; rw [pow_zero, Nat.div_one]
      exact lt_of_lt_of_le (by simpa [Nat.add_assoc] using hi) hold
    rw [ite_eq_left hic]
  have hR1 : min (remoteN S P W (b.len + j + 1)) (leaves S P (pushKVOnly spec b (b.len + g)).len) =
      remoteN S P W (b.len + j + 1) := causalCap (by dsimp only [pushKVOnly]; omega)
  have hcanon : causalTiles S P W sinkTile remoteTile localTile (b.len + j + 1)
      (pushKVOnly spec b (b.len + g)) =
      canonicalTiles S P W f sinkTile remoteTile localTile x (b.len + j + 1) := by
    unfold causalTiles canonicalTiles; dsimp only; rw [hR1]
    have hsinks : (List.range (min S (b.len + j + 1))).map
          (fun i => sinkTile ((pushKVOnly spec b (b.len + g)).kv i)) =
        (List.range (min S (b.len + j + 1))).map (fun i => sinkTile (x i)) :=
      List.map_congr_left fun i hi => by
        have hilt : i < min S (b.len + j + 1) := List.mem_range.mp hi
        exact congrArg sinkTile (hkvP i (lt_of_lt_of_le hilt (Nat.min_le_right _ _)))
    have hrems : (List.range (remoteN S P W (b.len + j + 1))).map
          (fun i => remoteTile ((pushKVOnly spec b (b.len + g)).node 0 i)) =
        (List.range (remoteN S P W (b.len + j + 1))).map (fun i => remoteTile (some (buildAt S f x 0 i))) :=
      List.map_congr_left fun i hi => congrArg remoteTile (hnodeP i (List.mem_range.mp hi))
    have hlocs : (List.range (b.len + j + 1 - (min S (b.len + j + 1) + P * remoteN S P W (b.len + j + 1)))).map
          (fun d => localTile ((pushKVOnly spec b (b.len + g)).kv
            (min S (b.len + j + 1) + P * remoteN S P W (b.len + j + 1) + d))) =
        (List.range (b.len + j + 1 - (min S (b.len + j + 1) + P * remoteN S P W (b.len + j + 1)))).map
          (fun d => localTile (x (min S (b.len + j + 1) + P * remoteN S P W (b.len + j + 1) + d))) :=
      List.map_congr_left fun d hd => by
        have hdlt := List.mem_range.mp hd
        exact congrArg localTile (hkvP _ (by omega))
    rw [hsinks, hrems, hlocs]
  have hso := serial_ok f x b hp hb (j + 1)
  have hR2 : min (remoteN S P W (b.len + j + 1)) (leaves S P (serial S f x b (j + 1)).len) =
      remoteN S P W (b.len + j + 1) := causalCap (by rw [hso.1]; omega)
  have hser : causalTiles S P W sinkTile remoteTile localTile (b.len + j + 1) (serial S f x b (j + 1)) =
      canonicalTiles S P W f sinkTile remoteTile localTile x (b.len + j + 1) := by
    unfold causalTiles canonicalTiles; dsimp only; rw [hR2]
    have hsinks : (List.range (min S (b.len + j + 1))).map
          (fun i => sinkTile ((serial S f x b (j + 1)).kv i)) =
        (List.range (min S (b.len + j + 1))).map (fun i => sinkTile (x i)) :=
      List.map_congr_left fun i hi => by
        have hilt : i < min S (b.len + j + 1) := List.mem_range.mp hi
        exact congrArg sinkTile (hso.2.1 i (by omega))
    have hrems : (List.range (remoteN S P W (b.len + j + 1))).map
          (fun i => remoteTile ((serial S f x b (j + 1)).node 0 i)) =
        (List.range (remoteN S P W (b.len + j + 1))).map (fun i => remoteTile (some (buildAt S f x 0 i))) :=
      List.map_congr_left fun i hi => by
        have hilt : i < remoteN S P W (b.len + j + 1) := List.mem_range.mp hi
        rw [hso.2.2]; unfold imageAt
        have hle : remoteN S P W (b.len + j + 1) ≤ countAt S P (serial S f x b (j + 1)).len 0 := by
          unfold countAt remoteN leaves; rw [pow_zero, Nat.div_one, hso.1]
          exact Nat.div_le_div_right (by omega)
        rw [ite_eq_left (lt_of_lt_of_le hilt hle)]
    have hlocs : (List.range (b.len + j + 1 - (min S (b.len + j + 1) + P * remoteN S P W (b.len + j + 1)))).map
          (fun d => localTile ((serial S f x b (j + 1)).kv
            (min S (b.len + j + 1) + P * remoteN S P W (b.len + j + 1) + d))) =
        (List.range (b.len + j + 1 - (min S (b.len + j + 1) + P * remoteN S P W (b.len + j + 1)))).map
          (fun d => localTile (x (min S (b.len + j + 1) + P * remoteN S P W (b.len + j + 1) + d))) :=
      List.map_congr_left fun d hd => by
        have hdlt := List.mem_range.mp hd
        exact congrArg localTile (hso.2.1 _ (by omega))
    rw [hsinks, hrems, hlocs]
  exact ⟨hcanon, hcanon.trans hser.symm⟩

/-- Per-row runtime descriptor for a heterogeneous batch step with committed cache `cache`, query width `qLen`,
provisional speculative stream `specStream`, and stable logical seed `rowSeed`. -/
structure BatchRow (α β : Type) where
  /-- Committed physical KV + dyadic summary cache for this row. -/
  cache : Buf α β
  /-- Number of speculative/query tokens verified in this batch step (`1 ≤ qLen ≤ W`). -/
  qLen : ℕ
  /-- Provisional speculative token stream (active on `[cache.len, cache.len + qLen)`). -/
  specStream : ℕ → α
  /-- Stable logical request seed (survives permutation and compaction). -/
  rowSeed : ℕ

/-- Constructive fixed-tile batched forward executor over an arbitrary non-associative type `F`: executes deferred
KV-only append `pushKVOnly`, extracts `causalTiles`, reduces via left-associated `foldLeftTree op init`, and applies
row-local fixed-tile head projection `headProj`. -/
def batchForwardF {α β F : Type} (S P W : ℕ) (op : NonAssocOp F) (init : F)
    (sinkTile : α → F) (remoteTile : Option β → F) (localTile : α → F) (headProj : F → F)
    (B : ℕ) (rows : Fin B → BatchRow α β) (b : Fin B) (j : Fin (rows b).qLen) : F :=
  let r := rows b
  let prov := pushKVOnly r.specStream r.cache (r.cache.len + r.qLen)
  let pos := r.cache.len + j.val + 1
  headProj (foldLeftTree op init (causalTiles S P W sinkTile remoteTile localTile pos prov))

/-- Canonical non-associative forward value for ground-truth stream `x` at causal length `pos`. -/
def canonicalForwardF {α β F : Type} (S P W : ℕ) (f : Builder P α β) (op : NonAssocOp F) (init : F)
    (sinkTile : α → F) (remoteTile : Option β → F) (localTile : α → F) (headProj : F → F)
    (x : ℕ → α) (pos : ℕ) : F :=
  headProj (foldLeftTree op init (canonicalTiles S P W f sinkTile remoteTile localTile x pos))

/-- Extend a finite token prefix `u : Fin k → Fin v` to a total stream `ℕ → Fin v` (defaulting outside `< k`). -/
def extTok (hv : 0 < v) {k : ℕ} (u : Fin k → Fin v) : ℕ → Fin v :=
  fun i => if h : i < k then u ⟨i, h⟩ else ⟨0, hv⟩

/-- Canonical sequential logit prefix kernel derived from `canonicalForwardF` and `decodeLogits : F → RVec v`. -/
def seqForwardLogits {β F : Type} (hv : 0 < v) (S P W : ℕ) (f : Builder P (Fin v) β)
    (op : NonAssocOp F) (init : F)
    (sinkTile : Fin v → F) (remoteTile : Option β → F) (localTile : Fin v → F)
    (headProj : F → F) (decodeLogits : F → RVec v) : PrefixKernel v :=
  fun k u => decodeLogits (canonicalForwardF S P W f op init sinkTile remoteTile localTile headProj (extTok hv u) k)

/-- Batched logit output evaluated by `batchForwardF` composed with `decodeLogits : F → RVec v`. -/
def batchForwardLogits {β F : Type} (S P W : ℕ) (op : NonAssocOp F) (init : F)
    (sinkTile : Fin v → F) (remoteTile : Option β → F) (localTile : Fin v → F)
    (headProj : F → F) (decodeLogits : F → RVec v)
    (B : ℕ) (rows : Fin B → BatchRow (Fin v) β) (b : Fin B) (j : Fin (rows b).qLen) : RVec v :=
  decodeLogits (batchForwardF S P W op init sinkTile remoteTile localTile headProj B rows b j)

/-- Derived non-associative batch, permutation, compaction, sibling, stale-KV, and query-width invariance:
WITHOUT assuming tile equality `hseq` or logit equality `hZ`, derives bit-exact (`0 ULP`) equality in arbitrary
non-associative `F` between batched deferred `Q_len ≤ W` verification and:
1. Singleton sequential `B = 1, Q_len = 1` execution on the `serial`-advanced cache (`1 ≤ W`);
2. Any batch permutation `rows ∘ π` at slot `π.symm b`;
3. Any compacted sub-batch `rows ∘ sel` (`sel b' = b`);
4. Any modified-sibling / post-`trim` stale-KV batch `rows'` whose slot `b` matches `x` at the same causal position;
5. Canonical ground-truth `canonicalForwardF` (and, when `α = Fin v`, `seqForwardLogits`). -/
theorem derivedBatchInvariance {α β F : Type} {S P W : ℕ} (hp : 0 < P)
    (f : Builder P α β) (op : NonAssocOp F) (init : F)
    (sinkTile : α → F) (remoteTile : Option β → F) (localTile : α → F) (headProj : F → F)
    (x : ℕ → α) (B B' : ℕ) (rows rows' : Fin B → BatchRow α β)
    (π : Equiv.Perm (Fin B)) (sel : Fin B' → Fin B) (b : Fin B) (b' : Fin B')
    (hsel : sel b' = b)
    (j : Fin (rows b).qLen) (j' : Fin (rows' b).qLen)
    (jπ : Fin (rows (π (π.symm b))).qLen) (jSel : Fin (rows (sel b')).qLen)
    (hjπ : jπ.val = j.val) (hjSel : jSel.val = j.val)
    (hb : okAt S f x (rows b).cache) (hqW : (rows b).qLen ≤ W)
    (hspec : ∀ i, (rows b).cache.len ≤ i → i < (rows b).cache.len + (rows b).qLen → (rows b).specStream i = x i)
    (hb' : okAt S f x (rows' b).cache) (hqW' : (rows' b).qLen ≤ W)
    (hspec' : ∀ i, (rows' b).cache.len ≤ i → i < (rows' b).cache.len + (rows' b).qLen → (rows' b).specStream i = x i)
    (hpos' : (rows' b).cache.len + j'.val = (rows b).cache.len + j.val) :
    let pos := (rows b).cache.len + j.val + 1
    let seqRow : BatchRow α β := ⟨serial S f x (rows b).cache j.val, 1, x, (rows b).rowSeed⟩
    batchForwardF S P W op init sinkTile remoteTile localTile headProj B rows b j =
      canonicalForwardF S P W f op init sinkTile remoteTile localTile headProj x pos ∧
    batchForwardF S P W op init sinkTile remoteTile localTile headProj B rows b j =
      batchForwardF S P W op init sinkTile remoteTile localTile headProj 1 (fun _ => seqRow)
        ⟨0, Nat.zero_lt_one⟩ ⟨0, Nat.zero_lt_one⟩ ∧
    batchForwardF S P W op init sinkTile remoteTile localTile headProj B (rows ∘ π) (π.symm b) jπ =
      batchForwardF S P W op init sinkTile remoteTile localTile headProj B rows b j ∧
    batchForwardF S P W op init sinkTile remoteTile localTile headProj B' (rows ∘ sel) b' jSel =
      batchForwardF S P W op init sinkTile remoteTile localTile headProj B rows b j ∧
    batchForwardF S P W op init sinkTile remoteTile localTile headProj B rows' b j' =
      batchForwardF S P W op init sinkTile remoteTile localTile headProj B rows b j := by
  dsimp only
  have hmain : batchForwardF S P W op init sinkTile remoteTile localTile headProj B rows b j =
      canonicalForwardF S P W f op init sinkTile remoteTile localTile headProj x ((rows b).cache.len + j.val + 1) := by
    unfold batchForwardF canonicalForwardF; dsimp only
    rw [(causalTiles_deferred_eq_canonical hp f sinkTile remoteTile localTile x (rows b).specStream
      (rows b).cache hb j.isLt hqW hspec).1]
  have h1W : 1 ≤ W := Nat.le_trans (Nat.succ_le_of_lt (Nat.lt_of_le_of_lt (Nat.zero_le _) j.isLt)) hqW
  have hserOk := serial_ok f x (rows b).cache hp hb j.val
  have hseqEq : batchForwardF S P W op init sinkTile remoteTile localTile headProj 1
      (fun _ => ⟨serial S f x (rows b).cache j.val, 1, x, (rows b).rowSeed⟩)
      ⟨0, Nat.zero_lt_one⟩ ⟨0, Nat.zero_lt_one⟩ =
      canonicalForwardF S P W f op init sinkTile remoteTile localTile headProj x ((rows b).cache.len + j.val + 1) := by
    unfold batchForwardF canonicalForwardF; dsimp only
    have hc := (causalTiles_deferred_eq_canonical hp f sinkTile remoteTile localTile x x
      (serial S f x (rows b).cache j.val) hserOk.2 Nat.zero_lt_one h1W (fun _ _ _ => rfl)).1
    have hlen : (serial S f x (rows b).cache j.val).len + 0 + 1 = (rows b).cache.len + j.val + 1 := by
      rw [hserOk.1]
    rw [hc, hlen]
  have hrow'Eq : batchForwardF S P W op init sinkTile remoteTile localTile headProj B rows' b j' =
      canonicalForwardF S P W f op init sinkTile remoteTile localTile headProj x ((rows b).cache.len + j.val + 1) := by
    unfold batchForwardF canonicalForwardF; dsimp only
    rw [(causalTiles_deferred_eq_canonical hp f sinkTile remoteTile localTile x (rows' b).specStream
      (rows' b).cache hb' j'.isLt hqW' hspec').1, hpos']
  refine ⟨hmain, hmain.trans hseqEq.symm, ?_, ?_, hrow'Eq.trans hmain.symm⟩
  · unfold batchForwardF; simp only [Function.comp_apply, Equiv.apply_symm_apply, hjπ]
  · unfold batchForwardF; simp only [Function.comp_apply, hsel, hjSel]

/-- Derived logit-kernel correspondence: at any valid deferred batch row `b` and query offset `j` (`qLen ≤ W`),
the batched logits `batchForwardLogits` equal `seqForwardLogits` evaluated on the causal prefix `x[0..pos)`. -/
theorem derivedLogits_eq_seq {β F : Type} (hv : 0 < v) {S P W : ℕ} (hp : 0 < P)
    (f : Builder P (Fin v) β) (op : NonAssocOp F) (init : F)
    (sinkTile : Fin v → F) (remoteTile : Option β → F) (localTile : Fin v → F)
    (headProj : F → F) (decodeLogits : F → RVec v)
    (x : ℕ → Fin v) (B : ℕ) (rows : Fin B → BatchRow (Fin v) β) (b : Fin B) (j : Fin (rows b).qLen)
    (hb : okAt S f x (rows b).cache) (hqW : (rows b).qLen ≤ W)
    (hspec : ∀ i, (rows b).cache.len ≤ i → i < (rows b).cache.len + (rows b).qLen → (rows b).specStream i = x i) :
    let pos := (rows b).cache.len + j.val + 1
    batchForwardLogits S P W op init sinkTile remoteTile localTile headProj decodeLogits B rows b j =
      seqForwardLogits hv S P W f op init sinkTile remoteTile localTile headProj decodeLogits pos
        (fun i => x i.val) := by
  dsimp only
  unfold batchForwardLogits seqForwardLogits
  congr 1
  have h1 := (derivedBatchInvariance hp f op init sinkTile remoteTile localTile headProj x B 1 rows rows
    (Equiv.refl _) (fun _ => b) b ⟨0, Nat.zero_lt_one⟩ rfl j j j j rfl rfl hb hqW hspec hb hqW hspec rfl).1
  rw [h1]; unfold canonicalForwardF; congr 2
  exact canonicalTiles_prefix_ext hp f sinkTile remoteTile localTile fun i hi => by
    unfold extTok; split_ifs; rfl

/-- Canonical deterministic greedy token selector using Section 4's strict tie-breaker `ahead` (highest logit,
ties broken by smallest token index). -/
def greedyArgmax (hv : 0 < v) (z : RVec v) : Fin v :=
  Classical.choose (existsTopIn Finset.univ ⟨⟨0, hv⟩, Finset.mem_univ _⟩ z)

/-- `greedyArgmax hv z` is maximal under `ahead` and attains the maximum logit over `Fin v`. -/
theorem greedyArgmax_spec (hv : 0 < v) (z : RVec v) :
    (∀ j : Fin v, ¬ ahead z j (greedyArgmax hv z)) ∧ ∀ j : Fin v, z j ≤ z (greedyArgmax hv z) := by
  have hspec := (Classical.choose_spec (existsTopIn Finset.univ ⟨⟨0, hv⟩, Finset.mem_univ _⟩ z)).2
  have h1 : ∀ j : Fin v, ¬ ahead z j (greedyArgmax hv z) := fun j => hspec j (Finset.mem_univ j)
  refine ⟨h1, fun j => ?_⟩
  by_contra hlt; push Not at hlt
  exact h1 j (Or.inl hlt)

/-- Uniqueness of `greedyArgmax hv z`: any token unbeaten under `ahead` equals `greedyArgmax hv z`. -/
theorem greedyArgmax_unique (hv : 0 < v) (z : RVec v) {i : Fin v} (hi : ∀ j : Fin v, ¬ ahead z j i) :
    i = greedyArgmax hv z := by
  by_contra hne
  rcases aheadTotal z hne with h1 | h2
  · exact (greedyArgmax_spec hv z).1 i h1
  · exact hi (greedyArgmax hv z) h2

/-- Deterministic `T`-step sequential greedy rollout from prefix `(k, u)` under logit kernel `Z`. -/
def greedyRollout (hv : 0 < v) (Z : PrefixKernel v) :
    (T k : ℕ) → (Fin k → Fin v) → Fin (k + T) → Fin v
  | 0, _, u => u
  | T + 1, k, u =>
    let tok := greedyArgmax hv (Z k u)
    let u' : Fin (k + 1) → Fin v := Fin.snoc u tok
    fun idx => greedyRollout hv Z T (k + 1) u' (Fin.cast (by omega) idx)

private theorem sigmaPrefix_eq {v m₁ m₂ : ℕ} {f₁ : Fin m₁ → Fin v} {f₂ : Fin m₂ → Fin v}
    (hm : m₁ = m₂) (hf : ∀ i : Fin m₁, f₁ i = f₂ (Fin.cast hm i)) :
    (⟨m₁, f₁⟩ : Σ m : ℕ, Fin m → Fin v) = ⟨m₂, f₂⟩ := by
  subst hm; congr 1; funext i; exact hf i

private def greedyRolloutS (hv : 0 < v) (Z : PrefixKernel v) (T : ℕ)
    (p : Σ m : ℕ, Fin m → Fin v) : Σ m : ℕ, Fin m → Fin v :=
  ⟨p.1 + T, greedyRollout hv Z T p.1 p.2⟩

private theorem greedyRolloutS_succ (hv : 0 < v) (Z : PrefixKernel v) (T k : ℕ) (u : Fin k → Fin v) :
    greedyRolloutS hv Z (T + 1) ⟨k, u⟩ =
      greedyRolloutS hv Z T ⟨k + 1, Fin.snoc u (greedyArgmax hv (Z k u))⟩ := by
  unfold greedyRolloutS; dsimp only
  exact sigmaPrefix_eq (by omega) fun _ => rfl

private theorem greedyRolloutS_add (hv : 0 < v) (Z : PrefixKernel v) (T₁ T₂ k : ℕ) (u : Fin k → Fin v) :
    greedyRolloutS hv Z T₂ (greedyRolloutS hv Z T₁ ⟨k, u⟩) = greedyRolloutS hv Z (T₁ + T₂) ⟨k, u⟩ := by
  induction T₁ generalizing k with
  | zero =>
    change greedyRolloutS hv Z T₂ ⟨k + 0, u⟩ = greedyRolloutS hv Z (0 + T₂) ⟨k, u⟩
    rw [Nat.zero_add]; rfl
  | succ T₁ ih =>
    rw [greedyRolloutS_succ, ih (k + 1) (Fin.snoc u (greedyArgmax hv (Z k u)))]
    have h1 := (greedyRolloutS_succ hv Z (T₁ + T₂) k u).symm
    have h2 : (T₁ + T₂) + 1 = (T₁ + 1) + T₂ := by omega
    rw [h1, h2]

private theorem crop_ok {α β : Type} {S P : ℕ} (f : Builder P α β) (x : ℕ → α) (b : Buf α β)
    (hp : 0 < P) (hb : okAt S f x b) {t u : ℕ} (ht : b.len ≤ t) (hu : t ≤ u) :
    okAt S f x (trim S P (pushTo S f x b u) t) := by
  have hce := crop_exact f x b hp hb ht hu
  have hpt := push_ok f x b hp hb ht
  exact ⟨fun j hj => (hce.2.1 j hj).trans (hpt.1 j hj), hce.2.2.trans hpt.2⟩

private theorem okAt_congr {α β : Type} {S P : ℕ} (f : Builder P α β) {x y : ℕ → α} {b : Buf α β}
    (hp : 0 < P) (hb : okAt S f x b) (hxy : ∀ i < b.len, x i = y i) :
    okAt S f y b := by
  refine ⟨fun j hj => (hb.1 j hj).trans (hxy j hj), ?_⟩
  rw [hb.2]; funext l i; unfold imageAt
  by_cases hi : i < countAt S P b.len l
  · rw [ite_eq_left hi, ite_eq_left hi]
    congr 1; unfold buildAt; congr 1; funext j
    have hend := end_le hp hi
    have hmul : (i + 1) * (P * 2 ^ l) = i * (P * 2 ^ l) + P * 2 ^ l := by ring
    have hj : j.val < P * 2 ^ l := j.isLt
    exact hxy _ (by omega)
  · rw [ite_eq_right hi, ite_eq_right hi]

private theorem extTok_snoc_lt (hv : 0 < v) {k : ℕ} (u : Fin k → Fin v) (tok : Fin v) {i : ℕ} (hi : i < k) :
    extTok hv (Fin.snoc u tok) i = extTok hv u i := by
  unfold extTok
  split_ifs with h1
  · change Fin.snoc (α := fun _ => Fin v) u tok (Fin.castSucc ⟨i, hi⟩) = u ⟨i, hi⟩
    simp [Fin.snoc, hi]
  · omega

/-- Explicit counter-based Philox RNG domains separating draft, acceptance, residual recovery, and bonus draws. -/
inductive PhiloxDomain : Type
  | /-- Domain 0: draft token proposal draw. -/
    draft : PhiloxDomain
  | /-- Domain 1: rejection-sampling uniform acceptance draw. -/
    accept : PhiloxDomain
  | /-- Domain 2: residual distribution correction draw on rejection. -/
    residual : PhiloxDomain
  | /-- Domain 3: bonus token draw when all `γ` draft tokens are accepted. -/
    bonus : PhiloxDomain
  deriving DecidableEq

/-- Counter-based Philox PRNG keyed exclusively by `(rowSeed, logicalPos, domain)` (NO physical batch slot). -/
abbrev PhiloxPRNG (U : Type) := (rowSeed : ℕ) → (logicalPos : ℕ) → (dom : PhiloxDomain) → U

/-- Non-invariant slot-keyed Philox address `(physicalSlot, logicalPos, domain)` modeling physical-slot coupling. -/
def slotKeyedAddr (slot pos dom : ℕ) : ℕ × ℕ × ℕ := (slot, pos, dom)

/-- Concrete witness that keying Philox by physical batch slot violates permutation and compaction invariance:
reordering a row from slot `1` to slot `0` changes its Philox address at identical `(logicalPos, domain)`. -/
theorem slotKeyedRngDrift :
    slotKeyedAddr 1 1 3 ≠ slotKeyedAddr 0 1 3 := by decide

/-- Concrete per-row speculative state tracking stable logical `rowSeed`, committed prefix `(pos, toks)`,
capacity-certified active vocabulary support `supp`, physical KV+dyadic `cache`, and per-cycle `accHist`. -/
structure SpecRowState (v cap : ℕ) (β : Type) where
  /-- Stable logical request seed (survives permutation and batch compaction). -/
  rowSeed : ℕ
  /-- Current committed logical sequence length `logicalPos`. -/
  pos : ℕ
  /-- Committed token prefix of length `pos`. -/
  toks : Fin pos → Fin v
  /-- Capacity-certified active vocabulary support `S[b]`. -/
  supp : {A : Finset (Fin v) // A.Nonempty ∧ A.card ≤ cap}
  /-- Committed physical KV + dyadic cache for this row. -/
  cache : Buf (Fin v) β
  /-- Per-cycle accepted-draft counts `n_acc` (chronological order). -/
  accHist : List ℕ

/-- Concrete `γ`-step speculative verification loop with explicit `PhiloxDomain` draws (`draft`, `accept`, `residual`,
`bonus`), filtered target/proposal distributions, `trim` prefix-crop cache rollback on rejection, and `boundedRefresh`
active-support update on rejection. -/
def specVerifyLoop {v cap : ℕ} {β U : Type}
    (hv : 0 < v) (S P γ : ℕ) (f : Builder P (Fin v) β)
    (Z : PrefixKernel v) (D : Fin γ → PrefixKernel v)
    (ct cq : Rule) (E : Domain v)
    (drawTok : RVec v → U → Fin v)
    (acceptTest : RVec v → RVec v → Fin v → U → Bool)
    (philox : PhiloxPRNG U) (rowSeed : ℕ)
    (supp : {A : Finset (Fin v) // A.Nonempty ∧ A.card ≤ cap}) :
    (rem : ℕ) → rem ≤ γ →
    (curPos : ℕ) → (Fin curPos → Fin v) → Buf (Fin v) β → (nAcc : ℕ) →
    SpecRowState v cap β × ℕ
  | 0, _, curPos, curU, curCache, nAcc =>
    let p := filteredDist ct (E curPos curU) (Z curPos curU)
    let bonusTok := drawTok p (philox rowSeed curPos .bonus)
    let u' := Fin.snoc curU bonusTok
    let cache' := pushTo S f (extTok hv u') curCache (curPos + 1)
    (⟨rowSeed, curPos + 1, u', supp, cache', [nAcc]⟩, nAcc)
  | r' + 1, hle, curPos, curU, curCache, nAcc =>
    let hIdx : Fin γ := ⟨γ - (r' + 1), by omega⟩
    let q := filteredDist cq supp.val (D hIdx curPos curU)
    let dTok := drawTok q (philox rowSeed curPos .draft)
    let p := filteredDist ct (E curPos curU) (Z curPos curU)
    if acceptTest p q dTok (philox rowSeed curPos .accept) then
      let u' := Fin.snoc curU dTok
      let cache' := pushTo S f (extTok hv u') curCache (curPos + 1)
      specVerifyLoop hv S P γ f Z D ct cq E drawTok acceptTest philox rowSeed supp
        r' (by omega) (curPos + 1) u' cache' (nAcc + 1)
    else
      let cTok := drawTok (residDist p q) (philox rowSeed curPos .residual)
      let specBuf := pushTo S f (extTok hv (Fin.snoc curU dTok)) curCache (curPos + 1)
      let croppedBuf := trim S P specBuf curPos
      let u' := Fin.snoc curU cTok
      let cache' := pushTo S f (extTok hv u') croppedBuf (curPos + 1)
      let supp' : {A : Finset (Fin v) // A.Nonempty ∧ A.card ≤ cap} :=
        ⟨boundedRefresh cap supp.val {cTok} true,
          supp.property.1.mono (boundedRefreshMono _ _ _ _),
          boundedRefreshCard _ _ _ _ supp.property.2⟩
      (⟨rowSeed, curPos + 1, u', supp', cache', [nAcc]⟩, nAcc)

/-- Execute one full `γ`-draft speculative verify cycle on a single `SpecRowState`, appending `n_acc` to `accHist`. -/
def specCycleOne {v cap : ℕ} {β U : Type}
    (hv : 0 < v) (S P γ : ℕ) (f : Builder P (Fin v) β)
    (Z : PrefixKernel v) (D : Fin γ → PrefixKernel v)
    (ct cq : Rule) (E : Domain v)
    (drawTok : RVec v → U → Fin v)
    (acceptTest : RVec v → RVec v → Fin v → U → Bool)
    (philox : PhiloxPRNG U) (st : SpecRowState v cap β) : SpecRowState v cap β :=
  let res := specVerifyLoop hv S P γ f Z D ct cq E drawTok acceptTest philox st.rowSeed st.supp
    γ le_rfl st.pos st.toks st.cache 0
  { res.1 with accHist := st.accHist ++ [res.2] }

/-- Execute one batched speculative cycle across `B` heterogeneous rows using the derived batch-invariant verifier
kernel `Z` and per-row `(rowSeed, logicalPos, PhiloxDomain)` streams. -/
def batchedSpecStep {v cap : ℕ} {β U : Type}
    (hv : 0 < v) (S P γ : ℕ) (f : Builder P (Fin v) β)
    (Z : PrefixKernel v) (D : Fin γ → PrefixKernel v)
    (ct cq : Rule) (E : Domain v)
    (drawTok : RVec v → U → Fin v)
    (acceptTest : RVec v → RVec v → Fin v → U → Bool)
    (philox : PhiloxPRNG U)
    (B : ℕ) (st : Fin B → SpecRowState v cap β) : Fin B → SpecRowState v cap β :=
  fun b => specCycleOne hv S P γ f Z D ct cq E drawTok acceptTest philox (st b)

/-- Iterate `T` batched speculative cycles across `B` heterogeneous rows. -/
def batchedSpecRun {v cap : ℕ} {β U : Type}
    (hv : 0 < v) (S P γ : ℕ) (f : Builder P (Fin v) β)
    (Z : PrefixKernel v) (D : Fin γ → PrefixKernel v)
    (ct cq : Rule) (E : Domain v)
    (drawTok : RVec v → U → Fin v)
    (acceptTest : RVec v → RVec v → Fin v → U → Bool)
    (philox : PhiloxPRNG U) (B : ℕ) :
    ℕ → (Fin B → SpecRowState v cap β) → Fin B → SpecRowState v cap β
  | 0, st => st
  | T + 1, st =>
    batchedSpecRun hv S P γ f Z D ct cq E drawTok acceptTest philox B T
      (batchedSpecStep hv S P γ f Z D ct cq E drawTok acceptTest philox B st)

private theorem specVerifyLoop_ok {v cap : ℕ} {β U : Type}
    (hv : 0 < v) {S P : ℕ} (hp : 0 < P) (γ : ℕ) (f : Builder P (Fin v) β)
    (Z : PrefixKernel v) (D : Fin γ → PrefixKernel v)
    (ct cq : Rule) (E : Domain v)
    (drawTok : RVec v → U → Fin v)
    (acceptTest : RVec v → RVec v → Fin v → U → Bool)
    (philox : PhiloxPRNG U) (rowSeed : ℕ)
    (supp : {A : Finset (Fin v) // A.Nonempty ∧ A.card ≤ cap})
    (rem : ℕ) (hle : rem ≤ γ)
    (curPos : ℕ) (curU : Fin curPos → Fin v) (curCache : Buf (Fin v) β) (nAcc : ℕ)
    (hlen : curCache.len = curPos) (hok : okAt S f (extTok hv curU) curCache) :
    let res := specVerifyLoop hv S P γ f Z D ct cq E drawTok acceptTest philox rowSeed supp
      rem hle curPos curU curCache nAcc
    res.1.rowSeed = rowSeed ∧
    curPos + 1 ≤ res.1.pos ∧ res.1.pos ≤ curPos + rem + 1 ∧
    res.1.cache.len = res.1.pos ∧
    okAt S f (extTok hv res.1.toks) res.1.cache ∧
    supp.val ⊆ res.1.supp.val := by
  induction rem generalizing curPos curU curCache nAcc with
  | zero =>
    dsimp only [specVerifyLoop]
    set bonusTok := drawTok (filteredDist ct (E curPos curU) (Z curPos curU)) (philox rowSeed curPos .bonus)
    have hok' : okAt S f (extTok hv (Fin.snoc curU bonusTok)) curCache :=
      okAt_congr f hp hok fun i hi => (extTok_snoc_lt hv curU bonusTok (hlen ▸ hi)).symm
    have hpush := push_ok f (extTok hv (Fin.snoc curU bonusTok)) curCache hp hok' (by omega : curCache.len ≤ curPos + 1)
    exact ⟨rfl, le_rfl, le_rfl, rfl, hpush, Subset.rfl⟩
  | succ r' ih =>
    dsimp only [specVerifyLoop]
    set q := filteredDist cq supp.val (D ⟨γ - (r' + 1), by omega⟩ curPos curU)
    set dTok := drawTok q (philox rowSeed curPos .draft)
    set p := filteredDist ct (E curPos curU) (Z curPos curU)
    by_cases hacc : acceptTest p q dTok (philox rowSeed curPos .accept) = true
    · rw [ite_eq_left hacc]
      have hok' : okAt S f (extTok hv (Fin.snoc curU dTok)) curCache :=
        okAt_congr f hp hok fun i hi => (extTok_snoc_lt hv curU dTok (hlen ▸ hi)).symm
      have hpush := push_ok f (extTok hv (Fin.snoc curU dTok)) curCache hp hok' (by omega : curCache.len ≤ curPos + 1)
      obtain ⟨hseed, hlo, hhi, hcl, hokRec, hsub⟩ :=
        ih (by omega) (curPos + 1) (Fin.snoc curU dTok)
          (pushTo S f (extTok hv (Fin.snoc curU dTok)) curCache (curPos + 1)) (nAcc + 1) rfl hpush
      exact ⟨hseed, by omega, by omega, hcl, hokRec, hsub⟩
    · rw [ite_eq_right hacc]
      set cTok := drawTok (residDist p q) (philox rowSeed curPos .residual)
      have hokD : okAt S f (extTok hv (Fin.snoc curU dTok)) curCache :=
        okAt_congr f hp hok fun i hi => (extTok_snoc_lt hv curU dTok (hlen ▸ hi)).symm
      have hcrop := crop_ok f (extTok hv (Fin.snoc curU dTok)) curCache hp hokD
        (by omega : curCache.len ≤ curPos) (Nat.le_succ curPos)
      have hokC : okAt S f (extTok hv (Fin.snoc curU cTok))
          (trim S P (pushTo S f (extTok hv (Fin.snoc curU dTok)) curCache (curPos + 1)) curPos) :=
        okAt_congr f hp hcrop fun i hi => by
          dsimp only [trim] at hi
          exact (extTok_snoc_lt hv curU dTok hi).trans (extTok_snoc_lt hv curU cTok hi).symm
      have hrecPush := push_ok f (extTok hv (Fin.snoc curU cTok)) _ hp hokC
        (u := curPos + 1) (by dsimp only [trim]; omega)
      dsimp only
      exact ⟨rfl, le_rfl, by omega, rfl, hrecPush, boundedRefreshMono cap supp.val {cTok} true⟩

/-- Single-cycle preservation law for `specCycleOne`: preserves `rowSeed`, advances `pos` by `1..γ+1`, preserves
physical cache invariant `okAt` across acceptance and `trim`-cropped rejection, and grows support monotonically
within capacity `cap`. -/
theorem specCycleOne_ok {v cap : ℕ} {β U : Type}
    (hv : 0 < v) {S P : ℕ} (hp : 0 < P) (γ : ℕ) (f : Builder P (Fin v) β)
    (Z : PrefixKernel v) (D : Fin γ → PrefixKernel v)
    (ct cq : Rule) (E : Domain v)
    (drawTok : RVec v → U → Fin v)
    (acceptTest : RVec v → RVec v → Fin v → U → Bool)
    (philox : PhiloxPRNG U) (st : SpecRowState v cap β)
    (hlen : st.cache.len = st.pos) (hok : okAt S f (extTok hv st.toks) st.cache) :
    let st' := specCycleOne hv S P γ f Z D ct cq E drawTok acceptTest philox st
    st'.rowSeed = st.rowSeed ∧
    st.pos + 1 ≤ st'.pos ∧ st'.pos ≤ st.pos + γ + 1 ∧
    st'.cache.len = st'.pos ∧
    okAt S f (extTok hv st'.toks) st'.cache ∧
    st.supp.val ⊆ st'.supp.val ∧ st'.supp.val.card ≤ cap := by
  dsimp only [specCycleOne]
  obtain ⟨hseed, hlo, hhi, hcl, hok', hsub⟩ :=
    specVerifyLoop_ok hv hp γ f Z D ct cq E drawTok acceptTest philox st.rowSeed st.supp
      γ le_rfl st.pos st.toks st.cache 0 hlen hok
  exact ⟨hseed, hlo, hhi, hcl, hok', hsub, (specVerifyLoop hv S P γ f Z D ct cq E drawTok acceptTest
    philox st.rowSeed st.supp γ le_rfl st.pos st.toks st.cache 0).1.supp.property.2⟩

/-- Constructive Philox deterministic reproducibility theorem (`philoxSpecRolloutExact`):
running `T` cycles of `batchedSpecRun` (with real draft/verify/accept/reject/`residDist`/`trim`/`boundedRefresh`/bonus
transitions keyed by `(rowSeed, logicalPos, PhiloxDomain)`) produces identical `(rowSeed, pos, toks, supp, cache, accHist)`
for row `b` across `B ≥ 1`, `B = 1`, any permutation `π`, any batch compaction `sel`, and any modified sibling batch
(with heterogeneous sibling lengths, supports, seeds, and `n_acc[b']`), while preserving `okAt` at every cycle `T`. -/
theorem philoxSpecRolloutExact {v cap : ℕ} {β U : Type}
    (hv : 0 < v) {S P : ℕ} (hp : 0 < P) (γ : ℕ) (f : Builder P (Fin v) β)
    (Z : PrefixKernel v) (D : Fin γ → PrefixKernel v)
    (ct cq : Rule) (E : Domain v)
    (drawTok : RVec v → U → Fin v)
    (acceptTest : RVec v → RVec v → Fin v → U → Bool)
    (philox : PhiloxPRNG U)
    (B B' T : ℕ) (st st' : Fin B → SpecRowState v cap β)
    (π : Equiv.Perm (Fin B)) (sel : Fin B' → Fin B) (b : Fin B) (b' : Fin B')
    (hsel : sel b' = b) (hb : st' b = st b)
    (hlen : (st b).cache.len = (st b).pos) (hok : okAt S f (extTok hv (st b).toks) (st b).cache) :
    let out := batchedSpecRun hv S P γ f Z D ct cq E drawTok acceptTest philox B T st b
    out = batchedSpecRun hv S P γ f Z D ct cq E drawTok acceptTest philox 1 T (fun _ => st b) ⟨0, Nat.zero_lt_one⟩ ∧
    batchedSpecRun hv S P γ f Z D ct cq E drawTok acceptTest philox B T (st ∘ π) (π.symm b) = out ∧
    batchedSpecRun hv S P γ f Z D ct cq E drawTok acceptTest philox B' T (st ∘ sel) b' = out ∧
    batchedSpecRun hv S P γ f Z D ct cq E drawTok acceptTest philox B T st' b = out ∧
    out.rowSeed = (st b).rowSeed ∧
    out.cache.len = out.pos ∧
    okAt S f (extTok hv out.toks) out.cache := by
  induction T generalizing st st' with
  | zero =>
    dsimp only [batchedSpecRun]
    refine ⟨rfl, ?_, ?_, hb, rfl, hlen, hok⟩
    · simp only [Function.comp_apply, Equiv.apply_symm_apply]
    · simp only [Function.comp_apply, hsel]
  | succ T ih =>
    have hcompπ : batchedSpecStep hv S P γ f Z D ct cq E drawTok acceptTest philox B (st ∘ π) =
        batchedSpecStep hv S P γ f Z D ct cq E drawTok acceptTest philox B st ∘ π := by
      funext i; rfl
    have hcompSel : batchedSpecStep hv S P γ f Z D ct cq E drawTok acceptTest philox B' (st ∘ sel) =
        batchedSpecStep hv S P γ f Z D ct cq E drawTok acceptTest philox B st ∘ sel := by
      funext i; rfl
    have hsingle : (fun _ : Fin 1 => batchedSpecStep hv S P γ f Z D ct cq E drawTok acceptTest philox B st b) =
        batchedSpecStep hv S P γ f Z D ct cq E drawTok acceptTest philox 1 (fun _ => st b) := by
      funext i; rfl
    have hstepEq : batchedSpecStep hv S P γ f Z D ct cq E drawTok acceptTest philox B st' b =
        batchedSpecStep hv S P γ f Z D ct cq E drawTok acceptTest philox B st b := by
      unfold batchedSpecStep; rw [hb]
    have h1ok := specCycleOne_ok hv hp γ f Z D ct cq E drawTok acceptTest philox (st b) hlen hok
    have hih := ih
      (batchedSpecStep hv S P γ f Z D ct cq E drawTok acceptTest philox B st)
      (batchedSpecStep hv S P γ f Z D ct cq E drawTok acceptTest philox B st')
      hstepEq h1ok.2.2.2.1 h1ok.2.2.2.2.1
    refine ⟨?_, ?_, ?_, hih.2.2.2.1, hih.2.2.2.2.1.trans h1ok.1, hih.2.2.2.2.2.1, hih.2.2.2.2.2.2⟩
    · change batchedSpecRun hv S P γ f Z D ct cq E drawTok acceptTest philox B T
          (batchedSpecStep hv S P γ f Z D ct cq E drawTok acceptTest philox B st) b =
        batchedSpecRun hv S P γ f Z D ct cq E drawTok acceptTest philox 1 T
          (batchedSpecStep hv S P γ f Z D ct cq E drawTok acceptTest philox 1 (fun _ => st b)) ⟨0, Nat.zero_lt_one⟩
      rw [← hsingle]; exact hih.1
    · change batchedSpecRun hv S P γ f Z D ct cq E drawTok acceptTest philox B T
          (batchedSpecStep hv S P γ f Z D ct cq E drawTok acceptTest philox B (st ∘ π)) (π.symm b) = _
      rw [hcompπ]; exact hih.2.1
    · change batchedSpecRun hv S P γ f Z D ct cq E drawTok acceptTest philox B' T
          (batchedSpecStep hv S P γ f Z D ct cq E drawTok acceptTest philox B' (st ∘ sel)) b' = _
      rw [hcompSel]; exact hih.2.2.1

/-- Multi-token `γ`-draft greedy speculative verification loop with arbitrary draft token oracle `draftTok`,
exact accept/reject branching, `trim` prefix-crop rollback on rejection, and greedy bonus on full acceptance. -/
def greedySpecLoop {v : ℕ} {β : Type} (hv : 0 < v) (S P γ : ℕ) (f : Builder P (Fin v) β)
    (Z : PrefixKernel v) (draftTok : Fin γ → (k : ℕ) → (Fin k → Fin v) → Fin v) :
    (rem : ℕ) → rem ≤ γ → (curPos : ℕ) → (Fin curPos → Fin v) → Buf (Fin v) β →
    (Σ m : ℕ, Fin m → Fin v) × Buf (Fin v) β
  | 0, _, curPos, curU, curCache =>
    let tok := greedyArgmax hv (Z curPos curU)
    let u' := Fin.snoc curU tok
    (⟨curPos + 1, u'⟩, pushTo S f (extTok hv u') curCache (curPos + 1))
  | r' + 1, hle, curPos, curU, curCache =>
    let d := draftTok ⟨γ - (r' + 1), by omega⟩ curPos curU
    let tok := greedyArgmax hv (Z curPos curU)
    if d = tok then
      let u' := Fin.snoc curU d
      let cache' := pushTo S f (extTok hv u') curCache (curPos + 1)
      greedySpecLoop hv S P γ f Z draftTok r' (by omega) (curPos + 1) u' cache'
    else
      let specBuf := pushTo S f (extTok hv (Fin.snoc curU d)) curCache (curPos + 1)
      let croppedBuf := trim S P specBuf curPos
      let u' := Fin.snoc curU tok
      (⟨curPos + 1, u'⟩, pushTo S f (extTok hv u') croppedBuf (curPos + 1))

/-- Iterate `T` multi-token `γ`-draft greedy speculative cycles starting from `(pos, u, cache)`. -/
def greedySpecCycles {v : ℕ} {β : Type} (hv : 0 < v) (S P γ : ℕ) (f : Builder P (Fin v) β)
    (Z : PrefixKernel v) (draftTok : Fin γ → (k : ℕ) → (Fin k → Fin v) → Fin v) :
    ℕ → (Σ m : ℕ, Fin m → Fin v) × Buf (Fin v) β → (Σ m : ℕ, Fin m → Fin v) × Buf (Fin v) β
  | 0, st => st
  | T + 1, (⟨pos, u⟩, cache) =>
    greedySpecCycles hv S P γ f Z draftTok T (greedySpecLoop hv S P γ f Z draftTok γ le_rfl pos u cache)

private theorem greedySpecLoop_eq_greedyRollout {v : ℕ} {β : Type} (hv : 0 < v) {S P : ℕ} (hp : 0 < P)
    (γ : ℕ) (f : Builder P (Fin v) β) (Z : PrefixKernel v)
    (draftTok : Fin γ → (k : ℕ) → (Fin k → Fin v) → Fin v)
    (rem : ℕ) (hle : rem ≤ γ) (curPos : ℕ) (curU : Fin curPos → Fin v) (curCache : Buf (Fin v) β)
    (hlen : curCache.len = curPos) (hok : okAt S f (extTok hv curU) curCache) :
    let res := greedySpecLoop hv S P γ f Z draftTok rem hle curPos curU curCache
    ∃ E : ℕ, 1 ≤ E ∧ E ≤ rem + 1 ∧
      res.1 = ⟨curPos + E, greedyRollout hv Z E curPos curU⟩ ∧
      res.2.len = res.1.1 ∧
      okAt S f (extTok hv res.1.2) res.2 := by
  induction rem generalizing curPos curU curCache with
  | zero =>
    dsimp only [greedySpecLoop]
    set tok := greedyArgmax hv (Z curPos curU)
    have hok' : okAt S f (extTok hv (Fin.snoc curU tok)) curCache :=
      okAt_congr f hp hok fun i hi => (extTok_snoc_lt hv curU tok (hlen ▸ hi)).symm
    have hpush := push_ok f (extTok hv (Fin.snoc curU tok)) curCache hp hok' (by omega : curCache.len ≤ curPos + 1)
    refine ⟨1, le_rfl, le_rfl, ?_, rfl, hpush⟩
    exact sigmaPrefix_eq rfl fun i => rfl
  | succ r' ih =>
    dsimp only [greedySpecLoop]
    set d := draftTok ⟨γ - (r' + 1), by omega⟩ curPos curU
    set tok := greedyArgmax hv (Z curPos curU)
    by_cases hacc : d = tok
    · rw [ite_eq_left hacc]
      have hok' : okAt S f (extTok hv (Fin.snoc curU d)) curCache :=
        okAt_congr f hp hok fun i hi => (extTok_snoc_lt hv curU d (hlen ▸ hi)).symm
      have hpush := push_ok f (extTok hv (Fin.snoc curU d)) curCache hp hok' (by omega : curCache.len ≤ curPos + 1)
      obtain ⟨E', hlo, hhi, hpre, hcl, hokRec⟩ :=
        ih (by omega) (curPos + 1) (Fin.snoc curU d)
          (pushTo S f (extTok hv (Fin.snoc curU d)) curCache (curPos + 1)) rfl hpush
      refine ⟨E' + 1, by omega, by omega, ?_, hcl, hokRec⟩
      rw [hpre, hacc]
      exact sigmaPrefix_eq (by omega) fun _ => rfl
    · rw [ite_eq_right hacc]
      have hokD : okAt S f (extTok hv (Fin.snoc curU d)) curCache :=
        okAt_congr f hp hok fun i hi => (extTok_snoc_lt hv curU d (hlen ▸ hi)).symm
      have hcrop := crop_ok f (extTok hv (Fin.snoc curU d)) curCache hp hokD
        (by omega : curCache.len ≤ curPos) (Nat.le_succ curPos)
      have hokT : okAt S f (extTok hv (Fin.snoc curU tok))
          (trim S P (pushTo S f (extTok hv (Fin.snoc curU d)) curCache (curPos + 1)) curPos) :=
        okAt_congr f hp hcrop fun i hi => by
          dsimp only [trim] at hi
          exact (extTok_snoc_lt hv curU d hi).trans (extTok_snoc_lt hv curU tok hi).symm
      have hrecPush := push_ok f (extTok hv (Fin.snoc curU tok)) _ hp hokT
        (u := curPos + 1) (by dsimp only [trim]; omega)
      refine ⟨1, le_rfl, by omega, ?_, rfl, hrecPush⟩
      exact sigmaPrefix_eq rfl fun _ => rfl

/-- Multi-token greedy speculative-vs-sequential bit-exactness theorem: for ANY arbitrary draft oracle `draftTok`
and ANY number `T` of `γ`-draft speculative verify cycles (with acceptance, rejection+`trim` rollback, recovery,
and bonus), the resulting token prefix is bit-for-bit identical to `B = 1, Q_len = 1` sequential `greedyRollout`
of total emitted length `E ∈ [T, T * (γ + 1)]`, with physical cache invariant `okAt` preserved throughout. -/
theorem greedySpecCycles_eq_greedyRollout {v : ℕ} {β : Type} (hv : 0 < v) {S P : ℕ} (hp : 0 < P)
    (γ : ℕ) (f : Builder P (Fin v) β) (Z : PrefixKernel v)
    (draftTok : Fin γ → (k : ℕ) → (Fin k → Fin v) → Fin v)
    (T pos : ℕ) (u : Fin pos → Fin v) (cache : Buf (Fin v) β)
    (hlen : cache.len = pos) (hok : okAt S f (extTok hv u) cache) :
    let res := greedySpecCycles hv S P γ f Z draftTok T (⟨pos, u⟩, cache)
    ∃ E : ℕ, T ≤ E ∧ E ≤ T * (γ + 1) ∧
      res.1 = ⟨pos + E, greedyRollout hv Z E pos u⟩ ∧
      res.2.len = res.1.1 ∧
      okAt S f (extTok hv res.1.2) res.2 := by
  induction T generalizing pos u cache with
  | zero =>
    dsimp only [greedySpecCycles]
    exact ⟨0, le_rfl, Nat.zero_le _, rfl, hlen, hok⟩
  | succ T ih =>
    dsimp only [greedySpecCycles]
    obtain ⟨E1, hlo1, hhi1, hpre1, hcl1, hok1⟩ :=
      greedySpecLoop_eq_greedyRollout hv hp γ f Z draftTok γ le_rfl pos u cache hlen hok
    set step := greedySpecLoop hv S P γ f Z draftTok γ le_rfl pos u cache
    obtain ⟨E2, hlo2, hhi2, hpre2, hcl2, hok2⟩ := ih step.1.1 step.1.2 step.2 hcl1 hok1
    refine ⟨E1 + E2, by omega, by nlinarith, ?_, hcl2, hok2⟩
    have h1 : greedyRolloutS hv Z E2 step.1 = greedyRolloutS hv Z E2 (greedyRolloutS hv Z E1 ⟨pos, u⟩) :=
      congrArg (greedyRolloutS hv Z E2) hpre1
    have h2 : greedyRolloutS hv Z E2 (greedyRolloutS hv Z E1 ⟨pos, u⟩) =
        greedyRolloutS hv Z (E1 + E2) ⟨pos, u⟩ := greedyRolloutS_add hv Z E1 E2 pos u
    exact hpre2.trans (h1.trans h2)

/-- Master Exact Batch-Invariance Theorem (`batchInvariantSpecExact`):
derives (with ZERO assumed logit equality `hZ` and ZERO assumed tile equality `hseq`) all four layers of exact
batch invariance from the constructive fixed-tile non-associative executor `batchForwardF` and per-row
`(rowSeed, logicalPos, PhiloxDomain)` rollout `batchedSpecRun`:
1. **Derived Numerical Batch & Query-Width Invariance (Non-Associative `F`):** Deferred batched `Q_len ≤ W` forward
   logits equal `B = 1, Q_len = 1` sequential `serial` logits, permuted batch logits (`rows ∘ π`), compacted sub-batch
   logits (`rows ∘ sel`), and modified-sibling / post-`trim` stale-KV logits — proving `batchForwardLogits = seqForwardLogits`;
2. **Deterministic Philox Stream & State Reproducibility:** `T` heterogeneous speculative cycles of `batchedSpecRun`
   (draft, accept, reject+`trim` rollback, `residDist`, `boundedRefresh`, bonus) produce bit-identical
   `(rowSeed, pos, toks, supp, cache, accHist)` across `B ≥ 1`, `B = 1`, `π`, compaction `sel`, and sibling `n_acc[b']`;
3. **Multi-Token Greedy Speculative-vs-Sequential Bit-Exactness:** `T` cycles of `γ`-draft `greedySpecCycles` on the
   derived verifier kernel emit the exact same prefix as `B = 1, Q_len = 1` sequential `greedyRollout` for any draft oracle;
4. **Ideal Real-Valued Distributional Exactness (Separate from Claim 2's Finite-Precision PRNG Reproducibility):**
   Under the ideal real-valued sampling law `stateTail` evaluated on the derived verifier kernel `seqForwardLogits`,
   filtered-target speculative verification has exact `TV = 0` (`stateTail = targetTail`) on every finite-horizon word `w`. -/
theorem batchInvariantSpecExact {σ β F U : Type} {cap : ℕ}
    (hv : 0 < v) {S P W : ℕ} (hp : 0 < P) (γ : ℕ)
    (f : Builder P (Fin v) β) (op : NonAssocOp F) (init : F)
    (sinkTile : Fin v → F) (remoteTile : Option β → F) (localTile : Fin v → F)
    (headProj : F → F) (decodeLogits : F → RVec v)
    (x : ℕ → Fin v) (B B' : ℕ) (rows rows' : Fin B → BatchRow (Fin v) β)
    (π : Equiv.Perm (Fin B)) (sel : Fin B' → Fin B) (b : Fin B) (b' : Fin B')
    (hsel : sel b' = b)
    (j : Fin (rows b).qLen) (j' : Fin (rows' b).qLen)
    (jπ : Fin (rows (π (π.symm b))).qLen) (jSel : Fin (rows (sel b')).qLen)
    (hjπ : jπ.val = j.val) (hjSel : jSel.val = j.val)
    (hb : okAt S f x (rows b).cache) (hqW : (rows b).qLen ≤ W)
    (hspec : ∀ i, (rows b).cache.len ≤ i → i < (rows b).cache.len + (rows b).qLen → (rows b).specStream i = x i)
    (hb' : okAt S f x (rows' b).cache) (hqW' : (rows' b).qLen ≤ W)
    (hspec' : ∀ i, (rows' b).cache.len ≤ i → i < (rows' b).cache.len + (rows' b).qLen → (rows' b).specStream i = x i)
    (hpos' : (rows' b).cache.len + j'.val = (rows b).cache.len + j.val)
    (ct cq : Rule) (E : Domain v) (hE : ∀ k u, (E k u).Nonempty)
    (D : Fin γ → PrefixKernel v)
    (drawTok : RVec v → U → Fin v) (acceptTest : RVec v → RVec v → Fin v → U → Bool)
    (philox : PhiloxPRNG U) (T : ℕ)
    (st st' : Fin B → SpecRowState v cap β) (hst : st' b = st b)
    (hlen : (st b).cache.len = (st b).pos) (hok : okAt S f (extTok hv (st b).toks) (st b).cache)
    (draftTok : Fin γ → (k : ℕ) → (Fin k → Fin v) → Fin v)
    (Q : σ → PrefixKernel v) (yes bonus : σ → Fin v → σ) (no : σ → Fin v → Fin v → σ)
    (hq : ∀ s k u, ProbVec v (Q s k u)) (K r k : ℕ) (s : σ) (u : Fin k → Fin v) (w : List (Fin v)) :
    let Z_seq := seqForwardLogits hv S P W f op init sinkTile remoteTile localTile headProj decodeLogits
    let pos := (rows b).cache.len + j.val + 1
    let seqRow : BatchRow (Fin v) β := ⟨serial S f x (rows b).cache j.val, 1, x, (rows b).rowSeed⟩
    let out := batchedSpecRun hv S P γ f Z_seq D ct cq E drawTok acceptTest philox B T st b
    let gres := greedySpecCycles hv S P γ f Z_seq draftTok T (⟨(st b).pos, (st b).toks⟩, (st b).cache)
    -- (1) Derived non-associative numerical batch, permutation, compaction, sibling, & query-width invariance
    (batchForwardLogits S P W op init sinkTile remoteTile localTile headProj decodeLogits B rows b j =
        Z_seq pos (fun i => x i.val) ∧
      batchForwardF S P W op init sinkTile remoteTile localTile headProj B rows b j =
        batchForwardF S P W op init sinkTile remoteTile localTile headProj 1 (fun _ => seqRow)
          ⟨0, Nat.zero_lt_one⟩ ⟨0, Nat.zero_lt_one⟩ ∧
      batchForwardF S P W op init sinkTile remoteTile localTile headProj B (rows ∘ π) (π.symm b) jπ =
        batchForwardF S P W op init sinkTile remoteTile localTile headProj B rows b j ∧
      batchForwardF S P W op init sinkTile remoteTile localTile headProj B' (rows ∘ sel) b' jSel =
        batchForwardF S P W op init sinkTile remoteTile localTile headProj B rows b j ∧
      batchForwardF S P W op init sinkTile remoteTile localTile headProj B rows' b j' =
        batchForwardF S P W op init sinkTile remoteTile localTile headProj B rows b j) ∧
    -- (2) Constructive deterministic Philox reproducibility across B>=1, B=1, permutation, compaction, & siblings
    (out = batchedSpecRun hv S P γ f Z_seq D ct cq E drawTok acceptTest philox 1 T (fun _ => st b) ⟨0, Nat.zero_lt_one⟩ ∧
      batchedSpecRun hv S P γ f Z_seq D ct cq E drawTok acceptTest philox B T (st ∘ π) (π.symm b) = out ∧
      batchedSpecRun hv S P γ f Z_seq D ct cq E drawTok acceptTest philox B' T (st ∘ sel) b' = out ∧
      batchedSpecRun hv S P γ f Z_seq D ct cq E drawTok acceptTest philox B T st' b = out ∧
      out.rowSeed = (st b).rowSeed ∧ out.cache.len = out.pos ∧ okAt S f (extTok hv out.toks) out.cache) ∧
    -- (3) Multi-token γ-draft greedy speculative-vs-sequential bit-exactness with cache preservation
    (∃ Em : ℕ, T ≤ Em ∧ Em ≤ T * (γ + 1) ∧
      gres.1 = ⟨(st b).pos + Em, greedyRollout hv Z_seq Em (st b).pos (st b).toks⟩ ∧
      gres.2.len = gres.1.1 ∧ okAt S f (extTok hv gres.1.2) gres.2) ∧
    -- (4) Ideal real-valued distributional exactness (TV = 0) on the derived verifier kernel
    stateTail (filtered ct E Z_seq) Q yes bonus no K r s k u w =
      targetTail (filtered ct E Z_seq) k u w := by
  dsimp only
  have hinv := derivedBatchInvariance hp f op init sinkTile remoteTile localTile headProj x B B' rows rows'
    π sel b b' hsel j j' jπ jSel hjπ hjSel hb hqW hspec hb' hqW' hspec' hpos'
  have hlog := derivedLogits_eq_seq hv hp f op init sinkTile remoteTile localTile headProj decodeLogits
    x B rows b j hb hqW hspec
  have hph := philoxSpecRolloutExact hv hp γ f
    (seqForwardLogits hv S P W f op init sinkTile remoteTile localTile headProj decodeLogits)
    D ct cq E drawTok acceptTest philox B B' T st st' π sel b b' hsel hst hlen hok
  have hgr := greedySpecCycles_eq_greedyRollout hv hp γ f
    (seqForwardLogits hv S P W f op init sinkTile remoteTile localTile headProj decodeLogits)
    draftTok T (st b).pos (st b).toks (st b).cache hlen hok
  have hdist := filtered_stateExact ct E
    (seqForwardLogits hv S P W f op init sinkTile remoteTile localTile headProj decodeLogits)
    Q yes bonus no hE hq K r s k u w
  exact ⟨⟨hlog, hinv.2.1, hinv.2.2.1, hinv.2.2.2.1, hinv.2.2.2.2⟩, hph, hgr, hdist⟩

/-- Temperature-scaled softmax probability distribution `softmax(z / τ)` on `Fin v`. -/
def tempSoftmax (τ : ℝ) (z : RVec v) : RVec v :=
  softmaxVec (fun i => z i / τ)

/-- For any positive vocabulary size `0 < v`, `tempSoftmax τ z` is a valid normalized `ProbVec`. -/
theorem tempSoftmaxProb (hv : 0 < v) (τ : ℝ) (z : RVec v) : ProbVec v (tempSoftmax τ z) := by
  have hZ : 0 < ∑ j : Fin v, Real.exp (z j / τ) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) ⟨⟨0, hv⟩, Finset.mem_univ _⟩
  refine ⟨fun i => div_nonneg (Real.exp_pos _).le hZ.le, ?_⟩
  change (∑ i : Fin v, Real.exp (z i / τ) / ∑ j : Fin v, Real.exp (z j / τ)) = 1
  rw [← Finset.sum_div, div_self hZ.ne']

/-- Exact identity `tv p q = 1 - overlap p q` for any two probability vectors `p, q : ProbVec v`. -/
theorem tv_eq_one_sub_overlap (p q : RVec v) (hp : ProbVec v p) (hq : ProbVec v q) :
    tv p q = 1 - overlap p q := by
  have hpt : ∀ i : Fin v, |p i - q i| = p i + q i - 2 * min (p i) (q i) := fun i => by
    rcases le_total (p i) (q i) with h | h
    · rw [abs_of_nonpos (by linarith), min_eq_left h]; ring
    · rw [abs_of_nonneg (by linarith), min_eq_right h]; ring
  unfold tv overlap
  have hsum : ∑ i : Fin v, |p i - q i| = 2 - 2 * ∑ i : Fin v, min (p i) (q i) := by
    calc ∑ i : Fin v, |p i - q i|
        = ∑ i : Fin v, (p i + q i - 2 * min (p i) (q i)) := Finset.sum_congr rfl fun i _ => hpt i
      _ = (∑ i, p i) + (∑ i, q i) - 2 * ∑ i, min (p i) (q i) := by
            rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
      _ = 2 - 2 * ∑ i : Fin v, min (p i) (q i) := by rw [hp.2, hq.2]; ring
  rw [hsum]; ring

private theorem tv_symm (p q : RVec v) : tv p q = tv q p := by
  unfold tv; congr 1
  exact Finset.sum_congr rfl fun i _ => abs_sub_comm (p i) (q i)

private theorem tv_triangle (p r q : RVec v) : tv p q ≤ tv p r + tv r q := by
  unfold tv
  have hsum : ∑ i : Fin v, |p i - q i| ≤ (∑ i, |p i - r i|) + ∑ i, |r i - q i| := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun i _ => abs_sub_le (p i) (r i) (q i)
  linarith

/-- Sharp speculative acceptance-rate drift bounds: verifier drift perturbs `overlap` by at most `tv p' p`,
and joint verifier+draft drift perturbs `overlap` by at most `tv p' p + tv q' q` (no factor-of-2 loss). -/
theorem overlapDriftBound (p p' q q' : RVec v)
    (hp : ProbVec v p) (hp' : ProbVec v p') (hq : ProbVec v q) (hq' : ProbVec v q') :
    |overlap p' q - overlap p q| ≤ tv p' p ∧
    |overlap p' q' - overlap p q| ≤ tv p' p + tv q' q := by
  have h1 : |overlap p' q - overlap p q| ≤ tv p' p := by
    have he1 := tv_eq_one_sub_overlap p' q hp' hq
    have he2 := tv_eq_one_sub_overlap p q hp hq
    have ht1 := tv_triangle p p' q
    have ht2 := tv_triangle p' p q
    rw [tv_symm p p'] at ht1
    rw [abs_le]; constructor <;> linarith
  have h2 : |overlap p' q' - overlap p' q| ≤ tv q' q := by
    have he1 := tv_eq_one_sub_overlap p' q' hp' hq'
    have he2 := tv_eq_one_sub_overlap p' q hp' hq
    have ht1 := tv_triangle p' q q'
    have ht2 := tv_triangle p' q' q
    rw [tv_symm q q'] at ht1
    rw [abs_le]; constructor <;> linarith
  refine ⟨h1, ?_⟩
  calc |overlap p' q' - overlap p q|
      = |(overlap p' q' - overlap p' q) + (overlap p' q - overlap p q)| := by ring_nf
    _ ≤ |overlap p' q' - overlap p' q| + |overlap p' q - overlap p q| := abs_add_le _ _
    _ ≤ tv q' q + tv p' p := add_le_add h2 h1
    _ = tv p' p + tv q' q := add_comm _ _

private theorem tv_eq_sum_pos (p q : RVec v) (hp : ProbVec v p) (hq : ProbVec v q) :
    let A := by classical exact Finset.univ.filter fun i : Fin v => p i ≤ q i
    tv p q = ∑ i ∈ A, (q i - p i) := by
  classical
  dsimp only
  set A := Finset.univ.filter fun i : Fin v => p i ≤ q i
  have hdiff0 : (∑ i ∈ A, (q i - p i)) + ∑ i ∈ Aᶜ, (q i - p i) = 0 := by
    rw [Finset.sum_add_sum_compl A (fun i => q i - p i), Finset.sum_sub_distrib, hq.2, hp.2, sub_self]
  have hneg : ∑ i ∈ Aᶜ, (p i - q i) = ∑ i ∈ A, (q i - p i) := by
    have h1 : ∑ i ∈ Aᶜ, (p i - q i) = - ∑ i ∈ Aᶜ, (q i - p i) := by
      rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun _ _ => by ring
    linarith
  have hA : ∑ i ∈ A, |p i - q i| = ∑ i ∈ A, (q i - p i) :=
    Finset.sum_congr rfl fun i hi => by
      have hle : p i ≤ q i := (Finset.mem_filter.mp hi).2
      rw [abs_of_nonpos (by linarith)]; ring
  have hAc : ∑ i ∈ Aᶜ, |p i - q i| = ∑ i ∈ Aᶜ, (p i - q i) :=
    Finset.sum_congr rfl fun i hi => by
      have hnot : ¬ p i ≤ q i := fun h => Finset.mem_compl.mp hi (Finset.mem_filter.mpr ⟨Finset.mem_univ i, h⟩)
      exact abs_of_nonneg (by linarith)
  unfold tv
  rw [← Finset.sum_add_sum_compl A (fun i => |p i - q i|), hA, hAc, hneg]; ring

private theorem exp_ratio_eq_tanh (x : ℝ) :
    (Real.exp (2 * x) - 1) / (Real.exp (2 * x) + 1) = Real.tanh x := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have he : Real.exp x ≠ 0 := (Real.exp_pos x).ne'
  have h2 : Real.exp (2 * x) = Real.exp x * Real.exp x := by rw [two_mul, Real.exp_add]
  have hneg : Real.exp (-x) = (Real.exp x)⁻¹ := Real.exp_neg x
  have hden1 : Real.exp x * Real.exp x + 1 ≠ 0 := by positivity
  have hden2 : (Real.exp x + (Real.exp x)⁻¹) / 2 ≠ 0 := by positivity
  rw [h2, hneg, div_eq_div_iff hden1 hden2]
  field_simp [he]

private theorem tanh_le_self {x : ℝ} (hx : 0 ≤ x) : Real.tanh x ≤ x := by
  let g : ℝ → ℝ := fun t => t * (Real.exp t + Real.exp (-t)) - (Real.exp t - Real.exp (-t))
  have hderiv : ∀ t : ℝ, HasDerivAt g (t * (Real.exp t - Real.exp (-t))) t := fun t => by
    have he1 : HasDerivAt Real.exp (Real.exp t) t := Real.hasDerivAt_exp t
    have he2 : HasDerivAt (fun s => Real.exp (-s)) (-Real.exp (-t)) t := by
      convert (hasDerivAt_neg t).exp using 1; ring
    have hsum : HasDerivAt (fun s => Real.exp s + Real.exp (-s)) (Real.exp t + -Real.exp (-t)) t :=
      he1.add he2
    have hdiff : HasDerivAt (fun s => Real.exp s - Real.exp (-s)) (Real.exp t - -Real.exp (-t)) t :=
      he1.sub he2
    have hmul : HasDerivAt (fun s => s * (Real.exp s + Real.exp (-s)))
        (1 * (Real.exp t + Real.exp (-t)) + t * (Real.exp t + -Real.exp (-t))) t :=
      (hasDerivAt_id t).mul hsum
    convert hmul.sub hdiff using 1; ring
  have hmono : MonotoneOn g (Set.Ici 0) :=
    monotoneOn_of_deriv_nonneg (convex_Ici 0)
      (fun t _ => (hderiv t).continuousAt.continuousWithinAt)
      (fun t _ => (hderiv t).differentiableAt.differentiableWithinAt)
      (fun t ht => by
        have ht0 : 0 ≤ t := Set.mem_Ici.mp (interior_subset ht)
        rw [(hderiv t).deriv]
        exact mul_nonneg ht0 (sub_nonneg.mpr (Real.exp_le_exp.mpr (by linarith))))
  have hg0 : g 0 = 0 := by simp [g]
  have hgx : 0 ≤ g x := by rw [← hg0]; exact hmono (Set.mem_Ici.mpr le_rfl) hx hx
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hcosh : 0 < (Real.exp x + Real.exp (-x)) / 2 := by positivity
  rw [div_le_iff₀ hcosh]
  dsimp only [g] at hgx; linarith

/-- Sharp single-step softmax TV bound under `ℓ_∞` logit perturbation `‖z' - z‖_∞ ≤ δ` at temperature `τ > 0`:
`tv (tempSoftmax τ z) (tempSoftmax τ z') ≤ (exp(δ/τ) - 1) / (exp(δ/τ) + 1) = tanh(δ / (2τ)) ≤ δ / (2τ)`. -/
theorem softmaxTVSharp (hv : 0 < v) {τ δ : ℝ} (hτ : 0 < τ) (hδ : 0 ≤ δ)
    (z z' : RVec v) (hinf : ∀ i : Fin v, |z' i - z i| ≤ δ) :
    tv (tempSoftmax τ z) (tempSoftmax τ z') ≤ (Real.exp (δ / τ) - 1) / (Real.exp (δ / τ) + 1) ∧
    (Real.exp (δ / τ) - 1) / (Real.exp (δ / τ) + 1) = Real.tanh (δ / (2 * τ)) ∧
    Real.tanh (δ / (2 * τ)) ≤ δ / (2 * τ) := by
  classical
  have htanhEq : (Real.exp (δ / τ) - 1) / (Real.exp (δ / τ) + 1) = Real.tanh (δ / (2 * τ)) := by
    have h2 : 2 * (δ / (2 * τ)) = δ / τ := by field_simp [hτ.ne']
    rw [← h2]; exact exp_ratio_eq_tanh (δ / (2 * τ))
  have htanhLe : Real.tanh (δ / (2 * τ)) ≤ δ / (2 * τ) :=
    tanh_le_self (div_nonneg hδ (by linarith))
  refine ⟨?_, htanhEq, htanhLe⟩
  set p := tempSoftmax τ z
  set q := tempSoftmax τ z'
  have hp : ProbVec v p := tempSoftmaxProb hv τ z
  have hq : ProbVec v q := tempSoftmaxProb hv τ z'
  set ε := δ / τ
  set t := Real.exp ε
  have hε : 0 ≤ ε := div_nonneg hδ hτ.le
  have ht_pos : 0 < t := Real.exp_pos ε
  have ht_ge1 : 1 ≤ t := Real.one_le_exp hε
  let u : Fin v → ℝ := fun i => (z' i - z i) / τ
  have hu_le : ∀ i : Fin v, Real.exp (u i) ≤ t := fun i => by
    apply Real.exp_le_exp.mpr
    exact div_le_div_of_nonneg_right ((abs_le.mp (hinf i)).2) hτ.le
  have hu_ge : ∀ i : Fin v, t⁻¹ ≤ Real.exp (u i) := fun i => by
    rw [← Real.exp_neg]
    apply Real.exp_le_exp.mpr
    have h1 : -δ ≤ z' i - z i := (abs_le.mp (hinf i)).1
    have h2 : -ε = (-δ) / τ := by dsimp only [ε]; ring
    rw [h2]; exact div_le_div_of_nonneg_right h1 hτ.le
  set Z := ∑ i : Fin v, Real.exp (z i / τ)
  have hZ_pos : 0 < Z := Finset.sum_pos (fun i _ => Real.exp_pos _) ⟨⟨0, hv⟩, Finset.mem_univ _⟩
  have hrew : ∀ i : Fin v, Real.exp (z' i / τ) / Z = p i * Real.exp (u i) := fun i => by
    have hadd : z' i / τ = z i / τ + u i := by dsimp only [u]; ring
    change Real.exp (z' i / τ) / Z = (Real.exp (z i / τ) / Z) * Real.exp (u i)
    rw [hadd, Real.exp_add, div_mul_eq_mul_div]
  have hq_form : ∀ i : Fin v, q i = (p i * Real.exp (u i)) / ∑ j : Fin v, p j * Real.exp (u j) := fun i => by
    change Real.exp (z' i / τ) / (∑ j : Fin v, Real.exp (z' j / τ)) = _
    have hden : (∑ j : Fin v, Real.exp (z' j / τ)) / Z = ∑ j : Fin v, p j * Real.exp (u j) := by
      rw [Finset.sum_div]; exact Finset.sum_congr rfl fun j _ => hrew j
    rw [← hrew i, ← hden, div_div_div_cancel_right₀ hZ_pos.ne']
  set A := Finset.univ.filter fun i : Fin v => p i ≤ q i
  set α := ∑ i ∈ A, p i
  have hα_nn : 0 ≤ α := Finset.sum_nonneg fun i _ => hp.1 i
  have hα_compl : ∑ i ∈ Aᶜ, p i = 1 - α := by
    have htot := Finset.sum_add_sum_compl A p
    rw [hp.2] at htot; linarith
  have hα_le1 : α ≤ 1 := by
    have : 0 ≤ ∑ i ∈ Aᶜ, p i := Finset.sum_nonneg fun i _ => hp.1 i
    linarith
  set NA := ∑ i ∈ A, p i * Real.exp (u i)
  set NB := ∑ i ∈ Aᶜ, p i * Real.exp (u i)
  have hNA_nn : 0 ≤ NA := Finset.sum_nonneg fun i _ => mul_nonneg (hp.1 i) (Real.exp_pos _).le
  have hNA_le : NA ≤ α * t := by
    calc NA = ∑ i ∈ A, p i * Real.exp (u i) := rfl
      _ ≤ ∑ i ∈ A, p i * t := Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hu_le i) (hp.1 i)
      _ = α * t := by rw [← Finset.sum_mul]
  have hNB_ge : (1 - α) * t⁻¹ ≤ NB := by
    calc (1 - α) * t⁻¹ = (∑ i ∈ Aᶜ, p i) * t⁻¹ := by rw [hα_compl]
      _ = ∑ i ∈ Aᶜ, p i * t⁻¹ := Finset.sum_mul _ _ _
      _ ≤ ∑ i ∈ Aᶜ, p i * Real.exp (u i) :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hu_ge i) (hp.1 i)
  have hsum_pos : 0 < NA + NB := by
    have hsum_eq : NA + NB = ∑ j : Fin v, p j * Real.exp (u j) := Finset.sum_add_sum_compl A _
    rw [hsum_eq]
    have hZ'_pos : 0 < ∑ j : Fin v, Real.exp (z' j / τ) :=
      Finset.sum_pos (fun j _ => Real.exp_pos _) ⟨⟨0, hv⟩, Finset.mem_univ _⟩
    have hden : (∑ j : Fin v, Real.exp (z' j / τ)) / Z = ∑ j : Fin v, p j * Real.exp (u j) := by
      rw [Finset.sum_div]; exact Finset.sum_congr rfl fun j _ => hrew j
    rw [← hden]; exact div_pos hZ'_pos hZ_pos
  have hD_pos : 0 < α * t ^ 2 + (1 - α) := by
    have h1 : 0 < t ^ 2 := sq_pos_of_pos ht_pos
    by_cases h0 : α = 0
    · rw [h0]; linarith
    · have hα_pos : 0 < α := lt_of_le_of_ne hα_nn (Ne.symm h0)
      nlinarith
  have htv_eq : tv p q = NA / (NA + NB) - α := by
    rw [tv_eq_sum_pos p q hp hq, Finset.sum_sub_distrib]
    congr 1
    calc ∑ i ∈ A, q i = ∑ i ∈ A, (p i * Real.exp (u i)) / (NA + NB) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [hq_form i, Finset.sum_add_sum_compl A (fun j => p j * Real.exp (u j))]
      _ = NA / (NA + NB) := by rw [← Finset.sum_div]
  have hstep1 : NA / (NA + NB) ≤ (α * t ^ 2) / (α * t ^ 2 + (1 - α)) := by
    rw [div_le_div_iff₀ hsum_pos hD_pos]
    have hcross : NA * ((1 - α) * t⁻¹) ≤ (α * t) * NB := by
      have h1 : NA * ((1 - α) * t⁻¹) ≤ (α * t) * ((1 - α) * t⁻¹) :=
        mul_le_mul_of_nonneg_right hNA_le (mul_nonneg (by linarith) (inv_nonneg.mpr ht_pos.le))
      have h2 : (α * t) * ((1 - α) * t⁻¹) ≤ (α * t) * NB :=
        mul_le_mul_of_nonneg_left hNB_ge (mul_nonneg hα_nn ht_pos.le)
      exact h1.trans h2
    have hmul := mul_le_mul_of_nonneg_right hcross ht_pos.le
    have hsimp1 : NA * ((1 - α) * t⁻¹) * t = NA * (1 - α) := by field_simp [ht_pos.ne']
    have hsimp2 : (α * t) * NB * t = α * t ^ 2 * NB := by ring
    rw [hsimp1, hsimp2] at hmul
    nlinarith
  have hstep2 : (α * t ^ 2) / (α * t ^ 2 + (1 - α)) - α ≤ (t - 1) / (t + 1) := by
    have hdiff : (α * t ^ 2) / (α * t ^ 2 + (1 - α)) - α =
        α * (1 - α) * (t ^ 2 - 1) / (α * t ^ 2 + (1 - α)) := by
      field_simp [hD_pos.ne']; ring
    rw [hdiff, div_le_div_iff₀ hD_pos (by linarith : 0 < t + 1)]
    have hid : (t - 1) * (α * t ^ 2 + (1 - α)) - α * (1 - α) * (t ^ 2 - 1) * (t + 1) =
        (t - 1) * (α * t - (1 - α)) ^ 2 := by ring
    have hnn : 0 ≤ (t - 1) * (α * t - (1 - α)) ^ 2 := mul_nonneg (by linarith) (sq_nonneg _)
    linarith
  linarith

/-- Exact 2-token attainment witness for `softmaxTVSharp`: for EVERY `δ ≥ 0` and `τ > 0`, the opposite-sign
perturbation `z = ![-(δ/2), δ/2]`, `z' = ![δ/2, -(δ/2)]` satisfies `‖z' - z‖_∞ = δ` and attains
`tv (tempSoftmax τ z) (tempSoftmax τ z') = (exp(δ/τ) - 1) / (exp(δ/τ) + 1) = tanh(δ / (2τ))` with equality. -/
theorem softmaxTVAttained {τ δ : ℝ} (hτ : 0 < τ) (hδ : 0 ≤ δ) :
    let z : RVec 2 := ![-(δ / 2), δ / 2]
    let z' : RVec 2 := ![δ / 2, -(δ / 2)]
    (∀ i : Fin 2, |z' i - z i| = δ) ∧
    tv (tempSoftmax τ z) (tempSoftmax τ z') = Real.tanh (δ / (2 * τ)) := by
  dsimp only
  refine ⟨fun i => ?_, ?_⟩
  · fin_cases i
    · change |δ / 2 - -(δ / 2)| = δ
      have h1 : δ / 2 - -(δ / 2) = δ := by ring
      rw [h1, abs_of_nonneg hδ]
    · change |-(δ / 2) - δ / 2| = δ
      have h1 : -(δ / 2) - δ / 2 = -δ := by ring
      rw [h1, abs_neg, abs_of_nonneg hδ]
  · set x := δ / (2 * τ)
    have hx : 0 ≤ x := div_nonneg hδ (by linarith)
    have hx1 : (-(δ / 2)) / τ = -x := by dsimp only [x]; ring
    have hx2 : (δ / 2) / τ = x := by dsimp only [x]; ring
    have hsum_pos : 0 < Real.exp x + Real.exp (-x) := by positivity
    have hdiff_nn : 0 ≤ Real.exp x - Real.exp (-x) :=
      sub_nonneg.mpr (Real.exp_le_exp.mpr (by linarith))
    unfold tv tempSoftmax softmaxVec
    rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, hx1, hx2]
    have hcomm : Real.exp (-x) + Real.exp x = Real.exp x + Real.exp (-x) := add_comm _ _
    rw [hcomm, ← sub_div, ← sub_div, abs_div, abs_div, abs_of_pos hsum_pos]
    have hneg : Real.exp (-x) - Real.exp x = -(Real.exp x - Real.exp (-x)) := by ring
    rw [hneg, abs_neg, abs_of_nonneg hdiff_nn, Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
    field_simp [hsum_pos.ne']; ring

/-- Fixed-horizon `H`-step word probability under prefix kernel `P` starting from `(k, u)`. -/
def wordProb (P : PrefixKernel v) : (H k : ℕ) → (Fin k → Fin v) → (Fin H → Fin v) → ℝ
  | 0, _, _, _ => 1
  | H + 1, k, u, w => P k u (w 0) * wordProb P H (k + 1) (Fin.snoc u (w 0)) (fun j => w j.succ)

/-- Exact identity bridging `wordProb P H k u w` with `targetTail P k u (List.ofFn w)`. -/
theorem wordProb_eq_targetTail (P : PrefixKernel v) (H k : ℕ) (u : Fin k → Fin v) (w : Fin H → Fin v) :
    wordProb P H k u w = targetTail P k u (List.ofFn w) := by
  induction H generalizing k with
  | zero => simp [wordProb, targetTail]
  | succ H ih =>
    rw [List.ofFn_succ, targetTail, wordProb, ih]

private theorem wordProb_nonneg (P : PrefixKernel v) (hp : ∀ k u, ProbVec v (P k u))
    (H k : ℕ) (u : Fin k → Fin v) (w : Fin H → Fin v) :
    0 ≤ wordProb P H k u w := by
  induction H generalizing k with
  | zero => exact zero_le_one
  | succ H ih => exact mul_nonneg ((hp k u).1 (w 0)) (ih (k + 1) (Fin.snoc u (w 0)) (fun j => w j.succ))

private theorem sum_wordProb (P : PrefixKernel v) (hp : ∀ k u, ProbVec v (P k u))
    (H k : ℕ) (u : Fin k → Fin v) :
    ∑ w : Fin H → Fin v, wordProb P H k u w = 1 := by
  induction H generalizing k with
  | zero => simp [wordProb]
  | succ H ih =>
    have heq := Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (H + 1) => Fin v))
      (fun w => wordProb P (H + 1) k u w)
    rw [← heq, Fintype.sum_prod_type]
    have hinner : ∀ i : Fin v,
        ∑ w' : Fin H → Fin v, wordProb P (H + 1) k u (Fin.consEquiv (fun _ => Fin v) (i, w')) = P k u i := fun i => by
      have hterm : ∀ w' : Fin H → Fin v,
          wordProb P (H + 1) k u (Fin.consEquiv (fun _ => Fin v) (i, w')) =
            P k u i * wordProb P H (k + 1) (Fin.snoc u i) w' := fun w' => by
        simp [wordProb, Fin.consEquiv]
      simp_rw [hterm, ← Finset.mul_sum, ih (k + 1) (Fin.snoc u i), mul_one]
    simp_rw [hinner]
    exact (hp k u).2

/-- `H`-step trajectory total variation distance between two prefix kernels `P` and `P'` from prefix `(k, u)`. -/
def trajTV (P P' : PrefixKernel v) (H k : ℕ) (u : Fin k → Fin v) : ℝ :=
  (∑ w : Fin H → Fin v, |wordProb P H k u w - wordProb P' H k u w|) / 2

/-- Subadditive `H`-step trajectory TV bound: if every single-step kernel drift satisfies `tv (P k' u') (P' k' u') ≤ η`,
then the `H`-step trajectory TV distance is at most `H * η`. -/
theorem horizonTVBound (P P' : PrefixKernel v)
    (hp : ∀ k u, ProbVec v (P k u)) (hp' : ∀ k u, ProbVec v (P' k u))
    {η : ℝ} (hstep : ∀ k u, tv (P k u) (P' k u) ≤ η)
    (H k : ℕ) (u : Fin k → Fin v) :
    trajTV P P' H k u ≤ (H : ℝ) * η := by
  induction H generalizing k with
  | zero =>
    unfold trajTV wordProb
    simp
  | succ H ih =>
    unfold trajTV
    have heq := Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (H + 1) => Fin v))
      (fun w => |wordProb P (H + 1) k u w - wordProb P' (H + 1) k u w|)
    rw [← heq, Fintype.sum_prod_type]
    have hbd : ∀ i : Fin v,
        ∑ w' : Fin H → Fin v,
          |wordProb P (H + 1) k u (Fin.consEquiv (fun _ => Fin v) (i, w')) -
            wordProb P' (H + 1) k u (Fin.consEquiv (fun _ => Fin v) (i, w'))| ≤
          |P k u i - P' k u i| + P' k u i * (2 * ((H : ℝ) * η)) := fun i => by
      have hterm : ∀ w' : Fin H → Fin v,
          |wordProb P (H + 1) k u (Fin.consEquiv (fun _ => Fin v) (i, w')) -
            wordProb P' (H + 1) k u (Fin.consEquiv (fun _ => Fin v) (i, w'))| ≤
          |P k u i - P' k u i| * wordProb P H (k + 1) (Fin.snoc u i) w' +
          P' k u i * |wordProb P H (k + 1) (Fin.snoc u i) w' - wordProb P' H (k + 1) (Fin.snoc u i) w'| := fun w' => by
        simp only [wordProb, Fin.consEquiv, Equiv.coe_fn_mk, Fin.cons_zero, Fin.cons_succ]
        have hsplit : P k u i * wordProb P H (k + 1) (Fin.snoc u i) w' -
            P' k u i * wordProb P' H (k + 1) (Fin.snoc u i) w' =
            (P k u i - P' k u i) * wordProb P H (k + 1) (Fin.snoc u i) w' +
            P' k u i * (wordProb P H (k + 1) (Fin.snoc u i) w' - wordProb P' H (k + 1) (Fin.snoc u i) w') := by ring
        rw [hsplit]
        calc |(P k u i - P' k u i) * wordProb P H (k + 1) (Fin.snoc u i) w' +
              P' k u i * (wordProb P H (k + 1) (Fin.snoc u i) w' - wordProb P' H (k + 1) (Fin.snoc u i) w')|
            ≤ |(P k u i - P' k u i) * wordProb P H (k + 1) (Fin.snoc u i) w'| +
              |P' k u i * (wordProb P H (k + 1) (Fin.snoc u i) w' - wordProb P' H (k + 1) (Fin.snoc u i) w')| :=
                abs_add_le _ _
          _ = |P k u i - P' k u i| * wordProb P H (k + 1) (Fin.snoc u i) w' +
              P' k u i * |wordProb P H (k + 1) (Fin.snoc u i) w' - wordProb P' H (k + 1) (Fin.snoc u i) w'| := by
                rw [abs_mul, abs_mul, abs_of_nonneg (wordProb_nonneg P hp H (k + 1) (Fin.snoc u i) w'),
                    abs_of_nonneg ((hp' k u).1 i)]
      have hih : ∑ w' : Fin H → Fin v,
          |wordProb P H (k + 1) (Fin.snoc u i) w' - wordProb P' H (k + 1) (Fin.snoc u i) w'| ≤
          2 * ((H : ℝ) * η) := by
        have h1 := ih (k + 1) (Fin.snoc u i)
        unfold trajTV at h1; linarith
      calc ∑ w' : Fin H → Fin v,
            |wordProb P (H + 1) k u (Fin.consEquiv (fun _ => Fin v) (i, w')) -
              wordProb P' (H + 1) k u (Fin.consEquiv (fun _ => Fin v) (i, w'))|
          ≤ ∑ w' : Fin H → Fin v,
              (|P k u i - P' k u i| * wordProb P H (k + 1) (Fin.snoc u i) w' +
               P' k u i * |wordProb P H (k + 1) (Fin.snoc u i) w' - wordProb P' H (k + 1) (Fin.snoc u i) w'|) :=
            Finset.sum_le_sum fun w' _ => hterm w'
        _ = |P k u i - P' k u i| * (∑ w', wordProb P H (k + 1) (Fin.snoc u i) w') +
            P' k u i * ∑ w', |wordProb P H (k + 1) (Fin.snoc u i) w' - wordProb P' H (k + 1) (Fin.snoc u i) w'| := by
            rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
        _ ≤ |P k u i - P' k u i| * 1 + P' k u i * (2 * ((H : ℝ) * η)) := by
            rw [sum_wordProb P hp H (k + 1) (Fin.snoc u i)]
            exact add_le_add le_rfl (mul_le_mul_of_nonneg_left hih ((hp' k u).1 i))
        _ = |P k u i - P' k u i| + P' k u i * (2 * ((H : ℝ) * η)) := by ring
    have htot : ∑ i : Fin v, ∑ w' : Fin H → Fin v,
        |wordProb P (H + 1) k u (Fin.consEquiv (fun _ => Fin v) (i, w')) -
          wordProb P' (H + 1) k u (Fin.consEquiv (fun _ => Fin v) (i, w'))| ≤
        2 * η + 2 * ((H : ℝ) * η) := by
      have hs1 : ∑ i : Fin v, |P k u i - P' k u i| ≤ 2 * η := by
        have h1 := hstep k u; unfold tv at h1; linarith
      calc ∑ i : Fin v, ∑ w' : Fin H → Fin v,
            |wordProb P (H + 1) k u (Fin.consEquiv (fun _ => Fin v) (i, w')) -
              wordProb P' (H + 1) k u (Fin.consEquiv (fun _ => Fin v) (i, w'))|
          ≤ ∑ i : Fin v, (|P k u i - P' k u i| + P' k u i * (2 * ((H : ℝ) * η))) :=
            Finset.sum_le_sum fun i _ => hbd i
        _ = (∑ i, |P k u i - P' k u i|) + (∑ i, P' k u i) * (2 * ((H : ℝ) * η)) := by
            rw [Finset.sum_add_distrib, ← Finset.sum_mul]
        _ ≤ 2 * η + 1 * (2 * ((H : ℝ) * η)) := by rw [(hp' k u).2]; linarith
        _ = 2 * η + 2 * ((H : ℝ) * η) := by ring
    push_cast; linarith

/-- Greedy argmax non-flip stability under `‖z' - z‖_∞ ≤ δ`: if `istar` beats every other logit by strictly more
than `2 * δ`, then `z'` keeps `istar` strictly ahead of every other token and `greedyArgmax hv z' = greedyArgmax hv z`. -/
theorem greedyMarginStable (hv : 0 < v) {δ : ℝ} (hδ : 0 ≤ δ) (z z' : RVec v)
    (hinf : ∀ i : Fin v, |z' i - z i| ≤ δ) (istar : Fin v)
    (hmargin : ∀ j : Fin v, j ≠ istar → z j + 2 * δ < z istar) :
    (∀ j : Fin v, j ≠ istar → z' j < z' istar) ∧
    greedyArgmax hv z' = istar ∧ greedyArgmax hv z = istar := by
  have hstrict' : ∀ j : Fin v, j ≠ istar → z' j < z' istar := fun j hj => by
    have h1 := (abs_le.mp (hinf j)).2
    have h2 := (abs_le.mp (hinf istar)).1
    have h3 := hmargin j hj
    linarith
  have hstrict : ∀ j : Fin v, j ≠ istar → z j < z istar := fun j hj => by
    have h3 := hmargin j hj; linarith
  have htop' : ∀ j : Fin v, ¬ ahead z' j istar := fun j => by
    by_cases hj : j = istar
    · subst hj; exact aheadIrrefl z' j
    · unfold ahead; intro h; rcases h with hlt | ⟨heq, _⟩
      · exact (hstrict' j hj).not_gt hlt
      · exact (hstrict' j hj).ne heq.symm
  have htop : ∀ j : Fin v, ¬ ahead z j istar := fun j => by
    by_cases hj : j = istar
    · subst hj; exact aheadIrrefl z j
    · unfold ahead; intro h; rcases h with hlt | ⟨heq, _⟩
      · exact (hstrict j hj).not_gt hlt
      · exact (hstrict j hj).ne heq.symm
  exact ⟨hstrict', (greedyArgmax_unique hv z' htop').symm, (greedyArgmax_unique hv z htop).symm⟩

/-- Strict sharpness of the `2 * δ` greedy margin: for every `δ > 0`,
(1) at exact margin `= 2 * δ`, a `‖z' - z‖_∞ = δ` perturbation creates a tie that flips `greedyArgmax`; and
(2) for EVERY margin `0 < m < 2 * δ`, a `‖z' - z‖_∞ = δ` perturbation strictly reverses the top logit (`z' 1 < z' 0`
while `z 0 < z 1`), flipping argmax independent of tie-breaking. -/
theorem greedyMarginSharp {δ : ℝ} (hδ : 0 < δ) :
    (let z : RVec 2 := ![0, 2 * δ]
     let z' : RVec 2 := ![δ, δ]
     (∀ i : Fin 2, |z' i - z i| = δ) ∧
     greedyArgmax (by decide : 0 < 2) z = 1 ∧
     greedyArgmax (by decide : 0 < 2) z' = 0) ∧
    (∀ m : ℝ, 0 < m → m < 2 * δ →
      let z : RVec 2 := ![0, m]
      let z' : RVec 2 := ![δ, m - δ]
      (∀ i : Fin 2, |z' i - z i| = δ) ∧ z 0 < z 1 ∧ z' 1 < z' 0) := by
  refine ⟨?_, ?_⟩
  · dsimp only
    refine ⟨fun i => ?_, ?_, ?_⟩
    · fin_cases i
      · change |δ - 0| = δ; rw [sub_zero, abs_of_pos hδ]
      · change |δ - 2 * δ| = δ
        have h1 : δ - 2 * δ = -δ := by ring
        rw [h1, abs_neg, abs_of_pos hδ]
    · symm; apply greedyArgmax_unique
      intro j; fin_cases j
      · unfold ahead; push Not
        exact ⟨by change (0 : ℝ) ≤ 2 * δ; linarith, fun h => by change (2 * δ : ℝ) = 0 at h; linarith⟩
      · exact aheadIrrefl _ _
    · symm; apply greedyArgmax_unique
      intro j; fin_cases j
      · exact aheadIrrefl _ _
      · unfold ahead; push Not
        exact ⟨le_rfl, fun _ => by decide⟩
  · intro m hm hlt; dsimp only
    refine ⟨fun i => ?_, ?_, ?_⟩
    · fin_cases i
      · change |δ - 0| = δ; rw [sub_zero, abs_of_pos hδ]
      · change |(m - δ) - m| = δ
        have h1 : (m - δ) - m = -δ := by ring
        rw [h1, abs_neg, abs_of_pos hδ]
    · change (0 : ℝ) < m; exact hm
    · change m - δ < δ; linarith

/-- Hard-filter discontinuity witness: for EVERY `δ > 0`, a `‖z' - z‖_∞ = δ` logit perturbation flips top-1
filtered support from `{1}` to `{0}`, driving `tv (filteredDist c1 univ z) (filteredDist c1 univ z') = 1`
(showing why `batchDriftSpecBound`'s continuous `tanh(δ / (2τ))` bound applies strictly to unfiltered
`tempSoftmax` and why hard `top_k`/`top_p` sampling requires exact batch invariance `batchInvariantSpecExact`). -/
theorem hardFilterDriftCounterexample {δ : ℝ} (hδ : 0 < δ) :
    let c1 : Rule := ⟨1, 0, 1, le_rfl, zero_le_one, zero_lt_one, le_rfl⟩
    let z : RVec 2 := ![0, δ]
    let z' : RVec 2 := ![δ, 0]
    (∀ i : Fin 2, |z' i - z i| = δ) ∧
    tv (filteredDist c1 Finset.univ z) (filteredDist c1 Finset.univ z') = 1 := by
  classical
  dsimp only
  set c1 : Rule := ⟨1, 0, 1, le_rfl, zero_le_one, zero_lt_one, le_rfl⟩
  set z : RVec 2 := ![0, δ]
  set z' : RVec 2 := ![δ, 0]
  have hinf : ∀ i : Fin 2, |z' i - z i| = δ := fun i => by
    fin_cases i
    · change |δ - 0| = δ; rw [sub_zero, abs_of_pos hδ]
    · change |0 - δ| = δ; rw [zero_sub, abs_neg, abs_of_pos hδ]
  have h0not : (0 : Fin 2) ∉ kept c1 Finset.univ z := by
    intro hmem
    have hk := (Finset.mem_filter.mp (Finset.mem_filter.mp hmem).1).2.1
    rcases hk with h0 | hlt
    · exact Nat.one_ne_zero h0
    · have h1in : (1 : Fin 2) ∈ Finset.univ.filter (fun j => ahead z j 0) :=
        Finset.mem_filter.mpr ⟨Finset.mem_univ _, Or.inl hδ⟩
      have hpos : 1 ≤ (Finset.univ.filter (fun j => ahead z j 0)).card :=
        Finset.one_le_card.mpr ⟨1, h1in⟩
      exact (Nat.not_lt_of_ge hpos) hlt
  have h1not : (1 : Fin 2) ∉ kept c1 Finset.univ z' := by
    intro hmem
    have hk := (Finset.mem_filter.mp (Finset.mem_filter.mp hmem).1).2.1
    rcases hk with h0 | hlt
    · exact Nat.one_ne_zero h0
    · have h0in : (0 : Fin 2) ∈ Finset.univ.filter (fun j => ahead z' j 1) :=
        Finset.mem_filter.mpr ⟨Finset.mem_univ _, Or.inl hδ⟩
      have hpos : 1 ≤ (Finset.univ.filter (fun j => ahead z' j 1)).card :=
        Finset.one_le_card.mpr ⟨0, h0in⟩
      exact (Nat.not_lt_of_ge hpos) hlt
  have hkz : kept c1 Finset.univ z = {1} := by
    obtain ⟨w, hw⟩ := keptNonempty c1 Finset.univ ⟨0, Finset.mem_univ _⟩ z
    have h1mem : (1 : Fin 2) ∈ kept c1 Finset.univ z := by
      fin_cases w
      · exact False.elim (h0not hw)
      · exact hw
    refine Finset.eq_singleton_iff_unique_mem.mpr ⟨h1mem, fun x hx => ?_⟩
    fin_cases x
    · exact False.elim (h0not hx)
    · rfl
  have hkz' : kept c1 Finset.univ z' = {0} := by
    obtain ⟨w, hw⟩ := keptNonempty c1 Finset.univ ⟨0, Finset.mem_univ _⟩ z'
    have h0mem : (0 : Fin 2) ∈ kept c1 Finset.univ z' := by
      fin_cases w
      · exact hw
      · exact False.elim (h1not hw)
    refine Finset.eq_singleton_iff_unique_mem.mpr ⟨h0mem, fun x hx => ?_⟩
    fin_cases x
    · rfl
    · exact False.elim (h1not hx)
  refine ⟨hinf, ?_⟩
  have hposZ : 0 < softmaxVec z 1 :=
    div_pos (Real.exp_pos _) (Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨0, Finset.mem_univ _⟩)
  have hposZ' : 0 < softmaxVec z' 0 :=
    div_pos (Real.exp_pos _) (Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨0, Finset.mem_univ _⟩)
  unfold tv filteredDist sliced restrictRow
  rw [hkz, hkz', Fin.sum_univ_two]
  simp only [Finset.mem_singleton, Fin.isValue, Fin.zero_eq_one_iff, Fin.one_eq_zero_iff,
    ite_true, Finset.sum_singleton, div_self hposZ.ne', div_self hposZ'.ne']
  norm_num

/-- Master Fast Non-Batch-Invariant cuBLAS Drift Theorem (`batchDriftSpecBound`):
when a prefix-dependent non-batch-invariant verifier kernel `Z'` drifts from sequential logits `Z` by
`‖Z' - Z‖_∞ ≤ δ` at temperature `τ > 0` (`δ ≥ 0`), under ANY adaptive stateful proposal `Q`:
1. Single-step unfiltered `tempSoftmax τ` TV is at most `tanh(δ / (2τ)) ≤ δ / (2τ)`;
2. `H`-step speculative-vs-sequential trajectory TV is at most `H * tanh(δ / (2τ)) ≤ H * (δ / (2τ))`
   (under fixed prefix kernel `Z'`, speculative rejection adds zero extra TV amplification);
3. Pointwise speculative acceptance-rate overlap at matched `(s', k', u')` drifts by at most `tanh(δ / (2τ))`;
4. Greedy argmax is unchanged at every step whose top-2 logit margin strictly exceeds `2 * δ`.
(Qualifications: (a) applies strictly to unfiltered `tempSoftmax` — hard `top_k`/`top_p` boundaries can jump to
`TV = 1` as proven by `hardFilterDriftCounterexample`; (b) assumes `Z'` is a prefix kernel independent of the draft
token — draft-dependent cuBLAS perturbations can exceed `tanh(δ/(2τ))` via rejection reweighting; (c) overlap drift
is pointwise at identical `(s', k', u')`, not conditioned across diverging survival histories.) -/
theorem batchDriftSpecBound {σ : Type}
    (hv : 0 < v) {τ δ : ℝ} (hτ : 0 < τ) (hδ : 0 ≤ δ)
    (Z Z' : PrefixKernel v)
    (hinf : ∀ k u i, |Z' k u i - Z k u i| ≤ δ)
    (Q : σ → PrefixKernel v)
    (yes bonus : σ → Fin v → σ) (no : σ → Fin v → Fin v → σ)
    (hq : ∀ s k u, ProbVec v (Q s k u))
    (K r H k : ℕ) (s : σ) (u : Fin k → Fin v) :
    let P : PrefixKernel v := fun k' u' => tempSoftmax τ (Z k' u')
    let P' : PrefixKernel v := fun k' u' => tempSoftmax τ (Z' k' u')
    (∀ k' u', tv (P k' u') (P' k' u') ≤ Real.tanh (δ / (2 * τ)) ∧ Real.tanh (δ / (2 * τ)) ≤ δ / (2 * τ)) ∧
    ((∑ w : Fin H → Fin v, |stateTail P' Q yes bonus no K r s k u (List.ofFn w) -
        targetTail P k u (List.ofFn w)|) / 2 ≤ (H : ℝ) * Real.tanh (δ / (2 * τ)) ∧
      (H : ℝ) * Real.tanh (δ / (2 * τ)) ≤ (H : ℝ) * (δ / (2 * τ))) ∧
    (∀ s' k' u', |overlap (P' k' u') (Q s' k' u') - overlap (P k' u') (Q s' k' u')| ≤
      Real.tanh (δ / (2 * τ))) ∧
    (∀ k' u' (istar : Fin v), (∀ j : Fin v, j ≠ istar → Z k' u' j + 2 * δ < Z k' u' istar) →
      greedyArgmax hv (Z' k' u') = greedyArgmax hv (Z k' u')) := by
  dsimp only
  set P : PrefixKernel v := fun k' u' => tempSoftmax τ (Z k' u')
  set P' : PrefixKernel v := fun k' u' => tempSoftmax τ (Z' k' u')
  have hP : ∀ k' u', ProbVec v (P k' u') := fun k' u' => tempSoftmaxProb hv τ (Z k' u')
  have hP' : ∀ k' u', ProbVec v (P' k' u') := fun k' u' => tempSoftmaxProb hv τ (Z' k' u')
  have hstep : ∀ k' u', tv (P k' u') (P' k' u') ≤ Real.tanh (δ / (2 * τ)) := fun k' u' => by
    have hs := softmaxTVSharp hv hτ hδ (Z k' u') (Z' k' u') (hinf k' u')
    rw [← hs.2.1]; exact hs.1
  have htanhLe : Real.tanh (δ / (2 * τ)) ≤ δ / (2 * τ) :=
    tanh_le_self (div_nonneg hδ (by linarith))
  refine ⟨fun k' u' => ⟨hstep k' u', htanhLe⟩, ⟨?_, mul_le_mul_of_nonneg_left htanhLe (Nat.cast_nonneg H)⟩,
    fun s' k' u' => ?_, fun k' u' istar hm => ?_⟩
  · have htraj := horizonTVBound P P' hP hP' hstep H k u
    have hrew : (∑ w : Fin H → Fin v, |stateTail P' Q yes bonus no K r s k u (List.ofFn w) -
        targetTail P k u (List.ofFn w)|) / 2 = trajTV P P' H k u := by
      unfold trajTV; congr 1
      refine Finset.sum_congr rfl fun w _ => ?_
      rw [stateExact P' Q yes bonus no hP' hq K r s k u (List.ofFn w),
          ← wordProb_eq_targetTail P' H k u w, ← wordProb_eq_targetTail P H k u w, abs_sub_comm]
    rw [hrew]; exact htraj
  · have hod := (overlapDriftBound (P k' u') (P' k' u') (Q s' k' u') (Q s' k' u')
      (hP k' u') (hP' k' u') (hq s' k' u') (hq s' k' u')).1
    rw [tv_symm] at hod
    exact hod.trans (hstep k' u')
  · have hgm := greedyMarginStable hv hδ (Z k' u') (Z' k' u') (hinf k' u') istar hm
    rw [hgm.2.1, hgm.2.2]

end BatchInvariance

end

end Chord.V80.NativeMTPKernel
