-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.UniversalHubCalibrationV80
import Chord.Qwen4MoE35BTo12BTransportV80

/-!
# Module 70. Autoregressive termination stability

Scope (#444). Exact real arithmetic on executable Hub logits. Read charges are hypotheses
on the EX06 path. A radius exceeding a gap loses a certificate. Failure requires an
actual overtaking competitor (or a winning tie). Cycles are conditional on teacher
margins. A swap obstruction concerns exact replay, not every possible early stop.
The horizon transition is for the Pinsker bound. KL alone cannot certify logit margins.
The role effort curve and normalized KL objective are explicit assumptions.

The canonical spike test changes only output bias. For all-time examples we also
zero the vocabulary readout including tied embeddings and set fixed biases. Their
period is one. No claim of empirical causation, checkpoint accuracy or GPU performance.
-/

namespace Chord.V80.AutoregressiveTerminationStability

noncomputable section
open Finset Real ParetoHub ExecutableHub AttentionAccuracyAndScalingLaw
open RetrievalBudgetAndTailCert UniversalHubCalibration
open Chord.V73.UnifiedRep Chord.V73.GroupedPaged.Subquadratic
open Chord.V67 Chord.V70 DecodeRegimeOptimization NativeMTPKernel
open PromptSubcircuitAndMTP renaming tv → TV

variable {v : ℕ} {H : HubSpec} {P : AttentionHubProfile H}
  {T S : HubModel H} {c : Context H.vocab} {t : ℕ}

/-! ## Margins and read charges -/

/-- Weak logit gap against every competitor. -/
def margin70 (z : RVec v) (a : Fin v) (γ : ℝ) : Prop :=
  ∀ j, j ≠ a → z j + γ ≤ z a

/-- Strict logit gap against every competitor. -/
def strictMargin70 (z : RVec v) (a : Fin v) (γ : ℝ) : Prop :=
  ∀ j, j ≠ a → z j + γ < z a

private theorem wins70 (hv : 0 < v) {z : RVec v} {a : Fin v}
    (h : ∀ j, j ≠ a → z j < z a) : greedyArgmax hv z = a := by
  by_contra ne
  exact (h _ ne).not_ge ((greedyArgmax_spec hv z).2 a)

theorem marginSurvival70 (hv : 0 < v) {z y : RVec v} {a : Fin v} {γ R : ℝ}
    (b : ∀ i j, (y j - z j) - (y i - z i) ≤ R)
    (h : margin70 z a γ ∧ R < γ ∨ strictMargin70 z a γ ∧ R ≤ γ) :
    greedyArgmax hv y = a ∧ margin70 y a (γ - R) := by
  constructor
  · apply wins70
    intro j ne
    rcases h with ⟨m,r⟩ | ⟨m,r⟩ <;> linarith only [m j ne, r, b a j]
  · intro j ne
    rcases h with ⟨m,_⟩ | ⟨m,_⟩ <;> linarith only [m j ne, b a j]

theorem linfSurvival70 (hv : 0 < v) {z y : RVec v} {a : Fin v} {γ δ : ℝ}
    (b : ∀ i, |y i - z i| ≤ δ)
    (h : margin70 z a γ ∧ 2 * δ < γ ∨ strictMargin70 z a γ ∧ 2 * δ ≤ γ) :
    greedyArgmax hv y = a ∧ margin70 y a (γ - 2 * δ) :=
  marginSurvival70 hv (fun i j => by
    linarith only [(abs_le.mp (b i)).1, (abs_le.mp (b j)).2]) h

/-- A budget on the actual #68 read increments, including residuals. -/
def Path70 (P : AttentionHubProfile H) (T S : HubModel H) (c : Context H.vocab)
    (t : ℕ) (R : ℝ) : Prop :=
  ∃ (f : HeadIdx H P → ℝ) (r : Fin (nt H) → ℝ),
    ReadBound69 P T S c t f r ∧ (∑ h, f h) + ∑ l, r l ≤ R

theorem pathOsc70 {R : ℝ} (h : Path70 P T S c t R) : Osc69 T S c t R := by
  obtain ⟨f,r,step,le⟩ := h
  have b := (decode68 P T.ok (path68 T S c t) f r step).1
  have aux (g : Op → ℕ) (xs : List Op) (j : ℕ) :
      ParetoHub.tally g (xs.take j) ≤ ParetoHub.tally g xs := by
    induction xs generalizing j with
    | nil => simp
    | cons x xs ih =>
      cases j with
      | zero => exact Nat.zero_le _
      | succ j => exact Nat.add_le_add_left (ih j) _
  have take (j : ℕ) : nt { H with ops := H.ops.take j } ≤ nt H := aux _ H.ops j
  obtain ⟨he,hs⟩ := EX06 T.net S.net c t
  have last : path68 T S c t (nt H) = evalLogits S.net c t := by
    simp only [path68, ite_eq_right P.nt_pos.ne', ite_eq_left (take _), ite_true, ← hs, ← he]
  rw [last, show path68 T S c t 0 = evalLogits T.net c t by simp [path68]] at b
  exact fun i j => (b i j).trans le

/-- Step-level terminal oscillation certificate: either a read-level `Path70` charge,
a direct terminal oscillation bound `Osc69`, or a terminal `L∞` bound `‖ΔevalLogits‖_∞ ≤ R / 2`. -/
def StepCert70 (P : AttentionHubProfile H) (T S : HubModel H) (c : Context H.vocab)
    (t : ℕ) (R : ℝ) : Prop :=
  Path70 P T S c t R ∨ Osc69 T S c t R ∨
    ∀ i, |evalLogits S.net c t i - evalLogits T.net c t i| ≤ R / 2

theorem stepOsc70 {R : ℝ} (h : StepCert70 P T S c t R) : Osc69 T S c t R := by
  rcases h with p | o | b
  · exact pathOsc70 p
  · exact o
  · intro i j
    linarith only [(abs_le.mp (b i)).1, (abs_le.mp (b j)).2]

/-- Raw read charges, terminal oscillation/sup-norm bounds, and calibrated rows all imply the same
terminal delimiter guarantee. -/
def Delimiter70 (P : AttentionHubProfile H) : Prop :=
  ∀ (T S : HubModel H) (c : Context H.vocab) (t : ℕ) (d : Fin H.vocab) (γ R : ℝ),
    let z := evalLogits T.net c t
    let y := evalLogits S.net c t
    (margin70 z d γ ∧ R < γ ∨ strictMargin70 z d γ ∧ R ≤ γ) →
    (StepCert70 P T S c t R ∨
      ∃ (e : HeadIdx H P → ℕ → ℝ) (x : HeadIdx H P → ℕ)
        (a : ∀ h, HeadRow68 P (t+1) (x h)), ∃ α β r,
        Coupled68 P T S c t e x a α β r ∧ (∑ h, e h (x h)) + ∑ l, r l ≤ R) →
    greedyArgmax P.vocab_pos y = d ∧ margin70 y d (γ - R)

theorem delimiter70 (P : AttentionHubProfile H) : Delimiter70 P := by
  intro T S c t d γ R z y m h
  apply marginSurvival70 P.vocab_pos _ m
  rcases h with s | ⟨e,x,a,α,β,r,hc,le⟩
  · exact stepOsc70 s
  · exact fun i j => ((coupledOsc69 hc).2.2.1 i j).trans le

/-- Exact winner/failure characterization at a candidate cutoff step `K` after strict safety on all
preceding steps `k < K` (including lower-index ties). -/
theorem erosionCutoff70 (hv : 0 < v) (z y : ℕ → RVec v) (d : ℕ → Fin v)
    (γ R : ℕ → ℝ) (K : ℕ) (m : ∀ k ≤ K, margin70 (z k) (d k) (γ k))
    (b : ∀ k ≤ K, ∀ i j, (y k j - z k j) - (y k i - z k i) ≤ R k)
    (pre : ∀ k < K, R k < γ k) :
    (∀ k < K, greedyArgmax hv (y k) = d k ∧ margin70 (y k) (d k) (γ k - R k)) ∧
    (greedyArgmax hv (y K) ≠ d K ↔ ∃ j, ahead (y K) j (d K)) := by
  refine ⟨fun k hk => marginSurvival70 hv (b k hk.le) (.inl ⟨m k hk.le, pre k hk⟩), ?_⟩
  constructor
  · intro ne
    by_contra! h
    exact ne (greedyArgmax_unique hv _ h).symm
  · rintro ⟨j,hj⟩ eq
    rw [← eq] at hj
    exact (greedyArgmax_spec hv _).1 j hj

/-- If the competitor attaining the teacher gap realizes the adverse drift,
a strict crossing gives the exact first failure. No monotonicity is needed. -/
theorem attainedCutoff70 (hv : 0 < v) (z y : ℕ → RVec v) (d : ℕ → Fin v)
    (γ R : ℕ → ℝ) (K : ℕ) (m : ∀ k ≤ K, margin70 (z k) (d k) (γ k))
    (b : ∀ k ≤ K, ∀ i j, (y k j - z k j) - (y k i - z k i) ≤ R k)
    (pre : ∀ k < K, R k < γ k) (cross : γ K < R K) (j : Fin v)
    (gap : z K (d K) - z K j = γ K)
    (hit : (y K j - z K j) - (y K (d K) - z K (d K)) = R K) :
    (∀ k < K, greedyArgmax hv (y k) = d k) ∧ greedyArgmax hv (y K) ≠ d K := by
  obtain ⟨safe,iff⟩ := erosionCutoff70 hv z y d γ R K m b pre
  exact ⟨fun k hk => (safe k hk).1,iff.mpr ⟨j,Or.inl (by linarith only [gap,hit,cross])⟩⟩

/-! ## Greedy feedback -/

section Causal
open Chord.V73 Chord.V70.ZeroBackprop AdaptiveRetrieval
variable {d L : ℕ}

private theorem read70 (R : Read d) (a b : Stream d × Stream d) (t : ℕ) (x : RVec d)
    (h : ∀ i ≤ t, a.1 i = b.1 i ∧ a.2 i = b.2 i) :
    readMap R a t x = readMap R b t x := by
  let G := groups firstNine 0 (t+1)
  let q := lin R.query x
  have cell (g) (hg : g ∈ G) :
      meanCell a.1 g = meanCell b.1 g ∧ meanCell a.2 g = meanCell b.2 g := by
    have inG (i) (hi : i ∈ g) := h i
      (Nat.lt_succ_iff.mp (mem_range.mp ((EX01.2 (t+1)).inside g hg hi)))
    constructor <;> unfold meanCell <;> congr 1
    · exact sum_congr rfl fun i hi => (inG i hi).1
    · exact sum_congr rfl fun i hi => (inG i hi).2
  have mass (g) (hg : g ∈ G) : massCell q a.1 g = massCell q b.1 g := by
    rw [massCell,massCell,(cell g hg).1]
  have grouped : coarse G q a.1 a.2 = coarse G q b.1 b.2 := by
    refine sum_congr rfl fun g hg => ?_
    unfold probCell
    rw [mass g hg,(cell g hg).2,sum_congr (s₂ := G) rfl mass]
  have dense : exactRead (t+1) q a.1 a.2 = exactRead (t+1) q b.1 b.2 := by
    have den : (∑ i ∈ range (t+1), Real.exp (dot q (a.1 i))) =
        ∑ i ∈ range (t+1), Real.exp (dot q (b.1 i)) :=
      sum_congr rfl fun i hi => by rw [(h i (Nat.lt_succ_iff.mp (mem_range.mp hi))).1]
    refine sum_congr rfl fun i hi => ?_
    obtain ⟨k,v'⟩ := h i (Nat.lt_succ_iff.mp (mem_range.mp hi))
    unfold alpha
    rw [den,k,v']
  unfold readMap
  dsimp only
  congr 1
  cases R.kind <;> first | exact dense | exact grouped

private theorem branch70 (M : Net d v L) {x y : Context v} (s u : Stream d)
    (j : ℕ) (hc : ∀ k ≤ j, x k = y k) (hs : ∀ k ≤ j, s k = u k)
    (op : ExecutableHub.Stage d M.banks) :
    branch (cache M x s) s j (s j) op = branch (cache M y u) u j (u j) op := by
  have past {r a b : ℕ} (D : Delta d r a b) (n : ℕ) (hn : n ≤ j) :
      prior D s n = prior D u n := by
    induction n with
    | zero => rfl
    | succ n ih => rw [prior,prior,ih (by omega),hs n (by omega)]
  rw [hs j le_rfl]
  cases op with
  | delta _ D => simp only [branch,deltaMap,past D j le_rfl]
  | multi _ _ _ _ D =>
    simp only [branch,deltaMap,past _ j le_rfl]
  | readKV i R =>
    apply read70
    intro k hk
    dsimp only [cache]
    split
    · simp only [hc k hk,and_self]
    · simp only [hs k hk,and_self]
  | feature | experts => rfl

theorem causalLogits70 (M : Net d v L) {x y : Context v} (t : ℕ)
    (h : ∀ i ≤ t, x i = y i) : evalLogits M x t = evalLogits M y t := by
  have rail (n j : ℕ) (hj : j ≤ t) : evalRails M x n j = evalRails M y n j := by
    induction n generalizing j with
    | zero => simp only [evalRails,h j hj]
    | succ n ih =>
      rw [evalRails,evalRails]
      split
      · rename_i hn
        let i : Fin L := ⟨n,hn⟩
        have past (k) (hk : k ≤ j) := h k (hk.trans hj)
        have hash : causalHash x j = causalHash y j :=
          sum_congr rfl fun a _ => by rw [past a.val (Nat.lt_succ_iff.mp a.isLt)]
        have mix : mixStep M x i (evalRails M x n) j = mixStep M y i (evalRails M y n) j := by
          unfold mixStep
          split
          · rename_i hr
            let B := M.links hr i
            let s := fun c k => ∑ r, B.input r • evalRails M c n k r
            have eq : ∀ k ≤ j, s x k = s y k := fun k hk =>
              sum_congr rfl fun r _ => by rw [ih k (hk.trans hj)]
            funext r
            dsimp only
            rw [branch70 M _ _ j past eq (M.stages i)]
            congr 1
            exact sum_congr rfl fun k _ => by rw [ih j hj]
          · funext r
            have eq : ∀ k ≤ j, evalRails M x n k r = evalRails M y n k r :=
              fun k hk => by rw [ih k (hk.trans hj)]
            dsimp only [localStep,step]
            rw [branch70 M (fun k => evalRails M x n k r) (fun k => evalRails M y n k r)
              j past eq (M.stages i), ih j hj]
        have look (A : Memory d v) : A.lookup x j = A.lookup y j := by
          have slot {a r k : ℕ} (ha : a < r) (hk : 0 < k) :
              a / k < (r+k-1-a%k) / k := by
            apply (Nat.le_div_iff_mul_le hk).mpr
            rw [Nat.succ_mul,mul_comm (a/k)]
            have := Nat.div_add_mod a k
            omega
          exact congrArg (fun n =>
            let a := n % A.spec.rows
            lin A.proj (if e : a < A.spec.hot then A.pinned ⟨a,e⟩ else
              A.cold ⟨a % A.spec.shards,Nat.mod_lt _ A.shards⟩
                ⟨a / A.spec.shards,slot (Nat.mod_lt _ A.rows) A.shards⟩)) hash
        simp only [advance,show mixStep M x ⟨n,hn⟩ _ j = _ from mix,injection,look]
        rfl
      · exact ih j hj
  simp only [evalLogits,evalHidden,rail L t le_rfl]

end Causal

/-- Greedy readout at the current position. -/
def pick70 (M : HubModel H) (hv : 0 < H.vocab) (c : Context H.vocab) (t : ℕ) :=
  greedyArgmax hv (evalLogits M.net c t)

/-- Write just the next token. -/
def stepCtx70 (M : HubModel H) (hv : 0 < H.vocab) (c : Context H.vocab) (t : ℕ) :=
  Function.update c (t+1) (pick70 M hv c t)

theorem prefix70 (M : HubModel H) (hv : 0 < H.vocab) (c : Context H.vocab)
    (t i : ℕ) (hi : i ≤ t) : stepCtx70 M hv c t i = c i :=
  Function.update_of_ne (by omega : i ≠ t+1) _ _

/-- Iteration with an arbitrary choice of network at each step. -/
def run70 (F : ℕ → HubModel H) (hv : 0 < H.vocab) (c : Context H.vocab) (t : ℕ) :
    ℕ → Context H.vocab :=
  Nat.rec c fun k x => stepCtx70 (F k) hv x (t+k)

/-- Context immediately before emission k. -/
def rolloutCtx70 (M : HubModel H) := run70 (fun _ => M)

/-- Token emitted at step k. -/
def tok70 (M : HubModel H) (hv : 0 < H.vocab) (c : Context H.vocab) (t k : ℕ) :=
  pick70 M hv (rolloutCtx70 M hv c t k) (t+k)

/-- Teacher injection at exactly one chosen step, on the current context. -/
def swapRolloutCtx70 (T S : HubModel H) (hv : 0 < H.vocab) (c : Context H.vocab)
    (t s : ℕ) := run70 (fun k => if k = s then T else S) hv c t

/-- Token of the patched trajectory. -/
def swapTok70 (T S : HubModel H) (hv : 0 < H.vocab) (c : Context H.vocab) (t s k : ℕ) :=
  pick70 (if k = s then T else S) hv (swapRolloutCtx70 T S hv c t s k) (t+k)

private theorem lock70 (hv : 0 < H.vocab) (n : ℕ)
    (h : ∀ k < n, pick70 S hv (rolloutCtx70 T hv c t k) (t+k) = tok70 T hv c t k) :
    rolloutCtx70 S hv c t n = rolloutCtx70 T hv c t n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change stepCtx70 S hv (rolloutCtx70 S hv c t n) (t+n) =
      stepCtx70 T hv (rolloutCtx70 T hv c t n) (t+n)
    rw [ih fun k hk => h k (by omega)]
    exact congrArg (Function.update _ (t+n+1)) (h n n.lt_succ_self)

/-- Cycle entry is step zero after rebasing on the common prefix. Accepts either read-level
`Path70` charges or direct terminal oscillation / `L∞` (`2δ`) certificates via `StepCert70`. -/
def Cycle70 (P : AttentionHubProfile H) : Prop :=
  ∀ (T S : HubModel H) (c : Context H.vocab) (t p : ℕ) (hp : 0 < p)
    (w : Fin p → Fin H.vocab) (γ R : ℕ → ℝ),
    let hv := P.vocab_pos
    let a := fun k : ℕ => w ⟨k % p, Nat.mod_lt k hp⟩
    (∀ k, let x := rolloutCtx70 T hv c t k
          StepCert70 P T S x (t+k) (R k) ∧ R k < γ k ∧
            margin70 (evalLogits T.net x (t+k)) (a k) (γ k)) →
    ∀ k, rolloutCtx70 S hv c t k = rolloutCtx70 T hv c t k ∧
      tok70 S hv c t k = a k ∧ tok70 T hv c t k = a k ∧
      ∀ d ∉ Set.range w, tok70 S hv c t k ≠ d ∧ tok70 T hv c t k ≠ d

theorem cycleLock70 (P : AttentionHubProfile H) : Cycle70 P := by
  intro T S c t p hp w γ R hv a h
  have pair (k) : pick70 S hv (rolloutCtx70 T hv c t k) (t+k) = a k ∧
      tok70 T hv c t k = a k := by
    obtain ⟨b,r,m⟩ := h k
    have o := stepOsc70 b
    have nn := o (a k) (a k)
    exact ⟨(marginSurvival70 hv o (.inl ⟨m,r⟩)).1,
      wins70 hv fun j ne => by linarith only [m j ne, r, nn]⟩
  intro k
  have eq := lock70 (T := T) (S := S) (c := c) (t := t) hv k
    fun i _ => (pair i).1.trans (pair i).2.symm
  have hs : tok70 S hv c t k = a k := by rw [tok70, eq]; exact (pair k).1
  refine ⟨eq, hs, (pair k).2, fun d hd => ?_⟩
  rw [hs, (pair k).2]
  exact ⟨fun e => hd ⟨_,e⟩, fun e => hd ⟨_,e⟩⟩

/-- Terminal sup-norm (`2δ < γ`) specialization of `cycleLock70`: covers cancelling intermediate
layers where `Path70` exceeds `γ` while terminal `‖ΔevalLogits‖_∞ ≤ δ < γ / 2`. -/
theorem cycleLinf70 (P : AttentionHubProfile H) (T S : HubModel H) (c : Context H.vocab)
    (t p : ℕ) (hp : 0 < p) (w : Fin p → Fin H.vocab) (γ δ : ℕ → ℝ)
    (h : ∀ k, let x := rolloutCtx70 T P.vocab_pos c t k
      (∀ i, |evalLogits S.net x (t+k) i - evalLogits T.net x (t+k) i| ≤ δ k) ∧
      2 * δ k < γ k ∧
      margin70 (evalLogits T.net x (t+k)) (w ⟨k % p, Nat.mod_lt k hp⟩) (γ k)) :
    ∀ k, rolloutCtx70 S P.vocab_pos c t k = rolloutCtx70 T P.vocab_pos c t k ∧
      tok70 S P.vocab_pos c t k = w ⟨k % p, Nat.mod_lt k hp⟩ ∧
      tok70 T P.vocab_pos c t k = w ⟨k % p, Nat.mod_lt k hp⟩ ∧
      ∀ d ∉ Set.range w, tok70 S P.vocab_pos c t k ≠ d ∧ tok70 T P.vocab_pos c t k ≠ d :=
  cycleLock70 P T S c t p hp w γ (fun k => 2 * δ k) fun k =>
    ⟨Or.inr (Or.inr (fun i => by
      simpa [mul_div_cancel_left₀ _ (two_ne_zero : (2 : ℝ) ≠ 0)] using (h k).1 i)),
      (h k).2.1, (h k).2.2⟩

/-- Agreement through the delimiter, including equality of first-hit tests. Accepts either
read-level `Path70` charges or direct terminal oscillation / `L∞` (`2δ`) certificates. -/
def Stop70 (P : AttentionHubProfile H) : Prop :=
  ∀ (T S : HubModel H) (c : Context H.vocab) (t K : ℕ) (d : Fin H.vocab)
    (γ : ℝ) (R : ℕ → ℝ), 0 < γ →
    let hv := P.vocab_pos
    tok70 T hv c t K = d →
    (∀ k ≤ K, let x := rolloutCtx70 T hv c t k
              StepCert70 P T S x (t+k) (R k) ∧ R k < γ ∧
                margin70 (evalLogits T.net x (t+k)) (tok70 T hv c t k) γ) →
    (∀ k ≤ K, tok70 S hv c t k = tok70 T hv c t k) ∧ tok70 S hv c t K = d ∧
      ((∀ k < K, tok70 S hv c t k ≠ d) ↔ ∀ k < K, tok70 T hv c t k ≠ d)

theorem uniformStop70 (P : AttentionHubProfile H) : Stop70 P := by
  intro T S c t K d γ R _ hv hit h
  have step (k) (hk : k ≤ K) :
      pick70 S hv (rolloutCtx70 T hv c t k) (t+k) = tok70 T hv c t k := by
    obtain ⟨b,r,m⟩ := h k hk
    exact (marginSurvival70 hv (stepOsc70 b) (.inl ⟨m,r⟩)).1
  have eq (k) (hk : k ≤ K) : tok70 S hv c t k = tok70 T hv c t k := by
    unfold tok70
    rw [lock70 (T := T) hv k fun i hi => step i (by omega)]
    exact step k hk
  exact ⟨eq, (eq K le_rfl).trans hit, forall_congr' fun k =>
    forall_congr' fun hk => by rw [eq k hk.le]⟩

/-- Terminal sup-norm (`2δ < γ`) specialization of `uniformStop70`. -/
theorem stopLinf70 (P : AttentionHubProfile H) (T S : HubModel H) (c : Context H.vocab)
    (t K : ℕ) (d : Fin H.vocab) (γ : ℝ) (δ : ℕ → ℝ) (hγ : 0 < γ)
    (hit : tok70 T P.vocab_pos c t K = d)
    (h : ∀ k ≤ K, let x := rolloutCtx70 T P.vocab_pos c t k
      (∀ i, |evalLogits S.net x (t+k) i - evalLogits T.net x (t+k) i| ≤ δ k) ∧
      2 * δ k < γ ∧
      margin70 (evalLogits T.net x (t+k)) (tok70 T P.vocab_pos c t k) γ) :
    (∀ k ≤ K, tok70 S P.vocab_pos c t k = tok70 T P.vocab_pos c t k) ∧
      tok70 S P.vocab_pos c t K = d ∧
      ((∀ k < K, tok70 S P.vocab_pos c t k ≠ d) ↔ ∀ k < K, tok70 T P.vocab_pos c t k ≠ d) :=
  uniformStop70 P T S c t K d γ (fun k => 2 * δ k) hγ hit fun k hk =>
    ⟨Or.inr (Or.inr (fun i => by
      simpa [mul_div_cancel_left₀ _ (two_ne_zero : (2 : ℝ) ≠ 0)] using (h k hk).1 i)),
      (h k hk).2.1, (h k hk).2.2⟩

/-- Teacher-context disagreements suffice, even when later histories diverge. -/
theorem swapObstruction70 (hv : 0 < H.vocab) {n i j : ℕ} (ij : i < j) (jn : j < n)
    (hi : pick70 S hv (rolloutCtx70 T hv c t i) (t+i) ≠ tok70 T hv c t i)
    (hj : pick70 S hv (rolloutCtx70 T hv c t j) (t+j) ≠ tok70 T hv c t j) :
    ∀ s, ∃ k < n, swapTok70 T S hv c t s k ≠ tok70 T hv c t k := by
  intro s
  by_contra! same
  have ctx (k) (hk : k ≤ n) :
      swapRolloutCtx70 T S hv c t s k = rolloutCtx70 T hv c t k := by
    induction k with
    | zero => rfl
    | succ k ih =>
      change Function.update (swapRolloutCtx70 T S hv c t s k) (t+k+1)
        (swapTok70 T S hv c t s k) = Function.update (rolloutCtx70 T hv c t k)
        (t+k+1) (tok70 T hv c t k)
      rw [same k hk, ih (by omega)]
  have off (k) (hk : k < n) (ne : k ≠ s) :
      pick70 S hv (rolloutCtx70 T hv c t k) (t+k) = tok70 T hv c t k := by
    simpa only [swapTok70, ite_eq_right ne, ctx k hk.le] using same k hk
  by_cases e : i = s
  · exact hj (off j jn (by omega))
  · exact hi (off i (ij.trans jn) e)

/-! ## Prefix laws and horizon bounds -/

/-- Position zero carries the initial token. The prefix occupies positions 1 through k. -/
def embedPrefix70 (pad : Fin v) (k : ℕ) (u : Fin k → Fin v) : Context v
  | 0 => pad
  | j+1 => if h : j < k then u ⟨j,h⟩ else pad

/-- Executable conditional probability kernel. The pad already witnesses inhabitation. -/
def hubPrefixKernel70 (M : HubModel H) (pad : Fin H.vocab) : PrefixKernel H.vocab :=
  fun k u => semantics M.net (embedPrefix70 pad k u) k

theorem strictKernel70 (M : HubModel H) (pad : Fin H.vocab) :
    StrictKernel (hubPrefixKernel70 M pad) :=
  fun _ _ => normalized _ _ _ (vocabPos69 M)

section Probability
variable {A B : PrefixKernel v} {k : ℕ} {u : Fin k → Fin v} {κ : ℝ}

/-- Teacher-weighted conditional KL at depth t from the specified prefix. -/
def expected70 (A B : PrefixKernel v) (k : ℕ) (u : Fin k → Fin v) (t : ℕ) :=
  ∑ w : Fin t → Fin v, wordProb A t k u w *
    klSum (A (k+t) (Fin.append u w)) (B (k+t) (Fin.append u w))

/-- Joint KL, sharp joint-KL Pinsker bound, budget TV bounds, explicit summed conditional TV
(`∑_{t<L} E[TV_t] ≤ L * √(κ/2)`), and arbitrary-event probability survival (zero detached scalar
projections). -/
def Trajectory70 (A B : PrefixKernel v) (L k : ℕ) (u : Fin k → Fin v) (κ : ℝ) : Prop :=
  let J := klSum (wordProb A L k u) (wordProb B L k u)
  let D := Real.sqrt (L * κ / 2)
  J ≤ L * κ ∧
  trajTV A B L k u ≤ Real.sqrt (J / 2) ∧
  Real.sqrt (J / 2) ≤ D ∧
  trajTV A B L k u ≤ D ∧
  (∑ t ∈ range L, ∑ w : Fin t → Fin v, wordProb A t k u w *
    TV (A (k+t) (Fin.append u w)) (B (k+t) (Fin.append u w))) ≤ L * Real.sqrt (κ / 2) ∧
  trajTV A B L k u ≤ L * Real.sqrt (κ / 2) ∧
  ∀ E : Finset (Fin L → Fin v),
    |(∑ w ∈ E, wordProb A L k u w) - ∑ w ∈ E, wordProb B L k u w| ≤ Real.sqrt (J / 2)

private theorem avgTV70 (ha : StrictKernel A) (hb : StrictKernel B)
    (t : ℕ) (h : expected70 A B k u t ≤ κ) :
    (∑ w, wordProb A t k u w * TV (A (k+t) (Fin.append u w))
      (B (k+t) (Fin.append u w))) ≤ Real.sqrt (κ / 2) := by
  let p := wordProb A t k u
  let x := fun w : Fin t → Fin v => TV (A (k+t) (Fin.append u w)) (B (k+t) (Fin.append u w))
  let m := ∑ w, p w * x w
  have law := words A ha t k u
  have est : (∑ w, p w * (4 * m * x w - 2 * m^2)) ≤ expected70 A B k u t := by
    refine sum_le_sum fun w _ => mul_le_mul_of_nonneg_left ?_ (law.1 w).le
    have pin := Chord.V73.Qwen38FlashNext.pinskerFinite _ _
      (ha (k+t) (Fin.append u w)).1 (hb (k+t) (Fin.append u w)).1
      (ha _ _).2 (hb _ _).2
    have b : 2 * x w ^ 2 ≤ klSum (A (k+t) (Fin.append u w)) (B (k+t) (Fin.append u w)) := by
      simpa only [x, TV, klSum, one_div, ← div_eq_inv_mul] using pin
    exact le_trans (by nlinarith only [sq_nonneg (x w - m)]) b
  have e : (∑ w, p w * (4 * m * x w - 2 * m^2)) = 4 * m * m - 2 * m^2 := by
    simp_rw [mul_sub, mul_left_comm (p _) (4*m), sum_sub_distrib, ← mul_sum, ← sum_mul,
      show ∑ w, p w = 1 from law.2, one_mul]
    rfl
  change m ≤ _
  apply Real.le_sqrt_of_sq_le
  linarith only [e,est,h]

private theorem event70 {ι : Type} [Fintype ι] (p q : ι → ℝ)
    (hp : ∑ i, p i = 1) (hq : ∑ i, q i = 1) (E : Finset ι) :
    |(∑ i ∈ E, p i) - ∑ i ∈ E, q i| ≤ (∑ i, |p i - q i|)/2 := by
  classical
  let f := fun i => p i - q i
  have z : ∑ i, f i = 0 := by simp [f, sum_sub_distrib, hp, hq]
  have e : ∑ i ∈ Eᶜ, f i = -(∑ i ∈ E, f i) := by
    linarith only [sum_add_sum_compl E f,z]
  have b := abs_sum_le_sum_abs f Eᶜ
  rw [e, abs_neg] at b
  rw [← sum_sub_distrib]
  change |∑ i ∈ E, f i| ≤ (∑ i, |f i|)/2
  linarith only [b, abs_sum_le_sum_abs f E, sum_add_sum_compl E (fun i => |f i|)]

theorem trajectory70 (ha : StrictKernel A) (hb : StrictKernel B) (L : ℕ)
    (h : ∀ t < L, expected70 A B k u t ≤ κ) :
    Trajectory70 A B L k u κ := by
  have pa : ∀ n a, ProbVec v (A n a) := fun n a => ⟨fun i => ((ha n a).1 i).le, (ha n a).2⟩
  have pb : ∀ n a, ProbVec v (B n a) := fun n a => ⟨fun i => ((hb n a).1 i).le, (hb n a).2⟩
  have supp : ∀ w, 0 < wordProb A L k u w → 0 < wordProb B L k u w :=
    fun w _ => (words B hb L k u).1 w
  have sum : (∑ t ∈ range L, expected70 A B k u t) ≤ L * κ := by
    simpa using sum_le_card_nsmul (range L) _ κ (fun t ht => h t (mem_range.mp ht))
  have jkl := (trajectoryKL A B pa pb L k u supp).trans_le sum
  have tvJ : trajTV A B L k u ≤ Real.sqrt (klSum (wordProb A L k u) (wordProb B L k u) / 2) := by
    rw [trajectoryKL A B pa pb L k u supp]
    exact trajectoryPinsker A B pa pb L k u supp
  have jLeD : Real.sqrt (klSum (wordProb A L k u) (wordProb B L k u) / 2) ≤
      Real.sqrt (L * κ / 2) :=
    Real.sqrt_le_sqrt (div_le_div_of_nonneg_right jkl (by norm_num : (0:ℝ) ≤ 2))
  have sumTV : (∑ t ∈ range L, ∑ w : Fin t → Fin v, wordProb A t k u w *
      TV (A (k+t) (Fin.append u w)) (B (k+t) (Fin.append u w))) ≤ L * Real.sqrt (κ/2) := by
    simpa using sum_le_card_nsmul (range L) _ (Real.sqrt (κ/2))
      (fun t ht => avgTV70 ha hb t (h t (mem_range.mp ht)))
  exact ⟨jkl, tvJ, jLeD, tvJ.trans jLeD, sumTV, (trajectoryTV A B pa pb L k u).trans sumTV,
    fun E => (event70 _ _ (words A ha L k u).2 (words B hb L k u).2 E).trans tvJ⟩

/-- Chain-rule trajectory Pinsker `√(L κ / 2)` is uniformly tighter than linear per-step Pinsker
`L √(κ / 2)` for every horizon `L : ℕ` and `0 ≤ κ`. -/
theorem pinskerTighter70 (L : ℕ) {κ : ℝ} (hn : 0 ≤ κ) :
    Real.sqrt (L * κ / 2) ≤ L * Real.sqrt (κ / 2) := by
  rw [Real.sqrt_le_iff, mul_pow, Real.sq_sqrt (by positivity : 0 ≤ κ/2)]
  refine ⟨by positivity, ?_⟩
  cases L with
  | zero => simp
  | succ n =>
    push_cast
    nlinarith only [mul_nonneg (by positivity : 0 ≤ (n:ℝ)^2 + n) hn]

end Probability

theorem safeIff70 {ε κ : ℝ} {L : ℕ} (he : 0 ≤ ε) (hl : 0 < L) :
    Real.sqrt (L * κ / 2) ≤ ε ↔ κ ≤ 2 * ε^2 / L := by
  rw [Real.sqrt_le_iff, and_iff_right he, le_div_iff₀ (by positivity : 0 < (L:ℝ))]
  constructor <;> intro h <;> linarith only [h]

theorem phaseTransition70 {ε κ : ℝ} {m n : ℕ} (he : 0 < ε) (hm : 0 < m)
    (lo : 2 * ε^2 / n < κ) (hi : κ ≤ 2 * ε^2 / m) (mn : m < n) :
    Real.sqrt (m * κ / 2) ≤ ε ∧ ε < Real.sqrt (n * κ / 2) ∧
    (2 ≤ n * κ → 1 ≤ Real.sqrt (n * κ / 2)) :=
  ⟨(safeIff70 he.le hm).2 hi, lt_of_not_ge fun h =>
    lo.not_ge ((safeIff70 he.le (hm.trans mn)).1 h),
    fun h => Real.le_sqrt_of_sq_le (by linarith only [h])⟩

/-- At unit temperature an EX06 radius gives a sufficient KL budget. -/
theorem pathKL70 {R : ℝ} (h : Path70 P T S c t R) :
    klSum (semantics T.net c t) (semantics S.net c t) ≤ R^2/8 := by
  have b := (terminal69 (pathOsc70 h) le_rfl).2.1
  let z := evalLogits T.net c t
  let y := evalLogits S.net c t
  change klSoftmax z y ≤ _
  change Real.sqrt (klSoftmax z y / 2) ≤ R/4 at b
  linarith only [(Real.sqrt_le_iff.mp b).2]

/-- Full prefix-tree path hypotheses, as opposed to just a greedy branch. -/
def Tree70 (P : AttentionHubProfile H) (T S : HubModel H) (pad : Fin H.vocab)
    (L k : ℕ) (u : Fin k → Fin H.vocab) (κ : ℝ) : Prop :=
  ∀ t < L, ∀ w : Fin t → Fin H.vocab, ∃ R : ℝ,
    Path70 P T S (embedPrefix70 pad (k+t) (Fin.append u w)) (k+t) R ∧ R^2/8 ≤ κ

/-- Prefix, event, and actual executable joint-KL (`J_n`) phase-threshold guarantees from any
sufficiently covered horizon (zero detached scalar phase projections). -/
def Horizon70 (P : AttentionHubProfile H) : Prop :=
  ∀ (T S : HubModel H) (pad : Fin H.vocab) (L k : ℕ) (u : Fin k → Fin H.vocab)
    (κ : ℝ), 0 ≤ κ → Tree70 P T S pad L k u κ →
    let A := hubPrefixKernel70 T pad
    let B := hubPrefixKernel70 S pad
    (∀ n ≤ L, Trajectory70 A B n k u κ) ∧
    (∀ n ≤ L, ∀ ε : ℝ, 0 ≤ ε →
      let J := klSum (wordProb A n k u) (wordProb B n k u)
      Real.sqrt (J / 2) ≤ ε ↔ J ≤ 2 * ε ^ 2) ∧
    ∀ (ε : ℝ) (m : ℕ), 0 < ε → 0 < m → m < L → κ ≤ 2 * ε^2 / m →
      trajTV A B m k u ≤ ε ∧
      (κ ≤ 2 * ε^2 / L → ∀ n ≤ L, trajTV A B n k u ≤ ε)

theorem horizon70 (P : AttentionHubProfile H) : Horizon70 P := by
  intro T S pad L k u κ hn tree A B
  have ha : StrictKernel A := strictKernel70 _ _
  have cert (n) (hl : n ≤ L) : Trajectory70 A B n k u κ := by
    apply trajectory70 ha (strictKernel70 _ _) n
    intro t ht
    have law := words A ha t k u
    unfold expected70
    conv_rhs => rw [← one_mul κ, ← law.2, sum_mul]
    refine sum_le_sum fun w _ => mul_le_mul_of_nonneg_left ?_ (law.1 w).le
    obtain ⟨R,p,r⟩ := tree t (ht.trans_le hl) w
    exact (pathKL70 p).trans r
  refine ⟨cert, ?_, ?_⟩
  · intro n _ ε hε J
    rw [Real.sqrt_le_iff, and_iff_right hε]
    constructor <;> intro h <;> linarith only [h]
  · intro ε m he hm ml hi
    refine ⟨(cert m ml.le).2.2.2.1.trans ((safeIff70 he.le hm).2 hi), ?_⟩
    intro safe n nl
    exact (cert n nl).2.2.2.1.trans ((Real.sqrt_le_sqrt
      (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr nl) hn)
        (by norm_num : (0:ℝ) ≤ 2))).trans ((safeIff70 he.le (hm.trans ml)).2 safe))

/-! ## Role allocation -/

/-- Inverse-margin weighted difficulty of each role. -/
def weight70 {ι : Type} (μ s g : ι → ℝ) (i : ι) := μ i * s i / g i ^ 2

/-- Continuous effort at the common optimal price. -/
def effort70 {ι : Type} [Fintype ι] (w : ι → ℝ) (p B : ℝ) (i : ι) :=
  B / (∑ j, (w j) ^ (p+1)⁻¹) * (w i) ^ (p+1)⁻¹

/-- Normalized risk proxy for an inverse power effort curve. -/
def risk70 {ι : Type} [Fintype ι] (w : ι → ℝ) (p : ℝ) (b : ι → ℝ) :=
  ∑ i, w i / b i ^ p

/-- Unique optimum and strict improvement on uniform effort under heterogeneity. -/
def Optimal70 {ι : Type} [Fintype ι] (w : ι → ℝ) (p B : ℝ) : Prop :=
  let a := effort70 w p B
  (∀ i, 0 < a i) ∧ (∑ i, a i) = B ∧
  (∀ b, (∀ i, 0 < b i) → (∑ i, b i) ≤ B → a ≠ b → risk70 w p a < risk70 w p b) ∧
  ((∃ i j, w i ≠ w j) → risk70 w p a < risk70 w p (fun _ => B / Fintype.card ι))

theorem roleEffort70 {ι : Type} [Fintype ι] [Nonempty ι] (μ s g : ι → ℝ)
    (hμ : ∀ i, 0 < μ i) (hs : ∀ i, 0 < s i) (hg : ∀ i, 0 < g i)
    {p B : ℝ} (hp : 0 < p) (hb : 0 < B) : Optimal70 (weight70 μ s g) p B := by
  let w := weight70 μ s g
  have hw (i) : 0 < w i := div_pos (mul_pos (hμ i) (hs i)) (pow_pos (hg i) _)
  have law := optimalHeadBudget w (fun _ => 1) (fun i => by simpa using hw i) hp hb
  simp only [mul_one] at law
  obtain ⟨pos,eq,_,best⟩ := law
  refine ⟨pos,eq,best,?_⟩
  rintro ⟨i,j,ne⟩
  have card : 0 < (Fintype.card ι : ℝ) := by positivity
  apply best
  · exact fun _ => div_pos hb card
  · simp [mul_div_cancel₀ _ card.ne']
  · intro e
    have h : effort70 w p B i = effort70 w p B j := (congrFun e i).trans (congrFun e j).symm
    have z := sum_pos (s := univ) (fun k _ => rpow_pos_of_pos (hw k) (p+1)⁻¹) univ_nonempty
    exact ne ((Real.rpow_left_inj (hw i).le (hw j).le (by positivity : (p+1)⁻¹ ≠ 0)).mp
      (mul_left_cancel₀ (div_pos hb z).ne' h))

/-- The same risk summands must actually bound the read increments. -/
def HeadEffort70 (P : AttentionHubProfile H) : Prop :=
  ∀ (μ s g : HeadIdx H P → ℝ) (p B : ℝ), (∀ i, 0 < μ i) → (∑ i, μ i) = 1 →
    (∀ i, 0 < s i) → (∀ i, 0 < g i) → 0 < p → 0 < B →
    let w := weight70 μ s g
    let a := effort70 w p B
    Optimal70 w p B ∧
    ∀ (T S : HubModel H) (c : Context H.vocab) (t : ℕ) (r : Fin (nt H) → ℝ),
      ReadBound69 P T S c t (fun i => w i / a i ^ p) r →
      let R := risk70 w p a + ∑ l, r l
      klSum (semantics T.net c t) (semantics S.net c t) ≤ R^2 / 8 ∧
      ∀ i d, R < g i → margin70 (evalLogits T.net c t) d (g i) →
        pick70 S P.vocab_pos c t = d ∧ margin70 (evalLogits S.net c t) d (g i - R)

theorem headEffort70 (P : AttentionHubProfile H) : HeadEffort70 P := by
  intro μ s g p B hμ _ hs hg hp hb w a
  let _ := HeadIdx.nonempty P
  refine ⟨roleEffort70 μ s g hμ hs hg hp hb, ?_⟩
  intro T S c t r read R
  have path : Path70 P T S c t R := ⟨_,_,read,le_rfl⟩
  exact ⟨pathKL70 path, fun _ _ h m =>
    (marginSurvival70 P.vocab_pos (pathOsc70 path) (.inl ⟨m,h⟩))⟩

/-- Exact iso-KL feasibility and unique minimax allocation. -/
def TwoRole70 (α g b K r : ℝ) : Prop :=
  let x := r * g^2
  let y := r * b^2
  α*x + (1-α)*y = K ∧ 0 < x ∧ 0 < y ∧
  x < g^2/8 ∧ y < b^2/8 ∧ g^2/8 < K ∧
  x/g^2 = r ∧ y/b^2 = r ∧ r < K/g^2 ∧
  ∀ u v : ℝ, α*u + (1-α)*v = K → (u,v) ≠ (x,y) → r < max (u/g^2) (v/b^2)

theorem twoRole70 {α g b K : ℝ} (ha : 0 < α) (hb : α < 1)
    (hg : 0 < g) (gb : g < b) (low : g^2/8 < K)
    (high : K < (α*g^2 + (1-α)*b^2)/8) :
    TwoRole70 α g b K (K / (α*g^2 + (1-α)*b^2)) := by
  let D := α*g^2 + (1-α)*b^2
  let r := K / D
  have h := sub_pos.mpr hb
  have bp := hg.trans gb
  have gp := pow_pos hg 2
  have b2 := pow_pos bp 2
  have dp : 0 < D := by unfold D; positivity
  have rp : 0 < r := div_pos (lt_trans (by positivity) low) dp
  have small : r < 1/8 := (div_lt_iff₀ dp).2 (by unfold D; linarith only [high])
  have bal : α*(r*g^2) + (1-α)*(r*b^2) = K := by
    calc
      _ = r * D := by unfold D; ring
      _ = K := div_mul_cancel₀ _ dp.ne'
  have sg : r*g^2 < g^2/8 := by linarith only [mul_lt_mul_of_pos_right small gp]
  refine ⟨bal, mul_pos rp gp, mul_pos rp b2, sg,
    by linarith only [mul_lt_mul_of_pos_right small b2], low,
    mul_div_cancel_right₀ _ gp.ne', mul_div_cancel_right₀ _ b2.ne',
    (lt_div_iff₀ gp).2 (sg.trans low), ?_⟩
  intro u v eq ne
  by_contra! bad
  have a := (div_le_iff₀ gp).mp (le_trans (le_max_left _ _) bad)
  have d := (div_le_iff₀ b2).mp (le_trans (le_max_right _ _) bad)
  apply ne
  apply Prod.ext
  · exact a.eq_or_lt.resolve_right fun lt => by
      linarith only [bal,eq,mul_lt_mul_of_pos_left lt ha,mul_le_mul_of_nonneg_left d h.le]
  · exact d.eq_or_lt.resolve_right fun lt => by
      linarith only [bal,eq,mul_lt_mul_of_pos_left lt h,mul_le_mul_of_nonneg_left a ha.le]

theorem roleWitness70 :
    TwoRole70 (1/50) 1 6 (1/2) (5/353) ∧ (1/2 : ℝ) / (5/353) = 353/10 := by
  constructor
  · convert twoRole70 (α := 1/50) (g := 1) (b := 6) (K := 1/2)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      using 1
    norm_num
  · norm_num

/-- A role budget controls the certified radius squared. Actual KL is a consequence. -/
def RoleCap70 (P : AttentionHubProfile H) (g K : ℝ) : Prop :=
  ∀ (T S : HubModel H) (c : Context H.vocab) (t : ℕ) (d : Fin H.vocab) (R : ℝ),
    Path70 P T S c t R → R^2/8 ≤ K → margin70 (evalLogits T.net c t) d g →
    klSum (semantics T.net c t) (semantics S.net c t) ≤ K ∧
      pick70 S P.vocab_pos c t = d ∧ margin70 (evalLogits S.net c t) d (g-R)

private theorem cap70 {g K : ℝ} (hg : 0 < g) (h : K < g^2/8) : RoleCap70 P g K := by
  intro T S c t d R p le m
  have lt : R < g := by nlinarith only [hg,h,le]
  exact ⟨(pathKL70 p).trans le, marginSurvival70 P.vocab_pos (pathOsc70 p) (.inl ⟨m,lt⟩)⟩

/-- Operational two-role certificate separation at the unique minimax split `r = K / (α g^2 + (1 - α) b^2)`:
certifies BOTH critical and bulk executable `RoleCap70 P` guarantees while constructively refuting
uniform critical certification (`¬ RoleCap70 P g K`) at the identical iso-KL budget `K` (zero
detached scalar projections). -/
def Split70 (P : AttentionHubProfile H) : Prop :=
  ∀ α g b K : ℝ, 0 < α → α < 1 → 0 < g → g < b → g^2/8 < K →
    K < (α*g^2 + (1-α)*b^2)/8 →
    let r := K / (α*g^2 + (1-α)*b^2)
    RoleCap70 P g (r*g^2) ∧ RoleCap70 P b (r*b^2) ∧ ¬ RoleCap70 P g K

/-! ## Executable sharpness -/

private theorem biasSource70 (T : HubModel H) (Δ : RVec H.vocab) (c : Context H.vocab)
    (t : ℕ) (j : Fin (H.ops.length+1)) :
    src T.net (perturbBiasModel T Δ).net c t j = 0 := by
  let S := perturbBiasModel T Δ
  have rails (n : ℕ) : evalRails S.net c n = evalRails T.net c n := by
    induction n with
    | zero => rfl
    | succ n ih => rw [evalRails, evalRails, ih]; rfl
  have er (n : ℕ) : err T.net S.net c t n = 0 := by
    simp [err, evalHidden, rails, show S.net.primary = T.net.primary from rfl]
  change src T.net S.net c t j = 0
  refine Fin.cases ?_ (fun k => ?_) j
  · simp [src, sources, er]
  · have h := EX04 T.net S.net c t k k.isLt
    simp only [er, map_zero, zero_add] at h
    simp only [src, sources, Fin.cases_succ, ← h, map_zero]

/-- A fixed bias incurs only a final-read charge, with zero residual. -/
theorem biasPath70 (P : AttentionHubProfile H) (T : HubModel H) (Δ : RVec H.vocab)
    {R : ℝ} (b : ∀ i j, Δ j - Δ i ≤ R) (c : Context H.vocab) (t : ℕ) :
    Path70 P T (perturbBiasModel T Δ) c t R := by
  let f := fun h => if h = last69 P then R else 0
  refine ⟨f,0,?_,by simp [f]⟩
  intro l i j z
  have early (n : ℕ) (h : n < nt H) : z n = evalLogits T.net c t := by
    simp [z, path68, biasSource70, h.ne]
  rw [early _ l.isLt, Pi.zero_apply, add_zero]
  have nn (h) : 0 ≤ f h := by
    have : 0 ≤ R := by simpa using b i i
    exact ite_nonneg this le_rfl
  by_cases e : l.val + 1 = nt H
  · have el : l = (last69 P).1 := Fin.ext (by simp [last69]; omega)
    have last : z (l.val+1) = evalLogits T.net c t + Δ := by
      simp [z, path68, biasSource70, e, P.nt_pos.ne']
      simp [perturbBiasModel, outputDefect]
      exact sub_self _
    rw [last]
    refine le_trans (b := R) ?_ ?_
    · simp only [Pi.add_apply]
      linarith only [b i j]
    · rw [el]
      have one := single_le_sum (f := fun q => f ((last69 P).1,q))
        (fun _ _ => nn _) (mem_univ (last69 P).2)
      simpa only [Prod.mk.eta, show f (last69 P) = R by simp [f]] using one
  · rw [early _ (by omega), sub_self]
    exact sum_nonneg fun _ _ => nn _

private theorem spikePath70 (P : AttentionHubProfile H) (T : HubModel H) {R : ℝ}
    (hr : 0 < R) (c : Context H.vocab) (t : ℕ) : Path70 P T (spike69 T R) c t R := by
  apply biasPath70
  intro i j
  split_ifs <;> linarith only [hr]

private theorem zeroFactor70 {d r : ℕ} (xs : List (ℕ × ℕ)) (F : Factors xs) (i : ℕ) :
    factorRow (0 : Rect r d) xs F i = 0 := by
  induction xs generalizing i with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨m,k⟩
    unfold factorRow
    split_ifs
    · funext j
      simp only [Pi.zero_apply]
      exact sum_eq_zero fun a _ => by split_ifs <;> simp
    · exact ih F.2 (i-m)

/-- Constant logits, preserving the program, vocabulary layout, tying and bank routing. -/
def fixed70 (T : HubModel H) (z : RVec H.vocab) : HubModel H :=
  let E : Lexicon H.d H.vocab T.net.dense T.net.tails :=
    ⟨0,0,T.net.embed.factors,T.net.embed.size,T.net.embed.ranks⟩
  ⟨{ T.net with embed := E, headLex := fun _ => E, bias := z }, T.shape, T.ok, T.bankRouting⟩

theorem fixedLogits70 (T : HubModel H) (z : RVec H.vocab) (c : Context H.vocab) (t : ℕ) :
    evalLogits (fixed70 T z).net c t = z := by
  have mat : (fixed70 T z).net.embed.mat = 0 := by
    ext i j
    unfold Lexicon.mat
    simp only [Matrix.of_apply, Matrix.zero_apply]
    split_ifs <;> simp [fixed70, zeroFactor70]
  have head : (fixed70 T z).net.head = 0 := by
    unfold Net.head
    split <;> exact mat
  unfold evalLogits
  rw [head]
  change (0 : Rect H.vocab H.d).mulVec _ + z = z
  simp

/-- A two-sided perturbation attains both radii, including the lower-index tie. -/
def Sharp70 (P : AttentionHubProfile H) : Prop :=
  ∀ (d u : Fin H.vocab), u ≠ d → ∀ γ R : ℝ, 0 < γ →
    (γ < R ∨ γ = R ∧ u < d) →
    ∃ T S : HubModel H, S ≠ T ∧ ∀ c t,
      let z := evalLogits T.net c t
      let y := evalLogits S.net c t
      margin70 z d γ ∧ z d - z u = γ ∧ Path70 P T S c t R ∧
      (∀ j, |y j - z j| ≤ R/2) ∧ (y u - z u) - (y d - z d) = R ∧
      pick70 T P.vocab_pos c t = d ∧ pick70 S P.vocab_pos c t = u

theorem sharpFlip70 (P : AttentionHubProfile H) (M : HubModel H) : Sharp70 P := by
  intro d u ne γ R hg cross
  let z := fun j => if j = d then γ else 0
  let Δ := fun j => if j = u then R/2 else -(R/2)
  let T := fixed70 M z
  let S := perturbBiasModel T Δ
  have hr : 0 < R := hg.trans_le (cross.elim LT.lt.le fun e => e.1.le)
  have b (i j) : Δ j - Δ i ≤ R := by unfold Δ; split_ifs <;> linarith only [hr]
  have win (c t) : pick70 T P.vocab_pos c t = d := by
    rw [pick70, show evalLogits T.net c t = z from fixedLogits70 _ _ _ _]
    exact wins70 _ fun j hj => by simp [z,hj,hg]
  have flip (c t) : pick70 S P.vocab_pos c t = u := by
    unfold pick70 S
    rw [perturbBiasLogits, show evalLogits T.net c t = z from fixedLogits70 _ _ _ _]
    apply Eq.symm
    apply greedyArgmax_unique
    intro j
    by_cases e : j = u
    · simp [e,ahead]
    simp only [ahead,Pi.add_apply,z,Δ,ite_eq_right ne,ite_eq_right e,ite_true]
    by_cases a : j = d
    · subst j
      simp only [ite_true]
      rcases cross with h | ⟨h,l⟩
      · rintro (lt | ⟨eq,_⟩) <;> linarith
      · simp [h, l.not_gt]
    · rw [ite_eq_right a]
      rintro (lt | ⟨eq,_⟩) <;> linarith
  refine ⟨T,S,fun e => ne ((flip (fun _ => d) 0).symm.trans (by rw [e,win])),?_⟩
  intro c t x y
  refine ⟨?_,?_,biasPath70 P T Δ b c t,?_,?_,win c t,flip c t⟩
  · intro j hj
    simp [x,T,fixedLogits70,z,hj]
  · simp [x,T,fixedLogits70,z,ne]
  · intro j
    simp only [y,x,S,perturbBiasLogits,Pi.add_apply,add_sub_cancel_left,Δ]
    split <;> simp [abs_of_pos (half_pos hr)]
  · simp [x,y,S,perturbBiasLogits,Δ,ne.symm]

/-- Any uniform budget `K ≥ g^2 / 8` fails executable critical-margin certification on `P` via the
sharp tie-flip construction. -/
theorem uniformUnsafe70 (P : AttentionHubProfile H) (M : HubModel H) {g K : ℝ}
    (hg : 0 < g) (lo : g^2 / 8 ≤ K) : ¬ RoleCap70 P g K := by
  have big := readyChunkBounds M.ok
  let u : Fin H.vocab := ⟨0, P.vocab_pos⟩
  let d : Fin H.vocab := ⟨1, by omega⟩
  have lt : u < d := Fin.mk_lt_mk.mpr Nat.one_pos
  obtain ⟨T, S, _, flip⟩ := sharpFlip70 P M d u lt.ne g g hg (.inr ⟨rfl, lt⟩)
  intro cap
  obtain ⟨m, _, p, _, _, _, win⟩ := flip (fun _ => u) 1
  exact lt.ne (win.symm.trans (cap T S _ _ d g p lo m).2.1)

theorem split70 (P : AttentionHubProfile H) (M : HubModel H) : Split70 P := by
  intro α g b K ha hb hg gb lo hi r
  have law := twoRole70 ha hb hg gb lo hi
  exact ⟨cap70 hg law.2.2.2.1, cap70 (hg.trans gb) law.2.2.2.2.1,
    uniformUnsafe70 P M hg lo.le⟩

/-- The original canonical teacher survives a small spike and flips on a large one.
The small perturbation has positive conditional KL at every prefix. -/
def Canonical70 (P : AttentionHubProfile H) (T : HubModel H) : Prop :=
  ∃ (c : Context H.vocab) (d u : Fin H.vocab) (γ r R : ℝ),
    let S := spike69 T r
    let F := spike69 T R
    u ≠ d ∧ 0 < r ∧ r ≤ 1 ∧ r < γ ∧ γ < R ∧ Distinct69 T S ∧ Distinct69 T F ∧
    pick70 T P.vocab_pos c 0 = d ∧ margin70 (evalLogits T.net c 0) d γ ∧
    Path70 P T S c 0 r ∧ pick70 S P.vocab_pos c 0 = d ∧
    margin70 (evalLogits S.net c 0) d (γ-r) ∧
    Path70 P T F c 0 R ∧ pick70 F P.vocab_pos c 0 = u ∧
    ∀ pad L k a, let A := hubPrefixKernel70 T pad
                 let B := hubPrefixKernel70 S pad
                 0 < klSum (A k a) (B k a) ∧ Trajectory70 A B L k a (r^2/8)

theorem canonicalSpike70 (P : AttentionHubProfile H) (ok : ready H = true) (big : 1 < H.vocab) :
    Canonical70 P (canonicalModel H ok) := by
  let T := canonicalModel H ok
  let u : Fin H.vocab := ⟨0,P.vocab_pos⟩
  let d : Fin H.vocab := ⟨H.vocab-1,by omega⟩
  have ud : u < d := Fin.mk_lt_mk.mpr (by omega)
  let c : Context H.vocab := fun _ => u
  let z := evalLogits T.net c 0
  have win (i) (hi : i ≠ d) : z i < z d := by
    have lt : i.val < d.val := by
      have neq : i.val ≠ H.vocab-1 := fun e => hi (Fin.ext e)
      change i.val < H.vocab-1
      omega
    have pos := (canonicalModel_nontrivial ok c (fun _ => d) ud).1 H.ops.length T.net.primary
    have row (q : Fin H.d) : T.net.head i q < T.net.head d q := by
      rw [show T.net.head i = _ from (canonicalRow ok i).2,
        show T.net.head d = _ from (canonicalRow ok d).2]
      push_cast
      have l : (i.val : ℝ) + 1 ≤ d.val := by exact_mod_cast lt
      split_ifs <;> linarith only [l]
    change (∑ q, T.net.head i q * evalHidden T.net c H.ops.length 0 q) + (0:ℝ) <
      (∑ q, T.net.head d q * evalHidden T.net c H.ops.length 0 q) + (0:ℝ)
    exact add_lt_add_left (sum_lt_sum_of_nonempty
      ⟨⟨0,(dimensions ok).2.1⟩,mem_univ _⟩ fun q _ =>
        mul_lt_mul_of_pos_right (row q) (pos q).1) _
  obtain ⟨j,hj,maxj⟩ := exists_max_image (univ.erase d) z
    ⟨u,mem_erase.mpr ⟨ud.ne,mem_univ _⟩⟩
  let γ := z d - z j
  have hg : 0 < γ := sub_pos.mpr (win j (mem_erase.mp hj).1)
  have m : margin70 z d γ := by
    intro i hi
    unfold γ
    linarith only [maxj i (mem_erase.mpr ⟨hi,mem_univ _⟩)]
  let R := z d - z u + 1
  have gt : γ < R := by unfold R; linarith only [m u ud.ne]
  let r := min (γ/2) 1
  have hr : 0 < r := lt_min (half_pos hg) one_pos
  have lt : r < γ := (min_le_left _ _).trans_lt (half_lt_self hg)
  have p := spikePath70 P T hr c 0
  have surv := marginSurvival70 P.vocab_pos (pathOsc70 p) (.inl ⟨m,lt⟩)
  refine ⟨c,d,u,γ,r,R,ud.ne,hr,min_le_right _ _,lt,gt,biasWitness69 T hr,
    biasWitness69 T (hg.trans gt),wins70 _ win,m,p,surv.1,surv.2,
    spikePath70 P T (hg.trans gt) c 0,?_,?_⟩
  · apply wins70
    intro i hi
    have no : i.val ≠ 0 := fun e => hi (Fin.ext e)
    have hi' : z i ≤ z d := le_of_not_gt fun h => by
      by_cases e : i = d
      · simp [e] at h
      · exact (win i e).not_ge h.le
    simp only [spike69,perturbBiasLogits,Pi.add_apply,ite_eq_right no]
    change z i + 0 < z u + R
    unfold R
    linarith only [hi']
  · intro pad L k a A B
    refine ⟨((biasWitness69 T hr).2.2 (embedPrefix70 pad k a) k).2,?_⟩
    exact (horizon70 P T (spike69 T r) pad L k a (r^2/8) (by positivity)
      (fun _ _ _ => ⟨_,spikePath70 P T hr _ _,le_rfl⟩)).1 L le_rfl

/-- A distinct locked pair and a two-flip obstruction with an unpatched student
that never emits the teacher's token. -/
def Loop70 (P : AttentionHubProfile H) (M : HubModel H) : Prop :=
  ∃ d u : Fin H.vocab,
    let T := fixed70 M (fun j => if j = d then 2 else 0)
    let S := spike69 T 1
    let F := spike69 T 3
    let hv := P.vocab_pos
    u ≠ d ∧ Distinct69 T S ∧ Distinct69 T F ∧
    ∀ c t, (∀ k, rolloutCtx70 S hv c t k = rolloutCtx70 T hv c t k ∧
      tok70 T hv c t k = d ∧ tok70 S hv c t k = d ∧
      tok70 T hv c t k ≠ u ∧ tok70 S hv c t k ≠ u ∧
      tok70 F hv c t k = u ∧ tok70 F hv c t k ≠ d ∧
      Path70 P T F (rolloutCtx70 T hv c t k) (t+k) 3) ∧
      ∀ s, ∃ k < 2, swapTok70 T F hv c t s k ≠ tok70 T hv c t k

theorem loopWitness70 (P : AttentionHubProfile H) (M : HubModel H) (big : 1 < H.vocab) :
    Loop70 P M := by
  let u : Fin H.vocab := ⟨0,P.vocab_pos⟩
  let d : Fin H.vocab := ⟨1,big⟩
  have ne : u ≠ d := fun e => Nat.zero_ne_one (congrArg Fin.val e)
  let T := fixed70 M (fun j => if j = d then 2 else 0)
  let S := spike69 T 1
  let F := spike69 T 3
  have flip (c t) : pick70 F P.vocab_pos c t = u := by
    apply wins70
    intro i hi
    have no : i.val ≠ 0 := fun e => hi (Fin.ext e)
    simp [F,spike69,perturbBiasLogits,T,fixedLogits70,no,ne,show u.val = 0 by rfl]
    split <;> norm_num
  refine ⟨d,u,ne,biasWitness69 T one_pos,biasWitness69 T (by norm_num),?_⟩
  intro c t
  have lock := cycleLock70 P T S c t 1 Nat.one_pos (fun _ => d)
    (fun _ => 2) (fun _ => 1) (by
      intro k
      refine ⟨Or.inl (spikePath70 P T one_pos _ _),by norm_num,?_⟩
      intro i hi
      simp [T,fixedLogits70,hi])
  refine ⟨fun k => ⟨(lock k).1,(lock k).2.2.1,(lock k).2.1,
    fun e => ne (e.symm.trans (lock k).2.2.1),fun e => ne (e.symm.trans (lock k).2.1),
    flip _ _,fun e => ne ((flip _ _).symm.trans e),spikePath70 P T (by norm_num) _ _⟩,?_⟩
  apply swapObstruction70 _ (i := 0) (j := 1) (by decide) (by decide)
  · rw [flip,(lock 0).2.2.1]
    exact ne
  · rw [flip,(lock 1).2.2.1]
    exact ne

/-! ## Transitive certificates -/

/-- Every disagreement spends at least its margin (under either `Path70` or terminal oscillation/sup-norm
`StepCert70`). Two disagreements defeat any single-token patch. -/
def SwapLaw70 (P : AttentionHubProfile H) (count : ℕ) : Prop :=
  ∀ (T S : HubModel H) (c : Context H.vocab) (t n : ℕ) (A : Finset ℕ) (γ R : ℕ → ℝ),
    let hv := P.vocab_pos
    A ⊆ range n → count ≤ A.card →
    (∀ k ∈ A, let x := rolloutCtx70 T hv c t k
              StepCert70 P T S x (t+k) (R k) ∧
              margin70 (evalLogits T.net x (t+k)) (tok70 T hv c t k) (γ k) ∧
              pick70 S hv x (t+k) ≠ tok70 T hv c t k) →
    (∀ k ∈ A, γ k ≤ R k) ∧
      ∀ s, ∃ k < n, swapTok70 T S hv c t s k ≠ tok70 T hv c t k

theorem swapLaw70 (P : AttentionHubProfile H) : SwapLaw70 P 2 := by
  intro T S c t n A γ R hv sub card h
  constructor
  · intro k hk
    obtain ⟨b,m,ne⟩ := h k hk
    exact le_of_not_gt fun gt => ne (marginSurvival70 hv (stepOsc70 b) (.inl ⟨m,gt⟩)).1
  · obtain ⟨i,hi,j,hj,ne⟩ := one_lt_card.mp card
    rcases lt_or_gt_of_ne ne with lt | gt
    · exact swapObstruction70 hv lt (mem_range.mp (sub hj)) (h i hi).2.2 (h j hj).2.2
    · exact swapObstruction70 hv gt (mem_range.mp (sub hi)) (h j hj).2.2 (h i hi).2.2

/-- Operational examples rooted in the same ready program. -/
def Operational70 (P : AttentionHubProfile H) (ok : ready H = true) : Prop :=
  Canonical70 P (canonicalModel H ok) ∧ Loop70 P (canonicalModel H ok) ∧ Sharp70 P

/-- The inherited Bridge69 already contains UniversalHubCert and BudgetLaw68. -/
def Bridge70 (P : AttentionHubProfile H) : Prop :=
  Bridge69 P ∧ Delimiter70 P ∧ Cycle70 P ∧ SwapLaw70 P 2 ∧ Stop70 P ∧
    Horizon70 P ∧ HeadEffort70 P ∧ Split70 P ∧ ∃ ok, Operational70 P ok

theorem universalTerminationBridge70 (H : HubSpec) (ok : ready H = true)
    (P : AttentionHubProfile H) : Bridge70 P := by
  have ch := readyChunkBounds ok
  have big : 1 < H.vocab := by omega
  exact ⟨universalCalibrationBridge69 H ok P, delimiter70 P, cycleLock70 P, swapLaw70 P,
    uniformStop70 P, horizon70 P, headEffort70 P, split70 P (canonicalModel H ok), ok,
    canonicalSpike70 P ok big, loopWitness70 P _ big, sharpFlip70 P (canonicalModel H ok)⟩

theorem eightTerminationStabilityBridge (H : HubSpec) (hf : H ∈ family8) :
    Bridge70 (profile8 H hf) :=
  universalTerminationBridge70 H (family8_ready H hf) _

theorem eightOperationalTerminationWitness70 (H : HubSpec) (hf : H ∈ family8) :
    Operational70 (profile8 H hf) (family8_ready H hf) :=
  ⟨canonicalSpike70 _ _ (family8_big H hf).2, loopWitness70 _ _ (family8_big H hf).2,
    sharpFlip70 _ (canonicalModel H (family8_ready H hf))⟩

section Pair
open Qwen4MoE35BTo12BTransport

/-- The two erased programs accept the same supplied geometry and arbitrary spectrum. -/
def qwen4Profile70 (src : Bool) (ω : Fin 32 → ℝ) : AttentionHubProfile (hub src) :=
  ⟨16,2,256,32,4096,ω,by cases src <;> decide,by decide,by decide,by decide,
    by decide,by decide,rfl,by cases src <;> decide⟩

theorem qwen4PairTerminationBridge70 (ω : Fin 32 → ℝ) :
    Bridge70 (qwen4Profile70 true ω) ∧ Bridge70 (qwen4Profile70 false ω) :=
  ⟨universalTerminationBridge70 _ pairReady.1 _, universalTerminationBridge70 _ pairReady.2.1 _⟩

end Pair

/-- Family count, sup-norm factor, Pinsker denominator, swap obstruction count,
critical reciprocal frequency, critical and bulk gaps, inherited wide slack. -/
def policyTuple70 : ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ :=
  (family8.length, 2, 2, 2, 50, 1, 6, policyTuple69.2.2.2.2.2.2.2)

theorem policyLedger70 : policyTuple70 = (8, 2, 2, 2, 50, 1, 6, 0) := rfl

theorem policyCertCoupling70 :
    family8.length = policyTuple70.1 ∧ family8.Nodup ∧
    (∀ H, ∀ hf : H ∈ family8, Bridge70 (profile8 H hf) ∧
      SwapLaw70 (profile8 H hf) policyTuple70.2.2.2.1) ∧
    (∀ {v : ℕ} (hv : 0 < v) (z y : RVec v) (d : Fin v) (γ δ : ℝ),
      (∀ i, |y i - z i| ≤ δ) → margin70 z d γ → policyTuple70.2.1 * δ < γ →
      greedyArgmax hv y = d ∧ margin70 y d (γ - policyTuple70.2.1 * δ)) ∧
    (∀ {H : HubSpec} (T S : HubModel H) (pad : Fin H.vocab) (L k : ℕ)
        (u : Fin k → Fin H.vocab) (κ : ℝ),
      let A := hubPrefixKernel70 T pad
      let B := hubPrefixKernel70 S pad
      0 ≤ κ → (∀ t < L, expected70 A B k u t ≤ κ) →
        trajTV A B L k u ≤ Real.sqrt (L * κ / policyTuple70.2.2.1)) ∧
    TwoRole70 (1 / policyTuple70.2.2.2.2.1) policyTuple70.2.2.2.2.2.1
      policyTuple70.2.2.2.2.2.2.1 (1/2) (5/353) ∧
    (∀ m V h : ℝ, 0 ≤ V → 0 ≤ h →
      WideCellVarianceCert.massScore policyTuple70.2.2.2.2.2.2.2 m V h = m) := by
  rw [policyLedger70]
  norm_num only [Nat.cast_ofNat, Nat.cast_one, Nat.cast_zero]
  refine ⟨rfl,family8_accounting.2.1,fun H hf =>
    ⟨eightTerminationStabilityBridge H hf,swapLaw70 _⟩,?_,?_,roleWitness70.1,?_⟩
  · exact fun hv _ _ _ _ _ b m r => linfSurvival70 hv b (.inl ⟨m,r⟩)
  · intro H T S pad L k u κ _ h
    exact (trajectory70 (strictKernel70 T pad) (strictKernel70 S pad) L h).2.2.2.1
  · intro m V h hv hh
    exact WideCellVarianceCert.massScoreZeroSlack (m := m) hv hh

end

end Chord.V80.AutoregressiveTerminationStability
