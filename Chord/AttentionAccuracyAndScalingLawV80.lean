-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.NativeMTPKernelV80
import Chord.Qwen38FlashNextTransportV73

namespace Chord.V80.AttentionAccuracyAndScalingLaw
noncomputable section
section Core
open Finset Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V73.Qwen38FlashNext
open Chord.V73.OneShotQwen25Dense (osc osc_nonneg)
open NativeMTPKernel DecodeRegimeOptimization

variable {v : ℕ}

/-- A strict winning margin above the pairwise perturbation preserves the greedy token. -/
theorem exactGreedyEquiv (hv : 0 < v) (z s : Fin v → ℝ) (R : ℝ)
    (h : ∀ i j, (s j - z j) - (s i - z i) ≤ R)
    (m : ∀ j, j ≠ greedyArgmax hv z → z j + R < z (greedyArgmax hv z)) :
    greedyArgmax hv z = greedyArgmax hv s := by
  by_contra hn
  linarith [(greedyArgmax_spec hv s).2 (greedyArgmax hv z),
    h (greedyArgmax hv z) (greedyArgmax hv s), m _ (Ne.symm hn)]

/-- Finite log ratio sum with totalized real division and logarithm. -/
def KL {α : Type} [Fintype α] (p q : α → ℝ) := ∑ i, p i * Real.log (p i / q i)

/-- For strictly positive laws, TV bounds reward drift and Pinsker bounds TV. -/
theorem rewardPin {α : Type} [Fintype α] (p q r : α → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (sp : ∑ i, p i = 1) (sq : ∑ i, q i = 1)
    (hr : ∀ i, 0 ≤ r i ∧ r i ≤ 1) :
    |∑ i, r i * p i - ∑ i, r i * q i| ≤ (∑ i, |p i - q i|) / 2 ∧
    (∑ i, |p i - q i|) / 2 ≤ Real.sqrt (KL p q / 2) := by
  constructor
  · have he : (∑ i, r i * p i) - ∑ i, r i * q i = ∑ i, (r i - 1/2) * (p i - q i) := by
      simp only [sub_mul, mul_sub, sum_sub_distrib, ← mul_sum, sp, sq]
      ring
    rw [he, sum_div]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
    rw [abs_mul, div_eq_inv_mul |p i - q i|]
    exact mul_le_mul_of_nonneg_right (abs_le.mpr (by constructor <;> linarith [hr i])) (abs_nonneg _)
  · let e := (Fintype.equivFin α).symm
    have h := pinskerFinite (fun i => p (e i)) (fun i => q (e i)) (fun i => hp _) (fun i => hq _)
      ((e.sum_comp p).trans sp) ((e.sum_comp q).trans sq)
    dsimp only at h
    rw [e.sum_comp (fun i => |p i - q i|), e.sum_comp (fun i => p i * Real.log (p i / q i))] at h
    apply Real.le_sqrt_of_sq_le
    unfold KL
    linarith

/-- Compare bounded rewards, TV, KL and the variance of the logit perturbation. -/
theorem probAccuracyGap (hv : 0 < v) (z s r : Fin v → ℝ) (R : ℝ)
    (h : ∀ i j, (s j - z j) - (s i - z i) ≤ R) (hr : ∀ i, 0 ≤ r i ∧ r i ≤ 1) :
    let D := osc hv (s - z)
    let t := (∑ i, |softmaxVec z i - softmaxVec s i|) / 2
    |∑ i, r i * softmaxVec z i - ∑ i, r i * softmaxVec s i| ≤ t ∧ t ≤ Real.tanh (D / 4) ∧
    t ≤ Real.sqrt (klSoftmax z s / 2) ∧ Real.sqrt (klSoftmax z s / 2) ≤ R / 4 ∧
    klSoftmax z s ≤ cPlus D * softmaxVar z (s - z) := by
  intro D t
  have hD : D ≤ R := by
    refine sub_le_iff_le_add.mpr (sup'_le _ _ fun j _ => ?_)
    refine sub_le_iff_le_add'.mp (le_inf' _ _ fun i _ => ?_)
    exact sub_le_iff_le_add'.mpr (sub_le_iff_le_add.mp (h i j))
  have hn : 0 ≤ D := osc_nonneg hv _
  obtain ⟨_, _, _, ht, _, hk, _⟩ := logit_oscillation_ce_tv_kl_cert hv z s
  obtain ⟨ha, hb⟩ := rewardPin _ _ r (softmaxVec_pos hv z) (softmaxVec_pos hv s)
    (sum_softmaxVec_eq_one hv z) (sum_softmaxVec_eq_one hv s) hr
  refine ⟨ha, ?_, hb, Real.sqrt_le_iff.mpr ⟨by linarith, ?_⟩, ?_⟩
  · simp_rw [abs_sub_comm (softmaxVec s _)] at ht
    exact (div_le_iff₀' (by norm_num : (0:ℝ) < 2)).mpr ht
  · change klSoftmax z s ≤ D ^ 2 / 8 at hk
    linarith [pow_le_pow_left₀ hn hD 2]
  · have hf := (fisherSharpSandwich hv z (s - z)).2
    rw [add_sub_cancel] at hf
    exact hf

/-- Every prefix has a strictly positive normalized next-token law. -/
def StrictKernel (P : PrefixKernel v) : Prop := ∀ k u, (∀ i, 0 < P k u i) ∧ ∑ i, P k u i = 1

/-- A strict kernel induces a strictly positive normalized word law. -/
theorem words (P : PrefixKernel v) (hp : StrictKernel P) (T k : ℕ) (u : Fin k → Fin v) :
    (∀ w, 0 < wordProb P T k u w) ∧ ∑ w, wordProb P T k u w = 1 := by
  induction T generalizing k with
  | zero => simp [wordProb]
  | succ T ih =>
    refine ⟨fun w => mul_pos ((hp k u).1 _) ((ih _ _).1 _), ?_⟩
    rw [← (Fin.consEquiv (fun _ : Fin (T+1) => Fin v)).sum_comp _, Fintype.sum_prod_type]
    simp only [wordProb, Fin.consEquiv, Equiv.coe_fn_mk, Fin.cons_zero, Fin.cons_succ, ← mul_sum,
      (ih _ _).2, mul_one, (hp k u).2]

/-- Sum conditional KL costs in expectation under the first kernel. -/
def chain (P Q : PrefixKernel v) : (T k : ℕ) → (Fin k → Fin v) → ℝ
  := Nat.rec (motive := fun _ => (k : ℕ) → (Fin k → Fin v) → ℝ)
    (fun _ _ => 0)
    (fun _ recT k u => KL (P k u) (Q k u) + ∑ i, P k u i * recT (k+1) (Fin.snoc u i))

/-- The zero horizon incurs no conditional cost. -/
theorem chain_zero (P Q : PrefixKernel v) (k : ℕ) (u : Fin k → Fin v) : chain P Q 0 k u = 0 := rfl

/-- The first step adds its cost and averages the continuation costs. -/
theorem chain_succ (P Q : PrefixKernel v) (T k : ℕ) (u : Fin k → Fin v) :
    chain P Q (T+1) k u = KL (P k u) (Q k u) + ∑ i, P k u i * chain P Q T (k+1) (Fin.snoc u i) := rfl

/-- Word KL equals the conditional cost for two strict kernels. -/
theorem chainRule (P Q : PrefixKernel v) (hp : StrictKernel P) (hq : StrictKernel Q) (T k : ℕ) (u : Fin k → Fin v) :
    KL (wordProb P T k u) (wordProb Q T k u) = chain P Q T k u := by
  induction T generalizing k with
  | zero => simp [KL, wordProb, chain_zero]
  | succ T ih =>
    rw [KL, ← (Fin.consEquiv (fun _ : Fin (T+1) => Fin v)).sum_comp _, Fintype.sum_prod_type,
      chain_succ, KL, ← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    simp only [wordProb, Fin.consEquiv, Equiv.coe_fn_mk, Fin.cons_zero, Fin.cons_succ, ← ih, KL]
    obtain ⟨ha, sa⟩ := words P hp T (k+1) (Fin.snoc u i)
    have hb := (words Q hq T (k+1) (Fin.snoc u i)).1
    conv_rhs => lhs; rw [← mul_one (P k u i * _), ← sa, mul_sum]
    rw [mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun w _ => ?_
    rw [mul_div_mul_comm, Real.log_mul (div_pos ((hp k u).1 i) ((hq k u).1 i)).ne'
      (div_pos (ha w) (hb w)).ne']
    ring

/-- Bound word reward drift by the square root of half the conditional cost. -/
theorem horizonAccuracyGap (P Q : PrefixKernel v) (hp : StrictKernel P) (hq : StrictKernel Q) (T k : ℕ)
    (u : Fin k → Fin v) (r : (Fin T → Fin v) → ℝ) (hr : ∀ w, 0 ≤ r w ∧ r w ≤ 1) :
    |∑ w, r w * wordProb P T k u w - ∑ w, r w * wordProb Q T k u w| ≤
      Real.sqrt (chain P Q T k u / 2) := by
  obtain ⟨a, b⟩ := words P hp T k u
  obtain ⟨c, d⟩ := words Q hq T k u
  obtain ⟨h, g⟩ := rewardPin _ _ r a c b d hr
  rw [← chainRule P Q hp hq]
  exact h.trans g

/-- Uniform bounds at each prefix length sum to a horizon bound. -/
theorem chainBudget (P Q : PrefixKernel v) (hp : StrictKernel P) (b : ℕ → ℝ)
    (h : ∀ k u, KL (P k u) (Q k u) ≤ b k) (T k : ℕ) (u : Fin k → Fin v) :
    chain P Q T k u ≤ ∑ t ∈ range T, b (t + k) := by
  induction T generalizing k with
  | zero => simp [chain_zero]
  | succ T ih =>
    rw [chain_succ, sum_range_succ', zero_add, add_comm (KL _ _)]
    refine add_le_add ?_ (h k u)
    refine (sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left
      (ih (k+1) (Fin.snoc u i)) ((hp k u).1 i).le)).trans ?_
    rw [← sum_mul, (hp k u).2, one_mul]
    simp only [Nat.add_assoc, Nat.add_comm 1 k, le_refl]

/-- Require sufficient margins along the reference greedy rollout. -/
def MarginPath (hv : 0 < v) (Z S : PrefixKernel v) :
    (T k : ℕ) → (Fin k → Fin v) → Prop
  := Nat.rec (motive := fun _ => (k : ℕ) → (Fin k → Fin v) → Prop)
    (fun _ _ => True)
    (fun _ recT k u =>
      let a := greedyArgmax hv (Z k u)
      (∃ R, (∀ i j, (S k u j - Z k u j) - (S k u i - Z k u i) ≤ R) ∧
        ∀ j, j ≠ a → Z k u j + R < Z k u a) ∧ recT (k+1) (Fin.snoc u a))

/-- The empty rollout requires no margins. -/
theorem MarginPath_zero (hv : 0 < v) (Z S : PrefixKernel v) (k : ℕ) (u : Fin k → Fin v) :
    MarginPath hv Z S 0 k u = True := rfl

/-- A successor checks the current margin and continues on the winning branch. -/
theorem MarginPath_succ (hv : 0 < v) (Z S : PrefixKernel v) (T k : ℕ) (u : Fin k → Fin v) :
    MarginPath hv Z S (T+1) k u = (
    let a := greedyArgmax hv (Z k u)
    (∃ R, (∀ i j, (S k u j - Z k u j) - (S k u i - Z k u i) ≤ R) ∧
      ∀ j, j ≠ a → Z k u j + R < Z k u a) ∧ MarginPath hv Z S T (k+1) (Fin.snoc u a)) := rfl

/-- Pathwise margins imply identical greedy rollouts. -/
theorem greedyPath (hv : 0 < v) (Z S : PrefixKernel v) (T k : ℕ) (u : Fin k → Fin v)
    (h : MarginPath hv Z S T k u) : greedyRollout hv Z T k u = greedyRollout hv S T k u := by
  induction T generalizing k with
  | zero => rfl
  | succ T ih =>
    rw [MarginPath_succ] at h
    obtain ⟨⟨R, hr, hm⟩, ht⟩ := h
    simp only [greedyRollout, ← exactGreedyEquiv hv _ _ R hr hm, ih _ _ ht]

open Chord.V73.GroupedPaged.Subquadratic AdaptiveRetrieval
/-- Declared adaptive work units for two settings, without timing claims. -/
def counts (t : ℕ) := (t, G t, splitCap (pages t) 1 1, rowUnits t 1 1,
  splitCap (pages t) 3 1, rowUnits t 3 1)
/-- Context lengths in the finite work ledger. -/
def sizes := [2048,8192,32768,131072,1048576]
/-- Arithmetic form of the work counts on the listed contexts. -/
def tally (t : ℕ) :=
  let n := pages t
  let d := depth t
  let f := levels n
  let r := nodes d n
  let w := t - 16*n + 2*r + 3*f + 15
  (t, G t, f, w, f+1, w+33)
/-- Evaluate the arithmetic table by reduction. -/
theorem pureLedger : sizes.map tally =
    [(2048,515,6,331,7,364),(8192,575,8,349,9,382),(32768,635,10,367,11,400),
     (131072,695,12,385,13,418),(1048576,785,15,412,16,445)] := rfl
/-- The adaptive counts agree with the arithmetic table on these five inputs. -/
theorem ledger : sizes.map counts = sizes.map tally := by decide
/-- Exact integer products used as work targets. -/
theorem targets : (128*1*1, 128*2*2, 128*3*3, 28*28, 10*16) =
    (128,512,1152,784,160) := rfl

open Real
/-- Bound selections and track rank and competitor conditions along retrieval paths. -/
theorem paths {m : ℕ} {N O : Cell} (a : ℕ → ℕ → Cell) (f : ℕ → AdaptiveRetrieval.Stage)
    (U : Cell → ℝ) (idn : Cell → ℕ) (c : ℕ → ℕ) (θ : ℝ)
    (ht : ∀ j ≤ m, Top U idn (f j))
    (hi : ∀ j ≤ m, Set.InjOn idn ((f j).frontier : Set Cell))
    (cap : ∀ j ≤ m, (f j).cap = N.card + c j)
    (start : ∀ i ∈ N, a i 0 ∈ (f 0).frontier)
    (link : ∀ i ∈ N, ∀ j < m, a i (j+1) ∈ (f (j+1)).frontier ↔ a i j ∈ (f j).selected)
    (leaf : ∀ i ∈ N, i ∈ a i m) (emit : ∀ u ∈ (f m).selected, u ⊆ O) :
    (∑ j ∈ range m, (f j).selected.card) ≤ m*N.card + ∑ j ∈ range m, c j ∧
    (f m).selected.card ≤ N.card + c m ∧
    (∀ i ∈ N, a i m ∈ (f m).selected ↔ ∀ j ≤ m,
      rank0 (f j).frontier U idn (a i j) < (f j).cap) ∧
    ((∀ i ∈ N, ∀ j ≤ m, θ ≤ U (a i j) ∧
      countIf (f j).frontier (fun v => v ≠ a i j ∧ θ ≤ U v) < (f j).cap) → N ⊆ O) := by
  have b (j) (h : j ≤ m) := (top_selected_card U idn _ (ht j h) (hi j h)).le.trans
    ((min_le_right _ _).trans_eq (cap j h))
  refine ⟨?_, b m le_rfl, fun i h => pathIff U idn f _ m ht (start i h) (link i h), ?_⟩
  · simpa [sum_add_distrib] using sum_le_sum (s := range m) fun j h => b j (mem_range.mp h).le
  · intro hc i h
    exact emit _ (path_sufficient_competitor_count U idn f (a i) m θ ht (start i h) (link i h)
      (fun j hj => (hc i h j hj).1) (fun j hj => (hc i h j hj).2)) (leaf i h)

/-- Exact background probability for two score levels using totalized division. -/
theorem dilution {N I : Cell} (h : N ⊆ I) (Δ : ℝ) :
    (∑ i ∈ I \ N, prob I (fun j => if j ∈ N then Δ else 0) i) =
      ((I.card - N.card : ℕ) : ℝ) / ((I.card - N.card : ℕ) + N.card * exp Δ) := by
  unfold prob mass
  rw [← sum_div, ← sum_sdiff h]
  simp +contextual [card_sdiff_of_subset h, sum_congr]

/-- The midpoint minimizes worst-case error for two symmetric alternatives. -/
theorem opaqueFloor (P B : ℕ) (h : 0 < P) (m y : ℝ) :
    let d := ((P-B : ℕ) : ℝ)/(13*P)
    d ≤ max |y-(m+d)| |y-(m-d)| ∧ max |m-(m+d)| |m-(m-d)| = d := by
  intro d
  have hd : 0 ≤ d := by unfold d; positivity
  constructor
  · rcases le_total y m with l | l
    · exact le_max_of_le_left (by linarith [neg_le_abs (y-(m+d))])
    · exact le_max_of_le_right (by linarith [le_abs_self (y-(m-d))])
  · simp [abs_of_nonneg hd]

/-- Bound omitted mass given retained peaks and a background ceiling. -/
theorem remaining {N O I : Cell} (h : N ⊆ O) (ho : O ⊆ I) (hn : N.Nonempty)
    (x : ℕ → ℝ) (Δ : ℝ) (peak : ∀ i ∈ N, Δ ≤ x i) (bg : ∀ i ∈ I \ O, x i ≤ 0) :
    (∑ i ∈ I \ O, prob I x i) ≤
      ((I.card - O.card : ℕ) : ℝ) / ((I.card - O.card : ℕ) + N.card * exp Δ) := by
  have hp : (0:ℝ) < N.card := Nat.cast_pos.mpr (card_pos.mpr hn)
  have a : mass (I \ O) x ≤ ((I.card - O.card : ℕ) : ℝ) := by
    simpa [mass, card_sdiff_of_subset ho] using sum_le_card_nsmul (I \ O) (fun i => exp (x i)) 1
      fun i hi => exp_le_one_iff.mpr (bg i hi)
  have b : N.card * exp Δ ≤ mass O x := by
    rw [← nsmul_eq_mul, ← sum_const]
    exact (sum_le_sum (fun i hi => exp_le_exp.mpr (peak i hi))).trans
      (sum_le_sum_of_subset_of_nonneg h fun i _ _ => (exp_pos (x i)).le)
  unfold prob
  rw [← sum_div, div_le_div_iff₀ (massPos ((hn.mono h).mono ho) x) (by positivity)]
  unfold mass
  rw [← sum_sdiff ho, mul_add, mul_add, mul_comm _ (∑ i ∈ I \ O, exp (x i))]
  exact add_le_add le_rfl (mul_le_mul a b (by positivity) (by positivity))

/-- Two four-entry pages with equal padded mass and opposite signed readouts. -/
theorem pagePair :
    let p : Fin 4 → ℝ := ![3, 1/3, 1, 1]
    let q : Fin 4 → ℝ := ![1, 1, 3, 1/3]
    let v : Fin 4 → ℝ := ![1, 1, -1, -1]
    let z := 12 + ∑ i, p i
    z = 12 + ∑ i, q i ∧ (∑ i, p i*v i)/z = 1/13 ∧
    (∑ i, q i*v i)/z = -1/13 ∧ (∑ i, |p i-q i|)/(2*z) = 2/13 := by
  norm_num [Fin.sum_univ_four]

/-- A reader insensitive to unseen signs incurs a worst-case error. -/
theorem hiddenPages {P : ℕ} (hp : 0 < P) (S : Finset (Fin P))
    (f : (Fin P → ℝ) → ℝ)
    (same : ∀ x, (∀ i, x i = 1 ∨ x i = -1) → (∀ i ∈ S, x i = 1) → f x = f (fun _ => 1)) :
    ∃ x : Fin P → ℝ, (∀ i, x i = 1 ∨ x i = -1) ∧
      ((P-S.card : ℕ) : ℝ)/(13*P) ≤ |f x - (∑ i, x i)/(13*P)| := by
  let x : Fin P → ℝ := fun i => if i ∈ S then 1 else -1
  let y : Fin P → ℝ := fun _ => 1
  let m : ℝ := S.card / (13*P : ℝ)
  let d := ((P-S.card : ℕ) : ℝ)/(13*P)
  have a : (∑ i, x i)/(13*P) = m-d := by
    unfold m d
    rw [← sub_div, ← sum_add_sum_compl S]
    rw [sum_congr rfl (g := fun _ => (1 : ℝ)) (fun i hi => by simp [x,hi]),
      sum_congr (s₁ := Sᶜ) rfl (g := fun _ => (-1 : ℝ)) (fun i hi => by simp [x,mem_compl.mp hi])]
    simp [card_compl, sub_eq_add_neg]
  have b : (∑ i, y i)/(13*P) = m+d := by
    unfold m d
    rw [← add_div, Nat.cast_sub (show S.card ≤ P by simpa using card_le_univ S)]
    simp [y]
  have h := (opaqueFloor P S.card hp m (f y)).1
  rcases le_max_iff.mp h with h | h
  · exact ⟨y, fun _ => Or.inl rfl, by rw [b]; exact h⟩
  · refine ⟨x, fun i => by unfold x; split <;> simp, ?_⟩
    rw [same x (fun i => by unfold x; split <;> simp) (by intro i hi; simp [x,hi]), a]
    exact h

/-- Bound the residual expression for positive context and budget. -/
theorem tableBound {T A : ℕ} (ht : 0 < T) {b : ℝ} (hb : 0 < b) :
    2 * (((T-A : ℕ) : ℝ) / (1 * exp (log (16*T))) * ((1/b)^2/16)) ≤
      1/(128*b^2) := by
  have hn : (0:ℝ) < T := by positivity
  have h : ((T-A : ℕ) : ℝ) ≤ T := by exact_mod_cast Nat.sub_le T A
  rw [exp_log (by positivity)]
  field_simp
  linarith

/-- Solve the two-level background mass inequality for the score gap. -/
theorem threshold {n k : ℝ} (hn : 0 < n) (hk : 0 < k) (Δ : ℝ)
    {ε : ℝ} (he : 0 < ε) (hl : ε < 1) :
    n / (n+k*exp Δ) ≤ ε ↔ log (n*(1-ε)/(ε*k)) ≤ Δ := by
  rw [log_le_iff_le_exp (by have := sub_pos.mpr hl; positivity),
    div_le_iff₀ (by positivity), div_le_iff₀ (by positivity)]
  constructor <;> intro h <;> linarith

/-- A stipulated power bound on width yields a squared rate for half the gap. -/
theorem smoothWidth {D C p : ℝ} {k : ℕ} (hd : 0 ≤ D)
    (hw : D ≤ C / (k : ℝ)^p) :
    DenseAttentionBridge.gap D / 2 ≤ (C^2/16) / (k : ℝ)^(2*p) := by
  rw [mul_comm 2 p, Real.rpow_mul (by positivity), Real.rpow_two]
  have h := pow_le_pow_left₀ hd hw 2
  rw [div_pow] at h
  rw [div_right_comm]
  linarith [DenseAttentionBridge.gapBound hd]

/-- Invert a power bound into an integer budget threshold. -/
theorem powerBudgetIff {C ε p : ℝ} {k : ℕ} (hc : 0 ≤ C) (he : 0 < ε)
    (hp : 0 < p) (hk : 0 < k) :
    C / (k : ℝ) ^ p ≤ ε ↔ ⌈(C / ε) ^ p⁻¹⌉₊ ≤ k := by
  rw [Nat.ceil_le, rpow_inv_le_iff_of_pos (by positivity) (by positivity) hp,
    div_le_iff₀ (by positivity), div_le_iff₀ he, mul_comm ε]

private theorem powerStrict {p u x : ℝ} (hp : 0 < p) (hu : 0 < u) (hx : 0 < x) (hne : u ≠ x) :
    (p+1)*u < u^(p+1) / x^p + p*x := by
  have h := one_add_mul_self_lt_rpow_one_add
    (show -1 ≤ u/x - 1 by linarith [div_pos hu hx])
    (sub_ne_zero.mpr (mt (div_eq_one_iff_eq hx.ne').mp hne))
    (show 1 < p + 1 by linarith)
  rw [add_sub_cancel, div_rpow hu.le hx.le, rpow_add_one hx.ne' p] at h
  have a := mul_lt_mul_of_pos_right h hx
  rw [← div_div, div_mul_cancel₀ _ hx.ne', add_mul, mul_assoc, sub_mul,
    div_mul_cancel₀ _ hx.ne'] at a
  linarith

/-- The unique positive real allocation minimizing the stated power cost. -/
theorem optimalHeadBudget {ι : Type} [Fintype ι] [Nonempty ι]
    (s C : ι → ℝ) (hc : ∀ i, 0 < s i * C i) {p B : ℝ} (hp : 0 < p) (hb : 0 < B) :
    let r := fun i => (s i * C i) ^ (p+1)⁻¹
    let t := B / ∑ i, r i
    let a := fun i => t * r i
    let E := fun b : ι → ℝ => ∑ i, s i * C i / (b i)^p
    (∀ i, 0 < a i) ∧ (∑ i, a i) = B ∧ E a = B / t^(p+1) ∧
    ∀ b : ι → ℝ, (∀ i, 0 < b i) → (∑ i, b i) ≤ B → a ≠ b → E a < E b := by
  intro r t a E
  have hr (i : ι) : 0 < r i := rpow_pos_of_pos (hc i) _
  have hS := sum_pos (s := univ) (fun i _ => hr i) univ_nonempty
  have ht : 0 < t := div_pos hb hS
  have ha (i : ι) : 0 < a i := mul_pos ht (hr i)
  have hs : (∑ i, a i) = B := by
    unfold a t
    rw [← mul_sum, div_mul_cancel₀ _ hS.ne']
  have eq (i : ι) : a i ^ (p+1) = t^(p+1) * (s i * C i) := by
    rw [show a i = t * r i from rfl, mul_rpow ht.le (hr i).le]
    exact congrArg _ (rpow_inv_rpow (hc i).le (by positivity))
  have iden (b : ι → ℝ) : (∑ i, a i ^ (p+1) / b i ^ p) = E b * t^(p+1) := by
    simp_rw [eq, mul_div_assoc (t^(p+1)), ← mul_sum, mul_comm (t^(p+1))]
    rfl
  have hE : E a = B / t^(p+1) := by
    rw [eq_div_iff (by positivity), ← iden, ← hs]
    refine sum_congr rfl fun i _ => ?_
    rw [rpow_add_one (ha i).ne', mul_div_cancel_left₀ _ (rpow_pos_of_pos (ha i) _).ne']
  refine ⟨ha, hs, hE, ?_⟩
  intro b hx hB hne
  have lt (i : ι) := powerStrict hp (ha i) (hx i)
  obtain ⟨j, hj⟩ := Function.ne_iff.mp hne
  have h : (∑ i, (p+1)*a i) < ∑ i, (a i ^ (p+1) / b i ^ p + p*b i) := by
    refine sum_lt_sum (fun i _ => ?_) ⟨j, mem_univ j, lt j hj⟩
    by_cases he : a i = b i
    · rw [← he, rpow_add_one (ha i).ne', mul_div_cancel_left₀ _ (rpow_pos_of_pos (ha i) _).ne']
      linarith
    exact (lt i he).le
  rw [sum_add_distrib, ← mul_sum, hs, ← mul_sum, iden] at h
  rw [hE, div_lt_iff₀ (by positivity)]
  linarith [mul_le_mul_of_nonneg_left hB hp.le]

/-- Opposite pairing strictly improves on the mean of two pairings. -/
theorem adaptiveSwap {m M e E : ℝ} (hm : m < M) (he : e < E) :
    2 * (M*e + m*E) < (M*e + m*E) + (m*e + M*E) := by
  linarith [mul_pos (sub_pos.mpr hm) (sub_pos.mpr he)]

/-- A two-coordinate example with strict KL separation for large width. -/
theorem adaptiveKL (D : ℝ) (hD : 100 ≤ D) :
    let t := DenseAttentionBridge.gap D / 4
    let x : Fin 2 → ℝ := ![t, 0]
    Chord.V70.klSoftmax x ![t, DenseAttentionBridge.fitted 0 (2*D) 0] <
      Chord.V70.klSoftmax x ![DenseAttentionBridge.fitted t D t, 0] := by
  intro t x
  have h := BridgeTailTightening.budgetOne D hD
  dsimp only at h
  obtain ⟨ht, _, _, hu, _, _, _, _, _, _, hb, _, hg, _⟩ := h
  have hp : 10 ≤ t := by unfold t; linarith only [ht,hD]
  have hu' : 18 / t < t / 2 := by
    rw [div_lt_iff₀ (by linarith only [hp] : 0 < t)]
    nlinarith only [hp]
  exact hg.trans_lt ((hu.trans_lt hu').trans_le hb)

/-- A query-dependent selection beats each fixed selection on some query under the hit hypothesis. -/
theorem staticMiss {Q : Type} {G : Cells} (w : Q → Cell → ℝ)
    (pick : Q → Cells) (τ : ℝ) (B : ℕ)
    (nn : ∀ q u, 0 ≤ w q u)
    (cap : ∀ q, pick q ⊆ G ∧ (pick q).card = B ∧ (∑ u ∈ G \ pick q, w q u) ≤ τ)
    (hit : ∀ A : Cells, A ⊆ G → A.card = B → ∃ q, ∃ u ∈ G \ A, τ < w q u)
    (A : Cells) (ha : A ⊆ G) (hb : A.card = B) :
    ∃ q, (pick q).card = A.card ∧ (∑ u ∈ G \ pick q, w q u) < ∑ u ∈ G \ A, w q u := by
  obtain ⟨q,u,hu,h⟩ := hit A ha hb
  exact ⟨q, (cap q).2.1.trans hb.symm, ((cap q).2.2.trans_lt h).trans_le
    (single_le_sum (f := w q) (fun i _ => nn q i) hu)⟩

open ParetoHub ExecutableHub DenseAttentionBridge BridgeTailTightening
open DenseAttentionBridge renaming gap → excess

/-- A covered row with certified score, value and mass bounds. -/
structure Charge (d T : ℕ) where
  /-- Row under study. -/
  a : Row d T
  /-- Upper bounds on both cell masses. -/
  p : Cell → ℝ
  /-- Uniform half-gap bound. -/
  r : ℝ
  /-- Value magnitude bound. -/
  M : ℝ
  /-- Nonnegative radius. -/
  hr : 0 ≤ r
  /-- Nonnegative magnitude bound. -/
  hm : 0 ≤ M
  /-- Value bound on live positions. -/
  hv : ∀ i < T, |a.v i| ≤ M
  /-- Half-gap bound on each cell. -/
  he : ∀ u ∈ a.cells, excess (a.width u)/2 ≤ r
  /-- Mass bounds before and after fitting. -/
  hp : let f := fun i => dot a.q (a.k i)
       ∀ u ∈ a.cells, cellMass (fun i : Fin T => f i) u ≤ p u ∧
         cellMass (fun i : Fin T => approxScore a.cells a.lo a.width f i) u ≤ p u

/-- Smaller of the uniform and mass-weighted row drift bounds. -/
def fee {d T : ℕ} (b : Charge d T) :=
  min (2*Real.tanh (b.r/2)*b.M)
    (2*weighted b.a.cells b.p (fun u => excess (b.a.width u)/2)*b.M)

/-- Inherit hub certificates and propagate row fees under supplied layer sensitivities. -/
theorem sevenAttentionAccuracyBridge (H : HubSpec) (h : H ∈ family) :
    Certified H ∧ Nonempty (HubModel H) ∧ TailTightened H ∧
    ∀ (T L : ℕ) (_ : 0 < T) (hv : 0 < H.vocab) (b : ℕ → Charge H.d T)
      (z : ℕ → Fin H.vocab → ℝ) (J e : ℕ → ℝ),
      (∀ l < L, 0 ≤ J l) →
      (∀ l < L, ∀ i j, (z (l+1) j - z (l+1) i) - (z l j - z l i) ≤
        J l * |drift (b l).a| + e l) →
      let R := ∑ l ∈ range L, (J l * fee (b l) + e l)
      let w := greedyArgmax hv (z 0)
      ((∀ j, j ≠ w → z 0 j + R < z 0 w) → w = greedyArgmax hv (z L)) ∧
      Real.sqrt (klSoftmax (z 0) (z L)/2) ≤ R/4 ∧
      ∀ r : Fin H.vocab → ℝ, (∀ i, 0 ≤ r i ∧ r i ≤ 1) →
        |∑ i, r i * softmaxVec (z 0) i - ∑ i, r i * softmaxVec (z L) i| ≤ R/4 := by
  obtain ⟨c,a,t⟩ := sevenTailBridge H h
  refine ⟨c,a,t,?_⟩
  intro T L ht hv b z J e hj step R w
  have bd (x : Charge H.d T) : |drift x.a| ≤ fee x :=
    (rowLaw ht x.a x.p x.r x.M x.hr x.hm x.hv x.he x.hp).2.2.2
  have oscB (i j) : (z L j - z 0 j) - (z L i - z 0 i) ≤ R := by
    rw [show z L j - z 0 j - (z L i - z 0 i) = (z L j - z L i) - (z 0 j - z 0 i) by ring,
      ← sum_range_sub (fun l => z l j - z l i)]
    refine sum_le_sum fun l hl => ?_
    have hlt := mem_range.mp hl
    exact (step l hlt i j).trans
      (add_le_add_left (mul_le_mul_of_nonneg_left (bd _) (hj l hlt)) _)
  refine ⟨exactGreedyEquiv hv _ _ R oscB,
    (probAccuracyGap hv _ _ (fun _ => 0) R oscB (by simp)).2.2.2.1, fun r hr => ?_⟩
  obtain ⟨u,_,v,w',_⟩ := probAccuracyGap hv _ _ r R oscB hr
  exact u.trans (v.trans w')

/-- The fitted score stays below the upper endpoint of its enclosure. -/
theorem fitUpper {l w x : ℝ} (hl : l ≤ x) (hu : x ≤ l+w) :
    fitted l w x ≤ l+w := by
  have hw : 0 ≤ w := by linarith
  have hn := (abs_nonneg _).trans (fit hl hu).1
  rcases hw.eq_or_lt with h | h
  · simp [← h, show x = l by linarith, fitted, excess, DenseAttentionBridge.slope]
  have hs : 0 < DenseAttentionBridge.slope w := by
    rw [DenseAttentionBridge.slope, ite_eq_right h.ne']
    exact div_pos (sub_pos.mpr (one_lt_exp_iff.mpr h)) h
  have a := mul_le_mul_of_nonneg_left (show x-l ≤ w by linarith) hs.le
  rw [show DenseAttentionBridge.slope w * w = exp w - 1 by
    rw [DenseAttentionBridge.slope, ite_eq_right h.ne', div_mul_cancel₀ _ h.ne']] at a
  have hp := mul_nonneg hs.le (sub_nonneg.mpr hl)
  unfold fitted
  linarith [(log_le_iff_le_exp (by linarith : 0 < 1 + DenseAttentionBridge.slope w*(x-l))).mpr
    (show 1 + DenseAttentionBridge.slope w*(x-l) ≤ exp w by linarith)]

/-- Bound KL, TV and fee from exact cells and residual mass caps using totalized division. -/
theorem needleResidual {d T k A : ℕ} (ht : 0 < T) (b : Charge d T)
    (D : Cells) (Δ σ : ℝ) (ho : D ⊆ b.a.cells)
    (exactW : ∀ u ∈ D, b.a.width u = 0)
    (closed : ∀ u ∈ b.a.cells \ D, b.a.width u ≤ σ ∧
      b.p u ≤ u.card / (k * exp Δ))
    (count : ∑ u ∈ b.a.cells \ D, u.card = T-A) :
    let f := fun i => dot b.a.q (b.a.k i)
    let x := fun i : Fin T => f i
    let y := fun i : Fin T => approxScore b.a.cells b.a.lo b.a.width f i
    let W := ((T-A : ℕ) : ℝ) / (k * exp Δ) * (σ^2/16)
    klSoftmax x y ≤ 2*W ∧ (∑ i, |softmaxVec y i - softmaxVec x i|)/2 ≤ W ∧
      fee b ≤ 2*W*b.M := by
  intro f x y W
  have w : weighted b.a.cells b.p (fun u => excess (b.a.width u)/2) ≤ W := by
    unfold weighted W
    rw [← sum_sdiff ho, sum_eq_zero (s := D) (fun u hu => by
      simp [exactW u hu, excess, DenseAttentionBridge.slope]), add_zero,
      ← count, Nat.cast_sum, sum_div, sum_mul]
    refine sum_le_sum fun u hu => ?_
    have hm := (mem_sdiff.mp hu).1
    obtain ⟨i,hi⟩ := b.a.cover.live u hm
    have t := fit (b.a.sound u hm i hi).1 (b.a.sound u hm i hi).2
    have h0 : 0 ≤ b.a.width u := by linarith [b.a.sound u hm i hi]
    have hw := pow_le_pow_left₀ h0 (closed u hu).1 2
    exact mul_le_mul (closed u hu).2 (t.2.1.trans (by gcongr))
      ((abs_nonneg _).trans t.1) (by positivity)
  have h := rowLaw ht b.a b.p b.r b.M b.hr b.hm b.hv b.he b.hp
  exact ⟨(h.2.1.trans (min_le_right _ _)).trans (by gcongr), h.2.2.1.trans w,
    (min_le_right _ _).trans (by have := b.hm; gcongr)⟩

end Core

open Finset

section
open Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V73.Qwen38FlashNext
open DecodeRegimeOptimization NativeMTPKernel PromptSubcircuitAndMTP
variable {v : ℕ}

/-- Range of a vector on a nonempty finite vocabulary. -/
def width (hv : 0 < v) (u : Fin v → ℝ) : ℝ :=
  let ne : (univ : Finset (Fin v)).Nonempty := ⟨⟨0,hv⟩, mem_univ _⟩
  univ.sup' ne u - univ.inf' ne u

/-- Divide logits by temperature using totalized real division. -/
def cool (τ : ℝ) (z : Fin v → ℝ) := fun i => z i / τ

/-- Positive temperature rescales width inversely. -/
theorem width_cool (hv : 0 < v) {τ : ℝ} (ht : 0 < τ) (u : Fin v → ℝ) :
    width hv (cool τ u) = width hv u / τ := by
  let ne : (univ : Finset (Fin v)).Nonempty := ⟨⟨0,hv⟩, mem_univ _⟩
  unfold width
  rw [sub_div]
  exact congrArg₂ (· - ·) (map_finset_sup' (OrderIso.divRight₀ τ ht) ne u).symm
    (map_finset_inf' (OrderIso.divRight₀ τ ht) ne u).symm

/-- Bound KL and TV for a perturbation before temperature scaling. -/
theorem temperature (hv : 0 < v) {τ : ℝ} (ht : 0 < τ) (z u : Fin v → ℝ) :
    let R := width hv u
    let P := tempSoftmax τ z
    let Q := tempSoftmax τ (z + u)
    let K := klSoftmax (cool τ z) (cool τ (z + u))
    K ≤ min (R^2 / (8*τ^2)) (cPlus (R/τ) * softmaxVar (cool τ z) (cool τ u)) ∧
    tv P Q ≤ Real.tanh (R/(4*τ)) ∧ tv P Q ≤ R/(4*τ) := by
  let x := cool τ z
  let y := cool τ u
  have add : cool τ (z + u) = x + y := by ext i; exact add_div _ _ _
  have diff : (fun i => (x + y) i - x i) = y := by ext i; simp
  have h := logit_oscillation_ce_tv_kl_cert hv x (x + y)
  dsimp only at h
  rw [diff] at h
  have f : klSoftmax x (x+y) ≤ cPlus (width hv y) * softmaxVar x y :=
    (fisherSharpSandwich hv x y).2
  have s : width hv y = width hv u / τ := width_cool hv ht u
  have kn : klSoftmax x (x+y) ≤ width hv y ^ 2 / 8 := h.2.2.2.2.2.1
  have t : ∑ i, |softmaxVec (x+y) i - softmaxVec x i| ≤
      2 * Real.tanh (width hv y / 4) := h.2.2.2.1
  have pos : 0 ≤ width hv y := h.1
  have pk : 2 * ((1/2 : ℝ) * ∑ i, |softmaxVec x i - softmaxVec (x+y) i|)^2 ≤
      klSoftmax x (x+y) := pinskerFinite _ _ (softmaxVec_pos hv _) (softmaxVec_pos hv _)
        (sum_softmaxVec_eq_one hv _) (sum_softmaxVec_eq_one hv _)
  change klSoftmax x (cool τ (z+u)) ≤ _ ∧ tv (softmaxVec x) (softmaxVec (cool τ (z+u))) ≤ _ ∧
    tv (softmaxVec x) (softmaxVec (cool τ (z+u))) ≤ _
  rw [add, show width hv u / (4*τ) = width hv u / τ / 4 by ring, ← s]
  refine ⟨le_min ?_ f, ?_, ?_⟩
  · rw [s, div_pow] at kn
    convert kn using 1; ring
  · simp_rw [abs_sub_comm (softmaxVec (x+y) _) (softmaxVec x _)] at t
    unfold tv
    linarith
  · unfold tv
    nlinarith [pk.trans kn, sum_nonneg (s := univ) (fun i _ => abs_nonneg (softmaxVec x i - softmaxVec (x+y) i))]

end

section
open Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V73.Qwen38FlashNext
open DecodeRegimeOptimization NativeMTPKernel PromptSubcircuitAndMTP
variable {v : ℕ}

/-- Enumerate a restriction in increasing token order. -/
def onSet (S : Finset (Fin v)) (x : Fin v → ℝ) := fun i => x (S.orderEmbOfFin rfl i)

/-- Summing the restriction equals summing over the original set. -/
theorem sum_onSet (S : Finset (Fin v)) (x : Fin v → ℝ) :
    ∑ i, onSet S x i = ∑ i ∈ S, x i := by
  rw [sum_subtype S (fun i => Iff.rfl : ∀ i, i ∈ S ↔ i ∈ S)]
  exact (S.orderIsoOfFin rfl).toEquiv.sum_comp (fun i => x i.val)

/-- A normalized slice agrees on its support with the restricted softmax. -/
theorem slice_on (hv : 0 < v) (S : Finset (Fin v)) (x : Fin v → ℝ) (i : Fin S.card) :
    sliced S x (S.orderEmbOfFin rfl i) = softmaxVec (onSet S x) i := by
  have pos := sum_pos (s := univ) (fun j _ => Real.exp_pos (x j)) ⟨⟨0,hv⟩, mem_univ _⟩
  unfold sliced restrictRow
  rw [ite_eq_left (S.orderEmbOfFin_mem rfl i)]
  unfold softmaxVec
  rw [← sum_div, div_div_div_cancel_right₀ pos.ne', ← sum_onSet S (fun i => Real.exp (x i))]
  rfl

/-- Losing a positive token makes the forward cost infinite. -/
theorem supportLoss (hv : 0 < v) (S T : Finset (Fin v)) (x y : Fin v → ℝ)
    {i : Fin v} (a : i ∈ S) (b : i ∉ T) :
    forwardCost (sliced S x) (sliced T y) = ⊤ := by
  unfold forwardCost
  apply ite_eq_right
  intro h
  apply h i
  · simp only [sliced, restrictRow, ite_eq_left a]
    exact (div_pos (softmaxVec_pos hv x i)
      (sum_pos (fun j _ => softmaxVec_pos hv x j) ⟨i,a⟩)).ne'
  · simp [sliced, restrictRow, b]

/-- Reduce a common-support sum when the integrand vanishes at two zeros. -/
theorem sliceSum (hv : 0 < v) (S : Finset (Fin v)) (x y : Fin v → ℝ)
    (f : ℝ → ℝ → ℝ) (hf : f 0 0 = 0) :
    ∑ i, f (sliced S x i) (sliced S y i) =
    ∑ i, f (softmaxVec (onSet S x) i) (softmaxVec (onSet S y) i) := by
  rw [← sum_subset (subset_univ S) (fun i _ hi => by simp [sliced, restrictRow, hi, hf]),
    ← sum_onSet]
  exact sum_congr rfl fun i _ => congrArg₂ f (slice_on hv S x i) (slice_on hv S y i)

/-- Bound forward cost and TV on a fixed nonempty support. -/
theorem sameSet (hv : 0 < v) {τ : ℝ} (ht : 0 < τ) (S : Finset (Fin v))
    (hs : S.Nonempty) (z u : Fin v → ℝ) :
    let p := sliced S (cool τ z)
    let q := sliced S (cool τ (z+u))
    let R := width (card_pos.mpr hs) (onSet S u)
    forwardCost p q ≤ ↑(R^2 / (8*τ^2) : ℝ) ∧ tv p q ≤ R/(4*τ) := by
  intro p q R
  have h := temperature (card_pos.mpr hs) ht (onSet S z) (onSet S u)
  constructor
  · have supp : ∀ i, p i ≠ 0 → q i ≠ 0 := by
      intro i hi
      by_cases a : i ∈ S
      · simp only [q, sliced, restrictRow, ite_eq_left a]
        exact (div_pos (softmaxVec_pos hv _ i)
          (sum_pos (fun j _ => softmaxVec_pos hv _ j) hs)).ne'
      · simp [p, sliced, restrictRow, a] at hi
    unfold forwardCost
    rw [ite_eq_left supp, WithTop.coe_le_coe]
    unfold Chord.V73.OneShotQwen35.divg p q
    rw [sliceSum hv S _ _ (fun a b => a * Real.log (a/b)) (by simp)]
    exact h.1.trans (min_le_left _ _)
  · unfold tv p q
    rw [sliceSum hv S _ _ (fun a b => |a-b|) (by simp)]
    exact h.2.2

end

section NativeCuts
open Chord.V73.UnifiedRep NativeMTPKernel
variable {n : ℕ} {c : Rule} {E B S : Finset (Fin n)} {z y : RVec n} {a b : ℝ}

/-- Every selected token precedes each outside competitor. -/
def Leads (z : RVec n) (S E : Finset (Fin n)) : Prop :=
  ∀ i ∈ S, ∀ j ∈ E, j ∉ S → ahead z i j

/-- A strict gap above the shift range preserves precedence. -/
theorem leads_of_gap (h : ∀ i ∈ E, a ≤ y i - z i ∧ y i - z i ≤ b) (hs : S ⊆ E)
    (hg : ∀ i ∈ S, ∀ j ∈ E, j ∉ S → z j + (b - a) < z i) :
    Leads z S E ∧ Leads y S E := by
  have aux (i) (hi : i ∈ S) := h i (hs hi)
  constructor <;> intro i hi j hj hj' <;> left <;> linarith [aux i hi, h j hj, hg i hi j hj hj']

open scoped Classical in
private theorem before_subset (ho : Leads z S E) {i : Fin n} (hi : i ∈ S) :
    (E.filter fun j => ahead z j i) ⊆ S.erase i := by
  classical
  intro j hj
  obtain ⟨he, ha⟩ := mem_filter.mp hj
  refine mem_erase.mpr ⟨fun heq => by subst j; simp [ahead] at ha, ?_⟩
  by_contra hn
  have hr := ho i hi j he hn
  unfold ahead at ha hr
  rcases ha with h | ⟨h, hl⟩ <;> rcases hr with g | ⟨g, gl⟩ <;> first | linarith | omega

/-- Identify the first filtering stage from rank separation and size. -/
theorem stage_cut (hm : c.m = 0) (hs : S ⊆ E)
    (hk : (0 < c.k ∧ S.card = c.k) ∨ (c.k = 0 ∧ S = E)) (ho : Leads z S E) :
    stage c E z = S := by
  classical
  ext i
  rw [stage, mem_filter]
  constructor
  · rintro ⟨he, hr, _⟩
    by_contra hn
    have hsub : S ⊆ E.filter fun j => ahead z j i :=
      fun j hj => mem_filter.mpr ⟨hs hj, ho j hj i he hn⟩
    rcases hk with hk | ⟨_, rfl⟩
    · have := card_le_card hsub
      omega
    · exact hn he
  · intro hi
    refine ⟨hs hi, ?_, fun j _ => by rw [hm, zero_mul]; exact (Real.exp_pos _).le⟩
    rcases hk with hk | hk
    · exact Or.inr (((card_le_card (before_subset ho hi)).trans_lt
        (card_lt_card (erase_ssubset hi))).trans_eq hk.2)
    · exact Or.inl hk.1

/-- Unnormalized exponential mass of a token set. -/
def weight (z : RVec n) (S : Finset (Fin n)) := ∑ j ∈ S, Real.exp (z j)

/-- Sufficient mass and strict deletion tests determine the retained set. -/
theorem kept_cut (hb : stage c E z = B) (hs : S ⊆ B) (ho : Leads z S B)
    (hh : c.p * weight z B ≤ weight z S)
    (hl : ∀ i ∈ S, weight z (S.erase i) < c.p * weight z B) :
    kept c E z = S := by
  classical
  ext i
  simp only [kept, hb, mem_filter]
  constructor
  · rintro ⟨hi, hlt⟩
    by_contra hn
    exact hlt.not_ge (hh.trans (sum_le_sum_of_subset_of_nonneg
      (fun j hj => mem_filter.mpr ⟨hs hj, ho j hj i hi hn⟩) (fun _ _ _ => (Real.exp_pos _).le)))
  · intro hi
    exact ⟨hs hi, (sum_le_sum_of_subset_of_nonneg (before_subset ho hi)
      (fun _ _ _ => (Real.exp_pos _).le)).trans_lt (hl i hi)⟩

/-- A unit nucleus threshold keeps the entire stage. -/
theorem kept_at_one (hp : c.p = 1) (hb : stage c E z = S) : kept c E z = S := by
  apply kept_cut hb (Subset.refl _) (fun _ _ _ hj hn => False.elim (hn hj))
  · rw [hp, one_mul]
  · intro i hi
    rw [hp, one_mul, weight, weight, ← sum_erase_add _ _ hi]
    exact lt_add_of_pos_right _ (Real.exp_pos _)

/-- A strict cut gap preserves pure top-k selection. -/
theorem topK_stable (hm : c.m = 0) (hp : c.p = 1) (hk : 0 < c.k) (hs : S ⊆ E) (hc : S.card = c.k)
    (h : ∀ i ∈ E, a ≤ y i - z i ∧ y i - z i ≤ b)
    (hg : ∀ i ∈ S, ∀ j ∈ E, j ∉ S → z j + (b - a) < z i) :
    kept c E z = S ∧ kept c E y = S := by
  obtain ⟨ho, ho'⟩ := leads_of_gap h hs hg
  exact ⟨kept_at_one hp (stage_cut hm hs (.inl ⟨hk, hc⟩) ho),
    kept_at_one hp (stage_cut hm hs (.inl ⟨hk, hc⟩) ho')⟩

private theorem odds_bounds (h : ∀ i ∈ B, a ≤ y i - z i ∧ y i - z i ≤ b) (hs : S ⊆ B) (c : Rule) :
    Real.exp a * ((1 - c.p) * weight z S - Real.exp (b - a) * c.p * weight z (B \ S)) ≤
      weight y S - c.p * weight y B ∧
    weight y S - c.p * weight y B ≤
      Real.exp a * (Real.exp (b - a) * (1 - c.p) * weight z S - c.p * weight z (B \ S)) := by
  have bd (A : Finset (Fin n)) (ha : A ⊆ B) :
      Real.exp a * weight z A ≤ weight y A ∧ weight y A ≤ Real.exp b * weight z A := by
    simp only [weight, mul_sum]
    constructor <;> apply sum_le_sum <;> intro i hi <;> rw [← Real.exp_add, Real.exp_le_exp] <;>
      linarith [h i (ha hi)]
  have split : weight y (B \ S) + weight y S = weight y B := sum_sdiff hs
  have ep : Real.exp b = Real.exp a * Real.exp (b - a) := by rw [← Real.exp_add]; ring_nf
  have u := bd S hs
  have d := bd (B \ S) sdiff_subset
  rw [ep] at u d
  rw [← split]
  have hp := sub_nonneg.mpr c.hp1
  constructor
  · linarith only [mul_le_mul_of_nonneg_left u.1 hp, mul_le_mul_of_nonneg_left d.2 c.hp.le]
  · linarith only [mul_le_mul_of_nonneg_left u.2 hp, mul_le_mul_of_nonneg_left d.1 c.hp.le]

/-- Gap and mass slack preserve the nucleus within a common stage. -/
theorem nucleus_stable (hb : stage c E z = B) (hb' : stage c E y = B)
    (hs : S ⊆ B) (hab : a ≤ b) (h : ∀ i ∈ B, a ≤ y i - z i ∧ y i - z i ≤ b)
    (hg : ∀ i ∈ S, ∀ j ∈ B, j ∉ S → z j + (b - a) < z i)
    (hh : Real.exp (b - a) * c.p * weight z (B \ S) ≤ (1 - c.p) * weight z S)
    (hl : ∀ i ∈ S, Real.exp (b - a) * (1 - c.p) * weight z (S.erase i) <
      c.p * weight z (B \ S.erase i)) : kept c E z = S ∧ kept c E y = S := by
  have aux {w : RVec n} {l u : ℝ} (hw : stage c E w = B) (ho : Leads w S B)
      (he : u - l = b - a) (hd : ∀ i ∈ B, l ≤ w i - z i ∧ w i - z i ≤ u) : kept c E w = S := by
    apply kept_cut hw hs ho
    · have t := (odds_bounds hd hs c).1
      rw [he] at t
      exact sub_nonneg.mp ((mul_nonneg (Real.exp_pos l).le (sub_nonneg.mpr hh)).trans t)
    · intro i hi
      have t := (odds_bounds hd ((erase_subset i S).trans hs) c).2
      rw [he] at t
      exact sub_neg.mp (t.trans_lt (mul_neg_of_pos_of_neg (Real.exp_pos l) (sub_neg.mpr (hl i hi))))
  obtain ⟨ho, ho'⟩ := leads_of_gap h hs hg
  exact ⟨aux hb ho (sub_zero (b - a)) (fun _ _ => by constructor <;> linarith), aux hb' ho' rfl h⟩

/-- Pure top-one rule. -/
def topOne : Rule := ⟨1, 0, 1, le_rfl, zero_le_one, zero_lt_one, le_rfl⟩
/-- Half-mass nucleus rule without an initial rank cap. -/
def nucleusHalf : Rule := ⟨0, 0, 1 / 2, le_rfl, zero_le_one, by norm_num, by norm_num⟩

private theorem binary_cut (z : RVec 2) (i : Fin 2) (hm : ∀ j, j ≠ i → z j < z i) :
    greedyArgmax (by decide : 0 < 2) z = i ∧
    kept topOne univ z = {i} ∧ kept nucleusHalf univ z = {i} := by
  have ho : Leads z {i} univ := by
    intro k hk j _ hn
    rw [mem_singleton.mp hk]
    exact .inl (hm j (by simpa using hn))
  refine ⟨(greedyMarginStable _ (le_refl 0) z z (by simp) i (by simpa using hm)).2.1,
    kept_at_one rfl (stage_cut rfl (subset_univ _) (.inl ⟨Nat.one_pos, card_singleton i⟩) ho), ?_⟩
  have hb : stage nucleusHalf univ z = univ :=
    stage_cut rfl (subset_univ _) (.inr ⟨rfl, rfl⟩) (fun _ _ j hj hn => (hn hj).elim)
  apply kept_cut hb (subset_univ _) ho
  · simp only [weight, nucleusHalf, Fin.sum_univ_two, sum_singleton]
    have ht (j : Fin 2) : Real.exp (z j) ≤ Real.exp (z i) :=
      Real.exp_le_exp.mpr ((eq_or_ne j i).elim (fun he => he ▸ le_rfl) (fun hn => (hm j hn).le))
    linarith [ht 0, ht 1]
  · intro j hj
    rw [mem_singleton.mp hj, erase_singleton, weight, sum_empty]
    exact mul_pos nucleusHalf.hp (sum_pos (fun _ _ => Real.exp_pos _) ⟨i, mem_univ _⟩)

open PromptSubcircuitAndMTP in
/-- Binary logits can flip both rules while attaining the temperature TV bound. -/
theorem native_flips {τ R : ℝ} (ht : 0 < τ) (hr : 0 < R) :
    let z : RVec 2 := ![R/4, -(R/4)]
    let y : RVec 2 := ![-(R/4), R/4]
    (greedyArgmax (by decide : 0 < 2) z = 0 ∧
      kept topOne univ z = {0} ∧ kept nucleusHalf univ z = {0}) ∧
    (greedyArgmax (by decide : 0 < 2) y = 1 ∧
      kept topOne univ y = {1} ∧ kept nucleusHalf univ y = {1}) ∧
    (y 1 - z 1) - (y 0 - z 0) = R ∧
    tv (tempSoftmax τ z) (tempSoftmax τ y) = Real.tanh (R/(4*τ)) := by
  intro z y
  have h := (softmaxTVAttained ht (show 0 ≤ R/2 by linarith)).2
  rw [show R/2/2 = R/4 by ring, show R/2/(2*τ) = R/(4*τ) by ring] at h
  refine ⟨binary_cut _ 0 ?_, binary_cut _ 1 ?_, ?_, ?_⟩
  · intro j hj; rw [show j = 1 by omega]; change -(R/4) < R/4; linarith
  · intro j hj; rw [show j = 0 by omega]; change -(R/4) < R/4; linarith
  · change R/4 - -(R/4) - (-(R/4) - R/4) = R; ring
  · change tv (tempSoftmax τ y) (tempSoftmax τ z) = _ at h
    simpa only [tv, abs_sub_comm (tempSoftmax τ y _) (tempSoftmax τ z _)] using h

end NativeCuts

section
open Chord.V73.UnifiedRep NativeMTPKernel
variable {n : ℕ} {c : Rule} {E B S : Finset (Fin n)} {z : RVec n}

/-- Characterize a nonempty retained set by order and mass tests. -/
theorem kept_iff (hb : stage c E z = B) (hs : S ⊆ B) (hne : S.Nonempty) :
    kept c E z = S ↔ Leads z S B ∧ c.p * weight z B ≤ weight z S ∧
      ∀ i ∈ S, weight z (S.erase i) < c.p * weight z B := by
  classical
  refine ⟨fun h => ?_, fun h => kept_cut hb hs h.1 h.2.1 h.2.2⟩
  let K := fun i => toLex (-z i, i)
  have cmp (i j : Fin n) : ahead z i j ↔ K i < K j := by
    simp [ahead, K, Prod.Lex.lt_iff, eq_comm]
  have inj : Function.Injective K := fun i j h => congrArg Prod.snd (toLex.injective h)
  let pre := fun i => B.filter fun j => ahead z j i
  have spec (i : Fin n) (hi : i ∈ B) : i ∈ S ↔ weight z (pre i) < c.p * weight z B := by
    rw [← h]
    simp only [kept, hb, mem_filter, hi, true_and, weight, pre]
  have lead : Leads z S B := by
    intro i hi j hj hn
    rw [cmp]
    by_contra! hg
    apply hn
    apply (spec j hj).mpr
    refine lt_of_le_of_lt ?_ ((spec i (hs hi)).mp hi)
    apply sum_le_sum_of_subset_of_nonneg _ (fun _ _ _ => (Real.exp_pos _).le)
    intro l hl
    obtain ⟨hlb,hll⟩ := mem_filter.mp hl
    exact mem_filter.mpr ⟨hlb,(cmp l i).mpr (((cmp l j).mp hll).trans_le hg)⟩
  refine ⟨lead,?_,?_⟩
  · by_cases ho : (B \ S).Nonempty
    · obtain ⟨j,hj,hmin⟩ := exists_min_image _ K ho
      obtain ⟨hjb,hjn⟩ := mem_sdiff.mp hj
      have left := le_of_not_gt (mt (spec j hjb).mpr hjn)
      refine left.trans (sum_le_sum_of_subset_of_nonneg ?_ (fun _ _ _ => (Real.exp_pos _).le))
      intro i hi
      obtain ⟨hib,hij⟩ := mem_filter.mp hi
      by_contra hn
      exact ((cmp i j).mp hij).not_ge (hmin i (mem_sdiff.mpr ⟨hib,hn⟩))
    · have hBS : B = S := Subset.antisymm (fun i hi => by
        by_contra hn; exact ho ⟨i,mem_sdiff.mpr ⟨hi,hn⟩⟩) hs
      rw [hBS]
      exact mul_le_of_le_one_left (sum_nonneg fun _ _ => (Real.exp_pos _).le) c.hp1
  · obtain ⟨w,hw,hmax⟩ := exists_max_image S K hne
    have sub : S.erase w ⊆ pre w := by
      intro i hi
      obtain ⟨hn,hs'⟩ := mem_erase.mp hi
      exact mem_filter.mpr ⟨hs hs',(cmp i w).mpr ((hmax i hs').lt_of_ne (fun e => hn (inj e)))⟩
    intro i hi
    refine lt_of_le_of_lt ?_ ((spec w (hs hw)).mp hw)
    refine le_trans ?_ (sum_le_sum_of_subset_of_nonneg sub (fun _ _ _ => (Real.exp_pos _).le))
    rw [weight, sum_erase_eq_sub hi, sum_erase_eq_sub hw]
    apply sub_le_sub_left
    apply Real.exp_le_exp.mpr
    by_contra! hn
    exact ((cmp w i).mp (Or.inl hn)).not_ge (hmax i hi)
end

section
open Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V73.Qwen38FlashNext
open DecodeRegimeOptimization NativeMTPKernel PromptSubcircuitAndMTP
variable {v : ℕ}

/-- Disjoint retained supports give unit TV and infinite cost both ways. -/
theorem disjointFlip (hv : 0 < v) (c : Rule) (D : Finset (Fin v)) (x y : Fin v → ℝ)
    (hd : D.Nonempty) (hh : Disjoint (kept c D x) (kept c D y)) :
    let p := filteredDist c D x
    let q := filteredDist c D y
    forwardCost p q = ⊤ ∧ forwardCost q p = ⊤ ∧ tv p q = 1 := by
  intro p q
  obtain ⟨i,hi⟩ := keptNonempty c D hd x
  obtain ⟨j,hj⟩ := keptNonempty c D hd y
  have a := filteredProb c D hd x
  have b := filteredProb c D hd y
  refine ⟨supportLoss hv _ _ x y hi (fun h => disjoint_left.mp hh hi h),
    supportLoss hv _ _ y x hj (fun h => disjoint_left.mp hh h hj), ?_⟩
  rw [tv_eq_one_sub_overlap p q a b, overlap, sum_eq_zero, sub_zero]
  intro t _
  by_cases h : t ∈ kept c D x
  · have eq : q t = 0 := by
      simp [q, filteredDist, sliced, restrictRow, show t ∉ kept c D y from disjoint_left.mp hh h]
    rw [eq, min_eq_right (a.1 t)]
  · have eq : p t = 0 := by simp [p, filteredDist, sliced, restrictRow, h]
    rw [eq, min_eq_left (b.1 t)]
end

section
open Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V73.Qwen38FlashNext
open DecodeRegimeOptimization NativeMTPKernel PromptSubcircuitAndMTP
variable {v : ℕ}

/-- A sharp lower bound on the common mass, given the two overlap-region masses. -/
def guaranteed (A B E : ℝ) : ℝ :=
  if E*A ≤ B ∨ E*B ≤ A then min A B else (2*Real.sqrt (E*A*B)-A-B)/(E-1)

/-- Lower bound on overlap from the product constraint. -/
theorem common_lower {A B U Y E : ℝ} (he : 1 ≤ E) (hu : 0 ≤ U) (hy : 0 ≤ Y)
    (ha : U ≤ A) (hb : Y ≤ B) (h : (A-U)*(B-Y) ≤ E*U*Y) :
    guaranteed A B E ≤ U+Y := by
  have a := hu.trans ha
  have b := hy.trans hb
  have x := sub_nonneg.mpr ha
  have y := sub_nonneg.mpr hb
  have e : 0 ≤ E := by linarith
  unfold guaranteed
  split
  next hcase =>
    rcases hcase with h1 | h1
    · refine (min_le_left _ _).trans ?_
      by_cases bz : B = 0
      · nlinarith
      have t := mul_le_mul_of_nonneg_right h1 hy
      apply le_of_mul_le_mul_right _ (lt_of_le_of_ne b (Ne.symm bz))
      linarith only [h, t, mul_nonneg (mul_nonneg (sub_nonneg.mpr he) x) hy]
    · refine (min_le_right _ _).trans ?_
      by_cases az : A = 0
      · nlinarith
      have t := mul_le_mul_of_nonneg_right h1 hu
      apply le_of_mul_le_mul_right _ (lt_of_le_of_ne a (Ne.symm az))
      linarith only [h, t, mul_nonneg (mul_nonneg (sub_nonneg.mpr he) y) hu]
  next hn =>
    have ep : 0 < E-1 := by
      rcases he.eq_or_lt with h1 | h1
      · rw [← h1, one_mul, one_mul] at hn
        exact False.elim (hn (le_total _ _))
      · exact sub_pos.mpr h1
    rw [div_le_iff₀ ep]
    have h2 : 2 * Real.sqrt (E*A*B) ≤ A+B+(U+Y)*(E-1) := by
      apply le_of_sq_le_sq _ (by positivity)
      rw [mul_pow, Real.sq_sqrt (by positivity)]
      linarith only [mul_le_mul_of_nonneg_right h ep.le,
        sq_nonneg (A+(E-1)*U-(B+(E-1)*Y))]
    linarith

/-- A simpler overlap inequality for a squared ratio bound. -/
theorem common_simple {A B U Y r : ℝ} (hr : 1 ≤ r) (hu : 0 ≤ U) (hy : 0 ≤ Y)
    (ha : U ≤ A) (hb : Y ≤ B) (h : (A-U)*(B-Y) ≤ r^2*U*Y) :
    2 * min A B ≤ (r+1)*(U+Y) := by
  let M := min A B
  have hm : 0 ≤ M := le_min (hu.trans ha) (hy.trans hb)
  have h1 : (M-U)*(M-Y) ≤ r^2*U*Y := by
    refine le_trans ?_ h
    rcases le_total A B with ab|ab
    · unfold M; rw [min_eq_left ab]
      exact mul_le_mul_of_nonneg_left (by linarith) (by linarith)
    · unfold M; rw [min_eq_right ab]
      exact mul_le_mul_of_nonneg_right (by linarith) (by linarith)
  have r0 : 0 ≤ r := by linarith
  have h2 : (2*M-(U+Y))^2 ≤ (r*(U+Y))^2 := by
    linarith only [h1, mul_nonneg (show 0 ≤ r^2-1 by nlinarith) (sq_nonneg (U-Y))]
  have h3 := le_of_sq_le_sq h2 (by positivity)
  change 2*M ≤ _
  linarith
end

section
open Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V73.Qwen38FlashNext
open DecodeRegimeOptimization NativeMTPKernel PromptSubcircuitAndMTP
variable {v : ℕ}

/-- Split overlap into two masses satisfying a product constraint. -/
theorem common_partition (p q : Fin v → ℝ) (hp : ProbVec v p) (hq : ProbVec v q)
    (C : Finset (Fin v)) (out : ∀ i, i ∉ C → p i = 0 ∨ q i = 0) (E : ℝ)
    (ratio : ∀ i ∈ C, ∀ j ∈ C, p i * q j ≤ E * q i * p j) :
    let A := ∑ i ∈ C, p i
    let B := ∑ i ∈ C, q i
    ∃ U Y : ℝ, 0 ≤ U ∧ 0 ≤ Y ∧ U ≤ A ∧ Y ≤ B ∧
      tv p q = 1 - (U+Y) ∧ (A-U)*(B-Y) ≤ E*U*Y := by
  intro A B
  let D := C.filter fun i => p i < q i
  let F := C.filter fun i => ¬ p i < q i
  let U := ∑ i ∈ D, p i
  let Y := ∑ i ∈ F, q i
  have de (f : Fin v → ℝ) : (∑ i ∈ D, f i) + ∑ i ∈ F, f i = ∑ i ∈ C, f i :=
    sum_filter_add_sum_filter_not _ _ _
  have ha : A-U = ∑ i ∈ F, p i := by unfold A U; rw [← de, add_sub_cancel_left]
  have hb : B-Y = ∑ i ∈ D, q i := by unfold B Y; rw [← de, add_sub_cancel_right]
  refine ⟨U,Y,sum_nonneg (fun i _ => hp.1 i),sum_nonneg (fun i _ => hq.1 i),
    sub_nonneg.mp (ha.symm ▸ sum_nonneg fun i _ => hp.1 i),
    sub_nonneg.mp (hb.symm ▸ sum_nonneg fun i _ => hq.1 i),?_,?_⟩
  · rw [tv_eq_one_sub_overlap p q hp hq, overlap, ← sum_subset (subset_univ C), ← de]
    · refine congrArg (1 - ·) (congrArg₂ (· + ·) (sum_congr rfl fun i hi => ?_)
        (sum_congr rfl fun i hi => ?_))
      · exact min_eq_left (mem_filter.mp hi).2.le
      · exact min_eq_right (le_of_not_gt (mem_filter.mp hi).2)
    · intro i _ hi
      rcases out i hi with h|h
      · rw [h, min_eq_left (hq.1 i)]
      · rw [h, min_eq_right (hp.1 i)]
  · rw [ha, hb, mul_right_comm E U Y]
    unfold U Y
    simp only [mul_sum, sum_mul]
    rw [sum_comm, sum_comm (s := D)]
    exact sum_le_sum fun i hi => sum_le_sum fun j hj =>
      ratio i (mem_filter.mp hi).1 j (mem_filter.mp hj).1

/-- Convert common-token oscillation into a cross-product bound. -/
theorem slice_ratio (hv : 0 < v) (S T : Finset (Fin v)) (x y : Fin v → ℝ) {L : ℝ}
    (d : ∀ i ∈ S ∩ T, ∀ j ∈ S ∩ T, (y j - x j) - (y i - x i) ≤ L)
    (i : Fin v) (hi : i ∈ S ∩ T) (j : Fin v) (hj : j ∈ S ∩ T) :
    sliced S x i * sliced T y j ≤ Real.exp L * sliced T y i * sliced S x j := by
  have h := d i hi j hj
  obtain ⟨is,it⟩ := mem_inter.mp hi
  obtain ⟨js,jt⟩ := mem_inter.mp hj
  have a := sum_pos (fun k _ => softmaxVec_pos hv x k) (show S.Nonempty from ⟨i,is⟩)
  have b := sum_pos (fun k _ => softmaxVec_pos hv y k) (show T.Nonempty from ⟨i,it⟩)
  simp only [sliced, restrictRow, ite_eq_left is, ite_eq_left it, ite_eq_left js, ite_eq_left jt]
  field_simp
  have u := sum_pos (s := univ) (fun k _ => Real.exp_pos (x k)) ⟨i, mem_univ _⟩
  have w := sum_pos (s := univ) (fun k _ => Real.exp_pos (y k)) ⟨i, mem_univ _⟩
  unfold softmaxVec
  field_simp
  simp only [← Real.exp_add, Real.exp_le_exp]
  linarith

end

section
open Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V73.Qwen38FlashNext
open DecodeRegimeOptimization NativeMTPKernel PromptSubcircuitAndMTP
variable {v : ℕ}

/-- Control slice TV using common mass and common-token perturbations. -/
theorem boundary (hv : 0 < v) (S T : Finset (Fin v)) (hs : S.Nonempty) (ht : T.Nonempty)
    (x y : Fin v → ℝ) {L : ℝ} (hl : 0 ≤ L)
    (d : ∀ i ∈ S ∩ T, ∀ j ∈ S ∩ T, (y j - x j) - (y i - x i) ≤ L) :
    let p := sliced S x
    let q := sliced T y
    let A := ∑ i ∈ S ∩ T, p i
    let B := ∑ i ∈ S ∩ T, q i
    let m := 1 - min A B
    m ≤ tv p q ∧ tv p q ≤ 1 - guaranteed A B (Real.exp L) ∧
      tv p q ≤ m + (1-m)*Real.tanh (L/4) ∧
      m + (1-m)*Real.tanh (L/4) ≤ m + L/4 := by
  intro p q A B m
  have hp := slicedProb hv S hs x
  have hq := slicedProb hv T ht y
  have out : ∀ i, i ∉ S ∩ T → p i = 0 ∨ q i = 0 := by
    intro i hi
    by_cases h : i ∈ S
    · right; simp [q, sliced, restrictRow, show i ∉ T from fun k => hi (mem_inter.mpr ⟨h,k⟩)]
    · left; simp [p, sliced, restrictRow, h]
  obtain ⟨U,Y,hu,hy,ha,hb,htv,h⟩ := common_partition p q hp hq _ out _ (slice_ratio hv S T x y d)
  change U ≤ A at ha
  change Y ≤ B at hb
  change (A-U)*(B-Y) ≤ Real.exp L * U * Y at h
  let r := Real.exp (L/2)
  have hr : 1 ≤ r := Real.one_le_exp (by linarith)
  have he : 1 ≤ Real.exp L := Real.one_le_exp hl
  have h0 := common_lower he hu hy ha hb h
  have er : Real.exp L = r^2 := by unfold r; rw [sq, ← Real.exp_add]; ring_nf
  rw [er] at h
  have h1 := common_simple hr hu hy ha hb h
  have t := (softmaxTVSharp (by decide : 0 < 1) zero_lt_one (show 0 ≤ L/2 by linarith)
    0 0 (by intro i; simp; linarith)).2
  rw [div_one, show L/2 / (2*1) = L/4 by ring] at t
  have ma : min A B ≤ 1 := (min_le_left _ _).trans
    ((sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun i _ _ => hp.1 i)).trans_eq hp.2)
  have mn := le_min (hu.trans ha) (hy.trans hb)
  have first : m ≤ tv p q := by
    rw [tv_eq_one_sub_overlap p q hp hq]
    unfold m
    apply sub_le_sub_left
    unfold overlap
    rw [← sum_subset (subset_univ (S ∩ T))]
    · exact le_min (sum_le_sum fun _ _ => min_le_left _ _) (sum_le_sum fun _ _ => min_le_right _ _)
    · intro i _ hi
      rcases out i hi with h' | h'
      · rw [h', min_eq_left (hq.1 i)]
      · rw [h', min_eq_right (hp.1 i)]
  refine ⟨first, htv.trans_le (sub_le_sub_left h0 _), ?_, ?_⟩
  · rw [htv, ← t.1]
    change 1 - (U+Y) ≤ 1 - min A B + (1-(1-min A B))*((r-1)/(r+1))
    have rp : 0 < r+1 := by linarith
    field_simp
    linarith
  · unfold m
    rw [sub_sub_cancel]
    linarith only [mul_le_mul_of_nonneg_left t.2 mn, mul_le_mul_of_nonneg_right ma hl]

/-- Total variation bounds changes in unit-interval rewards, allowing zeros. -/
theorem rewardTV (p q f : Fin v → ℝ) (hp : ProbVec v p) (hq : ProbVec v q)
    (hf : ∀ i, f i ∈ Set.Icc (0:ℝ) 1) :
    |(∑ i, p i * f i) - ∑ i, q i * f i| ≤ tv p q := by
  have side (a b : Fin v → ℝ) (ha : ProbVec v a) (hb : ProbVec v b) :
      (∑ i, a i * f i) - ∑ i, b i * f i ≤ tv a b := by
    rw [tv_eq_one_sub_overlap a b ha hb, ← ha.2, overlap, ← sum_sub_distrib, ← sum_sub_distrib]
    refine sum_le_sum fun i _ => ?_
    rw [← sub_mul]
    rcases le_total (a i) (b i) with h | h
    · rw [min_eq_left h, sub_self]
      exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr h) (hf i).1
    · rw [min_eq_right h]
      exact mul_le_of_le_one_right (sub_nonneg.mpr h) (hf i).2
  exact abs_sub_le_iff.mpr ⟨side p q hp hq, by simpa only [tv, abs_sub_comm (q _) (p _)] using side q p hq hp⟩
end

section
/-- Interior scalar masses attaining the overlap bound. -/
theorem attain_common {A B E : ℝ} (ha : 0 < A) (hb : 0 < B) (he : 1 < E)
    (h1 : B < E*A) (h2 : A < E*B) :
    ∃ U Y : ℝ, 0 < U ∧ 0 < Y ∧ U+Y < A ∧ U+Y < B ∧
      (A-U)*(B-Y) = E*U*Y ∧ U+Y = guaranteed A B E := by
  let r := Real.sqrt (E*A*B)
  have ep : 0 < E := by linarith
  have d : 0 < E-1 := by linarith
  have ra : A < r := (Real.lt_sqrt ha.le).mpr (by nlinarith [mul_lt_mul_of_pos_left h2 ha])
  have rb : B < r := (Real.lt_sqrt hb.le).mpr (by nlinarith [mul_lt_mul_of_pos_left h1 hb])
  have eq : r^2 = E*A*B := Real.sq_sqrt (by positivity)
  have lo1 : 2*r < E*A+B := by
    apply lt_of_not_ge
    intro h
    nlinarith only [eq, sq_pos_of_ne_zero (sub_ne_zero.mpr h1.ne'), pow_le_pow_left₀ (by positivity) h 2]
  have lo2 : 2*r < E*B+A := by
    apply lt_of_not_ge
    intro h
    nlinarith only [eq, sq_pos_of_ne_zero (sub_ne_zero.mpr h2.ne'), pow_le_pow_left₀ (by positivity) h 2]
  refine ⟨(r-A)/(E-1),(r-B)/(E-1),div_pos (sub_pos.mpr ra) d,div_pos (sub_pos.mpr rb) d,
    ?_,?_,?_,?_⟩
  · rw [← add_div, div_lt_iff₀ d]; linarith
  · rw [← add_div, div_lt_iff₀ d]; linarith
  · field_simp
    linear_combination (1-E)*eq
  · rw [guaranteed, ite_eq_right (not_or.mpr ⟨h1.not_ge,h2.not_ge⟩), ← add_div]
    unfold r
    ring
end

section Couplings
open Chord.V73.UnifiedRep DecodeRegimeOptimization PromptSubcircuitAndMTP NativeMTPKernel
variable {v : ℕ} {p q : RVec v}

/-- A nonnegative joint table with the specified marginals. -/
def Couples (p q : RVec v) (J : Fin v → Fin v → ℝ) : Prop :=
  (∀ i j, 0 ≤ J i j) ∧ (∀ i, ∑ j, J i j = p i) ∧ (∀ j, ∑ i, J i j = q j)

/-- One minus the diagonal mass of a joint table. -/
def mismatch (J : Fin v → Fin v → ℝ) : ℝ := 1 - ∑ i, J i i

/-- Any coupling has mismatch at least TV. -/
theorem tv_le_mismatch (hp : ProbVec v p) (hq : ProbVec v q)
    {J : Fin v → Fin v → ℝ} (h : Couples p q J) : tv p q ≤ mismatch J := by
  rw [tv_eq_one_sub_overlap p q hp hq, mismatch]
  refine sub_le_sub_left (sum_le_sum fun i _ => le_min ?_ ?_) _
  · rw [← h.2.1 i]
    exact single_le_sum (fun j _ => h.1 i j) (mem_univ i)
  · rw [← h.2.2 i]
    exact single_le_sum (fun j _ => h.1 j i) (mem_univ i)

/-- Couple common mass diagonally and pair residuals by totalized division. -/
def maximalJoint (p q : RVec v) (i j : Fin v) : ℝ :=
  (if i = j then min (p i) (q i) else 0) +
    (p i - min (p i) (q i)) * (q j - min (p j) (q j)) / tv p q

private theorem maximalRow (hp : ProbVec v p) (hq : ProbVec v q) (i : Fin v) :
    ∑ j, maximalJoint p q i j = p i := by
  have e : (∑ j, (q j - min (p j) (q j))) = tv p q := by
    rw [sum_sub_distrib, hq.2, tv_eq_one_sub_overlap p q hp hq, overlap]
  unfold maximalJoint
  rw [sum_add_distrib, ← sum_div, ← mul_sum, e]
  simp only [sum_ite_eq, mem_univ, ite_true]
  by_cases h : tv p q = 0
  · have b := single_le_sum (s := univ) (fun j _ => sub_nonneg.mpr (min_le_left (p j) (q j))) (mem_univ i)
    rw [sum_sub_distrib, hp.2, ← overlap, ← tv_eq_one_sub_overlap p q hp hq, h] at b
    rw [h, div_zero, add_zero]
    exact le_antisymm (min_le_left _ _) (sub_nonpos.mp b)
  · rw [mul_div_cancel_right₀ _ h, add_sub_cancel]

/-- The constructed joint table attains TV. -/
theorem maximal_coupling (hp : ProbVec v p) (hq : ProbVec v q) :
    Couples p q (maximalJoint p q) ∧ mismatch (maximalJoint p q) = tv p q := by
  refine ⟨⟨?_, maximalRow hp hq, ?_⟩, ?_⟩
  · intro i j
    refine add_nonneg (ite_nonneg (le_min (hp.1 i) (hq.1 i)) le_rfl) (div_nonneg
      (mul_nonneg (sub_nonneg.mpr (min_le_left _ _)) (sub_nonneg.mpr (min_le_right _ _))) ?_)
    unfold tv
    positivity
  · intro j
    have h : tv p q = tv q p := by simp only [tv, abs_sub_comm (p _) (q _)]
    rw [← maximalRow hq hp j]
    apply sum_congr rfl
    intro i _
    unfold maximalJoint
    rw [h, mul_comm, min_comm (q j), min_comm (q i)]
    by_cases e : i = j <;> simp [e, Ne.symm]
  · rw [mismatch, tv_eq_one_sub_overlap p q hp hq, overlap]
    congr 1
    apply sum_congr rfl
    intro i _
    rcases le_total (p i) (q i) with h | h
    · simp [maximalJoint, min_eq_left h]
    · simp [maximalJoint, min_eq_right h]

/-- Cumulative mass strictly before a given index. -/
def cut (p : RVec v) (k : ℕ) : ℝ := ∑ i, if i.val < k then p i else 0

private theorem cut_bounds (hp : ProbVec v p) (k : ℕ) : 0 ≤ cut p k ∧ cut p k ≤ 1 := by
  refine ⟨sum_nonneg fun i _ => ite_nonneg (hp.1 i) le_rfl, ?_⟩
  rw [← hp.2]
  exact sum_le_sum fun i _ => by split <;> first | exact le_rfl | exact hp.1 i

private theorem cut_end (hp : ProbVec v p) : cut p v = 1 := by
  rw [cut, sum_ite_of_true (fun i _ => i.isLt), hp.2]

private theorem cut_step (p : RVec v) (i : Fin v) :
    cut p (i.val + 1) - cut p i.val = p i := by
  unfold cut
  rw [← sum_sub_distrib, ← Fintype.sum_ite_eq' i p]
  apply sum_congr rfl
  intro j _
  by_cases h : j = i
  · simp [h]
  · have e : j.val < i.val + 1 ↔ j.val < i.val := by omega
    simp [h, e]

private theorem telescope (f : ℕ → ℝ) :
    ∑ i : Fin v, (f (i.val + 1) - f i.val) = f v - f 0 :=
  (Fin.sum_univ_eq_sum_range (fun k => f (k + 1) - f k) v).trans (sum_range_sub f v)

/-- Joint masses from intersections of cumulative intervals. -/
def commonJoint (p q : RVec v) (i j : Fin v) : ℝ :=
  max 0 (min (cut p (i.val + 1)) (cut q (j.val + 1)) - max (cut p i.val) (cut q j.val))

private theorem commonRow (hp : ProbVec v p) (hq : ProbVec v q) (i : Fin v) :
    ∑ j, commonJoint p q i j = p i := by
  let a := cut p i.val
  let b := cut p (i.val + 1)
  have hab : a ≤ b := sub_nonneg.mp ((cut_step p i).symm ▸ hp.1 i)
  let f := fun k => min b (cut q k) - min a (cut q k)
  calc
    _ = ∑ j : Fin v, (f (j.val + 1) - f j.val) := by
      apply sum_congr rfl
      intro j _
      have hcd : cut q j.val ≤ cut q (j.val + 1) := sub_nonneg.mp ((cut_step q j).symm ▸ hq.1 j)
      change max 0 (min b _ - max a _) = _
      dsimp only [f]
      grind
    _ = f v - f 0 := telescope f
    _ = p i := by
      have ha := cut_bounds hp i.val
      have hb := cut_bounds hp (i.val + 1)
      dsimp only [f, a, b]
      rw [cut_end hq, show cut q 0 = 0 by simp [cut], min_eq_left ha.2, min_eq_left hb.2,
        min_eq_right ha.1, min_eq_right hb.1, sub_self, sub_zero, cut_step]

/-- Shared cumulative sampling gives the required marginals. -/
theorem common_coupling (hp : ProbVec v p) (hq : ProbVec v q) :
    Couples p q (commonJoint p q) := by
  refine ⟨fun _ _ => le_max_left _ _, commonRow hp hq, fun j => ?_⟩
  rw [← commonRow hq hp j]
  exact sum_congr rfl fun i _ => by unfold commonJoint; rw [min_comm, max_comm (cut p _)]

/-- Bound common-sampling mismatch by cumulative cut discrepancies. -/
theorem common_bounds (hp : ProbVec v p) (hq : ProbVec v q) :
    tv p q ≤ mismatch (commonJoint p q) ∧
    mismatch (commonJoint p q) ≤ ∑ i : Fin v, |cut p i.val - cut q i.val| := by
  refine ⟨tv_le_mismatch hp hq (common_coupling hp hq), ?_⟩
  let d := fun k => |cut p k - cut q k|
  have hd := telescope (v := v) d
  rw [sum_sub_distrib, show d v = 0 by simp [d, cut_end hp, cut_end hq],
    show d 0 = 0 by simp [d, cut], sub_zero] at hd
  have h : ∀ i : Fin v, p i + q i - 2 * commonJoint p q i i ≤ d i.val + d (i.val + 1) := by
    intro i
    rw [← cut_step p i, ← cut_step q i]
    dsimp only [commonJoint, d]
    rw [abs_eq_max_neg, abs_eq_max_neg]
    grind
  have hsum := sum_le_sum (s := univ) (fun i _ => h i)
  rw [sum_sub_distrib, sum_add_distrib, ← mul_sum, hp.2, hq.2, sum_add_distrib] at hsum
  unfold mismatch
  change _ ≤ ∑ i : Fin v, d i.val
  linarith

/-- Each cumulative discrepancy is bounded by TV. -/
theorem cut_tv (hp : ProbVec v p) (hq : ProbVec v q) (k : ℕ) :
    |cut p k - cut q k| ≤ tv p q := by
  have b : ∀ (a b : RVec v), ProbVec v a → ProbVec v b → cut a k - cut b k ≤ tv a b := by
    intro a b ha hb
    rw [tv_eq_one_sub_overlap a b ha hb, ← ha.2, overlap, cut, cut, ← sum_sub_distrib, ← sum_sub_distrib]
    apply sum_le_sum
    intro i _
    split
    · exact sub_le_sub_left (min_le_right _ _) _
    · rw [sub_self]
      exact sub_nonneg.mpr (min_le_left _ _)
  have e : tv p q = tv q p := by simp only [tv, abs_sub_comm (p _) (q _)]
  exact abs_sub_le_iff.mpr ⟨b p q hp hq, e.symm ▸ b q p hq hp⟩

/-- Bound common-sampling mismatch by TV times the number of interior cuts. -/
theorem common_tv (hp : ProbVec v p) (hq : ProbVec v q) :
    mismatch (commonJoint p q) ≤ ((v - 1 : ℕ) : ℝ) * tv p q := by
  have hv : 0 < v := Nat.pos_of_ne_zero (by rintro rfl; simpa using hp.2)
  let z : Fin v := ⟨0, hv⟩
  refine (common_bounds hp hq).2.trans ?_
  rw [← sum_erase_add _ _ (mem_univ z), show |cut p z.val - cut q z.val| = 0 by simp [cut, z], add_zero]
  refine (sum_le_sum (fun i _ => cut_tv hp hq i.val)).trans ?_
  simp [sum_const, card_erase_of_mem, nsmul_eq_mul]

/-- A ternary example with unit mismatch at TV one half. -/
theorem common_counterexample :
    let p : RVec 3 := ![1/2, 1/2, 0]
    let q : RVec 3 := ![0, 1/2, 1/2]
    tv p q = 1/2 ∧ mismatch (commonJoint p q) = 1 := by
  norm_num [tv, mismatch, commonJoint, cut, Fin.sum_univ_succ, min_def, max_def]

end Couplings

section Trajectories
open Chord.V80.DecodeRegimeOptimization Chord.V80.PromptSubcircuitAndMTP Chord.V80.NativeMTPKernel
variable {v : ℕ} (P Q : PrefixKernel v)

private theorem wordSnoc {t k : ℕ} (u : Fin k → Fin v) (w : Fin t → Fin v) (i : Fin v) :
    wordProb P (t+1) k u (Fin.snoc w i) = wordProb P t k u w * P (k+t) (Fin.append u w) i := by
  induction w using Fin.consInduction generalizing k with
  | elim0 =>
    have hx : (Fin.snoc (Fin.elim0 : Fin 0 → Fin v) i : Fin 1 → Fin v) 0 = i :=
      Fin.snoc_last (α := fun _ => Fin v) i _
    simp [wordProb, hx]
  | @cons t j w ih =>
    have hc {a b : ℕ} (e : a = b) (z : Fin b → Fin v) : P a (z ∘ Fin.cast e) = P b z := by
      subst a
      rfl
    rw [← Fin.cons_snoc_eq_snoc_cons, wordProb]
    conv_rhs => lhs; rw [wordProb]
    simp only [Fin.cons_zero, Fin.cons_succ, ih, Fin.append_left_snoc, hc, mul_assoc]

private theorem wordSumSnoc (t k : ℕ) (u : Fin k → Fin v) (f : ℝ → ℝ → ℝ) :
    (∑ w, f (wordProb P (t+1) k u w) (wordProb Q (t+1) k u w)) =
    ∑ w, ∑ i, f (wordProb P t k u w * P (k+t) (Fin.append u w) i)
      (wordProb Q t k u w * Q (k+t) (Fin.append u w) i) := by
  rw [← Equiv.sum_comp (Fin.snocEquiv (fun _ : Fin (t+1) => Fin v)), Fintype.sum_prod_type, sum_comm]
  simp only [Fin.snocEquiv, Equiv.coe_fn_mk, wordSnoc]

private theorem wordLaw (hp : ∀ k u, ProbVec v (P k u)) (t k : ℕ) (u : Fin k → Fin v) :
    (∀ w, 0 ≤ wordProb P t k u w) ∧ ∑ w, wordProb P t k u w = 1 := by
  induction t with
  | zero => simp [wordProb]
  | succ t ih =>
    constructor
    · intro w
      obtain ⟨⟨i,w⟩,rfl⟩ := (Fin.snocEquiv (fun _ : Fin (t+1) => Fin v)).surjective w
      change 0 ≤ wordProb P (t+1) k u (Fin.snoc w i)
      rw [wordSnoc]
      exact mul_nonneg (ih.1 _) ((hp _ _).1 _)
    · have hh := wordSumSnoc P P t k u (fun x _ => x)
      simpa only [← mul_sum, fun t u => (hp t u).2, mul_one, ih.2] using hh

private theorem tvStep (a b : ℝ) (p q : Fin v → ℝ) (ha : 0 ≤ a) (hq : ProbVec v q) :
    (∑ i, |a * p i - b * q i|) / 2 ≤ |a-b| / 2 + a * tv p q := by
  have h (i : Fin v) : |a * p i - b * q i| ≤ |a-b| * q i + a * |p i - q i| := by
    simpa only [← mul_sub, ← sub_mul, abs_mul, abs_of_nonneg ha, abs_of_nonneg (hq.1 i), add_comm]
      using abs_sub_le (a * p i) (a * q i) (b * q i)
  have hu := sum_le_sum (s := univ) fun i _ => h i
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, hq.2, mul_one] at hu
  rw [tv, ← mul_div_assoc, ← add_div]
  exact div_le_div_of_nonneg_right hu (by norm_num)

/-- Sum prefix-weighted step TV without any support inclusion. -/
theorem trajectoryTV (hp : ∀ k u, ProbVec v (P k u)) (hq : ∀ k u, ProbVec v (Q k u))
    (H k : ℕ) (u : Fin k → Fin v) :
    trajTV P Q H k u ≤ ∑ t ∈ range H, ∑ w, wordProb P t k u w *
      tv (P (k+t) (Fin.append u w)) (Q (k+t) (Fin.append u w)) := by
  induction H with
  | zero => simp [trajTV, wordProb]
  | succ t ih =>
    rw [sum_range_succ]
    refine le_trans ?_ (add_le_add_left ih _)
    unfold trajTV
    rw [wordSumSnoc P Q t k u (fun x y => |x-y|), sum_div, sum_div, ← sum_add_distrib]
    exact sum_le_sum fun w _ => tvStep _ _ _ _ ((wordLaw P hp t k u).1 w) (hq _ _)

/-- Finite KL expression using totalized division and logarithm. -/
def klSum {α : Type} [Fintype α] (p q : α → ℝ) : ℝ := ∑ i, p i * Real.log (p i / q i)

private theorem klStep (a b : ℝ) (p q : Fin v → ℝ) (ha : 0 ≤ a) (hp : ProbVec v p)
    (hs : ∀ i, 0 < a * p i → 0 < b * q i) (hb : 0 < a → 0 < b) :
    (∑ i, a * p i * Real.log (a * p i / (b * q i))) =
      a * Real.log (a / b) + a * klSum p q := by
  rcases ha.eq_or_lt with h|h
  · simp [← h]
  have step (i : Fin v) : a * p i * Real.log (a * p i / (b * q i)) =
      a * Real.log (a / b) * p i + a * (p i * Real.log (p i / q i)) := by
    rcases (hp.1 i).eq_or_lt with hi|hi
    · simp [← hi]
    have hq := pos_of_mul_pos_right (hs i (mul_pos h hi)) (hb h).le
    rw [mul_div_mul_comm, Real.log_mul (div_pos h (hb h)).ne' (div_pos hi hq).ne']
    ring
  simp_rw [step, sum_add_distrib, ← mul_sum, hp.2, mul_one, klSum]

/-- Conditional KL decomposition under word support inclusion. -/
theorem trajectoryKL (hp : ∀ k u, ProbVec v (P k u)) (hq : ∀ k u, ProbVec v (Q k u))
    (H k : ℕ) (u : Fin k → Fin v)
    (hs : ∀ w, 0 < wordProb P H k u w → 0 < wordProb Q H k u w) :
    klSum (wordProb P H k u) (wordProb Q H k u) = ∑ t ∈ range H, ∑ w, wordProb P t k u w *
      klSum (P (k+t) (Fin.append u w)) (Q (k+t) (Fin.append u w)) := by
  induction H with
  | zero => simp [klSum, wordProb]
  | succ t ih =>
    have h (w : Fin t → Fin v) (i : Fin v) := hs (Fin.snoc w i)
    simp_rw [wordSnoc] at h
    have h' (w : Fin t → Fin v) (hw : 0 < wordProb P t k u w) : 0 < wordProb Q t k u w := by
      obtain ⟨i,_,hi⟩ := (sum_pos_iff_of_nonneg (fun i _ => (hp (k+t) (Fin.append u w)).1 i)).mp
        (show 0 < ∑ i, P (k+t) (Fin.append u w) i by rw [(hp _ _).2]; exact zero_lt_one)
      exact pos_of_mul_pos_left (h w i (mul_pos hw hi)) ((hq _ _).1 _)
    rw [sum_range_succ, ← ih h', klSum, klSum, ← sum_add_distrib,
      wordSumSnoc P Q t k u (fun x y => x * Real.log (x/y))]
    exact sum_congr rfl fun w _ => klStep _ _ _ _ ((wordLaw P hp t k u).1 w) (hp _ _) (h w) (h' w)

private theorem klAddMass {x y e : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (he : 0 < e)
    (hs : 0 < x → 0 < y) :
    (x+e) * Real.log ((x+e)/(y+e)) ≤ x * Real.log (x/y) := by
  set r := (x+e)/(y+e)
  have hr : 0 < r := by unfold r; positivity
  have hu : x * (Real.log r - Real.log (x/y)) ≤ r*y - x := by
    rcases hx.eq_or_lt with h|h
    · rw [← h, zero_mul, sub_zero]
      exact mul_nonneg hr.le hy
    have hxy := div_pos h (hs h)
    have hlog := Real.log_le_sub_one_of_pos (div_pos hr hxy)
    rw [Real.log_div hr.ne' hxy.ne'] at hlog
    refine (mul_le_mul_of_nonneg_left hlog hx).trans_eq ?_
    field_simp
  have hz : r * (y+e) = x+e := div_mul_cancel₀ _ (by positivity)
  linarith only [hu, hz, mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos hr) he.le]

open scoped Topology in
private theorem pinskerAC (p q : Fin v → ℝ) (hp : ProbVec v p) (hq : ProbVec v q)
    (hs : ∀ i, 0 < p i → 0 < q i) : 2 * tv p q ^ 2 ≤ klSum p q := by
  have hlim : Filter.Tendsto (fun e : ℝ => klSum p q * (1 + v * e)) (𝓝[>] 0) (𝓝 (klSum p q)) := by
    simpa [ContinuousWithinAt] using (show Continuous (fun e : ℝ => klSum p q * (1 + v * e)) by fun_prop).continuousWithinAt
      (x := 0) (s := Set.Ioi 0)
  refine ge_of_tendsto hlim ?_
  filter_upwards [self_mem_nhdsWithin] with e he
  change 0 < e at he
  set c : ℝ := 1 + v * e
  have hc : 0 < c := by unfold c; positivity
  let a (p : Fin v → ℝ) (i : Fin v) := (p i + e) / c
  have good (p : Fin v → ℝ) (h : ProbVec v p) :
      (∀ i, 0 < a p i) ∧ ∑ i, a p i = 1 := by
    refine ⟨fun i => div_pos (add_pos_of_nonneg_of_pos (h.1 i) he) hc, ?_⟩
    simp only [a, ← sum_div, sum_add_distrib, h.2, sum_const, nsmul_eq_mul, card_univ, Fintype.card_fin]
    exact div_self hc.ne'
  have hi := Chord.V73.Qwen38FlashNext.pinskerFinite (a p) (a q)
    (good p hp).1 (good q hq).1 (good p hp).2 (good q hq).2
  have hu : klSum (a p) (a q) ≤ klSum p q / c := by
    rw [klSum, klSum, sum_div]
    refine sum_le_sum fun i _ => ?_
    dsimp [a]
    rw [div_div_div_cancel_right₀ hc.ne', div_mul_eq_mul_div]
    exact div_le_div_of_nonneg_right (klAddMass (hp.1 i) (hq.1 i) he (hs i)) hc.le
  have hl := le_trans hi hu
  simp only [a, ← sub_div, add_sub_add_right_eq_sub, abs_div, abs_of_pos hc, ← sum_div] at hl
  unfold tv
  field_simp at hl
  linarith only [hl]

/-- Bound word TV by conditional KL under word support inclusion. -/
theorem trajectoryPinsker (hp : ∀ k u, ProbVec v (P k u)) (hq : ∀ k u, ProbVec v (Q k u))
    (H k : ℕ) (u : Fin k → Fin v)
    (hs : ∀ w, 0 < wordProb P H k u w → 0 < wordProb Q H k u w) :
    trajTV P Q H k u ≤ Real.sqrt ((∑ t ∈ range H, ∑ w, wordProb P t k u w *
      klSum (P (k+t) (Fin.append u w)) (Q (k+t) (Fin.append u w))) / 2) := by
  rw [← trajectoryKL P Q hp hq H k u hs]
  let E := (Fintype.equivFin (Fin H → Fin v)).symm
  have law (R : PrefixKernel v) (hr : ∀ k u, ProbVec v (R k u)) :
      ProbVec _ (wordProb R H k u ∘ E) :=
    ⟨fun i => (wordLaw R hr H k u).1 _, (E.sum_comp _).trans (wordLaw R hr H k u).2⟩
  have h := pinskerAC _ _ (law P hp) (law Q hq) (fun i => hs (E i))
  simp only [tv, klSum, Function.comp_apply] at h
  rw [E.sum_comp (fun w => |wordProb P H k u w - wordProb Q H k u w|),
      E.sum_comp (fun w => wordProb P H k u w * Real.log (wordProb P H k u w / wordProb Q H k u w))] at h
  apply Real.le_sqrt_of_sq_le
  unfold trajTV klSum
  linarith only [h]

end Trajectories

section Agreement
open DecodeRegimeOptimization PromptSubcircuitAndMTP NativeMTPKernel
variable {v : ℕ} (P Q : PrefixKernel v)
  (J : (t : ℕ) → (Fin t → Fin v) → Fin v → Fin v → ℝ)

/-- Kernel of same-token joint masses, possibly subnormalized. -/
def diagonal : PrefixKernel v := fun t w i => J t w i i

/-- Decompose first disagreement using surviving diagonal mass. -/
theorem replay (hp : ∀ k u, ProbVec v (P k u)) (hq : ∀ k u, ProbVec v (Q k u))
    (hj : ∀ k u, Couples (P k u) (Q k u) (J k u)) (H k : ℕ) (u : Fin k → Fin v) :
    let D := diagonal J
    let M := 1 - ∑ w, wordProb D H k u w
    trajTV P Q H k u ≤ M ∧
    M = ∑ t ∈ range H, ∑ w, wordProb D t k u w * mismatch (J (k+t) (Fin.append u w)) ∧
    M ≤ ∑ t ∈ range H, ∑ w, wordProb P t k u w * mismatch (J (k+t) (Fin.append u w)) := by
  intro D M
  have one (t : ℕ) (w : Fin t → Fin v) (i : Fin v) :
      0 ≤ D t w i ∧ D t w i ≤ P t w i ∧ D t w i ≤ Q t w i := by
    have a := hj t w
    refine ⟨a.1 i i, ?_, ?_⟩
    · rw [← a.2.1 i]; exact single_le_sum (fun j _ => a.1 i j) (mem_univ i)
    · rw [← a.2.2 i]; exact single_le_sum (fun j _ => a.1 j i) (mem_univ i)
  have path (t : ℕ) (w : Fin t → Fin v) :
      0 ≤ wordProb D t k u w ∧ wordProb D t k u w ≤ wordProb P t k u w ∧
      wordProb D t k u w ≤ wordProb Q t k u w := by
    induction t with
    | zero => simp [wordProb]
    | succ t ih =>
      obtain ⟨⟨i,w⟩,rfl⟩ := (Fin.snocEquiv (fun _ : Fin (t+1) => Fin v)).surjective w
      simp only [Fin.snocEquiv, Equiv.coe_fn_mk, wordSnoc]
      obtain ⟨a,b,c⟩ := ih w
      obtain ⟨d,e,f⟩ := one (k+t) (Fin.append u w) i
      exact ⟨mul_nonneg a d, mul_le_mul b e d (a.trans b), mul_le_mul c f d (a.trans c)⟩
  have first (n : ℕ) : 1 - (∑ w, wordProb D n k u w) =
      ∑ t ∈ range n, ∑ w, wordProb D t k u w * mismatch (J (k+t) (Fin.append u w)) := by
    induction n with
    | zero => simp [wordProb]
    | succ t ih =>
      rw [sum_range_succ, ← ih, wordSumSnoc D D t k u (fun x _ => x)]
      simp only [mismatch, mul_sub, mul_one, sum_sub_distrib, ← mul_sum]
      unfold D diagonal
      ring
  refine ⟨?_, first H, (first H).trans_le ?_⟩
  · have h := sum_le_sum (s := univ) (f := fun w => |wordProb P H k u w - wordProb Q H k u w|)
        (g := fun w => wordProb P H k u w + wordProb Q H k u w - 2 * wordProb D H k u w)
        (fun w _ => abs_le.mpr (by constructor <;> linarith [(path H w).2.1,(path H w).2.2]))
    rw [sum_sub_distrib, sum_add_distrib, (wordLaw P hp H k u).2, (wordLaw Q hq H k u).2, ← mul_sum] at h
    unfold trajTV M
    linarith
  · refine sum_le_sum fun t _ => sum_le_sum fun w _ => mul_le_mul_of_nonneg_right (path t w).2.1 ?_
    apply sub_nonneg.mpr
    exact (sum_le_sum fun i _ => (one (k+t) (Fin.append u w) i).2.1).trans_eq (hp _ _).2
end Agreement

section

/-- Probability of at least one success in independent trials with success rate a. -/
def passAt (k : ℕ) (a : ℝ) := 1 - (1-a)^k

/-- Bound pass probability drift using the smaller success rate. -/
theorem passAt_bound (k : ℕ) {a b δ : ℝ} (ha : a ∈ Set.Icc (0:ℝ) 1)
    (hb : b ∈ Set.Icc (0:ℝ) 1) (hd : |a-b| ≤ δ) :
    |passAt k a - passAt k b| ≤ k * (1-min a b)^(k-1) * δ ∧
    (k:ℝ) * (1-min a b)^(k-1) * δ ≤ k * δ := by
  have n := (abs_nonneg _).trans hd
  have aa := sub_nonneg.mpr ha.2
  have bb := sub_nonneg.mpr hb.2
  have x : 1-a ≤ 1-min a b := sub_le_sub_left (min_le_left _ _) _
  have y : 1-b ≤ 1-min a b := sub_le_sub_left (min_le_right _ _) _
  have ub := aa.trans x
  constructor
  · unfold passAt
    rw [sub_sub_sub_cancel_left, ← geom_sum₂_mul, abs_mul, sub_sub_sub_cancel_left,
      abs_of_nonneg (sum_nonneg (fun _ _ => by positivity) : 0 ≤ ∑ i ∈ range k, (1-b)^i * (1-a)^(k-1-i))]
    apply mul_le_mul _ hd (abs_nonneg _) (by positivity)
    calc
      _ ≤ ∑ _i ∈ range k, (1-min a b)^(k-1) := by
        apply sum_le_sum
        intro i hi
        have h := mem_range.mp hi
        exact (mul_le_mul (pow_le_pow_left₀ bb y i) (pow_le_pow_left₀ aa x (k-1-i))
          (by positivity) (by positivity)).trans_eq (by rw [← pow_add, Nat.add_sub_of_le (show i ≤ k-1 by omega)])
      _ = _ := by simp
  · exact mul_le_mul_of_nonneg_right (mul_le_of_le_one_right (by positivity)
      (pow_le_one₀ ub (sub_le_self _ (le_min ha.1 hb.1)))) n

/-- A strict majority margin survives a sufficiently small change. -/
theorem voteMargin {a b δ : ℝ} (hd : |a-b| ≤ δ) (h : 1/2 + δ < a) :
    0 < a - 1/2 - δ ∧ a - 1/2 - δ ≤ b - 1/2 :=
  ⟨by linarith, by linarith [(abs_le.mp hd).2]⟩

/-- Binomial probability of failing a strict majority, including ties. -/
def voteFailure (N : ℕ) (b : ℝ) :=
  ∑ i ∈ range (N/2+1), b^i * (1-b)^(N-i) * (N.choose i : ℝ)

/-- Bound the lower binomial tail at or above half success probability. -/
theorem voteTail (N : ℕ) {b : ℝ} (hb : 1/2 ≤ b) (h1 : b ≤ 1) :
    voteFailure N b ≤ (2*Real.sqrt (b*(1-b)))^N ∧
    (2*Real.sqrt (b*(1-b)))^N ≤ Real.exp (-2*N*(b-1/2)^2) := by
  have b0 : 0 ≤ b := by linarith
  have c0 : 0 ≤ 1-b := by linarith
  have s := Real.sq_sqrt (mul_nonneg b0 c0)
  constructor
  · let t := Real.sqrt (b*(1-b))
    rw [two_mul, add_pow]
    unfold voteFailure
    refine le_trans ?_ (sum_le_sum_of_subset_of_nonneg (range_mono (show N/2+1 ≤ N+1 by omega))
      (fun _ _ _ => by positivity))
    apply sum_le_sum
    intro i hi
    have hi' := mem_range.mp hi
    apply mul_le_mul_of_nonneg_right _ (by positivity)
    rw [← pow_add, Nat.add_sub_of_le (show i ≤ N by omega)]
    have low : 1-b ≤ t := by
      apply le_of_sq_le_sq _ (Real.sqrt_nonneg _)
      rw [s]
      nlinarith
    calc
      _ = (b*(1-b))^i * (1-b)^(N-i-i) := by
        rw [mul_pow, mul_assoc, ← pow_add, Nat.add_sub_of_le (show i ≤ N-i by omega)]
      _ ≤ (t^2)^i * t^(N-i-i) := by
        rw [show t^2 = b*(1-b) from s]
        exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ c0 low _) (by positivity)
      _ = t^N := by rw [← pow_mul, ← pow_add, show 2*i+(N-i-i) = N by omega]
  · have hs : 2 * Real.sqrt (b*(1-b)) ≤ Real.exp (-2*(b-1/2)^2) := by
      apply le_of_sq_le_sq _ (Real.exp_pos _).le
      rw [mul_pow, s, sq (Real.exp _), ← Real.exp_add]
      linarith only [Real.add_one_le_exp (-2*(b-1/2)^2 + -2*(b-1/2)^2)]
    convert pow_le_pow_left₀ (by positivity) hs N using 1
    rw [← Real.exp_nat_mul]
    congr 1
    ring

end

section

private theorem passOneSide (k : ℕ) {a b δ : ℝ} (ha : 0 ≤ a) (hb : b ≤ 1)
    (h : a ≤ b) (hd : b-a ≤ δ) (ht : δ ≤ 1) :
    passAt k b - passAt k a ≤ passAt k δ := by
  have d : 0 ≤ b-a := sub_nonneg.mpr h
  have hb' : 0 ≤ 1-b := by linarith
  have ha' : 0 ≤ 1-a := by linarith
  unfold passAt
  rw [sub_sub_sub_cancel_left]
  calc
    _ ≤ (1:ℝ)^k - (1-(b-a))^k := by
      rw [← geom_sum₂_mul, ← geom_sum₂_mul, sub_sub_sub_cancel_left, sub_sub_cancel]
      refine mul_le_mul_of_nonneg_right (sum_le_sum fun i _ => ?_) d
      exact mul_le_mul (pow_le_pow_left₀ ha' (by linarith) _) (pow_le_pow_left₀ hb' (by linarith) _)
        (by positivity) (by positivity)
    _ ≤ _ := by
      rw [one_pow]
      exact sub_le_sub_left (pow_le_pow_left₀ (by linarith) (by linarith) _) _

/-- Sharp modulus for at least one success on the unit interval. -/
theorem passModulus (k : ℕ) {a b δ : ℝ} (ha : a ∈ Set.Icc (0:ℝ) 1)
    (hb : b ∈ Set.Icc (0:ℝ) 1) (hd : |a-b| ≤ δ) (ht : δ ≤ 1) :
    |passAt k a - passAt k b| ≤ passAt k δ ∧ passAt k δ - passAt k 0 = passAt k δ := by
  refine ⟨?_, by simp [passAt]⟩
  rcases le_total a b with h|h
  · rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr (show passAt k a ≤ passAt k b by
      exact sub_le_sub_left (pow_le_pow_left₀ (sub_nonneg.mpr hb.2) (sub_le_sub_left h _) _) _))]
    exact passOneSide k ha.1 hb.2 h (abs_sub_le_iff.mp hd).2 ht
  · rw [abs_of_nonneg (sub_nonneg.mpr (show passAt k b ≤ passAt k a by
      exact sub_le_sub_left (pow_le_pow_left₀ (sub_nonneg.mpr ha.2) (sub_le_sub_left h _) _) _))]
    exact passOneSide k hb.1 ha.2 h (abs_sub_le_iff.mp hd).1 ht
end

section
open Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V73.Qwen38FlashNext
open DecodeRegimeOptimization NativeMTPKernel PromptSubcircuitAndMTP
variable {v : ℕ}

/-- Count grid points in a half-open interval by ceiling differences. -/
theorem gridCell {M : ℕ} (hm : 0 < M) {a b : ℝ} (hb : b ≤ 1) :
    ((range M).filter fun (j : ℕ) => a ≤ (j:ℝ)/M ∧ (j:ℝ)/M < b).card =
      ⌈b*M⌉₊ - ⌈a*M⌉₊ := by
  have m : (0:ℝ) < M := by exact_mod_cast hm
  have bound : ⌈b*M⌉₊ ≤ M := Nat.ceil_le.mpr (mul_le_of_le_one_left m.le hb)
  rw [← Nat.card_Ico]
  congr 1
  ext j
  simp only [mem_filter, mem_range, mem_Ico, le_div_iff₀ m, div_lt_iff₀ m, ← Nat.ceil_le, ← Nat.lt_ceil]
  exact ⟨And.right, fun h => ⟨lt_of_lt_of_le h.2 bound,h⟩⟩

/-- Grid mass differs from interval length by less than one mesh width. -/
theorem gridError {M : ℕ} (hm : 0 < M) {a b : ℝ} (ha : 0 ≤ a) (hb : b ≤ 1) (h : a ≤ b) :
    |(((range M).filter fun (j : ℕ) => a ≤ (j:ℝ)/M ∧ (j:ℝ)/M < b).card:ℝ)/M - (b-a)| < 1/(M:ℝ) := by
  have m : (0:ℝ) < M := by exact_mod_cast hm
  rw [gridCell hm hb, Nat.cast_sub (Nat.ceil_mono (mul_le_mul_of_nonneg_right h m.le)),
      div_sub' m.ne', abs_div, abs_of_pos m, div_lt_div_iff_of_pos_right m]
  have f := Nat.ceil_lt_add_one (mul_nonneg ha m.le)
  have g := Nat.ceil_lt_add_one (mul_nonneg (ha.trans h) m.le)
  rw [abs_lt]
  constructor <;> linarith [Nat.le_ceil (a*M), Nat.le_ceil (b*M)]

/-- Bound the stated Gumbel diagonal discrepancy for positive laws. -/
theorem gumbelDiagonal (p q : Fin v → ℝ) (hp : ProbVec v p) (hq : ProbVec v q)
    (sp : ∀ i, 0 < p i) (sq : ∀ i, 0 < q i) :
    1 - (∑ i, 1 / ∑ j, max (p j / p i) (q j / q i)) ≤ 2 * tv p q / (1 + tv p q) := by
  have m : ∑ i, max (p i) (q i) = 1 + tv p q := by
    have e := sum_congr (s₁ := univ) rfl (fun i _ => max_add_min (p i) (q i))
    rw [sum_add_distrib, sum_add_distrib, hp.2, hq.2] at e
    rw [tv_eq_one_sub_overlap p q hp hq, overlap]
    linarith
  have n : 0 ≤ tv p q := by unfold tv; positivity
  have pos : 0 < 1 + tv p q := by positivity
  have lower (i : Fin v) : min (p i) (q i) / (1 + tv p q) ≤
      1 / ∑ j, max (p j / p i) (q j / q i) := by
    have t : 0 < ∑ j, max (p j / p i) (q j / q i) :=
      sum_pos (fun j _ => lt_max_of_lt_left (div_pos (sp j) (sp i))) ⟨i,mem_univ _⟩
    rw [div_le_div_iff₀ pos t, one_mul, ← m, mul_sum]
    refine sum_le_sum fun j _ => ?_
    rw [mul_max_of_nonneg _ _ (le_min (hp.1 i) (hq.1 i))]
    exact max_le_max ((mul_le_mul_of_nonneg_right (min_le_left _ _)
      (div_pos (sp j) (sp i)).le).trans_eq (mul_div_cancel₀ _ (sp i).ne'))
      ((mul_le_mul_of_nonneg_right (min_le_right _ _)
      (div_pos (sq j) (sq i)).le).trans_eq (mul_div_cancel₀ _ (sq i).ne'))
  have lo := sum_le_sum (s := univ) fun i _ => lower i
  rw [← sum_div, ← overlap, show overlap p q = 1 - tv p q by rw [tv_eq_one_sub_overlap p q hp hq]; ring] at lo
  refine (sub_le_sub_left lo 1).trans_eq ?_
  field_simp
  ring
end

section
/-- Probability of a particular success pattern in independent Bernoulli trials. -/
def patternProb (N : ℕ) (b : ℝ) (S : Finset ℕ) : ℝ := b^S.card * (1-b)^(N-S.card)

/-- Recover pass and majority failure formulas by summing pattern weights. -/
theorem iidLaws (N : ℕ) (b : ℝ) :
    (∑ S ∈ (range N).powerset, patternProb N b S) = 1 ∧
    (∑ S ∈ (range N).powerset, if S.Nonempty then patternProb N b S else 0) = passAt N b ∧
    (∑ S ∈ (range N).powerset, if S.card ≤ N/2 then patternProb N b S else 0) = voteFailure N b := by
  classical
  have all : (∑ S ∈ (range N).powerset, patternProb N b S) = 1 := by
    simpa [patternProb] using sum_pow_mul_eq_add_pow b (1-b) (range N)
  refine ⟨all,?_,?_⟩
  · have part := sum_filter_add_sum_filter_not (range N).powerset Finset.Nonempty (patternProb N b)
    rw [all, show ((range N).powerset.filter fun S => ¬ S.Nonempty) = {∅} by
      ext S; simp; grind, sum_singleton] at part
    rw [← sum_filter, passAt]
    simpa [patternProb] using eq_sub_of_add_eq part
  · have h := sum_powerset_apply_card (x := range N)
      (fun i => if i ≤ N/2 then b^i * (1-b)^(N-i) else (0:ℝ))
    simp only [card_range, nsmul_eq_mul] at h
    unfold patternProb
    rw [h, voteFailure]
    symm
    rw [← sum_subset (range_mono (show N/2+1 ≤ N+1 by omega)) (f := fun i =>
      (N.choose i : ℝ) * (if i ≤ N/2 then b^i * (1-b)^(N-i) else 0))]
    · exact sum_congr rfl fun i hi => by rw [ite_eq_left (Nat.le_of_lt_succ (mem_range.mp hi)), mul_comm]
    · intro i _ hi
      rw [ite_eq_right (fun h => hi (mem_range.mpr (Nat.lt_succ_of_le h))), mul_zero]

/-- Transfer the exponential majority failure bound across a probability gap. -/
theorem voteTransfer (N : ℕ) {a b δ : ℝ} (hd : |a-b| ≤ δ) (h : 1/2 + δ < a) (hb : b ≤ 1) :
    voteFailure N b ≤ Real.exp (-2*N*(a-1/2-δ)^2) := by
  obtain ⟨u,w⟩ := voteMargin hd h
  have t := voteTail N (show 1/2 ≤ b by linarith) hb
  refine t.1.trans (t.2.trans (Real.exp_le_exp.mpr ?_))
  exact mul_le_mul_of_nonpos_left (pow_le_pow_left₀ u.le w 2) (by
    exact mul_nonpos_of_nonpos_of_nonneg (by norm_num) (by positivity))

/-- A pairwise lead above twice the drift survives the perturbation. -/
theorem pluralityGap {a b x y δ : ℝ} (hc : |a-b| ≤ δ) (hj : |x-y| ≤ δ)
    (h : 2*δ < a-x) : 0 < a-x-2*δ ∧ a-x-2*δ ≤ b-y :=
  ⟨by linarith, by linarith [(abs_le.mp hc).2, (abs_le.mp hj).1]⟩
end

section Scaling
open Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V73.Qwen38FlashNext
open Chord.V73.UnifiedRep ParetoHub ExecutableHub DenseAttentionBridge BridgeTailTightening
open DecodeRegimeOptimization NativeMTPKernel PromptSubcircuitAndMTP

variable {v : ℕ} {τ R : ℝ}

/-- Independent pass and strict majority bounds with the probability gap capped at one. -/
def Transfer (a b D : ℝ) : Prop :=
  let δ := min 1 D
  |a-b| ≤ δ ∧ (∀ k, |passAt k a - passAt k b| ≤ passAt k δ) ∧
    ∀ N, 1/2 + δ < a → voteFailure N b ≤ Real.exp (-2*N*(a-1/2-δ)^2)

private theorem transferGap {a b D : ℝ} (ha : a ∈ Set.Icc (0:ℝ) 1) (hb : b ∈ Set.Icc (0:ℝ) 1)
    (h : |a-b| ≤ D) : Transfer a b D := by
  have g : |a-b| ≤ min 1 D := le_min (abs_le.mpr (by constructor <;>
    linarith [ha.1, ha.2, hb.1, hb.2])) h
  exact ⟨g, fun k => (passModulus k ha hb g (min_le_left _ _)).1, fun N hm => voteTransfer N g hm hb.2⟩

/-- Gap transfer for all admissible rates and for actual expectations of bounded tests. -/
def Outcomes {α : Type} [Fintype α] (p q : α → ℝ) (D : ℝ) : Prop :=
  (∀ a b : ℝ, a ∈ Set.Icc (0:ℝ) 1 → b ∈ Set.Icc (0:ℝ) 1 → |a-b| ≤ D → Transfer a b D) ∧
  ∀ f : α → ℝ, (∀ i, f i ∈ Set.Icc (0:ℝ) 1) →
    let a := ∑ i, p i * f i
    let b := ∑ i, q i * f i
    |a-b| ≤ D ∧ Transfer a b D

private theorem outcomes {α : Type} [Fintype α] {p q : α → ℝ} {D : ℝ}
    (hp : (∀ i, 0 ≤ p i) ∧ ∑ i, p i = 1) (hq : (∀ i, 0 ≤ q i) ∧ ∑ i, q i = 1)
    (h : (∑ i, |p i - q i|)/2 ≤ D) : Outcomes p q D := by
  refine ⟨fun _ _ => transferGap, ?_⟩
  intro f hf a b
  have unit (r : α → ℝ) (hr : (∀ i, 0 ≤ r i) ∧ ∑ i, r i = 1) :
      (∑ i, r i * f i) ∈ Set.Icc (0:ℝ) 1 :=
    ⟨sum_nonneg fun i _ => mul_nonneg (hr.1 i) (hf i).1,
      (sum_le_sum fun i _ => mul_le_of_le_one_right (hr.1 i) (hf i).2).trans_eq hr.2⟩
  let e := (Fintype.equivFin α).symm
  have t := rewardTV (p ∘ e) (q ∘ e) (f ∘ e)
    ⟨fun i => hp.1 _, (e.sum_comp p).trans hp.2⟩
    ⟨fun i => hq.1 _, (e.sum_comp q).trans hq.2⟩ (fun i => hf _)
  simp only [Function.comp_apply, tv, e.sum_comp (fun i => p i * f i),
    e.sum_comp (fun i => q i * f i), e.sum_comp (fun i => |p i - q i|)] at t
  exact ⟨t.trans h, transferGap (unit p hp) (unit q hq) (t.trans h)⟩

/-- A normalized next-token pair, its TV budget and induced success guarantees. -/
def StepBound (p q : RVec v) (D : ℝ) : Prop :=
  ProbVec v p ∧ ProbVec v q ∧ tv p q ≤ D ∧ Outcomes p q D

private theorem stepBound {p q : RVec v} {D : ℝ} (hp : ProbVec v p) (hq : ProbVec v q)
    (h : tv p q ≤ D) : StepBound p q D := ⟨hp,hq,h,outcomes hp hq h⟩

/-- Budget for two possibly different slices, charging all unmatched support first. -/
def sliceBudget (S T : Finset (Fin v)) (x y : RVec v) (R τ : ℝ) :=
  let m := 1 - min (∑ i ∈ S ∩ T, sliced S x i) (∑ i ∈ S ∩ T, sliced T y i)
  m + (1-m)*Real.tanh (R/(4*τ))

/-- Sufficient conditions on cooled logits for pure top-k or a stable nucleus cut. -/
def CutTest (c : Rule) (E S : Finset (Fin v)) (x y : RVec v) (L : ℝ) : Prop :=
  (c.m = 0 ∧ c.p = 1 ∧ 0 < c.k ∧ S ⊆ E ∧ S.card = c.k ∧
    ∀ i ∈ S, ∀ j ∈ E, j ∉ S → x j + L < x i) ∨
  ∃ B, stage c E x = B ∧ stage c E y = B ∧ S ⊆ B ∧
    (∀ i ∈ S, ∀ j ∈ B, j ∉ S → x j + L < x i) ∧
    Real.exp L * c.p * weight x (B \ S) ≤ (1-c.p) * weight x S ∧
    ∀ i ∈ S, Real.exp L * (1-c.p) * weight x (S.erase i) < c.p * weight x (B \ S.erase i)

private theorem cuts (hv : 0 < v) {x y : RVec v} {L : ℝ}
    (h : ∀ i j, (y j - x j) - (y i - x i) ≤ L)
    {c : Rule} {E S : Finset (Fin v)} (test : CutTest c E S x y L) :
    kept c E x = S ∧ kept c E y = S := by
  obtain ⟨i,_,hi⟩ := exists_min_image univ (fun j => y j - x j) ⟨⟨0,hv⟩, mem_univ _⟩
  let a := y i - x i
  have hd (j) : a ≤ y j - x j ∧ y j - x j ≤ a + L :=
    ⟨hi j (mem_univ _), sub_le_iff_le_add'.mp (h i j)⟩
  rcases test with ⟨hm,hp,hk,hs,hc,hg⟩ | ⟨B,hb,hb',hs,hg,hh,hl⟩
  · exact topK_stable hm hp hk hs hc (fun j _ => hd j) (by simpa using hg)
  · exact nucleus_stable hb hb' hs ((hd i).1.trans (hd i).2) (fun j _ => hd j)
      (by simpa using hg) (by simpa using hh) (by simpa using hl)

private theorem widthBound (hv : 0 < v) (u : RVec v) (h : ∀ i j, u j - u i ≤ R) :
    width hv u ≤ R := by
  refine sub_le_iff_le_add.mpr (sup'_le _ _ fun j _ => ?_)
  refine sub_le_iff_le_add'.mp (le_inf' _ _ fun i _ => ?_)
  exact sub_le_iff_le_add'.mpr (sub_le_iff_le_add.mp (h i j))

private theorem tanhMono {x y : ℝ} (h : x ≤ y) : Real.tanh x ≤ Real.tanh y := by
  rw [Real.tanh_eq, Real.tanh_eq, div_le_div_iff₀ (by positivity) (by positivity)]
  have he := Real.exp_le_exp.mpr (show x + -y ≤ y + -x by linarith)
  rw [Real.exp_add, Real.exp_add] at he
  linarith

/-- Greedy, temperature, arbitrary slice and native cut guarantees for a single oscillation cap. -/
def Decoding (hv : 0 < v) (z y : RVec v) (R τ : ℝ) : Prop :=
  let x := cool τ z
  let w := cool τ y
  let D := Real.tanh (R/(4*τ))
  ((∀ j, j ≠ greedyArgmax hv z → z j + R < z (greedyArgmax hv z)) →
    greedyArgmax hv z = greedyArgmax hv y) ∧
  StepBound (tempSoftmax τ z) (tempSoftmax τ y) D ∧
  tv (tempSoftmax τ z) (tempSoftmax τ y) ≤ R/(4*τ) ∧
  klSoftmax x w ≤ R^2/(8*τ^2) ∧
  (∀ S T : Finset (Fin v), S.Nonempty → T.Nonempty →
    StepBound (sliced S x) (sliced T w) (sliceBudget S T x w R τ) ∧
    (∀ i ∈ S, i ∉ T → forwardCost (sliced S x) (sliced T w) = ⊤)) ∧
  ∀ c E, E.Nonempty →
    StepBound (filteredDist c E x) (filteredDist c E w)
      (sliceBudget (kept c E x) (kept c E w) x w R τ) ∧
    ∀ S, CutTest c E S x w (R/τ) →
      kept c E x = S ∧ kept c E w = S ∧
      forwardCost (filteredDist c E x) (filteredDist c E w) ≤ ↑(R^2/(8*τ^2) : ℝ) ∧
      StepBound (filteredDist c E x) (filteredDist c E w) D

private theorem decode (hv : 0 < v) (ht : 0 < τ) (z y : RVec v)
    (h : ∀ i j, (y j - z j) - (y i - z i) ≤ R) : Decoding hv z y R τ := by
  let u := y - z
  have hu : z + u = y := add_sub_cancel _ _
  have hw := widthBound hv u h
  have hn : 0 ≤ width hv u := Chord.V73.OneShotQwen25Dense.osc_nonneg hv _
  have hr := hn.trans hw
  have scale {d : ℝ} (hd : d ≤ R) : Real.tanh (d/(4*τ)) ≤ Real.tanh (R/(4*τ)) :=
    tanhMono (by gcongr)
  have sq {d : ℝ} (hd : 0 ≤ d) (le : d ≤ R) : d^2/(8*τ^2) ≤ R^2/(8*τ^2) := by gcongr
  have t := temperature hv ht z u
  rw [hu] at t
  unfold Decoding
  intro x w D
  have hc (i j) : (w j - x j) - (w i - x i) ≤ R/τ := by
    simpa only [x,w,cool,sub_div] using div_le_div_of_nonneg_right (h i j) ht.le
  have bd (S T : Finset (Fin v)) (hs : S.Nonempty) (ht' : T.Nonempty) :
      StepBound (sliced S x) (sliced T w) (sliceBudget S T x w R τ) := by
    apply stepBound (slicedProb hv S hs x) (slicedProb hv T ht' w)
    have d := (boundary hv S T hs ht' x w (div_nonneg hr ht.le) (fun i _ j _ => hc i j)).2.2.1
    rw [show R/τ/4 = R/(4*τ) by ring] at d
    exact d
  refine ⟨exactGreedyEquiv hv z y R h, stepBound (tempSoftmaxProb hv τ z) (tempSoftmaxProb hv τ y)
    (t.2.1.trans (scale hw)), t.2.2.trans (by gcongr),
    (t.1.trans (min_le_left _ _)).trans (sq hn hw),
    fun S T hs ht' => ⟨bd S T hs ht', fun _ hi hj => supportLoss hv S T x w hi hj⟩, ?_⟩
  intro c E he
  have hs := keptNonempty c E he x
  refine ⟨bd _ _ hs (keptNonempty c E he w), ?_⟩
  intro S test
  obtain ⟨a,b⟩ := cuts hv hc test
  rw [a] at hs
  refine ⟨a,b,?_⟩
  unfold filteredDist
  rw [a,b]
  have hS := card_pos.mpr hs
  have hw' : width hS (onSet S u) ≤ R := widthBound hS _ (fun i j => h _ _)
  have s := sameSet hv ht S hs z u
  rw [hu] at s
  refine ⟨s.1.trans (WithTop.coe_le_coe.mpr
    (sq (Chord.V73.OneShotQwen25Dense.osc_nonneg hS _) hw')), ?_⟩
  apply stepBound (slicedProb hv S hs x) (slicedProb hv S hs w)
  unfold tv
  rw [sliceSum hv S x w (fun a b => |a-b|) (by simp)]
  have g := (temperature hS ht (onSet S z) (onSet S u)).2.1.trans (scale hw')
  rw [show onSet S z + onSet S u = onSet S y from congrArg (onSet S) hu] at g
  exact g

/-- Layer sensitivities and residuals are hypotheses. The row terms are certified by the charge. -/
def LayerLaw (H : HubSpec) : Prop :=
  ∀ (T L : ℕ) (_ : 0 < T) (hv : 0 < H.vocab) (b : ℕ → Charge H.d T)
    (z : ℕ → RVec H.vocab) (J e : ℕ → ℝ),
    (∀ l < L, 0 ≤ J l) →
    (∀ l < L, ∀ i j, (z (l+1) j - z (l+1) i) - (z l j - z l i) ≤
      J l * |drift (b l).a| + e l) →
    let R := ∑ l ∈ range L, (J l * fee (b l) + e l)
    (∀ i j, (z L j - z 0 j) - (z L i - z 0 i) ≤ R) ∧
      ∀ τ : ℝ, 0 < τ → Decoding hv (z 0) (z L) R τ

/-- Telescope certified row charges before applying the stochastic and greedy bounds. -/
theorem chordStochasticStep (H : HubSpec) : LayerLaw H := by
  intro T L ht hv b z J e hj step R
  have bd (x : Charge H.d T) : |drift x.a| ≤ fee x :=
    (rowLaw ht x.a x.p x.r x.M x.hr x.hm x.hv x.he x.hp).2.2.2
  have cap (i j) : (z L j - z 0 j) - (z L i - z 0 i) ≤ R := by
    rw [show z L j - z 0 j - (z L i - z 0 i) = (z L j - z L i) - (z 0 j - z 0 i) by ring,
      ← sum_range_sub (fun l => z l j - z l i)]
    refine sum_le_sum fun l hl => ?_
    have hlt := mem_range.mp hl
    exact (step l hlt i j).trans
      (add_le_add_left (mul_le_mul_of_nonneg_left (bd _) (hj l hlt)) _)
  exact ⟨cap, fun _ hτ => decode hv hτ _ _ cap⟩

/-- Step budgets may vary by prefix. Their reference expectations are bounded at each time. -/
def HorizonLaw (v : ℕ) : Prop :=
  ∀ (P Q : PrefixKernel v), (∀ k u, ProbVec v (P k u)) → (∀ k u, ProbVec v (Q k u)) →
    ∀ (H k : ℕ) (u : Fin k → Fin v) (δ : ℕ → ℝ) (d : (t : ℕ) → (Fin t → Fin v) → ℝ),
    (∀ t ∈ range H, ∀ w, StepBound (P (k+t) (Fin.append u w)) (Q (k+t) (Fin.append u w)) (d t w)) →
    (∀ t ∈ range H, (∑ w, wordProb P t k u w * d t w) ≤ δ t) →
    let D := ∑ t ∈ range H, δ t
    trajTV P Q H k u ≤ D ∧ Outcomes (wordProb P H k u) (wordProb Q H k u) D

/-- Compose temperature or slice certificates even when a forward cost is infinite. -/
theorem chordStochasticHorizon (v : ℕ) : HorizonLaw v := by
  intro P Q hp hq H k u δ d hs he D
  have h : trajTV P Q H k u ≤ D := by
    refine (trajectoryTV P Q hp hq H k u).trans (sum_le_sum fun t ht => ?_)
    exact (sum_le_sum fun w _ => mul_le_mul_of_nonneg_left (hs t ht w).2.2.1
      ((wordLaw P hp t k u).1 w)).trans (he t ht)
  exact ⟨h, outcomes (wordLaw P hp H k u) (wordLaw Q hq H k u) h⟩

/-- A continuous power allocation controls decoding when its cost plus residual bounds oscillation. -/
def AllocationLaw (hv : 0 < v) : Prop :=
  ∀ {ι : Type} [Fintype ι] [Nonempty ι] (s C : ι → ℝ), (∀ i, 0 < s i * C i) →
    ∀ p B ρ : ℝ, 0 < p → 0 < B →
    let r := fun i => (s i * C i) ^ (p+1)⁻¹
    let t := B / ∑ i, r i
    let a := fun i => t * r i
    let E := fun b : ι → ℝ => (∑ i, s i * C i / (b i)^p) + ρ
    let R := B / t^(p+1) + ρ
    (∀ i, 0 < a i) ∧ (∑ i, a i) = B ∧ E a = R ∧
    (∀ b : ι → ℝ, (∀ i, 0 < b i) → (∑ i, b i) ≤ B → b ≠ a → R < E b) ∧
    ∀ (z y : RVec v) (τ : ℝ), 0 < τ →
      (∀ i j, (y j - z j) - (y i - z i) ≤ E a) →
      Decoding hv z y R τ ∧
      ∀ m : ℝ, R < m → (∀ j, j ≠ greedyArgmax hv z → z j + m ≤ z (greedyArgmax hv z)) →
        greedyArgmax hv z = greedyArgmax hv y

/-- Strict optimality concerns the certified cap, without assuming strict changes in observed TV. -/
theorem chordOptimalAllocationStochastic (hv : 0 < v) : AllocationLaw hv := by
  intro ι _ _ s C hc p B ρ hp hb r t a E R
  obtain ⟨ha,hs,eq,lt⟩ := optimalHeadBudget s C hc hp hb
  have he : E a = R := congrArg (· + ρ) eq
  refine ⟨ha,hs,he,fun b h hB hn => he ▸ add_lt_add_left (lt b h hB hn.symm) ρ,?_⟩
  intro z y τ ht h
  have hd := decode hv ht z y (fun i j => (h i j).trans_eq he)
  exact ⟨hd, fun m hm hg => hd.1 fun j hj => (add_lt_add_right hm _).trans_le (hg j hj)⟩

private theorem zeroCharge (d : ℕ) : ∃ b : Charge d 1, fee b = 0 := by
  let a : Row d 1 := DenseAttentionBridge.start (fun _ => 0) (fun _ _ => 0)
    (fun _ => 0) (fun _ => 0) (fun _ => 0) (by simp [Bounds, dot])
  let f := fun i => dot a.q (a.k i)
  let p := fun u => max (cellMass (fun i : Fin 1 => f i) u)
    (cellMass (fun i : Fin 1 => approxScore a.cells a.lo a.width f i) u)
  refine ⟨⟨a,p,0,0,le_rfl,le_rfl,?_,?_,?_⟩,by simp [fee]⟩
  · intro i _
    exact (abs_zero : |(0:ℝ)| = 0).le
  · intro u _
    change DenseAttentionBridge.gap 0 / 2 ≤ 0
    simp [DenseAttentionBridge.gap, DenseAttentionBridge.slope]
  · exact fun _ _ => ⟨le_max_left _ _,le_max_right _ _⟩

private theorem demoRate (hv : 1 < v) (i : Fin v) (ht : 0 < τ) (x : ℝ) :
    tempSoftmax τ (fun j => if j = i then τ * Real.log ((v:ℝ)-1) + x else 0) i =
      Real.exp (x/τ) / (Real.exp (x/τ) + 1) := by
  have hn : 0 < (v:ℝ)-1 := sub_pos.mpr (by exact_mod_cast hv)
  have he : Real.exp ((τ * Real.log ((v:ℝ)-1) + x)/τ) = ((v:ℝ)-1) * Real.exp (x/τ) := by
    rw [add_div, mul_div_cancel_left₀ _ ht.ne', Real.exp_add, Real.exp_log hn]
  unfold tempSoftmax softmaxVec
  rw [← sum_erase_add _ _ (mem_univ i), sum_congr (s₁ := univ.erase i) rfl
    (g := fun _ => (1:ℝ)) (fun j hj => by simp [(mem_erase.mp hj).1])]
  simp only [ite_true, he, sum_const, nsmul_eq_mul, card_erase_of_mem (mem_univ i),
    card_univ, Fintype.card_fin, Nat.cast_sub hv.le, Nat.cast_one, mul_one]
  rw [show (v:ℝ)-1 + (v-1)*Real.exp (x/τ) = ((v:ℝ)-1)*(Real.exp (x/τ)+1) by ring,
    mul_div_mul_left _ _ hn.ne']

private theorem demoAllocation (hv : 0 < v) :
    let cost := fun b : Fin 2 → ℝ => ∑ i, 1 / b i
    let b : Fin 2 → ℝ := ![1/2,3/2]
    (∀ i, 0 < b i) ∧ (∑ i, b i) = 2 ∧
    cost (fun _ => 1) = 2 ∧ 2 < cost b ∧
    ∀ (z y : RVec v) (τ : ℝ), 0 < τ →
      (∀ i j, (y j - z j) - (y i - z i) ≤ 2) → Decoding hv z y 2 τ := by
  intro cost b
  have h := chordOptimalAllocationStochastic hv (fun _ : Fin 2 => 1) (fun _ => 1)
    (by norm_num) 1 2 0 (by norm_num) (by norm_num)
  norm_num [Fin.sum_univ_two] at h
  have hb : ∀ i, 0 < b i := by intro i; fin_cases i <;> norm_num [b]
  have hs : (∑ i, b i) = 2 := by norm_num [b,Fin.sum_univ_two]
  have hn : b ≠ fun _ => 1 := by intro e; have := congrFun e 0; norm_num [b] at this
  have lt := h.1 b (hb 0) (hb 1) (by simpa [Fin.sum_univ_two] using hs.le) hn
  refine ⟨hb,hs,by norm_num [cost,Fin.sum_univ_two],?_,?_⟩
  · simpa [cost,Fin.sum_univ_two] using lt
  · intro z y τ ht cap
    exact (h.2 z y τ ht (fun i j => by linarith only [cap i j])).1

/-- A one-layer example for every family member. The residual supplies the two logit units.
The two-head comparison uses positive real budgets. The rates are actual token probabilities. -/
def StochasticExample (H : HubSpec) (hv : 0 < H.vocab) : Prop :=
  let cost := fun b : Fin 2 → ℝ => ∑ i, 1 / b i
  let b : Fin 2 → ℝ := ![1/2,3/2]
  (∀ i, 0 < b i) ∧ (∑ i, b i) = 2 ∧ cost (fun _ => 1) = 2 ∧ 2 < cost b ∧
  ∃ (c : Charge H.d 1) (z y : RVec H.vocab) (i : Fin H.vocab) (τ : ℝ),
    fee c = 0 ∧ 0 < τ ∧
    (∀ j k, (y k - y j) - (z k - z j) ≤ 1 * |drift c.a| + 2) ∧
    Decoding hv z y (1 * fee c + 2) τ ∧ greedyArgmax hv z = greedyArgmax hv y ∧
    kept topOne univ (cool τ z) = {i} ∧ kept topOne univ (cool τ y) = {i} ∧
    Real.tanh (2/(4*τ)) = 1/7 ∧
    let a := tempSoftmax τ z i
    let q := tempSoftmax τ y i
    a = 256/337 ∧ q = 16/25 ∧ 1/2 + 1/7 < a ∧
    0 < |passAt 2 a - passAt 2 q| ∧ |passAt 2 a - passAt 2 q| ≤ passAt 2 (1/7) ∧
    voteFailure 3 q ≤ Real.exp (-2*3*(a-1/2-1/7)^2) ∧
    Real.exp (-2*3*(a-1/2-1/7)^2) < 1

/-- Construct the example by moving the distinguished logit down two units. -/
theorem stochasticExample (H : HubSpec) (h : 1 < H.vocab) (hv : 0 < H.vocab) :
    StochasticExample H hv := by
  obtain ⟨hb,hs,eq,lt,opt⟩ := demoAllocation hv
  obtain ⟨c,hc⟩ := zeroCharge H.d
  let i : Fin H.vocab := ⟨0,hv⟩
  let τ := 1 / Real.log (4/3)
  have hl := Real.log_pos (by norm_num : (1:ℝ) < 4/3)
  have ht : 0 < τ := one_div_pos.mpr hl
  let m := τ * Real.log ((H.vocab:ℝ)-1)
  have hm : 0 ≤ m := mul_nonneg ht.le (Real.log_nonneg (by
    have : (2:ℝ) ≤ H.vocab := by exact_mod_cast h
    linarith))
  let z : RVec H.vocab := fun j => if j = i then m + 4 else 0
  let y : RVec H.vocab := fun j => if j = i then m + 2 else 0
  have cap (j k) : (y k - z k) - (y j - z j) ≤ 2 := by
    unfold y z
    split_ifs <;> linarith
  have step (j k) : (y k - y j) - (z k - z j) ≤ 1 * |drift c.a| + 2 := by
    linarith only [cap j k, abs_nonneg (drift c.a)]
  let f := fun l : ℕ => if l = 0 then z else y
  have layer := chordStochasticStep H 1 1 (by decide) hv (fun _ => c) f (fun _ => 1)
    (fun _ => 2) (by simp) (by intro l hl; rw [show l = 0 by omega]; exact step)
  have hd := opt z y τ ht cap
  have gap (j) (hj : j ≠ i) : z j + 2 < z i := by simp [z,hj]; linarith
  have win : greedyArgmax hv z = i := by
    by_contra hn
    linarith [gap _ hn, (greedyArgmax_spec hv z).2 i]
  have cut : CutTest topOne univ {i} (cool τ z) (cool τ y) (2/τ) := by
    refine Or.inl ⟨rfl,rfl,by exact Nat.zero_lt_one,subset_univ _,card_singleton _,?_⟩
    intro j hj k _ hk
    rw [mem_singleton.mp hj]
    simpa only [cool,add_div] using div_lt_div_of_pos_right (gap k (mt mem_singleton.mpr hk)) ht
  obtain ⟨a,b,_⟩ := (hd.2.2.2.2.2 topOne univ ⟨i,mem_univ _⟩).2 _ cut
  have dt : Real.tanh (2/(4*τ)) = 1/7 := by
    rw [show 2/(4*τ) = Real.log (4/3)/2 by unfold τ; field_simp; ring,
      tanh_half_eq_exp_sub_one_div, Real.exp_log (by norm_num)]
    norm_num
  have rate (n : ℕ) : Real.exp (n/τ) = (4/3:ℝ)^n := by
    rw [show (n:ℝ)/τ = n * Real.log (4/3) by simp [τ], Real.exp_nat_mul,
      Real.exp_log (by norm_num)]
  have pa : tempSoftmax τ z i = 256/337 := by
    have r := rate 4
    norm_num at r
    exact (demoRate h i ht 4).trans (by rw [r]; norm_num)
  have pb : tempSoftmax τ y i = 16/25 := by
    have r := rate 2
    norm_num at r
    exact (demoRate h i ht 2).trans (by rw [r]; norm_num)
  refine ⟨hb,hs,eq,lt,c,z,y,i,τ,hc,ht,step,?_,hd.1 (by rw [win]; exact gap),a,b,dt,?_⟩
  · simpa [f] using layer.2 τ ht
  · dsimp only
    rw [pa,pb]
    have tr := hd.2.1.2.2.2.1 (256/337) (16/25) (by norm_num [Set.mem_Icc])
      (by norm_num [Set.mem_Icc]) (by rw [dt]; norm_num)
    rw [dt] at tr
    unfold Transfer at tr
    rw [min_eq_right (by norm_num : (1:ℝ)/7 ≤ 1)] at tr
    refine ⟨rfl,rfl,by norm_num,by norm_num [passAt],tr.2.1 2,?_,Real.exp_lt_one_iff.mpr (by norm_num)⟩
    simpa using tr.2.2 3 (by norm_num)

/-- All seven listed hubs inherit the native plan and row, decoding, horizon and allocation laws.
The example is a mathematical instance for each shape, independent of checkpoint data. -/
theorem sevenStochasticAttentionBridge (H : HubSpec) (h : H ∈ family) :
    Certified H ∧ Nonempty (HubModel H) ∧ TailTightened H ∧
    (∃ R : OptimizedPlan H, PlanCertified H R ∧ planLaw H R) ∧
    LayerLaw H ∧ HorizonLaw H.vocab ∧
    (∃ hv : 0 < H.vocab, AllocationLaw hv ∧ StochasticExample H hv) ∧
    ∀ (T L : ℕ) (_ : 0 < T) (hv : 0 < H.vocab) (b : ℕ → Charge H.d T)
      (z : ℕ → RVec H.vocab) (J e : ℕ → ℝ),
      (∀ l < L, 0 ≤ J l) →
      (∀ l < L, ∀ i j, (z (l+1) j - z (l+1) i) - (z l j - z l i) ≤
        J l * |drift (b l).a| + e l) →
      let R := ∑ l ∈ range L, (J l * fee (b l) + e l)
      let w := greedyArgmax hv (z 0)
      ((∀ j, j ≠ w → z 0 j + R < z 0 w) → w = greedyArgmax hv (z L)) ∧
      Real.sqrt (klSoftmax (z 0) (z L)/2) ≤ R/4 ∧
      ∀ r : RVec H.vocab, (∀ i, 0 ≤ r i ∧ r i ≤ 1) →
        |∑ i, r i * softmaxVec (z 0) i - ∑ i, r i * softmaxVec (z L) i| ≤ R/4 := by
  obtain ⟨cert,model,tail,base⟩ := sevenAttentionAccuracyBridge H h
  obtain ⟨_,_,_,_,_,size,plan⟩ := NativeMTPKernel.sevenNative H h
  have hv : 0 < H.vocab := by omega
  exact ⟨cert,model,tail,plan,chordStochasticStep H,chordStochasticHorizon H.vocab,
    ⟨hv,chordOptimalAllocationStochastic hv,stochasticExample H (by omega) hv⟩,base⟩

end Scaling
end
end Chord.V80.AttentionAccuracyAndScalingLaw
