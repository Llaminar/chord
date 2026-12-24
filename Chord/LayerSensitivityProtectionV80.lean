-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.AutoregressiveTerminationStabilityV80
import Chord.ZeroShotDenseToMoEKLDV80

/-!
# Module 72. Layer sensitivity and full-support protection

Scope (#444). Exact ℝ arithmetic. Risk is a proxy. Fixed-band blindness uses
exact matched spend, with an explicit share condition for prescribed gaps.
Crossing72 gives synthetic bias sharpness examples. The real feature-stage
witnesses change the last stage with identical biases and zero outputDefect.
A single nonzero embedding row suffices for both tied and untied readouts.
Storage counts weight payload only and excludes metadata. No empirical,
checkpoint or hardware claims.
-/

namespace Chord.V80.LayerSensitivityProtection

noncomputable section
open Finset Real ParetoHub ExecutableHub AttentionAccuracyAndScalingLaw
open RetrievalBudgetAndTailCert UniversalHubCalibration AutoregressiveTerminationStability
open Chord.V73.UnifiedRep Chord.V73.GroupedPaged.Subquadratic
open Chord.V67 Chord.V70 DecodeRegimeOptimization NativeMTPKernel PromptSubcircuitAndMTP
open ZeroShotDenseToMoEKLD
open scoped RealInnerProductSpace

variable {H : HubSpec} {P : AttentionHubProfile H}

/-- Inverse-effort risk with sensitivities s. -/
def layerRisk72 {ι : Type} [Fintype ι] (s b : ι → ℝ) : ℝ := ∑ i, s i / b i

/-- Optimal continuous effort at prices c. -/
def kktAlloc72 {ι : Type} [Fintype ι] (s c : ι → ℝ) (B : ℝ) (i : ι) : ℝ :=
  (B / ∑ j, √(s j * c j)) * √(s i / c i)

/-- Sharp optimum, uniqueness and gain relative to equal effort. -/
def Optimal72 {ι : Type} [Fintype ι] (s c : ι → ℝ) (B : ℝ) : Prop :=
  let a := kktAlloc72 s c B
  let u : ι → ℝ := fun _ => B / ∑ i, c i
  let z := ∑ i, √(s i * c i)
  (∀ i, 0 < a i) ∧ (∑ i, c i * a i) = B ∧ layerRisk72 s a = z^2 / B ∧
  (∀ b : ι → ℝ, (∀ i, 0 < b i) → (∑ i, c i * b i) ≤ B → b ≠ a →
    layerRisk72 s a < layerRisk72 s b) ∧
  ((∃ i j, s i / c i ≠ s j / c j) → layerRisk72 s a < layerRisk72 s u ∧
    layerRisk72 s a / layerRisk72 s u = z^2 / ((∑ i, c i) * ∑ i, s i) ∧
    z^2 / ((∑ i, c i) * ∑ i, s i) < 1)

theorem kktLayerAllocation72 {ι : Type} [Fintype ι] [Nonempty ι] (s c : ι → ℝ)
    (hs : ∀ i, 0 < s i) (hc : ∀ i, 0 < c i) {B : ℝ} (hB : 0 < B) :
    Optimal72 s c B := by
  unfold Optimal72
  intro a u z
  have hz : 0 < z := sum_pos (fun i _ => Real.sqrt_pos_of_pos (mul_pos (hs i) (hc i))) univ_nonempty
  have ht := div_pos hB hz
  let spend (b : ι → ℝ) (i : ι) := c i * b i
  let loss (x : ι → ℝ) := ∑ i, s i * c i / x i
  have risk (b) : loss (spend b) = layerRisk72 s b := by
    refine sum_congr rfl fun i _ => ?_
    unfold spend
    rw [mul_comm (s i), mul_div_mul_left _ _ (hc i).ne']
  have opt : (fun i => B / z * √(s i * c i)) = spend a := by
    funext i
    change B / z * √(s i * c i) = c i * (B / z * √(s i / c i))
    rw [Real.sqrt_mul (hs i).le, Real.sqrt_div (hs i).le, mul_left_comm (c i)]
    congr 1
    rw [← mul_div_assoc, eq_div_iff (Real.sqrt_pos_of_pos (hc i)).ne', mul_assoc,
      Real.mul_self_sqrt (hc i).le, mul_comm]
  have law := optimalHeadBudget s c (fun i => mul_pos (hs i) (hc i))
    (show (0 : ℝ) < 1 by norm_num) hB
  simp only [one_add_one_eq_two, show (2 : ℝ)⁻¹ = 1 / 2 by norm_num, ← Real.sqrt_eq_rpow,
    Real.rpow_one, Real.rpow_two] at law
  let x := fun i => B / z * √(s i * c i)
  change (∀ i, 0 < x i) ∧ (∑ i, x i) = B ∧ loss x = B / (B / z)^2 ∧
    ∀ y, (∀ i, 0 < y i) → (∑ i, y i) ≤ B → x ≠ y → loss x < loss y at law
  unfold x at law
  rw [opt, risk] at law
  obtain ⟨_, budget, val, best⟩ := law
  have exactRisk : layerRisk72 s a = z^2 / B := by rw [val]; field_simp
  have strict (b : ι → ℝ) (hb : ∀ i, 0 < b i) (cost : (∑ i, c i * b i) ≤ B) (ne : b ≠ a) :
      layerRisk72 s a < layerRisk72 s b := by
    rw [← risk b]
    apply best _ (fun i => mul_pos (hc i) (hb i)) cost
    exact fun e => ne (funext fun i => mul_left_cancel₀ (hc i).ne' (congrFun e.symm i))
  refine ⟨fun i => mul_pos ht (Real.sqrt_pos_of_pos (div_pos (hs i) (hc i))),
    budget, exactRisk, strict, ?_⟩
  rintro ⟨i, j, ne⟩
  have cp := sum_pos (s := univ) (fun k _ => hc k) univ_nonempty
  have up (k) : 0 < u k := div_pos hB cp
  have gain : layerRisk72 s a < layerRisk72 s u := by
    apply strict u up
    · unfold u
      rw [← sum_mul, mul_div_cancel₀ _ cp.ne']
    · intro e
      have eq : a i = a j := (congrFun e.symm i).trans (congrFun e j)
      exact ne ((Real.sqrt_inj (div_pos (hs i) (hc i)).le (div_pos (hs j) (hc j)).le).mp
        (mul_left_cancel₀ ht.ne' eq))
  have ratio : layerRisk72 s a / layerRisk72 s u = z^2 / ((∑ k, c k) * ∑ k, s k) := by
    rw [exactRisk]
    unfold layerRisk72 u
    rw [← sum_div, div_div_eq_mul_div, ← mul_div_assoc, div_mul_cancel₀ _ hB.ne', div_div]
  refine ⟨gain, ratio, ?_⟩
  rw [← ratio]
  exact (div_lt_one (sum_pos (fun k _ => div_pos (hs k) (up k)) univ_nonempty)).mpr gain

theorem cauchySchwarzGain72 {ι : Type} [Fintype ι] [Nonempty ι] (s c b : ι → ℝ)
    (hs : ∀ i, 0 < s i) (hc : ∀ i, 0 < c i) {B : ℝ} (hB : 0 < B)
    (hb : ∀ i, 0 < b i) (cost : (∑ i, c i * b i) ≤ B) :
    (∑ i, √(s i * c i))^2 / B ≤ layerRisk72 s b ∧
    ((∑ i, √(s i * c i))^2 / B = layerRisk72 s b ↔ b = kktAlloc72 s c B) := by
  obtain ⟨_, _, value, best, _⟩ := kktLayerAllocation72 s c hs hc hB
  rw [← value]
  by_cases e : b = kktAlloc72 s c B
  · simp [e]
  have lt := best b hb cost e
  exact ⟨lt.le, iff_of_false lt.ne e⟩

theorem permEquivariant72 {ι : Type} [Fintype ι] (s c : ι → ℝ) (B : ℝ) (σ : Equiv.Perm ι) :
    (∀ i, kktAlloc72 (s ∘ σ) (c ∘ σ) B i = kktAlloc72 s c B (σ i)) ∧
    layerRisk72 (s ∘ σ) (kktAlloc72 (s ∘ σ) (c ∘ σ) B) = layerRisk72 s (kktAlloc72 s c B) := by
  have eq (i) : kktAlloc72 (s ∘ σ) (c ∘ σ) B i = kktAlloc72 s c B (σ i) := by
    simp only [kktAlloc72, Function.comp_apply, Equiv.sum_comp σ (fun j => √(s j * c j))]
  refine ⟨eq, ?_⟩
  simp only [layerRisk72, eq, Function.comp_apply]
  exact Equiv.sum_comp σ (fun j => s j / kktAlloc72 s c B j)

section Bands
variable {ι : Type} [Fintype ι]

private theorem missed72 (S : Finset ι) (h : S ≠ univ) : ∃ i, i ∉ S := by
  by_contra! all
  exact h (eq_univ_of_forall all)

private theorem breach72 {s b : ι → ℝ} (hs : ∀ i, 0 < s i) (hb : ∀ i, 0 < b i)
    (l : ι) {K : ℝ} (h : K * b l < s l) : K < layerRisk72 s b :=
  ((lt_div_iff₀ (hb l)).2 h).trans_le
    (single_le_sum (f := fun i => s i / b i) (fun i _ => (div_pos (hs i) (hb i)).le) (mem_univ l))

/-- One spike defeats every allocation in the given budget. -/
theorem fixedBandBlindness72 (S : Finset ι) (h : S ≠ univ) (c : ι → ℝ)
    (hc : ∀ i, 0 < c i) {B m M ε : ℝ} {L : ℕ} (hB : 0 < B) (hm : 0 < m)
    (hM : 1 < M) (hl : 0 < L) (he : 0 < ε) :
    ∃ l ∉ S, ∃ s : ι → ℝ, (∀ i, 0 < s i) ∧ M ≤ s l / m ∧ m < s l ∧
      (∀ i, i ≠ l → s i = m) ∧ ∀ b : ι → ℝ, (∀ i, 0 < b i) → (∑ i, c i * b i) ≤ B →
      2 * ε^2 / L < layerRisk72 s b ∧ ε < √(L * layerRisk72 s b / 2) := by
  classical
  obtain ⟨l,ho⟩ := missed72 S h
  let K := 2 * ε^2 / L
  let s := fun i => if i = l then M*m + K*(B/c l) else m
  have kp : 0 < K := by unfold K; positivity
  have pos := mul_pos kp (div_pos hB (hc l))
  have gt : m < M*m := lt_mul_of_one_lt_left hm hM
  have hs (i) : 0 < s i := by unfold s; split <;> linarith
  refine ⟨l,ho,s,hs,(le_div_iff₀ hm).2 ?_,?_,fun i hi => ite_eq_right hi,?_⟩
  · simp [s,pos.le]
  · simpa [s] using gt.trans (lt_add_of_pos_right _ pos)
  intro b hb cost
  have le : b l ≤ B / c l := by
    rw [le_div_iff₀ (hc l),mul_comm]
    exact (single_le_sum (f := fun i => c i * b i)
      (fun i _ => (mul_pos (hc i) (hb i)).le) (mem_univ l)).trans cost
  have br := breach72 hs hb l (K := K) (by
    simp only [s,ite_true]
    exact (mul_le_mul_of_nonneg_left le kp.le).trans_lt (lt_add_of_pos_left _ (hm.trans gt)))
  exact ⟨br,lt_of_not_ge fun e => br.not_ge ((safeIff70 he.le hl).1 e)⟩

/-- Positive uniform background and a single strict peak. -/
def Peak72 (s : ι → ℝ) (l : ι) : Prop :=
  (∀ i, 0 < s i) ∧ ∃ δ : ℝ, 0 < δ ∧ δ < s l ∧ ∀ i, i ≠ l → s i = δ

variable [Nonempty ι]

private theorem separate72 (l : ι) (a c : ι → ℝ) (ha : ∀ i, 0 < a i) (hc : ∀ i, 0 < c i)
    {B M K : ℝ} (hB : 0 < B) (cost : (∑ i, c i * a i) ≤ B)
    (hp : 0 < M) (room : M < K * a l) :
    ∃ s, Peak72 s l ∧ layerRisk72 s (kktAlloc72 s c B) < K ∧ M < s l := by
  classical
  let U := ∑ i, (a i)⁻¹
  have hu : 0 < U := sum_pos (fun i _ => inv_pos.mpr (ha i)) univ_nonempty
  have lt := (div_lt_iff₀ (ha l)).2 room
  let δ := ((K - M / a l) / 2) / U
  have hd : 0 < δ := div_pos (half_pos (sub_pos.mpr lt)) hu
  let s := fun i => (if i = l then M else 0) + δ
  have hs (i) : 0 < s i := add_pos_of_nonneg_of_pos (ite_nonneg hp.le le_rfl) hd
  have top : s l = M + δ := by simp [s]
  refine ⟨s,⟨hs,δ,hd,by rw [top]; exact lt_add_of_pos_left _ hp,
    fun i hi => by simp [s,hi]⟩,?_,by rw [top]; exact lt_add_of_pos_right _ hd⟩
  have le : layerRisk72 s (kktAlloc72 s c B) ≤ layerRisk72 s a := by
    by_cases eq : a = kktAlloc72 s c B
    · exact le_of_eq (congrArg (layerRisk72 s) eq.symm)
    exact ((kktLayerAllocation72 s c hs hc hB).2.2.2.1 a ha cost eq).le
  apply le.trans_lt
  have eq : layerRisk72 s a = M / a l + δ * U := by
    simp [layerRisk72,s,add_mul,sum_add_distrib,U,mul_sum,div_eq_mul_inv,ite_mul]
  rw [eq,show δ * U = _ from div_mul_cancel₀ ((K - M / a l)/2) hu.ne']
  linarith only [lt]

private theorem fund72 (l : ι) (c : ι → ℝ) (hc : ∀ i, 0 < c i)
    {B u : ℝ} (hu : 0 < u) (gap : c l * u < B) :
    ∃ a : ι → ℝ, (∀ i, 0 < a i) ∧ (∑ i, c i * a i) = B ∧ u < a l := by
  classical
  let n : ℝ := Fintype.card ι
  have hn : 0 < n := by unfold n; exact_mod_cast (Fintype.card_pos (α := ι))
  let r := (B - c l * u) / n
  have hr : 0 < r := div_pos (sub_pos.mpr gap) hn
  let a := fun i => (if i = l then u else 0) + r / c i
  refine ⟨a,fun i => add_pos_of_nonneg_of_pos (ite_nonneg hu.le le_rfl) (div_pos hr (hc i)),?_,
    by simpa [a] using lt_add_of_pos_right u (div_pos hr (hc l))⟩
  have eq (i) : c i * a i = (if i = l then c i * u else 0) + r := by
    simp [a,mul_add,mul_ite,mul_div_cancel₀ _ (hc i).ne']
  simp only [eq,sum_add_distrib,Fintype.sum_ite_eq',sum_const,card_univ,nsmul_eq_mul]
  rw [show (Fintype.card ι : ℝ) * r = _ from mul_div_cancel₀ (B - c l * u) hn.ne']
  ring

omit [Nonempty ι] in
/-- A single positive profile separates all feasible band allocations with the stated share. -/
theorem fixedBandVsKKT72 (S : Finset ι) (hS : S.Nonempty) (l : ι) (ho : l ∉ S) (c : ι → ℝ)
    (hc : ∀ i, 0 < c i) {η B ε : ℝ} {L : ℕ} (hη : 0 < η) (small : η < 1)
    (hB : 0 < B) (hl : 0 < L) (he : 0 < ε) :
    ∃ s, Peak72 s l ∧ layerRisk72 s (kktAlloc72 s c B) < 2 * ε^2 / L ∧
      √(L * layerRisk72 s (kktAlloc72 s c B) / 2) ≤ ε ∧
      ∀ b : ι → ℝ, (∀ i, 0 < b i) → (∑ i, c i * b i) ≤ B →
        (1-η)*B ≤ ∑ i ∈ S, c i * b i → 2 * ε^2 / L < layerRisk72 s b := by
  classical
  obtain ⟨j,_⟩ := hS
  have : Nonempty ι := ⟨j⟩
  let u := η * B / c l
  let K := 2 * ε^2 / L
  have hk : 0 < K := by unfold K; positivity
  have hu := div_pos (mul_pos hη hB) (hc l)
  have gap : c l * u < B := by
    rw [show c l * u = η * B from mul_div_cancel₀ _ (hc l).ne']
    exact mul_lt_of_lt_one_left hB small
  obtain ⟨a,ha,cost,gt⟩ := fund72 l c hc hu gap
  obtain ⟨s,pk,lt,br⟩ := separate72 l a c ha hc hB cost.le (mul_pos hk hu)
    (mul_lt_mul_of_pos_left gt hk)
  refine ⟨s,pk,lt,(safeIff70 he.le hl).2 lt.le,?_⟩
  intro b hb cap inside
  apply breach72 pk.1 hb l
  apply lt_of_le_of_lt _ br
  apply mul_le_mul_of_nonneg_left _ hk.le
  rw [le_div_iff₀ (hc l),mul_comm]
  have le := single_le_sum (f := fun i => c i * b i)
    (fun i _ => (mul_pos (hc i) (hb i)).le) (mem_compl.mpr ho)
  linarith only [le,cap,inside,sum_add_sum_compl S (fun i => c i * b i)]

end Bands

section Geometry
variable {V : Type} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

theorem orthogonalPruningLowerBound72 (h p q : V) (θ : ℝ) (dec : h = p + q)
    (orth : ⟪p,q⟫ = 0) (angle : ‖q‖ = |sin θ| * ‖h‖) :
    ‖h - p‖^2 = sin θ ^ 2 * ‖h‖^2 ∧
    ∀ v : V, ⟪v,q⟫ = 0 → sin θ ^ 2 * ‖h‖^2 ≤ ‖h - v‖^2 := by
  have sq : ‖q‖^2 = sin θ ^ 2 * ‖h‖^2 := by rw [angle,mul_pow,sq_abs]
  refine ⟨by rw [show h - p = q by rw [dec,add_sub_cancel_left],sq],?_⟩
  intro v hv
  have z : ⟪p-v,q⟫ = 0 := by rw [inner_sub_left,orth,hv,sub_zero]
  rw [← sq,show h-v = p-v+q by rw [dec]; abel,pow_two,pow_two,
    norm_add_sq_eq_norm_sq_add_norm_sq_of_inner_eq_zero _ _ z]
  exact le_add_of_nonneg_left (mul_self_nonneg _)

/-- Exact errors on complementary supports. The angle refers to a supplied reference vector. -/
def Pruning72 (V : Type) [NormedAddCommGroup V] [InnerProductSpace ℝ V] (m : ℕ) : Prop :=
  ∀ (K : Finset (Fin m)), K ≠ univ → ∀ (g u : RVec m) (D : Fin m → V),
    let f := fun j => swigluScalar (g j) (u j)
    let y := fun j => f j • D j
    let e := (∑ j, y j) - ∑ j ∈ K, y j
    (∃ j, j ∉ K) ∧
    (∀ (x : V) (U : Fin m → V), (∀ j, u j = ⟪U j,x⟫) →
      ‖e‖ ≤ ∑ j ∈ Kᶜ, |siluAct (g j)| * (‖U j‖ * ‖x‖) * ‖D j‖) ∧
    ((∀ j ∉ K, g j = 0 ∨ u j = 0) → e = 0) ∧
    ((∀ j ∈ K, g j = 0 ∨ u j = 0) →
      (∑ j ∈ K, y j) = 0 ∧ ‖e‖ = ‖∑ j ∈ Kᶜ, y j‖ ∧
      (Orthonormal ℝ (fun j : {j : Fin m // j ∉ K} => D j.val) → ‖e‖^2 = ∑ j ∈ Kᶜ, f j ^ 2) ∧
      ∀ (a : V) (θ : ℝ), ‖∑ j, y j‖ = |sin θ| * ‖a‖ → ‖e‖^2 = sin θ ^ 2 * ‖a‖^2)

theorem swigluPruningBlindness72 (V : Type) [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (m : ℕ) : Pruning72 V m := by
  intro K hk g u D f y e
  have eq : e = ∑ j ∈ Kᶜ, y j := sub_eq_iff_eq_add.mpr (sum_compl_add_sum K y).symm
  have zero (j) (h : g j = 0 ∨ u j = 0) : y j = 0 := by
    rcases h with h | h <;> simp [y,f,swigluScalar,siluAct,h]
  refine ⟨missed72 K hk,?_,fun h => eq.trans (sum_eq_zero fun j hj =>
    zero j (h j (mem_compl.mp hj))),?_⟩
  · intro x U hu
    rw [eq]
    simpa only [y,f,hu] using (gateFirstSkipBound Kᶜ x g U D).1
  intro h
  have z := sum_eq_zero (s := K) (f := y) fun j hj => zero j (h j hj)
  refine ⟨z,congrArg norm eq,?_,?_⟩
  · intro orth
    rw [eq,← real_inner_self_eq_norm_sq]
    have hm (i : Fin m) : i ∈ Kᶜ ↔ i ∉ K := mem_compl
    rw [sum_subtype _ hm y, sum_subtype _ hm (fun i => f i ^ 2)]
    simpa [sq] using orth.inner_sum (fun i => f i) (fun i => f i) univ
  · intro a θ ha
    rw [show e = ∑ j, y j by unfold e; rw [z,sub_zero],ha,mul_pow,sq_abs]

end Geometry

/-- Family count, radix, code limit, nibble maximum, shared divisor, SiLU ratio and mass slack. -/
def policyTuple72 : ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ :=
  (family8.length, policyTuple65.2.1, policyTuple65.1, policyTuple65.2.2.1,
   policyTuple70.2.2.1, policyTuple65.2.2.2.2.1, policyTuple65.2.2.2.2.2.1, policyTuple70.2.2.2.2.2.2.2)

theorem policyLedger72 : policyTuple72 = (8, 16, 127, 15, 2, 11, 10, 0) := rfl

/-- Total scalar weights `(gate, up, down)` of one dense SwiGLU `Feature d m`. -/
def featureWeightCount72 (d m : ℕ) := 3 * d * m

/-- Total scalar weights of one `Expert d w sq` (`3` matrices if SwiGLU, `2` if squared). -/
def expertWeightCount72 (d w : ℕ) (sq : Bool) := (if sq = false then 3 else 2) * d * w

/-- Total scalar expert weights of one `Op.feature` bank (routed plus shared). -/
def bankWeightCount72 (d : ℕ) (b : Bank) :=
  b.experts * expertWeightCount72 b.latent b.width b.square +
    b.shared * expertWeightCount72 d b.width b.square

/-- Feature-stage scalar weight count of a single hub operation (`0` for non-feature ops). -/
def opFeatureWeightCount72 (d : ℕ) : Op → ℕ
  | .feature b => bankWeightCount72 d b
  | _ => 0

/-- Total scalar feature-stage weight count summed across every operation in `H.ops`. -/
def hubFeaturePayload72 (H : HubSpec) :=
  ∑ i : Fin H.ops.length, opFeatureWeightCount72 H.d (H.ops.get i)

/-- Ideal split-nibble weight-payload identities and strict comparisons for payload count `W`. -/
def PayloadLaw72 (W : ℕ) : Prop :=
  let w : ℝ := W
  w / 2 + w / 2 = w ∧ (0 < W → w / 2 < w ∧ w < w + w / 2 ∧ w < 2 * w)

theorem payloadLaw72 (W : ℕ) : PayloadLaw72 W := by
  have hp := (bitPlaneStorageAndTraffic (α := 1) (ρ := 1 / 2)
    (by norm_num) (by norm_num) (by norm_num) le_rfl).1
  unfold PayloadLaw72
  intro w
  refine ⟨by linarith only [congrArg (w * ·) hp.1], fun h => ?_⟩
  have hw : 0 < w := Nat.cast_pos.mpr h
  have lt := mul_lt_mul_of_pos_left hp.2 hw
  exact ⟨by linarith, by linarith only [lt], by linarith⟩

section Planes
variable {d m : ℕ}

/-- Split-nibble bit-plane radix (`16`) from `policyTuple72`. -/
abbrev radix72 := policyTuple72.2.1
/-- Symmetric signed W8 magnitude limit (`127`) from `policyTuple72`. -/
abbrev limit72 := policyTuple72.2.2.1
/-- Maximum unsigned 4-bit nibble value (`15`) from `policyTuple72`. -/
abbrev nib72 := policyTuple72.2.2.2.1
/-- Shared half-step / Pinsker divisor (`2`) from `policyTuple72`. -/
abbrev divisor72 := policyTuple72.2.2.2.2.1
/-- Derived signed high-nibble offset (`radix72 / divisor72 = 8`). -/
abbrev offset72 : ℤ := ↑(radix72 / divisor72)
/-- Certified SiLU Lipschitz constant (`11 / 10`) from `policyTuple72`. -/
abbrev lip72 : ℝ := (policyTuple72.2.2.2.2.2.1 : ℝ) / policyTuple72.2.2.2.2.2.2.1

/-- One symmetric W8 row with arbitrary nearest-code tie breaking. -/
def QuantRow72 (w v : RVec d) (s : ℝ) : Prop :=
  0 < s ∧ (∀ r, |w r| ≤ (limit72 : ℕ) * s) ∧ ∃ q : Fin d → ℤ,
    (∀ r z, |w r - (q r : ℝ) * s| ≤ |w r - (z : ℤ) * s|) ∧ ∀ r, v r = s * q r

/-- Full gate, up and down projections with independent positive row scales. -/
def Quantized72 (A B : Feature d m) (g u : RVec m) (p : RVec d) : Prop :=
  (∀ i, QuantRow72 (A.gate i) (B.gate i) (g i)) ∧
  (∀ i, QuantRow72 (A.up i) (B.up i) (u i)) ∧
  (∀ j, QuantRow72 (A.down j) (B.down j) (p j))

/-- Codes, nibble storage, cached high-plane reconstruction and row error. -/
def PlaneRow72 (w v : RVec d) (s : ℝ) (x : RVec d) : Prop :=
  |v ⬝ᵥ x - w ⬝ᵥ x| ≤ s / divisor72 * √d * ‖eu65 x‖ ∧
  ∃ q hi lo : Fin d → ℤ,
    (∀ r, |q r| ≤ (limit72 : ℤ) ∧ |w r - (q r : ℝ) * s| ≤ s / divisor72 ∧ v r = s * q r ∧
      0 ≤ hi r ∧ hi r ≤ (nib72 : ℤ) ∧ 0 ≤ lo r ∧ lo r ≤ (nib72 : ℤ) ∧ q r = ↑radix72 * (hi r - offset72) + lo r) ∧
    v ⬝ᵥ x = bitPlaneRowDot s radix72 (fun r => hi r - offset72) lo x ∧
    v ⬝ᵥ x = ↑radix72 * (∑ r, (s * ((hi r - offset72 : ℤ) : ℝ)) * x r) + ∑ r, (s * lo r) * x r

private theorem row72 {w v : RVec d} {s : ℝ} (h : QuantRow72 w v s) (x : RVec d) :
    PlaneRow72 w v s x := by
  unfold PlaneRow72
  norm_num only [radix72,limit72,nib72,divisor72,offset72,policyLedger72,Nat.cast_ofNat]
  obtain ⟨hs, hw, q, hq, hv⟩ := h
  obtain ⟨hi, lo, hstep, hsplit, heq, hdot, _, herr⟩ :=
    bitPlaneFullInt8RowBridge w x s hs hw q hq
  have e : v ⬝ᵥ x = bitPlaneRowDot s 16 (fun r => hi r - offset72) lo x := by
    simpa only [dotProduct, hv] using! heq
  refine ⟨?_, q, hi, lo, fun r => ⟨(hstep r).1, (hstep r).2, hv r, hsplit r⟩, e, e.trans hdot⟩
  rw [abs_sub_comm, e, mul_assoc]
  apply herr.trans
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  simpa [EuclideanSpace.norm_eq, eu65, Real.norm_eq_abs, sq_abs] using
    Real.sum_mul_le_sqrt_mul_sqrt univ (fun _ : Fin d => (1 : ℝ)) (fun r => |x r|)

private theorem dot72 (w x : RVec d) : |w ⬝ᵥ x| ≤ ‖eu65 w‖ * ‖eu65 x‖ := by
  simpa only [PiLp.inner_apply, Real.inner_apply, eu65, WithLp.ofLp_toLp, dotProduct, mul_comm]
    using abs_real_inner_le_norm (eu65 x) (eu65 w)

private theorem mono72 {x y : RVec d} (h : ∀ i, |x i| ≤ y i) : ‖eu65 x‖ ≤ ‖eu65 y‖ := by
  rw [EuclideanSpace.norm_eq, EuclideanSpace.norm_eq]
  exact Real.sqrt_le_sqrt (sum_le_sum fun i _ =>
    pow_le_pow_left₀ (abs_nonneg (x i)) ((h i).trans (le_abs_self _)) 2)

/-- Signed features before the output projection, including every neuron. -/
def act72 (A : Feature d m) (x : RVec d) : RVec m :=
  fun i => swigluScalar (A.gate i ⬝ᵥ x) (A.up i ⬝ᵥ x)

/-- Signed feature error envelope at input radius R. -/
def drift72 (A : Feature d m) (g u : RVec m) (R : ℝ) : RVec m := fun i =>
  let ε := g i / divisor72 * √d * R
  let η := u i / divisor72 * √d * R
  (lip72 * ε) * (‖eu65 (A.up i)‖ * R + η) + ‖eu65 (A.gate i)‖ * R * η

/-- Quantized feature magnitude envelope at input radius R. -/
def cap72 (A : Feature d m) (g u : RVec m) (R : ℝ) : RVec m := fun i =>
  ‖eu65 (A.gate i)‖ * R * (‖eu65 (A.up i)‖ * R) + drift72 A g u R i

/-- Euclidean output envelope including quantization of the down matrix. -/
def planeBound72 (A : Feature d m) (g u : RVec m) (p : RVec d) (R : ℝ) : ℝ :=
  ‖eu65 fun j => ‖eu65 (A.down j)‖ * ‖eu65 (drift72 A g u R)‖ +
    p j / divisor72 * √m * ‖eu65 (cap72 A g u R)‖‖

variable {A B : Feature d m} {g u : RVec m} {p : RVec d}

/-- Coordinate `L1` norm `∑ r, |x r|` of a real vector. -/
def l1Norm72 (x : RVec d) := ∑ r, |x r|

/-- Exact grid rows incur no rounding error, even with positive scales. -/
def rowStep72 (w : RVec d) (s : ℝ) : ℝ := by
  classical
  exact if ∀ i, ∃ z : ℤ, w i = z * s then 0 else s / divisor72

private theorem stepBounds72 (w : RVec d) {s : ℝ} (h : 0 < s) :
    0 ≤ rowStep72 w s ∧ rowStep72 w s ≤ s / divisor72 := by
  unfold rowStep72
  split <;> constructor <;> first | exact le_rfl | positivity

theorem rowL172 {w v : RVec d} {s : ℝ} (h : QuantRow72 w v s) (x : RVec d) :
    |v ⬝ᵥ x - w ⬝ᵥ x| ≤ rowStep72 w s * l1Norm72 x := by
  obtain ⟨hs, hw, q, hq, hv⟩ := h
  unfold rowStep72
  split
  · rename_i hex
    have eq : w = v := by
      funext i
      obtain ⟨k,hk⟩ := hex i
      have he := hq i k
      rw [← hk, sub_self, abs_zero, abs_nonpos_iff, sub_eq_zero] at he
      rw [he,hv,mul_comm]
    simp [eq]
  obtain ⟨_,_,_,_,heq,_,_,herr⟩ := bitPlaneFullInt8RowBridge w x s hs hw q hq
  rw [abs_sub_comm, show divisor72 = 2 from rfl]
  simpa only [l1Norm72,dotProduct,hv,← heq,Nat.cast_ofNat] using herr

/-- `L1`-sharp SwiGLU per-neuron quantization drift envelope at input `x`. -/
def driftL172 (A : Feature d m) (g u : RVec m) (x : RVec d) : RVec m := fun i =>
  let ε := rowStep72 (A.gate i) (g i) * l1Norm72 x
  let η := rowStep72 (A.up i) (u i) * l1Norm72 x
  lip72 * ε * (|A.up i ⬝ᵥ x| + η) + |siluAct (A.gate i ⬝ᵥ x)| * η

/-- `L1`-sharp quantized SwiGLU activation magnitude envelope at input `x`. -/
def capL172 (A : Feature d m) (g u : RVec m) (x : RVec d) : RVec m :=
  fun i => |act72 A x i| + driftL172 A g u x i

/-- Euclidean output error envelope through a quantized down-projection `D`. -/
def downBound72 (D : Rect d m) (p : RVec d) (e y : RVec m) :=
  ‖eu65 fun j => ‖eu65 (D j)‖ * ‖eu65 e‖ + rowStep72 (D j) (p j) * l1Norm72 y‖

/-- `L1`-sharp Euclidean output error envelope for a quantized SwiGLU `Feature`. -/
def planeBoundL172 (A : Feature d m) (g u : RVec m) (p x : RVec d) :=
  downBound72 A.down p (driftL172 A g u x) (capL172 A g u x)

private theorem down72 {D D' : Rect d m} {a b e : RVec m} (hq : ∀ j, QuantRow72 (D j) (D' j) (p j))
    (he : ∀ i, |b i - a i| ≤ e i) :
    ‖eu65 (lin D' b) - eu65 (lin D a)‖ ≤ downBound72 D p e (fun i => |a i| + e i) := by
  have hs := mono72 (x := b-a) he
  apply mono72 (x := lin D' b - lin D a)
  intro j
  change |D' j ⬝ᵥ b - D j ⬝ᵥ a| ≤ _
  rw [show D' j ⬝ᵥ b - D j ⬝ᵥ a = D j ⬝ᵥ (b-a) + (D' j ⬝ᵥ b - D j ⬝ᵥ b) by rw [dotProduct_sub]; ring]
  apply (abs_add_le _ _).trans
  refine add_le_add ((dot72 _ _).trans (mul_le_mul_of_nonneg_left hs (norm_nonneg _)))
    ((rowL172 (hq j) b).trans (mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => ?_)
      (stepBounds72 _ (hq j).1).1))
  exact le_trans (by linarith [abs_sub_abs_le_abs_sub (b i) (a i), he i] : |b i| ≤ |a i| + e i) (le_abs_self _)

theorem planeErrorL1_72 (h : Quantized72 A B g u p) (x : RVec d) :
    ‖eu65 (ExecutableHub.swigluOut B x) - eu65 (ExecutableHub.swigluOut A x)‖ ≤
      planeBoundL172 A g u p x := by
  apply down72 (a := act72 A x) (b := act72 B x) (e := driftL172 A g u x) h.2.2
  intro i
  let G := A.gate i ⬝ᵥ x
  let U := A.up i ⬝ᵥ x
  let b := B.gate i ⬝ᵥ x
  let v := B.up i ⬝ᵥ x
  have hg := rowL172 (h.1 i) x
  have hu := rowL172 (h.2.1 i) x
  have hs := (Chord.V70.siluAct_lipschitz_eleven_tenths b G).trans
    (mul_le_mul_of_nonneg_left hg (by norm_num))
  have hv := add_le_add (le_refl |U|) hu
  have hv' := (show |v| ≤ |U| + |v-U| by linarith [abs_sub_abs_le_abs_sub v U]).trans hv
  change |siluAct b * v - siluAct G * U| ≤ _
  rw [show siluAct b * v - siluAct G * U =
    (siluAct b - siluAct G) * v + siluAct G * (v-U) by ring]
  apply (abs_add_le _ _).trans
  rw [abs_mul, abs_mul]
  unfold driftL172 lip72
  norm_num only [policyLedger72,Nat.cast_ofNat]
  exact add_le_add (mul_le_mul hs hv' (abs_nonneg _) ((abs_nonneg _).trans hs))
    (mul_le_mul_of_nonneg_left hu (abs_nonneg _))

private theorem l1le72 (x : RVec d) : l1Norm72 x ≤ √d * ‖eu65 x‖ := by
  simpa [l1Norm72,EuclideanSpace.norm_eq,eu65,Real.norm_eq_abs,sq_abs] using
    Real.sum_mul_le_sqrt_mul_sqrt univ (fun _ : Fin d => (1 : ℝ)) (fun i => |x i|)

private theorem rowLe72 (w x : RVec d) {s : ℝ} (hs : 0 < s) :
    rowStep72 w s * l1Norm72 x ≤ s / divisor72 * √d * ‖eu65 x‖ := by
  rw [mul_assoc]
  exact mul_le_mul (stepBounds72 w hs).2 (l1le72 x) (sum_nonneg fun _ _ => abs_nonneg _) (by positivity)

theorem planeBoundL1_le_L2_72 (h : Quantized72 A B g u p) (x : RVec d) :
    planeBoundL172 A g u p x ≤ planeBound72 A g u p ‖eu65 x‖ := by
  have nn (v : RVec d) {s : ℝ} (hs : 0 < s) : 0 ≤ rowStep72 v s * l1Norm72 x :=
    mul_nonneg (stepBounds72 v hs).1 (sum_nonneg fun _ _ => abs_nonneg _)
  have hl : 0 ≤ lip72 := by unfold lip72; positivity
  have hd (i) : |driftL172 A g u x i| ≤ drift72 A g u ‖eu65 x‖ i := by
    have pg := nn (A.gate i) (h.1 i).1
    have pu := nn (A.up i) (h.2.1 i).1
    have gu := rowLe72 (A.up i) x (h.2.1 i).1
    unfold driftL172 drift72
    rw [abs_of_nonneg (by dsimp; positivity)]
    exact add_le_add (mul_le_mul (mul_le_mul_of_nonneg_left (rowLe72 _ x (h.1 i).1) hl)
      (add_le_add (dot72 _ _) gu) (add_nonneg (abs_nonneg _) pu)
        (mul_nonneg hl (pg.trans (rowLe72 _ x (h.1 i).1))))
      (mul_le_mul ((abs_siluAct_le _).trans (dot72 _ _)) gu pu (by positivity))
  have hc (i) : |capL172 A g u x i| ≤ cap72 A g u ‖eu65 x‖ i := by
    refine (abs_add_le _ _).trans (add_le_add ?_ (hd i))
    rw [abs_abs,act72,swigluScalar,abs_mul]
    exact mul_le_mul ((abs_siluAct_le _).trans (dot72 _ _)) (dot72 _ _) (abs_nonneg _) (by positivity)
  unfold planeBoundL172 downBound72
  apply mono72
  intro j
  have ns := (stepBounds72 (A.down j) (h.2.2 j).1).1
  have nc : 0 ≤ l1Norm72 (capL172 A g u x) := sum_nonneg fun _ _ => abs_nonneg _
  rw [abs_of_nonneg (by positivity)]
  exact add_le_add (mul_le_mul_of_nonneg_left (mono72 hd) (norm_nonneg _))
    ((rowLe72 _ _ (h.2.2 j).1).trans (mul_le_mul_of_nonneg_left (mono72 hc)
      (by have := (h.2.2 j).1; positivity)))

theorem planeError72 (h : Quantized72 A B g u p) (x : RVec d) :
    ‖eu65 (ExecutableHub.swigluOut B x) - eu65 (ExecutableHub.swigluOut A x)‖ ≤
      planeBound72 A g u p ‖eu65 x‖ :=
  (planeErrorL1_72 h x).trans (planeBoundL1_le_L2_72 h x)

/-- Ideal weight payload excludes metadata. The bound is invariant under input isometries. -/
def PlaneLaw72 (d m : ℕ) : Prop :=
  ∀ (A B : Feature d m) (g u : RVec m) (p : RVec d), Quantized72 A B g u p →
  ∀ (x : RVec d) (Q : RVec d → RVec d), ‖eu65 (Q x)‖ = ‖eu65 x‖ →
    PayloadLaw72 (featureWeightCount72 d m) ∧
    (∀ i, PlaneRow72 (A.gate i) (B.gate i) (g i) (Q x) ∧
      PlaneRow72 (A.up i) (B.up i) (u i) (Q x)) ∧
    (∀ j, PlaneRow72 (A.down j) (B.down j) (p j) (act72 B (Q x))) ∧
    planeBound72 A g u p ‖eu65 (Q x)‖ = planeBound72 A g u p ‖eu65 x‖ ∧
    ‖eu65 (ExecutableHub.swigluOut B (Q x)) - eu65 (ExecutableHub.swigluOut A (Q x))‖ ≤
      planeBound72 A g u p ‖eu65 x‖

theorem bitPlaneOrthogonalInvariance72 (d m : ℕ) : PlaneLaw72 d m := by
  intro A B g u p h x Q hQ
  refine ⟨payloadLaw72 _,
    fun i => ⟨row72 (h.1 i) _, row72 (h.2.1 i) _⟩, fun j => row72 (h.2.2 j) _,
    congrArg _ hQ, ?_⟩
  exact (planeError72 h (Q x)).trans_eq (congrArg _ hQ)

end Planes

/-- Full-prefix consequences of a uniform read budget. Greedy guarantees require margins. -/
def Protected72 (P : AttentionHubProfile H) (T S : HubModel H) (R κ : ℝ) : Prop :=
  (∀ c t, Path70 P T S c t R ∧ klSum (semantics T.net c t) (semantics S.net c t) ≤ κ ∧
    ∀ d γ, margin70 (evalLogits T.net c t) d γ → R < γ →
      pick70 S P.vocab_pos c t = d ∧ margin70 (evalLogits S.net c t) d (γ-R)) ∧
  (∀ c t K γ, R < γ → 0 < γ →
    (∀ k ≤ K, margin70 (evalLogits T.net (rolloutCtx70 T P.vocab_pos c t k) (t+k))
      (tok70 T P.vocab_pos c t k) γ) →
    ∀ k ≤ K, tok70 S P.vocab_pos c t k = tok70 T P.vocab_pos c t k) ∧
  ∀ pad L k a, let A := hubPrefixKernel70 T pad
               let B := hubPrefixKernel70 S pad
               Trajectory70 A B L k a κ ∧
                 ∀ ε : ℝ, 0 ≤ ε → 0 < L → κ ≤ 2 * ε^2 / L → trajTV A B L k a ≤ ε

private theorem protect72 {T S : HubModel H} {R κ : ℝ}
    (path : ∀ c t, Path70 P T S c t R) (le : R^2/8 ≤ κ) : Protected72 P T S R κ := by
  refine ⟨fun c t => ⟨path c t,(pathKL70 (path c t)).trans le,fun d γ h lt =>
    delimiter70 P T S c t d γ R (.inl ⟨h,lt⟩) (.inl (.inl (path c t)))⟩,?_,?_⟩
  · intro c t K γ lt hg m
    exact (uniformStop70 P T S c t K _ γ (fun _ => R) hg rfl
      fun k hk => ⟨.inl (path _ _),lt,m k hk⟩).1
  intro pad L k a A B
  have cert := (horizon70 P T S pad L k a κ (le_trans (by positivity) le)
    fun _ _ _ => ⟨R,path _ _,le⟩).1 L le_rfl
  exact ⟨cert,fun _ he hl b => cert.2.2.2.1.trans ((safeIff70 he hl).2 b)⟩

/-- The optimized proxy pays for squared EX06 path radii on the whole prefix tree. -/
def LayerKKTLaw72 (P : AttentionHubProfile H) : Prop :=
  ∀ (s c : Fin (nt H) → ℝ) (B : ℝ), (∀ i, 0 < s i) → (∀ i, 0 < c i) → 0 < B →
    let κ := layerRisk72 s (kktAlloc72 s c B)
    Optimal72 s c B ∧
    (∀ σ : Equiv.Perm (Fin (nt H)),
      (∀ i, kktAlloc72 (s ∘ σ) (c ∘ σ) B i = kktAlloc72 s c B (σ i)) ∧
      layerRisk72 (s ∘ σ) (kktAlloc72 (s ∘ σ) (c ∘ σ) B) = κ) ∧
    ∀ (T S : HubModel H) (R : ℝ), R^2/8 ≤ κ →
      (∀ x t, ∃ (f : HeadIdx H P → ℝ) (r : Fin (nt H) → ℝ),
        ReadBound69 P T S x t f r ∧ (∑ h, f h) + ∑ i, r i ≤ R) → Protected72 P T S R κ

private theorem layers72 (P : AttentionHubProfile H) : LayerKKTLaw72 P := by
  let : Nonempty (Fin (nt H)) := ⟨⟨0,P.nt_pos⟩⟩
  intro s c B hs hc hB κ
  exact ⟨kktLayerAllocation72 s c hs hc hB,permEquivariant72 s c B,
    fun _ _ _ le path => protect72 path le⟩

/-- Bias readouts realizing the two error radii with one teacher at every prefix. -/
def Crossing72 (P : AttentionHubProfile H) (γ r R κ : ℝ) : Prop :=
  ∃ (T F : HubModel H) (d : Fin H.vocab),
    let S := spike69 T r
    Protected72 P T S r κ ∧ (0 < r → Distinct69 T S) ∧
    ∀ c t, margin70 (evalLogits T.net c t) d γ ∧ pick70 T P.vocab_pos c t = d ∧
      pick70 S P.vocab_pos c t = d ∧ Path70 P T F c t R ∧
      pick70 F P.vocab_pos c t ≠ pick70 T P.vocab_pos c t ∧
      ∃ u, let z := evalLogits T.net c t
           let y := evalLogits F.net c t
           z d - z u = γ ∧ (y u - z u) - (y d - z d) = R

private theorem cross72 (P : AttentionHubProfile H) (M : HubModel H) {γ r R κ : ℝ}
    (hr : 0 ≤ r) (lt : r < γ) (gt : γ < R) (le : r^2/8 ≤ κ) :
    Crossing72 P γ r R κ := by
  have big := readyChunkBounds M.ok
  let u : Fin H.vocab := ⟨0,P.vocab_pos⟩
  let d : Fin H.vocab := ⟨1,by omega⟩
  have ne : u ≠ d := fun e => Nat.zero_ne_one (congrArg Fin.val e)
  obtain ⟨T,F,_,flip⟩ := sharpFlip70 P M d u ne γ R (hr.trans_lt lt) (.inl gt)
  have path (c t) : Path70 P T (spike69 T r) c t r := by
    apply biasPath70
    intro i j
    split_ifs <;> linarith only [hr]
  have safe := protect72 path le
  refine ⟨T,F,d,safe,biasWitness69 T,?_⟩
  intro c t
  obtain ⟨m,gap,p,_,eq,win,lose⟩ := flip c t
  exact ⟨m,win,((safe.1 c t).2.2 d γ m lt).1,p,by rw [win,lose]; exact ne,u,gap,eq⟩

/-- Local error versus the irreducible floor, with executable margin witnesses. -/
def Dominance72 (P : AttentionHubProfile H) (m : ℕ) : Prop :=
  ∀ (A B : Feature H.d m) (g u : RVec m) (p : RVec H.d), Quantized72 A B g u p →
    ∀ (x : RVec H.d) (a q v : EuclideanSpace ℝ (Fin H.d)) (θ : ℝ),
    let h := eu65 (ExecutableHub.swigluOut A x)
    let e := ‖eu65 (ExecutableHub.swigluOut B x) - h‖
    let D := |sin θ| * ‖h‖
    h = a + q → ⟪a,q⟫ = 0 → ‖q‖ = D → ⟪v,q⟫ = 0 →
    ‖h-a‖^2 = sin θ ^ 2 * ‖h‖^2 ∧ D ≤ ‖h-v‖ ∧
    (planeBound72 A g u p ‖eu65 x‖ < D → e < D) ∧
    (e < D → e < ‖h-v‖ ∧ Crossing72 P ((e+D)/2) e ‖h-v‖ (e^2/8) ∧
      ∀ γ κ : ℝ, e < γ → γ < ‖h-v‖ → e^2/8 ≤ κ → Crossing72 P γ e ‖h-v‖ κ)

theorem bitPlaneDominatesPruning72 (P : AttentionHubProfile H) (M : HubModel H) (m : ℕ) :
    Dominance72 P m := by
  intro A B g u p quant x a q v θ h e D dec orth angle perp
  obtain ⟨eq,lb⟩ := orthogonalPruningLowerBound72 h a q θ dec orth angle
  have le : D ≤ ‖h-v‖ := by
    have sq : D^2 = sin θ ^ 2 * ‖h‖^2 := by unfold D; rw [mul_pow,sq_abs]
    exact le_of_sq_le_sq (sq.trans_le (lb v perp)) (norm_nonneg _)
  exact ⟨eq,le,fun b => (planeError72 quant x).trans_lt b,fun lt =>
    ⟨lt.trans_le le,cross72 P M (norm_nonneg _) (by linarith only [lt])
      (by linarith only [lt,le]) le_rfl,fun _ _ => cross72 P M (norm_nonneg _)⟩⟩

section Witness
variable {d : ℕ}

private theorem code72 {w v : RVec d} {s r : ℝ} (hs : 0 < s) (hr : 0 ≤ r) (le : 2*r ≤ s)
    (h : ∀ i, w i = 0 ∧ v i = 0 ∨ w i = s+r ∧ v i = s) : QuantRow72 w v s := by
  let q : Fin d → ℤ := fun i => if v i = 0 then 0 else 1
  refine ⟨hs,?_,q,?_,?_⟩
  · intro i
    rcases h i with ⟨a,_⟩ | ⟨a,_⟩ <;> rw [a,abs_le,show limit72 = 127 from rfl] <;>
      push_cast <;> constructor <;> linarith
  · intro i z
    rcases h i with ⟨a,b⟩ | ⟨a,b⟩
    · simp [a,q,b]; positivity
    simp only [a,q,b,ite_eq_right hs.ne',Int.cast_one,one_mul,add_sub_cancel_left,abs_of_nonneg hr]
    by_cases hz : z ≤ 0
    · have hz' : (z : ℝ) ≤ 0 := by exact_mod_cast hz
      exact le_trans (by linarith [mul_nonpos_of_nonpos_of_nonneg hz' hs.le]) (le_abs_self _)
    by_cases eq : z = 1
    · simp [eq,abs_of_nonneg hr]
    have hz' : (2 : ℝ) ≤ z := by exact_mod_cast (show (2 : ℤ) ≤ z by omega)
    exact le_trans (by linarith [mul_le_mul_of_nonneg_right hz' hs.le]) (neg_le_abs _)
  · intro i
    rcases h i with ⟨_,b⟩ | ⟨_,b⟩ <;> simp [q,b,hs.ne']

/-- A single active SwiGLU coordinate with output amplitude R. -/
def axis72 (j : Fin d) (R : ℝ) : Feature d 1 :=
  ⟨fun _ => Pi.single j (siluAct 1)⁻¹, fun _ => Pi.single j 1,
    fun i _ => (Pi.single j R : RVec d) i⟩

private theorem axisOut72 (j : Fin d) (R : ℝ) :
    eu65 (ExecutableHub.swigluOut (axis72 j R) (Pi.single j 1)) =
      EuclideanSpace.single j R := by
  have h : siluAct 1 ≠ 0 := by unfold siluAct; positivity
  ext k
  change (∑ _ : Fin 1, (Pi.single j R : RVec d) k *
    swigluScalar ((Pi.single j 1 : RVec d) ⬝ᵥ Pi.single j 1)
      ((Pi.single j (siluAct 1)⁻¹ : RVec d) ⬝ᵥ Pi.single j 1)) = _
  simp [swigluScalar,h,PiLp.single_apply,Pi.single_apply]

/-- Empty support loses R. The quantized neuron loses exactly r on the same input. -/
def AxisLaw72 (d : ℕ) (r R : ℝ) : Prop :=
  ∃ j : Fin d, let A := axis72 j R
               let B := axis72 j (R-r)
               let x := Pi.single j 1
               let y := eu65 (ExecutableHub.swigluOut A x)
               Quantized72 A B (fun _ => 1) (fun _ => (siluAct 1)⁻¹) (fun _ => R-r) ∧
                 ‖y - 0‖ = R ∧ ‖eu65 (ExecutableHub.swigluOut B x) - y‖ = r

private theorem axisLaw72 (hd : 0 < d) {r R : ℝ} (hr : 0 < r) (lt : 3*r < R) :
    AxisLaw72 d r R := by
  let j : Fin d := ⟨0,hd⟩
  have h : 0 < (siluAct 1)⁻¹ := by unfold siluAct; positivity
  refine ⟨j,⟨fun _ => code72 one_pos le_rfl (by norm_num) ?_,
    fun _ => code72 h le_rfl (by linarith) ?_,
    fun i => code72 (by linarith) hr.le (by linarith) ?_⟩,?_,?_⟩
  · intro k
    by_cases e : k = j <;> simp [axis72,Pi.single_apply,e]
  · intro k
    by_cases e : k = j <;> simp [axis72,Pi.single_apply,e]
  · intro k
    by_cases e : i = j <;> simp [axis72,Pi.single_apply,e]
  · simp [axisOut72,abs_of_pos (show 0 < R by linarith)]
  · rw [axisOut72,axisOut72,← PiLp.single_sub]
    simp [abs_of_pos hr]

end Witness

/-- A missed peak receives more effort. The two FFN errors drive explicit bias readouts. -/
def Shift72 (P : AttentionHubProfile H) (l : Fin (nt H)) (b c : Fin (nt H) → ℝ)
    (B γ ε : ℝ) (L : ℕ) : Prop :=
  ∃ s, let a := kktAlloc72 s c B
       let κ := layerRisk72 s a
       let J := layerRisk72 s b
       let r := √(8*κ)/4
       let R := √(8*J)
       Peak72 s l ∧ Optimal72 s c B ∧ b l < a l ∧
         κ < 2*ε^2/L ∧ 2*ε^2/L < J ∧ √(L*κ/2) ≤ ε ∧ ε < √(L*J/2) ∧
         0 < r ∧ r < γ ∧ γ < R ∧ r^2/8 ≤ κ ∧ R^2/8 = J ∧
         AxisLaw72 H.d r R ∧ Crossing72 P γ r R κ

private theorem shift72 (P : AttentionHubProfile H) (M : HubModel H) (l : Fin (nt H))
    (b c : Fin (nt H) → ℝ) (hb : ∀ i, 0 < b i) (hc : ∀ i, 0 < c i)
    {B γ ε : ℝ} {L : ℕ} (hg : 0 < γ) (he : 0 < ε) (hl : 0 < L)
    (gap : c l * (max (2*ε^2/L) (γ^2/8) * b l / min (2*ε^2/L) (γ^2/8)) < B) :
    Shift72 P l b c B γ ε L := by
  let : Nonempty (Fin (nt H)) := ⟨l⟩
  let t := 2*ε^2/L
  let K := min t (γ^2/8)
  let J := max t (γ^2/8)
  have ht : 0 < t := by unfold t; positivity
  have hk : 0 < K := lt_min ht (by positivity)
  have hj : 0 < J := ht.trans_le (le_max_left _ _)
  have low : K ≤ t := min_le_left _ _
  have high : t ≤ J := le_max_left _ _
  have hp := mul_pos hj (hb l)
  have hu := div_pos hp hk
  have hB := (mul_pos (hc l) hu).trans gap
  obtain ⟨a,ha,cost,gt⟩ := fund72 l c hc hu gap
  have room : J*b l < K*a l := by rw [mul_comm K]; exact (div_lt_iff₀ hk).1 gt
  obtain ⟨s,pk,safe,peak⟩ := separate72 l a c ha hc hB cost.le hp room
  have opt := kktLayerAllocation72 s c pk.1 hc hB
  let w := kktAlloc72 s c B
  let κ := layerRisk72 s w
  let F := layerRisk72 s b
  have kp : 0 < κ := sum_pos (fun i _ => div_pos (pk.1 i) (opt.1 i)) univ_nonempty
  have fail : J < F := breach72 pk.1 hb l peak
  have gain : b l < w l := by
    by_contra! le
    have bad := breach72 pk.1 opt.1 l ((mul_le_mul_of_nonneg_left le hj.le).trans_lt peak)
    exact bad.not_ge (safe.le.trans (low.trans high))
  have small : κ < γ^2/8 := safe.trans_le (min_le_right _ _)
  have big : γ^2/8 < F := (le_max_right _ _).trans_lt fail
  have fp := hj.trans fail
  have p : 0 < √(8*κ) := by positivity
  have sq : √(8*κ)^2 = 8*κ := Real.sq_sqrt (by positivity)
  have sq' : √(8*F)^2 = 8*F := Real.sq_sqrt (by positivity)
  have less : √(8*κ) < γ := by nlinarith only [sq,small,hg]
  have more : γ < √(8*F) := by nlinarith only [sq',big,Real.sqrt_nonneg (8*F),hg]
  have rp := div_pos p (by norm_num : (0:ℝ) < 4)
  have cap : (√(8*κ)/4)^2/8 ≤ κ := by nlinarith only [sq,kp]
  have lt := safe.trans_le low
  have br := high.trans_lt fail
  refine ⟨s,pk,opt,gain,lt,br,(safeIff70 he.le hl).2 lt.le,
    lt_of_not_ge fun e => br.not_ge ((safeIff70 he.le hl).1 e),
    rp,by linarith only [less,hg],more,cap,by linarith only [sq'],?_,?_⟩
  · exact axisLaw72 (dimensions M.ok).2.1 rp (by linarith only [less,more,hg])
  · exact cross72 P M rp.le (by linarith only [less,hg]) more cap

/-- Exact spend with an explicit share test for prescribed gaps. -/
def FixedBandBlindnessLaw72 (P : AttentionHubProfile H) : Prop :=
  ∀ S : Finset (Fin (nt H)), S ≠ univ →
    ∀ (b c : Fin (nt H) → ℝ), (∀ i, 0 < b i) → (∀ i, 0 < c i) →
    ∀ (ε : ℝ) (L : ℕ), 0 < ε → 0 < L →
      ∃ l ∉ S,
        (1 < nt H → Shift72 P l b c (∑ i, c i * b i) (√(8 * (2 * ε^2 / L))) ε L) ∧
        (∀ γ : ℝ, 0 < γ →
          c l * (max (2 * ε^2 / L) (γ^2 / 8) * b l / min (2 * ε^2 / L) (γ^2 / 8)) <
            ∑ i, c i * b i → Shift72 P l b c (∑ i, c i * b i) γ ε L)

private theorem blind72 (P : AttentionHubProfile H) (M : HubModel H) : FixedBandBlindnessLaw72 P := by
  intro S h b c hb hc ε L he hl
  obtain ⟨l,ho⟩ := missed72 S h
  refine ⟨l,ho,?_,fun _ hg => shift72 P M l b c hb hc hg he hl⟩
  intro hn
  obtain ⟨j,ne⟩ := Fintype.exists_ne_of_one_lt_card (by simpa using hn) l
  let t := 2*ε^2/L
  have ht : 0 < t := by unfold t; positivity
  apply shift72 P M l b c hb hc (by positivity) he hl
  have eq : √(8*t)^2/8 = t := by rw [Real.sq_sqrt (by positivity),mul_div_cancel_left₀ _ (by norm_num)]
  rw [eq,max_self,min_self,mul_div_cancel_left₀ _ ht.ne']
  have hp (i) := mul_pos (hc i) (hb i)
  exact single_lt_sum ne (mem_univ l) (mem_univ j) (hp j) fun i _ _ => (hp i).le

open Chord.V73.NemoChonkNano

private theorem tanhBound72 {x : ℝ} (hx : 0 ≤ x) : 0 ≤ tanh x ∧ tanh x ≤ x := by
  rcases hx.eq_or_lt with rfl | lt
  · simp
  obtain ⟨z,_,e⟩ := exists_hasDerivAt_eq_slope tanh (fun u => 1 - tanh u ^ 2) lt
    (continuous_iff_continuousAt.mpr fun u => (tanh_hasDerivAt u).continuousAt).continuousOn
    (fun u _ => tanh_hasDerivAt u)
  rw [tanh_zero,sub_zero,sub_zero,eq_div_iff lt.ne'] at e
  rw [← e]
  have b : tanh z ^ 2 ≤ 1 := by simpa using (sq_le_sq.mpr
    ((Real.abs_tanh_lt_one z).le.trans (le_abs_self 1)))
  exact ⟨mul_nonneg (sub_nonneg.mpr b) hx,mul_le_of_le_one_left hx (by simp; positivity)⟩

theorem clampedReLUSq16_le_sq72 (v : ℝ) : |clampedReLUSq 16 v| ≤ v^2 := by
  obtain ⟨h,k⟩ := tanhBound72 (x := max v 0 / 16) (by positivity)
  rw [abs_of_nonneg (clampedReLUSq_range_bound _ _ (by norm_num)).1,clampedReLUSq,sq_le_sq,
    abs_of_nonneg (by positivity)]
  linarith only [k,max_le (le_abs_self v) (abs_nonneg v)]

private theorem lipPos72 {a b : ℝ} (ha : 0 ≤ a) (h : a ≤ b) :
    |clampedReLUSq 16 b - clampedReLUSq 16 a| ≤ 13 * |b-a| := by
  rcases h.eq_or_lt with rfl | lt
  · simp
  have ct : Continuous tanh := continuous_iff_continuousAt.mpr fun u => (tanh_hasDerivAt u).continuousAt
  obtain ⟨z,hz,e⟩ := exists_hasDerivAt_eq_slope (clampedReLUSq 16)
    (fun u => 2*16*tanh (u/16)*(1-tanh (u/16)^2)) lt
    (by unfold clampedReLUSq; fun_prop)
    (fun u hu => clampedReLUSq_hasDerivAt_pos _ _ (by norm_num) (ha.trans_lt hu.1))
  rw [eq_div_iff (sub_pos.mpr lt).ne'] at e
  rw [← e,abs_mul]
  apply mul_le_mul_of_nonneg_right _ (abs_nonneg _)
  have ht := (tanhBound72 (div_nonneg (ha.trans hz.1.le) (by norm_num : (0:ℝ) ≤ 16))).1
  have hs : tanh (z/16) ^ 2 ≤ 1 := by
    simpa using (sq_le_sq.mpr ((Real.abs_tanh_lt_one (z/16)).le.trans (le_abs_self 1)))
  rw [abs_of_nonneg (mul_nonneg (by positivity) (sub_nonneg.mpr hs))]
  apply (clampedReLUSq_slope_le _ (√(1/3)) _ ht (by positivity)
    (by rw [Real.sq_sqrt (by norm_num)]; norm_num) (by norm_num)).trans
  linarith only [(Real.sqrt_le_iff.mpr (by norm_num) : √(1/3) ≤ 39/64)]

theorem clampedReLUSq16_lipschitz72 (a b : ℝ) :
    |clampedReLUSq 16 b - clampedReLUSq 16 a| ≤ 13 * |b-a| := by
  have e (v : ℝ) : clampedReLUSq 16 v = clampedReLUSq 16 (max v 0) := by simp [clampedReLUSq]
  rw [e b,e a]
  apply le_trans _ (mul_le_mul_of_nonneg_left (abs_max_sub_max_le_abs b a 0) (by norm_num))
  rcases le_total (max a 0) (max b 0) with h | h
  · exact lipPos72 (le_max_right _ _) h
  rw [abs_sub_comm,abs_sub_comm (max b 0)]
  exact lipPos72 (le_max_right _ _) h

section ExpertBounds
variable {d w : ℕ} {sq : Bool}

/-- Symmetric W8 row quantization for an executable `Expert d w sq` (SwiGLU or clamped-ReLU²). -/
def ExpertQuant72 (A B : Expert d w sq) (g u : RVec w) (p : RVec d) : Prop :=
  (∀ h : sq = false, ∀ i, QuantRow72 (A.gate h i) (B.gate h i) (g i)) ∧
  (∀ i, QuantRow72 (A.up i) (B.up i) (u i)) ∧ ∀ j, QuantRow72 (A.down j) (B.down j) (p j)

/-- `L1`-sharp Euclidean output error envelope for a quantized `Expert d w sq`. -/
def expertBoundL172 (A : Expert d w sq) (g u : RVec w) (p x : RVec d) :=
  if h : sq = false then planeBoundL172 ⟨A.up,A.gate h,A.down⟩ g u p x
  else
    let e := fun i => 13 * (rowStep72 (A.up i) (u i) * l1Norm72 x)
    downBound72 A.down p e (fun i => |clampedReLUSq 16 (A.up i ⬝ᵥ x)| + e i)

theorem expertErrorL1_72 {A B : Expert d w sq} {g u : RVec w} {p : RVec d}
    (hq : ExpertQuant72 A B g u p) (x : RVec d) :
    ‖eu65 (B.run x) - eu65 (A.run x)‖ ≤ expertBoundL172 A g u p x := by
  unfold Expert.run expertBoundL172
  split
  · rename_i h
    exact planeErrorL1_72 (A := ⟨A.up,A.gate h,A.down⟩) (B := ⟨B.up,B.gate h,B.down⟩)
      (g := g) (u := u) (p := p) ⟨hq.1 h,hq.2⟩ x
  exact down72 (a := fun i => clampedReLUSq 16 (A.up i ⬝ᵥ x))
    (b := fun i => clampedReLUSq 16 (B.up i ⬝ᵥ x)) hq.2.2 fun i =>
    (clampedReLUSq16_lipschitz72 _ _).trans (mul_le_mul_of_nonneg_left (rowL172 (hq.2.1 i) x) (by norm_num))

/-- Matrix Frobenius norm `‖fun i => ‖D i‖₂‖₂`. -/
def frobNorm72 (D : Rect d w) := ‖eu65 fun i => ‖eu65 (D i)‖‖

private theorem linLe72 (D : Rect d w) (x : RVec w) :
    ‖eu65 (lin D x)‖ ≤ frobNorm72 D * ‖eu65 x‖ := by
  rw [mul_comm,← Real.norm_of_nonneg (norm_nonneg (eu65 x)),frobNorm72,← norm_smul]
  apply mono72 (x := lin D x) (y := ‖eu65 x‖ • (fun i => ‖eu65 (D i)‖ : RVec d))
  intro i
  exact (dot72 (D i) x).trans_eq (mul_comm _ _)

theorem routeGate72 (u : ℝ) : 0 < routeGate u ∧ routeGate u ≤ 1 :=
  ⟨by unfold routeGate; positivity,inv_le_one_of_one_le₀ (le_add_of_nonneg_right (Real.exp_pos _).le)⟩

variable {b : Bank}

theorem weight72 (A : Experts d b) (x : RVec d) (k : Fin b.live) :
    0 < A.weight x k ∧ A.weight x k ≤ 1 := by
  unfold Experts.weight
  split
  · exact ⟨one_pos,le_rfl⟩
  · exact routeGate72 _

/-- Active routed-plus-shared Euclidean error envelope for a quantized `Experts d b` bank. -/
def bankBound72 (A : Experts d b) (g u : Fin b.experts → RVec b.width)
    (p : Fin b.experts → RVec b.latent) (G U : Fin b.shared → RVec b.width)
    (q : Fin b.shared → RVec d) (x : RVec d) :=
  let routed := fun y => ∑ k, A.weight x k * expertBoundL172 (A.routed (A.route x k))
    (g (A.route x k)) (u (A.route x k)) (p (A.route x k)) y
  (if h : b.latent = d then routed (castVec h.symm x)
   else frobNorm72 (A.dec h) * routed (lin (A.enc h) x)) +
    ∑ s, expertBoundL172 (A.shared s) (G s) (U s) (q s) x

/-- Bit-plane quantization relation between two `Experts d b` banks sharing router and latent codecs. -/
def BankQuant72 (A B : Experts d b) (E : RVec d → ℝ) : Prop :=
  (∀ h, B.enc h = A.enc h ∧ B.dec h = A.dec h) ∧ (∀ h, B.router h = A.router h) ∧
  ∃ g u p G U q,
    (∀ e, ExpertQuant72 (A.routed e) (B.routed e) (g e) (u e) (p e)) ∧
    (∀ s, ExpertQuant72 (A.shared s) (B.shared s) (G s) (U s) (q s)) ∧
    ∀ x, bankBound72 A g u p G U q x ≤ E x

private theorem sumBound72 {n : ℕ} (f g : Fin n → RVec d) (e : Fin n → ℝ)
    (h : ∀ i, ‖eu65 (f i) - eu65 (g i)‖ ≤ e i) :
    ‖eu65 (∑ i, f i) - eu65 (∑ i, g i)‖ ≤ ∑ i, e i := by
  simp only [eu65,WithLp.toLp_sum,← sum_sub_distrib]
  exact (norm_sum_le _ _).trans (sum_le_sum fun i _ => h i)

private theorem castNorm72 {m n : ℕ} (h : m = n) (a b : RVec m) :
    ‖eu65 (castVec h a) - eu65 (castVec h b)‖ = ‖eu65 a - eu65 b‖ := by subst n; rfl

private theorem bankError72 {A B : Experts d b} {E : RVec d → ℝ}
    (h : BankQuant72 A B E) (x : RVec d) : ‖eu65 (B.run x) - eu65 (A.run x)‖ ≤ E x := by
  obtain ⟨he,hr,g,u,p,G,U,q,hq,hs,le⟩ := h
  have r : B.route x = A.route x := by simp only [Experts.route,hr]
  have wgt : B.weight x = A.weight x := by simp only [Experts.weight,r,hr]
  have routed (y : RVec b.latent) := sumBound72
    (fun k => A.weight x k • (B.routed (A.route x k)).run y)
    (fun k => A.weight x k • (A.routed (A.route x k)).run y)
    (fun k => A.weight x k * expertBoundL172 (A.routed (A.route x k))
      (g (A.route x k)) (u (A.route x k)) (p (A.route x k)) y) (fun k => by
        have hw := (weight72 A x k).1
        rw [eu65,eu65,WithLp.toLp_smul,WithLp.toLp_smul,← smul_sub,norm_smul,Real.norm_eq_abs,abs_of_pos hw]
        exact mul_le_mul_of_nonneg_left (expertErrorL1_72 (hq _) y) hw.le)
  apply le_trans _ (le x)
  simp only [Experts.run,wgt,r,bankBound72,eu65,WithLp.toLp_add,add_sub_add_comm]
  refine (norm_add_le _ _).trans (add_le_add ?_ (sumBound72 _ _ _ fun s => expertErrorL1_72 (hs s) x))
  split
  · rw [← eu65,← eu65,castNorm72]
    exact routed _
  · rename_i hn
    rw [(he hn).1,(he hn).2,← WithLp.toLp_sub,← map_sub]
    exact (linLe72 _ _).trans (mul_le_mul_of_nonneg_left (routed _) (norm_nonneg _))

end ExpertBounds

/-- Boolean indicator recognizing `Op.feature` stages in `HubSpec.ops`. -/
def isFeatureOp72 : Op → Bool
  | .feature _ => true
  | _ => false

/-- Physical bank counts can be propositionally equal without being definitionally equal. -/
def StageQuant72 {d n m : ℕ} : Stage d n → Stage d m → (RVec d → ℝ) → Prop
  | .feature w A, .feature w' B, E =>
    ∃ h : w = w', ∃ g u p, Quantized72 A (h.symm ▸ B) g u p ∧ ∀ x, planeBoundL172 A g u p x ≤ E x
  | .experts b A, .experts b' B, E => ∃ h : b = b', BankQuant72 A (h.symm ▸ B) E
  | _, _, _ => False

section Stages
variable {d n m : ℕ} {A : Stage d n} {B : Stage d m} {E : RVec d → ℝ}

theorem quantTag72 (h : StageQuant72 A B E) : isFeatureOp72 (tag A) = true := by
  cases A <;> cases B <;> first | rfl | contradiction

theorem stageError72 (h : StageQuant72 A B E) (K : Cache d n) (K' : Cache d m)
    (s : Stream d) (t : ℕ) (x : RVec d) :
    ‖eu65 (branch K' s t x B) - eu65 (branch K s t x A)‖ ≤ E x := by
  cases A <;> cases B <;> simp only [StageQuant72] at h
  · obtain ⟨rfl,g,u,p,hq,le⟩ := h
    exact (planeErrorL1_72 hq x).trans (le x)
  · obtain ⟨rfl,hq⟩ := h
    exact bankError72 hq x

end Stages

/-- Exact finset of `Op.feature` stage indices occurring in `H.ops`. -/
def featureStages72 (H : HubSpec) : Finset (Fin H.ops.length) :=
  univ.filter fun i => isFeatureOp72 (H.ops.get i) = true

theorem stageTag72 (M : HubModel H) (i : Fin H.ops.length) : tag (M.net.stages i) = H.ops.get i := by
  have e : List.ofFn (fun i => tag (M.net.stages i)) = H.ops := congrArg HubSpec.ops M.shape
  exact congrFun (List.ofFn_injective (e.trans (List.ofFn_get H.ops).symm)) i

theorem quantMem72 {T S : HubModel H} {i : Fin H.ops.length} {E : RVec H.d → ℝ}
    (h : StageQuant72 (T.net.stages i) (S.net.stages i) E) : i ∈ featureStages72 H :=
  mem_filter.mpr ⟨mem_univ _, by rw [← stageTag72 T i]; exact quantTag72 h⟩

/-- Initial sources join read zero. Subsequent sources join the last completed read. -/
def readSlot72 (P : AttentionHubProfile H) (j : Fin (H.ops.length + 1)) : Fin (nt H) :=
  ⟨if nt { H with ops := H.ops.take j.val } = 0 then 0 else nt { H with ops := H.ops.take j.val } - 1, by
    have aux (f : Op → ℕ) (xs : List Op) (n : ℕ) : tally f (xs.take n) ≤ tally f xs := by
      induction xs generalizing n with
      | nil => simp
      | cons x xs ih =>
        cases n with
        | zero => exact Nat.zero_le _
        | succ n => exact Nat.add_le_add_left (ih n) _
    have : nt { H with ops := H.ops.take j.val } ≤ nt H := aux _ H.ops j.val
    split
    · exact P.nt_pos
    · omega⟩

/-- Exact read bucket `Fin (nt H)` receiving stage `i`'s propagated `EX06` source. -/
def stageRead72 (P : AttentionHubProfile H) (i : Fin H.ops.length) := readSlot72 P i.succ

theorem pathIncrement72 (P : AttentionHubProfile H) (T S : HubModel H) (c : Context H.vocab)
    (t : ℕ) (l : Fin (nt H)) :
    path68 T S c t (l.val + 1) - path68 T S c t l.val =
      (∑ j ∈ univ.filter (fun j => readSlot72 P j = l), src T.net S.net c t j) +
      (if l.val + 1 = nt H then outputDefect T.net S.net c t else 0) := by
  have eq (n : ℕ) : path68 T S c t n = evalLogits T.net c t +
      ((∑ j, if (readSlot72 P j).val < n then src T.net S.net c t j else 0) +
        if n = nt H then outputDefect T.net S.net c t else 0) := by
    by_cases hn : n = 0
    · simp [hn,path68,P.nt_pos.ne]
    rw [path68, ite_eq_right hn]
    congr 2
    refine sum_congr rfl fun j _ => if_congr ?_ rfl rfl
    simp only [readSlot72]
    split <;> omega
  rw [eq, eq, ite_eq_right l.isLt.ne, add_zero, add_sub_add_left_eq_sub, add_sub_right_comm,
    ← sum_sub_distrib, sum_filter]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  split_ifs <;> first | omega | simp

/-- Non-`F` `EX06` sources (and terminal `outputDefect` on the last read) in read bucket `l`. -/
def rest72 (P : AttentionHubProfile H) (T S : HubModel H) (F : Finset (Fin H.ops.length))
    (c : Context H.vocab) (t : ℕ) (l : Fin (nt H)) :=
  (∑ j ∈ (univ.filter fun j => readSlot72 P j = l) \ (F.filter fun i => stageRead72 P i = l).image Fin.succ,
    src T.net S.net c t j) + if l.val + 1 = nt H then outputDefect T.net S.net c t else 0

theorem splitIncrement72 (P : AttentionHubProfile H) (T S : HubModel H) (F : Finset (Fin H.ops.length))
    (c : Context H.vocab) (t : ℕ) (l : Fin (nt H)) :
    path68 T S c t (l.val + 1) - path68 T S c t l.val =
      (∑ i ∈ F.filter (fun i => stageRead72 P i = l), src T.net S.net c t i.succ) + rest72 P T S F c t l := by
  have sub : (F.filter fun i => stageRead72 P i = l).image Fin.succ ⊆
      univ.filter fun j => readSlot72 P j = l := by
    intro j hj
    obtain ⟨i,hi,rfl⟩ := mem_image.mp hj
    exact mem_filter.mpr ⟨mem_univ _,(mem_filter.mp hi).2⟩
  rw [pathIncrement72, ← sum_sdiff sub, sum_image (Fin.succ_injective _).injOn, add_comm _ (∑ i ∈ _, _),
    add_assoc]
  rfl

section Propagation
variable (T S : HubModel H) (F : Finset (Fin H.ops.length)) (E : Fin H.ops.length → RVec H.d → ℝ)
  (c : Context H.vocab) (t : ℕ) (α ρ : Fin H.ops.length → ℝ)

/-- Propagated logit-oscillation charge contributed by feature stage `i`. -/
def charge72 (i : Fin H.ops.length) := α i * E i (evalHidden T.net c i.val t) + ρ i

/-- Suffix-to-logit Euclidean oscillation sensitivity `α` and remainder oscillation bound `ρ` on `F`. -/
def Sensitivity72 : Prop :=
  ∀ i ∈ F, let L := fun u => lin T.net.head (suffixMap T.net S.net c t (i.val + 1) u)
           0 ≤ α i ∧ (∀ u a b, L u b - L u a ≤ α i * ‖eu65 u‖) ∧
           ∀ a b, let y := L (remVec T.net S.net c t i.val)
                  y b - y a ≤ ρ i

/-- Read-bucket oscillation bound `(f, r)` for all non-`F` sources and terminal output defect. -/
def RestBound72 (P : AttentionHubProfile H) (T S : HubModel H) (F : Finset (Fin H.ops.length))
    (c : Context H.vocab) (t : ℕ) (f : HeadIdx H P → ℝ) (r : Fin (nt H) → ℝ) : Prop :=
  ∀ l a b, rest72 P T S F c t l b - rest72 P T S F c t l a ≤ (∑ q, f (l,q)) + r l

/-- Executable `H.ops`-indexed feature quantization propagation through `EX06` into `ReadBound69`, `Path70`, and `Protected72`. -/
def StagePropagationLaw72 (P : AttentionHubProfile H) : Prop :=
  ∀ (T S : HubModel H) (F : Finset (Fin H.ops.length)), F ⊆ featureStages72 H →
  ∀ E : Fin H.ops.length → RVec H.d → ℝ, (∀ i ∈ F, StageQuant72 (T.net.stages i) (S.net.stages i) (E i)) →
  (∀ c t, ∀ i ∈ F, ‖eu65 (defect T.net S.net c t i.val)‖ ≤ E i (evalHidden T.net c i.val t)) ∧
  (∀ c t α ρ, Sensitivity72 T S F c t α ρ →
    let w := charge72 T E c t α ρ
    (∀ i ∈ F, ∀ a b, src T.net S.net c t i.succ b - src T.net S.net c t i.succ a ≤ w i) ∧
    ∀ f r, RestBound72 P T S F c t f r →
      ReadBound69 P T S c t f (fun l => (∑ i ∈ F.filter (fun i => stageRead72 P i = l), w i) + r l) ∧
      Path70 P T S c t ((∑ h, f h) + (∑ i ∈ F, w i) + ∑ l, r l)) ∧
  ∀ R κ : ℝ, R^2/8 ≤ κ → (∀ c t, ∃ α ρ f r, Sensitivity72 T S F c t α ρ ∧ RestBound72 P T S F c t f r ∧
    (∑ h, f h) + (∑ i ∈ F, charge72 T E c t α ρ i) + (∑ l, r l) ≤ R) → Protected72 P T S R κ

theorem stageFeaturePropagation72 (P : AttentionHubProfile H) : StagePropagationLaw72 P := by
  intro T S F _ E quant
  have bound (c t) (i) (hi : i ∈ F) :
      ‖eu65 (defect T.net S.net c t i.val)‖ ≤ E i (evalHidden T.net c i.val t) := by
    simp only [defect, dite_eq_left i.isLt, localStep, step, add_sub_add_left_eq_sub]
    exact stageError72 (quant i hi) _ _ _ _ _
  refine ⟨bound,(and_iff_left_of_imp ?_).mpr ?_⟩
  · intro law R κ le uniform
    refine protect72 (fun c t => ?_) le
    obtain ⟨α,ρ,f,r,sens,rest,cap⟩ := uniform c t
    obtain ⟨g,x,h,b⟩ := ((law c t α ρ sens).2 f r rest).2
    exact ⟨g,x,h,b.trans cap⟩
  intro c t α ρ sens w
  have stepBound (i) (hi : i ∈ F) (a b) :
      src T.net S.net c t i.succ b - src T.net S.net c t i.succ a ≤ w i := by
    obtain ⟨hp,op,rem⟩ := sens i hi
    simp only [src, sources, Fin.cases_succ, map_add, Pi.add_apply, add_sub_add_comm]
    exact add_le_add ((op _ a b).trans (mul_le_mul_of_nonneg_left (bound c t i hi) hp)) (rem a b)
  refine ⟨stepBound,fun f r rest => ?_⟩
  have read : ReadBound69 P T S c t f
      (fun l => (∑ i ∈ F.filter (fun i => stageRead72 P i = l), w i) + r l) := by
    intro l a b z
    unfold z
    rw [sub_sub_sub_comm, ← Pi.sub_apply, ← Pi.sub_apply, splitIncrement72 P T S F,
      Pi.add_apply, Pi.add_apply, add_sub_add_comm, Finset.sum_apply, Finset.sum_apply, ← sum_sub_distrib,
      add_left_comm (∑ q, f (l,q))]
    exact add_le_add (sum_le_sum fun i hi => stepBound i (mem_filter.mp hi).1 a b) (rest l a b)
  refine ⟨read,f,_,read,?_⟩
  rw [sum_add_distrib,sum_fiberwise,add_assoc]

end Propagation

private theorem tailZero72 {d r : ℕ} : ∀ (xs : List (ℕ × ℕ)) (arg : Factors xs) (i : ℕ),
    factorRow (0 : Rect r d) xs arg i = 0
  | [], _, _ => rfl
  | (m, k) :: xs, arg, i => by
    rw [factorRow]
    split
    · funext j; simp
    · exact tailZero72 xs arg.2 (i - m)

private theorem lexicon72 (ok : ready H = true) (hh : 2 ≤ H.head) (x : RVec H.d) :
    ∃ E : Lexicon H.d H.vocab H.head H.tails, ∀ v,
      E.mat v = if v.val = 0 then x else 0 := by
  let X : Lexicon H.d H.vocab H.head H.tails := (canonicalModel H ok).net.embed
  refine ⟨{ X with rows := Matrix.of fun v => if v.val = 0 then x else 0, basis := 0 }, fun v => ?_⟩
  have view {m n : ℕ} (g : Fin m → RVec n) (i : Fin m) : Matrix.of g i = g i := rfl
  simp only [Lexicon.mat, view, Fin.val_cast, tailZero72]
  split_ifs <;> first | rfl | omega

private def zeroStage72 {d n : ℕ} : Stage d n → Stage d n
  | .delta r D => .delta r { D with out := 0 }
  | .multi p h a z D => .multi p h a z fun j => { D j with out := 0 }
  | .readKV i R => .readKV i { R with out := 0 }
  | .feature w arg => .feature w { arg with down := 0 }
  | .experts b B => .experts b { B with
      routed := fun j => { B.routed j with down := 0 }
      shared := fun j => { B.shared j with down := 0 } }

private theorem linZero72 {d r : ℕ} (x : RVec d) : lin (0 : Rect r d) x = 0 :=
  Matrix.zero_mulVec x

private theorem branchZero72 {d n : ℕ} (K : Cache d n) (s : Stream d) (t : ℕ) (x : RVec d)
    (a : Stage d n) : branch K s t x (zeroStage72 a) = 0 := by
  cases a <;> simp [zeroStage72, branch, deltaMap, readMap, ExecutableHub.swigluOut, Experts.run,
    Expert.run, linZero72]
  intro _; rfl

private def mix72 {r : ℕ} (p : Fin r) : Mixing r :=
  ⟨1,fun i j => by simp [Matrix.one_apply]; split <;> simp,
    fun i => by simp [Matrix.one_apply], fun j => by simp [Matrix.one_apply], Pi.single p 1, Pi.single p 1⟩

private theorem inject72 {v d : ℕ} (xs : List (Memory d v)) (j : ℕ) (c : Context v) (t : ℕ) :
    injection (d := d) (xs.map fun M => { M with proj := 0 }) j c t = 0 := by
  simp [injection, Function.comp_def, Memory.lookup, linZero72]

private theorem step72 {v d L : ℕ} (N : Net d v L)
    (hl : ∀ h j, N.links h j = mix72 N.primary)
    (hs : ∃ xs : List (Memory d v), N.tables = xs.map fun M => { M with proj := 0 })
    (c : Context v) (j : Fin L) (t : ℕ) :
    evalHidden N c (j.val+1) t = localStep N c j (evalHidden N c j.val) t (evalHidden N c j.val t) := by
  obtain ⟨xs, hx⟩ := hs
  simp only [evalHidden, evalRails, dite_eq_left j.isLt, advance, hx, inject72, add_zero, ite_self, mixStep]
  split
  · simp [hl, mix72, Pi.single_apply, Matrix.one_apply, ite_smul, localStep, step]
    rfl
  · rfl

private theorem family72 (ok : ready H = true) (i : Fin H.ops.length) (last : i.val + 1 = H.ops.length)
    (b : Bank) (hi : H.ops.get i = .feature b) (A : ℝ → Experts H.d b)
    (E : Lexicon H.d H.vocab H.head H.tails) (bias : RVec H.vocab) :
    ∃ N : ℝ → HubModel H, ∀ a, (N a).net.stages i = .experts b (A a) ∧
      (N a).net.bias = bias ∧ (N a).net.head = E.mat ∧
      (∀ c t j, j ≤ i.val → evalHidden (N a).net c j t = E.mat (c t)) ∧
      ∀ c t, evalHidden (N a).net c H.ops.length t = E.mat (c t) + (A a).run (E.mat (c t)) := by
  let M := canonicalModel H ok
  let n (a : ℝ) : Net H.d H.vocab H.ops.length := { M.net with
    stages := fun j => if j = i then .experts b (A a) else zeroStage72 (M.net.stages j)
    links := fun _ _ => mix72 M.net.primary
    tables := M.net.tables.map fun m => { m with proj := 0 }
    embed := E, headLex := fun _ => E, bias := bias }
  have tagi := (stageTag72 M i).trans hi
  have shape (a) : (n a).spec = H := by
    have e : (fun j => tag ((n a).stages j)) = fun j => tag (M.net.stages j) := by
      funext j
      dsimp only [n]
      split
      · subst j; exact tagi.symm
      · cases M.net.stages j <;> rfl
    refine Eq.trans ?_ M.shape
    unfold Net.spec
    rw [e]
    simp only [n, List.map_map]
    rfl
  have route (a) : readBanks (n a) = canonicalBankSchedule (n a).banks (nt H) := by
    refine Eq.trans ?_ M.bankRouting
    unfold readBanks
    rw [List.ofFn_eq_map, List.ofFn_eq_map, List.filterMap_map, List.filterMap_map]
    apply List.filterMap_congr
    intro j _
    dsimp only [Function.comp_apply, n]
    split
    · subst j
      cases eq : M.net.stages i <;> first | rfl | simp [eq, tag] at tagi
    · cases M.net.stages j <;> rfl
  refine ⟨fun a => ⟨n a, shape a, ok, route a⟩, fun a => ?_⟩
  have atI : (n a).stages i = .experts b (A a) := ite_eq_left rfl
  have next := step72 (n a) (fun _ _ => rfl) ⟨M.net.tables, rfl⟩
  have pre (c t j) (hj : j ≤ i.val) : evalHidden (n a) c j t = E.mat (c t) := by
    induction j with
    | zero => rfl
    | succ j ih =>
      let k : Fin H.ops.length := ⟨j, by omega⟩
      have ne : k ≠ i := Fin.ne_of_val_ne (show j ≠ i.val by omega)
      have hk : (n a).stages k = zeroStage72 (M.net.stages k) := ite_eq_right ne
      rw [next c k t, localStep, step, hk, branchZero72, add_zero]
      exact ih (by omega)
  refine ⟨atI, rfl, ?_, pre, fun c t => ?_⟩
  · unfold Net.head
    split <;> rfl
  · have fin := next c i t
    rw [last, localStep, step, atI, branch, pre c t _ le_rfl] at fin
    exact fin

section Pulses
variable {d w : ℕ}

private def pulse72 (i : Fin d) (k : Fin w) (a : ℝ) : Rect d w :=
  Matrix.of fun j => if j = i then Pi.single k a else 0

private theorem pulseRow72 (i : Fin d) (k : Fin w) (a : ℝ) (j : Fin d) :
    pulse72 i k a j = if j = i then Pi.single k a else 0 := rfl

private theorem pulseLin72 (i : Fin d) (k : Fin w) (a : ℝ) (x : RVec w) :
    lin (pulse72 i k a) x = Pi.single i (a * x k) := by
  funext j
  change pulse72 i k a j ⬝ᵥ x = _
  by_cases h : j = i <;> simp [pulseRow72,h]

private theorem singleNorm72 (i : Fin d) (a : ℝ) : ‖eu65 (Pi.single i a)‖ = |a| :=
  (PiLp.norm_single 2 (fun _ => ℝ) i a).trans (Real.norm_eq_abs _)

private theorem pulseNorm72 (i : Fin d) (k : Fin w) : frobNorm72 (pulse72 i k 1) = 1 := by
  have e : (fun j => ‖eu65 (pulse72 i k 1 j)‖) = Pi.single i 1 := by
    funext j
    by_cases h : j = i <;> simp [pulseRow72,h,show eu65 (0 : RVec w) = 0 from rfl]
  rw [frobNorm72,e,singleNorm72,abs_one]

private theorem stepZero72 (s : ℝ) : rowStep72 (0 : RVec d) s = 0 := by
  unfold rowStep72
  exact ite_eq_left fun _ => ⟨0,by simp⟩

private theorem exactRow72 (w : RVec d) (h : ∀ j, w j = 0 ∨ w j = -1) :
    QuantRow72 w w 1 ∧ rowStep72 w 1 = 0 := by
  have ex (j) : ∃ z : ℤ, w j = z * (1:ℝ) := by
    rcases h j with e|e
    · exact ⟨0,by simp [e]⟩
    · exact ⟨-1,by simp [e]⟩
  choose q hq using ex
  refine ⟨⟨one_pos,fun j => ?_,q,fun j z => ?_,fun j => by rw [hq,mul_comm]⟩,?_⟩
  · rcases h j with e|e <;> norm_num [e,limit72,policyLedger72]
  · rw [← hq,sub_self,abs_zero]; exact abs_nonneg _
  · unfold rowStep72
    exact ite_eq_left fun j => ⟨q j,hq j⟩

private theorem pulseExact72 (k : Fin w) (i : Fin d) (j : Fin w) :
    QuantRow72 (pulse72 k i (-1) j) (pulse72 k i (-1) j) 1 ∧ rowStep72 (pulse72 k i (-1) j) 1 = 0 := by
  apply exactRow72
  intro r
  by_cases h : j = k <;> by_cases e : r = i <;> simp [pulseRow72,h,e]

private theorem round72 (i : Fin d) (k : Fin w) {s : ℝ} (hs : 0 < s) (j : Fin d) :
    QuantRow72 (pulse72 i k (505/4*s) j) (pulse72 i k (126*s) j) s := by
  let q : Fin w → ℤ := fun r => if j = i ∧ r = k then 126 else 0
  refine ⟨hs,?_,q,?_,?_⟩
  · intro r
    by_cases h : j = i <;> by_cases e : r = k <;>
      simp [pulseRow72,h,e,limit72,policyLedger72,abs_of_pos hs] <;> linarith
  · intro r z
    by_cases h : j = i
    · by_cases e : r = k
      · simp only [pulseRow72,h,e,q,ite_true,Pi.single_eq_same,Int.cast_ofNat,and_self]
        rw [abs_of_nonneg (by linarith)]
        rcases le_or_gt z 126 with le|gt
        · have l : (z : ℝ) ≤ 126 := by exact_mod_cast le
          exact le_trans (by linarith [mul_le_mul_of_nonneg_right l hs.le]) (le_abs_self _)
        · have l : (127 : ℝ) ≤ z := by exact_mod_cast (show (127 : ℤ) ≤ z by omega)
          exact le_trans (by linarith [mul_le_mul_of_nonneg_right l hs.le]) (neg_le_abs _)
      simp [pulseRow72,h,e,q]; positivity
    simp [pulseRow72,h,q]; positivity
  · intro r
    by_cases h : j = i <;> by_cases e : r = k <;> simp [pulseRow72,h,e,q,mul_comm]

private def response72 (sq : Bool) (v : ℝ) :=
  if sq = false then swigluScalar (-v) (-v) else clampedReLUSq 16 (-v)

private theorem responseZero72 (sq : Bool) : response72 sq 0 = 0 := by
  simp [response72,swigluScalar,clampedReLUSq]

/-- Positive activation response at unit input (`siluAct 1` if SwiGLU, `clampedReLUSq 16 1` if squared). -/
def unitAct72 (sq : Bool) := response72 sq (-1)

theorem unitActBounds72 : 1/2 < unitAct72 false ∧ 4/5 < unitAct72 true := by
  simp only [unitAct72,response72,ite_true,Bool.true_eq_false,ite_false,neg_neg,swigluScalar,mul_one,siluAct,
    clampedReLUSq,max_eq_left zero_le_one]
  constructor
  · rw [lt_div_iff₀ (by positivity)]
    linarith [Real.exp_lt_one_iff.mpr (by norm_num : (-1:ℝ) < 0)]
  have h : 1/17 ≤ tanh (1/16) := by
    rw [tanh_eq,div_le_div_iff₀ (by norm_num) (by positivity)]
    have e := mul_le_mul_of_nonneg_right (Real.add_one_le_exp (1/8)) (Real.exp_pos (-(1/16))).le
    rw [← Real.exp_add,show (1/8:ℝ) + -(1/16) = 1/16 by norm_num] at e
    linarith
  exact lt_of_lt_of_le (by norm_num : (4:ℝ)/5 < (16*(1/17))^2)
    (pow_le_pow_left₀ (by norm_num) (mul_le_mul_of_nonneg_left h (by norm_num)) 2)

private theorem responsePos72 (sq : Bool) : 0 < response72 sq (-1) := by
  cases sq
  · exact lt_trans (by norm_num) unitActBounds72.1
  · exact lt_trans (by norm_num) unitActBounds72.2

private def needle72 (sq : Bool) (i : Fin d) (k : Fin w) (a : ℝ) : Expert d w sq :=
  ⟨pulse72 k i (-1),fun _ => pulse72 k i (-1),pulse72 i k a⟩

private theorem needleRun72 (sq : Bool) (i : Fin d) (k : Fin w) (a : ℝ) (x : RVec d) :
    (needle72 sq i k a).run x = Pi.single i (a * response72 sq (x i)) := by
  cases sq <;> simp [needle72,Expert.run,pulseLin72,response72]

private theorem needleBound72 (sq : Bool) (i : Fin d) (k : Fin w) (a s : ℝ) (hs : 0 < s) (x : RVec d) :
    expertBoundL172 (needle72 sq i k a) (fun _ => 1) (fun _ => 1) (fun _ => s) x =
      rowStep72 (Pi.single k a) s * |response72 sq (x i)| := by
  have y : l1Norm72 (fun j => |response72 sq (-(pulse72 k i (-1) j ⬝ᵥ x))|) = |response72 sq (x i)| := by
    unfold l1Norm72
    rw [sum_eq_single k]
    · simp [pulseRow72]
    · intro j _ hj; simp [pulseRow72,hj,responseZero72]
    · simp
  have z (j) := (pulseExact72 k i j).2
  have e : expertBoundL172 (needle72 sq i k a) (fun _ => 1) (fun _ => 1) (fun _ => s) x =
      downBound72 (pulse72 i k a) (fun _ => s) 0 (fun j => |response72 sq (-(pulse72 k i (-1) j ⬝ᵥ x))|) := by
    cases sq <;> simp [needle72,expertBoundL172,planeBoundL172,z,response72]
    · congr 1 <;> funext j <;> simp [capL172,act72,driftL172,z]
    · rfl
  rw [e,downBound72,y]
  have eq : (fun j => ‖eu65 (pulse72 i k a j)‖ * ‖eu65 (0 : RVec w)‖ +
      rowStep72 (pulse72 i k a j) s * |response72 sq (x i)|) =
      Pi.single i (rowStep72 (Pi.single k a) s * |response72 sq (x i)|) := by
    funext j
    by_cases h : j = i <;> simp [pulseRow72,h,show eu65 (0 : RVec w) = 0 from rfl,stepZero72]
  rw [eq,singleNorm72,abs_of_nonneg (mul_nonneg (stepBounds72 _ hs).1 (abs_nonneg _))]

private theorem needleQuant72 (sq : Bool) (i : Fin d) (k : Fin w) {a b s : ℝ}
    (h : ∀ j, QuantRow72 (pulse72 i k a j) (pulse72 i k b j) s) :
    ExpertQuant72 (needle72 sq i k a) (needle72 sq i k b) (fun _ => 1) (fun _ => 1) (fun _ => s) :=
  ⟨fun _ j => (pulseExact72 k i j).1,fun j => (pulseExact72 k i j).1,h⟩

variable {b : Bank} (i : Fin d) (j : Fin b.latent) (k : Fin b.width) (hb : b.live ≤ b.experts)

private def needles72 (i : Fin d) (j : Fin b.latent) (k : Fin b.width) (hb : b.live ≤ b.experts)
    (a : ℝ) : Experts d b :=
  ⟨fun _ => pulse72 j i 1,fun _ => pulse72 i j 1,hb,fun _ => 0,
    fun _ => needle72 b.square j k a,fun _ => needle72 b.square i k 0⟩

private def weightSum72 (b : Bank) : ℝ := b.live * (if b.experts = 1 then 1 else routeGate 0)

private theorem needleWeight72 (x : RVec d) (a : ℝ) (r : Fin b.live) :
    (needles72 i j k hb a).weight x r = if b.experts = 1 then 1 else routeGate 0 := by
  unfold Experts.weight
  split <;> simp_all only [needles72,linZero72,Pi.zero_apply]

private theorem castSingle72 {n m : ℕ} (h : n = m) (j : Fin n) (i : Fin m) (he : j.val = i.val) (a : ℝ) :
    castVec h (Pi.single j a) = Pi.single i a := by
  subst m
  rw [Fin.ext he]
  rfl

private theorem needlesRun72 (he : j.val = i.val) (a : ℝ) (x : RVec d) :
    (needles72 i j k hb a).run x =
      Pi.single i (weightSum72 b * (a * response72 b.square (x i))) := by
  have e (y : RVec b.latent) :
      (∑ r, (needles72 i j k hb a).weight x r •
        (needle72 b.square j k a).run y) = Pi.single j (weightSum72 b * (a * response72 b.square (y j))) := by
    funext v
    by_cases h : b.experts = 1 <;> simp [h,needleWeight72,needleRun72,weightSum72,Pi.single_apply,mul_assoc]
  have sh (r) : ((needles72 i j k hb a).shared r).run x = 0 := by
    simp [needles72,needleRun72]
  unfold Experts.run
  simp only [sh,sum_const_zero,add_zero]
  split
  · rename_i h
    have eq : castVec h.symm x j = x i := congrArg x (Fin.ext he)
    exact (congrArg (castVec h) (e (castVec h.symm x))).trans (by rw [eq,castSingle72 h j i he])
  · exact (congrArg (lin (pulse72 i j 1)) (e (lin (pulse72 j i 1) x))).trans (by simp [pulseLin72])

private theorem needlesQuant72 (he : j.val = i.val) {s : ℝ} (hs : 0 < s) :
    BankQuant72 (needles72 i j k hb (505/4*s)) (needles72 i j k hb (126*s))
      (fun x => weightSum72 b * (s/2 * |response72 b.square (x i)|)) := by
  let a := 505/4*s
  let A := needles72 i j k hb a
  refine ⟨fun _ => ⟨rfl,rfl⟩,fun _ => rfl,fun _ _ => 1,fun _ _ => 1,fun _ _ => s,
    fun _ _ => 1,fun _ _ => 1,fun _ _ => 1,fun _ => needleQuant72 _ _ _ (round72 j k hs),
    fun _ => needleQuant72 _ i k (fun r => (exactRow72 _ ?_).1),?_⟩
  · intro v; simp [pulseRow72]
  intro x
  have sh (r) : expertBoundL172 (A.shared r) (fun _ => 1) (fun _ => 1) (fun _ => 1) x = 0 := by
    change expertBoundL172 (needle72 _ i k 0) _ _ _ _ = _
    rw [needleBound72 _ _ _ _ _ one_pos]
    simp [stepZero72]
  have e (y : RVec b.latent) (ey : y j = x i) :
      (∑ r, A.weight x r * expertBoundL172 (A.routed (A.route x r))
        (fun _ => 1) (fun _ => 1) (fun _ => s) y) ≤ weightSum72 b * (s/2 * |response72 b.square (x i)|) := by
    have hr (r) : A.routed r = needle72 b.square j k a := rfl
    have hw (r) : A.weight x r = _ := needleWeight72 i j k hb x a r
    simp only [hr,hw,needleBound72 _ _ _ _ _ hs,ey,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,
      ← mul_assoc,weightSum72]
    have hp : 0 ≤ (if b.experts = 1 then (1:ℝ) else routeGate 0) :=
      ite_nonneg zero_le_one (routeGate72 _).1.le
    have st := (stepBounds72 (Pi.single k a) hs).2
    rw [show divisor72 = 2 from rfl,Nat.cast_ofNat] at st
    gcongr
  change bankBound72 A _ _ _ _ _ _ x ≤ _
  unfold bankBound72
  simp only [sh,sum_const_zero,add_zero]
  split
  · exact e _ (congrArg x (Fin.ext he))
  · change frobNorm72 (pulse72 i j 1) * _ ≤ _
    rw [pulseNorm72,one_mul]
    exact e (lin (pulse72 j i 1) x) (by simp [pulseLin72])

end Pulses

/-- Structural condition that `H.ops` terminates in a positive-width executable `Op.feature` stage. -/
def HasLastFeature72 (H : HubSpec) : Prop :=
  2 ≤ H.d ∧ 2 ≤ H.head ∧ ∃ b : Bank, H.ops.getLast? = some (.feature b) ∧
    0 < b.width ∧ 0 < b.live ∧ b.live ≤ b.experts ∧ 0 < b.latent

private theorem lastIndex72 {b : Bank} (e : H.ops.getLast? = some (.feature b)) :
    ∃ i : Fin H.ops.length, i.val + 1 = H.ops.length ∧ H.ops.get i = .feature b := by
  rw [List.getLast?_eq_getElem?,List.getElem?_eq_some_iff] at e
  obtain ⟨h,k⟩ := e
  exact ⟨⟨_,h⟩,by simp; omega,k⟩

/-- The stage arrays have dependent bank indices, so their inequality is heterogeneous. -/
def RealFeatureWitness72 (P : AttentionHubProfile H) : Prop :=
  ∀ R γ : ℝ, 0 < R → R / 3 < γ → γ < R →
  ∃ (T B S : HubModel H) (d u : Fin H.vocab) (i : Fin H.ops.length) (E : RVec H.d → ℝ) (C : ℝ),
    u ≠ d ∧ i ∈ featureStages72 H ∧
    (¬ HEq B.net.stages T.net.stages) ∧ (¬ HEq S.net.stages T.net.stages) ∧
    B.net.bias = T.net.bias ∧ S.net.bias = T.net.bias ∧
    (∀ c t, outputDefect T.net B.net c t = 0 ∧ outputDefect T.net S.net c t = 0) ∧
    StageQuant72 (T.net.stages i) (B.net.stages i) E ∧ 0 < C ∧ C < γ ∧
    (∀ c t, ‖eu65 (defect T.net B.net c t i.val)‖ ≤ E (evalHidden T.net c i.val t) ∧
      E (evalHidden T.net c i.val t) ≤ C) ∧
    Protected72 P T B C (C^2/8) ∧
    let c : Context H.vocab := fun _ => u
    ∀ t, 0 < ‖eu65 (defect T.net B.net c t i.val)‖ ∧ ‖eu65 (defect T.net S.net c t i.val)‖ = R ∧
      src T.net B.net c t i.succ ≠ 0 ∧ src T.net S.net c t i.succ ≠ 0 ∧
      margin70 (evalLogits T.net c t) d γ ∧ pick70 T P.vocab_pos c t = d ∧
      pick70 B P.vocab_pos c t = d ∧ pick70 S P.vocab_pos c t = u ∧
      pick70 S P.vocab_pos c t ≠ pick70 T P.vocab_pos c t

private theorem different72 {d n m L : ℕ} {b : Bank} (f : Fin L → Stage d n) (g : Fin L → Stage d m)
    (hn : n = m) (i : Fin L) {A B : Experts d b}
    (hf : f i = .experts b A) (hg : g i = .experts b B) (ne : A ≠ B) : ¬ HEq f g := by
  subst m
  intro h
  rw [eq_of_heq h,hg] at hf
  cases hf
  exact ne rfl

section Last
variable (T S : HubModel H) (i : Fin H.ops.length) (last : i.val + 1 = H.ops.length)
  (c : Context H.vocab) (t : ℕ)

private def Isolated72 :=
  (∀ j ≤ i.val, err T.net S.net c t j = 0) ∧
  err T.net S.net c t H.ops.length = defect T.net S.net c t i.val ∧ outputDefect T.net S.net c t = 0

include last in
private theorem isolatedSrc72 (h : Isolated72 T S i c t) :
    remVec T.net S.net c t i.val = 0 ∧
    src T.net S.net c t i.succ = lin T.net.head (defect T.net S.net c t i.val) ∧
    ∀ j, j ≠ i.succ → src T.net S.net c t j = 0 := by
  have e := EX04 T.net S.net c t i i.isLt
  rw [last,h.2.1,h.1 i le_rfl,map_zero,zero_add] at e
  have r : remVec T.net S.net c t i.val = 0 := by simpa using e.symm
  refine ⟨r,?_,?_⟩
  · simp only [src,sources,Fin.cases_succ,last,r,add_zero,(EX05 T.net S.net c t).2]
  intro j
  cases j using Fin.cases with
  | zero => simp [src,sources,h.1 0 (Nat.zero_le _)]
  | succ j =>
    intro ne
    have ne' : j ≠ i := fun e => ne (congrArg Fin.succ e)
    have lt : j.val < i.val := by omega
    have z := EX04 T.net S.net c t j j.isLt
    rw [h.1 _ lt,h.1 _ lt.le,map_zero,zero_add] at z
    simp only [src,sources,Fin.cases_succ,← z,map_zero]

include last in
private theorem protectLast72 (P : AttentionHubProfile H) (E : RVec H.d → ℝ) (C : ℝ)
    (q : StageQuant72 (T.net.stages i) (S.net.stages i) E)
    (hh : ∀ x v, |lin T.net.head x v| ≤ ‖eu65 x‖)
    (h : ∀ c t, Isolated72 T S i c t) (le : ∀ c t, 2 * E (evalHidden T.net c i.val t) ≤ C) :
    Protected72 P T S C (C^2/8) := by
  have pr := stageFeaturePropagation72 P T S {i} (singleton_subset_iff.mpr (quantMem72 q))
    (fun _ => E) (by simpa using q)
  apply pr.2.2 C _ le_rfl
  intro c t
  obtain ⟨r,_,off⟩ := isolatedSrc72 T S i last c t (h c t)
  refine ⟨fun _ => 2,0,0,0,?_,?_,by simpa [charge72] using le c t⟩
  · intro j hj L
    obtain rfl := mem_singleton.mp hj
    refine ⟨by norm_num,fun x a b => ?_,fun a b => ?_⟩
    · unfold L
      rw [last,(EX05 T.net S.net c t).2]
      linarith only [(abs_le.mp (hh x a)).1,(abs_le.mp (hh x b)).2]
    · simp [L,r]
  · intro l a b
    have z : rest72 P T S {i} c t l = 0 := by
      rw [rest72,(h c t).2.2,ite_self,add_zero]
      refine sum_eq_zero fun j hj => off j ?_
      rintro rfl
      obtain ⟨hin,hout⟩ := mem_sdiff.mp hj
      exact hout (mem_image.mpr ⟨i,mem_filter.mpr ⟨mem_singleton_self _,(mem_filter.mp hin).2⟩,rfl⟩)
    simp [z]

end Last

private theorem bankReal72 {d : ℕ} (hd : 2 ≤ d) (b : Bank)
    (hw : 0 < b.width) (hl : 0 < b.live) (hb : b.live ≤ b.experts) (hm : 0 < b.latent)
    {R : ℝ} (hr : 0 < R) :
    ∃ (o : Fin d) (A : ℝ → Experts d b) (E : RVec d → ℝ),
      BankQuant72 (A R) (A (504/505*R)) E ∧
      (∀ a, (A a).run (Pi.single o (-1)) = Pi.single o a) ∧
      E (Pi.single o (-1)) = 2*R/505 ∧ E 0 = 0 := by
  let i : Fin d := ⟨0,by omega⟩
  let j : Fin b.latent := ⟨0,hm⟩
  let k : Fin b.width := ⟨0,hw⟩
  let v := response72 b.square (-1)
  have hv : 0 < v := responsePos72 _
  have hwgt : 0 < weightSum72 b := by
    unfold weightSum72
    apply mul_pos (Nat.cast_pos.mpr hl)
    split
    · exact one_pos
    · exact (routeGate72 0).1
  let D := weightSum72 b * v
  have hd' : 0 < D := mul_pos hwgt hv
  let s := 4*R/(505*D)
  have hs : 0 < s := by unfold s; positivity
  refine ⟨i,fun a => needles72 i j k hb (a/D),
    fun x => weightSum72 b * (s/2 * |response72 b.square (x i)|),?_,?_,?_,?_⟩
  · have q := needlesQuant72 i j k hb rfl hs
    rw [show 505/4*s = R/D by unfold s; ring,
      show 126*s = 504/505*R/D by unfold s; ring] at q
    exact q
  · intro a
    rw [needlesRun72 i j k hb rfl,Pi.single_eq_same]
    congr 1
    change weightSum72 b * (a/D*v) = a
    unfold D
    field_simp
  · dsimp only
    rw [Pi.single_eq_same,abs_of_pos hv]
    unfold s D
    field_simp
    ring
  · simp [responseZero72]

/-- One active embedding row. The identical head reads out the negative of that coordinate.
The last bank emits amplitude R, 504R/505, or zero, respectively. -/
theorem realFeatureSeparation72 (P : AttentionHubProfile H) (ok : ready H = true)
    (hf : HasLastFeature72 H) : RealFeatureWitness72 P := by
  intro R γ hr lo hi
  obtain ⟨hd,hh,b,hb,hw,hl,he,hm⟩ := hf
  obtain ⟨i,last,fi⟩ := lastIndex72 (H := H) hb
  obtain ⟨o,A,E,q,run,cap,z⟩ := bankReal72 hd b hw hl he hm hr
  obtain ⟨X,row⟩ := lexicon72 ok hh (Pi.single o (-1))
  have big := readyChunkBounds ok
  let u : Fin H.vocab := ⟨0,P.vocab_pos⟩
  let d : Fin H.vocab := ⟨1,by omega⟩
  have ne : u ≠ d := fun e => Nat.zero_ne_one (congrArg Fin.val e)
  let bias := fun v => if v = u then (0:ℝ) else if v = d then 1-R+γ else -R
  obtain ⟨N,n⟩ := family72 ok i last b fi A X bias
  let r := 504/505*R
  let C := 4*R/505
  have cp : 0 < C := by unfold C; positivity
  have cg : C < γ := by unfold C; linarith
  have st (a) := (n a).1
  have bi (a) := (n a).2.1
  have head (a) := (n a).2.2.1
  have pre (a) := (n a).2.2.2.1
  have post (a) := (n a).2.2.2.2
  have quant : StageQuant72 ((N R).net.stages i) ((N r).net.stages i) E := by
    rw [st,st]
    exact ⟨rfl,q⟩
  have diff (a) (h : a ≠ R) : ¬ HEq (N a).net.stages (N R).net.stages := by
    have e (x) : (N x).net.banks = H.banks := congrArg HubSpec.banks (N x).shape
    apply different72 _ _ ((e a).trans (e R).symm) i (st a) (st R)
    intro eq
    have v := run a
    rw [eq,run] at v
    exact h (by simpa using (congrFun v o).symm)
  have out (a c t) : outputDefect (N R).net (N a).net c t = 0 := by
    simp [outputDefect,head,bi]
  have df (a c t) : defect (N R).net (N a).net c t i.val =
      (A a).run (X.mat (c t)) - (A R).run (X.mat (c t)) := by
    simp only [defect,dite_eq_left i.isLt,localStep,step,st,branch,add_sub_add_left_eq_sub,pre R c t i le_rfl]
  have iso (a c t) : Isolated72 (N R) (N a) i c t := by
    refine ⟨fun j hj => by simp [err,pre _ _ _ j hj],?_,out a c t⟩
    rw [err,post,post,df,add_sub_add_left_eq_sub]
  have linX (x : RVec H.d) (v : Fin H.vocab) :
      lin X.mat x v = if v = u then -x o else 0 := by
    change X.mat v ⬝ᵥ x = _
    have e : v.val = 0 ↔ v = u := ⟨fun h => Fin.ext h,fun h => by rw [h]⟩
    simp only [row,e]
    split <;> simp
  have headLe (x v) : |lin (N R).net.head x v| ≤ ‖eu65 x‖ := by
    rw [head,linX]
    split
    · rw [abs_neg]; exact PiLp.norm_apply_le (eu65 x) o
    · rw [abs_zero]; exact norm_nonneg _
  have small (c t) : 2 * E (evalHidden (N R).net c i.val t) ≤ C := by
    rw [pre R c t i le_rfl,row]
    split
    · rw [cap]; unfold C; linarith
    · rw [z,mul_zero]; exact cp.le
  have safe := protectLast72 (N R) (N r) i last P E C quant headLe (iso r) small
  refine ⟨N R,N r,N 0,d,u,i,E,C,ne,quantMem72 quant,diff r (by unfold r; linarith),diff 0 hr.ne,
    (bi r).trans (bi R).symm,(bi 0).trans (bi R).symm,fun c t => ⟨out r c t,out 0 c t⟩,
    quant,cp,cg,?_,safe,?_⟩
  · intro c t
    refine ⟨?_,by linarith only [small c t,cp]⟩
    simp only [defect,dite_eq_left i.isLt,localStep,step,add_sub_add_left_eq_sub]
    exact stageError72 quant _ _ _ _ _
  intro c t
  have row0 : X.mat (c t) = Pi.single o (-1) := by simp [c,u,row]
  have defectEq (a) : defect (N R).net (N a).net c t i.val = Pi.single o (a-R) := by
    rw [df,row0,run,run,Pi.single_sub]
  have srcNe (a) (h : a ≠ R) : src (N R).net (N a).net c t i.succ ≠ 0 := by
    rw [(isolatedSrc72 _ _ _ last c t (iso a c t)).2.1,defectEq,head]
    intro e
    have v := congrFun e u
    simp [linX] at v
    exact h (sub_eq_zero.mp v).symm
  have logits (a v) : evalLogits (N a).net c t v =
      (if v = u then 1-a else 0) + bias v := by
    rw [evalLogits,head,bi,post,row0,run,Pi.add_apply,linX]
    simp [sub_eq_add_neg,add_comm]
  have m : margin70 (evalLogits (N R).net c t) d γ := by
    intro v nv
    rw [logits,logits]
    by_cases vu : v = u <;> simp [bias,ne.symm,vu,nv]
  have win : pick70 (N R) P.vocab_pos c t = d := by
    by_contra e
    have le : evalLogits (N R).net c t d ≤ evalLogits (N R).net c t (pick70 (N R) P.vocab_pos c t) :=
      (greedyArgmax_spec P.vocab_pos _).2 d
    linarith only [m _ e,le,cp,cg]
  have lose : pick70 (N 0) P.vocab_pos c t = u := by
    by_contra e
    have le : evalLogits (N 0).net c t u ≤ evalLogits (N 0).net c t (pick70 (N 0) P.vocab_pos c t) :=
      (greedyArgmax_spec P.vocab_pos _).2 u
    rw [logits,logits] at le
    simp [bias,e] at le
    split at le <;> linarith
  refine ⟨?_,?_,srcNe r (by unfold r; linarith),srcNe 0 hr.ne,m,win,
    ((safe.1 c t).2.2 d γ m cg).1,lose,by rw [lose,win]; exact ne⟩
  · rw [defectEq,singleNorm72]
    exact abs_pos.mpr (by unfold r; linarith)
  · rw [defectEq,singleNorm72,zero_sub,abs_neg,abs_of_pos hr]

/-- Transitive `H.ops`-indexed bit-plane payload, `EX06` propagation, and real-stage witness law. -/
def BitPlaneProtectionLaw72 (P : AttentionHubProfile H) : Prop :=
  PayloadLaw72 (hubFeaturePayload72 H) ∧ StagePropagationLaw72 P ∧ (HasLastFeature72 H → RealFeatureWitness72 P)

/-- Canonical operational tests and prescribed-cap witnesses at every read with sufficient room. -/
def Operational72 (P : AttentionHubProfile H) (ok : ready H = true) : Prop :=
  Operational70 P ok ∧
  ∀ (l : Fin (nt H)) (b c : Fin (nt H) → ℝ), (∀ i, 0 < b i) → (∀ i, 0 < c i) →
  ∀ (B γ ε : ℝ) (L : ℕ), 0 < γ → 0 < ε → 0 < L → (∑ i, c i * b i) ≤ B →
    c l * (max (2*ε^2/L) (γ^2/8) * b l / min (2*ε^2/L) (γ^2/8)) < B →
      Shift72 P l b c B γ ε L

/-- Transitive read allocation and protection on a supplied executable hub profile. -/
def Bridge72 (P : AttentionHubProfile H) : Prop :=
  Bridge70 P ∧ FixedBandBlindnessLaw72 P ∧ LayerKKTLaw72 P ∧ BitPlaneProtectionLaw72 P ∧
    ∃ ok, Operational72 P ok

theorem universalHubLayerProtectionBridge72 (H : HubSpec) (ok : ready H = true)
    (P : AttentionHubProfile H) : Bridge72 P := by
  let M := canonicalModel H ok
  have h := universalTerminationBridge70 H ok P
  obtain ⟨_,op⟩ := h.2.2.2.2.2.2.2.2
  exact ⟨h,blind72 P M,layers72 P,⟨payloadLaw72 _,stageFeaturePropagation72 P,
    realFeatureSeparation72 P ok⟩,
    ok,op,fun l b c hb hc _ _ _ _ hg he hl _ => shift72 P M l b c hb hc hg he hl⟩

theorem eightLayerProtectionBridge72 (H : HubSpec) (hf : H ∈ family8) : Bridge72 (profile8 H hf) :=
  universalHubLayerProtectionBridge72 H (family8_ready H hf) _

private theorem lastFacts72 (hf : HasLastFeature72 H) :
    (featureStages72 H).Nonempty ∧ 0 < hubFeaturePayload72 H := by
  obtain ⟨_,_,b,e,hw,hl,he,hm⟩ := hf
  obtain ⟨i,_,hi⟩ := lastIndex72 (H := H) e
  refine ⟨⟨i,mem_filter.mpr ⟨mem_univ _,by rw [hi]; rfl⟩⟩,?_⟩
  refine lt_of_lt_of_le ?_ (single_le_sum (f := fun j => opFeatureWeightCount72 H.d (H.ops.get j))
    (fun _ _ => Nat.zero_le _) (mem_univ i))
  rw [hi,opFeatureWeightCount72,bankWeightCount72,expertWeightCount72]
  have hp := hl.trans_le he
  split <;> positivity

theorem eightRealFeatureWitness72 (H : HubSpec) (hf : H ∈ family8) :
    HasLastFeature72 H ∧ (featureStages72 H).Nonempty ∧ 0 < hubFeaturePayload72 H ∧
    RealFeatureWitness72 (profile8 H hf) := by
  have h : HasLastFeature72 H := by
    simp [family8,DenseAttentionBridge.family] at hf
    rcases hf with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;>
      exact ⟨by decide,by decide,_,rfl,by decide⟩
  exact ⟨h,(lastFacts72 h).1,(lastFacts72 h).2,(eightLayerProtectionBridge72 H hf).2.2.2.1.2.2 h⟩

/-- A separate dense depth witness. -/
def denseDepth32Hub := denseFullAttnHub 32 2560 151936 9216 4096 true

theorem denseDepth32Hub_ready : ready denseDepth32Hub = true :=
  denseFullAttnHub_ready _ _ _ _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide)

/-- One compatible attention geometry for the extra witness. -/
def denseDepth32Profile : AttentionHubProfile denseDepth32Hub :=
  ⟨20,4,128,0,2560,fun _ => 0,by decide,by decide,by decide,by decide,
    by decide,by decide,rfl,by decide⟩

/-- A concrete fixed band spends twice as much per inside read. KKT uses exactly the same total. -/
def BandCase72 (P : AttentionHubProfile H) (n : ℕ) (band : ℕ → Prop) [DecidablePred band] : Prop :=
  ∃ l : Fin (nt H), l.val = n ∧ ¬band l.val ∧ (∃ j : Fin (nt H), band j.val) ∧
    let b := fun i : Fin (nt H) => if band i.val then (2:ℝ) else 1
    ∀ (L : ℕ) (ε : ℝ), 0 < L → 0 < ε →
      Shift72 P l b (fun _ => 1) (∑ i, b i) (√(8*(2*ε^2/L))) ε L

private theorem bandCase72 (h : Bridge72 P) (n : ℕ) (band : ℕ → Prop) [DecidablePred band]
    (hn : n < nt H) (out : ¬band n) (j : Fin (nt H)) (inside : band j.val) :
    BandCase72 P n band := by
  let l : Fin (nt H) := ⟨n,hn⟩
  have ne : j ≠ l := by rintro rfl; exact out inside
  obtain ⟨_,_,op⟩ := h.2.2.2.2
  refine ⟨l,rfl,out,⟨j,inside⟩,?_⟩
  intro b L ε hl he
  have hb (i) : 0 < b i := by unfold b; split <;> norm_num
  let t := 2*ε^2/L
  have ht : 0 < t := by unfold t; positivity
  refine op l b _ hb (fun _ => one_pos) _ _ _ L (by positivity) he hl (by simp) ?_
  have eq : √(8*t)^2/8 = t := by rw [Real.sq_sqrt (by positivity),mul_div_cancel_left₀ _ (by norm_num)]
  rw [eq,max_self,min_self,one_mul,mul_div_cancel_left₀ _ ht.ne']
  exact single_lt_sum ne (mem_univ l) (mem_univ j) (hb j) fun i _ _ => (hb i).le

private theorem depth40mem : hubDeepSeekV41 ∈ family8 := by
  simp [family8,DenseAttentionBridge.family]

theorem diverseDepthShiftedBridge72 :
    nt hubQwen257B1M = 28 ∧ nt denseDepth32Hub = 32 ∧ nt hubDeepSeekV41 = 40 ∧
    ready hubQwen257B1M = true ∧ ready denseDepth32Hub = true ∧ ready hubDeepSeekV41 = true ∧
    Bridge72 qwen257B1MProfile ∧ Bridge72 denseDepth32Profile ∧
    Bridge72 (profile8 hubDeepSeekV41 depth40mem) ∧
    BandCase72 qwen257B1MProfile 2 (fun i => 20 ≤ i) ∧
    BandCase72 denseDepth32Profile 28 (fun i => i < 24) ∧
    BandCase72 (profile8 hubDeepSeekV41 depth40mem) 18 (fun i => 30 ≤ i) ∧
    HasLastFeature72 hubQwen257B1M ∧ 0 < hubFeaturePayload72 hubQwen257B1M ∧
    RealFeatureWitness72 qwen257B1MProfile ∧
    HasLastFeature72 denseDepth32Hub ∧ 0 < hubFeaturePayload72 denseDepth32Hub ∧
    RealFeatureWitness72 denseDepth32Profile ∧
    HasLastFeature72 hubDeepSeekV41 ∧ 0 < hubFeaturePayload72 hubDeepSeekV41 ∧
    RealFeatureWitness72 (profile8 hubDeepSeekV41 depth40mem) := by
  have a := eightLayerProtectionBridge72 _ hubQwen257B1M_mem
  have b := universalHubLayerProtectionBridge72 _ denseDepth32Hub_ready denseDepth32Profile
  have c := eightLayerProtectionBridge72 hubDeepSeekV41 depth40mem
  obtain ⟨ha,_,pa,wa⟩ := eightRealFeatureWitness72 _ hubQwen257B1M_mem
  obtain ⟨hc,_,pc,wc⟩ := eightRealFeatureWitness72 _ depth40mem
  have hb : HasLastFeature72 denseDepth32Hub := ⟨by decide,by decide,_,rfl,by decide⟩
  exact ⟨denseFullAttnHub_nt _ _ _ _ _ _,denseFullAttnHub_nt _ _ _ _ _ _,by decide,
    hubQwen257B1M_ready,denseDepth32Hub_ready,family8_ready _ depth40mem,a,b,c,
    bandCase72 a _ _ (by decide) (by decide) ⟨20,by decide⟩ (by decide),
    bandCase72 b _ _ (by decide) (by decide) ⟨0,by decide⟩ (by decide),
    bandCase72 c _ _ (by decide) (by decide) ⟨30,by decide⟩ (by decide),
    ha,pa,wa,hb,(lastFacts72 hb).2,b.2.2.2.1.2.2 hb,hc,pc,wc⟩

theorem policyCertCoupling72 :
    family8.length = policyTuple72.1 ∧ family8.Nodup ∧
    (∀ H, ∀ hf : H ∈ family8, Bridge72 (profile8 H hf)) ∧
    (∀ {d : ℕ} (w x : RVec d) (s : ℝ), 0 < s →
      (∀ i, |w i| ≤ policyTuple72.2.2.1 * s) → ∀ q : Fin d → ℤ,
      (∀ i (z : ℤ), |w i - q i * s| ≤ |w i - z * s|) →
      ∃ hi lo : Fin d → ℤ,
        let a := fun i => hi i - ((policyTuple72.2.1 / policyTuple72.2.2.2.2.1 : ℕ) : ℤ)
        let B : ℝ := policyTuple72.2.1
        let D : ℝ := policyTuple72.2.2.2.2.1
        let C := (policyTuple72.2.2.2.1 : ℝ) / D
        let y := bitPlaneRowDot s B a lo x
        (∀ i, |q i| ≤ (policyTuple72.2.2.1 : ℤ) ∧ |w i - q i * s| ≤ s / D) ∧
        (∀ i, 0 ≤ hi i ∧ hi i ≤ (policyTuple72.2.2.2.1 : ℤ) ∧
          0 ≤ lo i ∧ lo i ≤ (policyTuple72.2.2.2.1 : ℤ) ∧ q i = (policyTuple72.2.1 : ℤ) * a i + lo i) ∧
        (∑ i, s * q i * x i) = y ∧
        |y - (B * (∑ i, s * a i * x i) + s * C * (∑ i, x i))| ≤ C * s * ∑ i, |x i| ∧
        |(∑ i, w i * x i) - y| ≤ s / D * ∑ i, |x i|) ∧
    (∀ g u G U ε η : ℝ, |g-G| ≤ ε → |u-U| ≤ η →
      abs (|swigluScalar g u| - |swigluScalar G U|) ≤
        ((policyTuple72.2.2.2.2.2.1 : ℝ) / policyTuple72.2.2.2.2.2.2.1 * ε) * (|U| + η) +
          |siluAct G| * η) ∧
    (∀ {H : HubSpec} (T S : HubModel H) (pad : Fin H.vocab) (L k : ℕ)
        (u : Fin k → Fin H.vocab) (κ : ℝ),
      let A := hubPrefixKernel70 T pad
      let B := hubPrefixKernel70 S pad
      0 ≤ κ → (∀ t < L, expected70 A B k u t ≤ κ) →
        trajTV A B L k u ≤ √(L * κ / policyTuple72.2.2.2.2.1)) ∧
    (∀ m V h : ℝ, 0 ≤ V → 0 ≤ h →
      WideCellVarianceCert.massScore policyTuple72.2.2.2.2.2.2.2 m V h = m) := by
  rw [policyLedger72]
  norm_num only [Nat.cast_ofNat,Nat.cast_zero]
  refine ⟨rfl,family8_accounting.2.1,eightLayerProtectionBridge72,?_,sketchScoreBand,?_,?_⟩
  · intro d w x s hs hw q hq
    obtain ⟨hi,lo,a,b,c,_,e,f⟩ := bitPlaneFullInt8RowBridge w x s hs (by simpa using hw) q hq
    exact ⟨hi,lo,a,b,c,e,f⟩
  · intro H T S pad L k u κ _ h
    exact (trajectory70 (strictKernel70 T pad) (strictKernel70 S pad) L h).2.2.2.1
  · exact fun _ _ _ h k => WideCellVarianceCert.massScoreZeroSlack h k

end

end Chord.V80.LayerSensitivityProtection
