-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.RoPEPhaseInvariantRetrievalV80
import Chord.RetrievalBudgetAndTailCertV80

/-!
# Chord v8.0 Module 69 — Universal Hub Per-Model Calibration Theory

This exact-real development uses the read count of H and the query geometry of a supplied
Module #68 profile. Structural readiness alone need not furnish an attention profile.
The single finite-law MGF bound `hoeffding` feeds the iid tails `iidTail`, `multiHeadTail`
and `sampling69`. Heads can share observations.

`Osc69` concerns terminal logits. Calibration derives it from read increments of `path68`
under `Coupled68` or `MixedCoupled69`. The witnesses change a fixed output bias and preserve
internal rails. They certify the stated inequalities without asserting that changing attention
causes that bias, or making empirical, rounding or hardware claims.
-/

namespace Chord.V80.UniversalHubCalibration

noncomputable section
open Finset Real ParetoHub ExecutableHub AttentionAccuracyAndScalingLaw
open RoPEPhaseInvariantRetrieval RetrievalBudgetAndTailCert
open Chord.V73.UnifiedRep Chord.V73.GroupedPaged.Subquadratic

section Inheritance
open Filter Asymptotics AdaptiveRetrieval DenseAttentionBridge BridgeTailTightening
open WideCellVarianceCert RoPEEnvelopeAndTiltCert HorizonParity

/-- Structural readiness, executable realization, architecture-bound derived ledger balances,
roofline debit, KV-tree byte bound, and subquadratic read scaling for `H`. Profile laws require a
supplied `P : AttentionHubProfile H`. -/
def UniversalHubCert (H : HubSpec) : Prop :=
  ready H = true ∧
  Nonempty (HubModel H) ∧
  (∀ p h, Valid p h →
    Balances H p h ∧
    ∀ B b, let a := debit H p B b
           let t := floorNs h a.1 a.2
           10^11 * a.1 ≤ t * (h.peakFlopsPerSec * h.computeEffPct) ∧
           10^11 * a.2 ≤ t * (h.hbmBytesPerSec * h.bwEffPct)) ∧
  (∀ t, byteCount (depth t) (t / 16) H.banks (nodeBytes H.d) ≤
    2 * (t / 16) * H.banks * nodeBytes H.d) ∧
  ∀ B b k : ℕ, 1 ≤ b →
    (fun t : ℕ => (nt H : ℝ) * totalUnits t B b k) =o[atTop] (fun t => (t : ℝ) * t)

theorem universalHubCert69 (H : HubSpec) (ok : ready H = true) : UniversalHubCert H := by
  refine ⟨ok, readyRealizable H ok, ?_, fun _ => bytesBound _ _ _ _, fun B b k hb => ?_⟩
  · intro p h v
    exact ⟨(DL04 H p h v ok (fun _ => 0) (fun _ => 0) (fun _ _ => le_rfl) (fun _ _ => le_rfl)
        (fun _ _ => zero_le_one) (fun _ _ _ => rfl)).2,
      fun _ _ => (DL03 p h v _ _ _).mp le_rfl⟩
  · have h : (fun _t : ℕ => (B : ℝ)) =o[atTop] (fun t => (t : ℝ)) :=
      (isLittleO_const_id_atTop (B : ℝ)).natCast_atTop
    exact (eventuallyFaster (fun _ => B) b k hb h).1.const_mul_left _

end Inheritance

/-- Full-attention stack with one bank and one dense FFN per read. -/
def denseFullAttnHub (layers d vocab ffn chunk : ℕ) (tied : Bool) : HubSpec :=
  ⟨1, d, vocab, layers, (List.replicate layers [Op.readKV .full, denseFF d ffn]).flatten,
   [], tied, vocab, [], 0, chunk, true⟩

theorem denseFullAttnHub_nt (l d v f c : ℕ) (b : Bool) : nt (denseFullAttnHub l d v f c b) = l := by
  induction l with
  | zero => rfl
  | succ l ih =>
    simp [nt, denseFullAttnHub, denseFF, ParetoHub.tally, List.replicate_succ, Nat.add_comm] at ih ⊢
    rw [ih, Nat.add_comm]

theorem denseFullAttnHub_ready (l d v f c : ℕ) (b : Bool) (hl : 0 < l) (hd : 0 < d)
    (hf : 0 < f) (hc : 0 < c) (hv : c < v) : ready (denseFullAttnHub l d v f c b) = true := by
  rw [ready, denseFullAttnHub_nt]
  simp [denseFullAttnHub, hl, hd, hf, hc, hv, ranksOK, ParetoHub.tally, denseFF,
    List.all_flatten, List.all_replicate]

theorem hubQwen2505B_eq : hubQwen2505B = denseFullAttnHub 24 896 151936 4864 4096 true := rfl

/-- Untied 7B 1M witness. -/
def hubQwen257B1M := denseFullAttnHub 28 3584 152064 18944 4096 false

/-- The original ledger extended by one dense architecture. -/
def family8 := DenseAttentionBridge.family ++ [hubQwen257B1M]

theorem hubQwen257B1M_mem : hubQwen257B1M ∈ family8 := by simp [family8]

theorem hubQwen257B1M_ready : ready hubQwen257B1M = true :=
  denseFullAttnHub_ready _ _ _ _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide)

theorem family8_accounting :
    family8.length = 8 ∧ family8.Nodup ∧ family8.all ready = true ∧
    family8.map (fun H => (nt H, H.banks)) =
      [(6,6),(8,8),(24,24),(8,8),(40,4),(12,12),(12,12),(28,28)] := by
  refine ⟨rfl, List.Nodup.of_map (fun H : HubSpec => (H.d, H.banks, H.head)) (by decide), ?_, ?_⟩
  · rw [family8, List.all_append, show DenseAttentionBridge.family.all ready = true from readyLedger]
    simp [hubQwen257B1M_ready]
  · rw [family8, List.map_append, DenseAttentionBridge.accounting.1]
    rfl

theorem family8_ready (H : HubSpec) (hf : H ∈ family8) : ready H = true :=
  List.all_eq_true.mp family8_accounting.2.2.1 H hf

theorem family8_big (H : HubSpec) (hf : H ∈ family8) : 1 < nt H ∧ 1 < H.vocab := by
  have h : family8.all (fun X => decide (1 < nt X ∧ 1 < X.vocab)) = true := by decide
  exact of_decide_eq_true (List.all_eq_true.mp h H hf)

/-- Declared witnesses, indexed only on this finite ledger. The canonical hub uses Flash geometry. -/
private def dims8 (x : {H // H ∈ family8}) : ℕ × ℕ × ℕ × ℕ × ℕ × ℕ :=
  match x.val.d, x.val.banks with
  | 1024, _ => (8,2,256,32,2048,10000000)
  | 2560, 8 => (16,4,256,32,4096,10000000)
  | 896, _ => (14,2,64,32,896,1000000)
  | 3072, _ => (16,1,256,0,4096,0)
  | 5120, _ => (64,1,512,32,32768,10000)
  | 3584, _ => (28,4,128,64,3584,10000000)
  | 2560, 12 => (24,2,256,32,6144,10000000)
  | _, _ => (0,0,0,0,0,0)

/-- Declared #68 geometry for each ledger member, supplied separately from its erased program. -/
def profile8 (H : HubSpec) (hf : H ∈ family8) : AttentionHubProfile H := by
  let x : {H // H ∈ family8} := ⟨H,hf⟩
  have h : family8.attach.all (fun y => let (q,k,d,m,p,_) := dims8 y
    decide (0 < nt y.val ∧ 0 < q ∧ 0 < k ∧ k ∣ q ∧ 0 < d ∧
      2 * m ≤ d ∧ q * d = p ∧ 0 < y.val.vocab)) = true := by decide
  have ok := of_decide_eq_true (List.all_eq_true.mp h x (List.mem_attach _ x))
  exact ⟨_,_,_,_,_,geomFreq (dims8 x).2.2.2.2.2 _ (dims8 x).2.2.2.1,
    ok.1,ok.2.1,ok.2.2.1,ok.2.2.2.1,ok.2.2.2.2.1,ok.2.2.2.2.2.1,
    ok.2.2.2.2.2.2.1,ok.2.2.2.2.2.2.2⟩

theorem profile8_rotary_fit_hub (H : HubSpec) (hf : H ∈ family8) :
    2 * (profile8 H hf).rotaryPairs ≤ H.d := by
  have h : family8.attach.all (fun y => decide (2 * (dims8 y).2.2.2.1 ≤ y.val.d)) = true := by decide
  exact of_decide_eq_true (List.all_eq_true.mp h ⟨H, hf⟩ (List.mem_attach _ ⟨H, hf⟩))

theorem profile8_shapes :
    family8.attach.map (fun x =>
      let p := profile8 x.val x.property
      (nt x.val, p.nQHeads, p.nKVHeads, p.headDim, p.rotaryPairs, p.qProjDim)) =
      [(6,8,2,256,32,2048), (8,16,4,256,32,4096), (24,14,2,64,32,896), (8,16,1,256,0,4096),
       (40,64,1,512,32,32768), (12,24,2,256,32,6144), (12,24,2,256,32,6144), (28,28,4,128,64,3584)] := by
  decide

theorem profile8_counts :
    family8.attach.map (fun x =>
      let p := profile8 x.val x.property
      (Fintype.card (HeadIdx x.val p), nt x.val * p.nKVHeads, p.nQHeads / p.nKVHeads)) =
      [(48,12,4),(128,32,4),(336,48,7),(128,8,16),(2560,40,64),(288,24,12),(288,24,12),(784,112,7)] := by
  simp only [HeadIdx.card_eq]
  decide

/-- Full 128-coordinate GQA witness. -/
def qwen257B1MProfile := profile8 hubQwen257B1M hubQwen257B1M_mem

/-- Packing facts for the added witness. -/
def Packing69 : Prop :=
  let p := qwen257B1MProfile
  p.nQHeads = 28 ∧ p.nKVHeads = 4 ∧ p.headDim = 128 ∧ p.rotaryPairs = 64 ∧
  p.qProjDim = 3584 ∧ p.qProjDim = hubQwen257B1M.d ∧ Fintype.card (HeadIdx hubQwen257B1M p) = 784 ∧
  nt hubQwen257B1M * p.nKVHeads = 112 ∧ p.nQHeads / p.nKVHeads = 7

theorem qwen257B1M_counts : Packing69 := by
  simp only [Packing69, HeadIdx.card_eq]
  decide

open RoPEEnvelopeAndTiltCert HorizonParity in
/-- Band occupancy and dyadic norm preservation for the added witness. -/
def Spectrum69 : Prop :=
  let ω : Fin 64 → ℝ := qwen257B1MProfile.ω
  ω = geomFreq 10000000 64 64 ∧
  (∀ δ : ℝ, π ≤ δ → δ ≤ 1048576 →
    (slowPlanes ω δ (π / 2)).Nonempty ∧ (fastBand ω δ π).Nonempty ∧ (midBand ω δ (π / 2) π).Nonempty) ∧
  ∀ (pos : ℕ → ℝ) (k : ℕ → E66 (64 + 64)) (j : Fin 64) (R : ℝ) (start : ℕ),
    let w := Ico start (start + 1048576)
    ∃ hw : w.Nonempty,
      ((∀ t, n2 (plane (k t) j) ≤ R) → pairNormOn (rotKey ω pos k) w hw j ≤ R) ∧
      ((∀ t, n2 (plane (k t) j) = R) → pairNormOn (rotKey ω pos k) w hw j = R)

theorem qwen257B1MRoPESpectrum69 : Spectrum69 := by
  unfold Spectrum69
  intro ω
  have h : ω = geomFreq 10000000 64 64 := by
    change geomFreq ((10000000 : ℕ) : ℝ) 64 64 = _
    norm_num
  rw [h]
  refine ⟨rfl, spectrumWitnesses67.2.2.1, fun p k j R s => ?_⟩
  obtain ⟨hw, _, hle, heq⟩ := dyadic67 _ p k j R s 20
  exact ⟨hw, hle, heq⟩

section Concentration
variable {N : ℕ} {a b δ : ℝ}

/-- Arithmetic mean of the per-example sensitivities. -/
def empSens (x : Fin N → ℝ) : ℝ := (∑ i, x i) / N

theorem empSens_range (hN : 0 < N) {x : Fin N → ℝ} (hx : ∀ i, x i ∈ Set.Icc a b) :
    empSens x ∈ Set.Icc a b := by
  have hn : 0 < (N : ℝ) := by exact_mod_cast hN
  rw [Set.mem_Icc, empSens, le_div_iff₀ hn, div_le_iff₀ hn]
  simpa [nsmul_eq_mul, mul_comm] using And.intro
    (card_nsmul_le_sum univ x a (fun i _ => (hx i).1))
    (sum_le_card_nsmul univ x b (fun i _ => (hx i).2))

theorem empSens_stability {x y : Fin N → ℝ} (k : Fin N)
    (hx : ∀ i, x i ∈ Set.Icc a b) (hy : ∀ i, y i ∈ Set.Icc a b)
    (he : ∀ i, i ≠ k → x i = y i) : |empSens x - empSens y| ≤ (b - a) / N := by
  rw [empSens, empSens, ← sub_div, ← sum_sub_distrib,
    sum_eq_single_of_mem k (mem_univ _) (fun i _ hi => sub_eq_zero.mpr (he i hi)),
    abs_div, abs_of_nonneg (Nat.cast_nonneg (α := ℝ) N)]
  exact div_le_div_of_nonneg_right (abs_sub_le_iff.mpr
    ⟨sub_le_sub (hx k).2 (hy k).1, sub_le_sub (hy k).2 (hx k).1⟩) (by positivity)

-- Reflect each atom about the midpoint and use #63 on its uniform two-point law.
private theorem reflectedSq {x : ℝ} (hx : x ∈ Set.Icc a b) :
    (x - (a+b)/2)^2 ≤ (b-a)^2 / 4 := by
  let y (i : ℕ) := if i = 0 then x - (a+b)/2 else -(x - (a+b)/2)
  have h := WideCellVarianceCert.bhatiaDavis (u := range 2) (y := y)
    (a := (b-a)/2) (c := (b-a)/2) (by simp) (by simp [sum_range_succ, y])
    (fun i _ => by unfold y; split <;> constructor <;> linarith [hx.1, hx.2])
  have hh := h.1.trans h.2
  norm_num [AdaptiveRetrieval.meanLogit, sum_range_succ, y] at hh
  linarith

variable {Ω ι : Type*} [Fintype Ω]

theorem weightedVariance (w x : Ω → ℝ) (c q : ℝ) (hw : ∀ i, 0 ≤ w i)
    (hs : 0 < ∑ i, w i) (hx : ∀ i, (x i - c)^2 ≤ q) :
    ((∑ i, w i * x i * x i) * (∑ i, w i) - (∑ i, w i * x i) * (∑ i, w i * x i)) /
      (∑ i, w i)^2 ≤ q := by
  have h : (∑ i, w i * x i * x i) ≤ 2*c * (∑ i, w i * x i) + (q-c^2) * (∑ i, w i) := by
    rw [mul_sum, mul_sum, ← sum_add_distrib]
    exact sum_le_sum fun i _ => by linarith [mul_le_mul_of_nonneg_left (hx i) (hw i)]
  rw [div_le_iff₀ (sq_pos_of_pos hs)]
  linarith [mul_le_mul_of_nonneg_right h hs.le, sq_nonneg ((∑ i, w i * x i) - c * (∑ i, w i))]

theorem hoeffding (p x : Ω → ℝ) (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1)
    (hx : ∀ i, x i ∈ Set.Icc a b) (t : ℝ) :
    (∑ i, p i * exp (t * (x i - ∑ j, p j * x j))) ≤ exp (t^2 * (b-a)^2 / 8) := by
  let μ := ∑ i, p i * x i
  let y (i) := t * (x i - μ)
  let q := t^2 * (b-a)^2 / 4
  let w (s : ℝ) (i) := p i * exp (s * y i)
  let Z (s) := ∑ i, w s i
  let U (s) := ∑ i, w s i * y i
  let V (s) := ∑ i, w s i * y i * y i
  have hw (s i) : 0 ≤ w s i := mul_nonneg (hp i) (exp_pos _).le
  have hZ (s) : 0 < Z s := by
    obtain ⟨i, hi, h⟩ := exists_ne_zero_of_sum_ne_zero (hs ▸ one_ne_zero : ∑ i, p i ≠ 0)
    exact sum_pos' (fun j _ => hw s j) ⟨i, hi, mul_pos ((hp i).lt_of_ne h.symm) (exp_pos _)⟩
  have dw (s i) : HasDerivAt (fun r => w r i) (w s i * y i) s := by
    simpa [w, mul_assoc] using (((hasDerivAt_id' s).mul_const (y i)).exp.const_mul (p i))
  have dZ (s) : HasDerivAt Z (U s) s := HasDerivAt.fun_sum fun i _ => dw s i
  have dU (s) : HasDerivAt U (V s) s :=
    HasDerivAt.fun_sum fun i _ => (dw s i).mul_const (y i)
  let g (s) := U s / Z s - s * q
  have dg (s) := ((dU s).fun_div (dZ s) (hZ s).ne').fun_sub ((hasDerivAt_id' s).mul_const q)
  have anti : Antitone g := by
    refine antitone_of_deriv_nonpos (fun s => (dg s).differentiableAt) fun s => ?_
    rw [(dg s).deriv, one_mul, sub_nonpos]
    refine weightedVariance (w s) y (t * ((a+b)/2 - μ)) q (hw s) (hZ s) fun i => ?_
    dsimp [y, q]
    rw [← mul_sub, sub_sub_sub_cancel_right, mul_pow]
    linarith [mul_le_mul_of_nonneg_left (reflectedSq (hx i)) (sq_nonneg t)]
  have g0 : g 0 = 0 := by
    simp [g, U, Z, w, y, ← mul_assoc, ← sum_mul, hs, mul_sub, sum_sub_distrib, μ,
      mul_right_comm _ t]
  let f (s) := log (Z s) - s*s*q/2
  have df (s) : HasDerivAt f (g s) s := by
    have d := hasDerivAt_id' s
    convert ((dZ s).log (hZ s).ne').fun_sub (((d.fun_mul d).mul_const q).div_const 2) using 1
    dsimp [g]
    ring
  obtain ⟨c, hc, he⟩ := exists_hasDerivAt_eq_slope f g zero_lt_one
    (fun s _ => (df s).continuousAt.continuousWithinAt) fun s _ => df s
  have hf : f 1 ≤ f 0 := by simpa [he, g0, sub_nonpos] using anti hc.1.le
  have hz : Z 0 = 1 := by simp [Z, w, hs]
  have h : Z 1 ≤ exp (t^2 * (b-a)^2 / 8) := by
    rw [← log_le_iff_le_exp (hZ 1)]
    simp only [f, hz, log_one, q] at hf
    linarith
  simpa only [Z, w, one_mul, y, μ] using h

theorem iidTotal (N : ℕ) (p : Ω → ℝ) (hs : ∑ i, p i = 1) :
    (∑ σ : Fin N → Ω, ∏ k, p (σ k)) = 1 := by
  rw [← Fintype.prod_sum (fun (_ : Fin N) (i : Ω) => p i)]
  simp [hs]

/-- Independent identically distributed draws from a finite law. -/
theorem iidTail (N : ℕ) (p x : Ω → ℝ) (hN : 0 < N) (hp : ∀ i, 0 ≤ p i)
    (hs : ∑ i, p i = 1) (hx : ∀ i, x i ∈ Set.Icc a b) (hab : a < b) (hd : 0 < δ) :
    (∑ σ : Fin N → Ω, if δ ≤ |empSens (x ∘ σ) - ∑ i, p i * x i| then ∏ k, p (σ k) else 0) ≤
      2 * exp (-2 * N * δ^2 / (b-a)^2) := by
  let w (σ : Fin N → Ω) := ∏ k, p (σ k)
  let μ := ∑ i, p i * x i
  let d (σ : Fin N → Ω) := empSens (x ∘ σ) - μ
  have hn : 0 < (N : ℝ) := by exact_mod_cast hN
  have hw (σ) : 0 ≤ w σ := prod_nonneg fun _ _ => hp _
  have hm (s : ℝ) : (∑ σ, w σ * exp (s * N * d σ)) ≤ exp (N * (s^2 * (b-a)^2 / 8)) := by
    have he (σ : Fin N → Ω) : s * N * d σ = ∑ k, s * (x (σ k) - μ) := by
      rw [← mul_sum, sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
      dsimp [d, empSens]
      field_simp
    simp_rw [he, exp_sum, w, ← prod_mul_distrib]
    rw [← Fintype.prod_sum (fun (_ : Fin N) (i : Ω) => p i * exp (s * (x i - μ))),
      prod_const, card_univ, Fintype.card_fin, exp_nat_mul]
    exact pow_le_pow_left₀ (sum_nonneg fun i _ => mul_nonneg (hp i) (exp_pos _).le)
      (hoeffding p x hp hs hx s) N
  let t := 4 * δ / (b-a)^2
  have hb := sub_pos.mpr hab
  have ht : 0 < t := by unfold t; positivity
  have h := add_le_add (hm t) (hm (-t))
  rw [neg_sq, ← two_mul, ← sum_add_distrib] at h
  rw [← mul_le_mul_iff_left₀ (exp_pos (t * N * δ)), sum_mul, mul_assoc (2 : ℝ), ← exp_add,
    show -2 * N * δ^2 / (b-a)^2 + t * N * δ = N * (t^2 * (b-a)^2 / 8) by
      unfold t; field_simp; ring]
  refine le_trans (sum_le_sum fun σ _ => ?_) h
  have hnw (s : ℝ) := mul_nonneg (hw σ) (exp_pos s).le
  split
  · next hσ =>
      rcases le_abs.mp hσ with hu | hl
      · exact le_add_of_le_of_nonneg (mul_le_mul_of_nonneg_left
          (exp_le_exp.mpr (mul_le_mul_of_nonneg_left hu (by positivity))) (hw σ)) (hnw _)
      · refine le_add_of_nonneg_of_le (hnw _) (mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (hw σ))
        rw [neg_mul, neg_mul, ← mul_neg]
        exact mul_le_mul_of_nonneg_left hl (by positivity)
  · rw [zero_mul]
    exact add_nonneg (hnw _) (hnw _)

/-- Heads may share the same independent draws. -/
theorem multiHeadTail [Fintype ι] (N : ℕ) (p : Ω → ℝ) (x : ι → Ω → ℝ)
    (hN : 0 < N) (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1)
    (hx : ∀ j i, x j i ∈ Set.Icc a b) (hab : a < b) (hd : 0 < δ) :
    (∑ σ : Fin N → Ω, if ∃ j, δ ≤ |empSens (x j ∘ σ) - ∑ i, p i * x j i|
      then ∏ k, p (σ k) else 0) ≤ 2 * Fintype.card ι * exp (-2 * N * δ^2 / (b-a)^2) := by
  have h := sum_le_sum (s := univ) fun j _ => iidTail N p (x j) hN hp hs (hx j) hab hd
  rw [sum_const, card_univ, nsmul_eq_mul, mul_left_comm, ← mul_assoc, sum_comm] at h
  refine le_trans (sum_le_sum fun σ _ => ?_) h
  have hw : 0 ≤ ∏ k, p (σ k) := prod_nonneg fun _ _ => hp _
  split
  · next he =>
      obtain ⟨j, hj⟩ := he
      refine le_trans ?_ (single_le_sum ?_ (mem_univ j))
      · simp [hj]
      · intro i _
        split <;> first | exact hw | exact le_rfl
  · exact sum_nonneg fun _ _ => by split <;> first | exact hw | exact le_rfl

end Concentration

section Allocations
variable {ι : Type} {s a : ι → ℝ} {g : ι → ℕ → ℝ}
  {x z : ι → ℕ} {l u B b : ℕ} {c δ η p : ℝ}

/-- Upper confidence sensitivity from an absolute error radius. -/
def ucbSens (a : ι → ℝ) (δ : ℝ) (i : ι) := a i + δ

theorem ucbSensBounds69 (he : ∀ i, |a i - s i| ≤ δ) (i : ι) :
    s i ≤ ucbSens a δ i ∧ ucbSens a δ i ≤ s i + 2 * δ := by
  unfold ucbSens
  constructor <;> linarith [abs_le.mp (he i)]

/-- Common inverse-power residual for a positive budget floor. -/
def power69 (p : ℝ) (_ : ι) (n : ℕ) := 1 / (n : ℝ) ^ p

theorem powerDiminishing69 (hl : 0 < l) (hp : 0 < p) (ha : ∀ i, 0 ≤ a i) (i : ι) :
    Diminishing l u (fun n => a i * power69 p i n) := by
  simpa [power69, div_eq_mul_inv] using powerDiscrete (u := u) hl hp (ha i)

variable [Fintype ι]

/-- Sensitivity-weighted residual under an integer allocation. -/
def risk69 (s : ι → ℝ) (g : ι → ℕ → ℝ) (x : ι → ℕ) := ∑ i, s i * g i (x i)

/-- Discrete price certificate of Module 68 including box and total budget constraints. -/
def KKT69 (a : ι → ℝ) (g : ι → ℕ → ℝ) (z : ι → ℕ) (l u B : ℕ) (c : ℝ) : Prop :=
  (∀ i, Diminishing l u (fun n => a i * g i n)) ∧
  (∀ i, z i ∈ Set.Icc l u) ∧ (∑ i, z i) = B ∧
  (∀ i, z i < u → gain (fun n => a i * g i n) (z i) ≤ c) ∧
  (∀ i, l < z i → c ≤ gain (fun n => a i * g i n) (z i - 1))

theorem affineKKT69 {m M d D : ℝ} (he : ∀ i, m * s i - d ≤ a i ∧ a i ≤ M * s i + D)
    (hg : ∀ i n, n ∈ Set.Icc l u → 0 ≤ g i n) (hk : KKT69 a g z l u B c)
    (hx : ∀ i, x i ∈ Set.Icc l u) (hs : ∑ i, x i ≤ B) :
    m * risk69 s g z - d * (∑ i, g i (z i)) ≤ M * risk69 s g x + D * ∑ i, g i (x i) := by
  obtain ⟨hd, hz, hzB, buy, sell⟩ := hk
  have t : risk69 a g z ≤ risk69 a g x :=
    integerKKT (e := fun i n => a i * g i n) hd hz hx hzB hs buy sell
  refine le_trans ?_ (t.trans ?_)
  · simpa [risk69, sub_mul, sum_sub_distrib, mul_assoc, ← mul_sum] using
      sum_le_sum (s := univ) fun i _ => mul_le_mul_of_nonneg_right (he i).1 (hg i _ (hz i))
  · simpa [risk69, add_mul, sum_add_distrib, mul_assoc, ← mul_sum] using
      sum_le_sum (s := univ) fun i _ => mul_le_mul_of_nonneg_right (he i).2 (hg i _ (hx i))

theorem calibratedKKTAdditive69 (he : ∀ i, |a i - s i| ≤ δ)
    (hg : ∀ i n, n ∈ Set.Icc l u → 0 ≤ g i n) (hk : KKT69 a g z l u B c)
    (hx : ∀ i, x i ∈ Set.Icc l u) (hs : ∑ i, x i ≤ B) :
    risk69 s g z ≤ risk69 s g x + δ * (∑ i, g i (x i)) + δ * ∑ i, g i (z i) := by
  have h (i) : 1 * s i - δ ≤ a i ∧ a i ≤ 1 * s i + δ := by
    constructor <;> linarith [abs_le.mp (he i)]
  simpa [sub_le_iff_le_add] using affineKKT69 h hg hk hx hs

theorem ucbKKTRegret69 (he : ∀ i, |a i - s i| ≤ δ)
    (hg : ∀ i n, n ∈ Set.Icc l u → 0 ≤ g i n) (hk : KKT69 (ucbSens a δ) g z l u B c)
    (hx : ∀ i, x i ∈ Set.Icc l u) (hs : ∑ i, x i ≤ B) :
    risk69 s g z ≤ risk69 s g x + 2 * δ * ∑ i, g i (x i) := by
  have h (i) : 1 * s i - 0 ≤ ucbSens a δ i ∧ ucbSens a δ i ≤ 1 * s i + 2 * δ := by
    simpa using ucbSensBounds69 he i
  simpa using affineKKT69 h hg hk hx hs

theorem calibratedKKTMult69 (he : ∀ i, |a i - s i| ≤ η * s i)
    (hη₀ : 0 ≤ η) (hη : η < 1) (hs₀ : ∀ i, 0 ≤ s i)
    (hg : ∀ i n, n ∈ Set.Icc l u → 0 ≤ g i n) (hk : KKT69 a g z l u B c)
    (hx : ∀ i, x i ∈ Set.Icc l u) (hs : ∑ i, x i ≤ B) :
    risk69 s g z ≤ (1 + η) / (1 - η) * risk69 s g x := by
  have h (i) : (1 - η) * s i - 0 ≤ a i ∧ a i ≤ (1 + η) * s i + 0 := by
    have hi := he i
    rcases (mul_nonneg hη₀ (hs₀ i)).eq_or_lt with hz | hp
    · rw [← hz, abs_nonpos_iff, sub_eq_zero] at hi
      constructor <;> linarith
    · constructor <;> linarith [abs_le.mp hi]
  rw [div_mul_eq_mul_div, le_div_iff₀' (sub_pos.mpr hη)]
  simpa using affineKKT69 h hg hk hx hs

theorem calibratedBeatsUniform69 (he : ∀ i, |a i - s i| ≤ δ)
    (hg : ∀ i n, n ∈ Set.Icc l u → 0 ≤ g i n) (hk : KKT69 a g z l u (∑ _ : ι, b) c)
    (hx : ∀ i, x i ∈ Set.Icc l u) (hs : ∑ i, x i ≤ ∑ _ : ι, b)
    (gap : risk69 s g x + δ * (∑ i, g i (x i)) + δ * (∑ i, g i (z i)) < risk69 s g (fun _ => b)) :
    risk69 s g z < risk69 s g (fun _ => b) :=
  (calibratedKKTAdditive69 he hg hk hx hs).trans_lt gap

theorem calibratedMultBeatsUniform69 (he : ∀ i, |a i - s i| ≤ η * s i)
    (hη₀ : 0 ≤ η) (hη : η < 1) (hs₀ : ∀ i, 0 ≤ s i)
    (hg : ∀ i n, n ∈ Set.Icc l u → 0 ≤ g i n) (hk : KKT69 a g z l u (∑ _ : ι, b) c)
    (hx : ∀ i, x i ∈ Set.Icc l u) (hs : ∑ i, x i ≤ ∑ _ : ι, b)
    (gap : (1 + η) / (1 - η) * risk69 s g x < risk69 s g (fun _ => b)) :
    risk69 s g z < risk69 s g (fun _ => b) :=
  (calibratedKKTMult69 he hη₀ hη hs₀ hg hk hx hs).trans_lt gap

theorem zeroStarvationRanking69 {f : ℕ → ℝ} (he : ∀ i, |a i - s i| ≤ δ)
    (hk : KKT69 a (fun _ => f) z l u B c) (hf : ∀ n, l ≤ n → n < u → 0 < gain f n)
    {i j : ι} (gap : s j + 2 * δ < s i) : z j ≤ z i := by
  by_contra! h
  obtain ⟨hd, hz, _, buy, sell⟩ := hk
  have hl := (hz i).1
  have hu := (hz j).2
  have e := (buy i (h.trans_le hu)).trans ((sell j (hl.trans_lt h)).trans
    (hd j (z i) (z j - 1) hl (by omega) (by omega)).2)
  have lt := mul_lt_mul_of_pos_right (show a j < a i by
    linarith [abs_le.mp (he i), abs_le.mp (he j)]) (hf _ hl (h.trans_le hu))
  exact lt.not_ge (by simpa only [gain, mul_sub] using e)

theorem zeroStarvationPower69 (he : ∀ i, |a i - s i| ≤ δ)
    (hk : KKT69 a (power69 p) z l u B c) (hl : 0 < l) (hp : 0 < p)
    {i j : ι} (gap : s j + 2 * δ < s i) : z j ≤ z i := by
  refine zeroStarvationRanking69 (f := fun n => 1 / (n : ℝ) ^ p) he hk ?_ gap
  intro n hn _
  have h : 0 < (n : ℝ) := by exact_mod_cast hl.trans_le hn
  exact sub_pos.mpr (one_div_lt_one_div_of_lt (rpow_pos_of_pos h p)
    (rpow_lt_rpow h.le (by exact_mod_cast Nat.lt_succ_self n) hp))

private theorem scaledPower69 {i j : ι} (hne : i ≠ j) {q : ℝ} (hq : 0 < q) :
    ∃ (s a : ι → ℝ) (z : ι → ℕ), (∀ h, 0 < s h) ∧ (∀ h, |a h - s h| = q / 4) ∧
      KKT69 a (power69 1) z 1 3 (∑ _ : ι, 2) q ∧ s j + 2 * (q / 4) < s i ∧
      z j = 1 ∧ z i = 3 ∧ 0 < risk69 s (power69 1) z ∧
      risk69 s (power69 1) z < risk69 s (power69 1) (fun _ => 2) ∧
      risk69 s (power69 1) (fun _ => 2) ≤ Fintype.card ι * (4 * q) := by
  classical
  let s : ι → ℝ := fun h => if h = i then 8 * q else if h = j then q else 3 * q
  let a := fun h => s h + q / 4
  have hp (h) : 0 < s h := by unfold s; split_ifs <;> positivity
  have hi : s i = 8 * q := by simp [s]
  have hj : s j = q := by simp [s, hne.symm]
  obtain ⟨z, zi, zj, rest, hz, hb, better⟩ := swapStrict
    (fun h n => s h * power69 1 h n) (fun _ => 2) (l := 1) (u := 3)
    (fun _ => by decide) hne (by decide) (by decide) (by norm_num [gain, hi, hj, power69]; linarith)
  have pos (h) : 0 < s h * power69 1 h (z h) := by
    have hn := (hz h).1
    exact mul_pos (hp h) (one_div_pos.mpr (rpow_pos_of_pos (by exact_mod_cast hn) _))
  refine ⟨s, a, z, hp, fun h => by simp [a, abs_of_pos (show 0 < q / 4 by positivity)],
    ⟨?_, hz, hb, ?_, ?_⟩, by linarith, zj, zi, sum_pos (fun h _ => pos h) ⟨i, mem_univ i⟩, better, ?_⟩
  · exact powerDiminishing69 (by decide) zero_lt_one fun h => by unfold a; have := hp h; positivity
  · intro h
    by_cases e : h = i
    · norm_num [e, zi]
    by_cases d : h = j
    · norm_num [d, zj, gain, a, hj, power69]; linarith
    norm_num [rest h e d, gain, a, s, e, d, power69]; linarith
  · intro h
    by_cases e : h = i
    · norm_num [e, zi, gain, a, hi, power69]; linarith
    by_cases d : h = j
    · norm_num [d, zj]
    norm_num [rest h e d, gain, a, s, e, d, power69]; linarith
  · apply le_trans (b := ∑ _ : ι, 4 * q)
    · apply sum_le_sum
      intro h _
      norm_num [power69, s]
      split_ifs <;> linarith
    · simp [nsmul_eq_mul]

/-- Strict ranking and improvement at equal budget. The proof uses a 3/1/2 schedule. -/
theorem calibratedUniformWitness69 {i j : ι} (hne : i ≠ j) :
    ∃ (s a : ι → ℝ) (z : ι → ℕ), (∀ h, 0 < s h) ∧ (∀ h, |a h - s h| = 1 / 4) ∧
      KKT69 a (power69 1) z 1 3 (∑ _ : ι, 2) 1 ∧ s j + 2 * (1 / 4) < s i ∧ z j < z i ∧
      0 < risk69 s (power69 1) z ∧ risk69 s (power69 1) z < risk69 s (power69 1) (fun _ => 2) := by
  obtain ⟨s,a,z,hp,he,hk,hg,hj,hi,pos,lt,_⟩ := scaledPower69 hne zero_lt_one
  exact ⟨s,a,z,hp,he,hk,hg,by omega,pos,lt⟩

end Allocations

open Chord.V67 Chord.V70 NativeMTPKernel PromptSubcircuitAndMTP

section Masks
variable {ι : Type} [DecidableEq ι] {G A B : Finset ι} {k : ℕ} {s a : ι → ℝ} {δ : ℝ}

/-- The selected set contains k of the highest scores in G, allowing ties. -/
def Top69 (G B : Finset ι) (k : ℕ) (a : ι → ℝ) : Prop :=
  B ⊆ G ∧ B.card = k ∧ ∀ i ∈ B, ∀ j ∈ G \ B, a j ≤ a i

theorem calibratedTopKRegret69 (ha : A ⊆ G) (hc : A.card = k) (hb : Top69 G B k a)
    (hd : 0 ≤ δ) (he : ∀ i, |a i - s i| ≤ δ) :
    (∑ i ∈ A, s i) - ∑ i ∈ B, s i ≤ 2 * ((A \ B).card : ℝ) * δ ∧
    2 * ((A \ B).card : ℝ) * δ ≤ 2 * k * δ := by
  let e := equivOfCardEq (card_sdiff_comm (hc.trans hb.2.1.symm))
  constructor
  · have h (i : ↥(A \ B)) (_ : i ∈ univ) : s i ≤ s (e i) + 2 * δ := by
      obtain ⟨hi, hn⟩ := mem_sdiff.mp i.property
      have t := hb.2.2 _ (mem_sdiff.mp (e i).property).1 _ (mem_sdiff.mpr ⟨ha hi, hn⟩)
      linarith [(abs_le.mp (he i)).1, (abs_le.mp (he (e i))).2]
    have m := sum_le_sum h
    rw [sum_add_distrib, e.sum_comp (fun j => s j), sum_coe_sort, sum_coe_sort,
      sum_const, card_univ, Fintype.card_coe, nsmul_eq_mul] at m
    rw [← sum_sdiff_sub_sum_sdiff]
    linarith
  · have h : ((A \ B).card : ℝ) ≤ k := by exact_mod_cast (card_le_card sdiff_subset).trans_eq hc
    gcongr

theorem calibratedTopKExact69 (ha : A ⊆ G) (hc : A.card = k) (hb : Top69 G B k a)
    (he : ∀ i, |a i - s i| ≤ δ) (gap : ∀ i ∈ A, ∀ j ∈ G \ A, s j + 2 * δ < s i) :
    B = A := by
  by_contra ne
  obtain ⟨i, hi⟩ := sdiff_nonempty.mpr (show ¬ A ⊆ B from
    fun h => ne (eq_of_subset_of_card_le h (hb.2.1.trans hc.symm).le).symm)
  obtain ⟨j, hj⟩ := sdiff_nonempty.mpr (show ¬ B ⊆ A from
    fun h => ne (eq_of_subset_of_card_le h (hc.trans hb.2.1.symm).le))
  obtain ⟨ia, ib⟩ := mem_sdiff.mp hi
  obtain ⟨jb, ja⟩ := mem_sdiff.mp hj
  linarith [gap i ia j (mem_sdiff.mpr ⟨hb.1 jb, ja⟩),
    hb.2.2 j jb i (mem_sdiff.mpr ⟨ha ia, ib⟩), (abs_le.mp (he i)).1, (abs_le.mp (he j)).2]

theorem isoPayloadCalibrated69 (k : ℕ) {h m l : ℕ} (bal : h + 2 * l = 3 * m) :
    k * h + 2 * k * l = 3 * k * m := by
  calc
    _ = k * (h + 2 * l) := by ring
    _ = _ := by rw [bal]; ring

/-- Reference and perturbed scores, with a certified opened set for the latter. -/
structure Key69 (n : ℕ) where
  /-- Reference scores. -/
  x : RVec n
  /-- Perturbed scores. -/
  y : RVec n
  /-- Opened tokens. -/
  O : Finset (Fin n)
  /-- Coordinate error radius. -/
  r : ℝ
  /-- Closed to open mass ratio bound. -/
  ε : ℝ
  /-- Score error certificate. -/
  err : ∀ i, |y i - x i| ≤ r
  /-- Partition certificate. -/
  stop : Stop y O ε

/-- Realized TV after perturbation and slicing. -/
def Key69.loss {n : ℕ} (q : Key69 n) := tv (softmaxVec q.x) (sliced q.O q.y)

/-- Per-head TV upper bound from Module 68. -/
def Key69.cap {n : ℕ} (q : Key69 n) := min (tanh (q.r / 2)) (q.r / 2) + τ q.ε


/-- Use hi on B and lo elsewhere. There is no group restriction here. -/
def pick69 {n : ℕ} (lo hi : ι → Key69 n) (B : Finset ι) (i : ι) :=
  if i ∈ B then hi i else lo i

variable [Fintype ι] {n : ℕ} {lo hi : ι → Key69 n}

/-- Sum of realized per-head TV discrepancies. -/
def loss69 (lo hi : ι → Key69 n) (B : Finset ι) := ∑ i, (pick69 lo hi B i).loss

/-- A comparison on a group G of 3k heads. The true upgrade benefit is the TV saved
against the same reference scores. Both masks are subsets of G, so outside G both use lo. -/
def Mixed69 (G A B : Finset ι) (k : ℕ) (s a : ι → ℝ) (lo hi : ι → Key69 n) : Prop :=
  G.card = 3 * k ∧ A ⊆ G ∧ A.card = k ∧ Top69 G B k a ∧
  ∀ i ∈ G, (lo i).x = (hi i).x ∧ s i = (lo i).loss - (hi i).loss

theorem calibratedQuantTailTV69 (hn : 0 < n) (hm : Mixed69 G A B k s a lo hi)
    (hd : 0 ≤ δ) (he : ∀ i, |a i - s i| ≤ δ) :
    let q := pick69 lo hi B
    (∀ i, (q i).loss ≤ tv (softmaxVec (q i).x) (softmaxVec (q i).y) + τ (q i).ε ∧
      (q i).loss ≤ (q i).cap) ∧
    B.card * 16 + (G \ B).card * 4 = G.card * 8 ∧
    loss69 lo hi B ≤ loss69 lo hi A + 2 * k * δ := by
  intro q
  obtain ⟨hg, ha, hc, hb, hq⟩ := hm
  refine ⟨fun i => jointQuantTailTV68 hn (q i).err (q i).stop.pos
    (q i).stop.lower (q i).stop.upper (q i).stop.ratio, ?_, ?_⟩
  · rw [card_sdiff_of_subset hb.1, hg, hb.2.1, show 3 * k - k = 2 * k by omega]
    exact isoPayloadCalibrated69 k (by decide)
  · have e (D : Finset ι) (hD : D ⊆ G) :
        loss69 lo hi D = (∑ i, (lo i).loss) - ∑ i ∈ D, s i := by
      rw [← univ_inter D, ← sum_ite_mem, ← sum_sub_distrib, univ_inter]
      refine sum_congr rfl fun i _ => ?_
      by_cases h : i ∈ D
      · simp [pick69, h, (hq i (hD h)).2]
      · simp [pick69, h]
    rw [e B hb.1, e A ha]
    obtain ⟨u, v⟩ := calibratedTopKRegret69 ha hc hb hd he
    linarith

end Masks

variable {H : HubSpec}

/-- Change the terminal bias while preserving the erased program and read bank routing. -/
def perturbBiasModel (T : HubModel H) (Δ : RVec H.vocab) : HubModel H :=
  ⟨{ T.net with bias := T.net.bias + Δ }, T.shape, T.ok, T.bankRouting⟩

theorem perturbBiasLogits (T : HubModel H) (Δ : RVec H.vocab) (c : Context H.vocab) (t : ℕ) :
    evalLogits (perturbBiasModel T Δ).net c t = evalLogits T.net c t + Δ := by
  have e (j : ℕ) : evalRails (perturbBiasModel T Δ).net c j = evalRails T.net c j := by
    induction j with
    | zero => rfl
    | succ j ih => rw [evalRails, evalRails, ih]; rfl
  unfold evalLogits evalHidden
  rw [e, add_assoc]
  rfl

/-- The vocabulary of a ready executable model is inhabited. -/
theorem vocabPos69 (T : HubModel H) : 0 < H.vocab :=
  (readyChunkBounds T.ok).1.trans (readyChunkBounds T.ok).2

/-- Pairwise bound on changes in terminal logit differences. -/
def Osc69 (T S : HubModel H) (c : Context H.vocab) (t : ℕ) (r : ℝ) : Prop :=
  let z := evalLogits T.net c t
  let y := evalLogits S.net c t
  ∀ i j, (y j - z j) - (y i - z i) ≤ r

/-- Exact next-token guarantees. Greedy survival requires the stated margin. -/
def Output69 (T S : HubModel H) (c : Context H.vocab) (t : ℕ) (R : ℝ) : Prop :=
  let z := evalLogits T.net c t
  let y := evalLogits S.net c t
  let w := greedyArgmax (vocabPos69 T) z
  let p := semantics T.net c t
  let q := semantics S.net c t
  ((∀ j, j ≠ w → z j + R < z w) → w = greedyArgmax (vocabPos69 T) y) ∧
  √(klSoftmax z y / 2) ≤ R / 4 ∧ tv p q ≤ R / 4 ∧
  ∀ r : RVec H.vocab, (∀ i, r i ∈ Set.Icc 0 1) →
    |∑ i, r i * p i - ∑ i, r i * q i| ≤ R / 4

theorem terminal69 {T S : HubModel H} {c : Context H.vocab} {t : ℕ} {r R : ℝ}
    (h : Osc69 T S c t r) (hr : r ≤ R) : Output69 T S c t R := by
  unfold Output69
  intro z y w p q
  have b (i j) : (y j - z j) - (y i - z i) ≤ R := (h i j).trans hr
  have hv := vocabPos69 T
  obtain ⟨_, _, ht, hk, _⟩ := probAccuracyGap hv z y 0 R b (fun _ => ⟨le_rfl, zero_le_one⟩)
  exact ⟨exactGreedyEquiv hv z y R b, hk, ht.trans hk,
    fun f hf => (probAccuracyGap hv z y f R b hf).1.trans (ht.trans hk)⟩

private theorem headRowCertify69 {P : AttentionHubProfile H} {N b : ℕ}
    (a : HeadRow68 P N b) (hn : 0 < N) :
    a.Report ∧ ∀ α β : ℝ, 0 ≤ α → 0 ≤ β →
      α * a.outErr + β * a.jointErr ≤ a.fee68 α β := by
  obtain ⟨C, R, D, B, m, p, l, run, _, bin, hl, hp, roots, cap⟩ := a.run
  have hv := (norm_nonneg _).trans (a.vals ⟨0, hn⟩)
  have hw : a.F.card ≤ a.W := HorizonParity.slots66 run bin hl hp roots cap
  have ht : tv (softmaxVec (WideCellVarianceCert.denseX a.s.r)) (law a.w) ≤ τ a.ε :=
    a.fits.tvBound
  have ho : a.outErr ≤ 2 * τ a.ε * a.V := a.fits.output a.v a.vals hv
  have hs : Stop (WideCellVarianceCert.denseX a.s.r) a.A a.ε :=
    ⟨_, _, a.pos, a.lower, (rowTail68 a.s a.sub a.cov).1, a.test⟩
  have hq : QuantReport68 a.s a.F a.A a.k a.η a.ε := by
    unfold QuantReport68
    intro q x y tq
    have h : ∀ i, |y i - x i| ≤ tq := by
      intro i
      simpa [y, x, WideCellVarianceCert.denseX, WideCellVarianceCert.raw,
        dot, vec68, EuclideanSpace.inner_eq_star_dotProduct, dotProduct,
        mul_comm, tq, q] using quantScorePerturb68 q (a.keys i)
    refine ⟨?_, fun u hu => rowMoment68 a.s (a.sub hu), rowTail68 a.s a.sub a.cov,
      quantKLBound68 hn h, (jointQuantTailTV68 hn h a.pos a.lower (rowTail68 a.s a.sub a.cov).1 a.test).2⟩
    intro u hu
    obtain ⟨_, hvu, heu, _⟩ := a.s.r.cert u (a.sub hu)
    rw [a.slack u hu, HorizonParity.policyLedger66]
    simpa using WideCellVarianceCert.massScoreZeroSlack
      (m := AdaptiveRetrieval.meanLogit (WideCellVarianceCert.raw a.s.r.a) u) hvu heu
  exact ⟨⟨hw, ht, ho, fun i hi => singletons hs i hi, hq⟩, fun _ _ ha hb =>
    add_le_add (mul_le_mul_of_nonneg_left ho ha) (mul_le_mul_of_nonneg_left hq.2.2.2.2 hb)⟩

/-- Terminal certificates at one radius on the two executable models. -/
def AtRadius69 (P : AttentionHubProfile H) (T S : HubModel H) (c : Context H.vocab)
    (t : ℕ) (R : ℝ) : Prop :=
  Osc69 T S c t R ∧ Output69 T S c t R ∧
  ∀ θ : ℝ, 0 < θ → Decoding P.vocab_pos (evalLogits T.net c t) (evalLogits S.net c t) R θ

/-- Per-read charges on the source path of the given model pair. -/
def ReadBound69 (P : AttentionHubProfile H) (T S : HubModel H) (c : Context H.vocab)
    (t : ℕ) (e : HeadIdx H P → ℝ) (r : Fin (nt H) → ℝ) : Prop :=
  ∀ l : Fin (nt H), ∀ i j,
    let z := path68 T S c t
    (z (l.val+1) j - z (l.val+1) i) - (z l.val j - z l.val i) ≤
      (∑ q, e (l,q)) + r l

section Execution
variable {P : AttentionHubProfile H} {T S : HubModel H} {c : Context H.vocab} {t : ℕ}
  {r : Fin (nt H) → ℝ} {f : HeadIdx H P → ℝ} {e : HeadIdx H P → ℕ → ℝ}
  {z : HeadIdx H P → ℕ} {a : ∀ h, HeadRow68 P (t+1) (z h)} {α β : HeadIdx H P → ℝ}

private theorem readOsc69 (h : ReadBound69 P T S c t f r) :
    AtRadius69 P T S c t ((∑ i, f i) + ∑ l, r l) := by
  have bound := decode68 P T.ok (path68 T S c t) f r h
  have h0 : path68 T S c t 0 = evalLogits T.net c t := by simp [path68]
  have hLast : path68 T S c t (nt H) = evalLogits S.net c t := by
    have aux (f : Op → ℕ) (xs : List Op) (j : ℕ) :
        ParetoHub.tally f (xs.take j) ≤ ParetoHub.tally f xs := by
      induction xs generalizing j with
      | nil => simp
      | cons hd' tl ih =>
        cases j with
        | zero => exact Nat.zero_le _
        | succ j => exact Nat.add_le_add_left (ih j) _
    have htake (j : ℕ) : nt { H with ops := H.ops.take j } ≤ nt H := aux _ H.ops j
    obtain ⟨he, hs⟩ := EX06 T.net S.net c t
    simp only [path68, ite_eq_right P.nt_pos.ne', ite_eq_left (htake _), ite_true, ← hs, ← he]
  rw [h0, hLast] at bound
  exact ⟨bound.1, terminal69 bound.1 le_rfl, bound.2⟩

private theorem charges69 (hc : Coupled68 P T S c t e z a α β r) :
    ReadBound69 P T S c t (fun h => e h (z h)) r := by
  intro l i j
  refine (hc.2 l i j).trans (add_le_add (sum_le_sum fun q _ => ?_) le_rfl)
  obtain ⟨ha, hb, hfe⟩ := hc.1 (l,q)
  exact ((headRowCertify69 (a (l,q)) (Nat.succ_pos t)).2 _ _ ha hb).trans hfe

theorem coupledOsc69 (hc : Coupled68 P T S c t e z a α β r) :
    let R := (∑ h, e h (z h)) + ∑ l, r l
    (∀ h, (a h).Report) ∧
    evalLogits S.net c t = evalLogits T.net c t + total T.net S.net c t ∧
    Osc69 T S c t R ∧ Output69 T S c t R ∧
    ∀ θ : ℝ, 0 < θ → Decoding P.vocab_pos (evalLogits T.net c t) (evalLogits S.net c t) R θ :=
  ⟨fun h => (headRowCertify69 (a h) (Nat.succ_pos t)).1,
    (EX06 T.net S.net c t).1, readOsc69 (charges69 hc)⟩

/-- Charge each read by the realized TV losses of the selected precision mask. -/
def MixedCoupled69 (P : AttentionHubProfile H) (T S : HubModel H) (c : Context H.vocab)
    (t : ℕ) {n : ℕ} (lo hi : HeadIdx H P → Key69 n) (B : Finset (HeadIdx H P))
    (r : Fin (nt H) → ℝ) : Prop :=
  ReadBound69 P T S c t (fun h => (pick69 lo hi B h).loss) r

theorem mixedCoupledOsc69 {n : ℕ} {lo hi : HeadIdx H P → Key69 n} {B : Finset (HeadIdx H P)}
    (hc : MixedCoupled69 P T S c t lo hi B r) :
    evalLogits S.net c t = evalLogits T.net c t + total T.net S.net c t ∧
    AtRadius69 P T S c t (loss69 lo hi B + ∑ l, r l) :=
  ⟨(EX06 T.net S.net c t).1, readOsc69 hc⟩

-- Charge only the proved comparator gap once to reapply the same read telescope.
private theorem larger69 {R : ℝ} (h : ReadBound69 P T S c t f r) (le : ∑ i, f i ≤ R) :
    AtRadius69 P T S c t (R + ∑ l, r l) := by
  let i : Fin (nt H) := ⟨0, P.nt_pos⟩
  let r' := fun l => r l + if l = i then R - ∑ h, f h else 0
  have h' : ReadBound69 P T S c t f r' := by
    intro l j k
    exact (h l j k).trans (add_le_add le_rfl (le_add_of_nonneg_right
      (ite_nonneg (sub_nonneg.mpr le) le_rfl)))
  have eq : (∑ h, f h) + ∑ l, r' l = R + ∑ l, r l := by
    simp [r', sum_add_distrib]
    ring
  rw [← eq]
  exact readOsc69 h'

end Execution

/-- Module #68 budget optimality and decoding for a ready hub given a supplied profile. -/
theorem universalBudgetLaw68 (H : HubSpec) (_ok : ready H = true) (P : AttentionHubProfile H) :
    BudgetLaw68 P := by
  intro lo hi B p e x hx
  obtain ⟨hd, box, sx, buy, sell⟩ := hx
  have opt (y : HeadIdx H P → ℕ) (hy : ∀ i, y i ∈ Set.Icc lo hi) (sy : ∑ i, y i ≤ B) :=
    integerKKT hd box hy sx sy buy sell
  refine ⟨opt, ?_⟩
  intro T S c t a
  have cert (h) := headRowCertify69 (a h) (Nat.succ_pos t)
  refine ⟨fun h => (cert h).1, ?_⟩
  intro α β r hc ρ R
  obtain ⟨_, he, osc, _, dec⟩ := coupledOsc69 hc
  refine ⟨he, ?_, dec, fun y hy sy => add_le_add (opt y hy sy) le_rfl⟩
  intro i j
  have h := osc i j
  rw [he] at h
  simpa only [Pi.add_apply, add_sub_cancel_left] using h

/-- Both radii use the same executable pair and the same summed residual. -/
def Compared69 (P : AttentionHubProfile H) (T S : HubModel H) (c : Context H.vocab)
    (t : ℕ) (r : Fin (nt H) → ℝ) (u v : ℝ) : Prop :=
  u ≤ v ∧ evalLogits S.net c t = evalLogits T.net c t + total T.net S.net c t ∧
  AtRadius69 P T S c t (u + ∑ l, r l) ∧ AtRadius69 P T S c t (v + ∑ l, r l)

open RoPEEnvelopeAndTiltCert in
/-- Slow-plane retention and exact slot accounting for the supplied spectrum. -/
def ProfileBand69 (P : AttentionHubProfile H) : Prop :=
  ∀ span θ : ℝ, 0 < θ →
    let S := slowPlanes P.ω span θ
    (∀ j, P.ω j = 0 → j ∈ S) ∧
    ((∀ j, P.ω j = 0) → S = univ ∧ ∀ k, lowSlotsMask S k true = 0) ∧
    (∀ k, S = ∅ → lowSlotsMask S k true = 0) ∧
    ∀ k, S.Nonempty → S ≠ univ → 2 ≤ k →
      let m := (k+1)/2
      let b := lowSlotsMask S k true
      b = 1 ∧ b ≤ k - m ∧ m + b + (k - m - b) = k

open RoPEEnvelopeAndTiltCert in
theorem profileBand69 (P : AttentionHubProfile H) : ProfileBand69 P := by
  intro span θ ht S
  obtain ⟨hz, ha⟩ := slowPlanesPartialRoPE P.ω span ht
  refine ⟨hz, ha, fun k e => ?_, fun k hn hu hk => ?_⟩
  · rw [e]
    exact ite_eq_right fun h => Finset.not_nonempty_empty h.1
  · have h := lowSlotsMaskBudgetPartition S k hn hu hk
    exact ⟨h.1, h.2.1, h.2.2.1⟩

open RoPEEnvelopeAndTiltCert in
/-- Per-head slow-band slot partition and summed budget conservation for an allocation `z`. -/
def ScheduleBand69 (P : AttentionHubProfile H) (z : HeadIdx H P → ℕ) : Prop :=
  ∀ span θ : ℝ, 0 < θ →
    let S := slowPlanes P.ω span θ
    let mid := fun i : HeadIdx H P => (z i + 1) / 2
    let low := fun i : HeadIdx H P => lowSlotsMask S (z i) true
    let rest := fun i : HeadIdx H P => z i - mid i - low i
    (∀ i, low i ≤ z i - mid i ∧ mid i + low i + rest i = z i) ∧
    (∀ i, z i = 0 → mid i = 0 ∧ low i = 0 ∧ rest i = 0) ∧
    (∀ i, z i = 1 → mid i = 1 ∧ low i = 0 ∧ rest i = 0) ∧
    (∀ i, 2 ≤ z i →
      (S.Nonempty → S ≠ univ → low i = 1) ∧
      ((∃ j, P.ω j = 0) → S ≠ univ → low i = 1) ∧
      (((∀ j, P.ω j = 0) ∨ S = univ ∨ S = ∅) → low i = 0)) ∧
    ((∑ i : HeadIdx H P, (mid i + low i + rest i)) = ∑ i : HeadIdx H P, z i) ∧
    ((∑ i : HeadIdx H P, mid i) + (∑ i : HeadIdx H P, low i) + (∑ i : HeadIdx H P, rest i) =
      ∑ i : HeadIdx H P, z i) ∧
    (S.Nonempty → S ≠ univ →
      (∑ i : HeadIdx H P, low i) = (univ.filter fun i : HeadIdx H P => 2 ≤ z i).card) ∧
    (((∀ j, P.ω j = 0) ∨ S = univ ∨ S = ∅) → (∑ i : HeadIdx H P, low i) = 0)

open RoPEEnvelopeAndTiltCert in
theorem scheduleBand69 (P : AttentionHubProfile H) (z : HeadIdx H P → ℕ) :
    ScheduleBand69 P z := by
  intro span θ ht S mid low rest
  obtain ⟨hz, ha, he, hm⟩ := profileBand69 P span θ ht
  have hlt2 (i) (h : ¬ 2 ≤ z i) : low i = 0 :=
    ite_eq_right fun hc => h hc.2.2.1
  have hle1 (i) : low i ≤ 1 := by
    unfold low lowSlotsMask
    split_ifs <;> omega
  have hpart (i) : low i ≤ z i - mid i ∧ mid i + low i + rest i = z i := by
    by_cases h2 : 2 ≤ z i
    · have := hle1 i
      dsimp only [mid, rest]
      omega
    · have hl0 := hlt2 i h2
      dsimp only [mid, rest]
      omega
  have hdeg (i) (h : (∀ j, P.ω j = 0) ∨ S = univ ∨ S = ∅) : low i = 0 := by
    rcases h with hall | hu | hem
    · exact (ha hall).2 (z i)
    · simp only [low, hu]
      exact ite_eq_right fun hc => hc.2.1 rfl
    · exact he (z i) hem
  refine ⟨hpart, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i h0
    have hl0 : low i = 0 := hlt2 i (by omega)
    simp [mid, rest, h0, hl0]
  · intro i h1
    have hl0 : low i = 0 := hlt2 i (by omega)
    simp [mid, rest, h1, hl0]
  · intro i h2
    exact ⟨fun hn hu => (hm (z i) hn hu h2).1,
      fun ⟨j, hj⟩ hu => (hm (z i) ⟨j, hz j hj⟩ hu h2).1, hdeg i⟩
  · exact sum_congr rfl fun i _ => (hpart i).2
  · rw [← sum_add_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => (hpart i).2
  · intro hn hu
    have hlow (i) : low i = if 2 ≤ z i then 1 else 0 := by
      by_cases h2 : 2 ≤ z i
      · rw [ite_eq_left h2]
        exact (hm (z i) hn hu h2).1
      · rw [ite_eq_right h2]
        exact hlt2 i h2
    simp_rw [hlow]
    simp [sum_boole]
  · intro h
    exact sum_eq_zero fun i _ => hdeg i h

/-- Compare the executed schedule with a scalar bound, certifying its band partition and rows. -/
def Schedule69 (P : AttentionHubProfile H) (T S : HubModel H) (c : Context H.vocab) (t : ℕ)
    (s : HeadIdx H P → ℝ) (g : HeadIdx H P → ℕ → ℝ) (z : HeadIdx H P → ℕ) (R : ℝ) : Prop :=
  ScheduleBand69 P z ∧
  ∀ (rows : ∀ h, HeadRow68 P (t+1) (z h)) α β r,
    Coupled68 P T S c t (fun h n => s h * g h n) z rows α β r →
    (∀ h, (rows h).Report) ∧ Compared69 P T S c t r (risk69 s g z) R

private theorem schedule69 {P : AttentionHubProfile H} {T S : HubModel H}
    {c : Context H.vocab} {t : ℕ} {s : HeadIdx H P → ℝ} {g : HeadIdx H P → ℕ → ℝ}
    {z : HeadIdx H P → ℕ} {R : ℝ} (le : risk69 s g z ≤ R) :
    Schedule69 P T S c t s g z R := by
  refine ⟨scheduleBand69 P z, fun rows α β r hc => ?_⟩
  obtain ⟨reports, eq, real⟩ := coupledOsc69 hc
  exact ⟨reports, le, eq, real, larger69 (charges69 hc) le⟩

/-- The program supplies the reads and P supplies the query geometry. Each calibration
comparison requires a bound on actual source increments. Only the selected schedule runs. -/
def Calibrated69 (P : AttentionHubProfile H) (s a : HeadIdx H P → ℝ) (δ : ℝ) : Prop :=
  (∀ i, |a i - s i| ≤ δ) ∧
  ∀ (T S : HubModel H) (c : Context H.vocab) (t : ℕ),
  (∀ (g : HeadIdx H P → ℕ → ℝ) (z x : HeadIdx H P → ℕ) (l u B : ℕ) (v : ℝ),
    (∀ i n, n ∈ Set.Icc l u → 0 ≤ g i n) → (∀ i, x i ∈ Set.Icc l u) → (∑ i, x i) ≤ B →
    let out := Schedule69 P T S c t s g z
    (KKT69 a g z l u B v → out (risk69 s g x + δ * (∑ i, g i (x i)) + δ * ∑ i, g i (z i))) ∧
    (KKT69 (ucbSens a δ) g z l u B v →
      (∀ i, s i ≤ ucbSens a δ i ∧ ucbSens a δ i ≤ s i + 2 * δ) ∧
      out (risk69 s g x + 2 * δ * ∑ i, g i (x i))) ∧
    (∀ η : ℝ, 0 ≤ η → η < 1 → (∀ i, 0 ≤ s i) → (∀ i, |a i - s i| ≤ η * s i) → KKT69 a g z l u B v →
      out ((1 + η) / (1 - η) * risk69 s g x))) ∧
  (∀ (z : HeadIdx H P → ℕ) (l u B : ℕ) (v p : ℝ), 0 < l → 0 < p →
    KKT69 a (power69 p) z l u B v →
    (∀ i j, s j + 2 * δ < s i → z j ≤ z i) ∧
    ∀ x : HeadIdx H P → ℕ, (∀ i, x i ∈ Set.Icc l u) → (∑ i, x i) ≤ B →
      let g := power69 (ι := HeadIdx H P) p
      Schedule69 P T S c t s g z (risk69 s g x + δ * (∑ i, g i (x i)) + δ * ∑ i, g i (z i))) ∧
  (∀ (k : ℕ) (G A B : Finset (HeadIdx H P)) (lo hi : HeadIdx H P → Key69 (t+1)),
    Mixed69 G A B k s a lo hi →
    let q := pick69 lo hi B
    (∀ i, (q i).loss ≤ tv (softmaxVec (q i).x) (softmaxVec (q i).y) + τ (q i).ε ∧
      (q i).loss ≤ (q i).cap) ∧
    B.card * 16 + (G \ B).card * 4 = G.card * 8 ∧
    ScheduleBand69 P (fun h => (q h).O.card) ∧
    ((∀ i ∈ A, ∀ j ∈ G \ A, s j + 2 * δ < s i) → B = A) ∧
    ∀ r, MixedCoupled69 P T S c t lo hi B r →
      Compared69 P T S c t r (loss69 lo hi B) (loss69 lo hi A + 2 * k * δ) ∧
      ∀ rows : ∀ h, HeadRow68 P (t+1) (q h).O.card, (∀ h, (rows h).Report) ∧
        ((∀ h, (rows h).jointErr = (q h).loss) → ReadBound69 P T S c t (fun h => (rows h).jointErr) r))

theorem evalLogitsCalibrated69 (P : AttentionHubProfile H) {s a : HeadIdx H P → ℝ} {δ : ℝ}
    (hd : 0 ≤ δ) (he : ∀ i, |a i - s i| ≤ δ) : Calibrated69 P s a δ := by
  refine ⟨he, fun T S c t => ⟨?_, ?_, ?_⟩⟩
  · intro g z x l u B v hg hx hs out
    exact ⟨fun hk => schedule69 (calibratedKKTAdditive69 he hg hk hx hs),
      fun hk => ⟨ucbSensBounds69 he, schedule69 (ucbKKTRegret69 he hg hk hx hs)⟩,
      fun _ h₀ hη hs₀ hr hk => schedule69 (calibratedKKTMult69 hr h₀ hη hs₀ hg hk hx hs)⟩
  · intro z l u B v p hl hp hk
    refine ⟨fun _ _ gap => zeroStarvationPower69 he hk hl hp gap, fun x hx hs => ?_⟩
    apply schedule69
    exact calibratedKKTAdditive69 he (fun _ _ _ => by unfold power69; positivity) hk hx hs
  · intro k G A B lo hi hm
    obtain ⟨h, b, le⟩ := calibratedQuantTailTV69 (Nat.succ_pos t) hm hd he
    refine ⟨h, b, scheduleBand69 P _, calibratedTopKExact69 hm.2.1 hm.2.2.1 hm.2.2.2.1 he, ?_⟩
    intro r hc
    obtain ⟨eq, real⟩ := mixedCoupledOsc69 hc
    refine ⟨⟨le, eq, real, larger69 hc le⟩, fun rows =>
      ⟨fun i => (headRowCertify69 (rows i) (Nat.succ_pos t)).1, ?_⟩⟩
    intro same
    simp_rw [same]
    exact hc

open scoped Classical in
/-- Probability under the finite iid product law that simultaneous calibration fails.
All heads share the sample. The guaranteed logit conclusions require read-level coupling. -/
def Sampling69 (P : AttentionHubProfile H) : Prop :=
  ∀ {Ω : Type} [Fintype Ω] (N : ℕ) (p : Ω → ℝ) (X : HeadIdx H P → Ω → ℝ) (a b δ : ℝ),
    0 < N → (∀ i, 0 ≤ p i) → (∑ i, p i) = 1 →
    (∀ h i, X h i ∈ Set.Icc a b) → a < b → 0 < δ →
    let s := fun h => ∑ i, p i * X h i
    let est := fun (σ : Fin N → Ω) h => empSens (X h ∘ σ)
    (∑ σ, if ¬ Calibrated69 P s (est σ) δ then ∏ i, p (σ i) else 0) ≤
      2 * Fintype.card (HeadIdx H P) * exp (-2 * N * δ^2 / (b-a)^2)

theorem sampling69 (P : AttentionHubProfile H) : Sampling69 P := by
  intro Ω inst N p X a b δ hN hp hs hx hab hd s est
  refine le_trans (sum_le_sum fun σ _ => ?_) (multiHeadTail N p X hN hp hs hx hab hd)
  have hw : 0 ≤ ∏ i, p (σ i) := prod_nonneg fun _ _ => hp _
  split
  · next bad =>
      split
      · exact le_rfl
      · next good =>
          exact (bad (evalLogitsCalibrated69 P hd.le fun i =>
            le_of_not_ge fun h => good ⟨i, h⟩)).elim
  · split <;> first | exact hw | exact le_rfl

/-- All calibration, slow-band schedule, and `#68` budget variables range over the actual read and
query pairs of `H`. -/
def Bridge69 (P : AttentionHubProfile H) : Prop :=
  UniversalHubCert H ∧ BudgetLaw68 P ∧ Sampling69 P ∧
    ∀ (s a : HeadIdx H P → ℝ) (δ : ℝ), 0 ≤ δ → (∀ i, |a i - s i| ≤ δ) → Calibrated69 P s a δ

theorem universalCalibrationBridge69 (H : HubSpec) (ok : ready H = true) (P : AttentionHubProfile H) :
    Bridge69 P :=
  ⟨universalHubCert69 H ok, universalBudgetLaw68 H ok P, sampling69 P,
    fun _ _ _ => evalLogitsCalibrated69 P⟩

theorem eightCalibrationBridge (H : HubSpec) (hf : H ∈ family8) (P : AttentionHubProfile H) :
    Bridge69 P :=
  universalCalibrationBridge69 H (family8_ready H hf) P

section TwoTokens
open DecodeRegimeOptimization AdaptiveRetrieval DenseAttentionBridge BridgeTailTightening
open WideCellVarianceCert RoPEEnvelopeAndTiltCert HorizonParity

private def scoredRow69 (r : ℝ) (P : AttentionHubProfile H) (hd : 0 < H.d) (b : ℕ) (hb : 0 < b) :
    HeadRow68 P 2 b := by
  let j : Fin P.headDim := ⟨0, P.headDim_pos⟩
  let a : Row P.headDim 2 :=
    ⟨2, {{0}, {1}}, by constructor <;> simp; decide, fun i => if i = j then 1 else 0,
      fun t _ => if t = 0 then r else 0, 0, fun u => if 0 ∈ u then r else 0, 0,
      by simp [Bounds, dot, ite_mul]⟩
  let w : WideRow P.headDim 2 :=
    ⟨a, 0, fun u => max 0 (varianceOn a u), fun u => max 0 (corrOn a u), 0, 0,
      by simp [a], le_rfl, fun _ _ => ⟨le_max_right .., le_max_right ..⟩,
      fun _ _ => ⟨le_rfl, le_max_left .., le_max_left .., le_rfl, by simp⟩⟩
  let s : Row64 P.headDim 2 := ⟨w, varianceOn a, fun _ _ => le_rfl⟩
  let A : Finset (Fin 2) := if b = 1 then {0} else univ
  let F : Cells := if b = 1 then {{1}} else ∅
  have h0 : denseX s.r = fun t => if t.val = 0 then r else 0 := by
    ext; simp [denseX, raw, dot, s, w, a, ite_mul]
  refine ⟨s, A, F, 1, ?_, ?_, ?_, ?_, ?_, fun i => vec68 (s.r.a.k i), 0,
    by simp, if b = 1 then 1/exp r else 0, exp r, exp_pos r, ?_, ?_, _, Stop.truncFit _,
    fun i => if i = 0 then 0 else PiLp.single 2 ⟨0, hd⟩ (1 : ℝ), 1, ?_⟩
  · by_cases h : b = 1 <;> norm_num [A, h]
    omega
  · let C := fun _ : Cell => (∅ : Cells)
    have baseRun : Run66 C (fun u => s.r.a.lo u + s.r.a.width u) {{1}} 0 {{1}} ∅ := .init
    by_cases h : b = 1
    · subst b
      exact ⟨C, {{1}}, ∅, {0}, 0, 1, 1, baseRun, by decide, fun _ => Or.inl rfl,
        by decide, by decide, by decide, by decide⟩
    · have pop := baseRun.pop (mem_singleton_self _) (notMem_empty _) (by simp [C]) (by simp)
      exact ⟨C, {{1}}, {{1}}, {0}, 1, 1, 1, by simpa [C, F, h] using pop,
        by simp only [A, ite_eq_right h]; decide,
        fun _ => Or.inl rfl, by decide, by decide, by decide, by decide⟩
  · by_cases h : b = 1 <;> simp [F, h, s, w, a]
  · by_cases h : b = 1 <;> constructor <;> simp [F, h, A, show ({0}ᶜ : Finset (Fin 2)) = {1} by decide]
  · intro u _
    rw [policyLedger66]
    simp [s, w]
  · rw [h0]
    by_cases h : b = 1 <;> simp [weight, A, h, Fin.sum_univ_two]
  · by_cases h : b = 1 <;>
      norm_num [closedUpper68, mHi68, mBen68, mMax68, M0, factor68, var68, meanLogit,
        raw, dot, spread68, F, h, s, w, a, ite_mul]
  · intro i
    split <;> simp

/-- Uniform scores, zero and a unit value. A second slot opens the second token. -/
def row69 (P : AttentionHubProfile H) (hd : 0 < H.d) (b : ℕ) (hb : 0 < b) :=
  scoredRow69 0 P hd b hb

/-- At one slot both errors are one half. The certified value bound is twice the error. -/
theorem rowFacts69 (P : AttentionHubProfile H) (hd : 0 < H.d) (b : ℕ) (hb : 0 < b) (α β : ℝ) :
    let r := row69 P hd b hb
    r.outErr = (if b = 1 then 1/2 else 0) ∧ r.jointErr = (if b = 1 then 1/2 else 0) ∧
      r.fee68 α β = (if b = 1 then α + β/2 else 0) := by
  dsimp only
  by_cases h : b = 1 <;>
    norm_num [HeadRow68.outErr, HeadRow68.jointErr, HeadRow68.fee68, row69, scoredRow69, h, denseX,
      raw, dot, softmaxVec, Fin.sum_univ_two, law, Z, mask, expVec68, norm_smul,
      PromptSubcircuitAndMTP.tv, sliced, restrictRow, vec68, τ, EuclideanSpace.inner_eq_star_dotProduct, dotProduct]
  ring

private theorem realizeKey69 (P : AttentionHubProfile H) (hd : 0 < H.d) (q : Key69 2)
    (ho : q.O = {0} ∨ q.O = univ) (hx : q.x = q.y) (hz : q.y 1 = 0) :
    ∃ a : HeadRow68 P 2 q.O.card, a.A = q.O ∧ denseX a.s.r = q.y ∧ a.jointErr = q.loss := by
  have hp : 0 < q.O.card := by rcases ho with e | e <;> simp [e]
  let a := scoredRow69 (q.y 0) P hd q.O.card hp
  have ha : a.A = q.O := by
    change (if q.O.card = 1 then {0} else univ) = q.O
    rcases ho with e | e <;> simp [e]
  have hy : denseX a.s.r = q.y := by
    ext i
    fin_cases i <;> simp [denseX, raw, dot, a, scoredRow69, ite_mul, hz]
  have he : (fun i => inner ℝ (vec68 a.s.r.a.q) (a.k i)) = q.x := by
    rw [hx, ← hy]
    ext i
    change inner ℝ (vec68 a.s.r.a.q) (vec68 (a.s.r.a.k i)) = _
    simp [denseX, raw, vec68, EuclideanSpace.inner_eq_star_dotProduct, dotProduct, dot, mul_comm]
  refine ⟨a, ha, hy, ?_⟩
  rw [HeadRow68.jointErr, he, ha, hy]
  rfl

end TwoTokens

private theorem slicePair69 (r : ℝ) :
    ∃ lo hi : Key69 2, lo.x = hi.x ∧ lo.loss = 1 / (exp r + 1) ∧ hi.loss = 0 ∧
      lo.O = {0} ∧ hi.O = univ ∧ lo.x = lo.y ∧ hi.x = hi.y ∧ lo.y 1 = 0 ∧ hi.y 1 = 0 := by
  let z : RVec 2 := fun t => if t = 0 then r else 0
  have comp : ({0} : Finset (Fin 2))ᶜ = {1} := by decide
  have err (t) : |z t - z t| ≤ 0 := by simp
  let lo : Key69 2 := ⟨z, z, {0}, 0, 1 / exp r, err,
    ⟨exp r, 1, exp_pos r, by simp [weight, z], by simp [comp, weight, z], le_rfl⟩⟩
  let hi : Key69 2 := ⟨z, z, univ, 0, 0, err,
    ⟨weight z univ, 0, by simp [weight, z, Fin.sum_univ_two]; positivity,
      le_rfl, by simp [weight], by simp⟩⟩
  refine ⟨lo, hi, rfl, ?_, ?_, rfl, rfl, rfl, rfl, rfl, rfl⟩
  · change tv (softmaxVec z) (sliced {0} z) = _
    rw [(slicedExact (by decide) {0} (singleton_nonempty _) z).1, comp, sum_singleton]
    simp [softmaxVec, Fin.sum_univ_two, z]
  · exact (slicedExact (by decide) univ univ_nonempty z).1.trans (by simp)

/-- A three-head tie attains the top-one bound through slicing alone. -/
theorem sharpMixed69 {ι : Type} [DecidableEq ι] [Fintype ι] (i j k : ι)
    (hij : i ≠ j) (hik : i ≠ k) (hjk : j ≠ k) :
    ∃ (s a : ι → ℝ) (lo hi : ι → Key69 2),
      Mixed69 {i, j, k} {i} {j} 1 s a lo hi ∧
      (∀ h, |a h - s h| ≤ 1 / 8) ∧ (∀ h, 0 ≤ s h) ∧
      (∀ h, 0 ≤ (pick69 lo hi {j} h).loss) ∧ (pick69 lo hi {j} i).loss = 1 / 2 ∧
      s i = 1 / 2 ∧ s j = 1 / 4 ∧ s k = 1 / 4 ∧
      (∀ h ∈ ({i, j, k} : Finset ι), a h = 3 / 8) ∧
      loss69 lo hi {j} = loss69 lo hi {i} + 2 * 1 * (1 / 8) ∧ loss69 lo hi {j} = 3 / 4 ∧
      (∀ h, let q := pick69 lo hi {j} h
        (q.O = {0} ∨ q.O = univ) ∧ q.x = q.y ∧ q.y 1 = 0) := by
  obtain ⟨u, U, ux, ul, uz, uo, uo', uy, uy', u1, u1'⟩ := slicePair69 0
  obtain ⟨v, V, vx, vl, vz, vo, vo', vy, vy', v1, v1'⟩ := slicePair69 (log 3)
  norm_num [exp_log (by norm_num : (0 : ℝ) < 3)] at ul vl
  let G : Finset ι := {i, j, k}
  let s : ι → ℝ := fun h => if h ∈ G then if h = i then 1 / 2 else 1 / 4 else 0
  let a : ι → ℝ := fun h => if h ∈ G then 3 / 8 else 0
  let lo := fun h => if h ∈ G then if h = i then u else v else V
  let hi := fun h => if h = i then U else V
  have si : s i = 1 / 2 := by simp [s, G]
  have sj : s j = 1 / 4 := by simp [s, G, hij.symm]
  have sk : s k = 1 / 4 := by simp [s, G, hik.symm]
  have tie (h) (hh : h ∈ G) : a h = 3 / 8 := ite_eq_left hh
  have nn (h) : 0 ≤ s h := by unfold s; split_ifs <;> norm_num
  have pl (B : Finset ι) (h) : (pick69 lo hi B h).loss = if h ∈ B then 0 else s h := by
    unfold pick69 lo hi s
    split_ifs <;> simp [uz, vz, ul, vl]
  have total (B : Finset ι) : loss69 lo hi B = ∑ h ∈ G, if h ∈ B then 0 else s h := by
    unfold loss69
    simp_rw [pl]
    exact (sum_subset (subset_univ G) fun h _ hh => by simp [s, hh]).symm
  refine ⟨s, a, lo, hi, ⟨?_, by simp, by simp, ⟨by simp, by simp, ?_⟩, ?_⟩, ?_, nn,
    ?_, by simp [pl, hij, si], si, sj, sk, tie, ?_, ?_, ?_⟩
  · simp [hij, hik, hjk]
  · intro x hx y hy
    rw [tie y (mem_sdiff.mp hy).1, tie x (by simp [mem_singleton.mp hx, G])]
  · intro h hh
    change h ∈ G at hh
    simp only [s, lo, hi, ite_eq_left hh]
    split <;> simp [ux, vx, ul, vl, uz, vz]
  · intro h
    unfold a s
    split_ifs <;> norm_num
  · intro h
    rw [pl]
    split <;> first | exact le_rfl | exact nn h
  · norm_num [total, G, hij, hik, hjk, hij.symm, hik.symm, hjk.symm, si, sj, sk]
  · norm_num [total, G, hij, hik, hjk, hjk.symm, si, sk]
  · intro h
    unfold pick69 lo hi
    split_ifs <;> simp [uo, uo', vo, vo', uy, uy', vy, vy', u1, u1', v1, v1']

/-- A fixed change of the first output coordinate, independent of context and time. -/
def spike69 (T : HubModel H) (d : ℝ) :=
  perturbBiasModel T (fun v => if v.val = 0 then d else 0)

/-- Distinct programs at the level of network parameters and predictions. -/
def Distinct69 (T S : HubModel H) : Prop :=
  S ≠ T ∧ S.net ≠ T.net ∧ ∀ c t, evalLogits S.net c t ≠ evalLogits T.net c t ∧
    0 < klSoftmax (evalLogits T.net c t) (evalLogits S.net c t)

theorem biasWitness69 (T : HubModel H) {d : ℝ} (hd : 0 < d) : Distinct69 T (spike69 T d) := by
  have hv := vocabPos69 T
  let S := spike69 T d
  let w : Fin H.vocab := ⟨0, hv⟩
  have ew (c t) : evalLogits S.net c t w = evalLogits T.net c t w + d := by
    simp [S, spike69, perturbBiasLogits, w]
  have ne (c t) : evalLogits S.net c t ≠ evalLogits T.net c t :=
    fun h => by linarith only [ew c t, hd, congrFun h w]
  have net : S.net ≠ T.net := fun h => ne (fun _ => w) 0 (by rw [h])
  refine ⟨fun h => net (congrArg HubModel.net h), net, fun c t => ⟨ne c t, ?_⟩⟩
  let z := evalLogits T.net c t
  let y := evalLogits S.net c t
  have hn : 0 ≤ klSoftmax z y := le_trans (by positivity)
    (Chord.V73.Qwen38FlashNext.pinskerFinite _ _ (softmaxVec_pos hv z) (softmaxVec_pos hv y)
      (sum_softmaxVec_eq_one hv z) (sum_softmaxVec_eq_one hv y))
  refine hn.lt_of_ne fun h => ?_
  obtain ⟨a, ha⟩ := (zeroKLIffShift hv z y).mp h.symm
  have hb := readyChunkBounds T.ok
  let j : Fin H.vocab := ⟨1, by omega⟩
  have eq : y j = z j := by simp [y, z, S, spike69, perturbBiasLogits, j]
  have e : y w = z w + d := ew c t
  linarith only [ha w, ha j, eq, e, hd]

private theorem biasSrc69 (T : HubModel H) (d : ℝ) (c : Context H.vocab) (t : ℕ)
    (j : Fin (H.ops.length+1)) : src T.net (spike69 T d).net c t j = 0 := by
  let S := spike69 T d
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

/-- A head of the last completed retrieval. -/
def last69 (P : AttentionHubProfile H) : HeadIdx H P :=
  (⟨nt H - 1, by have := P.nt_pos; omega⟩, ⟨0, P.nQHeads_pos⟩)

private theorem spikeRead69 (P : AttentionHubProfile H) (T : HubModel H)
    (c : Context H.vocab) (t : ℕ) {d : ℝ} (hd : 0 < d) (f : HeadIdx H P → ℝ)
    (hn : ∀ h, 0 ≤ f h) (hle : d ≤ f (last69 P)) :
    ReadBound69 P T (spike69 T d) c t f 0 := by
  intro l i j z
  have early (n : ℕ) (h : n < nt H) : z n = evalLogits T.net c t := by
    simp [z, path68, biasSrc69, h.ne]
  rw [early _ l.isLt, Pi.zero_apply, add_zero]
  by_cases e : l.val + 1 = nt H
  · have el : l = (last69 P).1 := Fin.ext (by simp [last69]; omega)
    have last : z (l.val+1) = evalLogits T.net c t + (fun v => if v.val = 0 then d else 0) := by
      simp [z, path68, biasSrc69, e, P.nt_pos.ne']
      simp [spike69, perturbBiasModel, outputDefect]
      exact sub_self _
    rw [last]
    refine le_trans (b := d) ?_ (hle.trans ?_)
    · simp only [Pi.add_apply]
      split_ifs <;> linarith only [hd]
    · rw [el]
      exact single_le_sum (f := fun q => f ((last69 P).1, q)) (fun _ _ => hn _) (mem_univ (last69 P).2)
  · rw [early _ (by omega), sub_self]
    exact sum_nonneg fun _ _ => hn _

/-- At the same positive spike, fully open uniform rows cannot supply zero-residual coupling. -/
theorem strictUniformFailure69 (P : AttentionHubProfile H) (T : HubModel H) (c : Context H.vocab)
    {d : ℝ} (hd : 0 < d) (e : HeadIdx H P → ℕ → ℝ) (α β : HeadIdx H P → ℝ) :
    ¬ Coupled68 P T (spike69 T d) c 1 e (fun _ => 2)
      (fun _ => row69 P (dimensions T.ok).2.1 2 (by decide)) α β 0 := by
  intro hc
  have h : ReadBound69 P T (spike69 T d) c 1 0 0 := by
    intro l i j
    have f := rowFacts69 P (dimensions T.ok).2.1 2 (by decide) 0 0
    simpa only [f.1, f.2.1, show (2 : ℕ) ≠ 1 by decide, ↓reduceIte, mul_zero, add_zero,
      Pi.zero_apply] using hc.2 l i j
  have osc := (readOsc69 h).1
  have hb := readyChunkBounds T.ok
  have hh := osc ⟨1, by omega⟩ ⟨0, by omega⟩
  simp [spike69, perturbBiasLogits] at hh
  linarith only [hd, hh]

private theorem powerCoupled69 (P : AttentionHubProfile H) (T : HubModel H) (c : Context H.vocab)
    (s : HeadIdx H P → ℝ) (hs : ∀ h, 0 < s h) (z : HeadIdx H P → ℕ)
    (hz : ∀ h, 0 < z h) (hj : z (last69 P) = 1) :
    let rows := fun h => row69 P (dimensions T.ok).2.1 (z h) (hz h)
    let S := spike69 T (s (last69 P) / 2)
    Coupled68 P T S c 1 (fun h n => s h * power69 1 h n) z rows (fun h => s h/2) s 0 := by
  intro rows S
  have facts (h) := rowFacts69 P (dimensions T.ok).2.1 (z h) (hz h) (s h/2) (s h)
  constructor
  · intro h
    refine ⟨(half_pos (hs h)).le, (hs h).le, ?_⟩
    rw [(facts h).2.2]
    by_cases b : z h = 1
    · simp [b, power69]
    · rw [ite_eq_right b]
      exact mul_nonneg (hs h).le (by unfold power69; positivity)
  · apply spikeRead69 P T c 1 (half_pos (hs _))
      (fun h => s h / 2 * (rows h).outErr + s h * (rows h).jointErr)
    · intro h
      rw [(facts h).1, (facts h).2.1]
      have := hs h
      split <;> positivity
    · rw [(facts _).1, (facts _).2.1, ite_eq_left hj]
      linarith only [hs (last69 P)]

/-- A single fixed student differs at every context and time. At time one the
same positive noisy schedule and rows certify every context with zero residual. -/
def Operational69 (P : AttentionHubProfile H) (T : HubModel H) : Prop :=
  ∃ (s a : HeadIdx H P → ℝ) (z : HeadIdx H P → ℕ) (δ v : ℝ) (rows : ∀ h, HeadRow68 P 2 (z h)),
    let j := last69 P
    let S := spike69 T (s j / 2)
    let R := risk69 s (power69 1) z
    (∃ X : HeadIdx H P → Bool → ℝ, ∀ i,
      s i = ∑ b, (1/2 : ℝ) * X i b ∧ a i = empSens (fun _ : Fin 1 => X i true)) ∧
    0 < δ ∧ (∀ h, 0 < s h ∧ |a h - s h| = δ) ∧ KKT69 a (power69 1) z 1 3 (∑ _ : HeadIdx H P, 2) v ∧
    ScheduleBand69 P z ∧
    z j = 1 ∧ (∃ i, s j + 2 * δ < s i ∧ z i = 3) ∧
    (∀ i k, s k + 2 * δ < s i → z k ≤ z i) ∧
    0 < R ∧ R < risk69 s (power69 1) (fun _ => 2) ∧ R < 1 ∧ R/4 < 1/4 ∧
    (rows j).outErr = 1/2 ∧ (rows j).jointErr = 1/2 ∧ (rows j).fee68 (s j/2) (s j) = s j ∧
    Distinct69 T S ∧ ∀ c,
      let u := evalLogits T.net c 1
      let y := evalLogits S.net c 1
      let w := greedyArgmax P.vocab_pos u
      Coupled68 P T S c 1 (fun h n => s h * power69 1 h n) z rows (fun h => s h/2) s 0 ∧
      (∀ h, (rows h).Report) ∧ y = u + total T.net S.net c 1 ∧ AtRadius69 P T S c 1 R ∧
      tv (semantics T.net c 1) (semantics S.net c 1) ≤ R/4 ∧
      0 < klSoftmax u y ∧ klSoftmax u y ≤ R^2/8 ∧
      ((∀ k, k ≠ w → u k + R < u w) → w = greedyArgmax P.vocab_pos y)

theorem eightOperationalWitness69 (H : HubSpec) (hf : H ∈ family8) :
    Operational69 (profile8 H hf) (canonicalModel H (family8_ready H hf)) := by
  let P := profile8 H hf
  let T := canonicalModel H (family8_ready H hf)
  let i : HeadIdx H P := (⟨0, P.nt_pos⟩, ⟨0, P.nQHeads_pos⟩)
  let j := last69 P
  have ne : i ≠ j := by
    intro eq
    have e : 0 = nt H - 1 := congrArg (fun x => x.1.val) eq
    have := (family8_big H hf).1
    omega
  have : Nonempty (HeadIdx H P) := ⟨i⟩
  let v := (8 * (Fintype.card (HeadIdx H P) : ℝ))⁻¹
  have hv : 0 < v := by unfold v; positivity
  obtain ⟨s,a,z,hs,he,hk,gap,hj,hi,pos,better,cap⟩ := scaledPower69 ne hv
  let R := risk69 s (power69 1) z
  have small : R < 1 := by
    refine better.trans_le (cap.trans ?_)
    have hn : (Fintype.card (HeadIdx H P) : ℝ) ≠ 0 := by positivity
    unfold v
    field_simp
    norm_num
  let S := spike69 T (s j/2)
  have dist : Distinct69 T S := biasWitness69 T (half_pos (hs j))
  have hz (h) : 0 < z h := (hk.2.1 h).1
  let rows := fun h => row69 P (dimensions T.ok).2.1 (z h) (hz h)
  have facts := rowFacts69 P (dimensions T.ok).2.1 (z j) (hz j) (s j/2) (s j)
  rw [ite_eq_left hj, ite_eq_left hj, add_halves] at facts
  have cert := (eightCalibrationBridge H hf P).2.2.2 s a (v/4) (by positivity) (fun h => (he h).le)
  have step (c) := (cert.2 T S c 1).2.1 z 1 3 _ v 1 (by decide) zero_lt_one hk
  have band : ScheduleBand69 P z :=
    ((step (fun _ => ⟨0, P.vocab_pos⟩)).2 (fun _ => 2) (fun _ => by decide) le_rfl).1
  refine ⟨s,a,z,v/4,v,rows,?_,by positivity,fun h => ⟨hs h,he h⟩,hk,band,hj,⟨i,gap,hi⟩,
    (step (fun _ => ⟨0,P.vocab_pos⟩)).1,pos,better,small,by linarith only [small],
    facts.1,facts.2.1,facts.2.2,dist,?_⟩
  · refine ⟨fun h b => if b then a h else 2 * s h - a h, fun h => ?_⟩
    simp [empSens]
    ring
  · intro c u y w
    have hc := powerCoupled69 P T c s hs z hz hj
    obtain ⟨reports, _, eq, actual, _⟩ :=
      ((step c).2 (fun _ => 2) (fun _ => by decide) le_rfl).2 rows (fun h => s h/2) s 0 hc
    have ar : AtRadius69 P T S c 1 R := by simpa using actual
    have out := ar.2.1
    refine ⟨hc,reports,eq,ar,out.2.2.1,(dist.2.2 c 1).2,?_,out.1⟩
    have h : klSoftmax u y / 2 ≤ (R/4)^2 := (Real.sqrt_le_iff.mp out.2.1).2
    linarith only [h]

/-- A sharp mask comparison and a fixed change of bias covered by the selected losses.
The certified rows realize the selected open sets, scores and TV losses. -/
def MixedWitness69 (P : AttentionHubProfile H) (T : HubModel H) : Prop :=
  48 ≤ Fintype.card (HeadIdx H P) ∧
  ∃ (i j k : HeadIdx H P) (s a : HeadIdx H P → ℝ) (lo hi : HeadIdx H P → Key69 2),
    let G : Finset (HeadIdx H P) := {i,j,k}
    let A : Finset (HeadIdx H P) := {i}
    let B : Finset (HeadIdx H P) := {j}
    let S := spike69 T (1/4)
    let q := pick69 lo hi B
    i ≠ j ∧ i ≠ k ∧ j ≠ k ∧ B ≠ A ∧
    Mixed69 G A B 1 s a lo hi ∧ Top69 G A 1 s ∧
    s i = 1/2 ∧ s j = 1/4 ∧ s k = 1/4 ∧ (∀ h ∈ G, a h = 3/8) ∧
    (∀ h, |a h - s h| ≤ 1/8) ∧ loss69 lo hi B = 3/4 ∧
    loss69 lo hi B = loss69 lo hi A + 2 * 1 * (1/8) ∧
    B.card * 16 + (G \ B).card * 4 = G.card * 8 ∧
    ScheduleBand69 P (fun h => (q h).O.card) ∧
    Distinct69 T S ∧
    ∃ rows : ∀ h, HeadRow68 P 2 (q h).O.card,
      (∀ h, (rows h).A = (q h).O ∧ WideCellVarianceCert.denseX (rows h).s.r = (q h).y ∧
        (rows h).jointErr = (q h).loss) ∧
      ∀ c, MixedCoupled69 P T S c 1 lo hi B 0 ∧ (∀ h, (rows h).Report) ∧
        ReadBound69 P T S c 1 (fun h => (rows h).jointErr) 0 ∧
        evalLogits S.net c 1 = evalLogits T.net c 1 + total T.net S.net c 1 ∧
        AtRadius69 P T S c 1 (loss69 lo hi B)

theorem eightMixedWitness69 (H : HubSpec) (hf : H ∈ family8) :
    MixedWitness69 (profile8 H hf) (canonicalModel H (family8_ready H hf)) := by
  let P := profile8 H hf
  let T := canonicalModel H (family8_ready H hf)
  have big : family8.attach.all (fun x => decide
      (2 < nt x.val ∧ 48 ≤ nt x.val * (profile8 x.val x.property).nQHeads)) = true := by decide
  have h : 2 < nt H ∧ 48 ≤ nt H * P.nQHeads :=
    of_decide_eq_true (List.all_eq_true.mp big ⟨H,hf⟩ (List.mem_attach _ _))
  let i := last69 P
  let j : HeadIdx H P := (⟨0,P.nt_pos⟩,i.2)
  let k : HeadIdx H P := (⟨1,by omega⟩,i.2)
  have hij : i ≠ j := by simp [i, j, last69]; omega
  have hik : i ≠ k := by simp [i, k, last69]; omega
  have hjk : j ≠ k := fun e => Nat.zero_ne_one (congrArg (fun x => x.1.val) e)
  obtain ⟨s,a,lo,hi,hm,he,_,hn,hl,si,sj,sk,tie,sharp,loss,sets⟩ := sharpMixed69 i j k hij hik hjk
  let G : Finset (HeadIdx H P) := {i,j,k}
  let q := pick69 lo hi {j}
  let S := spike69 T (1/4)
  choose rows matchRows using fun x => realizeKey69 P (dimensions T.ok).2.1 (q x)
    (sets x).1 (sets x).2.1 (sets x).2.2
  have cert := (eightCalibrationBridge H hf P).2.2.2 s a (1/8) (by norm_num) he
  have step (c) := (cert.2 T S c 1).2.2 1 G {i} {j} lo hi hm
  have pay := (step (fun _ => ⟨0,P.vocab_pos⟩)).2.1
  have band := (step (fun _ => ⟨0,P.vocab_pos⟩)).2.2.1
  refine ⟨by rw [HeadIdx.card_eq]; exact h.2, i,j,k,s,a,lo,hi,hij,hik,hjk,
    by simp [hij.symm],hm,?_,si,sj,sk,tie,he,loss,sharp,pay,band,
    biasWitness69 T (by norm_num),rows,matchRows,?_⟩
  · refine ⟨hm.2.1,hm.2.2.1,?_⟩
    intro x hx y hy
    rw [mem_singleton.mp hx, si]
    have hy' := (mem_sdiff.mp hy).1
    simp only [mem_insert, mem_singleton] at hy'
    rcases hy' with rfl | rfl | rfl <;> norm_num [si, sj, sk]
  · intro c
    have hc : MixedCoupled69 P T S c 1 lo hi {j} 0 :=
      spikeRead69 P T c 1 (by norm_num : (0 : ℝ) < 1/4) (fun x => (q x).loss) hn
        (le_trans (by norm_num : (1 : ℝ)/4 ≤ 1/2) hl.ge)
    obtain ⟨⟨_,eq,ar,_⟩, reports⟩ := (step c).2.2.2.2 0 hc
    obtain ⟨hr, read⟩ := reports rows
    exact ⟨hc, hr, read (fun h => (matchRows h).2.2), eq,
      by simpa only [Pi.zero_apply, sum_const_zero, add_zero] using ar⟩

theorem qwen257B1MOperationalBridge69 :
    Bridge69 qwen257B1MProfile ∧
    Operational69 qwen257B1MProfile (canonicalModel hubQwen257B1M hubQwen257B1M_ready) ∧
    MixedWitness69 qwen257B1MProfile (canonicalModel hubQwen257B1M hubQwen257B1M_ready) ∧
    Packing69 ∧ Spectrum69 :=
  ⟨eightCalibrationBridge _ hubQwen257B1M_mem _, eightOperationalWitness69 _ hubQwen257B1M_mem,
    eightMixedWitness69 _ hubQwen257B1M_mem, qwen257B1M_counts, qwen257B1MRoPESpectrum69⟩

/-- Family size, two-sided factor, MGF denominator, tail exponent coefficient,
high, middle and low precision widths, and the constant wide-cell slack. -/
def policyTuple69 : ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ :=
  (family8.length, 2, 8, 2, policyTuple68.2.2.2.2.1, policyTuple68.2.2.2.2.2.1,
    policyTuple68.2.2.2.2.2.2.1, policyTuple68.2.2.2.2.2.2.2)

theorem policyLedger69 : policyTuple69 = (8, 2, 8, 2, 16, 8, 4, 0) := rfl

theorem policyCertCoupling69 :
    let (count, sides, den, rate, hi, mid, lo, slack) := policyTuple69
    family8.length = count ∧ family8.Nodup ∧
    (∀ H ∈ family8, ∀ P : AttentionHubProfile H, Bridge69 P) ∧
    (∀ {Ω : Type} [Fintype Ω] (p x : Ω → ℝ) (a b : ℝ), (∀ i, 0 ≤ p i) → (∑ i, p i) = 1 →
      (∀ i, x i ∈ Set.Icc a b) →
      (∀ t : ℝ, (∑ i, p i * exp (t * (x i - ∑ j, p j * x j))) ≤ exp (t^2 * (b-a)^2 / den)) ∧
      ∀ (N : ℕ) (δ : ℝ), 0 < N → a < b → 0 < δ →
        (∑ σ : Fin N → Ω, if δ ≤ |empSens (x ∘ σ) - ∑ i, p i * x i| then ∏ k, p (σ k) else 0) ≤
          sides * exp (-(rate : ℝ) * N * δ^2 / (b-a)^2)) ∧
    (∀ {ι : Type} [Fintype ι] [DecidableEq ι] (s a : ι → ℝ) (δ : ℝ),
      (∀ i, |a i - s i| ≤ δ) →
      (∀ (g : ι → ℕ → ℝ) (z x : ι → ℕ) (l u B : ℕ) (c : ℝ),
        (∀ i n, n ∈ Set.Icc l u → 0 ≤ g i n) → KKT69 (ucbSens a δ) g z l u B c →
        (∀ i, x i ∈ Set.Icc l u) → (∑ i, x i) ≤ B →
        risk69 s g z ≤ risk69 s g x + (rate : ℝ) * δ * ∑ i, g i (x i)) ∧
      (∀ (G A B : Finset ι) (k : ℕ), A ⊆ G → A.card = k → Top69 G B k a → 0 ≤ δ →
        (∑ i ∈ A, s i) - ∑ i ∈ B, s i ≤ (rate : ℝ) * k * δ)) ∧
    (∀ k : ℕ, k * hi + 2 * k * lo = 3 * k * mid) ∧
    dominance68 ({0} : Finset (Fin 3)) (fun i => if i = 0 then 3 / 4 else 3)
      (fun _ => 1 / 8) (fun _ => 1 / 2) (fun _ => 1) lo mid hi ∧
    (∀ m V h : ℝ, 0 ≤ V → 0 ≤ h → WideCellVarianceCert.massScore slack m V h = m) := by
  rw [policyLedger69]
  dsimp only
  refine ⟨rfl, family8_accounting.2.1, eightCalibrationBridge, ?_, ?_,
    fun k => isoPayloadCalibrated69 k (by decide), selectivePrecWitness68, ?_⟩
  · intro Ω inst p x a b hp hs hx
    exact ⟨fun t => by simpa using hoeffding p x hp hs hx t,
      fun N δ hn hab hd => by simpa using iidTail N p x hn hp hs hx hab hd⟩
  · intro ι _ _ s a δ he
    exact ⟨fun g z x l u B c hg hk hx hs => by simpa using ucbKKTRegret69 he hg hk hx hs,
      fun G A B k ha hc hb hd => by
        obtain ⟨h1, h2⟩ := calibratedTopKRegret69 ha hc hb hd he
        simpa using h1.trans h2⟩
  · intro m V h hv hh
    simpa using WideCellVarianceCert.massScoreZeroSlack (m := m) hv hh

end
end Chord.V80.UniversalHubCalibration
