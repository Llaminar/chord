/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Chord.SuffixPointerV65
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.FDeriv.Linear

/-!
# P1 Formalization: Actual Clipped Gradient Routing, Integrated Multi-Step Householder Delta, & Checked Packed FP16 Reversible Execution

Formalizes the P1 calculus, multi-step Delta recurrence, and checked packed-rail reversible
execution properties for `Chord v6.4` vs unified `Chord v6.5`, explicitly scoping every smooth,
saturated, and architectural boundary:

### Section 1 — Exact Finite-Vocab Softmax CE & Actual Clipped `v65DeepBonus` `HasFDerivAt`
- `ce_target_bonus_residual`: exact residual shrinkage identity derived directly from finite-vocab
  `softmaxProb` (holds symmetrically for BOTH `v6.4` and `v6.5`).
- `v64_copyBoost_fderiv_terminal_zero`: exact `HasFDerivAt ... 0 h` proving `v6.4` Layer-0
  `copy_boost` has zero Fréchet derivative w.r.t. terminal hidden state `h` (fixed initial inputs).
- Smooth unclipped specialization (`v65SingletonBonus`, `v65_deepBonus_fderiv_singleton`,
  `v65_deepBonus_fderiv_const_retention`, `v65_deepBonus_fderiv_ne_zero`).
- **Actual clipped `v65DeepBonus` query-state perturbation (`v65DeepBonusAtQuery`):**
  - `v65_deepBonus_actual_fderiv_interior`: under an actual routed **singleton** plan matching `v`
    and strict interior clipping (`10^-6 < k_t(h)` and `-30 < logPrefixPrev + log k_t(h)`),
    proves local eventual equality to `v65SingletonBonus` and derives the exact `HasFDerivAt` of
    `v65DeepBonusAtQuery` itself.
  - `v65_deepBonus_actual_fderiv_keep_saturated` & `v65_deepBonus_actual_fderiv_logsum_saturated`:
    under a routed **singleton** plan matching `v`, explicitly handles BOTH saturated retention
    branches (`k_t(h) < 10^-6` and log-sum `< -30`), proving the `w_k` derivative drops to `0`
    while the read-channel term `(γ * E_sat * π₁ * (1 - π₁)) • dotCLM w_r` is retained (which
    can itself vanish if `γ = 0` or `w_r = 0`; clipping kinks are excluded from classical
    differentiability claims).
  - `v65_deepBonus_saturated_keep_diverges_from_smooth`: formalizes the `k_t = 10^-8 < 10^-6`
    counterexample proving `fderiv` of the actual clipped `v65DeepBonusAtQuery` equals `0`
    whereas `fderiv` of the unclipped `v65SingletonBonus` is strictly nonzero.
  - `v65_deepBonus_actual_zero_cases`: proves `HasFDerivAt (v65DeepBonusAtQuery ...) 0 h` directly
    for empty plans (`c = 0`), **all-plan** (0-, 1-, and 2-slot) non-matching target tokens,
    `γ = 0`, and `w_r = 0 ∧ w_k = 0` (**scoped to current-query `H_t` perturbations with
    preceding contextual states fixed**).
  - `v65_deepBonus_preceding_context_nonzero_deriv`: proves that even with `w_r = w_k = 0`,
    perturbing an earlier contextual state `H_0` yields a strictly nonzero derivative `1 / 8`
    through outside-suffix contextual agreement `ρ_{3,2}`.
- `combinedCE_backbone_chain_rule` (exact pullback sum without claiming unconditional
  non-vanishing) paired with `combinedCE_nonzero_copy_pullback_witness` (concrete `V = 2`
  routed singleton witness proving `fderiv` of the actual CE loss via `v65DeepBonusAtQuery` is
  strictly nonzero even at `W_head = 0`).
- `v64_drop50_expected_raw_bonus`: exact two-point expectation of an abstract shared-mask raw
  bonus (does not model nonlinear backbone, logit, loss, or gradient expectations).

### Section 2 — Integrated Python-Faithful `conjConv4` + `softBall` + Multi-Step `HouseholderDelta` Alignment
- `conjConv4_causal` and honest `conjConv4_lag0_can_encode_previous`.
- `laggedWriteKey_exact` and `delta_prewrite_read_unroll` from `HouseholderDelta.chunkwise_state_unroll`.
- Conditional projected-key identities (`delta_lagged_two_write_separation`), coordinatewise
  recovery bound (`delta_lagged_recovery_error_bound`), and same-position limitation
  (`delta_lagged_can_hurt_same_position`).
- **Integrated end-to-end witness (`delta_integrated_conjConv4_separation`):** mirrors
  `models_chord_v64.py:289–318` and `models_chord_v62.py:167–171` (linear projection BEFORE
  `conjConv4Vec`, `F.normalize` dividing by `max(‖u‖, 10^-6)`, signed `conjConv4Vec` +
  `softBall (√2)` on values) on ONE shared 2D input stream feeding `HouseholderDelta.deltaRun`,
  proving strictly unequal reads (`r64 ≠ r65`) and exact squared recovery-error separation
  (`0 = ‖r65 - v 1‖^2 < ‖r64 - v 1‖^2 = 181 / 150`).

### Section 3 — Checked Initial Packing, Packed FP16 Reversibility, & Integrated Observable Readout
- `v65_seqShear_exact_64_32`, `fp16_decode_q30_multiple64`.
- Checked initial packing `checkedPackInitial` (`models_chord_v64.py:383–399`) with
  `checkedPackInitial_exact : unpackRailState (checkedPackInitial u v) = (u, v)`.
- `packedFallback_lossless`, `checkedPackedUpdate_commutes_unpacked`, `packedAdvance_eq_wideAdvance`,
  `packedInvert_eq_wideInvert`, and BOTH directions of unpacked reversal (`v65_invert_advance` and
  `v65_advance_invert`, noting widening tags may persist while unpacked 64-bit bits match).
- **Integrated observable terminal readout (`v65TerminalReadout`, `v65RunAndRead`,
  `v65_run_and_read_reversible`):** runs `checkedPackInitial` → `packedAdvance` → Q30 rail
  midpoint dequantization + `normF` → actual `forward65` logits (proving `ImplementationDerived`
  realizability and exact agreement with `seqShearForward`), while proving `packedInvert` recovers
  `(u0, v0)` identically with zero dependence on readout parameters or logits.
-/

noncomputable section

namespace Chord

/-! ### Section 1: Exact Finite-Vocab Softmax CE & Actual Clipped `v65DeepBonus` `HasFDerivAt` -/

section GradientRoutingV65

open scoped Topology

/-- Finite-vocabulary softmax denominator `Z(ℓ) = ∑ v, exp(ℓ v)`. -/
def softmaxDenom {V : ℕ} (ℓ : Fin V → ℝ) : ℝ :=
  ∑ v : Fin V, Real.exp (ℓ v)

/-- Finite-vocabulary softmax probability `p_y(ℓ) = exp(ℓ y) / ∑ v, exp(ℓ v)`. -/
def softmaxProb {V : ℕ} (ℓ : Fin V → ℝ) (y : Fin V) : ℝ :=
  Real.exp (ℓ y) / softmaxDenom ℓ

/-- Finite-vocabulary cross-entropy loss `L(ℓ, y) = -log(p_y(ℓ)) = log(∑ v, exp(ℓ v)) - ℓ y`. -/
def ceLoss {V : ℕ} (ℓ : Fin V → ℝ) (y : Fin V) : ℝ :=
  Real.log (softmaxDenom ℓ) - ℓ y

theorem softmaxDenom_pos {V : ℕ} (hV : 0 < V) (ℓ : Fin V → ℝ) :
    0 < softmaxDenom ℓ := by
  unfold softmaxDenom
  have hmem : (⟨0, hV⟩ : Fin V) ∈ (Finset.univ : Finset (Fin V)) := Finset.mem_univ _
  have hle : Real.exp (ℓ ⟨0, hV⟩) ≤ ∑ v : Fin V, Real.exp (ℓ v) :=
    Finset.single_le_sum (fun v _ => (Real.exp_pos (ℓ v)).le) hmem
  exact lt_of_lt_of_le (Real.exp_pos _) hle

theorem softmaxProb_pos {V : ℕ} (hV : 0 < V) (ℓ : Fin V → ℝ) (y : Fin V) :
    0 < softmaxProb ℓ y :=
  div_pos (Real.exp_pos _) (softmaxDenom_pos hV ℓ)

theorem softmaxProb_lt_one {V : ℕ} (hV : 1 < V) (ℓ : Fin V → ℝ) (y : Fin V) :
    softmaxProb ℓ y < 1 := by
  unfold softmaxProb softmaxDenom
  have hden : 0 < ∑ v : Fin V, Real.exp (ℓ v) := softmaxDenom_pos (by omega) ℓ
  rw [div_lt_one hden]
  obtain ⟨z, hz⟩ : ∃ z : Fin V, z ≠ y := by
    by_cases hy0 : y.val = 0
    · exact ⟨⟨1, hV⟩, fun heq => by have := congrArg Fin.val heq; dsimp only at this; omega⟩
    · exact ⟨⟨0, by omega⟩, fun heq => by have := congrArg Fin.val heq; dsimp only at this; omega⟩
  have hsplit := Finset.add_sum_erase (Finset.univ : Finset (Fin V)) (fun v => Real.exp (ℓ v))
    (Finset.mem_univ y)
  have hz_mem : z ∈ (Finset.univ : Finset (Fin V)).erase y :=
    Finset.mem_erase.mpr ⟨hz, Finset.mem_univ z⟩
  have hrest_pos : 0 < ∑ v ∈ (Finset.univ : Finset (Fin V)).erase y, Real.exp (ℓ v) := by
    have hle := Finset.single_le_sum (fun v _ => (Real.exp_pos (ℓ v)).le) hz_mem
    exact lt_of_lt_of_le (Real.exp_pos _) hle
  linarith

/-- **Finite-vocabulary CE target-bonus residual shrinkage (`ce_target_bonus_residual`):**
Derived directly from finite-vocab `softmaxProb`: adding `a` exclusively to target logit `y`
transforms the CE residual to `(1 - p_y) / (1 + p_y (e^a - 1))` (and strictly `< 1 - p_y`
when `a > 0` and `1 < V`). Applies identically to BOTH `v6.4` and `v6.5`. -/
theorem ce_target_bonus_residual {V : ℕ} (hV : 0 < V) (ℓ : Fin V → ℝ) (y : Fin V) (a : ℝ) :
    let ℓ' := Function.update ℓ y (ℓ y + a)
    let p := softmaxProb ℓ y
    1 - softmaxProb ℓ' y = (1 - p) / (1 + p * (Real.exp a - 1)) ∧
    (1 < V → 0 < a → 1 - softmaxProb ℓ' y < 1 - p) := by
  dsimp only
  set ℓ' : Fin V → ℝ := Function.update ℓ y (ℓ y + a)
  set Z : ℝ := softmaxDenom ℓ
  set p : ℝ := softmaxProb ℓ y
  have hZ : 0 < Z := softmaxDenom_pos hV ℓ
  have hZ'_eq : softmaxDenom ℓ' = Z + Real.exp (ℓ y) * (Real.exp a - 1) := by
    unfold softmaxDenom
    have h1 := Finset.add_sum_erase (Finset.univ : Finset (Fin V)) (fun v => Real.exp (ℓ' v))
      (Finset.mem_univ y)
    have h2 := Finset.add_sum_erase (Finset.univ : Finset (Fin V)) (fun v => Real.exp (ℓ v))
      (Finset.mem_univ y)
    have hrest : ∑ v ∈ (Finset.univ : Finset (Fin V)).erase y, Real.exp (ℓ' v) =
        ∑ v ∈ (Finset.univ : Finset (Fin V)).erase y, Real.exp (ℓ v) := by
      apply Finset.sum_congr rfl
      intro v hv
      have hne : v ≠ y := (Finset.mem_erase.mp hv).1
      simp [ℓ', hne]
    have hy' : Real.exp (ℓ' y) = Real.exp (ℓ y) * Real.exp a := by
      simp [ℓ', Real.exp_add]
    have hZ_def : Z = ∑ v : Fin V, Real.exp (ℓ v) := rfl
    linarith
  have hZ'_pos : 0 < softmaxDenom ℓ' := softmaxDenom_pos hV ℓ'
  have hden_eq : softmaxDenom ℓ' = Z * (1 + p * (Real.exp a - 1)) := by
    rw [hZ'_eq]
    have hp_def : p = Real.exp (ℓ y) / Z := rfl
    rw [hp_def]
    field_simp [hZ.ne']
  have hfactor_pos : 0 < 1 + p * (Real.exp a - 1) := by
    rw [hden_eq] at hZ'_pos
    nlinarith
  have hmain : 1 - softmaxProb ℓ' y = (1 - p) / (1 + p * (Real.exp a - 1)) := by
    have hy' : ℓ' y = ℓ y + a := by simp [ℓ']
    have hp_mul : Real.exp (ℓ y) = p * Z := by
      have hp_def : p = Real.exp (ℓ y) / Z := rfl
      rw [hp_def]; field_simp [hZ.ne']
    unfold softmaxProb
    rw [hy', Real.exp_add, hden_eq, hp_mul]
    field_simp [hZ.ne', hfactor_pos.ne']
    ring
  refine ⟨hmain, fun hV1 ha => ?_⟩
  rw [hmain]
  have hp0 : 0 < p := softmaxProb_pos hV ℓ y
  have hp1 : p < 1 := softmaxProb_lt_one hV1 ℓ y
  have hexp : 1 < Real.exp a := Real.one_lt_exp_iff.mpr ha
  have h1mp : 0 < 1 - p := by linarith
  have hpa : 0 < p * (Real.exp a - 1) := mul_pos hp0 (by linarith)
  exact (div_lt_iff₀ hfactor_pos).mpr (by nlinarith)

/-- Continuous linear map `h ↦ ∑ i, w i * h i` on `Fin d → ℝ`. -/
def dotCLM {d : ℕ} (w : Fin d → ℝ) : (Fin d → ℝ) →L[ℝ] ℝ :=
  ∑ i : Fin d, w i • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) i

theorem dotCLM_apply {d : ℕ} (w h : Fin d → ℝ) :
    dotCLM w h = ∑ i : Fin d, w i * h i := by
  unfold dotCLM
  simp [smul_eq_mul]

/-- Exact scalar derivative `sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))`. -/
theorem hasDerivAt_sigmoid (x : ℝ) :
    HasDerivAt sigmoid (sigmoid x * (1 - sigmoid x)) x := by
  have hneg : HasDerivAt (fun t : ℝ => -t) (-1) x := (hasDerivAt_id x).neg
  have hexp : HasDerivAt (fun t : ℝ => Real.exp (-t)) (Real.exp (-x) * (-1)) x :=
    (Real.hasDerivAt_exp (-x)).comp x hneg
  have hden : HasDerivAt (fun t : ℝ => 1 + Real.exp (-t)) (Real.exp (-x) * (-1)) x :=
    hexp.const_add 1
  have hden_ne : 1 + Real.exp (-x) ≠ 0 := (by positivity : 0 < 1 + Real.exp (-x)).ne'
  have hinv := (hasDerivAt_const x (1 : ℝ)).div hden hden_ne
  have hfun : ((fun _ : ℝ => (1 : ℝ)) / fun t : ℝ => 1 + Real.exp (-t)) = sigmoid := rfl
  rw [hfun] at hinv
  have hval : (0 * (1 + Real.exp (-x)) - 1 * (Real.exp (-x) * -1)) / (1 + Real.exp (-x)) ^ 2 =
      sigmoid x * (1 - sigmoid x) := by
    unfold sigmoid
    field_simp [hden_ne]
    ring
  rwa [hval] at hinv

theorem continuous_sigmoid : Continuous sigmoid :=
  continuous_iff_continuousAt.mpr fun x => (hasDerivAt_sigmoid x).continuousAt

/-- **v6.4 Layer-0 `copy_boost` has identically zero Fréchet derivative w.r.t. terminal state `h`
(`v64_copyBoost_fderiv_terminal_zero`):** holding initial embeddings `E0`, retention `k0`, and
parameters fixed, terminal-state perturbations produce zero change in `v64CopyBoost`. -/
theorem v64_copyBoost_fderiv_terminal_zero {V d : ℕ}
    (E0 : ℕ → Fin d → ℝ) (k0 : ℕ → ℝ) (boost : Fin 2 → ℝ)
    (ids : ℕ → ℕ) (t : ℕ) (v : Fin V) (h : Fin d → ℝ) :
    HasFDerivAt (fun _ : Fin d → ℝ => v64CopyBoost E0 k0 boost ids t v)
      (0 : (Fin d → ℝ) →L[ℝ] ℝ) h :=
  hasFDerivAt_const _ h

/-- Smooth unclipped singleton specialization of `v6.5`'s deep terminal bonus as a function of
query-step terminal state `h`: `γ * (Eprev * σ(w_k^T h + b_k)) * σ(w_r^T h + ba)`.
Connects locally to the ACTUAL clipped `v65DeepBonusAtQuery` under strict interior clipping in
`v65_deepBonus_actual_fderiv_interior`, and diverges under saturated clipping in
`v65_deepBonus_saturated_keep_diverges_from_smooth`. -/
def v65SingletonBonus {d : ℕ} (γ Eprev ba bk : ℝ) (wr wk : Fin d → ℝ) (h : Fin d → ℝ) : ℝ :=
  γ * (Eprev * sigmoid (dotCLM wk h + bk)) * sigmoid (dotCLM wr h + ba)

/-- **Smooth unclipped singleton Fréchet derivative (`v65_deepBonus_fderiv_singleton`):**
Exact derivative of the smooth unclipped specialization `v65SingletonBonus`, exhibiting BOTH
the step-`t` retention channel `w_k` and the read-score channel `w_r`. See
`v65_deepBonus_actual_fderiv_interior` and `v65_deepBonus_actual_fderiv_keep_saturated` for the
exact interior and saturated derivatives of the ACTUAL clipped `v65DeepBonus`. -/
theorem v65_deepBonus_fderiv_singleton {d : ℕ} (γ Eprev ba bk : ℝ) (wr wk : Fin d → ℝ)
    (h : Fin d → ℝ) :
    let kt := sigmoid (dotCLM wk h + bk)
    let π₁ := sigmoid (dotCLM wr h + ba)
    HasFDerivAt (v65SingletonBonus γ Eprev ba bk wr wk)
      ((γ * Eprev * kt * (1 - kt) * π₁) • dotCLM wk +
       (γ * Eprev * kt * π₁ * (1 - π₁)) • dotCLM wr) h := by
  dsimp only
  have h1 : HasFDerivAt (fun x : Fin d → ℝ => dotCLM wk x + bk) (dotCLM wk) h :=
    (dotCLM wk).hasFDerivAt.add_const bk
  have h2 : HasFDerivAt (fun x : Fin d → ℝ => dotCLM wr x + ba) (dotCLM wr) h :=
    (dotCLM wr).hasFDerivAt.add_const ba
  have hkt : HasFDerivAt (fun x : Fin d → ℝ => sigmoid (dotCLM wk x + bk))
      ((sigmoid (dotCLM wk h + bk) * (1 - sigmoid (dotCLM wk h + bk))) • dotCLM wk) h :=
    HasDerivAt.comp_hasFDerivAt (h₂ := sigmoid) h (hasDerivAt_sigmoid (dotCLM wk h + bk)) h1
  have hπ₁ : HasFDerivAt (fun x : Fin d → ℝ => sigmoid (dotCLM wr x + ba))
      ((sigmoid (dotCLM wr h + ba) * (1 - sigmoid (dotCLM wr h + ba))) • dotCLM wr) h :=
    HasDerivAt.comp_hasFDerivAt (h₂ := sigmoid) h (hasDerivAt_sigmoid (dotCLM wr h + ba)) h2
  have hleft : HasFDerivAt (fun x : Fin d → ℝ => γ * (Eprev * sigmoid (dotCLM wk x + bk)))
      ((γ * Eprev * (sigmoid (dotCLM wk h + bk) * (1 - sigmoid (dotCLM wk h + bk)))) • dotCLM wk) h := by
    have := (hkt.const_mul Eprev).const_mul γ
    convert this using 1
    ext u
    simp only [FunLike.coe_smul, Pi.smul_apply, smul_eq_mul]
    ring
  have hprod := hleft.mul hπ₁
  convert hprod using 1
  · funext x; rfl
  · ext u
    simp only [FunLike.coe_add, FunLike.coe_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    ring

/-- Constant-retention specialization (`w_k = 0`, `E_s = Eprev * σ(bk)`) of `v65SingletonBonus`:
`∇_{H_t} B_{65,y} = γ E_s σ(a)(1 - σ(a)) w_r`. -/
theorem v65_deepBonus_fderiv_const_retention {d : ℕ} (γ Eprev ba bk : ℝ) (wr : Fin d → ℝ)
    (h : Fin d → ℝ) :
    let Es := Eprev * sigmoid bk
    let π₁ := sigmoid (dotCLM wr h + ba)
    HasFDerivAt (v65SingletonBonus γ Eprev ba bk wr 0)
      ((γ * Es * π₁ * (1 - π₁)) • dotCLM wr) h := by
  dsimp only
  have hfull := v65_deepBonus_fderiv_singleton γ Eprev ba bk wr 0 h
  have hdot0 : dotCLM (0 : Fin d → ℝ) = 0 := by
    ext u; simp [dotCLM_apply]
  have hval0 : (0 : (Fin d → ℝ) →L[ℝ] ℝ) h = 0 := rfl
  convert hfull using 1
  ext u
  simp only [hdot0, hval0, zero_add, smul_zero, FunLike.coe_smul, Pi.smul_apply, smul_eq_mul]
  ring

/-- **Nonzero terminal gradient of `v65SingletonBonus` under explicit nondegeneracy + witness
(`v65_deepBonus_fderiv_ne_zero`):**
1. Whenever `γ ≠ 0`, `Eprev > 0`, `w_k = 0`, and `w_r ≠ 0`, the Fréchet derivative of
   `v65SingletonBonus` is strictly nonzero;
2. Concrete `d = 2` witness (`γ = 1, Eprev = 1, w_r = (1, 0), w_k = 0`). -/
theorem v65_deepBonus_fderiv_ne_zero :
    (∀ {d : ℕ} (γ Eprev ba bk : ℝ) (wr h : Fin d → ℝ),
      γ ≠ 0 → 0 < Eprev → wr ≠ 0 →
      fderiv ℝ (v65SingletonBonus γ Eprev ba bk wr 0) h ≠ 0) ∧
    (∃ (wr h : Fin 2 → ℝ),
      fderiv ℝ (v65SingletonBonus 1 1 0 0 wr 0) h ≠ 0) := by
  have hgen : ∀ {d : ℕ} (γ Eprev ba bk : ℝ) (wr h : Fin d → ℝ),
      γ ≠ 0 → 0 < Eprev → wr ≠ 0 →
      fderiv ℝ (v65SingletonBonus γ Eprev ba bk wr 0) h ≠ 0 := by
    intro d γ Eprev ba bk wr h hγ hE hwr heq
    have hfd := (v65_deepBonus_fderiv_const_retention γ Eprev ba bk wr h).fderiv
    rw [heq] at hfd
    have hne0 : ∃ i : Fin d, wr i ≠ 0 := by
      by_contra hall
      exact hwr (funext fun i => by by_contra hi; exact hall ⟨i, hi⟩)
    rcases hne0 with ⟨i₀, hi₀⟩
    have hdot_pos : 0 < dotCLM wr wr := by
      rw [dotCLM_apply]
      have hsq : 0 < wr i₀ * wr i₀ := mul_self_pos.mpr hi₀
      have hle : wr i₀ * wr i₀ ≤ ∑ i : Fin d, wr i * wr i :=
        Finset.single_le_sum (fun i _ => mul_self_nonneg (wr i)) (Finset.mem_univ i₀)
      linarith
    have hval := congrArg (fun L : (Fin d → ℝ) →L[ℝ] ℝ => L wr) hfd
    simp only [FunLike.coe_smul, Pi.smul_apply, smul_eq_mul] at hval
    have hz : (0 : (Fin d → ℝ) →L[ℝ] ℝ) wr = 0 := rfl
    rw [hz] at hval
    have hsk : 0 < sigmoid bk := sigmoid_pos bk
    have hπ0 : 0 < sigmoid (dotCLM wr h + ba) := sigmoid_pos _
    have hπ1 : 0 < 1 - sigmoid (dotCLM wr h + ba) := by linarith [sigmoid_lt_one (dotCLM wr h + ba)]
    have hcoef_ne : γ * (Eprev * sigmoid bk) * sigmoid (dotCLM wr h + ba) *
        (1 - sigmoid (dotCLM wr h + ba)) ≠ 0 :=
      mul_ne_zero (mul_ne_zero (mul_ne_zero hγ (mul_pos hE hsk).ne') hπ0.ne') hπ1.ne'
    exact absurd hval.symm (mul_ne_zero hcoef_ne hdot_pos.ne')
  refine ⟨hgen, ?_⟩
  refine ⟨fun i => if i.val = 0 then 1 else 0, fun _ => 0, ?_⟩
  apply hgen 1 1 0 0 _ _ one_ne_zero one_pos
  intro h0
  have := congrFun h0 ⟨0, by decide⟩
  norm_num at this

/-- Perturbation of the ACTUAL clipped `v65DeepBonus` as a function of the query-step terminal
hidden state `h : Fin d → ℝ` at position `t`, holding all preceding states `H s` (`s ≠ t`) fixed
and recomputing the finite-sigmoid retention gate `k'(i) = σ(w_k^T H'(i) + b_k)` on
`H' = Function.update H t h`. -/
def v65DeepBonusAtQuery {V d : ℕ} (wr wk : Fin d → ℝ) (bk : ℝ) (B : Fin 3 → Fin 2 → ℝ) (γ : ℝ)
    (H : ℕ → Fin d → ℝ) (ids : ℕ → ℕ) (t : ℕ) (v : Fin V) (h : Fin d → ℝ) : ℝ :=
  let H' : ℕ → Fin d → ℝ := Function.update H t h
  let keep' : ℕ → ℝ := fun i => sigmoid (dotCLM wk (H' i) + bk)
  v65DeepBonus wr B γ H' keep' ids t v

/-- Fixed contextual bias `B[m - 1, 0] + ρ_{t, c₁}` held constant during query-step `H_t`
perturbations (since every routed candidate from `suffixBackoffSpec ids t` has `c₁.slot < t`
and `1 ≤ c₁.matchLen`). -/
def v65SingletonBias {d : ℕ} (B : Fin 3 → Fin 2 → ℝ) (H : ℕ → Fin d → ℝ)
    (t : ℕ) (c₁ : SuffixCandidate) : ℝ :=
  let mIdx : Fin 3 := ⟨min (c₁.matchLen - 1) 2, by omega⟩
  B mIdx ⟨0, by decide⟩ +
    if c₁.matchLen ≤ t ∧ c₁.matchLen + 1 ≤ c₁.slot then
      (∑ i : Fin d, H (t - c₁.matchLen) i * H (c₁.slot - 1 - c₁.matchLen) i) / (d : ℝ)
    else 0

/-- Fixed preceding clipped log-retention sum `∑_{i ∈ (s, t)} log(max(σ(w_k^T H_i + b_k), 10^-6))`
strictly before query step `t`. -/
def logPrefixPrev {d : ℕ} (wk : Fin d → ℝ) (bk : ℝ) (H : ℕ → Fin d → ℝ) (s t : ℕ) : ℝ :=
  ∑ i ∈ Finset.Ioo s t, Real.log (max (sigmoid (dotCLM wk (H i) + bk)) (1 / 1000000 : ℝ))

/-- Every candidate routed by `suffixBackoffSpec ids t` is strictly causal (`c.slot < t`) with
strictly positive match length (`1 ≤ c.matchLen`). -/
theorem suffixBackoffSpec_cand_bounds (ids : ℕ → ℕ) (t : ℕ) :
    (∀ c₁, (suffixBackoffSpec ids t).1 = some c₁ → c₁.slot < t ∧ 1 ≤ c₁.matchLen) ∧
    (∀ c₂, (suffixBackoffSpec ids t).2 = some c₂ → c₂.slot < t ∧ 1 ≤ c₂.matchLen) := by
  have htop := suffixBackoffSpec_isTop2 ids t
  rcases hsp : suffixBackoffSpec ids t with ⟨o1, o2⟩
  rw [hsp] at htop
  have hmem_bounds : ∀ c, c ∈ suffixSpecCandidates ids t → c.slot < t ∧ 1 ≤ c.matchLen := by
    intro c hc
    rcases (mem_suffixSpecCandidates_iff ids t c).mp hc with ⟨j, hjt, hpos, rfl⟩
    dsimp only
    exact ⟨by omega, by omega⟩
  cases o1 with
  | none =>
    cases o2 with
    | none => exact ⟨fun _ h => by injection h, fun _ h => by injection h⟩
    | some _ => exact False.elim htop
  | some a =>
    cases o2 with
    | none =>
      exact ⟨fun c₁ h => by injection h with heq; rw [← heq]; exact hmem_bounds a htop.1,
        fun _ h => by injection h⟩
    | some b =>
      exact ⟨fun c₁ h => by injection h with heq; rw [← heq]; exact hmem_bounds a htop.1,
        fun c₂ h => by injection h with heq; rw [← heq]; exact hmem_bounds b htop.2.1⟩

private theorem v65ContextualScore_update_eq {d : ℕ} (wr : Fin d → ℝ) (B : Fin 3 → Fin 2 → ℝ)
    (H : ℕ → Fin d → ℝ) (t : ℕ) (cIdx : Fin 2) (c : SuffixCandidate)
    (hsl : c.slot < t) (hml : 1 ≤ c.matchLen) (x : Fin d → ℝ) :
    v65ContextualScore wr B (Function.update H t x) t cIdx c =
      dotCLM wr x + B ⟨min (c.matchLen - 1) 2, by omega⟩ cIdx +
        if c.matchLen ≤ t ∧ c.matchLen + 1 ≤ c.slot then
          (∑ i : Fin d, H (t - c.matchLen) i * H (c.slot - 1 - c.matchLen) i) / (d : ℝ)
        else 0 := by
  unfold v65ContextualScore
  have hupd_t : Function.update H t x t = x := Function.update_self t x H
  rw [hupd_t, ← dotCLM_apply]
  split_ifs with hcond
  · have hne1 : t - c.matchLen ≠ t := by omega
    have hne2 : c.slot - 1 - c.matchLen ≠ t := by omega
    rw [Function.update_of_ne hne1, Function.update_of_ne hne2]
  · rfl

private theorem clippedEraseWeight_update_eq {d : ℕ} (wk : Fin d → ℝ) (bk : ℝ)
    (H : ℕ → Fin d → ℝ) {s t : ℕ} (hst : s < t) (x : Fin d → ℝ) :
    let H' : ℕ → Fin d → ℝ := Function.update H t x
    let keep' : ℕ → ℝ := fun i => sigmoid (dotCLM wk (H' i) + bk)
    clippedEraseWeight keep' s t =
      Real.exp (max (-30 : ℝ)
        (logPrefixPrev wk bk H s t + Real.log (max (sigmoid (dotCLM wk x + bk)) (1 / 1000000 : ℝ)))) := by
  dsimp only
  unfold clippedEraseWeight
  have hIoc : Finset.Ioc s t = insert t (Finset.Ioo s t) := by
    ext i
    simp only [Finset.mem_Ioc, Finset.mem_insert, Finset.mem_Ioo]
    omega
  have ht_notin : t ∉ Finset.Ioo s t := by simp [Finset.mem_Ioo]
  rw [hIoc, Finset.sum_insert ht_notin]
  dsimp only
  rw [Function.update_self]
  have hrest : ∑ i ∈ Finset.Ioo s t,
      Real.log (max (sigmoid (dotCLM wk (Function.update H t x i) + bk)) (1 / 1000000 : ℝ)) =
      logPrefixPrev wk bk H s t := by
    unfold logPrefixPrev
    apply Finset.sum_congr rfl
    intro i hi
    have hne : i ≠ t := by simp only [Finset.mem_Ioo] at hi; omega
    rw [Function.update_of_ne hne]
  rw [hrest]
  have hterm_nonpos : ∀ u : ℝ, Real.log (max (sigmoid u) (1 / 1000000 : ℝ)) ≤ 0 := fun u =>
    Real.log_nonpos (by positivity) (max_le (sigmoid_lt_one u).le (by norm_num))
  have hprev_nonpos : logPrefixPrev wk bk H s t ≤ 0 := by
    unfold logPrefixPrev
    exact Finset.sum_nonpos fun i _ => hterm_nonpos _
  have hsum_nonpos :
      Real.log (max (sigmoid (dotCLM wk x + bk)) (1 / 1000000 : ℝ)) + logPrefixPrev wk bk H s t ≤ 0 :=
    add_nonpos (hterm_nonpos _) hprev_nonpos
  rw [min_eq_right hsum_nonpos, add_comm]

private theorem v65DeepBonusAtQuery_singleton_eq {V d : ℕ} (wr wk : Fin d → ℝ) (bk : ℝ)
    (B : Fin 3 → Fin 2 → ℝ) (γ : ℝ) (H : ℕ → Fin d → ℝ) (ids : ℕ → ℕ) (t : ℕ) (v : Fin V)
    {c₁ : SuffixCandidate} (hplan : suffixBackoffSpec ids t = (some c₁, none))
    (hmatch : ids c₁.slot = v.val) (x : Fin d → ℝ) :
    v65DeepBonusAtQuery wr wk bk B γ H ids t v x =
      γ * Real.exp (max (-30 : ℝ)
        (logPrefixPrev wk bk H c₁.slot t +
          Real.log (max (sigmoid (dotCLM wk x + bk)) (1 / 1000000 : ℝ)))) *
        sigmoid (dotCLM wr x + v65SingletonBias B H t c₁) := by
  have hbnd := (suffixBackoffSpec_cand_bounds ids t).1 c₁ (by rw [hplan])
  unfold v65DeepBonusAtQuery v65DeepBonus v65SlotWeights
  rw [hplan]
  dsimp only
  simp only [maskedNullSoftmax, hmatch, ↓reduceIte]
  rw [v65ContextualScore_update_eq wr B H t ⟨0, by decide⟩ c₁ hbnd.1 hbnd.2 x,
    clippedEraseWeight_update_eq wk bk H hbnd.1 x]
  have hbias : dotCLM wr x + B ⟨min (c₁.matchLen - 1) 2, by omega⟩ ⟨0, by decide⟩ +
      (if c₁.matchLen ≤ t ∧ c₁.matchLen + 1 ≤ c₁.slot then
        (∑ i : Fin d, H (t - c₁.matchLen) i * H (c₁.slot - 1 - c₁.matchLen) i) / (d : ℝ)
      else 0) = dotCLM wr x + v65SingletonBias B H t c₁ := by
    unfold v65SingletonBias
    ring
  rw [hbias]
  ring

/-- **Strict-interior exact `HasFDerivAt` of the ACTUAL clipped `v65DeepBonus`
(`v65_deepBonus_actual_fderiv_interior`):**
When `suffixBackoffSpec ids t = (some c₁, none)` matches target `v` and query state `h` lies
strictly inside BOTH clipping thresholds (`10^-6 < k_t(h)` and
`-30 < logPrefixPrev + log k_t(h)`), the ACTUAL clipped `v65DeepBonusAtQuery` agrees with
`v65SingletonBonus` on a neighborhood `𝓝 h` and has the exact Fréchet derivative combining BOTH
the step-`t` retention channel `w_k` and the read-score channel `w_r`!
(Clipping boundaries `k_t(h) = 10^-6` and `logPrefixPrev + log k_t(h) = -30` are kinks excluded
from classical differentiability.) -/
theorem v65_deepBonus_actual_fderiv_interior {V d : ℕ} (wr wk : Fin d → ℝ) (bk : ℝ)
    (B : Fin 3 → Fin 2 → ℝ) (γ : ℝ) (H : ℕ → Fin d → ℝ) (ids : ℕ → ℕ) (t : ℕ) (v : Fin V)
    {c₁ : SuffixCandidate} (hplan : suffixBackoffSpec ids t = (some c₁, none))
    (hmatch : ids c₁.slot = v.val) (h : Fin d → ℝ)
    (hk_gt : (1 / 1000000 : ℝ) < sigmoid (dotCLM wk h + bk))
    (hsum_gt : (-30 : ℝ) < logPrefixPrev wk bk H c₁.slot t + Real.log (sigmoid (dotCLM wk h + bk))) :
    let Eprev := Real.exp (logPrefixPrev wk bk H c₁.slot t)
    let ba := v65SingletonBias B H t c₁
    let kt := sigmoid (dotCLM wk h + bk)
    let π₁ := sigmoid (dotCLM wr h + ba)
    v65DeepBonusAtQuery wr wk bk B γ H ids t v =ᶠ[𝓝 h]
      v65SingletonBonus γ Eprev ba bk wr wk ∧
    HasFDerivAt (v65DeepBonusAtQuery wr wk bk B γ H ids t v)
      ((γ * Eprev * kt * (1 - kt) * π₁) • dotCLM wk +
       (γ * Eprev * kt * π₁ * (1 - π₁)) • dotCLM wr) h := by
  dsimp only
  have hcont_kt : Continuous (fun x : Fin d → ℝ => sigmoid (dotCLM wk x + bk)) :=
    continuous_sigmoid.comp ((dotCLM wk).continuous.add continuous_const)
  have hcont_sum : Continuous (fun x : Fin d → ℝ =>
      logPrefixPrev wk bk H c₁.slot t + Real.log (sigmoid (dotCLM wk x + bk))) :=
    continuous_const.add (Continuous.log hcont_kt fun x => (sigmoid_pos _).ne')
  have hev1 : ∀ᶠ x in 𝓝 h, (1 / 1000000 : ℝ) < sigmoid (dotCLM wk x + bk) :=
    (isOpen_lt continuous_const hcont_kt).mem_nhds hk_gt
  have hev2 : ∀ᶠ x in 𝓝 h,
      (-30 : ℝ) < logPrefixPrev wk bk H c₁.slot t + Real.log (sigmoid (dotCLM wk x + bk)) :=
    (isOpen_lt continuous_const hcont_sum).mem_nhds hsum_gt
  have heq : v65DeepBonusAtQuery wr wk bk B γ H ids t v =ᶠ[𝓝 h]
      v65SingletonBonus γ (Real.exp (logPrefixPrev wk bk H c₁.slot t))
        (v65SingletonBias B H t c₁) bk wr wk := by
    filter_upwards [hev1, hev2] with x hx1 hx2
    rw [v65DeepBonusAtQuery_singleton_eq wr wk bk B γ H ids t v hplan hmatch x]
    rw [max_eq_left hx1.le, max_eq_right hx2.le, Real.exp_add, Real.exp_log (sigmoid_pos _)]
    rfl
  exact ⟨heq, (v65_deepBonus_fderiv_singleton γ (Real.exp (logPrefixPrev wk bk H c₁.slot t))
    (v65SingletonBias B H t c₁) bk wr wk h).congr_of_eventuallyEq heq⟩

/-- **Singleton saturated keep-floor branch (`k_t(h) < 10^-6`) of the ACTUAL clipped
`v65DeepBonus` (`v65_deepBonus_actual_fderiv_keep_saturated`):**
Under a routed singleton plan matching `v` with `k_t(h) < 10^-6`, the `max(k_t(x), 10^-6)` clamp
is locally constant on `𝓝 h`, so the retention-gate channel `w_k` contributes **identically `0`**
to the Fréchet derivative while the read-score channel retains its exact coefficient
`γ * E_sat * π₁ * (1 - π₁)` (the full read-channel derivative term vanishes if `γ = 0` or `w_r = 0`). -/
theorem v65_deepBonus_actual_fderiv_keep_saturated {V d : ℕ} (wr wk : Fin d → ℝ) (bk : ℝ)
    (B : Fin 3 → Fin 2 → ℝ) (γ : ℝ) (H : ℕ → Fin d → ℝ) (ids : ℕ → ℕ) (t : ℕ) (v : Fin V)
    {c₁ : SuffixCandidate} (hplan : suffixBackoffSpec ids t = (some c₁, none))
    (hmatch : ids c₁.slot = v.val) (h : Fin d → ℝ)
    (hk_lt : sigmoid (dotCLM wk h + bk) < (1 / 1000000 : ℝ)) :
    let Esat := Real.exp (max (-30 : ℝ) (logPrefixPrev wk bk H c₁.slot t + Real.log (1 / 1000000 : ℝ)))
    let ba := v65SingletonBias B H t c₁
    let π₁ := sigmoid (dotCLM wr h + ba)
    HasFDerivAt (v65DeepBonusAtQuery wr wk bk B γ H ids t v)
      ((γ * Esat * π₁ * (1 - π₁)) • dotCLM wr) h := by
  dsimp only
  set Esat : ℝ := Real.exp (max (-30 : ℝ) (logPrefixPrev wk bk H c₁.slot t + Real.log (1 / 1000000 : ℝ)))
  set ba : ℝ := v65SingletonBias B H t c₁
  have hcont_kt : Continuous (fun x : Fin d → ℝ => sigmoid (dotCLM wk x + bk)) :=
    continuous_sigmoid.comp ((dotCLM wk).continuous.add continuous_const)
  have hev : ∀ᶠ x in 𝓝 h, sigmoid (dotCLM wk x + bk) < (1 / 1000000 : ℝ) :=
    (isOpen_lt hcont_kt continuous_const).mem_nhds hk_lt
  have heq : v65DeepBonusAtQuery wr wk bk B γ H ids t v =ᶠ[𝓝 h]
      fun x => (γ * Esat) * sigmoid (dotCLM wr x + ba) := by
    filter_upwards [hev] with x hx
    rw [v65DeepBonusAtQuery_singleton_eq wr wk bk B γ H ids t v hplan hmatch x,
      max_eq_right hx.le]
  have hwr : HasFDerivAt (fun x : Fin d → ℝ => dotCLM wr x + ba) (dotCLM wr) h :=
    (dotCLM wr).hasFDerivAt.add_const ba
  have hsig : HasFDerivAt (fun x : Fin d → ℝ => sigmoid (dotCLM wr x + ba))
      ((sigmoid (dotCLM wr h + ba) * (1 - sigmoid (dotCLM wr h + ba))) • dotCLM wr) h :=
    HasDerivAt.comp_hasFDerivAt (h₂ := sigmoid) h (hasDerivAt_sigmoid (dotCLM wr h + ba)) hwr
  have hmul := hsig.const_mul (γ * Esat)
  refine (hmul.congr_of_eventuallyEq heq).congr_fderiv ?_
  ext u
  simp only [FunLike.coe_smul, Pi.smul_apply, smul_eq_mul]
  ring

/-- **Singleton saturated log-sum floor branch (`L_prev + log(max(k_t(h), 10^-6)) < -30`) of
the ACTUAL clipped `v65DeepBonus` (`v65_deepBonus_actual_fderiv_logsum_saturated`):**
Under a routed singleton plan matching `v` where cumulative log-retention falls strictly below
`-30`, `clippedEraseWeight` is locally constant at `exp (-30)` on `𝓝 h`, so `w_k` again
contributes `0` while the read-score channel retains its exact coefficient
`γ * exp (-30) * π₁ * (1 - π₁)` (the full read-channel derivative term vanishes if `γ = 0` or `w_r = 0`). -/
theorem v65_deepBonus_actual_fderiv_logsum_saturated {V d : ℕ} (wr wk : Fin d → ℝ) (bk : ℝ)
    (B : Fin 3 → Fin 2 → ℝ) (γ : ℝ) (H : ℕ → Fin d → ℝ) (ids : ℕ → ℕ) (t : ℕ) (v : Fin V)
    {c₁ : SuffixCandidate} (hplan : suffixBackoffSpec ids t = (some c₁, none))
    (hmatch : ids c₁.slot = v.val) (h : Fin d → ℝ)
    (hsum_lt : logPrefixPrev wk bk H c₁.slot t +
      Real.log (max (sigmoid (dotCLM wk h + bk)) (1 / 1000000 : ℝ)) < (-30 : ℝ)) :
    let ba := v65SingletonBias B H t c₁
    let π₁ := sigmoid (dotCLM wr h + ba)
    HasFDerivAt (v65DeepBonusAtQuery wr wk bk B γ H ids t v)
      ((γ * Real.exp (-30) * π₁ * (1 - π₁)) • dotCLM wr) h := by
  dsimp only
  set ba : ℝ := v65SingletonBias B H t c₁
  have hcont_kt : Continuous (fun x : Fin d → ℝ => sigmoid (dotCLM wk x + bk)) :=
    continuous_sigmoid.comp ((dotCLM wk).continuous.add continuous_const)
  have hcont_max : Continuous (fun x : Fin d → ℝ => max (sigmoid (dotCLM wk x + bk)) (1 / 1000000 : ℝ)) :=
    hcont_kt.max continuous_const
  have hcont_sum : Continuous (fun x : Fin d → ℝ =>
      logPrefixPrev wk bk H c₁.slot t +
        Real.log (max (sigmoid (dotCLM wk x + bk)) (1 / 1000000 : ℝ))) :=
    continuous_const.add (Continuous.log hcont_max fun x =>
      (lt_of_lt_of_le (by norm_num : (0 : ℝ) < 1 / 1000000) (le_max_right _ _)).ne')
  have hev : ∀ᶠ x in 𝓝 h,
      logPrefixPrev wk bk H c₁.slot t +
        Real.log (max (sigmoid (dotCLM wk x + bk)) (1 / 1000000 : ℝ)) < (-30 : ℝ) :=
    (isOpen_lt hcont_sum continuous_const).mem_nhds hsum_lt
  have heq : v65DeepBonusAtQuery wr wk bk B γ H ids t v =ᶠ[𝓝 h]
      fun x => (γ * Real.exp (-30)) * sigmoid (dotCLM wr x + ba) := by
    filter_upwards [hev] with x hx
    rw [v65DeepBonusAtQuery_singleton_eq wr wk bk B γ H ids t v hplan hmatch x,
      max_eq_left hx.le]
  have hwr : HasFDerivAt (fun x : Fin d → ℝ => dotCLM wr x + ba) (dotCLM wr) h :=
    (dotCLM wr).hasFDerivAt.add_const ba
  have hsig : HasFDerivAt (fun x : Fin d → ℝ => sigmoid (dotCLM wr x + ba))
      ((sigmoid (dotCLM wr h + ba) * (1 - sigmoid (dotCLM wr h + ba))) • dotCLM wr) h :=
    HasDerivAt.comp_hasFDerivAt (h₂ := sigmoid) h (hasDerivAt_sigmoid (dotCLM wr h + ba)) hwr
  have hmul := hsig.const_mul (γ * Real.exp (-30))
  refine (hmul.congr_of_eventuallyEq heq).congr_fderiv ?_
  ext u
  simp only [FunLike.coe_smul, Pi.smul_apply, smul_eq_mul]
  ring

/-- **Formalized counterexample separating clipped vs unclipped `fderiv` at saturated keep
(`v65_deepBonus_saturated_keep_diverges_from_smooth`):**
On `ids = [0, 0, 0]`, `t = 2`, routed singleton `s = 1`, `d = 1`, `γ = 1`, `w_r = 0`, `w_k = 1`,
`b_k = -log 99999999`, `h = 0` (`k_t = 10^-8 < 10^-6`), the ACTUAL clipped `v65DeepBonusAtQuery`
has `fderiv = 0` whereas the unclipped `v65SingletonBonus` has strictly nonzero `fderiv`! -/
theorem v65_deepBonus_saturated_keep_diverges_from_smooth :
    let ids : ℕ → ℕ := fun _ => 0
    let wr : Fin 1 → ℝ := fun _ => 0
    let wk : Fin 1 → ℝ := fun _ => 1
    let bk : ℝ := -Real.log 99999999
    let B : Fin 3 → Fin 2 → ℝ := fun _ _ => 0
    let H : ℕ → Fin 1 → ℝ := fun _ _ => 0
    let h0 : Fin 1 → ℝ := fun _ => 0
    suffixBackoffSpec ids 2 = (some ⟨1, 1⟩, none) ∧
    fderiv ℝ (v65DeepBonusAtQuery (V := 1) wr wk bk B 1 H ids 2 ⟨0, by decide⟩) h0 = 0 ∧
    fderiv ℝ (v65SingletonBonus 1 1 0 bk wr wk) h0 ≠ 0 ∧
    fderiv ℝ (v65DeepBonusAtQuery (V := 1) wr wk bk B 1 H ids 2 ⟨0, by decide⟩) h0 ≠
      fderiv ℝ (v65SingletonBonus 1 1 0 bk wr wk) h0 := by
  dsimp only
  let ids : ℕ → ℕ := fun _ => 0
  let wr : Fin 1 → ℝ := fun _ => 0
  let wk : Fin 1 → ℝ := fun _ => 1
  let bk : ℝ := -Real.log 99999999
  let B : Fin 3 → Fin 2 → ℝ := fun _ _ => 0
  let H : ℕ → Fin 1 → ℝ := fun _ _ => 0
  let h0 : Fin 1 → ℝ := fun _ => 0
  have hplan : suffixBackoffSpec ids 2 = (some ⟨1, 1⟩, none) := by
    unfold suffixBackoffSpec suffixSpecCandidates insertTop2 candBetter suffixMatchLen
    decide
  have hsig : sigmoid bk = (1 : ℝ) / 100000000 := by
    unfold sigmoid bk
    rw [neg_neg, Real.exp_log (by norm_num)]
    norm_num
  have hdot0 : dotCLM wk h0 = 0 := by simp [dotCLM_apply, h0]
  have hk_lt : sigmoid (dotCLM wk h0 + bk) < (1 / 1000000 : ℝ) := by
    rw [hdot0, zero_add, hsig]
    norm_num
  have hact_fd : fderiv ℝ (v65DeepBonusAtQuery (V := 1) wr wk bk B 1 H ids 2 ⟨0, by decide⟩) h0 = 0 := by
    have hsat := v65_deepBonus_actual_fderiv_keep_saturated (V := 1) wr wk bk B 1 H ids 2
      ⟨0, by decide⟩ hplan rfl h0 hk_lt
    have hwr0 : dotCLM wr = 0 := by ext u; simp [dotCLM_apply, wr]
    rw [hsat.fderiv, hwr0, smul_zero]
  have hsm_ne : fderiv ℝ (v65SingletonBonus 1 1 0 bk wr wk) h0 ≠ 0 := by
    intro heq
    have hfd := (v65_deepBonus_fderiv_singleton 1 1 0 bk wr wk h0).fderiv
    rw [heq] at hfd
    have hval := congrArg (fun L : (Fin 1 → ℝ) →L[ℝ] ℝ => L wk) hfd
    have hwr0 : dotCLM wr = 0 := by ext u; simp [dotCLM_apply, wr]
    have hdwk : dotCLM wk wk = 1 := by simp [dotCLM_apply, wk]
    have hdw0 : dotCLM wr h0 = 0 := by simp [dotCLM_apply, wr]
    rw [hdw0, hdot0] at hval
    simp only [hwr0, zero_add, smul_zero, add_zero, FunLike.coe_smul, Pi.smul_apply,
      smul_eq_mul, hdwk, mul_one] at hval
    have hz : (0 : (Fin 1 → ℝ) →L[ℝ] ℝ) wk = 0 := rfl
    rw [hz] at hval
    have hπ : sigmoid 0 = 1 / 2 := by unfold sigmoid; norm_num
    rw [hsig, hπ] at hval
    norm_num at hval
  refine ⟨hplan, hact_fd, hsm_ne, ?_⟩
  rw [hact_fd]
  exact hsm_ne.symm

/-- **Actual zero-gradient boundary cases of `v65DeepBonusAtQuery` — strictly scoped to
current-query `H_t` perturbations with preceding contextual states held fixed
(`v65_deepBonus_actual_zero_cases`):**
Directly on the ACTUAL clipped `v65DeepBonusAtQuery`, the current-query Fréchet derivative
vanishes identically when:
1. The suffix plan is empty (`suffixBackoffSpec ids t = (none, none)`),
2. Target `v` matches NONE of the routed successors (covering ALL 0-, 1-, and 2-slot plans!),
3. `γ = 0`, or
4. Both read and keep projections vanish (`w_r = 0 ∧ w_k = 0`) across ALL 0-, 1-, and 2-slot plans!
(Note: preceding contextual states `H_s` for `s < t` can STILL have nonzero gradient even when
`w_r = w_k = 0`; see `v65_deepBonus_preceding_context_nonzero_deriv` below.) -/
theorem v65_deepBonus_actual_zero_cases {V d : ℕ} (wr wk : Fin d → ℝ) (bk : ℝ)
    (B : Fin 3 → Fin 2 → ℝ) (γ : ℝ) (H : ℕ → Fin d → ℝ) (ids : ℕ → ℕ) (t : ℕ) (v : Fin V)
    (h : Fin d → ℝ) :
    (suffixBackoffSpec ids t = (none, none) →
      HasFDerivAt (v65DeepBonusAtQuery wr wk bk B γ H ids t v) (0 : (Fin d → ℝ) →L[ℝ] ℝ) h) ∧
    ((∀ c₁, (suffixBackoffSpec ids t).1 = some c₁ → ids c₁.slot ≠ v.val) →
     (∀ c₂, (suffixBackoffSpec ids t).2 = some c₂ → ids c₂.slot ≠ v.val) →
      HasFDerivAt (v65DeepBonusAtQuery wr wk bk B γ H ids t v) (0 : (Fin d → ℝ) →L[ℝ] ℝ) h) ∧
    HasFDerivAt (v65DeepBonusAtQuery wr wk bk B 0 H ids t v) (0 : (Fin d → ℝ) →L[ℝ] ℝ) h ∧
    HasFDerivAt (v65DeepBonusAtQuery 0 0 bk B γ H ids t v) (0 : (Fin d → ℝ) →L[ℝ] ℝ) h := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro hempty
    have hconst : v65DeepBonusAtQuery wr wk bk B γ H ids t v = fun _ => 0 := by
      funext x; unfold v65DeepBonusAtQuery v65DeepBonus; rw [hempty]
    rw [hconst]
    exact hasFDerivAt_const _ h
  · intro hne1 hne2
    have hconst : v65DeepBonusAtQuery wr wk bk B γ H ids t v = fun _ => 0 := by
      funext x
      unfold v65DeepBonusAtQuery v65DeepBonus
      rcases hsp : suffixBackoffSpec ids t with ⟨o1, o2⟩
      cases o1 with
      | none => rfl
      | some c₁ =>
        have h1 : ids c₁.slot ≠ v.val := hne1 c₁ (by rw [hsp])
        cases o2 with
        | none => simp [h1]
        | some c₂ =>
          have h2 : ids c₂.slot ≠ v.val := hne2 c₂ (by rw [hsp])
          simp [h1, h2]
    rw [hconst]
    exact hasFDerivAt_const _ h
  · have hconst : v65DeepBonusAtQuery wr wk bk B 0 H ids t v = fun _ => 0 := by
      funext x
      unfold v65DeepBonusAtQuery v65DeepBonus
      rcases suffixBackoffSpec ids t with ⟨o1, o2⟩
      cases o1 with
      | none => rfl
      | some c₁ => cases o2 <;> simp
    rw [hconst]
    exact hasFDerivAt_const _ h
  · -- With `wr = 0` and `wk = 0`, `v65DeepBonusAtQuery` is identically constant in `x`!
    have hconst : v65DeepBonusAtQuery 0 0 bk B γ H ids t v =
        fun _ => v65DeepBonusAtQuery 0 0 bk B γ H ids t v h := by
      funext x
      have hdot0 : ∀ u : Fin d → ℝ, dotCLM (0 : Fin d → ℝ) u = 0 := fun u => by
        simp [dotCLM_apply]
      have hkeep_eq : (fun i => sigmoid (dotCLM (0 : Fin d → ℝ) (Function.update H t x i) + bk)) =
          (fun i => sigmoid (dotCLM (0 : Fin d → ℝ) (Function.update H t h i) + bk)) := by
        funext i; simp [hdot0]
      have hscore_eq : ∀ (cIdx : Fin 2) (c : SuffixCandidate), c.slot < t → 1 ≤ c.matchLen →
          v65ContextualScore 0 B (Function.update H t x) t cIdx c =
            v65ContextualScore 0 B (Function.update H t h) t cIdx c := by
        intro cIdx c hsl hml
        rw [v65ContextualScore_update_eq 0 B H t cIdx c hsl hml x,
          v65ContextualScore_update_eq 0 B H t cIdx c hsl hml h, hdot0 x, hdot0 h]
      have hbnds := suffixBackoffSpec_cand_bounds ids t
      unfold v65DeepBonusAtQuery v65DeepBonus v65SlotWeights
      rcases hsp : suffixBackoffSpec ids t with ⟨o1, o2⟩
      dsimp only
      rw [hkeep_eq]
      cases o1 with
      | none => rfl
      | some c₁ =>
        have hb1 := hbnds.1 c₁ (by rw [hsp])
        cases o2 with
        | none =>
          dsimp only
          rw [hscore_eq ⟨0, by decide⟩ c₁ hb1.1 hb1.2]
        | some c₂ =>
          have hb2 := hbnds.2 c₂ (by rw [hsp])
          dsimp only
          rw [hscore_eq ⟨1, by decide⟩ c₁ hb1.1 hb1.2, hscore_eq ⟨1, by decide⟩ c₂ hb2.1 hb2.2]
    rw [hconst]
    exact hasFDerivAt_const _ h

/-- **Preceding-context gradient remains strictly nonzero even when `w_r = w_k = 0`
(`v65_deepBonus_preceding_context_nonzero_deriv`):**
On `ids = [1, 0, 2, 0]`, `t = 3`, `s = 2`, `m = 1`, `w_r = w_k = 0`, `B = 0`, `γ = 1`, constant
keep `σ(0) = 1/2`, varying preceding state `H 0 = u` (with `H 2 = 1`) produces
`v65DeepBonus ... = (1/2) * sigmoid u` and exact scalar derivative `1 / 8 ≠ 0` at `u = 0`! -/
theorem v65_deepBonus_preceding_context_nonzero_deriv :
    let ids : ℕ → ℕ := fun i => match i with | 0 => 1 | 1 => 0 | 2 => 2 | 3 => 0 | _ => 3
    let H : ℝ → ℕ → Fin 1 → ℝ := fun u i _ => if i = 0 then u else if i = 2 then 1 else 0
    let keep : ℕ → ℝ := fun _ => sigmoid 0
    suffixBackoffSpec ids 3 = (some ⟨2, 1⟩, none) ∧
    HasDerivAt (fun u : ℝ => v65DeepBonus (V := 3) (fun _ => 0) (fun _ _ => 0) 1 (H u) keep ids 3 ⟨2, by decide⟩)
      (1 / 8 : ℝ) 0 := by
  dsimp only
  let ids : ℕ → ℕ := fun i => match i with | 0 => 1 | 1 => 0 | 2 => 2 | 3 => 0 | _ => 3
  let H : ℝ → ℕ → Fin 1 → ℝ := fun u i _ => if i = 0 then u else if i = 2 then 1 else 0
  let keep : ℕ → ℝ := fun _ => sigmoid 0
  have hplan : suffixBackoffSpec ids 3 = (some ⟨2, 1⟩, none) := by
    unfold suffixBackoffSpec suffixSpecCandidates insertTop2 candBetter suffixMatchLen
    decide
  have hsig0 : sigmoid 0 = 1 / 2 := by unfold sigmoid; norm_num
  have hE : clippedEraseWeight keep 2 3 = 1 / 2 := by
    unfold clippedEraseWeight
    have hIoc : Finset.Ioc 2 3 = {3} := by decide
    rw [hIoc, Finset.sum_singleton]
    have hk3 : keep 3 = 1 / 2 := hsig0
    rw [hk3, max_eq_left (by norm_num : (1 / 1000000 : ℝ) ≤ 1 / 2)]
    have hlog_neg : Real.log (1 / 2 : ℝ) ≤ 0 := Real.log_nonpos (by norm_num) (by norm_num)
    have hlog_ge : (-30 : ℝ) ≤ Real.log (1 / 2 : ℝ) := by
      have h1 := Real.one_sub_inv_le_log_of_pos (show (0 : ℝ) < 1 / 2 by norm_num)
      norm_num at h1 ⊢
      linarith
    rw [min_eq_right hlog_neg, max_eq_right hlog_ge, Real.exp_log (by norm_num)]
  have hfun : (fun u : ℝ => v65DeepBonus (V := 3) (fun _ => 0) (fun _ _ => 0) 1 (H u) keep ids 3 ⟨2, by decide⟩) =
      fun u : ℝ => (1 / 2 : ℝ) * sigmoid u := by
    funext u
    unfold v65DeepBonus v65SlotWeights
    rw [hplan]
    dsimp only
    have hid2 : ids 2 = 2 := rfl
    have hsc : v65ContextualScore (fun _ : Fin 1 => (0 : ℝ)) (fun _ _ => 0) (H u) 3 ⟨0, by decide⟩ ⟨2, 1⟩ = u := by
      unfold v65ContextualScore
      simp [H]
    simp only [maskedNullSoftmax, hid2, ↓reduceIte, hsc, hE, one_mul]
    ring
  refine ⟨hplan, ?_⟩
  rw [hfun]
  have hder := (hasDerivAt_sigmoid 0).const_mul (1 / 2 : ℝ)
  convert hder using 1
  rw [hsig0]
  norm_num

/-- Exact Fréchet derivative of finite-vocabulary cross-entropy loss `ceLoss` w.r.t. logits `ℓ`:
`D_ℓ (ceLoss · y) = ∑ v, (p_v(ℓ) - 1_{v=y}) • proj_v`. -/
theorem hasFDerivAt_ceLoss {V : ℕ} (hV : 0 < V) (ℓ : Fin V → ℝ) (y : Fin V) :
    HasFDerivAt (fun z : Fin V → ℝ => ceLoss z y)
      (∑ v : Fin V, (softmaxProb ℓ v - (if v = y then 1 else 0)) •
        ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin V => ℝ) v) ℓ := by
  have hexp : ∀ v : Fin V, HasFDerivAt (fun z : Fin V → ℝ => Real.exp (z v))
      (Real.exp (ℓ v) • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin V => ℝ) v) ℓ :=
    fun v => HasDerivAt.comp_hasFDerivAt (h₂ := Real.exp) ℓ (Real.hasDerivAt_exp (ℓ v))
      (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin V => ℝ) v).hasFDerivAt
  have hsum : HasFDerivAt (fun z : Fin V → ℝ => ∑ v : Fin V, Real.exp (z v))
      (∑ v : Fin V, Real.exp (ℓ v) • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin V => ℝ) v) ℓ := by
    have hs := HasFDerivAt.sum (u := (Finset.univ : Finset (Fin V)))
      (A := fun v (z : Fin V → ℝ) => Real.exp (z v)) fun v _ => hexp v
    convert hs using 1
    ext z
    simp
  have hden_pos : 0 < softmaxDenom ℓ := softmaxDenom_pos hV ℓ
  have hlog : HasFDerivAt (fun z : Fin V → ℝ => Real.log (softmaxDenom z))
      ((softmaxDenom ℓ)⁻¹ •
        ∑ v : Fin V, Real.exp (ℓ v) • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin V => ℝ) v) ℓ :=
    HasDerivAt.comp_hasFDerivAt (h₂ := Real.log) ℓ (Real.hasDerivAt_log hden_pos.ne') hsum
  have hsub := hlog.sub (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin V => ℝ) y).hasFDerivAt
  convert hsub using 1
  · funext z; rfl
  · ext u
    simp only [FunLike.coe_sub, FunLike.coe_smul, FunLike.coe_sum,
      Pi.sub_apply, Pi.smul_apply, Finset.sum_apply, ContinuousLinearMap.proj_apply, smul_eq_mul]
    rw [Finset.mul_sum]
    have hsplit : ∑ v : Fin V, (softmaxProb ℓ v - (if v = y then (1 : ℝ) else 0)) * u v =
        (∑ v : Fin V, softmaxProb ℓ v * u v) - ∑ v : Fin V, (if v = y then (1 : ℝ) else 0) * u v := by
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl; intro v _; ring
    rw [hsplit]
    have hdelta : ∑ v : Fin V, (if v = y then (1 : ℝ) else 0) * u v = u y := by
      simp
    rw [hdelta]
    congr 1
    apply Finset.sum_congr rfl
    intro v _
    unfold softmaxProb
    ring

/-- **Combined CE backbone chain rule (`combinedCE_backbone_chain_rule`):**
For ANY smooth base head `ℓBase` (`HasFDerivAt ℓBase DBase h`) and ANY smooth copy bonus `B`
(`HasFDerivAt B DB h`), the total backbone Fréchet derivative equals the exact pullback sum
`r^T (D_base + D_B)` (non-vanishing of `r^T D_B` is NOT unconditional; see
`combinedCE_nonzero_copy_pullback_witness` below for a nondegenerate `V = 2` witness). -/
theorem combinedCE_backbone_chain_rule {V d : ℕ} (hV : 0 < V)
    (ℓBase B : (Fin d → ℝ) → (Fin V → ℝ))
    (DBase DB : (Fin d → ℝ) →L[ℝ] (Fin V → ℝ))
    (h : Fin d → ℝ) (y : Fin V)
    (hBase : HasFDerivAt ℓBase DBase h) (hB : HasFDerivAt B DB h) :
    HasFDerivAt (fun x : Fin d → ℝ => ceLoss (ℓBase x + B x) y)
      ((∑ v : Fin V, (softmaxProb (ℓBase h + B h) v - (if v = y then 1 else 0)) •
        ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin V => ℝ) v).comp (DBase + DB)) h := by
  have hadd : HasFDerivAt (fun x : Fin d → ℝ => ℓBase x + B x) (DBase + DB) h := hBase.add hB
  exact HasFDerivAt.comp (𝕜 := ℝ) h (hasFDerivAt_ceLoss hV (ℓBase h + B h) y) hadd

/-- **Realizable nonzero CE copy-pullback witness via ACTUAL clipped `v65DeepBonusAtQuery`
(`combinedCE_nonzero_copy_pullback_witness`):**
On `V = 2`, `d = 2`, routed singleton `ids = [0, 0, 0]` (`t = 2`, `s = 1`), zero base head
`ℓBase = 0`, `γ = 1`, `w_r = (1, 0)`, `w_k = 0`, `b_k = 0`, `h = 0`, the cross-entropy loss
composed with the ACTUAL clipped `v65DeepBonusAtQuery` has strictly nonzero Fréchet derivative
at `h = 0` (`fderiv ≠ 0`)! -/
theorem combinedCE_nonzero_copy_pullback_witness :
    let ids : ℕ → ℕ := fun _ => 0
    let wr : Fin 2 → ℝ := fun i => if i.val = 0 then 1 else 0
    let wk : Fin 2 → ℝ := fun _ => 0
    let B : Fin 3 → Fin 2 → ℝ := fun _ _ => 0
    let H : ℕ → Fin 2 → ℝ := fun _ _ => 0
    let h0 : Fin 2 → ℝ := fun _ => 0
    let Bactual : (Fin 2 → ℝ) → (Fin 2 → ℝ) := fun x v =>
      v65DeepBonusAtQuery (V := 2) wr wk 0 B 1 H ids 2 v x
    suffixBackoffSpec ids 2 = (some ⟨1, 1⟩, none) ∧
    fderiv ℝ (fun x : Fin 2 → ℝ => ceLoss ((fun _ => 0) + Bactual x) ⟨0, by decide⟩) h0 ≠ 0 := by
  dsimp only
  let ids : ℕ → ℕ := fun _ => 0
  let wr : Fin 2 → ℝ := fun i => if i.val = 0 then 1 else 0
  let wk : Fin 2 → ℝ := fun _ => 0
  let B : Fin 3 → Fin 2 → ℝ := fun _ _ => 0
  let H : ℕ → Fin 2 → ℝ := fun _ _ => 0
  let h0 : Fin 2 → ℝ := fun _ => 0
  let Bactual : (Fin 2 → ℝ) → (Fin 2 → ℝ) := fun x v =>
    v65DeepBonusAtQuery (V := 2) wr wk 0 B 1 H ids 2 v x
  have hplan : suffixBackoffSpec ids 2 = (some ⟨1, 1⟩, none) := by
    unfold suffixBackoffSpec suffixSpecCandidates insertTop2 candBetter suffixMatchLen
    decide
  have hsig0 : sigmoid 0 = 1 / 2 := by unfold sigmoid; norm_num
  have hdotk0 : dotCLM wk h0 = 0 := by simp [dotCLM_apply, wk]
  have hdotr0 : dotCLM wr h0 = 0 := by simp [dotCLM_apply, h0]
  have hprev0 : logPrefixPrev wk 0 H 1 2 = 0 := by
    unfold logPrefixPrev
    have hIoo : Finset.Ioo 1 2 = ∅ := by decide
    rw [hIoo, Finset.sum_empty]
  have hk_gt : (1 / 1000000 : ℝ) < sigmoid (dotCLM wk h0 + 0) := by
    rw [hdotk0, zero_add, hsig0]; norm_num
  have hsum_gt : (-30 : ℝ) < logPrefixPrev wk 0 H 1 2 + Real.log (sigmoid (dotCLM wk h0 + 0)) := by
    rw [hprev0, zero_add, hdotk0, zero_add, hsig0]
    have h1 := Real.one_sub_inv_le_log_of_pos (show (0 : ℝ) < 1 / 2 by norm_num)
    norm_num at h1 ⊢
    linarith
  have hf0 := (v65_deepBonus_actual_fderiv_interior (V := 2) wr wk 0 B 1 H ids 2
    ⟨0, by decide⟩ hplan rfl h0 hk_gt hsum_gt).2
  have hf1 : HasFDerivAt (fun x => Bactual x ⟨1, by decide⟩) (0 : (Fin 2 → ℝ) →L[ℝ] ℝ) h0 :=
    (v65_deepBonus_actual_zero_cases (V := 2) wr wk 0 B 1 H ids 2 ⟨1, by decide⟩ h0).2.1
      (fun c₁ h1 => by rw [hplan] at h1; injection h1 with heq; rw [← heq]; decide)
      (fun _ h2 => by rw [hplan] at h2; injection h2)
  have hDB0 : HasFDerivAt (fun x => Bactual x ⟨0, by decide⟩)
      ((1 / 8 : ℝ) • dotCLM wr) h0 := by
    refine hf0.congr_fderiv ?_
    have hwk0 : dotCLM wk = 0 := by ext u; simp [dotCLM_apply, wk]
    have hba0 : v65SingletonBias B H 2 ⟨1, 1⟩ = 0 := by unfold v65SingletonBias; simp [B]
    ext u
    dsimp only
    rw [hprev0, hba0, hdotk0, hdotr0]
    simp only [Real.exp_zero, zero_add, add_zero, hwk0, smul_zero,
      FunLike.coe_smul, Pi.smul_apply, smul_eq_mul, hsig0]
    ring
  let DB : (Fin 2 → ℝ) →L[ℝ] (Fin 2 → ℝ) :=
    ContinuousLinearMap.pi fun v : Fin 2 => if v.val = 0 then (1 / 8 : ℝ) • dotCLM wr else 0
  have hB : HasFDerivAt Bactual DB h0 := by
    rw [hasFDerivAt_pi]
    intro v
    fin_cases v
    · simpa [DB] using hDB0
    · simpa [DB] using hf1
  have hce := combinedCE_backbone_chain_rule (V := 2) (by decide)
    (fun _ : Fin 2 → ℝ => (fun _ : Fin 2 => (0 : ℝ))) Bactual 0 DB h0 ⟨0, by decide⟩
    (hasFDerivAt_const _ h0) hB
  refine ⟨hplan, ?_⟩
  intro heq
  have hfd := hce.fderiv
  have heq' : fderiv ℝ (fun x : Fin 2 → ℝ => ceLoss ((fun _ : Fin 2 => (0 : ℝ)) + Bactual x) ⟨0, by decide⟩) h0 = 0 := heq
  rw [heq'] at hfd
  have hval := congrArg (fun L : (Fin 2 → ℝ) →L[ℝ] ℝ => L wr) hfd
  have hz : (0 : (Fin 2 → ℝ) →L[ℝ] ℝ) wr = 0 := rfl
  rw [hz] at hval
  have hdw : dotCLM wr wr = 1 := by
    rw [dotCLM_apply, Fin.sum_univ_two]
    simp [wr]
  have h00 : ((0 : Fin 2) = ⟨0, by decide⟩) := rfl
  simp only [zero_add, ContinuousLinearMap.comp_apply, Fin.sum_univ_two, FunLike.coe_add,
    Pi.add_apply, FunLike.coe_smul, Pi.smul_apply, ContinuousLinearMap.proj_apply, smul_eq_mul,
    DB, ContinuousLinearMap.pi_apply, Fin.val_one, one_ne_zero, h00, ↓reduceIte,
    hdw, hz, mul_one, mul_zero, add_zero] at hval
  have hlt1 : softmaxProb ((fun _ : Fin 2 => (0 : ℝ)) + Bactual h0) ⟨0, by decide⟩ < 1 :=
    softmaxProb_lt_one (by decide) _ _
  linarith

/-- Single shared per-sequence pointer-dropout mask (`models_chord_v64.py:682-698`): one
Bernoulli variable `keepPtr : Bool` masks ALL layers `l` and ALL positions `t` together. -/
def seqMaskedBonus (rawBonus : ℕ → ℕ → ℝ) (keepPtr : Bool) (l t : ℕ) : ℝ :=
  if keepPtr then rawBonus l t else 0

/-- **Exact `ptr_drop = 0.5` expectation of an abstract shared-mask raw bonus
(`v64_drop50_expected_raw_bonus`):** holding an abstract `rawBonus` fixed, the two-point
expectation under a single shared Boolean mask equals `rawBonus l t / 2` (strictly less than
`rawBonus l t` when positive). Scope: abstract raw-bonus masking only; does not model the
nonlinear backbone, logits, loss, or gradient expectation under slot masking before `advance()`. -/
theorem v64_drop50_expected_raw_bonus (rawBonus : ℕ → ℕ → ℝ) (l t : ℕ) :
    (1 / 2 : ℝ) * seqMaskedBonus rawBonus true l t +
      (1 / 2 : ℝ) * seqMaskedBonus rawBonus false l t = rawBonus l t / 2 ∧
    (0 < rawBonus l t → rawBonus l t / 2 < rawBonus l t) := by
  unfold seqMaskedBonus
  simp only [↓reduceIte, Bool.false_eq_true, mul_zero, add_zero]
  exact ⟨by ring, fun h => by linarith⟩

end GradientRoutingV65

/-! ### Section 2: Integrated `conjConv4` + `softBall` + Multi-Step `HouseholderDelta` Alignment -/

section MultiStepDeltaAlignment

/-- Actual causal width-4 conjunctive short-convolution channel (`models_chord_v64.py:144-188`),
built directly from `WindowAndPointer.truncCausalConv` (`k = 4, t0 = 0`) and `ArchitectureV64.conj3`. -/
def conjConv4 (wa wb wc : ℕ → ℝ) (m2 m3 : ℝ) (x : ℕ → ℝ) (t : ℕ) : ℝ :=
  conj3 Real.tanh m2 m3
    (truncCausalConv 4 0 t wa x)
    (truncCausalConv 4 0 t wb x)
    (truncCausalConv 4 0 t wc x)

/-- Channelwise causal width-4 conjunctive short convolution on vector streams `ℕ → Fin d → ℝ`. -/
def conjConv4Vec {d : ℕ} (wa wb wc : ℕ → ℝ) (m2 m3 : ℝ)
    (x : ℕ → Fin d → ℝ) (t : ℕ) : Fin d → ℝ :=
  fun j => conjConv4 wa wb wc m2 m3 (fun s => x s j) t

/-- Python-faithful linearly projected, `conjConv4`-convolved, and `F.normalize(..., eps=1e-6)`
Delta key vector (`models_chord_v64.py:290, 304, 315`): projects `x` via `W` BEFORE applying
causal `conjConv4Vec`, then divides by `max(√(normSq u), 10^-6)`. -/
def projConjKey4 {dIn d : ℕ} (W : Fin d → Fin dIn → ℝ) (wa wb wc : ℕ → ℝ) (m2 m3 : ℝ)
    (x : ℕ → Fin dIn → ℝ) (t : ℕ) : Fin d → ℝ :=
  let lin : ℕ → Fin d → ℝ := fun s j => ∑ c : Fin dIn, W j c * x s c
  let u : Fin d → ℝ := conjConv4Vec wa wb wc m2 m3 lin t
  let denom : ℝ := max (√(normSq u)) (1 / 1000000 : ℝ)
  fun j => u j / denom

/-- Python-faithful linearly projected, `conjConv4`-convolved, and `softBall (√m)`-bounded Delta
value vector (`models_chord_v64.py:290, 305, 316`, `models_chord_v62.py:167-171`): projects `x`
via `Wv` BEFORE applying signed causal `conjConv4Vec`, then bounds via `softBall (√m)`
(`‖v_out‖^2 < m`). -/
def projSoftBallVal {dIn m : ℕ} (Wv : Fin m → Fin dIn → ℝ) (wa wb wc : ℕ → ℝ) (m2 m3 : ℝ)
    (x : ℕ → Fin dIn → ℝ) (t : ℕ) : Fin m → ℝ :=
  let lin : ℕ → Fin m → ℝ := fun s i => ∑ c : Fin dIn, Wv i c * x s c
  softBall (√(m : ℝ)) (conjConv4Vec wa wb wc m2 m3 lin t)

/-- **Strict causality & width-4 locality of `conjConv4` (`conjConv4_causal`):**
depends ONLY on `x j` for `j ≤ t` with `t < j + 4`. -/
theorem conjConv4_causal (wa wb wc : ℕ → ℝ) (m2 m3 : ℝ) {x₁ x₂ : ℕ → ℝ} {t : ℕ}
    (hagree : ∀ j, j ≤ t → t < j + 4 → x₁ j = x₂ j) :
    conjConv4 wa wb wc m2 m3 x₁ t = conjConv4 wa wb wc m2 m3 x₂ t := by
  have hconv : ∀ w : ℕ → ℝ, truncCausalConv 4 0 t w x₁ = truncCausalConv 4 0 t w x₂ := fun w => by
    unfold truncCausalConv
    apply Finset.sum_congr rfl
    intro d hd
    rw [Finset.mem_range] at hd
    rw [hagree (0 + t - d) (by omega) (by omega)]
  unfold conjConv4
  rw [hconv wa, hconv wb, hconv wc]

/-- **Honest capability of unshifted lag-0 `conjConv4` (`conjConv4_lag0_can_encode_previous`):**
Because `ConjunctiveShortConv` has width 4, setting anchor tap `wa 1 = 1` (and `0` elsewhere)
with `m2 = m3 = 0` ALREADY reproduces `x (t - 1)` for all `t ≥ 1` without an explicit lag! -/
theorem conjConv4_lag0_can_encode_previous (wb wc x : ℕ → ℝ) {t : ℕ} (ht : 1 ≤ t) :
    conjConv4 (fun i => if i = 1 then 1 else 0) wb wc 0 0 x t = x (t - 1) := by
  unfold conjConv4 conj3 truncCausalConv
  simp only [zero_mul, add_zero]
  have h1_mem : (1 : ℕ) ∈ Finset.range (min 4 (t + 1)) := by
    rw [Finset.mem_range]; omega
  rw [← Finset.add_sum_erase _ _ h1_mem]
  have hrest : ∑ i ∈ (Finset.range (min 4 (t + 1))).erase 1,
      (if i = 1 then (1 : ℝ) else 0) * x (0 + t - i) = 0 := by
    apply Finset.sum_eq_zero
    intro i hi
    have hne : i ≠ 1 := (Finset.mem_erase.mp hi).1
    simp [hne]
  rw [hrest, add_zero]
  simp

/-- 1-step lag-aligned write key sequence (`k_lag(0) = 0`, `k_lag(t + 1) = k(t)`). -/
def laggedKey {d : ℕ} (k : ℕ → Fin d → ℝ) : ℕ → Fin d → ℝ
  | 0 => fun _ => 0
  | t + 1 => k t

/-- First-write suppression (`β_lag(0) = 0`, `β_lag(t + 1) = β(t + 1)`). -/
def laggedBeta (β : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => β (t + 1)

/-- **Exact lag-aligned write-key shift & step-0 suppression (`laggedWriteKey_exact`):** -/
theorem laggedWriteKey_exact {m d : ℕ} (a β : ℕ → ℝ) (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) :
    (∀ t, laggedKey k (t + 1) = k t) ∧
    laggedBeta β 0 = 0 ∧
    deltaRun a (laggedBeta β) (laggedKey k) v 1 = fun _ _ => 0 := by
  refine ⟨fun _ => rfl, rfl, ?_⟩
  funext i j
  simp [deltaRun, deltaStep, laggedBeta, laggedKey]

/-- Exact equivalence `deltaRun = deltaFrom 0`. -/
theorem deltaRun_eq_deltaFrom_zero {m d : ℕ} (a β : ℕ → ℝ) (k : ℕ → Fin d → ℝ)
    (v : ℕ → Fin m → ℝ) (t : ℕ) :
    deltaRun a β k v t = deltaFrom (fun _ _ => 0) a β k v t := by
  induction t with
  | zero => rfl
  | succ n ih =>
    simp only [deltaRun, deltaFrom, ih]

/-- **Exact pre-write multi-step Delta read unroll (`delta_prewrite_read_unroll`):**
Directly from `HouseholderDelta.chunkwise_state_unroll`:
`S_t q = ∑_{r < t} (∏_{r < p < t} a_p) * β_r (v_r - a_r S_r k_r) * ⟨k_r, q⟩`. -/
theorem delta_prewrite_read_unroll {m d : ℕ} (a β : ℕ → ℝ) (k : ℕ → Fin d → ℝ)
    (v : ℕ → Fin m → ℝ) (t : ℕ) (q : Fin d → ℝ) (i : Fin m) :
    matVec (deltaRun a β k v t) q i =
      ∑ r ∈ Finset.range t,
        (∏ p ∈ Finset.Ioo r t, a p) *
          (β r * (v r i - a r * matVec (deltaRun a β k v r) (k r) i)) *
          dot (k r) q := by
  rw [deltaRun_eq_deltaFrom_zero]
  unfold matVec dot
  simp_rw [chunkwise_state_unroll (fun _ _ => 0) a β k v t i, mul_zero, zero_add]
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro r _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  unfold deltaInnov
  rw [← deltaRun_eq_deltaFrom_zero a β k v r]
  unfold matVec
  ring

/-- **Conditional projected-key two-write recurrence identities (`delta_lagged_two_write_separation`):**
Given already-projected orthogonal unit keys `k 0 = e_C`, `k 1 = e_D`, `⟨e_C, e_C⟩ = 1`,
`⟨e_D, e_C⟩ = 0`, unshifted `deltaRun a β k v 2` reads `a 1 * β 0 * v 0` whereas lag-aligned
`deltaRun a (laggedBeta β) (laggedKey k) v 2` reads `β 1 * v 1`.
(See `delta_integrated_conjConv4_separation` below for the full integrated witness deriving
normalized keys via `conjConv4` and bounded values via `softBall` with strict read separation!) -/
theorem delta_lagged_two_write_separation {m d : ℕ} (a β : ℕ → ℝ)
    (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) (eC eD : Fin d → ℝ)
    (hk0 : k 0 = eC) (hk1 : k 1 = eD)
    (hunit : dot eC eC = 1) (horth : dot eD eC = 0) (i : Fin m) :
    matVec (deltaRun a β k v 2) eC i = a 1 * β 0 * v 0 i ∧
    matVec (deltaRun a (laggedBeta β) (laggedKey k) v 2) eC i = β 1 * v 1 i := by
  have hIoo02 : Finset.Ioo 0 2 = {1} := by decide
  have hIoo12 : Finset.Ioo 1 2 = ∅ := by decide
  constructor
  · rw [delta_prewrite_read_unroll]
    rw [Finset.sum_range_succ, Finset.sum_range_one, hIoo02, hIoo12, Finset.prod_singleton,
      Finset.prod_empty, hk0, hk1, hunit, horth]
    have hmv0 : matVec (deltaRun a β k v 0) eC i = 0 := by simp [deltaRun, matVec]
    rw [hmv0]
    ring
  · rw [delta_prewrite_read_unroll]
    rw [Finset.sum_range_succ, Finset.sum_range_one, hIoo02, hIoo12, Finset.prod_singleton,
      Finset.prod_empty]
    simp only [laggedBeta, laggedKey, hk0, hunit, zero_mul, one_mul, mul_one]
    have hmv1 : matVec (deltaRun a (laggedBeta β) (laggedKey k) v 1) eC i = 0 := by
      rw [(laggedWriteKey_exact a β k v).2.2]
      simp [matVec]
    rw [hmv1]
    ring

/-- **Integrated Python-faithful `conjConv4` + `softBall (√2)` + `HouseholderDelta.deltaRun`
separation witness (`delta_integrated_conjConv4_separation`):**
Mirrors `models_chord_v64.py:289–318` and `models_chord_v62.py:167–171` (linear projection BEFORE
`conjConv4Vec`, `F.normalize` dividing by `max(‖u‖, 10^-6)`, and signed `conjConv4Vec` +
`softBall (√2)` on values) on ONE shared 2D stream `x 0 = (1, 0)`, `x 1 = (0, 1)`, `x 2 = (1, 0)`
with `Wk = Wv = I₂`, lag-0 identity `conjConv4` tap `wa 0 = 1`, decay `a = 9/10`, `β = 1`:
1. `projConjKey4` produces exact unit-norm orthogonal keys `k 0 = (1,0), k 1 = (0,1), k 2 = (1,0)`;
2. `projSoftBallVal` produces strictly bounded values `‖v 0‖^2 < 2`, `‖v 1‖^2 < 2`;
3. Unshifted `deltaRun` reads `(9/(10√(3/2)), 0)` while lag-aligned `deltaRun` reads
   `(0, 1/√(3/2)) = v 1`, proving **strictly unequal reads (`r64 ≠ r65`)** AND exact squared
   recovery-error separation **`‖r65 - v 1‖^2 = 0 < 181 / 150 = ‖r64 - v 1‖^2`**! -/
theorem delta_integrated_conjConv4_separation :
    let e0 : Fin 2 → ℝ := fun i => if i.val = 0 then 1 else 0
    let e1 : Fin 2 → ℝ := fun i => if i.val = 1 then 1 else 0
    let x : ℕ → Fin 2 → ℝ := fun t => if t = 1 then e1 else e0
    let I2 : Fin 2 → Fin 2 → ℝ := fun i j => if i = j then 1 else 0
    let wa : ℕ → ℝ := fun i => if i = 0 then 1 else 0
    let k : ℕ → Fin 2 → ℝ := projConjKey4 I2 wa (fun _ => 0) (fun _ => 0) 0 0 x
    let v : ℕ → Fin 2 → ℝ := projSoftBallVal I2 wa (fun _ => 0) (fun _ => 0) 0 0 x
    let a : ℕ → ℝ := fun _ => (9 : ℝ) / 10
    let β : ℕ → ℝ := fun _ => 1
    let r64 : Fin 2 → ℝ := matVec (deltaRun a β k v 2) (k 2)
    let r65 : Fin 2 → ℝ := matVec (deltaRun a (laggedBeta β) (laggedKey k) v 2) (k 2)
    normSq (k 0) = 1 ∧ normSq (k 1) = 1 ∧ normSq (k 2) = 1 ∧
    normSq (v 0) < 2 ∧ normSq (v 1) < 2 ∧
    r64 ≠ r65 ∧
    normSq (fun i => r65 i - v 1 i) = 0 ∧
    normSq (fun i => r64 i - v 1 i) = 181 / 150 ∧
    normSq (fun i => r65 i - v 1 i) < normSq (fun i => r64 i - v 1 i) := by
  dsimp only
  let e0 : Fin 2 → ℝ := fun i => if i.val = 0 then 1 else 0
  let e1 : Fin 2 → ℝ := fun i => if i.val = 1 then 1 else 0
  let x : ℕ → Fin 2 → ℝ := fun t => if t = 1 then e1 else e0
  let I2 : Fin 2 → Fin 2 → ℝ := fun i j => if i = j then 1 else 0
  let wa : ℕ → ℝ := fun i => if i = 0 then 1 else 0
  let k : ℕ → Fin 2 → ℝ := projConjKey4 I2 wa (fun _ => 0) (fun _ => 0) 0 0 x
  let v : ℕ → Fin 2 → ℝ := projSoftBallVal I2 wa (fun _ => 0) (fun _ => 0) 0 0 x
  let a : ℕ → ℝ := fun _ => (9 : ℝ) / 10
  let β : ℕ → ℝ := fun _ => 1
  have hI2_mul : ∀ u : Fin 2 → ℝ, (fun j => ∑ c : Fin 2, I2 j c * u c) = u := by
    intro u; funext j; rw [Fin.sum_univ_two]; fin_cases j <;> simp [I2]
  have hlin_id : (fun s j => ∑ c : Fin 2, I2 j c * x s c) = x := by
    funext s; exact hI2_mul (x s)
  have hconv_id : ∀ t : ℕ, conjConv4Vec wa (fun _ => 0) (fun _ => 0) 0 0 x t = x t := by
    intro t
    funext j
    unfold conjConv4Vec conjConv4 conj3 truncCausalConv
    simp only [zero_mul, add_zero]
    have h0_mem : (0 : ℕ) ∈ Finset.range (min 4 (t + 1)) := by
      rw [Finset.mem_range]; omega
    rw [← Finset.add_sum_erase _ _ h0_mem]
    have hrest : ∑ i ∈ (Finset.range (min 4 (t + 1))).erase 0, wa i * x (0 + t - i) j = 0 := by
      apply Finset.sum_eq_zero
      intro i hi
      have hne : i ≠ 0 := (Finset.mem_erase.mp hi).1
      simp [wa, hne]
    rw [hrest, add_zero]
    simp [wa]
  have hne0 : normSq e0 = 1 := by unfold normSq; rw [Fin.sum_univ_two]; simp [e0]
  have hne1 : normSq e1 = 1 := by unfold normSq; rw [Fin.sum_univ_two]; simp [e1]
  have hk_eq : ∀ t : ℕ, k t = x t := by
    intro t
    unfold k projConjKey4
    dsimp only
    rw [hlin_id, hconv_id t]
    have hnorm : normSq (x t) = 1 := by
      by_cases ht1 : t = 1
      · simp [x, ht1, hne1]
      · simp [x, ht1, hne0]
    rw [hnorm, Real.sqrt_one, max_eq_left (by norm_num : (1 / 1000000 : ℝ) ≤ 1)]
    funext j
    exact div_one (x t j)
  have hk0 : k 0 = e0 := by rw [hk_eq 0]; simp [x]
  have hk1 : k 1 = e1 := by rw [hk_eq 1]; simp [x]
  have hk2 : k 2 = e0 := by rw [hk_eq 2]; simp [x]
  have hunit : dot e0 e0 = 1 := by rw [dot_self, hne0]
  have horth : dot e1 e0 = 0 := by unfold dot; rw [Fin.sum_univ_two]; simp [e0, e1]
  have hsq2_pos : (0 : ℝ) < √(2 : ℝ) := Real.sqrt_pos.mpr (by norm_num)
  have hsq2_sq : (√(2 : ℝ)) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hv0_lt : normSq (v 0) < 2 := by
    have h := softBall_normSq_lt (R := √((2 : ℕ) : ℝ)) (by simp [hsq2_pos])
      (conjConv4Vec wa (fun _ => 0) (fun _ => 0) 0 0 (fun s i => ∑ c : Fin 2, I2 i c * x s c) 0)
    simpa [v, projSoftBallVal, hsq2_sq] using h
  have hv1_lt : normSq (v 1) < 2 := by
    have h := softBall_normSq_lt (R := √((2 : ℕ) : ℝ)) (by simp [hsq2_pos])
      (conjConv4Vec wa (fun _ => 0) (fun _ => 0) 0 0 (fun s i => ∑ c : Fin 2, I2 i c * x s c) 1)
    simpa [v, projSoftBallVal, hsq2_sq] using h
  have hv0_eq : v 0 = fun i => e0 i / √((3 : ℝ) / 2) := by
    funext i
    unfold v projSoftBallVal softBall
    rw [hlin_id, hconv_id 0]
    have hx0 : x 0 = e0 := by simp [x]
    rw [hx0, hne0]
    norm_num [hsq2_sq]
  have hv1_eq : v 1 = fun i => e1 i / √((3 : ℝ) / 2) := by
    funext i
    unfold v projSoftBallVal softBall
    rw [hlin_id, hconv_id 1]
    have hx1 : x 1 = e1 := by simp [x]
    rw [hx1, hne1]
    norm_num [hsq2_sq]
  have hsep : ∀ i : Fin 2,
      matVec (deltaRun a β k v 2) (k 2) i = ((9 : ℝ) / 10) * v 0 i ∧
      matVec (deltaRun a (laggedBeta β) (laggedKey k) v 2) (k 2) i = v 1 i := by
    intro i
    rw [hk2]
    have hs := delta_lagged_two_write_separation a β k v e0 e1 hk0 hk1 hunit horth i
    simpa [a, β] using hs
  have hr65_err : normSq (fun i => matVec (deltaRun a (laggedBeta β) (laggedKey k) v 2) (k 2) i - v 1 i) = 0 := by
    unfold normSq
    rw [Fin.sum_univ_two]
    dsimp only
    rw [(hsep 0).2, (hsep 1).2]
    ring
  have hr64_err_eq : normSq (fun i => matVec (deltaRun a β k v 2) (k 2) i - v 1 i) = 181 / 150 := by
    unfold normSq
    rw [Fin.sum_univ_two]
    dsimp only
    rw [(hsep 0).1, (hsep 1).1, hv0_eq, hv1_eq]
    dsimp only
    have he00 : e0 0 = 1 := rfl
    have he01 : e0 1 = 0 := rfl
    have he10 : e1 0 = 0 := rfl
    have he11 : e1 1 = 1 := rfl
    rw [he00, he01, he10, he11, zero_div, mul_zero, sub_zero, zero_sub, neg_sq, mul_pow]
    simp only [div_pow, one_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3 / 2)]
    norm_num
  have hne_reads : matVec (deltaRun a β k v 2) (k 2) ≠
      matVec (deltaRun a (laggedBeta β) (laggedKey k) v 2) (k 2) := by
    intro heq
    have h0 : (0 : ℝ) = 181 / 150 := by rw [← hr65_err, ← heq, hr64_err_eq]
    norm_num at h0
  have hk0_n : normSq (k 0) = 1 := by rw [hk0, hne0]
  have hk1_n : normSq (k 1) = 1 := by rw [hk1, hne1]
  have hk2_n : normSq (k 2) = 1 := by rw [hk2, hne0]
  exact ⟨hk0_n, hk1_n, hk2_n, hv0_lt, hv1_lt, hne_reads, hr65_err, hr64_err_eq, by linarith⟩

/-- **Multi-step recovery error bound (`delta_lagged_recovery_error_bound`):**
For ANY target write step `r₀ < t`, bounds `|matVec (deltaRun a β k v t) q i - v r₀ i|`
explicitly by (1) decay/write/alignment attenuation error, (2) recurrent interference
`a_{r₀} S_{r₀} k_{r₀}`, and (3) sum of cross-step crosstalk terms `r ≠ r₀`. -/
theorem delta_lagged_recovery_error_bound {m d : ℕ} (a β : ℕ → ℝ)
    (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) {t r₀ : ℕ} (hr₀ : r₀ < t)
    (q : Fin d → ℝ) (i : Fin m) :
    |matVec (deltaRun a β k v t) q i - v r₀ i| ≤
      |((∏ p ∈ Finset.Ioo r₀ t, a p) * β r₀ * dot (k r₀) q - 1) * v r₀ i| +
      |(∏ p ∈ Finset.Ioo r₀ t, a p) * β r₀ * a r₀ *
        matVec (deltaRun a β k v r₀) (k r₀) i * dot (k r₀) q| +
      ∑ r ∈ (Finset.range t).erase r₀,
        |(∏ p ∈ Finset.Ioo r t, a p) *
          (β r * (v r i - a r * matVec (deltaRun a β k v r) (k r) i)) *
          dot (k r) q| := by
  rw [delta_prewrite_read_unroll]
  have hmem : r₀ ∈ Finset.range t := Finset.mem_range.mpr hr₀
  rw [← Finset.add_sum_erase _ _ hmem]
  set D : ℝ := ∏ p ∈ Finset.Ioo r₀ t, a p
  set targetErr : ℝ := (D * β r₀ * dot (k r₀) q - 1) * v r₀ i
  set interf : ℝ := -(D * β r₀ * a r₀ * matVec (deltaRun a β k v r₀) (k r₀) i * dot (k r₀) q)
  set cross : ℝ := ∑ r ∈ (Finset.range t).erase r₀,
    (∏ p ∈ Finset.Ioo r t, a p) *
      (β r * (v r i - a r * matVec (deltaRun a β k v r) (k r) i)) * dot (k r) q
  have hdecomp :
      D * (β r₀ * (v r₀ i - a r₀ * matVec (deltaRun a β k v r₀) (k r₀) i)) * dot (k r₀) q +
        cross - v r₀ i = (targetErr + interf) + cross := by
    dsimp only [targetErr, interf]
    ring
  rw [hdecomp]
  calc |(targetErr + interf) + cross|
      ≤ |targetErr + interf| + |cross| := abs_add_le _ _
    _ ≤ (|targetErr| + |interf|) + |cross| := add_le_add (abs_add_le _ _) le_rfl
    _ ≤ |targetErr| + |interf| +
        ∑ r ∈ (Finset.range t).erase r₀,
          |(∏ p ∈ Finset.Ioo r t, a p) *
            (β r * (v r i - a r * matVec (deltaRun a β k v r) (k r) i)) *
            dot (k r) q| :=
        add_le_add le_rfl (Finset.abs_sum_le_sum_abs _ _)
    _ = |targetErr| +
        |D * β r₀ * a r₀ * matVec (deltaRun a β k v r₀) (k r₀) i * dot (k r₀) q| +
        ∑ r ∈ (Finset.range t).erase r₀,
          |(∏ p ∈ Finset.Ioo r t, a p) *
            (β r * (v r i - a r * matVec (deltaRun a β k v r) (k r) i)) *
            dot (k r) q| := by
        dsimp only [interf]; rw [abs_neg]

/-- **Honest limitation of lag-1 Delta alignment (`delta_lagged_can_hurt_same_position`):**
When the target value sits at the SAME position as its key (`k 0 = e_C, v 0 = v_target` with
`v 1 = 0`), unshifted lag-0 recovers `a 1 * β 0 * v_target ≠ 0`, while lag-aligned returns `0`! -/
theorem delta_lagged_can_hurt_same_position {m d : ℕ} (a β : ℕ → ℝ)
    (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) (eC eD : Fin d → ℝ)
    (hk0 : k 0 = eC) (hk1 : k 1 = eD) (hv1 : v 1 = 0)
    (hunit : dot eC eC = 1) (horth : dot eD eC = 0) (i : Fin m)
    (ha1 : a 1 ≠ 0) (hβ0 : β 0 ≠ 0) (hv0 : v 0 i ≠ 0) :
    matVec (deltaRun a β k v 2) eC i ≠ 0 ∧
    matVec (deltaRun a (laggedBeta β) (laggedKey k) v 2) eC i = 0 := by
  have hsep := delta_lagged_two_write_separation a β k v eC eD hk0 hk1 hunit horth i
  refine ⟨?_, ?_⟩
  · rw [hsep.1]
    exact mul_ne_zero (mul_ne_zero ha1 hβ0) hv0
  · rw [hsep.2, hv1]
    simp

end MultiStepDeltaAlignment

/-! ### Section 3: Checked Initial Packing, Packed FP16 Reversibility, & Integrated Observable Readout -/

section CheckedPackedReversibilityV65

/-- **Exact `BitVec 64` AND `BitVec 32` `SeqSingleShear` bijections parameterized by
`suffixBackoffSpec ids` (`v65_seqShear_exact_64_32`):** covers BOTH 64-bit and 32-bit
modular-lattice rails with deterministic `v6.5` suffix-backoff routing plans. -/
theorem v65_seqShear_exact_64_32 {d : ℕ} (ids : ℕ → ℕ)
    (makeF64 : (ℕ → Option SuffixCandidate × Option SuffixCandidate) → ℕ →
      (Fin d → BitVec 64) → (Fin d → BitVec 64))
    (makeG64 : ℕ → (Fin d → BitVec 64) → (Fin d → BitVec 64))
    (makeF32 : (ℕ → Option SuffixCandidate × Option SuffixCandidate) → ℕ →
      (Fin d → BitVec 32) → (Fin d → BitVec 32))
    (makeG32 : ℕ → (Fin d → BitVec 32) → (Fin d → BitVec 32))
    (L : ℕ) :
    let plan := suffixBackoffSpec ids
    let layers64 : List (SeqShearLayer (Fin d → BitVec 64)) :=
      (List.range L).map (fun i => ⟨makeF64 plan i, makeG64 i⟩)
    let layers32 : List (SeqShearLayer (Fin d → BitVec 32)) :=
      (List.range L).map (fun i => ⟨makeF32 plan i, makeG32 i⟩)
    Function.Bijective (seqShearForward 0 layers64) ∧
    Function.Bijective (seqShearForward 0 layers32) :=
  ⟨seqShearForward_bijective 0 _, seqShearForward_bijective 0 _⟩

/-- Exact IEEE-754 binary16 finite decoder covering ALL finite subnormals (`exp = 0`) and
normals (`1 ≤ exp ≤ 30`, excluding Inf/NaN `exp = 31`). -/
def fp16Val (neg : Bool) (exp : Fin 31) (mant : Fin 1024) : ℝ :=
  let s : ℝ := if neg then -1 else 1
  if exp.val = 0 then
    s * (mant.val : ℝ) / (2 : ℝ) ^ (24 : ℕ)
  else
    s * ((1024 + mant.val : ℕ) : ℝ) * (2 : ℝ) ^ ((exp.val : ℤ) - 25)

/-- **Exact IEEE-754 binary16 Q30 divisibility by 64 (`fp16_decode_q30_multiple64`):**
Every finite IEEE-754 FP16 number (subnormal OR normal, positive OR negative) scaled by
Chord's Q30 factor `2^30` equals an exact integer multiple `64 * m` (`% 64 = 0`). -/
theorem fp16_decode_q30_multiple64 (neg : Bool) (exp : Fin 31) (mant : Fin 1024) :
    ∃ m : ℤ, (2 : ℝ) ^ (30 : ℕ) * fp16Val neg exp mant = ((64 * m : ℤ) : ℝ) ∧
      (64 * m) % 64 = 0 := by
  unfold fp16Val
  set sZ : ℤ := if neg then -1 else 1
  have hs : (if neg then (-1 : ℝ) else 1) = (sZ : ℝ) := by cases neg <;> simp [sZ]
  rw [hs]
  by_cases h0 : exp.val = 0
  · simp only [h0, ↓reduceIte]
    refine ⟨sZ * (mant.val : ℤ), ?_, Int.mul_emod_right 64 _⟩
    push_cast
    ring
  · simp only [h0, ↓reduceIte]
    have hexp1 : 1 ≤ exp.val := by omega
    refine ⟨sZ * ((1024 + mant.val : ℕ) : ℤ) * (2 : ℤ) ^ (exp.val - 1), ?_,
      Int.mul_emod_right 64 _⟩
    have hpow : (2 : ℝ) ^ (30 : ℕ) * (2 : ℝ) ^ ((exp.val : ℤ) - 25) =
        (64 : ℝ) * (2 : ℝ) ^ (exp.val - 1) := by
      have h30 : (2 : ℝ) ^ (30 : ℕ) = (2 : ℝ) ^ (30 : ℤ) := rfl
      rw [h30, ← zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0)]
      have hexp_eq : (30 : ℤ) + ((exp.val : ℤ) - 25) = ((6 + (exp.val - 1) : ℕ) : ℤ) := by
        omega
      rw [hexp_eq, zpow_natCast, pow_add]
      norm_num
    push_cast
    calc (2 : ℝ) ^ (30 : ℕ) * ((sZ : ℝ) * (1024 + (mant.val : ℝ)) * (2 : ℝ) ^ ((exp.val : ℤ) - 25))
        = (sZ : ℝ) * (1024 + (mant.val : ℝ)) * ((2 : ℝ) ^ (30 : ℕ) * (2 : ℝ) ^ ((exp.val : ℤ) - 25)) := by
            ring
      _ = (sZ : ℝ) * (1024 + (mant.val : ℝ)) * ((64 : ℝ) * (2 : ℝ) ^ (exp.val - 1)) := by
            rw [hpow]
      _ = 64 * ((sZ : ℝ) * (1024 + (mant.val : ℝ)) * (2 : ℝ) ^ (exp.val - 1)) := by
            ring

/-- Exact `PackedRailPair` model (`models_chord_v64.py:67-71`): either packed `(U, V : int32, r : uint8 < 64)`
or widened lossless `(u, v : int64)`. -/
inductive PackedRailState (d : ℕ) where
  /-- Packed state sharing low 6 bits `r` across both rails (`9 d` bytes). -/
  | packed (U V : Fin d → BitVec 32) (r : Fin d → BitVec 8) (hr : ∀ i, (r i).toNat < 64)
  /-- Widened `int64` fallback state (`16 d` bytes). -/
  | wide (u v : Fin d → BitVec 64)

/-- Bitwise-OR unpack of one packed rail `(U.signExtend 64 <<< 6) ||| r.zeroExtend 64`
(`models_chord_v64.py:88`). -/
def unpackOneRail {d : ℕ} (U : Fin d → BitVec 32) (r : Fin d → BitVec 8) : Fin d → BitVec 64 :=
  fun i => ((U i).signExtend 64 <<< 6) ||| (r i).zeroExtend 64

/-- Unpack a `PackedRailState` to its exact `BitVec 64` rail pair (`models_chord_v64.py:84-88`). -/
def unpackRailState {d : ℕ} : PackedRailState d → (Fin d → BitVec 64) × (Fin d → BitVec 64)
  | .packed U V r _ => (unpackOneRail U r, unpackOneRail V r)
  | .wide u v => (u, v)

/-- Automatic lossless widening fallback (`models_chord_v64.py:111-117`). -/
def widenRailState {d : ℕ} (st : PackedRailState d) : PackedRailState d :=
  let (u, v) := unpackRailState st
  .wide u v

/-- **Lossless widening fallback (`packedFallback_lossless`):** -/
theorem packedFallback_lossless {d : ℕ} (st : PackedRailState d) :
    unpackRailState (widenRailState st) = unpackRailState st := rfl

/-- Exact signed `int32` range check for a `BitVec 64` quotient `-(2^31) ≤ q.toInt < 2^31`. -/
def inInt32Range (q : BitVec 64) : Bool :=
  decide (-(2 ^ 31 : ℤ) ≤ q.toInt ∧ q.toInt < (2 ^ 31 : ℤ))

/-- Helper: when `dq &&& 63 = 0` and `nxt = U.signExtend 64 + dq.sshiftRight 6` fits in signed
`int32`, `(nxt.truncate 32).signExtend 64 <<< 6 ||| r.zeroExtend 64 = unpack U r + dq`! -/
theorem checkedQuotient_bitvec64_exact (U : BitVec 32) (r : BitVec 8) (dq : BitVec 64)
    (hr : r.toNat < 64)
    (hmod : dq &&& (63 : BitVec 64) = 0)
    (hrange : -(2 ^ 31 : ℤ) ≤ (U.signExtend 64 + dq.sshiftRight 6).toInt ∧
      (U.signExtend 64 + dq.sshiftRight 6).toInt < (2 ^ 31 : ℤ)) :
    let nxt64 := U.signExtend 64 + dq.sshiftRight 6
    (((nxt64.truncate 32).signExtend 64) <<< 6) ||| (r.zeroExtend 64) =
      (((U.signExtend 64) <<< 6) ||| (r.zeroExtend 64)) + dq := by
  dsimp only
  set nxt64 : BitVec 64 := U.signExtend 64 + dq.sshiftRight 6
  have htrunc : (nxt64.truncate 32).signExtend 64 = nxt64 := by
    apply BitVec.eq_of_toInt_eq
    rw [BitVec.toInt_signExtend, show min 64 32 = 32 by decide]
    change (BitVec.setWidth 32 nxt64).toInt.bmod (2 ^ 32) = nxt64.toInt
    rw [BitVec.toInt_setWidth]
    have hnat_int : (nxt64.toNat : ℤ) = nxt64.toInt ∨ (nxt64.toNat : ℤ) = nxt64.toInt + 2 ^ 64 := by
      rw [BitVec.toInt_eq_toNat_cond]
      split_ifs <;> omega
    have hbmod1 : (nxt64.toNat : ℤ).bmod (2 ^ 32) = nxt64.toInt := by
      unfold Int.bmod
      rcases hnat_int with h | h <;> rw [h] <;> norm_num at hrange ⊢ <;> omega
    rw [hbmod1]
    exact Int.bmod_eq_of_le (by omega) (by omega)
  have hsh : (dq.sshiftRight 6) <<< 6 = dq := by
    apply BitVec.eq_of_getElem_eq
    intro i hi
    rw [BitVec.getElem_shiftLeft]
    by_cases h6 : i < 6
    · simp only [h6, decide_true, Bool.not_true, Bool.false_and]
      have hmask : (63 : BitVec 64)[i] = true := by
        rw [BitVec.getElem_eq_testBit_toNat]
        rcases i with _ | _ | _ | _ | _ | _ | k
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
        · omega
      have hand := congrArg (fun x : BitVec 64 => x[i]) hmod
      rw [BitVec.getElem_and, hmask, Bool.and_true] at hand
      have hz : (0 : BitVec 64)[i] = false := by simp
      exact (hand.trans hz).symm
    · simp only [h6, decide_false, Bool.not_false, Bool.true_and, BitVec.getElem_sshiftRight]
      have hsum : 6 + (i - 6) = i := by omega
      simp only [hsum, hi, ↓reduceDIte]
  rw [bitvec64_or_unpack_exact _ _ hr, bitvec64_or_unpack_exact _ _ hr, htrunc]
  have hshift_mul : ∀ x : BitVec 64, x <<< 6 = (64 : BitVec 64) * x := fun x => by
    apply BitVec.eq_of_toNat_eq
    simp [BitVec.toNat_shiftLeft, BitVec.toNat_mul, Nat.shiftLeft_eq, Nat.mul_comm]
  have h64_dq : (64 : BitVec 64) * dq.sshiftRight 6 = dq := by
    rw [← hshift_mul, hsh]
  have hmul : (64 : BitVec 64) * nxt64 = (64 : BitVec 64) * U.signExtend 64 + dq := by
    dsimp only [nxt64]
    rw [mul_add, h64_dq]
  rw [← hshift_mul, hshift_mul, hmul]
  abel

/-- Implementation-faithful checked initial packing (`models_chord_v64.py:383–399`):
checks identical low-6-bit residues (`u i &&& 63 = v i &&& 63`) and signed `int32` range of BOTH
initial quotients `(u i - r i) >>> 6` and `(v i - r i) >>> 6`, falling back losslessly to
`.wide u v` if any coordinate fails. -/
def checkedPackInitial {d : ℕ} (u v : Fin d → BitVec 64) : PackedRailState d :=
  if ∀ i : Fin d,
      u i &&& (63 : BitVec 64) = v i &&& (63 : BitVec 64) ∧
      -(2 ^ 31 : ℤ) ≤ ((u i - (u i &&& (63 : BitVec 64))).sshiftRight 6).toInt ∧
      ((u i - (u i &&& (63 : BitVec 64))).sshiftRight 6).toInt < (2 ^ 31 : ℤ) ∧
      -(2 ^ 31 : ℤ) ≤ ((v i - (v i &&& (63 : BitVec 64))).sshiftRight 6).toInt ∧
      ((v i - (v i &&& (63 : BitVec 64))).sshiftRight 6).toInt < (2 ^ 31 : ℤ) then
    let qu : Fin d → BitVec 32 := fun i => ((u i - (u i &&& (63 : BitVec 64))).sshiftRight 6).truncate 32
    let qv : Fin d → BitVec 32 := fun i => ((v i - (v i &&& (63 : BitVec 64))).sshiftRight 6).truncate 32
    let r : Fin d → BitVec 8 := fun i => (u i &&& (63 : BitVec 64)).truncate 8
    .packed qu qv r (fun i => by
      have hlt : (u i &&& (63 : BitVec 64)).toNat < 64 := by
        rw [BitVec.toNat_and]
        have h63 : (63 : BitVec 64).toNat = 63 := by decide
        rw [h63]
        have := Nat.and_le_right (n := (u i).toNat) (m := 63)
        omega
      change (BitVec.setWidth 8 (u i &&& (63 : BitVec 64))).toNat < 64
      rw [BitVec.toNat_setWidth]
      omega)
  else
    .wide u v

private theorem low6_sub_and_zero (x : BitVec 64) :
    (x - (x &&& (63 : BitVec 64))) &&& (63 : BitVec 64) = 0 := by
  apply BitVec.eq_of_toNat_eq
  have hr : (x &&& (63 : BitVec 64)).toNat = x.toNat % 64 := by
    rw [BitVec.toNat_and, show (63 : BitVec 64).toNat = 2 ^ 6 - 1 by decide,
      Nat.and_two_pow_sub_one_eq_mod]
  have hsub : (x - (x &&& (63 : BitVec 64))).toNat = x.toNat - x.toNat % 64 := by
    rw [BitVec.toNat_sub, hr]
    have hlt : x.toNat < 2 ^ 64 := x.isLt
    have hle : x.toNat % 64 ≤ x.toNat := Nat.mod_le _ _
    omega
  rw [BitVec.toNat_and, hsub, show (63 : BitVec 64).toNat = 2 ^ 6 - 1 by decide,
    Nat.and_two_pow_sub_one_eq_mod, show (0 : BitVec 64).toNat = 0 by decide]
  omega

private theorem checkedPackInitial_coord (x : BitVec 64)
    (hrange : -(2 ^ 31 : ℤ) ≤ ((x - (x &&& (63 : BitVec 64))).sshiftRight 6).toInt ∧
      ((x - (x &&& (63 : BitVec 64))).sshiftRight 6).toInt < (2 ^ 31 : ℤ)) :
    let r8 : BitVec 8 := (x &&& (63 : BitVec 64)).truncate 8
    let q32 : BitVec 32 := ((x - (x &&& (63 : BitVec 64))).sshiftRight 6).truncate 32
    ((q32.signExtend 64) <<< 6) ||| (r8.zeroExtend 64) = x := by
  dsimp only
  set r64 : BitVec 64 := x &&& (63 : BitVec 64)
  set r8 : BitVec 8 := r64.truncate 8
  have hr64_lt : r64.toNat < 64 := by
    rw [BitVec.toNat_and, show (63 : BitVec 64).toNat = 2 ^ 6 - 1 by decide,
      Nat.and_two_pow_sub_one_eq_mod]
    exact Nat.mod_lt _ (by decide)
  have hr8_lt : r8.toNat < 64 := by
    change (BitVec.setWidth 8 r64).toNat < 64
    rw [BitVec.toNat_setWidth]
    omega
  have hr8_ext : r8.zeroExtend 64 = r64 := by
    apply BitVec.eq_of_toNat_eq
    change (BitVec.setWidth 64 (BitVec.setWidth 8 r64)).toNat = r64.toNat
    rw [BitVec.toNat_setWidth, BitVec.toNat_setWidth]
    omega
  have h0ext : (0 : BitVec 32).signExtend 64 = (0 : BitVec 64) := by decide
  have hmod : (x - r64) &&& (63 : BitVec 64) = 0 := low6_sub_and_zero x
  have hchk := checkedQuotient_bitvec64_exact (0 : BitVec 32) r8 (x - r64) hr8_lt hmod
    (by simpa [h0ext] using hrange)
  simp only [h0ext, zero_add] at hchk
  rw [hchk]
  have h0sh : ((0 : BitVec 64) <<< 6) ||| r8.zeroExtend 64 = r64 := by
    rw [hr8_ext]
    apply BitVec.eq_of_toNat_eq
    simp
  rw [h0sh]
  abel

/-- **Exact round-trip of checked initial packing (`checkedPackInitial_exact`):**
Unpacking `checkedPackInitial u v` recovers `(u, v)` with zero bit flips whether the pair stays
packed (`9 d` bytes) OR automatically widens to `wide` (`16 d` bytes)! -/
theorem checkedPackInitial_exact {d : ℕ} (u v : Fin d → BitVec 64) :
    unpackRailState (checkedPackInitial u v) = (u, v) := by
  unfold checkedPackInitial
  split_ifs with hok
  · simp only [unpackRailState]
    ext i : 2
    · exact checkedPackInitial_coord (u i) ⟨(hok i).2.1, (hok i).2.2.1⟩
    · dsimp only [unpackOneRail]
      have hreq : u i &&& (63 : BitVec 64) = v i &&& (63 : BitVec 64) := (hok i).1
      rw [hreq]
      exact checkedPackInitial_coord (v i) ⟨(hok i).2.2.2.1, (hok i).2.2.2.2⟩
  · rfl

/-- Implementation-faithful checked rail update (`models_chord_v64.py:91–117`):
checks `(dq i &&& 63 = 0)` AND signed `int32` quotient range for all `i : Fin d`; updates
packed `BitVec 32` quotients if safe, and otherwise widens losslessly to `BitVec 64`! -/
def checkedUpdateRail {d : ℕ} (st : PackedRailState d) (updateU : Bool)
    (dq : Fin d → BitVec 64) : PackedRailState d :=
  match st with
  | .wide u v =>
    if updateU then .wide (fun i => u i + dq i) v else .wide u (fun i => v i + dq i)
  | .packed U V r hr =>
    let cur := if updateU then U else V
    if ∀ i : Fin d,
        dq i &&& (63 : BitVec 64) = 0 ∧
        -(2 ^ 31 : ℤ) ≤ ((cur i).signExtend 64 + (dq i).sshiftRight 6).toInt ∧
        ((cur i).signExtend 64 + (dq i).sshiftRight 6).toInt < (2 ^ 31 : ℤ) then
      let nxt : Fin d → BitVec 32 := fun i => ((cur i).signExtend 64 + (dq i).sshiftRight 6).truncate 32
      if updateU then .packed nxt V r hr else .packed U nxt r hr
    else
      let u := unpackOneRail U r
      let v := unpackOneRail V r
      if updateU then .wide (fun i => u i + dq i) v else .wide u (fun i => v i + dq i)

/-- **Checked packed update commutes identically with unpacked `BitVec 64` addition
(`checkedPackedUpdate_commutes_unpacked`):** holds unconditionally whether the update stays
packed OR triggers automatic lossless fallback to `wide`! -/
theorem checkedPackedUpdate_commutes_unpacked {d : ℕ} (st : PackedRailState d) (updateU : Bool)
    (dq : Fin d → BitVec 64) :
    unpackRailState (checkedUpdateRail st updateU dq) =
      let (u, v) := unpackRailState st
      if updateU then (u + dq, v) else (u, v + dq) := by
  cases st with
  | wide u v =>
    cases updateU <;> rfl
  | packed U V r hr =>
    cases updateU
    · unfold checkedUpdateRail
      dsimp only
      simp only [Bool.false_eq_true, ↓reduceIte]
      split_ifs with hok
      · simp only [unpackRailState]
        congr 1
        funext i
        have hi := hok i
        exact checkedQuotient_bitvec64_exact (V i) (r i) (dq i) (hr i) hi.1 ⟨hi.2.1, hi.2.2⟩
      · rfl
    · unfold checkedUpdateRail
      dsimp only
      simp only [↓reduceIte]
      split_ifs with hok
      · simp only [unpackRailState]
        congr 1
        funext i
        have hi := hok i
        exact checkedQuotient_bitvec64_exact (U i) (r i) (dq i) (hr i) hi.1 ⟨hi.2.1, hi.2.2⟩
      · rfl

/-- One checked packed `SeqSingleShear` forward step (`models_chord_v64.py:402-412`). -/
def packedSeqShearStep {d : ℕ} (idx : ℕ) (layer : SeqShearLayer (Fin d → BitVec 64))
    (st : PackedRailState d) : PackedRailState d :=
  let (u, v) := unpackRailState st
  if idx % 2 = 0 then
    let f := layer.F v
    let g := layer.G (v + f)
    checkedUpdateRail st true (f + g)
  else
    let f := layer.F u
    let g := layer.G (u + f)
    checkedUpdateRail st false (f + g)

/-- One checked packed `SeqSingleShear` inverse step (`models_chord_v64.py:749-760`). -/
def packedSeqShearStepInv {d : ℕ} (idx : ℕ) (layer : SeqShearLayer (Fin d → BitVec 64))
    (st : PackedRailState d) : PackedRailState d :=
  let (u, v) := unpackRailState st
  if idx % 2 = 0 then
    let f := layer.F v
    let g := layer.G (v + f)
    checkedUpdateRail st true (-(f + g))
  else
    let f := layer.F u
    let g := layer.G (u + f)
    checkedUpdateRail st false (-(f + g))

/-- Multi-layer checked packed forward pass (`packedAdvance`). -/
def packedAdvance {d : ℕ} (startIdx : ℕ) :
    List (SeqShearLayer (Fin d → BitVec 64)) → PackedRailState d → PackedRailState d
  | [], st => st
  | layer :: rest, st => packedAdvance (startIdx + 1) rest (packedSeqShearStep startIdx layer st)

/-- Multi-layer checked packed reverse pass (`packedInvert`). -/
def packedInvert {d : ℕ} (startIdx : ℕ) :
    List (SeqShearLayer (Fin d → BitVec 64)) → PackedRailState d → PackedRailState d
  | [], st => st
  | layer :: rest, st => packedSeqShearStepInv startIdx layer (packedInvert (startIdx + 1) rest st)

/-- **Central checked-packed commutation theorem (`packedAdvance_eq_wideAdvance`):**
`unpackRailState (packedAdvance startIdx layers st) = seqShearForward startIdx layers (unpackRailState st)`
for arbitrary depth `L`, including any combination of packed updates and automatic `int64` fallbacks! -/
theorem packedAdvance_eq_wideAdvance {d : ℕ} (startIdx : ℕ)
    (layers : List (SeqShearLayer (Fin d → BitVec 64))) (st : PackedRailState d) :
    unpackRailState (packedAdvance startIdx layers st) =
      seqShearForward startIdx layers (unpackRailState st) := by
  induction layers generalizing startIdx st with
  | nil => rfl
  | cons layer rest ih =>
    simp only [packedAdvance, seqShearForward]
    rw [ih]
    congr 1
    unfold packedSeqShearStep seqShearStepFwd seqShearEvenFwd seqShearOddFwd seqShearDelta
    rcases hu : unpackRailState st with ⟨u, v⟩
    by_cases hev : startIdx % 2 = 0
    · simp only [hev, ↓reduceIte]
      rw [checkedPackedUpdate_commutes_unpacked, hu]
      simp only [↓reduceIte]
    · simp only [hev, ↓reduceIte]
      rw [checkedPackedUpdate_commutes_unpacked, hu]
      simp only [Bool.false_eq_true, ↓reduceIte]

theorem packedInvert_eq_wideInvert {d : ℕ} (startIdx : ℕ)
    (layers : List (SeqShearLayer (Fin d → BitVec 64))) (st : PackedRailState d) :
    unpackRailState (packedInvert startIdx layers st) =
      seqShearReverse startIdx layers (unpackRailState st) := by
  induction layers generalizing startIdx st with
  | nil => rfl
  | cons layer rest ih =>
    simp only [packedInvert, seqShearReverse]
    unfold packedSeqShearStepInv seqShearStepRev seqShearEvenRev seqShearOddRev seqShearDelta
    rw [ih]
    rcases hu : seqShearReverse (startIdx + 1) rest (unpackRailState st) with ⟨u, v⟩
    by_cases hev : startIdx % 2 = 0
    · simp only [hev, ↓reduceIte]
      rw [checkedPackedUpdate_commutes_unpacked, ih, hu]
      simp only [↓reduceIte]
      congr 1; abel
    · simp only [hev, ↓reduceIte]
      rw [checkedPackedUpdate_commutes_unpacked, ih, hu]
      simp only [Bool.false_eq_true, ↓reduceIte]
      congr 1; abel

/-- **Unpacked reverse-after-forward recovery (`v65_invert_advance`):**
Evaluating `packedAdvance` followed by `packedInvert` (with the identical saved
`suffixBackoffSpec` route plan and deterministic layer recomputation) recovers the exact unpacked
`BitVec 64` rail pair with `0` bit flips (note: a `.wide` fallback tag may persist across
reversal while the unpacked 64-bit rail values match identically). -/
theorem v65_invert_advance {d : ℕ} (startIdx : ℕ) (ids : ℕ → ℕ)
    (makeF : (ℕ → Option SuffixCandidate × Option SuffixCandidate) → ℕ →
      (Fin d → BitVec 64) → (Fin d → BitVec 64))
    (makeG : ℕ → (Fin d → BitVec 64) → (Fin d → BitVec 64))
    (L : ℕ) (st : PackedRailState d) :
    let layers : List (SeqShearLayer (Fin d → BitVec 64)) :=
      (List.range L).map (fun i => ⟨makeF (suffixBackoffSpec ids) i, makeG i⟩)
    unpackRailState (packedInvert startIdx layers (packedAdvance startIdx layers st)) =
      unpackRailState st := by
  dsimp only
  rw [packedInvert_eq_wideInvert, packedAdvance_eq_wideAdvance]
  exact seqShearReverse_comp_forward startIdx _ (unpackRailState st)

/-- **Unpacked forward-after-reverse recovery (`v65_advance_invert`):**
Complementary direction completing two-sided unpacked bit-exact bijectivity under identical saved
`suffixBackoffSpec` route metadata (again up to representation widening tag). -/
theorem v65_advance_invert {d : ℕ} (startIdx : ℕ) (ids : ℕ → ℕ)
    (makeF : (ℕ → Option SuffixCandidate × Option SuffixCandidate) → ℕ →
      (Fin d → BitVec 64) → (Fin d → BitVec 64))
    (makeG : ℕ → (Fin d → BitVec 64) → (Fin d → BitVec 64))
    (L : ℕ) (st : PackedRailState d) :
    let layers : List (SeqShearLayer (Fin d → BitVec 64)) :=
      (List.range L).map (fun i => ⟨makeF (suffixBackoffSpec ids) i, makeG i⟩)
    unpackRailState (packedAdvance startIdx layers (packedInvert startIdx layers st)) =
      unpackRailState st := by
  dsimp only
  rw [packedAdvance_eq_wideAdvance, packedInvert_eq_wideInvert]
  exact seqShearForward_comp_reverse startIdx _ (unpackRailState st)

/-- Q30 rail midpoint dequantization followed by terminal normalization `normF`
(`models_chord_v64.py:767-768`: `norm_f((u + v) * 0.5)` on flattened `(T, d)` Q30 rails). -/
def dequantRailMean {T d : ℕ} (normF : (Fin d → ℝ) → Fin d → ℝ)
    (pair : (Fin (T * d) → BitVec 64) × (Fin (T * d) → BitVec 64)) (pos : ℕ) : Fin d → ℝ :=
  if hpos : pos < T then
    normF (fun j =>
      let idx : Fin (T * d) := ⟨pos * d + j.val, by
        have h1 : (pos + 1) * d ≤ T * d := Nat.mul_le_mul_right d hpos
        have h2 : pos * d + d = (pos + 1) * d := by ring
        omega⟩
      (((pair.1 idx).toInt : ℝ) + ((pair.2 idx).toInt : ℝ)) / (2 * (2 : ℝ) ^ (30 : ℕ)))
  else
    fun _ => 0

/-- Actual `Chord v6.5` terminal readout on unpacked Q30 rails `(u, v)`:
derives terminal normalized states `H_end = dequantRailMean normF (u, v)` and finite-sigmoid
retention `k_end s = σ(w_k^T H_end s + b_k)`, then evaluates `W_head H_end t + v65DeepBonus`. -/
def v65TerminalReadout {T V d : ℕ}
    (normF : (Fin d → ℝ) → Fin d → ℝ)
    (Whead : Fin V → Fin d → ℝ)
    (wr wk : Fin d → ℝ) (bk : ℝ) (B : Fin 3 → Fin 2 → ℝ) (γ : ℝ)
    (ids : ℕ → ℕ) (t : ℕ)
    (pair : (Fin (T * d) → BitVec 64) × (Fin (T * d) → BitVec 64)) : Fin V → ℝ :=
  let H_end := dequantRailMean (T := T) (d := d) normF pair
  let k_end : ℕ → ℝ := fun s => sigmoid (dotCLM wk (H_end s) + bk)
  fun v => (∑ i : Fin d, Whead v i * H_end t i) + v65DeepBonus wr B γ H_end k_end ids t v

/-- Integrated `Chord v6.5` execution + observable terminal readout:
1. Packs initial Q30 rails `(u0, v0)` via `checkedPackInitial`,
2. Advances through `L` reversible `SeqSingleShear` layers bound to `suffixBackoffSpec ids`,
3. Evaluates the actual observable `v65TerminalReadout` on `unpackRailState endState`,
returning BOTH the preserved `endState` AND the observable `logits : Fin V → ℝ`. -/
def v65RunAndRead {T V d : ℕ}
    (startIdx : ℕ) (ids : ℕ → ℕ) (t : ℕ)
    (makeF : (ℕ → Option SuffixCandidate × Option SuffixCandidate) → ℕ →
      (Fin (T * d) → BitVec 64) → (Fin (T * d) → BitVec 64))
    (makeG : ℕ → (Fin (T * d) → BitVec 64) → (Fin (T * d) → BitVec 64))
    (L : ℕ)
    (normF : (Fin d → ℝ) → Fin d → ℝ)
    (Whead : Fin V → Fin d → ℝ)
    (wr wk : Fin d → ℝ) (bk : ℝ) (B : Fin 3 → Fin 2 → ℝ) (γ : ℝ)
    (u0 v0 : Fin (T * d) → BitVec 64) :
    PackedRailState (T * d) × (Fin V → ℝ) :=
  let layers : List (SeqShearLayer (Fin (T * d) → BitVec 64)) :=
    (List.range L).map (fun i => ⟨makeF (suffixBackoffSpec ids) i, makeG i⟩)
  let st0 := checkedPackInitial u0 v0
  let endState := packedAdvance startIdx layers st0
  let logits := v65TerminalReadout normF Whead wr wk bk B γ ids t (unpackRailState endState)
  (endState, logits)

/-- **Integrated observable terminal readout & reversible state recovery
(`v65_run_and_read_reversible`):**
Replaces the vacuous readout stub with an actual end-to-end execution theorem on `v65RunAndRead`:
1. The returned observable `logits` equal `forward65 inp` for an `ImplementationDerived` terminal
   bundle whose `H_end` is computed directly from `seqShearForward startIdx layers (u0, v0)`
   (independent of whether checked packing stayed packed or widened);
2. Applying `packedInvert startIdx layers endState` (with identical saved `suffixBackoffSpec ids`
   route metadata and ZERO readout inputs) recovers `(u0, v0)` identically with `0` bit flips! -/
theorem v65_run_and_read_reversible {T V d : ℕ}
    (startIdx : ℕ) (ids : ℕ → ℕ) (t : ℕ)
    (makeF : (ℕ → Option SuffixCandidate × Option SuffixCandidate) → ℕ →
      (Fin (T * d) → BitVec 64) → (Fin (T * d) → BitVec 64))
    (makeG : ℕ → (Fin (T * d) → BitVec 64) → (Fin (T * d) → BitVec 64))
    (L : ℕ)
    (normF : (Fin d → ℝ) → Fin d → ℝ)
    (Whead : Fin V → Fin d → ℝ)
    (wr wk : Fin d → ℝ) (bk : ℝ) (B : Fin 3 → Fin 2 → ℝ) (γ : ℝ)
    (u0 v0 : Fin (T * d) → BitVec 64) :
    let layers : List (SeqShearLayer (Fin (T * d) → BitVec 64)) :=
      (List.range L).map (fun i => ⟨makeF (suffixBackoffSpec ids) i, makeG i⟩)
    let res := v65RunAndRead startIdx ids t makeF makeG L normF Whead wr wk bk B γ u0 v0
    let H_end := dequantRailMean (T := T) (d := d) normF (seqShearForward startIdx layers (u0, v0))
    let k_end : ℕ → ℝ := fun s => sigmoid (dotCLM wk (H_end s) + bk)
    let inp : SharedForwardInput V d := {
      ids := ids
      t := t
      baseLogit := fun v => ∑ i : Fin d, Whead v i * H_end t i
      E0 := fun _ _ => 0
      H := H_end
      keep64 := fun _ => sigmoid 0
      keep65 := k_end
      boost64 := fun _ => 0
      γ65 := γ
      readWeight65 := wr
      B65 := B
    }
    ImplementationDerived inp ∧
    (∀ v : Fin V, res.2 v = forward65 inp v) ∧
    unpackRailState (packedInvert startIdx layers res.1) = (u0, v0) := by
  dsimp only
  set layers : List (SeqShearLayer (Fin (T * d) → BitVec 64)) :=
    (List.range L).map (fun i => ⟨makeF (suffixBackoffSpec ids) i, makeG i⟩)
  have hunp_end : unpackRailState (packedAdvance startIdx layers (checkedPackInitial u0 v0)) =
      seqShearForward startIdx layers (u0, v0) := by
    rw [packedAdvance_eq_wideAdvance, checkedPackInitial_exact]
  refine ⟨?_, ?_, ?_⟩
  · refine ⟨⟨fun _ _ => 0, fun _ => rfl⟩, ⟨Whead, fun _ => rfl⟩,
      ⟨fun _ => 0, 0, fun _ => by simp⟩,
      ⟨wk, bk, fun s => ?_⟩⟩
    simp [dotCLM_apply]
  · intro v
    unfold v65RunAndRead v65TerminalReadout forward65
    dsimp only
    rw [hunp_end]
  · unfold v65RunAndRead
    dsimp only
    rw [packedInvert_eq_wideInvert, hunp_end, seqShearReverse_comp_forward]

end CheckedPackedReversibilityV65

end Chord
