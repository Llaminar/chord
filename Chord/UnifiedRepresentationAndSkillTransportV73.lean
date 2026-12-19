-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.OneShotKLDBoundsQwen35V73
import Chord.OneShotKLDBoundsQwen25DenseV73
import Chord.NemoChonkNanoTransportV73
import Chord.DeepSeekV41OneShotBoundsV73
import Chord.Qwen38FlashNextTransportV73

/-!
# Chord v7.3 Module #37 — Unified Representations, Cross-Architecture Morphisms, and Skill Porting

Formal foundation for the Grand-Unification Capstone across all five frontier model lanes
(`Chord.V73.OneShotQwen35`, `Chord.V73.OneShotQwen25Dense`, `Chord.V73.NemoChonkNano`,
`Chord.V73.DeepSeekV41`, and `Chord.V73.Qwen38FlashNext`):

1. **Five-Lane Arithmetic Unification (`fiveLaneLedger`)**: Axiom-free kernel `decide` witness
   verifying selected integer parameter and memory ledgers across all five architectures:
   Qwen 3.5 (`0.8B` teacher and `4B` four-tier Candidate 4A), Qwen 2.5 Dense (`0.5B`/`1.5B`/`3B`/`7B`),
   NemoChonk Nano main-text total (`95,192,439,007`) and active (`6,759,733,471`) parameters,
   DeepSeek v4.1 nominal `552B + 196B = 748B` split, `196,613,849,600` Engram scalar parameters,
   and `880,802,304`-byte four-bank memory at `T = 1,048,576, b = 384`, and Qwen3.8-Flash-Next
   total (`179,999,981,424`) and active (`6,671,300,480`) parameters.
2. **Gauge-Equivariant Logit-Tangent / Fisher–Rao Geometry (`UR02`–`UR09`)**:
   - `shiftEquivalence`: `ShiftEquivalent` (`∃ c, ∀ i, s i = c + z i`) is an equivalence relation.
   - `fisherShift`: For `0 < n`, `softmaxVar` is invariant under independent additive shifts on
     logits and tangent perturbations.
   - `centerSpectrum`: For `0 < n`, rowwise additive shifts leave `center Z` and `svdSingVal (center Z)`
     unchanged.
   - `zeroKLIffShift`: For `0 < n`, `klSoftmax z s = 0 ↔ ShiftEquivalent z s`.
   - `clampScaleTransport`: Positive scaling `a > 0` transports NemoChonk's `clampedReLUSq (a * C) (a * u) = a ^ 2 * clampedReLUSq C u`.
   - `expertPermutation`: MoE weighted sums over any finite index type are invariant under jointly
     permuting expert weights and outputs.
   - `consensusObservation`: For `0 < k` and doubly stochastic `H`, the consensus projector
     `P = meanProjRect k` satisfies `P * (H * X) = P * X`, `H * (P * X) = P * X`, and
     `frobSqRect (H * X - P * X) ≤ frobSqRect (X - P * X)`.
   - `unifiedFisherCap`: For `0 < n`, `0 < R`, and `diamLe u R`, combines the two-sided Fisher
     sandwich `phi (-R) * softmaxVar z u ≤ klSoftmax z (z + u)` with the minimum of the Fisher
     upper bound `phi R * softmaxVar z u` and the global oscillation cap
     `log ((exp R - 1) / R) - 1 + R / (exp R - 1)`.
3. **Morphisms and Terminal Composition (`UR10`–`UR13`)**:
   - `composeDefect`: Exact two-stage defect factorization on additive commutative groups for an
     additive homomorphism `g : Y →+ Z`.
   - `suffixSourceGram`: Connects `terminalUnroll` backward-composed additive suffix propagation on
     an additive commutative group `E` through an additive terminal map `W : E →+ RVec n` directly
     into the exact signed Fisher covariance Gram.
   - `partitionKLChain`: For surjective `f` and strictly positive normalized distributions `prob p`,
     `prob q`, proves the exact coarse/conditional KL decomposition `divg p q = divg (mass f p)
     (mass f q) + ∑ j, mass f p j * condCellKL f p q j`, nonnegativity of every `condCellKL f p q j`,
     and the data-processing inequality `divg (mass f p) (mass f q) ≤ divg p q`.
   - `tiedIncrement`: Exact bilinear increment factorization `F k - E h = (F - E) h + F (k - h)`
     and two-source signed Fisher variance decomposition.
4. **Spectral Skill Isolation and Protected Fitting (`UR14`–`UR21`)**:
   - `carrierCongruence`: Simultaneous congruence invariance `quad (Lᵀ * P * L) x = quad P (L x)`.
   - `whitenedRayleigh`: Exact generalized Rayleigh-quotient maximum and attainment via whitening
     `Lᵀ H L = 1`, right inverse `L * Linv = 1`, and orthonormal eigenbasis witness `U`.
   - `kyFanIsolation`: For an orthonormal eigenbasis `Uᵀ U = 1` of `C` and a threshold-separated top
     set `S` with nonnegative threshold `0 ≤ τ`, bounds every orthonormal frame of width `r ≤ S.card`
     by `∑ i ∈ S, μ i`, with attainment at width `S.card`.
   - `protectedIff` and `protectedProjectionMinimum`: Given `B * P = 0` and
     `∀ v, B.mulVec v = 0 → P.mulVec v = v`, establishes exact protected feasibility
     `(∃ v, A.mulVec v = y ∧ B.mulVec v = 0) ↔ ∃ u, (A * P).mulVec u = y` and, given the projected
     normal equations `(A * P)ᵀ (y - (A * P) d) = 0`, the `IsLeast` protected least-squares minimum.
   - `hardSkillSchur`: Given `PSD H`, `H * K = 1`, and `C * K * Cᵀ * D = 1`, proves global `IsLeast`
     optimality of `quad H x` over `{x | C.mulVec x = b}`, attained at `x_* = (K * Cᵀ * D).mulVec b`.
   - `budgetOptimal` and `paretoOrder`: Exact KKT sufficiency for base-budgeted skill fitting
     (`baseCost B x ≤ t`) and general Pareto monotonicity across penalty weights `0 ≤ a < c`.
5. **Certified Upper Bounds, Obstructions, and Lossless Portability (`UR22`–`UR29`)**:
   - `parallelSumMinimum`: Given `PSD P`, `PSD Q`, and `(P + Q).mulVec d = P.mulVec a`, proves exact
     two-metric parallel-sum `IsLeast` optimality and quadratic optimality gap.
   - `dualBridge`: Orthogonal dual lower-bound witness `2 ⟨w, y⟩ - normSq w ≤ normSq (y - D v)`
     for any `Dᵀ w = 0`.
   - `weightedSkillCertificate`: Exact-real weighted multi-observation Fisher certificate (`0 < n`)
     summing `terminalCertificate` across nonnegative weights under per-observation diameter and
     Fisher remainder bounds.
   - `baseKernelZeroKL`: Under `0 < n`, strictly positive weights `0 < w i`, and an exact finite
     Fisher identity `baseCost B θ = ∑ i, w i * softmaxVar (Z i) (U i)`, proves
     `B.mulVec θ = 0 ↔ ∑ i, w i * klSoftmax (Z i) (Z i + U i) = 0`.
   - `jointOverlapFloor`: Combines `dualBridge` and `nonlinearTransfer` into a finite-remainder
     overlap obstruction lower bound.
   - `incrementRankFloor`: Centered Eckart–Young KL lower bound for rank-bounded skill increments
     `rank (center (Z_θ - Z_0)) ≤ s.card`.
   - `collisionFiberFloor`: For surjective `f : Fin N → Fin K`, strictly positive weights `0 < w i`,
     and strictly positive normalized distributions `prob (p i)`, `prob (r j)`, proves the exact
     fiberwise weighted barycenter KL decomposition and lower bound.
   - `losslessAffinePortIff`: For `0 < n`, strictly positive skill/base weights, a matrix `P`
     mapping into and fixing `ker B` (`B * P = 0` and `∀ v, B.mulVec v = 0 → P.mulVec v = v`), and
     supplied exact finite skill/base Fisher identities for every `θ`, simultaneous zero weighted
     skill and base KL is achievable iff `∃ v, (A * P).mulVec v = y`.

All analytic theorems are exact-real (`noncomputable`) statements verified at `trustLevel = 0`
using only standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`); `fiveLaneLedger`
depends on zero axioms. Empirical measurements and floating-point compiler execution remain
conditional on their runtime witnesses.
-/

namespace Chord.V73.UnifiedRep

open Finset Chord Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V71
open Chord.V73 Chord.V73.OneShotQwen35

/-! ### Section 0: Core Definitions and Five-Lane Axiom-Free Witness -/

/-- Finite-dimensional real coordinate vector `Fin n → ℝ`. -/
abbrev RVec (n : ℕ) := Fin n → ℝ

/-- Equivalence of logit vectors up to a uniform additive constant shift (`s i = c + z i`). -/
def ShiftEquivalent {n : ℕ} (z s : RVec n) : Prop :=
  ∃ c : ℝ, ∀ i, s i = c + z i

/-- Weighted forward softmax KL across `m` observations on `n` classes. -/
noncomputable def weightedKL {m n : ℕ} (w : RVec m) (Z S : Rect m n) : ℝ :=
  ∑ i, w i * klSoftmax (Z i) (S i)

/-- Squared Euclidean skill residual `normSq (y - A x)` for linear skill carrier `A`. -/
noncomputable def skillCost {m n : ℕ} (A : Rect m n) (y : RVec m) (x : RVec n) : ℝ :=
  normSq (y - A.mulVec x)

/-- Squared Euclidean base-drift energy `normSq (B x)` for linear base carrier `B`. -/
noncomputable def baseCost {k n : ℕ} (B : Rect k n) (x : RVec n) : ℝ :=
  normSq (B.mulVec x)

/-- Symmetric positive-semidefinite matrix predicate expressed via `quad`. -/
def PSD {n : ℕ} (P : Rect n n) : Prop :=
  P.IsSymm ∧ ∀ x, 0 ≤ quad P x

/-- Conditional KL expression inside coarse cell `j` of partition `f` (equals conditional cell
KL when `f` is surjective and `prob p`, `prob q` hold, with coarse totals `mass f p`, `mass f q`). -/
noncomputable def condCellKL {n m : ℕ} (f : Fin n → Fin m) (p q : RVec n) (j : Fin m) : ℝ :=
  ∑ i ∈ cell f j,
    (p i / mass f p j) * Real.log ((p i / mass f p j) / (q i / mass f q j))

/-- UR01 — Axiom-free selected five-lane integer ledgers: Qwen 3.5 `0.8B` teacher and `4B`
four-tier Candidate 4A, Qwen 2.5 Dense `0.5B`/`1.5B`/`3B`/`7B`, NemoChonk Nano main-text total
(`95,192,439,007`) and active (`6,759,733,471`) parameters, DeepSeek v4.1 nominal `552B + 196B`
split, `196,613,849,600` Engram scalar parameters, and proposed four-bank storage of
`880,802,304` bytes at `T = 1,048,576` and `b = 384`, and Qwen3.8-Flash-Next total
(`179,999,981,424`) and active (`6,671,300,480`) parameters. -/
theorem fiveLaneLedger :
    let v := Sub5.fourTierVocabParams
      32768 2560 26944 40416 67360 80832 1600 1120 880 720
    (233872192 + 3072 * 86016 + 248320 * 1024 = (752393024 : ℕ) ∧
      4205751296 - 248320 * 2560 - 509 * (3 * 2560 * 128) + v = 3363952640) ∧
    (OneShotQwen25Dense.params 151936 896 24 14 2 4864 1 = 494032768 ∧
      OneShotQwen25Dense.params 151936 1536 28 12 2 8960 1 = 1543714304 ∧
      OneShotQwen25Dense.params 151936 2048 36 16 2 11008 1 = 3085938688 ∧
      OneShotQwen25Dense.params 152064 3584 28 28 4 18944 2 = 7615616512) ∧
    (NemoChonkNano.textCount 512 = 95192439007 ∧
      NemoChonkNano.textCount 10 = 6759733471) ∧
    (552 + 196 = (748 : ℕ) ∧
      (384006168 + 384016682) * 256 = (196613849600 : ℕ) ∧
      DeepSeekV41.fourBankMemory 1048576 384 = 880802304) ∧
    (Qwen38FlashNext.total = 179999981424 ∧
      Qwen38FlashNext.active = 6671300480) := by
  decide

noncomputable section

/-! ### Private Analytic Helpers -/

private theorem phiPos (r : ℝ) : 0 < phi r := by
  unfold phi
  refine intervalIntegral.integral_pos zero_lt_one ?_ ?_ ⟨0, ⟨le_rfl, zero_le_one⟩, ?_⟩
  · exact ((continuous_const.sub continuous_id).mul
      (Real.continuous_exp.comp (continuous_id.mul continuous_const))).continuousOn
  · intro t ht
    exact mul_nonneg (sub_nonneg.mpr ht.2) (Real.exp_pos _).le
  · simp

private theorem klSoftmaxSelf {n : ℕ} (hn : 0 < n) (z : RVec n) : klSoftmax z z = 0 := by
  unfold klSoftmax
  refine sum_eq_zero fun i _ => ?_
  have hp : softmaxVec z i ≠ 0 := (softmaxVec_pos hn z i).ne'
  simp [div_self hp]

private theorem diamLeSumAbs {n : ℕ} (u : RVec n) :
    diamLe u (2 * ∑ i, |u i|) := by
  intro i j
  have hi : |u i| ≤ ∑ k, |u k| :=
    single_le_sum (fun k _ => abs_nonneg (u k)) (mem_univ i)
  have hj : |u j| ≤ ∑ k, |u k| :=
    single_le_sum (fun k _ => abs_nonneg (u k)) (mem_univ j)
  have hsub : u i - u j ≤ |u i| + |u j| := by
    calc u i - u j ≤ |u i - u j| := le_abs_self _
      _ ≤ |u i| + |u j| := abs_sub _ _
  linarith

private theorem softmaxVarNonneg {n : ℕ} (hn : 0 < n) (z u : RVec n) : 0 ≤ softmaxVar z u := by
  unfold softmaxVar
  exact sum_nonneg fun i _ => mul_nonneg (softmaxVec_pos hn z i).le (sq_nonneg _)

private theorem klSoftmaxNonneg {n : ℕ} (hn : 0 < n) (z s : RVec n) :
    0 ≤ klSoftmax z s := by
  let u := s - z
  have h := (sharpSandwich hn z u (2 * ∑ i, |u i|) (diamLeSumAbs u)).1
  rw [show z + u = s by unfold u; abel] at h
  exact (mul_nonneg (phiPos _).le (softmaxVarNonneg hn z u)).trans h

private theorem avgLeast {n : ℕ} (hn : 0 < n) (u : RVec n) (c : ℝ) :
    ∑ i, (u i - (∑ k, u k) / (n : ℝ)) ^ 2 ≤ ∑ i, (u i - c) ^ 2 := by
  let a := (∑ k, u k) / (n : ℝ)
  have h : (∑ k, u k) = (n : ℝ) * a :=
    (mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr hn.ne')).symm
  have hsum : ∑ i, (u i - a) = 0 := by
    rw [sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, h, sub_self]
  have eq (i : Fin n) : (u i - c) ^ 2 =
      (u i - a) ^ 2 + 2 * (a - c) * (u i - a) + (a - c) ^ 2 := by ring
  simp_rw [eq, sum_add_distrib, ← Finset.mul_sum, hsum, mul_zero, add_zero]
  exact le_add_of_nonneg_right (sum_nonneg fun _ _ => sq_nonneg _)

private theorem finsetKLNonneg {α : Type} (s : Finset α) (p q : α → ℝ)
    (hp : ∀ i ∈ s, 0 < p i) (hq : ∀ i ∈ s, 0 < q i)
    (hsp : ∑ i ∈ s, p i = 1) (hsq : ∑ i ∈ s, q i = 1) :
    0 ≤ ∑ i ∈ s, p i * Real.log (p i / q i) := by
  have hterm : ∀ i ∈ s, p i - q i ≤ p i * Real.log (p i / q i) := by
    intro i hi
    have hpi : 0 < p i := hp i hi
    have hqi : 0 < q i := hq i hi
    have hlog := Real.log_le_sub_one_of_pos (div_pos hqi hpi)
    have hneg : -(p i * Real.log (q i / p i)) = p i * Real.log (p i / q i) := by
      rw [Real.log_div hqi.ne' hpi.ne', Real.log_div hpi.ne' hqi.ne']
      ring
    have hmul := mul_le_mul_of_nonneg_left hlog hpi.le
    rw [mul_sub, mul_one, mul_div_cancel₀ _ hpi.ne'] at hmul
    linarith
  have hsum := sum_le_sum hterm
  rw [sum_sub_distrib, hsp, hsq, sub_self] at hsum
  exact hsum

private theorem normSqEqZeroIff {n : ℕ} (v : RVec n) :
    normSq v = 0 ↔ v = 0 := by
  constructor
  · intro h
    funext i
    have hi : v i ^ 2 = 0 :=
      (sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (v j)).mp h i (mem_univ i)
    exact sq_eq_zero_iff.mp hi
  · intro h
    simp [h, normSq]

/-! ### Group I — Gauge and Information Geometry (`UR02`–`UR09`) -/

/-- UR02 — `ShiftEquivalent` is an equivalence relation on `RVec n` for every dimension `n`. -/
theorem shiftEquivalence {n : ℕ} : Equivalence (@ShiftEquivalent n) :=
  ⟨fun _ => ⟨0, fun _ => by ring⟩,
   fun ⟨c, h⟩ => ⟨-c, fun i => by linarith [h i]⟩,
   fun ⟨c, h1⟩ ⟨d, h2⟩ => ⟨c + d, fun i => by linarith [h1 i, h2 i]⟩⟩

/-- UR03 — For `0 < n`, `softmaxVar` is invariant under independent additive shifts `a` on the
base logits `z` and `b` on the tangent perturbation `u`. -/
theorem fisherShift {n : ℕ} (hn : 0 < n) (z u : RVec n) (a b : ℝ) :
    softmaxVar (fun i => a + z i) (fun i => b + u i) = softmaxVar z u := by
  have h : softmaxMean (fun i => a + z i) (fun i => b + u i) = b + softmaxMean z u := by
    unfold softmaxMean
    rw [Sub5.gauge]
    simp_rw [mul_add, sum_add_distrib, ← sum_mul, sum_softmaxVec_eq_one hn, one_mul]
  unfold softmaxVar
  rw [h, Sub5.gauge]
  simp

/-- UR04 — For `0 < n`, adding any per-row constant vector `c` to logit matrix `Z : Rect m n`
leaves `center Z` and its singular values `svdSingVal (center Z)` identically unchanged. -/
theorem centerSpectrum {m n : ℕ} (hn : 0 < n) (Z : Rect m n) (c : RVec m) :
    let Y : Rect m n := Matrix.of fun i j => c i + Z i j
    center Y = center Z ∧ svdSingVal (center Y) = svdSingVal (center Z) := by
  intro Y
  have he : center Y = center Z := by
    ext i j
    simp only [center, Y, Matrix.of_apply, sum_add_distrib, sum_const,
      card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
    field_simp
    ring
  exact ⟨he, congrArg svdSingVal he⟩

/-- UR05 — For `0 < n`, forward softmax KL vanishes if and only if `z` and `s` differ by a
uniform additive constant (`ShiftEquivalent z s`). -/
theorem zeroKLIffShift {n : ℕ} (hn : 0 < n) (z s : RVec n) :
    klSoftmax z s = 0 ↔ ShiftEquivalent z s := by
  constructor
  · intro hkl
    let u := s - z
    let R := 2 * ∑ i, |u i|
    have hlow := (sharpSandwich hn z u R (diamLeSumAbs u)).1
    rw [show z + u = s by unfold u; abel, hkl] at hlow
    have hvar0 : softmaxVar z u = 0 := by
      have hle : softmaxVar z u ≤ 0 := by
        nlinarith [phiPos (-R), softmaxVarNonneg hn z u]
      exact le_antisymm hle (softmaxVarNonneg hn z u)
    refine ⟨softmaxMean z u, fun i => ?_⟩
    have hi : softmaxVec z i * (u i - softmaxMean z u) ^ 2 = 0 :=
      (sum_eq_zero_iff_of_nonneg fun j _ =>
        mul_nonneg (softmaxVec_pos hn z j).le (sq_nonneg _)).mp hvar0 i (mem_univ i)
    have hsq : (u i - softmaxMean z u) ^ 2 = 0 :=
      (mul_eq_zero.mp hi).resolve_left (softmaxVec_pos hn z i).ne'
    have hdiff : u i = softmaxMean z u := sub_eq_zero.mp (sq_eq_zero_iff.mp hsq)
    have hsi : s i - z i = softmaxMean z u := hdiff
    linarith
  · rintro ⟨c, hc⟩
    have hs : s = fun i => c + z i := funext hc
    rw [hs]
    have h0 : (fun i => 0 + z i) = z := by funext i; ring
    have hg := Sub5.gaugeKL z z 0 c
    rw [h0] at hg
    rw [hg, klSoftmaxSelf hn]

/-- UR06 — Positive scale transport for NemoChonk Nano's `clampedReLUSq`: for `0 < a`, scaling
both clamp `C` and pre-activation `u` by `a` scales the activation output by `a ^ 2`. -/
theorem clampScaleTransport (C u a : ℝ) (ha : 0 < a) :
    NemoChonkNano.clampedReLUSq (a * C) (a * u) =
      a ^ 2 * NemoChonkNano.clampedReLUSq C u := by
  unfold NemoChonkNano.clampedReLUSq
  have hmax : max (a * u) 0 = a * max u 0 := by
    rw [mul_max_of_nonneg _ _ ha.le, mul_zero]
  rw [hmax, mul_div_mul_left (max u 0) C ha.ne']
  ring

/-- UR07 — Exact expert-permutation invariance: jointly permuting both expert weights `w` and
outputs `f` over the finite expert index set `ι` by any `π : Equiv.Perm ι` leaves the weighted
sum `∑ i, w i • f i` unchanged. -/
theorem expertPermutation {ι : Type} [Fintype ι] {E : Type} [AddCommMonoid E] [Module ℝ E]
    (π : Equiv.Perm ι) (w : ι → ℝ) (f : ι → E) :
    ∑ i, w (π i) • f (π i) = ∑ i, w i • f i :=
  Equiv.sum_comp π (fun i => w i • f i)

/-- UR08 — Multi-stream consensus gauge for doubly stochastic rail mixing (`0 < k`): for
`P = meanProjRect k`, `P * (H * X) = P * X`, `H * (P * X) = P * X`, and one mixing step never
increases rail disagreement Frobenius energy (`frobSqRect (H * X - P * X) ≤ frobSqRect (X - P * X)`). -/
theorem consensusObservation {k d : ℕ} (hk : 0 < k) {H : Rect k k}
    (hr : rowStochastic H) (hc : ∀ j, ∑ i, H i j = 1) (X : Rect k d) :
    let P := meanProjRect k
    P * (H * X) = P * X ∧
    H * (P * X) = P * X ∧
    frobSqRect (H * X - P * X) ≤ frobSqRect (X - P * X) := by
  intro P
  obtain ⟨hHP, hPH, _, _, hcon⟩ := birkhoff_disagreement_contraction hk hr hc X 1
  have hop : opNormRect (H - P) ≤ 1 := birkhoff_disagreement_op_le_one hk hr hc
  have hop0 : 0 ≤ opNormRect (H - P) := opNormRect_nonneg (H - P)
  have hsq : opNormRect (H - P) ^ (2 * 1) ≤ 1 := by
    rw [mul_one, sq]
    nlinarith
  have hfrob0 : 0 ≤ frobSqRect (X - P * X) := by
    unfold frobSqRect frobInner
    exact sum_nonneg fun i _ => sum_nonneg fun j _ => mul_self_nonneg _
  refine ⟨?_, ?_, ?_⟩
  · rw [← Matrix.mul_assoc, hPH]
  · rw [← Matrix.mul_assoc, hHP]
  · rw [pow_one] at hcon
    exact hcon.trans (by nlinarith)

/-- UR09 — Unified finite-perturbation Fisher sandwich and global oscillation cap: for `0 < n`,
`0 < R`, and `diamLe u R`, bounds `klSoftmax z (z + u)` below by `phi (-R) * softmaxVar z u`
and above by `min (phi R * softmaxVar z u) (log ((exp R - 1) / R) - 1 + R / (exp R - 1))`. -/
theorem unifiedFisherCap {n : ℕ} (hn : 0 < n) (z u : RVec n) (R : ℝ)
    (hR : 0 < R) (hd : diamLe u R) :
    phi (-R) * softmaxVar z u ≤ klSoftmax z (z + u) ∧
    klSoftmax z (z + u) ≤
      min (phi R * softmaxVar z u)
        (Real.log ((Real.exp R - 1) / R) - 1 + R / (Real.exp R - 1)) := by
  have hs := sharpSandwich hn z u R hd
  exact ⟨hs.1, le_min hs.2 (sharpRange hn z u R hR hd)⟩

/-! ### Group II — Morphisms and Terminal Composition (`UR10`–`UR13`) -/

/-- UR10 — Exact two-stage morphism defect factorization on additive commutative groups `Y, Z`
for arbitrary stage maps `a, b, c`, intertwiner `f`, and additive homomorphism `g : Y →+ Z`. -/
theorem composeDefect {X Y Z : Type} [AddCommGroup Y] [AddCommGroup Z]
    (a : X → X) (b : Y → Y) (c : Z → Z) (f : X → Y) (g : Y →+ Z) (x : X) :
    c (g (f x)) - g (f (a x)) =
      (c (g (f x)) - g (b (f x))) + g (b (f x) - f (a x)) := by
  rw [map_sub]
  abel

/-- UR11 — Exact backward-composed suffix propagation on an additive commutative group `E` into
the signed terminal Fisher Gram: under the additive recurrence `e (i + 1) = J i (e i) + d i + r i`,
backward composition `P i = P (i + 1) ∘ J i`, terminal identity `P N = id`, and additive terminal
readout `W : E →+ RVec n`, `softmaxVar z (W (e N))` equals the full signed covariance Gram over the
initial and `N` stage sources `a : Fin (N + 1) → RVec n`. -/
theorem suffixSourceGram {E : Type} [AddCommGroup E] {n : ℕ}
    (N : ℕ) (J P : ℕ → E →+ E) (e d r : ℕ → E) (W : E →+ RVec n) (z : RVec n)
    (he : ∀ i < N, e (i + 1) = J i (e i) + d i + r i)
    (hp : ∀ i < N, ∀ x, P i x = P (i + 1) (J i x))
    (hi : ∀ x, P N x = x) :
    let a : Fin (N + 1) → RVec n :=
      Fin.cases (W (P 0 (e 0))) (fun i : Fin N => W (P (i.1 + 1) (d i.1 + r i.1)))
    softmaxVar z (W (e N)) = ∑ i, ∑ j, covar z (a i) (a j) := by
  intro a
  have hunroll := terminalUnroll N J P e d r he hp hi
  have hsum : W (e N) = ∑ i : Fin (N + 1), a i := by
    rw [hunroll, map_add, map_sum, Fin.sum_univ_succ]
    simp only [a, Fin.cases_zero, Fin.cases_succ]
    congr 1
    exact (Fin.sum_univ_eq_sum_range (fun i => W (P (i + 1) (d i + r i))) N).symm
  rw [hsum]
  exact sourceGram z a

/-- UR12 — Exact coarse-partition KL chain rule: for any surjective partition `f : Fin n → Fin m`
and strictly positive normalized distributions `prob p`, `prob q`, `divg p q` decomposes into
coarse divergence `divg (mass f p) (mass f q)` plus nonnegative weighted conditional cell KLs
`∑ j, mass f p j * condCellKL f p q j`, implying `divg (mass f p) (mass f q) ≤ divg p q`. -/
theorem partitionKLChain {n m : ℕ} (f : Fin n → Fin m) (p q : RVec n)
    (hf : Function.Surjective f) (hp : prob p) (hq : prob q) :
    divg p q = divg (mass f p) (mass f q) + ∑ j, mass f p j * condCellKL f p q j ∧
    (∀ j, 0 ≤ condCellKL f p q j) ∧
    divg (mass f p) (mass f q) ≤ divg p q := by
  have hc (j : Fin m) : (cell f j).Nonempty := by
    obtain ⟨i, rfl⟩ := hf j
    exact ⟨i, mem_filter.mpr ⟨mem_univ _, rfl⟩⟩
  have ha (j : Fin m) : 0 < mass f p j := sum_pos (fun i _ => hp.1 i) (hc j)
  have hb (j : Fin m) : 0 < mass f q j := sum_pos (fun i _ => hq.1 i) (hc j)
  have hcond (j : Fin m) : 0 ≤ condCellKL f p q j := by
    unfold condCellKL
    refine finsetKLNonneg (cell f j) (fun i => p i / mass f p j) (fun i => q i / mass f q j)
      (fun i _ => div_pos (hp.1 i) (ha j)) (fun i _ => div_pos (hq.1 i) (hb j)) ?_ ?_
    · rw [← sum_div]; exact div_self (ha j).ne'
    · rw [← sum_div]; exact div_self (hb j).ne'
  have hchain : divg p q =
      divg (mass f p) (mass f q) + ∑ j, mass f p j * condCellKL f p q j := by
    unfold divg condCellKL
    rw [← sum_add_distrib]
    have hfib := (sum_fiberwise_of_maps_to (s := univ) (t := univ) (g := f)
      (fun _ _ => mem_univ _) (fun i => p i * Real.log (p i / q i))).symm
    rw [hfib]
    refine sum_congr rfl fun j _ => ?_
    have hcell : univ.filter (fun x => f x = j) = cell f j := rfl
    rw [hcell, Finset.mul_sum]
    have hmass_term : mass f p j * Real.log (mass f p j / mass f q j) =
        ∑ i ∈ cell f j, p i * Real.log (mass f p j / mass f q j) := by
      unfold mass
      rw [sum_mul]
    rw [hmass_term, ← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    have hpi := (hp.1 i).ne'
    have hqi := (hq.1 i).ne'
    have haj := (ha j).ne'
    have hbj := (hb j).ne'
    have hlog : Real.log (p i / q i) =
        Real.log (mass f p j / mass f q j) +
        Real.log ((p i / mass f p j) / (q i / mass f q j)) := by
      rw [← Real.log_mul (div_pos (ha j) (hb j)).ne'
        (div_pos (div_pos (hp.1 i) (ha j)) (div_pos (hq.1 i) (hb j))).ne']
      congr 1
      field_simp
    rw [hlog]
    field_simp
  refine ⟨hchain, hcond, ?_⟩
  have hnonneg : 0 ≤ ∑ j, mass f p j * condCellKL f p q j :=
    sum_nonneg fun j _ => mul_nonneg (ha j).le (hcond j)
  linarith

/-- UR13 — Exact tied lexical and hidden-state increment factorization:
`F k - E h = (F - E) h + F (k - h)`, with exact two-source signed Fisher variance decomposition. -/
theorem tiedIncrement {V d : ℕ} (E F : Rect V d) (h k : RVec d) (z : RVec V) :
    F.mulVec k - E.mulVec h = (F - E).mulVec h + F.mulVec (k - h) ∧
    softmaxVar z (F.mulVec k - E.mulVec h) =
      softmaxVar z ((F - E).mulVec h) +
      softmaxVar z (F.mulVec (k - h)) +
      2 * covar z ((F - E).mulVec h) (F.mulVec (k - h)) := by
  have hvec : F.mulVec k - E.mulVec h = (F - E).mulVec h + F.mulVec (k - h) := by
    rw [Matrix.sub_mulVec, Matrix.mulVec_sub]
    abel
  refine ⟨hvec, ?_⟩
  let u := (F - E).mulVec h
  let v := F.mulVec (k - h)
  let a : Fin 2 → RVec V := ![u, v]
  have hsum : u + v = ∑ i : Fin 2, a i := by
    rw [Fin.sum_univ_two]
    rfl
  rw [hvec, hsum, sourceGram z a]
  simp only [Fin.sum_univ_two, a, Matrix.cons_val_zero, Matrix.cons_val_one]
  have hcov_uu : covar z u u = softmaxVar z u := by
    unfold covar softmaxVar
    refine sum_congr rfl fun i _ => by ring
  have hcov_vv : covar z v v = softmaxVar z v := by
    unfold covar softmaxVar
    refine sum_congr rfl fun i _ => by ring
  have hcov_sym : covar z v u = covar z u v := by
    unfold covar
    refine sum_congr rfl fun i _ => by ring
  rw [hcov_uu, hcov_vv, hcov_sym]
  ring

/-! ### Group III — Spectral Skill Isolation and Protected Fitting (`UR14`–`UR21`) -/

/-- UR14 — Exact quadratic-form congruence invariance under arbitrary linear pullback `L : Rect m n`:
`quad (Lᵀ * P * L) x = quad P (L x)`. -/
theorem carrierCongruence {m n : ℕ} (P : Rect m m) (L : Rect m n) (x : RVec n) :
    quad (L.transpose * P * L) x = quad P (L.mulVec x) := by
  unfold quad
  rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, Matrix.dotProduct_transpose_mulVec,
    ← Matrix.mulVec_mulVec, dotProduct_comm]

/-- UR15 — Generalized Rayleigh-quotient maximum and attainment via whitening and orthonormal
eigenbasis witness: given `Lᵀ H L = 1`, right inverse `L * Linv = 1`, orthogonal matrix `U`
(`Uᵀ U = 1`), and eigen-decomposition `(Lᵀ P L) * U = U * diagonal μ` with maximal eigenvalue
`μ j`, every nonzero `x` satisfies `0 < quad H x` and `quad P x / quad H x ≤ μ j`, attained
with equality at `x_* = L (U e_j) ≠ 0`. -/
theorem whitenedRayleigh {n : ℕ} (P H L Linv U : Rect n n) (μ : RVec n) (j : Fin n)
    (hL : L.transpose * H * L = 1) (hLinv : L * Linv = 1)
    (hU : U.transpose * U = 1)
    (hEig : (L.transpose * P * L) * U = U * Matrix.diagonal μ)
    (hmax : ∀ i, μ i ≤ μ j) :
    (∀ x, x ≠ 0 → 0 < quad H x ∧ quad P x / quad H x ≤ μ j) ∧
    (let xj := L.mulVec (U.mulVec (Pi.single j 1))
     xj ≠ 0 ∧ quad P xj / quad H xj = μ j) := by
  have hU' : U * U.transpose = 1 := mul_eq_one_comm.mp hU
  have hDiag : U.transpose * (L.transpose * P * L) * U = Matrix.diagonal μ := by
    rw [Matrix.mul_assoc, hEig, ← Matrix.mul_assoc, hU, Matrix.one_mul]
  have hquad_eval (w : RVec n) :
      let c := U.transpose.mulVec w
      quad H (L.mulVec w) = normSq c ∧
      quad P (L.mulVec w) = ∑ i, μ i * c i ^ 2 := by
    intro c
    have hw : U.mulVec c = w := by
      simp only [c, Matrix.mulVec_mulVec, hU', Matrix.one_mulVec]
    have hH : quad H (L.mulVec w) = normSq c := by
      rw [← carrierCongruence H L w, hL]
      unfold quad
      rw [Matrix.one_mulVec, ← hw, ← Matrix.dotProduct_transpose_mulVec, Matrix.mulVec_mulVec,
        hU, Matrix.one_mulVec]
      unfold dotProduct normSq
      exact sum_congr rfl fun i _ => by ring
    have hP : quad P (L.mulVec w) = ∑ i, μ i * c i ^ 2 := by
      rw [← carrierCongruence P L w, ← hw]
      have h1 : quad (L.transpose * P * L) (U.mulVec c) =
          quad (U.transpose * (L.transpose * P * L) * U) c :=
        (carrierCongruence (L.transpose * P * L) U c).symm
      rw [h1, hDiag]
      unfold quad dotProduct
      simp only [Matrix.mulVec_diagonal]
      exact sum_congr rfl fun i _ => by ring
    exact ⟨hH, hP⟩
  constructor
  · intro x hx
    let w := Linv.mulVec x
    have hLw : L.mulVec w = x := by
      simp only [w, Matrix.mulVec_mulVec, hLinv, Matrix.one_mulVec]
    let c := U.transpose.mulVec w
    obtain ⟨hH, hP⟩ := hquad_eval w
    rw [hLw] at hH hP
    have hc_ne : c ≠ 0 := by
      intro hc0
      have hw0 : w = 0 := by
        have hUw : U.mulVec c = w := by
          simp only [c, Matrix.mulVec_mulVec, hU', Matrix.one_mulVec]
        rw [hc0, Matrix.mulVec_zero] at hUw
        exact hUw.symm
      apply hx
      rw [← hLw, hw0, Matrix.mulVec_zero]
    have hHpos : 0 < quad H x := by
      rw [hH]
      exact lt_of_le_of_ne (normSq_nonneg c) (fun h0 => hc_ne ((normSqEqZeroIff c).mp h0.symm))
    refine ⟨hHpos, ?_⟩
    rw [div_le_iff₀ hHpos, hP, hH]
    unfold normSq
    rw [Finset.mul_sum]
    exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hmax i) (sq_nonneg _)
  · intro xj
    let e : RVec n := Pi.single j 1
    let w := U.mulVec e
    have hcw : U.transpose.mulVec w = e := by
      simp only [w, Matrix.mulVec_mulVec, hU, Matrix.one_mulVec]
    obtain ⟨hH, hP⟩ := hquad_eval w
    rw [hcw] at hH hP
    have hH1 : quad H xj = 1 := by
      change quad H (L.mulVec w) = 1
      rw [hH]
      unfold normSq e
      rw [Finset.sum_eq_single j]
      · simp
      · intro i _ hij; simp [Pi.single_eq_of_ne hij]
      · intro h; exact absurd (mem_univ j) h
    have hPj : quad P xj = μ j := by
      change quad P (L.mulVec w) = μ j
      rw [hP]
      unfold e
      rw [Finset.sum_eq_single j]
      · simp
      · intro i _ hij; simp [Pi.single_eq_of_ne hij]
      · intro h; exact absurd (mem_univ j) h
    have hxj : xj ≠ 0 := by
      intro h0
      rw [h0] at hH1
      simp [quad] at hH1
    exact ⟨hxj, by rw [hPj, hH1, div_one]⟩

/-- UR16 — Ky Fan top-`S.card` spectral isolation optimality and upper bound for smaller
orthonormal frames: given an orthonormal eigenbasis `Uᵀ U = 1` of `C` (`C * U = U * diagonal μ`)
and threshold-separated (`0 ≤ τ`) top eigenvalue index set `S`, every orthonormal `r`-frame
`Y : Rect n r` (`Yᵀ Y = 1`, `r ≤ S.card`) satisfies `Matrix.trace (Yᵀ * C * Y) ≤ ∑ i ∈ S, μ i`,
and there exists an orthonormal `S.card`-frame attaining exact equality `∑ i ∈ S, μ i`. -/
theorem kyFanIsolation {n : ℕ} (C U : Rect n n) (μ : RVec n) (S : Finset (Fin n)) (τ : ℝ)
    (hU : U.transpose * U = 1) (hEig : C * U = U * Matrix.diagonal μ)
    (ht : 0 ≤ τ) (hi : ∀ i ∈ S, τ ≤ μ i) (ho : ∀ i ∉ S, μ i ≤ τ) :
    (∀ {r : ℕ} (Y : Rect n r), Y.transpose * Y = 1 → r ≤ S.card →
      Matrix.trace (Y.transpose * C * Y) ≤ ∑ i ∈ S, μ i) ∧
    (∃ Ys : Rect n S.card,
      Ys.transpose * Ys = 1 ∧ Matrix.trace (Ys.transpose * C * Ys) = ∑ i ∈ S, μ i) := by
  have hU' : U * U.transpose = 1 := mul_eq_one_comm.mp hU
  have hDiag : U.transpose * C * U = Matrix.diagonal μ := by
    rw [Matrix.mul_assoc, hEig, ← Matrix.mul_assoc, hU, Matrix.one_mul]
  constructor
  · intro r Y hY hr
    let W : Rect n r := U.transpose * Y
    have hUW : U * W = Y := by
      simp only [W, ← Matrix.mul_assoc, hU', Matrix.one_mul]
    have hWortho : W.transpose * W = 1 := by
      calc W.transpose * W
          = Y.transpose * (U * U.transpose) * Y := by
              simp only [W, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
        _ = Y.transpose * Y := by rw [hU', Matrix.mul_one]
        _ = 1 := hY
    have htr : Matrix.trace (Y.transpose * C * Y) =
        ∑ i : Fin n, μ i * (∑ k : Fin r, W i k ^ 2) := by
      have hM : Y.transpose * C * Y = W.transpose * Matrix.diagonal μ * W := by
        calc Y.transpose * C * Y
            = (U * W).transpose * C * (U * W) := by rw [hUW]
          _ = W.transpose * (U.transpose * C * U) * W := by
              simp only [Matrix.transpose_mul, Matrix.mul_assoc]
          _ = W.transpose * Matrix.diagonal μ * W := by rw [hDiag]
      rw [hM, Matrix.trace]
      simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply,
        Matrix.diagonal_apply]
      have hinner (k : Fin r) :
          ∑ x : Fin n, (∑ j : Fin n, W j k * if j = x then μ j else 0) * W x k =
          ∑ i : Fin n, μ i * W i k ^ 2 := by
        refine sum_congr rfl fun i _ => ?_
        rw [Finset.sum_eq_single i]
        · simp; ring
        · intro j _ hji; simp [hji]
        · intro h; exact absurd (mem_univ i) h
      simp_rw [hinner]
      rw [Finset.sum_comm]
      refine sum_congr rfl fun i _ => by rw [Finset.mul_sum]
    let a : RVec n := fun i => ∑ k : Fin r, W i k ^ 2
    have ha : ∀ i, 0 ≤ a i ∧ a i ≤ 1 := by
      intro i
      refine ⟨sum_nonneg fun _ _ => sq_nonneg _, ?_⟩
      let v : RVec n := Pi.single i 1
      let u : RVec r := W.transpose.mulVec v
      have hu_norm : normSq u = a i := by
        unfold normSq a u v
        refine sum_congr rfl fun k _ => ?_
        have hEntry : (W.transpose.mulVec (Pi.single i (1 : ℝ))) k = W i k := by
          simp [Matrix.mulVec, dotProduct, Matrix.transpose_apply, Pi.single_apply]
        rw [hEntry]
      have hWu_norm : normSq (W.mulVec u) = normSq u := by
        have hdot : dotProduct (W.mulVec u) (W.mulVec u) = dotProduct u u := by
          rw [← Matrix.dotProduct_transpose_mulVec, Matrix.mulVec_mulVec, hWortho,
            Matrix.one_mulVec]
        simpa only [normSq, dotProduct, sq] using hdot
      have hcross : dotProduct v (W.mulVec u) = normSq u := by
        rw [← Matrix.dotProduct_transpose_mulVec]
        simp only [normSq, dotProduct, sq, u]
      have hv_norm : normSq v = 1 := by
        unfold normSq v
        rw [Finset.sum_eq_single i]
        · simp
        · intro j _ hji; simp [Pi.single_eq_of_ne hji]
        · intro h; exact absurd (mem_univ i) h
      have hdiff : normSq (v - W.mulVec u) =
          normSq v + normSq (W.mulVec u) - 2 * dotProduct v (W.mulVec u) := by
        simp only [normSq, dotProduct, Pi.sub_apply, Finset.mul_sum,
          ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
        exact sum_congr rfl fun _ _ => by ring
      linarith [normSq_nonneg (v - W.mulVec u)]
    have hm : ∑ i, a i ≤ (S.card : ℝ) := by
      have hsum_a : ∑ i : Fin n, a i = (r : ℝ) := by
        unfold a
        rw [Finset.sum_comm]
        have hcol (k : Fin r) : ∑ i : Fin n, W i k ^ 2 = 1 := by
          have hk := congrFun (congrFun hWortho k) k
          simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq] at hk
          simpa only [sq] using hk
        simp_rw [hcol, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
      rw [hsum_a]
      exact Nat.cast_le.mpr hr
    rw [htr]
    exact Vocab.cutoff μ a S τ ht hi ho ha hm
  · let e : Fin S.card ≃ {i : Fin n // i ∈ S} := (Finset.equivFin S).symm
    let Ys : Rect n S.card := Matrix.of fun row k => U row (e k).1
    refine ⟨Ys, ?_, ?_⟩
    · ext a b
      simp only [Matrix.mul_apply, Matrix.transpose_apply, Ys, Matrix.of_apply]
      have hEntry := congrFun (congrFun hU (e a).1) (e b).1
      simp only [Matrix.mul_apply, Matrix.transpose_apply] at hEntry
      rw [hEntry, Matrix.one_apply, Matrix.one_apply]
      by_cases hab : a = b
      · subst hab; simp
      · have hne : (e a).1 ≠ (e b).1 := fun h => hab (e.injective (Subtype.ext h))
        simp [hab, hne]
    · have hCU : ∀ row k, (C * Ys) row k = μ (e k).1 * U row (e k).1 := by
        intro row k
        have hE : (C * U) row (e k).1 = U row (e k).1 * μ (e k).1 := by
          rw [hEig]
          simp only [Matrix.mul_apply, Matrix.diagonal_apply]
          rw [Finset.sum_eq_single (e k).1]
          · simp
          · intro j _ hj; simp [hj]
          · intro h; exact absurd (mem_univ _) h
        simpa only [Matrix.mul_apply, Ys, Matrix.of_apply, mul_comm] using hE
      rw [Matrix.mul_assoc, Matrix.trace]
      have hterm (k : Fin S.card) :
          (Ys.transpose * (C * Ys)).diag k = μ (e k).1 := by
        rw [Matrix.diag_apply, Matrix.mul_apply]
        have hstep (x : Fin n) :
            Ys.transpose k x * (C * Ys) x k = U x (e k).1 * (μ (e k).1 * U x (e k).1) := by
          rw [Matrix.transpose_apply, hCU x k]
          rfl
        simp_rw [hstep]
        have hcol : ∑ x : Fin n, U x (e k).1 * (μ (e k).1 * U x (e k).1) =
            μ (e k).1 * ∑ x : Fin n, U x (e k).1 * U x (e k).1 := by
          rw [Finset.mul_sum]
          exact sum_congr rfl fun _ _ => by ring
        rw [hcol]
        have h1 := congrFun (congrFun hU (e k).1) (e k).1
        simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq] at h1
        rw [h1, mul_one]
      simp_rw [hterm]
      rw [Equiv.sum_comp e (fun s : {i : Fin n // i ∈ S} => μ s.1)]
      exact Finset.sum_coe_sort S μ

/-- UR17 — Exact zero-base-interference feasibility equivalence: if `P` maps into `ker B`
(`B * P = 0`) and fixes `ker B`, then matching `A v = y` with `B v = 0` is equivalent to
unconstrained attainability `∃ u, (A * P) u = y`. -/
theorem protectedIff {m n k : ℕ} (A : Rect m n) (B : Rect k n) (P : Rect n n) (y : RVec m)
    (h0 : B * P = 0) (hfix : ∀ v, B.mulVec v = 0 → P.mulVec v = v) :
    (∃ v, A.mulVec v = y ∧ B.mulVec v = 0) ↔ ∃ u, (A * P).mulVec u = y := by
  constructor
  · rintro ⟨v, h, e⟩
    exact ⟨v, by rw [← Matrix.mulVec_mulVec, hfix v e, h]⟩
  · rintro ⟨u, h⟩
    refine ⟨P.mulVec u, ?_, ?_⟩
    · rwa [Matrix.mulVec_mulVec]
    · rw [Matrix.mulVec_mulVec, h0, Matrix.zero_mulVec]

/-- UR18 — Exact minimum skill residual over all `B`-null (`B v = 0`) interventions: under a
`ker B` projector `P` (`B * P = 0`, `∀ v, B v = 0 → P v = v`) and projected normal equations
`(A * P)ᵀ (y - (A * P) d) = 0`, `P d` achieves the global `IsLeast` minimum
`normSq y - ⟨d, (A * P)ᵀ y⟩`. -/
theorem protectedProjectionMinimum {m n k : ℕ} (A : Rect m n) (B : Rect k n) (P : Rect n n)
    (y : RVec m) (d : RVec n) (h0 : B * P = 0)
    (hfix : ∀ v, B.mulVec v = 0 → P.mulVec v = v)
    (hd : (A * P).transpose.mulVec (y - (A * P).mulVec d) = 0) :
    IsLeast {q : ℝ | ∃ v, B.mulVec v = 0 ∧ q = skillCost A y v}
      (normSq y - dotProduct d ((A * P).transpose.mulVec y)) ∧
    B.mulVec (P.mulVec d) = 0 ∧
    skillCost A y (P.mulVec d) = normSq y - dotProduct d ((A * P).transpose.mulVec y) := by
  obtain ⟨_, hmin⟩ := jointProjection (A * P) y d hd
  have hBPd : B.mulVec (P.mulVec d) = 0 := by
    rw [Matrix.mulVec_mulVec, h0, Matrix.zero_mulVec]
  have hcost : skillCost A y (P.mulVec d) =
      normSq y - dotProduct d ((A * P).transpose.mulVec y) := by
    have hval : normSq (y - (A * P).mulVec d) =
        normSq y - dotProduct d ((A * P).transpose.mulVec y) := by
      have hge := hmin ⟨d, rfl⟩
      have hle : normSq (y - (A * P).mulVec d) ≤
          normSq y - dotProduct d ((A * P).transpose.mulVec y) := by
        have hdot : dotProduct ((A * P).mulVec d) (y - (A * P).mulVec d) = 0 := by
          rw [dotProduct_comm, ← Matrix.dotProduct_transpose_mulVec, hd, dotProduct_zero]
        have hsplit : normSq y = normSq (y - (A * P).mulVec d) + normSq ((A * P).mulVec d) := by
          have hexp (a b : RVec m) :
              normSq (a + b) = normSq a + normSq b + 2 * dotProduct a b := by
            simp only [normSq, dotProduct, Pi.add_apply, Finset.mul_sum,
              ← Finset.sum_add_distrib]
            exact sum_congr rfl fun _ _ => by ring
          have h := hexp (y - (A * P).mulVec d) ((A * P).mulVec d)
          rw [sub_add_cancel] at h
          rw [dotProduct_comm] at h
          linarith
        have hdot2 : dotProduct d ((A * P).transpose.mulVec y) = normSq ((A * P).mulVec d) := by
          rw [Matrix.dotProduct_transpose_mulVec, dotProduct_comm]
          have hsub : dotProduct ((A * P).mulVec d) y -
              dotProduct ((A * P).mulVec d) ((A * P).mulVec d) = 0 := by
            rw [← dotProduct_sub]; exact hdot
          have hns : dotProduct ((A * P).mulVec d) ((A * P).mulVec d) =
              normSq ((A * P).mulVec d) := by
            simp only [normSq, dotProduct, sq]
          linarith
        linarith
      exact le_antisymm hle hge
    unfold skillCost
    rwa [Matrix.mulVec_mulVec]
  refine ⟨⟨⟨P.mulVec d, hBPd, hcost.symm⟩, ?_⟩, hBPd, hcost⟩
  rintro _ ⟨v, hv, rfl⟩
  refine hmin ⟨v, ?_⟩
  unfold skillCost
  rw [← Matrix.mulVec_mulVec, hfix v hv]

/-- UR19 — Exact Schur-complement minimum for hard skill matching `C x = b`: under `PSD H`
with right inverse `H * K = 1` and Schur inverse `C * K * Cᵀ * D = 1`, the explicit minimizer
`x_* = (K * Cᵀ * D) b` satisfies `C x_* = b`, attains `quad H x_* = quad D b`, and yields
global `IsLeast` optimality over `{x | C x = b}`. -/
theorem hardSkillSchur {m p : ℕ} (H K : Rect m m) (C : Rect p m) (D : Rect p p) (b : RVec p)
    (hH : PSD H) (hk : H * K = 1) (hd : C * K * C.transpose * D = 1) :
    let xs := (K * C.transpose * D).mulVec b
    C.mulVec xs = b ∧
    quad H xs = quad D b ∧
    IsLeast {q : ℝ | ∃ x, C.mulVec x = b ∧ q = quad H x} (quad D b) := by
  intro xs
  have hfeas : C.mulVec xs = b := by
    simp only [xs, Matrix.mulVec_mulVec, ← Matrix.mul_assoc, hd, Matrix.one_mulVec]
  have hval : quad H xs = quad D b := by
    unfold quad
    have hHxs : H.mulVec xs = (C.transpose * D).mulVec b := by
      simp only [xs, Matrix.mulVec_mulVec, ← Matrix.mul_assoc, hk, Matrix.one_mul]
    rw [hHxs, ← Matrix.mulVec_mulVec, Matrix.dotProduct_transpose_mulVec, dotProduct_comm, hfeas]
  exact ⟨hfeas, hval, obsMinimum H K C D b hH.1 hk hd hH.2⟩

/-- UR20 — Exact KKT optimality for base-budgeted skill fitting: given `0 ≤ μ`, primal
feasibility `baseCost B x ≤ t`, complementary slackness `μ * (baseCost B x - t) = 0`, and
stationarity `Aᵀ (y - A x) = μ • Bᵀ (B x)`, `x` achieves `IsLeast` of `skillCost A y` over
all candidates with `baseCost B v ≤ t`. -/
theorem budgetOptimal {n m k : ℕ} (A : Rect m n) (B : Rect k n)
    (y : RVec m) (x : RVec n) (t μ : ℝ)
    (hμ : 0 ≤ μ) (hf : baseCost B x ≤ t)
    (hc : μ * (baseCost B x - t) = 0)
    (hs : A.transpose.mulVec (y - A.mulVec x) = μ • B.transpose.mulVec (B.mulVec x)) :
    IsLeast {q : ℝ | ∃ v, baseCost B v ≤ t ∧ q = skillCost A y v} (skillCost A y x) := by
  refine ⟨⟨x, hf, rfl⟩, ?_⟩
  rintro _ ⟨v, hv, rfl⟩
  have expan {p : ℕ} (a b : RVec p) :
      normSq (a - b) = normSq a + normSq b - 2 * dotProduct a b := by
    simp only [normSq, dotProduct, Pi.sub_apply, Finset.mul_sum,
      ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by ring
  have h := congrArg (fun z => dotProduct (v - x) z) hs
  rw [dotProduct_smul, smul_eq_mul,
    Matrix.dotProduct_transpose_mulVec, Matrix.dotProduct_transpose_mulVec] at h
  have hb := expan (B.mulVec x) (B.mulVec (x - v))
  rw [← Matrix.mulVec_sub, sub_sub_cancel] at hb
  unfold skillCost baseCost at *
  rw [show y - A.mulVec v = y - A.mulVec x - A.mulVec (v - x) by
        rw [Matrix.mulVec_sub]; abel,
      expan (y - A.mulVec x) (A.mulVec (v - x))]
  have hi := mul_le_mul_of_nonneg_left hv hμ
  have hj := mul_nonneg hμ (normSq_nonneg (B.mulVec (x - v)))
  rw [show x - v = -(v - x) by abel, Matrix.mulVec_neg, dotProduct_neg] at hb
  rw [show x - v = -(v - x) by abel, Matrix.mulVec_neg] at hj
  linarith [normSq_nonneg (A.mulVec (v - x)), congrArg (μ * ·) hb]

/-- UR21 — General Pareto monotonicity: for arbitrary real-valued objectives `s, b` on any
candidate space `X` and penalty weights `0 ≤ a < c`, minimizers `x` of `s + a * b` and `y` of
`s + c * b` satisfy `b y ≤ b x` and `s x ≤ s y`. -/
theorem paretoOrder {X : Type} (s b : X → ℝ) (x y : X) (a c : ℝ)
    (ha : 0 ≤ a) (hc : a < c)
    (hx : ∀ v, s x + a * b x ≤ s v + a * b v)
    (hy : ∀ v, s y + c * b y ≤ s v + c * b v) :
    b y ≤ b x ∧ s x ≤ s y := by
  have he : b y ≤ b x := by
    by_contra! h
    linarith [mul_pos (sub_pos.mpr hc) (sub_pos.mpr h), hx y, hy x]
  exact ⟨he, by linarith [mul_le_mul_of_nonneg_left he ha, hx y]⟩

/-! ### Group IV — Certified Upper Bounds, Obstructions, and Lossless Portability (`UR22`–`UR29`) -/

/-- UR22 — Exact two-metric parallel-sum minimum and quadratic optimality gap: for `PSD P`,
`PSD Q`, and `(P + Q) d = P a`, the joint objective `J(x) = quad P (x - a) + quad Q x` has
`IsLeast` minimum `quad P a - ⟨d, P a⟩` attained at `d`, with exact excess
`J(x) = J(d) + quad (P + Q) (x - d)` for every `x`. -/
theorem parallelSumMinimum {n : ℕ} (P Q : Rect n n) (a d : RVec n)
    (hP : PSD P) (hQ : PSD Q) (hd : (P + Q).mulVec d = P.mulVec a) :
    IsLeast {q : ℝ | ∃ x, q = quad P (x - a) + quad Q x}
      (quad P a - dotProduct d (P.mulVec a)) ∧
    ∀ x, quad P (x - a) + quad Q x =
      (quad P a - dotProduct d (P.mulVec a)) + quad (P + Q) (x - d) := by
  have ht := tiedPenalty P Q a 0 d hP.1 hQ.1 hP.2 hQ.2 (by simpa using hd)
  have hsub (H : Rect n n) (hs : H.IsSymm) (x y : RVec n) :
      quad H (x - y) = quad H x - 2 * dotProduct x (H.mulVec y) + quad H y := by
    unfold quad
    rw [Matrix.mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct]
    have hsym : dotProduct y (H.mulVec x) = dotProduct x (H.mulVec y) := by
      rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, hs.eq, dotProduct_comm]
    linarith
  have hlin (x : RVec n) :
      dotProduct x (P.mulVec d) + dotProduct x (Q.mulVec d) = dotProduct x (P.mulVec a) := by
    rw [← dotProduct_add, ← Matrix.add_mulVec, hd]
  have hdd : quad P d + quad Q d = dotProduct d (P.mulVec a) := hlin d
  refine ⟨by simpa using ht, fun x => ?_⟩
  have hPQ : quad (P + Q) (x - d) = quad P (x - d) + quad Q (x - d) := by
    unfold quad
    rw [Matrix.add_mulVec, dotProduct_add]
  rw [hPQ, hsub P hP.1 x a, hsub P hP.1 x d, hsub Q hQ.1 x d]
  linarith [hlin x]

/-- UR23 — Orthogonal dual lower-bound witness: for any `w` orthogonal to `range D`
(`Dᵀ w = 0`), every `v` satisfies `2 ⟨w, y⟩ - normSq w ≤ normSq (y - D v)`. -/
theorem dualBridge {m n : ℕ} (D : Rect m n) (y w : RVec m)
    (hw : D.transpose.mulVec w = 0) (v : RVec n) :
    2 * dotProduct w y - normSq w ≤ normSq (y - D.mulVec v) := by
  have he : dotProduct w (y - D.mulVec v) = dotProduct w y := by
    rw [dotProduct_sub, ← Matrix.dotProduct_transpose_mulVec, hw, dotProduct_zero, sub_zero]
  rw [← he]
  generalize y - D.mulVec v = u
  simp only [normSq, dotProduct, Finset.mul_sum, ← Finset.sum_sub_distrib]
  exact sum_le_sum fun i _ => by nlinarith [sq_nonneg (w i - u i)]

/-- UR24 — Exact-real weighted multi-observation skill-transfer KL certificate: for `0 < n`,
summing `terminalCertificate` across observations with nonnegative weights `0 ≤ w i`,
per-observation total perturbation diameters `diamLe ((∑ j, a i j) + r i) (R i)`, and Fisher
remainder bounds `√(softmaxVar (Z i) (r i)) ≤ ρ i`. -/
theorem weightedSkillCertificate {N n m : ℕ} (hn : 0 < n) (w : RVec N)
    (Z : Rect N n) (a : Fin N → Fin m → RVec n) (r : Fin N → RVec n) (R ρ : RVec N)
    (hw : ∀ i, 0 ≤ w i)
    (hd : ∀ i, diamLe ((∑ j, a i j) + r i) (R i))
    (hr : ∀ i, Real.sqrt (softmaxVar (Z i) (r i)) ≤ ρ i) :
    ∑ i, w i * klSoftmax (Z i) (Z i + ((∑ j, a i j) + r i)) ≤
      ∑ i, w i * (phi (R i) *
        (Real.sqrt (∑ j, ∑ k, covar (Z i) (a i j) (a i k)) + ρ i) ^ 2) := by
  refine sum_le_sum fun i _ => ?_
  exact mul_le_mul_of_nonneg_left (terminalCertificate hn (Z i) (r i) (a i) (R i) (ρ i)
    (hd i) (hr i)) (hw i)

private theorem weightedKLZeroIffVar {N n : ℕ} (hn : 0 < n) (w : RVec N)
    (Z U : Rect N n) (hw : ∀ i, 0 < w i) :
    (∑ i, w i * klSoftmax (Z i) (Z i + U i)) = 0 ↔
    (∑ i, w i * softmaxVar (Z i) (U i)) = 0 := by
  rw [sum_eq_zero_iff_of_nonneg fun i _ =>
        mul_nonneg (hw i).le (klSoftmaxNonneg hn (Z i) (Z i + U i)),
      sum_eq_zero_iff_of_nonneg fun i _ =>
        mul_nonneg (hw i).le (softmaxVarNonneg hn (Z i) (U i))]
  refine forall_congr' fun i => forall_congr' fun _ => ?_
  rw [mul_eq_zero, mul_eq_zero]
  simp only [(hw i).ne', false_or]
  constructor
  · intro hkl
    obtain ⟨c, hc⟩ := (zeroKLIffShift hn (Z i) (Z i + U i)).mp hkl
    have hu : U i = fun _ => c := by
      funext j
      have hj := hc j
      simp only [Pi.add_apply] at hj
      linarith
    have hmean : softmaxMean (Z i) (fun _ => c) = c := by
      unfold softmaxMean
      rw [← sum_mul, sum_softmaxVec_eq_one hn, one_mul]
    rw [hu]
    unfold softmaxVar
    rw [hmean]
    simp
  · intro hvar
    refine (zeroKLIffShift hn (Z i) (Z i + U i)).mpr ⟨softmaxMean (Z i) (U i), fun j => ?_⟩
    have hj : softmaxVec (Z i) j * (U i j - softmaxMean (Z i) (U i)) ^ 2 = 0 :=
      (sum_eq_zero_iff_of_nonneg fun k _ =>
        mul_nonneg (softmaxVec_pos hn (Z i) k).le (sq_nonneg _)).mp hvar j (mem_univ j)
    have hsq : (U i j - softmaxMean (Z i) (U i)) ^ 2 = 0 :=
      (mul_eq_zero.mp hj).resolve_left (softmaxVec_pos hn (Z i) j).ne'
    have heq : U i j = softmaxMean (Z i) (U i) := sub_eq_zero.mp (sq_eq_zero_iff.mp hsq)
    simp only [Pi.add_apply, heq]
    ring

/-- UR25 — Exact base-kernel zero-KL equivalence: for `0 < n`, strictly positive observation
weights `0 < w i`, and an exact finite observable Fisher identity
`baseCost B θ = ∑ i, w i * softmaxVar (Z i) (U i)`, base interference vanishes (`B θ = 0`) if
and only if weighted base KL vanishes. -/
theorem baseKernelZeroKL {N n k p : ℕ} (hn : 0 < n) (w : RVec N)
    (B : Rect k p) (θ : RVec p) (Z U : Rect N n)
    (hw : ∀ i, 0 < w i)
    (hEq : baseCost B θ = ∑ i, w i * softmaxVar (Z i) (U i)) :
    B.mulVec θ = 0 ↔ ∑ i, w i * klSoftmax (Z i) (Z i + U i) = 0 := by
  rw [← normSqEqZeroIff (B.mulVec θ)]
  change baseCost B θ = 0 ↔ _
  rw [hEq, weightedKLZeroIffVar hn w Z U hw]

/-- UR26 — Finite-remainder joint overlap obstruction lower bound: given orthogonal dual witness
`Dᵀ w = 0`, actual joint residual `e = Y - D v + r`, and remainder norm bound `√(normSq r) ≤ ρ`,
proves `(max 0 (√(max 0 (2 ⟨w, Y⟩ - normSq w)) - ρ))² ≤ normSq e`. -/
theorem jointOverlapFloor {m n : ℕ} (D : Rect m n) (Y w e r : RVec m) (v : RVec n) (ρ : ℝ)
    (hw : D.transpose.mulVec w = 0) (he : e = Y - D.mulVec v + r)
    (hr : Real.sqrt (normSq r) ≤ ρ) :
    max 0 (Real.sqrt (max 0 (2 * dotProduct w Y - normSq w)) - ρ) ^ 2 ≤ normSq e := by
  let toL2 : RVec m → EuclideanSpace ℝ (Fin m) := (WithLp.equiv 2 (RVec m)).symm
  have hnormSq (u : RVec m) : ‖toL2 u‖ ^ 2 = normSq u := by
    rw [EuclideanSpace.norm_sq_eq]
    unfold normSq
    refine sum_congr rfl fun i _ => ?_
    simp [toL2, Real.norm_eq_abs, sq_abs]
  have hnorm (u : RVec m) : ‖toL2 u‖ = Real.sqrt (normSq u) := by
    rw [← hnormSq u, Real.sqrt_sq (norm_nonneg _)]
  have hm : Real.sqrt (max 0 (2 * dotProduct w Y - normSq w)) ≤ ‖toL2 (Y - D.mulVec v)‖ := by
    rw [hnorm]
    exact Real.sqrt_le_sqrt (max_le (normSq_nonneg _) (dualBridge D Y w hw v))
  have hr' : ‖toL2 r‖ ≤ ρ := by rwa [hnorm]
  have hnt := (nonlinearTransfer (toL2 (Y - D.mulVec v)) (toL2 r)
    (Real.sqrt (max 0 (2 * dotProduct w Y - normSq w))) ρ hm hr').1
  have hsum : toL2 (Y - D.mulVec v) + toL2 r = toL2 e := by
    ext i
    simp [toL2, he]
  rw [hsum, hnormSq] at hnt
  exact hnt

/-- UR27 — Rank-bounded skill-increment KL obstruction: for `0 < n`, teacher probability floor
`0 < p ≤ softmaxVec (Z_T i) j`, per-row oscillation `diamLe (Z_θ i - Z_T i) R`, threshold-separated
(`0 ≤ τ`) top set `s` of squared singular values `σ_j(center (Z_T - Z_0))²`, and incremental
rank cap `(center (Z_θ - Z_0)).rank ≤ s.card`, proves
`phi (-R) * p * ∑_{j ∉ s} σ_j(center (Z_T - Z_0))² ≤ ∑_i klSoftmax (Z_T i) (Z_θ i)`. -/
theorem incrementRankFloor {m n : ℕ} (hn : 0 < n)
    (Z_T Z_0 Z_θ : Rect m n) (s : Finset (Fin n)) (τ p R : ℝ)
    (ht : 0 ≤ τ) (hp : 0 < p) (hm : ∀ i j, p ≤ softmaxVec (Z_T i) j)
    (hd : ∀ i, diamLe (Z_θ i - Z_T i) R)
    (hi : ∀ j ∈ s, τ ≤ svdSingVal (center (Z_T - Z_0)) j ^ 2)
    (ho : ∀ j ∉ s, svdSingVal (center (Z_T - Z_0)) j ^ 2 ≤ τ)
    (hr : (center (Z_θ - Z_0)).rank ≤ s.card) :
    phi (-R) * p * (∑ j ∈ sᶜ, svdSingVal (center (Z_T - Z_0)) j ^ 2) ≤
      ∑ i, klSoftmax (Z_T i) (Z_θ i) := by
  have hdiff : center (Z_T - Z_0) - center (Z_θ - Z_0) = center Z_T - center Z_θ := by
    ext i j
    simp only [Matrix.sub_apply, center, Matrix.of_apply, sum_sub_distrib]
    ring
  have hfrob := Vocab.frobLower (center (Z_T - Z_0)) (center (Z_θ - Z_0)) s τ ht hi ho hr
  rw [hdiff] at hfrob
  refine (mul_le_mul_of_nonneg_left hfrob (mul_nonneg (phiPos _).le hp.le)).trans ?_
  unfold frobSqRect frobInner
  rw [Finset.mul_sum]
  refine sum_le_sum fun i _ => ?_
  let u := Z_θ i - Z_T i
  have hk := (sharpSandwich hn (Z_T i) u R (hd i)).1
  rw [show Z_T i + u = Z_θ i by unfold u; abel] at hk
  refine le_trans ?_ hk
  rw [mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (phiPos _).le
  have he (j : Fin n) : (center Z_T - center Z_θ) i j * (center Z_T - center Z_θ) i j =
      (u j - (∑ k, u k) / (n : ℝ)) ^ 2 := by
    simp only [Matrix.sub_apply, center, Matrix.of_apply, u, Pi.sub_apply, sum_sub_distrib]
    ring
  simp_rw [he]
  refine (mul_le_mul_of_nonneg_left (avgLeast hn u (softmaxMean (Z_T i) u)) hp.le).trans ?_
  rw [Finset.mul_sum]
  unfold softmaxVar
  exact sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (hm i j) (sq_nonneg _)

/-- UR28 — Exact fiberwise state-collision barycenter decomposition and floor: for any
surjective state map `f : Fin N → Fin K`, strictly positive observation weights `0 < w i`, and
strictly positive normalized distributions `prob (p i)`, `prob (r j)`, setting
`W j = mass f w j` and fiber barycenters `m j v = (∑ i ∈ cell f j, w i * p i v) / W j`, proves
strict positivity `0 < W j`, valid distributions `prob (m j)`, the exact decomposition
`∑ i, w i * divg (p i) (r (f i)) = ∑ i, w i * divg (p i) (m (f i)) + ∑ j, W j * divg (m j) (r j)`,
and the collision floor `∑ i, w i * divg (p i) (m (f i)) ≤ ∑ i, w i * divg (p i) (r (f i))`. -/
theorem collisionFiberFloor {N K V : ℕ} (f : Fin N → Fin K)
    (p : Fin N → RVec V) (r : Fin K → RVec V) (w : RVec N)
    (hf : Function.Surjective f) (hw : ∀ i, 0 < w i)
    (hp : ∀ i, prob (p i)) (hr : ∀ j, prob (r j)) :
    let W : RVec K := mass f w
    let m : Fin K → RVec V := fun j v => (∑ i ∈ cell f j, w i * p i v) / W j
    (∀ j, 0 < W j ∧ prob (m j)) ∧
    ∑ i, w i * divg (p i) (r (f i)) =
      (∑ i, w i * divg (p i) (m (f i))) + ∑ j, W j * divg (m j) (r j) ∧
    ∑ i, w i * divg (p i) (m (f i)) ≤ ∑ i, w i * divg (p i) (r (f i)) := by
  intro W m
  have hc (j : Fin K) : (cell f j).Nonempty := by
    obtain ⟨i, rfl⟩ := hf j
    exact ⟨i, mem_filter.mpr ⟨mem_univ _, rfl⟩⟩
  have hW (j : Fin K) : 0 < W j := sum_pos (fun i _ => hw i) (hc j)
  have hm_prob (j : Fin K) : prob (m j) := by
    refine ⟨fun v => div_pos (sum_pos (fun i _ => mul_pos (hw i) ((hp i).1 v)) (hc j)) (hW j), ?_⟩
    unfold m
    rw [← sum_div, Finset.sum_comm]
    have hrow : ∑ i ∈ cell f j, ∑ v : Fin V, w i * p i v = W j := by
      unfold W mass
      refine sum_congr rfl fun i _ => ?_
      rw [← Finset.mul_sum, (hp i).2, mul_one]
    rw [hrow]
    exact div_self (hW j).ne'
  have hdiv_nonneg (j : Fin K) : 0 ≤ divg (m j) (r j) := by
    unfold divg
    exact finsetKLNonneg univ (m j) (r j) (fun v _ => (hm_prob j).1 v)
      (fun v _ => (hr j).1 v) (hm_prob j).2 (hr j).2
  have hdecomp : ∑ i, w i * divg (p i) (r (f i)) =
      (∑ i, w i * divg (p i) (m (f i))) + ∑ j, W j * divg (m j) (r j) := by
    have hL := (sum_fiberwise_of_maps_to (s := univ) (t := univ) (g := f)
      (fun _ _ => mem_univ _) (fun i => w i * divg (p i) (r (f i)))).symm
    have hR := (sum_fiberwise_of_maps_to (s := univ) (t := univ) (g := f)
      (fun _ _ => mem_univ _) (fun i => w i * divg (p i) (m (f i)))).symm
    rw [hL, hR, ← sum_add_distrib]
    refine sum_congr rfl fun j _ => ?_
    have hcell : univ.filter (fun x => f x = j) = cell f j := rfl
    rw [hcell]
    have hstep (i : Fin N) (hi : i ∈ cell f j) :
        w i * divg (p i) (r (f i)) =
        w i * divg (p i) (m (f i)) +
          ∑ v : Fin V, (w i * p i v) * Real.log (m j v / r j v) := by
      have hfi : f i = j := (mem_filter.mp hi).2
      rw [hfi]
      unfold divg
      rw [Finset.mul_sum, Finset.mul_sum, ← sum_add_distrib]
      refine sum_congr rfl fun v _ => ?_
      have hlog : Real.log (p i v / r j v) =
          Real.log (p i v / m j v) + Real.log (m j v / r j v) := by
        rw [← Real.log_mul (div_pos ((hp i).1 v) ((hm_prob j).1 v)).ne'
          (div_pos ((hm_prob j).1 v) ((hr j).1 v)).ne']
        congr 1
        field_simp [((hm_prob j).1 v).ne']
      rw [hlog]
      ring
    rw [sum_congr rfl hstep, sum_add_distrib]
    congr 1
    rw [Finset.sum_comm]
    unfold divg
    rw [Finset.mul_sum]
    refine sum_congr rfl fun v _ => ?_
    rw [← sum_mul]
    have hbar : ∑ i ∈ cell f j, w i * p i v = W j * m j v := by
      unfold m
      rw [mul_div_cancel₀ _ (hW j).ne']
    rw [hbar, mul_assoc]
  refine ⟨fun j => ⟨hW j, hm_prob j⟩, hdecomp, ?_⟩
  have hnonneg : 0 ≤ ∑ j, W j * divg (m j) (r j) :=
    sum_nonneg fun j _ => mul_nonneg (hW j).le (hdiv_nonneg j)
  linarith

/-- UR29 — Formal Capstone: Exact lossless portability criterion under supplied affine-carrier
Fisher identities. Given `0 < n`, strictly positive skill/base weights `ws, wb`, a matrix `P`
mapping into and fixing `ker B` (`B * P = 0`, `∀ v, B.mulVec v = 0 → P.mulVec v = v`), and
supplied exact finite observable Fisher identities
`skillCost A y θ = ∑ i, ws i * softmaxVar (ZT i) (us θ i)` and
`baseCost B θ = ∑ i, wb i * softmaxVar (Z0 i) (ub θ i)` for all `θ` (without assuming `us, ub`
themselves are affine), simultaneous zero weighted skill KL and zero weighted base KL is
achievable if and only if `y` lies in `range (A * P)`. -/
theorem losslessAffinePortIff {Ns Nb n ms mb p : ℕ} (hn : 0 < n)
    (A : Rect ms p) (B : Rect mb p) (P : Rect p p) (y : RVec ms)
    (ws : RVec Ns) (wb : RVec Nb) (ZT : Rect Ns n) (Z0 : Rect Nb n)
    (us : RVec p → Rect Ns n) (ub : RVec p → Rect Nb n)
    (hws : ∀ i, 0 < ws i) (hwb : ∀ i, 0 < wb i)
    (hP0 : B * P = 0) (hPfix : ∀ v, B.mulVec v = 0 → P.mulVec v = v)
    (hEqS : ∀ θ, skillCost A y θ = ∑ i, ws i * softmaxVar (ZT i) (us θ i))
    (hEqB : ∀ θ, baseCost B θ = ∑ i, wb i * softmaxVar (Z0 i) (ub θ i)) :
    (∃ θ,
      weightedKL ws ZT (ZT + us θ) = 0 ∧
      weightedKL wb Z0 (Z0 + ub θ) = 0) ↔
    ∃ v, (A * P).mulVec v = y := by
  have hiff (θ : RVec p) :
      (weightedKL ws ZT (ZT + us θ) = 0 ∧ weightedKL wb Z0 (Z0 + ub θ) = 0) ↔
      (A.mulVec θ = y ∧ B.mulVec θ = 0) := by
    have hS : weightedKL ws ZT (ZT + us θ) = 0 ↔ A.mulVec θ = y := by
      unfold weightedKL
      have hadd : ∀ i, (ZT + us θ) i = ZT i + us θ i := fun _ => rfl
      simp_rw [hadd]
      rw [weightedKLZeroIffVar hn ws ZT (us θ) hws, ← hEqS θ]
      unfold skillCost
      rw [normSqEqZeroIff, sub_eq_zero, eq_comm]
    have hB : weightedKL wb Z0 (Z0 + ub θ) = 0 ↔ B.mulVec θ = 0 := by
      unfold weightedKL
      have hadd : ∀ i, (Z0 + ub θ) i = Z0 i + ub θ i := fun _ => rfl
      simp_rw [hadd]
      exact (baseKernelZeroKL hn wb B θ Z0 (ub θ) hwb (hEqB θ)).symm
    exact and_congr hS hB
  simp_rw [hiff]
  exact protectedIff A B P y hP0 hPfix

end

end Chord.V73.UnifiedRep
