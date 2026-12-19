-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.UnifiedRepresentationAndSkillTransportV73
import Chord.UniversalParetoHubV80
import Chord.OutOfCoreStreamingTranspilerV80
import Chord.MinimaxVocabCoverageV80
import Chord.AdaptiveDyadicRetrievalV80

/-!
# Chord v8.0 Module #42 — Closed-Loop 0-Shot Compilation Failure Taxonomy, Unified Hub Proofs, and Transitive Architecture Inheritance

Exact-real (`ℝ`), finite-dimensional, and axiom-free integer formalization of zero-shot
compilation failure modes (`F1`–`F7`), decision-span (`answer` vs `<think>`) mechanisms,
conditional remediation certificates, and **Unified/Hub-space (`HubSpec`) theorems with explicit
transitive inheritance** down to all seven frontier and canonical architectures of Module #38
(`Chord.V80.FailureTaxonomy`).

## Architectural Principle — Prove Once in Unified/Hub Space, Inherit Transitively
General failure-mode, state-reset, Frobenius scale-erasure, peaked-teacher Fisher variance,
suffix-transport terminal-KL, protected-subspace, and cross-module (`#38`–`#42`) certificates are
proved **once** parametrically over any structurally ready `H : ParetoHub.HubSpec`
(`ParetoHub.ready H = true`, importing Modules `#37`–`#41` without duplicating per-model proofs),
and instantiated transitively via `FT76`–`FT78` onto all seven concrete Hub architectures
(`hubQwen3508B`, `hubQwen354B`, `hubQwen2505B`, `hubNemoChonk95B`, `hubDeepSeekV41`,
`hubQwen38Flash180B`, and `v80ParetoHubCanonical`) through Module #38's `readyLedger` and
`laneBridge`.

## Scope & Theorem Index (`FT01`–`FT78`)
The declarations are organized into four explicit logical levels distinguishing substantive
finite-dimensional/analytic results from elementary algebraic bookkeeping and integer consistency
checks; physical CUDA execution, finite-precision rounding, and empirical benchmark accuracy
remain external verification obligations.

- **Level I — Constructive Failure Witnesses & Algebraic Helpers (`FT01`–`FT14`, `FT16`–`FT33`,
  `FT37`–`FT44`, `FT47`–`FT48`, `FT55`–`FT56`, `FT58`–`FT64`, `FT66`–`FT68`):**
  - Substantive analytic & finite-dimensional results: `FT01`–`FT02` (exact binary KL `K` and
    strict monotonicity), `FT04` (zero-KL constant-shift sufficiency), `FT06`–`FT09` & `FT61`
    (2D RMSNorm depth-amplified ordering reversal over `{early, late}`), `FT12`–`FT13` & `FT60`
    (strict super- and sub-additive finite KL), `FT22` (finite-horizon recurrent suffix-transport
    unroll), `FT27`–`FT28` & `FT68` (nonasymptotic linear Bregman overshoot enclosure and direct
    `Chord.V70.klSoftmax` bridge with teacher-argmax / student-flip characterization), `FT31`–`FT32`
    (orthogonal pre-RMSNorm transition derivative and reciprocal scale sensitivity), `FT40`–`FT41`
    & `FT55`–`FT56` (SiLU crossing and positive finite KL from zero first-order derivative),
    `FT66` (flattened Frobenius-normalization positive-scale erasure), `FT67` (general
    finite-vocabulary peaked-teacher `softmaxVar` upper bound under `diamLe u R`).
  - Concrete scalar witnesses & elementary bookkeeping helpers: `FT03`, `FT05`, `FT10`–`FT11`,
    `FT14`, `FT16`–`FT21`, `FT23`–`FT26`, `FT29`–`FT30`, `FT33`, `FT37`–`FT39`, `FT42`–`FT44`,
    `FT47`–`FT48`, `FT58`–`FT59`, `FT62`–`FT64`.
- **Level II — Conditional Sufficient Certificates (`FT15`, `FT34`–`FT36`, `FT45`–`FT46`,
  `FT51`–`FT54`, `FT57`, `FT65`, `FT75`):**
  - Exact disjoint-support finite-KL additivity (`FT15`), matrix protected-subspace strict
    improvement via Module #37 `UR18` (`FT34`), span-protected rollback acceptance & monotonicity
    (`FT35`–`FT36`, `FT65`), two-sided finite-perturbation terminal-KL enclosure via Fisher seminorm
    and signed covariance cross-terms over `Chord.V70.klSoftmax` (`FT51`), uniform surrogate-to-
    terminal `2e`-optimality transfer (`FT52`), convex anchor-interpolation error preservation
    (`FT53`), three-point discrete convexity under pointwise maximum (`FT54`), one-step descent and
    geometric upper envelopes (`FT45`–`FT46`, `FT57`), and strict contraction with exact limit
    convergence `Filter.Tendsto k Filter.atTop (nhds c)` (`FT75`).
- **Level III — Axiom-Free Integer Arithmetic Consistency Ledgers (`FT49`–`FT50`):**
  - Kernel `decide` checks verifying exact integer arithmetic consistency of the displayed rounded
    contrast ledger (`FT49`) and stipulated Candidate `4A` four-tier/core parameter budget
    (`3,363,952,640` via `Sub5.fourTierVocabParams`, `FT50`). These check arithmetic identities
    only and do not axiomatize empirical runtime measurements.
- **Level IV — Unified Hub-Space Theorems & Transitive Architecture Inheritance (`FT69`–`FT74`,
  `FT76`–`FT78`):**
  - `FT69`: Genuine shared-matrix (`Rect 2 1`) tied input/output embedding KL reversal plus
    Hub-space `UnifiedRep.tiedIncrement` (`UR13`) and `ParetoHub.vocabGap` (`PH31`).
  - `FT70`: Formal Hub-space `PrefixState G K` teacher-state reset and 4-arm GDN/KV factorial
    Shapley decomposition over `Chord.V70.klSoftmax` on `RVec H.vocab` with exact matched-state,
    pure-GDN, pure-KV, and negative-cancellation witnesses.
  - `FT71`: Rectangular-matrix (`Rect m n`) Frobenius-normalization scale erasure via `frobSqRect`.
  - `FT72`: Unified Hub `H.ops.length`-stage suffix-transport two-sided signed Fisher terminal-KL
    and peaked-teacher `softmaxVar` certificate on `RVec H.vocab`.
  - `FT73`: Unified Hub answer-protected skill, minimax worst-domain KL obstruction (`MV04`), and
    protected-rollback remediation certificate on `RVec H.vocab`.
  - `FT74`: Unified Hub five-module cross-certification bundle (`#38` `ResourceBounds` + `#39`
    `OOC26`/`OOC28` exact-real vocab tiling + `#40` `MV07` `< 5%` PPL equivalence + `#41`
    `dilution_mean_shift` + `#42` `FT71`/`FT67`).
  - `FT76`–`FT78`: Transitive `HubFailureBundle H` inheritance theorem for any `ready H = true`
    architecture (and any `hs.all ready = true` family), one-line transitive instantiation across
    all seven architectures in Module #38's `readyLedger`, and exact `hubQwen354B` Candidate `4A`
    bridge connecting `ParetoHub.laneBridge` (`q4A = 3,363,952,640`) to `FT50` (`B = 509`).
-/

namespace Chord.V80.FailureTaxonomy
noncomputable section

open Finset Real Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V73
open Vocab OneShotQwen35 UnifiedRep
open Chord.V80.MinimaxVocab

/-! ## §1. Common Symmetric Binary KL Witness & Mode F1 (Rare-Domain Starvation) -/

/-- Exact symmetric binary KL magnitude `K x = log (cosh x)`. -/
def K (x : ℝ) : ℝ := log (cosh x)

/-- `FT01`: The symmetric two-logit perturbation `![x, -x]` around uniform logits `0 : RVec 2`
has exact forward KL divergence `Chord.V70.klSoftmax 0 ![x, -x] = K x = log (cosh x)`. -/
theorem FT01 (x : ℝ) :
    klSoftmax (0 : RVec 2) ![x, -x] = K x := by
  have h := MV20 (n := 2) (by decide) 0 ![x, -x]
  rw [zero_add] at h
  rw [h, K, cosh_eq, log_div (by positivity) (by norm_num)]
  norm_num [pot, pay, softmaxVec, Fin.sum_univ_two]

/-- `FT02`: `K` is strictly increasing on `[0, ∞)`. -/
theorem FT02 {x y : ℝ} (hx : 0 ≤ x) (hy : x < y) :
    K x < K y := by
  have hp (t : ℝ) (ht : 0 < t) : 0 < sinh t := by
    rw [sinh_eq]
    exact div_pos
      (sub_pos.mpr (exp_lt_exp.mpr (by linarith)))
      (by norm_num)
  have h := mul_pos
    (hp ((y + x) / 2) (by linarith))
    (hp ((y - x) / 2) (by linarith))
  apply log_lt_log (cosh_pos _)
  have a := cosh_add ((y + x) / 2) ((y - x) / 2)
  have b := cosh_sub ((y + x) / 2) ((y - x) / 2)
  rw [show (y + x) / 2 + (y - x) / 2 = y by ring] at a
  rw [show (y + x) / 2 - (y - x) / 2 = x by ring] at b
  linarith

/-- `FT03`: Zero perturbation yields zero symmetric binary KL (`K 0 = 0`). -/
@[simp] theorem FT03 : K 0 = 0 := by
  simp [K]

/-- `FT04`: Any constant-shift equivalent logit pair has exact zero forward KL
(`Chord.V70.klSoftmax z s = 0`) for nonempty vocabulary `0 < n`. -/
theorem FT04 {n : ℕ} (hn : 0 < n) (z s : RVec n)
    (h : ShiftEquivalent z s) :
    klSoftmax z s = 0 :=
  (zeroKLIffShift hn z s).2 h

/-- `FT05`: Mode F1 scalar pooled-frequency starvation witness. Whenever a rare group has strictly
positive weight `p ∈ (0, 1 / 2)`, sacrificing the rare group incurs strictly positive pooled KL
`0 < p * K 1` that is strictly smaller than sacrificing the dominant group `(1 - p) * K 1`,
while strictly degrading the rare group from `K 0 = 0` to `K 1`. -/
theorem FT05 (p : ℝ) (h0 : 0 < p) (hp : p < 1 / 2) :
    0 < p * K 1 ∧ p * K 1 < (1 - p) * K 1 ∧ K 0 < K 1 := by
  have h : K 0 < K 1 := FT02 le_rfl (by norm_num)
  have hpos : 0 < K 1 := FT03 ▸ h
  exact ⟨mul_pos h0 hpos, mul_lt_mul_of_pos_right (by linarith) hpos, h⟩

/-! ## §2. Mode F2 (RMSNorm Depth Amplification & Scale-Blind Allocation Reversal) -/

/-- Exact second-coordinate response of 2D unit-weight RMSNorm (`ε = 0`) applied to `(√2, t)`:
`Chord.rmsNorm 0 ![√2, t] 1 = t / √(1 + t^2 / 2)`. -/
def R (t : ℝ) : ℝ := t / √(1 + t ^ 2 / 2)

/-- `FT06`: Exact first-order derivative `R'(0) = 1` of the 2D RMSNorm coordinate witness at zero
defect. -/
theorem FT06 : HasDerivAt R 1 0 := by
  have a := hasDerivAt_id' (0 : ℝ)
  have b := (((a.pow 2).div_const 2).const_add 1).sqrt (by norm_num)
  have c := a.div b (by norm_num)
  convert c using 1
  · funext x; rfl
  · norm_num

/-- `FT07`: Exact RMSNorm coordinate witness evaluation at early defect `t = 4`: `R 4 = 4 / 3`. -/
theorem FT07 : R 4 = 4 / 3 := by
  have h : √(1 + (4 : ℝ) ^ 2 / 2) = 3 := by
    rw [show 1 + (4 : ℝ) ^ 2 / 2 = 3 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  rw [R, h]

/-- `FT08`: Exact finite normalized terminal ordering reversal for the stipulated 2-layer RMSNorm
network with skip-plus-gain `3`: late defect `6` produces strictly smaller normalized terminal
perturbation `R 6` than early defect `4` transported through `4 + 3 * R 4 = 8`. -/
theorem FT08 : R 6 < R (4 + 3 * R 4) := by
  rw [FT07, show (4 : ℝ) + 3 * (4 / 3) = 8 by norm_num, R, R]
  apply (div_lt_div_iff₀ (by positivity) (by positivity)).2
  have h :
      (6 * √(1 + (8 : ℝ) ^ 2 / 2)) ^ 2 <
      (8 * √(1 + (6 : ℝ) ^ 2 / 2)) ^ 2 := by
    rw [mul_pow, mul_pow,
      Real.sq_sqrt (by positivity),
      Real.sq_sqrt (by positivity)]
    norm_num
  exact lt_of_pow_lt_pow_left₀ 2 (by positivity) h

/-- `FT09`: Mode F2 triple ranking comparison on the stipulated 2-layer RMSNorm witness: local
squared error prefers deleting the early layer (`4^2 < 6^2`), whereas both linearized terminal
quadratic sensitivity (`6^2 < ((1 + 3) * 4)^2`) and exact nonlinear finite terminal KL
(`K (R 6) < K (R (4 + 3 * R 4))`) strictly prefer deleting the late layer. -/
theorem FT09 :
    (4 : ℝ) ^ 2 < 6 ^ 2 ∧
    (6 : ℝ) ^ 2 < ((1 + 3) * 4) ^ 2 ∧
    K (R 6) < K (R (4 + 3 * R 4)) :=
  ⟨by norm_num, by norm_num,
    FT02 (by unfold R; positivity) FT08⟩

/-! ## §3. Mode F3 (Coupled Input/Output Conflict) & Mode F4 (Signed Interactions) -/

/-- Stipulated 1D coupled-error scalar witness `tied x y = K (x + y * y)` combining an output-error
scalar `x` with an auxiliary squared shift `y^2`. See `FT69` for a genuine shared-matrix tied
embedding reversal derived from the same `Rect 2 1` matrix. -/
def tied (x y : ℝ) : ℝ := K (x + y * y)

/-- `FT10`: Stipulated scalar coupled-error ordering reversal witness: comparing `x` alone favors
`x = 0` over `x = 1` (`K 0 < K 1`), whereas evaluating `tied` on the stipulated pairs `(1, 0)` vs
`(0, 2)` reverses the ordering (`tied 1 0 < tied 0 2`). See `FT69` for the genuine shared-parameter
tied-embedding matrix witness. -/
theorem FT10 :
    K 0 < K 1 ∧ tied 1 0 < tied 0 2 := by
  norm_num [tied]
  constructor
  · simpa using (FT02 (x := 0) (y := 1) le_rfl (by norm_num))
  · exact FT02 (by norm_num) (by norm_num)

/-- `FT11`: Exact shared-scalar squared-error identity: matching both `+1` and `-1` with a single
shared scalar `x` has exact sum of squared errors `2 + 2 * x^2 ≥ 2`. -/
theorem FT11 (x : ℝ) :
    (x - 1) ^ 2 + (x + 1) ^ 2 = 2 + 2 * x ^ 2 := by
  ring

/-- `FT12`: Mode F4 constructive strict super-additivity witness: for any `x > 0`, aligned
perturbations exceed the additive sum of symmetric binary KL (`2 * K x < K (2 * x)`). -/
theorem FT12 (x : ℝ) (hx : 0 < x) :
    2 * K x < K (2 * x) := by
  have h : 0 < sinh x := by
    rw [sinh_eq]
    exact div_pos
      (sub_pos.mpr (exp_lt_exp.mpr (by linarith)))
      (by norm_num)
  unfold K
  rw [cosh_two_mul,
    show 2 * log (cosh x) = log (cosh x ^ 2) by
      rw [log_pow]
      norm_num]
  exact log_lt_log
    (pow_pos (cosh_pos _) _)
    (lt_add_of_pos_right _ (by positivity))

/-- `FT13`: Mode F4 constructive strict sub-additivity (cancellation) witness: for any `x > 0`,
opposing perturbations cancel completely (`K (x + -x) < K x + K (-x)`). -/
theorem FT13 (x : ℝ) (hx : 0 < x) :
    K (x + -x) < K x + K (-x) := by
  have h := FT02 le_rfl hx
  rw [add_neg_cancel, show K (-x) = K x by simp [K]]
  linarith [FT03]

/-- `FT14`: Elementary scalar quadratic interaction-plus-remainder bookkeeping identity. -/
theorem FT14 (a b r : ℝ) :
    (a + b + r) ^ 2 / 2 - a ^ 2 / 2 - b ^ 2 / 2 =
      a * b + (a + b) * r + r ^ 2 / 2 := by
  ring

/-- `FT15`: Exact sufficient finite-KL additivity certificate: if two logit perturbations `a, b`
have disjoint supports (`∀ i, a i = 0 ∨ b i = 0`) and `a` preserves the softmax partition function
(`∑ i, softmaxVec z i * exp (a i) = 1`), then `Chord.V70.klSoftmax z (z + (a + b))` equals the
exact sum `klSoftmax z (z + a) + klSoftmax z (z + b)`. -/
theorem FT15 {n : ℕ} (hn : 0 < n) (z a b : RVec n)
    (h : ∀ i, a i = 0 ∨ b i = 0)
    (ha : ∑ i, softmaxVec z i * exp (a i) = 1) :
    klSoftmax z (z + (a + b)) =
      klSoftmax z (z + a) + klSoftmax z (z + b) := by
  have m (v : RVec n) :
      ∑ i, softmaxVec z i * exp (v i) =
        (∑ i, exp ((z + v) i)) / ∑ i, exp (z i) := by
    rw [sum_div]
    refine sum_congr rfl fun i _ => ?_
    rw [Pi.add_apply, exp_add]
    unfold softmaxVec
    ring
  have e :
      ∑ i, softmaxVec z i * exp ((a + b) i) =
        ∑ i, softmaxVec z i * exp (b i) := by
    have u :
        ∀ i, softmaxVec z i * exp ((a + b) i) =
          softmaxVec z i * exp (a i) +
          softmaxVec z i * exp (b i) -
          softmaxVec z i := by
      intro i
      rcases h i with g | g <;> simp [g]
    simp only [
      u, sum_sub_distrib, sum_add_distrib,
      ha, sum_softmaxVec_eq_one hn]
    ring
  rw [m, div_eq_one_iff_eq (sum_exp_pos hn z).ne'] at ha
  rw [m, m, div_left_inj' (sum_exp_pos hn z).ne'] at e
  rw [MV20 hn, MV20 hn, MV20 hn]
  simp only [pot, ha, e]
  simp only [pay, Pi.add_apply, mul_add, sum_add_distrib]
  ring

/-! ## §4. Mode F5 (Answer-Span Starvation, Leverage, Recurrent Drift & Bregman Overshoot) -/

/-- `FT16`: Mechanism A scalar zero-projection starvation floor: for rare-span weight
`p ∈ (0, 1 / 2)`, deleting a unit-cost rare feature incurs positive pooled cost `0 < p * 1`
strictly below `(1 - p) * 1`, and no scalar compensation `c` along a zero-projection retained
direction can reduce `(1 - c * 0)^2 = 1`. -/
theorem FT16 (p : ℝ) (hp : 0 < p) (hq : p < 1 / 2) :
    p * 1 < (1 - p) * 1 ∧ 0 < p * 1 ∧
    ∀ c : ℝ, (1 - c * 0) ^ 2 = 1 :=
  ⟨by linarith, by linarith, by simp⟩

/-- `FT17`: Mode F5 weighted-loss reversal witness: for rare-span weight `p ∈ (0, 1 / 2)`,
exchanging `K 1` on the dominant span for `K 1` on the rare span yields positive pooled loss
strictly smaller than `(1 - p) * K 1 + p * K 0`, while strictly degrading the rare span from
`K 0` to `K 1`. -/
theorem FT17 (p : ℝ) (hp : 0 < p) (hq : p < 1 / 2) :
    0 < (1 - p) * K 0 + p * K 1 ∧
    (1 - p) * K 0 + p * K 1 < (1 - p) * K 1 + p * K 0 ∧
    K 0 < K 1 := by
  simpa only [FT03, mul_zero, zero_add, add_zero]
    using FT05 p hp hq

/-- `FT18`: Finite-dimensional Euclidean Cauchy–Schwarz inequality
`(∑ i, a i * h i)^2 ≤ (∑ i, a i^2) * (∑ i, h i^2)` (applied to externally whitened feature and
residual vectors in Mechanism B leverage diagnostics). -/
theorem FT18 {n : ℕ} (a h : RVec n) :
    (∑ i, a i * h i) ^ 2 ≤
      (∑ i, a i ^ 2) * ∑ i, h i ^ 2 :=
  sum_mul_sq_le_sq_mul_sq univ a h

/-- `FT19`: Mechanism B scalar inverse-curvature leverage ordering and ridge-shrinkage bias
identity: for `p ∈ (0, 1 / 2)` and `μ > 0`, `1 / (1 - p + μ) < 1 / (p + μ)` and
`(1 - p / (p + μ))^2 = (μ / (p + μ))^2`. -/
theorem FT19 (p μ : ℝ)
    (hp : 0 < p) (hq : p < 1 / 2) (hm : 0 < μ) :
    1 / (1 - p + μ) < 1 / (p + μ) ∧
    (1 - p / (p + μ)) ^ 2 = (μ / (p + μ)) ^ 2 := by
  refine ⟨one_div_lt_one_div_of_lt (by positivity) (by linarith), ?_⟩
  field_simp
  ring

/-- `FT20`: Elementary scalar Gated DeltaNet (`GDN`) state-update regrouping identity exposing the
effective scalar factor `a * (1 - b * k^2)`. -/
theorem FT20 (a b k s v : ℝ) :
    a * (s - b * (s * k) * k) + b * v * k =
      a * (1 - b * k ^ 2) * s + b * v * k := by
  ring

/-- `FT21`: Elementary one-step scalar recurrent state-perturbation decomposition into propagated
state error, operator mismatch, and instantaneous injection mismatch. -/
theorem FT21 (A B s t u v : ℝ) :
    (B * t + v) - (A * s + u) =
      B * (t - s) + (B - A) * s + (v - u) := by
  ring

/-- `FT22`: Exact finite-horizon scalar recurrent suffix-transport telescoping unroll over `N`
steps under backward-composed multipliers `P`. -/
theorem FT22 (N : ℕ) (a d e P : ℕ → ℝ)
    (h : ∀ i < N, e (i + 1) = a i * e i + d i)
    (g : ∀ i < N, P i = P (i + 1) * a i)
    (p : P N = 1) :
    e N = P 0 * e 0 +
      ∑ i ∈ range N, P (i + 1) * d i := by
  have w :
      ∑ i ∈ range N, P (i + 1) * d i =
      ∑ i ∈ range N,
        (P (i + 1) * e (i + 1) - P i * e i) := by
    refine sum_congr rfl fun i hi => ?_
    rw [h i (mem_range.mp hi), g i (mem_range.mp hi)]
    ring
  rw [w, sum_range_sub (fun i => P i * e i), p]
  ring

/-- `FT23`: One-step affine recursion upper envelope: `|a * e + d| ≤ r * |e| + B` whenever
`|a| ≤ r` and `|d| ≤ B` (represents contraction when additionally `r < 1`). -/
theorem FT23 (e d a r B : ℝ)
    (ha : |a| ≤ r) (hd : |d| ≤ B) :
    |a * e + d| ≤ r * |e| + B := by
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul]
  exact add_le_add
    (mul_le_mul_of_nonneg_right ha (abs_nonneg _)) hd

/-- `FT24`: Exact additive drift accumulation identity for unit-gain recurrence (`e 0 = 0`,
`e (i + 1) = e i + d i`). -/
theorem FT24 (e d : ℕ → ℝ) (h : e 0 = 0)
    (g : ∀ i, e (i + 1) = e i + d i) (N : ℕ) :
    e N = ∑ i ∈ range N, d i := by
  induction N with
  | zero => simpa using h
  | succ n ih => rw [g, ih, sum_range_succ]

/-- `FT25`: Peaked-teacher scalar quadratic upper bound (`e * R * m - (e * m)^2 ≤
e * (1 - e) * R^2` for `0 ≤ e ≤ 1 / 2`, `0 ≤ R`, and `m ≤ R`). See `FT67` for the general
finite-vocabulary `softmaxVar` theorem without one-sided restriction. -/
theorem FT25 (e m R : ℝ)
    (he : 0 ≤ e) (hu : e ≤ 1 / 2)
    (hr : 0 ≤ R) (hm : m ≤ R) :
    e * R * m - (e * m) ^ 2 ≤ e * (1 - e) * R ^ 2 := by
  have h : 0 ≤ R - e * (R + m) := by
    nlinarith
  nlinarith [mul_nonneg (mul_nonneg he (sub_nonneg.mpr hm)) h]

/-- `FT26`: Elementary scalar order equivalence `m - δ < 0 ↔ m < δ` (models a top-1 margin
crossing when initial teacher margin satisfies `0 ≤ m`). -/
theorem FT26 (m δ : ℝ) :
    m - δ < 0 ↔ m < δ := by
  constructor <;> intro <;> linarith

/-- Exact binary teacher-to-student KL expression parameterized by distinguished class-`0`
teacher probability `p` and student class-`0` logit deficit `x` (student class-`0` minus class-`1`
logit margin is `-x`, so student class-`0` probability is `1 / (1 + exp x)`; see `FT28`, `FT68`). -/
def tailKL (p x : ℝ) : ℝ :=
  p * x + log (1 + exp (-x)) +
    p * log p + (1 - p) * log (1 - p)

/-- `FT27`: Nonasymptotic linear Bregman overshoot remainder enclosure for arbitrary `p, x : ℝ`:
`tailKL p x` exceeds `p * x + p * log p + (1 - p) * log (1 - p)` by a nonnegative remainder bounded
above by `exp (-x)` (interpreting `p ∈ (0, 1)` as the class-`0` teacher probability gives
`-H(p) = p * log p + (1 - p) * log (1 - p)`). -/
theorem FT27 (p x : ℝ) :
    0 ≤ tailKL p x -
      (p * x + p * log p + (1 - p) * log (1 - p)) ∧
    tailKL p x -
      (p * x + p * log p + (1 - p) * log (1 - p)) ≤ exp (-x) := by
  have h := log_nonneg
    (show 1 ≤ 1 + exp (-x) by
      linarith [exp_pos (-x)])
  have g := log_le_sub_one_of_pos
    (show 0 < 1 + exp (-x) by positivity)
  unfold tailKL
  constructor <;> linarith

/-- `FT28`: Exact binary KL identity for distinguished class-`0` teacher probability `p ∈ (0, 1)`
and distinguished class-`0` student probability `1 / (1 + exp x)` (student margin `-x`; note that
for positive overshoot `x > 0`, `1 / (1 + exp x) < 1 / 2`, so class `0` becomes the student's
minority class): the binary KL divergence equals `tailKL p x` identically. -/
theorem FT28 (p x : ℝ) (hp : 0 < p) (hq : p < 1) :
    p * log (p / (1 / (1 + exp x))) +
    (1 - p) * log ((1 - p) / (1 / (1 + exp (-x)))) =
      tailKL p x := by
  have h : log (1 + exp x) = x + log (1 + exp (-x)) := by
    rw [show 1 + exp x = exp x * (1 + exp (-x)) by
          rw [mul_add, ← exp_add, add_neg_cancel, exp_zero]
          ring,
        log_mul (by positivity) (by positivity), log_exp]
  rw [log_div hp.ne' (by positivity),
      log_div (by norm_num) (by positivity),
      log_div (by linarith : 1 - p ≠ 0) (by positivity),
      log_div (by norm_num) (by positivity),
      log_one, h, tailKL]
  ring

/-- `FT29`: Elementary four-arm scalar contrast decomposition identity applicable to any four
externally supplied scalar measurements `(n, g, k, r)`. See `FT70` for the formal Hub-space
prefix-state reset and 4-arm GDN/KV Shapley theorem over `Chord.V70.klSoftmax`. -/
theorem FT29 (n g k r : ℝ) :
    n = r + (n - r) ∧
    n - r = (g - r) + (k - r) + (n - g - k + r) := by
  constructor <;> ring

/-- `FT30`: Exact binary cancellation witness: opposing unit perturbations (`1 + -1 = 0`) yield
strictly lower symmetric binary KL (`K (1 + -1) = 0`) than either perturbation in isolation
(`K 1 > 0`). -/
theorem FT30 :
    K (1 + -1) < K 1 := by
  rw [add_neg_cancel]
  exact FT02 le_rfl (by norm_num)

/-- `FT31`: Mechanism D exact orthogonal pre-RMSNorm transition derivative along baseline
`(√2 * s, 0)` and orthogonal perturbation `(0, t * v)` for `s > 0`: the derivative at `t = 0`
equals `x * v / s`. -/
theorem FT31 (s x v : ℝ) (hs : 0 < s) :
    HasDerivAt
      (fun t : ℝ =>
        x * (t * v) / √(s ^ 2 + (t * v) ^ 2 / 2))
      (x * v / s) 0 := by
  have a := (hasDerivAt_id' (0 : ℝ)).mul_const v
  have b := (((a.pow 2).div_const 2).const_add (s ^ 2)).sqrt
    (by simp [hs.ne'])
  have c := (a.const_mul x).div b
    (by simp [Real.sqrt_sq hs.le, hs.ne'])
  convert c using 1
  simp [Real.sqrt_sq hs.le, div_eq_mul_inv]
  field_simp

/-- `FT32`: Mechanism D strict reciprocal-scale increase (`0 < x`, `0 < s < t → x / t < x / s`). -/
theorem FT32 {x s t : ℝ}
    (hx : 0 < x) (hs : 0 < s) (ht : s < t) :
    x / t < x / s :=
  div_lt_div_of_pos_left hx hs ht

/-- `FT33`: Real-valued coordinate floor inequality `γ ≤ γ + (1 - 3 * γ) * p` for `0 ≤ p` and
`γ ≤ 1 / 3` (preserves a three-span probability-simplex floor `γ ∈ [0, 1 / 3]` when applied to
simplex weights summing to `1`). -/
theorem FT33 (p γ : ℝ) (hp : 0 ≤ p) (hg : γ ≤ 1 / 3) :
    γ ≤ γ + (1 - 3 * γ) * p := by
  nlinarith

/-- `FT34`: Matrix protected-subspace strict improvement via Module #37 `UR18`
(`protectedProjectionMinimum`): under kernel projection `B * P = 0` (`∀ v, B v = 0 → P v = v`),
projected normal equations `(A * P)ᵀ (y - (A * P) d) = 0`, and positive projected descent inner
product, `P d` achieves exact zero linear residual on protected constraint `B` while strictly
reducing `skillCost A y` (see `FT73` for the Hub-space zero-KL carrier connection). -/
theorem FT34 {m n k : ℕ}
    (A : Rect m n) (B : Rect k n) (P : Rect n n)
    (y : RVec m) (d : RVec n)
    (h : B * P = 0)
    (f : ∀ v, B.mulVec v = 0 → P.mulVec v = v)
    (g : (A * P).transpose.mulVec
      (y - (A * P).mulVec d) = 0)
    (u : 0 < dotProduct d
      ((A * P).transpose.mulVec y)) :
    B.mulVec (P.mulVec d) = 0 ∧
    skillCost A y (P.mulVec d) < normSq y := by
  obtain ⟨_, b, e⟩ :=
    protectedProjectionMinimum A B P y d h f g
  exact ⟨b, by rw [e]; linarith⟩

/-- `FT35`: Elementary guarded acceptance evaluation when overall loss strictly decreases (`y < x`)
and protected-span loss does not increase (`b ≤ a`). -/
theorem FT35 (x y a b : ℝ)
    (h : y < x) (g : b ≤ a) :
    (if y < x ∧ b ≤ a then (y, b) else (x, a)) =
      (y, b) := by
  simp [h, g]

/-- `FT36`: Unconditional one-step monotonicity of span-protected rollback: neither overall loss
nor protected-span loss increases under the guarded acceptance rule. -/
theorem FT36 (x y a b : ℝ) :
    let r := if y < x ∧ b ≤ a then (y, b) else (x, a)
    r.1 ≤ x ∧ r.2 ≤ a := by
  dsimp
  split
  · rename_i h
    exact ⟨h.1.le, h.2⟩
  · exact ⟨le_rfl, le_rfl⟩

/-! ## §5. Mode F6 (Retrieval Collision & Dilution) & Mode F7 (SwiGLU Crossing & Drift Ridge) -/

/-- `FT37`: Mode F6 retrieval page-mean collision witness: any summary decoder `f` receiving only
the arithmetic page mean maps `(1, -1)` and `(-1, 1)` to identical outputs despite `1 ≠ -1`. -/
theorem FT37 (f : ℝ → ℝ) :
    f ((1 + (-1)) / 2) = f (((-1) + 1) / 2) ∧
    (1 : ℝ) ≠ -1 := by
  norm_num

/-- `FT38`: Elementary Mode F6 token-average denominator-cancellation identity
`K 1 / (n + 1) * (n + 1) = K 1`. -/
theorem FT38 (n : ℕ) :
    K 1 / (n + 1 : ℝ) * (n + 1) = K 1 :=
  div_mul_cancel₀ _ (by positivity)

/-- `FT39`: Exact binary margin-preservation sufficiency: preserving the two-class logit difference
`y 0 - y 1 = z 0 - z 1` yields exact zero `Chord.V70.klSoftmax z y`. -/
theorem FT39 (z y : RVec 2)
    (h : y 0 - y 1 = z 0 - z 1) :
    klSoftmax z y = 0 := by
  apply FT04 (by decide)
  refine ⟨y 0 - z 0, ?_⟩
  intro i
  fin_cases i <;> simp
  linarith

/-- Scalar SiLU activation `gate x = x / (1 + exp (-x))`. -/
def gate (x : ℝ) : ℝ := x / (1 + exp (-x))

/-- `FT40`: Mode F7 SiLU zero-and-sign crossing witness (`gate 0 = 0`, `gate (-1) < 0`,
`0 < gate 1`). -/
theorem FT40 :
    gate 0 = 0 ∧ gate (-1) < 0 ∧ 0 < gate 1 := by
  refine ⟨by simp [gate],
    div_neg_of_neg_of_pos (by norm_num) (by positivity),
    div_pos (by norm_num) (by positivity)⟩

/-- `FT41`: Exact SiLU symmetric crossing identity: `gate x - gate (-x) = x` for all `x ∈ ℝ`. -/
theorem FT41 (x : ℝ) :
    gate x - gate (-x) = x := by
  rw [gate, gate, neg_neg, exp_neg]
  field_simp
  ring

/-- `FT42`: Irreducible two-target sum-of-squared-errors floor: for every scalar `c`, the sum of
squared errors against targets `+1` and `-1` is at least `2` (`2 ≤ (1 - c)^2 + (-1 - c)^2`). -/
theorem FT42 (c : ℝ) :
    2 ≤ (1 - c) ^ 2 + (-1 - c) ^ 2 := by
  nlinarith [sq_nonneg c]

/-- `FT43`: Exact conditional scalar proximal-ridge residual identity (`y - u = μ * u →
(y - u)^2 = y^2 - u^2 - 2 * μ * u^2`; represents strict residual decrease `(y - u)^2 < y^2`
whenever `0 ≤ μ` and `u ≠ 0`). -/
theorem FT43 (y u μ : ℝ)
    (h : y - u = μ * u) :
    (y - u) ^ 2 = y ^ 2 - u ^ 2 - 2 * μ * u ^ 2 := by
  linear_combination -2 * u * h

/-- `FT44`: Elementary scalar adaptive drift-absorption identity (`a + η * b = y →
(y - a - b)^2 = ((1 - η) * b)^2`). -/
theorem FT44 (y a b η : ℝ)
    (h : a + η * b = y) :
    (y - a - b) ^ 2 = ((1 - η) * b) ^ 2 := by
  rw [← h]
  ring

/-! ## §6. Closed-Loop Certificates, Integer Ledgers & General Finite-Vocab Theorems -/

/-- `FT45`: Elementary one-step improvement implication under the supplied loss accounting
`y = x - g + r` when `r < g`. -/
theorem FT45 (x y g r : ℝ)
    (h : y = x - g + r) (hr : r < g) :
    y < x := by
  linarith

/-- `FT46`: Strict one-step descent relative to reference level `c` (`y < x`) whenever
`y - c ≤ q * (x - c)`, `c < x`, and `q < 1` (note: `c` is a reference threshold rather than an
enforced lower bound on `y`; see `FT75` for the lower-bounded contraction regime). -/
theorem FT46 (x y c q : ℝ)
    (h : y - c ≤ q * (x - c)) (u : c < x)
    (v : q < 1) :
    y < x := by
  nlinarith

/-- `FT47`: Elementary positive-denominator cancellation identity `(k / d) * d = k` for `0 < d`. -/
theorem FT47 (d k : ℝ) (hd : 0 < d) :
    k / d * d = k :=
  div_mul_cancel₀ _ hd.ne'

/-- `FT48`: Elementary interval translation mapping a joint-loss enclosure `l ≤ c ≤ u` to the
interaction residual `c - a - b`. -/
theorem FT48 (a b c l u : ℝ)
    (h : l ≤ c) (g : c ≤ u) :
    l - a - b ≤ c - a - b ∧ c - a - b ≤ u - a - b := by
  constructor <;> linarith

/-- `FT49`: Axiom-free kernel `decide` integer consistency check for the displayed rounded
empirical contrast ledger (scaled by `10^5` for the first two identities and `10^6` for the
third). Verifies integer arithmetic consistency only; does not axiomatize empirical measurements. -/
theorem FT49 :
    35450 + 20276 = 53481 + 2245 ∧
    1406 + 31265 + 476 = 33147 ∧
    111173 + 512497 = 623670 := by
  decide

/-- `FT50`: Axiom-free kernel `decide` verification of the stipulated Candidate `4A` four-tier
vocabulary parameter count (`294,267,904` via `Sub5.fourTierVocabParams`), pruned core count
(`3,069,684,736`), total deployed count (`3,363,952,640`), exact `509`-group FFN width budget
(`229,760`), G2 early-floor feasibility (`18 * 16 + 13 * 16 + 13 = 509`), balanced budget
(`32 * 16 - 3 = 509`), and integer floor-division `4 / 5` cap slack (`648,396` params). -/
theorem FT50 :
    let v := Sub5.fourTierVocabParams
      32768 2560 26944 40416 67360 80832
      1600 1120 880 720
    let c :=
      4205751296 - 248320 * 2560 - 509 * (3 * 2560 * 128)
    v = 294267904 ∧
    c = 3069684736 ∧
    c + v = 3363952640 ∧
    32 * 9216 - 509 * 128 = 229760 ∧
    18 * 16 + 13 * 16 + 13 = 509 ∧
    32 * 16 - 3 = 509 ∧
    4205751296 * 4 / 5 - (c + v) = 648396 := by
  decide

/-- `FT51`: Two-sided finite-perturbation terminal-KL certificate over `Chord.V70.klSoftmax` using
the Fisher seminorm `sd` and signed covariance cross-terms `covar`: for `0 < n`, multi-source
perturbations `a : Fin m → RVec n` with remainder `r`, total oscillation bound
`diamLe ((∑ i, a i) + r) D`, and remainder Fisher seminorm `sd z r ≤ ε`, proves both lower and
upper finite-perturbation KL enclosures around `t = √(∑ i, ∑ j, covar z (a i) (a j))`. -/
theorem FT51 {n m : ℕ} (hn : 0 < n)
    (z r : RVec n) (a : Fin m → RVec n)
    (D ε : ℝ)
    (h : diamLe ((∑ i, a i) + r) D)
    (g : sd z r ≤ ε) :
    let t := √(∑ i, ∑ j, covar z (a i) (a j))
    let k := klSoftmax z (z + ((∑ i, a i) + r))
    phi (-D) * (max 0 (t - ε)) ^ 2 ≤ k ∧
    k ≤ phi D * (t + ε) ^ 2 := by
  intro t k
  refine ⟨?_, terminalCertificate hn z r a D ε h g⟩
  refine le_trans ?_ (sharpSandwich hn z _ D h).1
  apply mul_le_mul_of_nonneg_left _ (MV03 _).le
  let u := ∑ i, a i
  have q : t = sd z u := by
    unfold t sd u
    rw [sourceGram]
  have e : sd z (0 : RVec n) = 0 := by
    simp [sd, softmaxVar, softmaxMean]
  have b := (MV14 hn z u r 0).1
  rw [e, add_zero, sub_zero] at b
  have j : max 0 (t - ε) ≤ sd z (u + r) :=
    max_le (Real.sqrt_nonneg _) (by linarith)
  have v : 0 ≤ softmaxVar z (u + r) :=
    sum_nonneg fun i _ =>
      mul_nonneg (softmaxVec_pos hn z i).le (sq_nonneg _)
  have p := pow_le_pow_left₀ (le_max_left _ _) j 2
  unfold sd at p
  rw [Real.sq_sqrt v] at p
  exact p

/-- `FT52`: Uniform surrogate-to-terminal optimality transfer: any exact minimizer `x` of a
surrogate `C` uniformly within `e` of true terminal loss `L` is `2 * e`-optimal for `L`. -/
theorem FT52 {X : Type}
    (C L : X → ℝ) (x : X) (e : ℝ)
    (h : ∀ y, C x ≤ C y)
    (g : ∀ y, |L y - C y| ≤ e) :
    ∀ y, L x ≤ L y + 2 * e := by
  intro y
  linarith [
    (abs_le.mp (g x)).2,
    (abs_le.mp (g y)).1,
    h y]

/-- `FT53`: Convex-combination anchor interpolation preserves a uniform pointwise error bound `e`. -/
theorem FT53 (x y t a b e : ℝ)
    (ht : 0 ≤ t) (hu : t ≤ 1)
    (h : |x - a| ≤ e) (g : |y - b| ≤ e) :
    |(t * x + (1 - t) * y) - (t * a + (1 - t) * b)| ≤ e := by
  rw [show
    (t * x + (1 - t) * y) - (t * a + (1 - t) * b) =
    t * (x - a) + (1 - t) * (y - b) by ring]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul,
    abs_of_nonneg ht,
    abs_of_nonneg (sub_nonneg.mpr hu)]
  linarith [
    mul_le_mul_of_nonneg_left h ht,
    mul_le_mul_of_nonneg_left g (sub_nonneg.mpr hu)]

/-- `FT54`: Discrete monotonicity and discrete convexity guard: the pointwise maximum of two
monotone discretely-convex three-point sequences remains monotone and discretely convex. -/
theorem FT54 (a b c x y z : ℝ)
    (h : a ≤ b) (g : b ≤ c)
    (u : x ≤ y) (v : y ≤ z)
    (q : b - a ≤ c - b) (r : y - x ≤ z - y) :
    max a x ≤ max b y ∧
    max b y ≤ max c z ∧
    max b y - max a x ≤ max c z - max b y := by
  refine ⟨max_le_max h u, max_le_max g v, ?_⟩
  rcases le_total b y with e | e
  · rw [max_eq_right e]
    linarith [le_max_right a x, le_max_right c z]
  · rw [max_eq_left e]
    linarith [le_max_left a x, le_max_left c z]

/-- `FT55`: Mode F7 revived SwiGLU feature witness: for any positive activation `x > 0`, the tied
scalar SwiGLU product `x * gate x` yields strictly positive finite KL `0 < K (x * gate x)`. -/
theorem FT55 (x : ℝ) (hx : 0 < x) :
    0 < K (x * gate x) := by
  have h : 0 < x * gate x :=
    mul_pos hx (div_pos hx (by positivity))
  simpa using FT02 le_rfl h

/-- `FT56`: Zero first-order derivative at origin `0` for the tied scalar SwiGLU product
`t ↦ t * gate t` of `FT55`, proving positive finite damage can arise from zero first-order
saliency. -/
theorem FT56 :
    HasDerivAt (fun t : ℝ => t * gate t) 0 0 := by
  have a := hasDerivAt_id' (0 : ℝ)
  have b := a.div (a.neg.exp.const_add 1) (by simp)
  have c := a.mul b
  convert c using 1
  · funext x; simp [gate]
  · simp

/-- `FT57`: Exact geometric upper envelope `k n - c ≤ q ^ n * (k 0 - c)` over `n` rounds for any
nonnegative factor `0 ≤ q` (see `FT75` for the strict contraction regime `0 ≤ q < 1` with lower
floor `∀ i, c ≤ k i` and exact convergence to `c`). -/
theorem FT57 (k : ℕ → ℝ) (c q : ℝ) (hq : 0 ≤ q)
    (h : ∀ i, k (i + 1) - c ≤ q * (k i - c)) (n : ℕ) :
    k n - c ≤ q ^ n * (k 0 - c) := by
  induction n with
  | zero => simp
  | succ i ih =>
    refine (h i).trans ?_
    rw [pow_succ', mul_assoc]
    exact mul_le_mul_of_nonneg_left ih hq

/-- `FT58`: Mode F6 collision-induced sum-of-squared-errors floor: whenever two inputs collide
under a summary decoder (`f s = f t`), the sum of squared errors against targets `(+1, -1)` is at
least `2`. -/
theorem FT58 (s t : ℝ) (f : ℝ → ℝ)
    (h : f s = f t) :
    2 ≤ (1 - f s) ^ 2 + (-1 - f t) ^ 2 := by
  rw [h]
  exact FT42 _

/-- `FT59`: Elementary exact scalar compensation identity when the retained feature `u ≠ 0` spans
the target `v`. -/
theorem FT59 (u v : ℝ) (h : u ≠ 0) :
    (v - u * (v / u)) ^ 2 = 0 := by
  rw [mul_div_cancel₀ _ h, sub_self]
  norm_num

/-- `FT60`: Simultaneous positive (super-additive) and negative (sub-additive) finite-KL
interaction witnesses at any positive perturbation magnitude `x > 0`. -/
theorem FT60 (x : ℝ) (hx : 0 < x) :
    K 0 < K x ∧
    K (x + -x) < K x + K (-x) ∧
    K x + K x < K (2 * x) :=
  ⟨FT02 le_rfl hx,
    FT13 x hx,
    by linarith [FT12 x hx]⟩

/-- Binary choice selector between early (`true`) and late (`false`) alternatives. -/
def pick (early : Bool) (a b : ℝ) : ℝ :=
  if early then a else b

/-- `FT61`: Exhaustive global optimality comparison over `{true, false}` on the stipulated
two-choice RMSNorm witness: local squared error selects `true` (early), whereas both linearized
terminal quadratic sensitivity and exact finite terminal KL select `false` (late). -/
theorem FT61 :
    (∀ i : Bool,
      pick true (4 ^ 2) (6 ^ 2) ≤ pick i (4 ^ 2) (6 ^ 2)) ∧
    (∀ i : Bool,
      pick false (16 ^ 2) (6 ^ 2) ≤ pick i (16 ^ 2) (6 ^ 2)) ∧
    (∀ i : Bool,
      pick false (K (R (4 + 3 * R 4))) (K (R 6)) ≤
      pick i (K (R (4 + 3 * R 4))) (K (R 6))) := by
  obtain ⟨_, _, c⟩ := FT09
  refine ⟨?_, ?_, ?_⟩
  · intro i
    cases i <;> norm_num [pick]
  · intro i
    cases i <;> norm_num [pick]
  · intro i
    cases i
    · exact le_rfl
    · exact c.le

/-- `FT62`: Exact linear-in-time coherent recurrent drift accumulation (`e N = N * d`). -/
theorem FT62 (d : ℝ) (N : ℕ) (e : ℕ → ℝ)
    (h : e 0 = 0)
    (g : ∀ i, e (i + 1) = e i + d) :
    e N = N * d := by
  simpa using FT24 e (fun _ => d) h g N

/-- `FT63`: Forced deletion under the binary real-valued objective `pick a (1 - p) p`: for any
`p < 1 / 2` (interpreting `p ∈ (0, 1 / 2)` as rare-span mixture weight), every minimizer satisfies
`a = false` and incurs unit rare-span loss `1`. -/
theorem FT63 (p : ℝ)
    (hq : p < 1 / 2)
    (a : Bool)
    (h : pick a (1 - p) p ≤ pick false (1 - p) p) :
    a = false ∧ pick a 0 1 = 1 := by
  cases a
  · exact ⟨rfl, rfl⟩
  · simp [pick] at h
    linarith

/-- `FT64`: Span-reweighted reversal of `FT63`: for any `1 / 2 < w` (interpreting `w ∈ (1 / 2, 1)`
as reweighted rare-span mixture weight), every minimizer of `pick a (1 - w) w` satisfies `a = true`
with zero rare-span loss `0`. -/
theorem FT64 (w : ℝ) (hw : 1 / 2 < w) (a : Bool)
    (h : pick a (1 - w) w ≤ pick true (1 - w) w) :
    a = true ∧ pick a 0 1 = 0 := by
  cases a
  · simp [pick] at h
    linarith
  · exact ⟨rfl, rfl⟩

/-- `FT65`: Strict coupled improvement under answer-protected rollback: whenever net overall gain
exceeds coupled penalty (`r < g`) and protected-span loss does not increase (`b ≤ a`), the guarded
update is accepted with strictly lower overall loss and non-increasing protected-span loss. -/
theorem FT65 (x y a b g r : ℝ)
    (h : y = x - g + r) (hr : r < g) (ha : b ≤ a) :
    let t := if y < x ∧ b ≤ a then (y, b) else (x, a)
    t.1 < x ∧ t.2 ≤ a := by
  have u := FT45 x y g r h hr
  rw [FT35 x y a b u ha]
  exact ⟨u, ha⟩

/-- `FT66`: Exact flattened Frobenius/Euclidean-normalization positive-scale erasure: for any
positive scalar `c > 0` and nonzero flattened sensitivity vector `G : RVec n` (`0 < ∑ i, (G i)^2`),
dividing `c * G` by its Euclidean norm `√(∑ j, (c * G j)^2)` equals dividing `G` by
`√(∑ j, (G j)^2)` identically, erasing arbitrary isotropic scalar depth-amplification factors `c`
in the exact-real normalization branch (see `FT71` for the matrix `Rect m n` form via
`frobSqRect`). -/
theorem FT66 {n : ℕ} (G : RVec n) (c : ℝ) (hc : 0 < c)
    (hG : 0 < ∑ i, (G i) ^ 2) :
    (fun i => (c * G i) / √(∑ j, (c * G j) ^ 2)) =
    (fun i => G i / √(∑ j, (G j) ^ 2)) := by
  funext i
  have hsum : ∑ j, (c * G j) ^ 2 = c ^ 2 * ∑ j, (G j) ^ 2 := by
    rw [mul_sum]
    refine sum_congr rfl fun j _ => ?_
    ring
  rw [hsum, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le]
  have hsqrt : √(∑ j, (G j) ^ 2) ≠ 0 := (Real.sqrt_pos.mpr hG).ne'
  field_simp [hc.ne', hsqrt]

/-- `FT67`: General finite-vocabulary peaked-teacher Fisher variance bound: for any vocabulary
size `n`, peak token `i0 : Fin n` (which witnesses `0 < n`), teacher logits `z : RVec n` with
`softmaxVec z i0 = 1 - e` and `e ≤ 1 / 2`, and arbitrary logit perturbation `u : RVec n` of
oscillation at most `R` (`diamLe u R`), proves `softmaxVar z u ≤ e * (1 - e) * R^2` with no
one-sided restriction on `u`. -/
theorem FT67 {n : ℕ} (z u : RVec n) (i0 : Fin n)
    (e R : ℝ) (hu : e ≤ 1 / 2)
    (htop : softmaxVec z i0 = 1 - e)
    (hdiam : diamLe u R) :
    softmaxVar z u ≤ e * (1 - e) * R ^ 2 := by
  have hn : 0 < n := Fin.pos i0
  let p : RVec n := softmaxVec z
  let v : RVec n := fun i => u i - u i0
  have hsum_p : ∑ i, p i = 1 := sum_softmaxVec_eq_one hn z
  have hp_nonneg : ∀ i, 0 ≤ p i := fun i => (softmaxVec_pos hn z i).le
  have htop_le_one : p i0 ≤ 1 := by
    calc
      p i0 ≤ ∑ i, p i := single_le_sum (fun i _ => hp_nonneg i) (mem_univ i0)
      _ = 1 := hsum_p
  have he : 0 ≤ e := by
    have : 1 - e ≤ 1 := htop ▸ htop_le_one
    linarith
  have hv0 : v i0 = 0 := sub_self (u i0)
  have hshift : softmaxVar z u = softmaxVar z v := by
    unfold softmaxVar softmaxMean
    have hmean : ∑ i, p i * v i = (∑ i, p i * u i) - u i0 := by
      calc
        ∑ i, p i * v i = ∑ i, (p i * u i - p i * u i0) := by
          refine sum_congr rfl fun i _ => ?_
          dsimp [v]; ring
        _ = (∑ i, p i * u i) - ∑ i, p i * u i0 := sum_sub_distrib _ _
        _ = (∑ i, p i * u i) - (∑ i, p i) * u i0 := by rw [← sum_mul]
        _ = (∑ i, p i * u i) - u i0 := by rw [hsum_p, one_mul]
    rw [hmean]
    refine sum_congr rfl fun i _ => ?_
    dsimp [v]; ring
  rw [hshift]
  have hne : (univ : Finset (Fin n)).Nonempty :=
    ⟨i0, mem_univ i0⟩
  let mMin : ℝ := univ.inf' hne v
  let mMax : ℝ := univ.sup' hne v
  have hmin_le : ∀ i, mMin ≤ v i := fun i => inf'_le v (mem_univ i)
  have hle_max : ∀ i, v i ≤ mMax := fun i => le_sup' v (mem_univ i)
  have hA : 0 ≤ -mMin := by linarith [hmin_le i0, hv0]
  have hB : 0 ≤ mMax := by linarith [hle_max i0, hv0]
  let A : ℝ := -mMin
  let B : ℝ := mMax
  have hAB_le_R : A + B ≤ R := by
    obtain ⟨imax, _, himax⟩ := exists_mem_eq_sup' hne v
    obtain ⟨imin, _, himin⟩ := exists_mem_eq_inf' hne v
    have hd := hdiam imax imin
    dsimp [A, B, mMax, mMin]
    rw [himax, himin]
    dsimp [v]
    linarith
  have hR_nonneg : 0 ≤ R := by linarith
  by_cases hAB : A + B = 0
  · have hv_zero : ∀ i, v i = 0 := by
      intro i
      have h1 : -A ≤ v i := by dsimp [A]; linarith [hmin_le i]
      have h2 : v i ≤ B := hle_max i
      linarith
    have hvar0 : softmaxVar z v = 0 := by
      unfold softmaxVar softmaxMean
      simp [hv_zero]
    rw [hvar0]
    have h1me : 0 ≤ 1 - e := by linarith
    positivity
  · have hAB_pos : 0 < A + B := lt_of_le_of_ne (by linarith) (Ne.symm hAB)
    let t : Fin n → ℝ := fun i => (v i + A) / (A + B)
    have ht_bounds : ∀ i, 0 ≤ t i ∧ t i ≤ 1 := by
      intro i
      have h1 : 0 ≤ v i + A := by dsimp [A]; linarith [hmin_le i]
      have h2 : v i + A ≤ A + B := by dsimp [B]; linarith [hle_max i]
      exact ⟨div_nonneg h1 hAB_pos.le, (div_le_one hAB_pos).2 h2⟩
    have hv_rep : ∀ i, v i = t i * B - (1 - t i) * A := by
      intro i
      dsimp [t]
      field_simp [hAB_pos.ne']
      ring
    have hv_sq_le : ∀ i, v i ^ 2 ≤ t i * B ^ 2 + (1 - t i) * A ^ 2 := by
      intro i
      have htb := ht_bounds i
      have h1 : 0 ≤ t i * (1 - t i) * (A + B) ^ 2 := by
        have ht0 : 0 ≤ t i := htb.1
        have ht1 : 0 ≤ 1 - t i := sub_nonneg.mpr htb.2
        positivity
      rw [hv_rep i]
      nlinarith
    let S : Finset (Fin n) := univ.erase i0
    have hsum_S : ∑ i ∈ S, p i = e := by
      have hadd := add_sum_erase univ p (mem_univ i0)
      have h0 : p i0 = 1 - e := htop
      dsimp [S]
      linarith
    let y : ℝ := ∑ i ∈ S, p i * t i
    let x : ℝ := ∑ i ∈ S, p i * (1 - t i)
    have hx_nonneg : 0 ≤ x :=
      sum_nonneg fun i _ => mul_nonneg (hp_nonneg i) (sub_nonneg.mpr (ht_bounds i).2)
    have hy_nonneg : 0 ≤ y :=
      sum_nonneg fun i _ => mul_nonneg (hp_nonneg i) (ht_bounds i).1
    have hxy : x + y = e := by
      dsimp [x, y]
      rw [← sum_add_distrib]
      calc
        ∑ i ∈ S, (p i * (1 - t i) + p i * t i) = ∑ i ∈ S, p i := by
          refine sum_congr rfl fun i _ => ?_; ring
        _ = e := hsum_S
    have hmean_eq : softmaxMean z v = y * B - x * A := by
      unfold softmaxMean
      rw [← add_sum_erase univ (fun i => p i * v i) (mem_univ i0)]
      change p i0 * v i0 + ∑ i ∈ S, p i * v i = y * B - x * A
      rw [hv0, mul_zero, zero_add]
      dsimp [y, x]
      rw [sum_mul, sum_mul, ← sum_sub_distrib]
      refine sum_congr rfl fun i _ => ?_
      rw [hv_rep i]
      ring
    have hvar_eq : softmaxVar z v = (∑ i, p i * v i ^ 2) - (softmaxMean z v) ^ 2 := by
      unfold softmaxVar
      have h_expand :
          ∑ i, p i * (v i - softmaxMean z v) ^ 2 =
          (∑ i, p i * v i ^ 2) - 2 * softmaxMean z v * (∑ i, p i * v i) +
          (∑ i, p i) * (softmaxMean z v) ^ 2 := by
        calc
          ∑ i, p i * (v i - softmaxMean z v) ^ 2
              = ∑ i, (p i * v i ^ 2 - 2 * softmaxMean z v * (p i * v i) +
                  p i * (softmaxMean z v) ^ 2) := by
                refine sum_congr rfl fun i _ => ?_; ring
          _ = (∑ i, p i * v i ^ 2) - ∑ i, 2 * softmaxMean z v * (p i * v i) +
                ∑ i, p i * (softmaxMean z v) ^ 2 := by
                rw [sum_add_distrib, sum_sub_distrib]
          _ = (∑ i, p i * v i ^ 2) - 2 * softmaxMean z v * (∑ i, p i * v i) +
                (∑ i, p i) * (softmaxMean z v) ^ 2 := by
                rw [← mul_sum, ← sum_mul]
      rw [h_expand, hsum_p]
      change (∑ i, p i * v i ^ 2) - 2 * softmaxMean z v * softmaxMean z v +
          1 * softmaxMean z v ^ 2 = _
      ring
    have hsq_le : ∑ i, p i * v i ^ 2 ≤ y * B ^ 2 + x * A ^ 2 := by
      rw [← add_sum_erase univ (fun i => p i * v i ^ 2) (mem_univ i0)]
      change p i0 * v i0 ^ 2 + ∑ i ∈ S, p i * v i ^ 2 ≤ y * B ^ 2 + x * A ^ 2
      rw [hv0, zero_pow (by decide), mul_zero, zero_add]
      dsimp [y, x]
      rw [sum_mul, sum_mul, ← sum_add_distrib]
      refine sum_le_sum fun i _ => ?_
      have := mul_le_mul_of_nonneg_left (hv_sq_le i) (hp_nonneg i)
      linarith
    have hquad_le :
        y * B ^ 2 + x * A ^ 2 - (y * B - x * A) ^ 2 ≤ e * (1 - e) * (A + B) ^ 2 := by
      have h1 : 0 ≤ y * (1 - 2 * x - y) * A ^ 2 := by
        have : 0 ≤ 1 - 2 * x - y := by linarith
        positivity
      have h2 : 0 ≤ x * (1 - x - 2 * y) * B ^ 2 := by
        have : 0 ≤ 1 - x - 2 * y := by linarith
        positivity
      have h3 : 0 ≤ ((x + y) * (1 - (x + y)) - x * y) * (2 * A * B) := by
        have hxy_bound : x * y ≤ (x + y) ^ 2 / 4 := by nlinarith [sq_nonneg (x - y)]
        have hcoeff : 0 ≤ (x + y) * (1 - (x + y)) - x * y := by nlinarith
        have hAB2 : 0 ≤ 2 * A * B := by positivity
        exact mul_nonneg hcoeff hAB2
      have hdiff :
          e * (1 - e) * (A + B) ^ 2 - (y * B ^ 2 + x * A ^ 2 - (y * B - x * A) ^ 2) =
          y * (1 - 2 * x - y) * A ^ 2 +
          x * (1 - x - 2 * y) * B ^ 2 +
          ((x + y) * (1 - (x + y)) - x * y) * (2 * A * B) := by
        rw [← hxy]
        ring
      linarith
    have hAB_sq : (A + B) ^ 2 ≤ R ^ 2 :=
      pow_le_pow_left₀ (by linarith) hAB_le_R 2
    have hfinal : e * (1 - e) * (A + B) ^ 2 ≤ e * (1 - e) * R ^ 2 :=
      mul_le_mul_of_nonneg_left hAB_sq (by nlinarith)
    rw [hvar_eq, hmean_eq]
    linarith

/-- `FT68`: Direct bridge from `Chord.V70.klSoftmax` on binary logits to `tailKL` (`FT27`–`FT28`),
paired with explicit teacher-argmax and student-flip characterizations:
1. For any `Δ, x : ℝ`, `klSoftmax ![Δ, 0] ![-x, 0] = tailKL (softmaxVec ![Δ, 0] 0) x`, where
   `softmaxVec ![Δ, 0] 0` is the teacher probability on distinguished class `0` and `-x` is the
   student class-`0` minus class-`1` logit margin;
2. Whenever `0 ≤ Δ`, class `0` is the teacher's weak argmax
   (`softmaxVec ![Δ, 0] 1 ≤ softmaxVec ![Δ, 0] 0`);
3. Whenever `0 < x`, the student flips class `0` strictly below `1 / 2`
   (`softmaxVec ![-x, 0] 0 < 1 / 2 ∧ 1 / 2 < softmaxVec ![-x, 0] 1`). -/
theorem FT68 (Δ x : ℝ) :
    klSoftmax ![Δ, 0] ![-x, 0] = tailKL (softmaxVec ![Δ, 0] 0) x ∧
    (0 ≤ Δ → softmaxVec ![Δ, 0] 1 ≤ softmaxVec ![Δ, 0] 0) ∧
    (0 < x → softmaxVec ![-x, 0] 0 < 1 / 2 ∧ 1 / 2 < softmaxVec ![-x, 0] 1) := by
  let z : RVec 2 := ![Δ, 0]
  let s : RVec 2 := ![-x, 0]
  have hp0 : 0 < softmaxVec z 0 := softmaxVec_pos (by decide) z 0
  have hp1_pos : 0 < softmaxVec z 1 := softmaxVec_pos (by decide) z 1
  have hsum : softmaxVec z 0 + softmaxVec z 1 = 1 := by
    simpa [Fin.sum_univ_two] using sum_softmaxVec_eq_one (by decide) z
  have hp1 : softmaxVec z 1 = 1 - softmaxVec z 0 := by linarith
  have hp_lt : softmaxVec z 0 < 1 := by linarith
  have hs0 : softmaxVec s 0 = 1 / (1 + exp x) := by
    unfold softmaxVec
    simp only [s, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, exp_zero]
    rw [exp_neg]
    have hne : exp x ≠ 0 := (exp_pos x).ne'
    have hden1 : (exp x)⁻¹ + 1 ≠ 0 := by positivity
    have hden2 : 1 + exp x ≠ 0 := by positivity
    field_simp [hne, hden1, hden2]
  have hs1 : softmaxVec s 1 = 1 / (1 + exp (-x)) := by
    unfold softmaxVec
    simp only [s, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, exp_zero]
    ring_nf
  have hkl :
      klSoftmax z s =
        softmaxVec z 0 * log (softmaxVec z 0 / softmaxVec s 0) +
        softmaxVec z 1 * log (softmaxVec z 1 / softmaxVec s 1) := by
    unfold klSoftmax
    simp [Fin.sum_univ_two]
  refine ⟨?_, ?_, ?_⟩
  · rw [hkl, hp1, hs0, hs1]
    exact FT28 (softmaxVec z 0) x hp0 hp_lt
  · intro hΔ
    unfold softmaxVec
    have hden : 0 < ∑ j : Fin 2, exp ((![Δ, 0] : RVec 2) j) := sum_exp_pos (by decide) _
    apply div_le_div_of_nonneg_right _ hden.le
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
    exact exp_le_exp.mpr hΔ
  · intro hx
    have hsum_s : softmaxVec s 0 + softmaxVec s 1 = 1 := by
      simpa [Fin.sum_univ_two] using sum_softmaxVec_eq_one (by decide) s
    have hexp : 1 < exp x := one_lt_exp_iff.mpr hx
    have hlt : softmaxVec s 0 < 1 / 2 := by
      rw [hs0]
      exact (div_lt_div_iff₀ (by positivity) (by norm_num)).2 (by linarith)
    exact ⟨hlt, by linarith⟩

/-! ## §7. Unified Hub-Space Theorems & Transitive Architecture Inheritance (`FT69`–`FT78`) -/

/-- Structural dimension positivity extracted from Module #38's `ParetoHub.ready H = true`:
every ready `HubSpec` has positive `rails`, hidden width `d`, vocabulary size `vocab`, and valid
streamed vocabulary tile `0 < chunk < vocab`. -/
theorem readyDims {H : Chord.V80.ParetoHub.HubSpec}
    (hready : Chord.V80.ParetoHub.ready H = true) :
    0 < H.rails ∧ 0 < H.d ∧ 0 < H.vocab ∧ 0 < H.chunk ∧ H.chunk < H.vocab := by
  have hch := Chord.V80.ParetoHub.readyChunkBounds hready
  unfold Chord.V80.ParetoHub.ready at hready
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hready
  exact ⟨hready.1.1.1.1, hready.1.1.1.2.1, hch.1.trans hch.2, hch.1, hch.2⟩

/-- Right-shift invariance of `Chord.V70.klSoftmax`: adding any constant `c` to every coordinate of
the student logits `s` leaves `klSoftmax z s` identically unchanged. -/
private theorem klSoftmax_add_const {n : ℕ} (z s : RVec n) (c : ℝ) :
    klSoftmax z (fun i => s i + c) = klSoftmax z s := by
  have hsm : softmaxVec (fun i => s i + c) = softmaxVec s := by
    funext j
    unfold softmaxVec
    have hnum : exp (s j + c) = exp (s j) * exp c := exp_add _ _
    have hden : (∑ i, exp (s i + c)) = (∑ i, exp (s i)) * exp c := by
      rw [sum_mul]
      refine sum_congr rfl fun i _ => exp_add _ _
    rw [hnum, hden]
    exact mul_div_mul_right _ _ (exp_pos c).ne'
  unfold klSoftmax
  rw [hsm]

/-- Concrete 2-token, 1D affine-coupled tied hidden state `h(E) = ![1 + 4 * E 0 0]` driven by the
input lookup row `E 0` of a shared tied embedding matrix `E : Rect 2 1`. -/
def tiedHidden (E : Rect 2 1) : RVec 1 :=
  ![1 + 4 * E 0 0]

/-- Concrete 2-token shared-matrix tied logits `E.mulVec (tiedHidden E)` using the same matrix `E`
for both input lookup and output unembedding. -/
def tiedLogits (E : Rect 2 1) : RVec 2 :=
  E.mulVec (tiedHidden E)

/-- Output-only logits `E.mulVec ![1]` holding the hidden state fixed at teacher baseline `![1]`. -/
def outOnlyLogits (E : Rect 2 1) : RVec 2 :=
  E.mulVec ![1]

/-- `FT69`: Genuine shared-parameter tied-embedding reversal + Unified Hub-space lexical/hidden
factorization and Schur penalty:
1. Over a concrete `Rect 2 1` shared tied embedding matrix entering BOTH input lookup
   `tiedHidden E = ![1 + 4 * E 0 0]` and output projection `E.mulVec`, candidate `E_B = ![![1], ![0]]`
   strictly beats `E_A = ![![0], ![-2]]` in output-only forward KL (`K (1 / 2) < K 1`), yet
   `E_A` strictly beats `E_B` in actual tied forward KL (`K 1 < K (5 / 2)`), proving exact reversal
   from a single shared matrix;
2. Parametrically over any `H : ParetoHub.HubSpec`, instantiates Module #37's `tiedIncrement`
   (`UR13`) on `Rect H.vocab H.d` and Module #38's `vocabGap` (`PH31`) on `Rect H.d H.d`. -/
theorem FT69 (H : Chord.V80.ParetoHub.HubSpec)
    (E F : Rect H.vocab H.d) (h k : RVec H.d) (z : RVec H.vocab)
    (P Q : Rect H.d H.d) (a b d : RVec H.d)
    (hp : PSD P) (hq : PSD Q) (hd : (P + Q).mulVec d = P.mulVec (a - b)) :
    let E_A : Rect 2 1 := ![![0], ![-2]]
    let E_B : Rect 2 1 := ![![1], ![0]]
    klSoftmax (0 : RVec 2) (outOnlyLogits E_B) < klSoftmax (0 : RVec 2) (outOnlyLogits E_A) ∧
    klSoftmax (0 : RVec 2) (tiedLogits E_A) < klSoftmax (0 : RVec 2) (tiedLogits E_B) ∧
    (F.mulVec k - E.mulVec h = (F - E).mulVec h + F.mulVec (k - h) ∧
      softmaxVar z (F.mulVec k - E.mulVec h) =
        softmaxVar z ((F - E).mulVec h) + softmaxVar z (F.mulVec (k - h)) +
        2 * covar z ((F - E).mulVec h) (F.mulVec (k - h))) ∧
    (let L := fun x y => quad P (x - a) + quad Q (y - b)
     let g := quad P (a - b) - dotProduct d (P.mulVec (a - b))
     IsLeast {r : ℝ | ∃ c, r = L c c} g ∧ (0 < g → ∀ c, L a b < L c c)) := by
  intro E_A E_B
  have houtA : outOnlyLogits E_A = fun i => (![1, -1] : RVec 2) i + (-1) := by
    funext i; fin_cases i <;> norm_num [outOnlyLogits, E_A, Matrix.mulVec, dotProduct]
  have houtB : outOnlyLogits E_B = fun i => (![(1 : ℝ) / 2, -(1 / 2)] : RVec 2) i + (1 / 2) := by
    funext i; fin_cases i <;> norm_num [outOnlyLogits, E_B, Matrix.mulVec, dotProduct]
  have htiedA : tiedLogits E_A = fun i => (![1, -1] : RVec 2) i + (-1) := by
    funext i
    fin_cases i <;> norm_num [tiedLogits, tiedHidden, E_A, Matrix.mulVec, dotProduct]
  have htiedB : tiedLogits E_B = fun i => (![(5 : ℝ) / 2, -(5 / 2)] : RVec 2) i + (5 / 2) := by
    funext i
    fin_cases i <;> norm_num [tiedLogits, tiedHidden, E_B, Matrix.mulVec, dotProduct]
  have h1 : klSoftmax (0 : RVec 2) (outOnlyLogits E_A) = K 1 := by
    rw [houtA, klSoftmax_add_const, FT01]
  have h2 : klSoftmax (0 : RVec 2) (outOnlyLogits E_B) = K (1 / 2) := by
    rw [houtB, klSoftmax_add_const, FT01]
  have h3 : klSoftmax (0 : RVec 2) (tiedLogits E_A) = K 1 := by
    rw [htiedA, klSoftmax_add_const, FT01]
  have h4 : klSoftmax (0 : RVec 2) (tiedLogits E_B) = K (5 / 2) := by
    rw [htiedB, klSoftmax_add_const, FT01]
  exact ⟨by rw [h1, h2]; exact FT02 (by norm_num) (by norm_num),
    by rw [h3, h4]; exact FT02 (by norm_num) (by norm_num),
    tiedIncrement E F h k z,
    Chord.V80.ParetoHub.vocabGap P Q a b d hp hq hd⟩

/-- Formal two-component prefix state `(gdn, kv)` capturing recurrent (`GDN`/DeltaProduct) and
key-value (`KV`) cache states at a reasoning boundary such as `</think>`. -/
structure PrefixState (G K : Type) where
  /-- Recurrent (`GDN` / DeltaProduct) prefix state component. -/
  gdn : G
  /-- Key-value (`KV` / attention) prefix state component. -/
  kv : K

/-- Forward KL evaluated over `H.vocab` when continuing from prefix state `(g, k)` through a
formal student continuation logit readout `eval : G → K → RVec H.vocab`. -/
def armKL {G K : Type} (H : Chord.V80.ParetoHub.HubSpec)
    (z : RVec H.vocab) (eval : G → K → RVec H.vocab) (s : PrefixState G K) : ℝ :=
  klSoftmax z (eval s.gdn s.kv)

/-- `FT70`: Formal Hub-space prefix-state reset and 4-arm `GDN`/`KV` factorial Shapley theorem
proved once for any `H : ParetoHub.HubSpec`:
given teacher state `⟨gT, kT⟩`, student state `⟨gS, kS⟩`, teacher logits `z : RVec H.vocab`, and
continuation logit readout `eval : G → K → RVec H.vocab`, defines the four intervention arms
`L00 = armKL H z eval ⟨gT, kT⟩`, `L10 = armKL H z eval ⟨gS, kT⟩`,
`L01 = armKL H z eval ⟨gT, kS⟩`, `L11 = armKL H z eval ⟨gS, kS⟩`, and proves:
1. Exact factorial reconstruction `L11 = L00 + ΔG + ΔK + IGK` and exact Shapley sum
   `L11 - L00 = ΦG + ΦK`;
2. Exact zero reset/main/interaction effects when `gS = gT ∧ kS = kT`;
3. Exact pure-`GDN` attribution when `kS = kT` (`ΔK = 0, IGK = 0, ΦG = L11 - L00, ΦK = 0`);
4. Exact pure-`KV` attribution when `gS = gT` (`ΔG = 0, IGK = 0, ΦK = L11 - L00, ΦG = 0`);
5. Existential binary negative reset-effect witness over `RVec 2` demonstrating that opposing
   prefix and instantaneous errors can cancel (`L11 - L00 < 0` is achievable for a binary readout,
   without asserting negativity for arbitrary continuations). -/
theorem FT70 {G K : Type} (H : Chord.V80.ParetoHub.HubSpec)
    (z : RVec H.vocab) (eval : G → K → RVec H.vocab)
    (gT gS : G) (kT kS : K) :
    let L00 := armKL H z eval ⟨gT, kT⟩
    let L10 := armKL H z eval ⟨gS, kT⟩
    let L01 := armKL H z eval ⟨gT, kS⟩
    let L11 := armKL H z eval ⟨gS, kS⟩
    let ΔG := L10 - L00
    let ΔK := L01 - L00
    let IGK := L11 - L10 - L01 + L00
    let ΦG := ΔG + IGK / 2
    let ΦK := ΔK + IGK / 2
    L11 = L00 + ΔG + ΔK + IGK ∧
    L11 - L00 = ΦG + ΦK ∧
    (gS = gT ∧ kS = kT → L11 = L00 ∧ ΔG = 0 ∧ ΔK = 0 ∧ IGK = 0) ∧
    (kS = kT → ΔK = 0 ∧ IGK = 0 ∧ ΦG = L11 - L00 ∧ ΦK = 0) ∧
    (gS = gT → ΔG = 0 ∧ IGK = 0 ∧ ΦK = L11 - L00 ∧ ΦG = 0) ∧
    (∃ (eval2 : ℝ → ℝ → RVec 2),
      klSoftmax (0 : RVec 2) (eval2 (-1) 0) - klSoftmax (0 : RVec 2) (eval2 0 0) < 0) := by
  intro L00 L10 L01 L11 ΔG ΔK IGK ΦG ΦK
  refine ⟨by ring, by ring, ?_, ?_, ?_, ?_⟩
  · rintro ⟨rfl, rfl⟩
    refine ⟨rfl, ?_, ?_, ?_⟩ <;> (dsimp [ΔG, ΔK, IGK, L00, L10, L01, L11]; ring)
  · rintro rfl
    refine ⟨?_, ?_, ?_, ?_⟩ <;> (dsimp [ΔG, ΔK, IGK, ΦG, ΦK, L00, L10, L01, L11]; ring)
  · rintro rfl
    refine ⟨?_, ?_, ?_, ?_⟩ <;> (dsimp [ΔG, ΔK, IGK, ΦG, ΦK, L00, L10, L01, L11]; ring)
  · refine ⟨fun g _ => ![1 + g, -(1 + g)], ?_⟩
    rw [FT01, FT01]
    have h : (1 : ℝ) + -1 = 0 := by ring
    have h0 : (1 : ℝ) + 0 = 1 := by ring
    rw [h, h0]
    have hlt := FT02 (x := 0) (y := 1) le_rfl (by norm_num)
    linarith

/-- `FT71`: Rectangular-matrix (`Rect m n`) Frobenius-normalization positive-scale erasure via
`Chord.V67.frobSqRect`: for any positive scalar `c > 0` and any matrix `G : Rect m n` with
`0 < frobSqRect G`, normalizing `c • G` by `√(frobSqRect (c • G))` produces the exact same matrix
as normalizing `G` by `√(frobSqRect G)`, erasing isotropic inter-layer scalar amplification `c` in
the ideal exact-real Frobenius-normalization branch. -/
theorem FT71 {m n : ℕ} (G : Rect m n) (c : ℝ) (hc : 0 < c)
    (hG : 0 < frobSqRect G) :
    (fun i j => (c • G) i j / √(frobSqRect (c • G))) =
    (fun i j => G i j / √(frobSqRect G)) := by
  funext i j
  have hsum : frobSqRect (c • G) = c ^ 2 * frobSqRect G := by
    unfold frobSqRect frobInner
    rw [mul_sum]
    refine sum_congr rfl fun r _ => ?_
    rw [mul_sum]
    refine sum_congr rfl fun k _ => ?_
    simp only [Matrix.smul_apply, smul_eq_mul]
    ring
  rw [hsum, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le]
  simp only [Matrix.smul_apply, smul_eq_mul]
  have hsqrt : √(frobSqRect G) ≠ 0 := (Real.sqrt_pos.mpr hG).ne'
  field_simp [hc.ne', hsqrt]

/-- `FT72`: Unified Hub `H.ops.length`-stage suffix-transport two-sided signed Fisher terminal-KL
and peaked-teacher `softmaxVar` certificate, proved **once** for any structurally ready
`H : ParetoHub.HubSpec` (`ready H = true`):
over externally supplied execution-linearization witnesses `(J, P, e, d, r, W, Z)` matching
`H.ops.length` and `H.vocab`, simultaneously establishes for every observation `i`:
1. Both the lower and upper signed Fisher covariance Gram terminal-KL enclosures (`FT51`) over
   `ParetoHub.sources H.ops.length`;
2. The general peaked-teacher `softmaxVar` cap `softmaxVar (Z i) u ≤ ep i * (1 - ep i) * (R i)^2`
   at peak token `i0 i : Fin H.vocab` (`FT67`). -/
theorem FT72 {E : Type} [AddCommGroup E] {m : ℕ}
    (H : Chord.V80.ParetoHub.HubSpec) (hready : Chord.V80.ParetoHub.ready H = true)
    (J P : Fin (m + 1) → ℕ → E →+ E) (e d r : Fin (m + 1) → ℕ → E)
    (W : E →+ RVec H.vocab) (Z : Rect (m + 1) H.vocab)
    (t : Fin (m + 1) → RVec H.vocab) (R ρ ep : RVec (m + 1))
    (i0 : Fin (m + 1) → Fin H.vocab)
    (he : ∀ i j, j < H.ops.length → e i (j + 1) = J i j (e i j) + d i j + r i j)
    (hp : ∀ i j, j < H.ops.length → ∀ x, P i j x = P i (j + 1) (J i j x))
    (hi : ∀ i x, P i H.ops.length x = x)
    (hd : ∀ i, diamLe (W (e i H.ops.length) + t i) (R i))
    (ht : ∀ i, sd (Z i) (t i) ≤ ρ i)
    (hep : ∀ i, ep i ≤ 1 / 2)
    (htop : ∀ i, softmaxVec (Z i) (i0 i) = 1 - ep i) :
    let a := fun i => Chord.V80.ParetoHub.sources H.ops.length (P i) (e i) (d i) (r i) W
    let u := fun i => W (e i H.ops.length) + t i
    ∀ i,
      let g := √(∑ j, ∑ k, covar (Z i) (a i j) (a i k))
      let k := klSoftmax (Z i) (Z i + u i)
      phi (-R i) * (max 0 (g - ρ i)) ^ 2 ≤ k ∧
      k ≤ phi (R i) * (g + ρ i) ^ 2 ∧
      softmaxVar (Z i) (u i) ≤ ep i * (1 - ep i) * R i ^ 2 := by
  have hn : 0 < H.vocab := (readyDims hready).2.2.1
  intro a u i g k
  have hs : W (e i H.ops.length) = ∑ j, a i j := by
    rw [terminalUnroll H.ops.length (J i) (P i) (e i) (d i) (r i) (he i) (hp i) (hi i),
      map_add, map_sum, Fin.sum_univ_succ]
    simp only [a, Chord.V80.ParetoHub.sources, Fin.cases_zero, Fin.cases_succ]
    congr 1
    exact (Fin.sum_univ_eq_sum_range
      (fun j => W (P i (j + 1) (d i j + r i j))) H.ops.length).symm
  have hd' : diamLe ((∑ j, a i j) + t i) (R i) := by
    rw [← hs]; exact hd i
  have h51 := FT51 hn (Z i) (t i) (a i) (R i) (ρ i) hd' (ht i)
  have hu_eq : u i = (∑ j, a i j) + t i := by dsimp [u]; rw [hs]
  have h67 := FT67 (Z i) (u i) (i0 i) (ep i) (R i) (hep i) (htop i) (hd i)
  exact ⟨by simpa only [k, g, hu_eq] using h51.1,
    by simpa only [k, g, hu_eq] using h51.2,
    h67⟩

/-- `FT73`: Unified Hub answer-protected skill, minimax worst-domain KL obstruction, and
span-protected rollback remediation certificate, proved **once** for any structurally ready
`H : ParetoHub.HubSpec` (`ready H = true`):
bundles three separate conjuncts over externally supplied carrier/domain/scalar inputs—Module #38's
`protectedPort` (`PH23`, `IsLeast` protected skill minimum + exact zero weighted base KL + exact
lossless affine portability equivalence on `RVec H.vocab`), Module #40's `MV04` worst-domain
positive KL lower bound on `RVec H.vocab`, and unconditional span-protected rollback monotonicity
(`FT36`). -/
theorem FT73 {s b m k p D : ℕ}
    (H : Chord.V80.ParetoHub.HubSpec) (hready : Chord.V80.ParetoHub.ready H = true)
    (A : Rect m p) (B : Rect k p) (P : Rect p p) (y : RVec m)
    (ws : RVec s) (wb : RVec b) (Z : Rect s H.vocab) (X : Rect b H.vocab)
    (u : RVec p → Rect s H.vocab) (v : RVec p → Rect b H.vocab)
    (hs : ∀ i, 0 < ws i) (hb : ∀ i, 0 < wb i)
    (h0 : B * P = 0) (hf : ∀ x, B.mulVec x = 0 → P.mulVec x = x)
    (ha : ∀ x, skillCost A y x = ∑ i, ws i * softmaxVar (Z i) (u x i))
    (hc : ∀ x, baseCost B x = ∑ i, wb i * softmaxVar (X i) (v x i))
    (d : RVec p) (hd : (A * P).transpose.mulVec (y - (A * P).mulVec d) = 0)
    (L : RVec (D + 1)) (i₀ : Fin (D + 1)) (z0 u0 : RVec H.vocab) (R0 : ℝ)
    (hL : L i₀ = klSoftmax z0 (z0 + u0)) (hD0 : diamLe u0 R0) (hV0 : 0 < softmaxVar z0 u0)
    (ox oy oa ob : ℝ) :
    IsLeast {r : ℝ | ∃ x, B.mulVec x = 0 ∧ r = skillCost A y x}
      (skillCost A y (P.mulVec d)) ∧
    weightedKL wb X (X + v (P.mulVec d)) = 0 ∧
    ((∃ x, weightedKL ws Z (Z + u x) = 0 ∧ weightedKL wb X (X + v x) = 0) ↔
      ∃ t, (A * P).mulVec t = y) ∧
    (0 < phi (-R0) * softmaxVar z0 u0 ∧ phi (-R0) * softmaxVar z0 u0 ≤ worst L) ∧
    (let r := if oy < ox ∧ ob ≤ oa then (oy, ob) else (ox, oa)
     r.1 ≤ ox ∧ r.2 ≤ oa) := by
  have hn : 0 < H.vocab := (readyDims hready).2.2.1
  obtain ⟨h1, h2, h3⟩ :=
    Chord.V80.ParetoHub.protectedPort hn A B P y ws wb Z X u v hs hb h0 hf ha hc d hd
  have h4 := MV04 hn z0 u0 R0 hD0 hV0 L i₀ hL
  exact ⟨h1, h2, h3, h4, FT36 ox oy oa ob⟩

/-- `FT74`: Unified Hub five-module cross-certification bundle (`#38` + `#39` + `#40` + `#41` +
`#42`), proved **once** for any structurally ready `H : ParetoHub.HubSpec` (`ready H = true`):
simultaneously certifies on `H`'s exact dimensions (`H.d`, `H.vocab`, `H.chunk`, `H.draft`):
1. (`#38`) Two-sided static-dyadic `ResourceBounds H q t₀ M p b`;
2. (`#39`) Exact-real vocabulary-tiled shifted exponential partition-sum equality (`OOC26`, from
   which log-sum-exp equality follows) and row-tiled `klSoftmax` reindexing (`OOC28`) across
   arbitrary tile map `tile : Fin H.vocab → Fin B`;
3. (`#40`) Exact `< 5%` worst-domain perplexity equivalence (`MV07`, when `domLoss` represents
   log-perplexity ratios);
4. (`#41`) Exact `Δ / u.card` mean-pooling dilution shift (`AdaptiveRetrieval.dilution_mean_shift`);
5. (`#42`) Matrix Frobenius-normalization positive-scale erasure on `Rect H.d H.d` (`FT71`) and
   general finite-vocabulary peaked-teacher `softmaxVar` cap on `RVec H.vocab` (`FT67`). -/
theorem FT74 {B D : ℕ}
    (H : Chord.V80.ParetoHub.HubSpec) (hready : Chord.V80.ParetoHub.ready H = true)
    (q : Chord.V80.ParetoHub.Meter) (t₀ M : ℕ) (p b : ℕ → ℝ)
    (hm : 0 < M)
    (hb : ∀ i < H.draft, 0 ≤ b i) (hl : ∀ i < H.draft, b i ≤ p i)
    (hu : ∀ i < H.draft, p i ≤ 1)
    (tile : Fin H.vocab → Fin B) (z s uV : RVec H.vocab)
    (mT : Fin B → ℝ) (rShift : ℝ)
    (domLoss : RVec (D + 1))
    (scores : ℕ → ℝ) (cell : Chord.V80.AdaptiveRetrieval.Cell)
    {j₀ : ℕ} (hj₀ : j₀ ∈ cell) (Δ : ℝ)
    (G : Rect H.d H.d) (c : ℝ) (hc : 0 < c) (hG : 0 < frobSqRect G)
    (i0 : Fin H.vocab) (ep R0 : ℝ) (hep : ep ≤ 1 / 2)
    (htop : softmaxVec z i0 = 1 - ep) (hdiam : diamLe uV R0) :
    Chord.V80.ParetoHub.ResourceBounds H q t₀ M p b ∧
    (∑ blk, exp (mT blk - rShift) *
      (∑ i ∈ univ with tile i = blk, exp (z i - mT blk)) =
      ∑ i, exp (z i - rShift)) ∧
    (∑ blk, ∑ i ∈ univ with tile i = blk,
      softmaxVec z i * log (softmaxVec z i / softmaxVec s i) = klSoftmax z s) ∧
    ((∀ i, exp (domLoss i) < 21 / 20) ↔ worst domLoss < log (21 / 20)) ∧
    (Chord.V80.AdaptiveRetrieval.meanLogit (Function.update scores j₀ (scores j₀ + Δ)) cell =
      Chord.V80.AdaptiveRetrieval.meanLogit scores cell + Δ / cell.card) ∧
    ((fun i j => (c • G) i j / √(frobSqRect (c • G))) =
      (fun i j => G i j / √(frobSqRect G))) ∧
    softmaxVar z uV ≤ ep * (1 - ep) * R0 ^ 2 :=
  ⟨Chord.V80.ParetoHub.resourceEnvelope H q t₀ M p b hready hm hb hl hu,
    Chord.V80.OutOfCoreStreaming.OOC26 tile z mT rShift,
    Chord.V80.OutOfCoreStreaming.OOC28 tile z s,
    MV07 domLoss,
    Chord.V80.AdaptiveRetrieval.dilution_mean_shift scores cell hj₀ Δ,
    FT71 G c hc hG,
    FT67 z uV i0 ep R0 hep htop hdiam⟩

/-- `FT75`: Strict closed-loop contraction and exact limit convergence theorem: when `0 ≤ q < 1`,
every iterate stays above lower floor `c` (`∀ i, c ≤ k i`), and each round contracts excess loss
(`∀ i, k (i + 1) - c ≤ q * (k i - c)`), then:
1. Every iterate lies in `[c, c + q ^ n * (k 0 - c)]`;
2. Every round strictly above floor `c` strictly decreases (`c < k i → k (i + 1) < k i`);
3. The sequence converges asymptotically to `c` (`Filter.Tendsto k Filter.atTop (nhds c)`). -/
theorem FT75 (k : ℕ → ℝ) (c q : ℝ) (hq0 : 0 ≤ q) (hq1 : q < 1)
    (hfloor : ∀ i, c ≤ k i)
    (hstep : ∀ i, k (i + 1) - c ≤ q * (k i - c)) :
    (∀ n, c ≤ k n ∧ k n ≤ c + q ^ n * (k 0 - c)) ∧
    (∀ i, c < k i → k (i + 1) < k i) ∧
    Filter.Tendsto k Filter.atTop (nhds c) := by
  have hbound : ∀ n, c ≤ k n ∧ k n ≤ c + q ^ n * (k 0 - c) := fun n =>
    ⟨hfloor n, by linarith [FT57 k c q hq0 hstep n]⟩
  have hstrict : ∀ i, c < k i → k (i + 1) < k i := fun i hi =>
    FT46 (k i) (k (i + 1)) c q (hstep i) hi hq1
  have htend : Filter.Tendsto k Filter.atTop (nhds c) := by
    have hqpow : Filter.Tendsto (fun n : ℕ => q ^ n) Filter.atTop (nhds 0) :=
      tendsto_pow_atTop_nhds_zero_of_lt_one hq0 hq1
    have hupper : Filter.Tendsto (fun n : ℕ => c + q ^ n * (k 0 - c)) Filter.atTop (nhds c) := by
      have h1 := (hqpow.mul_const (k 0 - c)).const_add c
      simpa using h1
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hupper
      (fun n => (hbound n).1) (fun n => (hbound n).2)
  exact ⟨hbound, hstrict, htend⟩

/-- Unified Hub-space failure-taxonomy inheritance bundle for a single architecture specification
`H : ParetoHub.HubSpec`, packaging:
1. Structural readiness (`ParetoHub.ready H = true`) and dimension positivity (`readyDims`);
2. Exact zero-KL shift invariance on `RVec H.vocab` (`FT04`);
3. Exact-real vocabulary-tiled KL reindexing on `RVec H.vocab` (`#39 OOC28`);
4. Exact tied lexical/hidden Fisher variance decomposition on `(H.vocab, H.d)` (`#37 UR13`);
5. Matrix Frobenius-normalization positive-scale erasure on `Rect H.d H.d` (`FT71`);
6. General finite-vocabulary peaked-teacher `softmaxVar` cap on `RVec H.vocab` (`FT67`);
7. Two-sided signed Fisher terminal-KL certificate on `RVec H.vocab` (`FT51`);
8. Formal 4-arm GDN/KV prefix-state reset & Shapley decomposition on `RVec H.vocab` (`FT70`);
9. Full `H.ops.length`-stage suffix-transport two-sided signed Fisher terminal-KL and
   peaked-teacher `softmaxVar` certificate on `RVec H.vocab` (`FT72`);
10. Protected-subspace skill optimality (`#38 PH23`), worst-domain KL obstruction (`#40 MV04`),
    and unconditional span-protected rollback (`FT36`) on `RVec H.vocab` (`FT73`);
11. Five-module cross-certification (`#38` `ResourceBounds H` + `#39` `OOC26`/`OOC28` + `#40`
    `MV07` + `#41` `dilution_mean_shift` + `#42` `FT71`/`FT67`, `FT74`). -/
def HubFailureBundle (H : Chord.V80.ParetoHub.HubSpec) : Prop :=
  Chord.V80.ParetoHub.ready H = true ∧
  (0 < H.rails ∧ 0 < H.d ∧ 0 < H.vocab ∧ 0 < H.chunk ∧ H.chunk < H.vocab) ∧
  (∀ z s : RVec H.vocab, ShiftEquivalent z s → klSoftmax z s = 0) ∧
  (∀ (B : ℕ) (tile : Fin H.vocab → Fin B) (z s : RVec H.vocab),
    ∑ blk, ∑ i ∈ univ with tile i = blk,
      softmaxVec z i * log (softmaxVec z i / softmaxVec s i) = klSoftmax z s) ∧
  (∀ (E F : Rect H.vocab H.d) (h k : RVec H.d) (z : RVec H.vocab),
    F.mulVec k - E.mulVec h = (F - E).mulVec h + F.mulVec (k - h) ∧
    softmaxVar z (F.mulVec k - E.mulVec h) =
      softmaxVar z ((F - E).mulVec h) + softmaxVar z (F.mulVec (k - h)) +
      2 * covar z ((F - E).mulVec h) (F.mulVec (k - h))) ∧
  (∀ (G : Rect H.d H.d) (c : ℝ), 0 < c → 0 < frobSqRect G →
    (fun i j => (c • G) i j / √(frobSqRect (c • G))) =
    (fun i j => G i j / √(frobSqRect G))) ∧
  (∀ (z u : RVec H.vocab) (i0 : Fin H.vocab) (e R : ℝ),
    e ≤ 1 / 2 → softmaxVec z i0 = 1 - e → diamLe u R →
    softmaxVar z u ≤ e * (1 - e) * R ^ 2) ∧
  (∀ (m : ℕ) (z r : RVec H.vocab) (a : Fin m → RVec H.vocab) (D ε : ℝ),
    diamLe ((∑ i, a i) + r) D → sd z r ≤ ε →
    phi (-D) * (max 0 (√(∑ i, ∑ j, covar z (a i) (a j)) - ε)) ^ 2 ≤
      klSoftmax z (z + ((∑ i, a i) + r)) ∧
    klSoftmax z (z + ((∑ i, a i) + r)) ≤
      phi D * (√(∑ i, ∑ j, covar z (a i) (a j)) + ε) ^ 2) ∧
  (∀ (G K : Type) (z : RVec H.vocab) (eval : G → K → RVec H.vocab) (gT gS : G) (kT kS : K),
    let L00 := armKL H z eval ⟨gT, kT⟩
    let L10 := armKL H z eval ⟨gS, kT⟩
    let L01 := armKL H z eval ⟨gT, kS⟩
    let L11 := armKL H z eval ⟨gS, kS⟩
    let ΔG := L10 - L00
    let ΔK := L01 - L00
    let IGK := L11 - L10 - L01 + L00
    L11 = L00 + ΔG + ΔK + IGK ∧
    L11 - L00 = (ΔG + IGK / 2) + (ΔK + IGK / 2)) ∧
  (∀ (E : Type) [AddCommGroup E] (m : ℕ)
    (J P : Fin (m + 1) → ℕ → E →+ E) (e d r : Fin (m + 1) → ℕ → E)
    (W : E →+ RVec H.vocab) (Z : Rect (m + 1) H.vocab)
    (t : Fin (m + 1) → RVec H.vocab) (R ρ ep : RVec (m + 1))
    (i0 : Fin (m + 1) → Fin H.vocab),
    (∀ i j, j < H.ops.length → e i (j + 1) = J i j (e i j) + d i j + r i j) →
    (∀ i j, j < H.ops.length → ∀ x, P i j x = P i (j + 1) (J i j x)) →
    (∀ i x, P i H.ops.length x = x) →
    (∀ i, diamLe (W (e i H.ops.length) + t i) (R i)) →
    (∀ i, sd (Z i) (t i) ≤ ρ i) →
    (∀ i, ep i ≤ 1 / 2) →
    (∀ i, softmaxVec (Z i) (i0 i) = 1 - ep i) →
    let a := fun i => Chord.V80.ParetoHub.sources H.ops.length (P i) (e i) (d i) (r i) W
    let u := fun i => W (e i H.ops.length) + t i
    ∀ i,
      let g := √(∑ j, ∑ k, covar (Z i) (a i j) (a i k))
      let k := klSoftmax (Z i) (Z i + u i)
      phi (-R i) * (max 0 (g - ρ i)) ^ 2 ≤ k ∧
      k ≤ phi (R i) * (g + ρ i) ^ 2 ∧
      softmaxVar (Z i) (u i) ≤ ep i * (1 - ep i) * R i ^ 2) ∧
  (∀ (s b m k p D : ℕ)
    (A : Rect m p) (B : Rect k p) (P : Rect p p) (y : RVec m)
    (ws : RVec s) (wb : RVec b) (Z : Rect s H.vocab) (X : Rect b H.vocab)
    (u : RVec p → Rect s H.vocab) (v : RVec p → Rect b H.vocab),
    (∀ i, 0 < ws i) → (∀ i, 0 < wb i) →
    B * P = 0 → (∀ x, B.mulVec x = 0 → P.mulVec x = x) →
    (∀ x, skillCost A y x = ∑ i, ws i * softmaxVar (Z i) (u x i)) →
    (∀ x, baseCost B x = ∑ i, wb i * softmaxVar (X i) (v x i)) →
    ∀ (d : RVec p), (A * P).transpose.mulVec (y - (A * P).mulVec d) = 0 →
    ∀ (L : RVec (D + 1)) (i₀ : Fin (D + 1)) (z0 u0 : RVec H.vocab) (R0 : ℝ),
    L i₀ = klSoftmax z0 (z0 + u0) → diamLe u0 R0 → 0 < softmaxVar z0 u0 →
    ∀ (ox oy oa ob : ℝ),
    IsLeast {r : ℝ | ∃ x, B.mulVec x = 0 ∧ r = skillCost A y x}
      (skillCost A y (P.mulVec d)) ∧
    weightedKL wb X (X + v (P.mulVec d)) = 0 ∧
    ((∃ x, weightedKL ws Z (Z + u x) = 0 ∧ weightedKL wb X (X + v x) = 0) ↔
      ∃ t, (A * P).mulVec t = y) ∧
    (0 < phi (-R0) * softmaxVar z0 u0 ∧ phi (-R0) * softmaxVar z0 u0 ≤ worst L) ∧
    (let r := if oy < ox ∧ ob ≤ oa then (oy, ob) else (ox, oa)
     r.1 ≤ ox ∧ r.2 ≤ oa)) ∧
  (∀ (B D : ℕ) (q : Chord.V80.ParetoHub.Meter) (t₀ M : ℕ) (p b : ℕ → ℝ),
    0 < M →
    (∀ i < H.draft, 0 ≤ b i) → (∀ i < H.draft, b i ≤ p i) → (∀ i < H.draft, p i ≤ 1) →
    ∀ (tile : Fin H.vocab → Fin B) (z s uV : RVec H.vocab)
      (mT : Fin B → ℝ) (rShift : ℝ) (domLoss : RVec (D + 1))
      (scores : ℕ → ℝ) (cell : Chord.V80.AdaptiveRetrieval.Cell)
      (j₀ : ℕ), j₀ ∈ cell → ∀ (Δ : ℝ)
      (G : Rect H.d H.d) (c : ℝ), 0 < c → 0 < frobSqRect G →
    ∀ (i0 : Fin H.vocab) (ep R0 : ℝ), ep ≤ 1 / 2 →
      softmaxVec z i0 = 1 - ep → diamLe uV R0 →
    Chord.V80.ParetoHub.ResourceBounds H q t₀ M p b ∧
    (∑ blk, exp (mT blk - rShift) *
      (∑ i ∈ univ with tile i = blk, exp (z i - mT blk)) =
      ∑ i, exp (z i - rShift)) ∧
    (∑ blk, ∑ i ∈ univ with tile i = blk,
      softmaxVec z i * log (softmaxVec z i / softmaxVec s i) = klSoftmax z s) ∧
    ((∀ i, exp (domLoss i) < 21 / 20) ↔ worst domLoss < log (21 / 20)) ∧
    (Chord.V80.AdaptiveRetrieval.meanLogit (Function.update scores j₀ (scores j₀ + Δ)) cell =
      Chord.V80.AdaptiveRetrieval.meanLogit scores cell + Δ / cell.card) ∧
    ((fun i j => (c • G) i j / √(frobSqRect (c • G))) =
      (fun i j => G i j / √(frobSqRect G))) ∧
    softmaxVar z uV ≤ ep * (1 - ep) * R0 ^ 2)

/-- `FT76`: **Transitive Hub Bridge Inheritance Theorem** — proved **once** in Unified Hub space:
1. Any `H : ParetoHub.HubSpec` passing `ParetoHub.ready H = true` automatically inherits the entire
   11-component `HubFailureBundle H` (including `ready H = true`, `readyDims`, `FT04`, `OOC28`,
   `UR13`, `FT71`, `FT67`, `FT51`, `FT70`, `FT72`, `FT73`, and `FT74`);
2. Any architecture family `hs : List ParetoHub.HubSpec` certified by `hs.all ready = true`
   transitively transmits the full `HubFailureBundle H` to every member `H ∈ hs` with zero
   per-architecture re-proof. -/
theorem FT76 :
    (∀ H : Chord.V80.ParetoHub.HubSpec,
      Chord.V80.ParetoHub.ready H = true → HubFailureBundle H) ∧
    (∀ hs : List Chord.V80.ParetoHub.HubSpec,
      hs.all Chord.V80.ParetoHub.ready = true → ∀ H ∈ hs, HubFailureBundle H) := by
  have hsingle : ∀ H : Chord.V80.ParetoHub.HubSpec,
      Chord.V80.ParetoHub.ready H = true → HubFailureBundle H := by
    intro H hready
    have hdims := readyDims hready
    have hn : 0 < H.vocab := hdims.2.2.1
    refine ⟨hready, hdims,
      fun z s h => FT04 hn z s h,
      fun _ tile z s => Chord.V80.OutOfCoreStreaming.OOC28 tile z s,
      fun E F h k z => tiedIncrement E F h k z,
      fun G c hc hG => FT71 G c hc hG,
      fun z u i0 e R hu htop hdiam => FT67 z u i0 e R hu htop hdiam,
      fun _ z r a D ε h g => FT51 hn z r a D ε h g,
      fun _ _ z eval gT gS kT kS => ?_,
      fun _ _ _ J P e d r W Z t R ρ ep i0 he hp hi hd ht hep htop =>
        FT72 H hready J P e d r W Z t R ρ ep i0 he hp hi hd ht hep htop,
      fun _ _ _ _ _ _ A B P y ws wb Z X u v hs hb h0 hf ha hc d hd L i₀ z0 u0 R0 hL hD0 hV0
          ox oy oa ob =>
        FT73 H hready A B P y ws wb Z X u v hs hb h0 hf ha hc d hd L i₀ z0 u0 R0 hL hD0 hV0
          ox oy oa ob,
      fun _ _ q t₀ M p b hm hb hl hu tile z s uV mT rShift domLoss scores cell j₀ hj₀ Δ
          G c hc hG i0 ep R0 hep htop hdiam =>
        FT74 H hready q t₀ M p b hm hb hl hu tile z s uV mT rShift domLoss scores cell hj₀ Δ
          G c hc hG i0 ep R0 hep htop hdiam⟩
    have h70 := FT70 H z eval gT gS kT kS
    exact ⟨h70.1, h70.2.1⟩
  exact ⟨hsingle, fun hs hall H hmem => hsingle H (List.all_eq_true.mp hall H hmem)⟩

/-- `FT77`: **One-Line Transitive Instantiation to All Seven Frontier & Canonical Architectures**
via Module #38's `ParetoHub.readyLedger` (`hubQwen3508B`, `hubQwen354B`, `hubQwen2505B`,
`hubNemoChonk95B`, `hubDeepSeekV41`, `hubQwen38Flash180B`, and `v80ParetoHubCanonical`) with zero
per-architecture re-proofs. -/
theorem FT77 :
    HubFailureBundle Chord.V80.ParetoHub.hubQwen3508B ∧
    HubFailureBundle Chord.V80.ParetoHub.hubQwen354B ∧
    HubFailureBundle Chord.V80.ParetoHub.hubQwen2505B ∧
    HubFailureBundle Chord.V80.ParetoHub.hubNemoChonk95B ∧
    HubFailureBundle Chord.V80.ParetoHub.hubDeepSeekV41 ∧
    HubFailureBundle Chord.V80.ParetoHub.hubQwen38Flash180B ∧
    HubFailureBundle Chord.V80.ParetoHub.v80ParetoHubCanonical := by
  have hall := FT76.2 _ Chord.V80.ParetoHub.readyLedger
  exact ⟨hall _ (by simp), hall _ (by simp), hall _ (by simp), hall _ (by simp),
    hall _ (by simp), hall _ (by simp), hall _ (by simp)⟩

/-- `FT78`: Exact `Qwen3.5-4B` Candidate `4A` Hub-to-Ledger Consistency Bridge:
combines transitive Hub inheritance `HubFailureBundle hubQwen354B` (`FT77`) with Module #38's
`ParetoHub.laneBridge` (`q4A = 3,363,952,640`) and `FT50`'s deployed parameter sum identity
(`c + v = q4A = 3,363,952,640`, with the accompanying `509`-group / `229,760`-width arithmetic
verified in `FT50`). -/
theorem FT78 :
    HubFailureBundle Chord.V80.ParetoHub.hubQwen354B ∧
    Chord.V80.ParetoHub.q4A = 3363952640 ∧
    Chord.V80.ParetoHub.q35 Chord.V80.ParetoHub.hubQwen354B 32 9216 + 294267904 =
      Chord.V80.ParetoHub.q4A + 248320 * 2560 + 509 * (3 * 2560 * 128) ∧
    (4205751296 - 248320 * 2560 - 509 * (3 * 2560 * 128)) +
      Sub5.fourTierVocabParams 32768 2560 26944 40416 67360 80832 1600 1120 880 720 =
      Chord.V80.ParetoHub.q4A := by
  have h50 := FT50
  have hlb := Chord.V80.ParetoHub.laneBridge
  exact ⟨FT77.2.1, hlb.2.2.1, hlb.2.1, h50.2.2.1.trans hlb.2.2.1.symm⟩

end
end Chord.V80.FailureTaxonomy
